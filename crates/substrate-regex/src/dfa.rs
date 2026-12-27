//! Tier-0 pure-Rust byte-level DFA + SIMD single/multi-literal prefilters.
//!
//! 100% safe Rust (`#![forbid(unsafe_code)]` inherited from crate root).
//! Delegates vectorized byte/subslice/nibble-LUT scanning to `substrate_unicode::simd`
//! (`AVX-512BW -> AVX2 -> SSE4.2 -> NEON -> Scalar`).

use std::collections::HashMap;
use std::ops::Range;

use substrate_unicode::find_byte_ci;
use substrate_unicode::simd::{
    find_any_byte2, find_any_byte3, find_any_byte_nibble, find_any_pair2, find_byte, find_subslice, is_ascii,
};

use crate::syntax::{ClassAtom, Inst};

const MAX_DFA_STATES: usize = 256;
const MAX_BYTE_NFA_STATES: usize = 512;

/// Vectorized first-byte candidate scanner for multi-literal prefilters.
#[derive(Debug, Clone)]
pub(crate) enum FirstByteFinder {
    Byte1(u8),
    Byte2(u8, u8),
    Byte3(u8, u8, u8),
    Pair2([u8; 2], [u8; 2]),
    /// Teddy-style nibble lookup tables (supports up to 8 distinct byte buckets).
    Nibble {
        lo_lut: [u8; 16],
        hi_lut: [u8; 16],
    },
}

impl FirstByteFinder {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let mut uniq: Vec<u8> = Vec::new();
        for &b in bytes {
            if !uniq.contains(&b) {
                uniq.push(b);
            }
        }
        match uniq.len() {
            0 => None,
            1 => Some(Self::Byte1(uniq[0])),
            2 => Some(Self::Byte2(uniq[0], uniq[1])),
            3 => Some(Self::Byte3(uniq[0], uniq[1], uniq[2])),
            4..=8 => {
                let mut lo_lut = [0u8; 16];
                let mut hi_lut = [0u8; 16];
                for (bit, &b) in uniq.iter().enumerate() {
                    let mask = 1u8 << bit;
                    lo_lut[(b & 0x0F) as usize] |= mask;
                    hi_lut[(b >> 4) as usize] |= mask;
                }
                Some(Self::Nibble { lo_lut, hi_lut })
            }
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn find_in(&self, haystack: &[u8]) -> Option<usize> {
        match self {
            Self::Byte1(b0) => find_byte(haystack, *b0),
            Self::Byte2(b0, b1) => find_any_byte2(haystack, *b0, *b1),
            Self::Byte3(b0, b1, b2) => find_any_byte3(haystack, *b0, *b1, *b2),
            Self::Pair2(p0, p1) => find_any_pair2(haystack, *p0, *p1),
            Self::Nibble { lo_lut, hi_lut } => find_any_byte_nibble(haystack, lo_lut, hi_lut),
        }
    }
}

/// Pure-safe-Rust SWAR scanner for the first byte in `lo..=hi` (`0 <= lo <= hi <= 127`).
#[inline]
fn find_byte_range(haystack: &[u8], lo: u8, hi: u8) -> Option<usize> {
    debug_assert!(lo <= hi && hi < 0x80);
    const LO_BITS: u64 = 0x7F7F_7F7F_7F7F_7F7F;
    const HI_BITS: u64 = 0x8080_8080_8080_8080;
    let add_lo = 0x0101_0101_0101_0101u64 * ((128u8 - lo) as u64);
    let add_hi = 0x0101_0101_0101_0101u64 * ((127u8 - hi) as u64);

    let mut offset = 0usize;
    let chunks = haystack.chunks_exact(8);
    let rem = chunks.remainder();
    for chunk in chunks {
        let w = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let high = w & HI_BITS;
        let low7 = w & LO_BITS;
        let ge_lo = low7.wrapping_add(add_lo) & HI_BITS;
        let gt_hi = low7.wrapping_add(add_hi) & HI_BITS;
        let mask = ge_lo & !gt_hi & !high;
        if mask != 0 {
            return Some(offset + (mask.trailing_zeros() >> 3) as usize);
        }
        offset += 8;
    }
    for (i, &b) in rem.iter().enumerate() {
        if b >= lo && b <= hi {
            return Some(offset + i);
        }
    }
    None
}

/// Compile-time extracted SIMD prefilter for a `Program`.
#[derive(Debug, Clone)]
pub(crate) enum Prefilter {
    None,
    /// The entire regex is a single exact case-sensitive literal.
    ExactLiteral(Vec<u8>),
    /// Every match must start with this exact byte prefix.
    LiteralPrefix(Vec<u8>),
    /// Every match must start with this ASCII case-insensitive prefix (lowercased bytes).
    /// When `has_ks` is true, skipped on non-ASCII haystacks to preserve `k`/`K` and `s`/`ſ` soundness.
    LiteralPrefixIcase { lower: Vec<u8>, has_ks: bool },
    /// Every branch of a top-level alternation starts with one of these exact prefixes.
    MultiLiteralPrefix {
        prefixes: Vec<Vec<u8>>,
        finder: FirstByteFinder,
        /// `true` if every branch is an exact literal (no trailing pattern).
        all_exact: bool,
    },
    /// Required exact literal inside a top-level concatenation (e.g. `-` at offset 4 in `[0-9]{4}-[0-9]{2}-[0-9]{2}`).
    InnerLiteral {
        lit: Vec<u8>,
        /// Minimum number of bytes that must precede `lit` in any match.
        min_before: usize,
        /// Exact byte offset of `lit` from match start when preceding items have fixed byte length.
        fixed_before: Option<usize>,
    },
    /// Every match must start with an ASCII byte in `lo..=hi` (e.g. `\b[0-9]{4,6}\b` -> `b'0'..=b'9'`).
    FirstByteRange { lo: u8, hi: u8 },
    /// Every match must start with one of up to 8 distinct ASCII bytes.
    FirstByteSet(FirstByteFinder),
}

impl Prefilter {
    #[inline]
    pub(crate) fn is_active(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Returns `true` if `find_candidate` yields exact candidate match start offsets.
    #[inline]
    pub(crate) fn is_start_prefilter(&self) -> bool {
        match self {
            Self::ExactLiteral(_)
            | Self::LiteralPrefix(_)
            | Self::LiteralPrefixIcase { .. }
            | Self::MultiLiteralPrefix { .. }
            | Self::FirstByteRange { .. }
            | Self::FirstByteSet(_) => true,
            Self::InnerLiteral { fixed_before, .. } => fixed_before.is_some(),
            Self::None => false,
        }
    }

    /// Fast necessary-condition check for variable-offset `InnerLiteral` prefilters.
    #[inline]
    pub(crate) fn quick_reject(&self, haystack: &[u8], start: usize) -> bool {
        if let Self::InnerLiteral { lit, min_before, .. } = self {
            let search_from = start.saturating_add(*min_before);
            if search_from > haystack.len() {
                return true;
            }
            return find_subslice(&haystack[search_from..], lit).is_none();
        }
        false
    }

    #[inline]
    pub(crate) fn is_teddy(&self) -> bool {
        matches!(self, Self::MultiLiteralPrefix { .. })
    }

    /// Finds the next candidate start offset `>= start` in `haystack`.
    #[inline]
    pub(crate) fn find_candidate(&self, haystack: &[u8], mut start: usize) -> Option<usize> {
        if start > haystack.len() {
            return None;
        }
        match self {
            Self::None => Some(start),
            Self::ExactLiteral(lit) | Self::LiteralPrefix(lit) => {
                find_subslice(&haystack[start..], lit).map(|rel| start + rel)
            }
            Self::LiteralPrefixIcase { lower, has_ks } => {
                if *has_ks && !is_ascii(&haystack[start..]) {
                    return Some(start);
                }
                let first = lower[0];
                while start + lower.len() <= haystack.len() {
                    let rel = find_byte_ci(&haystack[start..], first)?;
                    let pos = start + rel;
                    if pos + lower.len() > haystack.len() {
                        return None;
                    }
                    if haystack[pos..pos + lower.len()]
                        .iter()
                        .zip(lower.iter())
                        .all(|(a, b)| a.to_ascii_lowercase() == *b)
                    {
                        return Some(pos);
                    }
                    start = pos + 1;
                }
                None
            }
            Self::MultiLiteralPrefix { prefixes, finder, .. } => {
                while start < haystack.len() {
                    let rel = finder.find_in(&haystack[start..])?;
                    let pos = start + rel;
                    let tail = &haystack[pos..];
                    for p in prefixes {
                        if tail.starts_with(p) {
                            return Some(pos);
                        }
                    }
                    start = pos + 1;
                }
                None
            }
            Self::InnerLiteral {
                lit,
                fixed_before: Some(offset),
                ..
            } => {
                let search_from = start.saturating_add(*offset);
                if search_from > haystack.len() {
                    return None;
                }
                find_subslice(&haystack[search_from..], lit).map(|rel| start + rel)
            }
            Self::InnerLiteral {
                lit,
                min_before,
                fixed_before: None,
            } => {
                let search_from = start.saturating_add(*min_before);
                if search_from > haystack.len() {
                    return None;
                }
                find_subslice(&haystack[search_from..], lit).map(|_| start)
            }
            Self::FirstByteRange { lo, hi } => {
                find_byte_range(&haystack[start..], *lo, *hi).map(|rel| start + rel)
            }
            Self::FirstByteSet(finder) => {
                finder.find_in(&haystack[start..]).map(|rel| start + rel)
            }
        }
    }

    /// If `self` is an `ExactLiteral` or `all_exact` `MultiLiteralPrefix`, returns
    /// the exact match span at `start` (anchored) without running any VM/DFA.
    #[inline]
    pub(crate) fn match_exact_anchored(&self, haystack: &[u8], start: usize) -> Option<usize> {
        let tail = haystack.get(start..)?;
        match self {
            Self::ExactLiteral(lit) => {
                if tail.starts_with(lit) {
                    Some(start + lit.len())
                } else {
                    None
                }
            }
            Self::MultiLiteralPrefix {
                prefixes,
                all_exact: true,
                ..
            } => {
                for p in prefixes {
                    if tail.starts_with(p) {
                        return Some(start + p.len());
                    }
                }
                None
            }
            _ => None,
        }
    }

    /// If `self` is an `ExactLiteral` or `all_exact` `MultiLiteralPrefix`, finds
    /// the exact leftmost-first match in `haystack[start..]`.
    #[inline]
    pub(crate) fn find_exact(&self, haystack: &[u8], mut start: usize) -> Option<Range<usize>> {
        if start > haystack.len() {
            return None;
        }
        match self {
            Self::ExactLiteral(lit) => {
                let rel = find_subslice(&haystack[start..], lit)?;
                let pos = start + rel;
                Some(pos..pos + lit.len())
            }
            Self::MultiLiteralPrefix {
                prefixes,
                finder,
                all_exact: true,
            } => {
                while start < haystack.len() {
                    let rel = finder.find_in(&haystack[start..])?;
                    let pos = start + rel;
                    let tail = &haystack[pos..];
                    for p in prefixes {
                        if tail.starts_with(p) {
                            return Some(pos..pos + p.len());
                        }
                    }
                    start = pos + 1;
                }
                None
            }
            _ => None,
        }
    }
}

// =============================================================================
// Byte-level NFA -> Immutable Eager DFA (up to 256 states)
// =============================================================================

#[derive(Debug, Clone)]
enum ByteNfaInst {
    /// Epsilon transition to one target.
    Jump(usize),
    /// Epsilon split to two targets.
    Split(usize, usize),
    /// Consumes one byte matching `lo..=hi` and advances to `next`.
    ByteRange(u8, u8, usize),
    /// Consumes one byte matching the 256-bit bitmap and advances to `next`.
    ByteSet([u64; 4], usize),
    /// Accepting state.
    Match,
}

#[inline]
fn set_bit(bits: &mut [u64; 4], b: u8) {
    bits[(b >> 6) as usize] |= 1u64 << (b & 63);
}

#[inline]
fn get_bit(bits: &[u64; 4], b: u8) -> bool {
    (bits[(b >> 6) as usize] & (1u64 << (b & 63))) != 0
}

/// Emits a byte-level NFA for `.` (any valid UTF-8 scalar value, optionally excluding `\n`).
fn emit_utf8_any(nfa: &mut Vec<ByteNfaInst>, dotall: bool, next_target: usize) {
    // 1-byte: 0x00..=0x7F (excluding 0x0A if !dotall)
    // 2-byte: C2..=DF, 80..=BF
    // 3-byte: E0..=EF, 80..=BF, 80..=BF
    // 4-byte: F0..=F4, 80..=BF, 80..=BF, 80..=BF
    // (Input is guaranteed valid &str, so simplified UTF-8 lead/cont ranges are 100% exact!)
    let mut b1 = [0u64; 4];
    for b in 0u8..=0x7F {
        if dotall || b != b'\n' {
            set_bit(&mut b1, b);
        }
    }
    let s1 = nfa.len();
    nfa.push(ByteNfaInst::ByteSet(b1, next_target));

    let cont_end = nfa.len();
    nfa.push(ByteNfaInst::ByteRange(0x80, 0xBF, next_target));
    let s2 = nfa.len();
    nfa.push(ByteNfaInst::ByteRange(0xC2, 0xDF, cont_end));

    let cont2 = nfa.len();
    nfa.push(ByteNfaInst::ByteRange(0x80, 0xBF, cont_end));
    let s3 = nfa.len();
    nfa.push(ByteNfaInst::ByteRange(0xE0, 0xEF, cont2));

    let cont3 = nfa.len();
    nfa.push(ByteNfaInst::ByteRange(0x80, 0xBF, cont2));
    let s4 = nfa.len();
    nfa.push(ByteNfaInst::ByteRange(0xF0, 0xF4, cont3));

    let sp34 = nfa.len();
    nfa.push(ByteNfaInst::Split(s3, s4));
    let sp234 = nfa.len();
    nfa.push(ByteNfaInst::Split(s2, sp34));
    let sp1234 = nfa.len();
    nfa.push(ByteNfaInst::Split(s1, sp234));
    let _ = sp1234;
}

/// Immutable compiled byte-level DFA (Tier-0 engine).
#[derive(Debug, Clone)]
pub(crate) struct CompiledDfa {
    /// Flat transition table: `trans[state * 256 + byte]` -> next state (`0` = dead).
    trans: Vec<u16>,
    /// `is_accept[state]` is true iff `state` is an accepting DFA state.
    is_accept: Vec<bool>,
    /// Start state for anchored matching.
    start_anchored: u16,
    /// Start state for unanchored matching (with implicit `(?s:.)*` prefix).
    start_unanchored: u16,
    /// If true, this DFA is only valid when the haystack is pure ASCII (checked via AVX-512 `is_ascii`).
    requires_ascii_haystack: bool,
    /// If true, the pattern contains `.` (`Inst::Any`), which on arbitrary raw bytes must match
    /// invalid UTF-8 bytes as single-byte units (handled by PikeVM on non-ASCII raw bytes).
    has_any: bool,
    /// If true, greedy leftmost-longest DFA end matches PikeVM leftmost-first semantics.
    pub(crate) leftmost_longest_exact: bool,
}

impl CompiledDfa {
    /// Attempts to compile a byte-level DFA from `insts`. Returns `None` if the program
    /// uses unsupported instructions (anchors, lookaround, backrefs, `\X`) or exceeds 256 states.
    pub(crate) fn compile(insts: &[Inst], leftmost_longest_exact: bool) -> Option<Self> {
        if insts.is_empty() || insts.len() > 256 {
            return None;
        }

        // First pass: check all instructions are DFA-compatible and build byte-NFA.
        // We map each `inst_idx` -> entry state in `nfa`.
        let mut nfa: Vec<ByteNfaInst> = Vec::with_capacity(insts.len() * 2 + 16);
        // Reserve one slot per original `inst` as a jump/placeholder so jumps resolve cleanly.
        for _ in 0..insts.len() {
            nfa.push(ByteNfaInst::Jump(0));
        }

        let mut requires_ascii_haystack = false;
        let mut has_any = false;

        for (i, inst) in insts.iter().enumerate() {
            if nfa.len() > MAX_BYTE_NFA_STATES {
                return None;
            }
            match inst {
                Inst::Match => {
                    nfa[i] = ByteNfaInst::Match;
                }
                Inst::Jump(t) => {
                    nfa[i] = ByteNfaInst::Jump(*t);
                }
                Inst::Split { primary, secondary } => {
                    nfa[i] = ByteNfaInst::Split(*primary, *secondary);
                }
                Inst::Save(_) => {
                    nfa[i] = ByteNfaInst::Jump(i + 1);
                }
                Inst::Char { ch, caseless } => {
                    if *caseless {
                        if !ch.is_ascii() {
                            return None;
                        }
                        let mut bits = [0u64; 4];
                        let b = *ch as u8;
                        let lo = b.to_ascii_lowercase();
                        if matches!(lo, b'k' | b's') {
                            // Unicode simple case-folding maps 'k'<->'K' (U+212A) and 's'<->'ſ' (U+017F).
                            requires_ascii_haystack = true;
                        }
                        set_bit(&mut bits, lo);
                        set_bit(&mut bits, b.to_ascii_uppercase());
                        nfa[i] = ByteNfaInst::ByteSet(bits, i + 1);
                    } else {
                        let mut buf = [0u8; 4];
                        let s = ch.encode_utf8(&mut buf).as_bytes();
                        if s.len() == 1 {
                            nfa[i] = ByteNfaInst::ByteRange(s[0], s[0], i + 1);
                        } else {
                            let mut next = i + 1;
                            for &b in s[1..].iter().rev() {
                                let idx = nfa.len();
                                nfa.push(ByteNfaInst::ByteRange(b, b, next));
                                next = idx;
                            }
                            nfa[i] = ByteNfaInst::ByteRange(s[0], s[0], next);
                        }
                    }
                }
                Inst::Any { dotall } => {
                    has_any = true;
                    emit_utf8_any(&mut nfa, *dotall, i + 1);
                    let entry = nfa.len() - 1;
                    nfa[i] = ByteNfaInst::Jump(entry);
                }
                Inst::Class(cls) => {
                    let mut bits = [0u64; 4];
                    for b in 0u8..=0x7F {
                        if cls.matches(b as char) {
                            set_bit(&mut bits, b);
                        }
                    }
                    // If the class is negated, contains non-ASCII atoms, or is caseless and matches
                    // 'k'/'s' (which fold to 'K'/'ſ' in Unicode), restrict DFA to ASCII haystacks
                    // (checked in O(N/64) via AVX-512BW `is_ascii`, falling back to PikeVM on non-ASCII).
                    let pure_ascii_atoms = !cls.negated
                        && !(cls.caseless && (cls.matches('k') || cls.matches('s')))
                        && cls.items.iter().all(|(_, a)| match a {
                            ClassAtom::Char(c) => c.is_ascii(),
                            ClassAtom::Range(lo, hi) => lo.is_ascii() && hi.is_ascii(),
                            _ => false,
                        });
                    if !pure_ascii_atoms {
                        requires_ascii_haystack = true;
                    }
                    nfa[i] = ByteNfaInst::ByteSet(bits, i + 1);
                }
                Inst::Anchor(_)
                | Inst::GraphemeCluster
                | Inst::Backref { .. }
                | Inst::Atomic { .. }
                | Inst::Lookaround { .. }
                | Inst::ResetMatchStart => {
                    return None;
                }
            }
        }

        // Add unanchored prefix `(?s:.)*` leading to state 0:
        // unanchored_entry = Split(0, any_byte_loop)
        let any_byte_state = nfa.len();
        nfa.push(ByteNfaInst::ByteRange(0x00, 0xFF, any_byte_state + 1));
        let unanchored_start_nfa = nfa.len();
        nfa.push(ByteNfaInst::Split(0, any_byte_state));

        // Subset construction: state 0 is DEAD_STATE.
        let mut state_map: HashMap<Vec<u16>, u16> = HashMap::new();
        let mut dfa_sets: Vec<Vec<u16>> = Vec::new();
        let mut trans: Vec<u16> = Vec::new();
        let mut is_accept: Vec<bool> = Vec::new();

        // State 0: DEAD_STATE (all transitions loop to 0).
        state_map.insert(Vec::new(), 0);
        dfa_sets.push(Vec::new());
        trans.extend_from_slice(&[0u16; 256]);
        is_accept.push(false);

        let closure = |seeds: &[usize]| -> Vec<u16> {
            let mut stack: Vec<usize> = seeds.to_vec();
            let mut seen = vec![false; nfa.len()];
            let mut out: Vec<u16> = Vec::new();
            while let Some(s) = stack.pop() {
                if s >= nfa.len() || seen[s] {
                    continue;
                }
                seen[s] = true;
                match nfa[s] {
                    ByteNfaInst::Jump(t) => stack.push(t),
                    ByteNfaInst::Split(a, b) => {
                        stack.push(b);
                        stack.push(a);
                    }
                    ByteNfaInst::ByteRange(_, _, _)
                    | ByteNfaInst::ByteSet(_, _)
                    | ByteNfaInst::Match => {
                        out.push(s as u16);
                    }
                }
            }
            out.sort_unstable();
            out
        };

        let get_or_insert = |set: Vec<u16>,
                                 state_map: &mut HashMap<Vec<u16>, u16>,
                                 dfa_sets: &mut Vec<Vec<u16>>,
                                 trans: &mut Vec<u16>,
                                 is_accept: &mut Vec<bool>|
         -> Option<u16> {
            if let Some(&id) = state_map.get(&set) {
                return Some(id);
            }
            if dfa_sets.len() >= MAX_DFA_STATES {
                return None;
            }
            let id = dfa_sets.len() as u16;
            let acc = set.iter().any(|&s| matches!(nfa[s as usize], ByteNfaInst::Match));
            state_map.insert(set.clone(), id);
            dfa_sets.push(set);
            trans.extend_from_slice(&[0u16; 256]);
            is_accept.push(acc);
            Some(id)
        };

        let start_anchored = get_or_insert(
            closure(&[0]),
            &mut state_map,
            &mut dfa_sets,
            &mut trans,
            &mut is_accept,
        )?;
        let start_unanchored = get_or_insert(
            closure(&[unanchored_start_nfa]),
            &mut state_map,
            &mut dfa_sets,
            &mut trans,
            &mut is_accept,
        )?;

        let mut next_seeds: Vec<usize> = Vec::new();
        let mut cur_id = 1usize;
        while cur_id < dfa_sets.len() {
            let cur_set = dfa_sets[cur_id].clone();
            for b in 0u8..=255 {
                next_seeds.clear();
                for &s in &cur_set {
                    match &nfa[s as usize] {
                        ByteNfaInst::ByteRange(lo, hi, next) => {
                            if b >= *lo && b <= *hi {
                                next_seeds.push(*next);
                            }
                        }
                        ByteNfaInst::ByteSet(bits, next) => {
                            if get_bit(bits, b) {
                                next_seeds.push(*next);
                            }
                        }
                        _ => {}
                    }
                }
                if !next_seeds.is_empty() {
                    let target_set = closure(&next_seeds);
                    let target_id = get_or_insert(
                        target_set,
                        &mut state_map,
                        &mut dfa_sets,
                        &mut trans,
                        &mut is_accept,
                    )?;
                    trans[cur_id * 256 + b as usize] = target_id;
                }
            }
            cur_id += 1;
        }

        Some(Self {
            trans,
            is_accept,
            start_anchored,
            start_unanchored,
            requires_ascii_haystack,
            has_any,
            leftmost_longest_exact,
        })
    }

    #[inline]
    pub(crate) fn can_run_on(&self, bytes: &[u8]) -> bool {
        !self.requires_ascii_haystack || is_ascii(bytes)
    }

    #[inline]
    pub(crate) fn can_run_on_bytes(&self, bytes: &[u8]) -> bool {
        (!self.requires_ascii_haystack && !self.has_any) || is_ascii(bytes)
    }

    /// Zero-allocation unanchored `is_match` (1 array load per byte).
    #[inline]
    pub(crate) fn is_match_unanchored(&self, bytes: &[u8]) -> bool {
        let mut state = self.start_unanchored as usize;
        if self.is_accept[state] {
            return true;
        }
        let trans = &self.trans;
        let accept = &self.is_accept;
        for &b in bytes {
            state = trans[(state << 8) | (b as usize)] as usize;
            if accept[state] {
                return true;
            }
            if state == 0 {
                return false;
            }
        }
        false
    }

    /// Zero-allocation anchored search starting at `start`. Returns the end byte offset
    /// of the longest match starting at `start`, or `None`.
    #[inline]
    pub(crate) fn find_anchored(&self, bytes: &[u8], start: usize) -> Option<usize> {
        let mut state = self.start_anchored as usize;
        let mut last_match = if self.is_accept[state] {
            Some(start)
        } else {
            None
        };
        let trans = &self.trans;
        let accept = &self.is_accept;
        let mut pos = start;
        for &b in &bytes[start..] {
            state = trans[(state << 8) | (b as usize)] as usize;
            if state == 0 {
                break;
            }
            pos += 1;
            if accept[state] {
                last_match = Some(pos);
            }
        }
        last_match
    }

    /// Prefilter-accelerated unanchored search: jumps via AVX-512BW/AVX2 prefilter
    /// and verifies each candidate with `find_anchored`.
    #[inline]
    pub(crate) fn find_with_prefilter(
        &self,
        bytes: &[u8],
        mut pos: usize,
        pf: &Prefilter,
    ) -> Option<Range<usize>> {
        while let Some(cand) = pf.find_candidate(bytes, pos) {
            if let Some(end) = self.find_anchored(bytes, cand) {
                return Some(cand..end);
            }
            if cand >= bytes.len() {
                break;
            }
            pos = cand + 1;
        }
        None
    }

    /// Returns the set of ASCII first bytes that do not immediately transition to DEAD_STATE
    /// from `start_anchored`, provided `start_anchored` is not itself accepting.
    pub(crate) fn first_ascii_bytes(&self) -> Option<Vec<u8>> {
        let s = self.start_anchored as usize;
        if self.is_accept[s] {
            return None;
        }
        let mut out = Vec::new();
        let row = &self.trans[s * 256..s * 256 + 128];
        for (b, &next) in row.iter().enumerate() {
            if next != 0 {
                out.push(b as u8);
            }
        }
        Some(out)
    }
}
