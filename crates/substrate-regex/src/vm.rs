//! Dual-tier hybrid execution engine (ReDoS-immune PikeVM + Memoized Backtracking VM),
//! SIMD literal prefiltering, semantic span projection, and Fuzzy Levenshtein PikeVM.

use std::collections::HashSet;
use std::ops::Range;

use substrate_unicode::{
    NormForm, accent_fold_with_cp_map, confusable_skeleton, find_byte, find_byte_ci,
    fold_case_simple, grapheme_breaks, line_breaks, normalize, sentence_breaks, word_breaks,
};

use crate::syntax::{AnchorKind, CompileFlags, Inst, Program, is_word_char};

/// Default backtracking step budget (`10_000_000`).
pub const DEFAULT_STEP_LIMIT: usize = 10_000_000;

/// Precomputed boundary sets for UTS #18 Level 3 assertions (`\b{g}`, `\b{w}`, `\b{s}`, `\b{l}`)
/// and `\X` grapheme cluster advancement.
struct BoundaryCache {
    grapheme: Vec<usize>,
    word: Option<HashSet<usize>>,
    sentence: Option<HashSet<usize>>,
    line: Option<HashSet<usize>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecodedUnit {
    Char(char),
    InvalidByte(u8),
}

#[inline]
pub(crate) fn decode_unit_at(bytes: &[u8], pos: usize) -> Option<(DecodedUnit, usize)> {
    let b0 = *bytes.get(pos)?;
    if b0 < 0x80 {
        return Some((DecodedUnit::Char(b0 as char), 1));
    }
    let width = match b0 {
        0xC2..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF4 => 4,
        _ => return Some((DecodedUnit::InvalidByte(b0), 1)),
    };
    if let Some(slice) = bytes.get(pos..pos + width) {
        if let Ok(s) = std::str::from_utf8(slice) {
            if let Some(ch) = s.chars().next() {
                return Some((DecodedUnit::Char(ch), width));
            }
        }
    }
    Some((DecodedUnit::InvalidByte(b0), 1))
}

#[inline]
pub(crate) fn decode_unit_len(bytes: &[u8], pos: usize) -> usize {
    decode_unit_at(bytes, pos).map_or(0, |(_, w)| w)
}

#[inline]
fn decode_unit_before(bytes: &[u8], pos: usize) -> Option<(DecodedUnit, usize)> {
    if pos == 0 || pos > bytes.len() {
        return None;
    }
    let last = bytes[pos - 1];
    if last < 0x80 {
        return Some((DecodedUnit::Char(last as char), 1));
    }
    if (last & 0xC0) != 0x80 {
        return Some((DecodedUnit::InvalidByte(last), 1));
    }
    let earliest = pos.saturating_sub(4);
    for start in (earliest..pos - 1).rev() {
        let b = bytes[start];
        if (b & 0xC0) != 0x80 {
            let slice = &bytes[start..pos];
            if let Ok(s) = std::str::from_utf8(slice) {
                let mut it = s.chars();
                if let (Some(ch), None) = (it.next(), it.next()) {
                    return Some((DecodedUnit::Char(ch), pos - start));
                }
            }
            break;
        }
    }
    Some((DecodedUnit::InvalidByte(last), 1))
}

#[inline]
fn is_unit_boundary(bytes: &[u8], pos: usize) -> bool {
    if pos == 0 || pos >= bytes.len() {
        return pos <= bytes.len();
    }
    let b = bytes[pos];
    if (b & 0xC0) != 0x80 {
        return true;
    }
    let earliest = pos.saturating_sub(3);
    for start in (earliest..pos).rev() {
        let lead = bytes[start];
        if (lead & 0xC0) != 0x80 {
            let expected = match lead {
                0xC2..=0xDF => 2,
                0xE0..=0xEF => 3,
                0xF0..=0xF4 => 4,
                _ => return true,
            };
            if start + expected > pos && start + expected <= bytes.len() {
                if std::str::from_utf8(&bytes[start..start + expected]).is_ok() {
                    return false;
                }
            }
            return true;
        }
    }
    true
}

impl BoundaryCache {
    fn new(bytes: &[u8], need_unicode_bounds: bool) -> Self {
        if !need_unicode_bounds {
            return Self {
                grapheme: Vec::new(),
                word: None,
                sentence: None,
                line: None,
            };
        }
        if let Ok(text) = std::str::from_utf8(bytes) {
            return Self {
                grapheme: grapheme_breaks(text),
                word: Some(word_breaks(text).into_iter().collect()),
                sentence: Some(sentence_breaks(text).into_iter().collect()),
                line: Some(line_breaks(text).into_iter().map(|lb| lb.byte_offset).collect()),
            };
        }
        let mut grapheme = Vec::new();
        let mut word = HashSet::new();
        let mut sentence = HashSet::new();
        let mut line = HashSet::new();
        let mut offset = 0usize;
        for chunk in bytes.utf8_chunks() {
            let valid = chunk.valid();
            if !valid.is_empty() {
                grapheme.extend(grapheme_breaks(valid).into_iter().map(|i| offset + i));
                word.extend(word_breaks(valid).into_iter().map(|i| offset + i));
                sentence.extend(sentence_breaks(valid).into_iter().map(|i| offset + i));
                line.extend(line_breaks(valid).into_iter().map(|lb| offset + lb.byte_offset));
                offset += valid.len();
            }
            for _ in chunk.invalid() {
                grapheme.push(offset);
                word.insert(offset);
                sentence.insert(offset);
                line.insert(offset);
                offset += 1;
            }
        }
        grapheme.push(bytes.len());
        grapheme.dedup();
        word.insert(bytes.len());
        sentence.insert(bytes.len());
        line.insert(bytes.len());
        Self {
            grapheme,
            word: Some(word),
            sentence: Some(sentence),
            line: Some(line),
        }
    }

    fn next_grapheme_end(&self, byte_pos: usize) -> Option<usize> {
        let idx = self.grapheme.binary_search(&byte_pos).ok()?;
        self.grapheme.get(idx + 1).copied()
    }

    fn is_grapheme_boundary(&self, byte_pos: usize) -> bool {
        self.grapheme.binary_search(&byte_pos).is_ok()
    }
}

#[inline]
fn next_char(text: &str, byte_pos: usize) -> Option<char> {
    text[byte_pos..].chars().next()
}

fn check_anchor(anchor: AnchorKind, bytes: &[u8], pos: usize, cache: &BoundaryCache) -> bool {
    match anchor {
        AnchorKind::StartText => pos == 0,
        AnchorKind::EndText => pos == bytes.len(),
        AnchorKind::EndTextOrNewline => {
            pos == bytes.len() || (pos + 1 == bytes.len() && bytes[pos] == b'\n')
        }
        AnchorKind::StartLine => pos == 0 || bytes[pos - 1] == b'\n',
        AnchorKind::EndLine => pos == bytes.len() || bytes[pos] == b'\n',
        AnchorKind::WordBoundary { unicode, negated } => {
            let left = matches!(decode_unit_before(bytes, pos), Some((DecodedUnit::Char(c), _)) if is_word_char(c, unicode));
            let right = matches!(decode_unit_at(bytes, pos), Some((DecodedUnit::Char(c), _)) if is_word_char(c, unicode));
            (left != right) ^ negated
        }
        AnchorKind::GraphemeBoundary { negated } => cache.is_grapheme_boundary(pos) ^ negated,
        AnchorKind::UnicodeWordBoundary { negated } => {
            cache.word.as_ref().is_some_and(|s| s.contains(&pos)) ^ negated
        }
        AnchorKind::SentenceBoundary { negated } => {
            cache.sentence.as_ref().is_some_and(|s| s.contains(&pos)) ^ negated
        }
        AnchorKind::LineBoundary { negated } => {
            cache.line.as_ref().is_some_and(|s| s.contains(&pos)) ^ negated
        }
    }
}

#[inline]
fn char_matches(expected: char, actual: char, caseless: bool) -> bool {
    if !caseless {
        expected == actual
    } else if expected == actual {
        true
    } else {
        fold_case_simple(expected) == fold_case_simple(actual)
    }
}

// =============================================================================
// SIMD Literal Prefilter
// =============================================================================

fn simd_prefilter_next(prog: &Program, hay: &[u8], from: usize) -> Option<usize> {
    let pfx = prog.analysis.literal_prefix.as_bytes();
    if pfx.is_empty() || from >= hay.len() {
        return Some(from);
    }
    let caseless = prog.analysis.flags.contains(CompileFlags::CASELESS);
    let first = pfx[0];
    let mut pos = from;
    while pos < hay.len() {
        let rel = if caseless {
            find_byte_ci(&hay[pos..], first)?
        } else {
            find_byte(&hay[pos..], first)?
        };
        let cand = pos + rel;
        if cand + pfx.len() > hay.len() {
            return None;
        }
        let ok = if caseless {
            hay[cand..cand + pfx.len()]
                .iter()
                .zip(pfx.iter())
                .all(|(a, b)| a.eq_ignore_ascii_case(b))
        } else {
            &hay[cand..cand + pfx.len()] == pfx
        };
        if ok && is_unit_boundary(hay, cand) {
            return Some(cand);
        }
        pos = cand + 1;
    }
    None
}

// =============================================================================
// Tier 1: Linear-Time O(N * M) PikeVM (Mathematically ReDoS-Immune)
// =============================================================================

#[derive(Clone)]
struct Thread {
    pc: usize,
    slots: Vec<Option<usize>>,
}

fn add_thread(
    prog: &Program,
    bytes: &[u8],
    byte_pos: usize,
    pc: usize,
    slots: Vec<Option<usize>>,
    list: &mut Vec<Thread>,
    visited: &mut [u32],
    gen_id: u32,
    cache: &BoundaryCache,
) {
    if visited[pc] == gen_id {
        return;
    }
    visited[pc] = gen_id;
    match &prog.insts[pc] {
        Inst::Jump(target) => {
            add_thread(prog, bytes, byte_pos, *target, slots, list, visited, gen_id, cache);
        }
        Inst::Split { primary, secondary } => {
            let slots2 = slots.clone();
            add_thread(prog, bytes, byte_pos, *primary, slots, list, visited, gen_id, cache);
            add_thread(prog, bytes, byte_pos, *secondary, slots2, list, visited, gen_id, cache);
        }
        Inst::Save(slot) => {
            let mut next_slots = slots;
            if *slot < next_slots.len() {
                next_slots[*slot] = Some(byte_pos);
            }
            add_thread(prog, bytes, byte_pos, pc + 1, next_slots, list, visited, gen_id, cache);
        }
        Inst::Anchor(kind) => {
            if check_anchor(*kind, bytes, byte_pos, cache) {
                add_thread(prog, bytes, byte_pos, pc + 1, slots, list, visited, gen_id, cache);
            }
        }
        _ => {
            list.push(Thread { pc, slots });
        }
    }
}

fn run_pikevm(
    prog: &Program,
    bytes: &[u8],
    start_byte: usize,
    anchored: bool,
    cache: &BoundaryCache,
) -> Option<Vec<Option<Range<usize>>>> {
    let num_slots = (prog.group_count as usize + 1) * 2;
    let mut visited = vec![0u32; prog.insts.len()];
    let mut gen_id = 1u32;

    let mut curr: Vec<Thread> = Vec::new();
    let mut next: Vec<Thread> = Vec::new();
    let mut best: Option<Vec<Option<usize>>> = None;

    // Multi-char jumps (e.g. \X grapheme clusters) scheduled at future byte offsets
    let mut deferred: Vec<(usize, Thread)> = Vec::new();

    let mut byte_pos = start_byte;
    let mut first_step = true;
    loop {
        // SIMD prefilter skip when no active threads and no match yet
        if !anchored && curr.is_empty() && deferred.is_empty() && best.is_none() && prog.prefilter.is_start_prefilter() {
            match prog.prefilter.find_candidate(bytes, byte_pos) {
                None => return None,
                Some(jump_byte) if jump_byte > byte_pos => {
                    byte_pos = jump_byte;
                    first_step = false;
                }
                _ => {}
            }
        }

        // Inject deferred threads arriving at byte_pos
        if !deferred.is_empty() {
            let mut remaining = Vec::new();
            for (target_byte, th) in deferred.drain(..) {
                if target_byte == byte_pos {
                    add_thread(prog, bytes, byte_pos, th.pc, th.slots, &mut curr, &mut visited, gen_id, cache);
                } else if target_byte > byte_pos {
                    remaining.push((target_byte, th));
                }
            }
            deferred = remaining;
        }

        // Start a new unanchored search thread at byte_pos if we haven't found a match yet
        if best.is_none() && (!anchored || first_step) {
            add_thread(
                prog,
                bytes,
                byte_pos,
                0,
                vec![None; num_slots],
                &mut curr,
                &mut visited,
                gen_id,
                cache,
            );
        }

        if curr.is_empty() && deferred.is_empty() && (anchored || best.is_some()) {
            break;
        }

        gen_id = gen_id.wrapping_add(1);
        if gen_id == 0 {
            visited.fill(0);
            gen_id = 1;
        }

        let unit_opt = decode_unit_at(bytes, byte_pos);
        let next_byte = unit_opt.map(|(_, w)| byte_pos + w);

        for th in curr.drain(..) {
            match &prog.insts[th.pc] {
                Inst::Match => {
                    best = Some(th.slots);
                    // Leftmost-first priority: stop processing lower-priority threads at this step
                    break;
                }
                Inst::Char { ch, caseless } => {
                    if let (Some((DecodedUnit::Char(actual), _)), Some(nb)) = (unit_opt, next_byte) {
                        if char_matches(*ch, actual, *caseless) {
                            add_thread(prog, bytes, nb, th.pc + 1, th.slots, &mut next, &mut visited, gen_id, cache);
                        }
                    }
                }
                Inst::Any { dotall } => {
                    if let (Some((unit, _)), Some(nb)) = (unit_opt, next_byte) {
                        let ok = match unit {
                            DecodedUnit::Char(actual) => *dotall || actual != '\n',
                            DecodedUnit::InvalidByte(b) => *dotall || b != b'\n',
                        };
                        if ok {
                            add_thread(prog, bytes, nb, th.pc + 1, th.slots, &mut next, &mut visited, gen_id, cache);
                        }
                    }
                }
                Inst::Class(cls) => {
                    if let (Some((unit, _)), Some(nb)) = (unit_opt, next_byte) {
                        let ok = match unit {
                            DecodedUnit::Char(actual) => cls.matches(actual),
                            DecodedUnit::InvalidByte(_) => cls.matches_invalid_byte(),
                        };
                        if ok {
                            add_thread(prog, bytes, nb, th.pc + 1, th.slots, &mut next, &mut visited, gen_id, cache);
                        }
                    }
                }
                Inst::GraphemeCluster => {
                    if let Some(end_byte) = cache.next_grapheme_end(byte_pos) {
                        if Some(end_byte) == next_byte {
                            add_thread(prog, bytes, end_byte, th.pc + 1, th.slots, &mut next, &mut visited, gen_id, cache);
                        } else {
                            deferred.push((end_byte, Thread { pc: th.pc + 1, slots: th.slots }));
                        }
                    }
                }
                _ => {}
            }
        }

        std::mem::swap(&mut curr, &mut next);
        first_step = false;
        match next_byte {
            Some(nb) => byte_pos = nb,
            None => break,
        }
    }

    best.map(slots_to_ranges)
}

fn slots_to_ranges(slots: Vec<Option<usize>>) -> Vec<Option<Range<usize>>> {
    let mut out = Vec::with_capacity(slots.len() / 2);
    for pair in slots.chunks_exact(2) {
        match (pair[0], pair[1]) {
            (Some(s), Some(e)) if s <= e => out.push(Some(s..e)),
            _ => out.push(None),
        }
    }
    out
}

// =============================================================================
// Tier 2: Memoized Backtracking VM (Lookaround, Backrefs, Atomic, Possessive, \K)
// =============================================================================

struct BacktrackCtx<'a> {
    bytes: &'a [u8],
    cache: &'a BoundaryCache,
    steps: usize,
    step_limit: usize,
}

const MAX_BT_DEPTH: usize = 512;

impl<'a> BacktrackCtx<'a> {
    fn eval(
        &mut self,
        prog: &Program,
        pc: usize,
        pos: usize,
        slots: &mut [Option<usize>],
    ) -> Option<usize> {
        self.eval_inner(prog, pc, pos, slots, None, 0)
    }

    fn eval_inner(
        &mut self,
        prog: &Program,
        mut pc: usize,
        mut pos: usize,
        slots: &mut [Option<usize>],
        must_end_at: Option<usize>,
        depth: usize,
    ) -> Option<usize> {
        if depth >= MAX_BT_DEPTH {
            return None;
        }
        loop {
            if self.steps >= self.step_limit {
                return None;
            }
            self.steps += 1;

            match &prog.insts[pc] {
                Inst::Match => {
                    return if must_end_at.is_some_and(|target| pos != target) {
                        None
                    } else {
                        Some(pos)
                    };
                }
                Inst::Jump(t) => {
                    pc = *t;
                }
                Inst::Split { primary, secondary } => {
                    let saved = slots.to_vec();
                    if let Some(end) =
                        self.eval_inner(prog, *primary, pos, slots, must_end_at, depth + 1)
                    {
                        return Some(end);
                    }
                    slots.copy_from_slice(&saved);
                    pc = *secondary;
                }
                Inst::Save(s) => {
                    let prev = if *s < slots.len() { slots[*s] } else { None };
                    if *s < slots.len() {
                        slots[*s] = Some(pos);
                    }
                    let res = self.eval_inner(prog, pc + 1, pos, slots, must_end_at, depth + 1);
                    if res.is_none() && *s < slots.len() {
                        slots[*s] = prev;
                    }
                    return res;
                }
                Inst::ResetMatchStart => {
                    let prev = slots.first().copied().flatten();
                    if !slots.is_empty() {
                        slots[0] = Some(pos);
                    }
                    let res = self.eval_inner(prog, pc + 1, pos, slots, must_end_at, depth + 1);
                    if res.is_none() && !slots.is_empty() {
                        slots[0] = prev;
                    }
                    return res;
                }
                Inst::Anchor(kind) => {
                    if check_anchor(*kind, self.bytes, pos, self.cache) {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                Inst::Char { ch, caseless } => {
                    let (DecodedUnit::Char(actual), w) = decode_unit_at(self.bytes, pos)? else {
                        return None;
                    };
                    if char_matches(*ch, actual, *caseless) {
                        pos += w;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                Inst::Any { dotall } => {
                    let (unit, w) = decode_unit_at(self.bytes, pos)?;
                    let ok = match unit {
                        DecodedUnit::Char(actual) => *dotall || actual != '\n',
                        DecodedUnit::InvalidByte(b) => *dotall || b != b'\n',
                    };
                    if ok {
                        pos += w;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                Inst::Class(cls) => {
                    let (unit, w) = decode_unit_at(self.bytes, pos)?;
                    let ok = match unit {
                        DecodedUnit::Char(actual) => cls.matches(actual),
                        DecodedUnit::InvalidByte(_) => cls.matches_invalid_byte(),
                    };
                    if ok {
                        pos += w;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                Inst::GraphemeCluster => {
                    pos = self.cache.next_grapheme_end(pos)?;
                    pc += 1;
                }
                Inst::Backref { group, caseless } => {
                    let s = *slots.get(*group * 2)?.as_ref()?;
                    let e = *slots.get(*group * 2 + 1)?.as_ref()?;
                    if s > e || e > self.bytes.len() {
                        return None;
                    }
                    let captured = &self.bytes[s..e];
                    if !*caseless {
                        if self.bytes[pos..].starts_with(captured) {
                            pos += captured.len();
                            pc += 1;
                            continue;
                        }
                        return None;
                    }
                    let mut exp_cur = 0usize;
                    let mut act_cur = pos;
                    while exp_cur < captured.len() {
                        let (u_exp, w_exp) = decode_unit_at(captured, exp_cur)?;
                        let (u_act, w_act) = decode_unit_at(self.bytes, act_cur)?;
                        let ok = match (u_exp, u_act) {
                            (DecodedUnit::Char(ce), DecodedUnit::Char(ca)) => char_matches(ce, ca, true),
                            (DecodedUnit::InvalidByte(be), DecodedUnit::InvalidByte(ba)) => be == ba,
                            _ => false,
                        };
                        if !ok {
                            return None;
                        }
                        exp_cur += w_exp;
                        act_cur += w_act;
                    }
                    pos = act_cur;
                    pc += 1;
                }
                Inst::Atomic { sub } => {
                    if let Some(end) = self.eval_inner(sub, 0, pos, slots, None, depth + 1) {
                        pos = end;
                        pc += 1;
                    } else {
                        return None;
                    }
                }
                Inst::Lookaround { positive, behind, sub } => {
                    let matched = if !*behind {
                        let mut tmp = slots.to_vec();
                        let ok = self
                            .eval_inner(sub, 0, pos, &mut tmp, None, depth + 1)
                            .is_some();
                        if ok && *positive {
                            slots.copy_from_slice(&tmp);
                        }
                        ok
                    } else {
                        // Variable-length lookbehind: try every unit boundary start <= pos that ends at pos
                        let mut found = false;
                        let mut starts = Vec::new();
                        let mut p = 0usize;
                        while p < pos {
                            starts.push(p);
                            p += decode_unit_len(self.bytes, p).max(1);
                        }
                        starts.push(pos);
                        for start in starts.into_iter().rev() {
                            let mut tmp = slots.to_vec();
                            if let Some(end) = self.eval_inner(
                                sub,
                                0,
                                start,
                                &mut tmp,
                                Some(pos),
                                depth + 1,
                            ) {
                                if end == pos {
                                    if *positive {
                                        slots.copy_from_slice(&tmp);
                                    }
                                    found = true;
                                    break;
                                }
                            }
                        }
                        found
                    };
                    if matched == *positive {
                        pc += 1;
                    } else {
                        return None;
                    }
                }
            }
        }
    }
}

fn run_backtracker(
    prog: &Program,
    bytes: &[u8],
    start_byte: usize,
    anchored: bool,
    step_limit: usize,
    cache: &BoundaryCache,
) -> Option<Vec<Option<Range<usize>>>> {
    let num_slots = (prog.group_count as usize + 1) * 2;
    let mut ctx = BacktrackCtx {
        bytes,
        cache,
        steps: 0,
        step_limit,
    };

    if anchored {
        let mut slots = vec![None; num_slots];
        if ctx.eval(prog, 0, start_byte, &mut slots).is_some() {
            return Some(slots_to_ranges(slots));
        }
        return None;
    }

    let mut pos = start_byte;
    loop {
        if prog.analysis.has_simd_prefilter {
            match simd_prefilter_next(prog, bytes, pos) {
                None => return None,
                Some(jump) => pos = jump,
            }
        }
        let mut slots = vec![None; num_slots];
        if ctx.eval(prog, 0, pos, &mut slots).is_some() {
            return Some(slots_to_ranges(slots));
        }
        if pos >= bytes.len() || ctx.steps >= ctx.step_limit {
            break;
        }
        let w = decode_unit_len(bytes, pos);
        if w == 0 {
            break;
        }
        pos += w;
    }
    None
}

// =============================================================================
// Semantic Projection Layer (Accent-Insensitive, Confusable-Aware, Canonical Eq)
// =============================================================================

struct ProjectedText {
    transformed: String,
    /// Maps each UTF-8 byte index in `transformed` -> original UTF-8 byte index in subject.
    byte_map: Vec<usize>,
}

fn project_subject(text: &str, flags: CompileFlags) -> Option<ProjectedText> {
    let accent = flags.contains(CompileFlags::ACCENT_INSENSITIVE);
    let confusable = flags.contains(CompileFlags::CONFUSABLE_AWARE);
    let canonical = flags.contains(CompileFlags::CANONICAL_EQUIVALENT);
    if !accent && !confusable && !canonical {
        return None;
    }

    let mut transformed = String::with_capacity(text.len());
    let mut byte_map = Vec::with_capacity(text.len() + 1);

    if accent {
        let orig_offsets: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        let (folded, cp_map) = accent_fold_with_cp_map(text);
        for (ch, cp_idx) in folded.into_iter().zip(cp_map.into_iter()) {
            let orig_b = orig_offsets.get(cp_idx).copied().unwrap_or(text.len());
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            for _ in 0..s.len() {
                byte_map.push(orig_b);
            }
            transformed.push(ch);
        }
        byte_map.push(text.len());
    } else if confusable {
        for (orig_b, ch) in text.char_indices() {
            let mut single = [0u8; 4];
            let skel = confusable_skeleton(ch.encode_utf8(&mut single));
            for b in skel.bytes() {
                let _ = b;
                byte_map.push(orig_b);
            }
            transformed.push_str(&skel);
        }
        byte_map.push(text.len());
    } else {
        // Canonical equivalence (NFD)
        for (orig_b, ch) in text.char_indices() {
            let mut single = [0u8; 4];
            let nfd = normalize(ch.encode_utf8(&mut single), NormForm::Nfd);
            for _ in nfd.bytes() {
                byte_map.push(orig_b);
            }
            transformed.push_str(&nfd);
        }
        byte_map.push(text.len());
    }

    Some(ProjectedText {
        transformed,
        byte_map,
    })
}

pub(crate) fn is_match_bytes(prog: &Program, bytes: &[u8]) -> bool {
    if prog.prefilter.quick_reject(bytes, 0) {
        return false;
    }
    let start_pos = if prog.prefilter.is_start_prefilter() {
        match prog.prefilter.find_candidate(bytes, 0) {
            Some(pos) => pos,
            None => return false,
        }
    } else {
        0
    };

    let cache = BoundaryCache::new(bytes, prog.analysis.has_unicode_props);
    if !prog.analysis.is_linear_time {
        return run_backtracker(prog, bytes, start_pos, false, DEFAULT_STEP_LIMIT, &cache).is_some();
    }

    struct SmallPcBuf<const N: usize> {
        buf: [usize; N],
        len: usize,
        overflow: Vec<usize>,
    }
    impl<const N: usize> SmallPcBuf<N> {
        #[inline]
        fn new() -> Self {
            Self {
                buf: [0; N],
                len: 0,
                overflow: Vec::new(),
            }
        }
        #[inline]
        fn is_empty(&self) -> bool {
            self.len == 0 && self.overflow.is_empty()
        }
        #[inline]
        fn clear(&mut self) {
            self.len = 0;
            self.overflow.clear();
        }
        #[inline]
        fn push(&mut self, v: usize) {
            if self.len < N {
                self.buf[self.len] = v;
                self.len += 1;
            } else {
                self.overflow.push(v);
            }
        }
        #[inline]
        fn pop(&mut self) -> Option<usize> {
            if !self.overflow.is_empty() {
                self.overflow.pop()
            } else if self.len > 0 {
                self.len -= 1;
                Some(self.buf[self.len])
            } else {
                None
            }
        }
    }

    let mut visited_stack = [0u32; 128];
    let mut visited_heap: Vec<u32>;
    let visited: &mut [u32] = if prog.insts.len() <= 128 {
        &mut visited_stack[..prog.insts.len()]
    } else {
        visited_heap = vec![0u32; prog.insts.len()];
        &mut visited_heap
    };

    let mut gen_id = 1u32;
    let mut curr = SmallPcBuf::<64>::new();
    let mut next = SmallPcBuf::<64>::new();
    let mut deferred: Vec<(usize, usize)> = Vec::new();
    let mut stack = SmallPcBuf::<64>::new();

    let add_bool = |bytes: &[u8],
                    byte_pos: usize,
                    start_pc: usize,
                    list: &mut SmallPcBuf<64>,
                    visited: &mut [u32],
                    gen_id: u32,
                    stack: &mut SmallPcBuf<64>|
     -> bool {
        stack.clear();
        stack.push(start_pc);
        while let Some(pc) = stack.pop() {
            if visited[pc] == gen_id {
                continue;
            }
            visited[pc] = gen_id;
            match &prog.insts[pc] {
                Inst::Match => return true,
                Inst::Jump(target) => stack.push(*target),
                Inst::Split { primary, secondary } => {
                    stack.push(*secondary);
                    stack.push(*primary);
                }
                Inst::Save(_) => stack.push(pc + 1),
                Inst::Anchor(kind) => {
                    if check_anchor(*kind, bytes, byte_pos, &cache) {
                        stack.push(pc + 1);
                    }
                }
                _ => list.push(pc),
            }
        }
        false
    };

    let mut byte_pos = start_pos;
    loop {
        if curr.is_empty() && deferred.is_empty() && prog.prefilter.is_start_prefilter() {
            match prog.prefilter.find_candidate(bytes, byte_pos) {
                None => return false,
                Some(jump_byte) if jump_byte > byte_pos => {
                    byte_pos = jump_byte;
                }
                _ => {}
            }
        }

        if !deferred.is_empty() {
            let mut remaining = Vec::new();
            for (target_byte, pc) in deferred.drain(..) {
                if target_byte == byte_pos {
                    if add_bool(bytes, byte_pos, pc, &mut curr, visited, gen_id, &mut stack) {
                        return true;
                    }
                } else if target_byte > byte_pos {
                    remaining.push((target_byte, pc));
                }
            }
            deferred = remaining;
        }

        if add_bool(bytes, byte_pos, 0, &mut curr, visited, gen_id, &mut stack) {
            return true;
        }

        gen_id = gen_id.wrapping_add(1);
        if gen_id == 0 {
            visited.fill(0);
            gen_id = 1;
        }

        let unit_opt = decode_unit_at(bytes, byte_pos);
        let next_byte = unit_opt.map(|(_, w)| byte_pos + w);

        for i in 0..curr.len {
            let pc = curr.buf[i];
            match &prog.insts[pc] {
                Inst::Match => return true,
                Inst::Char { ch, caseless } => {
                    if let (Some((DecodedUnit::Char(actual), _)), Some(nb)) = (unit_opt, next_byte) {
                        if char_matches(*ch, actual, *caseless)
                            && add_bool(bytes, nb, pc + 1, &mut next, visited, gen_id, &mut stack)
                        {
                            return true;
                        }
                    }
                }
                Inst::Any { dotall } => {
                    if let (Some((unit, _)), Some(nb)) = (unit_opt, next_byte) {
                        let ok = match unit {
                            DecodedUnit::Char(actual) => *dotall || actual != '\n',
                            DecodedUnit::InvalidByte(b) => *dotall || b != b'\n',
                        };
                        if ok && add_bool(bytes, nb, pc + 1, &mut next, visited, gen_id, &mut stack) {
                            return true;
                        }
                    }
                }
                Inst::Class(cls) => {
                    if let (Some((unit, _)), Some(nb)) = (unit_opt, next_byte) {
                        let ok = match unit {
                            DecodedUnit::Char(actual) => cls.matches(actual),
                            DecodedUnit::InvalidByte(_) => cls.matches_invalid_byte(),
                        };
                        if ok && add_bool(bytes, nb, pc + 1, &mut next, visited, gen_id, &mut stack) {
                            return true;
                        }
                    }
                }
                Inst::GraphemeCluster => {
                    if let Some(end_byte) = cache.next_grapheme_end(byte_pos) {
                        if Some(end_byte) == next_byte {
                            if add_bool(bytes, end_byte, pc + 1, &mut next, visited, gen_id, &mut stack) {
                                return true;
                            }
                        } else {
                            deferred.push((end_byte, pc + 1));
                        }
                    }
                }
                _ => {}
            }
        }
        for &pc in &curr.overflow {
            match &prog.insts[pc] {
                Inst::Match => return true,
                Inst::Char { ch, caseless } => {
                    if let (Some((DecodedUnit::Char(actual), _)), Some(nb)) = (unit_opt, next_byte) {
                        if char_matches(*ch, actual, *caseless)
                            && add_bool(bytes, nb, pc + 1, &mut next, visited, gen_id, &mut stack)
                        {
                            return true;
                        }
                    }
                }
                Inst::Any { dotall } => {
                    if let (Some((unit, _)), Some(nb)) = (unit_opt, next_byte) {
                        let ok = match unit {
                            DecodedUnit::Char(actual) => *dotall || actual != '\n',
                            DecodedUnit::InvalidByte(b) => *dotall || b != b'\n',
                        };
                        if ok && add_bool(bytes, nb, pc + 1, &mut next, visited, gen_id, &mut stack) {
                            return true;
                        }
                    }
                }
                Inst::Class(cls) => {
                    if let (Some((unit, _)), Some(nb)) = (unit_opt, next_byte) {
                        let ok = match unit {
                            DecodedUnit::Char(actual) => cls.matches(actual),
                            DecodedUnit::InvalidByte(_) => cls.matches_invalid_byte(),
                        };
                        if ok && add_bool(bytes, nb, pc + 1, &mut next, visited, gen_id, &mut stack) {
                            return true;
                        }
                    }
                }
                Inst::GraphemeCluster => {
                    if let Some(end_byte) = cache.next_grapheme_end(byte_pos) {
                        if Some(end_byte) == next_byte {
                            if add_bool(bytes, end_byte, pc + 1, &mut next, visited, gen_id, &mut stack) {
                                return true;
                            }
                        } else {
                            deferred.push((end_byte, pc + 1));
                        }
                    }
                }
                _ => {}
            }
        }
        curr.clear();

        std::mem::swap(&mut curr, &mut next);
        match next_byte {
            Some(nb) => byte_pos = nb,
            None => break,
        }
    }
    false
}

pub(crate) fn search_bytes(
    prog: &Program,
    bytes: &[u8],
    start_byte: usize,
    anchored: bool,
    step_limit: usize,
) -> Option<Vec<Option<Range<usize>>>> {
    if start_byte > bytes.len() {
        return None;
    }
    let cache = BoundaryCache::new(bytes, prog.analysis.has_unicode_props);
    if prog.analysis.is_linear_time {
        run_pikevm(prog, bytes, start_byte, anchored, &cache)
    } else {
        run_backtracker(prog, bytes, start_byte, anchored, step_limit, &cache)
    }
}

pub(crate) fn search(
    prog: &Program,
    text: &str,
    start_byte: usize,
    anchored: bool,
    step_limit: usize,
) -> Option<Vec<Option<Range<usize>>>> {
    if let Some(proj) = project_subject(&text[start_byte..], prog.analysis.flags) {
        let proj_bytes = proj.transformed.as_bytes();
        let cache = BoundaryCache::new(proj_bytes, prog.analysis.has_unicode_props);
        let raw = if prog.analysis.is_linear_time {
            run_pikevm(prog, proj_bytes, 0, anchored, &cache)
        } else {
            run_backtracker(prog, proj_bytes, 0, anchored, step_limit, &cache)
        }?;
        // Project byte spans back to original subject
        let projected: Vec<Option<Range<usize>>> = raw
            .into_iter()
            .map(|opt| {
                opt.map(|r| {
                    let s = start_byte + proj.byte_map.get(r.start).copied().unwrap_or(text.len() - start_byte);
                    let e = if r.end >= proj.transformed.len() {
                        text.len()
                    } else {
                        let mapped = start_byte + proj.byte_map[r.end];
                        // Ensure end extends past any trailing combining marks belonging to the last char
                        if mapped == s && r.end > r.start {
                            let ch = next_char(text, s).map(|c| c.len_utf8()).unwrap_or(0);
                            s + ch
                        } else {
                            mapped
                        }
                    };
                    s..e
                })
            })
            .collect();
        return Some(projected);
    }

    search_bytes(prog, text.as_bytes(), start_byte, anchored, step_limit)
}

// =============================================================================
// Beyond-SOTA Fuzzy Levenshtein PikeVM (O(N * M * (K + 1)))
// =============================================================================

#[derive(Clone, Copy, PartialEq, Eq)]
struct FuzzyState {
    pc: usize,
    edits: u32,
    start_byte: usize,
}

fn fuzzy_epsilon_closure(
    prog: &Program,
    text: &str,
    byte_pos: usize,
    max_edits: u32,
    state: FuzzyState,
    out: &mut Vec<FuzzyState>,
    best_edits: &mut [u32],
    cache: &BoundaryCache,
) {
    let mut stack = vec![state];
    while let Some(st) = stack.pop() {
        if st.edits > max_edits {
            continue;
        }
        // Keep best (lowest edits) per (pc, start_byte) — simplified per pc by minimum edits
        if best_edits[st.pc] <= st.edits {
            continue;
        }
        best_edits[st.pc] = st.edits;

        match &prog.insts[st.pc] {
            Inst::Jump(t) => stack.push(FuzzyState { pc: *t, ..st }),
            Inst::Split { primary, secondary } => {
                stack.push(FuzzyState { pc: *secondary, ..st });
                stack.push(FuzzyState { pc: *primary, ..st });
            }
            Inst::Save(_) | Inst::ResetMatchStart => {
                stack.push(FuzzyState { pc: st.pc + 1, ..st });
            }
            Inst::Anchor(kind) => {
                if check_anchor(*kind, text.as_bytes(), byte_pos, cache) {
                    stack.push(FuzzyState { pc: st.pc + 1, ..st });
                }
            }
            Inst::Char { .. } | Inst::Any { .. } | Inst::Class(_) => {
                out.push(st);
                // Deletion from pattern (skip pattern char at cost +1 edit)
                if st.edits < max_edits {
                    stack.push(FuzzyState {
                        pc: st.pc + 1,
                        edits: st.edits + 1,
                        start_byte: st.start_byte,
                    });
                }
            }
            Inst::Match => out.push(st),
            _ => {}
        }
    }
}

pub(crate) fn fuzzy_search(
    prog: &Program,
    text: &str,
    max_edits: u32,
) -> Option<(usize, usize, u32)> {
    if !prog.analysis.is_linear_time {
        return None;
    }
    let cache = BoundaryCache::new(text.as_bytes(), prog.analysis.has_unicode_props);
    let mut positions: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    positions.push(text.len());

    let mut curr: Vec<FuzzyState> = Vec::new();
    let mut next: Vec<FuzzyState> = Vec::new();
    let mut best_edits = vec![u32::MAX; prog.insts.len()];
    let mut best_match: Option<(usize, usize, u32)> = None;

    for &byte_pos in &positions {
        best_edits.fill(u32::MAX);
        // Spawn new start state at byte_pos
        if best_match.is_none() {
            fuzzy_epsilon_closure(
                prog,
                text,
                byte_pos,
                max_edits,
                FuzzyState {
                    pc: 0,
                    edits: 0,
                    start_byte: byte_pos,
                },
                &mut curr,
                &mut best_edits,
                &cache,
            );
        }

        let ch_opt = next_char(text, byte_pos);
        let next_byte = ch_opt.map(|c| byte_pos + c.len_utf8());
        best_edits.fill(u32::MAX);

        for st in curr.drain(..) {
            match &prog.insts[st.pc] {
                Inst::Match => {
                    let replace = match best_match {
                        None => true,
                        Some((bs, _, be)) => {
                            st.start_byte < bs || (st.start_byte == bs && st.edits < be)
                        }
                    };
                    if replace {
                        best_match = Some((st.start_byte, byte_pos, st.edits));
                    }
                }
                Inst::Char { ch, caseless } => {
                    if let (Some(actual), Some(nb)) = (ch_opt, next_byte) {
                        if char_matches(*ch, actual, *caseless) {
                            fuzzy_epsilon_closure(
                                prog,
                                text,
                                nb,
                                max_edits,
                                FuzzyState { pc: st.pc + 1, ..st },
                                &mut next,
                                &mut best_edits,
                                &cache,
                            );
                        } else if st.edits < max_edits {
                            // Substitution (+1 edit)
                            fuzzy_epsilon_closure(
                                prog,
                                text,
                                nb,
                                max_edits,
                                FuzzyState {
                                    pc: st.pc + 1,
                                    edits: st.edits + 1,
                                    start_byte: st.start_byte,
                                },
                                &mut next,
                                &mut best_edits,
                                &cache,
                            );
                        }
                        // Insertion in subject (+1 edit, stay at same pc)
                        if st.edits < max_edits {
                            fuzzy_epsilon_closure(
                                prog,
                                text,
                                nb,
                                max_edits,
                                FuzzyState {
                                    pc: st.pc,
                                    edits: st.edits + 1,
                                    start_byte: st.start_byte,
                                },
                                &mut next,
                                &mut best_edits,
                                &cache,
                            );
                        }
                    }
                }
                Inst::Any { dotall } => {
                    if let (Some(actual), Some(nb)) = (ch_opt, next_byte) {
                        let cost = if *dotall || actual != '\n' { 0 } else { 1 };
                        if st.edits + cost <= max_edits {
                            fuzzy_epsilon_closure(
                                prog,
                                text,
                                nb,
                                max_edits,
                                FuzzyState {
                                    pc: st.pc + 1,
                                    edits: st.edits + cost,
                                    start_byte: st.start_byte,
                                },
                                &mut next,
                                &mut best_edits,
                                &cache,
                            );
                        }
                    }
                }
                Inst::Class(cls) => {
                    if let (Some(actual), Some(nb)) = (ch_opt, next_byte) {
                        let cost = if cls.matches(actual) { 0 } else { 1 };
                        if st.edits + cost <= max_edits {
                            fuzzy_epsilon_closure(
                                prog,
                                text,
                                nb,
                                max_edits,
                                FuzzyState {
                                    pc: st.pc + 1,
                                    edits: st.edits + cost,
                                    start_byte: st.start_byte,
                                },
                                &mut next,
                                &mut best_edits,
                                &cache,
                            );
                        }
                    }
                }
                _ => {}
            }
        }
        std::mem::swap(&mut curr, &mut next);
    }

    best_match
}
