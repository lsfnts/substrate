//! UAX #9 Bidirectional Algorithm (isolates, N0 paired brackets, weak/neutral/implicit,
//! L1/L2 visual reordering) ported from `godot_substrate/substrate/src/text/text_bidi.cpp`.

use crate::props::{bidi_paired_bracket_u32 as bidi_paired_bracket, lookup_props_u32 as lookup_props, PairedBracketType};
use crate::simd::is_ascii_u32;

#[allow(dead_code)]
pub mod bt {
    pub const L: u8 = 0;
    pub const R: u8 = 1;
    pub const EN: u8 = 2;
    pub const ES: u8 = 3;
    pub const ET: u8 = 4;
    pub const AN: u8 = 5;
    pub const CS: u8 = 6;
    pub const B: u8 = 7;
    pub const S: u8 = 8;
    pub const WS: u8 = 9;
    pub const ON: u8 = 10;
    pub const LRE: u8 = 11;
    pub const LRO: u8 = 12;
    pub const AL: u8 = 13;
    pub const RLE: u8 = 14;
    pub const RLO: u8 = 15;
    pub const PDF: u8 = 16;
    pub const NSM: u8 = 17;
    pub const BN: u8 = 18;
    pub const FSI: u8 = 19;
    pub const LRI: u8 = 20;
    pub const RLI: u8 = 21;
    pub const PDI: u8 = 22;
}

const MAX_DEPTH: u8 = 125;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseDirection {
    Auto,
    Ltr,
    Rtl,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BidiRun {
    pub start: usize,
    pub end: usize,
    pub level: u8,
}

impl BidiRun {
    #[inline]
    pub fn is_rtl(&self) -> bool {
        (self.level & 1) != 0
    }
}

#[derive(Clone, Debug)]
pub struct BidiResult {
    pub base_level: u8,
    pub levels: Vec<u8>,
    pub visual_runs: Vec<BidiRun>,
}

#[inline]
fn is_isolate_initiator(t: u8) -> bool {
    matches!(t, bt::LRI | bt::RLI | bt::FSI)
}

#[inline]
fn is_removed_by_x9(t: u8) -> bool {
    matches!(t, bt::RLE | bt::LRE | bt::RLO | bt::LRO | bt::PDF | bt::BN)
}

#[inline]
fn is_ni(t: u8) -> bool {
    matches!(
        t,
        bt::B | bt::S | bt::WS | bt::ON | bt::FSI | bt::LRI | bt::RLI | bt::PDI
    )
}

#[inline]
fn level_to_dir(lvl: u8) -> u8 {
    if (lvl & 1) != 0 {
        bt::R
    } else {
        bt::L
    }
}

fn find_first_strong(types: &[u8], start: usize, end: usize, fallback: u8, stop_pdi: bool) -> u8 {
    let mut depth = 0i32;
    for &t in &types[start..end] {
        if is_isolate_initiator(t) {
            depth += 1;
        } else if t == bt::PDI {
            if depth > 0 {
                depth -= 1;
            } else if stop_pdi {
                break;
            }
        } else if depth == 0 {
            if t == bt::L {
                return 0;
            }
            if t == bt::R || t == bt::AL {
                return 1;
            }
        }
    }
    fallback
}

#[derive(Clone, Copy)]
struct StatusEntry {
    level: u8,
    override_status: u8,
    isolate_status: bool,
}

/// Resolve UAX #9 embedding levels and visual runs for a single paragraph of UTF-32 codepoints.
pub fn resolve_paragraph(cps: &[u32], base_dir: BaseDirection) -> BidiResult {
    let n = cps.len();
    if n == 0 {
        let base_level = u8::from(base_dir == BaseDirection::Rtl);
        return BidiResult {
            base_level,
            levels: Vec::new(),
            visual_runs: Vec::new(),
        };
    }

    // Fast path: pure ASCII with LTR/Auto base direction has uniform level 0.
    if base_dir != BaseDirection::Rtl && is_ascii_u32(cps) {
        return BidiResult {
            base_level: 0,
            levels: vec![0; n],
            visual_runs: vec![BidiRun {
                start: 0,
                end: n,
                level: 0,
            }],
        };
    }

    let orig_types: Vec<u8> = cps.iter().map(|&c| lookup_props(c).bidi).collect();
    let mut types = orig_types.clone();

    let base_level = match base_dir {
        BaseDirection::Ltr => 0,
        BaseDirection::Rtl => 1,
        BaseDirection::Auto => find_first_strong(&orig_types, 0, n, 0, false),
    };

    // X1-X8: Explicit levels and directions
    let mut levels = vec![base_level; n];
    let mut stack: Vec<StatusEntry> = Vec::with_capacity(16);
    stack.push(StatusEntry {
        level: base_level,
        override_status: 0,
        isolate_status: false,
    });
    let mut overflow_isolate = 0u32;
    let mut overflow_embedding = 0u32;
    let mut valid_isolate = 0u32;

    for i in 0..n {
        let t = orig_types[i];
        let top = *stack.last().unwrap();
        match t {
            bt::RLE | bt::LRE | bt::RLO | bt::LRO => {
                let is_rtl = matches!(t, bt::RLE | bt::RLO);
                let next_lvl = if is_rtl {
                    (top.level + 1) | 1
                } else {
                    (top.level + 2) & !1
                };
                if next_lvl <= MAX_DEPTH && overflow_isolate == 0 && overflow_embedding == 0 {
                    let ov = match t {
                        bt::LRO => bt::L,
                        bt::RLO => bt::R,
                        _ => 0,
                    };
                    stack.push(StatusEntry {
                        level: next_lvl,
                        override_status: ov,
                        isolate_status: false,
                    });
                } else if overflow_isolate == 0 {
                    overflow_embedding += 1;
                }
                levels[i] = top.level;
            }
            bt::RLI | bt::LRI | bt::FSI => {
                levels[i] = top.level;
                if top.override_status != 0 {
                    types[i] = top.override_status;
                }
                let is_rtl = match t {
                    bt::RLI => true,
                    bt::LRI => false,
                    _ => find_first_strong(&orig_types, i + 1, n, 0, true) == 1,
                };
                let next_lvl = if is_rtl {
                    (top.level + 1) | 1
                } else {
                    (top.level + 2) & !1
                };
                if next_lvl <= MAX_DEPTH && overflow_isolate == 0 && overflow_embedding == 0 {
                    valid_isolate += 1;
                    stack.push(StatusEntry {
                        level: next_lvl,
                        override_status: 0,
                        isolate_status: true,
                    });
                } else {
                    overflow_isolate += 1;
                }
            }
            bt::PDI => {
                if overflow_isolate > 0 {
                    overflow_isolate -= 1;
                } else if valid_isolate > 0 {
                    overflow_embedding = 0;
                    while let Some(e) = stack.last() {
                        if e.isolate_status {
                            break;
                        }
                        stack.pop();
                    }
                    stack.pop();
                    valid_isolate -= 1;
                }
                let cur = *stack.last().unwrap();
                levels[i] = cur.level;
                if cur.override_status != 0 {
                    types[i] = cur.override_status;
                }
            }
            bt::PDF => {
                if overflow_isolate == 0 {
                    if overflow_embedding > 0 {
                        overflow_embedding -= 1;
                    } else if !top.isolate_status && stack.len() >= 2 {
                        stack.pop();
                    }
                }
                levels[i] = stack.last().unwrap().level;
            }
            bt::B => {
                levels[i] = base_level;
            }
            _ => {
                levels[i] = top.level;
                if top.override_status != 0 && !is_removed_by_x9(t) {
                    types[i] = top.override_status;
                }
            }
        }
    }

    // Collect non-X9 indices per level run and apply W1-W7, N0-N2, I1-I2.
    let mut seq: Vec<usize> = Vec::with_capacity(n);
    let mut run_start = 0usize;
    while run_start < n {
        if is_removed_by_x9(orig_types[run_start]) {
            run_start += 1;
            continue;
        }
        let lvl = levels[run_start];
        seq.clear();
        let mut idx = run_start;
        while idx < n && (levels[idx] == lvl || is_removed_by_x9(orig_types[idx])) {
            if !is_removed_by_x9(orig_types[idx]) {
                seq.push(idx);
            }
            idx += 1;
        }
        let prev_lvl = if run_start == 0 {
            base_level
        } else {
            levels[run_start - 1]
        };
        let next_lvl = if idx >= n { base_level } else { levels[idx] };
        let sos = level_to_dir(lvl.max(prev_lvl));
        let eos = level_to_dir(lvl.max(next_lvl));
        resolve_run(cps, &mut types, &mut levels, &seq, lvl, sos, eos);
        run_start = idx;
    }

    // L1: Reset whitespace/isolate formatting preceding line end to base_level.
    for i in (0..n).rev() {
        let t = orig_types[i];
        if matches!(
            t,
            bt::WS | bt::FSI | bt::LRI | bt::RLI | bt::PDI | bt::S | bt::B
        ) || is_removed_by_x9(t)
        {
            levels[i] = base_level;
        } else {
            break;
        }
    }

    let visual_runs = reorder_runs(&levels);
    BidiResult {
        base_level,
        levels,
        visual_runs,
    }
}

fn resolve_run(
    cps: &[u32],
    types: &mut [u8],
    levels: &mut [u8],
    seq: &[usize],
    lvl: u8,
    sos: u8,
    eos: u8,
) {
    let m = seq.len();
    if m == 0 {
        return;
    }

    // W1: NSM takes previous type (or sos)
    for k in 0..m {
        let i = seq[k];
        if types[i] == bt::NSM {
            types[i] = if k == 0 {
                sos
            } else {
                let prev = types[seq[k - 1]];
                if is_isolate_initiator(prev) || prev == bt::PDI {
                    bt::ON
                } else {
                    prev
                }
            };
        }
    }

    // W2: EN -> AN after strong AL
    let mut last_strong = sos;
    for &i in seq {
        match types[i] {
            bt::L | bt::R | bt::AL => last_strong = types[i],
            bt::EN if last_strong == bt::AL => types[i] = bt::AN,
            _ => {}
        }
    }

    // W3: AL -> R
    for &i in seq {
        if types[i] == bt::AL {
            types[i] = bt::R;
        }
    }

    // W4: single ES between EN, single CS between EN/AN
    for k in 1..m.saturating_sub(1) {
        let i = seq[k];
        let prev = types[seq[k - 1]];
        let next = types[seq[k + 1]];
        if types[i] == bt::ES && prev == bt::EN && next == bt::EN {
            types[i] = bt::EN;
        } else if types[i] == bt::CS && ((prev == bt::EN && next == bt::EN) || (prev == bt::AN && next == bt::AN)) {
            types[i] = prev;
        }
    }

    // W5: ET adjacent to EN -> EN
    for k in 0..m {
        if types[seq[k]] == bt::ET {
            let mut end = k + 1;
            while end < m && types[seq[end]] == bt::ET {
                end += 1;
            }
            let prev_en = k > 0 && types[seq[k - 1]] == bt::EN;
            let next_en = end < m && types[seq[end]] == bt::EN;
            if prev_en || next_en {
                for &idx in &seq[k..end] {
                    types[idx] = bt::EN;
                }
            }
        }
    }

    // W6: remaining ES/ET/CS -> ON
    for &i in seq {
        if matches!(types[i], bt::ES | bt::ET | bt::CS) {
            types[i] = bt::ON;
        }
    }

    // W7: EN -> L when previous strong is L
    let mut last_strong = sos;
    for &i in seq {
        match types[i] {
            bt::L | bt::R => last_strong = types[i],
            bt::EN if last_strong == bt::L => types[i] = bt::L,
            _ => {}
        }
    }

    // N0: Paired brackets (BD16)
    let mut bstack: Vec<(usize, u32)> = Vec::new();
    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for (k, &i) in seq.iter().enumerate() {
        if types[i] != bt::ON {
            continue;
        }
        let cp = cps[i];
        match lookup_props(cp).paired_bracket_type() {
            PairedBracketType::Open if bstack.len() < 63 => {
                bstack.push((k, bidi_paired_bracket(cp)));
            }
            PairedBracketType::Close => {
                if let Some(pos) = bstack.iter().rposition(|&(_, close_cp)| close_cp == cp) {
                    let (open_k, _) = bstack[pos];
                    bstack.truncate(pos);
                    pairs.push((open_k, k));
                }
            }
            _ => {}
        }
    }
    pairs.sort_by_key(|&(o, _)| o);
    let e_dir = level_to_dir(lvl);
    let opp_dir = if e_dir == bt::L { bt::R } else { bt::L };
    for (open_k, close_k) in pairs {
        let mut found_e = false;
        let mut found_opp = false;
        for &idx in &seq[open_k + 1..close_k] {
            let s = match types[idx] {
                bt::L => bt::L,
                bt::R | bt::EN | bt::AN => bt::R,
                _ => continue,
            };
            if s == e_dir {
                found_e = true;
                break;
            } else if s == opp_dir {
                found_opp = true;
            }
        }
        let resolved = if found_e {
            Some(e_dir)
        } else if found_opp {
            let mut ctx = sos;
            for &idx in seq[..open_k].iter().rev() {
                match types[idx] {
                    bt::L => {
                        ctx = bt::L;
                        break;
                    }
                    bt::R | bt::EN | bt::AN => {
                        ctx = bt::R;
                        break;
                    }
                    _ => {}
                }
            }
            Some(ctx)
        } else {
            None
        };
        if let Some(d) = resolved {
            types[seq[open_k]] = d;
            types[seq[close_k]] = d;
        }
    }

    // N1 & N2: Neutral resolution
    let mut k = 0;
    while k < m {
        if !is_ni(types[seq[k]]) {
            k += 1;
            continue;
        }
        let start = k;
        while k < m && is_ni(types[seq[k]]) {
            k += 1;
        }
        let prev_dir = if start == 0 {
            sos
        } else {
            match types[seq[start - 1]] {
                bt::L => bt::L,
                _ => bt::R,
            }
        };
        let next_dir = if k >= m {
            eos
        } else {
            match types[seq[k]] {
                bt::L => bt::L,
                _ => bt::R,
            }
        };
        let fill = if prev_dir == next_dir {
            prev_dir
        } else {
            e_dir
        };
        for &idx in &seq[start..k] {
            types[idx] = fill;
        }
    }

    // I1 & I2: Implicit levels
    for &i in seq {
        let t = types[i];
        if (lvl & 1) == 0 {
            if t == bt::R {
                levels[i] = lvl + 1;
            } else if t == bt::AN || t == bt::EN {
                levels[i] = lvl + 2;
            }
        } else if matches!(t, bt::L | bt::EN | bt::AN) {
            levels[i] = lvl + 1;
        }
    }
}

/// L2: Group contiguous level runs and reorder them visually from max level down to min odd level.
pub fn reorder_runs(levels: &[u8]) -> Vec<BidiRun> {
    if levels.is_empty() {
        return Vec::new();
    }
    let mut runs = Vec::new();
    let mut start = 0;
    while start < levels.len() {
        let lvl = levels[start];
        let mut end = start + 1;
        while end < levels.len() && levels[end] == lvl {
            end += 1;
        }
        runs.push(BidiRun { start, end, level: lvl });
        start = end;
    }

    let max_level = runs.iter().map(|r| r.level).max().unwrap_or(0);
    let min_odd = runs
        .iter()
        .filter(|r| (r.level & 1) != 0)
        .map(|r| r.level)
        .min()
        .unwrap_or(max_level + 1);

    if min_odd <= max_level {
        for lvl in (min_odd..=max_level).rev() {
            let mut i = 0;
            while i < runs.len() {
                if runs[i].level >= lvl {
                    let s = i;
                    while i < runs.len() && runs[i].level >= lvl {
                        i += 1;
                    }
                    runs[s..i].reverse();
                } else {
                    i += 1;
                }
            }
        }
    }
    runs
}
