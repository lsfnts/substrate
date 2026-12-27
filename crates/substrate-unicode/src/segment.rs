//! UAX #29 (Grapheme, Word, Sentence) & UAX #14 (Line Break) Unicode 18.0 segmentation,
//! plus East Asian display width, grapheme count, and grapheme-safe reversal.

use crate::props::{gc, gcb, incb, lb, lookup_props, sb, wb};

/// UAX #14 line break opportunity kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BreakKind {
    Allowed,
    Mandatory,
}

/// A line break opportunity in UTF-8 byte coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LineBreak {
    pub byte_offset: usize,
    pub kind: BreakKind,
}

/// Returns UTF-8 byte boundary offsets for UAX #29 extended grapheme clusters
/// (including GB9c Indic Conjunct Break, GB11 Extended_Pictographic ZWJ emoji, and GB12/13 Regional Indicators).
pub fn grapheme_breaks(s: &str) -> Vec<usize> {
    if s.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let n = chars.len();
    let mut breaks = Vec::with_capacity(n + 1);
    breaks.push(0);

    let mut ri_count = 0usize;
    // GB11 state: 0 = none, 1 = saw ExtPict (+ Extend*), 2 = saw ExtPict + Extend* + ZWJ
    let mut ep_state = 0u8;
    // GB9c Indic Conjunct Break state: 0 = none, 1 = Consonant (+ Extend*), 2 = + Linker (+ Extend/Linker)*
    let mut incb_state = 0u8;

    let first_p = lookup_props(chars[0].1);
    if first_p.gcb == gcb::RI {
        ri_count = 1;
    }
    if first_p.is_extended_pictographic() {
        ep_state = 1;
    }
    if first_p.indic_conjunct_break() == incb::CONSONANT {
        incb_state = 1;
    }

    for i in 1..n {
        let prev_ch = chars[i - 1].1;
        let curr_ch = chars[i].1;
        let pp = lookup_props(prev_ch);
        let cp = lookup_props(curr_ch);
        let a = pp.gcb;
        let b = cp.gcb;

        let should_break = if a == gcb::CR && b == gcb::LF {
            false // GB3
        } else if a == gcb::CONTROL || a == gcb::CR || a == gcb::LF {
            true // GB4
        } else if b == gcb::CONTROL || b == gcb::CR || b == gcb::LF {
            true // GB5
        } else if a == gcb::L && matches!(b, gcb::L | gcb::V | gcb::LV | gcb::LVT) {
            false // GB6
        } else if matches!(a, gcb::LV | gcb::V) && matches!(b, gcb::V | gcb::T) {
            false // GB7
        } else if matches!(a, gcb::LVT | gcb::T) && b == gcb::T {
            false // GB8
        } else if b == gcb::EXTEND || b == gcb::ZWJ {
            false // GB9
        } else if b == gcb::SPACING_MARK || a == gcb::PREPEND {
            false // GB9a / GB9b
        } else if incb_state == 2 && cp.indic_conjunct_break() == incb::CONSONANT {
            false // GB9c
        } else if ep_state == 2 && cp.is_extended_pictographic() {
            false // GB11
        } else if a == gcb::RI && b == gcb::RI && (ri_count % 2 == 1) {
            false // GB12/13
        } else {
            true // GB999
        };

        if should_break {
            breaks.push(chars[i].0);
            ri_count = if b == gcb::RI { 1 } else { 0 };
        } else if b == gcb::RI {
            ri_count += 1;
        } else {
            ri_count = 0;
        }

        // Update GB11 state
        if cp.is_extended_pictographic() {
            ep_state = 1;
        } else if ep_state == 1 && b == gcb::EXTEND {
            ep_state = 1;
        } else if ep_state == 1 && b == gcb::ZWJ {
            ep_state = 2;
        } else {
            ep_state = 0;
        }

        // Update GB9c state
        match cp.indic_conjunct_break() {
            incb::CONSONANT => incb_state = 1,
            incb::LINKER if incb_state >= 1 => incb_state = 2,
            incb::EXTEND if incb_state >= 1 => {}
            _ => incb_state = 0,
        }
    }
    breaks.push(s.len());
    breaks
}

/// Counts UAX #29 extended grapheme clusters in `s`.
#[inline]
pub fn grapheme_count(s: &str) -> usize {
    let b = grapheme_breaks(s);
    b.len().saturating_sub(1)
}

/// Reverses `s` by UAX #29 extended grapheme clusters.
pub fn grapheme_reverse(s: &str) -> String {
    let breaks = grapheme_breaks(s);
    if breaks.len() <= 2 {
        return s.to_owned();
    }
    let mut out = String::with_capacity(s.len());
    for w in breaks.windows(2).rev() {
        out.push_str(&s[w[0]..w[1]]);
    }
    out
}

/// Returns UTF-8 byte boundary offsets for UAX #29 word boundaries.
pub fn word_breaks(s: &str) -> Vec<usize> {
    if s.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let n = chars.len();
    let wbs: Vec<u8> = chars.iter().map(|&(_, c)| lookup_props(c).wb).collect();

    let is_ahletter = |w: u8| w == wb::ALETTER || w == wb::HEBREW_LETTER;
    let is_midnumletq = |w: u8| w == wb::MIDNUMLET || w == wb::SINGLE_QUOTE;
    let is_ignore = |w: u8| matches!(w, wb::EXTEND | wb::FORMAT | wb::ZWJ);

    let mut breaks = Vec::with_capacity(n + 1);
    breaks.push(0);

    let mut ri_count = usize::from(wbs[0] == wb::RI);
    for i in 1..n {
        let prev_w = wbs[i - 1];
        let curr_w = wbs[i];

        // Find previous non-ignored word break class
        let mut p_idx = i - 1;
        while p_idx > 0 && is_ignore(wbs[p_idx]) {
            p_idx -= 1;
        }
        let a = wbs[p_idx];

        // Find next non-ignored word break class after i
        let mut next_idx = i + 1;
        while next_idx < n && is_ignore(wbs[next_idx]) {
            next_idx += 1;
        }
        let next_w = if next_idx < n { wbs[next_idx] } else { wb::OTHER };

        let should_break = if prev_w == wb::CR && curr_w == wb::LF {
            false // WB3
        } else if matches!(prev_w, wb::NEWLINE | wb::CR | wb::LF)
            || matches!(curr_w, wb::NEWLINE | wb::CR | wb::LF)
        {
            true // WB3a/WB3b
        } else if prev_w == wb::ZWJ && lookup_props(chars[i].1).is_extended_pictographic() {
            false // WB3c
        } else if prev_w == wb::WSEGSPACE && curr_w == wb::WSEGSPACE {
            false // WB3d
        } else if is_ignore(curr_w) {
            false // WB4
        } else if is_ahletter(a) && is_ahletter(curr_w) {
            false // WB5
        } else if is_ahletter(a) && (curr_w == wb::MIDLETTER || is_midnumletq(curr_w)) && is_ahletter(next_w) {
            false // WB6
        } else if (a == wb::MIDLETTER || is_midnumletq(a)) && is_ahletter(curr_w) && p_idx > 0 {
            let mut pp = p_idx - 1;
            while pp > 0 && is_ignore(wbs[pp]) {
                pp -= 1;
            }
            !is_ahletter(wbs[pp]) // WB7
        } else if a == wb::HEBREW_LETTER && curr_w == wb::SINGLE_QUOTE {
            false // WB7a
        } else if a == wb::HEBREW_LETTER && curr_w == wb::DOUBLE_QUOTE && next_w == wb::HEBREW_LETTER {
            false // WB7b
        } else if a == wb::NUMERIC && curr_w == wb::NUMERIC {
            false // WB8
        } else if is_ahletter(a) && curr_w == wb::NUMERIC {
            false // WB9
        } else if a == wb::NUMERIC && is_ahletter(curr_w) {
            false // WB10
        } else if a == wb::NUMERIC && (curr_w == wb::MIDNUM || is_midnumletq(curr_w)) && next_w == wb::NUMERIC {
            false // WB12
        } else if (a == wb::MIDNUM || is_midnumletq(a)) && curr_w == wb::NUMERIC && p_idx > 0 {
            let mut pp = p_idx - 1;
            while pp > 0 && is_ignore(wbs[pp]) {
                pp -= 1;
            }
            wbs[pp] != wb::NUMERIC // WB11
        } else if a == wb::KATAKANA && curr_w == wb::KATAKANA {
            false // WB13
        } else if (is_ahletter(a) || a == wb::NUMERIC || a == wb::KATAKANA || a == wb::EXTENDNUMLET)
            && curr_w == wb::EXTENDNUMLET
        {
            false // WB13a
        } else if a == wb::EXTENDNUMLET
            && (is_ahletter(curr_w) || curr_w == wb::NUMERIC || curr_w == wb::KATAKANA)
        {
            false // WB13b
        } else if a == wb::RI && curr_w == wb::RI && (ri_count % 2 == 1) {
            false // WB15/16
        } else {
            true // WB999
        };

        if should_break {
            breaks.push(chars[i].0);
            ri_count = usize::from(curr_w == wb::RI);
        } else if curr_w == wb::RI {
            ri_count += 1;
        } else if !is_ignore(curr_w) {
            ri_count = 0;
        }
    }
    breaks.push(s.len());
    breaks
}

/// Returns UTF-8 byte boundary offsets for UAX #29 sentence boundaries.
pub fn sentence_breaks(s: &str) -> Vec<usize> {
    if s.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let n = chars.len();
    let sbs: Vec<u8> = chars.iter().map(|&(_, c)| lookup_props(c).sentence_break()).collect();
    let mut breaks = Vec::with_capacity(n / 4 + 2);
    breaks.push(0);

    for i in 1..n {
        let a = sbs[i - 1];
        let b = sbs[i];
        let is_para_sep = |x: u8| matches!(x, sb::SEP | sb::CR | sb::LF);

        let should_break = if a == sb::CR && b == sb::LF {
            false // SB3
        } else if is_para_sep(a) {
            true // SB4
        } else if matches!(b, sb::EXTEND | sb::FORMAT) {
            false // SB5
        } else if a == sb::ATERM && b == sb::NUMERIC {
            false // SB6
        } else if matches!(a, sb::ATERM | sb::STERM | sb::CLOSE | sb::SP) {
            // Walk back over SP* Close* to see if preceded by ATerm or STerm
            let mut k = i - 1;
            while k > 0 && sbs[k] == sb::SP {
                k -= 1;
            }
            while k > 0 && sbs[k] == sb::CLOSE {
                k -= 1;
            }
            let term = sbs[k];
            if term == sb::STERM || term == sb::ATERM {
                if matches!(b, sb::CLOSE | sb::SP | sb::SCONTINUE | sb::ATERM | sb::STERM)
                    || is_para_sep(b)
                {
                    false
                } else if term == sb::ATERM && b == sb::LOWER {
                    false
                } else {
                    true
                }
            } else {
                false
            }
        } else {
            false
        };

        if should_break {
            breaks.push(chars[i].0);
        }
    }
    breaks.push(s.len());
    breaks
}

/// Returns UAX #14 line break opportunities with UTF-8 byte offsets.
pub fn line_breaks(s: &str) -> Vec<LineBreak> {
    if s.is_empty() {
        return Vec::new();
    }
    let chars: Vec<(usize, char)> = s.char_indices().collect();
    let n = chars.len();
    let lbs: Vec<u8> = chars.iter().map(|&(_, c)| lookup_props(c).lb).collect();
    let mut out = Vec::new();

    for i in 1..n {
        let a = lbs[i - 1];
        let b = lbs[i];
        if a == lb::CR && b == lb::LF {
            continue; // LB5
        }
        if matches!(a, lb::BK | lb::CR | lb::LF | lb::NL) {
            out.push(LineBreak {
                byte_offset: chars[i].0,
                kind: BreakKind::Mandatory,
            });
            continue;
        }
        if matches!(b, lb::BK | lb::CR | lb::LF | lb::NL | lb::SP | lb::ZW) {
            continue; // LB6/LB7
        }
        if matches!(b, lb::CM | lb::ZWJ | lb::CL | lb::CP | lb::EX | lb::IS | lb::SY | lb::WJ | lb::GL) {
            continue;
        }
        if matches!(a, lb::WJ | lb::GL | lb::OP | lb::QU) {
            continue;
        }
        if a == lb::SP || a == lb::ZW || a == lb::BA || a == lb::HY || b == lb::BB || a == lb::ID || b == lb::ID {
            out.push(LineBreak {
                byte_offset: chars[i].0,
                kind: BreakKind::Allowed,
            });
        }
    }
    out.push(LineBreak {
        byte_offset: s.len(),
        kind: BreakKind::Mandatory,
    });
    out
}

/// Terminal/monospace display width in columns (East Asian Width + combining/emoji awareness).
pub fn display_width(s: &str) -> usize {
    let mut width = 0usize;
    for ch in s.chars() {
        let u = ch as u32;
        if u < 0x20 || (0x7F..0xA0).contains(&u) {
            continue;
        }
        if u < 0x7F {
            width += 1;
            continue;
        }
        let p = lookup_props(ch);
        if matches!(p.gc, gc::MN | gc::ME | gc::CF) || p.is_default_ignorable() {
            continue;
        }
        // East Asian Width: 3 = Fullwidth (F), 5 = Wide (W)
        let eaw = p.east_asian_width();
        if eaw == 3 || eaw == 5 || p.has(crate::props::prop_flags::EMOJI_PRESENTATION) {
            width += 2;
        } else {
            width += 1;
        }
    }
    width
}

/// Returns the byte offset of the next UAX #29 grapheme cluster boundary strictly after `offset`.
pub fn next_grapheme_boundary(s: &str, offset: usize) -> usize {
    if offset >= s.len() {
        return s.len();
    }
    for b in grapheme_breaks(s) {
        if b > offset {
            return b;
        }
    }
    s.len()
}

/// Returns the byte offset of the previous UAX #29 grapheme cluster boundary strictly before `offset`.
pub fn prev_grapheme_boundary(s: &str, offset: usize) -> usize {
    if offset == 0 {
        return 0;
    }
    let mut prev = 0;
    for b in grapheme_breaks(s) {
        if b >= offset {
            return prev;
        }
        prev = b;
    }
    prev
}

/// Returns `true` if `ch` can start a Unicode UAX #31 identifier (`XID_Start` or `'_'`).
#[inline]
pub fn is_identifier_start(ch: char) -> bool {
    ch == '_' || lookup_props(ch).is_xid_start()
}

/// Returns `true` if `ch` can continue a Unicode UAX #31 identifier (`XID_Continue`).
#[inline]
pub fn is_identifier_continue(ch: char) -> bool {
    ch == '_' || lookup_props(ch).is_xid_continue()
}
