//! Full Unicode 18.0 case mapping, locale-aware case folding, natural comparison,
//! and accent-insensitive search in 100% pure Rust.

use std::cmp::Ordering;

use crate::norm::append_nfd_char;
use crate::props::{find_pair, find_simple_case, gc, lookup_props, seq_slice};
use crate::simd::{is_ascii, to_lower_ascii, to_upper_ascii};
use crate::ucd_data;

/// Locale for contextual Unicode 18.0 case mapping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum CaseLocale {
    #[default]
    Default = 0,
    /// Turkish / Azeri (`tr`, `az`).
    Turkish = 1,
    /// Lithuanian (`lt`).
    Lithuanian = 2,
    /// Greek (`el`).
    Greek = 3,
}

#[inline]
pub fn to_lower_simple(ch: char) -> char {
    let u = ch as u32;
    if u < 0x80 {
        return ch.to_ascii_lowercase();
    }
    if !lookup_props(ch).is_cased() {
        return ch;
    }
    find_simple_case(u)
        .and_then(|e| char::from_u32(e.lo))
        .unwrap_or(ch)
}

#[inline]
pub fn to_upper_simple(ch: char) -> char {
    let u = ch as u32;
    if u < 0x80 {
        return ch.to_ascii_uppercase();
    }
    if !lookup_props(ch).is_cased() {
        return ch;
    }
    find_simple_case(u)
        .and_then(|e| char::from_u32(e.up))
        .unwrap_or(ch)
}

#[inline]
pub fn to_title_simple(ch: char) -> char {
    let u = ch as u32;
    if u < 0x80 {
        return ch.to_ascii_uppercase();
    }
    if !lookup_props(ch).is_cased() {
        return ch;
    }
    find_simple_case(u)
        .and_then(|e| char::from_u32(e.ti))
        .unwrap_or(ch)
}

#[inline]
pub fn fold_case_simple(ch: char) -> char {
    let u = ch as u32;
    if u < 0x80 {
        return ch.to_ascii_lowercase();
    }
    if !lookup_props(ch).is_cased() {
        return ch;
    }
    find_simple_case(u)
        .and_then(|e| char::from_u32(e.fold))
        .unwrap_or(ch)
}

fn is_final_sigma(chars: &[char], idx: usize) -> bool {
    let mut has_cased_before = false;
    let mut i = idx;
    while i > 0 {
        i -= 1;
        let p = lookup_props(chars[i]);
        if p.is_case_ignorable() {
            continue;
        }
        has_cased_before = p.is_cased();
        break;
    }
    if !has_cased_before {
        return false;
    }
    for &ch in &chars[idx + 1..] {
        let p = lookup_props(ch);
        if p.is_case_ignorable() {
            continue;
        }
        return !p.is_cased();
    }
    true
}

/// Full Unicode 18.0 lowercase conversion with SIMD ASCII fast-path and locale rules.
pub fn to_lower(s: &str, locale: CaseLocale) -> String {
    if locale == CaseLocale::Default && is_ascii(s.as_bytes()) {
        let mut out = vec![0u8; s.len()];
        to_lower_ascii(s.as_bytes(), &mut out);
        return String::from_utf8(out).expect("ASCII is valid UTF-8");
    }
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        let u = ch as u32;
        if locale == CaseLocale::Turkish {
            if ch == 'İ' {
                out.push('i');
                i += 1;
                continue;
            }
            if ch == 'I' {
                if chars.get(i + 1) == Some(&'\u{0307}') {
                    out.push('i');
                    i += 2;
                } else {
                    out.push('ı');
                    i += 1;
                }
                continue;
            }
        }
        if ch == 'Σ' {
            out.push(if is_final_sigma(&chars, i) { 'ς' } else { 'σ' });
            i += 1;
            continue;
        }
        if let Some(packed) = find_pair(&ucd_data::FULL_LOWER, u) {
            for &c in seq_slice(packed) {
                if let Some(ch2) = char::from_u32(c) {
                    out.push(ch2);
                }
            }
        } else {
            out.push(to_lower_simple(ch));
        }
        i += 1;
    }
    out
}

/// Full Unicode 18.0 uppercase conversion with SIMD ASCII fast-path and locale rules.
pub fn to_upper(s: &str, locale: CaseLocale) -> String {
    if locale == CaseLocale::Default && is_ascii(s.as_bytes()) {
        let mut out = vec![0u8; s.len()];
        to_upper_ascii(s.as_bytes(), &mut out);
        return String::from_utf8(out).expect("ASCII is valid UTF-8");
    }
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        let u = ch as u32;
        if locale == CaseLocale::Turkish && ch == 'i' {
            out.push('İ');
            continue;
        }
        if let Some(packed) = find_pair(&ucd_data::FULL_UPPER, u) {
            for &c in seq_slice(packed) {
                if let Some(ch2) = char::from_u32(c) {
                    out.push(ch2);
                }
            }
        } else {
            out.push(to_upper_simple(ch));
        }
    }
    out
}

/// Full Unicode 18.0 titlecase conversion.
pub fn to_title(s: &str, locale: CaseLocale) -> String {
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    let mut in_word = false;
    for (i, &ch) in chars.iter().enumerate() {
        let p = lookup_props(ch);
        if p.is_cased() {
            if !in_word {
                if locale == CaseLocale::Turkish && ch == 'i' {
                    out.push('İ');
                } else if let Some(packed) = find_pair(&ucd_data::FULL_TITLE, ch as u32) {
                    for &c in seq_slice(packed) {
                        if let Some(ch2) = char::from_u32(c) {
                            out.push(ch2);
                        }
                    }
                } else {
                    out.push(to_title_simple(ch));
                }
                in_word = true;
            } else if ch == 'Σ' && is_final_sigma(&chars, i) {
                out.push('ς');
            } else if locale == CaseLocale::Turkish && ch == 'I' {
                out.push('ı');
            } else if locale == CaseLocale::Turkish && ch == 'İ' {
                out.push('i');
            } else {
                out.push(to_lower_simple(ch));
            }
        } else {
            if !p.is_case_ignorable() {
                in_word = false;
            }
            out.push(ch);
        }
    }
    out
}

/// Full Unicode 18.0 case folding (`ß -> ss`, `Σ/σ/ς -> σ`, optional Turkic `İ -> i`, `I -> ı`).
pub fn fold_case(s: &str, turkic: bool) -> String {
    if !turkic && is_ascii(s.as_bytes()) {
        let mut out = vec![0u8; s.len()];
        to_lower_ascii(s.as_bytes(), &mut out);
        return String::from_utf8(out).expect("ASCII is valid UTF-8");
    }
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        append_fold_char(ch, turkic, &mut out);
    }
    out
}

#[inline]
pub fn append_fold_char(ch: char, turkic: bool, out: &mut String) {
    if turkic {
        if ch == 'I' {
            out.push('ı');
            return;
        }
        if ch == 'İ' {
            out.push('i');
            return;
        }
    }
    match ch {
        'ß' | 'ẞ' => out.push_str("ss"),
        'ﬀ' => out.push_str("ff"),
        'ﬁ' => out.push_str("fi"),
        'ﬂ' => out.push_str("fl"),
        'ﬃ' => out.push_str("ffi"),
        'ﬄ' => out.push_str("ffl"),
        'ﬅ' | 'ﬆ' => out.push_str("st"),
        'İ' => {
            out.push('i');
            out.push('\u{0307}');
        }
        _ => out.push(fold_case_simple(ch)),
    }
}

/// Case-folded Unicode 18.0 lexicographical comparison.
pub fn compare_casefold(a: &str, b: &str, turkic: bool) -> Ordering {
    fold_case(a, turkic).cmp(&fold_case(b, turkic))
}

/// Natural numeric-aware comparison (e.g. `"file2.rs"` < `"file10.rs"`).
pub fn natural_compare(a: &str, b: &str, case_sensitive: bool, _file_mode: bool) -> Ordering {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut ia = 0;
    let mut ib = 0;

    while ia < ab.len() && ib < bb.len() {
        if ab[ia].is_ascii_digit() && bb[ib].is_ascii_digit() {
            let sa = ia;
            while ia < ab.len() && ab[ia] == b'0' {
                ia += 1;
            }
            let na_start = ia;
            while ia < ab.len() && ab[ia].is_ascii_digit() {
                ia += 1;
            }
            let sb = ib;
            while ib < bb.len() && bb[ib] == b'0' {
                ib += 1;
            }
            let nb_start = ib;
            while ib < bb.len() && bb[ib].is_ascii_digit() {
                ib += 1;
            }
            let da = &ab[na_start..ia];
            let db = &bb[nb_start..ib];
            match da.len().cmp(&db.len()).then_with(|| da.cmp(db)) {
                Ordering::Equal => {
                    let za = na_start - sa;
                    let zb = nb_start - sb;
                    if za != zb {
                        return za.cmp(&zb);
                    }
                }
                ord => return ord,
            }
        } else {
            let ca = a[ia..].chars().next().unwrap();
            let cb = b[ib..].chars().next().unwrap();
            let ord = if case_sensitive {
                ca.cmp(&cb)
            } else {
                fold_case_simple(ca).cmp(&fold_case_simple(cb))
            };
            if ord != Ordering::Equal {
                return ord;
            }
            ia += ca.len_utf8();
            ib += cb.len_utf8();
        }
    }
    ab.len().cmp(&bb.len())
}

/// Strips combining marks (NFD + remove `Mn`/`Me`) and case-folds a string,
/// returning the stripped characters and their original codepoint indices.
pub fn accent_fold_with_cp_map(s: &str) -> (Vec<char>, Vec<usize>) {
    let mut folded = Vec::with_capacity(s.len());
    let mut cp_map = Vec::with_capacity(s.len());
    let mut nfd_tmp = Vec::with_capacity(4);
    for (cp_idx, ch) in s.chars().enumerate() {
        nfd_tmp.clear();
        append_nfd_char(ch, &mut nfd_tmp);
        for &c in &nfd_tmp {
            let g = lookup_props(c).gc;
            if g == gc::MN || g == gc::ME {
                continue;
            }
            let mut f = String::new();
            append_fold_char(c, false, &mut f);
            for fc in f.chars() {
                folded.push(fc);
                cp_map.push(cp_idx);
            }
        }
    }
    (folded, cp_map)
}

/// Accent-insensitive and case-insensitive substring search returning the starting codepoint index.
pub fn find_accent_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    let (n_chars, _) = accent_fold_with_cp_map(needle);
    if n_chars.is_empty() {
        return Some(0);
    }
    let (h_chars, h_map) = accent_fold_with_cp_map(haystack);
    if n_chars.len() > h_chars.len() {
        return None;
    }
    for i in 0..=(h_chars.len() - n_chars.len()) {
        if h_chars[i..i + n_chars.len()] == n_chars[..] {
            return Some(h_map[i]);
        }
    }
    None
}
