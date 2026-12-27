//! UAX #15 Unicode 18.0 Normalization (NFC, NFD, NFKC, NFKD) with SIMD ASCII fast-path.

use crate::props::{
    L_BASE, N_COUNT, QuickCheck, S_BASE, S_COUNT, T_BASE, T_COUNT, V_BASE, compose_pair, find_pair,
    lookup_props, seq_slice,
};
use crate::simd::is_ascii;
use crate::ucd_data;

/// UAX #15 normalization form.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum NormForm {
    Nfc = 0,
    Nfd = 1,
    Nfkc = 2,
    Nfkd = 3,
}

#[inline]
pub(crate) fn append_nfd_char(ch: char, out: &mut Vec<char>) {
    let u = ch as u32;
    if (S_BASE..S_BASE + S_COUNT).contains(&u) {
        let s = u - S_BASE;
        out.push(char::from_u32(L_BASE + s / N_COUNT).unwrap());
        out.push(char::from_u32(V_BASE + (s % N_COUNT) / T_COUNT).unwrap());
        let t = s % T_COUNT;
        if t != 0 {
            out.push(char::from_u32(T_BASE + t).unwrap());
        }
        return;
    }
    if !lookup_props(ch).nfd_qc() {
        if let Some(packed) = find_pair(&ucd_data::NFD_DECOMP, u) {
            for &c in seq_slice(packed) {
                if let Some(ch2) = char::from_u32(c) {
                    out.push(ch2);
                }
            }
            return;
        }
    }
    out.push(ch);
}

#[inline]
pub(crate) fn append_nfkd_char(ch: char, out: &mut Vec<char>) {
    let u = ch as u32;
    if (S_BASE..S_BASE + S_COUNT).contains(&u) {
        let s = u - S_BASE;
        out.push(char::from_u32(L_BASE + s / N_COUNT).unwrap());
        out.push(char::from_u32(V_BASE + (s % N_COUNT) / T_COUNT).unwrap());
        let t = s % T_COUNT;
        if t != 0 {
            out.push(char::from_u32(T_BASE + t).unwrap());
        }
        return;
    }
    if !lookup_props(ch).nfkd_qc() {
        if let Some(packed) = find_pair(&ucd_data::NFKD_DECOMP, u) {
            for &c in seq_slice(packed) {
                if let Some(ch2) = char::from_u32(c) {
                    out.push(ch2);
                }
            }
            return;
        }
        if let Some(packed) = find_pair(&ucd_data::NFD_DECOMP, u) {
            for &c in seq_slice(packed) {
                if let Some(ch2) = char::from_u32(c) {
                    out.push(ch2);
                }
            }
            return;
        }
    }
    out.push(ch);
}

pub(crate) fn canonical_order_inplace(buf: &mut [char]) {
    let n = buf.len();
    for i in 1..n {
        let c = buf[i];
        let cc = lookup_props(c).ccc;
        if cc == 0 {
            continue;
        }
        let mut j = i;
        while j > 0 {
            let prev_cc = lookup_props(buf[j - 1]).ccc;
            if prev_cc <= cc {
                break;
            }
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = c;
    }
}

pub(crate) fn canonical_compose_inplace(buf: &mut Vec<char>) {
    let n = buf.len();
    if n < 2 {
        return;
    }
    let mut starter_pos: Option<usize> = None;
    let mut last_ccc: i16 = -1;
    let mut write_pos: usize = 0;

    for i in 0..n {
        let ch = buf[i];
        let ccc = lookup_props(ch).ccc;
        if let Some(sp) = starter_pos {
            if last_ccc < 0 || last_ccc < ccc as i16 {
                if let Some(comp) = compose_pair(buf[sp], ch) {
                    buf[sp] = comp;
                    continue;
                }
            }
        }
        if ccc == 0 {
            starter_pos = Some(write_pos);
            last_ccc = -1;
        } else {
            last_ccc = ccc as i16;
        }
        buf[write_pos] = ch;
        write_pos += 1;
    }
    buf.truncate(write_pos);
}

/// Fast SIMD-accelerated check for whether `s` is already normalized in `form`.
pub fn is_normalized(s: &str, form: NormForm) -> bool {
    if is_ascii(s.as_bytes()) {
        return true;
    }
    let mut prev_ccc = 0u8;
    let mut saw_maybe = false;
    for ch in s.chars() {
        let p = lookup_props(ch);
        if p.ccc != 0 && prev_ccc > p.ccc {
            return false;
        }
        prev_ccc = p.ccc;
        match form {
            NormForm::Nfd => {
                if !p.nfd_qc() {
                    return false;
                }
            }
            NormForm::Nfkd => {
                if !p.nfkd_qc() {
                    return false;
                }
            }
            NormForm::Nfc => match p.nfc_qc() {
                QuickCheck::No => return false,
                QuickCheck::Maybe => saw_maybe = true,
                QuickCheck::Yes => {}
            },
            NormForm::Nfkc => match p.nfkc_qc() {
                QuickCheck::No => return false,
                QuickCheck::Maybe => saw_maybe = true,
                QuickCheck::Yes => {}
            },
        }
    }
    if !saw_maybe {
        return true;
    }
    normalize(s, form) == s
}

/// Normalizes `s` into UAX #15 `form` (NFC, NFD, NFKC, or NFKD).
pub fn normalize(s: &str, form: NormForm) -> String {
    if is_ascii(s.as_bytes()) {
        return s.to_owned();
    }
    let mut buf = Vec::with_capacity(s.len() + (s.len() >> 2));
    let compat = matches!(form, NormForm::Nfkc | NormForm::Nfkd);
    if compat {
        for ch in s.chars() {
            append_nfkd_char(ch, &mut buf);
        }
    } else {
        for ch in s.chars() {
            append_nfd_char(ch, &mut buf);
        }
    }
    canonical_order_inplace(&mut buf);
    if matches!(form, NormForm::Nfc | NormForm::Nfkc) {
        canonical_compose_inplace(&mut buf);
    }
    buf.into_iter().collect()
}
