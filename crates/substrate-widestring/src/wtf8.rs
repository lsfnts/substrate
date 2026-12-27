//! Lossless WTF-8 <-> potentially ill-formed UTF-16 (WTF-16) encoding.
//!
//! WTF-8 is a superset of UTF-8 that allows unpaired UTF-16 surrogates (`U+D800..=U+DFFF`)
//! to be encoded as 3-byte sequences while forbidding adjacent high+low surrogate pairs
//! (which must be combined into a single 4-byte supplementary scalar value).

use alloc::vec::Vec;

use crate::error::Wtf8Error;
use crate::simd;

/// Encodes potentially ill-formed UTF-16 (WTF-16) into lossless WTF-8 bytes.
///
/// Valid UTF-16 produces valid UTF-8. Unpaired surrogates are encoded as 3-byte
/// WTF-8 sequences, allowing lossless round-tripping of arbitrary Windows paths.
pub fn encode_wtf8_into(src: &[u16], dst: &mut Vec<u8>) {
    dst.reserve(src.len());
    let mut i = 0;
    let len = src.len();
    while i < len {
        // SIMD fast path for ASCII runs.
        let ascii_n = simd::utf16_ascii_prefix_to_utf8(&src[i..], dst);
        i += ascii_n;
        if i >= len {
            break;
        }
        let u = src[i];
        i += 1;
        if u < 0x80 {
            dst.push(u as u8);
        } else if u < 0x800 {
            dst.push(0xC0 | ((u >> 6) as u8));
            dst.push(0x80 | ((u & 0x3F) as u8));
        } else if (0xD800..=0xDBFF).contains(&u) {
            if i < len && (0xDC00..=0xDFFF).contains(&src[i]) {
                let low = src[i];
                i += 1;
                let cp = 0x10000 + (((u as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                dst.push(0xF0 | ((cp >> 18) as u8));
                dst.push(0x80 | (((cp >> 12) & 0x3F) as u8));
                dst.push(0x80 | (((cp >> 6) & 0x3F) as u8));
                dst.push(0x80 | ((cp & 0x3F) as u8));
            } else {
                // Unpaired high surrogate -> 3-byte WTF-8 sequence.
                dst.push(0xE0 | ((u >> 12) as u8));
                dst.push(0x80 | (((u >> 6) & 0x3F) as u8));
                dst.push(0x80 | ((u & 0x3F) as u8));
            }
        } else {
            // BMP non-surrogate or unpaired low surrogate -> 3-byte sequence.
            dst.push(0xE0 | ((u >> 12) as u8));
            dst.push(0x80 | (((u >> 6) & 0x3F) as u8));
            dst.push(0x80 | ((u & 0x3F) as u8));
        }
    }
}

/// Decodes WTF-8 bytes into potentially ill-formed UTF-16 (WTF-16) code units.
///
/// Rejects overlong encodings, values > U+10FFFF, truncated sequences, and
/// non-canonical adjacent high+low surrogate 3-byte sequences.
pub fn decode_wtf8_into(src: &[u8], dst: &mut Vec<u16>) -> Result<(), Wtf8Error> {
    dst.reserve(src.len());
    let mut i = 0;
    let len = src.len();
    let mut prev_was_high_surrogate = false;

    while i < len {
        // SIMD fast path for ASCII runs.
        let ascii_n = simd::utf8_ascii_prefix_to_utf16(&src[i..], dst);
        if ascii_n > 0 {
            i += ascii_n;
            prev_was_high_surrogate = false;
            if i >= len {
                break;
            }
        }

        let b0 = src[i];
        if b0 < 0x80 {
            dst.push(b0 as u16);
            i += 1;
            prev_was_high_surrogate = false;
        } else if (0xC2..=0xDF).contains(&b0) {
            if i + 1 >= len {
                return Err(Wtf8Error::new(i));
            }
            let b1 = src[i + 1];
            if (b1 & 0xC0) != 0x80 {
                return Err(Wtf8Error::new(i));
            }
            let cp = (((b0 & 0x1F) as u16) << 6) | ((b1 & 0x3F) as u16);
            dst.push(cp);
            i += 2;
            prev_was_high_surrogate = false;
        } else if (0xE0..=0xEF).contains(&b0) {
            if i + 2 >= len {
                return Err(Wtf8Error::new(i));
            }
            let b1 = src[i + 1];
            let b2 = src[i + 2];
            if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 {
                return Err(Wtf8Error::new(i));
            }
            if b0 == 0xE0 && b1 < 0xA0 {
                return Err(Wtf8Error::new(i));
            }
            let cp = (((b0 & 0x0F) as u16) << 12)
                | (((b1 & 0x3F) as u16) << 6)
                | ((b2 & 0x3F) as u16);
            if prev_was_high_surrogate && (0xDC00..=0xDFFF).contains(&cp) {
                // Non-canonical surrogate pair in WTF-8.
                return Err(Wtf8Error::new(i));
            }
            prev_was_high_surrogate = (0xD800..=0xDBFF).contains(&cp);
            dst.push(cp);
            i += 3;
        } else if (0xF0..=0xF4).contains(&b0) {
            if i + 3 >= len {
                return Err(Wtf8Error::new(i));
            }
            let b1 = src[i + 1];
            let b2 = src[i + 2];
            let b3 = src[i + 3];
            if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 || (b3 & 0xC0) != 0x80 {
                return Err(Wtf8Error::new(i));
            }
            if (b0 == 0xF0 && b1 < 0x90) || (b0 == 0xF4 && b1 > 0x8F) {
                return Err(Wtf8Error::new(i));
            }
            let cp = (((b0 & 0x07) as u32) << 18)
                | (((b1 & 0x3F) as u32) << 12)
                | (((b2 & 0x3F) as u32) << 6)
                | ((b3 & 0x3F) as u32);
            let adj = cp - 0x10000;
            dst.push(0xD800 + ((adj >> 10) as u16));
            dst.push(0xDC00 + ((adj & 0x3FF) as u16));
            i += 4;
            prev_was_high_surrogate = false;
        } else {
            return Err(Wtf8Error::new(i));
        }
    }
    Ok(())
}
