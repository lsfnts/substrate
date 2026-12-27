//! SIMD- and SWAR-accelerated primitives for `substrate-serde`, built on `substrate-simd`.
//!
//! - Cascading SIMD JSON/text string escaping (`AVX-512BW -> AVX2 -> SSE2 -> SWAR`)
//! - Cascading SIMD whitespace skipping (`AVX-512BW -> AVX2 -> SSE2 -> Scalar`)
//! - Two-digit LUT stack integer formatting (`fmt_u64`, `fmt_i64` — replaces `itoa`)
//! - SWAR 8-digit decimal integer parsing (`parse_u64_fast`, `parse_i64_fast`)

pub use substrate_simd::{find_json_escape, skip_json_ws};

const DEC_DIGITS_LUT: &[u8; 200] = b"\
    0001020304050607080910111213141516171819\
    2021222324252627282930313233343536373839\
    4041424344454647484950515253545556575859\
    6061626364656667686970717273747576777879\
    8081828384858687888990919293949596979899";

/// Fast stack-buffered unsigned decimal formatter (no `std::fmt`, no heap allocation).
#[inline]
pub fn write_u64(mut n: u64, out: &mut String) {
    let mut buf = [0u8; 20];
    let mut idx = buf.len();
    while n >= 100 {
        let rem = ((n % 100) as usize) * 2;
        n /= 100;
        idx -= 2;
        buf[idx] = DEC_DIGITS_LUT[rem];
        buf[idx + 1] = DEC_DIGITS_LUT[rem + 1];
    }
    if n < 10 {
        idx -= 1;
        buf[idx] = b'0' + n as u8;
    } else {
        let rem = (n as usize) * 2;
        idx -= 2;
        buf[idx] = DEC_DIGITS_LUT[rem];
        buf[idx + 1] = DEC_DIGITS_LUT[rem + 1];
    }
    // SAFETY: `buf[idx..]` contains only ASCII digits `'0'..='9'`.
    out.push_str(unsafe { std::str::from_utf8_unchecked(&buf[idx..]) });
}

/// Fast stack-buffered signed decimal formatter (no `std::fmt`, no heap allocation).
#[inline]
pub fn write_i64(n: i64, out: &mut String) {
    if n < 0 {
        out.push('-');
        write_u64(n.unsigned_abs(), out);
    } else {
        write_u64(n as u64, out);
    }
}

/// SWAR 8-digit chunk parser: parses 8 ASCII decimal digits in 4 ALU ops without branches.
#[inline]
fn parse_8_digits_swar(chunk: [u8; 8]) -> Option<u64> {
    let mut val = u64::from_le_bytes(chunk);
    // Check every byte is in `'0'..='9'` (0x30..=0x39).
    let sub = val.wrapping_sub(0x3030_3030_3030_3030);
    let add = val.wrapping_add(0x4646_4646_4646_4646); // 0x7F - 0x39 = 0x46
    if ((sub | add) & 0x8080_8080_8080_8080) != 0 {
        return None;
    }
    val = sub;
    val = (val & 0x0F0F_0F0F_0F0F_0F0F).wrapping_mul(2561) >> 8;
    val = (val & 0x00FF_00FF_00FF_00FF).wrapping_mul(6553601) >> 16;
    val = (val & 0x0000_FFFF_0000_FFFF).wrapping_mul(42949672960001) >> 32;
    Some(val)
}

/// Fast unsigned integer parser using SWAR 8-digit chunks with overflow checking.
#[inline]
pub fn parse_u64_fast(bytes: &[u8]) -> Option<u64> {
    if bytes.is_empty() || bytes.len() > 20 {
        return None;
    }
    let mut acc: u64 = 0;
    let mut i = 0usize;
    while i + 8 <= bytes.len() && i < 16 {
        let chunk: [u8; 8] = bytes[i..i + 8].try_into().ok()?;
        let v = parse_8_digits_swar(chunk)?;
        acc = acc.checked_mul(100_000_000)?.checked_add(v)?;
        i += 8;
    }
    while i < bytes.len() {
        let d = bytes[i].wrapping_sub(b'0');
        if d > 9 {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add(d as u64)?;
        i += 1;
    }
    Some(acc)
}

/// Fast signed integer parser using SWAR 8-digit chunks.
#[inline]
pub fn parse_i64_fast(bytes: &[u8]) -> Option<i64> {
    if bytes.is_empty() {
        return None;
    }
    if bytes[0] == b'-' {
        let u = parse_u64_fast(&bytes[1..])?;
        if u == (i64::MIN as u64) {
            Some(i64::MIN)
        } else if u <= i64::MAX as u64 {
            Some(-(u as i64))
        } else {
            None
        }
    } else {
        let u = parse_u64_fast(bytes)?;
        i64::try_from(u).ok()
    }
}

/// Writes `s` as a JSON-escaped quoted string using `substrate-simd` (`AVX-512BW -> AVX2 -> SSE2 -> SWAR`).
#[inline]
pub fn write_escaped_json_str(s: &str, out: &mut String) {
    out.push('"');
    let bytes = s.as_bytes();
    let mut start = 0usize;
    while start < bytes.len() {
        match find_json_escape(&bytes[start..]) {
            None => {
                out.push_str(&s[start..]);
                break;
            }
            Some(rel) => {
                let idx = start + rel;
                if idx > start {
                    out.push_str(&s[start..idx]);
                }
                match bytes[idx] {
                    b'"' => out.push_str("\\\""),
                    b'\\' => out.push_str("\\\\"),
                    b'\x08' => out.push_str("\\b"),
                    b'\x0c' => out.push_str("\\f"),
                    b'\n' => out.push_str("\\n"),
                    b'\r' => out.push_str("\\r"),
                    b'\t' => out.push_str("\\t"),
                    c => {
                        const HEX: &[u8; 16] = b"0123456789abcdef";
                        out.push_str("\\u00");
                        out.push(HEX[(c >> 4) as usize] as char);
                        out.push(HEX[(c & 0x0f) as usize] as char);
                    }
                }
                start = idx + 1;
            }
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_int_format_and_parse_roundtrip() {
        for v in [
            0u64,
            1,
            9,
            10,
            99,
            100,
            999_999,
            12_345_678,
            123_456_789,
            9_999_999_999_999_999,
            u64::MAX,
        ] {
            let mut s = String::new();
            write_u64(v, &mut s);
            assert_eq!(s, v.to_string());
            assert_eq!(parse_u64_fast(s.as_bytes()), Some(v));
        }
        for v in [i64::MIN, -123_456_789_012_345, -42, -1, 0, 42, i64::MAX] {
            let mut s = String::new();
            write_i64(v, &mut s);
            assert_eq!(s, v.to_string());
            assert_eq!(parse_i64_fast(s.as_bytes()), Some(v));
        }
        assert_eq!(parse_u64_fast(b"1234567a"), None);
        assert_eq!(parse_u64_fast(b"18446744073709551616"), None);
    }

    #[test]
    fn simd_escaped_json_str() {
        let mut out = String::new();
        let long = format!("{}line1\n\"quoted\"\\end", "a".repeat(128));
        write_escaped_json_str(&long, &mut out);
        assert_eq!(out, format!("\"{}line1\\n\\\"quoted\\\"\\\\end\"", "a".repeat(128)));
    }
}
