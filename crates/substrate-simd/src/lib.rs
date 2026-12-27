// Cascading runtime-dispatched SIMD scans for `crate::json`, taken from bff-cli.
//
// Runtime ISA cascade:
// - x86_64 / x86: AVX-512BW (64 B) -> AVX2 (32 B) -> SSE2 (16 B) -> SWAR (8 B) -> Scalar
// - other:        SWAR (8 B) -> Scalar

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[derive(Clone, Copy)]
enum SimdIsa {
    Avx512Bw,
    Avx2,
    Sse2,
    Swar,
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
#[inline]
fn active_isa() -> SimdIsa {
    if std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
    {
        return SimdIsa::Avx512Bw;
    }
    if std::arch::is_x86_feature_detected!("avx2") {
        return SimdIsa::Avx2;
    }
    if std::arch::is_x86_feature_detected!("sse2") {
        return SimdIsa::Sse2;
    }
    SimdIsa::Swar
}

#[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
mod x86_kernels {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    #[target_feature(enable = "sse2")]
    pub unsafe fn find_json_escape_sse2(haystack: &[u8]) -> Option<usize> {
        let len = haystack.len();
        let ptr = haystack.as_ptr();
        let vq = _mm_set1_epi8(b'"' as i8);
        let vb = _mm_set1_epi8(b'\\' as i8);
        let vc = _mm_set1_epi8(0x1f);
        let mut i = 0;
        while i + 16 <= len {
            // SAFETY: 16 bytes are left at `i`.
            let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
            let eq_q = _mm_cmpeq_epi8(v, vq);
            let eq_b = _mm_cmpeq_epi8(v, vb);
            let lt_20 = _mm_cmpeq_epi8(_mm_min_epu8(v, vc), v);
            let mask = _mm_movemask_epi8(_mm_or_si128(_mm_or_si128(eq_q, eq_b), lt_20)) as u32;
            if mask != 0 {
                return Some(i + mask.trailing_zeros() as usize);
            }
            i += 16;
        }
        super::find_json_escape_swar(&haystack[i..]).map(|o| i + o)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn find_json_escape_avx2(haystack: &[u8]) -> Option<usize> {
        let len = haystack.len();
        let ptr = haystack.as_ptr();
        let vq = _mm256_set1_epi8(b'"' as i8);
        let vb = _mm256_set1_epi8(b'\\' as i8);
        let vc = _mm256_set1_epi8(0x1f);
        let mut i = 0;
        while i + 32 <= len {
            // SAFETY: 32 bytes are left at `i`.
            let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
            let eq_q = _mm256_cmpeq_epi8(v, vq);
            let eq_b = _mm256_cmpeq_epi8(v, vb);
            let lt_20 = _mm256_cmpeq_epi8(_mm256_min_epu8(v, vc), v);
            let mask = _mm256_movemask_epi8(_mm256_or_si256(_mm256_or_si256(eq_q, eq_b), lt_20)) as u32;
            if mask != 0 {
                return Some(i + mask.trailing_zeros() as usize);
            }
            i += 32;
        }
        // SAFETY: AVX2 has SSE2.
        unsafe { find_json_escape_sse2(&haystack[i..]) }.map(|o| i + o)
    }

    #[target_feature(enable = "avx512bw,avx512vl")]
    pub unsafe fn find_json_escape_avx512(haystack: &[u8]) -> Option<usize> {
        let len = haystack.len();
        let ptr = haystack.as_ptr();
        let vq = _mm512_set1_epi8(b'"' as i8);
        let vb = _mm512_set1_epi8(b'\\' as i8);
        let vc = _mm512_set1_epi8(0x20);
        let mut i = 0;
        while i + 64 <= len {
            // SAFETY: 64 bytes are left at `i`.
            let v = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
            let mask = _mm512_cmpeq_epi8_mask(v, vq)
                | _mm512_cmpeq_epi8_mask(v, vb)
                | _mm512_cmplt_epu8_mask(v, vc);
            if mask != 0 {
                return Some(i + mask.trailing_zeros() as usize);
            }
            i += 64;
        }
        // SAFETY: AVX-512 has AVX2.
        unsafe { find_json_escape_avx2(&haystack[i..]) }.map(|o| i + o)
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn skip_json_ws_sse2(haystack: &[u8]) -> usize {
        let len = haystack.len();
        let ptr = haystack.as_ptr();
        let vsp = _mm_set1_epi8(b' ' as i8);
        let vtb = _mm_set1_epi8(b'\t' as i8);
        let vnl = _mm_set1_epi8(b'\n' as i8);
        let vcr = _mm_set1_epi8(b'\r' as i8);
        let mut i = 0;
        while i + 16 <= len {
            // SAFETY: 16 bytes are left at `i`.
            let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
            let ws = _mm_or_si128(
                _mm_or_si128(_mm_cmpeq_epi8(v, vsp), _mm_cmpeq_epi8(v, vtb)),
                _mm_or_si128(_mm_cmpeq_epi8(v, vnl), _mm_cmpeq_epi8(v, vcr)),
            );
            let non_ws = !(_mm_movemask_epi8(ws) as u16);
            if non_ws != 0 {
                return i + non_ws.trailing_zeros() as usize;
            }
            i += 16;
        }
        i + super::skip_json_ws_scalar(&haystack[i..])
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn skip_json_ws_avx2(haystack: &[u8]) -> usize {
        let len = haystack.len();
        let ptr = haystack.as_ptr();
        let vsp = _mm256_set1_epi8(b' ' as i8);
        let vtb = _mm256_set1_epi8(b'\t' as i8);
        let vnl = _mm256_set1_epi8(b'\n' as i8);
        let vcr = _mm256_set1_epi8(b'\r' as i8);
        let mut i = 0;
        while i + 32 <= len {
            // SAFETY: 32 bytes are left at `i`.
            let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
            let ws = _mm256_or_si256(
                _mm256_or_si256(_mm256_cmpeq_epi8(v, vsp), _mm256_cmpeq_epi8(v, vtb)),
                _mm256_or_si256(_mm256_cmpeq_epi8(v, vnl), _mm256_cmpeq_epi8(v, vcr)),
            );
            let non_ws = !(_mm256_movemask_epi8(ws) as u32);
            if non_ws != 0 {
                return i + non_ws.trailing_zeros() as usize;
            }
            i += 32;
        }
        // SAFETY: AVX2 has SSE2.
        i + unsafe { skip_json_ws_sse2(&haystack[i..]) }
    }

    #[target_feature(enable = "sse2")]
    pub unsafe fn find_byte_sse2(haystack: &[u8], needle: u8) -> Option<usize> {
        let len = haystack.len();
        let ptr = haystack.as_ptr();
        let vn = _mm_set1_epi8(needle as i8);
        let mut i = 0;
        while i + 16 <= len {
            let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
            let mask = _mm_movemask_epi8(_mm_cmpeq_epi8(v, vn)) as u32;
            if mask != 0 {
                return Some(i + mask.trailing_zeros() as usize);
            }
            i += 16;
        }
        super::find_byte_swar(&haystack[i..], needle).map(|o| i + o)
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn find_byte_avx2(haystack: &[u8], needle: u8) -> Option<usize> {
        let len = haystack.len();
        let ptr = haystack.as_ptr();
        let vn = _mm256_set1_epi8(needle as i8);
        let mut i = 0;
        while i + 32 <= len {
            let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
            let mask = _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, vn)) as u32;
            if mask != 0 {
                return Some(i + mask.trailing_zeros() as usize);
            }
            i += 32;
        }
        unsafe { find_byte_sse2(&haystack[i..], needle) }.map(|o| i + o)
    }

    #[target_feature(enable = "avx512bw,avx512vl")]
    pub unsafe fn find_byte_avx512(haystack: &[u8], needle: u8) -> Option<usize> {
        let len = haystack.len();
        let ptr = haystack.as_ptr();
        let vn = _mm512_set1_epi8(needle as i8);
        let mut i = 0;
        while i + 64 <= len {
            let v = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
            let mask = _mm512_cmpeq_epi8_mask(v, vn);
            if mask != 0 {
                return Some(i + mask.trailing_zeros() as usize);
            }
            i += 64;
        }
        unsafe { find_byte_avx2(&haystack[i..], needle) }.map(|o| i + o)
    }

    #[target_feature(enable = "avx512bw,avx512vl")]
    pub unsafe fn skip_json_ws_avx512(haystack: &[u8]) -> usize {
        let len = haystack.len();
        let ptr = haystack.as_ptr();
        let vsp = _mm512_set1_epi8(b' ' as i8);
        let vtb = _mm512_set1_epi8(b'\t' as i8);
        let vnl = _mm512_set1_epi8(b'\n' as i8);
        let vcr = _mm512_set1_epi8(b'\r' as i8);
        let mut i = 0;
        while i + 64 <= len {
            // SAFETY: 64 bytes are left at `i`.
            let v = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
            let ws = _mm512_cmpeq_epi8_mask(v, vsp)
                | _mm512_cmpeq_epi8_mask(v, vtb)
                | _mm512_cmpeq_epi8_mask(v, vnl)
                | _mm512_cmpeq_epi8_mask(v, vcr);
            let non_ws = !ws;
            if non_ws != 0 {
                return i + non_ws.trailing_zeros() as usize;
            }
            i += 64;
        }
        // SAFETY: AVX-512 has AVX2.
        i + unsafe { skip_json_ws_avx2(&haystack[i..]) }
    }
}

#[inline]
fn find_json_escape_swar(haystack: &[u8]) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const SP: u64 = 0x2020_2020_2020_2020;
    let rq = (b'"' as u64) * LO;
    let rb = (b'\\' as u64) * LO;
    let len = haystack.len();
    let mut i = 0;
    while i + 8 <= len {
        let w = u64::from_le_bytes(haystack[i..i + 8].try_into().unwrap());
        let xq = w ^ rq;
        let eq_q = xq.wrapping_sub(LO) & !xq & HI;
        let xb = w ^ rb;
        let eq_b = xb.wrapping_sub(LO) & !xb & HI;
        let lo = (w | HI).wrapping_sub(SP);
        let lt_20 = !lo & !w & HI;
        let hit = eq_q | eq_b | lt_20;
        if hit != 0 {
            return Some(i + (hit.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < len {
        let b = haystack[i];
        if b == b'"' || b == b'\\' || b < 0x20 {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn skip_json_ws_scalar(haystack: &[u8]) -> usize {
    let mut i = 0;
    while i < haystack.len() && matches!(haystack[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    i
}

// Finds the first byte in `haystack` that is `"`, `\`, or a control character (< 0x20).
#[inline]
pub fn find_json_escape(haystack: &[u8]) -> Option<usize> {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        // SAFETY: `active_isa` found the instructions.
        match active_isa() {
            SimdIsa::Avx512Bw => unsafe { x86_kernels::find_json_escape_avx512(haystack) },
            SimdIsa::Avx2 => unsafe { x86_kernels::find_json_escape_avx2(haystack) },
            SimdIsa::Sse2 => unsafe { x86_kernels::find_json_escape_sse2(haystack) },
            SimdIsa::Swar => find_json_escape_swar(haystack),
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    {
        find_json_escape_swar(haystack)
    }
}

// Returns the index of the first non-JSON-whitespace byte in `haystack`.
#[inline]
pub fn skip_json_ws(haystack: &[u8]) -> usize {
    if haystack.is_empty() || !matches!(haystack[0], b' ' | b'\t' | b'\n' | b'\r') {
        return 0;
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        // SAFETY: `active_isa` found the instructions.
        match active_isa() {
            SimdIsa::Avx512Bw => unsafe { x86_kernels::skip_json_ws_avx512(haystack) },
            SimdIsa::Avx2 => unsafe { x86_kernels::skip_json_ws_avx2(haystack) },
            SimdIsa::Sse2 => unsafe { x86_kernels::skip_json_ws_sse2(haystack) },
            SimdIsa::Swar => skip_json_ws_scalar(haystack),
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    {
        skip_json_ws_scalar(haystack)
    }
}

#[inline]
fn find_byte_swar(haystack: &[u8], needle: u8) -> Option<usize> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    let rn = (needle as u64) * LO;
    let len = haystack.len();
    let mut i = 0;
    while i + 8 <= len {
        let w = u64::from_le_bytes(haystack[i..i + 8].try_into().unwrap());
        let x = w ^ rn;
        let hit = x.wrapping_sub(LO) & !x & HI;
        if hit != 0 {
            return Some(i + (hit.trailing_zeros() >> 3) as usize);
        }
        i += 8;
    }
    while i < len {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Finds the first occurrence of `needle` in `haystack` using cascading runtime SIMD
/// (`AVX-512BW -> AVX2 -> SSE2 -> SWAR -> Scalar`).
#[inline]
pub fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        match active_isa() {
            SimdIsa::Avx512Bw => unsafe { x86_kernels::find_byte_avx512(haystack, needle) },
            SimdIsa::Avx2 => unsafe { x86_kernels::find_byte_avx2(haystack, needle) },
            SimdIsa::Sse2 => unsafe { x86_kernels::find_byte_sse2(haystack, needle) },
            SimdIsa::Swar => find_byte_swar(haystack, needle),
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "x86")))]
    {
        find_byte_swar(haystack, needle)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_escape_and_ws_agree_with_scalar() {
        for len in 0..=140 {
            let mut buf = vec![b'a'; len];
            if len > 0 {
                // High UTF-8 bytes (>= 0x80) must never trigger control-char escape.
                buf[0] = 0xC3;
                if len > 1 {
                    buf[1] = 0xA9;
                }
            }
            assert_eq!(find_json_escape(&buf), None);
            assert_eq!(find_json_escape_swar(&buf), None);
            for &needle in &[b'"', b'\\', 0x00, 0x0A, 0x1F] {
                if len > 0 {
                    buf[len - 1] = needle;
                    assert_eq!(find_json_escape(&buf), Some(len - 1));
                    assert_eq!(find_json_escape_swar(&buf), Some(len - 1));
                    buf[len - 1] = b'a';
                }
            }
            let mut ws = vec![b' '; len];
            ws.extend_from_slice(b"{\"k\":1}");
            assert_eq!(skip_json_ws(&ws), len);
        }
    }
}
