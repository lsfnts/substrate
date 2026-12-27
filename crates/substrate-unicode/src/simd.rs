//! Runtime-dispatched cascading multi-ISA SIMD byte/text kernels in 100% pure Rust.
//!
//! Dispatch hierarchy:
//! - `x86_64`: `AVX-512BW (64 B/iter) -> AVX2 (32 B/iter) -> SSE4.2 (16 B/iter) -> Scalar`
//! - `aarch64`: `NEON (16 B/iter) -> Scalar`
//! - Other targets: `Scalar` (SWAR 8-byte word fast paths)

use std::sync::OnceLock;

/// Active runtime SIMD tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdTier {
    Scalar,
    Sse42,
    Avx2,
    Avx512,
    Neon,
}

impl SimdTier {
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "Scalar",
            Self::Sse42 => "SSE4.2",
            Self::Avx2 => "AVX2",
            Self::Avx512 => "AVX-512BW",
            Self::Neon => "NEON",
        }
    }
}

static ACTIVE_TIER: OnceLock<SimdTier> = OnceLock::new();

/// Detects and caches the widest SIMD ISA supported by the current CPU at runtime.
#[inline]
pub fn active_tier() -> SimdTier {
    *ACTIVE_TIER.get_or_init(|| {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512bw") && std::is_x86_feature_detected!("avx512vl") {
                return SimdTier::Avx512;
            }
            if std::is_x86_feature_detected!("avx2") {
                return SimdTier::Avx2;
            }
            if std::is_x86_feature_detected!("sse4.2") {
                return SimdTier::Sse42;
            }
            SimdTier::Scalar
        }
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                return SimdTier::Neon;
            }
            SimdTier::Scalar
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            SimdTier::Scalar
        }
    })
}

/// Returns the human-readable name of the active SIMD ISA tier.
#[inline]
pub fn active_simd_isa() -> &'static str {
    active_tier().name()
}

// =============================================================================
// is_ascii (cascading SIMD + SWAR scalar)
// =============================================================================

#[inline]
fn is_ascii_scalar(bytes: &[u8]) -> bool {
    let mut i = 0;
    let n = bytes.len();
    while i + 8 <= n {
        let word = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
        if (word & 0x8080_8080_8080_8080) != 0 {
            return false;
        }
        i += 8;
    }
    while i < n {
        if bytes[i] >= 0x80 {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn is_ascii_sse42(bytes: &[u8]) -> bool {
    use std::arch::x86_64::*;
    let mut i = 0;
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    while i + 16 <= n {
        let v = unsafe { _mm_loadu_si128(ptr.add(i).cast()) };
        if _mm_movemask_epi8(v) != 0 {
            return false;
        }
        i += 16;
    }
    is_ascii_scalar(&bytes[i..])
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn is_ascii_avx2(bytes: &[u8]) -> bool {
    use std::arch::x86_64::*;
    let mut i = 0;
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        if _mm256_movemask_epi8(v) != 0 {
            return false;
        }
        i += 32;
    }
    unsafe { is_ascii_sse42(&bytes[i..]) }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn is_ascii_neon(bytes: &[u8]) -> bool {
    use std::arch::aarch64::*;
    let mut i = 0;
    let n = bytes.len();
    let ptr = bytes.as_ptr();
    let high = vdupq_n_u8(0x80);
    while i + 16 <= n {
        let v = unsafe { vld1q_u8(ptr.add(i)) };
        let masked = vandq_u8(v, high);
        if vmaxvq_u8(masked) != 0 {
            return false;
        }
        i += 16;
    }
    is_ascii_scalar(&bytes[i..])
}

/// Returns `true` iff every byte in `bytes` is ASCII (`< 0x80`).
#[inline]
pub fn is_ascii(bytes: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        match active_tier() {
            SimdTier::Avx512 | SimdTier::Avx2 if bytes.len() >= 32 => {
                return unsafe { is_ascii_avx2(bytes) };
            }
            SimdTier::Avx512 | SimdTier::Avx2 | SimdTier::Sse42 if bytes.len() >= 16 => {
                return unsafe { is_ascii_sse42(bytes) };
            }
            _ => {}
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if active_tier() == SimdTier::Neon && bytes.len() >= 16 {
            return unsafe { is_ascii_neon(bytes) };
        }
    }
    is_ascii_scalar(bytes)
}

/// Strict UTF-8 validation with SIMD ASCII fast-path.
#[inline]
pub fn validate_utf8(bytes: &[u8]) -> bool {
    if is_ascii(bytes) {
        return true;
    }
    std::str::from_utf8(bytes).is_ok()
}

// =============================================================================
// find_byte & find_byte_ci (cascading SIMD byte search for regex prefiltering)
// =============================================================================

#[inline]
fn find_byte_scalar(haystack: &[u8], needle: u8) -> Option<usize> {
    haystack.iter().position(|&b| b == needle)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn find_byte_sse42(haystack: &[u8], needle: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let mut i = 0;
    let n = haystack.len();
    let ptr = haystack.as_ptr();
    let v_needle = _mm_set1_epi8(needle as i8);
    while i + 16 <= n {
        let chunk = unsafe { _mm_loadu_si128(ptr.add(i).cast()) };
        let cmp = _mm_cmpeq_epi8(chunk, v_needle);
        let mask = _mm_movemask_epi8(cmp) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    find_byte_scalar(&haystack[i..], needle).map(|off| i + off)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_byte_avx2(haystack: &[u8], needle: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let mut i = 0;
    let n = haystack.len();
    let ptr = haystack.as_ptr();
    let v_needle = _mm256_set1_epi8(needle as i8);
    while i + 32 <= n {
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let cmp = _mm256_cmpeq_epi8(chunk, v_needle);
        let mask = _mm256_movemask_epi8(cmp) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    unsafe { find_byte_sse42(&haystack[i..], needle) }.map(|off| i + off)
}

/// Finds the first occurrence of `needle` in `haystack` using cascading SIMD.
#[inline]
pub fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        match active_tier() {
            SimdTier::Avx512 if haystack.len() >= 64 => {
                return unsafe { find_byte_avx512(haystack, needle) };
            }
            SimdTier::Avx512 | SimdTier::Avx2 if haystack.len() >= 32 => {
                return unsafe { find_byte_avx2(haystack, needle) };
            }
            SimdTier::Avx512 | SimdTier::Avx2 | SimdTier::Sse42 if haystack.len() >= 16 => {
                return unsafe { find_byte_sse42(haystack, needle) };
            }
            _ => {}
        }
    }
    find_byte_scalar(haystack, needle)
}

/// Finds the first occurrence of `needle` (ASCII case-insensitively) in `haystack`.
#[inline]
pub fn find_byte_ci(haystack: &[u8], ascii_needle: u8) -> Option<usize> {
    let lo = ascii_needle.to_ascii_lowercase();
    let hi = ascii_needle.to_ascii_uppercase();
    if lo == hi {
        return find_byte(haystack, lo);
    }
    #[cfg(target_arch = "x86_64")]
    {
        match active_tier() {
            SimdTier::Avx512 | SimdTier::Avx2 if haystack.len() >= 32 => {
                return unsafe { find_two_bytes_avx2(haystack, lo, hi) };
            }
            SimdTier::Avx512 | SimdTier::Avx2 | SimdTier::Sse42 if haystack.len() >= 16 => {
                return unsafe { find_two_bytes_sse42(haystack, lo, hi) };
            }
            _ => {}
        }
    }
    haystack.iter().position(|&b| b == lo || b == hi)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn find_two_bytes_sse42(haystack: &[u8], a: u8, b: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let mut i = 0;
    let n = haystack.len();
    let ptr = haystack.as_ptr();
    let va = _mm_set1_epi8(a as i8);
    let vb = _mm_set1_epi8(b as i8);
    while i + 16 <= n {
        let chunk = unsafe { _mm_loadu_si128(ptr.add(i).cast()) };
        let cmp = _mm_or_si128(_mm_cmpeq_epi8(chunk, va), _mm_cmpeq_epi8(chunk, vb));
        let mask = _mm_movemask_epi8(cmp) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    haystack[i..].iter().position(|&x| x == a || x == b).map(|off| i + off)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_two_bytes_avx2(haystack: &[u8], a: u8, b: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let mut i = 0;
    let n = haystack.len();
    let ptr = haystack.as_ptr();
    let va = _mm256_set1_epi8(a as i8);
    let vb = _mm256_set1_epi8(b as i8);
    while i + 32 <= n {
        let chunk = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let cmp = _mm256_or_si256(_mm256_cmpeq_epi8(chunk, va), _mm256_cmpeq_epi8(chunk, vb));
        let mask = _mm256_movemask_epi8(cmp) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    unsafe { find_two_bytes_sse42(&haystack[i..], a, b) }.map(|off| i + off)
}

/// Vectorized ASCII lowercase conversion into `dst` (must have `dst.len() == src.len()`).
pub fn to_lower_ascii(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(active_tier(), SimdTier::Avx512 | SimdTier::Avx2) && src.len() >= 32 {
            unsafe { to_lower_ascii_avx2(src, dst) };
            return;
        }
    }
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = s.to_ascii_lowercase();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn to_lower_ascii_avx2(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let mut i = 0;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let v_a = _mm256_set1_epi8((b'A' as i8).wrapping_sub(1));
    let v_z = _mm256_set1_epi8((b'Z' as i8).wrapping_add(1));
    let v_32 = _mm256_set1_epi8(32);
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(sp.add(i).cast()) };
        let mask = _mm256_and_si256(_mm256_cmpgt_epi8(v, v_a), _mm256_cmpgt_epi8(v_z, v));
        let out = _mm256_or_si256(v, _mm256_and_si256(mask, v_32));
        unsafe { _mm256_storeu_si256(dp.add(i).cast(), out) };
        i += 32;
    }
    while i < n {
        dst[i] = src[i].to_ascii_lowercase();
        i += 1;
    }
}

/// Vectorized ASCII uppercase conversion into `dst` (must have `dst.len() == src.len()`).
pub fn to_upper_ascii(src: &[u8], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "x86_64")]
    {
        if matches!(active_tier(), SimdTier::Avx512 | SimdTier::Avx2) && src.len() >= 32 {
            unsafe { to_upper_ascii_avx2(src, dst) };
            return;
        }
    }
    for (s, d) in src.iter().zip(dst.iter_mut()) {
        *d = s.to_ascii_uppercase();
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn to_upper_ascii_avx2(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let n = src.len();
    let mut i = 0;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let v_a = _mm256_set1_epi8((b'a' as i8).wrapping_sub(1));
    let v_z = _mm256_set1_epi8((b'z' as i8).wrapping_add(1));
    let v_32 = _mm256_set1_epi8(32);
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(sp.add(i).cast()) };
        let mask = _mm256_and_si256(_mm256_cmpgt_epi8(v, v_a), _mm256_cmpgt_epi8(v_z, v));
        let out = _mm256_andnot_si256(_mm256_and_si256(mask, v_32), v);
        unsafe { _mm256_storeu_si256(dp.add(i).cast(), out) };
        i += 32;
    }
    while i < n {
        dst[i] = src[i].to_ascii_uppercase();
        i += 1;
    }
}

/// Cascading multi-ISA SIMD substring search (`memmem`) using simultaneous
/// first-byte + last-byte vector masking (64 bytes/iter on AVX-512BW, 32 on AVX2).
pub fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    let nlen = needle.len();
    if nlen == 0 {
        return Some(0);
    }
    if nlen == 1 {
        return find_byte(haystack, needle[0]);
    }
    if nlen > haystack.len() {
        return None;
    }

    #[cfg(target_arch = "x86_64")]
    {
        match active_tier() {
            SimdTier::Avx512 if haystack.len() >= nlen + 63 => {
                return unsafe { find_subslice_avx512(haystack, needle) };
            }
            SimdTier::Avx512 | SimdTier::Avx2 if haystack.len() >= nlen + 31 => {
                return unsafe { find_subslice_avx2(haystack, needle) };
            }
            _ => {}
        }
    }

    find_subslice_scalar(haystack, needle, 0)
}

#[inline]
fn find_subslice_scalar(haystack: &[u8], needle: &[u8], mut start: usize) -> Option<usize> {
    let nlen = needle.len();
    let limit = haystack.len() - nlen + 1;
    let first = needle[0];
    let last = needle[nlen - 1];
    while start < limit {
        let rel = find_byte(&haystack[start..limit], first)?;
        let pos = start + rel;
        if haystack[pos + nlen - 1] == last && haystack[pos + 1..pos + nlen - 1] == needle[1..nlen - 1] {
            return Some(pos);
        }
        start = pos + 1;
    }
    None
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn find_subslice_avx512(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    use std::arch::x86_64::*;
    let nlen = needle.len();
    let limit = haystack.len() - nlen + 1;
    let ptr = haystack.as_ptr();
    let v_first = _mm512_set1_epi8(needle[0] as i8);
    let v_last = _mm512_set1_epi8(needle[nlen - 1] as i8);
    let inner = &needle[1..nlen - 1];
    let mut i = 0usize;
    while i + 64 <= limit {
        let b0 = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let b1 = unsafe { _mm512_loadu_si512(ptr.add(i + nlen - 1).cast()) };
        let mut mask = _mm512_cmpeq_epi8_mask(b0, v_first) & _mm512_cmpeq_epi8_mask(b1, v_last);
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            let pos = i + tz;
            if haystack[pos + 1..pos + nlen - 1] == *inner {
                return Some(pos);
            }
            mask &= mask - 1;
        }
        i += 64;
    }
    find_subslice_scalar(haystack, needle, i)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_subslice_avx2(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    use std::arch::x86_64::*;
    let nlen = needle.len();
    let limit = haystack.len() - nlen + 1;
    let ptr = haystack.as_ptr();
    let v_first = _mm256_set1_epi8(needle[0] as i8);
    let v_last = _mm256_set1_epi8(needle[nlen - 1] as i8);
    let inner = &needle[1..nlen - 1];
    let mut i = 0usize;
    while i + 32 <= limit {
        let b0 = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let b1 = unsafe { _mm256_loadu_si256(ptr.add(i + nlen - 1).cast()) };
        let eq = _mm256_and_si256(_mm256_cmpeq_epi8(b0, v_first), _mm256_cmpeq_epi8(b1, v_last));
        let mut mask = _mm256_movemask_epi8(eq) as u32;
        while mask != 0 {
            let tz = mask.trailing_zeros() as usize;
            let pos = i + tz;
            if haystack[pos + 1..pos + nlen - 1] == *inner {
                return Some(pos);
            }
            mask &= mask - 1;
        }
        i += 32;
    }
    find_subslice_scalar(haystack, needle, i)
}

/// Cascading SIMD search for the first occurrence of either `b0` or `b1`.
pub fn find_any_byte2(haystack: &[u8], b0: u8, b1: u8) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        match active_tier() {
            SimdTier::Avx512 if haystack.len() >= 64 => {
                return unsafe { find_any_byte2_avx512(haystack, b0, b1) };
            }
            SimdTier::Avx512 | SimdTier::Avx2 if haystack.len() >= 32 => {
                return unsafe { find_any_byte2_avx2(haystack, b0, b1) };
            }
            _ => {}
        }
    }
    haystack.iter().position(|&b| b == b0 || b == b1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn find_any_byte2_avx512(haystack: &[u8], b0: u8, b1: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = haystack.len();
    let ptr = haystack.as_ptr();
    let v0 = _mm512_set1_epi8(b0 as i8);
    let v1 = _mm512_set1_epi8(b1 as i8);
    let mut i = 0usize;
    while i + 64 <= n {
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let mask = _mm512_cmpeq_epi8_mask(v, v0) | _mm512_cmpeq_epi8_mask(v, v1);
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 64;
    }
    haystack[i..].iter().position(|&b| b == b0 || b == b1).map(|p| i + p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_any_byte2_avx2(haystack: &[u8], b0: u8, b1: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = haystack.len();
    let ptr = haystack.as_ptr();
    let v0 = _mm256_set1_epi8(b0 as i8);
    let v1 = _mm256_set1_epi8(b1 as i8);
    let mut i = 0usize;
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let eq = _mm256_or_si256(_mm256_cmpeq_epi8(v, v0), _mm256_cmpeq_epi8(v, v1));
        let mask = _mm256_movemask_epi8(eq) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    haystack[i..].iter().position(|&b| b == b0 || b == b1).map(|p| i + p)
}

/// Cascading SIMD search for the first occurrence of `b0`, `b1`, or `b2`.
pub fn find_any_byte3(haystack: &[u8], b0: u8, b1: u8, b2: u8) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        match active_tier() {
            SimdTier::Avx512 if haystack.len() >= 64 => {
                return unsafe { find_any_byte3_avx512(haystack, b0, b1, b2) };
            }
            SimdTier::Avx512 | SimdTier::Avx2 if haystack.len() >= 32 => {
                return unsafe { find_any_byte3_avx2(haystack, b0, b1, b2) };
            }
            _ => {}
        }
    }
    haystack.iter().position(|&b| b == b0 || b == b1 || b == b2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn find_any_byte3_avx512(haystack: &[u8], b0: u8, b1: u8, b2: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = haystack.len();
    let ptr = haystack.as_ptr();
    let v0 = _mm512_set1_epi8(b0 as i8);
    let v1 = _mm512_set1_epi8(b1 as i8);
    let v2 = _mm512_set1_epi8(b2 as i8);
    let mut i = 0usize;
    while i + 64 <= n {
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let mask = _mm512_cmpeq_epi8_mask(v, v0)
            | _mm512_cmpeq_epi8_mask(v, v1)
            | _mm512_cmpeq_epi8_mask(v, v2);
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 64;
    }
    haystack[i..].iter().position(|&b| b == b0 || b == b1 || b == b2).map(|p| i + p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_any_byte3_avx2(haystack: &[u8], b0: u8, b1: u8, b2: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = haystack.len();
    let ptr = haystack.as_ptr();
    let v0 = _mm256_set1_epi8(b0 as i8);
    let v1 = _mm256_set1_epi8(b1 as i8);
    let v2 = _mm256_set1_epi8(b2 as i8);
    let mut i = 0usize;
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let eq = _mm256_or_si256(
            _mm256_or_si256(_mm256_cmpeq_epi8(v, v0), _mm256_cmpeq_epi8(v, v1)),
            _mm256_cmpeq_epi8(v, v2),
        );
        let mask = _mm256_movemask_epi8(eq) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    haystack[i..].iter().position(|&b| b == b0 || b == b1 || b == b2).map(|p| i + p)
}

/// Teddy-style nibble-shuffle SIMD search: finds the first byte `b` in `haystack`
/// where `(lo_lut[(b & 0x0F) as usize] & hi_lut[(b >> 4) as usize]) != 0`.
pub fn find_any_byte_nibble(haystack: &[u8], lo_lut: &[u8; 16], hi_lut: &[u8; 16]) -> Option<usize> {
    #[cfg(target_arch = "x86_64")]
    {
        match active_tier() {
            SimdTier::Avx512 if haystack.len() >= 64 => {
                return unsafe { find_any_byte_nibble_avx512(haystack, lo_lut, hi_lut) };
            }
            SimdTier::Avx512 | SimdTier::Avx2 if haystack.len() >= 32 => {
                return unsafe { find_any_byte_nibble_avx2(haystack, lo_lut, hi_lut) };
            }
            _ => {}
        }
    }
    haystack
        .iter()
        .position(|&b| (lo_lut[(b & 0x0F) as usize] & hi_lut[(b >> 4) as usize]) != 0)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn find_any_byte_nibble_avx512(
    haystack: &[u8],
    lo_lut: &[u8; 16],
    hi_lut: &[u8; 16],
) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = haystack.len();
    let ptr = haystack.as_ptr();
    let lo128 = unsafe { _mm_loadu_si128(lo_lut.as_ptr().cast()) };
    let hi128 = unsafe { _mm_loadu_si128(hi_lut.as_ptr().cast()) };
    let v_lo_lut = _mm512_broadcast_i32x4(lo128);
    let v_hi_lut = _mm512_broadcast_i32x4(hi128);
    let v_mask = _mm512_set1_epi8(0x0F);
    let v_zero = _mm512_setzero_si512();
    let mut i = 0usize;
    while i + 64 <= n {
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let lo_nib = _mm512_and_si512(v, v_mask);
        let hi_nib = _mm512_and_si512(_mm512_srli_epi16(v, 4), v_mask);
        let hit = _mm512_and_si512(
            _mm512_shuffle_epi8(v_lo_lut, lo_nib),
            _mm512_shuffle_epi8(v_hi_lut, hi_nib),
        );
        let mask = _mm512_cmpneq_epi8_mask(hit, v_zero);
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 64;
    }
    haystack[i..]
        .iter()
        .position(|&b| (lo_lut[(b & 0x0F) as usize] & hi_lut[(b >> 4) as usize]) != 0)
        .map(|p| i + p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_any_byte_nibble_avx2(
    haystack: &[u8],
    lo_lut: &[u8; 16],
    hi_lut: &[u8; 16],
) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = haystack.len();
    let ptr = haystack.as_ptr();
    let lo128 = unsafe { _mm_loadu_si128(lo_lut.as_ptr().cast()) };
    let hi128 = unsafe { _mm_loadu_si128(hi_lut.as_ptr().cast()) };
    let v_lo_lut = _mm256_broadcastsi128_si256(lo128);
    let v_hi_lut = _mm256_broadcastsi128_si256(hi128);
    let v_mask = _mm256_set1_epi8(0x0F);
    let v_zero = _mm256_setzero_si256();
    let mut i = 0usize;
    while i + 32 <= n {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let lo_nib = _mm256_and_si256(v, v_mask);
        let hi_nib = _mm256_and_si256(_mm256_srli_epi16(v, 4), v_mask);
        let hit = _mm256_and_si256(
            _mm256_shuffle_epi8(v_lo_lut, lo_nib),
            _mm256_shuffle_epi8(v_hi_lut, hi_nib),
        );
        let eq_zero = _mm256_cmpeq_epi8(hit, v_zero);
        let mask = !(_mm256_movemask_epi8(eq_zero) as u32);
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    haystack[i..]
        .iter()
        .position(|&b| (lo_lut[(b & 0x0F) as usize] & hi_lut[(b >> 4) as usize]) != 0)
        .map(|p| i + p)
}

/// Cascading SIMD search for the first occurrence of either 2-byte pair `p0` or `p1`
/// (64 bytes/iter on AVX-512BW, 32 on AVX2).
pub fn find_any_pair2(haystack: &[u8], p0: [u8; 2], p1: [u8; 2]) -> Option<usize> {
    if haystack.len() < 2 {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    {
        match active_tier() {
            SimdTier::Avx512 if haystack.len() >= 65 => {
                return unsafe { find_any_pair2_avx512(haystack, p0, p1) };
            }
            SimdTier::Avx512 | SimdTier::Avx2 if haystack.len() >= 33 => {
                return unsafe { find_any_pair2_avx2(haystack, p0, p1) };
            }
            _ => {}
        }
    }
    haystack.windows(2).position(|w| w == p0 || w == p1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn find_any_pair2_avx512(haystack: &[u8], p0: [u8; 2], p1: [u8; 2]) -> Option<usize> {
    use std::arch::x86_64::*;
    let limit = haystack.len() - 1;
    let ptr = haystack.as_ptr();
    let va0 = _mm512_set1_epi8(p0[0] as i8);
    let va1 = _mm512_set1_epi8(p0[1] as i8);
    let vb0 = _mm512_set1_epi8(p1[0] as i8);
    let vb1 = _mm512_set1_epi8(p1[1] as i8);
    let mut i = 0usize;
    while i + 64 <= limit {
        let cur = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let nxt = unsafe { _mm512_loadu_si512(ptr.add(i + 1).cast()) };
        let m0 = _mm512_cmpeq_epi8_mask(cur, va0) & _mm512_cmpeq_epi8_mask(nxt, va1);
        let m1 = _mm512_cmpeq_epi8_mask(cur, vb0) & _mm512_cmpeq_epi8_mask(nxt, vb1);
        let mask = m0 | m1;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 64;
    }
    haystack[i..].windows(2).position(|w| w == p0 || w == p1).map(|p| i + p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn find_any_pair2_avx2(haystack: &[u8], p0: [u8; 2], p1: [u8; 2]) -> Option<usize> {
    use std::arch::x86_64::*;
    let limit = haystack.len() - 1;
    let ptr = haystack.as_ptr();
    let va0 = _mm256_set1_epi8(p0[0] as i8);
    let va1 = _mm256_set1_epi8(p0[1] as i8);
    let vb0 = _mm256_set1_epi8(p1[0] as i8);
    let vb1 = _mm256_set1_epi8(p1[1] as i8);
    let mut i = 0usize;
    while i + 32 <= limit {
        let cur = unsafe { _mm256_loadu_si256(ptr.add(i).cast()) };
        let nxt = unsafe { _mm256_loadu_si256(ptr.add(i + 1).cast()) };
        let m0 = _mm256_and_si256(_mm256_cmpeq_epi8(cur, va0), _mm256_cmpeq_epi8(nxt, va1));
        let m1 = _mm256_and_si256(_mm256_cmpeq_epi8(cur, vb0), _mm256_cmpeq_epi8(nxt, vb1));
        let mask = _mm256_movemask_epi8(_mm256_or_si256(m0, m1)) as u32;
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    haystack[i..].windows(2).position(|w| w == p0 || w == p1).map(|p| i + p)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw")]
unsafe fn find_byte_avx512(haystack: &[u8], needle: u8) -> Option<usize> {
    use std::arch::x86_64::*;
    let n = haystack.len();
    let ptr = haystack.as_ptr();
    let v_needle = _mm512_set1_epi8(needle as i8);
    let mut i = 0usize;
    while i + 256 <= n {
        let v0 = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let v1 = unsafe { _mm512_loadu_si512(ptr.add(i + 64).cast()) };
        let v2 = unsafe { _mm512_loadu_si512(ptr.add(i + 128).cast()) };
        let v3 = unsafe { _mm512_loadu_si512(ptr.add(i + 192).cast()) };
        let m0 = _mm512_cmpeq_epi8_mask(v0, v_needle);
        let m1 = _mm512_cmpeq_epi8_mask(v1, v_needle);
        let m2 = _mm512_cmpeq_epi8_mask(v2, v_needle);
        let m3 = _mm512_cmpeq_epi8_mask(v3, v_needle);
        if (m0 | m1 | m2 | m3) != 0 {
            if m0 != 0 { return Some(i + m0.trailing_zeros() as usize); }
            if m1 != 0 { return Some(i + 64 + m1.trailing_zeros() as usize); }
            if m2 != 0 { return Some(i + 128 + m2.trailing_zeros() as usize); }
            return Some(i + 192 + m3.trailing_zeros() as usize);
        }
        i += 256;
    }
    while i + 64 <= n {
        let v = unsafe { _mm512_loadu_si512(ptr.add(i).cast()) };
        let m = _mm512_cmpeq_epi8_mask(v, v_needle);
        if m != 0 {
            return Some(i + m.trailing_zeros() as usize);
        }
        i += 64;
    }
    find_byte_scalar(&haystack[i..], needle).map(|p| i + p)
}

/// Alias for [`active_simd_isa`].
#[inline]
pub fn active_simd_name() -> &'static str {
    active_simd_isa()
}

/// Find the first `b'\n'` byte in `haystack` using the active SIMD tier.
#[inline]
pub fn find_newline(haystack: &[u8]) -> Option<usize> {
    find_byte(haystack, b'\n')
}

/// Returns `true` if every UTF-32 codepoint in `cps` is ASCII (`< 0x80`).
#[inline]
pub fn is_ascii_u32(cps: &[u32]) -> bool {
    cps.iter().all(|&c| c < 0x80)
}
