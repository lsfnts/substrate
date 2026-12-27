//! Cascading multi-ISA SIMD kernels for wide string operations.
//!
//! Runtime dispatch cascade:
//! - `x86_64` (with `std`): `AVX-512BW -> AVX2 -> SSE4.2 -> SWAR Scalar`
//! - `aarch64`: `NEON -> SWAR Scalar`
//! - Other targets / `no_std`: compile-time `target_feature` cascade -> `SWAR Scalar`

use alloc::vec::Vec;

use crate::error::{Utf16Error, Utf32Error};

/// Active SIMD acceleration tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SimdTier {
    Avx512Bw,
    Avx2,
    Sse42,
    Neon,
    Scalar,
}

impl SimdTier {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Avx512Bw => "AVX-512BW",
            Self::Avx2 => "AVX2",
            Self::Sse42 => "SSE4.2",
            Self::Neon => "NEON",
            Self::Scalar => "SWAR-Scalar",
        }
    }
}

/// Detects the highest supported SIMD ISA tier on the current CPU.
#[inline]
pub fn active_tier() -> SimdTier {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            return SimdTier::Avx512Bw;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return SimdTier::Avx2;
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            return SimdTier::Sse42;
        }
    }
    #[cfg(all(target_arch = "x86_64", not(feature = "std")))]
    {
        #[cfg(all(target_feature = "avx512bw", target_feature = "avx512f"))]
        {
            return SimdTier::Avx512Bw;
        }
        #[cfg(target_feature = "avx2")]
        {
            return SimdTier::Avx2;
        }
        #[cfg(target_feature = "sse4.2")]
        {
            return SimdTier::Sse42;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return SimdTier::Neon;
    }
    #[allow(unreachable_code)]
    SimdTier::Scalar
}

/// Returns the human-readable name of the active SIMD ISA tier.
#[inline]
pub fn active_simd_isa() -> &'static str {
    active_tier().as_str()
}

// ============================================================================
// 1. NUL / Code-Unit Search (find_u16, find_nul_u16, find_u32, find_nul_u32)
// ============================================================================

/// Finds the first occurrence of `needle` in `haystack` using cascading SIMD.
#[inline]
pub fn find_u16(haystack: &[u16], needle: u16) -> Option<usize> {
    if haystack.len() < 8 {
        return find_u16_scalar(haystack, needle);
    }
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            // SAFETY: CPU feature checked above.
            return unsafe { find_u16_avx512(haystack, needle) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature checked above.
            return unsafe { find_u16_avx2(haystack, needle) };
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: CPU feature checked above.
            return unsafe { find_u16_sse42(haystack, needle) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64.
        return unsafe { find_u16_neon(haystack, needle) };
    }
    find_u16_swar(haystack, needle)
}

/// Finds the first NUL (`0u16`) in `haystack`.
#[inline]
pub fn find_nul_u16(haystack: &[u16]) -> Option<usize> {
    find_u16(haystack, 0)
}

/// Finds the first occurrence of `needle` in `haystack` (`&[u32]`) using cascading SIMD.
#[inline]
pub fn find_u32(haystack: &[u32], needle: u32) -> Option<usize> {
    if haystack.len() < 4 {
        return find_u32_scalar(haystack, needle);
    }
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            // SAFETY: CPU feature checked above.
            return unsafe { find_u32_avx512(haystack, needle) };
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: CPU feature checked above.
            return unsafe { find_u32_avx2(haystack, needle) };
        }
        if std::arch::is_x86_feature_detected!("sse4.2") {
            // SAFETY: CPU feature checked above.
            return unsafe { find_u32_sse42(haystack, needle) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: NEON is mandatory on AArch64.
        return unsafe { find_u32_neon(haystack, needle) };
    }
    find_u32_scalar(haystack, needle)
}

/// Finds the first NUL (`0u32`) in `haystack`.
#[inline]
pub fn find_nul_u32(haystack: &[u32]) -> Option<usize> {
    find_u32(haystack, 0)
}

#[inline]
fn find_u16_scalar(haystack: &[u16], needle: u16) -> Option<usize> {
    let mut i = 0;
    while i < haystack.len() {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[inline]
fn find_u16_swar(haystack: &[u16], needle: u16) -> Option<usize> {
    // 4 x u16 per u64 using classic SWAR zero-lane detection.
    let splat = (needle as u64)
        | ((needle as u64) << 16)
        | ((needle as u64) << 32)
        | ((needle as u64) << 48);
    let mut i = 0;
    let len = haystack.len();
    while i + 4 <= len {
        let word = (haystack[i] as u64)
            | ((haystack[i + 1] as u64) << 16)
            | ((haystack[i + 2] as u64) << 32)
            | ((haystack[i + 3] as u64) << 48);
        let x = word ^ splat;
        let has_zero = x.wrapping_sub(0x0001_0001_0001_0001) & !x & 0x8000_8000_8000_8000;
        if has_zero != 0 {
            let lane = (has_zero.trailing_zeros() / 16) as usize;
            return Some(i + lane);
        }
        i += 4;
    }
    find_u16_scalar(&haystack[i..], needle).map(|off| i + off)
}

#[inline]
fn find_u32_scalar(haystack: &[u32], needle: u32) -> Option<usize> {
    let mut i = 0;
    while i < haystack.len() {
        if haystack[i] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn find_u16_avx512(haystack: &[u16], needle: u16) -> Option<usize> {
    use core::arch::x86_64::*;
    let ptr = haystack.as_ptr();
    let len = haystack.len();
    let vneedle = _mm512_set1_epi16(needle as i16);
    let mut i = 0;
    while i + 32 <= len {
        let v = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
        let mask = _mm512_cmpeq_epi16_mask(v, vneedle);
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 32;
    }
    unsafe { find_u16_avx2(&haystack[i..], needle).map(|off| i + off) }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn find_u16_avx2(haystack: &[u16], needle: u16) -> Option<usize> {
    use core::arch::x86_64::*;
    let ptr = haystack.as_ptr();
    let len = haystack.len();
    let vneedle = _mm256_set1_epi16(needle as i16);
    let mut i = 0;
    while i + 16 <= len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let cmp = _mm256_cmpeq_epi16(v, vneedle);
        let mask = _mm256_movemask_epi8(cmp) as u32;
        if mask != 0 {
            return Some(i + (mask.trailing_zeros() / 2) as usize);
        }
        i += 16;
    }
    unsafe { find_u16_sse42(&haystack[i..], needle).map(|off| i + off) }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "sse4.2")]
unsafe fn find_u16_sse42(haystack: &[u16], needle: u16) -> Option<usize> {
    use core::arch::x86_64::*;
    let ptr = haystack.as_ptr();
    let len = haystack.len();
    let vneedle = _mm_set1_epi16(needle as i16);
    let mut i = 0;
    while i + 8 <= len {
        let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let cmp = _mm_cmpeq_epi16(v, vneedle);
        let mask = _mm_movemask_epi8(cmp) as u32;
        if mask != 0 {
            return Some(i + (mask.trailing_zeros() / 2) as usize);
        }
        i += 8;
    }
    find_u16_scalar(&haystack[i..], needle).map(|off| i + off)
}

#[cfg(target_arch = "aarch64")]
unsafe fn find_u16_neon(haystack: &[u16], needle: u16) -> Option<usize> {
    use core::arch::aarch64::*;
    let ptr = haystack.as_ptr();
    let len = haystack.len();
    let vneedle = vdupq_n_u16(needle);
    let mut i = 0;
    while i + 8 <= len {
        let v = unsafe { vld1q_u16(ptr.add(i)) };
        let cmp = vceqq_u16(v, vneedle);
        if vmaxvq_u16(cmp) != 0 {
            for k in 0..8 {
                if haystack[i + k] == needle {
                    return Some(i + k);
                }
            }
        }
        i += 8;
    }
    find_u16_scalar(&haystack[i..], needle).map(|off| i + off)
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn find_u32_avx512(haystack: &[u32], needle: u32) -> Option<usize> {
    use core::arch::x86_64::*;
    let ptr = haystack.as_ptr();
    let len = haystack.len();
    let vneedle = _mm512_set1_epi32(needle as i32);
    let mut i = 0;
    while i + 16 <= len {
        let v = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
        let mask = _mm512_cmpeq_epi32_mask(v, vneedle);
        if mask != 0 {
            return Some(i + mask.trailing_zeros() as usize);
        }
        i += 16;
    }
    unsafe { find_u32_avx2(&haystack[i..], needle).map(|off| i + off) }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn find_u32_avx2(haystack: &[u32], needle: u32) -> Option<usize> {
    use core::arch::x86_64::*;
    let ptr = haystack.as_ptr();
    let len = haystack.len();
    let vneedle = _mm256_set1_epi32(needle as i32);
    let mut i = 0;
    while i + 8 <= len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let cmp = _mm256_cmpeq_epi32(v, vneedle);
        let mask = _mm256_movemask_epi8(cmp) as u32;
        if mask != 0 {
            return Some(i + (mask.trailing_zeros() / 4) as usize);
        }
        i += 8;
    }
    unsafe { find_u32_sse42(&haystack[i..], needle).map(|off| i + off) }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "sse4.2")]
unsafe fn find_u32_sse42(haystack: &[u32], needle: u32) -> Option<usize> {
    use core::arch::x86_64::*;
    let ptr = haystack.as_ptr();
    let len = haystack.len();
    let vneedle = _mm_set1_epi32(needle as i32);
    let mut i = 0;
    while i + 4 <= len {
        let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let cmp = _mm_cmpeq_epi32(v, vneedle);
        let mask = _mm_movemask_epi8(cmp) as u32;
        if mask != 0 {
            return Some(i + (mask.trailing_zeros() / 4) as usize);
        }
        i += 4;
    }
    find_u32_scalar(&haystack[i..], needle).map(|off| i + off)
}

#[cfg(target_arch = "aarch64")]
unsafe fn find_u32_neon(haystack: &[u32], needle: u32) -> Option<usize> {
    use core::arch::aarch64::*;
    let ptr = haystack.as_ptr();
    let len = haystack.len();
    let vneedle = vdupq_n_u32(needle);
    let mut i = 0;
    while i + 4 <= len {
        let v = unsafe { vld1q_u32(ptr.add(i)) };
        let cmp = vceqq_u32(v, vneedle);
        if vmaxvq_u32(cmp) != 0 {
            for k in 0..4 {
                if haystack[i + k] == needle {
                    return Some(i + k);
                }
            }
        }
        i += 4;
    }
    find_u32_scalar(&haystack[i..], needle).map(|off| i + off)
}

// ============================================================================
// 2. SIMD UTF-16 & UTF-32 Validation
// ============================================================================

/// Validates that `src` is well-formed UTF-16 (no unpaired surrogates).
///
/// Uses cascading SIMD to skip surrogate-free runs at memory bandwidth.
pub fn validate_utf16(src: &[u16]) -> Result<(), Utf16Error> {
    let mut i = 0;
    let len = src.len();
    while i < len {
        // Fast-skip surrogate-free prefix via SIMD.
        let skip = count_non_surrogate_prefix_u16(&src[i..]);
        i += skip;
        if i >= len {
            break;
        }
        let u = src[i];
        if (0xD800..=0xDBFF).contains(&u) {
            if i + 1 < len && (0xDC00..=0xDFFF).contains(&src[i + 1]) {
                i += 2;
            } else {
                return Err(Utf16Error::new(i, u));
            }
        } else if (0xDC00..=0xDFFF).contains(&u) {
            return Err(Utf16Error::new(i, u));
        } else {
            i += 1;
        }
    }
    Ok(())
}

/// Counts leading `u16` code units that are guaranteed NOT to be surrogates (`(u & 0xF800) != 0xD800`).
#[inline]
fn count_non_surrogate_prefix_u16(src: &[u16]) -> usize {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if src.len() >= 32
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            return unsafe { count_non_surrogate_avx512(src) };
        }
        if src.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { count_non_surrogate_avx2(src) };
        }
        if src.len() >= 8 && std::arch::is_x86_feature_detected!("sse4.2") {
            return unsafe { count_non_surrogate_sse42(src) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if src.len() >= 8 {
            return unsafe { count_non_surrogate_neon(src) };
        }
    }
    let mut i = 0;
    while i < src.len() && (src[i] & 0xF800) != 0xD800 {
        i += 1;
    }
    i
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn count_non_surrogate_avx512(src: &[u16]) -> usize {
    use core::arch::x86_64::*;
    let ptr = src.as_ptr();
    let len = src.len();
    let vmask = _mm512_set1_epi16(0xF800u16 as i16);
    let vsur = _mm512_set1_epi16(0xD800u16 as i16);
    let mut i = 0;
    while i + 32 <= len {
        let v = unsafe { _mm512_loadu_si512(ptr.add(i) as *const __m512i) };
        let masked = _mm512_and_si512(v, vmask);
        let hit = _mm512_cmpeq_epi16_mask(masked, vsur);
        if hit != 0 {
            return i + hit.trailing_zeros() as usize;
        }
        i += 32;
    }
    i + unsafe { count_non_surrogate_avx2(&src[i..]) }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn count_non_surrogate_avx2(src: &[u16]) -> usize {
    use core::arch::x86_64::*;
    let ptr = src.as_ptr();
    let len = src.len();
    let vmask = _mm256_set1_epi16(0xF800u16 as i16);
    let vsur = _mm256_set1_epi16(0xD800u16 as i16);
    let mut i = 0;
    while i + 16 <= len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let masked = _mm256_and_si256(v, vmask);
        let cmp = _mm256_cmpeq_epi16(masked, vsur);
        let hit = _mm256_movemask_epi8(cmp) as u32;
        if hit != 0 {
            return i + (hit.trailing_zeros() / 2) as usize;
        }
        i += 16;
    }
    i + unsafe { count_non_surrogate_sse42(&src[i..]) }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "sse4.2")]
unsafe fn count_non_surrogate_sse42(src: &[u16]) -> usize {
    use core::arch::x86_64::*;
    let ptr = src.as_ptr();
    let len = src.len();
    let vmask = _mm_set1_epi16(0xF800u16 as i16);
    let vsur = _mm_set1_epi16(0xD800u16 as i16);
    let mut i = 0;
    while i + 8 <= len {
        let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let masked = _mm_and_si128(v, vmask);
        let cmp = _mm_cmpeq_epi16(masked, vsur);
        let hit = _mm_movemask_epi8(cmp) as u32;
        if hit != 0 {
            return i + (hit.trailing_zeros() / 2) as usize;
        }
        i += 8;
    }
    while i < len && (src[i] & 0xF800) != 0xD800 {
        i += 1;
    }
    i
}

#[cfg(target_arch = "aarch64")]
unsafe fn count_non_surrogate_neon(src: &[u16]) -> usize {
    use core::arch::aarch64::*;
    let ptr = src.as_ptr();
    let len = src.len();
    let vmask = vdupq_n_u16(0xF800);
    let vsur = vdupq_n_u16(0xD800);
    let mut i = 0;
    while i + 8 <= len {
        let v = unsafe { vld1q_u16(ptr.add(i)) };
        let cmp = vceqq_u16(vandq_u16(v, vmask), vsur);
        if vmaxvq_u16(cmp) != 0 {
            break;
        }
        i += 8;
    }
    while i < len && (src[i] & 0xF800) != 0xD800 {
        i += 1;
    }
    i
}

/// Validates that `src` contains only valid Unicode scalar values (`<= 0x10FFFF` and not surrogate).
pub fn validate_utf32(src: &[u32]) -> Result<(), Utf32Error> {
    let mut i = 0;
    let len = src.len();
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if len >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            i = unsafe { count_valid_utf32_avx2(src) };
        }
    }
    while i < len {
        let u = src[i];
        if u > 0x10FFFF || (u & 0xFFFF_F800) == 0xD800 {
            return Err(Utf32Error::new(i, u));
        }
        i += 1;
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn count_valid_utf32_avx2(src: &[u32]) -> usize {
    use core::arch::x86_64::*;
    let ptr = src.as_ptr();
    let len = src.len();
    let vmax = _mm256_set1_epi32(0x10FFFF);
    let vmask = _mm256_set1_epi32(0xFFFF_F800u32 as i32);
    let vsur = _mm256_set1_epi32(0xD800);
    let vsign = _mm256_set1_epi32(i32::MIN);
    let vmax_biased = _mm256_xor_si256(vmax, vsign);
    let mut i = 0;
    while i + 8 <= len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let v_biased = _mm256_xor_si256(v, vsign);
        let too_high = _mm256_cmpgt_epi32(v_biased, vmax_biased);
        let is_sur = _mm256_cmpeq_epi32(_mm256_and_si256(v, vmask), vsur);
        let bad = _mm256_or_si256(too_high, is_sur);
        let m = _mm256_movemask_epi8(bad) as u32;
        if m != 0 {
            return i + (m.trailing_zeros() / 4) as usize;
        }
        i += 8;
    }
    i
}

// ============================================================================
// 3. SIMD UTF-8 <-> UTF-16 Transcoding
// ============================================================================

/// Transcodes a leading ASCII prefix of `src` (`&[u8]`) into `dst` (`Vec<u16>`),
/// returning the number of ASCII bytes consumed.
pub fn utf8_ascii_prefix_to_utf16(src: &[u8], dst: &mut Vec<u16>) -> usize {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if src.len() >= 32
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            return unsafe { utf8_ascii_to_utf16_avx512(src, dst) };
        }
        if src.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { utf8_ascii_to_utf16_avx2(src, dst) };
        }
        if src.len() >= 8 && std::arch::is_x86_feature_detected!("sse4.2") {
            return unsafe { utf8_ascii_to_utf16_sse42(src, dst) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if src.len() >= 8 {
            return unsafe { utf8_ascii_to_utf16_neon(src, dst) };
        }
    }
    utf8_ascii_to_utf16_swar(src, dst)
}

#[inline]
fn utf8_ascii_to_utf16_swar(src: &[u8], dst: &mut Vec<u16>) -> usize {
    let mut i = 0;
    let len = src.len();
    while i + 8 <= len {
        let word = u64::from_ne_bytes([
            src[i],
            src[i + 1],
            src[i + 2],
            src[i + 3],
            src[i + 4],
            src[i + 5],
            src[i + 6],
            src[i + 7],
        ]);
        if (word & 0x8080_8080_8080_8080) != 0 {
            break;
        }
        dst.reserve(8);
        for k in 0..8 {
            dst.push(src[i + k] as u16);
        }
        i += 8;
    }
    while i < len && src[i] < 0x80 {
        dst.push(src[i] as u16);
        i += 1;
    }
    i
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn utf8_ascii_to_utf16_avx512(src: &[u8], dst: &mut Vec<u16>) -> usize {
    use core::arch::x86_64::*;
    let len = src.len();
    dst.reserve(len);
    let mut i = 0;
    while i + 32 <= len {
        let v8 = unsafe { _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i) };
        if _mm256_movemask_epi8(v8) != 0 {
            break;
        }
        let v16 = _mm512_cvtepu8_epi16(v8);
        let mut tmp = [0u16; 32];
        unsafe { _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, v16) };
        dst.extend_from_slice(&tmp);
        i += 32;
    }
    i + unsafe { utf8_ascii_to_utf16_avx2(&src[i..], dst) }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn utf8_ascii_to_utf16_avx2(src: &[u8], dst: &mut Vec<u16>) -> usize {
    use core::arch::x86_64::*;
    let len = src.len();
    dst.reserve(len);
    let mut i = 0;
    while i + 16 <= len {
        let v8 = unsafe { _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i) };
        if _mm_movemask_epi8(v8) != 0 {
            break;
        }
        let v16 = _mm256_cvtepu8_epi16(v8);
        let mut tmp = [0u16; 16];
        unsafe { _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, v16) };
        dst.extend_from_slice(&tmp);
        i += 16;
    }
    i + unsafe { utf8_ascii_to_utf16_sse42(&src[i..], dst) }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "sse4.2")]
unsafe fn utf8_ascii_to_utf16_sse42(src: &[u8], dst: &mut Vec<u16>) -> usize {
    use core::arch::x86_64::*;
    let len = src.len();
    let mut i = 0;
    while i + 8 <= len {
        let raw = unsafe { core::ptr::read_unaligned(src.as_ptr().add(i) as *const u64) };
        if (raw & 0x8080_8080_8080_8080) != 0 {
            break;
        }
        let v8 = _mm_cvtsi64_si128(raw as i64);
        let v16 = _mm_cvtepu8_epi16(v8);
        let mut tmp = [0u16; 8];
        unsafe { _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, v16) };
        dst.extend_from_slice(&tmp);
        i += 8;
    }
    while i < len && src[i] < 0x80 {
        dst.push(src[i] as u16);
        i += 1;
    }
    i
}

#[cfg(target_arch = "aarch64")]
unsafe fn utf8_ascii_to_utf16_neon(src: &[u8], dst: &mut Vec<u16>) -> usize {
    use core::arch::aarch64::*;
    let len = src.len();
    let mut i = 0;
    while i + 8 <= len {
        let v8 = unsafe { vld1_u8(src.as_ptr().add(i)) };
        if vmaxv_u8(v8) >= 0x80 {
            break;
        }
        let v16 = vmovl_u8(v8);
        let mut tmp = [0u16; 8];
        unsafe { vst1q_u16(tmp.as_mut_ptr(), v16) };
        dst.extend_from_slice(&tmp);
        i += 8;
    }
    while i < len && src[i] < 0x80 {
        dst.push(src[i] as u16);
        i += 1;
    }
    i
}

/// Transcodes a UTF-8 `&str` into UTF-16 `Vec<u16>` using cascading SIMD for ASCII runs.
pub fn utf8_to_utf16_into(src: &str, dst: &mut Vec<u16>) {
    let bytes = src.as_bytes();
    dst.reserve(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let n = utf8_ascii_prefix_to_utf16(&bytes[i..], dst);
        i += n;
        if i >= bytes.len() {
            break;
        }
        // Decode one non-ASCII char from valid UTF-8.
        let ch = src[i..].chars().next().unwrap();
        let mut buf = [0u16; 2];
        let encoded = ch.encode_utf16(&mut buf);
        dst.extend_from_slice(encoded);
        i += ch.len_utf8();
    }
}

/// Transcodes a UTF-8 `&str` directly into a fixed-size `&mut [u16]` slice (zero heap allocation).
///
/// Returns `Ok(written)` on success, or `Err(required_total)` if `dst` is too small.
pub fn utf8_to_utf16_slice(src: &str, dst: &mut [u16]) -> Result<usize, usize> {
    let bytes = src.as_bytes();
    let mut si = 0;
    let mut di = 0;
    while si < bytes.len() {
        // Fast ASCII copy loop (autovectorizable + SIMD-friendly).
        while si < bytes.len() && bytes[si] < 0x80 {
            if di < dst.len() {
                dst[di] = bytes[si] as u16;
            }
            si += 1;
            di += 1;
        }
        if si >= bytes.len() {
            break;
        }
        let ch = src[si..].chars().next().unwrap();
        let mut tmp = [0u16; 2];
        let enc = ch.encode_utf16(&mut tmp);
        for u in enc.iter().copied() {
            if di < dst.len() {
                dst[di] = u;
            }
            di += 1;
        }
        si += ch.len_utf8();
    }
    if di <= dst.len() { Ok(di) } else { Err(di) }
}

/// Transcodes a leading ASCII prefix of `src` (`&[u16]`) into `dst` (`Vec<u8>`),
/// returning the number of `u16` code units consumed.
pub fn utf16_ascii_prefix_to_utf8(src: &[u16], dst: &mut Vec<u8>) -> usize {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if src.len() >= 32
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512f")
        {
            return unsafe { utf16_ascii_to_utf8_avx512(src, dst) };
        }
        if src.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { utf16_ascii_to_utf8_avx2(src, dst) };
        }
        if src.len() >= 8 && std::arch::is_x86_feature_detected!("sse4.2") {
            return unsafe { utf16_ascii_to_utf8_sse42(src, dst) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if src.len() >= 8 {
            return unsafe { utf16_ascii_to_utf8_neon(src, dst) };
        }
    }
    let mut i = 0;
    while i < src.len() && src[i] < 0x80 {
        dst.push(src[i] as u8);
        i += 1;
    }
    i
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn utf16_ascii_to_utf8_avx512(src: &[u16], dst: &mut Vec<u8>) -> usize {
    use core::arch::x86_64::*;
    let len = src.len();
    let vhigh = _mm512_set1_epi16(0xFF80u16 as i16);
    let mut i = 0;
    while i + 32 <= len {
        let v16 = unsafe { _mm512_loadu_si512(src.as_ptr().add(i) as *const __m512i) };
        if _mm512_test_epi16_mask(v16, vhigh) != 0 {
            break;
        }
        let v8 = _mm512_cvtepi16_epi8(v16);
        let mut tmp = [0u8; 32];
        unsafe { _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, v8) };
        dst.extend_from_slice(&tmp);
        i += 32;
    }
    i + unsafe { utf16_ascii_to_utf8_avx2(&src[i..], dst) }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn utf16_ascii_to_utf8_avx2(src: &[u16], dst: &mut Vec<u8>) -> usize {
    use core::arch::x86_64::*;
    let len = src.len();
    let vhigh = _mm256_set1_epi16(0xFF80u16 as i16);
    let mut i = 0;
    while i + 16 <= len {
        let v16 = unsafe { _mm256_loadu_si256(src.as_ptr().add(i) as *const __m256i) };
        if _mm256_testz_si256(v16, vhigh) == 0 {
            break;
        }
        // Pack low & high 128-bit lanes into 16 contiguous bytes.
        let packed = _mm256_packus_epi16(v16, v16);
        let ordered = _mm256_permute4x64_epi64(packed, 0b11_01_10_00);
        let v8 = _mm256_castsi256_si128(ordered);
        let mut tmp = [0u8; 16];
        unsafe { _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, v8) };
        dst.extend_from_slice(&tmp);
        i += 16;
    }
    i + unsafe { utf16_ascii_to_utf8_sse42(&src[i..], dst) }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "sse4.2")]
unsafe fn utf16_ascii_to_utf8_sse42(src: &[u16], dst: &mut Vec<u8>) -> usize {
    use core::arch::x86_64::*;
    let len = src.len();
    let vhigh = _mm_set1_epi16(0xFF80u16 as i16);
    let mut i = 0;
    while i + 8 <= len {
        let v16 = unsafe { _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i) };
        if _mm_testz_si128(v16, vhigh) == 0 {
            break;
        }
        let packed = _mm_packus_epi16(v16, v16);
        let low64 = _mm_cvtsi128_si64(packed) as u64;
        dst.extend_from_slice(&low64.to_ne_bytes());
        i += 8;
    }
    while i < len && src[i] < 0x80 {
        dst.push(src[i] as u8);
        i += 1;
    }
    i
}

#[cfg(target_arch = "aarch64")]
unsafe fn utf16_ascii_to_utf8_neon(src: &[u16], dst: &mut Vec<u8>) -> usize {
    use core::arch::aarch64::*;
    let len = src.len();
    let mut i = 0;
    while i + 8 <= len {
        let v16 = unsafe { vld1q_u16(src.as_ptr().add(i)) };
        if vmaxvq_u16(v16) >= 0x80 {
            break;
        }
        let v8 = vmovn_u16(v16);
        let mut tmp = [0u8; 8];
        unsafe { vst1_u8(tmp.as_mut_ptr(), v8) };
        dst.extend_from_slice(&tmp);
        i += 8;
    }
    while i < len && src[i] < 0x80 {
        dst.push(src[i] as u8);
        i += 1;
    }
    i
}

/// Strictly transcodes UTF-16 `src` into UTF-8 `dst`, failing on unpaired surrogates.
pub fn utf16_to_utf8_into(src: &[u16], dst: &mut Vec<u8>) -> Result<(), Utf16Error> {
    dst.reserve(src.len());
    let mut i = 0;
    let len = src.len();
    while i < len {
        let n = utf16_ascii_prefix_to_utf8(&src[i..], dst);
        i += n;
        if i >= len {
            break;
        }
        let u = src[i];
        if u < 0x80 {
            dst.push(u as u8);
            i += 1;
        } else if u < 0x800 {
            dst.push(0xC0 | ((u >> 6) as u8));
            dst.push(0x80 | ((u & 0x3F) as u8));
            i += 1;
        } else if (0xD800..=0xDBFF).contains(&u) {
            if i + 1 < len && (0xDC00..=0xDFFF).contains(&src[i + 1]) {
                let low = src[i + 1];
                let cp = 0x10000 + (((u as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                dst.push(0xF0 | ((cp >> 18) as u8));
                dst.push(0x80 | (((cp >> 12) & 0x3F) as u8));
                dst.push(0x80 | (((cp >> 6) & 0x3F) as u8));
                dst.push(0x80 | ((cp & 0x3F) as u8));
                i += 2;
            } else {
                return Err(Utf16Error::new(i, u));
            }
        } else if (0xDC00..=0xDFFF).contains(&u) {
            return Err(Utf16Error::new(i, u));
        } else {
            dst.push(0xE0 | ((u >> 12) as u8));
            dst.push(0x80 | (((u >> 6) & 0x3F) as u8));
            dst.push(0x80 | ((u & 0x3F) as u8));
            i += 1;
        }
    }
    Ok(())
}

/// Lossily transcodes UTF-16 `src` into UTF-8 `dst`, replacing unpaired surrogates with U+FFFD.
pub fn utf16_to_utf8_lossy_into(src: &[u16], dst: &mut Vec<u8>) {
    dst.reserve(src.len());
    let mut i = 0;
    let len = src.len();
    while i < len {
        let n = utf16_ascii_prefix_to_utf8(&src[i..], dst);
        i += n;
        if i >= len {
            break;
        }
        let u = src[i];
        if u < 0x80 {
            dst.push(u as u8);
            i += 1;
        } else if u < 0x800 {
            dst.push(0xC0 | ((u >> 6) as u8));
            dst.push(0x80 | ((u & 0x3F) as u8));
            i += 1;
        } else if (0xD800..=0xDBFF).contains(&u) {
            if i + 1 < len && (0xDC00..=0xDFFF).contains(&src[i + 1]) {
                let low = src[i + 1];
                let cp = 0x10000 + (((u as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                dst.push(0xF0 | ((cp >> 18) as u8));
                dst.push(0x80 | (((cp >> 12) & 0x3F) as u8));
                dst.push(0x80 | (((cp >> 6) & 0x3F) as u8));
                dst.push(0x80 | ((cp & 0x3F) as u8));
                i += 2;
            } else {
                dst.extend_from_slice(&[0xEF, 0xBF, 0xBD]);
                i += 1;
            }
        } else if (0xDC00..=0xDFFF).contains(&u) {
            dst.extend_from_slice(&[0xEF, 0xBF, 0xBD]);
            i += 1;
        } else {
            dst.push(0xE0 | ((u >> 12) as u8));
            dst.push(0x80 | (((u >> 6) & 0x3F) as u8));
            dst.push(0x80 | ((u & 0x3F) as u8));
            i += 1;
        }
    }
}

// ============================================================================
// 4. SIMD UTF-8 <-> UTF-32 & UTF-16 <-> UTF-32 Transcoding
// ============================================================================

/// Transcodes UTF-8 `&str` into UTF-32 `Vec<u32>` using SIMD for ASCII runs.
pub fn utf8_to_utf32_into(src: &str, dst: &mut Vec<u32>) {
    let bytes = src.as_bytes();
    dst.reserve(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        #[cfg(all(target_arch = "x86_64", feature = "std"))]
        if bytes.len() - i >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            i += unsafe { utf8_ascii_to_utf32_avx2(&bytes[i..], dst) };
            if i >= bytes.len() {
                break;
            }
        }
        while i < bytes.len() && bytes[i] < 0x80 {
            dst.push(bytes[i] as u32);
            i += 1;
        }
        if i >= bytes.len() {
            break;
        }
        let ch = src[i..].chars().next().unwrap();
        dst.push(ch as u32);
        i += ch.len_utf8();
    }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn utf8_ascii_to_utf32_avx2(src: &[u8], dst: &mut Vec<u32>) -> usize {
    use core::arch::x86_64::*;
    let len = src.len();
    let mut i = 0;
    while i + 8 <= len {
        let raw = unsafe { core::ptr::read_unaligned(src.as_ptr().add(i) as *const u64) };
        if (raw & 0x8080_8080_8080_8080) != 0 {
            break;
        }
        let v8 = _mm_cvtsi64_si128(raw as i64);
        let v32 = _mm256_cvtepu8_epi32(v8);
        let mut tmp = [0u32; 8];
        unsafe { _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, v32) };
        dst.extend_from_slice(&tmp);
        i += 8;
    }
    i
}

/// Strictly transcodes UTF-32 `src` into UTF-8 `dst`.
pub fn utf32_to_utf8_into(src: &[u32], dst: &mut Vec<u8>) -> Result<(), Utf32Error> {
    dst.reserve(src.len());
    let mut buf = [0u8; 4];
    for (i, &u) in src.iter().enumerate() {
        if u < 0x80 {
            dst.push(u as u8);
        } else if let Some(ch) = char::from_u32(u) {
            dst.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        } else {
            return Err(Utf32Error::new(i, u));
        }
    }
    Ok(())
}

/// Lossily transcodes UTF-32 `src` into UTF-8 `dst`, replacing invalid scalars with U+FFFD.
pub fn utf32_to_utf8_lossy_into(src: &[u32], dst: &mut Vec<u8>) {
    dst.reserve(src.len());
    let mut buf = [0u8; 4];
    for &u in src {
        if u < 0x80 {
            dst.push(u as u8);
        } else {
            let ch = char::from_u32(u).unwrap_or(char::REPLACEMENT_CHARACTER);
            dst.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
}

/// Strictly transcodes UTF-16 `src` into UTF-32 `dst` using SIMD for BMP runs.
pub fn utf16_to_utf32_into(src: &[u16], dst: &mut Vec<u32>) -> Result<(), Utf16Error> {
    dst.reserve(src.len());
    let mut i = 0;
    let len = src.len();
    while i < len {
        let bmp = count_non_surrogate_prefix_u16(&src[i..]);
        if bmp > 0 {
            let slice = &src[i..i + bmp];
            let mut j = 0;
            #[cfg(all(target_arch = "x86_64", feature = "std"))]
            if bmp >= 8 && std::arch::is_x86_feature_detected!("avx2") {
                j = unsafe { widen_u16_to_u32_avx2(slice, dst) };
            }
            while j < bmp {
                dst.push(slice[j] as u32);
                j += 1;
            }
            i += bmp;
            if i >= len {
                break;
            }
        }
        let u = src[i];
        if (0xD800..=0xDBFF).contains(&u) {
            if i + 1 < len && (0xDC00..=0xDFFF).contains(&src[i + 1]) {
                let low = src[i + 1];
                let cp = 0x10000 + (((u as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                dst.push(cp);
                i += 2;
            } else {
                return Err(Utf16Error::new(i, u));
            }
        } else {
            return Err(Utf16Error::new(i, u));
        }
    }
    Ok(())
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn widen_u16_to_u32_avx2(src: &[u16], dst: &mut Vec<u32>) -> usize {
    use core::arch::x86_64::*;
    let len = src.len();
    let mut i = 0;
    while i + 8 <= len {
        let v16 = unsafe { _mm_loadu_si128(src.as_ptr().add(i) as *const __m128i) };
        let v32 = _mm256_cvtepu16_epi32(v16);
        let mut tmp = [0u32; 8];
        unsafe { _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, v32) };
        dst.extend_from_slice(&tmp);
        i += 8;
    }
    i
}

/// Strictly transcodes UTF-32 `src` into UTF-16 `dst`.
pub fn utf32_to_utf16_into(src: &[u32], dst: &mut Vec<u16>) -> Result<(), Utf32Error> {
    dst.reserve(src.len());
    for (i, &u) in src.iter().enumerate() {
        if u < 0xD800 || (0xE000..=0xFFFF).contains(&u) {
            dst.push(u as u16);
        } else if (0x10000..=0x10FFFF).contains(&u) {
            let adj = u - 0x10000;
            dst.push(0xD800 + ((adj >> 10) as u16));
            dst.push(0xDC00 + ((adj & 0x3FF) as u16));
        } else {
            return Err(Utf32Error::new(i, u));
        }
    }
    Ok(())
}

// ============================================================================
// 5. SIMD Endianness Byte-Swap & ASCII Operations on u16
// ============================================================================

/// Swaps the endianness of every `u16` in `buf` in place using cascading SIMD.
pub fn swap_bytes_u16_in_place(buf: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if buf.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
            unsafe { swap_bytes_u16_avx2(buf) };
            return;
        }
        if buf.len() >= 8 && std::arch::is_x86_feature_detected!("ssse3") {
            unsafe { swap_bytes_u16_ssse3(buf) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if buf.len() >= 8 {
            unsafe { swap_bytes_u16_neon(buf) };
            return;
        }
    }
    for u in buf {
        *u = u.swap_bytes();
    }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn swap_bytes_u16_avx2(buf: &mut [u16]) {
    use core::arch::x86_64::*;
    let shuf = _mm256_setr_epi8(
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
        1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
    );
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut i = 0;
    while i + 16 <= len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let swapped = _mm256_shuffle_epi8(v, shuf);
        unsafe { _mm256_storeu_si256(ptr.add(i) as *mut __m256i, swapped) };
        i += 16;
    }
    for u in &mut buf[i..] {
        *u = u.swap_bytes();
    }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "ssse3")]
unsafe fn swap_bytes_u16_ssse3(buf: &mut [u16]) {
    use core::arch::x86_64::*;
    let shuf = _mm_setr_epi8(1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14);
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= len {
        let v = unsafe { _mm_loadu_si128(ptr.add(i) as *const __m128i) };
        let swapped = _mm_shuffle_epi8(v, shuf);
        unsafe { _mm_storeu_si128(ptr.add(i) as *mut __m128i, swapped) };
        i += 8;
    }
    for u in &mut buf[i..] {
        *u = u.swap_bytes();
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn swap_bytes_u16_neon(buf: &mut [u16]) {
    use core::arch::aarch64::*;
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= len {
        let v = unsafe { vld1q_u8(ptr.add(i) as *const u8) };
        let swapped = vrev16q_u8(v);
        unsafe { vst1q_u8(ptr.add(i) as *mut u8, swapped) };
        i += 8;
    }
    for u in &mut buf[i..] {
        *u = u.swap_bytes();
    }
}

/// Swaps the endianness of every `u32` in `buf` in place using cascading SIMD.
pub fn swap_bytes_u32_in_place(buf: &mut [u32]) {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if buf.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
            unsafe { swap_bytes_u32_avx2(buf) };
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if buf.len() >= 4 {
            unsafe { swap_bytes_u32_neon(buf) };
            return;
        }
    }
    for u in buf {
        *u = u.swap_bytes();
    }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn swap_bytes_u32_avx2(buf: &mut [u32]) {
    use core::arch::x86_64::*;
    let shuf = _mm256_setr_epi8(
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
        3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12,
    );
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut i = 0;
    while i + 8 <= len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let swapped = _mm256_shuffle_epi8(v, shuf);
        unsafe { _mm256_storeu_si256(ptr.add(i) as *mut __m256i, swapped) };
        i += 8;
    }
    for u in &mut buf[i..] {
        *u = u.swap_bytes();
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn swap_bytes_u32_neon(buf: &mut [u32]) {
    use core::arch::aarch64::*;
    let len = buf.len();
    let ptr = buf.as_mut_ptr();
    let mut i = 0;
    while i + 4 <= len {
        let v = unsafe { vld1q_u8(ptr.add(i) as *const u8) };
        let swapped = vrev32q_u8(v);
        unsafe { vst1q_u8(ptr.add(i) as *mut u8, swapped) };
        i += 4;
    }
    for u in &mut buf[i..] {
        *u = u.swap_bytes();
    }
}

/// Returns `true` if every `u16` in `src` is ASCII (`< 0x80`).
#[inline]
pub fn is_ascii_u16(src: &[u16]) -> bool {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    {
        if src.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { is_ascii_u16_avx2(src) };
        }
    }
    src.iter().all(|&u| u < 0x80)
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn is_ascii_u16_avx2(src: &[u16]) -> bool {
    use core::arch::x86_64::*;
    let vhigh = _mm256_set1_epi16(0xFF80u16 as i16);
    let ptr = src.as_ptr();
    let len = src.len();
    let mut i = 0;
    while i + 16 <= len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        if _mm256_testz_si256(v, vhigh) == 0 {
            return false;
        }
        i += 16;
    }
    src[i..].iter().all(|&u| u < 0x80)
}

/// Converts ASCII uppercase code units (`'A'..='Z'`) to lowercase in place using SIMD.
pub fn to_ascii_lowercase_u16(buf: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    if buf.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        unsafe { to_ascii_case_u16_avx2(buf, b'A' as i16, b'Z' as i16, 0x20) };
        return;
    }
    for u in buf {
        if (b'A' as u16..=b'Z' as u16).contains(u) {
            *u |= 0x20;
        }
    }
}

/// Converts ASCII lowercase code units (`'a'..='z'`) to uppercase in place using SIMD.
pub fn to_ascii_uppercase_u16(buf: &mut [u16]) {
    #[cfg(all(target_arch = "x86_64", feature = "std"))]
    if buf.len() >= 16 && std::arch::is_x86_feature_detected!("avx2") {
        unsafe { to_ascii_case_u16_avx2(buf, b'a' as i16, b'z' as i16, -0x20) };
        return;
    }
    for u in buf {
        if (b'a' as u16..=b'z' as u16).contains(u) {
            *u &= !0x20;
        }
    }
}

#[cfg(all(target_arch = "x86_64", feature = "std"))]
#[target_feature(enable = "avx2")]
unsafe fn to_ascii_case_u16_avx2(buf: &mut [u16], lo: i16, hi: i16, delta: i16) {
    use core::arch::x86_64::*;
    let vlo = _mm256_set1_epi16(lo - 1);
    let vhi = _mm256_set1_epi16(hi + 1);
    let vdelta = _mm256_set1_epi16(delta);
    let ptr = buf.as_mut_ptr();
    let len = buf.len();
    let mut i = 0;
    while i + 16 <= len {
        let v = unsafe { _mm256_loadu_si256(ptr.add(i) as *const __m256i) };
        let ge_lo = _mm256_cmpgt_epi16(v, vlo);
        let le_hi = _mm256_cmpgt_epi16(vhi, v);
        let mask = _mm256_and_si256(ge_lo, le_hi);
        let add = _mm256_and_si256(mask, vdelta);
        let out = _mm256_add_epi16(v, add);
        unsafe { _mm256_storeu_si256(ptr.add(i) as *mut __m256i, out) };
        i += 16;
    }
    for u in &mut buf[i..] {
        if (*u as i32) >= (lo as i32) && (*u as i32) <= (hi as i32) {
            *u = ((*u as i32) + (delta as i32)) as u16;
        }
    }
}

/// ASCII case-insensitive equality for two `u16` slices.
#[inline]
pub fn eq_ignore_ascii_case_u16(a: &[u16], b: &[u16]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b.iter()).all(|(&x, &y)| {
        let lx = if (b'A' as u16..=b'Z' as u16).contains(&x) {
            x | 0x20
        } else {
            x
        };
        let ly = if (b'A' as u16..=b'Z' as u16).contains(&y) {
            y | 0x20
        } else {
            y
        };
        lx == ly
    })
}
