//! Zero-dependency, beyond-SOTA pure-Rust wide string crate with cascading multi-ISA SIMD
//! (`AVX-512BW -> AVX2 -> SSE4.2 -> NEON -> SWAR Scalar`).
//!
//! Supports `#![no_std]` (with `alloc`) and `std` (default feature).
//!
//! ## Highlights
//! - **Cascading SIMD kernels**: vectorized NUL scanning, UTF-16/UTF-32 validation,
//!   UTF-8 ↔ UTF-16 ↔ UTF-32 transcoding, endian byte-swapping, and ASCII case ops.
//! - **Drop-in `widestring` types**: `U16Str`, `U16String`, `U16CStr`, `U16CString`,
//!   `U32Str`, `U32String`, `U32CStr`, `U32CString`, plus platform `Wide*` aliases.
//! - **Strict Unicode types**: `Utf16Str`/`Utf16String` and `Utf32Str`/`Utf32String`
//!   with infallible UTF-8 conversion and zero-cost `&[char]` view.
//! - **Zero-allocation FFI buffers**: `StackU16CString<N>` and `SmallU16CString<N>`.
//! - **Lossless WTF-8**: round-trip ill-formed UTF-16 (Windows paths with unpaired surrogates).
//! - **Zero-proc-macro compile-time literals**: `u16str!`, `u16cstr!`, `u32str!`, `u32cstr!`.

#![cfg_attr(not(feature = "std"), no_std)]

extern crate alloc;

#[forbid(unsafe_code)]
pub mod error;
pub mod simd;
pub mod u16str;
pub mod u32str;
#[forbid(unsafe_code)]
pub mod wtf8;

pub use error::{
    CapacityError, ContainsNul, MissingNulTerminator, NulError, Utf16Error, Utf32Error, Wtf8Error,
};
pub use simd::{SimdTier, active_simd_isa, active_tier};
pub use u16str::{
    SmallU16CString, StackCStringError, StackU16CString, U16CStr, U16CString, U16Display, U16Str,
    U16String, Utf16Str, Utf16String,
};
pub use u32str::{U32CStr, U32CString, U32Str, U32String, Utf32Str, Utf32String};

// Platform-native wide string aliases (UTF-16 on Windows, UTF-32 on Unix).
#[cfg(windows)]
pub type WideChar = u16;
#[cfg(not(windows))]
pub type WideChar = u32;

#[cfg(windows)]
pub type WideStr = U16Str;
#[cfg(not(windows))]
pub type WideStr = U32Str;

#[cfg(windows)]
pub type WideString = U16String;
#[cfg(not(windows))]
pub type WideString = U32String;

#[cfg(windows)]
pub type WideCStr = U16CStr;
#[cfg(not(windows))]
pub type WideCStr = U32CStr;

#[cfg(windows)]
pub type WideCString = U16CString;
#[cfg(not(windows))]
pub type WideCString = U32CString;

// ============================================================================
// Compile-time const UTF-8 -> UTF-16 / UTF-32 encoding helpers (zero proc-macros)
// ============================================================================

#[doc(hidden)]
pub mod __const_encode {
    /// Decodes one UTF-8 scalar value starting at `bytes[i]`, returning `(codepoint, next_i)`.
    #[inline]
    const fn next_cp(bytes: &[u8], i: usize) -> (u32, usize) {
        let b0 = bytes[i];
        if b0 < 0x80 {
            (b0 as u32, i + 1)
        } else if b0 < 0xE0 {
            let b1 = bytes[i + 1];
            ((((b0 & 0x1F) as u32) << 6) | ((b1 & 0x3F) as u32), i + 2)
        } else if b0 < 0xF0 {
            let b1 = bytes[i + 1];
            let b2 = bytes[i + 2];
            (
                (((b0 & 0x0F) as u32) << 12)
                    | (((b1 & 0x3F) as u32) << 6)
                    | ((b2 & 0x3F) as u32),
                i + 3,
            )
        } else {
            let b1 = bytes[i + 1];
            let b2 = bytes[i + 2];
            let b3 = bytes[i + 3];
            (
                (((b0 & 0x07) as u32) << 18)
                    | (((b1 & 0x3F) as u32) << 12)
                    | (((b2 & 0x3F) as u32) << 6)
                    | ((b3 & 0x3F) as u32),
                i + 4,
            )
        }
    }

    /// Computes exact UTF-16 code-unit length of a UTF-8 `&str` at compile time.
    pub const fn utf16_len(s: &str) -> usize {
        let bytes = s.as_bytes();
        let mut i = 0;
        let mut len = 0;
        while i < bytes.len() {
            let (cp, next) = next_cp(bytes, i);
            len += if cp <= 0xFFFF { 1 } else { 2 };
            i = next;
        }
        len
    }

    /// Encodes a UTF-8 `&str` into a fixed `[u16; N]` array at compile time.
    pub const fn encode_utf16<const N: usize>(s: &str, nul_terminate: bool) -> [u16; N] {
        let bytes = s.as_bytes();
        let mut out = [0u16; N];
        let mut i = 0;
        let mut o = 0;
        while i < bytes.len() {
            let (cp, next) = next_cp(bytes, i);
            if nul_terminate && cp == 0 {
                panic!("u16cstr! literal contains an interior NUL character");
            }
            if cp <= 0xFFFF {
                out[o] = cp as u16;
                o += 1;
            } else {
                let adj = cp - 0x10000;
                out[o] = (0xD800 + (adj >> 10)) as u16;
                out[o + 1] = (0xDC00 + (adj & 0x3FF)) as u16;
                o += 2;
            }
            i = next;
        }
        if nul_terminate {
            out[o] = 0;
        }
        out
    }

    /// Computes exact UTF-32 code-unit length of a UTF-8 `&str` at compile time.
    pub const fn utf32_len(s: &str) -> usize {
        let bytes = s.as_bytes();
        let mut i = 0;
        let mut len = 0;
        while i < bytes.len() {
            let (_, next) = next_cp(bytes, i);
            len += 1;
            i = next;
        }
        len
    }

    /// Encodes a UTF-8 `&str` into a fixed `[u32; N]` array at compile time.
    pub const fn encode_utf32<const N: usize>(s: &str, nul_terminate: bool) -> [u32; N] {
        let bytes = s.as_bytes();
        let mut out = [0u32; N];
        let mut i = 0;
        let mut o = 0;
        while i < bytes.len() {
            let (cp, next) = next_cp(bytes, i);
            if nul_terminate && cp == 0 {
                panic!("u32cstr! literal contains an interior NUL character");
            }
            out[o] = cp;
            o += 1;
            i = next;
        }
        if nul_terminate {
            out[o] = 0;
        }
        out
    }
}

/// Compile-time `&'static U16Str` literal stored directly in `.rodata` (zero proc-macros).
#[macro_export]
macro_rules! u16str {
    ($s:expr) => {{
        const __S: &str = $s;
        const __LEN: usize = $crate::__const_encode::utf16_len(__S);
        const __BUF: [u16; __LEN] = $crate::__const_encode::encode_utf16::<__LEN>(__S, false);
        $crate::U16Str::from_slice(&__BUF)
    }};
}

/// Compile-time NUL-terminated `&'static U16CStr` literal stored directly in `.rodata`.
/// Fails to compile if the literal contains an interior NUL.
#[macro_export]
macro_rules! u16cstr {
    ($s:expr) => {{
        const __S: &str = $s;
        const __LEN: usize = $crate::__const_encode::utf16_len(__S) + 1;
        const __BUF: [u16; __LEN] = $crate::__const_encode::encode_utf16::<__LEN>(__S, true);
        // SAFETY: `encode_utf16(..., true)` panics at compile time on interior NULs and appends trailing 0.
        unsafe { $crate::U16CStr::from_slice_unchecked(&__BUF) }
    }};
}

/// Compile-time `&'static U32Str` literal stored directly in `.rodata`.
#[macro_export]
macro_rules! u32str {
    ($s:expr) => {{
        const __S: &str = $s;
        const __LEN: usize = $crate::__const_encode::utf32_len(__S);
        const __BUF: [u32; __LEN] = $crate::__const_encode::encode_utf32::<__LEN>(__S, false);
        $crate::U32Str::from_slice(&__BUF)
    }};
}

/// Compile-time NUL-terminated `&'static U32CStr` literal stored directly in `.rodata`.
/// Fails to compile if the literal contains an interior NUL.
#[macro_export]
macro_rules! u32cstr {
    ($s:expr) => {{
        const __S: &str = $s;
        const __LEN: usize = $crate::__const_encode::utf32_len(__S) + 1;
        const __BUF: [u32; __LEN] = $crate::__const_encode::encode_utf32::<__LEN>(__S, true);
        // SAFETY: `encode_utf32(..., true)` panics at compile time on interior NULs and appends trailing 0.
        unsafe { $crate::U32CStr::from_slice_unchecked(&__BUF) }
    }};
}

// ============================================================================
// Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::String;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn simd_tier_and_nul_scanning() {
        assert!(!active_simd_isa().is_empty());

        // Test NUL scanning across every SIMD boundary (0..=130).
        for len in [0usize, 1, 7, 8, 15, 16, 31, 32, 63, 64, 129] {
            let mut buf16 = vec![b'A' as u16; len];
            assert_eq!(simd::find_nul_u16(&buf16), None);
            buf16.push(0);
            assert_eq!(simd::find_nul_u16(&buf16), Some(len));

            let mut buf32 = vec![b'B' as u32; len];
            assert_eq!(simd::find_nul_u32(&buf32), None);
            buf32.push(0);
            assert_eq!(simd::find_nul_u32(&buf32), Some(len));
        }
    }

    #[test]
    fn utf8_utf16_utf32_simd_roundtrip() {
        let samples = [
            "",
            "Hello, 100% pure Rust cascading SIMD wide strings! 0123456789abcdefghijklmnopqrstuvwxyz",
            "café naïve résumé — 日本語テスト 🚀👨‍👩‍👧‍👦🌍",
            "C:\\Users\\Developer\\Projects\\substrate-widestring\\src\\simd.rs",
        ];
        for s in samples {
            let u16s = U16String::from_str(s);
            assert_eq!(u16s.to_string().unwrap(), s);
            assert_eq!(u16s.to_string_lossy(), s);

            let strict16 = Utf16String::from_str(s);
            assert_eq!(strict16.to_utf8_string(), s);

            let u32_from_16 = strict16.to_utf32_vec();
            let strict32 = Utf32Str::from_slice(&u32_from_16).unwrap();
            assert_eq!(strict32.to_utf8_string(), s);
            assert_eq!(strict32.to_utf16_vec(), strict16.as_slice());

            let u32s = U32String::from_str(s);
            assert_eq!(u32s.to_string().unwrap(), s);
        }
    }

    #[test]
    fn unpaired_surrogates_validation_lossy_and_wtf8() {
        // Long ASCII prefix (exercises AVX2/AVX-512 fast path) + unpaired high & low surrogates + emoji.
        let mut units: Vec<u16> = "0123456789abcdef0123456789abcdef0123456789abcdef"
            .encode_utf16()
            .collect();
        let bad_idx = units.len();
        units.push(0xD800); // unpaired high surrogate
        units.push(b'X' as u16);
        units.push(0xDC00); // unpaired low surrogate
        units.push(0xD83D); // valid surrogate pair for 🚀 (U+1F680)
        units.push(0xDE80);

        let u16s = U16String::from_vec(units.clone());
        let err = u16s.as_utf16().unwrap_err();
        assert_eq!(err.index(), bad_idx);
        assert_eq!(err.code_unit(), 0xD800);
        assert!(u16s.to_string().is_err());

        // Lossy replaces both unpaired surrogates with U+FFFD while preserving 🚀.
        let lossy = u16s.to_string_lossy();
        assert!(lossy.ends_with("\u{FFFD}X\u{FFFD}🚀"));

        // Lossless WTF-8 round-trip preserves exact unpaired surrogates!
        let wtf = u16s.to_wtf8();
        let roundtrip = U16String::from_wtf8(&wtf).unwrap();
        assert_eq!(roundtrip.as_slice(), units.as_slice());
    }

    #[test]
    fn cstring_and_ffi_ptr_roundtrip() {
        let cs = U16CString::from_str("\\\\.\\pipe\\substrate-ipc-0123456789").unwrap();
        assert_eq!(cs.as_slice_with_nul().last(), Some(&0));
        assert_eq!(cs.to_string().unwrap(), "\\\\.\\pipe\\substrate-ipc-0123456789");

        // SAFETY: `cs` is a valid NUL-terminated buffer.
        let from_ptr = unsafe { U16CStr::from_ptr_str(cs.as_ptr()) };
        assert_eq!(from_ptr, cs.as_ucstr());

        // Interior NUL rejected cleanly.
        let err = U16CString::from_str("abc\0def").unwrap_err();
        assert_eq!(err.nul_position(), 3);

        // Truncate mode stops at first NUL.
        let trunc = U16CString::from_str_truncate("abc\0def");
        assert_eq!(trunc.to_string().unwrap(), "abc");

        // U32CString FFI round-trip.
        let c32 = U32CString::from_str("POSIX wchar_t 🌍").unwrap();
        let p32 = unsafe { U32CStr::from_ptr_str(c32.as_ptr()) };
        assert_eq!(p32.to_string().unwrap(), "POSIX wchar_t 🌍");
    }

    #[test]
    fn stack_and_small_u16_cstring_zero_alloc() {
        let stack = StackU16CString::<64>::from_str("C:\\Windows\\System32\\kernel32.dll").unwrap();
        assert_eq!(stack.to_string().unwrap(), "C:\\Windows\\System32\\kernel32.dll");
        assert_eq!(stack.as_slice_with_nul()[stack.len()], 0);

        // Overflow returns exact required capacity.
        let too_big = StackU16CString::<4>::from_str("abcd");
        assert!(matches!(too_big, Err(StackCStringError::Capacity(_))));

        // SmallU16CString stays inline for short strings and spills cleanly for long ones.
        let inline = SmallU16CString::<16>::from_str("short").unwrap();
        assert!(inline.is_inline());
        assert_eq!(inline.to_string().unwrap(), "short");

        let heap = SmallU16CString::<16>::from_str("this string definitely exceeds 15 units").unwrap();
        assert!(!heap.is_inline());
        assert_eq!(heap.to_string().unwrap(), "this string definitely exceeds 15 units");
    }

    #[test]
    fn endianness_bom_and_simd_ascii_case() {
        let orig = U16String::from_str("Hello_World_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ");
        let mut be = vec![0xFE, 0xFF];
        be.extend_from_slice(&orig.to_be_bytes());
        let decoded_be = U16String::from_bytes_with_bom(&be);
        assert_eq!(decoded_be, orig);

        let mut le = vec![0xFF, 0xFE];
        le.extend_from_slice(&orig.to_le_bytes());
        let decoded_le = U16String::from_bytes_with_bom(&le);
        assert_eq!(decoded_le, orig);

        let mut lower = orig.clone();
        lower.make_ascii_lowercase();
        assert!(lower.eq_ignore_ascii_case(&orig));
        assert_eq!(
            lower.to_string().unwrap(),
            "hello_world_0123456789_abcdefghijklmnopqrstuvwxyz"
        );

        let mut upper = lower.clone();
        upper.make_ascii_uppercase();
        assert_eq!(
            upper.to_string().unwrap(),
            "HELLO_WORLD_0123456789_ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        );
    }

    #[test]
    fn compile_time_const_macros() {
        const S16: &U16Str = u16str!("Hello 🌍!");
        const C16: &U16CStr = u16cstr!("\\\\.\\pipe\\const-pipe-🚀");
        const S32: &U32Str = u32str!("Hello 🌍!");
        const C32: &U32CStr = u32cstr!("POSIX-const-🚀");

        assert_eq!(S16.to_string().unwrap(), "Hello 🌍!");
        assert_eq!(C16.to_string().unwrap(), "\\\\.\\pipe\\const-pipe-🚀");
        assert_eq!(C16.as_slice_with_nul().last(), Some(&0));
        assert_eq!(S32.to_string().unwrap(), "Hello 🌍!");
        assert_eq!(C32.to_string().unwrap(), "POSIX-const-🚀");
        assert_eq!(C32.as_slice_with_nul().last(), Some(&0));
    }

    #[test]
    fn utf32_validation_and_char_slice_view() {
        let s = Utf32String::from_str("Rust 🦀 Unicode");
        let chars: String = s.as_char_slice().iter().collect();
        assert_eq!(chars, "Rust 🦀 Unicode");

        // Reject surrogate and out-of-range codepoints in UTF-32.
        let bad_sur = [b'A' as u32, 0xD800];
        assert_eq!(Utf32Str::from_slice(&bad_sur).unwrap_err().index(), 1);
        let bad_hi = [b'A' as u32; 10];
        let mut with_oor = bad_hi.to_vec();
        with_oor.push(0x11_0000);
        assert_eq!(Utf32Str::from_slice(&with_oor).unwrap_err().index(), 10);
    }
}
