# `substrate-widestring`

A **100% pure Rust**, **zero-dependency**, `#![no_std]`-compatible rewrite of `widestring` with cascading multi-ISA SIMD (`AVX-512BW -> AVX2 -> SSE4.2 -> NEON -> SWAR Scalar`).

## What Makes It Beyond-SOTA
- **Cascading Runtime SIMD (`src/simd.rs`)**:
  - Vectorized NUL and code-unit scanning (`find_nul_u16`, `find_nul_u32`) at 32/16/8 units per iteration + 64-bit SWAR fallback.
  - Vectorized UTF-16 & UTF-32 validation (surrogate-free fast skipping at memory bandwidth).
  - Vectorized UTF-8 ↔ UTF-16 ↔ UTF-32 ASCII/BMP fast-path transcoding.
  - Vectorized endian byte-swapping (`swap_bytes_u16_in_place`, `swap_bytes_u32_in_place`) and ASCII case folding (`make_ascii_lowercase`, `make_ascii_uppercase`).
- **Zero-Allocation Win32 FFI Buffers**:
  - `StackU16CString<N>` encodes UTF-8 directly into a NUL-terminated `[u16; N]` on the stack.
  - `SmallU16CString<N>` stays inline up to `N - 1` units (default `260` for `MAX_PATH`) and automatically spills to `U16CString` for longer paths.
- **Full `widestring` + Strict Unicode Type Hierarchy**:
  - Possibly ill-formed (WTF-16 / arbitrary `u32`): `U16Str`, `U16String`, `U16CStr`, `U16CString`, `U32Str`, `U32String`, `U32CStr`, `U32CString`, plus platform `Wide*` aliases.
  - Strictly validated Unicode: `Utf16Str`/`Utf16String` (infallible UTF-8 conversion) and `Utf32Str`/`Utf32String` (zero-cost `&[char]` view).
  - Lossless **WTF-8** round-tripping (`to_wtf8` / `from_wtf8`) for Windows paths containing unpaired surrogates.
- **Zero-Proc-Macro Compile-Time Literals**:
  - `u16str!`, `u16cstr!`, `u32str!`, `u32cstr!` encode directly into `.rodata` via `const fn` with compile-time interior-NUL checks.

## Quick Start

```rust
use substrate_widestring::{
    SmallU16CString, StackU16CString, U16CStr, U16CString, U16String, u16cstr,
};

// Compile-time .rodata PCWSTR literal (zero runtime cost)
const PIPE: &U16CStr = u16cstr!("\\\\.\\pipe\\my-app");

// Zero-allocation stack buffer for Win32 FFI
let path = StackU16CString::<260>::from_str("C:\\Windows\\System32\\kernel32.dll").unwrap();
let _pcwstr: *const u16 = path.as_ptr();

// Small-string-optimized (inline up to 259 units, spills to heap if longer)
let s = SmallU16CString::<260>::from_str("short-path").unwrap();
assert!(s.is_inline());

// SIMD UTF-8 <-> UTF-16 & lossless WTF-8
let w = U16String::from_str("Hello 🌍");
assert_eq!(w.to_string().unwrap(), "Hello 🌍");
```

## Build & Test

```bash
cargo check --all-targets
cargo test
cargo check --no-default-features   # verifies #![no_std] + alloc
```
