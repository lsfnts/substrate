//! UTF-32 wide string types (`U32Str`, `U32String`, `U32CStr`, `U32CString`, `Utf32Str`, `Utf32String`).

use alloc::borrow::{Borrow, ToOwned};
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::ops::{Deref, DerefMut};

use crate::error::{ContainsNul, NulError, Utf32Error};
use crate::simd;

// ============================================================================
// U32Str / U32String
// ============================================================================

/// Borrowed arbitrary `u32` wide string slice (analogous to `str`, may contain interior NULs).
#[repr(transparent)]
#[derive(PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U32Str([u32]);

impl U32Str {
    /// Wraps a `&[u32]` slice as a `&U32Str`.
    #[inline]
    pub const fn from_slice(slice: &[u32]) -> &Self {
        // SAFETY: `U32Str` is `#[repr(transparent)]` over `[u32]`.
        unsafe { &*(slice as *const [u32] as *const Self) }
    }

    /// Wraps a `&mut [u32]` slice as a `&mut U32Str`.
    #[inline]
    pub fn from_slice_mut(slice: &mut [u32]) -> &mut Self {
        // SAFETY: `U32Str` is `#[repr(transparent)]` over `[u32]`.
        unsafe { &mut *(slice as *mut [u32] as *mut Self) }
    }

    /// Returns the underlying `&[u32]` slice.
    #[inline]
    pub const fn as_slice(&self) -> &[u32] {
        &self.0
    }

    /// Returns a raw pointer to the first `u32` code unit.
    #[inline]
    pub const fn as_ptr(&self) -> *const u32 {
        self.0.as_ptr()
    }

    /// Number of `u32` code units.
    #[inline]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Finds the first occurrence of `unit` using cascading SIMD.
    #[inline]
    pub fn find_unit(&self, unit: u32) -> Option<usize> {
        simd::find_u32(&self.0, unit)
    }

    /// Validates that every element is a valid Unicode scalar value using SIMD.
    #[inline]
    pub fn as_utf32(&self) -> Result<&Utf32Str, Utf32Error> {
        Utf32Str::from_slice(&self.0)
    }

    /// Strictly decodes to a UTF-8 `String`.
    pub fn to_string(&self) -> Result<String, Utf32Error> {
        let mut bytes = Vec::new();
        simd::utf32_to_utf8_into(&self.0, &mut bytes)?;
        // SAFETY: `utf32_to_utf8_into` emits strictly valid UTF-8.
        Ok(String::from_utf8(bytes).expect("valid UTF-8"))
    }

    /// Lossily decodes to a UTF-8 `String`, replacing invalid scalars with U+FFFD.
    pub fn to_string_lossy(&self) -> String {
        let mut bytes = Vec::new();
        simd::utf32_to_utf8_lossy_into(&self.0, &mut bytes);
        // SAFETY: `utf32_to_utf8_lossy_into` emits strictly valid UTF-8.
        String::from_utf8(bytes).expect("valid UTF-8")
    }

    /// Swaps byte endianness of all `u32` units in place using SIMD.
    #[inline]
    pub fn swap_bytes_in_place(&mut self) {
        simd::swap_bytes_u32_in_place(&mut self.0);
    }

    /// Converts to a platform `std::ffi::OsString`.
    #[cfg(feature = "std")]
    pub fn to_os_string(&self) -> std::ffi::OsString {
        std::ffi::OsString::from(self.to_string_lossy())
    }
}

impl fmt::Debug for U32Str {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.to_string_lossy(), f)
    }
}

impl ToOwned for U32Str {
    type Owned = U32String;
    #[inline]
    fn to_owned(&self) -> U32String {
        U32String {
            inner: self.0.to_vec(),
        }
    }
}

/// Owned, growable UTF-32 wide string.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U32String {
    inner: Vec<u32>,
}

impl U32String {
    /// Creates an empty `U32String`.
    #[inline]
    pub const fn new() -> Self {
        Self { inner: Vec::new() }
    }

    /// Encodes a UTF-8 `&str` into a `U32String` using SIMD for ASCII runs.
    #[inline]
    pub fn from_str(s: &str) -> Self {
        let mut inner = Vec::new();
        simd::utf8_to_utf32_into(s, &mut inner);
        Self { inner }
    }

    /// Wraps an existing `Vec<u32>`.
    #[inline]
    pub const fn from_vec(vec: Vec<u32>) -> Self {
        Self { inner: vec }
    }

    /// Decodes little-endian UTF-32 bytes into a `U32String`.
    pub fn from_le_bytes(bytes: &[u8]) -> Self {
        let mut inner = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            inner.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Self { inner }
    }

    /// Decodes big-endian UTF-32 bytes into a `U32String` using SIMD byte-swap on LE hosts.
    pub fn from_be_bytes(bytes: &[u8]) -> Self {
        let mut inner = Vec::with_capacity(bytes.len() / 4);
        for chunk in bytes.chunks_exact(4) {
            inner.push(u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        #[cfg(target_endian = "little")]
        simd::swap_bytes_u32_in_place(&mut inner);
        Self { inner }
    }

    /// Appends a UTF-8 `&str`.
    #[inline]
    pub fn push_str(&mut self, s: &str) {
        simd::utf8_to_utf32_into(s, &mut self.inner);
    }

    /// Appends a single `u32` code unit.
    #[inline]
    pub fn push(&mut self, unit: u32) {
        self.inner.push(unit);
    }

    /// Borrows as `&U32Str`.
    #[inline]
    pub fn as_ustr(&self) -> &U32Str {
        U32Str::from_slice(&self.inner)
    }

    /// Consumes and returns the underlying `Vec<u32>`.
    #[inline]
    pub fn into_vec(self) -> Vec<u32> {
        self.inner
    }
}

impl Deref for U32String {
    type Target = U32Str;
    #[inline]
    fn deref(&self) -> &U32Str {
        self.as_ustr()
    }
}

impl DerefMut for U32String {
    #[inline]
    fn deref_mut(&mut self) -> &mut U32Str {
        U32Str::from_slice_mut(&mut self.inner)
    }
}

impl Borrow<U32Str> for U32String {
    #[inline]
    fn borrow(&self) -> &U32Str {
        self.as_ustr()
    }
}

impl fmt::Debug for U32String {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_ustr(), f)
    }
}

// ============================================================================
// U32CStr / U32CString — NUL-terminated UTF-32 strings (POSIX wchar_t*)
// ============================================================================

/// Borrowed NUL-terminated UTF-32 string slice (analogous to `CStr`, ideal for POSIX `wchar_t*`).
#[repr(transparent)]
#[derive(PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U32CStr([u32]);

impl U32CStr {
    /// Creates a `&U32CStr` from a slice ending in a single NUL with no interior NULs.
    pub fn from_slice(slice: &[u32]) -> Result<&Self, NulError> {
        match simd::find_nul_u32(slice) {
            None => Err(NulError::MissingNulTerminator),
            Some(pos) if pos + 1 == slice.len() => Ok(unsafe { Self::from_slice_unchecked(slice) }),
            Some(pos) => Err(NulError::InteriorNul(pos)),
        }
    }

    /// Creates a `&U32CStr` without validating NUL invariants.
    ///
    /// # Safety
    /// `slice` must end with `0u32` and contain no interior `0u32`.
    #[inline]
    pub const unsafe fn from_slice_unchecked(slice: &[u32]) -> &Self {
        unsafe { &*(slice as *const [u32] as *const Self) }
    }

    /// Wraps a raw NUL-terminated `const u32*` pointer into a `&U32CStr`.
    ///
    /// # Safety
    /// `ptr` must be non-null, aligned to `u32`, and point to a valid NUL-terminated buffer.
    pub unsafe fn from_ptr_str<'a>(ptr: *const u32) -> &'a Self {
        let mut len = 0usize;
        unsafe {
            while *ptr.add(len) != 0 {
                len += 1;
            }
            let slice = core::slice::from_raw_parts(ptr, len + 1);
            Self::from_slice_unchecked(slice)
        }
    }

    /// Returns a NUL-terminated raw pointer.
    #[inline]
    pub const fn as_ptr(&self) -> *const u32 {
        self.0.as_ptr()
    }

    /// Returns the slice excluding the trailing NUL.
    #[inline]
    pub fn as_slice(&self) -> &[u32] {
        &self.0[..self.0.len() - 1]
    }

    /// Returns the slice including the trailing NUL.
    #[inline]
    pub const fn as_slice_with_nul(&self) -> &[u32] {
        &self.0
    }

    /// Borrows as `&U32Str` (excluding NUL).
    #[inline]
    pub fn as_ustr(&self) -> &U32Str {
        U32Str::from_slice(self.as_slice())
    }

    /// Length excluding trailing NUL.
    #[inline]
    pub const fn len(&self) -> usize {
        self.0.len() - 1
    }

    /// Returns `true` if empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Strictly decodes to UTF-8 `String`.
    #[inline]
    pub fn to_string(&self) -> Result<String, Utf32Error> {
        self.as_ustr().to_string()
    }

    /// Lossily decodes to UTF-8 `String`.
    #[inline]
    pub fn to_string_lossy(&self) -> String {
        self.as_ustr().to_string_lossy()
    }
}

impl fmt::Debug for U32CStr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_ustr(), f)
    }
}

impl ToOwned for U32CStr {
    type Owned = U32CString;
    #[inline]
    fn to_owned(&self) -> U32CString {
        U32CString {
            inner: self.0.to_vec(),
        }
    }
}

/// Owned NUL-terminated UTF-32 string.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U32CString {
    inner: Vec<u32>,
}

impl Default for U32CString {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl U32CString {
    /// Creates an empty NUL-terminated `U32CString`.
    #[inline]
    pub fn new() -> Self {
        Self {
            inner: alloc::vec![0],
        }
    }

    /// Creates a `U32CString` from a UTF-8 `&str`, failing on interior NUL.
    pub fn from_str(s: &str) -> Result<Self, ContainsNul<Vec<u32>>> {
        let mut v = Vec::with_capacity(s.len() + 1);
        simd::utf8_to_utf32_into(s, &mut v);
        Self::from_vec(v)
    }

    /// Creates a `U32CString` from a `Vec<u32>` without trailing NUL, failing on interior NUL.
    pub fn from_vec(mut vec: Vec<u32>) -> Result<Self, ContainsNul<Vec<u32>>> {
        if let Some(pos) = simd::find_nul_u32(&vec) {
            return Err(ContainsNul::new(pos, vec));
        }
        vec.push(0);
        Ok(Self { inner: vec })
    }

    /// Borrows as `&U32CStr`.
    #[inline]
    pub fn as_ucstr(&self) -> &U32CStr {
        unsafe { U32CStr::from_slice_unchecked(&self.inner) }
    }

    /// Consumes and returns the `Vec<u32>` without trailing NUL.
    #[inline]
    pub fn into_vec(mut self) -> Vec<u32> {
        self.inner.pop();
        self.inner
    }
}

impl Deref for U32CString {
    type Target = U32CStr;
    #[inline]
    fn deref(&self) -> &U32CStr {
        self.as_ucstr()
    }
}

impl Borrow<U32CStr> for U32CString {
    #[inline]
    fn borrow(&self) -> &U32CStr {
        self.as_ucstr()
    }
}

impl fmt::Debug for U32CString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_ucstr(), f)
    }
}

// ============================================================================
// Utf32Str / Utf32String — Guaranteed-valid UTF-32 (strict Unicode)
// ============================================================================

/// Borrowed slice guaranteed to contain only valid Unicode scalar values.
#[repr(transparent)]
#[derive(PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Utf32Str([u32]);

impl Utf32Str {
    /// Validates `slice` with SIMD and wraps it as `&Utf32Str`.
    #[inline]
    pub fn from_slice(slice: &[u32]) -> Result<&Self, Utf32Error> {
        simd::validate_utf32(slice)?;
        Ok(unsafe { &*(slice as *const [u32] as *const Self) })
    }

    /// Views this slice as `&[char]` (zero-cost, since every `u32` is a valid scalar value).
    #[inline]
    pub const fn as_char_slice(&self) -> &[char] {
        // SAFETY: Every element was validated as a Unicode scalar value and `char` has the same layout as `u32`.
        unsafe { &*(&self.0 as *const [u32] as *const [char]) }
    }

    /// Infallibly transcodes to UTF-8 `String`.
    pub fn to_utf8_string(&self) -> String {
        let mut bytes = Vec::new();
        simd::utf32_to_utf8_lossy_into(&self.0, &mut bytes);
        String::from_utf8(bytes).expect("valid UTF-8")
    }

    /// Infallibly transcodes to UTF-16 `Vec<u16>`.
    pub fn to_utf16_vec(&self) -> Vec<u16> {
        let mut out = Vec::new();
        let _ = simd::utf32_to_utf16_into(&self.0, &mut out);
        out
    }
}

impl fmt::Display for Utf32Str {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_utf8_string())
    }
}

impl fmt::Debug for Utf32Str {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.to_utf8_string(), f)
    }
}

/// Owned string guaranteed to contain only valid Unicode scalar values.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Utf32String {
    inner: Vec<u32>,
}

impl Utf32String {
    /// Encodes a UTF-8 `&str` into a guaranteed-valid `Utf32String`.
    #[inline]
    pub fn from_str(s: &str) -> Self {
        let mut inner = Vec::new();
        simd::utf8_to_utf32_into(s, &mut inner);
        Self { inner }
    }

    /// Validates `vec` and wraps it as a `Utf32String`.
    pub fn from_vec(vec: Vec<u32>) -> Result<Self, Utf32Error> {
        simd::validate_utf32(&vec)?;
        Ok(Self { inner: vec })
    }
}

impl Deref for Utf32String {
    type Target = Utf32Str;
    #[inline]
    fn deref(&self) -> &Utf32Str {
        unsafe { &*(self.inner.as_slice() as *const [u32] as *const Utf32Str) }
    }
}
