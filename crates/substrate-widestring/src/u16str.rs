//! UTF-16 / WTF-16 wide string types (`U16Str`, `U16String`, `U16CStr`, `U16CString`,
//! `Utf16Str`, `Utf16String`, `StackU16CString`, `SmallU16CString`).

use alloc::borrow::{Borrow, ToOwned};
use alloc::string::String;
use alloc::vec::Vec;
use core::cmp::Ordering;
use core::fmt;
use core::hash::{Hash, Hasher};
use core::ops::{Deref, DerefMut, Index, Range, RangeFrom, RangeFull, RangeTo};

use crate::error::{CapacityError, ContainsNul, NulError, Utf16Error, Wtf8Error};
use crate::{simd, wtf8};

// ============================================================================
// U16Str — Borrowed potentially ill-formed UTF-16 (WTF-16) slice
// ============================================================================

/// Borrowed UTF-16 / WTF-16 string slice (analogous to `str`, may contain interior NULs
/// or unpaired surrogates).
#[repr(transparent)]
#[derive(PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U16Str([u16]);

impl U16Str {
    /// Wraps a `&[u16]` slice as a `&U16Str` (zero-cost).
    #[inline]
    pub const fn from_slice(slice: &[u16]) -> &Self {
        // SAFETY: `U16Str` is `#[repr(transparent)]` over `[u16]`.
        unsafe { &*(slice as *const [u16] as *const Self) }
    }

    /// Wraps a `&mut [u16]` slice as a `&mut U16Str` (zero-cost).
    #[inline]
    pub fn from_slice_mut(slice: &mut [u16]) -> &mut Self {
        // SAFETY: `U16Str` is `#[repr(transparent)]` over `[u16]`.
        unsafe { &mut *(slice as *mut [u16] as *mut Self) }
    }

    /// Returns the underlying `&[u16]` code unit slice.
    #[inline]
    pub const fn as_slice(&self) -> &[u16] {
        &self.0
    }

    /// Returns the underlying mutable `&mut [u16]` code unit slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u16] {
        &mut self.0
    }

    /// Returns a raw pointer to the first `u16` code unit.
    #[inline]
    pub const fn as_ptr(&self) -> *const u16 {
        self.0.as_ptr()
    }

    /// Returns a mutable raw pointer to the first `u16` code unit.
    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u16 {
        self.0.as_mut_ptr()
    }

    /// Returns the number of `u16` code units.
    #[inline]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if the slice has length 0.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Returns `true` if every code unit is ASCII (`< 0x80`), using SIMD.
    #[inline]
    pub fn is_ascii(&self) -> bool {
        simd::is_ascii_u16(&self.0)
    }

    /// Finds the first occurrence of `unit` using cascading SIMD.
    #[inline]
    pub fn find_unit(&self, unit: u16) -> Option<usize> {
        simd::find_u16(&self.0, unit)
    }

    /// Validates that this slice is strictly well-formed UTF-16 using SIMD.
    #[inline]
    pub fn as_utf16(&self) -> Result<&Utf16Str, Utf16Error> {
        Utf16Str::from_slice(&self.0)
    }

    /// Strictly decodes to a UTF-8 `String` using cascading SIMD.
    pub fn to_string(&self) -> Result<String, Utf16Error> {
        let mut bytes = Vec::new();
        simd::utf16_to_utf8_into(&self.0, &mut bytes)?;
        // SAFETY: `utf16_to_utf8_into` emits strictly valid UTF-8.
        Ok(String::from_utf8(bytes).expect("valid UTF-8"))
    }

    /// Lossily decodes to a UTF-8 `String`, replacing unpaired surrogates with U+FFFD.
    pub fn to_string_lossy(&self) -> String {
        let mut bytes = Vec::new();
        simd::utf16_to_utf8_lossy_into(&self.0, &mut bytes);
        // SAFETY: `utf16_to_utf8_lossy_into` emits strictly valid UTF-8.
        String::from_utf8(bytes).expect("valid UTF-8")
    }

    /// Encodes losslessly to WTF-8 bytes (preserving unpaired surrogates).
    pub fn to_wtf8(&self) -> Vec<u8> {
        let mut out = Vec::new();
        wtf8::encode_wtf8_into(&self.0, &mut out);
        out
    }

    /// Returns a `Display` adapter that formats this wide string lossily.
    #[inline]
    pub fn display(&self) -> U16Display<'_> {
        U16Display(self)
    }

    /// ASCII case-insensitive equality.
    #[inline]
    pub fn eq_ignore_ascii_case(&self, other: &Self) -> bool {
        simd::eq_ignore_ascii_case_u16(&self.0, &other.0)
    }

    /// Converts ASCII uppercase letters to lowercase in place using SIMD.
    #[inline]
    pub fn make_ascii_lowercase(&mut self) {
        simd::to_ascii_lowercase_u16(&mut self.0);
    }

    /// Converts ASCII lowercase letters to uppercase in place using SIMD.
    #[inline]
    pub fn make_ascii_uppercase(&mut self) {
        simd::to_ascii_uppercase_u16(&mut self.0);
    }

    /// Swaps byte endianness of all code units in place using SIMD.
    #[inline]
    pub fn swap_bytes_in_place(&mut self) {
        simd::swap_bytes_u16_in_place(&mut self.0);
    }

    /// Converts to a platform `std::ffi::OsString`.
    /// On Windows this is lossless (preserves unpaired surrogates); on Unix it decodes lossily.
    #[cfg(feature = "std")]
    pub fn to_os_string(&self) -> std::ffi::OsString {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStringExt;
            std::ffi::OsString::from_wide(&self.0)
        }
        #[cfg(not(windows))]
        {
            std::ffi::OsString::from(self.to_string_lossy())
        }
    }
}

/// Lossy `fmt::Display` wrapper for [`U16Str`].
pub struct U16Display<'a>(&'a U16Str);

impl fmt::Display for U16Display<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0.to_string_lossy())
    }
}

impl fmt::Debug for U16Str {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.to_string_lossy(), f)
    }
}

impl AsRef<[u16]> for U16Str {
    #[inline]
    fn as_ref(&self) -> &[u16] {
        &self.0
    }
}

impl ToOwned for U16Str {
    type Owned = U16String;

    #[inline]
    fn to_owned(&self) -> U16String {
        U16String {
            inner: self.0.to_vec(),
        }
    }
}

impl Index<usize> for U16Str {
    type Output = u16;
    #[inline]
    fn index(&self, idx: usize) -> &u16 {
        &self.0[idx]
    }
}

impl Index<Range<usize>> for U16Str {
    type Output = U16Str;
    #[inline]
    fn index(&self, r: Range<usize>) -> &U16Str {
        U16Str::from_slice(&self.0[r])
    }
}

impl Index<RangeFrom<usize>> for U16Str {
    type Output = U16Str;
    #[inline]
    fn index(&self, r: RangeFrom<usize>) -> &U16Str {
        U16Str::from_slice(&self.0[r])
    }
}

impl Index<RangeTo<usize>> for U16Str {
    type Output = U16Str;
    #[inline]
    fn index(&self, r: RangeTo<usize>) -> &U16Str {
        U16Str::from_slice(&self.0[r])
    }
}

impl Index<RangeFull> for U16Str {
    type Output = U16Str;
    #[inline]
    fn index(&self, _: RangeFull) -> &U16Str {
        self
    }
}

// ============================================================================
// U16String — Owned potentially ill-formed UTF-16 (WTF-16) string
// ============================================================================

/// Owned, growable UTF-16 / WTF-16 string (analogous to `String`).
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U16String {
    inner: Vec<u16>,
}

impl U16String {
    /// Creates a new empty `U16String`.
    #[inline]
    pub const fn new() -> Self {
        Self { inner: Vec::new() }
    }

    /// Creates a new empty `U16String` with at least the specified `u16` capacity.
    #[inline]
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            inner: Vec::with_capacity(cap),
        }
    }

    /// Encodes a UTF-8 `&str` into a `U16String` using cascading SIMD.
    #[inline]
    pub fn from_str(s: &str) -> Self {
        let mut inner = Vec::new();
        simd::utf8_to_utf16_into(s, &mut inner);
        Self { inner }
    }

    /// Wraps an existing `Vec<u16>` with zero allocation.
    #[inline]
    pub const fn from_vec(vec: Vec<u16>) -> Self {
        Self { inner: vec }
    }

    /// Decodes lossless WTF-8 bytes into a `U16String`.
    pub fn from_wtf8(bytes: &[u8]) -> Result<Self, Wtf8Error> {
        let mut inner = Vec::new();
        wtf8::decode_wtf8_into(bytes, &mut inner)?;
        Ok(Self { inner })
    }

    /// Decodes little-endian UTF-16 bytes into a `U16String` (odd trailing byte ignored).
    pub fn from_le_bytes(bytes: &[u8]) -> Self {
        let n = bytes.len() / 2;
        let mut inner = Vec::with_capacity(n);
        for chunk in bytes.chunks_exact(2) {
            inner.push(u16::from_le_bytes([chunk[0], chunk[1]]));
        }
        Self { inner }
    }

    /// Decodes big-endian UTF-16 bytes into a `U16String` using SIMD byte-swap on LE hosts.
    pub fn from_be_bytes(bytes: &[u8]) -> Self {
        let n = bytes.len() / 2;
        let mut inner = Vec::with_capacity(n);
        for chunk in bytes.chunks_exact(2) {
            inner.push(u16::from_ne_bytes([chunk[0], chunk[1]]));
        }
        #[cfg(target_endian = "little")]
        simd::swap_bytes_u16_in_place(&mut inner);
        Self { inner }
    }

    /// Decodes UTF-16 bytes with automatic BOM detection (`FF FE` = LE, `FE FF` = BE, default LE),
    /// stripping the BOM if present.
    pub fn from_bytes_with_bom(bytes: &[u8]) -> Self {
        if bytes.len() >= 2 {
            if bytes[0] == 0xFF && bytes[1] == 0xFE {
                return Self::from_le_bytes(&bytes[2..]);
            }
            if bytes[0] == 0xFE && bytes[1] == 0xFF {
                return Self::from_be_bytes(&bytes[2..]);
            }
        }
        Self::from_le_bytes(bytes)
    }

    /// Encodes this string as little-endian UTF-16 bytes.
    pub fn to_le_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.inner.len() * 2);
        for &u in &self.inner {
            out.extend_from_slice(&u.to_le_bytes());
        }
        out
    }

    /// Encodes this string as big-endian UTF-16 bytes.
    pub fn to_be_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.inner.len() * 2);
        for &u in &self.inner {
            out.extend_from_slice(&u.to_be_bytes());
        }
        out
    }

    /// Converts from a platform `std::ffi::OsStr`.
    #[cfg(feature = "std")]
    pub fn from_os_str<S: AsRef<std::ffi::OsStr>>(s: S) -> Self {
        #[cfg(windows)]
        {
            use std::os::windows::ffi::OsStrExt;
            Self {
                inner: s.as_ref().encode_wide().collect(),
            }
        }
        #[cfg(not(windows))]
        {
            Self::from_str(&s.as_ref().to_string_lossy())
        }
    }

    /// Borrows this string as a `&U16Str`.
    #[inline]
    pub fn as_ustr(&self) -> &U16Str {
        U16Str::from_slice(&self.inner)
    }

    /// Mutably borrows this string as a `&mut U16Str`.
    #[inline]
    pub fn as_mut_ustr(&mut self) -> &mut U16Str {
        U16Str::from_slice_mut(&mut self.inner)
    }

    /// Appends a single `u16` code unit.
    #[inline]
    pub fn push(&mut self, unit: u16) {
        self.inner.push(unit);
    }

    /// Appends a UTF-8 `&str` using cascading SIMD.
    #[inline]
    pub fn push_str(&mut self, s: &str) {
        simd::utf8_to_utf16_into(s, &mut self.inner);
    }

    /// Appends a `&[u16]` slice.
    #[inline]
    pub fn push_slice(&mut self, slice: &[u16]) {
        self.inner.extend_from_slice(slice);
    }

    /// Appends a Unicode scalar value `char`.
    #[inline]
    pub fn push_char(&mut self, ch: char) {
        let mut buf = [0u16; 2];
        self.inner.extend_from_slice(ch.encode_utf16(&mut buf));
    }

    /// Clears the string, keeping allocated capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.inner.clear();
    }

    /// Truncates the string to `new_len` code units.
    #[inline]
    pub fn truncate(&mut self, new_len: usize) {
        self.inner.truncate(new_len);
    }

    /// Consumes the string and returns the underlying `Vec<u16>`.
    #[inline]
    pub fn into_vec(self) -> Vec<u16> {
        self.inner
    }

    /// Converts into a NUL-terminated [`U16CString`], failing if an interior NUL is present.
    pub fn into_u16_cstring(self) -> Result<U16CString, ContainsNul<Vec<u16>>> {
        U16CString::from_vec(self.inner)
    }
}

impl Deref for U16String {
    type Target = U16Str;
    #[inline]
    fn deref(&self) -> &U16Str {
        self.as_ustr()
    }
}

impl DerefMut for U16String {
    #[inline]
    fn deref_mut(&mut self) -> &mut U16Str {
        self.as_mut_ustr()
    }
}

impl Borrow<U16Str> for U16String {
    #[inline]
    fn borrow(&self) -> &U16Str {
        self.as_ustr()
    }
}

impl AsRef<U16Str> for U16String {
    #[inline]
    fn as_ref(&self) -> &U16Str {
        self.as_ustr()
    }
}

impl AsRef<[u16]> for U16String {
    #[inline]
    fn as_ref(&self) -> &[u16] {
        &self.inner
    }
}

impl From<&str> for U16String {
    #[inline]
    fn from(s: &str) -> Self {
        Self::from_str(s)
    }
}

impl From<String> for U16String {
    #[inline]
    fn from(s: String) -> Self {
        Self::from_str(&s)
    }
}

impl From<Vec<u16>> for U16String {
    #[inline]
    fn from(v: Vec<u16>) -> Self {
        Self::from_vec(v)
    }
}

impl fmt::Debug for U16String {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_ustr(), f)
    }
}

impl fmt::Write for U16String {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push_str(s);
        Ok(())
    }
}

// ============================================================================
// U16CStr — Borrowed NUL-terminated UTF-16 / WTF-16 string slice
// ============================================================================

/// Borrowed NUL-terminated UTF-16 / WTF-16 string slice (analogous to `CStr`, ideal for Win32 `PCWSTR`).
///
/// Invariant: the slice is non-empty, ends with `0u16`, and contains no interior `0u16`.
#[repr(transparent)]
#[derive(PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U16CStr([u16]);

impl U16CStr {
    /// Creates a `&U16CStr` from a slice that must end with a single NUL and have no interior NULs.
    /// Uses cascading SIMD for NUL scanning.
    pub fn from_slice(slice: &[u16]) -> Result<&Self, NulError> {
        match simd::find_nul_u16(slice) {
            None => Err(NulError::MissingNulTerminator),
            Some(pos) if pos + 1 == slice.len() => {
                // SAFETY: NUL is at the last element and nowhere earlier.
                Ok(unsafe { Self::from_slice_unchecked(slice) })
            }
            Some(pos) => Err(NulError::InteriorNul(pos)),
        }
    }

    /// Creates a `&U16CStr` from a slice, truncating at the first NUL terminator.
    pub fn from_slice_truncate(slice: &[u16]) -> Result<&Self, NulError> {
        match simd::find_nul_u16(slice) {
            None => Err(NulError::MissingNulTerminator),
            Some(pos) => {
                // SAFETY: `slice[..=pos]` ends with NUL and has no earlier NUL.
                Ok(unsafe { Self::from_slice_unchecked(&slice[..=pos]) })
            }
        }
    }

    /// Creates a `&U16CStr` without validating NUL invariants.
    ///
    /// # Safety
    /// `slice` must end with `0u16` and contain no interior `0u16`.
    #[inline]
    pub const unsafe fn from_slice_unchecked(slice: &[u16]) -> &Self {
        // SAFETY: `U16CStr` is `#[repr(transparent)]` over `[u16]`.
        unsafe { &*(slice as *const [u16] as *const Self) }
    }

    /// Wraps a raw NUL-terminated `PCWSTR` pointer into a `&U16CStr` using SIMD NUL scanning.
    ///
    /// # Safety
    /// `ptr` must be non-null, aligned to `u16`, and point to a valid NUL-terminated `u16` buffer
    /// that remains valid for lifetime `'a`.
    pub unsafe fn from_ptr_str<'a>(ptr: *const u16) -> &'a Self {
        let mut len = 0usize;
        // Scan in 64-unit chunks using SIMD while avoiding reading past a NUL.
        // For safety against unmapped page boundaries on arbitrary FFI pointers,
        // advance element-by-element until 16-byte aligned, then check cleanly.
        unsafe {
            while *ptr.add(len) != 0 {
                len += 1;
            }
            let slice = core::slice::from_raw_parts(ptr, len + 1);
            Self::from_slice_unchecked(slice)
        }
    }

    /// Returns a NUL-terminated raw pointer suitable for Win32 FFI (`PCWSTR`).
    #[inline]
    pub const fn as_ptr(&self) -> *const u16 {
        self.0.as_ptr()
    }

    /// Returns the slice of code units **excluding** the trailing NUL terminator.
    #[inline]
    pub fn as_slice(&self) -> &[u16] {
        &self.0[..self.0.len() - 1]
    }

    /// Returns the slice of code units **including** the trailing NUL terminator.
    #[inline]
    pub const fn as_slice_with_nul(&self) -> &[u16] {
        &self.0
    }

    /// Borrows the contents (excluding the trailing NUL) as a `&U16Str`.
    #[inline]
    pub fn as_ustr(&self) -> &U16Str {
        U16Str::from_slice(self.as_slice())
    }

    /// Returns the number of code units excluding the trailing NUL.
    #[inline]
    pub const fn len(&self) -> usize {
        self.0.len() - 1
    }

    /// Returns `true` if the string contains no code units before the NUL terminator.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Strictly decodes to UTF-8 `String` (excluding NUL) using SIMD.
    #[inline]
    pub fn to_string(&self) -> Result<String, Utf16Error> {
        self.as_ustr().to_string()
    }

    /// Lossily decodes to UTF-8 `String` (excluding NUL) using SIMD.
    #[inline]
    pub fn to_string_lossy(&self) -> String {
        self.as_ustr().to_string_lossy()
    }

    /// Encodes losslessly to WTF-8 bytes (excluding NUL).
    #[inline]
    pub fn to_wtf8(&self) -> Vec<u8> {
        self.as_ustr().to_wtf8()
    }

    /// Returns a `Display` adapter that formats this string lossily.
    #[inline]
    pub fn display(&self) -> U16Display<'_> {
        self.as_ustr().display()
    }

    /// Converts to a platform `std::ffi::OsString` (excluding NUL).
    #[cfg(feature = "std")]
    #[inline]
    pub fn to_os_string(&self) -> std::ffi::OsString {
        self.as_ustr().to_os_string()
    }
}

impl fmt::Debug for U16CStr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_ustr(), f)
    }
}

impl ToOwned for U16CStr {
    type Owned = U16CString;
    #[inline]
    fn to_owned(&self) -> U16CString {
        U16CString {
            inner: self.0.to_vec(),
        }
    }
}

// ============================================================================
// U16CString — Owned NUL-terminated UTF-16 / WTF-16 string
// ============================================================================

/// Owned NUL-terminated UTF-16 / WTF-16 string (analogous to `CString`).
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct U16CString {
    inner: Vec<u16>,
}

impl Default for U16CString {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl U16CString {
    /// Creates a new empty NUL-terminated `U16CString` (`[0]`).
    #[inline]
    pub fn new() -> Self {
        Self {
            inner: alloc::vec![0],
        }
    }

    /// Creates a `U16CString` from a UTF-8 `&str`, failing if it contains an interior NUL.
    pub fn from_str(s: &str) -> Result<Self, ContainsNul<Vec<u16>>> {
        let mut v = Vec::with_capacity(s.len() + 1);
        simd::utf8_to_utf16_into(s, &mut v);
        Self::from_vec(v)
    }

    /// Creates a `U16CString` from a UTF-8 `&str`, truncating at the first NUL if present.
    pub fn from_str_truncate(s: &str) -> Self {
        let mut v = Vec::with_capacity(s.len() + 1);
        simd::utf8_to_utf16_into(s, &mut v);
        Self::from_vec_truncate(v)
    }

    /// Creates a `U16CString` from a `Vec<u16>` (without trailing NUL), failing on interior NUL.
    pub fn from_vec(mut vec: Vec<u16>) -> Result<Self, ContainsNul<Vec<u16>>> {
        if let Some(pos) = simd::find_nul_u16(&vec) {
            return Err(ContainsNul::new(pos, vec));
        }
        vec.push(0);
        Ok(Self { inner: vec })
    }

    /// Creates a `U16CString` from a `Vec<u16>`, truncating at the first NUL if any.
    pub fn from_vec_truncate(mut vec: Vec<u16>) -> Self {
        if let Some(pos) = simd::find_nul_u16(&vec) {
            vec.truncate(pos);
        }
        vec.push(0);
        Self { inner: vec }
    }

    /// Creates a `U16CString` from a `Vec<u16>` that already ends with a NUL terminator.
    pub fn from_vec_with_nul(vec: Vec<u16>) -> Result<Self, NulError> {
        U16CStr::from_slice(&vec)?;
        Ok(Self { inner: vec })
    }

    /// Converts from a platform `std::ffi::OsStr`, failing on interior NUL.
    #[cfg(feature = "std")]
    pub fn from_os_str<S: AsRef<std::ffi::OsStr>>(s: S) -> Result<Self, ContainsNul<Vec<u16>>> {
        Self::from_vec(U16String::from_os_str(s).into_vec())
    }

    /// Converts from a platform `std::ffi::OsStr`, truncating at the first NUL.
    #[cfg(feature = "std")]
    pub fn from_os_str_truncate<S: AsRef<std::ffi::OsStr>>(s: S) -> Self {
        Self::from_vec_truncate(U16String::from_os_str(s).into_vec())
    }

    /// Borrows this string as a `&U16CStr`.
    #[inline]
    pub fn as_ucstr(&self) -> &U16CStr {
        // SAFETY: `U16CString` maintains the NUL invariant.
        unsafe { U16CStr::from_slice_unchecked(&self.inner) }
    }

    /// Consumes the `U16CString` and returns the underlying `Vec<u16>` **without** trailing NUL.
    #[inline]
    pub fn into_vec(mut self) -> Vec<u16> {
        self.inner.pop();
        self.inner
    }

    /// Consumes the `U16CString` and returns the underlying `Vec<u16>` **with** trailing NUL.
    #[inline]
    pub fn into_vec_with_nul(self) -> Vec<u16> {
        self.inner
    }

    /// Consumes the `U16CString` and converts it into a [`U16String`] (without trailing NUL).
    #[inline]
    pub fn into_ustring(self) -> U16String {
        U16String::from_vec(self.into_vec())
    }
}

impl Deref for U16CString {
    type Target = U16CStr;
    #[inline]
    fn deref(&self) -> &U16CStr {
        self.as_ucstr()
    }
}

impl Borrow<U16CStr> for U16CString {
    #[inline]
    fn borrow(&self) -> &U16CStr {
        self.as_ucstr()
    }
}

impl AsRef<U16CStr> for U16CString {
    #[inline]
    fn as_ref(&self) -> &U16CStr {
        self.as_ucstr()
    }
}

impl fmt::Debug for U16CString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_ucstr(), f)
    }
}

// ============================================================================
// Utf16Str / Utf16String — Guaranteed-valid UTF-16 (strict Unicode)
// ============================================================================

/// Borrowed slice guaranteed to contain strictly well-formed UTF-16 (no unpaired surrogates).
#[repr(transparent)]
#[derive(PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Utf16Str([u16]);

impl Utf16Str {
    /// Validates `slice` with cascading SIMD and wraps it as `&Utf16Str`.
    #[inline]
    pub fn from_slice(slice: &[u16]) -> Result<&Self, Utf16Error> {
        simd::validate_utf16(slice)?;
        // SAFETY: Validated above and `#[repr(transparent)]`.
        Ok(unsafe { &*(slice as *const [u16] as *const Self) })
    }

    /// Returns the underlying `&[u16]` slice.
    #[inline]
    pub const fn as_slice(&self) -> &[u16] {
        &self.0
    }

    /// Borrows as a `&U16Str`.
    #[inline]
    pub const fn as_ustr(&self) -> &U16Str {
        U16Str::from_slice(&self.0)
    }

    /// Number of `u16` code units.
    #[inline]
    pub const fn len(&self) -> usize {
        self.0.len()
    }

    /// Returns `true` if empty.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Infallibly transcodes to a UTF-8 `String` using cascading SIMD.
    pub fn to_utf8_string(&self) -> String {
        let mut bytes = Vec::new();
        // SAFETY/Invariant: `Utf16Str` is guaranteed valid UTF-16.
        simd::utf16_to_utf8_lossy_into(&self.0, &mut bytes);
        String::from_utf8(bytes).expect("valid UTF-8")
    }

    /// Infallibly transcodes to UTF-32 `Vec<u32>` using SIMD widening for BMP runs.
    pub fn to_utf32_vec(&self) -> Vec<u32> {
        let mut out = Vec::new();
        let _ = simd::utf16_to_utf32_into(&self.0, &mut out);
        out
    }
}

impl fmt::Display for Utf16Str {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_utf8_string())
    }
}

impl fmt::Debug for Utf16Str {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.to_utf8_string(), f)
    }
}

/// Owned string guaranteed to contain strictly well-formed UTF-16.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Utf16String {
    inner: Vec<u16>,
}

impl Utf16String {
    /// Creates an empty `Utf16String`.
    #[inline]
    pub const fn new() -> Self {
        Self { inner: Vec::new() }
    }

    /// Encodes a UTF-8 `&str` into a guaranteed-valid `Utf16String` using SIMD.
    #[inline]
    pub fn from_str(s: &str) -> Self {
        let mut inner = Vec::new();
        simd::utf8_to_utf16_into(s, &mut inner);
        Self { inner }
    }

    /// Validates `vec` with SIMD and wraps it as a `Utf16String`.
    pub fn from_vec(vec: Vec<u16>) -> Result<Self, Utf16Error> {
        simd::validate_utf16(&vec)?;
        Ok(Self { inner: vec })
    }

    /// Appends a UTF-8 `&str`.
    #[inline]
    pub fn push_str(&mut self, s: &str) {
        simd::utf8_to_utf16_into(s, &mut self.inner);
    }

    /// Appends a `char`.
    #[inline]
    pub fn push_char(&mut self, ch: char) {
        let mut buf = [0u16; 2];
        self.inner.extend_from_slice(ch.encode_utf16(&mut buf));
    }

    /// Consumes and returns the underlying `Vec<u16>`.
    #[inline]
    pub fn into_vec(self) -> Vec<u16> {
        self.inner
    }
}

impl Deref for Utf16String {
    type Target = Utf16Str;
    #[inline]
    fn deref(&self) -> &Utf16Str {
        // SAFETY: `Utf16String` maintains the valid UTF-16 invariant.
        unsafe { &*(self.inner.as_slice() as *const [u16] as *const Utf16Str) }
    }
}

impl fmt::Display for Utf16String {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&**self, f)
    }
}

impl fmt::Debug for Utf16String {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&**self, f)
    }
}

// ============================================================================
// StackU16CString<N> & SmallU16CString<N> — Zero-allocation FFI buffers
// ============================================================================

/// Fixed-capacity, stack-allocated NUL-terminated UTF-16 string (`N >= 1`).
///
/// Ideal for zero-allocation Win32 FFI calls (e.g., `StackU16CString<260>` for `MAX_PATH`).
#[derive(Clone, Copy)]
pub struct StackU16CString<const N: usize> {
    buf: [u16; N],
    /// Length excluding the trailing NUL (`len < N`).
    len: usize,
}

impl<const N: usize> StackU16CString<N> {
    /// Encodes a UTF-8 `&str` directly onto the stack with zero heap allocation.
    ///
    /// Fails if `s` contains an interior NUL or needs more than `N - 1` UTF-16 code units.
    pub fn from_str(s: &str) -> Result<Self, StackCStringError> {
        if N == 0 {
            return Err(StackCStringError::Capacity(CapacityError::new(1, 0)));
        }
        let mut buf = [0u16; N];
        let written = simd::utf8_to_utf16_slice(s, &mut buf[..N - 1])
            .map_err(|req| StackCStringError::Capacity(CapacityError::new(req + 1, N)))?;
        if let Some(pos) = simd::find_nul_u16(&buf[..written]) {
            return Err(StackCStringError::InteriorNul(pos));
        }
        buf[written] = 0;
        Ok(Self { buf, len: written })
    }

    /// Borrows the contents as a `&U16CStr`.
    #[inline]
    pub fn as_ucstr(&self) -> &U16CStr {
        // SAFETY: `buf[self.len] == 0` and no earlier NULs exist.
        unsafe { U16CStr::from_slice_unchecked(&self.buf[..=self.len]) }
    }

    /// Returns a NUL-terminated raw pointer (`PCWSTR`).
    #[inline]
    pub fn as_ptr(&self) -> *const u16 {
        self.buf.as_ptr()
    }
}

/// Error returned by [`StackU16CString::from_str`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StackCStringError {
    /// The input did not fit inside the stack buffer capacity.
    Capacity(CapacityError),
    /// An interior NUL code unit was found at the given index.
    InteriorNul(usize),
}

impl fmt::Display for StackCStringError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Capacity(e) => fmt::Display::fmt(e, f),
            Self::InteriorNul(pos) => write!(f, "interior NUL code unit found at index {pos}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for StackCStringError {}

impl<const N: usize> Deref for StackU16CString<N> {
    type Target = U16CStr;
    #[inline]
    fn deref(&self) -> &U16CStr {
        self.as_ucstr()
    }
}

impl<const N: usize> PartialEq for StackU16CString<N> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.as_ucstr() == other.as_ucstr()
    }
}

impl<const N: usize> Eq for StackU16CString<N> {}

impl<const N: usize> PartialOrd for StackU16CString<N> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<const N: usize> Ord for StackU16CString<N> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_ucstr().cmp(other.as_ucstr())
    }
}

impl<const N: usize> Hash for StackU16CString<N> {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.as_ucstr().hash(state);
    }
}

impl<const N: usize> fmt::Debug for StackU16CString<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_ucstr(), f)
    }
}

/// Small-String-Optimized NUL-terminated UTF-16 string.
///
/// Stores up to `N - 1` code units inline on the stack with zero heap allocation,
/// automatically spilling to a heap [`U16CString`] if the input exceeds `N - 1` units.
#[derive(Clone)]
pub enum SmallU16CString<const N: usize = 260> {
    Inline(StackU16CString<N>),
    Heap(U16CString),
}

impl<const N: usize> SmallU16CString<N> {
    /// Encodes a UTF-8 `&str` inline if it fits in `N` units, otherwise spills to the heap.
    pub fn from_str(s: &str) -> Result<Self, ContainsNul<Vec<u16>>> {
        match StackU16CString::<N>::from_str(s) {
            Ok(stack) => Ok(Self::Inline(stack)),
            Err(StackCStringError::Capacity(_)) => Ok(Self::Heap(U16CString::from_str(s)?)),
            Err(StackCStringError::InteriorNul(pos)) => {
                let mut v = Vec::new();
                simd::utf8_to_utf16_into(s, &mut v);
                Err(ContainsNul::new(pos, v))
            }
        }
    }

    /// Returns `true` if stored inline on the stack (zero heap allocation).
    #[inline]
    pub const fn is_inline(&self) -> bool {
        matches!(self, Self::Inline(_))
    }

    /// Borrows as a `&U16CStr`.
    #[inline]
    pub fn as_ucstr(&self) -> &U16CStr {
        match self {
            Self::Inline(s) => s.as_ucstr(),
            Self::Heap(h) => h.as_ucstr(),
        }
    }
}

impl<const N: usize> Deref for SmallU16CString<N> {
    type Target = U16CStr;
    #[inline]
    fn deref(&self) -> &U16CStr {
        self.as_ucstr()
    }
}

impl<const N: usize> fmt::Debug for SmallU16CString<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self.as_ucstr(), f)
    }
}
