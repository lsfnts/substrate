//! Error types for wide string construction, NUL termination, and transcoding.

use core::fmt;

/// Error returned when a buffer contains an unexpected interior NUL code unit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContainsNul<T> {
    nul_position: usize,
    inner: T,
}

impl<T> ContainsNul<T> {
    #[inline]
    pub(crate) fn new(nul_position: usize, inner: T) -> Self {
        Self {
            nul_position,
            inner,
        }
    }

    /// Returns the index (in code units) of the first interior NUL.
    #[inline]
    pub fn nul_position(&self) -> usize {
        self.nul_position
    }

    /// Consumes the error and returns the underlying buffer.
    #[inline]
    pub fn into_inner(self) -> T {
        self.inner
    }
}

impl<T> fmt::Display for ContainsNul<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "interior NUL code unit found at index {}", self.nul_position)
    }
}

#[cfg(feature = "std")]
impl<T: fmt::Debug> std::error::Error for ContainsNul<T> {}

/// Error returned when a slice does not end with a NUL terminator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MissingNulTerminator;

impl fmt::Display for MissingNulTerminator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("missing trailing NUL terminator")
    }
}

#[cfg(feature = "std")]
impl std::error::Error for MissingNulTerminator {}

/// Error returned when constructing a C-style wide string from a slice that either
/// lacks a trailing NUL or contains an interior NUL before the end.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NulError {
    /// No NUL terminator was found anywhere in the slice.
    MissingNulTerminator,
    /// An interior NUL was found at the given index before the final element.
    InteriorNul(usize),
}

impl fmt::Display for NulError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingNulTerminator => f.write_str("missing trailing NUL terminator"),
            Self::InteriorNul(pos) => write!(f, "interior NUL code unit found at index {pos}"),
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for NulError {}

/// Error returned when validating or decoding UTF-16 data containing an unpaired surrogate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Utf16Error {
    index: usize,
    code_unit: u16,
}

impl Utf16Error {
    #[inline]
    pub(crate) fn new(index: usize, code_unit: u16) -> Self {
        Self { index, code_unit }
    }

    /// Returns the index (in `u16` code units) of the invalid surrogate.
    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    /// Returns the offending unpaired surrogate code unit.
    #[inline]
    pub fn code_unit(&self) -> u16 {
        self.code_unit
    }
}

impl fmt::Display for Utf16Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "unpaired UTF-16 surrogate 0x{:04X} at index {}",
            self.code_unit, self.index
        )
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Utf16Error {}

/// Error returned when validating or decoding UTF-32 data containing an invalid scalar value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Utf32Error {
    index: usize,
    code_unit: u32,
}

impl Utf32Error {
    #[inline]
    pub(crate) fn new(index: usize, code_unit: u32) -> Self {
        Self { index, code_unit }
    }

    /// Returns the index (in `u32` code units) of the invalid Unicode scalar value.
    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    /// Returns the offending `u32` value.
    #[inline]
    pub fn code_unit(&self) -> u32 {
        self.code_unit
    }
}

impl fmt::Display for Utf32Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "invalid UTF-32 scalar value 0x{:08X} at index {}",
            self.code_unit, self.index
        )
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Utf32Error {}

/// Error returned when decoding invalid WTF-8 bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Wtf8Error {
    index: usize,
}

impl Wtf8Error {
    #[inline]
    pub(crate) fn new(index: usize) -> Self {
        Self { index }
    }

    /// Byte index where invalid WTF-8 was encountered.
    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }
}

impl fmt::Display for Wtf8Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "invalid WTF-8 byte sequence at index {}", self.index)
    }
}

#[cfg(feature = "std")]
impl std::error::Error for Wtf8Error {}

/// Error returned when a fixed-capacity stack wide string buffer overflows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapacityError {
    required: usize,
    capacity: usize,
}

impl CapacityError {
    #[inline]
    pub(crate) fn new(required: usize, capacity: usize) -> Self {
        Self { required, capacity }
    }

    /// Required number of code units (including NUL terminator).
    #[inline]
    pub fn required(&self) -> usize {
        self.required
    }

    /// Available stack buffer capacity in code units.
    #[inline]
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}

impl fmt::Display for CapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "stack wide string buffer too small: need {} code units, capacity is {}",
            self.required, self.capacity
        )
    }
}

#[cfg(feature = "std")]
impl std::error::Error for CapacityError {}
