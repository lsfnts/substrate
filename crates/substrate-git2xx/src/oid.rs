//! Git Object Identifier (`Oid`, 20-byte SHA-1) with fast hex encode/decode.

use std::fmt;
use std::str::FromStr;

use crate::error::{GitError, Result};
use crate::simd;

/// 20-byte SHA-1 Git Object Identifier.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct Oid([u8; 20]);

impl Oid {
    /// All-zero OID (`0000000000000000000000000000000000000000`).
    pub const ZERO: Self = Self([0u8; 20]);

    /// Constructs an `Oid` from raw 20 bytes.
    #[inline]
    pub const fn from_bytes(bytes: [u8; 20]) -> Self {
        Self(bytes)
    }

    /// Constructs an `Oid` from a 20-byte slice.
    #[inline]
    pub fn from_slice(slice: &[u8]) -> Result<Self> {
        if slice.len() != 20 {
            return Err(GitError::InvalidOid(format!(
                "expected 20 bytes, got {}",
                slice.len()
            )));
        }
        let mut arr = [0u8; 20];
        arr.copy_from_slice(slice);
        Ok(Self(arr))
    }

    /// Parses a 40-character hexadecimal SHA-1 string.
    pub fn from_hex(hex: &str) -> Result<Self> {
        let b = hex.as_bytes();
        if b.len() != 40 {
            return Err(GitError::InvalidOid(format!(
                "expected 40 hex chars, got {}",
                b.len()
            )));
        }
        let mut out = [0u8; 20];
        if !simd::decode_hex_20(b, &mut out) {
            return Err(GitError::InvalidOid(format!("invalid hex in OID '{hex}'")));
        }
        Ok(Self(out))
    }

    /// Returns the raw 20-byte digest.
    #[inline]
    pub const fn as_bytes(&self) -> &[u8; 20] {
        &self.0
    }

    /// Returns `true` if all 20 bytes are zero.
    #[inline]
    pub const fn is_zero(&self) -> bool {
        let mut i = 0;
        while i < 20 {
            if self.0[i] != 0 {
                return false;
            }
            i += 1;
        }
        true
    }

    /// Encodes the OID to a 40-character lowercase hexadecimal string using SIMD.
    #[inline]
    pub fn to_hex(&self) -> String {
        let mut buf = [0u8; 40];
        simd::encode_hex_20(&self.0, &mut buf);
        String::from_utf8(buf.to_vec()).expect("hex is valid ASCII")
    }

    /// Returns `true` if this OID's lowercase hex representation starts with `prefix` (case-insensitive).
    pub fn starts_with_hex(&self, prefix: &str) -> bool {
        let p = prefix.as_bytes();
        if p.is_empty() || p.len() > 40 {
            return false;
        }
        let mut hex = [0u8; 40];
        simd::encode_hex_20(&self.0, &mut hex);
        hex[..p.len()].eq_ignore_ascii_case(p)
    }
}

impl FromStr for Oid {
    type Err = GitError;
    fn from_str(s: &str) -> Result<Self> {
        Self::from_hex(s)
    }
}

impl fmt::Display for Oid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut buf = [0u8; 40];
        simd::encode_hex_20(&self.0, &mut buf);
        let s = std::str::from_utf8(&buf).expect("hex is valid ASCII");
        f.write_str(s)
    }
}

impl fmt::Debug for Oid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Oid({})", self)
    }
}
