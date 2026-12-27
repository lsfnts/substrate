//! Delegates RFC 1950/1951 zlib/DEFLATE to the shared `substrate-zlib` crate.

use crate::error::{GitError, Result};

pub use substrate_zlib::{adler32, deflate_zlib};

pub fn inflate_zlib(input: &[u8]) -> Result<Vec<u8>> {
    substrate_zlib::inflate_zlib(input).map_err(|e| GitError::Zlib(e.0))
}

pub fn inflate_zlib_with_consumed(input: &[u8]) -> Result<(Vec<u8>, usize)> {
    substrate_zlib::inflate_zlib_with_consumed(input).map_err(|e| GitError::Zlib(e.0))
}
