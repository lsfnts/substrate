//! Error types for `git2xx`, powered by `substrate-error`.

use std::io;

/// Result alias for `git2xx` operations.
pub type Result<T> = std::result::Result<T, GitError>;

substrate_error::define_error! {
    /// Structured error type for pure-Rust Git operations.
    pub enum GitError {
        #[from] #[msg("I/O error: {0}")]
        Io(io::Error),
        #[msg("not found: {0}")]
        NotFound(String),
        #[msg("invalid Git object: {0}")]
        InvalidObject(String),
        #[msg("invalid OID: {0}")]
        InvalidOid(String),
        #[msg("invalid packfile: {0}")]
        InvalidPack(String),
        #[msg("invalid Git index: {0}")]
        InvalidIndex(String),
        #[msg("invalid reference: {0}")]
        InvalidRef(String),
        #[msg("invalid config: {0}")]
        InvalidConfig(String),
        #[msg("zlib error: {0}")]
        Zlib(String),
        #[msg("regex error: {0}")]
        Regex(String),
        #[msg("ambiguous reference: {0}")]
        Ambiguous(String),
    }
}

impl From<substrate_regex::RegexError> for GitError {
    fn from(e: substrate_regex::RegexError) -> Self {
        Self::Regex(e.to_string())
    }
}
