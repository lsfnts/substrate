//! Git object models (`Blob`, `Tree`, `Commit`, `Tag`) with parsing and serialization.

use std::cmp::Ordering;

use crate::error::{GitError, Result};
use crate::oid::Oid;
use crate::simd;

/// Git object type tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ObjectKind {
    Commit,
    Tree,
    Blob,
    Tag,
}

impl ObjectKind {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Commit => "commit",
            Self::Tree => "tree",
            Self::Blob => "blob",
            Self::Tag => "tag",
        }
    }

    pub fn from_str(s: &str) -> Result<Self> {
        match s {
            "commit" => Ok(Self::Commit),
            "tree" => Ok(Self::Tree),
            "blob" => Ok(Self::Blob),
            "tag" => Ok(Self::Tag),
            other => Err(GitError::InvalidObject(format!("unknown object kind '{other}'"))),
        }
    }

    pub fn from_pack_type(t: u8) -> Result<Self> {
        match t {
            1 => Ok(Self::Commit),
            2 => Ok(Self::Tree),
            3 => Ok(Self::Blob),
            4 => Ok(Self::Tag),
            other => Err(GitError::InvalidPack(format!("unknown pack object type {other}"))),
        }
    }
}

/// Raw decompressed Git object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GitObject {
    pub kind: ObjectKind,
    pub oid: Oid,
    pub data: Vec<u8>,
}

/// Single entry inside a Git `Tree` object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TreeEntry {
    pub mode: u32,
    pub name: String,
    pub oid: Oid,
}

impl TreeEntry {
    #[inline]
    pub fn is_tree(&self) -> bool {
        self.mode == 0o040000
    }

    /// Git's canonical tree entry comparison (directories sort as if suffixed with `'/'`).
    pub fn cmp_git_order(&self, other: &Self) -> Ordering {
        let a = self.name.as_bytes();
        let b = other.name.as_bytes();
        let min_len = a.len().min(b.len());
        match a[..min_len].cmp(&b[..min_len]) {
            Ordering::Equal => {
                let ca = if a.len() > min_len {
                    a[min_len]
                } else if self.is_tree() {
                    b'/'
                } else {
                    0
                };
                let cb = if b.len() > min_len {
                    b[min_len]
                } else if other.is_tree() {
                    b'/'
                } else {
                    0
                };
                ca.cmp(&cb)
            }
            ord => ord,
        }
    }
}

/// Parsed Git tree object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tree {
    pub oid: Oid,
    pub entries: Vec<TreeEntry>,
}

impl Tree {
    pub fn parse(oid: Oid, data: &[u8]) -> Result<Self> {
        let mut entries = Vec::new();
        let mut i = 0;
        while i < data.len() {
            let sp = simd::find_byte(&data[i..], b' ')
                .ok_or_else(|| GitError::InvalidObject("malformed tree entry mode".into()))?;
            let mode_str = std::str::from_utf8(&data[i..i + sp])
                .map_err(|_| GitError::InvalidObject("non-UTF-8 tree mode".into()))?;
            let mode = u32::from_str_radix(mode_str, 8)
                .map_err(|_| GitError::InvalidObject(format!("invalid octal mode '{mode_str}'")))?;
            i += sp + 1;

            let nul = simd::find_byte(&data[i..], 0)
                .ok_or_else(|| GitError::InvalidObject("malformed tree entry name".into()))?;
            let name = String::from_utf8_lossy(&data[i..i + nul]).into_owned();
            i += nul + 1;

            if i + 20 > data.len() {
                return Err(GitError::InvalidObject("truncated tree entry OID".into()));
            }
            let entry_oid = Oid::from_slice(&data[i..i + 20])?;
            i += 20;

            entries.push(TreeEntry {
                mode,
                name,
                oid: entry_oid,
            });
        }
        Ok(Self { oid, entries })
    }

    /// Serializes tree entries in Git's canonical binary format.
    pub fn serialize(entries: &[TreeEntry]) -> Vec<u8> {
        let mut sorted = entries.to_vec();
        sorted.sort_by(TreeEntry::cmp_git_order);
        let mut out = Vec::new();
        for e in sorted {
            out.extend_from_slice(format!("{:o} ", e.mode).as_bytes());
            out.extend_from_slice(e.name.as_bytes());
            out.push(0);
            out.extend_from_slice(e.oid.as_bytes());
        }
        out
    }

    pub fn get(&self, name: &str) -> Option<&TreeEntry> {
        self.entries.iter().find(|e| e.name == name)
    }
}

/// Author or committer signature.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Signature {
    pub name: String,
    pub email: String,
    pub timestamp: i64,
    pub tz_offset: String,
}

impl Signature {
    pub fn parse(raw: &str) -> Self {
        let raw = raw.trim();
        let (name_part, rest) = match raw.find('<') {
            Some(idx) => (raw[..idx].trim(), &raw[idx + 1..]),
            None => (raw, ""),
        };
        let (email_part, time_part) = match rest.find('>') {
            Some(idx) => (rest[..idx].trim(), rest[idx + 1..].trim()),
            None => (rest.trim(), ""),
        };
        let mut parts = time_part.split_whitespace();
        let timestamp = parts
            .next()
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(0);
        let tz_offset = parts.next().unwrap_or("+0000").to_string();
        Self {
            name: name_part.to_string(),
            email: email_part.to_string(),
            timestamp,
            tz_offset,
        }
    }

    pub fn format_git(&self) -> String {
        format!(
            "{} <{}> {} {}",
            self.name, self.email, self.timestamp, self.tz_offset
        )
    }
}

/// Parsed Git commit object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Commit {
    pub oid: Oid,
    pub tree: Oid,
    pub parents: Vec<Oid>,
    pub author: Signature,
    pub committer: Signature,
    pub message: String,
}

impl Commit {
    pub fn parse(oid: Oid, data: &[u8]) -> Result<Self> {
        let text = String::from_utf8_lossy(data);
        let (headers, message) = match text.split_once("\n\n") {
            Some((h, m)) => (h, m.to_string()),
            None => (text.as_ref(), String::new()),
        };

        let mut tree = None;
        let mut parents = Vec::new();
        let mut author = None;
        let mut committer = None;

        for line in headers.lines() {
            if let Some(rest) = line.strip_prefix("tree ") {
                tree = Some(Oid::from_hex(rest.trim())?);
            } else if let Some(rest) = line.strip_prefix("parent ") {
                parents.push(Oid::from_hex(rest.trim())?);
            } else if let Some(rest) = line.strip_prefix("author ") {
                author = Some(Signature::parse(rest));
            } else if let Some(rest) = line.strip_prefix("committer ") {
                committer = Some(Signature::parse(rest));
            }
        }

        Ok(Self {
            oid,
            tree: tree.ok_or_else(|| GitError::InvalidObject("commit missing tree header".into()))?,
            parents,
            author: author.unwrap_or_else(|| Signature::parse("Unknown <unknown@localhost> 0 +0000")),
            committer: committer
                .unwrap_or_else(|| Signature::parse("Unknown <unknown@localhost> 0 +0000")),
            message,
        })
    }

    pub fn serialize(
        tree: Oid,
        parents: &[Oid],
        author: &Signature,
        committer: &Signature,
        message: &str,
    ) -> Vec<u8> {
        let mut s = String::new();
        s.push_str(&format!("tree {tree}\n"));
        for p in parents {
            s.push_str(&format!("parent {p}\n"));
        }
        s.push_str(&format!("author {}\n", author.format_git()));
        s.push_str(&format!("committer {}\n", committer.format_git()));
        s.push('\n');
        s.push_str(message);
        if !message.ends_with('\n') {
            s.push('\n');
        }
        s.into_bytes()
    }
}

/// Parsed annotated Git tag object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tag {
    pub oid: Oid,
    pub target: Oid,
    pub target_kind: ObjectKind,
    pub name: String,
    pub message: String,
}

impl Tag {
    pub fn parse(oid: Oid, data: &[u8]) -> Result<Self> {
        let text = String::from_utf8_lossy(data);
        let (headers, message) = match text.split_once("\n\n") {
            Some((h, m)) => (h, m.to_string()),
            None => (text.as_ref(), String::new()),
        };
        let mut target = None;
        let mut target_kind = ObjectKind::Commit;
        let mut name = String::new();
        for line in headers.lines() {
            if let Some(rest) = line.strip_prefix("object ") {
                target = Some(Oid::from_hex(rest.trim())?);
            } else if let Some(rest) = line.strip_prefix("type ") {
                target_kind = ObjectKind::from_str(rest.trim())?;
            } else if let Some(rest) = line.strip_prefix("tag ") {
                name = rest.trim().to_string();
            }
        }
        Ok(Self {
            oid,
            target: target.ok_or_else(|| GitError::InvalidObject("tag missing object header".into()))?,
            target_kind,
            name,
            message,
        })
    }
}
