//! Git Index (`DIRC`) v2, v3, and v4 (prefix-compressed) parser & v2 writer.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use crate::error::{GitError, Result};
use crate::oid::Oid;
use crate::simd;

/// A single entry in `.git/index`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IndexEntry {
    pub ctime_sec: u32,
    pub ctime_nsec: u32,
    pub mtime_sec: u32,
    pub mtime_nsec: u32,
    pub dev: u32,
    pub ino: u32,
    pub mode: u32,
    pub uid: u32,
    pub gid: u32,
    pub file_size: u32,
    pub oid: Oid,
    pub flags: u16,
    pub path: String,
}

impl IndexEntry {
    /// Returns the merge stage (`0` = normal, `1..=3` = conflict).
    #[inline]
    pub const fn stage(&self) -> u8 {
        ((self.flags >> 12) & 0x3) as u8
    }

    /// Creates a minimal normal-file index entry (for writing/committing).
    pub fn new_blob(path: String, oid: Oid, file_size: u32, mode: u32) -> Self {
        let name_len = path.len().min(0x0FFF) as u16;
        Self {
            ctime_sec: 0,
            ctime_nsec: 0,
            mtime_sec: 0,
            mtime_nsec: 0,
            dev: 0,
            ino: 0,
            mode,
            uid: 0,
            gid: 0,
            file_size,
            oid,
            flags: name_len,
            path,
        }
    }
}

/// Parsed Git index (`.git/index`).
#[derive(Debug, Clone, Default)]
pub struct GitIndex {
    pub version: u32,
    pub entries: BTreeMap<String, IndexEntry>,
}

impl GitIndex {
    /// Reads and parses `<git_dir>/index` (v2, v3, or v4). Returns an empty index if missing.
    pub fn read(git_dir: &Path) -> Result<Self> {
        let path = git_dir.join("index");
        if !path.is_file() {
            return Ok(Self {
                version: 2,
                entries: BTreeMap::new(),
            });
        }
        let data = fs::read(&path)?;
        Self::parse(&data)
    }

    /// Parses raw `.git/index` bytes (supports v2, v3, and v4 prefix-compressed paths).
    pub fn parse(data: &[u8]) -> Result<Self> {
        if data.len() < 12 + 20 {
            return Err(GitError::InvalidIndex("index file too short".into()));
        }
        if &data[0..4] != b"DIRC" {
            return Err(GitError::InvalidIndex("missing DIRC magic".into()));
        }
        let version = u32::from_be_bytes([data[4], data[5], data[6], data[7]]);
        if !(2..=4).contains(&version) {
            return Err(GitError::InvalidIndex(format!(
                "unsupported index version {version}"
            )));
        }
        let count = u32::from_be_bytes([data[8], data[9], data[10], data[11]]) as usize;

        let mut entries = BTreeMap::new();
        let mut pos = 12usize;
        let mut prev_path_bytes: Vec<u8> = Vec::new();
        let body_end = data.len() - 20;

        for _ in 0..count {
            let entry_start = pos;
            if pos + 62 > body_end {
                return Err(GitError::InvalidIndex("truncated index entry header".into()));
            }
            let ctime_sec = read_u32(data, pos);
            let ctime_nsec = read_u32(data, pos + 4);
            let mtime_sec = read_u32(data, pos + 8);
            let mtime_nsec = read_u32(data, pos + 12);
            let dev = read_u32(data, pos + 16);
            let ino = read_u32(data, pos + 20);
            let mode = read_u32(data, pos + 24);
            let uid = read_u32(data, pos + 28);
            let gid = read_u32(data, pos + 32);
            let file_size = read_u32(data, pos + 36);
            let oid = Oid::from_slice(&data[pos + 40..pos + 60])?;
            let flags = u16::from_be_bytes([data[pos + 60], data[pos + 61]]);
            pos += 62;

            // v3+ extended flags (2 extra bytes if bit 14 is set).
            if version >= 3 && (flags & 0x4000) != 0 {
                if pos + 2 > body_end {
                    return Err(GitError::InvalidIndex("truncated extended flags".into()));
                }
                pos += 2;
            }

            let path = if version == 4 {
                // v4 prefix-compressed path: varint strip-len + NUL-terminated suffix.
                // Operate on raw bytes before UTF-8 decoding so `strip` never splits a UTF-8 char.
                let strip = read_v4_varint(data, &mut pos, body_end)?;
                let nul = simd::find_byte(&data[pos..body_end], 0)
                    .ok_or_else(|| GitError::InvalidIndex("unterminated v4 index path".into()))?;
                let suffix_bytes = &data[pos..pos + nul];
                pos += nul + 1;
                let keep = prev_path_bytes.len().saturating_sub(strip);
                let mut full_bytes = Vec::with_capacity(keep.saturating_add(suffix_bytes.len()));
                full_bytes.extend_from_slice(&prev_path_bytes[..keep]);
                full_bytes.extend_from_slice(suffix_bytes);
                let full = String::from_utf8_lossy(&full_bytes).into_owned();
                prev_path_bytes = full_bytes;
                full
            } else {
                let nul = simd::find_byte(&data[pos..body_end], 0)
                    .ok_or_else(|| GitError::InvalidIndex("unterminated index path".into()))?;
                let p = String::from_utf8_lossy(&data[pos..pos + nul]).into_owned();
                pos += nul + 1;
                // v2/v3 entries are padded with 0s to an 8-byte boundary from `entry_start`.
                let consumed = pos - entry_start;
                let pad = (8 - (consumed & 7)) & 7;
                pos += pad;
                p
            };

            let entry = IndexEntry {
                ctime_sec,
                ctime_nsec,
                mtime_sec,
                mtime_nsec,
                dev,
                ino,
                mode,
                uid,
                gid,
                file_size,
                oid,
                flags,
                path: path.clone(),
            };
            // Keep stage-0 (or first seen) entry per path.
            if entry.stage() == 0 || !entries.contains_key(&path) {
                entries.insert(path, entry);
            }
        }

        Ok(Self { version, entries })
    }

    /// Writes this index in canonical Git Index v2 format with trailing SHA-1 checksum.
    pub fn write(&self, git_dir: &Path) -> Result<()> {
        let mut out = Vec::with_capacity(12 + self.entries.len() * 80 + 20);
        out.extend_from_slice(b"DIRC");
        out.extend_from_slice(&2u32.to_be_bytes());
        out.extend_from_slice(&(self.entries.len() as u32).to_be_bytes());

        for entry in self.entries.values() {
            let start = out.len();
            out.extend_from_slice(&entry.ctime_sec.to_be_bytes());
            out.extend_from_slice(&entry.ctime_nsec.to_be_bytes());
            out.extend_from_slice(&entry.mtime_sec.to_be_bytes());
            out.extend_from_slice(&entry.mtime_nsec.to_be_bytes());
            out.extend_from_slice(&entry.dev.to_be_bytes());
            out.extend_from_slice(&entry.ino.to_be_bytes());
            out.extend_from_slice(&entry.mode.to_be_bytes());
            out.extend_from_slice(&entry.uid.to_be_bytes());
            out.extend_from_slice(&entry.gid.to_be_bytes());
            out.extend_from_slice(&entry.file_size.to_be_bytes());
            out.extend_from_slice(entry.oid.as_bytes());
            let name_len = entry.path.len().min(0x0FFF) as u16;
            let flags = (entry.flags & 0xF000) | name_len;
            out.extend_from_slice(&flags.to_be_bytes());
            out.extend_from_slice(entry.path.as_bytes());
            out.push(0);
            let consumed = out.len() - start;
            let pad = (8 - (consumed & 7)) & 7;
            out.resize(out.len() + pad, 0);
        }

        let checksum = simd::sha1_bytes(&out);
        out.extend_from_slice(&checksum);

        let path = git_dir.join("index");
        let tmp = git_dir.join(format!("index.lock.{}", std::process::id()));
        fs::write(&tmp, &out)?;
        fs::rename(&tmp, &path)?;
        Ok(())
    }
}

#[inline]
fn read_u32(data: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
}

fn read_v4_varint(data: &[u8], pos: &mut usize, limit: usize) -> Result<usize> {
    if *pos >= limit {
        return Err(GitError::InvalidIndex("truncated v4 varint".into()));
    }
    let mut b = data[*pos];
    *pos += 1;
    let mut val = (b & 0x7F) as usize;
    while (b & 0x80) != 0 {
        if *pos >= limit {
            return Err(GitError::InvalidIndex("truncated v4 varint".into()));
        }
        b = data[*pos];
        *pos += 1;
        let next = val
            .checked_add(1)
            .and_then(|v| v.checked_mul(128))
            .ok_or_else(|| GitError::InvalidIndex("v4 varint overflow".into()))?;
        val = next | ((b & 0x7F) as usize);
    }
    Ok(val)
}
