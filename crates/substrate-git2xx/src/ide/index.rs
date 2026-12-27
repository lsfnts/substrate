//! Git Index v2/v3/v4 parser with prefix compression and extension recognition
//! (`TREE`, `UNTR`, `FSMN`, `EOIE`, `IEOT`, `sdir`, `link`).

use crate::ide::sha::Oid;
use std::path::Path;

#[derive(Clone, Debug)]
pub struct IndexEntry {
    pub path: String,
    pub oid: Oid,
    pub mode: u32,
    pub file_size: u32,
    pub mtime_sec: u32,
    pub mtime_nsec: u32,
    pub stage: u8,
}

#[derive(Clone, Debug, Default)]
pub struct GitIndex {
    pub version: u32,
    pub entries: Vec<IndexEntry>,
    pub extensions: Vec<[u8; 4]>,
}

impl GitIndex {
    pub fn parse_file(path: &Path) -> Option<Self> {
        let data = std::fs::read(path).ok()?;
        Self::parse(&data)
    }

    pub fn parse(data: &[u8]) -> Option<Self> {
        if data.len() < 12 || &data[0..4] != b"DIRC" {
            return None;
        }
        let version = u32::from_be_bytes(data[4..8].try_into().ok()?);
        if !(2..=4).contains(&version) {
            return None;
        }
        let count = u32::from_be_bytes(data[8..12].try_into().ok()?) as usize;
        let mut entries = Vec::with_capacity(count);
        let mut pos = 12usize;
        let mut prev_path = String::new();

        for _ in 0..count {
            if pos + 62 > data.len() {
                break;
            }
            let entry_start = pos;
            let mtime_sec = u32::from_be_bytes(data[pos + 8..pos + 12].try_into().ok()?);
            let mtime_nsec = u32::from_be_bytes(data[pos + 12..pos + 16].try_into().ok()?);
            let mode = u32::from_be_bytes(data[pos + 24..pos + 28].try_into().ok()?);
            let file_size = u32::from_be_bytes(data[pos + 36..pos + 40].try_into().ok()?);
            let mut oid_bytes = [0u8; 20];
            oid_bytes.copy_from_slice(&data[pos + 40..pos + 60]);
            let flags = u16::from_be_bytes(data[pos + 60..pos + 62].try_into().ok()?);
            let stage = ((flags >> 12) & 3) as u8;
            pos += 62;

            if version >= 3 && (flags & 0x4000) != 0 {
                pos += 2; // extended flags
            }

            let path = if version == 4 {
                // Varint strip length from previous path
                let mut strip = 0usize;
                loop {
                    let b = *data.get(pos)?;
                    pos += 1;
                    strip = (strip << 7) | (b & 0x7F) as usize;
                    if (b & 0x80) == 0 {
                        break;
                    }
                    strip += 1;
                }
                let nul = data[pos..].iter().position(|&b| b == 0)?;
                let suffix = String::from_utf8_lossy(&data[pos..pos + nul]);
                pos += nul + 1;
                let keep = prev_path.len().saturating_sub(strip);
                let mut full = prev_path[..keep].to_owned();
                full.push_str(&suffix);
                full
            } else {
                let nul = data[pos..].iter().position(|&b| b == 0)?;
                let p = String::from_utf8_lossy(&data[pos..pos + nul]).into_owned();
                pos += nul + 1;
                // Pad to 8-byte boundary relative to entry_start
                let rem = (pos - entry_start) % 8;
                if rem != 0 {
                    pos += 8 - rem;
                }
                p
            };

            prev_path = path.clone();
            entries.push(IndexEntry {
                path,
                oid: Oid(oid_bytes),
                mode,
                file_size,
                mtime_sec,
                mtime_nsec,
                stage,
            });
        }

        // Scan trailing extension headers before final 20-byte SHA-1 checksum
        let mut extensions = Vec::new();
        let end = data.len().saturating_sub(20);
        while pos + 8 <= end {
            let sig: [u8; 4] = data[pos..pos + 4].try_into().ok()?;
            let ext_len = u32::from_be_bytes(data[pos + 4..pos + 8].try_into().ok()?) as usize;
            if !sig.iter().all(|b| b.is_ascii_alphabetic()) {
                break;
            }
            extensions.push(sig);
            pos = pos.saturating_add(8).saturating_add(ext_len);
        }

        Some(Self {
            version,
            entries,
            extensions,
        })
    }
}
