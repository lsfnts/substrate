//! Git Object Database (ODB): loose objects + Packfile v2 (`.idx` v2 + `OFS_DELTA` + `REF_DELTA`).

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use crate::error::{GitError, Result};
use crate::object::{GitObject, ObjectKind};
use crate::oid::Oid;
use crate::simd;
use crate::zlib;

/// Pack entries a handle reads one by one before it loads packs whole: a lookup or two never pays
/// for a large pack, while history walks still read from memory.
const RANGED_READS: usize = 256;

/// Git Object Database rooted at `<git_dir>/objects`.
#[derive(Debug, Clone)]
pub struct Odb {
    objects_dir: PathBuf,
    /// Contents of the `.idx` and `.pack` files read so far. Git names packs by their content and
    /// never rewrites one, so an entry cannot go stale.
    pack_files: Arc<Mutex<HashMap<PathBuf, Arc<Vec<u8>>>>>,
    ranged_reads: Arc<AtomicUsize>,
}

impl Odb {
    pub fn new(git_dir: &Path) -> Self {
        Self {
            objects_dir: git_dir.join("objects"),
            pack_files: Arc::default(),
            ranged_reads: Arc::default(),
        }
    }

    fn cached(&self, path: &Path) -> Option<Arc<Vec<u8>>> {
        self.pack_files.lock().ok()?.get(path).map(Arc::clone)
    }

    fn pack_file(&self, path: &Path) -> std::io::Result<Arc<Vec<u8>>> {
        if let Some(bytes) = self.cached(path) {
            return Ok(bytes);
        }
        let bytes = Arc::new(fs::read(path)?);
        if let Ok(mut files) = self.pack_files.lock() {
            files.insert(path.to_path_buf(), Arc::clone(&bytes));
        }
        Ok(bytes)
    }

    /// Reads an object by exact [`Oid`] from loose storage or any packfile v2.
    pub fn read(&self, oid: Oid) -> Result<GitObject> {
        if let Some(obj) = self.read_loose(oid)? {
            return Ok(obj);
        }
        if let Some(obj) = self.read_from_packs(oid)? {
            return Ok(obj);
        }
        Err(GitError::NotFound(format!("object {oid}")))
    }

    /// Writes a Git object into loose storage (`.git/objects/xx/yyyy...`) and returns its [`Oid`].
    pub fn write(&self, kind: ObjectKind, payload: &[u8]) -> Result<Oid> {
        let oid = simd::sha1_git_object(kind.as_str(), payload);
        let hex = oid.to_hex();
        let dir = self.objects_dir.join(&hex[..2]);
        let path = dir.join(&hex[2..]);
        if path.exists() {
            return Ok(oid);
        }
        fs::create_dir_all(&dir)?;

        let mut raw = Vec::with_capacity(32 + payload.len());
        raw.extend_from_slice(format!("{} {}\0", kind.as_str(), payload.len()).as_bytes());
        raw.extend_from_slice(payload);
        let compressed = zlib::deflate_zlib(&raw);

        // Atomic write via temp file in same directory.
        let tmp = dir.join(format!(".tmp-{}-{}", &hex[2..10], std::process::id()));
        fs::write(&tmp, &compressed)?;
        let _ = fs::rename(&tmp, &path).or_else(|_| {
            // If another writer raced us, remove temp and succeed if target exists.
            let _ = fs::remove_file(&tmp);
            if path.exists() {
                Ok(())
            } else {
                fs::write(&path, &compressed)
            }
        })?;
        Ok(oid)
    }

    /// Resolves a hex OID prefix (4..=40 hex chars) across loose objects and packfiles.
    pub fn resolve_prefix(&self, prefix: &str) -> Result<Oid> {
        let p = prefix.to_ascii_lowercase();
        if p.len() == 40 {
            let oid = Oid::from_hex(&p)?;
            self.read(oid)?;
            return Ok(oid);
        }
        if p.len() < 4 || p.len() > 40 || !p.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(GitError::InvalidOid(format!("invalid OID prefix '{prefix}'")));
        }

        let mut matches = Vec::new();

        // 1. Check loose directory `<objects>/<first2>/`.
        let loose_dir = self.objects_dir.join(&p[..2]);
        if let Ok(rd) = fs::read_dir(&loose_dir) {
            for entry in rd.flatten() {
                let fname = entry.file_name();
                if let Some(s) = fname.to_str() {
                    if s.len() == 38 && s.starts_with(&p[2..]) {
                        let full = format!("{}{}", &p[..2], s);
                        if let Ok(oid) = Oid::from_hex(&full) {
                            if !matches.contains(&oid) {
                                matches.push(oid);
                            }
                        }
                    }
                }
            }
        }

        // 2. Check packfile `.idx` v2 files.
        let pack_dir = self.objects_dir.join("pack");
        if let Ok(rd) = fs::read_dir(&pack_dir) {
            for entry in rd.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) == Some("idx") {
                    if let Ok(idx_bytes) = fs::read(&path) {
                        if let Ok(found) = pack_idx_find_prefix(&idx_bytes, &p) {
                            for oid in found {
                                if !matches.contains(&oid) {
                                    matches.push(oid);
                                }
                            }
                        }
                    }
                }
            }
        }

        match matches.len() {
            0 => Err(GitError::NotFound(format!("object prefix '{prefix}'"))),
            1 => Ok(matches[0]),
            _ => Err(GitError::Ambiguous(format!("ambiguous OID prefix '{prefix}'"))),
        }
    }

    fn read_loose(&self, oid: Oid) -> Result<Option<GitObject>> {
        let hex = oid.to_hex();
        let path = self.objects_dir.join(&hex[..2]).join(&hex[2..]);
        if !path.is_file() {
            return Ok(None);
        }
        let compressed = fs::read(&path)?;
        let raw = zlib::inflate_zlib(&compressed)?;
        let nul = simd::find_byte(&raw, 0)
            .ok_or_else(|| GitError::InvalidObject("loose object missing NUL header".into()))?;
        let header = std::str::from_utf8(&raw[..nul])
            .map_err(|_| GitError::InvalidObject("non-UTF-8 loose object header".into()))?;
        let (kind_str, size_str) = header
            .split_once(' ')
            .ok_or_else(|| GitError::InvalidObject("malformed loose object header".into()))?;
        let kind = ObjectKind::from_str(kind_str)?;
        let declared_size: usize = size_str
            .parse()
            .map_err(|_| GitError::InvalidObject("invalid loose object size".into()))?;
        let data = raw[nul + 1..].to_vec();
        if data.len() != declared_size {
            return Err(GitError::InvalidObject(format!(
                "loose object size mismatch: header {declared_size}, actual {}",
                data.len()
            )));
        }
        Ok(Some(GitObject { kind, oid, data }))
    }

    fn read_from_packs(&self, oid: Oid) -> Result<Option<GitObject>> {
        let pack_dir = self.objects_dir.join("pack");
        let Ok(rd) = fs::read_dir(&pack_dir) else {
            return Ok(None);
        };
        for entry in rd.flatten() {
            let idx_path = entry.path();
            if idx_path.extension().and_then(|e| e.to_str()) != Some("idx") {
                continue;
            }
            let idx_bytes = match self.pack_file(&idx_path) {
                Ok(b) => b,
                Err(_) => continue,
            };
            if let Some(offset) = pack_idx_lookup(&idx_bytes, oid)? {
                let pack_path = idx_path.with_extension("pack");
                let (kind, data) = self.read_pack_entry_at(&pack_path, &idx_bytes, offset, 0)?;
                return Ok(Some(GitObject { kind, oid, data }));
            }
        }
        Ok(None)
    }

    fn read_pack_entry_at(
        &self,
        pack_path: &Path,
        idx: &[u8],
        offset: u64,
        depth: usize,
    ) -> Result<(ObjectKind, Vec<u8>)> {
        if depth > 64 {
            return Err(GitError::InvalidPack("delta chain depth exceeded 64".into()));
        }
        let out_of_bounds = || GitError::InvalidPack("pack entry offset out of bounds".into());
        // `pack` starts at this entry: a slice of the loaded file, or just the entry read from disk.
        let whole;
        let ranged;
        let pack: &[u8] = if self.cached(pack_path).is_some()
            || self.ranged_reads.fetch_add(1, Ordering::Relaxed) >= RANGED_READS
        {
            whole = self.pack_file(pack_path)?;
            whole.get(offset as usize..).ok_or_else(out_of_bounds)?
        } else {
            ranged = read_entry(pack_path, offset, next_entry_offset(idx, offset))?;
            &ranged
        };
        if pack.is_empty() {
            return Err(out_of_bounds());
        }
        let mut pos = 0;

        // Variable-length type + size header.
        let mut b = pack[pos];
        pos += 1;
        let obj_type = (b >> 4) & 0x07;
        let mut _size = (b & 0x0F) as u64;
        let mut shift = 4u32;
        while (b & 0x80) != 0 {
            if pos >= pack.len() {
                return Err(GitError::InvalidPack("truncated pack entry header".into()));
            }
            b = pack[pos];
            pos += 1;
            _size |= ((b & 0x7F) as u64) << shift;
            shift += 7;
        }

        match obj_type {
            1..=4 => {
                let kind = ObjectKind::from_pack_type(obj_type)?;
                let (data, _) = zlib::inflate_zlib_with_consumed(&pack[pos..])?;
                Ok((kind, data))
            }
            6 => {
                // OBJ_OFS_DELTA
                let mut c = *pack
                    .get(pos)
                    .ok_or_else(|| GitError::InvalidPack("truncated OFS_DELTA offset".into()))?;
                pos += 1;
                let mut neg_off = (c & 0x7F) as u64;
                while (c & 0x80) != 0 {
                    if pos >= pack.len() {
                        return Err(GitError::InvalidPack("truncated OFS_DELTA offset".into()));
                    }
                    c = pack[pos];
                    pos += 1;
                    neg_off = ((neg_off + 1) << 7) | ((c & 0x7F) as u64);
                }
                let base_offset = offset
                    .checked_sub(neg_off)
                    .ok_or_else(|| GitError::InvalidPack("OFS_DELTA negative offset underflow".into()))?;
                let (delta, _) = zlib::inflate_zlib_with_consumed(&pack[pos..])?;
                let (base_kind, base_data) =
                    self.read_pack_entry_at(pack_path, idx, base_offset, depth + 1)?;
                let reconstructed = apply_git_delta(&base_data, &delta)?;
                Ok((base_kind, reconstructed))
            }
            7 => {
                // OBJ_REF_DELTA
                if pos + 20 > pack.len() {
                    return Err(GitError::InvalidPack("truncated REF_DELTA base OID".into()));
                }
                let base_oid = Oid::from_slice(&pack[pos..pos + 20])?;
                pos += 20;
                let (delta, _) = zlib::inflate_zlib_with_consumed(&pack[pos..])?;
                let base_obj = self.read(base_oid)?;
                let reconstructed = apply_git_delta(&base_obj.data, &delta)?;
                Ok((base_obj.kind, reconstructed))
            }
            other => Err(GitError::InvalidPack(format!("invalid pack object type {other}"))),
        }
    }
}

/// Where the entry after `offset` starts, from a pack index v2 that `pack_idx_lookup` accepted.
/// `None` for the last entry.
fn next_entry_offset(idx: &[u8], offset: u64) -> Option<u64> {
    let total = read_be_u32(idx, 8 + 255 * 4) as usize;
    let offs32_base = 8 + 256 * 4 + total * 24;
    let offs64_base = offs32_base + total * 4;
    (0..total)
        .filter_map(|i| {
            let raw = read_be_u32(idx, offs32_base + i * 4);
            if raw & 0x8000_0000 == 0 {
                return Some(u64::from(raw));
            }
            let p = offs64_base + (raw & 0x7FFF_FFFF) as usize * 8;
            idx.get(p..p + 8).map(|b| u64::from_be_bytes(b.try_into().unwrap()))
        })
        .filter(|&other| other > offset)
        .min()
}

/// Reads one pack entry: from `offset` to `end`, or to the end of the file.
fn read_entry(pack_path: &Path, offset: u64, end: Option<u64>) -> std::io::Result<Vec<u8>> {
    let mut file = fs::File::open(pack_path)?;
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = Vec::new();
    file.take(end.map_or(u64::MAX, |end| end - offset)).read_to_end(&mut bytes)?;
    Ok(bytes)
}

/// Looks up `oid` in a Git pack index v2 (`\xfftOc` + version 2) using fanout + binary search.
fn pack_idx_lookup(idx: &[u8], oid: Oid) -> Result<Option<u64>> {
    if idx.len() < 8 + 256 * 4 || &idx[0..4] != b"\xfftOc" {
        return Ok(None);
    }
    let version = u32::from_be_bytes([idx[4], idx[5], idx[6], idx[7]]);
    if version != 2 {
        return Err(GitError::InvalidPack(format!("unsupported pack idx version {version}")));
    }

    let target = oid.as_bytes();
    let fanout_base = 8;
    let total = read_be_u32(idx, fanout_base + 255 * 4) as usize;
    let first_byte = target[0] as usize;
    let lo = if first_byte == 0 {
        0
    } else {
        read_be_u32(idx, fanout_base + (first_byte - 1) * 4) as usize
    };
    let hi = read_be_u32(idx, fanout_base + first_byte * 4) as usize;

    let names_base = fanout_base + 256 * 4;
    let crcs_base = names_base + total * 20;
    let offs32_base = crcs_base + total * 4;
    let offs64_base = offs32_base + total * 4;
    if offs64_base > idx.len() {
        return Err(GitError::InvalidPack("truncated pack idx v2".into()));
    }

    let mut left = lo;
    let mut right = hi;
    while left < right {
        let mid = left + (right - left) / 2;
        let entry = &idx[names_base + mid * 20..names_base + (mid + 1) * 20];
        match entry.cmp(target) {
            std::cmp::Ordering::Equal => {
                let raw_off = read_be_u32(idx, offs32_base + mid * 4);
                let offset = if (raw_off & 0x8000_0000) == 0 {
                    raw_off as u64
                } else {
                    let idx64 = (raw_off & 0x7FFF_FFFF) as usize;
                    let p = offs64_base + idx64 * 8;
                    if p + 8 > idx.len() {
                        return Err(GitError::InvalidPack("truncated 64-bit offset table".into()));
                    }
                    u64::from_be_bytes(idx[p..p + 8].try_into().unwrap())
                };
                return Ok(Some(offset));
            }
            std::cmp::Ordering::Less => left = mid + 1,
            std::cmp::Ordering::Greater => right = mid,
        }
    }
    Ok(None)
}

fn pack_idx_find_prefix(idx: &[u8], prefix_lower: &str) -> Result<Vec<Oid>> {
    if idx.len() < 8 + 256 * 4 || &idx[0..4] != b"\xfftOc" {
        return Ok(Vec::new());
    }
    let first_byte = u8::from_str_radix(&prefix_lower[..2], 16)
        .map_err(|_| GitError::InvalidOid(prefix_lower.into()))? as usize;
    let fanout_base = 8;
    let lo = if first_byte == 0 {
        0
    } else {
        read_be_u32(idx, fanout_base + (first_byte - 1) * 4) as usize
    };
    let hi = read_be_u32(idx, fanout_base + first_byte * 4) as usize;
    let names_base = fanout_base + 256 * 4;

    let mut out = Vec::new();
    for i in lo..hi {
        let p = names_base + i * 20;
        if p + 20 > idx.len() {
            break;
        }
        let oid = Oid::from_slice(&idx[p..p + 20])?;
        if oid.starts_with_hex(prefix_lower) {
            out.push(oid);
        }
    }
    Ok(out)
}

#[inline]
fn read_be_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

/// Applies a Git packfile binary delta (`OFS_DELTA` / `REF_DELTA`) to `base`.
pub fn apply_git_delta(base: &[u8], delta: &[u8]) -> Result<Vec<u8>> {
    let mut pos = 0;
    let src_size = read_delta_varint(delta, &mut pos)?;
    let dst_size = read_delta_varint(delta, &mut pos)?;
    if src_size != base.len() {
        return Err(GitError::InvalidPack(format!(
            "delta base size mismatch: expected {src_size}, got {}",
            base.len()
        )));
    }
    let read_u8 = |p: &mut usize| -> Result<usize> {
        if *p >= delta.len() {
            return Err(GitError::InvalidPack("truncated delta copy opcode".into()));
        }
        let v = delta[*p] as usize;
        *p += 1;
        Ok(v)
    };
    let mut out = Vec::with_capacity(dst_size.min(16 * 1024 * 1024));
    while pos < delta.len() {
        let cmd = delta[pos];
        pos += 1;
        if (cmd & 0x80) != 0 {
            // Copy from base.
            let mut cp_off = 0usize;
            let mut cp_size = 0usize;
            if (cmd & 0x01) != 0 {
                cp_off |= read_u8(&mut pos)?;
            }
            if (cmd & 0x02) != 0 {
                cp_off |= read_u8(&mut pos)? << 8;
            }
            if (cmd & 0x04) != 0 {
                cp_off |= read_u8(&mut pos)? << 16;
            }
            if (cmd & 0x08) != 0 {
                cp_off |= read_u8(&mut pos)? << 24;
            }
            if (cmd & 0x10) != 0 {
                cp_size |= read_u8(&mut pos)?;
            }
            if (cmd & 0x20) != 0 {
                cp_size |= read_u8(&mut pos)? << 8;
            }
            if (cmd & 0x40) != 0 {
                cp_size |= read_u8(&mut pos)? << 16;
            }
            if cp_size == 0 {
                cp_size = 0x10000;
            }
            let cp_end = cp_off
                .checked_add(cp_size)
                .ok_or_else(|| GitError::InvalidPack("delta copy range overflow".into()))?;
            if cp_end > base.len() {
                return Err(GitError::InvalidPack("delta copy out of base bounds".into()));
            }
            if out.len().saturating_add(cp_size) > dst_size {
                return Err(GitError::InvalidPack("delta output exceeds header size".into()));
            }
            out.extend_from_slice(&base[cp_off..cp_end]);
        } else if cmd != 0 {
            // Literal insert.
            let len = cmd as usize;
            if pos.saturating_add(len) > delta.len() {
                return Err(GitError::InvalidPack("delta insert out of bounds".into()));
            }
            if out.len().saturating_add(len) > dst_size {
                return Err(GitError::InvalidPack("delta output exceeds header size".into()));
            }
            out.extend_from_slice(&delta[pos..pos + len]);
            pos += len;
        } else {
            return Err(GitError::InvalidPack("reserved delta opcode 0x00".into()));
        }
    }
    if out.len() != dst_size {
        return Err(GitError::InvalidPack(format!(
            "delta output size mismatch: expected {dst_size}, got {}",
            out.len()
        )));
    }
    Ok(out)
}

fn read_delta_varint(buf: &[u8], pos: &mut usize) -> Result<usize> {
    let mut val = 0usize;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() {
            return Err(GitError::InvalidPack("truncated delta varint".into()));
        }
        if shift >= usize::BITS {
            return Err(GitError::InvalidPack("delta varint overflow".into()));
        }
        let b = buf[*pos];
        *pos += 1;
        let part = ((b & 0x7F) as usize)
            .checked_shl(shift)
            .ok_or_else(|| GitError::InvalidPack("delta varint shift overflow".into()))?;
        val |= part;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}
