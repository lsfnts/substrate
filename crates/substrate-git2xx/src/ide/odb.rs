//! Git Object Database: Loose objects + Packfile v2 (`.idx` v2 + `.pack` with `OFS_DELTA` & `REF_DELTA`).

use crate::ide::sha::Oid;
use crate::ide::zlib::decompress_zlib;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObjectKind {
    Commit,
    Tree,
    Blob,
    Tag,
}

impl ObjectKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Commit => "commit",
            Self::Tree => "tree",
            Self::Blob => "blob",
            Self::Tag => "tag",
        }
    }
}

#[derive(Clone, Debug)]
pub struct GitObject {
    pub oid: Oid,
    pub kind: ObjectKind,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct CommitInfo {
    pub oid: Oid,
    pub tree: Oid,
    pub parents: Vec<Oid>,
    pub author: String,
    pub committer: String,
    pub summary: String,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct TreeEntry {
    pub mode: u32,
    pub name: String,
    pub oid: Oid,
}

pub struct PackIndex {
    idx_bytes: Vec<u8>,
    pack_path: PathBuf,
    n_objects: usize,
}

impl PackIndex {
    pub fn open(idx_path: &Path) -> Option<Self> {
        let idx_bytes = std::fs::read(idx_path).ok()?;
        // Pack index v2 magic: \xff t O c, version 2
        if idx_bytes.len() < 8 + 256 * 4 || &idx_bytes[0..8] != b"\xfftOc\x00\x00\x00\x02" {
            return None;
        }
        let n_objects = u32::from_be_bytes([
            idx_bytes[8 + 255 * 4],
            idx_bytes[8 + 255 * 4 + 1],
            idx_bytes[8 + 255 * 4 + 2],
            idx_bytes[8 + 255 * 4 + 3],
        ]) as usize;
        let pack_path = idx_path.with_extension("pack");
        if !pack_path.is_file() {
            return None;
        }
        Some(Self {
            idx_bytes,
            pack_path,
            n_objects,
        })
    }

    pub fn find_offset(&self, oid: &Oid) -> Option<u64> {
        let first = oid.0[0] as usize;
        let lo = if first == 0 {
            0
        } else {
            let p = 8 + (first - 1) * 4;
            u32::from_be_bytes([
                self.idx_bytes[p],
                self.idx_bytes[p + 1],
                self.idx_bytes[p + 2],
                self.idx_bytes[p + 3],
            ]) as usize
        };
        let p_hi = 8 + first * 4;
        let hi = u32::from_be_bytes([
            self.idx_bytes[p_hi],
            self.idx_bytes[p_hi + 1],
            self.idx_bytes[p_hi + 2],
            self.idx_bytes[p_hi + 3],
        ]) as usize;

        let names_off = 8 + 256 * 4;
        let mut l = lo;
        let mut r = hi;
        while l < r {
            let mid = l + ((r - l) >> 1);
            let o = names_off + mid * 20;
            let entry = &self.idx_bytes[o..o + 20];
            match entry.cmp(&oid.0) {
                core::cmp::Ordering::Less => l = mid + 1,
                core::cmp::Ordering::Greater => r = mid,
                core::cmp::Ordering::Equal => {
                    let crc_off = names_off + self.n_objects * 20;
                    let off32_base = crc_off + self.n_objects * 4;
                    let po = off32_base + mid * 4;
                    let raw = u32::from_be_bytes([
                        self.idx_bytes[po],
                        self.idx_bytes[po + 1],
                        self.idx_bytes[po + 2],
                        self.idx_bytes[po + 3],
                    ]);
                    if (raw & 0x8000_0000) == 0 {
                        return Some(raw as u64);
                    }
                    let idx64 = (raw & 0x7FFF_FFFF) as usize;
                    let off64_base = off32_base + self.n_objects * 4;
                    let p64 = off64_base + idx64 * 8;
                    let v = u64::from_be_bytes(self.idx_bytes[p64..p64 + 8].try_into().ok()?);
                    return Some(v);
                }
            }
        }
        None
    }
}

pub struct ObjectDb {
    objects_dir: PathBuf,
    packs: Vec<PackIndex>,
}

impl ObjectDb {
    pub fn open(git_dir: &Path) -> Self {
        let objects_dir = git_dir.join("objects");
        let mut packs = Vec::new();
        let pack_dir = objects_dir.join("pack");
        if let Ok(rd) = std::fs::read_dir(&pack_dir) {
            for ent in rd.flatten() {
                let p = ent.path();
                if p.extension().and_then(|e| e.to_str()) == Some("idx") {
                    if let Some(pi) = PackIndex::open(&p) {
                        packs.push(pi);
                    }
                }
            }
        }
        Self { objects_dir, packs }
    }

    pub fn pack_count(&self) -> usize {
        self.packs.len()
    }

    pub fn read_object(&self, oid: Oid) -> Option<GitObject> {
        if let Some(obj) = self.read_loose(oid) {
            return Some(obj);
        }
        for pack in &self.packs {
            if let Some(offset) = pack.find_offset(&oid) {
                let pack_bytes = std::fs::read(&pack.pack_path).ok()?;
                let (kind, data) = self.read_pack_at(&pack_bytes, offset as usize, 0)?;
                return Some(GitObject { oid, kind, data });
            }
        }
        None
    }

    fn read_loose(&self, oid: Oid) -> Option<GitObject> {
        let hex = oid.to_hex();
        let path = self.objects_dir.join(&hex[..2]).join(&hex[2..]);
        let compressed = std::fs::read(path).ok()?;
        let (raw, _) = decompress_zlib(&compressed)?;
        let nul = raw.iter().position(|&b| b == 0)?;
        let hdr = core::str::from_utf8(&raw[..nul]).ok()?;
        let kind_str = hdr.split_whitespace().next()?;
        let kind = match kind_str {
            "commit" => ObjectKind::Commit,
            "tree" => ObjectKind::Tree,
            "blob" => ObjectKind::Blob,
            "tag" => ObjectKind::Tag,
            _ => return None,
        };
        Some(GitObject {
            oid,
            kind,
            data: raw[nul + 1..].to_vec(),
        })
    }

    fn read_pack_at(&self, pack: &[u8], offset: usize, depth: u8) -> Option<(ObjectKind, Vec<u8>)> {
        if depth > 32 || offset >= pack.len() {
            return None;
        }
        let mut pos = offset;
        let mut c = pack[pos];
        pos += 1;
        let obj_type = (c >> 4) & 7;
        let mut _size = (c & 0x0F) as usize;
        let mut shift = 4usize;
        while (c & 0x80) != 0 {
            c = *pack.get(pos)?;
            pos += 1;
            _size |= ((c & 0x7F) as usize) << shift;
            shift += 7;
        }

        match obj_type {
            1 => Some((ObjectKind::Commit, decompress_zlib(&pack[pos..])?.0)),
            2 => Some((ObjectKind::Tree, decompress_zlib(&pack[pos..])?.0)),
            3 => Some((ObjectKind::Blob, decompress_zlib(&pack[pos..])?.0)),
            4 => Some((ObjectKind::Tag, decompress_zlib(&pack[pos..])?.0)),
            6 => {
                // OFS_DELTA
                let mut b = *pack.get(pos)?;
                pos += 1;
                let mut rel = (b & 0x7F) as usize;
                while (b & 0x80) != 0 {
                    b = *pack.get(pos)?;
                    pos += 1;
                    rel = ((rel + 1) << 7) | ((b & 0x7F) as usize);
                }
                let base_off = offset.checked_sub(rel)?;
                let (delta, _) = decompress_zlib(&pack[pos..])?;
                let (kind, base) = self.read_pack_at(pack, base_off, depth + 1)?;
                let patched = apply_git_delta(&base, &delta)?;
                Some((kind, patched))
            }
            7 => {
                // REF_DELTA
                let base_oid = Oid(pack.get(pos..pos + 20)?.try_into().ok()?);
                pos += 20;
                let (delta, _) = decompress_zlib(&pack[pos..])?;
                let base_obj = self.read_object(base_oid)?;
                let patched = apply_git_delta(&base_obj.data, &delta)?;
                Some((base_obj.kind, patched))
            }
            _ => None,
        }
    }
}

fn read_varint(data: &[u8], pos: &mut usize) -> Option<usize> {
    let mut val = 0usize;
    let mut shift = 0usize;
    loop {
        let b = *data.get(*pos)?;
        *pos += 1;
        val |= ((b & 0x7F) as usize) << shift;
        if (b & 0x80) == 0 {
            return Some(val);
        }
        shift += 7;
    }
}

fn apply_git_delta(base: &[u8], delta: &[u8]) -> Option<Vec<u8>> {
    let mut pos = 0usize;
    let src_len = read_varint(delta, &mut pos)?;
    let dst_len = read_varint(delta, &mut pos)?;
    if src_len != base.len() {
        return None;
    }
    let mut out = Vec::with_capacity(dst_len);
    while pos < delta.len() {
        let cmd = delta[pos];
        pos += 1;
        if (cmd & 0x80) != 0 {
            let mut cp_off = 0usize;
            let mut cp_size = 0usize;
            if (cmd & 0x01) != 0 { cp_off |= *delta.get(pos)? as usize; pos += 1; }
            if (cmd & 0x02) != 0 { cp_off |= (*delta.get(pos)? as usize) << 8; pos += 1; }
            if (cmd & 0x04) != 0 { cp_off |= (*delta.get(pos)? as usize) << 16; pos += 1; }
            if (cmd & 0x08) != 0 { cp_off |= (*delta.get(pos)? as usize) << 24; pos += 1; }
            if (cmd & 0x10) != 0 { cp_size |= *delta.get(pos)? as usize; pos += 1; }
            if (cmd & 0x20) != 0 { cp_size |= (*delta.get(pos)? as usize) << 8; pos += 1; }
            if (cmd & 0x40) != 0 { cp_size |= (*delta.get(pos)? as usize) << 16; pos += 1; }
            if cp_size == 0 {
                cp_size = 0x10000;
            }
            out.extend_from_slice(base.get(cp_off..cp_off + cp_size)?);
        } else if cmd > 0 {
            let n = cmd as usize;
            out.extend_from_slice(delta.get(pos..pos + n)?);
            pos += n;
        } else {
            return None;
        }
    }
    Some(out)
}

pub fn parse_commit(oid: Oid, data: &[u8]) -> Option<CommitInfo> {
    let text = String::from_utf8_lossy(data);
    let (header, msg) = text.split_once("\n\n").unwrap_or((&text, ""));
    let mut tree = Oid::ZERO;
    let mut parents = Vec::new();
    let mut author = String::new();
    let mut committer = String::new();
    for line in header.lines() {
        if let Some(rest) = line.strip_prefix("tree ") {
            tree = Oid::from_hex(rest).unwrap_or(Oid::ZERO);
        } else if let Some(rest) = line.strip_prefix("parent ") {
            if let Some(p) = Oid::from_hex(rest) {
                parents.push(p);
            }
        } else if let Some(rest) = line.strip_prefix("author ") {
            author = rest.to_owned();
        } else if let Some(rest) = line.strip_prefix("committer ") {
            committer = rest.to_owned();
        }
    }
    let summary = msg.lines().next().unwrap_or("").to_owned();
    Some(CommitInfo {
        oid,
        tree,
        parents,
        author,
        committer,
        summary,
        message: msg.to_owned(),
    })
}

pub fn parse_tree(data: &[u8]) -> Vec<TreeEntry> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < data.len() {
        let Some(sp) = data[i..].iter().position(|&b| b == b' ') else { break };
        let mode_str = core::str::from_utf8(&data[i..i + sp]).unwrap_or("0");
        let mode = u32::from_str_radix(mode_str, 8).unwrap_or(0);
        i += sp + 1;
        let Some(nul) = data[i..].iter().position(|&b| b == 0) else { break };
        let name = String::from_utf8_lossy(&data[i..i + nul]).into_owned();
        i += nul + 1;
        if i + 20 > data.len() {
            break;
        }
        let mut raw = [0u8; 20];
        raw.copy_from_slice(&data[i..i + 20]);
        i += 20;
        out.push(TreeEntry {
            mode,
            name,
            oid: Oid(raw),
        });
    }
    out
}
