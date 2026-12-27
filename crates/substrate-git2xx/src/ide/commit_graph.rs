//! Git Commit-Graph (`CGPH` v1) parser with `GDA2`/`GDO2` corrected commit-date generation numbers
//! and `BIDX`/`BDAT` Changed-Path Bloom Filter (Murmur3_32) matching `libgit2xx`.

use crate::ide::sha::Oid;
use std::path::Path;

pub struct CommitGraph {
    data: Vec<u8>,
    num_commits: usize,
    oidf_off: usize,
    oidl_off: usize,
    cdat_off: usize,
    gda2_off: Option<usize>,
    bidx_off: Option<usize>,
    bdat_off: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
pub struct CommitGraphEntry {
    pub pos: usize,
    pub tree_oid: Oid,
    pub commit_time: u64,
    pub generation: u64,
}

impl CommitGraph {
    pub fn open(git_dir: &Path) -> Option<Self> {
        let path = git_dir.join("objects").join("info").join("commit-graph");
        let data = std::fs::read(path).ok()?;
        Self::parse(data)
    }

    pub fn parse(data: Vec<u8>) -> Option<Self> {
        if data.len() < 8 || &data[0..4] != b"CGPH" || data[4] != 1 {
            return None;
        }
        let num_chunks = data[6] as usize;
        let mut oidf_off = None;
        let mut oidl_off = None;
        let mut cdat_off = None;
        let mut gda2_off = None;
        let mut bidx_off = None;
        let mut bdat_off = None;

        for i in 0..num_chunks {
            let rec = 8 + i * 12;
            if rec + 12 > data.len() {
                break;
            }
            let id = &data[rec..rec + 4];
            let off = u64::from_be_bytes(data[rec + 4..rec + 12].try_into().ok()?) as usize;
            match id {
                b"OIDF" => oidf_off = Some(off),
                b"OIDL" => oidl_off = Some(off),
                b"CDAT" => cdat_off = Some(off),
                b"GDA2" => gda2_off = Some(off),
                b"BIDX" => bidx_off = Some(off),
                b"BDAT" => bdat_off = Some(off),
                _ => {}
            }
        }

        let oidf_off = oidf_off?;
        let oidl_off = oidl_off?;
        let cdat_off = cdat_off?;
        let n_off = oidf_off + 255 * 4;
        let num_commits = u32::from_be_bytes(data.get(n_off..n_off + 4)?.try_into().ok()?) as usize;

        Some(Self {
            data,
            num_commits,
            oidf_off,
            oidl_off,
            cdat_off,
            gda2_off,
            bidx_off,
            bdat_off,
        })
    }

    pub fn num_commits(&self) -> usize {
        self.num_commits
    }

    pub fn find_commit(&self, oid: &Oid) -> Option<CommitGraphEntry> {
        let first = oid.0[0] as usize;
        let lo = if first == 0 {
            0
        } else {
            let p = self.oidf_off + (first - 1) * 4;
            u32::from_be_bytes(self.data[p..p + 4].try_into().ok()?) as usize
        };
        let p_hi = self.oidf_off + first * 4;
        let hi = u32::from_be_bytes(self.data[p_hi..p_hi + 4].try_into().ok()?) as usize;

        let mut l = lo;
        let mut r = hi;
        while l < r {
            let mid = l + ((r - l) >> 1);
            let o = self.oidl_off + mid * 20;
            match self.data[o..o + 20].cmp(&oid.0) {
                core::cmp::Ordering::Less => l = mid + 1,
                core::cmp::Ordering::Greater => r = mid,
                core::cmp::Ordering::Equal => return self.entry_at(mid),
            }
        }
        None
    }

    fn entry_at(&self, pos: usize) -> Option<CommitGraphEntry> {
        let base = self.cdat_off + pos * 36;
        let tree_oid = Oid(self.data.get(base..base + 20)?.try_into().ok()?);
        let gen_and_time = u64::from_be_bytes(self.data.get(base + 28..base + 36)?.try_into().ok()?);
        let commit_time = gen_and_time & ((1u64 << 34) - 1);
        let topo_gen = gen_and_time >> 34;
        let generation = if let Some(gda2) = self.gda2_off {
            let p = gda2 + pos * 4;
            let raw = u32::from_be_bytes(self.data.get(p..p + 4)?.try_into().ok()?);
            if (raw & 0x8000_0000) == 0 {
                commit_time.saturating_add(raw as u64)
            } else {
                topo_gen
            }
        } else {
            topo_gen
        };
        Some(CommitGraphEntry {
            pos,
            tree_oid,
            commit_time,
            generation,
        })
    }

    /// O(1) Changed-Path Bloom filter query (`Murmur3_32` matching Git & `libgit2xx`).
    pub fn may_change_path(&self, commit_pos: usize, path: &str) -> bool {
        let (Some(bidx), Some(bdat)) = (self.bidx_off, self.bdat_off) else {
            return true;
        };
        let end_p = bidx + commit_pos * 4;
        let Some(end_bytes) = self.data.get(end_p..end_p + 4) else {
            return true;
        };
        let end = u32::from_be_bytes(end_bytes.try_into().unwrap()) as usize;
        let start = if commit_pos == 0 {
            0
        } else {
            let sp = bidx + (commit_pos - 1) * 4;
            u32::from_be_bytes(self.data[sp..sp + 4].try_into().unwrap()) as usize
        };
        if end <= start {
            return false;
        }
        let filter_start = bdat + 12 + start;
        let filter_end = bdat + 12 + end;
        let Some(bits) = self.data.get(filter_start..filter_end) else {
            return true;
        };
        if bits.len() == 1 && bits[0] == 0xFF {
            return true; // truncated filter
        }
        let m = (bits.len() * 8) as u32;
        if m == 0 {
            return false;
        }
        let h0 = murmur3_32(0x293AE76F, path.as_bytes());
        let h1 = murmur3_32(0x7E646E2C, path.as_bytes());
        for i in 0..5u32 {
            let bit = h0.wrapping_add(i.wrapping_mul(h1)) % m;
            if (bits[(bit / 8) as usize] & (1u8 << (bit & 7))) == 0 {
                return false;
            }
        }
        true
    }
}

pub fn murmur3_32(seed: u32, data: &[u8]) -> u32 {
    const C1: u32 = 0xCC9E_2D51;
    const C2: u32 = 0x1B87_3593;
    let mut h = seed;
    let mut i = 0usize;
    while i + 4 <= data.len() {
        let mut k = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        k = k.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h ^= k;
        h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xE654_6B64);
        i += 4;
    }
    let mut k1 = 0u32;
    let rem = &data[i..];
    if rem.len() >= 3 { k1 ^= (rem[2] as u32) << 16; }
    if rem.len() >= 2 { k1 ^= (rem[1] as u32) << 8; }
    if !rem.is_empty() {
        k1 ^= rem[0] as u32;
        k1 = k1.wrapping_mul(C1).rotate_left(15).wrapping_mul(C2);
        h ^= k1;
    }
    h ^= data.len() as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85EB_CA6B);
    h ^= h >> 13;
    h = h.wrapping_mul(0xC2B2_AE35);
    h ^= h >> 16;
    h
}
