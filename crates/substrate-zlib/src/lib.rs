//! 100% pure-Rust RFC 1950 (zlib) + RFC 1951 (DEFLATE) inflater and deflater,
//! IEEE 802.3 CRC-32, Adler-32, and pure-Rust ZIP archive reader/writer.
//!
//! Zero external crate dependencies (`flate2`, `zlib-rs`, `crc32fast`, `zip` eliminated).

pub mod zip;

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZlibError(pub String);

impl fmt::Display for ZlibError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for ZlibError {}

pub type Result<T> = std::result::Result<T, ZlibError>;

/// Computes RFC 1950 Adler-32 checksum.
pub fn adler32(data: &[u8]) -> u32 {
    const MOD: u32 = 65521;
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= MOD;
        s2 %= MOD;
    }
    (s2 << 16) | s1
}

/// Computes IEEE 802.3 CRC-32 (used by ZIP and gzip).
pub fn crc32(data: &[u8]) -> u32 {
    crc32_update(0, data)
}

/// Incremental IEEE 802.3 CRC-32 update.
pub fn crc32_update(prev: u32, data: &[u8]) -> u32 {
    const TABLE: [u32; 256] = {
        let mut t = [0u32; 256];
        let mut i = 0usize;
        while i < 256 {
            let mut c = i as u32;
            let mut k = 0;
            while k < 8 {
                if (c & 1) != 0 {
                    c = 0xEDB8_8320 ^ (c >> 1);
                } else {
                    c >>= 1;
                }
                k += 1;
            }
            t[i] = c;
            i += 1;
        }
        t
    };
    let mut c = !prev;
    for &b in data {
        c = TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    !c
}

/// Compresses `data` into a raw RFC 1951 DEFLATE stream using fixed-Huffman LZ77.
pub fn deflate_raw(data: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::new();
    // Single final fixed-Huffman block: BFINAL=1, BTYPE=01.
    bw.write_bits(1, 1);
    bw.write_bits(1, 2);

    const HASH_BITS: usize = 14;
    const HASH_SIZE: usize = 1 << HASH_BITS;
    let mut head = vec![u32::MAX; HASH_SIZE];

    let len = data.len();
    let mut i = 0usize;
    while i < len {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        if i + 3 <= len {
            let h = (((data[i] as usize) << 10)
                ^ ((data[i + 1] as usize) << 5)
                ^ (data[i + 2] as usize))
                & (HASH_SIZE - 1);
            let prev = head[h];
            head[h] = i as u32;
            if prev != u32::MAX {
                let p = prev as usize;
                let dist = i - p;
                if dist <= 32768 {
                    let max_l = (len - i).min(258);
                    let mut l = 0;
                    while l < max_l && data[p + l] == data[i + l] {
                        l += 1;
                    }
                    if l >= 3 {
                        best_len = l;
                        best_dist = dist;
                    }
                }
            }
        }
        if best_len >= 3 {
            // Emit length/distance pair.
            let (lsym, lextra_bits, lextra_val) = encode_length(best_len);
            write_fixed_litlen(&mut bw, lsym);
            if lextra_bits > 0 {
                bw.write_bits(lextra_val, lextra_bits);
            }
            let (dsym, dextra_bits, dextra_val) = encode_distance(best_dist);
            // Fixed Huffman distance codes are 5 bits, reversed (MSB first).
            bw.write_bits(reverse_bits(dsym as u32, 5), 5);
            if dextra_bits > 0 {
                bw.write_bits(dextra_val, dextra_bits);
            }
            // Update hash table for skipped positions (capped for speed on long runs).
            let step = best_len.min(8);
            for k in 1..step {
                if i + k + 3 <= len {
                    let h = (((data[i + k] as usize) << 10)
                        ^ ((data[i + k + 1] as usize) << 5)
                        ^ (data[i + k + 2] as usize))
                        & (HASH_SIZE - 1);
                    head[h] = (i + k) as u32;
                }
            }
            i += best_len;
        } else {
            write_fixed_litlen(&mut bw, data[i] as u16);
            i += 1;
        }
    }
    // End-of-block symbol 256.
    write_fixed_litlen(&mut bw, 256);
    bw.finish()
}

/// Compresses `data` into a standard RFC 1950 zlib stream.
pub fn deflate_zlib(data: &[u8]) -> Vec<u8> {
    let raw = deflate_raw(data);
    let mut out = Vec::with_capacity(raw.len() + 6);
    out.push(0x78);
    out.push(0x01);
    out.extend_from_slice(&raw);
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

/// Decompresses a raw RFC 1951 DEFLATE stream.
pub fn inflate_raw(input: &[u8]) -> Result<Vec<u8>> {
    let mut br = BitReader::new(input);
    let mut out = Vec::new();
    inflate_deflate(&mut br, &mut out, None)?;
    Ok(out)
}

/// Decompresses a raw RFC 1951 DEFLATE stream, failing if output exceeds `max_output` bytes.
pub fn inflate_raw_limited(input: &[u8], max_output: usize) -> Result<Vec<u8>> {
    let mut br = BitReader::new(input);
    let mut out = Vec::new();
    inflate_deflate(&mut br, &mut out, Some(max_output))?;
    Ok(out)
}

/// Decompresses a complete RFC 1950 zlib stream.
pub fn inflate_zlib(input: &[u8]) -> Result<Vec<u8>> {
    let (out, _) = inflate_zlib_with_consumed(input)?;
    Ok(out)
}

/// Decompresses a zlib stream starting at `input[0]` and returns `(decompressed_bytes, bytes_consumed)`.
pub fn inflate_zlib_with_consumed(input: &[u8]) -> Result<(Vec<u8>, usize)> {
    if input.len() < 6 {
        return Err(ZlibError("zlib stream too short".into()));
    }
    let cmf = input[0];
    let flg = input[1];
    if (cmf & 0x0F) != 8 {
        return Err(ZlibError(format!("unsupported compression method {}", cmf & 0x0F)));
    }
    if ((cmf as u16) * 256 + (flg as u16)) % 31 != 0 {
        return Err(ZlibError("invalid zlib header checksum".into()));
    }
    let mut start = 2;
    if (flg & 0x20) != 0 {
        if input.len() < 10 {
            return Err(ZlibError("truncated FDICT header".into()));
        }
        start += 4;
    }

    let mut br = BitReader::new(&input[start..]);
    let mut out = Vec::new();
    inflate_deflate(&mut br, &mut out, None)?;
    br.align_byte();
    let deflate_bytes = br.byte_pos();
    let trailer_pos = start + deflate_bytes;
    if trailer_pos + 4 > input.len() {
        return Err(ZlibError("missing Adler-32 trailer".into()));
    }
    let expected = u32::from_be_bytes([
        input[trailer_pos],
        input[trailer_pos + 1],
        input[trailer_pos + 2],
        input[trailer_pos + 3],
    ]);
    let actual = adler32(&out);
    if expected != actual {
        return Err(ZlibError(format!(
            "Adler-32 mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
        )));
    }
    Ok((out, trailer_pos + 4))
}

// ============================================================================
// Fixed-Huffman Encoder Helpers
// ============================================================================

struct BitWriter {
    out: Vec<u8>,
    buf: u64,
    bits: u32,
}

impl BitWriter {
    fn new() -> Self {
        Self { out: Vec::new(), buf: 0, bits: 0 }
    }

    #[inline]
    fn write_bits(&mut self, val: u32, n: u32) {
        self.buf |= (val as u64) << self.bits;
        self.bits += n;
        while self.bits >= 8 {
            self.out.push((self.buf & 0xFF) as u8);
            self.buf >>= 8;
            self.bits -= 8;
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.out.push((self.buf & 0xFF) as u8);
        }
        self.out
    }
}

#[inline]
fn reverse_bits(mut v: u32, n: u32) -> u32 {
    let mut r = 0u32;
    for _ in 0..n {
        r = (r << 1) | (v & 1);
        v >>= 1;
    }
    r
}

#[inline]
fn write_fixed_litlen(bw: &mut BitWriter, sym: u16) {
    let (code, bits) = match sym {
        0..=143 => (0b0011_0000u32 + sym as u32, 8),
        144..=255 => (0b1_1001_0000u32 + (sym - 144) as u32, 9),
        256..=279 => ((sym - 256) as u32, 7),
        280..=287 => (0b1100_0000u32 + (sym - 280) as u32, 8),
        _ => unreachable!(),
    };
    bw.write_bits(reverse_bits(code, bits), bits);
}

#[inline]
fn encode_length(len: usize) -> (u16, u32, u32) {
    if len == 258 {
        return (285, 0, 0);
    }
    let mut idx = 0usize;
    while idx + 1 < 28 && len >= LEN_BASE[idx + 1] as usize {
        idx += 1;
    }
    (257 + idx as u16, LEN_EXTRA[idx] as u32, (len - LEN_BASE[idx] as usize) as u32)
}

#[inline]
fn encode_distance(dist: usize) -> (u16, u32, u32) {
    let mut idx = 0usize;
    while idx + 1 < 30 && dist >= DIST_BASE[idx + 1] as usize {
        idx += 1;
    }
    (idx as u16, DIST_EXTRA[idx] as u32, (dist - DIST_BASE[idx] as usize) as u32)
}

// ============================================================================
// RFC 1951 DEFLATE Bitstream & Huffman Decoder
// ============================================================================

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bit_count: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0, bit_buf: 0, bit_count: 0 }
    }

    #[inline]
    fn fill(&mut self) {
        while self.bit_count <= 56 && self.pos < self.data.len() {
            self.bit_buf |= (self.data[self.pos] as u64) << self.bit_count;
            self.bit_count += 8;
            self.pos += 1;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32> {
        if n == 0 {
            return Ok(0);
        }
        if self.bit_count < n {
            self.fill();
            if self.bit_count < n {
                return Err(ZlibError("unexpected EOF in DEFLATE stream".into()));
            }
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_count -= n;
        Ok(val)
    }

    #[inline]
    fn align_byte(&mut self) {
        let rem = self.bit_count & 7;
        self.bit_buf >>= rem;
        self.bit_count -= rem;
    }

    #[inline]
    fn byte_pos(&self) -> usize {
        self.pos - (self.bit_count as usize / 8)
    }

    fn read_aligned_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        self.align_byte();
        let start = self.byte_pos();
        if start + n > self.data.len() {
            return Err(ZlibError("unexpected EOF in stored DEFLATE block".into()));
        }
        self.pos = start + n;
        self.bit_buf = 0;
        self.bit_count = 0;
        Ok(&self.data[start..start + n])
    }
}

const MAX_BITS: usize = 15;

struct HuffmanTable {
    counts: [u16; MAX_BITS + 1],
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn build(lengths: &[u8]) -> Result<Self> {
        let mut counts = [0u16; MAX_BITS + 1];
        for &len in lengths {
            if (len as usize) > MAX_BITS {
                return Err(ZlibError("Huffman code length > 15".into()));
            }
            if len > 0 {
                counts[len as usize] += 1;
            }
        }
        let mut offsets = [0u16; MAX_BITS + 1];
        let mut total = 0u16;
        for bits in 1..=MAX_BITS {
            offsets[bits] = total;
            total = total.wrapping_add(counts[bits]);
        }
        let mut symbols = vec![0u16; total as usize];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = offsets[len as usize] as usize;
                symbols[idx] = sym as u16;
                offsets[len as usize] += 1;
            }
        }
        Ok(Self { counts, symbols })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for len in 1..=MAX_BITS {
            code |= br.read_bits(1)? as i32;
            let count = self.counts[len] as i32;
            if code - count < first {
                return Ok(self.symbols[(index + (code - first)) as usize]);
            }
            index += count;
            first = (first + count) << 1;
            code <<= 1;
        }
        Err(ZlibError("invalid Huffman code in DEFLATE stream".into()))
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
    131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

fn inflate_deflate(
    br: &mut BitReader<'_>,
    out: &mut Vec<u8>,
    max_output: Option<usize>,
) -> Result<()> {
    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let hdr = br.read_aligned_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if len != !nlen {
                    return Err(ZlibError("stored block LEN/NLEN mismatch".into()));
                }
                if let Some(cap) = max_output
                    && out.len().saturating_add(len as usize) > cap
                {
                    return Err(ZlibError("DEFLATE output exceeds size limit".into()));
                }
                let raw = br.read_aligned_bytes(len as usize)?;
                out.extend_from_slice(raw);
            }
            1 => {
                let mut lit_lens = [0u8; 288];
                lit_lens[0..=143].fill(8);
                lit_lens[144..=255].fill(9);
                lit_lens[256..=279].fill(7);
                lit_lens[280..=287].fill(8);
                let dist_lens = [5u8; 32];
                let lit_tbl = HuffmanTable::build(&lit_lens)?;
                let dist_tbl = HuffmanTable::build(&dist_lens)?;
                decode_huffman_block(br, &lit_tbl, &dist_tbl, out, max_output)?;
            }
            2 => {
                let hlit = (br.read_bits(5)? + 257) as usize;
                let hdist = (br.read_bits(5)? + 1) as usize;
                let hclen = (br.read_bits(4)? + 4) as usize;
                let mut cl_lens = [0u8; 19];
                for i in 0..hclen {
                    cl_lens[CL_ORDER[i]] = br.read_bits(3)? as u8;
                }
                let cl_tbl = HuffmanTable::build(&cl_lens)?;
                let total = hlit + hdist;
                let mut lengths = Vec::with_capacity(total);
                while lengths.len() < total {
                    let sym = cl_tbl.decode(br)?;
                    match sym {
                        0..=15 => lengths.push(sym as u8),
                        16 => {
                            let prev = *lengths.last().ok_or_else(|| {
                                ZlibError("repeat with no previous length".into())
                            })?;
                            let rep = (br.read_bits(2)? + 3) as usize;
                            for _ in 0..rep {
                                lengths.push(prev);
                            }
                        }
                        17 => {
                            let rep = (br.read_bits(3)? + 3) as usize;
                            lengths.resize(lengths.len() + rep, 0);
                        }
                        18 => {
                            let rep = (br.read_bits(7)? + 11) as usize;
                            lengths.resize(lengths.len() + rep, 0);
                        }
                        _ => return Err(ZlibError("invalid code-length symbol".into())),
                    }
                }
                let lit_tbl = HuffmanTable::build(&lengths[..hlit])?;
                let dist_tbl = HuffmanTable::build(&lengths[hlit..hlit + hdist])?;
                decode_huffman_block(br, &lit_tbl, &dist_tbl, out, max_output)?;
            }
            _ => return Err(ZlibError("reserved DEFLATE block type 3".into())),
        }
        if bfinal != 0 {
            break;
        }
    }
    Ok(())
}

fn decode_huffman_block(
    br: &mut BitReader<'_>,
    lit_tbl: &HuffmanTable,
    dist_tbl: &HuffmanTable,
    out: &mut Vec<u8>,
    max_output: Option<usize>,
) -> Result<()> {
    loop {
        let sym = lit_tbl.decode(br)?;
        if sym < 256 {
            if let Some(cap) = max_output
                && out.len() >= cap
            {
                return Err(ZlibError("DEFLATE output exceeds size limit".into()));
            }
            out.push(sym as u8);
        } else if sym == 256 {
            return Ok(());
        } else {
            let lidx = (sym - 257) as usize;
            if lidx >= LEN_BASE.len() {
                return Err(ZlibError(format!("invalid length symbol {sym}")));
            }
            let length = LEN_BASE[lidx] as usize + br.read_bits(LEN_EXTRA[lidx] as u32)? as usize;
            let dsym = dist_tbl.decode(br)? as usize;
            if dsym >= DIST_BASE.len() {
                return Err(ZlibError(format!("invalid distance symbol {dsym}")));
            }
            let dist = DIST_BASE[dsym] as usize + br.read_bits(DIST_EXTRA[dsym] as u32)? as usize;
            if dist == 0 || dist > out.len() {
                return Err(ZlibError("DEFLATE back-reference out of bounds".into()));
            }
            if let Some(cap) = max_output
                && out.len().saturating_add(length) > cap
            {
                return Err(ZlibError("DEFLATE output exceeds size limit".into()));
            }
            out.reserve(length);
            for _ in 0..length {
                let b = out[out.len() - dist];
                out.push(b);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zlib_and_raw_deflate_roundtrip_with_compression() {
        let zeros = vec![0u8; 1 << 20];
        let raw = deflate_raw(&zeros);
        assert!(raw.len() < 10_000, "deflate_raw should compress zeros: {}", raw.len());
        assert_eq!(inflate_raw(&raw).unwrap(), zeros);

        let payload = b"100% pure Rust zlib stream for substrate-zlib!".repeat(50);
        let z = deflate_zlib(&payload);
        assert!(z.len() < payload.len());
        let (dec, consumed) = inflate_zlib_with_consumed(&z).unwrap();
        assert_eq!(dec, payload);
        assert_eq!(consumed, z.len());
    }

    #[test]
    fn crc32_matches_standard_vector() {
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }
}
