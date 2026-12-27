//! Cascading multi-ISA SIMD for `git2xx`:
//! - Hardware **SHA-NI** accelerated SHA-1 (x86_64) -> portable unrolled scalar fallback
//! - SIMD hex encode/decode for 20-byte Git OIDs
//! - SIMD common-prefix scan for diff/delta acceleration
//! - Reuses `substrate_unicode::simd` for byte scanning & ASCII operations (zero duplication)

use crate::oid::Oid;

/// Returns the active SIMD / crypto ISA tier for `git2xx`.
pub fn active_simd_isa() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        let has_sha = std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3");
        let base = substrate_unicode::active_simd_isa();
        if has_sha {
            return match base {
                "AVX-512BW" => "AVX-512BW+SHA-NI",
                "AVX2" => "AVX2+SHA-NI",
                "SSE4.2" => "SSE4.2+SHA-NI",
                _ => "SHA-NI",
            };
        }
        return base;
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        substrate_unicode::active_simd_isa()
    }
}

/// Delegates fast single-byte search directly to `substrate-unicode`'s cascading SIMD kernel.
#[inline]
pub fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    substrate_unicode::find_byte(haystack, needle)
}

// ============================================================================
// SHA-1 (Hardware SHA-NI -> Unrolled Scalar)
// ============================================================================

/// Streaming SHA-1 hasher with runtime SHA-NI acceleration.
#[derive(Clone)]
pub struct Sha1 {
    state: [u32; 5],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha1 {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl Sha1 {
    /// Creates a new SHA-1 hasher.
    #[inline]
    pub const fn new() -> Self {
        Self {
            state: [
                0x6745_2301,
                0xEFCD_AB89,
                0x98BA_DCFE,
                0x1032_5476,
                0xC3D2_E1F0,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    /// Feeds bytes into the SHA-1 hasher.
    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            let take = data.len().min(need);
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                compress_blocks(&mut self.state, &block);
                self.buf_len = 0;
            }
        }

        let full = data.len() & !63;
        if full > 0 {
            compress_blocks(&mut self.state, &data[..full]);
            data = &data[full..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    /// Finalizes the hash and returns the 20-byte digest.
    pub fn finalize(mut self) -> [u8; 20] {
        let total_bits = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            compress_blocks(&mut self.state, &block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        compress_blocks(&mut self.state, &block);

        let mut out = [0u8; 20];
        for (i, &w) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_be_bytes());
        }
        out
    }

    /// Finalizes directly into a Git [`Oid`].
    #[inline]
    pub fn finalize_oid(self) -> Oid {
        Oid::from_bytes(self.finalize())
    }
}

/// Computes the Git object SHA-1 OID (`"<kind> <len>\0<payload>"`).
pub fn sha1_git_object(kind: &str, payload: &[u8]) -> Oid {
    let mut h = Sha1::new();
    let header = format!("{kind} {}\0", payload.len());
    h.update(header.as_bytes());
    h.update(payload);
    h.finalize_oid()
}

/// Computes the raw SHA-1 digest of `data`.
pub fn sha1_bytes(data: &[u8]) -> [u8; 20] {
    let mut h = Sha1::new();
    h.update(data);
    h.finalize()
}

#[inline]
fn compress_blocks(state: &mut [u32; 5], blocks: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("sse4.1")
            && std::arch::is_x86_feature_detected!("ssse3")
        {
            // SAFETY: CPU features verified above.
            unsafe { sha1_compress_shani(state, blocks) };
            return;
        }
    }
    sha1_compress_scalar(state, blocks);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha,sse4.1,ssse3")]
unsafe fn sha1_compress_shani(state: &mut [u32; 5], blocks: &[u8]) {
    use core::arch::x86_64::*;

    let shuf = _mm_set_epi64x(0x0001_0203_0405_0607, 0x0809_0A0B_0C0D_0E0F);
    let mut abcd = _mm_set_epi32(
        state[0] as i32,
        state[1] as i32,
        state[2] as i32,
        state[3] as i32,
    );
    let mut e0 = _mm_set_epi32(state[4] as i32, 0, 0, 0);

    for chunk in blocks.chunks_exact(64) {
        let abcd_save = abcd;
        let e0_save = e0;

        let ptr = chunk.as_ptr();
        let (mut msg0, mut msg1, mut msg2, mut msg3) = unsafe {
            (
                _mm_shuffle_epi8(_mm_loadu_si128(ptr as *const __m128i), shuf),
                _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(16) as *const __m128i), shuf),
                _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(32) as *const __m128i), shuf),
                _mm_shuffle_epi8(_mm_loadu_si128(ptr.add(48) as *const __m128i), shuf),
            )
        };

        // Rounds 0..3
        e0 = _mm_add_epi32(e0, msg0);
        let mut e1 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 0);

        // Rounds 4..7
        e1 = _mm_sha1nexte_epu32(e1, msg1);
        e0 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 0);
        msg0 = _mm_sha1msg1_epu32(msg0, msg1);

        // Rounds 8..11
        e0 = _mm_sha1nexte_epu32(e0, msg2);
        e1 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 0);
        msg1 = _mm_sha1msg1_epu32(msg1, msg2);
        msg0 = _mm_xor_si128(msg0, msg2);

        // Rounds 12..15
        e1 = _mm_sha1nexte_epu32(e1, msg3);
        e0 = abcd;
        msg0 = _mm_sha1msg2_epu32(msg0, msg3);
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 0);
        msg2 = _mm_sha1msg1_epu32(msg2, msg3);
        msg1 = _mm_xor_si128(msg1, msg3);

        // Rounds 16..19
        e0 = _mm_sha1nexte_epu32(e0, msg0);
        e1 = abcd;
        msg1 = _mm_sha1msg2_epu32(msg1, msg0);
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 0);
        msg3 = _mm_sha1msg1_epu32(msg3, msg0);
        msg2 = _mm_xor_si128(msg2, msg0);

        // Rounds 20..23
        e1 = _mm_sha1nexte_epu32(e1, msg1);
        e0 = abcd;
        msg2 = _mm_sha1msg2_epu32(msg2, msg1);
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 1);
        msg0 = _mm_sha1msg1_epu32(msg0, msg1);
        msg3 = _mm_xor_si128(msg3, msg1);

        // Rounds 24..27
        e0 = _mm_sha1nexte_epu32(e0, msg2);
        e1 = abcd;
        msg3 = _mm_sha1msg2_epu32(msg3, msg2);
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 1);
        msg1 = _mm_sha1msg1_epu32(msg1, msg2);
        msg0 = _mm_xor_si128(msg0, msg2);

        // Rounds 28..31
        e1 = _mm_sha1nexte_epu32(e1, msg3);
        e0 = abcd;
        msg0 = _mm_sha1msg2_epu32(msg0, msg3);
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 1);
        msg2 = _mm_sha1msg1_epu32(msg2, msg3);
        msg1 = _mm_xor_si128(msg1, msg3);

        // Rounds 32..35
        e0 = _mm_sha1nexte_epu32(e0, msg0);
        e1 = abcd;
        msg1 = _mm_sha1msg2_epu32(msg1, msg0);
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 1);
        msg3 = _mm_sha1msg1_epu32(msg3, msg0);
        msg2 = _mm_xor_si128(msg2, msg0);

        // Rounds 36..39
        e1 = _mm_sha1nexte_epu32(e1, msg1);
        e0 = abcd;
        msg2 = _mm_sha1msg2_epu32(msg2, msg1);
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 1);
        msg0 = _mm_sha1msg1_epu32(msg0, msg1);
        msg3 = _mm_xor_si128(msg3, msg1);

        // Rounds 40..43
        e0 = _mm_sha1nexte_epu32(e0, msg2);
        e1 = abcd;
        msg3 = _mm_sha1msg2_epu32(msg3, msg2);
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 2);
        msg1 = _mm_sha1msg1_epu32(msg1, msg2);
        msg0 = _mm_xor_si128(msg0, msg2);

        // Rounds 44..47
        e1 = _mm_sha1nexte_epu32(e1, msg3);
        e0 = abcd;
        msg0 = _mm_sha1msg2_epu32(msg0, msg3);
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 2);
        msg2 = _mm_sha1msg1_epu32(msg2, msg3);
        msg1 = _mm_xor_si128(msg1, msg3);

        // Rounds 48..51
        e0 = _mm_sha1nexte_epu32(e0, msg0);
        e1 = abcd;
        msg1 = _mm_sha1msg2_epu32(msg1, msg0);
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 2);
        msg3 = _mm_sha1msg1_epu32(msg3, msg0);
        msg2 = _mm_xor_si128(msg2, msg0);

        // Rounds 52..55
        e1 = _mm_sha1nexte_epu32(e1, msg1);
        e0 = abcd;
        msg2 = _mm_sha1msg2_epu32(msg2, msg1);
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 2);
        msg0 = _mm_sha1msg1_epu32(msg0, msg1);
        msg3 = _mm_xor_si128(msg3, msg1);

        // Rounds 56..59
        e0 = _mm_sha1nexte_epu32(e0, msg2);
        e1 = abcd;
        msg3 = _mm_sha1msg2_epu32(msg3, msg2);
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 2);
        msg1 = _mm_sha1msg1_epu32(msg1, msg2);
        msg0 = _mm_xor_si128(msg0, msg2);

        // Rounds 60..63
        e1 = _mm_sha1nexte_epu32(e1, msg3);
        e0 = abcd;
        msg0 = _mm_sha1msg2_epu32(msg0, msg3);
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 3);
        msg2 = _mm_sha1msg1_epu32(msg2, msg3);
        msg1 = _mm_xor_si128(msg1, msg3);

        // Rounds 64..67
        e0 = _mm_sha1nexte_epu32(e0, msg0);
        e1 = abcd;
        msg1 = _mm_sha1msg2_epu32(msg1, msg0);
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 3);
        msg3 = _mm_sha1msg1_epu32(msg3, msg0);
        msg2 = _mm_xor_si128(msg2, msg0);

        // Rounds 68..71
        e1 = _mm_sha1nexte_epu32(e1, msg1);
        e0 = abcd;
        msg2 = _mm_sha1msg2_epu32(msg2, msg1);
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 3);
        msg3 = _mm_xor_si128(msg3, msg1);

        // Rounds 72..75
        e0 = _mm_sha1nexte_epu32(e0, msg2);
        e1 = abcd;
        msg3 = _mm_sha1msg2_epu32(msg3, msg2);
        abcd = _mm_sha1rnds4_epu32(abcd, e0, 3);

        // Rounds 76..79
        e1 = _mm_sha1nexte_epu32(e1, msg3);
        e0 = abcd;
        abcd = _mm_sha1rnds4_epu32(abcd, e1, 3);

        // Combine state
        e0 = _mm_sha1nexte_epu32(e0, e0_save);
        abcd = _mm_add_epi32(abcd, abcd_save);
    }

    let mut out_abcd = [0i32; 4];
    unsafe { _mm_storeu_si128(out_abcd.as_mut_ptr() as *mut __m128i, abcd) };
    state[0] = out_abcd[3] as u32;
    state[1] = out_abcd[2] as u32;
    state[2] = out_abcd[1] as u32;
    state[3] = out_abcd[0] as u32;
    state[4] = _mm_extract_epi32(e0, 3) as u32;
}

fn sha1_compress_scalar(state: &mut [u32; 5], blocks: &[u8]) {
    let mut w = [0u32; 80];
    for chunk in blocks.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[i * 4],
                chunk[i * 4 + 1],
                chunk[i * 4 + 2],
                chunk[i * 4 + 3],
            ]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }

        let [mut a, mut b, mut c, mut d, mut e] = *state;
        for (i, &wi) in w.iter().enumerate() {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC_u32),
                _ => (b ^ c ^ d, 0xCA62_C1D6u32),
            };
            let temp = a
                .rotate_left(5)
                .wrapping_add(f)
                .wrapping_add(e)
                .wrapping_add(k)
                .wrapping_add(wi);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
    }
}

// ============================================================================
// Fast OID Hex Encode / Decode & Common Prefix
// ============================================================================

const HEX_LUT: &[u8; 16] = b"0123456789abcdef";

/// Encodes 20 raw OID bytes into 40 lowercase ASCII hex bytes.
#[inline]
pub fn encode_hex_20(src: &[u8; 20], dst: &mut [u8; 40]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("ssse3") {
        // SAFETY: SSSE3 checked above.
        unsafe { encode_hex_20_ssse3(src, dst) };
        return;
    }
    for i in 0..20 {
        let b = src[i];
        dst[i * 2] = HEX_LUT[(b >> 4) as usize];
        dst[i * 2 + 1] = HEX_LUT[(b & 0x0F) as usize];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn encode_hex_20_ssse3(src: &[u8; 20], dst: &mut [u8; 40]) {
    use core::arch::x86_64::*;
    let mask = _mm_set1_epi8(0x0F);
    unsafe {
        let lut = _mm_loadu_si128(HEX_LUT.as_ptr() as *const __m128i);
        let v = _mm_loadu_si128(src.as_ptr() as *const __m128i);
        let hi = _mm_and_si128(_mm_srli_epi16(v, 4), mask);
        let lo = _mm_and_si128(v, mask);
        let hex0 = _mm_shuffle_epi8(lut, _mm_unpacklo_epi8(hi, lo));
        let hex1 = _mm_shuffle_epi8(lut, _mm_unpackhi_epi8(hi, lo));
        _mm_storeu_si128(dst.as_mut_ptr() as *mut __m128i, hex0);
        _mm_storeu_si128(dst.as_mut_ptr().add(16) as *mut __m128i, hex1);
    }
    // Last 4 bytes -> 8 hex chars.
    for i in 16..20 {
        let b = src[i];
        dst[i * 2] = HEX_LUT[(b >> 4) as usize];
        dst[i * 2 + 1] = HEX_LUT[(b & 0x0F) as usize];
    }
}

#[inline]
const fn hex_val(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0xFF,
    }
}

/// Decodes 40 ASCII hex bytes into 20 raw OID bytes. Returns `false` if any byte is invalid hex.
#[inline]
pub fn decode_hex_20(src: &[u8], dst: &mut [u8; 20]) -> bool {
    if src.len() != 40 {
        return false;
    }
    for i in 0..20 {
        let hi = hex_val(src[i * 2]);
        let lo = hex_val(src[i * 2 + 1]);
        if (hi | lo) >= 16 {
            return false;
        }
        dst[i] = (hi << 4) | lo;
    }
    true
}

/// Computes the length of the longest common prefix of `a` and `b` using 8-byte SWAR / SIMD.
#[inline]
pub fn common_prefix_len(a: &[u8], b: &[u8]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 8 <= n {
        let wa = u64::from_ne_bytes(a[i..i + 8].try_into().unwrap());
        let wb = u64::from_ne_bytes(b[i..i + 8].try_into().unwrap());
        if wa != wb {
            break;
        }
        i += 8;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}
