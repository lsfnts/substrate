//! O(1) Unicode 18.0 property lookups, Hangul/canonical composition, and UCD helpers.

use crate::ucd_data::{self, PairU32, Props, SimpleCaseEntry};

// Hangul constants (Unicode Standard Chapter 3.12)
pub(crate) const S_BASE: u32 = 0xAC00;
pub(crate) const L_BASE: u32 = 0x1100;
pub(crate) const V_BASE: u32 = 0x1161;
pub(crate) const T_BASE: u32 = 0x11A7;
pub(crate) const L_COUNT: u32 = 19;
pub(crate) const V_COUNT: u32 = 21;
pub(crate) const T_COUNT: u32 = 28;
pub(crate) const N_COUNT: u32 = V_COUNT * T_COUNT; // 588
pub(crate) const S_COUNT: u32 = L_COUNT * N_COUNT; // 11172

/// Binary property flags stored in [`Props::flags`].
pub mod prop_flags {
    pub const WHITE_SPACE: u32 = 1 << 0;
    pub const XID_START: u32 = 1 << 1;
    pub const XID_CONTINUE: u32 = 1 << 2;
    pub const ALPHABETIC: u32 = 1 << 3;
    pub const DEFAULT_IGNORABLE: u32 = 1 << 4;
    pub const BIDI_MIRRORED: u32 = 1 << 5;
    pub const BIDI_CONTROL: u32 = 1 << 6;
    pub const JOIN_CONTROL: u32 = 1 << 7;
    pub const EMOJI: u32 = 1 << 8;
    pub const EMOJI_PRESENTATION: u32 = 1 << 9;
    pub const EXTENDED_PICTOGRAPHIC: u32 = 1 << 10;
    pub const VARIATION_SELECTOR: u32 = 1 << 11;
    pub const CASE_IGNORABLE: u32 = 1 << 12;
    pub const CASED: u32 = 1 << 13;
    pub const LOWERCASE: u32 = 1 << 14;
    pub const UPPERCASE: u32 = 1 << 15;
    pub const MATH: u32 = 1 << 16;
    pub const HEX_DIGIT: u32 = 1 << 17;
    pub const IS_BLANK: u32 = 1 << 18;
    pub const IS_GRAPH: u32 = 1 << 19;
    pub const IS_PUNCT: u32 = 1 << 20;
    pub const IS_ALPHA: u32 = 1 << 21;
    pub const UTS39_INCLUSION: u32 = 1 << 22;
    pub const UTS39_RECOMMENDED: u32 = 1 << 23;
}

/// Unicode 18.0 General_Category values.
pub mod gc {
    pub const CN: u8 = 0;
    pub const LU: u8 = 1;
    pub const LL: u8 = 2;
    pub const LT: u8 = 3;
    pub const LM: u8 = 4;
    pub const LO: u8 = 5;
    pub const MN: u8 = 6;
    pub const ME: u8 = 7;
    pub const MC: u8 = 8;
    pub const ND: u8 = 9;
    pub const NL: u8 = 10;
    pub const NO: u8 = 11;
    pub const ZS: u8 = 12;
    pub const ZL: u8 = 13;
    pub const ZP: u8 = 14;
    pub const CC: u8 = 15;
    pub const CF: u8 = 16;
    pub const CO: u8 = 17;
    pub const CS: u8 = 18;
    pub const PD: u8 = 19;
    pub const PS: u8 = 20;
    pub const PE: u8 = 21;
    pub const PC: u8 = 22;
    pub const PO: u8 = 23;
    pub const SM: u8 = 24;
    pub const SC: u8 = 25;
    pub const SK: u8 = 26;
    pub const SO: u8 = 27;
    pub const PI: u8 = 28;
    pub const PF: u8 = 29;
}

/// UAX #29 Grapheme_Cluster_Break values.
pub mod gcb {
    pub const OTHER: u8 = 0;
    pub const CONTROL: u8 = 1;
    pub const CR: u8 = 2;
    pub const EXTEND: u8 = 3;
    pub const L: u8 = 4;
    pub const LF: u8 = 5;
    pub const LV: u8 = 6;
    pub const LVT: u8 = 7;
    pub const T: u8 = 8;
    pub const V: u8 = 9;
    pub const SPACING_MARK: u8 = 10;
    pub const PREPEND: u8 = 11;
    pub const RI: u8 = 12;
    pub const ZWJ: u8 = 17;
}

/// Indic_Conjunct_Break values.
pub mod incb {
    pub const NONE: u8 = 0;
    pub const CONSONANT: u8 = 1;
    pub const EXTEND: u8 = 2;
    pub const LINKER: u8 = 3;
}

/// UAX #29 Word_Break values.
pub mod wb {
    pub const OTHER: u8 = 0;
    pub const ALETTER: u8 = 1;
    pub const FORMAT: u8 = 2;
    pub const KATAKANA: u8 = 3;
    pub const MIDLETTER: u8 = 4;
    pub const MIDNUM: u8 = 5;
    pub const NUMERIC: u8 = 6;
    pub const EXTENDNUMLET: u8 = 7;
    pub const CR: u8 = 8;
    pub const EXTEND: u8 = 9;
    pub const LF: u8 = 10;
    pub const MIDNUMLET: u8 = 11;
    pub const NEWLINE: u8 = 12;
    pub const RI: u8 = 13;
    pub const HEBREW_LETTER: u8 = 14;
    pub const SINGLE_QUOTE: u8 = 15;
    pub const DOUBLE_QUOTE: u8 = 16;
    pub const ZWJ: u8 = 21;
    pub const WSEGSPACE: u8 = 22;
}

/// UAX #29 Sentence_Break values.
pub mod sb {
    pub const OTHER: u8 = 0;
    pub const ATERM: u8 = 1;
    pub const CLOSE: u8 = 2;
    pub const FORMAT: u8 = 3;
    pub const LOWER: u8 = 4;
    pub const NUMERIC: u8 = 5;
    pub const OLETTER: u8 = 6;
    pub const SEP: u8 = 7;
    pub const SP: u8 = 8;
    pub const STERM: u8 = 9;
    pub const UPPER: u8 = 10;
    pub const CR: u8 = 11;
    pub const EXTEND: u8 = 12;
    pub const LF: u8 = 13;
    pub const SCONTINUE: u8 = 14;
}

/// UAX #14 Line_Break values.
pub mod lb {
    pub const XX: u8 = 0;
    pub const AI: u8 = 1;
    pub const AL: u8 = 2;
    pub const B2: u8 = 3;
    pub const BA: u8 = 4;
    pub const BB: u8 = 5;
    pub const BK: u8 = 6;
    pub const CB: u8 = 7;
    pub const CL: u8 = 8;
    pub const CM: u8 = 9;
    pub const CR: u8 = 10;
    pub const EX: u8 = 11;
    pub const GL: u8 = 12;
    pub const HY: u8 = 13;
    pub const ID: u8 = 14;
    pub const IN: u8 = 15;
    pub const IS: u8 = 16;
    pub const LF: u8 = 17;
    pub const NS: u8 = 18;
    pub const NU: u8 = 19;
    pub const OP: u8 = 20;
    pub const PO: u8 = 21;
    pub const PR: u8 = 22;
    pub const QU: u8 = 23;
    pub const SA: u8 = 24;
    pub const SG: u8 = 25;
    pub const SP: u8 = 26;
    pub const SY: u8 = 27;
    pub const ZW: u8 = 28;
    pub const NL: u8 = 29;
    pub const WJ: u8 = 30;
    pub const H2: u8 = 31;
    pub const H3: u8 = 32;
    pub const JL: u8 = 33;
    pub const JT: u8 = 34;
    pub const JV: u8 = 35;
    pub const CP: u8 = 36;
    pub const CJ: u8 = 37;
    pub const HL: u8 = 38;
    pub const RI: u8 = 39;
    pub const EB: u8 = 40;
    pub const EM: u8 = 41;
    pub const ZWJ: u8 = 42;
    pub const AK: u8 = 43;
    pub const AP: u8 = 44;
    pub const AS: u8 = 45;
    pub const VF: u8 = 46;
    pub const VI: u8 = 47;
    pub const HH: u8 = 48;
}

/// UAX #15 Quick_Check result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum QuickCheck {
    No = 0,
    Yes = 1,
    Maybe = 2,
}

/// UAX #9 Paired Bracket Type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PairedBracketType {
    None = 0,
    Open = 1,
    Close = 2,
}

/// UTS #39 Script Usage level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ScriptUsage {
    NotEncoded = 0,
    Unknown = 1,
    Excluded = 2,
    LimitedUse = 3,
    Aspirational = 4,
    Recommended = 5,
}

impl Props {
    #[inline]
    pub const fn sentence_break(self) -> u8 {
        self.sb_incb_bpt & 0x0F
    }

    #[inline]
    pub const fn indic_conjunct_break(self) -> u8 {
        (self.sb_incb_bpt >> 4) & 0x03
    }

    #[inline]
    pub const fn paired_bracket_type(self) -> PairedBracketType {
        match (self.sb_incb_bpt >> 6) & 0x03 {
            1 => PairedBracketType::Open,
            2 => PairedBracketType::Close,
            _ => PairedBracketType::None,
        }
    }

    #[inline]
    pub const fn east_asian_width(self) -> u8 {
        self.eaw_jt_nfc & 0x07
    }

    #[inline]
    pub const fn joining_type(self) -> u8 {
        (self.eaw_jt_nfc >> 3) & 0x07
    }

    #[inline]
    pub const fn nfc_qc(self) -> QuickCheck {
        match (self.eaw_jt_nfc >> 6) & 0x03 {
            1 => QuickCheck::Yes,
            2 => QuickCheck::Maybe,
            _ => QuickCheck::No,
        }
    }

    #[inline]
    pub const fn nfkc_qc(self) -> QuickCheck {
        match self.qc_extra & 0x03 {
            1 => QuickCheck::Yes,
            2 => QuickCheck::Maybe,
            _ => QuickCheck::No,
        }
    }

    #[inline]
    pub const fn nfd_qc(self) -> bool {
        ((self.qc_extra >> 2) & 0x01) != 0
    }

    #[inline]
    pub const fn nfkd_qc(self) -> bool {
        ((self.qc_extra >> 3) & 0x01) != 0
    }

    #[inline]
    pub const fn has(self, mask: u32) -> bool {
        (self.flags & mask) != 0
    }

    #[inline]
    pub const fn is_whitespace(self) -> bool {
        self.has(prop_flags::WHITE_SPACE)
    }

    #[inline]
    pub const fn is_xid_start(self) -> bool {
        self.has(prop_flags::XID_START)
    }

    #[inline]
    pub const fn is_xid_continue(self) -> bool {
        self.has(prop_flags::XID_CONTINUE)
    }

    #[inline]
    pub const fn is_alphabetic(self) -> bool {
        self.has(prop_flags::ALPHABETIC)
    }

    #[inline]
    pub const fn is_default_ignorable(self) -> bool {
        self.has(prop_flags::DEFAULT_IGNORABLE)
    }

    #[inline]
    pub const fn is_emoji(self) -> bool {
        self.has(prop_flags::EMOJI)
    }

    #[inline]
    pub const fn is_extended_pictographic(self) -> bool {
        self.has(prop_flags::EXTENDED_PICTOGRAPHIC)
    }

    #[inline]
    pub const fn is_uppercase(self) -> bool {
        self.has(prop_flags::UPPERCASE)
    }

    #[inline]
    pub const fn is_lowercase(self) -> bool {
        self.has(prop_flags::LOWERCASE)
    }

    #[inline]
    pub const fn is_cased(self) -> bool {
        self.has(prop_flags::CASED)
    }

    #[inline]
    pub const fn is_case_ignorable(self) -> bool {
        self.has(prop_flags::CASE_IGNORABLE)
    }
}

/// Returns total `.rodata` bytes occupied by the embedded Unicode 18.0 UCD tables.
pub const fn ucd_rodata_bytes() -> usize {
    std::mem::size_of_val(&ucd_data::PROP_RECORDS)
        + std::mem::size_of_val(&ucd_data::STAGE1_BMP)
        + std::mem::size_of_val(&ucd_data::ASTRAL_STAGE0)
        + std::mem::size_of_val(&ucd_data::ASTRAL_STAGE1)
        + std::mem::size_of_val(&ucd_data::STAGE2_LEAVES)
        + std::mem::size_of_val(&ucd_data::COMP_HASH_TABLE)
        + std::mem::size_of_val(&ucd_data::BIDI_MIRRORS)
        + std::mem::size_of_val(&ucd_data::BIDI_BRACKETS)
        + std::mem::size_of_val(&ucd_data::SCRIPT_USAGE)
        + std::mem::size_of_val(&ucd_data::SCRIPT_EXT_POOL)
        + std::mem::size_of_val(&ucd_data::SCRIPT_EXT_INDEX)
        + std::mem::size_of_val(&ucd_data::SIMPLE_CASES)
        + std::mem::size_of_val(&ucd_data::SEQ_POOL)
        + std::mem::size_of_val(&ucd_data::FULL_LOWER)
        + std::mem::size_of_val(&ucd_data::FULL_UPPER)
        + std::mem::size_of_val(&ucd_data::FULL_TITLE)
        + std::mem::size_of_val(&ucd_data::NFD_DECOMP)
        + std::mem::size_of_val(&ucd_data::NFKD_DECOMP)
        + std::mem::size_of_val(&ucd_data::SPOOF_MAP)
}

/// O(1) 2-load BMP / 3-load Astral Unicode 18.0 property lookup.
#[inline]
pub fn lookup_props(ch: char) -> &'static Props {
    let u = ch as u32;
    let leaf_id = if u < 0x10000 {
        ucd_data::STAGE1_BMP[(u >> 6) as usize]
    } else {
        let a = (u - 0x10000) >> 6;
        let s1_blk = ucd_data::ASTRAL_STAGE0[(a >> 6) as usize];
        ucd_data::ASTRAL_STAGE1[((s1_blk as usize) << 6) | ((a & 63) as usize)]
    };
    let rec_id = ucd_data::STAGE2_LEAVES[((leaf_id as usize) << 6) | ((u & 63) as usize)];
    &ucd_data::PROP_RECORDS[rec_id as usize]
}

#[inline]
pub(crate) fn find_pair(table: &[PairU32], cp: u32) -> Option<u32> {
    table.binary_search_by_key(&cp, |e| e.cp).ok().map(|i| table[i].val)
}

#[inline]
pub(crate) fn find_simple_case(cp: u32) -> Option<&'static SimpleCaseEntry> {
    ucd_data::SIMPLE_CASES
        .binary_search_by_key(&cp, |e| e.cp)
        .ok()
        .map(|i| &ucd_data::SIMPLE_CASES[i])
}

#[inline]
pub(crate) fn seq_slice(packed: u32) -> &'static [u32] {
    let off = (packed >> 8) as usize;
    let len = (packed & 0xFF) as usize;
    &ucd_data::SEQ_POOL[off..off + len]
}

/// UAX #9 Bidi_Mirroring_Glyph (returns `ch` if not mirrored).
#[inline]
pub fn bidi_mirror(ch: char) -> char {
    if !lookup_props(ch).has(prop_flags::BIDI_MIRRORED) {
        return ch;
    }
    find_pair(&ucd_data::BIDI_MIRRORS, ch as u32)
        .and_then(char::from_u32)
        .unwrap_or(ch)
}

/// UAX #9 Bidi_Paired_Bracket (returns `None` if not a paired bracket).
#[inline]
pub fn bidi_paired_bracket(ch: char) -> Option<char> {
    if lookup_props(ch).paired_bracket_type() == PairedBracketType::None {
        return None;
    }
    find_pair(&ucd_data::BIDI_BRACKETS, ch as u32).and_then(char::from_u32)
}

/// UTS #39 Script Usage category.
#[inline]
pub fn script_usage(script_code: u8) -> ScriptUsage {
    match ucd_data::SCRIPT_USAGE.get(script_code as usize).copied() {
        Some(1) => ScriptUsage::Unknown,
        Some(2) => ScriptUsage::Excluded,
        Some(3) => ScriptUsage::LimitedUse,
        Some(4) => ScriptUsage::Aspirational,
        Some(5) => ScriptUsage::Recommended,
        _ => ScriptUsage::NotEncoded,
    }
}

/// UAX #24 Script_Extensions slice (falls back to single-element primary script).
pub fn script_extensions(ch: char, fallback: &mut [u8; 1]) -> &[u8] {
    if let Some(val) = find_pair(&ucd_data::SCRIPT_EXT_INDEX, ch as u32) {
        let off = (val >> 8) as usize;
        let len = (val & 0xFF) as usize;
        return &ucd_data::SCRIPT_EXT_POOL[off..off + len];
    }
    fallback[0] = lookup_props(ch).script;
    fallback
}

/// UAX #15 canonical composition of `(lead, trail)` via Hangul arithmetic + 63-bit hash table.
#[inline]
pub fn compose_pair(lead: char, trail: char) -> Option<char> {
    let a = lead as u32;
    let b = trail as u32;

    // Algorithmic Hangul L + V -> LV
    if (L_BASE..L_BASE + L_COUNT).contains(&a) && (V_BASE..V_BASE + V_COUNT).contains(&b) {
        return char::from_u32(S_BASE + ((a - L_BASE) * V_COUNT + (b - V_BASE)) * T_COUNT);
    }
    // Algorithmic Hangul LV + T -> LVT
    if (S_BASE..S_BASE + S_COUNT).contains(&a)
        && ((a - S_BASE) % T_COUNT) == 0
        && (T_BASE + 1..T_BASE + T_COUNT).contains(&b)
    {
        return char::from_u32(a + (b - T_BASE));
    }

    let key42 = ((a as u64) << 21) | (b as u64);
    let mut h = (key42.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 53) as usize & 2047;
    loop {
        let slot = ucd_data::COMP_HASH_TABLE[h];
        if slot == 0 {
            return None;
        }
        if (slot >> 21) == key42 {
            return char::from_u32((slot & 0x1F_FFFF) as u32);
        }
        h = (h + 1) & 2047;
    }
}

/// UAX #31 `Pattern_White_Space` (11 codepoints).
#[inline]
pub const fn is_pattern_white_space(ch: char) -> bool {
    let c = ch as u32;
    (c >= 0x0009 && c <= 0x000D)
        || c == 0x0020
        || c == 0x0085
        || c == 0x200E
        || c == 0x200F
        || c == 0x2028
        || c == 0x2029
}

/// UAX #31 `Pattern_Syntax`.
pub const fn is_pattern_syntax(ch: char) -> bool {
    const RANGES: &[(u32, u32)] = &[
        (0x0021, 0x002F), (0x003A, 0x0040), (0x005B, 0x005E), (0x0060, 0x0060),
        (0x007B, 0x007E), (0x00A1, 0x00A7), (0x00A9, 0x00A9), (0x00AB, 0x00AC),
        (0x00AE, 0x00AE), (0x00B0, 0x00B1), (0x00B6, 0x00B6), (0x00BB, 0x00BB),
        (0x00BF, 0x00BF), (0x00D7, 0x00D7), (0x00F7, 0x00F7), (0x2010, 0x2027),
        (0x2030, 0x203E), (0x2041, 0x2053), (0x2055, 0x205E), (0x2190, 0x245F),
        (0x2500, 0x2775), (0x2794, 0x2BFF), (0x2E00, 0x2E7F), (0x3001, 0x3003),
        (0x3008, 0x3020), (0x3030, 0x3030), (0xFD3E, 0xFD3F), (0xFE45, 0xFE46),
    ];
    let u = ch as u32;
    if u < 0x0021 || u > 0xFE46 {
        return false;
    }
    let mut lo = 0;
    let mut hi = RANGES.len();
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if u < RANGES[mid].0 {
            hi = mid;
        } else if u > RANGES[mid].1 {
            lo = mid + 1;
        } else {
            return true;
        }
    }
    false
}

/// Returns `true` if `cp` is a Unicode noncharacter (`U+FDD0..=U+FDEF` or `U+xxFFFE`/`U+xxFFFF`).
#[inline]
pub const fn is_noncharacter(cp: u32) -> bool {
    (cp >= 0xFDD0 && cp <= 0xFDEF) || (cp <= 0x10FFFF && (cp & 0xFFFE) == 0xFFFE)
}

/// Looks up a Unicode script ID from a normalized (lowercase, no `_`/`-`/space) script name or 4-letter ISO 15924 code.
pub fn lookup_script_id(norm: &str) -> Option<u8> {
    const TABLE: &[(&str, u8)] = &[
        ("common", 0), ("zyyy", 0),
        ("inherited", 1), ("zinh", 1), ("qaai", 1),
        ("arabic", 2), ("arab", 2),
        ("armenian", 3), ("armn", 3),
        ("bengali", 4), ("beng", 4),
        ("bopomofo", 5), ("bopo", 5),
        ("cherokee", 6), ("cher", 6),
        ("coptic", 7), ("copt", 7), ("qaac", 7),
        ("cyrillic", 8), ("cyrl", 8),
        ("deseret", 9), ("dsrt", 9),
        ("devanagari", 10), ("deva", 10),
        ("ethiopic", 11), ("ethi", 11),
        ("georgian", 12), ("geor", 12),
        ("gothic", 13), ("goth", 13),
        ("greek", 14), ("grek", 14),
        ("gujarati", 15), ("gujr", 15),
        ("gurmukhi", 16), ("guru", 16),
        ("han", 17), ("hani", 17),
        ("hangul", 18), ("hang", 18),
        ("hebrew", 19), ("hebr", 19),
        ("hiragana", 20), ("hira", 20),
        ("kannada", 21), ("knda", 21),
        ("katakana", 22), ("kana", 22),
        ("khmer", 23), ("khmr", 23),
        ("lao", 24), ("laoo", 24),
        ("latin", 25), ("latn", 25),
        ("malayalam", 26), ("mlym", 26),
        ("mongolian", 27), ("mong", 27),
        ("myanmar", 28), ("mymr", 28),
        ("ogham", 29), ("ogam", 29),
        ("olditalic", 30), ("ital", 30),
        ("oriya", 31), ("orya", 31),
        ("runic", 32), ("runr", 32),
        ("sinhala", 33), ("sinh", 33),
        ("syriac", 34), ("syrc", 34),
        ("tamil", 35), ("taml", 35),
        ("telugu", 36), ("telu", 36),
        ("thaana", 37), ("thaa", 37),
        ("thai", 38), ("thai", 38),
        ("tibetan", 39), ("tibt", 39),
        ("canadianaboriginal", 40), ("cans", 40),
        ("yi", 41), ("yiii", 41),
        ("tagalog", 42), ("tglg", 42),
        ("hanunoo", 43), ("hano", 43),
        ("buhid", 44), ("buhd", 44),
        ("tagbanwa", 45), ("tagb", 45),
        ("braille", 46), ("brai", 46),
        ("cypriot", 47), ("cprt", 47),
        ("limbu", 48), ("limb", 48),
        ("linearb", 49), ("linb", 49),
        ("osmanya", 50), ("osma", 50),
        ("shavian", 51), ("shaw", 51),
        ("taile", 52), ("tale", 52),
        ("ugaritic", 53), ("ugar", 53),
        ("katakanaorhiragana", 54), ("hrkt", 54),
        ("buginese", 55), ("bugi", 55),
        ("glagolitic", 56), ("glag", 56),
        ("kharoshthi", 57), ("khar", 57),
        ("sylotinagri", 58), ("sylo", 58),
        ("newtailue", 59), ("talu", 59),
        ("tifinagh", 60), ("tfng", 60),
        ("oldpersian", 61), ("xpeo", 61),
        ("balinese", 62), ("bali", 62),
        ("cuneiform", 65), ("xsux", 65),
        ("phoenician", 68), ("phnx", 68),
        ("javanese", 78), ("java", 78),
        ("nko", 87), ("nkoo", 87),
        ("vai", 99), ("vaii", 99),
        ("unknown", 103), ("zzzz", 103),
        ("sundanese", 113), ("sund", 113),
        ("adlam", 167), ("adlm", 167),
    ];
    TABLE.iter().find(|&&(k, _)| k == norm).map(|&(_, id)| id)
}

/// Evaluates a named Unicode 18.0 property (General Category, Script, or binary property)
/// against `ch`. Used by `\p{...}` / `\P{...}` in `substrate-regex`.
pub fn matches_unicode_property(name: &str, ch: char) -> Option<bool> {
    let mut norm = String::with_capacity(name.len());
    for b in name.bytes() {
        if b == b'_' || b == b'-' || b == b' ' || b == b'\t' {
            continue;
        }
        norm.push((b as char).to_ascii_lowercase());
    }
    let norm = norm.strip_prefix("sc=").or_else(|| norm.strip_prefix("script=")).unwrap_or(&norm);
    let norm = norm.strip_prefix("gc=").or_else(|| norm.strip_prefix("generalcategory=")).unwrap_or(norm);

    let p = lookup_props(ch);
    let res = match norm {
        // Major General Categories
        "l" | "letter" => (gc::LU..=gc::LO).contains(&p.gc),
        "lc" | "casedletter" => matches!(p.gc, gc::LU | gc::LL | gc::LT),
        "m" | "mark" => (gc::MN..=gc::MC).contains(&p.gc),
        "n" | "number" => (gc::ND..=gc::NO).contains(&p.gc),
        "z" | "separator" => (gc::ZS..=gc::ZP).contains(&p.gc),
        "c" | "other" => (gc::CC..=gc::CS).contains(&p.gc) || p.gc == gc::CN,
        "p" | "punctuation" => (gc::PD..=gc::PO).contains(&p.gc) || matches!(p.gc, gc::PI | gc::PF),
        "s" | "symbol" => (gc::SM..=gc::SO).contains(&p.gc),
        // Specific General Categories
        "cn" | "unassigned" => p.gc == gc::CN,
        "lu" | "uppercaseletter" => p.gc == gc::LU,
        "ll" | "lowercaseletter" => p.gc == gc::LL,
        "lt" | "titlecaseletter" => p.gc == gc::LT,
        "lm" | "modifierletter" => p.gc == gc::LM,
        "lo" | "otherletter" => p.gc == gc::LO,
        "mn" | "nonspacingmark" => p.gc == gc::MN,
        "me" | "enclosingmark" => p.gc == gc::ME,
        "mc" | "spacingmark" => p.gc == gc::MC,
        "nd" | "decimalnumber" | "digit" => p.gc == gc::ND,
        "nl" | "letternumber" => p.gc == gc::NL,
        "no" | "othernumber" => p.gc == gc::NO,
        "zs" | "spaceseparator" => p.gc == gc::ZS,
        "zl" | "lineseparator" => p.gc == gc::ZL,
        "zp" | "paragraphseparator" => p.gc == gc::ZP,
        "cc" | "control" => p.gc == gc::CC,
        "cf" | "format" => p.gc == gc::CF,
        "co" | "privateuse" => p.gc == gc::CO,
        "cs" | "surrogate" => p.gc == gc::CS,
        "pd" | "dashpunctuation" => p.gc == gc::PD,
        "ps" | "openpunctuation" => p.gc == gc::PS,
        "pe" | "closepunctuation" => p.gc == gc::PE,
        "pc" | "connectorpunctuation" => p.gc == gc::PC,
        "po" | "otherpunctuation" => p.gc == gc::PO,
        "pi" | "initialpunctuation" => p.gc == gc::PI,
        "pf" | "finalpunctuation" => p.gc == gc::PF,
        "sm" | "mathsymbol" => p.gc == gc::SM,
        "sc" | "currencysymbol" => p.gc == gc::SC,
        "sk" | "modifiersymbol" => p.gc == gc::SK,
        "so" | "othersymbol" => p.gc == gc::SO,
        // Binary properties
        "ascii" => (ch as u32) < 0x80,
        "any" => true,
        "assigned" => p.gc != gc::CN,
        "whitespace" | "wspace" | "space" => p.is_whitespace(),
        "alphabetic" | "alpha" => p.is_alphabetic(),
        "uppercase" | "upper" => p.is_uppercase(),
        "lowercase" | "lower" => p.is_lowercase(),
        "cased" => p.is_cased(),
        "caseignorable" | "ci" => p.is_case_ignorable(),
        "xidstart" | "xids" => p.is_xid_start(),
        "xidcontinue" | "xidc" => p.is_xid_continue(),
        "defaultignorablecodepoint" | "di" => p.is_default_ignorable(),
        "bidimirrored" | "bidim" => p.has(prop_flags::BIDI_MIRRORED),
        "bidicontrol" | "bidic" => p.has(prop_flags::BIDI_CONTROL),
        "joincontrol" | "joinc" => p.has(prop_flags::JOIN_CONTROL),
        "emoji" => p.is_emoji(),
        "emojipresentation" | "epres" => p.has(prop_flags::EMOJI_PRESENTATION),
        "extendedpictographic" | "extpict" => p.is_extended_pictographic(),
        "variationselector" | "vs" => p.has(prop_flags::VARIATION_SELECTOR),
        "math" => p.has(prop_flags::MATH),
        "hexdigit" | "hex" | "xdigit" => p.has(prop_flags::HEX_DIGIT),
        "blank" => p.has(prop_flags::IS_BLANK),
        "graph" => p.has(prop_flags::IS_GRAPH),
        "punct" => p.has(prop_flags::IS_PUNCT),
        "patternwhitespace" | "patws" => is_pattern_white_space(ch),
        "patternsyntax" | "patsyn" => is_pattern_syntax(ch),
        "noncharactercodepoint" | "nchar" => is_noncharacter(ch as u32),
        _ => {
            if let Some(sc_id) = lookup_script_id(norm) {
                p.script == sc_id
            } else {
                return None;
            }
        }
    };
    Some(res)
}

/// Lookup Unicode 18.0 properties by `char` (alias for [`lookup_props`]).
#[inline]
pub fn lookup_char(ch: char) -> &'static Props {
    lookup_props(ch)
}

impl Props {
    /// Terminal / monospace cell width (`0` for combining/format/default-ignorable, `2` for wide/fullwidth/emoji, else `1`).
    #[inline]
    pub const fn cell_width(self) -> u8 {
        if matches!(self.gc, gc::MN | gc::ME | gc::CF)
            || (self.flags & prop_flags::DEFAULT_IGNORABLE) != 0
        {
            return 0;
        }
        let eaw = self.east_asian_width();
        if eaw == 3 || eaw == 5 || (self.flags & prop_flags::EMOJI_PRESENTATION) != 0 {
            2
        } else {
            1
        }
    }
}

/// Lookup Unicode 18.0 properties by raw scalar `u32` codepoint.
#[inline]
pub fn lookup_props_u32(cp: u32) -> &'static Props {
    lookup_props(char::from_u32(cp).unwrap_or('\0'))
}

/// Paired bracket lookup by raw scalar `u32` codepoint (returns `0` when none).
#[inline]
pub fn bidi_paired_bracket_u32(cp: u32) -> u32 {
    char::from_u32(cp)
        .and_then(bidi_paired_bracket)
        .map(|c| c as u32)
        .unwrap_or(0)
}
