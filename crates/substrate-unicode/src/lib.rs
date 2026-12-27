//! 100% pure Rust, zero-dependency Unicode 18.0 engine with cascading multi-ISA SIMD
//! (`AVX-512BW -> AVX2 -> SSE4.2 -> NEON -> Scalar`).
//!
//! Migrated from `substrate::text` into standalone pure Rust:
//! - 380.8 KiB immutable `.rodata` Unicode 18.0 UCD tables covering all 1,114,112 codepoints
//! - O(1) 2-load BMP / 3-load Astral property lookups (`lookup_props`)
//! - UAX #15 normalization (`NFC`, `NFD`, `NFKC`, `NFKD`) with SIMD quick-check
//! - Full & locale-aware Unicode 18.0 case mapping and case folding
//! - UAX #29 (grapheme, word, sentence) and UAX #14 (line) segmentation
//! - UTS #39 confusable skeleton / spoof detection and UTR #36 security auditing

#[forbid(unsafe_code)]
pub mod bidi;
#[forbid(unsafe_code)]
pub mod case;
#[forbid(unsafe_code)]
pub mod norm;
#[forbid(unsafe_code)]
pub mod props;
#[forbid(unsafe_code)]
pub mod security;
#[forbid(unsafe_code)]
pub mod segment;
pub mod simd;
#[forbid(unsafe_code)]
pub mod ucd_data;

pub use bidi::{BaseDirection, BidiResult, BidiRun, resolve_paragraph};
pub use case::{
    CaseLocale, accent_fold_with_cp_map, append_fold_char, compare_casefold,
    find_accent_insensitive, fold_case, fold_case_simple, natural_compare, to_lower,
    to_lower_simple, to_title, to_title_simple, to_upper, to_upper_simple,
};
pub use norm::{NormForm, is_normalized, normalize};
pub use props::{
    PairedBracketType, QuickCheck, ScriptUsage, bidi_mirror, bidi_paired_bracket, compose_pair,
    gc, gcb, incb, is_noncharacter, is_pattern_syntax, is_pattern_white_space, lb, lookup_char,
    lookup_props, lookup_props_u32, lookup_script_id, matches_unicode_property, prop_flags, sb,
    script_extensions, script_usage, ucd_rodata_bytes, wb,
};
pub use security::{
    CodeSecurityFinding, SecurityAuditOptions, SecurityAuditResult, SecurityFinding,
    SecurityIssueKind, SecurityRiskKind, SecuritySeverity, are_confusable, audit_security,
    confusable_skeleton, escape_unsafe, sanitize_for_display, scan_code_security,
};
pub use segment::{
    BreakKind, LineBreak, display_width, grapheme_breaks, grapheme_count, grapheme_reverse,
    is_identifier_continue, is_identifier_start, line_breaks, next_grapheme_boundary,
    prev_grapheme_boundary, sentence_breaks, word_breaks,
};
pub use simd::{
    SimdTier, active_simd_isa, active_simd_name, active_tier, find_any_byte2, find_any_byte3,
    find_any_byte_nibble, find_any_pair2, find_byte, find_byte_ci, find_newline, find_subslice,
    is_ascii, is_ascii_u32, to_lower_ascii, to_upper_ascii, validate_utf8,
};
pub use ucd_data::Props;

#[cfg(test)]
mod tests {
    use std::cmp::Ordering;
    use super::*;

    #[test]
    fn introspection_and_simd_ascii_utf8() {
        assert!(!active_simd_isa().is_empty());
        assert!(ucd_rodata_bytes() > 300_000);
        assert!(is_ascii(b"Hello, 100% pure Rust cascading SIMD world! 0123456789"));
        assert!(!is_ascii("café".as_bytes()));
        assert!(validate_utf8("Hello 🌍 café".as_bytes()));
        assert!(!validate_utf8(&[0xFF, 0xFE, 0x80]));
        assert_eq!(find_byte(b"abcdefghijklmnopqrstuvwxyz0123456789", b'z'), Some(25));
        assert_eq!(find_byte_ci(b"abcdefghijklmnopqrstuvwxyz0123456789", b'Z'), Some(25));
    }

    #[test]
    fn unicode18_props_and_composition() {
        let a = lookup_props('A');
        assert!(a.is_uppercase());
        assert!(a.is_alphabetic());
        assert!(a.is_xid_start());
        assert!(!a.is_whitespace());

        assert!(lookup_props(' ').is_whitespace());
        assert_eq!(bidi_mirror('('), ')');
        assert_eq!(bidi_paired_bracket('['), Some(']'));
        assert_eq!(compose_pair('e', '\u{0301}'), Some('é'));
        assert_eq!(matches_unicode_property("Greek", 'Ω'), Some(true));
        assert_eq!(matches_unicode_property("Lu", 'A'), Some(true));
    }

    #[test]
    fn normalization_nfc_nfd_nfkc_nfkd() {
        let decomposed = "cafe\u{0301}";
        let composed = "café";
        assert!(!is_normalized(decomposed, NormForm::Nfc));
        assert!(is_normalized(composed, NormForm::Nfc));
        assert_eq!(normalize(decomposed, NormForm::Nfc), composed);
        assert_eq!(normalize(composed, NormForm::Nfd), decomposed);
        assert_eq!(normalize("ﬁ", NormForm::Nfkc), "fi");
        assert_eq!(normalize("②", NormForm::Nfkd), "2");
    }

    #[test]
    fn case_mapping_and_locales() {
        assert_eq!(to_upper("straße", CaseLocale::Default), "STRASSE");
        assert_eq!(to_lower("İSTANBUL", CaseLocale::Turkish), "istanbul");
        assert_eq!(to_upper("istanbul", CaseLocale::Turkish), "İSTANBUL");
        assert_eq!(to_lower("ΟΔΥΣΣΕΥΣ", CaseLocale::Greek), "οδυσσευς");
        assert_eq!(fold_case("Straße", false), "strasse");
        assert_eq!(compare_casefold("STRASSE", "straße", false), Ordering::Equal);
        assert_eq!(natural_compare("file2.rs", "file10.rs", true, true), Ordering::Less);
        assert_eq!(find_accent_insensitive("Welcome to Café", "cafe"), Some(11));
    }

    #[test]
    fn segmentation_and_graphemes() {
        let family = "👨‍👩‍👧‍👦";
        assert_eq!(grapheme_count(family), 1);
        assert_eq!(grapheme_count("e\u{0301}a"), 2);
        assert_eq!(grapheme_reverse("aé👨‍👩‍👧‍👦"), "👨‍👩‍👧‍👦éa");
        assert_eq!(grapheme_breaks("e\u{0301}x"), vec![0, 3, 4]);
        assert!(word_breaks("hello, world!").len() >= 4);
        assert!(sentence_breaks("Hello world. Next sentence!").len() >= 3);
        assert!(line_breaks("hello\nworld").iter().any(|b| b.kind == BreakKind::Mandatory));
        assert!(display_width("日本") >= 4);
    }

    #[test]
    fn uts39_confusables_and_security_audit() {
        assert!(are_confusable("paypal", "p\u{0430}ypal"));
        assert_eq!(confusable_skeleton("paypal"), confusable_skeleton("p\u{0430}ypal"));

        let opts = SecurityAuditOptions::default();
        assert!(audit_security(b"clean_ascii_identifier", &opts).is_safe());

        let trojan = "user\u{202E}nimda";
        let audit = audit_security(trojan.as_bytes(), &opts);
        assert!(!audit.is_safe());
        assert!(audit.findings.iter().any(|f| f.kind == SecurityRiskKind::BidiSpoofing));

        let escaped = escape_unsafe(trojan.as_bytes(), &opts);
        assert!(escaped.contains("\\u{202E}"));

        let sanitized = sanitize_for_display(trojan.as_bytes());
        assert!(sanitized.ends_with('\u{202C}'));
    }
}
