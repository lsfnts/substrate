//! Beyond-SOTA 10-bucket differential & property-based fuzzer for `substrate-regex`.
//!
//! Run in release mode for maximum throughput:
//!   cargo test -p substrate-regex --release --test fuzz_sota --offline -- --nocapture

use substrate_regex::bytes as bre;
use substrate_regex::literal::{ExtractKind, LiteralExtractor};
use substrate_regex::{escape, CompileFlags, Regex, RegexBuilder};

// ---------------------------------------------------------------------------
// Deterministic SplitMix64 PRNG (zero dependencies, reproducible failures)
// ---------------------------------------------------------------------------

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn gen_range(&mut self, n: usize) -> usize {
        debug_assert!(n > 0);
        (self.next_u64() as usize) % n
    }

    #[inline]
    fn gen_bool(&mut self, num: usize, den: usize) -> bool {
        self.gen_range(den) < num
    }

    #[inline]
    fn choose<'a, T>(&mut self, slice: &'a [T]) -> &'a T {
        &slice[self.gen_range(slice.len())]
    }
}

// ---------------------------------------------------------------------------
// Structure-aware regex & haystack generators
// ---------------------------------------------------------------------------

const ATOMS: &[&str] = &[
    "a", "b", "c", "k", "s", "K", "S", "0", "9", "_", "-", " ", "foo", "bar", "baz",
    "café", "K", "ſ", "😀", ".", r"\d", r"\D", r"\w", r"\W", r"\s", r"\S",
    "[a-z]", "[A-Z]", "[0-9]", "[abc]", "[^a-z]", "[^0-9]", "[a-f0-9]",
    r"\b", r"\B", "^", "$", r"\A", r"\z", r"\Z",
];

const QUANTIFIERS: &[&str] = &[
    "", "", "", "?", "*", "+", "??", "*?", "+?", "{2}", "{1,3}", "{0,2}", "{2,4}",
];

const TIER2_EXTRAS: &[&str] = &[
    "(?=a)", "(?!b)", "(?<=a)", "(?<!b)", "(?<=foo|foob)", "(?>a+)", "a++", "a*+",
    r"\K", "(a)\\1", "(?<w>[a-z])\\k<w>",
];

fn gen_regex_expr(rng: &mut Rng, depth: usize, allow_tier2: bool) -> String {
    if depth == 0 {
        let atom = if allow_tier2 && rng.gen_bool(1, 6) {
            *rng.choose(TIER2_EXTRAS)
        } else {
            *rng.choose(ATOMS)
        };
        let mut s = atom.to_string();
        // Avoid attaching quantifiers to anchors or lookarounds/backrefs that may reject them
        let is_quantifiable = !matches!(
            atom,
            r"\b" | r"\B" | "^" | "$" | r"\A" | r"\z" | r"\Z"
                | "(?=a)" | "(?!b)" | "(?<=a)" | "(?<!b)" | "(?<=foo|foob)"
                | r"\K" | "a++" | "a*+"
        );
        if is_quantifiable {
            s.push_str(rng.choose(QUANTIFIERS));
        }
        return s;
    }

    match rng.gen_range(6) {
        0 | 1 => {
            // Concatenation
            let len = 1 + rng.gen_range(4);
            let mut out = String::new();
            for _ in 0..len {
                out.push_str(&gen_regex_expr(rng, depth - 1, allow_tier2));
            }
            out
        }
        2 => {
            // Alternation
            let branches = 2 + rng.gen_range(3);
            let mut out = String::from("(?:");
            for i in 0..branches {
                if i > 0 {
                    out.push('|');
                }
                if rng.gen_bool(1, 8) {
                    // Empty branch
                } else {
                    out.push_str(&gen_regex_expr(rng, depth - 1, allow_tier2));
                }
            }
            out.push(')');
            if rng.gen_bool(1, 3) {
                out.push_str(rng.choose(&["?", "*", "+", "{1,2}"]));
            }
            out
        }
        3 => {
            // Capturing group
            let inner = gen_regex_expr(rng, depth - 1, allow_tier2);
            let mut out = format!("({inner})");
            if rng.gen_bool(1, 4) {
                out.push_str(rng.choose(&["?", "*", "+"]));
            }
            out
        }
        4 => {
            // Inline flags
            let flag = *rng.choose(&["(?i)", "(?m)", "(?s)", "(?im)", "(?-i)"]);
            let inner = gen_regex_expr(rng, depth - 1, allow_tier2);
            format!("{flag}{inner}")
        }
        _ => gen_regex_expr(rng, 0, allow_tier2),
    }
}

fn gen_utf8_haystack(rng: &mut Rng, max_len: usize) -> String {
    const POOL: &[&str] = &[
        "a", "b", "c", "k", "s", "K", "S", "0", "1", "5", "9", "_", "-", " ", "\n",
        "foo", "bar", "baz", "1234", "8080", "café", "cafe\u{0301}", "K", "ſ", "ß",
        "😀", "a\u{0301}", "x", "y", "z",
    ];
    let count = rng.gen_range(max_len + 1);
    let mut s = String::new();
    for _ in 0..count {
        s.push_str(rng.choose(POOL));
    }
    s
}

fn gen_raw_bytes_haystack(rng: &mut Rng, max_len: usize) -> Vec<u8> {
    const CHUNKS: &[&[u8]] = &[
        b"a", b"b", b"c", b"k", b"s", b"0", b"5", b"9", b"_", b"-", b" ", b"\n", b"\r", b"\0",
        b"foo", b"bar", b"12345",
        // Latin-1 / invalid UTF-8
        b"\xff", b"\xfe", b"\x80", b"\xc0\xaf", b"\xed\xa0\x80", b"\xe2\x82", b"\xf0\x9f\x98",
        b"caf\xe9", b"\xb0\xb1\xb2\xb3",
        // Valid multibyte UTF-8
        "café".as_bytes(), "K".as_bytes(), "ſ".as_bytes(), "😀".as_bytes(),
    ];
    let count = rng.gen_range(max_len + 1);
    let mut out = Vec::new();
    for _ in 0..count {
        out.extend_from_slice(rng.choose(CHUNKS));
    }
    out
}

fn mutate_pattern(rng: &mut Rng, base: &str) -> String {
    let mut bytes = base.as_bytes().to_vec();
    let ops = 1 + rng.gen_range(4);
    const MUT_CHARS: &[u8] = b"()[]{}*+?|^$.\\ab09-:,!<>=";
    for _ in 0..ops {
        match rng.gen_range(4) {
            0 if !bytes.is_empty() => {
                let idx = rng.gen_range(bytes.len());
                bytes.remove(idx);
            }
            1 => {
                let idx = rng.gen_range(bytes.len() + 1);
                bytes.insert(idx, *rng.choose(MUT_CHARS));
            }
            2 if !bytes.is_empty() => {
                let idx = rng.gen_range(bytes.len());
                bytes[idx] = *rng.choose(MUT_CHARS);
            }
            _ => {
                let extra = *rng.choose(&[
                    "(?", "(?<", "{999999}", "[]", "[^]", "\\p{L}", "\\p{Bogus}", "\\1", "\\k<a>",
                    "(|)", "(((", ")))", "[z-a]", "\\x", "\\u", "\\K",
                ]);
                bytes.extend_from_slice(extra.as_bytes());
            }
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

// ---------------------------------------------------------------------------
// Bucket 1: Parser & Compiler Crash / Panic / Hang Immunity
// ---------------------------------------------------------------------------

#[test]
fn bucket1_parser_compiler_fuzz_no_panic() {
    let mut rng = Rng::new(0xB1_0000_0001);
    let mut compiled = 0usize;
    let mut rejected = 0usize;

    for i in 0..10_000 {
        let base = gen_regex_expr(&mut rng, 1 + (i % 3), true);
        let pat = if i % 2 == 0 {
            mutate_pattern(&mut rng, &base)
        } else {
            base
        };
        let b = RegexBuilder::new(&pat)
            .case_insensitive(rng.gen_bool(1, 3))
            .multi_line(rng.gen_bool(1, 3))
            .dot_matches_new_line(rng.gen_bool(1, 4));
        match b.build() {
            Ok(re) => {
                compiled += 1;
                let _ = re.is_match("abc 1234 foo_bar café\n");
                let _ = re.find("abc 1234 foo_bar café\n");
            }
            Err(_) => rejected += 1,
        }
    }
    assert!(compiled > 1000 && rejected > 500, "compiled={compiled}, rejected={rejected}");
    eprintln!("[Bucket 1] 10,000 grammar+mutated patterns: {compiled} compiled, {rejected} cleanly rejected, 0 panics");
}

// ---------------------------------------------------------------------------
// Bucket 2: Cross-API Differential Oracle (Regex vs bytes::Regex, is_match vs find vs captures)
// ---------------------------------------------------------------------------

#[test]
fn bucket2_cross_api_differential_oracle() {
    let mut rng = Rng::new(0xB2_0000_0002);
    let mut checks = 0usize;
    let mut matches = 0usize;

    for i in 0..4_000 {
        let allow_tier2 = i % 5 == 0;
        let pat = gen_regex_expr(&mut rng, 1 + (i % 2), allow_tier2);
        let ci = rng.gen_bool(1, 3);
        let ml = rng.gen_bool(1, 3);
        let dotall = rng.gen_bool(1, 4);

        let Ok(re_str) = RegexBuilder::new(&pat)
            .case_insensitive(ci)
            .multi_line(ml)
            .dot_matches_new_line(dotall)
            .build()
        else {
            continue;
        };
        let re_bytes = bre::RegexBuilder::new(&pat)
            .case_insensitive(ci)
            .multi_line(ml)
            .dot_matches_new_line(dotall)
            .build()
            .expect("bytes::Regex must compile any pattern accepted by Regex");

        for _ in 0..4 {
            let text = gen_utf8_haystack(&mut rng, 14);
            let raw = text.as_bytes();
            checks += 1;

            let m_str = re_str.is_match(&text);
            let m_bytes = re_bytes.is_match(raw);
            let f_str = re_str.find(&text).map(|m| m.range());
            let f_bytes = re_bytes.find(raw).map(|m| m.range());
            let c_str = re_str.captures(&text).and_then(|c| c.get(0)).map(|m| m.range());
            let c_bytes = re_bytes.captures(raw).and_then(|c| c.get(0)).map(|m| m.range());
            let it_str = re_str.find_iter(&text).next().map(|m| m.range());
            let it_bytes = re_bytes.find_iter(raw).next().map(|m| m.range());

            if m_str {
                matches += 1;
            }

            assert_eq!(
                m_str, m_bytes,
                "is_match mismatch (str vs bytes) for pat={pat:?} ci={ci} ml={ml} dotall={dotall} text={text:?}"
            );
            assert_eq!(
                m_str,
                f_str.is_some(),
                "is_match vs find mismatch for pat={pat:?} ci={ci} ml={ml} dotall={dotall} text={text:?}"
            );
            assert_eq!(
                m_bytes,
                f_bytes.is_some(),
                "bytes is_match vs find mismatch for pat={pat:?} ci={ci} ml={ml} dotall={dotall} text={text:?}"
            );
            assert_eq!(
                f_str, f_bytes,
                "find range mismatch (str vs bytes) for pat={pat:?} ci={ci} ml={ml} dotall={dotall} text={text:?}"
            );
            assert_eq!(
                f_str, c_str,
                "find vs captures(0) mismatch for pat={pat:?} ci={ci} ml={ml} dotall={dotall} text={text:?}"
            );
            assert_eq!(
                f_bytes, c_bytes,
                "bytes find vs captures(0) mismatch for pat={pat:?} ci={ci} ml={ml} dotall={dotall} text={text:?}"
            );
            assert_eq!(
                f_str, it_str,
                "find vs find_iter().next() mismatch for pat={pat:?} text={text:?}"
            );
            assert_eq!(
                f_bytes, it_bytes,
                "bytes find vs find_iter().next() mismatch for pat={pat:?} text={text:?}"
            );
        }
    }
    assert!(checks > 8_000 && matches > 500, "checks={checks}, matches={matches}");
    eprintln!("[Bucket 2] {checks} cross-API differential checks ({matches} matches): 100% agreement");
}

// ---------------------------------------------------------------------------
// Bucket 3: Raw-Bytes & Broken-UTF-8 Torture
// ---------------------------------------------------------------------------

#[test]
fn bucket3_raw_bytes_and_broken_utf8_torture() {
    let mut rng = Rng::new(0xB3_0000_0003);
    let mut checks = 0usize;

    for i in 0..3_000 {
        let pat = gen_regex_expr(&mut rng, 1 + (i % 2), i % 6 == 0);
        let ci = rng.gen_bool(1, 3);
        let ml = rng.gen_bool(1, 3);
        let dotall = rng.gen_bool(1, 3);
        let Ok(re) = bre::RegexBuilder::new(&pat)
            .case_insensitive(ci)
            .multi_line(ml)
            .dot_matches_new_line(dotall)
            .build()
        else {
            continue;
        };

        for _ in 0..4 {
            let hay = gen_raw_bytes_haystack(&mut rng, 16);
            checks += 1;

            let is_m = re.is_match(&hay);
            let first = re.find(&hay);
            assert_eq!(
                is_m,
                first.is_some(),
                "raw-bytes is_match vs find mismatch for pat={pat:?} ci={ci} ml={ml} dotall={dotall} hay={hay:?}"
            );

            // Check find_iter bounds, monotonicity, and finite termination
            let mut prev_end = 0usize;
            let mut prev_empty_at: Option<usize> = None;
            let mut count = 0usize;
            for m in re.find_iter(&hay) {
                assert!(m.start() <= m.end() && m.end() <= hay.len(), "OOB match for pat={pat:?}");
                assert!(m.start() >= prev_end, "overlapping match for pat={pat:?}");
                if m.start() == m.end() {
                    if let Some(pe) = prev_empty_at {
                        assert!(m.start() > pe, "stalled empty match for pat={pat:?}");
                    }
                    prev_empty_at = Some(m.start());
                }
                prev_end = m.end();
                count += 1;
                assert!(count <= hay.len() + 2, "non-terminating find_iter for pat={pat:?}");
            }
        }
    }

    // Explicit invalid-byte semantics checks
    let dot_no_s = bre::Regex::new(".").unwrap();
    assert_eq!(dot_no_s.find(b"\n\xff").unwrap().range(), 1..2);
    let dot_s = bre::RegexBuilder::new(".").dot_matches_new_line(true).build().unwrap();
    assert_eq!(dot_s.find(b"\n\xff").unwrap().range(), 0..1);
    let non_digit = bre::Regex::new(r"\D+").unwrap();
    assert_eq!(non_digit.find(b"123\xff\xfe456").unwrap().range(), 3..5);
    let neg_cls = bre::Regex::new("[^a-z]+").unwrap();
    assert_eq!(neg_cls.find(b"abc\xff\x80def").unwrap().range(), 3..5);

    eprintln!("[Bucket 3] {checks} raw-bytes & broken-UTF-8 checks: 0 invariant violations");
}

// ---------------------------------------------------------------------------
// Bucket 4: LiteralExtractor Zero-False-Negative Soundness Oracle (Trigram Index)
// ---------------------------------------------------------------------------

#[test]
fn bucket4_literal_extractor_zero_false_negative_oracle() {
    let mut rng = Rng::new(0xB4_0000_0004);
    let mut verified_matches = 0usize;
    let mut finite_seqs = 0usize;

    let kinds = [ExtractKind::Prefix, ExtractKind::Suffix, ExtractKind::Inner];

    for i in 0..4_000 {
        let pat = gen_regex_expr(&mut rng, 1 + (i % 2), true);
        let ci = rng.gen_bool(1, 2);
        let ml = rng.gen_bool(1, 3);
        let dotall = rng.gen_bool(1, 4);
        let accent = rng.gen_bool(1, 12);

        let mut flags = CompileFlags::NONE;
        if ci {
            flags = flags.union(CompileFlags::CASELESS);
        }
        if ml {
            flags = flags.union(CompileFlags::MULTILINE);
        }
        if dotall {
            flags = flags.union(CompileFlags::DOTALL);
        }
        if accent {
            flags = flags.union(CompileFlags::ACCENT_INSENSITIVE);
        }

        let Ok(re) = RegexBuilder::new(&pat)
            .case_insensitive(ci)
            .multi_line(ml)
            .dot_matches_new_line(dotall)
            .accent_insensitive(accent)
            .build()
        else {
            continue;
        };

        for &kind in &kinds {
            for &fold_ascii in &[false, true] {
                let mut ext = LiteralExtractor::new();
                ext.kind(kind)
                    .limit_total(64)
                    .limit_class(8)
                    .ascii_case_fold(fold_ascii);
                let Ok(seq) = ext.extract(&pat, flags) else {
                    continue;
                };
                let Some(lits) = seq.literals() else {
                    continue;
                };
                finite_seqs += 1;

                for _ in 0..3 {
                    let text = gen_utf8_haystack(&mut rng, 12);
                    if !re.is_match(&text) {
                        continue;
                    }
                    verified_matches += 1;
                    let hay_bytes: Vec<u8> = if fold_ascii {
                        text.as_bytes().iter().map(|b| b.to_ascii_lowercase()).collect()
                    } else {
                        text.as_bytes().to_vec()
                    };
                    let any_present = lits.iter().any(|lit| contains_subslice(&hay_bytes, lit.as_bytes()));
                    assert!(
                        any_present,
                        "FALSE NEGATIVE in LiteralExtractor!\n  pat={pat:?}\n  flags={flags:?}\n  kind={kind:?}\n  fold_ascii={fold_ascii}\n  text={text:?}\n  extracted={:?}",
                        lits.iter().map(|l| String::from_utf8_lossy(l.as_bytes()).into_owned()).collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    assert!(finite_seqs > 1_000 && verified_matches > 1_000, "finite_seqs={finite_seqs}, verified_matches={verified_matches}");
    eprintln!("[Bucket 4] {finite_seqs} finite LiteralSeqs, {verified_matches} matching haystacks verified: ZERO false negatives");
}

// ---------------------------------------------------------------------------
// Bucket 5: FirstByteRange & FirstByteSet SWAR Alignment & Boundary Torture
// ---------------------------------------------------------------------------

#[test]
fn bucket5_first_byte_range_and_set_alignment_torture() {
    let mut rng = Rng::new(0xB5_0000_0005);
    let range_cases: &[(&str, u8, u8)] = &[
        (r"\b[0-9]{4,6}\b", b'0', b'9'),
        (r"[0-9]+", b'0', b'9'),
        (r"[A-Z]{2,4}", b'A', b'Z'),
        (r"[a-z]{3}", b'a', b'z'),
        (r"[\x00-\x00]", 0x00, 0x00),
        (r"[\x7f-\x7f]", 0x7f, 0x7f),
        (r"[\x01-\x20]", 0x01, 0x20),
        (r"[a-c][0-9]", b'a', b'c'),
        (r"[xyz012]", b'0', b'z'),
    ];

    let mut checks = 0usize;
    for &(pat, lo, hi) in range_cases {
        let re = bre::Regex::new(pat).unwrap();
        assert!(re.analysis().has_simd_prefilter, "expected prefilter for {pat}");

        // Exhaustive alignment (0..24) with adversarial high-bit and off-by-one bytes
        for lead_len in 0..=24 {
            for target_present in [false, true] {
                let mut hay = Vec::with_capacity(lead_len + 32);
                for _ in 0..lead_len {
                    // Pick bytes strictly outside [lo..=hi], including high-bit aliases (lo | 0x80)
                    let adv = match rng.gen_range(5) {
                        0 => lo.wrapping_sub(1),
                        1 => hi.wrapping_add(1),
                        2 => lo | 0x80,
                        3 => hi | 0x80,
                        _ => 0xFF,
                    };
                    if adv < lo || adv > hi {
                        hay.push(adv);
                    } else {
                        hay.push(0xFF);
                    }
                }
                if target_present {
                    if pat == r"\b[0-9]{4,6}\b" {
                        hay.extend_from_slice(b" 48291 ");
                    } else if pat == r"[a-c][0-9]" {
                        hay.extend_from_slice(b"b7");
                    } else if pat == r"[xyz012]" {
                        hay.push(b'y');
                    } else {
                        for _ in 0..4 {
                            hay.push(lo);
                        }
                    }
                }
                for _ in 0..16 {
                    hay.push(0x80 | lo);
                }

                checks += 1;
                let got_is_match = re.is_match(&hay);
                let got_find = re.find(&hay);
                assert_eq!(
                    got_is_match,
                    got_find.is_some(),
                    "SWAR prefilter mismatch for pat={pat} lead_len={lead_len} hay={hay:?}"
                );
                if target_present {
                    assert!(
                        got_is_match,
                        "SWAR prefilter missed target for pat={pat} lead_len={lead_len} hay={hay:?}"
                    );
                }
            }
        }
    }
    eprintln!("[Bucket 5] {checks} SWAR FirstByteRange/FirstByteSet alignment & high-bit checks: 100% exact");
}

// ---------------------------------------------------------------------------
// Bucket 6: Empty-Match, Zero-Width Assertion & Iterator Progress Invariants
// ---------------------------------------------------------------------------

#[test]
fn bucket6_empty_match_and_iterator_progress() {
    let patterns = [
        "",
        "a*",
        "a?",
        r"\b",
        r"\B",
        "^",
        "$",
        "(?m)^",
        "(?m)$",
        "(?:a|)*",
        "(?=a)",
        "(?!a)",
        "(?<=a)",
        r"a?\K",
    ];
    let utf8_haystacks = [
        "",
        "a",
        "aaa",
        "ab\ncd",
        "café 😀 a\u{0301}",
        "👨‍👩‍👧‍👦",
    ];
    let raw_haystacks: &[&[u8]] = &[
        b"",
        b"\xff",
        b"\xff\xfe\x80",
        b"a\xffa\n\xfe",
        b"\xc3",
        b"\xf0\x9f",
    ];

    let mut checks = 0usize;
    for pat in patterns {
        let re = Regex::new(pat).unwrap();
        for hay in utf8_haystacks {
            checks += 1;
            let iter_ranges: Vec<_> = re.find_iter(hay).map(|m| m.range()).collect();
            let all_ranges: Vec<_> = re.find_all(hay).into_iter().map(|m| m.range()).collect();
            assert_eq!(iter_ranges, all_ranges, "find_iter != find_all for pat={pat:?} hay={hay:?}");
            assert!(iter_ranges.len() <= hay.len() + 2);
            for r in &iter_ranges {
                assert!(hay.is_char_boundary(r.start), "non-char-boundary start for pat={pat:?}");
                assert!(hay.is_char_boundary(r.end), "non-char-boundary end for pat={pat:?}");
            }
            let cap_ranges: Vec<_> = re
                .captures_iter(hay)
                .map(|c| c.get(0).unwrap().range())
                .collect();
            assert_eq!(iter_ranges, cap_ranges, "captures_iter != find_iter for pat={pat:?} hay={hay:?}");
        }

        let bre = bre::Regex::new(pat).unwrap();
        for hay in raw_haystacks {
            checks += 1;
            let iter_ranges: Vec<_> = bre.find_iter(hay).map(|m| m.range()).collect();
            assert!(iter_ranges.len() <= hay.len() + 2);
            for r in &iter_ranges {
                assert!(r.start <= r.end && r.end <= hay.len());
            }
        }
    }
    eprintln!("[Bucket 6] {checks} empty-match & zero-width iterator progress checks: 100% sound");
}

// ---------------------------------------------------------------------------
// Bucket 7: escape() Round-Trip Exact-Match Oracle
// ---------------------------------------------------------------------------

#[test]
fn bucket7_escape_round_trip_oracle() {
    let mut rng = Rng::new(0xB7_0000_0007);
    const POOL: &[&str] = &[
        "\\", ".", "+", "*", "?", "(", ")", "|", "[", "]", "{", "}", "^", "$", "#", "&", "-", "~",
        "a", "Z", "0", "\n", "\r", "\t", "\0", "café", "K", "ſ", "😀", "a\u{0301}",
    ];

    for _ in 0..5_000 {
        let len = rng.gen_range(24);
        let mut s = String::new();
        for _ in 0..len {
            s.push_str(rng.choose(POOL));
        }
        let escaped = escape(&s);
        let re = Regex::new(&escaped).unwrap_or_else(|e| panic!("escape failed to compile for {s:?} -> {escaped:?}: {e}"));
        let m = re.find(&s).unwrap_or_else(|| panic!("escaped regex did not match {s:?}"));
        assert_eq!(m.range(), 0..s.len(), "escaped regex range mismatch for {s:?}");

        let bre = bre::Regex::new(&escaped).unwrap();
        let bm = bre.find(s.as_bytes()).unwrap();
        assert_eq!(bm.range(), 0..s.len());
    }
    eprintln!("[Bucket 7] 5,000 escape() round-trip checks: 100% exact");
}

// ---------------------------------------------------------------------------
// Bucket 8: ReDoS / Linear-Time & Step-Limit Immunity Torture
// ---------------------------------------------------------------------------

#[test]
fn bucket8_redos_linear_time_and_step_limit_immunity() {
    let linear_evil = [
        "(a+)+b",
        "^([a-zA-Z]+)*$",
        "(a|aa)+b",
        "(a+)*a+b",
        "(a|a?)+b",
        "((a+)+)+b",
    ];
    let mut payload = "a".repeat(500);
    payload.push('!');
    let start = std::time::Instant::now();
    for pat in linear_evil {
        let re = Regex::new(pat).unwrap();
        assert!(re.analysis().is_linear_time, "expected linear-time for {pat}");
        assert!(!re.is_match(&payload), "unexpected match for {pat}");
        assert!(re.find(&payload).is_none(), "unexpected find for {pat}");
    }
    let elapsed = start.elapsed();
    assert!(elapsed.as_millis() < 500, "linear-time ReDoS took too long: {elapsed:?}");

    // Tier-2 backtracker step-limit safety (must not hang)
    let tier2_evil = [
        r"(a+)\1+b",
        r"(?=(a+)+)b",
        r"(a+)+(?=\!)",
    ];
    let start2 = std::time::Instant::now();
    for pat in tier2_evil {
        let re = Regex::new(pat).unwrap();
        let _ = re.is_match(&payload);
    }
    let elapsed2 = start2.elapsed();
    assert!(elapsed2.as_millis() < 2_000, "Tier-2 step limit took too long: {elapsed2:?}");
    eprintln!("[Bucket 8] ReDoS linear-time ({elapsed:?}) + Tier-2 step-limit ({elapsed2:?}): immune");
}

// ---------------------------------------------------------------------------
// Bucket 9: Unicode 18 Semantic Modes & Case-Folding Edge Cases
// ---------------------------------------------------------------------------

#[test]
fn bucket9_unicode18_semantic_and_case_folding_edge_cases() {
    // Kelvin sign (U+212A) and Latin small letter long s (U+017F)
    let re_k = RegexBuilder::new("kelvin").case_insensitive(true).build().unwrap();
    assert!(re_k.is_match("Kelvin"));
    assert!(re_k.find("Kelvin").is_some());
    assert!(re_k.is_match("KELVIN"));

    let re_s = RegexBuilder::new("status").case_insensitive(true).build().unwrap();
    assert!(re_s.is_match("ſtaTuſ"));
    assert!(re_s.find("ſtaTuſ").is_some());

    // Raw bytes parity for Kelvin & long-s
    let bre_s = bre::RegexBuilder::new("status").case_insensitive(true).build().unwrap();
    assert!(bre_s.is_match("ſtaTuſ".as_bytes()));
    assert!(bre_s.find("ſtaTuſ".as_bytes()).is_some());

    // Random fuzzing across semantic modes
    let mut rng = Rng::new(0xB9_0000_0009);
    let words = ["cafe", "café", "paypal", "status", "kelvin", "naïve", "résumé"];
    let hays = [
        "Café",
        "cafe\u{0301}",
        "p\u{0430}ypal",
        "ſtaTuſ",
        "KELVIN",
        "naive",
        "re\u{0301}sume\u{0301}",
        "👨‍👩‍👧‍👦 café K ſ",
    ];
    let mut checks = 0usize;
    for &w in &words {
        for mode in 0..3 {
            let b = match mode {
                0 => RegexBuilder::new(w).accent_insensitive(true),
                1 => RegexBuilder::new(w).confusable_aware(true),
                _ => RegexBuilder::new(w).canonical_equivalent(true),
            };
            let re = b.build().unwrap();
            for _ in 0..20 {
                let hay = format!("{} {} {}", rng.choose(&hays), rng.choose(&hays), rng.choose(&hays));
                checks += 1;
                let im = re.is_match(&hay);
                let f = re.find(&hay);
                assert_eq!(im, f.is_some(), "semantic mode {mode} is_match vs find mismatch for {w:?} on {hay:?}");
                if let Some(m) = f {
                    assert!(hay.is_char_boundary(m.start()) && hay.is_char_boundary(m.end()));
                }
            }
        }
    }
    eprintln!("[Bucket 9] {checks} Unicode 18 semantic & case-folding edge checks: 100% consistent");
}

// ---------------------------------------------------------------------------
// Bucket 10: Substitution & Capture Group Consistency
// ---------------------------------------------------------------------------

#[test]
fn bucket10_substitution_and_capture_consistency() {
    let mut rng = Rng::new(0xBA_0000_000A);
    let templates = ["$0", "$&", "[$1]", "${1}_$$", "X$0Y$1Z", ""];
    let mut checks = 0usize;

    for i in 0..2_000 {
        let pat = format!(
            "({})({})",
            gen_regex_expr(&mut rng, i % 2, false),
            gen_regex_expr(&mut rng, i % 2, false)
        );
        let Ok(re) = Regex::new(&pat) else {
            continue;
        };
        let text = gen_utf8_haystack(&mut rng, 10);
        let tpl = *rng.choose(&templates);
        checks += 1;

        if let Some(caps) = re.captures(&text) {
            let m0 = caps.get(0).unwrap();
            assert!(m0.start() <= m0.end() && m0.end() <= text.len());
            for g in 1..caps.len() {
                if let Some(mg) = caps.get(g) {
                    assert!(mg.start() <= mg.end() && mg.end() <= text.len());
                    assert!(text.is_char_boundary(mg.start()) && text.is_char_boundary(mg.end()));
                }
            }
        }

        let _ = re.replace(&text, tpl);
        let _ = re.replace_all(&text, tpl);
    }
    eprintln!("[Bucket 10] {checks} substitution & capture group checks: 0 panics, 100% valid bounds");
}
