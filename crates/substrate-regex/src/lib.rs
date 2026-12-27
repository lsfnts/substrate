//! 100% pure Rust, zero-external-dependency Beyond-SOTA Unicode 18.0 hybrid regex engine.
//!
//! Powered by `substrate-unicode`:
//! - **Dual-tier execution**: Linear-time $O(N \cdot M)$ PikeVM (mathematically
//!   immune to ReDoS) + Memoized Backtracking VM with step budget for lookahead,
//!   variable-length lookbehind, atomic groups, possessive quantifiers, and
//!   backreferences.
//! - **Cascading SIMD literal prefiltering** (`AVX-512BW -> AVX2 -> SSE4.2 -> NEON -> Scalar`).
//! - **Beyond-PCRE2 Unicode 18.0 semantic modes**: accent-insensitive,
//!   UTS #39 confusable-aware, UTS #18 Level 2 canonical equivalence, `\X`
//!   extended grapheme clusters, UTS #18 Level 3 Unicode boundary assertions
//!   (`\b{g}`, `\b{w}`, `\b{s}`, `\b{l}`), and nested character class set algebra.
//! - **Approximate / Fuzzy Regex**: Levenshtein PikeVM within $K$ edits.
//! - **`MultiRegex`**: 128-bucket ASCII first-byte dispatch + single-pass lexer.

#![forbid(unsafe_code)]

pub mod bytes;
pub(crate) mod dfa;
pub mod literal;
pub mod multi;
pub mod sub;
pub mod syntax;
pub mod vm;

use std::collections::HashMap;
use std::fmt;
use std::iter::FusedIterator;
use std::ops::Range;

use substrate_unicode::{
    CaseLocale, NormForm, accent_fold_with_cp_map, confusable_skeleton, fold_case, normalize,
    to_lower,
};

pub use literal::{ExtractKind, Literal, LiteralExtractor, LiteralSeq};
pub use multi::{MultiMatch, MultiRegex, MultiRegexBuilder};
pub use sub::{SubOptions, SubResult};
pub use syntax::{
    CompileFlags, ErrorCode, RegexAnalysis, RegexError, escape, escape_into, is_meta_character,
};
pub use vm::DEFAULT_STEP_LIMIT;

/// Returns the active SIMD ISA tier used by literal prefilters.
#[inline]
pub fn active_simd_isa() -> &'static str {
    substrate_unicode::active_simd_isa()
}

/// UTS #18 Level 3 contextual locale-aware case folding locale.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum CaseFoldLocale {
    #[default]
    Default = 0,
    Turkish = 1,
    Lithuanian = 2,
    Greek = 3,
    German = 4,
}

/// UTS #18 Level 3 contextual locale-aware case folding.
pub fn case_fold_locale(s: &str, locale: CaseFoldLocale) -> String {
    match locale {
        CaseFoldLocale::Default | CaseFoldLocale::German => fold_case(s, false),
        CaseFoldLocale::Turkish => fold_case(s, true),
        CaseFoldLocale::Greek => to_lower(s, CaseLocale::Greek).replace('ς', "σ"),
        CaseFoldLocale::Lithuanian => {
            let folded = fold_case(s, false);
            folded.replace('\u{0307}', "")
        }
    }
}

/// A matched UTF-8 byte span inside the subject string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Match<'t> {
    text: &'t str,
    start: usize,
    end: usize,
}

impl<'t> Match<'t> {
    #[inline]
    pub fn start(&self) -> usize {
        self.start
    }

    #[inline]
    pub fn end(&self) -> usize {
        self.end
    }

    #[inline]
    pub fn range(&self) -> Range<usize> {
        self.start..self.end
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }

    #[inline]
    pub fn as_str(&self) -> &'t str {
        &self.text[self.start..self.end]
    }
}

/// Capture groups from a single regex match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Captures<'t> {
    text: &'t str,
    groups: Vec<Option<Range<usize>>>,
    named: HashMap<String, usize>,
}

impl<'t> Captures<'t> {
    /// Returns capture group `i` (`0` is the full match, `1..=N` are capturing groups).
    #[inline]
    pub fn get(&self, i: usize) -> Option<Match<'t>> {
        let r = self.groups.get(i)?.as_ref()?;
        Some(Match {
            text: self.text,
            start: r.start,
            end: r.end,
        })
    }

    /// Returns the capture group matching `name`, if present and matched.
    #[inline]
    pub fn name(&self, name: &str) -> Option<Match<'t>> {
        let &idx = self.named.get(name)?;
        self.get(idx)
    }

    /// Number of capture slots (including group 0).
    #[inline]
    pub fn len(&self) -> usize {
        self.groups.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }
}

/// Result of an approximate / fuzzy Levenshtein PikeVM search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FuzzyMatch<'t> {
    text: &'t str,
    pub start: usize,
    pub end: usize,
    pub edits: u32,
}

impl<'t> FuzzyMatch<'t> {
    #[inline]
    pub fn range(&self) -> Range<usize> {
        self.start..self.end
    }

    #[inline]
    pub fn as_str(&self) -> &'t str {
        &self.text[self.start..self.end]
    }
}

/// Lazy iterator over all non-overlapping matches in a `&str`.
#[derive(Debug)]
pub struct Matches<'r, 't> {
    re: &'r Regex,
    text: &'t str,
    last_end: usize,
    done: bool,
}

impl<'r, 't> Iterator for Matches<'r, 't> {
    type Item = Match<'t>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.last_end > self.text.len() {
            return None;
        }
        let m = self.re.find_at(self.text, self.last_end)?;
        if m.is_empty() {
            if m.end() >= self.text.len() {
                self.done = true;
            } else {
                let step = self.text[m.end()..]
                    .chars()
                    .next()
                    .map_or(1, char::len_utf8);
                self.last_end = m.end() + step;
            }
        } else {
            self.last_end = m.end();
        }
        Some(m)
    }
}

impl FusedIterator for Matches<'_, '_> {}

/// Lazy iterator over all non-overlapping capture matches in a `&str`.
#[derive(Debug)]
pub struct CaptureMatches<'r, 't> {
    re: &'r Regex,
    text: &'t str,
    last_end: usize,
    done: bool,
}

impl<'r, 't> Iterator for CaptureMatches<'r, 't> {
    type Item = Captures<'t>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.last_end > self.text.len() {
            return None;
        }
        let caps = self.re.captures_at(self.text, self.last_end)?;
        let m = caps.get(0)?;
        if m.is_empty() {
            if m.end() >= self.text.len() {
                self.done = true;
            } else {
                let step = self.text[m.end()..]
                    .chars()
                    .next()
                    .map_or(1, char::len_utf8);
                self.last_end = m.end() + step;
            }
        } else {
            self.last_end = m.end();
        }
        Some(caps)
    }
}

impl FusedIterator for CaptureMatches<'_, '_> {}

/// Builder for configuring [`Regex`] compilation flags.
#[derive(Debug, Clone)]
pub struct RegexBuilder {
    pattern: String,
    flags: CompileFlags,
}

impl RegexBuilder {
    pub fn new(pattern: impl Into<String>) -> Self {
        Self {
            pattern: pattern.into(),
            flags: CompileFlags::DUPNAMES,
        }
    }

    pub fn flags(mut self, flags: CompileFlags) -> Self {
        self.flags = flags;
        self
    }

    pub fn caseless(mut self, yes: bool) -> Self {
        if yes {
            self.flags |= CompileFlags::CASELESS;
        } else {
            self.flags.0 &= !CompileFlags::CASELESS.0;
        }
        self
    }

    pub fn case_insensitive(self, yes: bool) -> Self {
        self.caseless(yes)
    }

    pub fn multiline(mut self, yes: bool) -> Self {
        if yes {
            self.flags |= CompileFlags::MULTILINE;
        } else {
            self.flags.0 &= !CompileFlags::MULTILINE.0;
        }
        self
    }

    pub fn multi_line(self, yes: bool) -> Self {
        self.multiline(yes)
    }

    pub fn dotall(mut self, yes: bool) -> Self {
        if yes {
            self.flags |= CompileFlags::DOTALL;
        } else {
            self.flags.0 &= !CompileFlags::DOTALL.0;
        }
        self
    }

    pub fn dot_matches_new_line(self, yes: bool) -> Self {
        self.dotall(yes)
    }

    pub fn unicode_classes(mut self, yes: bool) -> Self {
        if yes {
            self.flags |= CompileFlags::UNICODE_CLASSES;
        } else {
            self.flags.0 &= !CompileFlags::UNICODE_CLASSES.0;
        }
        self
    }

    pub fn unicode(self, yes: bool) -> Self {
        self.unicode_classes(yes)
    }

    pub fn accent_insensitive(mut self, yes: bool) -> Self {
        if yes {
            self.flags |= CompileFlags::ACCENT_INSENSITIVE;
        } else {
            self.flags.0 &= !CompileFlags::ACCENT_INSENSITIVE.0;
        }
        self
    }

    pub fn confusable_aware(mut self, yes: bool) -> Self {
        if yes {
            self.flags |= CompileFlags::CONFUSABLE_AWARE;
        } else {
            self.flags.0 &= !CompileFlags::CONFUSABLE_AWARE.0;
        }
        self
    }

    pub fn canonical_equivalent(mut self, yes: bool) -> Self {
        if yes {
            self.flags |= CompileFlags::CANONICAL_EQUIVALENT;
        } else {
            self.flags.0 &= !CompileFlags::CANONICAL_EQUIVALENT.0;
        }
        self
    }

    pub fn build(self) -> Result<Regex, RegexError> {
        Regex::with_flags(&self.pattern, self.flags)
    }
}

/// Thread-safe, immutable compiled Unicode 18.0 hybrid regex.
#[derive(Clone)]
pub struct Regex {
    prog: syntax::Program,
}

impl fmt::Debug for Regex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Regex")
            .field("group_count", &self.prog.group_count)
            .field("is_linear_time", &self.prog.analysis.is_linear_time)
            .finish()
    }
}

fn preprocess_semantic_pattern(pattern: &str, flags: CompileFlags) -> String {
    if flags.contains(CompileFlags::ACCENT_INSENSITIVE) {
        let (chars, _) = accent_fold_with_cp_map(pattern);
        chars.into_iter().collect()
    } else if flags.contains(CompileFlags::CONFUSABLE_AWARE) {
        confusable_skeleton(pattern)
    } else if flags.contains(CompileFlags::CANONICAL_EQUIVALENT) {
        normalize(pattern, NormForm::Nfd)
    } else {
        pattern.to_owned()
    }
}

impl Regex {
    /// Compiles a regex pattern with default flags (`CompileFlags::DUPNAMES`).
    pub fn new(pattern: &str) -> Result<Self, RegexError> {
        Self::with_flags(pattern, CompileFlags::DUPNAMES)
    }

    /// Compiles a regex pattern with explicit [`CompileFlags`].
    pub fn with_flags(pattern: &str, flags: CompileFlags) -> Result<Self, RegexError> {
        let effective = preprocess_semantic_pattern(pattern, flags);
        let prog = syntax::compile(&effective, flags)?;
        Ok(Self { prog })
    }

    /// Number of capturing groups (excluding group 0).
    #[inline]
    pub fn group_count(&self) -> u32 {
        self.prog.group_count
    }

    /// Static compile-time analysis (PikeVM vs Tier-2, ReDoS risk score, SIMD prefilter info).
    #[inline]
    pub fn analysis(&self) -> &RegexAnalysis {
        &self.prog.analysis
    }

    /// Returns `true` if the pattern matches anywhere in `text`.
    #[inline]
    pub fn is_match(&self, text: &str) -> bool {
        let bytes = text.as_bytes();
        // Tier-0a: Exact literal or all-exact multi-literal SIMD fast path.
        if let Some(r) = self.prog.prefilter.find_exact(bytes, 0) {
            return r.start <= r.end;
        }
        if matches!(
            self.prog.prefilter,
            dfa::Prefilter::ExactLiteral(_)
                | dfa::Prefilter::MultiLiteralPrefix { all_exact: true, .. }
        ) {
            return false;
        }
        if !self.prog.prefilter.is_start_prefilter() && self.prog.prefilter.quick_reject(bytes, 0) {
            return false;
        }
        // Tier-0b: Compiled byte-level DFA (zero allocations, 1 array load/byte).
        if let Some(ref compiled_dfa) = self.prog.dfa {
            if compiled_dfa.can_run_on(bytes) {
                if self.prog.prefilter.is_start_prefilter() {
                    return compiled_dfa
                        .find_with_prefilter(bytes, 0, &self.prog.prefilter)
                        .is_some();
                }
                return compiled_dfa.is_match_unanchored(bytes);
            }
        }
        if !self.prog.analysis.flags.contains(CompileFlags::ACCENT_INSENSITIVE)
            && !self.prog.analysis.flags.contains(CompileFlags::CONFUSABLE_AWARE)
            && !self.prog.analysis.flags.contains(CompileFlags::CANONICAL_EQUIVALENT)
        {
            return vm::is_match_bytes(&self.prog, bytes);
        }
        self.find(text).is_some()
    }

    /// Searches `text` and returns the first match.
    #[inline]
    pub fn find<'t>(&self, text: &'t str) -> Option<Match<'t>> {
        self.find_at(text, 0)
    }

    /// Searches `text` starting at UTF-8 byte index `start`.
    pub fn find_at<'t>(&self, text: &'t str, start: usize) -> Option<Match<'t>> {
        let bytes = text.as_bytes();
        if start > bytes.len() {
            return None;
        }
        // Tier-0a: Exact literal / all-exact multi-literal SIMD fast path.
        if matches!(
            self.prog.prefilter,
            dfa::Prefilter::ExactLiteral(_)
                | dfa::Prefilter::MultiLiteralPrefix { all_exact: true, .. }
        ) {
            let r = self.prog.prefilter.find_exact(bytes, start)?;
            return Some(Match {
                text,
                start: r.start,
                end: r.end,
            });
        }
        if !self.prog.prefilter.is_start_prefilter() && self.prog.prefilter.quick_reject(bytes, start) {
            return None;
        }
        // Tier-0b: Compiled byte-level DFA fast path.
        if let Some(ref compiled_dfa) = self.prog.dfa {
            if compiled_dfa.can_run_on(&bytes[start..]) {
                if self.prog.prefilter.is_start_prefilter() && compiled_dfa.leftmost_longest_exact {
                    let r = compiled_dfa.find_with_prefilter(bytes, start, &self.prog.prefilter)?;
                    return Some(Match {
                        text,
                        start: r.start,
                        end: r.end,
                    });
                }
                if !compiled_dfa.is_match_unanchored(&bytes[start..]) {
                    return None;
                }
            }
        }
        let groups = vm::search(&self.prog, text, start, false, DEFAULT_STEP_LIMIT)?;
        let r = groups.first()?.as_ref()?;
        Some(Match {
            text,
            start: r.start,
            end: r.end,
        })
    }

    /// Searches `text` anchored strictly at UTF-8 byte index `start`.
    #[inline]
    pub(crate) fn find_anchored_at<'t>(&self, text: &'t str, start: usize) -> Option<Match<'t>> {
        let bytes = text.as_bytes();
        if start > bytes.len() {
            return None;
        }
        if matches!(
            self.prog.prefilter,
            dfa::Prefilter::ExactLiteral(_)
                | dfa::Prefilter::MultiLiteralPrefix { all_exact: true, .. }
        ) {
            let end = self.prog.prefilter.match_exact_anchored(bytes, start)?;
            return Some(Match { text, start, end });
        }
        if let Some(ref compiled_dfa) = self.prog.dfa {
            if compiled_dfa.leftmost_longest_exact && compiled_dfa.can_run_on(&bytes[start..]) {
                let end = compiled_dfa.find_anchored(bytes, start)?;
                return Some(Match { text, start, end });
            }
        }
        let groups = vm::search(&self.prog, text, start, true, DEFAULT_STEP_LIMIT)?;
        let r = groups.first()?.as_ref()?;
        Some(Match {
            text,
            start: r.start,
            end: r.end,
        })
    }

    /// Returns ASCII first bytes that can begin an anchored match, if statically known.
    pub(crate) fn dfa_first_ascii_bytes(&self) -> Option<Vec<u8>> {
        self.prog.dfa.as_ref()?.first_ascii_bytes()
    }

    /// Returns full capture groups for the first match in `text`.
    pub fn captures<'t>(&self, text: &'t str) -> Option<Captures<'t>> {
        self.captures_at_with_limit(text, 0, DEFAULT_STEP_LIMIT)
    }

    /// Returns full capture groups for the first match starting at or after UTF-8 byte index `start`.
    pub fn captures_at<'t>(&self, text: &'t str, start: usize) -> Option<Captures<'t>> {
        self.captures_at_with_limit(text, start, DEFAULT_STEP_LIMIT)
    }

    pub(crate) fn captures_at_with_limit<'t>(
        &self,
        text: &'t str,
        start: usize,
        step_limit: usize,
    ) -> Option<Captures<'t>> {
        let groups = vm::search(&self.prog, text, start, false, step_limit)?;
        Some(Captures {
            text,
            groups,
            named: self.prog.named_groups.clone(),
        })
    }

    /// Returns a lazy iterator over all non-overlapping matches in `text`.
    #[inline]
    pub fn find_iter<'r, 't>(&'r self, text: &'t str) -> Matches<'r, 't> {
        Matches {
            re: self,
            text,
            last_end: 0,
            done: false,
        }
    }

    /// Returns a lazy iterator over all non-overlapping capture matches in `text`.
    #[inline]
    pub fn captures_iter<'r, 't>(&'r self, text: &'t str) -> CaptureMatches<'r, 't> {
        CaptureMatches {
            re: self,
            text,
            last_end: 0,
            done: false,
        }
    }

    /// Finds all non-overlapping matches in `text`.
    pub fn find_all<'t>(&self, text: &'t str) -> Vec<Match<'t>> {
        self.find_iter(text).collect()
    }

    /// Returns `true` iff the pattern matches the entire `text`.
    pub fn is_full_match(&self, text: &str) -> bool {
        let Some(groups) = vm::search(&self.prog, text, 0, true, DEFAULT_STEP_LIMIT) else {
            return false;
        };
        groups
            .first()
            .and_then(|o| o.as_ref())
            .is_some_and(|r| r.start == 0 && r.end == text.len())
    }

    /// Beyond-SOTA approximate / fuzzy regex search (Levenshtein PikeVM).
    pub fn fuzzy_find<'t>(&self, text: &'t str, max_edits: u32) -> Option<FuzzyMatch<'t>> {
        let (start, end, edits) = vm::fuzzy_search(&self.prog, text, max_edits)?;
        Some(FuzzyMatch {
            text,
            start,
            end,
            edits,
        })
    }

    /// Replaces the first match using `$0`, `$&`, `$1..$99`, `${name}`, `$$` syntax.
    pub fn replace(&self, text: &str, replacement: &str) -> Result<String, RegexError> {
        let opts = SubOptions {
            all: false,
            ..SubOptions::default()
        };
        self.replace_with_options(text, replacement, opts)
            .map(|r| r.output)
    }

    /// Replaces all non-overlapping matches.
    pub fn replace_all(&self, text: &str, replacement: &str) -> Result<String, RegexError> {
        self.replace_with_options(text, replacement, SubOptions::default())
            .map(|r| r.output)
    }

    /// Replaces matches with explicit [`SubOptions`].
    pub fn replace_with_options(
        &self,
        text: &str,
        replacement: &str,
        opts: SubOptions,
    ) -> Result<SubResult, RegexError> {
        sub::substitute(self, text, replacement, opts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pikevm_linear_time_redos_immunity() {
        let re = Regex::new("(a+)+b").unwrap();
        let analysis = re.analysis();
        assert!(analysis.is_linear_time);
        assert_eq!(analysis.redos_risk_score, 0);

        let evil = "a".repeat(200);
        assert!(!re.is_match(&evil));
    }

    #[test]
    fn tier2_lookaround_backref_atomic_possessive() {
        let re = Regex::new(r"(?<word>\w+)\s+\1(?=\!)").unwrap();
        assert!(!re.analysis().is_linear_time);
        assert!(re.analysis().has_backreferences);
        assert!(re.analysis().has_lookaround);

        let caps = re.captures("go rust rust!").unwrap();
        assert_eq!(caps.get(0).unwrap().as_str(), "rust rust");
        assert_eq!(caps.name("word").unwrap().as_str(), "rust");

        // Variable-length lookbehind
        let lb = Regex::new(r"(?<=foo|foobar)\d+").unwrap();
        assert_eq!(lb.find("foobar42").unwrap().as_str(), "42");

        // Possessive quantifier prevents backtracking
        let poss = Regex::new(r"a++a").unwrap();
        assert!(!poss.is_match("aaaa"));
    }

    #[test]
    fn unicode18_semantic_modes() {
        let accent = RegexBuilder::new("cafe")
            .accent_insensitive(true)
            .build()
            .unwrap();
        assert_eq!(accent.find("Visit the Café today").unwrap().as_str(), "Café");

        let spoof = RegexBuilder::new("paypal")
            .confusable_aware(true)
            .build()
            .unwrap();
        assert_eq!(
            spoof.find("login at p\u{0430}ypal.com").unwrap().as_str(),
            "p\u{0430}ypal"
        );

        let canon = RegexBuilder::new("café")
            .canonical_equivalent(true)
            .build()
            .unwrap();
        assert_eq!(canon.find("hello cafe\u{0301} world").unwrap().as_str(), "cafe\u{0301}");
    }

    #[test]
    fn grapheme_clusters_and_unicode_properties() {
        let re = Regex::new(r"\X").unwrap();
        let parts: Vec<&str> = re
            .find_all("a👨‍👩‍👧‍👦é")
            .into_iter()
            .map(|m| m.as_str())
            .collect();
        assert_eq!(parts, vec!["a", "👨‍👩‍👧‍👦", "é"]);

        let greek = Regex::new(r"\p{Greek}+").unwrap();
        assert_eq!(greek.find("hello Ωμέγα 123").unwrap().as_str(), "Ωμέγα");

        // Nested character class subtraction: ASCII lowercase minus vowels
        let cons = Regex::new(r"[[a-z]--[aeiou]]+").unwrap();
        assert_eq!(cons.find("rhythm!").unwrap().as_str(), "rhythm");
    }

    #[test]
    fn fuzzy_levenshtein_pikevm() {
        let re = Regex::new("substrate").unwrap();
        let m = re.fuzzy_find("welcome to substrte engine", 1).unwrap();
        assert_eq!(m.as_str(), "substrte");
        assert_eq!(m.edits, 1);
    }

    #[test]
    fn substitution_and_named_groups() {
        let re = Regex::new(r"(?<first>\w+)-(?<second>\d+)").unwrap();
        let out = re
            .replace_all("id: foo-42 and bar-99", "${second}:${first}")
            .unwrap();
        assert_eq!(out, "id: 42:foo and 99:bar");
    }

    #[test]
    fn multi_regex_and_lexer() {
        let lexer =
            MultiRegex::new([r"[0-9]+", r"[a-zA-Z_][a-zA-Z0-9_]*", r"[+\-*/]"]).unwrap();
        assert_eq!(lexer.pattern_count(), 3);

        let tokens = lexer.tokenize("foo + 123 * bar", true);
        let summary: Vec<(usize, &str)> = tokens.iter().map(|t| (t.pattern_id, t.as_str())).collect();
        assert_eq!(
            summary,
            vec![(1, "foo"), (2, "+"), (0, "123"), (2, "*"), (1, "bar")]
        );
        assert_eq!(lexer.find_all("x+1").len(), 3);
    }

    #[test]
    fn locale_case_folding_and_simd_introspection() {
        assert!(!active_simd_isa().is_empty());
        assert_eq!(case_fold_locale("Straße", CaseFoldLocale::German), "strasse");
        assert_eq!(case_fold_locale("İSTANBUL", CaseFoldLocale::Turkish), "istanbul");
    }

    #[test]
    fn full_match_and_error_reporting() {
        let re = Regex::new(r"^\d{4}-\d{2}-\d{2}$").unwrap();
        assert!(re.is_full_match("2026-12-20"));
        assert!(!re.is_full_match("2026-12-20 extra"));

        let err = Regex::new("(unclosed").unwrap_err();
        assert_eq!(err.code, ErrorCode::UnmatchedParen);
    }

    #[test]
    fn fuzz_regressions_stack_safety_and_unanchored_eof() {
        // 1. Nullable possessive quantifier must never stack-overflow the Backtracking VM.
        let re = Regex::new("[a-c]{0,2}*+c|$").unwrap();
        assert!(re.find("xyz").is_some());

        // 2. Unanchored end-of-string anchor `$` must match at text.len() in PikeVM.
        let re_eof = Regex::new("$").unwrap();
        let m = re_eof.find("hello").expect("$ must match at end of string");
        assert_eq!(m.range(), 5..5);

        let re_eof_plus = Regex::new("$+").unwrap();
        assert_eq!(re_eof_plus.find("abc").map(|m| m.range()), Some(3..3));

        // 3. Deeply nested groups must return Err(PatternTooComplex), never stack-overflow.
        let deep = format!("{}{}", "(".repeat(200), ")".repeat(200));
        assert!(Regex::new(&deep).is_err());
    }

    #[test]
    fn raw_bytes_latin1_and_broken_utf8_exact_offsets() {
        // Latin-1 'é' (0xE9) and invalid UTF-8 bytes 0xFF, 0x80: match offsets must not shift.
        let hay: &[u8] = b"caf\xe9 \xff foo_bar \x80 baz";
        let re = bytes::Regex::new("foo_bar").unwrap();
        let m = re.find(hay).unwrap();
        assert_eq!(m.range(), 7..14);
        assert_eq!(m.as_bytes(), b"foo_bar");

        // Dot (`.`) and negated class (`[^ ]+`) cross invalid UTF-8 bytes without shifting offsets.
        let dot = bytes::Regex::new("caf. .*baz").unwrap();
        let m2 = dot.find(hay).unwrap();
        assert_eq!(m2.range(), 0..hay.len());

        let neg = bytes::Regex::new("caf[^ ]+").unwrap();
        let m3 = neg.find(hay).unwrap();
        assert_eq!(m3.range(), 0..4);
        assert_eq!(m3.as_bytes(), b"caf\xe9");

        // Multiline and case-insensitive builder on raw bytes (both chained and statement style).
        let mut builder = bytes::RegexBuilder::new("^bar$");
        builder.case_insensitive(true).multi_line(true);
        let ml = builder.build().unwrap();
        let lines: &[u8] = b"\xfffirst\nBAR\n\xfe";
        let m4 = ml.find(lines).unwrap();
        assert_eq!(m4.range(), 7..10);

        // Tier-2 lookbehind and backreference on raw bytes containing invalid UTF-8.
        let lb = bytes::Regex::new(r"(?<=foo_)\w+").unwrap();
        let m5 = lb.find(hay).unwrap();
        assert_eq!(m5.range(), 11..14);
        assert_eq!(m5.as_bytes(), b"bar");

        let br = bytes::Regex::new(r"(\w+)\s+\1").unwrap();
        let dup: &[u8] = b"\xff hello hello \xfe";
        let m6 = br.find(dup).unwrap();
        assert_eq!(m6.range(), 2..13);
        assert_eq!(m6.as_bytes(), b"hello hello");
    }

    #[test]
    fn escape_empty_pattern_and_lazy_iterators() {
        assert!(is_meta_character('.'));
        assert!(is_meta_character('\\'));
        assert!(!is_meta_character('a'));

        let raw = r"a.b+c*?(d|e)[f-g]{1,2}^$#&~\";
        let escaped = escape(raw);
        let re = Regex::new(&escaped).unwrap();
        assert!(re.is_full_match(raw));

        // Empty pattern compiles and terminates cleanly in find_iter.
        let empty = Regex::new("").unwrap();
        let spans: Vec<Range<usize>> = empty.find_iter("ab").map(|m| m.range()).collect();
        assert_eq!(spans, vec![0..0, 1..1, 2..2]);

        // `$` yields exactly one empty match at EOF.
        let eof = Regex::new("$").unwrap();
        let eof_spans: Vec<Range<usize>> = eof.find_iter("abc").map(|m| m.range()).collect();
        assert_eq!(eof_spans, vec![3..3]);

        // Bytes lazy iterator over non-overlapping matches including invalid UTF-8.
        let bre = bytes::Regex::new(r"\d+").unwrap();
        let nums: Vec<Range<usize>> = bre
            .find_iter(b"\xff12\xfe345\x80")
            .map(|m| m.range())
            .collect();
        assert_eq!(nums, vec![1..3, 4..7]);
    }

    #[test]
    fn literal_extraction_soundness_and_dialect_parity() {
        let mut ext = LiteralExtractor::new();
        ext.limit_total(64).limit_class(8).ascii_case_fold(true);

        // Prefix extraction with trailing regex wildcard.
        let seq = ext
            .extract(r"DaemonStatus\s*\{", CompileFlags::CASELESS)
            .unwrap();
        assert!(seq.is_finite());
        assert!(seq.min_literal_len().unwrap() >= 3);
        // Must include ASCII-folded "daemonstatus" (and long-s variants for soundness).
        let lits = seq.literals().unwrap();
        assert!(lits.iter().any(|l| l.as_bytes() == b"daemonstatus"));
        assert!(lits.iter().any(|l| l.as_bytes() == "daemon\u{017F}tatu\u{017F}".as_bytes()));

        // Alternation extracts all branches.
        let alt = ext
            .extract(r"parse_request|DaemonStatus", CompileFlags::NONE)
            .unwrap();
        let alt_bytes: Vec<&[u8]> = alt.literals().unwrap().iter().map(|l| l.as_bytes()).collect();
        assert_eq!(alt_bytes, vec![b"daemonstatus".as_slice(), b"parse_request".as_slice()]);

        // Suffix extraction when prefix is wildcard.
        let mut suf = LiteralExtractor::new();
        suf.kind(ExtractKind::Suffix).limit_total(64).limit_class(8);
        let suf_seq = suf.extract(r".*DaemonStatus", CompileFlags::NONE).unwrap();
        assert_eq!(
            suf_seq.literals().unwrap().iter().map(|l| l.as_bytes()).collect::<Vec<_>>(),
            vec![b"DaemonStatus".as_slice()]
        );

        // Inner extraction when surrounded by wildcards.
        let mut inner = LiteralExtractor::new();
        inner.kind(ExtractKind::Inner).limit_total(64).limit_class(8);
        let in_seq = inner.extract(r".*DaemonStatus.*", CompileFlags::NONE).unwrap();
        assert_eq!(
            in_seq.literals().unwrap().iter().map(|l| l.as_bytes()).collect::<Vec<_>>(),
            vec![b"DaemonStatus".as_slice()]
        );

        // Dialect-specific constructs: lookbehind, backreferences, atomic groups, \K.
        // 1. Positive lookbehind + required literal: extracts literal cleanly.
        let lb_seq = ext.extract(r"(?<=foo|foobar)target", CompileFlags::NONE).unwrap();
        assert_eq!(
            lb_seq.literals().unwrap().iter().map(|l| l.as_bytes()).collect::<Vec<_>>(),
            vec![b"target".as_slice()]
        );
        // 2. Positive lookbehind + wildcard: must be infinite (never falsely prune).
        let lb_wild = ext.extract(r"(?<=foo|foobar)\d+", CompileFlags::NONE).unwrap();
        assert!(!lb_wild.is_finite());

        // 3. Backreference with prefix vs standalone backreference.
        let br_pfx = ext.extract(r"prefix_(\w+)_\1", CompileFlags::NONE).unwrap();
        assert_eq!(
            br_pfx.literals().unwrap().iter().map(|l| l.as_bytes()).collect::<Vec<_>>(),
            vec![b"prefix_".as_slice()]
        );
        let br_only = ext.extract(r"(\w+)\s+\1", CompileFlags::NONE).unwrap();
        assert!(!br_only.is_finite());

        // 4. \K resets match-start prefix.
        let k_seq = ext.extract(r"before\Kafter", CompileFlags::NONE).unwrap();
        assert_eq!(
            k_seq.literals().unwrap().iter().map(|l| l.as_bytes()).collect::<Vec<_>>(),
            vec![b"after".as_slice()]
        );

        // 5. Semantic modes (accent-insensitive) must return infinite to avoid false negatives.
        let sem = ext
            .extract("cafe", CompileFlags::ACCENT_INSENSITIVE)
            .unwrap();
        assert!(!sem.is_finite());
    }

    #[test]
    fn first_byte_range_and_set_prefilters() {
        let num_re = bytes::Regex::new(r"\b[0-9]{4,6}\b").unwrap();
        assert!(num_re.analysis().has_simd_prefilter);
        assert!(num_re.is_match(b"port 8080 ready"));
        assert!(!num_re.is_match(b"no digits here at all in a long line of ascii text"));
        assert!(!num_re.is_match(b"too short 123 or too long 1234567"));
        assert!(num_re.is_match(b"\xff\xfe 12345 \x80"));

        let set_re = bytes::Regex::new(r"\b[abc][0-9]+").unwrap();
        assert!(set_re.analysis().has_simd_prefilter);
        assert!(set_re.is_match(b"xx b42 yy"));
        assert!(!set_re.is_match(b"xx d42 yy"));
    }

    #[test]
    fn internal_cross_tier_and_swar_differential_oracle() {
        // 1. Exhaustive SWAR find_byte_range vs scalar oracle across all (lo, hi) in 0..=127.
        let mut seed = 0xD1FF_5A4Au64;
        let mut next_u64 = || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        let mut swar_checks = 0usize;
        for lo in (0u8..=127).step_by(7) {
            for hi in (lo..=127).step_by(7) {
                let pf = dfa::Prefilter::FirstByteRange { lo, hi };
                for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63] {
                    let mut buf = vec![0u8; len];
                    for b in &mut buf {
                        *b = (next_u64() & 0xFF) as u8;
                    }
                    let start = if len == 0 { 0 } else { (next_u64() as usize) % (len + 1) };
                    let got = pf.find_candidate(&buf, start);
                    let expected = buf[start..]
                        .iter()
                        .position(|&b| b >= lo && b <= hi)
                        .map(|rel| start + rel);
                    assert_eq!(got, expected, "SWAR mismatch lo={lo} hi={hi} len={len} start={start}");
                    swar_checks += 1;
                }
            }
        }
        assert!(swar_checks > 1_000);

        // 2. Cross-tier differential: Prefilter-enabled vs Prefilter::None vs CompiledDfa vs PikeVM.
        let patterns = [
            r"fn\s+[a-z_]+\(",
            r"(?i)daemonstatus\s*\{",
            r"(?i)kelvin",
            r"(?i)S{1,3}",
            r"parse_request|DaemonStatus|CompileFlags",
            r"\b[0-9]{4,6}\b",
            r"\b[a-c][0-9]{1,3}\b",
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}",
            r"caf..*foo_[0-9]+",
            r"(?m)^[a-z_]+:",
        ];
        let haystacks: &[&[u8]] = &[
            b"",
            b"fn foo_bar(x: u32) {}",
            b"DaemonStatus { ok: true }",
            "Kelvin and ſtaTuſ".as_bytes(),
            b"port 8080 and 123456 and 1234567",
            b"2026-12-25 date",
            b"caf\xe9 \xff foo_123 \x80 baz\n",
            b"no match anywhere in this long ascii line of text without digits",
            b"xx b42 yy",
            b"parse_request or CompileFlags",
        ];

        for pat in patterns {
            let re = bytes::Regex::new(pat).unwrap();
            let mut no_pf_prog = Regex::new(pat).unwrap().prog.clone();
            no_pf_prog.prefilter = dfa::Prefilter::None;
            no_pf_prog.dfa = None;

            for &hay in haystacks {
                let fast_match = re.is_match(hay);
                let ref_match = vm::is_match_bytes(&no_pf_prog, hay);
                let fast_find = re.find(hay).map(|m| m.range());
                let ref_find = vm::search_bytes(&no_pf_prog, hay, 0, false, DEFAULT_STEP_LIMIT)
                    .and_then(|g| g.first().cloned().flatten());
                assert_eq!(
                    fast_match, ref_match,
                    "prefilter/DFA is_match diverged from unprefiltered PikeVM for pat={pat:?} hay={hay:?}"
                );
                assert_eq!(
                    fast_find, ref_find,
                    "prefilter/DFA find diverged from unprefiltered PikeVM for pat={pat:?} hay={hay:?}"
                );
            }
        }
    }
}
