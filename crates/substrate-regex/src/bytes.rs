//! Raw-byte (`&[u8]`) regex matching with zero UTF-8 conversion and exact byte offsets.
//!
//! Designed for searching arbitrary files (valid UTF-8, Latin-1, or partially broken UTF-8)
//! without copying, re-encoding, or shifting match byte positions.

use std::collections::HashMap;
use std::fmt;
use std::iter::FusedIterator;
use std::ops::Range;

use crate::dfa;
use crate::syntax::{self, CompileFlags, RegexAnalysis, RegexError};
use crate::vm::{self, DEFAULT_STEP_LIMIT};

/// A matched raw byte span inside a `&[u8]` haystack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Match<'h> {
    haystack: &'h [u8],
    start: usize,
    end: usize,
}

impl<'h> Match<'h> {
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
    pub fn as_bytes(&self) -> &'h [u8] {
        &self.haystack[self.start..self.end]
    }
}

/// Capture groups from a single raw-byte regex match.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Captures<'h> {
    haystack: &'h [u8],
    groups: Vec<Option<Range<usize>>>,
    named: HashMap<String, usize>,
}

impl<'h> Captures<'h> {
    /// Returns capture group `i` (`0` is the full match, `1..=N` are capturing groups).
    #[inline]
    pub fn get(&self, i: usize) -> Option<Match<'h>> {
        let r = self.groups.get(i)?.as_ref()?;
        Some(Match {
            haystack: self.haystack,
            start: r.start,
            end: r.end,
        })
    }

    /// Returns the capture group matching `name`, if present and matched.
    #[inline]
    pub fn name(&self, name: &str) -> Option<Match<'h>> {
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

/// Lazy iterator over all non-overlapping matches in a `&[u8]` haystack.
#[derive(Debug)]
pub struct Matches<'r, 'h> {
    re: &'r Regex,
    haystack: &'h [u8],
    last_end: usize,
    done: bool,
}

impl<'r, 'h> Iterator for Matches<'r, 'h> {
    type Item = Match<'h>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.last_end > self.haystack.len() {
            return None;
        }
        let m = self.re.find_at(self.haystack, self.last_end)?;
        if m.is_empty() {
            if m.end() >= self.haystack.len() {
                self.done = true;
            } else {
                let step = vm::decode_unit_len(self.haystack, m.end()).max(1);
                self.last_end = m.end() + step;
            }
        } else {
            self.last_end = m.end();
        }
        Some(m)
    }
}

impl FusedIterator for Matches<'_, '_> {}

/// Lazy iterator over all non-overlapping capture matches in a `&[u8]` haystack.
#[derive(Debug)]
pub struct CaptureMatches<'r, 'h> {
    re: &'r Regex,
    haystack: &'h [u8],
    last_end: usize,
    done: bool,
}

impl<'r, 'h> Iterator for CaptureMatches<'r, 'h> {
    type Item = Captures<'h>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.last_end > self.haystack.len() {
            return None;
        }
        let caps = self.re.captures_at(self.haystack, self.last_end)?;
        let m = caps.get(0)?;
        if m.is_empty() {
            if m.end() >= self.haystack.len() {
                self.done = true;
            } else {
                let step = vm::decode_unit_len(self.haystack, m.end()).max(1);
                self.last_end = m.end() + step;
            }
        } else {
            self.last_end = m.end();
        }
        Some(caps)
    }
}

impl FusedIterator for CaptureMatches<'_, '_> {}

/// Builder for configuring raw-byte [`Regex`] compilation flags.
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

    pub fn flags(&mut self, flags: CompileFlags) -> &mut Self {
        self.flags = flags;
        self
    }

    pub fn case_insensitive(&mut self, yes: bool) -> &mut Self {
        if yes {
            self.flags |= CompileFlags::CASELESS;
        } else {
            self.flags.0 &= !CompileFlags::CASELESS.0;
        }
        self
    }

    pub fn caseless(&mut self, yes: bool) -> &mut Self {
        self.case_insensitive(yes)
    }

    pub fn multi_line(&mut self, yes: bool) -> &mut Self {
        if yes {
            self.flags |= CompileFlags::MULTILINE;
        } else {
            self.flags.0 &= !CompileFlags::MULTILINE.0;
        }
        self
    }

    pub fn multiline(&mut self, yes: bool) -> &mut Self {
        self.multi_line(yes)
    }

    pub fn dot_matches_new_line(&mut self, yes: bool) -> &mut Self {
        if yes {
            self.flags |= CompileFlags::DOTALL;
        } else {
            self.flags.0 &= !CompileFlags::DOTALL.0;
        }
        self
    }

    pub fn dotall(&mut self, yes: bool) -> &mut Self {
        self.dot_matches_new_line(yes)
    }

    pub fn unicode(&mut self, yes: bool) -> &mut Self {
        if yes {
            self.flags |= CompileFlags::UNICODE_CLASSES;
        } else {
            self.flags.0 &= !CompileFlags::UNICODE_CLASSES.0;
        }
        self
    }

    pub fn unicode_classes(&mut self, yes: bool) -> &mut Self {
        self.unicode(yes)
    }

    pub fn build(&self) -> Result<Regex, RegexError> {
        Regex::with_flags(&self.pattern, self.flags)
    }
}

/// Thread-safe, immutable compiled regex operating directly on arbitrary `&[u8]` slices.
#[derive(Clone)]
pub struct Regex {
    prog: syntax::Program,
}

impl fmt::Debug for Regex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("bytes::Regex")
            .field("group_count", &self.prog.group_count)
            .field("is_linear_time", &self.prog.analysis.is_linear_time)
            .finish()
    }
}

impl Regex {
    /// Compiles a raw-byte regex pattern with default flags (`CompileFlags::DUPNAMES`).
    pub fn new(pattern: &str) -> Result<Self, RegexError> {
        Self::with_flags(pattern, CompileFlags::DUPNAMES)
    }

    /// Compiles a raw-byte regex pattern with explicit [`CompileFlags`].
    pub fn with_flags(pattern: &str, flags: CompileFlags) -> Result<Self, RegexError> {
        let prog = syntax::compile(pattern, flags)?;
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

    /// Returns `true` if the pattern matches anywhere in `haystack`.
    #[inline]
    pub fn is_match(&self, haystack: &[u8]) -> bool {
        if let Some(r) = self.prog.prefilter.find_exact(haystack, 0) {
            return r.start <= r.end;
        }
        if matches!(
            self.prog.prefilter,
            dfa::Prefilter::ExactLiteral(_)
                | dfa::Prefilter::MultiLiteralPrefix { all_exact: true, .. }
        ) {
            return false;
        }
        if !self.prog.prefilter.is_start_prefilter() && self.prog.prefilter.quick_reject(haystack, 0) {
            return false;
        }
        if let Some(ref compiled_dfa) = self.prog.dfa {
            if compiled_dfa.can_run_on_bytes(haystack) {
                if self.prog.prefilter.is_start_prefilter() {
                    return compiled_dfa
                        .find_with_prefilter(haystack, 0, &self.prog.prefilter)
                        .is_some();
                }
                return compiled_dfa.is_match_unanchored(haystack);
            }
        }
        vm::is_match_bytes(&self.prog, haystack)
    }

    /// Searches `haystack` and returns the first match.
    #[inline]
    pub fn find<'h>(&self, haystack: &'h [u8]) -> Option<Match<'h>> {
        self.find_at(haystack, 0)
    }

    /// Searches `haystack` starting at byte index `start`.
    pub fn find_at<'h>(&self, haystack: &'h [u8], start: usize) -> Option<Match<'h>> {
        if start > haystack.len() {
            return None;
        }
        if matches!(
            self.prog.prefilter,
            dfa::Prefilter::ExactLiteral(_)
                | dfa::Prefilter::MultiLiteralPrefix { all_exact: true, .. }
        ) {
            let r = self.prog.prefilter.find_exact(haystack, start)?;
            return Some(Match {
                haystack,
                start: r.start,
                end: r.end,
            });
        }
        if !self.prog.prefilter.is_start_prefilter()
            && self.prog.prefilter.quick_reject(haystack, start)
        {
            return None;
        }
        if let Some(ref compiled_dfa) = self.prog.dfa {
            if compiled_dfa.can_run_on_bytes(&haystack[start..]) {
                if self.prog.prefilter.is_start_prefilter() && compiled_dfa.leftmost_longest_exact {
                    let r = compiled_dfa.find_with_prefilter(haystack, start, &self.prog.prefilter)?;
                    return Some(Match {
                        haystack,
                        start: r.start,
                        end: r.end,
                    });
                }
                if !compiled_dfa.is_match_unanchored(&haystack[start..]) {
                    return None;
                }
            }
        }
        let groups = vm::search_bytes(&self.prog, haystack, start, false, DEFAULT_STEP_LIMIT)?;
        let r = groups.first()?.as_ref()?;
        Some(Match {
            haystack,
            start: r.start,
            end: r.end,
        })
    }

    /// Returns a lazy iterator over all non-overlapping matches in `haystack`.
    #[inline]
    pub fn find_iter<'r, 'h>(&'r self, haystack: &'h [u8]) -> Matches<'r, 'h> {
        Matches {
            re: self,
            haystack,
            last_end: 0,
            done: false,
        }
    }

    /// Finds all non-overlapping matches in `haystack`.
    pub fn find_all<'h>(&self, haystack: &'h [u8]) -> Vec<Match<'h>> {
        self.find_iter(haystack).collect()
    }

    /// Returns full capture groups for the first match in `haystack`.
    pub fn captures<'h>(&self, haystack: &'h [u8]) -> Option<Captures<'h>> {
        self.captures_at(haystack, 0)
    }

    /// Returns full capture groups for the first match starting at or after byte index `start`.
    pub fn captures_at<'h>(&self, haystack: &'h [u8], start: usize) -> Option<Captures<'h>> {
        let groups = vm::search_bytes(&self.prog, haystack, start, false, DEFAULT_STEP_LIMIT)?;
        Some(Captures {
            haystack,
            groups,
            named: self.prog.named_groups.clone(),
        })
    }

    /// Returns a lazy iterator over all non-overlapping capture matches in `haystack`.
    #[inline]
    pub fn captures_iter<'r, 'h>(&'r self, haystack: &'h [u8]) -> CaptureMatches<'r, 'h> {
        CaptureMatches {
            re: self,
            haystack,
            last_end: 0,
            done: false,
        }
    }

    /// Returns `true` iff the pattern matches the entire `haystack`.
    pub fn is_full_match(&self, haystack: &[u8]) -> bool {
        let Some(groups) = vm::search_bytes(&self.prog, haystack, 0, true, DEFAULT_STEP_LIMIT) else {
            return false;
        };
        groups
            .first()
            .and_then(|o| o.as_ref())
            .is_some_and(|r| r.start == 0 && r.end == haystack.len())
    }
}
