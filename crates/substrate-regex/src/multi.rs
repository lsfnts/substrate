//! Simultaneous multi-pattern matcher & single-pass lexer (`MultiRegex`)
//! with 128-bucket ASCII first-byte dispatch.

use std::ops::Range;

use crate::syntax::{CompileFlags, RegexError};
use crate::Regex;

/// A match or token emitted by [`MultiRegex`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MultiMatch<'t> {
    pub(crate) text: &'t str,
    pub pattern_id: usize,
    pub start: usize,
    pub end: usize,
}

impl<'t> MultiMatch<'t> {
    #[inline]
    pub fn range(&self) -> Range<usize> {
        self.start..self.end
    }

    #[inline]
    pub fn as_str(&self) -> &'t str {
        &self.text[self.start..self.end]
    }
}

/// Builder for [`MultiRegex`].
#[derive(Default)]
pub struct MultiRegexBuilder {
    patterns: Vec<Regex>,
}

impl MultiRegexBuilder {
    pub fn new() -> Self {
        Self { patterns: Vec::new() }
    }

    /// Compiles and adds a pattern, returning its 0-based `pattern_id`.
    pub fn add_pattern(&mut self, pattern: &str, flags: CompileFlags) -> Result<usize, RegexError> {
        let re = Regex::with_flags(pattern, flags)?;
        let id = self.patterns.len();
        self.patterns.push(re);
        Ok(id)
    }

    /// Finalizes the 128-bucket ASCII first-byte dispatch index.
    pub fn build(self) -> MultiRegex {
        let mut ascii_buckets: [Vec<usize>; 128] = std::array::from_fn(|_| Vec::new());
        let mut fallback = Vec::new();

        for (id, re) in self.patterns.iter().enumerate() {
            let a = re.analysis();
            if !a.literal_prefix.is_empty() {
                let b = a.literal_prefix.as_bytes()[0];
                if b < 128 {
                    if a.flags.contains(CompileFlags::CASELESS) && b.is_ascii_alphabetic() {
                        ascii_buckets[b.to_ascii_lowercase() as usize].push(id);
                        ascii_buckets[b.to_ascii_uppercase() as usize].push(id);
                    } else {
                        ascii_buckets[b as usize].push(id);
                    }
                    continue;
                }
            }
            if let Some(first_bytes) = re.dfa_first_ascii_bytes() {
                for b in first_bytes {
                    ascii_buckets[b as usize].push(id);
                }
                continue;
            }
            fallback.push(id);
        }

        // Pre-merge fallback into every ASCII bucket so `tokenize` does zero allocations per byte.
        for bucket in &mut ascii_buckets {
            if !fallback.is_empty() {
                bucket.extend_from_slice(&fallback);
                bucket.sort_unstable();
                bucket.dedup();
            }
        }

        MultiRegex {
            patterns: self.patterns,
            ascii_buckets,
            fallback,
        }
    }
}

/// Simultaneous multi-pattern matcher & single-pass non-overlapping lexer.
pub struct MultiRegex {
    patterns: Vec<Regex>,
    ascii_buckets: [Vec<usize>; 128],
    #[allow(dead_code)]
    fallback: Vec<usize>,
}

impl MultiRegex {
    /// Compiles a list of patterns with default flags into a [`MultiRegex`].
    pub fn new<I, S>(patterns: I) -> Result<Self, RegexError>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut b = MultiRegexBuilder::new();
        for p in patterns {
            b.add_pattern(p.as_ref(), CompileFlags::DUPNAMES)?;
        }
        Ok(b.build())
    }

    #[inline]
    pub fn pattern_count(&self) -> usize {
        self.patterns.len()
    }

    /// Finds all matches across all patterns, sorted by `(start, pattern_id)`.
    pub fn find_all<'t>(&self, text: &'t str) -> Vec<MultiMatch<'t>> {
        let mut out = Vec::new();
        for (id, re) in self.patterns.iter().enumerate() {
            for m in re.find_all(text) {
                out.push(MultiMatch {
                    text,
                    pattern_id: id,
                    start: m.start(),
                    end: m.end(),
                });
            }
        }
        out.sort_by_key(|m| (m.start, m.pattern_id));
        out
    }

    /// Single-pass non-overlapping lexer.
    ///
    /// When `longest_match` is `true`, selects the longest match starting at the
    /// current position (ties broken by lowest `pattern_id`); otherwise selects
    /// the lowest `pattern_id` that matches at the current position.
    pub fn tokenize<'t>(&self, text: &'t str, longest_match: bool) -> Vec<MultiMatch<'t>> {
        let mut tokens = Vec::new();
        let bytes = text.as_bytes();
        let mut pos = 0usize;

        while pos < text.len() {
            let b = bytes[pos];
            let mut best: Option<(usize, usize)> = None; // (pattern_id, end)
            if b < 128 {
                for &id in &self.ascii_buckets[b as usize] {
                    if let Some(m) = self.patterns[id].find_anchored_at(text, pos) {
                        if m.end() == pos {
                            continue;
                        }
                        if !longest_match {
                            best = Some((id, m.end()));
                            break;
                        }
                        let better = match best {
                            None => true,
                            Some((bid, bend)) => m.end() > bend || (m.end() == bend && id < bid),
                        };
                        if better {
                            best = Some((id, m.end()));
                        }
                    }
                }
            } else {
                for id in 0..self.patterns.len() {
                    if let Some(m) = self.patterns[id].find_anchored_at(text, pos) {
                        if m.end() == pos {
                            continue;
                        }
                        if !longest_match {
                            best = Some((id, m.end()));
                            break;
                        }
                        let better = match best {
                            None => true,
                            Some((bid, bend)) => m.end() > bend || (m.end() == bend && id < bid),
                        };
                        if better {
                            best = Some((id, m.end()));
                        }
                    }
                }
            }
            if let Some((pattern_id, end)) = best {
                tokens.push(MultiMatch {
                    text,
                    pattern_id,
                    start: pos,
                    end,
                });
                pos = end;
            } else {
                let ch = text[pos..].chars().next().unwrap();
                pos += ch.len_utf8();
            }
        }
        tokens
    }
}
