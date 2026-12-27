//! Dialect-exact required literal extraction from `substrate-regex`'s own AST.
//!
//! Uses the exact same parser, flags, and AST as [`crate::Regex`] and [`crate::bytes::Regex`],
//! eliminating any dialect divergence between an inverted index (such as a trigram index) and
//! the regex matcher.
//!
//! Every `substrate-regex` construct — including lookahead/lookbehind, backreferences, atomic
//! groups, possessive quantifiers, `\K`, `\X`, nested character classes, and Unicode semantic
//! modes — is handled soundly so an extracted [`LiteralSeq`] never causes false negatives.

use crate::syntax::{self, CharClass, ClassAtom, CompileFlags, Expr, RegexError};

/// Controls which required literals are extracted from a pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExtractKind {
    /// Required prefixes of every match (left-to-right).
    #[default]
    Prefix,
    /// Required suffixes of every match (right-to-left).
    Suffix,
    /// Required substrings anywhere inside every match (picks the strongest contiguous segment).
    Inner,
}

/// A single extracted byte literal.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Literal {
    bytes: Vec<u8>,
    exact: bool,
}

impl Literal {
    #[inline]
    pub fn exact(bytes: Vec<u8>) -> Self {
        Self { bytes, exact: true }
    }

    #[inline]
    pub fn inexact(bytes: Vec<u8>) -> Self {
        Self { bytes, exact: false }
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// `true` if this literal represents the full sub-expression rather than a truncated prefix/suffix.
    #[inline]
    pub fn is_exact(&self) -> bool {
        self.exact
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// A set of required byte literals extracted from a regex.
///
/// If [`LiteralSeq::is_finite`] is `true` and non-empty, every haystack matched by the regex
/// is mathematically guaranteed to contain at least one literal in [`LiteralSeq::literals`].
/// If `is_finite()` is `false`, no finite literal cover could be extracted and callers must
/// not prune candidates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiteralSeq {
    /// `None` means infinite (matches arbitrary strings; cannot prune).
    literals: Option<Vec<Literal>>,
}

impl LiteralSeq {
    /// Represents an infinite set of strings (no pruning possible).
    #[inline]
    pub fn infinite() -> Self {
        Self { literals: None }
    }

    /// Represents the empty language (pattern can never match anything).
    #[inline]
    pub fn empty() -> Self {
        Self {
            literals: Some(Vec::new()),
        }
    }

    #[inline]
    fn singleton_empty() -> Self {
        Self {
            literals: Some(vec![Literal::exact(Vec::new())]),
        }
    }

    fn from_literals(mut lits: Vec<Literal>) -> Self {
        let mut seq = Self {
            literals: Some(std::mem::take(&mut lits)),
        };
        seq.normalize();
        seq
    }

    /// Returns `true` if this sequence is finite (usable for index pruning when non-empty).
    #[inline]
    pub fn is_finite(&self) -> bool {
        self.literals.is_some()
    }

    /// Returns `true` if this sequence is finite and contains zero literals.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.literals.as_ref().is_some_and(Vec::is_empty)
    }

    /// Number of literals if finite, or `None` if infinite.
    #[inline]
    pub fn len(&self) -> Option<usize> {
        self.literals.as_ref().map(Vec::len)
    }

    /// Returns the extracted literals if finite, or `None` if infinite.
    #[inline]
    pub fn literals(&self) -> Option<&[Literal]> {
        self.literals.as_deref()
    }

    /// Minimum byte length among all literals in a finite non-empty sequence.
    pub fn min_literal_len(&self) -> Option<usize> {
        self.literals.as_ref()?.iter().map(Literal::len).min()
    }

    /// Maximum byte length among all literals in a finite non-empty sequence.
    pub fn max_literal_len(&self) -> Option<usize> {
        self.literals.as_ref()?.iter().map(Literal::len).max()
    }

    /// Marks every literal in this sequence as inexact. Any empty inexact literal
    /// collapses the sequence to `infinite()`.
    pub fn make_inexact(&mut self) {
        if let Some(ref mut lits) = self.literals {
            for l in lits.iter_mut() {
                l.exact = false;
            }
            self.normalize();
        }
    }

    fn all_inexact(&self) -> bool {
        self.literals
            .as_ref()
            .is_some_and(|lits| !lits.is_empty() && lits.iter().all(|l| !l.exact))
    }

    /// Deduplicates identical byte sequences (preferring `inexact` over `exact` when both
    /// exist) and collapses to `infinite()` if any empty inexact literal is present.
    fn normalize(&mut self) {
        let Some(ref mut lits) = self.literals else {
            return;
        };
        if lits.iter().any(|l| l.bytes.is_empty() && !l.exact) {
            self.literals = None;
            return;
        }
        // Sort by (bytes, exact) so `exact = false` comes first for the same bytes, then dedup by bytes.
        lits.sort_by(|a, b| a.bytes.cmp(&b.bytes).then_with(|| a.exact.cmp(&b.exact)));
        lits.dedup_by(|a, b| a.bytes == b.bytes);
    }

    /// Appends `other` after `self` (used for `ExtractKind::Prefix`).
    fn cross_forward(&mut self, other: &LiteralSeq, opts: &LiteralExtractor) {
        if !self.is_finite() || self.is_empty() {
            return;
        }
        if other.is_empty() {
            *self = Self::empty();
            return;
        }
        let Some(rhs) = other.literals.as_deref() else {
            self.make_inexact();
            return;
        };
        let lhs = self.literals.as_ref().unwrap();
        let inexact_count = lhs.iter().filter(|l| !l.exact).count();
        let exact_count = lhs.len() - inexact_count;
        if exact_count == 0 {
            return;
        }
        let product = exact_count
            .checked_mul(rhs.len())
            .and_then(|p| p.checked_add(inexact_count));
        if product.is_none_or(|total| total > opts.limit_total) {
            self.make_inexact();
            return;
        }
        let mut out = Vec::with_capacity(product.unwrap());
        for l in lhs {
            if !l.exact {
                out.push(l.clone());
                continue;
            }
            for r in rhs {
                let mut bytes = Vec::with_capacity((l.len() + r.len()).min(opts.limit_literal_len));
                if l.len() >= opts.limit_literal_len {
                    bytes.extend_from_slice(&l.bytes[..opts.limit_literal_len]);
                    out.push(Literal::inexact(bytes));
                } else {
                    bytes.extend_from_slice(&l.bytes);
                    let rem = opts.limit_literal_len - l.len();
                    if r.len() > rem {
                        bytes.extend_from_slice(&r.bytes[..rem]);
                        out.push(Literal::inexact(bytes));
                    } else {
                        bytes.extend_from_slice(&r.bytes);
                        out.push(Literal {
                            bytes,
                            exact: r.exact,
                        });
                    }
                }
            }
        }
        self.literals = Some(out);
        self.normalize();
    }

    /// Prepends `other` before `self` (used for `ExtractKind::Suffix`).
    fn cross_reverse(&mut self, other: &LiteralSeq, opts: &LiteralExtractor) {
        if !self.is_finite() || self.is_empty() {
            return;
        }
        if other.is_empty() {
            *self = Self::empty();
            return;
        }
        let Some(lhs_prefix) = other.literals.as_deref() else {
            self.make_inexact();
            return;
        };
        let rhs_suffix = self.literals.as_ref().unwrap();
        let inexact_count = rhs_suffix.iter().filter(|l| !l.exact).count();
        let exact_count = rhs_suffix.len() - inexact_count;
        if exact_count == 0 {
            return;
        }
        let product = exact_count
            .checked_mul(lhs_prefix.len())
            .and_then(|p| p.checked_add(inexact_count));
        if product.is_none_or(|total| total > opts.limit_total) {
            self.make_inexact();
            return;
        }
        let mut out = Vec::with_capacity(product.unwrap());
        for s in rhs_suffix {
            if !s.exact {
                out.push(s.clone());
                continue;
            }
            for p in lhs_prefix {
                let total_len = p.len() + s.len();
                if total_len <= opts.limit_literal_len {
                    let mut bytes = Vec::with_capacity(total_len);
                    bytes.extend_from_slice(&p.bytes);
                    bytes.extend_from_slice(&s.bytes);
                    out.push(Literal {
                        bytes,
                        exact: p.exact,
                    });
                } else if s.len() >= opts.limit_literal_len {
                    let start = s.len() - opts.limit_literal_len;
                    out.push(Literal::inexact(s.bytes[start..].to_vec()));
                } else {
                    let take_p = opts.limit_literal_len - s.len();
                    let p_start = p.len() - take_p;
                    let mut bytes = Vec::with_capacity(opts.limit_literal_len);
                    bytes.extend_from_slice(&p.bytes[p_start..]);
                    bytes.extend_from_slice(&s.bytes);
                    out.push(Literal::inexact(bytes));
                }
            }
        }
        self.literals = Some(out);
        self.normalize();
    }

    /// Set union of two literal sequences. Collapses to `infinite()` if either side is
    /// infinite or the deduplicated union exceeds `opts.limit_total`.
    fn union_with(&mut self, other: LiteralSeq, opts: &LiteralExtractor) {
        if !self.is_finite() {
            return;
        }
        let Some(other_lits) = other.literals else {
            *self = Self::infinite();
            return;
        };
        let self_lits = self.literals.as_mut().unwrap();
        self_lits.extend(other_lits);
        self.normalize();
        if self.len().is_some_and(|n| n > opts.limit_total) {
            *self = Self::infinite();
        }
    }
}

/// Configurable literal extractor operating directly on `substrate-regex`'s AST.
#[derive(Debug, Clone)]
pub struct LiteralExtractor {
    kind: ExtractKind,
    limit_total: usize,
    limit_class: usize,
    limit_repeat: usize,
    limit_literal_len: usize,
    ascii_case_fold: bool,
}

impl Default for LiteralExtractor {
    fn default() -> Self {
        Self::new()
    }
}

impl LiteralExtractor {
    /// Creates an extractor with sensible defaults (`Prefix`, `limit_total = 256`,
    /// `limit_class = 10`, `limit_repeat = 10`, `limit_literal_len = 100`).
    pub fn new() -> Self {
        Self {
            kind: ExtractKind::Prefix,
            limit_total: 256,
            limit_class: 10,
            limit_repeat: 10,
            limit_literal_len: 100,
            ascii_case_fold: false,
        }
    }

    pub fn kind(&mut self, kind: ExtractKind) -> &mut Self {
        self.kind = kind;
        self
    }

    pub fn limit_total(&mut self, limit: usize) -> &mut Self {
        self.limit_total = limit.max(1);
        self
    }

    pub fn limit_class(&mut self, limit: usize) -> &mut Self {
        self.limit_class = limit;
        self
    }

    pub fn limit_repeat(&mut self, limit: usize) -> &mut Self {
        self.limit_repeat = limit;
        self
    }

    pub fn limit_literal_len(&mut self, limit: usize) -> &mut Self {
        self.limit_literal_len = limit.max(1);
        self
    }

    /// When enabled, folds ASCII letters to lowercase during extraction.
    ///
    /// This is ideal for ASCII-lowercased trigram indices: a case-insensitive literal like
    /// `DaemonStatus` stays compact instead of exploding into $2^N$ case combinations, while
    /// still preserving Unicode simple case-fold equivalents (`K` for `k`, `ſ` for `s`) so
    /// no matching file is ever skipped.
    pub fn ascii_case_fold(&mut self, yes: bool) -> &mut Self {
        self.ascii_case_fold = yes;
        self
    }

    /// Parses `pattern` with `flags` using `substrate-regex`'s parser and extracts a sound
    /// [`LiteralSeq`].
    pub fn extract(&self, pattern: &str, flags: CompileFlags) -> Result<LiteralSeq, RegexError> {
        let ast = syntax::parse_ast(pattern, flags)?;
        // Semantic projection modes (accent-insensitive, confusable-aware, canonical-equivalent)
        // transform the subject before matching, so raw byte literals are not guaranteed verbatim.
        if flags.contains(CompileFlags::ACCENT_INSENSITIVE)
            || flags.contains(CompileFlags::CONFUSABLE_AWARE)
            || flags.contains(CompileFlags::CANONICAL_EQUIVALENT)
        {
            return Ok(LiteralSeq::infinite());
        }
        Ok(match self.kind {
            ExtractKind::Prefix => self.extract_prefix(&ast),
            ExtractKind::Suffix => self.extract_suffix(&ast),
            ExtractKind::Inner => self.extract_inner(&ast),
        })
    }

    fn extract_char(&self, ch: char, caseless: bool) -> LiteralSeq {
        if !caseless {
            if self.ascii_case_fold && ch.is_ascii() {
                return LiteralSeq::from_literals(vec![Literal::exact(vec![
                    (ch as u8).to_ascii_lowercase(),
                ])]);
            }
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            return LiteralSeq::from_literals(vec![Literal::exact(s.as_bytes().to_vec())]);
        }
        if !ch.is_ascii() {
            // Conservatively avoid enumerating reverse Unicode case-fold equivalence classes.
            return LiteralSeq::infinite();
        }
        let lo = (ch as u8).to_ascii_lowercase();
        let hi = (ch as u8).to_ascii_uppercase();
        let mut lits = Vec::with_capacity(3);
        lits.push(Literal::exact(vec![lo]));
        if !self.ascii_case_fold && hi != lo {
            lits.push(Literal::exact(vec![hi]));
        }
        // Unicode simple case folding maps Kelvin sign (U+212A) -> 'k' and long s (U+017F) -> 's'.
        if lo == b'k' {
            lits.push(Literal::exact("\u{212A}".as_bytes().to_vec()));
        } else if lo == b's' {
            lits.push(Literal::exact("\u{017F}".as_bytes().to_vec()));
        }
        if lits.len() > self.limit_total {
            return LiteralSeq::infinite();
        }
        LiteralSeq::from_literals(lits)
    }

    fn extract_class(&self, cls: &CharClass) -> LiteralSeq {
        if self.limit_class == 0 || !is_pure_ascii_class(cls) {
            return LiteralSeq::infinite();
        }
        let mut lits: Vec<Literal> = Vec::new();
        for b in 0u8..=0x7F {
            if cls.matches(b as char) {
                let out_b = if self.ascii_case_fold {
                    b.to_ascii_lowercase()
                } else {
                    b
                };
                lits.push(Literal::exact(vec![out_b]));
            }
        }
        if cls.caseless {
            if cls.matches('\u{212A}') {
                lits.push(Literal::exact("\u{212A}".as_bytes().to_vec()));
            }
            if cls.matches('\u{017F}') {
                lits.push(Literal::exact("\u{017F}".as_bytes().to_vec()));
            }
        }
        let seq = LiteralSeq::from_literals(lits);
        if seq.len().is_some_and(|n| n > self.limit_class || n > self.limit_total) {
            return LiteralSeq::infinite();
        }
        seq
    }

    fn extract_prefix(&self, expr: &Expr) -> LiteralSeq {
        match expr {
            Expr::Empty | Expr::Anchor(_) | Expr::Lookaround { .. } | Expr::ResetMatchStart => {
                LiteralSeq::singleton_empty()
            }
            Expr::Char { ch, caseless } => self.extract_char(*ch, *caseless),
            Expr::Class(cls) => self.extract_class(cls),
            Expr::Any { .. } | Expr::GraphemeCluster | Expr::Backref { .. } => {
                LiteralSeq::infinite()
            }
            Expr::Capture { sub, .. } | Expr::Atomic(sub) => self.extract_prefix(sub),
            Expr::Concat(items) => {
                let mut seq = LiteralSeq::singleton_empty();
                for item in items {
                    if matches!(item, Expr::ResetMatchStart) {
                        // `\K` resets the reported match start, so discard any prefix before it.
                        seq = LiteralSeq::singleton_empty();
                        continue;
                    }
                    let sub = self.extract_prefix(item);
                    seq.cross_forward(&sub, self);
                    if !seq.is_finite() || seq.is_empty() || seq.all_inexact() {
                        break;
                    }
                }
                seq
            }
            Expr::Alt(branches) => {
                if branches.is_empty() {
                    return LiteralSeq::empty();
                }
                let mut acc = self.extract_prefix(&branches[0]);
                for b in &branches[1..] {
                    if !acc.is_finite() {
                        break;
                    }
                    let sub = self.extract_prefix(b);
                    acc.union_with(sub, self);
                }
                acc
            }
            Expr::Repeat { sub, min, max, .. } => self.extract_repeat(sub, *min, *max, false),
        }
    }

    fn extract_suffix(&self, expr: &Expr) -> LiteralSeq {
        match expr {
            Expr::Empty | Expr::Anchor(_) | Expr::Lookaround { .. } | Expr::ResetMatchStart => {
                LiteralSeq::singleton_empty()
            }
            Expr::Char { ch, caseless } => self.extract_char(*ch, *caseless),
            Expr::Class(cls) => self.extract_class(cls),
            Expr::Any { .. } | Expr::GraphemeCluster | Expr::Backref { .. } => {
                LiteralSeq::infinite()
            }
            Expr::Capture { sub, .. } | Expr::Atomic(sub) => self.extract_suffix(sub),
            Expr::Concat(items) => {
                let mut seq = LiteralSeq::singleton_empty();
                for item in items.iter().rev() {
                    if matches!(item, Expr::ResetMatchStart) {
                        // Everything before `\K` precedes the reported match start.
                        break;
                    }
                    let sub = self.extract_suffix(item);
                    seq.cross_reverse(&sub, self);
                    if !seq.is_finite() || seq.is_empty() || seq.all_inexact() {
                        break;
                    }
                }
                seq
            }
            Expr::Alt(branches) => {
                if branches.is_empty() {
                    return LiteralSeq::empty();
                }
                let mut acc = self.extract_suffix(&branches[0]);
                for b in &branches[1..] {
                    if !acc.is_finite() {
                        break;
                    }
                    let sub = self.extract_suffix(b);
                    acc.union_with(sub, self);
                }
                acc
            }
            Expr::Repeat { sub, min, max, .. } => self.extract_repeat(sub, *min, *max, true),
        }
    }

    fn extract_repeat(
        &self,
        sub: &Expr,
        min: usize,
        max: Option<usize>,
        reverse: bool,
    ) -> LiteralSeq {
        if min == 0 && max == Some(0) {
            return LiteralSeq::singleton_empty();
        }
        let unit = if reverse {
            self.extract_suffix(sub)
        } else {
            self.extract_prefix(sub)
        };
        if min == 0 {
            if max == Some(1) {
                // `sub?` -> `"" | sub`
                let mut seq = LiteralSeq::singleton_empty();
                seq.union_with(unit, self);
                return seq;
            }
            return LiteralSeq::infinite();
        }
        if !unit.is_finite() {
            return LiteralSeq::infinite();
        }
        let mut seq = LiteralSeq::singleton_empty();
        let reps = min.min(self.limit_repeat);
        for _ in 0..reps {
            if reverse {
                seq.cross_reverse(&unit, self);
            } else {
                seq.cross_forward(&unit, self);
            }
            if !seq.is_finite() || seq.is_empty() || seq.all_inexact() {
                break;
            }
        }
        if min > reps {
            seq.make_inexact();
        }
        match max {
            Some(m) if m == min => seq,
            Some(m) => {
                let extra = (m - min).min(self.limit_repeat);
                let mut opt_unit = LiteralSeq::singleton_empty();
                opt_unit.union_with(unit, self);
                for _ in 0..extra {
                    if !seq.is_finite() || seq.all_inexact() {
                        break;
                    }
                    if reverse {
                        seq.cross_reverse(&opt_unit, self);
                    } else {
                        seq.cross_forward(&opt_unit, self);
                    }
                }
                if m - min > extra {
                    seq.make_inexact();
                }
                seq
            }
            None => {
                seq.make_inexact();
                seq
            }
        }
    }

    fn extract_inner(&self, expr: &Expr) -> LiteralSeq {
        match expr {
            Expr::Empty
            | Expr::Anchor(_)
            | Expr::Lookaround { .. }
            | Expr::ResetMatchStart
            | Expr::Any { .. }
            | Expr::GraphemeCluster
            | Expr::Backref { .. } => LiteralSeq::infinite(),
            Expr::Char { ch, caseless } => self.extract_char(*ch, *caseless),
            Expr::Class(cls) => self.extract_class(cls),
            Expr::Capture { sub, .. } | Expr::Atomic(sub) => self.extract_inner(sub),
            Expr::Alt(branches) => {
                if branches.is_empty() {
                    return LiteralSeq::empty();
                }
                let mut acc = self.extract_inner(&branches[0]);
                for b in &branches[1..] {
                    if !acc.is_finite() {
                        break;
                    }
                    let sub = self.extract_inner(b);
                    acc.union_with(sub, self);
                }
                acc
            }
            Expr::Repeat { sub, min, .. } => {
                if *min == 0 {
                    return LiteralSeq::infinite();
                }
                let pfx = self.extract_prefix(expr);
                let inner = self.extract_inner(sub);
                pick_stronger(pfx, inner)
            }
            Expr::Concat(items) => {
                let mut best = pick_stronger(self.extract_prefix(expr), self.extract_suffix(expr));
                // Scan contiguous runs of items to capture required inner literals (e.g. `.*foo.*`).
                let mut run = LiteralSeq::singleton_empty();
                for item in items {
                    if matches!(item, Expr::Anchor(_) | Expr::Lookaround { .. } | Expr::Empty) {
                        continue;
                    }
                    if matches!(item, Expr::ResetMatchStart) {
                        best = pick_stronger(best, run);
                        run = LiteralSeq::singleton_empty();
                        continue;
                    }
                    // Also consider any self-contained inner literal inside a nested group/alt/repeat.
                    let item_inner = self.extract_inner(item);
                    best = pick_stronger(best, item_inner);

                    let item_pfx = self.extract_prefix(item);
                    if item_pfx.is_finite() && !item_pfx.is_empty() {
                        run.cross_forward(&item_pfx, self);
                        if !run.is_finite() {
                            run = item_pfx;
                        }
                        best = pick_stronger(best, run.clone());
                        if run.all_inexact() {
                            run = LiteralSeq::singleton_empty();
                        }
                    } else {
                        run = LiteralSeq::singleton_empty();
                    }
                }
                best = pick_stronger(best, run);
                best.make_inexact();
                best
            }
        }
    }
}

fn is_pure_ascii_class(cls: &CharClass) -> bool {
    if cls.negated {
        return false;
    }
    cls.items.iter().all(|(_, atom)| match atom {
        ClassAtom::Char(c) => c.is_ascii(),
        ClassAtom::Range(lo, hi) => lo.is_ascii() && hi.is_ascii(),
        ClassAtom::Digit { unicode, negated }
        | ClassAtom::Word { unicode, negated }
        | ClassAtom::Space { unicode, negated } => !*unicode && !*negated,
        ClassAtom::UnicodeProp { .. } => false,
        ClassAtom::Nested(inner) => is_pure_ascii_class(inner),
    })
}

/// Picks the stronger finite literal sequence (higher `min_literal_len`, breaking ties by
/// fewer literals). Returns `infinite()` if neither sequence has `min_literal_len >= 1`.
fn pick_stronger(a: LiteralSeq, b: LiteralSeq) -> LiteralSeq {
    let score = |seq: &LiteralSeq| -> Option<(usize, usize)> {
        let min_len = seq.min_literal_len()?;
        if min_len == 0 {
            return None;
        }
        let count = seq.len()?;
        Some((min_len, usize::MAX - count))
    };
    match (score(&a), score(&b)) {
        (Some(sa), Some(sb)) => {
            if sa >= sb {
                a
            } else {
                b
            }
        }
        (Some(_), None) => a,
        (None, Some(_)) => b,
        (None, None) => LiteralSeq::infinite(),
    }
}
