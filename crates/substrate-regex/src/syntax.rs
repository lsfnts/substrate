//! Regex parser, AST, bytecode compiler, and static ReDoS/SIMD analyzer.

use std::collections::HashMap;

use crate::dfa::{CompiledDfa, FirstByteFinder, Prefilter};
use std::fmt;

use substrate_unicode::{fold_case_simple, gc, lookup_props, matches_unicode_property};

/// Bitflags controlling regex compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct CompileFlags(pub u32);

impl CompileFlags {
    pub const NONE: Self = Self(0);
    /// `(?i)` Unicode 18.0 case folding.
    pub const CASELESS: Self = Self(1 << 0);
    /// `(?m)` `^` and `$` match line boundaries.
    pub const MULTILINE: Self = Self(1 << 1);
    /// `(?s)` `.` matches newlines.
    pub const DOTALL: Self = Self(1 << 2);
    /// `(?x)` ignore unescaped whitespace and `#` comments.
    pub const EXTENDED: Self = Self(1 << 3);
    /// `(?U)` invert default quantifier greediness.
    pub const UNGREEDY: Self = Self(1 << 4);
    /// `(?u)` `\d`, `\w`, `\s`, `\b` use full Unicode 18.0 properties.
    pub const UNICODE_CLASSES: Self = Self(1 << 5);
    /// Allow duplicate named capture groups.
    pub const DUPNAMES: Self = Self(1 << 6);
    /// Treat pattern as a literal string.
    pub const LITERALS_ONLY: Self = Self(1 << 7);
    /// NFD diacritic-stripped + case-folded matching with exact span projection (`"cafe"` matches `"Café"`).
    pub const ACCENT_INSENSITIVE: Self = Self(1 << 8);
    /// UTS #39 confusable-skeleton anti-spoof matching (`"paypal"` matches Cyrillic `"pаypal"`).
    pub const CONFUSABLE_AWARE: Self = Self(1 << 9);
    /// UTS #18 Level 2 NFD canonical equivalence matching (`"café"` <-> `"cafe\u{0301}"`).
    pub const CANONICAL_EQUIVALENT: Self = Self(1 << 10);

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

impl std::ops::BitOr for CompileFlags {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl std::ops::BitOrAssign for CompileFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

/// Regex compilation or execution error code.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ErrorCode {
    Ok,
    EmptyPattern,
    SyntaxError,
    UnmatchedParen,
    UnclosedCharClass,
    InvalidEscape,
    InvalidQuantifier,
    InvalidProperty,
    InvalidGroupName,
    InvalidBackreference,
    PatternTooComplex,
    StepLimitExceeded,
    UnknownSubstitutionGroup,
}

/// Detailed regex compile or substitution error.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexError {
    pub code: ErrorCode,
    pub offset: usize,
    pub message: String,
}

impl RegexError {
    pub(crate) fn new(code: ErrorCode, offset: usize, message: impl Into<String>) -> Self {
        Self {
            code,
            offset,
            message: message.into(),
        }
    }
}

impl fmt::Display for RegexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.message.is_empty() {
            write!(f, "regex error {:?} at offset {}", self.code, self.offset)
        } else {
            write!(f, "{} (at offset {})", self.message, self.offset)
        }
    }
}

impl std::error::Error for RegexError {}

/// Static analysis report produced at compile time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegexAnalysis {
    /// `true` when executed by the $O(N \cdot M)$ PikeVM (mathematically ReDoS-immune).
    pub is_linear_time: bool,
    pub has_backreferences: bool,
    pub has_lookaround: bool,
    pub has_atomic_or_possessive: bool,
    pub has_unicode_props: bool,
    pub is_start_anchored: bool,
    pub has_simd_prefilter: bool,
    pub has_teddy_prefilter: bool,
    /// `0` = mathematically safe (PikeVM), `1..=100` = Tier-2 risk estimate.
    pub redos_risk_score: u8,
    pub group_count: u32,
    pub instruction_count: u32,
    pub min_match_length: u32,
    pub flags: CompileFlags,
    pub literal_prefix: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AnchorKind {
    StartText,
    EndText,
    EndTextOrNewline,
    StartLine,
    EndLine,
    WordBoundary { unicode: bool, negated: bool },
    GraphemeBoundary { negated: bool },
    UnicodeWordBoundary { negated: bool },
    SentenceBoundary { negated: bool },
    LineBoundary { negated: bool },
}

#[derive(Debug, Clone)]
pub(crate) enum ClassAtom {
    Char(char),
    Range(char, char),
    Digit { unicode: bool, negated: bool },
    Word { unicode: bool, negated: bool },
    Space { unicode: bool, negated: bool },
    UnicodeProp { name: String, negated: bool },
    Nested(CharClass),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ClassOp {
    Union,
    Intersect,
    Subtract,
    SymDiff,
}

#[derive(Debug, Clone)]
pub(crate) struct CharClass {
    pub negated: bool,
    pub caseless: bool,
    pub items: Vec<(ClassOp, ClassAtom)>,
}

impl CharClass {
    pub(crate) fn matches(&self, ch: char) -> bool {
        let mut acc = false;
        let ch_fold = if self.caseless { fold_case_simple(ch) } else { ch };
        for (op, atom) in &self.items {
            let m = atom_matches(atom, ch, ch_fold, self.caseless);
            acc = match op {
                ClassOp::Union => acc || m,
                ClassOp::Intersect => acc && m,
                ClassOp::Subtract => acc && !m,
                ClassOp::SymDiff => acc ^ m,
            };
        }
        if self.negated { !acc } else { acc }
    }

    /// Evaluates this character class against a single invalid UTF-8 byte.
    ///
    /// An invalid UTF-8 byte is never a Unicode scalar value, so positive
    /// character/range/digit/word/space/property atoms do not match it, while
    /// negated atoms (`\D`, `\W`, `\S`, `\P{...}`) and negated classes (`[^...]`) do.
    pub(crate) fn matches_invalid_byte(&self) -> bool {
        let mut acc = false;
        for (op, atom) in &self.items {
            let m = atom_matches_invalid_byte(atom);
            acc = match op {
                ClassOp::Union => acc || m,
                ClassOp::Intersect => acc && m,
                ClassOp::Subtract => acc && !m,
                ClassOp::SymDiff => acc ^ m,
            };
        }
        if self.negated { !acc } else { acc }
    }
}

#[inline]
pub(crate) fn is_word_char(ch: char, unicode: bool) -> bool {
    if !unicode {
        return ch.is_ascii_alphanumeric() || ch == '_';
    }
    if (ch as u32) < 0x80 {
        return ch.is_ascii_alphanumeric() || ch == '_';
    }
    let p = lookup_props(ch);
    p.is_alphabetic()
        || p.gc == gc::ND
        || p.gc == gc::PC
        || p.gc == gc::MN
        || p.gc == gc::MC
        || ch == '\u{200C}'
        || ch == '\u{200D}'
}

#[inline]
pub(crate) fn is_digit_char(ch: char, unicode: bool) -> bool {
    if !unicode {
        ch.is_ascii_digit()
    } else {
        ch.is_ascii_digit() || lookup_props(ch).gc == gc::ND
    }
}

#[inline]
pub(crate) fn is_space_char(ch: char, unicode: bool) -> bool {
    if !unicode {
        matches!(ch, ' ' | '\t' | '\n' | '\r' | '\x0B' | '\x0C')
    } else {
        lookup_props(ch).is_whitespace()
    }
}

fn atom_matches(atom: &ClassAtom, ch: char, ch_fold: char, caseless: bool) -> bool {
    match atom {
        ClassAtom::Char(c) => {
            if caseless {
                fold_case_simple(*c) == ch_fold
            } else {
                *c == ch
            }
        }
        ClassAtom::Range(lo, hi) => {
            if !caseless {
                ch >= *lo && ch <= *hi
            } else if ch >= *lo && ch <= *hi {
                true
            } else {
                let lf = fold_case_simple(*lo);
                let hf = fold_case_simple(*hi);
                (ch_fold >= lf && ch_fold <= hf)
                    || (ch.is_ascii_alphabetic()
                        && lo.is_ascii()
                        && hi.is_ascii()
                        && (ch.to_ascii_lowercase() >= *lo && ch.to_ascii_lowercase() <= *hi
                            || ch.to_ascii_uppercase() >= *lo && ch.to_ascii_uppercase() <= *hi))
            }
        }
        ClassAtom::Digit { unicode, negated } => is_digit_char(ch, *unicode) ^ *negated,
        ClassAtom::Word { unicode, negated } => is_word_char(ch, *unicode) ^ *negated,
        ClassAtom::Space { unicode, negated } => is_space_char(ch, *unicode) ^ *negated,
        ClassAtom::UnicodeProp { name, negated } => {
            matches_unicode_property(name, ch).unwrap_or(false) ^ *negated
        }
        ClassAtom::Nested(cls) => cls.matches(ch),
    }
}

fn atom_matches_invalid_byte(atom: &ClassAtom) -> bool {
    match atom {
        ClassAtom::Char(_) | ClassAtom::Range(_, _) => false,
        ClassAtom::Digit { negated, .. }
        | ClassAtom::Word { negated, .. }
        | ClassAtom::Space { negated, .. }
        | ClassAtom::UnicodeProp { negated, .. } => *negated,
        ClassAtom::Nested(cls) => cls.matches_invalid_byte(),
    }
}

/// Compiled bytecode instruction for both Tier-1 PikeVM and Tier-2 Backtracking VM.
#[derive(Debug, Clone)]
pub(crate) enum Inst {
    Char { ch: char, caseless: bool },
    Any { dotall: bool },
    Class(CharClass),
    GraphemeCluster,
    Anchor(AnchorKind),
    Save(usize),
    Split { primary: usize, secondary: usize },
    Jump(usize),
    Match,
    // Tier-2 instructions
    Backref { group: usize, caseless: bool },
    Lookaround { positive: bool, behind: bool, sub: Program },
    Atomic { sub: Program },
    ResetMatchStart,
}

#[derive(Debug, Clone)]
pub(crate) struct Program {
    pub insts: Vec<Inst>,
    pub group_count: u32,
    pub named_groups: HashMap<String, usize>,
    pub analysis: RegexAnalysis,
    pub prefilter: Prefilter,
    pub dfa: Option<CompiledDfa>,
}

// =============================================================================
// AST
// =============================================================================

#[derive(Debug, Clone)]
pub(crate) enum Expr {
    Empty,
    Char { ch: char, caseless: bool },
    Any { dotall: bool },
    Class(CharClass),
    GraphemeCluster,
    Anchor(AnchorKind),
    Backref { group: usize, caseless: bool },
    ResetMatchStart,
    Concat(Vec<Expr>),
    Alt(Vec<Expr>),
    Repeat {
        sub: Box<Expr>,
        min: usize,
        max: Option<usize>,
        greedy: bool,
        possessive: bool,
    },
    Capture { index: usize, sub: Box<Expr> },
    Atomic(Box<Expr>),
    Lookaround { positive: bool, behind: bool, sub: Box<Expr> },
}

// =============================================================================
// Recursive-descent parser
// =============================================================================

struct Parser<'a> {
    chars: Vec<(usize, char)>,
    pos: usize,
    flags: CompileFlags,
    group_count: u32,
    named_groups: HashMap<String, usize>,
    has_backrefs: bool,
    has_lookaround: bool,
    has_atomic: bool,
    depth: usize,
    has_unicode_props: bool,
    _src: &'a str,
}

impl<'a> Parser<'a> {
    fn new(pattern: &'a str, flags: CompileFlags) -> Self {
        Self {
            chars: pattern.char_indices().collect(),
            pos: 0,
            flags,
            group_count: 0,
            named_groups: HashMap::new(),
            has_backrefs: false,
            has_lookaround: false,
            has_atomic: false,
            depth: 0,
            has_unicode_props: false,
            _src: pattern,
        }
    }

    #[inline]
    fn byte_offset(&self) -> usize {
        self.chars
            .get(self.pos)
            .map(|&(off, _)| off)
            .unwrap_or(self._src.len())
    }

    #[inline]
    fn peek(&self) -> Option<char> {
        self.chars.get(self.pos).map(|&(_, c)| c)
    }

    #[inline]
    fn peek_n(&self, n: usize) -> Option<char> {
        self.chars.get(self.pos + n).map(|&(_, c)| c)
    }

    #[inline]
    fn next_char(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.pos += 1;
        Some(c)
    }

    fn skip_extended_ws(&mut self) {
        if !self.flags.contains(CompileFlags::EXTENDED) {
            return;
        }
        while let Some(c) = self.peek() {
            if c.is_ascii_whitespace() {
                self.pos += 1;
            } else if c == '#' {
                while let Some(ch) = self.next_char() {
                    if ch == '\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn parse_alt(&mut self) -> Result<Expr, RegexError> {
        let mut branches = vec![self.parse_concat()?];
        while self.peek() == Some('|') {
            self.pos += 1;
            branches.push(self.parse_concat()?);
        }
        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            Ok(Expr::Alt(branches))
        }
    }

    fn parse_concat(&mut self) -> Result<Expr, RegexError> {
        let mut items = Vec::new();
        loop {
            self.skip_extended_ws();
            match self.peek() {
                None | Some('|') | Some(')') => break,
                _ => {
                    let atom = self.parse_quantified()?;
                    if !matches!(atom, Expr::Empty) {
                        items.push(atom);
                    }
                }
            }
        }
        match items.len() {
            0 => Ok(Expr::Empty),
            1 => Ok(items.pop().unwrap()),
            _ => Ok(Expr::Concat(items)),
        }
    }

    fn parse_quantified(&mut self) -> Result<Expr, RegexError> {
        let mut expr = self.parse_atom()?;
        loop {
            self.skip_extended_ws();
            let q = match self.peek() {
                Some('*') => {
                    self.pos += 1;
                    (0usize, None)
                }
                Some('+') => {
                    self.pos += 1;
                    (1usize, None)
                }
                Some('?') => {
                    self.pos += 1;
                    (0usize, Some(1usize))
                }
                Some('{') => {
                    if let Some(bounds) = self.try_parse_brace_quantifier()? {
                        bounds
                    } else {
                        break;
                    }
                }
                _ => break,
            };
            let mut greedy = !self.flags.contains(CompileFlags::UNGREEDY);
            let mut possessive = false;
            if self.peek() == Some('?') {
                self.pos += 1;
                greedy = !greedy;
            } else if self.peek() == Some('+') {
                self.pos += 1;
                possessive = true;
                self.has_atomic = true;
            }
            expr = Expr::Repeat {
                sub: Box::new(expr),
                min: q.0,
                max: q.1,
                greedy,
                possessive,
            };
        }
        Ok(expr)
    }

    fn try_parse_brace_quantifier(&mut self) -> Result<Option<(usize, Option<usize>)>, RegexError> {
        let save = self.pos;
        self.pos += 1; // '{'
        let min = match self.parse_uint() {
            Some(n) => n,
            None => {
                self.pos = save;
                return Ok(None);
            }
        };
        let max = if self.peek() == Some(',') {
            self.pos += 1;
            if self.peek() == Some('}') {
                None
            } else {
                match self.parse_uint() {
                    Some(m) => {
                        if m < min {
                            return Err(RegexError::new(
                                ErrorCode::InvalidQuantifier,
                                self.byte_offset(),
                                "quantifier max < min",
                            ));
                        }
                        Some(m)
                    }
                    None => {
                        self.pos = save;
                        return Ok(None);
                    }
                }
            }
        } else {
            Some(min)
        };
        if self.peek() != Some('}') {
            self.pos = save;
            return Ok(None);
        }
        self.pos += 1;
        if min > 10_000 || max.is_some_and(|m| m > 10_000) {
            return Err(RegexError::new(
                ErrorCode::PatternTooComplex,
                self.byte_offset(),
                "quantifier bound too large",
            ));
        }
        Ok(Some((min, max)))
    }

    fn parse_uint(&mut self) -> Option<usize> {
        let mut val: usize = 0;
        let mut any = false;
        while let Some(c) = self.peek() {
            if let Some(d) = c.to_digit(10) {
                any = true;
                val = val.saturating_mul(10).saturating_add(d as usize);
                self.pos += 1;
            } else {
                break;
            }
        }
        if any { Some(val) } else { None }
    }

    fn parse_atom(&mut self) -> Result<Expr, RegexError> {
        let off = self.byte_offset();
        let ch = match self.next_char() {
            Some(c) => c,
            None => return Ok(Expr::Empty),
        };
        match ch {
            '.' => Ok(Expr::Any {
                dotall: self.flags.contains(CompileFlags::DOTALL),
            }),
            '^' => Ok(Expr::Anchor(if self.flags.contains(CompileFlags::MULTILINE) {
                AnchorKind::StartLine
            } else {
                AnchorKind::StartText
            })),
            '$' => Ok(Expr::Anchor(if self.flags.contains(CompileFlags::MULTILINE) {
                AnchorKind::EndLine
            } else {
                AnchorKind::EndText
            })),
            '[' => Ok(Expr::Class(self.parse_char_class()?)),
            '(' => self.parse_group(off),
            '\\' => self.parse_escape(off),
            '*' | '+' | '?' => Err(RegexError::new(
                ErrorCode::InvalidQuantifier,
                off,
                format!("nothing to repeat before '{ch}'"),
            )),
            other => Ok(Expr::Char {
                ch: other,
                caseless: self.flags.contains(CompileFlags::CASELESS),
            }),
        }
    }

    fn parse_group(&mut self, open_off: usize) -> Result<Expr, RegexError> {
        if self.depth >= 128 {
            return Err(RegexError::new(
                ErrorCode::PatternTooComplex,
                open_off,
                "maximum group nesting depth exceeded",
            ));
        }
        self.depth += 1;
        let res = self.parse_group_inner(open_off);
        self.depth -= 1;
        res
    }

    fn parse_group_inner(&mut self, open_off: usize) -> Result<Expr, RegexError> {
        if self.peek() != Some('?') {
            self.group_count += 1;
            let idx = self.group_count as usize;
            let sub = self.parse_alt()?;
            if self.next_char() != Some(')') {
                return Err(RegexError::new(
                    ErrorCode::UnmatchedParen,
                    open_off,
                    "unclosed capture group '('",
                ));
            }
            return Ok(Expr::Capture {
                index: idx,
                sub: Box::new(sub),
            });
        }
        self.pos += 1; // consume '?'
        match self.peek() {
            Some(':') => {
                self.pos += 1;
                let sub = self.parse_alt()?;
                if self.next_char() != Some(')') {
                    return Err(RegexError::new(ErrorCode::UnmatchedParen, open_off, "unclosed '(?:'"));
                }
                Ok(sub)
            }
            Some('>') => {
                self.pos += 1;
                self.has_atomic = true;
                let sub = self.parse_alt()?;
                if self.next_char() != Some(')') {
                    return Err(RegexError::new(ErrorCode::UnmatchedParen, open_off, "unclosed '(?>'"));
                }
                Ok(Expr::Atomic(Box::new(sub)))
            }
            Some('=') | Some('!') => {
                let positive = self.next_char() == Some('=');
                self.has_lookaround = true;
                let sub = self.parse_alt()?;
                if self.next_char() != Some(')') {
                    return Err(RegexError::new(ErrorCode::UnmatchedParen, open_off, "unclosed lookahead"));
                }
                Ok(Expr::Lookaround {
                    positive,
                    behind: false,
                    sub: Box::new(sub),
                })
            }
            Some('<') => {
                self.pos += 1;
                match self.peek() {
                    Some('=') | Some('!') => {
                        let positive = self.next_char() == Some('=');
                        self.has_lookaround = true;
                        let sub = self.parse_alt()?;
                        if self.next_char() != Some(')') {
                            return Err(RegexError::new(ErrorCode::UnmatchedParen, open_off, "unclosed lookbehind"));
                        }
                        Ok(Expr::Lookaround {
                            positive,
                            behind: true,
                            sub: Box::new(sub),
                        })
                    }
                    _ => self.parse_named_group(open_off, '>'),
                }
            }
            Some('P') if self.peek_n(1) == Some('<') => {
                self.pos += 2;
                self.parse_named_group(open_off, '>')
            }
            Some('#') => {
                // (?# comment )
                self.pos += 1;
                while let Some(c) = self.next_char() {
                    if c == ')' {
                        return Ok(Expr::Empty);
                    }
                }
                Err(RegexError::new(ErrorCode::UnmatchedParen, open_off, "unclosed comment"))
            }
            _ => {
                // Inline flags (?imsxUu-imsxUu) or (?i:...)
                let saved_flags = self.flags;
                let mut neg = false;
                while let Some(c) = self.peek() {
                    match c {
                        '-' => {
                            neg = true;
                            self.pos += 1;
                        }
                        'i' | 'm' | 's' | 'x' | 'U' | 'u' => {
                            let bit = match c {
                                'i' => CompileFlags::CASELESS,
                                'm' => CompileFlags::MULTILINE,
                                's' => CompileFlags::DOTALL,
                                'x' => CompileFlags::EXTENDED,
                                'U' => CompileFlags::UNGREEDY,
                                'u' => CompileFlags::UNICODE_CLASSES,
                                _ => unreachable!(),
                            };
                            if neg {
                                self.flags.0 &= !bit.0;
                            } else {
                                self.flags |= bit;
                            }
                            self.pos += 1;
                        }
                        ')' => {
                            self.pos += 1;
                            return Ok(Expr::Empty);
                        }
                        ':' => {
                            self.pos += 1;
                            let sub = self.parse_alt()?;
                            self.flags = saved_flags;
                            if self.next_char() != Some(')') {
                                return Err(RegexError::new(ErrorCode::UnmatchedParen, open_off, "unclosed flag group"));
                            }
                            return Ok(sub);
                        }
                        _ => {
                            return Err(RegexError::new(
                                ErrorCode::SyntaxError,
                                self.byte_offset(),
                                format!("invalid group modifier '{c}'"),
                            ));
                        }
                    }
                }
                Err(RegexError::new(ErrorCode::UnmatchedParen, open_off, "unclosed flag group"))
            }
        }
    }

    fn parse_named_group(&mut self, open_off: usize, term: char) -> Result<Expr, RegexError> {
        let mut name = String::new();
        while let Some(c) = self.next_char() {
            if c == term {
                break;
            }
            if !(c.is_ascii_alphanumeric() || c == '_') {
                return Err(RegexError::new(
                    ErrorCode::InvalidGroupName,
                    self.byte_offset(),
                    format!("invalid character '{c}' in group name"),
                ));
            }
            name.push(c);
        }
        if name.is_empty() {
            return Err(RegexError::new(
                ErrorCode::InvalidGroupName,
                open_off,
                "empty group name",
            ));
        }
        self.group_count += 1;
        let idx = self.group_count as usize;
        if self.named_groups.contains_key(&name) && !self.flags.contains(CompileFlags::DUPNAMES) {
            return Err(RegexError::new(
                ErrorCode::InvalidGroupName,
                open_off,
                format!("duplicate group name '{name}'"),
            ));
        }
        self.named_groups.entry(name).or_insert(idx);
        let sub = self.parse_alt()?;
        if self.next_char() != Some(')') {
            return Err(RegexError::new(ErrorCode::UnmatchedParen, open_off, "unclosed named group"));
        }
        Ok(Expr::Capture {
            index: idx,
            sub: Box::new(sub),
        })
    }

    fn parse_escape(&mut self, off: usize) -> Result<Expr, RegexError> {
        let ch = match self.next_char() {
            Some(c) => c,
            None => {
                return Err(RegexError::new(
                    ErrorCode::InvalidEscape,
                    off,
                    "trailing backslash",
                ));
            }
        };
        let unicode = self.flags.contains(CompileFlags::UNICODE_CLASSES);
        let caseless = self.flags.contains(CompileFlags::CASELESS);
        match ch {
            'A' => Ok(Expr::Anchor(AnchorKind::StartText)),
            'z' => Ok(Expr::Anchor(AnchorKind::EndText)),
            'Z' => Ok(Expr::Anchor(AnchorKind::EndTextOrNewline)),
            'b' | 'B' => {
                let negated = ch == 'B';
                if self.peek() == Some('{') {
                    self.pos += 1;
                    let kind = self.read_until_brace(off)?;
                    self.has_unicode_props = true;
                    return match kind.as_str() {
                        "g" => Ok(Expr::Anchor(AnchorKind::GraphemeBoundary { negated })),
                        "w" => Ok(Expr::Anchor(AnchorKind::UnicodeWordBoundary { negated })),
                        "s" => Ok(Expr::Anchor(AnchorKind::SentenceBoundary { negated })),
                        "l" => Ok(Expr::Anchor(AnchorKind::LineBoundary { negated })),
                        _ => Err(RegexError::new(
                            ErrorCode::InvalidEscape,
                            off,
                            format!("unknown boundary \\{ch}{{{kind}}}"),
                        )),
                    };
                }
                Ok(Expr::Anchor(AnchorKind::WordBoundary { unicode, negated }))
            }
            'X' => {
                self.has_unicode_props = true;
                Ok(Expr::GraphemeCluster)
            }
            'K' => {
                self.has_atomic = true;
                Ok(Expr::ResetMatchStart)
            }
            'd' | 'D' => Ok(Expr::Class(CharClass {
                negated: false,
                caseless: false,
                items: vec![(
                    ClassOp::Union,
                    ClassAtom::Digit {
                        unicode,
                        negated: ch == 'D',
                    },
                )],
            })),
            'w' | 'W' => Ok(Expr::Class(CharClass {
                negated: false,
                caseless: false,
                items: vec![(
                    ClassOp::Union,
                    ClassAtom::Word {
                        unicode,
                        negated: ch == 'W',
                    },
                )],
            })),
            's' | 'S' => Ok(Expr::Class(CharClass {
                negated: false,
                caseless: false,
                items: vec![(
                    ClassOp::Union,
                    ClassAtom::Space {
                        unicode,
                        negated: ch == 'S',
                    },
                )],
            })),
            'p' | 'P' => {
                let negated = ch == 'P';
                let name = if self.peek() == Some('{') {
                    self.pos += 1;
                    self.read_until_brace(off)?
                } else {
                    self.next_char()
                        .ok_or_else(|| RegexError::new(ErrorCode::InvalidProperty, off, "missing property name"))?
                        .to_string()
                };
                if matches_unicode_property(&name, 'a').is_none() {
                    return Err(RegexError::new(
                        ErrorCode::InvalidProperty,
                        off,
                        format!("unknown Unicode property '{name}'"),
                    ));
                }
                self.has_unicode_props = true;
                Ok(Expr::Class(CharClass {
                    negated: false,
                    caseless: false,
                    items: vec![(ClassOp::Union, ClassAtom::UnicodeProp { name, negated })],
                }))
            }
            'k' if self.peek() == Some('<') => {
                self.pos += 1;
                let mut name = String::new();
                while let Some(c) = self.next_char() {
                    if c == '>' {
                        break;
                    }
                    name.push(c);
                }
                let idx = *self.named_groups.get(&name).ok_or_else(|| {
                    RegexError::new(
                        ErrorCode::InvalidBackreference,
                        off,
                        format!("unknown named backreference '{name}'"),
                    )
                })?;
                self.has_backrefs = true;
                Ok(Expr::Backref { group: idx, caseless })
            }
            '1'..='9' => {
                let mut num = (ch as u8 - b'0') as usize;
                while let Some(d) = self.peek().and_then(|c| c.to_digit(10)) {
                    let next = num * 10 + d as usize;
                    if next <= self.group_count as usize {
                        num = next;
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                self.has_backrefs = true;
                Ok(Expr::Backref { group: num, caseless })
            }
            'Q' => {
                let mut lit = Vec::new();
                while let Some(c) = self.next_char() {
                    if c == '\\' && self.peek() == Some('E') {
                        self.pos += 1;
                        break;
                    }
                    lit.push(Expr::Char { ch: c, caseless });
                }
                Ok(Expr::Concat(lit))
            }
            _ => {
                let c = self.parse_char_escape(ch, off)?;
                Ok(Expr::Char { ch: c, caseless })
            }
        }
    }

    fn parse_char_escape(&mut self, ch: char, off: usize) -> Result<char, RegexError> {
        match ch {
            'n' => Ok('\n'),
            'r' => Ok('\r'),
            't' => Ok('\t'),
            'f' => Ok('\x0C'),
            'v' => Ok('\x0B'),
            'a' => Ok('\x07'),
            'e' => Ok('\x1B'),
            '0' => Ok('\0'),
            'x' => {
                let val = if self.peek() == Some('{') {
                    self.pos += 1;
                    let hex = self.read_until_brace(off)?;
                    u32::from_str_radix(&hex, 16)
                        .map_err(|_| RegexError::new(ErrorCode::InvalidEscape, off, "invalid \\x{...}"))?
                } else {
                    self.read_hex_digits(2, off)?
                };
                char::from_u32(val)
                    .ok_or_else(|| RegexError::new(ErrorCode::InvalidEscape, off, "invalid scalar value"))
            }
            'u' => {
                let val = if self.peek() == Some('{') {
                    self.pos += 1;
                    let hex = self.read_until_brace(off)?;
                    u32::from_str_radix(&hex, 16)
                        .map_err(|_| RegexError::new(ErrorCode::InvalidEscape, off, "invalid \\u{...}"))?
                } else {
                    self.read_hex_digits(4, off)?
                };
                char::from_u32(val)
                    .ok_or_else(|| RegexError::new(ErrorCode::InvalidEscape, off, "invalid scalar value"))
            }
            other => Ok(other),
        }
    }

    fn read_hex_digits(&mut self, count: usize, off: usize) -> Result<u32, RegexError> {
        let mut val = 0u32;
        for _ in 0..count {
            let c = self
                .next_char()
                .ok_or_else(|| RegexError::new(ErrorCode::InvalidEscape, off, "incomplete hex escape"))?;
            let d = c
                .to_digit(16)
                .ok_or_else(|| RegexError::new(ErrorCode::InvalidEscape, off, "invalid hex digit"))?;
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn read_until_brace(&mut self, off: usize) -> Result<String, RegexError> {
        let mut s = String::new();
        while let Some(c) = self.next_char() {
            if c == '}' {
                return Ok(s);
            }
            s.push(c);
        }
        Err(RegexError::new(ErrorCode::InvalidEscape, off, "unclosed '{'"))
    }

    fn parse_char_class(&mut self) -> Result<CharClass, RegexError> {
        let start_off = self.byte_offset();
        let negated = if self.peek() == Some('^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut items: Vec<(ClassOp, ClassAtom)> = Vec::new();
        let mut pending_op = ClassOp::Union;
        let mut first = true;

        while let Some(c) = self.peek() {
            if c == ']' && !first {
                self.pos += 1;
                return Ok(CharClass {
                    negated,
                    caseless: self.flags.contains(CompileFlags::CASELESS),
                    items,
                });
            }
            first = false;

            // Nested set algebra operators: --, &&, ~~
            if !items.is_empty() && self.peek_n(1) == Some(c) && matches!(c, '-' | '&' | '~') {
                pending_op = match c {
                    '-' => ClassOp::Subtract,
                    '&' => ClassOp::Intersect,
                    '~' => ClassOp::SymDiff,
                    _ => unreachable!(),
                };
                self.pos += 2;
                continue;
            }

            // Nested character class [...]
            if c == '[' && self.peek_n(1) != Some(':') {
                self.pos += 1;
                let nested = self.parse_char_class()?;
                items.push((pending_op, ClassAtom::Nested(nested)));
                pending_op = ClassOp::Union;
                continue;
            }

            let atom = self.parse_class_atom()?;
            if let ClassAtom::Char(lo) = atom {
                if self.peek() == Some('-') && self.peek_n(1) != Some(']') && self.peek_n(1) != Some('-') {
                    self.pos += 1;
                    let hi_atom = self.parse_class_atom()?;
                    if let ClassAtom::Char(hi) = hi_atom {
                        if hi < lo {
                            return Err(RegexError::new(
                                ErrorCode::SyntaxError,
                                self.byte_offset(),
                                "reversed character class range",
                            ));
                        }
                        items.push((pending_op, ClassAtom::Range(lo, hi)));
                        pending_op = ClassOp::Union;
                        continue;
                    } else {
                        items.push((pending_op, ClassAtom::Char(lo)));
                        items.push((ClassOp::Union, ClassAtom::Char('-')));
                        items.push((ClassOp::Union, hi_atom));
                        pending_op = ClassOp::Union;
                        continue;
                    }
                }
            }
            items.push((pending_op, atom));
            pending_op = ClassOp::Union;
        }
        Err(RegexError::new(
            ErrorCode::UnclosedCharClass,
            start_off,
            "unclosed character class '['",
        ))
    }

    fn parse_class_atom(&mut self) -> Result<ClassAtom, RegexError> {
        let off = self.byte_offset();
        let ch = self
            .next_char()
            .ok_or_else(|| RegexError::new(ErrorCode::UnclosedCharClass, off, "unclosed '['"))?;
        if ch != '\\' {
            return Ok(ClassAtom::Char(ch));
        }
        let esc = self
            .next_char()
            .ok_or_else(|| RegexError::new(ErrorCode::InvalidEscape, off, "trailing backslash"))?;
        let unicode = self.flags.contains(CompileFlags::UNICODE_CLASSES);
        match esc {
            'd' | 'D' => Ok(ClassAtom::Digit { unicode, negated: esc == 'D' }),
            'w' | 'W' => Ok(ClassAtom::Word { unicode, negated: esc == 'W' }),
            's' | 'S' => Ok(ClassAtom::Space { unicode, negated: esc == 'S' }),
            'p' | 'P' => {
                let negated = esc == 'P';
                let name = if self.peek() == Some('{') {
                    self.pos += 1;
                    self.read_until_brace(off)?
                } else {
                    self.next_char()
                        .ok_or_else(|| RegexError::new(ErrorCode::InvalidProperty, off, "missing property"))?
                        .to_string()
                };
                if matches_unicode_property(&name, 'a').is_none() {
                    return Err(RegexError::new(
                        ErrorCode::InvalidProperty,
                        off,
                        format!("unknown Unicode property '{name}'"),
                    ));
                }
                self.has_unicode_props = true;
                Ok(ClassAtom::UnicodeProp { name, negated })
            }
            _ => Ok(ClassAtom::Char(self.parse_char_escape(esc, off)?)),
        }
    }
}

// =============================================================================
// Bytecode Compiler & Static Analyzer
// =============================================================================

fn emit_expr(expr: &Expr, insts: &mut Vec<Inst>) {
    match expr {
        Expr::Empty => {}
        Expr::Char { ch, caseless } => insts.push(Inst::Char { ch: *ch, caseless: *caseless }),
        Expr::Any { dotall } => insts.push(Inst::Any { dotall: *dotall }),
        Expr::Class(cls) => insts.push(Inst::Class(cls.clone())),
        Expr::GraphemeCluster => insts.push(Inst::GraphemeCluster),
        Expr::Anchor(a) => insts.push(Inst::Anchor(*a)),
        Expr::Backref { group, caseless } => insts.push(Inst::Backref { group: *group, caseless: *caseless }),
        Expr::ResetMatchStart => insts.push(Inst::ResetMatchStart),
        Expr::Concat(items) => {
            for item in items {
                emit_expr(item, insts);
            }
        }
        Expr::Alt(branches) => {
            if branches.is_empty() {
                return;
            }
            let mut jumps = Vec::with_capacity(branches.len());
            for (i, b) in branches.iter().enumerate() {
                if i + 1 < branches.len() {
                    let split_pc = insts.len();
                    insts.push(Inst::Split { primary: split_pc + 1, secondary: 0 });
                    emit_expr(b, insts);
                    let jmp_pc = insts.len();
                    insts.push(Inst::Jump(0));
                    jumps.push(jmp_pc);
                    let next_pc = insts.len();
                    if let Inst::Split { secondary, .. } = &mut insts[split_pc] {
                        *secondary = next_pc;
                    }
                } else {
                    emit_expr(b, insts);
                }
            }
            let end_pc = insts.len();
            for j in jumps {
                if let Inst::Jump(target) = &mut insts[j] {
                    *target = end_pc;
                }
            }
        }
        Expr::Repeat { sub, min, max, greedy, possessive } => {
            if *possessive {
                // Wrap the entire quantified expression in an Atomic subprogram
                let mut sub_insts = Vec::new();
                let non_poss = Expr::Repeat {
                    sub: sub.clone(),
                    min: *min,
                    max: *max,
                    greedy: *greedy,
                    possessive: false,
                };
                emit_expr(&non_poss, &mut sub_insts);
                sub_insts.push(Inst::Match);
                let sub_prog = Program {
                    insts: sub_insts,
                    group_count: 0,
                    named_groups: HashMap::new(),
                    analysis: dummy_analysis(),
                    prefilter: Prefilter::None,
                    dfa: None,
                };
                insts.push(Inst::Atomic { sub: sub_prog });
                return;
            }
            for _ in 0..*min {
                emit_expr(sub, insts);
            }
            match max {
                None => {
                    let loop_start = insts.len();
                    insts.push(Inst::Split { primary: 0, secondary: 0 });
                    let body_start = insts.len();
                    emit_expr(sub, insts);
                    insts.push(Inst::Jump(loop_start));
                    let after = insts.len();
                    insts[loop_start] = if *greedy {
                        Inst::Split { primary: body_start, secondary: after }
                    } else {
                        Inst::Split { primary: after, secondary: body_start }
                    };
                }
                Some(m) => {
                    for _ in *min..*m {
                        let split_pc = insts.len();
                        insts.push(Inst::Split { primary: 0, secondary: 0 });
                        let body_start = insts.len();
                        emit_expr(sub, insts);
                        let after = insts.len();
                        insts[split_pc] = if *greedy {
                            Inst::Split { primary: body_start, secondary: after }
                        } else {
                            Inst::Split { primary: after, secondary: body_start }
                        };
                    }
                }
            }
        }
        Expr::Capture { index, sub } => {
            insts.push(Inst::Save(index * 2));
            emit_expr(sub, insts);
            insts.push(Inst::Save(index * 2 + 1));
        }
        Expr::Atomic(sub) => {
            let mut sub_insts = Vec::new();
            emit_expr(sub, &mut sub_insts);
            sub_insts.push(Inst::Match);
            insts.push(Inst::Atomic {
                sub: Program {
                    insts: sub_insts,
                    group_count: 0,
                    named_groups: HashMap::new(),
                    analysis: dummy_analysis(),
                    prefilter: Prefilter::None,
                    dfa: None,
                },
            });
        }
        Expr::Lookaround { positive, behind, sub } => {
            let mut sub_insts = Vec::new();
            emit_expr(sub, &mut sub_insts);
            sub_insts.push(Inst::Match);
            insts.push(Inst::Lookaround {
                positive: *positive,
                behind: *behind,
                sub: Program {
                    insts: sub_insts,
                    group_count: 0,
                    named_groups: HashMap::new(),
                    analysis: dummy_analysis(),
                    prefilter: Prefilter::None,
                    dfa: None,
                },
            });
        }
    }
}

fn dummy_analysis() -> RegexAnalysis {
    RegexAnalysis {
        is_linear_time: false,
        has_backreferences: false,
        has_lookaround: false,
        has_atomic_or_possessive: false,
        has_unicode_props: false,
        is_start_anchored: false,
        has_simd_prefilter: false,
        has_teddy_prefilter: false,
        redos_risk_score: 0,
        group_count: 0,
        instruction_count: 0,
        min_match_length: 0,
        flags: CompileFlags::NONE,
        literal_prefix: String::new(),
    }
}

fn extract_literal_prefix(expr: &Expr, out: &mut String, caseless_out: &mut Option<bool>) {
    match expr {
        Expr::Char { ch, caseless } => {
            if let Some(prev) = *caseless_out {
                if prev != *caseless {
                    return;
                }
            } else {
                *caseless_out = Some(*caseless);
            }
            out.push(*ch);
        }
        Expr::Concat(items) => {
            for item in items {
                let before = out.len();
                match item {
                    Expr::Anchor(AnchorKind::StartText) if out.is_empty() => continue,
                    Expr::Char { .. } | Expr::Capture { .. } | Expr::Concat(_) => {
                        extract_literal_prefix(item, out, caseless_out);
                        if out.len() == before {
                            break;
                        }
                    }
                    _ => break,
                }
            }
        }
        Expr::Capture { sub, .. } => extract_literal_prefix(sub, out, caseless_out),
        _ => {}
    }
}

fn is_start_anchored(expr: &Expr) -> bool {
    match expr {
        Expr::Anchor(AnchorKind::StartText) => true,
        Expr::Concat(items) => items.first().is_some_and(is_start_anchored),
        Expr::Capture { sub, .. } => is_start_anchored(sub),
        Expr::Alt(branches) => !branches.is_empty() && branches.iter().all(is_start_anchored),
        _ => false,
    }
}

fn min_match_len(expr: &Expr) -> u32 {
    match expr {
        Expr::Empty | Expr::Anchor(_) | Expr::Lookaround { .. } | Expr::ResetMatchStart => 0,
        Expr::Char { .. } | Expr::Any { .. } | Expr::Class(_) | Expr::GraphemeCluster => 1,
        Expr::Backref { .. } => 0,
        Expr::Concat(items) => items.iter().map(min_match_len).fold(0u32, |a, b| a.saturating_add(b)),
        Expr::Alt(branches) => branches.iter().map(min_match_len).min().unwrap_or(0),
        Expr::Repeat { sub, min, .. } => min_match_len(sub).saturating_mul(*min as u32),
        Expr::Capture { sub, .. } | Expr::Atomic(sub) => min_match_len(sub),
    }
}

/// Returns `true` if `c` has special meaning in regex syntax and should be escaped
/// to match literally.
#[inline]
pub fn is_meta_character(c: char) -> bool {
    matches!(
        c,
        '\\' | '.' | '+' | '*' | '?' | '(' | ')' | '|' | '[' | ']' | '{' | '}' | '^' | '$' | '#' | '&' | '-' | '~'
    )
}

/// Escapes all regex metacharacters in `text`, appending the escaped string into `buf`.
pub fn escape_into(text: &str, buf: &mut String) {
    buf.reserve(text.len());
    for c in text.chars() {
        if is_meta_character(c) {
            buf.push('\\');
        }
        buf.push(c);
    }
}

/// Escapes all regex metacharacters in `text` so the returned string matches `text` literally.
pub fn escape(text: &str) -> String {
    let mut buf = String::with_capacity(text.len());
    escape_into(text, &mut buf);
    buf
}

/// Parses `pattern` with `flags` into the exact AST used by the compiler.
pub(crate) fn parse_ast(pattern: &str, flags: CompileFlags) -> Result<Expr, RegexError> {
    if flags.contains(CompileFlags::LITERALS_ONLY) {
        let caseless = flags.contains(CompileFlags::CASELESS);
        let items: Vec<Expr> = pattern
            .chars()
            .map(|ch| Expr::Char { ch, caseless })
            .collect();
        return Ok(match items.len() {
            0 => Expr::Empty,
            1 => items.into_iter().next().unwrap(),
            _ => Expr::Concat(items),
        });
    }
    let mut parser = Parser::new(pattern, flags);
    let ast = parser.parse_alt()?;
    if parser.peek().is_some() {
        return Err(RegexError::new(
            ErrorCode::UnmatchedParen,
            parser.byte_offset(),
            "unexpected ')'",
        ));
    }
    Ok(ast)
}

pub(crate) fn compile(pattern: &str, flags: CompileFlags) -> Result<Program, RegexError> {
    let (ast, group_count, named_groups, has_backrefs, has_lookaround, has_atomic, has_unicode_props) =
        if flags.contains(CompileFlags::LITERALS_ONLY) {
            let caseless = flags.contains(CompileFlags::CASELESS);
            let items: Vec<Expr> = pattern
                .chars()
                .map(|ch| Expr::Char { ch, caseless })
                .collect();
            let ast = match items.len() {
                0 => Expr::Empty,
                1 => items.into_iter().next().unwrap(),
                _ => Expr::Concat(items),
            };
            (ast, 0, HashMap::new(), false, false, false, false)
        } else {
            let mut parser = Parser::new(pattern, flags);
            let ast = parser.parse_alt()?;
            if parser.peek().is_some() {
                return Err(RegexError::new(
                    ErrorCode::UnmatchedParen,
                    parser.byte_offset(),
                    "unexpected ')'",
                ));
            }
            (
                ast,
                parser.group_count,
                parser.named_groups,
                parser.has_backrefs,
                parser.has_lookaround,
                parser.has_atomic,
                parser.has_unicode_props,
            )
        };

    let mut insts = Vec::with_capacity(pattern.len() * 2 + 4);
    insts.push(Inst::Save(0));
    emit_expr(&ast, &mut insts);
    insts.push(Inst::Save(1));
    insts.push(Inst::Match);

    let mut literal_prefix = String::new();
    let mut prefix_caseless = None;
    extract_literal_prefix(&ast, &mut literal_prefix, &mut prefix_caseless);

    let is_linear_time = !has_backrefs && !has_lookaround && !has_atomic;
    let redos_risk_score = if is_linear_time {
        0
    } else if has_backrefs {
        65
    } else {
        35
    };
    let has_semantic_proj = flags.contains(CompileFlags::ACCENT_INSENSITIVE)
        || flags.contains(CompileFlags::CONFUSABLE_AWARE)
        || flags.contains(CompileFlags::CANONICAL_EQUIVALENT);

    let prefilter = if !has_semantic_proj {
        build_prefilter(&ast, &literal_prefix, prefix_caseless)
    } else {
        Prefilter::None
    };

    let has_simd_prefilter = prefilter.is_active();
    let has_teddy_prefilter = prefilter.is_teddy();

    let leftmost_longest_exact = is_leftmost_longest_exact(&ast);
    let dfa = if is_linear_time && !has_semantic_proj && !matches!(prefilter, Prefilter::ExactLiteral(_)) {
        CompiledDfa::compile(&insts, leftmost_longest_exact)
    } else {
        None
    };

    let analysis = RegexAnalysis {
        is_linear_time,
        has_backreferences: has_backrefs,
        has_lookaround,
        has_atomic_or_possessive: has_atomic,
        has_unicode_props,
        is_start_anchored: is_start_anchored(&ast),
        has_simd_prefilter,
        has_teddy_prefilter,
        redos_risk_score,
        group_count,
        instruction_count: insts.len() as u32,
        min_match_length: min_match_len(&ast),
        flags,
        literal_prefix,
    };

    Ok(Program {
        insts,
        group_count,
        named_groups,
        analysis,
        prefilter,
        dfa,
    })
}

fn is_pure_exact_literal(expr: &Expr, out: &mut String) -> bool {
    match expr {
        Expr::Empty => true,
        Expr::Char { ch, caseless: false } => {
            out.push(*ch);
            true
        }
        Expr::Concat(items) => items.iter().all(|e| is_pure_exact_literal(e, out)),
        Expr::Capture { sub, .. } => is_pure_exact_literal(sub, out),
        _ => false,
    }
}

fn build_prefilter(ast: &Expr, literal_prefix: &str, prefix_caseless: Option<bool>) -> Prefilter {
    let mut exact = String::new();
    if is_pure_exact_literal(ast, &mut exact) && !exact.is_empty() {
        return Prefilter::ExactLiteral(exact.into_bytes());
    }
    if !literal_prefix.is_empty() && prefix_caseless == Some(false) {
        return Prefilter::LiteralPrefix(literal_prefix.as_bytes().to_vec());
    }
    if !literal_prefix.is_empty() && prefix_caseless == Some(true) && literal_prefix.is_ascii() {
        let lower: Vec<u8> = literal_prefix
            .as_bytes()
            .iter()
            .map(u8::to_ascii_lowercase)
            .collect();
        let has_ks = lower.iter().any(|&b| b == b'k' || b == b's');
        return Prefilter::LiteralPrefixIcase { lower, has_ks };
    }
    // Check top-level alternation for multi-literal prefixes (e.g. `fn\s+[a-z_]+\(|Result<`).
    fn unwrap_capture(mut e: &Expr) -> &Expr {
        while let Expr::Capture { sub, .. } = e {
            e = sub;
        }
        e
    }
    if let Expr::Alt(branches) = unwrap_capture(ast) {
        if branches.len() >= 2 && branches.len() <= 8 {
            let mut prefixes: Vec<Vec<u8>> = Vec::with_capacity(branches.len());
            let mut first_bytes: Vec<u8> = Vec::with_capacity(branches.len());
            let mut all_exact = true;
            for b in branches {
                let mut ex = String::new();
                if is_pure_exact_literal(b, &mut ex) && !ex.is_empty() {
                    let bytes = ex.into_bytes();
                    first_bytes.push(bytes[0]);
                    prefixes.push(bytes);
                } else {
                    all_exact = false;
                    let mut p = String::new();
                    let mut pc = None;
                    extract_literal_prefix(b, &mut p, &mut pc);
                    if p.is_empty() || pc != Some(false) {
                        return Prefilter::None;
                    }
                    let bytes = p.into_bytes();
                    first_bytes.push(bytes[0]);
                    prefixes.push(bytes);
                }
            }
            let finder = if prefixes.len() == 2 && prefixes[0].len() >= 2 && prefixes[1].len() >= 2 {
                Some(FirstByteFinder::Pair2(
                    [prefixes[0][0], prefixes[0][1]],
                    [prefixes[1][0], prefixes[1][1]],
                ))
            } else {
                FirstByteFinder::from_bytes(&first_bytes)
            };
            if let Some(finder) = finder {
                return Prefilter::MultiLiteralPrefix {
                    prefixes,
                    finder,
                    all_exact,
                };
            }
        }
    }
    // Check top-level Concat for a required inner literal (e.g. `[0-9]{4}-[0-9]{2}-[0-9]{2}` -> `-` at fixed offset 4).
    if let Expr::Concat(items) = unwrap_capture(ast) {
        let mut min_before = 0usize;
        let mut fixed_before: Option<usize> = Some(0);
        let mut best: Option<(Vec<u8>, usize, Option<usize>, u32)> = None;

        let mut i = 0;
        while i < items.len() {
            // Coalesce consecutive exact case-sensitive literal chars into one inner literal.
            let mut lit = String::new();
            let mut j = i;
            while j < items.len() {
                if let Expr::Char { ch, caseless: false } = &items[j] {
                    lit.push(*ch);
                    j += 1;
                } else {
                    break;
                }
            }
            if !lit.is_empty() {
                let bytes = lit.into_bytes();
                // Score: prefer fixed offset, then longer literals, then non-alphanumeric punctuation.
                let fixed_bonus = if fixed_before.is_some() { 1000 } else { 0 };
                let punct_bonus = if bytes.iter().any(|b| !b.is_ascii_alphanumeric() && *b != b' ') { 50 } else { 0 };
                let score = fixed_bonus + (bytes.len() as u32) * 10 + punct_bonus;
                if best.as_ref().is_none_or(|b| score > b.3) {
                    best = Some((bytes.clone(), min_before, fixed_before, score));
                }
                min_before = min_before.saturating_add(bytes.len());
                fixed_before = fixed_before.and_then(|f| f.checked_add(bytes.len()));
                i = j;
                continue;
            }
            let item = &items[i];
            min_before = min_before.saturating_add(min_byte_len(item));
            fixed_before = match (fixed_before, exact_byte_len(item)) {
                (Some(f), Some(e)) => f.checked_add(e),
                _ => None,
            };
            i += 1;
        }
        if let Some((lit, min_b, fixed_b, _)) = best {
            return Prefilter::InnerLiteral {
                lit,
                min_before: min_b,
                fixed_before: fixed_b,
            };
        }
    }
    if let Some(pf) = extract_first_byte_prefilter(ast) {
        return pf;
    }
    Prefilter::None
}

fn extract_first_byte_prefilter(expr: &Expr) -> Option<Prefilter> {
    match expr {
        Expr::Capture { sub, .. } | Expr::Atomic(sub) => extract_first_byte_prefilter(sub),
        Expr::Repeat { sub, min, .. } if *min >= 1 => extract_first_byte_prefilter(sub),
        Expr::Concat(items) => {
            for item in items {
                match item {
                    Expr::Empty | Expr::Anchor(_) | Expr::Lookaround { .. } => continue,
                    Expr::ResetMatchStart => return None,
                    other => return extract_first_byte_prefilter(other),
                }
            }
            None
        }
        Expr::Class(cls) => {
            if cls.negated {
                return None;
            }
            // Only extract when every atom is guaranteed ASCII (no Unicode properties or non-ASCII ranges).
            let pure_ascii = cls.items.iter().all(|(_, a)| match a {
                ClassAtom::Char(c) => c.is_ascii(),
                ClassAtom::Range(lo, hi) => lo.is_ascii() && hi.is_ascii(),
                ClassAtom::Digit { unicode: false, negated: false } => true,
                _ => false,
            });
            if !pure_ascii {
                return None;
            }
            // If caseless and matches 'k' or 's', skip to preserve Unicode 'K'/'ſ' soundness.
            if cls.caseless && (cls.matches('k') || cls.matches('s')) {
                return None;
            }
            let mut bytes = Vec::new();
            for b in 0u8..=0x7F {
                if cls.matches(b as char) {
                    bytes.push(b);
                }
            }
            if bytes.is_empty() {
                return None;
            }
            // Check if the matching bytes form a single contiguous ASCII range (e.g. `0..=9`, `a..=z`).
            let lo = bytes[0];
            let hi = *bytes.last().unwrap();
            if bytes.len() == (hi - lo) as usize + 1 && bytes.len() <= 32 {
                return Some(Prefilter::FirstByteRange { lo, hi });
            }
            if bytes.len() <= 8 {
                return FirstByteFinder::from_bytes(&bytes).map(Prefilter::FirstByteSet);
            }
            None
        }
        _ => None,
    }
}

fn exact_byte_len(expr: &Expr) -> Option<usize> {
    match expr {
        Expr::Empty | Expr::Anchor(_) | Expr::ResetMatchStart => Some(0),
        Expr::Char { ch, caseless } => {
            if !*caseless || ch.is_ascii() {
                Some(ch.len_utf8())
            } else {
                None
            }
        }
        Expr::Class(cls) => {
            let pure_ascii = !cls.negated
                && cls.items.iter().all(|(_, a)| match a {
                    ClassAtom::Char(c) => c.is_ascii(),
                    ClassAtom::Range(lo, hi) => lo.is_ascii() && hi.is_ascii(),
                    _ => false,
                });
            if pure_ascii { Some(1) } else { None }
        }
        Expr::Capture { sub, .. } | Expr::Atomic(sub) => exact_byte_len(sub),
        Expr::Concat(items) => {
            let mut total = 0usize;
            for item in items {
                total = total.checked_add(exact_byte_len(item)?)?;
            }
            Some(total)
        }
        Expr::Repeat { sub, min, max, .. } if Some(*min) == *max => {
            exact_byte_len(sub)?.checked_mul(*min)
        }
        Expr::Alt(branches) if !branches.is_empty() => {
            let first = exact_byte_len(&branches[0])?;
            if branches[1..].iter().all(|b| exact_byte_len(b) == Some(first)) {
                Some(first)
            } else {
                None
            }
        }
        _ => None,
    }
}

fn min_byte_len(expr: &Expr) -> usize {
    match expr {
        Expr::Empty | Expr::Anchor(_) | Expr::ResetMatchStart | Expr::Lookaround { .. } => 0,
        Expr::Char { ch, caseless } => {
            if !*caseless || ch.is_ascii() { ch.len_utf8() } else { 1 }
        }
        Expr::Any { .. } | Expr::Class(_) | Expr::GraphemeCluster => 1,
        Expr::Capture { sub, .. } | Expr::Atomic(sub) => min_byte_len(sub),
        Expr::Concat(items) => items.iter().map(min_byte_len).fold(0usize, |a, b| a.saturating_add(b)),
        Expr::Alt(branches) => branches.iter().map(min_byte_len).min().unwrap_or(0),
        Expr::Repeat { sub, min, .. } => min_byte_len(sub).saturating_mul(*min),
        Expr::Backref { .. } => 0,
    }
}

/// Returns `true` when greedy leftmost-longest DFA matching is guaranteed to agree
/// with PikeVM's leftmost-first semantics (no lazy quantifiers, and any `Alt` has
/// disjoint first-byte prefixes).
fn is_leftmost_longest_exact(expr: &Expr) -> bool {
    match expr {
        Expr::Empty
        | Expr::Char { .. }
        | Expr::Any { .. }
        | Expr::Class(_)
        | Expr::GraphemeCluster
        | Expr::Anchor(_)
        | Expr::Backref { .. }
        | Expr::ResetMatchStart => true,
        Expr::Concat(items) => items.iter().all(is_leftmost_longest_exact),
        Expr::Capture { sub, .. } | Expr::Atomic(sub) | Expr::Lookaround { sub, .. } => {
            is_leftmost_longest_exact(sub)
        }
        Expr::Repeat { sub, greedy, .. } => *greedy && is_leftmost_longest_exact(sub),
        Expr::Alt(branches) => {
            if !branches.iter().all(is_leftmost_longest_exact) {
                return false;
            }
            // Disjoint first-byte literal prefixes guarantee at most one branch can start at any byte.
            let mut seen: Vec<u8> = Vec::new();
            for b in branches {
                let mut p = String::new();
                let mut pc = None;
                extract_literal_prefix(b, &mut p, &mut pc);
                if p.is_empty() || pc != Some(false) {
                    return false;
                }
                let fb = p.as_bytes()[0];
                if seen.contains(&fb) {
                    return false;
                }
                seen.push(fb);
            }
            true
        }
    }
}
