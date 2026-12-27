//! Zero-dependency, SIMD-accelerated CLI parser and derive framework powered by `substrate-simd`.
//!
//! Replaces `clap`, `clap_builder`, `clap_derive`, `clap_lex`, `anstyle`, and `heck` with zero
//! external crates.io dependencies:
//! - Cascading SIMD (`AVX-512BW -> AVX2 -> SSE2 -> SWAR`) `--flag=value` splitting via `substrate_simd::find_byte`
//! - Zero-allocation `&[String]` argument cursor with `--` separator, short-flag clusters, and `trailing_var_arg`
//! - Interleaved `#[command(flatten)]` support via `ArgsBuilder`
//! - Automatic `--help` / `-h` / `help <subcommand>` and `--version` / `-V`
//! - Damerau-Levenshtein "did you mean?" typo suggestions on unknown flags and subcommands

#[cfg(feature = "derive")]
pub use substrate_clap_derive::{Args, Parser, Subcommand, ValueEnum};

use std::fmt;
use std::path::PathBuf;

// ============================================================================
// Error & Exit Handling
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorKind {
    DisplayHelp,
    DisplayVersion,
    InvalidValue,
    MissingRequired,
    UnknownArgument,
    ArgumentConflict,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    pub kind: ErrorKind,
    pub message: String,
}

impl Error {
    pub fn help(msg: String) -> Self {
        Self { kind: ErrorKind::DisplayHelp, message: msg }
    }
    pub fn version(msg: String) -> Self {
        Self { kind: ErrorKind::DisplayVersion, message: msg }
    }
    pub fn invalid(msg: impl fmt::Display) -> Self {
        Self { kind: ErrorKind::InvalidValue, message: msg.to_string() }
    }
    pub fn missing(msg: impl fmt::Display) -> Self {
        Self { kind: ErrorKind::MissingRequired, message: msg.to_string() }
    }
    pub fn unknown(msg: impl fmt::Display) -> Self {
        Self { kind: ErrorKind::UnknownArgument, message: msg.to_string() }
    }
    pub fn conflict(msg: impl fmt::Display) -> Self {
        Self { kind: ErrorKind::ArgumentConflict, message: msg.to_string() }
    }

    pub fn exit_code(&self) -> i32 {
        match self.kind {
            ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => 0,
            _ => 2,
        }
    }

    pub fn exit(&self) -> ! {
        match self.kind {
            ErrorKind::DisplayHelp | ErrorKind::DisplayVersion => {
                print!("{}", self.message);
                std::process::exit(0);
            }
            _ => {
                eprintln!("error: {}", self.message);
                std::process::exit(2);
            }
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

// ============================================================================
// SIMD-Accelerated Argument Cursor
// ============================================================================

/// Zero-allocation cursor over CLI argument slices using `substrate_simd::find_byte`.
pub struct ArgCursor<'a> {
    args: &'a [String],
    pos: usize,
    after_double_dash: bool,
}

impl<'a> ArgCursor<'a> {
    #[inline]
    pub fn new(args: &'a [String]) -> Self {
        Self { args, pos: 0, after_double_dash: false }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.pos >= self.args.len()
    }

    #[inline]
    pub fn after_double_dash(&self) -> bool {
        self.after_double_dash
    }

    #[inline]
    pub fn peek(&self) -> Option<&'a str> {
        self.args.get(self.pos).map(String::as_str)
    }

    #[inline]
    pub fn next(&mut self) -> Option<&'a str> {
        let s = self.args.get(self.pos)?.as_str();
        self.pos += 1;
        Some(s)
    }

    /// Take the next token, recognizing bare `--` as end-of-flags.
    pub fn next_arg(&mut self) -> Option<&'a str> {
        let s = self.next()?;
        if !self.after_double_dash && s == "--" {
            self.after_double_dash = true;
            return self.next();
        }
        Some(s)
    }

    /// Drain all remaining arguments untouched (for `trailing_var_arg`).
    pub fn drain_rest(&mut self) -> Vec<String> {
        let rest = self.args[self.pos..].to_vec();
        self.pos = self.args.len();
        rest
    }

    /// Split `--key=value` using cascading SIMD (`substrate_simd::find_byte`).
    #[inline]
    pub fn split_long(arg: &str) -> (&str, Option<&str>) {
        let rest = &arg[2..];
        match substrate_simd::find_byte(rest.as_bytes(), b'=') {
            Some(idx) => (&rest[..idx], Some(&rest[idx + 1..])),
            None => (rest, None),
        }
    }

    /// Require a value for `flag`, either inline (`--flag=val`) or from the next argument.
    pub fn take_value<'b>(&mut self, flag: &str, inline: Option<&'b str>) -> Result<&'b str>
    where
        'a: 'b,
    {
        if let Some(v) = inline {
            return Ok(v);
        }
        self.next().ok_or_else(|| Error::missing(format!("a value is required for '{flag}'")))
    }
}

/// Fast Levenshtein distance for "did you mean?" suggestions on unknown flags/subcommands.
pub fn closest_match<'a>(input: &str, candidates: &[&'a str]) -> Option<&'a str> {
    let mut best: Option<(&'a str, usize)> = None;
    for &cand in candidates {
        let d = edit_distance(input, cand);
        if d <= 2 && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((cand, d));
        }
    }
    best.map(|(s, _)| s)
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a = a.as_bytes();
    let b = b.as_bytes();
    if a.len().abs_diff(b.len()) > 3 {
        return usize::MAX;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut curr = vec![0usize; b.len() + 1];
    for (i, &ca) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[b.len()]
}

pub fn unknown_arg_error(arg: &str, known: &[&str], context: &str) -> Error {
    let mut msg = format!("unexpected argument '{arg}' found");
    if let Some(tip) = closest_match(arg.trim_start_matches('-'), known) {
        let prefix = if arg.starts_with("--") { "--" } else { "" };
        msg.push_str(&format!("\n\n  tip: a similar argument exists: '{prefix}{tip}'"));
    }
    msg.push_str(&format!("\n\nFor more information, try '{context} --help'."));
    Error::unknown(msg)
}

// ============================================================================
// Core Traits
// ============================================================================

pub trait Parser: Sized {
    fn parse() -> Self {
        match Self::try_parse() {
            Ok(v) => v,
            Err(e) => e.exit(),
        }
    }

    fn try_parse() -> Result<Self> {
        Self::try_parse_from(std::env::args())
    }

    fn try_parse_from<I, T>(iter: I) -> Result<Self>
    where
        I: IntoIterator<Item = T>,
        T: Into<String>;

    fn help_text() -> String;
}

/// Stateful builder used by `#[derive(Args)]` and `#[command(flatten)]` so flattened structs
/// seamlessly interleave flags and positional arguments with their parent command.
pub trait ArgsBuilder: Sized {
    type Output;

    fn new_builder() -> Self;
    fn try_long(&mut self, name: &str, inline: Option<&str>, cur: &mut ArgCursor<'_>) -> Result<bool>;
    fn try_short(&mut self, ch: char, inline: Option<&str>, cur: &mut ArgCursor<'_>) -> Result<bool>;
    fn try_positional(&mut self, val: &str, cur: &mut ArgCursor<'_>) -> Result<bool>;
    fn finish(self, context: &str) -> Result<Self::Output>;
    fn append_help(out: &mut String);
    fn flag_names() -> &'static [&'static str];
}

pub trait Args: Sized {
    type Builder: ArgsBuilder<Output = Self>;

    fn parse_args(cur: &mut ArgCursor<'_>, context: &str, help_fn: impl FnOnce() -> String) -> Result<Self> {
        let mut b = Self::Builder::new_builder();
        while let Some(arg) = cur.next_arg() {
            if !cur.after_double_dash() {
                if arg == "--help" || arg == "-h" {
                    return Err(Error::help(help_fn()));
                }
                if arg.starts_with("--") && arg.len() > 2 {
                    let (name, inline) = ArgCursor::split_long(arg);
                    if !b.try_long(name, inline, cur)? {
                        return Err(unknown_arg_error(arg, Self::Builder::flag_names(), context));
                    }
                    continue;
                }
                if arg.starts_with('-') && arg.len() > 1 {
                    let rest = &arg[1..];
                    let mut chars = rest.chars();
                    while let Some(ch) = chars.next() {
                        if ch == 'h' {
                            return Err(Error::help(help_fn()));
                        }
                        let rem = chars.as_str();
                        let inline = if rem.is_empty() {
                            None
                        } else if let Some(after_eq) = rem.strip_prefix('=') {
                            chars = "".chars();
                            Some(after_eq)
                        } else {
                            None
                        };
                        if b.try_short(ch, inline, cur)? {
                            if inline.is_some() {
                                break;
                            }
                        } else {
                            return Err(unknown_arg_error(
                                &format!("-{ch}"),
                                Self::Builder::flag_names(),
                                context,
                            ));
                        }
                    }
                    continue;
                }
            }
            if !b.try_positional(arg, cur)? {
                return Err(unknown_arg_error(arg, Self::Builder::flag_names(), context));
            }
        }
        b.finish(context)
    }
}

pub trait Subcommand: Sized {
    fn parse_subcommand(cur: &mut ArgCursor<'_>, parent: &str) -> Result<Self>;
    fn append_subcommands_help(out: &mut String);
    fn help_for(sub: &str, parent: &str) -> Option<String>;
    fn subcommand_names() -> &'static [&'static str];
}

pub trait ValueEnum: Sized {
    fn from_str_value(s: &str) -> Result<Self>;
    fn possible_values() -> &'static [&'static str];
}

pub trait FromArgValue: Sized {
    fn from_arg_value(s: &str) -> Result<Self>;
}

impl FromArgValue for String {
    #[inline]
    fn from_arg_value(s: &str) -> Result<Self> {
        Ok(s.to_owned())
    }
}

impl FromArgValue for PathBuf {
    #[inline]
    fn from_arg_value(s: &str) -> Result<Self> {
        Ok(PathBuf::from(s))
    }
}

impl FromArgValue for bool {
    fn from_arg_value(s: &str) -> Result<Self> {
        match s {
            "true" | "1" | "yes" => Ok(true),
            "false" | "0" | "no" => Ok(false),
            _ => Err(Error::invalid(format!("invalid bool value '{s}'"))),
        }
    }
}

macro_rules! impl_from_arg_parse {
    ($($ty:ty),* $(,)?) => {
        $(
            impl FromArgValue for $ty {
                #[inline]
                fn from_arg_value(s: &str) -> Result<Self> {
                    s.parse::<$ty>().map_err(|e| Error::invalid(format!("invalid value '{s}': {e}")))
                }
            }
        )*
    };
}
impl_from_arg_parse!(u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_split_long_and_closest_match() {
        assert_eq!(ArgCursor::split_long("--output=foo=bar"), ("output", Some("foo=bar")));
        assert_eq!(ArgCursor::split_long("--dry-run"), ("dry-run", None));
        assert_eq!(closest_match("dry-rn", &["dry-run", "json", "all"]), Some("dry-run"));
        assert_eq!(closest_match("zzzzz", &["dry-run", "json"]), None);
    }
}
