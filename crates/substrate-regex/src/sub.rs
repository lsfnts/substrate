//! Regex substitution engine (`$0`, `$&`, `$1..$99`, `${1}`, `${name}`, `$<name>`, `$$`, `\n`, `\r`, `\t`, `\\`).

use crate::syntax::{ErrorCode, RegexError};
use crate::vm::DEFAULT_STEP_LIMIT;
use crate::{Captures, Regex};

/// Options for [`Regex::replace_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SubOptions {
    pub all: bool,
    pub unset_empty: bool,
    pub unknown_unset: bool,
    pub step_limit: usize,
}

impl Default for SubOptions {
    fn default() -> Self {
        Self {
            all: true,
            unset_empty: true,
            unknown_unset: false,
            step_limit: DEFAULT_STEP_LIMIT,
        }
    }
}

/// Result of a substitution operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SubResult {
    pub replacements: usize,
    pub output: String,
}

fn expand_replacement(
    caps: &Captures<'_>,
    replacement: &str,
    opts: SubOptions,
    out: &mut String,
) -> Result<(), RegexError> {
    let bytes = replacement.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'n' => { out.push('\n'); i += 2; continue; }
                b'r' => { out.push('\r'); i += 2; continue; }
                b't' => { out.push('\t'); i += 2; continue; }
                b'\\' => { out.push('\\'); i += 2; continue; }
                b'$' => { out.push('$'); i += 2; continue; }
                _ => {}
            }
        }
        if b == b'$' && i + 1 < bytes.len() {
            let next = bytes[i + 1];
            if next == b'$' {
                out.push('$');
                i += 2;
                continue;
            }
            if next == b'&' {
                if let Some(m) = caps.get(0) {
                    out.push_str(m.as_str());
                }
                i += 2;
                continue;
            }
            if next == b'{' || next == b'<' {
                let close = if next == b'{' { b'}' } else { b'>' };
                if let Some(rel_end) = bytes[i + 2..].iter().position(|&c| c == close) {
                    let key = &replacement[i + 2..i + 2 + rel_end];
                    if let Ok(idx) = key.parse::<usize>() {
                        if let Some(m) = caps.get(idx) {
                            out.push_str(m.as_str());
                        } else if !opts.unset_empty {
                            return Err(RegexError::new(
                                ErrorCode::UnknownSubstitutionGroup,
                                i,
                                format!("unset capture group {idx}"),
                            ));
                        }
                    } else if let Some(m) = caps.name(key) {
                        out.push_str(m.as_str());
                    } else if !opts.unknown_unset {
                        return Err(RegexError::new(
                            ErrorCode::UnknownSubstitutionGroup,
                            i,
                            format!("unknown capture group '{key}'"),
                        ));
                    }
                    i = i + 2 + rel_end + 1;
                    continue;
                }
            }
            if next.is_ascii_digit() {
                let mut end = i + 2;
                while end < bytes.len() && bytes[end].is_ascii_digit() && end - (i + 1) < 2 {
                    end += 1;
                }
                let idx: usize = replacement[i + 1..end].parse().unwrap_or(0);
                if let Some(m) = caps.get(idx) {
                    out.push_str(m.as_str());
                } else if !opts.unset_empty {
                    return Err(RegexError::new(
                        ErrorCode::UnknownSubstitutionGroup,
                        i,
                        format!("unset capture group {idx}"),
                    ));
                }
                i = end;
                continue;
            }
        }
        let ch = replacement[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    Ok(())
}

pub(crate) fn substitute(
    re: &Regex,
    text: &str,
    replacement: &str,
    opts: SubOptions,
) -> Result<SubResult, RegexError> {
    let mut out = String::with_capacity(text.len());
    let mut last_end = 0usize;
    let mut search_pos = 0usize;
    let mut replacements = 0usize;

    while search_pos <= text.len() {
        let Some(caps) = re.captures_at_with_limit(text, search_pos, opts.step_limit) else {
            break;
        };
        let m0 = caps.get(0).unwrap();
        out.push_str(&text[last_end..m0.start()]);
        expand_replacement(&caps, replacement, opts, &mut out)?;
        replacements += 1;
        last_end = m0.end();

        if !opts.all {
            break;
        }
        if m0.is_empty() {
            if search_pos >= text.len() {
                break;
            }
            let ch = text[search_pos..].chars().next().unwrap();
            search_pos += ch.len_utf8();
        } else {
            search_pos = m0.end();
        }
    }

    out.push_str(&text[last_end..]);
    Ok(SubResult {
        replacements,
        output: out,
    })
}
