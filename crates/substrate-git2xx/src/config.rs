//! Git INI config parser & writer (`.git/config` + global config) with `substrate-regex` filtering.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::error::{GitError, Result};

/// Parsed Git configuration key-value store.
#[derive(Debug, Clone, Default)]
pub struct GitConfig {
    /// Canonical lowercase key (`section.key` or `section.subsection.key`) -> last value.
    values: HashMap<String, String>,
}

impl GitConfig {
    /// Loads global `~/.gitconfig` (if readable) layered underneath `<git_dir>/config`.
    pub fn load(git_dir: &Path) -> Self {
        let mut cfg = Self::default();
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            let global = Path::new(&home).join(".gitconfig");
            if let Ok(text) = fs::read_to_string(&global) {
                cfg.parse_into(&text);
            }
        }
        let local = git_dir.join("config");
        if let Ok(text) = fs::read_to_string(&local) {
            cfg.parse_into(&text);
        }
        cfg
    }

    /// Parses Git INI text into this config map (later entries override earlier ones).
    pub fn parse_into(&mut self, text: &str) {
        let mut current_section = String::new();
        for raw_line in text.lines() {
            let line = strip_comment(raw_line).trim();
            if line.is_empty() {
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                let inner = line[1..line.len() - 1].trim();
                if let Some(q_start) = inner.find('"') {
                    let sec = inner[..q_start].trim().to_ascii_lowercase();
                    let rest = &inner[q_start + 1..];
                    let sub = match rest.rfind('"') {
                        Some(q_end) => unescape_quoted(&rest[..q_end]),
                        None => rest.to_string(),
                    };
                    current_section = format!("{sec}.{sub}");
                } else {
                    current_section = inner.to_ascii_lowercase();
                }
                continue;
            }
            if current_section.is_empty() {
                continue;
            }
            let (key, val) = match line.split_once('=') {
                Some((k, v)) => (k.trim().to_ascii_lowercase(), parse_value(v.trim())),
                None => (line.to_ascii_lowercase(), "true".to_string()),
            };
            self.values.insert(format!("{current_section}.{key}"), val);
        }
    }

    /// Looks up a config key (e.g. `"core.autocrlf"` or `"remote.origin.url"`).
    pub fn get_string(&self, key: &str) -> Option<&str> {
        let norm = normalize_key(key);
        self.values.get(&norm).map(|s| s.as_str())
    }

    /// Returns all `(key, value)` pairs whose key matches a `substrate-regex` pattern.
    pub fn entries_matching(&self, pattern: &str) -> Result<Vec<(String, String)>> {
        let re = substrate_regex::Regex::new(pattern)?;
        let mut out = Vec::new();
        for (k, v) in &self.values {
            if re.is_match(k) {
                out.push((k.clone(), v.clone()));
            }
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(out)
    }

    /// Writes/updates a key in `<git_dir>/config`.
    pub fn set_string(git_dir: &Path, key: &str, value: &str) -> Result<()> {
        let parts: Vec<&str> = key.split('.').collect();
        if parts.len() < 2 {
            return Err(GitError::InvalidConfig(format!("invalid config key '{key}'")));
        }
        let section = parts[0].to_ascii_lowercase();
        let var = parts[parts.len() - 1].to_ascii_lowercase();
        let header = if parts.len() == 2 {
            format!("[{section}]")
        } else {
            let sub = parts[1..parts.len() - 1].join(".");
            format!("[{section} \"{sub}\"]")
        };

        let cfg_path = git_dir.join("config");
        let existing = fs::read_to_string(&cfg_path).unwrap_or_default();
        let mut lines: Vec<String> = existing.lines().map(|l| l.to_string()).collect();
        let mut in_target = false;
        let mut replaced = false;

        for line in &mut lines {
            let t = line.trim();
            if t.starts_with('[') && t.ends_with(']') {
                in_target = t.eq_ignore_ascii_case(&header);
                continue;
            }
            if in_target {
                if let Some((k, _)) = t.split_once('=') {
                    if k.trim().eq_ignore_ascii_case(&var) {
                        *line = format!("\t{var} = {value}");
                        replaced = true;
                        break;
                    }
                }
            }
        }

        if !replaced {
            lines.push(header);
            lines.push(format!("\t{var} = {value}"));
        }

        let mut out = lines.join("\n");
        if !out.ends_with('\n') {
            out.push('\n');
        }
        fs::write(&cfg_path, out)?;
        Ok(())
    }
}

fn normalize_key(key: &str) -> String {
    let parts: Vec<&str> = key.split('.').collect();
    if parts.len() <= 2 {
        key.to_ascii_lowercase()
    } else {
        let sec = parts[0].to_ascii_lowercase();
        let var = parts[parts.len() - 1].to_ascii_lowercase();
        let sub = parts[1..parts.len() - 1].join(".");
        format!("{sec}.{sub}.{var}")
    }
}

fn strip_comment(line: &str) -> &str {
    let mut in_quotes = false;
    let mut escaped = false;
    for (i, b) in line.bytes().enumerate() {
        if escaped {
            escaped = false;
            continue;
        }
        match b {
            b'\\' => escaped = true,
            b'"' => in_quotes = !in_quotes,
            b'#' | b';' if !in_quotes => return &line[..i],
            _ => {}
        }
    }
    line
}

fn parse_value(raw: &str) -> String {
    let s = raw.trim();
    if s.len() >= 2 && s.starts_with('"') && s.ends_with('"') {
        unescape_quoted(&s[1..s.len() - 1])
    } else {
        s.to_string()
    }
}

fn unescape_quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some(other) => out.push(other),
                None => break,
            }
        } else {
            out.push(c);
        }
    }
    out
}
