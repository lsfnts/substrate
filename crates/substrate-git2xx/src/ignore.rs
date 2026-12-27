//! `.gitignore`, `.git/info/exclude`, and `.gitattributes` engine.

use std::fs;
use std::path::Path;

/// Result of querying a `.gitattributes` property for a path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttrValue {
    Unspecified,
    True,
    False,
    String(String),
}

// ============================================================================
// .gitignore / .git/info/exclude
// ============================================================================

#[derive(Debug, Clone)]
struct IgnoreRule {
    base_dir: String,
    pattern: String,
    negated: bool,
    dir_only: bool,
    anchored: bool,
}

impl IgnoreRule {
    fn parse(base_dir: &str, raw_line: &str) -> Option<Self> {
        let line = raw_line.trim_end_matches(['\r', '\n']);
        if line.is_empty() || line.starts_with('#') {
            return None;
        }
        // Strip unescaped trailing spaces.
        let mut s = line.trim_end_matches(' ');
        if s.is_empty() {
            return None;
        }
        let negated = if let Some(rest) = s.strip_prefix('!') {
            s = rest;
            true
        } else {
            false
        };
        let dir_only = if let Some(rest) = s.strip_suffix('/') {
            s = rest;
            true
        } else {
            false
        };
        let (anchored, pat) = if let Some(rest) = s.strip_prefix('/') {
            (true, rest)
        } else {
            (s.contains('/'), s)
        };
        if pat.is_empty() {
            return None;
        }
        Some(Self {
            base_dir: base_dir.to_string(),
            pattern: pat.to_string(),
            negated,
            dir_only,
            anchored,
        })
    }

    fn matches(&self, rel_path: &str, is_dir: bool) -> bool {
        if self.dir_only && !is_dir {
            // Also check if any ancestor directory of `rel_path` matches a dir_only rule.
            return self.matches_any_parent_dir(rel_path);
        }
        let target = if self.base_dir.is_empty() {
            rel_path
        } else if let Some(rest) = rel_path.strip_prefix(&self.base_dir) {
            rest.strip_prefix('/').unwrap_or(rest)
        } else {
            return false;
        };

        if self.anchored {
            glob_match(&self.pattern, target)
        } else {
            // Match basename OR full relative path.
            let base = target.rsplit('/').next().unwrap_or(target);
            glob_match(&self.pattern, base) || glob_match(&self.pattern, target)
        }
    }

    fn matches_any_parent_dir(&self, rel_path: &str) -> bool {
        let mut cur = rel_path;
        while let Some(idx) = cur.rfind('/') {
            cur = &cur[..idx];
            let target = if self.base_dir.is_empty() {
                cur
            } else if let Some(rest) = cur.strip_prefix(&self.base_dir) {
                rest.strip_prefix('/').unwrap_or(rest)
            } else {
                break;
            };
            let matched = if self.anchored {
                glob_match(&self.pattern, target)
            } else {
                let base = target.rsplit('/').next().unwrap_or(target);
                glob_match(&self.pattern, base) || glob_match(&self.pattern, target)
            };
            if matched {
                return true;
            }
        }
        false
    }
}

/// Evaluates whether `rel_path` (slash-separated, relative to workdir) is ignored by Git rules.
pub fn is_ignored(workdir: &Path, git_dir: &Path, rel_path: &str) -> bool {
    let rel = rel_path.trim_start_matches('/').replace('\\', "/");
    if rel == ".git" || rel.starts_with(".git/") {
        return true;
    }
    let full = workdir.join(&rel);
    let is_dir = full.is_dir();

    let mut rules = Vec::new();
    // 1. `.git/info/exclude`
    if let Ok(text) = fs::read_to_string(git_dir.join("info/exclude")) {
        for line in text.lines() {
            if let Some(r) = IgnoreRule::parse("", line) {
                rules.push(r);
            }
        }
    }
    // 2. Root `.gitignore`
    if let Ok(text) = fs::read_to_string(workdir.join(".gitignore")) {
        for line in text.lines() {
            if let Some(r) = IgnoreRule::parse("", line) {
                rules.push(r);
            }
        }
    }
    // 3. Ancestor directory `.gitignore` files along `rel`
    let mut prefix = String::new();
    let parts: Vec<&str> = rel.split('/').collect();
    for &dir in &parts[..parts.len().saturating_sub(1)] {
        if !prefix.is_empty() {
            prefix.push('/');
        }
        prefix.push_str(dir);
        let gi = workdir.join(&prefix).join(".gitignore");
        if let Ok(text) = fs::read_to_string(&gi) {
            for line in text.lines() {
                if let Some(r) = IgnoreRule::parse(&prefix, line) {
                    rules.push(r);
                }
            }
        }
    }

    let mut ignored = false;
    for rule in &rules {
        if rule.matches(&rel, is_dir) {
            ignored = !rule.negated;
        }
    }
    ignored
}

// ============================================================================
// .gitattributes / .git/info/attributes
// ============================================================================

/// Resolves a Git attribute `attr_name` for `rel_path` using `.gitattributes` and `.git/info/attributes`.
pub fn get_attribute(workdir: &Path, git_dir: &Path, rel_path: &str, attr_name: &str) -> AttrValue {
    let rel = rel_path.trim_start_matches('/').replace('\\', "/");
    let mut result = AttrValue::Unspecified;

    // Collect attribute files from lowest to highest precedence:
    // root .gitattributes -> nested .gitattributes -> .git/info/attributes
    let mut attr_files: Vec<(String, std::path::PathBuf)> = Vec::new();
    attr_files.push((String::new(), workdir.join(".gitattributes")));

    let mut prefix = String::new();
    let parts: Vec<&str> = rel.split('/').collect();
    for &dir in &parts[..parts.len().saturating_sub(1)] {
        if !prefix.is_empty() {
            prefix.push('/');
        }
        prefix.push_str(dir);
        attr_files.push((prefix.clone(), workdir.join(&prefix).join(".gitattributes")));
    }
    attr_files.push((String::new(), git_dir.join("info/attributes")));

    for (base_dir, file_path) in attr_files {
        let Ok(text) = fs::read_to_string(&file_path) else {
            continue;
        };
        let target = if base_dir.is_empty() {
            rel.as_str()
        } else if let Some(rest) = rel.strip_prefix(&base_dir) {
            rest.strip_prefix('/').unwrap_or(rest)
        } else {
            continue;
        };
        let basename = target.rsplit('/').next().unwrap_or(target);

        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with("[attr]") {
                continue;
            }
            let mut tokens = line.split_whitespace();
            let Some(pat) = tokens.next() else { continue };
            let matched = if pat.contains('/') {
                let p = pat.strip_prefix('/').unwrap_or(pat);
                glob_match(p, target)
            } else {
                glob_match(pat, basename) || glob_match(pat, target)
            };
            if !matched {
                continue;
            }
            for tok in tokens {
                // Built-in `binary` macro expands to `-diff -merge -text`.
                if tok == "binary" {
                    if attr_name == "text" || attr_name == "diff" || attr_name == "merge" {
                        result = AttrValue::False;
                    }
                    continue;
                }
                if let Some(name) = tok.strip_prefix('!') {
                    if name == attr_name {
                        result = AttrValue::Unspecified;
                    }
                } else if let Some(name) = tok.strip_prefix('-') {
                    if name == attr_name {
                        result = AttrValue::False;
                    }
                } else if let Some((name, val)) = tok.split_once('=') {
                    if name == attr_name {
                        result = AttrValue::String(val.to_string());
                    }
                } else if tok == attr_name {
                    result = AttrValue::True;
                }
            }
        }
    }

    result
}

/// Fast zero-allocation glob matcher supporting `*`, `?`, `**`, and `[abc]`/`[!abc]` classes.
pub fn glob_match(pattern: &str, text: &str) -> bool {
    glob_match_bytes(pattern.as_bytes(), text.as_bytes())
}

fn glob_match_bytes(pat: &[u8], txt: &[u8]) -> bool {
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;
    let mut star_crosses_slash = false;

    while ti < txt.len() {
        if pi < pat.len() && pat[pi] == b'*' {
            if pi + 1 < pat.len() && pat[pi + 1] == b'*' {
                // `**` matches across `/`
                pi += 2;
                if pi < pat.len() && pat[pi] == b'/' {
                    // `**/` can match zero directories
                    if glob_match_bytes(&pat[pi + 1..], &txt[ti..]) {
                        return true;
                    }
                }
                star_pi = Some(pi);
                star_ti = ti;
                star_crosses_slash = true;
            } else {
                pi += 1;
                star_pi = Some(pi);
                star_ti = ti;
                star_crosses_slash = false;
            }
        } else if pi < pat.len() && pat[pi] == b'?' && txt[ti] != b'/' {
            pi += 1;
            ti += 1;
        } else if pi < pat.len() && pat[pi] == b'[' {
            if let Some((matched, next_pi)) = match_bracket(&pat[pi..], txt[ti]) {
                if matched && txt[ti] != b'/' {
                    pi += next_pi;
                    ti += 1;
                    continue;
                }
            }
            if let Some(sp) = star_pi {
                if !star_crosses_slash && txt[star_ti] == b'/' {
                    return false;
                }
                star_ti += 1;
                ti = star_ti;
                pi = sp;
            } else {
                return false;
            }
        } else if pi < pat.len() && pat[pi] == txt[ti] {
            pi += 1;
            ti += 1;
        } else if let Some(sp) = star_pi {
            if !star_crosses_slash && txt[star_ti] == b'/' {
                return false;
            }
            star_ti += 1;
            ti = star_ti;
            pi = sp;
        } else {
            return false;
        }
    }

    while pi < pat.len() && pat[pi] == b'*' {
        pi += 1;
    }
    pi == pat.len()
}

fn match_bracket(pat: &[u8], ch: u8) -> Option<(bool, usize)> {
    let mut i = 1;
    if i >= pat.len() {
        return None;
    }
    let neg = if pat[i] == b'!' || pat[i] == b'^' {
        i += 1;
        true
    } else {
        false
    };
    let mut found = false;
    while i < pat.len() {
        if pat[i] == b']' {
            return Some((if neg { !found } else { found }, i + 1));
        }
        if i + 2 < pat.len() && pat[i + 1] == b'-' && pat[i + 2] != b']' {
            if ch >= pat[i] && ch <= pat[i + 2] {
                found = true;
            }
            i += 3;
        } else {
            if ch == pat[i] {
                found = true;
            }
            i += 1;
        }
    }
    None
}
