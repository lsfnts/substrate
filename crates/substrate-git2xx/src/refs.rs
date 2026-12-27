//! Git references (`HEAD`, loose refs, `packed-refs`) and `revparse_single` (`~N`, `^N`).

use std::fs;
use std::path::Path;

pub use crate::ide::refs::list_branches;

use crate::error::{GitError, Result};
use crate::object::{Commit, ObjectKind, Tag};
use crate::odb::Odb;
use crate::oid::Oid;

/// Resolves `HEAD` to its target [`Oid`], following symbolic `ref: ...` chains.
pub fn resolve_head(git_dir: &Path) -> Result<Oid> {
    resolve_ref_name(git_dir, "HEAD", 0)
}

/// Returns the symbolic ref target of `HEAD` (e.g., `Some("refs/heads/main")`) if symbolic.
pub fn head_symbolic_target(git_dir: &Path) -> Result<Option<String>> {
    let head_path = git_dir.join("HEAD");
    let content = fs::read_to_string(&head_path)
        .map_err(|_| GitError::NotFound("HEAD not found".into()))?;
    let trimmed = content.trim();
    if let Some(target) = trimmed.strip_prefix("ref:") {
        Ok(Some(target.trim().to_string()))
    } else {
        Ok(None)
    }
}

/// Updates a loose ref (or `HEAD` if detached) to point to `oid`.
pub fn update_ref(git_dir: &Path, ref_name: &str, oid: Oid) -> Result<()> {
    let path = git_dir.join(ref_name);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    fs::write(&path, format!("{oid}\n"))?;
    Ok(())
}

/// Resolves any ref name (`HEAD`, `refs/heads/main`, `main`, `v1.0`, etc.) via loose refs + `packed-refs`.
pub fn resolve_ref(git_dir: &Path, name: &str) -> Result<Oid> {
    let candidates = [
        name.to_string(),
        format!("refs/{name}"),
        format!("refs/heads/{name}"),
        format!("refs/tags/{name}"),
        format!("refs/remotes/{name}"),
        format!("refs/remotes/{name}/HEAD"),
    ];
    for cand in &candidates {
        if let Ok(oid) = resolve_ref_name(git_dir, cand, 0) {
            return Ok(oid);
        }
    }
    Err(GitError::NotFound(format!("reference '{name}'")))
}

fn resolve_ref_name(git_dir: &Path, ref_name: &str, depth: usize) -> Result<Oid> {
    if depth > 16 {
        return Err(GitError::InvalidRef("symbolic ref loop detected".into()));
    }
    let path = git_dir.join(ref_name);
    if path.is_file() {
        let content = fs::read_to_string(&path)?;
        let trimmed = content.trim();
        if let Some(sym) = trimmed.strip_prefix("ref:") {
            return resolve_ref_name(git_dir, sym.trim(), depth + 1);
        }
        return Oid::from_hex(trimmed);
    }

    // Fallback to `packed-refs`.
    let packed_path = git_dir.join("packed-refs");
    if packed_path.is_file() {
        let content = fs::read_to_string(&packed_path)?;
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with('^') {
                continue;
            }
            if let Some((hex, rname)) = line.split_once(' ') {
                if rname.trim() == ref_name {
                    return Oid::from_hex(hex.trim());
                }
            }
        }
    }

    Err(GitError::NotFound(format!("ref '{ref_name}'")))
}

/// Parses a Git revision specification (`HEAD`, `HEAD~2`, `main^1`, `tag^{commit}`, hex prefix)
/// into its resolved [`Oid`].
pub fn revparse_single(git_dir: &Path, odb: &Odb, spec: &str) -> Result<Oid> {
    let spec = spec.trim();
    if spec.is_empty() {
        return Err(GitError::InvalidRef("empty revspec".into()));
    }

    // Split base ref/oid from suffix operators (`~N`, `^N`).
    let split_idx = spec
        .find(|c| c == '~' || c == '^')
        .unwrap_or(spec.len());
    let base = &spec[..split_idx];
    let mut rest = &spec[split_idx..];

    let mut current = if let Ok(oid) = resolve_ref(git_dir, base) {
        oid
    } else {
        odb.resolve_prefix(base)?
    };

    // Apply `~N` and `^N` traversal operators.
    while !rest.is_empty() {
        let op = rest.as_bytes()[0];
        rest = &rest[1..];
        if op == b'^' && rest.starts_with('{') {
            let end = rest
                .find('}')
                .ok_or_else(|| GitError::InvalidRef(format!("unclosed '^{{' in '{spec}'")))?;
            let peel_kind = &rest[1..end];
            rest = &rest[end + 1..];
            if peel_kind == "commit" || peel_kind.is_empty() {
                current = peel_to_commit(odb, current)?;
            } else if peel_kind == "tree" {
                let c_oid = peel_to_commit(odb, current)?;
                let obj = odb.read(c_oid)?;
                let commit = Commit::parse(c_oid, &obj.data)?;
                current = commit.tree;
            }
            continue;
        }

        let digits_len = rest
            .bytes()
            .take_while(|b| b.is_ascii_digit())
            .count();
        let count: usize = if digits_len == 0 {
            1
        } else {
            rest[..digits_len]
                .parse()
                .map_err(|_| GitError::InvalidRef(format!("invalid count in '{spec}'")))?
        };
        rest = &rest[digits_len..];

        match op {
            b'~' => {
                for _ in 0..count {
                    let c_oid = peel_to_commit(odb, current)?;
                    let obj = odb.read(c_oid)?;
                    let commit = Commit::parse(c_oid, &obj.data)?;
                    current = *commit
                        .parents
                        .first()
                        .ok_or_else(|| GitError::NotFound(format!("no parent for {c_oid}")))?;
                }
            }
            b'^' => {
                if count == 0 {
                    current = peel_to_commit(odb, current)?;
                } else {
                    let c_oid = peel_to_commit(odb, current)?;
                    let obj = odb.read(c_oid)?;
                    let commit = Commit::parse(c_oid, &obj.data)?;
                    current = *commit
                        .parents
                        .get(count - 1)
                        .ok_or_else(|| GitError::NotFound(format!("parent #{count} missing for {c_oid}")))?;
                }
            }
            _ => unreachable!(),
        }
    }

    Ok(current)
}

/// Peels annotated tags until reaching a commit OID.
pub fn peel_to_commit(odb: &Odb, mut oid: Oid) -> Result<Oid> {
    for _ in 0..16 {
        let obj = odb.read(oid)?;
        match obj.kind {
            ObjectKind::Commit => return Ok(oid),
            ObjectKind::Tag => {
                let tag = Tag::parse(oid, &obj.data)?;
                oid = tag.target;
            }
            other => {
                return Err(GitError::InvalidObject(format!(
                    "expected commit, found {}",
                    other.as_str()
                )));
            }
        }
    }
    Err(GitError::InvalidObject("tag peel depth exceeded".into()))
}
