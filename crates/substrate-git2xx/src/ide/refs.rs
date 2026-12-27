//! Git reference resolution (`HEAD`, loose refs, `packed-refs`).

use crate::ide::sha::Oid;
use std::collections::BTreeMap;
use std::path::Path;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HeadState {
    Branch { name: String, oid: Option<Oid> },
    Detached(Oid),
    Unborn,
}

pub fn read_head(git_dir: &Path) -> HeadState {
    let Ok(raw) = std::fs::read_to_string(git_dir.join("HEAD")) else {
        return HeadState::Unborn;
    };
    let s = raw.trim();
    if let Some(refname) = s.strip_prefix("ref:") {
        let refname = refname.trim();
        let short = refname
            .strip_prefix("refs/heads/")
            .unwrap_or(refname)
            .to_owned();
        let oid = resolve_ref(git_dir, refname);
        HeadState::Branch { name: short, oid }
    } else if let Some(oid) = Oid::from_hex(s) {
        HeadState::Detached(oid)
    } else {
        HeadState::Unborn
    }
}

pub fn resolve_ref(git_dir: &Path, refname: &str) -> Option<Oid> {
    let loose = git_dir.join(refname);
    if let Ok(raw) = std::fs::read_to_string(&loose) {
        let s = raw.trim();
        if let Some(sym) = s.strip_prefix("ref:") {
            return resolve_ref(git_dir, sym.trim());
        }
        if let Some(oid) = Oid::from_hex(s) {
            return Some(oid);
        }
    }
    let packed = read_packed_refs(git_dir);
    packed.get(refname).copied()
}

pub fn read_packed_refs(git_dir: &Path) -> BTreeMap<String, Oid> {
    let mut map = BTreeMap::new();
    let Ok(content) = std::fs::read_to_string(git_dir.join("packed-refs")) else {
        return map;
    };
    for line in content.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') || l.starts_with('^') {
            continue;
        }
        let mut parts = l.split_whitespace();
        if let (Some(hex), Some(name)) = (parts.next(), parts.next()) {
            if let Some(oid) = Oid::from_hex(hex) {
                map.insert(name.to_owned(), oid);
            }
        }
    }
    map
}

pub fn list_branches(git_dir: &Path) -> Vec<(String, Oid)> {
    let mut map = BTreeMap::new();
    for (k, v) in read_packed_refs(git_dir) {
        if let Some(b) = k.strip_prefix("refs/heads/") {
            map.insert(b.to_owned(), v);
        }
    }
    let heads_dir = git_dir.join("refs").join("heads");
    collect_loose_refs(&heads_dir, "", &mut map);
    map.into_iter().collect()
}

fn collect_loose_refs(dir: &Path, prefix: &str, out: &mut BTreeMap<String, Oid>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    for ent in rd.flatten() {
        let p = ent.path();
        let name = ent.file_name().to_string_lossy().into_owned();
        let full = if prefix.is_empty() {
            name
        } else {
            format!("{prefix}/{name}")
        };
        if p.is_dir() {
            collect_loose_refs(&p, &full, out);
        } else if let Ok(raw) = std::fs::read_to_string(&p) {
            if let Some(oid) = Oid::from_hex(raw.trim()) {
                out.insert(full, oid);
            }
        }
    }
}
