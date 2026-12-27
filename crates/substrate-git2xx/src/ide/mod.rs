//! `pitlane-git2xx` â€” Pure-Rust Git engine matching `libgit2xx` features (zero C++ FFI, zero external deps).
//!
//! Capabilities:
//! - Pure-Rust SHA-1 + RFC 1950/1951 zlib/DEFLATE
//! - Loose objects + Packfile v2 (`.idx` v2 + `.pack` with `OFS_DELTA` & `REF_DELTA`)
//! - Git Index v2/v3/v4 parser with extension recognition (`TREE`, `UNTR`, `FSMN`, `EOIE`, `IEOT`)
//! - `CGPH` v1 Commit-Graph reader (`GDA2` corrected commit-date generation + `BIDX`/`BDAT` Changed-Path Bloom filters)
//! - Worktree status, HEAD blob lookup, line diff gutter hunks, and commit log walk

pub mod blame;
pub mod commit_graph;
pub mod diff;
pub mod index;
pub mod odb;
pub mod refs;
pub mod sha;
pub mod zlib {
    pub fn decompress_zlib(d: &[u8]) -> Option<(Vec<u8>, usize)> {
        substrate_zlib::inflate_zlib_with_consumed(d).ok()
    }
}

pub use blame::BlameLine;
pub use commit_graph::{murmur3_32, CommitGraph, CommitGraphEntry};
pub use diff::{diff_lines, DiffHunk, GutterChange};
pub use index::{GitIndex, IndexEntry};
pub use odb::{parse_commit, parse_tree, CommitInfo, GitObject, ObjectDb, ObjectKind, TreeEntry};
pub use refs::{list_branches, read_head, resolve_ref, HeadState};
pub use sha::{Oid, Sha1};

use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FileStatus {
    Clean,
    Modified,
    Deleted,
}

#[derive(Clone, Debug)]
pub struct StatusItem {
    pub path: String,
    pub status: FileStatus,
}

pub struct Repository {
    pub workdir: PathBuf,
    pub git_dir: PathBuf,
    pub odb: ObjectDb,
    pub commit_graph: Option<CommitGraph>,
}

impl Repository {
    /// Discover and open a Git repository at or above `start`.
    pub fn discover(start: &Path) -> Option<Self> {
        let mut cur = start.to_path_buf();
        loop {
            let dot_git = cur.join(".git");
            if dot_git.is_dir() {
                let odb = ObjectDb::open(&dot_git);
                let commit_graph = CommitGraph::open(&dot_git);
                return Some(Self {
                    workdir: cur,
                    git_dir: dot_git,
                    odb,
                    commit_graph,
                });
            }
            if !cur.pop() {
                return None;
            }
        }
    }

    pub fn head(&self) -> HeadState {
        read_head(&self.git_dir)
    }

    pub fn head_oid(&self) -> Option<Oid> {
        match self.head() {
            HeadState::Branch { oid, .. } => oid,
            HeadState::Detached(oid) => Some(oid),
            HeadState::Unborn => None,
        }
    }

    pub fn read_commit(&self, oid: Oid) -> Option<CommitInfo> {
        let obj = self.odb.read_object(oid)?;
        if obj.kind != ObjectKind::Commit {
            return None;
        }
        parse_commit(oid, &obj.data)
    }

    /// Walk up to `limit` first-parent commits starting from HEAD.
    pub fn log_head(&self, limit: usize) -> Vec<CommitInfo> {
        let mut out = Vec::new();
        let mut cur = self.head_oid();
        while let Some(oid) = cur {
            if out.len() >= limit {
                break;
            }
            let Some(c) = self.read_commit(oid) else { break };
            cur = c.parents.first().copied();
            out.push(c);
        }
        out
    }

    pub fn read_index(&self) -> Option<GitIndex> {
        GitIndex::parse_file(&self.git_dir.join("index"))
    }

    /// Read the HEAD blob content for a repository-relative path (`src/main.rs`).
    pub fn read_head_blob(&self, rel_path: &str) -> Option<Vec<u8>> {
        let head = self.head_oid()?;
        let commit = self.read_commit(head)?;
        let mut tree_oid = commit.tree;
        let parts: Vec<&str> = rel_path.split(['/', '\\']).filter(|p| !p.is_empty()).collect();
        for (idx, part) in parts.iter().enumerate() {
            let obj = self.odb.read_object(tree_oid)?;
            if obj.kind != ObjectKind::Tree {
                return None;
            }
            let entries = parse_tree(&obj.data);
            let entry = entries.into_iter().find(|e| e.name == *part)?;
            if idx + 1 == parts.len() {
                let blob = self.odb.read_object(entry.oid)?;
                return Some(blob.data);
            }
            tree_oid = entry.oid;
        }
        None
    }

    /// Compute live IDE gutter diff hunks comparing an open buffer against HEAD.
    pub fn gutter_diff(&self, rel_path: &str, buffer_text: &str) -> Vec<DiffHunk> {
        let Some(head_bytes) = self.read_head_blob(rel_path) else {
            let lines = buffer_text.lines().count();
            return if lines == 0 {
                Vec::new()
            } else {
                vec![DiffHunk {
                    old_start: 0,
                    old_len: 0,
                    new_start: 0,
                    new_len: lines,
                    kind: GutterChange::Added,
                }]
            };
        };
        let head_text = String::from_utf8_lossy(&head_bytes);
        diff_lines(&head_text, buffer_text)
    }

    /// Fast index-vs-worktree status check (using size + blob SHA-1 verification).
    pub fn status(&self) -> Vec<StatusItem> {
        let Some(idx) = self.read_index() else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for ent in &idx.entries {
            let full = self.workdir.join(&ent.path);
            let Ok(meta) = std::fs::metadata(&full) else {
                out.push(StatusItem {
                    path: ent.path.clone(),
                    status: FileStatus::Deleted,
                });
                continue;
            };
            if meta.len() != ent.file_size as u64 {
                out.push(StatusItem {
                    path: ent.path.clone(),
                    status: FileStatus::Modified,
                });
            } else if let Ok(bytes) = std::fs::read(&full) {
                if Oid::hash_git_object("blob", &bytes) != ent.oid {
                    out.push(StatusItem {
                        path: ent.path.clone(),
                        status: FileStatus::Modified,
                    });
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha1_git_blob_hash_exact() {
        // `printf 'hello\n' | git hash-object --stdin` == ce013625030ba8dba906f756967f9e9ca394464a
        let oid = Oid::hash_git_object("blob", b"hello\n");
        assert_eq!(oid.to_hex(), "ce013625030ba8dba906f756967f9e9ca394464a");
    }

    #[test]
    fn diff_gutter_hunks() {
        let old = "a\nb\nc\nd\n";
        let new = "a\nb2\nc\nx\nd\n";
        let hunks = diff_lines(old, new);
        assert_eq!(hunks.len(), 2);
        assert_eq!(hunks[0].kind, GutterChange::Modified);
        assert_eq!(hunks[1].kind, GutterChange::Added);
    }

    #[test]
    fn open_real_kaon_repo_if_present() {
        let kaon = Path::new(r"E:\Documents\Projects\OSS\kaon");
        if !kaon.join(".git").is_dir() {
            return;
        }
        let repo = Repository::discover(kaon).expect("open kaon repo");
        let log = repo.log_head(5);
        assert!(!log.is_empty(), "should read real commit history from pack/loose ODB");
        let idx = repo.read_index().expect("read git index");
        assert!(!idx.entries.is_empty());
        let cargo = repo.read_head_blob("Cargo.toml").expect("read HEAD Cargo.toml blob");
        assert!(String::from_utf8_lossy(&cargo).contains("[package]"));
    }
}
