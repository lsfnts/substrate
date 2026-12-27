//! Pure-Rust inline Git blame engine backed by `pitlane-git2xx` ODB & Commit-Graph Bloom pruning.

use crate::ide::diff::diff_lines;
use crate::ide::odb::{parse_tree, ObjectKind};
use crate::ide::sha::Oid;
use crate::ide::Repository;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlameLine {
    pub commit_oid: Oid,
    pub author: String,
    pub summary: String,
    pub uncommitted: bool,
}

impl BlameLine {
    pub fn format_inline(&self) -> String {
        if self.uncommitted {
            "  // You (Uncommitted)".to_owned()
        } else {
            let short_author = self.author.split('<').next().unwrap_or(&self.author).trim();
            let short_sum: String = self.summary.chars().take(42).collect();
            format!("  // {} ({}) Â· {}", short_author, self.commit_oid.short_hex(), short_sum)
        }
    }
}

impl Repository {
    /// Compute per-line blame attribution for `rel_path` (comparing current `buffer_text` against HEAD,
    /// then walking up to `max_commits` first-parent ancestors using Commit-Graph Bloom pruning when present).
    pub fn blame_buffer(
        &self,
        rel_path: &str,
        buffer_text: &str,
        max_commits: usize,
    ) -> Vec<BlameLine> {
        let cur_lines: Vec<&str> = buffer_text.lines().collect();
        let n = cur_lines.len();
        if n == 0 {
            return Vec::new();
        }

        let mut result: Vec<Option<BlameLine>> = vec![None; n];
        let mut remaining = n;

        let Some(head_oid) = self.head_oid() else {
            return vec![
                BlameLine {
                    commit_oid: Oid::ZERO,
                    author: "You".into(),
                    summary: "Uncommitted".into(),
                    uncommitted: true,
                };
                n
            ];
        };

        // Mark lines changed vs HEAD as uncommitted
        if let Some(head_bytes) = self.read_head_blob(rel_path) {
            let head_text = String::from_utf8_lossy(&head_bytes);
            for hunk in diff_lines(&head_text, buffer_text) {
                for line_idx in hunk.new_start..(hunk.new_start + hunk.new_len).min(n) {
                    if result[line_idx].is_none() {
                        result[line_idx] = Some(BlameLine {
                            commit_oid: Oid::ZERO,
                            author: "You".into(),
                            summary: "Uncommitted".into(),
                            uncommitted: true,
                        });
                        remaining -= 1;
                    }
                }
            }
        } else {
            return vec![
                BlameLine {
                    commit_oid: Oid::ZERO,
                    author: "You".into(),
                    summary: "Untracked".into(),
                    uncommitted: true,
                };
                n
            ];
        }

        // Walk first-parent history and attribute remaining lines to the oldest commit where they appeared
        let mut cur_oid = Some(head_oid);
        let mut steps = 0usize;
        let mut last_commit_info: Option<BlameLine> = None;

        while let Some(oid) = cur_oid {
            if remaining == 0 || steps >= max_commits {
                break;
            }
            steps += 1;
            let Some(commit) = self.read_commit(oid) else {
                break;
            };
            let blame_entry = BlameLine {
                commit_oid: commit.oid,
                author: commit.author.clone(),
                summary: commit.summary.clone(),
                uncommitted: false,
            };

            // Use Commit-Graph Changed-Path Bloom filter to skip commits that definitely didn't touch `rel_path`
            let parent_oid = commit.parents.first().copied();
            let may_have_changed = if let Some(cg) = &self.commit_graph {
                if let Some(entry) = cg.find_commit(&oid) {
                    cg.may_change_path(entry.pos, rel_path)
                } else {
                    true
                }
            } else {
                true
            };

            if may_have_changed {
                let cur_blob = self.read_blob_from_tree(commit.tree, rel_path);
                let parent_blob = parent_oid
                    .and_then(|p| self.read_commit(p))
                    .and_then(|pc| self.read_blob_from_tree(pc.tree, rel_path));

                match (cur_blob, parent_blob) {
                    (Some(cb), Some(pb)) => {
                        if cb != pb {
                            let c_str = String::from_utf8_lossy(&cb);
                            let p_str = String::from_utf8_lossy(&pb);
                            let hunks = diff_lines(&p_str, &c_str);
                            for h in hunks {
                                for li in h.new_start..(h.new_start + h.new_len).min(n) {
                                    if result[li].is_none() {
                                        result[li] = Some(blame_entry.clone());
                                        remaining -= 1;
                                    }
                                }
                            }
                        }
                    }
                    (Some(_), None) => {
                        // File was introduced in this commit â€” attribute all remaining lines here!
                        for slot in &mut result {
                            if slot.is_none() {
                                *slot = Some(blame_entry.clone());
                                remaining = remaining.saturating_sub(1);
                            }
                        }
                        break;
                    }
                    _ => {}
                }
            }

            last_commit_info = Some(blame_entry);
            cur_oid = parent_oid;
        }

        let fallback = last_commit_info.unwrap_or(BlameLine {
            commit_oid: head_oid,
            author: "HEAD".into(),
            summary: String::new(),
            uncommitted: false,
        });
        result
            .into_iter()
            .map(|opt| opt.unwrap_or_else(|| fallback.clone()))
            .collect()
    }

    fn read_blob_from_tree(&self, mut tree_oid: Oid, rel_path: &str) -> Option<Vec<u8>> {
        let parts: Vec<&str> = rel_path
            .split(['/', '\\'])
            .filter(|p| !p.is_empty())
            .collect();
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn blame_buffer_attributes_committed_and_uncommitted_lines() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let Some(repo) = Repository::discover(&repo_root) else {
            return;
        };
        let mut cargo_toml = std::fs::read_to_string(repo_root.join("Cargo.toml")).unwrap();
        cargo_toml.push_str("\n# uncommitted probe line\n");
        let blame = repo.blame_buffer("Cargo.toml", &cargo_toml, 64);
        assert!(blame.len() >= 2);
        assert!(!blame[0].uncommitted);
        assert!(blame[0].format_inline().starts_with("  // "));
        let last = blame.len() - 1;
        assert!(blame[last].uncommitted);
        assert_eq!(blame[last].format_inline(), "  // You (Uncommitted)");
    }
}
