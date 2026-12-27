//! Pure-Rust `Repository` with O(1) subtree-pruned tree diff, cached ODB/trees,
//! stat-cache short-circuited status, `GIT_SORT_TIME` revwalk, and `substrate-regex` search.

use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap, HashSet};
use std::fs;
use std::ops::{BitAnd, BitOr, BitOrAssign};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::config::GitConfig;
use crate::error::{GitError, Result};
use crate::ignore::{self, AttrValue};
use crate::index::{GitIndex, IndexEntry};
use crate::object::{Commit, ObjectKind, Signature, Tree, TreeEntry};
use crate::odb::Odb;
use crate::oid::Oid;
use crate::{refs, simd};

/// Bitflags matching `git_status_t` in libgit2.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Status(u32);

impl Status {
    pub const CURRENT: Self = Self(0);
    pub const INDEX_NEW: Self = Self(1 << 0);
    pub const INDEX_MODIFIED: Self = Self(1 << 1);
    pub const INDEX_DELETED: Self = Self(1 << 2);
    pub const INDEX_RENAMED: Self = Self(1 << 3);
    pub const INDEX_TYPECHANGE: Self = Self(1 << 4);
    pub const WT_NEW: Self = Self(1 << 7);
    pub const WT_MODIFIED: Self = Self(1 << 8);
    pub const WT_DELETED: Self = Self(1 << 9);
    pub const WT_RENAMED: Self = Self(1 << 11);
    pub const IGNORED: Self = Self(1 << 14);

    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn from_bits_truncate(bits: u32) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        (self.0 & other.0) != 0
    }
}

impl BitOr for Status {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

impl BitOrAssign for Status {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0 |= rhs.0;
    }
}

impl BitAnd for Status {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self(self.0 & rhs.0)
    }
}

#[derive(Default)]
struct RepoCache {
    trees: HashMap<Oid, Arc<Tree>>,
    commits: HashMap<Oid, Arc<Commit>>,
}

/// Pure-Rust Git repository handle (`Send + Sync`).
pub struct Repository {
    git_dir: PathBuf,
    workdir: Option<PathBuf>,
    odb: Odb,
    cache: Mutex<RepoCache>,
}

impl Repository {
    /// Discovers a Git repository starting at `start_path` and walking parent directories.
    /// Supports both `.git` directories and `.git` worktree/submodule pointer files (`gitdir:`).
    pub fn discover(start_path: &Path) -> Result<Self> {
        let mut cur = if start_path.is_file() {
            start_path.parent().unwrap_or(start_path).to_path_buf()
        } else {
            start_path.to_path_buf()
        };
        if let Ok(canon) = fs::canonicalize(&cur) {
            cur = canon;
        }

        loop {
            let dot_git = cur.join(".git");
            if dot_git.is_dir() && dot_git.join("HEAD").is_file() {
                return Ok(Self::from_paths(dot_git, Some(cur)));
            }
            if dot_git.is_file() {
                if let Ok(text) = fs::read_to_string(&dot_git) {
                    if let Some(rest) = text.trim().strip_prefix("gitdir:") {
                        let raw = PathBuf::from(rest.trim());
                        let resolved = if raw.is_absolute() {
                            raw
                        } else {
                            cur.join(raw)
                        };
                        let git_dir = fs::canonicalize(&resolved).unwrap_or(resolved);
                        return Ok(Self::from_paths(git_dir, Some(cur)));
                    }
                }
            }
            // Bare repository check.
            if cur.join("HEAD").is_file() && cur.join("objects").is_dir() {
                return Ok(Self::from_paths(cur, None));
            }
            if !cur.pop() {
                return Err(GitError::NotFound(format!(
                    "could not find Git repository from '{}'",
                    start_path.display()
                )));
            }
        }
    }

    /// Opens an existing Git repository at `path`.
    pub fn open(path: &Path) -> Result<Self> {
        let dot_git = path.join(".git");
        if dot_git.is_dir() {
            let wd = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
            return Ok(Self::from_paths(wd.join(".git"), Some(wd)));
        }
        if path.join("HEAD").is_file() && path.join("objects").is_dir() {
            let gd = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
            return Ok(Self::from_paths(gd, None));
        }
        Self::discover(path)
    }

    /// Initializes a new non-bare Git repository at `path`.
    pub fn init(path: &Path) -> Result<Self> {
        fs::create_dir_all(path)?;
        let wd = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
        let git_dir = wd.join(".git");
        fs::create_dir_all(git_dir.join("objects/pack"))?;
        fs::create_dir_all(git_dir.join("refs/heads"))?;
        fs::create_dir_all(git_dir.join("refs/tags"))?;
        fs::create_dir_all(git_dir.join("info"))?;

        if !git_dir.join("HEAD").exists() {
            fs::write(git_dir.join("HEAD"), "ref: refs/heads/master\n")?;
        }
        if !git_dir.join("config").exists() {
            fs::write(
                git_dir.join("config"),
                "[core]\n\trepositoryformatversion = 0\n\tfilemode = true\n\tbare = false\n",
            )?;
        }
        Ok(Self::from_paths(git_dir, Some(wd)))
    }

    fn from_paths(git_dir: PathBuf, workdir: Option<PathBuf>) -> Self {
        let odb = Odb::new(&git_dir);
        Self {
            git_dir,
            workdir,
            odb,
            cache: Mutex::new(RepoCache::default()),
        }
    }

    /// Returns the working directory path (or `None` for bare repositories).
    #[inline]
    pub fn workdir(&self) -> Option<&Path> {
        self.workdir.as_deref()
    }

    /// Returns the `.git` directory path.
    #[inline]
    pub fn path(&self) -> &Path {
        &self.git_dir
    }

    /// Returns the underlying Object Database.
    #[inline]
    pub fn odb(&self) -> &Odb {
        &self.odb
    }

    /// Resolves `HEAD` to its commit [`Oid`].
    pub fn head_oid(&self) -> Result<Oid> {
        refs::resolve_head(&self.git_dir)
    }

    /// Resolves a Git revspec (`HEAD`, `HEAD~2`, branch, tag, hex prefix) to its [`Oid`].
    pub fn revparse_single(&self, spec: &str) -> Result<Oid> {
        refs::revparse_single(&self.git_dir, &self.odb, spec)
    }

    /// Reads and caches a parsed [`Commit`].
    pub fn read_commit(&self, oid: Oid) -> Result<Arc<Commit>> {
        if let Ok(cache) = self.cache.lock() {
            if let Some(c) = cache.commits.get(&oid) {
                return Ok(Arc::clone(c));
            }
        }
        let obj = self.odb.read(oid)?;
        if obj.kind != ObjectKind::Commit {
            return Err(GitError::InvalidObject(format!(
                "expected commit for {oid}, found {}",
                obj.kind.as_str()
            )));
        }
        let commit = Arc::new(Commit::parse(oid, &obj.data)?);
        if let Ok(mut cache) = self.cache.lock() {
            cache.commits.insert(oid, Arc::clone(&commit));
        }
        Ok(commit)
    }

    /// Reads and caches a parsed [`Tree`].
    pub fn read_tree(&self, oid: Oid) -> Result<Arc<Tree>> {
        if let Ok(cache) = self.cache.lock() {
            if let Some(t) = cache.trees.get(&oid) {
                return Ok(Arc::clone(t));
            }
        }
        let obj = self.odb.read(oid)?;
        if obj.kind != ObjectKind::Tree {
            return Err(GitError::InvalidObject(format!(
                "expected tree for {oid}, found {}",
                obj.kind.as_str()
            )));
        }
        let tree = Arc::new(Tree::parse(oid, &obj.data)?);
        if let Ok(mut cache) = self.cache.lock() {
            cache.trees.insert(oid, Arc::clone(&tree));
        }
        Ok(tree)
    }

    /// Reads the raw bytes of a blob at `rel_path` in `HEAD`.
    pub fn head_blob(&self, rel_path: &Path) -> Option<Vec<u8>> {
        let head = self.head_oid().ok()?;
        let commit_oid = refs::peel_to_commit(&self.odb, head).ok()?;
        let commit = self.read_commit(commit_oid).ok()?;
        let rel = normalize_rel(rel_path);
        let blob_oid = self.lookup_tree_path(commit.tree, &rel).ok()??;
        let obj = self.odb.read(blob_oid).ok()?;
        if obj.kind == ObjectKind::Blob {
            Some(obj.data)
        } else {
            None
        }
    }

    /// Checks whether `rel_path` is ignored by `.gitignore` or `.git/info/exclude`.
    pub fn status_should_ignore(&self, rel: &Path) -> Result<bool> {
        let wd = self
            .workdir
            .as_deref()
            .ok_or_else(|| GitError::NotFound("bare repository has no workdir".into()))?;
        let rel_str = normalize_rel(rel);
        Ok(ignore::is_ignored(wd, &self.git_dir, &rel_str))
    }

    /// Computes Git status flags for a single relative path.
    pub fn status_file(&self, rel: &Path) -> Result<Status> {
        let wd = self
            .workdir
            .as_deref()
            .ok_or_else(|| GitError::NotFound("bare repository has no workdir".into()))?;
        let rel_str = normalize_rel(rel);
        let index = GitIndex::read(&self.git_dir)?;
        let head_oid = self.head_blob_oid(&rel_str);
        let idx_entry = index.entries.get(&rel_str);

        let mut status = Status::CURRENT;

        // HEAD vs Index
        match (head_oid, idx_entry) {
            (None, Some(_)) => status |= Status::INDEX_NEW,
            (Some(_), None) => status |= Status::INDEX_DELETED,
            (Some(h), Some(ie)) if h != ie.oid => status |= Status::INDEX_MODIFIED,
            _ => {}
        }

        // Index vs Workdir
        let full = wd.join(&rel_str);
        match (idx_entry, full.is_file()) {
            (None, true) => {
                if ignore::is_ignored(wd, &self.git_dir, &rel_str) {
                    status |= Status::IGNORED;
                } else {
                    status |= Status::WT_NEW;
                }
            }
            (Some(_), false) => status |= Status::WT_DELETED,
            (Some(ie), true) => {
                if workdir_file_differs(&full, ie) {
                    status |= Status::WT_MODIFIED;
                }
            }
            (None, false) => {}
        }

        Ok(status)
    }

    /// Collects all non-clean statuses across HEAD, index, and working tree (excluding ignored files).
    pub fn collect_statuses(&self) -> Vec<(String, Status)> {
        let Some(wd) = self.workdir.as_deref() else {
            return Vec::new();
        };
        let index = GitIndex::read(&self.git_dir).unwrap_or_default();
        let mut head_files = BTreeMap::new();
        if let Ok(head) = self.head_oid() {
            if let Ok(c_oid) = refs::peel_to_commit(&self.odb, head) {
                if let Ok(commit) = self.read_commit(c_oid) {
                    let _ = self.flatten_tree(commit.tree, "", &mut head_files);
                }
            }
        }

        let mut wt_files = BTreeSet::new();
        walk_workdir(wd, wd, &self.git_dir, &mut wt_files);

        let mut all_paths = BTreeSet::new();
        for k in head_files.keys() {
            all_paths.insert(k.clone());
        }
        for k in index.entries.keys() {
            all_paths.insert(k.clone());
        }
        for k in &wt_files {
            all_paths.insert(k.clone());
        }

        let mut out = Vec::new();
        for rel in all_paths {
            let h = head_files.get(&rel).copied();
            let ie = index.entries.get(&rel);
            let on_disk = wt_files.contains(&rel);

            let mut status = Status::CURRENT;
            match (h, ie) {
                (None, Some(_)) => status |= Status::INDEX_NEW,
                (Some(_), None) => status |= Status::INDEX_DELETED,
                (Some(ho), Some(e)) if ho != e.oid => status |= Status::INDEX_MODIFIED,
                _ => {}
            }
            match (ie, on_disk) {
                (None, true) => {
                    if !ignore::is_ignored(wd, &self.git_dir, &rel) {
                        status |= Status::WT_NEW;
                    }
                }
                (Some(_), false) => status |= Status::WT_DELETED,
                (Some(e), true) => {
                    if workdir_file_differs(&wd.join(&rel), e) {
                        status |= Status::WT_MODIFIED;
                    }
                }
                (None, false) => {}
            }
            if !status.is_empty() {
                out.push((rel, status));
            }
        }
        out
    }

    /// Walks up to `max_commits` from `HEAD` ordered by commit timestamp descending (`GIT_SORT_TIME`),
    /// using O(1) subtree-pruned parent tree diffs and returning `(rel_path, weight)` hits.
    pub fn collect_recency(&self, max_commits: usize) -> Vec<(String, i32)> {
        let Ok(head) = self.head_oid() else {
            return Vec::new();
        };
        let Ok(start_oid) = refs::peel_to_commit(&self.odb, head) else {
            return Vec::new();
        };
        let Ok(start_commit) = self.read_commit(start_oid) else {
            return Vec::new();
        };

        let mut heap: BinaryHeap<(i64, Oid)> = BinaryHeap::new();
        let mut visited: HashSet<Oid> = HashSet::new();
        heap.push((start_commit.committer.timestamp, start_oid));
        visited.insert(start_oid);

        let mut out = Vec::new();
        let mut depth = 0usize;

        while depth < max_commits {
            let Some((_, oid)) = heap.pop() else { break };
            let Ok(commit) = self.read_commit(oid) else {
                continue;
            };
            let parent_tree = commit
                .parents
                .first()
                .and_then(|&p| self.read_commit(p).ok())
                .map(|pc| pc.tree);

            let mut changed = Vec::new();
            let _ = self.diff_trees_pruned(parent_tree, Some(commit.tree), "", &mut changed);
            let weight: i32 = if depth <= 4 {
                4
            } else if depth <= 19 {
                2
            } else {
                1
            };
            for path in changed {
                out.push((path, weight));
            }

            for &p in &commit.parents {
                if visited.insert(p) {
                    if let Ok(pc) = self.read_commit(p) {
                        heap.push((pc.committer.timestamp, p));
                    }
                }
            }
            depth += 1;
        }

        out
    }

    /// Returns all relative paths changed between `rev_spec` and the current index + working tree.
    pub fn changed_since(&self, rev_spec: &str) -> Result<Vec<String>> {
        let wd = self
            .workdir
            .as_deref()
            .ok_or_else(|| GitError::NotFound("bare repository has no workdir".into()))?;
        let target = self.revparse_single(rev_spec)?;
        let c_oid = refs::peel_to_commit(&self.odb, target)?;
        let commit = self.read_commit(c_oid)?;

        let mut base_files = BTreeMap::new();
        self.flatten_tree(commit.tree, "", &mut base_files)?;

        let index = GitIndex::read(&self.git_dir).unwrap_or_default();
        let mut wt_files = BTreeSet::new();
        walk_workdir(wd, wd, &self.git_dir, &mut wt_files);

        let mut all_paths = BTreeSet::new();
        for k in base_files.keys() {
            all_paths.insert(k.clone());
        }
        for k in index.entries.keys() {
            all_paths.insert(k.clone());
        }
        for k in &wt_files {
            all_paths.insert(k.clone());
        }

        let mut changed = Vec::new();
        for rel in all_paths {
            let base_oid = base_files.get(&rel).copied();
            let full = wd.join(&rel);
            let on_disk = wt_files.contains(&rel);
            let idx = index.entries.get(&rel);

            let is_changed = match (base_oid, idx, on_disk) {
                (Some(b), Some(ie), true) => {
                    b != ie.oid || workdir_file_differs(&full, ie)
                }
                (Some(_), _, false) => true, // deleted in workdir
                (Some(b), None, true) => {
                    // Unstaged or removed from index: compare file hash with base_oid.
                    hash_workdir_file(&full).map(|h| h != b).unwrap_or(true)
                }
                (None, Some(_), _) => true, // added in index
                (None, None, true) => !ignore::is_ignored(wd, &self.git_dir, &rel),
                (None, None, false) => false,
            };
            if is_changed {
                changed.push(rel);
            }
        }
        Ok(changed)
    }

    /// Resolves a `.gitattributes` attribute for `rel_path`.
    pub fn get_attr(&self, rel: &Path, name: &str) -> AttrValue {
        let Some(wd) = self.workdir.as_deref() else {
            return AttrValue::Unspecified;
        };
        let rel_str = normalize_rel(rel);
        ignore::get_attribute(wd, &self.git_dir, &rel_str, name)
    }

    /// Reads a string value from `.git/config` (layered over `~/.gitconfig`).
    pub fn config_get_string(&self, key: &str) -> Option<String> {
        let cfg = GitConfig::load(&self.git_dir);
        cfg.get_string(key).map(|s| s.to_string())
    }

    /// Sets a string value in `.git/config`.
    pub fn config_set_str(&self, key: &str, val: &str) -> Result<()> {
        GitConfig::set_string(&self.git_dir, key, val)
    }

    /// Searches config entries matching a `substrate-regex` pattern.
    pub fn config_entries_matching(&self, pattern: &str) -> Result<Vec<(String, String)>> {
        let cfg = GitConfig::load(&self.git_dir);
        cfg.entries_matching(pattern)
    }

    /// Commits a set of `(rel_path, bytes)` blobs directly into the ODB, builds nested trees,
    /// updates the index and `HEAD` ref, and returns the new commit [`Oid`].
    pub fn commit_blobs(&self, files: &[(&str, &[u8])]) -> Result<Oid> {
        let mut index = GitIndex::read(&self.git_dir).unwrap_or_default();
        for &(raw_name, data) in files {
            let name = raw_name.trim_start_matches('/').replace('\\', "/");
            let blob_oid = self.odb.write(ObjectKind::Blob, data)?;
            let mut entry = IndexEntry::new_blob(name.clone(), blob_oid, data.len() as u32, 0o100644);
            // If file exists in workdir, capture its stat metadata for fast status short-circuit.
            if let Some(wd) = self.workdir.as_deref() {
                if let Ok(meta) = fs::metadata(wd.join(&name)) {
                    if let Ok(modified) = meta.modified() {
                        if let Ok(dur) = modified.duration_since(UNIX_EPOCH) {
                            entry.mtime_sec = dur.as_secs() as u32;
                            entry.mtime_nsec = dur.subsec_nanos();
                        }
                    }
                    entry.file_size = meta.len() as u32;
                }
            }
            index.entries.insert(name, entry);
        }
        index.write(&self.git_dir)?;

        let tree_oid = self.write_tree_from_index(&index)?;
        let parents: Vec<Oid> = self.head_oid().ok().into_iter().collect();
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let sig = Signature {
            name: "test".to_string(),
            email: "test@example.com".to_string(),
            timestamp: now,
            tz_offset: "+0000".to_string(),
        };
        let payload = Commit::serialize(tree_oid, &parents, &sig, &sig, "commit");
        let commit_oid = self.odb.write(ObjectKind::Commit, &payload)?;

        if let Some(sym) = refs::head_symbolic_target(&self.git_dir)? {
            refs::update_ref(&self.git_dir, &sym, commit_oid)?;
        } else {
            refs::update_ref(&self.git_dir, "HEAD", commit_oid)?;
        }
        Ok(commit_oid)
    }

    // ------------------------------------------------------------------------
    // Internal Tree Helpers (O(1) subtree-pruned diff + recursive tree build)
    // ------------------------------------------------------------------------

    fn head_blob_oid(&self, rel_str: &str) -> Option<Oid> {
        let head = self.head_oid().ok()?;
        let c_oid = refs::peel_to_commit(&self.odb, head).ok()?;
        let commit = self.read_commit(c_oid).ok()?;
        self.lookup_tree_path(commit.tree, rel_str).ok()?
    }

    fn lookup_tree_path(&self, mut tree_oid: Oid, rel: &str) -> Result<Option<Oid>> {
        let parts: Vec<&str> = rel.split('/').filter(|p| !p.is_empty()).collect();
        if parts.is_empty() {
            return Ok(None);
        }
        for (idx, &part) in parts.iter().enumerate() {
            let tree = self.read_tree(tree_oid)?;
            let Some(entry) = tree.get(part) else {
                return Ok(None);
            };
            if idx + 1 == parts.len() {
                return Ok(Some(entry.oid));
            }
            if !entry.is_tree() {
                return Ok(None);
            }
            tree_oid = entry.oid;
        }
        Ok(None)
    }

    fn flatten_tree(
        &self,
        tree_oid: Oid,
        prefix: &str,
        out: &mut BTreeMap<String, Oid>,
    ) -> Result<()> {
        let tree = self.read_tree(tree_oid)?;
        for e in &tree.entries {
            let path = if prefix.is_empty() {
                e.name.clone()
            } else {
                format!("{prefix}/{}", e.name)
            };
            if e.is_tree() {
                self.flatten_tree(e.oid, &path, out)?;
            } else {
                out.insert(path, e.oid);
            }
        }
        Ok(())
    }

    /// O(1) subtree-pruned tree diff: skips identical subtree OIDs without reading or descending!
    fn diff_trees_pruned(
        &self,
        old_oid: Option<Oid>,
        new_oid: Option<Oid>,
        prefix: &str,
        changed: &mut Vec<String>,
    ) -> Result<()> {
        if old_oid == new_oid {
            return Ok(());
        }
        let old_entries: HashMap<&str, &TreeEntry>;
        let old_tree = match old_oid {
            Some(o) => Some(self.read_tree(o)?),
            None => None,
        };
        let new_tree = match new_oid {
            Some(o) => Some(self.read_tree(o)?),
            None => None,
        };

        old_entries = match &old_tree {
            Some(t) => t.entries.iter().map(|e| (e.name.as_str(), e)).collect(),
            None => HashMap::new(),
        };
        let new_entries: HashMap<&str, &TreeEntry> = match &new_tree {
            Some(t) => t.entries.iter().map(|e| (e.name.as_str(), e)).collect(),
            None => HashMap::new(),
        };

        // Check added / modified entries in `new_tree`.
        if let Some(nt) = &new_tree {
            for ne in &nt.entries {
                let path = if prefix.is_empty() {
                    ne.name.clone()
                } else {
                    format!("{prefix}/{}", ne.name)
                };
                match old_entries.get(ne.name.as_str()) {
                    Some(oe) if oe.oid == ne.oid && oe.mode == ne.mode => {
                        // Identical blob or subtree -> O(1) prune!
                    }
                    Some(oe) if oe.is_tree() && ne.is_tree() => {
                        self.diff_trees_pruned(Some(oe.oid), Some(ne.oid), &path, changed)?;
                    }
                    _ => {
                        if ne.is_tree() {
                            self.diff_trees_pruned(None, Some(ne.oid), &path, changed)?;
                        } else {
                            changed.push(path);
                        }
                    }
                }
            }
        }

        // Check deleted entries in `old_tree`.
        if let Some(ot) = &old_tree {
            for oe in &ot.entries {
                if !new_entries.contains_key(oe.name.as_str()) {
                    let path = if prefix.is_empty() {
                        oe.name.clone()
                    } else {
                        format!("{prefix}/{}", oe.name)
                    };
                    if oe.is_tree() {
                        self.diff_trees_pruned(Some(oe.oid), None, &path, changed)?;
                    } else {
                        changed.push(path);
                    }
                }
            }
        }

        Ok(())
    }

    fn write_tree_from_index(&self, index: &GitIndex) -> Result<Oid> {
        let mut root = TreeNode::default();
        for entry in index.entries.values() {
            let parts: Vec<&str> = entry.path.split('/').filter(|p| !p.is_empty()).collect();
            root.insert(&parts, entry.mode, entry.oid);
        }
        self.flush_tree_node(&root)
    }

    fn flush_tree_node(&self, node: &TreeNode) -> Result<Oid> {
        let mut entries = Vec::with_capacity(node.files.len() + node.dirs.len());
        for (name, &(mode, oid)) in &node.files {
            entries.push(TreeEntry {
                mode,
                name: name.clone(),
                oid,
            });
        }
        for (name, sub) in &node.dirs {
            let sub_oid = self.flush_tree_node(sub)?;
            entries.push(TreeEntry {
                mode: 0o040000,
                name: name.clone(),
                oid: sub_oid,
            });
        }
        let raw = Tree::serialize(&entries);
        self.odb.write(ObjectKind::Tree, &raw)
    }
}

#[derive(Default)]
struct TreeNode {
    files: BTreeMap<String, (u32, Oid)>,
    dirs: BTreeMap<String, TreeNode>,
}

impl TreeNode {
    fn insert(&mut self, parts: &[&str], mode: u32, oid: Oid) {
        if parts.is_empty() {
            return;
        }
        if parts.len() == 1 {
            self.files.insert(parts[0].to_string(), (mode, oid));
        } else {
            self.dirs
                .entry(parts[0].to_string())
                .or_default()
                .insert(&parts[1..], mode, oid);
        }
    }
}

fn normalize_rel(p: &Path) -> String {
    p.to_string_lossy()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_start_matches('/')
        .to_string()
}

fn hash_workdir_file(path: &Path) -> Result<Oid> {
    let data = fs::read(path)?;
    Ok(simd::sha1_git_object("blob", &data))
}

/// Stat-cache short-circuit + SHA-NI content verification.
fn workdir_file_differs(full: &Path, ie: &IndexEntry) -> bool {
    let Ok(meta) = fs::metadata(full) else {
        return true;
    };
    let size = meta.len() as u32;
    if size != ie.file_size {
        return true;
    }
    if ie.mtime_sec != 0 {
        if let Ok(modified) = meta.modified() {
            if let Ok(dur) = modified.duration_since(UNIX_EPOCH) {
                if dur.as_secs() as u32 == ie.mtime_sec && dur.subsec_nanos() == ie.mtime_nsec {
                    return false;
                }
            }
        }
    }
    match hash_workdir_file(full) {
        Ok(oid) => oid != ie.oid,
        Err(_) => true,
    }
}

fn walk_workdir(root: &Path, dir: &Path, git_dir: &Path, out: &mut BTreeSet<String>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    for entry in rd.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        if name == ".git" {
            continue;
        }
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let rel_str = normalize_rel(rel);
        if path.is_dir() {
            if !ignore::is_ignored(root, git_dir, &rel_str) {
                walk_workdir(root, &path, git_dir, out);
            }
        } else if path.is_file() {
            out.insert(rel_str);
        }
    }
}
