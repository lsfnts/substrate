//! Line diff & IDE gutter hunk markers (Added / Modified / Deleted).

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GutterChange {
    Added,
    Modified,
    DeletedAbove,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiffHunk {
    pub old_start: usize,
    pub old_len: usize,
    pub new_start: usize,
    pub new_len: usize,
    pub kind: GutterChange,
}

/// Compute line-level diff hunks between `old_text` (HEAD) and `new_text` (worktree buffer).
pub fn diff_lines(old_text: &str, new_text: &str) -> Vec<DiffHunk> {
    let old: Vec<&str> = old_text.lines().collect();
    let new: Vec<&str> = new_text.lines().collect();

    // Trim common prefix and suffix for O(1) unchanged-file fast path.
    let mut prefix = 0usize;
    let min_len = old.len().min(new.len());
    while prefix < min_len && old[prefix] == new[prefix] {
        prefix += 1;
    }
    if prefix == old.len() && prefix == new.len() {
        return Vec::new();
    }

    let mut suffix = 0usize;
    while suffix < (old.len() - prefix).min(new.len() - prefix)
        && old[old.len() - 1 - suffix] == new[new.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let a = &old[prefix..old.len() - suffix];
    let b = &new[prefix..new.len() - suffix];

    // Bounded DP LCS for crisp minimal hunks; fallback to single hunk for huge diffs.
    if a.len().saturating_mul(b.len()) > 2_000_000 {
        let kind = if a.is_empty() {
            GutterChange::Added
        } else if b.is_empty() {
            GutterChange::DeletedAbove
        } else {
            GutterChange::Modified
        };
        return vec![DiffHunk {
            old_start: prefix,
            old_len: a.len(),
            new_start: prefix,
            new_len: b.len(),
            kind,
        }];
    }

    let m = a.len();
    let n = b.len();
    let mut dp = vec![0u32; (m + 1) * (n + 1)];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            dp[i * (n + 1) + j] = if a[i] == b[j] {
                dp[(i + 1) * (n + 1) + (j + 1)] + 1
            } else {
                dp[(i + 1) * (n + 1) + j].max(dp[i * (n + 1) + (j + 1)])
            };
        }
    }

    let mut hunks = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    while i < m || j < n {
        if i < m && j < n && a[i] == b[j] {
            i += 1;
            j += 1;
            continue;
        }
        let oi = i;
        let nj = j;
        while (i < m || j < n) && !(i < m && j < n && a[i] == b[j]) {
            if i < m && (j == n || dp[(i + 1) * (n + 1) + j] >= dp[i * (n + 1) + (j + 1)]) {
                i += 1;
            } else {
                j += 1;
            }
        }
        let old_len = i - oi;
        let new_len = j - nj;
        let kind = match (old_len, new_len) {
            (0, _) => GutterChange::Added,
            (_, 0) => GutterChange::DeletedAbove,
            _ => GutterChange::Modified,
        };
        hunks.push(DiffHunk {
            old_start: prefix + oi,
            old_len,
            new_start: prefix + nj,
            new_len,
            kind,
        });
    }
    hunks
}
