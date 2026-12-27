//! 100% pure Rust, zero-external-dependency Git engine with cascading multi-ISA SIMD
//! (`AVX-512BW -> AVX2 -> SSE4.2 -> SHA-NI -> NEON -> SWAR Scalar`), pure-Rust zlib/DEFLATE,
//! Packfile v2 (`OFS_DELTA`/`REF_DELTA`), Index v2–v4, O(1) subtree-pruned tree diffs,
//! and `substrate-regex` (replacing PCRE2).

#[forbid(unsafe_code)]
pub mod config;
#[forbid(unsafe_code)]
pub mod error;
#[forbid(unsafe_code)]
pub mod ide;
#[forbid(unsafe_code)]
pub mod ignore;
#[forbid(unsafe_code)]
pub mod index;
#[forbid(unsafe_code)]
pub mod object;
#[forbid(unsafe_code)]
pub mod odb;
#[forbid(unsafe_code)]
pub mod oid;
#[forbid(unsafe_code)]
pub mod refs;
#[forbid(unsafe_code)]
pub mod repo;
pub mod simd;
#[forbid(unsafe_code)]
pub mod zlib;

pub use config::GitConfig;
pub use error::{GitError, Result};
pub use ignore::AttrValue;
pub use index::{GitIndex, IndexEntry};
pub use object::{Commit, GitObject, ObjectKind, Signature, Tag, Tree, TreeEntry};
pub use odb::Odb;
pub use oid::Oid;
pub use repo::{Repository, Status};
pub use simd::{Sha1, active_simd_isa, sha1_bytes, sha1_git_object};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;
    use std::process::Command;

    #[test]
    fn sha1_matches_official_git_blob_vectors() {
        // `printf '' | git hash-object --stdin` == e69de29bb2d1d6434b8b29ae775ad8c2e48c5391
        assert_eq!(
            sha1_git_object("blob", b"").to_hex(),
            "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"
        );
        // `printf 'hello\n' | git hash-object --stdin` == ce013625030ba8dba906f756967f9e9ca394464a
        assert_eq!(
            sha1_git_object("blob", b"hello\n").to_hex(),
            "ce013625030ba8dba906f756967f9e9ca394464a"
        );
    }

    #[test]
    fn zlib_roundtrip_and_adler32() {
        let payload = b"100% pure Rust zlib stream for git2xx packfiles and loose objects!".repeat(50);
        let compressed = zlib::deflate_zlib(&payload);
        let (decompressed, consumed) = zlib::inflate_zlib_with_consumed(&compressed).unwrap();
        assert_eq!(decompressed, payload);
        assert_eq!(consumed, compressed.len());
    }

    #[test]
    fn interop_with_real_git_cli_packfiles_and_deltas() {
        let tmp = std::env::temp_dir().join(format!("git2xx-real-git-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let run = |args: &[&str]| {
            let status = Command::new("git")
                .current_dir(&tmp)
                .args(args)
                .env("GIT_AUTHOR_NAME", "Tester")
                .env("GIT_AUTHOR_EMAIL", "test@example.com")
                .env("GIT_COMMITTER_NAME", "Tester")
                .env("GIT_COMMITTER_EMAIL", "test@example.com")
                .status()
                .expect("git CLI must be installed");
            assert!(status.success(), "git {:?} failed", args);
        };

        run(&["init"]);
        fs::write(tmp.join(".gitignore"), "*.log\nbuild/\n!important.log\n").unwrap();
        fs::write(tmp.join(".gitattributes"), "*.rs text eol=lf\n*.bin binary\n").unwrap();
        fs::create_dir_all(tmp.join("src")).unwrap();
        fs::write(tmp.join("src/main.rs"), "fn main() {\n    println!(\"v1\");\n}\n").unwrap();
        run(&["add", "."]);
        run(&["commit", "-m", "initial"]);

        // Second commit modifying main.rs to produce delta-compressed packfile on `git gc`.
        fs::write(
            tmp.join("src/main.rs"),
            "fn main() {\n    println!(\"v2 with delta\");\n}\n",
        )
        .unwrap();
        run(&["add", "src/main.rs"]);
        run(&["commit", "-m", "second"]);

        // Force packfiles (.pack + .idx v2 + OFS_DELTA) and packed-refs!
        run(&["gc", "--aggressive", "--prune=now"]);

        let repo = Repository::discover(&tmp.join("src")).unwrap();
        assert_eq!(
            repo.head_blob(Path::new("src/main.rs")).unwrap(),
            b"fn main() {\n    println!(\"v2 with delta\");\n}\n"
        );
        assert!(repo.status_should_ignore(Path::new("debug.log")).unwrap());
        assert!(!repo.status_should_ignore(Path::new("important.log")).unwrap());
        assert_eq!(
            repo.get_attr(Path::new("src/main.rs"), "eol"),
            AttrValue::String("lf".into())
        );
        assert_eq!(repo.get_attr(Path::new("a.bin"), "text"), AttrValue::False);

        // Verify revparse_single HEAD~1 and changed_since across packed commits!
        let changed = repo.changed_since("HEAD~1").unwrap();
        assert!(changed.contains(&"src/main.rs".to_string()));

        // Verify recency walk across packed commits!
        let recency = repo.collect_recency(10);
        assert!(recency.iter().any(|(p, w)| p == "src/main.rs" && *w == 4));

        // Verify config regex matching powered by substrate-regex!
        let core_entries = repo.config_entries_matching(r"^core\.").unwrap();
        assert!(!core_entries.is_empty());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn packed_objects_read_the_same_ranged_and_whole() {
        let tmp = std::env::temp_dir().join(format!("git2xx-pack-reads-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let run = |args: &[&str], input: &str| {
            let mut child = Command::new("git")
                .current_dir(&tmp)
                .args(args)
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::piped())
                .spawn()
                .expect("git CLI must be installed");
            std::io::Write::write_all(&mut child.stdin.take().unwrap(), input.as_bytes()).unwrap();
            let out = child.wait_with_output().unwrap();
            assert!(out.status.success(), "git {args:?} failed");
            String::from_utf8(out.stdout).unwrap()
        };

        // A growing file gives delta chains; 120 commits give more objects than are read ranged.
        run(&["init", "-q"], "");
        let (mut text, mut history) = (String::new(), String::new());
        for i in 0..120 {
            text.push_str(&format!("line {i}: {}\n", "lorem ipsum dolor sit amet ".repeat(4)));
            history.push_str(&format!(
                "commit refs/heads/main\ncommitter Tester <test@example.com> {i} +0000\ndata 4\ngrow\n\
                 M 100644 inline grow.txt\ndata {}\n{text}\n",
                text.len()
            ));
        }
        run(&["fast-import", "--quiet"], &history);
        run(&["repack", "-adfq"], "");
        let listed = run(&["rev-list", "--objects", "--all"], "");
        let oids: Vec<Oid> =
            listed.lines().map(|l| Oid::from_hex(&l[..40]).unwrap()).collect();
        assert!(oids.len() > 300);

        let repo = Repository::discover(&tmp).unwrap();
        for &oid in &oids {
            let obj = repo.odb().read(oid).unwrap();
            assert_eq!(simd::sha1_git_object(obj.kind.as_str(), &obj.data), oid);
        }
        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn fuzz_regressions_index_v4_and_delta_hardening() {
        // 1. Delta varint shift overflow (12 continuation bytes) must return Err, never panic.
        assert!(odb::apply_git_delta(b"abc", &[0x80; 12]).is_err());
        // 2. Truncated delta copy opcode must return Err, never panic.
        assert!(odb::apply_git_delta(b"abc", &[3, 3, 0x81]).is_err());
        // 3. Malicious huge dst_size must not OOM.
        assert!(odb::apply_git_delta(b"", &[0, 0xFF, 0xFF, 0xFF, 0xFF, 0x0F]).is_err());

        // 4. Index v4 prefix compression stripping into invalid/multi-byte UTF-8 must not panic.
        let mut d = b"DIRC\x00\x00\x00\x04\x00\x00\x00\x02".to_vec();
        d.extend_from_slice(&[0u8; 62]);
        d.extend_from_slice(b"\x00a\xFF\xFEb\x00");
        d.extend_from_slice(&[0u8; 62]);
        d.extend_from_slice(b"\x02c\x00");
        let sha = sha1_bytes(&d);
        d.extend_from_slice(&sha);
        let idx = GitIndex::parse(&d).expect("v4 index with non-utf8 bytes should parse safely");
        assert_eq!(idx.entries.len(), 2);

        // 5. Index v4 varint overflow must return Err, never panic.
        let mut ov = b"DIRC\x00\x00\x00\x04\x00\x00\x00\x01".to_vec();
        ov.extend_from_slice(&[0u8; 62]);
        ov.extend_from_slice(&[0xFF; 12]);
        ov.push(0);
        let sha_ov = sha1_bytes(&ov);
        ov.extend_from_slice(&sha_ov);
        assert!(GitIndex::parse(&ov).is_err());
    }
}
