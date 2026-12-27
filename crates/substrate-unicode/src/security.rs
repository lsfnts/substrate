//! UTS #39 confusable skeleton / spoof detection and UTR #36 Unicode security auditing.

use crate::norm::{NormForm, normalize};
use crate::props::{find_pair, gc, is_noncharacter, lookup_props, seq_slice};
use crate::ucd_data;

/// UTR #36 security risk category.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SecurityRiskKind {
    IllFormedUtf8,
    Noncharacter,
    BidiSpoofing,
    InvisibleCharacter,
    MixedScript,
    WholeScriptConfusable,
    SyntaxSpoofing,
    SuspiciousVariationSelector,
}

/// UTR #36 finding severity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SecuritySeverity {
    Info = 0,
    Warning = 1,
    High = 2,
    Critical = 3,
}

/// A single UTR #36 security finding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecurityFinding {
    pub kind: SecurityRiskKind,
    pub severity: SecuritySeverity,
    pub byte_offset: usize,
    pub byte_length: usize,
    pub codepoint: u32,
    pub message: String,
}

/// Configuration for [`audit_security`] and [`escape_unsafe`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SecurityAuditOptions {
    pub check_bidi: bool,
    pub check_invisible: bool,
    pub check_mixed_script: bool,
    pub check_syntax_spoofing: bool,
    pub check_variation_selectors: bool,
    pub allow_emoji_zwj: bool,
}

impl Default for SecurityAuditOptions {
    fn default() -> Self {
        Self {
            check_bidi: true,
            check_invisible: true,
            check_mixed_script: true,
            check_syntax_spoofing: true,
            check_variation_selectors: true,
            allow_emoji_zwj: true,
        }
    }
}

/// Result of [`audit_security`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SecurityAuditResult {
    pub findings: Vec<SecurityFinding>,
}

impl SecurityAuditResult {
    #[inline]
    pub fn is_safe(&self) -> bool {
        self.findings.is_empty()
    }

    #[inline]
    pub fn max_severity(&self) -> SecuritySeverity {
        self.findings
            .iter()
            .map(|f| f.severity)
            .max()
            .unwrap_or(SecuritySeverity::Info)
    }
}

/// Computes the UTS #39 confusable skeleton string for `s`:
/// `NFD(s) -> map each codepoint via SPOOF_MAP -> NFD(result)`.
pub fn confusable_skeleton(s: &str) -> String {
    let nfd = normalize(s, NormForm::Nfd);
    let mut mapped = String::with_capacity(nfd.len());
    for ch in nfd.chars() {
        let u = ch as u32;
        if let Some(packed) = find_pair(&ucd_data::SPOOF_MAP, u) {
            for &c in seq_slice(packed) {
                if let Some(ch2) = char::from_u32(c) {
                    mapped.push(ch2);
                }
            }
        } else {
            mapped.push(ch);
        }
    }
    normalize(&mapped, NormForm::Nfd)
}

/// Returns `true` if `a` and `b` are UTS #39 visually confusable (identical confusable skeletons).
#[inline]
pub fn are_confusable(a: &str, b: &str) -> bool {
    confusable_skeleton(a) == confusable_skeleton(b)
}

#[inline]
const fn is_bidi_explicit_control(cp: u32) -> bool {
    (cp >= 0x202A && cp <= 0x202E) || (cp >= 0x2066 && cp <= 0x2069)
}

#[inline]
const fn is_bidi_control(cp: u32) -> bool {
    is_bidi_explicit_control(cp) || cp == 0x200E || cp == 0x200F || cp == 0x061C
}

#[inline]
const fn is_variation_selector(cp: u32) -> bool {
    (cp >= 0xFE00 && cp <= 0xFE0F) || (cp >= 0xE0100 && cp <= 0xE01EF)
}

/// Audits raw bytes against UTR #36 Unicode security risks (BiDi Trojan Source,
/// mixed-script spoofing, invisible characters, ill-formed UTF-8, noncharacters, etc.).
pub fn audit_security(bytes: &[u8], opts: &SecurityAuditOptions) -> SecurityAuditResult {
    let mut findings = Vec::new();
    let mut seen_scripts: Vec<u8> = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        match std::str::from_utf8(&bytes[i..]) {
            Ok(valid) => {
                for (rel_off, ch) in valid.char_indices() {
                    let abs_off = i + rel_off;
                    let len = ch.len_utf8();
                    let cp = ch as u32;
                    let p = lookup_props(ch);

                    if is_noncharacter(cp) {
                        findings.push(SecurityFinding {
                            kind: SecurityRiskKind::Noncharacter,
                            severity: SecuritySeverity::Warning,
                            byte_offset: abs_off,
                            byte_length: len,
                            codepoint: cp,
                            message: format!("Unicode noncharacter U+{cp:04X}"),
                        });
                    }
                    if opts.check_bidi && is_bidi_control(cp) {
                        let sev = if is_bidi_explicit_control(cp) {
                            SecuritySeverity::Critical
                        } else {
                            SecuritySeverity::High
                        };
                        findings.push(SecurityFinding {
                            kind: SecurityRiskKind::BidiSpoofing,
                            severity: sev,
                            byte_offset: abs_off,
                            byte_length: len,
                            codepoint: cp,
                            message: format!("BiDi control character U+{cp:04X} (Trojan Source risk)"),
                        });
                    } else if opts.check_invisible && p.is_default_ignorable() && !is_variation_selector(cp) {
                        let allow_zwj = opts.allow_emoji_zwj && cp == 0x200D;
                        if !allow_zwj {
                            findings.push(SecurityFinding {
                                kind: SecurityRiskKind::InvisibleCharacter,
                                severity: SecuritySeverity::Warning,
                                byte_offset: abs_off,
                                byte_length: len,
                                codepoint: cp,
                                message: format!("Invisible/default-ignorable character U+{cp:04X}"),
                            });
                        }
                    }
                    if opts.check_variation_selectors && is_variation_selector(cp) && cp >= 0xE0100 {
                        findings.push(SecurityFinding {
                            kind: SecurityRiskKind::SuspiciousVariationSelector,
                            severity: SecuritySeverity::Warning,
                            byte_offset: abs_off,
                            byte_length: len,
                            codepoint: cp,
                            message: format!("Supplemental variation selector U+{cp:04X}"),
                        });
                    }
                    if opts.check_mixed_script && (gc::LU..=gc::LO).contains(&p.gc) {
                        let sc = p.script;
                        if sc != 0 && sc != 1 && !seen_scripts.contains(&sc) {
                            seen_scripts.push(sc);
                            if seen_scripts.len() == 2 {
                                findings.push(SecurityFinding {
                                    kind: SecurityRiskKind::MixedScript,
                                    severity: SecuritySeverity::High,
                                    byte_offset: abs_off,
                                    byte_length: len,
                                    codepoint: cp,
                                    message: "Mixed scripts detected (potential homograph spoofing)".to_owned(),
                                });
                            }
                        }
                    }
                }
                break;
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if valid_up_to > 0 {
                    let sub = audit_security(&bytes[i..i + valid_up_to], opts);
                    for mut f in sub.findings {
                        f.byte_offset += i;
                        findings.push(f);
                    }
                    i += valid_up_to;
                }
                let err_len = e.error_len().unwrap_or(1);
                findings.push(SecurityFinding {
                    kind: SecurityRiskKind::IllFormedUtf8,
                    severity: SecuritySeverity::High,
                    byte_offset: i,
                    byte_length: err_len,
                    codepoint: 0xFFFD,
                    message: "Ill-formed UTF-8 byte sequence".to_owned(),
                });
                i += err_len;
            }
        }
    }

    SecurityAuditResult { findings }
}

/// Replaces dangerous/invisible/BiDi/noncharacter/ill-formed sequences with visible `\u{XXXX}` or `\xXX` escapes.
pub fn escape_unsafe(bytes: &[u8], opts: &SecurityAuditOptions) -> String {
    let mut out = String::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match std::str::from_utf8(&bytes[i..]) {
            Ok(valid) => {
                for ch in valid.chars() {
                    let cp = ch as u32;
                    let p = lookup_props(ch);
                    let unsafe_ch = is_noncharacter(cp)
                        || (opts.check_bidi && is_bidi_control(cp))
                        || (opts.check_invisible
                            && p.is_default_ignorable()
                            && !(opts.allow_emoji_zwj && cp == 0x200D));
                    if unsafe_ch {
                        out.push_str(&format!("\\u{{{cp:04X}}}"));
                    } else {
                        out.push(ch);
                    }
                }
                break;
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                if valid_up_to > 0 {
                    out.push_str(&escape_unsafe(&bytes[i..i + valid_up_to], opts));
                    i += valid_up_to;
                }
                let err_len = e.error_len().unwrap_or(1);
                for &b in &bytes[i..i + err_len] {
                    out.push_str(&format!("\\x{b:02X}"));
                }
                i += err_len;
            }
        }
    }
    out
}

/// Strips noncharacters, balances unterminated BiDi overrides/embeddings/isolates with PDF/PDI,
/// and replaces ill-formed UTF-8 with `U+FFFD`.
pub fn sanitize_for_display(bytes: &[u8]) -> String {
    let s = String::from_utf8_lossy(bytes);
    let mut out = String::with_capacity(s.len());
    let mut embed_depth = 0usize;
    let mut isolate_depth = 0usize;

    for ch in s.chars() {
        let cp = ch as u32;
        if is_noncharacter(cp) {
            continue;
        }
        match cp {
            0x202A | 0x202B | 0x202D | 0x202E => embed_depth += 1,
            0x202C => embed_depth = embed_depth.saturating_sub(1),
            0x2066 | 0x2067 | 0x2068 => isolate_depth += 1,
            0x2069 => isolate_depth = isolate_depth.saturating_sub(1),
            _ => {}
        }
        out.push(ch);
    }
    for _ in 0..embed_depth {
        out.push('\u{202C}'); // PDF
    }
    for _ in 0..isolate_depth {
        out.push('\u{2069}'); // PDI
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SecurityIssueKind {
    TrojanSourceBidiControl,
    InvisibleCharacter,
    MixedScriptIdentifier,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodeSecurityFinding {
    pub byte_offset: usize,
    pub len: usize,
    pub codepoint: u32,
    pub kind: SecurityIssueKind,
}

/// Scan source code text for Trojan Source BiDi controls, invisible chars, and mixed-script identifiers.
pub fn scan_code_security(source: &str) -> Vec<CodeSecurityFinding> {
    if crate::simd::is_ascii(source.as_bytes()) {
        return Vec::new();
    }
    let opts = SecurityAuditOptions::default();
    let res = audit_security(source.as_bytes(), &opts);
    res.findings
        .into_iter()
        .filter_map(|f| {
            let kind = match f.kind {
                SecurityRiskKind::BidiSpoofing => SecurityIssueKind::TrojanSourceBidiControl,
                SecurityRiskKind::InvisibleCharacter => SecurityIssueKind::InvisibleCharacter,
                SecurityRiskKind::MixedScript => SecurityIssueKind::MixedScriptIdentifier,
                _ => return None,
            };
            let len = char::from_u32(f.codepoint).map_or(1, char::len_utf8);
            Some(CodeSecurityFinding {
                byte_offset: f.byte_offset,
                len,
                codepoint: f.codepoint,
                kind,
            })
        })
        .collect()
}
