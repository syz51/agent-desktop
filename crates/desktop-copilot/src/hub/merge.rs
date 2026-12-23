//! Deterministic document merge & conflict handling for Hub-synced files
//! (`profile.md`, `playbooks/<slug>.md`, and `copilot.shared.toml`).

use std::collections::HashSet;

use sha2::{Digest, Sha256};

use crate::types::{CopilotError, merge_toml_tables};

/// Outcome of merging an incoming spoke edit against a newer Hub revision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DocMergeOutcome {
    /// Clean automatic merge with zero conflict (e.g. concurrent `profile.md` rule additions).
    Clean(String),
    /// Last-writer-wins fallback with the displaced content preserved for a `.conflict-*` copy.
    ConflictLww {
        winner_content: String,
        conflict_copy: String,
    },
}

/// Compute lowercase hex SHA-256 digest of `content`.
#[must_use]
pub fn sha256_hex(content: &str) -> String {
    let digest = Sha256::digest(content.as_bytes());
    let mut out = String::with_capacity(64);
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{byte:02x}");
    }
    out
}

/// Merge concurrent edits to `profile.md`.
///
/// Strategy:
/// - If `current == incoming`, return `Clean(current)` immediately.
/// - Split each document into `(header_before_rules, bullet_rules)` around `## Standing Rules`.
/// - When both sides kept the same header (or only added/reordered `- ` rules under
///   `## Standing Rules`), perform a case-insensitive deduplicated union preserving
///   `current`'s order followed by new rules from `incoming` (respecting explicit deletions
///   relative to `base` when `base` is provided).
/// - When non-bullet prose diverged concurrently, fall back to LWW (`incoming` wins) while
///   returning `current` in `conflict_copy` so no edit is silently lost.
#[must_use]
pub fn merge_profile_markdown(
    base: Option<&str>,
    current: &str,
    incoming: &str,
) -> DocMergeOutcome {
    if current == incoming {
        return DocMergeOutcome::Clean(current.to_string());
    }

    let Some((cur_hdr, cur_rules)) = split_profile_standing_rules(current) else {
        return DocMergeOutcome::ConflictLww {
            winner_content: incoming.to_string(),
            conflict_copy: current.to_string(),
        };
    };
    let Some((inc_hdr, inc_rules)) = split_profile_standing_rules(incoming) else {
        return DocMergeOutcome::ConflictLww {
            winner_content: incoming.to_string(),
            conflict_copy: current.to_string(),
        };
    };

    let base_parts = base.and_then(split_profile_standing_rules);
    let merged_header = if cur_hdr.trim() == inc_hdr.trim() {
        cur_hdr
    } else if let Some((ref base_hdr, _)) = base_parts {
        if cur_hdr.trim() == base_hdr.trim() {
            inc_hdr
        } else if inc_hdr.trim() == base_hdr.trim() {
            cur_hdr
        } else {
            return DocMergeOutcome::ConflictLww {
                winner_content: incoming.to_string(),
                conflict_copy: current.to_string(),
            };
        }
    } else {
        return DocMergeOutcome::ConflictLww {
            winner_content: incoming.to_string(),
            conflict_copy: current.to_string(),
        };
    };

    // Determine rules explicitly deleted by either side relative to `base` (if known).
    let base_norm: HashSet<String> = base_parts
        .as_ref()
        .map(|(_, rules)| rules.iter().map(|r| normalize_rule_key(r)).collect())
        .unwrap_or_default();
    let cur_norm: HashSet<String> = cur_rules.iter().map(|r| normalize_rule_key(r)).collect();
    let inc_norm: HashSet<String> = inc_rules.iter().map(|r| normalize_rule_key(r)).collect();

    let deleted_by_cur: HashSet<&String> = base_norm
        .iter()
        .filter(|k| !cur_norm.contains(*k))
        .collect();
    let deleted_by_inc: HashSet<&String> = base_norm
        .iter()
        .filter(|k| !inc_norm.contains(*k))
        .collect();

    let mut seen: HashSet<String> = HashSet::new();
    let mut merged_rules: Vec<String> = Vec::new();
    for rule in cur_rules.into_iter().chain(inc_rules) {
        let key = normalize_rule_key(&rule);
        if key.is_empty() || seen.contains(&key) {
            continue;
        }
        if deleted_by_cur.contains(&key) || deleted_by_inc.contains(&key) {
            continue;
        }
        seen.insert(key);
        merged_rules.push(rule);
    }

    let mut out = merged_header;
    if !out.ends_with('\n') {
        out.push('\n');
    }
    for rule in merged_rules {
        out.push_str("- ");
        out.push_str(&rule);
        out.push('\n');
    }
    DocMergeOutcome::Clean(out)
}

/// Deep key-level TOML merge for `copilot.shared.toml` (keys in `incoming` override
/// `current` while untouched keys from `current` are preserved).
pub fn merge_shared_toml(current: &str, incoming: &str) -> Result<String, CopilotError> {
    let mut base_tbl: toml::Table = if current.trim().is_empty() {
        toml::Table::new()
    } else {
        toml::from_str(current)
            .map_err(|err| CopilotError::Config(format!("parse current shared toml: {err}")))?
    };
    let inc_tbl: toml::Table = if incoming.trim().is_empty() {
        toml::Table::new()
    } else {
        toml::from_str(incoming)
            .map_err(|err| CopilotError::Config(format!("parse incoming shared toml: {err}")))?
    };
    merge_toml_tables(&mut base_tbl, inc_tbl);
    toml::to_string_pretty(&base_tbl)
        .map_err(|err| CopilotError::Config(format!("serialize merged shared toml: {err}")))
}

fn split_profile_standing_rules(content: &str) -> Option<(String, Vec<String>)> {
    let mut header = String::new();
    let mut rules = Vec::new();
    let mut in_rules = false;

    for line in content.lines() {
        if !in_rules {
            header.push_str(line);
            header.push('\n');
            if line.trim().eq_ignore_ascii_case("## Standing Rules") {
                in_rules = true;
            }
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let rest = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))?;
        let clean = rest.trim();
        if !clean.is_empty() {
            rules.push(clean.to_string());
        }
    }

    in_rules.then_some((header, rules))
}

fn normalize_rule_key(rule: &str) -> String {
    rule.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_concurrent_profile_standing_rules_cleanly() {
        let base = "# Copilot Profile\n\n## Standing Rules\n- Keep replies short.\n";
        let cur = "# Copilot Profile\n\n## Standing Rules\n- Keep replies short.\n- Prefer Guide Mode overlays.\n";
        let inc = "# Copilot Profile\n\n## Standing Rules\n- keep replies short.\n- Never touch Safari tabs.\n";

        match merge_profile_markdown(Some(base), cur, inc) {
            DocMergeOutcome::Clean(merged) => {
                assert!(merged.contains("- Keep replies short.\n"));
                assert!(merged.contains("- Prefer Guide Mode overlays.\n"));
                assert!(merged.contains("- Never touch Safari tabs.\n"));
                assert_eq!(merged.matches("- ").count(), 3);
            }
            other => panic!("expected Clean merge, got {other:?}"),
        }
    }

    #[test]
    fn profile_merge_respects_deletion_relative_to_base() {
        let base = "# Copilot Profile\n\n## Standing Rules\n- Old rule.\n- Keep me.\n";
        let cur = "# Copilot Profile\n\n## Standing Rules\n- Keep me.\n";
        let inc = "# Copilot Profile\n\n## Standing Rules\n- Old rule.\n- Keep me.\n- Brand new.\n";

        match merge_profile_markdown(Some(base), cur, inc) {
            DocMergeOutcome::Clean(merged) => {
                assert!(!merged.contains("Old rule."));
                assert!(merged.contains("Keep me."));
                assert!(merged.contains("Brand new."));
            }
            other => panic!("expected Clean merge, got {other:?}"),
        }
    }

    #[test]
    fn profile_merge_falls_back_to_conflict_lww_on_divergent_headers() {
        let base = "# A\n\n## Standing Rules\n- R1\n";
        let cur = "# B\n\n## Standing Rules\n- R1\n";
        let inc = "# C\n\n## Standing Rules\n- R1\n";

        match merge_profile_markdown(Some(base), cur, inc) {
            DocMergeOutcome::ConflictLww {
                winner_content,
                conflict_copy,
            } => {
                assert_eq!(winner_content, inc);
                assert_eq!(conflict_copy, cur);
            }
            other => panic!("expected ConflictLww, got {other:?}"),
        }
    }

    #[test]
    fn shared_toml_merges_nested_tables_key_by_key() {
        let cur = "model = \"gemini-4-hydrogen\"\n[tts]\nspoken_mode = \"summary\"\nack_mode = \"auto\"\n";
        let inc = "[tts]\nack_mode = \"llm_only\"\n[stt]\nauto_submit = false\n";
        let merged = merge_shared_toml(cur, inc).expect("merge toml");
        let parsed: toml::Table = toml::from_str(&merged).expect("parse merged");
        assert_eq!(parsed["model"].as_str(), Some("gemini-4-hydrogen"));
        assert_eq!(parsed["tts"]["spoken_mode"].as_str(), Some("summary"));
        assert_eq!(parsed["tts"]["ack_mode"].as_str(), Some("llm_only"));
        assert_eq!(parsed["stt"]["auto_submit"].as_bool(), Some(false));
    }
}
