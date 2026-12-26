use std::collections::HashSet;

use desktop_proto::{ErrorCode, RpcError, sanitize_text};

/// Default maximum number of sibling menu titles listed in a `NotFound` hint.
pub const DEFAULT_MAX_AVAILABLE_MENU_TITLES: usize = 24;
/// Default maximum characters kept per individual menu title in a `NotFound` hint.
pub const DEFAULT_MAX_MENU_TITLE_CHARS: usize = 64;
/// Default maximum total characters for the formatted available-titles list.
pub const DEFAULT_MAX_AVAILABLE_TITLES_CHARS: usize = 512;

/// Match quality between a requested menu segment and a candidate menu title.
///
/// Variants are ordered from strongest (most specific) to weakest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum MenuTitleMatchRank {
    /// Exact match after trimming and Unicode case-folding (e.g. `"Open…"` == `"open…"`).
    Exact,
    /// Match where both query and candidate carry a trailing ellipsis (`"…"` or `"..."`),
    /// differing only in ellipsis representation or whitespace immediately before it
    /// (e.g. `"Open..."` matches `"Open…"` ahead of `"Open"`).
    EllipsisEquivalent,
    /// Match after stripping an optional trailing ellipsis (`"…"` or `"..."`) from one side
    /// (e.g. `"Settings"` matches `"Settings…"` or `"Settings..."`).
    EllipsisRelaxed,
}

/// Outcome of matching a requested menu segment against candidate sibling menu titles.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MenuMatch {
    /// Unambiguous best match (index into the candidate sequence plus its match rank).
    Matched {
        index: usize,
        rank: MenuTitleMatchRank,
    },
    /// Multiple candidates with distinct normalized titles matched only via ellipsis relaxation.
    Ambiguous(Vec<usize>),
    /// No candidate matched.
    NotFound,
}

/// Normalize a menu title for exact case-insensitive Unicode comparison.
#[must_use]
pub fn normalize_menu_title(title: &str) -> String {
    title.trim().to_lowercase()
}

/// Split a normalized (trimmed, Unicode-lowercased) title into `(base, has_trailing_ellipsis)`.
///
/// Strips one trailing Unicode horizontal ellipsis (`U+2026`, `…`) or ASCII `"..."` plus any
/// whitespace immediately preceding it, provided the remaining base title is non-empty.
fn split_trailing_ellipsis(normalized: &str) -> (&str, bool) {
    let stripped = normalized
        .strip_suffix('\u{2026}')
        .or_else(|| normalized.strip_suffix("..."));
    match stripped {
        Some(rest) => {
            let base = rest.trim_end();
            if base.is_empty() {
                (normalized, false)
            } else {
                (base, true)
            }
        }
        None => (normalized, false),
    }
}

/// Classify how well `candidate` matches `query` using Unicode case-folding and trailing ellipsis
/// normalization (`…` / `...` / omitted trailing ellipsis).
#[must_use]
pub fn classify_menu_title_match(query: &str, candidate: &str) -> Option<MenuTitleMatchRank> {
    let q = normalize_menu_title(query);
    let c = normalize_menu_title(candidate);
    if q.is_empty() || c.is_empty() {
        return None;
    }
    if q == c {
        return Some(MenuTitleMatchRank::Exact);
    }
    let (q_base, q_ellipsis) = split_trailing_ellipsis(&q);
    let (c_base, c_ellipsis) = split_trailing_ellipsis(&c);
    if q_base == c_base {
        if q_ellipsis && c_ellipsis {
            Some(MenuTitleMatchRank::EllipsisEquivalent)
        } else {
            Some(MenuTitleMatchRank::EllipsisRelaxed)
        }
    } else {
        None
    }
}

/// Match `query` against `candidates` with strict rank precedence:
/// [`MenuTitleMatchRank::Exact`] > [`MenuTitleMatchRank::EllipsisEquivalent`] >
/// [`MenuTitleMatchRank::EllipsisRelaxed`].
///
/// For relaxed ranks (`EllipsisEquivalent` / `EllipsisRelaxed`), if multiple candidates with
/// distinct normalized titles tie at the best rank, returns [`MenuMatch::Ambiguous`] instead of
/// picking arbitrarily.
#[must_use]
pub fn match_menu_title<'a, I>(query: &str, candidates: I) -> MenuMatch
where
    I: IntoIterator<Item = &'a str>,
{
    let mut best_rank: Option<MenuTitleMatchRank> = None;
    let mut matches: Vec<(usize, String)> = Vec::new();

    for (idx, candidate) in candidates.into_iter().enumerate() {
        let Some(rank) = classify_menu_title_match(query, candidate) else {
            continue;
        };
        if best_rank.is_none_or(|best| rank < best) {
            best_rank = Some(rank);
            matches.clear();
            matches.push((idx, normalize_menu_title(candidate)));
        } else if best_rank == Some(rank) {
            matches.push((idx, normalize_menu_title(candidate)));
        }
    }

    let Some(rank) = best_rank else {
        return MenuMatch::NotFound;
    };

    if rank == MenuTitleMatchRank::Exact {
        return MenuMatch::Matched {
            index: matches[0].0,
            rank,
        };
    }

    let first_norm = &matches[0].1;
    if matches.iter().all(|(_, norm)| norm == first_norm) {
        MenuMatch::Matched {
            index: matches[0].0,
            rank,
        }
    } else {
        MenuMatch::Ambiguous(matches.into_iter().map(|(i, _)| i).collect())
    }
}

fn format_single_quoted_capped(title: &str, max_total_chars: usize) -> Option<String> {
    if max_total_chars < 3 {
        return None;
    }
    let quoted = format!("{title:?}");
    if quoted.chars().count() <= max_total_chars {
        return Some(quoted);
    }
    let mut keep = title.chars().count().min(max_total_chars.saturating_sub(3));
    loop {
        let prefix: String = title.chars().take(keep).collect();
        let candidate = if keep == 0 {
            "…".to_string()
        } else {
            format!("{prefix}…")
        };
        let q = format!("{candidate:?}");
        if q.chars().count() <= max_total_chars {
            return Some(q);
        }
        if keep == 0 {
            return None;
        }
        keep -= 1;
    }
}

/// Format a bounded, deduplicated list of non-empty menu titles for `NotFound` diagnostics
/// using the default caps ([`DEFAULT_MAX_AVAILABLE_MENU_TITLES`],
/// [`DEFAULT_MAX_MENU_TITLE_CHARS`], [`DEFAULT_MAX_AVAILABLE_TITLES_CHARS`]).
///
/// Returns `None` when no non-empty titles are present.
#[must_use]
pub fn format_available_menu_titles<'a, I>(titles: I) -> Option<String>
where
    I: IntoIterator<Item = &'a str>,
{
    format_available_menu_titles_with_limits(
        titles,
        DEFAULT_MAX_AVAILABLE_MENU_TITLES,
        DEFAULT_MAX_MENU_TITLE_CHARS,
        DEFAULT_MAX_AVAILABLE_TITLES_CHARS,
    )
}

/// Format a bounded, deduplicated list of non-empty menu titles with explicit caps on item count,
/// per-title character length, and total output character length.
///
/// Empty / whitespace-only titles (such as menu separators) and control/bidi characters are
/// filtered out, preserving discovery order for the remaining unique titles.
#[must_use]
pub fn format_available_menu_titles_with_limits<'a, I>(
    titles: I,
    max_items: usize,
    max_title_chars: usize,
    max_total_chars: usize,
) -> Option<String>
where
    I: IntoIterator<Item = &'a str>,
{
    if max_items == 0 || max_title_chars == 0 || max_total_chars == 0 {
        return None;
    }

    let mut seen = HashSet::new();
    let mut cleaned = Vec::new();
    for raw in titles {
        let sanitized = sanitize_text(raw.trim(), max_title_chars);
        if sanitized.is_empty() {
            continue;
        }
        if seen.insert(sanitized.clone()) {
            cleaned.push(sanitized);
        }
    }
    if cleaned.is_empty() {
        return None;
    }

    let total = cleaned.len();
    let item_limit = total.min(max_items);

    let trailing_if_all_shown = if total > item_limit {
        format!(" (+{} more)", total - item_limit)
    } else {
        String::new()
    };
    let mut full = String::new();
    for (idx, title) in cleaned.iter().take(item_limit).enumerate() {
        if idx > 0 {
            full.push_str(", ");
        }
        full.push_str(&format!("{title:?}"));
    }
    full.push_str(&trailing_if_all_shown);
    if full.chars().count() <= max_total_chars {
        return Some(full);
    }

    let mut out = String::new();
    let mut out_chars = 0usize;
    let mut shown = 0usize;
    for (idx, title) in cleaned.iter().take(item_limit).enumerate() {
        let sep = if idx > 0 { ", " } else { "" };
        let quoted = format!("{title:?}");
        let remaining_after = total - (idx + 1);
        let suffix_len = if remaining_after > 0 {
            format!(" (+{remaining_after} more)").chars().count()
        } else {
            0
        };
        let added_chars = sep.chars().count() + quoted.chars().count();
        if out_chars + added_chars + suffix_len <= max_total_chars {
            out.push_str(sep);
            out.push_str(&quoted);
            out_chars += added_chars;
            shown += 1;
        } else {
            break;
        }
    }

    if shown == 0 {
        let suffix = if total > 1 {
            format!(" (+{} more)", total - 1)
        } else {
            String::new()
        };
        let budget_for_first = max_total_chars.saturating_sub(suffix.chars().count());
        if let Some(first) = format_single_quoted_capped(&cleaned[0], budget_for_first) {
            return Some(format!("{first}{suffix}"));
        }
        return format_single_quoted_capped(&cleaned[0], max_total_chars);
    }

    let remaining = total - shown;
    if remaining > 0 {
        out.push_str(&format!(" (+{remaining} more)"));
    }
    Some(out)
}

/// Build an actionable `NotFound` error for a missing menu segment, including a bounded list
/// of available non-empty sibling titles when any were discovered.
#[must_use]
pub fn menu_not_found_error<'a, I>(
    app_name: &str,
    segment: &str,
    available_titles: I,
    fallback_next: &str,
) -> RpcError
where
    I: IntoIterator<Item = &'a str>,
{
    match format_available_menu_titles(available_titles) {
        Some(available) => RpcError::with_next(
            ErrorCode::NotFound,
            format!("menu item {segment:?} not found in {app_name}"),
            format!("Choose one of the available menu items at this level: {available}."),
        ),
        None => RpcError::with_next(
            ErrorCode::NotFound,
            format!("menu item {segment:?} not found in {app_name}"),
            fallback_next,
        ),
    }
}

/// Build an actionable `NotFound` error when an ellipsis-relaxed query matches multiple distinct
/// menu titles at the same level.
#[must_use]
pub fn menu_ambiguous_error<'a, I>(app_name: &str, segment: &str, matching_titles: I) -> RpcError
where
    I: IntoIterator<Item = &'a str>,
{
    let next = match format_available_menu_titles(matching_titles) {
        Some(matches) => format!("Specify the exact menu title. Matching items: {matches}."),
        None => "Specify the exact menu title.".to_string(),
    };
    RpcError::with_next(
        ErrorCode::NotFound,
        format!("menu item {segment:?} is ambiguous in {app_name}"),
        next,
    )
}

/// Resolve a single menu path segment against candidate sibling titles, returning the matched
/// index or an actionable `NotFound` error listing available (or ambiguously matching) titles.
pub fn resolve_menu_segment<'a, I>(
    app_name: &str,
    segment: &str,
    candidate_titles: I,
    fallback_next: &str,
) -> Result<usize, RpcError>
where
    I: IntoIterator<Item = &'a str>,
{
    let titles: Vec<&'a str> = candidate_titles.into_iter().collect();
    match match_menu_title(segment, titles.iter().copied()) {
        MenuMatch::Matched { index, .. } => Ok(index),
        MenuMatch::Ambiguous(indices) => {
            let matching = indices.into_iter().filter_map(|i| titles.get(i).copied());
            Err(menu_ambiguous_error(app_name, segment, matching))
        }
        MenuMatch::NotFound => Err(menu_not_found_error(
            app_name,
            segment,
            titles.iter().copied(),
            fallback_next,
        )),
    }
}

/// Guard against invoking a disabled menu item (e.g. macOS `AXEnabled == Some(false)`).
///
/// Treats `Some(true)` and `None` (attribute unavailable) as invocable, and rejects
/// `Some(false)` with an actionable `BackendError`.
pub fn ensure_menu_item_enabled(
    enabled: Option<bool>,
    app_name: &str,
    path: &[String],
) -> Result<(), RpcError> {
    if enabled == Some(false) {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            format!("menu item {} is disabled in {app_name}", path.join(" > ")),
            "Focus or select the relevant window/target in the app so the menu item becomes enabled, or choose a different action.",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_case_insensitive_and_whitespace_matching() {
        assert_eq!(
            classify_menu_title_match("  über  ", "Über"),
            Some(MenuTitleMatchRank::Exact)
        );
        assert_eq!(
            classify_menu_title_match("ÉDITION", "édition"),
            Some(MenuTitleMatchRank::Exact)
        );
        assert_eq!(
            classify_menu_title_match("открыть...", "Открыть…"),
            Some(MenuTitleMatchRank::EllipsisEquivalent)
        );
        assert_eq!(
            classify_menu_title_match("偏好设置", "偏好设置…"),
            Some(MenuTitleMatchRank::EllipsisRelaxed)
        );
        assert_eq!(
            classify_menu_title_match("Settings...", "Settings…"),
            Some(MenuTitleMatchRank::EllipsisEquivalent)
        );
        assert_eq!(
            classify_menu_title_match("Settings", "Settings…"),
            Some(MenuTitleMatchRank::EllipsisRelaxed)
        );
        assert_eq!(
            classify_menu_title_match("Settings…", "Settings"),
            Some(MenuTitleMatchRank::EllipsisRelaxed)
        );
        assert_eq!(
            classify_menu_title_match("Save As ...", "Save As…"),
            Some(MenuTitleMatchRank::EllipsisEquivalent)
        );
    }

    #[test]
    fn exact_match_strictly_preferred_over_ellipsis_matches() {
        // Exact match appears AFTER ellipsis-relaxed match.
        let candidates = ["Open…", "Open", "Close"];
        assert_eq!(
            match_menu_title("Open", candidates),
            MenuMatch::Matched {
                index: 1,
                rank: MenuTitleMatchRank::Exact,
            }
        );

        // Exact match with Unicode ellipsis beats plain sibling regardless of order.
        let candidates = ["Open", "Open…"];
        assert_eq!(
            match_menu_title("Open…", candidates),
            MenuMatch::Matched {
                index: 1,
                rank: MenuTitleMatchRank::Exact,
            }
        );

        // ASCII `...` query prefers `Open…` (EllipsisEquivalent) over `Open` (EllipsisRelaxed).
        assert_eq!(
            match_menu_title("Open...", candidates),
            MenuMatch::Matched {
                index: 1,
                rank: MenuTitleMatchRank::EllipsisEquivalent,
            }
        );

        // Exact ASCII `...` beats Unicode `…` when both exist.
        let both_ellipses = ["Open…", "Open..."];
        assert_eq!(
            match_menu_title("Open...", both_ellipses),
            MenuMatch::Matched {
                index: 1,
                rank: MenuTitleMatchRank::Exact,
            }
        );
    }

    #[test]
    fn ambiguous_relaxed_match_is_reported_while_identical_duplicates_resolve() {
        let distinct = ["Settings…", "Settings..."];
        assert_eq!(
            match_menu_title("Settings", distinct),
            MenuMatch::Ambiguous(vec![0, 1])
        );
        let err = resolve_menu_segment("Safari", "Settings", distinct, "fallback").unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);
        assert!(err.message.contains("ambiguous"), "msg: {}", err.message);
        let next = err.next.as_deref().unwrap_or("");
        assert!(next.contains("\"Settings…\""), "next: {next}");
        assert!(next.contains("\"Settings...\""), "next: {next}");

        // Identical duplicate titles are unambiguous.
        let identical = ["Settings…", "settings…"];
        assert_eq!(
            match_menu_title("Settings", identical),
            MenuMatch::Matched {
                index: 0,
                rank: MenuTitleMatchRank::EllipsisRelaxed,
            }
        );
    }

    #[test]
    fn empty_and_literal_ellipsis_titles_behave_safely() {
        assert_eq!(classify_menu_title_match("", "Open"), None);
        assert_eq!(classify_menu_title_match("   ", "Open"), None);
        assert_eq!(classify_menu_title_match("Open", ""), None);
        assert_eq!(classify_menu_title_match("Open", "   "), None);
        // Literal ellipsis titles do not collapse to an empty base.
        assert_eq!(classify_menu_title_match("", "…"), None);
        assert_eq!(classify_menu_title_match("", "..."), None);
        assert_eq!(
            classify_menu_title_match("…", "…"),
            Some(MenuTitleMatchRank::Exact)
        );
        assert_eq!(
            classify_menu_title_match("...", "..."),
            Some(MenuTitleMatchRank::Exact)
        );
    }

    #[test]
    fn format_available_titles_filters_separators_dedups_and_bounds_counts_and_length() {
        assert_eq!(format_available_menu_titles(["", "   ", "\t\n"]), None);

        let formatted = format_available_menu_titles([
            "",
            "  New Window  ",
            "Open…",
            "",
            "New Window",
            "Close\u{202E} Tab",
        ])
        .unwrap();
        assert_eq!(formatted, "\"New Window\", \"Open…\", \"Close Tab\"");

        // Item-count cap emits `(+N more)`.
        let capped_items =
            format_available_menu_titles_with_limits(["A", "B", "C", "D", "E"], 3, 32, 256)
                .unwrap();
        assert_eq!(capped_items, "\"A\", \"B\", \"C\" (+2 more)");

        // Per-title cap truncates individual long titles with `…`.
        let long_title = "Very Long Menu Item Title That Exceeds Limit";
        let capped_title =
            format_available_menu_titles_with_limits([long_title], 10, 12, 256).unwrap();
        assert_eq!(capped_title, "\"Very Long Me…\"");

        // Total-length cap never exceeds `max_total_chars` and accounts for `(+N more)`.
        let capped_total = format_available_menu_titles_with_limits(
            ["Alpha", "Beta", "Gamma", "Delta", "Epsilon"],
            10,
            64,
            26,
        )
        .unwrap();
        assert!(
            capped_total.chars().count() <= 26,
            "exceeded total cap: {capped_total:?} (len={})",
            capped_total.chars().count()
        );
        assert!(
            capped_total.ends_with("more)"),
            "expected omitted count suffix: {capped_total:?}"
        );

        // Even when the very first title exceeds `max_total_chars`, output stays bounded.
        let tight_first = format_available_menu_titles_with_limits(
            ["ExtremelyLongSingleTitle", "Second"],
            10,
            64,
            20,
        )
        .unwrap();
        assert!(
            tight_first.chars().count() <= 20,
            "exceeded total cap on first item: {tight_first:?}"
        );
        assert!(tight_first.contains("(+1 more)"), "got: {tight_first:?}");
    }

    #[test]
    fn not_found_error_includes_available_titles_or_fallback() {
        let with_siblings = resolve_menu_segment(
            "Safari",
            "Preferences",
            ["", "About Safari", "Settings…", "", "Quit Safari"],
            "fallback hint",
        )
        .unwrap_err();
        assert_eq!(with_siblings.code, ErrorCode::NotFound);
        assert!(with_siblings.message.contains("Preferences"));
        assert!(with_siblings.message.contains("Safari"));
        let next = with_siblings.next.as_deref().unwrap_or("");
        assert!(next.contains("\"About Safari\""), "next: {next}");
        assert!(next.contains("\"Settings…\""), "next: {next}");
        assert!(next.contains("\"Quit Safari\""), "next: {next}");

        let empty = resolve_menu_segment("Safari", "Preferences", ["", "   "], "fallback hint")
            .unwrap_err();
        assert_eq!(empty.code, ErrorCode::NotFound);
        assert_eq!(empty.next.as_deref(), Some("fallback hint"));
    }

    #[test]
    fn ensure_menu_item_enabled_rejects_explicit_false_only() {
        let path = vec!["Edit".to_string(), "Copy".to_string()];
        assert!(ensure_menu_item_enabled(Some(true), "TextEdit", &path).is_ok());
        assert!(ensure_menu_item_enabled(None, "TextEdit", &path).is_ok());

        let err = ensure_menu_item_enabled(Some(false), "TextEdit", &path).unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(
            err.message.contains("Edit > Copy") && err.message.contains("disabled"),
            "unexpected message: {}",
            err.message
        );
        assert!(
            err.next.as_deref().is_some_and(|n| !n.is_empty()),
            "expected actionable Next hint"
        );
    }
}
