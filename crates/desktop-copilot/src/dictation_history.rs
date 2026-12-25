//! Persistent, bounded standalone dictation history and recovery store (`dictation-history.jsonl`).
//!
//! Intentionally decoupled from Copilot's `AgyStreamSession`, `DeskState`, and `history.db` so
//! system-wide dictation remains independent while guaranteeing dictated speech is never silently
//! lost (especially when no text input is focused or insertion fails).

use std::fmt;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use chrono::{DateTime, Duration, Utc};
use desktop_core::{Clock, SystemClock};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::types::{
    CopilotError, DEFAULT_DICTATION_HISTORY_FILENAME, DESKTOP_DICTATION_HISTORY_PATH_ENV,
    DictationConfig, DictationInsertMethod, expand_tilde_path,
};

/// Delivery outcome recorded for each standalone dictation utterance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DictationDeliveryStatus {
    /// Text was inserted into the focused target (`paste` or `type`).
    Inserted,
    /// No editable text input was focused; text was placed on the system clipboard without
    /// restoring the prior clipboard so the user can paste (`Cmd+V`) immediately.
    KeptOnClipboard,
    /// Direct cursor insertion failed (e.g. Accessibility error); text is preserved in history
    /// (and on the clipboard when fallback copy succeeded).
    Failed,
}

impl DictationDeliveryStatus {
    /// Short lowercase badge label used in CLI output and menu-bar labels.
    #[must_use]
    pub const fn short_label(self) -> &'static str {
        match self {
            Self::Inserted => "inserted",
            Self::KeptOnClipboard => "clipboard",
            Self::Failed => "failed",
        }
    }
}

impl fmt::Display for DictationDeliveryStatus {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.short_label())
    }
}

/// One persisted standalone dictation utterance stored in `dictation-history.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DictationHistoryEntry {
    /// Monotonically increasing positive entry identifier (`1, 2, 3, ...`).
    pub id: u64,
    /// UTC timestamp when the dictation completed.
    pub timestamp: DateTime<Utc>,
    /// Final dictated text (post-formatting).
    pub text: String,
    /// Target frontmost application name, if available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub app: Option<String>,
    /// Target frontmost application bundle ID (macOS) or app class, if available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bundle_id: Option<String>,
    /// Target focused window title, if available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window_title: Option<String>,
    /// Delivery status (`inserted`, `kept_on_clipboard`, or `failed`).
    pub delivery: DictationDeliveryStatus,
    /// Configured insertion method used for this dictation attempt, if applicable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub insert_method: Option<DictationInsertMethod>,
    /// Human-readable delivery or fallback detail (e.g. `"pasted 24 chars"`, error reason).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

/// Input payload for recording a new standalone dictation entry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewDictationEntry {
    pub text: String,
    pub app: Option<String>,
    pub bundle_id: Option<String>,
    pub window_title: Option<String>,
    pub delivery: DictationDeliveryStatus,
    pub insert_method: Option<DictationInsertMethod>,
    pub detail: Option<String>,
}

/// Resolve the default state-directory path for standalone dictation history
/// (`~/.local/state/agent-desktop/dictation-history.jsonl`, respecting
/// `DESKTOP_DICTATION_HISTORY_PATH` and `DESKTOP_STATE_DIR`).
#[must_use]
pub fn default_dictation_history_path() -> PathBuf {
    if let Ok(custom) = std::env::var(DESKTOP_DICTATION_HISTORY_PATH_ENV) {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return expand_tilde_path(PathBuf::from(trimmed));
        }
    }
    if let Ok(state_dir) = std::env::var("DESKTOP_STATE_DIR") {
        let trimmed = state_dir.trim();
        if !trimmed.is_empty() {
            return expand_tilde_path(PathBuf::from(trimmed))
                .join(DEFAULT_DICTATION_HISTORY_FILENAME);
        }
    }
    dirs::state_dir()
        .or_else(|| dirs::home_dir().map(|h| h.join(".local").join("state")))
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join("agent-desktop")
        .join(DEFAULT_DICTATION_HISTORY_FILENAME)
}

/// Resolve the effective history file path from an explicit CLI override,
/// `DESKTOP_DICTATION_HISTORY_PATH`, `DictationConfig::history_path`, or the default state path.
///
/// Empty or whitespace-only overrides are ignored safely rather than writing into the current
/// working directory.
#[must_use]
pub fn resolve_dictation_history_path(
    cfg: &DictationConfig,
    cli_override: Option<&Path>,
) -> PathBuf {
    if let Some(p) = cli_override {
        let trimmed = p.to_string_lossy();
        let trimmed = trimmed.trim();
        if !trimmed.is_empty() {
            return expand_tilde_path(PathBuf::from(trimmed));
        }
    }
    if let Ok(custom) = std::env::var(DESKTOP_DICTATION_HISTORY_PATH_ENV) {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return expand_tilde_path(PathBuf::from(trimmed));
        }
    }
    if let Some(configured) = &cfg.history_path {
        let trimmed = configured.to_string_lossy();
        let trimmed = trimmed.trim();
        if !trimmed.is_empty() {
            return expand_tilde_path(PathBuf::from(trimmed));
        }
    }
    default_dictation_history_path()
}

/// Collapse line breaks / repeated whitespace and truncate `text` to at most `max_chars`
/// Unicode scalar values (appending `…` when truncated).
#[must_use]
pub fn format_dictation_preview(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if max_chars == 0 {
        return String::new();
    }
    let char_count = collapsed.chars().count();
    if char_count <= max_chars {
        return collapsed;
    }
    if max_chars == 1 {
        return "…".to_string();
    }
    let mut out: String = collapsed.chars().take(max_chars - 1).collect();
    out.push('…');
    out
}

/// Bounded, atomic `0600` JSONL store for standalone dictation history.
#[derive(Clone)]
pub struct DictationHistoryStore {
    path: PathBuf,
    max_entries: usize,
    retention_days: u32,
    clock: Arc<dyn Clock>,
}

impl fmt::Debug for DictationHistoryStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DictationHistoryStore")
            .field("path", &self.path)
            .field("max_entries", &self.max_entries)
            .field("retention_days", &self.retention_days)
            .finish()
    }
}

impl DictationHistoryStore {
    /// Construct a store backed by `path` with explicit entry cap, retention window (days),
    /// and injectable [`Clock`].
    #[must_use]
    pub fn new(
        path: PathBuf,
        max_entries: usize,
        retention_days: u32,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self {
            path,
            max_entries,
            retention_days,
            clock,
        }
    }

    /// Construct a store from [`DictationConfig`] and an optional explicit path override,
    /// backed by [`SystemClock`].
    #[must_use]
    pub fn from_config(cfg: &DictationConfig, cli_override: Option<&Path>) -> Self {
        Self::new(
            resolve_dictation_history_path(cfg, cli_override),
            cfg.history_max_entries,
            cfg.history_retention_days,
            Arc::new(SystemClock),
        )
    }

    /// Path to the JSONL history file.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Configured maximum retained entries (`0` disables persistence).
    #[must_use]
    pub const fn max_entries(&self) -> usize {
        self.max_entries
    }

    /// Configured retention age in days (`0` disables age-based pruning).
    #[must_use]
    pub const fn retention_days(&self) -> u32 {
        self.retention_days
    }

    /// Append one dictation utterance, prune expired and excess entries, and atomically persist
    /// the bounded JSONL file (`0600` on Unix).
    ///
    /// Returns `Ok(None)` without writing to disk when `max_entries == 0` or `entry.text` is empty.
    pub fn record(
        &self,
        entry: NewDictationEntry,
    ) -> Result<Option<DictationHistoryEntry>, CopilotError> {
        if self.max_entries == 0 || entry.text.trim().is_empty() {
            return Ok(None);
        }
        let _lock = acquire_history_lock(&self.path)?;
        let now = self.clock.now();
        let mut entries = self.read_raw_entries()?;
        let next_id = entries
            .iter()
            .map(|e| e.id)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let saved = DictationHistoryEntry {
            id: next_id,
            timestamp: now,
            text: entry.text,
            app: clean_optional_string(entry.app),
            bundle_id: clean_optional_string(entry.bundle_id),
            window_title: clean_optional_string(entry.window_title),
            delivery: entry.delivery,
            insert_method: entry.insert_method,
            detail: clean_optional_string(entry.detail),
        };
        entries.push(saved.clone());
        prune_entries(&mut entries, now, self.max_entries, self.retention_days);
        write_entries_atomic(&self.path, &entries)?;
        Ok(Some(saved))
    }

    /// Return recent dictation entries ordered **newest first**, applying retention filtering and
    /// optional case-insensitive substring search across text, app, bundle ID, and window title.
    pub fn list(
        &self,
        limit: usize,
        query: Option<&str>,
    ) -> Result<Vec<DictationHistoryEntry>, CopilotError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let now = self.clock.now();
        let mut entries = self.read_raw_entries()?;
        prune_entries(&mut entries, now, usize::MAX, self.retention_days);
        let needle = query
            .map(str::trim)
            .filter(|q| !q.is_empty())
            .map(str::to_lowercase);
        let mut out: Vec<DictationHistoryEntry> = entries
            .into_iter()
            .rev()
            .filter(|entry| {
                let Some(ref q) = needle else {
                    return true;
                };
                entry_matches_query(entry, q)
            })
            .take(limit)
            .collect();
        out.shrink_to_fit();
        Ok(out)
    }

    /// Look up one non-expired entry by its numeric `id`.
    pub fn get(&self, id: u64) -> Result<Option<DictationHistoryEntry>, CopilotError> {
        let now = self.clock.now();
        let mut entries = self.read_raw_entries()?;
        prune_entries(&mut entries, now, usize::MAX, self.retention_days);
        Ok(entries.into_iter().rev().find(|e| e.id == id))
    }

    /// Return the most recent non-expired dictation entry, if any.
    pub fn latest(&self) -> Result<Option<DictationHistoryEntry>, CopilotError> {
        Ok(self.list(1, None)?.into_iter().next())
    }

    /// Count currently active (non-expired) dictation history entries.
    pub fn count(&self) -> Result<usize, CopilotError> {
        let now = self.clock.now();
        let mut entries = self.read_raw_entries()?;
        prune_entries(&mut entries, now, usize::MAX, self.retention_days);
        Ok(entries.len())
    }

    /// Remove all persisted dictation history entries, returning the number of active
    /// (non-expired) entries cleared so the reported count matches [`Self::count`] and [`Self::list`].
    pub fn clear(&self) -> Result<usize, CopilotError> {
        if !self.path.exists() {
            return Ok(0);
        }
        let _lock = acquire_history_lock(&self.path)?;
        let now = self.clock.now();
        let mut existing = self.read_raw_entries()?;
        prune_entries(&mut existing, now, usize::MAX, self.retention_days);
        let count = existing.len();
        if self.path.exists() {
            write_entries_atomic(&self.path, &[])?;
        }
        Ok(count)
    }

    fn read_raw_entries(&self) -> Result<Vec<DictationHistoryEntry>, CopilotError> {
        let content = match std::fs::read_to_string(&self.path) {
            Ok(text) => text,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => {
                return Err(CopilotError::Memory(format!(
                    "failed reading dictation history {}: {err}",
                    self.path.display()
                )));
            }
        };
        let mut out = Vec::new();
        for (idx, line) in content.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            match serde_json::from_str::<DictationHistoryEntry>(trimmed) {
                Ok(entry) => out.push(entry),
                Err(err) => {
                    tracing::warn!(
                        path = %self.path.display(),
                        line = idx + 1,
                        error = %err,
                        "skipping malformed dictation history JSONL line"
                    );
                }
            }
        }
        Ok(out)
    }
}

fn clean_optional_string(value: Option<String>) -> Option<String> {
    value
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn entry_matches_query(entry: &DictationHistoryEntry, needle_lower: &str) -> bool {
    entry.text.to_lowercase().contains(needle_lower)
        || entry
            .app
            .as_deref()
            .is_some_and(|a| a.to_lowercase().contains(needle_lower))
        || entry
            .bundle_id
            .as_deref()
            .is_some_and(|b| b.to_lowercase().contains(needle_lower))
        || entry
            .window_title
            .as_deref()
            .is_some_and(|w| w.to_lowercase().contains(needle_lower))
}

fn prune_entries(
    entries: &mut Vec<DictationHistoryEntry>,
    now: DateTime<Utc>,
    max_entries: usize,
    retention_days: u32,
) {
    if retention_days > 0 {
        let cutoff = now - Duration::days(i64::from(retention_days));
        entries.retain(|entry| entry.timestamp >= cutoff);
    }
    if entries.len() > max_entries {
        let drop_count = entries.len() - max_entries;
        entries.drain(0..drop_count);
    }
}

fn ensure_parent_dir(path: &Path) -> Result<(), CopilotError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let created = !parent.exists();
        std::fs::create_dir_all(parent).map_err(|err| {
            CopilotError::Memory(format!(
                "failed creating dictation history directory {}: {err}",
                parent.display()
            ))
        })?;
        // Only restrict permissions on newly created state directories; never mutate permissions
        // of pre-existing directories (such as `$HOME` or `~/Desktop`).
        #[cfg(unix)]
        if created {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    Ok(())
}

fn lock_file_path(history_path: &Path) -> PathBuf {
    let base = history_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(DEFAULT_DICTATION_HISTORY_FILENAME);
    let lock_name = format!(".{base}.lock");
    history_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join(&lock_name))
        .unwrap_or_else(|| PathBuf::from(lock_name))
}

/// Acquire an exclusive OS advisory file lock on a sibling `.lock` file so concurrent writers
/// (HUD worker, HUD clear action, and CLI invocations) serialize read-modify-write updates.
fn acquire_history_lock(history_path: &Path) -> Result<std::fs::File, CopilotError> {
    ensure_parent_dir(history_path)?;
    let lock_path = lock_file_path(history_path);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|err| {
            CopilotError::Memory(format!(
                "failed opening dictation history lock {}: {err}",
                lock_path.display()
            ))
        })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = file.set_permissions(std::fs::Permissions::from_mode(0o600));
    }
    file.lock().map_err(|err| {
        CopilotError::Memory(format!(
            "failed locking dictation history {}: {err}",
            lock_path.display()
        ))
    })?;
    Ok(file)
}

fn write_entries_atomic(
    path: &Path,
    entries: &[DictationHistoryEntry],
) -> Result<(), CopilotError> {
    ensure_parent_dir(path)?;

    let tmp_name = format!(
        ".dictation-history.{}.{}.tmp",
        std::process::id(),
        Uuid::new_v4().simple()
    );
    let tmp_path = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.join(&tmp_name))
        .unwrap_or_else(|| PathBuf::from(&tmp_name));

    let write_res = (|| -> Result<(), CopilotError> {
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)
            .map_err(|err| {
                CopilotError::Memory(format!(
                    "failed creating temp dictation history file {}: {err}",
                    tmp_path.display()
                ))
            })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            file.set_permissions(std::fs::Permissions::from_mode(0o600))
                .map_err(|err| {
                    CopilotError::Memory(format!(
                        "failed setting 0600 permissions on {}: {err}",
                        tmp_path.display()
                    ))
                })?;
        }
        for entry in entries {
            let line = serde_json::to_string(entry).map_err(|err| {
                CopilotError::Memory(format!("failed serializing dictation entry: {err}"))
            })?;
            writeln!(file, "{line}").map_err(|err| {
                CopilotError::Memory(format!(
                    "failed writing temp dictation history file {}: {err}",
                    tmp_path.display()
                ))
            })?;
        }
        file.flush().map_err(|err| {
            CopilotError::Memory(format!(
                "failed flushing temp dictation history file {}: {err}",
                tmp_path.display()
            ))
        })?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }

    std::fs::rename(&tmp_path, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        CopilotError::Memory(format!(
            "failed replacing dictation history file {}: {err}",
            path.display()
        ))
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone as _;
    use desktop_core::clock::MockClock;
    use tempfile::TempDir;

    use super::*;

    fn sample_clock(secs_offset: i64) -> Arc<MockClock> {
        let base = Utc
            .with_ymd_and_hms(2026, 12, 25, 10, 0, 0)
            .single()
            .expect("valid timestamp");
        Arc::new(MockClock::new(base + Duration::seconds(secs_offset)))
    }

    #[test]
    fn record_list_get_latest_search_and_clear() {
        let tmp = TempDir::new().expect("tempdir");
        let path = tmp.path().join("dictation-history.jsonl");
        let clock = sample_clock(0);
        let store = DictationHistoryStore::new(path.clone(), 10, 30, clock.clone());

        assert_eq!(store.count().unwrap(), 0);
        assert_eq!(store.latest().unwrap(), None);

        let e1 = store
            .record(NewDictationEntry {
                text: "First dictated note".into(),
                app: Some("Notes".into()),
                bundle_id: Some("com.apple.Notes".into()),
                window_title: Some("Ideas".into()),
                delivery: DictationDeliveryStatus::Inserted,
                insert_method: Some(DictationInsertMethod::Paste),
                detail: Some("pasted 19 chars".into()),
            })
            .unwrap()
            .expect("entry 1 saved");
        assert_eq!(e1.id, 1);

        clock.advance(Duration::seconds(60));
        let e2 = store
            .record(NewDictationEntry {
                text: "你好世界 unfocused recovery".into(),
                app: Some("Finder".into()),
                bundle_id: Some("com.apple.finder".into()),
                window_title: None,
                delivery: DictationDeliveryStatus::KeptOnClipboard,
                insert_method: Some(DictationInsertMethod::Paste),
                detail: Some("no text input focused; kept on clipboard".into()),
            })
            .unwrap()
            .expect("entry 2 saved");
        assert_eq!(e2.id, 2);
        assert_eq!(e2.delivery, DictationDeliveryStatus::KeptOnClipboard);

        // Newest-first ordering.
        let all = store.list(10, None).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].id, 2);
        assert_eq!(all[1].id, 1);
        assert_eq!(store.latest().unwrap(), Some(e2.clone()));
        assert_eq!(store.get(1).unwrap(), Some(e1.clone()));
        assert_eq!(store.get(99).unwrap(), None);

        // Case-insensitive search across text, app, and window title.
        let by_text = store.list(10, Some("UNFOCUSED")).unwrap();
        assert_eq!(by_text.len(), 1);
        assert_eq!(by_text[0].id, 2);
        let by_app = store.list(10, Some("notes")).unwrap();
        assert_eq!(by_app.len(), 1);
        assert_eq!(by_app[0].id, 1);
        let by_win = store.list(10, Some("ideas")).unwrap();
        assert_eq!(by_win.len(), 1);
        assert_eq!(by_win[0].id, 1);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600, "history JSONL must be 0600");
        }

        let cleared = store.clear().unwrap();
        assert_eq!(cleared, 2);
        assert_eq!(store.count().unwrap(), 0);
        assert!(store.list(10, None).unwrap().is_empty());
    }

    #[test]
    fn record_enforces_max_entries_and_retention_days() {
        let tmp = TempDir::new().expect("tempdir");
        let path = tmp.path().join("dictation-history.jsonl");
        let clock = sample_clock(0);
        let store = DictationHistoryStore::new(path, 3, 7, clock.clone());

        for i in 1..=5 {
            clock.advance(Duration::seconds(10));
            let saved = store
                .record(NewDictationEntry {
                    text: format!("utterance {i}"),
                    app: None,
                    bundle_id: None,
                    window_title: None,
                    delivery: DictationDeliveryStatus::Inserted,
                    insert_method: None,
                    detail: None,
                })
                .unwrap()
                .expect("saved");
            assert_eq!(saved.id, i);
        }

        let kept = store.list(10, None).unwrap();
        let ids: Vec<u64> = kept.iter().map(|e| e.id).collect();
        assert_eq!(ids, vec![5, 4, 3], "cap must retain newest 3 entries");

        // Advance past 7-day retention window: previous entries expire on read and next write.
        clock.advance(Duration::days(8));
        assert_eq!(store.count().unwrap(), 0);
        assert!(store.list(10, None).unwrap().is_empty());

        let fresh = store
            .record(NewDictationEntry {
                text: "fresh after expiry".into(),
                app: None,
                bundle_id: None,
                window_title: None,
                delivery: DictationDeliveryStatus::KeptOnClipboard,
                insert_method: None,
                detail: None,
            })
            .unwrap()
            .expect("fresh entry saved");
        assert_eq!(fresh.id, 6, "IDs remain monotonic across retention expiry");
        let after = store.list(10, None).unwrap();
        assert_eq!(after.len(), 1);
        assert_eq!(after[0].id, 6);
    }

    #[test]
    fn zero_max_entries_disables_persistence_and_corrupt_lines_are_skipped() {
        let tmp = TempDir::new().expect("tempdir");
        let disabled_path = tmp.path().join("disabled.jsonl");
        let disabled = DictationHistoryStore::new(disabled_path.clone(), 0, 30, sample_clock(0));
        assert_eq!(
            disabled
                .record(NewDictationEntry {
                    text: "should not persist".into(),
                    app: None,
                    bundle_id: None,
                    window_title: None,
                    delivery: DictationDeliveryStatus::Inserted,
                    insert_method: None,
                    detail: None,
                })
                .unwrap(),
            None
        );
        assert!(!disabled_path.exists());

        // Corrupt line tolerance.
        let mixed_path = tmp.path().join("mixed.jsonl");
        let valid_line = serde_json::to_string(&DictationHistoryEntry {
            id: 42,
            timestamp: sample_clock(0).now(),
            text: "recovered".into(),
            app: Some("Safari".into()),
            bundle_id: None,
            window_title: None,
            delivery: DictationDeliveryStatus::KeptOnClipboard,
            insert_method: None,
            detail: None,
        })
        .unwrap();
        std::fs::write(&mixed_path, format!("{{not valid json\n{valid_line}\n\n")).unwrap();
        let store = DictationHistoryStore::new(mixed_path, 50, 0, sample_clock(0));
        let listed = store.list(10, None).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, 42);
        assert_eq!(listed[0].text, "recovered");
    }

    #[test]
    fn format_dictation_preview_handles_whitespace_and_multibyte_chars() {
        assert_eq!(
            format_dictation_preview("  hello\n\tworld  ", 20),
            "hello world"
        );
        assert_eq!(format_dictation_preview("你好世界和平", 4), "你好世…");
        assert_eq!(format_dictation_preview("abcdef", 1), "…");
        assert_eq!(format_dictation_preview("abcdef", 0), "");
    }

    #[test]
    fn clear_counts_only_active_non_expired_entries_and_preserves_existing_parent_mode() {
        let tmp = TempDir::new().expect("tempdir");
        #[cfg(unix)]
        let initial_parent_mode = {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(tmp.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
            std::fs::metadata(tmp.path()).unwrap().permissions().mode() & 0o777
        };

        let path = tmp.path().join("dictation-history.jsonl");
        let clock = sample_clock(0);
        let store = DictationHistoryStore::new(path, 10, 7, clock.clone());
        store
            .record(NewDictationEntry {
                text: "will expire".into(),
                app: None,
                bundle_id: None,
                window_title: None,
                delivery: DictationDeliveryStatus::Inserted,
                insert_method: None,
                detail: None,
            })
            .unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let after_mode = std::fs::metadata(tmp.path()).unwrap().permissions().mode() & 0o777;
            assert_eq!(
                after_mode, initial_parent_mode,
                "existing parent directory permissions must not be mutated"
            );
        }

        // Advance past retention window: count() is 0 and clear() must also report 0.
        clock.advance(Duration::days(10));
        assert_eq!(store.count().unwrap(), 0);
        assert_eq!(store.clear().unwrap(), 0);
    }

    #[test]
    fn concurrent_writers_preserve_all_entries_and_unique_ids() {
        let tmp = TempDir::new().expect("tempdir");
        let path = tmp.path().join("concurrent.jsonl");
        let clock = sample_clock(0);
        let store = DictationHistoryStore::new(path, 100, 30, clock);

        std::thread::scope(|s| {
            for t in 0..4 {
                let st = store.clone();
                s.spawn(move || {
                    for i in 0..10 {
                        st.record(NewDictationEntry {
                            text: format!("t{t}-{i}"),
                            app: None,
                            bundle_id: None,
                            window_title: None,
                            delivery: DictationDeliveryStatus::Inserted,
                            insert_method: None,
                            detail: None,
                        })
                        .expect("concurrent record");
                    }
                });
            }
        });

        let entries = store.list(100, None).unwrap();
        assert_eq!(entries.len(), 40, "no concurrent updates may be lost");
        let mut ids: Vec<u64> = entries.iter().map(|e| e.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 40, "all concurrent entries must get unique IDs");
    }

    #[test]
    fn resolve_history_path_ignores_whitespace_only_override() {
        let cfg = DictationConfig {
            history_path: Some(PathBuf::from("   ")),
            ..DictationConfig::default()
        };
        let resolved = resolve_dictation_history_path(&cfg, Some(Path::new("   ")));
        assert_ne!(resolved, PathBuf::from("   "));
        assert!(
            resolved
                .file_name()
                .is_some_and(|n| !n.to_string_lossy().trim().is_empty())
        );
    }
}
