//! Lean, pointers-only Tiered Memory Engine for `desktop-copilot`.
//!
//! Storage layout (all initialized lazily — constructing [`MemoryStore`] never
//! touches disk, and read-only lookups never create stray files):
//!
//! 1. **`profile.md`** (`config.profile_path`): standing user preferences &
//!    operating rules, kept concise (warning past 4 KB), updated atomically
//!    with unified diff previews.
//! 2. **Lazy Playbooks** (`config.playbooks_dir/<slug>.md`): loaded strictly on
//!    demand when the focused app bundle ID, focused app name, explicit
//!    `triggers:` front-matter, or prompt keyword matches — 0 bytes loaded when
//!    unmatched, capped at 8 KB total.
//! 3. **`DeskState`** (`config.desk_state_path`): atomic JSON snapshot of
//!    tracked async threads, rolling last-`N` action log (default 10), and
//!    transient pointers (`last_host`, `last_window`, `last_pr`, `last_file`).
//! 4. **SQLite FTS5 Episodic Archive** (`config.history_db_path`): compact
//!    completed-task summaries + pointers queried strictly on demand via
//!    [`MemoryStore::search_episodes`] and never dumped into [`MemoryBundle`].

use std::collections::{BTreeMap, HashSet};
use std::ffi::OsString;
use std::fmt;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use chrono::{DateTime, SecondsFormat, Utc};
use desktop_core::Clock;
use rusqlite::{Connection, TransactionBehavior, params};
use serde::{Deserialize, Serialize};

use crate::types::{
    ActionLogEntry, BackgroundEventRecord, CopilotConfig, CopilotError, DeskState, EpisodicRecord,
    ExecutionRung, LoadedPlaybook, MAX_ACTIVE_THREADS, MAX_KNOWN_T3_PROJECTS, MAX_RECENT_FILES,
    MemoryBundle, MemorySearchHit, PruneThreadsReport, ReminderInput, ReminderRecord,
    ReminderStatus, TERMINAL_THREAD_RETENTION_SECS, TrackedThread, WAITING_THREAD_STALE_TTL_SECS,
    normalize_remote_environment_id, validate_gemini_model,
};
use crate::watcher::{is_attention_status, is_waiting_thread_status};

/// Recommended maximum size of `profile.md` before returning a size warning.
pub const PROFILE_SIZE_WARNING_BYTES: usize = 4 * 1024;
/// Maximum combined byte size of lazy playbooks returned by a single lookup.
pub const MAX_LOADED_PLAYBOOKS_BYTES: usize = 8 * 1024;
/// Maximum allowed byte length for a playbook filename slug.
const MAX_SLUG_LEN: usize = 128;
/// Maximum front-matter bytes scanned when checking a playbook's `triggers:`.
const MAX_FRONT_MATTER_SCAN_BYTES: usize = 4 * 1024;
/// Maximum FTS5 search tokens extracted from a user query.
const MAX_SEARCH_TOKENS: usize = 32;

/// Starter template returned by [`MemoryStore::load_profile`] when `profile.md`
/// does not yet exist on disk.
pub const DEFAULT_PROFILE_TEMPLATE: &str = "\
# Copilot Profile

Standing preferences and operating rules for the always-on desktop collaborator.
Keep this file concise (under 4 KB) and pointer-oriented; live project state belongs in git, board, and T3 threads.

## Standing Rules
";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Result of attempting to append a standing rule to `profile.md`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileUpdate {
    pub path: PathBuf,
    pub added: bool,
    pub diff: String,
    pub size_bytes: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub size_warning: Option<String>,
}

/// Persistent tiered memory store backed by atomic private files and SQLite FTS5.
pub struct MemoryStore {
    config: CopilotConfig,
    clock: Arc<dyn Clock>,
    profile_lock: Mutex<()>,
    desk_state_lock: Mutex<()>,
    db: Mutex<Option<Connection>>,
}

impl fmt::Debug for MemoryStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MemoryStore")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl MemoryStore {
    /// Create a new memory store using the given configuration and injectable clock.
    ///
    /// This constructor performs no disk I/O; backing files and SQLite tables
    /// are initialized lazily on first write (or on first read of existing files).
    #[must_use]
    pub fn new(config: CopilotConfig, clock: Arc<dyn Clock>) -> Self {
        Self {
            config,
            clock,
            profile_lock: Mutex::new(()),
            desk_state_lock: Mutex::new(()),
            db: Mutex::new(None),
        }
    }

    /// Borrow the store's [`CopilotConfig`].
    #[must_use]
    pub fn config(&self) -> &CopilotConfig {
        &self.config
    }

    // -----------------------------------------------------------------------
    // Tier 1: profile.md
    // -----------------------------------------------------------------------

    /// Read `profile.md`, or return [`DEFAULT_PROFILE_TEMPLATE`] if it does not
    /// exist on disk (without creating the file).
    pub fn load_profile(&self) -> Result<String, CopilotError> {
        match fs::read_to_string(&self.config.profile_path) {
            Ok(content) => Ok(content),
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                Ok(DEFAULT_PROFILE_TEMPLATE.to_string())
            }
            Err(err) => Err(CopilotError::Memory(format!(
                "read profile {}: {err}",
                self.config.profile_path.display()
            ))),
        }
    }

    /// Ensure `profile.md` exists on disk, writing [`DEFAULT_PROFILE_TEMPLATE`]
    /// atomically without clobbering an existing file (`0600` on Unix).
    pub fn ensure_profile(&self) -> Result<PathBuf, CopilotError> {
        let _guard = self
            .profile_lock
            .lock()
            .map_err(|_| CopilotError::Memory("profile lock poisoned".into()))?;
        atomic_create_if_missing_private(
            &self.config.profile_path,
            DEFAULT_PROFILE_TEMPLATE.as_bytes(),
        )?;
        Ok(self.config.profile_path.clone())
    }

    /// Materialize the Copilot memory directory, starter `profile.md` (without
    /// clobbering an existing profile), and `playbooks/` directory (`0700` on Unix)
    /// so tools and `--add-dir` always see real files on disk.
    pub fn ensure_layout(&self) -> Result<(), CopilotError> {
        create_dir_all_private(&self.config.memory_dir)?;
        let _ = self.ensure_profile()?;
        create_dir_all_private(&self.config.playbooks_dir)?;
        Ok(())
    }

    /// Validate, deduplicate, and atomically append a standing rule to `profile.md`.
    pub fn append_profile_rule(&self, rule: &str) -> Result<ProfileUpdate, CopilotError> {
        let normalized = validate_profile_rule(rule)?;
        let _guard = self
            .profile_lock
            .lock()
            .map_err(|_| CopilotError::Memory("profile lock poisoned".into()))?;

        let before = match fs::read_to_string(&self.config.profile_path) {
            Ok(content) => content,
            Err(err) if err.kind() == io::ErrorKind::NotFound => {
                DEFAULT_PROFILE_TEMPLATE.to_string()
            }
            Err(err) => {
                return Err(CopilotError::Memory(format!(
                    "read profile {}: {err}",
                    self.config.profile_path.display()
                )));
            }
        };

        if profile_contains_rule(&before, &normalized) {
            let size_bytes = before.len();
            return Ok(ProfileUpdate {
                path: self.config.profile_path.clone(),
                added: false,
                diff: String::new(),
                size_bytes,
                size_warning: profile_size_warning(size_bytes),
            });
        }

        let mut after = before.clone();
        if !after.is_empty() && !after.ends_with('\n') {
            after.push('\n');
        }
        after.push_str("- ");
        after.push_str(&normalized);
        after.push('\n');

        atomic_write_private(&self.config.profile_path, after.as_bytes())?;

        let label = self
            .config
            .profile_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("profile.md");
        let diff = unified_diff(label, &before, &after);
        let size_bytes = after.len();

        Ok(ProfileUpdate {
            path: self.config.profile_path.clone(),
            added: true,
            diff,
            size_bytes,
            size_warning: profile_size_warning(size_bytes),
        })
    }

    /// Replace `profile.md` atomically (`0600`) with mirrored content from the Hub.
    pub fn replace_profile_content(&self, content: &str) -> Result<(), CopilotError> {
        let _guard = self
            .profile_lock
            .lock()
            .map_err(|_| CopilotError::Memory("profile lock poisoned".into()))?;
        atomic_write_private(&self.config.profile_path, content.as_bytes())
    }

    /// Replace `<playbooks_dir>/<slug>.md` atomically (`0600`) with mirrored content from the Hub.
    pub fn replace_playbook_content(
        &self,
        slug: &str,
        content: &str,
    ) -> Result<PathBuf, CopilotError> {
        validate_playbook_slug(slug)?;
        let path = self.config.playbooks_dir.join(format!("{slug}.md"));
        atomic_write_private(&path, content.as_bytes())?;
        Ok(path)
    }

    /// Remove `<playbooks_dir>/<slug>.md` if it exists (used when Hub deletes a playbook).
    pub fn delete_playbook(&self, slug: &str) -> Result<bool, CopilotError> {
        validate_playbook_slug(slug)?;
        let path = self.config.playbooks_dir.join(format!("{slug}.md"));
        match fs::remove_file(&path) {
            Ok(()) => Ok(true),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(false),
            Err(err) => Err(CopilotError::Memory(format!(
                "delete playbook {}: {err}",
                path.display()
            ))),
        }
    }

    /// Write a conflict copy next to a mirrored doc (`<filename>.conflict-<host>-<ts>.bak`).
    ///
    /// Uses a `.bak` extension (never `.md`) so playbook conflict backups inside
    /// `playbooks/` are never discovered by [`Self::list_playbooks`] or replicated
    /// back to the Fleet Hub.
    pub fn write_conflict_copy(
        &self,
        target_path: &Path,
        origin_host: &str,
        content: &str,
    ) -> Result<PathBuf, CopilotError> {
        let base_name = target_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("doc");
        let safe_host: String = origin_host
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let ts = self.clock.now().format("%Y%m%dT%H%M%SZ");
        let conflict_name = format!("{base_name}.conflict-{safe_host}-{ts}.bak");
        let conflict_path = target_path
            .parent()
            .unwrap_or(&self.config.memory_dir)
            .join(conflict_name);
        atomic_write_private(&conflict_path, content.as_bytes())?;
        Ok(conflict_path)
    }

    // -----------------------------------------------------------------------
    // Tier 2: Lazy Playbooks
    // -----------------------------------------------------------------------

    /// Validate `slug` and atomically write `<playbooks_dir>/<slug>.md` (`0600`).
    pub fn save_playbook(&self, slug: &str, content: &str) -> Result<PathBuf, CopilotError> {
        validate_playbook_slug(slug)?;
        if content.trim().is_empty() {
            return Err(CopilotError::InvalidInput(
                "playbook content must not be empty".into(),
            ));
        }

        let path = self.config.playbooks_dir.join(format!("{slug}.md"));
        atomic_write_private(&path, content.as_bytes())?;
        Ok(path)
    }

    /// List available playbook slugs in sorted order (returns empty when directory is absent).
    pub fn list_playbooks(&self) -> Result<Vec<String>, CopilotError> {
        let entries = match fs::read_dir(&self.config.playbooks_dir) {
            Ok(rd) => rd,
            Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(err) => {
                return Err(CopilotError::Memory(format!(
                    "read playbooks dir {}: {err}",
                    self.config.playbooks_dir.display()
                )));
            }
        };

        let mut slugs = Vec::new();
        for entry in entries {
            let entry = entry.map_err(|err| {
                CopilotError::Memory(format!(
                    "iterate playbooks dir {}: {err}",
                    self.config.playbooks_dir.display()
                ))
            })?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(slug) = file_name.strip_suffix(".md") else {
                continue;
            };
            if slug.contains(".conflict-") {
                continue;
            }
            if validate_playbook_slug(slug).is_ok() {
                slugs.push(slug.to_string());
            }
        }
        slugs.sort();
        Ok(slugs)
    }

    /// Load ONLY playbooks matching `focused_bundle_id`, `focused_app`, explicit
    /// `triggers:` front-matter, or a prompt keyword matching the playbook slug.
    ///
    /// Returns an empty `Vec` (0 bytes loaded) when nothing matches, and caps
    /// total loaded content at [`MAX_LOADED_PLAYBOOKS_BYTES`].
    pub fn load_matching_playbooks(
        &self,
        focused_app: Option<&str>,
        focused_bundle_id: Option<&str>,
        prompt: &str,
    ) -> Result<Vec<LoadedPlaybook>, CopilotError> {
        let slugs = self.list_playbooks()?;
        if slugs.is_empty() {
            return Ok(Vec::new());
        }

        let app_clean = focused_app.map(str::trim).filter(|s| !s.is_empty());
        let bundle_clean = focused_bundle_id.map(str::trim).filter(|s| !s.is_empty());
        let prompt_lower = prompt.to_lowercase();

        let mut matched: Vec<(u8, String, String, PathBuf)> = Vec::new();
        for slug in slugs {
            let path = self.config.playbooks_dir.join(format!("{slug}.md"));

            if let Some(bundle_id) = bundle_clean
                && slug.eq_ignore_ascii_case(bundle_id)
            {
                matched.push((0, slug, format!("bundle_id:{bundle_id}"), path));
                continue;
            }

            if let Some(app_name) = app_clean
                && slug_matches_app(&slug, app_name)
            {
                matched.push((1, slug, format!("app:{app_name}"), path));
                continue;
            }

            if let Some(trigger) =
                match_front_matter_triggers(&path, app_clean, bundle_clean, &prompt_lower)?
            {
                matched.push((2, slug, format!("trigger:{trigger}"), path));
                continue;
            }

            if slug_matches_prompt(&slug, &prompt_lower) {
                let trigger = format!("slug:{slug}");
                matched.push((3, slug, trigger, path));
            }
        }

        if matched.is_empty() {
            return Ok(Vec::new());
        }

        matched.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        let mut loaded = Vec::new();
        let mut total_bytes: usize = 0;

        for (_priority, slug, trigger, path) in matched {
            let content = match fs::read_to_string(&path) {
                Ok(content) => content,
                Err(err) if err.kind() == io::ErrorKind::NotFound => continue,
                Err(err) => {
                    return Err(CopilotError::Memory(format!(
                        "read playbook {}: {err}",
                        path.display()
                    )));
                }
            };

            if total_bytes.saturating_add(content.len()) <= MAX_LOADED_PLAYBOOKS_BYTES {
                total_bytes += content.len();
                loaded.push(LoadedPlaybook {
                    slug,
                    trigger,
                    content,
                });
            } else if loaded.is_empty() {
                let truncated = truncate_utf8_to_budget(&content, MAX_LOADED_PLAYBOOKS_BYTES);
                loaded.push(LoadedPlaybook {
                    slug,
                    trigger,
                    content: truncated,
                });
                break;
            }
        }

        Ok(loaded)
    }

    // -----------------------------------------------------------------------
    // Tier 3: DeskState
    // -----------------------------------------------------------------------

    /// Load `DeskState` from `desk_state.json`, returning [`DeskState::default`]
    /// if the file does not exist (without writing to disk).
    pub fn load_desk_state(&self) -> Result<DeskState, CopilotError> {
        let _guard = self
            .desk_state_lock
            .lock()
            .map_err(|_| CopilotError::Memory("desk_state lock poisoned".into()))?;
        self.load_desk_state_unlocked()
    }

    /// Acquire both the in-process `desk_state_lock` mutex and an exclusive
    /// cross-process advisory file lock (`desk_state.lock`) so concurrent
    /// read-modify-write operations across `desktop copilot hud`,
    /// `desktop copilot mcp`, and CLI commands never lose updates.
    fn with_desk_state_write_lock<R>(
        &self,
        f: impl FnOnce() -> Result<R, CopilotError>,
    ) -> Result<R, CopilotError> {
        let _guard = self
            .desk_state_lock
            .lock()
            .map_err(|_| CopilotError::Memory("desk_state lock poisoned".into()))?;
        let lock_path = desk_state_lock_path(&self.config.desk_state_path);
        if let Some(parent) = lock_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            create_dir_all_private(parent)?;
        }
        let mut opts = OpenOptions::new();
        opts.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let lock_file = opts.open(&lock_path).map_err(|err| {
            CopilotError::Memory(format!(
                "open desk_state lock {}: {err}",
                lock_path.display()
            ))
        })?;
        let _ = set_file_mode_0600(&lock_file);
        lock_file.lock().map_err(|err| {
            CopilotError::Memory(format!("lock desk_state {}: {err}", lock_path.display()))
        })?;
        let res = f();
        let _ = lock_file.unlock();
        res
    }

    /// Atomically merge Hub-replicated threads and fleet context into `desk_state.json`
    /// under the cross-process `desk_state.json.lock`, normalizing local host-tagged
    /// `recent_files` (`<local_alias>:<path>` -> `<path>`) so local paths never duplicate.
    ///
    /// Returns `Ok(true)` if `active_threads` changed.
    pub fn merge_remote_desk_state(
        &self,
        local_alias: &str,
        remote_threads: &[TrackedThread],
        remote_ctx: Option<&crate::hub::FleetContextState>,
    ) -> Result<bool, CopilotError> {
        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;
            let before_threads = state.active_threads.clone();

            for th in remote_threads {
                if is_subagent_thread_id(&th.thread_id) {
                    continue;
                }
                if let Some(existing) = state
                    .active_threads
                    .iter_mut()
                    .find(|t| t.thread_id == th.thread_id)
                {
                    if th.updated_at >= existing.updated_at {
                        *existing = th.clone();
                    }
                } else {
                    state.active_threads.push(th.clone());
                }
            }

            if let Some(ctx) = remote_ctx {
                if let Some(ref pr) = ctx.last_pr {
                    state.last_pr = Some(pr.clone());
                }
                if let Some(ref tid) = ctx.last_thread_id {
                    state.last_thread_id = Some(tid.clone());
                }
                if let Some(ref model) = ctx.preferred_model
                    && state.preferred_model.is_none()
                {
                    state.preferred_model = Some(model.clone());
                }
                for raw_f in ctx.recent_files.iter().rev() {
                    let normalized = normalize_synced_file_for_host(raw_f, local_alias);
                    if normalized.is_empty() {
                        continue;
                    }
                    state.recent_files.retain(|x| x != &normalized);
                    state.recent_files.insert(0, normalized);
                }
                for act in &ctx.recent_actions {
                    if !state
                        .recent_actions
                        .iter()
                        .any(|a| a.timestamp == act.timestamp && a.summary == act.summary)
                    {
                        state.recent_actions.push(act.clone());
                    }
                }
                state.recent_actions.sort_by_key(|a| a.timestamp);
                for (host_key, projs) in &ctx.known_projects_by_host {
                    let entry = state
                        .known_projects_by_host
                        .entry(host_key.clone())
                        .or_default();
                    for (name, id) in projs {
                        entry.insert(name.clone(), id.clone());
                    }
                    if host_key.eq_ignore_ascii_case(local_alias) {
                        for (name, id) in projs {
                            state.known_projects.insert(name.clone(), id.clone());
                        }
                    }
                }
            }

            let now = self.clock.now();
            prune_stale_active_threads(&mut state.active_threads, now);
            cap_action_log(&mut state.recent_actions, self.config.max_action_log);
            cap_known_t3_projects(&mut state.known_projects, None, MAX_KNOWN_T3_PROJECTS);
            cap_recent_files(&mut state.recent_files, &self.config.memory_dir);

            let threads_changed = state.active_threads != before_threads;
            self.save_desk_state_unlocked(&state)?;
            Ok(threads_changed)
        })
    }

    /// Persist `DeskState` atomically (`0600` on Unix).
    ///
    /// Prunes stale/subagent `active_threads` (capped at [`MAX_ACTIVE_THREADS`]),
    /// enforces `config.max_action_log` on `recent_actions`,
    /// [`MAX_KNOWN_T3_PROJECTS`] on `known_projects`, and [`MAX_RECENT_FILES`]
    /// on `recent_files`.
    pub fn save_desk_state(&self, state: &DeskState) -> Result<(), CopilotError> {
        self.with_desk_state_write_lock(|| {
            let mut normalized = state.clone();
            prune_stale_active_threads(&mut normalized.active_threads, self.clock.now());
            cap_action_log(&mut normalized.recent_actions, self.config.max_action_log);
            cap_known_t3_projects(&mut normalized.known_projects, None, MAX_KNOWN_T3_PROJECTS);
            cap_recent_files(&mut normalized.recent_files, &self.config.memory_dir);
            if normalized
                .last_thread_id
                .as_deref()
                .is_some_and(is_subagent_thread_id)
            {
                normalized.last_thread_id = None;
            }
            self.save_desk_state_unlocked(&normalized)
        })
    }

    /// Insert or update a tracked async coding thread by `thread_id`.
    ///
    /// Ephemeral `thread:subagent:*` IDs are ignored and never persisted into
    /// `active_threads`. Existing stale/terminal entries are pruned automatically.
    pub fn upsert_tracked_thread(
        &self,
        mut thread: TrackedThread,
    ) -> Result<DeskState, CopilotError> {
        let trimmed_id = thread.thread_id.trim();
        if trimmed_id.is_empty() {
            return Err(CopilotError::InvalidInput(
                "tracked thread_id must not be empty".into(),
            ));
        }
        thread.thread_id = trimmed_id.to_string();
        thread.environment_id = thread
            .environment_id
            .as_deref()
            .and_then(normalize_remote_environment_id);

        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;
            let now = self.clock.now();

            if is_subagent_thread_id(&thread.thread_id) {
                let before_len = state.active_threads.len();
                prune_stale_active_threads(&mut state.active_threads, now);
                if state.active_threads.len() != before_len {
                    state.updated_at = Some(now);
                    self.save_desk_state_unlocked(&state)?;
                }
                return Ok(state);
            }

            if let Some(existing) = state
                .active_threads
                .iter_mut()
                .find(|t| t.thread_id == thread.thread_id)
            {
                if thread.environment_id.is_none() {
                    thread.environment_id = existing.environment_id.clone();
                }
                if !thread.pinned {
                    thread.pinned = existing.pinned;
                }
                // Preserve archived status only while the thread stays terminal/settled;
                // if an archived thread resumes running, automatically unarchive it.
                if !thread.archived && is_attention_status(&thread.status) {
                    thread.archived = existing.archived;
                }
                if !thread.notify_on_settle {
                    thread.notify_on_settle = existing.notify_on_settle;
                }
                if thread.wake_prompt.is_none() {
                    thread.wake_prompt = existing.wake_prompt.clone();
                }
                if thread.environment_id.is_none() {
                    thread.environment_id = existing.environment_id.clone();
                }
                *existing = thread;
            } else {
                state.active_threads.push(thread);
            }

            prune_stale_active_threads(&mut state.active_threads, now);
            state.updated_at = Some(now);
            self.save_desk_state_unlocked(&state)?;
            Ok(state)
        })
    }

    /// Update the `status` and `updated_at` timestamp of an existing tracked thread.
    ///
    /// Returns `Ok(None)` without rewriting disk if `thread_id` is not tracked.
    pub fn update_thread_status(
        &self,
        thread_id: &str,
        status: &str,
    ) -> Result<Option<TrackedThread>, CopilotError> {
        let thread_id = thread_id.trim();
        let status = status.trim();
        if thread_id.is_empty() {
            return Err(CopilotError::InvalidInput(
                "thread_id must not be empty".into(),
            ));
        }
        if status.is_empty() {
            return Err(CopilotError::InvalidInput(
                "thread status must not be empty".into(),
            ));
        }

        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;
            let now = self.clock.now();

            let updated = match state
                .active_threads
                .iter_mut()
                .find(|t| t.thread_id == thread_id)
            {
                Some(entry) => {
                    entry.status = status.to_string();
                    entry.updated_at = now;
                    entry.clone()
                }
                None => return Ok(None),
            };

            prune_stale_active_threads(&mut state.active_threads, now);
            state.updated_at = Some(now);
            self.save_desk_state_unlocked(&state)?;
            Ok(Some(updated))
        })
    }

    /// Pin or unpin a tracked T3 thread so pruning preserves pinned entries.
    pub fn set_thread_pinned(
        &self,
        thread_id: &str,
        pinned: bool,
    ) -> Result<Option<TrackedThread>, CopilotError> {
        let thread_id = thread_id.trim();
        if thread_id.is_empty() {
            return Err(CopilotError::InvalidInput(
                "thread_id must not be empty".into(),
            ));
        }
        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;
            let now = self.clock.now();
            let updated = match state
                .active_threads
                .iter_mut()
                .find(|t| t.thread_id == thread_id)
            {
                Some(entry) => {
                    entry.pinned = pinned;
                    if pinned {
                        entry.archived = false;
                    }
                    entry.updated_at = now;
                    entry.clone()
                }
                None => return Ok(None),
            };
            state.updated_at = Some(now);
            self.save_desk_state_unlocked(&state)?;
            Ok(Some(updated))
        })
    }

    /// Archive or unarchive a tracked T3 thread. Archived threads are omitted from
    /// Turn 1 context and ignored by `ThreadWatcher`.
    pub fn set_thread_archived(
        &self,
        thread_id: &str,
        archived: bool,
    ) -> Result<Option<TrackedThread>, CopilotError> {
        let thread_id = thread_id.trim();
        if thread_id.is_empty() {
            return Err(CopilotError::InvalidInput(
                "thread_id must not be empty".into(),
            ));
        }
        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;
            let now = self.clock.now();
            let updated = match state
                .active_threads
                .iter_mut()
                .find(|t| t.thread_id == thread_id)
            {
                Some(entry) => {
                    entry.archived = archived;
                    if archived {
                        entry.pinned = false;
                        entry.wake_prompt = None;
                    }
                    entry.updated_at = now;
                    entry.clone()
                }
                None => return Ok(None),
            };
            state.updated_at = Some(now);
            self.save_desk_state_unlocked(&state)?;
            Ok(Some(updated))
        })
    }

    /// Register or update a tracked T3 thread with explicit settle-notification
    /// and/or Copilot wakeup settings, unarchiving it so `ThreadWatcher` monitors it.
    #[allow(clippy::too_many_arguments)]
    pub fn watch_thread(
        &self,
        thread_id: &str,
        host: Option<&str>,
        project: Option<&str>,
        topic: Option<&str>,
        status: Option<&str>,
        notify_on_settle: bool,
        wake_prompt: Option<&str>,
    ) -> Result<TrackedThread, CopilotError> {
        let thread_id = thread_id.trim();
        if thread_id.is_empty() {
            return Err(CopilotError::InvalidInput(
                "thread_id must not be empty".into(),
            ));
        }
        let clean_wake = wake_prompt.and_then(non_empty_trimmed);
        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;
            let now = self.clock.now();

            let result = if let Some(entry) = state
                .active_threads
                .iter_mut()
                .find(|t| t.thread_id == thread_id)
            {
                if let Some(h) = host.and_then(non_empty_trimmed) {
                    entry.host = h;
                }
                if let Some(p) = project.and_then(non_empty_trimmed) {
                    entry.project = p;
                }
                if let Some(t) = topic.and_then(non_empty_trimmed) {
                    entry.topic = t;
                }
                if let Some(s) = status.and_then(non_empty_trimmed) {
                    entry.status = s;
                } else if is_attention_status(&entry.status) {
                    entry.status = "running".to_string();
                }
                entry.archived = false;
                entry.notify_on_settle = notify_on_settle;
                entry.wake_prompt = clean_wake;
                entry.updated_at = now;
                entry.clone()
            } else {
                let requested_host = host.and_then(non_empty_trimmed);
                let normalized_host = self.config.normalize_host(
                    requested_host
                        .as_deref()
                        .unwrap_or(&self.config.default_host),
                );
                let is_local_target = requested_host.as_deref().is_none_or(|h| {
                    h.eq_ignore_ascii_case("local")
                        || self
                            .config
                            .canonical_host_alias()
                            .is_some_and(|alias| alias.eq_ignore_ascii_case(h))
                });
                let resolved_env_id = self
                    .config
                    .fleet_meta
                    .get(&normalized_host)
                    .and_then(|m| m.t3_environment_id.clone())
                    .or_else(|| {
                        is_local_target
                            .then(|| {
                                self.config
                                    .local_t3_environment_id()
                                    .map(ToString::to_string)
                            })
                            .flatten()
                    });
                let entry = TrackedThread {
                    thread_id: thread_id.to_string(),
                    host: normalized_host,
                    environment_id: resolved_env_id,
                    project: project
                        .and_then(non_empty_trimmed)
                        .unwrap_or_else(|| "unknown".to_string()),
                    topic: topic
                        .and_then(non_empty_trimmed)
                        .unwrap_or_else(|| thread_id.to_string()),
                    status: status
                        .and_then(non_empty_trimmed)
                        .unwrap_or_else(|| "running".to_string()),
                    updated_at: now,
                    pinned: false,
                    archived: false,
                    notify_on_settle,
                    wake_prompt: clean_wake,
                };
                state.active_threads.push(entry.clone());
                entry
            };

            state.updated_at = Some(now);
            self.save_desk_state_unlocked(&state)?;
            Ok(result)
        })
    }

    /// Clear a consumed `wake_prompt` on an existing tracked thread without changing
    /// its status or pin state.
    pub fn clear_thread_wake_prompt(
        &self,
        thread_id: &str,
    ) -> Result<Option<TrackedThread>, CopilotError> {
        let thread_id = thread_id.trim();
        if thread_id.is_empty() {
            return Ok(None);
        }
        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;
            let Some(entry) = state
                .active_threads
                .iter_mut()
                .find(|t| t.thread_id == thread_id)
            else {
                return Ok(None);
            };
            if entry.wake_prompt.is_none() {
                return Ok(Some(entry.clone()));
            }
            entry.wake_prompt = None;
            let updated = entry.clone();
            state.updated_at = Some(self.clock.now());
            self.save_desk_state_unlocked(&state)?;
            Ok(Some(updated))
        })
    }

    /// Prune stale/settled tracked threads in `desk_state.json`.
    ///
    /// - Preserves all `pinned == true` threads, actively running threads, and
    ///   non-stale transient `"waiting"` threads.
    /// - Archives non-pinned terminal/attention threads (optionally restricted to
    ///   entries older than `max_age_secs`) as well as non-pinned `"waiting"`
    ///   threads unchanged for at least [`WAITING_THREAD_STALE_TTL_SECS`] (24h).
    /// - When `remove_archived == true`, deletes archived non-pinned entries from
    ///   `desk_state.json` to keep the file compact.
    pub fn prune_tracked_threads(
        &self,
        max_age_secs: Option<u64>,
        remove_archived: bool,
    ) -> Result<PruneThreadsReport, CopilotError> {
        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;
            let now = self.clock.now();
            let cutoff = max_age_secs
                .and_then(|s| i64::try_from(s).ok())
                .map(|secs| now - chrono::Duration::seconds(secs));
            let waiting_ttl = chrono::Duration::seconds(
                i64::try_from(WAITING_THREAD_STALE_TTL_SECS).unwrap_or(86_400),
            );

            let mut archived_ids = Vec::new();
            for entry in &mut state.active_threads {
                if entry.pinned || entry.archived {
                    continue;
                }
                let is_stale_waiting = is_waiting_thread_status(&entry.status)
                    && now.signed_duration_since(entry.updated_at) >= waiting_ttl;
                if !is_attention_status(&entry.status) && !is_stale_waiting {
                    continue;
                }
                let old_enough = cutoff.is_none_or(|c| entry.updated_at <= c);
                if old_enough {
                    entry.archived = true;
                    entry.wake_prompt = None;
                    archived_ids.push(entry.thread_id.clone());
                }
            }

            let mut removed_ids = Vec::new();
            if remove_archived {
                state.active_threads.retain(|entry| {
                    if entry.archived && !entry.pinned {
                        removed_ids.push(entry.thread_id.clone());
                        false
                    } else {
                        true
                    }
                });
            }

            if !archived_ids.is_empty() || !removed_ids.is_empty() {
                state.updated_at = Some(now);
                self.save_desk_state_unlocked(&state)?;
            }

            let remaining_archived = state.active_threads.iter().filter(|t| t.archived).count();
            let remaining_active = state.active_threads.len() - remaining_archived;
            Ok(PruneThreadsReport {
                archived_ids,
                removed_ids,
                remaining_active,
                remaining_archived,
            })
        })
    }

    /// Append a one-line action entry stamped with the store's clock and cap
    /// `recent_actions` to `config.max_action_log` (default 10).
    pub fn record_action(
        &self,
        rung: ExecutionRung,
        summary: impl Into<String>,
        ok: bool,
    ) -> Result<DeskState, CopilotError> {
        let summary = collapse_to_one_line(&summary.into());
        if summary.is_empty() {
            return Err(CopilotError::InvalidInput(
                "action summary must not be empty".into(),
            ));
        }

        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;
            let now = self.clock.now();

            state.recent_actions.push(ActionLogEntry {
                timestamp: now,
                rung,
                summary,
                ok,
            });
            cap_action_log(&mut state.recent_actions, self.config.max_action_log);
            prune_stale_active_threads(&mut state.active_threads, now);
            state.updated_at = Some(now);

            self.save_desk_state_unlocked(&state)?;
            Ok(state)
        })
    }

    /// Update cross-session working context (`recent_files` and `last_thread_id`)
    /// in `desk_state.json`.
    ///
    /// Files matching internal MCP schemas (`~/.gemini/antigravity-cli/mcp/*`),
    /// offloaded step outputs (`steps/*/output.txt`), or `desk_state.json` /
    /// `history.db` internals are automatically excluded. `recent_files` is
    /// maintained most-recent-first and capped at [`MAX_RECENT_FILES`].
    pub fn record_working_context(
        &self,
        recent_files: &[String],
        last_thread_id: Option<&str>,
    ) -> Result<DeskState, CopilotError> {
        let valid_files: Vec<String> = recent_files
            .iter()
            .map(|raw| collapse_to_one_line(raw))
            .filter(|p| !is_excluded_recent_file_path(p, &self.config.memory_dir))
            .collect();
        let valid_thread = last_thread_id
            .and_then(non_empty_trimmed)
            .filter(|tid| !is_subagent_thread_id(tid));

        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;
            if valid_files.is_empty() && valid_thread.is_none() {
                return Ok(state);
            }

            let before_files = state.recent_files.clone();
            let before_thread = state.last_thread_id.clone();
            let before_threads_len = state.active_threads.len();

            for path in valid_files {
                state.recent_files.retain(|existing| existing != &path);
                state.recent_files.insert(0, path);
            }
            cap_recent_files(&mut state.recent_files, &self.config.memory_dir);

            if let Some(tid) = valid_thread {
                state.last_thread_id = Some(tid);
            }

            let now = self.clock.now();
            prune_stale_active_threads(&mut state.active_threads, now);

            if state.recent_files == before_files
                && state.last_thread_id == before_thread
                && state.active_threads.len() == before_threads_len
            {
                return Ok(state);
            }

            state.updated_at = Some(now);
            self.save_desk_state_unlocked(&state)?;
            Ok(state)
        })
    }

    /// Update any provided transient pointers (`host`, `window`, `pr`, `file`).
    ///
    /// Omitted (`None`) arguments leave the existing pointer unchanged; a
    /// `Some("")` (empty/whitespace) argument clears that individual pointer.
    pub fn set_last_pointers(
        &self,
        host: Option<&str>,
        window: Option<&str>,
        pr: Option<&str>,
        file: Option<&str>,
    ) -> Result<DeskState, CopilotError> {
        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;

            if let Some(v) = host {
                state.last_host = non_empty_trimmed(v);
            }
            if let Some(v) = window {
                state.last_window = non_empty_trimmed(v);
            }
            if let Some(v) = pr {
                state.last_pr = non_empty_trimmed(v);
            }
            if let Some(v) = file {
                state.last_file = non_empty_trimmed(v);
            }
            state.updated_at = Some(self.clock.now());

            self.save_desk_state_unlocked(&state)?;
            Ok(state)
        })
    }

    /// Persist or clear the user's preferred Gemini model slug in `desk_state.json`.
    ///
    /// Preserved across [`Self::clear_transient_pointers`] so HUD model choices
    /// survive context resets and LaunchAgent restarts.
    pub fn set_preferred_model(&self, model: Option<&str>) -> Result<DeskState, CopilotError> {
        let validated = match model {
            Some(raw) => Some(validate_gemini_model("preferred_model", raw)?),
            None => None,
        };
        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;
            state.preferred_model = validated;
            state.updated_at = Some(self.clock.now());
            self.save_desk_state_unlocked(&state)?;
            Ok(state)
        })
    }

    /// Merge observed interactive cockpit project name -> project ID entries into
    /// `desk_state.json`, capped at [`crate::types::MAX_KNOWN_PROJECTS`].
    ///
    /// Blank entries are ignored; if no entries change, disk is not rewritten.
    pub fn upsert_known_projects<I, K, V>(&self, projects: I) -> Result<DeskState, CopilotError>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        let local_host = self.config.normalize_host(&self.config.default_host);
        self.upsert_known_projects_for_host(&local_host, projects)
    }

    /// Merge observed interactive cockpit project name -> project ID entries scoped to `host`
    /// into `desk_state.json::known_projects_by_host` (serialized under the stable
    /// `known_t3_projects_by_host` wire key, and mirrored into `known_projects` when `host`
    /// is the local machine).
    pub fn upsert_known_projects_for_host<I, K, V>(
        &self,
        host: &str,
        projects: I,
    ) -> Result<DeskState, CopilotError>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        let host_key = self.config.normalize_host(host);
        let local_key = self.config.normalize_host(&self.config.default_host);
        let mut incoming: Vec<(String, String)> = Vec::new();
        for (raw_name, raw_id) in projects {
            let name = collapse_to_one_line(raw_name.as_ref());
            let id = collapse_to_one_line(raw_id.as_ref());
            if name.is_empty() || id.is_empty() || name.len() > 128 || id.len() > 128 {
                continue;
            }
            incoming.push((name, id));
        }

        if incoming.is_empty() {
            return self.load_desk_state();
        }

        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;

            let before_legacy = state.known_projects.clone();
            let before_by_host = state.known_projects_by_host.clone();
            let mut preferred_keys: HashSet<String> = HashSet::with_capacity(incoming.len());
            let host_map = state
                .known_projects_by_host
                .entry(host_key.clone())
                .or_default();
            for (name, id) in &incoming {
                preferred_keys.insert(name.clone());
                host_map.insert(name.clone(), id.clone());
            }
            cap_known_t3_projects(host_map, Some(&preferred_keys), MAX_KNOWN_T3_PROJECTS);

            if host_key == local_key {
                for (name, id) in incoming {
                    state.known_projects.insert(name, id);
                }
                cap_known_t3_projects(
                    &mut state.known_projects,
                    Some(&preferred_keys),
                    MAX_KNOWN_T3_PROJECTS,
                );
            }

            if state.known_projects == before_legacy
                && state.known_projects_by_host == before_by_host
            {
                return Ok(state);
            }

            state.updated_at = Some(self.clock.now());
            self.save_desk_state_unlocked(&state)?;
            Ok(state)
        })
    }

    /// Backwards-compatible alias for [`Self::upsert_known_projects`].
    pub fn upsert_known_t3_projects<I, K, V>(&self, projects: I) -> Result<DeskState, CopilotError>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        self.upsert_known_projects(projects)
    }

    /// Backwards-compatible alias for [`Self::upsert_known_projects_for_host`].
    pub fn upsert_known_t3_projects_for_host<I, K, V>(
        &self,
        host: &str,
        projects: I,
    ) -> Result<DeskState, CopilotError>
    where
        I: IntoIterator<Item = (K, V)>,
        K: AsRef<str>,
        V: AsRef<str>,
    {
        self.upsert_known_projects_for_host(host, projects)
    }

    /// Clear transient pointers (`last_host`, `last_window`, `last_pr`, `last_file`)
    /// while preserving `active_threads`, `recent_actions`, `preferred_model`,
    /// and `known_t3_projects`.
    pub fn clear_transient_pointers(&self) -> Result<DeskState, CopilotError> {
        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;

            state.last_host = None;
            state.last_window = None;
            state.last_pr = None;
            state.last_file = None;
            state.updated_at = Some(self.clock.now());

            self.save_desk_state_unlocked(&state)?;
            Ok(state)
        })
    }

    fn load_desk_state_unlocked(&self) -> Result<DeskState, CopilotError> {
        match fs::read_to_string(&self.config.desk_state_path) {
            Ok(raw) => serde_json::from_str(&raw).map_err(|err| {
                CopilotError::Memory(format!(
                    "parse desk_state {}: {err}",
                    self.config.desk_state_path.display()
                ))
            }),
            Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(DeskState::default()),
            Err(err) => Err(CopilotError::Memory(format!(
                "read desk_state {}: {err}",
                self.config.desk_state_path.display()
            ))),
        }
    }

    fn save_desk_state_unlocked(&self, state: &DeskState) -> Result<(), CopilotError> {
        let bytes = serde_json::to_vec_pretty(state)
            .map_err(|err| CopilotError::Memory(format!("serialize desk_state: {err}")))?;
        atomic_write_private(&self.config.desk_state_path, &bytes)
    }

    // -----------------------------------------------------------------------
    // Tier 4: SQLite FTS5 Episodic History
    // -----------------------------------------------------------------------

    /// Insert a completed episodic record into `history.db` (lazily creating
    /// the database, WAL mode, `0600` permissions, and FTS5 tables/triggers).
    pub fn record_episode(&self, record: &EpisodicRecord) -> Result<(), CopilotError> {
        let summary = record.summary.trim();
        if summary.is_empty() {
            return Err(CopilotError::InvalidInput(
                "episodic record summary must not be empty".into(),
            ));
        }
        let raw_host = record.host.trim();
        if raw_host.is_empty() {
            return Err(CopilotError::InvalidInput(
                "episodic record host must not be empty".into(),
            ));
        }
        let host = self.config.normalize_host(raw_host);
        let uid = record
            .uid
            .as_deref()
            .and_then(non_empty_trimmed)
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());

        let app = record.app.as_deref().and_then(non_empty_trimmed);
        let thread_id = record.thread_id.as_deref().and_then(non_empty_trimmed);
        let pr_url = record.pr_url.as_deref().and_then(non_empty_trimmed);
        let board_id = record.board_id.as_deref().and_then(non_empty_trimmed);
        let timestamp = format_utc_sortable(record.timestamp);
        let synced: i64 = i64::from(record.hub_seq.is_some());

        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        let conn = self.ensure_db_open(&mut guard)?;

        conn.execute(
            "INSERT INTO episodes (uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq, synced)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![
                uid,
                timestamp,
                app,
                host,
                summary,
                thread_id,
                pr_url,
                board_id,
                record.hub_seq,
                synced
            ],
        )?;

        tighten_sqlite_permissions(&self.config.history_db_path);
        Ok(())
    }

    /// Search episodic history via FTS5 `bm25` ranking with safe query
    /// sanitization and optional case-insensitive `app` and `host` filters.
    pub fn search_episodes(
        &self,
        query: &str,
        app: Option<&str>,
        host: Option<&str>,
        limit: usize,
    ) -> Result<Vec<MemorySearchHit>, CopilotError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let Some(fts_query) = sanitize_fts5_query(query) else {
            return Ok(Vec::new());
        };

        let app_filter = app.and_then(non_empty_trimmed);
        let host_filter = host.and_then(non_empty_trimmed);

        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;

        // Do not create an empty database file on disk during a read-only search.
        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(Vec::new());
        }

        let conn = self.ensure_db_open(&mut guard)?;
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);

        let mut stmt = conn.prepare_cached(
            "SELECT
                 e.id,
                 e.uid,
                 e.timestamp,
                 e.app,
                 e.host,
                 e.summary,
                 e.thread_id,
                 e.pr_url,
                 e.board_id,
                 e.hub_seq,
                 bm25(episodes_fts) AS rank
             FROM episodes_fts
             JOIN episodes AS e ON e.id = episodes_fts.rowid
             WHERE episodes_fts MATCH ?1
               AND (?2 IS NULL OR LOWER(e.app) = LOWER(?2))
               AND (?3 IS NULL OR LOWER(e.host) = LOWER(?3))
             ORDER BY rank ASC, e.timestamp DESC, e.id DESC
             LIMIT ?4",
        )?;

        let rows = stmt.query_map(
            params![fts_query, app_filter, host_filter, limit_i64],
            |row| {
                let id: i64 = row.get(0)?;
                let uid: Option<String> = row.get(1)?;
                let ts_raw: String = row.get(2)?;
                let app: Option<String> = row.get(3)?;
                let host: String = row.get(4)?;
                let summary: String = row.get(5)?;
                let thread_id: Option<String> = row.get(6)?;
                let pr_url: Option<String> = row.get(7)?;
                let board_id: Option<String> = row.get(8)?;
                let hub_seq: Option<i64> = row.get(9)?;
                let rank: f64 = row.get(10)?;
                Ok((
                    id, uid, ts_raw, app, host, summary, thread_id, pr_url, board_id, hub_seq, rank,
                ))
            },
        )?;

        let mut hits = Vec::new();
        for row in rows {
            let (id, uid, ts_raw, app, host, summary, thread_id, pr_url, board_id, hub_seq, rank) =
                row?;
            let timestamp = DateTime::parse_from_rfc3339(&ts_raw)
                .map(|dt| dt.with_timezone(&Utc))
                .map_err(|err| {
                    CopilotError::Memory(format!(
                        "invalid episode timestamp {ts_raw:?} for row {id}: {err}"
                    ))
                })?;
            hits.push(MemorySearchHit {
                record: EpisodicRecord {
                    id,
                    uid,
                    timestamp,
                    app,
                    host,
                    summary,
                    thread_id,
                    pr_url,
                    board_id,
                    hub_seq,
                },
                rank,
            });
        }

        Ok(hits)
    }

    /// Return recent episodic records cleanly ordered oldest-to-newest.
    ///
    /// - When `since_id` is `None`, returns up to the last `limit` rows in
    ///   ascending `id` order.
    /// - When `since_id` is `Some(id)`, returns up to `limit` rows with
    ///   `row.id > id` in ascending `id` order.
    /// - Returns an empty `Vec` without touching disk if `limit == 0` or
    ///   `history.db` does not exist yet.
    pub fn recent_episodes(
        &self,
        since_id: Option<i64>,
        limit: usize,
    ) -> Result<Vec<EpisodicRecord>, CopilotError> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;

        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(Vec::new());
        }

        let conn = self.ensure_db_open(&mut guard)?;
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);

        struct RawEpisodeRow {
            id: i64,
            uid: Option<String>,
            ts_raw: String,
            app: Option<String>,
            host: String,
            summary: String,
            thread_id: Option<String>,
            pr_url: Option<String>,
            board_id: Option<String>,
            hub_seq: Option<i64>,
        }

        let map_row = |row: &rusqlite::Row<'_>| -> rusqlite::Result<RawEpisodeRow> {
            Ok(RawEpisodeRow {
                id: row.get(0)?,
                uid: row.get(1)?,
                ts_raw: row.get(2)?,
                app: row.get(3)?,
                host: row.get(4)?,
                summary: row.get(5)?,
                thread_id: row.get(6)?,
                pr_url: row.get(7)?,
                board_id: row.get(8)?,
                hub_seq: row.get(9)?,
            })
        };

        let raw_rows: Vec<RawEpisodeRow> = if let Some(after_id) = since_id {
            let mut stmt = conn.prepare_cached(
                "SELECT id, uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq
                 FROM episodes
                 WHERE id > ?1
                 ORDER BY id ASC
                 LIMIT ?2",
            )?;
            let mapped = stmt.query_map(params![after_id, limit_i64], map_row)?;
            mapped.collect::<Result<Vec<_>, _>>()?
        } else {
            let mut stmt = conn.prepare_cached(
                "SELECT id, uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq
                 FROM (
                     SELECT id, uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq
                     FROM episodes
                     ORDER BY id DESC
                     LIMIT ?1
                 )
                 ORDER BY id ASC",
            )?;
            let mapped = stmt.query_map(params![limit_i64], map_row)?;
            mapped.collect::<Result<Vec<_>, _>>()?
        };

        let mut out = Vec::with_capacity(raw_rows.len());
        for row in raw_rows {
            let timestamp = DateTime::parse_from_rfc3339(&row.ts_raw)
                .map(|dt| dt.with_timezone(&Utc))
                .map_err(|err| {
                    CopilotError::Memory(format!(
                        "invalid episode timestamp {:?} for row {}: {err}",
                        row.ts_raw, row.id
                    ))
                })?;
            out.push(EpisodicRecord {
                id: row.id,
                uid: row.uid,
                timestamp,
                app: row.app,
                host: row.host,
                summary: row.summary,
                thread_id: row.thread_id,
                pr_url: row.pr_url,
                board_id: row.board_id,
                hub_seq: row.hub_seq,
            });
        }

        Ok(out)
    }

    /// Return up to `limit` most recent episodic records in reverse
    /// chronological order (`timestamp DESC, id DESC`) with optional
    /// case-insensitive `app` and `host` filters.
    ///
    /// Returns an empty `Vec` without creating an empty DB file on disk if
    /// `limit == 0` or `history.db` does not exist yet.
    pub fn list_recent_episodes(
        &self,
        app: Option<&str>,
        host: Option<&str>,
        limit: usize,
    ) -> Result<Vec<EpisodicRecord>, CopilotError> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let app_filter = app.and_then(non_empty_trimmed);
        let host_filter = host.and_then(non_empty_trimmed);

        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;

        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(Vec::new());
        }

        let conn = self.ensure_db_open(&mut guard)?;
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);

        let mut stmt = conn.prepare_cached(
            "SELECT id, uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq
             FROM episodes
             WHERE (?1 IS NULL OR LOWER(app) = LOWER(?1))
               AND (?2 IS NULL OR LOWER(host) = LOWER(?2))
             ORDER BY timestamp DESC, id DESC
             LIMIT ?3",
        )?;

        let rows = stmt.query_map(params![app_filter, host_filter, limit_i64], |row| {
            let id: i64 = row.get(0)?;
            let uid: Option<String> = row.get(1)?;
            let ts_raw: String = row.get(2)?;
            let app: Option<String> = row.get(3)?;
            let host: String = row.get(4)?;
            let summary: String = row.get(5)?;
            let thread_id: Option<String> = row.get(6)?;
            let pr_url: Option<String> = row.get(7)?;
            let board_id: Option<String> = row.get(8)?;
            let hub_seq: Option<i64> = row.get(9)?;
            Ok((
                id, uid, ts_raw, app, host, summary, thread_id, pr_url, board_id, hub_seq,
            ))
        })?;

        let mut out = Vec::new();
        for row in rows {
            let (id, uid, ts_raw, app, host, summary, thread_id, pr_url, board_id, hub_seq) = row?;
            let timestamp = DateTime::parse_from_rfc3339(&ts_raw)
                .map(|dt| dt.with_timezone(&Utc))
                .map_err(|err| {
                    CopilotError::Memory(format!(
                        "invalid episode timestamp {ts_raw:?} for row {id}: {err}"
                    ))
                })?;
            out.push(EpisodicRecord {
                id,
                uid,
                timestamp,
                app,
                host,
                summary,
                thread_id,
                pr_url,
                board_id,
                hub_seq,
            });
        }

        Ok(out)
    }

    /// Persist a structured background event into `history.db` (`events` table)
    /// so incoming status updates remain inspectable later without appearing in
    /// the user's HUD chat transcript.
    pub fn record_event(&self, event: &BackgroundEventRecord) -> Result<i64, CopilotError> {
        let kind = event.kind.trim();
        if kind.is_empty() {
            return Err(CopilotError::InvalidInput(
                "background event kind must not be empty".into(),
            ));
        }
        let source = event.source.trim();
        if source.is_empty() {
            return Err(CopilotError::InvalidInput(
                "background event source must not be empty".into(),
            ));
        }
        let title = event.title.trim();
        let summary = event.summary.trim();
        if summary.is_empty() {
            return Err(CopilotError::InvalidInput(
                "background event summary must not be empty".into(),
            ));
        }

        let thread_id = event.thread_id.as_deref().and_then(non_empty_trimmed);
        let host = event
            .host
            .as_deref()
            .and_then(non_empty_trimmed)
            .map(|h| self.config.normalize_host(&h));
        let project = event.project.as_deref().and_then(non_empty_trimmed);
        let topic = event.topic.as_deref().and_then(non_empty_trimmed);
        let previous_status = event.previous_status.as_deref().and_then(non_empty_trimmed);
        let status = event.status.as_deref().and_then(non_empty_trimmed);
        let payload_json = event.payload_json.as_deref().and_then(non_empty_trimmed);
        let timestamp = format_utc_sortable(event.timestamp);
        let uid = event
            .uid
            .as_deref()
            .and_then(non_empty_trimmed)
            .unwrap_or_else(|| uuid::Uuid::new_v4().to_string());
        let synced: i64 = i64::from(event.hub_seq.is_some());

        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        let conn = self.ensure_db_open(&mut guard)?;

        conn.execute(
            "INSERT INTO events (
                 uid, timestamp, kind, source, thread_id, host, project, topic,
                 previous_status, status, title, summary, payload_json, hub_seq, synced
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15)",
            params![
                uid,
                timestamp,
                kind,
                source,
                thread_id,
                host,
                project,
                topic,
                previous_status,
                status,
                title,
                summary,
                payload_json,
                event.hub_seq,
                synced
            ],
        )?;
        let id = conn.last_insert_rowid();

        tighten_sqlite_permissions(&self.config.history_db_path);
        Ok(id)
    }

    /// List recently persisted background events from `history.db` (`events`
    /// table) in reverse chronological order with optional `kind` and
    /// `thread_id` filters. Never creates an empty DB file on disk.
    pub fn list_recent_events(
        &self,
        kind: Option<&str>,
        thread_id: Option<&str>,
        limit: usize,
    ) -> Result<Vec<BackgroundEventRecord>, CopilotError> {
        if limit == 0 {
            return Ok(Vec::new());
        }

        let kind_filter = kind.and_then(non_empty_trimmed);
        let thread_filter = thread_id.and_then(non_empty_trimmed);

        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;

        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(Vec::new());
        }

        let conn = self.ensure_db_open(&mut guard)?;
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);

        let mut stmt = conn.prepare_cached(
            "SELECT
                 id,
                 uid,
                 timestamp,
                 kind,
                 source,
                 thread_id,
                 host,
                 project,
                 topic,
                 previous_status,
                 status,
                 title,
                 summary,
                 payload_json,
                 hub_seq
             FROM events
             WHERE (?1 IS NULL OR LOWER(kind) = LOWER(?1))
               AND (?2 IS NULL OR thread_id = ?2)
             ORDER BY timestamp DESC, id DESC
             LIMIT ?3",
        )?;

        let rows = stmt.query_map(params![kind_filter, thread_filter, limit_i64], |row| {
            let id: i64 = row.get(0)?;
            let uid: Option<String> = row.get(1)?;
            let ts_raw: String = row.get(2)?;
            let kind: String = row.get(3)?;
            let source: String = row.get(4)?;
            let thread_id: Option<String> = row.get(5)?;
            let host: Option<String> = row.get(6)?;
            let project: Option<String> = row.get(7)?;
            let topic: Option<String> = row.get(8)?;
            let previous_status: Option<String> = row.get(9)?;
            let status: Option<String> = row.get(10)?;
            let title: String = row.get(11)?;
            let summary: String = row.get(12)?;
            let payload_json: Option<String> = row.get(13)?;
            let hub_seq: Option<i64> = row.get(14)?;
            Ok((
                id,
                uid,
                ts_raw,
                kind,
                source,
                thread_id,
                host,
                project,
                topic,
                previous_status,
                status,
                title,
                summary,
                payload_json,
                hub_seq,
            ))
        })?;

        let mut out = Vec::new();
        for row in rows {
            let (
                id,
                uid,
                ts_raw,
                kind,
                source,
                thread_id,
                host,
                project,
                topic,
                previous_status,
                status,
                title,
                summary,
                payload_json,
                hub_seq,
            ) = row?;
            let timestamp = DateTime::parse_from_rfc3339(&ts_raw)
                .map(|dt| dt.with_timezone(&Utc))
                .map_err(|err| {
                    CopilotError::Memory(format!(
                        "invalid event timestamp {ts_raw:?} for row {id}: {err}"
                    ))
                })?;
            out.push(BackgroundEventRecord {
                id,
                uid,
                timestamp,
                kind,
                source,
                thread_id,
                host,
                project,
                topic,
                previous_status,
                status,
                title,
                summary,
                payload_json,
                hub_seq,
            });
        }

        Ok(out)
    }

    // -----------------------------------------------------------------------
    // Tier 4c: Daemon-backed Reminders (`history.db::reminders`)
    // -----------------------------------------------------------------------

    /// Persist a new daemon-backed reminder in `history.db::reminders`.
    pub fn add_reminder(&self, input: ReminderInput) -> Result<ReminderRecord, CopilotError> {
        let title = collapse_to_one_line(input.title.trim());
        let message = input.message.trim().to_string();
        if title.is_empty() && message.is_empty() {
            return Err(CopilotError::InvalidInput(
                "reminder requires a non-empty title or message".into(),
            ));
        }
        let title = if title.is_empty() {
            "Reminder".to_string()
        } else {
            title
        };
        let message = if message.is_empty() {
            title.clone()
        } else {
            message
        };
        let wake_prompt = input.wake_prompt.as_deref().and_then(non_empty_trimmed);
        let origin_host = self
            .config
            .canonical_host_alias()
            .map(ToString::to_string)
            .unwrap_or_else(|| self.config.normalize_host(&self.config.default_host));
        let target_host = match input.target_host.as_deref() {
            Some(raw) => {
                let validated = crate::types::validate_target_host(raw)?;
                if validated.eq_ignore_ascii_case("local") {
                    origin_host.clone()
                } else {
                    validated
                }
            }
            None => crate::types::DEFAULT_REMINDER_TARGET_HOST.to_string(),
        };
        let uid = uuid::Uuid::new_v4().to_string();
        let created_at = self.clock.now();
        let created_str = format_utc_sortable(created_at);
        let fire_str = format_utc_sortable(input.fire_at);

        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        let conn = self.ensure_db_open(&mut guard)?;

        conn.execute(
            "INSERT INTO reminders (
                 uid, created_at, fire_at, title, message, wake_prompt, status,
                 origin_host, target_host, synced, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, 'pending', ?7, ?8, 0, ?9)",
            params![
                uid,
                created_str,
                fire_str,
                title,
                message,
                wake_prompt,
                origin_host,
                target_host,
                created_str
            ],
        )?;
        let id = conn.last_insert_rowid();
        tighten_sqlite_permissions(&self.config.history_db_path);

        Ok(ReminderRecord {
            id,
            uid: Some(uid),
            created_at,
            fire_at: input.fire_at,
            title,
            message,
            wake_prompt,
            status: ReminderStatus::Pending,
            fired_at: None,
            origin_host: Some(origin_host),
            target_host: Some(target_host),
            hub_seq: None,
        })
    }

    /// List reminders ordered by `fire_at ASC`. When `include_completed` is `false`,
    /// returns only `pending` reminders. Never creates an empty DB file on disk.
    pub fn list_reminders(
        &self,
        include_completed: bool,
        limit: usize,
    ) -> Result<Vec<ReminderRecord>, CopilotError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(Vec::new());
        }
        let conn = self.ensure_db_open(&mut guard)?;
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        let sql = if include_completed {
            "SELECT id, uid, created_at, fire_at, title, message, wake_prompt, status, fired_at,
                    origin_host, target_host, hub_seq
             FROM reminders
             ORDER BY CASE status WHEN 'pending' THEN 0 ELSE 1 END ASC, fire_at ASC, id ASC
             LIMIT ?1"
        } else {
            "SELECT id, uid, created_at, fire_at, title, message, wake_prompt, status, fired_at,
                    origin_host, target_host, hub_seq
             FROM reminders
             WHERE status = 'pending'
             ORDER BY fire_at ASC, id ASC
             LIMIT ?1"
        };
        let mut stmt = conn.prepare_cached(sql)?;
        let rows = stmt.query_map(params![limit_i64], parse_reminder_row)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(decode_reminder_row(row?)?);
        }
        Ok(out)
    }

    /// Cancel a pending reminder by ID. Returns `Ok(None)` if no pending reminder matches.
    pub fn cancel_reminder(&self, id: i64) -> Result<Option<ReminderRecord>, CopilotError> {
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(None);
        }
        let conn = self.ensure_db_open(&mut guard)?;
        let now_str = format_utc_sortable(self.clock.now());
        let changed = conn.execute(
            "UPDATE reminders SET status = 'cancelled', synced = 0, updated_at = ?2
             WHERE id = ?1 AND status = 'pending'",
            params![id, now_str],
        )?;
        if changed == 0 {
            return Ok(None);
        }
        let mut stmt = conn.prepare_cached(
            "SELECT id, uid, created_at, fire_at, title, message, wake_prompt, status, fired_at,
                    origin_host, target_host, hub_seq
             FROM reminders WHERE id = ?1",
        )?;
        let raw = stmt.query_row(params![id], parse_reminder_row)?;
        tighten_sqlite_permissions(&self.config.history_db_path);
        Ok(Some(decode_reminder_row(raw)?))
    }

    /// Return the earliest `fire_at` among pending reminders without creating an empty DB.
    pub fn next_pending_reminder_at(&self) -> Result<Option<DateTime<Utc>>, CopilotError> {
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(None);
        }
        let conn = self.ensure_db_open(&mut guard)?;
        let mut stmt = conn.prepare_cached(
            "SELECT fire_at FROM reminders WHERE status = 'pending' ORDER BY fire_at ASC, id ASC LIMIT 1",
        )?;
        let mut rows = stmt.query([])?;
        if let Some(row) = rows.next()? {
            let ts_raw: String = row.get(0)?;
            let ts = DateTime::parse_from_rfc3339(&ts_raw)
                .map(|dt| dt.with_timezone(&Utc))
                .map_err(|err| {
                    CopilotError::Memory(format!("invalid reminder fire_at {ts_raw:?}: {err}"))
                })?;
            Ok(Some(ts))
        } else {
            Ok(None)
        }
    }

    /// Atomically claim all pending reminders whose `fire_at <= now`, marking them
    /// `fired` inside an immediate SQLite transaction so no reminder ever double-fires.
    pub fn claim_due_reminders(
        &self,
        now: DateTime<Utc>,
    ) -> Result<Vec<ReminderRecord>, CopilotError> {
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(Vec::new());
        }
        let conn = self.ensure_db_open_mut(&mut guard)?;
        let now_str = format_utc_sortable(now);

        let tx = conn.transaction_with_behavior(TransactionBehavior::Immediate)?;
        let raw_rows: Vec<RawReminderRow> = {
            let mut stmt = tx.prepare_cached(
                "SELECT id, uid, created_at, fire_at, title, message, wake_prompt, status, fired_at,
                        origin_host, target_host, hub_seq
                 FROM reminders
                 WHERE status = 'pending' AND fire_at <= ?1
                 ORDER BY fire_at ASC, id ASC",
            )?;
            stmt.query_map(params![&now_str], parse_reminder_row)?
                .collect::<Result<Vec<_>, _>>()?
        };

        let mut claimed = Vec::with_capacity(raw_rows.len());
        for raw in raw_rows {
            let mut rec = decode_reminder_row(raw)?;
            tx.execute(
                "UPDATE reminders SET status = 'fired', fired_at = ?1, updated_at = ?1
                 WHERE id = ?2 AND status = 'pending'",
                params![&now_str, rec.id],
            )?;
            rec.status = ReminderStatus::Fired;
            rec.fired_at = Some(now);
            claimed.push(rec);
        }
        tx.commit()?;
        if !claimed.is_empty() {
            tighten_sqlite_permissions(&self.config.history_db_path);
        }
        Ok(claimed)
    }

    // -----------------------------------------------------------------------
    // Tier 4d: Fleet Hub Mirror, Outbox & Cross-Host Delta Queries
    // -----------------------------------------------------------------------

    /// Read a key from local `history.db::sync_meta` without creating an empty DB.
    pub fn get_sync_meta(&self, key: &str) -> Result<Option<String>, CopilotError> {
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(None);
        }
        let conn = self.ensure_db_open(&mut guard)?;
        let mut stmt = conn.prepare_cached("SELECT value FROM sync_meta WHERE key = ?1")?;
        let mut rows = stmt.query(params![key])?;
        if let Some(row) = rows.next()? {
            Ok(Some(row.get(0)?))
        } else {
            Ok(None)
        }
    }

    /// Persist a key/value entry in `history.db::sync_meta`.
    pub fn set_sync_meta(&self, key: &str, value: &str) -> Result<(), CopilotError> {
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        let conn = self.ensure_db_open(&mut guard)?;
        conn.execute(
            "INSERT INTO sync_meta (key, value) VALUES (?1, ?2)
             ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            params![key, value],
        )?;
        tighten_sqlite_permissions(&self.config.history_db_path);
        Ok(())
    }

    /// Return the highest Hub sequence applied locally (`0` if never synced).
    pub fn last_hub_seq(&self) -> Result<i64, CopilotError> {
        if let Some(raw) = self.get_sync_meta("last_hub_seq")?
            && let Ok(seq) = raw.trim().parse::<i64>()
        {
            return Ok(seq);
        }
        Ok(self.load_desk_state()?.last_hub_seq.unwrap_or(0))
    }

    /// Record the highest Hub sequence applied locally into `sync_meta` and `desk_state.json`.
    pub fn set_last_hub_seq(&self, seq: i64) -> Result<(), CopilotError> {
        self.set_sync_meta("last_hub_seq", &seq.to_string())?;
        self.with_desk_state_write_lock(|| {
            let mut state = self.load_desk_state_unlocked()?;
            if state.last_hub_seq != Some(seq) {
                state.last_hub_seq = Some(seq);
                state.updated_at = Some(self.clock.now());
                self.save_desk_state_unlocked(&state)?;
            }
            Ok(())
        })
    }

    /// Return unsynced local episodes queued in the outbox (`synced = 0`), oldest first.
    pub fn unsynced_episodes(&self, limit: usize) -> Result<Vec<EpisodicRecord>, CopilotError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(Vec::new());
        }
        let conn = self.ensure_db_open(&mut guard)?;
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        let mut stmt = conn.prepare_cached(
            "SELECT id, uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq
             FROM episodes
             WHERE synced = 0
             ORDER BY id ASC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit_i64], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Option<String>>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, Option<String>>(6)?,
                row.get::<_, Option<String>>(7)?,
                row.get::<_, Option<String>>(8)?,
                row.get::<_, Option<i64>>(9)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, mut uid, ts_raw, app, host, summary, thread_id, pr_url, board_id, hub_seq) =
                row?;
            if uid.as_deref().is_none_or(|s| s.trim().is_empty()) {
                let generated = uuid::Uuid::new_v4().to_string();
                let _ = conn.execute(
                    "UPDATE episodes SET uid = ?1 WHERE id = ?2",
                    params![&generated, id],
                );
                uid = Some(generated);
            }
            let timestamp = DateTime::parse_from_rfc3339(&ts_raw)
                .map(|dt| dt.with_timezone(&Utc))
                .map_err(|err| {
                    CopilotError::Memory(format!(
                        "invalid episode timestamp {ts_raw:?} for row {id}: {err}"
                    ))
                })?;
            out.push(EpisodicRecord {
                id,
                uid,
                timestamp,
                app,
                host: self.config.normalize_host(&host),
                summary,
                thread_id,
                pr_url,
                board_id,
                hub_seq,
            });
        }
        Ok(out)
    }

    /// Mark episodes synced by `uid` and store their assigned `hub_seq`.
    pub fn mark_episodes_synced(&self, acked: &[(String, i64)]) -> Result<(), CopilotError> {
        if acked.is_empty() {
            return Ok(());
        }
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        let conn = self.ensure_db_open_mut(&mut guard)?;
        let tx = conn.transaction()?;
        {
            let mut stmt =
                tx.prepare_cached("UPDATE episodes SET synced = 1, hub_seq = ?2 WHERE uid = ?1")?;
            for (uid, seq) in acked {
                stmt.execute(params![uid, seq])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Return unsynced local background events queued in the outbox (`synced = 0`), oldest first.
    pub fn unsynced_events(
        &self,
        limit: usize,
    ) -> Result<Vec<BackgroundEventRecord>, CopilotError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(Vec::new());
        }
        let conn = self.ensure_db_open(&mut guard)?;
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        let mut stmt = conn.prepare_cached(
            "SELECT id, uid, timestamp, kind, source, thread_id, host, project, topic,
                    previous_status, status, title, summary, payload_json, hub_seq
             FROM events
             WHERE synced = 0
             ORDER BY id ASC
             LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit_i64], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, Option<String>>(5)?,
                row.get::<_, Option<String>>(6)?,
                row.get::<_, Option<String>>(7)?,
                row.get::<_, Option<String>>(8)?,
                row.get::<_, Option<String>>(9)?,
                row.get::<_, Option<String>>(10)?,
                row.get::<_, String>(11)?,
                row.get::<_, String>(12)?,
                row.get::<_, Option<String>>(13)?,
                row.get::<_, Option<i64>>(14)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (
                id,
                mut uid,
                ts_raw,
                kind,
                source,
                thread_id,
                host,
                project,
                topic,
                previous_status,
                status,
                title,
                summary,
                payload_json,
                hub_seq,
            ) = row?;
            if uid.as_deref().is_none_or(|s| s.trim().is_empty()) {
                let generated = uuid::Uuid::new_v4().to_string();
                let _ = conn.execute(
                    "UPDATE events SET uid = ?1 WHERE id = ?2",
                    params![&generated, id],
                );
                uid = Some(generated);
            }
            let timestamp = DateTime::parse_from_rfc3339(&ts_raw)
                .map(|dt| dt.with_timezone(&Utc))
                .map_err(|err| {
                    CopilotError::Memory(format!(
                        "invalid event timestamp {ts_raw:?} for row {id}: {err}"
                    ))
                })?;
            out.push(BackgroundEventRecord {
                id,
                uid,
                timestamp,
                kind,
                source,
                thread_id,
                host: host.map(|h| self.config.normalize_host(&h)),
                project,
                topic,
                previous_status,
                status,
                title,
                summary,
                payload_json,
                hub_seq,
            });
        }
        Ok(out)
    }

    /// Mark events synced by `uid` and store their assigned `hub_seq`.
    pub fn mark_events_synced(&self, acked: &[(String, i64)]) -> Result<(), CopilotError> {
        if acked.is_empty() {
            return Ok(());
        }
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        let conn = self.ensure_db_open_mut(&mut guard)?;
        let tx = conn.transaction()?;
        {
            let mut stmt =
                tx.prepare_cached("UPDATE events SET synced = 1, hub_seq = ?2 WHERE uid = ?1")?;
            for (uid, seq) in acked {
                stmt.execute(params![uid, seq])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Return unsynced local reminders queued in the outbox (`synced = 0`), oldest first.
    pub fn unsynced_reminders(&self, limit: usize) -> Result<Vec<ReminderRecord>, CopilotError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(Vec::new());
        }
        let conn = self.ensure_db_open(&mut guard)?;
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        let mut stmt = conn.prepare_cached(
            "SELECT id, uid, created_at, fire_at, title, message, wake_prompt, status, fired_at,
                    origin_host, target_host, hub_seq
             FROM reminders
             WHERE synced = 0
             ORDER BY id ASC
             LIMIT ?1",
        )?;
        let raw_rows: Vec<RawReminderRow> = stmt
            .query_map(params![limit_i64], parse_reminder_row)?
            .collect::<Result<Vec<_>, _>>()?;
        let mut out = Vec::with_capacity(raw_rows.len());
        for raw in raw_rows {
            let mut rec = decode_reminder_row(raw)?;
            if rec.uid.as_deref().is_none_or(|s| s.trim().is_empty()) {
                let generated = uuid::Uuid::new_v4().to_string();
                let _ = conn.execute(
                    "UPDATE reminders SET uid = ?1 WHERE id = ?2",
                    params![&generated, rec.id],
                );
                rec.uid = Some(generated);
            }
            if rec.origin_host.is_none() {
                rec.origin_host = Some(self.config.normalize_host(&self.config.default_host));
            }
            if rec.target_host.is_none() {
                rec.target_host = Some(crate::types::DEFAULT_REMINDER_TARGET_HOST.to_string());
            }
            out.push(rec);
        }
        Ok(out)
    }

    /// Mark reminders synced by `uid` and store their assigned `hub_seq`.
    pub fn mark_reminders_synced(&self, acked: &[(String, i64)]) -> Result<(), CopilotError> {
        if acked.is_empty() {
            return Ok(());
        }
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        let conn = self.ensure_db_open_mut(&mut guard)?;
        let tx = conn.transaction()?;
        {
            let mut stmt =
                tx.prepare_cached("UPDATE reminders SET synced = 1, hub_seq = ?2 WHERE uid = ?1")?;
            for (uid, seq) in acked {
                stmt.execute(params![uid, seq])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    /// Count total unsynced outbox items (episodes + events + reminders) without creating an empty DB.
    pub fn count_unsynced_outbox(&self) -> Result<usize, CopilotError> {
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(0);
        }
        let conn = self.ensure_db_open(&mut guard)?;
        let total: i64 = conn.query_row(
            "SELECT
                (SELECT COUNT(*) FROM episodes WHERE synced = 0) +
                (SELECT COUNT(*) FROM events WHERE synced = 0) +
                (SELECT COUNT(*) FROM reminders WHERE synced = 0)",
            [],
            |row| row.get(0),
        )?;
        Ok(usize::try_from(total.max(0)).unwrap_or(0))
    }

    /// Idempotently upsert a Hub-replicated episode into local `history.db` (also updates FTS5).
    pub fn upsert_synced_episode(&self, record: &EpisodicRecord) -> Result<(), CopilotError> {
        let uid = record
            .uid
            .as_deref()
            .and_then(non_empty_trimmed)
            .ok_or_else(|| CopilotError::InvalidInput("synced episode requires uid".into()))?;
        let summary = record.summary.trim();
        if summary.is_empty() {
            return Ok(());
        }
        let host = record.host.trim();
        let timestamp = format_utc_sortable(record.timestamp);
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        let conn = self.ensure_db_open(&mut guard)?;
        conn.execute(
            "INSERT INTO episodes (uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq, synced)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, 1)
             ON CONFLICT(uid) DO UPDATE SET
                 hub_seq = COALESCE(excluded.hub_seq, episodes.hub_seq),
                 synced = 1",
            params![
                uid,
                timestamp,
                record.app,
                host,
                summary,
                record.thread_id,
                record.pr_url,
                record.board_id,
                record.hub_seq,
            ],
        )?;
        tighten_sqlite_permissions(&self.config.history_db_path);
        Ok(())
    }

    /// Idempotently upsert a Hub-replicated background event into local `history.db`.
    pub fn upsert_synced_event(&self, event: &BackgroundEventRecord) -> Result<(), CopilotError> {
        let uid = event
            .uid
            .as_deref()
            .and_then(non_empty_trimmed)
            .ok_or_else(|| CopilotError::InvalidInput("synced event requires uid".into()))?;
        let timestamp = format_utc_sortable(event.timestamp);
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        let conn = self.ensure_db_open(&mut guard)?;
        conn.execute(
            "INSERT INTO events (
                 uid, timestamp, kind, source, thread_id, host, project, topic,
                 previous_status, status, title, summary, payload_json, hub_seq, synced
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, 1)
             ON CONFLICT(uid) DO UPDATE SET
                 hub_seq = COALESCE(excluded.hub_seq, events.hub_seq),
                 synced = 1",
            params![
                uid,
                timestamp,
                event.kind,
                event.source,
                event.thread_id,
                event.host,
                event.project,
                event.topic,
                event.previous_status,
                event.status,
                event.title,
                event.summary,
                event.payload_json,
                event.hub_seq,
            ],
        )?;
        tighten_sqlite_permissions(&self.config.history_db_path);
        Ok(())
    }

    /// Idempotently upsert a Hub-replicated reminder into local `history.db`.
    pub fn upsert_synced_reminder(&self, reminder: &ReminderRecord) -> Result<(), CopilotError> {
        let uid = reminder
            .uid
            .as_deref()
            .and_then(non_empty_trimmed)
            .ok_or_else(|| CopilotError::InvalidInput("synced reminder requires uid".into()))?;
        let created_str = format_utc_sortable(reminder.created_at);
        let fire_str = format_utc_sortable(reminder.fire_at);
        let fired_str = reminder.fired_at.map(format_utc_sortable);
        let updated_str = format_utc_sortable(self.clock.now());
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        let conn = self.ensure_db_open(&mut guard)?;
        conn.execute(
            "INSERT INTO reminders (
                 uid, created_at, fire_at, title, message, wake_prompt, status, fired_at,
                 origin_host, target_host, hub_seq, synced, updated_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, 1, ?12)
             ON CONFLICT(uid) DO UPDATE SET
                 status = excluded.status,
                 fired_at = COALESCE(excluded.fired_at, reminders.fired_at),
                 target_host = COALESCE(excluded.target_host, reminders.target_host),
                 hub_seq = COALESCE(excluded.hub_seq, reminders.hub_seq),
                 synced = 1,
                 updated_at = excluded.updated_at",
            params![
                uid,
                created_str,
                fire_str,
                reminder.title,
                reminder.message,
                reminder.wake_prompt,
                reminder.status.as_str(),
                fired_str,
                reminder.origin_host,
                reminder.target_host,
                reminder.hub_seq,
                updated_str,
            ],
        )?;
        tighten_sqlite_permissions(&self.config.history_db_path);
        Ok(())
    }

    /// Query recent cross-host episodes from the local FTS5 mirror (`0 ms` network cost),
    /// optionally restricted to `hub_seq > since_hub_seq` and excluding `exclude_host`.
    /// Returned oldest-to-newest for clean prompt injection.
    pub fn recent_cross_host_episodes(
        &self,
        since_hub_seq: Option<i64>,
        exclude_host: Option<&str>,
        limit: usize,
    ) -> Result<Vec<EpisodicRecord>, CopilotError> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        if guard.is_none()
            && self.config.history_db_path != Path::new(":memory:")
            && !self.config.history_db_path.exists()
        {
            return Ok(Vec::new());
        }
        let conn = self.ensure_db_open(&mut guard)?;
        let limit_i64 = i64::try_from(limit).unwrap_or(i64::MAX);
        let exclude = exclude_host.and_then(non_empty_trimmed);

        let mut stmt = conn.prepare_cached(
            "SELECT id, uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq
             FROM (
                 SELECT id, uid, timestamp, app, host, summary, thread_id, pr_url, board_id, hub_seq
                 FROM episodes
                 WHERE (?1 IS NULL OR (hub_seq IS NOT NULL AND hub_seq > ?1))
                   AND (?2 IS NULL OR LOWER(host) != LOWER(?2))
                 ORDER BY timestamp DESC, id DESC
                 LIMIT ?3
             )
             ORDER BY timestamp ASC, id ASC",
        )?;

        let rows = stmt.query_map(params![since_hub_seq, exclude, limit_i64], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, Option<String>>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, Option<String>>(3)?,
                row.get::<_, String>(4)?,
                row.get::<_, String>(5)?,
                row.get::<_, Option<String>>(6)?,
                row.get::<_, Option<String>>(7)?,
                row.get::<_, Option<String>>(8)?,
                row.get::<_, Option<i64>>(9)?,
            ))
        })?;
        let mut out = Vec::new();
        for row in rows {
            let (id, uid, ts_raw, app, host, summary, thread_id, pr_url, board_id, hub_seq) = row?;
            let timestamp = DateTime::parse_from_rfc3339(&ts_raw)
                .map(|dt| dt.with_timezone(&Utc))
                .map_err(|err| {
                    CopilotError::Memory(format!(
                        "invalid episode timestamp {ts_raw:?} for row {id}: {err}"
                    ))
                })?;
            out.push(EpisodicRecord {
                id,
                uid,
                timestamp,
                app,
                host,
                summary,
                thread_id,
                pr_url,
                board_id,
                hub_seq,
            });
        }
        Ok(out)
    }

    /// Run a passive SQLite WAL checkpoint (`PRAGMA wal_checkpoint(PASSIVE)`)
    /// on `history.db`.
    ///
    /// Returns `Ok(())` without touching disk if `history.db` does not exist
    /// yet or is configured as `:memory:`.
    pub fn checkpoint_wal(&self) -> Result<(), CopilotError> {
        if self.config.history_db_path == Path::new(":memory:") {
            return Ok(());
        }
        let mut guard = self
            .db
            .lock()
            .map_err(|_| CopilotError::Memory("history db lock poisoned".into()))?;
        if guard.is_none() && !self.config.history_db_path.exists() {
            return Ok(());
        }
        let conn = self.ensure_db_open(&mut guard)?;
        let (busy, log_frames, checkpointed): (i64, i64, i64) =
            conn.query_row("PRAGMA wal_checkpoint(PASSIVE)", [], |row| {
                Ok((row.get(0)?, row.get(1)?, row.get(2)?))
            })?;
        tracing::debug!(
            busy,
            log_frames,
            checkpointed,
            db = %self.config.history_db_path.display(),
            "completed passive SQLite WAL checkpoint"
        );
        tighten_sqlite_permissions(&self.config.history_db_path);
        Ok(())
    }

    fn ensure_db_open<'a>(
        &self,
        slot: &'a mut Option<Connection>,
    ) -> Result<&'a Connection, CopilotError> {
        if slot.is_none() {
            let conn = open_and_init_history_db(&self.config.history_db_path)?;
            *slot = Some(conn);
        }
        slot.as_ref()
            .ok_or_else(|| CopilotError::Memory("failed to initialize history db".into()))
    }

    fn ensure_db_open_mut<'a>(
        &self,
        slot: &'a mut Option<Connection>,
    ) -> Result<&'a mut Connection, CopilotError> {
        if slot.is_none() {
            let conn = open_and_init_history_db(&self.config.history_db_path)?;
            *slot = Some(conn);
        }
        slot.as_mut()
            .ok_or_else(|| CopilotError::Memory("failed to initialize history db".into()))
    }

    // -----------------------------------------------------------------------
    // Unified loader (NEVER dumps SQLite history!)
    // -----------------------------------------------------------------------

    /// Load `profile.md`, strictly matching lazy playbooks, and `DeskState`.
    ///
    /// Episodic history (`history.db`) is intentionally excluded from
    /// [`MemoryBundle`] and only queried on demand via [`Self::search_episodes`].
    pub fn load_bundle(
        &self,
        focused_app: Option<&str>,
        focused_bundle_id: Option<&str>,
        prompt: &str,
    ) -> Result<MemoryBundle, CopilotError> {
        let profile = self.load_profile()?;
        let playbooks = self.load_matching_playbooks(focused_app, focused_bundle_id, prompt)?;
        let desk_state = self.load_desk_state()?;
        Ok(MemoryBundle {
            profile,
            playbooks,
            desk_state,
        })
    }
}

// ---------------------------------------------------------------------------
// Profile validation, deduplication, and unified diff helpers
// ---------------------------------------------------------------------------

fn validate_profile_rule(rule: &str) -> Result<String, CopilotError> {
    if rule.chars().any(is_forbidden_rule_char) {
        return Err(CopilotError::InvalidInput(
            "profile rule must not contain control or bidirectional characters".into(),
        ));
    }

    let trimmed = rule.trim();
    let stripped = if trimmed == "-" || trimmed == "*" {
        ""
    } else {
        trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .map_or(trimmed, str::trim)
    };

    if stripped.is_empty() {
        return Err(CopilotError::InvalidInput(
            "profile rule must not be empty".into(),
        ));
    }
    Ok(stripped.to_string())
}

fn is_forbidden_rule_char(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{061C}'
                | '\u{200E}'..='\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
        )
}

fn profile_contains_rule(profile: &str, normalized_rule: &str) -> bool {
    let needle = normalized_rule.to_lowercase();
    profile.lines().any(|line| {
        let trimmed = line.trim();
        let body = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .map_or(trimmed, str::trim);
        body.to_lowercase() == needle
    })
}

fn profile_size_warning(size_bytes: usize) -> Option<String> {
    if size_bytes > PROFILE_SIZE_WARNING_BYTES {
        Some(format!(
            "profile.md is {size_bytes} bytes (exceeds {PROFILE_SIZE_WARNING_BYTES}-byte recommended limit); move app-specific rules into lazy playbooks"
        ))
    } else {
        None
    }
}

/// Generate a compact unified diff between `before` and `after` (append-focused
/// with up to 3 lines of leading and trailing context).
fn unified_diff(label: &str, before: &str, after: &str) -> String {
    if before == after {
        return String::new();
    }

    let old_lines: Vec<&str> = before.lines().collect();
    let new_lines: Vec<&str> = after.lines().collect();

    let mut prefix = 0;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut suffix = 0;
    while suffix < old_lines.len().saturating_sub(prefix)
        && suffix < new_lines.len().saturating_sub(prefix)
        && old_lines[old_lines.len() - 1 - suffix] == new_lines[new_lines.len() - 1 - suffix]
    {
        suffix += 1;
    }

    let ctx_before = prefix.saturating_sub(3);
    let old_change_end = old_lines.len() - suffix;
    let new_change_end = new_lines.len() - suffix;
    let ctx_after_count = suffix.min(3);

    let old_count = (old_change_end - ctx_before) + ctx_after_count;
    let new_count = (new_change_end - ctx_before) + ctx_after_count;
    let old_start = if old_count == 0 {
        ctx_before
    } else {
        ctx_before + 1
    };
    let new_start = if new_count == 0 {
        ctx_before
    } else {
        ctx_before + 1
    };

    let mut out = String::new();
    out.push_str(&format!("--- a/{label}\n"));
    out.push_str(&format!("+++ b/{label}\n"));
    out.push_str(&format!(
        "@@ -{old_start},{old_count} +{new_start},{new_count} @@\n"
    ));

    for line in &old_lines[ctx_before..prefix] {
        out.push(' ');
        out.push_str(line);
        out.push('\n');
    }
    for line in &old_lines[prefix..old_change_end] {
        out.push('-');
        out.push_str(line);
        out.push('\n');
    }
    for line in &new_lines[prefix..new_change_end] {
        out.push('+');
        out.push_str(line);
        out.push('\n');
    }
    for line in &old_lines[old_change_end..old_change_end + ctx_after_count] {
        out.push(' ');
        out.push_str(line);
        out.push('\n');
    }

    out
}

// ---------------------------------------------------------------------------
// Playbook slug validation, front-matter parsing, and matching helpers
// ---------------------------------------------------------------------------

fn validate_playbook_slug(slug: &str) -> Result<(), CopilotError> {
    if slug.is_empty() || slug.len() > MAX_SLUG_LEN {
        return Err(CopilotError::InvalidInput(format!(
            "playbook slug must be 1..={MAX_SLUG_LEN} ASCII characters"
        )));
    }
    if slug.starts_with('.') || slug.ends_with('.') || slug.contains("..") {
        return Err(CopilotError::InvalidInput(format!(
            "invalid playbook slug {slug:?}: leading/trailing dots and '..' are not allowed"
        )));
    }
    if !slug
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        || !slug.chars().any(|c| c.is_ascii_alphanumeric())
    {
        return Err(CopilotError::InvalidInput(format!(
            "invalid playbook slug {slug:?}: must contain only [a-zA-Z0-9._-] with at least one alphanumeric character"
        )));
    }
    Ok(())
}

fn normalize_name(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut prev_sep = true;
    for ch in input.chars() {
        if ch.is_alphanumeric() {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_sep = false;
        } else if !prev_sep {
            out.push('-');
            prev_sep = true;
        }
    }
    if out.ends_with('-') {
        out.pop();
    }
    out
}

fn slug_matches_app(slug: &str, app_name: &str) -> bool {
    let norm_app = normalize_name(app_name);
    if norm_app.is_empty() {
        return false;
    }
    let norm_slug = normalize_name(slug);
    if norm_slug == norm_app {
        return true;
    }
    // Also match e.g. `VisualStudioCode` against `Visual Studio Code`, while
    // avoiding dotted bundle IDs like `com.apple.Safari` matching `Safari`.
    if !slug.contains('.') {
        let compact_slug: String = slug
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        let compact_app: String = app_name
            .chars()
            .filter(|c| c.is_alphanumeric())
            .flat_map(char::to_lowercase)
            .collect();
        if !compact_slug.is_empty() && compact_slug == compact_app {
            return true;
        }
    }
    false
}

fn slug_matches_prompt(slug: &str, prompt_lower: &str) -> bool {
    if prompt_lower.trim().is_empty() {
        return false;
    }
    let slug_lower = slug.to_lowercase();
    if contains_with_boundaries(prompt_lower, &slug_lower) {
        return true;
    }
    // For multi-word non-bundle slugs like `pr-triage` or `pr_triage`, also
    // match the space-separated phrase `"pr triage"` on word boundaries.
    if !slug_lower.contains('.') && slug_lower.contains(['-', '_']) {
        let spaced = slug_lower.replace(['-', '_'], " ");
        let collapsed = collapse_spaces(&spaced);
        if !collapsed.is_empty() && contains_with_boundaries(prompt_lower, &collapsed) {
            return true;
        }
    }
    false
}

fn match_front_matter_triggers(
    path: &Path,
    focused_app: Option<&str>,
    focused_bundle_id: Option<&str>,
    prompt_lower: &str,
) -> Result<Option<String>, CopilotError> {
    let triggers = read_front_matter_triggers(path)?;
    if triggers.is_empty() {
        return Ok(None);
    }

    for trigger in triggers {
        if let Some(bundle_id) = focused_bundle_id
            && trigger.eq_ignore_ascii_case(bundle_id)
        {
            return Ok(Some(trigger));
        }
        if let Some(app_name) = focused_app {
            let norm_app = normalize_name(app_name);
            if trigger.eq_ignore_ascii_case(app_name)
                || (!norm_app.is_empty() && normalize_name(&trigger) == norm_app)
            {
                return Ok(Some(trigger));
            }
        }
        let trigger_lower = trigger.to_lowercase();
        if !prompt_lower.trim().is_empty() && contains_with_boundaries(prompt_lower, &trigger_lower)
        {
            return Ok(Some(trigger));
        }
    }
    Ok(None)
}

/// Read only the YAML front-matter header (strictly bounded to
/// [`MAX_FRONT_MATTER_SCAN_BYTES`]) and extract any `triggers:` entries
/// without loading the playbook body.
fn read_front_matter_triggers(path: &Path) -> Result<Vec<String>, CopilotError> {
    let mut file = match fs::File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(CopilotError::Memory(format!(
                "open playbook {}: {err}",
                path.display()
            )));
        }
    };

    // Fast path: check first 4 bytes before reading up to MAX_FRONT_MATTER_SCAN_BYTES.
    let mut probe = [0u8; 4];
    let probe_len = file.read(&mut probe).map_err(|err| {
        CopilotError::Memory(format!("read playbook header {}: {err}", path.display()))
    })?;
    if probe_len < 3 || &probe[..3] != b"---" {
        return Ok(Vec::new());
    }

    let mut raw = Vec::with_capacity(probe_len + 256);
    raw.extend_from_slice(&probe[..probe_len]);
    let remaining = MAX_FRONT_MATTER_SCAN_BYTES.saturating_sub(probe_len) as u64;
    file.take(remaining).read_to_end(&mut raw).map_err(|err| {
        CopilotError::Memory(format!("read playbook header {}: {err}", path.display()))
    })?;

    let header_text = String::from_utf8_lossy(&raw);
    let mut lines = header_text.lines();
    let Some(first_line) = lines.next() else {
        return Ok(Vec::new());
    };
    if first_line.trim() != "---" {
        return Ok(Vec::new());
    }

    let mut triggers = Vec::new();
    let mut in_triggers_list = false;

    for line in lines {
        let trimmed = line.trim();
        if trimmed == "---" || trimmed == "..." {
            break;
        }
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if let Some(rest) = strip_ascii_prefix_ignore_case(trimmed, "triggers:") {
            let value = strip_yaml_inline_comment(rest).trim();
            if value.is_empty() {
                in_triggers_list = true;
            } else {
                in_triggers_list = false;
                parse_inline_triggers(value, &mut triggers);
            }
            continue;
        }

        if in_triggers_list {
            if let Some(item) = trimmed.strip_prefix('-') {
                let item = strip_yaml_inline_comment(item);
                if let Some(cleaned) = clean_trigger_value(item) {
                    triggers.push(cleaned);
                }
            } else {
                in_triggers_list = false;
            }
        }
    }

    Ok(triggers)
}

fn strip_yaml_inline_comment(raw: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    let mut prev_ws = true;
    for (idx, ch) in raw.char_indices() {
        match ch {
            '\'' if !in_double => {
                in_single = !in_single;
                prev_ws = false;
            }
            '"' if !in_single => {
                in_double = !in_double;
                prev_ws = false;
            }
            '#' if !in_single && !in_double && prev_ws => {
                return &raw[..idx];
            }
            _ => {
                prev_ws = ch.is_whitespace();
            }
        }
    }
    raw
}

fn strip_ascii_prefix_ignore_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    let head = s.get(..prefix.len())?;
    if head.eq_ignore_ascii_case(prefix) {
        Some(&s[prefix.len()..])
    } else {
        None
    }
}

fn parse_inline_triggers(raw: &str, out: &mut Vec<String>) {
    let inner = raw
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(raw);

    let mut in_single = false;
    let mut in_double = false;
    let mut start = 0;

    for (idx, ch) in inner.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            ',' if !in_single && !in_double => {
                if let Some(cleaned) = clean_trigger_value(&inner[start..idx]) {
                    out.push(cleaned);
                }
                start = idx + 1;
            }
            _ => {}
        }
    }
    if let Some(cleaned) = clean_trigger_value(&inner[start..]) {
        out.push(cleaned);
    }
}

fn clean_trigger_value(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .or_else(|| {
            trimmed
                .strip_prefix('\'')
                .and_then(|s| s.strip_suffix('\''))
        })
        .unwrap_or(trimmed)
        .trim();
    if unquoted.is_empty() {
        None
    } else {
        Some(unquoted.to_string())
    }
}

/// Case-sensitive boundary-aware match (caller passes lowercased strings).
fn contains_with_boundaries(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let first_alnum = needle.chars().next().is_some_and(char::is_alphanumeric);
    let last_alnum = needle.chars().last().is_some_and(char::is_alphanumeric);

    let mut search_from = 0;
    while let Some(rel) = haystack[search_from..].find(needle) {
        let start = search_from + rel;
        let end = start + needle.len();

        let start_ok = !first_alnum
            || start == 0
            || haystack[..start]
                .chars()
                .next_back()
                .is_none_or(|c| !c.is_alphanumeric());
        let end_ok = !last_alnum
            || end == haystack.len()
            || haystack[end..]
                .chars()
                .next()
                .is_none_or(|c| !c.is_alphanumeric());

        if start_ok && end_ok {
            return true;
        }
        // Advance by one UTF-8 character so overlapping occurrences are checked.
        let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
        search_from = start + step;
    }
    false
}

fn truncate_utf8_to_budget(content: &str, max_bytes: usize) -> String {
    if content.len() <= max_bytes {
        return content.to_string();
    }
    const SUFFIX: &str = "\n...[truncated]\n";
    if max_bytes <= SUFFIX.len() {
        let mut end = max_bytes;
        while end > 0 && !content.is_char_boundary(end) {
            end -= 1;
        }
        return content[..end].to_string();
    }
    let mut end = max_bytes - SUFFIX.len();
    while end > 0 && !content.is_char_boundary(end) {
        end -= 1;
    }
    let mut out = String::with_capacity(end + SUFFIX.len());
    out.push_str(&content[..end]);
    out.push_str(SUFFIX);
    out
}

// ---------------------------------------------------------------------------
// DeskState helpers
// ---------------------------------------------------------------------------

fn desk_state_lock_path(desk_state_path: &Path) -> PathBuf {
    let mut name = desk_state_path
        .file_name()
        .map(OsString::from)
        .unwrap_or_else(|| OsString::from("desk_state.json"));
    name.push(".lock");
    desk_state_path.with_file_name(name)
}

/// Returns `true` if `thread_id` identifies an ephemeral child subagent
/// (`thread:subagent:*`) that should never be tracked in `DeskState::active_threads`.
#[must_use]
pub fn is_subagent_thread_id(thread_id: &str) -> bool {
    thread_id
        .trim()
        .to_ascii_lowercase()
        .starts_with("thread:subagent:")
}

/// Returns `true` if a tracked T3 thread status represents a terminal state
/// eligible for automatic retention pruning (unlike `blocked`/`needs_input` or
/// transient `waiting`).
#[must_use]
pub fn is_terminal_thread_status(status: &str) -> bool {
    matches!(
        status.trim().to_ascii_lowercase().as_str(),
        "done"
            | "completed"
            | "complete"
            | "finished"
            | "idle"
            | "failed"
            | "error"
            | "errored"
            | "cancelled"
            | "canceled"
            | "interrupted"
            | "stopped"
            | "unreachable"
    )
}

/// Prune ephemeral subagent threads, expired non-pinned terminal/stale-waiting
/// threads, and excess entries from `DeskState::active_threads`.
///
/// 1. Removes all `thread:subagent:*` entries.
/// 2. Preserves all `pinned == true` threads regardless of age/status.
/// 3. Removes non-pinned terminal entries (`completed`, `done`, `idle`, `failed`,
///    `error`, `cancelled`, `stopped`, `unreachable`, etc.) older than
///    [`TERMINAL_THREAD_RETENTION_SECS`] (10 minutes) relative to `now`.
/// 4. Removes non-pinned transient `"waiting"` entries unchanged for at least
///    [`WAITING_THREAD_STALE_TTL_SECS`] (24 hours) relative to `now`.
/// 5. Caps the list to [`MAX_ACTIVE_THREADS`] (8), preferring pinned threads,
///    then active non-terminal non-archived threads, then newest `updated_at` first.
pub fn prune_stale_active_threads(threads: &mut Vec<TrackedThread>, now: DateTime<Utc>) {
    let retention =
        chrono::Duration::seconds(i64::try_from(TERMINAL_THREAD_RETENTION_SECS).unwrap_or(600));
    let waiting_ttl =
        chrono::Duration::seconds(i64::try_from(WAITING_THREAD_STALE_TTL_SECS).unwrap_or(86_400));
    threads.retain(|t| {
        if is_subagent_thread_id(&t.thread_id) {
            return false;
        }
        if t.pinned {
            return true;
        }
        if is_terminal_thread_status(&t.status)
            && now.signed_duration_since(t.updated_at) >= retention
        {
            return false;
        }
        if is_waiting_thread_status(&t.status)
            && now.signed_duration_since(t.updated_at) >= waiting_ttl
        {
            return false;
        }
        true
    });

    if threads.len() > MAX_ACTIVE_THREADS {
        threads.sort_by(|a, b| {
            let a_term = is_terminal_thread_status(&a.status);
            let b_term = is_terminal_thread_status(&b.status);
            b.pinned
                .cmp(&a.pinned)
                .then_with(|| a.archived.cmp(&b.archived))
                .then_with(|| a_term.cmp(&b_term))
                .then_with(|| b.updated_at.cmp(&a.updated_at))
                .then_with(|| a.thread_id.cmp(&b.thread_id))
        });
        threads.truncate(MAX_ACTIVE_THREADS);
    }
}

/// Returns `true` when `path` points to internal MCP schemas
/// (`~/.gemini/antigravity-cli/mcp/*`), offloaded step outputs
/// (`steps/*/output.txt`), or Copilot state/DB internals (`desk_state.json`,
/// `history.db*`) that should not pollute `DeskState::recent_files`.
#[must_use]
pub fn is_excluded_recent_file_path(path: &str, _memory_dir: &Path) -> bool {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return true;
    }

    let normalized = trimmed.replace('\\', "/");
    let lower = normalized.to_ascii_lowercase();
    if lower.contains("/.gemini/antigravity-cli/mcp/")
        || lower.contains("/antigravity-cli/mcp/")
        || lower.ends_with("/.gemini/antigravity-cli/mcp")
    {
        return true;
    }

    let segments: Vec<&str> = lower.split('/').filter(|s| !s.is_empty()).collect();
    if segments
        .windows(3)
        .any(|w| w[0] == "steps" && !w[1].is_empty() && w[2] == "output.txt")
    {
        return true;
    }

    if let Some(last) = segments.last().copied()
        && matches!(
            last,
            "desk_state.json" | "history.db" | "history.db-wal" | "history.db-shm"
        )
    {
        return true;
    }

    false
}

fn cap_recent_files(files: &mut Vec<String>, memory_dir: &Path) {
    let mut seen: HashSet<String> = HashSet::with_capacity(files.len());
    files.retain(|entry| {
        !is_excluded_recent_file_path(entry, memory_dir) && seen.insert(entry.clone())
    });
    if files.len() > MAX_RECENT_FILES {
        files.truncate(MAX_RECENT_FILES);
    }
}

fn cap_action_log(actions: &mut Vec<ActionLogEntry>, max_len: usize) {
    if max_len == 0 {
        actions.clear();
    } else if actions.len() > max_len {
        let excess = actions.len() - max_len;
        actions.drain(0..excess);
    }
}

fn cap_known_t3_projects(
    projects: &mut BTreeMap<String, String>,
    preferred: Option<&HashSet<String>>,
    max_len: usize,
) {
    if max_len == 0 {
        projects.clear();
        return;
    }
    if projects.len() <= max_len {
        return;
    }
    if let Some(keep) = preferred {
        let mut excess = projects.len() - max_len;
        let evict_keys: Vec<String> = projects
            .keys()
            .filter(|k| !keep.contains(*k))
            .take(excess)
            .cloned()
            .collect();
        for key in evict_keys {
            projects.remove(&key);
            excess = excess.saturating_sub(1);
            if excess == 0 {
                break;
            }
        }
    }
    while projects.len() > max_len {
        let _ = projects.pop_last();
    }
}

fn collapse_to_one_line(input: &str) -> String {
    let single = input.replace(['\r', '\n'], " ");
    collapse_spaces(&single)
}

fn collapse_spaces(input: &str) -> String {
    input.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn normalize_synced_file_for_host(raw: &str, local_alias: &str) -> String {
    let trimmed = raw.trim();
    if let Some((prefix, rest)) = trimmed.split_once(':')
        && prefix.eq_ignore_ascii_case(local_alias)
        && (rest.starts_with('/') || rest.starts_with('~'))
    {
        return rest.to_string();
    }
    trimmed.to_string()
}

fn non_empty_trimmed(input: &str) -> Option<String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

// ---------------------------------------------------------------------------
// SQLite FTS5 helpers
// ---------------------------------------------------------------------------

type RawReminderRow = (
    i64,
    Option<String>,
    String,
    String,
    String,
    String,
    Option<String>,
    String,
    Option<String>,
    Option<String>,
    Option<String>,
    Option<i64>,
);

fn parse_reminder_row(row: &rusqlite::Row<'_>) -> rusqlite::Result<RawReminderRow> {
    Ok((
        row.get(0)?,
        row.get(1)?,
        row.get(2)?,
        row.get(3)?,
        row.get(4)?,
        row.get(5)?,
        row.get(6)?,
        row.get(7)?,
        row.get(8)?,
        row.get(9)?,
        row.get(10)?,
        row.get(11)?,
    ))
}

fn decode_reminder_row(raw: RawReminderRow) -> Result<ReminderRecord, CopilotError> {
    let (
        id,
        uid,
        created_raw,
        fire_raw,
        title,
        message,
        wake_prompt,
        status_raw,
        fired_raw,
        origin_host,
        target_host,
        hub_seq,
    ) = raw;
    let created_at = DateTime::parse_from_rfc3339(&created_raw)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|err| {
            CopilotError::Memory(format!(
                "invalid reminder created_at {created_raw:?}: {err}"
            ))
        })?;
    let fire_at = DateTime::parse_from_rfc3339(&fire_raw)
        .map(|dt| dt.with_timezone(&Utc))
        .map_err(|err| {
            CopilotError::Memory(format!("invalid reminder fire_at {fire_raw:?}: {err}"))
        })?;
    let fired_at = match fired_raw {
        Some(raw_ts) => Some(
            DateTime::parse_from_rfc3339(&raw_ts)
                .map(|dt| dt.with_timezone(&Utc))
                .map_err(|err| {
                    CopilotError::Memory(format!("invalid reminder fired_at {raw_ts:?}: {err}"))
                })?,
        ),
        None => None,
    };
    let status = ReminderStatus::parse(&status_raw)?;
    Ok(ReminderRecord {
        id,
        uid,
        created_at,
        fire_at,
        title,
        message,
        wake_prompt,
        status,
        fired_at,
        origin_host,
        target_host,
        hub_seq,
    })
}

fn format_utc_sortable(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(SecondsFormat::Nanos, true)
}

/// Convert arbitrary user text into a safe FTS5 `MATCH` expression.
///
/// Extracts alphanumeric tokens (keeping Unicode combining marks attached to
/// preceding characters so NFD-decomposed words like macOS `"re\u{0301}sume\u{0301}"`
/// stay a single token for SQLite's `unicode61` tokenizer), double-quotes each
/// token so reserved words (`AND`, `OR`, `NOT`, `NEAR`) and punctuation
/// (`foo-bar`, `PR #37`, `C++`, quotes) never trigger FTS5 syntax errors, and
/// returns `None` when no searchable tokens remain.
pub(crate) fn sanitize_fts5_query(query: &str) -> Option<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();

    for ch in query.chars() {
        if ch.is_alphanumeric() || (!current.is_empty() && is_unicode_combining_mark(ch)) {
            current.push(ch);
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
            if tokens.len() >= MAX_SEARCH_TOKENS {
                break;
            }
        }
    }
    if !current.is_empty() && tokens.len() < MAX_SEARCH_TOKENS {
        tokens.push(current);
    }

    if tokens.is_empty() {
        return None;
    }

    let quoted: Vec<String> = tokens
        .into_iter()
        .map(|tok| format!("\"{}\"", tok.replace('"', "\"\"")))
        .collect();
    Some(quoted.join(" "))
}

fn is_unicode_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

fn open_and_init_history_db(path: &Path) -> Result<Connection, CopilotError> {
    let is_memory = path == Path::new(":memory:");
    if !is_memory {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            create_dir_all_private(parent)?;
        }
        precreate_private_file_if_missing(path)?;
    }

    let conn = Connection::open(path)?;
    conn.pragma_update(None, "busy_timeout", 5_000_i64)?;
    if !is_memory {
        conn.pragma_update(None, "journal_mode", "WAL")?;
        conn.pragma_update(None, "synchronous", "NORMAL")?;
    }

    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS episodes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            app TEXT,
            host TEXT NOT NULL,
            summary TEXT NOT NULL,
            thread_id TEXT,
            pr_url TEXT,
            board_id TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_episodes_app ON episodes(app);
        CREATE INDEX IF NOT EXISTS idx_episodes_host ON episodes(host);
        CREATE INDEX IF NOT EXISTS idx_episodes_timestamp ON episodes(timestamp);

        CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
            summary,
            app,
            host,
            thread_id,
            pr_url,
            board_id,
            content='episodes',
            content_rowid='id',
            tokenize='unicode61'
        );

        CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
            INSERT INTO episodes_fts(rowid, summary, app, host, thread_id, pr_url, board_id)
            VALUES (new.id, new.summary, new.app, new.host, new.thread_id, new.pr_url, new.board_id);
        END;

        CREATE TRIGGER IF NOT EXISTS episodes_ad AFTER DELETE ON episodes BEGIN
            INSERT INTO episodes_fts(episodes_fts, rowid, summary, app, host, thread_id, pr_url, board_id)
            VALUES ('delete', old.id, old.summary, old.app, old.host, old.thread_id, old.pr_url, old.board_id);
        END;

        CREATE TRIGGER IF NOT EXISTS episodes_au AFTER UPDATE ON episodes BEGIN
            INSERT INTO episodes_fts(episodes_fts, rowid, summary, app, host, thread_id, pr_url, board_id)
            VALUES ('delete', old.id, old.summary, old.app, old.host, old.thread_id, old.pr_url, old.board_id);
            INSERT INTO episodes_fts(rowid, summary, app, host, thread_id, pr_url, board_id)
            VALUES (new.id, new.summary, new.app, new.host, new.thread_id, new.pr_url, new.board_id);
        END;

        CREATE TABLE IF NOT EXISTS events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            kind TEXT NOT NULL,
            source TEXT NOT NULL,
            thread_id TEXT,
            host TEXT,
            project TEXT,
            topic TEXT,
            previous_status TEXT,
            status TEXT,
            title TEXT NOT NULL,
            summary TEXT NOT NULL,
            payload_json TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_events_timestamp ON events(timestamp);
        CREATE INDEX IF NOT EXISTS idx_events_kind ON events(kind);
        CREATE INDEX IF NOT EXISTS idx_events_thread_id ON events(thread_id);

        CREATE TABLE IF NOT EXISTS reminders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            uid TEXT,
            created_at TEXT NOT NULL,
            fire_at TEXT NOT NULL,
            title TEXT NOT NULL,
            message TEXT NOT NULL,
            wake_prompt TEXT,
            status TEXT NOT NULL DEFAULT 'pending',
            fired_at TEXT,
            origin_host TEXT,
            target_host TEXT,
            hub_seq INTEGER,
            synced INTEGER NOT NULL DEFAULT 0,
            updated_at TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_reminders_status_fire_at ON reminders(status, fire_at);

        CREATE TABLE IF NOT EXISTS sync_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );",
    )?;

    // Idempotent schema migrations for existing `history.db` files created prior to fleet sync.
    ensure_sqlite_column(&conn, "episodes", "uid", "TEXT")?;
    ensure_sqlite_column(&conn, "episodes", "hub_seq", "INTEGER")?;
    ensure_sqlite_column(&conn, "episodes", "synced", "INTEGER NOT NULL DEFAULT 0")?;

    ensure_sqlite_column(&conn, "events", "uid", "TEXT")?;
    ensure_sqlite_column(&conn, "events", "hub_seq", "INTEGER")?;
    ensure_sqlite_column(&conn, "events", "synced", "INTEGER NOT NULL DEFAULT 0")?;

    ensure_sqlite_column(&conn, "reminders", "uid", "TEXT")?;
    ensure_sqlite_column(&conn, "reminders", "origin_host", "TEXT")?;
    ensure_sqlite_column(&conn, "reminders", "target_host", "TEXT")?;
    ensure_sqlite_column(&conn, "reminders", "hub_seq", "INTEGER")?;
    ensure_sqlite_column(&conn, "reminders", "synced", "INTEGER NOT NULL DEFAULT 0")?;
    ensure_sqlite_column(&conn, "reminders", "updated_at", "TEXT")?;

    conn.execute_batch(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_episodes_uid ON episodes(uid);
         CREATE INDEX IF NOT EXISTS idx_episodes_hub_seq ON episodes(hub_seq);
         CREATE UNIQUE INDEX IF NOT EXISTS idx_events_uid ON events(uid);
         CREATE INDEX IF NOT EXISTS idx_events_hub_seq ON events(hub_seq);
         CREATE UNIQUE INDEX IF NOT EXISTS idx_reminders_uid ON reminders(uid);
         CREATE INDEX IF NOT EXISTS idx_reminders_hub_seq ON reminders(hub_seq);",
    )?;

    if !is_memory {
        tighten_sqlite_permissions(path);
    }

    Ok(conn)
}

fn ensure_sqlite_column(
    conn: &Connection,
    table: &str,
    column: &str,
    col_def: &str,
) -> Result<(), CopilotError> {
    let mut stmt = conn.prepare(&format!("PRAGMA table_info({table})"))?;
    let existing: Vec<String> = stmt
        .query_map([], |row| row.get::<_, String>(1))?
        .collect::<Result<Vec<_>, _>>()?;
    if !existing.iter().any(|c| c.eq_ignore_ascii_case(column)) {
        conn.execute(
            &format!("ALTER TABLE {table} ADD COLUMN {column} {col_def}"),
            [],
        )?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Private atomic file I/O helpers
// ---------------------------------------------------------------------------

fn create_dir_all_private(dir: &Path) -> Result<(), CopilotError> {
    if dir.exists() {
        return Ok(());
    }
    // Collect missing directory components so we only set 0700 on directories we create.
    let mut to_create = Vec::new();
    let mut cur = dir;
    while !cur.exists() {
        to_create.push(cur.to_path_buf());
        match cur.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => cur = parent,
            _ => break,
        }
    }
    to_create.reverse();

    for path in to_create {
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            let mut builder = fs::DirBuilder::new();
            builder.mode(0o700);
            match builder.create(&path) {
                Ok(()) => {}
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
                Err(err) => {
                    return Err(CopilotError::Memory(format!(
                        "create directory {}: {err}",
                        path.display()
                    )));
                }
            }
        }
        #[cfg(not(unix))]
        {
            match fs::create_dir(&path) {
                Ok(()) => {}
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {}
                Err(err) => {
                    return Err(CopilotError::Memory(format!(
                        "create directory {}: {err}",
                        path.display()
                    )));
                }
            }
        }
    }
    Ok(())
}

fn precreate_private_file_if_missing(path: &Path) -> Result<(), CopilotError> {
    if path.exists() {
        return Ok(());
    }
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    match opts.open(path) {
        Ok(file) => {
            set_file_mode_0600(&file)?;
            Ok(())
        }
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(err) => Err(CopilotError::Memory(format!(
            "create private file {}: {err}",
            path.display()
        ))),
    }
}

/// Atomically create `path` with `0600` permissions ONLY if it does not already
/// exist, avoiding overwriting a file created concurrently by another process.
fn atomic_create_if_missing_private(path: &Path, bytes: &[u8]) -> Result<(), CopilotError> {
    if path.exists() {
        return Ok(());
    }
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent {
        create_dir_all_private(dir)?;
    }

    let tmp_path = write_private_temp_file(path, bytes)?;
    let link_res = fs::hard_link(&tmp_path, path);
    let _ = fs::remove_file(&tmp_path);

    match link_res {
        Ok(()) => Ok(()),
        Err(err) if err.kind() == io::ErrorKind::AlreadyExists => Ok(()),
        Err(err)
            if matches!(
                err.kind(),
                io::ErrorKind::Unsupported | io::ErrorKind::PermissionDenied
            ) =>
        {
            // Fallback for filesystems that disallow hard links: still atomic no-clobber.
            let mut opts = OpenOptions::new();
            opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                opts.mode(0o600);
            }
            match opts.open(path) {
                Ok(mut file) => {
                    set_file_mode_0600(&file)?;
                    file.write_all(bytes).map_err(|io_err| {
                        CopilotError::Memory(format!("write {}: {io_err}", path.display()))
                    })?;
                    file.sync_all().map_err(|io_err| {
                        CopilotError::Memory(format!("sync {}: {io_err}", path.display()))
                    })?;
                    Ok(())
                }
                Err(open_err) if open_err.kind() == io::ErrorKind::AlreadyExists => Ok(()),
                Err(open_err) => Err(CopilotError::Memory(format!(
                    "create {}: {open_err}",
                    path.display()
                ))),
            }
        }
        Err(err) => Err(CopilotError::Memory(format!(
            "link {}: {err}",
            path.display()
        ))),
    }
}

fn atomic_write_private(path: &Path, bytes: &[u8]) -> Result<(), CopilotError> {
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
    if let Some(dir) = parent {
        create_dir_all_private(dir)?;
    }

    let tmp_path = write_private_temp_file(path, bytes)?;
    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(CopilotError::Memory(format!(
            "rename {} -> {}: {err}",
            tmp_path.display(),
            path.display()
        )));
    }
    Ok(())
}

fn write_private_temp_file(target_path: &Path, bytes: &[u8]) -> Result<PathBuf, CopilotError> {
    let parent = target_path.parent().filter(|p| !p.as_os_str().is_empty());
    let file_name = target_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("copilot");
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{file_name}.{}.{seq}.tmp", std::process::id());
    let tmp_path = match parent {
        Some(dir) => dir.join(tmp_name),
        None => PathBuf::from(tmp_name),
    };

    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }

    let mut file = opts.open(&tmp_path).map_err(|err| {
        CopilotError::Memory(format!("create temp file {}: {err}", tmp_path.display()))
    })?;

    if let Err(err) = set_file_mode_0600(&file)
        .and_then(|()| {
            file.write_all(bytes).map_err(|io_err| {
                CopilotError::Memory(format!("write temp file {}: {io_err}", tmp_path.display()))
            })
        })
        .and_then(|()| {
            file.sync_all().map_err(|io_err| {
                CopilotError::Memory(format!("sync temp file {}: {io_err}", tmp_path.display()))
            })
        })
    {
        drop(file);
        let _ = fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(tmp_path)
}

#[cfg(unix)]
fn set_file_mode_0600(file: &fs::File) -> Result<(), CopilotError> {
    use std::os::unix::fs::PermissionsExt;
    file.set_permissions(fs::Permissions::from_mode(0o600))
        .map_err(|err| CopilotError::Memory(format!("chmod 0600 temp file: {err}")))
}

#[cfg(not(unix))]
fn set_file_mode_0600(_file: &fs::File) -> Result<(), CopilotError> {
    Ok(())
}

fn tighten_sqlite_permissions(db_path: &Path) {
    if db_path == Path::new(":memory:") {
        return;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let perms = fs::Permissions::from_mode(0o600);
        let _ = fs::set_permissions(db_path, perms.clone());
        for suffix in ["-wal", "-shm"] {
            let mut sidecar = OsString::from(db_path.as_os_str());
            sidecar.push(suffix);
            let sidecar_path = PathBuf::from(sidecar);
            if sidecar_path.exists() {
                let _ = fs::set_permissions(sidecar_path, perms.clone());
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = db_path;
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use chrono::{Duration, TimeZone, Utc};
    use desktop_core::clock::MockClock;
    use tempfile::TempDir;

    use super::*;

    fn test_clock() -> Arc<MockClock> {
        Arc::new(MockClock::new(
            Utc.with_ymd_and_hms(2026, 12, 23, 2, 0, 0)
                .single()
                .expect("valid timestamp"),
        ))
    }

    fn make_store() -> (TempDir, Arc<MockClock>, MemoryStore) {
        let dir = TempDir::new().expect("create tempdir");
        let clock = test_clock();
        let cfg = CopilotConfig::with_memory_dir(dir.path().join("copilot"));
        let store = MemoryStore::new(cfg, clock.clone());
        (dir, clock, store)
    }

    #[cfg(unix)]
    fn file_mode(path: &Path) -> u32 {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(path).expect("stat file").permissions().mode() & 0o777
    }

    #[test]
    fn load_profile_returns_default_without_writing_disk_until_ensured() {
        let (_dir, _clock, store) = make_store();
        assert!(!store.config().profile_path.exists());

        let profile = store.load_profile().expect("load default profile");
        assert_eq!(profile, DEFAULT_PROFILE_TEMPLATE);
        assert!(
            !store.config().profile_path.exists(),
            "load_profile must not write profile.md"
        );

        let path = store.ensure_profile().expect("ensure profile");
        assert_eq!(path, store.config().profile_path);
        assert!(path.exists());
        assert_eq!(
            fs::read_to_string(&path).expect("read written profile"),
            DEFAULT_PROFILE_TEMPLATE
        );
        #[cfg(unix)]
        assert_eq!(file_mode(&path), 0o600);
    }

    #[test]
    fn append_profile_rule_validates_dedups_diffs_and_warns_past_4kb() {
        let (_dir, _clock, store) = make_store();

        // Reject empty, whitespace, control chars, and bidi overrides.
        for bad in [
            "",
            "   ",
            "-   ",
            "line1\nline2",
            "tab\there",
            "esc\x1b[31mred",
            "bidi\u{202E}spoof",
            "lri\u{2066}hidden",
            "alm\u{061C}hidden",
        ] {
            assert!(
                matches!(
                    store.append_profile_rule(bad),
                    Err(CopilotError::InvalidInput(_))
                ),
                "expected InvalidInput for {bad:?}"
            );
        }
        assert!(!store.config().profile_path.exists());

        // First append creates profile.md atomically with 0600 and unified diff.
        let first = store
            .append_profile_rule("Prefer Guide Mode over clicking in browsers")
            .expect("append first rule");
        assert!(first.added);
        assert_eq!(first.path, store.config().profile_path);
        assert!(first.diff.contains("--- a/profile.md\n+++ b/profile.md\n"));
        assert!(
            first
                .diff
                .contains("+- Prefer Guide Mode over clicking in browsers\n")
        );
        assert!(first.size_warning.is_none());
        #[cfg(unix)]
        assert_eq!(file_mode(&first.path), 0o600);

        // Deduplicates exact, case-variant, and bullet-prefixed duplicates.
        for dup in [
            "Prefer Guide Mode over clicking in browsers",
            "  prefer guide mode over clicking in browsers  ",
            "- Prefer Guide Mode over clicking in browsers",
        ] {
            let res = store.append_profile_rule(dup).expect("dedup rule");
            assert!(!res.added, "expected duplicate for {dup:?}");
            assert!(res.diff.is_empty());
            assert_eq!(res.size_bytes, first.size_bytes);
        }

        // Appending a large rule past 4 KB emits a size warning.
        let large_rule = "x".repeat(PROFILE_SIZE_WARNING_BYTES);
        let warned = store
            .append_profile_rule(&large_rule)
            .expect("append large rule");
        assert!(warned.added);
        assert!(warned.size_bytes > PROFILE_SIZE_WARNING_BYTES);
        let warning = warned.size_warning.expect("expected 4 KB size warning");
        assert!(warning.contains("4096"));

        // Verify no leftover temp files in directory.
        let parent = store.config().profile_path.parent().expect("parent dir");
        let leftovers: Vec<_> = fs::read_dir(parent)
            .expect("read dir")
            .filter_map(Result::ok)
            .filter(|e| e.file_name().to_string_lossy().ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "leftover tmp files: {leftovers:?}");
    }

    #[test]
    fn playbooks_reject_path_traversal_and_unsafe_slugs() {
        let (_dir, _clock, store) = make_store();

        for bad_slug in [
            "",
            ".",
            "..",
            "-",
            "_",
            "---",
            "-_-",
            "../escape",
            "sub/dir",
            "sub\\dir",
            ".hidden",
            "trailing.",
            "foo..bar",
            "has space",
            "semi;colon",
            "null\0byte",
            &"a".repeat(MAX_SLUG_LEN + 1),
        ] {
            assert!(
                matches!(
                    store.save_playbook(bad_slug, "# Content\nBody"),
                    Err(CopilotError::InvalidInput(_))
                ),
                "expected InvalidInput for slug {bad_slug:?}"
            );
        }

        // Reject empty content.
        assert!(matches!(
            store.save_playbook("valid-slug", "   \n  "),
            Err(CopilotError::InvalidInput(_))
        ));

        // Valid slugs including bundle IDs succeed with 0600 permissions.
        let p1 = store
            .save_playbook("com.apple.Xcode", "# Xcode\nCheck schemes.")
            .expect("save bundle playbook");
        let p2 = store
            .save_playbook("pr-triage", "# PR Triage\nCheck CI first.")
            .expect("save slug playbook");
        #[cfg(unix)]
        {
            assert_eq!(file_mode(&p1), 0o600);
            assert_eq!(file_mode(&p2), 0o600);
        }

        assert_eq!(
            store.list_playbooks().expect("list playbooks"),
            vec!["com.apple.Xcode".to_string(), "pr-triage".to_string()]
        );
    }

    #[test]
    fn lazy_playbooks_zero_bytes_on_miss_and_selective_hit_with_cap() {
        let (_dir, _clock, store) = make_store();

        store
            .save_playbook("com.apple.Xcode", "# Xcode Playbook\nUse swift test.")
            .expect("save xcode playbook");
        store
            .save_playbook(
                "visual-studio-code",
                "# VS Code Playbook\nUse Command Palette.",
            )
            .expect("save vscode playbook");
        store
            .save_playbook(
                "release-flow",
                "---\ntriggers:\n  - deploy\n  - \"canary rollout\"\n---\n# Release Flow\nVerify tags first.\n",
            )
            .expect("save release playbook");
        store
            .save_playbook(
                "ci-doctor",
                "---\ntriggers: [ci, \"build red\"]\n---\n# CI Doctor\nInspect failed logs.\n",
            )
            .expect("save ci playbook");

        // 1. Unmatched context => 0 playbooks, 0 bytes loaded!
        let miss = store
            .load_matching_playbooks(
                Some("Finder"),
                Some("com.apple.finder"),
                "Rename my special screenshots folder",
            )
            .expect("unmatched load");
        assert!(
            miss.is_empty(),
            "expected zero playbooks on miss (including no 'ci' substring match in 'special'), got {miss:?}"
        );

        // 2. Focused bundle ID match.
        let by_bundle = store
            .load_matching_playbooks(Some("Xcode"), Some("com.apple.Xcode"), "hello")
            .expect("bundle match");
        assert_eq!(by_bundle.len(), 1);
        assert_eq!(by_bundle[0].slug, "com.apple.Xcode");
        assert_eq!(by_bundle[0].trigger, "bundle_id:com.apple.Xcode");

        // 3. Focused app name match (case-insensitive normalized).
        let by_app = store
            .load_matching_playbooks(Some("Visual Studio Code"), None, "open settings")
            .expect("app match");
        assert_eq!(by_app.len(), 1);
        assert_eq!(by_app[0].slug, "visual-studio-code");
        assert_eq!(by_app[0].trigger, "app:Visual Studio Code");

        // 4. Explicit front-matter triggers match in prompt.
        let by_trigger = store
            .load_matching_playbooks(None, None, "Prepare the Canary Rollout checklist")
            .expect("trigger match");
        assert_eq!(by_trigger.len(), 1);
        assert_eq!(by_trigger[0].slug, "release-flow");
        assert_eq!(by_trigger[0].trigger, "trigger:canary rollout");

        // 5. Inline list trigger with word boundary.
        let by_inline = store
            .load_matching_playbooks(None, None, "Why is CI failing?")
            .expect("inline trigger match");
        assert_eq!(by_inline.len(), 1);
        assert_eq!(by_inline[0].slug, "ci-doctor");
        assert_eq!(by_inline[0].trigger, "trigger:ci");

        // 6. Slug keyword match (space-separated phrase).
        let by_slug = store
            .load_matching_playbooks(None, None, "help with visual studio code keybindings")
            .expect("slug phrase match");
        assert_eq!(by_slug.len(), 1);
        assert_eq!(by_slug[0].slug, "visual-studio-code");
        assert_eq!(by_slug[0].trigger, "slug:visual-studio-code");

        // 7. Total loaded bytes cap (8 KB) enforces ceiling across multiple & single oversized playbooks.
        let chunk_5kb = format!("# Big A\n{}\n", "a".repeat(5 * 1024));
        let chunk_5kb_b = format!("# Big B\n{}\n", "b".repeat(5 * 1024));
        store
            .save_playbook(
                "cap-one",
                &format!("---\ntriggers: [captest]\n---\n{chunk_5kb}"),
            )
            .expect("save cap-one");
        store
            .save_playbook(
                "cap-two",
                &format!("---\ntriggers: [captest]\n---\n{chunk_5kb_b}"),
            )
            .expect("save cap-two");
        let capped = store
            .load_matching_playbooks(None, None, "run captest now")
            .expect("capped load");
        assert_eq!(capped.len(), 1);
        assert_eq!(capped[0].slug, "cap-one");
        let total_bytes: usize = capped.iter().map(|p| p.content.len()).sum();
        assert!(total_bytes <= MAX_LOADED_PLAYBOOKS_BYTES);

        // Single oversized playbook (> 8 KB) with multi-byte UTF-8 is truncated safely within budget.
        let huge = format!("---\ntriggers: [hugetest]\n---\n{}", "界".repeat(4000));
        store.save_playbook("huge-utf8", &huge).expect("save huge");
        let huge_loaded = store
            .load_matching_playbooks(None, None, "hugetest")
            .expect("huge load");
        assert_eq!(huge_loaded.len(), 1);
        assert!(huge_loaded[0].content.len() <= MAX_LOADED_PLAYBOOKS_BYTES);
        assert!(huge_loaded[0].content.ends_with("...[truncated]\n"));
    }

    #[test]
    fn desk_state_persists_threads_rolling_action_cap_and_pointers() {
        let (_dir, clock, store) = make_store();

        // Missing file loads empty default without creating file on disk.
        let initial = store.load_desk_state().expect("load empty desk state");
        assert_eq!(initial, DeskState::default());
        assert!(!store.config().desk_state_path.exists());

        // Upsert & update tracked thread.
        let t1 = TrackedThread {
            thread_id: "t3-001".into(),
            host: "local".into(),
            environment_id: None,
            project: "agent-desktop".into(),
            topic: "memory engine".into(),
            status: "running".into(),
            updated_at: clock.now(),
            pinned: false,
            archived: false,
            notify_on_settle: false,
            wake_prompt: None,
        };
        let state = store
            .upsert_tracked_thread(t1.clone())
            .expect("upsert thread");
        assert_eq!(state.active_threads.len(), 1);
        assert_eq!(state.updated_at, Some(clock.now()));
        #[cfg(unix)]
        assert_eq!(file_mode(&store.config().desk_state_path), 0o600);

        clock.advance(Duration::seconds(30));
        let updated = store
            .update_thread_status("t3-001", "completed")
            .expect("update status")
            .expect("thread existed");
        assert_eq!(updated.status, "completed");
        assert_eq!(updated.updated_at, clock.now());

        assert_eq!(
            store
                .update_thread_status("non-existent", "idle")
                .expect("missing thread status"),
            None
        );

        // Record 15 actions -> strictly capped to default 10 (keeps newest 10 in order).
        for idx in 1..=15 {
            clock.advance(Duration::seconds(1));
            store
                .record_action(
                    ExecutionRung::Cli,
                    format!("step-{idx}\nmultiline"),
                    idx % 2 == 0,
                )
                .expect("record action");
        }
        let reloaded = store.load_desk_state().expect("reload desk state");
        assert_eq!(reloaded.recent_actions.len(), 10);
        assert_eq!(reloaded.recent_actions[0].summary, "step-6 multiline");
        assert_eq!(reloaded.recent_actions[9].summary, "step-15 multiline");

        // Set and selectively update pointers, then clear transient pointers.
        let with_ptrs = store
            .set_last_pointers(
                Some("local"),
                Some("Xcode"),
                Some("https://github.com/example/repo/pull/37"),
                Some("crates/desktop-copilot/src/memory.rs"),
            )
            .expect("set pointers");
        assert_eq!(with_ptrs.last_host.as_deref(), Some("local"));
        assert_eq!(with_ptrs.last_window.as_deref(), Some("Xcode"));
        assert_eq!(
            with_ptrs.last_pr.as_deref(),
            Some("https://github.com/example/repo/pull/37")
        );
        assert_eq!(
            with_ptrs.last_file.as_deref(),
            Some("crates/desktop-copilot/src/memory.rs")
        );

        // Partial update preserves untouched pointers.
        let partial = store
            .set_last_pointers(None, Some("Terminal"), None, None)
            .expect("partial pointer update");
        assert_eq!(partial.last_host.as_deref(), Some("local"));
        assert_eq!(partial.last_window.as_deref(), Some("Terminal"));
        assert_eq!(
            partial.last_pr.as_deref(),
            Some("https://github.com/example/repo/pull/37")
        );

        // Clear transient pointers preserves active_threads & recent_actions.
        let cleared = store
            .clear_transient_pointers()
            .expect("clear transient pointers");
        assert_eq!(cleared.last_host, None);
        assert_eq!(cleared.last_window, None);
        assert_eq!(cleared.last_pr, None);
        assert_eq!(cleared.last_file, None);
        assert_eq!(cleared.active_threads.len(), 1);
        assert_eq!(cleared.recent_actions.len(), 10);
    }

    #[test]
    fn sqlite_fts5_records_sanitizes_special_queries_and_filters_app_host() {
        let (_dir, clock, store) = make_store();

        // Searching before any episode is recorded returns empty without creating history.db.
        let empty = store
            .search_episodes("anything", None, None, 10)
            .expect("search empty");
        assert!(empty.is_empty());
        assert!(!store.config().history_db_path.exists());

        let t0 = clock.now();
        store
            .record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: t0,
                app: Some("Xcode".into()),
                host: "local".into(),
                summary: "Fixed foo-bar C++ template linker error in PR #37".into(),
                thread_id: Some("t3-alpha".into()),
                pr_url: Some("https://github.com/example/repo/pull/37".into()),
                board_id: Some("agent-desktop-43".into()),
                hub_seq: None,
            })
            .expect("record episode 1");

        clock.advance(Duration::seconds(10));
        store
            .record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: clock.now(),
                app: Some("Terminal".into()),
                host: "peer-linux".into(),
                summary: "Reviewed PR #37 cargo clippy and foo-bar tests on Linux".into(),
                thread_id: Some("t3-beta".into()),
                pr_url: Some("https://github.com/example/repo/pull/37".into()),
                board_id: Some("agent-desktop-43".into()),
                hub_seq: None,
            })
            .expect("record episode 2");

        clock.advance(Duration::seconds(10));
        store
            .record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: clock.now(),
                app: None,
                host: "local".into(),
                summary: "Discussed NOT AND OR NEAR operator edge cases".into(),
                thread_id: None,
                pr_url: None,
                board_id: None,
                hub_seq: None,
            })
            .expect("record episode 3");

        #[cfg(unix)]
        assert_eq!(file_mode(&store.config().history_db_path), 0o600);

        // Special-character and FTS5-operator queries never crash and return expected hits.
        let hit_hyphen = store
            .search_episodes("foo-bar", None, None, 10)
            .expect("search foo-bar");
        assert_eq!(hit_hyphen.len(), 2);
        assert!(
            hit_hyphen
                .iter()
                .all(|h| h.rank.is_finite() && h.record.id > 0)
        );

        let hit_pr = store
            .search_episodes("PR #37", None, None, 10)
            .expect("search PR #37");
        assert_eq!(hit_pr.len(), 2);

        let hit_cpp = store
            .search_episodes("C++", None, None, 10)
            .expect("search C++");
        assert_eq!(hit_cpp.len(), 1);
        assert_eq!(hit_cpp[0].record.app.as_deref(), Some("Xcode"));

        let hit_ops = store
            .search_episodes(
                "NOT AND OR NEAR \"unclosed (parens) * ^ : ?",
                None,
                None,
                10,
            )
            .expect("search FTS5 reserved operators");
        assert!(hit_ops.is_empty()); // contains extra words not in episode 3, must not crash

        let hit_ops_exact = store
            .search_episodes("NOT AND OR NEAR", None, None, 10)
            .expect("search reserved words");
        assert_eq!(hit_ops_exact.len(), 1);
        assert!(
            hit_ops_exact[0]
                .record
                .summary
                .contains("operator edge cases")
        );

        // Punctuation-only and empty queries return empty without crashing.
        for empty_q in ["", "   ", "---", "###", "+++", "\"\"\"", "()*:^"] {
            let res = store
                .search_episodes(empty_q, None, None, 10)
                .expect("punctuation-only query must not error");
            assert!(res.is_empty(), "expected empty for {empty_q:?}");
        }

        // Case-insensitive app & host filtering.
        let by_app = store
            .search_episodes("PR #37", Some("xcode"), None, 10)
            .expect("filter by app");
        assert_eq!(by_app.len(), 1);
        assert_eq!(by_app[0].record.thread_id.as_deref(), Some("t3-alpha"));

        let by_host = store
            .search_episodes("PR #37", None, Some("PEER-LINUX"), 10)
            .expect("filter by host");
        assert_eq!(by_host.len(), 1);
        assert_eq!(by_host[0].record.thread_id.as_deref(), Some("t3-beta"));

        // Limit enforcement.
        let limited = store
            .search_episodes("PR #37", None, None, 1)
            .expect("limit 1");
        assert_eq!(limited.len(), 1);
        assert!(
            store
                .search_episodes("PR #37", None, None, 0)
                .expect("limit 0")
                .is_empty()
        );

        // Verify WAL journal mode is active.
        let conn = Connection::open(&store.config().history_db_path).expect("reopen db");
        let mode: String = conn
            .pragma_query_value(None, "journal_mode", |r| r.get(0))
            .expect("query journal_mode");
        assert_eq!(mode.to_lowercase(), "wal");
    }

    #[test]
    fn load_bundle_combines_profile_playbooks_desk_state_without_dumping_history() {
        let (_dir, clock, store) = make_store();

        store
            .append_profile_rule("Use concise replies")
            .expect("append rule");
        store
            .save_playbook("notes", "# Notes\nKeep bullet lists short.")
            .expect("save notes playbook");
        store
            .record_action(ExecutionRung::Memory, "Saved profile rule", true)
            .expect("record action");
        store
            .record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: clock.now(),
                app: Some("Notes".into()),
                host: "local".into(),
                summary: "SECRET_EPISODE_MUST_NOT_AUTO_INJECT".into(),
                thread_id: None,
                pr_url: None,
                board_id: None,
                hub_seq: None,
            })
            .expect("record episode");

        let bundle = store
            .load_bundle(Some("Notes"), Some("com.apple.Notes"), "organize my list")
            .expect("load bundle");

        assert!(bundle.profile.contains("Use concise replies"));
        assert_eq!(bundle.playbooks.len(), 1);
        assert_eq!(bundle.playbooks[0].slug, "notes");
        assert_eq!(bundle.desk_state.recent_actions.len(), 1);

        let serialized = serde_json::to_string(&bundle).expect("serialize bundle");
        assert!(
            !serialized.contains("SECRET_EPISODE_MUST_NOT_AUTO_INJECT"),
            "MemoryBundle must never dump SQLite episodic history"
        );
    }

    #[test]
    fn memory_store_is_send_sync_and_handles_edge_cases() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<MemoryStore>();

        let (_dir, clock, store) = make_store();

        // profile.md without trailing newline still appends cleanly.
        atomic_write_private(&store.config().profile_path, b"# Custom\n- Rule One")
            .expect("seed custom profile");
        let upd = store
            .append_profile_rule("Rule Two")
            .expect("append to no-newline profile");
        assert!(upd.added);
        assert_eq!(
            store.load_profile().expect("reload profile"),
            "# Custom\n- Rule One\n- Rule Two\n"
        );

        // record_episode rejects empty summary or empty host.
        assert!(matches!(
            store.record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: clock.now(),
                app: None,
                host: "local".into(),
                summary: "   ".into(),
                thread_id: None,
                pr_url: None,
                board_id: None,
                hub_seq: None,
            }),
            Err(CopilotError::InvalidInput(_))
        ));
        assert!(matches!(
            store.record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: clock.now(),
                app: None,
                host: "  ".into(),
                summary: "valid".into(),
                thread_id: None,
                pr_url: None,
                board_id: None,
                hub_seq: None,
            }),
            Err(CopilotError::InvalidInput(_))
        ));

        // FTS5 indexes pointer columns (board_id, thread_id, pr_url) too.
        store
            .record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: clock.now(),
                app: Some("Terminal".into()),
                host: "local".into(),
                summary: "Completed verification".into(),
                thread_id: Some("t3-unique-thread-99".into()),
                pr_url: Some("https://github.com/example/repo/pull/888".into()),
                board_id: Some("agent-desktop-999".into()),
                hub_seq: None,
            })
            .expect("record pointer episode");

        assert_eq!(
            store
                .search_episodes("agent-desktop-999", None, None, 5)
                .expect("search board_id")
                .len(),
            1
        );
        assert_eq!(
            store
                .search_episodes("t3-unique-thread-99", None, None, 5)
                .expect("search thread_id")
                .len(),
            1
        );
        assert_eq!(
            store
                .search_episodes("pull/888", None, None, 5)
                .expect("search pr_url")
                .len(),
            1
        );

        // save_desk_state caps recent_actions if caller passes more than max_action_log.
        let mut oversized = DeskState::default();
        for i in 0..15 {
            oversized.recent_actions.push(ActionLogEntry {
                timestamp: clock.now(),
                rung: ExecutionRung::Cli,
                summary: format!("act-{i}"),
                ok: true,
            });
        }
        store
            .save_desk_state(&oversized)
            .expect("save oversized desk state");
        let loaded = store.load_desk_state().expect("load capped desk state");
        assert_eq!(loaded.recent_actions.len(), 10);
        assert_eq!(loaded.recent_actions[0].summary, "act-5");
        assert_eq!(loaded.recent_actions[9].summary, "act-14");
    }

    #[test]
    fn review_regression_tests_nfd_yaml_comments_in_memory_and_no_clobber() {
        let (_dir, clock, store) = make_store();

        // 1. ensure_profile never clobbers an existing profile.md.
        store
            .append_profile_rule("Keep existing rules")
            .expect("create profile with rule");
        store.ensure_profile().expect("ensure existing profile");
        assert!(
            store
                .load_profile()
                .expect("reload")
                .contains("Keep existing rules")
        );

        // 2. upsert_tracked_thread trims thread_id and updates existing entries in place.
        let t1 = TrackedThread {
            thread_id: "  t3-trim  ".into(),
            host: "local".into(),
            environment_id: None,
            project: "agent-desktop".into(),
            topic: "v1".into(),
            status: "running".into(),
            updated_at: clock.now(),
            pinned: false,
            archived: false,
            notify_on_settle: false,
            wake_prompt: None,
        };
        let s1 = store.upsert_tracked_thread(t1).expect("upsert trimmed");
        assert_eq!(s1.active_threads.len(), 1);
        assert_eq!(s1.active_threads[0].thread_id, "t3-trim");

        let t1_v2 = TrackedThread {
            thread_id: "t3-trim".into(),
            host: "local".into(),
            environment_id: None,
            project: "agent-desktop".into(),
            topic: "v2".into(),
            status: "idle".into(),
            updated_at: clock.now(),
            pinned: false,
            archived: false,
            notify_on_settle: false,
            wake_prompt: None,
        };
        let s2 = store.upsert_tracked_thread(t1_v2).expect("overwrite v2");
        assert_eq!(s2.active_threads.len(), 1);
        assert_eq!(s2.active_threads[0].topic, "v2");

        let st = store
            .update_thread_status(" t3-trim ", "done")
            .expect("update trimmed status")
            .expect("must match trimmed thread_id");
        assert_eq!(st.status, "done");

        // 3. set_last_pointers clears a single pointer when given Some("").
        store
            .set_last_pointers(Some("local"), Some("Xcode"), Some("pr-1"), Some("a.rs"))
            .expect("set all pointers");
        let after_clear_one = store
            .set_last_pointers(None, Some(""), None, None)
            .expect("clear only window");
        assert_eq!(after_clear_one.last_host.as_deref(), Some("local"));
        assert_eq!(after_clear_one.last_window, None);
        assert_eq!(after_clear_one.last_pr.as_deref(), Some("pr-1"));
        assert_eq!(after_clear_one.last_file.as_deref(), Some("a.rs"));

        // 4. Front-matter YAML inline comments, quoted commas, app/bundle triggers, and empty-norm guard.
        store
            .save_playbook(
                "yaml-comments",
                "---\ntriggers: # comment after key\n  - deploy # inline comment\n  - com.example.CustomApp\n---\n# Deploy\n",
            )
            .expect("save yaml-comments");
        store
            .save_playbook(
                "quoted-comma",
                "---\ntriggers: [\"build, test\", \"Custom App\"] # trailing comment\n---\n# Quoted\n",
            )
            .expect("save quoted-comma");
        store
            .save_playbook(
                "symbol-trigger",
                "---\ntriggers: [\"+++\"]\n---\n# Symbol\n",
            )
            .expect("save symbol-trigger");

        let hit_comment_list = store
            .load_matching_playbooks(None, None, "please deploy now")
            .expect("comment list trigger");
        assert_eq!(hit_comment_list.len(), 1);
        assert_eq!(hit_comment_list[0].slug, "yaml-comments");

        let hit_bundle_fm = store
            .load_matching_playbooks(None, Some("com.example.CustomApp"), "unrelated")
            .expect("front-matter bundle trigger");
        assert_eq!(hit_bundle_fm.len(), 1);
        assert_eq!(hit_bundle_fm[0].slug, "yaml-comments");

        let hit_quoted_comma = store
            .load_matching_playbooks(None, None, "run build, test pipeline")
            .expect("quoted comma trigger");
        assert_eq!(hit_quoted_comma.len(), 1);
        assert_eq!(hit_quoted_comma[0].slug, "quoted-comma");

        let hit_app_fm = store
            .load_matching_playbooks(Some("Custom App"), None, "unrelated")
            .expect("front-matter app trigger");
        assert_eq!(hit_app_fm.len(), 1);
        assert_eq!(hit_app_fm[0].slug, "quoted-comma");

        // Symbol-only focused_app must NOT false-match symbol-only trigger via empty normalize_name.
        let no_symbol_false_hit = store
            .load_matching_playbooks(Some("🎉"), None, "unrelated")
            .expect("symbol-only app");
        assert!(no_symbol_false_hit.is_empty());

        // 5. FTS5 search handles NFC and macOS NFD combining marks + :memory: SQLite mode.
        let mut mem_cfg = CopilotConfig::with_memory_dir(_dir.path().join("in-mem-copilot"));
        mem_cfg.history_db_path = PathBuf::from(":memory:");
        let mem_store = MemoryStore::new(mem_cfg, clock.clone());
        mem_store
            .record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: clock.now(),
                app: Some("Pages".into()),
                host: "local".into(),
                summary: "Edited café résumé layout".into(),
                thread_id: None,
                pr_url: None,
                board_id: None,
                hub_seq: None,
            })
            .expect("record in-memory episode");

        // Query using NFD decomposed "re\u{0301}sume\u{0301}" (macOS standard).
        let nfd_hits = mem_store
            .search_episodes("re\u{0301}sume\u{0301}", None, None, 5)
            .expect("search NFD");
        assert_eq!(nfd_hits.len(), 1);
        assert!(nfd_hits[0].record.summary.contains("résumé"));

        let ascii_hits = mem_store
            .search_episodes("resume", None, None, 5)
            .expect("search ASCII");
        assert_eq!(ascii_hits.len(), 1);
    }

    #[test]
    fn ensure_layout_and_preferred_model_persist_across_pointer_reset() {
        let (_dir, _clock, store) = make_store();
        assert!(!store.config().profile_path.exists());
        assert!(!store.config().playbooks_dir.exists());

        store.ensure_layout().expect("materialize layout");
        assert!(store.config().profile_path.is_file());
        assert!(store.config().playbooks_dir.is_dir());

        // Subsequent ensure_layout must not clobber existing standing rules.
        store
            .append_profile_rule("Always keep replies brief.")
            .expect("append rule");
        store.ensure_layout().expect("idempotent ensure_layout");
        let profile = store.load_profile().expect("reload profile");
        assert!(profile.contains("Always keep replies brief."));

        // Preferred model persists across clear_transient_pointers and validates Gemini slugs.
        assert!(store.set_preferred_model(Some("gpt-5")).is_err());
        let saved = store
            .set_preferred_model(Some("gemini-4-neon"))
            .expect("save preferred_model");
        assert_eq!(saved.preferred_model.as_deref(), Some("gemini-4-neon"));

        store
            .set_last_pointers(Some("local"), Some("Editor: main.rs"), None, None)
            .expect("set pointers");
        let after_reset = store
            .clear_transient_pointers()
            .expect("clear transient pointers");
        assert_eq!(after_reset.last_host, None);
        assert_eq!(after_reset.last_window, None);
        assert_eq!(
            after_reset.preferred_model.as_deref(),
            Some("gemini-4-neon")
        );
    }

    #[test]
    fn checkpoint_wal_is_noop_when_absent_and_succeeds_after_writes() {
        let (_dir, clock, store) = make_store();
        assert!(!store.config().history_db_path.exists());

        // No-op when history.db does not exist yet (must not create the file).
        store.checkpoint_wal().expect("noop checkpoint");
        assert!(!store.config().history_db_path.exists());

        // After recording an episode, WAL checkpoint succeeds and data remains searchable.
        store
            .record_episode(&EpisodicRecord {
                id: 0,
                uid: None,
                timestamp: clock.now(),
                app: Some("Terminal".into()),
                host: "local".into(),
                summary: "Verified passive WAL checkpointing".into(),
                thread_id: Some("t3-wal-1".into()),
                pr_url: None,
                board_id: Some("agent-desktop-60".into()),
                hub_seq: None,
            })
            .expect("record episode");
        assert!(store.config().history_db_path.exists());

        store.checkpoint_wal().expect("checkpoint active wal");

        let hits = store
            .search_episodes("checkpointing", None, None, 5)
            .expect("search after checkpoint");
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record.thread_id.as_deref(), Some("t3-wal-1"));

        // In-memory store is also a safe no-op.
        let mut mem_cfg = CopilotConfig::with_memory_dir(_dir.path().join("wal-mem"));
        mem_cfg.history_db_path = PathBuf::from(":memory:");
        let mem_store = MemoryStore::new(mem_cfg, clock);
        mem_store
            .checkpoint_wal()
            .expect("in-memory checkpoint noop");
    }

    #[test]
    fn known_t3_projects_upsert_caps_at_limit_skips_noop_and_survives_pointer_reset() {
        let (_dir, clock, store) = make_store();

        // Empty map is omitted from serialized JSON.
        let empty = DeskState::default();
        let empty_json = serde_json::to_string(&empty).expect("serialize default desk_state");
        assert!(!empty_json.contains("known_t3_projects"));

        // Blank entries are ignored and do not create desk_state.json.
        let s0 = store
            .upsert_known_projects([("   ", "proj-1"), ("agent-desktop", "")])
            .expect("ignore blank entries");
        assert!(s0.known_projects.is_empty());
        assert!(!store.config().desk_state_path.exists());

        // Insert valid projects and verify persistence.
        let s1 = store
            .upsert_known_projects([
                ("agent-desktop", "proj-desk"),
                ("agent-board", "proj-board"),
            ])
            .expect("upsert projects");
        assert_eq!(s1.known_projects.len(), 2);
        assert_eq!(
            s1.known_projects.get("agent-desktop").map(String::as_str),
            Some("proj-desk")
        );
        let first_updated = s1.updated_at;

        // Identical upsert is a no-op and does not bump updated_at.
        clock.advance(chrono::Duration::seconds(30));
        let s2 = store
            .upsert_known_t3_projects([("agent-desktop", "proj-desk")])
            .expect("noop upsert");
        assert_eq!(s2.updated_at, first_updated);

        // Inserting more than MAX_KNOWN_T3_PROJECTS enforces the cap while retaining fresh entries.
        let batch: Vec<(String, String)> = (0..40)
            .map(|i| (format!("proj-{i:02}"), format!("id-{i:02}")))
            .collect();
        let s3 = store
            .upsert_known_projects(batch)
            .expect("upsert capped batch");
        assert_eq!(s3.known_projects.len(), MAX_KNOWN_T3_PROJECTS);

        // Adding a fresh project when already at cap preserves the fresh entry.
        let s4 = store
            .upsert_known_projects([("zzz-fresh", "id-fresh")])
            .expect("upsert fresh at cap");
        assert_eq!(s4.known_projects.len(), MAX_KNOWN_T3_PROJECTS);
        assert_eq!(
            s4.known_projects.get("zzz-fresh").map(String::as_str),
            Some("id-fresh")
        );

        // Surviving clear_transient_pointers.
        store
            .set_last_pointers(Some("local"), Some("Terminal"), None, None)
            .expect("set pointers");
        let after_reset = store
            .clear_transient_pointers()
            .expect("clear transient pointers");
        assert_eq!(after_reset.last_host, None);
        assert_eq!(
            after_reset
                .known_projects
                .get("zzz-fresh")
                .map(String::as_str),
            Some("id-fresh")
        );

        // save_desk_state also enforces MAX_KNOWN_T3_PROJECTS.
        let mut oversized = DeskState::default();
        for i in 0..(MAX_KNOWN_T3_PROJECTS + 5) {
            oversized
                .known_projects
                .insert(format!("over-{i:02}"), format!("oid-{i:02}"));
        }
        store
            .save_desk_state(&oversized)
            .expect("save oversized desk state");
        let reloaded = store.load_desk_state().expect("reload desk state");
        assert_eq!(reloaded.known_projects.len(), MAX_KNOWN_T3_PROJECTS);
    }

    #[test]
    fn background_events_persist_and_filter_without_touching_disk_on_empty_reads() {
        let (_dir, clock, store) = make_store();
        assert!(!store.config().history_db_path.exists());

        // Read-only listing when history.db does not exist must not create the file.
        assert!(
            store
                .list_recent_events(None, None, 10)
                .expect("empty list")
                .is_empty()
        );
        assert!(!store.config().history_db_path.exists());

        // Validation rejects empty kind/source/summary.
        let invalid = BackgroundEventRecord {
            id: 0,
            uid: None,
            timestamp: clock.now(),
            kind: "   ".into(),
            source: "thread_watcher".into(),
            thread_id: None,
            host: None,
            project: None,
            topic: None,
            previous_status: None,
            status: None,
            title: "t".into(),
            summary: "s".into(),
            payload_json: None,
            hub_seq: None,
        };
        assert!(store.record_event(&invalid).is_err());

        let t1 = clock.now();
        let id1 = store
            .record_event(&BackgroundEventRecord {
                id: 0,
                uid: None,
                timestamp: t1,
                kind: "t3_thread_status".into(),
                source: "thread_watcher".into(),
                thread_id: Some("t3-alpha".into()),
                host: Some("local".into()),
                project: Some("agent-desktop".into()),
                topic: Some("HUD layout".into()),
                previous_status: Some("running".into()),
                status: Some("completed".into()),
                title: "T3 completed: HUD layout".into(),
                summary: "[t3-alpha] agent-desktop (local) -> completed".into(),
                payload_json: Some("{\"status\":\"completed\"}".into()),
                hub_seq: None,
            })
            .expect("record event 1");

        clock.advance(chrono::Duration::seconds(15));
        let t2 = clock.now();
        let id2 = store
            .record_event(&BackgroundEventRecord {
                id: 0,
                uid: None,
                timestamp: t2,
                kind: "milestone".into(),
                source: "copilot".into(),
                thread_id: Some("t3-beta".into()),
                host: Some("pro".into()),
                project: Some("agent-desktop".into()),
                topic: Some("CI build".into()),
                previous_status: None,
                status: Some("green".into()),
                title: "CI passed".into(),
                summary: "Linux CI workflow succeeded".into(),
                payload_json: None,
                hub_seq: None,
            })
            .expect("record event 2");
        assert!(id2 > id1);

        // Reverse chronological order by default.
        let all = store
            .list_recent_events(None, None, 10)
            .expect("list all events");
        assert_eq!(all.len(), 2);
        assert_eq!(all[0].id, id2);
        assert_eq!(all[0].kind, "milestone");
        assert_eq!(all[1].id, id1);
        assert_eq!(all[1].thread_id.as_deref(), Some("t3-alpha"));
        assert_eq!(
            all[1].payload_json.as_deref(),
            Some("{\"status\":\"completed\"}")
        );

        // Filter by kind (case-insensitive) and thread_id.
        let by_kind = store
            .list_recent_events(Some("T3_THREAD_STATUS"), None, 10)
            .expect("filter by kind");
        assert_eq!(by_kind.len(), 1);
        assert_eq!(by_kind[0].id, id1);

        let by_thread = store
            .list_recent_events(None, Some("t3-beta"), 10)
            .expect("filter by thread");
        assert_eq!(by_thread.len(), 1);
        assert_eq!(by_thread[0].id, id2);
    }

    #[test]
    fn reminders_crud_and_atomic_claim_work_without_touching_disk_on_empty_reads() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let base = chrono::TimeZone::with_ymd_and_hms(&Utc, 2026, 12, 23, 6, 0, 0)
            .single()
            .unwrap();
        let clock = Arc::new(MockClock::new(base));
        let store = MemoryStore::new(cfg, clock.clone());

        assert!(store.list_reminders(true, 10).unwrap().is_empty());
        assert_eq!(store.next_pending_reminder_at().unwrap(), None);
        assert!(!store.config().history_db_path.exists());

        let r1 = store
            .add_reminder(ReminderInput {
                title: "First".into(),
                message: "Ping in 1m".into(),
                fire_at: base + Duration::seconds(60),
                wake_prompt: None,
                target_host: None,
            })
            .unwrap();
        let r2 = store
            .add_reminder(ReminderInput {
                title: "Second".into(),
                message: "Wake in 5m".into(),
                fire_at: base + Duration::seconds(300),
                wake_prompt: Some("Run follow-up".into()),
                target_host: None,
            })
            .unwrap();
        assert_eq!(
            store.next_pending_reminder_at().unwrap(),
            Some(base + Duration::seconds(60))
        );

        let cancelled = store.cancel_reminder(r2.id).unwrap().expect("cancel r2");
        assert_eq!(cancelled.status, ReminderStatus::Cancelled);
        assert_eq!(store.cancel_reminder(r2.id).unwrap(), None);

        // Claim at +30s -> nothing due.
        assert!(
            store
                .claim_due_reminders(base + Duration::seconds(30))
                .unwrap()
                .is_empty()
        );
        // Claim at +60s -> r1 fires once.
        let due = store
            .claim_due_reminders(base + Duration::seconds(60))
            .unwrap();
        assert_eq!(due.len(), 1);
        assert_eq!(due[0].id, r1.id);
        assert_eq!(due[0].status, ReminderStatus::Fired);
        // Claim again -> empty.
        assert!(
            store
                .claim_due_reminders(base + Duration::seconds(60))
                .unwrap()
                .is_empty()
        );
        assert_eq!(store.next_pending_reminder_at().unwrap(), None);
        assert_eq!(store.list_reminders(false, 10).unwrap().len(), 0);
        assert_eq!(store.list_reminders(true, 10).unwrap().len(), 2);

        // Boundary validation on reminder target_host.
        let bad_err = store
            .add_reminder(ReminderInput {
                title: "Invalid".into(),
                message: "Should reject".into(),
                fire_at: base + Duration::seconds(60),
                wake_prompt: None,
                target_host: Some("../bad".into()),
            })
            .expect_err("MemoryStore::add_reminder must reject invalid target_host");
        assert!(matches!(bad_err, CopilotError::InvalidInput(_)));

        let normalized = store
            .add_reminder(ReminderInput {
                title: "Normalized".into(),
                message: "Active target".into(),
                fire_at: base + Duration::seconds(60),
                wake_prompt: None,
                target_host: Some("  ACTIVE ".into()),
            })
            .expect("MemoryStore::add_reminder normalizes ACTIVE");
        assert_eq!(normalized.target_host.as_deref(), Some("active"));

        // When hub.host_alias is configured, target_host = "local" normalizes to the host alias.
        let mut spoke_cfg = CopilotConfig::with_memory_dir(tmp.path().join("spoke"));
        spoke_cfg.hub.host_alias = Some("mac-a".into());
        spoke_cfg.default_host = "mac-b".into();
        let spoke_store = MemoryStore::new(spoke_cfg, clock);
        let local_target = spoke_store
            .add_reminder(ReminderInput {
                title: "Local alias".into(),
                message: "Stay on mac-a".into(),
                fire_at: base + Duration::seconds(60),
                wake_prompt: None,
                target_host: Some("local".into()),
            })
            .expect("MemoryStore::add_reminder normalizes local to host_alias");
        assert_eq!(local_target.origin_host.as_deref(), Some("mac-a"));
        assert_eq!(local_target.target_host.as_deref(), Some("mac-a"));
    }

    #[test]
    fn thread_pin_archive_watch_and_prune_keep_desk_state_clean() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(
            chrono::TimeZone::with_ymd_and_hms(&Utc, 2026, 12, 23, 6, 0, 0)
                .single()
                .unwrap(),
        ));
        let store = MemoryStore::new(cfg, clock.clone());

        store
            .watch_thread(
                "t3-running",
                Some("local"),
                Some("agent-desktop"),
                Some("active work"),
                Some("running"),
                true,
                Some("Summarize"),
            )
            .unwrap();
        store
            .watch_thread(
                "t3-old-done",
                Some("local"),
                Some("agent-desktop"),
                Some("stale work"),
                Some("completed"),
                false,
                None,
            )
            .unwrap();
        store
            .watch_thread(
                "t3-pinned-done",
                Some("local"),
                Some("agent-desktop"),
                Some("reference"),
                Some("completed"),
                false,
                None,
            )
            .unwrap();
        store.set_thread_pinned("t3-pinned-done", true).unwrap();

        clock.advance(Duration::hours(2));
        let report = store.prune_tracked_threads(Some(3600), false).unwrap();
        assert_eq!(report.archived_ids, vec!["t3-old-done".to_string()]);
        assert!(report.removed_ids.is_empty());
        assert_eq!(report.remaining_active, 2);
        assert_eq!(report.remaining_archived, 1);

        let report2 = store.prune_tracked_threads(None, true).unwrap();
        assert!(report2.archived_ids.is_empty());
        assert_eq!(report2.removed_ids, vec!["t3-old-done".to_string()]);
        assert_eq!(report2.remaining_active, 2);
        assert_eq!(report2.remaining_archived, 0);

        let ds = store.load_desk_state().unwrap();
        assert_eq!(ds.active_threads.len(), 2);
        assert!(
            ds.active_threads
                .iter()
                .any(|t| t.thread_id == "t3-pinned-done" && t.pinned)
        );
        assert!(
            ds.active_threads
                .iter()
                .any(|t| t.thread_id == "t3-running" && t.wake_prompt.is_some())
        );

        // Resuming an archived thread via upsert_tracked_thread automatically unarchives it.
        store.set_thread_archived("t3-pinned-done", true).unwrap();
        let resumed = store
            .upsert_tracked_thread(TrackedThread {
                thread_id: "t3-pinned-done".into(),
                host: "local".into(),
                environment_id: None,
                project: "agent-desktop".into(),
                topic: "reference".into(),
                status: "running".into(),
                updated_at: clock.now(),
                pinned: false,
                archived: false,
                notify_on_settle: false,
                wake_prompt: None,
            })
            .unwrap();
        let entry = resumed
            .active_threads
            .iter()
            .find(|t| t.thread_id == "t3-pinned-done")
            .unwrap();
        assert!(!entry.archived, "resumed running thread must unarchive");
        assert_eq!(entry.status, "running");
    }

    #[test]
    fn prune_stale_active_threads_drops_subagents_expired_terminal_and_caps_at_limit() {
        let (_dir, clock, store) = make_store();
        let now = clock.now();

        let mk = |id: &str, status: &str, age_secs: i64| TrackedThread {
            thread_id: id.into(),
            host: "local".into(),
            environment_id: None,
            project: "agent-desktop".into(),
            topic: format!("topic {id}"),
            status: status.into(),
            updated_at: now - chrono::Duration::seconds(age_secs),
            pinned: false,
            archived: false,
            notify_on_settle: false,
            wake_prompt: None,
        };

        // Pure helper checks: removes subagents, removes terminal >= 10 min (unless pinned),
        // keeps blocked & active, caps at MAX_ACTIVE_THREADS (8) prioritizing pinned > non-terminal > terminal, newest first.
        let mut threads = vec![
            mk("thread:subagent:1", "running", 1),
            mk("THREAD:SUBAGENT:2", "preparing", 1),
            mk("t3-expired-done", "completed", 600),
            mk("t3-expired-failed", "failed", 900),
            mk("t3-expired-stopped", "stopped", 700),
            mk("t3-old-blocked", "blocked", 3600),
            mk("t3-active-1", "running", 30),
            mk("t3-active-2", "preparing", 10),
            mk("t3-active-3", "running", 20),
            mk("t3-active-4", "running", 40),
            mk("t3-active-5", "running", 50),
            mk("t3-fresh-done-old", "done", 300),
            mk("t3-fresh-done-mid", "idle", 120),
            mk("t3-fresh-done-new", "completed", 5),
            mk("t3-fresh-cancel", "cancelled", 60),
        ];
        prune_stale_active_threads(&mut threads, now);

        assert_eq!(threads.len(), MAX_ACTIVE_THREADS);
        assert!(!threads.iter().any(|t| is_subagent_thread_id(&t.thread_id)));
        assert!(!threads.iter().any(|t| t.thread_id == "t3-expired-done"));
        assert!(!threads.iter().any(|t| t.thread_id == "t3-expired-failed"));
        assert!(!threads.iter().any(|t| t.thread_id == "t3-expired-stopped"));
        // All 6 non-terminal threads (5 active + 1 blocked) must survive ahead of terminal ones.
        for must_keep in [
            "t3-active-2",
            "t3-active-3",
            "t3-active-1",
            "t3-active-4",
            "t3-active-5",
            "t3-old-blocked",
        ] {
            assert!(
                threads.iter().any(|t| t.thread_id == must_keep),
                "expected non-terminal thread {must_keep} to survive cap"
            );
        }
        // Remaining 2 slots go to the 2 newest recent terminal threads (5s and 60s old).
        assert!(threads.iter().any(|t| t.thread_id == "t3-fresh-done-new"));
        assert!(threads.iter().any(|t| t.thread_id == "t3-fresh-cancel"));
        assert!(!threads.iter().any(|t| t.thread_id == "t3-fresh-done-old"));

        // Pinned old completed threads always survive retention and capping.
        let mut pinned_old = mk("t3-pinned-old", "completed", 86_400);
        pinned_old.pinned = true;
        let mut pinned_test = vec![pinned_old];
        for i in 0..10 {
            pinned_test.push(mk(&format!("t3-run-{i}"), "running", i));
        }
        prune_stale_active_threads(&mut pinned_test, now);
        assert_eq!(pinned_test.len(), MAX_ACTIVE_THREADS);
        assert!(
            pinned_test
                .iter()
                .any(|t| t.thread_id == "t3-pinned-old" && t.pinned),
            "pinned completed thread must survive automatic stale pruning"
        );

        // Store methods self-heal bloated state & ignore subagent upserts.
        let mut bloated = DeskState::default();
        for i in 0..19 {
            bloated.active_threads.push(mk(
                &format!("t3-hist-{i}"),
                if i == 0 { "running" } else { "completed" },
                if i < 10 { 50 + i } else { 700 + i },
            ));
        }
        bloated
            .active_threads
            .push(mk("thread:subagent:ephemeral", "running", 1));
        store.save_desk_state(&bloated).expect("save bloated");
        let healed = store.load_desk_state().expect("load healed");
        assert_eq!(healed.active_threads.len(), MAX_ACTIVE_THREADS);
        assert!(
            healed
                .active_threads
                .iter()
                .any(|t| t.thread_id == "t3-hist-0")
        );
        assert!(
            !healed
                .active_threads
                .iter()
                .any(|t| is_subagent_thread_id(&t.thread_id))
        );

        let after_subagent = store
            .upsert_tracked_thread(mk("thread:subagent:new", "running", 0))
            .expect("upsert subagent ignored");
        assert!(
            !after_subagent
                .active_threads
                .iter()
                .any(|t| is_subagent_thread_id(&t.thread_id))
        );
    }

    #[test]
    fn record_working_context_caps_recent_files_excludes_internals_and_persists_last_thread() {
        let (_dir, _clock, store) = make_store();
        let mem_dir = store.config().memory_dir.clone();

        let state = store
            .record_working_context(
                &[
                    "/Users/alice/.gemini/antigravity-cli/mcp/t3-code/t3_thread_read.json".into(),
                    "/Users/alice/.gemini/antigravity/brain/abc/steps/42/output.txt".into(),
                    mem_dir
                        .join("desk_state.json")
                        .to_string_lossy()
                        .into_owned(),
                    mem_dir.join("history.db").to_string_lossy().into_owned(),
                    "/Users/alice/docs/f1.md".into(),
                    "/Users/alice/docs/f2.md".into(),
                    "/Users/alice/docs/f3.md".into(),
                    "/Users/alice/docs/f4.md".into(),
                    "/Users/alice/docs/f5.md".into(),
                    "/Users/alice/docs/f6.md".into(),
                    "/Users/alice/docs/f2.md".into(),
                ],
                Some("t3-ctx-1"),
            )
            .expect("record working context");

        assert_eq!(state.last_thread_id.as_deref(), Some("t3-ctx-1"));
        assert_eq!(
            state.recent_files,
            vec![
                "/Users/alice/docs/f2.md",
                "/Users/alice/docs/f6.md",
                "/Users/alice/docs/f5.md",
                "/Users/alice/docs/f4.md",
                "/Users/alice/docs/f3.md",
            ]
        );

        // Subagent thread IDs never overwrite last_thread_id.
        let state2 = store
            .record_working_context(&[], Some("thread:subagent:xyz"))
            .expect("subagent ignored");
        assert_eq!(state2.last_thread_id.as_deref(), Some("t3-ctx-1"));
    }

    #[test]
    fn recent_episodes_returns_empty_without_creating_db_and_supports_since_id_and_limit() {
        let (_dir, clock, store) = make_store();

        // Missing history.db -> empty Vec and does NOT create file on disk.
        assert!(
            store
                .recent_episodes(None, 10)
                .expect("empty recent_episodes")
                .is_empty()
        );
        assert!(!store.config().history_db_path.exists());

        for i in 1..=5 {
            clock.advance(chrono::Duration::seconds(10));
            store
                .record_episode(&EpisodicRecord {
                    id: 0,
                    uid: None,
                    timestamp: clock.now(),
                    app: Some("Terminal".into()),
                    host: "local".into(),
                    summary: format!("Episode {i}"),
                    thread_id: Some(format!("t3-{i}")),
                    pr_url: None,
                    board_id: None,
                    hub_seq: None,
                })
                .expect("record episode");
        }

        // limit == 0 -> empty.
        assert!(store.recent_episodes(None, 0).unwrap().is_empty());

        // since_id == None -> last `limit` rows, ordered oldest-to-newest.
        let last3 = store.recent_episodes(None, 3).expect("last 3 episodes");
        assert_eq!(
            last3.iter().map(|e| e.summary.as_str()).collect::<Vec<_>>(),
            vec!["Episode 3", "Episode 4", "Episode 5"]
        );
        assert!(last3[0].id < last3[1].id && last3[1].id < last3[2].id);

        // since_id == Some(id) -> rows with id > since_id capped to limit, oldest-to-newest.
        let second_id = last3[0].id - 1;
        let after_second = store
            .recent_episodes(Some(second_id), 2)
            .expect("episodes after second");
        assert_eq!(
            after_second
                .iter()
                .map(|e| e.summary.as_str())
                .collect::<Vec<_>>(),
            vec!["Episode 3", "Episode 4"]
        );

        let all_after_second = store
            .recent_episodes(Some(second_id), 10)
            .expect("all episodes after second");
        assert_eq!(
            all_after_second
                .iter()
                .map(|e| e.summary.as_str())
                .collect::<Vec<_>>(),
            vec!["Episode 3", "Episode 4", "Episode 5"]
        );
    }

    #[test]
    fn history_db_migrates_legacy_schema_without_fleet_columns_cleanly() {
        let tmp = TempDir::new().unwrap();
        let db_path = tmp.path().join("history.db");

        // Seed a legacy pre-fleet SQLite schema missing uid/hub_seq/synced/origin_host/target_host.
        {
            let conn = Connection::open(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE episodes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    app TEXT,
                    host TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    thread_id TEXT,
                    pr_url TEXT,
                    board_id TEXT
                );
                INSERT INTO episodes (timestamp, app, host, summary)
                VALUES ('2026-12-20T00:00:00Z', 'Terminal', 'local', 'Legacy episode before fleet sync');

                CREATE TABLE events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    source TEXT NOT NULL,
                    thread_id TEXT,
                    host TEXT,
                    project TEXT,
                    topic TEXT,
                    previous_status TEXT,
                    status TEXT,
                    title TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    payload_json TEXT
                );

                CREATE TABLE reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    fire_at TEXT NOT NULL,
                    title TEXT NOT NULL,
                    message TEXT NOT NULL,
                    wake_prompt TEXT,
                    status TEXT NOT NULL DEFAULT 'pending',
                    fired_at TEXT
                );
                INSERT INTO reminders (created_at, fire_at, title, message, status)
                VALUES ('2026-12-20T00:00:00Z', '2026-12-25T00:00:00Z', 'Legacy reminder', 'Ping', 'pending');",
            )
            .unwrap();
        }

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path());
        cfg.hub.host_alias = Some("mac-a".into());
        let now = chrono::TimeZone::with_ymd_and_hms(&Utc, 2026, 12, 24, 1, 0, 0)
            .single()
            .unwrap();
        let clock = Arc::new(MockClock::new(now));
        let store = MemoryStore::new(cfg, clock);

        // Legacy rows load cleanly and receive auto-generated UIDs when queued for sync.
        let recent = store.recent_episodes(None, 10).unwrap();
        assert_eq!(recent.len(), 1);
        assert_eq!(recent[0].summary, "Legacy episode before fleet sync");

        let unsynced_eps = store.unsynced_episodes(10).unwrap();
        assert_eq!(unsynced_eps.len(), 1);
        assert!(unsynced_eps[0].uid.is_some());
        assert_eq!(unsynced_eps[0].host, "mac-a");

        let unsynced_rems = store.unsynced_reminders(10).unwrap();
        assert_eq!(unsynced_rems.len(), 1);
        assert!(unsynced_rems[0].uid.is_some());
        assert_eq!(unsynced_rems[0].origin_host.as_deref(), Some("mac-a"));
        assert_eq!(unsynced_rems[0].target_host.as_deref(), Some("active"));
    }

    #[test]
    fn diff_review_regressions_conflict_copy_not_playbook_and_watch_thread_remote_env_isolation() {
        let tmp = TempDir::new().unwrap();
        let mem_dir = tmp.path().join("agent-desktop").join("copilot");
        let mut cfg = CopilotConfig::with_memory_dir(&mem_dir);
        cfg.hub.host_alias = Some("mac-a".into());
        cfg.fleet_meta.insert(
            "mac-a".into(),
            crate::types::FleetHostMeta {
                t3_environment_id: Some("env-a".into()),
                ..Default::default()
            },
        );
        let clock = Arc::new(MockClock::new(
            chrono::TimeZone::with_ymd_and_hms(&Utc, 2026, 12, 24, 1, 0, 0)
                .single()
                .unwrap(),
        ));
        let store = MemoryStore::new(cfg, clock);

        // #5: Conflict copy written next to playbook uses `.bak` and is invisible to `list_playbooks`.
        let pb_path = store
            .save_playbook("deploy", "# Deploy\nStep 1\n")
            .expect("save playbook");
        let conflict = store
            .write_conflict_copy(&pb_path, "mac-b", "# Old draft\n")
            .expect("write conflict copy");
        assert!(conflict.extension().and_then(|s| s.to_str()) == Some("bak"));
        assert_eq!(store.list_playbooks().unwrap(), vec!["deploy".to_string()]);

        // #6: Standard .../agent-desktop/copilot layout resolves shared config in parent dir.
        assert_eq!(
            crate::types::resolve_shared_config_path(Some(&mem_dir)),
            tmp.path()
                .join("agent-desktop")
                .join(crate::types::SHARED_CONFIG_FILENAME)
        );

        // #7: `watch_thread` for remote host `mac-b` (missing from fleet_meta) must NOT inherit `env-a`!
        let remote = store
            .watch_thread(
                "t3-remote-99",
                Some("mac-b"),
                Some("agent-desktop"),
                Some("remote build"),
                Some("running"),
                true,
                None,
            )
            .unwrap();
        assert_eq!(remote.host, "mac-b");
        assert_eq!(
            remote.environment_id, None,
            "remote host missing from fleet_meta must not inherit local_t3_environment_id"
        );
        // Local host watch DOES attach `env-a`.
        let local = store
            .watch_thread(
                "t3-local-1",
                Some("local"),
                Some("agent-desktop"),
                Some("local build"),
                Some("running"),
                true,
                None,
            )
            .unwrap();
        assert_eq!(local.host, "mac-a");
        assert_eq!(local.environment_id.as_deref(), Some("env-a"));
    }

    #[test]
    fn prune_stale_active_threads_prunes_unreachable_and_stale_waiting_and_preserves_environment_id()
     {
        let (_dir, clock, store) = make_store();
        let now = clock.now();

        let mk = |id: &str, status: &str, age_secs: i64, env_id: Option<&str>| TrackedThread {
            thread_id: id.into(),
            host: "local".into(),
            project: "agent-desktop".into(),
            topic: format!("topic {id}"),
            status: status.into(),
            updated_at: now - chrono::Duration::seconds(age_secs),
            pinned: false,
            archived: false,
            notify_on_settle: false,
            wake_prompt: None,
            environment_id: env_id.map(ToString::to_string),
        };

        let mut threads = vec![
            mk("t3-unreachable-old", "unreachable", 600, None),
            mk("t3-waiting-fresh", "waiting", 3600, None),
            mk("t3-waiting-stale", "waiting", 24 * 60 * 60, None),
        ];
        let mut pinned_waiting = mk("t3-waiting-pinned", "waiting", 48 * 60 * 60, None);
        pinned_waiting.pinned = true;
        threads.push(pinned_waiting);

        prune_stale_active_threads(&mut threads, now);
        assert!(!threads.iter().any(|t| t.thread_id == "t3-unreachable-old"));
        assert!(!threads.iter().any(|t| t.thread_id == "t3-waiting-stale"));
        assert!(threads.iter().any(|t| t.thread_id == "t3-waiting-fresh"));
        assert!(threads.iter().any(|t| t.thread_id == "t3-waiting-pinned"));

        // upsert_tracked_thread normalizes local environment_id to None and preserves existing remote environment_id.
        let s1 = store
            .upsert_tracked_thread(mk("t3-local-env", "running", 0, Some("environment-local")))
            .unwrap();
        assert_eq!(s1.active_threads[0].environment_id, None);

        let s2 = store
            .upsert_tracked_thread(mk("t3-remote-env", "running", 0, Some("env-peer-1")))
            .unwrap();
        let rem = s2
            .active_threads
            .iter()
            .find(|t| t.thread_id == "t3-remote-env")
            .unwrap();
        assert_eq!(rem.environment_id.as_deref(), Some("env-peer-1"));

        let s3 = store
            .upsert_tracked_thread(mk("t3-remote-env", "waiting", 0, None))
            .unwrap();
        let rem_updated = s3
            .active_threads
            .iter()
            .find(|t| t.thread_id == "t3-remote-env")
            .unwrap();
        assert_eq!(rem_updated.environment_id.as_deref(), Some("env-peer-1"));
        assert_eq!(rem_updated.status, "waiting");

        // prune_tracked_threads archives stale waiting threads (>= 24h) while keeping fresh waiting threads.
        let stale_wait_state = DeskState {
            active_threads: vec![
                mk("t3-wait-fresh-prune", "waiting", 3600, None),
                mk("t3-wait-stale-prune", "waiting", 24 * 60 * 60 + 60, None),
            ],
            ..DeskState::default()
        };
        // Write raw JSON directly so save_desk_state's automatic pruning doesn't drop it before testing prune_tracked_threads.
        std::fs::write(
            &store.config().desk_state_path,
            serde_json::to_vec_pretty(&stale_wait_state).unwrap(),
        )
        .unwrap();
        let report = store.prune_tracked_threads(None, false).unwrap();
        assert_eq!(report.archived_ids, vec!["t3-wait-stale-prune".to_string()]);
        let after_prune = store.load_desk_state().unwrap();
        assert!(
            !after_prune
                .active_threads
                .iter()
                .find(|t| t.thread_id == "t3-wait-fresh-prune")
                .unwrap()
                .archived
        );
        assert!(
            after_prune
                .active_threads
                .iter()
                .find(|t| t.thread_id == "t3-wait-stale-prune")
                .unwrap()
                .archived
        );
    }

    #[test]
    fn list_recent_episodes_filters_by_app_and_host_without_creating_db() {
        let (_dir, clock, store) = make_store();
        assert!(!store.config().history_db_path.exists());
        assert!(
            store
                .list_recent_episodes(None, None, 10)
                .unwrap()
                .is_empty()
        );
        assert!(
            !store.config().history_db_path.exists(),
            "list_recent_episodes must not create an empty history.db on disk"
        );

        let entries = [
            ("Terminal", "local", "First terminal turn"),
            ("Safari", "local", "Browser lookup"),
            ("Terminal", "remote-mac", "Remote build check"),
            ("Terminal", "local", "Latest terminal turn"),
        ];
        for (idx, (app, host, summary)) in entries.into_iter().enumerate() {
            if idx > 0 {
                clock.advance(Duration::seconds(10));
            }
            store
                .record_episode(&EpisodicRecord {
                    id: 0,
                    uid: None,
                    timestamp: clock.now(),
                    app: Some(app.into()),
                    host: host.into(),
                    summary: summary.into(),
                    thread_id: None,
                    pr_url: None,
                    board_id: None,
                    hub_seq: None,
                })
                .expect("record episode");
        }

        // Unfiltered returns newest-first up to limit.
        let latest2 = store.list_recent_episodes(None, None, 2).unwrap();
        assert_eq!(
            latest2
                .iter()
                .map(|e| e.summary.as_str())
                .collect::<Vec<_>>(),
            vec!["Latest terminal turn", "Remote build check"]
        );

        // Case-insensitive app + host filters.
        let filtered = store
            .list_recent_episodes(Some("terminal"), Some("LOCAL"), 10)
            .unwrap();
        assert_eq!(
            filtered
                .iter()
                .map(|e| e.summary.as_str())
                .collect::<Vec<_>>(),
            vec!["Latest terminal turn", "First terminal turn"]
        );
        assert!(
            store
                .list_recent_episodes(None, None, 0)
                .unwrap()
                .is_empty()
        );
    }
}
