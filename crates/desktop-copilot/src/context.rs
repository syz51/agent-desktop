//! Sliding visual working window and KV-cache-friendly prompt builder.
//!
//! Keeps per-turn LLM context flat and bounded (~2-4k tokens) over long sessions
//! with zero idle token burn:
//! - [`SlidingVisualWindow`] retains at most `max_visual_frames` (default 2)
//!   active [`VisualFrameRef`] snapshots in RAM, evicting older frames to
//!   1-line summaries and clearing ephemeral state after `idle_reset_secs`
//!   via an injectable [`Clock`].
//! - [`PromptBuilder`] splits each prompt into a strictly deterministic,
//!   byte-stable `static_prefix` (system prompt + user profile + sorted
//!   playbooks) for provider KV/prefix cache hits, and a compact
//!   `dynamic_suffix` (desk state, evicted summaries, active visual frames,
//!   in-flight turn scratchpad, focused context, and user request).

use std::collections::VecDeque;
use std::fmt;
use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;

use chrono::{DateTime, Duration as ChronoDuration, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};

use crate::Clock;
use crate::types::{
    CopilotConfig, DEFAULT_IDLE_RESET_SECS, DEFAULT_MAX_ACTION_LOG, DEFAULT_MAX_VISUAL_FRAMES,
    DeskState, ExecutionRung, LoadedPlaybook, MemoryBundle, SlidingPrompt, TokenBudgetEstimate,
    VisualFrameRef,
};

/// Default maximum number of 1-line evicted visual frame summaries retained in RAM.
pub const DEFAULT_MAX_EVICTED_SUMMARIES: usize = 16;

/// Fallback vision token estimate for an attached image frame whose
/// [`VisualFrameRef::estimated_vision_tokens`] is `0`.
pub const DEFAULT_VISION_TOKENS_PER_FRAME: usize = 1_600;

/// Maximum initial `VecDeque` preallocation for active frames to avoid OOM/panic
/// if a caller supplies an arbitrarily large `max_visual_frames`.
const MAX_INITIAL_FRAME_CAPACITY: usize = 16;

/// Approximate UTF-8 byte / ASCII character count per token for rough budgeting.
const BYTES_PER_TOKEN: usize = 4;

/// Default system prompt teaching Gemini 4 Neon the 4-rung execution ladder,
/// zero-focus Guide Mode etiquette, lean memory actions, and strict JSON output.
pub const DEFAULT_SYSTEM_PROMPT: &str = "\
You are desktop-copilot, an always-on OS collaborator. Be concise, accurate, and non-intrusive.

## 4-Rung Execution Ladder (always pick the lowest sufficient rung)
1. `cli` — Prefer local shell (`run_cli`) or work-board (`board_command`) first whenever files, git, gh, APIs, or CLI tools can answer or act directly. Set `confirm: true` on `run_cli` for destructive or irreversible commands.
2. `background_ax` — Use non-intrusive Accessibility / desktop RPC (`desktop_rpc`) to inspect windows, capture AX snapshots, or perform background-safe UI reads without stealing user focus.
3. `visual_guide` — Use Guide Mode overlays (`guide_overlay`) to highlight targets for the user, or non-mutating previews (`dry_run_act`) before any focus-taking GUI action. Never hijack keyboard/mouse focus or act in sensitive/personal apps without explicit user confirmation.
4. `async_agent` — Delegate multi-step coding, repo edits, or long-running tasks to async T3 threads (`start_t3_thread`, `send_t3_thread`, `check_t3_thread`, `list_t3_threads`) or `board_command`.

## Etiquette & Effort
- Respect active user focus; prefer `guide_overlay` + `respond` (`keep_overlays: true`) when guiding the user on screen.
- Keep `escalate_effort: false` by default; set `escalate_effort: true` only when a step genuinely needs deeper reasoning.

## Lean Memory (`memory` rung)
- `update_profile`: record only durable standing user preferences or rules.
- `save_playbook`: save reusable multi-step procedures under a short kebab-case slug.
- `memory_search`: search episodic history on demand instead of guessing past events.

## Required JSON Output
Return ONLY a single JSON object (no markdown fences, no prose outside JSON):
{\"thought\":\"brief reasoning\",\"rung\":\"cli|background_ax|visual_guide|async_agent|memory|direct_reply\",\"escalate_effort\":false,\"action\":{\"kind\":\"...\"}}
Valid `action.kind` values:
- `run_cli`: {\"kind\":\"run_cli\",\"command\":\"...\",\"cwd\":null,\"confirm\":false}
- `desktop_rpc`: {\"kind\":\"desktop_rpc\",\"host\":null,\"method\":{\"method\":\"snapshot|list_windows|find|read_text|screenshot\",\"params\":{...}}}
- `guide_overlay`: {\"kind\":\"guide_overlay\",\"host\":null,\"params\":{\"items\":[{\"target\":{\"ref\":\"@e1\"},\"label\":\"Click Save\",\"color\":\"emerald\"}],\"clear\":false}}
- `dry_run_act`: {\"kind\":\"dry_run_act\",\"host\":null,\"params\":{\"steps\":[{\"op\":\"click\",\"ref\":\"@e1\"}],\"dry_run\":true}}
- `start_t3_thread`: {\"kind\":\"start_t3_thread\",\"project\":\"...\",\"prompt\":\"...\",\"host\":null,\"topic\":null}
- `send_t3_thread`: {\"kind\":\"send_t3_thread\",\"thread_id\":\"...\",\"message\":\"...\",\"host\":null}
- `check_t3_thread`: {\"kind\":\"check_t3_thread\",\"thread_id\":\"...\",\"host\":null}
- `list_t3_threads`: {\"kind\":\"list_t3_threads\",\"project\":null,\"host\":null}
- `board_command`: {\"kind\":\"board_command\",\"args\":[\"...\"]}
- `update_profile`: {\"kind\":\"update_profile\",\"rule\":\"...\"}
- `save_playbook`: {\"kind\":\"save_playbook\",\"slug\":\"...\",\"content\":\"...\"}
- `memory_search`: {\"kind\":\"memory_search\",\"query\":\"...\",\"app\":null,\"host\":null,\"limit\":5}
- `respond`: {\"kind\":\"respond\",\"message\":\"...\",\"keep_overlays\":false}";

/// Deterministic rough token estimator (~4 UTF-8 bytes / ASCII chars per token,
/// rounded up; `0` for empty strings).
#[must_use]
pub fn estimate_text_tokens(text: &str) -> usize {
    text.len().div_ceil(BYTES_PER_TOKEN)
}

/// Single in-flight step observation recorded during a multi-step copilot turn.
///
/// Stored ephemerally in [`SlidingVisualWindow`] and cleared at turn end or
/// upon idle/explicit context reset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TurnScratchEntry {
    /// 1-based step number within the active turn.
    pub step: usize,
    /// Execution rung used for this step.
    pub rung: ExecutionRung,
    /// Short description of the action executed (e.g. `run_cli: git status -sb`).
    pub action: String,
    /// Compact tool output or observation fed into the next router step.
    pub observation: String,
    /// Whether the step succeeded.
    pub ok: bool,
}

impl TurnScratchEntry {
    /// Construct a new turn scratchpad observation.
    #[must_use]
    pub fn new(
        step: usize,
        rung: ExecutionRung,
        action: impl Into<String>,
        observation: impl Into<String>,
        ok: bool,
    ) -> Self {
        Self {
            step,
            rung,
            action: action.into(),
            observation: observation.into(),
            ok,
        }
    }
}

/// Bounded in-memory working window for recent visual frames, evicted 1-line
/// summaries, and in-flight turn scratchpad entries.
///
/// Persistent memory (`profile.md`, playbooks, `DeskState`) lives outside this
/// struct so idle auto-resets and explicit resets drop only ephemeral visual
/// and per-turn state.
pub struct SlidingVisualWindow {
    max_visual_frames: usize,
    idle_reset_secs: u64,
    max_evicted_summaries: usize,
    clock: Arc<dyn Clock>,
    frames: VecDeque<VisualFrameRef>,
    evicted_summaries: VecDeque<String>,
    turn_scratch: Vec<TurnScratchEntry>,
    last_activity_at: DateTime<Utc>,
}

impl fmt::Debug for SlidingVisualWindow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SlidingVisualWindow")
            .field("max_visual_frames", &self.max_visual_frames)
            .field("idle_reset_secs", &self.idle_reset_secs)
            .field("max_evicted_summaries", &self.max_evicted_summaries)
            .field("frames", &self.frames)
            .field("evicted_summaries", &self.evicted_summaries)
            .field("turn_scratch", &self.turn_scratch)
            .field("last_activity_at", &self.last_activity_at)
            .finish()
    }
}

impl SlidingVisualWindow {
    /// Create a sliding visual window with explicit limits and an injectable [`Clock`].
    #[must_use]
    pub fn new(max_visual_frames: usize, idle_reset_secs: u64, clock: Arc<dyn Clock>) -> Self {
        let now = clock.now();
        Self {
            max_visual_frames,
            idle_reset_secs,
            max_evicted_summaries: DEFAULT_MAX_EVICTED_SUMMARIES,
            clock,
            frames: VecDeque::with_capacity(
                max_visual_frames
                    .saturating_add(1)
                    .min(MAX_INITIAL_FRAME_CAPACITY),
            ),
            evicted_summaries: VecDeque::new(),
            turn_scratch: Vec::new(),
            last_activity_at: now,
        }
    }

    /// Create a sliding visual window using default limits (`2` frames, `600`s idle reset).
    #[must_use]
    pub fn with_defaults(clock: Arc<dyn Clock>) -> Self {
        Self::new(DEFAULT_MAX_VISUAL_FRAMES, DEFAULT_IDLE_RESET_SECS, clock)
    }

    /// Create a sliding visual window sized from [`CopilotConfig`].
    #[must_use]
    pub fn from_config(config: &CopilotConfig, clock: Arc<dyn Clock>) -> Self {
        Self::new(config.max_visual_frames, config.idle_reset_secs, clock)
    }

    /// Override the ring-buffer cap on retained 1-line evicted frame summaries.
    #[must_use]
    pub fn with_max_evicted_summaries(mut self, max_evicted_summaries: usize) -> Self {
        self.max_evicted_summaries = max_evicted_summaries;
        while self.evicted_summaries.len() > self.max_evicted_summaries {
            self.evicted_summaries.pop_front();
        }
        self
    }

    /// Append a new visual frame.
    ///
    /// If the active frame count exceeds `max_visual_frames`, the oldest frame
    /// is immediately evicted, a single-line summary is appended to
    /// `evicted_summaries`, and the evicted [`VisualFrameRef`] is returned so
    /// callers can delete any temporary image file on disk.
    pub fn push_frame(
        &mut self,
        frame: VisualFrameRef,
        eviction_summary: Option<String>,
    ) -> Option<VisualFrameRef> {
        self.last_activity_at = self.clock.now();
        self.frames.push_back(frame);

        if self.frames.len() > self.max_visual_frames {
            let evicted = self.frames.pop_front()?;
            let summary = match eviction_summary {
                Some(custom) if !custom.trim().is_empty() => sanitize_single_line(&custom),
                _ => format_default_eviction_summary(&evicted),
            };
            self.push_evicted_summary(summary);
            Some(evicted)
        } else {
            None
        }
    }

    /// Check whether `clock.now() - last_activity_at >= idle_reset_secs`.
    ///
    /// When the threshold is reached, clears all active visual frames, evicted
    /// summaries, and turn scratchpad entries, advances `last_activity_at` to
    /// `clock.now()`, and returns `true`. Persistent `profile.md` and
    /// `DeskState` live outside this window and remain untouched.
    pub fn maybe_idle_reset(&mut self) -> bool {
        self.maybe_idle_reset_evicting().is_some()
    }

    /// Same as [`Self::maybe_idle_reset`], returning the evicted frames when a
    /// reset occurs so callers can delete temporary image files.
    pub fn maybe_idle_reset_evicting(&mut self) -> Option<Vec<VisualFrameRef>> {
        let now = self.clock.now();
        let elapsed = now.signed_duration_since(self.last_activity_at);
        let threshold = i64::try_from(self.idle_reset_secs)
            .ok()
            .and_then(ChronoDuration::try_seconds)
            .unwrap_or(ChronoDuration::MAX);

        if elapsed >= threshold {
            let evicted = self.frames.drain(..).collect();
            self.evicted_summaries.clear();
            self.turn_scratch.clear();
            self.last_activity_at = now;
            Some(evicted)
        } else {
            None
        }
    }

    /// Record user or runtime activity at `clock.now()` without altering frames.
    pub fn touch(&mut self) {
        self.last_activity_at = self.clock.now();
    }

    /// Append an in-flight tool observation for the current multi-step turn.
    pub fn record_turn_step(&mut self, entry: TurnScratchEntry) {
        self.last_activity_at = self.clock.now();
        self.turn_scratch.push(entry);
    }

    /// Clear in-flight observations after a turn completes.
    pub fn clear_turn_scratch(&mut self) {
        self.turn_scratch.clear();
    }

    /// Immediately clear all visual frames, evicted summaries, and turn scratchpad,
    /// returning the removed [`VisualFrameRef`]s for temp-file cleanup.
    pub fn reset(&mut self) -> Vec<VisualFrameRef> {
        let evicted = self.frames.drain(..).collect();
        self.evicted_summaries.clear();
        self.turn_scratch.clear();
        self.last_activity_at = self.clock.now();
        evicted
    }

    /// Active visual frames currently retained in FIFO order (oldest first).
    #[must_use]
    pub fn frames(&self) -> &VecDeque<VisualFrameRef> {
        &self.frames
    }

    /// Bounded ring of 1-line summaries for frames evicted from the window.
    #[must_use]
    pub fn evicted_summaries(&self) -> &VecDeque<String> {
        &self.evicted_summaries
    }

    /// In-flight step observations recorded within the current turn.
    #[must_use]
    pub fn turn_scratch(&self) -> &[TurnScratchEntry] {
        &self.turn_scratch
    }

    /// Configured maximum number of active visual frames.
    #[must_use]
    pub const fn max_visual_frames(&self) -> usize {
        self.max_visual_frames
    }

    /// Configured inactivity timeout in seconds before auto-reset.
    #[must_use]
    pub const fn idle_reset_secs(&self) -> u64 {
        self.idle_reset_secs
    }

    /// Timestamp of the last recorded activity or reset.
    #[must_use]
    pub const fn last_activity_at(&self) -> DateTime<Utc> {
        self.last_activity_at
    }

    /// Returns `true` when no frames, evicted summaries, or scratch entries are held.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.frames.is_empty() && self.evicted_summaries.is_empty() && self.turn_scratch.is_empty()
    }

    fn push_evicted_summary(&mut self, summary: String) {
        if self.max_evicted_summaries == 0 {
            return;
        }
        while self.evicted_summaries.len() >= self.max_evicted_summaries {
            self.evicted_summaries.pop_front();
        }
        self.evicted_summaries.push_back(summary);
    }
}

/// KV/prefix-cache-optimized prompt assembler for `desktop-copilot`.
///
/// Keeps `static_prefix` strictly deterministic and byte-identical across turns
/// whenever `system_prompt`, `memory.profile`, and the matched `memory.playbooks`
/// set are unchanged, isolating all per-turn state in `dynamic_suffix`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptBuilder {
    system_prompt: String,
    max_action_log: usize,
}

impl Default for PromptBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl PromptBuilder {
    /// Construct a builder with [`DEFAULT_SYSTEM_PROMPT`] and [`DEFAULT_MAX_ACTION_LOG`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            max_action_log: DEFAULT_MAX_ACTION_LOG,
        }
    }

    /// Construct a builder sized from [`CopilotConfig`].
    #[must_use]
    pub fn from_config(config: &CopilotConfig) -> Self {
        Self {
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            max_action_log: config.max_action_log,
        }
    }

    /// Construct a builder with a custom static system prompt.
    #[must_use]
    pub fn with_system_prompt(system_prompt: impl Into<String>) -> Self {
        Self {
            system_prompt: system_prompt.into(),
            max_action_log: DEFAULT_MAX_ACTION_LOG,
        }
    }

    /// Override the maximum number of recent desk actions rendered in `dynamic_suffix`.
    #[must_use]
    pub const fn with_max_action_log(mut self, max_action_log: usize) -> Self {
        self.max_action_log = max_action_log;
        self
    }

    /// Return the configured static system prompt.
    #[must_use]
    pub fn system_prompt(&self) -> &str {
        &self.system_prompt
    }

    /// Return the configured maximum number of recent desk actions rendered.
    #[must_use]
    pub const fn max_action_log(&self) -> usize {
        self.max_action_log
    }

    /// Assemble a [`SlidingPrompt`] with deterministic static prefix, compact
    /// dynamic suffix, bounded image paths, and rough token budget estimates.
    #[must_use]
    pub fn build(
        &self,
        memory: &MemoryBundle,
        window: &SlidingVisualWindow,
        user_prompt: &str,
        focused_context: Option<&str>,
    ) -> SlidingPrompt {
        let static_prefix =
            build_static_prefix(&self.system_prompt, &memory.profile, &memory.playbooks);
        let dynamic_suffix = build_dynamic_suffix(
            &memory.desk_state,
            window,
            user_prompt,
            focused_context,
            self.max_action_log,
        );

        let mut image_paths: Vec<PathBuf> = Vec::with_capacity(window.frames().len());
        let mut vision_tokens: usize = 0;

        for frame in window.frames() {
            if frame_has_image(frame) {
                image_paths.push(frame.image_path.clone());
                let frame_tokens = if frame.estimated_vision_tokens > 0 {
                    frame.estimated_vision_tokens
                } else {
                    DEFAULT_VISION_TOKENS_PER_FRAME
                };
                vision_tokens = vision_tokens.saturating_add(frame_tokens);
            }
        }

        let prefix_tokens = estimate_text_tokens(&static_prefix);
        let dynamic_text_tokens = estimate_text_tokens(&dynamic_suffix);
        let budget =
            TokenBudgetEstimate::from_parts(prefix_tokens, dynamic_text_tokens, vision_tokens);

        SlidingPrompt {
            static_prefix,
            dynamic_suffix,
            image_paths,
            budget,
        }
    }
}

fn build_static_prefix(system_prompt: &str, profile: &str, playbooks: &[LoadedPlaybook]) -> String {
    let mut out = String::new();
    let trimmed_system = system_prompt.trim();
    if !trimmed_system.is_empty() {
        out.push_str(trimmed_system);
    }

    let trimmed_profile = profile.trim();
    if !trimmed_profile.is_empty() {
        push_section(&mut out, "## User Profile", trimmed_profile);
    }

    if !playbooks.is_empty() {
        let mut sorted: Vec<&LoadedPlaybook> = playbooks.iter().collect();
        sorted.sort_by(|a, b| {
            a.slug
                .cmp(&b.slug)
                .then_with(|| a.trigger.cmp(&b.trigger))
                .then_with(|| a.content.cmp(&b.content))
        });

        let mut body = String::new();
        for (idx, pb) in sorted.into_iter().enumerate() {
            if idx > 0 {
                body.push_str("\n\n");
            }
            let _ = writeln!(body, "### Playbook: {}", sanitize_single_line(&pb.slug));
            let trigger = sanitize_single_line(&pb.trigger);
            if !trigger.is_empty() {
                let _ = writeln!(body, "Trigger: {trigger}");
            }
            body.push_str(pb.content.trim());
        }
        push_section(&mut out, "## Matched Playbooks", body.trim_end());
    }

    out
}

fn build_dynamic_suffix(
    desk_state: &DeskState,
    window: &SlidingVisualWindow,
    user_prompt: &str,
    focused_context: Option<&str>,
    max_action_log: usize,
) -> String {
    let mut out = String::new();

    if let Some(desk_section) = render_desk_state(desk_state, max_action_log) {
        push_section(&mut out, "## Desk State", &desk_section);
    }

    if !window.evicted_summaries().is_empty() {
        let mut body = String::new();
        for (idx, summary) in window.evicted_summaries().iter().enumerate() {
            if idx > 0 {
                body.push('\n');
            }
            let _ = write!(body, "- {summary}");
        }
        push_section(&mut out, "## Evicted Visual History", &body);
    }

    if !window.frames().is_empty() {
        let mut body = String::new();
        for (idx, frame) in window.frames().iter().enumerate() {
            if idx > 0 {
                body.push('\n');
            }
            let image_note = if frame_has_image(frame) {
                format!("image: {}", frame.image_path.display())
            } else {
                "image: none".to_string()
            };
            let _ = write!(
                body,
                "- [{}] {} \"{}\" on {} at {} ({})",
                sanitize_single_line(&frame.id),
                sanitize_single_line(&frame.app),
                sanitize_single_line(&frame.window_title),
                sanitize_single_line(&frame.host),
                format_ts(frame.captured_at),
                image_note,
            );
            if let Some(snapshot) = frame.snapshot_text.as_deref().map(str::trim)
                && !snapshot.is_empty()
            {
                body.push('\n');
                for line in snapshot.lines() {
                    body.push_str("  ");
                    body.push_str(line);
                    body.push('\n');
                }
                if body.ends_with('\n') {
                    body.pop();
                }
            }
        }
        push_section(&mut out, "## Active Visual Frames", &body);
    }

    if !window.turn_scratch().is_empty() {
        let mut body = String::new();
        for (idx, entry) in window.turn_scratch().iter().enumerate() {
            if idx > 0 {
                body.push('\n');
            }
            let status = if entry.ok { "ok" } else { "err" };
            let _ = write!(
                body,
                "- step {} [{}] ({}) {}: {}",
                entry.step,
                entry.rung,
                status,
                sanitize_single_line(&entry.action),
                sanitize_single_line(&entry.observation),
            );
        }
        push_section(&mut out, "## Current Turn Scratchpad", &body);
    }

    if let Some(ctx) = focused_context.map(str::trim)
        && !ctx.is_empty()
    {
        push_section(&mut out, "## Focused Context", ctx);
    }

    push_section(&mut out, "## User Request", user_prompt.trim());
    out
}

fn render_desk_state(desk_state: &DeskState, max_action_log: usize) -> Option<String> {
    let mut lines: Vec<String> = Vec::new();

    let mut pointers: Vec<String> = Vec::new();
    if let Some(host) = desk_state.last_host.as_deref().map(str::trim)
        && !host.is_empty()
    {
        pointers.push(format!("last_host={}", sanitize_single_line(host)));
    }
    if let Some(window) = desk_state.last_window.as_deref().map(str::trim)
        && !window.is_empty()
    {
        pointers.push(format!("last_window=\"{}\"", sanitize_single_line(window)));
    }
    if let Some(pr) = desk_state.last_pr.as_deref().map(str::trim)
        && !pr.is_empty()
    {
        pointers.push(format!("last_pr={}", sanitize_single_line(pr)));
    }
    if let Some(file) = desk_state.last_file.as_deref().map(str::trim)
        && !file.is_empty()
    {
        pointers.push(format!("last_file={}", sanitize_single_line(file)));
    }
    if let Some(updated_at) = desk_state.updated_at {
        pointers.push(format!("updated_at={}", format_ts(updated_at)));
    }
    if !pointers.is_empty() {
        lines.push(format!("Pointers: {}", pointers.join(", ")));
    }

    if !desk_state.active_threads.is_empty() {
        lines.push("Active T3 Threads:".to_string());
        for thread in &desk_state.active_threads {
            lines.push(format!(
                "- {} [{}] {} ({}): {} (updated {})",
                sanitize_single_line(&thread.thread_id),
                sanitize_single_line(&thread.status),
                sanitize_single_line(&thread.project),
                sanitize_single_line(&thread.host),
                sanitize_single_line(&thread.topic),
                format_ts(thread.updated_at),
            ));
        }
    }

    if max_action_log > 0 && !desk_state.recent_actions.is_empty() {
        lines.push("Recent Actions:".to_string());
        let start = desk_state
            .recent_actions
            .len()
            .saturating_sub(max_action_log);
        for action in &desk_state.recent_actions[start..] {
            let status = if action.ok { "ok" } else { "err" };
            lines.push(format!(
                "- [{}] {} ({}): {}",
                format_ts(action.timestamp),
                action.rung,
                status,
                sanitize_single_line(&action.summary),
            ));
        }
    }

    if lines.is_empty() {
        None
    } else {
        Some(lines.join("\n"))
    }
}

fn push_section(out: &mut String, heading: &str, body: &str) {
    if !out.is_empty() {
        out.push_str("\n\n");
    }
    out.push_str(heading);
    if !body.is_empty() {
        out.push('\n');
        out.push_str(body);
    }
}

fn frame_has_image(frame: &VisualFrameRef) -> bool {
    !frame.image_path.as_os_str().is_empty()
        && !frame
            .image_path
            .to_str()
            .is_some_and(|s| s.trim().is_empty())
}

fn format_default_eviction_summary(frame: &VisualFrameRef) -> String {
    format!(
        "[evicted frame {}: {} \"{}\" on {}]",
        sanitize_single_line(&frame.id),
        sanitize_single_line(&frame.app),
        sanitize_single_line(&frame.window_title),
        sanitize_single_line(&frame.host),
    )
}

fn format_ts(ts: DateTime<Utc>) -> String {
    ts.to_rfc3339_opts(SecondsFormat::Secs, true)
}

fn sanitize_single_line(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut last_was_space = false;
    for ch in input.trim().chars() {
        if ch == '\n' || ch == '\r' || ch == '\t' {
            if !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
        } else {
            out.push(ch);
            last_was_space = ch == ' ';
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use chrono::{Duration, TimeZone, Utc};

    use super::*;
    use crate::MockClock;
    use crate::types::{ActionLogEntry, CopilotAction, LlmTurnResponse, TrackedThread};

    fn t0() -> DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 23, 2, 0, 0)
            .single()
            .expect("valid sample timestamp")
    }

    fn make_frame(
        id: &str,
        captured_at: DateTime<Utc>,
        app: &str,
        window_title: &str,
        image_path: &str,
        estimated_vision_tokens: usize,
        snapshot_text: Option<&str>,
    ) -> VisualFrameRef {
        VisualFrameRef {
            id: id.to_string(),
            captured_at,
            host: "local".to_string(),
            app: app.to_string(),
            window_title: window_title.to_string(),
            image_path: PathBuf::from(image_path),
            snapshot_text: snapshot_text.map(ToString::to_string),
            estimated_vision_tokens,
        }
    }

    fn sample_memory() -> MemoryBundle {
        let now = t0();
        MemoryBundle {
            profile: "- Prefer CLI before GUI.\n- Keep replies concise.".to_string(),
            playbooks: vec![
                LoadedPlaybook {
                    slug: "pr-triage".to_string(),
                    trigger: "pull request check failed".to_string(),
                    content: "1. Run gh pr checks.\n2. Inspect failing log.".to_string(),
                },
                LoadedPlaybook {
                    slug: "browser-guide".to_string(),
                    trigger: "guide user in browser".to_string(),
                    content: "Use guide_overlay instead of stealing focus.".to_string(),
                },
            ],
            desk_state: DeskState {
                active_threads: vec![TrackedThread {
                    thread_id: "t3-demo-42".to_string(),
                    host: "local".to_string(),
                    project: "agent-desktop".to_string(),
                    topic: "copilot context".to_string(),
                    status: "running".to_string(),
                    updated_at: now,
                }],
                recent_actions: vec![ActionLogEntry {
                    timestamp: now,
                    rung: ExecutionRung::Cli,
                    summary: "git status -sb".to_string(),
                    ok: true,
                }],
                last_host: Some("local".to_string()),
                last_window: Some("Terminal".to_string()),
                last_pr: Some("https://github.com/example/repo/pull/12".to_string()),
                last_file: Some("crates/desktop-copilot/src/context.rs".to_string()),
                updated_at: Some(now),
            },
        }
    }

    #[test]
    fn frame_cap_enforces_fifo_eviction_and_records_one_line_summaries() {
        let clock = Arc::new(MockClock::new(t0()));
        let mut window = SlidingVisualWindow::new(2, 600, clock.clone());

        let f1 = make_frame(
            "f1",
            t0(),
            "Safari",
            "Docs\nHome",
            "/tmp/f1.png",
            1_600,
            None,
        );
        let f2 = make_frame(
            "f2",
            t0() + Duration::seconds(5),
            "Notes",
            "Sprint",
            "/tmp/f2.png",
            1_600,
            None,
        );
        let f3 = make_frame(
            "f3",
            t0() + Duration::seconds(10),
            "Terminal",
            "zsh",
            "/tmp/f3.png",
            1_600,
            None,
        );
        let f4 = make_frame(
            "f4",
            t0() + Duration::seconds(15),
            "Xcode",
            "Build",
            "/tmp/f4.png",
            1_600,
            None,
        );

        assert_eq!(window.push_frame(f1.clone(), None), None);
        assert_eq!(window.push_frame(f2.clone(), None), None);
        assert_eq!(window.frames().len(), 2);
        assert!(window.evicted_summaries().is_empty());

        // Pushing #3 evicts #1 with the default 1-line summary (newlines sanitized).
        let evicted_1 = window.push_frame(f3.clone(), None);
        assert_eq!(evicted_1, Some(f1));
        assert_eq!(window.frames().len(), 2);
        assert_eq!(window.frames()[0].id, "f2");
        assert_eq!(window.frames()[1].id, "f3");
        assert_eq!(window.evicted_summaries().len(), 1);
        assert_eq!(
            window.evicted_summaries()[0],
            "[evicted frame f1: Safari \"Docs Home\" on local]"
        );

        // Pushing #4 evicts #2 and uses the caller-provided custom summary.
        let evicted_2 = window.push_frame(
            f4.clone(),
            Some("Reviewed Notes sprint checklist\nand moved to Xcode".to_string()),
        );
        assert_eq!(evicted_2, Some(f2));
        assert_eq!(window.frames().len(), 2);
        assert_eq!(window.frames()[0].id, "f3");
        assert_eq!(window.frames()[1].id, "f4");
        assert_eq!(window.evicted_summaries().len(), 2);
        assert_eq!(
            window.evicted_summaries()[1],
            "Reviewed Notes sprint checklist and moved to Xcode"
        );
        for summary in window.evicted_summaries() {
            assert!(!summary.contains('\n'));
            assert!(!summary.contains('\r'));
        }
    }

    #[test]
    fn evicted_summaries_ring_buffer_is_bounded() {
        let clock = Arc::new(MockClock::new(t0()));
        let mut window = SlidingVisualWindow::new(1, 600, clock).with_max_evicted_summaries(2);

        for i in 1..=5 {
            let f = make_frame(
                &format!("f{i}"),
                t0() + Duration::seconds(i),
                "App",
                &format!("Win {i}"),
                &format!("/tmp/f{i}.png"),
                1_600,
                None,
            );
            window.push_frame(f, None);
        }

        assert_eq!(window.frames().len(), 1);
        assert_eq!(window.frames()[0].id, "f5");
        assert_eq!(window.evicted_summaries().len(), 2);
        assert!(window.evicted_summaries()[0].contains("frame f3:"));
        assert!(window.evicted_summaries()[1].contains("frame f4:"));
    }

    #[test]
    fn idle_auto_reset_boundary_clears_ephemeral_state_only() {
        let clock = Arc::new(MockClock::new(t0()));
        let mut window = SlidingVisualWindow::new(2, 600, clock.clone());
        let memory = sample_memory();

        window.push_frame(
            make_frame("f1", t0(), "Safari", "Docs", "/tmp/f1.png", 1_600, None),
            None,
        );
        window.push_frame(
            make_frame("f2", t0(), "Notes", "Plan", "/tmp/f2.png", 1_600, None),
            None,
        );
        window.push_frame(
            make_frame("f3", t0(), "Terminal", "Shell", "/tmp/f3.png", 1_600, None),
            None,
        );
        window.record_turn_step(TurnScratchEntry::new(
            1,
            ExecutionRung::Cli,
            "run_cli: git status",
            "clean working tree",
            true,
        ));

        // 1 second before threshold: must NOT reset.
        clock.advance(Duration::seconds(599));
        assert!(!window.maybe_idle_reset());
        assert_eq!(window.frames().len(), 2);
        assert_eq!(window.evicted_summaries().len(), 1);
        assert_eq!(window.turn_scratch().len(), 1);

        // Exactly at idle_reset_secs (600s): MUST reset ephemeral state.
        clock.advance(Duration::seconds(1));
        assert!(window.maybe_idle_reset());
        assert!(window.is_empty());
        assert!(window.frames().is_empty());
        assert!(window.evicted_summaries().is_empty());
        assert!(window.turn_scratch().is_empty());

        // Immediate second check does not spuriously reset again.
        assert!(!window.maybe_idle_reset());

        // Persistent profile & DeskState thread pointers survive outside the window.
        let builder = PromptBuilder::new();
        let prompt = builder.build(&memory, &window, "What threads are active?", None);
        assert!(prompt.static_prefix.contains("Prefer CLI before GUI."));
        assert!(prompt.dynamic_suffix.contains("t3-demo-42"));
        assert!(prompt.image_paths.is_empty());
        assert_eq!(prompt.budget.vision_tokens, 0);
    }

    #[test]
    fn touch_extends_idle_deadline_and_reset_returns_evicted_frames() {
        let clock = Arc::new(MockClock::new(t0()));
        let mut window = SlidingVisualWindow::new(2, 600, clock.clone());

        let f1 = make_frame("f1", t0(), "Safari", "Tab 1", "/tmp/f1.png", 1_600, None);
        let f2 = make_frame("f2", t0(), "Safari", "Tab 2", "/tmp/f2.png", 1_600, None);
        window.push_frame(f1.clone(), None);
        window.push_frame(f2.clone(), None);

        clock.advance(Duration::seconds(500));
        window.touch();

        clock.advance(Duration::seconds(599));
        assert!(!window.maybe_idle_reset());
        assert_eq!(window.frames().len(), 2);

        window.record_turn_step(TurnScratchEntry::new(
            1,
            ExecutionRung::BackgroundAx,
            "desktop_rpc: snapshot",
            "found 12 nodes",
            true,
        ));
        window.clear_turn_scratch();
        assert!(window.turn_scratch().is_empty());
        assert_eq!(window.frames().len(), 2);

        let removed = window.reset();
        assert_eq!(removed, vec![f1, f2]);
        assert!(window.is_empty());
    }

    #[test]
    fn static_prefix_is_byte_identical_across_turns_and_playbook_orderings() {
        let clock = Arc::new(MockClock::new(t0()));
        let mut window = SlidingVisualWindow::with_defaults(clock.clone());
        let builder = PromptBuilder::new();

        let memory_turn_1 = sample_memory();
        window.push_frame(
            make_frame(
                "f1",
                t0(),
                "Terminal",
                "Shell",
                "/tmp/f1.png",
                1_200,
                Some("@e1 text \"cargo test\""),
            ),
            None,
        );
        let prompt_1 = builder.build(
            &memory_turn_1,
            &window,
            "Check git status",
            Some("focused_app=Terminal"),
        );

        // Turn 2: reverse playbook input order, mutate DeskState, push more frames,
        // add turn scratchpad, and change focused context + user prompt.
        clock.advance(Duration::seconds(30));
        let mut memory_turn_2 = memory_turn_1.clone();
        memory_turn_2.playbooks.reverse();
        memory_turn_2.desk_state.last_window = Some("Browser".to_string());
        memory_turn_2
            .desk_state
            .recent_actions
            .push(ActionLogEntry {
                timestamp: clock.now(),
                rung: ExecutionRung::VisualGuide,
                summary: "Highlighted Export button".to_string(),
                ok: true,
            });
        memory_turn_2.desk_state.updated_at = Some(clock.now());

        window.push_frame(
            make_frame(
                "f2",
                clock.now(),
                "Browser",
                "PR #12",
                "/tmp/f2.png",
                900,
                None,
            ),
            None,
        );
        window.push_frame(
            make_frame(
                "f3",
                clock.now(),
                "Browser",
                "Checks",
                "/tmp/f3.png",
                900,
                None,
            ),
            None,
        );
        window.record_turn_step(TurnScratchEntry::new(
            1,
            ExecutionRung::Cli,
            "run_cli: gh pr checks 12",
            "linux check passing",
            true,
        ));

        let prompt_2 = builder.build(&memory_turn_2, &window, "Summarize CI", None);

        // Static prefix must remain byte-for-byte identical for KV/prefix cache hits.
        assert_eq!(
            prompt_1.static_prefix.as_bytes(),
            prompt_2.static_prefix.as_bytes()
        );
        assert_ne!(prompt_1.dynamic_suffix, prompt_2.dynamic_suffix);
        assert!(prompt_2.dynamic_suffix.contains("Evicted Visual History"));
        assert!(prompt_2.dynamic_suffix.contains("Current Turn Scratchpad"));
        assert!(
            prompt_2
                .dynamic_suffix
                .contains("Highlighted Export button")
        );

        // Mutating profile MUST invalidate static_prefix.
        let mut memory_turn_3 = memory_turn_2;
        memory_turn_3
            .profile
            .push_str("\n- Always mention PR numbers.");
        let prompt_3 = builder.build(&memory_turn_3, &window, "Summarize CI", None);
        assert_ne!(prompt_2.static_prefix, prompt_3.static_prefix);
    }

    #[test]
    fn token_budget_accuracy_for_zero_one_and_two_image_frames() {
        let clock = Arc::new(MockClock::new(t0()));
        let mut window = SlidingVisualWindow::new(2, 600, clock.clone());
        let builder = PromptBuilder::new();
        let memory = MemoryBundle::default();

        // 0 image frames.
        let p0 = builder.build(&memory, &window, "Hello", None);
        assert_eq!(p0.image_paths.len(), 0);
        assert_eq!(p0.budget.vision_tokens, 0);
        assert_eq!(
            p0.budget.prefix_tokens,
            estimate_text_tokens(&p0.static_prefix)
        );
        assert_eq!(
            p0.budget.dynamic_text_tokens,
            estimate_text_tokens(&p0.dynamic_suffix)
        );
        assert_eq!(
            p0.budget.total_tokens,
            p0.budget.prefix_tokens + p0.budget.dynamic_text_tokens
        );

        // Text-only frame (empty image_path) contributes 0 vision tokens and no image path.
        window.push_frame(
            make_frame(
                "ax-only",
                t0(),
                "Notes",
                "Scratch",
                "",
                999,
                Some("@e1 button \"Save\""),
            ),
            None,
        );
        let p_text_only = builder.build(&memory, &window, "Save note", None);
        assert!(p_text_only.image_paths.is_empty());
        assert_eq!(p_text_only.budget.vision_tokens, 0);
        assert!(p_text_only.dynamic_suffix.contains("@e1 button \"Save\""));
        assert!(p_text_only.dynamic_suffix.contains("image: none"));

        // Reset and push 1 image frame with estimated_vision_tokens = 0 -> defaults to 1600.
        window.reset();
        window.push_frame(
            make_frame("img-1", t0(), "Safari", "Page 1", "/tmp/img-1.png", 0, None),
            None,
        );
        let p1 = builder.build(&memory, &window, "What is on screen?", None);
        assert_eq!(p1.image_paths, vec![PathBuf::from("/tmp/img-1.png")]);
        assert_eq!(p1.budget.vision_tokens, DEFAULT_VISION_TOKENS_PER_FRAME);
        assert_eq!(
            p1.budget.total_tokens,
            p1.budget.prefix_tokens + p1.budget.dynamic_text_tokens + 1_600
        );

        // Push 2nd image frame with explicit estimated_vision_tokens = 850 -> total 2450.
        window.push_frame(
            make_frame(
                "img-2",
                t0() + Duration::seconds(2),
                "Terminal",
                "Build",
                "/tmp/img-2.png",
                850,
                None,
            ),
            None,
        );
        let p2 = builder.build(&memory, &window, "Compare both frames", None);
        assert_eq!(
            p2.image_paths,
            vec![
                PathBuf::from("/tmp/img-1.png"),
                PathBuf::from("/tmp/img-2.png")
            ]
        );
        assert_eq!(p2.budget.vision_tokens, 1_600 + 850);
        assert_eq!(
            p2.budget.total_tokens,
            p2.budget.prefix_tokens + p2.budget.dynamic_text_tokens + 2_450
        );
    }

    #[test]
    fn desk_state_recent_actions_capped_to_last_ten_in_dynamic_suffix() {
        let clock = Arc::new(MockClock::new(t0()));
        let window = SlidingVisualWindow::with_defaults(clock);
        let builder = PromptBuilder::new();
        let mut memory = MemoryBundle::default();

        for i in 1..=14 {
            memory.desk_state.recent_actions.push(ActionLogEntry {
                timestamp: t0() + Duration::seconds(i),
                rung: ExecutionRung::Cli,
                summary: format!("action-{i:02}"),
                ok: true,
            });
        }

        let prompt = builder.build(&memory, &window, "Status?", None);
        assert!(!prompt.dynamic_suffix.contains("action-04"));
        assert!(prompt.dynamic_suffix.contains("action-05"));
        assert!(prompt.dynamic_suffix.contains("action-14"));

        // Configurable max_action_log via from_config / with_max_action_log is honored.
        let cfg = CopilotConfig {
            max_action_log: 12,
            ..CopilotConfig::default()
        };
        let wide_builder = PromptBuilder::from_config(&cfg);
        assert_eq!(wide_builder.max_action_log(), 12);
        let wide_prompt = wide_builder.build(&memory, &window, "Status?", None);
        assert!(!wide_prompt.dynamic_suffix.contains("action-02"));
        assert!(wide_prompt.dynamic_suffix.contains("action-03"));
        assert!(wide_prompt.dynamic_suffix.contains("action-14"));

        let zero_builder = PromptBuilder::new().with_max_action_log(0);
        let zero_prompt = zero_builder.build(&memory, &window, "Status?", None);
        assert!(!zero_prompt.dynamic_suffix.contains("Recent Actions:"));
    }

    #[test]
    fn estimate_text_tokens_handles_empty_ascii_and_utf8() {
        assert_eq!(estimate_text_tokens(""), 0);
        assert_eq!(estimate_text_tokens("a"), 1);
        assert_eq!(estimate_text_tokens("abcd"), 1);
        assert_eq!(estimate_text_tokens("abcde"), 2);
        assert_eq!(estimate_text_tokens(&"x".repeat(400)), 100);
        assert_eq!(estimate_text_tokens("你好世界"), 3);
    }

    #[test]
    fn from_config_zero_cap_and_backward_clock_are_safe() {
        let clock = Arc::new(MockClock::new(t0()));
        let cfg = CopilotConfig {
            max_visual_frames: 2,
            idle_reset_secs: 120,
            ..CopilotConfig::default()
        };
        let mut window = SlidingVisualWindow::from_config(&cfg, clock.clone());
        assert_eq!(window.max_visual_frames(), 2);
        assert_eq!(window.idle_reset_secs(), 120);

        let f1 = make_frame("f1", t0(), "Notes", "Draft", "/tmp/f1.png", 1_000, None);
        window.push_frame(f1.clone(), None);

        // Clock moving backward (e.g. NTP step) must never trigger a spurious idle reset.
        clock.advance(Duration::seconds(-30));
        assert!(!window.maybe_idle_reset());
        assert_eq!(window.frames().len(), 1);

        // Advance past threshold from last_activity_at (t0 + 120s -> need +150s from t0-30s).
        clock.advance(Duration::seconds(150));
        let evicted = window.maybe_idle_reset_evicting();
        assert_eq!(evicted, Some(vec![f1]));
        assert!(window.is_empty());

        // Zero frame cap immediately evicts any pushed frame without panicking.
        let mut zero_window = SlidingVisualWindow::new(0, 600, clock.clone());
        let f2 = make_frame("f2", t0(), "Safari", "Blank", "/tmp/f2.png", 1_000, None);
        assert_eq!(zero_window.push_frame(f2.clone(), None), Some(f2));
        assert!(zero_window.frames().is_empty());
        assert_eq!(zero_window.evicted_summaries().len(), 1);

        // Extreme max_visual_frames and idle_reset_secs must never panic or OOM.
        let mut extreme_window = SlidingVisualWindow::new(usize::MAX, u64::MAX, clock.clone());
        extreme_window.push_frame(
            make_frame("f3", t0(), "Notes", "Huge", "/tmp/f3.png", 1_000, None),
            None,
        );
        clock.advance(Duration::seconds(3_600));
        assert!(!extreme_window.maybe_idle_reset());
        assert_eq!(extreme_window.frames().len(), 1);
    }

    #[test]
    fn default_system_prompt_documents_all_rungs_and_valid_json_example() {
        for rung in [
            "cli",
            "background_ax",
            "visual_guide",
            "async_agent",
            "memory",
            "direct_reply",
        ] {
            assert!(
                DEFAULT_SYSTEM_PROMPT.contains(rung),
                "DEFAULT_SYSTEM_PROMPT missing rung {rung}"
            );
        }
        for action_kind in [
            "run_cli",
            "desktop_rpc",
            "guide_overlay",
            "dry_run_act",
            "start_t3_thread",
            "send_t3_thread",
            "check_t3_thread",
            "list_t3_threads",
            "board_command",
            "update_profile",
            "save_playbook",
            "memory_search",
            "respond",
        ] {
            assert!(
                DEFAULT_SYSTEM_PROMPT.contains(action_kind),
                "DEFAULT_SYSTEM_PROMPT missing action kind {action_kind}"
            );
        }

        // Verify the JSON wire schemas taught by DEFAULT_SYSTEM_PROMPT parse cleanly.
        let cli_sample: LlmTurnResponse = serde_json::from_str(
            r#"{"thought":"run git status first","rung":"cli","escalate_effort":false,"action":{"kind":"run_cli","command":"git status -sb","cwd":null,"confirm":false}}"#,
        )
        .expect("documented run_cli JSON must deserialize into LlmTurnResponse");
        assert_eq!(cli_sample.rung, ExecutionRung::Cli);
        assert!(matches!(cli_sample.action, CopilotAction::RunCli { .. }));

        let rpc_sample: LlmTurnResponse = serde_json::from_str(
            r#"{"thought":"inspect notes","rung":"background_ax","escalate_effort":false,"action":{"kind":"desktop_rpc","host":null,"method":{"method":"snapshot","params":{"app":"Notes"}}}}"#,
        )
        .expect("documented desktop_rpc JSON must deserialize into LlmTurnResponse");
        assert_eq!(rpc_sample.rung, ExecutionRung::BackgroundAx);
        assert!(matches!(
            rpc_sample.action,
            CopilotAction::DesktopRpc { .. }
        ));

        let overlay_sample: LlmTurnResponse = serde_json::from_str(
            r#"{"thought":"highlight save","rung":"visual_guide","escalate_effort":false,"action":{"kind":"guide_overlay","host":null,"params":{"items":[{"target":{"ref":"@e1"},"label":"Click Save","color":"emerald"}],"clear":false}}}"#,
        )
        .expect("documented guide_overlay JSON must deserialize into LlmTurnResponse");
        assert_eq!(overlay_sample.rung, ExecutionRung::VisualGuide);
        assert!(matches!(
            overlay_sample.action,
            CopilotAction::GuideOverlay { .. }
        ));

        let dry_run_sample: LlmTurnResponse = serde_json::from_str(
            r#"{"thought":"preview click","rung":"visual_guide","escalate_effort":false,"action":{"kind":"dry_run_act","host":null,"params":{"steps":[{"op":"click","ref":"@e1"}],"dry_run":true}}}"#,
        )
        .expect("documented dry_run_act JSON must deserialize into LlmTurnResponse");
        assert_eq!(dry_run_sample.rung, ExecutionRung::VisualGuide);
        assert!(matches!(
            dry_run_sample.action,
            CopilotAction::DryRunAct { .. }
        ));
    }
}
