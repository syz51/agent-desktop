//! Core `CopilotEngine` runtime tying together tiered memory, bounded sliding
//! visual context, effort-escalating 4-rung dispatch, and `DesktopTransport`.
//!
//! Guarantees:
//! - **Zero idle token burn:** `LlmBackend::complete` is called strictly inside
//!   [`CopilotEngine::run_turn`] when the user submits a prompt.
//! - **Bounded visual frames & zero leaked temp files:** decoded screenshots
//!   are written to a private `0600` file inside a per-session `$TMPDIR`
//!   subdirectory (`0700`); evicted frames (via sliding cap, idle auto-reset,
//!   [`CopilotEngine::reset`], or [`Drop`]) are deleted immediately.
//! - **Safety gates:** destructive or `confirm: true` CLI commands are gated
//!   behind `allow_destructive` / `confirm_cli`, `DryRunAct` always forces
//!   `dry_run = true`, and `desktopd` `StoppedByUser` / `PausedByUser` errors
//!   halt the turn immediately.

use std::fmt;
use std::fs::{self, OpenOptions};
use std::future::Future;
use std::io::Write as _;
#[cfg(unix)]
use std::os::unix::fs::{OpenOptionsExt as _, PermissionsExt as _};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use desktop_core::Clock;
use desktop_proto::{
    ActResult, ErrorCode, ListWindowsParams, OverlayParams, PostAction, RpcError, RpcMethod,
    RpcResult, ScreenshotResult, WindowInfo, sanitize_text,
};
use uuid::Uuid;

use crate::context::{PromptBuilder, SlidingVisualWindow, TurnScratchEntry};
use crate::memory::MemoryStore;
use crate::router::{EffortPolicy, effective_rung, is_destructive_cli_command, truncate_head_tail};
use crate::types::{
    CliRunner, CopilotAction, CopilotConfig, CopilotError, CopilotTurnOutcome, EpisodicRecord,
    ExecutionRung, LlmBackend, LlmEffort, LlmTurnRequest, LlmTurnResponse, T3Runner,
    TokenBudgetEstimate, TrackedThread, VisualFrameRef,
};
use crate::watcher::WatcherNotifier;

/// Default per-step LLM call timeout when not overridden in [`TurnOptions`].
pub const DEFAULT_LLM_TIMEOUT_MS: u64 = 60_000;

/// Maximum byte length of a single tool observation appended to `turn_scratch`.
const MAX_SCRATCH_OBSERVATION_BYTES: usize = 4_096;

/// Boxed future returned by [`DesktopTransport::call`].
pub type DesktopCallFuture<'a> =
    Pin<Box<dyn Future<Output = Result<RpcResult, RpcError>> + Send + 'a>>;

/// Transport abstraction decoupling `desktop-copilot` from `desktop::client::DesktopClient`.
///
/// Implemented directly for `DesktopClient` in the `desktop` crate and easily
/// mocked in unit tests or backed by a real UDS `DesktopEngine` in E2E tests.
pub trait DesktopTransport: Send + Sync {
    fn call<'a>(&'a self, host: Option<&'a str>, method: RpcMethod) -> DesktopCallFuture<'a>;
}

/// Optional synchronous confirmation callback for destructive / `confirm: true` CLI commands.
pub type ConfirmCallback = Arc<dyn Fn(&str) -> bool + Send + Sync>;

/// Optional progress callback notified as each router step begins execution.
pub type StepCallback = Arc<dyn Fn(StepProgress) + Send + Sync>;

/// Step progress payload delivered to [`TurnOptions::on_step`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepProgress {
    pub step: usize,
    pub rung: ExecutionRung,
    pub effort: LlmEffort,
    pub summary: String,
}

/// Per-turn execution options passed to [`CopilotEngine::run_turn`].
#[derive(Clone, Default)]
pub struct TurnOptions {
    /// Target desktop host alias (`None` uses `config.default_host`).
    pub host: Option<String>,
    /// Override initial reasoning effort (`None` uses `config.default_effort`).
    pub effort: Option<LlmEffort>,
    /// Skip focused-window inspection and block screenshot captures for a pure zero-vision turn.
    pub no_visual: bool,
    /// Override maximum router steps for this turn (`None` uses `config.max_steps_per_turn`).
    pub max_steps: Option<usize>,
    /// Override per-LLM-call timeout in milliseconds (`None` uses [`DEFAULT_LLM_TIMEOUT_MS`]).
    pub llm_timeout_ms: Option<u64>,
    /// Allow destructive or `confirm: true` CLI commands without asking [`Self::confirm_cli`].
    pub allow_destructive: bool,
    /// Optional interactive confirmation callback invoked for destructive / `confirm: true` CLI commands.
    pub confirm_cli: Option<ConfirmCallback>,
    /// Optional progress callback invoked on each dispatched step.
    pub on_step: Option<StepCallback>,
}

impl fmt::Debug for TurnOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TurnOptions")
            .field("host", &self.host)
            .field("effort", &self.effort)
            .field("no_visual", &self.no_visual)
            .field("max_steps", &self.max_steps)
            .field("llm_timeout_ms", &self.llm_timeout_ms)
            .field("allow_destructive", &self.allow_destructive)
            .field("has_confirm_cli", &self.confirm_cli.is_some())
            .field("has_on_step", &self.on_step.is_some())
            .finish()
    }
}

/// Run a synchronous/blocking closure without starving worker threads when
/// executing on a multi-threaded Tokio runtime, while remaining safe on
/// `current_thread` runtimes (such as default `#[tokio::test]`).
pub(crate) fn run_blocking_aware<R>(f: impl FnOnce() -> R) -> R {
    match tokio::runtime::Handle::try_current() {
        Ok(handle) if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::MultiThread => {
            tokio::task::block_in_place(f)
        }
        _ => f(),
    }
}

/// Core Tier 2 always-on desktop copilot turn engine.
pub struct CopilotEngine {
    config: CopilotConfig,
    clock: Arc<dyn Clock>,
    memory: Arc<MemoryStore>,
    window: Mutex<SlidingVisualWindow>,
    prompt_builder: PromptBuilder,
    llm: Arc<dyn LlmBackend>,
    cli: Arc<dyn CliRunner>,
    t3: Arc<dyn T3Runner>,
    desktop: Arc<dyn DesktopTransport>,
    frame_temp_dir: PathBuf,
    watcher_notifier: Option<WatcherNotifier>,
    frame_seq: AtomicU64,
    turn_lock: tokio::sync::Mutex<()>,
}

impl fmt::Debug for CopilotEngine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CopilotEngine")
            .field("config", &self.config)
            .field("frame_temp_dir", &self.frame_temp_dir)
            .field("has_watcher_notifier", &self.watcher_notifier.is_some())
            .finish_non_exhaustive()
    }
}

impl CopilotEngine {
    /// Construct a new [`CopilotEngine`] with all pluggable subsystem dependencies.
    ///
    /// Performs zero LLM calls and zero disk I/O until a turn executes or a
    /// screenshot is captured.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn new(
        config: CopilotConfig,
        clock: Arc<dyn Clock>,
        memory: Arc<MemoryStore>,
        llm: Arc<dyn LlmBackend>,
        cli: Arc<dyn CliRunner>,
        t3: Arc<dyn T3Runner>,
        desktop: Arc<dyn DesktopTransport>,
    ) -> Self {
        let window = SlidingVisualWindow::from_config(&config, clock.clone());
        let prompt_builder = PromptBuilder::from_config(&config);
        let frame_temp_dir =
            std::env::temp_dir().join(format!("desktop-copilot-frames-{}", Uuid::new_v4()));
        Self {
            config,
            clock,
            memory,
            window: Mutex::new(window),
            prompt_builder,
            llm,
            cli,
            t3,
            desktop,
            frame_temp_dir,
            watcher_notifier: None,
            frame_seq: AtomicU64::new(0),
            turn_lock: tokio::sync::Mutex::new(()),
        }
    }

    /// Attach a [`WatcherNotifier`] so `StartT3Thread` / `SendT3Thread` wake
    /// a parked [`crate::ThreadWatcher`] immediately.
    #[must_use]
    pub fn with_watcher_notifier(mut self, notifier: WatcherNotifier) -> Self {
        self.watcher_notifier = Some(notifier);
        self
    }

    /// Override the [`PromptBuilder`] (for custom system prompts or tests).
    #[must_use]
    pub fn with_prompt_builder(mut self, prompt_builder: PromptBuilder) -> Self {
        self.prompt_builder = prompt_builder;
        self
    }

    /// Borrow the engine configuration.
    #[must_use]
    pub fn config(&self) -> &CopilotConfig {
        &self.config
    }

    /// Borrow the persistent [`MemoryStore`].
    #[must_use]
    pub fn memory(&self) -> &Arc<MemoryStore> {
        &self.memory
    }

    /// Return the per-session temporary directory path used for screenshot frames.
    #[must_use]
    pub fn frame_temp_dir(&self) -> &Path {
        &self.frame_temp_dir
    }

    /// Number of active visual frames currently held in the sliding window.
    #[must_use]
    pub fn active_frame_count(&self) -> usize {
        self.window.lock().map(|w| w.frames().len()).unwrap_or(0)
    }

    /// Clear ephemeral visual frames, evicted summaries, turn scratchpad,
    /// temp screenshot files on disk, and transient `DeskState` pointers.
    ///
    /// Persistent `profile.md`, playbooks, `active_threads`, `recent_actions`,
    /// and SQLite episodic history remain intact.
    pub fn reset(&self) -> Result<usize, CopilotError> {
        let evicted = {
            let mut guard = self
                .window
                .lock()
                .map_err(|_| CopilotError::Memory("sliding window lock poisoned".into()))?;
            guard.reset()
        };
        let removed_count = evicted.len();
        delete_frame_files(&evicted);
        let _ = fs::remove_dir_all(&self.frame_temp_dir);
        let _ = self.memory.clear_transient_pointers()?;
        Ok(removed_count)
    }

    /// Execute one bounded multi-step copilot turn for `user_prompt`.
    #[allow(clippy::too_many_lines)]
    pub async fn run_turn(
        &self,
        user_prompt: &str,
        opts: TurnOptions,
        stop: &AtomicBool,
    ) -> Result<CopilotTurnOutcome, CopilotError> {
        check_stop(stop, "turn cancelled before start")?;
        let trimmed_prompt = user_prompt.trim();
        if trimmed_prompt.is_empty() {
            return Err(CopilotError::InvalidInput(
                "user prompt must not be empty".into(),
            ));
        }

        let _turn_guard = self.turn_lock.lock().await;
        check_stop(stop, "turn cancelled while waiting for turn lock")?;

        // 1. Check idle auto-reset and immediately delete any evicted frame image files.
        {
            let mut win = self
                .window
                .lock()
                .map_err(|_| CopilotError::Memory("sliding window lock poisoned".into()))?;
            if let Some(evicted) = win.maybe_idle_reset_evicting() {
                delete_frame_files(&evicted);
            }
            win.clear_turn_scratch();
            win.touch();
        }

        // 2. Inspect active focused app/window (zero vision tokens!) unless --no-visual.
        let default_host = opts
            .host
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&self.config.default_host)
            .to_string();

        let (focused_app, focused_bundle_id, focused_window_title, focused_context) =
            if opts.no_visual {
                (
                    None,
                    None,
                    None,
                    Some(format!("Host: {default_host} (no-visual mode)")),
                )
            } else {
                self.inspect_focused_window(&default_host).await
            };

        // 3. Lazily load profile + ONLY matching playbooks (0 bytes if unmatched) + DeskState.
        let mut memory_bundle = self.memory.load_bundle(
            focused_app.as_deref(),
            focused_bundle_id.as_deref(),
            trimmed_prompt,
        )?;

        let max_steps = opts
            .max_steps
            .unwrap_or(self.config.max_steps_per_turn)
            .max(1);
        let base_effort = opts.effort.unwrap_or(self.config.default_effort);
        let effort_policy = EffortPolicy::new(base_effort, LlmEffort::High);
        let llm_timeout_ms = opts
            .llm_timeout_ms
            .filter(|ms| *ms > 0)
            .unwrap_or(DEFAULT_LLM_TIMEOUT_MS);

        let mut prev_response: Option<LlmTurnResponse> = None;
        let mut consecutive_failures: usize = 0;
        let mut escalated = false;
        let mut rungs_used: Vec<ExecutionRung> = Vec::new();
        let mut tracked_threads_delta: Vec<TrackedThread> = Vec::new();
        let mut last_budget = TokenBudgetEstimate::default();
        let mut steps_executed: usize = 0;
        let mut last_policy_denial: Option<String> = None;
        let mut overlay_hosts_rendered: Vec<String> = Vec::new();
        let mut non_trivial_summaries: Vec<String> = Vec::new();
        let mut last_thread_id: Option<String> = None;
        let mut last_board_id: Option<String> = None;
        let mut last_observation = String::new();

        // 4. Bounded multi-step router loop.
        for step in 1..=max_steps {
            if let Err(err) = check_stop(stop, "turn cancelled before router step") {
                self.clear_scratch_best_effort();
                return Err(err);
            }

            let effort = effort_policy.effort_for_step(
                trimmed_prompt,
                prev_response.as_ref(),
                consecutive_failures,
            );
            if effort > base_effort {
                escalated = true;
            }

            let mut prompt = {
                let win = self
                    .window
                    .lock()
                    .map_err(|_| CopilotError::Memory("sliding window lock poisoned".into()))?;
                self.prompt_builder.build(
                    &memory_bundle,
                    &win,
                    trimmed_prompt,
                    focused_context.as_deref(),
                )
            };
            if opts.no_visual && !prompt.image_paths.is_empty() {
                prompt.image_paths.clear();
                prompt.budget = TokenBudgetEstimate::from_parts(
                    prompt.budget.prefix_tokens,
                    prompt.budget.dynamic_text_tokens,
                    0,
                );
            }
            last_budget = prompt.budget;

            let req = LlmTurnRequest {
                prompt,
                effort,
                timeout_ms: llm_timeout_ms,
            };

            let resp = match run_blocking_aware(|| self.llm.complete(&req, stop)) {
                Ok(resp) => resp,
                Err(err) => {
                    self.clear_scratch_best_effort();
                    return Err(err);
                }
            };

            if let Err(err) = check_stop(stop, "turn cancelled after llm response") {
                self.clear_scratch_best_effort();
                return Err(err);
            }

            let rung = effective_rung(&resp);
            if !rungs_used.contains(&rung) {
                rungs_used.push(rung);
            }
            steps_executed = step;

            if let Some(on_step) = &opts.on_step {
                on_step(StepProgress {
                    step,
                    rung,
                    effort,
                    summary: describe_action(&resp.action),
                });
            }

            let action_desc = describe_action(&resp.action);
            let mut step_ok = true;
            let observation;

            match &resp.action {
                CopilotAction::RunCli {
                    command,
                    cwd,
                    confirm,
                } => {
                    let needs_confirm = *confirm || is_destructive_cli_command(command);
                    let allowed = if !needs_confirm || opts.allow_destructive {
                        true
                    } else {
                        opts.confirm_cli
                            .as_ref()
                            .is_some_and(|cb| cb(command.as_str()))
                    };

                    if !allowed {
                        step_ok = false;
                        consecutive_failures += 1;
                        let reason = format!(
                            "destructive or confirm-gated CLI command blocked: {}",
                            sanitize_text(command, 120)
                        );
                        last_policy_denial = Some(reason.clone());
                        observation = format!(
                            "policy_denied: {reason}. Ask the user for confirmation or choose a non-destructive alternative."
                        );
                        if let Ok(ds) = self.memory.record_action(
                            ExecutionRung::Cli,
                            format!("policy_denied: {}", sanitize_text(command, 100)),
                            false,
                        ) {
                            memory_bundle.desk_state = ds;
                        }
                    } else {
                        last_policy_denial = None;
                        let cli_res = run_blocking_aware(|| {
                            self.cli.run(
                                command,
                                cwd.as_deref(),
                                self.config.cli_timeout(),
                                self.config.cli_max_output_bytes,
                                stop,
                            )
                        });
                        match cli_res {
                            Ok(out) => {
                                step_ok = out.exit_code == 0;
                                if step_ok {
                                    consecutive_failures = 0;
                                    non_trivial_summaries
                                        .push(format!("ran CLI `{}`", sanitize_text(command, 60)));
                                } else {
                                    consecutive_failures += 1;
                                }
                                observation = format_cli_observation(&out);
                                if let Ok(ds) = self.memory.record_action(
                                    ExecutionRung::Cli,
                                    format!(
                                        "{} (exit {})",
                                        sanitize_text(command, 80),
                                        out.exit_code
                                    ),
                                    step_ok,
                                ) {
                                    memory_bundle.desk_state = ds;
                                }
                            }
                            Err(CopilotError::Cancelled(msg)) => {
                                self.clear_scratch_best_effort();
                                return Err(CopilotError::Cancelled(msg));
                            }
                            Err(err) => {
                                step_ok = false;
                                consecutive_failures += 1;
                                observation = format!("cli error: {err}");
                                if let Ok(ds) = self.memory.record_action(
                                    ExecutionRung::Cli,
                                    format!("error: {}", sanitize_text(command, 80)),
                                    false,
                                ) {
                                    memory_bundle.desk_state = ds;
                                }
                            }
                        }
                    }
                }

                CopilotAction::DesktopRpc { host, method } => {
                    last_policy_denial = None;
                    let target_host = resolve_target_host(host.as_deref(), &default_host);

                    if matches!(method, RpcMethod::Stream(_)) {
                        step_ok = false;
                        consecutive_failures += 1;
                        observation = "desktop_rpc does not support live stream subscriptions; use snapshot, list_windows, wait, or screenshot instead.".to_string();
                    } else if opts.no_visual && rpc_method_requests_visual(method) {
                        step_ok = false;
                        consecutive_failures += 1;
                        observation = "no_visual mode is enabled; screenshot capture skipped. Use AX snapshot, list_windows, or CLI instead.".to_string();
                    } else {
                        match self.desktop.call(Some(target_host), method.clone()).await {
                            Ok(result) => {
                                if let Some(cancel_err) = extract_act_cancellation(&result) {
                                    self.clear_scratch_best_effort();
                                    return Err(cancel_err);
                                }
                                step_ok = !act_result_has_error(&result);
                                if step_ok {
                                    consecutive_failures = 0;
                                    non_trivial_summaries.push(format!(
                                        "desktop {} on {}",
                                        rpc_method_name(method),
                                        target_host
                                    ));
                                } else {
                                    consecutive_failures += 1;
                                }
                                let (obs, window_hint) = self.process_rpc_result(
                                    target_host,
                                    focused_app.as_deref(),
                                    focused_window_title.as_deref(),
                                    &result,
                                    opts.no_visual,
                                )?;
                                observation = obs;
                                if let RpcMethod::Overlay(params) = method {
                                    if !params.items.is_empty() {
                                        record_overlay_host(
                                            &mut overlay_hosts_rendered,
                                            target_host,
                                        );
                                    } else if params.clear {
                                        overlay_hosts_rendered.retain(|h| h != target_host);
                                    }
                                }
                                if let Ok(ds) = self.memory.set_last_pointers(
                                    Some(target_host),
                                    window_hint.as_deref(),
                                    None,
                                    None,
                                ) {
                                    memory_bundle.desk_state = ds;
                                }
                                if let Ok(ds) = self.memory.record_action(
                                    ExecutionRung::BackgroundAx,
                                    format!("{} on {target_host}", rpc_method_name(method)),
                                    step_ok,
                                ) {
                                    memory_bundle.desk_state = ds;
                                }
                            }
                            Err(err) => {
                                if matches!(
                                    err.code,
                                    ErrorCode::StoppedByUser | ErrorCode::PausedByUser
                                ) {
                                    self.clear_scratch_best_effort();
                                    return Err(CopilotError::from(err));
                                }
                                step_ok = false;
                                consecutive_failures += 1;
                                observation = format!("desktop rpc error ({}): {err}", target_host);
                                if let Ok(ds) = self.memory.record_action(
                                    ExecutionRung::BackgroundAx,
                                    format!("{} failed on {target_host}", rpc_method_name(method)),
                                    false,
                                ) {
                                    memory_bundle.desk_state = ds;
                                }
                            }
                        }
                    }
                }

                CopilotAction::GuideOverlay { host, params } => {
                    last_policy_denial = None;
                    let target_host = resolve_target_host(host.as_deref(), &default_host);
                    match self
                        .desktop
                        .call(Some(target_host), RpcMethod::Overlay(params.clone()))
                        .await
                    {
                        Ok(result) => {
                            consecutive_failures = 0;
                            if !params.items.is_empty() {
                                record_overlay_host(&mut overlay_hosts_rendered, target_host);
                            } else if params.clear {
                                overlay_hosts_rendered.retain(|h| h != target_host);
                            }
                            let (obs, _) = self.process_rpc_result(
                                target_host,
                                focused_app.as_deref(),
                                focused_window_title.as_deref(),
                                &result,
                                opts.no_visual,
                            )?;
                            observation = obs;
                            non_trivial_summaries.push(format!(
                                "rendered {} guide overlay(s) on {target_host}",
                                params.items.len()
                            ));
                            if let Ok(ds) =
                                self.memory
                                    .set_last_pointers(Some(target_host), None, None, None)
                            {
                                memory_bundle.desk_state = ds;
                            }
                            if let Ok(ds) = self.memory.record_action(
                                ExecutionRung::VisualGuide,
                                format!(
                                    "guide_overlay ({} items) on {target_host}",
                                    params.items.len()
                                ),
                                true,
                            ) {
                                memory_bundle.desk_state = ds;
                            }
                        }
                        Err(err) => {
                            if matches!(
                                err.code,
                                ErrorCode::StoppedByUser | ErrorCode::PausedByUser
                            ) {
                                self.clear_scratch_best_effort();
                                return Err(CopilotError::from(err));
                            }
                            step_ok = false;
                            consecutive_failures += 1;
                            observation = format!("guide_overlay error ({target_host}): {err}");
                            if let Ok(ds) = self.memory.record_action(
                                ExecutionRung::VisualGuide,
                                format!("guide_overlay failed on {target_host}"),
                                false,
                            ) {
                                memory_bundle.desk_state = ds;
                            }
                        }
                    }
                }

                CopilotAction::DryRunAct { host, params } => {
                    last_policy_denial = None;
                    let target_host = resolve_target_host(host.as_deref(), &default_host);
                    if opts.no_visual && post_action_is_visual(params.after) {
                        step_ok = false;
                        consecutive_failures += 1;
                        observation = "no_visual mode is enabled; dry_run_act with screenshot/annotated post-action skipped.".to_string();
                    } else {
                        let mut forced = params.clone();
                        forced.dry_run = true;
                        match self
                            .desktop
                            .call(Some(target_host), RpcMethod::Act(forced))
                            .await
                        {
                            Ok(result) => {
                                if let Some(cancel_err) = extract_act_cancellation(&result) {
                                    self.clear_scratch_best_effort();
                                    return Err(cancel_err);
                                }
                                step_ok = !act_result_has_error(&result);
                                if step_ok {
                                    consecutive_failures = 0;
                                    record_overlay_host(&mut overlay_hosts_rendered, target_host);
                                    non_trivial_summaries.push(format!(
                                        "previewed {} dry-run action step(s) on {target_host}",
                                        params.steps.len()
                                    ));
                                } else {
                                    consecutive_failures += 1;
                                }
                                let (obs, window_hint) = self.process_rpc_result(
                                    target_host,
                                    focused_app.as_deref(),
                                    focused_window_title.as_deref(),
                                    &result,
                                    opts.no_visual,
                                )?;
                                observation = obs;
                                if let Ok(ds) = self.memory.set_last_pointers(
                                    Some(target_host),
                                    window_hint.as_deref(),
                                    None,
                                    None,
                                ) {
                                    memory_bundle.desk_state = ds;
                                }
                                if let Ok(ds) = self.memory.record_action(
                                    ExecutionRung::VisualGuide,
                                    format!(
                                        "dry_run_act ({} steps) on {target_host}",
                                        params.steps.len()
                                    ),
                                    step_ok,
                                ) {
                                    memory_bundle.desk_state = ds;
                                }
                            }
                            Err(err) => {
                                if matches!(
                                    err.code,
                                    ErrorCode::StoppedByUser | ErrorCode::PausedByUser
                                ) {
                                    self.clear_scratch_best_effort();
                                    return Err(CopilotError::from(err));
                                }
                                step_ok = false;
                                consecutive_failures += 1;
                                observation = format!("dry_run_act error ({target_host}): {err}");
                                if let Ok(ds) = self.memory.record_action(
                                    ExecutionRung::VisualGuide,
                                    format!("dry_run_act failed on {target_host}"),
                                    false,
                                ) {
                                    memory_bundle.desk_state = ds;
                                }
                            }
                        }
                    }
                }

                CopilotAction::StartT3Thread {
                    project,
                    prompt: thread_prompt,
                    host,
                    topic,
                } => {
                    last_policy_denial = None;
                    // T3 runs locally unless the action explicitly names a remote T3 host;
                    // record the exact same host passed to `T3Runner` so `ThreadWatcher`
                    // polls the same target rather than desktop RPC's `--host`.
                    let t3_host = resolve_target_host(host.as_deref(), crate::DEFAULT_HOST);
                    let res = run_blocking_aware(|| {
                        self.t3.start_thread(
                            project,
                            thread_prompt,
                            Some(t3_host),
                            topic.as_deref(),
                            stop,
                        )
                    });
                    match res {
                        Ok(summary) => {
                            consecutive_failures = 0;
                            let tracked = TrackedThread {
                                thread_id: summary.thread_id.clone(),
                                host: t3_host.to_string(),
                                project: project.clone(),
                                topic: topic
                                    .as_deref()
                                    .map(str::trim)
                                    .filter(|s| !s.is_empty())
                                    .map(ToString::to_string)
                                    .unwrap_or_else(|| {
                                        if summary.title.trim().is_empty() {
                                            project.clone()
                                        } else {
                                            summary.title.clone()
                                        }
                                    }),
                                status: summary.status.clone(),
                                updated_at: self.clock.now(),
                            };
                            let ds = self.memory.upsert_tracked_thread(tracked.clone())?;
                            memory_bundle.desk_state = ds;
                            tracked_threads_delta.push(tracked.clone());
                            last_thread_id = Some(tracked.thread_id.clone());
                            if let Some(notifier) = &self.watcher_notifier {
                                notifier.notify_threads_changed();
                            }
                            non_trivial_summaries.push(format!(
                                "started T3 thread {} in {}",
                                tracked.thread_id, project
                            ));
                            observation = format!(
                                "started T3 thread {} [{}] title={:?}",
                                tracked.thread_id, tracked.status, tracked.topic
                            );
                            if let Ok(ds) = self.memory.record_action(
                                ExecutionRung::AsyncAgent,
                                format!("start_t3_thread {} ({project})", tracked.thread_id),
                                true,
                            ) {
                                memory_bundle.desk_state = ds;
                            }
                        }
                        Err(CopilotError::Cancelled(msg)) => {
                            self.clear_scratch_best_effort();
                            return Err(CopilotError::Cancelled(msg));
                        }
                        Err(err) => {
                            step_ok = false;
                            consecutive_failures += 1;
                            observation = format!("start_t3_thread error: {err}");
                            if let Ok(ds) = self.memory.record_action(
                                ExecutionRung::AsyncAgent,
                                format!("start_t3_thread failed ({project})"),
                                false,
                            ) {
                                memory_bundle.desk_state = ds;
                            }
                        }
                    }
                }

                CopilotAction::SendT3Thread {
                    thread_id,
                    message,
                    host,
                } => {
                    last_policy_denial = None;
                    let existing = memory_bundle
                        .desk_state
                        .active_threads
                        .iter()
                        .find(|t| t.thread_id == *thread_id)
                        .cloned();
                    let t3_host = host
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .or_else(|| existing.as_ref().map(|t| t.host.as_str()))
                        .unwrap_or(crate::DEFAULT_HOST);
                    let res = run_blocking_aware(|| {
                        self.t3.send_thread(thread_id, message, Some(t3_host), stop)
                    });
                    match res {
                        Ok(summary) => {
                            consecutive_failures = 0;
                            let tracked = TrackedThread {
                                thread_id: summary.thread_id.clone(),
                                host: t3_host.to_string(),
                                project: existing
                                    .as_ref()
                                    .map(|t| t.project.clone())
                                    .unwrap_or_else(|| "t3".to_string()),
                                topic: existing
                                    .as_ref()
                                    .map(|t| t.topic.clone())
                                    .filter(|s| !s.is_empty())
                                    .unwrap_or_else(|| summary.title.clone()),
                                status: summary.status.clone(),
                                updated_at: self.clock.now(),
                            };
                            let ds = self.memory.upsert_tracked_thread(tracked.clone())?;
                            memory_bundle.desk_state = ds;
                            tracked_threads_delta.push(tracked.clone());
                            last_thread_id = Some(tracked.thread_id.clone());
                            if let Some(notifier) = &self.watcher_notifier {
                                notifier.notify_threads_changed();
                            }
                            non_trivial_summaries
                                .push(format!("sent follow-up to T3 thread {}", tracked.thread_id));
                            observation = format!(
                                "sent message to T3 thread {} [{}]",
                                tracked.thread_id, tracked.status
                            );
                            if let Ok(ds) = self.memory.record_action(
                                ExecutionRung::AsyncAgent,
                                format!("send_t3_thread {}", tracked.thread_id),
                                true,
                            ) {
                                memory_bundle.desk_state = ds;
                            }
                        }
                        Err(CopilotError::Cancelled(msg)) => {
                            self.clear_scratch_best_effort();
                            return Err(CopilotError::Cancelled(msg));
                        }
                        Err(err) => {
                            step_ok = false;
                            consecutive_failures += 1;
                            observation = format!("send_t3_thread error: {err}");
                        }
                    }
                }

                CopilotAction::CheckT3Thread { thread_id, host } => {
                    last_policy_denial = None;
                    let res = run_blocking_aware(|| {
                        self.t3.show_thread(thread_id, host.as_deref(), stop)
                    });
                    match res {
                        Ok(summary) => {
                            consecutive_failures = 0;
                            last_thread_id = Some(summary.thread_id.clone());
                            if let Ok(Some(updated)) = self
                                .memory
                                .update_thread_status(&summary.thread_id, &summary.status)
                            {
                                tracked_threads_delta.push(updated);
                                if let Ok(ds) = self.memory.load_desk_state() {
                                    memory_bundle.desk_state = ds;
                                }
                            }
                            observation = format!(
                                "T3 thread {} [{}] title={:?}{}",
                                summary.thread_id,
                                summary.status,
                                summary.title,
                                summary
                                    .last_message
                                    .as_deref()
                                    .map(|m| format!(" last={:?}", sanitize_text(m, 240)))
                                    .unwrap_or_default()
                            );
                            if let Ok(ds) = self.memory.record_action(
                                ExecutionRung::AsyncAgent,
                                format!(
                                    "check_t3_thread {} -> {}",
                                    summary.thread_id, summary.status
                                ),
                                true,
                            ) {
                                memory_bundle.desk_state = ds;
                            }
                        }
                        Err(CopilotError::Cancelled(msg)) => {
                            self.clear_scratch_best_effort();
                            return Err(CopilotError::Cancelled(msg));
                        }
                        Err(err) => {
                            step_ok = false;
                            consecutive_failures += 1;
                            observation = format!("check_t3_thread error: {err}");
                        }
                    }
                }

                CopilotAction::ListT3Threads { project, host } => {
                    last_policy_denial = None;
                    let res = run_blocking_aware(|| {
                        self.t3
                            .list_threads(project.as_deref(), host.as_deref(), stop)
                    });
                    match res {
                        Ok(threads) => {
                            consecutive_failures = 0;
                            if threads.is_empty() {
                                observation = "no T3 threads found".to_string();
                            } else {
                                let lines: Vec<String> = threads
                                    .iter()
                                    .take(15)
                                    .map(|t| {
                                        format!(
                                            "{} [{}] {}",
                                            t.thread_id,
                                            t.status,
                                            sanitize_text(&t.title, 60)
                                        )
                                    })
                                    .collect();
                                observation =
                                    format!("{} thread(s): {}", threads.len(), lines.join("; "));
                            }
                            if let Ok(ds) = self.memory.record_action(
                                ExecutionRung::AsyncAgent,
                                format!("list_t3_threads ({} found)", threads.len()),
                                true,
                            ) {
                                memory_bundle.desk_state = ds;
                            }
                        }
                        Err(CopilotError::Cancelled(msg)) => {
                            self.clear_scratch_best_effort();
                            return Err(CopilotError::Cancelled(msg));
                        }
                        Err(err) => {
                            step_ok = false;
                            consecutive_failures += 1;
                            observation = format!("list_t3_threads error: {err}");
                        }
                    }
                }

                CopilotAction::BoardCommand { args } => {
                    last_policy_denial = None;
                    let res = run_blocking_aware(|| self.t3.run_board(args, stop));
                    match res {
                        Ok(out) => {
                            step_ok = out.exit_code == 0;
                            if step_ok {
                                consecutive_failures = 0;
                                if let Some(bid) = extract_board_id(args) {
                                    last_board_id = Some(bid);
                                }
                                non_trivial_summaries.push(format!("ran board {}", args.join(" ")));
                            } else {
                                consecutive_failures += 1;
                            }
                            observation = format_cli_observation(&out);
                            if let Ok(ds) = self.memory.record_action(
                                ExecutionRung::Cli,
                                format!("board {} (exit {})", args.join(" "), out.exit_code),
                                step_ok,
                            ) {
                                memory_bundle.desk_state = ds;
                            }
                        }
                        Err(CopilotError::Cancelled(msg)) => {
                            self.clear_scratch_best_effort();
                            return Err(CopilotError::Cancelled(msg));
                        }
                        Err(err) => {
                            step_ok = false;
                            consecutive_failures += 1;
                            observation = format!("board error: {err}");
                        }
                    }
                }

                CopilotAction::UpdateProfile { rule } => {
                    last_policy_denial = None;
                    match self.memory.append_profile_rule(rule) {
                        Ok(update) => {
                            consecutive_failures = 0;
                            memory_bundle.profile = self.memory.load_profile()?;
                            non_trivial_summaries.push(format!(
                                "updated profile rule ({})",
                                sanitize_text(rule, 60)
                            ));
                            observation = if update.added {
                                let warn = update
                                    .size_warning
                                    .as_deref()
                                    .map(|w| format!(" WARNING: {w}"))
                                    .unwrap_or_default();
                                format!(
                                    "profile updated ({} bytes): {}{warn}",
                                    update.size_bytes,
                                    sanitize_text(&update.diff, 400)
                                )
                            } else {
                                format!(
                                    "profile rule already present ({} bytes)",
                                    update.size_bytes
                                )
                            };
                            if let Ok(ds) = self.memory.record_action(
                                ExecutionRung::Memory,
                                format!("update_profile added={}", update.added),
                                true,
                            ) {
                                memory_bundle.desk_state = ds;
                            }
                        }
                        Err(err) => {
                            step_ok = false;
                            consecutive_failures += 1;
                            observation = format!("update_profile error: {err}");
                        }
                    }
                }

                CopilotAction::SavePlaybook { slug, content } => {
                    last_policy_denial = None;
                    match self.memory.save_playbook(slug, content) {
                        Ok(path) => {
                            consecutive_failures = 0;
                            memory_bundle.playbooks = self.memory.load_matching_playbooks(
                                focused_app.as_deref(),
                                focused_bundle_id.as_deref(),
                                trimmed_prompt,
                            )?;
                            non_trivial_summaries.push(format!("saved playbook {slug}"));
                            observation = format!("saved playbook {slug} to {}", path.display());
                            if let Ok(ds) = self.memory.record_action(
                                ExecutionRung::Memory,
                                format!("save_playbook {slug}"),
                                true,
                            ) {
                                memory_bundle.desk_state = ds;
                            }
                        }
                        Err(err) => {
                            step_ok = false;
                            consecutive_failures += 1;
                            observation = format!("save_playbook error: {err}");
                        }
                    }
                }

                CopilotAction::MemorySearch {
                    query,
                    app,
                    host,
                    limit,
                } => {
                    last_policy_denial = None;
                    let limit = limit.unwrap_or(5).clamp(1, 50);
                    match self
                        .memory
                        .search_episodes(query, app.as_deref(), host.as_deref(), limit)
                    {
                        Ok(hits) => {
                            consecutive_failures = 0;
                            if hits.is_empty() {
                                observation = format!("memory_search({query:?}): 0 matches");
                            } else {
                                let lines: Vec<String> = hits
                                    .iter()
                                    .map(|h| {
                                        format!(
                                            "[#{} host={} app={}] {}",
                                            h.record.id,
                                            h.record.host,
                                            h.record.app.as_deref().unwrap_or("-"),
                                            sanitize_text(&h.record.summary, 180)
                                        )
                                    })
                                    .collect();
                                observation = format!(
                                    "memory_search({query:?}): {} hit(s): {}",
                                    hits.len(),
                                    lines.join(" | ")
                                );
                            }
                            if let Ok(ds) = self.memory.record_action(
                                ExecutionRung::Memory,
                                format!("memory_search {:?} ({} hits)", query, hits.len()),
                                true,
                            ) {
                                memory_bundle.desk_state = ds;
                            }
                        }
                        Err(err) => {
                            step_ok = false;
                            consecutive_failures += 1;
                            observation = format!("memory_search error: {err}");
                        }
                    }
                }

                CopilotAction::Respond {
                    message,
                    keep_overlays,
                } => {
                    if !keep_overlays {
                        for ohost in &overlay_hosts_rendered {
                            let _ = self
                                .desktop
                                .call(
                                    Some(ohost.as_str()),
                                    RpcMethod::Overlay(OverlayParams {
                                        items: Vec::new(),
                                        clear: true,
                                    }),
                                )
                                .await;
                        }
                    }

                    self.clear_scratch_best_effort();

                    if !non_trivial_summaries.is_empty() {
                        let summary = format!(
                            "Prompt: {} | Actions: {} | Reply: {}",
                            sanitize_text(trimmed_prompt, 140),
                            non_trivial_summaries.join("; "),
                            sanitize_text(message, 160),
                        );
                        let episode = EpisodicRecord {
                            id: 0,
                            timestamp: self.clock.now(),
                            app: focused_app.clone(),
                            host: default_host.clone(),
                            summary,
                            thread_id: last_thread_id.clone(),
                            pr_url: memory_bundle.desk_state.last_pr.clone(),
                            board_id: last_board_id.clone(),
                        };
                        if let Err(err) = self.memory.record_episode(&episode) {
                            tracing::warn!(error = %err, "failed recording episodic summary");
                        }
                    }

                    return Ok(CopilotTurnOutcome {
                        reply: message.clone(),
                        steps_executed,
                        rungs_used,
                        escalated,
                        budget: last_budget,
                        tracked_threads_delta,
                    });
                }
            }

            let (bounded_obs, _) =
                truncate_head_tail(observation.as_bytes(), MAX_SCRATCH_OBSERVATION_BYTES);
            last_observation.clone_from(&bounded_obs);
            {
                let mut win = self
                    .window
                    .lock()
                    .map_err(|_| CopilotError::Memory("sliding window lock poisoned".into()))?;
                win.record_turn_step(TurnScratchEntry::new(
                    step,
                    rung,
                    action_desc,
                    bounded_obs,
                    step_ok,
                ));
            }
            prev_response = Some(resp);
        }

        // Reached max_steps without a Respond action.
        self.clear_scratch_best_effort();
        if let Some(reason) = last_policy_denial {
            return Err(CopilotError::PolicyDenied(reason));
        }

        Ok(CopilotTurnOutcome {
            reply: format!(
                "Reached step limit ({max_steps}). Last observation: {}",
                sanitize_text(&last_observation, 300)
            ),
            steps_executed,
            rungs_used,
            escalated,
            budget: last_budget,
            tracked_threads_delta,
        })
    }

    async fn inspect_focused_window(
        &self,
        host: &str,
    ) -> (
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
    ) {
        let method = RpcMethod::ListWindows(ListWindowsParams {
            app: None,
            include_displays: false,
        });
        match self.desktop.call(Some(host), method).await {
            Ok(RpcResult::Windows { windows, .. }) => {
                let focused = select_focused_window(&windows);
                match focused {
                    Some(win) => {
                        let app_name = win.app.name.clone();
                        let bundle_id = win.app.bundle_id.clone();
                        let title = win.title.clone();
                        let bundle_note = bundle_id
                            .as_deref()
                            .map(|b| format!(" ({b})"))
                            .unwrap_or_default();
                        let ctx = format!(
                            "Host: {host} | Focused App: {}{bundle_note} | Window: {:?} (w{})",
                            sanitize_text(&app_name, 64),
                            sanitize_text(&title, 96),
                            win.id
                        );
                        (Some(app_name), bundle_id, Some(title), Some(ctx))
                    }
                    None => (None, None, None, Some(format!("Host: {host}"))),
                }
            }
            Err(err) => {
                tracing::debug!(
                    host,
                    error = %err,
                    "focused window lookup skipped (daemon unreachable or unavailable)"
                );
                (None, None, None, Some(format!("Host: {host}")))
            }
            Ok(_) => (None, None, None, Some(format!("Host: {host}"))),
        }
    }

    fn process_rpc_result(
        &self,
        host: &str,
        focused_app: Option<&str>,
        focused_window_title: Option<&str>,
        result: &RpcResult,
        no_visual: bool,
    ) -> Result<(String, Option<String>), CopilotError> {
        match result {
            RpcResult::Status(st) => Ok((
                format!(
                    "status host={} os={} screen={:?} displays={} ax={} sc={} lease={}",
                    st.host,
                    st.os,
                    st.screen_state,
                    st.displays,
                    st.permissions.accessibility,
                    st.permissions.screen_recording,
                    st.active_lease
                        .as_ref()
                        .map_or("none", |l| l.owner.as_str())
                ),
                None,
            )),
            RpcResult::Windows { windows, displays } => {
                let focused = select_focused_window(windows);
                let window_hint = focused.map(|w| format!("{}: {}", w.app.name, w.title));
                let list: Vec<String> = windows
                    .iter()
                    .take(12)
                    .map(|w| {
                        format!(
                            "w{} [{}] {:?}{}",
                            w.id,
                            w.app.name,
                            sanitize_text(&w.title, 48),
                            if w.focused { "*" } else { "" }
                        )
                    })
                    .collect();
                Ok((
                    format!(
                        "{} display(s), {} window(s): {}",
                        displays.len(),
                        windows.len(),
                        list.join("; ")
                    ),
                    window_hint,
                ))
            }
            RpcResult::Snapshot(snap) => {
                let compact = snap.render_compact();
                let (bounded, _) =
                    truncate_head_tail(compact.as_bytes(), MAX_SCRATCH_OBSERVATION_BYTES - 128);
                let win_hint = snap
                    .window_title
                    .as_deref()
                    .map(|t| format!("{}: {t}", snap.app.name))
                    .or_else(|| Some(snap.app.name.clone()));
                Ok((bounded, win_hint))
            }
            RpcResult::Find {
                snapshot_id,
                matches,
            } => {
                let summary: Vec<String> = matches
                    .iter()
                    .take(12)
                    .map(|m| {
                        format!(
                            "{} {} {:?}",
                            m.ref_id,
                            m.role,
                            m.title.as_deref().or(m.label.as_deref()).unwrap_or("")
                        )
                    })
                    .collect();
                Ok((
                    format!(
                        "find snapshot={snapshot_id} ({} match(es)): {}",
                        matches.len(),
                        summary.join("; ")
                    ),
                    None,
                ))
            }
            RpcResult::Screenshot(shot) => {
                if no_visual {
                    return Ok(("screenshot skipped (no_visual mode)".to_string(), None));
                }
                let obs = self.ingest_screenshot(
                    host,
                    focused_app.unwrap_or("Display"),
                    focused_window_title.unwrap_or(""),
                    shot,
                    None,
                )?;
                Ok((obs, None))
            }
            RpcResult::Act(act) => {
                let mut parts = vec![format!(
                    "act dry_run={} completed={}/{} stopped={} paused={}",
                    act.dry_run, act.completed, act.total, act.stopped_early, act.paused_early
                )];
                if let Some(err) = &act.error {
                    parts.push(format!("error={err}"));
                }
                for step in act.steps.iter().take(6) {
                    parts.push(format!(
                        "#{}:{}({})={}",
                        step.index,
                        step.op,
                        if step.ok { "ok" } else { "err" },
                        sanitize_text(&step.detail, 80)
                    ));
                }
                let snap_text = act.snapshot.as_ref().map(|s| s.render_compact());
                if let Some(shot) = &act.screenshot {
                    if no_visual {
                        parts.push("screenshot skipped (no_visual mode)".to_string());
                    } else {
                        let shot_obs = self.ingest_screenshot(
                            host,
                            focused_app.unwrap_or("Display"),
                            focused_window_title.unwrap_or(""),
                            shot,
                            snap_text.clone(),
                        )?;
                        parts.push(shot_obs);
                    }
                } else if let Some(compact) = snap_text {
                    let (bounded, _) = truncate_head_tail(compact.as_bytes(), 1500);
                    parts.push(bounded);
                }
                let win_hint = act.snapshot.as_ref().map(|s| s.app.name.clone());
                Ok((parts.join(" | "), win_hint))
            }
            RpcResult::ReadText(rt) => {
                let (bounded, _) =
                    truncate_head_tail(rt.text.as_bytes(), MAX_SCRATCH_OBSERVATION_BYTES - 128);
                Ok((format!("read_text ({}): {bounded}", rt.source), None))
            }
            RpcResult::Menu { detail } => Ok((format!("menu: {detail}"), None)),
            RpcResult::Wait {
                matched,
                elapsed_ms,
                detail,
                snapshot,
                screenshot,
            } => {
                let mut parts = vec![format!(
                    "wait matched={matched} elapsed_ms={elapsed_ms} detail={detail}"
                )];
                let snap_text = snapshot.as_ref().map(|s| s.render_compact());
                if let Some(shot) = screenshot {
                    if no_visual {
                        parts.push("screenshot skipped (no_visual mode)".to_string());
                    } else {
                        let shot_obs = self.ingest_screenshot(
                            host,
                            focused_app.unwrap_or("Display"),
                            focused_window_title.unwrap_or(""),
                            shot,
                            snap_text.clone(),
                        )?;
                        parts.push(shot_obs);
                    }
                } else if let Some(compact) = snap_text {
                    let (bounded, _) = truncate_head_tail(compact.as_bytes(), 1500);
                    parts.push(bounded);
                }
                let win_hint = snapshot.as_ref().map(|s| s.app.name.clone());
                Ok((parts.join(" | "), win_hint))
            }
            RpcResult::Overlay {
                active,
                ids,
                cleared,
            } => Ok((
                format!(
                    "overlay active={active} cleared={cleared} ids=[{}]",
                    ids.join(", ")
                ),
                None,
            )),
            RpcResult::Session { lease, .. } => Ok((
                format!("session {} ({})", lease.session_id, lease.owner),
                None,
            )),
            RpcResult::Released { message } => Ok((format!("released: {message}"), None)),
            RpcResult::Stopped { had_active_session } => Ok((
                format!("stopped had_active_session={had_active_session}"),
                None,
            )),
            RpcResult::Resumed {
                was_paused,
                message,
            } => Ok((format!("resumed was_paused={was_paused}: {message}"), None)),
            RpcResult::Policy(pol) => Ok((format!("policy mode={:?}", pol.mode), None)),
            RpcResult::StreamStarted { subscriber_id, .. } => {
                Ok((format!("stream_started id={subscriber_id}"), None))
            }
            RpcResult::ExcludedWindows { count } => {
                Ok((format!("excluded_windows count={count}"), None))
            }
        }
    }

    /// Decode a screenshot result into a private `0600` temp file in
    /// `self.frame_temp_dir`, push it into [`SlidingVisualWindow`], and
    /// immediately delete any evicted temp image file.
    fn ingest_screenshot(
        &self,
        host: &str,
        app: &str,
        window_title: &str,
        shot: &ScreenshotResult,
        snapshot_text: Option<String>,
    ) -> Result<String, CopilotError> {
        if shot.unchanged {
            return Ok(format!(
                "screenshot unchanged ({}x{}, hash={})",
                shot.width, shot.height, shot.hash
            ));
        }

        let Some(b64) = shot.data_base64.as_deref().filter(|s| !s.is_empty()) else {
            return Ok(format!(
                "screenshot metadata only ({}x{}, hash={})",
                shot.width, shot.height, shot.hash
            ));
        };

        let bytes = BASE64
            .decode(b64)
            .map_err(|err| CopilotError::Desktop(format!("invalid screenshot base64: {err}")))?;

        self.ensure_frame_temp_dir()?;
        let seq = self.frame_seq.fetch_add(1, Ordering::Relaxed) + 1;
        let frame_id = format!("frame-{seq}");
        let ext = if shot.mime_type.eq_ignore_ascii_case("image/png") {
            "png"
        } else {
            "jpg"
        };
        let path = self.frame_temp_dir.join(format!("{frame_id}.{ext}"));
        write_private_file(&path, &bytes)?;

        let estimated_vision_tokens = estimate_vision_tokens(shot.width, shot.height);
        let frame = VisualFrameRef {
            id: frame_id.clone(),
            captured_at: self.clock.now(),
            host: host.to_string(),
            app: app.to_string(),
            window_title: window_title.to_string(),
            image_path: path.clone(),
            snapshot_text,
            estimated_vision_tokens,
        };

        let evicted = {
            let mut win = self
                .window
                .lock()
                .map_err(|_| CopilotError::Memory("sliding window lock poisoned".into()))?;
            win.push_frame(frame, None)
        };

        if let Some(evicted_frame) = evicted {
            delete_frame_file(&evicted_frame.image_path);
        }

        let refs_note = if shot.annotated_refs.is_empty() {
            String::new()
        } else {
            format!(" annotated_refs={}", shot.annotated_refs.len())
        };
        Ok(format!(
            "captured {frame_id} ({}x{}, {}, ~{} vision tokens{refs_note}) -> {}",
            shot.width,
            shot.height,
            shot.mime_type,
            estimated_vision_tokens,
            path.display()
        ))
    }

    fn ensure_frame_temp_dir(&self) -> Result<(), CopilotError> {
        if !self.frame_temp_dir.exists() {
            fs::create_dir_all(&self.frame_temp_dir).map_err(|err| {
                CopilotError::Desktop(format!(
                    "create frame temp dir {}: {err}",
                    self.frame_temp_dir.display()
                ))
            })?;
            #[cfg(unix)]
            {
                let _ =
                    fs::set_permissions(&self.frame_temp_dir, fs::Permissions::from_mode(0o700));
            }
        }
        Ok(())
    }

    fn clear_scratch_best_effort(&self) {
        if let Ok(mut win) = self.window.lock() {
            win.clear_turn_scratch();
        }
    }
}

impl Drop for CopilotEngine {
    fn drop(&mut self) {
        if let Ok(mut win) = self.window.lock() {
            let evicted = win.reset();
            delete_frame_files(&evicted);
        }
        let _ = fs::remove_dir_all(&self.frame_temp_dir);
    }
}

fn check_stop(stop: &AtomicBool, reason: &str) -> Result<(), CopilotError> {
    if stop.load(Ordering::Relaxed) {
        Err(CopilotError::Cancelled(reason.to_string()))
    } else {
        Ok(())
    }
}

fn resolve_target_host<'a>(explicit: Option<&'a str>, default_host: &'a str) -> &'a str {
    explicit
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(default_host)
}

fn post_action_is_visual(after: PostAction) -> bool {
    matches!(after, PostAction::Screenshot | PostAction::Annotated)
}

fn rpc_method_requests_visual(method: &RpcMethod) -> bool {
    match method {
        RpcMethod::Screenshot(_) => true,
        RpcMethod::Act(params) => post_action_is_visual(params.after),
        RpcMethod::Wait(params) => post_action_is_visual(params.after),
        _ => false,
    }
}

fn record_overlay_host(hosts: &mut Vec<String>, host: &str) {
    if !hosts.iter().any(|h| h == host) {
        hosts.push(host.to_string());
    }
}

fn select_focused_window(windows: &[WindowInfo]) -> Option<&WindowInfo> {
    windows
        .iter()
        .find(|w| w.focused && w.on_screen)
        .or_else(|| windows.iter().find(|w| w.focused))
        .or_else(|| windows.iter().find(|w| w.on_screen && w.layer == 0))
        .or_else(|| windows.first())
}

fn write_private_file(path: &Path, bytes: &[u8]) -> Result<(), CopilotError> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        opts.mode(0o600);
    }
    let mut file = opts.open(path).map_err(|err| {
        CopilotError::Desktop(format!("create screenshot file {}: {err}", path.display()))
    })?;
    file.write_all(bytes).map_err(|err| {
        CopilotError::Desktop(format!("write screenshot file {}: {err}", path.display()))
    })?;
    file.flush().map_err(|err| {
        CopilotError::Desktop(format!("flush screenshot file {}: {err}", path.display()))
    })?;
    Ok(())
}

fn delete_frame_files(frames: &[VisualFrameRef]) {
    for frame in frames {
        delete_frame_file(&frame.image_path);
    }
}

fn delete_frame_file(path: &Path) {
    if !path.as_os_str().is_empty() {
        let _ = fs::remove_file(path);
    }
}

fn estimate_vision_tokens(width: u32, height: u32) -> usize {
    let pixels = u64::from(width).saturating_mul(u64::from(height));
    let est = pixels / 750;
    usize::try_from(est.clamp(256, 1_600)).unwrap_or(1_600)
}

fn format_cli_observation(out: &crate::types::CliCommandOutput) -> String {
    let mut parts = vec![format!("exit={} ({}ms)", out.exit_code, out.duration_ms)];
    if !out.stdout.trim().is_empty() {
        parts.push(format!("stdout: {}", out.stdout.trim()));
    }
    if !out.stderr.trim().is_empty() {
        parts.push(format!("stderr: {}", out.stderr.trim()));
    }
    if out.truncated {
        parts.push("[truncated]".to_string());
    }
    parts.join(" | ")
}

fn extract_act_cancellation(result: &RpcResult) -> Option<CopilotError> {
    if let RpcResult::Act(act) = result {
        if let Some(err) = &act.error
            && matches!(err.code, ErrorCode::StoppedByUser | ErrorCode::PausedByUser)
        {
            return Some(CopilotError::from(err.clone()));
        }
        if act.paused_early {
            return Some(CopilotError::Cancelled(
                "desktopd yield-paused active control session".into(),
            ));
        }
        if act.stopped_early {
            return Some(CopilotError::Cancelled(
                "desktopd stopped active control session".into(),
            ));
        }
    }
    None
}

fn act_result_has_error(result: &RpcResult) -> bool {
    matches!(
        result,
        RpcResult::Act(act) if matches!(act.as_ref(), ActResult { error: Some(_), .. })
    )
}

fn rpc_method_name(method: &RpcMethod) -> &'static str {
    match method {
        RpcMethod::Status => "status",
        RpcMethod::RequestPermissions => "request_permissions",
        RpcMethod::ListWindows(_) => "list_windows",
        RpcMethod::SessionStart(_) => "session_start",
        RpcMethod::SessionEnd => "session_end",
        RpcMethod::Snapshot(_) => "snapshot",
        RpcMethod::Find(_) => "find",
        RpcMethod::Screenshot(_) => "screenshot",
        RpcMethod::Act(_) => "act",
        RpcMethod::ReadText(_) => "read_text",
        RpcMethod::Menu(_) => "menu",
        RpcMethod::Wait(_) => "wait",
        RpcMethod::Overlay(_) => "overlay",
        RpcMethod::Stop => "stop",
        RpcMethod::Resume => "resume",
        RpcMethod::PolicyGet => "policy_get",
        RpcMethod::PolicySet(_) => "policy_set",
        RpcMethod::Stream(_) => "stream",
        RpcMethod::SetExcludedWindows(_) => "set_excluded_windows",
    }
}

fn describe_action(action: &CopilotAction) -> String {
    match action {
        CopilotAction::RunCli { command, .. } => {
            format!("run_cli: {}", sanitize_text(command, 60))
        }
        CopilotAction::DesktopRpc { method, .. } => {
            format!("desktop_rpc: {}", rpc_method_name(method))
        }
        CopilotAction::GuideOverlay { params, .. } => {
            format!("guide_overlay ({} items)", params.items.len())
        }
        CopilotAction::DryRunAct { params, .. } => {
            format!("dry_run_act ({} steps)", params.steps.len())
        }
        CopilotAction::StartT3Thread { project, .. } => format!("start_t3_thread ({project})"),
        CopilotAction::SendT3Thread { thread_id, .. } => format!("send_t3_thread ({thread_id})"),
        CopilotAction::CheckT3Thread { thread_id, .. } => format!("check_t3_thread ({thread_id})"),
        CopilotAction::ListT3Threads { .. } => "list_t3_threads".to_string(),
        CopilotAction::BoardCommand { args } => format!("board {}", args.join(" ")),
        CopilotAction::UpdateProfile { .. } => "update_profile".to_string(),
        CopilotAction::SavePlaybook { slug, .. } => format!("save_playbook ({slug})"),
        CopilotAction::MemorySearch { query, .. } => {
            format!("memory_search ({})", sanitize_text(query, 40))
        }
        CopilotAction::Respond { .. } => "respond".to_string(),
    }
}

fn extract_board_id(args: &[String]) -> Option<String> {
    args.iter()
        .find(|arg| {
            let trimmed = arg.trim();
            trimmed.contains('-')
                && !trimmed.starts_with('-')
                && trimmed.rsplit_once('-').is_some_and(|(_, num)| {
                    !num.is_empty() && num.chars().all(|c| c.is_ascii_digit())
                })
        })
        .cloned()
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    use chrono::{Duration as ChronoDuration, TimeZone, Utc};
    use desktop_proto::{
        ActParams, ActionStep, AppInfo, ImageFormat, OverlayItem, OverlayStyle, OverlayTarget,
        Rect, ScreenshotParams, ScreenshotTarget, Snapshot, SnapshotParams, Target, UiNode,
    };
    use tempfile::TempDir;

    use super::*;
    use crate::MockClock;
    use crate::types::{CliCommandOutput, T3ThreadSummary};

    fn t0() -> chrono::DateTime<Utc> {
        Utc.with_ymd_and_hms(2026, 12, 23, 3, 0, 0)
            .single()
            .expect("valid sample timestamp")
    }

    struct ScriptedLlm {
        responses: Mutex<VecDeque<LlmTurnResponse>>,
        requests: Mutex<Vec<LlmTurnRequest>>,
        calls: AtomicUsize,
    }

    impl ScriptedLlm {
        fn new(responses: Vec<LlmTurnResponse>) -> Self {
            Self {
                responses: Mutex::new(responses.into()),
                requests: Mutex::new(Vec::new()),
                calls: AtomicUsize::new(0),
            }
        }

        fn calls(&self) -> usize {
            self.calls.load(Ordering::SeqCst)
        }

        fn requests(&self) -> Vec<LlmTurnRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl LlmBackend for ScriptedLlm {
        fn complete(
            &self,
            req: &LlmTurnRequest,
            stop: &AtomicBool,
        ) -> Result<LlmTurnResponse, CopilotError> {
            if stop.load(Ordering::Relaxed) {
                return Err(CopilotError::Cancelled("stopped".into()));
            }
            self.calls.fetch_add(1, Ordering::SeqCst);
            self.requests.lock().unwrap().push(req.clone());
            self.responses
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| CopilotError::Llm("no scripted responses left".into()))
        }
    }

    struct RecordingCli {
        commands: Mutex<Vec<String>>,
        exit_code: i32,
    }

    impl RecordingCli {
        fn new(exit_code: i32) -> Self {
            Self {
                commands: Mutex::new(Vec::new()),
                exit_code,
            }
        }

        fn commands(&self) -> Vec<String> {
            self.commands.lock().unwrap().clone()
        }
    }

    impl CliRunner for RecordingCli {
        fn run(
            &self,
            command: &str,
            _cwd: Option<&str>,
            _timeout: Duration,
            _max_bytes: usize,
            _stop: &AtomicBool,
        ) -> Result<CliCommandOutput, CopilotError> {
            self.commands.lock().unwrap().push(command.to_string());
            Ok(CliCommandOutput {
                exit_code: self.exit_code,
                stdout: format!("ran: {command}"),
                stderr: String::new(),
                truncated: false,
                duration_ms: 5,
            })
        }
    }

    struct MockT3 {
        started: Mutex<Vec<String>>,
    }

    impl MockT3 {
        fn new() -> Self {
            Self {
                started: Mutex::new(Vec::new()),
            }
        }
    }

    impl T3Runner for MockT3 {
        fn list_threads(
            &self,
            _project: Option<&str>,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<Vec<T3ThreadSummary>, CopilotError> {
            Ok(vec![])
        }

        fn start_thread(
            &self,
            project: &str,
            _prompt: &str,
            _host: Option<&str>,
            topic: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<T3ThreadSummary, CopilotError> {
            let id = format!("t3-{}", self.started.lock().unwrap().len() + 1);
            self.started.lock().unwrap().push(id.clone());
            Ok(T3ThreadSummary {
                thread_id: id,
                status: "running".into(),
                title: topic.unwrap_or(project).to_string(),
                last_message: None,
                raw_output: String::new(),
            })
        }

        fn send_thread(
            &self,
            thread_id: &str,
            message: &str,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<T3ThreadSummary, CopilotError> {
            Ok(T3ThreadSummary {
                thread_id: thread_id.into(),
                status: "running".into(),
                title: "demo".into(),
                last_message: Some(message.into()),
                raw_output: String::new(),
            })
        }

        fn show_thread(
            &self,
            thread_id: &str,
            _host: Option<&str>,
            _stop: &AtomicBool,
        ) -> Result<T3ThreadSummary, CopilotError> {
            Ok(T3ThreadSummary {
                thread_id: thread_id.into(),
                status: "completed".into(),
                title: "demo".into(),
                last_message: Some("Done".into()),
                raw_output: String::new(),
            })
        }

        fn run_board(
            &self,
            args: &[String],
            _stop: &AtomicBool,
        ) -> Result<CliCommandOutput, CopilotError> {
            Ok(CliCommandOutput {
                exit_code: 0,
                stdout: format!("board: {}", args.join(" ")),
                stderr: String::new(),
                truncated: false,
                duration_ms: 2,
            })
        }
    }

    struct MockDesktop {
        shot_counter: AtomicUsize,
        act_dry_runs: Mutex<Vec<bool>>,
        overlays: Mutex<Vec<OverlayParams>>,
    }

    impl MockDesktop {
        fn new() -> Self {
            Self {
                shot_counter: AtomicUsize::new(0),
                act_dry_runs: Mutex::new(Vec::new()),
                overlays: Mutex::new(Vec::new()),
            }
        }
    }

    impl DesktopTransport for MockDesktop {
        fn call<'a>(&'a self, _host: Option<&'a str>, method: RpcMethod) -> DesktopCallFuture<'a> {
            Box::pin(async move {
                match method {
                    RpcMethod::ListWindows(_) => Ok(RpcResult::Windows {
                        displays: vec![],
                        windows: vec![WindowInfo {
                            id: 42,
                            title: "Notes Doc".into(),
                            app: AppInfo {
                                name: "Notes".into(),
                                bundle_id: Some("com.apple.Notes".into()),
                                pid: Some(100),
                                path: None,
                                running: true,
                            },
                            bounds: Rect {
                                x: 0.0,
                                y: 0.0,
                                width: 800.0,
                                height: 600.0,
                            },
                            layer: 0,
                            alpha: 1.0,
                            focused: true,
                            minimized: false,
                            on_screen: true,
                            display_index: Some(0),
                        }],
                    }),
                    RpcMethod::Snapshot(_) => Ok(RpcResult::Snapshot(Box::new(Snapshot {
                        snapshot_id: "snap-1".into(),
                        app: AppInfo {
                            name: "Notes".into(),
                            bundle_id: Some("com.apple.Notes".into()),
                            pid: Some(100),
                            path: None,
                            running: true,
                        },
                        window_id: Some(42),
                        window_title: Some("Notes Doc".into()),
                        window_bounds: Some(Rect {
                            x: 0.0,
                            y: 0.0,
                            width: 800.0,
                            height: 600.0,
                        }),
                        truncated: false,
                        total_nodes: 1,
                        emitted_nodes: 1,
                        elapsed_ms: 4,
                        root: UiNode {
                            ref_id: "@e1".into(),
                            role: "button".into(),
                            subrole: None,
                            title: Some("Save".into()),
                            label: None,
                            value: None,
                            bounds: None,
                            enabled: true,
                            focused: false,
                            selected: false,
                            actions: vec![],
                            children: vec![],
                        },
                    }))),
                    RpcMethod::Screenshot(params) => {
                        let n = self.shot_counter.fetch_add(1, Ordering::SeqCst) + 1;
                        let payload = BASE64.encode(format!("fake-image-{n}"));
                        Ok(RpcResult::Screenshot(Box::new(ScreenshotResult {
                            snapshot_id: None,
                            width: 1280,
                            height: 800,
                            display_bounds: Rect {
                                x: 0.0,
                                y: 0.0,
                                width: 1280.0,
                                height: 800.0,
                            },
                            mime_type: params.format.mime_type().to_string(),
                            hash: format!("hash-{n}"),
                            unchanged: false,
                            data_base64: Some(payload),
                            annotated_refs: vec![],
                        })))
                    }
                    RpcMethod::Overlay(params) => {
                        let count = params.items.len();
                        let cleared = params.clear;
                        self.overlays.lock().unwrap().push(params);
                        Ok(RpcResult::Overlay {
                            active: count,
                            ids: vec!["ov-1".into()],
                            cleared,
                        })
                    }
                    RpcMethod::Act(params) => {
                        self.act_dry_runs.lock().unwrap().push(params.dry_run);
                        Ok(RpcResult::Act(Box::new(ActResult {
                            completed: params.steps.len(),
                            total: params.steps.len(),
                            stopped_early: false,
                            paused_early: false,
                            paused_step: None,
                            dry_run: params.dry_run,
                            error: None,
                            duration_ms: 5,
                            steps: vec![],
                            snapshot: None,
                            screenshot: None,
                            released: false,
                        })))
                    }
                    other => Err(RpcError::new(
                        ErrorCode::InvalidInput,
                        format!("unsupported mock method {other:?}"),
                    )),
                }
            })
        }
    }

    #[tokio::test]
    async fn engine_zero_idle_calls_and_destructive_cli_gating() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(t0()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let llm = Arc::new(ScriptedLlm::new(vec![
            LlmTurnResponse {
                thought: Some("try destructive command".into()),
                rung: ExecutionRung::Cli,
                escalate_effort: false,
                action: CopilotAction::RunCli {
                    command: "rm -rf /tmp/example-dir".into(),
                    cwd: None,
                    confirm: false,
                },
            },
            LlmTurnResponse {
                thought: Some("blocked, reply cleanly".into()),
                rung: ExecutionRung::DirectReply,
                escalate_effort: false,
                action: CopilotAction::Respond {
                    message: "Refused destructive rm -rf without confirmation.".into(),
                    keep_overlays: false,
                },
            },
        ]));
        let cli = Arc::new(RecordingCli::new(0));
        let t3 = Arc::new(MockT3::new());
        let desktop = Arc::new(MockDesktop::new());

        let engine = CopilotEngine::new(cfg, clock, memory, llm.clone(), cli.clone(), t3, desktop);

        // Zero idle LLM calls before any prompt is submitted.
        assert_eq!(llm.calls(), 0);

        let stop = AtomicBool::new(false);
        let outcome = engine
            .run_turn("clean temp dir", TurnOptions::default(), &stop)
            .await
            .unwrap();

        assert_eq!(
            outcome.reply,
            "Refused destructive rm -rf without confirmation."
        );
        assert!(
            cli.commands().is_empty(),
            "destructive command must never execute without confirmation"
        );
        // Step 2 should have escalated to High after the step-1 policy failure!
        assert!(outcome.escalated);
        let reqs = llm.requests();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[0].effort, LlmEffort::Low);
        assert_eq!(reqs[1].effort, LlmEffort::High);
        assert!(reqs[1].prompt.dynamic_suffix.contains("policy_denied"));
    }

    #[tokio::test]
    async fn engine_sliding_screenshot_eviction_deletes_evicted_temp_files_and_drop_cleans_dir() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(t0()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));

        let shot_step = || LlmTurnResponse {
            thought: None,
            rung: ExecutionRung::BackgroundAx,
            escalate_effort: false,
            action: CopilotAction::DesktopRpc {
                host: None,
                method: RpcMethod::Screenshot(ScreenshotParams {
                    target: ScreenshotTarget::Display { index: None },
                    annotate: false,
                    format: ImageFormat::Png,
                    if_changed_since: None,
                    focus_mode: Default::default(),
                }),
            },
        };

        let llm = Arc::new(ScriptedLlm::new(vec![
            shot_step(),
            shot_step(),
            shot_step(),
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::DirectReply,
                escalate_effort: false,
                action: CopilotAction::Respond {
                    message: "Captured 3 screenshots; kept 2.".into(),
                    keep_overlays: false,
                },
            },
        ]));

        let engine = CopilotEngine::new(
            cfg,
            clock.clone(),
            memory,
            llm.clone(),
            Arc::new(RecordingCli::new(0)),
            Arc::new(MockT3::new()),
            Arc::new(MockDesktop::new()),
        );
        let temp_dir = engine.frame_temp_dir().to_path_buf();
        let stop = AtomicBool::new(false);

        let outcome = engine
            .run_turn("watch screen changes", TurnOptions::default(), &stop)
            .await
            .unwrap();
        assert_eq!(outcome.steps_executed, 4);
        assert_eq!(engine.active_frame_count(), 2);

        // Frame 1 must have been evicted and its temp file deleted immediately!
        assert!(!temp_dir.join("frame-1.png").exists());
        assert!(temp_dir.join("frame-2.png").exists());
        assert!(temp_dir.join("frame-3.png").exists());

        // The 4th LLM request must carry <= 2 images (frame-2 and frame-3).
        let reqs = llm.requests();
        assert_eq!(reqs[3].prompt.image_paths.len(), 2);
        assert_eq!(reqs[3].prompt.image_paths[0], temp_dir.join("frame-2.png"));
        assert_eq!(reqs[3].prompt.image_paths[1], temp_dir.join("frame-3.png"));

        // Advancing clock past idle_reset_secs evicts remaining frames on next turn.
        clock.advance(ChronoDuration::seconds(601));
        {
            let mut guard = llm.responses.lock().unwrap();
            guard.push_back(LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::DirectReply,
                escalate_effort: false,
                action: CopilotAction::Respond {
                    message: "Fresh after idle.".into(),
                    keep_overlays: false,
                },
            });
        }
        let _ = engine
            .run_turn("hello again", TurnOptions::default(), &stop)
            .await
            .unwrap();
        assert_eq!(engine.active_frame_count(), 0);
        assert!(!temp_dir.join("frame-2.png").exists());
        assert!(!temp_dir.join("frame-3.png").exists());

        drop(engine);
        assert!(!temp_dir.exists());
    }

    #[tokio::test]
    async fn engine_executes_guide_overlay_dry_run_t3_and_memory_actions() {
        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(t0()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        // Save a playbook matching com.apple.Notes so lazy loading triggers!
        memory
            .save_playbook("com.apple.Notes", "# Notes Playbook\nPrefer Guide Mode.")
            .unwrap();

        let llm = Arc::new(ScriptedLlm::new(vec![
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::BackgroundAx,
                escalate_effort: false,
                action: CopilotAction::DesktopRpc {
                    host: None,
                    method: RpcMethod::Snapshot(SnapshotParams::default()),
                },
            },
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::VisualGuide,
                escalate_effort: false,
                action: CopilotAction::GuideOverlay {
                    host: None,
                    params: OverlayParams {
                        items: vec![OverlayItem {
                            id: Some("save-btn".into()),
                            target: OverlayTarget::Ref {
                                ref_id: "@e1".into(),
                            },
                            label: Some("Save".into()),
                            color: Some("emerald".into()),
                            style: OverlayStyle::Callout,
                            ttl_ms: Some(5000),
                            dismissible: true,
                        }],
                        clear: false,
                    },
                },
            },
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::VisualGuide,
                escalate_effort: false,
                action: CopilotAction::DryRunAct {
                    host: None,
                    params: ActParams {
                        steps: vec![ActionStep::Click {
                            target: Target::Ref {
                                ref_id: "@e1".into(),
                            },
                            button: Default::default(),
                            count: 1,
                            modifiers: vec![],
                            mode: Default::default(),
                            confirm: false,
                        }],
                        dry_run: false, // Engine MUST force this to true!
                        ..ActParams::default()
                    },
                },
            },
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::AsyncAgent,
                escalate_effort: false,
                action: CopilotAction::StartT3Thread {
                    project: "agent-desktop".into(),
                    prompt: "Polish notes sync".into(),
                    host: None,
                    topic: Some("notes-sync".into()),
                },
            },
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::Memory,
                escalate_effort: false,
                action: CopilotAction::UpdateProfile {
                    rule: "Always highlight Save before clicking".into(),
                },
            },
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::DirectReply,
                escalate_effort: false,
                action: CopilotAction::Respond {
                    message: "All 4 rungs completed.".into(),
                    keep_overlays: true,
                },
            },
        ]));

        let desktop = Arc::new(MockDesktop::new());
        let engine = CopilotEngine::new(
            cfg,
            clock,
            memory.clone(),
            llm.clone(),
            Arc::new(RecordingCli::new(0)),
            Arc::new(MockT3::new()),
            desktop.clone(),
        );

        let stop = AtomicBool::new(false);
        let outcome = engine
            .run_turn("help me save my note", TurnOptions::default(), &stop)
            .await
            .unwrap();

        assert_eq!(outcome.reply, "All 4 rungs completed.");
        assert_eq!(outcome.steps_executed, 6);
        assert_eq!(outcome.tracked_threads_delta.len(), 1);
        assert_eq!(outcome.tracked_threads_delta[0].thread_id, "t3-1");

        // Lazy playbook matched focused com.apple.Notes window and was injected into static_prefix.
        let reqs = llm.requests();
        assert!(reqs[0].prompt.static_prefix.contains("Notes Playbook"));

        // DryRunAct forced dry_run = true even when struct had false.
        assert_eq!(*desktop.act_dry_runs.lock().unwrap(), vec![true]);

        // keep_overlays: true preserved the overlay without sending a trailing clear.
        assert_eq!(desktop.overlays.lock().unwrap().len(), 1);

        // Profile rule persisted and episodic summary searchable in SQLite FTS5.
        assert!(
            memory
                .load_profile()
                .unwrap()
                .contains("Always highlight Save before clicking")
        );
        let hits = memory
            .search_episodes("save note", Some("Notes"), Some("local"), 5)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].record.thread_id.as_deref(), Some("t3-1"));
    }

    struct HostRecordingOverlayDesktop {
        calls: Mutex<Vec<(String, String)>>,
        paused_act: bool,
        stopped_rpc: bool,
    }

    impl DesktopTransport for HostRecordingOverlayDesktop {
        fn call<'a>(&'a self, host: Option<&'a str>, method: RpcMethod) -> DesktopCallFuture<'a> {
            let h = host.unwrap_or("local").to_string();
            Box::pin(async move {
                self.calls
                    .lock()
                    .unwrap()
                    .push((h, rpc_method_name(&method).to_string()));
                if self.stopped_rpc && !matches!(method, RpcMethod::ListWindows(_)) {
                    return Err(RpcError::new(ErrorCode::StoppedByUser, "double esc"));
                }
                match method {
                    RpcMethod::ListWindows(_) => Ok(RpcResult::Windows {
                        displays: vec![],
                        windows: vec![],
                    }),
                    RpcMethod::Overlay(params) => Ok(RpcResult::Overlay {
                        active: params.items.len(),
                        ids: vec![],
                        cleared: params.clear,
                    }),
                    RpcMethod::Act(params) => Ok(RpcResult::Act(Box::new(ActResult {
                        completed: 0,
                        total: params.steps.len(),
                        stopped_early: false,
                        paused_early: self.paused_act,
                        paused_step: self.paused_act.then_some(0),
                        dry_run: params.dry_run,
                        error: self
                            .paused_act
                            .then(|| RpcError::new(ErrorCode::PausedByUser, "mouse moved")),
                        duration_ms: 2,
                        steps: vec![],
                        snapshot: None,
                        screenshot: None,
                        released: false,
                    }))),
                    _ => Err(RpcError::new(ErrorCode::InvalidInput, "unexpected")),
                }
            })
        }
    }

    #[tokio::test]
    async fn engine_enforces_no_visual_stream_rejection_yield_pause_multi_host_overlay_and_t3_host()
    {
        use desktop_proto::{StreamParams, WaitCondition, WaitParams};

        let tmp = TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let clock = Arc::new(MockClock::new(t0()));
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));

        // 1. Capture one frame in a visual turn, then verify a subsequent `--no-visual` turn
        //    strips pre-existing image_paths AND blocks Screenshot, Wait(after=Annotated),
        //    DryRunAct(after=Screenshot), and Stream RPCs.
        let llm = Arc::new(ScriptedLlm::new(vec![
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::BackgroundAx,
                escalate_effort: false,
                action: CopilotAction::DesktopRpc {
                    host: None,
                    method: RpcMethod::Screenshot(ScreenshotParams {
                        target: ScreenshotTarget::Display { index: None },
                        annotate: false,
                        format: ImageFormat::Png,
                        if_changed_since: None,
                        focus_mode: Default::default(),
                    }),
                },
            },
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::DirectReply,
                escalate_effort: false,
                action: CopilotAction::Respond {
                    message: "Captured.".into(),
                    keep_overlays: false,
                },
            },
            // Turn 2 (no_visual = true): tries Stream, Wait(Annotated), DryRunAct(Screenshot), then Respond.
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::BackgroundAx,
                escalate_effort: false,
                action: CopilotAction::DesktopRpc {
                    host: None,
                    method: RpcMethod::Stream(StreamParams::default()),
                },
            },
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::BackgroundAx,
                escalate_effort: false,
                action: CopilotAction::DesktopRpc {
                    host: None,
                    method: RpcMethod::Wait(WaitParams {
                        condition: WaitCondition::FocusedApp {
                            app: "Notes".into(),
                        },
                        timeout_ms: 1000,
                        after: PostAction::Annotated,
                    }),
                },
            },
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::VisualGuide,
                escalate_effort: false,
                action: CopilotAction::DryRunAct {
                    host: None,
                    params: ActParams {
                        steps: vec![ActionStep::Sleep {
                            ms: 10,
                            confirm: false,
                        }],
                        after: PostAction::Screenshot,
                        dry_run: true,
                        ..ActParams::default()
                    },
                },
            },
            LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::DirectReply,
                escalate_effort: false,
                action: CopilotAction::Respond {
                    message: "No-visual honored.".into(),
                    keep_overlays: false,
                },
            },
        ]));

        let engine = CopilotEngine::new(
            cfg.clone(),
            clock.clone(),
            memory.clone(),
            llm.clone(),
            Arc::new(RecordingCli::new(0)),
            Arc::new(MockT3::new()),
            Arc::new(MockDesktop::new()),
        );
        let stop = AtomicBool::new(false);
        let _ = engine
            .run_turn("take screenshot", TurnOptions::default(), &stop)
            .await
            .unwrap();
        assert_eq!(engine.active_frame_count(), 1);

        let res2 = engine
            .run_turn(
                "text-only question",
                TurnOptions {
                    no_visual: true,
                    ..TurnOptions::default()
                },
                &stop,
            )
            .await
            .unwrap();
        assert_eq!(res2.reply, "No-visual honored.");
        let reqs = llm.requests();
        // Every request during Turn 2 must have 0 attached image paths and 0 vision tokens!
        for req in &reqs[2..] {
            assert!(req.prompt.image_paths.is_empty());
            assert_eq!(req.prompt.budget.vision_tokens, 0);
        }
        assert!(
            reqs[3]
                .prompt
                .dynamic_suffix
                .contains("does not support live stream")
        );
        assert!(reqs[4].prompt.dynamic_suffix.contains("no_visual"));
        assert!(reqs[5].prompt.dynamic_suffix.contains("no_visual"));

        // 2. Yield-pause (ActResult paused_early) and StoppedByUser RPC error halt turn immediately.
        let paused_desktop = Arc::new(HostRecordingOverlayDesktop {
            calls: Mutex::new(Vec::new()),
            paused_act: true,
            stopped_rpc: false,
        });
        let paused_engine = CopilotEngine::new(
            cfg.clone(),
            clock.clone(),
            memory.clone(),
            Arc::new(ScriptedLlm::new(vec![LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::VisualGuide,
                escalate_effort: false,
                action: CopilotAction::DryRunAct {
                    host: None,
                    params: ActParams {
                        steps: vec![ActionStep::Sleep {
                            ms: 10,
                            confirm: false,
                        }],
                        dry_run: true,
                        ..ActParams::default()
                    },
                },
            }])),
            Arc::new(RecordingCli::new(0)),
            Arc::new(MockT3::new()),
            paused_desktop,
        );
        let err = paused_engine
            .run_turn("preview", TurnOptions::default(), &stop)
            .await
            .unwrap_err();
        assert!(matches!(err, CopilotError::Cancelled(_)));

        let stopped_desktop = Arc::new(HostRecordingOverlayDesktop {
            calls: Mutex::new(Vec::new()),
            paused_act: false,
            stopped_rpc: true,
        });
        let stopped_engine = CopilotEngine::new(
            cfg.clone(),
            clock.clone(),
            memory.clone(),
            Arc::new(ScriptedLlm::new(vec![LlmTurnResponse {
                thought: None,
                rung: ExecutionRung::BackgroundAx,
                escalate_effort: false,
                action: CopilotAction::DesktopRpc {
                    host: None,
                    method: RpcMethod::Snapshot(SnapshotParams::default()),
                },
            }])),
            Arc::new(RecordingCli::new(0)),
            Arc::new(MockT3::new()),
            stopped_desktop,
        );
        let err = stopped_engine
            .run_turn("snap", TurnOptions::default(), &stop)
            .await
            .unwrap_err();
        assert!(matches!(err, CopilotError::Cancelled(_)));

        // 3. Multi-host overlays clear EVERY host rendered in the turn, AND StartT3Thread with
        //    host=None under `--host pro` persists host="local" so LocalT3Runner/ThreadWatcher match,
        //    AND confirm_cli callback allows destructive command when approved.
        let multi_desktop = Arc::new(HostRecordingOverlayDesktop {
            calls: Mutex::new(Vec::new()),
            paused_act: false,
            stopped_rpc: false,
        });
        let cli = Arc::new(RecordingCli::new(0));
        let multi_engine = CopilotEngine::new(
            cfg,
            clock,
            memory.clone(),
            Arc::new(ScriptedLlm::new(vec![
                LlmTurnResponse {
                    thought: None,
                    rung: ExecutionRung::VisualGuide,
                    escalate_effort: false,
                    action: CopilotAction::GuideOverlay {
                        host: Some("pro".into()),
                        params: OverlayParams {
                            items: vec![OverlayItem {
                                id: Some("o1".into()),
                                target: OverlayTarget::Point { x: 10.0, y: 10.0 },
                                label: Some("Pro".into()),
                                color: None,
                                style: OverlayStyle::Pointer,
                                ttl_ms: None,
                                dismissible: false,
                            }],
                            clear: false,
                        },
                    },
                },
                LlmTurnResponse {
                    thought: None,
                    rung: ExecutionRung::VisualGuide,
                    escalate_effort: false,
                    action: CopilotAction::GuideOverlay {
                        host: Some("air".into()),
                        params: OverlayParams {
                            items: vec![OverlayItem {
                                id: Some("o2".into()),
                                target: OverlayTarget::Point { x: 20.0, y: 20.0 },
                                label: Some("Air".into()),
                                color: None,
                                style: OverlayStyle::Pointer,
                                ttl_ms: None,
                                dismissible: false,
                            }],
                            clear: false,
                        },
                    },
                },
                LlmTurnResponse {
                    thought: None,
                    rung: ExecutionRung::AsyncAgent,
                    escalate_effort: false,
                    action: CopilotAction::StartT3Thread {
                        project: "agent-desktop".into(),
                        prompt: "Run checks".into(),
                        host: None,
                        topic: Some("remote-desktop-local-t3".into()),
                    },
                },
                LlmTurnResponse {
                    thought: None,
                    rung: ExecutionRung::Cli,
                    escalate_effort: false,
                    action: CopilotAction::RunCli {
                        command: "rm -rf /tmp/approved-demo".into(),
                        cwd: None,
                        confirm: true,
                    },
                },
                LlmTurnResponse {
                    thought: None,
                    rung: ExecutionRung::DirectReply,
                    escalate_effort: false,
                    action: CopilotAction::Respond {
                        message: "Done.".into(),
                        keep_overlays: false,
                    },
                },
            ])),
            cli.clone(),
            Arc::new(MockT3::new()),
            multi_desktop.clone(),
        );

        let multi_outcome = multi_engine
            .run_turn(
                "guide pro and air",
                TurnOptions {
                    host: Some("pro".into()),
                    confirm_cli: Some(Arc::new(|cmd| cmd.contains("approved-demo"))),
                    ..TurnOptions::default()
                },
                &stop,
            )
            .await
            .unwrap();
        assert_eq!(multi_outcome.reply, "Done.");
        assert_eq!(
            multi_outcome.tracked_threads_delta[0].host, "local",
            "StartT3Thread with host=None must track local T3 host even when desktop --host is pro"
        );
        assert_eq!(
            cli.commands(),
            vec!["rm -rf /tmp/approved-demo".to_string()]
        );

        let calls = multi_desktop.calls.lock().unwrap().clone();
        // Expect overlay calls on both pro and air, followed by clear overlays on BOTH pro and air!
        let pro_overlays = calls
            .iter()
            .filter(|(h, m)| h == "pro" && m == "overlay")
            .count();
        let air_overlays = calls
            .iter()
            .filter(|(h, m)| h == "air" && m == "overlay")
            .count();
        assert_eq!(pro_overlays, 2, "pro overlay must be rendered and cleared");
        assert_eq!(air_overlays, 2, "air overlay must be rendered and cleared");
    }
}
