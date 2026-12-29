//! Tier 2 `desktop copilot` CLI handlers, [`DesktopTransport`] adapter for
//! [`DesktopClient`], and the native macOS HUD + warm [`AgyStreamSession`] +
//! zero-token [`desktop_copilot::ThreadWatcher`] runtime coordinator.

#[cfg(any(target_os = "macos", test))]
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use anyhow::{Context as _, Result};
#[cfg(any(target_os = "macos", test))]
use desktop_copilot::NewDictationEntry;
use desktop_copilot::{
    AgyStreamSession, CopilotConfig, DEFAULT_HUB_PORT, DesktopCallFuture, DesktopTransport,
    DictationDeliveryStatus, DictationHistoryEntry, DictationHistoryStore, DictationInsertMethod,
    FleetPeerSummary, HostPresence, HubRole, HubStore, HubSyncClient, HubSyncWorker, LlmEffort,
    MAX_EXTRA_ADD_DIRS, MAX_SANDBOX_ALLOW_RULES, McpEnvVar, McpServerSpec, MemoryStore,
    NotificationRequest, ReminderInput, RuntimeIdentity, SandboxMode, StreamTurnEvent,
    StreamTurnOptions, SystemClock, TtsSetupOptions, display_model_name, format_dictated_text,
    format_dictation_preview, format_tool_activity_line, inspect_stt_models,
    inspect_tts_model_cache, inspect_tts_venv, inspect_voice_refs, is_local_stt_compiled,
    load_layered_copilot_config, merge_toml_tables, resolve_copilot_config_paths,
    resolve_local_config_write_path, resolve_shared_config_path, sanitize_notification,
    send_os_notification, setup_and_verify_stt_models, setup_and_verify_tts_with_options,
    split_legacy_copilot_toml, supervise_hub_http, sync_isolated_copilot_settings,
    synthesize_and_test_tts, transcribe_live_mic, transcribe_wav_file, validate_allowlist_dir,
    validate_sandbox_allow_rule, validate_target_host,
};
#[cfg(target_os = "macos")]
use desktop_copilot::{DictationConfig, HubDeliveryEvent, TtsAckMode};
use desktop_proto::{ListWindowsParams, RpcMethod, RpcResult, WindowInfo};
use serde::{Deserialize, Serialize};

use crate::client::DesktopClient;

/// Environment variable overriding the local `0600` Unix control socket for a
/// running Copilot HUD instance (`~/.local/state/agent-desktop/copilot-hud.sock`).
pub const HUD_CONTROL_SOCKET_ENV: &str = "DESKTOP_COPILOT_CONTROL_SOCK";

/// Environment variable propagating the active session's effective [`SandboxMode`]
/// (including CLI `--sandbox-mode` / `--unsafe-skip-permissions` overrides) to the
/// session-scoped `desktop copilot mcp` server.
pub const COPILOT_SANDBOX_MODE_ENV: &str = "DESKTOP_COPILOT_SANDBOX_MODE";

/// Non-zero exit code used when a LaunchAgent-managed Copilot HUD performs a
/// hard self-restart (`EX_TEMPFAIL`), so `KeepAlive.SuccessfulExit = false`
/// respawns the signed `.app` cleanly while explicit `Quit` (exit `0`) stays
/// stopped.
pub const HUD_RESTART_EXIT_CODE: i32 = 75;

/// Default macOS LaunchAgent label for the Copilot HUD.
pub const DEFAULT_COPILOT_LAUNCHD_LABEL: &str = "com.syz.agent-desktop-copilot";

/// Opt-in environment variable enabling quiet native macOS Notification Center
/// banners when a tracked `ThreadWatcher` thread enters a terminal/attention
/// state (`1`, `true`, `yes`, `on`). Disabled by default.
pub const WATCHER_NOTIFY_ON_COMPLETE_ENV: &str = "DESKTOP_COPILOT_NOTIFY_ON_COMPLETE";

#[cfg(any(target_os = "macos", test))]
const DEFAULT_MACOS_NOTIFICATION_SOUND: &str = "Glass";
const MAX_NOTIFICATION_TITLE_CHARS: usize = 120;
const MAX_NOTIFICATION_SUBTITLE_CHARS: usize = 120;
const MAX_NOTIFICATION_BODY_CHARS: usize = 512;
/// Maximum number of episodes accepted by `desktop copilot memory recent --limit`.
pub const MAX_RECENT_EPISODES_LIMIT: usize = 200;
const MAX_RECENT_EPISODE_APP_CHARS: usize = 40;
const MAX_RECENT_EPISODE_SUMMARY_CHARS: usize = 160;
#[cfg(any(target_os = "macos", test))]
const NOTIFY_COMMAND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(5);
#[cfg(any(target_os = "macos", test))]
const NOTIFY_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(25);
#[cfg(target_os = "macos")]
const MAX_CONCURRENT_WATCHER_NOTIFICATIONS: usize = 2;

/// Maximum request/response line length accepted on the local HUD control socket.
#[cfg(unix)]
const MAX_CONTROL_LINE_BYTES: usize = 4096;

impl DesktopTransport for DesktopClient {
    fn call<'a>(&'a self, host: Option<&'a str>, method: RpcMethod) -> DesktopCallFuture<'a> {
        Box::pin(async move { DesktopClient::call(self, host, method).await })
    }
}

/// Optional CLI overrides applied on top of [`CopilotConfig::default`].
#[derive(Debug, Clone, Default)]
pub struct CopilotConfigOverrides {
    pub memory_dir: Option<PathBuf>,
    pub model: Option<String>,
    pub effort: Option<LlmEffort>,
    pub agy_bin: Option<PathBuf>,
    pub sandbox_mode: Option<SandboxMode>,
    pub unsafe_skip_permissions: bool,
}

/// Load layered Copilot TOML config (`copilot.toml` -> `copilot.shared.toml` -> `copilot.local.toml`)
/// if present in one of the standard config locations (including parent `agent-desktop/`
/// for standard `.../agent-desktop/copilot` layouts).
fn load_copilot_toml_if_present(
    memory_dir: Option<&Path>,
) -> Result<Option<(PathBuf, CopilotConfig)>> {
    let Some(loaded) =
        load_layered_copilot_config(memory_dir).map_err(|err| anyhow::anyhow!("{err}"))?
    else {
        return Ok(None);
    };
    let primary = loaded
        .loaded_paths
        .last()
        .cloned()
        .unwrap_or(loaded.local_path);
    Ok(Some((primary, loaded.config)))
}

/// Resolve the target host-local config file to update when persisting a setting
/// (such as `[tts].enabled` toggled from the HUD bar).
///
/// Prefers `copilot.local.toml` whenever split config files exist (or no legacy
/// `copilot.toml` exists) so host-local toggles never clobber synced `copilot.shared.toml`,
/// respecting parent `agent-desktop/` for standard `.../agent-desktop/copilot` layouts.
fn resolve_copilot_toml_write_path(memory_dir: Option<&Path>) -> PathBuf {
    resolve_local_config_write_path(memory_dir)
}

/// Atomically persist `[tts].enabled` in `copilot.toml` (`0600`) without clobbering
/// unrelated settings.
pub fn persist_tts_enabled(memory_dir: Option<&Path>, enabled: bool) -> Result<PathBuf> {
    let path = resolve_copilot_toml_write_path(memory_dir);
    let mut table: toml::Table = if path.is_file() {
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("failed reading {}", path.display()))?;
        toml::from_str(&raw).with_context(|| format!("failed parsing {}", path.display()))?
    } else {
        toml::Table::new()
    };

    let tts_entry = table
        .entry("tts".to_string())
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    if !tts_entry.is_table() {
        *tts_entry = toml::Value::Table(toml::Table::new());
    }
    if let Some(tts_table) = tts_entry.as_table_mut() {
        tts_table.insert("enabled".to_string(), toml::Value::Boolean(enabled));
    }

    let serialized = toml::to_string_pretty(&table).context("failed serializing copilot.toml")?;
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed creating config dir {}", parent.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let tmp_path = path.with_extension(format!("toml.tmp.{}", std::process::id()));
    std::fs::write(&tmp_path, serialized)
        .with_context(|| format!("failed writing {}", tmp_path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp_path, &path).with_context(|| {
        let _ = std::fs::remove_file(&tmp_path);
        format!("failed updating {}", path.display())
    })?;
    Ok(path)
}

/// Operation for mutating Copilot's host-local sandbox allowlist (`copilot.local.toml`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AllowlistMutationOp {
    Add,
    Remove,
}

/// Target entry for mutating Copilot's host-local sandbox allowlist.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AllowlistMutationTarget {
    /// Antigravity `permissions.allow` rule (`sandbox_allow` in `copilot.local.toml`).
    Rule(String),
    /// Extra `--add-dir` directory (`extra_add_dirs` in `copilot.local.toml`).
    Dir(String),
}

/// Outcome of persisting a host-local allowlist change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AllowlistMutationReport {
    pub config_path: PathBuf,
    pub field: &'static str,
    pub entry: String,
    pub changed: bool,
    pub total_entries: usize,
    pub isolated_settings_synced: bool,
}

static LOCAL_TOML_TMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Atomically add or remove a validated `sandbox_allow` rule or `extra_add_dirs` directory in
/// host-local `copilot.local.toml` (`0600`) without touching `copilot.shared.toml`, and
/// optionally refresh Copilot's isolated `antigravity-cli/settings.json`.
pub fn persist_sandbox_allowlist_mutation(
    memory_dir: Option<&Path>,
    op: AllowlistMutationOp,
    target: AllowlistMutationTarget,
    sync_isolated: bool,
) -> Result<AllowlistMutationReport> {
    let (field, normalized, max_len) = match target {
        AllowlistMutationTarget::Rule(raw) => {
            let norm = validate_sandbox_allow_rule(&raw).map_err(|e| anyhow::anyhow!("{e}"))?;
            ("sandbox_allow", norm, MAX_SANDBOX_ALLOW_RULES)
        }
        AllowlistMutationTarget::Dir(raw) => {
            let dir_path = validate_allowlist_dir(&raw).map_err(|e| anyhow::anyhow!("{e}"))?;
            if op == AllowlistMutationOp::Add && !dir_path.is_dir() {
                anyhow::bail!(
                    "directory {} does not exist or is not a directory",
                    dir_path.display()
                );
            }
            let canonical = std::fs::canonicalize(&dir_path).unwrap_or(dir_path);
            let dir_str = canonical.to_str().ok_or_else(|| {
                anyhow::anyhow!("directory path {} is not valid UTF-8", canonical.display())
            })?;
            ("extra_add_dirs", dir_str.to_string(), MAX_EXTRA_ADD_DIRS)
        }
    };

    let path = resolve_copilot_toml_write_path(memory_dir);
    let mut table: toml::Table = if path.is_file() {
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("failed reading {}", path.display()))?;
        toml::from_str(&raw).with_context(|| format!("failed parsing {}", path.display()))?
    } else {
        toml::Table::new()
    };

    let lower_layer_has_field = {
        let paths = resolve_copilot_config_paths(memory_dir);
        let mut lower_paths = Vec::new();
        if let Some(p) = paths.legacy_in_memory_dir {
            lower_paths.push(p);
        }
        lower_paths.push(paths.legacy_path);
        lower_paths.push(paths.shared_path);
        lower_paths.into_iter().any(|p| {
            p != path
                && p.is_file()
                && std::fs::read_to_string(&p)
                    .ok()
                    .and_then(|raw| toml::from_str::<toml::Table>(&raw).ok())
                    .is_some_and(|tbl| tbl.contains_key(field))
        })
    };

    let mut entries: Vec<String> = match table.get(field) {
        Some(toml::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(ToString::to_string))
            .collect(),
        Some(_) => {
            anyhow::bail!("{field} in {} is not a TOML array", path.display());
        }
        None => load_layered_copilot_config(memory_dir)
            .ok()
            .flatten()
            .map(|loaded| {
                if field == "sandbox_allow" {
                    loaded.config.sandbox_allow
                } else {
                    loaded
                        .config
                        .extra_add_dirs
                        .into_iter()
                        .map(|p| p.to_string_lossy().into_owned())
                        .collect()
                }
            })
            .unwrap_or_default(),
    };

    let matches_entry = |existing: &str| -> bool {
        if existing == normalized {
            return true;
        }
        if field == "sandbox_allow" {
            validate_sandbox_allow_rule(existing)
                .ok()
                .is_some_and(|n| n == normalized)
        } else {
            let p = PathBuf::from(existing);
            let canon = std::fs::canonicalize(&p).unwrap_or(p);
            canon.to_str().is_some_and(|s| s == normalized)
        }
    };

    let changed = match op {
        AllowlistMutationOp::Add => {
            if entries.iter().any(|e| matches_entry(e)) {
                false
            } else {
                if entries.len() >= max_len {
                    anyhow::bail!("{field} has reached its maximum limit of {max_len} entries");
                }
                entries.push(normalized.clone());
                true
            }
        }
        AllowlistMutationOp::Remove => {
            let before = entries.len();
            entries.retain(|e| !matches_entry(e));
            entries.len() != before
        }
    };

    let total_entries = entries.len();
    if changed {
        if entries.is_empty() && !lower_layer_has_field {
            table.remove(field);
        } else {
            table.insert(
                field.to_string(),
                toml::Value::Array(entries.into_iter().map(toml::Value::String).collect()),
            );
        }

        let serialized =
            toml::to_string_pretty(&table).context("failed serializing copilot.local.toml")?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("failed creating config dir {}", parent.display()))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt as _;
                std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))
                    .with_context(|| {
                        format!("failed setting 0700 permissions on {}", parent.display())
                    })?;
            }
        }
        let seq = LOCAL_TOML_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = path.with_extension(format!("toml.tmp.{}.{seq}", std::process::id()));
        write_atomic_0600_toml(&tmp_path, serialized.as_bytes())?;
        std::fs::rename(&tmp_path, &path).with_context(|| {
            let _ = std::fs::remove_file(&tmp_path);
            format!("failed updating {}", path.display())
        })?;
    }

    let isolated_settings_synced = if sync_isolated && changed {
        let updated_cfg = load_layered_copilot_config(memory_dir)
            .ok()
            .flatten()
            .map(|l| l.config)
            .unwrap_or_else(|| match memory_dir {
                Some(dir) => CopilotConfig::with_memory_dir(dir),
                None => CopilotConfig::default(),
            });
        sync_isolated_copilot_settings(&updated_cfg)
            .ok()
            .flatten()
            .is_some()
    } else {
        false
    };

    Ok(AllowlistMutationReport {
        config_path: path,
        field,
        entry: normalized,
        changed,
        total_entries,
        isolated_settings_synced,
    })
}

fn write_atomic_0600_toml(tmp_path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write as _;

    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        opts.mode(0o600);
    }
    let mut file = opts
        .open(tmp_path)
        .with_context(|| format!("failed creating 0600 temp file {}", tmp_path.display()))?;
    if let Err(err) = file.write_all(bytes).and_then(|()| file.sync_data()) {
        drop(file);
        let _ = std::fs::remove_file(tmp_path);
        return Err(err).with_context(|| format!("failed writing {}", tmp_path.display()));
    }
    Ok(())
}

/// Handler for `desktop copilot voice setup`: provisions and verifies local
/// OmniVoice 4-bit MLX TTS (including persistent `tts-venv`) and SenseVoice INT8
/// + Silero VAD STT runtimes/models.
#[allow(clippy::too_many_arguments)]
pub fn run_voice_setup(
    cfg: &CopilotConfig,
    skip_model_download: bool,
    check_only: bool,
    force: bool,
    stt_only: bool,
    tts_only: bool,
    models_dir_override: Option<&Path>,
    json_out: bool,
) -> Result<()> {
    if stt_only && tts_only {
        anyhow::bail!("cannot combine `--stt-only` and `--tts-only`");
    }
    if check_only && force {
        anyhow::bail!("cannot combine `--check-only` and `--force`");
    }
    if force && (skip_model_download || stt_only) {
        anyhow::bail!("cannot combine `--force` with `--skip-model-download` or `--stt-only`");
    }

    let tts_report = if !stt_only {
        Some(setup_and_verify_tts_with_options(
            &cfg.tts,
            TtsSetupOptions {
                skip_model_download: skip_model_download || check_only,
                check_only,
                force_venv: force,
            },
            None,
        )?)
    } else {
        None
    };

    let stt_report = if !tts_only {
        let mut stt_cfg = cfg.stt.clone();
        if let Some(dir) = models_dir_override {
            stt_cfg.models_dir = dir.to_path_buf();
        }
        stt_cfg.validate()?;
        if check_only {
            Some(inspect_stt_models(&stt_cfg.models_dir))
        } else {
            Some(setup_and_verify_stt_models(
                &stt_cfg.models_dir,
                skip_model_download,
            )?)
        }
    } else {
        None
    };

    if json_out {
        let payload = serde_json::json!({
            "tts": tts_report,
            "stt": stt_report,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    if let Some(ref report) = tts_report {
        println!("Copilot Voice — Local TTS (OmniVoice 4-bit MLX)");
        println!(
            "  uv:          {} ({})",
            report.uv_bin.display(),
            if report.uv_available { "ok" } else { "missing" }
        );
        println!("  python:      {}", report.python_version);
        println!("  model:       {}", report.model);
        println!(
            "  tts venv:    {} ({}, mode={}{})",
            report.venv_dir.display(),
            if report.venv_ready {
                "ready"
            } else {
                "absent (fallback)"
            },
            report.launch_mode,
            if report.venv_provisioned {
                ", provisioned"
            } else {
                ""
            }
        );
        println!(
            "  model cache: {} ({})",
            report.model_cache.cache_dir.display(),
            if report.model_cache.model_cached {
                if report.model_cache.migrated_from_legacy {
                    "cached, migrated from legacy ~/.cache/huggingface/hub"
                } else {
                    "cached"
                }
            } else if report.model_cache.legacy_cached {
                "legacy cache present (will migrate on setup/start)"
            } else {
                "missing"
            }
        );
        println!("  voice dir:   {}", report.voice_refs.voice_dir.display());
        println!("  voice mode:  {}", report.voice_refs.mode);
        if let Some(ref ready) = report.worker_ready {
            println!(
                "  worker:      verified ({}, {} Hz, refs={:?}, load={}ms)",
                ready.mode, ready.sample_rate, ready.refs_loaded, ready.load_ms
            );
        } else if report.check_only {
            println!("  worker:      skipped (--check-only)");
        } else if report.skipped_model_download {
            println!("  worker:      skipped (--skip-model-download)");
        }
        for warn in &report.voice_refs.warnings {
            println!("  warning:     {warn}");
        }
        if !report.voice_refs.loaded_refs.is_dual_ref() {
            println!();
            println!("  Optional Auto Dual-Ref voice cloning:");
            println!(
                "    Place ~3s `ref-en.wav` and `ref-zh.wav` clips + `voice-refs.json` (0600) in {}",
                report.voice_refs.voice_dir.display()
            );
            println!(
                "    Format: {{\"en\":{{\"file\":\"ref-en.wav\",\"text\":\"...\"}},\"zh\":{{\"file\":\"ref-zh.wav\",\"text\":\"...\"}}}}"
            );
            println!(
                "    When omitted, OmniVoice automatically uses Voice Design fallback (`{}`).",
                cfg.tts.voice_design_instruct
            );
        }
    }

    if let Some(ref report) = stt_report {
        if tts_report.is_some() {
            println!();
        }
        println!("Copilot Voice — Local STT (SenseVoice INT8 + Silero VAD)");
        println!("  compiled:    {}", report.local_stt_compiled);
        println!("  models dir:  {}", report.models_dir.display());
        println!(
            "  sensevoice:  {} ({})",
            report.sensevoice_model_path.display(),
            if report.sensevoice_ready {
                "ok"
            } else {
                "missing"
            }
        );
        println!(
            "  silero vad:  {} ({})",
            report.silero_vad_path.display(),
            if report.silero_vad_ready {
                "ok"
            } else {
                "missing"
            }
        );
        println!(
            "  status:      {}",
            if report.all_ready {
                "ready"
            } else if check_only {
                "incomplete (--check-only)"
            } else if skip_model_download {
                "incomplete (--skip-model-download)"
            } else {
                "incomplete"
            }
        );
        for warn in &report.warnings {
            println!("  warning:     {warn}");
        }
    }
    Ok(())
}

/// Handler for `desktop copilot voice test`: supports local TTS synthesis (`--tts-text`),
/// deterministic WAV STT transcription (`--wav`), or live microphone STT (`--mic`).
#[allow(clippy::too_many_arguments)]
pub fn run_voice_test(
    cfg: &CopilotConfig,
    tts_text: Option<&str>,
    wav_path: Option<&Path>,
    live_mic: bool,
    duration_secs: Option<u64>,
    models_dir_override: Option<&Path>,
    steps_override: Option<u32>,
    no_normalize_digits: bool,
    no_audio: bool,
    out_wav: Option<&Path>,
    json_out: bool,
) -> Result<()> {
    let mode_count =
        usize::from(tts_text.is_some()) + usize::from(wav_path.is_some()) + usize::from(live_mic);
    if mode_count == 0 {
        anyhow::bail!(
            "specify one test mode: `--tts-text \"...\"`, `--wav <PATH>`, or `--mic [--duration <SECS>]`"
        );
    }
    if mode_count > 1 {
        anyhow::bail!("choose only one of `--tts-text`, `--wav`, or `--mic`");
    }

    if let Some(path) = wav_path {
        let mut stt_cfg = cfg.stt.clone();
        if let Some(dir) = models_dir_override {
            stt_cfg.models_dir = dir.to_path_buf();
        }
        stt_cfg.validate()?;
        let report = transcribe_wav_file(&stt_cfg, path, None)?;
        if json_out {
            println!("{}", serde_json::to_string_pretty(&report)?);
            return Ok(());
        }
        let rtf = if report.audio_ms > 0 {
            report.decode_ms as f64 / report.audio_ms as f64
        } else {
            0.0
        };
        println!("SenseVoice STT WAV Test ({})", path.display());
        println!(
            "  load: {}ms · audio: {}ms · decode: {}ms · RTF: {:.3}x · segments: {}",
            report.model_load_ms,
            report.audio_ms,
            report.decode_ms,
            rtf,
            report.segments.len()
        );
        println!("  text:  {}", report.text);
        for (idx, seg) in report.segments.iter().enumerate() {
            println!(
                "  seg #{}: {}ms audio · {}ms decode · \"{}\"",
                idx + 1,
                seg.audio_ms,
                seg.decode_ms,
                seg.text
            );
        }
        return Ok(());
    }

    if live_mic {
        let mut stt_cfg = cfg.stt.clone();
        if let Some(dir) = models_dir_override {
            stt_cfg.models_dir = dir.to_path_buf();
        }
        stt_cfg.validate()?;
        let secs = duration_secs.unwrap_or(5).clamp(1, 60);
        if !json_out {
            eprintln!("Listening on default microphone for {secs}s (speak EN/ZH)...");
        }
        let report = transcribe_live_mic(&stt_cfg, secs as f64)?;
        if json_out {
            println!("{}", serde_json::to_string_pretty(&report)?);
            return Ok(());
        }
        let rtf = if report.audio_ms > 0 {
            report.decode_ms as f64 / report.audio_ms as f64
        } else {
            0.0
        };
        println!("SenseVoice Live Mic Test ({secs}s)");
        println!(
            "  load: {}ms · audio: {}ms · decode: {}ms · RTF: {:.3}x · segments: {}",
            report.model_load_ms,
            report.audio_ms,
            report.decode_ms,
            rtf,
            report.segments.len()
        );
        println!("  text:  {}", report.text);
        return Ok(());
    }

    let text = tts_text.expect("checked above");
    let mut tts_cfg = cfg.tts.clone();
    if let Some(steps) = steps_override {
        tts_cfg.steps = steps;
    }
    if no_normalize_digits {
        tts_cfg.normalize_digits = false;
    }
    tts_cfg.validate()?;

    let report = synthesize_and_test_tts(&tts_cfg, text, !no_audio, out_wav, None)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }
    println!(
        "OmniVoice TTS Test ({}, steps={}, mode={}, refs={:?})",
        report.model, report.steps, report.worker_mode, report.refs_loaded
    );
    println!(
        "  worker load: {}ms · TTFA: {}ms · total: {}ms · audio: {}ms · RTF: {:.2}x",
        report.worker_load_ms,
        report.ttfa_ms,
        report.total_ms,
        report.audio_duration_ms,
        report.overall_rtf
    );
    for clause in &report.clauses {
        println!(
            "  clause #{}: [{} -> {}] {}ms (RTF {:.2}x) \"{}\"",
            clause.index + 1,
            clause.language.as_code(),
            clause.route,
            clause.gen_ms,
            clause.rtf,
            clause.normalized_text
        );
    }
    if let Some(ref wav) = report.saved_wav {
        println!("  saved wav:   {}", wav.display());
    }
    if report.played_audio {
        println!("  playback:    played via CoreAudio");
    } else {
        println!("  playback:    skipped");
    }
    Ok(())
}

/// Build the read-only JSON payload reported by `desktop copilot voice status`.
#[must_use]
pub fn build_voice_status_payload(cfg: &CopilotConfig) -> serde_json::Value {
    let refs = inspect_voice_refs(&cfg.tts.voice_dir);
    let tts_venv = inspect_tts_venv(&cfg.tts.effective_venv_dir());
    let tts_model_cache =
        inspect_tts_model_cache(&cfg.tts.model, &cfg.tts.effective_hf_cache_dir());
    let stt_models = inspect_stt_models(&cfg.stt.models_dir);
    serde_json::json!({
        "tts": cfg.tts,
        "tts_venv": tts_venv,
        "tts_model_cache": tts_model_cache,
        "voice_refs": refs,
        "stt": cfg.stt,
        "dictation": cfg.dictation,
        "stt_models": stt_models,
        "local_stt_compiled": is_local_stt_compiled(),
    })
}

/// Handler for `desktop copilot voice status`: read-only summary of TTS & STT config and models.
pub fn run_voice_status(cfg: &CopilotConfig, json_out: bool) -> Result<()> {
    if json_out {
        let payload = build_voice_status_payload(cfg);
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }
    let refs = inspect_voice_refs(&cfg.tts.voice_dir);
    let tts_venv = inspect_tts_venv(&cfg.tts.effective_venv_dir());
    let tts_model_cache =
        inspect_tts_model_cache(&cfg.tts.model, &cfg.tts.effective_hf_cache_dir());
    let stt_models = inspect_stt_models(&cfg.stt.models_dir);
    println!("Copilot Voice Status — TTS (OmniVoice 4-bit MLX)");
    println!("  enabled:            {}", cfg.tts.enabled);
    println!("  spoken_mode:        {:?}", cfg.tts.spoken_mode);
    println!("  max_fallback_chars: {}", cfg.tts.max_fallback_chars);
    println!("  model:              {}", cfg.tts.model);
    println!("  steps:              {}", cfg.tts.steps);
    println!("  normalize_digits:   {}", cfg.tts.normalize_digits);
    println!("  idle_unload_secs:   {}", cfg.tts.idle_unload_secs);
    println!("  uv_bin:             {}", cfg.tts.uv_bin.display());
    println!("  venv_dir:           {}", tts_venv.venv_dir.display());
    println!(
        "  venv_ready:         {} ({})",
        tts_venv.venv_ready, tts_venv.launch_mode
    );
    println!(
        "  model_cache_dir:    {}",
        tts_model_cache.cache_dir.display()
    );
    println!(
        "  model_cached:       {}{}",
        tts_model_cache.model_cached,
        if !tts_model_cache.model_cached && tts_model_cache.legacy_cached {
            " (legacy cache present)"
        } else {
            ""
        }
    );
    println!("  voice_dir:          {}", refs.voice_dir.display());
    println!("  voice_mode:         {}", refs.mode);
    for warn in &refs.warnings {
        println!("  warning:            {warn}");
    }
    println!();
    println!("Copilot Voice Status — STT (SenseVoice INT8 + Silero VAD)");
    println!("  enabled:            {}", cfg.stt.enabled);
    println!("  local_stt_compiled: {}", stt_models.local_stt_compiled);
    println!(
        "  hotkey:             {}",
        cfg.stt.hotkey.as_deref().unwrap_or("(disabled)")
    );
    println!("  mode:               {:?}", cfg.stt.mode);
    println!("  auto_submit:        {}", cfg.stt.auto_submit);
    println!("  filter_fillers:     {}", cfg.stt.filter_filler_utterances);
    println!("  threads:            {}", cfg.stt.threads);
    println!("  min_silence_ms:     {}", cfg.stt.min_silence_ms);
    println!("  pause_grace_ms:     {}", cfg.stt.pause_grace_ms);
    println!("  preroll_ms:         {}", cfg.stt.preroll_ms);
    println!("  idle_unload_secs:   {}", cfg.stt.idle_unload_secs);
    println!("  models_dir:         {}", stt_models.models_dir.display());
    println!("  models_ready:       {}", stt_models.all_ready);
    for warn in &stt_models.warnings {
        println!("  warning:            {warn}");
    }
    println!();
    println!("Standalone System-Wide Dictation ([dictation])");
    println!("  enabled:            {}", cfg.dictation.enabled);
    println!(
        "  hotkey:             {}",
        cfg.dictation.hotkey.as_deref().unwrap_or("(disabled)")
    );
    println!("  mode:               {:?}", cfg.dictation.mode);
    println!("  insert_method:      {:?}", cfg.dictation.insert_method);
    println!("  restore_clipboard:  {}", cfg.dictation.restore_clipboard);
    println!("  paste_settle_ms:    {}", cfg.dictation.paste_settle_ms);
    println!("  trailing_space:     {}", cfg.dictation.trailing_space);
    println!(
        "  history_max:        {}",
        cfg.dictation.history_max_entries
    );
    println!(
        "  history_retention:  {}d",
        cfg.dictation.history_retention_days
    );
    Ok(())
}

/// Format a compact menu-bar label for a persisted standalone dictation entry.
#[must_use]
pub fn format_dictation_menu_label(entry: &DictationHistoryEntry) -> String {
    let preview = format_dictation_preview(&entry.text, 52);
    let prefix = match entry.delivery {
        DictationDeliveryStatus::Inserted => "",
        DictationDeliveryStatus::KeptOnClipboard => "[clipboard] ",
        DictationDeliveryStatus::Failed => "[failed] ",
    };
    match entry.app.as_deref().filter(|a| !a.trim().is_empty()) {
        Some(app) => format!("{prefix}{app} · {preview}"),
        None => format!("{prefix}{preview}"),
    }
}

#[cfg(target_os = "macos")]
fn sync_hud_dictation_history(hud: &desktop_macos::HudHandle, store: &DictationHistoryStore) {
    match store.list(10, None) {
        Ok(entries) => {
            let items = entries
                .iter()
                .map(|entry| desktop_macos::HudDictationHistoryItem {
                    id: entry.id,
                    label: format_dictation_menu_label(entry),
                    text: entry.text.clone(),
                })
                .collect();
            hud.set_dictation_history(items);
        }
        Err(err) => {
            tracing::warn!(
                path = %store.path().display(),
                error = %err,
                "failed refreshing HUD Recent Dictations menu"
            );
        }
    }
}

fn write_text_to_system_clipboard(text: &str) -> Result<()> {
    #[cfg(target_os = "macos")]
    {
        desktop_macos::set_clipboard(text)
            .map_err(|err| anyhow::anyhow!("failed writing to macOS clipboard: {err}"))
    }
    #[cfg(not(target_os = "macos"))]
    {
        use std::io::Write as _;
        use std::process::{Command, Stdio};

        let candidates: &[(&str, &[&str])] = &[
            ("wl-copy", &[]),
            ("xclip", &["-selection", "clipboard"]),
            ("xsel", &["--clipboard", "--input"]),
        ];
        for (bin, args) in candidates {
            let Ok(mut child) = Command::new(bin)
                .args(*args)
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
            else {
                continue;
            };
            if let Some(mut stdin) = child.stdin.take() {
                let _ = stdin.write_all(text.as_bytes());
            }
            if child.wait().is_ok_and(|s| s.success()) {
                return Ok(());
            }
        }
        anyhow::bail!(
            "no system clipboard utility (`wl-copy`, `xclip`, or `xsel`) available; re-run with `--stdout`"
        )
    }
}

/// Standalone CLI handler for `desktop dictate`: inspect dictation config/readiness (`--status`)
/// or record one local speech utterance via SenseVoice + Silero VAD and insert it directly at the
/// focused cursor (without opening or sending anything to Copilot HUD), with persistent history
/// and unfocused clipboard fallback so speech is never silently lost.
#[allow(clippy::too_many_arguments)]
pub async fn run_dictate(
    cfg: &CopilotConfig,
    status_only: bool,
    dry_run: bool,
    duration_secs: Option<u64>,
    method_override: Option<DictationInsertMethod>,
    no_restore_clipboard: bool,
    trailing_space_override: Option<bool>,
    models_dir_override: Option<&Path>,
    history_path_override: Option<&Path>,
    json_out: bool,
) -> Result<()> {
    let mut stt_cfg = cfg.stt.clone();
    if let Some(dir) = models_dir_override {
        stt_cfg.models_dir = dir.to_path_buf();
    }
    stt_cfg.validate()?;

    let mut dict_cfg = cfg.dictation.clone();
    if let Some(m) = method_override {
        dict_cfg.insert_method = m;
    }
    if no_restore_clipboard {
        dict_cfg.restore_clipboard = false;
    }
    if let Some(ts) = trailing_space_override {
        dict_cfg.trailing_space = ts;
    }
    dict_cfg.validate()?;

    let history_store = DictationHistoryStore::from_config(&dict_cfg, history_path_override);

    if status_only {
        let stt_models = inspect_stt_models(&stt_cfg.models_dir);
        let history_entries = history_store.count().unwrap_or(0);
        let payload = serde_json::json!({
            "dictation": dict_cfg,
            "history_path": history_store.path(),
            "history_entries": history_entries,
            "stt_models": stt_models,
            "local_stt_compiled": is_local_stt_compiled(),
        });
        if json_out {
            println!("{}", serde_json::to_string_pretty(&payload)?);
            return Ok(());
        }
        println!("Standalone System-Wide Dictation");
        println!("  enabled:            {}", dict_cfg.enabled);
        println!(
            "  hotkey:             {}",
            dict_cfg.hotkey.as_deref().unwrap_or("(disabled)")
        );
        println!("  mode:               {:?}", dict_cfg.mode);
        println!("  insert_method:      {:?}", dict_cfg.insert_method);
        println!("  restore_clipboard:  {}", dict_cfg.restore_clipboard);
        println!("  paste_settle_ms:    {}", dict_cfg.paste_settle_ms);
        println!("  trailing_space:     {}", dict_cfg.trailing_space);
        println!("  history_path:       {}", history_store.path().display());
        println!(
            "  history_entries:    {} (max {}, retention {}d)",
            history_entries, dict_cfg.history_max_entries, dict_cfg.history_retention_days
        );
        println!("  local_stt_compiled: {}", stt_models.local_stt_compiled);
        println!("  models_dir:         {}", stt_models.models_dir.display());
        println!("  models_ready:       {}", stt_models.all_ready);
        for warn in &stt_models.warnings {
            println!("  warning:            {warn}");
        }
        return Ok(());
    }

    #[cfg(not(target_os = "macos"))]
    if !dry_run {
        anyhow::bail!(
            "direct cursor insertion via `desktop dictate` is currently macOS-only (re-run with `--dry-run` to print recognized text)"
        );
    }

    let secs = duration_secs.unwrap_or(5).clamp(1, 60);
    if !json_out {
        eprintln!(
            "Dictating from default microphone for {secs}s (speak EN/ZH; press Ctrl-C to abort)..."
        );
    }
    let report = transcribe_live_mic(&stt_cfg, secs as f64)?;
    let formatted = format_dictated_text(&report.text, dict_cfg.trailing_space);

    struct CliDictationDelivery {
        delivery: Option<DictationDeliveryStatus>,
        insert_detail: Option<String>,
        on_clipboard: bool,
        target_app: Option<String>,
        target_window: Option<String>,
        history_id: Option<u64>,
        insert_error: Option<String>,
    }

    let delivered = if !dry_run && let Some(text) = formatted.as_deref() {
        #[cfg(target_os = "macos")]
        {
            let outcome = desktop_macos::insert_dictated_text_at_cursor(
                text,
                to_macos_insert_method(&dict_cfg),
            );
            let status = match outcome.kind {
                desktop_macos::DictationInsertOutcomeKind::Inserted => {
                    DictationDeliveryStatus::Inserted
                }
                desktop_macos::DictationInsertOutcomeKind::KeptOnClipboard => {
                    DictationDeliveryStatus::KeptOnClipboard
                }
                desktop_macos::DictationInsertOutcomeKind::Failed => {
                    DictationDeliveryStatus::Failed
                }
            };
            let target_app = outcome.target.app_name.clone();
            let target_window = outcome.target.window_title.clone();
            let on_clipboard = outcome.on_clipboard;
            let insert_detail = Some(outcome.detail.clone());
            let insert_error = outcome.error.clone();

            let history_id = match history_store.record(NewDictationEntry {
                text: text.to_string(),
                app: outcome.target.app_name,
                bundle_id: outcome.target.bundle_id,
                window_title: outcome.target.window_title,
                delivery: status,
                insert_method: Some(dict_cfg.insert_method),
                detail: Some(outcome.detail),
            }) {
                Ok(Some(saved)) => {
                    #[cfg(unix)]
                    let _ = send_hud_control(
                        &default_hud_control_socket_path(),
                        HudControlAction::DictationHistoryChanged,
                    )
                    .await;
                    Some(saved.id)
                }
                Ok(None) => None,
                Err(err) => {
                    tracing::warn!(error = %err, "failed persisting CLI dictation history entry");
                    None
                }
            };
            CliDictationDelivery {
                delivery: Some(status),
                insert_detail,
                on_clipboard,
                target_app,
                target_window,
                history_id,
                insert_error,
            }
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = text;
            anyhow::bail!(
                "direct cursor insertion via `desktop dictate` is currently macOS-only (re-run with `--dry-run` to print recognized text)"
            );
        }
    } else {
        CliDictationDelivery {
            delivery: None,
            insert_detail: None,
            on_clipboard: false,
            target_app: None,
            target_window: None,
            history_id: None,
            insert_error: None,
        }
    };
    let CliDictationDelivery {
        delivery,
        insert_detail,
        on_clipboard,
        target_app,
        target_window,
        history_id,
        insert_error,
    } = delivered;

    if json_out {
        let payload = serde_json::json!({
            "text": formatted.as_deref().unwrap_or(""),
            "inserted": delivery == Some(DictationDeliveryStatus::Inserted),
            "delivery": delivery,
            "on_clipboard": on_clipboard,
            "insert_detail": insert_detail,
            "error": insert_error,
            "app": target_app,
            "window_title": target_window,
            "history_id": history_id,
            "dry_run": dry_run,
            "audio_ms": report.audio_ms,
            "decode_ms": report.decode_ms,
            "model_load_ms": report.model_load_ms,
            "segments": report.segments.len(),
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        if let Some(err) = insert_error {
            anyhow::bail!("failed inserting dictated text: {err}");
        }
        return Ok(());
    }

    match (formatted.as_deref(), delivery) {
        (None, _) => println!("No speech detected."),
        (Some(text), None) => println!("{text}"),
        (Some(text), Some(DictationDeliveryStatus::Inserted)) => {
            let detail = insert_detail.as_deref().unwrap_or("inserted");
            let id_note = history_id.map_or(String::new(), |id| format!("; saved #{id}"));
            println!(
                "Dictated ({detail}, {}ms decode{id_note}): {text}",
                report.decode_ms
            );
        }
        (Some(text), Some(DictationDeliveryStatus::KeptOnClipboard)) => {
            let id_note = history_id.map_or(String::new(), |id| format!("; saved #{id}"));
            println!(
                "No text input focused — copied to clipboard (press Cmd+V to paste{id_note}): {text}"
            );
        }
        (Some(_), Some(DictationDeliveryStatus::Failed)) => {
            let err = insert_error.as_deref().unwrap_or("unknown insert error");
            let recovery = match (on_clipboard, history_id) {
                (true, Some(id)) => format!("copied to clipboard & saved #{id}"),
                (true, None) => "copied to clipboard".to_string(),
                (false, Some(id)) => format!("saved #{id} (`desktop dictate copy {id}`)"),
                (false, None) => "not persisted".to_string(),
            };
            anyhow::bail!("failed inserting dictated text ({recovery}): {err}");
        }
    }
    Ok(())
}

/// CLI handler for `desktop dictate history`: list recent persisted standalone dictations
/// (newest first), optionally filtered by substring search.
pub fn run_dictate_history(
    cfg: &CopilotConfig,
    history_path_override: Option<&Path>,
    limit: usize,
    search: Option<&str>,
    full: bool,
    json_out: bool,
) -> Result<()> {
    let store = DictationHistoryStore::from_config(&cfg.dictation, history_path_override);
    let entries = store.list(limit, search)?;
    if json_out {
        let payload = serde_json::json!({
            "history_path": store.path(),
            "count": entries.len(),
            "entries": entries,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }
    if entries.is_empty() {
        if let Some(q) = search.filter(|s| !s.trim().is_empty()) {
            println!("No dictation history entries matching {q:?}.");
        } else {
            println!("No dictation history recorded yet.");
        }
        return Ok(());
    }
    for entry in &entries {
        let local_ts = entry
            .timestamp
            .with_timezone(&chrono::Local)
            .format("%Y-%m-%d %H:%M:%S");
        let target = match (entry.app.as_deref(), entry.window_title.as_deref()) {
            (Some(app), Some(win)) => format!("{app} ({})", format_dictation_preview(win, 32)),
            (Some(app), None) => app.to_string(),
            (None, Some(win)) => format_dictation_preview(win, 32),
            (None, None) => "-".to_string(),
        };
        if full {
            println!(
                "#{}  {}  [{}]  {}",
                entry.id, local_ts, entry.delivery, target
            );
            println!("  {}", entry.text);
        } else {
            let preview = format_dictation_preview(&entry.text, 96);
            println!(
                "#{}  {}  [{}]  {}  {}",
                entry.id, local_ts, entry.delivery, target, preview
            );
        }
    }
    Ok(())
}

/// CLI handler for `desktop dictate copy [ID]`: copy the newest (or specified) dictation entry
/// to the system clipboard, or print raw text with `--stdout`.
pub fn run_dictate_copy(
    cfg: &CopilotConfig,
    history_path_override: Option<&Path>,
    id: Option<u64>,
    stdout_only: bool,
    json_out: bool,
) -> Result<()> {
    let store = DictationHistoryStore::from_config(&cfg.dictation, history_path_override);
    let entry = match id {
        Some(target_id) => store.get(target_id)?.ok_or_else(|| {
            anyhow::anyhow!(
                "dictation entry #{target_id} not found (run `desktop dictate history` to list available entries)"
            )
        })?,
        None => store.latest()?.ok_or_else(|| {
            anyhow::anyhow!("no dictation history recorded yet")
        })?,
    };

    if !stdout_only {
        write_text_to_system_clipboard(&entry.text)?;
    }

    if json_out {
        let payload = serde_json::json!({
            "entry": entry,
            "copied_to_clipboard": !stdout_only,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    if stdout_only {
        println!("{}", entry.text);
    } else {
        println!(
            "Copied dictation #{} ({} chars) to clipboard: {}",
            entry.id,
            entry.text.chars().count(),
            format_dictation_preview(&entry.text, 80)
        );
    }
    Ok(())
}

/// CLI handler for `desktop dictate clear`: remove all persisted standalone dictation entries.
pub async fn run_dictate_clear(
    cfg: &CopilotConfig,
    history_path_override: Option<&Path>,
    json_out: bool,
) -> Result<()> {
    #[cfg(unix)]
    let default_sock = default_hud_control_socket_path();
    #[cfg(unix)]
    let sock = Some(default_sock.as_path());
    #[cfg(not(unix))]
    let sock: Option<&Path> = None;
    run_dictate_clear_with_socket(cfg, history_path_override, sock, json_out).await
}

async fn run_dictate_clear_with_socket(
    cfg: &CopilotConfig,
    history_path_override: Option<&Path>,
    control_sock_path: Option<&Path>,
    json_out: bool,
) -> Result<()> {
    let store = DictationHistoryStore::from_config(&cfg.dictation, history_path_override);
    let cleared = store.clear()?;
    #[cfg(unix)]
    let hud_notified = match control_sock_path {
        Some(sock) => send_hud_control(sock, HudControlAction::DictationHistoryChanged)
            .await
            .is_ok_and(|r| r.ok),
        None => false,
    };
    #[cfg(not(unix))]
    let hud_notified = {
        let _ = control_sock_path;
        false
    };

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "history_path": store.path(),
                "cleared": cleared,
                "hud_notified": hud_notified,
            }))?
        );
        return Ok(());
    }
    println!(
        "Cleared {cleared} dictation history entr{}.",
        if cleared == 1 { "y" } else { "ies" }
    );
    Ok(())
}

/// CLI handler for `desktop copilot voice stop`: immediately silence active TTS playback
/// on the running Copilot HUD without muting `tts.enabled` or interrupting the session.
#[cfg(unix)]
pub async fn run_voice_stop(json_out: bool) -> Result<()> {
    let sock_path = default_hud_control_socket_path();
    let resp = send_hud_control(&sock_path, HudControlAction::StopSpeaking).await?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&resp)?);
    } else {
        println!("{}", resp.message);
    }
    if !resp.ok {
        anyhow::bail!("{}", resp.message);
    }
    Ok(())
}

/// Non-Unix fallback for `desktop copilot voice stop`.
#[cfg(not(unix))]
pub async fn run_voice_stop(_json_out: bool) -> Result<()> {
    anyhow::bail!(
        "`desktop copilot voice stop` requires Unix domain sockets and is macOS/Unix-only"
    )
}

/// Build and validate a [`CopilotConfig`], loading optional `copilot.toml`
/// settings and applying explicit CLI overrides on top.
pub fn build_copilot_config(overrides: CopilotConfigOverrides) -> Result<CopilotConfig> {
    let mut cfg = match load_copilot_toml_if_present(overrides.memory_dir.as_deref())? {
        Some((_, loaded)) => loaded,
        None => match &overrides.memory_dir {
            Some(dir) => CopilotConfig::with_memory_dir(dir),
            None => CopilotConfig::default(),
        },
    };
    if let Some(dir) = overrides.memory_dir {
        cfg.profile_path = dir.join("profile.md");
        cfg.playbooks_dir = dir.join("playbooks");
        cfg.desk_state_path = dir.join("desk_state.json");
        cfg.history_db_path = dir.join("history.db");
        cfg.memory_dir = dir;
    }
    if let Some(model) = overrides.model {
        cfg.model = model;
    }
    if let Some(effort) = overrides.effort {
        cfg.default_effort = effort;
    }
    if let Some(agy_bin) = overrides.agy_bin {
        cfg.agy_bin = agy_bin;
    }
    if let Some(mode) = overrides.sandbox_mode {
        if overrides.unsafe_skip_permissions && !mode.is_bypass() {
            anyhow::bail!(
                "cannot combine `--sandbox-mode {mode}` with `--unsafe-skip-permissions`"
            );
        }
        cfg.sandbox_mode = mode;
        cfg.unsafe_skip_permissions = mode.is_bypass();
    } else if overrides.unsafe_skip_permissions {
        cfg.sandbox_mode = SandboxMode::Bypass;
        cfg.unsafe_skip_permissions = true;
    }
    cfg.validate()?;
    Ok(cfg)
}

/// Resolve the local `0600` Unix control socket path for the running Copilot HUD
/// (`~/.local/state/agent-desktop/copilot-hud.sock` unless overridden via
/// `DESKTOP_COPILOT_CONTROL_SOCK`).
#[must_use]
pub fn default_hud_control_socket_path() -> PathBuf {
    if let Ok(custom) = std::env::var(HUD_CONTROL_SOCKET_ENV)
        && !custom.trim().is_empty()
    {
        return PathBuf::from(custom.trim());
    }
    dirs::home_dir()
        .unwrap_or_else(|| PathBuf::from("/tmp"))
        .join(".local")
        .join("state")
        .join("agent-desktop")
        .join("copilot-hud.sock")
}

/// Control command accepted over the local `0600` Copilot HUD control socket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HudControlAction {
    /// Soft-reload the warm `agy acp` session, MCP servers, `copilot.toml`, and `profile.md`
    /// while preserving `DeskState.active_threads` (defers until current turn finishes if busy).
    Reload,
    /// Hard self-restart the Copilot HUD process cleanly (defers until current turn finishes if busy).
    Restart,
    /// Lightweight liveness probe returning the running HUD's PID.
    Ping,
    /// Trigger a non-blocking native OS notification + HUD unread badge/optional toast.
    Notify,
    /// Wake the HUD daemon's `ReminderScheduler` after reminders were added or cancelled.
    RemindersChanged,
    /// Wake the HUD daemon's `ThreadWatcher` and refresh tracked-thread counts.
    ThreadsChanged,
    /// Immediately silence active TTS playback (`barge_in`) without muting `tts.enabled`
    /// or interrupting the Copilot session.
    StopSpeaking,
    /// Refresh the HUD menu-bar "Recent Dictations" recovery submenu from `dictation-history.jsonl`.
    DictationHistoryChanged,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HudControlRequest {
    pub action: HudControlAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notification: Option<NotificationRequest>,
}

impl HudControlRequest {
    #[must_use]
    pub const fn simple(action: HudControlAction) -> Self {
        Self {
            action,
            notification: None,
        }
    }

    #[must_use]
    pub const fn notify(notification: NotificationRequest) -> Self {
        Self {
            action: HudControlAction::Notify,
            notification: Some(notification),
        }
    }
}

/// Build the session-scoped ACP `mcpServers` specification for the built-in
/// `desktop copilot mcp` stdio server so Copilot's `agy acp` session gets
/// auto-allowed `notify`, `reminder`, `history_search`, `threads`, `fleet_status`,
/// `allowlist`, and sandbox-free `host_*` cockpit session tools without touching
/// global `mcp_config.json` or bloating `desktop mcp`.
#[must_use]
pub fn build_copilot_mcp_server_spec(
    cfg: &CopilotConfig,
    control_sock: &Path,
) -> Option<McpServerSpec> {
    let exe = std::env::current_exe().ok()?;
    let command = exe.to_str()?.to_string();
    let mem_dir = cfg.memory_dir.to_str()?.to_string();
    let sock_str = control_sock.to_str()?.to_string();
    Some(McpServerSpec {
        name: "copilot".to_string(),
        command,
        args: vec![
            "copilot".to_string(),
            "mcp".to_string(),
            "--memory-dir".to_string(),
            mem_dir,
        ],
        env: vec![
            McpEnvVar {
                name: HUD_CONTROL_SOCKET_ENV.to_string(),
                value: sock_str,
            },
            McpEnvVar {
                name: COPILOT_SANDBOX_MODE_ENV.to_string(),
                value: cfg.effective_sandbox_mode().as_str().to_string(),
            },
        ],
    })
}

/// JSON response returned by the local Copilot HUD control socket.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HudControlResponse {
    pub ok: bool,
    pub action: HudControlAction,
    pub deferred: bool,
    pub pid: u32,
    pub message: String,
}

#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingControlAction {
    SoftReload,
    RestartHud,
}

#[cfg(any(target_os = "macos", test))]
impl PendingControlAction {
    /// Merge an incoming deferred control action with any already-queued action;
    /// a hard restart supersedes a soft reload.
    const fn merge(existing: Option<Self>, incoming: Self) -> Self {
        match (existing, incoming) {
            (Some(Self::RestartHud), _) | (_, Self::RestartHud) => Self::RestartHud,
            _ => Self::SoftReload,
        }
    }
}

/// Strategy used when the Copilot HUD performs a hard self-restart.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
enum HudRestartStrategy {
    /// Under launchd (`KeepAlive.SuccessfulExit = false`): exit with a non-zero
    /// code so launchd cleanly respawns the signed `.app` binary.
    LaunchdExitCode(i32),
    /// Outside launchd (manual terminal launch): replace the current process
    /// image via `exec` after AppKit teardown.
    ExecSelf {
        program: PathBuf,
        args: Vec<OsString>,
        fallback_exit_code: i32,
    },
}

#[cfg(any(target_os = "macos", test))]
fn is_managed_by_copilot_launchd(
    xpc_service_name: Option<&str>,
    custom_label: Option<&str>,
) -> bool {
    let Some(svc) = xpc_service_name
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != "0")
    else {
        return false;
    };
    if let Some(label) = custom_label.map(str::trim).filter(|s| !s.is_empty())
        && svc.eq_ignore_ascii_case(label)
    {
        return true;
    }
    svc.eq_ignore_ascii_case(DEFAULT_COPILOT_LAUNCHD_LABEL)
        || svc.to_ascii_lowercase().ends_with(".agent-desktop-copilot")
}

#[cfg(any(target_os = "macos", test))]
fn resolve_hud_restart_strategy(
    xpc_service_name: Option<&str>,
    custom_label: Option<&str>,
    current_exe: Option<PathBuf>,
    argv: &[OsString],
) -> HudRestartStrategy {
    if is_managed_by_copilot_launchd(xpc_service_name, custom_label) {
        return HudRestartStrategy::LaunchdExitCode(HUD_RESTART_EXIT_CODE);
    }
    let program = current_exe
        .filter(|p| !p.as_os_str().is_empty())
        .or_else(|| argv.first().filter(|a| !a.is_empty()).map(PathBuf::from));
    match program {
        Some(program) => HudRestartStrategy::ExecSelf {
            program,
            args: argv.iter().skip(1).cloned().collect(),
            fallback_exit_code: HUD_RESTART_EXIT_CODE,
        },
        None => HudRestartStrategy::LaunchdExitCode(HUD_RESTART_EXIT_CODE),
    }
}

#[cfg(all(unix, any(target_os = "macos", test)))]
struct HudControlCommand {
    request: HudControlRequest,
    reply_tx: tokio::sync::oneshot::Sender<HudControlResponse>,
    /// Resolves once the server connection task has written and flushed the
    /// JSON response line to the client socket.
    flushed_rx: tokio::sync::oneshot::Receiver<()>,
}

/// RAII owner for the local `0600` Copilot HUD control socket.
///
/// Tracks `(dev, ino)` so dropping the server only removes the socket file we
/// created and never unlinks a replacement HUD's newly bound socket.
#[cfg(all(unix, any(target_os = "macos", test)))]
struct HudControlServer {
    path: PathBuf,
    inode_id: Option<(u64, u64)>,
    accept_task: tokio::task::JoinHandle<()>,
}

#[cfg(all(unix, any(target_os = "macos", test)))]
impl HudControlServer {
    fn bind(
        path: PathBuf,
    ) -> Result<(
        Self,
        tokio::sync::mpsc::UnboundedReceiver<HudControlCommand>,
    )> {
        use std::os::unix::fs::{FileTypeExt as _, MetadataExt as _, PermissionsExt as _};
        use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};

        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!(
                    "failed creating HUD control socket directory {}",
                    parent.display()
                )
            })?;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }

        if let Ok(existing_meta) = std::fs::symlink_metadata(&path) {
            if !existing_meta.file_type().is_socket() {
                anyhow::bail!(
                    "refusing to overwrite non-socket path {} for Copilot HUD control socket",
                    path.display()
                );
            }
            // Probe existing Unix socket: if an active HUD is listening, refuse
            // to clobber it; if stale (`ConnectionRefused`), remove it cleanly.
            match std::os::unix::net::UnixStream::connect(&path) {
                Ok(_) => {
                    anyhow::bail!(
                        "another Copilot HUD control listener is already active at {}",
                        path.display()
                    );
                }
                Err(_) => {
                    let _ = std::fs::remove_file(&path);
                }
            }
        }

        let listener = tokio::net::UnixListener::bind(&path).with_context(|| {
            format!(
                "failed binding Copilot HUD control socket at {}",
                path.display()
            )
        })?;
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).with_context(
            || {
                format!(
                    "failed setting 0600 permissions on HUD control socket {}",
                    path.display()
                )
            },
        )?;

        let meta = std::fs::metadata(&path).ok();
        let inode_id = meta.as_ref().map(|m| (m.dev(), m.ino()));
        let owner_uid = meta.as_ref().map(|m| m.uid());

        let (cmd_tx, cmd_rx) = tokio::sync::mpsc::unbounded_channel();
        let accept_task = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                if let Some(expected_uid) = owner_uid
                    && !stream
                        .peer_cred()
                        .ok()
                        .is_some_and(|cred| cred.uid() == expected_uid)
                {
                    tracing::warn!("rejected HUD control socket connection from non-owner UID");
                    continue;
                }
                let tx = cmd_tx.clone();
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = BufReader::new(read_half);
                    let mut line = String::new();
                    let read_res = tokio::time::timeout(
                        std::time::Duration::from_secs(2),
                        reader.read_line(&mut line),
                    )
                    .await;
                    let Ok(Ok(n)) = read_res else {
                        return;
                    };
                    if n == 0 || n > MAX_CONTROL_LINE_BYTES {
                        return;
                    }
                    let (resp, flushed_tx) =
                        match serde_json::from_str::<HudControlRequest>(line.trim()) {
                            Ok(req) => {
                                let req_action = req.action;
                                let (reply_tx, reply_rx) = tokio::sync::oneshot::channel();
                                let (flushed_tx, flushed_rx) = tokio::sync::oneshot::channel();
                                if tx
                                    .send(HudControlCommand {
                                        request: req,
                                        reply_tx,
                                        flushed_rx,
                                    })
                                    .is_err()
                                {
                                    (
                                        HudControlResponse {
                                            ok: false,
                                            action: req_action,
                                            deferred: false,
                                            pid: std::process::id(),
                                            message: "Copilot HUD is shutting down.".to_string(),
                                        },
                                        None,
                                    )
                                } else {
                                    let resp = tokio::time::timeout(
                                        std::time::Duration::from_secs(10),
                                        reply_rx,
                                    )
                                    .await
                                    .ok()
                                    .and_then(std::result::Result::ok)
                                    .unwrap_or_else(|| HudControlResponse {
                                        ok: false,
                                        action: req_action,
                                        deferred: false,
                                        pid: std::process::id(),
                                        message:
                                            "Timed out waiting for HUD control acknowledgement."
                                                .to_string(),
                                    });
                                    (resp, Some(flushed_tx))
                                }
                            }
                            Err(err) => (
                                HudControlResponse {
                                    ok: false,
                                    action: HudControlAction::Ping,
                                    deferred: false,
                                    pid: std::process::id(),
                                    message: format!("Invalid HUD control request: {err}"),
                                },
                                None,
                            ),
                        };
                    if let Ok(mut payload) = serde_json::to_string(&resp) {
                        payload.push('\n');
                        let _ = tokio::time::timeout(
                            std::time::Duration::from_secs(2),
                            write_half.write_all(payload.as_bytes()),
                        )
                        .await;
                        let _ = write_half.flush().await;
                    }
                    if let Some(done) = flushed_tx {
                        let _ = done.send(());
                    }
                });
            }
        });

        Ok((
            Self {
                path,
                inode_id,
                accept_task,
            },
            cmd_rx,
        ))
    }
}

#[cfg(all(unix, any(target_os = "macos", test)))]
impl Drop for HudControlServer {
    fn drop(&mut self) {
        use std::os::unix::fs::MetadataExt as _;

        self.accept_task.abort();
        let should_unlink = match (self.inode_id, std::fs::metadata(&self.path).ok()) {
            (Some((dev, ino)), Some(meta)) => meta.dev() == dev && meta.ino() == ino,
            (None, Some(_)) => true,
            _ => false,
        };
        if should_unlink {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Send a structured control request to a running Copilot HUD instance over its
/// local `0600` Unix control socket.
#[cfg(unix)]
pub async fn send_hud_control_request(
    sock_path: &Path,
    request: HudControlRequest,
) -> Result<HudControlResponse> {
    use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};

    let stream = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        tokio::net::UnixStream::connect(sock_path),
    )
    .await
    .map_err(|_| {
        anyhow::anyhow!(
            "timed out connecting to Copilot HUD control socket at {}",
            sock_path.display()
        )
    })?
    .map_err(|err| {
        anyhow::anyhow!(
            "Copilot HUD is not running (cannot connect to {}: {err}). Start it with `desktop copilot hud` or reload its LaunchAgent.",
            sock_path.display()
        )
    })?;

    let (read_half, mut write_half) = stream.into_split();
    let mut payload = serde_json::to_string(&request)?;
    payload.push('\n');
    write_half
        .write_all(payload.as_bytes())
        .await
        .context("failed sending command to Copilot HUD control socket")?;
    write_half
        .flush()
        .await
        .context("failed flushing Copilot HUD control socket")?;

    let mut reader = BufReader::new(read_half);
    let mut line = String::new();
    let n = tokio::time::timeout(
        std::time::Duration::from_secs(10),
        reader.read_line(&mut line),
    )
    .await
    .context("timed out waiting for Copilot HUD control response")?
    .context("failed reading Copilot HUD control response")?;
    if n == 0 || n > MAX_CONTROL_LINE_BYTES {
        anyhow::bail!("Copilot HUD closed the control socket without a valid response");
    }
    serde_json::from_str::<HudControlResponse>(line.trim())
        .context("failed decoding Copilot HUD control response")
}

/// Send a simple control action (`reload`, `restart`, or `ping`) to a running
/// Copilot HUD instance over its local `0600` Unix control socket.
#[cfg(unix)]
pub async fn send_hud_control(
    sock_path: &Path,
    action: HudControlAction,
) -> Result<HudControlResponse> {
    send_hud_control_request(sock_path, HudControlRequest::simple(action)).await
}

/// CLI handler for `desktop copilot reload [--restart]`.
#[cfg(unix)]
pub async fn run_reload(restart: bool, json_out: bool) -> Result<()> {
    let sock_path = default_hud_control_socket_path();
    let action = if restart {
        HudControlAction::Restart
    } else {
        HudControlAction::Reload
    };
    let resp = send_hud_control(&sock_path, action).await?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&resp)?);
    } else {
        println!("{}", resp.message);
    }
    if !resp.ok {
        anyhow::bail!("{}", resp.message);
    }
    Ok(())
}

/// Non-Unix fallback for `desktop copilot reload`.
#[cfg(not(unix))]
pub async fn run_reload(_restart: bool, _json_out: bool) -> Result<()> {
    anyhow::bail!("`desktop copilot reload` requires Unix domain sockets and is macOS/Unix-only")
}

/// Validate an explicit `--cwd` CLI override at the boundary so typos fail fast
/// instead of silently falling back to `$HOME`.
pub fn validate_explicit_cwd(cwd: Option<PathBuf>) -> Result<Option<PathBuf>> {
    if let Some(dir) = cwd {
        if !dir.is_dir() {
            anyhow::bail!(
                "--cwd {} does not exist or is not a directory",
                dir.display()
            );
        }
        return Ok(Some(dir));
    }
    Ok(None)
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct FocusedContext {
    app: Option<String>,
    bundle_id: Option<String>,
    window_title: Option<String>,
    window_id: Option<u32>,
}

/// Platform-neutral snapshot of the application that was frontmost immediately
/// before the Copilot HUD took focus.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct PreviousAppHint {
    name: String,
    bundle_id: Option<String>,
    pid: i32,
}

fn is_agent_desktop_window(
    w: &WindowInfo,
    own_pid: Option<u32>,
    own_window_id: Option<u32>,
) -> bool {
    own_window_id.is_some_and(|wid| w.id == wid)
        || own_pid.is_some_and(|pid| w.app.pid == Some(pid))
        || w.app
            .bundle_id
            .as_deref()
            .is_some_and(|b| b.eq_ignore_ascii_case("com.syz.agent-desktop"))
        || w.app.name.eq_ignore_ascii_case("AgentDesktop")
}

fn is_normal_visible_window(
    w: &WindowInfo,
    own_pid: Option<u32>,
    own_window_id: Option<u32>,
) -> bool {
    !is_agent_desktop_window(w, own_pid, own_window_id)
        && w.on_screen
        && !w.minimized
        && w.layer == 0
}

#[cfg(any(target_os = "macos", test))]
fn is_previous_app_agent_desktop(prev: &PreviousAppHint, own_pid: Option<u32>) -> bool {
    own_pid.is_some_and(|op| u32::try_from(prev.pid).ok() == Some(op))
        || prev
            .bundle_id
            .as_deref()
            .map(str::trim)
            .is_some_and(|b| b.eq_ignore_ascii_case("com.syz.agent-desktop"))
        || prev.name.trim().eq_ignore_ascii_case("AgentDesktop")
}

fn is_substantial_window(w: &WindowInfo) -> bool {
    w.bounds.width >= 32.0 && w.bounds.height >= 32.0
}

/// Pick the best user-facing window from a candidate slice while preserving
/// front-to-back z-order among equally ranked candidates (`min_by_key` keeps
/// the earliest element on ties).
///
/// Ranks real substantial windows (`>= 32x32`), normal visible `layer == 0`
/// windows, and titled windows ahead of `w.focused` so a 1x1 Electron/Chromium
/// sentinel or `layer = 25` status item that received CoreGraphics' first-hit
/// `focused = true` flag never beats the real application window.
fn pick_best_window<'a>(candidates: &[&'a WindowInfo]) -> Option<&'a WindowInfo> {
    candidates.iter().copied().min_by_key(|w| {
        let normal_visible = w.on_screen && !w.minimized && w.layer == 0;
        let substantial = is_substantial_window(w);
        let titled = !w.title.trim().is_empty();
        (
            w.minimized,
            !normal_visible,
            w.layer != 0,
            !substantial,
            !titled,
            !w.on_screen,
            !w.focused,
        )
    })
}

#[cfg(any(target_os = "macos", test))]
fn match_window_for_previous_app<'a>(
    candidates: &[&'a WindowInfo],
    prev: &PreviousAppHint,
) -> Option<&'a WindowInfo> {
    if let Some(pid) = u32::try_from(prev.pid).ok().filter(|pid| *pid > 0) {
        let by_pid: Vec<&WindowInfo> = candidates
            .iter()
            .copied()
            .filter(|w| w.app.pid == Some(pid))
            .collect();
        if let Some(best) = pick_best_window(&by_pid) {
            return Some(best);
        }
    }

    if let Some(bid) = prev
        .bundle_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let by_bid: Vec<&WindowInfo> = candidates
            .iter()
            .copied()
            .filter(|w| {
                w.app
                    .bundle_id
                    .as_deref()
                    .is_some_and(|wb| wb.eq_ignore_ascii_case(bid))
            })
            .collect();
        if let Some(best) = pick_best_window(&by_bid) {
            return Some(best);
        }
    }

    let name = prev.name.trim();
    if !name.is_empty() {
        let by_name: Vec<&WindowInfo> = candidates
            .iter()
            .copied()
            .filter(|w| w.app.name.eq_ignore_ascii_case(name))
            .collect();
        if let Some(best) = pick_best_window(&by_name) {
            return Some(best);
        }
    }

    None
}

fn focused_context_from_window(w: &WindowInfo) -> FocusedContext {
    FocusedContext {
        app: (!w.app.name.trim().is_empty()).then(|| w.app.name.clone()),
        bundle_id: w
            .app
            .bundle_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string),
        window_title: (!w.title.trim().is_empty()).then(|| w.title.clone()),
        window_id: Some(w.id),
    }
}

/// Select the true user-facing focused window from `ListWindows`, compensating
/// for the Copilot HUD (`AgentDesktop`) temporarily taking macOS key focus when
/// the user summons `Option+Space` and submits a prompt.
///
/// Matching order when `previous_app` is known (and is not `AgentDesktop`):
/// 1. Best normal visible (`on_screen && !minimized && layer == 0`) window of
///    `previous_app` (preferring focused, titled, non-sliver windows over
///    Chromium/Electron sentinel helpers).
/// 2. Best non-minimized window of `previous_app` even if `!on_screen` or
///    `layer != 0` (e.g., fullscreen/Space transition or floating panel).
/// 3. If `previous_app` has no non-minimized window in `windows`, check whether
///    another non-`AgentDesktop` non-minimized window is explicitly `focused`
///    (recovering `w=` and `window=` when `previous_app` is stale).
/// 4. Otherwise preserve `previous_app`'s `app`/`bundle_id` (e.g., Finder with
///    no open windows or empty `ListWindows`).
#[cfg(any(target_os = "macos", test))]
fn select_focused_window(
    windows: &[WindowInfo],
    previous_app: Option<&PreviousAppHint>,
    own_pid: Option<u32>,
    own_window_id: Option<u32>,
) -> FocusedContext {
    let non_hud: Vec<&WindowInfo> = windows
        .iter()
        .filter(|w| !is_agent_desktop_window(w, own_pid, own_window_id))
        .collect();

    if let Some(prev) = previous_app
        && !is_previous_app_agent_desktop(prev, own_pid)
    {
        let normal_visible: Vec<&WindowInfo> = non_hud
            .iter()
            .copied()
            .filter(|w| is_normal_visible_window(w, own_pid, own_window_id))
            .collect();
        if let Some(w) = match_window_for_previous_app(&normal_visible, prev) {
            return focused_context_from_window(w);
        }

        // Fall back to any non-minimized window of `previous_app` (for example,
        // a window temporarily off-screen during a Space/fullscreen switch or a
        // non-layer-0 auxiliary panel/sheet) before dropping `w=` and `window=`.
        let non_minimized: Vec<&WindowInfo> =
            non_hud.iter().copied().filter(|w| !w.minimized).collect();
        if let Some(w) = match_window_for_previous_app(&non_minimized, prev) {
            return focused_context_from_window(w);
        }

        // If `previous_app` has no visible/non-minimized window in `ListWindows`
        // while macOS explicitly reports another non-HUD window as focused
        // (stale `previous_app` during pinned HUD or rapid Space/app switching),
        // prefer the best window of that focused app so `w=` and `window=` are kept.
        if let Some(w) = pick_best_window_for_focused_app(&non_minimized) {
            return focused_context_from_window(w);
        }

        // Preserve at least the pre-HUD app identity when the app genuinely has
        // no open window (e.g. Finder desktop) or `ListWindows` was empty.
        let fallback_name = (!prev.name.trim().is_empty()).then(|| prev.name.clone());
        let fallback_bid = prev
            .bundle_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);
        if fallback_name.is_some() || fallback_bid.is_some() {
            return FocusedContext {
                app: fallback_name,
                bundle_id: fallback_bid,
                window_title: None,
                window_id: None,
            };
        }
    }

    select_focused_window_without_previous_app(windows, own_pid, own_window_id)
}

fn pick_best_window_for_focused_app<'a>(non_hud: &[&'a WindowInfo]) -> Option<&'a WindowInfo> {
    let focused_hit = non_hud.iter().copied().find(|w| w.focused)?;
    let same_app: Vec<&WindowInfo> = non_hud
        .iter()
        .copied()
        .filter(|w| {
            if let (Some(p1), Some(p2)) = (focused_hit.app.pid, w.app.pid) {
                p1 == p2
            } else if let (Some(b1), Some(b2)) = (
                focused_hit.app.bundle_id.as_deref(),
                w.app.bundle_id.as_deref(),
            ) {
                b1.eq_ignore_ascii_case(b2)
            } else {
                !focused_hit.app.name.trim().is_empty()
                    && w.app.name.eq_ignore_ascii_case(&focused_hit.app.name)
            }
        })
        .collect();
    pick_best_window(&same_app).or(Some(focused_hit))
}

fn select_focused_window_without_previous_app(
    windows: &[WindowInfo],
    own_pid: Option<u32>,
    own_window_id: Option<u32>,
) -> FocusedContext {
    let non_hud: Vec<&WindowInfo> = windows
        .iter()
        .filter(|w| !is_agent_desktop_window(w, own_pid, own_window_id))
        .collect();

    if let Some(w) = pick_best_window_for_focused_app(&non_hud) {
        return focused_context_from_window(w);
    }

    let normal_visible: Vec<&WindowInfo> = non_hud
        .iter()
        .copied()
        .filter(|w| is_normal_visible_window(w, own_pid, own_window_id))
        .collect();
    if let Some(w) = pick_best_window(&normal_visible) {
        return focused_context_from_window(w);
    }

    let non_minimized: Vec<&WindowInfo> =
        non_hud.iter().copied().filter(|w| !w.minimized).collect();
    if let Some(w) = pick_best_window(&non_minimized) {
        return focused_context_from_window(w);
    }

    FocusedContext::default()
}

/// Fetch zero-vision focused-window metadata from `desktopd` with a short 2s timeout.
/// Non-fatal if `desktopd` is unreachable or no window is focused.
async fn fetch_focused_context_cli(client: &DesktopClient, host: &str) -> FocusedContext {
    let res = tokio::time::timeout(
        std::time::Duration::from_secs(2),
        client.call(
            Some(host),
            RpcMethod::ListWindows(ListWindowsParams {
                app: None,
                include_displays: false,
            }),
        ),
    )
    .await;
    match res {
        Ok(Ok(RpcResult::Windows { windows, .. })) => {
            select_focused_window_without_previous_app(&windows, None, None)
        }
        Ok(Ok(_)) => FocusedContext::default(),
        Ok(Err(err)) => {
            tracing::debug!(error = %err, host, "focused-window context lookup skipped");
            FocusedContext::default()
        }
        Err(_) => {
            tracing::debug!(host, "focused-window context lookup timed out");
            FocusedContext::default()
        }
    }
}

#[cfg(target_os = "macos")]
async fn fetch_focused_context_hud(
    client: &DesktopClient,
    host: &str,
    previous_app: Option<&PreviousAppHint>,
    own_pid: Option<u32>,
    own_window_id: Option<u32>,
) -> FocusedContext {
    let query_all = || async {
        tokio::time::timeout(
            std::time::Duration::from_secs(2),
            client.call(
                Some(host),
                RpcMethod::ListWindows(ListWindowsParams {
                    app: None,
                    include_displays: false,
                }),
            ),
        )
        .await
    };

    let mut res = query_all().await;
    if matches!(res, Ok(Err(_))) {
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        res = query_all().await;
    }

    let selected = match res {
        Ok(Ok(RpcResult::Windows { windows, .. })) => {
            select_focused_window(&windows, previous_app, own_pid, own_window_id)
        }
        Ok(Ok(_)) => select_focused_window(&[], previous_app, own_pid, own_window_id),
        Ok(Err(err)) => {
            tracing::warn!(error = %err, host, "focused-window context lookup failed");
            return select_focused_window(&[], previous_app, own_pid, own_window_id);
        }
        Err(_) => {
            tracing::warn!(host, "focused-window context lookup timed out");
            return select_focused_window(&[], previous_app, own_pid, own_window_id);
        }
    };

    // On macOS, unfiltered `ListWindows(app: None)` omits `layer != 0` windows.
    // If `previous_app` matched no layer-0 window, run a fast targeted query for
    // that app so auxiliary/floating windows still preserve `w=` and `window=`.
    if selected.window_id.is_none()
        && let Some(prev) = previous_app
        && !is_previous_app_agent_desktop(prev, own_pid)
    {
        let app_query = prev
            .bundle_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                let name = prev.name.trim();
                (!name.is_empty()).then_some(name)
            });
        if let Some(query) = app_query
            && let Ok(Ok(RpcResult::Windows { windows, .. })) = tokio::time::timeout(
                std::time::Duration::from_secs(1),
                client.call(
                    Some(host),
                    RpcMethod::ListWindows(ListWindowsParams {
                        app: Some(query.to_string()),
                        include_displays: false,
                    }),
                ),
            )
            .await
            && !windows.is_empty()
        {
            let refined = select_focused_window(&windows, Some(prev), own_pid, own_window_id);
            if refined.window_id.is_some() {
                return refined;
            }
        }
    }

    selected
}

/// Query `desktopd` (status + fleet hosts) concurrently with bounded timeouts
/// to build a grounded [`RuntimeIdentity`] for Turn 1 of a fresh session.
///
/// When live `hub_presence` is available from the connected Fleet Hub SSE cache,
/// peer reachability and lock status are served in `0 ms` without probing sleeping
/// peers over Tailscale. Otherwise falls back to `list_hosts()` with a bounded timeout.
async fn fetch_runtime_identity(
    client: &DesktopClient,
    cfg: &CopilotConfig,
    hub_presence: Option<&[HostPresence]>,
    target_host: &str,
    cwd: Option<&Path>,
) -> RuntimeIdentity {
    let has_hub_presence = hub_presence.is_some_and(|p| !p.is_empty());
    let (status_res, hosts_res) = tokio::join!(
        tokio::time::timeout(
            std::time::Duration::from_millis(1500),
            client.call(Some("local"), RpcMethod::Status),
        ),
        async {
            if has_hub_presence {
                Err(())
            } else {
                tokio::time::timeout(std::time::Duration::from_millis(3000), client.list_hosts())
                    .await
                    .map_err(|_| ())
            }
        },
    );

    let mut identity = RuntimeIdentity {
        local_alias: cfg.canonical_host_alias().map(ToString::to_string),
        target_host: target_host.to_string(),
        cwd: cwd.map(Path::to_path_buf),
        ..RuntimeIdentity::default()
    };

    if let Ok(Ok(RpcResult::Status(st))) = status_res {
        if !st.host.trim().is_empty() {
            identity.local_hostname = Some(st.host);
        }
        if !st.os.trim().is_empty() {
            identity.platform = st.os;
        }
    }

    if let Some(presence_list) = hub_presence
        && !presence_list.is_empty()
    {
        identity.fleet_peers = presence_list
            .iter()
            .map(|p| {
                let meta = cfg.fleet_meta.get(&p.host_alias).or(p.meta.as_ref());
                FleetPeerSummary {
                    name: p.host_alias.clone(),
                    host_name: p
                        .hostname
                        .clone()
                        .or_else(|| meta.and_then(|m| m.hostname.clone())),
                    online: p.online,
                    t3_environment_id: meta.and_then(|m| m.t3_environment_id.clone()),
                    board_device: meta.and_then(|m| m.board_device.clone()),
                    capabilities: meta.map(|m| m.capabilities.clone()).unwrap_or_default(),
                    screen_locked: Some(p.screen_locked),
                    last_active_at: Some(p.last_activity_at),
                }
            })
            .collect();
    } else if let Ok(hosts) = hosts_res {
        identity.fleet_peers = hosts
            .into_iter()
            .map(|h| {
                let meta = cfg.fleet_meta.get(&h.alias);
                FleetPeerSummary {
                    name: h.alias,
                    host_name: h
                        .status
                        .map(|s| s.host)
                        .or_else(|| meta.and_then(|m| m.hostname.clone())),
                    online: h.reachable,
                    t3_environment_id: meta.and_then(|m| m.t3_environment_id.clone()),
                    board_device: meta.and_then(|m| m.board_device.clone()),
                    capabilities: meta.map(|m| m.capabilities.clone()).unwrap_or_default(),
                    screen_locked: None,
                    last_active_at: None,
                }
            })
            .collect();
    } else if !cfg.fleet_meta.is_empty() {
        identity.fleet_peers = cfg
            .fleet_meta
            .iter()
            .map(|(alias, meta)| FleetPeerSummary {
                name: alias.clone(),
                host_name: meta.hostname.clone(),
                online: cfg
                    .canonical_host_alias()
                    .is_some_and(|local| local.eq_ignore_ascii_case(alias)),
                t3_environment_id: meta.t3_environment_id.clone(),
                board_device: meta.board_device.clone(),
                capabilities: meta.capabilities.clone(),
                screen_locked: None,
                last_active_at: None,
            })
            .collect();
    }

    identity
}

/// Derive a compact chip label for the HUD header/footer (e.g. `"Hydrogen"`, `"Helium"`, `"Carbon"`, `"Neon"`).
#[cfg(any(target_os = "macos", test))]
fn hud_chip_model_label(slug: &str) -> String {
    let lower = slug.trim().to_ascii_lowercase();
    if lower.contains("hydrogen") {
        return "Hydrogen".to_string();
    }
    if lower.contains("helium") {
        return "Helium".to_string();
    }
    if lower.contains("carbon") {
        return "Carbon".to_string();
    }
    if lower.contains("neon") {
        return "Neon".to_string();
    }
    let display = display_model_name(slug);
    display
        .split(" (")
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&display)
        .to_string()
}

/// Ordered live activity-line tracker for a single streaming Copilot turn.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Default)]
struct HudActivityTracker {
    entries: Vec<(Option<usize>, String)>,
}

#[cfg(any(target_os = "macos", test))]
impl HudActivityTracker {
    fn new_starting() -> Self {
        Self {
            entries: vec![(None, "⠋ Inspecting active window…".to_string())],
        }
    }

    fn on_phase(&mut self, phase: &str) {
        let trimmed = phase.trim();
        if trimmed.is_empty() {
            return;
        }
        let line = format!("⠋ {trimmed}");
        if let Some((None, existing)) = self.entries.last_mut()
            && existing.starts_with("⠋ ")
        {
            *existing = line;
            return;
        }
        self.entries.push((None, line));
    }

    fn on_init(&mut self, model: &str, tool_count: usize) {
        let ready = format!(
            "✓ Session ready ({}, {} tools)",
            display_model_name(model),
            tool_count
        );
        if let Some(pos) = self
            .entries
            .iter()
            .position(|(step, line)| step.is_none() && line.starts_with("⠋ "))
        {
            self.entries[pos] = (None, ready);
        } else {
            self.entries.push((None, ready));
        }
    }

    fn on_tool_start(&mut self, step_index: usize, name: &str, detail: Option<&str>) {
        // Clear any trailing transient non-tool phase spinner once a concrete tool starts.
        if let Some((None, existing)) = self.entries.last()
            && existing.starts_with("⠋ ")
        {
            self.entries.pop();
        }
        let line = format_tool_activity_line(name, detail, false, false, None);
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|(idx, _)| *idx == Some(step_index))
        {
            entry.1 = line;
        } else {
            self.entries.push((Some(step_index), line));
        }
    }

    fn on_tool_done(
        &mut self,
        step_index: usize,
        name: &str,
        detail: Option<&str>,
        duration_secs: Option<f64>,
        failed: bool,
    ) {
        let line = format_tool_activity_line(name, detail, true, failed, duration_secs);
        if let Some(entry) = self
            .entries
            .iter_mut()
            .find(|(idx, _)| *idx == Some(step_index))
        {
            entry.1 = line;
        } else {
            self.entries.push((Some(step_index), line));
        }
    }

    fn on_cancelled(&mut self) {
        self.mark_inflight_aborted();
        self.entries.push((None, "✗ Stopped by user".to_string()));
    }

    fn finish_error_lines(&mut self) -> Vec<String> {
        self.mark_inflight_aborted();
        self.lines()
    }

    fn finish_lines(&mut self) -> Vec<String> {
        self.strip_transient_spinners();
        self.lines()
    }

    fn lines(&self) -> Vec<String> {
        self.entries.iter().map(|(_, line)| line.clone()).collect()
    }

    fn strip_transient_spinners(&mut self) {
        self.entries
            .retain(|(step, line)| !(step.is_none() && line.starts_with("⠋ ")));
    }

    fn mark_inflight_aborted(&mut self) {
        self.strip_transient_spinners();
        for (_, line) in &mut self.entries {
            if let Some(rest) = line.strip_prefix("⠋ ") {
                *line = format!("✗ {rest}");
            }
        }
    }
}

/// Execute a single `desktop copilot ask <PROMPT>` turn via [`AgyStreamSession`].
pub async fn run_ask(
    client: Arc<DesktopClient>,
    cfg: CopilotConfig,
    prompt: String,
    mut opts: StreamTurnOptions,
    no_visual: bool,
    json_out: bool,
) -> Result<()> {
    let clock = Arc::new(SystemClock);
    let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
    let target_host = opts
        .host
        .clone()
        .unwrap_or_else(|| cfg.default_host.clone());

    opts.runtime_identity =
        Some(fetch_runtime_identity(&client, &cfg, None, &target_host, opts.cwd.as_deref()).await);

    if !no_visual {
        let focused = fetch_focused_context_cli(&client, &target_host).await;
        opts.focused_app = focused.app;
        opts.focused_bundle_id = focused.bundle_id;
        opts.focused_window = focused.window_title;
        opts.focused_window_id = focused.window_id;
    }

    if !json_out {
        opts.on_event = Some(Arc::new(|ev| match ev {
            StreamTurnEvent::Phase(p) => {
                eprintln!("  ⠋ {p}");
            }
            StreamTurnEvent::Init {
                model, tool_count, ..
            } => {
                eprintln!(
                    "  ✓ Session ready ({}, {} tools)",
                    display_model_name(&model),
                    tool_count
                );
            }
            StreamTurnEvent::ToolStart { name, detail, .. } => {
                eprintln!(
                    "  {}",
                    format_tool_activity_line(&name, detail.as_deref(), false, false, None)
                );
            }
            StreamTurnEvent::ToolDone {
                name,
                detail,
                duration_secs,
                failed,
                ..
            } => {
                eprintln!(
                    "  {}",
                    format_tool_activity_line(
                        &name,
                        detail.as_deref(),
                        true,
                        failed,
                        duration_secs
                    )
                );
            }
            StreamTurnEvent::TextDelta(_)
            | StreamTurnEvent::SpokenDelta(_)
            | StreamTurnEvent::SpokenDone
            | StreamTurnEvent::SpokenAck(_)
            | StreamTurnEvent::SpokenSupersede
            | StreamTurnEvent::Usage(_)
            | StreamTurnEvent::TurnDone { .. }
            | StreamTurnEvent::Error(_) => {}
        }));
    }

    let control_sock = default_hud_control_socket_path();
    let mcp_servers: Vec<McpServerSpec> = build_copilot_mcp_server_spec(&cfg, &control_sock)
        .into_iter()
        .collect();
    let session = AgyStreamSession::new(cfg, clock, memory).with_mcp_servers(mcp_servers);
    let stop = Arc::new(AtomicBool::new(false));
    let stop_sig = Arc::clone(&stop);
    let ctrlc_handle = tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            stop_sig.store(true, Ordering::Relaxed);
        }
    });

    let outcome = session.send_turn(&prompt, opts, &stop).await;
    ctrlc_handle.abort();
    let outcome = outcome?;

    if json_out {
        println!("{}", serde_json::to_string_pretty(&outcome)?);
    } else {
        println!("{}", outcome.reply);
        eprintln!(
            "[copilot: {}, {} tool(s), {} ctx ({} cached), {:.1}s]",
            outcome.model,
            outcome.tools_used.len(),
            outcome.usage.context_tokens,
            outcome.usage.cache_read_tokens,
            outcome.duration_secs,
        );
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct CopilotStateView {
    memory_dir: PathBuf,
    profile_path: PathBuf,
    playbooks_dir: PathBuf,
    desk_state_path: PathBuf,
    history_db_path: PathBuf,
    default_host: String,
    model: String,
    smart_model: String,
    effort: LlmEffort,
    sandbox_mode: SandboxMode,
    unsafe_skip_permissions: bool,
    sandbox_allow: Vec<String>,
    extra_add_dirs: Vec<PathBuf>,
    agy_bin: PathBuf,
    t3_bin: PathBuf,
    board_bin: PathBuf,
    playbooks: Vec<String>,
    desk_state: desktop_copilot::DeskState,
}

/// Inspect persistent `DeskState`, active tracked threads, rolling recent actions,
/// transient pointers, active model/effort, and resolved binary paths.
pub fn run_state(cfg: &CopilotConfig, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let desk_state = memory.load_desk_state()?;
    let playbooks = memory.list_playbooks()?;

    let effective_model = desk_state
        .preferred_model
        .as_deref()
        .unwrap_or(&cfg.model)
        .to_string();
    let model_source_note = if desk_state.preferred_model.is_some() {
        " [persisted]"
    } else {
        ""
    };

    if json_out {
        let view = CopilotStateView {
            memory_dir: cfg.memory_dir.clone(),
            profile_path: cfg.profile_path.clone(),
            playbooks_dir: cfg.playbooks_dir.clone(),
            desk_state_path: cfg.desk_state_path.clone(),
            history_db_path: cfg.history_db_path.clone(),
            default_host: cfg.default_host.clone(),
            model: effective_model,
            smart_model: cfg.smart_model.clone(),
            effort: cfg.default_effort,
            sandbox_mode: cfg.effective_sandbox_mode(),
            unsafe_skip_permissions: cfg.effective_sandbox_mode().is_bypass(),
            sandbox_allow: cfg.sandbox_allow.clone(),
            extra_add_dirs: cfg.extra_add_dirs.clone(),
            agy_bin: cfg.agy_bin.clone(),
            t3_bin: cfg.t3_bin.clone(),
            board_bin: cfg.board_bin.clone(),
            playbooks,
            desk_state,
        };
        println!("{}", serde_json::to_string_pretty(&view)?);
        return Ok(());
    }

    println!("memory_dir: {}", cfg.memory_dir.display());
    println!("profile:    {}", cfg.profile_path.display());
    println!(
        "playbooks:  {} ({} loaded on demand)",
        cfg.playbooks_dir.display(),
        playbooks.len()
    );
    println!("desk_state: {}", cfg.desk_state_path.display());
    println!("history_db: {}", cfg.history_db_path.display());
    println!(
        "model:      {} ({}) · effort={}{}",
        effective_model,
        display_model_name(&effective_model),
        cfg.default_effort,
        model_source_note,
    );
    println!(
        "sandbox:    mode={} · allowlist={} rule(s) · extra_add_dirs={}",
        cfg.effective_sandbox_mode(),
        cfg.sandbox_allow.len(),
        cfg.extra_add_dirs.len(),
    );
    println!(
        "binaries:   agy={} t3={} board={}",
        cfg.agy_bin.display(),
        cfg.t3_bin.display(),
        cfg.board_bin.display(),
    );
    println!(
        "pointers:   host={} window={} pr={} file={}",
        desk_state.last_host.as_deref().unwrap_or("-"),
        desk_state.last_window.as_deref().unwrap_or("-"),
        desk_state.last_pr.as_deref().unwrap_or("-"),
        desk_state.last_file.as_deref().unwrap_or("-"),
    );

    if desk_state.active_threads.is_empty() {
        println!("tracked_threads: none");
    } else {
        println!("tracked_threads ({}):", desk_state.active_threads.len());
        for t in &desk_state.active_threads {
            println!(
                "  {} [{}] {} ({}) — {} (updated {})",
                t.thread_id,
                t.status,
                t.project,
                t.host,
                t.topic,
                t.updated_at.to_rfc3339(),
            );
        }
    }

    if desk_state.recent_actions.is_empty() {
        println!("recent_actions: none");
    } else {
        println!("recent_actions ({}):", desk_state.recent_actions.len());
        for a in &desk_state.recent_actions {
            println!(
                "  [{}] {} ({}): {}",
                a.timestamp.to_rfc3339(),
                a.rung,
                if a.ok { "ok" } else { "err" },
                a.summary,
            );
        }
    }

    Ok(())
}

/// Poll interval while waiting for the user's interactive permission decision
/// in the HUD so in-band `stop` cancellation returns promptly.
#[cfg(any(target_os = "macos", test))]
const PERMISSION_WAIT_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(25);

/// Brief settle window when the HUD callback resolves with `false` so a
/// concurrent `HudCommand` (`StopActiveTurn`, `ResetContext`, `Submit`,
/// `SelectModel`, `Quit`) that synchronously cleared the prompt on the AppKit
/// main thread can advance `interrupt_epoch` / `stop` before we classify the
/// decision as `Deny` vs `Cancel`.
#[cfg(any(target_os = "macos", test))]
const PERMISSION_DENY_CANCEL_SETTLE: std::time::Duration = std::time::Duration::from_millis(20);

/// Serializes interactive HUD permission prompt show/clear dispatches with a
/// monotonic generation counter so a detached blocking thread from a cancelled
/// or timed-out turn can never clear a newer turn's permission prompt.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Default)]
struct PermissionPromptGate {
    generation: std::sync::Mutex<u64>,
}

#[cfg(any(target_os = "macos", test))]
impl PermissionPromptGate {
    fn begin_prompt(&self, show: impl FnOnce()) -> u64 {
        let mut generation = self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *generation = generation.wrapping_add(1);
        let my_gen = *generation;
        show();
        my_gen
    }

    fn clear_if_matching(&self, expected_gen: u64, clear: impl FnOnce()) -> bool {
        let generation = self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *generation == expected_gen {
            clear();
            true
        } else {
            false
        }
    }

    fn clear_any(&self, clear: impl FnOnce()) {
        let mut generation = self
            .generation
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *generation = generation.wrapping_add(1);
        clear();
    }
}

/// Wait on a one-shot boolean permission decision from the interactive HUD
/// while observing both `stop` and `interrupt_epoch` so turn cancellation
/// dismisses the prompt cleanly and never misclassifies an interruption as
/// `Deny`.
///
/// - `Ok(true)` (while not interrupted) -> [`desktop_copilot::PermissionDecision::Allow`]
/// - `Ok(false)` / `Err(Disconnected)` (while not interrupted after `deny_settle`) -> [`desktop_copilot::PermissionDecision::Deny`]
/// - `stop` becomes `true` or `interrupt_epoch` advances -> invokes `on_cancel()` and returns [`desktop_copilot::PermissionDecision::Cancel`]
#[cfg(any(target_os = "macos", test))]
fn await_hud_permission_decision(
    rx: &std::sync::mpsc::Receiver<bool>,
    stop: &AtomicBool,
    interrupt_epoch: &std::sync::atomic::AtomicU64,
    prompt_epoch: u64,
    deny_settle: std::time::Duration,
    on_cancel: impl FnOnce(),
) -> desktop_copilot::PermissionDecision {
    use std::sync::mpsc::RecvTimeoutError;

    use desktop_copilot::PermissionDecision;

    let is_interrupted =
        || stop.load(Ordering::Acquire) || interrupt_epoch.load(Ordering::Acquire) != prompt_epoch;

    loop {
        if is_interrupted() {
            on_cancel();
            return PermissionDecision::Cancel;
        }
        match rx.recv_timeout(PERMISSION_WAIT_POLL_INTERVAL) {
            Ok(true) => {
                if is_interrupted() {
                    on_cancel();
                    return PermissionDecision::Cancel;
                }
                return PermissionDecision::Allow;
            }
            Ok(false) | Err(RecvTimeoutError::Disconnected) => {
                if is_interrupted() {
                    on_cancel();
                    return PermissionDecision::Cancel;
                }
                if !deny_settle.is_zero() {
                    std::thread::sleep(deny_settle);
                    if is_interrupted() {
                        on_cancel();
                        return PermissionDecision::Cancel;
                    }
                }
                return PermissionDecision::Deny;
            }
            Err(RecvTimeoutError::Timeout) => {}
        }
    }
}

/// Map a running tool name to a concise, language-matched spoken fallback cue
/// used when a tool runs past `ack_fallback_delay_ms` with no pre-tool LLM speech.
#[cfg(any(target_os = "macos", test))]
fn tool_status_phrase(tool_name: &str, is_cjk: bool) -> &'static str {
    let lower = tool_name.trim().to_ascii_lowercase();
    if lower == "run_command"
        || lower.contains("command")
        || lower.contains("shell")
        || lower.contains("bash")
    {
        if is_cjk {
            "正在执行命令。"
        } else {
            "Running that command."
        }
    } else if lower.contains("screenshot")
        || lower.contains("snapshot")
        || lower.contains("find")
        || lower.contains("list_windows")
        || lower.contains("read_text")
    {
        if is_cjk {
            "正在查看屏幕。"
        } else {
            "Checking your screen."
        }
    } else if lower.starts_with("host_session")
        || lower.starts_with("host_project")
        || lower.contains("mcp_copilot_host_")
        || lower.contains("mcp_board_host_")
    {
        if is_cjk {
            "正在查看会话。"
        } else {
            "Checking your sessions."
        }
    } else if lower.starts_with("t3_") || lower.contains("t3_") || lower.contains("t3-code") {
        if is_cjk {
            "正在查看 T3。"
        } else {
            "Checking T3."
        }
    } else if lower.starts_with("task_") || lower.contains("board") {
        if is_cjk {
            "正在查看任务板。"
        } else {
            "Checking the board."
        }
    } else if is_cjk {
        "正在处理。"
    } else {
        "Working on that."
    }
}

/// Concise language-matched spoken cue when a tool pauses on `Waiting for approval: ...`.
#[cfg(any(target_os = "macos", test))]
fn approval_spoken_cue(phase: &str, is_cjk: bool) -> &'static str {
    let lower = phase.to_ascii_lowercase();
    if lower.contains("command") || lower.contains("shell") || lower.contains("bash") {
        if is_cjk {
            "需要你确认执行命令。"
        } else {
            "Approval needed to run a command."
        }
    } else if is_cjk {
        "需要你确认后继续。"
    } else {
        "Approval needed to continue."
    }
}

/// Minimum debounce (ms) for a follow-up tool in a multi-tool chain once cumulative elapsed
/// time since the first tool started has already reached `ack_fallback_delay_ms`.
#[cfg(any(target_os = "macos", test))]
const FALLBACK_ACK_CHAIN_DEBOUNCE_MS: u64 = 150;

/// Compute how long to wait before speaking a deterministic tool-status fallback cue on
/// `ToolStart`, accounting for cumulative time since the first tool in the turn started so
/// sequential fast-tool chains do not keep resetting the fallback timer back to zero.
#[cfg(any(target_os = "macos", test))]
fn compute_fallback_ack_delay_ms(first_tool_elapsed_ms: u64, fallback_delay_ms: u64) -> u64 {
    if fallback_delay_ms == 0 {
        return 0;
    }
    if first_tool_elapsed_ms >= fallback_delay_ms {
        FALLBACK_ACK_CHAIN_DEBOUNCE_MS.min(fallback_delay_ms)
    } else {
        fallback_delay_ms.saturating_sub(first_tool_elapsed_ms)
    }
}

#[cfg(any(target_os = "macos", test))]
#[derive(Default)]
struct FallbackAckGate {
    active_tools: usize,
    first_tool_started_at: Option<std::time::Instant>,
    timer_epoch: u64,
    timer_handle: Option<tokio::task::JoinHandle<()>>,
    closed: bool,
}

#[cfg(any(target_os = "macos", test))]
impl FallbackAckGate {
    fn record_tool_start(&mut self, now: std::time::Instant, fallback_delay_ms: u64) -> u64 {
        self.active_tools = self.active_tools.saturating_add(1);
        let first = *self.first_tool_started_at.get_or_insert(now);
        let elapsed_ms =
            u64::try_from(now.saturating_duration_since(first).as_millis()).unwrap_or(u64::MAX);
        compute_fallback_ack_delay_ms(elapsed_ms, fallback_delay_ms)
    }

    fn on_tool_done(&mut self) {
        self.active_tools = self.active_tools.saturating_sub(1);
        if self.active_tools == 0 {
            self.cancel_timer();
        }
    }

    fn clear_finished_timer(&mut self, expected_epoch: u64) {
        if self.timer_epoch == expected_epoch {
            self.timer_handle = None;
        }
    }

    fn cancel_timer(&mut self) {
        self.timer_epoch = self.timer_epoch.saturating_add(1);
        if let Some(handle) = self.timer_handle.take() {
            handle.abort();
        }
    }

    fn close(&mut self) {
        self.closed = true;
        self.cancel_timer();
    }
}

/// Bridge ACP `session/request_permission` callbacks to the native macOS HUD
/// inline Allow / Deny strip without coupling `desktop-macos` to `desktop-copilot`.
#[cfg(target_os = "macos")]
fn make_hud_permission_handler(
    hud: desktop_macos::hud::HudHandle,
    prompt_gate: Arc<PermissionPromptGate>,
    interrupt_epoch: Arc<std::sync::atomic::AtomicU64>,
    tts: Arc<desktop_copilot::TtsController>,
) -> desktop_copilot::PermissionPromptHandler {
    use desktop_copilot::{PermissionDecision, PermissionRequest};
    use desktop_macos::hud::HudPermissionRequest;

    Arc::new(move |req: PermissionRequest, stop: Arc<AtomicBool>| {
        if stop.load(Ordering::Acquire) {
            return PermissionDecision::Cancel;
        }
        let prompt_epoch = interrupt_epoch.load(Ordering::Acquire);
        let hud_req = HudPermissionRequest {
            id: req.id,
            tool_name: req.tool_name,
            title: req.title,
            detail: req.detail,
        };
        let (tx, rx) = std::sync::mpsc::channel::<bool>();
        let my_gen = prompt_gate.begin_prompt(|| {
            hud.show_permission_prompt(hud_req, move |allow| {
                let _ = tx.send(allow);
            });
        });
        let decision = await_hud_permission_decision(
            &rx,
            &stop,
            &interrupt_epoch,
            prompt_epoch,
            PERMISSION_DENY_CANCEL_SETTLE,
            || {
                prompt_gate.clear_if_matching(my_gen, || {
                    hud.clear_permission_prompt();
                });
            },
        );
        tts.supersede_ephemeral();
        decision
    })
}

/// Snapshot `(context_tokens, cache_read_tokens)` from `session.usage()` and
/// mirror them into the HUD coordinator's atomic counters so hot ACP model
/// switches preserve live session usage rather than zeroing it.
#[cfg(any(target_os = "macos", test))]
fn sync_session_usage_counters(
    session: &AgyStreamSession,
    last_ctx_tokens: &std::sync::atomic::AtomicU64,
    last_cached_tokens: &std::sync::atomic::AtomicU64,
) -> (u64, u64) {
    let usage = session.usage();
    last_ctx_tokens.store(usage.context_tokens, Ordering::Relaxed);
    last_cached_tokens.store(usage.cache_read_tokens, Ordering::Relaxed);
    (usage.context_tokens, usage.cache_read_tokens)
}

/// Spawn a best-effort zero-token background `agy acp` pre-warm task that never
/// mutates HUD UI state or marks the HUD working.
#[cfg(any(target_os = "macos", test))]
fn spawn_background_prewarm(
    session: &Arc<AgyStreamSession>,
    cwd: Option<PathBuf>,
    stop: &Arc<AtomicBool>,
) -> tokio::task::JoinHandle<()> {
    let session = Arc::clone(session);
    let stop = Arc::clone(stop);
    tokio::spawn(async move {
        match session.prewarm(cwd, &stop).await {
            Ok(()) => {
                tracing::debug!(
                    pid = ?session.child_pid(),
                    "background agy acp pre-warm complete"
                );
            }
            Err(desktop_copilot::CopilotError::Cancelled(_)) => {
                tracing::debug!("background agy acp pre-warm cancelled");
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "best-effort background agy acp pre-warm failed"
                );
            }
        }
    })
}

/// Spawn a best-effort zero-token background recycle + pre-warm task when the
/// parked warm `agy acp` session has exceeded its context or idle threshold.
///
/// Updates the HUD token counters quietly to `0` once recycled ONLY when no
/// active turn has started in the meantime, preventing any race with a newly
/// submitted turn's spinner/working state.
#[cfg(target_os = "macos")]
fn spawn_background_recycle_prewarm(
    session: &Arc<AgyStreamSession>,
    cwd: Option<PathBuf>,
    stop: &Arc<AtomicBool>,
    hud: desktop_macos::hud::HudHandle,
    active_turn_stop_shared: Arc<std::sync::Mutex<Option<Arc<AtomicBool>>>>,
    last_ctx_tokens: Arc<std::sync::atomic::AtomicU64>,
    last_cached_tokens: Arc<std::sync::atomic::AtomicU64>,
) -> tokio::task::JoinHandle<()> {
    let session = Arc::clone(session);
    let stop = Arc::clone(stop);
    tokio::spawn(async move {
        match session.recycle_and_prewarm_if_needed(cwd, &stop).await {
            Ok(Some(reason)) => {
                tracing::info!(
                    ?reason,
                    pid = ?session.child_pid(),
                    "proactively recycled and pre-warmed agy acp session in background"
                );
                let turn_active = active_turn_stop_shared
                    .lock()
                    .map(|g| g.is_some())
                    .unwrap_or(true);
                if !stop.load(Ordering::Acquire) && !turn_active && session.needs_turn1_preamble() {
                    last_ctx_tokens.store(0, Ordering::Relaxed);
                    last_cached_tokens.store(0, Ordering::Relaxed);
                    hud.push_live_update(desktop_macos::hud::HudLiveUpdate {
                        working: false,
                        context_tokens: Some(0),
                        cached_tokens: Some(0),
                        ..desktop_macos::hud::HudLiveUpdate::default()
                    });
                }
            }
            Ok(None) => {}
            Err(desktop_copilot::CopilotError::Cancelled(_)) => {
                tracing::debug!("background agy acp recycle pre-warm cancelled");
            }
            Err(err) => {
                tracing::warn!(
                    error = %err,
                    "best-effort background agy acp recycle pre-warm failed"
                );
            }
        }
    })
}

/// Signal `prewarm_stop` and await (or abort + briefly await) any in-flight
/// background pre-warm task so no orphan `agy acp` child process survives
/// Reset or Quit.
#[cfg(any(target_os = "macos", test))]
async fn stop_and_await_prewarm(
    prewarm_stop: &AtomicBool,
    prewarm_task: &mut Option<tokio::task::JoinHandle<()>>,
) {
    prewarm_stop.store(true, Ordering::Release);
    if let Some(mut task) = prewarm_task.take()
        && tokio::time::timeout(std::time::Duration::from_secs(2), &mut task)
            .await
            .is_err()
    {
        task.abort();
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), &mut task).await;
    }
}

/// Reset ephemeral copilot context and transient pointers while preserving
/// standing profile rules, playbooks, tracked threads, and episodic history.
pub fn run_reset(cfg: &CopilotConfig, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let desk_state = memory.clear_transient_pointers()?;
    if let Err(err) = memory.checkpoint_wal() {
        tracing::debug!(error = %err, "best-effort WAL checkpoint on copilot reset failed");
    }
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "reset": true,
                "active_threads": desk_state.active_threads.len(),
                "recent_actions": desk_state.recent_actions.len(),
            }))?
        );
    } else {
        println!(
            "Reset ephemeral copilot context and transient pointers (preserved {} tracked thread(s) and profile/history).",
            desk_state.active_threads.len()
        );
    }
    Ok(())
}

/// Print `profile.md` and available lazy playbook slugs.
pub fn run_memory_show(cfg: &CopilotConfig, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let profile = memory.load_profile()?;
    let playbooks = memory.list_playbooks()?;
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "profile_path": cfg.profile_path,
                "profile": profile,
                "playbooks": playbooks,
            }))?
        );
    } else {
        print!("{profile}");
        if !profile.ends_with('\n') {
            println!();
        }
        println!("\nPlaybooks ({}):", playbooks.len());
        if playbooks.is_empty() {
            println!("  (none)");
        } else {
            for slug in playbooks {
                println!("  - {slug}");
            }
        }
    }
    Ok(())
}

/// Append a standing rule to `profile.md` and display the unified diff.
pub fn run_memory_add_rule(cfg: &CopilotConfig, rule: &str, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let update = memory.append_profile_rule(rule)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&update)?);
    } else {
        if update.added {
            println!(
                "Updated {} ({} bytes):",
                update.path.display(),
                update.size_bytes
            );
            print!("{}", update.diff);
        } else {
            println!(
                "Rule already present in {} ({} bytes).",
                update.path.display(),
                update.size_bytes
            );
        }
        if let Some(warning) = update.size_warning {
            eprintln!("warning: {warning}");
        }
    }
    Ok(())
}

/// List available lazy playbooks in `playbooks_dir`.
pub fn run_memory_playbooks(cfg: &CopilotConfig, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let playbooks = memory.list_playbooks()?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&playbooks)?);
    } else if playbooks.is_empty() {
        println!("No playbooks saved in {}.", cfg.playbooks_dir.display());
    } else {
        for slug in playbooks {
            println!("{slug}");
        }
    }
    Ok(())
}

/// Query SQLite FTS5 episodic history on demand.
pub fn run_memory_search(
    cfg: &CopilotConfig,
    query: &str,
    app: Option<&str>,
    host: Option<&str>,
    limit: usize,
    json_out: bool,
) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let hits = memory.search_episodes(query, app, host, limit)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&hits)?);
    } else if hits.is_empty() {
        println!("No episodic history matches for {query:?}.");
    } else {
        for hit in hits {
            let r = hit.record;
            println!(
                "#{} [{}] host={} app={} (rank {:.2})\n  {}",
                r.id,
                r.timestamp.to_rfc3339(),
                r.host,
                r.app.as_deref().unwrap_or("-"),
                hit.rank,
                r.summary
            );
            let mut ptrs = Vec::new();
            if let Some(tid) = r.thread_id {
                ptrs.push(format!("thread={tid}"));
            }
            if let Some(pr) = r.pr_url {
                ptrs.push(format!("pr={pr}"));
            }
            if let Some(bid) = r.board_id {
                ptrs.push(format!("board={bid}"));
            }
            if !ptrs.is_empty() {
                println!("  pointers: {}", ptrs.join(", "));
            }
        }
    }
    Ok(())
}

/// Default LaunchAgent label for the macOS Copilot HUD (matches `packaging/macos/build-app.sh`).
pub const DEFAULT_COPILOT_LAUNCH_AGENT_LABEL: &str = "com.syz.agent-desktop-copilot";

/// Lifecycle operation for managing the macOS Copilot HUD LaunchAgent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CopilotLifecycleAction {
    Start,
    Stop,
    Restart,
}

impl CopilotLifecycleAction {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::Stop => "stop",
            Self::Restart => "restart",
        }
    }
}

/// Parsed state of a macOS LaunchAgent from `launchctl print gui/<uid>/<label>`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct LaunchAgentStatus {
    pub loaded: bool,
    pub running: bool,
    pub state: Option<String>,
    pub pid: Option<u32>,
}

/// Structured result returned by `desktop copilot start|stop|restart`.
#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CopilotLifecycleReport {
    pub action: CopilotLifecycleAction,
    pub operation: String,
    pub label: String,
    pub domain: String,
    pub service_target: String,
    pub plist_path: PathBuf,
    pub loaded: bool,
    pub running: bool,
    pub state: Option<String>,
    pub pid: Option<u32>,
    pub message: String,
}

fn validate_local_lifecycle_host(
    action: CopilotLifecycleAction,
    explicit_host: Option<&str>,
) -> Result<()> {
    if let Some(host) = explicit_host
        && !host.trim().eq_ignore_ascii_case("local")
    {
        anyhow::bail!(
            "`desktop copilot {}` only manages the local macOS LaunchAgent; omit `--host` or pass `--host local` (got `{host}`)",
            action.as_str()
        );
    }
    Ok(())
}

#[cfg(any(not(target_os = "macos"), test))]
fn non_macos_lifecycle_error(action: CopilotLifecycleAction) -> anyhow::Error {
    anyhow::anyhow!(
        "`desktop copilot {}` manages the macOS Copilot HUD LaunchAgent ({DEFAULT_COPILOT_LAUNCH_AGENT_LABEL}) and is only supported on macOS.\n\
         On Linux, run `desktop copilot ask \"<prompt>\"` directly (or manage `desktopd` with `systemctl --user`).",
        action.as_str()
    )
}

#[cfg(any(target_os = "macos", test))]
const BOOTOUT_WAIT_POLLS: usize = 30;
#[cfg(any(target_os = "macos", test))]
const BOOTOUT_WAIT_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);
#[cfg(any(target_os = "macos", test))]
const START_WAIT_POLLS: usize = 30;
#[cfg(any(target_os = "macos", test))]
const START_WAIT_INTERVAL: std::time::Duration = std::time::Duration::from_millis(100);
#[cfg(any(target_os = "macos", test))]
const LAUNCHCTL_COMMAND_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(10);
#[cfg(any(target_os = "macos", test))]
const LAUNCHCTL_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(10);
#[cfg(any(target_os = "macos", test))]
const LAUNCHCTL_MAX_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct LaunchctlTarget {
    uid: u32,
    label: String,
    plist_path: PathBuf,
}

#[cfg(any(target_os = "macos", test))]
impl LaunchctlTarget {
    fn domain(&self) -> String {
        format!("gui/{}", self.uid)
    }

    fn service(&self) -> String {
        format!("gui/{}/{}", self.uid, self.label)
    }

    fn print_args(&self) -> Vec<std::ffi::OsString> {
        vec!["print".into(), self.service().into()]
    }

    fn bootstrap_args(&self) -> Vec<std::ffi::OsString> {
        vec![
            "bootstrap".into(),
            self.domain().into(),
            self.plist_path.as_os_str().to_os_string(),
        ]
    }

    fn bootout_args(&self) -> Vec<std::ffi::OsString> {
        vec!["bootout".into(), self.service().into()]
    }

    fn kickstart_args(&self, kill_running: bool) -> Vec<std::ffi::OsString> {
        if kill_running {
            vec!["kickstart".into(), "-k".into(), self.service().into()]
        } else {
            vec!["kickstart".into(), self.service().into()]
        }
    }
}

#[cfg(any(target_os = "macos", test))]
#[derive(Debug, Clone, PartialEq, Eq)]
struct CommandOutput {
    exit_code: Option<i32>,
    stdout: String,
    stderr: String,
}

#[cfg(any(target_os = "macos", test))]
impl CommandOutput {
    fn success(&self) -> bool {
        self.exit_code == Some(0)
    }
}

#[cfg(any(target_os = "macos", test))]
fn resolve_copilot_launch_agent_label(
    copilot_label_env: Option<&str>,
    bundle_id_env: Option<&str>,
) -> Result<String> {
    let label = if let Some(raw) = copilot_label_env.map(str::trim).filter(|s| !s.is_empty()) {
        raw.to_string()
    } else if let Some(bundle) = bundle_id_env.map(str::trim).filter(|s| !s.is_empty()) {
        format!("{bundle}-copilot")
    } else {
        DEFAULT_COPILOT_LAUNCH_AGENT_LABEL.to_string()
    };

    if label.contains('/')
        || label.contains('\\')
        || label.contains("..")
        || label.chars().any(char::is_whitespace)
    {
        anyhow::bail!(
            "invalid Copilot LaunchAgent label {label:?}; must not contain path separators, '..', or whitespace"
        );
    }

    Ok(label)
}

#[cfg(any(target_os = "macos", test))]
fn resolve_launch_agent_plist_path(home_dir: &Path, label: &str) -> PathBuf {
    home_dir
        .join("Library")
        .join("LaunchAgents")
        .join(format!("{label}.plist"))
}

#[cfg(any(target_os = "macos", test))]
fn parse_uid_output(stdout: &str) -> Result<u32> {
    let trimmed = stdout.trim();
    trimmed.parse::<u32>().map_err(|_| {
        anyhow::anyhow!("failed to parse numeric user ID from `id -u` output: {trimmed:?}")
    })
}

#[cfg(any(target_os = "macos", test))]
fn is_launchctl_service_not_found(exit_code: Option<i32>, stderr: &str) -> bool {
    if matches!(exit_code, Some(113) | Some(3)) {
        return true;
    }
    let lower = stderr.to_ascii_lowercase();
    lower.contains("could not find service")
        || lower.contains("no such process")
        || lower.contains("service not found")
}

#[cfg(any(target_os = "macos", test))]
fn is_launchctl_bootout_in_progress(exit_code: Option<i32>, stderr: &str) -> bool {
    exit_code == Some(36)
        || stderr
            .to_ascii_lowercase()
            .contains("operation now in progress")
}

/// Parse top-level `state` and `pid` fields from `launchctl print gui/<uid>/<label>` output.
///
/// `launchctl print` indents top-level service attributes by exactly one leading tab (`\tkey = value`)
/// and opens/closes nested blocks at one leading tab (`\tblock = {` ... `\t}`), while nested entries
/// use two or more tabs. Matching on single-tab structure ignores nested coalition blocks and
/// prevents arbitrary environment variable values (e.g. JSON or multi-line strings containing `{` or
/// `}`) from corrupting block tracking before `pid`.
#[cfg(any(target_os = "macos", test))]
fn parse_launchctl_print_status(stdout: &str) -> LaunchAgentStatus {
    let mut in_service_block = false;
    let mut in_nested_block = false;
    let mut state: Option<String> = None;
    let mut pid: Option<u32> = None;

    for raw_line in stdout.lines() {
        let line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if !in_service_block {
            if !line.starts_with('\t') && line.trim_end().ends_with(" = {") {
                in_service_block = true;
            }
            continue;
        }
        if line == "}" && !in_nested_block {
            break;
        }

        let is_top_level = line.starts_with('\t') && !line.starts_with("\t\t");
        if !is_top_level {
            continue;
        }

        if in_nested_block {
            if line == "\t}" {
                in_nested_block = false;
            }
            continue;
        }

        if line.trim_end().ends_with(" = {") {
            in_nested_block = true;
            continue;
        }

        let trimmed = line.trim();
        if let Some((key, value)) = trimmed.split_once(" = ") {
            match key.trim() {
                "state" if state.is_none() => {
                    let v = value.trim();
                    if !v.is_empty() {
                        state = Some(v.to_string());
                    }
                }
                "pid" if pid.is_none() => {
                    if let Ok(parsed) = value.trim().parse::<u32>() {
                        pid = Some(parsed);
                    }
                }
                _ => {}
            }
        }
    }

    let running = match state.as_deref() {
        Some(s) => s.eq_ignore_ascii_case("running"),
        None => pid.is_some(),
    };

    LaunchAgentStatus {
        loaded: true,
        running,
        state,
        pid,
    }
}

#[cfg(any(target_os = "macos", test))]
fn missing_plist_error(plist_path: &Path) -> anyhow::Error {
    anyhow::anyhow!(
        "Copilot HUD LaunchAgent plist is not installed at {}.\n\
         Install and bootstrap it first by running:\n  ./packaging/macos/build-app.sh --copilot",
        plist_path.display()
    )
}

#[cfg(any(target_os = "macos", test))]
fn format_launchctl_failure(args: &[std::ffi::OsString], out: &CommandOutput) -> anyhow::Error {
    let cmd_display = args
        .iter()
        .map(|a| a.to_string_lossy())
        .collect::<Vec<_>>()
        .join(" ");
    let detail = out.stderr.trim();
    let fallback = out.stdout.trim();
    let msg = if !detail.is_empty() {
        detail
    } else if !fallback.is_empty() {
        fallback
    } else {
        "no output"
    };
    let code = out
        .exit_code
        .map_or_else(|| "signal".to_string(), |c| c.to_string());
    anyhow::anyhow!("`launchctl {cmd_display}` failed (exit {code}): {msg}")
}

#[cfg(any(target_os = "macos", test))]
fn query_launch_agent_status<F>(
    target: &LaunchctlTarget,
    run_launchctl: &mut F,
) -> Result<LaunchAgentStatus>
where
    F: FnMut(&[std::ffi::OsString]) -> Result<CommandOutput>,
{
    let args = target.print_args();
    let out = run_launchctl(&args)?;
    if out.success() {
        Ok(parse_launchctl_print_status(&out.stdout))
    } else if is_launchctl_service_not_found(out.exit_code, &out.stderr) {
        Ok(LaunchAgentStatus::default())
    } else {
        Err(format_launchctl_failure(&args, &out))
    }
}

#[cfg(any(target_os = "macos", test))]
fn build_lifecycle_report(
    action: CopilotLifecycleAction,
    operation: &str,
    target: &LaunchctlTarget,
    status: LaunchAgentStatus,
    message: String,
) -> CopilotLifecycleReport {
    CopilotLifecycleReport {
        action,
        operation: operation.to_string(),
        label: target.label.clone(),
        domain: target.domain(),
        service_target: target.service(),
        plist_path: target.plist_path.clone(),
        loaded: status.loaded,
        running: status.running,
        state: status.state,
        pid: status.pid,
        message,
    }
}

#[cfg(any(target_os = "macos", test))]
fn format_pid_suffix(pid: Option<u32>) -> String {
    pid.map_or_else(String::new, |p| format!(", pid {p}"))
}

#[cfg(any(target_os = "macos", test))]
fn is_launch_agent_ready(status: &LaunchAgentStatus, previous_pid: Option<u32>) -> bool {
    status.loaded
        && status.running
        && match previous_pid {
            Some(old_pid) => status.pid.is_some_and(|p| p != old_pid),
            None => true,
        }
}

#[cfg(any(target_os = "macos", test))]
fn wait_until_running<F>(
    target: &LaunchctlTarget,
    action: CopilotLifecycleAction,
    previous_pid: Option<u32>,
    run_launchctl: &mut F,
    sleep_fn: &mut impl FnMut(std::time::Duration),
) -> Result<LaunchAgentStatus>
where
    F: FnMut(&[std::ffi::OsString]) -> Result<CommandOutput>,
{
    let mut status = query_launch_agent_status(target, run_launchctl)?;
    for _ in 0..START_WAIT_POLLS {
        if is_launch_agent_ready(&status, previous_pid) {
            return Ok(status);
        }
        sleep_fn(START_WAIT_INTERVAL);
        status = query_launch_agent_status(target, run_launchctl)?;
    }

    if is_launch_agent_ready(&status, previous_pid) {
        return Ok(status);
    }

    let state_desc = status.state.as_deref().unwrap_or(if status.loaded {
        "unknown"
    } else {
        "not loaded"
    });
    if let Some(old_pid) = previous_pid
        && status.running
        && status.pid == Some(old_pid)
    {
        anyhow::bail!(
            "timed out waiting for Copilot HUD LaunchAgent ({}) to respawn with a new PID after `desktop copilot {}` (still running pid {old_pid})",
            target.service(),
            action.as_str()
        );
    }
    anyhow::bail!(
        "Copilot HUD LaunchAgent ({}) did not reach running state after `desktop copilot {}` (state={state_desc}); check ~/.local/state/agent-desktop/copilot.err.log",
        target.service(),
        action.as_str()
    )
}

#[cfg(any(target_os = "macos", test))]
fn bootout_and_wait<F>(
    target: &LaunchctlTarget,
    run_launchctl: &mut F,
    sleep_fn: &mut impl FnMut(std::time::Duration),
) -> Result<LaunchAgentStatus>
where
    F: FnMut(&[std::ffi::OsString]) -> Result<CommandOutput>,
{
    let bootout_args = target.bootout_args();
    let out = run_launchctl(&bootout_args)?;
    if !out.success()
        && !is_launchctl_service_not_found(out.exit_code, &out.stderr)
        && !is_launchctl_bootout_in_progress(out.exit_code, &out.stderr)
    {
        return Err(format_launchctl_failure(&bootout_args, &out));
    }

    let mut after = query_launch_agent_status(target, run_launchctl)?;
    for _ in 0..BOOTOUT_WAIT_POLLS {
        if !after.loaded {
            break;
        }
        sleep_fn(BOOTOUT_WAIT_INTERVAL);
        after = query_launch_agent_status(target, run_launchctl)?;
    }
    if after.loaded {
        anyhow::bail!(
            "timed out waiting for Copilot HUD LaunchAgent ({}) to unload after `launchctl bootout`",
            target.service()
        );
    }
    Ok(after)
}

#[cfg(any(target_os = "macos", test))]
fn restart_loaded_launch_agent<F>(
    target: &LaunchctlTarget,
    action: CopilotLifecycleAction,
    previous_pid: Option<u32>,
    allow_not_found_bootstrap: bool,
    run_launchctl: &mut F,
    sleep_fn: &mut impl FnMut(std::time::Duration),
) -> Result<CopilotLifecycleReport>
where
    F: FnMut(&[std::ffi::OsString]) -> Result<CommandOutput>,
{
    let kickstart_args = target.kickstart_args(true);
    match run_launchctl(&kickstart_args) {
        Ok(out) => {
            if !out.success() {
                if allow_not_found_bootstrap
                    && is_launchctl_service_not_found(out.exit_code, &out.stderr)
                {
                    // Agent was unloaded concurrently between `print` and `kickstart -k`.
                    match bootstrap_and_start(target, action, run_launchctl, sleep_fn)? {
                        BootstrapOutcome::Bootstrapped(after)
                        | BootstrapOutcome::AlreadyLoaded(after) => {
                            let msg = format!(
                                "Started Copilot HUD LaunchAgent ({}{}; was not loaded).",
                                target.label,
                                format_pid_suffix(after.pid)
                            );
                            return Ok(build_lifecycle_report(
                                action,
                                "bootstrapped",
                                target,
                                after,
                                msg,
                            ));
                        }
                    }
                }
                return Err(format_launchctl_failure(&kickstart_args, &out));
            }
            let after = wait_until_running(target, action, previous_pid, run_launchctl, sleep_fn)?;
            let msg = format!(
                "Restarted Copilot HUD LaunchAgent ({}{}).",
                target.label,
                format_pid_suffix(after.pid)
            );
            Ok(build_lifecycle_report(
                action,
                "restarted",
                target,
                after,
                msg,
            ))
        }
        Err(kickstart_err) if is_bounded_command_timeout(&kickstart_err) => {
            tracing::warn!(
                service = %target.service(),
                error = %kickstart_err,
                "launchctl kickstart -k timed out; falling back to status check and bootout+bootstrap"
            );
            let post_timeout = query_launch_agent_status(target, run_launchctl).map_err(|err| {
                anyhow::anyhow!(
                    "{kickstart_err}; fallback status check after `launchctl kickstart -k` timeout also failed: {err}"
                )
            })?;
            if is_launch_agent_ready(&post_timeout, previous_pid) {
                let msg = format!(
                    "Restarted Copilot HUD LaunchAgent ({}{}; recovered after launchctl kickstart -k timeout).",
                    target.label,
                    format_pid_suffix(post_timeout.pid)
                );
                return Ok(build_lifecycle_report(
                    action,
                    "restarted",
                    target,
                    post_timeout,
                    msg,
                ));
            }

            let fallback_label = if post_timeout.loaded {
                bootout_and_wait(target, run_launchctl, sleep_fn).map_err(|bootout_err| {
                    anyhow::anyhow!(
                        "{kickstart_err}; fallback `launchctl bootout` failed: {bootout_err}"
                    )
                })?;
                "bootout+bootstrap"
            } else {
                "bootstrap"
            };

            let after = match bootstrap_and_start(target, action, run_launchctl, sleep_fn).map_err(
                |boot_err| {
                    anyhow::anyhow!(
                        "{kickstart_err}; fallback `launchctl bootstrap` failed: {boot_err}"
                    )
                },
            )? {
                BootstrapOutcome::Bootstrapped(after) => after,
                BootstrapOutcome::AlreadyLoaded(loaded) => {
                    if is_launch_agent_ready(&loaded, previous_pid) {
                        loaded
                    } else {
                        if !loaded.running {
                            let ks_args = target.kickstart_args(false);
                            let ks = run_launchctl(&ks_args).map_err(|ks_err| {
                                anyhow::anyhow!(
                                    "{kickstart_err}; fallback `launchctl kickstart` failed: {ks_err}"
                                )
                            })?;
                            if !ks.success() {
                                return Err(anyhow::anyhow!(
                                    "{kickstart_err}; fallback failed: {}",
                                    format_launchctl_failure(&ks_args, &ks)
                                ));
                            }
                        }
                        wait_until_running(target, action, previous_pid, run_launchctl, sleep_fn)
                            .map_err(|wait_err| {
                                anyhow::anyhow!(
                                    "{kickstart_err}; fallback startup check failed: {wait_err}"
                                )
                            })?
                    }
                }
            };
            let msg = format!(
                "Restarted Copilot HUD LaunchAgent ({}{}; via {fallback_label} fallback after launchctl kickstart -k timeout).",
                target.label,
                format_pid_suffix(after.pid)
            );
            Ok(build_lifecycle_report(
                action,
                "restarted",
                target,
                after,
                msg,
            ))
        }
        Err(err) => Err(err),
    }
}

#[cfg(any(target_os = "macos", test))]
enum BootstrapOutcome {
    Bootstrapped(LaunchAgentStatus),
    AlreadyLoaded(LaunchAgentStatus),
}

#[cfg(any(target_os = "macos", test))]
fn bootstrap_and_start<F>(
    target: &LaunchctlTarget,
    action: CopilotLifecycleAction,
    run_launchctl: &mut F,
    sleep_fn: &mut impl FnMut(std::time::Duration),
) -> Result<BootstrapOutcome>
where
    F: FnMut(&[std::ffi::OsString]) -> Result<CommandOutput>,
{
    let bootstrap_args = target.bootstrap_args();
    let out = run_launchctl(&bootstrap_args)?;
    if !out.success() {
        // Reconcile TOCTOU race where another caller bootstrapped the agent concurrently.
        let current = query_launch_agent_status(target, run_launchctl)?;
        if current.loaded {
            return Ok(BootstrapOutcome::AlreadyLoaded(current));
        }
        return Err(format_launchctl_failure(&bootstrap_args, &out));
    }

    let after = query_launch_agent_status(target, run_launchctl)?;
    if after.loaded && after.running {
        return Ok(BootstrapOutcome::Bootstrapped(after));
    }
    if after.loaded && !after.running {
        let kickstart_args = target.kickstart_args(false);
        let ks = run_launchctl(&kickstart_args)?;
        if !ks.success() {
            return Err(format_launchctl_failure(&kickstart_args, &ks));
        }
    }
    let running = wait_until_running(target, action, None, run_launchctl, sleep_fn)?;
    Ok(BootstrapOutcome::Bootstrapped(running))
}

#[cfg(any(target_os = "macos", test))]
fn execute_copilot_launch_agent_action<F>(
    action: CopilotLifecycleAction,
    target: &LaunchctlTarget,
    plist_exists: bool,
    mut run_launchctl: F,
    mut sleep_fn: impl FnMut(std::time::Duration),
) -> Result<CopilotLifecycleReport>
where
    F: FnMut(&[std::ffi::OsString]) -> Result<CommandOutput>,
{
    match action {
        CopilotLifecycleAction::Start => {
            if !plist_exists {
                return Err(missing_plist_error(&target.plist_path));
            }
            let current = query_launch_agent_status(target, &mut run_launchctl)?;
            if !current.loaded {
                match bootstrap_and_start(target, action, &mut run_launchctl, &mut sleep_fn)? {
                    BootstrapOutcome::Bootstrapped(after) => {
                        let msg = format!(
                            "Started Copilot HUD LaunchAgent ({}{}).",
                            target.label,
                            format_pid_suffix(after.pid)
                        );
                        Ok(build_lifecycle_report(
                            action,
                            "bootstrapped",
                            target,
                            after,
                            msg,
                        ))
                    }
                    BootstrapOutcome::AlreadyLoaded(loaded) if loaded.running => {
                        let msg = format!(
                            "Copilot HUD LaunchAgent is already running ({}{}).",
                            target.label,
                            format_pid_suffix(loaded.pid)
                        );
                        Ok(build_lifecycle_report(
                            action,
                            "already_running",
                            target,
                            loaded,
                            msg,
                        ))
                    }
                    BootstrapOutcome::AlreadyLoaded(_) => {
                        let kickstart_args = target.kickstart_args(false);
                        let out = run_launchctl(&kickstart_args)?;
                        if !out.success() {
                            return Err(format_launchctl_failure(&kickstart_args, &out));
                        }
                        let after = wait_until_running(
                            target,
                            action,
                            None,
                            &mut run_launchctl,
                            &mut sleep_fn,
                        )?;
                        let msg = format!(
                            "Started Copilot HUD LaunchAgent ({}{}).",
                            target.label,
                            format_pid_suffix(after.pid)
                        );
                        Ok(build_lifecycle_report(
                            action,
                            "kickstarted",
                            target,
                            after,
                            msg,
                        ))
                    }
                }
            } else if current.running {
                let msg = format!(
                    "Copilot HUD LaunchAgent is already running ({}{}).",
                    target.label,
                    format_pid_suffix(current.pid)
                );
                Ok(build_lifecycle_report(
                    action,
                    "already_running",
                    target,
                    current,
                    msg,
                ))
            } else {
                let kickstart_args = target.kickstart_args(false);
                let out = run_launchctl(&kickstart_args)?;
                if !out.success() {
                    if is_launchctl_service_not_found(out.exit_code, &out.stderr) {
                        // Agent was unloaded concurrently between `print` and `kickstart`.
                        match bootstrap_and_start(
                            target,
                            action,
                            &mut run_launchctl,
                            &mut sleep_fn,
                        )? {
                            BootstrapOutcome::Bootstrapped(after)
                            | BootstrapOutcome::AlreadyLoaded(after) => {
                                let msg = format!(
                                    "Started Copilot HUD LaunchAgent ({}{}).",
                                    target.label,
                                    format_pid_suffix(after.pid)
                                );
                                return Ok(build_lifecycle_report(
                                    action,
                                    "bootstrapped",
                                    target,
                                    after,
                                    msg,
                                ));
                            }
                        }
                    }
                    return Err(format_launchctl_failure(&kickstart_args, &out));
                }
                let after =
                    wait_until_running(target, action, None, &mut run_launchctl, &mut sleep_fn)?;
                let msg = format!(
                    "Started Copilot HUD LaunchAgent ({}{}).",
                    target.label,
                    format_pid_suffix(after.pid)
                );
                Ok(build_lifecycle_report(
                    action,
                    "kickstarted",
                    target,
                    after,
                    msg,
                ))
            }
        }
        CopilotLifecycleAction::Stop => {
            let current = query_launch_agent_status(target, &mut run_launchctl)?;
            if !current.loaded {
                if !plist_exists {
                    return Err(missing_plist_error(&target.plist_path));
                }
                let msg = format!(
                    "Copilot HUD LaunchAgent is already stopped ({}).",
                    target.label
                );
                return Ok(build_lifecycle_report(
                    action,
                    "already_stopped",
                    target,
                    current,
                    msg,
                ));
            }

            let after = bootout_and_wait(target, &mut run_launchctl, &mut sleep_fn)?;

            let msg = if plist_exists {
                format!(
                    "Stopped Copilot HUD LaunchAgent ({}); plist preserved at {}.",
                    target.label,
                    target.plist_path.display()
                )
            } else {
                format!("Stopped Copilot HUD LaunchAgent ({}).", target.label)
            };
            Ok(build_lifecycle_report(
                action,
                "booted_out",
                target,
                after,
                msg,
            ))
        }
        CopilotLifecycleAction::Restart => {
            if !plist_exists {
                return Err(missing_plist_error(&target.plist_path));
            }
            let current = query_launch_agent_status(target, &mut run_launchctl)?;
            if current.loaded {
                restart_loaded_launch_agent(
                    target,
                    action,
                    current.pid,
                    true,
                    &mut run_launchctl,
                    &mut sleep_fn,
                )
            } else {
                match bootstrap_and_start(target, action, &mut run_launchctl, &mut sleep_fn)? {
                    BootstrapOutcome::Bootstrapped(after) => {
                        let msg = format!(
                            "Started Copilot HUD LaunchAgent ({}{}; was not loaded).",
                            target.label,
                            format_pid_suffix(after.pid)
                        );
                        Ok(build_lifecycle_report(
                            action,
                            "bootstrapped",
                            target,
                            after,
                            msg,
                        ))
                    }
                    BootstrapOutcome::AlreadyLoaded(loaded) => restart_loaded_launch_agent(
                        target,
                        action,
                        loaded.pid,
                        false,
                        &mut run_launchctl,
                        &mut sleep_fn,
                    ),
                }
            }
        }
    }
}

#[cfg(any(target_os = "macos", test))]
#[derive(Debug)]
enum BoundedCommandError {
    Spawn {
        cmd: String,
        source: std::io::Error,
    },
    Wait {
        cmd: String,
        source: std::io::Error,
    },
    TimedOut {
        cmd: String,
        timeout: std::time::Duration,
        pid: u32,
    },
}

#[cfg(any(target_os = "macos", test))]
impl std::fmt::Display for BoundedCommandError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Spawn { cmd, source } => write!(f, "failed to execute `{cmd}`: {source}"),
            Self::Wait { cmd, source } => write!(f, "failed waiting for `{cmd}`: {source}"),
            Self::TimedOut { cmd, timeout, pid } => write!(
                f,
                "`{cmd}` timed out after {}ms (killed pid {pid})",
                timeout.as_millis()
            ),
        }
    }
}

#[cfg(any(target_os = "macos", test))]
impl std::error::Error for BoundedCommandError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Spawn { source, .. } | Self::Wait { source, .. } => Some(source),
            Self::TimedOut { .. } => None,
        }
    }
}

#[cfg(any(target_os = "macos", test))]
fn is_bounded_command_timeout(err: &anyhow::Error) -> bool {
    err.chain().any(|cause| {
        matches!(
            cause.downcast_ref::<BoundedCommandError>(),
            Some(BoundedCommandError::TimedOut { .. })
        )
    })
}

#[cfg(any(target_os = "macos", test))]
fn format_command_display(program: &std::ffi::OsStr, args: &[std::ffi::OsString]) -> String {
    let mut parts = Vec::with_capacity(args.len() + 1);
    parts.push(program.to_string_lossy().into_owned());
    for arg in args {
        parts.push(arg.to_string_lossy().into_owned());
    }
    parts.join(" ")
}

/// Drain a child pipe to EOF so the OS pipe buffer can never fill and deadlock the child,
/// while bounding retained memory to `max_bytes`.
#[cfg(any(target_os = "macos", test))]
fn drain_bounded_pipe<R: std::io::Read>(mut reader: R, max_bytes: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if out.len() < max_bytes {
                    let keep = (max_bytes - out.len()).min(n);
                    out.extend_from_slice(&chunk[..keep]);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    out
}

/// Run a subprocess with a bounded wall-clock timeout, draining stdout and stderr concurrently
/// to prevent pipe deadlocks and killing + reaping the child on timeout or wait failure.
#[cfg(any(target_os = "macos", test))]
fn run_command_with_timeout(
    program: &std::ffi::OsStr,
    args: &[std::ffi::OsString],
    timeout: std::time::Duration,
) -> std::result::Result<CommandOutput, BoundedCommandError> {
    use std::process::{Command, Stdio};

    let cmd_display = format_command_display(program, args);
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|source| BoundedCommandError::Spawn {
            cmd: cmd_display.clone(),
            source,
        })?;
    let pid = child.id();

    let stdout_handle = child.stdout.take().map(|stdout| {
        std::thread::spawn(move || drain_bounded_pipe(stdout, LAUNCHCTL_MAX_OUTPUT_BYTES))
    });
    let stderr_handle = child.stderr.take().map(|stderr| {
        std::thread::spawn(move || drain_bounded_pipe(stderr, LAUNCHCTL_MAX_OUTPUT_BYTES))
    });

    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                let now = std::time::Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(BoundedCommandError::TimedOut {
                        cmd: cmd_display,
                        timeout,
                        pid,
                    });
                }
                std::thread::sleep(
                    LAUNCHCTL_POLL_INTERVAL.min(deadline.saturating_duration_since(now)),
                );
            }
            Err(source) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(BoundedCommandError::Wait {
                    cmd: cmd_display,
                    source,
                });
            }
        }
    };

    let stdout = stdout_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();

    Ok(CommandOutput {
        exit_code: status.code(),
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
        stderr: String::from_utf8_lossy(&stderr).into_owned(),
    })
}

#[cfg(target_os = "macos")]
fn current_numeric_uid() -> Result<u32> {
    let args = [std::ffi::OsString::from("-u")];
    let out =
        run_command_with_timeout(std::ffi::OsStr::new("id"), &args, LAUNCHCTL_COMMAND_TIMEOUT)
            .map_err(anyhow::Error::new)?;
    if !out.success() {
        anyhow::bail!("`id -u` failed: {}", out.stderr.trim());
    }
    parse_uid_output(&out.stdout)
}

#[cfg(target_os = "macos")]
fn run_system_launchctl(args: &[std::ffi::OsString]) -> Result<CommandOutput> {
    run_command_with_timeout(
        std::ffi::OsStr::new("launchctl"),
        args,
        LAUNCHCTL_COMMAND_TIMEOUT,
    )
    .map_err(anyhow::Error::new)
}

/// Start, stop, or restart the macOS Copilot HUD LaunchAgent (`com.syz.agent-desktop-copilot`).
#[cfg(target_os = "macos")]
pub fn run_copilot_lifecycle(
    action: CopilotLifecycleAction,
    explicit_host: Option<&str>,
    json_out: bool,
) -> Result<()> {
    validate_local_lifecycle_host(action, explicit_host)?;

    let copilot_label_env = std::env::var("AGENT_DESKTOP_COPILOT_LABEL").ok();
    let bundle_id_env = std::env::var("AGENT_DESKTOP_BUNDLE_ID").ok();
    let label =
        resolve_copilot_launch_agent_label(copilot_label_env.as_deref(), bundle_id_env.as_deref())?;
    let home_dir = dirs::home_dir().ok_or_else(|| {
        anyhow::anyhow!("cannot resolve home directory ($HOME) for LaunchAgent plist path")
    })?;
    let plist_path = resolve_launch_agent_plist_path(&home_dir, &label);
    let uid = current_numeric_uid()?;
    let target = LaunchctlTarget {
        uid,
        label,
        plist_path,
    };
    let plist_exists = target.plist_path.is_file();

    let report = execute_copilot_launch_agent_action(
        action,
        &target,
        plist_exists,
        run_system_launchctl,
        std::thread::sleep,
    )?;

    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!("{}", report.message);
    }
    Ok(())
}

/// Send a non-blocking notification via the running Copilot HUD daemon (OS
/// notification + unread badge/optional toast), falling back to direct OS
/// notification when the HUD daemon is not running.
pub async fn run_notify(
    req: NotificationRequest,
    explicit_host: Option<&str>,
    json_out: bool,
) -> Result<()> {
    validate_local_notify_host(explicit_host)?;
    let clean = sanitize_notification(&req)?;
    #[cfg(unix)]
    {
        let sock = default_hud_control_socket_path();
        if let Ok(resp) =
            send_hud_control_request(&sock, HudControlRequest::notify(req.clone())).await
            && resp.ok
        {
            if json_out {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "delivered": true,
                        "via": "hud_daemon",
                        "title": clean.title,
                        "body": clean.body,
                        "message": resp.message,
                    }))?
                );
            } else {
                println!("{}", resp.message);
            }
            return Ok(());
        }
    }
    let os_res = tokio::task::spawn_blocking(move || send_os_notification(&req))
        .await
        .context("notification task failed")??;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&os_res)?);
    } else if os_res.delivered {
        println!("Notification sent via {}: {}", os_res.backend, clean.title);
    } else {
        println!(
            "Notification failed ({}): {}",
            os_res.backend,
            os_res.warning.as_deref().unwrap_or("unknown error")
        );
    }
    Ok(())
}

/// Schedule a daemon-backed non-blocking reminder persisted in `history.db`.
pub async fn run_reminder_add(
    cfg: &CopilotConfig,
    title: String,
    message: Option<String>,
    in_seconds: Option<i64>,
    at: Option<String>,
    wake_prompt: Option<String>,
    json_out: bool,
) -> Result<()> {
    let clock = Arc::new(SystemClock);
    let fire_at = crate::copilot_mcp::resolve_reminder_fire_at(
        desktop_copilot::Clock::now(clock.as_ref()),
        in_seconds,
        at.as_deref(),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))?;
    let memory = MemoryStore::new(cfg.clone(), clock);
    let rec = memory.add_reminder(ReminderInput {
        title: title.clone(),
        message: message.unwrap_or(title),
        fire_at,
        wake_prompt,
        target_host: None,
    })?;
    #[cfg(unix)]
    let hud_notified = send_hud_control(
        &default_hud_control_socket_path(),
        HudControlAction::RemindersChanged,
    )
    .await
    .is_ok_and(|r| r.ok);
    #[cfg(not(unix))]
    let hud_notified = false;

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "reminder": rec,
                "hud_notified": hud_notified,
            }))?
        );
    } else {
        let wake_note = if rec.wake_prompt.is_some() {
            " [wake]"
        } else {
            ""
        };
        let daemon_note = if hud_notified {
            "HUD daemon notified"
        } else {
            "persisted (start HUD daemon to fire automatically)"
        };
        println!(
            "Scheduled reminder #{}{wake_note} for {} ({daemon_note}): {}",
            rec.id,
            rec.fire_at.to_rfc3339(),
            rec.title
        );
    }
    Ok(())
}

/// List persisted reminders in `history.db`.
pub fn run_reminder_list(
    cfg: &CopilotConfig,
    include_completed: bool,
    limit: usize,
    json_out: bool,
) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let items = memory.list_reminders(include_completed, limit)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&items)?);
    } else if items.is_empty() {
        println!("No reminders scheduled.");
    } else {
        for r in items {
            let wake_tag = if r.wake_prompt.is_some() {
                " [wake]"
            } else {
                ""
            };
            println!(
                "#{} [{}]{wake_tag} at {} · {}: {}",
                r.id,
                r.status,
                r.fire_at.to_rfc3339(),
                r.title,
                r.message
            );
        }
    }
    Ok(())
}

/// Cancel a pending reminder by ID and wake the HUD scheduler.
pub async fn run_reminder_cancel(cfg: &CopilotConfig, id: i64, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let cancelled = memory.cancel_reminder(id)?;
    if cancelled.is_some() {
        #[cfg(unix)]
        let _ = send_hud_control(
            &default_hud_control_socket_path(),
            HudControlAction::RemindersChanged,
        )
        .await;
    }
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "cancelled": cancelled.is_some(),
                "reminder": cancelled,
            }))?
        );
    } else if let Some(rec) = cancelled {
        println!("Cancelled reminder #{} ({}).", rec.id, rec.title);
    } else {
        println!("Reminder #{id} was not pending or does not exist.");
    }
    Ok(())
}

/// List tracked T3 threads in `desk_state.json`.
pub fn run_threads_list(cfg: &CopilotConfig, include_archived: bool, json_out: bool) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let state = memory.load_desk_state()?;
    let items: Vec<_> = state
        .active_threads
        .into_iter()
        .filter(|t| include_archived || !t.archived)
        .collect();
    if json_out {
        println!("{}", serde_json::to_string_pretty(&items)?);
    } else if items.is_empty() {
        println!("No tracked threads.");
    } else {
        for t in items {
            let mut tags = String::new();
            if t.pinned {
                tags.push_str(" [pinned]");
            }
            if t.archived {
                tags.push_str(" [archived]");
            }
            if let Some(env_id) = t.environment_id.as_deref().filter(|s| !s.trim().is_empty()) {
                tags.push_str(&format!(" [env={env_id}]"));
            }
            if t.wake_prompt.is_some() {
                tags.push_str(" [wake]");
            } else if t.notify_on_settle {
                tags.push_str(" [notify]");
            }
            println!(
                "{} [{}]{tags} {} ({}) — {}",
                t.thread_id, t.status, t.project, t.host, t.topic
            );
        }
    }
    Ok(())
}

/// Register/watch a T3 thread with settle notification and optional Copilot wakeup.
#[allow(clippy::too_many_arguments)]
pub async fn run_threads_watch(
    cfg: &CopilotConfig,
    thread_id: &str,
    host: Option<&str>,
    project: Option<&str>,
    topic: Option<&str>,
    status: Option<&str>,
    notify_on_settle: bool,
    wake_prompt: Option<&str>,
    json_out: bool,
) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let watched = memory.watch_thread(
        thread_id,
        host,
        project,
        topic,
        status,
        notify_on_settle,
        wake_prompt,
    )?;
    #[cfg(unix)]
    let _ = send_hud_control(
        &default_hud_control_socket_path(),
        HudControlAction::ThreadsChanged,
    )
    .await;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&watched)?);
    } else {
        println!(
            "Watching {} [{}] (notify={}, wake={}).",
            watched.thread_id,
            watched.status,
            watched.notify_on_settle,
            watched.wake_prompt.is_some()
        );
    }
    Ok(())
}

/// Pin or unpin a tracked T3 thread in `desk_state.json`.
pub async fn run_threads_pin(
    cfg: &CopilotConfig,
    thread_id: &str,
    pinned: bool,
    json_out: bool,
) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let updated = memory.set_thread_pinned(thread_id, pinned)?;
    if updated.is_some() {
        #[cfg(unix)]
        let _ = send_hud_control(
            &default_hud_control_socket_path(),
            HudControlAction::ThreadsChanged,
        )
        .await;
    }
    if json_out {
        println!("{}", serde_json::to_string_pretty(&updated)?);
    } else if let Some(t) = updated {
        println!(
            "{} {} ({}).",
            if pinned { "Pinned" } else { "Unpinned" },
            t.thread_id,
            t.topic
        );
    } else {
        println!("Thread {thread_id:?} not found in desk_state.");
    }
    Ok(())
}

/// Archive or unarchive a tracked T3 thread in `desk_state.json`.
pub async fn run_threads_archive(
    cfg: &CopilotConfig,
    thread_id: &str,
    archived: bool,
    json_out: bool,
) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let updated = memory.set_thread_archived(thread_id, archived)?;
    if updated.is_some() {
        #[cfg(unix)]
        let _ = send_hud_control(
            &default_hud_control_socket_path(),
            HudControlAction::ThreadsChanged,
        )
        .await;
    }
    if json_out {
        println!("{}", serde_json::to_string_pretty(&updated)?);
    } else if let Some(t) = updated {
        println!(
            "{} {} ({}).",
            if archived { "Archived" } else { "Unarchived" },
            t.thread_id,
            t.topic
        );
    } else {
        println!("Thread {thread_id:?} not found in desk_state.");
    }
    Ok(())
}

/// Prune stale/settled non-pinned tracked threads from `desk_state.json`.
pub async fn run_threads_prune(
    cfg: &CopilotConfig,
    max_age_hours: Option<u64>,
    remove_archived: bool,
    json_out: bool,
) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let max_age_secs = max_age_hours.map(|h| h.saturating_mul(3600));
    let report = memory.prune_tracked_threads(max_age_secs, remove_archived)?;
    if !report.archived_ids.is_empty() || !report.removed_ids.is_empty() {
        #[cfg(unix)]
        let _ = send_hud_control(
            &default_hud_control_socket_path(),
            HudControlAction::ThreadsChanged,
        )
        .await;
    }
    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        println!(
            "Pruned desk_state threads: archived={}, removed={}, remaining_active={}, remaining_archived={}.",
            report.archived_ids.len(),
            report.removed_ids.len(),
            report.remaining_active,
            report.remaining_archived
        );
    }
    Ok(())
}

/// Run the always-on Tailscale Fleet Copilot Hub (`desktop copilot hub`).
#[allow(clippy::too_many_arguments)]
pub async fn run_copilot_hub(
    cfg: CopilotConfig,
    bind: Option<String>,
    port: Option<u16>,
    db_path: Option<PathBuf>,
    token_file: Option<String>,
    allow_non_tailscale: bool,
    no_require_tailscale: bool,
) -> Result<()> {
    let mut hub_cfg = cfg.hub.clone();
    hub_cfg.role = HubRole::Hub;
    if let Some(b) = bind {
        hub_cfg.bind = b;
    }
    if let Some(p) = port {
        hub_cfg.port = p;
    }
    if let Some(db) = db_path {
        hub_cfg.db_path = Some(db);
    }
    if let Some(tf) = token_file {
        hub_cfg.token_file = Some(tf);
    }
    if allow_non_tailscale {
        hub_cfg.allow_non_tailscale = true;
    }
    if no_require_tailscale {
        hub_cfg.require_tailscale = false;
    }
    hub_cfg.validate().map_err(|e| anyhow::anyhow!("{e}"))?;

    let effective_db = hub_cfg.effective_db_path(&cfg.memory_dir);
    let clock: Arc<dyn desktop_copilot::Clock> = Arc::new(SystemClock);
    let store = Arc::new(
        HubStore::open(&effective_db, Arc::clone(&clock)).map_err(|e| anyhow::anyhow!("{e}"))?,
    );

    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    tokio::spawn(async move {
        let _ = tokio::signal::ctrl_c().await;
        let _ = shutdown_tx.send(true);
    });

    tracing::info!(
        db = %effective_db.display(),
        bind = %hub_cfg.bind,
        port = hub_cfg.port,
        "starting desktop-copilot fleet hub"
    );
    supervise_hub_http(hub_cfg, store, clock, shutdown_rx)
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))
}

/// Inspect Fleet Copilot Hub / Spoke status, local outbox depth, and peer presence
/// (`desktop copilot fleet status`).
pub async fn run_copilot_fleet_status(
    cfg: &CopilotConfig,
    memory_dir: Option<&Path>,
    json_out: bool,
) -> Result<()> {
    let clock: Arc<dyn desktop_copilot::Clock> = Arc::new(SystemClock);
    let memory = MemoryStore::new(cfg.clone(), clock);
    let last_hub_seq = memory.last_hub_seq().unwrap_or(0);
    let queued_outbox = memory.count_unsynced_outbox().unwrap_or(0);
    let loaded_layers = load_layered_copilot_config(memory_dir)
        .ok()
        .flatten()
        .map(|l| l.loaded_paths)
        .unwrap_or_default();

    let (hub_health, hub_error, peers_presence) = if cfg.hub.role == HubRole::Spoke {
        match HubSyncClient::from_config(cfg) {
            Ok(client) => match client.health().await {
                Ok(h) => {
                    let presence = client
                        .delta(h.hub_seq)
                        .await
                        .map(|d| d.presence)
                        .unwrap_or_default();
                    (Some(h), None, presence)
                }
                Err(err) => (None, Some(err.to_string()), Vec::new()),
            },
            Err(err) => (None, Some(err.to_string()), Vec::new()),
        }
    } else {
        (None, None, Vec::new())
    };

    if json_out {
        let payload = serde_json::json!({
            "role": cfg.hub.role,
            "host_alias": cfg.canonical_host_alias(),
            "hub_url": cfg.hub.normalized_url(),
            "config_layers": loaded_layers,
            "last_hub_seq": last_hub_seq,
            "queued_outbox": queued_outbox,
            "hub_reachable": hub_health.is_some(),
            "hub_health": hub_health,
            "hub_error": hub_error,
            "peers_presence": peers_presence,
        });
        println!("{}", serde_json::to_string_pretty(&payload)?);
        return Ok(());
    }

    println!("Copilot Fleet Status");
    println!("  role:           {}", cfg.hub.role);
    println!(
        "  host_alias:     {}",
        cfg.canonical_host_alias()
            .unwrap_or("(unset — using local)")
    );
    if let Some(url) = cfg.hub.normalized_url() {
        println!("  hub_url:        {url}");
    }
    println!("  last_hub_seq:   {last_hub_seq}");
    println!("  queued_outbox:  {queued_outbox}");
    if !loaded_layers.is_empty() {
        let paths: Vec<String> = loaded_layers
            .iter()
            .map(|p| p.display().to_string())
            .collect();
        println!("  config_layers:  {}", paths.join(" -> "));
    }
    if let Some(h) = hub_health {
        println!(
            "  hub:            online (v{}, hub_seq={}, pending_reminders={}, connected={})",
            h.version,
            h.hub_seq,
            h.pending_reminders,
            if h.connected_hosts.is_empty() {
                "none".to_string()
            } else {
                h.connected_hosts.join(", ")
            }
        );
    } else if let Some(err) = hub_error {
        println!("  hub:            offline ({err})");
    }
    if !peers_presence.is_empty() {
        println!("  peers:");
        for p in peers_presence {
            let state = if !p.online {
                "offline"
            } else if p.screen_locked {
                "online (locked)"
            } else {
                "online (unlocked)"
            };
            println!(
                "    - {} [{}] last_activity={}",
                p.host_alias,
                state,
                p.last_activity_at.to_rfc3339()
            );
        }
    }
    Ok(())
}

/// Run a single deterministic spoke-to-hub sync pass (`desktop copilot fleet sync`).
pub async fn run_copilot_fleet_sync(
    cfg: &CopilotConfig,
    memory_dir: Option<&Path>,
    json_out: bool,
) -> Result<()> {
    if cfg.hub.role != HubRole::Spoke {
        anyhow::bail!(
            "`desktop copilot fleet sync` requires `[hub].role = \"spoke\"` and `[hub].url` in copilot.local.toml"
        );
    }
    let clock: Arc<dyn desktop_copilot::Clock> = Arc::new(SystemClock);
    let memory = Arc::new(MemoryStore::new(cfg.clone(), Arc::clone(&clock)));
    let client = HubSyncClient::from_config(cfg).map_err(|e| anyhow::anyhow!("{e}"))?;
    let shared_path = resolve_shared_config_path(memory_dir);
    let worker = HubSyncWorker::new(cfg.clone(), shared_path, Arc::clone(&memory), clock, client);
    let events = worker
        .sync_once()
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    let last_hub_seq = memory.last_hub_seq().unwrap_or(0);
    let queued_outbox = memory.count_unsynced_outbox().unwrap_or(0);

    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "ok": true,
                "last_hub_seq": last_hub_seq,
                "queued_outbox": queued_outbox,
                "events_count": events.len(),
            }))?
        );
    } else {
        println!(
            "Synced with Fleet Hub (hub_seq={last_hub_seq}, queued_outbox={queued_outbox}, updates={}).",
            events.len()
        );
    }
    Ok(())
}

/// Options for `desktop copilot fleet init`.
#[derive(Debug, Clone, Default)]
pub struct CopilotFleetInitOptions {
    pub role: Option<HubRole>,
    pub hub_url: Option<String>,
    pub host_alias: Option<String>,
    pub token_file: Option<String>,
    pub bind: Option<String>,
    pub port: Option<u16>,
    pub no_require_tailscale: bool,
    pub dry_run: bool,
    pub force: bool,
    pub memory_dir: Option<PathBuf>,
}

/// Structured result of planning or applying `desktop copilot fleet init`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CopilotFleetInitReport {
    pub role: HubRole,
    pub dry_run: bool,
    pub shared_path: PathBuf,
    pub local_path: PathBuf,
    pub migrated_legacy_paths: Vec<PathBuf>,
    pub backup_paths: Vec<PathBuf>,
    pub shared_toml: String,
    pub local_toml: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile_pointer_hint: Option<String>,
}

/// Return `true` when a `profile.md` body contains a `## Key Pointers` section
/// or lines mentioning host-scoped pointers such as `projectId` or `SSH alias`.
#[must_use]
pub fn profile_has_host_specific_pointers(content: &str) -> bool {
    content.lines().any(|line| {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return false;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with('#') && lower.contains("key pointers") {
            return true;
        }
        lower.contains("projectid")
            || lower.contains("project_id")
            || lower.contains("ssh alias")
            || lower.contains("ssh_alias")
    })
}

/// Inspect `profile_path` when enrolling a Fleet Copilot spoke and return a
/// concise non-blocking reminder if it contains sections or lines that may hold
/// unlabeled host-specific pointers.
#[must_use]
pub fn detect_profile_host_pointer_hint(profile_path: &Path) -> Option<String> {
    let raw = std::fs::read_to_string(profile_path).ok()?;
    if !profile_has_host_specific_pointers(&raw) {
        return None;
    }
    Some(format!(
        "{} appears to contain a `## Key Pointers` section or `projectId`/`SSH alias` entries; because `profile.md` is synced across your fleet, keep host-specific pointers explicitly host-labeled (e.g. `HostA -> HostB SSH: ...`) or let `[fleet_meta]` and automatic `known_t3_projects_by_host` manage them.",
        profile_path.display()
    ))
}

fn validate_fleet_hub_url(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    let rest = trimmed
        .strip_prefix("http://")
        .or_else(|| trimmed.strip_prefix("https://"))
        .ok_or_else(|| {
            anyhow::anyhow!("invalid --hub-url {raw:?}: URL must start with http:// or https://")
        })?;
    if trimmed.chars().any(|c| c.is_whitespace() || c.is_control()) {
        anyhow::bail!(
            "invalid --hub-url {raw:?}: URL must not contain whitespace or control characters"
        );
    }
    let host_part = rest.split('/').next().unwrap_or("");
    if host_part.is_empty() {
        anyhow::bail!("invalid --hub-url {raw:?}: missing host");
    }
    Ok(trimmed.trim_end_matches('/').to_string())
}

fn read_toml_table_if_exists(path: &Path) -> Result<Option<toml::Table>> {
    if !path.is_file() {
        return Ok(None);
    }
    let raw = std::fs::read_to_string(path)
        .with_context(|| format!("failed reading {}", path.display()))?;
    let tbl: toml::Table =
        toml::from_str(&raw).with_context(|| format!("failed parsing {}", path.display()))?;
    Ok(Some(tbl))
}

fn write_private_toml_atomic(path: &Path, content: &str) -> Result<()> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed creating {}", parent.display()))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("copilot.toml");
    let tmp = path.with_file_name(format!(".{file_name}.tmp.{}", std::process::id()));
    std::fs::write(&tmp, content.as_bytes())
        .with_context(|| format!("failed writing {}", tmp.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))
            .with_context(|| format!("failed setting 0600 permissions on {}", tmp.display()))?;
    }
    std::fs::rename(&tmp, path).map_err(|err| {
        let _ = std::fs::remove_file(&tmp);
        anyhow::anyhow!(
            "failed moving {} to {}: {err}",
            tmp.display(),
            path.display()
        )
    })
}

/// Core testable implementation of `desktop copilot fleet init`: validates flags, splits any
/// legacy `copilot.toml` into `copilot.shared.toml` + `copilot.local.toml`, applies `[hub]`
/// overrides, validates the merged `CopilotConfig`, and atomically writes files + `.bak` rename
/// unless `opts.dry_run` is `true`.
pub fn plan_and_apply_fleet_init(opts: &CopilotFleetInitOptions) -> Result<CopilotFleetInitReport> {
    let role = opts.role.unwrap_or_else(|| {
        if opts.hub_url.is_some() {
            HubRole::Spoke
        } else {
            HubRole::Standalone
        }
    });

    let hub_url = opts
        .hub_url
        .as_deref()
        .map(validate_fleet_hub_url)
        .transpose()?;

    let host_alias = if let Some(raw) = opts.host_alias.as_deref() {
        let validated =
            validate_target_host(raw).map_err(|e| anyhow::anyhow!("invalid --host-alias: {e}"))?;
        if validated.eq_ignore_ascii_case("active") {
            anyhow::bail!(
                "invalid --host-alias {raw:?}: \"active\" is reserved for follow-me routing; pick a unique host alias (e.g. \"mac-a\")"
            );
        }
        if validated.eq_ignore_ascii_case("local") {
            anyhow::bail!(
                "invalid --host-alias {raw:?}: \"local\" is ambiguous across a fleet; pick a unique host alias (e.g. \"mac-a\")"
            );
        }
        Some(validated)
    } else {
        None
    };

    let token_file = if let Some(raw) = opts.token_file.as_deref() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            anyhow::bail!("--token-file must not be empty");
        }
        Some(trimmed.to_string())
    } else {
        None
    };

    let bind = if let Some(raw) = opts.bind.as_deref() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            anyhow::bail!("--bind must not be empty");
        }
        if !trimmed.eq_ignore_ascii_case("tailscale") {
            trimmed.parse::<std::net::IpAddr>().map_err(|err| {
                anyhow::anyhow!(
                    "invalid --bind {raw:?}: expected \"tailscale\" or an IP address ({err})"
                )
            })?;
        }
        Some(trimmed.to_string())
    } else {
        None
    };

    if opts.port == Some(0) {
        anyhow::bail!("--port must be within 1..=65535");
    }

    let paths = resolve_copilot_config_paths(opts.memory_dir.as_deref());
    let mut legacy_sources = Vec::new();
    let mut legacy_merged = toml::Table::new();
    if let Some(ref mem_legacy) = paths.legacy_in_memory_dir
        && let Some(tbl) = read_toml_table_if_exists(mem_legacy)?
    {
        merge_toml_tables(&mut legacy_merged, tbl);
        legacy_sources.push(mem_legacy.clone());
    }
    if let Some(tbl) = read_toml_table_if_exists(&paths.legacy_path)? {
        merge_toml_tables(&mut legacy_merged, tbl);
        legacy_sources.push(paths.legacy_path.clone());
    }

    let existing_shared = read_toml_table_if_exists(&paths.shared_path)?;
    let existing_local = read_toml_table_if_exists(&paths.local_path)?;

    if !opts.force
        && let Some(toml::Value::Table(existing_hub)) =
            existing_local.as_ref().and_then(|t| t.get("hub"))
    {
        let mut conflicts = Vec::new();
        if let Some(cur) = existing_hub.get("role").and_then(toml::Value::as_str)
            && !cur.eq_ignore_ascii_case(role.as_str())
        {
            conflicts.push(format!("hub.role ({cur:?} -> {:?})", role.as_str()));
        }
        if let Some(ref new_url) = hub_url
            && let Some(cur) = existing_hub.get("url").and_then(toml::Value::as_str)
            && cur.trim().trim_end_matches('/') != new_url.as_str()
        {
            conflicts.push(format!("hub.url ({cur:?} -> {new_url:?})"));
        }
        if let Some(ref new_alias) = host_alias
            && let Some(cur) = existing_hub.get("host_alias").and_then(toml::Value::as_str)
            && cur.trim() != new_alias.as_str()
        {
            conflicts.push(format!("hub.host_alias ({cur:?} -> {new_alias:?})"));
        }
        if let Some(ref new_tf) = token_file
            && let Some(cur) = existing_hub.get("token_file").and_then(toml::Value::as_str)
            && cur.trim() != new_tf.as_str()
        {
            conflicts.push(format!("hub.token_file ({cur:?} -> {new_tf:?})"));
        }
        if let Some(ref new_bind) = bind
            && let Some(cur) = existing_hub.get("bind").and_then(toml::Value::as_str)
            && cur.trim() != new_bind.as_str()
        {
            conflicts.push(format!("hub.bind ({cur:?} -> {new_bind:?})"));
        }
        if let Some(new_port) = opts.port
            && let Some(cur) = existing_hub.get("port").and_then(toml::Value::as_integer)
            && cur != i64::from(new_port)
        {
            conflicts.push(format!("hub.port ({cur} -> {new_port})"));
        }
        if opts.no_require_tailscale
            && existing_hub
                .get("require_tailscale")
                .and_then(toml::Value::as_bool)
                == Some(true)
        {
            conflicts.push("hub.require_tailscale (true -> false)".to_string());
        }
        if !conflicts.is_empty() {
            anyhow::bail!(
                "refusing to overwrite conflicting [hub] settings in {}: {} (re-run with --force to overwrite)",
                paths.local_path.display(),
                conflicts.join(", ")
            );
        }
    }

    let (planned_shared, mut planned_local) = if !legacy_sources.is_empty() {
        let (legacy_shared, legacy_local) = split_legacy_copilot_toml(&legacy_merged);
        let shared = match existing_shared {
            Some(existing) if opts.force => {
                let mut out = existing;
                merge_toml_tables(&mut out, legacy_shared);
                out
            }
            Some(existing) => {
                let mut out = legacy_shared;
                merge_toml_tables(&mut out, existing);
                out
            }
            None => legacy_shared,
        };
        let local = match existing_local {
            Some(existing) if opts.force => {
                let mut out = existing;
                merge_toml_tables(&mut out, legacy_local);
                out
            }
            Some(existing) => {
                let mut out = legacy_local;
                merge_toml_tables(&mut out, existing);
                out
            }
            None => legacy_local,
        };
        (shared, local)
    } else {
        (
            existing_shared.unwrap_or_default(),
            existing_local.unwrap_or_default(),
        )
    };

    let hub_entry = planned_local
        .entry("hub".to_string())
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    if !hub_entry.is_table() {
        *hub_entry = toml::Value::Table(toml::Table::new());
    }
    let hub_tbl = hub_entry
        .as_table_mut()
        .expect("hub entry initialized as TOML table");
    hub_tbl.insert(
        "role".to_string(),
        toml::Value::String(role.as_str().to_string()),
    );
    if let Some(url) = hub_url {
        hub_tbl.insert("url".to_string(), toml::Value::String(url));
    }
    if let Some(alias) = host_alias {
        hub_tbl.insert("host_alias".to_string(), toml::Value::String(alias));
    }
    if let Some(tf) = token_file {
        hub_tbl.insert("token_file".to_string(), toml::Value::String(tf));
    }
    if let Some(b) = bind {
        hub_tbl.insert("bind".to_string(), toml::Value::String(b));
    } else if role == HubRole::Hub && !hub_tbl.contains_key("bind") {
        hub_tbl.insert(
            "bind".to_string(),
            toml::Value::String("tailscale".to_string()),
        );
    }
    if let Some(p) = opts.port {
        hub_tbl.insert("port".to_string(), toml::Value::Integer(i64::from(p)));
    } else if role == HubRole::Hub && !hub_tbl.contains_key("port") {
        hub_tbl.insert(
            "port".to_string(),
            toml::Value::Integer(i64::from(DEFAULT_HUB_PORT)),
        );
    }
    if opts.no_require_tailscale {
        hub_tbl.insert("require_tailscale".to_string(), toml::Value::Boolean(false));
    }

    if role == HubRole::Spoke
        && hub_tbl
            .get("url")
            .and_then(toml::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_none()
    {
        anyhow::bail!(
            "`--role spoke` requires `--hub-url <URL>` (or an existing `[hub].url` in {})",
            paths.local_path.display()
        );
    }

    // Validate the planned merged config in memory before writing anything to disk.
    let mut merged_preview = planned_shared.clone();
    merge_toml_tables(&mut merged_preview, planned_local.clone());
    let merged_serialized =
        toml::to_string(&merged_preview).context("failed serializing merged config preview")?;
    let mut preview_cfg: CopilotConfig =
        toml::from_str(&merged_serialized).context("planned fleet config failed to parse")?;
    if let Some(ref dir) = opts.memory_dir {
        let rerooted = CopilotConfig::with_memory_dir(dir);
        preview_cfg.memory_dir = rerooted.memory_dir;
        preview_cfg.profile_path = rerooted.profile_path;
        preview_cfg.playbooks_dir = rerooted.playbooks_dir;
        preview_cfg.desk_state_path = rerooted.desk_state_path;
        preview_cfg.history_db_path = rerooted.history_db_path;
    }
    preview_cfg
        .validate()
        .map_err(|e| anyhow::anyhow!("planned fleet config failed validation: {e}"))?;

    let shared_body = if planned_shared.is_empty() {
        String::new()
    } else {
        toml::to_string_pretty(&planned_shared).context("failed formatting copilot.shared.toml")?
    };
    let shared_toml = format!(
        "# Synced Fleet Copilot shared preferences (managed by desktop copilot fleet)\n{shared_body}"
    );
    let local_body =
        toml::to_string_pretty(&planned_local).context("failed formatting copilot.local.toml")?;
    let local_toml = format!(
        "# Host-local Fleet Copilot overrides (never synced across machines)\n{local_body}"
    );

    let backup_paths: Vec<PathBuf> = legacy_sources
        .iter()
        .map(|p| {
            let mut os = p.as_os_str().to_os_string();
            os.push(".bak");
            PathBuf::from(os)
        })
        .collect();

    if !opts.dry_run {
        write_private_toml_atomic(&paths.shared_path, &shared_toml)?;
        write_private_toml_atomic(&paths.local_path, &local_toml)?;
        for (src, dst) in legacy_sources.iter().zip(backup_paths.iter()) {
            std::fs::rename(src, dst).with_context(|| {
                format!(
                    "failed renaming legacy config {} -> {}",
                    src.display(),
                    dst.display()
                )
            })?;
        }

        // Verify the final layered config on disk loads and validates cleanly.
        let loaded = load_layered_copilot_config(opts.memory_dir.as_deref())
            .map_err(|e| anyhow::anyhow!("post-init config reload failed: {e}"))?
            .ok_or_else(|| anyhow::anyhow!("post-init config reload returned no config files"))?;
        loaded
            .config
            .validate()
            .map_err(|e| anyhow::anyhow!("post-init config validation failed: {e}"))?;
    }

    let profile_pointer_hint = if role == HubRole::Spoke {
        detect_profile_host_pointer_hint(&preview_cfg.profile_path)
    } else {
        None
    };

    Ok(CopilotFleetInitReport {
        role,
        dry_run: opts.dry_run,
        shared_path: paths.shared_path,
        local_path: paths.local_path,
        migrated_legacy_paths: legacy_sources,
        backup_paths,
        shared_toml,
        local_toml,
        profile_pointer_hint,
    })
}

/// CLI handler for `desktop copilot fleet init`.
pub fn run_copilot_fleet_init(opts: &CopilotFleetInitOptions, json_out: bool) -> Result<()> {
    let report = plan_and_apply_fleet_init(opts)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    if report.dry_run {
        println!("Dry run (no files modified) — planned Fleet Copilot configuration:");
        println!(
            "\n=== {} ===\n{}",
            report.shared_path.display(),
            report.shared_toml
        );
        println!(
            "=== {} ===\n{}",
            report.local_path.display(),
            report.local_toml
        );
        for (src, dst) in report
            .migrated_legacy_paths
            .iter()
            .zip(report.backup_paths.iter())
        {
            println!(
                "Would rename legacy config: {} -> {}",
                src.display(),
                dst.display()
            );
        }
        if let Some(ref hint) = report.profile_pointer_hint {
            println!("Hint: {hint}");
        }
        return Ok(());
    }

    println!(
        "Initialized Fleet Copilot configuration (role={}):",
        report.role
    );
    println!("  shared: {}", report.shared_path.display());
    println!("  local:  {}", report.local_path.display());
    for (src, dst) in report
        .migrated_legacy_paths
        .iter()
        .zip(report.backup_paths.iter())
    {
        println!("  backup: {} -> {}", src.display(), dst.display());
    }
    if let Some(ref hint) = report.profile_pointer_hint {
        println!("Hint: {hint}");
    }
    Ok(())
}

/// List recently persisted background events stored in `history.db` (`events`
/// table) for post-hoc investigation.
pub fn run_memory_events(
    cfg: &CopilotConfig,
    kind: Option<&str>,
    thread_id: Option<&str>,
    limit: usize,
    json_out: bool,
) -> Result<()> {
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let events = memory.list_recent_events(kind, thread_id, limit)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&events)?);
    } else if events.is_empty() {
        println!("No persisted background events recorded.");
    } else {
        for ev in events {
            let transition = match (ev.previous_status.as_deref(), ev.status.as_deref()) {
                (Some(prev), Some(curr)) => format!(" ({prev} -> {curr})"),
                (None, Some(curr)) => format!(" ({curr})"),
                _ => String::new(),
            };
            println!(
                "#{} [{}] {} via {}{}\n  {}",
                ev.id,
                ev.timestamp.to_rfc3339(),
                ev.kind,
                ev.source,
                transition,
                ev.summary,
            );
        }
    }
    Ok(())
}

fn validate_memory_recent_args(since_id: Option<i64>, limit: usize) -> Result<()> {
    if limit == 0 || limit > MAX_RECENT_EPISODES_LIMIT {
        anyhow::bail!(
            "--limit must be between 1 and {MAX_RECENT_EPISODES_LIMIT} (got {limit}); pass a value in 1..={MAX_RECENT_EPISODES_LIMIT}"
        );
    }
    if let Some(id) = since_id
        && id < 0
    {
        anyhow::bail!(
            "--since-id must be >= 0 (got {id}); omit --since-id or pass a non-negative episode ID"
        );
    }
    Ok(())
}

fn format_recent_episode_line(record: &desktop_copilot::EpisodicRecord) -> String {
    let hhmm = record.timestamp.format("%H:%M");
    let app = record
        .app
        .as_deref()
        .map(|a| desktop_proto::sanitize_text(a, MAX_RECENT_EPISODE_APP_CHARS))
        .filter(|a| !a.is_empty())
        .unwrap_or_else(|| "-".to_string());
    let summary = desktop_proto::sanitize_text(&record.summary, MAX_RECENT_EPISODE_SUMMARY_CHARS);
    let summary_display = if summary.is_empty() {
        "(no summary)".to_string()
    } else {
        summary
    };
    format!("#{} [{hhmm}] {app} · {summary_display}", record.id)
}

/// List recent episodic history records in compact 1-line-per-episode format
/// (or full structured JSON with `--json`), ordered oldest-to-newest.
pub fn run_memory_recent(
    cfg: &CopilotConfig,
    since_id: Option<i64>,
    limit: usize,
    json_out: bool,
) -> Result<()> {
    validate_memory_recent_args(since_id, limit)?;
    let memory = MemoryStore::new(cfg.clone(), Arc::new(SystemClock));
    let episodes = memory.recent_episodes(since_id, limit)?;
    if json_out {
        println!("{}", serde_json::to_string_pretty(&episodes)?);
    } else if episodes.is_empty() {
        match since_id {
            Some(id) => println!("No episodic history recorded after #{id}."),
            None => println!("No episodic history recorded."),
        }
    } else {
        for episode in &episodes {
            println!("{}", format_recent_episode_line(episode));
        }
    }
    Ok(())
}

/// Non-macOS fallback for `desktop copilot start|stop|restart`.
#[cfg(not(target_os = "macos"))]
pub fn run_copilot_lifecycle(
    action: CopilotLifecycleAction,
    explicit_host: Option<&str>,
    _json_out: bool,
) -> Result<()> {
    validate_local_lifecycle_host(action, explicit_host)?;
    Err(non_macos_lifecycle_error(action))
}

/// Structured result returned by `desktop copilot notify`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CopilotNotifyReport {
    pub sent: bool,
    pub platform: &'static str,
    pub title: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
    pub body: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sound: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SanitizedNotification {
    title: String,
    subtitle: Option<String>,
    body: String,
}

fn sanitize_notification_fields(
    title: &str,
    body: &str,
    subtitle: Option<&str>,
) -> Result<SanitizedNotification> {
    let clean_title = desktop_proto::sanitize_text(title, MAX_NOTIFICATION_TITLE_CHARS);
    if clean_title.is_empty() {
        anyhow::bail!(
            "notification `--title` must not be empty after sanitization; provide a non-empty title"
        );
    }
    let clean_body = desktop_proto::sanitize_text(body, MAX_NOTIFICATION_BODY_CHARS);
    if clean_body.is_empty() {
        anyhow::bail!(
            "notification `--body` must not be empty after sanitization; provide a non-empty message body"
        );
    }
    let clean_subtitle = subtitle
        .map(|s| desktop_proto::sanitize_text(s, MAX_NOTIFICATION_SUBTITLE_CHARS))
        .filter(|s| !s.is_empty());

    Ok(SanitizedNotification {
        title: clean_title,
        subtitle: clean_subtitle,
        body: clean_body,
    })
}

/// Build safe `/usr/bin/osascript` argv parameters for a native macOS
/// Notification Center banner.
///
/// All user-supplied strings are sanitized (control/bidi characters stripped,
/// whitespace collapsed, length capped) and passed strictly as positional
/// `argv` items after `--` into a static `on run argv` AppleScript handler —
/// zero string interpolation and zero shell invocation.
pub fn build_osascript_notify_args(
    title: &str,
    body: &str,
    subtitle: Option<&str>,
    sound: bool,
) -> Result<Vec<String>> {
    let clean = sanitize_notification_fields(title, body, subtitle)?;
    Ok(build_osascript_notify_args_from_sanitized(&clean, sound))
}

fn build_osascript_notify_args_from_sanitized(
    clean: &SanitizedNotification,
    sound: bool,
) -> Vec<String> {
    let script = match (clean.subtitle.is_some(), sound) {
        (false, false) => {
            "on run argv\n    display notification (item 1 of argv) with title (item 2 of argv)\nend run"
        }
        (true, false) => {
            "on run argv\n    display notification (item 1 of argv) with title (item 2 of argv) subtitle (item 3 of argv)\nend run"
        }
        (false, true) => {
            "on run argv\n    display notification (item 1 of argv) with title (item 2 of argv) sound name \"Glass\"\nend run"
        }
        (true, true) => {
            "on run argv\n    display notification (item 1 of argv) with title (item 2 of argv) subtitle (item 3 of argv) sound name \"Glass\"\nend run"
        }
    };

    let mut args = Vec::with_capacity(6);
    args.push("-e".to_string());
    args.push(script.to_string());
    args.push("--".to_string());
    args.push(clean.body.clone());
    args.push(clean.title.clone());
    if let Some(sub) = &clean.subtitle {
        args.push(sub.clone());
    }
    args
}

#[cfg(test)]
fn escape_pango_markup(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

#[cfg(test)]
fn build_linux_notify_args_from_sanitized(clean: &SanitizedNotification) -> Vec<String> {
    let message = match &clean.subtitle {
        Some(sub) => format!(
            "{} — {}",
            escape_pango_markup(sub),
            escape_pango_markup(&clean.body)
        ),
        None => escape_pango_markup(&clean.body),
    };
    vec![
        "--app-name=AgentDesktop".to_string(),
        "--".to_string(),
        clean.title.clone(),
        message,
    ]
}

#[cfg(any(target_os = "macos", test))]
#[derive(Debug)]
enum NotifyCommandError {
    NotFound,
    Spawn(std::io::Error),
    TimedOut,
    Cancelled,
    Failed {
        exit_code: Option<i32>,
        stderr: String,
    },
}

#[cfg(any(target_os = "macos", test))]
fn run_notify_command_with_timeout(
    program: &str,
    args: &[String],
    timeout: std::time::Duration,
    cancel: Option<&AtomicBool>,
) -> std::result::Result<(), NotifyCommandError> {
    use std::io::Read as _;
    use std::process::{Command, Stdio};

    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|err| {
            if err.kind() == std::io::ErrorKind::NotFound {
                NotifyCommandError::NotFound
            } else {
                NotifyCommandError::Spawn(err)
            }
        })?;

    let deadline = std::time::Instant::now() + timeout;
    let status = loop {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            let _ = child.kill();
            let _ = child.wait();
            return Err(NotifyCommandError::Cancelled);
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                let now = std::time::Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(NotifyCommandError::TimedOut);
                }
                let remaining = deadline.saturating_duration_since(now);
                std::thread::sleep(NOTIFY_POLL_INTERVAL.min(remaining));
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(NotifyCommandError::Spawn(err));
            }
        }
    };

    if status.success() {
        return Ok(());
    }

    let mut stderr_buf = Vec::new();
    if let Some(stderr) = child.stderr.take() {
        let _ = stderr.take(4096).read_to_end(&mut stderr_buf);
    }
    Err(NotifyCommandError::Failed {
        exit_code: status.code(),
        stderr: String::from_utf8_lossy(&stderr_buf).trim().to_string(),
    })
}

#[cfg(any(target_os = "macos", test))]
fn format_notify_command_error(
    program: &str,
    err: NotifyCommandError,
    not_found_hint: &str,
    runtime_hint: &str,
) -> anyhow::Error {
    match err {
        NotifyCommandError::NotFound => anyhow::anyhow!("{not_found_hint}"),
        NotifyCommandError::Spawn(io_err) => {
            anyhow::anyhow!("failed to execute `{program}`: {io_err}")
        }
        NotifyCommandError::TimedOut => anyhow::anyhow!(
            "desktop notification timed out after {}s waiting for `{program}`; {runtime_hint}",
            NOTIFY_COMMAND_TIMEOUT.as_secs()
        ),
        NotifyCommandError::Cancelled => {
            anyhow::anyhow!("desktop notification cancelled while waiting for `{program}`")
        }
        NotifyCommandError::Failed { exit_code, stderr } => {
            let code = exit_code.map_or_else(|| "signal".to_string(), |c| c.to_string());
            if stderr.is_empty() {
                anyhow::anyhow!("`{program}` failed (exit {code}); {runtime_hint}")
            } else {
                anyhow::anyhow!("`{program}` failed (exit {code}): {stderr} ({runtime_hint})")
            }
        }
    }
}

fn validate_local_notify_host(explicit_host: Option<&str>) -> Result<()> {
    if let Some(host) = explicit_host
        && !host.trim().eq_ignore_ascii_case("local")
    {
        anyhow::bail!(
            "`desktop copilot notify` only sends local OS notifications; omit `--host` or pass `--host local` (got `{host}`)"
        );
    }
    Ok(())
}

/// Dispatch a quiet native macOS Notification Center banner via
/// `/usr/bin/osascript` using safe positional `argv` parameters (zero shell
/// invocation and zero AppleScript string interpolation) without opening or
/// interrupting the Copilot HUD window.
#[cfg(target_os = "macos")]
pub fn send_macos_notification(
    title: &str,
    body: &str,
    subtitle: Option<&str>,
    sound: bool,
) -> Result<CopilotNotifyReport> {
    send_macos_notification_with_cancel(title, body, subtitle, sound, None)
}

#[cfg(target_os = "macos")]
fn send_macos_notification_with_cancel(
    title: &str,
    body: &str,
    subtitle: Option<&str>,
    sound: bool,
    cancel: Option<&AtomicBool>,
) -> Result<CopilotNotifyReport> {
    let clean = sanitize_notification_fields(title, body, subtitle)?;
    let args = build_osascript_notify_args_from_sanitized(&clean, sound);
    run_notify_command_with_timeout("/usr/bin/osascript", &args, NOTIFY_COMMAND_TIMEOUT, cancel)
        .map_err(|err| {
            format_notify_command_error(
                "/usr/bin/osascript",
                err,
                "failed to execute `/usr/bin/osascript` for macOS notification: binary not found",
                "ensure Notification Center is available in this GUI session",
            )
        })?;
    Ok(CopilotNotifyReport {
        sent: true,
        platform: "macos",
        title: clean.title,
        subtitle: clean.subtitle,
        body: clean.body,
        sound: sound.then(|| DEFAULT_MACOS_NOTIFICATION_SOUND.to_string()),
    })
}

/// Parse an opt-in boolean environment variable for background `ThreadWatcher`
/// OS notification pings (`1`, `true`, `yes`, `on` — case-insensitive).
/// Defaults to `false` when unset, empty, or unrecognized.
#[must_use]
pub fn watcher_notifications_enabled_from(val: Option<&str>) -> bool {
    val.map(str::trim).is_some_and(|raw| {
        raw.eq_ignore_ascii_case("1")
            || raw.eq_ignore_ascii_case("true")
            || raw.eq_ignore_ascii_case("yes")
            || raw.eq_ignore_ascii_case("on")
    })
}

/// Returns whether opt-in native OS notifications for terminal `ThreadWatcher`
/// transitions are enabled (`DESKTOP_COPILOT_NOTIFY_ON_COMPLETE`).
#[cfg(any(target_os = "macos", test))]
#[must_use]
fn watcher_notifications_enabled() -> bool {
    let val = std::env::var(WATCHER_NOTIFY_ON_COMPLETE_ENV).ok();
    watcher_notifications_enabled_from(val.as_deref())
}

/// Returns `true` when a `ThreadWatcher` status transition enters a terminal or
/// explicit user-attention state (`completed`, `done`, `failed`, `error`,
/// `blocked`, `needs_input`, `awaiting_approval`, `permission_required`, etc.)
/// from a different prior status. Transient `"waiting"` stays quiet.
#[must_use]
pub fn should_notify_for_watcher_event(previous_status: &str, status: &str) -> bool {
    let prev = previous_status.trim();
    let curr = status.trim();
    if curr.is_empty() || prev.eq_ignore_ascii_case(curr) {
        return false;
    }
    matches!(
        curr.to_ascii_lowercase().as_str(),
        "completed"
            | "complete"
            | "done"
            | "finished"
            | "failed"
            | "error"
            | "errored"
            | "blocked"
            | "waiting_for_user"
            | "needs_input"
            | "awaiting_approval"
            | "permission_required"
            | "attention"
    )
}

/// Format `(title, subtitle, body)` for a quiet background macOS Notification
/// Center banner from a `ThreadWatcher` event.
#[cfg(any(target_os = "macos", test))]
fn format_watcher_os_notification(
    ev: &desktop_copilot::WatcherEvent,
) -> (String, Option<String>, String) {
    let status_clean = desktop_proto::sanitize_text(&ev.status, 32);
    let title = {
        let raw = desktop_proto::sanitize_text(&ev.title, MAX_NOTIFICATION_TITLE_CHARS);
        if raw.is_empty() {
            if status_clean.is_empty() {
                "Copilot thread update".to_string()
            } else {
                format!("T3 thread {status_clean}")
            }
        } else {
            raw
        }
    };
    let subtitle = {
        let proj = desktop_proto::sanitize_text(&ev.project, 64);
        let host = desktop_proto::sanitize_text(&ev.host, 32);
        if !proj.is_empty() && !host.is_empty() && !host.eq_ignore_ascii_case("local") {
            Some(format!("{proj} ({host})"))
        } else if !proj.is_empty() {
            Some(proj)
        } else if !host.is_empty() && !host.eq_ignore_ascii_case("local") {
            Some(host)
        } else {
            None
        }
    };
    let body = {
        let notif = desktop_proto::sanitize_text(&ev.notification, MAX_NOTIFICATION_BODY_CHARS);
        if !notif.is_empty() {
            notif
        } else {
            let topic = desktop_proto::sanitize_text(&ev.topic, MAX_NOTIFICATION_BODY_CHARS);
            if !topic.is_empty() {
                topic
            } else if !status_clean.is_empty() {
                format!("Thread status: {status_clean}")
            } else {
                "Background thread updated".to_string()
            }
        }
    };
    (title, subtitle, body)
}

/// Build a silent native OS notification + HUD unread-badge request for a
/// `ThreadWatcher` settle/attention event.
#[cfg(any(target_os = "macos", test))]
fn build_watcher_os_notification_request(
    ev: &desktop_copilot::WatcherEvent,
) -> NotificationRequest {
    let (title, subtitle, body) = format_watcher_os_notification(ev);
    NotificationRequest {
        title,
        body,
        subtitle,
        sound: false,
        toast: false,
        badge: true,
    }
}

/// Build a quiet HUD badge-only update for background `ThreadWatcher` events so
/// incoming thread status updates never inject text into or disrupt the user's
/// HUD chat transcript.
#[cfg(target_os = "macos")]
fn build_watcher_hud_live_update(
    is_working: bool,
    context_tokens: u64,
    cached_tokens: u64,
    tracked_threads: usize,
) -> desktop_macos::hud::HudLiveUpdate {
    desktop_macos::hud::HudLiveUpdate {
        working: is_working,
        context_tokens: Some(context_tokens),
        cached_tokens: Some(cached_tokens),
        tracked_threads: Some(tracked_threads),
        ..desktop_macos::hud::HudLiveUpdate::default()
    }
}

/// Parse a user-facing hotkey string (e.g. `"option+space"`, `"alt+space"`,
/// `"ctrl+option+space"`, `"cmd+shift+space"`) into macOS [`desktop_macos::hud::HudHotkey`].
#[cfg(target_os = "macos")]
pub fn parse_hud_hotkey(combo: &str) -> Result<desktop_macos::hud::HudHotkey> {
    let parsed = desktop_proto::parse_key_combo(combo, true)
        .map_err(|err| anyhow::anyhow!("invalid --hotkey {combo:?}: {err}"))?;
    Ok(desktop_macos::hud::HudHotkey {
        key_code: parsed.key.macos_keycode(),
        command: parsed.modifiers.cmd,
        option: parsed.modifiers.alt,
        control: parsed.modifiers.ctrl,
        shift: parsed.modifiers.shift,
    })
}

/// Parse a user-facing `[stt].hotkey` value into [`desktop_macos::hud::HudVoiceTrigger`],
/// supporting double-tap bare modifier gestures (`"double_option"`, `"double_alt"`,
/// `"option+option"`, `"double_command"`, `"double_control"`, `"double_shift"`) as well as
/// standard modifier+key combinations.
#[cfg(target_os = "macos")]
pub fn parse_hud_voice_trigger(raw: &str) -> Result<desktop_macos::hud::HudVoiceTrigger> {
    use desktop_copilot::{DoubleTapModifier, parse_double_tap_modifier_hotkey};
    use desktop_macos::hud::{HudModifierKey, HudVoiceTrigger};

    if let Some(mod_key) = parse_double_tap_modifier_hotkey(raw) {
        let hud_mod = match mod_key {
            DoubleTapModifier::Option => HudModifierKey::Option,
            DoubleTapModifier::Command => HudModifierKey::Command,
            DoubleTapModifier::Control => HudModifierKey::Control,
            DoubleTapModifier::Shift => HudModifierKey::Shift,
        };
        return Ok(HudVoiceTrigger::DoubleTapModifier(hud_mod));
    }
    parse_hud_hotkey(raw).map(HudVoiceTrigger::KeyCombo)
}

#[cfg(target_os = "macos")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HudCommandTtsAction {
    /// Leave TTS untouched.
    None,
    /// Pause playback and silence current/queued audio without advancing `generation`
    /// (preserves an in-flight Copilot turn's upcoming `<spoken>` reply while mic is open).
    PauseAndSilenceCurrent,
    /// Full barge-in advancing `generation` (drops both active audio and future clauses
    /// from the interrupted/stopped turn).
    BargeIn,
}

#[cfg(target_os = "macos")]
fn classify_mac_hud_command_tts_action(
    cmd: &desktop_macos::hud::HudCommand,
    active_model: &str,
    stt_enabled: bool,
    dictation_enabled: bool,
) -> (HudCommandTtsAction, bool) {
    use desktop_macos::hud::HudCommand as MacHudCommand;

    let triggers_barge_in = matches!(
        cmd,
        MacHudCommand::Submit(_)
            | MacHudCommand::ResetContext
            | MacHudCommand::StopActiveTurn
            | MacHudCommand::RestartHud
            | MacHudCommand::Quit
            | MacHudCommand::BargeInTts
            | MacHudCommand::SetTtsEnabled(false)
    );
    let triggers_mic_pause_silence = match cmd {
        MacHudCommand::StartVoiceInput { .. } => stt_enabled,
        MacHudCommand::StartDictation { .. } => dictation_enabled,
        _ => false,
    };
    let interrupts_turn = match cmd {
        MacHudCommand::Submit(_)
        | MacHudCommand::ResetContext
        | MacHudCommand::StopActiveTurn
        | MacHudCommand::RestartHud
        | MacHudCommand::Quit => true,
        MacHudCommand::SetTtsEnabled(_)
        | MacHudCommand::BargeInTts
        | MacHudCommand::StartVoiceInput { .. }
        | MacHudCommand::StartDictation { .. }
        | MacHudCommand::SetVoiceAutoStop(_)
        | MacHudCommand::StopVoiceInput
        | MacHudCommand::CancelVoiceInput
        | MacHudCommand::ClearDictationHistory => false,
        MacHudCommand::SelectModel(slug) => !slug.trim().eq_ignore_ascii_case(active_model),
    };
    let tts_action = if triggers_barge_in || interrupts_turn {
        HudCommandTtsAction::BargeIn
    } else if triggers_mic_pause_silence {
        HudCommandTtsAction::PauseAndSilenceCurrent
    } else {
        HudCommandTtsAction::None
    };
    (tts_action, interrupts_turn)
}

#[cfg(target_os = "macos")]
fn to_macos_insert_method(cfg: &DictationConfig) -> desktop_macos::TextInsertMethod {
    match cfg.insert_method {
        DictationInsertMethod::Paste => desktop_macos::TextInsertMethod::Paste {
            restore_clipboard: cfg.restore_clipboard,
            settle_ms: cfg.paste_settle_ms,
        },
        DictationInsertMethod::Type => desktop_macos::TextInsertMethod::Type,
    }
}

/// Resolve the runtime macOS dictation trigger from `[dictation]` config, falling back to
/// `Double-Control` (`⌃⌃`) on unparseable values and returning `None` with a warning if it
/// conflicts with the active HUD toggle hotkey (including `--hotkey` CLI overrides) or the
/// active Copilot voice hotkey.
#[cfg(target_os = "macos")]
fn resolve_dictation_trigger(
    cfg: &DictationConfig,
    hud_hotkey: desktop_macos::hud::HudHotkey,
    voice_hotkey: Option<desktop_macos::hud::HudVoiceTrigger>,
    stt_enabled: bool,
) -> Option<desktop_macos::hud::HudVoiceTrigger> {
    use desktop_macos::hud::HudVoiceTrigger;

    if !cfg.enabled {
        return None;
    }
    let combo = cfg.hotkey.as_deref()?;
    let parsed = match parse_hud_voice_trigger(combo) {
        Ok(trigger) => trigger,
        Err(err) => {
            tracing::warn!(
                hotkey = combo,
                error = %err,
                "invalid [dictation].hotkey in copilot.toml; falling back to default Double-Control"
            );
            HudVoiceTrigger::default_dictation()
        }
    };

    if parsed == HudVoiceTrigger::KeyCombo(hud_hotkey) {
        tracing::warn!(
            shortcut = %parsed.display_shortcut(),
            "disabling [dictation].hotkey because it conflicts with Copilot HUD toggle hotkey"
        );
        return None;
    }
    if stt_enabled && voice_hotkey == Some(parsed) {
        tracing::warn!(
            shortcut = %parsed.display_shortcut(),
            "disabling [dictation].hotkey because it conflicts with Copilot voice hotkey"
        );
        return None;
    }
    Some(parsed)
}

/// Launch the native macOS Menu-Bar + Floating Copilot HUD on the main thread,
/// bridged to a background multi-thread Tokio runtime hosting a warm persistent
/// [`AgyStreamSession`] and the zero-token [`desktop_copilot::ThreadWatcher`].
///
/// On Linux and other non-macOS platforms, prints a clear message explaining
/// that the native HUD is macOS-only and suggests `desktop copilot ask`.
#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments)]
pub fn run_hud(
    socket: PathBuf,
    fleet: PathBuf,
    cfg: CopilotConfig,
    cli_overrides: CopilotConfigOverrides,
    host: String,
    hotkey_override: Option<String>,
    cwd_override: Option<PathBuf>,
) -> Result<()> {
    use desktop_macos::hud::{
        HudCommand as MacHudCommand, HudConfig, HudHandle, HudHotkey, HudVoiceMode,
        HudVoiceTrigger, run_hud_main_loop,
    };

    let hotkey = match hotkey_override {
        Some(combo) => parse_hud_hotkey(&combo)?,
        None => match cfg.hotkey.as_deref() {
            Some(combo) => match parse_hud_hotkey(combo) {
                Ok(parsed) => parsed,
                Err(err) => {
                    tracing::warn!(
                        hotkey = combo,
                        error = %err,
                        "invalid hotkey in copilot.toml; falling back to default Option+Space"
                    );
                    HudHotkey::default()
                }
            },
            None => HudHotkey::default(),
        },
    };
    let voice_hotkey = match cfg.stt.hotkey.as_deref() {
        Some(combo) => match parse_hud_voice_trigger(combo) {
            Ok(parsed) => Some(parsed),
            Err(err) => {
                tracing::warn!(
                    hotkey = combo,
                    error = %err,
                    "invalid [stt].hotkey in copilot.toml; falling back to default Double-Option"
                );
                Some(HudVoiceTrigger::default_voice())
            }
        },
        None => None,
    };
    let voice_mode = match cfg.stt.mode {
        desktop_copilot::SttInputMode::Hybrid => HudVoiceMode::Hybrid,
        desktop_copilot::SttInputMode::Toggle => HudVoiceMode::Toggle,
        desktop_copilot::SttInputMode::PushToTalk => HudVoiceMode::PushToTalk,
    };
    let dictation_hotkey =
        resolve_dictation_trigger(&cfg.dictation, hotkey, voice_hotkey, cfg.stt.enabled);
    let dictation_mode = match cfg.dictation.mode {
        desktop_copilot::SttInputMode::Hybrid => HudVoiceMode::Hybrid,
        desktop_copilot::SttInputMode::Toggle => HudVoiceMode::Toggle,
        desktop_copilot::SttInputMode::PushToTalk => HudVoiceMode::PushToTalk,
    };

    let ready_hint = format!("{host} ready");
    let hud_config = HudConfig {
        hotkey,
        voice_hotkey,
        voice_mode,
        stt_enabled: cfg.stt.enabled,
        dictation_hotkey,
        dictation_mode,
        dictation_enabled: cfg.dictation.enabled,
        ready_hint,
        tts_enabled: cfg.tts.enabled,
        sandbox_bypass: cfg.effective_sandbox_mode().is_bypass(),
        ..HudConfig::default()
    };

    let hud_handle = HudHandle::new();
    let (cmd_tx, cmd_rx) = std::sync::mpsc::channel::<MacHudCommand>();
    let (wid_tx, wid_rx) = tokio::sync::mpsc::unbounded_channel::<Vec<u32>>();
    desktop_macos::hud::set_hud_window_ids_hook(move |wids| {
        let _ = wid_tx.send(wids);
    });

    let worker_hud = hud_handle.clone();
    std::thread::Builder::new()
        .name("desktop-copilot-hud-rt".into())
        .spawn(move || {
            let rt = match tokio::runtime::Builder::new_multi_thread()
                .enable_all()
                .build()
            {
                Ok(rt) => rt,
                Err(err) => {
                    tracing::error!(error = %err, "failed to start Tokio runtime for copilot HUD");
                    worker_hud.shutdown();
                    return;
                }
            };
            rt.block_on(run_hud_coordinator(
                socket,
                fleet,
                cfg,
                cli_overrides,
                host,
                cwd_override,
                worker_hud,
                cmd_rx,
                wid_rx,
            ));
        })?;

    run_hud_main_loop(hud_config, cmd_tx);
}

/// Reload `copilot.toml` from disk on soft reload using the exact CLI
/// [`CopilotConfigOverrides`] that started the HUD, so removing or disabling
/// `copilot.toml` settings (including `unsafe_skip_permissions = false`) takes
/// effect cleanly while preserving all explicit CLI flags (`--memory-dir`,
/// `--model`, `--effort`, `--agy-bin`, `--unsafe-skip-permissions`). Falls back
/// safely to `current_cfg` on syntax or validation errors.
#[cfg(any(target_os = "macos", test))]
fn reload_copilot_config_from_disk(
    current_cfg: &CopilotConfig,
    cli_overrides: &CopilotConfigOverrides,
) -> CopilotConfig {
    match build_copilot_config(cli_overrides.clone()) {
        Ok(loaded) => {
            tracing::info!(
                model = %loaded.model,
                effort = %loaded.default_effort,
                sandbox_mode = %loaded.effective_sandbox_mode(),
                sandbox_allow_count = loaded.sandbox_allow.len(),
                "reloaded copilot configuration"
            );
            loaded
        }
        Err(err) => {
            tracing::warn!(
                error = %err,
                "failed reloading copilot.toml; keeping previous config"
            );
            current_cfg.clone()
        }
    }
}

#[cfg(any(test, target_os = "macos"))]
#[derive(Debug, Clone, PartialEq, Eq)]
enum SttTranscriptAction {
    IgnoreEmpty,
    IgnoreFiller(String),
    AutoSubmit(String),
    PopulateComposer(String),
}

#[cfg(any(test, target_os = "macos"))]
fn decide_stt_transcript_action(
    raw_text: &str,
    auto_submit: bool,
    filter_filler_utterances: bool,
) -> SttTranscriptAction {
    let text = raw_text.trim();
    if text.is_empty() {
        return SttTranscriptAction::IgnoreEmpty;
    }
    if filter_filler_utterances && desktop_copilot::is_trivial_filler_utterance(text) {
        return SttTranscriptAction::IgnoreFiller(text.to_string());
    }
    if auto_submit {
        SttTranscriptAction::AutoSubmit(text.to_string())
    } else {
        SttTranscriptAction::PopulateComposer(text.to_string())
    }
}

#[cfg(any(test, target_os = "macos"))]
fn should_warn_tts_waiting_on_loading_worker(
    voice_mode: bool,
    metrics: &desktop_copilot::TtsTurnMetricsSnapshot,
    tts_loading: bool,
    tts_worker_loaded: bool,
    tts_playback_paused: bool,
) -> bool {
    voice_mode
        && !tts_playback_paused
        && metrics.tts_clauses_enqueued > metrics.tts_clauses_synthesized
        && (tts_loading || !tts_worker_loaded)
}

#[cfg(target_os = "macos")]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
async fn run_hud_coordinator(
    socket: PathBuf,
    fleet: PathBuf,
    cfg: CopilotConfig,
    cli_overrides: CopilotConfigOverrides,
    host: String,
    cwd_override: Option<PathBuf>,
    hud: desktop_macos::hud::HudHandle,
    cmd_rx: std::sync::mpsc::Receiver<desktop_macos::hud::HudCommand>,
    mut wid_rx: tokio::sync::mpsc::UnboundedReceiver<Vec<u32>>,
) {
    use std::collections::VecDeque;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, AtomicUsize};

    use desktop_copilot::{
        BoardHostThreadRunner, CopilotError, ReminderScheduler, SttController, SttPhase, SttTarget,
        ThreadWatcher, TtsController, WatcherConfig, count_active_tracked_threads,
    };
    use desktop_macos::hud::{
        HudCommand as MacHudCommand, HudLiveUpdate, HudShutdownAction, HudSttPhase, HudSttTarget,
    };

    const MAX_PENDING_WAKEUPS: usize = 8;

    #[derive(Debug, Clone)]
    struct WakeupTurn {
        title: String,
        prompt: String,
    }

    let client = Arc::new(DesktopClient::new_with_fleet(
        socket.clone(),
        fleet.clone(),
        "copilot-hud",
    ));
    // Dedicated out-of-band control client so Stop / overlay clear never block behind
    // an in-flight local UDS RPC holding `client`'s connection mutex.
    let control_client = Arc::new(DesktopClient::new_with_fleet(
        socket.clone(),
        fleet.clone(),
        "copilot-hud-ctrl",
    ));
    // Dedicated persistent local UDS client strictly for HUD window capture-exclusion sync so
    // exclusion refreshes never contend with emergency `Stop` RPCs on `control_client`, and
    // transient startup/restart failures retry with bounded backoff while the HUD is visible.
    let exclusion_client = DesktopClient::new_with_fleet(socket, fleet, "copilot-hud-excl");
    let excl_task = tokio::spawn(async move {
        let mut desired: Vec<u32> = Vec::new();
        let mut pending_sync = false;
        let mut retry_delay = std::time::Duration::from_millis(250);
        loop {
            if !pending_sync {
                let Some(mut latest) = wid_rx.recv().await else {
                    break;
                };
                while let Ok(next) = wid_rx.try_recv() {
                    latest = next;
                }
                desired = latest;
                pending_sync = true;
                retry_delay = std::time::Duration::from_millis(250);
            }

            let window_ids = desired.clone();
            let res = tokio::time::timeout(
                std::time::Duration::from_secs(3),
                exclusion_client.call(
                    Some("local"),
                    RpcMethod::SetExcludedWindows(desktop_proto::ExcludeWindowsParams {
                        window_ids,
                    }),
                ),
            )
            .await;
            match res {
                Ok(Ok(_)) => {
                    pending_sync = false;
                    retry_delay = std::time::Duration::from_millis(250);
                }
                Ok(Err(err)) => {
                    tracing::debug!(
                        error = %err,
                        "best-effort HUD capture exclusion update failed"
                    );
                    if desired.is_empty() {
                        pending_sync = false;
                    } else {
                        tokio::select! {
                            maybe_next = wid_rx.recv() => {
                                let Some(mut latest) = maybe_next else {
                                    break;
                                };
                                while let Ok(next) = wid_rx.try_recv() {
                                    latest = next;
                                }
                                desired = latest;
                                retry_delay = std::time::Duration::from_millis(250);
                            }
                            () = tokio::time::sleep(retry_delay) => {
                                retry_delay = (retry_delay * 2).min(std::time::Duration::from_secs(2));
                            }
                        }
                    }
                }
                Err(_) => {
                    tracing::debug!("best-effort HUD capture exclusion update timed out");
                    if desired.is_empty() {
                        pending_sync = false;
                    } else {
                        tokio::select! {
                            maybe_next = wid_rx.recv() => {
                                let Some(mut latest) = maybe_next else {
                                    break;
                                };
                                while let Ok(next) = wid_rx.try_recv() {
                                    latest = next;
                                }
                                desired = latest;
                                retry_delay = std::time::Duration::from_millis(250);
                            }
                            () = tokio::time::sleep(retry_delay) => {
                                retry_delay = (retry_delay * 2).min(std::time::Duration::from_secs(2));
                            }
                        }
                    }
                }
            }
        }
        if !desired.is_empty() {
            let _ = tokio::time::timeout(
                std::time::Duration::from_millis(300),
                exclusion_client.call(
                    Some("local"),
                    RpcMethod::SetExcludedWindows(desktop_proto::ExcludeWindowsParams::default()),
                ),
            )
            .await;
        }
    });

    let mut active_cfg = cfg;
    let clock = Arc::new(SystemClock);
    let memory = Arc::new(MemoryStore::new(active_cfg.clone(), clock.clone()));
    if let Err(err) = memory.ensure_layout() {
        tracing::warn!(error = %err, "failed materializing copilot memory layout at HUD startup");
    }
    let persisted_model = if cli_overrides.model.is_none() {
        memory
            .load_desk_state()
            .ok()
            .and_then(|ds| ds.preferred_model)
    } else {
        None
    };
    let runner = Arc::new(BoardHostThreadRunner::from_config(&active_cfg));

    let watcher_stop = Arc::new(AtomicBool::new(false));
    let notify_semaphore = Arc::new(tokio::sync::Semaphore::new(
        MAX_CONCURRENT_WATCHER_NOTIFICATIONS,
    ));
    let dispatch_hud_notification = {
        let notify_semaphore = Arc::clone(&notify_semaphore);
        let notify_stop = Arc::clone(&watcher_stop);
        move |hud_handle: &desktop_macos::hud::HudHandle, req: NotificationRequest| {
            if let Ok(clean) = sanitize_notification(&req) {
                if req.badge {
                    hud_handle.increment_unread_badge();
                }
                if req.toast {
                    hud_handle.show_toast(&clean.title, &clean.body);
                }
                if let Ok(permit) = Arc::clone(&notify_semaphore).try_acquire_owned() {
                    let cancel = Arc::clone(&notify_stop);
                    tokio::task::spawn_blocking(move || {
                        let _permit = permit;
                        if let Err(err) =
                            desktop_copilot::send_os_notification_with_cancel(&req, Some(&cancel))
                        {
                            tracing::debug!(error = %err, "background OS notification failed");
                        }
                    });
                } else {
                    tracing::debug!(
                        title = %clean.title,
                        "skipped background OS notification because concurrent notification limit was reached"
                    );
                }
            }
        }
    };
    let watcher = ThreadWatcher::new(
        memory.clone(),
        runner,
        clock.clone(),
        WatcherConfig {
            show_guide_callout: false,
            overlay_host: Some(host.clone()),
            local_host_alias: active_cfg.canonical_host_alias().map(ToString::to_string),
            local_environment_id: active_cfg
                .local_t3_environment_id()
                .map(ToString::to_string),
            poll_remote_hosts: active_cfg.hub.role != HubRole::Spoke,
            ..WatcherConfig::default()
        },
    )
    .with_desktop_transport(client.clone());
    let watcher_notifier = watcher.notifier();
    let (watcher_handle, mut watcher_events) = watcher.spawn(watcher_stop.clone());

    // Optional offline-first Fleet Hub spoke worker (`role = "spoke"`). Never blocks HUD startup.
    let hub_stop = Arc::new(AtomicBool::new(false));
    let (hub_handle, mut hub_deliveries) = if active_cfg.hub.role == HubRole::Spoke {
        match HubSyncClient::from_config(&active_cfg) {
            Ok(hub_client) => {
                let shared_path = resolve_shared_config_path(cli_overrides.memory_dir.as_deref());
                let worker = HubSyncWorker::new(
                    active_cfg.clone(),
                    shared_path,
                    memory.clone(),
                    clock.clone(),
                    hub_client,
                );
                let (h, rx) = worker.spawn(hub_stop.clone());
                (Some(h), Some(rx))
            }
            Err(err) => {
                tracing::warn!(%err, "failed initializing Fleet Hub spoke client; continuing offline local-only");
                (None, None)
            }
        }
    } else {
        (None, None)
    };

    // Single-owner reminder scheduling: in Spoke mode the Hub schedules reminders once
    // and delivers fired events over the NDJSON stream; Standalone mode runs local scheduler.
    let reminder_stop = Arc::new(AtomicBool::new(false));
    let (reminder_notifier, reminder_handle, mut reminder_events) = if hub_handle.is_none() {
        let reminder_scheduler = ReminderScheduler::new(memory.clone(), clock.clone());
        let notifier = reminder_scheduler.notifier();
        let (handle, rx) = reminder_scheduler.spawn(reminder_stop.clone());
        (Some(notifier), Some(handle), Some(rx))
    } else {
        (None, None, None)
    };

    let control_sock_path = default_hud_control_socket_path();

    let prompt_gate = Arc::new(PermissionPromptGate::default());
    let interrupt_epoch = Arc::new(AtomicU64::new(0));
    let active_turn_stop_shared: Arc<Mutex<Option<Arc<AtomicBool>>>> = Arc::new(Mutex::new(None));

    // OmniVoice 4-bit MLX TTS controller (0 MB RAM when muted; pre-warmed in background when
    // enabled so Turn 1 speaks immediately without waiting on cold model load).
    // Subscribe BEFORE triggering `prewarm()` so initial `loading` and fast-failure events
    // cannot be missed.
    let tts = TtsController::new(active_cfg.tts.clone());
    let hub_notifier_for_session = hub_handle
        .as_ref()
        .map(desktop_copilot::HubSyncHandle::notifier);
    let make_session = |cfg_for_session: &CopilotConfig| {
        let mcp_servers: Vec<McpServerSpec> =
            build_copilot_mcp_server_spec(cfg_for_session, &control_sock_path)
                .into_iter()
                .collect();
        let mut sess =
            AgyStreamSession::new(cfg_for_session.clone(), clock.clone(), memory.clone())
                .with_mcp_servers(mcp_servers)
                .with_permission_handler(make_hud_permission_handler(
                    hud.clone(),
                    Arc::clone(&prompt_gate),
                    Arc::clone(&interrupt_epoch),
                    Arc::clone(&tts),
                ));
        if let Some(ref notifier) = hub_notifier_for_session {
            sess = sess.with_hub_sync_notifier(Arc::clone(notifier));
        }
        Arc::new(sess)
    };

    let mut session = make_session(&active_cfg);
    let tts_echo_task = {
        let mut echo_rx = tts.echo_guard().subscribe();
        let mut status_rx = tts.subscribe_status();
        let mut last_error_seq = status_rx.borrow().error_seq;
        let hud_ref = hud.clone();
        let tts_ref = Arc::clone(&tts);
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    res = echo_rx.changed() => {
                        if res.is_err() {
                            break;
                        }
                        let speaking = *echo_rx.borrow_and_update();
                        let status = status_rx.borrow().clone();
                        hud_ref.set_tts_runtime_state(
                            tts_ref.is_enabled(),
                            status.loading,
                            speaking || (!status.loading && status.synthesizing),
                        );
                    }
                    res = status_rx.changed() => {
                        if res.is_err() {
                            break;
                        }
                        let status = status_rx.borrow_and_update().clone();
                        let speaking = *echo_rx.borrow();
                        let enabled = tts_ref.is_enabled();
                        hud_ref.set_tts_runtime_state(
                            enabled,
                            status.loading,
                            speaking || (!status.loading && status.synthesizing),
                        );
                        if status.error_seq > last_error_seq {
                            last_error_seq = status.error_seq;
                            if enabled && let Some(err) = status.last_error {
                                hud_ref.show_toast("Voice TTS failed", &err);
                            }
                        }
                    }
                }
            }
        })
    };
    if active_cfg.tts.enabled {
        tts.prewarm();
    }
    // SenseVoice INT8 + Silero VAD STT controller: zero idle CPU (mic stays closed until
    // activated), lazy ONNX model load on first activation, automatic idle unload, and
    // lock-free TTS echo gating via `tts.echo_guard()`.
    let (stt, mut stt_transcript_rx) = SttController::new(active_cfg.stt.clone(), tts.echo_guard());
    let stt_status_task = {
        let mut status_rx = stt.subscribe_status();
        let mut last_error_seq = status_rx.borrow().error_seq;
        let hud_ref = hud.clone();
        let tts_for_stt = Arc::clone(&tts);
        tokio::spawn(async move {
            loop {
                if status_rx.changed().await.is_err() {
                    break;
                }
                let status = status_rx.borrow_and_update().clone();
                let stt_active = matches!(
                    status.phase,
                    SttPhase::Loading | SttPhase::Listening | SttPhase::Transcribing
                );
                if stt_active {
                    tts_for_stt.set_playback_paused(true);
                } else {
                    // Yield once so `run_hud_coordinator`'s `stt_transcript_rx` arm can run
                    // `tts.barge_in()` on `AutoSubmit` before deferred TTS clauses resume.
                    tokio::task::yield_now().await;
                    if status_rx.borrow().phase == SttPhase::Idle {
                        tts_for_stt.set_playback_paused(false);
                    }
                }
                let hud_phase = match status.phase {
                    SttPhase::Idle => HudSttPhase::Idle,
                    SttPhase::Loading => HudSttPhase::Loading,
                    SttPhase::Listening => HudSttPhase::Listening,
                    SttPhase::Transcribing => HudSttPhase::Transcribing,
                };
                let hud_target = match status.target {
                    SttTarget::Copilot => HudSttTarget::Copilot,
                    SttTarget::Dictation => HudSttTarget::Dictation,
                };
                hud_ref.set_stt_state_with_target(hud_phase, status.rms_level, hud_target);
                if status.error_seq > last_error_seq {
                    last_error_seq = status.error_seq;
                    if let Some(err) = status.last_error {
                        let toast_title = match status.last_error_target {
                            SttTarget::Copilot => "Voice input failed",
                            SttTarget::Dictation => "Dictation failed",
                        };
                        hud_ref.show_toast(toast_title, &err);
                    }
                }
            }
        })
    };
    // Serialize standalone dictation cursor insertions through a single FIFO worker so back-to-back
    // utterances never race on NSPasteboard save/restore or interleave typed CGEvents, while
    // persisting every utterance to `dictation-history.jsonl` and updating the HUD menu bar.
    let dictation_history_store = Arc::new(Mutex::new(DictationHistoryStore::from_config(
        &active_cfg.dictation,
        None,
    )));
    let (dictation_insert_tx, mut dictation_insert_rx) = tokio::sync::mpsc::unbounded_channel::<(
        String,
        DictationInsertMethod,
        desktop_macos::TextInsertMethod,
    )>();
    let dictation_insert_task = {
        let hud_ref = hud.clone();
        let history_shared = Arc::clone(&dictation_history_store);
        tokio::spawn(async move {
            while let Some((insert_text, cfg_method, insert_method)) =
                dictation_insert_rx.recv().await
            {
                let store = history_shared
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clone();
                let text_for_worker = insert_text.clone();
                let res = tokio::task::spawn_blocking(move || {
                    let outcome = desktop_macos::insert_dictated_text_at_cursor(
                        &text_for_worker,
                        insert_method,
                    );
                    let delivery = match outcome.kind {
                        desktop_macos::DictationInsertOutcomeKind::Inserted => {
                            DictationDeliveryStatus::Inserted
                        }
                        desktop_macos::DictationInsertOutcomeKind::KeptOnClipboard => {
                            DictationDeliveryStatus::KeptOnClipboard
                        }
                        desktop_macos::DictationInsertOutcomeKind::Failed => {
                            DictationDeliveryStatus::Failed
                        }
                    };
                    let save_res = store.record(NewDictationEntry {
                        text: text_for_worker,
                        app: outcome.target.app_name.clone(),
                        bundle_id: outcome.target.bundle_id.clone(),
                        window_title: outcome.target.window_title.clone(),
                        delivery,
                        insert_method: Some(cfg_method),
                        detail: Some(outcome.detail.clone()),
                    });
                    (outcome, save_res, store)
                })
                .await;

                match res {
                    Ok((outcome, save_res, store)) => {
                        let saved_to_history = match &save_res {
                            Ok(Some(_)) => {
                                sync_hud_dictation_history(&hud_ref, &store);
                                true
                            }
                            Ok(None) => false,
                            Err(err) => {
                                tracing::warn!(
                                    error = %err,
                                    "failed persisting standalone dictation history entry"
                                );
                                false
                            }
                        };
                        match outcome.kind {
                            desktop_macos::DictationInsertOutcomeKind::Inserted => {}
                            desktop_macos::DictationInsertOutcomeKind::KeptOnClipboard => {
                                tracing::info!(
                                    app = ?outcome.target.app_name,
                                    role = ?outcome.target.focused_role,
                                    saved_to_history,
                                    "no text input focused during dictation; kept text on clipboard"
                                );
                                let preview = format_dictation_preview(&insert_text, 72);
                                hud_ref.show_toast(
                                    "Dictation copied (no input focused)",
                                    &format!("{preview} — Press ⌘V to paste"),
                                );
                            }
                            desktop_macos::DictationInsertOutcomeKind::Failed => {
                                let err_msg =
                                    outcome.error.as_deref().unwrap_or(outcome.detail.as_str());
                                tracing::warn!(
                                    error = %err_msg,
                                    on_clipboard = outcome.on_clipboard,
                                    saved_to_history,
                                    "failed inserting dictated text at focused cursor"
                                );
                                let (title, body) = match (outcome.on_clipboard, saved_to_history) {
                                    (true, true) => (
                                        "Dictation insert failed (copied)",
                                        format!("Saved to clipboard & history — {err_msg}"),
                                    ),
                                    (true, false) => (
                                        "Dictation insert failed (copied)",
                                        format!("Copied to clipboard (press ⌘V) — {err_msg}"),
                                    ),
                                    (false, true) => (
                                        "Dictation insert failed (saved)",
                                        format!(
                                            "Saved to history (`desktop dictate copy`) — {err_msg}"
                                        ),
                                    ),
                                    (false, false) => {
                                        ("Dictation insert failed", err_msg.to_string())
                                    }
                                };
                                hud_ref.show_toast(title, &body);
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "dictation cursor insertion task panicked or cancelled"
                        );
                        let store = history_shared
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clone();
                        let saved_to_history = matches!(
                            store.record(NewDictationEntry {
                                text: insert_text,
                                app: None,
                                bundle_id: None,
                                window_title: None,
                                delivery: DictationDeliveryStatus::Failed,
                                insert_method: Some(cfg_method),
                                detail: Some(format!("worker error: {err}")),
                            }),
                            Ok(Some(_))
                        );
                        if saved_to_history {
                            sync_hud_dictation_history(&hud_ref, &store);
                            hud_ref.show_toast(
                                "Dictation insert failed (saved)",
                                &format!("Saved to history — {err}"),
                            );
                        } else {
                            hud_ref.show_toast("Dictation insert failed", &err.to_string());
                        }
                    }
                }
            }
        })
    };
    if let Some(saved_model) = persisted_model
        && let Err(err) = session.set_model(&saved_model)
    {
        tracing::warn!(
            model = %saved_model,
            error = %err,
            "ignoring invalid persisted preferred_model in desk_state.json"
        );
    }
    let active_model_shared = Arc::new(Mutex::new(session.model()));
    let stt_enabled_shared = Arc::new(AtomicBool::new(active_cfg.stt.enabled));
    let dictation_enabled_shared = Arc::new(AtomicBool::new(active_cfg.dictation.enabled));
    let last_ctx_tokens = Arc::new(AtomicU64::new(0));
    let last_cached_tokens = Arc::new(AtomicU64::new(0));

    // Bind local 0600 control socket so `desktop copilot reload [--restart]`
    // (or the built-in `copilot` MCP server) can trigger notifications, reminders,
    // thread watcher wakeups, soft reload, or clean self-restart.
    let (mut control_server, mut control_cmd_rx) = match HudControlServer::bind(
        control_sock_path.clone(),
    ) {
        Ok((srv, rx)) => (Some(srv), Some(rx)),
        Err(err) => {
            tracing::warn!(
                path = %control_sock_path.display(),
                error = %err,
                "could not bind Copilot HUD control socket; `desktop copilot reload` unavailable for this instance"
            );
            (None, None)
        }
    };

    // Publish initial idle status with active model and 0 context/cached tokens, and populate the
    // menu-bar "Recent Dictations" recovery submenu from disk.
    {
        let initial_store = dictation_history_store
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        sync_hud_dictation_history(&hud, &initial_store);
    }
    let initial_tracked = memory
        .load_desk_state()
        .map(|s| count_active_tracked_threads(&s.active_threads))
        .unwrap_or(0);
    let initial_model = session.model();
    hud.push_live_update(HudLiveUpdate {
        working: false,
        phase_label: Some("Idle".into()),
        model_slug: Some(initial_model.clone()),
        model_label: Some(hud_chip_model_label(&initial_model)),
        context_tokens: Some(0),
        cached_tokens: Some(0),
        tracked_threads: Some(initial_tracked),
        activity_lines: Some(Vec::new()),
        reply_text: None,
        append_reply_delta: None,
        ephemeral_ack: None,
    });

    // Zero-token background pre-warm: complete ACP `initialize` + `session/new`
    // while the HUD sits idle so remote HTTP MCP servers (e.g. `t3-code`) finish
    // connecting before Turn 1.
    let mut prewarm_stop = Arc::new(AtomicBool::new(false));
    let mut prewarm_task: Option<tokio::task::JoinHandle<()>> = Some(spawn_background_prewarm(
        &session,
        cwd_override.clone(),
        &prewarm_stop,
    ));

    #[derive(Debug, Clone, Copy)]
    struct PendingVoiceTiming {
        capture_ms: u64,
        endpoint_ms: u64,
        decode_ms: u64,
        audio_ms: u64,
    }

    enum HudRuntimeCmd {
        Hud(MacHudCommand),
        VoiceSubmit {
            prompt: String,
            timing: PendingVoiceTiming,
        },
    }

    // Bridge blocking std::sync::mpsc receiver onto an async Tokio channel (zero polling).
    // Immediately advance `interrupt_epoch`, barge-in TTS (< 1 ms audio flush), and trip
    // the active turn's stop flag on interrupting commands so a concurrent permission prompt
    // cleared by AppKit on the main thread resolves as `Cancel` rather than `Deny`.
    let (async_cmd_tx, mut async_cmd_rx) = tokio::sync::mpsc::unbounded_channel::<HudRuntimeCmd>();
    let voice_cmd_tx = async_cmd_tx.clone();
    let cmd_active_model = Arc::clone(&active_model_shared);
    let cmd_stt_enabled = Arc::clone(&stt_enabled_shared);
    let cmd_dictation_enabled = Arc::clone(&dictation_enabled_shared);
    let cmd_interrupt_epoch = Arc::clone(&interrupt_epoch);
    let cmd_active_stop = Arc::clone(&active_turn_stop_shared);
    let cmd_tts = Arc::clone(&tts);
    let _ = std::thread::Builder::new()
        .name("desktop-copilot-hud-cmd".into())
        .spawn(move || {
            while let Ok(cmd) = cmd_rx.recv() {
                let active_model = cmd_active_model
                    .lock()
                    .map(|g| g.clone())
                    .unwrap_or_default();
                let (tts_action, interrupts_turn) = classify_mac_hud_command_tts_action(
                    &cmd,
                    &active_model,
                    cmd_stt_enabled.load(Ordering::Acquire),
                    cmd_dictation_enabled.load(Ordering::Acquire),
                );
                match tts_action {
                    HudCommandTtsAction::BargeIn => cmd_tts.barge_in(),
                    HudCommandTtsAction::PauseAndSilenceCurrent => {
                        // Pause + silence active speaker output without bumping `generation`, so
                        // an in-flight Copilot turn's upcoming `<spoken>` reply is deferred until
                        // dictation/voice capture finishes rather than permanently dropped.
                        cmd_tts.set_playback_paused(true);
                        cmd_tts.silence_current();
                    }
                    HudCommandTtsAction::None => {}
                }
                if interrupts_turn {
                    cmd_interrupt_epoch.fetch_add(1, Ordering::AcqRel);
                    if let Ok(guard) = cmd_active_stop.lock()
                        && let Some(stop_flag) = guard.as_ref()
                    {
                        stop_flag.store(true, Ordering::Release);
                    }
                }
                let is_exit = matches!(cmd, MacHudCommand::Quit | MacHudCommand::RestartHud);
                if async_cmd_tx.send(HudRuntimeCmd::Hud(cmd)).is_err() || is_exit {
                    break;
                }
            }
        });

    let mut active_turn_stop: Option<Arc<AtomicBool>> = None;
    let mut active_turn_task: Option<tokio::task::JoinHandle<()>> = None;
    let mut pending_control: Option<PendingControlAction> = None;
    let mut pending_wakeups: VecDeque<WakeupTurn> = VecDeque::new();
    let mut restart_requested = false;
    let mut watcher_open = true;
    let mut reminder_open = reminder_events.is_some();
    let mut hub_open = hub_deliveries.is_some();
    let mut stt_open = true;
    let mut last_reported_screen_locked: Option<bool> = None;
    let mut lock_poll_interval = tokio::time::interval(std::time::Duration::from_secs(30));
    lock_poll_interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    lock_poll_interval.tick().await;

    macro_rules! start_wakeup_turn {
        ($wakeup:expr) => {{
            let wake: WakeupTurn = $wakeup;
            prompt_gate.clear_any(|| hud.clear_permission_prompt());
            hud.set_turn_step_count(0);
            hud.begin_background_turn(&format!("Auto: {}", wake.title));

            let turn_stop = Arc::new(AtomicBool::new(false));
            active_turn_stop = Some(turn_stop.clone());
            if let Ok(mut guard) = active_turn_stop_shared.lock() {
                *guard = Some(turn_stop.clone());
            }

            let active_model = session.model();
            let tracked_now = memory
                .load_desk_state()
                .map(|s| count_active_tracked_threads(&s.active_threads))
                .unwrap_or(0);
            let ctx_now = last_ctx_tokens.load(Ordering::Relaxed);
            let cached_now = last_cached_tokens.load(Ordering::Relaxed);
            let tracker = Arc::new(Mutex::new(HudActivityTracker::new_starting()));

            hud.push_live_update(HudLiveUpdate {
                working: true,
                phase_label: Some(format!("Auto: {}", wake.title)),
                model_slug: Some(active_model.clone()),
                model_label: Some(hud_chip_model_label(&active_model)),
                context_tokens: Some(ctx_now),
                cached_tokens: Some(cached_now),
                tracked_threads: Some(tracked_now),
                activity_lines: Some(vec![format!("⠋ Wakeup: {}", wake.title)]),
                reply_text: Some(String::new()),
                append_reply_delta: None,
                ephemeral_ack: None,
            });

            let session_ref = Arc::clone(&session);
            let memory_ref = Arc::clone(&memory);
            let client_ref = Arc::clone(&client);
            let hud_ref = hud.clone();
            let host_ref = host.clone();
            let cwd_ref = cwd_override.clone();
            let ctx_ref = Arc::clone(&last_ctx_tokens);
            let cached_ref = Arc::clone(&last_cached_tokens);
            let notifier_ref = watcher_notifier.clone();
            let reminder_notifier_ref = reminder_notifier.clone();
            let hub_handle_ref = hub_handle.clone();
            let cfg_for_id = active_cfg.clone();
            let gate_ref = Arc::clone(&prompt_gate);

            active_turn_task = Some(tokio::spawn(async move {
                let needs_identity = session_ref.needs_turn1_preamble();
                let runtime_identity = if needs_identity {
                    let presence = hub_handle_ref.as_ref().map(|h| h.status().peers_presence);
                    Some(
                        fetch_runtime_identity(
                            &client_ref,
                            &cfg_for_id,
                            presence.as_deref(),
                            &host_ref,
                            cwd_ref.as_deref(),
                        )
                        .await,
                    )
                } else {
                    None
                };
                let cb_hud = hud_ref.clone();
                let cb_tracker = Arc::clone(&tracker);
                let cb_ctx = Arc::clone(&ctx_ref);
                let cb_cached = Arc::clone(&cached_ref);
                let cb_step_count = Arc::new(AtomicUsize::new(0));

                let opts = StreamTurnOptions {
                    host: Some(host_ref),
                    focused_app: None,
                    focused_bundle_id: None,
                    focused_window: None,
                    focused_window_id: None,
                    runtime_identity,
                    cwd: cwd_ref,
                    timeout_ms: None,
                    voice_mode: false,
                    spoken_mode: None,
                    max_fallback_chars: None,
                    ack_mode: None,
                    on_event: Some(Arc::new(move |ev| match ev {
                        StreamTurnEvent::Phase(phase) => {
                            let lines = cb_tracker
                                .lock()
                                .map(|mut t| {
                                    t.on_phase(&phase);
                                    t.lines()
                                })
                                .unwrap_or_default();
                            cb_hud.push_live_update(HudLiveUpdate {
                                working: true,
                                phase_label: Some(phase),
                                activity_lines: Some(lines),
                                ..HudLiveUpdate::default()
                            });
                        }
                        StreamTurnEvent::ToolStart {
                            step_index,
                            name,
                            detail,
                        } => {
                            let step_count = cb_step_count.fetch_add(1, Ordering::Relaxed) + 1;
                            cb_hud.set_turn_step_count(step_count);
                            let lines = cb_tracker
                                .lock()
                                .map(|mut t| {
                                    t.on_tool_start(step_index, &name, detail.as_deref());
                                    t.lines()
                                })
                                .unwrap_or_default();
                            cb_hud.push_live_update(HudLiveUpdate {
                                working: true,
                                phase_label: Some(format!("Running {name}…")),
                                activity_lines: Some(lines),
                                ..HudLiveUpdate::default()
                            });
                        }
                        StreamTurnEvent::ToolDone {
                            step_index,
                            name,
                            detail,
                            duration_secs,
                            failed,
                        } => {
                            let lines = cb_tracker
                                .lock()
                                .map(|mut t| {
                                    t.on_tool_done(
                                        step_index,
                                        &name,
                                        detail.as_deref(),
                                        duration_secs,
                                        failed,
                                    );
                                    t.lines()
                                })
                                .unwrap_or_default();
                            cb_hud.push_live_update(HudLiveUpdate {
                                working: true,
                                activity_lines: Some(lines),
                                ..HudLiveUpdate::default()
                            });
                        }
                        StreamTurnEvent::TextDelta(delta) => {
                            cb_hud.push_live_update(HudLiveUpdate {
                                working: true,
                                phase_label: Some("Responding…".into()),
                                append_reply_delta: Some(delta),
                                ..HudLiveUpdate::default()
                            });
                        }
                        StreamTurnEvent::Usage(u) => {
                            cb_ctx.store(u.context_tokens, Ordering::Relaxed);
                            cb_cached.store(u.cache_read_tokens, Ordering::Relaxed);
                            cb_hud.push_live_update(HudLiveUpdate {
                                working: true,
                                context_tokens: Some(u.context_tokens),
                                cached_tokens: Some(u.cache_read_tokens),
                                ..HudLiveUpdate::default()
                            });
                        }
                        StreamTurnEvent::Init { .. }
                        | StreamTurnEvent::SpokenDelta(_)
                        | StreamTurnEvent::SpokenDone
                        | StreamTurnEvent::SpokenAck(_)
                        | StreamTurnEvent::SpokenSupersede
                        | StreamTurnEvent::TurnDone { .. }
                        | StreamTurnEvent::Error(_) => {}
                    })),
                };

                let res = session_ref.send_turn(&wake.prompt, opts, &turn_stop).await;
                gate_ref.clear_any(|| hud_ref.clear_permission_prompt());
                notifier_ref.notify_threads_changed();
                if let Some(ref rn) = reminder_notifier_ref {
                    rn.notify_reminders_changed();
                }
                if let Some(ref hh) = hub_handle_ref {
                    hh.notify_local_change();
                }
                let tracked = memory_ref
                    .load_desk_state()
                    .map(|s| count_active_tracked_threads(&s.active_threads))
                    .unwrap_or(0);

                match res {
                    Ok(outcome) => {
                        ctx_ref.store(outcome.usage.context_tokens, Ordering::Relaxed);
                        cached_ref.store(outcome.usage.cache_read_tokens, Ordering::Relaxed);
                        let lines = tracker
                            .lock()
                            .map(|mut t| t.finish_lines())
                            .unwrap_or_default();
                        hud_ref.push_live_update(HudLiveUpdate {
                            working: false,
                            phase_label: Some("Idle".into()),
                            model_slug: Some(outcome.model.clone()),
                            model_label: Some(hud_chip_model_label(&outcome.model)),
                            context_tokens: Some(outcome.usage.context_tokens),
                            cached_tokens: Some(outcome.usage.cache_read_tokens),
                            tracked_threads: Some(tracked),
                            activity_lines: Some(lines),
                            reply_text: Some(outcome.reply.clone()),
                            append_reply_delta: None,
                            ephemeral_ack: None,
                        });
                        hud_ref.increment_unread_badge();
                        let reply_preview = desktop_proto::sanitize_text(&outcome.reply, 200);
                        let notify_req = NotificationRequest {
                            title: format!("Copilot: {}", wake.title),
                            body: if reply_preview.is_empty() {
                                "Background follow-up finished.".to_string()
                            } else {
                                reply_preview
                            },
                            subtitle: None,
                            sound: false,
                            toast: false,
                            badge: true,
                        };
                        tokio::task::spawn_blocking(move || {
                            let _ = send_os_notification(&notify_req);
                        });
                    }
                    Err(CopilotError::Cancelled(_)) => {
                        let usage = session_ref.usage();
                        ctx_ref.store(usage.context_tokens, Ordering::Relaxed);
                        cached_ref.store(usage.cache_read_tokens, Ordering::Relaxed);
                        hud_ref.push_live_update(HudLiveUpdate {
                            working: false,
                            phase_label: Some("Stopped".into()),
                            context_tokens: Some(usage.context_tokens),
                            cached_tokens: Some(usage.cache_read_tokens),
                            tracked_threads: Some(tracked),
                            ..HudLiveUpdate::default()
                        });
                    }
                    Err(err) => {
                        let usage = session_ref.usage();
                        ctx_ref.store(usage.context_tokens, Ordering::Relaxed);
                        cached_ref.store(usage.cache_read_tokens, Ordering::Relaxed);
                        hud_ref.push_live_update(HudLiveUpdate {
                            working: false,
                            phase_label: Some("Error".into()),
                            context_tokens: Some(usage.context_tokens),
                            cached_tokens: Some(usage.cache_read_tokens),
                            tracked_threads: Some(tracked),
                            reply_text: Some(format!("Background wakeup error: {err}")),
                            ..HudLiveUpdate::default()
                        });
                    }
                }
            }));
        }};
    }

    let spawn_oob_stop = |ctrl: &Arc<DesktopClient>, target_host: &str| {
        let ctrl = Arc::clone(ctrl);
        let h = target_host.to_string();
        tokio::spawn(async move {
            let _ = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                ctrl.call(Some(h.as_str()), RpcMethod::Stop),
            )
            .await;
        });
    };

    macro_rules! perform_soft_reload {
        ($clear_reply:expr, $phase_after:expr) => {{
            pending_wakeups.clear();
            stop_and_await_prewarm(&prewarm_stop, &mut prewarm_task).await;
            let was_running = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
            if let Some(stop) = active_turn_stop.take()
                && was_running
            {
                stop.store(true, Ordering::Release);
                prompt_gate.clear_any(|| hud.clear_permission_prompt());
                spawn_oob_stop(&control_client, &host);
            }
            if let Some(task) = active_turn_task.take() {
                let _ = task.await;
            }
            if let Ok(mut guard) = active_turn_stop_shared.lock() {
                *guard = None;
            }
            prompt_gate.clear_any(|| hud.clear_permission_prompt());
            hud.set_turn_step_count(0);

            let prev_model = session.model();
            let prev_cfg_model = active_cfg.model.clone();
            let _ = session.reset();

            let next_cfg = reload_copilot_config_from_disk(&active_cfg, &cli_overrides);
            let next_session = make_session(&next_cfg);
            // Keep the user's currently selected HUD model unless copilot.toml
            // explicitly changed the configured default model.
            if next_cfg.model.eq_ignore_ascii_case(&prev_cfg_model)
                && !prev_model.eq_ignore_ascii_case(&next_session.model())
                && let Err(err) = next_session.set_model(&prev_model)
            {
                tracing::debug!(
                    model = %prev_model,
                    error = %err,
                    "could not restore prior model after soft reload"
                );
            }
            session = next_session;
            active_cfg = next_cfg;
            hud.set_sandbox_bypass(active_cfg.effective_sandbox_mode().is_bypass());
            tts.barge_in();
            tts.update_config(active_cfg.tts.clone());
            if active_cfg.tts.enabled {
                tts.prewarm();
            }
            hud.set_tts_runtime_state(active_cfg.tts.enabled, tts.is_loading(), false);
            stt.update_config(active_cfg.stt.clone());
            stt_enabled_shared.store(active_cfg.stt.enabled, Ordering::Release);
            dictation_enabled_shared.store(active_cfg.dictation.enabled, Ordering::Release);
            {
                let refreshed_store =
                    DictationHistoryStore::from_config(&active_cfg.dictation, None);
                if let Ok(mut guard) = dictation_history_store.lock() {
                    *guard = refreshed_store.clone();
                }
                sync_hud_dictation_history(&hud, &refreshed_store);
            }
            if let Ok(mut guard) = active_model_shared.lock() {
                *guard = session.model();
            }

            let _ = tokio::time::timeout(
                std::time::Duration::from_secs(2),
                control_client.call(
                    Some(host.as_str()),
                    RpcMethod::Overlay(desktop_proto::OverlayParams {
                        items: Vec::new(),
                        clear: true,
                    }),
                ),
            )
            .await;

            last_ctx_tokens.store(0, Ordering::Relaxed);
            last_cached_tokens.store(0, Ordering::Relaxed);
            watcher_notifier.notify_threads_changed();
            let tracked = memory
                .load_desk_state()
                .map(|s| count_active_tracked_threads(&s.active_threads))
                .unwrap_or(0);
            let active_model = session.model();
            hud.push_live_update(HudLiveUpdate {
                working: false,
                phase_label: Some($phase_after.into()),
                model_slug: Some(active_model.clone()),
                model_label: Some(hud_chip_model_label(&active_model)),
                context_tokens: Some(0),
                cached_tokens: Some(0),
                tracked_threads: Some(tracked),
                activity_lines: $clear_reply.then(Vec::new),
                reply_text: $clear_reply.then(String::new),
                append_reply_delta: None,
                ephemeral_ack: None,
            });
            // Pre-warm a fresh 0-token ACP session (picking up updated MCPs & profile.md).
            prewarm_stop = Arc::new(AtomicBool::new(false));
            prewarm_task = Some(spawn_background_prewarm(
                &session,
                cwd_override.clone(),
                &prewarm_stop,
            ));
        }};
    }

    loop {
        tokio::select! {
            maybe_cmd = async_cmd_rx.recv() => {
                let Some(runtime_cmd) = maybe_cmd else {
                    break;
                };
                let (cmd, turn_stt_timing) = match runtime_cmd {
                    HudRuntimeCmd::Hud(cmd) => (cmd, None),
                    HudRuntimeCmd::VoiceSubmit { prompt, timing } => {
                        (MacHudCommand::Submit(prompt), Some(timing))
                    }
                };
                match cmd {
                    MacHudCommand::Submit(prompt) => {
                        let was_running = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                        if let Some(prev_stop) = active_turn_stop.take()
                            && was_running
                        {
                            prev_stop.store(true, Ordering::Release);
                            prompt_gate.clear_any(|| hud.clear_permission_prompt());
                            spawn_oob_stop(&control_client, &host);
                        }
                        if let Some(prev_task) = active_turn_task.take() {
                            let _ = prev_task.await;
                        }
                        if let Ok(mut guard) = active_turn_stop_shared.lock() {
                            *guard = None;
                        }
                        // Drain any deferred control command queued during the cancelled turn
                        // before starting the next turn so Reload/Restart are never stranded.
                        if let Some(pending) = pending_control.take() {
                            match pending {
                                PendingControlAction::SoftReload => {
                                    perform_soft_reload!(false, "Idle");
                                }
                                PendingControlAction::RestartHud => {
                                    restart_requested = true;
                                    break;
                                }
                            }
                        }

                        prompt_gate.clear_any(|| hud.clear_permission_prompt());
                        hud.set_turn_step_count(0);

                        let turn_stop = Arc::new(AtomicBool::new(false));
                        active_turn_stop = Some(turn_stop.clone());
                        if let Ok(mut guard) = active_turn_stop_shared.lock() {
                            *guard = Some(turn_stop.clone());
                        }

                        let active_model = session.model();
                        let tracked_now = memory
                            .load_desk_state()
                            .map(|s| count_active_tracked_threads(&s.active_threads))
                            .unwrap_or(0);
                        let ctx_now = last_ctx_tokens.load(Ordering::Relaxed);
                        let cached_now = last_cached_tokens.load(Ordering::Relaxed);

                        let tracker = Arc::new(Mutex::new(HudActivityTracker::new_starting()));
                        let initial_lines = tracker
                            .lock()
                            .map(|t| t.lines())
                            .unwrap_or_default();

                        hud.push_live_update(HudLiveUpdate {
                            working: true,
                            phase_label: Some("Starting…".into()),
                            model_slug: Some(active_model.clone()),
                            model_label: Some(hud_chip_model_label(&active_model)),
                            context_tokens: Some(ctx_now),
                            cached_tokens: Some(cached_now),
                            tracked_threads: Some(tracked_now),
                            activity_lines: Some(initial_lines),
                            reply_text: Some(String::new()),
                            append_reply_delta: None,
                            ephemeral_ack: None,
                        });

                        let is_local_host = host.eq_ignore_ascii_case("local");
                        let previous_app_hint = if is_local_host {
                            hud.previous_app().map(|p| PreviousAppHint {
                                name: p.name,
                                bundle_id: p.bundle_id,
                                pid: p.pid,
                            })
                        } else {
                            None
                        };
                        let own_pid = is_local_host.then_some(std::process::id());
                        let own_window_id = if is_local_host {
                            desktop_macos::hud::hud_panel_window_id()
                        } else {
                            None
                        };

                        let session_ref = Arc::clone(&session);
                        let memory_ref = Arc::clone(&memory);
                        let client_ref = Arc::clone(&client);
                        let hud_ref = hud.clone();
                        let host_ref = host.clone();
                        let cwd_ref = cwd_override.clone();
                        let ctx_ref = Arc::clone(&last_ctx_tokens);
                        let cached_ref = Arc::clone(&last_cached_tokens);
                        let notifier_ref = watcher_notifier.clone();
                        let hub_handle_ref = hub_handle.clone();
                        let cfg_for_id = active_cfg.clone();
                        if let Some(ref h) = hub_handle {
                            h.report_presence(
                                false,
                                true,
                                desktop_copilot::Clock::now(clock.as_ref()),
                            );
                        }
                        let gate_ref = Arc::clone(&prompt_gate);
                        let turn_submit_started = std::time::Instant::now();
                        let tts_turn = Arc::new(tts.begin_turn_at(turn_submit_started));
                        let tts_ref = Arc::clone(&tts);
                        let stt_ref = Arc::clone(&stt);
                        let turn_voice_mode = tts.is_enabled();
                        let turn_spoken_mode = active_cfg.tts.spoken_mode;
                        let turn_max_fallback_chars = active_cfg.tts.max_fallback_chars;
                        let turn_ack_mode = active_cfg.tts.ack_mode;
                        let turn_ack_fallback_delay_ms = active_cfg.tts.ack_fallback_delay_ms;
                        let turn_is_cjk = desktop_copilot::tts::contains_cjk(&prompt);

                        active_turn_task = Some(tokio::spawn(async move {
                            let context_started = std::time::Instant::now();
                            let needs_identity = session_ref.needs_turn1_preamble();
                            let (focused, runtime_identity) = tokio::join!(
                                fetch_focused_context_hud(
                                    &client_ref,
                                    &host_ref,
                                    previous_app_hint.as_ref(),
                                    own_pid,
                                    own_window_id,
                                ),
                                async {
                                    if needs_identity {
                                        let presence = hub_handle_ref
                                            .as_ref()
                                            .map(|h| h.status().peers_presence);
                                        Some(
                                            fetch_runtime_identity(
                                                &client_ref,
                                                &cfg_for_id,
                                                presence.as_deref(),
                                                &host_ref,
                                                cwd_ref.as_deref(),
                                            )
                                            .await,
                                        )
                                    } else {
                                        None
                                    }
                                }
                            );
                            let context_ms = u64::try_from(context_started.elapsed().as_millis())
                                .unwrap_or(u64::MAX);
                            let first_spoken_ms = Arc::new(AtomicU64::new(u64::MAX));
                            let cb_first_spoken_ms = Arc::clone(&first_spoken_ms);

                            let cb_hud = hud_ref.clone();
                            let cb_tracker = Arc::clone(&tracker);
                            let cb_ctx = Arc::clone(&ctx_ref);
                            let cb_cached = Arc::clone(&cached_ref);
                            let cb_step_count = Arc::new(AtomicUsize::new(0));
                            let streamed_any = Arc::new(AtomicBool::new(false));
                            let cb_streamed = Arc::clone(&streamed_any);
                            let cb_tts_turn = Arc::clone(&tts_turn);
                            let cb_tts = Arc::clone(&tts_ref);
                            let cb_stt = Arc::clone(&stt_ref);
                            let cb_turn_stop = Arc::clone(&turn_stop);
                            let spoke_any_this_turn = Arc::new(AtomicBool::new(false));
                            let cb_spoke_any = Arc::clone(&spoke_any_this_turn);
                            let final_started = Arc::new(AtomicBool::new(false));
                            let cb_final_started = Arc::clone(&final_started);
                            let fallback_gate: Arc<Mutex<FallbackAckGate>> =
                                Arc::new(Mutex::new(FallbackAckGate::default()));
                            let cb_fallback_gate = Arc::clone(&fallback_gate);

                            let opts = StreamTurnOptions {
                                host: Some(host_ref),
                                focused_app: focused.app,
                                focused_bundle_id: focused.bundle_id,
                                focused_window: focused.window_title,
                                focused_window_id: focused.window_id,
                                runtime_identity,
                                cwd: cwd_ref,
                                timeout_ms: None,
                                voice_mode: turn_voice_mode,
                                spoken_mode: Some(turn_spoken_mode),
                                max_fallback_chars: Some(turn_max_fallback_chars),
                                ack_mode: Some(turn_ack_mode),
                                on_event: Some(Arc::new(move |ev| match ev {
                                    StreamTurnEvent::Phase(phase) => {
                                        let is_approval = phase.starts_with("Waiting for approval:");
                                        let lines = cb_tracker
                                            .lock()
                                            .map(|mut t| {
                                                t.on_phase(&phase);
                                                t.lines()
                                            })
                                            .unwrap_or_default();
                                        let mut approval_ack = None;
                                        if is_approval
                                            && turn_voice_mode
                                            && turn_ack_mode != TtsAckMode::Off
                                        {
                                            if let Ok(mut gate) = cb_fallback_gate.lock() {
                                                gate.cancel_timer();
                                            }
                                            cb_tts_turn.supersede_ephemeral();
                                            let cue = approval_spoken_cue(&phase, turn_is_cjk);
                                            if cb_tts_turn.push_ephemeral_ack_priority(cue) {
                                                cb_spoke_any.store(true, Ordering::Release);
                                                approval_ack = Some(cue.to_string());
                                            }
                                        }
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            phase_label: Some(phase),
                                            activity_lines: Some(lines),
                                            ephemeral_ack: approval_ack,
                                            ..HudLiveUpdate::default()
                                        });
                                    }
                                    StreamTurnEvent::Init {
                                        model, tool_count, ..
                                    } => {
                                        let lines = cb_tracker
                                            .lock()
                                            .map(|mut t| {
                                                t.on_init(&model, tool_count);
                                                t.lines()
                                            })
                                            .unwrap_or_default();
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            model_slug: Some(model.clone()),
                                            model_label: Some(hud_chip_model_label(&model)),
                                            activity_lines: Some(lines),
                                            ..HudLiveUpdate::default()
                                        });
                                    }
                                    StreamTurnEvent::ToolStart {
                                        step_index,
                                        name,
                                        detail,
                                    } => {
                                        let step_count =
                                            cb_step_count.fetch_add(1, Ordering::Relaxed) + 1;
                                        cb_hud.set_turn_step_count(step_count);
                                        let lines = cb_tracker
                                            .lock()
                                            .map(|mut t| {
                                                t.on_tool_start(
                                                    step_index,
                                                    &name,
                                                    detail.as_deref(),
                                                );
                                                t.lines()
                                            })
                                            .unwrap_or_default();
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            phase_label: Some(format!("Running {name}…")),
                                            activity_lines: Some(lines),
                                            ..HudLiveUpdate::default()
                                        });

                                        if let Ok(mut gate) = cb_fallback_gate.lock() {
                                            let wait_ms = gate.record_tool_start(
                                                std::time::Instant::now(),
                                                turn_ack_fallback_delay_ms,
                                            );
                                            if !gate.closed
                                                && gate.timer_handle.is_none()
                                                && turn_voice_mode
                                                && matches!(
                                                    turn_ack_mode,
                                                    TtsAckMode::Auto | TtsAckMode::FallbackOnly
                                                )
                                                && turn_ack_fallback_delay_ms > 0
                                                && !cb_spoke_any.load(Ordering::Acquire)
                                                && !cb_final_started.load(Ordering::Acquire)
                                            {
                                                gate.timer_epoch =
                                                    gate.timer_epoch.saturating_add(1);
                                                let expected_epoch = gate.timer_epoch;
                                                let timer_gate = Arc::clone(&cb_fallback_gate);
                                                let timer_stop = Arc::clone(&cb_turn_stop);
                                                let timer_spoke_any = Arc::clone(&cb_spoke_any);
                                                let timer_final_started =
                                                    Arc::clone(&cb_final_started);
                                                let timer_tts = Arc::clone(&cb_tts);
                                                let timer_stt = Arc::clone(&cb_stt);
                                                let timer_tts_turn = Arc::clone(&cb_tts_turn);
                                                let timer_hud = cb_hud.clone();
                                                let tool_name_for_cue = name.clone();
                                                let handle = tokio::spawn(async move {
                                                    tokio::time::sleep(
                                                        std::time::Duration::from_millis(wait_ms),
                                                    )
                                                    .await;
                                                    // If a background `tts.prewarm()` is already
                                                    // in flight when the timer wakes, wait for
                                                    // loading to finish (still aborted immediately
                                                    // by `gate.cancel_timer()` if the tool ends).
                                                    if !timer_tts.is_worker_loaded()
                                                        && timer_tts.is_loading()
                                                    {
                                                        let mut status_rx =
                                                            timer_tts.subscribe_status();
                                                        let _ = status_rx
                                                            .wait_for(|s| !s.loading)
                                                            .await;
                                                    }
                                                    let Ok(mut gate_guard) = timer_gate.lock()
                                                    else {
                                                        return;
                                                    };
                                                    gate_guard.clear_finished_timer(expected_epoch);
                                                    if gate_guard.closed
                                                        || gate_guard.active_tools == 0
                                                        || gate_guard.timer_epoch != expected_epoch
                                                        || timer_stop.load(Ordering::Acquire)
                                                        || timer_spoke_any.load(Ordering::Acquire)
                                                        || timer_final_started
                                                            .load(Ordering::Acquire)
                                                        || timer_stt.is_listening()
                                                        || !timer_tts.is_enabled()
                                                        || !timer_tts.is_worker_loaded()
                                                    {
                                                        return;
                                                    }
                                                    let phrase = tool_status_phrase(
                                                        &tool_name_for_cue,
                                                        turn_is_cjk,
                                                    );
                                                    if timer_tts_turn.push_ephemeral_ack(phrase) {
                                                        timer_spoke_any
                                                            .store(true, Ordering::Release);
                                                        timer_hud.push_live_update(HudLiveUpdate {
                                                            working: true,
                                                            ephemeral_ack: Some(phrase.to_string()),
                                                            ..HudLiveUpdate::default()
                                                        });
                                                    }
                                                });
                                                gate.timer_handle = Some(handle);
                                            }
                                        }
                                    }
                                    StreamTurnEvent::ToolDone {
                                        step_index,
                                        name,
                                        detail,
                                        duration_secs,
                                        failed,
                                    } => {
                                        if let Ok(mut gate) = cb_fallback_gate.lock() {
                                            gate.on_tool_done();
                                        }
                                        let lines = cb_tracker
                                            .lock()
                                            .map(|mut t| {
                                                t.on_tool_done(
                                                    step_index,
                                                    &name,
                                                    detail.as_deref(),
                                                    duration_secs,
                                                    failed,
                                                );
                                                t.lines()
                                            })
                                            .unwrap_or_default();
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            activity_lines: Some(lines),
                                            ..HudLiveUpdate::default()
                                        });
                                    }
                                    StreamTurnEvent::TextDelta(delta) => {
                                        cb_streamed.store(true, Ordering::Relaxed);
                                        cb_final_started.store(true, Ordering::Release);
                                        if let Ok(mut gate) = cb_fallback_gate.lock() {
                                            gate.cancel_timer();
                                        }
                                        cb_tts_turn.commit_final_segment();
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            phase_label: Some("Responding…".into()),
                                            append_reply_delta: Some(delta),
                                            ..HudLiveUpdate::default()
                                        });
                                    }
                                    StreamTurnEvent::SpokenDelta(delta) => {
                                        let _ = cb_first_spoken_ms.compare_exchange(
                                            u64::MAX,
                                            u64::try_from(
                                                turn_submit_started.elapsed().as_millis(),
                                            )
                                            .unwrap_or(u64::MAX),
                                            Ordering::AcqRel,
                                            Ordering::Acquire,
                                        );
                                        cb_spoke_any.store(true, Ordering::Release);
                                        if let Ok(mut gate) = cb_fallback_gate.lock() {
                                            gate.cancel_timer();
                                        }
                                        cb_tts_turn.push_delta(&delta);
                                    }
                                    StreamTurnEvent::SpokenDone => {
                                        cb_tts_turn.flush();
                                    }
                                    StreamTurnEvent::SpokenAck(ack) => {
                                        if let Ok(mut gate) = cb_fallback_gate.lock() {
                                            gate.cancel_timer();
                                        }
                                        if matches!(
                                            turn_ack_mode,
                                            TtsAckMode::Auto | TtsAckMode::LlmOnly
                                        ) {
                                            if cb_tts_turn.mark_streamed_ack(&ack) {
                                                cb_spoke_any.store(true, Ordering::Release);
                                                cb_hud.push_live_update(HudLiveUpdate {
                                                    working: true,
                                                    ephemeral_ack: Some(ack),
                                                    ..HudLiveUpdate::default()
                                                });
                                            } else if !cb_tts_turn.has_accepted_ack() {
                                                // Streamed ack was dropped while the TTS worker
                                                // was still warming up; let the following
                                                // ToolStart arm the delayed fallback cue.
                                                cb_spoke_any.store(false, Ordering::Release);
                                            }
                                        } else {
                                            cb_tts_turn.discard_unclassified_segment();
                                            // Allow FallbackOnly to still trigger the deterministic
                                            // tool-status timer on the immediately following ToolStart
                                            // without poisoning cooldown/dedup state.
                                            if !cb_tts_turn.has_accepted_ack() {
                                                cb_spoke_any.store(false, Ordering::Release);
                                            }
                                        }
                                    }
                                    StreamTurnEvent::SpokenSupersede => {
                                        if let Ok(mut gate) = cb_fallback_gate.lock() {
                                            gate.cancel_timer();
                                        }
                                        cb_tts_turn.supersede_ephemeral();
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            ephemeral_ack: Some(String::new()),
                                            ..HudLiveUpdate::default()
                                        });
                                    }
                                    StreamTurnEvent::Usage(u) => {
                                        cb_ctx.store(u.context_tokens, Ordering::Relaxed);
                                        cb_cached.store(u.cache_read_tokens, Ordering::Relaxed);
                                        cb_hud.push_live_update(HudLiveUpdate {
                                            working: true,
                                            context_tokens: Some(u.context_tokens),
                                            cached_tokens: Some(u.cache_read_tokens),
                                            ..HudLiveUpdate::default()
                                        });
                                    }
                                    StreamTurnEvent::TurnDone { .. }
                                    | StreamTurnEvent::Error(_) => {
                                        if let Ok(mut gate) = cb_fallback_gate.lock() {
                                            gate.close();
                                        }
                                    }
                                })),
                            };

                            let res = session_ref.send_turn(&prompt, opts, &turn_stop).await;
                            if let Ok(mut gate) = fallback_gate.lock() {
                                gate.close();
                            }
                            // Defensively clear any active inline approval strip once the turn ends.
                            gate_ref.clear_any(|| hud_ref.clear_permission_prompt());
                            // Wake ThreadWatcher in case the turn added or updated tracked T3 threads.
                            notifier_ref.notify_threads_changed();
                            if let Some(ref hh) = hub_handle_ref {
                                hh.notify_local_change();
                            }
                            let tracked = memory_ref
                                .load_desk_state()
                                .map(|s| count_active_tracked_threads(&s.active_threads))
                                .unwrap_or(0);

                            match res {
                                Ok(outcome) => {
                                    tts_turn.finish(outcome.spoken_reply.as_deref());
                                    let turn_total_ms =
                                        u64::try_from(turn_submit_started.elapsed().as_millis())
                                            .unwrap_or(u64::MAX);
                                    let first_spoken =
                                        match first_spoken_ms.load(Ordering::Acquire) {
                                            u64::MAX => None,
                                            ms => Some(ms),
                                        };
                                    let tts_metrics = tts_turn.metrics_snapshot();
                                    let tts_loading_now = tts_ref.is_loading();
                                    let tts_worker_loaded_now = tts_ref.is_worker_loaded();
                                    let tts_playback_paused_now = tts_ref.is_playback_paused();
                                    tracing::info!(
                                        target: "desktop::voice_timing",
                                        voice_mode = turn_voice_mode,
                                        stt_capture_ms = ?turn_stt_timing.map(|t| t.capture_ms),
                                        stt_endpoint_ms = ?turn_stt_timing.map(|t| t.endpoint_ms),
                                        stt_decode_ms = ?turn_stt_timing.map(|t| t.decode_ms),
                                        stt_audio_ms = ?turn_stt_timing.map(|t| t.audio_ms),
                                        context_ms,
                                        acp_spawn_ms = ?outcome.spawn_ms,
                                        acp_ttft_ms = ?outcome.ttft_ms,
                                        acp_total_ms = outcome.total_ms,
                                        first_spoken_ms = ?first_spoken,
                                        first_audio_ms = ?tts_metrics.first_audio_ms,
                                        tts_loading_at_submit = tts_metrics.tts_loading_at_submit,
                                        tts_clauses_enqueued = tts_metrics.tts_clauses_enqueued,
                                        tts_clauses_synthesized = tts_metrics.tts_clauses_synthesized,
                                        turn_total_ms,
                                        model = %outcome.model,
                                        tools = outcome.tools_used.len(),
                                        context_tokens = outcome.usage.context_tokens,
                                        cache_read_tokens = outcome.usage.cache_read_tokens,
                                        "copilot turn timing summary"
                                    );
                                    if should_warn_tts_waiting_on_loading_worker(
                                        turn_voice_mode,
                                        &tts_metrics,
                                        tts_loading_now,
                                        tts_worker_loaded_now,
                                        tts_playback_paused_now,
                                    ) {
                                        tracing::warn!(
                                            target: "desktop::voice_timing",
                                            tts_loading = tts_loading_now,
                                            tts_worker_loaded = tts_worker_loaded_now,
                                            tts_loading_at_submit = tts_metrics.tts_loading_at_submit,
                                            tts_clauses_enqueued = tts_metrics.tts_clauses_enqueued,
                                            tts_clauses_synthesized = tts_metrics.tts_clauses_synthesized,
                                            first_spoken_ms = ?first_spoken,
                                            first_audio_ms = ?tts_metrics.first_audio_ms,
                                            turn_total_ms,
                                            "copilot turn completed with spoken clauses waiting on loading OmniVoice worker"
                                        );
                                    }
                                    ctx_ref.store(outcome.usage.context_tokens, Ordering::Relaxed);
                                    cached_ref
                                        .store(outcome.usage.cache_read_tokens, Ordering::Relaxed);
                                    let lines = tracker
                                        .lock()
                                        .map(|mut t| t.finish_lines())
                                        .unwrap_or_default();
                                    hud_ref.push_live_update(HudLiveUpdate {
                                        working: false,
                                        phase_label: Some("Idle".into()),
                                        model_slug: Some(outcome.model.clone()),
                                        model_label: Some(hud_chip_model_label(&outcome.model)),
                                        context_tokens: Some(outcome.usage.context_tokens),
                                        cached_tokens: Some(outcome.usage.cache_read_tokens),
                                        tracked_threads: Some(tracked),
                                        activity_lines: Some(lines),
                                        reply_text: Some(outcome.reply),
                                        append_reply_delta: None,
                                        ephemeral_ack: None,
                                    });
                                }
                                Err(CopilotError::Cancelled(_)) => {
                                    tts_turn.cancel();
                                    let usage = session_ref.usage();
                                    ctx_ref.store(usage.context_tokens, Ordering::Relaxed);
                                    cached_ref.store(usage.cache_read_tokens, Ordering::Relaxed);
                                    let lines = tracker
                                        .lock()
                                        .map(|mut t| {
                                            t.on_cancelled();
                                            t.lines()
                                        })
                                        .unwrap_or_else(|_| vec!["✗ Stopped by user".into()]);
                                    let reply_text = if streamed_any.load(Ordering::Relaxed) {
                                        None
                                    } else {
                                        Some("Stopped.".into())
                                    };
                                    hud_ref.push_live_update(HudLiveUpdate {
                                        working: false,
                                        phase_label: Some("Stopped".into()),
                                        context_tokens: Some(usage.context_tokens),
                                        cached_tokens: Some(usage.cache_read_tokens),
                                        tracked_threads: Some(tracked),
                                        activity_lines: Some(lines),
                                        reply_text,
                                        ..HudLiveUpdate::default()
                                    });
                                }
                                Err(err) => {
                                    tts_turn.cancel();
                                    let usage = session_ref.usage();
                                    ctx_ref.store(usage.context_tokens, Ordering::Relaxed);
                                    cached_ref.store(usage.cache_read_tokens, Ordering::Relaxed);
                                    let lines = tracker
                                        .lock()
                                        .map(|mut t| t.finish_error_lines())
                                        .unwrap_or_default();
                                    hud_ref.push_live_update(HudLiveUpdate {
                                        working: false,
                                        phase_label: Some("Error".into()),
                                        context_tokens: Some(usage.context_tokens),
                                        cached_tokens: Some(usage.cache_read_tokens),
                                        tracked_threads: Some(tracked),
                                        activity_lines: Some(lines),
                                        reply_text: Some(format!("Error: {err}")),
                                        ..HudLiveUpdate::default()
                                    });
                                }
                            }
                        }));
                    }
                    MacHudCommand::SelectModel(slug) => {
                        let requested = slug.trim();
                        if requested.eq_ignore_ascii_case(&session.model()) {
                            continue;
                        }

                        let was_running = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                        if let Some(prev_stop) = active_turn_stop.take()
                            && was_running
                        {
                            prev_stop.store(true, Ordering::Release);
                            prompt_gate.clear_any(|| hud.clear_permission_prompt());
                            spawn_oob_stop(&control_client, &host);
                        }
                        if let Some(prev_task) = active_turn_task.take() {
                            let _ = prev_task.await;
                        }
                        if let Ok(mut guard) = active_turn_stop_shared.lock() {
                            *guard = None;
                        }
                        // Drain any deferred control command queued during the cancelled turn
                        // before starting the next turn so Reload/Restart are never stranded.
                        if let Some(pending) = pending_control.take() {
                            match pending {
                                PendingControlAction::SoftReload => {
                                    perform_soft_reload!(false, "Idle");
                                }
                                PendingControlAction::RestartHud => {
                                    restart_requested = true;
                                    break;
                                }
                            }
                        }
                        if let Ok(mut guard) = active_turn_stop_shared.lock() {
                            *guard = None;
                        }
                        prompt_gate.clear_any(|| hud.clear_permission_prompt());

                        if let Some(ref hh) = hub_handle {
                    hh.notify_local_change();
                }
                let tracked = memory
                            .load_desk_state()
                            .map(|s| count_active_tracked_threads(&s.active_threads))
                            .unwrap_or(0);
                        match session.set_model(requested) {
                            Ok(()) => {
                                if let Ok(mut guard) = active_model_shared.lock() {
                                    *guard = session.model();
                                }
                                if let Err(err) = memory.set_preferred_model(Some(requested)) {
                                    tracing::warn!(error = %err, "failed persisting preferred_model in desk_state");
                                }
                                if let Some(pending) = pending_control.take() {
                                    match pending {
                                        PendingControlAction::SoftReload => {
                                            perform_soft_reload!(false, "Reloaded");
                                            continue;
                                        }
                                        PendingControlAction::RestartHud => {
                                            restart_requested = true;
                                            break;
                                        }
                                    }
                                }
                                let (ctx_tokens, cached_tokens) = sync_session_usage_counters(
                                    &session,
                                    &last_ctx_tokens,
                                    &last_cached_tokens,
                                );
                                let pretty = display_model_name(requested);
                                hud.push_live_update(HudLiveUpdate {
                                    working: false,
                                    phase_label: Some(format!("Switched to {pretty}")),
                                    model_slug: Some(requested.to_string()),
                                    model_label: Some(hud_chip_model_label(requested)),
                                    context_tokens: Some(ctx_tokens),
                                    cached_tokens: Some(cached_tokens),
                                    tracked_threads: Some(tracked),
                                    activity_lines: None,
                                    reply_text: None,
                                    append_reply_delta: None,
                                    ephemeral_ack: None,
                                });
                            }
                            Err(err) => {
                                if let Some(pending) = pending_control.take() {
                                    match pending {
                                        PendingControlAction::SoftReload => {
                                            perform_soft_reload!(false, "Reloaded");
                                            continue;
                                        }
                                        PendingControlAction::RestartHud => {
                                            restart_requested = true;
                                            break;
                                        }
                                    }
                                }
                                let current = session.model();
                                let (ctx_tokens, cached_tokens) = sync_session_usage_counters(
                                    &session,
                                    &last_ctx_tokens,
                                    &last_cached_tokens,
                                );
                                hud.push_live_update(HudLiveUpdate {
                                    working: false,
                                    phase_label: Some("Model switch failed".into()),
                                    model_slug: Some(current.clone()),
                                    model_label: Some(hud_chip_model_label(&current)),
                                    context_tokens: Some(ctx_tokens),
                                    cached_tokens: Some(cached_tokens),
                                    tracked_threads: Some(tracked),
                                    ..HudLiveUpdate::default()
                                });
                                hud.show_toast("Model switch failed", &err.to_string());
                            }
                        }
                    }
                    MacHudCommand::SetTtsEnabled(enabled) => {
                        active_cfg.tts.enabled = enabled;
                        tts.set_enabled(enabled);
                        if enabled {
                            tts.prewarm();
                        }
                        hud.set_tts_runtime_state(
                            enabled,
                            tts.is_loading(),
                            tts.is_active(),
                        );
                        if let Err(err) =
                            persist_tts_enabled(cli_overrides.memory_dir.as_deref(), enabled)
                        {
                            tracing::warn!(
                                error = %err,
                                enabled,
                                "failed persisting tts.enabled to copilot.toml"
                            );
                        }
                    }
                    MacHudCommand::BargeInTts => {
                        tts.barge_in();
                        hud.set_tts_runtime_state(tts.is_enabled(), tts.is_loading(), false);
                    }
                    MacHudCommand::StartVoiceInput { auto_stop_on_pause } => {
                        if active_cfg.stt.enabled {
                            if let Some(ref hh) = hub_handle {
                                hh.report_presence(
                                    false,
                                    true,
                                    desktop_copilot::Clock::now(clock.as_ref()),
                                );
                            }
                            // Only pause+silence here if the command bridge thread didn't already
                            // do so; calling `silence_current()` a second time would drop deferred
                            // reply clauses queued between bridge receipt and coordinator dequeue.
                            if !tts.is_playback_paused() {
                                tts.set_playback_paused(true);
                                tts.silence_current();
                            }
                            if tts.is_enabled() {
                                tts.prewarm();
                            }
                            hud.set_tts_runtime_state(tts.is_enabled(), tts.is_loading(), false);
                            stt.start_listening_for(auto_stop_on_pause, SttTarget::Copilot);
                        } else if !stt.is_listening() {
                            tts.set_playback_paused(false);
                        }
                    }
                    MacHudCommand::StartDictation { auto_stop_on_pause } => {
                        if active_cfg.dictation.enabled {
                            if !tts.is_playback_paused() {
                                tts.set_playback_paused(true);
                                tts.silence_current();
                            }
                            hud.set_tts_runtime_state(tts.is_enabled(), tts.is_loading(), false);
                            stt.start_listening_for(auto_stop_on_pause, SttTarget::Dictation);
                        } else if !stt.is_listening() {
                            tts.set_playback_paused(false);
                        }
                    }
                    MacHudCommand::SetVoiceAutoStop(val) => {
                        stt.set_auto_stop_on_pause(val);
                    }
                    MacHudCommand::StopVoiceInput => {
                        stt.stop_listening();
                    }
                    MacHudCommand::CancelVoiceInput => {
                        stt.cancel_listening();
                    }
                    MacHudCommand::StopActiveTurn => {
                        tts.barge_in();
                        pending_wakeups.clear();
                        if prewarm_task.as_ref().is_some_and(|t| !t.is_finished()) {
                            prewarm_stop.store(true, Ordering::Release);
                        }
                        if let Some(stop) = &active_turn_stop {
                            stop.store(true, Ordering::Release);
                        }
                        prompt_gate.clear_any(|| hud.clear_permission_prompt());
                        spawn_oob_stop(&control_client, &host);
                    }
                    MacHudCommand::ClearDictationHistory => {
                        let store = dictation_history_store
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clone();
                        match store.clear() {
                            Ok(cleared) => {
                                hud.set_dictation_history(Vec::new());
                                hud.show_toast(
                                    "Dictation history cleared",
                                    &format!(
                                        "Removed {cleared} saved dictation{}.",
                                        if cleared == 1 { "" } else { "s" }
                                    ),
                                );
                            }
                            Err(err) => {
                                tracing::warn!(
                                    error = %err,
                                    "failed clearing standalone dictation history"
                                );
                                hud.show_toast("Failed clearing dictation history", &err.to_string());
                            }
                        }
                    }
                    MacHudCommand::ResetContext => {
                        pending_control = None;
                        pending_wakeups.clear();
                        perform_soft_reload!(true, "Idle");
                    }
                    MacHudCommand::RestartHud => {
                        restart_requested = true;
                        pending_wakeups.clear();
                        prewarm_stop.store(true, Ordering::Release);
                        let was_running = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                        if let Some(stop) = active_turn_stop.take()
                            && was_running
                        {
                            stop.store(true, Ordering::Release);
                            prompt_gate.clear_any(|| hud.clear_permission_prompt());
                            spawn_oob_stop(&control_client, &host);
                        } else {
                            prompt_gate.clear_any(|| hud.clear_permission_prompt());
                        }
                        if let Ok(mut guard) = active_turn_stop_shared.lock() {
                            *guard = None;
                        }
                        break;
                    }
                    MacHudCommand::Quit => {
                        pending_wakeups.clear();
                        prewarm_stop.store(true, Ordering::Release);
                        let was_running = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                        if let Some(stop) = active_turn_stop.take()
                            && was_running
                        {
                            stop.store(true, Ordering::Release);
                            prompt_gate.clear_any(|| hud.clear_permission_prompt());
                            spawn_oob_stop(&control_client, &host);
                        } else {
                            prompt_gate.clear_any(|| hud.clear_permission_prompt());
                        }
                        if let Ok(mut guard) = active_turn_stop_shared.lock() {
                            *guard = None;
                        }
                        break;
                    }
                }
            }
            maybe_stt = stt_transcript_rx.recv(), if stt_open => {
                let Some(ev) = maybe_stt else {
                    stt_open = false;
                    continue;
                };
                match ev.target {
                    SttTarget::Dictation => {
                        if !stt.is_listening() {
                            tts.set_playback_paused(false);
                        }
                        let Some(insert_text) = format_dictated_text(
                            &ev.text,
                            active_cfg.dictation.trailing_space,
                        ) else {
                            continue;
                        };
                        let insert_method = to_macos_insert_method(&active_cfg.dictation);
                        tracing::info!(
                            chars = insert_text.chars().count(),
                            capture_ms = ev.capture_ms,
                            endpoint_ms = ev.endpoint_ms,
                            audio_ms = ev.audio_ms,
                            decode_ms = ev.decode_ms,
                            method = ?active_cfg.dictation.insert_method,
                            "standalone local dictation transcript ready; inserting at focused cursor"
                        );
                        let _ = dictation_insert_tx.send((
                            insert_text,
                            active_cfg.dictation.insert_method,
                            insert_method,
                        ));
                    }
                    SttTarget::Copilot => {
                        match decide_stt_transcript_action(
                            &ev.text,
                            ev.auto_submit,
                            active_cfg.stt.filter_filler_utterances,
                        ) {
                            SttTranscriptAction::IgnoreEmpty => {
                                if !stt.is_listening() {
                                    tts.set_playback_paused(false);
                                }
                                continue;
                            }
                            SttTranscriptAction::IgnoreFiller(text) => {
                                if !stt.is_listening() {
                                    tts.set_playback_paused(false);
                                }
                                tracing::debug!(
                                    text = %text,
                                    capture_ms = ev.capture_ms,
                                    endpoint_ms = ev.endpoint_ms,
                                    audio_ms = ev.audio_ms,
                                    decode_ms = ev.decode_ms,
                                    auto_submit = ev.auto_submit,
                                    "ignoring trivial STT filler-only utterance"
                                );
                                let turn_running =
                                    active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                                if !turn_running {
                                    hud.set_idle_phase_hint("Ignored filler");
                                }
                            }
                            SttTranscriptAction::AutoSubmit(text) => {
                                tracing::info!(
                                    chars = text.chars().count(),
                                    capture_ms = ev.capture_ms,
                                    endpoint_ms = ev.endpoint_ms,
                                    audio_ms = ev.audio_ms,
                                    decode_ms = ev.decode_ms,
                                    auto_submit = true,
                                    "local SenseVoice STT transcript ready"
                                );
                                // Barge in BEFORE unpausing so deferred clauses from any
                                // interrupted turn are discarded before the TTS coordinator wakes.
                                tts.barge_in();
                                if !stt.is_listening() {
                                    tts.set_playback_paused(false);
                                }
                                interrupt_epoch.fetch_add(1, Ordering::AcqRel);
                                if let Ok(guard) = active_turn_stop_shared.lock()
                                    && let Some(stop_flag) = guard.as_ref()
                                {
                                    stop_flag.store(true, Ordering::Release);
                                }
                                // Record user's spoken prompt in HUD transcript silently without stealing
                                // focus when triggered in the background, then submit straight to the warm session.
                                hud.begin_background_turn(&text);
                                let _ = voice_cmd_tx.send(HudRuntimeCmd::VoiceSubmit {
                                    prompt: text,
                                    timing: PendingVoiceTiming {
                                        capture_ms: ev.capture_ms,
                                        endpoint_ms: ev.endpoint_ms,
                                        decode_ms: ev.decode_ms,
                                        audio_ms: ev.audio_ms,
                                    },
                                });
                            }
                            SttTranscriptAction::PopulateComposer(text) => {
                                if !stt.is_listening() {
                                    tts.set_playback_paused(false);
                                }
                                tracing::info!(
                                    chars = text.chars().count(),
                                    capture_ms = ev.capture_ms,
                                    endpoint_ms = ev.endpoint_ms,
                                    audio_ms = ev.audio_ms,
                                    decode_ms = ev.decode_ms,
                                    auto_submit = false,
                                    "local SenseVoice STT transcript ready"
                                );
                                // Populate the HUD composer and summon focus so the user can edit before sending.
                                hud.set_input_text(text, true);
                            }
                        }
                    }
                }
            }
            maybe_ctrl = async {
                match control_cmd_rx.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => std::future::pending().await,
                }
            } => {
                let Some(ctrl_cmd) = maybe_ctrl else {
                    control_cmd_rx = None;
                    continue;
                };
                let turn_running = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                let my_pid = std::process::id();
                match ctrl_cmd.request.action {
                    HudControlAction::Ping => {
                        let _ = ctrl_cmd.reply_tx.send(HudControlResponse {
                            ok: true,
                            action: HudControlAction::Ping,
                            deferred: false,
                            pid: my_pid,
                            message: format!("Copilot HUD running (pid {my_pid})."),
                        });
                    }
                    HudControlAction::Notify => {
                        match ctrl_cmd.request.notification {
                            Some(notif) => match sanitize_notification(&notif) {
                                Ok(clean) => {
                                    dispatch_hud_notification(&hud, notif);
                                    let _ = ctrl_cmd.reply_tx.send(HudControlResponse {
                                        ok: true,
                                        action: HudControlAction::Notify,
                                        deferred: false,
                                        pid: my_pid,
                                        message: format!(
                                            "Notified via HUD daemon: {} — {}",
                                            clean.title, clean.body
                                        ),
                                    });
                                }
                                Err(err) => {
                                    let _ = ctrl_cmd.reply_tx.send(HudControlResponse {
                                        ok: false,
                                        action: HudControlAction::Notify,
                                        deferred: false,
                                        pid: my_pid,
                                        message: format!("Invalid notification payload: {err}"),
                                    });
                                }
                            },
                            None => {
                                let _ = ctrl_cmd.reply_tx.send(HudControlResponse {
                                    ok: false,
                                    action: HudControlAction::Notify,
                                    deferred: false,
                                    pid: my_pid,
                                    message: "Notify action requires `notification` payload."
                                        .to_string(),
                                });
                            }
                        }
                    }
                    HudControlAction::RemindersChanged => {
                        if let Some(ref rn) = reminder_notifier {
                            rn.notify_reminders_changed();
                        }
                        if let Some(ref hh) = hub_handle {
                            hh.notify_local_change();
                        }
                        let _ = ctrl_cmd.reply_tx.send(HudControlResponse {
                            ok: true,
                            action: HudControlAction::RemindersChanged,
                            deferred: false,
                            pid: my_pid,
                            message: "Woke HUD reminder scheduler.".to_string(),
                        });
                    }
                    HudControlAction::ThreadsChanged => {
                        watcher_notifier.notify_threads_changed();
                        if let Some(ref hh) = hub_handle {
                            hh.notify_local_change();
                        }
                        let tracked = memory
                            .load_desk_state()
                            .map(|s| count_active_tracked_threads(&s.active_threads))
                            .unwrap_or(0);
                        hud.push_live_update(build_watcher_hud_live_update(
                            turn_running,
                            last_ctx_tokens.load(Ordering::Relaxed),
                            last_cached_tokens.load(Ordering::Relaxed),
                            tracked,
                        ));
                        let _ = ctrl_cmd.reply_tx.send(HudControlResponse {
                            ok: true,
                            action: HudControlAction::ThreadsChanged,
                            deferred: false,
                            pid: my_pid,
                            message: format!(
                                "Woke HUD thread watcher ({tracked} active thread(s))."
                            ),
                        });
                    }
                    HudControlAction::StopSpeaking => {
                        tts.barge_in();
                        hud.set_tts_runtime_state(tts.is_enabled(), tts.is_loading(), false);
                        let _ = ctrl_cmd.reply_tx.send(HudControlResponse {
                            ok: true,
                            action: HudControlAction::StopSpeaking,
                            deferred: false,
                            pid: my_pid,
                            message: "Stopped active Copilot TTS playback.".to_string(),
                        });
                    }
                    HudControlAction::DictationHistoryChanged => {
                        let store = dictation_history_store
                            .lock()
                            .unwrap_or_else(|e| e.into_inner())
                            .clone();
                        sync_hud_dictation_history(&hud, &store);
                        let _ = ctrl_cmd.reply_tx.send(HudControlResponse {
                            ok: true,
                            action: HudControlAction::DictationHistoryChanged,
                            deferred: false,
                            pid: my_pid,
                            message: "Refreshed HUD Recent Dictations menu.".to_string(),
                        });
                    }
                    HudControlAction::Reload => {
                        if turn_running {
                            pending_control = Some(PendingControlAction::merge(
                                pending_control,
                                PendingControlAction::SoftReload,
                            ));
                            let _ = ctrl_cmd.reply_tx.send(HudControlResponse {
                                ok: true,
                                action: HudControlAction::Reload,
                                deferred: true,
                                pid: my_pid,
                                message: "Queued Copilot session reload; will run once the active turn finishes."
                                    .to_string(),
                            });
                        } else {
                            perform_soft_reload!(false, "Reloaded");
                            let _ = ctrl_cmd.reply_tx.send(HudControlResponse {
                                ok: true,
                                action: HudControlAction::Reload,
                                deferred: false,
                                pid: my_pid,
                                message: "Reloaded Copilot session (recycled agy acp, MCPs, config & profile.md)."
                                    .to_string(),
                            });
                        }
                    }
                    HudControlAction::Restart => {
                        if turn_running {
                            pending_control = Some(PendingControlAction::merge(
                                pending_control,
                                PendingControlAction::RestartHud,
                            ));
                            let _ = ctrl_cmd.reply_tx.send(HudControlResponse {
                                ok: true,
                                action: HudControlAction::Restart,
                                deferred: true,
                                pid: my_pid,
                                message: "Queued Copilot HUD restart; will restart cleanly once the active turn finishes."
                                    .to_string(),
                            });
                        } else {
                            let _ = ctrl_cmd.reply_tx.send(HudControlResponse {
                                ok: true,
                                action: HudControlAction::Restart,
                                deferred: false,
                                pid: my_pid,
                                message: "Restarting Copilot HUD cleanly…".to_string(),
                            });
                            // Wait briefly for the socket task to flush the JSON response
                            // before tearing down the control server and exiting/execing.
                            let _ = tokio::time::timeout(
                                std::time::Duration::from_millis(500),
                                ctrl_cmd.flushed_rx,
                            )
                            .await;
                            restart_requested = true;
                            break;
                        }
                    }
                }
            }
            _ = async {
                if let Some(task) = active_turn_task.as_mut() {
                    let _ = task.await;
                }
            }, if active_turn_task.is_some() => {
                active_turn_task = None;
                active_turn_stop = None;
                if let Ok(mut guard) = active_turn_stop_shared.lock() {
                    *guard = None;
                }
                if let Some(pending) = pending_control.take() {
                    match pending {
                        PendingControlAction::SoftReload => {
                            // Keep the just-finished turn reply visible while reloading
                            // `agy acp`, MCPs, `copilot.toml`, and `profile.md`.
                            perform_soft_reload!(false, "Reloaded");
                        }
                        PendingControlAction::RestartHud => {
                            restart_requested = true;
                            break;
                        }
                    }
                }
                if let Some(next_wakeup) = pending_wakeups.pop_front() {
                    start_wakeup_turn!(next_wakeup);
                } else if session.needs_proactive_recycle().is_some()
                    && prewarm_task.as_ref().is_none_or(|t| t.is_finished())
                {
                    prewarm_stop = Arc::new(AtomicBool::new(false));
                    prewarm_task = Some(spawn_background_recycle_prewarm(
                        &session,
                        cwd_override.clone(),
                        &prewarm_stop,
                        hud.clone(),
                        Arc::clone(&active_turn_stop_shared),
                        Arc::clone(&last_ctx_tokens),
                        Arc::clone(&last_cached_tokens),
                    ));
                }
            }
            maybe_rem = async {
                match reminder_events.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => std::future::pending().await,
                }
            }, if reminder_open => {
                let Some(ev) = maybe_rem else {
                    reminder_open = false;
                    continue;
                };
                tracing::info!(
                    reminder_id = ev.reminder.id,
                    title = %ev.reminder.title,
                    has_wake = ev.reminder.wake_prompt.is_some(),
                    "daemon reminder fired"
                );
                dispatch_hud_notification(
                    &hud,
                    NotificationRequest {
                        title: ev.reminder.title.clone(),
                        body: ev.reminder.message.clone(),
                        subtitle: Some("Copilot Reminder".to_string()),
                        sound: true,
                        toast: true,
                        badge: true,
                    },
                );
                if let Some(wake_prompt) = ev.reminder.wake_prompt {
                    let wakeup = WakeupTurn {
                        title: ev.reminder.title.clone(),
                        prompt: format!(
                            "[daemon-reminder #{}] title=\"{}\" message=\"{}\"\n\n{}",
                            ev.reminder.id, ev.reminder.title, ev.reminder.message, wake_prompt
                        ),
                    };
                    // Queue whenever an active_turn_task handle exists (even if just finished)
                    // so the completion arm always reaps it and drains pending_control first.
                    if active_turn_task.is_some() {
                        if pending_wakeups.len() >= MAX_PENDING_WAKEUPS {
                            pending_wakeups.pop_front();
                        }
                        pending_wakeups.push_back(wakeup);
                    } else {
                        start_wakeup_turn!(wakeup);
                    }
                }
            }
            _ = lock_poll_interval.tick() => {
                if let Some(ref hh) = hub_handle
                    && let Ok(Ok(RpcResult::Status(st))) = tokio::time::timeout(
                        std::time::Duration::from_millis(500),
                        control_client.call(Some("local"), RpcMethod::Status),
                    )
                    .await
                {
                    let is_locked =
                        st.screen_state == desktop_proto::ScreenState::ScreenLocked;
                    if last_reported_screen_locked != Some(is_locked) {
                        last_reported_screen_locked = Some(is_locked);
                        hh.report_presence(
                            is_locked,
                            !is_locked && active_turn_task.is_some(),
                            desktop_copilot::Clock::now(clock.as_ref()),
                        );
                    }
                }
                if active_turn_task.is_none()
                    && prewarm_task.as_ref().is_none_or(|t| t.is_finished())
                    && session.needs_proactive_recycle().is_some()
                {
                    prewarm_stop = Arc::new(AtomicBool::new(false));
                    prewarm_task = Some(spawn_background_recycle_prewarm(
                        &session,
                        cwd_override.clone(),
                        &prewarm_stop,
                        hud.clone(),
                        Arc::clone(&active_turn_stop_shared),
                        Arc::clone(&last_ctx_tokens),
                        Arc::clone(&last_cached_tokens),
                    ));
                }
            }
            maybe_hub = async {
                match hub_deliveries.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => std::future::pending().await,
                }
            }, if hub_open => {
                let Some(ev) = maybe_hub else {
                    hub_open = false;
                    continue;
                };
                match ev {
                    HubDeliveryEvent::DocsUpdated {
                        doc_keys,
                        conflict_paths,
                    } => {
                        tracing::info!(
                            ?doc_keys,
                            conflicts = conflict_paths.len(),
                            "synced updated Copilot docs from Fleet Hub"
                        );
                        if !conflict_paths.is_empty() {
                            dispatch_hud_notification(
                                &hud,
                                NotificationRequest {
                                    title: "Copilot Sync Conflict Saved".to_string(),
                                    body: format!(
                                        "Preserved {} conflict copy(ies) in Copilot memory dir.",
                                        conflict_paths.len()
                                    ),
                                    subtitle: Some("Fleet Sync".to_string()),
                                    sound: false,
                                    toast: true,
                                    badge: true,
                                },
                            );
                        }
                        let turn_running =
                            active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                        if turn_running {
                            if !matches!(pending_control, Some(PendingControlAction::RestartHud)) {
                                pending_control = Some(PendingControlAction::SoftReload);
                            }
                        } else {
                            perform_soft_reload!(false, "Synced");
                        }
                    }
                    HubDeliveryEvent::ReminderFired { reminder, .. } => {
                        tracing::info!(
                            reminder_id = reminder.id,
                            title = %reminder.title,
                            has_wake = reminder.wake_prompt.is_some(),
                            "fleet hub reminder fired"
                        );
                        dispatch_hud_notification(
                            &hud,
                            NotificationRequest {
                                title: reminder.title.clone(),
                                body: reminder.message.clone(),
                                subtitle: Some("Copilot Fleet Reminder".to_string()),
                                sound: true,
                                toast: true,
                                badge: true,
                            },
                        );
                        if let Some(wake_prompt) = reminder.wake_prompt {
                            let wakeup = WakeupTurn {
                                title: reminder.title.clone(),
                                prompt: format!(
                                    "[fleet-reminder #{}] title=\"{}\" message=\"{}\"\n\n{}",
                                    reminder.id, reminder.title, reminder.message, wake_prompt
                                ),
                            };
                            if active_turn_task.is_some() {
                                if pending_wakeups.len() >= MAX_PENDING_WAKEUPS {
                                    pending_wakeups.pop_front();
                                }
                                pending_wakeups.push_back(wakeup);
                            } else {
                                start_wakeup_turn!(wakeup);
                            }
                        }
                    }
                    HubDeliveryEvent::Notification {
                        mut notification,
                        origin_host,
                    } => {
                        tracing::info!(
                            origin = %origin_host,
                            title = %notification.title,
                            "fleet hub notification received"
                        );
                        if notification.subtitle.is_none() && !origin_host.trim().is_empty() {
                            notification.subtitle = Some(format!("From {}", origin_host.trim()));
                        }
                        dispatch_hud_notification(&hud, notification);
                    }
                    HubDeliveryEvent::ThreadsUpdated => {
                        let tracked = memory
                            .load_desk_state()
                            .map(|s| count_active_tracked_threads(&s.active_threads))
                            .unwrap_or(0);
                        let is_working =
                            active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                        hud.push_live_update(build_watcher_hud_live_update(
                            is_working,
                            last_ctx_tokens.load(Ordering::Relaxed),
                            last_cached_tokens.load(Ordering::Relaxed),
                            tracked,
                        ));
                    }
                }
            }
            maybe_ev = watcher_events.recv(), if watcher_open => {
                let Some(ev) = maybe_ev else {
                    watcher_open = false;
                    continue;
                };
                // Background events are persisted in `history.db` (`events` table) by
                // `ThreadWatcher`. Update the tracked-thread count badge quietly, send a
                // non-blocking OS notification + menu-bar unread badge when enabled, and
                // optionally enqueue a Copilot follow-up turn if `wake_prompt` was configured.
                if let Some(ref hh) = hub_handle {
                    hh.notify_local_change();
                }
                let tracked = memory
                    .load_desk_state()
                    .map(|s| count_active_tracked_threads(&s.active_threads))
                    .unwrap_or(0);
                let is_working = active_turn_task.as_ref().is_some_and(|t| !t.is_finished());
                tracing::debug!(
                    thread_id = %ev.thread_id,
                    previous_status = %ev.previous_status,
                    status = %ev.status,
                    tracked_threads = tracked,
                    notify_on_settle = ev.notify_on_settle,
                    has_wake = ev.wake_prompt.is_some(),
                    "processed background watcher event"
                );
                hud.push_live_update(build_watcher_hud_live_update(
                    is_working,
                    last_ctx_tokens.load(Ordering::Relaxed),
                    last_cached_tokens.load(Ordering::Relaxed),
                    tracked,
                ));
                let should_notify = ev.notify_on_settle
                    || ((active_cfg.notify_on_thread_events || watcher_notifications_enabled())
                        && should_notify_for_watcher_event(&ev.previous_status, &ev.status));
                if should_notify {
                    dispatch_hud_notification(&hud, build_watcher_os_notification_request(&ev));
                }
                if let Some(wake_prompt) = ev.wake_prompt {
                    let wakeup = WakeupTurn {
                        title: ev.title.clone(),
                        prompt: format!(
                            "[t3-thread-event] thread={} project={} host={} status={} ({} -> {})\nSummary: {}\n\n{}",
                            ev.thread_id,
                            ev.project,
                            ev.host,
                            ev.status,
                            ev.previous_status,
                            ev.status,
                            ev.notification,
                            wake_prompt
                        ),
                    };
                    // Queue whenever an active_turn_task handle exists (even if just finished)
                    // so the completion arm always reaps it and drains pending_control first.
                    if active_turn_task.is_some() {
                        if pending_wakeups.len() >= MAX_PENDING_WAKEUPS {
                            pending_wakeups.pop_front();
                        }
                        pending_wakeups.push_back(wakeup);
                    } else {
                        start_wakeup_turn!(wakeup);
                    }
                }
            }
        }
    }

    // Stop accepting new control commands and remove our control socket inode
    // BEFORE exiting or respawning so the replacement HUD binds cleanly.
    drop(control_server.take());

    prompt_gate.clear_any(|| hud.clear_permission_prompt());
    desktop_macos::hud::clear_hud_window_id_hook();
    desktop_macos::hud::clear_hud_window_ids_hook();
    drop(dictation_insert_tx);
    let mut dictation_insert_task = dictation_insert_task;
    if tokio::time::timeout(
        std::time::Duration::from_millis(500),
        &mut dictation_insert_task,
    )
    .await
    .is_err()
    {
        dictation_insert_task.abort();
    }
    // Dropping `wid_tx` lets `excl_task` send a best-effort clear and drop its UDS socket
    // cleanly; cap the wait so a stalled local daemon never delays HUD Quit/Restart.
    let mut excl_task = excl_task;
    if tokio::time::timeout(std::time::Duration::from_millis(500), &mut excl_task)
        .await
        .is_err()
    {
        excl_task.abort();
    }
    if restart_requested {
        let _ = tokio::time::timeout(
            std::time::Duration::from_secs(1),
            control_client.call(
                Some(host.as_str()),
                RpcMethod::Overlay(desktop_proto::OverlayParams {
                    items: Vec::new(),
                    clear: true,
                }),
            ),
        )
        .await;
    }
    watcher_stop.store(true, Ordering::Release);
    watcher_handle.shutdown().await;
    hub_stop.store(true, Ordering::Release);
    if let Some(hh) = hub_handle {
        hh.request_shutdown();
    }
    reminder_stop.store(true, Ordering::Relaxed);
    if let Some(rh) = reminder_handle {
        rh.shutdown().await;
    }
    stop_and_await_prewarm(&prewarm_stop, &mut prewarm_task).await;
    if let Some(mut task) = active_turn_task
        && tokio::time::timeout(std::time::Duration::from_secs(4), &mut task)
            .await
            .is_err()
    {
        task.abort();
        // Await the aborted task briefly so its RAII `ActiveWarmGuard` finishes
        // terminating any `agy acp` process group before HUD exit/restart.
        let _ = tokio::time::timeout(std::time::Duration::from_secs(2), &mut task).await;
    }
    // Dropping `session` terminates any warm `agy acp` child process cleanly via Drop
    // without wiping persisted `desk_state.json` transient pointers.
    drop(session);
    stt_status_task.abort();
    stt.shutdown().await;
    tts_echo_task.abort();
    tts.shutdown().await;
    if let Err(err) = memory.checkpoint_wal() {
        tracing::debug!(error = %err, "best-effort WAL checkpoint on HUD shutdown failed");
    }
    client.disconnect_all_remotes().await;
    control_client.disconnect_all_remotes().await;

    if restart_requested {
        let xpc_service = std::env::var("XPC_SERVICE_NAME").ok();
        let custom_label = std::env::var("AGENT_DESKTOP_COPILOT_LABEL").ok();
        let current_exe = std::env::current_exe().ok();
        let argv: Vec<OsString> = std::env::args_os().collect();
        let strategy = resolve_hud_restart_strategy(
            xpc_service.as_deref(),
            custom_label.as_deref(),
            current_exe,
            &argv,
        );
        let action = match strategy {
            HudRestartStrategy::LaunchdExitCode(code) => {
                tracing::info!(
                    exit_code = code,
                    "restarting LaunchAgent-managed Copilot HUD via non-zero exit"
                );
                HudShutdownAction::ExitCode(code)
            }
            HudRestartStrategy::ExecSelf {
                program,
                args,
                fallback_exit_code,
            } => {
                tracing::info!(
                    program = %program.display(),
                    "restarting standalone Copilot HUD via exec"
                );
                HudShutdownAction::Exec {
                    program,
                    args,
                    fallback_exit_code,
                }
            }
        };
        hud.shutdown_with(action);
    } else {
        hud.shutdown();
    }
}

/// Non-macOS fallback for `desktop copilot hud`.
#[cfg(not(target_os = "macos"))]
#[allow(clippy::too_many_arguments)]
pub fn run_hud(
    _socket: PathBuf,
    _fleet: PathBuf,
    _cfg: CopilotConfig,
    _cli_overrides: CopilotConfigOverrides,
    _host: String,
    _hotkey_override: Option<String>,
    _cwd_override: Option<PathBuf>,
) -> Result<()> {
    println!(
        "The native Menu-Bar + Global Hotkey Copilot HUD (`desktop copilot hud`) is macOS-only.\n\
         On Linux, use `desktop copilot ask \"<prompt>\"` (and `desktop copilot state` / `memory`)."
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activity_tracker_orders_phases_init_tools_and_cancel_cleanly() {
        let mut t = HudActivityTracker::new_starting();
        assert_eq!(t.lines(), vec!["⠋ Inspecting active window…"]);

        t.on_phase("Starting Hydrogen session…");
        assert_eq!(t.lines(), vec!["⠋ Starting Hydrogen session…"]);

        t.on_init("gemini-4-hydrogen", 24);
        assert_eq!(
            t.lines(),
            vec!["✓ Session ready (Hydrogen (Fast), 24 tools)"]
        );

        t.on_phase("Thinking…");
        assert_eq!(
            t.lines(),
            vec!["✓ Session ready (Hydrogen (Fast), 24 tools)", "⠋ Thinking…"]
        );

        t.on_tool_start(3, "run_command", Some("git status -sb"));
        assert_eq!(
            t.lines(),
            vec![
                "✓ Session ready (Hydrogen (Fast), 24 tools)",
                "⠋ run_command: git status -sb"
            ]
        );

        t.on_tool_done(3, "run_command", Some("git status -sb"), Some(0.25), false);
        assert_eq!(
            t.lines(),
            vec![
                "✓ Session ready (Hydrogen (Fast), 24 tools)",
                "✓ run_command: git status -sb (0.2s)"
            ]
        );

        t.on_phase("Thinking…");
        assert_eq!(
            t.finish_lines(),
            vec![
                "✓ Session ready (Hydrogen (Fast), 24 tools)",
                "✓ run_command: git status -sb (0.2s)"
            ]
        );

        t.on_tool_start(4, "run_command", Some("cargo test"));
        t.on_cancelled();
        assert_eq!(
            t.lines(),
            vec![
                "✓ Session ready (Hydrogen (Fast), 24 tools)",
                "✓ run_command: git status -sb (0.2s)",
                "✗ run_command: cargo test",
                "✗ Stopped by user"
            ]
        );

        let mut err_tracker = HudActivityTracker::new_starting();
        err_tracker.on_init("gemini-4-neon", 12);
        err_tracker.on_tool_start(1, "run_command", Some("cargo clippy"));
        assert_eq!(
            err_tracker.finish_error_lines(),
            vec![
                "✓ Session ready (Neon (Smart), 12 tools)",
                "✗ run_command: cargo clippy"
            ]
        );
    }

    #[test]
    fn validate_explicit_cwd_accepts_existing_dir_and_rejects_missing_path() {
        let tmp = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            validate_explicit_cwd(Some(tmp.path().to_path_buf())).unwrap(),
            Some(tmp.path().to_path_buf())
        );
        assert_eq!(validate_explicit_cwd(None).unwrap(), None);

        let missing = tmp.path().join("definitely-does-not-exist");
        assert!(validate_explicit_cwd(Some(missing)).is_err());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn watcher_hud_live_update_is_badge_only_and_never_injects_into_chat() {
        let update = build_watcher_hud_live_update(false, 12_345, 4_567, 2);
        assert!(!update.working);
        assert_eq!(update.context_tokens, Some(12_345));
        assert_eq!(update.cached_tokens, Some(4_567));
        assert_eq!(update.tracked_threads, Some(2));
        assert_eq!(update.phase_label, None);
        assert_eq!(update.activity_lines, None);
        assert_eq!(update.reply_text, None);
        assert_eq!(update.append_reply_delta, None);
    }

    #[test]
    fn hud_chip_model_label_strips_parenthetical_suffix() {
        assert_eq!(hud_chip_model_label("gemini-4-hydrogen"), "Hydrogen");
        assert_eq!(hud_chip_model_label("gemini-helium"), "Helium");
        assert_eq!(hud_chip_model_label("gemini-helium-low"), "Helium");
        assert_eq!(hud_chip_model_label("gemini-4-carbon"), "Carbon");
        assert_eq!(hud_chip_model_label("gemini-4-neon"), "Neon");
    }

    fn sample_window(
        id: u32,
        pid: u32,
        app_name: &str,
        bundle_id: Option<&str>,
        title: &str,
        focused: bool,
    ) -> WindowInfo {
        WindowInfo {
            id,
            app: desktop_proto::AppInfo {
                pid: Some(pid),
                name: app_name.to_string(),
                bundle_id: bundle_id.map(ToString::to_string),
                path: None,
                running: true,
            },
            title: title.to_string(),
            bounds: desktop_proto::Rect {
                x: 0.0,
                y: 0.0,
                width: 1200.0,
                height: 800.0,
            },
            display_index: Some(0),
            focused,
            minimized: false,
            on_screen: true,
            layer: 0,
            alpha: 1.0,
        }
    }

    #[test]
    fn select_focused_window_uses_previous_app_and_excludes_hud() {
        let windows = vec![
            sample_window(
                10,
                999,
                "AgentDesktop",
                Some("com.syz.agent-desktop"),
                "Copilot",
                true,
            ),
            sample_window(20, 401, "Safari", Some("com.apple.Safari"), "Docs", false),
            sample_window(
                35431,
                502,
                "T3 Code",
                Some("com.t3.code"),
                "agent-desktop / Copilot",
                false,
            ),
        ];

        // Priority 1: match previous_app by PID even when HUD holds macOS focus.
        let prev = PreviousAppHint {
            name: "T3 Code".into(),
            bundle_id: Some("com.t3.code".into()),
            pid: 502,
        };
        let selected = select_focused_window(&windows, Some(&prev), Some(999), Some(10));
        assert_eq!(selected.app.as_deref(), Some("T3 Code"));
        assert_eq!(selected.bundle_id.as_deref(), Some("com.t3.code"));
        assert_eq!(
            selected.window_title.as_deref(),
            Some("agent-desktop / Copilot")
        );
        assert_eq!(selected.window_id, Some(35431));

        // Priority 1 fallback: preserve app metadata when no normal visible window matches.
        let prev_no_win = PreviousAppHint {
            name: "Finder".into(),
            bundle_id: Some("com.apple.finder".into()),
            pid: 777,
        };
        let fallback_prev =
            select_focused_window(&windows, Some(&prev_no_win), Some(999), Some(10));
        assert_eq!(fallback_prev.app.as_deref(), Some("Finder"));
        assert_eq!(fallback_prev.bundle_id.as_deref(), Some("com.apple.finder"));
        assert_eq!(fallback_prev.window_id, None);

        // Priority 2: when previous_app is None, skip HUD (including non-bundle binary matched by PID/wid).
        let unbundled_hud = vec![
            sample_window(77, 8888, "desktop", None, "Copilot", true),
            sample_window(20, 401, "Safari", Some("com.apple.Safari"), "Docs", false),
        ];
        let no_prev = select_focused_window(&unbundled_hud, None, Some(8888), Some(77));
        assert_eq!(no_prev.app.as_deref(), Some("Safari"));
        assert_eq!(no_prev.window_id, Some(20));
    }

    #[test]
    fn permission_bridge_handles_allow_deny_disconnected_and_stop_cancels() {
        use std::sync::atomic::AtomicU64;
        use std::sync::mpsc;

        use desktop_copilot::PermissionDecision;

        let epoch = AtomicU64::new(0);
        let no_settle = std::time::Duration::ZERO;

        // 1. Allow decision
        let (tx, rx) = mpsc::channel();
        tx.send(true).unwrap();
        let stop = AtomicBool::new(false);
        let cancelled_cb = AtomicBool::new(false);
        let decision = await_hud_permission_decision(&rx, &stop, &epoch, 0, no_settle, || {
            cancelled_cb.store(true, Ordering::Relaxed);
        });
        assert_eq!(decision, PermissionDecision::Allow);
        assert!(!cancelled_cb.load(Ordering::Relaxed));

        // 2. Deny decision
        let (tx, rx) = mpsc::channel();
        tx.send(false).unwrap();
        let stop = AtomicBool::new(false);
        let cancelled_cb = AtomicBool::new(false);
        let decision = await_hud_permission_decision(&rx, &stop, &epoch, 0, no_settle, || {
            cancelled_cb.store(true, Ordering::Relaxed);
        });
        assert_eq!(decision, PermissionDecision::Deny);
        assert!(!cancelled_cb.load(Ordering::Relaxed));

        // 3. Disconnected sender while not stopped -> safe Deny
        let (tx, rx) = mpsc::channel::<bool>();
        drop(tx);
        let stop = AtomicBool::new(false);
        let cancelled_cb = AtomicBool::new(false);
        let decision = await_hud_permission_decision(&rx, &stop, &epoch, 0, no_settle, || {
            cancelled_cb.store(true, Ordering::Relaxed);
        });
        assert_eq!(decision, PermissionDecision::Deny);
        assert!(!cancelled_cb.load(Ordering::Relaxed));

        // 4. Stop trips while waiting -> invokes on_cancel and returns Cancel
        let (_tx, rx) = mpsc::channel::<bool>();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);
        let handle = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(40));
            stop_bg.store(true, Ordering::Release);
        });
        let cancelled_cb = AtomicBool::new(false);
        let decision = await_hud_permission_decision(&rx, &stop, &epoch, 0, no_settle, || {
            cancelled_cb.store(true, Ordering::Relaxed);
        });
        handle.join().unwrap();
        assert_eq!(decision, PermissionDecision::Cancel);
        assert!(cancelled_cb.load(Ordering::Relaxed));

        // 5. Stop + clear_permission_prompt race (stop=true and rx yields Ok(false)) -> Cancel
        let (tx, rx) = mpsc::channel::<bool>();
        let stop = AtomicBool::new(true);
        tx.send(false).unwrap();
        let cancelled_cb = AtomicBool::new(false);
        let decision = await_hud_permission_decision(&rx, &stop, &epoch, 0, no_settle, || {
            cancelled_cb.store(true, Ordering::Relaxed);
        });
        assert_eq!(decision, PermissionDecision::Cancel);
        assert!(cancelled_cb.load(Ordering::Relaxed));

        // 6. AppKit main-thread Stop/Submit/Reset race: cb(false) arrives just before the
        //    command bridge advances interrupt_epoch -> settle window classifies it as Cancel.
        let (tx, rx) = mpsc::channel::<bool>();
        let stop = AtomicBool::new(false);
        let shared_epoch = Arc::new(AtomicU64::new(7));
        let bg_epoch = Arc::clone(&shared_epoch);
        tx.send(false).unwrap();
        let handle = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(5));
            bg_epoch.fetch_add(1, Ordering::AcqRel);
        });
        let cancelled_cb = AtomicBool::new(false);
        let decision = await_hud_permission_decision(
            &rx,
            &stop,
            &shared_epoch,
            7,
            PERMISSION_DENY_CANCEL_SETTLE,
            || {
                cancelled_cb.store(true, Ordering::Relaxed);
            },
        );
        handle.join().unwrap();
        assert_eq!(decision, PermissionDecision::Cancel);
        assert!(cancelled_cb.load(Ordering::Relaxed));
    }

    #[test]
    fn permission_prompt_gate_blocks_stale_clear_from_dismissing_newer_prompt() {
        let gate = PermissionPromptGate::default();
        let cleared = AtomicBool::new(false);

        let gen1 = gate.begin_prompt(|| {});
        let gen2 = gate.begin_prompt(|| {});
        assert_ne!(gen1, gen2);

        // Stale gen1 clear from an orphaned blocking thread must NOT dismiss gen2.
        assert!(!gate.clear_if_matching(gen1, || {
            cleared.store(true, Ordering::Relaxed);
        }));
        assert!(!cleared.load(Ordering::Relaxed));

        // Matching gen2 clear DOES dismiss gen2.
        assert!(gate.clear_if_matching(gen2, || {
            cleared.store(true, Ordering::Relaxed);
        }));
        assert!(cleared.load(Ordering::Relaxed));

        // Coordinator clear_any invalidates gen2 so a subsequent late clear is a no-op.
        let late_cleared = AtomicBool::new(false);
        gate.clear_any(|| {});
        assert!(!gate.clear_if_matching(gen2, || {
            late_cleared.store(true, Ordering::Relaxed);
        }));
        assert!(!late_cleared.load(Ordering::Relaxed));
    }

    #[test]
    fn sync_session_usage_counters_mirrors_cold_session_zero_usage() {
        use std::sync::atomic::AtomicU64;

        let tmp = tempfile::tempdir().expect("tempdir");
        let cfg = CopilotConfig::with_memory_dir(tmp.path().join("copilot"));
        let clock = Arc::new(SystemClock);
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory).with_http_mcp_settle_ms(0);
        let ctx = AtomicU64::new(999);
        let cached = AtomicU64::new(555);

        let (c, k) = sync_session_usage_counters(&session, &ctx, &cached);
        assert_eq!((c, k), (0, 0));
        assert_eq!(ctx.load(Ordering::Relaxed), 0);
        assert_eq!(cached.load(Ordering::Relaxed), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn select_model_preserves_live_usage_across_hot_acp_switch() {
        use std::os::unix::fs::PermissionsExt as _;
        use std::sync::atomic::AtomicU64;

        let tmp = tempfile::tempdir().expect("tempdir");
        let script_path = tmp.path().join("fake-agy-hot-switch.sh");
        let script = r###"#!/bin/sh
set -u
SESSION_ID="acp-hot-$$"
extract_id() { printf '%s\n' "$1" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p'; }
extract_str() { printf '%s\n' "$1" | sed -n "s/.*\"$2\":\"\\([^\"]*\\)\".*/\\1/p"; }
while IFS= read -r line; do
  [ -z "$line" ] && continue
  METHOD="$(extract_str "$line" "method")"
  ID="$(extract_id "$line")"
  case "$METHOD" in
    initialize)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":1,"agentCapabilities":{},"agentInfo":{"name":"fake-acp","version":"1.0"}}}\n' "$ID"
      ;;
    session/new)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"sessionId":"%s","models":{},"modes":{},"configOptions":[]}}\n' "$ID" "$SESSION_ID"
      ;;
    session/set_config_option)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":[]}}\n' "$ID"
      ;;
    session/prompt)
      printf '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"%s","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"ok"}}}}\n' "$SESSION_ID"
      printf '{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"%s","update":{"sessionUpdate":"usage_update","used":4321,"_meta":{"antigravity":{"turnUsage":{"inputTokens":1121,"outputTokens":10,"cachedReadTokens":3200,"thoughtTokens":0,"totalTokens":1131}}}}}}\n' "$SESSION_ID"
      printf '{"jsonrpc":"2.0","id":%s,"result":{"stopReason":"end_turn","usage":{"inputTokens":1121,"outputTokens":10,"cachedReadTokens":3200,"thoughtTokens":0,"totalTokens":1131}}}\n' "$ID"
      ;;
  esac
done
"###;
        std::fs::write(&script_path, script).expect("write fake acp script");
        let mut perms = std::fs::metadata(&script_path)
            .expect("script metadata")
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).expect("chmod +x fake acp script");

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("copilot"));
        cfg.agy_bin = script_path;
        let clock = Arc::new(SystemClock);
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session = AgyStreamSession::new(cfg, clock, memory).with_http_mcp_settle_ms(0);

        let stop = AtomicBool::new(false);
        let outcome = session
            .send_turn(
                "Ping",
                StreamTurnOptions {
                    cwd: Some(tmp.path().to_path_buf()),
                    timeout_ms: Some(10_000),
                    ..StreamTurnOptions::default()
                },
                &stop,
            )
            .await
            .expect("turn 1 succeeds");
        assert_eq!(outcome.usage.context_tokens, 4321);
        assert_eq!(outcome.usage.cache_read_tokens, 3200);
        let pid_before = session.child_pid().expect("warm pid after turn 1");

        // Hot-switch model in place over ACP session/set_config_option.
        session
            .set_model("gemini-4-neon")
            .expect("hot model switch succeeds");
        assert_eq!(session.child_pid(), Some(pid_before));

        let last_ctx = AtomicU64::new(0);
        let last_cached = AtomicU64::new(0);
        let (ctx_after, cached_after) =
            sync_session_usage_counters(&session, &last_ctx, &last_cached);
        assert_eq!(ctx_after, 4321);
        assert_eq!(cached_after, 3200);
        assert_eq!(last_ctx.load(Ordering::Relaxed), 4321);
        assert_eq!(last_cached.load(Ordering::Relaxed), 3200);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn background_prewarm_lifecycle_warms_and_stops_cleanly() {
        use std::os::unix::fs::PermissionsExt as _;

        let tmp = tempfile::tempdir().expect("tempdir");
        let script_path = tmp.path().join("fake-agy-hud-prewarm.sh");
        let script = r###"#!/bin/sh
set -u
SESSION_ID="acp-hud-prewarm-$$"
extract_id() { printf '%s\n' "$1" | sed -n 's/.*"id":\([0-9][0-9]*\).*/\1/p'; }
extract_str() { printf '%s\n' "$1" | sed -n "s/.*\"$2\":\"\\([^\"]*\\)\".*/\\1/p"; }
while IFS= read -r line; do
  [ -z "$line" ] && continue
  METHOD="$(extract_str "$line" "method")"
  ID="$(extract_id "$line")"
  case "$METHOD" in
    initialize)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"protocolVersion":1,"agentCapabilities":{}}}\n' "$ID"
      ;;
    session/new)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"sessionId":"%s"}}\n' "$ID" "$SESSION_ID"
      ;;
    session/set_config_option)
      printf '{"jsonrpc":"2.0","id":%s,"result":{"configOptions":[]}}\n' "$ID"
      ;;
  esac
done
"###;
        std::fs::write(&script_path, script).expect("write fake acp script");
        let mut perms = std::fs::metadata(&script_path)
            .expect("script metadata")
            .permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&script_path, perms).expect("chmod +x fake acp script");

        let mut cfg = CopilotConfig::with_memory_dir(tmp.path().join("copilot"));
        cfg.agy_bin = script_path;
        let clock = Arc::new(SystemClock);
        let memory = Arc::new(MemoryStore::new(cfg.clone(), clock.clone()));
        let session =
            Arc::new(AgyStreamSession::new(cfg, clock, memory).with_http_mcp_settle_ms(0));

        let prewarm_stop = Arc::new(AtomicBool::new(false));
        let mut prewarm_task = Some(spawn_background_prewarm(
            &session,
            Some(tmp.path().to_path_buf()),
            &prewarm_stop,
        ));
        if let Some(task) = prewarm_task.take() {
            task.await.expect("prewarm task joins cleanly");
        }
        assert!(session.is_warm());
        assert!(session.needs_turn1_preamble());
        assert_eq!(session.usage().turn_count, 0);

        // Reset + re-prewarm + stop_and_await_prewarm cleanup path.
        session.reset().expect("reset clears warm process");
        assert!(!session.is_warm());

        let stop2 = Arc::new(AtomicBool::new(false));
        let mut task2 = Some(spawn_background_prewarm(
            &session,
            Some(tmp.path().to_path_buf()),
            &stop2,
        ));
        stop_and_await_prewarm(&stop2, &mut task2).await;
        assert!(task2.is_none());
        assert!(stop2.load(Ordering::Acquire));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn parse_hud_hotkey_accepts_option_and_cmd_shift_combos() {
        let ctrl_opt = parse_hud_hotkey("ctrl+option+space").expect("ctrl+option+space");
        assert_eq!(ctrl_opt.key_code, desktop_macos::hud::KEY_CODE_SPACE);
        assert!(ctrl_opt.control);
        assert!(ctrl_opt.option);
        assert!(!ctrl_opt.command);
        assert!(!ctrl_opt.shift);

        let opt = parse_hud_hotkey("option+space").expect("option+space");
        assert_eq!(opt.key_code, desktop_macos::hud::KEY_CODE_SPACE);
        assert!(opt.option);
        assert!(!opt.command);
        assert!(!opt.shift);
        assert!(!opt.control);

        let alt = parse_hud_hotkey("alt+space").expect("alt+space");
        assert_eq!(alt, opt);

        let cmd_shift = parse_hud_hotkey("cmd+shift+space").expect("cmd+shift+space");
        assert_eq!(cmd_shift.key_code, desktop_macos::hud::KEY_CODE_SPACE);
        assert!(cmd_shift.command);
        assert!(cmd_shift.shift);
        assert!(!cmd_shift.option);

        assert!(parse_hud_hotkey("hyper+space").is_err());

        assert_eq!(
            parse_hud_voice_trigger("double_option").expect("double_option"),
            desktop_macos::hud::HudVoiceTrigger::DoubleTapModifier(
                desktop_macos::hud::HudModifierKey::Option
            )
        );
        assert_eq!(
            parse_hud_voice_trigger("double-alt").expect("double-alt"),
            desktop_macos::hud::HudVoiceTrigger::DoubleTapModifier(
                desktop_macos::hud::HudModifierKey::Option
            )
        );
        assert_eq!(
            parse_hud_voice_trigger("option+shift+space").expect("key combo"),
            desktop_macos::hud::HudVoiceTrigger::KeyCombo(
                parse_hud_hotkey("option+shift+space").unwrap()
            )
        );
        assert_eq!(
            parse_hud_voice_trigger("double_control").expect("double_control"),
            desktop_macos::hud::HudVoiceTrigger::default_dictation()
        );

        // Dictation trigger conflict resolution against HUD hotkey (including CLI overrides) and
        // Copilot voice hotkey.
        let hud_hk = desktop_macos::hud::HudHotkey::default();
        let voice_hk = Some(desktop_macos::hud::HudVoiceTrigger::default_voice());
        let default_dict = DictationConfig::default();
        assert_eq!(
            resolve_dictation_trigger(&default_dict, hud_hk, voice_hk, true),
            Some(desktop_macos::hud::HudVoiceTrigger::default_dictation())
        );

        // Conflicts with Copilot voice hotkey -> disabled safely.
        let mut collide_voice = default_dict.clone();
        collide_voice.hotkey = Some("double_option".into());
        assert_eq!(
            resolve_dictation_trigger(&collide_voice, hud_hk, voice_hk, true),
            None
        );
        // Allowed when Copilot STT is disabled.
        assert_eq!(
            resolve_dictation_trigger(&collide_voice, hud_hk, voice_hk, false),
            voice_hk
        );

        // Conflicts with CLI-overridden HUD toggle hotkey -> disabled safely.
        let custom_hud = parse_hud_hotkey("ctrl+shift+d").unwrap();
        let mut collide_hud = default_dict.clone();
        collide_hud.hotkey = Some("ctrl+shift+d".into());
        assert_eq!(
            resolve_dictation_trigger(&collide_hud, custom_hud, voice_hk, true),
            None
        );

        // Disabled dictation returns None.
        let mut disabled = default_dict.clone();
        disabled.enabled = false;
        assert_eq!(
            resolve_dictation_trigger(&disabled, hud_hk, voice_hk, true),
            None
        );

        // DictationInsertMethod maps cleanly to macOS TextInsertMethod.
        assert_eq!(
            to_macos_insert_method(&default_dict),
            desktop_macos::TextInsertMethod::Paste {
                restore_clipboard: true,
                settle_ms: desktop_copilot::DEFAULT_DICTATION_PASTE_SETTLE_MS,
            }
        );
        let type_dict = DictationConfig {
            insert_method: DictationInsertMethod::Type,
            ..default_dict
        };
        assert_eq!(
            to_macos_insert_method(&type_dict),
            desktop_macos::TextInsertMethod::Type
        );
    }

    #[test]
    fn select_focused_window_preserves_window_id_and_title_across_space_layer_helper_and_stale_app_edge_cases()
     {
        // 1. Electron/Chromium untitled 1x1 sentinel window listed before real titled window
        //    (even when CoreGraphics' first-hit heuristic marks the sentinel `focused = true`):
        //    must pick the substantial titled window (w=6443), not the helper sentinel.
        let mut sentinel = sample_window(
            6499,
            502,
            "T3 Code (Beta)",
            Some("com.t3tools.t3code"),
            "",
            true,
        );
        sentinel.bounds.width = 1.0;
        sentinel.bounds.height = 1.0;
        let real_t3 = sample_window(
            6443,
            502,
            "T3 Code (Beta)",
            Some("com.t3tools.t3code"),
            "agent-desktop / Copilot HUD",
            false,
        );
        let t3_prev = PreviousAppHint {
            name: "T3 Code (Beta)".into(),
            bundle_id: Some("com.t3tools.t3code".into()),
            pid: 502,
        };
        let picked = select_focused_window(
            &[sentinel.clone(), real_t3.clone()],
            Some(&t3_prev),
            Some(999),
            Some(10),
        );
        assert_eq!(picked.app.as_deref(), Some("T3 Code (Beta)"));
        assert_eq!(picked.window_id, Some(6443));
        assert_eq!(
            picked.window_title.as_deref(),
            Some("agent-desktop / Copilot HUD")
        );

        // 1b. Without previous_app (e.g. `desktop copilot ask`), a 1x1 focused sentinel ahead of
        //     the same app's real window still resolves to the real window (w=6443).
        let picked_cli = select_focused_window_without_previous_app(
            &[sentinel.clone(), real_t3.clone()],
            None,
            None,
        );
        assert_eq!(picked_cli.window_id, Some(6443));

        // 1c. Even when window titles are empty (no Screen Recording permission), a full-size
        //     window beats a 1x1 sentinel on size alone.
        let mut untitled_full = real_t3.clone();
        untitled_full.title.clear();
        let picked_untitled = select_focused_window(
            &[sentinel, untitled_full],
            Some(&t3_prev),
            Some(999),
            Some(10),
        );
        assert_eq!(picked_untitled.window_id, Some(6443));

        // 1d. Status item at layer=25 with `focused=true` must NOT beat the app's layer=0 window.
        let mut status_item = sample_window(
            6498,
            502,
            "T3 Code (Beta)",
            Some("com.t3tools.t3code"),
            "",
            true,
        );
        status_item.layer = 25;
        status_item.bounds.width = 28.0;
        status_item.bounds.height = 22.0;
        let picked_over_status = select_focused_window(
            &[status_item, real_t3.clone()],
            Some(&t3_prev),
            Some(999),
            Some(10),
        );
        assert_eq!(picked_over_status.window_id, Some(6443));

        // 2. Turns 3-5 drop regression: `T3 Code (Beta)` window temporarily `!on_screen`
        //    (macOS fullscreen/Space switch, still `!minimized`) must preserve w= and window=.
        let mut offscreen_t3 = real_t3;
        offscreen_t3.on_screen = false;
        let hud_win = sample_window(
            10,
            999,
            "AgentDesktop",
            Some("com.syz.agent-desktop"),
            "Copilot",
            true,
        );
        let picked_offscreen = select_focused_window(
            &[hud_win.clone(), offscreen_t3],
            Some(&t3_prev),
            Some(999),
            Some(10),
        );
        assert_eq!(picked_offscreen.app.as_deref(), Some("T3 Code (Beta)"));
        assert_eq!(picked_offscreen.window_id, Some(6443));
        assert_eq!(
            picked_offscreen.window_title.as_deref(),
            Some("agent-desktop / Copilot HUD")
        );

        // 3. Turn 6 drop regression: `Helium` window on a non-zero layer (e.g. sheet/floating)
        //    must preserve w= and window= instead of falling back to bare `app=Helium`.
        let mut floating_helium = sample_window(
            6608,
            603,
            "Helium",
            Some("net.imput.helium"),
            "agent-desktop PR #61",
            false,
        );
        floating_helium.layer = 3;
        let helium_prev = PreviousAppHint {
            name: "Helium".into(),
            bundle_id: Some("net.imput.helium".into()),
            pid: 603,
        };
        let picked_floating = select_focused_window(
            &[hud_win.clone(), floating_helium],
            Some(&helium_prev),
            Some(999),
            Some(10),
        );
        assert_eq!(picked_floating.app.as_deref(), Some("Helium"));
        assert_eq!(picked_floating.window_id, Some(6608));
        assert_eq!(
            picked_floating.window_title.as_deref(),
            Some("agent-desktop PR #61")
        );

        // 4. Stale `previous_app` while HUD is pinned and another non-HUD window IS `focused=true`:
        //    recovers the genuinely focused window's w= and window=.
        let focused_helium = sample_window(
            6608,
            603,
            "Helium",
            Some("net.imput.helium"),
            "agent-desktop PR #61",
            true,
        );
        let picked_stale = select_focused_window(
            &[hud_win.clone(), focused_helium.clone()],
            Some(&t3_prev),
            Some(999),
            Some(10),
        );
        assert_eq!(picked_stale.app.as_deref(), Some("Helium"));
        assert_eq!(picked_stale.window_id, Some(6608));
        assert_eq!(
            picked_stale.window_title.as_deref(),
            Some("agent-desktop PR #61")
        );

        // 5. `previous_app` accidentally captured as `AgentDesktop` (e.g. desktopd with another PID)
        //    is ignored and falls back to the frontmost real user window.
        let daemon_prev = PreviousAppHint {
            name: "AgentDesktop".into(),
            bundle_id: Some("com.syz.agent-desktop".into()),
            pid: 1234,
        };
        let picked_non_daemon = select_focused_window(
            &[hud_win, focused_helium],
            Some(&daemon_prev),
            Some(999),
            Some(10),
        );
        assert_eq!(picked_non_daemon.app.as_deref(), Some("Helium"));
        assert_eq!(picked_non_daemon.window_id, Some(6608));
    }

    #[test]
    fn copilot_toml_loads_on_startup_and_reloads_with_safe_fallback() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mem_dir = tmp.path().join("copilot");
        std::fs::create_dir_all(&mem_dir).expect("mkdir");
        let toml_path = mem_dir.join("copilot.toml");
        std::fs::write(
            &toml_path,
            "model = \"gemini-4-neon\"\ndefault_effort = \"high\"\nhttp_mcp_settle_ms = 1200\nunsafe_skip_permissions = true\n",
        )
        .expect("write copilot.toml");

        let base_overrides = CopilotConfigOverrides {
            memory_dir: Some(mem_dir.clone()),
            ..Default::default()
        };
        // Startup loads copilot.toml and applies CLI overrides on top.
        let loaded = build_copilot_config(base_overrides.clone()).expect("load copilot.toml");
        assert_eq!(loaded.memory_dir, mem_dir);
        assert_eq!(loaded.model, "gemini-4-neon");
        assert_eq!(loaded.default_effort, LlmEffort::High);
        assert_eq!(loaded.http_mcp_settle_ms, 1200);
        assert!(loaded.unsafe_skip_permissions);

        let cli_overrides = CopilotConfigOverrides {
            memory_dir: Some(mem_dir.clone()),
            model: Some("gemini-helium".into()),
            effort: Some(LlmEffort::Low),
            agy_bin: Some(PathBuf::from("/custom/bin/agy")),
            sandbox_mode: None,
            unsafe_skip_permissions: false,
        };
        let cli_cfg = build_copilot_config(cli_overrides.clone()).expect("cli overrides");
        assert_eq!(cli_cfg.model, "gemini-helium");
        assert_eq!(cli_cfg.default_effort, LlmEffort::Low);
        assert_eq!(cli_cfg.agy_bin, PathBuf::from("/custom/bin/agy"));
        assert!(cli_cfg.unsafe_skip_permissions);

        // Soft reload picks up edited copilot.toml values (including turning OFF
        // unsafe_skip_permissions when it was not set via CLI) while preserving all
        // explicit CLI overrides (--model, --effort, --agy-bin).
        std::fs::write(
            &toml_path,
            "model = \"gemini-4-hydrogen\"\ndefault_effort = \"medium\"\nhttp_mcp_settle_ms = 500\nunsafe_skip_permissions = false\n",
        )
        .expect("update copilot.toml");
        let reloaded = reload_copilot_config_from_disk(&loaded, &base_overrides);
        assert_eq!(reloaded.model, "gemini-4-hydrogen");
        assert_eq!(reloaded.default_effort, LlmEffort::Medium);
        assert_eq!(reloaded.http_mcp_settle_ms, 500);
        assert!(!reloaded.unsafe_skip_permissions);

        let reloaded_keep_cli = reload_copilot_config_from_disk(&cli_cfg, &cli_overrides);
        assert_eq!(reloaded_keep_cli.model, "gemini-helium");
        assert_eq!(reloaded_keep_cli.default_effort, LlmEffort::Low);
        assert_eq!(reloaded_keep_cli.agy_bin, PathBuf::from("/custom/bin/agy"));
        assert!(!reloaded_keep_cli.unsafe_skip_permissions);

        // Malformed TOML falls back safely to previous config instead of crashing reload.
        std::fs::write(&toml_path, "model = [invalid toml").expect("corrupt toml");
        let fallback = reload_copilot_config_from_disk(&reloaded, &base_overrides);
        assert_eq!(fallback, reloaded);

        // Conflicting --sandbox-mode review + --unsafe-skip-permissions is rejected cleanly.
        let conflict = build_copilot_config(CopilotConfigOverrides {
            memory_dir: Some(mem_dir),
            sandbox_mode: Some(SandboxMode::Review),
            unsafe_skip_permissions: true,
            ..Default::default()
        });
        assert!(conflict.is_err());
    }

    #[test]
    fn copilot_toml_watcher_config_loads_from_parent_agent_desktop_dir() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let config_dir = tmp.path().join("agent-desktop");
        let mem_dir = config_dir.join("copilot");
        std::fs::create_dir_all(&mem_dir).expect("mkdir");

        // Without copilot.toml, watcher.notify_on_settle_default defaults to false.
        let default_cfg = build_copilot_config(CopilotConfigOverrides {
            memory_dir: Some(mem_dir.clone()),
            ..Default::default()
        })
        .expect("default config");
        assert!(!default_cfg.watcher.notify_on_settle_default);

        // Parent .../agent-desktop/copilot.toml is picked up when --memory-dir is .../agent-desktop/copilot.
        std::fs::write(
            config_dir.join("copilot.toml"),
            "[watcher]\nnotify_on_settle_default = true\n",
        )
        .expect("write parent copilot.toml");
        let loaded = build_copilot_config(CopilotConfigOverrides {
            memory_dir: Some(mem_dir.clone()),
            ..Default::default()
        })
        .expect("load parent copilot.toml");
        assert!(loaded.watcher.notify_on_settle_default);
        assert_eq!(loaded.memory_dir, mem_dir);

        // Backward-compatible empty [watcher] section keeps default false.
        std::fs::write(config_dir.join("copilot.toml"), "[watcher]\n")
            .expect("write empty watcher");
        let empty_watcher = build_copilot_config(CopilotConfigOverrides {
            memory_dir: Some(mem_dir),
            ..Default::default()
        })
        .expect("load empty watcher");
        assert!(!empty_watcher.watcher.notify_on_settle_default);
    }

    #[test]
    fn restart_strategy_and_pending_control_merge_behave_cleanly() {
        // LaunchAgent detection (default label and custom label).
        assert!(is_managed_by_copilot_launchd(
            Some("com.syz.agent-desktop-copilot"),
            None
        ));
        assert!(is_managed_by_copilot_launchd(
            Some("com.example.custom-copilot"),
            Some("com.example.custom-copilot")
        ));
        assert!(!is_managed_by_copilot_launchd(None, None));
        assert!(!is_managed_by_copilot_launchd(Some("0"), None));
        assert!(!is_managed_by_copilot_launchd(
            Some("application.com.mitchellh.ghostty.12345"),
            None
        ));

        let argv = vec![
            OsString::from("/Applications/AgentDesktop.app/Contents/MacOS/desktop"),
            OsString::from("copilot"),
            OsString::from("hud"),
            OsString::from("--model"),
            OsString::from("gemini-4-neon"),
        ];

        // Launchd-managed -> non-zero exit code so KeepAlive.SuccessfulExit=false respawns.
        let launchd_strat = resolve_hud_restart_strategy(
            Some("com.syz.agent-desktop-copilot"),
            None,
            Some(PathBuf::from(
                "/Applications/AgentDesktop.app/Contents/MacOS/desktop",
            )),
            &argv,
        );
        assert_eq!(
            launchd_strat,
            HudRestartStrategy::LaunchdExitCode(HUD_RESTART_EXIT_CODE)
        );
        assert_ne!(HUD_RESTART_EXIT_CODE, 0);

        // Manual run -> exec current_exe with original arguments (skipping argv[0]).
        let manual_strat = resolve_hud_restart_strategy(
            Some("0"),
            None,
            Some(PathBuf::from("/usr/local/bin/desktop")),
            &argv,
        );
        assert_eq!(
            manual_strat,
            HudRestartStrategy::ExecSelf {
                program: PathBuf::from("/usr/local/bin/desktop"),
                args: argv[1..].to_vec(),
                fallback_exit_code: HUD_RESTART_EXIT_CODE,
            }
        );

        // Pending control merge: hard restart always supersedes soft reload.
        assert_eq!(
            PendingControlAction::merge(None, PendingControlAction::SoftReload),
            PendingControlAction::SoftReload
        );
        assert_eq!(
            PendingControlAction::merge(
                Some(PendingControlAction::SoftReload),
                PendingControlAction::RestartHud
            ),
            PendingControlAction::RestartHud
        );
        assert_eq!(
            PendingControlAction::merge(
                Some(PendingControlAction::RestartHud),
                PendingControlAction::SoftReload
            ),
            PendingControlAction::RestartHud
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hud_control_socket_enforces_0600_handles_reload_restart_and_cleans_up_on_drop() {
        use std::os::unix::fs::PermissionsExt as _;

        let tmp = tempfile::tempdir().expect("tempdir");
        let sock_path = tmp.path().join("copilot-hud.sock");

        // Missing socket yields a clear actionable error.
        let err = send_hud_control(&sock_path, HudControlAction::Reload)
            .await
            .expect_err("missing socket must fail");
        assert!(err.to_string().contains("Copilot HUD is not running"));

        // Refuse to overwrite a non-socket regular file at the control socket path.
        let regular_file = tmp.path().join("do-not-delete.toml");
        std::fs::write(&regular_file, "important = true\n").expect("write regular file");
        let non_sock_err = HudControlServer::bind(regular_file.clone())
            .err()
            .expect("must refuse to overwrite regular file");
        assert!(
            non_sock_err.to_string().contains("non-socket"),
            "unexpected error: {non_sock_err}"
        );
        assert_eq!(
            std::fs::read_to_string(&regular_file).expect("regular file intact"),
            "important = true\n"
        );

        // Bind server and verify strict 0600 permissions.
        let (server, mut rx) = HudControlServer::bind(sock_path.clone()).expect("bind control");
        let mode = std::fs::metadata(&sock_path)
            .expect("sock metadata")
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);

        // Binding a second server while the first is live fails without clobbering it.
        assert!(HudControlServer::bind(sock_path.clone()).is_err());

        // Spawn handler simulating an active turn (deferring reload & restart).
        let handler = tokio::spawn(async move {
            let mut handled = Vec::new();
            while let Some(cmd) = rx.recv().await {
                let action = cmd.request.action;
                handled.push(action);
                let deferred =
                    matches!(action, HudControlAction::Reload | HudControlAction::Restart);
                let _ = cmd.reply_tx.send(HudControlResponse {
                    ok: true,
                    action,
                    deferred,
                    pid: std::process::id(),
                    message: format!("handled {:?}", action),
                });
                let _ = tokio::time::timeout(std::time::Duration::from_millis(500), cmd.flushed_rx)
                    .await;
                if handled.len() == 3 {
                    break;
                }
            }
            handled
        });

        let ping = send_hud_control(&sock_path, HudControlAction::Ping)
            .await
            .expect("ping");
        assert!(ping.ok);
        assert!(!ping.deferred);
        assert_eq!(ping.pid, std::process::id());

        let reload = send_hud_control(&sock_path, HudControlAction::Reload)
            .await
            .expect("reload");
        assert!(reload.ok);
        assert!(reload.deferred);

        let restart = send_hud_control(&sock_path, HudControlAction::Restart)
            .await
            .expect("restart");
        assert!(restart.ok);
        assert!(restart.deferred);

        let handled = handler.await.expect("handler join");
        assert_eq!(
            handled,
            vec![
                HudControlAction::Ping,
                HudControlAction::Reload,
                HudControlAction::Restart
            ]
        );

        // Dropping server unlinks its socket file cleanly.
        drop(server);
        assert!(!sock_path.exists());

        // Stale leftover socket path is recovered automatically on next bind.
        // Use a `UnixDatagram` socket (then drop it) rather than `UnixListener`:
        // on macOS without atomic `SOCK_CLOEXEC`, a concurrent test spawning a
        // child process can inherit a `UnixListener` FD between `socket()` and
        // `fcntl(FD_CLOEXEC)`, keeping the socket in `LISTEN` state after `drop`
        // and causing `UnixStream::connect` to succeed falsely. A dropped
        // `UnixDatagram` creates the exact same `S_IFSOCK` inode (`ECONNREFUSED`
        // once closed, or `EPROTOTYPE` even if inherited), exercising real
        // stale-socket recovery deterministically under parallel test load.
        use std::os::unix::fs::FileTypeExt as _;
        let stale_socket =
            std::os::unix::net::UnixDatagram::bind(&sock_path).expect("bind stale sock");
        drop(stale_socket);
        assert!(sock_path.exists());
        assert!(
            std::fs::symlink_metadata(&sock_path)
                .expect("stale sock metadata")
                .file_type()
                .is_socket()
        );
        let (recovered, _rx2) =
            HudControlServer::bind(sock_path.clone()).expect("recover stale socket");
        assert!(sock_path.exists());
        drop(recovered);
        assert!(!sock_path.exists());
    }

    #[test]
    fn build_osascript_notify_args_prevents_injection_and_sanitizes_fields() {
        // 1. Minimal title + body (no subtitle, no sound).
        let args = build_osascript_notify_args("Build Done", "All tests passed", None, false)
            .expect("basic notify args");
        assert_eq!(args.len(), 5);
        assert_eq!(args[0], "-e");
        assert!(args[1].contains("on run argv"));
        assert!(args[1].contains("item 1 of argv"));
        assert!(args[1].contains("item 2 of argv"));
        assert!(!args[1].contains("item 3 of argv"));
        assert!(!args[1].contains("sound name"));
        assert_eq!(args[2], "--");
        assert_eq!(args[3], "All tests passed");
        assert_eq!(args[4], "Build Done");

        // 2. With subtitle and sound.
        let with_sub_sound = build_osascript_notify_args(
            "PR Ready",
            "Checks green on main",
            Some("agent-desktop"),
            true,
        )
        .expect("subtitle + sound args");
        assert_eq!(with_sub_sound.len(), 6);
        assert!(with_sub_sound[1].contains("subtitle (item 3 of argv)"));
        assert!(with_sub_sound[1].contains(&format!(
            "sound name \"{DEFAULT_MACOS_NOTIFICATION_SOUND}\""
        )));
        assert_eq!(with_sub_sound[2], "--");
        assert_eq!(with_sub_sound[3], "Checks green on main");
        assert_eq!(with_sub_sound[4], "PR Ready");
        assert_eq!(with_sub_sound[5], "agent-desktop");

        // 3. Injection payloads: quotes, backslashes, newlines, shell subshells,
        //    leading hyphens, control chars, and bidi overrides must NEVER appear
        //    in the AppleScript source and must be safely sanitized in positional argv.
        let evil_title = "-e \" & do shell script \"id\" \\ \n\t\x07\u{202E}Alert";
        let evil_body = "--evil $(rm -rf /); `whoami` \"quoted\" \\path\\to\r\nline2\x00\u{2066}!";
        let evil_sub = "-l JavaScript\n\"sub\"\\x\x1b[31m";
        let safe_args = build_osascript_notify_args(evil_title, evil_body, Some(evil_sub), true)
            .expect("sanitized injection args");
        // Script source is strictly static and contains zero user payload.
        assert!(!safe_args[1].contains("do shell script"));
        assert!(!safe_args[1].contains("whoami"));
        assert!(!safe_args[1].contains("JavaScript"));
        // `--` stops osascript option parsing so leading `-e`/`--evil`/`-l` stay plain argv.
        assert_eq!(safe_args[2], "--");
        // Control chars, bidi overrides, and newlines are stripped/collapsed in argv.
        assert_eq!(
            safe_args[3],
            "--evil $(rm -rf /); `whoami` \"quoted\" \\path\\to line2!"
        );
        assert_eq!(safe_args[4], "-e \" & do shell script \"id\" \\ Alert");
        assert_eq!(safe_args[5], "-l JavaScript \"sub\"\\x[31m");

        // 4. Length caps truncate cleanly with ellipsis.
        let long_title = "T".repeat(MAX_NOTIFICATION_TITLE_CHARS + 50);
        let long_body = "B".repeat(MAX_NOTIFICATION_BODY_CHARS + 50);
        let long_sub = "S".repeat(MAX_NOTIFICATION_SUBTITLE_CHARS + 50);
        let capped = build_osascript_notify_args(&long_title, &long_body, Some(&long_sub), false)
            .expect("capped args");
        assert_eq!(capped[3].chars().count(), MAX_NOTIFICATION_BODY_CHARS + 1);
        assert!(capped[3].ends_with('…'));
        assert_eq!(capped[4].chars().count(), MAX_NOTIFICATION_TITLE_CHARS + 1);
        assert!(capped[4].ends_with('…'));
        assert_eq!(
            capped[5].chars().count(),
            MAX_NOTIFICATION_SUBTITLE_CHARS + 1
        );
        assert!(capped[5].ends_with('…'));

        // 5. Whitespace/control-only subtitle is cleanly omitted; empty title/body rejected.
        let blank_sub = build_osascript_notify_args("Title", "Body", Some(" \n\t\x00 "), false)
            .expect("blank subtitle omitted");
        assert_eq!(blank_sub.len(), 5);
        assert!(!blank_sub[1].contains("subtitle"));

        assert!(
            build_osascript_notify_args("   \n\x07\u{202E}  ", "Body", None, false)
                .unwrap_err()
                .to_string()
                .contains("--title")
        );
        assert!(
            build_osascript_notify_args("Title", "  \t\r\n\x00 ", None, false)
                .unwrap_err()
                .to_string()
                .contains("--body")
        );

        // 6. Linux notify-send arg builder (escapes Pango/XML markup in body/subtitle) and host validation.
        let clean = sanitize_notification_fields(
            "-t <plain>",
            "Build & test <a href=\"https://evil.example\">click</a>",
            Some("Vec<String> & co"),
        )
        .unwrap();
        assert_eq!(
            build_linux_notify_args_from_sanitized(&clean),
            vec![
                "--app-name=AgentDesktop",
                "--",
                "-t <plain>",
                "Vec&lt;String&gt; &amp; co — Build &amp; test &lt;a href=\"https://evil.example\"&gt;click&lt;/a&gt;"
            ]
        );
        let clean_no_sub = sanitize_notification_fields("Title", "A & B <C>", None).unwrap();
        assert_eq!(
            build_linux_notify_args_from_sanitized(&clean_no_sub),
            vec![
                "--app-name=AgentDesktop",
                "--",
                "Title",
                "A &amp; B &lt;C&gt;"
            ]
        );
        assert!(validate_local_notify_host(None).is_ok());
        assert!(validate_local_notify_host(Some("local")).is_ok());
        assert!(validate_local_notify_host(Some("LOCAL")).is_ok());
        assert!(
            validate_local_notify_host(Some("air"))
                .unwrap_err()
                .to_string()
                .contains("local OS notifications")
        );
    }

    #[cfg(unix)]
    #[test]
    fn notify_command_runner_enforces_timeout_cancellation_and_errors() {
        // 1. Timeout kills a stalled subprocess promptly.
        let err = run_notify_command_with_timeout(
            "/bin/sleep",
            &["5".to_string()],
            std::time::Duration::from_millis(80),
            None,
        )
        .unwrap_err();
        assert!(matches!(err, NotifyCommandError::TimedOut));
        let formatted = format_notify_command_error("/bin/sleep", err, "missing", "hint");
        assert!(formatted.to_string().contains("timed out"));

        // 2. Cancellation flag terminates an in-flight subprocess promptly.
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let trigger = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(40));
            cancel_bg.store(true, Ordering::Release);
        });
        let err = run_notify_command_with_timeout(
            "/bin/sleep",
            &["5".to_string()],
            std::time::Duration::from_secs(5),
            Some(cancel.as_ref()),
        )
        .unwrap_err();
        trigger.join().unwrap();
        assert!(matches!(err, NotifyCommandError::Cancelled));

        // 3. Missing binary returns NotFound.
        let err = run_notify_command_with_timeout(
            "/nonexistent-binary-agent-desktop-notify-test",
            &[],
            std::time::Duration::from_secs(1),
            None,
        )
        .unwrap_err();
        assert!(matches!(err, NotifyCommandError::NotFound));
        let formatted = format_notify_command_error("notify-send", err, "install libnotify", "h");
        assert!(formatted.to_string().contains("install libnotify"));

        // 4. Non-zero exit captures stderr cleanly.
        let err = run_notify_command_with_timeout(
            "/bin/sh",
            &["-c".to_string(), "echo boom >&2; exit 42".to_string()],
            std::time::Duration::from_secs(2),
            None,
        )
        .unwrap_err();
        match &err {
            NotifyCommandError::Failed { exit_code, stderr } => {
                assert_eq!(*exit_code, Some(42));
                assert_eq!(stderr, "boom");
            }
            other => panic!("expected Failed, got {other:?}"),
        }
        let formatted = format_notify_command_error("notify-send", err, "missing", "check dbus");
        assert!(formatted.to_string().contains("exit 42"));
        assert!(formatted.to_string().contains("boom"));
    }

    #[test]
    fn watcher_notifications_enabled_from_defaults_off_and_accepts_truthy_values() {
        assert!(!watcher_notifications_enabled_from(None));
        assert!(!watcher_notifications_enabled_from(Some("")));
        assert!(!watcher_notifications_enabled_from(Some("   ")));
        assert!(!watcher_notifications_enabled_from(Some("0")));
        assert!(!watcher_notifications_enabled_from(Some("false")));
        assert!(!watcher_notifications_enabled_from(Some("no")));
        assert!(!watcher_notifications_enabled_from(Some("off")));
        assert!(!watcher_notifications_enabled_from(Some("2")));

        assert!(watcher_notifications_enabled_from(Some("1")));
        assert!(watcher_notifications_enabled_from(Some(" 1 ")));
        assert!(watcher_notifications_enabled_from(Some("true")));
        assert!(watcher_notifications_enabled_from(Some("TRUE")));
        assert!(watcher_notifications_enabled_from(Some("yes")));
        assert!(watcher_notifications_enabled_from(Some("on")));

        // Verify the env-reading wrapper executes cleanly without panicking.
        let _ = watcher_notifications_enabled();
    }

    #[test]
    fn should_notify_for_watcher_event_filters_terminal_transitions_cleanly() {
        for terminal in [
            "completed",
            "complete",
            "done",
            "finished",
            "failed",
            "error",
            "errored",
            "blocked",
            "waiting_for_user",
            "needs_input",
            "awaiting_approval",
            "permission_required",
            "attention",
        ] {
            assert!(
                should_notify_for_watcher_event("running", terminal),
                "expected notification for running -> {terminal}"
            );
            assert!(
                should_notify_for_watcher_event("running", &terminal.to_uppercase()),
                "expected case-insensitive notification for running -> {terminal}"
            );
            assert!(
                !should_notify_for_watcher_event(terminal, terminal),
                "duplicate status {terminal} -> {terminal} must not re-notify"
            );
        }

        // Non-terminal, transient waiting, idle, cancelled, unreachable, or empty transitions stay quiet.
        for quiet in [
            "running",
            "working",
            "queued",
            "pending",
            "waiting",
            "waiting_for_children",
            "idle",
            "cancelled",
            "canceled",
            "interrupted",
            "stopped",
            "unreachable",
            "",
            "   ",
        ] {
            assert!(
                !should_notify_for_watcher_event("running", quiet),
                "unexpected notification for running -> {quiet:?}"
            );
        }

        // First-seen terminal state with empty previous_status still notifies.
        assert!(should_notify_for_watcher_event("", "completed"));
        assert!(should_notify_for_watcher_event("waiting", "completed"));
        assert!(!should_notify_for_watcher_event("FAILED", "failed"));
    }

    #[test]
    fn format_watcher_os_notification_sanitizes_and_builds_fallback_fields() {
        let ev = desktop_copilot::WatcherEvent {
            thread_id: "t3-42".into(),
            host: "air".into(),
            project: "agent-desktop".into(),
            topic: "Fix socket race".into(),
            previous_status: "running".into(),
            status: "completed".into(),
            title: "T3 completed: Fix socket race\n\x07".into(),
            notification: "[t3-42] agent-desktop (air) -> completed — All checks green".into(),
            last_message: Some("All checks green".into()),
            observed_at: chrono::Utc::now(),
            notify_on_settle: false,
            wake_prompt: None,
        };
        let (title, subtitle, body) = format_watcher_os_notification(&ev);
        assert_eq!(title, "T3 completed: Fix socket race");
        assert_eq!(subtitle.as_deref(), Some("agent-desktop (air)"));
        assert_eq!(
            body,
            "[t3-42] agent-desktop (air) -> completed — All checks green"
        );

        // Local host omits redundant "(local)" in subtitle, and empty title/notification fall back cleanly.
        let local_ev = desktop_copilot::WatcherEvent {
            thread_id: "t3-43".into(),
            host: "local".into(),
            project: "agent-desktop".into(),
            topic: "Nightly build".into(),
            previous_status: "running".into(),
            status: "failed".into(),
            title: "   ".into(),
            notification: "".into(),
            last_message: None,
            observed_at: chrono::Utc::now(),
            notify_on_settle: false,
            wake_prompt: None,
        };
        let (title2, subtitle2, body2) = format_watcher_os_notification(&local_ev);
        assert_eq!(title2, "T3 thread failed");
        assert_eq!(subtitle2.as_deref(), Some("agent-desktop"));
        assert_eq!(body2, "Nightly build");
    }

    #[test]
    fn build_watcher_os_notification_request_keeps_visual_fields_and_disables_sound() {
        for status in [
            "completed",
            "done",
            "failed",
            "error",
            "errored",
            "blocked",
            "waiting",
            "waiting_for_user",
            "needs_input",
            "attention",
        ] {
            let ev = desktop_copilot::WatcherEvent {
                thread_id: "t3-99".into(),
                host: "local".into(),
                project: "agent-desktop".into(),
                topic: "Background task".into(),
                previous_status: "running".into(),
                status: status.into(),
                title: format!("T3 {status}: Background task"),
                notification: format!("[t3-99] agent-desktop -> {status}"),
                last_message: Some("Done".into()),
                observed_at: chrono::Utc::now(),
                notify_on_settle: true,
                wake_prompt: None,
            };
            let req = build_watcher_os_notification_request(&ev);
            assert!(
                !req.sound,
                "watcher notification must stay silent for status {status:?}"
            );
            assert!(!req.toast);
            assert!(req.badge);
            assert_eq!(req.title, format!("T3 {status}: Background task"));
            assert_eq!(req.subtitle.as_deref(), Some("agent-desktop"));
            assert_eq!(req.body, format!("[t3-99] agent-desktop -> {status}"));

            let clean = sanitize_notification(&req).expect("valid watcher notification");
            let args = desktop_copilot::build_macos_osascript_args(&clean);
            assert!(
                args.iter()
                    .all(|a| !a.to_string_lossy().contains("sound name")),
                "osascript args must omit sound name for status {status:?}"
            );
        }
    }

    #[test]
    fn resolves_copilot_launch_agent_label_and_plist_path() {
        assert_eq!(
            resolve_copilot_launch_agent_label(None, None).unwrap(),
            DEFAULT_COPILOT_LAUNCH_AGENT_LABEL
        );
        assert_eq!(
            resolve_copilot_launch_agent_label(None, Some("com.example.desk")).unwrap(),
            "com.example.desk-copilot"
        );
        assert_eq!(
            resolve_copilot_launch_agent_label(
                Some("com.example.custom-hud"),
                Some("com.example.desk"),
            )
            .unwrap(),
            "com.example.custom-hud"
        );
        // Whitespace-only overrides fall back cleanly.
        assert_eq!(
            resolve_copilot_launch_agent_label(Some("   "), Some("")).unwrap(),
            DEFAULT_COPILOT_LAUNCH_AGENT_LABEL
        );
        // Reject path traversal and whitespace.
        assert!(resolve_copilot_launch_agent_label(Some("../evil"), None).is_err());
        assert!(resolve_copilot_launch_agent_label(Some("a/b"), None).is_err());
        assert!(resolve_copilot_launch_agent_label(Some("com.syz bad"), None).is_err());

        let plist = resolve_launch_agent_plist_path(
            Path::new("/Users/alice"),
            DEFAULT_COPILOT_LAUNCH_AGENT_LABEL,
        );
        assert_eq!(
            plist,
            PathBuf::from("/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist")
        );
    }

    #[test]
    fn constructs_launchctl_arguments_accurately() {
        let target = LaunchctlTarget {
            uid: 501,
            label: DEFAULT_COPILOT_LAUNCH_AGENT_LABEL.to_string(),
            plist_path: PathBuf::from(
                "/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist",
            ),
        };
        assert_eq!(target.domain(), "gui/501");
        assert_eq!(target.service(), "gui/501/com.syz.agent-desktop-copilot");
        assert_eq!(
            target.print_args(),
            vec![
                std::ffi::OsString::from("print"),
                std::ffi::OsString::from("gui/501/com.syz.agent-desktop-copilot"),
            ]
        );
        assert_eq!(
            target.bootstrap_args(),
            vec![
                std::ffi::OsString::from("bootstrap"),
                std::ffi::OsString::from("gui/501"),
                std::ffi::OsString::from(
                    "/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist"
                ),
            ]
        );
        assert_eq!(
            target.bootout_args(),
            vec![
                std::ffi::OsString::from("bootout"),
                std::ffi::OsString::from("gui/501/com.syz.agent-desktop-copilot"),
            ]
        );
        assert_eq!(
            target.kickstart_args(false),
            vec![
                std::ffi::OsString::from("kickstart"),
                std::ffi::OsString::from("gui/501/com.syz.agent-desktop-copilot"),
            ]
        );
        assert_eq!(
            target.kickstart_args(true),
            vec![
                std::ffi::OsString::from("kickstart"),
                std::ffi::OsString::from("-k"),
                std::ffi::OsString::from("gui/501/com.syz.agent-desktop-copilot"),
            ]
        );
    }

    #[test]
    fn parses_launchctl_print_status_and_ignores_nested_coalition_states() {
        let running_out = r#"gui/501/com.syz.agent-desktop-copilot = {
	active count = 4
	path = /Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist
	type = LaunchAgent
	state = running

	arguments = {
		/Applications/AgentDesktop.app/Contents/MacOS/desktop
		copilot
		hud
	}

	pid = 61332

	resource coalition = {
		ID = 118828
		state = active
	}
}"#;
        let running = parse_launchctl_print_status(running_out);
        assert_eq!(
            running,
            LaunchAgentStatus {
                loaded: true,
                running: true,
                state: Some("running".to_string()),
                pid: Some(61332),
            }
        );

        let stopped_out = r#"gui/501/com.syz.agent-desktop-copilot = {
	active count = 0
	type = LaunchAgent
	state = not running
	last exit code = 0

	resource coalition = {
		ID = 118828
		state = active
	}
}"#;
        let stopped = parse_launchctl_print_status(stopped_out);
        assert_eq!(
            stopped,
            LaunchAgentStatus {
                loaded: true,
                running: false,
                state: Some("not running".to_string()),
                pid: None,
            }
        );

        // Nested `state = active` and environment values containing braces before top-level
        // fields must not corrupt top-level `state`/`pid` parsing.
        let env_with_braces = "gui/501/com.syz.agent-desktop-copilot = {\n\
\tstate = running\n\
\tinherited environment = {\n\
\t\tJSON_OPEN => {\"a\": {\n\
}\n\
\t\tSNIPPET => fn() {\n\
\t}\n\
\tpid = 61332\n\
\tresource coalition = {\n\
\t\tstate = active\n\
\t\tpid = 999\n\
\t}\n\
}\n";
        let parsed_braces = parse_launchctl_print_status(env_with_braces);
        assert_eq!(
            parsed_braces,
            LaunchAgentStatus {
                loaded: true,
                running: true,
                state: Some("running".to_string()),
                pid: Some(61332),
            }
        );

        let nested_only = r#"gui/501/com.syz.agent-desktop-copilot = {
	resource coalition = {
		state = active
		pid = 999
	}
	state = waiting
}"#;
        let waiting = parse_launchctl_print_status(nested_only);
        assert_eq!(
            waiting,
            LaunchAgentStatus {
                loaded: true,
                running: false,
                state: Some("waiting".to_string()),
                pid: None,
            }
        );

        assert_eq!(parse_uid_output("501\n").unwrap(), 501);
        assert!(parse_uid_output("not-a-uid").is_err());

        assert!(is_launchctl_service_not_found(Some(113), ""));
        assert!(is_launchctl_service_not_found(Some(3), ""));
        assert!(is_launchctl_service_not_found(
            Some(1),
            "Could not find service \"com.syz.agent-desktop-copilot\" in domain for user gui: 501"
        ));
        assert!(!is_launchctl_service_not_found(
            Some(5),
            "Bootstrap failed: 5: Input/output error"
        ));
        assert!(is_launchctl_bootout_in_progress(Some(36), ""));
        assert!(is_launchctl_bootout_in_progress(
            Some(1),
            "Boot-out failed: 36: Operation now in progress"
        ));
        assert!(!is_launchctl_bootout_in_progress(
            Some(5),
            "Input/output error"
        ));
    }

    #[test]
    fn validates_local_host_and_non_macos_lifecycle_errors() {
        assert!(validate_local_lifecycle_host(CopilotLifecycleAction::Start, None).is_ok());
        assert!(validate_local_lifecycle_host(CopilotLifecycleAction::Stop, Some("local")).is_ok());
        assert!(
            validate_local_lifecycle_host(CopilotLifecycleAction::Restart, Some("LOCAL")).is_ok()
        );
        let remote_err =
            validate_local_lifecycle_host(CopilotLifecycleAction::Restart, Some("air"))
                .unwrap_err()
                .to_string();
        assert!(remote_err.contains("local macOS LaunchAgent"));
        assert!(remote_err.contains("air"));

        for action in [
            CopilotLifecycleAction::Start,
            CopilotLifecycleAction::Stop,
            CopilotLifecycleAction::Restart,
        ] {
            let err = non_macos_lifecycle_error(action).to_string();
            assert!(err.contains(action.as_str()));
            assert!(err.contains("only supported on macOS"));
            assert!(err.contains("desktop copilot ask"));
        }
    }

    fn sample_launchctl_target() -> LaunchctlTarget {
        LaunchctlTarget {
            uid: 501,
            label: DEFAULT_COPILOT_LAUNCH_AGENT_LABEL.to_string(),
            plist_path: PathBuf::from(
                "/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist",
            ),
        }
    }

    fn ok_out(stdout: &str) -> CommandOutput {
        CommandOutput {
            exit_code: Some(0),
            stdout: stdout.to_string(),
            stderr: String::new(),
        }
    }

    fn not_found_out() -> CommandOutput {
        CommandOutput {
            exit_code: Some(113),
            stdout: String::new(),
            stderr: "Could not find service \"com.syz.agent-desktop-copilot\" in domain for user gui: 501".to_string(),
        }
    }

    const SAMPLE_RUNNING_PRINT: &str =
        "gui/501/com.syz.agent-desktop-copilot = {\n\tstate = running\n\tpid = 4242\n}\n";
    const SAMPLE_STOPPED_PRINT: &str =
        "gui/501/com.syz.agent-desktop-copilot = {\n\tstate = not running\n}\n";

    #[test]
    fn lifecycle_start_handles_missing_plist_unloaded_stopped_and_running() {
        let target = sample_launchctl_target();

        // 1. Missing plist gives clear actionable install guidance.
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Start,
            &target,
            false,
            |_| panic!("launchctl should not be called when plist is missing"),
            |_| {},
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("./packaging/macos/build-app.sh --copilot"));
        assert!(err.contains("com.syz.agent-desktop-copilot.plist"));

        // 2. Unloaded -> bootstrap (and kickstart if not immediately running).
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies = std::collections::VecDeque::from([
            not_found_out(),
            ok_out(""),
            ok_out(SAMPLE_STOPPED_PRINT),
            ok_out(""),
            ok_out(SAMPLE_RUNNING_PRINT),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Start,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(replies.pop_front().expect("stubbed reply"))
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "bootstrapped");
        assert!(report.loaded);
        assert!(report.running);
        assert_eq!(report.pid, Some(4242));
        assert_eq!(
            calls,
            vec![
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec![
                    "bootstrap",
                    "gui/501",
                    "/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist",
                ],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["kickstart", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
            ]
        );

        // 3. Loaded & stopped (e.g. after Menu Bar Quit) -> kickstart without -k.
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies = std::collections::VecDeque::from([
            ok_out(SAMPLE_STOPPED_PRINT),
            ok_out(""),
            ok_out(SAMPLE_RUNNING_PRINT),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Start,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(replies.pop_front().expect("stubbed reply"))
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "kickstarted");
        assert!(report.running);
        assert_eq!(report.pid, Some(4242));
        assert_eq!(
            calls,
            vec![
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["kickstart", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
            ]
        );

        // 4. Loaded & already running -> idempotent no-op.
        let mut calls: Vec<Vec<String>> = Vec::new();
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Start,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(ok_out(SAMPLE_RUNNING_PRINT))
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "already_running");
        assert!(report.running);
        assert_eq!(report.pid, Some(4242));
        assert_eq!(
            calls,
            vec![vec!["print", "gui/501/com.syz.agent-desktop-copilot"]]
        );
    }

    #[test]
    fn lifecycle_stop_handles_bootout_already_stopped_and_missing_plist() {
        let target = sample_launchctl_target();

        // 1. Loaded -> bootout + polls until unloaded (plist preserved).
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut sleeps = 0usize;
        let mut replies = std::collections::VecDeque::from([
            ok_out(SAMPLE_RUNNING_PRINT),
            ok_out(""),
            ok_out(SAMPLE_STOPPED_PRINT),
            not_found_out(),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Stop,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(replies.pop_front().expect("stubbed reply"))
            },
            |_| sleeps += 1,
        )
        .unwrap();
        assert_eq!(report.operation, "booted_out");
        assert!(!report.loaded);
        assert!(!report.running);
        assert_eq!(report.pid, None);
        assert!(report.message.contains("plist preserved"));
        assert_eq!(sleeps, 1);
        assert_eq!(
            calls,
            vec![
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["bootout", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
            ]
        );

        // 2. Unloaded + plist exists -> idempotent already_stopped.
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Stop,
            &target,
            true,
            |_| Ok(not_found_out()),
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "already_stopped");
        assert!(!report.loaded);

        // 3. Unloaded + plist missing -> actionable install error.
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Stop,
            &target,
            false,
            |_| Ok(not_found_out()),
            |_| {},
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("./packaging/macos/build-app.sh --copilot"));
    }

    #[test]
    fn lifecycle_restart_kickstarts_loaded_or_bootstraps_unloaded_and_serializes_json() {
        let target = sample_launchctl_target();

        // 1. Loaded -> kickstart -k.
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies = std::collections::VecDeque::from([
            ok_out(SAMPLE_RUNNING_PRINT),
            ok_out(""),
            ok_out(
                "gui/501/com.syz.agent-desktop-copilot = {\n\tstate = running\n\tpid = 7777\n}\n",
            ),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(replies.pop_front().expect("stubbed reply"))
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "restarted");
        assert_eq!(report.pid, Some(7777));
        assert_eq!(
            calls,
            vec![
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["kickstart", "-k", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
            ]
        );

        let json: serde_json::Value = serde_json::to_value(&report).unwrap();
        assert_eq!(json["action"], "restart");
        assert_eq!(json["operation"], "restarted");
        assert_eq!(json["label"], DEFAULT_COPILOT_LAUNCH_AGENT_LABEL);
        assert_eq!(json["domain"], "gui/501");
        assert_eq!(
            json["service_target"],
            "gui/501/com.syz.agent-desktop-copilot"
        );
        assert_eq!(json["loaded"], true);
        assert_eq!(json["running"], true);
        assert_eq!(json["pid"], 7777);

        // 2. Unloaded -> bootstrap (already running on RunAtLoad -> no redundant kickstart).
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies = std::collections::VecDeque::from([
            not_found_out(),
            ok_out(""),
            ok_out(SAMPLE_RUNNING_PRINT),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(replies.pop_front().expect("stubbed reply"))
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "bootstrapped");
        assert_eq!(report.pid, Some(4242));
        assert_eq!(
            calls,
            vec![
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec![
                    "bootstrap",
                    "gui/501",
                    "/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist",
                ],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
            ]
        );

        // 3. Missing plist -> actionable install error.
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            false,
            |_| panic!("launchctl should not be called when plist is missing"),
            |_| {},
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("./packaging/macos/build-app.sh --copilot"));
    }

    #[test]
    fn lifecycle_handles_races_polling_timeouts_orphaned_stop_and_errors() {
        let target = sample_launchctl_target();

        // 1. Restart polls past stale pre-restart PID until new PID appears.
        let mut sleeps = 0usize;
        let mut replies = std::collections::VecDeque::from([
            ok_out(SAMPLE_RUNNING_PRINT), // initial pid 4242
            ok_out(""),                   // kickstart -k
            ok_out(SAMPLE_RUNNING_PRINT), // still old pid 4242 while shutting down
            ok_out(SAMPLE_STOPPED_PRINT), // spawning
            ok_out(
                "gui/501/com.syz.agent-desktop-copilot = {\n\tstate = running\n\tpid = 8888\n}\n",
            ),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |_| Ok(replies.pop_front().expect("stubbed reply")),
            |_| sleeps += 1,
        )
        .unwrap();
        assert_eq!(report.operation, "restarted");
        assert_eq!(report.pid, Some(8888));
        assert_eq!(sleeps, 2);

        // 2. Restart TOCTOU: agent unloaded between `print` and `kickstart -k` -> falls back to bootstrap.
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies = std::collections::VecDeque::from([
            ok_out(SAMPLE_RUNNING_PRINT),
            not_found_out(), // kickstart -k sees unloaded
            ok_out(""),      // bootstrap fallback
            ok_out(SAMPLE_RUNNING_PRINT),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                Ok(replies.pop_front().expect("stubbed reply"))
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "bootstrapped");
        assert!(
            calls
                .iter()
                .any(|c| c.first().map(String::as_str) == Some("bootstrap"))
        );

        // 3. Start TOCTOU: concurrent bootstrap before our bootstrap -> reconciles as already_running.
        let mut replies = std::collections::VecDeque::from([
            not_found_out(),
            CommandOutput {
                exit_code: Some(5),
                stdout: String::new(),
                stderr: "Bootstrap failed: 5: Input/output error".into(),
            },
            ok_out(SAMPLE_RUNNING_PRINT),
        ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Start,
            &target,
            true,
            |_| Ok(replies.pop_front().expect("stubbed reply")),
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "already_running");
        assert_eq!(report.pid, Some(4242));

        // 4. Stop tolerates EINPROGRESS (exit 36) and exit 3 from bootout, and supports orphaned loaded agent without plist.
        for bootout_reply in [
            CommandOutput {
                exit_code: Some(36),
                stdout: String::new(),
                stderr: "Boot-out failed: 36: Operation now in progress".into(),
            },
            CommandOutput {
                exit_code: Some(3),
                stdout: String::new(),
                stderr: "Boot-out failed: 3: No such process".into(),
            },
        ] {
            let mut replies = std::collections::VecDeque::from([
                ok_out(SAMPLE_RUNNING_PRINT),
                bootout_reply,
                not_found_out(),
            ]);
            let report = execute_copilot_launch_agent_action(
                CopilotLifecycleAction::Stop,
                &target,
                false,
                |_| Ok(replies.pop_front().expect("stubbed reply")),
                |_| {},
            )
            .unwrap();
            assert_eq!(report.operation, "booted_out");
            assert!(!report.loaded);
            assert!(!report.message.contains("plist preserved"));
        }

        // 5. Stop timeout after BOOTOUT_WAIT_POLLS returns a clear error.
        let mut poll_sleeps = 0usize;
        let mut first = true;
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Stop,
            &target,
            true,
            |args| {
                if args.first().and_then(|s| s.to_str()) == Some("bootout") {
                    first = false;
                    Ok(ok_out(""))
                } else {
                    Ok(ok_out(SAMPLE_RUNNING_PRINT))
                }
            },
            |_| poll_sleeps += 1,
        )
        .unwrap_err()
        .to_string();
        assert!(!first);
        assert_eq!(poll_sleeps, BOOTOUT_WAIT_POLLS);
        assert!(err.contains("timed out waiting"));

        // 6. Start timeout when service fails to reach running state points to copilot.err.log.
        let mut start_sleeps = 0usize;
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Start,
            &target,
            true,
            |args| {
                if args.first().and_then(|s| s.to_str()) == Some("kickstart") {
                    Ok(ok_out(""))
                } else {
                    Ok(ok_out(SAMPLE_STOPPED_PRINT))
                }
            },
            |_| start_sleeps += 1,
        )
        .unwrap_err()
        .to_string();
        assert_eq!(start_sleeps, START_WAIT_POLLS);
        assert!(err.contains("copilot.err.log"));

        // 7. Non-not-found launchctl errors surface command, exit code, and stderr/stdout detail.
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Stop,
            &target,
            true,
            |_| {
                Ok(CommandOutput {
                    exit_code: Some(125),
                    stdout: String::new(),
                    stderr: "Domain does not support specified action".into(),
                })
            },
            |_| {},
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("launchctl print"));
        assert!(err.contains("exit 125"));
        assert!(err.contains("Domain does not support specified action"));
    }

    #[cfg(unix)]
    fn write_executable_test_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;

        let path = dir.join(name);
        std::fs::write(&path, body).expect("write test script");
        let mut perms = std::fs::metadata(&path).expect("metadata").permissions();
        perms.set_mode(0o755);
        std::fs::set_permissions(&path, perms).expect("chmod +x");
        path
    }

    #[cfg(unix)]
    fn assert_pid_reaped(pid: u32) {
        let pid_str = pid.to_string();
        let ps = std::process::Command::new("ps")
            .args(["-o", "stat=", "-p", &pid_str])
            .output()
            .expect("run ps");
        let stat = String::from_utf8_lossy(&ps.stdout);
        assert!(
            !ps.status.success() || stat.trim().is_empty(),
            "child pid {pid} should be killed and reaped, ps stat={stat:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn bounded_command_captures_output_handles_exit_code_and_avoids_pipe_deadlock() {
        // Interleave 128 KiB (>64 KiB OS pipe buffer) across stdout and stderr to ensure
        // concurrent pipe draining never deadlocks.
        let script = r#"
o64='oooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooo'
e64='eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee'
oblock="$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64"
eblock="$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64"
i=0
while [ "$i" -lt 128 ]; do
    printf '%s' "$oblock"
    printf '%s' "$eblock" >&2
    i=$((i + 1))
done
"#;
        let args = vec![
            std::ffi::OsString::from("-c"),
            std::ffi::OsString::from(script),
        ];
        let out = run_command_with_timeout(
            std::ffi::OsStr::new("/bin/sh"),
            &args,
            std::time::Duration::from_secs(5),
        )
        .expect("bounded capture should succeed");
        assert!(out.success());
        assert_eq!(out.stdout.len(), 128 * 1024);
        assert_eq!(out.stderr.len(), 128 * 1024);
        assert!(out.stdout.bytes().all(|b| b == b'o'));
        assert!(out.stderr.bytes().all(|b| b == b'e'));

        // drain_bounded_pipe caps retained memory while draining the entire stream.
        let big = vec![b'z'; 16 * 1024];
        let drained = drain_bounded_pipe(std::io::Cursor::new(big), 1024);
        assert_eq!(drained.len(), 1024);

        // Non-zero exit code is returned as Ok(CommandOutput).
        let fail_args = vec![
            std::ffi::OsString::from("-c"),
            std::ffi::OsString::from("echo 'boom' >&2; exit 42"),
        ];
        let fail_out = run_command_with_timeout(
            std::ffi::OsStr::new("/bin/sh"),
            &fail_args,
            std::time::Duration::from_secs(5),
        )
        .expect("non-zero exit should return CommandOutput");
        assert!(!fail_out.success());
        assert_eq!(fail_out.exit_code, Some(42));
        assert_eq!(fail_out.stderr.trim(), "boom");

        // Missing binary returns BoundedCommandError::Spawn.
        let spawn_err = run_command_with_timeout(
            std::ffi::OsStr::new("/nonexistent/definitely-not-a-launchctl-binary"),
            &[],
            std::time::Duration::from_secs(1),
        )
        .expect_err("missing binary should fail with Spawn");
        assert!(matches!(spawn_err, BoundedCommandError::Spawn { .. }));
        assert!(!is_bounded_command_timeout(&anyhow::Error::new(spawn_err)));
    }

    #[cfg(unix)]
    #[test]
    fn bounded_command_timeout_kills_and_reaps_stalled_subprocess() {
        assert!(LAUNCHCTL_COMMAND_TIMEOUT >= std::time::Duration::from_secs(1));
        assert!(LAUNCHCTL_COMMAND_TIMEOUT <= std::time::Duration::from_secs(30));

        let args = vec![
            std::ffi::OsString::from("-c"),
            std::ffi::OsString::from("exec sleep 60"),
        ];
        let start = std::time::Instant::now();
        let err = run_command_with_timeout(
            std::ffi::OsStr::new("/bin/sh"),
            &args,
            std::time::Duration::from_millis(150),
        )
        .expect_err("stalled child should time out");
        let elapsed = start.elapsed();

        let (cmd, pid) = match &err {
            BoundedCommandError::TimedOut { cmd, pid, .. } => (cmd.clone(), *pid),
            other => panic!("expected BoundedCommandError::TimedOut, got {other:?}"),
        };
        assert!(cmd.contains("/bin/sh"));
        assert!(
            elapsed < std::time::Duration::from_secs(2),
            "timeout should bound wait time, took {elapsed:?}"
        );
        assert_pid_reaped(pid);

        let anyhow_err = anyhow::Error::new(err);
        assert!(is_bounded_command_timeout(&anyhow_err));
        let msg = anyhow_err.to_string();
        assert!(msg.contains("timed out after 150ms"), "msg={msg}");
        assert!(msg.contains(&format!("killed pid {pid}")), "msg={msg}");
    }

    #[test]
    fn lifecycle_restart_falls_back_to_bootout_bootstrap_on_kickstart_timeout() {
        let target = sample_launchctl_target();
        let make_timeout = |subcmd: &str| {
            anyhow::Error::new(BoundedCommandError::TimedOut {
                cmd: format!("launchctl {subcmd} {}", target.service()),
                timeout: std::time::Duration::from_millis(200),
                pid: 99999,
            })
        };

        // 1. Loaded & running (pid 4242) -> kickstart -k times out -> status still pid 4242 ->
        //    falls back to bootout + bootstrap and succeeds with new PID.
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies: std::collections::VecDeque<Result<CommandOutput>> =
            std::collections::VecDeque::from([
                Ok(ok_out(SAMPLE_RUNNING_PRINT)),
                Err(make_timeout("kickstart -k")),
                Ok(ok_out(SAMPLE_RUNNING_PRINT)), // post-timeout check: still old pid 4242
                Ok(ok_out("")),                   // bootout
                Ok(not_found_out()),              // unloaded
                Ok(ok_out("")),                   // bootstrap
                Ok(ok_out(
                    "gui/501/com.syz.agent-desktop-copilot = {\n\tstate = running\n\tpid = 9001\n}\n",
                )),
            ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                replies.pop_front().expect("stubbed reply")
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "restarted");
        assert!(report.running);
        assert_eq!(report.pid, Some(9001));
        assert!(report.message.contains("bootout+bootstrap fallback"));
        assert_eq!(
            calls,
            vec![
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["kickstart", "-k", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["bootout", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec![
                    "bootstrap",
                    "gui/501",
                    "/Users/alice/Library/LaunchAgents/com.syz.agent-desktop-copilot.plist",
                ],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
            ]
        );

        // 2. kickstart -k times out, but post-timeout status already shows a new PID ->
        //    succeeds without redundant bootout/bootstrap.
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies: std::collections::VecDeque<Result<CommandOutput>> =
            std::collections::VecDeque::from([
                Ok(ok_out(SAMPLE_RUNNING_PRINT)),
                Err(make_timeout("kickstart -k")),
                Ok(ok_out(
                    "gui/501/com.syz.agent-desktop-copilot = {\n\tstate = running\n\tpid = 9002\n}\n",
                )),
            ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                replies.pop_front().expect("stubbed reply")
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "restarted");
        assert_eq!(report.pid, Some(9002));
        assert!(
            report
                .message
                .contains("recovered after launchctl kickstart -k timeout")
        );
        assert_eq!(
            calls,
            vec![
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["kickstart", "-k", "gui/501/com.syz.agent-desktop-copilot"],
                vec!["print", "gui/501/com.syz.agent-desktop-copilot"],
            ]
        );

        // 3. kickstart -k times out and service is now unloaded -> skips bootout and bootstraps.
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies: std::collections::VecDeque<Result<CommandOutput>> =
            std::collections::VecDeque::from([
                Ok(ok_out(SAMPLE_RUNNING_PRINT)),
                Err(make_timeout("kickstart -k")),
                Ok(not_found_out()),
                Ok(ok_out("")),
                Ok(ok_out(
                    "gui/501/com.syz.agent-desktop-copilot = {\n\tstate = running\n\tpid = 9003\n}\n",
                )),
            ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                replies.pop_front().expect("stubbed reply")
            },
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "restarted");
        assert_eq!(report.pid, Some(9003));
        assert!(report.message.contains("via bootstrap fallback"));
        assert!(
            !calls
                .iter()
                .any(|c| c.first().map(String::as_str) == Some("bootout"))
        );

        // 4. TOCTOU path: initially unloaded -> concurrent bootstrap yields AlreadyLoaded ->
        //    kickstart -k times out -> falls back to bootout + bootstrap.
        let mut replies: std::collections::VecDeque<Result<CommandOutput>> =
            std::collections::VecDeque::from([
                Ok(not_found_out()), // initial print
                Ok(CommandOutput {
                    exit_code: Some(5),
                    stdout: String::new(),
                    stderr: "Bootstrap failed: 5: Input/output error".into(),
                }),
                Ok(ok_out(SAMPLE_RUNNING_PRINT)), // concurrent bootstrap check -> AlreadyLoaded
                Err(make_timeout("kickstart -k")),
                Ok(ok_out(SAMPLE_RUNNING_PRINT)), // post-timeout check
                Ok(ok_out("")),                   // bootout
                Ok(not_found_out()),              // unloaded
                Ok(ok_out("")),                   // bootstrap
                Ok(ok_out(
                    "gui/501/com.syz.agent-desktop-copilot = {\n\tstate = running\n\tpid = 9004\n}\n",
                )),
            ]);
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |_| replies.pop_front().expect("stubbed reply"),
            |_| {},
        )
        .unwrap();
        assert_eq!(report.operation, "restarted");
        assert_eq!(report.pid, Some(9004));

        // 5. kickstart -k times out and fallback bootout also times out -> clear combined error.
        let mut replies: std::collections::VecDeque<Result<CommandOutput>> =
            std::collections::VecDeque::from([
                Ok(ok_out(SAMPLE_RUNNING_PRINT)),
                Err(make_timeout("kickstart -k")),
                Ok(ok_out(SAMPLE_RUNNING_PRINT)),
                Err(make_timeout("bootout")),
            ]);
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |_| replies.pop_front().expect("stubbed reply"),
            |_| {},
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("kickstart -k"), "err={err}");
        assert!(
            err.contains("fallback `launchctl bootout` failed"),
            "err={err}"
        );
        assert!(err.contains("timed out"), "err={err}");

        // 6. Non-timeout errors from kickstart -k do not trigger fallback and propagate directly.
        let mut calls: Vec<Vec<String>> = Vec::new();
        let mut replies: std::collections::VecDeque<Result<CommandOutput>> =
            std::collections::VecDeque::from([
                Ok(ok_out(SAMPLE_RUNNING_PRINT)),
                Err(anyhow::Error::new(BoundedCommandError::Spawn {
                    cmd: "launchctl kickstart -k".into(),
                    source: std::io::Error::new(std::io::ErrorKind::NotFound, "missing"),
                })),
            ]);
        let err = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |args| {
                calls.push(
                    args.iter()
                        .map(|a| a.to_string_lossy().into_owned())
                        .collect(),
                );
                replies.pop_front().expect("stubbed reply")
            },
            |_| {},
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("failed to execute `launchctl kickstart -k`"),
            "err={err}"
        );
        assert_eq!(calls.len(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn lifecycle_restart_with_real_stalled_kickstart_subprocess_recovers_within_timeout() {
        let dir = tempfile::tempdir().expect("tempdir");
        let state_file = dir.path().join("agent.state");
        std::fs::write(&state_file, "running_old\n").expect("write initial state");

        let fake_launchctl = write_executable_test_script(
            dir.path(),
            "fake-launchctl",
            &format!(
                r#"#!/bin/sh
STATE_FILE="{state_file}"
case "$1" in
  print)
    state=unloaded
    if [ -r "$STATE_FILE" ]; then
      IFS= read -r state < "$STATE_FILE" || true
    fi
    case "$state" in
      running_old)
        printf 'gui/501/com.syz.agent-desktop-copilot = {{\n\tstate = running\n\tpid = 4242\n}}\n'
        exit 0
        ;;
      running_new)
        printf 'gui/501/com.syz.agent-desktop-copilot = {{\n\tstate = running\n\tpid = 7777\n}}\n'
        exit 0
        ;;
      *)
        printf 'Could not find service "com.syz.agent-desktop-copilot" in domain for user gui: 501\n' >&2
        exit 113
        ;;
    esac
    ;;
  kickstart)
    exec sleep 60
    ;;
  bootout)
    echo unloaded > "$STATE_FILE"
    exit 0
    ;;
  bootstrap)
    echo running_new > "$STATE_FILE"
    exit 0
    ;;
  *)
    echo "unexpected subcommand: $1" >&2
    exit 1
    ;;
esac
"#,
                state_file = state_file.display(),
            ),
        );

        let target = sample_launchctl_target();
        let start = std::time::Instant::now();
        let mut kickstart_timed_out_pid = None;
        let report = execute_copilot_launch_agent_action(
            CopilotLifecycleAction::Restart,
            &target,
            true,
            |args| {
                let is_kickstart = args.first().and_then(|s| s.to_str()) == Some("kickstart");
                let timeout = if is_kickstart {
                    std::time::Duration::from_millis(500)
                } else {
                    std::time::Duration::from_secs(5)
                };
                match run_command_with_timeout(fake_launchctl.as_os_str(), args, timeout) {
                    Ok(out) => Ok(out),
                    Err(err) => {
                        if is_kickstart && let BoundedCommandError::TimedOut { pid, .. } = &err {
                            kickstart_timed_out_pid = Some(*pid);
                        }
                        Err(anyhow::Error::new(err))
                    }
                }
            },
            |_| {},
        )
        .expect("restart should recover via bootout+bootstrap after stalled kickstart -k");
        let elapsed = start.elapsed();

        assert_eq!(report.operation, "restarted");
        assert!(report.running);
        assert_eq!(report.pid, Some(7777));
        assert!(
            elapsed < std::time::Duration::from_secs(15),
            "restart should recover promptly after timeout, took {elapsed:?}"
        );
        let ks_pid = kickstart_timed_out_pid.expect("kickstart subprocess should have timed out");
        assert_pid_reaped(ks_pid);

        // When every launchctl call stalls, Start/Stop/Restart all fail promptly with a timeout.
        let always_stalled = write_executable_test_script(
            dir.path(),
            "fake-launchctl-stalled",
            "#!/bin/sh\nexec sleep 60\n",
        );
        for action in [
            CopilotLifecycleAction::Start,
            CopilotLifecycleAction::Stop,
            CopilotLifecycleAction::Restart,
        ] {
            let start = std::time::Instant::now();
            let err = execute_copilot_launch_agent_action(
                action,
                &target,
                true,
                |args| {
                    run_command_with_timeout(
                        always_stalled.as_os_str(),
                        args,
                        std::time::Duration::from_millis(200),
                    )
                    .map_err(anyhow::Error::new)
                },
                |_| {},
            )
            .expect_err("always-stalled launchctl must time out");
            let elapsed = start.elapsed();
            assert!(
                elapsed < std::time::Duration::from_secs(10),
                "action {action:?} blocked too long: {elapsed:?}"
            );
            assert!(
                is_bounded_command_timeout(&err),
                "expected timeout, got {err}"
            );
        }
    }

    #[test]
    fn memory_recent_validation_rejects_invalid_limit_and_since_id() {
        assert!(validate_memory_recent_args(None, 1).is_ok());
        assert!(validate_memory_recent_args(Some(0), 20).is_ok());
        assert!(validate_memory_recent_args(Some(42), MAX_RECENT_EPISODES_LIMIT).is_ok());

        let zero_err = validate_memory_recent_args(None, 0)
            .unwrap_err()
            .to_string();
        assert!(zero_err.contains("1 and 200"));
        assert!(zero_err.contains("got 0"));

        let over_err = validate_memory_recent_args(None, MAX_RECENT_EPISODES_LIMIT + 1)
            .unwrap_err()
            .to_string();
        assert!(over_err.contains("1 and 200"));
        assert!(over_err.contains("got 201"));

        let neg_err = validate_memory_recent_args(Some(-1), 20)
            .unwrap_err()
            .to_string();
        assert!(neg_err.contains("--since-id must be >= 0"));
        assert!(neg_err.contains("got -1"));
    }

    #[test]
    fn format_recent_episode_line_sanitizes_multiline_and_caps_cleanly() {
        use chrono::{TimeZone as _, Utc};
        let ts = Utc.with_ymd_and_hms(2026, 12, 23, 7, 5, 42).unwrap();

        let multi = desktop_copilot::EpisodicRecord {
            id: 17,
            uid: None,
            timestamp: ts,
            app: Some("Terminal\nExtra".into()),
            host: "local".into(),
            summary: "Line one\n\tLine two\r\nLine three".into(),
            thread_id: Some("t3-99".into()),
            pr_url: None,
            board_id: None,
            hub_seq: None,
        };
        let line = format_recent_episode_line(&multi);
        assert_eq!(
            line,
            "#17 [07:05] Terminal Extra · Line one Line two Line three"
        );
        assert!(!line.contains('\n'));
        assert!(!line.contains('\r'));

        let long_summary = "a".repeat(MAX_RECENT_EPISODE_SUMMARY_CHARS + 50);
        let long_ep = desktop_copilot::EpisodicRecord {
            id: 18,
            uid: None,
            timestamp: ts,
            app: None,
            host: "local".into(),
            summary: long_summary,
            thread_id: None,
            pr_url: None,
            board_id: None,
            hub_seq: None,
        };
        let long_line = format_recent_episode_line(&long_ep);
        assert!(long_line.starts_with("#18 [07:05] - · "));
        assert!(long_line.ends_with('…'));
        assert!(!long_line.contains('\n'));
    }

    #[test]
    fn run_memory_recent_handles_empty_db_without_creating_file() {
        let tmp = tempfile::TempDir::new().unwrap();
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        assert!(!cfg.history_db_path.exists());

        run_memory_recent(&cfg, None, 20, false).unwrap();
        run_memory_recent(&cfg, Some(0), 20, true).unwrap();
        assert!(
            !cfg.history_db_path.exists(),
            "read-only memory recent on empty dir must not create history.db"
        );
    }

    #[test]
    fn persist_tts_enabled_updates_copilot_toml_without_clobbering_other_fields() {
        let tmp = tempfile::TempDir::new().unwrap();
        let toml_path = tmp.path().join("copilot.toml");
        std::fs::write(
            &toml_path,
            "model = \"gemini-4-neon\"\n\n[tts]\nsteps = 12\nnormalize_digits = false\nidle_unload_secs = 300\nspoken_mode = \"verbatim\"\nmax_fallback_chars = 180\n",
        )
        .unwrap();

        let written = persist_tts_enabled(Some(tmp.path()), true).unwrap();
        assert_eq!(written, toml_path);

        let loaded = build_copilot_config(CopilotConfigOverrides {
            memory_dir: Some(tmp.path().to_path_buf()),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(loaded.model, "gemini-4-neon");
        assert!(loaded.tts.enabled);
        assert_eq!(loaded.tts.steps, 12);
        assert!(!loaded.tts.normalize_digits);
        assert_eq!(loaded.tts.idle_unload_secs, 300);
        assert_eq!(
            loaded.tts.spoken_mode,
            desktop_copilot::TtsSpokenMode::Verbatim
        );
        assert_eq!(loaded.tts.max_fallback_chars, 180);

        persist_tts_enabled(Some(tmp.path()), false).unwrap();
        let reloaded = build_copilot_config(CopilotConfigOverrides {
            memory_dir: Some(tmp.path().to_path_buf()),
            ..Default::default()
        })
        .unwrap();
        assert!(!reloaded.tts.enabled);
        assert_eq!(reloaded.tts.steps, 12);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hud_control_socket_roundtrips_stop_speaking_action() {
        let tmp = tempfile::TempDir::new().unwrap();
        let sock_path = tmp.path().join("copilot-hud.sock");
        let (_server, mut rx) = HudControlServer::bind(sock_path.clone()).unwrap();

        let srv_task = tokio::spawn(async move {
            let cmd = rx.recv().await.expect("receive StopSpeaking");
            assert_eq!(cmd.request.action, HudControlAction::StopSpeaking);
            let _ = cmd.reply_tx.send(HudControlResponse {
                ok: true,
                action: HudControlAction::StopSpeaking,
                deferred: false,
                pid: std::process::id(),
                message: "Stopped active Copilot TTS playback.".to_string(),
            });
        });

        let resp = send_hud_control(&sock_path, HudControlAction::StopSpeaking)
            .await
            .unwrap();
        assert!(resp.ok);
        assert_eq!(resp.action, HudControlAction::StopSpeaking);
        assert!(!resp.deferred);
        srv_task.await.unwrap();
    }

    #[test]
    fn tool_status_phrase_and_approval_cue_match_tool_and_language() {
        assert_eq!(
            tool_status_phrase("run_command", false),
            "Running that command."
        );
        assert_eq!(tool_status_phrase("run_command", true), "正在执行命令。");
        assert_eq!(
            tool_status_phrase("screenshot", false),
            "Checking your screen."
        );
        assert_eq!(tool_status_phrase("snapshot", true), "正在查看屏幕。");
        assert_eq!(
            tool_status_phrase("host_sessions_list", false),
            "Checking your sessions."
        );
        assert_eq!(
            tool_status_phrase("host_session_read", true),
            "正在查看会话。"
        );
        assert_eq!(
            tool_status_phrase("mcp_copilot_host_session_launch", false),
            "Checking your sessions."
        );
        assert_eq!(
            tool_status_phrase("mcp_board_host_projects_list", false),
            "Checking your sessions."
        );
        assert_eq!(tool_status_phrase("t3_thread_read", false), "Checking T3.");
        assert_eq!(tool_status_phrase("t3_thread_list", true), "正在查看 T3。");
        assert_eq!(
            tool_status_phrase("task_list", false),
            "Checking the board."
        );
        assert_eq!(tool_status_phrase("board_status", true), "正在查看任务板。");
        assert_eq!(
            tool_status_phrase("unknown_tool", false),
            "Working on that."
        );
        assert_eq!(tool_status_phrase("unknown_tool", true), "正在处理。");

        assert_eq!(
            approval_spoken_cue("Waiting for approval: run_command", false),
            "Approval needed to run a command."
        );
        assert_eq!(
            approval_spoken_cue("Waiting for approval: run_command", true),
            "需要你确认执行命令。"
        );
        assert_eq!(
            approval_spoken_cue("Waiting for approval: write_file", false),
            "Approval needed to continue."
        );
        assert_eq!(
            approval_spoken_cue("Waiting for approval: write_file", true),
            "需要你确认后继续。"
        );
    }

    #[tokio::test]
    async fn fallback_ack_gate_preserves_cumulative_delay_across_tool_chains() {
        assert_eq!(compute_fallback_ack_delay_ms(0, 1_800), 1_800);
        assert_eq!(compute_fallback_ack_delay_ms(1_100, 1_800), 700);
        assert_eq!(
            compute_fallback_ack_delay_ms(2_400, 1_800),
            FALLBACK_ACK_CHAIN_DEBOUNCE_MS
        );
        assert_eq!(compute_fallback_ack_delay_ms(500, 100), 100);
        assert_eq!(compute_fallback_ack_delay_ms(0, 0), 0);

        let t0 = std::time::Instant::now();
        let mut gate = FallbackAckGate::default();
        assert_eq!(gate.record_tool_start(t0, 1_800), 1_800);
        assert_eq!(gate.active_tools, 1);

        // Simulated timer completes without firing -> clears handle for subsequent tools.
        let epoch1 = gate.timer_epoch;
        gate.timer_handle = Some(tokio::spawn(async {}));
        gate.clear_finished_timer(epoch1);
        assert!(gate.timer_handle.is_none());

        // Fast tool 1 finishes -> cancels active timer and drops active_tools to 0.
        gate.timer_handle = Some(tokio::spawn(async {
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
        }));
        gate.on_tool_done();
        assert_eq!(gate.active_tools, 0);
        assert!(gate.timer_handle.is_none());

        // Tool 2 starts 1_100 ms after tool 1 -> uses remaining 700 ms instead of resetting to 1_800 ms.
        let t1 = t0 + std::time::Duration::from_millis(1_100);
        assert_eq!(gate.record_tool_start(t1, 1_800), 700);
        assert_eq!(gate.active_tools, 1);

        // Tool 3 starts after cumulative elapsed exceeds delay -> uses short debounce.
        gate.on_tool_done();
        let t2 = t0 + std::time::Duration::from_millis(2_500);
        assert_eq!(
            gate.record_tool_start(t2, 1_800),
            FALLBACK_ACK_CHAIN_DEBOUNCE_MS
        );

        gate.close();
        assert!(gate.closed);
        assert!(gate.timer_handle.is_none());
    }

    #[test]
    fn stt_transcript_dispatch_filters_fillers_when_enabled_and_preserves_confirmations() {
        // Default filter enabled: trivial fillers are ignored in both auto_submit and composer modes.
        assert_eq!(
            decide_stt_transcript_action("   ", true, true),
            SttTranscriptAction::IgnoreEmpty
        );
        assert_eq!(
            decide_stt_transcript_action("呃。", true, true),
            SttTranscriptAction::IgnoreFiller("呃。".into())
        );
        assert_eq!(
            decide_stt_transcript_action("  um... ", false, true),
            SttTranscriptAction::IgnoreFiller("um...".into())
        );
        assert_eq!(
            decide_stt_transcript_action("呃，嗯。", true, true),
            SttTranscriptAction::IgnoreFiller("呃，嗯。".into())
        );

        // Genuine short confirmations and real sentences with fillers pass through.
        assert_eq!(
            decide_stt_transcript_action("好的", true, true),
            SttTranscriptAction::AutoSubmit("好的".into())
        );
        assert_eq!(
            decide_stt_transcript_action("yes", false, true),
            SttTranscriptAction::PopulateComposer("yes".into())
        );
        assert_eq!(
            decide_stt_transcript_action("呃，帮我查一下", true, true),
            SttTranscriptAction::AutoSubmit("呃，帮我查一下".into())
        );
        assert_eq!(
            decide_stt_transcript_action("um check the build", true, true),
            SttTranscriptAction::AutoSubmit("um check the build".into())
        );

        // Filter disabled: fillers pass through normally.
        assert_eq!(
            decide_stt_transcript_action("呃。", true, false),
            SttTranscriptAction::AutoSubmit("呃。".into())
        );
        assert_eq!(
            decide_stt_transcript_action("um...", false, false),
            SttTranscriptAction::PopulateComposer("um...".into())
        );
    }

    #[test]
    fn copilot_toml_stt_filter_filler_utterances_default_and_override() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mem_dir = tmp.path().join("copilot");
        std::fs::create_dir_all(&mem_dir).expect("mkdir");
        let toml_path = mem_dir.join("copilot.toml");
        let base_overrides = CopilotConfigOverrides {
            memory_dir: Some(mem_dir),
            ..Default::default()
        };

        // Backward compatibility: existing copilot.toml without `filter_filler_utterances` defaults true.
        std::fs::write(&toml_path, "[stt]\nauto_submit = true\n").expect("write toml");
        let loaded = build_copilot_config(base_overrides.clone()).expect("load default stt");
        assert!(loaded.stt.filter_filler_utterances);

        // Explicit override in copilot.toml disables filler filtering.
        std::fs::write(
            &toml_path,
            "[stt]\nauto_submit = true\nfilter_filler_utterances = false\n",
        )
        .expect("write disabled toml");
        let disabled = reload_copilot_config_from_disk(&loaded, &base_overrides);
        assert!(!disabled.stt.filter_filler_utterances);
    }

    #[test]
    fn fleet_init_splits_legacy_config_roundtrips_and_enforces_validation() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let mem_dir = tmp.path().join("agent-desktop").join("copilot");
        let cfg_root = tmp.path().join("agent-desktop");
        std::fs::create_dir_all(&mem_dir).expect("mkdir");

        let legacy_path = cfg_root.join("copilot.toml");
        std::fs::write(
            &legacy_path,
            r#"
model = "gemini-4-neon"
smart_model = "gemini-4-carbon"
default_effort = "medium"
idle_reset_secs = 900
auto_reset_context_tokens = 140000
notify_on_thread_events = false
hotkey = "cmd+shift+space"
extra_add_dirs = ["/tmp/work-repo"]

[watcher]
notify_on_settle_default = true

[tts]
enabled = true
steps = 10
spoken_mode = "verbatim"
max_fallback_chars = 320
ack_mode = "llm_only"
ack_fallback_delay_ms = 1400
ack_max_age_ms = 3000
progress_cooldown_secs = 6
voice_design_instruct = "clear, concise"

[stt]
enabled = true
hotkey = "double_option"
mode = "toggle"
auto_submit = false
filter_filler_utterances = false
threads = 6
min_silence_ms = 850
pause_grace_ms = 400

[dictation]
enabled = true
hotkey = "double_control"
mode = "push_to_talk"
insert_method = "type"
restore_clipboard = false
paste_settle_ms = 240
trailing_space = true
"#,
        )
        .expect("write legacy copilot.toml");

        let before = load_layered_copilot_config(Some(&mem_dir))
            .expect("load legacy")
            .expect("legacy present")
            .config;

        // Rejects "active" and "local" as --host-alias.
        for bad_alias in ["active", "ACTIVE", "local", "../bad"] {
            let err = plan_and_apply_fleet_init(&CopilotFleetInitOptions {
                role: Some(HubRole::Spoke),
                hub_url: Some("http://100.64.0.10:9488".into()),
                host_alias: Some(bad_alias.into()),
                memory_dir: Some(mem_dir.clone()),
                ..Default::default()
            })
            .expect_err("invalid host_alias must fail");
            assert!(err.to_string().contains("host-alias"));
        }

        // Rejects invalid --hub-url (missing scheme / whitespace).
        for bad_url in [
            "100.64.0.10:9488",
            "ftp://100.64.0.10:9488",
            "http://bad host:9488",
            "http://",
        ] {
            let err = plan_and_apply_fleet_init(&CopilotFleetInitOptions {
                role: Some(HubRole::Spoke),
                hub_url: Some(bad_url.into()),
                host_alias: Some("mac-a".into()),
                memory_dir: Some(mem_dir.clone()),
                ..Default::default()
            })
            .expect_err("invalid hub_url must fail");
            assert!(err.to_string().contains("hub-url"));
        }

        // Rejects --role spoke without --hub-url when none exists yet.
        assert!(
            plan_and_apply_fleet_init(&CopilotFleetInitOptions {
                role: Some(HubRole::Spoke),
                host_alias: Some("mac-a".into()),
                memory_dir: Some(mem_dir.clone()),
                ..Default::default()
            })
            .is_err()
        );

        // --dry-run produces planned split files without touching disk.
        let dry = plan_and_apply_fleet_init(&CopilotFleetInitOptions {
            role: Some(HubRole::Spoke),
            hub_url: Some("http://100.64.0.10:9488/".into()),
            host_alias: Some("mac-a".into()),
            token_file: Some("~/.config/agent-desktop/hub-token".into()),
            dry_run: true,
            memory_dir: Some(mem_dir.clone()),
            ..Default::default()
        })
        .expect("dry run init");
        assert!(dry.dry_run);
        assert!(legacy_path.is_file(), "dry-run must not rename legacy file");
        assert!(!cfg_root.join("copilot.shared.toml").exists());
        assert!(!cfg_root.join("copilot.local.toml").exists());
        assert!(dry.shared_toml.contains("gemini-4-neon"));
        assert!(dry.local_toml.contains("host_alias = \"mac-a\""));

        // Apply migration!
        let applied = plan_and_apply_fleet_init(&CopilotFleetInitOptions {
            role: None, // defaults to spoke because hub_url is set
            hub_url: Some("http://100.64.0.10:9488/".into()),
            host_alias: Some("mac-a".into()),
            token_file: Some("~/.config/agent-desktop/hub-token".into()),
            memory_dir: Some(mem_dir.clone()),
            ..Default::default()
        })
        .expect("apply fleet init");
        assert_eq!(applied.role, HubRole::Spoke);
        assert!(
            !legacy_path.exists(),
            "legacy copilot.toml should be renamed"
        );
        assert!(
            cfg_root.join("copilot.toml.bak").is_file(),
            "copilot.toml.bak must be preserved"
        );
        assert!(cfg_root.join("copilot.shared.toml").is_file());
        assert!(cfg_root.join("copilot.local.toml").is_file());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            for p in [
                cfg_root.join("copilot.shared.toml"),
                cfg_root.join("copilot.local.toml"),
            ] {
                let mode = std::fs::metadata(&p).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o600, "{} must be 0600", p.display());
            }
        }

        // Round-trip: layered config loads back with identical non-hub settings + new [hub].
        let after = load_layered_copilot_config(Some(&mem_dir))
            .expect("load layered after split")
            .expect("layered present")
            .config;
        let mut expected = before;
        expected.hub.role = HubRole::Spoke;
        expected.hub.url = Some("http://100.64.0.10:9488".into());
        expected.hub.host_alias = Some("mac-a".into());
        expected.hub.token_file = Some("~/.config/agent-desktop/hub-token".into());
        assert_eq!(after, expected);

        // Conflicting [hub] settings fail without --force.
        let conflict = plan_and_apply_fleet_init(&CopilotFleetInitOptions {
            role: Some(HubRole::Hub),
            host_alias: Some("hub".into()),
            memory_dir: Some(mem_dir.clone()),
            ..Default::default()
        })
        .expect_err("conflicting [hub] settings must require --force");
        assert!(conflict.to_string().contains("--force"));

        // With --force, overwrites [hub] while preserving unrelated local keys (e.g. hotkey, tts.enabled).
        let forced = plan_and_apply_fleet_init(&CopilotFleetInitOptions {
            role: Some(HubRole::Hub),
            host_alias: Some("hub".into()),
            bind: Some("127.0.0.1".into()),
            port: Some(9599),
            no_require_tailscale: true,
            force: true,
            memory_dir: Some(mem_dir.clone()),
            ..Default::default()
        })
        .expect("force overwrite [hub]");
        assert_eq!(forced.role, HubRole::Hub);
        let reloaded = load_layered_copilot_config(Some(&mem_dir))
            .unwrap()
            .unwrap()
            .config;
        assert_eq!(reloaded.hub.role, HubRole::Hub);
        assert_eq!(reloaded.hub.host_alias.as_deref(), Some("hub"));
        assert_eq!(reloaded.hub.bind, "127.0.0.1");
        assert_eq!(reloaded.hub.port, 9599);
        assert!(!reloaded.hub.require_tailscale);
        assert_eq!(reloaded.hotkey.as_deref(), Some("cmd+shift+space"));
        assert!(reloaded.tts.enabled);
    }

    #[test]
    fn fleet_init_profile_pointer_hint_detects_host_pointers_for_spokes_only() {
        assert!(!profile_has_host_specific_pointers(
            "# Profile\n- Keep answers short.\n- Prefer concise summaries.\n"
        ));
        assert!(profile_has_host_specific_pointers(
            "# Profile\n\n## Key Pointers\n- repo: example\n"
        ));
        assert!(profile_has_host_specific_pointers(
            "- Default projectId: proj-12345\n"
        ));
        assert!(profile_has_host_specific_pointers(
            "- Use SSH alias `workstation` for builds\n"
        ));

        let tmp = tempfile::tempdir().expect("tempdir");
        let mem_dir = tmp.path().join("agent-desktop").join("copilot");
        std::fs::create_dir_all(&mem_dir).expect("mkdir");
        let profile_path = mem_dir.join("profile.md");

        // Host-agnostic profile produces no hint even for a spoke.
        std::fs::write(&profile_path, "# Profile\n- Keep replies concise.\n").unwrap();
        let clean_spoke = plan_and_apply_fleet_init(&CopilotFleetInitOptions {
            role: Some(HubRole::Spoke),
            hub_url: Some("http://100.64.0.10:9488".into()),
            host_alias: Some("mac-a".into()),
            dry_run: true,
            memory_dir: Some(mem_dir.clone()),
            ..Default::default()
        })
        .expect("clean spoke dry run");
        assert_eq!(clean_spoke.profile_pointer_hint, None);

        // Profile with `## Key Pointers` produces a non-blocking hint for spoke enrollment...
        std::fs::write(
            &profile_path,
            "# Profile\n\n## Key Pointers\n- repo projectId: proj-abc\n",
        )
        .unwrap();
        let spoke_report = plan_and_apply_fleet_init(&CopilotFleetInitOptions {
            role: Some(HubRole::Spoke),
            hub_url: Some("http://100.64.0.10:9488".into()),
            host_alias: Some("mac-a".into()),
            dry_run: true,
            memory_dir: Some(mem_dir.clone()),
            ..Default::default()
        })
        .expect("spoke with pointers dry run");
        let hint = spoke_report
            .profile_pointer_hint
            .expect("spoke enrollment must surface profile pointer hint");
        assert!(hint.contains("host-labeled"));
        assert!(hint.contains("known_t3_projects_by_host"));

        // ...and does not fire for standalone or hub roles.
        let standalone_report = plan_and_apply_fleet_init(&CopilotFleetInitOptions {
            role: Some(HubRole::Standalone),
            dry_run: true,
            memory_dir: Some(mem_dir),
            ..Default::default()
        })
        .expect("standalone dry run");
        assert_eq!(standalone_report.profile_pointer_hint, None);
    }

    #[test]
    fn voice_status_and_check_only_setup_report_tts_venv_readiness() {
        let dir = tempfile::tempdir().expect("tempdir");
        let venv_dir = dir.path().join("tts-venv");
        let hf_cache_dir = dir.path().join("hf-cache");
        let voice_dir = dir.path().join("voice");
        let models_dir = dir.path().join("models");

        let mut cfg = CopilotConfig::with_memory_dir(dir.path().join("copilot"));
        cfg.tts.venv_dir = Some(venv_dir.clone());
        cfg.tts.hf_cache_dir = Some(hf_cache_dir.clone());
        cfg.tts.voice_dir = voice_dir.clone();
        cfg.tts.uv_bin = PathBuf::from("/nonexistent/uv");
        cfg.stt.models_dir = models_dir.clone();

        // Absent venv + absent HF model cache state in voice status payload.
        let absent_payload = build_voice_status_payload(&cfg);
        assert_eq!(
            absent_payload["tts_venv"]["venv_dir"].as_str(),
            Some(venv_dir.to_string_lossy().as_ref())
        );
        assert_eq!(absent_payload["tts_venv"]["venv_ready"], false);
        assert_eq!(
            absent_payload["tts_venv"]["launch_mode"],
            "uv_ephemeral_fallback"
        );
        assert_eq!(
            absent_payload["tts_model_cache"]["cache_dir"].as_str(),
            Some(hf_cache_dir.to_string_lossy().as_ref())
        );
        assert_eq!(absent_payload["tts_model_cache"]["model_cached"], false);

        // `run_voice_setup --check-only` must succeed without creating any directories.
        run_voice_setup(&cfg, false, true, false, false, false, None, true)
            .expect("check-only voice setup should succeed");
        assert!(!voice_dir.exists());
        assert!(!venv_dir.exists());
        assert!(!hf_cache_dir.exists());
        assert!(!models_dir.exists());

        // Ready venv + cached OmniVoice HF snapshot in voice status payload.
        let venv_python = desktop_copilot::tts_venv_python_path(&venv_dir);
        std::fs::create_dir_all(venv_python.parent().expect("parent")).expect("mkdir bin");
        std::fs::write(&venv_python, "#!/bin/sh\n").expect("write stub python");

        let repo_dir = hf_cache_dir.join(desktop_copilot::hf_repo_cache_dir_name(&cfg.tts.model));
        let snap_dir = repo_dir.join("snapshots").join("rev123");
        std::fs::create_dir_all(repo_dir.join("refs")).expect("mkdir refs");
        std::fs::create_dir_all(&snap_dir).expect("mkdir snap");
        std::fs::write(repo_dir.join("refs").join("main"), "rev123\n").expect("write ref");
        std::fs::write(snap_dir.join("config.json"), "{}").expect("write config");

        let ready_payload = build_voice_status_payload(&cfg);
        assert_eq!(ready_payload["tts_venv"]["venv_ready"], true);
        assert_eq!(ready_payload["tts_venv"]["launch_mode"], "persistent_venv");
        assert_eq!(
            ready_payload["tts_venv"]["python_path"].as_str(),
            Some(venv_python.to_string_lossy().as_ref())
        );
        assert_eq!(ready_payload["tts_model_cache"]["model_cached"], true);
        assert_eq!(
            ready_payload["tts_model_cache"]["snapshot_path"].as_str(),
            Some(snap_dir.to_string_lossy().as_ref())
        );
    }

    #[test]
    fn voice_timing_warns_when_turn_completes_with_clauses_waiting_on_loading_worker() {
        let waiting = desktop_copilot::TtsTurnMetricsSnapshot {
            first_audio_ms: None,
            tts_loading_at_submit: true,
            tts_clauses_enqueued: 3,
            tts_clauses_synthesized: 0,
        };
        assert!(should_warn_tts_waiting_on_loading_worker(
            true, &waiting, true, false, false
        ));
        assert!(should_warn_tts_waiting_on_loading_worker(
            true, &waiting, false, false, false
        ));
        // No warning if voice mode is off, playback is paused (dictation), or worker is loaded.
        assert!(!should_warn_tts_waiting_on_loading_worker(
            false, &waiting, true, false, false
        ));
        assert!(!should_warn_tts_waiting_on_loading_worker(
            true, &waiting, true, false, true
        ));
        assert!(!should_warn_tts_waiting_on_loading_worker(
            true, &waiting, false, true, false
        ));
        // No warning if all enqueued clauses already synthesized or none were enqueued.
        let completed = desktop_copilot::TtsTurnMetricsSnapshot {
            first_audio_ms: Some(420),
            tts_loading_at_submit: false,
            tts_clauses_enqueued: 2,
            tts_clauses_synthesized: 2,
        };
        assert!(!should_warn_tts_waiting_on_loading_worker(
            true, &completed, true, false, false
        ));
        let none_queued = desktop_copilot::TtsTurnMetricsSnapshot::default();
        assert!(!should_warn_tts_waiting_on_loading_worker(
            true,
            &none_queued,
            true,
            false,
            false
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn hud_command_tts_classification_preserves_inflight_turn_on_dictation_and_voice_start() {
        use desktop_macos::hud::HudCommand as MacHudCommand;

        // StartDictation / StartVoiceInput pause+silence without barge_in or interrupting the turn.
        assert_eq!(
            classify_mac_hud_command_tts_action(
                &MacHudCommand::StartDictation {
                    auto_stop_on_pause: true
                },
                "gemini-helium",
                true,
                true,
            ),
            (HudCommandTtsAction::PauseAndSilenceCurrent, false)
        );
        assert_eq!(
            classify_mac_hud_command_tts_action(
                &MacHudCommand::StartVoiceInput {
                    auto_stop_on_pause: true
                },
                "gemini-helium",
                true,
                true,
            ),
            (HudCommandTtsAction::PauseAndSilenceCurrent, false)
        );
        // When dictation/STT is disabled, StartDictation/StartVoiceInput must NOT pause TTS.
        assert_eq!(
            classify_mac_hud_command_tts_action(
                &MacHudCommand::StartDictation {
                    auto_stop_on_pause: true
                },
                "gemini-helium",
                true,
                false,
            ),
            (HudCommandTtsAction::None, false)
        );
        assert_eq!(
            classify_mac_hud_command_tts_action(
                &MacHudCommand::StartVoiceInput {
                    auto_stop_on_pause: true
                },
                "gemini-helium",
                false,
                true,
            ),
            (HudCommandTtsAction::None, false)
        );

        // Turn-replacing / explicit-stop commands still perform full barge_in.
        for (cmd, expected_interrupt) in [
            (MacHudCommand::Submit("hi".into()), true),
            (MacHudCommand::StopActiveTurn, true),
            (MacHudCommand::ResetContext, true),
            (MacHudCommand::RestartHud, true),
            (MacHudCommand::Quit, true),
            (MacHudCommand::BargeInTts, false),
            (MacHudCommand::SetTtsEnabled(false), false),
            (MacHudCommand::SelectModel("gemini-4-neon".into()), true),
        ] {
            assert_eq!(
                classify_mac_hud_command_tts_action(&cmd, "gemini-helium", true, true),
                (HudCommandTtsAction::BargeIn, expected_interrupt),
                "unexpected TTS classification for {cmd:?}"
            );
        }

        // Selecting the already-active model or enabling TTS does not barge in.
        assert_eq!(
            classify_mac_hud_command_tts_action(
                &MacHudCommand::SelectModel("gemini-helium".into()),
                "gemini-helium",
                true,
                true,
            ),
            (HudCommandTtsAction::None, false)
        );
        assert_eq!(
            classify_mac_hud_command_tts_action(
                &MacHudCommand::SetTtsEnabled(true),
                "gemini-helium",
                true,
                true,
            ),
            (HudCommandTtsAction::None, false)
        );
        assert_eq!(
            classify_mac_hud_command_tts_action(
                &MacHudCommand::ClearDictationHistory,
                "gemini-helium",
                true,
                true,
            ),
            (HudCommandTtsAction::None, false)
        );
    }

    #[test]
    fn format_dictation_menu_label_reflects_delivery_and_app() {
        let now = chrono::Utc::now();
        let inserted = DictationHistoryEntry {
            id: 1,
            timestamp: now,
            text: "Hello world".into(),
            app: Some("Notes".into()),
            bundle_id: None,
            window_title: None,
            delivery: DictationDeliveryStatus::Inserted,
            insert_method: Some(DictationInsertMethod::Paste),
            detail: None,
        };
        assert_eq!(
            format_dictation_menu_label(&inserted),
            "Notes · Hello world"
        );

        let clip = DictationHistoryEntry {
            delivery: DictationDeliveryStatus::KeptOnClipboard,
            app: Some("Finder".into()),
            text: "Saved when unfocused".into(),
            ..inserted.clone()
        };
        assert_eq!(
            format_dictation_menu_label(&clip),
            "[clipboard] Finder · Saved when unfocused"
        );

        let failed_no_app = DictationHistoryEntry {
            delivery: DictationDeliveryStatus::Failed,
            app: None,
            text: "Accessibility error fallback".into(),
            ..inserted
        };
        assert_eq!(
            format_dictation_menu_label(&failed_no_app),
            "[failed] Accessibility error fallback"
        );
    }

    #[tokio::test]
    async fn dictate_history_copy_stdout_and_clear_cli_handlers_roundtrip() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let hist_path = tmp.path().join("dictation-history.jsonl");
        let cfg = CopilotConfig::with_memory_dir(tmp.path());
        let store = DictationHistoryStore::from_config(&cfg.dictation, Some(&hist_path));

        let e1 = store
            .record(NewDictationEntry {
                text: "First line\nsecond line".into(),
                app: Some("Notes".into()),
                bundle_id: Some("com.apple.Notes".into()),
                window_title: Some("Scratch".into()),
                delivery: DictationDeliveryStatus::Inserted,
                insert_method: Some(DictationInsertMethod::Paste),
                detail: Some("pasted 22 chars".into()),
            })
            .unwrap()
            .unwrap();
        let e2 = store
            .record(NewDictationEntry {
                text: "Recovered unfocused speech".into(),
                app: Some("Finder".into()),
                bundle_id: Some("com.apple.finder".into()),
                window_title: None,
                delivery: DictationDeliveryStatus::KeptOnClipboard,
                insert_method: Some(DictationInsertMethod::Paste),
                detail: Some("no text input focused; kept 26 chars on clipboard".into()),
            })
            .unwrap()
            .unwrap();

        run_dictate_history(&cfg, Some(&hist_path), 10, Some("unfocused"), false, true)
            .expect("history search json");
        run_dictate_history(&cfg, Some(&hist_path), 10, None, true, false)
            .expect("history full text");
        run_dictate_copy(&cfg, Some(&hist_path), None, true, false).expect("copy latest --stdout");
        run_dictate_copy(&cfg, Some(&hist_path), Some(e1.id), true, true)
            .expect("copy by id --stdout --json");
        assert!(
            run_dictate_copy(&cfg, Some(&hist_path), Some(999), true, false).is_err(),
            "missing entry id should error"
        );
        assert_eq!(store.latest().unwrap().unwrap().id, e2.id);

        run_dictate_clear_with_socket(&cfg, Some(&hist_path), None, true)
            .await
            .expect("clear history");
        assert_eq!(store.count().unwrap(), 0);
        assert!(
            run_dictate_copy(&cfg, Some(&hist_path), None, true, false).is_err(),
            "copy latest on empty history should error"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn hud_control_socket_accepts_dictation_history_changed() {
        let tmp = tempfile::TempDir::new().expect("tempdir");
        let sock_path = tmp.path().join("hud-dictation-ctrl.sock");
        let (_srv, mut rx) = HudControlServer::bind(sock_path.clone()).expect("bind socket");

        let server_task = tokio::spawn(async move {
            let cmd = rx.recv().await.expect("receive control command");
            assert_eq!(
                cmd.request.action,
                HudControlAction::DictationHistoryChanged
            );
            let _ = cmd.reply_tx.send(HudControlResponse {
                ok: true,
                action: HudControlAction::DictationHistoryChanged,
                deferred: false,
                pid: std::process::id(),
                message: "Refreshed".into(),
            });
        });

        let resp = send_hud_control(&sock_path, HudControlAction::DictationHistoryChanged)
            .await
            .expect("send DictationHistoryChanged");
        assert!(resp.ok);
        assert_eq!(resp.action, HudControlAction::DictationHistoryChanged);
        server_task.await.expect("server task");
    }
}
