//! Managed OmniVoice 4-bit MLX sidecar worker, private Auto Dual-Ref config
//! inspection, clause-streaming [`TtsController`] / [`TtsTurnStream`], lazy
//! startup + idle unload, and instant barge-in cancellation (`#![forbid(unsafe_code)]`).

use std::collections::VecDeque;
use std::io::{BufRead as _, BufReader, Write as _};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot, watch};

use crate::t3_runner::terminate_child_tree;
use crate::tts::audio::{AudioOutputSink, RecordingAudioSink, TtsEchoGuard, default_audio_sink};
use crate::tts::text::{
    ClauseLanguage, ClauseSplitConfig, ClauseSplitter, LoadedVoiceRefs, PreparedClause,
    prepare_spoken_clause,
};
use crate::types::{
    CopilotError, DEFAULT_TTS_MAX_ACK_CHARS, HF_HUB_CACHE_ENV, TtsConfig,
    default_legacy_hf_hub_cache_dir,
};

/// Embedded Python 3.12 MLX OmniVoice 4-bit worker script.
pub const OMNIVOICE_WORKER_SCRIPT: &str = include_str!("omnivoice_worker.py");

/// File name of the private voice reference manifest inside `tts.voice_dir`.
pub const VOICE_REFS_FILENAME: &str = "voice-refs.json";

/// Python packages installed into the persistent `tts-venv` for OmniVoice 4-bit MLX.
pub const TTS_VENV_PACKAGES: &[&str] = &["mlx-audio", "soundfile"];

/// Sentinel file placed inside `tts-venv` while provisioning/repairing is in progress.
/// Present only if `uv pip install` or post-install import verification did not complete,
/// ensuring broken/partial venvs fall back cleanly instead of crashing worker launches.
const TTS_VENV_INCOMPLETE_MARKER: &str = ".tts-venv.incomplete";

/// Startup timeout for the OmniVoice MLX worker (covers first-run model download/load).
const WORKER_STARTUP_TIMEOUT: Duration = Duration::from_secs(300);
/// Per-clause synthesis timeout so a wedged worker never stalls forever.
const WORKER_SYNTH_TIMEOUT: Duration = Duration::from_secs(90);
/// Maximum queued clauses per turn to keep memory bounded if LLM outruns TTS.
const MAX_QUEUED_CLAUSES: usize = 64;

/// Single language entry in `~/.config/agent-desktop/voice/voice-refs.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceRefEntry {
    /// Relative (inside `voice_dir`) or absolute path to the ~3 s WAV reference clip.
    pub file: String,
    /// Exact transcript spoken in the reference clip.
    pub text: String,
}

/// Private dual-reference voice cloning manifest (`~/.config/agent-desktop/voice/voice-refs.json`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct VoiceRefConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub en: Option<VoiceRefEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zh: Option<VoiceRefEntry>,
}

/// Inspection result for `~/.config/agent-desktop/voice/` and `voice-refs.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceRefInspection {
    pub voice_dir: PathBuf,
    pub voice_dir_exists: bool,
    pub refs_manifest_path: PathBuf,
    pub refs_manifest_exists: bool,
    pub loaded_refs: LoadedVoiceRefs,
    pub mode: String,
    pub en_clip_path: Option<PathBuf>,
    pub zh_clip_path: Option<PathBuf>,
    pub warnings: Vec<String>,
}

/// Inspect `voice_dir` and validate optional `voice-refs.json` + reference clips
/// without creating or modifying any files.
#[must_use]
pub fn inspect_voice_refs(voice_dir: &Path) -> VoiceRefInspection {
    let refs_manifest_path = voice_dir.join(VOICE_REFS_FILENAME);
    let voice_dir_exists = voice_dir.is_dir();
    let refs_manifest_exists = refs_manifest_path.is_file();
    let mut loaded_refs = LoadedVoiceRefs::default();
    let mut en_clip_path = None;
    let mut zh_clip_path = None;
    let mut warnings = Vec::new();

    if refs_manifest_exists {
        match std::fs::read_to_string(&refs_manifest_path) {
            Ok(raw) => match serde_json::from_str::<VoiceRefConfig>(&raw) {
                Ok(cfg) => {
                    if let Some(en) = cfg.en {
                        match validate_ref_slot(voice_dir, "en", &en) {
                            Ok(path) => {
                                loaded_refs.en = true;
                                en_clip_path = Some(path);
                            }
                            Err(msg) => warnings.push(msg),
                        }
                    }
                    if let Some(zh) = cfg.zh {
                        match validate_ref_slot(voice_dir, "zh", &zh) {
                            Ok(path) => {
                                loaded_refs.zh = true;
                                zh_clip_path = Some(path);
                            }
                            Err(msg) => warnings.push(msg),
                        }
                    }
                }
                Err(err) => {
                    warnings.push(format!(
                        "invalid JSON in {}: {err}",
                        refs_manifest_path.display()
                    ));
                }
            },
            Err(err) => {
                warnings.push(format!(
                    "failed reading {}: {err}",
                    refs_manifest_path.display()
                ));
            }
        }
    }

    let mode = if loaded_refs.is_dual_ref() {
        "dual_ref".to_string()
    } else if loaded_refs.has_any() {
        "partial_ref".to_string()
    } else {
        "voice_design".to_string()
    };

    VoiceRefInspection {
        voice_dir: voice_dir.to_path_buf(),
        voice_dir_exists,
        refs_manifest_path,
        refs_manifest_exists,
        loaded_refs,
        mode,
        en_clip_path,
        zh_clip_path,
        warnings,
    }
}

fn validate_ref_slot(
    voice_dir: &Path,
    slot: &str,
    entry: &VoiceRefEntry,
) -> Result<PathBuf, String> {
    if entry.file.trim().is_empty() {
        return Err(format!("voice-refs.json `{slot}.file` is empty"));
    }
    if entry.text.trim().is_empty() {
        return Err(format!("voice-refs.json `{slot}.text` is empty"));
    }
    let raw_path = Path::new(entry.file.trim());
    let resolved = if raw_path.is_absolute() {
        raw_path.to_path_buf()
    } else {
        voice_dir.join(raw_path)
    };
    if !resolved.is_file() {
        return Err(format!(
            "voice ref clip `{slot}` not found at {}",
            resolved.display()
        ));
    }
    Ok(resolved)
}

/// Expected Python interpreter path inside a persistent `tts-venv` directory
/// (`<venv_dir>/bin/python` on Unix, `<venv_dir>/Scripts/python.exe` on Windows).
#[must_use]
pub fn tts_venv_python_path(venv_dir: &Path) -> PathBuf {
    #[cfg(windows)]
    {
        venv_dir.join("Scripts").join("python.exe")
    }
    #[cfg(not(windows))]
    {
        venv_dir.join("bin").join("python")
    }
}

/// Read-only inspection result for the persistent OmniVoice TTS Python virtual environment.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsVenvInspection {
    pub venv_dir: PathBuf,
    pub python_path: PathBuf,
    pub venv_ready: bool,
    pub launch_mode: String,
}

/// Inspect a persistent `tts-venv` directory without creating or modifying any files.
#[must_use]
pub fn inspect_tts_venv(venv_dir: &Path) -> TtsVenvInspection {
    let python_path = tts_venv_python_path(venv_dir);
    let venv_ready = is_tts_venv_ready(venv_dir, &python_path);
    let launch_mode = if venv_ready {
        "persistent_venv".to_string()
    } else {
        "uv_ephemeral_fallback".to_string()
    };
    TtsVenvInspection {
        venv_dir: venv_dir.to_path_buf(),
        python_path,
        venv_ready,
        launch_mode,
    }
}

fn is_tts_venv_ready(venv_dir: &Path, python_path: &Path) -> bool {
    python_path.is_file() && !venv_dir.join(TTS_VENV_INCOMPLETE_MARKER).exists()
}

/// Convert a HuggingFace model repo ID (e.g. `"mlx-community/OmniVoice-bf16"`) into the
/// standard HuggingFace Hub cache folder name (`"models--mlx-community--OmniVoice-bf16"`).
#[must_use]
pub fn hf_repo_cache_dir_name(model: &str) -> String {
    format!("models--{}", model.trim().replace('/', "--"))
}

fn expand_model_local_path(model: &str) -> PathBuf {
    let trimmed = model.trim();
    if trimmed == "~"
        && let Some(home) = dirs::home_dir()
    {
        return home;
    }
    if let Some(rest) = trimmed.strip_prefix("~/")
        && let Some(home) = dirs::home_dir()
    {
        return home.join(rest);
    }
    PathBuf::from(trimmed)
}

fn dir_has_readable_file(dir: &Path) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    for entry in entries.flatten() {
        if entry.path().is_file() {
            return true;
        }
    }
    false
}

/// Locate a valid cached HuggingFace Hub snapshot directory for `model` under `cache_dir`
/// (or return `model` itself if it already names an existing local directory).
#[must_use]
pub fn find_cached_hf_snapshot(cache_dir: &Path, model: &str) -> Option<PathBuf> {
    let local_candidate = expand_model_local_path(model);
    if local_candidate.is_dir() {
        return Some(local_candidate);
    }

    let repo_dir = cache_dir.join(hf_repo_cache_dir_name(model));
    let snapshots_dir = repo_dir.join("snapshots");
    if !snapshots_dir.is_dir() {
        return None;
    }

    let ref_main = repo_dir.join("refs").join("main");
    if let Ok(rev) = std::fs::read_to_string(&ref_main) {
        let rev = rev.trim();
        if !rev.is_empty() && !rev.contains('/') && !rev.contains('\\') && !rev.contains("..") {
            let snap = snapshots_dir.join(rev);
            if snap.is_dir() && dir_has_readable_file(&snap) {
                return Some(snap);
            }
        }
    }

    let mut subdirs: Vec<PathBuf> = std::fs::read_dir(&snapshots_dir)
        .ok()?
        .flatten()
        .map(|entry| entry.path())
        .filter(|path| path.is_dir())
        .collect();
    subdirs.sort();
    subdirs.into_iter().find(|snap| dir_has_readable_file(snap))
}

/// Read-only inspection result for OmniVoice's persistent HuggingFace Hub model cache.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsModelCacheInspection {
    pub model: String,
    pub cache_dir: PathBuf,
    pub model_cached: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub snapshot_path: Option<PathBuf>,
    pub legacy_cached: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legacy_snapshot_path: Option<PathBuf>,
    pub migrated_from_legacy: bool,
}

/// Inspect OmniVoice's persistent HuggingFace Hub cache (and check legacy
/// `~/.cache/huggingface/hub` if absent) without mutating any files.
#[must_use]
pub fn inspect_tts_model_cache(model: &str, cache_dir: &Path) -> TtsModelCacheInspection {
    let legacy = default_legacy_hf_hub_cache_dir();
    inspect_tts_model_cache_with_legacy(model, cache_dir, Some(&legacy))
}

/// Deterministic helper for read-only inspection of persistent + optional legacy HF cache.
#[must_use]
pub fn inspect_tts_model_cache_with_legacy(
    model: &str,
    cache_dir: &Path,
    legacy_cache_dir: Option<&Path>,
) -> TtsModelCacheInspection {
    let local_candidate = expand_model_local_path(model);
    if local_candidate.is_dir() {
        return TtsModelCacheInspection {
            model: model.to_string(),
            cache_dir: cache_dir.to_path_buf(),
            model_cached: true,
            snapshot_path: Some(local_candidate),
            legacy_cached: false,
            legacy_snapshot_path: None,
            migrated_from_legacy: false,
        };
    }

    if let Some(snapshot) = find_cached_hf_snapshot(cache_dir, model) {
        return TtsModelCacheInspection {
            model: model.to_string(),
            cache_dir: cache_dir.to_path_buf(),
            model_cached: true,
            snapshot_path: Some(snapshot),
            legacy_cached: false,
            legacy_snapshot_path: None,
            migrated_from_legacy: false,
        };
    }

    let legacy_snapshot = legacy_cache_dir
        .filter(|legacy| *legacy != cache_dir)
        .and_then(|legacy| find_cached_hf_snapshot(legacy, model));

    TtsModelCacheInspection {
        model: model.to_string(),
        cache_dir: cache_dir.to_path_buf(),
        model_cached: false,
        snapshot_path: None,
        legacy_cached: legacy_snapshot.is_some(),
        legacy_snapshot_path: legacy_snapshot,
        migrated_from_legacy: false,
    }
}

fn copy_hf_repo_tree(
    src_root: &Path,
    dst_root: &Path,
    src: &Path,
    dst: &Path,
) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let src_path = entry.path();
        let dst_path = dst.join(entry.file_name());
        let meta = std::fs::symlink_metadata(&src_path)?;
        if meta.file_type().is_symlink() {
            let link_target = std::fs::read_link(&src_path)?;
            #[cfg(unix)]
            {
                let target_to_write = if link_target.is_absolute()
                    && let Ok(rel) = link_target.strip_prefix(src_root)
                {
                    dst_root.join(rel)
                } else {
                    link_target
                };
                std::os::unix::fs::symlink(&target_to_write, &dst_path)?;
            }
            #[cfg(not(unix))]
            {
                let _ = (src_root, dst_root, link_target);
                std::fs::copy(&src_path, &dst_path)?;
            }
        } else if meta.is_dir() {
            copy_hf_repo_tree(src_root, dst_root, &src_path, &dst_path)?;
        } else if meta.is_file() {
            std::fs::copy(&src_path, &dst_path)?;
        }
    }
    Ok(())
}

/// Ensure the persistent `HF_HUB_CACHE` directory is ready for `model`, migrating an
/// existing snapshot from `legacy_cache_dir` (e.g. `~/.cache/huggingface/hub`) when the
/// persistent cache is empty so existing installs avoid a one-time ~1.6 GB re-download.
///
/// Returns `(effective_hf_hub_cache_dir, migrated_from_legacy)`. If migration fails (e.g.
/// permissions or insufficient disk space), falls back to reusing `legacy_cache_dir` so
/// the worker can still load offline without triggering a mid-turn download.
pub fn prepare_tts_hf_cache_dir(
    model: &str,
    target_cache_dir: &Path,
    legacy_cache_dir: Option<&Path>,
) -> (PathBuf, bool) {
    let local_candidate = expand_model_local_path(model);
    if local_candidate.is_dir() {
        return (target_cache_dir.to_path_buf(), false);
    }
    if find_cached_hf_snapshot(target_cache_dir, model).is_some() {
        return (target_cache_dir.to_path_buf(), false);
    }

    if let Err(err) = std::fs::create_dir_all(target_cache_dir) {
        tracing::warn!(
            cache_dir = %target_cache_dir.display(),
            error = %err,
            "failed creating persistent OmniVoice HF cache directory"
        );
        if let Some(legacy) = legacy_cache_dir
            && legacy != target_cache_dir
            && find_cached_hf_snapshot(legacy, model).is_some()
        {
            return (legacy.to_path_buf(), false);
        }
        return (target_cache_dir.to_path_buf(), false);
    }

    let Some(legacy) = legacy_cache_dir.filter(|legacy| *legacy != target_cache_dir) else {
        return (target_cache_dir.to_path_buf(), false);
    };
    if find_cached_hf_snapshot(legacy, model).is_none() {
        return (target_cache_dir.to_path_buf(), false);
    }

    let repo_dir_name = hf_repo_cache_dir_name(model);
    let src_repo_dir = legacy.join(&repo_dir_name);
    let dst_repo_dir = target_cache_dir.join(&repo_dir_name);

    // If a stale empty destination folder exists without a valid snapshot, remove it so
    // an atomic rename can succeed.
    if dst_repo_dir.exists() && find_cached_hf_snapshot(target_cache_dir, model).is_none() {
        let _ = std::fs::remove_dir(&dst_repo_dir);
    }

    if !dst_repo_dir.exists() {
        match std::fs::rename(&src_repo_dir, &dst_repo_dir) {
            Ok(()) => {
                tracing::info!(
                    model = %model,
                    from = %src_repo_dir.display(),
                    to = %dst_repo_dir.display(),
                    "migrated OmniVoice HF snapshot from legacy cache to persistent storage"
                );
                return (target_cache_dir.to_path_buf(), true);
            }
            Err(rename_err) => {
                if find_cached_hf_snapshot(target_cache_dir, model).is_some() {
                    return (target_cache_dir.to_path_buf(), false);
                }
                tracing::debug!(
                    from = %src_repo_dir.display(),
                    to = %dst_repo_dir.display(),
                    error = %rename_err,
                    "atomic rename of OmniVoice HF cache failed; attempting symlink-preserving copy"
                );
            }
        }
    }

    static MIGRATE_SEQ: AtomicU64 = AtomicU64::new(0);
    let seq = MIGRATE_SEQ.fetch_add(1, Ordering::Relaxed);
    let staging_dir = target_cache_dir.join(format!(
        ".migrate-{repo_dir_name}.{}.{seq}",
        std::process::id()
    ));
    let copy_res = copy_hf_repo_tree(&src_repo_dir, &dst_repo_dir, &src_repo_dir, &staging_dir)
        .and_then(|()| {
            if dst_repo_dir.exists() && find_cached_hf_snapshot(target_cache_dir, model).is_none() {
                let _ = std::fs::remove_dir_all(&dst_repo_dir);
            }
            std::fs::rename(&staging_dir, &dst_repo_dir)
        });
    match copy_res {
        Ok(()) if find_cached_hf_snapshot(target_cache_dir, model).is_some() => {
            tracing::info!(
                model = %model,
                from = %src_repo_dir.display(),
                to = %dst_repo_dir.display(),
                "copied OmniVoice HF snapshot from legacy cache to persistent storage"
            );
            (target_cache_dir.to_path_buf(), true)
        }
        Ok(()) => {
            let _ = std::fs::remove_dir_all(&staging_dir);
            (legacy.to_path_buf(), false)
        }
        Err(err) => {
            let _ = std::fs::remove_dir_all(&staging_dir);
            if find_cached_hf_snapshot(target_cache_dir, model).is_some() {
                return (target_cache_dir.to_path_buf(), false);
            }
            tracing::warn!(
                model = %model,
                from = %src_repo_dir.display(),
                to = %dst_repo_dir.display(),
                error = %err,
                "failed migrating OmniVoice HF cache; reusing legacy cache directory"
            );
            (legacy.to_path_buf(), false)
        }
    }
}

/// Strategy describing how to launch the OmniVoice worker process.
///
/// Uses the persistent `tts-venv` Python interpreter directly (`<venv_python> -u <script>`)
/// when present on disk for zero `uv` startup overhead and offline-safe wake-from-idle.
/// Falls back cleanly to `uv run --python <py> --with mlx-audio --with soundfile python -u <script>`
/// when the persistent venv has not been provisioned yet. Can be overridden with a custom
/// command in tests so CI runs without MLX.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TtsWorkerLaunchSpec {
    pub program: PathBuf,
    pub prefix_args: Vec<String>,
    pub script_path_override: Option<PathBuf>,
}

impl TtsWorkerLaunchSpec {
    /// Resolve the worker launch spec from `cfg`: prefers the persistent `tts-venv`
    /// Python interpreter (`<venv_python> -u <script>`) when present on disk, falling
    /// back to `uv run --python <py> --with mlx-audio --with soundfile python -u`.
    #[must_use]
    pub fn from_config(cfg: &TtsConfig) -> Self {
        let venv_dir = cfg.effective_venv_dir();
        let venv_python = tts_venv_python_path(&venv_dir);
        if is_tts_venv_ready(&venv_dir, &venv_python) {
            return Self::persistent_venv(venv_python);
        }
        Self::ephemeral_uv(cfg)
    }

    /// Direct persistent-venv launch spec (`<venv_python> -u <script>`).
    #[must_use]
    pub fn persistent_venv(venv_python: impl Into<PathBuf>) -> Self {
        Self {
            program: venv_python.into(),
            prefix_args: vec!["-u".to_string()],
            script_path_override: None,
        }
    }

    /// Ephemeral `uv run --python <py> --with mlx-audio --with soundfile python -u` fallback spec.
    #[must_use]
    pub fn ephemeral_uv(cfg: &TtsConfig) -> Self {
        Self {
            program: cfg.uv_bin.clone(),
            prefix_args: vec![
                "run".to_string(),
                "--python".to_string(),
                cfg.python_version.clone(),
                "--with".to_string(),
                "mlx-audio".to_string(),
                "--with".to_string(),
                "soundfile".to_string(),
                "python".to_string(),
                "-u".to_string(),
            ],
            script_path_override: None,
        }
    }

    /// Custom command override (used by unit/integration tests with mock stdio workers).
    #[must_use]
    pub fn custom(program: impl Into<PathBuf>, args: Vec<String>) -> Self {
        Self {
            program: program.into(),
            prefix_args: args,
            script_path_override: Some(PathBuf::new()),
        }
    }
}

/// Ready handshake metadata emitted by the OmniVoice worker upon initialization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerReadyInfo {
    pub model: String,
    pub sample_rate: u32,
    pub refs_loaded: Vec<String>,
    pub mode: String,
    pub load_ms: u64,
}

/// Per-clause synthesis report returned by [`TtsController::synthesize_text_report`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtsClauseReport {
    pub index: usize,
    pub raw_spoken: String,
    pub normalized_text: String,
    pub language: ClauseLanguage,
    pub route: String,
    pub samples: usize,
    pub sample_rate: u32,
    pub gen_ms: u64,
    pub rtf: f64,
}

/// End-to-end TTS test summary returned by `desktop copilot voice test --tts-text`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtsTestReport {
    pub model: String,
    pub steps: u32,
    pub normalize_digits: bool,
    pub worker_mode: String,
    pub refs_loaded: Vec<String>,
    pub worker_load_ms: u64,
    pub ttfa_ms: u64,
    pub total_ms: u64,
    pub audio_duration_ms: u64,
    pub overall_rtf: f64,
    pub total_samples: usize,
    pub sample_rate: u32,
    pub clauses: Vec<TtsClauseReport>,
    pub played_audio: bool,
    pub saved_wav: Option<PathBuf>,
}

/// Options controlling `desktop copilot voice setup` TTS provisioning and verification.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TtsSetupOptions {
    /// Check local runtimes/directories without downloading packages or model weights.
    pub skip_model_download: bool,
    /// Strictly non-mutating check: never creates directories, modifies `tts-venv`, or spawns worker.
    pub check_only: bool,
    /// Force recreating/reinstalling the persistent `tts-venv` even when already import-ready.
    pub force_venv: bool,
}

/// Setup/verification report returned by `desktop copilot voice setup`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TtsSetupReport {
    pub uv_bin: PathBuf,
    pub uv_available: bool,
    pub python_version: String,
    pub model: String,
    pub venv_dir: PathBuf,
    pub venv_ready: bool,
    pub venv_provisioned: bool,
    pub launch_mode: String,
    pub model_cache: TtsModelCacheInspection,
    pub voice_refs: VoiceRefInspection,
    pub worker_verified: bool,
    pub worker_ready: Option<WorkerReadyInfo>,
    pub skipped_model_download: bool,
    pub check_only: bool,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum WorkerOutbound {
    Ready {
        #[serde(default)]
        model: String,
        #[serde(default = "default_sr")]
        sample_rate: u32,
        #[serde(default)]
        refs_loaded: Vec<String>,
        #[serde(default)]
        mode: String,
        #[serde(default)]
        load_ms: u64,
    },
    Audio {
        id: u64,
        generation: u64,
        #[serde(default)]
        route: String,
        #[serde(default = "default_sr")]
        sample_rate: u32,
        #[serde(default)]
        encoding: String,
        #[serde(default)]
        pcm_b64: String,
    },
    Done {
        id: u64,
        #[serde(default)]
        route: String,
        #[serde(default)]
        total_samples: usize,
        #[serde(default)]
        total_ms: u64,
    },
    Pong,
    Bye,
    Error {
        #[serde(default)]
        id: Option<u64>,
        #[serde(default)]
        fatal: bool,
        #[serde(default)]
        message: String,
    },
}

const fn default_sr() -> u32 {
    24_000
}

#[derive(Debug, Serialize)]
struct SynthesizeRequest<'a> {
    #[serde(rename = "type")]
    kind: &'static str,
    id: u64,
    generation: u64,
    text: &'a str,
    language: &'a str,
    steps: u32,
    instruct: &'a str,
}

#[derive(Debug)]
struct SynthChunkResult {
    samples: Vec<f32>,
    sample_rate: u32,
}

/// Materialize `OMNIVOICE_WORKER_SCRIPT` into a `0600` file under the user's state dir
/// (or `$TMPDIR` fallback) so `uv run ... python -u <path>` can execute it cleanly
/// while reserving `stdin` strictly for line-oriented JSON requests.
pub fn materialize_worker_script() -> Result<PathBuf, CopilotError> {
    let base_dir = dirs::home_dir()
        .map(|h| h.join(".local").join("state").join("agent-desktop"))
        .unwrap_or_else(std::env::temp_dir);
    std::fs::create_dir_all(&base_dir).map_err(|e| {
        CopilotError::Tts(format!(
            "failed creating worker script dir {}: {e}",
            base_dir.display()
        ))
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(&base_dir, std::fs::Permissions::from_mode(0o700));
    }

    let script_path = base_dir.join("omnivoice_worker.py");
    let needs_write = std::fs::read_to_string(&script_path)
        .map(|existing| existing != OMNIVOICE_WORKER_SCRIPT)
        .unwrap_or(true);
    if needs_write {
        let tmp_path = base_dir.join(format!(".omnivoice_worker.py.tmp.{}", std::process::id()));
        std::fs::write(&tmp_path, OMNIVOICE_WORKER_SCRIPT).map_err(|e| {
            CopilotError::Tts(format!(
                "failed writing worker script {}: {e}",
                tmp_path.display()
            ))
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = std::fs::set_permissions(&tmp_path, std::fs::Permissions::from_mode(0o600));
        }
        std::fs::rename(&tmp_path, &script_path).map_err(|e| {
            let _ = std::fs::remove_file(&tmp_path);
            CopilotError::Tts(format!(
                "failed installing worker script {}: {e}",
                script_path.display()
            ))
        })?;
    }
    Ok(script_path)
}

/// Decode base64 little-endian `i16` or `f32` PCM into normalized `f32` samples (`-1.0..=1.0`).
fn decode_pcm_chunk(encoding: &str, pcm_b64: &str) -> Result<Vec<f32>, CopilotError> {
    if pcm_b64.is_empty() {
        return Ok(Vec::new());
    }
    let raw = base64::engine::general_purpose::STANDARD
        .decode(pcm_b64)
        .map_err(|e| CopilotError::InvalidInput(format!("invalid base64 PCM from worker: {e}")))?;

    match encoding {
        "" | "pcm_i16le" => {
            if !raw.len().is_multiple_of(2) {
                return Err(CopilotError::InvalidInput(
                    "odd byte length for pcm_i16le audio chunk".into(),
                ));
            }
            let (chunks, _) = raw.as_chunks::<2>();
            let mut out = Vec::with_capacity(chunks.len());
            for pair in chunks {
                let sample = i16::from_le_bytes(*pair);
                out.push(f32::from(sample) / 32768.0);
            }
            Ok(out)
        }
        "pcm_f32le" => {
            if !raw.len().is_multiple_of(4) {
                return Err(CopilotError::InvalidInput(
                    "unaligned byte length for pcm_f32le audio chunk".into(),
                ));
            }
            let (chunks, _) = raw.as_chunks::<4>();
            let mut out = Vec::with_capacity(chunks.len());
            for quad in chunks {
                let sample = f32::from_le_bytes(*quad);
                out.push(if sample.is_finite() {
                    sample.clamp(-1.0, 1.0)
                } else {
                    0.0
                });
            }
            Ok(out)
        }
        other => Err(CopilotError::InvalidInput(format!(
            "unsupported TTS worker audio encoding {other:?}"
        ))),
    }
}

/// Live child handle for the persistent OmniVoice MLX sidecar worker.
struct TtsWorkerProcess {
    child: Child,
    stdin: ChildStdin,
    line_rx: std::sync::mpsc::Receiver<Result<String, String>>,
    ready_info: WorkerReadyInfo,
    next_req_id: u64,
}

impl TtsWorkerProcess {
    fn spawn(
        cfg: &TtsConfig,
        launch_spec: Option<&TtsWorkerLaunchSpec>,
        verify_only: bool,
        cancel_epoch: Option<(&AtomicU64, u64)>,
    ) -> Result<Self, CopilotError> {
        let is_cancelled = || {
            cancel_epoch.is_some_and(|(epoch, expected)| epoch.load(Ordering::Acquire) != expected)
        };
        if is_cancelled() {
            return Err(CopilotError::Cancelled(
                "OmniVoice worker startup cancelled".into(),
            ));
        }

        let spec = launch_spec
            .cloned()
            .unwrap_or_else(|| TtsWorkerLaunchSpec::from_config(cfg));

        let configured_hf_cache = cfg.effective_hf_cache_dir();
        let effective_hf_cache = if launch_spec.is_none() {
            let legacy = default_legacy_hf_hub_cache_dir();
            prepare_tts_hf_cache_dir(&cfg.model, &configured_hf_cache, Some(&legacy)).0
        } else {
            configured_hf_cache
        };

        let mut cmd = Command::new(&spec.program);
        cmd.args(&spec.prefix_args);
        cmd.env(HF_HUB_CACHE_ENV, &effective_hf_cache);

        // Append materialized worker script + CLI args unless a custom test script
        // was already baked into `prefix_args` (signaled by `Some(empty_path)`).
        match &spec.script_path_override {
            Some(p) if p.as_os_str().is_empty() => {
                // Custom test harness owns its own arguments.
                if verify_only {
                    cmd.arg("--verify-only");
                }
            }
            Some(p) => {
                cmd.arg(p);
                append_worker_cli_args(&mut cmd, cfg, verify_only);
            }
            None => {
                let script_path = materialize_worker_script()?;
                cmd.arg(script_path);
                append_worker_cli_args(&mut cmd, cfg, verify_only);
            }
        }

        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt as _;
            cmd.process_group(0);
        }

        let mut child = cmd.spawn().map_err(|err| {
            CopilotError::Tts(format!(
                "failed spawning OmniVoice TTS worker `{}`: {err}",
                spec.program.display()
            ))
        })?;

        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| CopilotError::Tts("OmniVoice worker missing piped stdin".into()))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| CopilotError::Tts("OmniVoice worker missing piped stdout".into()))?;
        let stderr = child.stderr.take();

        // Drain worker stderr onto tracing logs so the pipe never blocks.
        let stderr_tail = Arc::new(Mutex::new(VecDeque::<String>::with_capacity(24)));
        if let Some(stderr_pipe) = stderr {
            let tail_ref = Arc::clone(&stderr_tail);
            let _ = std::thread::Builder::new()
                .name("desktop-copilot-tts-stderr".into())
                .spawn(move || {
                    let reader = BufReader::new(stderr_pipe);
                    for line in reader.lines().map_while(Result::ok) {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        if trimmed.starts_with("[omnivoice-worker]") {
                            tracing::info!(target: "omnivoice_worker", "{trimmed}");
                        } else {
                            tracing::debug!(target: "omnivoice_worker", "{trimmed}");
                        }
                        if let Ok(mut tail) = tail_ref.lock() {
                            if tail.len() >= 24 {
                                tail.pop_front();
                            }
                            tail.push_back(trimmed.to_string());
                        }
                    }
                });
        }

        let (line_tx, line_rx) = std::sync::mpsc::channel::<Result<String, String>>();
        let _ = std::thread::Builder::new()
            .name("desktop-copilot-tts-stdout".into())
            .spawn(move || {
                let mut reader = BufReader::new(stdout);
                let mut line = String::new();
                loop {
                    line.clear();
                    match reader.read_line(&mut line) {
                        Ok(0) => break,
                        Ok(_) => {
                            if line_tx.send(Ok(line.clone())).is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            let _ = line_tx.send(Err(err.to_string()));
                            break;
                        }
                    }
                }
            });

        // Wait for the `ready` handshake message (polling cancellation every 100 ms so
        // mute / unload / HUD shutdown never stalls or orphans the child process group).
        let deadline = Instant::now() + WORKER_STARTUP_TIMEOUT;
        let ready_info = loop {
            if is_cancelled() {
                terminate_child_tree(&mut child);
                return Err(CopilotError::Cancelled(
                    "OmniVoice worker startup cancelled".into(),
                ));
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                terminate_child_tree(&mut child);
                return Err(CopilotError::Tts(
                    "OmniVoice worker timed out waiting for ready handshake".into(),
                ));
            }
            match line_rx.recv_timeout(remaining.min(Duration::from_millis(100))) {
                Ok(Ok(raw)) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    match serde_json::from_str::<WorkerOutbound>(trimmed) {
                        Ok(WorkerOutbound::Ready {
                            model,
                            sample_rate,
                            refs_loaded,
                            mode,
                            load_ms,
                        }) => {
                            break WorkerReadyInfo {
                                model: if model.is_empty() {
                                    cfg.model.clone()
                                } else {
                                    model
                                },
                                sample_rate,
                                refs_loaded,
                                mode: if mode.is_empty() {
                                    "voice_design".to_string()
                                } else {
                                    mode
                                },
                                load_ms,
                            };
                        }
                        Ok(WorkerOutbound::Error { message, .. }) => {
                            terminate_child_tree(&mut child);
                            return Err(CopilotError::Tts(format!(
                                "OmniVoice worker startup error: {message}"
                            )));
                        }
                        Ok(_) => continue,
                        Err(err) => {
                            tracing::debug!(line = %trimmed, error = %err, "ignoring non-protocol line during worker startup");
                        }
                    }
                }
                Ok(Err(err)) => {
                    terminate_child_tree(&mut child);
                    return Err(CopilotError::Tts(format!(
                        "OmniVoice worker stdout read error: {err}"
                    )));
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if let Ok(Some(status)) = child.try_wait() {
                        let tail_msg = format_stderr_tail(&stderr_tail);
                        return Err(CopilotError::Tts(format!(
                            "OmniVoice worker exited early with {status}{tail_msg}"
                        )));
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    let status = child.wait().ok();
                    let tail_msg = format_stderr_tail(&stderr_tail);
                    return Err(CopilotError::Tts(format!(
                        "OmniVoice worker closed stdout before ready (status={status:?}){tail_msg}"
                    )));
                }
            }
        };

        Ok(Self {
            child,
            stdin,
            line_rx,
            ready_info,
            next_req_id: 1,
        })
    }

    fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    fn synthesize_clause(
        &mut self,
        clause: &PreparedClause,
        generation: u64,
        cfg: &TtsConfig,
        current_generation: &AtomicU64,
        should_abort: &dyn Fn() -> bool,
        on_chunk: &mut dyn FnMut(SynthChunkResult) -> Result<(), CopilotError>,
    ) -> Result<(String, usize, u64), CopilotError> {
        let req_id = self.next_req_id;
        self.next_req_id = self.next_req_id.saturating_add(1);

        let req = SynthesizeRequest {
            kind: "synthesize",
            id: req_id,
            generation,
            text: &clause.text,
            language: clause.language.as_code(),
            steps: cfg.steps,
            instruct: &cfg.voice_design_instruct,
        };
        let encoded = serde_json::to_string(&req)
            .map_err(|e| CopilotError::Tts(format!("failed serializing TTS request: {e}")))?;
        writeln!(self.stdin, "{encoded}")
            .and_then(|()| self.stdin.flush())
            .map_err(|e| CopilotError::Tts(format!("failed writing to OmniVoice worker: {e}")))?;

        let deadline = Instant::now() + WORKER_SYNTH_TIMEOUT;
        let mut route_seen = String::new();
        let mut samples_seen = 0usize;

        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(CopilotError::Tts(
                    "OmniVoice worker timed out synthesizing clause".into(),
                ));
            }
            match self
                .line_rx
                .recv_timeout(remaining.min(Duration::from_millis(50)))
            {
                Ok(Ok(raw)) => {
                    let trimmed = raw.trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let msg: WorkerOutbound = match serde_json::from_str(trimmed) {
                        Ok(m) => m,
                        Err(err) => {
                            tracing::debug!(line = %trimmed, error = %err, "ignoring malformed worker line");
                            continue;
                        }
                    };
                    match msg {
                        WorkerOutbound::Audio {
                            id,
                            generation: msg_gen,
                            route,
                            sample_rate,
                            encoding,
                            pcm_b64,
                        } if id == req_id => {
                            // Generation/silence fence: drop stale audio immediately on barge-in or silence_current.
                            if current_generation.load(Ordering::Acquire) != generation
                                || msg_gen != generation
                                || should_abort()
                            {
                                continue;
                            }
                            let pcm = decode_pcm_chunk(&encoding, &pcm_b64)?;
                            if !route.is_empty() {
                                route_seen = route;
                            }
                            samples_seen = samples_seen.saturating_add(pcm.len());
                            on_chunk(SynthChunkResult {
                                samples: pcm,
                                sample_rate,
                            })?;
                        }
                        WorkerOutbound::Done {
                            id,
                            route,
                            total_samples,
                            total_ms,
                        } if id == req_id => {
                            let final_route = if !route.is_empty() {
                                route
                            } else if !route_seen.is_empty() {
                                route_seen
                            } else {
                                "voice_design".to_string()
                            };
                            return Ok((final_route, total_samples.max(samples_seen), total_ms));
                        }
                        WorkerOutbound::Error { id, fatal, message }
                            if id.is_none() || id == Some(req_id) || fatal =>
                        {
                            return Err(CopilotError::Tts(format!(
                                "OmniVoice worker error: {message}"
                            )));
                        }
                        _ => {}
                    }
                }
                Ok(Err(err)) => {
                    return Err(CopilotError::Tts(format!(
                        "OmniVoice worker read error: {err}"
                    )));
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if current_generation.load(Ordering::Acquire) != generation || should_abort() {
                        return Ok((route_seen, samples_seen, 0));
                    }
                    if !self.is_alive() {
                        return Err(CopilotError::Tts(
                            "OmniVoice worker exited unexpectedly during synthesis".into(),
                        ));
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(CopilotError::Tts(
                        "OmniVoice worker closed stdout during synthesis".into(),
                    ));
                }
            }
        }
    }

    fn shutdown(mut self) {
        let _ = writeln!(self.stdin, r#"{{"type":"shutdown"}}"#);
        let _ = self.stdin.flush();
        let deadline = Instant::now() + Duration::from_millis(500);
        while Instant::now() < deadline {
            if matches!(self.child.try_wait(), Ok(Some(_))) {
                return;
            }
            std::thread::sleep(Duration::from_millis(15));
        }
        terminate_child_tree(&mut self.child);
    }
}

impl Drop for TtsWorkerProcess {
    fn drop(&mut self) {
        terminate_child_tree(&mut self.child);
    }
}

fn append_worker_cli_args(cmd: &mut Command, cfg: &TtsConfig, verify_only: bool) {
    cmd.args([
        "--model",
        &cfg.model,
        "--voice-dir",
        &cfg.voice_dir.to_string_lossy(),
        "--steps",
        &cfg.steps.to_string(),
        "--instruct",
        &cfg.voice_design_instruct,
    ]);
    if verify_only {
        cmd.arg("--verify-only");
    }
}

fn format_stderr_tail(tail: &Arc<Mutex<VecDeque<String>>>) -> String {
    let Ok(guard) = tail.lock() else {
        return String::new();
    };
    if guard.is_empty() {
        return String::new();
    }
    let joined: Vec<&str> = guard.iter().map(String::as_str).collect();
    format!(" — stderr: {}", joined.join(" | "))
}

/// Observable runtime status published by [`TtsController::subscribe_status`] so UI
/// surfaces can display `"Loading…"` while the OmniVoice MLX sidecar warms up and surface
/// worker startup or synthesis failures instead of dropping speech silently.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TtsStatus {
    /// True while the OmniVoice MLX sidecar worker is cold-starting (`uv` + model load + ref cache).
    pub loading: bool,
    /// True while one or more spoken clauses are queued or actively being synthesized by the worker.
    ///
    /// Kept separate from [`TtsEchoGuard::is_speaking`] (which tracks live speaker audio strictly
    /// for STT mic gating) so UI stop controls stay active across inter-clause synthesis gaps.
    pub synthesizing: bool,
    /// Monotonic counter incremented on every new error so subscribers can deduplicate toasts.
    pub error_seq: u64,
    /// Most recent worker startup or synthesis error; cleared once the worker is ready or succeeds.
    pub last_error: Option<String>,
}

/// Priority classification of a queued TTS clause for superseding and staleness control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClauseKind {
    /// Pre-tool ack, mid-chain progress, or delayed fallback cue.
    /// Can be dropped if stale (`enqueued_at.elapsed() > ack_max_age`), when the worker is
    /// not yet loaded, or when superseded by newer progress or final answer speech.
    Ephemeral {
        ack_epoch: u64,
        enqueued_at: Instant,
    },
    /// Final answer speech; never dropped except by user barge-in (`generation`).
    Final,
}

/// Per-turn TTS latency and clause throughput telemetry snapshot for `desktop::voice_timing`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TtsTurnMetricsSnapshot {
    /// Elapsed milliseconds from turn submit to first non-empty PCM chunk enqueued to
    /// [`AudioOutputSink`], or `None` if no non-empty audio chunk has been enqueued yet.
    pub first_audio_ms: Option<u64>,
    /// Whether the OmniVoice worker was actively loading (`TtsStatus::loading`) when this
    /// turn was submitted.
    pub tts_loading_at_submit: bool,
    /// Total spoken clauses accepted into the TTS coordinator queue for this turn.
    pub tts_clauses_enqueued: u64,
    /// Total spoken clauses for this turn that completed synthesis with at least one
    /// non-empty PCM chunk enqueued to [`AudioOutputSink`].
    pub tts_clauses_synthesized: u64,
}

#[derive(Debug)]
struct TtsTurnMetrics {
    submit_started: Instant,
    tts_loading_at_submit: bool,
    first_audio_ms: AtomicU64,
    clauses_enqueued: AtomicU64,
    clauses_synthesized: AtomicU64,
}

impl TtsTurnMetrics {
    fn new(submit_started: Instant, tts_loading_at_submit: bool) -> Self {
        Self {
            submit_started,
            tts_loading_at_submit,
            first_audio_ms: AtomicU64::new(u64::MAX),
            clauses_enqueued: AtomicU64::new(0),
            clauses_synthesized: AtomicU64::new(0),
        }
    }

    fn record_clause_enqueued(&self) {
        self.clauses_enqueued.fetch_add(1, Ordering::AcqRel);
    }

    fn record_first_audio(&self) -> Option<u64> {
        let elapsed_ms = u64::try_from(self.submit_started.elapsed().as_millis())
            .unwrap_or(u64::MAX - 1)
            .min(u64::MAX - 1);
        self.first_audio_ms
            .compare_exchange(u64::MAX, elapsed_ms, Ordering::AcqRel, Ordering::Acquire)
            .ok()
            .map(|_| elapsed_ms)
    }

    fn record_clause_synthesized(&self) {
        self.clauses_synthesized.fetch_add(1, Ordering::AcqRel);
    }

    fn snapshot(&self) -> TtsTurnMetricsSnapshot {
        let first_audio_ms = match self.first_audio_ms.load(Ordering::Acquire) {
            u64::MAX => None,
            ms => Some(ms),
        };
        TtsTurnMetricsSnapshot {
            first_audio_ms,
            tts_loading_at_submit: self.tts_loading_at_submit,
            tts_clauses_enqueued: self.clauses_enqueued.load(Ordering::Acquire),
            tts_clauses_synthesized: self.clauses_synthesized.load(Ordering::Acquire),
        }
    }
}

#[derive(Debug, Clone)]
struct QueuedClause {
    seq: u64,
    clause: PreparedClause,
    generation: u64,
    kind: ClauseKind,
    turn_metrics: Option<Arc<TtsTurnMetrics>>,
}

enum ControllerMsg {
    Prewarm,
    SpeakClause(QueuedClause),
    DemotePendingToEphemeral {
        generation: u64,
        seqs: Vec<u64>,
        ack_epoch: u64,
        enqueued_at: Instant,
    },
    CancelEphemeral {
        generation: u64,
        min_ack_epoch: u64,
        superseded_seqs: Vec<u64>,
    },
    CancelPending,
    CancelPendingBefore {
        min_seq: u64,
    },
    PlaybackPausedChanged,
    UpdateConfig(TtsConfig),
    UnloadWorker,
    Shutdown(oneshot::Sender<()>),
}

/// Retention bound for stale entries in [`EphemeralSeqOverrides`] in case a demote/supersede
/// arrives after the clause has already finished synthesizing.
const EPHEMERAL_OVERRIDE_RETENTION: Duration = Duration::from_secs(60);

/// Exact per-sequence ephemeral overrides for clauses that started streaming before
/// `on_tool_boundary()` classified their segment as a pre-tool ack. Keeps earlier
/// `ClauseKind::Final` clauses strictly untouched.
#[derive(Debug, Default)]
struct EphemeralSeqOverrides {
    demoted: Vec<(u64, u64, Instant)>,
    superseded: Vec<(u64, Instant)>,
}

impl EphemeralSeqOverrides {
    fn expire_stale(&mut self, now: Instant) {
        self.demoted
            .retain(|(_, _, ts)| now.saturating_duration_since(*ts) < EPHEMERAL_OVERRIDE_RETENTION);
        self.superseded
            .retain(|(_, ts)| now.saturating_duration_since(*ts) < EPHEMERAL_OVERRIDE_RETENTION);
    }

    fn record_demoted(&mut self, seqs: &[u64], ack_epoch: u64, enqueued_at: Instant) {
        self.expire_stale(enqueued_at);
        for &seq in seqs {
            if let Some(existing) = self.demoted.iter_mut().find(|(s, _, _)| *s == seq) {
                existing.1 = ack_epoch;
                existing.2 = enqueued_at;
            } else {
                self.demoted.push((seq, ack_epoch, enqueued_at));
            }
        }
    }

    fn record_superseded(&mut self, seqs: &[u64]) {
        let now = Instant::now();
        self.expire_stale(now);
        for &seq in seqs {
            if let Some(existing) = self.superseded.iter_mut().find(|(s, _)| *s == seq) {
                existing.1 = now;
            } else {
                self.superseded.push((seq, now));
            }
        }
    }

    fn should_drop(&self, seq: u64, current_ack_epoch: u64, max_ack_age: Duration) -> bool {
        if self.superseded.iter().any(|(s, _)| *s == seq) {
            return true;
        }
        if let Some((_, expected_epoch, enqueued_at)) =
            self.demoted.iter().find(|(s, _, _)| *s == seq)
        {
            return current_ack_epoch != *expected_epoch || enqueued_at.elapsed() > max_ack_age;
        }
        false
    }

    fn is_demoted(&self, seq: u64) -> bool {
        self.demoted.iter().any(|(s, _, _)| *s == seq)
    }

    fn prune_seq(&mut self, seq: u64) -> bool {
        self.demoted.retain(|(s, _, _)| *s != seq);
        self.superseded.retain(|(s, _)| *s != seq);
        self.is_empty()
    }

    fn prune_seqs(&mut self, seqs: &[u64]) -> bool {
        if !seqs.is_empty() {
            self.demoted.retain(|(s, _, _)| !seqs.contains(s));
            self.superseded.retain(|(s, _)| !seqs.contains(s));
        }
        self.is_empty()
    }

    fn is_empty(&self) -> bool {
        self.demoted.is_empty() && self.superseded.is_empty()
    }

    fn clear(&mut self) {
        self.demoted.clear();
        self.superseded.clear();
    }
}

struct PruneSeqOnDrop<'a> {
    seq: u64,
    armed: bool,
    has_overrides: &'a AtomicBool,
    overrides: &'a Mutex<EphemeralSeqOverrides>,
}

impl PruneSeqOnDrop<'_> {
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for PruneSeqOnDrop<'_> {
    fn drop(&mut self) {
        if self.armed
            && self.has_overrides.load(Ordering::Acquire)
            && let Ok(mut guard) = self.overrides.lock()
            && guard.prune_seq(self.seq)
        {
            self.has_overrides.store(false, Ordering::Release);
        }
    }
}

#[derive(Debug, Default)]
struct TurnAckState {
    last_ack_at: Option<Instant>,
    last_ack_normalized: Option<String>,
    /// Exact `clause_seq`s streamed by `push_delta`/`flush` in the current unclassified
    /// segment (cleared whenever display text or post-tool final speech confirms the segment
    /// is final, so earlier `Final` clauses are never demoted or superseded).
    unclassified_segment_seqs: Vec<u64>,
    /// Exact `clause_seq`s previously demoted by `mark_streamed_ack` in this turn.
    demoted_streamed_seqs: Vec<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ControlOutcome {
    Continue,
    Prewarm,
    Shutdown,
}

/// Streaming turn handle returned by [`TtsController::begin_turn`].
///
/// Tap `AgyStreamSession` `StreamTurnEvent::TextDelta(delta)` events directly into
/// [`Self::push_delta`] so clause 1 synthesizes and plays while Gemini generates
/// clause 2. Call [`Self::finish`] on turn completion to flush the final clause.
pub struct TtsTurnStream {
    controller: Arc<TtsController>,
    generation: u64,
    splitter: Mutex<ClauseSplitter>,
    ack_state: Mutex<TurnAckState>,
    metrics: Arc<TtsTurnMetrics>,
    fed_any_delta: AtomicBool,
    finished: AtomicBool,
}

impl TtsTurnStream {
    /// Read the current per-turn TTS latency and clause throughput telemetry snapshot.
    #[must_use]
    pub fn metrics_snapshot(&self) -> TtsTurnMetricsSnapshot {
        self.metrics.snapshot()
    }

    /// Feed an incremental `text_delta` chunk from `AgyStreamSession`.
    ///
    /// No-ops immediately if TTS is currently muted or if a barge-in has
    /// invalidated this turn's generation.
    pub fn push_delta(&self, delta: &str) {
        if delta.is_empty()
            || self.finished.load(Ordering::Acquire)
            || !self.controller.is_enabled()
            || self.controller.current_generation() != self.generation
        {
            return;
        }
        self.fed_any_delta.store(true, Ordering::Release);
        let clauses = match self.splitter.lock() {
            Ok(mut s) => s.push_delta(delta),
            Err(_) => return,
        };
        for clause in clauses {
            if let Some(seq) = self.controller.enqueue_clause(
                clause,
                self.generation,
                ClauseKind::Final,
                Some(Arc::clone(&self.metrics)),
            ) && let Ok(mut st) = self.ack_state.lock()
            {
                st.unclassified_segment_seqs.push(seq);
            }
        }
    }

    /// Flush any currently buffered trailing spoken clause immediately without closing
    /// the turn stream (used when an explicit `</spoken>` tag closes while display text
    /// continues streaming or before a tool call).
    pub fn flush(&self) {
        if self.finished.load(Ordering::Acquire)
            || !self.controller.is_enabled()
            || self.controller.current_generation() != self.generation
        {
            return;
        }
        let clauses = match self.splitter.lock() {
            Ok(mut s) => s.finish(),
            Err(_) => return,
        };
        for clause in clauses {
            if let Some(seq) = self.controller.enqueue_clause(
                clause,
                self.generation,
                ClauseKind::Final,
                Some(Arc::clone(&self.metrics)),
            ) && let Ok(mut st) = self.ack_state.lock()
            {
                st.unclassified_segment_seqs.push(seq);
            }
        }
    }

    /// Mark any clauses already streamed in the current segment as committed `Final` speech
    /// (called when display text arrives so earlier `Final` clauses can never be demoted or
    /// superseded by a later tool boundary or approval cue).
    pub fn commit_final_segment(&self) {
        if let Ok(mut st) = self.ack_state.lock() {
            st.unclassified_segment_seqs.clear();
        }
    }

    /// Enqueue a bounded ephemeral acknowledgement or delayed fallback cue.
    ///
    /// Enforces `is_worker_loaded()`, `DEFAULT_TTS_MAX_ACK_CHARS`, `progress_cooldown_secs`,
    /// and normalized text deduplication, and supersedes any previously queued ephemeral ack
    /// so at most one ephemeral utterance is pending at a time. Returns `true` if queued.
    pub fn push_ephemeral_ack(&self, text: &str) -> bool {
        self.push_ephemeral_ack_inner(text, false)
    }

    /// Enqueue a high-priority ephemeral cue (such as a permission approval prompt) that
    /// supersedes any prior ephemeral ack and bypasses `progress_cooldown_secs`, while still
    /// skipping when the worker is cold or the turn has been barged-in/finished.
    pub fn push_ephemeral_ack_priority(&self, text: &str) -> bool {
        self.push_ephemeral_ack_inner(text, true)
    }

    fn push_ephemeral_ack_inner(&self, text: &str, bypass_cooldown: bool) -> bool {
        if text.trim().is_empty()
            || self.finished.load(Ordering::Acquire)
            || !self.controller.is_enabled()
            || self.controller.current_generation() != self.generation
            || !self.controller.is_worker_loaded()
        {
            return false;
        }
        let cfg = self.controller.config_snapshot();
        let bounded = truncate_ack_chars(text, DEFAULT_TTS_MAX_ACK_CHARS);
        let Some(clause) = prepare_spoken_clause(&bounded, cfg.normalize_digits) else {
            return false;
        };
        let norm = normalize_ack_key(&clause.raw_spoken);
        if norm.is_empty() {
            return false;
        }

        let now = Instant::now();
        let cooldown = cfg.progress_cooldown_duration();
        let (ack_epoch, prev_demoted_seqs) = {
            let Ok(mut st) = self.ack_state.lock() else {
                return false;
            };
            if !bypass_cooldown {
                if st
                    .last_ack_at
                    .is_some_and(|last| !cooldown.is_zero() && now.duration_since(last) < cooldown)
                {
                    return false;
                }
                if st.last_ack_normalized.as_deref() == Some(norm.as_str()) {
                    return false;
                }
            }
            let epoch = self.controller.advance_ack_epoch();
            let prev_seqs = std::mem::take(&mut st.demoted_streamed_seqs);
            (epoch, prev_seqs)
        };

        if !prev_demoted_seqs.is_empty() {
            self.controller.record_superseded_seqs(&prev_demoted_seqs);
        }
        let _ = self.controller.cmd_tx.send(ControllerMsg::CancelEphemeral {
            generation: self.generation,
            min_ack_epoch: ack_epoch,
            superseded_seqs: prev_demoted_seqs,
        });

        let Some(_seq) = self.controller.enqueue_clause(
            clause,
            self.generation,
            ClauseKind::Ephemeral {
                ack_epoch,
                enqueued_at: now,
            },
            Some(Arc::clone(&self.metrics)),
        ) else {
            return false;
        };

        if let Ok(mut st) = self.ack_state.lock() {
            st.last_ack_at = Some(now);
            st.last_ack_normalized = Some(norm);
        }
        true
    }

    /// Classify clauses streamed immediately prior to a tool boundary as ephemeral acks.
    ///
    /// Enforces cold-worker skip, `progress_cooldown_secs`, and deduplication against earlier
    /// acks in this turn: if cold, throttled, or duplicate, supersedes only those segment
    /// clauses immediately and returns `false`; otherwise demotes them to `ClauseKind::Ephemeral`
    /// so a fast tool completion or staleness TTL can drop them without affecting any `Final`
    /// speech.
    pub fn mark_streamed_ack(&self, ack_text: &str) -> bool {
        if self.finished.load(Ordering::Acquire)
            || !self.controller.is_enabled()
            || self.controller.current_generation() != self.generation
        {
            return false;
        }
        let cfg = self.controller.config_snapshot();
        let norm = normalize_ack_key(ack_text);
        let now = Instant::now();
        let cooldown = cfg.progress_cooldown_duration();
        let worker_loaded = self.controller.is_worker_loaded();

        let (drop_now, segment_seqs, ack_epoch) = {
            let Ok(mut st) = self.ack_state.lock() else {
                return false;
            };
            let segment_seqs = std::mem::take(&mut st.unclassified_segment_seqs);
            // If nothing speakable was actually enqueued in this segment (e.g. punctuation/URL
            // stripped to empty), do not record cooldown/dedup state or report an accepted ack.
            if segment_seqs.is_empty() {
                return false;
            }
            let is_throttled = !worker_loaded
                || st
                    .last_ack_at
                    .is_some_and(|last| !cooldown.is_zero() && now.duration_since(last) < cooldown)
                || (!norm.is_empty() && st.last_ack_normalized.as_deref() == Some(norm.as_str()));
            if is_throttled {
                // Reject only this segment without advancing `ack_epoch` so unrelated earlier
                // ephemeral cues (such as an active fallback or approval cue) stay intact.
                (true, segment_seqs, 0)
            } else {
                st.last_ack_at = Some(now);
                if !norm.is_empty() {
                    st.last_ack_normalized = Some(norm);
                }
                st.demoted_streamed_seqs.extend_from_slice(&segment_seqs);
                (false, segment_seqs, self.controller.advance_ack_epoch())
            }
        };

        if drop_now {
            self.controller.record_superseded_seqs(&segment_seqs);
            let _ = self.controller.cmd_tx.send(ControllerMsg::CancelEphemeral {
                generation: self.generation,
                min_ack_epoch: 0,
                superseded_seqs: segment_seqs,
            });
            return false;
        }

        self.controller
            .record_demoted_seqs(&segment_seqs, ack_epoch, now);
        let _ = self
            .controller
            .cmd_tx
            .send(ControllerMsg::DemotePendingToEphemeral {
                generation: self.generation,
                seqs: segment_seqs,
                ack_epoch,
                enqueued_at: now,
            });
        true
    }

    /// Discard any clauses streamed in the current unclassified pre-tool segment without
    /// touching `ack_epoch`, cooldown/dedup state, or unrelated earlier ephemeral/final cues.
    ///
    /// Used in `FallbackOnly` / `Off` modes when the model emits a stray pre-tool `<spoken>`
    /// segment so the deterministic fallback timer can still fire normally.
    pub fn discard_unclassified_segment(&self) {
        let segment_seqs = self
            .ack_state
            .lock()
            .map(|mut st| std::mem::take(&mut st.unclassified_segment_seqs))
            .unwrap_or_default();
        if segment_seqs.is_empty() {
            return;
        }
        self.controller.record_superseded_seqs(&segment_seqs);
        let _ = self.controller.cmd_tx.send(ControllerMsg::CancelEphemeral {
            generation: self.generation,
            min_ack_epoch: 0,
            superseded_seqs: segment_seqs,
        });
    }

    /// True if at least one ephemeral ack (streamed or fallback/priority) has been accepted
    /// in this turn.
    #[must_use]
    pub fn has_accepted_ack(&self) -> bool {
        self.ack_state
            .lock()
            .map(|st| st.last_ack_at.is_some())
            .unwrap_or(false)
    }

    /// Supersede any queued or in-flight ephemeral acknowledgement clauses for this turn
    /// without advancing `generation`, flushing already-audible speaker audio, or dropping
    /// any `ClauseKind::Final` speech.
    pub fn supersede_ephemeral(&self) {
        let new_epoch = self.controller.advance_ack_epoch();
        let superseded_seqs = self
            .ack_state
            .lock()
            .map(|mut st| {
                st.unclassified_segment_seqs.clear();
                std::mem::take(&mut st.demoted_streamed_seqs)
            })
            .unwrap_or_default();
        if !superseded_seqs.is_empty() {
            self.controller.record_superseded_seqs(&superseded_seqs);
        }
        let _ = self.controller.cmd_tx.send(ControllerMsg::CancelEphemeral {
            generation: self.generation,
            min_ack_epoch: new_epoch,
            superseded_seqs,
        });
    }

    /// Flush any remaining trailing text at turn completion.
    ///
    /// If `fallback_full_reply` is provided and no streaming deltas were fed
    /// (for instance, a non-streamed reply), feeds it through the clause splitter.
    pub fn finish(&self, fallback_full_reply: Option<&str>) {
        if self.finished.swap(true, Ordering::AcqRel) {
            return;
        }
        if !self.controller.is_enabled() || self.controller.current_generation() != self.generation
        {
            return;
        }
        let mut clauses = Vec::new();
        if let Ok(mut s) = self.splitter.lock() {
            if !self.fed_any_delta.load(Ordering::Acquire)
                && let Some(reply) = fallback_full_reply
                && !reply.trim().is_empty()
            {
                clauses.extend(s.push_delta(reply));
            }
            clauses.extend(s.finish());
        }
        for clause in clauses {
            let _ = self.controller.enqueue_clause(
                clause,
                self.generation,
                ClauseKind::Final,
                Some(Arc::clone(&self.metrics)),
            );
        }
    }

    /// Cancel this turn stream without flushing trailing text.
    pub fn cancel(&self) {
        self.finished.store(true, Ordering::Release);
        if let Ok(mut s) = self.splitter.lock() {
            s.reset();
        }
    }
}

/// Pure-Rust controller owning lazy OmniVoice worker lifecycle, idle RAM unload,
/// clause queue, [`TtsEchoGuard`], and instant `< 20 ms` barge-in.
pub struct TtsController {
    config: RwLock<TtsConfig>,
    enabled: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
    min_playable_seq: Arc<AtomicU64>,
    playback_paused: Arc<AtomicBool>,
    ack_epoch: Arc<AtomicU64>,
    next_clause_seq: AtomicU64,
    has_ephemeral_overrides: Arc<AtomicBool>,
    ephemeral_overrides: Arc<Mutex<EphemeralSeqOverrides>>,
    spawn_epoch: Arc<AtomicU64>,
    echo_guard: Arc<TtsEchoGuard>,
    audio_sink: Arc<dyn AudioOutputSink>,
    worker_loaded: Arc<AtomicBool>,
    status_tx: watch::Sender<TtsStatus>,
    cmd_tx: mpsc::UnboundedSender<ControllerMsg>,
    coordinator_started: AtomicBool,
    coordinator_handle: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl std::fmt::Debug for TtsController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let status = self.status_tx.borrow().clone();
        f.debug_struct("TtsController")
            .field("enabled", &self.enabled.load(Ordering::Relaxed))
            .field("generation", &self.generation.load(Ordering::Relaxed))
            .field(
                "playback_paused",
                &self.playback_paused.load(Ordering::Relaxed),
            )
            .field("worker_loaded", &self.worker_loaded.load(Ordering::Relaxed))
            .field("loading", &status.loading)
            .field("synthesizing", &status.synthesizing)
            .field("speaking", &self.echo_guard.is_speaking())
            .finish()
    }
}

impl TtsController {
    /// Create a lazy `TtsController` using the platform's default audio output sink
    /// (`CpalAudioSink` on macOS, `NullAudioSink` on Linux).
    ///
    /// Performs **zero** process spawning or MLX loading until [`Self::prewarm`] is called
    /// or the first spoken clause arrives.
    #[must_use]
    pub fn new(config: TtsConfig) -> Arc<Self> {
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let audio_sink = default_audio_sink(Arc::clone(&echo_guard));
        Self::with_sink_and_launcher(config, echo_guard, audio_sink, None)
    }

    /// Construct a `TtsController` with an injectable [`AudioOutputSink`] and optional
    /// custom worker launch spec (used for deterministic unit/integration tests and
    /// `--no-audio` / `--out-wav` CLI runs).
    #[must_use]
    pub fn with_sink_and_launcher(
        config: TtsConfig,
        echo_guard: Arc<TtsEchoGuard>,
        audio_sink: Arc<dyn AudioOutputSink>,
        launch_spec: Option<TtsWorkerLaunchSpec>,
    ) -> Arc<Self> {
        let enabled = Arc::new(AtomicBool::new(config.enabled));
        let generation = Arc::new(AtomicU64::new(1));
        let min_playable_seq = Arc::new(AtomicU64::new(0));
        let playback_paused = Arc::new(AtomicBool::new(false));
        let ack_epoch = Arc::new(AtomicU64::new(1));
        let has_ephemeral_overrides = Arc::new(AtomicBool::new(false));
        let ephemeral_overrides = Arc::new(Mutex::new(EphemeralSeqOverrides::default()));
        let spawn_epoch = Arc::new(AtomicU64::new(1));
        let worker_loaded = Arc::new(AtomicBool::new(false));
        let (status_tx, _status_rx) = watch::channel(TtsStatus::default());
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();

        // Surface asynchronous audio-output failures (e.g., missing CoreAudio output device
        // or stream invalidation) through `TtsStatus` instead of silently dropping speech.
        let status_for_sink = status_tx.clone();
        audio_sink.set_error_callback(Arc::new(move |msg| {
            status_for_sink.send_modify(|s| {
                s.error_seq = s.error_seq.saturating_add(1);
                s.last_error = Some(msg);
            });
        }));

        let controller = Arc::new(Self {
            config: RwLock::new(config.clone()),
            enabled: Arc::clone(&enabled),
            generation: Arc::clone(&generation),
            min_playable_seq: Arc::clone(&min_playable_seq),
            playback_paused: Arc::clone(&playback_paused),
            ack_epoch: Arc::clone(&ack_epoch),
            next_clause_seq: AtomicU64::new(1),
            has_ephemeral_overrides: Arc::clone(&has_ephemeral_overrides),
            ephemeral_overrides: Arc::clone(&ephemeral_overrides),
            spawn_epoch: Arc::clone(&spawn_epoch),
            echo_guard: Arc::clone(&echo_guard),
            audio_sink: Arc::clone(&audio_sink),
            worker_loaded: Arc::clone(&worker_loaded),
            status_tx: status_tx.clone(),
            cmd_tx,
            coordinator_started: AtomicBool::new(false),
            coordinator_handle: Mutex::new(None),
        });

        // Spawn coordinator on the active Tokio runtime if inside one; if constructed
        // outside Tokio, callers can still use synchronous helpers or run inside Tokio.
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let join = handle.spawn(run_tts_coordinator(
                config,
                cmd_rx,
                enabled,
                generation,
                min_playable_seq,
                playback_paused,
                ack_epoch,
                has_ephemeral_overrides,
                ephemeral_overrides,
                spawn_epoch,
                audio_sink,
                worker_loaded,
                status_tx,
                launch_spec,
            ));
            controller
                .coordinator_started
                .store(true, Ordering::Release);
            if let Ok(mut guard) = controller.coordinator_handle.lock() {
                *guard = Some(join);
            }
        }

        controller
    }

    /// Return the shared [`TtsEchoGuard`] so STT mic capture can automatically
    /// pause/gate whenever TTS audio is playing.
    #[must_use]
    pub fn echo_guard(&self) -> Arc<TtsEchoGuard> {
        Arc::clone(&self.echo_guard)
    }

    /// Subscribe to runtime worker loading and error state transitions.
    #[must_use]
    pub fn subscribe_status(&self) -> watch::Receiver<TtsStatus> {
        self.status_tx.subscribe()
    }

    /// True while the OmniVoice MLX sidecar worker is cold-starting.
    #[must_use]
    pub fn is_loading(&self) -> bool {
        self.status_tx.borrow().loading
    }

    /// True while spoken clauses are queued or actively synthesizing in the OmniVoice worker.
    #[must_use]
    pub fn is_synthesizing(&self) -> bool {
        self.status_tx.borrow().synthesizing
    }

    /// True while TTS is enabled and either actively playing audio or synthesizing queued clauses.
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.is_enabled() && (self.echo_guard.is_speaking() || self.is_synthesizing())
    }

    /// True if TTS talk-back is currently enabled (unmuted).
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::Acquire)
    }

    /// True if the OmniVoice MLX sidecar worker process is currently loaded in RAM.
    #[must_use]
    pub fn is_worker_loaded(&self) -> bool {
        self.worker_loaded.load(Ordering::Acquire)
    }

    /// Request non-blocking background pre-warming of the OmniVoice MLX worker so the first
    /// spoken reply does not stall waiting on `uv`, model loading, and reference caching.
    ///
    /// No-ops immediately when TTS is muted. Always routes through the coordinator when
    /// enabled so a queued `UpdateConfig` worker recycle or crashed idle worker is checked
    /// and respawned cleanly. The pre-warmed worker still honors `idle_unload_secs` and
    /// returns RSS to 0 MB if unused.
    pub fn prewarm(&self) {
        if !self.is_enabled() {
            return;
        }
        let _ = self.cmd_tx.send(ControllerMsg::Prewarm);
    }

    /// Current monotonic barge-in generation counter.
    #[must_use]
    pub fn current_generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    fn config_snapshot(&self) -> TtsConfig {
        self.config.read().map(|c| c.clone()).unwrap_or_default()
    }

    fn advance_ack_epoch(&self) -> u64 {
        self.ack_epoch.fetch_add(1, Ordering::SeqCst) + 1
    }

    fn record_demoted_seqs(&self, seqs: &[u64], ack_epoch: u64, enqueued_at: Instant) {
        if seqs.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.ephemeral_overrides.lock() {
            guard.record_demoted(seqs, ack_epoch, enqueued_at);
            self.has_ephemeral_overrides.store(true, Ordering::Release);
        }
    }

    fn record_superseded_seqs(&self, seqs: &[u64]) {
        if seqs.is_empty() {
            return;
        }
        if let Ok(mut guard) = self.ephemeral_overrides.lock() {
            guard.record_superseded(seqs);
            self.has_ephemeral_overrides.store(true, Ordering::Release);
        }
    }

    /// Supersede any queued or in-flight ephemeral clauses (e.g. an approval cue once
    /// Allow/Deny resolves) without touching `generation` or flushing audible audio.
    pub fn supersede_ephemeral(&self) {
        let new_epoch = self.advance_ack_epoch();
        let _ = self.cmd_tx.send(ControllerMsg::CancelEphemeral {
            generation: self.current_generation(),
            min_ack_epoch: new_epoch,
            superseded_seqs: Vec::new(),
        });
    }

    /// Toggle Speak / Mute state. Muting immediately triggers [`Self::barge_in`] and aborts
    /// any in-flight cold worker startup.
    pub fn set_enabled(&self, enabled: bool) {
        self.enabled.store(enabled, Ordering::Release);
        if let Ok(mut cfg) = self.config.write() {
            cfg.enabled = enabled;
        }
        if !enabled {
            self.spawn_epoch.fetch_add(1, Ordering::AcqRel);
            self.barge_in();
        }
    }

    /// Apply updated [`TtsConfig`] (e.g. after soft-reloading `copilot.toml`).
    pub fn update_config(&self, config: TtsConfig) {
        let enabled = config.enabled;
        self.enabled.store(enabled, Ordering::Release);
        if let Ok(mut cfg) = self.config.write() {
            *cfg = config.clone();
        }
        if !enabled {
            self.spawn_epoch.fetch_add(1, Ordering::AcqRel);
            self.barge_in();
        }
        let _ = self.cmd_tx.send(ControllerMsg::UpdateConfig(config));
    }

    /// Begin a new streaming TTS turn bound to the current generation.
    #[must_use]
    pub fn begin_turn(self: &Arc<Self>) -> TtsTurnStream {
        self.begin_turn_at(Instant::now())
    }

    /// Begin a new streaming TTS turn anchored to an explicit turn-submit [`Instant`] so
    /// `first_audio_ms` matches `first_spoken_ms` and `turn_total_ms` in `desktop::voice_timing`.
    #[must_use]
    pub fn begin_turn_at(self: &Arc<Self>, submit_started: Instant) -> TtsTurnStream {
        let cfg = self.config.read().map(|c| c.clone()).unwrap_or_default();
        let split_cfg = ClauseSplitConfig {
            min_clause_chars: cfg.min_clause_chars,
            normalize_digits: cfg.normalize_digits,
            ..ClauseSplitConfig::default()
        };
        let loading_at_submit = self.is_loading();
        TtsTurnStream {
            controller: Arc::clone(self),
            generation: self.current_generation(),
            splitter: Mutex::new(ClauseSplitter::new(split_cfg)),
            ack_state: Mutex::new(TurnAckState::default()),
            metrics: Arc::new(TtsTurnMetrics::new(submit_started, loading_at_submit)),
            fed_any_delta: AtomicBool::new(false),
            finished: AtomicBool::new(false),
        }
    }

    /// Instant barge-in (`< 20 ms`, typically `< 1 ms`):
    /// 1. Advances the generation fence so any in-flight worker audio chunk and future
    ///    clauses from earlier turns are discarded.
    /// 2. Immediately flushes the CoreAudio / playback ring and resets [`TtsEchoGuard`].
    /// 3. Clears all queued clauses in the background coordinator.
    pub fn barge_in(&self) {
        self.generation.fetch_add(1, Ordering::SeqCst);
        let cutoff = self.next_clause_seq.load(Ordering::Acquire);
        self.min_playable_seq.fetch_max(cutoff, Ordering::SeqCst);
        self.ack_epoch.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut guard) = self.ephemeral_overrides.lock() {
            guard.clear();
            self.has_ephemeral_overrides.store(false, Ordering::Release);
        }
        self.audio_sink.flush_immediately();
        // Serialized through `status_tx`'s internal lock with `enqueue_clause` and
        // `run_tts_coordinator`, which re-check `generation` inside `send_if_modified`.
        self.status_tx.send_if_modified(|s| {
            if s.synthesizing {
                s.synthesizing = false;
                true
            } else {
                false
            }
        });
        let _ = self.cmd_tx.send(ControllerMsg::CancelPending);
    }

    /// Immediately silence currently playing and already-queued TTS audio (`< 1 ms`)
    /// **without** advancing `generation`.
    ///
    /// Unlike [`Self::barge_in`], an in-flight Copilot turn's [`TtsTurnStream`] remains valid
    /// so its subsequent `<spoken>` reply clauses are accepted (and deferred while playback is
    /// paused, e.g. during standalone dictation or a cancelled voice input).
    pub fn silence_current(&self) {
        let cutoff = self.next_clause_seq.load(Ordering::Acquire);
        self.min_playable_seq.fetch_max(cutoff, Ordering::SeqCst);
        self.ack_epoch.fetch_add(1, Ordering::SeqCst);
        if let Ok(mut guard) = self.ephemeral_overrides.lock() {
            guard.clear();
            self.has_ephemeral_overrides.store(false, Ordering::Release);
        }
        self.audio_sink.flush_immediately();
        self.status_tx.send_if_modified(|s| {
            if s.synthesizing {
                s.synthesizing = false;
                true
            } else {
                false
            }
        });
        let _ = self
            .cmd_tx
            .send(ControllerMsg::CancelPendingBefore { min_seq: cutoff });
    }

    /// Pause or resume TTS synthesis/playback deferral (e.g. while local STT / standalone
    /// dictation holds the microphone open).
    ///
    /// While paused, incoming `Final` clauses remain queued without touching [`AudioOutputSink`]
    /// or [`TtsEchoGuard`], so microphone capture is never muted; unpausing immediately drains
    /// and plays any deferred clauses. Background [`Self::prewarm`] still proceeds while paused.
    pub fn set_playback_paused(&self, paused: bool) {
        let prev = self.playback_paused.swap(paused, Ordering::SeqCst);
        if prev != paused {
            if paused {
                self.status_tx.send_if_modified(|s| {
                    if s.synthesizing {
                        s.synthesizing = false;
                        true
                    } else {
                        false
                    }
                });
            }
            let _ = self.cmd_tx.send(ControllerMsg::PlaybackPausedChanged);
        }
    }

    /// True while TTS playback is currently paused/deferred (e.g. during active dictation).
    #[must_use]
    pub fn is_playback_paused(&self) -> bool {
        self.playback_paused.load(Ordering::Acquire)
    }

    /// Request immediate unload of the OmniVoice MLX worker (reclaiming RSS to 0 MB) and abort
    /// any in-flight cold worker startup.
    pub fn unload_worker(&self) {
        self.spawn_epoch.fetch_add(1, Ordering::AcqRel);
        let _ = self.cmd_tx.send(ControllerMsg::UnloadWorker);
    }

    /// Gracefully shut down the OmniVoice MLX worker and audio playback sink.
    pub async fn shutdown(&self) {
        self.spawn_epoch.fetch_add(1, Ordering::AcqRel);
        self.barge_in();
        if self.coordinator_started.load(Ordering::Acquire) {
            let (tx, rx) = oneshot::channel();
            if self.cmd_tx.send(ControllerMsg::Shutdown(tx)).is_ok() {
                let _ = tokio::time::timeout(Duration::from_secs(3), rx).await;
            }
            let handle = self
                .coordinator_handle
                .lock()
                .ok()
                .and_then(|mut g| g.take());
            if let Some(h) = handle {
                let _ = tokio::time::timeout(Duration::from_secs(2), h).await;
            }
        }
        self.audio_sink.shutdown();
    }

    fn enqueue_clause(
        &self,
        clause: PreparedClause,
        generation: u64,
        kind: ClauseKind,
        turn_metrics: Option<Arc<TtsTurnMetrics>>,
    ) -> Option<u64> {
        if !self.is_enabled() || self.current_generation() != generation {
            return None;
        }
        let mut accepted = false;
        let paused = self.playback_paused.load(Ordering::Acquire);
        self.status_tx.send_if_modified(|s| {
            if !self.is_enabled() || self.generation.load(Ordering::SeqCst) != generation {
                return false;
            }
            accepted = true;
            // Keep `synthesizing = false` while the worker is cold-loading so the HUD pill
            // stays on `"Loading…"` instead of flipping to `"■ Stop"` during dead silence.
            if !paused && !s.loading && !s.synthesizing {
                s.synthesizing = true;
                true
            } else {
                false
            }
        });
        if !accepted {
            return None;
        }
        if let Some(ref metrics) = turn_metrics {
            metrics.record_clause_enqueued();
        }
        let seq = self.next_clause_seq.fetch_add(1, Ordering::SeqCst);
        let _ = self.cmd_tx.send(ControllerMsg::SpeakClause(QueuedClause {
            seq,
            clause,
            generation,
            kind,
            turn_metrics,
        }));
        Some(seq)
    }
}

fn truncate_ack_chars(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max_chars {
        return trimmed.to_string();
    }
    let mut byte_end = trimmed.len();
    for (idx, (byte_idx, _)) in trimmed.char_indices().enumerate() {
        if idx == max_chars {
            byte_end = byte_idx;
            break;
        }
    }
    let window = &trimmed[..byte_end];
    if let Some(pos) = window.rfind(['。', '！', '？', '.', '!', '?', ' '])
        && pos >= window.len() / 2
    {
        let ch = window[pos..].chars().next().unwrap_or(' ');
        let end = if ch == ' ' { pos } else { pos + ch.len_utf8() };
        return window[..end].trim().to_string();
    }
    window.trim().to_string()
}

fn normalize_ack_key(text: &str) -> String {
    text.trim()
        .trim_end_matches(['.', '!', '?', '。', '！', '？', '…', ' '])
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

#[allow(clippy::too_many_arguments)]
async fn run_tts_coordinator(
    mut cfg: TtsConfig,
    mut cmd_rx: mpsc::UnboundedReceiver<ControllerMsg>,
    enabled: Arc<AtomicBool>,
    generation: Arc<AtomicU64>,
    min_playable_seq: Arc<AtomicU64>,
    playback_paused: Arc<AtomicBool>,
    ack_epoch: Arc<AtomicU64>,
    has_ephemeral_overrides: Arc<AtomicBool>,
    ephemeral_overrides: Arc<Mutex<EphemeralSeqOverrides>>,
    spawn_epoch: Arc<AtomicU64>,
    audio_sink: Arc<dyn AudioOutputSink>,
    worker_loaded: Arc<AtomicBool>,
    status_tx: watch::Sender<TtsStatus>,
    launch_spec: Option<TtsWorkerLaunchSpec>,
) {
    let mut pending_clauses: VecDeque<QueuedClause> = VecDeque::new();
    let mut worker: Option<TtsWorkerProcess> = None;
    let mut last_used: Option<Instant> = None;
    let mut prewarm_requested = false;

    loop {
        let paused = playback_paused.load(Ordering::Acquire);
        // Compute remaining idle unload sleep if a worker is currently loaded and queue is empty.
        let idle_sleep = if worker.is_some() && pending_clauses.is_empty() && !prewarm_requested {
            let elapsed = last_used.map(|t| t.elapsed()).unwrap_or(Duration::ZERO);
            let limit = cfg.idle_unload_duration();
            Some(limit.saturating_sub(elapsed))
        } else {
            None
        };

        if (pending_clauses.is_empty() || paused) && !prewarm_requested {
            if cmd_rx.is_empty() {
                status_tx.send_if_modified(|s| {
                    if s.synthesizing {
                        s.synthesizing = false;
                        true
                    } else {
                        false
                    }
                });
            }
            tokio::select! {
                maybe_msg = cmd_rx.recv() => {
                    let Some(msg) = maybe_msg else {
                        break;
                    };
                    match handle_control_msg(
                        msg,
                        &mut cfg,
                        &mut pending_clauses,
                        &mut worker,
                        &worker_loaded,
                        &has_ephemeral_overrides,
                        &ephemeral_overrides,
                    ) {
                        ControlOutcome::Shutdown => break,
                        ControlOutcome::Prewarm => {
                            prewarm_requested = true;
                        }
                        ControlOutcome::Continue => {}
                    }
                }
                () = async {
                    match idle_sleep {
                        Some(dur) => tokio::time::sleep(dur).await,
                        None => std::future::pending().await,
                    }
                } => {
                    if !audio_sink.is_playing() && let Some(w) = worker.take() {
                        tracing::info!(
                            idle_secs = cfg.idle_unload_secs,
                            "unloading idle OmniVoice MLX worker to reclaim memory"
                        );
                        worker_loaded.store(false, Ordering::Release);
                        let _ = tokio::task::spawn_blocking(move || w.shutdown()).await;
                    } else if audio_sink.is_playing() {
                        last_used = Some(Instant::now());
                    }
                }
            }
            continue;
        }

        // Drain any pending control messages before spawning or synthesizing.
        while let Ok(msg) = cmd_rx.try_recv() {
            match handle_control_msg(
                msg,
                &mut cfg,
                &mut pending_clauses,
                &mut worker,
                &worker_loaded,
                &has_ephemeral_overrides,
                &ephemeral_overrides,
            ) {
                ControlOutcome::Shutdown => {
                    status_tx.send_if_modified(|s| {
                        if s.synthesizing {
                            s.synthesizing = false;
                            true
                        } else {
                            false
                        }
                    });
                    if let Some(w) = worker.take() {
                        worker_loaded.store(false, Ordering::Release);
                        let _ = tokio::task::spawn_blocking(move || w.shutdown()).await;
                    }
                    return;
                }
                ControlOutcome::Prewarm => {
                    prewarm_requested = true;
                }
                ControlOutcome::Continue => {}
            }
        }

        let paused_after_drain = playback_paused.load(Ordering::Acquire);
        if (pending_clauses.is_empty() || paused_after_drain) && prewarm_requested {
            prewarm_requested = false;
            // No clauses are actively synthesizing during a cold prewarm (or while paused);
            // ensure `synthesizing` is cleared so UI displays `"Loading…"` instead of `"■ Stop"`.
            status_tx.send_if_modified(|s| {
                if s.synthesizing {
                    s.synthesizing = false;
                    true
                } else {
                    false
                }
            });
            if !enabled.load(Ordering::Acquire) {
                continue;
            }
            let need_spawn = match worker.as_mut() {
                Some(w) => !w.is_alive(),
                None => true,
            };
            if need_spawn
                && let Some(w) = spawn_worker_with_status(
                    &cfg,
                    &launch_spec,
                    &spawn_epoch,
                    &mut worker,
                    &worker_loaded,
                    &status_tx,
                )
                .await
            {
                if enabled.load(Ordering::Acquire) {
                    worker = Some(w);
                    last_used = Some(Instant::now());
                } else {
                    // User muted while pre-warm was still loading; reclaim immediately.
                    worker_loaded.store(false, Ordering::Release);
                    let _ = tokio::task::spawn_blocking(move || w.shutdown()).await;
                }
            }
            continue;
        }
        prewarm_requested = false;
        if paused_after_drain {
            continue;
        }

        let Some(queued) = pending_clauses.pop_front() else {
            continue;
        };
        let QueuedClause {
            seq: clause_seq,
            clause,
            generation: clause_gen,
            kind: clause_kind,
            turn_metrics: clause_metrics,
        } = queued;
        let mut prune_seq = PruneSeqOnDrop {
            seq: clause_seq,
            armed: true,
            has_overrides: &has_ephemeral_overrides,
            overrides: &ephemeral_overrides,
        };

        // Drop stale clauses immediately if barge-in, silence_current, or ephemeral superseding
        // fired while queued.
        if generation.load(Ordering::Acquire) != clause_gen
            || clause_seq < min_playable_seq.load(Ordering::Acquire)
        {
            continue;
        }
        let mut is_ephemeral_effective = matches!(clause_kind, ClauseKind::Ephemeral { .. });
        if has_ephemeral_overrides.load(Ordering::Acquire)
            && let Ok(guard) = ephemeral_overrides.lock()
        {
            if guard.should_drop(
                clause_seq,
                ack_epoch.load(Ordering::Acquire),
                cfg.ack_max_age_duration(),
            ) {
                continue;
            }
            if guard.is_demoted(clause_seq) {
                is_ephemeral_effective = true;
            }
        }
        if let ClauseKind::Ephemeral {
            ack_epoch: expected_epoch,
            enqueued_at,
        } = clause_kind
            && (ack_epoch.load(Ordering::Acquire) != expected_epoch
                || enqueued_at.elapsed() > cfg.ack_max_age_duration())
        {
            continue;
        }
        if is_ephemeral_effective {
            // Never trigger a cold 3-6 s worker load just to speak an ephemeral ack.
            let worker_alive = worker.as_mut().is_some_and(TtsWorkerProcess::is_alive);
            if !worker_alive || !worker_loaded.load(Ordering::Acquire) {
                continue;
            }
        }

        // Lazily spawn the OmniVoice worker on first spoken clause.
        let need_spawn = match worker.as_mut() {
            Some(w) => !w.is_alive(),
            None => true,
        };
        if need_spawn {
            match spawn_worker_with_status(
                &cfg,
                &launch_spec,
                &spawn_epoch,
                &mut worker,
                &worker_loaded,
                &status_tx,
            )
            .await
            {
                Some(w) => {
                    worker = Some(w);
                }
                None => {
                    pending_clauses.clear();
                    continue;
                }
            }
        }

        // If playback was paused while the worker cold-started, re-queue this final clause
        // at the front without pruning its overrides so it plays as soon as unpaused.
        if playback_paused.load(Ordering::Acquire) {
            if !is_ephemeral_effective
                && generation.load(Ordering::Acquire) == clause_gen
                && clause_seq >= min_playable_seq.load(Ordering::Acquire)
            {
                prune_seq.disarm();
                pending_clauses.push_front(QueuedClause {
                    seq: clause_seq,
                    clause,
                    generation: clause_gen,
                    kind: clause_kind,
                    turn_metrics: clause_metrics,
                });
            }
            last_used = Some(Instant::now());
            continue;
        }

        // Re-check superseding/expiry/silence after any cold-spawn delay.
        if generation.load(Ordering::Acquire) != clause_gen
            || clause_seq < min_playable_seq.load(Ordering::Acquire)
        {
            last_used = Some(Instant::now());
            continue;
        }
        if has_ephemeral_overrides.load(Ordering::Acquire)
            && let Ok(guard) = ephemeral_overrides.lock()
            && guard.should_drop(
                clause_seq,
                ack_epoch.load(Ordering::Acquire),
                cfg.ack_max_age_duration(),
            )
        {
            last_used = Some(Instant::now());
            continue;
        }
        if let ClauseKind::Ephemeral {
            ack_epoch: expected_epoch,
            enqueued_at,
        } = clause_kind
            && (ack_epoch.load(Ordering::Acquire) != expected_epoch
                || enqueued_at.elapsed() > cfg.ack_max_age_duration())
        {
            last_used = Some(Instant::now());
            continue;
        }

        // Atomically verify `clause_gen`, `min_playable_seq`, and `playback_paused` under
        // `status_tx`'s lock so a concurrent `barge_in()` / `silence_current()` / pause
        // can never be overwritten by `synthesizing = true`.
        let mut gen_valid = false;
        let mut paused_now = false;
        status_tx.send_if_modified(|s| {
            if generation.load(Ordering::SeqCst) != clause_gen
                || clause_seq < min_playable_seq.load(Ordering::SeqCst)
            {
                return false;
            }
            if playback_paused.load(Ordering::SeqCst) {
                paused_now = true;
                return false;
            }
            gen_valid = true;
            if !s.synthesizing {
                s.synthesizing = true;
                true
            } else {
                false
            }
        });
        if paused_now {
            if !is_ephemeral_effective {
                prune_seq.disarm();
                pending_clauses.push_front(QueuedClause {
                    seq: clause_seq,
                    clause,
                    generation: clause_gen,
                    kind: clause_kind,
                    turn_metrics: clause_metrics,
                });
            }
            last_used = Some(Instant::now());
            continue;
        }
        if !gen_valid {
            last_used = Some(Instant::now());
            continue;
        }

        let Some(mut active_worker) = worker.take() else {
            continue;
        };
        let synth_cfg = cfg.clone();
        let synth_gen_ref = Arc::clone(&generation);
        let synth_min_seq_ref = Arc::clone(&min_playable_seq);
        let synth_paused_ref = Arc::clone(&playback_paused);
        let synth_ack_epoch_ref = Arc::clone(&ack_epoch);
        let synth_has_overrides_ref = Arc::clone(&has_ephemeral_overrides);
        let synth_overrides_ref = Arc::clone(&ephemeral_overrides);
        let sink_ref = Arc::clone(&audio_sink);
        let synth_metrics_ref = clause_metrics.clone();
        let error_seq_before_synth = status_tx.borrow().error_seq;
        let clause_for_requeue = (!is_ephemeral_effective).then(|| clause.clone());
        let clause_lang = clause.language;
        let clause_chars = clause.text.chars().count();
        let default_sr = active_worker.ready_info.sample_rate.max(8_000);

        let synth_res = tokio::task::spawn_blocking(move || {
            let max_ack_age = synth_cfg.ack_max_age_duration();
            let synth_started = Instant::now();
            let mut first_chunk_ms: Option<u64> = None;
            let mut sample_rate_seen = default_sr;
            let mut enqueued_any = false;
            let mut deferred_on_pause = false;
            let should_abort = || clause_seq < synth_min_seq_ref.load(Ordering::Acquire);
            let res = active_worker.synthesize_clause(
                &clause,
                clause_gen,
                &synth_cfg,
                &synth_gen_ref,
                &should_abort,
                &mut |chunk| {
                    if synth_gen_ref.load(Ordering::Acquire) != clause_gen
                        || clause_seq < synth_min_seq_ref.load(Ordering::Acquire)
                    {
                        return Ok(());
                    }
                    if synth_paused_ref.load(Ordering::Acquire) {
                        if !enqueued_any && !is_ephemeral_effective {
                            deferred_on_pause = true;
                        }
                        return Ok(());
                    }
                    let current_epoch = synth_ack_epoch_ref.load(Ordering::Acquire);
                    if synth_has_overrides_ref.load(Ordering::Acquire)
                        && let Ok(guard) = synth_overrides_ref.lock()
                        && guard.should_drop(clause_seq, current_epoch, max_ack_age)
                    {
                        return Ok(());
                    }
                    if let ClauseKind::Ephemeral {
                        ack_epoch: expected_epoch,
                        enqueued_at,
                    } = clause_kind
                        && (current_epoch != expected_epoch || enqueued_at.elapsed() > max_ack_age)
                    {
                        return Ok(());
                    }
                    let is_non_empty = !chunk.samples.is_empty();
                    if first_chunk_ms.is_none() && is_non_empty {
                        first_chunk_ms = Some(
                            u64::try_from(synth_started.elapsed().as_millis()).unwrap_or(u64::MAX),
                        );
                    }
                    if chunk.sample_rate > 0 {
                        sample_rate_seen = chunk.sample_rate;
                    }
                    let enqueue_res = sink_ref.enqueue(chunk.samples, chunk.sample_rate);
                    if enqueue_res.is_ok() && is_non_empty {
                        enqueued_any = true;
                        if let Some(ref metrics) = synth_metrics_ref
                            && let Some(first_audio_ms) = metrics.record_first_audio()
                        {
                            tracing::info!(
                                target: "desktop::voice_timing",
                                clause_seq,
                                first_audio_ms,
                                tts_loading_at_submit = metrics.tts_loading_at_submit,
                                tts_clauses_enqueued = metrics.clauses_enqueued.load(Ordering::Acquire),
                                "tts first audio chunk enqueued"
                            );
                        }
                    }
                    enqueue_res
                },
            );
            let wall_ms = u64::try_from(synth_started.elapsed().as_millis()).unwrap_or(u64::MAX);
            (
                active_worker,
                res,
                first_chunk_ms,
                sample_rate_seen,
                wall_ms,
                enqueued_any,
                deferred_on_pause,
            )
        })
        .await;

        match synth_res {
            Ok((
                returned_worker,
                Ok((route, samples, worker_ms)),
                first_chunk_ms,
                sample_rate_seen,
                wall_ms,
                enqueued_any,
                deferred_on_pause,
            )) => {
                worker = Some(returned_worker);
                last_used = Some(Instant::now());
                if deferred_on_pause
                    && !enqueued_any
                    && generation.load(Ordering::Acquire) == clause_gen
                    && clause_seq >= min_playable_seq.load(Ordering::Acquire)
                    && let Some(requeue_clause) = clause_for_requeue
                {
                    prune_seq.disarm();
                    pending_clauses.push_front(QueuedClause {
                        seq: clause_seq,
                        clause: requeue_clause,
                        generation: clause_gen,
                        kind: clause_kind,
                        turn_metrics: clause_metrics,
                    });
                } else if enqueued_any {
                    if let Some(ref metrics) = clause_metrics {
                        metrics.record_clause_synthesized();
                    }
                    let gen_ms = if worker_ms > 0 { worker_ms } else { wall_ms };
                    let audio_ms = if sample_rate_seen > 0 {
                        ((samples as u64).saturating_mul(1_000)) / u64::from(sample_rate_seen)
                    } else {
                        0
                    };
                    let rtf = if audio_ms > 0 {
                        (gen_ms as f64) / (audio_ms as f64)
                    } else {
                        0.0
                    };
                    tracing::info!(
                        clause_seq,
                        route = %route,
                        lang = clause_lang.as_code(),
                        chars = clause_chars,
                        ephemeral = is_ephemeral_effective,
                        ttfa_ms = first_chunk_ms.unwrap_or(wall_ms),
                        gen_ms,
                        wall_ms,
                        audio_ms,
                        rtf = format_args!("{rtf:.3}"),
                        "OmniVoice clause synthesized"
                    );
                }
                // Only clear a prior error if the audio sink did not report a fresh playback
                // failure while this clause was enqueued (otherwise watch coalescing could
                // hide `last_error` before HUD subscribers read the new `error_seq`).
                status_tx.send_if_modified(|s| {
                    if s.error_seq == error_seq_before_synth {
                        s.last_error.take().is_some()
                    } else {
                        false
                    }
                });
            }
            Ok((broken_worker, Err(err), _, _, _, _, _)) => {
                tracing::warn!(error = %err, "OmniVoice clause synthesis failed; recycling worker");
                worker_loaded.store(false, Ordering::Release);
                status_tx.send_modify(|s| {
                    s.error_seq = s.error_seq.saturating_add(1);
                    s.last_error = Some(err.to_string());
                });
                let _ = tokio::task::spawn_blocking(move || broken_worker.shutdown()).await;
            }
            Err(err) => {
                tracing::warn!(error = %err, "OmniVoice synthesis task failed");
                worker_loaded.store(false, Ordering::Release);
                status_tx.send_modify(|s| {
                    s.error_seq = s.error_seq.saturating_add(1);
                    s.last_error = Some(format!("OmniVoice synthesis task failed: {err}"));
                });
            }
        }
    }

    status_tx.send_if_modified(|s| {
        if s.synthesizing {
            s.synthesizing = false;
            true
        } else {
            false
        }
    });
    if let Some(w) = worker.take() {
        worker_loaded.store(false, Ordering::Release);
        let _ = tokio::task::spawn_blocking(move || w.shutdown()).await;
    }
}

async fn spawn_worker_with_status(
    cfg: &TtsConfig,
    launch_spec: &Option<TtsWorkerLaunchSpec>,
    spawn_epoch: &Arc<AtomicU64>,
    existing_worker: &mut Option<TtsWorkerProcess>,
    worker_loaded: &Arc<AtomicBool>,
    status_tx: &watch::Sender<TtsStatus>,
) -> Option<TtsWorkerProcess> {
    if let Some(dead) = existing_worker.take() {
        worker_loaded.store(false, Ordering::Release);
        let _ = tokio::task::spawn_blocking(move || dead.shutdown()).await;
    }
    let expected_epoch = spawn_epoch.load(Ordering::Acquire);
    let error_seq_before_spawn = status_tx.borrow().error_seq;
    status_tx.send_modify(|s| {
        s.loading = true;
        s.synthesizing = false;
    });
    let spawn_cfg = cfg.clone();
    let spawn_spec = launch_spec.clone();
    let launch_mode = if spawn_spec.is_some() {
        "custom".to_string()
    } else {
        inspect_tts_venv(&cfg.effective_venv_dir()).launch_mode
    };
    let epoch_ref = Arc::clone(spawn_epoch);
    let spawn_started = Instant::now();
    let spawn_res = tokio::task::spawn_blocking(move || {
        TtsWorkerProcess::spawn(
            &spawn_cfg,
            spawn_spec.as_ref(),
            false,
            Some((epoch_ref.as_ref(), expected_epoch)),
        )
    })
    .await;
    let wall_load_ms = u64::try_from(spawn_started.elapsed().as_millis()).unwrap_or(u64::MAX);
    match spawn_res {
        Ok(Ok(w)) => {
            tracing::info!(
                model = %w.ready_info.model,
                mode = %w.ready_info.mode,
                launch_mode = %launch_mode,
                refs = ?w.ready_info.refs_loaded,
                load_ms = w.ready_info.load_ms,
                wall_load_ms,
                "OmniVoice 4-bit MLX worker ready"
            );
            worker_loaded.store(true, Ordering::Release);
            status_tx.send_modify(|s| {
                s.loading = false;
                if s.error_seq == error_seq_before_spawn {
                    s.last_error = None;
                }
            });
            Some(w)
        }
        Ok(Err(CopilotError::Cancelled(_))) => {
            tracing::debug!("OmniVoice worker startup cancelled");
            status_tx.send_modify(|s| {
                s.loading = false;
            });
            None
        }
        Ok(Err(err)) => {
            tracing::warn!(error = %err, "failed starting OmniVoice TTS worker");
            status_tx.send_modify(|s| {
                s.loading = false;
                s.error_seq = s.error_seq.saturating_add(1);
                s.last_error = Some(err.to_string());
            });
            None
        }
        Err(err) => {
            tracing::warn!(error = %err, "OmniVoice worker spawn task panicked");
            status_tx.send_modify(|s| {
                s.loading = false;
                s.error_seq = s.error_seq.saturating_add(1);
                s.last_error = Some(format!("OmniVoice worker spawn task panicked: {err}"));
            });
            None
        }
    }
}

fn handle_control_msg(
    msg: ControllerMsg,
    cfg: &mut TtsConfig,
    pending_clauses: &mut VecDeque<QueuedClause>,
    worker: &mut Option<TtsWorkerProcess>,
    worker_loaded: &Arc<AtomicBool>,
    has_ephemeral_overrides: &Arc<AtomicBool>,
    ephemeral_overrides: &Arc<Mutex<EphemeralSeqOverrides>>,
) -> ControlOutcome {
    match msg {
        ControllerMsg::Prewarm => ControlOutcome::Prewarm,
        ControllerMsg::SpeakClause(queued) => {
            if pending_clauses.len() >= MAX_QUEUED_CLAUSES
                && let Some(evicted) = pending_clauses.pop_front()
                && has_ephemeral_overrides.load(Ordering::Acquire)
                && let Ok(mut guard) = ephemeral_overrides.lock()
                && guard.prune_seq(evicted.seq)
            {
                has_ephemeral_overrides.store(false, Ordering::Release);
            }
            pending_clauses.push_back(queued);
            ControlOutcome::Continue
        }
        ControllerMsg::DemotePendingToEphemeral {
            generation: target_gen,
            seqs,
            ack_epoch,
            enqueued_at,
        } => {
            for item in pending_clauses.iter_mut() {
                if item.generation == target_gen && seqs.contains(&item.seq) {
                    item.kind = ClauseKind::Ephemeral {
                        ack_epoch,
                        enqueued_at,
                    };
                }
            }
            ControlOutcome::Continue
        }
        ControllerMsg::CancelEphemeral {
            generation: target_gen,
            min_ack_epoch,
            superseded_seqs,
        } => {
            let mut removed_seqs = Vec::new();
            pending_clauses.retain(|item| {
                if item.generation != target_gen {
                    return true;
                }
                if superseded_seqs.contains(&item.seq) {
                    removed_seqs.push(item.seq);
                    return false;
                }
                match item.kind {
                    ClauseKind::Final => true,
                    ClauseKind::Ephemeral { ack_epoch, .. } => {
                        let keep = ack_epoch >= min_ack_epoch;
                        if !keep {
                            removed_seqs.push(item.seq);
                        }
                        keep
                    }
                }
            });
            if !removed_seqs.is_empty()
                && has_ephemeral_overrides.load(Ordering::Acquire)
                && let Ok(mut guard) = ephemeral_overrides.lock()
                && guard.prune_seqs(&removed_seqs)
            {
                has_ephemeral_overrides.store(false, Ordering::Release);
            }
            ControlOutcome::Continue
        }
        ControllerMsg::CancelPending => {
            pending_clauses.clear();
            if has_ephemeral_overrides.load(Ordering::Acquire)
                && let Ok(mut guard) = ephemeral_overrides.lock()
            {
                guard.clear();
                has_ephemeral_overrides.store(false, Ordering::Release);
            }
            ControlOutcome::Continue
        }
        ControllerMsg::CancelPendingBefore { min_seq } => {
            let mut removed_seqs = Vec::new();
            pending_clauses.retain(|item| {
                let keep = item.seq >= min_seq;
                if !keep {
                    removed_seqs.push(item.seq);
                }
                keep
            });
            if !removed_seqs.is_empty()
                && has_ephemeral_overrides.load(Ordering::Acquire)
                && let Ok(mut guard) = ephemeral_overrides.lock()
                && guard.prune_seqs(&removed_seqs)
            {
                has_ephemeral_overrides.store(false, Ordering::Release);
            }
            ControlOutcome::Continue
        }
        ControllerMsg::PlaybackPausedChanged => ControlOutcome::Continue,
        ControllerMsg::UpdateConfig(new_cfg) => {
            let needs_worker_recycle = new_cfg.model != cfg.model
                || new_cfg.voice_dir != cfg.voice_dir
                || new_cfg.uv_bin != cfg.uv_bin
                || new_cfg.venv_dir != cfg.venv_dir
                || new_cfg.hf_cache_dir != cfg.hf_cache_dir
                || new_cfg.python_version != cfg.python_version;
            *cfg = new_cfg;
            if needs_worker_recycle && let Some(old) = worker.take() {
                worker_loaded.store(false, Ordering::Release);
                std::thread::spawn(move || old.shutdown());
            }
            ControlOutcome::Continue
        }
        ControllerMsg::UnloadWorker => {
            if let Some(old) = worker.take() {
                worker_loaded.store(false, Ordering::Release);
                std::thread::spawn(move || old.shutdown());
            }
            ControlOutcome::Continue
        }
        ControllerMsg::Shutdown(reply) => {
            pending_clauses.clear();
            if let Some(old) = worker.take() {
                worker_loaded.store(false, Ordering::Release);
                old.shutdown();
            }
            let _ = reply.send(());
            ControlOutcome::Shutdown
        }
    }
}

fn probe_tts_venv_imports(venv_python: &Path) -> bool {
    Command::new(venv_python)
        .args(["-c", "import mlx_audio, soundfile"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success())
}

fn format_cmd_output_tail(output: &std::process::Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let text = if !stderr.trim().is_empty() {
        stderr.trim()
    } else {
        stdout.trim()
    };
    if text.is_empty() {
        return String::new();
    }
    let lines: Vec<&str> = text.lines().rev().take(6).collect();
    let tail: Vec<&str> = lines.into_iter().rev().collect();
    format!(" — {}", tail.join(" | "))
}

/// Ensure the persistent `tts-venv` exists and imports `mlx_audio` and `soundfile`.
///
/// Skips reinstall when `<venv_python>` already exists (without an incomplete marker)
/// and imports both packages unless `force` is `true`. Returns `Ok(true)` if the venv
/// was created or updated, `Ok(false)` if already ready and left untouched.
fn provision_tts_venv(cfg: &TtsConfig, force: bool) -> Result<bool, CopilotError> {
    let venv_dir = cfg.effective_venv_dir();
    let venv_python = tts_venv_python_path(&venv_dir);
    let incomplete_marker = venv_dir.join(TTS_VENV_INCOMPLETE_MARKER);

    if !force && is_tts_venv_ready(&venv_dir, &venv_python) && probe_tts_venv_imports(&venv_python)
    {
        return Ok(false);
    }

    let created_or_rebuilt = force || !venv_python.is_file();
    if created_or_rebuilt {
        if let Some(parent) = venv_dir.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|e| {
                CopilotError::Tts(format!(
                    "failed creating TTS venv parent directory {}: {e}",
                    parent.display()
                ))
            })?;
        }
        let mut venv_cmd = Command::new(&cfg.uv_bin);
        venv_cmd.args(["venv", "--no-project", "--python", &cfg.python_version]);
        if venv_dir.exists() {
            venv_cmd.arg("--clear");
        }
        venv_cmd.arg(&venv_dir).stdin(Stdio::null());
        let output = venv_cmd.output().map_err(|e| {
            CopilotError::Tts(format!(
                "failed executing `{}` to create persistent TTS venv {}: {e}",
                cfg.uv_bin.display(),
                venv_dir.display()
            ))
        })?;
        if !output.status.success() {
            return Err(CopilotError::Tts(format!(
                "failed creating persistent TTS venv at {} via `uv venv` ({}){}",
                venv_dir.display(),
                output.status,
                format_cmd_output_tail(&output)
            )));
        }
        if !venv_python.is_file() {
            return Err(CopilotError::Tts(format!(
                "`uv venv` succeeded but Python interpreter is missing at {}",
                venv_python.display()
            )));
        }
    }

    // Mark the venv incomplete until `uv pip install` AND import verification succeed,
    // so an interrupted or failing install never leaves a broken venv selected as ready.
    let _ = std::fs::write(&incomplete_marker, b"provisioning\n");

    let install_result = (|| -> Result<(), CopilotError> {
        let install_output = Command::new(&cfg.uv_bin)
            .args(["pip", "install", "--python"])
            .arg(&venv_python)
            .args(TTS_VENV_PACKAGES)
            .stdin(Stdio::null())
            .output()
            .map_err(|e| {
                CopilotError::Tts(format!(
                    "failed executing `{}` to install {:?} into {}: {e}",
                    cfg.uv_bin.display(),
                    TTS_VENV_PACKAGES,
                    venv_dir.display()
                ))
            })?;
        if !install_output.status.success() {
            return Err(CopilotError::Tts(format!(
                "failed installing {:?} into persistent TTS venv {} ({}){}",
                TTS_VENV_PACKAGES,
                venv_dir.display(),
                install_output.status,
                format_cmd_output_tail(&install_output)
            )));
        }

        if !probe_tts_venv_imports(&venv_python) {
            return Err(CopilotError::Tts(format!(
                "persistent TTS venv {} failed verifying `import mlx_audio, soundfile` after installation",
                venv_dir.display()
            )));
        }
        Ok(())
    })();

    if let Err(err) = install_result {
        if created_or_rebuilt {
            let _ = std::fs::remove_dir_all(&venv_dir);
        }
        return Err(err);
    }

    let _ = std::fs::remove_file(&incomplete_marker);
    Ok(true)
}

/// Provision and verify the OmniVoice 4-bit MLX runtime, persistent `tts-venv`,
/// and private voice reference directory (`~/.config/agent-desktop/voice/`) for
/// `desktop copilot voice setup`.
pub fn setup_and_verify_tts(
    cfg: &TtsConfig,
    skip_model_download: bool,
    launch_spec: Option<&TtsWorkerLaunchSpec>,
) -> Result<TtsSetupReport, CopilotError> {
    setup_and_verify_tts_with_options(
        cfg,
        TtsSetupOptions {
            skip_model_download,
            check_only: false,
            force_venv: false,
        },
        launch_spec,
    )
}

/// Provision and verify the OmniVoice 4-bit MLX runtime with explicit [`TtsSetupOptions`]
/// (`--check-only`, `--skip-model-download`, `--force`).
pub fn setup_and_verify_tts_with_options(
    cfg: &TtsConfig,
    options: TtsSetupOptions,
    launch_spec: Option<&TtsWorkerLaunchSpec>,
) -> Result<TtsSetupReport, CopilotError> {
    cfg.validate()?;
    if options.force_venv && (options.check_only || options.skip_model_download) {
        return Err(CopilotError::InvalidInput(
            "cannot combine `force_venv` with `check_only` or `skip_model_download`".into(),
        ));
    }

    if !options.check_only && !cfg.voice_dir.exists() {
        // Ensure the private voice reference directory exists (0700), never overwriting user clips.
        std::fs::create_dir_all(&cfg.voice_dir).map_err(|e| {
            CopilotError::Tts(format!(
                "failed creating voice directory {}: {e}",
                cfg.voice_dir.display()
            ))
        })?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ =
                std::fs::set_permissions(&cfg.voice_dir, std::fs::Permissions::from_mode(0o700));
        }
    }

    let voice_refs = inspect_voice_refs(&cfg.voice_dir);
    let uv_available = Command::new(&cfg.uv_bin)
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_ok_and(|s| s.success());
    let venv_dir = cfg.effective_venv_dir();
    let hf_cache_dir = cfg.effective_hf_cache_dir();

    if options.check_only || options.skip_model_download {
        let venv = inspect_tts_venv(&venv_dir);
        let model_cache = inspect_tts_model_cache(&cfg.model, &hf_cache_dir);
        return Ok(TtsSetupReport {
            uv_bin: cfg.uv_bin.clone(),
            uv_available,
            python_version: cfg.python_version.clone(),
            model: cfg.model.clone(),
            venv_dir: venv.venv_dir,
            venv_ready: venv.venv_ready,
            venv_provisioned: false,
            launch_mode: venv.launch_mode,
            model_cache,
            voice_refs,
            worker_verified: false,
            worker_ready: None,
            skipped_model_download: true,
            check_only: options.check_only,
        });
    }

    let (effective_hf_cache_dir, migrated_from_legacy) = if launch_spec.is_none() {
        let legacy = default_legacy_hf_hub_cache_dir();
        prepare_tts_hf_cache_dir(&cfg.model, &hf_cache_dir, Some(&legacy))
    } else {
        (hf_cache_dir.clone(), false)
    };

    let venv_python = tts_venv_python_path(&venv_dir);
    let venv_already_import_ready = !options.force_venv
        && is_tts_venv_ready(&venv_dir, &venv_python)
        && probe_tts_venv_imports(&venv_python);

    let venv_provisioned = if launch_spec.is_none() {
        if venv_already_import_ready {
            false
        } else if !uv_available {
            return Err(CopilotError::Config(format!(
                "`uv` executable not found or not runnable at {}. Install uv (https://docs.astral.sh/uv/) or configure `tts.uv_bin` in copilot.toml.",
                cfg.uv_bin.display()
            )));
        } else {
            provision_tts_venv(cfg, options.force_venv)?
        }
    } else {
        false
    };
    let venv = inspect_tts_venv(&venv_dir);

    let worker = TtsWorkerProcess::spawn(cfg, launch_spec, true, None)?;
    let ready = worker.ready_info.clone();
    worker.shutdown();

    let mut model_cache = inspect_tts_model_cache(&cfg.model, &effective_hf_cache_dir);
    model_cache.migrated_from_legacy = migrated_from_legacy;

    Ok(TtsSetupReport {
        uv_bin: cfg.uv_bin.clone(),
        uv_available,
        python_version: cfg.python_version.clone(),
        model: cfg.model.clone(),
        venv_dir: venv.venv_dir,
        venv_ready: venv.venv_ready,
        venv_provisioned,
        launch_mode: venv.launch_mode,
        model_cache,
        voice_refs,
        worker_verified: true,
        worker_ready: Some(ready),
        skipped_model_download: false,
        check_only: false,
    })
}

/// Synthesize `text` end-to-end through the full sanitizer + clause splitter +
/// digit normalizer + OmniVoice 4-bit MLX worker pipeline for `desktop copilot voice test --tts-text`.
pub fn synthesize_and_test_tts(
    cfg: &TtsConfig,
    text: &str,
    play_audio: bool,
    out_wav: Option<&Path>,
    launch_spec: Option<&TtsWorkerLaunchSpec>,
) -> Result<TtsTestReport, CopilotError> {
    cfg.validate()?;

    let mut splitter = ClauseSplitter::new(ClauseSplitConfig {
        min_clause_chars: cfg.min_clause_chars,
        normalize_digits: cfg.normalize_digits,
        ..ClauseSplitConfig::default()
    });
    let mut clauses = splitter.push_delta(text);
    clauses.extend(splitter.finish());
    if clauses.is_empty() {
        return Err(CopilotError::InvalidInput(
            "no speakable text remained after sanitizing Markdown/code/URLs/paths".into(),
        ));
    }

    let mut worker = TtsWorkerProcess::spawn(cfg, launch_spec, false, None)?;
    let ready = worker.ready_info.clone();

    let echo_guard = Arc::new(TtsEchoGuard::new());
    let live_sink: Option<Arc<dyn AudioOutputSink>> = if play_audio {
        Some(default_audio_sink(Arc::clone(&echo_guard)))
    } else {
        None
    };
    let recorder = out_wav.map(|_| RecordingAudioSink::new(Arc::new(TtsEchoGuard::new())));

    let generation = AtomicU64::new(1);
    let cancel = AtomicBool::new(false);
    let synth_t0 = Instant::now();
    let mut ttfa_ms: Option<u64> = None;
    let mut total_samples = 0usize;
    let mut sample_rate = ready.sample_rate;
    let mut clause_reports = Vec::with_capacity(clauses.len());

    for (idx, clause) in clauses.iter().enumerate() {
        let mut clause_samples = 0usize;
        let mut clause_sr = sample_rate;
        let (route, reported_samples, gen_ms) =
            worker.synthesize_clause(clause, 1, cfg, &generation, &|| false, &mut |chunk| {
                if ttfa_ms.is_none() && !chunk.samples.is_empty() {
                    ttfa_ms =
                        Some(u64::try_from(synth_t0.elapsed().as_millis()).unwrap_or(u64::MAX));
                }
                clause_samples = clause_samples.saturating_add(chunk.samples.len());
                clause_sr = chunk.sample_rate;
                sample_rate = chunk.sample_rate;
                if let Some(rec) = &recorder {
                    rec.enqueue(chunk.samples.clone(), chunk.sample_rate)?;
                }
                if let Some(sink) = &live_sink {
                    sink.enqueue(chunk.samples, chunk.sample_rate)?;
                }
                Ok(())
            })?;
        let n = reported_samples.max(clause_samples);
        total_samples = total_samples.saturating_add(n);
        let clause_rtf = if n > 0 && clause_sr > 0 {
            let audio_secs = (n as f64) / f64::from(clause_sr);
            (gen_ms as f64 / 1000.0) / audio_secs
        } else {
            0.0
        };
        clause_reports.push(TtsClauseReport {
            index: idx,
            raw_spoken: clause.raw_spoken.clone(),
            normalized_text: clause.text.clone(),
            language: clause.language,
            route,
            samples: n,
            sample_rate: clause_sr,
            gen_ms,
            rtf: clause_rtf,
        });
    }

    let total_ms = u64::try_from(synth_t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    worker.shutdown();

    if let Some(sink) = &live_sink {
        sink.wait_until_drained(&cancel);
        sink.shutdown();
    }

    let saved_wav = if let (Some(wav_path), Some(rec)) = (out_wav, &recorder) {
        let (all_samples, sr) = rec.all_samples();
        crate::tts::audio::write_pcm_f32_wav(wav_path, &all_samples, sr)?;
        Some(wav_path.to_path_buf())
    } else {
        None
    };

    let audio_duration_ms = if sample_rate > 0 {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            (((total_samples as f64) / f64::from(sample_rate)) * 1000.0).round() as u64
        }
    } else {
        0
    };
    let overall_rtf = if audio_duration_ms > 0 {
        (total_ms as f64) / (audio_duration_ms as f64)
    } else {
        0.0
    };

    Ok(TtsTestReport {
        model: ready.model,
        steps: cfg.steps,
        normalize_digits: cfg.normalize_digits,
        worker_mode: ready.mode,
        refs_loaded: ready.refs_loaded,
        worker_load_ms: ready.load_ms,
        ttfa_ms: ttfa_ms.unwrap_or(total_ms),
        total_ms,
        audio_duration_ms,
        overall_rtf,
        total_samples,
        sample_rate,
        clauses: clause_reports,
        played_audio: play_audio && cfg!(target_os = "macos"),
        saved_wav,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tts::audio::AudioOutputErrorCallback;

    #[cfg(unix)]
    fn write_mock_worker_script(dir: &Path, delay_ms: u64, log_path: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;
        let script = dir.join("mock_omnivoice_worker.sh");
        let sleep_secs = format!("{:.3}", (delay_ms as f64) / 1000.0);
        // 8 samples of little-endian i16 (16 zero/non-zero bytes) base64 encoded:
        // [1000i16, 2000, -1000, -2000, 500, -500, 250, -250]
        let sample_bytes: Vec<u8> = [1000i16, 2000, -1000, -2000, 500, -500, 250, -250]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&sample_bytes);
        let body = format!(
            r#"#!/bin/sh
echo '{{"type":"ready","model":"mock-omnivoice","sample_rate":24000,"refs_loaded":["en","zh"],"mode":"dual_ref","load_ms":5}}'
if [ "$1" = "--verify-only" ]; then
  exit 0
fi
while IFS= read -r line; do
  printf '%s\n' "$line" >> "{log}"
  case "$line" in
    *'"type":"shutdown"'*)
      echo '{{"type":"bye"}}'
      exit 0
      ;;
    *'"type":"ping"'*)
      echo '{{"type":"pong"}}'
      ;;
    *'"type":"synthesize"'*)
      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      gen=$(printf '%s' "$line" | sed -n 's/.*"generation":\([0-9]*\).*/\1/p')
      lang=$(printf '%s' "$line" | sed -n 's/.*"language":"\([^"]*\)".*/\1/p')
      if [ "{delay_ms}" -gt 0 ]; then
        sleep {sleep_secs}
      fi
      printf '{{"type":"audio","id":%s,"generation":%s,"route":"ref-%s","sample_rate":24000,"encoding":"pcm_i16le","samples":8,"pcm_b64":"{b64}","rtf":0.25,"gen_ms":10}}\n' "$id" "$gen" "$lang"
      printf '{{"type":"done","id":%s,"generation":%s,"route":"ref-%s","total_samples":8,"total_ms":10}}\n' "$id" "$gen" "$lang"
      ;;
  esac
done
"#,
            log = log_path.display(),
            delay_ms = delay_ms,
            sleep_secs = sleep_secs,
            b64 = b64,
        );
        std::fs::write(&script, body).expect("write mock worker");
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod mock worker");
        script
    }

    #[test]
    fn inspect_voice_refs_handles_missing_and_valid_dual_ref() {
        let dir = tempfile::tempdir().expect("tempdir");
        let empty = inspect_voice_refs(dir.path());
        assert!(empty.voice_dir_exists);
        assert!(!empty.refs_manifest_exists);
        assert_eq!(empty.mode, "voice_design");
        assert!(!empty.loaded_refs.has_any());

        std::fs::write(dir.path().join("ref-en.wav"), b"RIFF").expect("write en");
        std::fs::write(dir.path().join("ref-zh.wav"), b"RIFF").expect("write zh");
        std::fs::write(
            dir.path().join("voice-refs.json"),
            r#"{"en":{"file":"ref-en.wav","text":"Hello world."},"zh":{"file":"ref-zh.wav","text":"你好世界。"}}"#,
        )
        .expect("write manifest");

        let dual = inspect_voice_refs(dir.path());
        assert!(dual.refs_manifest_exists);
        assert!(dual.loaded_refs.is_dual_ref());
        assert_eq!(dual.mode, "dual_ref");
        assert!(dual.warnings.is_empty());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn controller_streams_clauses_routes_dual_ref_and_unloads_on_idle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("worker.log");
        let script = write_mock_worker_script(dir.path(), 0, &log_path);

        let cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 1,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(RecordingAudioSink::new(Arc::clone(&echo_guard)));
        let launch = TtsWorkerLaunchSpec::custom("/bin/sh", vec![script.to_string_lossy().into()]);

        let ctrl = TtsController::with_sink_and_launcher(
            cfg,
            Arc::clone(&echo_guard),
            sink.clone(),
            Some(launch),
        );
        // Lazy startup: worker is NOT spawned until the first spoken turn.
        assert!(!ctrl.is_worker_loaded());

        let turn = ctrl.begin_turn();
        turn.push_delta("Task 53 is complete. ");
        turn.push_delta("这是第53个测试已经通过。");
        turn.finish(None);

        // Wait until both clauses are synthesized and enqueued.
        let deadline = Instant::now() + Duration::from_secs(5);
        while sink.chunks().len() < 2 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(sink.chunks().len(), 2);
        assert!(ctrl.is_worker_loaded());
        assert!(echo_guard.is_speaking());

        let log = std::fs::read_to_string(&log_path).expect("read worker log");
        assert!(log.contains(r#""language":"en""#));
        assert!(log.contains("fifty three"));
        assert!(log.contains(r#""language":"zh""#));
        assert!(log.contains("五十三"));

        // Mark playback drained so idle unload timer can reclaim the worker cleanly.
        sink.mark_drained();
        assert!(!echo_guard.is_speaking());

        let unload_deadline = Instant::now() + Duration::from_secs(4);
        while ctrl.is_worker_loaded() && Instant::now() < unload_deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            !ctrl.is_worker_loaded(),
            "idle worker should unload after idle_unload_secs"
        );

        ctrl.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn barge_in_flushes_audio_immediately_and_cancels_pending_clauses() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("barge.log");
        // 120 ms per clause so queued clauses are still pending when barge-in fires.
        let script = write_mock_worker_script(dir.path(), 120, &log_path);

        let cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(RecordingAudioSink::new(Arc::clone(&echo_guard)));
        let launch = TtsWorkerLaunchSpec::custom("/bin/sh", vec![script.to_string_lossy().into()]);

        let ctrl = TtsController::with_sink_and_launcher(
            cfg,
            Arc::clone(&echo_guard),
            sink.clone(),
            Some(launch),
        );

        let turn = ctrl.begin_turn();
        turn.push_delta("First spoken sentence finishes here. ");
        turn.push_delta("Second spoken sentence should be cancelled. ");
        turn.push_delta("Third spoken sentence should never play.");
        turn.finish(None);

        // Wait for first clause to enqueue audio.
        let deadline = Instant::now() + Duration::from_secs(5);
        while sink.chunks().is_empty() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(!sink.chunks().is_empty());
        assert!(echo_guard.is_speaking());

        // Trigger instant barge-in and measure flush latency (< 20 ms).
        let t0 = Instant::now();
        ctrl.barge_in();
        let elapsed = t0.elapsed();
        assert!(
            elapsed < Duration::from_millis(20),
            "barge-in took {:?}, expected < 20ms",
            elapsed
        );
        assert!(
            sink.chunks().is_empty(),
            "audio queue must clear immediately"
        );
        assert!(
            !echo_guard.is_speaking(),
            "echo guard must clear immediately"
        );

        // Wait past the in-flight worker delay and confirm stale audio was dropped.
        tokio::time::sleep(Duration::from_millis(220)).await;
        assert!(
            sink.chunks().is_empty(),
            "stale in-flight chunks from cancelled generation must be discarded"
        );

        ctrl.shutdown().await;
    }

    #[cfg(unix)]
    #[test]
    fn synthesize_and_test_tts_and_setup_verify_with_mock_worker() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("cli.log");
        let script = write_mock_worker_script(dir.path(), 0, &log_path);
        let launch = TtsWorkerLaunchSpec::custom("/bin/sh", vec![script.to_string_lossy().into()]);

        let cfg = TtsConfig {
            enabled: true,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };

        let setup = setup_and_verify_tts(&cfg, false, Some(&launch)).expect("setup verify");
        assert!(setup.worker_verified);
        assert_eq!(
            setup.worker_ready.as_ref().map(|r| r.mode.as_str()),
            Some("dual_ref")
        );

        let wav_out = dir.path().join("out.wav");
        let report = synthesize_and_test_tts(
            &cfg,
            "Build 53 passed cleanly. 这是第53个测试。",
            false,
            Some(&wav_out),
            Some(&launch),
        )
        .expect("synthesize test");
        assert_eq!(report.clauses.len(), 2);
        assert_eq!(report.clauses[0].language, ClauseLanguage::En);
        assert_eq!(report.clauses[0].route, "ref-en");
        assert_eq!(report.clauses[1].language, ClauseLanguage::Zh);
        assert_eq!(report.clauses[1].route, "ref-zh");
        assert!(wav_out.is_file());
        assert_eq!(report.total_samples, 16);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn prewarm_respects_enabled_flag_reclaims_on_idle_and_surfaces_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("prewarm.log");
        let script = write_mock_worker_script(dir.path(), 0, &log_path);
        let launch = TtsWorkerLaunchSpec::custom("/bin/sh", vec![script.to_string_lossy().into()]);

        // Starts disabled: prewarm() must remain a zero-RAM no-op.
        let cfg = TtsConfig {
            enabled: false,
            idle_unload_secs: 1,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(RecordingAudioSink::new(Arc::clone(&echo_guard)));
        let ctrl =
            TtsController::with_sink_and_launcher(cfg, Arc::clone(&echo_guard), sink, Some(launch));

        ctrl.prewarm();
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(!ctrl.is_worker_loaded(), "muted prewarm must not spawn");

        // Enabling + prewarm() spawns worker cleanly, settles loading=false, and still
        // auto-unloads after `idle_unload_secs` when no turn speaks.
        ctrl.set_enabled(true);
        ctrl.prewarm();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !ctrl.is_worker_loaded() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ctrl.is_worker_loaded(), "prewarm should load worker");
        assert!(!ctrl.is_loading());
        let status = ctrl.subscribe_status().borrow().clone();
        assert_eq!(status.error_seq, 0);
        assert!(status.last_error.is_none());

        let unload_deadline = Instant::now() + Duration::from_secs(4);
        while ctrl.is_worker_loaded() && Instant::now() < unload_deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            !ctrl.is_worker_loaded(),
            "pre-warmed idle worker should unload after idle_unload_secs"
        );
        ctrl.shutdown().await;

        // Slow startup cancelled by shutdown aborts promptly without surfacing an error.
        let slow_script = dir.path().join("slow_worker.sh");
        std::fs::write(&slow_script, "#!/bin/sh\nsleep 30\n").expect("write slow worker");
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&slow_script, std::fs::Permissions::from_mode(0o755))
                .expect("chmod slow worker");
        }
        let slow_launch =
            TtsWorkerLaunchSpec::custom("/bin/sh", vec![slow_script.to_string_lossy().into()]);
        let slow_cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };
        let slow_echo = Arc::new(TtsEchoGuard::new());
        let slow_sink = Arc::new(RecordingAudioSink::new(Arc::clone(&slow_echo)));
        let slow_ctrl = TtsController::with_sink_and_launcher(
            slow_cfg,
            slow_echo,
            slow_sink,
            Some(slow_launch),
        );
        let mut slow_status_rx = slow_ctrl.subscribe_status();
        slow_ctrl.prewarm();
        let load_deadline = Instant::now() + Duration::from_secs(3);
        while !slow_status_rx.borrow().loading && Instant::now() < load_deadline {
            let _ = tokio::time::timeout(Duration::from_millis(50), slow_status_rx.changed()).await;
        }
        assert!(
            slow_status_rx.borrow().loading,
            "expected loading=true while slow worker starts"
        );
        let cancel_t0 = Instant::now();
        slow_ctrl.shutdown().await;
        assert!(
            cancel_t0.elapsed() < Duration::from_secs(2),
            "shutdown should abort cold-starting worker promptly, took {:?}",
            cancel_t0.elapsed()
        );
        let slow_final = slow_status_rx.borrow().clone();
        assert!(!slow_final.loading);
        assert_eq!(slow_final.error_seq, 0);
        assert!(slow_final.last_error.is_none());

        // Failing worker must surface error_seq + last_error instead of failing silently.
        let bad_script = dir.path().join("failing_worker.sh");
        std::fs::write(
            &bad_script,
            "#!/bin/sh\necho '{\"type\":\"error\",\"fatal\":true,\"message\":\"mock startup boom\"}'\nexit 1\n",
        )
        .expect("write bad worker");
        {
            use std::os::unix::fs::PermissionsExt as _;
            std::fs::set_permissions(&bad_script, std::fs::Permissions::from_mode(0o755))
                .expect("chmod bad worker");
        }
        let bad_launch =
            TtsWorkerLaunchSpec::custom("/bin/sh", vec![bad_script.to_string_lossy().into()]);
        let bad_cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };
        let bad_echo = Arc::new(TtsEchoGuard::new());
        let bad_sink = Arc::new(RecordingAudioSink::new(Arc::clone(&bad_echo)));
        let bad_ctrl =
            TtsController::with_sink_and_launcher(bad_cfg, bad_echo, bad_sink, Some(bad_launch));
        let mut status_rx = bad_ctrl.subscribe_status();
        bad_ctrl.prewarm();

        let err_deadline = Instant::now() + Duration::from_secs(5);
        while status_rx.borrow().error_seq == 0 && Instant::now() < err_deadline {
            let _ = tokio::time::timeout(Duration::from_millis(100), status_rx.changed()).await;
        }
        let st = status_rx.borrow().clone();
        assert_eq!(st.error_seq, 1);
        assert!(!st.loading);
        assert!(
            st.last_error
                .as_deref()
                .is_some_and(|m| m.contains("mock startup boom")),
            "expected startup error in status, got {st:?}"
        );
        bad_ctrl.shutdown().await;
    }

    #[test]
    fn embedded_worker_script_matches_pilot_ref_clone_signature() {
        let ref_branch = OMNIVOICE_WORKER_SCRIPT
            .split("if ref_slot is not None:")
            .nth(1)
            .and_then(|rest| rest.split("else:").next())
            .expect("ref_slot branch");
        assert!(ref_branch.contains("ref_tokens=ref_slot[\"tokens\"]"));
        assert!(ref_branch.contains("ref_text=ref_slot[\"text\"]"));
        assert!(
            !ref_branch.contains("language="),
            "cloned ref path should leave OmniVoice language unset (None) like tts-pilot"
        );
    }

    #[cfg(unix)]
    #[test]
    fn embedded_worker_script_bounds_and_clears_mlx_cache_across_lifecycle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let script_path = dir.path().join("omnivoice_worker.py");
        std::fs::write(&script_path, OMNIVOICE_WORKER_SCRIPT).expect("write worker script");

        let voice_dir = dir.path().join("voice");
        std::fs::create_dir_all(&voice_dir).expect("create voice dir");
        std::fs::write(voice_dir.join("ref_en.wav"), b"RIFF").expect("write dummy ref clip");
        std::fs::write(
            voice_dir.join("voice-refs.json"),
            r#"{"en":{"file":"ref_en.wav","text":"hello reference"}}"#,
        )
        .expect("write voice-refs.json");

        let write_stubs = |root: &Path, legacy_metal_only: bool| {
            let mlx_dir = root.join("mlx");
            let omni_dir = root.join("mlx_audio/tts/models/omnivoice");
            std::fs::create_dir_all(&mlx_dir).expect("create mlx stub dir");
            std::fs::create_dir_all(&omni_dir).expect("create mlx_audio stub dir");
            std::fs::write(mlx_dir.join("__init__.py"), "").expect("write mlx init");
            std::fs::write(root.join("mlx_audio/__init__.py"), "").expect("write mlx_audio init");
            std::fs::write(root.join("mlx_audio/tts/__init__.py"), "").expect("write tts init");
            std::fs::write(root.join("mlx_audio/tts/models/__init__.py"), "")
                .expect("write models init");
            std::fs::write(omni_dir.join("__init__.py"), "").expect("write omnivoice init");

            let cache_api = if legacy_metal_only {
                r#"
class _Metal:
    @staticmethod
    def set_cache_limit(n):
        _rec(f"metal.set_cache_limit:{n}")

    @staticmethod
    def clear_cache():
        _rec("metal.clear_cache")

metal = _Metal()
"#
            } else {
                r#"
def set_cache_limit(n):
    _rec(f"set_cache_limit:{n}")

def clear_cache():
    global _clear_calls
    _clear_calls += 1
    live_refs = sum(1 for r in _tracked_audio_refs if r() is not None)
    _rec(f"clear_cache:live_audio={live_refs}")
    if os.environ.get("MLX_FAIL_CLEAR_ON_CALL") == str(_clear_calls):
        raise RuntimeError("mock clear_cache boom")
"#
            };

            std::fs::write(
                mlx_dir.join("core.py"),
                format!(
                    r#"import os
import weakref

_clear_calls = 0
_tracked_audio_refs = []

def _track_audio(obj):
    _tracked_audio_refs.append(weakref.ref(obj))

def _rec(evt):
    with open(os.environ["MLX_EVENT_LOG"], "a", encoding="utf-8") as fh:
        fh.write(evt + "\n")

def eval(x):
    _rec(f"eval:{{x}}")
{cache_api}
"#
                ),
            )
            .expect("write mlx/core.py");

            std::fs::write(
                mlx_dir.join("nn.py"),
                r#"from mlx.core import _rec

class Linear:
    pass

def quantize(backbone, group_size=64, bits=4, class_predicate=None):
    _rec(f"quantize:{bits}:{group_size}")
"#,
            )
            .expect("write mlx/nn.py");

            std::fs::write(
                root.join("numpy.py"),
                r#"import struct

float32 = "float32"

class _Arr:
    def __init__(self, vals, base=None):
        self._vals = list(vals)
        self.base = base
        self.size = len(self._vals)

    def reshape(self, *_args):
        return _Arr(self._vals, base=self.base)

    def __mul__(self, scale):
        return _Arr([v * scale for v in self._vals])

    def astype(self, _dtype):
        return _Arr([int(round(v)) for v in self._vals])

    def tobytes(self):
        return b"".join(struct.pack("<h", max(-32768, min(32767, int(v)))) for v in self._vals)

def asarray(vals, dtype=None):
    return _Arr(vals, base=vals)

def clip(arr, lo, hi):
    return _Arr([max(lo, min(hi, v)) for v in arr._vals])

def rint(arr):
    return _Arr([round(v) for v in arr._vals])
"#,
            )
            .expect("write numpy.py");

            std::fs::write(
                root.join("mlx_audio/tts/utils.py"),
                r#"from types import SimpleNamespace
from mlx.core import _rec, _track_audio

class _AudioBuf(list):
    pass

class _FakeModel:
    sample_rate = 24000
    backbone = "backbone"
    audio_tokenizer = "tok"

    def parameters(self):
        return "model_params"

    def generate(self, **kwargs):
        text = kwargs.get("text", "")
        _rec(f"generate:{text}")
        if text == "BOOM":
            raise RuntimeError("mock synth boom")
        buf = _AudioBuf([0.25, -0.25])
        _track_audio(buf)
        yield SimpleNamespace(audio=buf, sample_rate=24000, real_time_factor=0.15)

def load_model(model_id):
    _rec(f"load_model:{model_id}")
    return _FakeModel()
"#,
            )
            .expect("write mlx_audio/tts/utils.py");

            std::fs::write(
                omni_dir.join("utils.py"),
                r#"from mlx.core import _rec

def create_voice_clone_prompt(path, tokenizer=None):
    _rec("create_voice_clone_prompt")
    return "ref_tokens"
"#,
            )
            .expect("write omnivoice/utils.py");
        };

        // 1. Modern MLX top-level `mx.set_cache_limit` / `mx.clear_cache` across startup,
        //    voice ref loading, successful synthesis, and failed synthesis (`finally:` path).
        let stub_dir = dir.path().join("stubs_modern");
        let log_path = dir.path().join("events_modern.log");
        write_stubs(&stub_dir, false);

        let mut child = Command::new("python3")
            .arg("-u")
            .arg(&script_path)
            .arg("--model")
            .arg("mock-omnivoice")
            .arg("--voice-dir")
            .arg(&voice_dir)
            .env("PYTHONPATH", &stub_dir)
            .env("MLX_EVENT_LOG", &log_path)
            // Force clear_cache() to raise on the 4th call (after failed synth) to verify
            // finally isolates cache-clear failures instead of killing the persistent worker.
            .env("MLX_FAIL_CLEAR_ON_CALL", "4")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .expect("spawn python3 worker with modern stubs");

        {
            let mut stdin = child.stdin.take().expect("stdin");
            writeln!(
                stdin,
                r#"{{"type":"synthesize","id":1,"generation":1,"text":"hello","language":"en"}}"#
            )
            .expect("write synth ok");
            writeln!(
                stdin,
                r#"{{"type":"synthesize","id":2,"generation":1,"text":"BOOM","language":"en"}}"#
            )
            .expect("write synth err");
            writeln!(stdin, r#"{{"type":"ping"}}"#).expect("write ping");
            writeln!(stdin, r#"{{"type":"shutdown"}}"#).expect("write shutdown");
        }

        let output = child.wait_with_output().expect("wait modern worker");
        assert!(
            output.status.success(),
            "worker exited with {:?}, stderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        let frames: Vec<serde_json::Value> = String::from_utf8_lossy(&output.stdout)
            .lines()
            .map(|l| serde_json::from_str(l).expect("valid worker JSON frame"))
            .collect();
        let types: Vec<&str> = frames
            .iter()
            .filter_map(|v| v.get("type").and_then(|t| t.as_str()))
            .collect();
        assert_eq!(
            types,
            vec!["ready", "audio", "done", "error", "pong", "bye"]
        );

        let events: Vec<String> = std::fs::read_to_string(&log_path)
            .expect("read modern event log")
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(
            events,
            vec![
                "set_cache_limit:268435456",
                "load_model:mock-omnivoice",
                "quantize:4:64",
                "eval:model_params",
                "clear_cache:live_audio=0",
                "create_voice_clone_prompt",
                "eval:ref_tokens",
                "clear_cache:live_audio=0",
                "generate:hello",
                "clear_cache:live_audio=0",
                "generate:BOOM",
                "clear_cache:live_audio=0",
            ]
        );
        let stderr_text = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr_text.contains("warning: MLX clear_cache() failed: mock clear_cache boom"),
            "expected clear_cache warning on stderr, got: {stderr_text}"
        );

        // 2. Legacy MLX fallback (`mx.metal.set_cache_limit` / `mx.metal.clear_cache`).
        let legacy_dir = dir.path().join("stubs_legacy");
        let legacy_log = dir.path().join("events_legacy.log");
        write_stubs(&legacy_dir, true);

        let legacy_out = Command::new("python3")
            .arg("-u")
            .arg(&script_path)
            .arg("--model")
            .arg("mock-omnivoice")
            .arg("--verify-only")
            .env("PYTHONPATH", &legacy_dir)
            .env("MLX_EVENT_LOG", &legacy_log)
            .output()
            .expect("run legacy verify-only worker");
        assert!(
            legacy_out.status.success(),
            "legacy verify-only failed: {}",
            String::from_utf8_lossy(&legacy_out.stderr)
        );
        let legacy_events: Vec<String> = std::fs::read_to_string(&legacy_log)
            .expect("read legacy event log")
            .lines()
            .map(String::from)
            .collect();
        assert_eq!(
            legacy_events,
            vec![
                "metal.set_cache_limit:268435456",
                "load_model:mock-omnivoice",
                "quantize:4:64",
                "eval:model_params",
                "metal.clear_cache",
            ]
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn async_audio_sink_errors_surface_through_tts_status() {
        struct ErroringAudioSink {
            echo_guard: Arc<TtsEchoGuard>,
            cb: Mutex<Option<AudioOutputErrorCallback>>,
        }

        impl AudioOutputSink for ErroringAudioSink {
            fn enqueue(&self, samples: Vec<f32>, _sample_rate: u32) -> Result<(), CopilotError> {
                if !samples.is_empty()
                    && let Ok(guard) = self.cb.lock()
                    && let Some(cb) = guard.as_ref()
                {
                    cb("no macOS audio output device available".into());
                }
                Ok(())
            }
            fn flush_immediately(&self) {
                self.echo_guard.set_speaking(false);
            }
            fn is_playing(&self) -> bool {
                false
            }
            fn wait_until_drained(&self, _cancel: &AtomicBool) {}
            fn echo_guard(&self) -> Arc<TtsEchoGuard> {
                Arc::clone(&self.echo_guard)
            }
            fn set_error_callback(&self, cb: AudioOutputErrorCallback) {
                if let Ok(mut guard) = self.cb.lock() {
                    *guard = Some(cb);
                }
            }
        }

        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("sink_err.log");
        let script = write_mock_worker_script(dir.path(), 0, &log_path);
        let launch = TtsWorkerLaunchSpec::custom("/bin/sh", vec![script.to_string_lossy().into()]);
        let cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(ErroringAudioSink {
            echo_guard: Arc::clone(&echo_guard),
            cb: Mutex::new(None),
        });
        let ctrl =
            TtsController::with_sink_and_launcher(cfg, echo_guard, sink.clone(), Some(launch));
        let status_rx = ctrl.subscribe_status();
        assert_eq!(status_rx.borrow().error_seq, 0);

        // Trigger a full synthesis turn where the audio sink fires its async error callback
        // during `enqueue()`. `run_tts_coordinator` must NOT wipe `last_error` when
        // `synthesize_clause` subsequently returns `Ok`.
        let turn = ctrl.begin_turn();
        turn.push_delta("Audio sink error must survive synthesis completion.");
        turn.finish(None);

        let deadline = Instant::now() + Duration::from_secs(5);
        while status_rx.borrow().error_seq == 0 && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // Give coordinator a beat to finish post-synthesis `Ok` handling.
        tokio::time::sleep(Duration::from_millis(50)).await;

        let st = status_rx.borrow().clone();
        assert_eq!(st.error_seq, 1);
        assert_eq!(
            st.last_error.as_deref(),
            Some("no macOS audio output device available")
        );
        ctrl.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn tts_status_tracks_synthesizing_and_clears_on_barge_in_and_flush() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("synth_status.log");
        // 300ms delay per clause so we can observe `synthesizing = true` deterministically.
        let script = write_mock_worker_script(dir.path(), 300, &log_path);
        let launch = TtsWorkerLaunchSpec::custom("/bin/sh", vec![script.to_string_lossy().into()]);
        let cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(RecordingAudioSink::new(Arc::clone(&echo_guard)));
        let ctrl =
            TtsController::with_sink_and_launcher(cfg, echo_guard, sink.clone(), Some(launch));
        let status_rx = ctrl.subscribe_status();
        assert!(!ctrl.is_synthesizing());
        assert!(!ctrl.is_active());

        // `TtsTurnStream::flush()` enqueues a partial clause immediately without closing the stream.
        let turn = ctrl.begin_turn();
        turn.push_delta("First spoken sentence without trailing punctuation");
        turn.flush();
        assert!(
            ctrl.is_synthesizing(),
            "enqueuing a clause must mark synthesizing=true immediately"
        );
        assert!(ctrl.is_active());

        // Barge-in immediately clears synthesizing & active without muting tts.enabled.
        ctrl.barge_in();
        assert!(!ctrl.is_synthesizing());
        assert!(!ctrl.is_active());
        assert!(ctrl.is_enabled(), "barge_in must keep tts.enabled = true");
        assert!(!status_rx.borrow().synthesizing);

        // A subsequent turn synthesizes cleanly and clears synthesizing once idle.
        let turn2 = ctrl.begin_turn();
        turn2.push_delta("Second spoken sentence.");
        turn2.finish(None);
        assert!(ctrl.is_synthesizing());

        let deadline = Instant::now() + Duration::from_secs(5);
        while (sink.chunks().is_empty() || ctrl.is_synthesizing()) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            !sink.chunks().is_empty(),
            "second turn should produce audio after barge-in"
        );
        assert!(
            !ctrl.is_synthesizing(),
            "synthesizing must return to false once queue drains"
        );
        ctrl.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn supersede_ephemeral_drops_queued_and_in_flight_ephemeral_while_preserving_final() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("supersede.log");
        // 180 ms worker delay so ephemeral synthesis is still in-flight when superseded.
        let script = write_mock_worker_script(dir.path(), 180, &log_path);
        let launch = TtsWorkerLaunchSpec::custom("/bin/sh", vec![script.to_string_lossy().into()]);
        let cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            ack_max_age_ms: 5_000,
            progress_cooldown_secs: 0,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(RecordingAudioSink::new(Arc::clone(&echo_guard)));
        let ctrl =
            TtsController::with_sink_and_launcher(cfg, echo_guard, sink.clone(), Some(launch));

        // Pre-warm worker so ephemeral ack is eligible.
        ctrl.prewarm();
        let warm_deadline = Instant::now() + Duration::from_secs(5);
        while !ctrl.is_worker_loaded() && Instant::now() < warm_deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(ctrl.is_worker_loaded());

        let turn = ctrl.begin_turn();
        assert!(turn.push_ephemeral_ack("Checking Air right now."));
        // Give coordinator a moment to pop the ephemeral clause into worker synthesis.
        tokio::time::sleep(Duration::from_millis(40)).await;
        // Tool finished fast: supersede ephemeral ack and stream final answer.
        turn.supersede_ephemeral();
        turn.push_delta("Air is online and healthy.");
        turn.finish(None);

        // Wait until final clause synthesizes and enqueues audio.
        let deadline = Instant::now() + Duration::from_secs(5);
        while (sink.chunks().is_empty() || ctrl.is_synthesizing()) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        // Only the final clause should have enqueued PCM (mock emits 1 chunk per clause).
        assert_eq!(
            sink.chunks().len(),
            1,
            "superseded in-flight ephemeral PCM must be dropped while Final clause plays"
        );
        let log = std::fs::read_to_string(&log_path).expect("read worker log");
        assert!(
            log.contains("Air is online and healthy."),
            "final clause must be synthesized: {log}"
        );
        ctrl.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn user_barge_in_silences_ephemeral_and_final_while_next_turn_plays() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("barge_ephemeral.log");
        let script = write_mock_worker_script(dir.path(), 120, &log_path);
        let launch = TtsWorkerLaunchSpec::custom("/bin/sh", vec![script.to_string_lossy().into()]);
        let cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(RecordingAudioSink::new(Arc::clone(&echo_guard)));
        let ctrl =
            TtsController::with_sink_and_launcher(cfg, echo_guard, sink.clone(), Some(launch));

        ctrl.prewarm();
        let warm_deadline = Instant::now() + Duration::from_secs(5);
        while !ctrl.is_worker_loaded() && Instant::now() < warm_deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let turn1 = ctrl.begin_turn();
        assert!(turn1.push_ephemeral_ack("Checking status now."));
        turn1.push_delta("Final answer that should stay muted after barge-in.");
        ctrl.barge_in();
        turn1.finish(None);

        tokio::time::sleep(Duration::from_millis(220)).await;
        assert!(
            sink.chunks().is_empty(),
            "user barge_in must silence both Ephemeral and Final clauses for turn 1"
        );

        let turn2 = ctrl.begin_turn();
        turn2.push_delta("Fresh turn plays normally.");
        turn2.finish(None);
        let deadline = Instant::now() + Duration::from_secs(5);
        while (sink.chunks().is_empty() || ctrl.is_synthesizing()) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(sink.chunks().len(), 1);
        ctrl.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn ephemeral_ack_respects_cold_worker_staleness_ttl_cooldown_and_dedup() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("ephemeral_rules.log");
        // 300 ms delay exceeds ack_max_age_ms=200 to verify staleness drop.
        let script = write_mock_worker_script(dir.path(), 300, &log_path);
        let launch = TtsWorkerLaunchSpec::custom("/bin/sh", vec![script.to_string_lossy().into()]);
        let cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            ack_max_age_ms: 200,
            progress_cooldown_secs: 60,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(RecordingAudioSink::new(Arc::clone(&echo_guard)));
        let ctrl =
            TtsController::with_sink_and_launcher(cfg, echo_guard, sink.clone(), Some(launch));

        // 1. Cold worker: push_ephemeral_ack must skip without spawning worker.
        let cold_turn = ctrl.begin_turn();
        assert!(!cold_turn.push_ephemeral_ack("Checking now."));
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(
            !ctrl.is_worker_loaded(),
            "cold-worker ephemeral ack must never trigger a cold worker spawn"
        );

        // 2. Warm worker: cooldown throttles rapid acks, priority bypasses cooldown,
        //    and stale synthesis exceeding ack_max_age_ms (200 ms vs 300 ms delay) is dropped.
        ctrl.prewarm();
        let warm_deadline = Instant::now() + Duration::from_secs(5);
        while !ctrl.is_worker_loaded() && Instant::now() < warm_deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let warm_turn = ctrl.begin_turn();
        assert!(warm_turn.push_ephemeral_ack("Checking your screen."));
        assert!(
            !warm_turn.push_ephemeral_ack("Running another step."),
            "progress_cooldown_secs must throttle rapid non-priority acks"
        );
        assert!(
            warm_turn.push_ephemeral_ack_priority("Approval needed to run a command."),
            "priority approval cue must bypass progress_cooldown_secs"
        );

        // Wait past the 300 ms synthesis delay; ack_max_age_ms=200 drops stale ephemeral audio.
        tokio::time::sleep(Duration::from_millis(700)).await;
        assert!(
            sink.chunks().is_empty(),
            "ephemeral clause older than ack_max_age_ms must be dropped before audio enqueue"
        );

        // 3. Dedup with cooldown = 0 suppresses identical normalized ack text.
        let dedup_cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            ack_max_age_ms: 5_000,
            progress_cooldown_secs: 0,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };
        dedup_cfg.validate().expect("valid");
        ctrl.update_config(dedup_cfg);
        let dedup_turn = ctrl.begin_turn();
        assert!(dedup_turn.push_ephemeral_ack("Working on that."));
        assert!(
            !dedup_turn.push_ephemeral_ack("working on that!"),
            "normalized duplicate ack must be suppressed"
        );
        assert!(dedup_turn.push_ephemeral_ack("Checking T3."));

        ctrl.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn mark_streamed_ack_and_controller_supersede_preserve_earlier_final_clauses() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("streamed_ack.log");
        // 160 ms delay so clauses remain queued/in-flight while demoting & superseding.
        let script = write_mock_worker_script(dir.path(), 160, &log_path);
        let launch = TtsWorkerLaunchSpec::custom("/bin/sh", vec![script.to_string_lossy().into()]);
        let cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            ack_max_age_ms: 5_000,
            progress_cooldown_secs: 60,
            voice_dir: dir.path().to_path_buf(),
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(RecordingAudioSink::new(Arc::clone(&echo_guard)));
        let ctrl =
            TtsController::with_sink_and_launcher(cfg, echo_guard, sink.clone(), Some(launch));

        ctrl.prewarm();
        let warm_deadline = Instant::now() + Duration::from_secs(5);
        while !ctrl.is_worker_loaded() && Instant::now() < warm_deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(ctrl.is_worker_loaded());

        // Scenario A: Pre-tool Final display clause (seq=1) MUST NOT be dropped when a later
        // approval cue (seq=2) is superseded by TtsController::supersede_ephemeral().
        let turn1 = ctrl.begin_turn();
        turn1.push_delta("Keeping this committed final sentence.");
        turn1.flush();
        turn1.commit_final_segment();
        assert!(turn1.push_ephemeral_ack_priority("Approval needed to run a command."));
        // Immediately supersede the approval cue at controller level (simulating Allow/Deny).
        ctrl.supersede_ephemeral();
        turn1.finish(None);

        let deadline = Instant::now() + Duration::from_secs(5);
        while (sink.chunks().is_empty() || ctrl.is_synthesizing()) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            sink.chunks().len(),
            1,
            "committed Final clause (seq=1) must play while superseded approval cue (seq=2) is dropped"
        );
        let log1 = std::fs::read_to_string(&log_path).expect("read log");
        assert!(log1.contains("Keeping this committed final sentence."));
        assert!(
            !log1.contains("Approval needed to run a command."),
            "queued approval cue should be cancelled before synthesis: {log1}"
        );

        // Scenario B: mark_streamed_ack demotes a streamed pre-tool ack so supersede_ephemeral
        // drops it before playback, and rapid 2nd streamed ack is throttled by cooldown.
        sink.flush_immediately();
        let turn2 = ctrl.begin_turn();
        assert!(!turn2.has_accepted_ack());
        turn2.push_delta("Checking Air status now.");
        turn2.flush();
        assert!(
            turn2.mark_streamed_ack("Checking Air status now."),
            "first streamed ack should be accepted and demoted"
        );
        assert!(turn2.has_accepted_ack());
        // Fast tool completes -> supersede the demoted streamed ack before synthesis finishes.
        turn2.supersede_ephemeral();

        // A rapid second streamed ack within cooldown is rejected and superseded immediately,
        // while `has_accepted_ack()` remains true because an earlier ack was accepted.
        turn2.push_delta("Checking Pro status now.");
        turn2.flush();
        assert!(
            !turn2.mark_streamed_ack("Checking Pro status now."),
            "second streamed ack within cooldown must be throttled and dropped"
        );
        assert!(turn2.has_accepted_ack());

        // Final post-tool answer plays cleanly.
        turn2.push_delta("Both hosts are healthy.");
        turn2.finish(None);

        let deadline2 = Instant::now() + Duration::from_secs(5);
        while (sink.chunks().is_empty() || ctrl.is_synthesizing()) && Instant::now() < deadline2 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            sink.chunks().len(),
            1,
            "only the post-tool Final clause should enqueue audio after demoted/throttled acks are dropped"
        );
        let log2 = std::fs::read_to_string(&log_path).expect("read log 2");
        assert!(log2.contains("Both hosts are healthy."));

        // Scenario C: Cold-worker rejection leaves `has_accepted_ack()` false so callers
        // know nothing actually spoke yet and may still arm a fallback timer once warm.
        let cold_ctrl = TtsController::with_sink_and_launcher(
            TtsConfig {
                enabled: true,
                idle_unload_secs: 60,
                voice_dir: dir.path().to_path_buf(),
                ..TtsConfig::default()
            },
            Arc::new(TtsEchoGuard::new()),
            Arc::new(RecordingAudioSink::new(Arc::new(TtsEchoGuard::new()))),
            Some(TtsWorkerLaunchSpec::custom(
                "/bin/sh",
                vec![script.to_string_lossy().into()],
            )),
        );
        let cold_turn = cold_ctrl.begin_turn();
        assert!(!cold_turn.mark_streamed_ack("Checking Air now."));
        assert!(
            !cold_turn.has_accepted_ack(),
            "cold-worker drop must leave has_accepted_ack() false"
        );
        cold_ctrl.shutdown().await;

        // Scenario D: Non-speakable pre-tool segment (zero enqueued clauses) must return false
        // from mark_streamed_ack without poisoning cooldown/has_accepted_ack.
        let turn_empty = ctrl.begin_turn();
        turn_empty.push_delta("https://example.com/only-a-url");
        turn_empty.flush();
        assert!(
            !turn_empty.mark_streamed_ack("https://example.com/only-a-url"),
            "empty/non-speakable segment must not be treated as an accepted ack"
        );
        assert!(!turn_empty.has_accepted_ack());

        // Scenario E: discard_unclassified_segment (FallbackOnly/Off) cancels stray streamed
        // pre-tool speech without recording cooldown/dedup, so a subsequent push_ephemeral_ack
        // still plays cleanly, and a rejected mark_streamed_ack never cancels an earlier active
        // ephemeral cue.
        sink.flush_immediately();
        let turn_fb = ctrl.begin_turn();
        turn_fb.push_delta("Running that command.");
        turn_fb.flush();
        turn_fb.discard_unclassified_segment();
        assert!(
            !turn_fb.has_accepted_ack(),
            "discard_unclassified_segment must not poison has_accepted_ack"
        );
        assert!(
            turn_fb.push_ephemeral_ack("Running that command."),
            "fallback ack after discard_unclassified_segment must not be blocked by cooldown or dedup"
        );
        // A rapid stray LLM segment rejected by cooldown must not cancel the active fallback cue!
        turn_fb.push_delta("Stray rapid segment.");
        turn_fb.flush();
        assert!(
            !turn_fb.mark_streamed_ack("Stray rapid segment."),
            "rapid streamed ack within cooldown should be rejected"
        );
        let deadline3 = Instant::now() + Duration::from_secs(5);
        while (sink.chunks().is_empty() || ctrl.is_synthesizing()) && Instant::now() < deadline3 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(
            sink.chunks().len(),
            1,
            "rejected mark_streamed_ack must not cancel an unrelated earlier ephemeral cue"
        );
        // After all clauses finish, EphemeralSeqOverrides must have been pruned back to empty.
        assert!(
            !ctrl.has_ephemeral_overrides.load(Ordering::Acquire),
            "completed/cancelled seq overrides must be pruned without requiring barge_in"
        );

        ctrl.shutdown().await;
    }

    #[test]
    fn launch_spec_prefers_persistent_venv_and_falls_back_to_ephemeral_uv() {
        let dir = tempfile::tempdir().expect("tempdir");
        let venv_dir = dir.path().join("tts-venv");
        let cfg = TtsConfig {
            uv_bin: PathBuf::from("/usr/local/bin/uv"),
            venv_dir: Some(venv_dir.clone()),
            python_version: "3.12".to_string(),
            voice_dir: dir.path().join("voice"),
            ..TtsConfig::default()
        };

        // Absent venv -> falls back cleanly to ephemeral `uv run --python ... --with ...`.
        let absent_inspection = inspect_tts_venv(&venv_dir);
        assert!(!absent_inspection.venv_ready);
        assert_eq!(absent_inspection.launch_mode, "uv_ephemeral_fallback");
        assert_eq!(absent_inspection.venv_dir, venv_dir);

        let fallback = TtsWorkerLaunchSpec::from_config(&cfg);
        assert_eq!(fallback.program, PathBuf::from("/usr/local/bin/uv"));
        assert_eq!(
            fallback.prefix_args,
            vec![
                "run",
                "--python",
                "3.12",
                "--with",
                "mlx-audio",
                "--with",
                "soundfile",
                "python",
                "-u",
            ]
        );
        assert!(fallback.script_path_override.is_none());

        // Present persistent venv Python -> launches `<venv_python> -u <script>` directly.
        let venv_python = tts_venv_python_path(&venv_dir);
        std::fs::create_dir_all(venv_python.parent().expect("python parent"))
            .expect("create venv bin dir");
        std::fs::write(&venv_python, "#!/bin/sh\n").expect("write stub venv python");

        let ready_inspection = inspect_tts_venv(&venv_dir);
        assert!(ready_inspection.venv_ready);
        assert_eq!(ready_inspection.launch_mode, "persistent_venv");
        assert_eq!(ready_inspection.python_path, venv_python);

        let direct = TtsWorkerLaunchSpec::from_config(&cfg);
        assert_eq!(direct.program, venv_python);
        assert_eq!(direct.prefix_args, vec!["-u"]);
        assert!(direct.script_path_override.is_none());
    }

    #[test]
    fn setup_check_only_is_non_mutating_for_absent_and_ready_venv() {
        let dir = tempfile::tempdir().expect("tempdir");
        let voice_dir = dir.path().join("voice-never-created");
        let venv_dir = dir.path().join("tts-venv");
        let cfg = TtsConfig {
            uv_bin: PathBuf::from("/nonexistent/uv"),
            venv_dir: Some(venv_dir.clone()),
            voice_dir: voice_dir.clone(),
            ..TtsConfig::default()
        };

        let absent = setup_and_verify_tts_with_options(
            &cfg,
            TtsSetupOptions {
                skip_model_download: false,
                check_only: true,
                force_venv: false,
            },
            None,
        )
        .expect("check-only with absent venv should succeed");
        assert!(absent.check_only);
        assert!(absent.skipped_model_download);
        assert!(!absent.venv_ready);
        assert!(!absent.venv_provisioned);
        assert_eq!(absent.venv_dir, venv_dir);
        assert_eq!(absent.launch_mode, "uv_ephemeral_fallback");
        assert!(!absent.worker_verified);
        assert!(
            !voice_dir.exists(),
            "--check-only must not create voice_dir"
        );
        assert!(!venv_dir.exists(), "--check-only must not create venv_dir");

        // Provision a stub persistent venv Python on disk and re-run `--check-only`.
        let venv_python = tts_venv_python_path(&venv_dir);
        std::fs::create_dir_all(venv_python.parent().expect("python parent"))
            .expect("create venv bin dir");
        std::fs::write(&venv_python, "#!/bin/sh\n").expect("write stub venv python");

        let ready = setup_and_verify_tts_with_options(
            &cfg,
            TtsSetupOptions {
                skip_model_download: false,
                check_only: true,
                force_venv: false,
            },
            None,
        )
        .expect("check-only with ready venv should succeed");
        assert!(ready.check_only);
        assert!(ready.venv_ready);
        assert!(!ready.venv_provisioned);
        assert_eq!(ready.launch_mode, "persistent_venv");
        assert!(!voice_dir.exists(), "--check-only must stay non-mutating");
    }

    #[cfg(unix)]
    #[test]
    fn setup_provisions_skips_when_ready_repairs_missing_imports_and_rebuilds_on_force() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().expect("tempdir");
        let uv_log = dir.path().join("uv.log");
        let venv_dir = dir.path().join("tts-venv");
        let voice_dir = dir.path().join("voice");
        let fake_uv = dir.path().join("fake-uv");

        let uv_script = format!(
            r#"#!/bin/sh
set -eu
printf '%s\n' "$*" >> "{log}"
case "${{1:-}}" in
  --version)
    echo "uv 0.99.0-mock"
    exit 0
    ;;
  venv)
    target=""
    for arg in "$@"; do
      target="$arg"
    done
    mkdir -p "$target/bin"
    cat > "$target/bin/python" <<'PY'
#!/bin/sh
if [ "${{1:-}}" = "-c" ]; then
  if [ -f "$(dirname "$0")/../.packages_installed" ]; then
    exit 0
  fi
  exit 1
fi
echo '{{"type":"ready","model":"mock-omnivoice","sample_rate":24000,"refs_loaded":[],"mode":"voice_design","load_ms":3}}'
exit 0
PY
    chmod 755 "$target/bin/python"
    rm -f "$target/.packages_installed"
    exit 0
    ;;
  pip)
    py_path=""
    prev=""
    for arg in "$@"; do
      if [ "$prev" = "--python" ]; then
        py_path="$arg"
      fi
      prev="$arg"
    done
    touch "$(dirname "$py_path")/../.packages_installed"
    exit 0
    ;;
esac
exit 1
"#,
            log = uv_log.display(),
        );
        std::fs::write(&fake_uv, uv_script).expect("write fake uv");
        std::fs::set_permissions(&fake_uv, std::fs::Permissions::from_mode(0o755))
            .expect("chmod fake uv");

        let cfg = TtsConfig {
            uv_bin: fake_uv,
            venv_dir: Some(venv_dir.clone()),
            voice_dir,
            python_version: "3.12".to_string(),
            ..TtsConfig::default()
        };

        // 1. Fresh install creates venv, installs mlx-audio + soundfile, and verifies via venv python.
        let first = setup_and_verify_tts_with_options(&cfg, TtsSetupOptions::default(), None)
            .expect("initial setup");
        assert!(first.uv_available);
        assert!(first.venv_ready);
        assert!(first.venv_provisioned);
        assert_eq!(first.launch_mode, "persistent_venv");
        assert!(first.worker_verified);
        let log1 = std::fs::read_to_string(&uv_log).expect("read uv log 1");
        assert!(log1.contains("venv --no-project --python 3.12"));
        assert!(log1.contains("pip install --python"));
        assert!(log1.contains("mlx-audio soundfile"));

        // 2. Subsequent setup when imports succeed skips both `uv venv` and `uv pip install`.
        std::fs::write(&uv_log, "").expect("reset log");
        let second = setup_and_verify_tts_with_options(&cfg, TtsSetupOptions::default(), None)
            .expect("idempotent setup");
        assert!(second.venv_ready);
        assert!(!second.venv_provisioned);
        assert!(second.worker_verified);
        let log2 = std::fs::read_to_string(&uv_log).expect("read uv log 2");
        assert!(
            !log2.contains("venv "),
            "should skip uv venv when ready: {log2}"
        );
        assert!(
            !log2.contains("pip install"),
            "should skip uv pip install when imports succeed: {log2}"
        );

        // 3. Missing package import triggers `uv pip install` repair without wiping venv.
        std::fs::remove_file(venv_dir.join(".packages_installed")).expect("simulate missing pkg");
        std::fs::write(&uv_log, "").expect("reset log");
        let repaired = setup_and_verify_tts_with_options(&cfg, TtsSetupOptions::default(), None)
            .expect("repair setup");
        assert!(repaired.venv_ready);
        assert!(repaired.venv_provisioned);
        let log3 = std::fs::read_to_string(&uv_log).expect("read uv log 3");
        assert!(
            !log3.contains("venv "),
            "repair should reuse existing venv: {log3}"
        );
        assert!(
            log3.contains("pip install --python"),
            "repair should run uv pip install: {log3}"
        );

        // 4. `--force` clears and recreates the venv and reinstalls packages.
        std::fs::write(&uv_log, "").expect("reset log");
        let forced = setup_and_verify_tts_with_options(
            &cfg,
            TtsSetupOptions {
                skip_model_download: false,
                check_only: false,
                force_venv: true,
            },
            None,
        )
        .expect("forced setup");
        assert!(forced.venv_ready);
        assert!(forced.venv_provisioned);
        let log4 = std::fs::read_to_string(&uv_log).expect("read uv log 4");
        assert!(
            log4.contains("venv --no-project --python 3.12 --clear"),
            "force must pass --clear when venv exists: {log4}"
        );
        assert!(log4.contains("pip install --python"));

        // 5. Already import-ready venv verifies cleanly even when `uv` is unavailable.
        let no_uv_cfg = TtsConfig {
            uv_bin: PathBuf::from("/nonexistent/uv"),
            ..cfg.clone()
        };
        let verified_without_uv =
            setup_and_verify_tts_with_options(&no_uv_cfg, TtsSetupOptions::default(), None)
                .expect("ready venv should verify without uv");
        assert!(!verified_without_uv.uv_available);
        assert!(verified_without_uv.venv_ready);
        assert!(!verified_without_uv.venv_provisioned);
        assert!(verified_without_uv.worker_verified);

        // 6. `force_venv` combined with `skip_model_download` or `check_only` is rejected.
        assert!(matches!(
            setup_and_verify_tts_with_options(
                &cfg,
                TtsSetupOptions {
                    skip_model_download: true,
                    check_only: false,
                    force_venv: true,
                },
                None,
            ),
            Err(CopilotError::InvalidInput(_))
        ));

        // 7. Failed `uv pip install` during fresh provisioning cleans up the partial venv
        //    so launch resolution falls back to ephemeral `uv` instead of crashing.
        let failing_uv = dir.path().join("failing-uv");
        std::fs::write(
            &failing_uv,
            r#"#!/bin/sh
set -eu
case "${1:-}" in
  --version) echo "uv 0.99.0-mock"; exit 0 ;;
  venv)
    target=""
    for arg in "$@"; do target="$arg"; done
    mkdir -p "$target/bin"
    printf '#!/bin/sh\nexit 1\n' > "$target/bin/python"
    chmod 755 "$target/bin/python"
    exit 0
    ;;
  pip)
    echo "network unreachable" >&2
    exit 1
    ;;
esac
exit 1
"#,
        )
        .expect("write failing uv");
        std::fs::set_permissions(&failing_uv, std::fs::Permissions::from_mode(0o755))
            .expect("chmod failing uv");

        let failed_venv_dir = dir.path().join("failed-tts-venv");
        let failing_cfg = TtsConfig {
            uv_bin: failing_uv,
            venv_dir: Some(failed_venv_dir.clone()),
            voice_dir: dir.path().join("voice-fail"),
            ..TtsConfig::default()
        };
        assert!(
            setup_and_verify_tts_with_options(&failing_cfg, TtsSetupOptions::default(), None)
                .is_err()
        );
        assert!(
            !failed_venv_dir.exists(),
            "failed fresh venv creation must clean up partial directory"
        );
        assert!(!inspect_tts_venv(&failed_venv_dir).venv_ready);
        assert_eq!(
            TtsWorkerLaunchSpec::from_config(&failing_cfg).program,
            failing_cfg.uv_bin
        );

        // 8. An interrupted venv carrying the incomplete marker is treated as not ready.
        let interrupted_dir = dir.path().join("interrupted-tts-venv");
        let interrupted_py = tts_venv_python_path(&interrupted_dir);
        std::fs::create_dir_all(interrupted_py.parent().unwrap()).expect("mkdir");
        std::fs::write(&interrupted_py, "#!/bin/sh\n").expect("write py");
        std::fs::write(
            interrupted_dir.join(TTS_VENV_INCOMPLETE_MARKER),
            b"provisioning\n",
        )
        .expect("write incomplete marker");
        let interrupted_cfg = TtsConfig {
            venv_dir: Some(interrupted_dir.clone()),
            ..cfg
        };
        assert!(!inspect_tts_venv(&interrupted_dir).venv_ready);
        assert_eq!(
            TtsWorkerLaunchSpec::from_config(&interrupted_cfg).program,
            interrupted_cfg.uv_bin
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn silence_current_flushes_active_audio_without_invalidating_inflight_turn() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("mock.log");
        let script = write_mock_worker_script(dir.path(), 0, &log_path);
        let cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(RecordingAudioSink::new(Arc::clone(&echo_guard)));
        let launch = TtsWorkerLaunchSpec::custom(script, Vec::new());
        let ctrl = TtsController::with_sink_and_launcher(
            cfg,
            Arc::clone(&echo_guard),
            sink.clone(),
            Some(launch),
        );

        // Start a Copilot turn and speak its first clause (trailing space closes the `.` boundary).
        let turn = ctrl.begin_turn();
        let initial_gen = ctrl.current_generation();
        turn.push_delta("First spoken clause ready. ");
        let deadline1 = Instant::now() + Duration::from_secs(5);
        while (sink.chunks().is_empty() || ctrl.is_synthesizing()) && Instant::now() < deadline1 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!sink.chunks().is_empty(), "first clause should play");
        assert!(echo_guard.is_speaking());

        // `silence_current` (used by StartDictation/StartVoiceInput) must immediately flush
        // active audio and clear echo_guard WITHOUT bumping `generation`.
        ctrl.silence_current();
        assert_eq!(
            ctrl.current_generation(),
            initial_gen,
            "silence_current must not invalidate the in-flight turn generation"
        );
        assert!(!echo_guard.is_speaking());
        assert!(sink.chunks().is_empty());

        // A subsequent spoken clause from the SAME in-flight turn must still play!
        turn.push_delta("Second clause from the same turn.");
        turn.finish(None);
        let deadline2 = Instant::now() + Duration::from_secs(5);
        while sink.chunks().is_empty() && Instant::now() < deadline2 {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            !sink.chunks().is_empty(),
            "in-flight turn must still speak after silence_current"
        );

        ctrl.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn playback_paused_defers_reply_during_dictation_without_tripping_echo_guard() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("mock.log");
        let script = write_mock_worker_script(dir.path(), 0, &log_path);
        let cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(RecordingAudioSink::new(Arc::clone(&echo_guard)));
        let launch = TtsWorkerLaunchSpec::custom(script, Vec::new());
        let ctrl = TtsController::with_sink_and_launcher(
            cfg,
            Arc::clone(&echo_guard),
            sink.clone(),
            Some(launch),
        );

        // Pre-warm worker so resume latency is immediate and deterministic.
        ctrl.prewarm();
        let warm_dl = Instant::now() + Duration::from_secs(5);
        while !ctrl.is_worker_loaded() && Instant::now() < warm_dl {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(ctrl.is_worker_loaded());

        // 1. Copilot turn starts, then user activates standalone dictation (`StartDictation`).
        let turn = ctrl.begin_turn();
        ctrl.set_playback_paused(true);
        ctrl.silence_current();
        assert!(ctrl.is_playback_paused());

        // 2. Copilot finishes replying while dictation is still active.
        turn.push_delta("Deferred Copilot answer after dictation.");
        turn.finish(None);

        // Hold for 250 ms while dictation is active: audio MUST NOT play and echo_guard MUST
        // stay silent so CpalMicSource never mutes the user's dictation microphone.
        tokio::time::sleep(Duration::from_millis(250)).await;
        assert!(
            sink.chunks().is_empty(),
            "TTS must defer playback while dictation is active"
        );
        assert!(
            !echo_guard.is_speaking(),
            "TtsEchoGuard must remain silent while playback is paused for dictation"
        );
        assert!(
            !ctrl.is_synthesizing(),
            "synthesizing status must remain false while playback is paused"
        );

        // 3. Dictation returns to Idle -> unpause playback -> deferred reply plays automatically!
        ctrl.set_playback_paused(false);
        let resume_dl = Instant::now() + Duration::from_secs(5);
        while sink.chunks().is_empty() && Instant::now() < resume_dl {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            !sink.chunks().is_empty(),
            "deferred reply must automatically play once dictation ends"
        );

        ctrl.shutdown().await;
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn prewarm_runs_while_paused_and_barge_in_discards_deferred_clauses() {
        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("mock.log");
        let script = write_mock_worker_script(dir.path(), 0, &log_path);
        let cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(RecordingAudioSink::new(Arc::clone(&echo_guard)));
        let launch = TtsWorkerLaunchSpec::custom(script, Vec::new());
        let ctrl = TtsController::with_sink_and_launcher(
            cfg,
            Arc::clone(&echo_guard),
            sink.clone(),
            Some(launch),
        );

        // Pause playback (simulating StartVoiceInput) and request prewarm while paused.
        ctrl.set_playback_paused(true);
        ctrl.prewarm();
        let warm_dl = Instant::now() + Duration::from_secs(5);
        while !ctrl.is_worker_loaded() && Instant::now() < warm_dl {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            ctrl.is_worker_loaded(),
            "background prewarm must complete even while playback is paused"
        );

        // Queue a deferred clause for turn 1, then trigger barge_in (e.g. AutoSubmit of turn 2).
        let turn1 = ctrl.begin_turn();
        turn1.push_delta("Old deferred turn reply.");
        turn1.finish(None);
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(sink.chunks().is_empty());

        ctrl.barge_in();
        ctrl.set_playback_paused(false);
        tokio::time::sleep(Duration::from_millis(180)).await;
        assert!(
            sink.chunks().is_empty(),
            "barge_in must discard deferred clauses from the interrupted turn"
        );

        // Turn 2 after unpause speaks normally.
        let turn2 = ctrl.begin_turn();
        turn2.push_delta("Fresh reply after barge-in.");
        turn2.finish(None);
        let play_dl = Instant::now() + Duration::from_secs(5);
        while sink.chunks().is_empty() && Instant::now() < play_dl {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(!sink.chunks().is_empty(), "turn 2 must play normally");

        ctrl.shutdown().await;
    }

    #[cfg(unix)]
    #[test]
    fn hf_cache_inspection_migration_and_worker_env_wiring() {
        use std::os::unix::fs::{PermissionsExt as _, symlink};

        let dir = tempfile::tempdir().expect("tempdir");
        let model = "mlx-community/OmniVoice-bf16";
        let persistent_dir = dir.path().join("persistent-hf-cache");
        let legacy_dir = dir.path().join("legacy-hf-cache");

        // 1. Both absent -> uncached and non-mutating.
        let empty = inspect_tts_model_cache_with_legacy(model, &persistent_dir, Some(&legacy_dir));
        assert!(!empty.model_cached);
        assert!(!empty.legacy_cached);
        assert_eq!(empty.snapshot_path, None);
        assert!(!persistent_dir.exists());

        // 2. Populate realistic HF Hub snapshot in legacy dir with relative symlink into blobs/.
        let repo_dir = legacy_dir.join(hf_repo_cache_dir_name(model));
        let blobs_dir = repo_dir.join("blobs");
        let refs_dir = repo_dir.join("refs");
        let snap_dir = repo_dir.join("snapshots").join("abc123def");
        std::fs::create_dir_all(&blobs_dir).expect("mkdir blobs");
        std::fs::create_dir_all(&refs_dir).expect("mkdir refs");
        std::fs::create_dir_all(&snap_dir).expect("mkdir snap");
        std::fs::write(blobs_dir.join("blob_cfg"), r#"{"model_type":"omnivoice"}"#)
            .expect("write blob");
        std::fs::write(refs_dir.join("main"), "abc123def\n").expect("write ref");
        symlink("../../blobs/blob_cfg", snap_dir.join("config.json")).expect("symlink config");

        let legacy_only =
            inspect_tts_model_cache_with_legacy(model, &persistent_dir, Some(&legacy_dir));
        assert!(!legacy_only.model_cached);
        assert!(legacy_only.legacy_cached);
        assert_eq!(legacy_only.legacy_snapshot_path, Some(snap_dir.clone()));

        // `--check-only` must report cache status without mutating either dir.
        let check_cfg = TtsConfig {
            model: model.to_string(),
            hf_cache_dir: Some(persistent_dir.clone()),
            venv_dir: Some(dir.path().join("tts-venv")),
            voice_dir: dir.path().join("voice"),
            uv_bin: PathBuf::from("/nonexistent/uv"),
            ..TtsConfig::default()
        };
        let check_report = setup_and_verify_tts_with_options(
            &check_cfg,
            TtsSetupOptions {
                skip_model_download: false,
                check_only: true,
                force_venv: false,
            },
            None,
        )
        .expect("check-only setup");
        assert_eq!(check_report.model_cache.cache_dir, persistent_dir);
        assert!(!check_report.model_cache.model_cached);
        assert!(!persistent_dir.exists());

        // 3. Migration moves legacy repo into persistent dir and keeps relative symlinks valid.
        let (effective_dir, migrated) =
            prepare_tts_hf_cache_dir(model, &persistent_dir, Some(&legacy_dir));
        assert_eq!(effective_dir, persistent_dir);
        assert!(migrated, "first prepare must migrate legacy snapshot");
        let migrated_insp =
            inspect_tts_model_cache_with_legacy(model, &persistent_dir, Some(&legacy_dir));
        assert!(migrated_insp.model_cached);
        assert!(!migrated_insp.legacy_cached);
        let migrated_snap = migrated_insp.snapshot_path.expect("migrated snapshot path");
        assert_eq!(
            std::fs::read_to_string(migrated_snap.join("config.json")).expect("read via symlink"),
            r#"{"model_type":"omnivoice"}"#
        );

        // Second prepare is an idempotent no-op.
        let (effective_dir2, migrated2) =
            prepare_tts_hf_cache_dir(model, &persistent_dir, Some(&legacy_dir));
        assert_eq!(effective_dir2, persistent_dir);
        assert!(!migrated2);

        // 4. Local directory model path reports cached directly without HF repo layout.
        let local_model_dir = dir.path().join("local-omnivoice");
        std::fs::create_dir_all(&local_model_dir).expect("mkdir local model");
        let local_insp = inspect_tts_model_cache_with_legacy(
            &local_model_dir.to_string_lossy(),
            &persistent_dir,
            Some(&legacy_dir),
        );
        assert!(local_insp.model_cached);
        assert_eq!(local_insp.snapshot_path, Some(local_model_dir));

        // 5. Worker spawn passes `HF_HUB_CACHE` set to `cfg.effective_hf_cache_dir()`.
        let env_log = dir.path().join("hf_env.log");
        let env_script = dir.path().join("log_hf_env_worker.sh");
        std::fs::write(
            &env_script,
            format!(
                "#!/bin/sh\nprintf '%s' \"${{HF_HUB_CACHE:-}}\" > \"{}\"\necho '{{\"type\":\"ready\",\"model\":\"mock\",\"sample_rate\":24000,\"refs_loaded\":[],\"mode\":\"voice_design\",\"load_ms\":1}}'\n",
                env_log.display()
            ),
        )
        .expect("write env script");
        std::fs::set_permissions(&env_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod env script");
        let custom_launch =
            TtsWorkerLaunchSpec::custom("/bin/sh", vec![env_script.to_string_lossy().into()]);
        let worker = TtsWorkerProcess::spawn(&check_cfg, Some(&custom_launch), true, None)
            .expect("spawn env-logging worker");
        worker.shutdown();
        let observed_hf_cache = std::fs::read_to_string(&env_log).expect("read env log");
        assert_eq!(
            PathBuf::from(observed_hf_cache),
            persistent_dir,
            "worker process must receive HF_HUB_CACHE matching effective_hf_cache_dir()"
        );
    }

    #[cfg(unix)]
    #[test]
    fn omnivoice_worker_resolves_offline_first_and_falls_back_on_cache_miss() {
        let dir = tempfile::tempdir().expect("tempdir");
        let worker_path = dir.path().join("omnivoice_worker.py");
        std::fs::write(&worker_path, OMNIVOICE_WORKER_SCRIPT).expect("write worker script");
        let local_model_dir = dir.path().join("local-model");
        std::fs::create_dir_all(&local_model_dir).expect("mkdir local model");

        let harness = r#"
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

worker_path = Path(sys.argv[1])
local_dir = Path(sys.argv[2])

spec = importlib.util.spec_from_file_location("omnivoice_worker", worker_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

# 1. Existing local directory bypasses snapshot_download completely.
calls = []
def fail_download(*args, **kwargs):
    calls.append((args, kwargs))
    raise AssertionError("snapshot_download must not be called for local dir")

resolved, source = mod.resolve_model_path(str(local_dir), snapshot_download_fn=fail_download)
assert resolved == str(local_dir.resolve()), resolved
assert source == "local_dir", source
assert calls == [], calls

# 2. Cached HF repo ID uses local_files_only=True ONLY (no network call).
hit_calls = []
def cache_hit_download(repo_id, *, local_files_only=False):
    hit_calls.append((repo_id, local_files_only))
    if local_files_only:
        return "/tmp/cached-snapshot-path"
    raise AssertionError("online download must not run on cache hit")

resolved, source = mod.resolve_model_path(
    "mlx-community/OmniVoice-bf16",
    snapshot_download_fn=cache_hit_download,
)
assert resolved == "/tmp/cached-snapshot-path", resolved
assert source == "local_cache", source
assert hit_calls == [("mlx-community/OmniVoice-bf16", True)], hit_calls

# 3. Cache miss (LocalEntryNotFoundError) falls back to local_files_only=False.
class FakeLocalEntryNotFoundError(OSError):
    pass

miss_calls = []
def cache_miss_download(repo_id, *, local_files_only=False):
    miss_calls.append((repo_id, local_files_only))
    if local_files_only:
        raise FakeLocalEntryNotFoundError("not in local cache")
    return "/tmp/downloaded-snapshot-path"

resolved, source = mod.resolve_model_path(
    "mlx-community/OmniVoice-bf16",
    snapshot_download_fn=cache_miss_download,
    local_entry_not_found_exc=(FakeLocalEntryNotFoundError,),
)
assert resolved == "/tmp/downloaded-snapshot-path", resolved
assert source == "online_download", source
assert miss_calls == [
    ("mlx-community/OmniVoice-bf16", True),
    ("mlx-community/OmniVoice-bf16", False),
], miss_calls

# 4. Non-cache-miss errors propagate without silently retrying online.
err_calls = []
def unexpected_error_download(repo_id, *, local_files_only=False):
    err_calls.append((repo_id, local_files_only))
    raise RuntimeError("corrupted cache")

try:
    mod.resolve_model_path(
        "mlx-community/OmniVoice-bf16",
        snapshot_download_fn=unexpected_error_download,
        local_entry_not_found_exc=(FakeLocalEntryNotFoundError,),
    )
    raise AssertionError("expected RuntimeError to propagate")
except RuntimeError as exc:
    assert "corrupted cache" in str(exc)
assert err_calls == [("mlx-community/OmniVoice-bf16", True)], err_calls

# 5. End-to-end main() passes resolved local snapshot path to load_model() with HF_HUB_CACHE.
stub_site = worker_path.parent / "stub_site"
(stub_site / "mlx").mkdir(parents=True, exist_ok=True)
(stub_site / "mlx_audio" / "tts").mkdir(parents=True, exist_ok=True)
(stub_site / "huggingface_hub").mkdir(parents=True, exist_ok=True)
(stub_site / "numpy.py").write_text("", encoding="utf-8")
(stub_site / "mlx" / "__init__.py").write_text("", encoding="utf-8")
(stub_site / "mlx" / "core.py").write_text(
    "def set_cache_limit(_n): pass\ndef clear_cache(): pass\ndef eval(_x): pass\n",
    encoding="utf-8",
)
(stub_site / "mlx" / "nn.py").write_text(
    "class Linear: pass\ndef quantize(*args, **kwargs): pass\n",
    encoding="utf-8",
)
(stub_site / "huggingface_hub" / "__init__.py").write_text(
    f"""import os
def snapshot_download(repo_id, *, local_files_only=False):
    assert local_files_only is True, f"expected offline-first local_files_only=True, got {{local_files_only}}"
    assert os.environ.get("HF_HUB_CACHE") == {str(worker_path.parent / "hf-cache")!r}
    return {str(local_dir)!r}
""",
    encoding="utf-8",
)
(stub_site / "huggingface_hub" / "errors.py").write_text(
    "class LocalEntryNotFoundError(OSError): pass\n",
    encoding="utf-8",
)
(stub_site / "mlx_audio" / "__init__.py").write_text("", encoding="utf-8")
(stub_site / "mlx_audio" / "tts" / "__init__.py").write_text("", encoding="utf-8")
(stub_site / "mlx_audio" / "tts" / "utils.py").write_text(
    f"""class _Model:
    backbone = object()
    sample_rate = 24000
    def parameters(self): return []
def load_model(path):
    assert path == {str(local_dir)!r}, f"load_model must receive resolved local snapshot path, got {{path!r}}"
    return _Model()
""",
    encoding="utf-8",
)
env = os.environ.copy()
env["PYTHONPATH"] = str(stub_site) + os.pathsep + env.get("PYTHONPATH", "")
env["HF_HUB_CACHE"] = str(worker_path.parent / "hf-cache")
proc = subprocess.run(
    [sys.executable, "-u", str(worker_path), "--model", "mlx-community/OmniVoice-bf16", "--verify-only"],
    env=env,
    capture_output=True,
    text=True,
    check=False,
)
assert proc.returncode == 0, f"worker failed: rc={proc.returncode} stderr={proc.stderr} stdout={proc.stdout}"
ready = json.loads(proc.stdout.strip().splitlines()[-1])
assert ready["type"] == "ready", ready
assert ready["model"] == "mlx-community/OmniVoice-bf16", ready
"#;

        // Prefer `uv run --no-project python` when `uv` is available; fall back to `python3`
        // for Linux CI runners that ship system Python without `uv`.
        let uv_bin = TtsConfig::default().uv_bin;
        let has_uv = Command::new(&uv_bin)
            .arg("--version")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|s| s.success());
        let output = if has_uv {
            Command::new(&uv_bin)
                .args(["run", "--no-project", "python", "-c", harness])
                .arg(&worker_path)
                .arg(&local_model_dir)
                .output()
                .expect("execute omnivoice_worker.py test via uv run")
        } else {
            Command::new("python3")
                .args(["-c", harness])
                .arg(&worker_path)
                .arg(&local_model_dir)
                .output()
                .expect("execute omnivoice_worker.py test via python3")
        };
        assert!(
            output.status.success(),
            "omnivoice_worker.py offline-first test failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn turn_metrics_and_loading_pill_stay_accurate_during_cold_load_and_warm_synth() {
        use std::os::unix::fs::PermissionsExt as _;

        let dir = tempfile::tempdir().expect("tempdir");
        let log_path = dir.path().join("slow_cold_metrics.log");
        let sample_bytes: Vec<u8> = [1000i16, 2000, -1000, -2000, 500, -500, 250, -250]
            .into_iter()
            .flat_map(i16::to_le_bytes)
            .collect();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&sample_bytes);
        let slow_startup_script = dir.path().join("slow_startup_worker.sh");
        std::fs::write(
            &slow_startup_script,
            format!(
                r#"#!/bin/sh
sleep 0.35
echo '{{"type":"ready","model":"mock-omnivoice","sample_rate":24000,"refs_loaded":["en"],"mode":"partial_ref","load_ms":350}}'
while IFS= read -r line; do
  printf '%s\n' "$line" >> "{log}"
  case "$line" in
    *'"type":"shutdown"'*)
      echo '{{"type":"bye"}}'
      exit 0
      ;;
    *'"type":"synthesize"'*)
      id=$(printf '%s' "$line" | sed -n 's/.*"id":\([0-9]*\).*/\1/p')
      gen=$(printf '%s' "$line" | sed -n 's/.*"generation":\([0-9]*\).*/\1/p')
      printf '{{"type":"audio","id":%s,"generation":%s,"route":"ref-en","sample_rate":24000,"encoding":"pcm_i16le","samples":8,"pcm_b64":"{b64}","rtf":0.2,"gen_ms":5}}\n' "$id" "$gen"
      printf '{{"type":"done","id":%s,"generation":%s,"route":"ref-en","total_samples":8,"total_ms":5}}\n' "$id" "$gen"
      ;;
  esac
done
"#,
                log = log_path.display(),
                b64 = b64,
            ),
        )
        .expect("write slow startup script");
        std::fs::set_permissions(&slow_startup_script, std::fs::Permissions::from_mode(0o755))
            .expect("chmod slow startup script");

        let cfg = TtsConfig {
            enabled: true,
            idle_unload_secs: 60,
            hf_cache_dir: Some(dir.path().join("hf-cache")),
            ..TtsConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let sink = Arc::new(RecordingAudioSink::new(Arc::clone(&echo_guard)));
        let launch = TtsWorkerLaunchSpec::custom(slow_startup_script, Vec::new());
        let ctrl = TtsController::with_sink_and_launcher(
            cfg,
            Arc::clone(&echo_guard),
            sink.clone(),
            Some(launch),
        );

        // 1. Trigger cold prewarm and wait until `status.loading == true`.
        let status_rx = ctrl.subscribe_status();
        ctrl.prewarm();
        let loading_dl = Instant::now() + Duration::from_secs(2);
        while !status_rx.borrow().loading && Instant::now() < loading_dl {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        assert!(ctrl.is_loading(), "worker should be loading during prewarm");
        assert!(!ctrl.is_synthesizing());

        // 2. Submit Turn 1 while worker is loading:
        //    - `tts_loading_at_submit` must be true
        //    - `enqueue_clause` must NOT flip `synthesizing = true` while `loading = true`!
        let submit1 = Instant::now();
        let turn1 = ctrl.begin_turn_at(submit1);
        turn1.push_delta("First clause queued while worker is still loading. ");
        turn1.finish(None);

        assert!(
            ctrl.is_loading(),
            "worker should still be loading right after enqueue"
        );
        assert!(
            !ctrl.is_synthesizing(),
            "enqueue_clause must keep synthesizing=false while loading=true so HUD stays on Loading…"
        );
        let during_load = turn1.metrics_snapshot();
        assert!(during_load.tts_loading_at_submit);
        assert_eq!(during_load.tts_clauses_enqueued, 1);
        assert_eq!(during_load.tts_clauses_synthesized, 0);
        assert_eq!(during_load.first_audio_ms, None);

        // 3. Wait for cold load + synthesis to complete; verify Turn 1 metrics recorded.
        let synth_dl = Instant::now() + Duration::from_secs(5);
        while (turn1.metrics_snapshot().tts_clauses_synthesized < 1 || ctrl.is_synthesizing())
            && Instant::now() < synth_dl
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let after_turn1 = turn1.metrics_snapshot();
        assert!(after_turn1.tts_loading_at_submit);
        assert_eq!(after_turn1.tts_clauses_enqueued, 1);
        assert_eq!(after_turn1.tts_clauses_synthesized, 1);
        assert!(
            after_turn1.first_audio_ms.is_some(),
            "first_audio_ms must be recorded once first non-empty PCM chunk is enqueued"
        );
        assert!(
            after_turn1.first_audio_ms.unwrap() >= 150,
            "first_audio_ms should reflect cold-load delay (got {:?})",
            after_turn1.first_audio_ms
        );

        // 4. Turn 2 on warm worker: `tts_loading_at_submit` is false, 2 clauses enqueued & synthesized.
        let submit2 = Instant::now();
        let turn2 = ctrl.begin_turn_at(submit2);
        turn2.push_delta("Warm clause number one is ready. ");
        turn2.push_delta("Warm clause number two is also ready.");
        turn2.finish(None);

        let warm_dl = Instant::now() + Duration::from_secs(5);
        while (turn2.metrics_snapshot().tts_clauses_synthesized < 2 || ctrl.is_synthesizing())
            && Instant::now() < warm_dl
        {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let after_turn2 = turn2.metrics_snapshot();
        assert!(!after_turn2.tts_loading_at_submit);
        assert_eq!(after_turn2.tts_clauses_enqueued, 2);
        assert_eq!(after_turn2.tts_clauses_synthesized, 2);
        assert!(after_turn2.first_audio_ms.is_some());

        ctrl.shutdown().await;
    }
}
