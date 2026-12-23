//! Local SenseVoice INT8 + Silero VAD ONNX model discovery, validation, and
//! provisioning into `~/.local/share/agent-desktop/models/` (`#![forbid(unsafe_code)]`).

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use serde::{Deserialize, Serialize};

use crate::types::{
    CopilotError, DEFAULT_STT_SENSEVOICE_DIR_NAME, DEFAULT_STT_SILERO_VAD_FILE_NAME,
};

/// Official GitHub release archive for SenseVoice multilingual INT8 ONNX (`zh/en/ja/ko/yue`).
pub const SENSEVOICE_ARCHIVE_URL: &str = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2";

/// Official GitHub release artifact for Silero VAD ONNX.
pub const SILERO_VAD_URL: &str =
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx";

/// Canonical on-disk paths for the SenseVoice INT8 + Silero VAD model files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SttModelPaths {
    pub models_dir: PathBuf,
    pub sensevoice_dir: PathBuf,
    pub sensevoice_model: PathBuf,
    pub sensevoice_tokens: PathBuf,
    pub silero_vad_model: PathBuf,
}

impl SttModelPaths {
    /// Resolve expected SenseVoice + Silero VAD file paths under `models_dir`.
    #[must_use]
    pub fn from_dir(models_dir: &Path) -> Self {
        let sensevoice_dir = models_dir.join(DEFAULT_STT_SENSEVOICE_DIR_NAME);
        Self {
            models_dir: models_dir.to_path_buf(),
            sensevoice_model: sensevoice_dir.join("model.int8.onnx"),
            sensevoice_tokens: sensevoice_dir.join("tokens.txt"),
            sensevoice_dir,
            silero_vad_model: models_dir.join(DEFAULT_STT_SILERO_VAD_FILE_NAME),
        }
    }
}

/// Read-only inspection report for local SenseVoice + Silero VAD ONNX model files.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SttModelInspection {
    pub models_dir: PathBuf,
    pub models_dir_exists: bool,
    pub sensevoice_model_path: PathBuf,
    pub sensevoice_tokens_path: PathBuf,
    pub silero_vad_path: PathBuf,
    pub sensevoice_ready: bool,
    pub silero_vad_ready: bool,
    pub all_ready: bool,
    pub sensevoice_model_bytes: u64,
    pub silero_vad_bytes: u64,
    pub local_stt_compiled: bool,
    pub warnings: Vec<String>,
}

/// Whether this binary was built with the `local-stt` (`sherpa-onnx`) feature enabled.
#[must_use]
pub const fn is_local_stt_compiled() -> bool {
    cfg!(feature = "local-stt")
}

/// Inspect `models_dir` without creating or modifying any files.
#[must_use]
pub fn inspect_stt_models(models_dir: &Path) -> SttModelInspection {
    let paths = SttModelPaths::from_dir(models_dir);
    let models_dir_exists = models_dir.is_dir();

    let sv_model_bytes = file_len_if_regular(&paths.sensevoice_model).unwrap_or(0);
    let sv_tokens_bytes = file_len_if_regular(&paths.sensevoice_tokens).unwrap_or(0);
    let vad_bytes = file_len_if_regular(&paths.silero_vad_model).unwrap_or(0);

    let sensevoice_ready = sv_model_bytes > 0 && sv_tokens_bytes > 0;
    let silero_vad_ready = vad_bytes > 0;
    let all_ready = sensevoice_ready && silero_vad_ready;
    let local_stt_compiled = is_local_stt_compiled();

    let mut warnings = Vec::new();
    if !local_stt_compiled {
        warnings.push(
            "binary built without `--features local-stt`; rebuild with `./packaging/macos/build-app.sh --copilot` (or `--features local-stt`) to enable on-device SenseVoice decoding"
                .to_string(),
        );
    }
    if !sensevoice_ready {
        warnings.push(format!(
            "SenseVoice INT8 model missing under {} (run `desktop copilot voice setup`)",
            paths.sensevoice_dir.display()
        ));
    }
    if !silero_vad_ready {
        warnings.push(format!(
            "Silero VAD model missing at {} (run `desktop copilot voice setup`)",
            paths.silero_vad_model.display()
        ));
    }

    SttModelInspection {
        models_dir: paths.models_dir,
        models_dir_exists,
        sensevoice_model_path: paths.sensevoice_model,
        sensevoice_tokens_path: paths.sensevoice_tokens,
        silero_vad_path: paths.silero_vad_model,
        sensevoice_ready,
        silero_vad_ready,
        all_ready,
        sensevoice_model_bytes: sv_model_bytes,
        silero_vad_bytes: vad_bytes,
        local_stt_compiled,
        warnings,
    }
}

/// Provision SenseVoice INT8 + Silero VAD ONNX models into `models_dir` if missing.
///
/// Downloads directly from the official `k2-fsa/sherpa-onnx` GitHub release URLs via
/// `curl` and extracts atomically with `tar -xjf`, verifying non-empty target files.
/// Pass `skip_download = true` to inspect without network access.
pub fn setup_and_verify_stt_models(
    models_dir: &Path,
    skip_download: bool,
) -> Result<SttModelInspection, CopilotError> {
    if models_dir.as_os_str().is_empty() {
        return Err(CopilotError::Config(
            "stt.models_dir must not be empty".into(),
        ));
    }
    std::fs::create_dir_all(models_dir).map_err(|err| {
        CopilotError::Stt(format!(
            "failed creating STT models directory {}: {err}",
            models_dir.display()
        ))
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(models_dir, std::fs::Permissions::from_mode(0o700));
    }

    let initial = inspect_stt_models(models_dir);
    if skip_download || initial.all_ready {
        return Ok(initial);
    }

    let paths = SttModelPaths::from_dir(models_dir);
    if !initial.sensevoice_ready {
        download_and_extract_sensevoice(models_dir, &paths)?;
    }
    if !initial.silero_vad_ready {
        download_file_atomic(SILERO_VAD_URL, &paths.silero_vad_model)?;
    }

    let verified = inspect_stt_models(models_dir);
    if !verified.all_ready {
        return Err(CopilotError::Stt(format!(
            "STT model verification failed after download under {}: {}",
            models_dir.display(),
            verified.warnings.join("; ")
        )));
    }
    Ok(verified)
}

fn download_and_extract_sensevoice(
    models_dir: &Path,
    paths: &SttModelPaths,
) -> Result<(), CopilotError> {
    let pid = std::process::id();
    let archive_path = models_dir.join(format!(".sensevoice.{pid}.tar.bz2"));
    let staging_root = models_dir.join(format!(".sensevoice-staging.{pid}"));
    let _ = std::fs::remove_dir_all(&staging_root);
    std::fs::create_dir_all(&staging_root).map_err(|err| {
        CopilotError::Stt(format!(
            "failed creating staging directory {}: {err}",
            staging_root.display()
        ))
    })?;

    let result = (|| -> Result<(), CopilotError> {
        download_file_atomic(SENSEVOICE_ARCHIVE_URL, &archive_path)?;

        let output = Command::new("tar")
            .arg("-xjf")
            .arg(&archive_path)
            .arg("-C")
            .arg(&staging_root)
            .stdin(Stdio::null())
            .output()
            .map_err(|err| {
                CopilotError::Stt(format!(
                    "failed running `tar -xjf` to extract SenseVoice archive: {err}"
                ))
            })?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(CopilotError::Stt(format!(
                "extracting SenseVoice archive failed ({}): {}",
                output.status,
                stderr.trim()
            )));
        }

        let staged_paths = SttModelPaths::from_dir(&staging_root);
        if file_len_if_regular(&staged_paths.sensevoice_model).unwrap_or(0) == 0
            || file_len_if_regular(&staged_paths.sensevoice_tokens).unwrap_or(0) == 0
        {
            return Err(CopilotError::Stt(format!(
                "extracted SenseVoice archive is missing model.int8.onnx or tokens.txt under {}",
                staged_paths.sensevoice_dir.display()
            )));
        }

        // Atomically replace target directory only after verifying complete extraction so an
        // interrupted extract never leaves a truncated `model.int8.onnx` marked ready.
        if paths.sensevoice_dir.exists() {
            std::fs::remove_dir_all(&paths.sensevoice_dir).map_err(|err| {
                CopilotError::Stt(format!(
                    "failed clearing stale SenseVoice directory {}: {err}",
                    paths.sensevoice_dir.display()
                ))
            })?;
        }
        std::fs::rename(&staged_paths.sensevoice_dir, &paths.sensevoice_dir).map_err(|err| {
            CopilotError::Stt(format!(
                "failed moving staged SenseVoice directory into {}: {err}",
                paths.sensevoice_dir.display()
            ))
        })?;
        Ok(())
    })();

    let _ = std::fs::remove_file(&archive_path);
    let _ = std::fs::remove_dir_all(&staging_root);
    result
}

fn download_file_atomic(url: &str, dest: &Path) -> Result<(), CopilotError> {
    let parent = dest.parent().ok_or_else(|| {
        CopilotError::Stt(format!("destination has no parent dir: {}", dest.display()))
    })?;
    std::fs::create_dir_all(parent).map_err(|err| {
        CopilotError::Stt(format!(
            "failed creating parent directory {}: {err}",
            parent.display()
        ))
    })?;
    let file_name = dest
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("artifact");
    let tmp_path = parent.join(format!(".{file_name}.tmp.{}", std::process::id()));

    let output = Command::new("curl")
        .args(["-fSL", "--retry", "2", "--connect-timeout", "20", "-o"])
        .arg(&tmp_path)
        .arg(url)
        .stdin(Stdio::null())
        .output()
        .map_err(|err| {
            let _ = std::fs::remove_file(&tmp_path);
            CopilotError::Stt(format!("failed running `curl` to download {url}: {err}"))
        })?;
    if !output.status.success() {
        let _ = std::fs::remove_file(&tmp_path);
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(CopilotError::Stt(format!(
            "downloading {url} failed ({}): {}",
            output.status,
            stderr.trim()
        )));
    }
    if file_len_if_regular(&tmp_path).unwrap_or(0) == 0 {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(CopilotError::Stt(format!(
            "downloaded file from {url} is empty"
        )));
    }
    std::fs::rename(&tmp_path, dest).map_err(|err| {
        let _ = std::fs::remove_file(&tmp_path);
        CopilotError::Stt(format!(
            "failed moving downloaded artifact to {}: {err}",
            dest.display()
        ))
    })?;
    Ok(())
}

fn file_len_if_regular(path: &Path) -> Option<u64> {
    let meta = std::fs::metadata(path).ok()?;
    meta.is_file().then_some(meta.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inspect_stt_models_detects_missing_partial_and_ready_states() {
        let dir = tempfile::tempdir().expect("tempdir");
        let empty = inspect_stt_models(dir.path());
        assert!(empty.models_dir_exists);
        assert!(!empty.sensevoice_ready);
        assert!(!empty.silero_vad_ready);
        assert!(!empty.all_ready);

        let paths = SttModelPaths::from_dir(dir.path());
        std::fs::create_dir_all(&paths.sensevoice_dir).expect("mkdir");
        std::fs::write(&paths.sensevoice_model, b"onnx-bytes").expect("write model");
        std::fs::write(&paths.sensevoice_tokens, b"<blk> 0\n").expect("write tokens");

        let partial = inspect_stt_models(dir.path());
        assert!(partial.sensevoice_ready);
        assert!(!partial.silero_vad_ready);
        assert!(!partial.all_ready);
        assert_eq!(partial.sensevoice_model_bytes, 10);

        std::fs::write(&paths.silero_vad_model, b"vad-bytes").expect("write vad");
        let ready = inspect_stt_models(dir.path());
        assert!(ready.sensevoice_ready);
        assert!(ready.silero_vad_ready);
        assert!(ready.all_ready);
        assert_eq!(ready.silero_vad_bytes, 9);
    }

    #[test]
    fn setup_skip_download_creates_dir_without_network() {
        let dir = tempfile::tempdir().expect("tempdir");
        let target = dir.path().join("models");
        let report = setup_and_verify_stt_models(&target, true).expect("skip setup");
        assert!(target.is_dir());
        assert!(report.models_dir_exists);
        assert!(!report.all_ready);
    }
}
