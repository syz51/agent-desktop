//! Local OmniVoice 4-bit MLX Text-to-Speech talk-back pipeline (`#![forbid(unsafe_code)]`).
//!
//! Provides:
//! - [`ClauseSplitter`] & [`sanitize_for_speech`] & [`normalize_spoken_text`] (`text.rs`)
//! - [`DualTrackDemuxer`] separating concise `<spoken>...</spoken>` talk-back from Markdown display (`track.rs`)
//! - [`TtsEchoGuard`], [`AudioOutputSink`], [`RecordingAudioSink`], [`NullAudioSink`],
//!   and macOS CoreAudio [`CpalAudioSink`] (`audio.rs`)
//! - Lazy persistent OmniVoice 4-bit MLX sidecar worker, Auto Dual-Ref caching +
//!   Voice Design fallback, idle RAM unload, [`TtsController`] / [`TtsTurnStream`],
//!   and `setup_and_verify_tts` / `synthesize_and_test_tts` (`worker.rs`).

pub mod audio;
pub mod text;
pub mod track;
pub mod worker;

#[cfg(target_os = "macos")]
pub use audio::CpalAudioSink;
pub use audio::{
    AudioOutputErrorCallback, AudioOutputSink, NullAudioSink, RecordedAudioChunk,
    RecordingAudioSink, TtsEchoGuard, default_audio_sink, resample_mono_linear, write_pcm_f32_wav,
};
pub use text::{
    ClauseLanguage, ClauseSplitConfig, ClauseSplitter, ClauseVoiceRoute, LoadedVoiceRefs,
    PreparedClause, contains_cjk, detect_clause_language, is_cjk_ideograph, is_commit_sha_token,
    is_file_path_token, is_technical_id_token, is_url_token, normalize_spoken_text,
    number_to_chinese, number_to_english, prepare_spoken_clause, route_clause_voice,
    sanitize_for_speech,
};
pub use track::{
    DualTrackConfig, DualTrackDemuxer, DualTrackFinish, DualTrackMode, DualTrackStep,
    FALLBACK_TRUNCATION_CUE_EN, FALLBACK_TRUNCATION_CUE_ZH, fallback_truncation_cue,
    split_dual_track_reply,
};
pub use worker::{
    ClauseKind, OMNIVOICE_WORKER_SCRIPT, TTS_VENV_PACKAGES, TtsClauseReport, TtsController,
    TtsModelCacheInspection, TtsSetupOptions, TtsSetupReport, TtsStatus, TtsTestReport,
    TtsTurnMetricsSnapshot, TtsTurnStream, TtsVenvInspection, TtsWorkerLaunchSpec,
    VOICE_REFS_FILENAME, VoiceRefConfig, VoiceRefEntry, VoiceRefInspection, WorkerReadyInfo,
    find_cached_hf_snapshot, hf_repo_cache_dir_name, inspect_tts_model_cache,
    inspect_tts_model_cache_with_legacy, inspect_tts_venv, inspect_voice_refs,
    materialize_worker_script, prepare_tts_hf_cache_dir, setup_and_verify_tts,
    setup_and_verify_tts_with_options, synthesize_and_test_tts, tts_venv_python_path,
};
