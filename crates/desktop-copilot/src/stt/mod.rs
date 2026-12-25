//! Local bilingual (English + Chinese code-switching) Speech-to-Text subsystem
//! powered by SenseVoice INT8 + Silero VAD (`#![forbid(unsafe_code)]`).
//!
//! Architecture:
//! - `models.rs`: official ONNX model inspection & provisioning (`~/.local/share/agent-desktop/models/`)
//! - `engine.rs`: zero-loss [`VoicePipeline`] (400 ms pre-roll, 512-sample VAD, 600 ms manual-stop flush),
//!   pure-Rust WAV loader/resampler, live RMS level, and `#[cfg(feature = "local-stt")]` `sherpa-onnx` backend
//! - `capture.rs`: injectable [`AudioInputSource`] + zero-idle-CPU macOS CoreAudio [`CpalMicSource`]
//!   with lock-free [`TtsEchoGuard`] echo gating
//! - `mod.rs`: lazy-load / idle-unload [`SttController`] coordinator and CLI test helpers.

pub mod capture;
pub mod engine;
pub mod models;

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot, watch};

pub use capture::{
    AudioInputHandle, AudioInputSource, InMemoryPcmSource, default_audio_input_source,
};
pub use engine::{
    DefaultSttEngineFactory, STT_TARGET_SAMPLE_RATE, SttDecoder, SttEngineFactory, SttEnginePair,
    SttSegment, TRAILING_SILENCE_SAMPLES, VAD_WINDOW_SAMPLES, VadDetector, VadSegment,
    VoicePipeline, compute_rms_level, decode_wav_bytes_mono_16k, read_wav_mono_16k,
};
pub use models::{
    SENSEVOICE_ARCHIVE_URL, SILERO_VAD_URL, SttModelInspection, SttModelPaths, inspect_stt_models,
    is_local_stt_compiled, setup_and_verify_stt_models,
};

use crate::tts::audio::TtsEchoGuard;
use crate::types::{CopilotError, SttConfig};

/// Live lifecycle phase of [`SttController`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SttPhase {
    /// Mic is closed (0% CPU) and ready for activation.
    #[default]
    Idle,
    /// Lazily loading SenseVoice + Silero VAD ONNX models (~570 MB RSS).
    Loading,
    /// Microphone is open and streaming audio into Silero VAD.
    Listening,
    /// Finalizing trailing silence and decoding speech via SenseVoice.
    Transcribing,
}

/// Destination for a local STT capture session.
///
/// Bound to each active capture inside [`SttController`] so concurrent transitions never misroute
/// a standalone dictation utterance into Copilot HUD or vice versa.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SttTarget {
    /// Route completed speech to the Copilot HUD conversation flow (default).
    #[default]
    Copilot,
    /// Insert completed speech directly at the current cursor position in the focused app.
    Dictation,
}

/// Observable runtime state emitted via [`SttController::subscribe_status`].
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SttStatus {
    pub phase: SttPhase,
    /// Active destination owning the current capture (`Copilot` when idle).
    pub target: SttTarget,
    /// Normalized perceptual mic RMS amplitude (`0.0..=1.0`) while [`SttPhase::Listening`].
    pub rms_level: f32,
    /// True while SenseVoice + Silero VAD ONNX models are currently resident in RAM.
    pub model_loaded: bool,
    /// Monotonic counter incremented on every new error so UI layers can deduplicate toasts.
    pub error_seq: u64,
    /// Target (`Copilot` vs `Dictation`) that produced `last_error`.
    pub last_error_target: SttTarget,
    /// Most recent STT error; cleared once a capture starts or completes cleanly.
    pub last_error: Option<String>,
}

/// Completed speech utterance emitted by [`SttController`] to the HUD coordinator.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SttTranscriptEvent {
    /// Combined transcribed text ready for submission, composer insertion, or cursor paste.
    pub text: String,
    /// Individual decoded VAD segments that formed this utterance.
    pub segments: Vec<SttSegment>,
    /// Cumulative SenseVoice decode latency in milliseconds.
    pub decode_ms: u64,
    /// Cumulative decoded speech audio duration in milliseconds.
    pub audio_ms: u64,
    /// Wall-clock milliseconds from capture activation (`Start`) to transcript emission.
    #[serde(default)]
    pub capture_ms: u64,
    /// Wall-clock milliseconds from last VAD segment close (or manual stop) to transcript emission
    /// (captures `pause_grace_ms` wait + stream teardown + trailing flush/decode).
    #[serde(default)]
    pub endpoint_ms: u64,
    /// Snapshot of `stt.auto_submit` at the time the utterance completed (Copilot target only).
    pub auto_submit: bool,
    /// Destination bound when the capture started (`Copilot` vs standalone `Dictation`).
    #[serde(default)]
    pub target: SttTarget,
}

/// End-to-end STT test report returned by `desktop copilot voice test --wav | --mic`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SttTestReport {
    pub source: String,
    pub models_dir: PathBuf,
    pub model_load_ms: u64,
    pub total_ms: u64,
    pub decode_ms: u64,
    pub audio_ms: u64,
    pub text: String,
    pub segments: Vec<SttSegment>,
}

enum SttControlMsg {
    /// Start listening; `auto_stop_on_pause = true` stops automatically after Silero VAD closes
    /// a spoken segment and the configured `pause_grace_ms` continuation window elapses without
    /// resumed speech (tap-to-toggle), whereas `false` accumulates until `Stop` (push-to-talk).
    Start {
        auto_stop_on_pause: bool,
        target: SttTarget,
    },
    /// Upgrade an active capture session between tap-to-toggle and push-to-talk mode.
    SetAutoStopOnPause(bool),
    /// Stop recording, flush trailing silence + decode remaining audio, and emit transcript.
    Stop,
    /// Immediately abort recording and discard any buffered audio without emitting a transcript.
    Cancel,
    /// Apply updated [`SttConfig`] (from soft reload of `copilot.toml`).
    UpdateConfig(SttConfig),
    /// Unload SenseVoice + Silero VAD models immediately to reclaim ~570 MB RSS.
    UnloadModels,
    /// Graceful shutdown (drops mic stream and frees ONNX models).
    Shutdown(oneshot::Sender<()>),
}

struct ActiveCapture {
    handle: Box<dyn AudioInputHandle>,
    stop_flag: Arc<AtomicBool>,
    chunk_rx: std::sync::mpsc::Receiver<Vec<f32>>,
    rms_rx: watch::Receiver<f32>,
    auto_stop_on_pause: bool,
    target: SttTarget,
    segments: Vec<SttSegment>,
    /// Armed after Silero VAD closes a segment in hands-free toggle mode (`auto_stop_on_pause`)
    /// so natural mid-sentence continuation pauses do not prematurely submit the turn.
    pause_deadline: Option<Instant>,
    /// Timestamp when capture started (for `capture_ms` telemetry).
    started_at: Instant,
    /// Timestamp when the most recent VAD segment closed (for `endpoint_ms` telemetry).
    last_segment_closed_at: Option<Instant>,
    last_rms_publish: Instant,
}

/// Pure-Rust controller managing lazy SenseVoice + Silero VAD model lifecycle,
/// zero-idle-CPU mic capture, [`TtsEchoGuard`] gating, and transcript emission.
pub struct SttController {
    config: RwLock<SttConfig>,
    model_loaded: Arc<AtomicBool>,
    listening: Arc<AtomicBool>,
    status_tx: watch::Sender<SttStatus>,
    cmd_tx: mpsc::UnboundedSender<SttControlMsg>,
    coordinator_started: AtomicBool,
    coordinator_handle: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl std::fmt::Debug for SttController {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let st = self.status_tx.borrow().clone();
        f.debug_struct("SttController")
            .field("phase", &st.phase)
            .field("model_loaded", &st.model_loaded)
            .field("listening", &self.listening.load(Ordering::Relaxed))
            .finish()
    }
}

impl SttController {
    /// Construct a lazy `SttController` bound to the shared [`TtsEchoGuard`] using the
    /// platform audio source (`CpalMicSource` on macOS) and [`DefaultSttEngineFactory`].
    ///
    /// Performs **zero** microphone access and **zero** ONNX model loading until activated.
    #[must_use]
    pub fn new(
        config: SttConfig,
        echo_guard: Arc<TtsEchoGuard>,
    ) -> (Arc<Self>, mpsc::UnboundedReceiver<SttTranscriptEvent>) {
        Self::with_backends(
            config,
            echo_guard,
            default_audio_input_source(),
            Arc::new(DefaultSttEngineFactory),
        )
    }

    /// Construct an `SttController` with injectable audio source and STT engine factory
    /// for deterministic unit and integration tests without a hardware mic or ONNX models.
    #[must_use]
    pub fn with_backends(
        config: SttConfig,
        echo_guard: Arc<TtsEchoGuard>,
        audio_source: Arc<dyn AudioInputSource>,
        engine_factory: Arc<dyn SttEngineFactory>,
    ) -> (Arc<Self>, mpsc::UnboundedReceiver<SttTranscriptEvent>) {
        let model_loaded = Arc::new(AtomicBool::new(false));
        let listening = Arc::new(AtomicBool::new(false));
        let (status_tx, _status_rx) = watch::channel(SttStatus::default());
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let (transcript_tx, transcript_rx) = mpsc::unbounded_channel();

        let controller = Arc::new(Self {
            config: RwLock::new(config.clone()),
            model_loaded: Arc::clone(&model_loaded),
            listening: Arc::clone(&listening),
            status_tx: status_tx.clone(),
            cmd_tx,
            coordinator_started: AtomicBool::new(false),
            coordinator_handle: Mutex::new(None),
        });

        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            let join = handle.spawn(run_stt_coordinator(
                config,
                cmd_rx,
                echo_guard,
                audio_source,
                engine_factory,
                model_loaded,
                listening,
                status_tx,
                transcript_tx,
            ));
            controller
                .coordinator_started
                .store(true, Ordering::Release);
            if let Ok(mut guard) = controller.coordinator_handle.lock() {
                *guard = Some(join);
            }
        }

        (controller, transcript_rx)
    }

    /// Subscribe to live STT phase, mic RMS level, model load state, and error notifications.
    #[must_use]
    pub fn subscribe_status(&self) -> watch::Receiver<SttStatus> {
        self.status_tx.subscribe()
    }

    /// True if SenseVoice + Silero VAD models are currently resident in RAM.
    #[must_use]
    pub fn is_model_loaded(&self) -> bool {
        self.model_loaded.load(Ordering::Acquire)
    }

    /// True while actively listening (or loading models for an active capture).
    #[must_use]
    pub fn is_listening(&self) -> bool {
        self.listening.load(Ordering::Acquire)
    }

    /// Begin voice capture routed to the Copilot HUD conversation flow.
    ///
    /// When `auto_stop_on_pause` is `true`, recording stops automatically once Silero VAD closes
    /// a spoken segment and `stt.pause_grace_ms` elapses without resumed speech (joining any
    /// continuation segments spoken during the grace window); when `false` (push-to-talk),
    /// recording continues until [`Self::stop_listening`] is called.
    pub fn start_listening(&self, auto_stop_on_pause: bool) {
        self.start_listening_for(auto_stop_on_pause, SttTarget::Copilot);
    }

    /// Begin voice capture bound to an explicit [`SttTarget`] (`Copilot` vs standalone `Dictation`).
    pub fn start_listening_for(&self, auto_stop_on_pause: bool, target: SttTarget) {
        let _ = self.cmd_tx.send(SttControlMsg::Start {
            auto_stop_on_pause,
            target,
        });
    }

    /// Update whether the currently active capture stops automatically on a VAD pause.
    pub fn set_auto_stop_on_pause(&self, auto_stop_on_pause: bool) {
        let _ = self
            .cmd_tx
            .send(SttControlMsg::SetAutoStopOnPause(auto_stop_on_pause));
    }

    /// Stop active recording, flush trailing silence + decode remaining audio, and emit transcript.
    pub fn stop_listening(&self) {
        let _ = self.cmd_tx.send(SttControlMsg::Stop);
    }

    /// Abort active recording immediately and discard buffered speech without submitting.
    pub fn cancel_listening(&self) {
        let _ = self.cmd_tx.send(SttControlMsg::Cancel);
    }

    /// Apply updated [`SttConfig`] (e.g. after soft-reloading `copilot.toml`).
    pub fn update_config(&self, config: SttConfig) {
        if let Ok(mut guard) = self.config.write() {
            *guard = config.clone();
        }
        let _ = self.cmd_tx.send(SttControlMsg::UpdateConfig(config));
    }

    /// Unload SenseVoice + Silero VAD models immediately (reclaiming ~570 MB RSS).
    pub fn unload_models(&self) {
        let _ = self.cmd_tx.send(SttControlMsg::UnloadModels);
    }

    /// Gracefully stop any active mic stream and unload ONNX models.
    pub async fn shutdown(&self) {
        if self.coordinator_started.load(Ordering::Acquire) {
            let (tx, rx) = oneshot::channel();
            if self.cmd_tx.send(SttControlMsg::Shutdown(tx)).is_ok() {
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
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_stt_coordinator(
    mut cfg: SttConfig,
    mut cmd_rx: mpsc::UnboundedReceiver<SttControlMsg>,
    echo_guard: Arc<TtsEchoGuard>,
    audio_source: Arc<dyn AudioInputSource>,
    engine_factory: Arc<dyn SttEngineFactory>,
    model_loaded: Arc<AtomicBool>,
    listening: Arc<AtomicBool>,
    status_tx: watch::Sender<SttStatus>,
    transcript_tx: mpsc::UnboundedSender<SttTranscriptEvent>,
) {
    let mut pipeline: Option<VoicePipeline> = None;
    let mut active: Option<ActiveCapture> = None;
    let mut last_used: Option<Instant> = None;
    let mut pending_reload = false;

    loop {
        if active.is_none() {
            let idle_sleep = if pipeline.is_some() {
                let elapsed = last_used.map(|t| t.elapsed()).unwrap_or(Duration::ZERO);
                Some(cfg.idle_unload_duration().saturating_sub(elapsed))
            } else {
                None
            };

            tokio::select! {
                maybe_msg = cmd_rx.recv() => {
                    let Some(msg) = maybe_msg else {
                        break;
                    };
                    match msg {
                        SttControlMsg::Start {
                            auto_stop_on_pause,
                            target,
                        } => {
                            if target == SttTarget::Copilot && !cfg.enabled {
                                continue;
                            }
                            // Open the mic BEFORE lazily loading ONNX models so early words
                            // spoken during cold load buffer cleanly in `chunk_rx` and are
                            // never clipped or dropped.
                            let stop_flag = Arc::new(AtomicBool::new(false));
                            let (chunk_tx, chunk_rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(512);
                            let (rms_tx, rms_rx) = watch::channel(0.0_f32);
                            let capture_started_at = Instant::now();
                            let handle = match audio_source.start(
                                Arc::clone(&echo_guard),
                                chunk_tx,
                                rms_tx,
                                Arc::clone(&stop_flag),
                            ) {
                                Ok(h) => h,
                                Err(err) => {
                                    tracing::warn!(error = %err, "failed starting STT audio capture");
                                    publish_stt_error(
                                        &status_tx,
                                        &model_loaded,
                                        target,
                                        err.to_string(),
                                    );
                                    continue;
                                }
                            };

                            listening.store(true, Ordering::Release);

                            if pipeline.is_none() {
                                status_tx.send_modify(|s| {
                                    s.phase = SttPhase::Loading;
                                    s.target = target;
                                    s.rms_level = 0.0;
                                    s.last_error = None;
                                });
                                let load_cfg = cfg.clone();
                                let factory = Arc::clone(&engine_factory);
                                let load_res = tokio::task::spawn_blocking(move || {
                                    let (dec, vad) = factory.create(&load_cfg)?;
                                    Ok::<VoicePipeline, CopilotError>(VoicePipeline::new(
                                        dec, vad, &load_cfg,
                                    ))
                                })
                                .await;

                                match load_res {
                                    Ok(Ok(p)) => {
                                        pipeline = Some(p);
                                        model_loaded.store(true, Ordering::Release);
                                    }
                                    Ok(Err(err)) => {
                                        handle.stop();
                                        listening.store(false, Ordering::Release);
                                        tracing::warn!(error = %err, "failed loading local SenseVoice/VAD models");
                                        publish_stt_error(
                                            &status_tx,
                                            &model_loaded,
                                            target,
                                            err.to_string(),
                                        );
                                        continue;
                                    }
                                    Err(err) => {
                                        handle.stop();
                                        listening.store(false, Ordering::Release);
                                        publish_stt_error(
                                            &status_tx,
                                            &model_loaded,
                                            target,
                                            format!("STT model loader task failed: {err}"),
                                        );
                                        continue;
                                    }
                                }
                            } else if let Some(p) = pipeline.as_mut() {
                                p.reset();
                            }

                            status_tx.send_modify(|s| {
                                s.phase = SttPhase::Listening;
                                s.target = target;
                                s.model_loaded = true;
                                s.rms_level = 0.0;
                                s.last_error = None;
                            });
                            active = Some(ActiveCapture {
                                handle,
                                stop_flag,
                                chunk_rx,
                                rms_rx,
                                auto_stop_on_pause,
                                target,
                                segments: Vec::new(),
                                pause_deadline: None,
                                started_at: capture_started_at,
                                last_segment_closed_at: None,
                                last_rms_publish: Instant::now(),
                            });
                        }
                        SttControlMsg::SetAutoStopOnPause(_)
                        | SttControlMsg::Stop
                        | SttControlMsg::Cancel => {}
                        SttControlMsg::UpdateConfig(new_cfg) => {
                            let needs_reload = stt_config_requires_reload(&cfg, &new_cfg);
                            cfg = new_cfg;
                            if (needs_reload || pending_reload) && pipeline.take().is_some() {
                                model_loaded.store(false, Ordering::Release);
                                status_tx.send_modify(|s| s.model_loaded = false);
                            }
                            pending_reload = false;
                        }
                        SttControlMsg::UnloadModels => {
                            pending_reload = false;
                            if pipeline.take().is_some() {
                                model_loaded.store(false, Ordering::Release);
                                status_tx.send_modify(|s| s.model_loaded = false);
                            }
                        }
                        SttControlMsg::Shutdown(reply) => {
                            drop(pipeline.take());
                            model_loaded.store(false, Ordering::Release);
                            listening.store(false, Ordering::Release);
                            status_tx.send_modify(|s| {
                                s.phase = SttPhase::Idle;
                                s.target = SttTarget::Copilot;
                                s.rms_level = 0.0;
                                s.model_loaded = false;
                            });
                            let _ = reply.send(());
                            return;
                        }
                    }
                }
                () = async {
                    match idle_sleep {
                        Some(dur) => tokio::time::sleep(dur).await,
                        None => std::future::pending().await,
                    }
                } => {
                    if pipeline.take().is_some() {
                        tracing::info!(
                            idle_secs = cfg.idle_unload_secs,
                            "unloading idle SenseVoice + Silero VAD models to reclaim memory"
                        );
                        model_loaded.store(false, Ordering::Release);
                        status_tx.send_modify(|s| s.model_loaded = false);
                    }
                }
            }
            continue;
        }

        // Actively listening: drain commands and audio chunks at 20 ms cadence.
        let mut should_finalize = false;
        let mut should_cancel = false;
        let mut should_unload = false;
        let mut shutdown_reply: Option<oneshot::Sender<()>> = None;

        while let Ok(msg) = cmd_rx.try_recv() {
            match msg {
                SttControlMsg::Start { .. } => {}
                SttControlMsg::SetAutoStopOnPause(val) => {
                    if let Some(cap) = active.as_mut()
                        && apply_set_auto_stop_on_pause(cap, val, pipeline.as_ref(), &cfg)
                    {
                        should_finalize = true;
                        break;
                    }
                }
                SttControlMsg::Stop => {
                    should_finalize = true;
                    break;
                }
                SttControlMsg::Cancel => {
                    should_cancel = true;
                    break;
                }
                SttControlMsg::UpdateConfig(new_cfg) => {
                    apply_active_config_update(
                        &mut cfg,
                        new_cfg,
                        &mut pending_reload,
                        active.as_mut(),
                    );
                }
                SttControlMsg::UnloadModels => {
                    should_cancel = true;
                    should_unload = true;
                    break;
                }
                SttControlMsg::Shutdown(reply) => {
                    should_cancel = true;
                    should_unload = true;
                    shutdown_reply = Some(reply);
                    break;
                }
            }
        }

        if should_cancel {
            if let Some(cap) = active.take() {
                cap.stop_flag.store(true, Ordering::Release);
                cap.handle.stop();
            }
            if should_unload || pending_reload {
                drop(pipeline.take());
                model_loaded.store(false, Ordering::Release);
                pending_reload = false;
            } else if let Some(p) = pipeline.as_mut() {
                p.reset();
            }
            listening.store(false, Ordering::Release);
            last_used = Some(Instant::now());
            if let Some(reply) = shutdown_reply {
                status_tx.send_modify(|s| {
                    s.phase = SttPhase::Idle;
                    s.target = SttTarget::Copilot;
                    s.rms_level = 0.0;
                    s.model_loaded = false;
                });
                let _ = reply.send(());
                return;
            }
            let is_loaded = model_loaded.load(Ordering::Acquire);
            status_tx.send_modify(|s| {
                s.phase = SttPhase::Idle;
                s.target = SttTarget::Copilot;
                s.rms_level = 0.0;
                s.model_loaded = is_loaded;
            });
            continue;
        }

        // Abort capture cleanly if the OS audio backend reported a fatal disconnect.
        if let Some(err_msg) = active.as_ref().and_then(|cap| cap.handle.take_error()) {
            let err_target = active.as_ref().map_or(SttTarget::Copilot, |cap| cap.target);
            if let Some(cap) = active.take() {
                cap.stop_flag.store(true, Ordering::Release);
                cap.handle.stop();
            }
            if pending_reload {
                drop(pipeline.take());
                model_loaded.store(false, Ordering::Release);
                pending_reload = false;
            } else if let Some(p) = pipeline.as_mut() {
                p.reset();
            }
            listening.store(false, Ordering::Release);
            last_used = Some(Instant::now());
            publish_stt_error(&status_tx, &model_loaded, err_target, err_msg);
            continue;
        }

        // Drain all currently buffered PCM chunks and feed into VoicePipeline.
        let mut collected_chunks = Vec::new();
        let mut source_closed = false;
        if let Some(cap) = active.as_mut() {
            loop {
                match cap.chunk_rx.try_recv() {
                    Ok(chunk) => collected_chunks.push(chunk),
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        source_closed = true;
                        break;
                    }
                }
            }
            if cap.last_rms_publish.elapsed() >= Duration::from_millis(50) {
                let rms = *cap.rms_rx.borrow();
                cap.last_rms_publish = Instant::now();
                status_tx.send_if_modified(|s| {
                    if (s.rms_level - rms).abs() > 0.015 {
                        s.rms_level = rms;
                        true
                    } else {
                        false
                    }
                });
            }
        }

        if !collected_chunks.is_empty()
            && let Some(mut p) = pipeline.take()
        {
            let feed_res = tokio::task::spawn_blocking(move || {
                let mut segs = Vec::new();
                for chunk in collected_chunks {
                    match p.feed(&chunk) {
                        Ok(mut s) => segs.append(&mut s),
                        Err(err) => return (p, Err(err)),
                    }
                }
                (p, Ok(segs))
            })
            .await;

            match feed_res {
                Ok((returned, Ok(mut segs))) => {
                    let vad_active = returned.is_vad_speech_detected();
                    pipeline = Some(returned);
                    if let Some(cap) = active.as_mut() {
                        let got_new_segments = !segs.is_empty();
                        if got_new_segments {
                            cap.segments.append(&mut segs);
                            cap.last_segment_closed_at = Some(Instant::now());
                        }
                        if vad_active {
                            // User resumed speaking (or continued past `max_speech_ms`): cancel
                            // any pending auto-stop grace countdown and clear the prior segment's
                            // close timestamp so manual-stop `endpoint_ms` does not include the
                            // resumed speech duration.
                            cap.pause_deadline = None;
                            cap.last_segment_closed_at = None;
                        } else if cap.auto_stop_on_pause && !cap.segments.is_empty() {
                            if cfg.pause_grace_ms == 0 {
                                should_finalize = true;
                            } else if got_new_segments || cap.pause_deadline.is_none() {
                                cap.pause_deadline =
                                    Some(Instant::now() + cfg.pause_grace_duration());
                            }
                        }
                    }
                }
                Ok((returned, Err(err))) => {
                    pipeline = Some(returned);
                    let err_target = active.as_ref().map_or(SttTarget::Copilot, |cap| cap.target);
                    if let Some(cap) = active.take() {
                        cap.stop_flag.store(true, Ordering::Release);
                        cap.handle.stop();
                    }
                    listening.store(false, Ordering::Release);
                    last_used = Some(Instant::now());
                    publish_stt_error(&status_tx, &model_loaded, err_target, err.to_string());
                    continue;
                }
                Err(err) => {
                    let err_target = active.as_ref().map_or(SttTarget::Copilot, |cap| cap.target);
                    if let Some(cap) = active.take() {
                        cap.stop_flag.store(true, Ordering::Release);
                        cap.handle.stop();
                    }
                    listening.store(false, Ordering::Release);
                    model_loaded.store(false, Ordering::Release);
                    publish_stt_error(
                        &status_tx,
                        &model_loaded,
                        err_target,
                        format!("STT decode task failed: {err}"),
                    );
                    continue;
                }
            }
        }

        if !should_finalize
            && let Some(cap) = active.as_ref()
            && cap.auto_stop_on_pause
            && !cap.segments.is_empty()
            && cap
                .pause_deadline
                .is_some_and(|deadline| Instant::now() >= deadline)
        {
            should_finalize = true;
        }

        if should_finalize || source_closed {
            if let Some(cap) = active.take() {
                finalize_active_capture(
                    cap,
                    &mut pipeline,
                    &listening,
                    &model_loaded,
                    &mut last_used,
                    &status_tx,
                    &transcript_tx,
                    cfg.auto_submit,
                )
                .await;
                if pending_reload && pipeline.take().is_some() {
                    model_loaded.store(false, Ordering::Release);
                    status_tx.send_modify(|s| s.model_loaded = false);
                }
                pending_reload = false;
            }
            continue;
        }

        // Sleep briefly while waiting for the next audio chunk or control command.
        tokio::select! {
            maybe_msg = cmd_rx.recv() => {
                let Some(msg) = maybe_msg else {
                    break;
                };
                match msg {
                    SttControlMsg::Start { .. } => {}
                    SttControlMsg::SetAutoStopOnPause(val) => {
                        let finalize_now = active.as_mut().is_some_and(|cap| {
                            apply_set_auto_stop_on_pause(cap, val, pipeline.as_ref(), &cfg)
                        });
                        if finalize_now && let Some(cap) = active.take() {
                            finalize_active_capture(
                                cap,
                                &mut pipeline,
                                &listening,
                                &model_loaded,
                                &mut last_used,
                                &status_tx,
                                &transcript_tx,
                                cfg.auto_submit,
                            )
                            .await;
                            if pending_reload && pipeline.take().is_some() {
                                model_loaded.store(false, Ordering::Release);
                                status_tx.send_modify(|s| s.model_loaded = false);
                            }
                            pending_reload = false;
                        }
                    }
                    SttControlMsg::Stop => {
                        if let Some(cap) = active.take() {
                            finalize_active_capture(
                                cap,
                                &mut pipeline,
                                &listening,
                                &model_loaded,
                                &mut last_used,
                                &status_tx,
                                &transcript_tx,
                                cfg.auto_submit,
                            )
                            .await;
                            if pending_reload && pipeline.take().is_some() {
                                model_loaded.store(false, Ordering::Release);
                                status_tx.send_modify(|s| s.model_loaded = false);
                            }
                            pending_reload = false;
                        }
                    }
                    SttControlMsg::Cancel | SttControlMsg::UnloadModels => {
                        if let Some(cap) = active.take() {
                            cap.stop_flag.store(true, Ordering::Release);
                            cap.handle.stop();
                        }
                        if matches!(msg, SttControlMsg::UnloadModels) || pending_reload {
                            drop(pipeline.take());
                            model_loaded.store(false, Ordering::Release);
                            pending_reload = false;
                        } else if let Some(p) = pipeline.as_mut() {
                            p.reset();
                        }
                        listening.store(false, Ordering::Release);
                        last_used = Some(Instant::now());
                        status_tx.send_modify(|s| {
                            s.phase = SttPhase::Idle;
                            s.target = SttTarget::Copilot;
                            s.rms_level = 0.0;
                            s.model_loaded = model_loaded.load(Ordering::Acquire);
                        });
                    }
                    SttControlMsg::UpdateConfig(new_cfg) => {
                        apply_active_config_update(
                            &mut cfg,
                            new_cfg,
                            &mut pending_reload,
                            active.as_mut(),
                        );
                    }
                    SttControlMsg::Shutdown(reply) => {
                        if let Some(cap) = active.take() {
                            cap.stop_flag.store(true, Ordering::Release);
                            cap.handle.stop();
                        }
                        drop(pipeline.take());
                        model_loaded.store(false, Ordering::Release);
                        listening.store(false, Ordering::Release);
                        status_tx.send_modify(|s| {
                            s.phase = SttPhase::Idle;
                            s.target = SttTarget::Copilot;
                            s.rms_level = 0.0;
                            s.model_loaded = false;
                        });
                        let _ = reply.send(());
                        return;
                    }
                }
            }
            () = tokio::time::sleep(Duration::from_millis(20)) => {}
        }
    }

    if let Some(cap) = active.take() {
        cap.stop_flag.store(true, Ordering::Release);
        cap.handle.stop();
    }
    listening.store(false, Ordering::Release);
    model_loaded.store(false, Ordering::Release);
}

#[allow(clippy::too_many_arguments)]
async fn finalize_active_capture(
    mut cap: ActiveCapture,
    pipeline: &mut Option<VoicePipeline>,
    listening: &Arc<AtomicBool>,
    model_loaded: &Arc<AtomicBool>,
    last_used: &mut Option<Instant>,
    status_tx: &watch::Sender<SttStatus>,
    transcript_tx: &mpsc::UnboundedSender<SttTranscriptEvent>,
    auto_submit: bool,
) {
    let finalize_started_at = Instant::now();
    // Stop hardware mic stream immediately so macOS drops the orange dot before decoding!
    cap.stop_flag.store(true, Ordering::Release);
    cap.handle.stop();
    // Collect any final PCM chunks produced right before stream teardown.
    let mut tail_chunks = Vec::new();
    while let Ok(chunk) = cap.chunk_rx.try_recv() {
        tail_chunks.push(chunk);
    }

    status_tx.send_modify(|s| {
        s.phase = SttPhase::Transcribing;
        s.target = cap.target;
        s.rms_level = 0.0;
    });

    if let Some(mut p) = pipeline.take() {
        let finish_res = tokio::task::spawn_blocking(move || {
            let mut segs = Vec::new();
            for chunk in tail_chunks {
                match p.feed(&chunk) {
                    Ok(mut s) => segs.append(&mut s),
                    Err(err) => return (p, Err(err)),
                }
            }
            match p.finish() {
                Ok(mut final_segs) => {
                    segs.append(&mut final_segs);
                    (p, Ok(segs))
                }
                Err(err) => (p, Err(err)),
            }
        })
        .await;

        match finish_res {
            Ok((returned, Ok(mut final_segs))) => {
                *pipeline = Some(returned);
                cap.segments.append(&mut final_segs);
            }
            Ok((returned, Err(err))) => {
                *pipeline = Some(returned);
                listening.store(false, Ordering::Release);
                *last_used = Some(Instant::now());
                publish_stt_error(status_tx, model_loaded, cap.target, err.to_string());
                return;
            }
            Err(err) => {
                listening.store(false, Ordering::Release);
                model_loaded.store(false, Ordering::Release);
                publish_stt_error(
                    status_tx,
                    model_loaded,
                    cap.target,
                    format!("STT finalize task failed: {err}"),
                );
                return;
            }
        }
    }

    listening.store(false, Ordering::Release);
    *last_used = Some(Instant::now());
    let target = cap.target;

    // Emit the transcript BEFORE flipping `status_tx` to `Idle` so Copilot's `AutoSubmit`
    // handler can run `tts.barge_in()` before `SttPhase::Idle` unpauses deferred TTS clauses.
    if !cap.segments.is_empty() {
        let text = join_segment_texts(&cap.segments);
        if !text.is_empty() {
            let decode_ms = cap.segments.iter().map(|s| s.decode_ms).sum();
            let audio_ms = cap.segments.iter().map(|s| s.audio_ms).sum();
            let now = Instant::now();
            let capture_ms =
                u64::try_from(now.saturating_duration_since(cap.started_at).as_millis())
                    .unwrap_or(u64::MAX);
            let endpoint_origin = cap.last_segment_closed_at.unwrap_or(finalize_started_at);
            let endpoint_ms =
                u64::try_from(now.saturating_duration_since(endpoint_origin).as_millis())
                    .unwrap_or(u64::MAX);
            let _ = transcript_tx.send(SttTranscriptEvent {
                text,
                segments: cap.segments,
                decode_ms,
                audio_ms,
                capture_ms,
                endpoint_ms,
                auto_submit,
                target,
            });
        }
    }

    status_tx.send_modify(|s| {
        s.phase = SttPhase::Idle;
        s.target = SttTarget::Copilot;
        s.rms_level = 0.0;
    });
}

fn apply_set_auto_stop_on_pause(
    cap: &mut ActiveCapture,
    auto_stop_on_pause: bool,
    pipeline: Option<&VoicePipeline>,
    cfg: &SttConfig,
) -> bool {
    cap.auto_stop_on_pause = auto_stop_on_pause;
    if !auto_stop_on_pause {
        cap.pause_deadline = None;
        return false;
    }
    if !cap.segments.is_empty() && !pipeline.is_some_and(VoicePipeline::is_vad_speech_detected) {
        if cfg.pause_grace_ms == 0 {
            return true;
        }
        cap.pause_deadline
            .get_or_insert_with(|| Instant::now() + cfg.pause_grace_duration());
    }
    false
}

fn apply_active_config_update(
    cfg: &mut SttConfig,
    new_cfg: SttConfig,
    pending_reload: &mut bool,
    active: Option<&mut ActiveCapture>,
) {
    if stt_config_requires_reload(cfg, &new_cfg) {
        *pending_reload = true;
    }
    *cfg = new_cfg;
    if let Some(cap) = active
        && let Some(deadline) = cap.pause_deadline
    {
        cap.pause_deadline = Some(deadline.min(Instant::now() + cfg.pause_grace_duration()));
    }
}

fn stt_config_requires_reload(old: &SttConfig, new: &SttConfig) -> bool {
    new.models_dir != old.models_dir
        || new.threads != old.threads
        || new.vad_threshold_percent != old.vad_threshold_percent
        || new.min_silence_ms != old.min_silence_ms
        || new.min_speech_ms != old.min_speech_ms
        || new.max_speech_ms != old.max_speech_ms
        || new.preroll_ms != old.preroll_ms
}

fn publish_stt_error(
    status_tx: &watch::Sender<SttStatus>,
    model_loaded: &Arc<AtomicBool>,
    target: SttTarget,
    message: String,
) {
    status_tx.send_modify(|s| {
        s.phase = SttPhase::Idle;
        s.target = SttTarget::Copilot;
        s.rms_level = 0.0;
        s.model_loaded = model_loaded.load(Ordering::Acquire);
        s.error_seq = s.error_seq.saturating_add(1);
        s.last_error_target = target;
        s.last_error = Some(message);
    });
}

fn join_segment_texts(segments: &[SttSegment]) -> String {
    segments
        .iter()
        .map(|s| s.text.trim())
        .filter(|s| !s.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

/// Returns `true` for whitespace and ASCII/CJK/typographic punctuation stripped when checking
/// whether an STT utterance contains only hesitation fillers.
fn is_ignorable_stt_punct(ch: char) -> bool {
    ch.is_whitespace()
        || ch.is_ascii_punctuation()
        || matches!(
            ch,
            // CJK & fullwidth punctuation
            '。' | '，' | '、' | '！' | '？' | '；' | '：'
                | '（' | '）' | '【' | '】' | '《' | '》' | '〈' | '〉'
                | '「' | '」' | '『' | '』' | '〔' | '〕'
                | '～' | '〜' | '－' | '＿' | '／' | '＼'
                // Halfwidth CJK punctuation
                | '｡' | '､' | '･' | '｢' | '｣'
                // General typographic punctuation (ellipsis, middle dots, dashes, curly quotes)
                | '…' | '‥' | '·' | '・' | '•' | '—' | '–' | '―' | '‐' | '‑'
                | '‘' | '’' | '“' | '”' | '‹' | '›' | '«' | '»'
                // Zero-width / BOM invisible separators
                | '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}'
        )
}

/// Narrow Chinese hesitation/noise interjection characters (`嗯嗯`, `呃呃`, etc. are combinations
/// of these characters). Genuine short answers/confirmations (`好`, `对`, `是`, `行`, `不`, `停`,
/// `谢`, etc.) are intentionally excluded so they are never dropped.
fn is_zh_filler_char(ch: char) -> bool {
    matches!(
        ch,
        '呃' | '额' | '嗯' | '唔' | '啊' | '哦' | '噢' | '诶' | '唉' | '哎'
    )
}

/// Narrow lowercase English hesitation/noise interjection tokens. Genuine short answers and
/// confirmations (`yes`, `no`, `ok`, `stop`, `thanks`, `hello`, `hi`, `hey`, etc.) are
/// intentionally excluded so they are never dropped.
fn is_en_filler_token(token: &str) -> bool {
    matches!(
        token,
        "uh" | "uhh"
            | "uhhh"
            | "um"
            | "umm"
            | "ummm"
            | "er"
            | "erm"
            | "hm"
            | "hmm"
            | "hmmm"
            | "ah"
            | "ahh"
            | "ahhh"
            | "mm"
            | "mmm"
            | "mhm"
    )
}

/// Return `true` when `text` is empty after stripping whitespace/punctuation or consists solely
/// of trivial Chinese/English hesitation filler interjections (e.g. `"呃。"`, `"嗯."`,
/// `"呃，嗯。"`, `"uh, um..."`, `"hmm?"`).
///
/// The stoplist is intentionally narrow so genuine short answers, confirmations, greetings, and
/// real sentences containing fillers (e.g. `"好"`, `"对"`, `"谢谢"`, `"停"`, `"yes"`, `"no"`,
/// `"ok"`, `"stop"`, `"hello"`, `"uh-uh"`, `"uh-huh"`, `"mm-hmm"`, `"呃，帮我查一下"`,
/// `"um check the build"`) always return `false`.
#[must_use]
pub fn is_trivial_filler_utterance(text: &str) -> bool {
    let mut ascii_word = String::new();
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if matches!(ch, '-' | '‐' | '‑')
            && !ascii_word.is_empty()
            && chars.peek().is_some_and(char::is_ascii_alphabetic)
        {
            // Preserve interior word hyphens so hyphenated English answers/negations like
            // `"uh-uh"`, `"uh-huh"`, and `"mm-hmm"` stay intact instead of splitting into fillers.
            ascii_word.push('-');
        } else if is_ignorable_stt_punct(ch) {
            if !ascii_word.is_empty() {
                if !is_en_filler_token(&ascii_word) {
                    return false;
                }
                ascii_word.clear();
            }
        } else if ch.is_ascii_alphabetic() {
            ascii_word.push(ch.to_ascii_lowercase());
        } else if is_zh_filler_char(ch) {
            if !ascii_word.is_empty() {
                if !is_en_filler_token(&ascii_word) {
                    return false;
                }
                ascii_word.clear();
            }
        } else {
            return false;
        }
    }
    ascii_word.is_empty() || is_en_filler_token(&ascii_word)
}

/// Deterministically transcribe a WAV file through the full SenseVoice + Silero VAD pipeline
/// for `desktop copilot voice test --wav <path>` and automated tests.
pub fn transcribe_wav_file(
    cfg: &SttConfig,
    wav_path: &Path,
    factory: Option<Arc<dyn SttEngineFactory>>,
) -> Result<SttTestReport, CopilotError> {
    cfg.validate()?;
    let samples = read_wav_mono_16k(wav_path)?;
    let factory = factory.unwrap_or_else(|| Arc::new(DefaultSttEngineFactory));

    let load_t0 = Instant::now();
    let (dec, vad) = factory.create(cfg)?;
    let model_load_ms = u64::try_from(load_t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    let mut pipeline = VoicePipeline::new(dec, vad, cfg);

    let run_t0 = Instant::now();
    let mut segments = Vec::new();
    // Feed in 100 ms chunks (1,600 samples @ 16 kHz) matching live mic framing.
    for chunk in samples.chunks(1_600) {
        segments.extend(pipeline.feed(chunk)?);
    }
    segments.extend(pipeline.finish()?);
    let total_ms = u64::try_from(run_t0.elapsed().as_millis()).unwrap_or(u64::MAX);

    let text = join_segment_texts(&segments);
    let decode_ms = segments.iter().map(|s| s.decode_ms).sum();
    let audio_ms = segments.iter().map(|s| s.audio_ms).sum();

    Ok(SttTestReport {
        source: wav_path.display().to_string(),
        models_dir: cfg.models_dir.clone(),
        model_load_ms,
        total_ms,
        decode_ms,
        audio_ms,
        text,
        segments,
    })
}

/// Capture live microphone audio for `duration_secs` and transcribe via SenseVoice + Silero VAD
/// for `desktop copilot voice test --mic --duration <secs>`.
pub fn transcribe_live_mic(
    cfg: &SttConfig,
    duration_secs: f64,
) -> Result<SttTestReport, CopilotError> {
    cfg.validate()?;
    if !duration_secs.is_finite() || !(0.5..=60.0).contains(&duration_secs) {
        return Err(CopilotError::InvalidInput(format!(
            "mic test duration must be within 0.5..=60.0 seconds (got {duration_secs})"
        )));
    }

    let factory = DefaultSttEngineFactory;
    let load_t0 = Instant::now();
    let (dec, vad) = factory.create(cfg)?;
    let model_load_ms = u64::try_from(load_t0.elapsed().as_millis()).unwrap_or(u64::MAX);
    let mut pipeline = VoicePipeline::new(dec, vad, cfg);

    let source = default_audio_input_source();
    let echo_guard = Arc::new(TtsEchoGuard::new());
    let stop_flag = Arc::new(AtomicBool::new(false));
    let (chunk_tx, chunk_rx) = std::sync::mpsc::sync_channel::<Vec<f32>>(512);
    let (rms_tx, _rms_rx) = watch::channel(0.0_f32);

    let handle = source.start(echo_guard, chunk_tx, rms_tx, Arc::clone(&stop_flag))?;
    let run_t0 = Instant::now();
    let deadline = run_t0 + Duration::from_secs_f64(duration_secs);
    let mut segments = Vec::new();

    while Instant::now() < deadline {
        match chunk_rx.recv_timeout(Duration::from_millis(40)) {
            Ok(chunk) => segments.extend(pipeline.feed(&chunk)?),
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }

    stop_flag.store(true, Ordering::Release);
    handle.stop();
    while let Ok(chunk) = chunk_rx.try_recv() {
        segments.extend(pipeline.feed(&chunk)?);
    }
    segments.extend(pipeline.finish()?);
    let total_ms = u64::try_from(run_t0.elapsed().as_millis()).unwrap_or(u64::MAX);

    let text = join_segment_texts(&segments);
    let decode_ms = segments.iter().map(|s| s.decode_ms).sum();
    let audio_ms = segments.iter().map(|s| s.audio_ms).sum();

    Ok(SttTestReport {
        source: format!("mic ({duration_secs:.1}s)"),
        models_dir: cfg.models_dir.clone(),
        model_load_ms,
        total_ms,
        decode_ms,
        audio_ms,
        text,
        segments,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;

    struct MockVad {
        in_speech: bool,
        quiet_run: usize,
        total_samples: usize,
        current_start: usize,
        buf: Vec<f32>,
        ready: VecDeque<VadSegment>,
    }

    impl MockVad {
        fn new() -> Self {
            Self {
                in_speech: false,
                quiet_run: 0,
                total_samples: 0,
                current_start: 0,
                buf: Vec::new(),
                ready: VecDeque::new(),
            }
        }
    }

    impl VadDetector for MockVad {
        fn accept_waveform(&mut self, window: &[f32]) {
            let window_start = self.total_samples;
            self.total_samples += window.len();
            let peak = window.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
            if peak >= 0.4 {
                if !self.in_speech {
                    self.current_start = window_start;
                }
                self.in_speech = true;
                self.quiet_run = 0;
                self.buf.extend_from_slice(window);
            } else if self.in_speech {
                self.buf.extend_from_slice(window);
                self.quiet_run += 1;
                if self.quiet_run >= 4 {
                    self.in_speech = false;
                    self.quiet_run = 0;
                    self.ready.push_back(VadSegment {
                        start_sample: self.current_start,
                        samples: std::mem::take(&mut self.buf),
                    });
                }
            }
        }

        fn is_speech_detected(&self) -> bool {
            self.in_speech
        }

        fn pop_segment(&mut self) -> Option<VadSegment> {
            self.ready.pop_front()
        }

        fn flush(&mut self) {
            if !self.buf.is_empty() {
                self.in_speech = false;
                self.quiet_run = 0;
                self.ready.push_back(VadSegment {
                    start_sample: self.current_start,
                    samples: std::mem::take(&mut self.buf),
                });
            }
        }

        fn reset(&mut self) {
            self.in_speech = false;
            self.quiet_run = 0;
            self.total_samples = 0;
            self.current_start = 0;
            self.buf.clear();
            self.ready.clear();
        }
    }

    struct MockDecoder(String);

    impl SttDecoder for MockDecoder {
        fn decode(&mut self, samples_16k: &[f32]) -> Result<Option<String>, CopilotError> {
            let peak = samples_16k.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
            if peak < 0.2 {
                return Ok(None);
            }
            Ok(Some(self.0.clone()))
        }
    }

    struct MockFactory {
        reply: String,
    }

    impl SttEngineFactory for MockFactory {
        fn create(&self, _cfg: &SttConfig) -> Result<SttEnginePair, CopilotError> {
            Ok((
                Box::new(MockDecoder(self.reply.clone())),
                Box::new(MockVad::new()),
            ))
        }
    }

    #[tokio::test]
    async fn controller_lazy_loads_emits_transcript_and_unloads_on_idle() {
        // 200ms speech + 200ms silence at 16 kHz.
        let mut samples = vec![0.7_f32; 3_200];
        samples.extend(vec![0.0_f32; 3_200]);

        let cfg = SttConfig {
            idle_unload_secs: 1,
            auto_submit: true,
            ..SttConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let source = Arc::new(InMemoryPcmSource::new(samples));
        let factory = Arc::new(MockFactory {
            reply: "Check PR 78 状态".into(),
        });

        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);
        // Zero-idle startup: models are NOT loaded until first activation.
        assert!(!ctrl.is_model_loaded());
        assert!(!ctrl.is_listening());

        ctrl.start_listening(true);
        let ev = tokio::time::timeout(Duration::from_secs(5), rx.recv())
            .await
            .expect("transcript timeout")
            .expect("transcript event");
        assert_eq!(ev.text, "Check PR 78 状态");
        assert!(ev.auto_submit);
        assert!(ctrl.is_model_loaded());
        assert!(!ctrl.is_listening());

        // Idle unload must reclaim the models cleanly after idle_unload_secs.
        let deadline = Instant::now() + Duration::from_secs(4);
        while ctrl.is_model_loaded() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert!(
            !ctrl.is_model_loaded(),
            "idle STT models should unload after idle_unload_secs"
        );
        ctrl.shutdown().await;
    }

    #[tokio::test]
    async fn controller_gates_audio_when_tts_echo_guard_is_speaking() {
        let samples = vec![0.8_f32; 6_400];
        let cfg = SttConfig::default();
        let echo_guard = Arc::new(TtsEchoGuard::new());
        echo_guard.set_speaking(true);

        let source = Arc::new(InMemoryPcmSource::new(samples));
        let factory = Arc::new(MockFactory {
            reply: "should be gated".into(),
        });
        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);

        ctrl.start_listening(true);
        // Wait for capture to drain and return to Idle.
        let deadline = Instant::now() + Duration::from_secs(3);
        while (ctrl.is_listening() || !ctrl.is_model_loaded()) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(
            rx.try_recv().is_err(),
            "TTS echo guard must gate loopback speech so no phantom transcript fires"
        );
        ctrl.shutdown().await;
    }

    #[tokio::test]
    async fn controller_cancel_discards_active_utterance() {
        let samples = vec![0.7_f32; 16_000]; // 1s @ 16 kHz, paced 25ms per 100ms chunk
        let cfg = SttConfig::default();
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let source = Arc::new(InMemoryPcmSource::new(samples).with_chunk_delay_ms(25));
        let factory = Arc::new(MockFactory {
            reply: "aborted speech".into(),
        });
        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);

        ctrl.start_listening(false);
        tokio::time::sleep(Duration::from_millis(80)).await;
        ctrl.cancel_listening();
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(!ctrl.is_listening());
        assert!(
            rx.try_recv().is_err(),
            "cancelled utterance must not emit a transcript"
        );
        ctrl.shutdown().await;
    }

    #[tokio::test]
    async fn controller_unload_models_during_active_capture_drops_models_immediately() {
        let samples = vec![0.7_f32; 16_000];
        let cfg = SttConfig::default();
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let source = Arc::new(InMemoryPcmSource::new(samples).with_chunk_delay_ms(25));
        let factory = Arc::new(MockFactory {
            reply: "aborted by unload".into(),
        });
        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);

        ctrl.start_listening(false);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !ctrl.is_model_loaded() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(ctrl.is_model_loaded());

        ctrl.unload_models();
        let deadline = Instant::now() + Duration::from_secs(2);
        while (ctrl.is_listening() || ctrl.is_model_loaded()) && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
        assert!(!ctrl.is_listening());
        assert!(!ctrl.is_model_loaded());
        assert!(rx.try_recv().is_err());
        ctrl.shutdown().await;
    }

    #[test]
    fn stt_config_serde_disables_hotkey_and_expands_tilde_models_dir() {
        let parsed: SttConfig = serde_json::from_str(
            r#"{
                "hotkey": "",
                "models_dir": "~/.local/share/agent-desktop/models",
                "max_speech_ms": 45000
            }"#,
        )
        .expect("parse stt config");
        assert_eq!(parsed.hotkey, None);
        assert!(
            !parsed.models_dir.starts_with("~"),
            "models_dir should expand leading ~: {}",
            parsed.models_dir.display()
        );
        assert!(
            parsed
                .models_dir
                .ends_with(".local/share/agent-desktop/models")
        );
        parsed.validate().expect("valid stt config");

        let parsed_none: SttConfig =
            serde_json::from_str(r#"{"hotkey": "none"}"#).expect("parse none");
        assert_eq!(parsed_none.hotkey, None);
        parsed_none.validate().expect("valid none hotkey");
    }

    struct ChannelPcmHandle {
        stop_flag: Arc<AtomicBool>,
    }

    impl AudioInputHandle for ChannelPcmHandle {
        fn stop(self: Box<Self>) {
            self.stop_flag.store(true, Ordering::Release);
        }

        fn take_error(&self) -> Option<String> {
            None
        }
    }

    /// Test-controlled live PCM source that keeps the capture open until explicitly closed or
    /// stopped, allowing deterministic mid-utterance pauses and continuations.
    struct LiveChannelPcmSource {
        inbound_rx: Mutex<Option<std::sync::mpsc::Receiver<Vec<f32>>>>,
    }

    impl LiveChannelPcmSource {
        fn new() -> (Arc<Self>, std::sync::mpsc::Sender<Vec<f32>>) {
            let (tx, rx) = std::sync::mpsc::channel();
            (
                Arc::new(Self {
                    inbound_rx: Mutex::new(Some(rx)),
                }),
                tx,
            )
        }
    }

    impl AudioInputSource for LiveChannelPcmSource {
        fn start(
            &self,
            _echo_guard: Arc<TtsEchoGuard>,
            chunk_tx: std::sync::mpsc::SyncSender<Vec<f32>>,
            rms_tx: watch::Sender<f32>,
            stop_flag: Arc<AtomicBool>,
        ) -> Result<Box<dyn AudioInputHandle>, CopilotError> {
            let rx = self
                .inbound_rx
                .lock()
                .expect("lock")
                .take()
                .ok_or_else(|| CopilotError::Stt("channel source already started".into()))?;
            let thread_stop = Arc::clone(&stop_flag);
            std::thread::spawn(move || {
                while !thread_stop.load(Ordering::Acquire) {
                    match rx.recv_timeout(Duration::from_millis(10)) {
                        Ok(chunk) => {
                            let _ = rms_tx.send(compute_rms_level(&chunk));
                            if chunk_tx.send(chunk).is_err() {
                                break;
                            }
                        }
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            });
            Ok(Box::new(ChannelPcmHandle { stop_flag }))
        }
    }

    /// Mock VAD requiring at least `min_speech_windows` loud windows before closing a real
    /// segment; shorter bursts briefly flip `is_speech_detected()` true and then discard cleanly
    /// (mirroring Silero VAD discarding transient clicks below `min_speech_duration`).
    struct MinSpeechMockVad {
        min_speech_windows: usize,
        speech_windows: usize,
        in_speech: bool,
        quiet_run: usize,
        total_samples: usize,
        current_start: usize,
        buf: Vec<f32>,
        ready: VecDeque<VadSegment>,
    }

    impl MinSpeechMockVad {
        fn new(min_speech_windows: usize) -> Self {
            Self {
                min_speech_windows,
                speech_windows: 0,
                in_speech: false,
                quiet_run: 0,
                total_samples: 0,
                current_start: 0,
                buf: Vec::new(),
                ready: VecDeque::new(),
            }
        }
    }

    impl VadDetector for MinSpeechMockVad {
        fn accept_waveform(&mut self, window: &[f32]) {
            let window_start = self.total_samples;
            self.total_samples += window.len();
            let peak = window.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
            if peak >= 0.4 {
                if !self.in_speech {
                    self.current_start = window_start;
                    self.speech_windows = 0;
                }
                self.in_speech = true;
                self.speech_windows += 1;
                self.quiet_run = 0;
                self.buf.extend_from_slice(window);
            } else if self.in_speech {
                self.buf.extend_from_slice(window);
                self.quiet_run += 1;
                if self.speech_windows < self.min_speech_windows {
                    // Discard transient click without emitting a segment.
                    self.in_speech = false;
                    self.speech_windows = 0;
                    self.quiet_run = 0;
                    self.buf.clear();
                } else if self.quiet_run >= 4 {
                    self.in_speech = false;
                    self.speech_windows = 0;
                    self.quiet_run = 0;
                    self.ready.push_back(VadSegment {
                        start_sample: self.current_start,
                        samples: std::mem::take(&mut self.buf),
                    });
                }
            }
        }

        fn is_speech_detected(&self) -> bool {
            self.in_speech
        }

        fn pop_segment(&mut self) -> Option<VadSegment> {
            self.ready.pop_front()
        }

        fn flush(&mut self) {
            if !self.buf.is_empty() && self.speech_windows >= self.min_speech_windows {
                self.in_speech = false;
                self.speech_windows = 0;
                self.quiet_run = 0;
                self.ready.push_back(VadSegment {
                    start_sample: self.current_start,
                    samples: std::mem::take(&mut self.buf),
                });
            } else {
                self.in_speech = false;
                self.speech_windows = 0;
                self.quiet_run = 0;
                self.buf.clear();
            }
        }

        fn reset(&mut self) {
            self.in_speech = false;
            self.speech_windows = 0;
            self.quiet_run = 0;
            self.total_samples = 0;
            self.current_start = 0;
            self.buf.clear();
            self.ready.clear();
        }
    }

    struct SequencedMockDecoder {
        replies: VecDeque<String>,
    }

    impl SttDecoder for SequencedMockDecoder {
        fn decode(&mut self, samples_16k: &[f32]) -> Result<Option<String>, CopilotError> {
            let peak = samples_16k.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
            if peak < 0.2 {
                return Ok(None);
            }
            Ok(self.replies.pop_front())
        }
    }

    struct SequencedMockFactory {
        replies: Vec<String>,
        min_speech_windows: usize,
    }

    impl SttEngineFactory for SequencedMockFactory {
        fn create(&self, _cfg: &SttConfig) -> Result<SttEnginePair, CopilotError> {
            Ok((
                Box::new(SequencedMockDecoder {
                    replies: self.replies.iter().cloned().collect(),
                }),
                Box::new(MinSpeechMockVad::new(self.min_speech_windows)),
            ))
        }
    }

    #[tokio::test]
    async fn controller_pause_grace_combines_continuation_after_mid_sentence_pause() {
        let cfg = SttConfig {
            pause_grace_ms: 280,
            auto_submit: true,
            ..SttConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let (source, pcm_tx) = LiveChannelPcmSource::new();
        let factory = Arc::new(SequencedMockFactory {
            replies: vec!["Check PR 78".into(), "and summarize CI failures".into()],
            min_speech_windows: 2,
        });
        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);

        ctrl.start_listening(true);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !ctrl.is_model_loaded() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // First clause + silence closing VAD segment 1.
        let mut clause1 = vec![0.7_f32; 2_048];
        clause1.extend(vec![0.0_f32; 2_560]);
        pcm_tx.send(clause1).expect("send clause 1");

        // Mid-sentence pause shorter than pause_grace_ms (280 ms): must stay listening and NOT submit!
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(
            ctrl.is_listening(),
            "controller must stay listening during mid-sentence pause grace"
        );
        assert!(
            rx.try_recv().is_err(),
            "first clause must not prematurely auto-send before pause_grace_ms expires"
        );

        // User resumes speaking within the grace window -> cancels grace and appends second clause.
        let mut clause2 = vec![0.7_f32; 2_048];
        clause2.extend(vec![0.0_f32; 2_560]);
        pcm_tx.send(clause2).expect("send clause 2");

        // Now remain quiet past pause_grace_ms while keeping the mic stream open -> auto-sends both!
        let ev = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("combined transcript timeout")
            .expect("combined transcript");
        assert_eq!(ev.text, "Check PR 78 and summarize CI failures");
        assert_eq!(ev.segments.len(), 2);
        assert!(
            ev.capture_ms >= 280,
            "capture_ms should cover total capture duration (got {}ms)",
            ev.capture_ms
        );
        assert!(
            ev.endpoint_ms >= 200,
            "endpoint_ms should reflect pause_grace_ms + finalize wait (got {}ms)",
            ev.endpoint_ms
        );
        assert!(!ctrl.is_listening());

        drop(pcm_tx);
        ctrl.shutdown().await;
    }

    #[tokio::test]
    async fn controller_pause_grace_recovers_after_transient_click_and_still_finalizes() {
        let cfg = SttConfig {
            pause_grace_ms: 200,
            auto_submit: true,
            ..SttConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let (source, pcm_tx) = LiveChannelPcmSource::new();
        let factory = Arc::new(SequencedMockFactory {
            replies: vec!["Open terminal".into(), "phantom click hallucination".into()],
            min_speech_windows: 2,
        });
        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);

        ctrl.start_listening(true);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !ctrl.is_model_loaded() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // Real utterance + silence closing segment 1.
        let mut seg1 = vec![0.7_f32; 2_048];
        seg1.extend(vec![0.0_f32; 2_560]);
        pcm_tx.send(seg1).expect("send seg 1");
        tokio::time::sleep(Duration::from_millis(70)).await;
        assert!(ctrl.is_listening());

        // Single-window click (< min_speech_windows = 2) flickers VAD on then off without emitting.
        pcm_tx.send(vec![0.7_f32; 512]).expect("send click");
        tokio::time::sleep(Duration::from_millis(40)).await;
        pcm_tx
            .send(vec![0.0_f32; 1_024])
            .expect("send post-click silence");

        // Grace window must re-arm and finalize cleanly instead of hanging forever.
        let ev = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("transcript after click timeout")
            .expect("transcript after click");
        assert_eq!(ev.text, "Open terminal");
        assert!(!ctrl.is_listening());

        drop(pcm_tx);
        ctrl.shutdown().await;
    }

    #[tokio::test]
    async fn controller_zero_pause_grace_finalizes_immediately_on_first_segment() {
        let cfg = SttConfig {
            pause_grace_ms: 0,
            auto_submit: true,
            ..SttConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let (source, pcm_tx) = LiveChannelPcmSource::new();
        let factory = Arc::new(SequencedMockFactory {
            replies: vec!["Immediate send".into()],
            min_speech_windows: 2,
        });
        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);

        ctrl.start_listening(true);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !ctrl.is_model_loaded() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let mut seg1 = vec![0.7_f32; 2_048];
        seg1.extend(vec![0.0_f32; 2_560]);
        let t0 = Instant::now();
        pcm_tx.send(seg1).expect("send seg 1");

        let ev = tokio::time::timeout(Duration::from_millis(500), rx.recv())
            .await
            .expect("zero-grace transcript timeout")
            .expect("zero-grace transcript");
        assert_eq!(ev.text, "Immediate send");
        assert!(
            t0.elapsed() < Duration::from_millis(400),
            "pause_grace_ms=0 should finalize immediately without waiting"
        );

        drop(pcm_tx);
        ctrl.shutdown().await;
    }

    #[tokio::test]
    async fn controller_manual_stop_during_pause_grace_finalizes_immediately() {
        let cfg = SttConfig {
            pause_grace_ms: 2_500,
            auto_submit: true,
            ..SttConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let (source, pcm_tx) = LiveChannelPcmSource::new();
        let factory = Arc::new(SequencedMockFactory {
            replies: vec!["Send right now".into()],
            min_speech_windows: 2,
        });
        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);

        ctrl.start_listening(true);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !ctrl.is_model_loaded() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let mut seg1 = vec![0.7_f32; 2_048];
        seg1.extend(vec![0.0_f32; 2_560]);
        pcm_tx.send(seg1).expect("send seg 1");
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(ctrl.is_listening());

        let stop_t0 = Instant::now();
        ctrl.stop_listening();
        let ev = tokio::time::timeout(Duration::from_millis(600), rx.recv())
            .await
            .expect("manual stop transcript timeout")
            .expect("manual stop transcript");
        assert_eq!(ev.text, "Send right now");
        assert!(
            stop_t0.elapsed() < Duration::from_millis(500),
            "manual stop must bypass the remaining pause grace window"
        );

        drop(pcm_tx);
        ctrl.shutdown().await;
    }

    #[tokio::test]
    async fn controller_set_auto_stop_after_segment_arms_pause_grace_and_finalizes() {
        let cfg = SttConfig {
            pause_grace_ms: 150,
            auto_submit: true,
            ..SttConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let (source, pcm_tx) = LiveChannelPcmSource::new();
        let factory = Arc::new(SequencedMockFactory {
            replies: vec!["Quick tap release".into()],
            min_speech_windows: 2,
        });
        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);

        // Start in hybrid pre-release mode (auto_stop_on_pause = false).
        ctrl.start_listening(false);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !ctrl.is_model_loaded() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        let mut seg1 = vec![0.7_f32; 2_048];
        seg1.extend(vec![0.0_f32; 2_560]);
        pcm_tx.send(seg1).expect("send seg 1");
        tokio::time::sleep(Duration::from_millis(80)).await;
        assert!(ctrl.is_listening());

        // Switching to auto-stop after segment 1 already closed must arm grace and finalize.
        ctrl.set_auto_stop_on_pause(true);
        let ev = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("post-toggle transcript timeout")
            .expect("post-toggle transcript");
        assert_eq!(ev.text, "Quick tap release");
        assert!(!ctrl.is_listening());

        drop(pcm_tx);
        ctrl.shutdown().await;
    }

    #[test]
    fn filler_filter_drops_empty_punctuation_and_pure_hesitation_fillers() {
        for filler in [
            "",
            "   \t\n ",
            "...",
            "。",
            "。，、！？…·—,.!?",
            "呃",
            "呃。",
            "额",
            "额...",
            "嗯",
            "嗯.",
            "唔",
            "啊",
            "啊！",
            "哦",
            "哦？",
            "噢",
            "诶",
            "唉",
            "哎",
            "嗯嗯",
            "嗯嗯。",
            "呃呃",
            "呃，嗯。",
            "嗯、啊、哦…",
            "唉，嗯。",
            "uh",
            "um",
            "umm",
            "uhh",
            "er",
            "erm",
            "hmm",
            "hm",
            "ah",
            "ahh",
            "mm",
            "mhm",
            "Uh.",
            "Um...",
            "HMM?!",
            "uh, um...",
            "Uhh, erm!",
            "mm, mhm.",
            "-um-",
            "um — uh",
            "uh - um",
            "呃，um...",
            "uh 嗯。",
            "呃um",
        ] {
            assert!(
                is_trivial_filler_utterance(filler),
                "expected filler utterance {filler:?} to be filtered"
            );
        }
    }

    #[test]
    fn filler_filter_preserves_short_confirmations_and_real_sentences() {
        for real in [
            // Chinese short confirmations, negations, courtesies, and commands
            "好",
            "好的",
            "好。",
            "对",
            "对的",
            "对。",
            "是",
            "是的",
            "行",
            "可以",
            "不",
            "不是",
            "不要",
            "谢谢",
            "谢了",
            "停",
            "停！",
            "别说了",
            "那个",
            "嗯，好的。",
            "哦好",
            "对啊",
            // English short confirmations, greetings, courtesies, and commands
            "yes",
            "Yes.",
            "yeah",
            "yep",
            "no",
            "No!",
            "nope",
            "ok",
            "OK.",
            "okay",
            "stop",
            "Stop!",
            "thanks",
            "thank you",
            "hello",
            "hi",
            "hey",
            "uh-huh",
            "uh-uh",
            "mm-hmm",
            "mm-hm",
            "uh yes",
            "um ok",
            // Real sentences containing fillers
            "呃，帮我查一下",
            "嗯，看看这个 PR",
            "um check the build",
            "uh, run cargo test",
            "um好",
            "yes呃",
            // Short numeric/single-letter replies
            "1",
            "2",
            "〇",
            "a",
            "y",
            "n",
            "u.m.",
            "err",
        ] {
            assert!(
                !is_trivial_filler_utterance(real),
                "expected real utterance {real:?} NOT to be filtered"
            );
        }
    }

    #[test]
    fn stt_config_filter_filler_utterances_defaults_true_and_supports_override() {
        let default_cfg = SttConfig::default();
        assert!(default_cfg.filter_filler_utterances);

        // Omitting the field keeps backward compatibility with existing configs (default true).
        let omitted: SttConfig = serde_json::from_str(r#"{"auto_submit": true}"#).expect("omitted");
        assert!(omitted.filter_filler_utterances);

        let disabled: SttConfig =
            serde_json::from_str(r#"{"filter_filler_utterances": false}"#).expect("disabled");
        assert!(!disabled.filter_filler_utterances);
    }

    #[tokio::test]
    async fn controller_manual_stop_mid_speech_in_auto_stop_mode_flushes_immediately() {
        let cfg = SttConfig {
            pause_grace_ms: 2_500,
            auto_submit: true,
            ..SttConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let (source, pcm_tx) = LiveChannelPcmSource::new();
        let factory = Arc::new(SequencedMockFactory {
            replies: vec!["Check PR 85".into(), "right now".into()],
            min_speech_windows: 2,
        });
        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);

        // Start in hands-free auto-send mode (`auto_stop_on_pause = true`).
        ctrl.start_listening(true);
        let deadline = Instant::now() + Duration::from_secs(2);
        while !ctrl.is_model_loaded() && Instant::now() < deadline {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        // First clause closes VAD segment 1 and enters the 2.5s pause grace window; then user
        // immediately begins speaking clause 2 with ZERO trailing silence (VAD still active).
        let mut clause1 = vec![0.7_f32; 2_048];
        clause1.extend(vec![0.0_f32; 2_560]);
        pcm_tx.send(clause1).expect("send clause 1");
        tokio::time::sleep(Duration::from_millis(60)).await;

        let clause2_mid_speech = vec![0.7_f32; 2_048];
        pcm_tx
            .send(clause2_mid_speech)
            .expect("send mid-speech clause 2");
        tokio::time::sleep(Duration::from_millis(60)).await;
        assert!(ctrl.is_listening());
        assert!(
            rx.try_recv().is_err(),
            "utterance must still be open before manual early-send stop"
        );

        // Manual early-send (`Option`/`Alt` tap -> `StopVoiceInput` -> `stop_listening()`) must
        // immediately flush both the prior segment and the open mid-speech buffer without waiting
        // for VAD silence or pause_grace_ms.
        let stop_t0 = Instant::now();
        ctrl.stop_listening();
        let ev = tokio::time::timeout(Duration::from_millis(600), rx.recv())
            .await
            .expect("early-send mid-speech transcript timeout")
            .expect("early-send mid-speech transcript");
        assert_eq!(ev.text, "Check PR 85 right now");
        assert_eq!(ev.segments.len(), 2);
        assert!(ev.auto_submit);
        assert_eq!(ev.target, SttTarget::Copilot);
        assert!(!ctrl.is_listening());
        assert!(
            stop_t0.elapsed() < Duration::from_millis(500),
            "early-send stop must flush immediately without waiting for silence timeout"
        );

        drop(pcm_tx);
        ctrl.shutdown().await;
    }

    #[tokio::test]
    async fn controller_tags_dictation_target_and_works_when_copilot_stt_disabled() {
        let cfg = SttConfig {
            enabled: false,
            pause_grace_ms: 0,
            auto_submit: true,
            ..SttConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let (source, pcm_tx) = LiveChannelPcmSource::new();
        let factory = Arc::new(SequencedMockFactory {
            replies: vec!["Hello dictation 你好".into()],
            min_speech_windows: 2,
        });
        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);
        let mut status_rx = ctrl.subscribe_status();

        // Copilot voice is ignored when `stt.enabled = false`.
        ctrl.start_listening(true);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!ctrl.is_listening());

        // Standalone Dictation still activates cleanly on the shared STT pipeline.
        ctrl.start_listening_for(true, SttTarget::Dictation);
        let deadline = Instant::now() + Duration::from_secs(2);
        while status_rx.borrow().phase != SttPhase::Listening && Instant::now() < deadline {
            let _ = tokio::time::timeout(Duration::from_millis(50), status_rx.changed()).await;
        }
        assert_eq!(status_rx.borrow().phase, SttPhase::Listening);
        assert_eq!(status_rx.borrow().target, SttTarget::Dictation);

        let mut seg = vec![0.7_f32; 2_048];
        seg.extend(vec![0.0_f32; 2_560]);
        pcm_tx.send(seg).expect("send dictation speech");

        let ev = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("dictation transcript timeout")
            .expect("dictation transcript");
        assert_eq!(ev.text, "Hello dictation 你好");
        assert_eq!(ev.target, SttTarget::Dictation);
        assert_eq!(status_rx.borrow().phase, SttPhase::Idle);
        assert_eq!(status_rx.borrow().target, SttTarget::Copilot);

        drop(pcm_tx);
        ctrl.shutdown().await;
    }

    #[tokio::test]
    async fn controller_handsfree_dictation_never_auto_stops_on_silence_and_stops_on_manual_or_cancel()
     {
        let cfg = SttConfig {
            enabled: true,
            pause_grace_ms: 0,
            auto_submit: true,
            ..SttConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let (source, pcm_tx) = LiveChannelPcmSource::new();
        let factory = Arc::new(SequencedMockFactory {
            replies: vec![
                "First dictated sentence.".into(),
                "Second after long pause.".into(),
                "Discarded on Esc.".into(),
            ],
            min_speech_windows: 2,
        });
        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);
        let mut status_rx = ctrl.subscribe_status();

        // Hands-free double-Control dictation starts with `auto_stop_on_pause = false`.
        ctrl.start_listening_for(false, SttTarget::Dictation);
        let deadline = Instant::now() + Duration::from_secs(2);
        while status_rx.borrow().phase != SttPhase::Listening && Instant::now() < deadline {
            let _ = tokio::time::timeout(Duration::from_millis(50), status_rx.changed()).await;
        }
        assert_eq!(status_rx.borrow().phase, SttPhase::Listening);
        assert_eq!(status_rx.borrow().target, SttTarget::Dictation);

        // Segment 1 followed by silence: must stay listening and NEVER auto-stop.
        let mut seg1 = vec![0.7_f32; 2_048];
        seg1.extend(vec![0.0_f32; 3_072]);
        pcm_tx.send(seg1).expect("send dictation seg1");
        assert!(
            tokio::time::timeout(Duration::from_millis(220), rx.recv())
                .await
                .is_err(),
            "hands-free dictation must not auto-stop after silence/pause"
        );
        assert!(ctrl.is_listening());
        assert_eq!(status_rx.borrow().phase, SttPhase::Listening);

        // Segment 2 followed by another pause: still stays listening and accumulates.
        let mut seg2 = vec![0.7_f32; 2_048];
        seg2.extend(vec![0.0_f32; 3_072]);
        pcm_tx.send(seg2).expect("send dictation seg2");
        assert!(
            tokio::time::timeout(Duration::from_millis(220), rx.recv())
                .await
                .is_err(),
            "hands-free dictation must remain open across multiple silence pauses"
        );
        assert!(ctrl.is_listening());

        // Explicit manual stop (single Control tap) flushes and returns combined transcript.
        ctrl.stop_listening();
        let ev = tokio::time::timeout(Duration::from_secs(2), rx.recv())
            .await
            .expect("manual stop transcript timeout")
            .expect("manual stop transcript");
        assert_eq!(ev.text, "First dictated sentence. Second after long pause.");
        assert_eq!(ev.segments.len(), 2);
        assert_eq!(ev.target, SttTarget::Dictation);
        assert!(!ctrl.is_listening());
        assert_eq!(status_rx.borrow().phase, SttPhase::Idle);

        drop(pcm_tx);
        ctrl.shutdown().await;

        // Second hands-free session cancelled via Esc (`cancel_listening`) stops cleanly with no transcript.
        let cfg2 = SttConfig {
            enabled: true,
            pause_grace_ms: 0,
            auto_submit: true,
            ..SttConfig::default()
        };
        let echo_guard2 = Arc::new(TtsEchoGuard::new());
        let (source2, pcm_tx2) = LiveChannelPcmSource::new();
        let factory2 = Arc::new(SequencedMockFactory {
            replies: vec!["Discarded on Esc.".into()],
            min_speech_windows: 2,
        });
        let (ctrl2, mut rx2) = SttController::with_backends(cfg2, echo_guard2, source2, factory2);
        let mut status_rx2 = ctrl2.subscribe_status();

        ctrl2.start_listening_for(false, SttTarget::Dictation);
        let deadline2 = Instant::now() + Duration::from_secs(2);
        while status_rx2.borrow().phase != SttPhase::Listening && Instant::now() < deadline2 {
            let _ = tokio::time::timeout(Duration::from_millis(50), status_rx2.changed()).await;
        }
        assert_eq!(status_rx2.borrow().phase, SttPhase::Listening);

        let mut seg3 = vec![0.7_f32; 2_048];
        seg3.extend(vec![0.0_f32; 3_072]);
        pcm_tx2.send(seg3).expect("send dictation seg3");
        tokio::time::sleep(Duration::from_millis(120)).await;
        assert!(ctrl2.is_listening());

        ctrl2.cancel_listening();
        let cancel_deadline = Instant::now() + Duration::from_secs(2);
        while status_rx2.borrow().phase != SttPhase::Idle && Instant::now() < cancel_deadline {
            let _ = tokio::time::timeout(Duration::from_millis(50), status_rx2.changed()).await;
        }
        assert_eq!(status_rx2.borrow().phase, SttPhase::Idle);
        assert!(!ctrl2.is_listening());
        assert!(
            tokio::time::timeout(Duration::from_millis(150), rx2.recv())
                .await
                .is_err(),
            "Esc cancel must discard buffered dictation without emitting a transcript"
        );

        drop(pcm_tx2);
        ctrl2.shutdown().await;
    }

    #[tokio::test]
    async fn controller_preserves_distinct_targets_across_alternating_captures() {
        let mut samples = vec![0.7_f32; 2_048];
        samples.extend(vec![0.0_f32; 2_560]);

        let cfg = SttConfig {
            enabled: true,
            pause_grace_ms: 0,
            auto_submit: true,
            ..SttConfig::default()
        };
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let source = Arc::new(InMemoryPcmSource::new(samples));
        let factory = Arc::new(SequencedMockFactory {
            replies: vec!["Copilot prompt".into(), "Dictated sentence".into()],
            min_speech_windows: 2,
        });
        let (ctrl, mut rx) = SttController::with_backends(cfg, echo_guard, source, factory);

        // Turn 1: Copilot voice.
        ctrl.start_listening_for(true, SttTarget::Copilot);
        let ev1 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
            .await
            .expect("copilot ev timeout")
            .expect("copilot ev");
        assert_eq!(ev1.text, "Copilot prompt");
        assert_eq!(ev1.target, SttTarget::Copilot);

        // Turn 2: Dictation on the same already-loaded pipeline.
        ctrl.start_listening_for(true, SttTarget::Dictation);
        let ev2 = tokio::time::timeout(Duration::from_secs(3), rx.recv())
            .await
            .expect("dictation ev timeout")
            .expect("dictation ev");
        assert_eq!(ev2.text, "Dictated sentence");
        assert_eq!(ev2.target, SttTarget::Dictation);

        ctrl.shutdown().await;
    }

    #[tokio::test]
    async fn controller_attributes_audio_start_error_to_failing_target() {
        struct FailingAudioSource;
        impl AudioInputSource for FailingAudioSource {
            fn start(
                &self,
                _echo_guard: Arc<TtsEchoGuard>,
                _chunk_tx: std::sync::mpsc::SyncSender<Vec<f32>>,
                _rms_tx: watch::Sender<f32>,
                _stop_flag: Arc<AtomicBool>,
            ) -> Result<Box<dyn AudioInputHandle>, CopilotError> {
                Err(CopilotError::Stt("microphone permission denied".into()))
            }
        }

        let cfg = SttConfig::default();
        let echo_guard = Arc::new(TtsEchoGuard::new());
        let source = Arc::new(FailingAudioSource);
        let factory = Arc::new(MockFactory {
            reply: "unused".into(),
        });
        let (ctrl, _rx) = SttController::with_backends(cfg, echo_guard, source, factory);
        let mut status_rx = ctrl.subscribe_status();

        // Dictation mic-open error must stamp `last_error_target == Dictation`.
        ctrl.start_listening_for(true, SttTarget::Dictation);
        tokio::time::timeout(Duration::from_secs(2), status_rx.changed())
            .await
            .expect("dictation error status timeout")
            .expect("status channel");
        let st1 = status_rx.borrow().clone();
        assert_eq!(st1.error_seq, 1);
        assert_eq!(st1.last_error_target, SttTarget::Dictation);
        assert!(
            st1.last_error
                .as_deref()
                .is_some_and(|e| e.contains("microphone permission denied"))
        );

        // Subsequent Copilot mic-open error must stamp `last_error_target == Copilot`.
        ctrl.start_listening_for(true, SttTarget::Copilot);
        tokio::time::timeout(Duration::from_secs(2), status_rx.changed())
            .await
            .expect("copilot error status timeout")
            .expect("status channel");
        let st2 = status_rx.borrow().clone();
        assert_eq!(st2.error_seq, 2);
        assert_eq!(st2.last_error_target, SttTarget::Copilot);

        ctrl.shutdown().await;
    }
}
