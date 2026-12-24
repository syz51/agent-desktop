//! Pure-Rust audio playback sink abstraction, echo-guard synchronization hook
//! for SenseVoice STT (`agent-desktop-57`), WAV encoder, and macOS CoreAudio
//! playback via `cpal` (`#![forbid(unsafe_code)]`).

#[cfg(target_os = "macos")]
use std::collections::VecDeque;
use std::io::Write as _;
use std::path::Path;
#[cfg(target_os = "macos")]
use std::sync::Condvar;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
#[cfg(target_os = "macos")]
use std::time::{Duration, Instant};

use tokio::sync::watch;

use crate::types::CopilotError;

/// Shared, real-time-safe echo guard indicating whether Copilot TTS audio is
/// currently playing through the speaker.
///
/// Designed so SenseVoice STT (`agent-desktop-57`) can check [`Self::is_speaking`]
/// lock-free inside its `cpal` microphone capture callback or subscribe via
/// [`Self::subscribe`] to pause/gate mic capture automatically while TTS plays.
#[derive(Debug)]
pub struct TtsEchoGuard {
    speaking: AtomicBool,
    tx: watch::Sender<bool>,
}

impl Default for TtsEchoGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl TtsEchoGuard {
    /// Create a new echo guard initialized to silent (`speaking = false`).
    #[must_use]
    pub fn new() -> Self {
        let (tx, _rx) = watch::channel(false);
        Self {
            speaking: AtomicBool::new(false),
            tx,
        }
    }

    /// Lock-free check suitable for real-time audio capture callbacks.
    #[must_use]
    pub fn is_speaking(&self) -> bool {
        self.speaking.load(Ordering::Acquire)
    }

    /// Subscribe to speaking-state transitions (`true` when TTS playback starts,
    /// `false` as soon as playback drains or barge-in clears the queue).
    #[must_use]
    pub fn subscribe(&self) -> watch::Receiver<bool> {
        self.tx.subscribe()
    }

    /// Update speaking state and broadcast transitions to subscribers.
    pub fn set_speaking(&self, speaking: bool) {
        let prev = self.speaking.swap(speaking, Ordering::AcqRel);
        if prev != speaking {
            let _ = self.tx.send(speaking);
        }
    }
}

/// Shared error-callback type invoked on asynchronous audio output failures.
pub type AudioOutputErrorCallback = Arc<dyn Fn(String) + Send + Sync>;

/// Abstract audio output sink used by [`crate::tts::TtsController`].
///
/// Implemented by `CpalAudioSink` on macOS for live CoreAudio playback and by
/// [`NullAudioSink`] / [`RecordingAudioSink`] for headless CLI (`--no-audio`)
/// and deterministic unit/integration tests on both macOS and Linux.
pub trait AudioOutputSink: Send + Sync {
    /// Append mono `f32` PCM samples (`-1.0..=1.0`) at `sample_rate` Hz to the playback queue.
    fn enqueue(&self, samples: Vec<f32>, sample_rate: u32) -> Result<(), CopilotError>;

    /// Immediately clear all queued audio (`< 20 ms` barge-in guarantee) and mark echo guard silent.
    fn flush_immediately(&self);

    /// Return `true` while audio samples are queued or actively playing.
    fn is_playing(&self) -> bool;

    /// Block until all currently queued audio finishes playing or `cancel` is tripped.
    fn wait_until_drained(&self, cancel: &AtomicBool);

    /// Shared echo guard synchronized with this sink's playback state.
    fn echo_guard(&self) -> Arc<TtsEchoGuard>;

    /// Register an optional callback invoked whenever asynchronous audio output
    /// fails (e.g., missing output device or CoreAudio stream error) so controllers
    /// can surface playback errors instead of dropping speech silently.
    fn set_error_callback(&self, _cb: AudioOutputErrorCallback) {}

    /// Release any underlying OS audio stream cleanly.
    fn shutdown(&self) {
        self.flush_immediately();
    }
}

/// No-op audio sink for headless tests or `--no-audio` CLI invocations.
#[derive(Debug)]
pub struct NullAudioSink {
    echo_guard: Arc<TtsEchoGuard>,
}

impl NullAudioSink {
    #[must_use]
    pub fn new(echo_guard: Arc<TtsEchoGuard>) -> Self {
        Self { echo_guard }
    }
}

impl AudioOutputSink for NullAudioSink {
    fn enqueue(&self, _samples: Vec<f32>, _sample_rate: u32) -> Result<(), CopilotError> {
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
}

/// Captured PCM chunk stored by [`RecordingAudioSink`].
#[derive(Debug, Clone, PartialEq)]
pub struct RecordedAudioChunk {
    pub samples: Vec<f32>,
    pub sample_rate: u32,
}

/// In-memory recording sink for deterministic unit/integration tests and `--out-wav` capture.
#[derive(Debug)]
pub struct RecordingAudioSink {
    echo_guard: Arc<TtsEchoGuard>,
    chunks: Mutex<Vec<RecordedAudioChunk>>,
    playing: AtomicBool,
    flush_count: AtomicU64,
}

impl RecordingAudioSink {
    #[must_use]
    pub fn new(echo_guard: Arc<TtsEchoGuard>) -> Self {
        Self {
            echo_guard,
            chunks: Mutex::new(Vec::new()),
            playing: AtomicBool::new(false),
            flush_count: AtomicU64::new(0),
        }
    }

    /// Snapshot all recorded chunks currently held (chunks cleared on `flush_immediately`
    /// if `clear_on_flush` semantics apply — `RecordingAudioSink` clears active queue
    /// and retains a separate total counter).
    #[must_use]
    pub fn chunks(&self) -> Vec<RecordedAudioChunk> {
        self.chunks.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// Concatenate all recorded samples at their recorded sample rate.
    #[must_use]
    pub fn all_samples(&self) -> (Vec<f32>, u32) {
        let guard = match self.chunks.lock() {
            Ok(g) => g,
            Err(_) => return (Vec::new(), 24_000),
        };
        let sr = guard.first().map_or(24_000, |c| c.sample_rate);
        let mut all = Vec::new();
        for chunk in guard.iter() {
            all.extend_from_slice(&chunk.samples);
        }
        (all, sr)
    }

    /// Number of times [`AudioOutputSink::flush_immediately`] was invoked.
    #[must_use]
    pub fn flush_count(&self) -> u64 {
        self.flush_count.load(Ordering::Acquire)
    }

    /// Mark playback as finished in tests that simulate real-time draining.
    pub fn mark_drained(&self) {
        self.playing.store(false, Ordering::Release);
        self.echo_guard.set_speaking(false);
    }
}

impl AudioOutputSink for RecordingAudioSink {
    fn enqueue(&self, samples: Vec<f32>, sample_rate: u32) -> Result<(), CopilotError> {
        if samples.is_empty() {
            return Ok(());
        }
        self.playing.store(true, Ordering::Release);
        self.echo_guard.set_speaking(true);
        if let Ok(mut guard) = self.chunks.lock() {
            guard.push(RecordedAudioChunk {
                samples,
                sample_rate,
            });
        }
        Ok(())
    }

    fn flush_immediately(&self) {
        self.flush_count.fetch_add(1, Ordering::AcqRel);
        if let Ok(mut guard) = self.chunks.lock() {
            guard.clear();
        }
        self.playing.store(false, Ordering::Release);
        self.echo_guard.set_speaking(false);
    }

    fn is_playing(&self) -> bool {
        self.playing.load(Ordering::Acquire)
    }

    fn wait_until_drained(&self, _cancel: &AtomicBool) {
        self.playing.store(false, Ordering::Release);
        self.echo_guard.set_speaking(false);
    }

    fn echo_guard(&self) -> Arc<TtsEchoGuard> {
        Arc::clone(&self.echo_guard)
    }
}

/// Linearly resample mono `f32` PCM from `src_rate` Hz to `dst_rate` Hz.
#[must_use]
pub fn resample_mono_linear(samples: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if samples.is_empty() || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return samples.to_vec();
    }
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let out_len = ((samples.len() as f64) / ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_len);
    let last_idx = samples.len() - 1;
    for i in 0..out_len {
        let pos = (i as f64) * ratio;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let idx = (pos.floor() as usize).min(last_idx);
        let frac = (pos - idx as f64) as f32;
        let s0 = samples[idx];
        let s1 = samples[(idx + 1).min(last_idx)];
        out.push(s0 + (s1 - s0) * frac);
    }
    out
}

/// Write mono `f32` PCM samples (`-1.0..=1.0`) as a standard 16-bit PCM WAV file.
pub fn write_pcm_f32_wav(
    path: &Path,
    samples: &[f32],
    sample_rate: u32,
) -> Result<(), CopilotError> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| {
            CopilotError::Tts(format!(
                "failed creating WAV parent directory {}: {e}",
                parent.display()
            ))
        })?;
    }
    let data_bytes = u32::try_from(samples.len().saturating_mul(2))
        .map_err(|_| CopilotError::InvalidInput("WAV buffer exceeds 4 GiB RIFF limit".into()))?;
    let riff_size = 36u32.saturating_add(data_bytes);
    let byte_rate = sample_rate.saturating_mul(2);

    let mut file = std::fs::File::create(path)
        .map_err(|e| CopilotError::Tts(format!("failed creating WAV {}: {e}", path.display())))?;
    file.write_all(b"RIFF")
        .and_then(|()| file.write_all(&riff_size.to_le_bytes()))
        .and_then(|()| file.write_all(b"WAVE"))
        .and_then(|()| file.write_all(b"fmt "))
        .and_then(|()| file.write_all(&16u32.to_le_bytes()))
        .and_then(|()| file.write_all(&1u16.to_le_bytes())) // PCM
        .and_then(|()| file.write_all(&1u16.to_le_bytes())) // mono
        .and_then(|()| file.write_all(&sample_rate.to_le_bytes()))
        .and_then(|()| file.write_all(&byte_rate.to_le_bytes()))
        .and_then(|()| file.write_all(&2u16.to_le_bytes())) // block align
        .and_then(|()| file.write_all(&16u16.to_le_bytes())) // bits per sample
        .and_then(|()| file.write_all(b"data"))
        .and_then(|()| file.write_all(&data_bytes.to_le_bytes()))
        .map_err(|e| CopilotError::Tts(format!("failed writing WAV header: {e}")))?;

    let mut buf = Vec::with_capacity(samples.len().saturating_mul(2));
    for &s in samples {
        let clamped = s.clamp(-1.0, 1.0);
        #[allow(clippy::cast_possible_truncation)]
        let q = (clamped * 32767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    file.write_all(&buf)
        .map_err(|e| CopilotError::Tts(format!("failed writing WAV samples: {e}")))?;
    file.flush()
        .map_err(|e| CopilotError::Tts(format!("failed flushing WAV file: {e}")))?;
    Ok(())
}

/// Shared FIFO sample buffer used by the live macOS `cpal` audio sink.
#[cfg(target_os = "macos")]
#[derive(Debug)]
struct PcmRingState {
    /// Queued mono samples already resampled to the output device sample rate.
    queue: VecDeque<f32>,
    /// True while the audio callback has not yet observed an empty queue after enqueue.
    playing: bool,
    /// True once `shutdown()` has been requested.
    shutdown: bool,
    /// True when CoreAudio reported a fatal stream error and the active stream must be rebuilt.
    stream_needs_reset: bool,
    /// Consecutive stream error resets without audio successfully draining (caps retry loops).
    consecutive_resets: u32,
    /// Consecutive `DeviceChanged` stream rebuilds without audio successfully playing (caps flapping devices).
    consecutive_device_changes: u32,
    /// Last timestamp when samples were actively played or enqueued.
    last_activity: Instant,
}

#[cfg(target_os = "macos")]
impl PcmRingState {
    fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            playing: false,
            shutdown: false,
            stream_needs_reset: false,
            consecutive_resets: 0,
            consecutive_device_changes: 0,
            last_activity: Instant::now(),
        }
    }
}

#[cfg(target_os = "macos")]
type AudioErrorCallbackSlot = Arc<Mutex<Option<AudioOutputErrorCallback>>>;

/// Maximum automatic CoreAudio stream rebuilds before dropping the current buffer to avoid
/// tight rebuild loops on persistent post-start stream errors.
#[cfg(target_os = "macos")]
const MAX_STREAM_RESET_RETRIES: u32 = 2;

/// Maximum consecutive silent rebuilds on `DeviceChanged` without successfully playing frames
/// before dropping the queued buffer so a flapping audio device cannot loop forever or wedge
/// `TtsEchoGuard` speaking state.
#[cfg(target_os = "macos")]
const MAX_DEVICE_CHANGE_RETRIES: u32 = 5;

/// Short interruptible backoff before rebuilding a CoreAudio stream after a fatal error.
#[cfg(target_os = "macos")]
const STREAM_RESET_BACKOFF: Duration = Duration::from_millis(50);

#[cfg(target_os = "macos")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AudioThreadAction {
    OpenStream,
    CloseStream,
    ResetStream,
    Shutdown,
}

#[cfg(target_os = "macos")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CpalErrorAction {
    /// Transient xrun/realtime notice: keep the stream running.
    Ignore,
    /// Output device or sample rate changed (e.g. Bluetooth A2DP <-> HFP): rebuild
    /// the CoreAudio stream cleanly without counting as a fatal error or dropping queued audio.
    RebuildSilent,
    /// Fatal stream error: surface error callback, count retries, and rebuild (dropping
    /// queued audio on `DeviceNotAvailable` or after retry exhaustion).
    FatalReset { drop_queued: bool },
}

#[cfg(target_os = "macos")]
fn classify_cpal_error(kind: cpal::ErrorKind) -> CpalErrorAction {
    match kind {
        cpal::ErrorKind::RealtimeDenied | cpal::ErrorKind::Xrun => CpalErrorAction::Ignore,
        cpal::ErrorKind::DeviceChanged => CpalErrorAction::RebuildSilent,
        cpal::ErrorKind::DeviceNotAvailable => CpalErrorAction::FatalReset { drop_queued: true },
        _ => CpalErrorAction::FatalReset { drop_queued: false },
    }
}

/// Apply a non-fatal output device change (`DeviceChanged`) to `state`.
///
/// Marks `stream_needs_reset` so the audio thread tears down the stale stream, re-queries
/// the new default output device/sample rate, and resamples any queued frames on the fly
/// without surfacing a spurious error toast or incrementing fatal `consecutive_resets`.
/// Bounded by `MAX_DEVICE_CHANGE_RETRIES` so a flapping audio device drops queued audio
/// instead of spinning forever or wedging `TtsEchoGuard`.
/// Returns `(idle, device_change_count)` where `idle == true` signals callers to clear `TtsEchoGuard`.
#[cfg(target_os = "macos")]
fn apply_device_changed_state(state: &mut PcmRingState) -> (bool, u32) {
    state.stream_needs_reset = true;
    state.consecutive_device_changes = state.consecutive_device_changes.saturating_add(1);
    state.last_activity = Instant::now();
    if state.consecutive_device_changes > MAX_DEVICE_CHANGE_RETRIES {
        state.queue.clear();
    }
    let idle = if state.queue.is_empty() {
        state.playing = false;
        true
    } else {
        false
    };
    (idle, state.consecutive_device_changes)
}

/// Apply a fatal CoreAudio stream error to `state`.
///
/// Always flags `stream_needs_reset` so the audio thread tears down the dead/paused
/// stream. Drops queued samples on `force_drop_queued` (e.g. `DeviceNotAvailable`) or
/// once consecutive rebuild retries exceed `MAX_STREAM_RESET_RETRIES`. Returns `true`
/// when playback is now idle (`queue` empty) so callers clear `TtsEchoGuard`.
#[cfg(target_os = "macos")]
fn apply_stream_error_state(state: &mut PcmRingState, force_drop_queued: bool) -> bool {
    state.stream_needs_reset = true;
    state.consecutive_resets = state.consecutive_resets.saturating_add(1);
    state.last_activity = Instant::now();
    if force_drop_queued || state.consecutive_resets > MAX_STREAM_RESET_RETRIES {
        state.queue.clear();
    }
    if state.queue.is_empty() {
        state.playing = false;
        true
    } else {
        false
    }
}

#[cfg(target_os = "macos")]
fn report_audio_error(error_cb: &AudioErrorCallbackSlot, msg: String) {
    tracing::warn!("{msg}");
    let cb = error_cb.lock().ok().and_then(|g| g.clone());
    if let Some(cb) = cb {
        cb(msg);
    }
}

/// Default platform audio output sink: live CoreAudio via `cpal` on macOS,
/// silent [`NullAudioSink`] on non-macOS platforms (keeping Linux CI free of ALSA deps).
#[must_use]
pub fn default_audio_sink(echo_guard: Arc<TtsEchoGuard>) -> Arc<dyn AudioOutputSink> {
    #[cfg(target_os = "macos")]
    {
        Arc::new(CpalAudioSink::new(echo_guard))
    }
    #[cfg(not(target_os = "macos"))]
    {
        Arc::new(NullAudioSink::new(echo_guard))
    }
}

/// Live macOS CoreAudio playback sink powered by `cpal` (`#![forbid(unsafe_code)]`).
///
/// Opens the CoreAudio output stream lazily on the first non-empty PCM chunk on a
/// dedicated lightweight audio thread and closes it automatically after 3 seconds
/// of silence so idle CPU stays at 0%. [`Self::flush_immediately`] clears the
/// entire PCM queue in `< 1 ms` for instant barge-in.
#[cfg(target_os = "macos")]
pub struct CpalAudioSink {
    echo_guard: Arc<TtsEchoGuard>,
    ring: Arc<(Mutex<PcmRingState>, Condvar)>,
    device_rate: Arc<AtomicU64>,
    error_cb: AudioErrorCallbackSlot,
    thread_started: AtomicBool,
}

#[cfg(target_os = "macos")]
impl std::fmt::Debug for CpalAudioSink {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpalAudioSink")
            .field("device_rate", &self.device_rate.load(Ordering::Relaxed))
            .field("is_playing", &self.is_playing())
            .finish()
    }
}

#[cfg(target_os = "macos")]
impl CpalAudioSink {
    /// Idle duration after playback drains before closing the CoreAudio stream.
    const STREAM_IDLE_CLOSE: Duration = Duration::from_secs(3);

    /// Construct a new lazy CoreAudio playback sink bound to `echo_guard`.
    #[must_use]
    pub fn new(echo_guard: Arc<TtsEchoGuard>) -> Self {
        let initial_rate = probe_default_output_sample_rate().unwrap_or(48_000);
        Self {
            echo_guard,
            ring: Arc::new((Mutex::new(PcmRingState::new()), Condvar::new())),
            device_rate: Arc::new(AtomicU64::new(u64::from(initial_rate))),
            error_cb: Arc::new(Mutex::new(None)),
            thread_started: AtomicBool::new(false),
        }
    }

    fn ensure_audio_thread(&self) -> Result<(), CopilotError> {
        if self
            .thread_started
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Ok(());
        }
        let ring = Arc::clone(&self.ring);
        let echo_guard = Arc::clone(&self.echo_guard);
        let device_rate = Arc::clone(&self.device_rate);
        let error_cb = Arc::clone(&self.error_cb);
        std::thread::Builder::new()
            .name("desktop-copilot-tts-audio".into())
            .spawn(move || {
                run_cpal_audio_thread(ring, echo_guard, device_rate, error_cb);
            })
            .map_err(|err| {
                self.thread_started.store(false, Ordering::Release);
                CopilotError::Tts(format!("failed spawning TTS audio playback thread: {err}"))
            })?;
        Ok(())
    }
}

#[cfg(target_os = "macos")]
impl AudioOutputSink for CpalAudioSink {
    fn enqueue(&self, samples: Vec<f32>, sample_rate: u32) -> Result<(), CopilotError> {
        if samples.is_empty() {
            return Ok(());
        }
        self.ensure_audio_thread()?;
        let target_rate = u32::try_from(self.device_rate.load(Ordering::Acquire))
            .unwrap_or(48_000)
            .max(8_000);
        let resampled = resample_mono_linear(&samples, sample_rate, target_rate);
        let (lock, cvar) = &*self.ring;
        let mut state = lock
            .lock()
            .map_err(|_| CopilotError::Tts("TTS audio ring mutex poisoned".into()))?;
        if state.shutdown {
            return Ok(());
        }
        if !state.playing && state.queue.is_empty() {
            state.consecutive_resets = 0;
            state.consecutive_device_changes = 0;
        }
        state.queue.extend(resampled);
        state.playing = true;
        state.last_activity = Instant::now();
        self.echo_guard.set_speaking(true);
        cvar.notify_all();
        Ok(())
    }

    fn flush_immediately(&self) {
        let (lock, cvar) = &*self.ring;
        if let Ok(mut state) = lock.lock() {
            state.queue.clear();
            state.playing = false;
            state.consecutive_resets = 0;
            state.consecutive_device_changes = 0;
            state.last_activity = Instant::now();
            cvar.notify_all();
        }
        self.echo_guard.set_speaking(false);
    }

    fn is_playing(&self) -> bool {
        let (lock, _) = &*self.ring;
        lock.lock()
            .map(|s| s.playing || !s.queue.is_empty())
            .unwrap_or(false)
    }

    fn wait_until_drained(&self, cancel: &AtomicBool) {
        let (lock, cvar) = &*self.ring;
        let Ok(mut state) = lock.lock() else {
            return;
        };
        while !state.shutdown && (state.playing || !state.queue.is_empty()) {
            if cancel.load(Ordering::Acquire) {
                state.queue.clear();
                state.playing = false;
                self.echo_guard.set_speaking(false);
                cvar.notify_all();
                return;
            }
            let Ok((guard, _)) = cvar.wait_timeout(state, Duration::from_millis(25)) else {
                return;
            };
            state = guard;
        }
    }

    fn echo_guard(&self) -> Arc<TtsEchoGuard> {
        Arc::clone(&self.echo_guard)
    }

    fn set_error_callback(&self, cb: AudioOutputErrorCallback) {
        if let Ok(mut guard) = self.error_cb.lock() {
            *guard = Some(cb);
        }
    }

    fn shutdown(&self) {
        let (lock, cvar) = &*self.ring;
        if let Ok(mut state) = lock.lock() {
            state.queue.clear();
            state.playing = false;
            state.shutdown = true;
            cvar.notify_all();
        }
        self.echo_guard.set_speaking(false);
    }
}

#[cfg(target_os = "macos")]
impl Drop for CpalAudioSink {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(target_os = "macos")]
fn probe_default_output_sample_rate() -> Option<u32> {
    use cpal::traits::{DeviceTrait as _, HostTrait as _};
    let host = cpal::default_host();
    let device = host.default_output_device()?;
    let config = device.default_output_config().ok()?;
    Some(config.sample_rate())
}

#[cfg(target_os = "macos")]
fn run_cpal_audio_thread(
    ring: Arc<(Mutex<PcmRingState>, Condvar)>,
    echo_guard: Arc<TtsEchoGuard>,
    device_rate: Arc<AtomicU64>,
    error_cb: AudioErrorCallbackSlot,
) {
    use cpal::traits::{DeviceTrait as _, HostTrait as _, StreamTrait as _};

    let (lock, cvar) = &*ring;
    let mut active_stream: Option<cpal::Stream> = None;

    loop {
        let action = {
            let Ok(mut state) = lock.lock() else {
                break;
            };
            loop {
                if state.shutdown {
                    break AudioThreadAction::Shutdown;
                }
                if state.stream_needs_reset {
                    state.stream_needs_reset = false;
                    break AudioThreadAction::ResetStream;
                }
                if !state.queue.is_empty() && active_stream.is_none() {
                    break AudioThreadAction::OpenStream;
                }
                if active_stream.is_some()
                    && state.queue.is_empty()
                    && !state.playing
                    && state.last_activity.elapsed() >= CpalAudioSink::STREAM_IDLE_CLOSE
                {
                    break AudioThreadAction::CloseStream;
                }
                let wait_dur = if active_stream.is_some() {
                    Duration::from_millis(150)
                } else {
                    Duration::from_secs(5)
                };
                let Ok((guard, _)) = cvar.wait_timeout(state, wait_dur) else {
                    drop(active_stream.take());
                    echo_guard.set_speaking(false);
                    return;
                };
                state = guard;
            }
        };

        match action {
            AudioThreadAction::Shutdown => {
                drop(active_stream.take());
                echo_guard.set_speaking(false);
                return;
            }
            AudioThreadAction::CloseStream => {
                // Drop CoreAudio stream outside the ring mutex so audio callback teardown
                // never contends with the ring lock.
                drop(active_stream.take());
                if let Ok(mut state) = lock.lock() {
                    state.consecutive_resets = 0;
                    state.consecutive_device_changes = 0;
                }
                continue;
            }
            AudioThreadAction::ResetStream => {
                // Drop CoreAudio stream outside the ring mutex, clear stuck playing state if
                // the queue is already empty, and apply an interruptible backoff before retry.
                drop(active_stream.take());
                let should_backoff = if let Ok(mut state) = lock.lock() {
                    if state.queue.is_empty() {
                        if state.playing {
                            state.playing = false;
                            cvar.notify_all();
                        }
                        false
                    } else if !state.shutdown {
                        let _ = cvar.wait_timeout(state, STREAM_RESET_BACKOFF);
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !should_backoff {
                    echo_guard.set_speaking(false);
                }
                continue;
            }
            AudioThreadAction::OpenStream => {}
        }

        let host = cpal::default_host();
        let Some(device) = host.default_output_device() else {
            report_audio_error(
                &error_cb,
                "no macOS audio output device available; dropping queued TTS audio".into(),
            );
            if let Ok(mut state) = lock.lock() {
                state.queue.clear();
                state.playing = false;
                cvar.notify_all();
            }
            echo_guard.set_speaking(false);
            continue;
        };

        let supported = match device.default_output_config() {
            Ok(cfg) => cfg,
            Err(err) => {
                report_audio_error(
                    &error_cb,
                    format!("failed querying default macOS audio output config: {err}"),
                );
                if let Ok(mut state) = lock.lock() {
                    state.queue.clear();
                    state.playing = false;
                    cvar.notify_all();
                }
                echo_guard.set_speaking(false);
                continue;
            }
        };

        let sr = supported.sample_rate();
        let channels = usize::from(supported.channels().max(1));
        let prev_rate =
            u32::try_from(device_rate.swap(u64::from(sr), Ordering::AcqRel)).unwrap_or(sr);
        // If the device sample rate changed since enqueue, resample any queued frames on the fly.
        if prev_rate != sr
            && prev_rate > 0
            && let Ok(mut state) = lock.lock()
            && !state.queue.is_empty()
        {
            let existing: Vec<f32> = state.queue.drain(..).collect();
            let converted = resample_mono_linear(&existing, prev_rate, sr);
            state.queue.extend(converted);
        }

        let stream_config: cpal::StreamConfig = supported.into();
        let cb_ring = Arc::clone(&ring);
        let cb_echo = Arc::clone(&echo_guard);
        let err_ring = Arc::clone(&ring);
        let err_echo = Arc::clone(&echo_guard);
        let err_cb_ref = Arc::clone(&error_cb);
        let err_fn = move |err: cpal::Error| {
            let kind = err.kind();
            match classify_cpal_error(kind) {
                CpalErrorAction::Ignore => {
                    tracing::debug!(
                        error = %err,
                        kind = ?kind,
                        "non-fatal CoreAudio TTS playback stream notice"
                    );
                }
                CpalErrorAction::RebuildSilent => {
                    let (lock, cvar) = &*err_ring;
                    let (cleared_playing, change_count) = if let Ok(mut state) = lock.lock() {
                        let res = apply_device_changed_state(&mut state);
                        cvar.notify_all();
                        res
                    } else {
                        (true, 1)
                    };
                    if change_count == 1 {
                        tracing::info!(
                            error = %err,
                            kind = ?kind,
                            "CoreAudio output device changed; rebuilding TTS playback stream"
                        );
                    } else {
                        tracing::debug!(
                            error = %err,
                            kind = ?kind,
                            consecutive_device_changes = change_count,
                            dropped_queue = cleared_playing,
                            "repeated CoreAudio output device change during TTS playback"
                        );
                    }
                    if cleared_playing {
                        err_echo.set_speaking(false);
                    }
                }
                CpalErrorAction::FatalReset { drop_queued } => {
                    report_audio_error(
                        &err_cb_ref,
                        format!("CoreAudio TTS playback stream error ({kind:?}): {err}"),
                    );
                    let (lock, cvar) = &*err_ring;
                    let cleared_playing = if let Ok(mut state) = lock.lock() {
                        let idle = apply_stream_error_state(&mut state, drop_queued);
                        cvar.notify_all();
                        idle
                    } else {
                        true
                    };
                    if cleared_playing {
                        err_echo.set_speaking(false);
                    }
                }
            }
        };

        let built = match supported.sample_format() {
            cpal::SampleFormat::F32 => device.build_output_stream(
                stream_config,
                move |data: &mut [f32], _| {
                    fill_audio_output(data, channels, &cb_ring, &cb_echo, |s| s);
                },
                err_fn,
                None,
            ),
            cpal::SampleFormat::I16 => device.build_output_stream(
                stream_config,
                move |data: &mut [i16], _| {
                    fill_audio_output(data, channels, &cb_ring, &cb_echo, |s| {
                        #[allow(clippy::cast_possible_truncation)]
                        let v = (s.clamp(-1.0, 1.0) * f32::from(i16::MAX)).round() as i16;
                        v
                    });
                },
                err_fn,
                None,
            ),
            cpal::SampleFormat::U16 => device.build_output_stream(
                stream_config,
                move |data: &mut [u16], _| {
                    fill_audio_output(data, channels, &cb_ring, &cb_echo, |s| {
                        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                        let v =
                            ((s.clamp(-1.0, 1.0) * 0.5 + 0.5) * f32::from(u16::MAX)).round() as u16;
                        v
                    });
                },
                err_fn,
                None,
            ),
            other => {
                report_audio_error(
                    &error_cb,
                    format!("unsupported CoreAudio output sample format: {other:?}"),
                );
                if let Ok(mut state) = lock.lock() {
                    state.queue.clear();
                    state.playing = false;
                    cvar.notify_all();
                }
                echo_guard.set_speaking(false);
                continue;
            }
        };

        match built {
            Ok(stream) => {
                if let Err(err) = stream.play() {
                    report_audio_error(
                        &error_cb,
                        format!("failed starting CoreAudio TTS playback stream: {err}"),
                    );
                    if let Ok(mut state) = lock.lock() {
                        state.queue.clear();
                        state.playing = false;
                        cvar.notify_all();
                    }
                    echo_guard.set_speaking(false);
                } else {
                    active_stream = Some(stream);
                }
            }
            Err(err) => {
                report_audio_error(
                    &error_cb,
                    format!("failed building CoreAudio TTS playback stream: {err}"),
                );
                if let Ok(mut state) = lock.lock() {
                    state.queue.clear();
                    state.playing = false;
                    cvar.notify_all();
                }
                echo_guard.set_speaking(false);
            }
        }
    }
}

#[cfg(target_os = "macos")]
fn fill_audio_output<T: Copy>(
    data: &mut [T],
    channels: usize,
    ring: &Arc<(Mutex<PcmRingState>, Condvar)>,
    echo_guard: &Arc<TtsEchoGuard>,
    convert: impl Fn(f32) -> T,
) {
    let silence = convert(0.0);
    let (lock, cvar) = &**ring;
    let Ok(mut state) = lock.try_lock() else {
        data.fill(silence);
        return;
    };

    let mut wrote_any = false;
    for frame in data.chunks_mut(channels) {
        if let Some(sample) = state.queue.pop_front() {
            wrote_any = true;
            let converted = convert(sample);
            frame.fill(converted);
        } else {
            frame.fill(silence);
        }
    }

    if wrote_any {
        state.consecutive_resets = 0;
        state.consecutive_device_changes = 0;
        state.last_activity = Instant::now();
        echo_guard.set_speaking(true);
    } else if state.playing && state.queue.is_empty() {
        state.playing = false;
        state.last_activity = Instant::now();
        echo_guard.set_speaking(false);
        cvar.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn echo_guard_transitions_and_watch_subscription() {
        let guard = TtsEchoGuard::new();
        let rx = guard.subscribe();
        assert!(!guard.is_speaking());
        assert!(!*rx.borrow());

        guard.set_speaking(true);
        assert!(guard.is_speaking());
        assert!(*rx.borrow());

        guard.set_speaking(false);
        assert!(!guard.is_speaking());
        assert!(!*rx.borrow());
    }

    #[test]
    fn resample_mono_linear_doubles_length_from_24k_to_48k() {
        let input = vec![0.0_f32, 0.5, 1.0, 0.5];
        let out = resample_mono_linear(&input, 24_000, 48_000);
        assert_eq!(out.len(), 8);
        assert!((out[0] - 0.0).abs() < 1e-5);
        assert!((out[1] - 0.25).abs() < 1e-5);
        assert!((out[2] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn write_pcm_f32_wav_emits_valid_riff_header() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav_path = dir.path().join("sample.wav");
        let samples = vec![0.0_f32, 0.5, -0.5, 1.0];
        write_pcm_f32_wav(&wav_path, &samples, 24_000).expect("write wav");
        let bytes = std::fs::read(&wav_path).expect("read wav");
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        assert_eq!(&bytes[12..16], b"fmt ");
        assert_eq!(&bytes[36..40], b"data");
        assert_eq!(bytes.len(), 44 + samples.len() * 2);
    }

    #[test]
    fn recording_sink_barge_in_flushes_and_clears_echo_guard() {
        let guard = Arc::new(TtsEchoGuard::new());
        let sink = RecordingAudioSink::new(Arc::clone(&guard));
        sink.enqueue(vec![0.1, 0.2, 0.3], 24_000).expect("enqueue");
        assert!(sink.is_playing());
        assert!(guard.is_speaking());
        assert_eq!(sink.chunks().len(), 1);

        sink.flush_immediately();
        assert!(!sink.is_playing());
        assert!(!guard.is_speaking());
        assert!(sink.chunks().is_empty());
        assert_eq!(sink.flush_count(), 1);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn cpal_stream_error_classification_and_ring_recovery() {
        assert_eq!(
            classify_cpal_error(cpal::ErrorKind::DeviceChanged),
            CpalErrorAction::RebuildSilent
        );
        assert_eq!(
            classify_cpal_error(cpal::ErrorKind::Xrun),
            CpalErrorAction::Ignore
        );
        assert_eq!(
            classify_cpal_error(cpal::ErrorKind::RealtimeDenied),
            CpalErrorAction::Ignore
        );
        assert_eq!(
            classify_cpal_error(cpal::ErrorKind::DeviceNotAvailable),
            CpalErrorAction::FatalReset { drop_queued: true }
        );
        assert_eq!(
            classify_cpal_error(cpal::ErrorKind::StreamInvalidated),
            CpalErrorAction::FatalReset { drop_queued: false }
        );
        assert_eq!(
            classify_cpal_error(cpal::ErrorKind::BackendError),
            CpalErrorAction::FatalReset { drop_queued: false }
        );

        // DeviceChanged marks stream for silent rebuild, preserves queued audio within the retry
        // cap, and does not burn fatal consecutive_resets retries.
        let mut switched_state = PcmRingState::new();
        switched_state.queue.extend([0.1_f32, 0.2, 0.3]);
        switched_state.playing = true;
        for attempt in 1..=MAX_DEVICE_CHANGE_RETRIES {
            assert_eq!(
                apply_device_changed_state(&mut switched_state),
                (false, attempt)
            );
            assert!(switched_state.stream_needs_reset);
            assert_eq!(switched_state.consecutive_resets, 0);
            assert_eq!(switched_state.queue.len(), 3);
            assert!(switched_state.playing);
        }
        // Exceeding MAX_DEVICE_CHANGE_RETRIES drops queued audio and clears playing so a
        // flapping device cannot spin indefinitely or wedge TtsEchoGuard.
        assert_eq!(
            apply_device_changed_state(&mut switched_state),
            (true, MAX_DEVICE_CHANGE_RETRIES + 1)
        );
        assert!(switched_state.queue.is_empty());
        assert!(!switched_state.playing);

        // DeviceChanged with an empty queue clears `playing` so echo_guard resets cleanly.
        let mut switched_idle = PcmRingState::new();
        switched_idle.playing = true;
        assert_eq!(apply_device_changed_state(&mut switched_idle), (true, 1));
        assert!(switched_idle.stream_needs_reset);
        assert_eq!(switched_idle.consecutive_resets, 0);
        assert!(!switched_idle.playing);

        // StreamInvalidated marks stream for rebuild while preserving queued samples (within retry cap).
        let mut state = PcmRingState::new();
        state.queue.extend([0.1_f32, 0.2, 0.3]);
        state.playing = true;
        assert!(!apply_stream_error_state(&mut state, false));
        assert!(state.stream_needs_reset);
        assert_eq!(state.consecutive_resets, 1);
        assert_eq!(state.queue.len(), 3);
        assert!(state.playing);

        // Second consecutive error still retries within MAX_STREAM_RESET_RETRIES.
        assert!(!apply_stream_error_state(&mut state, false));
        assert_eq!(state.consecutive_resets, 2);
        assert_eq!(state.queue.len(), 3);
        assert!(state.playing);

        // Exceeding MAX_STREAM_RESET_RETRIES drops queued samples and clears playing to avoid loops.
        assert!(apply_stream_error_state(&mut state, false));
        assert!(state.stream_needs_reset);
        assert!(state.queue.is_empty());
        assert!(!state.playing);

        // Stream error when queue is already empty (last frame just popped) must clear `playing`
        // so `echo_guard` and `wait_until_drained` cannot wedge.
        let mut drained_state = PcmRingState::new();
        drained_state.playing = true;
        assert!(apply_stream_error_state(&mut drained_state, false));
        assert!(drained_state.stream_needs_reset);
        assert!(!drained_state.playing);

        // DeviceNotAvailable immediately drops queued audio and clears playing state.
        let mut unplugged_state = PcmRingState::new();
        unplugged_state.queue.extend([0.1_f32, 0.2]);
        unplugged_state.playing = true;
        assert!(apply_stream_error_state(&mut unplugged_state, true));
        assert!(unplugged_state.stream_needs_reset);
        assert!(unplugged_state.queue.is_empty());
        assert!(!unplugged_state.playing);

        // Error callback receives formatted CoreAudio failures.
        let seen = Arc::new(Mutex::new(Vec::<String>::new()));
        let cb_seen = Arc::clone(&seen);
        let error_cb: AudioErrorCallbackSlot = Arc::new(Mutex::new(Some(Arc::new(move |msg| {
            if let Ok(mut g) = cb_seen.lock() {
                g.push(msg);
            }
        }))));
        report_audio_error(&error_cb, "device unplugged".into());
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &["device unplugged".to_string()]
        );
    }
}
