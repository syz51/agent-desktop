//! Injectable microphone / PCM audio capture sources with lock-free
//! [`TtsEchoGuard`] gating and zero-idle-CPU macOS CoreAudio capture (`#![forbid(unsafe_code)]`).

use std::sync::Arc;
#[cfg(target_os = "macos")]
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

use tokio::sync::watch;

#[cfg(target_os = "macos")]
use crate::stt::engine::STT_TARGET_SAMPLE_RATE;
use crate::stt::engine::compute_rms_level;
use crate::tts::audio::TtsEchoGuard;
#[cfg(target_os = "macos")]
use crate::tts::audio::resample_mono_linear;
use crate::types::CopilotError;

/// Active capture handle returned by [`AudioInputSource::start`].
///
/// Dropping this handle immediately closes the underlying microphone stream so idle
/// CPU drops to `0%` and macOS clears the orange microphone indicator immediately.
pub trait AudioInputHandle: Send {
    /// Stop audio capture and release any OS audio hardware resources.
    fn stop(self: Box<Self>);

    /// Return and clear any fatal asynchronous capture error reported by the OS audio backend
    /// (for example, when a Bluetooth headset or USB microphone disconnects mid-utterance).
    fn take_error(&self) -> Option<String> {
        None
    }
}

/// Abstract 16 kHz mono PCM input source for [`crate::stt::SttController`].
///
/// Implemented by `CpalMicSource` on macOS (opens hardware mic strictly while recording)
/// and by [`InMemoryPcmSource`] for deterministic unit/integration tests without a mic.
pub trait AudioInputSource: Send + Sync {
    fn start(
        &self,
        echo_guard: Arc<TtsEchoGuard>,
        chunk_tx: mpsc::SyncSender<Vec<f32>>,
        rms_tx: watch::Sender<f32>,
        stop_flag: Arc<AtomicBool>,
    ) -> Result<Box<dyn AudioInputHandle>, CopilotError>;
}

/// Default platform audio input source: live CoreAudio mic via `cpal` on macOS,
/// or an explicit unavailable error on headless non-macOS builds.
#[must_use]
pub fn default_audio_input_source() -> Arc<dyn AudioInputSource> {
    #[cfg(target_os = "macos")]
    {
        Arc::new(CpalMicSource)
    }
    #[cfg(not(target_os = "macos"))]
    {
        Arc::new(UnavailableAudioInputSource)
    }
}

/// Fallback audio input source for non-macOS targets (Linux CI runs without ALSA/mic deps).
#[cfg(not(target_os = "macos"))]
#[derive(Debug, Default)]
pub struct UnavailableAudioInputSource;

#[cfg(not(target_os = "macos"))]
impl AudioInputSource for UnavailableAudioInputSource {
    fn start(
        &self,
        _echo_guard: Arc<TtsEchoGuard>,
        _chunk_tx: mpsc::SyncSender<Vec<f32>>,
        _rms_tx: watch::Sender<f32>,
        _stop_flag: Arc<AtomicBool>,
    ) -> Result<Box<dyn AudioInputHandle>, CopilotError> {
        Err(CopilotError::Stt(
            "live microphone capture is only supported on macOS; use `--wav <path>` on Linux"
                .into(),
        ))
    }
}

/// Deterministic in-memory PCM input source for unit and integration tests.
///
/// Streams preloaded 16 kHz mono samples in fixed chunks while honoring `echo_guard`
/// gating and `stop_flag` cancellation.
#[derive(Debug, Clone)]
pub struct InMemoryPcmSource {
    samples_16k: Vec<f32>,
    chunk_samples: usize,
    chunk_delay_ms: u64,
}

impl InMemoryPcmSource {
    /// Create an in-memory source from 16 kHz mono PCM samples.
    #[must_use]
    pub fn new(samples_16k: Vec<f32>) -> Self {
        Self {
            samples_16k,
            chunk_samples: 1_600, // 100 ms @ 16 kHz
            chunk_delay_ms: 0,
        }
    }

    /// Optional inter-chunk pacing delay (ms) for testing live barge-in / cancellation.
    #[must_use]
    pub fn with_chunk_delay_ms(mut self, delay_ms: u64) -> Self {
        self.chunk_delay_ms = delay_ms;
        self
    }
}

struct ThreadInputHandle {
    stop_flag: Arc<AtomicBool>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl AudioInputHandle for ThreadInputHandle {
    fn stop(mut self: Box<Self>) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for ThreadInputHandle {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl AudioInputSource for InMemoryPcmSource {
    fn start(
        &self,
        echo_guard: Arc<TtsEchoGuard>,
        chunk_tx: mpsc::SyncSender<Vec<f32>>,
        rms_tx: watch::Sender<f32>,
        stop_flag: Arc<AtomicBool>,
    ) -> Result<Box<dyn AudioInputHandle>, CopilotError> {
        let samples = self.samples_16k.clone();
        let chunk_size = self.chunk_samples.max(256);
        let delay = self.chunk_delay_ms;
        let stop = Arc::clone(&stop_flag);

        let join = std::thread::Builder::new()
            .name("desktop-copilot-stt-mem-in".into())
            .spawn(move || {
                for chunk in samples.chunks(chunk_size) {
                    if stop.load(Ordering::Acquire) {
                        break;
                    }
                    let gated: Vec<f32> = if echo_guard.is_speaking() {
                        vec![0.0_f32; chunk.len()]
                    } else {
                        chunk.to_vec()
                    };
                    let rms = compute_rms_level(&gated);
                    let _ = rms_tx.send(rms);
                    if chunk_tx.send(gated).is_err() {
                        break;
                    }
                    if delay > 0 {
                        std::thread::sleep(std::time::Duration::from_millis(delay));
                    }
                }
                let _ = rms_tx.send(0.0);
            })
            .map_err(|err| {
                CopilotError::Stt(format!("failed spawning memory audio source: {err}"))
            })?;

        Ok(Box::new(ThreadInputHandle {
            stop_flag,
            join: Some(join),
        }))
    }
}

/// Live macOS CoreAudio microphone capture source powered by `cpal` (`#![forbid(unsafe_code)]`).
///
/// Opens the hardware input stream strictly while [`Self::start`] is active and closes it
/// immediately when the returned handle is dropped (0% idle CPU, no lingering macOS orange mic dot).
/// Checks [`TtsEchoGuard::is_speaking`] lock-free inside the real-time capture callback so
/// Copilot TTS playback never loops back into speech recognition.
#[cfg(target_os = "macos")]
#[derive(Debug, Default)]
pub struct CpalMicSource;

#[cfg(target_os = "macos")]
struct CpalMicHandle {
    stop_flag: Arc<AtomicBool>,
    // Dropping `cpal::Stream` stops CoreAudio capture immediately.
    _stream: Option<cpal::Stream>,
    rms_tx: watch::Sender<f32>,
    error_slot: Arc<Mutex<Option<String>>>,
}

#[cfg(target_os = "macos")]
impl AudioInputHandle for CpalMicHandle {
    fn stop(mut self: Box<Self>) {
        self.stop_flag.store(true, Ordering::Release);
        self._stream = None;
        let _ = self.rms_tx.send(0.0);
    }

    fn take_error(&self) -> Option<String> {
        self.error_slot.lock().ok().and_then(|mut g| g.take())
    }
}

#[cfg(target_os = "macos")]
impl Drop for CpalMicHandle {
    fn drop(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        self._stream = None;
        let _ = self.rms_tx.send(0.0);
    }
}

#[cfg(target_os = "macos")]
impl AudioInputSource for CpalMicSource {
    fn start(
        &self,
        echo_guard: Arc<TtsEchoGuard>,
        chunk_tx: mpsc::SyncSender<Vec<f32>>,
        rms_tx: watch::Sender<f32>,
        stop_flag: Arc<AtomicBool>,
    ) -> Result<Box<dyn AudioInputHandle>, CopilotError> {
        use cpal::traits::{DeviceTrait as _, HostTrait as _, StreamTrait as _};

        let host = cpal::default_host();
        let device = host.default_input_device().ok_or_else(|| {
            CopilotError::Stt(
                "no default macOS microphone device available (check System Settings -> Privacy & Security -> Microphone)"
                    .into(),
            )
        })?;
        let supported = device.default_input_config().map_err(|err| {
            CopilotError::Stt(format!("failed querying default microphone config: {err}"))
        })?;
        let in_rate = supported.sample_rate();
        let channels = usize::from(supported.channels().max(1));
        let sample_format = supported.sample_format();
        let stream_config: cpal::StreamConfig = supported.into();

        let error_slot: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let err_stop = Arc::clone(&stop_flag);
        let err_slot = Arc::clone(&error_slot);
        let err_rms = rms_tx.clone();
        let err_fn = move |err: cpal::Error| {
            let fatal = !matches!(
                err.kind(),
                cpal::ErrorKind::DeviceChanged
                    | cpal::ErrorKind::RealtimeDenied
                    | cpal::ErrorKind::Xrun
            );
            tracing::warn!(error = %err, fatal, "CoreAudio microphone capture stream error");
            if fatal {
                err_stop.store(true, Ordering::Release);
                let _ = err_rms.send(0.0);
                if let Ok(mut guard) = err_slot.lock()
                    && guard.is_none()
                {
                    *guard = Some(format!("microphone capture stream disconnected: {err}"));
                }
            }
        };

        let cb_stop = Arc::clone(&stop_flag);
        let cb_echo = Arc::clone(&echo_guard);
        let cb_tx = chunk_tx;
        let cb_rms = rms_tx.clone();

        let forward_mono = move |mono: Vec<f32>| {
            if cb_stop.load(Ordering::Acquire) || mono.is_empty() {
                return;
            }
            // Lock-free echo gate: replace audio with silence while TTS is speaking so
            // Copilot never transcribes its own voice.
            let samples_16k = if cb_echo.is_speaking() {
                let target_len = ((mono.len() as u64) * u64::from(STT_TARGET_SAMPLE_RATE))
                    .div_ceil(u64::from(in_rate.max(1))) as usize;
                vec![0.0_f32; target_len]
            } else if in_rate == STT_TARGET_SAMPLE_RATE {
                mono
            } else {
                resample_mono_linear(&mono, in_rate, STT_TARGET_SAMPLE_RATE)
            };
            let rms = compute_rms_level(&samples_16k);
            let _ = cb_rms.send(rms);
            // Non-blocking send: never block the real-time CoreAudio callback thread.
            let _ = cb_tx.try_send(samples_16k);
        };

        let stream = match sample_format {
            cpal::SampleFormat::F32 => {
                let forward = forward_mono;
                device.build_input_stream(
                    stream_config,
                    move |data: &[f32], _| {
                        let mono: Vec<f32> = data
                            .chunks(channels)
                            .map(|frame| frame.iter().sum::<f32>() / (frame.len() as f32))
                            .collect();
                        forward(mono);
                    },
                    err_fn,
                    None,
                )
            }
            cpal::SampleFormat::I16 => {
                let forward = forward_mono;
                device.build_input_stream(
                    stream_config,
                    move |data: &[i16], _| {
                        let mono: Vec<f32> = data
                            .chunks(channels)
                            .map(|frame| {
                                frame
                                    .iter()
                                    .map(|&s| f32::from(s) / 32768.0)
                                    .sum::<f32>()
                                    / (frame.len() as f32)
                            })
                            .collect();
                        forward(mono);
                    },
                    err_fn,
                    None,
                )
            }
            cpal::SampleFormat::U16 => {
                let forward = forward_mono;
                device.build_input_stream(
                    stream_config,
                    move |data: &[u16], _| {
                        let mono: Vec<f32> = data
                            .chunks(channels)
                            .map(|frame| {
                                frame
                                    .iter()
                                    .map(|&s| (f32::from(s) - 32768.0) / 32768.0)
                                    .sum::<f32>()
                                    / (frame.len() as f32)
                            })
                            .collect();
                        forward(mono);
                    },
                    err_fn,
                    None,
                )
            }
            other => {
                return Err(CopilotError::Stt(format!(
                    "unsupported macOS microphone sample format: {other:?}"
                )));
            }
        }
        .map_err(|err| {
            CopilotError::Stt(format!(
                "failed opening macOS microphone input stream (check Microphone permission in System Settings): {err}"
            ))
        })?;

        stream.play().map_err(|err| {
            CopilotError::Stt(format!("failed starting macOS microphone capture: {err}"))
        })?;

        Ok(Box::new(CpalMicHandle {
            stop_flag,
            _stream: Some(stream),
            rms_tx,
            error_slot,
        }))
    }
}
