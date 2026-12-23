//! Zero-loss SenseVoice + Silero VAD speech pipeline, onset pre-roll ring buffer,
//! pure-Rust WAV loader/resampler, live RMS calculation, and feature-gated
//! `sherpa-onnx` native decoder (`#![forbid(unsafe_code)]`).

use std::collections::VecDeque;
use std::path::Path;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::stt::models::SttModelPaths;
use crate::tts::audio::resample_mono_linear;
use crate::types::{CopilotError, SttConfig};

/// Canonical sample rate expected by SenseVoice and Silero VAD (`16 kHz` mono PCM).
pub const STT_TARGET_SAMPLE_RATE: u32 = 16_000;
/// Silero VAD fixed analysis window size at 16 kHz (`512` samples = 32 ms).
pub const VAD_WINDOW_SAMPLES: usize = 512;
/// Trailing silence appended on manual stop/release (`600 ms` = 9,600 samples) so
/// Silero VAD cleanly closes and flushes the final spoken syllable.
pub const TRAILING_SILENCE_SAMPLES: usize = (STT_TARGET_SAMPLE_RATE as usize) * 6 / 10;

/// Single decoded speech utterance produced by [`VoicePipeline`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SttSegment {
    /// Trimmed transcribed text (may contain bilingual EN + ZH code-switching and ITN punctuation).
    pub text: String,
    /// Wall-clock decode latency in milliseconds.
    pub decode_ms: u64,
    /// Approximate duration of decoded speech audio in milliseconds.
    pub audio_ms: u64,
}

/// Abstract offline speech-to-text decoder (implemented by `SherpaSenseVoiceDecoder`
/// under `feature = "local-stt"` and by deterministic mocks in unit tests).
pub trait SttDecoder: Send {
    fn decode(&mut self, samples_16k: &[f32]) -> Result<Option<String>, CopilotError>;
}

/// One speech segment emitted by [`VadDetector::pop_segment`], carrying its exact start
/// sample offset relative to the stream fed since construction or [`VadDetector::reset`].
#[derive(Debug, Clone, PartialEq)]
pub struct VadSegment {
    /// Start index, in 16 kHz samples, relative to the stream fed so far.
    pub start_sample: usize,
    /// Raw 16 kHz mono PCM samples captured by the VAD for this segment.
    pub samples: Vec<f32>,
}

/// Abstract streaming voice activity detector (implemented by `SherpaSileroVad`
/// under `feature = "local-stt"` and by deterministic mocks in unit tests).
pub trait VadDetector: Send {
    fn accept_waveform(&mut self, window: &[f32]);
    fn is_speech_detected(&self) -> bool;
    fn pop_segment(&mut self) -> Option<VadSegment>;
    fn flush(&mut self);
    fn reset(&mut self);
}

/// Boxed pair of initialized SenseVoice decoder and Silero VAD detector.
pub type SttEnginePair = (Box<dyn SttDecoder>, Box<dyn VadDetector>);

/// Injectable factory constructing a [`SttEnginePair`] on demand so
/// `SttController` can lazily load and idle-unload ONNX models (~570 MB RSS).
pub trait SttEngineFactory: Send + Sync {
    fn create(&self, cfg: &SttConfig) -> Result<SttEnginePair, CopilotError>;
}

/// Compute a smooth perceptual RMS amplitude level in `0.0..=1.0` for the HUD mic meter.
#[must_use]
pub fn compute_rms_level(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum_sq = 0.0_f64;
    for &s in samples {
        if s.is_finite() {
            let v = f64::from(s);
            sum_sq += v * v;
        }
    }
    let rms = (sum_sq / (samples.len() as f64)).sqrt() as f32;
    // Scale normal conversational speech (~0.02..0.25 RMS) cleanly across 0.0..1.0.
    (rms * 4.5).clamp(0.0, 1.0)
}

/// Zero-loss streaming voice pipeline combining:
/// 1. 512-sample framing into [`VadDetector`] (Silero VAD).
/// 2. A configurable onset pre-roll ring buffer (default `400 ms` = 6,400 samples @ 16 kHz)
///    strictly preceding speech onset and prepended to the finalized VAD segment so the first
///    syllable is never clipped.
/// 3. Manual-stop flush (`600 ms` trailing silence + `vad.flush()` + short-utterance fallback)
///    so trailing words and brief push-to-talk commands are never dropped.
pub struct VoicePipeline {
    decoder: Box<dyn SttDecoder>,
    vad: Box<dyn VadDetector>,
    vad_pending: Vec<f32>,
    /// Bounded contiguous ring buffer of recent 16 kHz samples fed to `vad.accept_waveform`,
    /// indexed from `history_start_sample`. Used to slice exact non-overlapping onset pre-roll
    /// strictly before `VadSegment::start_sample` (so Silero VAD's own `min_speech_duration`
    /// lookback never duplicates the opening syllable).
    history: VecDeque<f32>,
    history_capacity: usize,
    history_start_sample: usize,
    last_emitted_end_sample: usize,
    preroll_capacity: usize,
    active_speech: Vec<f32>,
    active_speech_start_sample: Option<usize>,
    max_speech_samples: usize,
    in_speech: bool,
}

impl VoicePipeline {
    /// Construct a new pipeline around `decoder` and `vad` using timing bounds from `cfg`.
    #[must_use]
    pub fn new(decoder: Box<dyn SttDecoder>, vad: Box<dyn VadDetector>, cfg: &SttConfig) -> Self {
        let preroll_capacity = cfg.preroll_samples();
        let max_speech_samples =
            ((u64::from(cfg.max_speech_ms) * u64::from(STT_TARGET_SAMPLE_RATE)) / 1_000) as usize;
        let max_speech_samples = max_speech_samples.max(VAD_WINDOW_SAMPLES);
        let history_capacity = max_speech_samples
            .saturating_add(preroll_capacity)
            .saturating_add(TRAILING_SILENCE_SAMPLES)
            .saturating_add(VAD_WINDOW_SAMPLES * 4);
        Self {
            decoder,
            vad,
            vad_pending: Vec::with_capacity(VAD_WINDOW_SAMPLES * 2),
            history: VecDeque::with_capacity(history_capacity.min(65_536)),
            history_capacity,
            history_start_sample: 0,
            last_emitted_end_sample: 0,
            preroll_capacity,
            active_speech: Vec::new(),
            active_speech_start_sample: None,
            max_speech_samples,
            in_speech: false,
        }
    }

    /// True if the pipeline has entered an open speech span that has not yet popped a segment.
    #[must_use]
    pub fn is_in_speech(&self) -> bool {
        self.in_speech
    }

    /// True if the underlying VAD currently detects live speech on the most recent window.
    #[must_use]
    pub fn is_vad_speech_detected(&self) -> bool {
        self.vad.is_speech_detected()
    }

    fn push_history(&mut self, window: &[f32]) {
        self.history.extend(window.iter().copied());
        while self.history.len() > self.history_capacity {
            self.history.pop_front();
            self.history_start_sample = self.history_start_sample.saturating_add(1);
        }
    }

    /// Slice non-overlapping onset pre-roll strictly before `segment_start_sample`.
    fn slice_preroll_before(&self, segment_start_sample: usize) -> Vec<f32> {
        if self.preroll_capacity == 0 || segment_start_sample == 0 {
            return Vec::new();
        }
        let history_end = self.history_start_sample.saturating_add(self.history.len());
        let pre_end = segment_start_sample.min(history_end);
        let pre_start = segment_start_sample
            .saturating_sub(self.preroll_capacity)
            .max(self.history_start_sample)
            .max(self.last_emitted_end_sample);
        if pre_start >= pre_end {
            return Vec::new();
        }
        let rel_start = pre_start - self.history_start_sample;
        let rel_end = pre_end - self.history_start_sample;
        self.history
            .iter()
            .skip(rel_start)
            .take(rel_end - rel_start)
            .copied()
            .collect()
    }

    /// Feed 16 kHz mono PCM samples (`-1.0..=1.0`) and return any finalized spoken segments.
    pub fn feed(&mut self, samples_16k: &[f32]) -> Result<Vec<SttSegment>, CopilotError> {
        let mut out = Vec::new();
        self.vad_pending.extend_from_slice(samples_16k);

        while self.vad_pending.len() >= VAD_WINDOW_SAMPLES {
            let window: Vec<f32> = self.vad_pending.drain(..VAD_WINDOW_SAMPLES).collect();
            let window_start = self.history_start_sample.saturating_add(self.history.len());
            self.push_history(&window);

            let was_in_speech = self.in_speech;
            self.vad.accept_waveform(&window);
            let detected = self.vad.is_speech_detected();

            if detected {
                if !was_in_speech {
                    self.in_speech = true;
                    self.active_speech.clear();
                    self.active_speech_start_sample = Some(window_start);
                }
                append_bounded(&mut self.active_speech, &window, self.max_speech_samples);
            } else if self.in_speech {
                // Keep capturing trailing frames until VAD pops the finalized segment.
                append_bounded(&mut self.active_speech, &window, self.max_speech_samples);
            }

            let popped_any = self.drain_vad_segments(&mut out)?;
            if popped_any || !detected {
                self.in_speech = false;
                self.active_speech.clear();
                self.active_speech_start_sample = None;
            }
        }

        Ok(out)
    }

    /// Flush trailing silence (`600 ms`) and decode any remaining buffered speech on manual stop
    /// or push-to-talk release so trailing words are never dropped.
    pub fn finish(&mut self) -> Result<Vec<SttSegment>, CopilotError> {
        let mut out = Vec::new();
        // Append 600 ms of silence so Silero VAD closes an open speech segment cleanly.
        self.vad_pending
            .resize(self.vad_pending.len() + TRAILING_SILENCE_SAMPLES, 0.0);
        while self.vad_pending.len() >= VAD_WINDOW_SAMPLES {
            let window: Vec<f32> = self.vad_pending.drain(..VAD_WINDOW_SAMPLES).collect();
            self.push_history(&window);
            self.vad.accept_waveform(&window);
        }
        self.vad.flush();
        let popped_any = self.drain_vad_segments(&mut out)?;

        // Fallback for very brief push-to-talk utterances (or a brief trailing phrase after a
        // pause in multi-segment PTT) that triggered speech onset without closing a VAD segment.
        if !popped_any && !self.active_speech.is_empty() {
            let mut combined = self
                .active_speech_start_sample
                .map(|start| self.slice_preroll_before(start))
                .unwrap_or_default();
            combined.extend_from_slice(&self.active_speech);
            if let Some(seg) = self.decode_samples(&combined)? {
                out.push(seg);
            }
        }

        self.reset();
        Ok(out)
    }

    /// Clear all buffered utterance state (used after `finish()` or `cancel()`).
    pub fn reset(&mut self) {
        self.vad.reset();
        self.vad_pending.clear();
        self.history.clear();
        self.history_start_sample = 0;
        self.last_emitted_end_sample = 0;
        self.active_speech.clear();
        self.active_speech_start_sample = None;
        self.in_speech = false;
    }

    /// Pop all queued VAD segments and decode each one.
    ///
    /// Returns `Ok(true)` whenever at least one VAD segment was popped (even if the decoder
    /// returned empty/noise text) so callers always clear `in_speech` and `active_speech`.
    fn drain_vad_segments(&mut self, out: &mut Vec<SttSegment>) -> Result<bool, CopilotError> {
        let mut popped_any = false;
        while let Some(vad_seg) = self.vad.pop_segment() {
            popped_any = true;
            let mut combined = self.slice_preroll_before(vad_seg.start_sample);
            combined.extend_from_slice(&vad_seg.samples);
            self.last_emitted_end_sample = self
                .last_emitted_end_sample
                .max(vad_seg.start_sample.saturating_add(vad_seg.samples.len()));
            if let Some(seg) = self.decode_samples(&combined)? {
                out.push(seg);
            }
        }
        Ok(popped_any)
    }

    fn decode_samples(&mut self, samples_16k: &[f32]) -> Result<Option<SttSegment>, CopilotError> {
        if samples_16k.is_empty() {
            return Ok(None);
        }
        let t0 = Instant::now();
        let decoded = self.decoder.decode(samples_16k)?;
        let decode_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
        let Some(raw_text) = decoded else {
            return Ok(None);
        };
        let text = raw_text.trim().to_string();
        if text.is_empty() {
            return Ok(None);
        }
        let audio_ms =
            ((samples_16k.len() as u64).saturating_mul(1_000)) / u64::from(STT_TARGET_SAMPLE_RATE);
        Ok(Some(SttSegment {
            text,
            decode_ms,
            audio_ms,
        }))
    }
}

fn append_bounded(dst: &mut Vec<f32>, src: &[f32], max_len: usize) {
    let avail = max_len.saturating_sub(dst.len());
    if avail == 0 {
        return;
    }
    let take = src.len().min(avail);
    dst.extend_from_slice(&src[..take]);
}

/// Pure-Rust WAV reader (`PCM` 16/24/32-bit int and 32-bit IEEE float) returning mono
/// `16 kHz` normalized `f32` PCM (`-1.0..=1.0`) for deterministic CLI tests and unit tests.
pub fn read_wav_mono_16k(path: &Path) -> Result<Vec<f32>, CopilotError> {
    let bytes = std::fs::read(path).map_err(|err| {
        CopilotError::Stt(format!("failed reading WAV {}: {err}", path.display()))
    })?;
    decode_wav_bytes_mono_16k(&bytes)
}

/// Decode raw RIFF/WAVE bytes into mono `16 kHz` `f32` PCM (`-1.0..=1.0`).
pub fn decode_wav_bytes_mono_16k(bytes: &[u8]) -> Result<Vec<f32>, CopilotError> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(CopilotError::InvalidInput(
            "invalid WAV header (expected RIFF/WAVE)".into(),
        ));
    }

    let mut audio_format: Option<u16> = None;
    let mut channels: Option<u16> = None;
    let mut sample_rate: Option<u32> = None;
    let mut bits_per_sample: Option<u16> = None;
    let mut data_slice: Option<&[u8]> = None;

    let mut offset = 12usize;
    while offset + 8 <= bytes.len() {
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let payload_start = offset + 8;
        let payload_end = payload_start.saturating_add(chunk_len).min(bytes.len());
        let payload = &bytes[payload_start..payload_end];

        if chunk_id == b"fmt " && payload.len() >= 16 {
            let fmt_tag = u16::from_le_bytes([payload[0], payload[1]]);
            let ch = u16::from_le_bytes([payload[2], payload[3]]);
            let sr = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
            let bps = u16::from_le_bytes([payload[14], payload[15]]);
            // Support WAVE_FORMAT_EXTENSIBLE (0xFFFE) by inspecting subformat GUID's first 2 bytes.
            let effective_fmt = if fmt_tag == 0xFFFE && payload.len() >= 26 {
                u16::from_le_bytes([payload[24], payload[25]])
            } else {
                fmt_tag
            };
            audio_format = Some(effective_fmt);
            channels = Some(ch);
            sample_rate = Some(sr);
            bits_per_sample = Some(bps);
        } else if chunk_id == b"data" {
            data_slice = Some(payload);
            break;
        }

        // RIFF chunks are word-aligned (padded by 1 byte if chunk_len is odd).
        let step = chunk_len.saturating_add(chunk_len & 1);
        offset = payload_start.saturating_add(step);
    }

    let fmt_tag =
        audio_format.ok_or_else(|| CopilotError::InvalidInput("WAV missing fmt chunk".into()))?;
    let ch = channels
        .filter(|&c| c > 0)
        .ok_or_else(|| CopilotError::InvalidInput("WAV has zero channels".into()))?
        as usize;
    let sr = sample_rate
        .filter(|&r| (8_000..=192_000).contains(&r))
        .ok_or_else(|| CopilotError::InvalidInput("WAV has unsupported sample rate".into()))?;
    let bps = bits_per_sample
        .ok_or_else(|| CopilotError::InvalidInput("WAV missing bits_per_sample".into()))?;
    let data =
        data_slice.ok_or_else(|| CopilotError::InvalidInput("WAV missing data chunk".into()))?;

    let interleaved: Vec<f32> = match (fmt_tag, bps) {
        (1, 16) => {
            let (chunks, _) = data.as_chunks::<2>();
            chunks
                .iter()
                .map(|pair| f32::from(i16::from_le_bytes(*pair)) / 32768.0)
                .collect()
        }
        (1, 24) => {
            let (chunks, _) = data.as_chunks::<3>();
            chunks
                .iter()
                .map(|&[b0, b1, b2]| {
                    let sign = if (b2 & 0x80) != 0 { 0xFF } else { 0x00 };
                    let v = i32::from_le_bytes([b0, b1, b2, sign]);
                    (v as f32) / 8_388_608.0
                })
                .collect()
        }
        (1, 32) => {
            let (chunks, _) = data.as_chunks::<4>();
            chunks
                .iter()
                .map(|quad| (i32::from_le_bytes(*quad) as f32) / 2_147_483_648.0)
                .collect()
        }
        (3, 32) => {
            let (chunks, _) = data.as_chunks::<4>();
            chunks
                .iter()
                .map(|quad| {
                    let s = f32::from_le_bytes(*quad);
                    if s.is_finite() {
                        s.clamp(-1.0, 1.0)
                    } else {
                        0.0
                    }
                })
                .collect()
        }
        _ => {
            return Err(CopilotError::InvalidInput(format!(
                "unsupported WAV format (tag={fmt_tag}, bits_per_sample={bps}); expected PCM 16/24/32-bit or IEEE float32"
            )));
        }
    };

    let mono: Vec<f32> = if ch == 1 {
        interleaved
    } else {
        interleaved
            .chunks_exact(ch)
            .map(|frame| frame.iter().sum::<f32>() / (ch as f32))
            .collect()
    };

    if sr == STT_TARGET_SAMPLE_RATE {
        Ok(mono)
    } else {
        Ok(resample_mono_linear(&mono, sr, STT_TARGET_SAMPLE_RATE))
    }
}

/// Default platform STT engine factory: native `sherpa-onnx` SenseVoice + Silero VAD
/// when compiled with `--features local-stt`, or a clear actionable stub otherwise.
#[derive(Debug, Default)]
pub struct DefaultSttEngineFactory;

#[cfg(feature = "local-stt")]
mod sherpa_backend {
    use sherpa_onnx::{
        OfflineRecognizer, OfflineRecognizerConfig, OfflineSenseVoiceModelConfig,
        SileroVadModelConfig, VadModelConfig, VoiceActivityDetector,
    };

    use super::*;

    pub struct SherpaSenseVoiceDecoder {
        recognizer: OfflineRecognizer,
    }

    impl SttDecoder for SherpaSenseVoiceDecoder {
        fn decode(&mut self, samples_16k: &[f32]) -> Result<Option<String>, CopilotError> {
            let stream = self.recognizer.create_stream();
            stream.accept_waveform(STT_TARGET_SAMPLE_RATE as i32, samples_16k);
            self.recognizer.decode(&stream);
            Ok(stream.get_result().map(|r| r.text))
        }
    }

    pub struct SherpaSileroVad {
        vad: VoiceActivityDetector,
    }

    impl VadDetector for SherpaSileroVad {
        fn accept_waveform(&mut self, window: &[f32]) {
            self.vad.accept_waveform(window);
        }

        fn is_speech_detected(&self) -> bool {
            self.vad.detected()
        }

        fn pop_segment(&mut self) -> Option<VadSegment> {
            let seg = self.vad.front()?;
            let start_sample = usize::try_from(seg.start()).unwrap_or(0);
            let samples = seg.samples().to_vec();
            self.vad.pop();
            Some(VadSegment {
                start_sample,
                samples,
            })
        }

        fn flush(&mut self) {
            self.vad.flush();
        }

        fn reset(&mut self) {
            self.vad.reset();
            self.vad.clear();
        }
    }

    pub fn create_sherpa_engine(cfg: &SttConfig) -> Result<SttEnginePair, CopilotError> {
        let paths = SttModelPaths::from_dir(&cfg.models_dir);
        if !paths.sensevoice_model.is_file() || !paths.sensevoice_tokens.is_file() {
            return Err(CopilotError::Stt(format!(
                "missing SenseVoice INT8 model under {} — run `desktop copilot voice setup`",
                paths.sensevoice_dir.display()
            )));
        }
        if !paths.silero_vad_model.is_file() {
            return Err(CopilotError::Stt(format!(
                "missing Silero VAD model at {} — run `desktop copilot voice setup`",
                paths.silero_vad_model.display()
            )));
        }

        let mut rec_cfg = OfflineRecognizerConfig::default();
        rec_cfg.model_config.sense_voice = OfflineSenseVoiceModelConfig {
            model: Some(paths.sensevoice_model.to_string_lossy().into_owned()),
            language: Some("auto".into()),
            use_itn: true,
        };
        rec_cfg.model_config.tokens = Some(paths.sensevoice_tokens.to_string_lossy().into_owned());
        rec_cfg.model_config.num_threads = i32::try_from(cfg.threads).unwrap_or(4);
        rec_cfg.model_config.provider = Some("cpu".into());

        let recognizer = OfflineRecognizer::create(&rec_cfg).ok_or_else(|| {
            CopilotError::Stt("failed initializing SenseVoice OfflineRecognizer".into())
        })?;

        let vad_cfg = VadModelConfig {
            silero_vad: SileroVadModelConfig {
                model: Some(paths.silero_vad_model.to_string_lossy().into_owned()),
                threshold: cfg.vad_threshold(),
                min_silence_duration: cfg.min_silence_secs(),
                min_speech_duration: cfg.min_speech_secs(),
                window_size: VAD_WINDOW_SAMPLES as i32,
                max_speech_duration: cfg.max_speech_secs(),
            },
            sample_rate: STT_TARGET_SAMPLE_RATE as i32,
            num_threads: 1,
            provider: Some("cpu".into()),
            debug: false,
            ..Default::default()
        };
        let buffer_size_in_seconds = (cfg.max_speech_secs() + 15.0).max(30.0);
        let vad =
            VoiceActivityDetector::create(&vad_cfg, buffer_size_in_seconds).ok_or_else(|| {
                CopilotError::Stt("failed initializing Silero VoiceActivityDetector".into())
            })?;

        Ok((
            Box::new(SherpaSenseVoiceDecoder { recognizer }),
            Box::new(SherpaSileroVad { vad }),
        ))
    }
}

impl SttEngineFactory for DefaultSttEngineFactory {
    fn create(&self, cfg: &SttConfig) -> Result<SttEnginePair, CopilotError> {
        #[cfg(feature = "local-stt")]
        {
            sherpa_backend::create_sherpa_engine(cfg)
        }
        #[cfg(not(feature = "local-stt"))]
        {
            let _ = SttModelPaths::from_dir(&cfg.models_dir);
            Err(CopilotError::Stt(
                "local SenseVoice STT backend is not compiled in this binary; rebuild with `--features local-stt` (or `./packaging/macos/build-app.sh --copilot`)"
                    .into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use super::*;
    use crate::tts::audio::write_pcm_f32_wav;

    /// Deterministic mock VAD that detects speech whenever window energy exceeds `threshold`,
    /// closing the segment after `silence_windows` quiet windows (or on `flush()`).
    struct EnergyMockVad {
        threshold: f32,
        silence_windows_to_close: usize,
        in_speech: bool,
        quiet_run: usize,
        total_samples: usize,
        current_start_sample: usize,
        current: Vec<f32>,
        ready: VecDeque<VadSegment>,
    }

    impl EnergyMockVad {
        fn new(threshold: f32, silence_windows_to_close: usize) -> Self {
            Self {
                threshold,
                silence_windows_to_close,
                in_speech: false,
                quiet_run: 0,
                total_samples: 0,
                current_start_sample: 0,
                current: Vec::new(),
                ready: VecDeque::new(),
            }
        }
    }

    impl VadDetector for EnergyMockVad {
        fn accept_waveform(&mut self, window: &[f32]) {
            let window_start = self.total_samples;
            self.total_samples += window.len();
            let peak = window.iter().map(|s| s.abs()).fold(0.0_f32, f32::max);
            if peak >= self.threshold {
                if !self.in_speech {
                    self.current_start_sample = window_start;
                }
                self.in_speech = true;
                self.quiet_run = 0;
                self.current.extend_from_slice(window);
            } else if self.in_speech {
                self.current.extend_from_slice(window);
                self.quiet_run += 1;
                if self.quiet_run >= self.silence_windows_to_close {
                    self.in_speech = false;
                    self.quiet_run = 0;
                    let samples = std::mem::take(&mut self.current);
                    self.ready.push_back(VadSegment {
                        start_sample: self.current_start_sample,
                        samples,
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
            if !self.current.is_empty() {
                self.in_speech = false;
                self.quiet_run = 0;
                let samples = std::mem::take(&mut self.current);
                self.ready.push_back(VadSegment {
                    start_sample: self.current_start_sample,
                    samples,
                });
            }
        }

        fn reset(&mut self) {
            self.in_speech = false;
            self.quiet_run = 0;
            self.total_samples = 0;
            self.current_start_sample = 0;
            self.current.clear();
            self.ready.clear();
        }
    }

    struct RecordingMockDecoder {
        captured: Arc<Mutex<Vec<Vec<f32>>>>,
        label: String,
    }

    impl SttDecoder for RecordingMockDecoder {
        fn decode(&mut self, samples_16k: &[f32]) -> Result<Option<String>, CopilotError> {
            self.captured
                .lock()
                .expect("lock")
                .push(samples_16k.to_vec());
            Ok(Some(self.label.clone()))
        }
    }

    #[test]
    fn pipeline_prepends_400ms_onset_preroll_so_first_syllable_is_never_clipped() {
        let cfg = SttConfig::default();
        assert_eq!(cfg.preroll_samples(), 6_400);

        let captured = Arc::new(Mutex::new(Vec::new()));
        let decoder = Box::new(RecordingMockDecoder {
            captured: Arc::clone(&captured),
            label: "hello 世界".into(),
        });
        let vad = Box::new(EnergyMockVad::new(0.5, 4));
        let mut pipeline = VoicePipeline::new(decoder, vad, &cfg);

        // 500 ms of quiet lead-in containing a soft onset consonant marker (0.12) in the last
        // 400 ms before VAD triggers at 0.8 amplitude.
        let mut audio = vec![0.02_f32; 1_600]; // 100 ms older (evicted beyond 400 ms)
        audio.extend(vec![0.12_f32; 6_400]); // 400 ms soft onset (must be preserved!)
        audio.extend(vec![0.80_f32; 3_072]); // 192 ms loud speech (6 windows)
        audio.extend(vec![0.0_f32; 3_072]); // trailing silence (closes VAD)

        let segments = pipeline.feed(&audio).expect("feed");
        assert_eq!(segments.len(), 1);
        assert_eq!(segments[0].text, "hello 世界");

        let decoded = captured.lock().expect("lock");
        assert_eq!(decoded.len(), 1);
        let samples = &decoded[0];
        // Decoded buffer must preserve the 400 ms (6400-sample) onset pre-roll BEFORE the loud
        // 0.80 speech trigger (so soft initial consonants are never clipped by VAD).
        let first_loud = samples
            .iter()
            .position(|&s| (s - 0.80).abs() < 1e-4)
            .expect("loud speech trigger should be present");
        let preroll_before_loud = samples[..first_loud]
            .iter()
            .filter(|&&s| (s - 0.12).abs() < 1e-4)
            .count();
        assert!(
            preroll_before_loud >= 5_800,
            "expected ~400ms (6400 samples) of 0.12 onset pre-roll preserved before loud trigger, got {preroll_before_loud}"
        );
        // Must NEVER duplicate loud speech samples (regression guard for Silero lookback overlap).
        let loud_count = samples.iter().filter(|&&s| (s - 0.80).abs() < 1e-4).count();
        assert_eq!(
            loud_count, 3_072,
            "loud speech samples must not be duplicated by onset pre-roll"
        );
    }

    #[test]
    fn pipeline_manual_stop_finish_flushes_trailing_speech_without_dropping_words() {
        let cfg = SttConfig::default();
        let captured = Arc::new(Mutex::new(Vec::new()));
        let decoder = Box::new(RecordingMockDecoder {
            captured: Arc::clone(&captured),
            label: "deploy now".into(),
        });
        // Requires 10 silent windows to auto-close, so speech stays open until manual finish().
        let vad = Box::new(EnergyMockVad::new(0.5, 10));
        let mut pipeline = VoicePipeline::new(decoder, vad, &cfg);

        let speech = vec![0.75_f32; 4_096]; // 256 ms speech, zero trailing silence
        let mid = pipeline.feed(&speech).expect("feed");
        assert!(mid.is_empty(), "utterance should still be open before stop");
        assert!(pipeline.is_in_speech());

        let flushed = pipeline.finish().expect("finish");
        assert_eq!(flushed.len(), 1);
        assert_eq!(flushed[0].text, "deploy now");
        assert!(!pipeline.is_in_speech());
    }

    #[test]
    fn wav_reader_decodes_and_resamples_to_16k_mono() {
        let dir = tempfile::tempdir().expect("tempdir");
        let wav_path = dir.path().join("tone.wav");
        // Write 0.25s @ 24 kHz (6,000 samples) and verify resampled to 16 kHz (~4,000 samples).
        let input: Vec<f32> = (0..6_000)
            .map(|i| ((i as f32) * 0.05).sin() * 0.5)
            .collect();
        write_pcm_f32_wav(&wav_path, &input, 24_000).expect("write wav");

        let out = read_wav_mono_16k(&wav_path).expect("read wav");
        assert_eq!(out.len(), 4_000);
        assert!(compute_rms_level(&out) > 0.3);
        assert_eq!(compute_rms_level(&[0.0; 128]), 0.0);
    }

    #[test]
    fn pipeline_empty_decode_resets_in_speech_and_multi_segment_ptt_preserves_trailing_phrase() {
        struct EmptyThenTextDecoder {
            calls: usize,
        }
        impl SttDecoder for EmptyThenTextDecoder {
            fn decode(&mut self, _samples_16k: &[f32]) -> Result<Option<String>, CopilotError> {
                self.calls += 1;
                if self.calls == 1 {
                    Ok(None)
                } else {
                    Ok(Some(format!("seg-{}", self.calls)))
                }
            }
        }

        let cfg = SttConfig::default();
        // Close after 4 silent windows during feed.
        let vad = Box::new(EnergyMockVad::new(0.5, 4));
        let mut pipeline =
            VoicePipeline::new(Box::new(EmptyThenTextDecoder { calls: 0 }), vad, &cfg);

        // First burst decodes as empty (noise/cough): `in_speech` must reset cleanly.
        let mut burst1 = vec![0.75_f32; 1_024];
        burst1.extend(vec![0.0_f32; 2_560]);
        let segs1 = pipeline.feed(&burst1).expect("feed noise");
        assert!(segs1.is_empty());
        assert!(
            !pipeline.is_in_speech(),
            "empty-decode popped VAD segment must still reset in_speech"
        );

        // Second burst closes normally, followed by a brief third burst without trailing silence.
        let mut burst2 = vec![0.75_f32; 1_024];
        burst2.extend(vec![0.0_f32; 2_560]);
        let segs2 = pipeline.feed(&burst2).expect("feed seg2");
        assert_eq!(segs2.len(), 1);
        assert_eq!(segs2[0].text, "seg-2");

        let trailing_short = vec![0.75_f32; 1_024];
        let _ = pipeline.feed(&trailing_short).expect("feed trailing");
        let flushed = pipeline.finish().expect("finish trailing");
        assert_eq!(flushed.len(), 1);
        assert_eq!(flushed[0].text, "seg-3");
    }
}
