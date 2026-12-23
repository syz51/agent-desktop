//! Streaming dual-track demuxer separating concise spoken talk-back (`<spoken>...</spoken>`)
//! from rich Markdown display output (`#![forbid(unsafe_code)]`).
//!
//! When Copilot voice mode is active in `summary` mode, the LLM can front-load a concise
//! `<spoken>...</spoken>` summary followed by the full Markdown display reply:
//! - Characters inside `<spoken>...</spoken>` stream immediately to `SpokenDelta` so TTS
//!   synthesis begins before the rest of the reply finishes, while staying hidden from the HUD.
//! - Once `</spoken>` closes, `spoken_done = true` signals TTS to flush its final spoken clause
//!   immediately while the remaining Markdown streams exclusively to `TextDelta` (HUD display).
//! - If the display body after `</spoken>` is empty (a short 1-sentence answer), `finish()`
//!   promotes the spoken text to the display reply so the HUD card is never blank.
//! - If the model omits `<spoken>` in `summary` mode, display streams normally while speech
//!   mirrors sanitized prose up to `max_fallback_chars` (or the first bullet list, numbered list,
//!   table, horizontal rule, or code fence once a lead has been spoken), then emits a brief
//!   language-matched truncation cue (`"More details on screen."` / `"详细内容请看屏幕。"`).
//! - Even when voice mode is off (`DisplayOnly`), any stray `<spoken>...</spoken>` wrapper is
//!   defensively stripped so raw tags never leak into the HUD, Copy, or `history.db`.

use crate::tts::text::{contains_cjk, sanitize_for_speech};
use crate::types::{DEFAULT_TTS_MAX_FALLBACK_CHARS, TtsSpokenMode};

const OPEN_TAG: &str = "<spoken>";
const CLOSE_TAG: &str = "</spoken>";

/// Brief English cue spoken when fallback speech is truncated before screen details.
pub const FALLBACK_TRUNCATION_CUE_EN: &str = "More details on screen.";
/// Brief Chinese cue spoken when fallback speech is truncated before screen details.
pub const FALLBACK_TRUNCATION_CUE_ZH: &str = "详细内容请看屏幕。";

/// Operating mode for [`DualTrackDemuxer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DualTrackMode {
    /// Voice is disabled: emit display text only while defensively stripping stray `<spoken>` tags.
    DisplayOnly,
    /// Voice enabled in summary mode: demux `<spoken>...</spoken>`, or apply bounded fallback + brief cue.
    Summary,
    /// Voice enabled in verbatim mode: mirror full display text to speech (still stripping stray tags).
    Verbatim,
}

impl DualTrackMode {
    /// Derive demuxer mode from per-turn `voice_mode` and configured [`TtsSpokenMode`].
    #[must_use]
    pub const fn from_options(voice_mode: bool, spoken_mode: TtsSpokenMode) -> Self {
        if !voice_mode {
            Self::DisplayOnly
        } else {
            match spoken_mode {
                TtsSpokenMode::Summary => Self::Summary,
                TtsSpokenMode::Verbatim => Self::Verbatim,
            }
        }
    }
}

/// Configuration for [`DualTrackDemuxer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DualTrackConfig {
    pub mode: DualTrackMode,
    pub max_fallback_chars: usize,
}

impl Default for DualTrackConfig {
    fn default() -> Self {
        Self {
            mode: DualTrackMode::DisplayOnly,
            max_fallback_chars: DEFAULT_TTS_MAX_FALLBACK_CHARS,
        }
    }
}

/// Incremental output emitted by [`DualTrackDemuxer::push_delta`] or
/// [`DualTrackDemuxer::on_tool_boundary`].
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DualTrackStep {
    /// Clean display text delta for the HUD card (never contains `<spoken>` tags).
    pub display_delta: String,
    /// Spoken text delta for `TtsTurnStream`.
    pub spoken_delta: String,
    /// True when the spoken track for this segment just finished (`</spoken>` or fallback cutoff).
    pub spoken_done: bool,
    /// Transient pre-tool spoken acknowledgement captured at a tool boundary without
    /// appending to `display_accum`.
    pub ephemeral_ack: Option<String>,
}

/// Finalized output emitted by [`DualTrackDemuxer::finish`] at turn completion.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct DualTrackFinish {
    /// Final display delta to append (e.g. promoted spoken-only reply or flushed prefix).
    pub display_delta: String,
    /// Final spoken delta to feed to TTS (e.g. unclosed tag flush or trailing fallback text).
    pub spoken_delta: String,
    /// True if TTS should flush remaining buffered clauses.
    pub spoken_done: bool,
    /// Clean final display reply for `StreamTurnOutcome::reply`, HUD, Copy, and `history.db`.
    pub display_reply: String,
    /// Clean final spoken text produced for this turn, if any.
    pub spoken_reply: Option<String>,
    /// True if fallback truncation was triggered during the turn.
    pub fallback_truncated: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DemuxState {
    /// Inspecting the start of a text segment for an optional `<spoken>` tag.
    DetectStart { pending: String },
    /// Inside `<spoken>...</spoken>`, streaming directly to the spoken track.
    InSpoken { close_buf: String },
    /// Skipping whitespace/newlines immediately after `</spoken>` before display text begins.
    AfterSpokenLeadingWs,
    /// Streaming display text after an explicit `<spoken>...</spoken>` block (not mirrored to TTS).
    InDisplay,
    /// Model omitted `<spoken>`: streaming display normally while mirroring to speech (bounded in `Summary`).
    FallbackMirror,
}

/// Stateful per-segment fallback guard that bounds literal mirroring when the model
/// omits `<spoken>` in [`DualTrackMode::Summary`].
#[derive(Debug, Default, Clone)]
struct FallbackGuard {
    line_buf: String,
    emitted_chars: usize,
    truncated: bool,
    in_code_fence: bool,
    fence_char: char,
    fence_len: usize,
    /// Track whether any non-whitespace prose was dropped after truncation so we know to emit the cue.
    cue_emitted: bool,
}

impl FallbackGuard {
    fn reset_segment(&mut self) {
        self.line_buf.clear();
        self.emitted_chars = 0;
        self.truncated = false;
        self.in_code_fence = false;
        self.fence_char = '`';
        self.fence_len = 3;
        self.cue_emitted = false;
    }

    /// Feed raw display text in fallback summary mode, appending allowed spoken text into
    /// `spoken_out` and setting `spoken_done` if truncation triggers.
    fn push(
        &mut self,
        text: &str,
        max_chars: usize,
        spoken_accum: &mut String,
        spoken_out: &mut String,
        spoken_done: &mut bool,
    ) {
        if self.truncated {
            return;
        }
        for ch in text.chars() {
            if self.truncated {
                return;
            }
            if ch == '\r' {
                continue;
            }
            if ch == '\n' {
                let line = std::mem::take(&mut self.line_buf);
                self.process_complete_line(&line, max_chars, spoken_accum, spoken_out, spoken_done);
                continue;
            }
            self.line_buf.push(ch);

            // If the current single line already exceeds the fallback budget, cut cleanly
            // without waiting for a trailing newline (checking structured Markdown prefixes first).
            if !self.in_code_fence
                && self.emitted_chars + self.line_buf.chars().count() > max_chars + 40
            {
                self.flush_line_prefix_and_truncate(
                    max_chars,
                    spoken_accum,
                    spoken_out,
                    spoken_done,
                );
            }
        }
    }

    fn finish_segment(
        &mut self,
        max_chars: usize,
        spoken_accum: &mut String,
        spoken_out: &mut String,
        spoken_done: &mut bool,
    ) {
        if self.truncated {
            return;
        }
        let trailing = std::mem::take(&mut self.line_buf);
        if !trailing.is_empty() {
            self.process_complete_line(&trailing, max_chars, spoken_accum, spoken_out, spoken_done);
        }
    }

    fn process_complete_line(
        &mut self,
        line: &str,
        max_chars: usize,
        spoken_accum: &mut String,
        spoken_out: &mut String,
        spoken_done: &mut bool,
    ) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return;
        }

        // Detect fenced code blocks (` ``` ` / `~~~`).
        if let Some((fc, flen, is_opener)) = detect_fence_line(line, self.in_code_fence) {
            if self.in_code_fence {
                if fc == self.fence_char && flen >= self.fence_len {
                    self.in_code_fence = false;
                }
                return;
            }
            if is_opener {
                self.in_code_fence = true;
                self.fence_char = fc;
                self.fence_len = flen;
                // Truncate speech with a brief cue at code blocks.
                self.trigger_truncation(spoken_accum, spoken_out, spoken_done);
                return;
            }
        }
        if self.in_code_fence {
            return;
        }

        // Horizontal rule or Markdown table triggers truncation.
        if is_horizontal_rule_or_table(trimmed) {
            self.trigger_truncation(spoken_accum, spoken_out, spoken_done);
            return;
        }

        // Bullet or numbered list: if we already emitted a lead sentence (>= 12 chars),
        // stop cleanly before reading out the list and append the brief cue.
        let is_list = is_list_item_line(trimmed);
        if is_list && self.emitted_chars >= 12 {
            self.trigger_truncation(spoken_accum, spoken_out, spoken_done);
            return;
        }

        let cleaned = sanitize_for_speech(trimmed);
        if cleaned.is_empty() {
            return;
        }
        let clean_len = cleaned.chars().count();

        if self.emitted_chars > 0 && self.emitted_chars + clean_len > max_chars {
            self.trigger_truncation(spoken_accum, spoken_out, spoken_done);
            return;
        }

        if clean_len > max_chars {
            // Single long paragraph exceeding budget: take a clean sentence/word prefix up to max_chars.
            let prefix = slice_clean_spoken_prefix(&cleaned, max_chars);
            if !prefix.is_empty() {
                append_spoken_piece(spoken_accum, spoken_out, &prefix);
                self.emitted_chars += prefix.chars().count();
            }
            self.trigger_truncation(spoken_accum, spoken_out, spoken_done);
            return;
        }

        append_spoken_piece(spoken_accum, spoken_out, &cleaned);
        self.emitted_chars += clean_len;
    }

    fn flush_line_prefix_and_truncate(
        &mut self,
        max_chars: usize,
        spoken_accum: &mut String,
        spoken_out: &mut String,
        spoken_done: &mut bool,
    ) {
        let raw = std::mem::take(&mut self.line_buf);
        let trimmed = raw.trim();
        // Never speak a prefix of structured Markdown (code fence, table, horizontal rule,
        // or bullet/numbered list after an existing lead) when truncating mid-line.
        let is_structured_cutoff = detect_fence_line(&raw, self.in_code_fence).is_some()
            || is_horizontal_rule_or_table(trimmed)
            || is_partial_table_row(trimmed)
            || (is_list_item_line(trimmed) && self.emitted_chars >= 12);
        if !is_structured_cutoff {
            let remaining = max_chars.saturating_sub(self.emitted_chars);
            if remaining >= 20 {
                let cleaned = sanitize_for_speech(trimmed);
                let prefix = slice_clean_spoken_prefix(&cleaned, remaining);
                if !prefix.is_empty() {
                    append_spoken_piece(spoken_accum, spoken_out, &prefix);
                    self.emitted_chars += prefix.chars().count();
                }
            }
        }
        self.trigger_truncation(spoken_accum, spoken_out, spoken_done);
    }

    fn trigger_truncation(
        &mut self,
        spoken_accum: &mut String,
        spoken_out: &mut String,
        spoken_done: &mut bool,
    ) {
        self.truncated = true;
        if !self.cue_emitted {
            self.cue_emitted = true;
            let cue = fallback_truncation_cue(spoken_accum);
            append_spoken_piece(spoken_accum, spoken_out, cue);
        }
        *spoken_done = true;
    }
}

/// Choose the language-matched brief cue spoken when fallback text is truncated.
#[must_use]
pub fn fallback_truncation_cue(spoken_so_far: &str) -> &'static str {
    if contains_cjk(spoken_so_far) {
        FALLBACK_TRUNCATION_CUE_ZH
    } else {
        FALLBACK_TRUNCATION_CUE_EN
    }
}

/// Streaming dual-track demuxer for one Copilot turn.
#[derive(Debug, Clone)]
pub struct DualTrackDemuxer {
    config: DualTrackConfig,
    state: DemuxState,
    display_accum: String,
    /// Cumulative spoken text across all segments (used for CJK detection and fallback).
    spoken_accum: String,
    /// Non-ephemeral spoken text (excludes pre-tool spoken-only acks so `finish()`
    /// never replays an earlier ack when a final answer exists).
    final_spoken_accum: String,
    /// Most recent pre-tool spoken-only acknowledgement kept out of `display_accum`
    /// unless the entire turn ends with no display reply (fire-and-forget tool).
    last_ephemeral_ack: Option<String>,
    /// Per-segment spoken buffer used to promote spoken-only `<spoken>...</spoken>`
    /// segments into display output or capture them as an ephemeral ack on tool boundaries.
    segment_spoken_accum: String,
    segment_display_emitted: bool,
    segment_saw_explicit_spoken: bool,
    need_spoken_separator: bool,
    saw_explicit_spoken: bool,
    any_fallback_truncated: bool,
    fallback: FallbackGuard,
}

impl DualTrackDemuxer {
    /// Construct a new demuxer for a turn.
    #[must_use]
    pub fn new(config: DualTrackConfig) -> Self {
        Self {
            config,
            state: DemuxState::DetectStart {
                pending: String::new(),
            },
            display_accum: String::new(),
            spoken_accum: String::new(),
            final_spoken_accum: String::new(),
            last_ephemeral_ack: None,
            segment_spoken_accum: String::new(),
            segment_display_emitted: false,
            segment_saw_explicit_spoken: false,
            need_spoken_separator: false,
            saw_explicit_spoken: false,
            any_fallback_truncated: false,
            fallback: FallbackGuard::default(),
        }
    }

    /// Return the clean display text accumulated so far (used for cancelled/failed turn logs).
    #[must_use]
    pub fn display_so_far(&self) -> String {
        let trimmed = self.display_accum.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
        if let DemuxState::DetectStart { ref pending } = self.state {
            let p = pending.trim();
            if !p.is_empty() && !is_open_tag_prefix(p) {
                return p.to_string();
            }
        }
        let final_spoken = self.final_spoken_accum.trim();
        if !final_spoken.is_empty() {
            return final_spoken.to_string();
        }
        if let Some(ref ack) = self.last_ephemeral_ack {
            let a = ack.trim();
            if !a.is_empty() {
                return a.to_string();
            }
        }
        self.spoken_accum.trim().to_string()
    }

    /// Feed an incremental `agent_message_chunk` delta from `AgyStreamSession`.
    pub fn push_delta(&mut self, delta: &str) -> DualTrackStep {
        let mut step = DualTrackStep::default();
        if delta.is_empty() {
            return step;
        }
        self.process_text(delta, &mut step);
        if self.fallback.truncated {
            self.any_fallback_truncated = true;
        }
        step
    }

    /// Reset segment-level tag detection across a tool-call boundary so intermediate
    /// pre-tool text and post-tool final answers can each use `<spoken>...</spoken>` cleanly.
    pub fn on_tool_boundary(&mut self) -> DualTrackStep {
        let mut step = DualTrackStep::default();
        match &mut self.state {
            DemuxState::DetectStart { pending } => {
                if !pending.is_empty() {
                    let flushed = std::mem::take(pending);
                    self.emit_fallback_or_display(&flushed, &mut step);
                }
            }
            DemuxState::InSpoken { close_buf } => {
                // Unclosed `<spoken>` before a tool call: flush it as spoken and close segment.
                if !close_buf.is_empty() {
                    let flushed = std::mem::take(close_buf);
                    self.emit_spoken(&flushed, &mut step);
                }
                if self.config.mode != DualTrackMode::DisplayOnly {
                    step.spoken_done = true;
                }
            }
            DemuxState::FallbackMirror => {
                if self.config.mode == DualTrackMode::Summary {
                    let prev_len = self.spoken_accum.len();
                    self.fallback.finish_segment(
                        self.config.max_fallback_chars,
                        &mut self.spoken_accum,
                        &mut step.spoken_delta,
                        &mut step.spoken_done,
                    );
                    if self.spoken_accum.len() > prev_len {
                        self.segment_spoken_accum
                            .push_str(&self.spoken_accum[prev_len..]);
                    }
                    if self.fallback.truncated {
                        self.any_fallback_truncated = true;
                    }
                }
            }
            DemuxState::AfterSpokenLeadingWs | DemuxState::InDisplay => {}
        }

        // Pre-tool spoken-only `<spoken>...</spoken>` segments are ephemeral acknowledgements:
        // keep them out of `display_accum` and `final_spoken_accum` so the final HUD Markdown
        // card, Copy clipboard, and `history.db` stay clean, while saving the latest ack in case
        // the turn finishes with no post-tool reply (fire-and-forget tool).
        if self.segment_saw_explicit_spoken && !self.segment_display_emitted {
            let ack = self.segment_spoken_accum.trim().to_string();
            if !ack.is_empty() {
                self.last_ephemeral_ack = Some(ack.clone());
                if self.config.mode != DualTrackMode::DisplayOnly {
                    step.ephemeral_ack = Some(ack);
                }
            }
        } else {
            self.commit_segment_spoken_to_final();
        }

        // Preserve a clean paragraph break if another display segment follows later.
        if !self.display_accum.is_empty() && !self.display_accum.ends_with('\n') {
            self.display_accum.push('\n');
            step.display_delta.push('\n');
        }
        if !self.spoken_accum.is_empty() && !self.spoken_accum.ends_with(char::is_whitespace) {
            self.need_spoken_separator = true;
        }
        self.segment_spoken_accum.clear();
        self.segment_display_emitted = false;
        self.segment_saw_explicit_spoken = false;
        self.fallback.reset_segment();
        self.state = DemuxState::DetectStart {
            pending: String::new(),
        };
        step
    }

    /// Finalize the turn, flushing any buffered prefix/fallback text and promoting
    /// spoken-only segments into `display_reply` so the HUD is never missing an answer.
    pub fn finish(&mut self) -> DualTrackFinish {
        let mut step = DualTrackStep::default();

        match &mut self.state {
            DemuxState::DetectStart { pending } => {
                if !pending.is_empty() {
                    let flushed = std::mem::take(pending);
                    self.emit_fallback_or_display(&flushed, &mut step);
                }
            }
            DemuxState::InSpoken { close_buf } => {
                if !close_buf.is_empty() {
                    let flushed = std::mem::take(close_buf);
                    self.emit_spoken(&flushed, &mut step);
                }
                if self.config.mode != DualTrackMode::DisplayOnly {
                    step.spoken_done = true;
                }
            }
            DemuxState::FallbackMirror => {
                if self.config.mode == DualTrackMode::Summary {
                    let prev_len = self.spoken_accum.len();
                    self.fallback.finish_segment(
                        self.config.max_fallback_chars,
                        &mut self.spoken_accum,
                        &mut step.spoken_delta,
                        &mut step.spoken_done,
                    );
                    if self.spoken_accum.len() > prev_len {
                        self.segment_spoken_accum
                            .push_str(&self.spoken_accum[prev_len..]);
                    }
                    if self.fallback.truncated {
                        self.any_fallback_truncated = true;
                    }
                }
            }
            DemuxState::AfterSpokenLeadingWs | DemuxState::InDisplay => {}
        }

        self.state = DemuxState::InDisplay;
        self.commit_segment_spoken_to_final();
        self.promote_segment_spoken_if_display_empty(&mut step);

        // Final safety net if display is still empty (e.g. fire-and-forget pre-tool ack only):
        // promote the latest ephemeral ack first, else fall back to accumulated spoken text.
        let mut display_reply = self.display_accum.trim().to_string();
        if display_reply.is_empty() {
            let promoted = self
                .last_ephemeral_ack
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| self.spoken_accum.trim())
                .to_string();
            if !promoted.is_empty() {
                display_reply = promoted.clone();
                if step.display_delta.is_empty() {
                    step.display_delta = promoted;
                }
            }
        }

        let spoken_reply = if self.config.mode == DualTrackMode::DisplayOnly {
            None
        } else {
            let final_trimmed = self.final_spoken_accum.trim();
            if !final_trimmed.is_empty() {
                Some(final_trimmed.to_string())
            } else {
                self.last_ephemeral_ack
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .or_else(|| {
                        let trimmed = self.spoken_accum.trim();
                        (!trimmed.is_empty()).then(|| trimmed.to_string())
                    })
            }
        };

        DualTrackFinish {
            display_delta: step.display_delta,
            spoken_delta: step.spoken_delta,
            spoken_done: step.spoken_done || (spoken_reply.is_some() && !self.saw_explicit_spoken),
            display_reply,
            spoken_reply,
            fallback_truncated: self.any_fallback_truncated,
        }
    }

    fn process_text(&mut self, incoming: &str, step: &mut DualTrackStep) {
        let mut chunk = incoming.to_string();
        loop {
            if chunk.is_empty() {
                break;
            }
            match &mut self.state {
                DemuxState::DetectStart { pending } => {
                    pending.push_str(&chunk);
                    chunk.clear();

                    let leading_ws = pending.len() - pending.trim_start().len();
                    let trimmed = &pending[leading_ws..];
                    if trimmed.is_empty() {
                        // Still only leading whitespace; wait for first real token.
                        break;
                    }

                    if trimmed.len() >= OPEN_TAG.len() {
                        if trimmed.is_char_boundary(OPEN_TAG.len())
                            && trimmed[..OPEN_TAG.len()].eq_ignore_ascii_case(OPEN_TAG)
                        {
                            let rest = trimmed[OPEN_TAG.len()..].to_string();
                            self.saw_explicit_spoken = true;
                            self.segment_saw_explicit_spoken = true;
                            self.state = DemuxState::InSpoken {
                                close_buf: String::new(),
                            };
                            chunk = rest;
                            continue;
                        }
                        // Definitively not `<spoken>`: flush pending into display/fallback.
                        let flushed = std::mem::take(pending);
                        self.transition_to_non_spoken();
                        self.emit_fallback_or_display(&flushed, step);
                        break;
                    }

                    if is_open_tag_prefix(trimmed) {
                        // Could still become `<spoken>`; hold briefly.
                        break;
                    }

                    // Cannot match `<spoken>`: flush immediately with zero added latency.
                    let flushed = std::mem::take(pending);
                    self.transition_to_non_spoken();
                    self.emit_fallback_or_display(&flushed, step);
                    break;
                }
                DemuxState::InSpoken { close_buf } => {
                    close_buf.push_str(&chunk);
                    chunk.clear();

                    if let Some(pos) = find_ascii_case_insensitive(close_buf, CLOSE_TAG) {
                        let before = close_buf[..pos].to_string();
                        let after = close_buf[pos + CLOSE_TAG.len()..].to_string();
                        self.state = DemuxState::AfterSpokenLeadingWs;
                        if !before.is_empty() {
                            self.emit_spoken(&before, step);
                        }
                        if self.config.mode != DualTrackMode::DisplayOnly {
                            step.spoken_done = true;
                        }
                        chunk = after;
                        continue;
                    }

                    // Flush everything before any trailing partial prefix of `</spoken>`.
                    let hold = trailing_close_tag_prefix_len(close_buf);
                    let emit_len = close_buf.len() - hold;
                    if emit_len > 0 {
                        let ready: String = close_buf.drain(..emit_len).collect();
                        self.emit_spoken(&ready, step);
                    }
                    break;
                }
                DemuxState::AfterSpokenLeadingWs => {
                    let trimmed = chunk.trim_start();
                    if trimmed.is_empty() {
                        break;
                    }
                    let rest = trimmed.to_string();
                    self.state = DemuxState::InDisplay;
                    chunk = rest;
                    continue;
                }
                DemuxState::InDisplay => {
                    self.display_accum.push_str(&chunk);
                    step.display_delta.push_str(&chunk);
                    if !chunk.trim().is_empty() {
                        self.segment_display_emitted = true;
                    }
                    break;
                }
                DemuxState::FallbackMirror => {
                    let text = std::mem::take(&mut chunk);
                    self.emit_fallback_or_display(&text, step);
                    break;
                }
            }
        }
    }

    fn transition_to_non_spoken(&mut self) {
        self.state = match self.config.mode {
            DualTrackMode::DisplayOnly => DemuxState::InDisplay,
            DualTrackMode::Summary | DualTrackMode::Verbatim => DemuxState::FallbackMirror,
        };
    }

    fn emit_spoken(&mut self, text: &str, step: &mut DualTrackStep) {
        if self.need_spoken_separator && !text.is_empty() {
            self.need_spoken_separator = false;
            if !text.starts_with(char::is_whitespace) {
                self.spoken_accum.push(' ');
            }
        }
        self.spoken_accum.push_str(text);
        self.segment_spoken_accum.push_str(text);
        if self.config.mode != DualTrackMode::DisplayOnly {
            step.spoken_delta.push_str(text);
        }
    }

    fn commit_segment_spoken_to_final(&mut self) {
        let trimmed = self.segment_spoken_accum.trim();
        if trimmed.is_empty() {
            return;
        }
        let need_space = !self.final_spoken_accum.is_empty()
            && !self.final_spoken_accum.ends_with(char::is_whitespace)
            && !self
                .final_spoken_accum
                .ends_with(['。', '！', '？', '，', '；']);
        if need_space {
            self.final_spoken_accum.push(' ');
        }
        self.final_spoken_accum.push_str(trimmed);
    }

    fn promote_segment_spoken_if_display_empty(&mut self, step: &mut DualTrackStep) {
        if !self.segment_saw_explicit_spoken || self.segment_display_emitted {
            return;
        }
        let promoted = self.segment_spoken_accum.trim().to_string();
        if promoted.is_empty() {
            return;
        }
        if !self.display_accum.is_empty() && !self.display_accum.ends_with('\n') {
            self.display_accum.push('\n');
            step.display_delta.push('\n');
        }
        self.display_accum.push_str(&promoted);
        step.display_delta.push_str(&promoted);
        self.segment_display_emitted = true;
    }

    fn emit_fallback_or_display(&mut self, text: &str, step: &mut DualTrackStep) {
        self.display_accum.push_str(text);
        step.display_delta.push_str(text);
        if !text.trim().is_empty() {
            self.segment_display_emitted = true;
        }
        match self.config.mode {
            DualTrackMode::DisplayOnly => {}
            DualTrackMode::Verbatim => {
                if self.need_spoken_separator && !text.is_empty() {
                    self.need_spoken_separator = false;
                    if !text.starts_with(char::is_whitespace) {
                        self.spoken_accum.push(' ');
                        step.spoken_delta.push(' ');
                    }
                }
                self.spoken_accum.push_str(text);
                self.segment_spoken_accum.push_str(text);
                step.spoken_delta.push_str(text);
            }
            DualTrackMode::Summary => {
                self.need_spoken_separator = false;
                let prev_len = self.spoken_accum.len();
                self.fallback.push(
                    text,
                    self.config.max_fallback_chars,
                    &mut self.spoken_accum,
                    &mut step.spoken_delta,
                    &mut step.spoken_done,
                );
                if self.spoken_accum.len() > prev_len {
                    self.segment_spoken_accum
                        .push_str(&self.spoken_accum[prev_len..]);
                }
            }
        }
    }
}

/// One-shot convenience helper for non-streamed fallback replies.
#[must_use]
pub fn split_dual_track_reply(raw: &str, config: DualTrackConfig) -> DualTrackFinish {
    let mut demuxer = DualTrackDemuxer::new(config);
    let _ = demuxer.push_delta(raw);
    demuxer.finish()
}

fn is_open_tag_prefix(s: &str) -> bool {
    if s.len() > OPEN_TAG.len() || !s.is_ascii() {
        return false;
    }
    OPEN_TAG[..s.len()].eq_ignore_ascii_case(s)
}

fn find_ascii_case_insensitive(haystack: &str, needle: &str) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    let hb = haystack.as_bytes();
    let nb = needle.as_bytes();
    let first_lower = nb[0].to_ascii_lowercase();
    for i in 0..=(hb.len() - nb.len()) {
        if hb[i].to_ascii_lowercase() == first_lower
            && hb[i..i + nb.len()].eq_ignore_ascii_case(nb)
            && haystack.is_char_boundary(i)
        {
            return Some(i);
        }
    }
    None
}

/// Return the byte length of the longest suffix of `buf` that is a strict prefix
/// of `</spoken>` (case-insensitive). Guaranteed to land on a valid UTF-8 boundary
/// because `</spoken>` is pure ASCII starting with `'<'`.
fn trailing_close_tag_prefix_len(buf: &str) -> usize {
    let max_check = buf.len().min(CLOSE_TAG.len() - 1);
    let start = buf.len() - max_check;
    let bytes = buf.as_bytes();
    for idx in start..buf.len() {
        if bytes[idx] == b'<' {
            let tail = &bytes[idx..];
            if CLOSE_TAG.as_bytes()[..tail.len()].eq_ignore_ascii_case(tail) {
                return tail.len();
            }
        }
    }
    0
}

fn append_spoken_piece(spoken_accum: &mut String, spoken_out: &mut String, piece: &str) {
    let trimmed = piece.trim();
    if trimmed.is_empty() {
        return;
    }
    let need_space = !spoken_accum.is_empty()
        && !spoken_accum.ends_with(char::is_whitespace)
        && !spoken_accum.ends_with(['。', '！', '？', '，', '；'])
        && !trimmed.starts_with(char::is_whitespace);
    if need_space {
        spoken_accum.push(' ');
        spoken_out.push(' ');
    }
    spoken_accum.push_str(trimmed);
    spoken_out.push_str(trimmed);
}

fn detect_fence_line(line: &str, in_fence: bool) -> Option<(char, usize, bool)> {
    let trimmed = line.trim_start_matches(' ');
    if line.len() - trimmed.len() > 3 {
        return None;
    }
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let run_len = trimmed.chars().take_while(|&c| c == first).count();
    if run_len < 3 {
        return None;
    }
    if in_fence {
        let rest = trimmed[run_len..].trim();
        rest.is_empty().then_some((first, run_len, false))
    } else if first == '`' && trimmed[run_len..].contains('`') {
        None
    } else {
        Some((first, run_len, true))
    }
}

fn is_horizontal_rule_or_table(trimmed: &str) -> bool {
    if trimmed.starts_with('|') && trimmed.ends_with('|') && trimmed.len() >= 3 {
        return true;
    }
    let no_ws: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    no_ws.len() >= 3
        && (no_ws.chars().all(|c| c == '-')
            || no_ws.chars().all(|c| c == '*')
            || no_ws.chars().all(|c| c == '_'))
}

fn is_partial_table_row(trimmed: &str) -> bool {
    trimmed.starts_with('|') && trimmed[1..].contains('|')
}

fn is_list_item_line(trimmed: &str) -> bool {
    if trimmed.starts_with("- ")
        || trimmed.starts_with("* ")
        || trimmed.starts_with("+ ")
        || trimmed.starts_with("• ")
    {
        return true;
    }
    let digits = trimmed.chars().take_while(char::is_ascii_digit).count();
    if (1..=3).contains(&digits) {
        let rest = &trimmed[digits..];
        if rest.starts_with(". ") || rest.starts_with(") ") {
            return true;
        }
    }
    false
}

/// Slice a clean spoken prefix of `text` up to `max_chars` characters, preferring
/// the last sentence or clause boundary before `max_chars`, else word boundary.
fn slice_clean_spoken_prefix(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        return text.trim().to_string();
    }
    let mut byte_limit = text.len();
    for (count, (idx, _)) in text.char_indices().enumerate() {
        if count == max_chars {
            byte_limit = idx;
            break;
        }
    }
    let window = &text[..byte_limit];

    // Prefer sentence-ending punctuation at least 30% into the window.
    let min_sentence_idx = window.len() / 3;
    if let Some(pos) = window.rfind(['。', '！', '？', '.', '!', '?']) {
        let ch = window[pos..].chars().next().unwrap_or('.');
        let end = pos + ch.len_utf8();
        if end >= min_sentence_idx {
            return window[..end].trim().to_string();
        }
    }

    // Fall back to clause punctuation or whitespace.
    if let Some(pos) = window.rfind(['；', '，', ';', ',', ' '])
        && pos >= min_sentence_idx
    {
        return window[..pos]
            .trim_end_matches([',', ';', '，', '；', ' '])
            .trim()
            .to_string();
    }

    window.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demuxer_splits_explicit_spoken_tag_across_arbitrary_chunks() {
        let mut demux = DualTrackDemuxer::new(DualTrackConfig {
            mode: DualTrackMode::Summary,
            max_fallback_chars: 220,
        });

        let chunks = [
            "  <spo",
            "ken>PR 78 merged and ",
            "deployed cleanly.</spo",
            "ken>\n\n**Deployed `v0.4.11`**\n- Synced refs\n- Checked CI",
        ];

        let mut display = String::new();
        let mut spoken = String::new();
        let mut spoken_done_seen = false;
        for c in chunks {
            let step = demux.push_delta(c);
            display.push_str(&step.display_delta);
            spoken.push_str(&step.spoken_delta);
            if step.spoken_done {
                spoken_done_seen = true;
            }
        }
        assert!(
            spoken_done_seen,
            "closing </spoken> must signal early spoken_done"
        );
        assert_eq!(spoken, "PR 78 merged and deployed cleanly.");
        assert_eq!(
            display,
            "**Deployed `v0.4.11`**\n- Synced refs\n- Checked CI"
        );

        let fin = demux.finish();
        assert_eq!(
            fin.display_reply,
            "**Deployed `v0.4.11`**\n- Synced refs\n- Checked CI"
        );
        assert_eq!(
            fin.spoken_reply.as_deref(),
            Some("PR 78 merged and deployed cleanly.")
        );
        assert!(!fin.fallback_truncated);
    }

    #[test]
    fn demuxer_promotes_spoken_only_short_reply_to_display() {
        let mut demux = DualTrackDemuxer::new(DualTrackConfig {
            mode: DualTrackMode::Summary,
            max_fallback_chars: 220,
        });

        let step = demux.push_delta("<spoken>Safari is open now.</spoken>");
        assert_eq!(step.spoken_delta, "Safari is open now.");
        assert!(step.spoken_done);
        assert!(step.display_delta.is_empty());

        let fin = demux.finish();
        assert_eq!(fin.display_reply, "Safari is open now.");
        assert_eq!(fin.display_delta, "Safari is open now.");
        assert_eq!(fin.spoken_reply.as_deref(), Some("Safari is open now."));
    }

    #[test]
    fn demuxer_display_only_defensively_strips_stray_spoken_tags() {
        let fin = split_dual_track_reply(
            "<spoken>Done, all checks passed.</spoken>\n\n- `cargo test`: 53 passed",
            DualTrackConfig {
                mode: DualTrackMode::DisplayOnly,
                max_fallback_chars: 220,
            },
        );
        assert_eq!(fin.display_reply, "- `cargo test`: 53 passed");
        assert_eq!(fin.spoken_reply, None);

        // Spoken-only stray tag in DisplayOnly mode still preserves the message text.
        let fin_only = split_dual_track_reply(
            "<spoken>Done!</spoken>",
            DualTrackConfig {
                mode: DualTrackMode::DisplayOnly,
                max_fallback_chars: 220,
            },
        );
        assert_eq!(fin_only.display_reply, "Done!");
        assert_eq!(fin_only.spoken_reply, None);
    }

    #[test]
    fn demuxer_fallback_summary_truncates_at_bullets_with_language_matched_cue() {
        // English fallback stops before bullet list and appends English cue.
        let en = split_dual_track_reply(
            "All workspace checks passed cleanly.\n- crates/desktop-copilot: 42 tests\n- crates/desktop-macos: 18 tests",
            DualTrackConfig {
                mode: DualTrackMode::Summary,
                max_fallback_chars: 220,
            },
        );
        assert!(en.fallback_truncated);
        assert_eq!(
            en.spoken_reply.as_deref(),
            Some("All workspace checks passed cleanly. More details on screen.")
        );
        assert!(en.display_reply.contains("crates/desktop-macos"));

        // Chinese fallback stops before bullet list and appends Chinese cue.
        let zh = split_dual_track_reply(
            "所有检查都已通过，部署已经完成。\n- 已更新 Air 和 Pro 的二进制\n- 已验证本地 TTS 正常工作",
            DualTrackConfig {
                mode: DualTrackMode::Summary,
                max_fallback_chars: 220,
            },
        );
        assert!(zh.fallback_truncated);
        assert_eq!(
            zh.spoken_reply.as_deref(),
            Some("所有检查都已通过，部署已经完成。详细内容请看屏幕。")
        );
    }

    #[test]
    fn demuxer_fallback_summary_leaves_short_plain_reply_unmodified() {
        let fin = split_dual_track_reply(
            "Build finished cleanly with zero warnings.",
            DualTrackConfig {
                mode: DualTrackMode::Summary,
                max_fallback_chars: 220,
            },
        );
        assert!(!fin.fallback_truncated);
        assert_eq!(
            fin.spoken_reply.as_deref(),
            Some("Build finished cleanly with zero warnings.")
        );
    }

    #[test]
    fn demuxer_fallback_summary_caps_long_single_paragraph_with_cue() {
        let long = "First sentence finishes quickly. Second sentence explains what changed in the pipeline. Third sentence keeps going with lots of extra details that would take far too long to listen to aloud in the HUD.";
        let fin = split_dual_track_reply(
            long,
            DualTrackConfig {
                mode: DualTrackMode::Summary,
                max_fallback_chars: 100,
            },
        );
        assert!(fin.fallback_truncated);
        let spoken = fin.spoken_reply.expect("spoken reply");
        assert!(spoken.ends_with(FALLBACK_TRUNCATION_CUE_EN));
        assert!(spoken.len() < long.len());
        assert_eq!(fin.display_reply, long);
    }

    #[test]
    fn demuxer_verbatim_mode_mirrors_full_display_without_truncation() {
        let body = "Line one.\n- Bullet one\n- Bullet two\n- Bullet three";
        let fin = split_dual_track_reply(
            body,
            DualTrackConfig {
                mode: DualTrackMode::Verbatim,
                max_fallback_chars: 40,
            },
        );
        assert!(!fin.fallback_truncated);
        assert_eq!(fin.display_reply, body);
        assert_eq!(fin.spoken_reply.as_deref(), Some(body));
    }

    #[test]
    fn demuxer_handles_tool_boundary_between_two_spoken_segments() {
        let mut demux = DualTrackDemuxer::new(DualTrackConfig {
            mode: DualTrackMode::Summary,
            max_fallback_chars: 220,
        });

        let s1 = demux.push_delta("<spoken>Checking Air now.</spoken>");
        assert_eq!(s1.spoken_delta, "Checking Air now.");
        assert!(s1.spoken_done);
        assert!(s1.display_delta.is_empty());

        let boundary = demux.on_tool_boundary();
        assert_eq!(boundary.ephemeral_ack.as_deref(), Some("Checking Air now."));
        assert!(
            boundary.display_delta.is_empty(),
            "pre-tool spoken-only ack must not leak into display_delta"
        );

        let s2 = demux.push_delta("<spoken>Air is online.</spoken>\n**Air**: online (v0.4.11)");
        assert_eq!(s2.spoken_delta, "Air is online.");
        assert!(s2.spoken_done);
        assert_eq!(s2.display_delta, "**Air**: online (v0.4.11)");

        let fin = demux.finish();
        assert_eq!(fin.display_reply, "**Air**: online (v0.4.11)");
        assert_eq!(fin.spoken_reply.as_deref(), Some("Air is online."));
    }

    #[test]
    fn demuxer_promotes_fire_and_forget_pre_tool_ack_when_no_post_tool_reply() {
        let mut demux = DualTrackDemuxer::new(DualTrackConfig {
            mode: DualTrackMode::Summary,
            max_fallback_chars: 220,
        });

        let s1 = demux.push_delta("<spoken>Opening Safari now.</spoken>");
        assert_eq!(s1.spoken_delta, "Opening Safari now.");
        assert!(s1.spoken_done);

        let boundary = demux.on_tool_boundary();
        assert_eq!(
            boundary.ephemeral_ack.as_deref(),
            Some("Opening Safari now.")
        );
        assert!(boundary.display_delta.is_empty());

        let fin = demux.finish();
        assert_eq!(fin.display_reply, "Opening Safari now.");
        assert_eq!(fin.display_delta, "Opening Safari now.");
        assert_eq!(fin.spoken_reply.as_deref(), Some("Opening Safari now."));
    }

    #[test]
    fn demuxer_multi_tool_chain_keeps_two_acks_out_of_final_display_and_spoken() {
        let mut demux = DualTrackDemuxer::new(DualTrackConfig {
            mode: DualTrackMode::Summary,
            max_fallback_chars: 220,
        });

        let _ = demux.push_delta("<spoken>Checking Air now.</spoken>");
        let b1 = demux.on_tool_boundary();
        assert_eq!(b1.ephemeral_ack.as_deref(), Some("Checking Air now."));
        assert!(b1.display_delta.is_empty());

        let _ = demux.push_delta("<spoken>Air is up, checking Pro next.</spoken>");
        let b2 = demux.on_tool_boundary();
        assert_eq!(
            b2.ephemeral_ack.as_deref(),
            Some("Air is up, checking Pro next.")
        );
        assert!(b2.display_delta.is_empty());

        let s3 = demux.push_delta(
            "<spoken>Both Air and Pro are online.</spoken>\n- **Air**: online\n- **Pro**: online",
        );
        assert_eq!(s3.spoken_delta, "Both Air and Pro are online.");
        assert_eq!(s3.display_delta, "- **Air**: online\n- **Pro**: online");

        let fin = demux.finish();
        assert_eq!(fin.display_reply, "- **Air**: online\n- **Pro**: online");
        assert_eq!(
            fin.spoken_reply.as_deref(),
            Some("Both Air and Pro are online.")
        );
    }

    #[test]
    fn demuxer_display_only_strips_pre_tool_stray_spoken_without_leaking_into_display() {
        let mut demux = DualTrackDemuxer::new(DualTrackConfig {
            mode: DualTrackMode::DisplayOnly,
            max_fallback_chars: 220,
        });

        let s1 = demux.push_delta("<spoken>Checking Air now.</spoken>");
        assert!(s1.spoken_delta.is_empty());
        assert!(s1.display_delta.is_empty());

        let b1 = demux.on_tool_boundary();
        assert!(b1.ephemeral_ack.is_none());
        assert!(b1.display_delta.is_empty());

        let s2 = demux.push_delta("<spoken>Done.</spoken>\n**Air**: online");
        assert!(s2.spoken_delta.is_empty());
        assert_eq!(s2.display_delta, "**Air**: online");

        let fin = demux.finish();
        assert_eq!(fin.display_reply, "**Air**: online");
        assert_eq!(fin.spoken_reply, None);
    }

    #[test]
    fn demuxer_promotes_post_tool_spoken_only_answer_when_pre_tool_display_exists() {
        let mut demux = DualTrackDemuxer::new(DualTrackConfig {
            mode: DualTrackMode::Summary,
            max_fallback_chars: 220,
        });

        let _ = demux.push_delta("Checking Air...");
        let _ = demux.on_tool_boundary();
        let s2 = demux.push_delta("<spoken>Air is online.</spoken>");
        assert_eq!(s2.spoken_delta, "Air is online.");
        assert!(s2.spoken_done);

        let fin = demux.finish();
        assert_eq!(fin.display_reply, "Checking Air...\nAir is online.");
        assert_eq!(fin.display_delta, "Air is online.");
        assert_eq!(
            fin.spoken_reply.as_deref(),
            Some("Checking Air... Air is online.")
        );
    }

    #[test]
    fn demuxer_fallback_mid_line_overflow_does_not_speak_long_bullet_or_table_row() {
        let long_bullet = format!(
            "All checks passed cleanly.\n- {}",
            "very detailed item text ".repeat(15)
        );
        let fin = split_dual_track_reply(
            &long_bullet,
            DualTrackConfig {
                mode: DualTrackMode::Summary,
                max_fallback_chars: 120,
            },
        );
        assert!(fin.fallback_truncated);
        assert_eq!(
            fin.spoken_reply.as_deref(),
            Some("All checks passed cleanly. More details on screen.")
        );

        let long_table = format!(
            "Summary ready.\n| Host | Status | Details {} |",
            "extra ".repeat(30)
        );
        let fin_table = split_dual_track_reply(
            &long_table,
            DualTrackConfig {
                mode: DualTrackMode::Summary,
                max_fallback_chars: 120,
            },
        );
        assert!(fin_table.fallback_truncated);
        assert_eq!(
            fin_table.spoken_reply.as_deref(),
            Some("Summary ready. More details on screen.")
        );
    }

    #[test]
    fn demuxer_handles_non_spoken_angle_bracket_immediately() {
        let mut demux = DualTrackDemuxer::new(DualTrackConfig {
            mode: DualTrackMode::Summary,
            max_fallback_chars: 220,
        });

        let s1 = demux.push_delta("<div");
        assert_eq!(s1.display_delta, "<div");
        let s2 = demux.push_delta(">hello</div>");
        assert_eq!(s2.display_delta, ">hello</div>");
    }
}
