//! Clause-level streaming splitter, spoken-text sanitizer, CJK/English language
//! routing, and language-aware digit/version/percentage normalization for local
//! OmniVoice 4-bit TTS.

use serde::{Deserialize, Serialize};

use crate::types::DEFAULT_TTS_MIN_CLAUSE_CHARS;

/// Language class used to route a spoken clause to the matching reference clip
/// (`ref-zh` vs `ref-en`) and language-aware digit normalizer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClauseLanguage {
    /// Clause contains at least one CJK ideograph -> route to `ref-zh`.
    Zh,
    /// Pure non-CJK (English / Latin) clause -> route to `ref-en`.
    En,
}

impl ClauseLanguage {
    /// Wire language code passed to the OmniVoice MLX worker (`"zh"` or `"en"`).
    #[must_use]
    pub const fn as_code(self) -> &'static str {
        match self {
            Self::Zh => "zh",
            Self::En => "en",
        }
    }

    /// Reference slot name (`"ref-zh"` or `"ref-en"`).
    #[must_use]
    pub const fn ref_slot_name(self) -> &'static str {
        match self {
            Self::Zh => "ref-zh",
            Self::En => "ref-en",
        }
    }
}

/// Which voice cloning reference clips are loaded in the worker.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct LoadedVoiceRefs {
    pub en: bool,
    pub zh: bool,
}

impl LoadedVoiceRefs {
    /// True when both `en` and `zh` reference clips are available (Auto Dual-Ref).
    #[must_use]
    pub const fn is_dual_ref(self) -> bool {
        self.en && self.zh
    }

    /// True when at least one reference clip is loaded.
    #[must_use]
    pub const fn has_any(self) -> bool {
        self.en || self.zh
    }
}

/// Resolved voice routing target for a single spoken clause.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum ClauseVoiceRoute {
    /// Clone using cached reference prompt tokens (`ref-zh` or `ref-en`).
    CloneRef {
        slot: String,
        language: ClauseLanguage,
    },
    /// Fall back to OmniVoice Voice Design (`instruct` + `language`).
    VoiceDesign {
        language: ClauseLanguage,
        instruct: String,
    },
}

/// A sanitized, normalized clause ready for TTS synthesis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PreparedClause {
    /// Original sanitized text before digit normalization.
    pub raw_spoken: String,
    /// Final text sent to OmniVoice (with optional digit normalization applied).
    pub text: String,
    /// Detected clause language (`Zh` if any CJK ideograph is present, else `En`).
    pub language: ClauseLanguage,
}

/// Configuration for [`ClauseSplitter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ClauseSplitConfig {
    /// Minimum character count before a comma/semicolon/soft boundary flushes.
    pub min_clause_chars: usize,
    /// Hard upper bound (chars) to prevent unbounded clauses without punctuation.
    pub max_clause_chars: usize,
    /// Whether to apply language-aware digit/version/percentage normalization.
    pub normalize_digits: bool,
}

impl Default for ClauseSplitConfig {
    fn default() -> Self {
        Self {
            min_clause_chars: DEFAULT_TTS_MIN_CLAUSE_CHARS,
            max_clause_chars: 220,
            normalize_digits: true,
        }
    }
}

/// Returns true when `ch` is a CJK Unified Ideograph (Han character).
#[must_use]
pub const fn is_cjk_ideograph(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xF900..=0xFAFF
            | 0x20000..=0x2A6DF
            | 0x2A700..=0x2B73F
            | 0x2B740..=0x2B81F
            | 0x2B820..=0x2CEAF
            | 0x2CEB0..=0x2EBEF
            | 0x30000..=0x3134F
    )
}

/// Returns true when `text` contains at least one CJK ideograph.
#[must_use]
pub fn contains_cjk(text: &str) -> bool {
    text.chars().any(is_cjk_ideograph)
}

/// Classify a clause into [`ClauseLanguage::Zh`] (any CJK character present)
/// or [`ClauseLanguage::En`] (pure non-CJK).
#[must_use]
pub fn detect_clause_language(text: &str) -> ClauseLanguage {
    if contains_cjk(text) {
        ClauseLanguage::Zh
    } else {
        ClauseLanguage::En
    }
}

/// Route a clause to either its cached reference clip (`ref-zh` / `ref-en`) or
/// OmniVoice Voice Design fallback when the matching reference is unavailable.
#[must_use]
pub fn route_clause_voice(
    text: &str,
    refs: LoadedVoiceRefs,
    voice_design_instruct: &str,
) -> ClauseVoiceRoute {
    let language = detect_clause_language(text);
    let has_matching_ref = match language {
        ClauseLanguage::Zh => refs.zh,
        ClauseLanguage::En => refs.en,
    };
    if has_matching_ref {
        ClauseVoiceRoute::CloneRef {
            slot: language.ref_slot_name().to_string(),
            language,
        }
    } else {
        ClauseVoiceRoute::VoiceDesign {
            language,
            instruct: voice_design_instruct.trim().to_string(),
        }
    }
}

/// Prepare a single text fragment for speech (sanitize + classify + optional digit normalization).
///
/// Returns `None` if nothing speakable remains after stripping Markdown, code, URLs, paths, and SHAs.
#[must_use]
pub fn prepare_spoken_clause(raw: &str, normalize_digits: bool) -> Option<PreparedClause> {
    prepare_spoken_clause_inner(raw, normalize_digits, true)
}

fn prepare_spoken_clause_inner(
    raw: &str,
    normalize_digits: bool,
    strip_fences: bool,
) -> Option<PreparedClause> {
    let sanitized = sanitize_for_speech_inner(raw, strip_fences);
    if !has_speakable_content(&sanitized) {
        return None;
    }
    let language = detect_clause_language(&sanitized);
    let text = if normalize_digits {
        normalize_spoken_text(&sanitized, language)
    } else {
        sanitized.clone()
    };
    let text = collapse_whitespace(&text);
    if !has_speakable_content(&text) {
        return None;
    }
    Some(PreparedClause {
        raw_spoken: sanitized,
        text,
        language,
    })
}

/// Stateful incremental splitter that taps `AgyStreamSession` `text_delta`
/// chunks, filters out fenced code blocks across chunk boundaries, and flushes
/// speakable clauses on natural punctuation while coalescing tiny fragments.
#[derive(Debug, Clone)]
pub struct ClauseSplitter {
    config: ClauseSplitConfig,
    /// Incoming line/prose buffer not yet split into clauses.
    buffer: String,
    /// Small clause fragment waiting to coalesce with subsequent text.
    pending_fragment: String,
    /// Tracks whether we are currently inside a Markdown fenced code block.
    in_code_fence: bool,
    /// Fence delimiter char (`'`'` or `'~'`) and minimum closing length when `in_code_fence`.
    fence_char: char,
    fence_len: usize,
    /// Partial current line buffer used solely to detect opening/closing code fences cleanly.
    line_buf: String,
    /// True while still at the start of the current line (before flushing mid-line prose).
    at_line_start: bool,
}

impl ClauseSplitter {
    /// Construct a new splitter with the given configuration.
    #[must_use]
    pub fn new(config: ClauseSplitConfig) -> Self {
        Self {
            config,
            buffer: String::new(),
            pending_fragment: String::new(),
            in_code_fence: false,
            fence_char: '`',
            fence_len: 3,
            line_buf: String::new(),
            at_line_start: true,
        }
    }

    /// Feed an incremental `text_delta` chunk and collect any newly completed spoken clauses.
    pub fn push_delta(&mut self, delta: &str) -> Vec<PreparedClause> {
        let mut out = Vec::new();
        for ch in delta.chars() {
            if ch == '\r' {
                continue;
            }
            if ch == '\n' {
                let was_at_line_start = self.at_line_start;
                self.at_line_start = true;
                let line = std::mem::take(&mut self.line_buf);
                if (was_at_line_start || self.in_code_fence) && self.consume_line_for_fence(&line) {
                    continue;
                }
                if !self.in_code_fence {
                    self.buffer.push_str(&line);
                    self.buffer.push('\n');
                    self.extract_ready_clauses(false, &mut out);
                }
                continue;
            }

            // While inside a code fence, accumulate the line only to detect its closing fence.
            if self.in_code_fence {
                self.line_buf.push(ch);
                continue;
            }

            // Once we have already emitted non-fence text on this line, stream directly into
            // `self.buffer` so mid-line ``` or ~~~ can never be mistaken for a fence opener.
            if !self.at_line_start {
                self.buffer.push(ch);
                self.extract_ready_clauses(false, &mut out);
                continue;
            }

            self.line_buf.push(ch);

            // Detect whether the beginning of the line might be a code fence (optional <=3 spaces + ``` or ~~~).
            let trimmed_start = self.line_buf.trim_start_matches(' ');
            if trimmed_start.is_empty() && self.line_buf.len() <= 3 {
                // Hold up to 3 leading spaces until the first non-space character arrives.
                continue;
            }
            if trimmed_start.starts_with('`') || trimmed_start.starts_with('~') {
                let leading_spaces = self.line_buf.len() - trimmed_start.len();
                if leading_spaces <= 3 {
                    let first = trimmed_start.chars().next().unwrap_or('`');
                    let run_len = trimmed_start.chars().take_while(|&c| c == first).count();
                    if run_len >= 3 || trimmed_start.len() == run_len {
                        // Accumulating or holding a potential fence opener until newline.
                        continue;
                    }
                }
            }

            // Not a code fence opener: flush line_buf into the streaming prose buffer immediately
            // so clauses inside a long single paragraph emit BEFORE any newline arrives!
            self.at_line_start = false;
            let text_so_far = std::mem::take(&mut self.line_buf);
            self.buffer.push_str(&text_so_far);
            self.extract_ready_clauses(false, &mut out);
        }
        out
    }

    /// Flush all remaining buffered text at turn end (`StreamTurnEvent::TurnDone`).
    pub fn finish(&mut self) -> Vec<PreparedClause> {
        let mut out = Vec::new();
        let was_at_line_start = self.at_line_start;
        let trailing_line = std::mem::take(&mut self.line_buf);
        if !self.in_code_fence
            && !(was_at_line_start && self.consume_line_for_fence(&trailing_line))
        {
            self.buffer.push_str(&trailing_line);
        }
        self.extract_ready_clauses(true, &mut out);
        if !self.pending_fragment.trim().is_empty() {
            let frag = std::mem::take(&mut self.pending_fragment);
            if let Some(prepared) =
                prepare_spoken_clause_inner(&frag, self.config.normalize_digits, false)
            {
                out.push(prepared);
            }
        }
        self.reset();
        out
    }

    /// Clear all internal state (e.g., after barge-in or turn reset).
    pub fn reset(&mut self) {
        self.buffer.clear();
        self.pending_fragment.clear();
        self.in_code_fence = false;
        self.fence_char = '`';
        self.fence_len = 3;
        self.line_buf.clear();
        self.at_line_start = true;
    }

    /// Inspect a complete line (without `\n`) for opening/closing Markdown code fences.
    /// Returns `true` if the line was a fence delimiter and should be dropped.
    fn consume_line_for_fence(&mut self, line: &str) -> bool {
        let trimmed = line.trim_start_matches(' ');
        let leading_spaces = line.len() - trimmed.len();
        if leading_spaces > 3 {
            return false;
        }
        let mut chars = trimmed.chars();
        let Some(first) = chars.next() else {
            return false;
        };
        if first != '`' && first != '~' {
            return false;
        }
        let run_len = trimmed.chars().take_while(|&c| c == first).count();
        if run_len < 3 {
            return false;
        }
        if self.in_code_fence {
            let rest = trimmed[run_len..].trim();
            if first == self.fence_char && run_len >= self.fence_len && rest.is_empty() {
                self.in_code_fence = false;
                return true;
            }
            return false;
        }
        // Only treat ``` with no inner backticks in info string as a fence opener.
        if first == '`' && trimmed[run_len..].contains('`') {
            return false;
        }
        self.in_code_fence = true;
        self.fence_char = first;
        self.fence_len = run_len;
        true
    }

    fn extract_ready_clauses(&mut self, flush_all: bool, out: &mut Vec<PreparedClause>) {
        loop {
            let split_idx = find_clause_boundary(&self.buffer, self.config.max_clause_chars);
            let Some((end_idx, is_hard)) = split_idx else {
                break;
            };
            let piece: String = self.buffer.drain(..end_idx).collect();
            self.push_piece(&piece, is_hard, out);
        }

        if flush_all && !self.buffer.is_empty() {
            let tail = std::mem::take(&mut self.buffer);
            self.push_piece(&tail, true, out);
        }
    }

    fn push_piece(&mut self, piece: &str, _is_hard_boundary: bool, out: &mut Vec<PreparedClause>) {
        // Fenced code blocks were already filtered at the line level in `push_delta`;
        // skip `strip_fenced_code_blocks` here so a mid-line `~~~` or triple-backtick
        // that ends up at the start of a split fragment is never misclassified as a fence.
        let cleaned = sanitize_for_speech_inner(piece, false);
        if !has_speakable_content(&cleaned) {
            return;
        }
        if !self.pending_fragment.is_empty() {
            if !self.pending_fragment.ends_with(' ') && !cleaned.starts_with(' ') {
                // Only insert a space when joining non-CJK boundaries.
                let prev_cjk = self
                    .pending_fragment
                    .chars()
                    .last()
                    .is_some_and(is_cjk_ideograph);
                let next_cjk = cleaned.chars().next().is_some_and(is_cjk_ideograph);
                if !(prev_cjk && next_cjk) {
                    self.pending_fragment.push(' ');
                }
            }
            self.pending_fragment.push_str(&cleaned);
        } else {
            self.pending_fragment.push_str(&cleaned);
        }

        let char_len = self.pending_fragment.chars().count();
        let min_chars = self.config.min_clause_chars;
        // Coalesce tiny fragments (< min_clause_chars) with the following clause.
        if char_len >= min_chars {
            let candidate = std::mem::take(&mut self.pending_fragment);
            if let Some(prepared) =
                prepare_spoken_clause_inner(&candidate, self.config.normalize_digits, false)
            {
                out.push(prepared);
            }
        }
    }
}

/// Find the earliest natural clause boundary byte offset (exclusive) in `buf`.
///
/// Returns `Some((byte_end, is_hard_boundary))`.
fn find_clause_boundary(buf: &str, max_clause_chars: usize) -> Option<(usize, bool)> {
    let bytes = buf.as_bytes();
    let mut char_count = 0usize;

    let mut iter = buf.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        char_count += 1;
        let next_idx = idx + ch.len_utf8();

        match ch {
            '\n' => return Some((next_idx, true)),
            '。' | '！' | '？' => return Some((next_idx, true)),
            '；' | '，' => return Some((next_idx, false)),
            '!' | '?' => {
                // Wait for trailing whitespace/closing quote or next char so `?!` stays together.
                if let Some(&(_, next_ch)) = iter.peek() {
                    if matches!(next_ch, '!' | '?' | '"' | '\'' | ')' | ']' | '”' | '’') {
                        continue;
                    }
                    return Some((next_idx, true));
                }
            }
            ';' => {
                if iter.peek().is_some() {
                    return Some((next_idx, false));
                }
            }
            ',' => {
                // Do not split inside formatted numbers like `1,250`.
                if let Some(&(_, next_ch)) = iter.peek() {
                    let prev_digit = idx > 0 && bytes[idx - 1].is_ascii_digit();
                    if prev_digit && next_ch.is_ascii_digit() {
                        continue;
                    }
                    if next_ch.is_whitespace() || is_cjk_ideograph(next_ch) {
                        return Some((next_idx, false));
                    }
                }
            }
            '.' => {
                // Require at least one following char to distinguish sentence end from
                // decimals (`3.14`), versions (`v0.4.2`), URLs (`github.com`), file extensions
                // (`lib.rs`), ellipsis (`...`), or abbreviations (`e.g.`).
                if let Some(&(_, next_ch)) = iter.peek() {
                    if next_ch == '.' || next_ch.is_ascii_alphanumeric() || next_ch == '/' {
                        continue;
                    }
                    if is_decimal_or_version_dot(buf, idx) || is_common_abbreviation(buf, idx) {
                        continue;
                    }
                    if matches!(next_ch, '"' | '\'' | ')' | ']' | '”' | '’') {
                        continue;
                    }
                    if next_ch.is_whitespace() || is_cjk_ideograph(next_ch) {
                        return Some((next_idx, true));
                    }
                }
            }
            _ => {}
        }

        if char_count >= max_clause_chars
            && (ch.is_whitespace() || is_cjk_ideograph(ch))
            && iter.peek().is_some()
        {
            return Some((next_idx, false));
        }
    }

    None
}

fn is_decimal_or_version_dot(buf: &str, dot_idx: usize) -> bool {
    let before = &buf[..dot_idx];
    let after = &buf[dot_idx + 1..];
    let prev_digit = before.chars().last().is_some_and(|c| c.is_ascii_digit());
    let next_digit = after.chars().next().is_some_and(|c| c.is_ascii_digit());
    prev_digit && next_digit
}

fn is_common_abbreviation(buf: &str, dot_idx: usize) -> bool {
    let before = &buf[..dot_idx];
    let token = before
        .rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '[' | '"' | '\''))
        .next()
        .unwrap_or("");
    let lower = token.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "mr" | "mrs" | "ms" | "dr" | "prof" | "sr" | "jr" | "vs" | "etc" | "e.g" | "i.e" | "fig"
    )
}

/// Strip Markdown syntax, fenced code blocks, raw URLs, file paths, commit SHAs,
/// and non-speech markup so TTS speaks clean natural prose while the HUD renders
/// full rich Markdown.
#[must_use]
pub fn sanitize_for_speech(input: &str) -> String {
    sanitize_for_speech_inner(input, true)
}

fn sanitize_for_speech_inner(input: &str, strip_fences: bool) -> String {
    // 1. Remove fenced code blocks (``` ... ``` and ~~~ ... ~~~) cleanly when requested.
    let without_fences = if strip_fences {
        strip_fenced_code_blocks(input)
    } else {
        input.to_string()
    };

    // 2. Process line-by-line to strip headings, blockquotes, horizontal rules, and list markers.
    let mut cleaned_lines = Vec::new();
    for raw_line in without_fences.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        // Skip Markdown horizontal rules and table separator rows (`| --- | --- |`).
        if is_markdown_rule_or_table_sep(trimmed) {
            continue;
        }
        let mut line = trimmed;
        // Strip blockquote prefixes (`> > text`).
        while let Some(rest) = line.strip_prefix('>') {
            line = rest.trim_start();
        }
        // Strip ATX heading prefixes (`### Heading`).
        let hash_count = line.chars().take_while(|&c| c == '#').count();
        if (1..=6).contains(&hash_count) {
            let after_hashes = &line[hash_count..];
            if after_hashes.is_empty() || after_hashes.starts_with(char::is_whitespace) {
                line = after_hashes.trim_start();
            }
        }
        // Strip unordered list bullets (`- `, `* `, `+ `, `• `).
        if let Some(rest) = strip_list_bullet(line) {
            line = rest;
        }
        // Strip checkbox markers (`[ ] `, `[x] `, `[X] `).
        if let Some(rest) = line
            .strip_prefix("[ ] ")
            .or_else(|| line.strip_prefix("[x] "))
            .or_else(|| line.strip_prefix("[X] "))
        {
            line = rest.trim_start();
        }
        // Strip Markdown table pipe framing.
        let line_owned = if line.starts_with('|') && line.ends_with('|') {
            line.trim_matches('|')
                .split('|')
                .map(str::trim)
                .filter(|c| !c.is_empty())
                .collect::<Vec<_>>()
                .join(", ")
        } else {
            line.to_string()
        };

        let inline_cleaned = strip_inline_markdown_and_artifacts(&line_owned);
        if !inline_cleaned.is_empty() {
            cleaned_lines.push(inline_cleaned);
        }
    }

    collapse_whitespace(&cleaned_lines.join(" "))
}

fn strip_fenced_code_blocks(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut in_fence = false;
    let mut fence_char = '`';
    let mut fence_len = 3usize;

    for line in input.lines() {
        let trimmed = line.trim_start_matches(' ');
        let leading_spaces = line.len() - trimmed.len();
        if leading_spaces <= 3
            && let Some(first) = trimmed.chars().next()
            && (first == '`' || first == '~')
        {
            let run = trimmed.chars().take_while(|&c| c == first).count();
            if run >= 3 {
                if in_fence {
                    if first == fence_char && run >= fence_len && trimmed[run..].trim().is_empty() {
                        in_fence = false;
                        continue;
                    }
                } else if !(first == '`' && trimmed[run..].contains('`')) {
                    in_fence = true;
                    fence_char = first;
                    fence_len = run;
                    continue;
                }
            }
        }
        if !in_fence {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn is_markdown_rule_or_table_sep(trimmed: &str) -> bool {
    let no_spaces: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
    if no_spaces.len() >= 3
        && (no_spaces.chars().all(|c| c == '-')
            || no_spaces.chars().all(|c| c == '*')
            || no_spaces.chars().all(|c| c == '_'))
    {
        return true;
    }
    if no_spaces.contains('|')
        && no_spaces
            .chars()
            .all(|c| matches!(c, '|' | '-' | ':' | '='))
    {
        return true;
    }
    false
}

fn strip_list_bullet(line: &str) -> Option<&str> {
    for prefix in ["- ", "* ", "+ ", "• "] {
        if let Some(rest) = line.strip_prefix(prefix) {
            return Some(rest.trim_start());
        }
    }
    None
}

fn strip_inline_markdown_and_artifacts(line: &str) -> String {
    // 1. Replace Markdown images `![alt](url)` with nothing and links `[label](url)` with `label`.
    let links_stripped = strip_markdown_links(line);
    // 2. Strip simple HTML tags (`<br>`, `<span>`, `</span>`).
    let html_stripped = strip_html_tags(&links_stripped);
    // 3. Process inline code spans `` `...` ``: drop paths/URLs/SHAs/commands, keep short readable words.
    let code_cleaned = process_inline_code(&html_stripped);
    // 4. Strip outer emphasis / strikethrough markers (`**`, `__`, `~~`, `*`, and outer `_`)
    //    while preserving internal `word_word` underscores so technical tokens such as
    //    `DESKTOP_COPILOT_CONTROL_SOCK` or `--cli_flag` remain intact for step 5.
    let emph_stripped = strip_outer_emphasis_markers(&code_cleaned);
    // 5. Filter out raw URLs, file paths, commit SHAs, and technical IDs token-by-token.
    let filtered = filter_non_spoken_tokens(&emph_stripped);
    // 6. Turn any remaining internal underscores in spoken identifiers into spaces (`foo_bar` -> `foo bar`).
    replace_internal_underscores(&filtered)
}

fn strip_markdown_links(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let is_image = chars[i] == '!' && i + 1 < chars.len() && chars[i + 1] == '[';
        let is_link = chars[i] == '[';
        if is_image || is_link {
            let label_start = if is_image { i + 2 } else { i + 1 };
            if let Some(close_bracket) = find_matching_char(&chars, label_start, ']')
                && close_bracket + 1 < chars.len()
                && chars[close_bracket + 1] == '('
                && let Some(close_paren) = find_matching_char(&chars, close_bracket + 2, ')')
            {
                if !is_image {
                    let label: String = chars[label_start..close_bracket].iter().collect();
                    let label_trimmed = label.trim();
                    // If the link label itself is a raw URL or file path, drop it too.
                    if !is_url_token(label_trimmed) && !is_file_path_token(label_trimmed) {
                        out.push_str(label_trimmed);
                    }
                }
                i = close_paren + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn find_matching_char(chars: &[char], start: usize, target: char) -> Option<usize> {
    (start..chars.len()).find(|&idx| chars[idx] == target)
}

fn strip_html_tags(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '<'
            && i + 1 < chars.len()
            && (chars[i + 1].is_ascii_alphabetic() || chars[i + 1] == '/')
            && let Some(close) = find_matching_char(&chars, i + 1, '>')
            && close - i <= 64
        {
            i = close + 1;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn process_inline_code(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i] == '`' {
            let tick_len = chars[i..].iter().take_while(|&&c| c == '`').count();
            let content_start = i + tick_len;
            // Find matching run of `tick_len` backticks.
            let mut j = content_start;
            let mut found = None;
            while j < chars.len() {
                if chars[j] == '`' {
                    let run = chars[j..].iter().take_while(|&&c| c == '`').count();
                    if run == tick_len {
                        found = Some(j);
                        break;
                    }
                    j += run;
                } else {
                    j += 1;
                }
            }
            if let Some(end) = found {
                let inner: String = chars[content_start..end].iter().collect();
                let trimmed = inner.trim();
                if should_speak_inline_code(trimmed) {
                    out.push_str(trimmed);
                }
                i = end + tick_len;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn should_speak_inline_code(inner: &str) -> bool {
    if inner.is_empty() || inner.len() > 48 {
        return false;
    }
    if is_url_token(inner)
        || is_file_path_token(inner)
        || is_commit_sha_token(inner)
        || is_technical_id_token(inner)
    {
        return false;
    }
    // Drop shell pipelines, flags-heavy commands, or JSON/symbol blobs.
    if inner.contains("--")
        || inner.contains("&&")
        || inner.contains("||")
        || inner.contains("::")
        || inner.contains('{')
        || inner.contains('}')
        || inner.contains('/')
        || inner.contains('\\')
    {
        return false;
    }
    true
}

fn strip_outer_emphasis_markers(input: &str) -> String {
    // Strip `**`, `__`, `~~`, `*`, and non-internal `_` emphasis delimiters while
    // preserving internal `word_word` underscores until after token filtering.
    let s = input.replace("**", "").replace("__", "").replace("~~", "");
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::with_capacity(s.len());
    for (idx, &ch) in chars.iter().enumerate() {
        if ch == '*' {
            continue;
        }
        if ch == '_' {
            let prev_word = idx > 0 && chars[idx - 1].is_alphanumeric();
            let next_word = idx + 1 < chars.len() && chars[idx + 1].is_alphanumeric();
            if prev_word && next_word {
                out.push('_');
            }
            continue;
        }
        out.push(ch);
    }
    out
}

fn replace_internal_underscores(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    for (idx, &ch) in chars.iter().enumerate() {
        if ch == '_' {
            let prev_word = idx > 0 && chars[idx - 1].is_alphanumeric();
            let next_word = idx + 1 < chars.len() && chars[idx + 1].is_alphanumeric();
            if prev_word && next_word {
                out.push(' ');
            }
            continue;
        }
        out.push(ch);
    }
    out
}

fn filter_non_spoken_tokens(input: &str) -> String {
    let mut kept = Vec::new();
    for raw_tok in input.split_whitespace() {
        let (leading, core, trailing) = split_token_punctuation(raw_tok);
        if core.is_empty() {
            if !raw_tok.chars().all(|c| matches!(c, '(' | ')' | '[' | ']')) {
                kept.push(raw_tok.to_string());
            }
            continue;
        }
        if is_url_token(core)
            || is_file_path_token(core)
            || is_commit_sha_token(core)
            || is_technical_id_token(core)
        {
            // Preserve sentence-ending punctuation if attached to a dropped URL/path/SHA.
            let end_punct: String = trailing
                .chars()
                .filter(|c| {
                    matches!(
                        c,
                        '.' | '!' | '?' | ',' | ';' | '。' | '！' | '？' | '，' | '；'
                    )
                })
                .collect();
            if !end_punct.is_empty()
                && let Some(last) = kept.last_mut()
            {
                last.push_str(&end_punct);
            }
            let _ = leading;
            continue;
        }
        kept.push(raw_tok.to_string());
    }
    kept.join(" ")
}

fn split_token_punctuation(tok: &str) -> (&str, &str, &str) {
    let start = tok
        .find(|c: char| {
            !matches!(
                c,
                '(' | '[' | '{' | '"' | '\'' | '<' | '“' | '‘' | '（' | '【'
            )
        })
        .unwrap_or(tok.len());
    let rest = &tok[start..];
    let end = rest
        .rfind(|c: char| {
            !matches!(
                c,
                ')' | ']'
                    | '}'
                    | '"'
                    | '\''
                    | '>'
                    | '.'
                    | ','
                    | ';'
                    | ':'
                    | '!'
                    | '?'
                    | '”'
                    | '’'
                    | '）'
                    | '】'
                    | '。'
                    | '，'
                    | '；'
                    | '：'
                    | '！'
                    | '？'
            )
        })
        .map_or(0, |idx| {
            let ch = rest[idx..].chars().next().unwrap_or(' ');
            idx + ch.len_utf8()
        });
    (&tok[..start], &rest[..end], &rest[end..])
}

/// True if `tok` looks like a URL (`http://`, `https://`, `file://`, `www.`).
#[must_use]
pub fn is_url_token(tok: &str) -> bool {
    let lower = tok.to_ascii_lowercase();
    lower.starts_with("http://")
        || lower.starts_with("https://")
        || lower.starts_with("file://")
        || lower.starts_with("ftp://")
        || lower.starts_with("www.")
        || lower.contains("://")
}

/// True if `tok` looks like a Unix/macOS/Windows filesystem path or `file.rs:42` code reference.
#[must_use]
pub fn is_file_path_token(tok: &str) -> bool {
    if tok.starts_with("~/")
        || tok.starts_with("./")
        || tok.starts_with("../")
        || (tok.starts_with('/') && tok.len() > 2 && tok[1..].contains('/'))
        || (tok.len() > 3
            && tok.as_bytes()[0].is_ascii_alphabetic()
            && tok.as_bytes()[1] == b':'
            && tok.as_bytes()[2] == b'\\')
    {
        return true;
    }
    // Repo-relative paths with at least one slash and a code/config filename (`crates/desktop/src/main.rs:42`).
    if tok.contains('/') && !tok.contains(' ') {
        let segments: Vec<&str> = tok.split('/').filter(|s| !s.is_empty()).collect();
        if segments.len() >= 2 {
            // Avoid stripping ordinary prose slashes like `Speak/Mute` or `English/Chinese`.
            let looks_like_path = segments.len() >= 3
                || segments.last().is_some_and(|last| {
                    let base = last.split(':').next().unwrap_or(last);
                    base.contains('.')
                })
                || segments.first().is_some_and(|first| {
                    first.starts_with('.')
                        || *first == "crates"
                        || *first == "src"
                        || *first == "docs"
                        || *first == "packaging"
                });
            if looks_like_path {
                return true;
            }
        }
    }
    // Single filename with code extension and optional `:line` (`copilot.rs:42`, `Cargo.toml`).
    let base = tok.split(':').next().unwrap_or(tok);
    if let Some((_, ext)) = base.rsplit_once('.')
        && !base.starts_with('.')
        && base
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
        && matches!(
            ext.to_ascii_lowercase().as_str(),
            "rs" | "py"
                | "ts"
                | "tsx"
                | "js"
                | "jsx"
                | "toml"
                | "json"
                | "yaml"
                | "yml"
                | "sh"
                | "md"
                | "lock"
                | "plist"
                | "tmpl"
                | "wav"
                | "onnx"
                | "db"
                | "jsonl"
                | "sock"
        )
    {
        return true;
    }
    false
}

/// True if `tok` looks like a git commit SHA (7..=40 lowercase/uppercase hex chars
/// containing at least one digit and one hex letter `a..=f`, or length == 40 pure hex).
#[must_use]
pub fn is_commit_sha_token(tok: &str) -> bool {
    let core = tok.strip_prefix('#').unwrap_or(tok);
    let len = core.len();
    if !(7..=40).contains(&len) || !core.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    let has_digit = core.bytes().any(|b| b.is_ascii_digit());
    let has_hex_alpha = core.bytes().any(|b| matches!(b, b'a'..=b'f' | b'A'..=b'F'));
    (has_digit && has_hex_alpha) || len == 40
}

/// True if `tok` looks like an unpronounceable technical identifier that should
/// not be read aloud (T3 thread/agent IDs, UUIDs, AX refs, board task IDs,
/// `--cli-flags`, or `ALL_CAPS_ENV_VARS`).
#[must_use]
pub fn is_technical_id_token(tok: &str) -> bool {
    if tok.is_empty() {
        return false;
    }
    let lower = tok.to_ascii_lowercase();
    // T3 thread/agent IDs (`t3:6b54`, `t3:mcp:...`, `thread:subagent:...`, `thread-abc123`).
    // Require a digit after `thread-` so common English terms like `thread-safe` or
    // `thread-local` are preserved in speech.
    if lower.starts_with("t3:")
        || lower.starts_with("thread:")
        || lower
            .strip_prefix("thread-")
            .is_some_and(|rest| !rest.is_empty() && rest.bytes().any(|b| b.is_ascii_digit()))
    {
        return true;
    }
    // AX element refs (`@e12`) and window tags (`w=4210`).
    if let Some(rest) = lower.strip_prefix("@e")
        && !rest.is_empty()
        && rest.bytes().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    if let Some(rest) = lower.strip_prefix("w=")
        && !rest.is_empty()
        && rest.bytes().all(|b| b.is_ascii_digit())
    {
        return true;
    }
    // CLI flags (`--max-width`, `--restart`).
    if let Some(rest) = tok.strip_prefix("--")
        && !rest.is_empty()
        && rest
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return true;
    }
    // Standard 36-char UUID (`8-4-4-4-12` hex).
    if is_uuid_token(tok) {
        return true;
    }
    // Multi-segment lowercase board/project task IDs (`agent-desktop-89`, `kb-rag-107`).
    if is_board_task_id_token(tok) {
        return true;
    }
    // Screaming-snake-case environment variables (`DESKTOP_COPILOT_CONTROL_SOCK`).
    if tok.len() >= 6
        && tok.contains('_')
        && tok.bytes().any(|b| b.is_ascii_uppercase())
        && tok
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
    {
        return true;
    }
    false
}

fn is_uuid_token(tok: &str) -> bool {
    let b = tok.as_bytes();
    if b.len() != 36 {
        return false;
    }
    b[8] == b'-'
        && b[13] == b'-'
        && b[18] == b'-'
        && b[23] == b'-'
        && b.iter()
            .enumerate()
            .all(|(i, &ch)| matches!(i, 8 | 13 | 18 | 23) || ch.is_ascii_hexdigit())
}

fn is_board_task_id_token(tok: &str) -> bool {
    let parts: Vec<&str> = tok.split('-').collect();
    if parts.len() < 3 {
        return false;
    }
    let Some(last) = parts.last() else {
        return false;
    };
    if last.is_empty() || !last.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    parts[..parts.len() - 1].iter().all(|seg| {
        seg.len() >= 2
            && seg
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
            && seg.bytes().any(|b| b.is_ascii_lowercase())
    })
}

fn has_speakable_content(text: &str) -> bool {
    text.chars()
        .any(|c| c.is_alphanumeric() || is_cjk_ideograph(c))
}

fn collapse_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = false;
    for ch in text.trim().chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Language-aware digit, version, percentage, and unit normalization
// ---------------------------------------------------------------------------

/// Normalize numbers, versions (`v0.4.2`), decimals (`3.14`), percentages (`53%`),
/// and common numeric units into natural spoken words for `language`.
///
/// Examples:
/// - `("PR 53 is ready", ClauseLanguage::En)` -> `"PR fifty three is ready"`
/// - `("第53个任务已完成", ClauseLanguage::Zh)` -> `"第五十三个任务已完成"`
/// - `("Upgraded to v0.4.2 (98.5%)", ClauseLanguage::En)` -> `"Upgraded to version zero point four point two (ninety eight point five percent)"`
/// - `("已升级到 v0.4.2，完成度 98.5%", ClauseLanguage::Zh)` -> `"已升级到 版本零点四点二，完成度 百分之九十八点五"`
#[must_use]
pub fn normalize_spoken_text(input: &str, language: ClauseLanguage) -> String {
    let chars: Vec<char> = input.chars().collect();
    let len = chars.len();
    let mut out = String::with_capacity(input.len() + 32);
    let mut i = 0usize;

    while i < len {
        // 1. Version strings: `v0.4.2` or `V1.2.10` when bounded cleanly on the left.
        if (chars[i] == 'v' || chars[i] == 'V')
            && i + 1 < len
            && chars[i + 1].is_ascii_digit()
            && (i == 0 || !chars[i - 1].is_ascii_alphanumeric())
        {
            let mut j = i + 1;
            let mut dot_count = 0usize;
            while j < len && (chars[j].is_ascii_digit() || chars[j] == '.') {
                if chars[j] == '.' {
                    if j + 1 < len && chars[j + 1].is_ascii_digit() {
                        dot_count += 1;
                    } else {
                        break;
                    }
                }
                j += 1;
            }
            if dot_count >= 1 {
                let ver_digits: String = chars[i + 1..j].iter().collect();
                let spoken = speak_version(&ver_digits, language);
                push_spoken_segment(&mut out, &spoken, language);
                i = j;
                continue;
            }
        }

        // 2. Signed or unsigned number (with optional thousands commas, decimal part, `%`, or unit).
        let is_negative = chars[i] == '-'
            && i + 1 < len
            && chars[i + 1].is_ascii_digit()
            && (i == 0 || !chars[i - 1].is_ascii_alphanumeric());

        if chars[i].is_ascii_digit() || is_negative {
            let num_start = i;
            if is_negative {
                i += 1;
            }
            let int_start = i;
            while i < len {
                let is_thousands_comma = chars[i] == ','
                    && i + 3 < len
                    && chars[i + 1].is_ascii_digit()
                    && chars[i + 2].is_ascii_digit()
                    && chars[i + 3].is_ascii_digit()
                    && (i + 4 >= len || !chars[i + 4].is_ascii_digit());
                if chars[i].is_ascii_digit() || is_thousands_comma {
                    i += 1;
                } else {
                    break;
                }
            }
            let int_raw: String = chars[int_start..i]
                .iter()
                .filter(|c| c.is_ascii_digit())
                .collect();

            // Check multi-dot version without leading `v` (e.g. `0.4.2`).
            let mut multi_dot_end = i;
            let mut dots = 0usize;
            while multi_dot_end + 1 < len
                && chars[multi_dot_end] == '.'
                && chars[multi_dot_end + 1].is_ascii_digit()
            {
                dots += 1;
                multi_dot_end += 1;
                while multi_dot_end < len && chars[multi_dot_end].is_ascii_digit() {
                    multi_dot_end += 1;
                }
            }

            if !is_negative && dots >= 2 {
                let ver_raw: String = chars[num_start..multi_dot_end].iter().collect();
                let spoken = speak_dotted_digits(&ver_raw, language);
                push_spoken_segment(&mut out, &spoken, language);
                i = multi_dot_end;
                continue;
            }

            // Optional single decimal part (e.g. `3.14`).
            let frac_raw = if dots == 1 {
                let frac_start = i + 1;
                i = multi_dot_end;
                Some(chars[frac_start..i].iter().collect::<String>())
            } else {
                None
            };

            // Optional `%` suffix.
            let is_percent = i < len && chars[i] == '%';
            if is_percent {
                i += 1;
            }

            // Optional attached unit (`ms`, `MB`, `GB`, `KB`, `kHz`, `Hz`, `-bit`).
            let (unit_spoken, consumed_unit) = if !is_percent {
                match_attached_unit(&chars[i..], language)
            } else {
                (None, 0)
            };
            i += consumed_unit;

            let spoken = speak_number_expression(
                is_negative,
                &int_raw,
                frac_raw.as_deref(),
                is_percent,
                unit_spoken,
                language,
            );
            push_spoken_segment(&mut out, &spoken, language);
            // Insert space before a following ASCII letter in English if we consumed a number
            // directly adjacent to text.
            if language == ClauseLanguage::En
                && i < len
                && chars[i].is_ascii_alphabetic()
                && !out.ends_with(' ')
            {
                out.push(' ');
            }
            continue;
        }

        out.push(chars[i]);
        i += 1;
    }

    collapse_whitespace(&out)
}

fn push_spoken_segment(out: &mut String, segment: &str, language: ClauseLanguage) {
    if language == ClauseLanguage::En
        && let Some(prev) = out.chars().last()
        && prev.is_ascii_alphanumeric()
    {
        out.push(' ');
    }
    out.push_str(segment);
}

fn match_attached_unit(rest: &[char], language: ClauseLanguage) -> (Option<&'static str>, usize) {
    let units: &[(&str, &str, &str)] = &[
        ("-bit", "bit", "比特"),
        ("kHz", "kilohertz", "千赫兹"),
        ("MHz", "megahertz", "兆赫兹"),
        ("GHz", "gigahertz", "吉赫兹"),
        ("Hz", "hertz", "赫兹"),
        ("ms", "milliseconds", "毫秒"),
        ("GB", "gigabytes", "吉字节"),
        ("MB", "megabytes", "兆字节"),
        ("KB", "kilobytes", "千字节"),
        ("kB", "kilobytes", "千字节"),
    ];
    for &(lit, en, zh) in units {
        let lit_chars: Vec<char> = lit.chars().collect();
        if rest.len() >= lit_chars.len()
            && rest[..lit_chars.len()] == lit_chars[..]
            && (rest.len() == lit_chars.len() || !rest[lit_chars.len()].is_ascii_alphanumeric())
        {
            let spoken = match language {
                ClauseLanguage::En => en,
                ClauseLanguage::Zh => zh,
            };
            return (Some(spoken), lit_chars.len());
        }
    }
    (None, 0)
}

fn speak_version(ver_digits: &str, language: ClauseLanguage) -> String {
    let body = speak_dotted_digits(ver_digits, language);
    match language {
        ClauseLanguage::En => format!("version {body}"),
        ClauseLanguage::Zh => format!("版本{body}"),
    }
}

fn speak_dotted_digits(ver_digits: &str, language: ClauseLanguage) -> String {
    let sep = match language {
        ClauseLanguage::En => " point ",
        ClauseLanguage::Zh => "点",
    };
    ver_digits
        .split('.')
        .map(|part| speak_integer_str(part, language))
        .collect::<Vec<_>>()
        .join(sep)
}

fn speak_number_expression(
    is_negative: bool,
    int_raw: &str,
    frac_raw: Option<&str>,
    is_percent: bool,
    unit_spoken: Option<&str>,
    language: ClauseLanguage,
) -> String {
    let mut core = String::new();
    if is_negative {
        match language {
            ClauseLanguage::En => core.push_str("minus "),
            ClauseLanguage::Zh => core.push('负'),
        }
    }
    core.push_str(&speak_integer_str(int_raw, language));
    if let Some(frac) = frac_raw {
        match language {
            ClauseLanguage::En => {
                core.push_str(" point ");
                core.push_str(&speak_digits_individually_en(frac));
            }
            ClauseLanguage::Zh => {
                core.push('点');
                core.push_str(&speak_digits_individually_zh(frac));
            }
        }
    }
    if is_percent {
        return match language {
            ClauseLanguage::En => format!("{core} percent"),
            ClauseLanguage::Zh => format!("百分之{core}"),
        };
    }
    if let Some(unit) = unit_spoken {
        return match language {
            ClauseLanguage::En => format!("{core} {unit}"),
            ClauseLanguage::Zh => format!("{core}{unit}"),
        };
    }
    core
}

fn speak_integer_str(digits: &str, language: ClauseLanguage) -> String {
    // Leading zeros (e.g. `007`) or huge strings (> 12 digits): read digit-by-digit.
    if digits.len() > 12 || (digits.len() > 1 && digits.starts_with('0')) {
        return match language {
            ClauseLanguage::En => speak_digits_individually_en(digits),
            ClauseLanguage::Zh => speak_digits_individually_zh(digits),
        };
    }
    let Ok(n) = digits.parse::<u64>() else {
        return digits.to_string();
    };
    match language {
        ClauseLanguage::En => number_to_english(n),
        ClauseLanguage::Zh => number_to_chinese(n),
    }
}

fn speak_digits_individually_en(digits: &str) -> String {
    const WORDS: [&str; 10] = [
        "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    ];
    digits
        .bytes()
        .filter(|b| b.is_ascii_digit())
        .map(|b| WORDS[(b - b'0') as usize])
        .collect::<Vec<_>>()
        .join(" ")
}

fn speak_digits_individually_zh(digits: &str) -> String {
    const WORDS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];
    digits
        .bytes()
        .filter(|b| b.is_ascii_digit())
        .map(|b| WORDS[(b - b'0') as usize])
        .collect()
}

/// Convert a non-negative integer (`0..=999_999_999_999`) to natural spoken English
/// without hyphens (e.g. `53` -> `"fifty three"`).
#[must_use]
pub fn number_to_english(n: u64) -> String {
    const ONES: [&str; 20] = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
    ];
    const TENS: [&str; 10] = [
        "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
    ];

    fn under_1000(v: u64) -> String {
        let mut parts = Vec::new();
        let hundreds = v / 100;
        let rem = v % 100;
        if hundreds > 0 {
            parts.push(format!("{} hundred", ONES[hundreds as usize]));
        }
        if rem > 0 {
            if rem < 20 {
                parts.push(ONES[rem as usize].to_string());
            } else {
                let t = rem / 10;
                let o = rem % 10;
                if o == 0 {
                    parts.push(TENS[t as usize].to_string());
                } else {
                    parts.push(format!("{} {}", TENS[t as usize], ONES[o as usize]));
                }
            }
        }
        parts.join(" ")
    }

    if n == 0 {
        return "zero".to_string();
    }

    let scales = [
        (1_000_000_000u64, "billion"),
        (1_000_000u64, "million"),
        (1_000u64, "thousand"),
    ];
    let mut rem = n;
    let mut parts = Vec::new();
    for (div, label) in scales {
        if rem >= div {
            let chunk = rem / div;
            rem %= div;
            parts.push(format!("{} {label}", under_1000(chunk)));
        }
    }
    if rem > 0 {
        parts.push(under_1000(rem));
    }
    parts.join(" ")
}

/// Convert a non-negative integer (`0..=999_999_999_999`) to natural spoken Simplified Chinese
/// (e.g. `53` -> `"五十三"`, `15` -> `"十五"`, `105` -> `"一百零五"`).
#[must_use]
pub fn number_to_chinese(n: u64) -> String {
    const DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

    fn section_under_10000(v: u64, omit_leading_one_for_ten: bool) -> String {
        let units = [(1000u64, '千'), (100u64, '百'), (10u64, '十'), (1u64, '\0')];
        let mut out = String::new();
        let mut need_zero = false;
        let mut started = false;

        for (div, unit) in units {
            let d = (v / div) % 10;
            if d == 0 {
                if started {
                    need_zero = true;
                }
            } else {
                if need_zero {
                    out.push('零');
                    need_zero = false;
                }
                if !(omit_leading_one_for_ten && div == 10 && d == 1 && !started) {
                    out.push(DIGITS[d as usize]);
                }
                if unit != '\0' {
                    out.push(unit);
                }
                started = true;
            }
        }
        out
    }

    if n == 0 {
        return "零".to_string();
    }

    let yi = n / 100_000_000;
    let wan = (n / 10_000) % 10_000;
    let rem = n % 10_000;

    let mut out = String::new();
    if yi > 0 {
        out.push_str(&section_under_10000(yi, true));
        out.push('亿');
    }
    if wan > 0 {
        if yi > 0 && wan < 1_000 {
            out.push('零');
        }
        out.push_str(&section_under_10000(wan, yi == 0));
        out.push('万');
    }
    if rem > 0 {
        if (yi > 0 || wan > 0) && rem < 1_000 {
            out.push('零');
        }
        out.push_str(&section_under_10000(rem, yi == 0 && wan == 0));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn digit_normalization_english_and_chinese() {
        assert_eq!(number_to_english(0), "zero");
        assert_eq!(number_to_english(53), "fifty three");
        assert_eq!(number_to_english(105), "one hundred five");
        assert_eq!(number_to_english(2026), "two thousand twenty six");

        assert_eq!(number_to_chinese(0), "零");
        assert_eq!(number_to_chinese(10), "十");
        assert_eq!(number_to_chinese(15), "十五");
        assert_eq!(number_to_chinese(53), "五十三");
        assert_eq!(number_to_chinese(105), "一百零五");
        assert_eq!(number_to_chinese(10_005), "一万零五");

        assert_eq!(
            normalize_spoken_text("Task 53 is done.", ClauseLanguage::En),
            "Task fifty three is done."
        );
        assert_eq!(
            normalize_spoken_text("任务 53 已完成。", ClauseLanguage::Zh),
            "任务 五十三 已完成。"
        );
        assert_eq!(
            normalize_spoken_text("Released v0.4.2 at 98.5% coverage.", ClauseLanguage::En),
            "Released version zero point four point two at ninety eight point five percent coverage."
        );
        assert_eq!(
            normalize_spoken_text("已发布 v0.4.2，通过率 98.5%。", ClauseLanguage::Zh),
            "已发布 版本零点四点二，通过率 百分之九十八点五。"
        );
        assert_eq!(
            normalize_spoken_text("Latency is 20ms with 4-bit weights.", ClauseLanguage::En),
            "Latency is twenty milliseconds with four bit weights."
        );
        assert_eq!(
            normalize_spoken_text("延迟 20ms，内存 500MB。", ClauseLanguage::Zh),
            "延迟 二十毫秒，内存 五百兆字节。"
        );
    }

    #[test]
    fn sanitizer_strips_markdown_code_urls_paths_and_shas() {
        let input = "\
## Summary

Updated **Copilot HUD** in `crates/desktop-macos/src/hud.rs:42` and pushed commit `a1b2c3d4e5`.
See [the docs](https://example.com/guide) or https://github.com/syz51/agent-desktop/pull/75.
Also checked `/Users/alice/.config/agent-desktop/copilot.toml` and `~/Developer/demo/main.rs`.

```rust
fn secret_code() {
    println!(\"do not read aloud\");
}
```

- All 53 tests pass!
";
        let sanitized = sanitize_for_speech(input);
        assert!(sanitized.contains("Summary"));
        assert!(sanitized.contains("Updated Copilot HUD"));
        assert!(sanitized.contains("the docs"));
        assert!(sanitized.contains("All 53 tests pass!"));
        assert!(!sanitized.contains("secret_code"));
        assert!(!sanitized.contains("do not read aloud"));
        assert!(!sanitized.contains("https://"));
        assert!(!sanitized.contains("hud.rs"));
        assert!(!sanitized.contains("a1b2c3d4e5"));
        assert!(!sanitized.contains("/Users/alice"));
        assert!(!sanitized.contains("~/Developer"));
        assert!(!sanitized.contains("**"));
        assert!(!sanitized.contains("##"));
    }

    #[test]
    fn sanitizer_strips_technical_ids_uuids_flags_and_env_vars() {
        assert!(is_technical_id_token("t3:6b54"));
        assert!(is_technical_id_token("thread:subagent:abc"));
        assert!(is_technical_id_token("thread-abc123"));
        assert!(is_technical_id_token(
            "550e8400-e29b-41d4-a716-446655440000"
        ));
        assert!(is_technical_id_token("agent-desktop-89"));
        assert!(is_technical_id_token("@e12"));
        assert!(is_technical_id_token("--max-width"));
        assert!(is_technical_id_token("--cli_flag"));
        assert!(is_technical_id_token("DESKTOP_COPILOT_CONTROL_SOCK"));
        assert!(!is_technical_id_token("thread-safe"));
        assert!(!is_technical_id_token("thread-local"));
        assert!(!is_technical_id_token("4-bit"));
        assert!(!is_technical_id_token("PR-53"));
        assert!(!is_technical_id_token("v0.4.2"));

        let out = sanitize_for_speech(
            "Finished task agent-desktop-89 on t3:6b54 (550e8400-e29b-41d4-a716-446655440000) with --max-width, --cli_flag, and DESKTOP_COPILOT_CONTROL_SOCK. The cache is thread-safe and thread-local.",
        );
        assert!(out.contains("Finished task"));
        assert!(out.contains("thread-safe"));
        assert!(out.contains("thread-local"));
        assert!(!out.contains("agent-desktop-89"));
        assert!(!out.contains("t3:6b54"));
        assert!(!out.contains("550e8400"));
        assert!(!out.contains("--max-width"));
        assert!(!out.contains("cli"));
        assert!(!out.contains("DESKTOP"));
        assert!(!out.contains("COPILOT"));
        assert!(!out.contains("CONTROL"));
        assert!(!out.contains("SOCK"));
    }

    #[test]
    fn clause_splitter_streams_and_coalesces_tiny_fragments() {
        let mut splitter = ClauseSplitter::new(ClauseSplitConfig {
            min_clause_chars: 12,
            max_clause_chars: 220,
            normalize_digits: true,
        });

        // Tiny fragment "Hi!" (< 12 chars) coalesces with the next clause.
        let mut clauses = Vec::new();
        clauses.extend(splitter.push_delta("Hi! "));
        assert!(clauses.is_empty(), "tiny fragment should coalesce");

        clauses.extend(splitter.push_delta("Task 53 finished cleanly. "));
        assert_eq!(clauses.len(), 1);
        assert_eq!(clauses[0].language, ClauseLanguage::En);
        assert_eq!(clauses[0].text, "Hi! Task fifty three finished cleanly.");

        // Chinese clause flushes on `。` immediately while streaming.
        let zh_clauses = splitter.push_delta("这是第53个测试，已经全部通过。接下来开始部署");
        assert!(!zh_clauses.is_empty());
        assert_eq!(zh_clauses[0].language, ClauseLanguage::Zh);
        assert!(zh_clauses[0].text.contains("五十三"));

        // Code block streamed across deltas is completely suppressed.
        let code_clauses =
            splitter.push_delta("\n```python\nprint('ignore me')\n```\nDone with v0.4.2");
        let tail = splitter.finish();
        let all_rest: Vec<String> = code_clauses
            .into_iter()
            .chain(tail)
            .map(|c| c.text)
            .collect();
        let joined = all_rest.join(" ");
        assert!(!joined.contains("ignore me"));
        assert!(joined.contains("zero point four point two") || joined.contains("零点四点二"));
    }

    #[test]
    fn clause_splitter_ignores_mid_line_fence_markers_and_keeps_indented_fences() {
        let mut splitter = ClauseSplitter::new(ClauseSplitConfig {
            min_clause_chars: 8,
            max_clause_chars: 220,
            normalize_digits: false,
        });

        // Mid-line triple tildes or backticks after prose (including right after a clause
        // boundary on the same line) must NOT enter fenced-code mode and silently swallow
        // the remainder of the clause or reply.
        let mut clauses = Vec::new();
        clauses.extend(splitter.push_delta("Use ~~~ here\n"));
        clauses.extend(splitter.push_delta("Done! ~~~ Keep talking after punctuation.\n"));
        clauses.extend(splitter.push_delta("Step one, ```note still speaks.\n"));
        clauses.extend(splitter.push_delta("Next sentence must still be spoken.\n"));
        clauses.extend(splitter.push_delta("  ```rust\nfn hidden() {}\n  ```\n"));
        clauses.extend(splitter.push_delta("Final sentence speaks after indented fence."));
        clauses.extend(splitter.finish());

        let joined: String = clauses
            .iter()
            .map(|c| c.text.as_str())
            .collect::<Vec<_>>()
            .join(" ");
        assert!(
            joined.contains("Keep talking after punctuation"),
            "mid-line ~~~ after punctuation must not be dropped by fragment sanitizer, got: {joined:?}"
        );
        assert!(
            joined.contains("note still speaks"),
            "mid-line ``` after comma must not be dropped by fragment sanitizer, got: {joined:?}"
        );
        assert!(
            joined.contains("Next sentence must still be spoken"),
            "mid-line ~~~ must not swallow following prose, got: {joined:?}"
        );
        assert!(
            !joined.contains("hidden"),
            "indented (<=3 spaces) fenced code block must still be suppressed, got: {joined:?}"
        );
        assert!(
            joined.contains("Final sentence speaks after indented fence"),
            "prose after indented fence must still speak, got: {joined:?}"
        );
    }

    #[test]
    fn clause_voice_routing_dual_ref_and_voice_design_fallback() {
        let dual = LoadedVoiceRefs { en: true, zh: true };
        let none = LoadedVoiceRefs::default();
        let instruct = "female, young adult, clear, warm, natural";

        assert_eq!(
            route_clause_voice("All 53 checks passed.", dual, instruct),
            ClauseVoiceRoute::CloneRef {
                slot: "ref-en".into(),
                language: ClauseLanguage::En,
            }
        );
        assert_eq!(
            route_clause_voice("已修复 53 个测试。", dual, instruct),
            ClauseVoiceRoute::CloneRef {
                slot: "ref-zh".into(),
                language: ClauseLanguage::Zh,
            }
        );
        // Code-switched clause containing CJK routes to ref-zh.
        assert_eq!(
            route_clause_voice("Copilot HUD 已经准备好了。", dual, instruct),
            ClauseVoiceRoute::CloneRef {
                slot: "ref-zh".into(),
                language: ClauseLanguage::Zh,
            }
        );
        // Missing voice refs fall back to Voice Design.
        assert_eq!(
            route_clause_voice("Hello world.", none, instruct),
            ClauseVoiceRoute::VoiceDesign {
                language: ClauseLanguage::En,
                instruct: instruct.into(),
            }
        );
        assert_eq!(
            route_clause_voice("你好世界。", none, instruct),
            ClauseVoiceRoute::VoiceDesign {
                language: ClauseLanguage::Zh,
                instruct: instruct.into(),
            }
        );
    }
}
