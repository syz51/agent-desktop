//! Pure-Rust, zero-dependency, streaming-safe Markdown parser and link validator for the
//! macOS Copilot HUD.
//!
//! Designed specifically for compact translucent overlay rendering:
//! - Headings (`#`..`######`)
//! - Bold (`**`, `__`), italic (`*`, `_`), bold+italic (`***`, `___`), strikethrough (`~~`)
//!   with CommonMark intraword underscore protection so `snake_case_ids` stay literal
//! - Nested bullet (`-`, `*`, `+`), task checkbox (`- [ ]`, `- [x]`), and numbered (`1.`) lists
//! - Blockquotes (`>`) and horizontal rules (`---`, `***`, `___`)
//! - Inline code chips (`` `code` ``) and fenced code blocks (`` ```lang `` / `~~~lang`)
//! - Markdown links (`[label](url)`) and bare `https://` / `http://` / `file:///` autolinks
//!   with strict URL scheme & local-file safety validation
//! - Graceful degradation on partial/streaming tokens (unclosed fences render immediately as
//!   code blocks; unclosed inline delimiters degrade cleanly to literal text in O(N) time)

#![forbid(unsafe_code)]

use std::path::{Component, Path, PathBuf};

use desktop_proto::sanitize_text;

const MAX_INLINE_DEPTH: usize = 8;
const MAX_LIST_DEPTH: usize = 4;
const MAX_URL_BYTES: usize = 4096;

/// Validated destination for a clickable HUD Markdown link.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum SafeLinkTarget {
    /// Validated `http://` or `https://` URL safe to hand to `NSWorkspace::openURL`.
    WebUrl(String),
    /// Validated local absolute `file://` path (with `#fragment` / `?query` stripped and
    /// percent-decoded). When `reveal_only` is `true` (app bundles, scripts, installers, or
    /// executable files), clicking reveals the item in Finder via
    /// `NSWorkspace::activateFileViewerSelectingURLs` rather than executing it.
    LocalFile { path: PathBuf, reveal_only: bool },
}

/// Marker style for a parsed Markdown list item.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ListMarker {
    Bullet,
    Ordered(u32),
    Checkbox { checked: bool },
}

/// Flattened styled inline span emitted by the Markdown inline parser.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub(crate) struct InlineSpan {
    pub text: String,
    pub bold: bool,
    pub italic: bool,
    pub strikethrough: bool,
    pub code: bool,
    pub link_url: Option<String>,
}

/// Block-level AST node rendered into the HUD transcript.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MarkdownBlock {
    Heading {
        level: u8,
        spans: Vec<InlineSpan>,
    },
    Paragraph {
        spans: Vec<InlineSpan>,
    },
    CodeBlock {
        language: Option<String>,
        code: String,
        closed: bool,
    },
    ListItem {
        marker: ListMarker,
        depth: usize,
        spans: Vec<InlineSpan>,
    },
    Blockquote {
        spans: Vec<InlineSpan>,
    },
    HorizontalRule,
}

#[derive(Debug, Clone, Default)]
struct ActiveStyle {
    bold: bool,
    italic: bool,
    strikethrough: bool,
    link_url: Option<String>,
}

/// Memoizes delimiter kinds known to have no remaining closing match in the current slice,
/// keeping inline parsing strictly linear even on pathological unclosed streaming text.
#[derive(Debug, Clone, Copy, Default)]
struct UnclosedFlags {
    bold_star: bool,
    bold_under: bool,
    italic_star: bool,
    italic_under: bool,
    bold_italic_star: bool,
    bold_italic_under: bool,
    strike: bool,
    link: bool,
    backtick_runs_mask: u8,
}

/// Parse a Markdown string (complete or mid-stream partial) into HUD render blocks.
#[must_use]
pub(crate) fn parse_markdown(input: &str) -> Vec<MarkdownBlock> {
    let lines: Vec<&str> = input.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0;

    while i < lines.len() {
        let line = lines[i];
        if line.trim().is_empty() {
            i += 1;
            continue;
        }

        // 1. Fenced code block (``` or ~~~).
        if let Some((fence_char, fence_len, language)) = parse_fence_open(line) {
            i += 1;
            let mut code_lines = Vec::new();
            let mut closed = false;
            while i < lines.len() {
                if is_fence_close(lines[i], fence_char, fence_len) {
                    closed = true;
                    i += 1;
                    break;
                }
                code_lines.push(lines[i]);
                i += 1;
            }
            blocks.push(MarkdownBlock::CodeBlock {
                language,
                code: code_lines.join("\n"),
                closed,
            });
            continue;
        }

        // 2. Horizontal rule (---, ***, ___). Must be checked before unordered list markers.
        if is_horizontal_rule(line) {
            blocks.push(MarkdownBlock::HorizontalRule);
            i += 1;
            continue;
        }

        // 3. ATX Heading (# .. ######).
        if let Some((level, content)) = parse_heading(line) {
            blocks.push(MarkdownBlock::Heading {
                level,
                spans: parse_inlines(content),
            });
            i += 1;
            continue;
        }

        // 4. Blockquote (> ...), merging consecutive quote lines.
        if let Some(first_quote) = parse_blockquote_line(line) {
            let mut quote_lines = vec![first_quote];
            i += 1;
            while i < lines.len() {
                if let Some(next_quote) = parse_blockquote_line(lines[i]) {
                    quote_lines.push(next_quote);
                    i += 1;
                } else {
                    break;
                }
            }
            let joined = quote_lines.join("\n");
            blocks.push(MarkdownBlock::Blockquote {
                spans: parse_inlines(&joined),
            });
            continue;
        }

        // 5. Bullet, checkbox, or numbered list item (with optional indented continuation lines).
        if let Some((marker, depth, first_text)) = parse_list_item(line) {
            let mut item_text = first_text.to_string();
            i += 1;
            while i < lines.len() {
                let next = lines[i];
                if next.trim().is_empty() || starts_special_block(next) {
                    break;
                }
                let next_indent = leading_indent_columns(next);
                if next_indent >= 2 {
                    if !item_text.is_empty() {
                        item_text.push(' ');
                    }
                    item_text.push_str(next.trim());
                    i += 1;
                } else {
                    break;
                }
            }
            blocks.push(MarkdownBlock::ListItem {
                marker,
                depth,
                spans: parse_inlines(&item_text),
            });
            continue;
        }

        // 6. Regular paragraph: preserve explicit single newlines for crisp HUD status replies.
        let mut para_lines = vec![line];
        i += 1;
        while i < lines.len() {
            let next = lines[i];
            if next.trim().is_empty() || starts_special_block(next) {
                break;
            }
            para_lines.push(next);
            i += 1;
        }
        let joined = para_lines.join("\n");
        blocks.push(MarkdownBlock::Paragraph {
            spans: parse_inlines(&joined),
        });
    }

    blocks
}

fn starts_special_block(line: &str) -> bool {
    parse_fence_open(line).is_some()
        || is_horizontal_rule(line)
        || parse_heading(line).is_some()
        || parse_blockquote_line(line).is_some()
        || parse_list_item(line).is_some()
}

fn leading_indent_columns(line: &str) -> usize {
    let mut cols = 0;
    for ch in line.chars() {
        match ch {
            ' ' => cols += 1,
            '\t' => cols += 2,
            _ => break,
        }
    }
    cols
}

fn strip_up_to_three_spaces(line: &str) -> Option<&str> {
    let bytes = line.as_bytes();
    let mut spaces = 0;
    while spaces < bytes.len() && bytes[spaces] == b' ' {
        spaces += 1;
        if spaces > 3 {
            return None;
        }
    }
    Some(&line[spaces..])
}

/// Count fenced code blocks (` ``` ` / `~~~`) in `input` without allocating inline spans or
/// validating URLs, for fast HUD panel height estimation.
#[must_use]
pub(crate) fn count_fenced_code_blocks(input: &str) -> usize {
    let mut count = 0usize;
    let mut open_fence: Option<(char, usize)> = None;
    for line in input.lines() {
        if let Some((fence_char, fence_len)) = open_fence {
            if is_fence_close(line, fence_char, fence_len) {
                open_fence = None;
            }
        } else if let Some((fence_char, fence_len, _)) = detect_fence_open(line) {
            count += 1;
            open_fence = Some((fence_char, fence_len));
        }
    }
    count
}

fn detect_fence_open(line: &str) -> Option<(char, usize, &str)> {
    let rest = strip_up_to_three_spaces(line)?;
    let first = rest.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let fence_len = rest.chars().take_while(|&c| c == first).count();
    if fence_len < 3 {
        return None;
    }
    let info = rest[fence_len..].trim();
    // CommonMark: backtick fence info strings cannot contain backticks (prevents misparsing
    // inline triple-backtick code spans on a single line like ```` ```foo``` ````).
    if first == '`' && info.contains('`') {
        return None;
    }
    Some((first, fence_len, info))
}

fn parse_fence_open(line: &str) -> Option<(char, usize, Option<String>)> {
    let (first, fence_len, info) = detect_fence_open(line)?;
    let lang = info
        .split(|c: char| c.is_whitespace() || c == ',')
        .next()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| sanitize_text(s, 24))
        .filter(|s| !s.is_empty());
    Some((first, fence_len, lang))
}

fn is_fence_close(line: &str, fence_char: char, min_len: usize) -> bool {
    let Some(rest) = strip_up_to_three_spaces(line) else {
        return false;
    };
    let count = rest.chars().take_while(|&c| c == fence_char).count();
    count >= min_len && rest[count..].trim().is_empty()
}

fn is_horizontal_rule(line: &str) -> bool {
    let Some(rest) = strip_up_to_three_spaces(line) else {
        return false;
    };
    let mut marker: Option<char> = None;
    let mut count = 0usize;
    for ch in rest.chars() {
        if ch == ' ' || ch == '\t' {
            continue;
        }
        if matches!(ch, '-' | '*' | '_') {
            match marker {
                None => {
                    marker = Some(ch);
                    count = 1;
                }
                Some(m) if m == ch => count += 1,
                Some(_) => return false,
            }
        } else {
            return false;
        }
    }
    count >= 3
}

fn parse_heading(line: &str) -> Option<(u8, &str)> {
    let rest = strip_up_to_three_spaces(line)?;
    let hashes = rest.bytes().take_while(|&b| b == b'#').count();
    if !(1..=6).contains(&hashes) {
        return None;
    }
    let after = &rest[hashes..];
    if !after.is_empty() && !after.starts_with(' ') && !after.starts_with('\t') {
        return None;
    }
    let mut content = after.trim();
    // Strip optional closing ATX `#` sequence preceded by whitespace.
    let trimmed_hashes = content.trim_end_matches('#');
    if trimmed_hashes.len() < content.len()
        && (trimmed_hashes.is_empty()
            || trimmed_hashes.ends_with(' ')
            || trimmed_hashes.ends_with('\t'))
    {
        content = trimmed_hashes.trim_end();
    }
    Some((hashes as u8, content))
}

fn parse_blockquote_line(line: &str) -> Option<&str> {
    let rest = strip_up_to_three_spaces(line)?;
    let after = rest.strip_prefix('>')?;
    Some(after.strip_prefix(' ').unwrap_or(after))
}

fn parse_list_item(line: &str) -> Option<(ListMarker, usize, &str)> {
    let indent_cols = leading_indent_columns(line);
    let trimmed = line.trim_start_matches([' ', '\t']);
    let depth = (indent_cols / 2).min(MAX_LIST_DEPTH);

    // Unordered list (`- `, `* `, `+ `) with optional task checkbox (`[ ] `, `[x] `).
    if let Some(after_marker) = trimmed
        .strip_prefix("- ")
        .or_else(|| trimmed.strip_prefix("-\t"))
        .or_else(|| trimmed.strip_prefix("* "))
        .or_else(|| trimmed.strip_prefix("*\t"))
        .or_else(|| trimmed.strip_prefix("+ "))
        .or_else(|| trimmed.strip_prefix("+\t"))
    {
        let content = after_marker.trim_start();
        if let Some(rest) = content
            .strip_prefix("[ ] ")
            .or_else(|| content.strip_prefix("[ ]\t"))
        {
            return Some((ListMarker::Checkbox { checked: false }, depth, rest.trim()));
        }
        if content == "[ ]" {
            return Some((ListMarker::Checkbox { checked: false }, depth, ""));
        }
        if let Some(rest) = content
            .strip_prefix("[x] ")
            .or_else(|| content.strip_prefix("[X] "))
            .or_else(|| content.strip_prefix("[x]\t"))
            .or_else(|| content.strip_prefix("[X]\t"))
        {
            return Some((ListMarker::Checkbox { checked: true }, depth, rest.trim()));
        }
        if content == "[x]" || content == "[X]" {
            return Some((ListMarker::Checkbox { checked: true }, depth, ""));
        }
        return Some((ListMarker::Bullet, depth, content));
    }

    // Ordered list (`1. `, `2) `, up to 6 digits).
    let digit_len = trimmed.bytes().take_while(u8::is_ascii_digit).count();
    if (1..=6).contains(&digit_len) {
        let after_digits = &trimmed[digit_len..];
        let delim = after_digits.as_bytes().first().copied();
        if matches!(delim, Some(b'.' | b')')) {
            let after_delim = &after_digits[1..];
            if let Some(content) = after_delim
                .strip_prefix(' ')
                .or_else(|| after_delim.strip_prefix('\t'))
            {
                let num = trimmed[..digit_len].parse::<u32>().unwrap_or(1);
                return Some((ListMarker::Ordered(num), depth, content.trim_start()));
            }
        }
    }

    None
}

// ---------------------------------------------------------------------------
// Inline parser
// ---------------------------------------------------------------------------

/// Parse inline Markdown into a flat sequence of merged [`InlineSpan`]s.
#[must_use]
pub(crate) fn parse_inlines(input: &str) -> Vec<InlineSpan> {
    let mut out = Vec::new();
    let style = ActiveStyle::default();
    let mut unclosed = UnclosedFlags::default();
    parse_inlines_into(input, &style, 0, &mut unclosed, &mut out);
    out
}

fn push_span(out: &mut Vec<InlineSpan>, text: &str, style: &ActiveStyle, code: bool) {
    if text.is_empty() {
        return;
    }
    if let Some(last) = out.last_mut()
        && last.bold == style.bold
        && last.italic == style.italic
        && last.strikethrough == style.strikethrough
        && last.code == code
        && last.link_url == style.link_url
    {
        last.text.push_str(text);
        return;
    }
    out.push(InlineSpan {
        text: text.to_string(),
        bold: style.bold,
        italic: style.italic,
        strikethrough: style.strikethrough,
        code,
        link_url: style.link_url.clone(),
    });
}

fn push_char(out: &mut Vec<InlineSpan>, ch: char, style: &ActiveStyle) {
    let mut buf = [0u8; 4];
    let s = ch.encode_utf8(&mut buf);
    push_span(out, s, style, false);
}

fn is_escapable_punct(ch: char) -> bool {
    matches!(
        ch,
        '\\' | '`'
            | '*'
            | '_'
            | '{'
            | '}'
            | '['
            | ']'
            | '('
            | ')'
            | '#'
            | '+'
            | '-'
            | '.'
            | '!'
            | '~'
            | '|'
            | '>'
            | '<'
    )
}

fn parse_inlines_into(
    input: &str,
    style: &ActiveStyle,
    depth: usize,
    unclosed: &mut UnclosedFlags,
    out: &mut Vec<InlineSpan>,
) {
    if input.is_empty() {
        return;
    }
    if depth >= MAX_INLINE_DEPTH {
        push_span(out, input, style, false);
        return;
    }

    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let rest = &input[i..];

        // 1. Backslash escape.
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            let next_ch = rest[1..].chars().next().unwrap_or('\\');
            if is_escapable_punct(next_ch) {
                push_char(out, next_ch, style);
                i += 1 + next_ch.len_utf8();
                continue;
            }
        }

        // 2. Inline code span (`...` or ``...``).
        if bytes[i] == b'`' {
            let tick_count = bytes[i..].iter().take_while(|&&b| b == b'`').count();
            let tick_bit = (1..=8)
                .contains(&tick_count)
                .then(|| 1u8 << (tick_count - 1));
            let known_unclosed =
                tick_bit.is_some_and(|bit| (unclosed.backtick_runs_mask & bit) != 0);
            if !known_unclosed
                && let Some((code_inner, end_idx)) =
                    find_closing_backticks(input, i + tick_count, tick_count)
            {
                let normalized = normalize_inline_code(code_inner);
                push_span(out, normalized, style, true);
                i = end_idx;
                continue;
            }
            if let Some(bit) = tick_bit {
                unclosed.backtick_runs_mask |= bit;
            }
            // Unclosed backtick(s) while streaming -> emit literally without flickering.
            push_span(out, &input[i..i + tick_count], style, false);
            i += tick_count;
            continue;
        }

        // 3. Markdown link `[label](url)`.
        if bytes[i] == b'[' && style.link_url.is_none() && !unclosed.link {
            if let Some((label, dest, end_idx)) = parse_markdown_link(input, i) {
                let mut child_style = style.clone();
                if let Some(canonical) = canonical_safe_link_url(dest) {
                    child_style.link_url = Some(canonical.clone());
                    let before_len = out.len();
                    let mut child_unclosed = UnclosedFlags::default();
                    parse_inlines_into(label, &child_style, depth + 1, &mut child_unclosed, out);
                    if out.len() == before_len {
                        // Empty link label: show the validated URL as clickable label.
                        push_span(out, &canonical, &child_style, false);
                    }
                } else {
                    // Unsafe or unsupported URL scheme: render label safely as plain text.
                    let mut child_unclosed = UnclosedFlags::default();
                    parse_inlines_into(label, style, depth + 1, &mut child_unclosed, out);
                }
                i = end_idx;
                continue;
            } else if !rest.contains("](") {
                unclosed.link = true;
            }
        }

        // 4. Bare autolink (`https://`, `http://`, `file:///`).
        if style.link_url.is_none()
            && is_autolink_boundary(input, i)
            && let Some((raw_url, end_idx)) = parse_bare_url(input, i)
            && let Some(canonical) = canonical_safe_link_url(raw_url)
        {
            let mut link_style = style.clone();
            link_style.link_url = Some(canonical);
            push_span(out, raw_url, &link_style, false);
            i = end_idx;
            continue;
        }

        // 5. Strikethrough (`~~...~~`).
        if !style.strikethrough
            && !unclosed.strike
            && rest.starts_with("~~")
            && !rest.starts_with("~~~")
            && can_open_delim(input, i, 2, false)
        {
            if let Some(close_idx) = find_closing_delim(input, i + 2, "~~", false) {
                let inner = &input[i + 2..close_idx];
                let mut child_style = style.clone();
                child_style.strikethrough = true;
                let mut child_unclosed = UnclosedFlags::default();
                parse_inlines_into(inner, &child_style, depth + 1, &mut child_unclosed, out);
                i = close_idx + 2;
                continue;
            }
            unclosed.strike = true;
            push_span(out, "~~", style, false);
            i += 2;
            continue;
        }

        // 6. Bold + Italic (`***...***` or `___...___`).
        if !(style.bold && style.italic) && (rest.starts_with("***") || rest.starts_with("___")) {
            let is_under = bytes[i] == b'_';
            let flag = if is_under {
                unclosed.bold_italic_under
            } else {
                unclosed.bold_italic_star
            };
            let marker = if is_under { "___" } else { "***" };
            if !flag && can_open_delim(input, i, 3, is_under) {
                if let Some(close_idx) = find_closing_delim(input, i + 3, marker, is_under) {
                    let inner = &input[i + 3..close_idx];
                    let mut child_style = style.clone();
                    child_style.bold = true;
                    child_style.italic = true;
                    let mut child_unclosed = UnclosedFlags::default();
                    parse_inlines_into(inner, &child_style, depth + 1, &mut child_unclosed, out);
                    i = close_idx + 3;
                    continue;
                }
                if is_under {
                    unclosed.bold_italic_under = true;
                } else {
                    unclosed.bold_italic_star = true;
                }
            }
        }

        // 7. Bold (`**...**` or `__...__`).
        if !style.bold && (rest.starts_with("**") || rest.starts_with("__")) {
            let is_under = bytes[i] == b'_';
            let flag = if is_under {
                unclosed.bold_under
            } else {
                unclosed.bold_star
            };
            let marker = if is_under { "__" } else { "**" };
            if !flag && can_open_delim(input, i, 2, is_under) {
                if let Some(close_idx) = find_closing_delim(input, i + 2, marker, is_under) {
                    let inner = &input[i + 2..close_idx];
                    let mut child_style = style.clone();
                    child_style.bold = true;
                    let mut child_unclosed = UnclosedFlags::default();
                    parse_inlines_into(inner, &child_style, depth + 1, &mut child_unclosed, out);
                    i = close_idx + 2;
                    continue;
                }
                if is_under {
                    unclosed.bold_under = true;
                } else {
                    unclosed.bold_star = true;
                }
                push_span(out, marker, style, false);
                i += 2;
                continue;
            }
        }

        // 8. Italic (`*...*` or `_..._`).
        if !style.italic && (bytes[i] == b'*' || bytes[i] == b'_') {
            let is_under = bytes[i] == b'_';
            let marker = if is_under { "_" } else { "*" };
            let next_same = bytes.get(i + 1) == Some(&bytes[i]);
            let flag = if is_under {
                unclosed.italic_under
            } else {
                unclosed.italic_star
            };
            if !next_same && !flag && can_open_delim(input, i, 1, is_under) {
                if let Some(close_idx) =
                    find_closing_single_emphasis(input, i + 1, bytes[i], is_under)
                {
                    let inner = &input[i + 1..close_idx];
                    let mut child_style = style.clone();
                    child_style.italic = true;
                    let mut child_unclosed = UnclosedFlags::default();
                    parse_inlines_into(inner, &child_style, depth + 1, &mut child_unclosed, out);
                    i = close_idx + 1;
                    continue;
                }
                if is_under {
                    unclosed.italic_under = true;
                } else {
                    unclosed.italic_star = true;
                }
                push_span(out, marker, style, false);
                i += 1;
                continue;
            }
        }

        // Plain character (advance one UTF-8 scalar).
        let ch = rest.chars().next().unwrap_or(' ');
        push_char(out, ch, style);
        i += ch.len_utf8();
    }
}

fn find_closing_backticks(input: &str, start: usize, tick_count: usize) -> Option<(&str, usize)> {
    let bytes = input.as_bytes();
    let mut i = start;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let run = bytes[i..].iter().take_while(|&&b| b == b'`').count();
            if run == tick_count {
                return Some((&input[start..i], i + run));
            }
            i += run;
        } else {
            i += 1;
        }
    }
    None
}

fn normalize_inline_code(inner: &str) -> &str {
    if inner.len() >= 2
        && inner.starts_with(' ')
        && inner.ends_with(' ')
        && inner.bytes().any(|b| b != b' ')
    {
        &inner[1..inner.len() - 1]
    } else {
        inner
    }
}

fn is_word_char(ch: char) -> bool {
    ch.is_alphanumeric()
}

fn prev_char(s: &str, byte_idx: usize) -> Option<char> {
    s[..byte_idx].chars().next_back()
}

fn next_char(s: &str, byte_idx: usize) -> Option<char> {
    s[byte_idx..].chars().next()
}

fn can_open_delim(input: &str, start: usize, len: usize, intraword_guarded: bool) -> bool {
    let Some(after) = next_char(input, start + len) else {
        return false;
    };
    if after.is_whitespace() {
        return false;
    }
    if intraword_guarded && prev_char(input, start).is_some_and(is_word_char) {
        return false;
    }
    true
}

fn can_close_delim(input: &str, close_start: usize, len: usize, intraword_guarded: bool) -> bool {
    let Some(before) = prev_char(input, close_start) else {
        return false;
    };
    if before.is_whitespace() {
        return false;
    }
    if intraword_guarded && next_char(input, close_start + len).is_some_and(is_word_char) {
        return false;
    }
    true
}

fn has_unmatched_single_delim(slice: &str, delim: u8, intraword_guarded: bool) -> bool {
    let bytes = slice.as_bytes();
    let mut i = 0;
    let mut open = false;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            let next_ch = slice[i + 1..].chars().next().unwrap_or('\\');
            i += 1 + next_ch.len_utf8();
            continue;
        }
        if bytes[i] == b'`' {
            let run = bytes[i..].iter().take_while(|&&b| b == b'`').count();
            if let Some((_, end_idx)) = find_closing_backticks(slice, i + run, run) {
                i = end_idx;
                continue;
            }
            i += run;
            continue;
        }
        if bytes[i] == delim {
            let run = bytes[i..].iter().take_while(|&&b| b == delim).count();
            if run == 1 {
                if !open && can_open_delim(slice, i, 1, intraword_guarded) {
                    open = true;
                } else if open && can_close_delim(slice, i, 1, intraword_guarded) {
                    open = false;
                }
            }
            i += run;
            continue;
        }
        let ch = slice[i..].chars().next().unwrap_or(' ');
        i += ch.len_utf8();
    }
    open
}

fn find_closing_delim(
    input: &str,
    search_start: usize,
    marker: &str,
    intraword_guarded: bool,
) -> Option<usize> {
    let bytes = input.as_bytes();
    let m_len = marker.len();
    let marker_byte = marker.as_bytes().first().copied().unwrap_or(0);
    let mut i = search_start;
    while i + m_len <= bytes.len() {
        // Skip backslash escapes and inline code spans while searching for closing delimiter.
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            let next_ch = input[i + 1..].chars().next().unwrap_or('\\');
            i += 1 + next_ch.len_utf8();
            continue;
        }
        if bytes[i] == b'`' {
            let run = bytes[i..].iter().take_while(|&&b| b == b'`').count();
            if let Some((_, end_idx)) = find_closing_backticks(input, i + run, run) {
                i = end_idx;
                continue;
            }
            i += run;
            continue;
        }
        if input[i..].starts_with(marker) && i > search_start {
            // For `**bold *and italic***` (or `__bold _and italic___`), match the trailing two
            // characters of `***`/`___` so the inner single delimiter closes the nested italic.
            if m_len == 2 && matches!(marker_byte, b'*' | b'_') {
                let run = bytes[i..].iter().take_while(|&&b| b == marker_byte).count();
                if run == 3
                    && has_unmatched_single_delim(
                        &input[search_start..i],
                        marker_byte,
                        intraword_guarded,
                    )
                    && can_close_delim(input, i + 1, 2, intraword_guarded)
                {
                    return Some(i + 1);
                }
            }
            if can_close_delim(input, i, m_len, intraword_guarded) {
                return Some(i);
            }
        }
        let ch = input[i..].chars().next().unwrap_or(' ');
        i += ch.len_utf8();
    }
    None
}

fn find_closing_single_emphasis(
    input: &str,
    search_start: usize,
    delim: u8,
    intraword_guarded: bool,
) -> Option<usize> {
    let bytes = input.as_bytes();
    let mut i = search_start;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            let next_ch = input[i + 1..].chars().next().unwrap_or('\\');
            i += 1 + next_ch.len_utf8();
            continue;
        }
        if bytes[i] == b'`' {
            let run = bytes[i..].iter().take_while(|&&b| b == b'`').count();
            if let Some((_, end_idx)) = find_closing_backticks(input, i + run, run) {
                i = end_idx;
                continue;
            }
            i += run;
            continue;
        }
        if bytes[i] == delim {
            let run = bytes[i..].iter().take_while(|&&b| b == delim).count();
            // Skip `**` / `__` runs (bold inside italic) while allowing `***` to close italic.
            if run == 2 {
                i += 2;
                continue;
            }
            if i > search_start && can_close_delim(input, i, 1, intraword_guarded) {
                return Some(i);
            }
            i += run;
            continue;
        }
        let ch = input[i..].chars().next().unwrap_or(' ');
        i += ch.len_utf8();
    }
    None
}

fn parse_markdown_link(input: &str, start: usize) -> Option<(&str, &str, usize)> {
    let bytes = input.as_bytes();
    if bytes.get(start) != Some(&b'[') {
        return None;
    }

    // Find matching `]`, respecting escapes, nested brackets, and inline code spans.
    let mut i = start + 1;
    let mut bracket_depth = 1usize;
    let mut label_end = None;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' if i + 1 < bytes.len() => {
                let next_ch = input[i + 1..].chars().next().unwrap_or('\\');
                i += 1 + next_ch.len_utf8();
                continue;
            }
            b'`' => {
                let run = bytes[i..].iter().take_while(|&&b| b == b'`').count();
                if let Some((_, end_idx)) = find_closing_backticks(input, i + run, run) {
                    i = end_idx;
                    continue;
                }
                i += run;
                continue;
            }
            b'[' => bracket_depth += 1,
            b']' => {
                bracket_depth -= 1;
                if bracket_depth == 0 {
                    label_end = Some(i);
                    break;
                }
            }
            b'\n' => return None,
            _ => {}
        }
        let ch = input[i..].chars().next().unwrap_or(' ');
        i += ch.len_utf8();
    }

    let label_end = label_end?;
    if bytes.get(label_end + 1) != Some(&b'(') {
        return None;
    }

    let mut pos = label_end + 2;
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        if bytes[pos] == b'\n' {
            return None;
        }
        pos += 1;
    }
    if pos >= bytes.len() {
        return None;
    }

    let (dest, after_dest) = if bytes[pos] == b'<' {
        // Angle-bracket destination: `(<url>)`
        let dest_start = pos + 1;
        let mut p = dest_start;
        while p < bytes.len() && bytes[p] != b'>' && bytes[p] != b'\n' {
            p += 1;
        }
        if bytes.get(p) != Some(&b'>') {
            return None;
        }
        (&input[dest_start..p], p + 1)
    } else {
        // Balanced-parentheses destination: `(https://en.wikipedia.org/wiki/Rust_(lang))`
        let dest_start = pos;
        let mut p = dest_start;
        let mut paren_depth = 0usize;
        while p < bytes.len() {
            match bytes[p] {
                b'(' => paren_depth += 1,
                b')' => {
                    if paren_depth == 0 {
                        break;
                    }
                    paren_depth -= 1;
                }
                b if b.is_ascii_whitespace() => break,
                _ => {}
            }
            p += 1;
        }
        (&input[dest_start..p], p)
    };

    // Consume optional whitespace and optional title `"..."` / `'...'` before closing `)`.
    let mut end = after_dest;
    while end < bytes.len() && matches!(bytes[end], b' ' | b'\t') {
        end += 1;
    }
    if end < bytes.len() && matches!(bytes[end], b'"' | b'\'') {
        let quote = bytes[end];
        end += 1;
        while end < bytes.len() && bytes[end] != quote && bytes[end] != b'\n' {
            if bytes[end] == b'\\' && end + 1 < bytes.len() {
                end += 2;
            } else {
                end += 1;
            }
        }
        if bytes.get(end) != Some(&quote) {
            return None;
        }
        end += 1;
        while end < bytes.len() && matches!(bytes[end], b' ' | b'\t') {
            end += 1;
        }
    }

    if bytes.get(end) != Some(&b')') {
        return None;
    }

    Some((&input[start + 1..label_end], dest.trim(), end + 1))
}

fn is_autolink_boundary(input: &str, start: usize) -> bool {
    // Do not turn a mid-stream incomplete Markdown link `[label](https://...` into a bare
    // autolink before its closing `)` arrives.
    if start >= 2 && &input.as_bytes()[start - 2..start] == b"](" {
        return false;
    }
    match prev_char(input, start) {
        None => true,
        Some(ch) => ch.is_whitespace() || matches!(ch, '(' | '[' | '<' | '"' | '\'' | '{'),
    }
}

fn parse_bare_url(input: &str, start: usize) -> Option<(&str, usize)> {
    let rest = &input[start..];
    let bytes = rest.as_bytes();
    let has_scheme = bytes.get(..8).is_some_and(|p| {
        p.eq_ignore_ascii_case(b"https://") || p.eq_ignore_ascii_case(b"file:///")
    }) || bytes
        .get(..7)
        .is_some_and(|p| p.eq_ignore_ascii_case(b"http://"));
    if !has_scheme {
        return None;
    }

    let mut end = start;
    for ch in rest.chars() {
        if ch.is_whitespace() || matches!(ch, '<' | '>' | '"' | '\'') {
            break;
        }
        end += ch.len_utf8();
    }

    // Trim trailing sentence punctuation and unbalanced closing delimiters.
    let mut candidate = &input[start..end];
    while let Some(last) = candidate.chars().next_back() {
        let should_trim = match last {
            '.' | ',' | ';' | ':' | '!' | '?' => true,
            ')' => {
                let opens = candidate.bytes().filter(|&b| b == b'(').count();
                let closes = candidate.bytes().filter(|&b| b == b')').count();
                closes > opens
            }
            ']' => {
                let opens = candidate.bytes().filter(|&b| b == b'[').count();
                let closes = candidate.bytes().filter(|&b| b == b']').count();
                closes > opens
            }
            '}' => {
                let opens = candidate.bytes().filter(|&b| b == b'{').count();
                let closes = candidate.bytes().filter(|&b| b == b'}').count();
                closes > opens
            }
            _ => false,
        };
        if should_trim {
            candidate = &candidate[..candidate.len() - last.len_utf8()];
        } else {
            break;
        }
    }

    if candidate.len() <= 8 {
        return None;
    }
    Some((candidate, start + candidate.len()))
}

// ---------------------------------------------------------------------------
// Strict URL & local file safety validation
// ---------------------------------------------------------------------------

fn canonical_safe_link_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    match validate_link_url(trimmed)? {
        SafeLinkTarget::WebUrl(url) => Some(url),
        SafeLinkTarget::LocalFile { .. } => Some(trimmed.to_string()),
    }
}

/// Validate a link URL strictly before marking it clickable or opening it via `NSWorkspace`.
///
/// Only `https://`, `http://`, and local absolute `file://` URLs are accepted; all other schemes
/// (`javascript:`, `data:`, `applescript:`, `smb:`, `ssh:`, etc.) return `None`.
#[must_use]
pub(crate) fn validate_link_url(raw: &str) -> Option<SafeLinkTarget> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_URL_BYTES {
        return None;
    }
    if trimmed.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return None;
    }

    let scheme_end = trimmed.find("://")?;
    let scheme = &trimmed[..scheme_end];
    let after_scheme = &trimmed[scheme_end + 3..];

    if scheme.eq_ignore_ascii_case("https") || scheme.eq_ignore_ascii_case("http") {
        let authority_end = after_scheme
            .find(['/', '?', '#'])
            .unwrap_or(after_scheme.len());
        let authority = &after_scheme[..authority_end];
        if authority.is_empty() || authority.contains('@') {
            return None;
        }
        let host = if authority.starts_with('[') {
            let end_bracket = authority.find(']')?;
            &authority[1..end_bracket]
        } else {
            authority.split(':').next().unwrap_or("")
        };
        if host.is_empty()
            || host.starts_with('.')
            || host.ends_with('.')
            || !host.chars().any(|c| c.is_ascii_alphanumeric())
            || !host
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ':'))
        {
            return None;
        }
        let canonical = format!("{}://{after_scheme}", scheme.to_ascii_lowercase());
        return Some(SafeLinkTarget::WebUrl(canonical));
    }

    if scheme.eq_ignore_ascii_case("file") {
        let path_part = if after_scheme.starts_with('/') {
            after_scheme
        } else if after_scheme
            .as_bytes()
            .get(..10)
            .is_some_and(|p| p.eq_ignore_ascii_case(b"localhost/"))
        {
            &after_scheme[9..]
        } else {
            // Reject remote hosts (`file://evil.example/share`) and relative paths.
            return None;
        };

        // Strip `#L123-L145` fragments and `?query` before resolving the local path.
        let path_without_frag = path_part.split(['#', '?']).next().unwrap_or("");
        let decoded = percent_decode_path(path_without_frag)?;
        if !decoded.starts_with('/') || decoded.contains('\0') {
            return None;
        }

        let path = PathBuf::from(&decoded);
        if path.components().any(|c| matches!(c, Component::ParentDir)) {
            return None;
        }

        let reveal_only = path_requires_reveal_only(&path);
        return Some(SafeLinkTarget::LocalFile { path, reveal_only });
    }

    None
}

fn percent_decode_path(raw: &str) -> Option<String> {
    let bytes = raw.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            let hi = hex_val(bytes[i + 1])?;
            let lo = hex_val(bytes[i + 2])?;
            let byte = (hi << 4) | lo;
            if byte == 0 {
                return None;
            }
            out.push(byte);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out).ok()
}

const fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Returns `true` when opening the local path directly could execute code, run a script,
/// mount an image, or launch an application bundle — signaling the HUD to reveal it safely
/// in Finder instead of calling `NSWorkspace::openURL`.
#[must_use]
pub(crate) fn path_requires_reveal_only(path: &Path) -> bool {
    // Reject launching anything inside or pointing directly to a macOS bundle/installer.
    for comp in path.components() {
        if let Component::Normal(name) = comp {
            let name_path = Path::new(name);
            if let Some(ext) = name_path.extension().and_then(|e| e.to_str())
                && is_bundle_or_installer_ext(ext)
            {
                return true;
            }
        }
    }

    if let Some(ext) = path.extension().and_then(|e| e.to_str())
        && is_executable_or_script_ext(ext)
    {
        return true;
    }

    false
}

fn is_bundle_or_installer_ext(ext: &str) -> bool {
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "app"
            | "appex"
            | "pkg"
            | "mpkg"
            | "dmg"
            | "sparsebundle"
            | "scptd"
            | "workflow"
            | "action"
            | "prefpane"
            | "qlgenerator"
            | "plugin"
            | "kext"
            | "xpc"
    )
}

fn is_executable_or_script_ext(ext: &str) -> bool {
    matches!(
        ext.to_ascii_lowercase().as_str(),
        "command"
            | "sh"
            | "bash"
            | "zsh"
            | "fish"
            | "csh"
            | "tcsh"
            | "ksh"
            | "scpt"
            | "applescript"
            | "osa"
            | "tool"
            | "terminal"
            | "inetloc"
            | "webloc"
            | "fileloc"
            | "url"
            | "sparseimage"
            | "iso"
            | "img"
            | "xip"
            | "mobileconfig"
            | "jar"
            | "exe"
            | "bat"
            | "cmd"
            | "msi"
            | "dylib"
            | "so"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_headings_inline_styles_and_preserves_snake_case() {
        let md = "# Summary\n## Fixing `hud_panel_window_id`\nUse **bold**, *italic*, ***both***, ~~old~~, and `cargo test` for foo_bar_baz.";
        let blocks = parse_markdown(md);
        assert_eq!(blocks.len(), 3);

        assert_eq!(
            blocks[0],
            MarkdownBlock::Heading {
                level: 1,
                spans: vec![InlineSpan {
                    text: "Summary".to_string(),
                    ..Default::default()
                }],
            }
        );

        assert_eq!(
            blocks[1],
            MarkdownBlock::Heading {
                level: 2,
                spans: vec![
                    InlineSpan {
                        text: "Fixing ".to_string(),
                        ..Default::default()
                    },
                    InlineSpan {
                        text: "hud_panel_window_id".to_string(),
                        code: true,
                        ..Default::default()
                    },
                ],
            }
        );

        let MarkdownBlock::Paragraph { spans } = &blocks[2] else {
            panic!("expected paragraph");
        };
        assert!(
            spans
                .iter()
                .any(|s| s.text == "bold" && s.bold && !s.italic)
        );
        assert!(
            spans
                .iter()
                .any(|s| s.text == "italic" && s.italic && !s.bold)
        );
        assert!(spans.iter().any(|s| s.text == "both" && s.bold && s.italic));
        assert!(spans.iter().any(|s| s.text == "old" && s.strikethrough));
        assert!(spans.iter().any(|s| s.text == "cargo test" && s.code));
        assert!(
            spans
                .iter()
                .any(|s| s.text.contains("foo_bar_baz") && !s.italic && !s.bold),
            "intraword underscores must remain literal: {spans:?}"
        );
    }

    #[test]
    fn parses_nested_bullet_numbered_and_checkbox_lists() {
        let md = "- Top item\n  - Nested bullet\n    * Deep bullet\n- [x] Done task\n- [ ] Todo task\n1. First step\n2. Second step\n   with wrapped detail";
        let blocks = parse_markdown(md);
        assert_eq!(blocks.len(), 7);

        assert!(matches!(
            blocks[0],
            MarkdownBlock::ListItem {
                marker: ListMarker::Bullet,
                depth: 0,
                ..
            }
        ));
        assert!(matches!(
            blocks[1],
            MarkdownBlock::ListItem {
                marker: ListMarker::Bullet,
                depth: 1,
                ..
            }
        ));
        assert!(matches!(
            blocks[2],
            MarkdownBlock::ListItem {
                marker: ListMarker::Bullet,
                depth: 2,
                ..
            }
        ));
        assert!(matches!(
            blocks[3],
            MarkdownBlock::ListItem {
                marker: ListMarker::Checkbox { checked: true },
                depth: 0,
                ..
            }
        ));
        assert!(matches!(
            blocks[4],
            MarkdownBlock::ListItem {
                marker: ListMarker::Checkbox { checked: false },
                depth: 0,
                ..
            }
        ));
        assert!(matches!(
            blocks[5],
            MarkdownBlock::ListItem {
                marker: ListMarker::Ordered(1),
                depth: 0,
                ..
            }
        ));
        let MarkdownBlock::ListItem {
            marker: ListMarker::Ordered(2),
            spans,
            ..
        } = &blocks[6]
        else {
            panic!("expected second ordered item");
        };
        assert_eq!(spans[0].text, "Second step with wrapped detail");
    }

    #[test]
    fn parses_fenced_code_blocks_complete_and_streaming_unclosed() {
        let complete = "Before\n```rust\nfn main() {\n    println!(\"hi\");\n}\n```\nAfter";
        let blocks = parse_markdown(complete);
        assert_eq!(blocks.len(), 3);
        assert_eq!(
            blocks[1],
            MarkdownBlock::CodeBlock {
                language: Some("rust".to_string()),
                code: "fn main() {\n    println!(\"hi\");\n}".to_string(),
                closed: true,
            }
        );

        // Streaming mid-fence without closing backticks renders cleanly right away.
        let streaming = "Running:\n```bash\ncargo test --workspace";
        let blocks = parse_markdown(streaming);
        assert_eq!(blocks.len(), 2);
        assert_eq!(
            blocks[1],
            MarkdownBlock::CodeBlock {
                language: Some("bash".to_string()),
                code: "cargo test --workspace".to_string(),
                closed: false,
            }
        );

        // Just opened fence with no body yet does not panic or drop language.
        let opening_only = "```json";
        let blocks = parse_markdown(opening_only);
        assert_eq!(
            blocks,
            vec![MarkdownBlock::CodeBlock {
                language: Some("json".to_string()),
                code: String::new(),
                closed: false,
            }]
        );
    }

    #[test]
    fn streaming_partial_inline_markdown_degrades_gracefully_in_linear_time() {
        // Partial unclosed bold, code, strike, link never panic or drop content.
        for partial in [
            "Working on **unclosed bold",
            "Check `unclosed_code",
            "Maybe ~~unclosed strike",
            "See [hud.rs](file:///Users/demo/hud.rs",
            "See [hud.rs](",
            "2 * 3 = 6 and a * b",
            "***unclosed triple",
        ] {
            let blocks = parse_markdown(partial);
            assert_eq!(blocks.len(), 1, "failed for {partial:?}");
            let MarkdownBlock::Paragraph { spans } = &blocks[0] else {
                panic!("expected paragraph for {partial:?}");
            };
            let reconstructed: String = spans.iter().map(|s| s.text.as_str()).collect();
            assert_eq!(reconstructed, partial);
        }

        // Adversarial repeated unclosed markers stay fast (linear time).
        let adversarial =
            "**a ".repeat(2000) + "`b ".repeat(2000).as_str() + "~~c ".repeat(2000).as_str();
        let blocks = parse_markdown(&adversarial);
        assert_eq!(blocks.len(), 1);
    }

    #[test]
    fn links_and_url_validation_handle_https_file_and_block_unsafe_schemes() {
        let md = "Open [Rust docs](https://doc.rust-lang.org/std/vec/struct.Vec.html), [`hud.rs`](file:///Users/demo/hud.rs#L42), [bad](javascript:alert(1)), and https://example.com/path_(1).";
        let blocks = parse_markdown(md);
        let MarkdownBlock::Paragraph { spans } = &blocks[0] else {
            panic!("expected paragraph");
        };

        assert!(spans.iter().any(|s| {
            s.text == "Rust docs"
                && s.link_url.as_deref()
                    == Some("https://doc.rust-lang.org/std/vec/struct.Vec.html")
        }));
        assert!(spans.iter().any(|s| {
            s.text == "hud.rs"
                && s.code
                && s.link_url.as_deref() == Some("file:///Users/demo/hud.rs#L42")
        }));
        // `javascript:` link renders label safely as unclickable plain text.
        assert!(
            spans
                .iter()
                .any(|s| s.text.contains("bad") && s.link_url.is_none()),
            "javascript link must not carry link_url: {spans:?}"
        );
        // Bare autolink strips trailing sentence period while preserving balanced `_(1)`.
        assert!(spans.iter().any(|s| {
            s.text == "https://example.com/path_(1)"
                && s.link_url.as_deref() == Some("https://example.com/path_(1)")
        }));

        // Direct validation checks.
        assert_eq!(
            validate_link_url("HTTPS://Example.com/test"),
            Some(SafeLinkTarget::WebUrl(
                "https://Example.com/test".to_string()
            ))
        );
        assert_eq!(
            validate_link_url("file:///Users/demo/my%20notes.md#L10-L20"),
            Some(SafeLinkTarget::LocalFile {
                path: PathBuf::from("/Users/demo/my notes.md"),
                reveal_only: false,
            })
        );
        assert_eq!(
            validate_link_url("file:///Users/demo/run.sh"),
            Some(SafeLinkTarget::LocalFile {
                path: PathBuf::from("/Users/demo/run.sh"),
                reveal_only: true,
            })
        );
        assert_eq!(
            validate_link_url("file:///Applications/Calculator.app/Contents/MacOS/Calculator"),
            Some(SafeLinkTarget::LocalFile {
                path: PathBuf::from("/Applications/Calculator.app/Contents/MacOS/Calculator"),
                reveal_only: true,
            })
        );

        // Unsafe / invalid URLs rejected cleanly.
        for bad in [
            "javascript:alert(1)",
            "data:text/html,<h1>x</h1>",
            "applescript://com.apple.scripteditor",
            "smb://server/share",
            "file://evil.example/share/doc.txt",
            "file:///Users/demo/../etc/passwd",
            "file:///Users/demo/%00evil.txt",
            "https://user:pass@example.com/",
            "https://",
            "https://example.com/foo bar",
        ] {
            assert_eq!(validate_link_url(bad), None, "must reject {bad:?}");
        }
    }

    #[test]
    fn parses_blockquotes_horizontal_rules_and_escapes() {
        let md = "> First quote line\n> Second quote with **bold**\n\n---\n\nEscaped \\*not italic\\* and \\`not code\\`.";
        let blocks = parse_markdown(md);
        assert_eq!(blocks.len(), 3);
        assert!(matches!(blocks[0], MarkdownBlock::Blockquote { .. }));
        assert_eq!(blocks[1], MarkdownBlock::HorizontalRule);
        let MarkdownBlock::Paragraph { spans } = &blocks[2] else {
            panic!("expected paragraph");
        };
        assert_eq!(spans.len(), 1);
        assert_eq!(spans[0].text, "Escaped *not italic* and `not code`.");
        assert!(!spans[0].italic && !spans[0].code);
    }

    #[test]
    fn handles_unicode_cjk_emoji_nested_bold_italic_launchservices_exts_and_fence_count() {
        // CJK, emoji, and typographic punctuation must never panic on UTF-8 char boundaries.
        let unicode_md = "你好世界 — don’t… wait 🚀 检查 **加粗 *斜体*** 和 [中文](file://中文测试一下) 以及 [笔记](file:///Users/demo/%E4%B8%AD%E6%96%87.md#L5).";
        let blocks = parse_markdown(unicode_md);
        assert_eq!(blocks.len(), 1);
        let MarkdownBlock::Paragraph { spans } = &blocks[0] else {
            panic!("expected paragraph");
        };
        assert!(
            spans
                .iter()
                .any(|s| s.text == "加粗 " && s.bold && !s.italic),
            "expected bold prefix before nested italic: {spans:?}"
        );
        assert!(
            spans.iter().any(|s| s.text == "斜体" && s.bold && s.italic),
            "expected nested bold+italic closing together with ***: {spans:?}"
        );
        // Non-local `file://中文测试一下` is rejected without panicking and rendered as plain text.
        assert_eq!(validate_link_url("file://中文测试一下"), None);
        assert!(
            spans
                .iter()
                .any(|s| s.text.contains("中文") && s.link_url.is_none()),
            "rejected non-local file:// link must degrade to plain text: {spans:?}"
        );
        // Valid UTF-8 percent-encoded local file path stays clickable.
        assert_eq!(
            validate_link_url("file:///Users/demo/%E4%B8%AD%E6%96%87.md#L5"),
            Some(SafeLinkTarget::LocalFile {
                path: PathBuf::from("/Users/demo/中文.md"),
                reveal_only: false,
            })
        );

        // Nested ASCII `**bold *and italic***` closes cleanly.
        let nested = parse_inlines("**bold *and italic***");
        assert_eq!(
            nested,
            vec![
                InlineSpan {
                    text: "bold ".to_string(),
                    bold: true,
                    ..Default::default()
                },
                InlineSpan {
                    text: "and italic".to_string(),
                    bold: true,
                    italic: true,
                    ..Default::default()
                },
            ]
        );

        // LaunchServices auto-mount / redirect / extension types all require reveal_only.
        for ext in [
            "url",
            "fileloc",
            "sparseimage",
            "sparsebundle",
            "iso",
            "img",
            "xip",
            "mobileconfig",
            "appex",
        ] {
            let url = format!("file:///Users/demo/payload.{ext}");
            assert_eq!(
                validate_link_url(&url),
                Some(SafeLinkTarget::LocalFile {
                    path: PathBuf::from(format!("/Users/demo/payload.{ext}")),
                    reveal_only: true,
                }),
                "expected reveal_only for .{ext}"
            );
        }

        // Zero-allocation fence counter matches closed, tilde, and unclosed streaming fences.
        assert_eq!(count_fenced_code_blocks("Plain text only"), 0);
        assert_eq!(
            count_fenced_code_blocks(
                "```rust\nlet x = 1;\n```\n~~~\nhello\n~~~\n```bash\nstreaming"
            ),
            3
        );
    }
}
