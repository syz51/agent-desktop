//! XDG MIME and `.desktop` handler resolution for [`crate::LinuxBackend`].
//!
//! Resolves the default Linux application for URLs (`x-scheme-handler/<scheme>` with
//! `xdg-settings get default-web-browser` fallback) and local files/directories
//! (`inode/directory` or `xdg-mime query filetype` + `xdg-mime query default`) into an
//! [`AppInfo`] using bounded subprocess timeouts and XDG Base Directory `.desktop` lookup.

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fs::File;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::Command;
use std::time::Duration;

use desktop_proto::{AppInfo, ErrorCode, RpcError};

use crate::subprocess::{OutputMode, SubprocessError, run_command_with_timeout};

/// Wall-clock timeout for `xdg-mime` / `xdg-settings` queries.
pub(crate) const XDG_QUERY_TIMEOUT: Duration = Duration::from_secs(3);

/// Bounded stdout/stderr capture size for single-line XDG queries.
const XDG_QUERY_MAX_OUTPUT_BYTES: usize = 64 * 1024;

/// Maximum `.desktop` file size read from disk (256 KiB).
const MAX_DESKTOP_FILE_BYTES: u64 = 256 * 1024;

/// Injectable XDG resolution configuration so unit tests can stub `xdg-mime`, `xdg-settings`,
/// XDG data directories, `PATH`, `HOME`, and subprocess timeouts without mutating global env.
#[derive(Debug, Clone)]
pub(crate) struct XdgResolverConfig {
    pub xdg_mime: PathBuf,
    pub xdg_settings: PathBuf,
    pub data_dirs: Vec<PathBuf>,
    pub path_dirs: Vec<PathBuf>,
    pub home_dir: Option<PathBuf>,
    pub timeout: Duration,
}

impl XdgResolverConfig {
    #[must_use]
    pub(crate) fn from_env() -> Self {
        let xdg_data_home = std::env::var_os("XDG_DATA_HOME");
        let xdg_data_dirs = std::env::var_os("XDG_DATA_DIRS");
        let home = std::env::var_os("HOME");
        let data_dirs = xdg_data_dirs_from_env(
            xdg_data_home.as_deref(),
            xdg_data_dirs.as_deref(),
            home.as_deref(),
        );
        let path_dirs = std::env::var_os("PATH")
            .map(|p| std::env::split_paths(&p).collect())
            .unwrap_or_default();
        let home_dir = home.filter(|h| !h.is_empty()).map(PathBuf::from);
        Self {
            xdg_mime: PathBuf::from("xdg-mime"),
            xdg_settings: PathBuf::from("xdg-settings"),
            data_dirs,
            path_dirs,
            home_dir,
            timeout: XDG_QUERY_TIMEOUT,
        }
    }
}

/// Resolve XDG data directories in precedence order (`XDG_DATA_HOME` before `XDG_DATA_DIRS`),
/// ignoring relative entries per the XDG Base Directory Specification.
#[must_use]
pub(crate) fn xdg_data_dirs_from_env(
    xdg_data_home: Option<&OsStr>,
    xdg_data_dirs: Option<&OsStr>,
    home: Option<&OsStr>,
) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    let mut seen = HashSet::new();

    let mut push_unique = |p: PathBuf| {
        if seen.insert(p.clone()) {
            dirs.push(p);
        }
    };

    if let Some(home_data) = xdg_data_home
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        push_unique(home_data);
    } else if let Some(home_dir) = home
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
    {
        push_unique(home_dir.join(".local/share"));
    }

    let mut added_system_dir = false;
    if let Some(raw_dirs) = xdg_data_dirs.filter(|v| !v.is_empty()) {
        for dir in std::env::split_paths(raw_dirs) {
            if !dir.as_os_str().is_empty() && dir.is_absolute() {
                push_unique(dir);
                added_system_dir = true;
            }
        }
    }
    if !added_system_dir {
        push_unique(PathBuf::from("/usr/local/share"));
        push_unique(PathBuf::from("/usr/share"));
    }

    dirs
}

/// Validate and expand a local file or directory path for `open_file` and `default_file_app`.
pub(crate) fn expand_open_file_path(path: &str) -> Result<PathBuf, RpcError> {
    let home = std::env::var_os("HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    expand_open_file_path_with_home(path, home.as_deref())
}

pub(crate) fn expand_open_file_path_with_home(
    path: &str,
    home_dir: Option<&Path>,
) -> Result<PathBuf, RpcError> {
    let trimmed = desktop_proto::validate_open_file_path(path)?;
    if trimmed == "~" || trimmed.starts_with("~/") {
        let home = home_dir.ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::InvalidInput,
                "cannot expand '~' because HOME is not set",
                "Pass an explicit absolute path starting with '/'.",
            )
        })?;
        let mut p = home.to_path_buf();
        if let Some(rest) = trimmed.strip_prefix("~/") {
            p.push(rest);
        }
        Ok(p)
    } else {
        Ok(PathBuf::from(trimmed))
    }
}

/// Resolve the OS default Linux application for an `http://` or `https://` URL.
#[must_use]
pub fn default_url_app(url: &str) -> Option<AppInfo> {
    default_url_app_with(url, &XdgResolverConfig::from_env())
}

/// Resolve the OS default Linux application for a local file or directory path.
#[must_use]
pub fn default_file_app(path: &str) -> Option<AppInfo> {
    default_file_app_with(path, &XdgResolverConfig::from_env())
}

pub(crate) fn default_url_app_with(url: &str, cfg: &XdgResolverConfig) -> Option<AppInfo> {
    let trimmed = desktop_proto::validate_open_url(url).ok()?;
    let (scheme, _) = trimmed.split_once("://")?;
    let handler_mime = format!("x-scheme-handler/{}", scheme.to_ascii_lowercase());

    let mime_desktop = run_xdg_query(
        &cfg.xdg_mime,
        &[
            OsStr::new("query"),
            OsStr::new("default"),
            OsStr::new(&handler_mime),
        ],
        cfg.timeout,
    );
    if let Some(desktop_id) = mime_desktop.as_deref()
        && let Some(app) = resolve_desktop_entry(desktop_id, &cfg.data_dirs, &cfg.path_dirs)
    {
        return Some(app);
    }

    let settings_desktop = run_xdg_query(
        &cfg.xdg_settings,
        &[OsStr::new("get"), OsStr::new("default-web-browser")],
        cfg.timeout,
    )?;
    if mime_desktop.as_deref() == Some(settings_desktop.as_str()) {
        return None;
    }
    resolve_desktop_entry(&settings_desktop, &cfg.data_dirs, &cfg.path_dirs)
}

pub(crate) fn default_file_app_with(path: &str, cfg: &XdgResolverConfig) -> Option<AppInfo> {
    let resolved = expand_open_file_path_with_home(path, cfg.home_dir.as_deref()).ok()?;
    if !resolved.is_absolute() {
        return None;
    }

    let mime = if resolved.is_dir() {
        "inode/directory".to_string()
    } else {
        let raw_mime = run_xdg_query(
            &cfg.xdg_mime,
            &[
                OsStr::new("query"),
                OsStr::new("filetype"),
                resolved.as_os_str(),
            ],
            cfg.timeout,
        )?;
        normalize_mime_type(&raw_mime)?.to_string()
    };

    let desktop_id = run_xdg_query(
        &cfg.xdg_mime,
        &[
            OsStr::new("query"),
            OsStr::new("default"),
            OsStr::new(&mime),
        ],
        cfg.timeout,
    )?;
    resolve_desktop_entry(&desktop_id, &cfg.data_dirs, &cfg.path_dirs)
}

fn run_xdg_query(program: &Path, args: &[&OsStr], timeout: Duration) -> Option<String> {
    let mut cmd = Command::new(program);
    cmd.args(args);
    match run_command_with_timeout(
        cmd,
        None,
        OutputMode::Capture {
            max_bytes: XDG_QUERY_MAX_OUTPUT_BYTES,
        },
        timeout,
    ) {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            stdout
                .lines()
                .map(str::trim)
                .find(|line| !line.is_empty())
                .map(ToOwned::to_owned)
        }
        Ok(out) => {
            tracing::debug!(
                program = %program.display(),
                status = %out.status,
                "xdg query exited non-zero"
            );
            None
        }
        Err(SubprocessError::TimedOut { timeout, pid }) => {
            tracing::warn!(
                program = %program.display(),
                pid,
                timeout_ms = timeout.as_millis(),
                "xdg query timed out"
            );
            None
        }
        Err(SubprocessError::Spawn(err)) => {
            tracing::debug!(
                program = %program.display(),
                error = %err,
                "xdg query tool unavailable"
            );
            None
        }
        Err(SubprocessError::Wait(err)) => {
            tracing::debug!(
                program = %program.display(),
                error = %err,
                "xdg query wait failed"
            );
            None
        }
    }
}

fn normalize_mime_type(raw: &str) -> Option<&str> {
    let mime = raw.split(';').next()?.trim();
    if mime.is_empty()
        || mime.starts_with('-')
        || mime.chars().any(|c| c.is_whitespace() || c.is_control())
    {
        return None;
    }
    let (major, minor) = mime.split_once('/')?;
    if major.is_empty() || minor.is_empty() || minor.contains('/') {
        return None;
    }
    Some(mime)
}

/// Sanitize a desktop file ID returned by `xdg-mime`/`xdg-settings` into `(filename, bundle_id)`.
fn parse_desktop_id(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim();
    if trimmed.is_empty()
        || trimmed.contains('\\')
        || trimmed.chars().any(char::is_control)
        || trimmed.starts_with('/')
        || trimmed.ends_with('/')
    {
        return None;
    }

    let path = Path::new(trimmed);
    let mut has_component = false;
    for comp in path.components() {
        match comp {
            Component::Normal(_) => has_component = true,
            _ => return None,
        }
    }
    if !has_component {
        return None;
    }

    if let Some(stem) = trimmed.strip_suffix(".desktop") {
        if stem.is_empty() || stem.ends_with('/') {
            return None;
        }
        Some((trimmed.to_string(), stem.to_string()))
    } else {
        Some((format!("{trimmed}.desktop"), trimmed.to_string()))
    }
}

fn is_safe_relative_path(path: &Path) -> bool {
    let mut has_component = false;
    for comp in path.components() {
        match comp {
            Component::Normal(_) => has_component = true,
            _ => return false,
        }
    }
    has_component
}

/// Build candidate relative paths under `<data_dir>/applications/` for a desktop file ID.
///
/// Per the XDG Desktop Entry Specification, subdirectory desktop IDs encode `/` as `-`
/// (e.g. `kde4-dolphin.desktop` maps to `applications/kde4/dolphin.desktop`).
fn candidate_desktop_rel_paths(desktop_filename: &str) -> Vec<PathBuf> {
    let mut candidates = vec![PathBuf::from(desktop_filename)];
    if desktop_filename.contains('/') || !desktop_filename.contains('-') {
        return candidates;
    }

    let stem = desktop_filename
        .strip_suffix(".desktop")
        .unwrap_or(desktop_filename);
    let dash_positions: Vec<usize> = stem.match_indices('-').map(|(i, _)| i).collect();
    let mut push_variant = |variant: String| {
        if variant.starts_with('/') || variant.ends_with('/') || variant.contains("//") {
            return;
        }
        let pb = PathBuf::from(variant);
        if is_safe_relative_path(&pb) && !candidates.contains(&pb) {
            candidates.push(pb);
        }
    };

    if dash_positions.len() <= 3 {
        let count = 1usize << dash_positions.len();
        for mask in 1..count {
            let mut bytes = stem.as_bytes().to_vec();
            for (bit, &pos) in dash_positions.iter().enumerate() {
                if (mask & (1 << bit)) != 0 {
                    bytes[pos] = b'/';
                }
            }
            if let Ok(mut s) = String::from_utf8(bytes) {
                s.push_str(".desktop");
                push_variant(s);
            }
        }
    } else {
        push_variant(format!("{}.desktop", stem.replace('-', "/")));
    }

    candidates
}

fn read_desktop_file_bounded(path: &Path) -> Option<String> {
    let file = File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(MAX_DESKTOP_FILE_BYTES + 1)
        .read_to_end(&mut buf)
        .ok()?;
    if buf.len() as u64 > MAX_DESKTOP_FILE_BYTES {
        tracing::debug!(path = %path.display(), "ignoring oversized .desktop file");
        return None;
    }
    Some(String::from_utf8_lossy(&buf).into_owned())
}

#[derive(Debug, PartialEq, Eq)]
enum ParsedDesktopEntry {
    Hidden,
    Invalid,
    App {
        name: Option<String>,
        exec: Option<String>,
        try_exec: Option<String>,
    },
}

fn unescape_desktop_string(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars();
    while let Some(ch) = chars.next() {
        if ch == '\\' {
            match chars.next() {
                Some('s') => out.push(' '),
                Some('n') => out.push('\n'),
                Some('t') => out.push('\t'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn parse_desktop_entry(contents: &str) -> ParsedDesktopEntry {
    let mut saw_desktop_entry = false;
    let mut in_desktop_entry = false;
    let mut entry_type: Option<String> = None;
    let mut hidden = false;
    let mut name: Option<String> = None;
    let mut exec: Option<String> = None;
    let mut try_exec: Option<String> = None;

    for raw_line in contents.lines() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') {
            if trimmed == "[Desktop Entry]" {
                saw_desktop_entry = true;
                in_desktop_entry = true;
            } else if in_desktop_entry {
                break;
            }
            continue;
        }
        if !in_desktop_entry {
            continue;
        }
        let Some((raw_key, raw_val)) = line.split_once('=') else {
            continue;
        };
        let key = raw_key.trim();
        let val = raw_val.trim();
        match key {
            "Type" => entry_type = Some(val.to_string()),
            "Hidden" => hidden = val.eq_ignore_ascii_case("true"),
            "Name" => {
                let decoded = unescape_desktop_string(val);
                if !decoded.trim().is_empty() {
                    name = Some(decoded.trim().to_string());
                }
            }
            "Exec" => {
                if !val.is_empty() {
                    exec = Some(val.to_string());
                }
            }
            "TryExec" => {
                let decoded = unescape_desktop_string(val);
                if !decoded.trim().is_empty() {
                    try_exec = Some(decoded.trim().to_string());
                }
            }
            _ => {}
        }
    }

    if !saw_desktop_entry {
        return ParsedDesktopEntry::Invalid;
    }
    if hidden {
        return ParsedDesktopEntry::Hidden;
    }
    if entry_type.as_deref().is_some_and(|t| t != "Application") {
        return ParsedDesktopEntry::Invalid;
    }
    if name.is_none() && exec.is_none() && try_exec.is_none() {
        return ParsedDesktopEntry::Invalid;
    }

    ParsedDesktopEntry::App {
        name,
        exec,
        try_exec,
    }
}

fn split_desktop_exec(exec: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    let mut has_token = false;
    let mut chars = exec.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            match ch {
                '"' => in_quotes = false,
                '\\' => match chars.next() {
                    Some('s') => current.push(' '),
                    Some('t') => current.push('\t'),
                    Some('n') => current.push('\n'),
                    Some('r') => current.push('\r'),
                    Some(other) => current.push(other),
                    None => current.push('\\'),
                },
                other => current.push(other),
            }
        } else {
            match ch {
                '"' => {
                    in_quotes = true;
                    has_token = true;
                }
                '\\' => {
                    has_token = true;
                    match chars.next() {
                        Some('s') => current.push(' '),
                        Some('t') => current.push('\t'),
                        Some('n') => current.push('\n'),
                        Some('r') => current.push('\r'),
                        Some(other) => current.push(other),
                        None => current.push('\\'),
                    }
                }
                c if c.is_whitespace() => {
                    if has_token {
                        tokens.push(std::mem::take(&mut current));
                        has_token = false;
                    }
                }
                other => {
                    has_token = true;
                    current.push(other);
                }
            }
        }
    }

    if has_token {
        tokens.push(current);
    }

    tokens
}

fn is_env_assignment(token: &str) -> bool {
    let Some((key, _)) = token.split_once('=') else {
        return false;
    };
    !key.is_empty() && !key.contains('/')
}

/// Extract the primary executable from a `.desktop` `Exec=` line, unwrapping `env` prefixes.
pub(crate) fn extract_exec_program(exec: &str) -> Option<String> {
    let tokens = split_desktop_exec(exec);
    let first = tokens.first()?;

    let is_env_cmd = first == "env" || Path::new(first).file_name() == Some(OsStr::new("env"));
    let program = if is_env_cmd {
        let mut idx = 1;
        let mut parsing_flags = true;
        let mut picked: Option<&str> = None;
        while idx < tokens.len() {
            let tok = tokens[idx].as_str();
            if parsing_flags {
                if tok == "--" {
                    parsing_flags = false;
                    idx += 1;
                    continue;
                }
                if matches!(tok, "-u" | "--unset" | "-C" | "--chdir") {
                    idx += 2;
                    continue;
                }
                if tok.starts_with('-') {
                    idx += 1;
                    continue;
                }
                parsing_flags = false;
            }
            if is_env_assignment(tok) {
                idx += 1;
                continue;
            }
            picked = Some(tok);
            break;
        }
        picked?
    } else {
        first.as_str()
    };

    let trimmed = program.trim();
    if trimmed.is_empty() || trimmed.starts_with('%') {
        return None;
    }
    Some(trimmed.to_string())
}

fn resolve_exec_path(prog: &str, path_dirs: &[PathBuf]) -> String {
    if prog.contains('/') {
        return prog.to_string();
    }
    for dir in path_dirs {
        let candidate = dir.join(prog);
        if candidate.is_file() {
            return candidate.to_string_lossy().into_owned();
        }
    }
    prog.to_string()
}

pub(crate) fn resolve_desktop_entry(
    raw_desktop_id: &str,
    data_dirs: &[PathBuf],
    path_dirs: &[PathBuf],
) -> Option<AppInfo> {
    let (desktop_filename, desktop_id) = parse_desktop_id(raw_desktop_id)?;
    let rel_candidates = candidate_desktop_rel_paths(&desktop_filename);

    for dir in data_dirs {
        let apps_dir = dir.join("applications");
        for rel in &rel_candidates {
            let candidate = apps_dir.join(rel);
            if !candidate.is_file() {
                continue;
            }
            let contents = read_desktop_file_bounded(&candidate)?;
            match parse_desktop_entry(&contents) {
                ParsedDesktopEntry::Hidden => return None,
                ParsedDesktopEntry::Invalid => continue,
                ParsedDesktopEntry::App {
                    name,
                    exec,
                    try_exec,
                } => {
                    let raw_prog = exec.as_deref().and_then(extract_exec_program).or(try_exec);
                    let resolved_path = raw_prog.map(|p| resolve_exec_path(&p, path_dirs));
                    let app_name = name
                        .or_else(|| {
                            resolved_path
                                .as_deref()
                                .and_then(|p| Path::new(p).file_stem())
                                .and_then(OsStr::to_str)
                                .filter(|s| !s.is_empty())
                                .map(ToOwned::to_owned)
                        })
                        .unwrap_or_else(|| desktop_id.clone());
                    return Some(AppInfo {
                        name: app_name,
                        bundle_id: Some(desktop_id),
                        pid: None,
                        path: resolved_path,
                        running: false,
                    });
                }
            }
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    #[cfg(unix)]
    fn write_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        fs::write(&path, body).expect("write script");
        let mut perms = fs::metadata(&path).expect("stat script").permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&path, perms).expect("chmod script");
        path
    }

    fn write_desktop(data_dir: &Path, rel_path: &str, body: &str) {
        let full = data_dir.join("applications").join(rel_path);
        if let Some(parent) = full.parent() {
            fs::create_dir_all(parent).expect("create applications dir");
        }
        fs::write(&full, body).expect("write .desktop file");
    }

    #[test]
    fn xdg_data_dirs_respects_precedence_defaults_and_ignores_relative_entries() {
        let dirs = xdg_data_dirs_from_env(
            Some(OsStr::new("/home/alice/custom-share")),
            Some(OsStr::new(
                "relative/ignored:/opt/share:/usr/share:/home/alice/custom-share",
            )),
            Some(OsStr::new("/home/alice")),
        );
        assert_eq!(
            dirs,
            vec![
                PathBuf::from("/home/alice/custom-share"),
                PathBuf::from("/opt/share"),
                PathBuf::from("/usr/share"),
            ]
        );

        let defaults = xdg_data_dirs_from_env(
            Some(OsStr::new("relative-home-ignored")),
            Some(OsStr::new("also/relative")),
            Some(OsStr::new("/home/alice")),
        );
        assert_eq!(
            defaults,
            vec![
                PathBuf::from("/home/alice/.local/share"),
                PathBuf::from("/usr/local/share"),
                PathBuf::from("/usr/share"),
            ]
        );
    }

    #[test]
    fn parse_desktop_entry_extracts_fields_and_ignores_subsequent_sections() {
        let desktop = "\
# Comment line
[Desktop Entry]
Type=Application
Name=Firefox
Name[fr]=Navigateur Firefox
Exec=env MOZ_ENABLE_WAYLAND=1 \"/opt/My Browser/firefox\" --new-window %u
TryExec=firefox-fallback

[Desktop Action new-window]
Name=Open a New Window
Exec=/usr/bin/should-not-override --new-window
";
        assert_eq!(
            parse_desktop_entry(desktop),
            ParsedDesktopEntry::App {
                name: Some("Firefox".into()),
                exec: Some(
                    "env MOZ_ENABLE_WAYLAND=1 \"/opt/My Browser/firefox\" --new-window %u".into()
                ),
                try_exec: Some("firefox-fallback".into()),
            }
        );
        assert_eq!(
            extract_exec_program(
                "env MOZ_ENABLE_WAYLAND=1 \"/opt/My Browser/firefox\" --new-window %u"
            )
            .as_deref(),
            Some("/opt/My Browser/firefox")
        );
        assert_eq!(
            extract_exec_program("/usr/bin/env -u WAYLAND_DISPLAY FOO=1 /usr/bin/nautilus %U")
                .as_deref(),
            Some("/usr/bin/nautilus")
        );
        assert_eq!(
            extract_exec_program(r"/opt/My\sApp/reader %f").as_deref(),
            Some("/opt/My App/reader")
        );
        assert_eq!(
            extract_exec_program(r"/opt/My\ App/reader %f").as_deref(),
            Some("/opt/My App/reader")
        );

        assert_eq!(
            parse_desktop_entry("[Desktop Entry]\nType=Link\nName=Docs\nURL=https://example.com\n"),
            ParsedDesktopEntry::Invalid
        );
        assert_eq!(
            parse_desktop_entry("[Desktop Entry]\nHidden=true\nName=Masked\n"),
            ParsedDesktopEntry::Hidden
        );
        assert_eq!(
            parse_desktop_entry("Name=MissingHeader\nExec=/usr/bin/app\n"),
            ParsedDesktopEntry::Invalid
        );
    }

    #[test]
    fn parse_desktop_id_rejects_traversal_and_handles_subdirectories() {
        assert_eq!(
            parse_desktop_id("org.mozilla.firefox.desktop"),
            Some((
                "org.mozilla.firefox.desktop".into(),
                "org.mozilla.firefox".into()
            ))
        );
        assert_eq!(
            parse_desktop_id("firefox"),
            Some(("firefox.desktop".into(), "firefox".into()))
        );
        assert!(parse_desktop_id("").is_none());
        assert!(parse_desktop_id(".desktop").is_none());
        assert!(parse_desktop_id("../evil.desktop").is_none());
        assert!(parse_desktop_id("/etc/passwd").is_none());
        assert!(parse_desktop_id("sub/../../evil.desktop").is_none());

        let rels = candidate_desktop_rel_paths("kde4-dolphin.desktop");
        assert_eq!(
            rels,
            vec![
                PathBuf::from("kde4-dolphin.desktop"),
                PathBuf::from("kde4/dolphin.desktop"),
            ]
        );
    }

    #[cfg(unix)]
    #[test]
    fn default_url_app_resolves_xdg_mime_falls_back_to_xdg_settings_and_respects_hidden() {
        let dir = tempfile::tempdir().expect("tempdir");
        let user_data = dir.path().join("user-share");
        let sys_data = dir.path().join("sys-share");
        let bin_dir = dir.path().join("bin");
        fs::create_dir_all(&bin_dir).expect("mkdir bin");
        let fake_firefox_bin = write_script(&bin_dir, "firefox", "#!/bin/sh\nexit 0\n");

        write_desktop(
            &sys_data,
            "org.mozilla.firefox.desktop",
            "[Desktop Entry]\nType=Application\nName=Firefox\nExec=firefox %u\n",
        );
        write_desktop(
            &sys_data,
            "chromium.desktop",
            "[Desktop Entry]\nType=Application\nName=Chromium\nExec=/usr/bin/chromium %U\n",
        );

        let xdg_mime = write_script(
            dir.path(),
            "xdg-mime",
            "#!/bin/sh\nif [ \"$1\" = \"query\" ] && [ \"$2\" = \"default\" ] && [ \"$3\" = \"x-scheme-handler/https\" ]; then\n  echo \"org.mozilla.firefox.desktop\"\n  exit 0\nfi\nexit 1\n",
        );
        let xdg_settings = write_script(
            dir.path(),
            "xdg-settings",
            "#!/bin/sh\nif [ \"$1\" = \"get\" ] && [ \"$2\" = \"default-web-browser\" ]; then\n  echo \"chromium.desktop\"\n  exit 0\nfi\nexit 1\n",
        );

        let cfg = XdgResolverConfig {
            xdg_mime,
            xdg_settings,
            data_dirs: vec![user_data.clone(), sys_data.clone()],
            path_dirs: vec![bin_dir],
            home_dir: Some(dir.path().to_path_buf()),
            timeout: Duration::from_secs(2),
        };

        // 1. https:// resolves via xdg-mime query default x-scheme-handler/https.
        let https_app = default_url_app_with("https://example.com/docs", &cfg)
            .expect("https handler should resolve");
        assert_eq!(https_app.name, "Firefox");
        assert_eq!(https_app.bundle_id.as_deref(), Some("org.mozilla.firefox"));
        assert_eq!(
            https_app.path.as_deref(),
            Some(fake_firefox_bin.to_string_lossy().as_ref())
        );
        assert!(!https_app.running);
        assert!(https_app.matches_policy_rule("Firefox"));
        assert!(https_app.matches_policy_rule("org.mozilla.firefox"));
        assert!(https_app.matches_policy_rule("org.mozilla."));
        assert!(https_app.matches_policy_rule("firefox"));

        // 2. http:// falls back to xdg-settings get default-web-browser when xdg-mime fails.
        let http_app = default_url_app_with("http://localhost:8080/", &cfg)
            .expect("http handler should fall back to xdg-settings");
        assert_eq!(http_app.name, "Chromium");
        assert_eq!(http_app.bundle_id.as_deref(), Some("chromium"));
        assert_eq!(http_app.path.as_deref(), Some("/usr/bin/chromium"));

        // 3. Invalid URL schemes return None cleanly.
        assert!(default_url_app_with("file:///etc/passwd", &cfg).is_none());
        assert!(default_url_app_with("javascript:alert(1)", &cfg).is_none());

        // 4. User XDG_DATA_HOME Hidden=true masks system desktop entry (falling back to xdg-settings).
        write_desktop(
            &user_data,
            "org.mozilla.firefox.desktop",
            "[Desktop Entry]\nHidden=true\n",
        );
        let masked_fallback = default_url_app_with("https://example.com", &cfg)
            .expect("masked primary should fall back to xdg-settings");
        assert_eq!(masked_fallback.name, "Chromium");

        // Mask chromium too -> resolves cleanly to None.
        write_desktop(
            &user_data,
            "chromium.desktop",
            "[Desktop Entry]\nHidden=true\n",
        );
        assert!(default_url_app_with("https://example.com", &cfg).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn default_file_app_handles_files_directories_tilde_subdirs_and_policy_matching() {
        let dir = tempfile::tempdir().expect("tempdir");
        let home = dir.path().join("home");
        let docs = home.join("docs");
        fs::create_dir_all(&docs).expect("mkdir docs");
        let pdf = docs.join("report.pdf");
        fs::write(&pdf, "%PDF-1.4").expect("write pdf");

        let data_dir = dir.path().join("share");
        write_desktop(
            &data_dir,
            "org.gnome.Evince.desktop",
            "[Desktop Entry]\nType=Application\nName=Document Viewer\nExec=/usr/bin/evince %U\n",
        );
        write_desktop(
            &data_dir,
            "kde4/dolphin.desktop",
            "[Desktop Entry]\nType=Application\nName=Dolphin\nExec=/usr/bin/dolphin %u\n",
        );

        let xdg_mime = write_script(
            dir.path(),
            "xdg-mime",
            "#!/bin/sh\nif [ \"$1\" = \"query\" ] && [ \"$2\" = \"filetype\" ]; then\n  echo \"application/pdf; charset=binary\"\n  exit 0\nfi\nif [ \"$1\" = \"query\" ] && [ \"$2\" = \"default\" ]; then\n  if [ \"$3\" = \"application/pdf\" ]; then\n    echo \"org.gnome.Evince.desktop\"\n    exit 0\n  fi\n  if [ \"$3\" = \"inode/directory\" ]; then\n    echo \"kde4-dolphin.desktop\"\n    exit 0\n  fi\nfi\nexit 1\n",
        );

        let cfg = XdgResolverConfig {
            xdg_mime,
            xdg_settings: dir.path().join("missing-xdg-settings"),
            data_dirs: vec![data_dir],
            path_dirs: Vec::new(),
            home_dir: Some(home),
            timeout: Duration::from_secs(2),
        };

        // 1. Regular file via tilde expansion + MIME charset stripping.
        let pdf_app =
            default_file_app_with("~/docs/report.pdf", &cfg).expect("pdf handler should resolve");
        assert_eq!(pdf_app.name, "Document Viewer");
        assert_eq!(pdf_app.bundle_id.as_deref(), Some("org.gnome.Evince"));
        assert_eq!(pdf_app.path.as_deref(), Some("/usr/bin/evince"));
        assert!(pdf_app.matches_policy_rule("Document Viewer"));
        assert!(pdf_app.matches_policy_rule("org.gnome.Evince"));
        assert!(pdf_app.matches_policy_rule("evince"));

        // 2. Directory uses inode/directory directly and resolves subdirectory desktop ID.
        let dir_app =
            default_file_app_with("~/docs", &cfg).expect("directory handler should resolve");
        assert_eq!(dir_app.name, "Dolphin");
        assert_eq!(dir_app.bundle_id.as_deref(), Some("kde4-dolphin"));
        assert_eq!(dir_app.path.as_deref(), Some("/usr/bin/dolphin"));
        assert!(dir_app.matches_policy_rule("Dolphin"));
        assert!(dir_app.matches_policy_rule("kde4-dolphin"));
        assert!(dir_app.matches_policy_rule("dolphin"));

        // 3. Relative paths return None cleanly.
        assert!(default_file_app_with("relative/report.pdf", &cfg).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn xdg_queries_enforce_bounded_timeout_and_fail_safely_when_unavailable() {
        let dir = tempfile::tempdir().expect("tempdir");
        let slow_xdg_mime = write_script(dir.path(), "slow-xdg-mime", "#!/bin/sh\nsleep 5\n");
        let missing_tool = dir.path().join("does-not-exist");

        let slow_cfg = XdgResolverConfig {
            xdg_mime: slow_xdg_mime,
            xdg_settings: missing_tool.clone(),
            data_dirs: vec![dir.path().join("share")],
            path_dirs: Vec::new(),
            home_dir: Some(dir.path().to_path_buf()),
            timeout: Duration::from_millis(120),
        };

        let start = std::time::Instant::now();
        assert!(default_url_app_with("https://example.com", &slow_cfg).is_none());
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "timed-out xdg-mime must abort promptly (elapsed={:?})",
            start.elapsed()
        );

        let start_dir = std::time::Instant::now();
        assert!(
            default_file_app_with(dir.path().to_str().expect("utf8 path"), &slow_cfg).is_none()
        );
        assert!(
            start_dir.elapsed() < Duration::from_secs(2),
            "timed-out xdg-mime on directory must abort promptly (elapsed={:?})",
            start_dir.elapsed()
        );

        // Missing tools and missing .desktop entries return None cleanly.
        let missing_cfg = XdgResolverConfig {
            xdg_mime: missing_tool.clone(),
            xdg_settings: missing_tool,
            data_dirs: vec![dir.path().join("empty-share")],
            path_dirs: Vec::new(),
            home_dir: Some(dir.path().to_path_buf()),
            timeout: Duration::from_millis(200),
        };
        assert!(default_url_app_with("https://example.com", &missing_cfg).is_none());
        assert!(
            default_file_app_with(dir.path().to_str().expect("utf8 path"), &missing_cfg).is_none()
        );
    }

    #[cfg(unix)]
    #[test]
    fn linux_xdg_handlers_enforce_engine_deny_confirm_and_scoped_policies() {
        use std::sync::Arc;

        use desktop_core::mock::{MockBackend, MockConfirmOutcome};
        use desktop_core::{AuditLog, DesktopEngine, PolicyStore, SystemClock};
        use desktop_proto::{
            ActParams, ActionStep, PolicyConfig, RpcMethod, RpcResult, SessionStartParams,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let docs = dir.path().join("docs");
        fs::create_dir_all(&docs).expect("mkdir docs");
        let pdf = docs.join("notes.pdf");
        fs::write(&pdf, "%PDF-1.7").expect("write pdf");

        let data_dir = dir.path().join("share");
        write_desktop(
            &data_dir,
            "org.mozilla.firefox.desktop",
            "[Desktop Entry]\nType=Application\nName=Firefox\nExec=/usr/bin/firefox %u\n",
        );
        write_desktop(
            &data_dir,
            "org.gnome.Evince.desktop",
            "[Desktop Entry]\nType=Application\nName=Document Viewer\nExec=/usr/bin/evince %U\n",
        );
        write_desktop(
            &data_dir,
            "org.gnome.Nautilus.desktop",
            "[Desktop Entry]\nType=Application\nName=Files\nExec=/usr/bin/nautilus --new-window %U\n",
        );

        let xdg_mime = write_script(
            dir.path(),
            "xdg-mime",
            "#!/bin/sh\nif [ \"$1\" = \"query\" ] && [ \"$2\" = \"filetype\" ]; then\n  echo \"application/pdf\"\n  exit 0\nfi\nif [ \"$1\" = \"query\" ] && [ \"$2\" = \"default\" ]; then\n  case \"$3\" in\n    x-scheme-handler/https) echo \"org.mozilla.firefox.desktop\"; exit 0 ;;\n    application/pdf) echo \"org.gnome.Evince.desktop\"; exit 0 ;;\n    inode/directory) echo \"org.gnome.Nautilus.desktop\"; exit 0 ;;\n  esac\nfi\nexit 1\n",
        );

        let cfg = XdgResolverConfig {
            xdg_mime,
            xdg_settings: dir.path().join("missing-xdg-settings"),
            data_dirs: vec![data_dir],
            path_dirs: Vec::new(),
            home_dir: Some(dir.path().to_path_buf()),
            timeout: Duration::from_secs(2),
        };

        let pdf_str = pdf.to_str().expect("utf8 pdf").to_string();
        let docs_str = docs.to_str().expect("utf8 docs").to_string();
        let resolved_browser =
            default_url_app_with("https://example.com", &cfg).expect("browser resolved");
        let resolved_pdf = default_file_app_with(&pdf_str, &cfg).expect("pdf handler resolved");
        let resolved_dir = default_file_app_with(&docs_str, &cfg).expect("dir handler resolved");

        let clock = Arc::new(SystemClock);
        let backend = Arc::new(MockBackend::with_clock(clock.clone()));
        {
            let mut st = backend.state.lock().unwrap();
            st.non_macos = true;
            st.default_url_app = Some(resolved_browser);
            st.default_file_apps_by_path
                .insert(pdf_str.clone(), resolved_pdf);
            st.default_file_apps_by_path
                .insert(docs_str.clone(), resolved_dir);
        }

        let engine_dir = tempfile::tempdir().expect("engine dir");
        let engine = DesktopEngine::new(
            backend.clone(),
            clock,
            PolicyStore::new(engine_dir.path().join("policy.toml")),
            AuditLog::new(engine_dir.path()),
        );

        // 1. deny_apps blocks resolved Firefox, Evince, and Nautilus (reveal=true).
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    deny_apps: vec![
                        "org.mozilla.firefox".into(),
                        "evince".into(),
                        "Files".into(),
                    ],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        for step in [
            ActionStep::OpenUrl {
                url: "https://example.com".into(),
                confirm: false,
            },
            ActionStep::OpenFile {
                file_path: pdf_str.clone(),
                app: None,
                reveal: false,
                confirm: false,
            },
            ActionStep::OpenFile {
                file_path: pdf_str.clone(),
                app: None,
                reveal: true,
                confirm: false,
            },
        ] {
            let res = match engine
                .handle(
                    Some(1),
                    None,
                    Some("agent"),
                    RpcMethod::Act(ActParams {
                        steps: vec![step],
                        ..ActParams::default()
                    }),
                )
                .unwrap()
            {
                RpcResult::Act(r) => *r,
                other => panic!("expected Act, got {other:?}"),
            };
            assert_eq!(res.completed, 0);
            assert_eq!(res.error.unwrap().code, ErrorCode::PolicyDenied);
        }

        // 2. confirm_apps triggers confirmation for resolved handlers.
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig {
                    confirm_apps: vec!["org.gnome.Nautilus".into()],
                    ..PolicyConfig::default()
                }),
            )
            .unwrap();
        backend
            .state
            .lock()
            .unwrap()
            .scripted_confirm_outcomes
            .push_back(MockConfirmOutcome::Cancel);
        let cancelled = match engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: pdf_str.clone(),
                        app: None,
                        reveal: true,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(cancelled.completed, 0);
        assert_eq!(cancelled.steps[0].confirmed, Some(false));
        assert_eq!(cancelled.error.unwrap().code, ErrorCode::PolicyDenied);

        // 3. scoped_apps permits matching resolved Linux handlers and blocks out-of-scope ones.
        engine
            .handle(
                Some(1),
                None,
                Some("agent"),
                RpcMethod::PolicySet(PolicyConfig::default()),
            )
            .unwrap();
        let _ = engine.handle(Some(1), None, Some("agent"), RpcMethod::SessionEnd);
        engine
            .handle(
                Some(2),
                None,
                Some("scoped-agent"),
                RpcMethod::SessionStart(SessionStartParams {
                    reason: Some("allow browser and files".into()),
                    apps: Some(vec!["Firefox".into(), "nautilus".into()]),
                    ..SessionStartParams::default()
                }),
            )
            .unwrap();

        let url_ok = match engine
            .handle(
                Some(2),
                None,
                Some("scoped-agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenUrl {
                        url: "https://example.com".into(),
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(url_ok.completed, 1);

        let reveal_ok = match engine
            .handle(
                Some(2),
                None,
                Some("scoped-agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: pdf_str.clone(),
                        app: None,
                        reveal: true,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(reveal_ok.completed, 1);

        let pdf_out_of_scope = match engine
            .handle(
                Some(2),
                None,
                Some("scoped-agent"),
                RpcMethod::Act(ActParams {
                    steps: vec![ActionStep::OpenFile {
                        file_path: pdf_str,
                        app: None,
                        reveal: false,
                        confirm: false,
                    }],
                    ..ActParams::default()
                }),
            )
            .unwrap()
        {
            RpcResult::Act(r) => *r,
            other => panic!("expected Act, got {other:?}"),
        };
        assert_eq!(pdf_out_of_scope.completed, 0);
        assert_eq!(
            pdf_out_of_scope.error.unwrap().code,
            ErrorCode::PolicyDenied
        );
    }
}
