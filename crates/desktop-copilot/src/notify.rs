//! Non-blocking native OS notifications for `desktop-copilot`.
//!
//! Uses strict argv-only process invocation (zero shell interpolation, strict
//! text sanitization) so Copilot, `ThreadWatcher`, and `ReminderScheduler` can
//! ping the user cleanly without stealing keyboard focus or disrupting HUD chat.

use std::ffi::OsString;
use std::io::Read as _;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use desktop_proto::sanitize_text;
use serde::{Deserialize, Serialize};

use crate::types::CopilotError;

const NOTIFY_COMMAND_TIMEOUT: Duration = Duration::from_secs(5);
const NOTIFY_POLL_INTERVAL: Duration = Duration::from_millis(25);

/// Maximum sanitized character length for a notification title.
pub const MAX_NOTIFY_TITLE_CHARS: usize = 120;
/// Maximum sanitized character length for a notification subtitle.
pub const MAX_NOTIFY_SUBTITLE_CHARS: usize = 120;
/// Maximum sanitized character length for a notification body.
pub const MAX_NOTIFY_BODY_CHARS: usize = 400;

/// Default macOS notification chime name used when `sound == true`.
pub const DEFAULT_MACOS_NOTIFY_SOUND: &str = "Glass";

/// Validated notification payload for native OS delivery and optional HUD badge/toast.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotificationRequest {
    pub title: String,
    pub body: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subtitle: Option<String>,
    #[serde(default)]
    pub sound: bool,
    /// Show a brief non-activating HUD toast banner if the HUD daemon is running.
    #[serde(default)]
    pub toast: bool,
    /// Increment the HUD menu-bar unread badge if the HUD is currently hidden.
    #[serde(default = "default_true")]
    pub badge: bool,
}

const fn default_true() -> bool {
    true
}

/// Sanitized notification fields ready for argv-only OS delivery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizedNotification {
    pub title: String,
    pub body: String,
    pub subtitle: Option<String>,
    pub sound: bool,
}

/// Outcome of attempting native OS notification delivery.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OsNotificationResult {
    pub delivered: bool,
    pub backend: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warning: Option<String>,
}

/// Validate and sanitize a [`NotificationRequest`], rejecting empty title/body.
pub fn sanitize_notification(
    req: &NotificationRequest,
) -> Result<SanitizedNotification, CopilotError> {
    let title = sanitize_text(req.title.trim(), MAX_NOTIFY_TITLE_CHARS);
    let body = sanitize_text(req.body.trim(), MAX_NOTIFY_BODY_CHARS);
    if title.is_empty() && body.is_empty() {
        return Err(CopilotError::InvalidInput(
            "notification requires a non-empty title or body".into(),
        ));
    }
    let title = if title.is_empty() {
        "Copilot".to_string()
    } else {
        title
    };
    let body = if body.is_empty() { title.clone() } else { body };
    let subtitle = req
        .subtitle
        .as_deref()
        .map(|s| sanitize_text(s.trim(), MAX_NOTIFY_SUBTITLE_CHARS))
        .filter(|s| !s.is_empty());

    Ok(SanitizedNotification {
        title,
        body,
        subtitle,
        sound: req.sound,
    })
}

/// Build strict argv arguments for macOS `/usr/bin/osascript` using `on run argv`
/// so user text is NEVER interpolated into AppleScript source or a shell.
#[must_use]
pub fn build_macos_osascript_args(notif: &SanitizedNotification) -> Vec<OsString> {
    let mut display_stmt =
        String::from("display notification (item 1 of argv) with title (item 2 of argv)");
    if notif.subtitle.is_some() {
        display_stmt.push_str(" subtitle (item 3 of argv)");
    }
    if notif.sound {
        display_stmt.push_str(&format!(" sound name \"{DEFAULT_MACOS_NOTIFY_SOUND}\""));
    }

    let mut args = vec![
        OsString::from("-e"),
        OsString::from("on run argv"),
        OsString::from("-e"),
        OsString::from(display_stmt),
        OsString::from("-e"),
        OsString::from("end run"),
        OsString::from("--"),
        OsString::from(&notif.body),
        OsString::from(&notif.title),
    ];
    if let Some(sub) = &notif.subtitle {
        args.push(OsString::from(sub));
    }
    args
}

fn escape_pango_markup(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Build strict argv arguments for Linux `notify-send` (`--` stops option parsing
/// and Pango/XML markup characters in body/subtitle are escaped).
#[must_use]
pub fn build_linux_notify_send_args(notif: &SanitizedNotification) -> Vec<OsString> {
    let body = match &notif.subtitle {
        Some(sub) => format!(
            "{}\n{}",
            escape_pango_markup(sub),
            escape_pango_markup(&notif.body)
        ),
        None => escape_pango_markup(&notif.body),
    };
    vec![
        OsString::from("--app-name=AgentDesktop Copilot"),
        OsString::from("--"),
        OsString::from(&notif.title),
        OsString::from(body),
    ]
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
enum NotifySubprocessOutcome {
    Success,
    Failed {
        exit_code: Option<i32>,
        stderr: String,
    },
    TimedOut,
    Cancelled,
    Spawn(std::io::Error),
}

#[cfg(any(target_os = "macos", target_os = "linux"))]
fn run_bounded_notify_subprocess(
    program: &str,
    args: &[OsString],
    timeout: Duration,
    cancel: Option<&AtomicBool>,
) -> NotifySubprocessOutcome {
    let mut child = match Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(child) => child,
        Err(err) => return NotifySubprocessOutcome::Spawn(err),
    };

    let deadline = Instant::now() + timeout;
    let status = loop {
        if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            let _ = child.kill();
            let _ = child.wait();
            return NotifySubprocessOutcome::Cancelled;
        }
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return NotifySubprocessOutcome::TimedOut;
                }
                std::thread::sleep(
                    NOTIFY_POLL_INTERVAL.min(deadline.saturating_duration_since(now)),
                );
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return NotifySubprocessOutcome::Spawn(err);
            }
        }
    };

    if status.success() {
        return NotifySubprocessOutcome::Success;
    }

    let mut stderr_buf = Vec::new();
    if let Some(stderr) = child.stderr.take() {
        let _ = stderr.take(4096).read_to_end(&mut stderr_buf);
    }
    NotifySubprocessOutcome::Failed {
        exit_code: status.code(),
        stderr: sanitize_text(&String::from_utf8_lossy(&stderr_buf), 200),
    }
}

/// Send a non-blocking native OS notification banner using safe argv-only invocation.
///
/// On macOS uses `/usr/bin/osascript` with `on run argv`; on Linux attempts
/// `notify-send` cleanly with bounded subprocess timeout; returns a structured
/// [`OsNotificationResult`] without ever executing a shell.
pub fn send_os_notification(
    req: &NotificationRequest,
) -> Result<OsNotificationResult, CopilotError> {
    send_os_notification_with_cancel(req, None)
}

/// Variant of [`send_os_notification`] supporting cooperative cancellation during
/// HUD daemon shutdown.
pub fn send_os_notification_with_cancel(
    req: &NotificationRequest,
    cancel: Option<&AtomicBool>,
) -> Result<OsNotificationResult, CopilotError> {
    let clean = sanitize_notification(req)?;

    #[cfg(target_os = "macos")]
    {
        let args = build_macos_osascript_args(&clean);
        match run_bounded_notify_subprocess(
            "/usr/bin/osascript",
            &args,
            NOTIFY_COMMAND_TIMEOUT,
            cancel,
        ) {
            NotifySubprocessOutcome::Success => Ok(OsNotificationResult {
                delivered: true,
                backend: "macos_osascript".to_string(),
                warning: None,
            }),
            NotifySubprocessOutcome::TimedOut => Ok(OsNotificationResult {
                delivered: false,
                backend: "macos_osascript".to_string(),
                warning: Some(format!(
                    "osascript timed out after {}s",
                    NOTIFY_COMMAND_TIMEOUT.as_secs()
                )),
            }),
            NotifySubprocessOutcome::Cancelled => Ok(OsNotificationResult {
                delivered: false,
                backend: "macos_osascript".to_string(),
                warning: Some("osascript notification cancelled".to_string()),
            }),
            NotifySubprocessOutcome::Failed { exit_code, stderr } => {
                let code = exit_code.map_or_else(|| "signal".to_string(), |c| c.to_string());
                Ok(OsNotificationResult {
                    delivered: false,
                    backend: "macos_osascript".to_string(),
                    warning: Some(if stderr.is_empty() {
                        format!("osascript exited with {code}")
                    } else {
                        format!("osascript exited with {code}: {stderr}")
                    }),
                })
            }
            NotifySubprocessOutcome::Spawn(err) => Err(CopilotError::Cli(format!(
                "failed running /usr/bin/osascript: {err}"
            ))),
        }
    }

    #[cfg(target_os = "linux")]
    {
        let args = build_linux_notify_send_args(&clean);
        match run_bounded_notify_subprocess("notify-send", &args, NOTIFY_COMMAND_TIMEOUT, cancel) {
            NotifySubprocessOutcome::Success => Ok(OsNotificationResult {
                delivered: true,
                backend: "linux_notify_send".to_string(),
                warning: None,
            }),
            NotifySubprocessOutcome::TimedOut => Ok(OsNotificationResult {
                delivered: false,
                backend: "linux_notify_send".to_string(),
                warning: Some(format!(
                    "notify-send timed out after {}s",
                    NOTIFY_COMMAND_TIMEOUT.as_secs()
                )),
            }),
            NotifySubprocessOutcome::Cancelled => Ok(OsNotificationResult {
                delivered: false,
                backend: "linux_notify_send".to_string(),
                warning: Some("notify-send notification cancelled".to_string()),
            }),
            NotifySubprocessOutcome::Failed { exit_code, stderr } => {
                let code = exit_code.map_or_else(|| "signal".to_string(), |c| c.to_string());
                Ok(OsNotificationResult {
                    delivered: false,
                    backend: "linux_notify_send".to_string(),
                    warning: Some(if stderr.is_empty() {
                        format!("notify-send exited with {code}")
                    } else {
                        format!("notify-send exited with {code}: {stderr}")
                    }),
                })
            }
            NotifySubprocessOutcome::Spawn(err) => Ok(OsNotificationResult {
                delivered: false,
                backend: "linux_notify_send".to_string(),
                warning: Some(format!("notify-send unavailable: {err}")),
            }),
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (clean, cancel);
        Ok(OsNotificationResult {
            delivered: false,
            backend: "unsupported".to_string(),
            warning: Some("native OS notifications are not supported on this platform".to_string()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_notification_strips_control_chars_and_validates_non_empty() {
        let empty = NotificationRequest {
            title: "   ".into(),
            body: "\n\t".into(),
            subtitle: None,
            sound: false,
            toast: false,
            badge: true,
        };
        assert!(matches!(
            sanitize_notification(&empty),
            Err(CopilotError::InvalidInput(_))
        ));

        let tricky = NotificationRequest {
            title: "PR \"#71\" \u{202E}ready\nnow".into(),
            body: "do shell script \"rm -rf /\" \t ok".into(),
            subtitle: Some("repo: agent-desktop\r\n".into()),
            sound: true,
            toast: false,
            badge: true,
        };
        let clean = sanitize_notification(&tricky).expect("valid notification");
        assert!(!clean.title.contains('\u{202E}'));
        assert!(!clean.title.contains('\n'));
        assert_eq!(clean.subtitle.as_deref(), Some("repo: agent-desktop"));

        let args = build_macos_osascript_args(&clean);
        let strs: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        // Verify AppleScript code never embeds user text; user text only appears after `--`.
        let sep_idx = strs.iter().position(|s| s == "--").expect("argv separator");
        for code_arg in &strs[..sep_idx] {
            assert!(!code_arg.contains("rm -rf"));
            assert!(!code_arg.contains("#71"));
        }
        assert_eq!(strs[sep_idx + 1], clean.body);
        assert_eq!(strs[sep_idx + 2], clean.title);
        assert_eq!(strs[sep_idx + 3], "repo: agent-desktop");
        assert!(strs.iter().any(|s| s.contains("sound name \"Glass\"")));

        let linux_args = build_linux_notify_send_args(&clean);
        let linux_strs: Vec<String> = linux_args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(linux_strs[1], "--");
        assert_eq!(linux_strs[2], clean.title);
        assert!(linux_strs[3].contains("repo: agent-desktop"));
    }

    #[test]
    fn notification_request_defaults_to_silent_and_omits_macos_sound_clause() {
        let req: NotificationRequest = serde_json::from_str(
            r#"{"title":"T3 thread settled","body":"All checks passed","subtitle":"agent-desktop"}"#,
        )
        .expect("deserialize minimal NotificationRequest");
        assert!(!req.sound);
        assert!(!req.toast);
        assert!(req.badge);

        let clean = sanitize_notification(&req).expect("valid silent notification");
        assert!(!clean.sound);

        let args = build_macos_osascript_args(&clean);
        let strs: Vec<String> = args
            .iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert!(strs.iter().all(|s| !s.contains("sound name")));
        assert!(strs.iter().all(|s| !s.contains(DEFAULT_MACOS_NOTIFY_SOUND)));
        let sep_idx = strs.iter().position(|s| s == "--").expect("argv separator");
        assert_eq!(strs[sep_idx + 1], "All checks passed");
        assert_eq!(strs[sep_idx + 2], "T3 thread settled");
        assert_eq!(strs[sep_idx + 3], "agent-desktop");
    }
}
