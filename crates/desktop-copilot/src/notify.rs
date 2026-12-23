//! Non-blocking native OS notifications for `desktop-copilot`.
//!
//! Uses strict argv-only process invocation (zero shell interpolation, strict
//! text sanitization) so Copilot, `ThreadWatcher`, and `ReminderScheduler` can
//! ping the user cleanly without stealing keyboard focus or disrupting HUD chat.

use std::ffi::OsString;
use std::process::{Command, Stdio};

use desktop_proto::sanitize_text;
use serde::{Deserialize, Serialize};

use crate::types::CopilotError;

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

/// Build strict argv arguments for Linux `notify-send` (`--` stops option parsing).
#[must_use]
pub fn build_linux_notify_send_args(notif: &SanitizedNotification) -> Vec<OsString> {
    let body = match &notif.subtitle {
        Some(sub) => format!("{sub}\n{}", notif.body),
        None => notif.body.clone(),
    };
    vec![
        OsString::from("--app-name=AgentDesktop Copilot"),
        OsString::from("--"),
        OsString::from(&notif.title),
        OsString::from(body),
    ]
}

/// Send a non-blocking native OS notification banner using safe argv-only invocation.
///
/// On macOS uses `/usr/bin/osascript` with `on run argv`; on Linux attempts
/// `notify-send` cleanly; returns a structured [`OsNotificationResult`] without
/// ever executing a shell.
pub fn send_os_notification(
    req: &NotificationRequest,
) -> Result<OsNotificationResult, CopilotError> {
    let clean = sanitize_notification(req)?;

    #[cfg(target_os = "macos")]
    {
        let args = build_macos_osascript_args(&clean);
        let output = Command::new("/usr/bin/osascript")
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
            .map_err(|err| {
                CopilotError::Cli(format!("failed running /usr/bin/osascript: {err}"))
            })?;
        if output.status.success() {
            Ok(OsNotificationResult {
                delivered: true,
                backend: "macos_osascript".to_string(),
                warning: None,
            })
        } else {
            let stderr = sanitize_text(&String::from_utf8_lossy(&output.stderr), 200);
            Ok(OsNotificationResult {
                delivered: false,
                backend: "macos_osascript".to_string(),
                warning: Some(if stderr.is_empty() {
                    format!("osascript exited with {}", output.status)
                } else {
                    format!("osascript exited with {}: {stderr}", output.status)
                }),
            })
        }
    }

    #[cfg(target_os = "linux")]
    {
        let args = build_linux_notify_send_args(&clean);
        match Command::new("notify-send")
            .args(&args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .output()
        {
            Ok(output) if output.status.success() => Ok(OsNotificationResult {
                delivered: true,
                backend: "linux_notify_send".to_string(),
                warning: None,
            }),
            Ok(output) => {
                let stderr = sanitize_text(&String::from_utf8_lossy(&output.stderr), 200);
                Ok(OsNotificationResult {
                    delivered: false,
                    backend: "linux_notify_send".to_string(),
                    warning: Some(if stderr.is_empty() {
                        format!("notify-send exited with {}", output.status)
                    } else {
                        format!("notify-send exited with {}: {stderr}", output.status)
                    }),
                })
            }
            Err(err) => Ok(OsNotificationResult {
                delivered: false,
                backend: "linux_notify_send".to_string(),
                warning: Some(format!("notify-send unavailable: {err}")),
            }),
        }
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = clean;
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
}
