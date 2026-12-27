//! Pure-Rust bounded subprocess runner for Linux helper CLIs.
//!
//! Ensures external Wayland and X11 helpers (`grim`, `wl-paste`, `wl-copy`, `wtype`, `ydotool`,
//! `xclip`, `xsel`) cannot wedge `desktopd` when a clipboard owner stalls or a helper hangs.

use std::fmt;
use std::io::{Read, Write};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use desktop_proto::{ErrorCode, RpcError};

/// Poll interval while waiting for a child process to exit before its deadline.
const CHILD_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Default per-stream capture cap (4 MiB) for bounded stdout/stderr draining.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

/// Capture cap for clipboard text reads (`wl-paste`, `xclip -o`, `xsel -ob`).
pub const CLIPBOARD_MAX_OUTPUT_BYTES: usize = 16 * 1024 * 1024;

/// Capture cap for screenshot PNG output from `grim`.
pub const GRIM_MAX_OUTPUT_BYTES: usize = 64 * 1024 * 1024;

/// Controls how stdout and stderr are wired for a bounded subprocess.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    /// Pipe and drain stdout and stderr concurrently to EOF so the OS pipe buffer can never
    /// deadlock the child, retaining at most `max_bytes` per stream in memory.
    Capture { max_bytes: usize },
    /// Redirect stdout and stderr to `Stdio::null()`.
    ///
    /// Required for clipboard-write helpers (`wl-copy`, `xclip -i`, `xsel -i`) that fork a
    /// background selection-owner process: piped stdout/stderr would be inherited by the
    /// background fork and block EOF draining until timeout.
    Null,
}

/// Result of a subprocess that exited before its timeout deadline.
#[derive(Debug)]
pub struct SubprocessOutput {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
    /// Error encountered while writing optional `stdin_bytes` to the child, if any.
    pub stdin_error: Option<std::io::Error>,
}

/// Failure executing or bounding a helper subprocess.
#[derive(Debug)]
pub enum SubprocessError {
    Spawn(std::io::Error),
    Wait(std::io::Error),
    TimedOut { timeout: Duration, pid: u32 },
}

impl fmt::Display for SubprocessError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Spawn(err) => write!(f, "spawn failed: {err}"),
            Self::Wait(err) => write!(f, "wait failed: {err}"),
            Self::TimedOut { timeout, .. } => {
                write!(f, "timed out after {}ms", timeout.as_millis())
            }
        }
    }
}

impl std::error::Error for SubprocessError {}

/// Build a standardized [`ErrorCode::Timeout`] [`RpcError`] with an actionable `next` hint.
#[must_use]
pub fn timeout_rpc_error(tool: &str, timeout: Duration, next: impl Into<String>) -> RpcError {
    RpcError::with_next(
        ErrorCode::Timeout,
        format!("{tool} timed out after {}ms", timeout.as_millis()),
        next,
    )
}

/// Drain a child pipe to EOF so the OS pipe buffer can never fill and deadlock the child,
/// while bounding retained memory to `max_bytes`.
fn drain_pipe<R: Read>(mut reader: R, max_bytes: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if out.len() < max_bytes {
                    let keep = (max_bytes - out.len()).min(n);
                    out.extend_from_slice(&chunk[..keep]);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    out
}

/// Run a configured [`Command`] with a bounded wall-clock timeout.
///
/// - `stdin_bytes`: if `Some`, pipes stdin and writes bytes on a background thread (closing the
///   pipe on completion) so a stalled child that refuses to read stdin cannot deadlock the
///   timeout loop even when input exceeds the OS pipe buffer. If `None`, sets `Stdio::null()`.
/// - `output_mode`: either drains bounded stdout/stderr concurrently or sets both to
///   `Stdio::null()` (preventing forked clipboard-owner children from holding pipes open).
/// - On timeout or wait error, kills and reaps the child (`kill` + `wait`) before returning.
pub fn run_command_with_timeout(
    mut cmd: Command,
    stdin_bytes: Option<&[u8]>,
    output_mode: OutputMode,
    timeout: Duration,
) -> Result<SubprocessOutput, SubprocessError> {
    if stdin_bytes.is_some() {
        cmd.stdin(Stdio::piped());
    } else {
        cmd.stdin(Stdio::null());
    }

    match output_mode {
        OutputMode::Capture { .. } => {
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        }
        OutputMode::Null => {
            cmd.stdout(Stdio::null()).stderr(Stdio::null());
        }
    }

    let mut child = cmd.spawn().map_err(SubprocessError::Spawn)?;
    let pid = child.id();

    let stdin_handle = stdin_bytes.and_then(|bytes| {
        child.stdin.take().map(|mut stdin| {
            let owned = bytes.to_vec();
            std::thread::spawn(move || stdin.write_all(&owned).err())
        })
    });

    let (stdout_handle, stderr_handle) = match output_mode {
        OutputMode::Capture { max_bytes } => (
            child
                .stdout
                .take()
                .map(|stdout| std::thread::spawn(move || drain_pipe(stdout, max_bytes))),
            child
                .stderr
                .take()
                .map(|stderr| std::thread::spawn(move || drain_pipe(stderr, max_bytes))),
        ),
        OutputMode::Null => (None, None),
    };

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                let now = Instant::now();
                if now >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(SubprocessError::TimedOut { timeout, pid });
                }
                std::thread::sleep(
                    CHILD_POLL_INTERVAL.min(deadline.saturating_duration_since(now)),
                );
            }
            Err(err) => {
                let _ = child.kill();
                let _ = child.wait();
                return Err(SubprocessError::Wait(err));
            }
        }
    };

    let stdin_error = stdin_handle.and_then(|handle| handle.join().ok().flatten());
    let stdout = stdout_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();
    let stderr = stderr_handle
        .and_then(|handle| handle.join().ok())
        .unwrap_or_default();

    Ok(SubprocessOutput {
        status,
        stdout,
        stderr,
        stdin_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    fn assert_pid_reaped(pid: u32) {
        let pid_str = pid.to_string();
        let ps = Command::new("ps")
            .args(["-o", "stat=", "-p", &pid_str])
            .output()
            .expect("run ps");
        let stat = String::from_utf8_lossy(&ps.stdout);
        assert!(
            !ps.status.success() || stat.trim().is_empty(),
            "child pid {pid} should be killed and reaped, ps stat={stat:?}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn captures_stdout_and_stderr_without_pipe_deadlock_and_bounds_memory() {
        // Emit 128 KiB (>64 KiB OS pipe buffer) interleaved to stdout and stderr,
        // and verify draining completes without deadlock while capping retained output.
        let script = r#"
o64='oooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooooo'
e64='eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee'
oblock="$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64$o64"
eblock="$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64$e64"
i=0
while [ "$i" -lt 128 ]; do
    printf '%s' "$oblock"
    printf '%s' "$eblock" >&2
    i=$((i + 1))
done
"#;
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", script]);
        let out = run_command_with_timeout(
            cmd,
            None,
            OutputMode::Capture {
                max_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            },
            Duration::from_secs(5),
        )
        .expect("bounded capture should succeed");
        assert!(out.status.success());
        assert!(out.stdin_error.is_none());
        assert_eq!(out.stdout.len(), 128 * 1024);
        assert_eq!(out.stderr.len(), 128 * 1024);
        assert!(out.stdout.iter().all(|&b| b == b'o'));
        assert!(out.stderr.iter().all(|&b| b == b'e'));

        // Tighter cap drains the full 128 KiB without deadlock while keeping only 4 KiB.
        let mut cmd_capped = Command::new("/bin/sh");
        cmd_capped.args(["-c", script]);
        let capped = run_command_with_timeout(
            cmd_capped,
            None,
            OutputMode::Capture { max_bytes: 4096 },
            Duration::from_secs(5),
        )
        .expect("capped capture should succeed without deadlocking");
        assert!(capped.status.success());
        assert_eq!(capped.stdout.len(), 4096);
        assert_eq!(capped.stderr.len(), 4096);
    }

    #[cfg(unix)]
    #[test]
    fn delivers_stdin_and_passes_custom_env_vars() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "printf '%s:' \"$CUSTOM_ENV_TEST\"; cat"])
            .env("CUSTOM_ENV_TEST", "hello-env");
        let out = run_command_with_timeout(
            cmd,
            Some(b"payload-from-stdin"),
            OutputMode::Capture {
                max_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            },
            Duration::from_secs(5),
        )
        .expect("stdin delivery should succeed");
        assert!(out.status.success());
        assert!(out.stdin_error.is_none());
        assert_eq!(out.stdout, b"hello-env:payload-from-stdin");
    }

    #[cfg(unix)]
    #[test]
    fn reports_non_zero_exit_status_cleanly() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "echo 'boom' >&2; exit 42"]);
        let out = run_command_with_timeout(
            cmd,
            None,
            OutputMode::Capture {
                max_bytes: DEFAULT_MAX_OUTPUT_BYTES,
            },
            Duration::from_secs(5),
        )
        .expect("non-zero exit should return SubprocessOutput");
        assert!(!out.status.success());
        assert_eq!(out.status.code(), Some(42));
        assert_eq!(String::from_utf8_lossy(&out.stderr).trim(), "boom");
    }

    #[cfg(unix)]
    #[test]
    fn timeout_kills_and_reaps_stalled_child_even_with_large_unread_stdin() {
        // Send 256 KiB (>64 KiB pipe buffer) to a child that never reads stdin;
        // the background stdin writer ensures the timeout loop is never blocked.
        let large_stdin = vec![b'x'; 256 * 1024];
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "exec sleep 60"]);

        let start = Instant::now();
        let res = run_command_with_timeout(
            cmd,
            Some(&large_stdin),
            OutputMode::Null,
            Duration::from_millis(150),
        );
        let elapsed = start.elapsed();

        let pid = match res {
            Err(SubprocessError::TimedOut { pid, .. }) => pid,
            other => panic!("expected TimedOut, got {other:?}"),
        };
        assert!(
            elapsed < Duration::from_secs(2),
            "timeout should bound wait time, took {elapsed:?}"
        );
        assert_pid_reaped(pid);
    }

    #[cfg(unix)]
    #[test]
    fn null_output_mode_does_not_hang_when_clipboard_writer_forks_background_owner() {
        // Simulates `wl-copy` / `xclip -i` / `xsel -i`: reads stdin to EOF, writes it out,
        // spawns a long-lived background child inheriting stdout/stderr, and exits 0.
        let dir = tempfile::tempdir().expect("tempdir");
        let clip_file = dir.path().join("clip.txt");
        let bg_pid_file = dir.path().join("bg.pid");

        let mut cmd = Command::new("/bin/sh");
        cmd.args([
            "-c",
            "cat > \"$CLIP_FILE\"; sleep 30 </dev/null & echo $! > \"$BG_PID_FILE\"; exit 0",
        ])
        .env("CLIP_FILE", &clip_file)
        .env("BG_PID_FILE", &bg_pid_file);

        let start = Instant::now();
        let out = run_command_with_timeout(
            cmd,
            Some(b"clipboard-data"),
            OutputMode::Null,
            Duration::from_secs(3),
        )
        .expect("forking clipboard writer should exit immediately with Stdio::null()");
        let elapsed = start.elapsed();

        // Clean up the simulated background selection owner so tests leave no stray sleep process.
        if let Ok(bg_pid) = std::fs::read_to_string(&bg_pid_file) {
            let trimmed = bg_pid.trim();
            if !trimmed.is_empty() {
                let _ = Command::new("kill").args(["-9", trimmed]).status();
            }
        }

        assert!(out.status.success());
        assert!(out.stdin_error.is_none());
        assert!(
            elapsed < Duration::from_secs(2),
            "OutputMode::Null must not wait on background child, took {elapsed:?}"
        );
        assert_eq!(
            std::fs::read_to_string(&clip_file).expect("read clip file"),
            "clipboard-data"
        );
    }
}
