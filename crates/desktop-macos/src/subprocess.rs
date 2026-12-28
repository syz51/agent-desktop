//! Pure-safe bounded subprocess runner for macOS helper CLIs.
//!
//! Ensures external macOS tools (`/usr/bin/open`, `scutil`, `/usr/bin/osascript`) cannot wedge
//! `desktopd` RPC workers or `OnceLock` initialization when LaunchServices, `configd`, or a
//! headless AppleScript dialog stalls.

#![forbid(unsafe_code)]

use std::fmt;
use std::io::Read;
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use desktop_proto::{ErrorCode, RpcError};

/// Poll interval while waiting for a child process to exit before its deadline.
const CHILD_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Default per-stream capture cap (4 MiB) for bounded stdout/stderr draining.
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

/// Result of a subprocess that exited before its timeout deadline.
#[derive(Debug)]
pub struct SubprocessOutput {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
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

/// Run a configured [`Command`] with a bounded wall-clock timeout and default capture cap.
///
/// Sets `stdin` to `Stdio::null()`, drains `stdout` and `stderr` concurrently with a per-stream
/// memory cap of [`DEFAULT_MAX_OUTPUT_BYTES`], and kills + reaps the child on timeout or wait
/// error.
pub fn run_command_with_timeout(
    cmd: Command,
    timeout: Duration,
) -> Result<SubprocessOutput, SubprocessError> {
    run_command_with_timeout_capped(cmd, timeout, DEFAULT_MAX_OUTPUT_BYTES)
}

/// Run a configured [`Command`] with a bounded wall-clock timeout and explicit per-stream capture
/// cap.
///
/// - Sets `stdin(Stdio::null())` so the child never inherits or blocks on daemon stdin.
/// - Drains `stdout` and `stderr` concurrently on background threads so the OS pipe buffer can
///   never deadlock the child, retaining at most `max_bytes` per stream in memory.
/// - On timeout or wait error, kills and reaps the child (`kill` + `wait`) before returning.
pub fn run_command_with_timeout_capped(
    mut cmd: Command,
    timeout: Duration,
    max_bytes: usize,
) -> Result<SubprocessOutput, SubprocessError> {
    cmd.stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn().map_err(SubprocessError::Spawn)?;
    let pid = child.id();

    let stdout_handle = child
        .stdout
        .take()
        .map(|stdout| std::thread::spawn(move || drain_pipe(stdout, max_bytes)));
    let stderr_handle = child
        .stderr
        .take()
        .map(|stderr| std::thread::spawn(move || drain_pipe(stderr, max_bytes)));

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
    })
}

#[cfg(test)]
mod tests {
    use super::*;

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
        let out = run_command_with_timeout(cmd, Duration::from_secs(5))
            .expect("bounded capture should succeed");
        assert!(out.status.success());
        assert_eq!(out.stdout.len(), 128 * 1024);
        assert_eq!(out.stderr.len(), 128 * 1024);
        assert!(out.stdout.iter().all(|&b| b == b'o'));
        assert!(out.stderr.iter().all(|&b| b == b'e'));

        // Tighter cap drains the full 128 KiB without deadlock while keeping only 4 KiB.
        let mut cmd_capped = Command::new("/bin/sh");
        cmd_capped.args(["-c", script]);
        let capped = run_command_with_timeout_capped(cmd_capped, Duration::from_secs(5), 4096)
            .expect("capped capture should succeed without deadlocking");
        assert!(capped.status.success());
        assert_eq!(capped.stdout.len(), 4096);
        assert_eq!(capped.stderr.len(), 4096);
        assert!(capped.stdout.iter().all(|&b| b == b'o'));
        assert!(capped.stderr.iter().all(|&b| b == b'e'));
    }

    #[test]
    fn sets_stdin_to_null_so_stdin_reader_exits_immediately() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "cat"]);
        let out = run_command_with_timeout(cmd, Duration::from_secs(5))
            .expect("cat with null stdin should exit cleanly");
        assert!(out.status.success());
        assert!(out.stdout.is_empty());
        assert!(out.stderr.is_empty());
    }

    #[test]
    fn reports_non_zero_exit_status_and_stderr_cleanly() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "echo 'boom' >&2; exit 42"]);
        let out = run_command_with_timeout(cmd, Duration::from_secs(5))
            .expect("non-zero exit should return SubprocessOutput");
        assert!(!out.status.success());
        assert_eq!(out.status.code(), Some(42));
        assert_eq!(String::from_utf8_lossy(&out.stderr).trim(), "boom");
    }

    #[test]
    fn timeout_kills_and_reaps_stalled_child() {
        let mut cmd = Command::new("/bin/sh");
        cmd.args(["-c", "exec sleep 60"]);

        let start = Instant::now();
        let res = run_command_with_timeout(cmd, Duration::from_millis(150));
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

    #[test]
    fn timeout_rpc_error_sets_timeout_code_and_next_hint() {
        let err = timeout_rpc_error("/usr/bin/open", Duration::from_secs(15), "Retry.");
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.message.contains("/usr/bin/open"));
        assert!(err.message.contains("15000ms"));
        assert_eq!(err.next.as_deref(), Some("Retry."));
    }
}
