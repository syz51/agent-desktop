//! Pure-Rust bounded subprocess runner for Linux helper CLIs.
//!
//! Ensures external Wayland and X11 helpers (`grim`, `wl-paste`, `wl-copy`, `wtype`, `ydotool`,
//! `xclip`, `xsel`) cannot wedge `desktopd` when a clipboard owner stalls or a helper hangs.

use std::fmt;
use std::io::{Read, Write};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use desktop_proto::{ErrorCode, RpcError};

/// Poll interval while waiting for a child process to exit before its deadline.
const CHILD_POLL_INTERVAL: Duration = Duration::from_millis(10);

/// Poll interval for the detached launcher child reaper while any tracked child is still alive.
const REAPER_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Retry budget for Linux's transient `ETXTBSY` (`ExecutableFileBusy`) when spawning a newly
/// written executable concurrently with another thread's `fork()`/`spawn()`.
const SPAWN_ETXTBSY_MAX_RETRIES: usize = 20;
const SPAWN_ETXTBSY_RETRY_DELAY: Duration = Duration::from_millis(5);

fn retry_on_etxtbsy<T>(
    max_retries: usize,
    retry_delay: Duration,
    mut op: impl FnMut() -> std::io::Result<T>,
) -> std::io::Result<T> {
    let mut attempts = 0;
    loop {
        match op() {
            Ok(val) => return Ok(val),
            Err(err)
                if err.kind() == std::io::ErrorKind::ExecutableFileBusy
                    && attempts < max_retries =>
            {
                attempts += 1;
                std::thread::sleep(retry_delay);
            }
            Err(err) => return Err(err),
        }
    }
}

/// Spawn `cmd`, retrying briefly on Linux's transient `ETXTBSY` (`ExecutableFileBusy`).
///
/// On Linux, a concurrent `fork()`/`spawn()` on another thread can briefly inherit an open
/// writable file descriptor (even with `O_CLOEXEC`) until the forked child completes `execve()`,
/// causing an immediate `execve()` of a freshly written script or binary to fail with `ETXTBSY`.
pub(crate) fn spawn_with_etxtbsy_retry(cmd: &mut Command) -> std::io::Result<Child> {
    retry_on_etxtbsy(SPAWN_ETXTBSY_MAX_RETRIES, SPAWN_ETXTBSY_RETRY_DELAY, || {
        cmd.spawn()
    })
}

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

    let mut child = spawn_with_etxtbsy_retry(&mut cmd).map_err(SubprocessError::Spawn)?;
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

/// Pure-safe reaper for detached launcher child processes (`open_app`, `open_url`, `open_file`).
///
/// Reaps exited children promptly using at most one lazily spawned background thread per reaper
/// instance. While no tracked children are alive, the worker thread parks on a [`Condvar`] with
/// zero polling; on [`Drop`], it sweeps already-exited children and joins the worker thread
/// immediately without blocking on still-running detached applications.
pub struct ChildReaper {
    inner: Arc<ReaperInner>,
    worker: Mutex<Option<JoinHandle<()>>>,
    poll_interval: Duration,
}

struct ReaperInner {
    state: Mutex<ReaperState>,
    cvar: Condvar,
}

struct ReaperState {
    children: Vec<Child>,
    shutdown: bool,
    worker_started: bool,
    #[cfg(test)]
    worker_spawns: usize,
}

impl Default for ChildReaper {
    fn default() -> Self {
        Self::new()
    }
}

impl ChildReaper {
    /// Create a reaper using the default poll interval ([`REAPER_POLL_INTERVAL`]).
    #[must_use]
    pub fn new() -> Self {
        Self::with_poll_interval(REAPER_POLL_INTERVAL)
    }

    /// Create a reaper with a custom poll interval (clamped to at least 1 ms).
    #[must_use]
    pub fn with_poll_interval(poll_interval: Duration) -> Self {
        Self {
            inner: Arc::new(ReaperInner {
                state: Mutex::new(ReaperState {
                    children: Vec::new(),
                    shutdown: false,
                    worker_started: false,
                    #[cfg(test)]
                    worker_spawns: 0,
                }),
                cvar: Condvar::new(),
            }),
            worker: Mutex::new(None),
            poll_interval: poll_interval.max(Duration::from_millis(1)),
        }
    }

    /// Register a spawned detached [`Child`] to be reaped once it exits.
    ///
    /// If the child has already exited, it is reaped synchronously without spawning a worker.
    pub fn register(&self, mut child: Child) {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Err(err) => {
                tracing::debug!(
                    pid = child.id(),
                    %err,
                    "detached child try_wait failed before registration"
                );
                return;
            }
            Ok(None) => {}
        }

        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
        sweep_exited(&mut state.children);
        if state.shutdown {
            return;
        }
        state.children.push(child);
        let should_spawn = !state.worker_started;
        if should_spawn {
            state.worker_started = true;
        }
        self.inner.cvar.notify_one();
        drop(state);

        if should_spawn {
            let inner = Arc::clone(&self.inner);
            let poll_interval = self.poll_interval;
            match std::thread::Builder::new()
                .name("desktop-linux-reaper".into())
                .spawn(move || reaper_loop(&inner, poll_interval))
            {
                Ok(handle) => {
                    #[cfg(test)]
                    {
                        let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                        state.worker_spawns += 1;
                    }
                    let mut worker = self.worker.lock().unwrap_or_else(|e| e.into_inner());
                    *worker = Some(handle);
                }
                Err(err) => {
                    tracing::warn!(%err, "failed to spawn detached child reaper thread");
                    let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
                    state.worker_started = false;
                }
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn pending_count(&self) -> usize {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .children
            .len()
    }

    #[cfg(test)]
    pub(crate) fn worker_spawn_count(&self) -> usize {
        self.inner
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .worker_spawns
    }
}

impl Drop for ChildReaper {
    fn drop(&mut self) {
        {
            let mut state = self.inner.state.lock().unwrap_or_else(|e| e.into_inner());
            sweep_exited(&mut state.children);
            state.shutdown = true;
            self.inner.cvar.notify_all();
        }
        if let Some(handle) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = handle.join();
        }
    }
}

fn sweep_exited(children: &mut Vec<Child>) {
    children.retain_mut(|child| match child.try_wait() {
        Ok(None) => true,
        Ok(Some(_)) => false,
        Err(err) => {
            tracing::debug!(pid = child.id(), %err, "detached child try_wait failed");
            false
        }
    });
}

fn reaper_loop(inner: &ReaperInner, poll_interval: Duration) {
    let mut state = inner.state.lock().unwrap_or_else(|e| e.into_inner());
    loop {
        sweep_exited(&mut state.children);
        if state.shutdown {
            break;
        }
        if state.children.is_empty() {
            state = inner.cvar.wait(state).unwrap_or_else(|e| e.into_inner());
        } else {
            let (guard, _) = inner
                .cvar
                .wait_timeout(state, poll_interval)
                .unwrap_or_else(|e| e.into_inner());
            state = guard;
        }
    }
}

#[cfg(test)]
fn parse_proc_stat_state(stat: &str) -> Option<char> {
    let (_, after_comm) = stat.rsplit_once(')')?;
    after_comm.trim_start().chars().next()
}

/// Inspect a process's single-character state (e.g. `'Z'` for zombie), or `None` once reaped.
///
/// On Linux this reads `/proc/<pid>/stat` directly without spawning `ps`, avoiding unnecessary
/// `fork()` churn in parallel tests.
#[cfg(all(test, target_os = "linux"))]
pub(crate) fn process_state_for_test(pid: u32) -> Option<char> {
    let stat = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_proc_stat_state(&stat)
}

#[cfg(all(test, unix, not(target_os = "linux")))]
pub(crate) fn process_state_for_test(pid: u32) -> Option<char> {
    let ps = Command::new("ps")
        .args(["-o", "stat=", "-p", &pid.to_string()])
        .output()
        .expect("run ps");
    if !ps.status.success() {
        return None;
    }
    let stat = String::from_utf8_lossy(&ps.stdout);
    stat.trim().chars().next()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    fn assert_pid_reaped(pid: u32) {
        let state = process_state_for_test(pid);
        assert!(
            state.is_none(),
            "child pid {pid} should be killed and reaped, state={state:?}"
        );
    }

    #[test]
    fn retry_on_etxtbsy_recovers_exhausts_and_propagates_other_errors() {
        let mut attempts = 0;
        let recovered = retry_on_etxtbsy(5, Duration::ZERO, || {
            attempts += 1;
            if attempts < 3 {
                Err(std::io::Error::new(
                    std::io::ErrorKind::ExecutableFileBusy,
                    "text file busy",
                ))
            } else {
                Ok("spawned")
            }
        })
        .expect("should recover after transient ETXTBSY");
        assert_eq!(recovered, "spawned");
        assert_eq!(attempts, 3);

        let mut exhausted_attempts = 0;
        let exhausted = retry_on_etxtbsy::<()>(2, Duration::ZERO, || {
            exhausted_attempts += 1;
            Err(std::io::Error::new(
                std::io::ErrorKind::ExecutableFileBusy,
                "still busy",
            ))
        })
        .expect_err("should stop after max retries");
        assert_eq!(exhausted.kind(), std::io::ErrorKind::ExecutableFileBusy);
        assert_eq!(exhausted_attempts, 3);

        let mut other_attempts = 0;
        let other = retry_on_etxtbsy::<()>(5, Duration::ZERO, || {
            other_attempts += 1;
            Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "missing binary",
            ))
        })
        .expect_err("non-ETXTBSY error must fail immediately");
        assert_eq!(other.kind(), std::io::ErrorKind::NotFound);
        assert_eq!(other_attempts, 1);
    }

    #[test]
    fn parse_proc_stat_state_handles_normal_and_parenthesized_comm() {
        assert_eq!(
            parse_proc_stat_state("1234 (sh) Z 1 1234 1234 0 -1 0\n"),
            Some('Z')
        );
        assert_eq!(
            parse_proc_stat_state("5678 (my (weird) proc) S 1 2 3\n"),
            Some('S')
        );
        assert_eq!(parse_proc_stat_state("malformed"), None);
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

    #[cfg(unix)]
    fn wait_for_reaper_and_pid(reaper: &ChildReaper, pids: &[u32], timeout: Duration) {
        let deadline = Instant::now() + timeout;
        loop {
            let all_reaped = reaper.pending_count() == 0
                && pids
                    .iter()
                    .all(|&pid| process_state_for_test(pid).is_none());
            if all_reaped {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "timed out waiting for reaper to reap pids={pids:?} (pending={})",
                reaper.pending_count()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    #[cfg(unix)]
    #[test]
    fn child_reaper_reaps_exited_children_with_single_worker_thread() {
        let reaper = ChildReaper::with_poll_interval(Duration::from_millis(20));

        // 1. An already-exited child is reaped synchronously without spawning a worker thread.
        let quick = Command::new("/bin/sh")
            .args(["-c", "exit 0"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn quick child");
        let quick_pid = quick.id();
        let wait_deadline = Instant::now() + Duration::from_secs(2);
        while Instant::now() < wait_deadline {
            if process_state_for_test(quick_pid) == Some('Z') {
                break;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        reaper.register(quick);
        assert_eq!(reaper.pending_count(), 0);
        assert_eq!(reaper.worker_spawn_count(), 0);
        assert_pid_reaped(quick_pid);

        // 2. First wave of live children spawns exactly one background reaper thread.
        let mut wave1_pids = Vec::new();
        for _ in 0..4 {
            let child = Command::new("/bin/sh")
                .args(["-c", "sleep 0.05; exit 0"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn wave1 child");
            wave1_pids.push(child.id());
            reaper.register(child);
        }
        wait_for_reaper_and_pid(&reaper, &wave1_pids, Duration::from_secs(3));
        assert_eq!(reaper.worker_spawn_count(), 1);

        // 3. Second wave after worker parks on empty queue reuses the same single worker thread.
        let mut wave2_pids = Vec::new();
        for _ in 0..2 {
            let child = Command::new("/bin/sh")
                .args(["-c", "sleep 0.05; exit 0"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .expect("spawn wave2 child");
            wave2_pids.push(child.id());
            reaper.register(child);
        }
        wait_for_reaper_and_pid(&reaper, &wave2_pids, Duration::from_secs(3));
        assert_eq!(reaper.worker_spawn_count(), 1);
    }

    #[cfg(unix)]
    #[test]
    fn child_reaper_drop_does_not_block_on_still_running_child() {
        let reaper = ChildReaper::with_poll_interval(Duration::from_millis(20));
        let child = Command::new("/bin/sh")
            .args(["-c", "exec sleep 30"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn long-lived child");
        let pid = child.id();
        reaper.register(child);
        assert_eq!(reaper.pending_count(), 1);

        let start = Instant::now();
        drop(reaper);
        let elapsed = start.elapsed();

        let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();

        assert!(
            elapsed < Duration::from_secs(1),
            "dropping ChildReaper must not block on still-running detached children, took {elapsed:?}"
        );
    }
}
