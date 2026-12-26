use std::collections::HashMap;
use std::fmt;
use std::io::Read;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::process::{Command, Output, Stdio};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use desktop_proto::is_tailscale_ip;

const WHOIS_CACHE_TTL: Duration = Duration::from_secs(300);
const TAILSCALE_CLI_TIMEOUT: Duration = Duration::from_secs(3);
const CHILD_POLL_INTERVAL: Duration = Duration::from_millis(10);
const MAX_CLI_OUTPUT_BYTES: usize = 4 * 1024 * 1024;

#[derive(Debug)]
enum SubprocessError {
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

/// Drain a child pipe to EOF so the OS pipe buffer can never fill and deadlock the child,
/// while bounding retained memory to `MAX_CLI_OUTPUT_BYTES`.
fn drain_pipe<R: Read>(mut reader: R) -> Vec<u8> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 8192];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if out.len() < MAX_CLI_OUTPUT_BYTES {
                    let keep = (MAX_CLI_OUTPUT_BYTES - out.len()).min(n);
                    out.extend_from_slice(&chunk[..keep]);
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    out
}

/// Run a subprocess with a bounded wall-clock timeout, draining stdout and stderr concurrently
/// to prevent pipe deadlocks and killing + reaping the child on timeout or wait failure.
fn run_command_with_timeout(
    program: &Path,
    args: &[&str],
    timeout: Duration,
) -> Result<Output, SubprocessError> {
    let mut child = Command::new(program)
        .args(args)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(SubprocessError::Spawn)?;
    let pid = child.id();

    let stdout_handle = child
        .stdout
        .take()
        .map(|stdout| std::thread::spawn(move || drain_pipe(stdout)));
    let stderr_handle = child
        .stderr
        .take()
        .map(|stderr| std::thread::spawn(move || drain_pipe(stderr)));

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

    Ok(Output {
        status,
        stdout,
        stderr,
    })
}

/// Locate the local `tailscale` CLI binary on macOS or Linux.
#[must_use]
pub fn find_tailscale_bin() -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            let cand = dir.join("tailscale");
            if cand.is_file() {
                return Some(cand);
            }
        }
    }
    for candidate in [
        "/opt/homebrew/bin/tailscale",
        "/usr/local/bin/tailscale",
        "/usr/bin/tailscale",
        "/Applications/Tailscale.app/Contents/MacOS/Tailscale",
    ] {
        let p = Path::new(candidate);
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    None
}

/// Detect this machine's Tailscale IPv4 address (`100.64.0.0/10`).
///
/// Scans OS network interfaces first (`ifconfig` on macOS, `ip -4 addr` on Linux) so detection
/// works reliably inside LaunchAgents and locked sessions without talking to Tailscale's GUI XPC;
/// falls back to `tailscale ip -4`.
pub fn detect_tailscale_ipv4() -> Result<IpAddr, String> {
    if let Some(ip) = detect_tailscale_ipv4_from_interfaces() {
        return Ok(ip);
    }

    let bin = find_tailscale_bin().ok_or_else(|| {
        "no 100.64.0.0/10 Tailscale interface found and tailscale CLI is unavailable".to_string()
    })?;
    detect_tailscale_ipv4_from_cli(&bin, TAILSCALE_CLI_TIMEOUT)
}

fn detect_tailscale_ipv4_from_cli(bin: &Path, timeout: Duration) -> Result<IpAddr, String> {
    let out = match run_command_with_timeout(bin, &["ip", "-4"], timeout) {
        Ok(out) => out,
        Err(
            err @ SubprocessError::TimedOut {
                timeout: elapsed,
                pid,
            },
        ) => {
            tracing::warn!(
                bin = %bin.display(),
                pid,
                timeout_ms = elapsed.as_millis(),
                "tailscale ip -4 timed out"
            );
            return Err(format!("run {} ip -4: {err}", bin.display()));
        }
        Err(err) => return Err(format!("run {} ip -4: {err}", bin.display())),
    };
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(format!("tailscale ip -4 failed: {}", err.trim()));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    let ip_str = stdout
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .ok_or_else(|| "tailscale ip -4 returned no address".to_string())?;
    let ip: IpAddr = ip_str
        .parse()
        .map_err(|err| format!("parse tailscale ip {ip_str:?}: {err}"))?;
    if !is_tailscale_ip(ip) {
        return Err(format!(
            "tailscale ip -4 returned non-Tailscale address {ip}"
        ));
    }
    Ok(ip)
}

fn detect_tailscale_ipv4_from_interfaces() -> Option<IpAddr> {
    #[cfg(target_os = "macos")]
    {
        let out = run_command_with_timeout(Path::new("/sbin/ifconfig"), &[], TAILSCALE_CLI_TIMEOUT)
            .ok()?;
        if !out.status.success() {
            return None;
        }
        parse_ifconfig_tailscale_ipv4(&String::from_utf8_lossy(&out.stdout))
    }
    #[cfg(not(target_os = "macos"))]
    {
        let out = run_command_with_timeout(
            Path::new("ip"),
            &["-4", "-o", "addr", "show"],
            TAILSCALE_CLI_TIMEOUT,
        )
        .ok()?;
        if !out.status.success() {
            return None;
        }
        parse_ip_addr_tailscale_ipv4(&String::from_utf8_lossy(&out.stdout))
    }
}

/// Extract the first `100.64.0.0/10` IPv4 address from BSD/macOS `ifconfig` output.
#[must_use]
pub fn parse_ifconfig_tailscale_ipv4(output: &str) -> Option<IpAddr> {
    for line in output.lines() {
        let trimmed = line.trim_start();
        if let Some(rest) = trimmed.strip_prefix("inet ")
            && let Some(token) = rest.split_whitespace().next()
            && let Ok(ip) = token.parse::<IpAddr>()
            && is_tailscale_ip(ip)
        {
            return Some(ip);
        }
    }
    None
}

/// Extract the first `100.64.0.0/10` IPv4 address from Linux `ip -4 -o addr show` output.
#[must_use]
pub fn parse_ip_addr_tailscale_ipv4(output: &str) -> Option<IpAddr> {
    for line in output.lines() {
        let mut tokens = line.split_whitespace();
        while let Some(tok) = tokens.next() {
            if tok == "inet"
                && let Some(cidr) = tokens.next()
                && let Some(ip_str) = cidr.split('/').next()
                && let Ok(ip) = ip_str.parse::<IpAddr>()
                && is_tailscale_ip(ip)
            {
                return Some(ip);
            }
        }
    }
    None
}

/// Caches `tailscale whois` peer verification so hot-path remote RPC adds 0 ms overhead.
pub struct TailscaleWhoisCache {
    self_user_id: Mutex<Option<i64>>,
    verified: Mutex<HashMap<IpAddr, Instant>>,
}

impl Default for TailscaleWhoisCache {
    fn default() -> Self {
        Self::new()
    }
}

impl TailscaleWhoisCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            self_user_id: Mutex::new(None),
            verified: Mutex::new(HashMap::new()),
        }
    }

    /// Fast non-blocking check whether `peer_ip` is already verified in the TTL cache.
    #[must_use]
    pub fn is_verified_cached(&self, peer_ip: IpAddr) -> bool {
        if peer_ip.is_loopback() {
            return true;
        }
        if !is_tailscale_ip(peer_ip) {
            return false;
        }
        let guard = self.verified.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(&peer_ip).is_some_and(|exp| Instant::now() < *exp)
    }

    /// Pre-populate `self_user_id` off the request hot path at daemon startup so the first cold
    /// `verify_peer` call avoids spawning a second `tailscale status --json` subprocess.
    pub fn prewarm_self_user_id(&self) {
        if let Some(bin) = find_tailscale_bin() {
            let _ = self.self_user_id(&bin, TAILSCALE_CLI_TIMEOUT);
        }
    }

    /// Verify that a Tailscale peer IP is in the Tailscale CGNAT/ULA range (or loopback) and,
    /// when `tailscale whois` is reachable, belongs to our own Tailscale user.
    pub fn verify_peer(&self, peer_ip: IpAddr) -> Result<(), String> {
        let bin = find_tailscale_bin();
        self.verify_peer_with_bin(peer_ip, bin.as_deref(), TAILSCALE_CLI_TIMEOUT)
    }

    fn verify_peer_with_bin(
        &self,
        peer_ip: IpAddr,
        bin: Option<&Path>,
        timeout: Duration,
    ) -> Result<(), String> {
        if peer_ip.is_loopback() {
            return Ok(());
        }
        if !is_tailscale_ip(peer_ip) {
            return Err(format!("peer {peer_ip} is not a Tailscale IP"));
        }

        // Fast path: check 5-minute TTL cache.
        {
            let guard = self.verified.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(exp) = guard.get(&peer_ip)
                && Instant::now() < *exp
            {
                return Ok(());
            }
        }

        // Best-effort `tailscale whois` check; if the macOS GUI CLI is unreachable from a
        // LaunchAgent (`Tailscale.CLIError`) or times out when tailscaled/XPC is stalled,
        // fall back cleanly to Tailscale WireGuard IP + mandatory 256-bit bearer token auth.
        if let Some(bin) = bin {
            let peer_ip_str = peer_ip.to_string();
            match run_command_with_timeout(bin, &["whois", "--json", &peer_ip_str], timeout) {
                Ok(out) => {
                    if out.status.success()
                        && let Ok(whois) = serde_json::from_slice::<serde_json::Value>(&out.stdout)
                    {
                        let peer_user = whois
                            .pointer("/UserProfile/ID")
                            .and_then(serde_json::Value::as_i64)
                            .or_else(|| {
                                whois
                                    .pointer("/Node/User")
                                    .and_then(serde_json::Value::as_i64)
                            });
                        if let Some(p_uid) = peer_user
                            && let Some(my_uid) = self.self_user_id(bin, timeout)
                            && p_uid != my_uid
                        {
                            return Err(format!(
                                "Tailscale peer {peer_ip} belongs to user {p_uid}, not local user {my_uid}"
                            ));
                        }
                    } else {
                        let stderr = String::from_utf8_lossy(&out.stderr);
                        tracing::debug!(
                            %peer_ip,
                            stderr = stderr.trim(),
                            "tailscale whois unavailable in LaunchAgent context; relying on Tailscale IP + bearer token"
                        );
                    }
                }
                Err(SubprocessError::TimedOut {
                    timeout: elapsed,
                    pid,
                }) => {
                    tracing::warn!(
                        %peer_ip,
                        bin = %bin.display(),
                        pid,
                        timeout_ms = elapsed.as_millis(),
                        "tailscale whois timed out; relying on Tailscale IP + bearer token"
                    );
                }
                Err(err) => {
                    tracing::debug!(
                        %peer_ip,
                        bin = %bin.display(),
                        error = %err,
                        "tailscale whois failed to execute; relying on Tailscale IP + bearer token"
                    );
                }
            }
        }

        self.verified
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(peer_ip, Instant::now() + WHOIS_CACHE_TTL);
        Ok(())
    }

    fn self_user_id(&self, bin: &Path, timeout: Duration) -> Option<i64> {
        {
            let guard = self.self_user_id.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(cached) = *guard {
                return Some(cached);
            }
        }
        // Only cache a resolved user ID so a transient boot-time or timeout failure (e.g.
        // Tailscale not yet ready or XPC stalled after wake) retries on later verification
        // rather than disabling checks.
        let out = match run_command_with_timeout(bin, &["status", "--json"], timeout) {
            Ok(out) => out,
            Err(SubprocessError::TimedOut {
                timeout: elapsed,
                pid,
            }) => {
                tracing::warn!(
                    bin = %bin.display(),
                    pid,
                    timeout_ms = elapsed.as_millis(),
                    "tailscale status --json timed out; relying on Tailscale IP + bearer token"
                );
                return None;
            }
            Err(err) => {
                tracing::debug!(
                    bin = %bin.display(),
                    error = %err,
                    "tailscale status --json failed to execute; relying on Tailscale IP + bearer token"
                );
                return None;
            }
        };
        if !out.status.success() {
            return None;
        }
        let uid = serde_json::from_slice::<serde_json::Value>(&out.stdout)
            .ok()
            .and_then(|v| {
                v.pointer("/Self/UserID")
                    .and_then(serde_json::Value::as_i64)
            });
        if let Some(id) = uid {
            *self.self_user_id.lock().unwrap_or_else(|e| e.into_inner()) = Some(id);
        }
        uid
    }
}

#[cfg(test)]
mod tests {
    use std::net::Ipv4Addr;

    use super::*;

    #[test]
    fn parses_ifconfig_and_ip_addr_tailscale_ipv4() {
        let mac_sample = "\
en0: flags=8863<UP,BROADCAST,SMART,RUNNING,SIMPLEX,MULTICAST> mtu 1500
\tinet 192.168.1.42 netmask 0xffffff00 broadcast 192.168.1.255
utun4: flags=8051<UP,POINTOPOINT,RUNNING,MULTICAST> mtu 1280
\tinet 100.101.202.5 --> 100.101.202.5 netmask 0xffffffff
";
        assert_eq!(
            parse_ifconfig_tailscale_ipv4(mac_sample),
            Some(IpAddr::V4(Ipv4Addr::new(100, 101, 202, 5)))
        );

        let linux_sample = "\
1: lo    inet 127.0.0.1/8 scope host lo
2: eth0  inet 10.0.0.5/24 brd 10.0.0.255 scope global eth0
3: tailscale0 inet 100.64.12.34/32 scope global tailscale0
";
        assert_eq!(
            parse_ip_addr_tailscale_ipv4(linux_sample),
            Some(IpAddr::V4(Ipv4Addr::new(100, 64, 12, 34)))
        );
    }

    #[test]
    fn whois_cache_fast_path_recognizes_loopback_and_rejects_uncached_peers() {
        let cache = TailscaleWhoisCache::new();
        assert!(cache.is_verified_cached(IpAddr::V4(Ipv4Addr::LOCALHOST)));
        assert!(!cache.is_verified_cached(IpAddr::V4(Ipv4Addr::new(100, 64, 1, 2))));
        assert!(!cache.is_verified_cached(IpAddr::V4(Ipv4Addr::new(192, 168, 1, 10))));
    }

    #[cfg(unix)]
    fn write_executable_script(dir: &Path, name: &str, body: &str) -> PathBuf {
        use std::os::unix::fs::PermissionsExt;

        let path = dir.join(name);
        std::fs::write(&path, body).expect("write test script");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod test script");
        path
    }

    #[cfg(unix)]
    #[test]
    fn run_command_with_timeout_captures_stdout_and_stderr_without_pipe_deadlock() {
        // Write 128 KiB (>64 KiB OS pipe buffer) interleaved to both stdout and stderr.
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
        let out = run_command_with_timeout(
            Path::new("/bin/sh"),
            &["-c", script],
            Duration::from_secs(5),
        )
        .expect("fast command should succeed");
        assert!(out.status.success());
        assert_eq!(out.stdout.len(), 128 * 1024);
        assert_eq!(out.stderr.len(), 128 * 1024);
        assert!(out.stdout.iter().all(|&b| b == b'o'));
        assert!(out.stderr.iter().all(|&b| b == b'e'));
    }

    #[cfg(unix)]
    #[test]
    fn run_command_with_timeout_kills_and_reaps_timed_out_child() {
        let start = Instant::now();
        let res = run_command_with_timeout(
            Path::new("/bin/sh"),
            &["-c", "exec sleep 60"],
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

        // Confirm the timed-out child is neither still running nor left as a zombie (`Z`).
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
    fn detect_tailscale_ipv4_from_cli_handles_success_and_timeout() {
        let dir = tempfile::tempdir().expect("tempdir");
        let ok_bin = write_executable_script(
            dir.path(),
            "fake-tailscale-ok",
            "#!/bin/sh\necho '100.101.102.103'\n",
        );
        let ip = detect_tailscale_ipv4_from_cli(&ok_bin, Duration::from_secs(2))
            .expect("valid tailscale ip");
        assert_eq!(ip, IpAddr::V4(Ipv4Addr::new(100, 101, 102, 103)));

        let slow_bin = write_executable_script(
            dir.path(),
            "fake-tailscale-slow",
            "#!/bin/sh\nexec sleep 60\n",
        );
        let start = Instant::now();
        let err = detect_tailscale_ipv4_from_cli(&slow_bin, Duration::from_millis(150))
            .expect_err("stalled tailscale ip -4 should time out");
        assert!(err.contains("timed out"), "unexpected error: {err}");
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "detect_tailscale_ipv4_from_cli did not return promptly"
        );
    }

    #[cfg(unix)]
    #[test]
    fn verify_peer_enforces_user_mismatch_and_falls_back_on_timeout() {
        let dir = tempfile::tempdir().expect("tempdir");
        let peer_mismatch = IpAddr::V4(Ipv4Addr::new(100, 64, 10, 2));
        let peer_match = IpAddr::V4(Ipv4Addr::new(100, 64, 10, 3));
        let peer_whois_timeout = IpAddr::V4(Ipv4Addr::new(100, 64, 10, 4));
        let peer_status_timeout = IpAddr::V4(Ipv4Addr::new(100, 64, 10, 5));

        let working_bin = write_executable_script(
            dir.path(),
            "fake-tailscale-working",
            r#"#!/bin/sh
case "$1" in
  whois)
    if [ "$3" = "100.64.10.2" ]; then
      echo '{"UserProfile":{"ID":2002}}'
    else
      echo '{"UserProfile":{"ID":1001}}'
    fi
    ;;
  status)
    echo '{"Self":{"UserID":1001}}'
    ;;
esac
"#,
        );

        let whois_timeout_bin = write_executable_script(
            dir.path(),
            "fake-tailscale-whois-timeout",
            r#"#!/bin/sh
if [ "$1" = "whois" ]; then
  exec sleep 60
fi
echo '{"Self":{"UserID":1001}}'
"#,
        );

        let status_timeout_bin = write_executable_script(
            dir.path(),
            "fake-tailscale-status-timeout",
            r#"#!/bin/sh
if [ "$1" = "status" ]; then
  exec sleep 60
fi
echo '{"UserProfile":{"ID":2002}}'
"#,
        );

        // 1. Mismatch rejection is preserved when whois + status succeed, and peer is not cached.
        let cache = TailscaleWhoisCache::new();
        let err = cache
            .verify_peer_with_bin(peer_mismatch, Some(&working_bin), Duration::from_secs(2))
            .expect_err("mismatched peer user must be rejected");
        assert!(
            err.contains("belongs to user 2002, not local user 1001"),
            "unexpected mismatch error: {err}"
        );
        assert!(!cache.is_verified_cached(peer_mismatch));

        // 2. Matching peer user succeeds and populates TTL cache.
        cache
            .verify_peer_with_bin(peer_match, Some(&working_bin), Duration::from_secs(2))
            .expect("matching peer user should be accepted");
        assert!(cache.is_verified_cached(peer_match));

        // 3. Timeout in `tailscale whois` falls back cleanly within bounded time.
        let start = Instant::now();
        cache
            .verify_peer_with_bin(
                peer_whois_timeout,
                Some(&whois_timeout_bin),
                Duration::from_millis(150),
            )
            .expect("whois timeout should fall back to Tailscale IP + bearer token");
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "whois timeout blocked too long"
        );
        assert!(cache.is_verified_cached(peer_whois_timeout));

        // 4. Timeout in `tailscale status --json` (self_user_id) falls back cleanly and does
        // not poison self_user_id cache so subsequent checks still enforce user mismatch.
        let fresh_cache = TailscaleWhoisCache::new();
        let start = Instant::now();
        fresh_cache
            .verify_peer_with_bin(
                peer_status_timeout,
                Some(&status_timeout_bin),
                Duration::from_millis(150),
            )
            .expect("status timeout should fall back cleanly");
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "status timeout blocked too long"
        );
        let err = fresh_cache
            .verify_peer_with_bin(peer_mismatch, Some(&working_bin), Duration::from_secs(2))
            .expect_err("subsequent peer check should retry self_user_id and reject mismatch");
        assert!(err.contains("belongs to user 2002, not local user 1001"));
    }
}
