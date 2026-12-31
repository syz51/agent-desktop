//! Regression tests for `packaging/macos/build-app.sh` signing and LaunchAgent reload logic.
//!
//! These tests source `packaging/macos/build-app.sh` under `bash` with fake `codesign` and
//! `launchctl` shims on `PATH`, so they exercise the real shell helper functions on both macOS
//! and Linux CI.

#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{Duration, Instant};

use tempfile::TempDir;

const LABEL: &str = "com.syz.agent-desktop-copilot";
const UID_NUM: &str = "501";
const SERVICE: &str = "gui/501/com.syz.agent-desktop-copilot";
// Generous default command timeout (~2s at 10ms poll interval) so normal non-hanging
// mock launchctl invocations do not hit false timeouts under CI CPU contention.
const DEFAULT_TIMEOUT_POLLS: u32 = 200;
// Bounded timeout (~500ms at 10ms poll interval) for tests that intentionally hang
// `launchctl kickstart` and assert prompt termination (<5s).
const HANGING_TIMEOUT_POLLS: u32 = 50;

fn build_app_script_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../packaging/macos/build-app.sh")
        .canonicalize()
        .expect("packaging/macos/build-app.sh must exist")
}

struct MockLaunchctlHarness {
    dir: TempDir,
    bin_dir: PathBuf,
    log_path: PathBuf,
    plist_path: PathBuf,
}

impl MockLaunchctlHarness {
    fn new(launchctl_body: &str) -> Self {
        let dir = tempfile::tempdir().expect("create tempdir");
        let bin_dir = dir.path().join("bin");
        fs::create_dir_all(&bin_dir).expect("create mock bin dir");
        let log_path = dir.path().join("launchctl.log");
        let plist_path = dir.path().join(format!("{LABEL}.plist"));
        fs::write(&plist_path, "<plist/>").expect("write dummy plist");

        let launchctl_path = bin_dir.join("launchctl");
        let script = format!(
            "#!/usr/bin/env bash\nset -euo pipefail\nSTATE_DIR=\"{}\"\nLOG_FILE=\"{}\"\nprintf '%s\\n' \"$*\" >> \"$LOG_FILE\"\n{launchctl_body}\n",
            dir.path().display(),
            log_path.display()
        );
        fs::write(&launchctl_path, script).expect("write fake launchctl");
        fs::set_permissions(&launchctl_path, fs::Permissions::from_mode(0o755))
            .expect("chmod fake launchctl");

        Self {
            dir,
            bin_dir,
            log_path,
            plist_path,
        }
    }

    fn run_reload(&self) -> (Output, Duration) {
        self.run_reload_with_timeout_polls(DEFAULT_TIMEOUT_POLLS)
    }

    fn run_reload_with_timeout_polls(&self, timeout_polls: u32) -> (Output, Duration) {
        let script_path = build_app_script_path();
        let existing_path = std::env::var("PATH").unwrap_or_default();
        let test_path = format!("{}:{existing_path}", self.bin_dir.display());
        let cmd_body = format!(
            "source \"{}\" && reload_launch_agent \"{UID_NUM}\" \"{LABEL}\" \"{}\"",
            script_path.display(),
            self.plist_path.display()
        );

        let started = Instant::now();
        let output = Command::new("bash")
            .arg("-c")
            .arg(cmd_body)
            .env("PATH", test_path)
            .env("AGENT_DESKTOP_LAUNCHCTL_POLL_INTERVAL", "0.01")
            .env("AGENT_DESKTOP_BOOTOUT_WAIT_POLLS", "20")
            .env("AGENT_DESKTOP_START_WAIT_POLLS", "5")
            .env(
                "AGENT_DESKTOP_LAUNCHCTL_TIMEOUT_POLLS",
                timeout_polls.to_string(),
            )
            .output()
            .expect("spawn bash for reload_launch_agent");
        (output, started.elapsed())
    }

    fn calls(&self) -> Vec<String> {
        fs::read_to_string(&self.log_path)
            .unwrap_or_default()
            .lines()
            .map(ToOwned::to_owned)
            .collect()
    }

    fn write_state(&self, name: &str, value: &str) {
        fs::write(self.dir.path().join(name), value).expect("write state file");
    }
}

#[test]
fn build_app_help_exits_cleanly() {
    let output = Command::new("bash")
        .arg(build_app_script_path())
        .arg("--help")
        .output()
        .expect("run build-app.sh --help");
    assert!(
        output.status.success(),
        "expected --help to succeed, stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("--copilot"), "stdout={stdout}");
}

#[test]
fn reload_already_running_agent_bootouts_bootstraps_and_skips_kickstart() {
    let harness = MockLaunchctlHarness::new(
        r#"
case "$1" in
    print)
        state="$(cat "$STATE_DIR/state")"
        case "$state" in
            running_old)
                printf '%s = {\n\tstate = running\n\tpid = 1111\n}\n' "$2"
                ;;
            unloading_1)
                echo "unloading_2" > "$STATE_DIR/state"
                printf '%s = {\n\tstate = terminating\n\tpid = 1111\n}\n' "$2"
                ;;
            unloading_2)
                echo "unloaded" > "$STATE_DIR/state"
                printf 'Could not find service "%s" in domain\n' "$2" >&2
                exit 113
                ;;
            unloaded)
                printf 'Could not find service "%s" in domain\n' "$2" >&2
                exit 113
                ;;
            running_new)
                printf '%s = {\n\tstate = running\n\tpid = 2222\n}\n' "$2"
                ;;
        esac
        ;;
    bootout)
        echo "unloading_1" > "$STATE_DIR/state"
        exit 36
        ;;
    bootstrap)
        echo "running_new" > "$STATE_DIR/state"
        ;;
    kickstart)
        echo "unexpected kickstart call: $*" >&2
        exit 99
        ;;
esac
"#,
    );
    harness.write_state("state", "running_old");

    let (output, elapsed) = harness.run_reload();
    assert!(
        output.status.success(),
        "reload should succeed; stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        elapsed < Duration::from_secs(5),
        "reload took unexpectedly long: {elapsed:?}"
    );

    let calls = harness.calls();
    assert!(
        calls.iter().any(|c| c == &format!("bootout {SERVICE}")),
        "expected bootout call, calls={calls:?}"
    );
    assert!(
        calls
            .iter()
            .any(|c| c.starts_with(&format!("bootstrap gui/{UID_NUM} "))),
        "expected bootstrap call, calls={calls:?}"
    );
    assert!(
        !calls.iter().any(|c| c.starts_with("kickstart")),
        "must not call kickstart/-k when RunAtLoad starts the bootstrapped agent; calls={calls:?}"
    );
}

#[test]
fn reload_unloaded_agent_bootstraps_without_bootout_or_kickstart() {
    let harness = MockLaunchctlHarness::new(
        r#"
case "$1" in
    print)
        state="$(cat "$STATE_DIR/state")"
        if [[ "$state" == "running_new" ]]; then
            printf '%s = {\n\tstate = running\n\tpid = 3333\n}\n' "$2"
        else
            printf 'Could not find service "%s" in domain\n' "$2" >&2
            exit 113
        fi
        ;;
    bootout)
        echo "unexpected bootout call" >&2
        exit 98
        ;;
    bootstrap)
        echo "running_new" > "$STATE_DIR/state"
        ;;
    kickstart)
        echo "unexpected kickstart call" >&2
        exit 99
        ;;
esac
"#,
    );
    harness.write_state("state", "unloaded");

    let (output, _) = harness.run_reload();
    assert!(
        output.status.success(),
        "reload should succeed; stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let calls = harness.calls();
    assert!(!calls.iter().any(|c| c.starts_with("bootout")));
    assert!(!calls.iter().any(|c| c.starts_with("kickstart")));
    assert!(
        calls
            .iter()
            .any(|c| c.starts_with(&format!("bootstrap gui/{UID_NUM} ")))
    );
}

#[test]
fn reload_falls_back_to_non_destructive_kickstart_when_run_at_load_does_not_start() {
    let harness = MockLaunchctlHarness::new(
        r#"
case "$1" in
    print)
        state="$(cat "$STATE_DIR/state")"
        case "$state" in
            unloaded)
                exit 113
                ;;
            waiting)
                printf '%s = {\n\tstate = waiting\n}\n' "$2"
                ;;
            running_after_ks)
                printf '%s = {\n\tstate = running\n\tpid = 4444\n}\n' "$2"
                ;;
        esac
        ;;
    bootstrap)
        echo "waiting" > "$STATE_DIR/state"
        ;;
    kickstart)
        if [[ "$2" == "-k" ]]; then
            echo "must not pass -k to fallback kickstart" >&2
            exit 97
        fi
        echo "running_after_ks" > "$STATE_DIR/state"
        ;;
esac
"#,
    );
    harness.write_state("state", "unloaded");

    let (output, _) = harness.run_reload();
    assert!(
        output.status.success(),
        "fallback kickstart should succeed; stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let calls = harness.calls();
    assert!(
        calls.iter().any(|c| c == &format!("kickstart {SERVICE}")),
        "expected non-destructive kickstart call, calls={calls:?}"
    );
    assert!(
        !calls.iter().any(|c| c.contains("kickstart -k")),
        "must never invoke kickstart -k, calls={calls:?}"
    );
}

#[test]
fn reload_bounds_hanging_kickstart_and_succeeds_when_agent_is_running() {
    let harness = MockLaunchctlHarness::new(
        r#"
case "$1" in
    print)
        state="$(cat "$STATE_DIR/state")"
        case "$state" in
            unloaded)
                exit 113
                ;;
            waiting)
                printf '%s = {\n\tstate = waiting\n}\n' "$2"
                ;;
            running_despite_hang)
                printf '%s = {\n\tstate = running\n\tpid = 5555\n}\n' "$2"
                ;;
        esac
        ;;
    bootstrap)
        echo "waiting" > "$STATE_DIR/state"
        ;;
    kickstart)
        # Agent becomes healthy, while launchctl kickstart itself hangs.
        echo "running_despite_hang" > "$STATE_DIR/state"
        exec sleep 30
        ;;
esac
"#,
    );
    harness.write_state("state", "unloaded");

    let (output, elapsed) = harness.run_reload_with_timeout_polls(HANGING_TIMEOUT_POLLS);
    assert!(
        output.status.success(),
        "timed-out kickstart with healthy running agent should succeed; stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        elapsed < Duration::from_secs(5),
        "hanging kickstart must be bounded quickly, took {elapsed:?}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("timed out, but the LaunchAgent is running"),
        "expected timeout warning, stderr={stderr}"
    );
}

#[test]
fn reload_bounds_hanging_kickstart_and_fails_when_agent_is_not_running() {
    let harness = MockLaunchctlHarness::new(
        r#"
case "$1" in
    print)
        state="$(cat "$STATE_DIR/state")"
        if [[ "$state" == "unloaded" ]]; then
            exit 113
        fi
        printf '%s = {\n\tstate = not running\n}\n' "$2"
        ;;
    bootstrap)
        echo "stuck" > "$STATE_DIR/state"
        ;;
    kickstart)
        exec sleep 30
        ;;
esac
"#,
    );
    harness.write_state("state", "unloaded");

    let (output, elapsed) = harness.run_reload_with_timeout_polls(HANGING_TIMEOUT_POLLS);
    assert!(
        !output.status.success(),
        "timed-out kickstart with non-running agent must fail"
    );
    assert!(
        elapsed < Duration::from_secs(5),
        "hanging kickstart must time out quickly, took {elapsed:?}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("timed out and the LaunchAgent is not running"),
        "expected timeout failure message, stderr={stderr}"
    );
}

#[test]
fn reload_fails_promptly_when_bootout_never_unloads() {
    let harness = MockLaunchctlHarness::new(
        r#"
case "$1" in
    print)
        printf '%s = {\n\tstate = running\n\tpid = 6666\n}\n' "$2"
        ;;
    bootout)
        exit 0
        ;;
    bootstrap)
        echo "must not bootstrap while still loaded" >&2
        exit 96
        ;;
esac
"#,
    );

    let (output, elapsed) = harness.run_reload();
    assert!(!output.status.success(), "stuck bootout must fail");
    assert!(
        elapsed < Duration::from_secs(5),
        "bootout wait must be bounded, took {elapsed:?}"
    );
    let calls = harness.calls();
    assert!(
        !calls.iter().any(|c| c.starts_with("bootstrap")),
        "must not call bootstrap when bootout failed to unload; calls={calls:?}"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("still loaded after 'launchctl bootout'"),
        "stderr={stderr}"
    );
}

#[test]
fn reload_retries_transient_bootstrap_failure_after_bootout() {
    let harness = MockLaunchctlHarness::new(
        r#"
case "$1" in
    print)
        state="$(cat "$STATE_DIR/state")"
        case "$state" in
            running_old)
                printf '%s = {\n\tstate = running\n\tpid = 7777\n}\n' "$2"
                ;;
            unloaded)
                exit 113
                ;;
            running_new)
                printf '%s = {\n\tstate = running\n\tpid = 8888\n}\n' "$2"
                ;;
        esac
        ;;
    bootout)
        echo "unloaded" > "$STATE_DIR/state"
        ;;
    bootstrap)
        attempts="$(cat "$STATE_DIR/attempts")"
        attempts=$((attempts + 1))
        echo "$attempts" > "$STATE_DIR/attempts"
        if [[ "$attempts" -eq 1 ]]; then
            echo "Bootstrap failed: 5: Input/output error" >&2
            exit 5
        fi
        echo "running_new" > "$STATE_DIR/state"
        ;;
esac
"#,
    );
    harness.write_state("state", "running_old");
    harness.write_state("attempts", "0");

    let (output, _) = harness.run_reload();
    assert!(
        output.status.success(),
        "transient bootstrap error should succeed on retry; stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let calls = harness.calls();
    let bootstrap_count = calls.iter().filter(|c| c.starts_with("bootstrap ")).count();
    assert_eq!(
        bootstrap_count, 2,
        "expected 2 bootstrap attempts: {calls:?}"
    );
}

#[test]
fn reload_tolerates_slow_non_hanging_bootstrap_under_default_timeout() {
    let harness = MockLaunchctlHarness::new(
        r#"
case "$1" in
    print)
        state="$(cat "$STATE_DIR/state")"
        if [[ "$state" == "running_new" ]]; then
            printf '%s = {\n\tstate = running\n\tpid = 9999\n}\n' "$2"
        else
            exit 113
        fi
        ;;
    bootstrap)
        # Simulate CI scheduling jitter exceeding the old ~150ms timeout.
        sleep 0.25
        echo "running_new" > "$STATE_DIR/state"
        ;;
esac
"#,
    );
    harness.write_state("state", "unloaded");

    let (output, elapsed) = harness.run_reload();
    assert!(
        output.status.success(),
        "slow non-hanging bootstrap should not time out under default harness timeout; stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        elapsed < Duration::from_secs(5),
        "slow non-hanging bootstrap took unexpectedly long: {elapsed:?}"
    );
    let calls = harness.calls();
    let bootstrap_count = calls.iter().filter(|c| c.starts_with("bootstrap ")).count();
    assert_eq!(
        bootstrap_count, 1,
        "slow non-hanging bootstrap must succeed on first attempt without spurious retry: {calls:?}"
    );
}

#[test]
fn launch_agent_print_parser_ignores_nested_blocks_and_handles_pid_fallback() {
    let script_path = build_app_script_path();
    let run_parser = |input: &str| -> bool {
        let mut child = Command::new("bash")
            .arg("-c")
            .arg(format!(
                "source \"{}\" && launch_agent_print_is_running",
                script_path.display()
            ))
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .expect("spawn bash parser");
        use std::io::Write;
        child
            .stdin
            .as_mut()
            .expect("stdin pipe")
            .write_all(input.as_bytes())
            .expect("write parser stdin");
        child.wait().expect("wait parser").success()
    };

    // Nested environment block containing `state = running` must not spoof a waiting service.
    let nested_spoof = concat!(
        "gui/501/com.syz.agent-desktop-copilot = {\n",
        "\tenvironment = {\n",
        "\t\tFAKE => 1\n",
        "\tstate = running\n",
        "\t}\n",
        "\tstate = waiting\n",
        "}\n"
    );
    assert!(
        !run_parser(nested_spoof),
        "nested state=running inside environment block must be ignored"
    );

    // Top-level running state (with CRLF) is recognized.
    let top_level_running = concat!(
        "gui/501/com.syz.agent-desktop-copilot = {\r\n",
        "\ttype = LaunchAgent\r\n",
        "\tstate = running\r\n",
        "\tpid = 53375\r\n",
        "}\r\n"
    );
    assert!(
        run_parser(top_level_running),
        "top-level state=running must be recognized"
    );

    // Top-level pid fallback when `state` is omitted is recognized.
    let pid_only = concat!(
        "gui/501/com.syz.agent-desktop-copilot = {\n",
        "\ttype = LaunchAgent\n",
        "\tpid = 53375\n",
        "}\n"
    );
    assert!(
        run_parser(pid_only),
        "top-level pid without state must be treated as running"
    );

    // Explicitly non-running service with stale/missing pid is rejected.
    let not_running = concat!(
        "gui/501/com.syz.agent-desktop-copilot = {\n",
        "\ttype = LaunchAgent\n",
        "\tstate = spawn scheduled\n",
        "}\n"
    );
    assert!(
        !run_parser(not_running),
        "state=spawn scheduled must not be treated as running"
    );
}

#[test]
fn sign_app_bundle_signs_desktop_before_desktopd_and_bundle() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let bin_dir = dir.path().join("bin");
    let stage_app = dir.path().join("AgentDesktop.app");
    let macos_dir = stage_app.join("Contents/MacOS");
    fs::create_dir_all(&bin_dir).expect("create mock bin dir");
    fs::create_dir_all(&macos_dir).expect("create staged MacOS dir");
    fs::write(macos_dir.join("desktop"), b"stub").expect("write desktop stub");
    fs::write(macos_dir.join("desktopd"), b"stub").expect("write desktopd stub");

    let log_path = dir.path().join("codesign.log");
    let state_dir = dir.path().join("signed");
    fs::create_dir_all(&state_dir).expect("create signed state dir");

    // Simulate Intel macOS (x86_64) codesign behavior: signing the bundle's
    // CFBundleExecutable (`desktopd`) or the bundle itself fails if helper binary
    // `Contents/MacOS/desktop` has not already been signed.
    let codesign_path = bin_dir.join("codesign");
    let codesign_script = format!(
        r#"#!/usr/bin/env bash
set -euo pipefail
LOG_FILE="{log}"
STATE_DIR="{state}"
target="${{@: -1}}"
printf '%s\n' "$*" >> "$LOG_FILE"
if [[ "${{1:-}}" == "--verify" ]]; then
    [[ -f "$STATE_DIR/desktop" && -f "$STATE_DIR/desktopd" && -f "$STATE_DIR/bundle" ]] || {{
        echo "code object is not signed at all" >&2
        exit 1
    }}
    exit 0
fi
case "$target" in
    */Contents/MacOS/desktop)
        touch "$STATE_DIR/desktop"
        ;;
    */Contents/MacOS/desktopd)
        if [[ ! -f "$STATE_DIR/desktop" ]]; then
            echo "$target: code object is not signed at all" >&2
            echo "In subcomponent: Contents/MacOS/desktop" >&2
            exit 1
        fi
        touch "$STATE_DIR/desktopd"
        ;;
    *.app)
        if [[ ! -f "$STATE_DIR/desktop" || ! -f "$STATE_DIR/desktopd" ]]; then
            echo "$target: code object is not signed at all" >&2
            exit 1
        fi
        touch "$STATE_DIR/bundle"
        ;;
    *)
        echo "unexpected codesign target: $target" >&2
        exit 1
        ;;
esac
"#,
        log = log_path.display(),
        state = state_dir.display(),
    );
    fs::write(&codesign_path, codesign_script).expect("write fake codesign");
    fs::set_permissions(&codesign_path, fs::Permissions::from_mode(0o755))
        .expect("chmod fake codesign");

    let script_path = build_app_script_path();
    let existing_path = std::env::var("PATH").unwrap_or_default();
    let test_path = format!("{}:{existing_path}", bin_dir.display());
    let req = r#"designated => identifier "com.syz.agent-desktop" and certificate leaf = H"0123456789ABCDEF0123456789ABCDEF01234567""#;
    let cmd_body = format!(
        "source \"{}\" && sign_app_bundle \"{}\" \"0123456789ABCDEF0123456789ABCDEF01234567\" \"com.syz.agent-desktop\" '{}'",
        script_path.display(),
        stage_app.display(),
        req
    );

    let output = Command::new("bash")
        .arg("-c")
        .arg(cmd_body)
        .env("PATH", test_path)
        .output()
        .expect("spawn bash for sign_app_bundle");
    assert!(
        output.status.success(),
        "sign_app_bundle should sign desktop before desktopd; stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );

    let calls: Vec<String> = fs::read_to_string(&log_path)
        .expect("read codesign log")
        .lines()
        .map(ToOwned::to_owned)
        .collect();
    assert_eq!(calls.len(), 4, "expected 4 codesign invocations: {calls:?}");
    assert!(
        calls[0].ends_with("/Contents/MacOS/desktop"),
        "first codesign call must sign desktop: {calls:?}"
    );
    assert!(
        calls[1].ends_with("/Contents/MacOS/desktopd"),
        "second codesign call must sign desktopd: {calls:?}"
    );
    assert!(
        calls[2].ends_with("/AgentDesktop.app"),
        "third codesign call must sign bundle: {calls:?}"
    );
    assert!(
        calls[3].starts_with("--verify --deep --strict"),
        "fourth codesign call must verify bundle: {calls:?}"
    );
}
