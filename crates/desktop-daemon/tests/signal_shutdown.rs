#![forbid(unsafe_code)]

#[cfg(any(target_os = "macos", target_os = "linux"))]
mod unix_signals {
    use std::io::{BufRead as _, BufReader, Read as _, Write as _};
    use std::os::unix::net::UnixStream;
    use std::os::unix::process::ExitStatusExt as _;
    use std::path::Path;
    use std::process::{Child, Command, ExitStatus, Stdio};
    use std::time::{Duration, Instant};

    use desktop_proto::{RpcMethod, RpcRequest, RpcResponse, RpcResult};
    use tempfile::TempDir;

    struct ChildGuard(Option<Child>);

    impl ChildGuard {
        fn new(child: Child) -> Self {
            Self(Some(child))
        }

        fn id(&self) -> u32 {
            self.0.as_ref().expect("child present").id()
        }

        fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
            self.0.as_mut().expect("child present").try_wait()
        }

        fn read_stderr(&mut self) -> String {
            let Some(child) = self.0.as_mut() else {
                return String::new();
            };
            let Some(mut stderr) = child.stderr.take() else {
                return String::new();
            };
            let mut buf = String::new();
            let _ = stderr.read_to_string(&mut buf);
            buf
        }
        fn kill_and_read_stderr(&mut self) -> String {
            if let Some(child) = self.0.as_mut()
                && child.try_wait().ok().flatten().is_none()
            {
                let _ = child.kill();
                let _ = child.wait();
            }
            self.read_stderr()
        }
    }

    impl Drop for ChildGuard {
        fn drop(&mut self) {
            if let Some(mut child) = self.0.take()
                && child.try_wait().ok().flatten().is_none()
            {
                let _ = child.kill();
                let _ = child.wait();
            }
        }
    }

    #[cfg(target_os = "linux")]
    fn command_exists(name: &str) -> bool {
        std::env::var_os("PATH").is_some_and(|paths| {
            std::env::split_paths(&paths).any(|dir| {
                let candidate = dir.join(name);
                candidate.is_file()
            })
        })
    }

    /// Returns `false` if this Linux environment has no graphical display and no `Xvfb` binary.
    #[cfg(target_os = "linux")]
    fn configure_linux_display(cmd: &mut Command) -> bool {
        let has_display = std::env::var("DISPLAY").ok().is_some_and(|v| !v.is_empty());
        let has_wayland = std::env::var("WAYLAND_DISPLAY")
            .ok()
            .is_some_and(|v| !v.is_empty());
        if has_display || has_wayland {
            return true;
        }
        if command_exists("Xvfb") {
            cmd.arg("--xvfb");
            return true;
        }
        false
    }

    fn wait_for_uds_ready(sock: &Path, child: &mut ChildGuard, timeout: Duration) {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Some(status) = child.try_wait().expect("poll desktopd child") {
                let stderr = child.read_stderr();
                panic!("desktopd exited early with {status} before socket became ready:\n{stderr}");
            }
            if sock.exists()
                && let Ok(mut stream) = UnixStream::connect(sock)
            {
                let _ = stream.set_read_timeout(Some(Duration::from_secs(2)));
                let _ = stream.set_write_timeout(Some(Duration::from_secs(2)));
                let req = RpcRequest {
                    id: 1,
                    session_id: None,
                    caller: Some("signal-shutdown-test".into()),
                    method: RpcMethod::Status,
                };
                let mut payload = serde_json::to_vec(&req).expect("serialize status request");
                payload.push(b'\n');
                if stream.write_all(&payload).is_ok() && stream.flush().is_ok() {
                    let mut line = String::new();
                    let mut reader = BufReader::new(stream);
                    if reader.read_line(&mut line).is_ok()
                        && let Ok(resp) = serde_json::from_str::<RpcResponse>(&line)
                        && matches!(resp.into_result(), Ok(RpcResult::Status(_)))
                    {
                        return;
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let stderr = child.kill_and_read_stderr();
        panic!(
            "timed out waiting for desktopd UDS socket {} to respond to status:\n{stderr}",
            sock.display()
        );
    }

    fn wait_for_exit(child: &mut ChildGuard, timeout: Duration) -> ExitStatus {
        let deadline = Instant::now() + timeout;
        while Instant::now() < deadline {
            if let Some(status) = child.try_wait().expect("poll desktopd exit") {
                return status;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let stderr = child.kill_and_read_stderr();
        panic!("timed out waiting for desktopd to exit after signal:\n{stderr}");
    }

    fn assert_signal_shuts_down_desktopd_cleanly(signal_arg: &str) {
        let tmp = TempDir::new().expect("create temp dir");
        let sock = tmp.path().join("desktopd.sock");
        let state_dir = tmp.path().join("state");
        let policy_path = tmp.path().join("policy.toml");
        let fleet_path = tmp.path().join("fleet.toml");

        let mut cmd = Command::new(env!("CARGO_BIN_EXE_desktopd"));
        cmd.arg("--headless")
            .arg("--socket")
            .arg(&sock)
            .arg("--state-dir")
            .arg(&state_dir)
            .arg("--policy")
            .arg(&policy_path)
            .arg("--fleet")
            .arg(&fleet_path)
            .env_remove("DESKTOP_SOCKET")
            .env_remove("DESKTOP_STATE_DIR")
            .env_remove("DESKTOP_POLICY")
            .env_remove("DESKTOP_FLEET")
            .env_remove("DESKTOP_XVFB")
            .env_remove("DESKTOP_DISPLAY")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::piped());

        #[cfg(target_os = "linux")]
        if !configure_linux_display(&mut cmd) {
            return;
        }

        let mut child = ChildGuard::new(cmd.spawn().expect("spawn desktopd --headless"));
        wait_for_uds_ready(&sock, &mut child, Duration::from_secs(10));
        assert!(
            sock.exists(),
            "UDS socket should exist while desktopd is running"
        );

        let pid = child.id().to_string();
        let kill_status = Command::new("kill")
            .args([signal_arg, &pid])
            .status()
            .expect("invoke kill");
        assert!(
            kill_status.success(),
            "kill {signal_arg} {pid} failed with {kill_status}"
        );

        let status = wait_for_exit(&mut child, Duration::from_secs(10));
        let stderr = child.read_stderr();
        assert_eq!(
            status.code(),
            Some(0),
            "desktopd should exit cleanly with code 0 on {signal_arg} (got status={status}, signal={:?}):\n{stderr}",
            status.signal()
        );
        assert!(
            !sock.exists(),
            "UDS socket {} should be removed on graceful shutdown after {signal_arg}",
            sock.display()
        );
    }

    #[test]
    fn sigterm_shuts_down_headless_desktopd_cleanly_and_removes_socket() {
        assert_signal_shuts_down_desktopd_cleanly("-TERM");
    }

    #[test]
    fn sigint_shuts_down_headless_desktopd_cleanly_and_removes_socket() {
        assert_signal_shuts_down_desktopd_cleanly("-INT");
    }
}
