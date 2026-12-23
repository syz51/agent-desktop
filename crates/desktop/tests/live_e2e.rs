//! Opt-in live end-to-end regression test against a running `desktopd` daemon.
//!
//! Run explicitly with:
//! ```sh
//! cargo test -p desktop --test live_e2e -- --ignored --nocapture
//! ```
//!
//! Optional environment overrides:
//! - `DESKTOP_E2E_HOST`: target host alias from `fleet.toml` (default: `"local"`).
//! - `DESKTOP_E2E_APP`: app name to inspect for snapshot/SoM/static-window visual-change checks.
//! - `DESKTOP_E2E_WINDOW`: explicit window ID for the static-window `wait(visual_change)` check.

use std::time::{Duration, Instant};

use desktop::client::{DesktopClient, default_fleet_path, default_socket_path};
use desktop::profile::run_live_profile;
use desktop_proto::{
    ActParams, ActionStep, FocusMode, ImageFormat, ListWindowsParams, MenuParams, PostAction,
    RpcMethod, RpcResult, ScreenState, ScreenshotParams, ScreenshotTarget, SnapshotParams,
    WaitCondition, WaitParams, WindowInfo,
};

fn median_ms(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(|a, b| a.total_cmp(b));
    samples[samples.len() / 2]
}

const CALM_APPS: &[&str] = &[
    "Calculator",
    "Finder",
    "Notes",
    "Preview",
    "TextEdit",
    "System Settings",
    "Settings",
];

fn pick_static_window<'a>(
    windows: &'a [WindowInfo],
    preferred_app: Option<&str>,
    explicit_wid: Option<u32>,
) -> Option<&'a WindowInfo> {
    if let Some(wid) = explicit_wid {
        return windows.iter().find(|w| w.id == wid);
    }
    let visible: Vec<&WindowInfo> = windows
        .iter()
        .filter(|w| {
            w.on_screen
                && !w.minimized
                && w.layer == 0
                && w.bounds.width >= 100.0
                && w.bounds.height >= 100.0
        })
        .collect();
    if let Some(app) = preferred_app
        && let Some(hit) = visible.iter().copied().find(|w| w.app.matches_query(app))
    {
        return Some(hit);
    }
    for calm in CALM_APPS {
        if let Some(hit) = visible.iter().copied().find(|w| w.app.matches_query(calm)) {
            return Some(hit);
        }
    }
    // Avoid picking active terminals, web browsers, or streaming IDEs/chat apps when another
    // normal window is available, since blinking cursors/animations/live output are real changes.
    const DYNAMIC_APPS: &[&str] = &[
        "Terminal",
        "iTerm2",
        "Ghostty",
        "Alacritty",
        "WezTerm",
        "kitty",
        "Safari",
        "Chrome",
        "Chromium",
        "Firefox",
        "Arc",
        "Brave",
        "Edge",
        "Helium",
        "Zen",
        "T3 Code",
        "Code",
        "Cursor",
        "Slack",
        "Discord",
    ];
    visible
        .iter()
        .copied()
        .find(|w| !DYNAMIC_APPS.iter().any(|b| w.app.matches_query(b)))
        .or_else(|| visible.first().copied())
}

fn has_calm_window(windows: &[WindowInfo]) -> bool {
    windows.iter().any(|w| {
        w.on_screen
            && !w.minimized
            && w.layer == 0
            && w.bounds.width >= 100.0
            && w.bounds.height >= 100.0
            && CALM_APPS.iter().any(|calm| w.app.matches_query(calm))
    })
}

#[tokio::test]
#[ignore = "requires a live unlocked desktopd daemon with Accessibility & Screen Recording permissions"]
async fn live_e2e_latency_token_ceilings_and_static_visual_change_timeout() {
    let host_env = std::env::var("DESKTOP_E2E_HOST")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let host = host_env.as_deref();
    let is_remote = host.is_some_and(|h| h != "local");

    let app_env = std::env::var("DESKTOP_E2E_APP")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let explicit_wid = std::env::var("DESKTOP_E2E_WINDOW")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok());

    let client =
        DesktopClient::new_with_fleet(default_socket_path(), default_fleet_path(), "live-e2e-test");

    let mut launched_calculator_name: Option<String> = None;
    let outcome = run_live_e2e_checks(
        &client,
        host,
        is_remote,
        app_env,
        explicit_wid,
        &mut launched_calculator_name,
    )
    .await;

    // Clean up background Calculator only if this test launched it (handle both English and
    // localized macOS app menu labels).
    if let Some(app_name) = launched_calculator_name {
        let quit_candidates = [
            vec![app_name.clone(), format!("Quit {app_name}")],
            vec![app_name.clone(), format!("退出{app_name}")],
            vec!["Calculator".into(), "Quit Calculator".into()],
        ];
        for path in quit_candidates {
            if client
                .call(
                    host,
                    RpcMethod::Menu(MenuParams {
                        app: "com.apple.calculator".into(),
                        path,
                    }),
                )
                .await
                .is_ok()
            {
                break;
            }
        }
    }

    // Always clean up our observe/control lease so live E2E never leaves a held session behind.
    let _ = client.call(host, RpcMethod::SessionEnd).await;
    if let Some(alias) = host.filter(|h| *h != "local") {
        let _ = client.disconnect_remote(alias).await;
    }

    if let Err(msg) = outcome {
        panic!("{msg}");
    }
}

async fn run_live_e2e_checks(
    client: &DesktopClient,
    host: Option<&str>,
    is_remote: bool,
    app_env: Option<String>,
    explicit_wid: Option<u32>,
    launched_calculator_name: &mut Option<String>,
) -> Result<(), String> {
    // 0. Pre-flight daemon health, screen lock, and permissions.
    let status = match client
        .call(host, RpcMethod::Status)
        .await
        .map_err(|e| format!("desktopd unreachable on {}: {e}", host.unwrap_or("local")))?
    {
        RpcResult::Status(st) => st,
        other => return Err(format!("unexpected status response: {other:?}")),
    };
    if status.screen_state != ScreenState::Unlocked {
        return Err(format!(
            "host {} screen is {:?}; unlock display before running live_e2e",
            status.host, status.screen_state
        ));
    }
    if !status.permissions.accessibility || !status.permissions.screen_recording {
        return Err(format!(
            "host {} missing permissions (ax={}, sc={}); run `desktop doctor`",
            status.host, status.permissions.accessibility, status.permissions.screen_recording
        ));
    }

    // Discover a suitable visible static window. If no explicit target was provided and no known
    // static window is open on macOS, launch Calculator in the background (zero focus steal) so
    // the static-window visual_change check is immune to live browsers/terminals/IDEs.
    let mut windows = match client
        .call(
            host,
            RpcMethod::ListWindows(ListWindowsParams {
                app: None,
                include_displays: true,
            }),
        )
        .await
        .map_err(|e| format!("list_windows failed: {e}"))?
    {
        RpcResult::Windows { windows, .. } => windows,
        other => return Err(format!("unexpected list_windows response: {other:?}")),
    };
    if app_env.is_none()
        && explicit_wid.is_none()
        && status.os == "macos"
        && !has_calm_window(&windows)
        && client
            .call(
                host,
                RpcMethod::Act(ActParams {
                    steps: vec![
                        ActionStep::OpenApp {
                            app: "com.apple.calculator".into(),
                            confirm: false,
                        },
                        ActionStep::Wait {
                            until: WaitCondition::WindowTitleContains {
                                text: String::new(),
                                app: Some("com.apple.calculator".into()),
                            },
                            timeout_ms: 4_000,
                            confirm: false,
                        },
                    ],
                    after: PostAction::None,
                    expect_snapshot: None,
                    focus_mode: FocusMode::Background,
                    release_after: true,
                    dry_run: false,
                }),
            )
            .await
            .is_ok()
    {
        // Let macOS finish the initial window launch/fade animation before benchmarking or
        // testing static-window `wait(visual_change)` stability.
        tokio::time::sleep(Duration::from_millis(1_000)).await;
        if let Ok(RpcResult::Windows {
            windows: refreshed, ..
        }) = client
            .call(
                host,
                RpcMethod::ListWindows(ListWindowsParams {
                    app: None,
                    include_displays: true,
                }),
            )
            .await
        {
            *launched_calculator_name = refreshed
                .iter()
                .find(|w| w.app.matches_query("com.apple.calculator"))
                .map(|w| w.app.name.clone())
                .or_else(|| Some("Calculator".into()));
            windows = refreshed;
        } else {
            *launched_calculator_name = Some("Calculator".into());
        }
    }
    let static_win = pick_static_window(&windows, app_env.as_deref(), explicit_wid).cloned();
    let target_app = app_env.or_else(|| static_win.as_ref().map(|w| w.app.name.clone()));

    // 1. Latency ceilings (median over multiple samples to absorb single-call scheduler jitter).
    let mut status_ms = Vec::with_capacity(5);
    for _ in 0..5 {
        let t = Instant::now();
        client
            .call(host, RpcMethod::Status)
            .await
            .map_err(|e| format!("status bench failed: {e}"))?;
        status_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let status_p50 = median_ms(status_ms);

    let mut win_ms = Vec::with_capacity(5);
    for _ in 0..5 {
        let t = Instant::now();
        client
            .call(
                host,
                RpcMethod::ListWindows(ListWindowsParams {
                    app: None,
                    include_displays: true,
                }),
            )
            .await
            .map_err(|e| format!("list_windows bench failed: {e}"))?;
        win_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let win_p50 = median_ms(win_ms);

    let mut snap_ms = Vec::with_capacity(3);
    for _ in 0..3 {
        let t = Instant::now();
        client
            .call(
                host,
                RpcMethod::Snapshot(SnapshotParams {
                    app: target_app.clone(),
                    focus_mode: FocusMode::Background,
                    ..SnapshotParams::default()
                }),
            )
            .await
            .map_err(|e| format!("snapshot bench failed: {e}"))?;
        snap_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let snap_p50 = median_ms(snap_ms);

    // Prime warm capture stream / frame ring, then measure warm screenshot and unchanged poll.
    let shot_target = static_win
        .as_ref()
        .map(|w| ScreenshotTarget::Window { window_id: w.id })
        .unwrap_or(ScreenshotTarget::Display { index: None });
    let first_hash = match client
        .call(
            host,
            RpcMethod::Screenshot(ScreenshotParams {
                target: shot_target.clone(),
                annotate: false,
                format: ImageFormat::Jpeg,
                if_changed_since: None,
                focus_mode: FocusMode::Background,
                max_width: None,
            }),
        )
        .await
        .map_err(|e| format!("prime screenshot failed: {e}"))?
    {
        RpcResult::Screenshot(s) => s.hash,
        other => return Err(format!("unexpected screenshot response: {other:?}")),
    };
    tokio::time::sleep(Duration::from_millis(140)).await;

    let mut warm_shot_ms = Vec::with_capacity(3);
    for _ in 0..3 {
        let t = Instant::now();
        client
            .call(
                host,
                RpcMethod::Screenshot(ScreenshotParams {
                    target: shot_target.clone(),
                    annotate: false,
                    format: ImageFormat::Jpeg,
                    if_changed_since: None,
                    focus_mode: FocusMode::Background,
                    max_width: None,
                }),
            )
            .await
            .map_err(|e| format!("warm screenshot failed: {e}"))?;
        warm_shot_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let warm_shot_p50 = median_ms(warm_shot_ms);

    let mut poll_ms = Vec::with_capacity(3);
    for _ in 0..3 {
        let t = Instant::now();
        client
            .call(
                host,
                RpcMethod::Screenshot(ScreenshotParams {
                    target: shot_target.clone(),
                    annotate: false,
                    format: ImageFormat::Jpeg,
                    if_changed_since: Some(first_hash.clone()),
                    focus_mode: FocusMode::Background,
                    max_width: None,
                }),
            )
            .await
            .map_err(|e| format!("poll screenshot failed: {e}"))?;
        poll_ms.push(t.elapsed().as_secs_f64() * 1000.0);
    }
    let poll_p50 = median_ms(poll_ms);

    let som_start = Instant::now();
    let som_res = client
        .call(
            host,
            RpcMethod::Screenshot(ScreenshotParams {
                target: shot_target.clone(),
                annotate: true,
                format: ImageFormat::Jpeg,
                if_changed_since: None,
                focus_mode: FocusMode::Background,
                max_width: None,
            }),
        )
        .await
        .map_err(|e| format!("annotated screenshot failed: {e}"))?;
    let som_ms = som_start.elapsed().as_secs_f64() * 1000.0;
    let som_refs = match som_res {
        RpcResult::Screenshot(s) => s.annotated_refs.len(),
        other => {
            return Err(format!(
                "unexpected annotated screenshot response: {other:?}"
            ));
        }
    };

    let (status_cap, win_cap, snap_cap, shot_cap, som_cap) = if is_remote {
        (400.0, 500.0, 1000.0, 600.0, 1500.0)
    } else {
        (150.0, 200.0, 600.0, 250.0, 900.0)
    };

    eprintln!(
        "[live_e2e] latencies (p50 ms): status={status_p50:.1} (cap {status_cap}), \
         windows={win_p50:.1} (cap {win_cap}), snapshot={snap_p50:.1} (cap {snap_cap}), \
         warm_shot={warm_shot_p50:.1} (cap {shot_cap}), poll={poll_p50:.1} (cap {shot_cap}), \
         som={som_ms:.1} ({som_refs} refs, cap {som_cap})"
    );

    if status_p50 > status_cap {
        return Err(format!(
            "status p50 {status_p50:.1}ms exceeded {status_cap}ms"
        ));
    }
    if win_p50 > win_cap {
        return Err(format!(
            "list_windows p50 {win_p50:.1}ms exceeded {win_cap}ms"
        ));
    }
    if snap_p50 > snap_cap {
        return Err(format!(
            "snapshot p50 {snap_p50:.1}ms exceeded {snap_cap}ms"
        ));
    }
    if warm_shot_p50 > shot_cap {
        return Err(format!(
            "warm screenshot p50 {warm_shot_p50:.1}ms exceeded {shot_cap}ms"
        ));
    }
    if poll_p50 > shot_cap {
        return Err(format!(
            "unchanged poll p50 {poll_p50:.1}ms exceeded {shot_cap}ms"
        ));
    }
    if som_ms > som_cap {
        return Err(format!("annotated SoM {som_ms:.1}ms exceeded {som_cap}ms"));
    }

    // 2. Token ceilings via live read-only MCP profile.
    let report = run_live_profile(client, host, target_app.clone(), None, true)
        .await
        .map_err(|e| format!("run_live_profile failed: {e}"))?;

    if report.schema.instructions_bytes >= 550 {
        return Err(format!(
            "MCP instructions={} B exceeded 550 B ceiling",
            report.schema.instructions_bytes
        ));
    }
    if report.schema.tools_total_bytes >= 6_700 {
        return Err(format!(
            "MCP tools/list={} B exceeded 6700 B ceiling",
            report.schema.tools_total_bytes
        ));
    }
    if let Some(anatomy) = &report.snapshot_anatomy {
        eprintln!(
            "[live_e2e] snapshot anatomy: {} B (~{} tok), {}/{} nodes, bounds={} B, show_menu={}",
            anatomy.total_bytes,
            anatomy.est_tokens,
            anatomy.emitted_nodes,
            anatomy.total_nodes,
            anatomy.bounds_bytes,
            anatomy.show_menu_lines
        );
        if anatomy.total_bytes >= 12_000 {
            return Err(format!(
                "live snapshot {} B (~{} tok) exceeded 12000 B ceiling",
                anatomy.total_bytes, anatomy.est_tokens
            ));
        }
        if anatomy.bounds_bytes != 0 {
            return Err(format!(
                "default snapshot emitted {} bounds bytes (expected 0)",
                anatomy.bounds_bytes
            ));
        }
        if anatomy.show_menu_lines != 0 {
            return Err(format!(
                "default snapshot emitted {} show_menu lines (expected 0)",
                anatomy.show_menu_lines
            ));
        }
    }
    for stage in &report.stages {
        match stage.operation.as_str() {
            "status" if stage.bytes >= 300 => {
                return Err(format!("status output {} B exceeded 300 B", stage.bytes));
            }
            "screenshot (meta)" if stage.bytes >= 350 => {
                return Err(format!(
                    "screenshot meta output {} B exceeded 350 B",
                    stage.bytes
                ));
            }
            "act (6-step sample)" if stage.bytes >= 550 => {
                return Err(format!(
                    "sample act output {} B exceeded 550 B",
                    stage.bytes
                ));
            }
            _ => {}
        }
    }

    // 3. Static-window wait(visual_change) zero-false-positive timeout.
    let static_win = static_win.ok_or_else(|| {
        "no visible normal window found for static-window wait(visual_change) check".to_string()
    })?;
    let wait_timeout_ms = 800u64;
    let wait_res = client
        .call(
            host,
            RpcMethod::Wait(WaitParams {
                condition: WaitCondition::VisualChange {
                    target: ScreenshotTarget::Window {
                        window_id: static_win.id,
                    },
                },
                timeout_ms: wait_timeout_ms,
                after: desktop_proto::PostAction::None,
            }),
        )
        .await
        .map_err(|e| {
            format!(
                "wait(visual_change) on w{} ({}) failed: {e}",
                static_win.id, static_win.app.name
            )
        })?;
    let RpcResult::Wait {
        matched,
        elapsed_ms,
        detail,
        ..
    } = wait_res
    else {
        return Err(format!("unexpected wait response: {wait_res:?}"));
    };
    eprintln!(
        "[live_e2e] static window w{} ({:?}) wait(visual_change, {wait_timeout_ms}ms): matched={matched} in {elapsed_ms}ms ({detail})",
        static_win.id, static_win.app.name
    );
    if matched {
        return Err(format!(
            "false-positive visual_change on static window w{} ({:?}) after {elapsed_ms}ms ({detail})",
            static_win.id, static_win.app.name
        ));
    }
    if elapsed_ms < 700 {
        return Err(format!(
            "static-window wait(visual_change) returned too early: {elapsed_ms}ms < 700ms"
        ));
    }

    Ok(())
}
