//! Opt-in live macOS AppKit HUD main-thread smoke test.
//!
//! Runs directly on the OS main thread (`harness = false`) so real AppKit `NSApplication`,
//! `NSPanel`, `NSVisualEffectView`, backing `CALayer`, `NSProgressIndicator`, `NSTextView`,
//! `NSStatusBar`, and `DispatchQueue::main()` updates execute end to end.
//!
//! Skips immediately during normal `cargo test --workspace` runs; opt in on a macOS Aqua
//! session with:
//!
//! ```text
//! AGENT_DESKTOP_LIVE_HUD_SMOKE=1 cargo test -p desktop-macos --test hud_live_smoke -- --nocapture
//! ```

#[cfg(not(target_os = "macos"))]
fn main() {}

#[cfg(target_os = "macos")]
fn main() {
    if std::env::var_os("AGENT_DESKTOP_LIVE_HUD_SMOKE").is_none() {
        return;
    }
    macos_smoke::run();
}

#[cfg(target_os = "macos")]
mod macos_smoke {
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    use desktop_macos::hud::{
        HudConfig, HudHandle, HudLiveUpdate, HudPermissionRequest, MENU_RESET_SESSION_LABEL,
        MENU_RESTART_HUD_LABEL, MODEL_HYDROGEN_SLUG, hud_menu_item_titles, hud_panel_window_id,
        install_hud_on_main,
    };
    use dispatch2::DispatchQueue;
    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_app_kit::{
        NSApplication, NSApplicationActivationPolicy, NSTextField, NSVisualEffectView,
    };
    use objc2_foundation::MainThreadMarker;

    fn sync_on_main<F>(f: F)
    where
        F: FnOnce(MainThreadMarker) + Send + 'static,
    {
        let (tx, rx) = mpsc::channel();
        DispatchQueue::main().exec_async(move || {
            let mtm = MainThreadMarker::new().expect("DispatchQueue::main runs on main thread");
            f(mtm);
            let _ = tx.send(());
        });
        rx.recv_timeout(Duration::from_secs(5))
            .expect("main-queue HUD verification timed out");
    }

    fn verify_layer_and_display(mtm: MainThreadMarker, expected_height_range: (f64, f64)) {
        let app = NSApplication::sharedApplication(mtm);
        let windows = app.windows();
        let panel = windows
            .iter()
            .find(|w| w.class().name() == c"AgentDesktopHudPanel")
            .expect("AgentDesktopHudPanel must be registered in NSApplication.windows()");
        let content = panel
            .contentView()
            .expect("AgentDesktopHudPanel must have a contentView")
            .downcast::<NSVisualEffectView>()
            .expect("AgentDesktopHudPanel contentView must be an NSVisualEffectView");
        assert!(
            content.wantsLayer(),
            "NSVisualEffectView contentView must be layer-backed"
        );
        // SAFETY: `content` has been verified to be a live `NSVisualEffectView` on the main
        // thread via `downcast::<NSVisualEffectView>()`; `maskImage`, `layer`, `cornerRadius`,
        // and `masksToBounds` are standard main-thread AppKit/QuartzCore getters.
        unsafe {
            let mask_image: Option<Retained<AnyObject>> = msg_send![&content, maskImage];
            assert!(
                mask_image.is_none(),
                "NSVisualEffectView must not set maskImage (triggers AppKit _cornerMask assertion)"
            );
            let layer: Option<Retained<AnyObject>> = msg_send![&content, layer];
            let layer = layer.expect("layer-backed NSVisualEffectView must expose a CALayer");
            let radius: f64 = msg_send![&layer, cornerRadius];
            let masks: bool = msg_send![&layer, masksToBounds];
            assert!(
                (radius - 16.0).abs() < 1e-6,
                "expected CALayer cornerRadius 16.0, got {radius}"
            );
            assert!(masks, "expected CALayer masksToBounds == true");
        }

        panel.displayIfNeeded();
        let h = panel.frame().size.height;
        assert!(
            h >= expected_height_range.0 - 1e-6 && h <= expected_height_range.1 + 1e-6,
            "expected panel height in {:?}, got {h}",
            expected_height_range
        );
    }

    fn visible_chrome_labels(mtm: MainThreadMarker) -> Vec<String> {
        let app = NSApplication::sharedApplication(mtm);
        let panel = app
            .windows()
            .iter()
            .find(|w| w.class().name() == c"AgentDesktopHudPanel")
            .expect("AgentDesktopHudPanel must exist");
        let content = panel
            .contentView()
            .expect("AgentDesktopHudPanel must have a contentView");
        let mut out = Vec::new();
        for chrome in content.subviews() {
            for view in chrome.subviews() {
                if view.isHidden() {
                    continue;
                }
                if let Ok(tf) = view.downcast::<NSTextField>() {
                    let s = tf.stringValue().to_string();
                    if !s.is_empty() {
                        out.push(s);
                    }
                }
            }
        }
        out
    }

    pub fn run() {
        let mtm = MainThreadMarker::new()
            .expect("hud_live_smoke must run on the OS main thread (harness = false)");
        let app = NSApplication::sharedApplication(mtm);
        app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);

        let (cmd_tx, _cmd_rx) = mpsc::channel();
        install_hud_on_main(mtm, HudConfig::default(), cmd_tx);

        // Verify initial rounded CALayer and updated menu-bar items right after install_hud_on_main.
        verify_layer_and_display(mtm, (60.0, 60.0));
        let menu_titles = hud_menu_item_titles(mtm);
        assert!(
            menu_titles.iter().any(|t| t == MENU_RESET_SESSION_LABEL),
            "expected renamed reset menu item {MENU_RESET_SESSION_LABEL:?}, got {menu_titles:?}"
        );
        assert!(
            !menu_titles.iter().any(|t| t == "Reset Context"),
            "legacy 'Reset Context' menu item must be renamed, got {menu_titles:?}"
        );
        assert!(
            menu_titles.iter().any(|t| t == MENU_RESTART_HUD_LABEL),
            "expected restart menu item {MENU_RESTART_HUD_LABEL:?}, got {menu_titles:?}"
        );
        assert!(
            menu_titles.iter().any(|t| t == "Quit"),
            "expected Quit menu item alongside Restart, got {menu_titles:?}"
        );

        let handle = HudHandle::new();
        let driver_handle = handle.clone();
        std::thread::Builder::new()
            .name("hud-live-smoke-driver".into())
            .spawn(move || {
                // 1. Show collapsed 60pt HUD.
                driver_handle.show();
                sync_on_main(|mtm| {
                    assert!(
                        hud_panel_window_id().is_some(),
                        "HUD window ID must be published when shown"
                    );
                    verify_layer_and_display(mtm, (60.0, 60.0));
                });

                // 2. Push working state (spinner + step trace) + live step counter + 1s timer tick.
                driver_handle.push_live_update(HudLiveUpdate {
                    working: true,
                    phase_label: None,
                    model_slug: Some(MODEL_HYDROGEN_SLUG.to_string()),
                    model_label: Some("Hydrogen".to_string()),
                    context_tokens: Some(4_200),
                    cached_tokens: Some(2_100),
                    tracked_threads: Some(1),
                    activity_lines: Some(vec![
                        "✓ run_command: git status -sb (0.1s)".to_string(),
                        "⠋ desktop_snapshot: Frontmost window…".to_string(),
                    ]),
                    reply_text: None,
                    append_reply_delta: None,
                });
                driver_handle.set_turn_step_count(4);
                std::thread::sleep(Duration::from_millis(1250));
                sync_on_main(|mtm| {
                    verify_layer_and_display(mtm, (164.0, 460.0));
                    let labels = visible_chrome_labels(mtm);
                    assert!(
                        labels
                            .iter()
                            .any(|s| s.contains("Working · ") && s.contains("step 4") && !s.contains("Working · 0s")),
                        "expected live 1 Hz timer + step 4 in visible HUD labels, got {labels:?}"
                    );
                });

                // 3. Push streaming reply deltas.
                driver_handle.push_live_update(HudLiveUpdate {
                    working: true,
                    append_reply_delta: Some("Checking build".to_string()),
                    ..HudLiveUpdate::default()
                });
                driver_handle.push_live_update(HudLiveUpdate {
                    working: true,
                    append_reply_delta: Some(" — all checks green.\nReady to merge.".to_string()),
                    ..HudLiveUpdate::default()
                });
                sync_on_main(|mtm| {
                    verify_layer_and_display(mtm, (164.0, 460.0));
                });

                // 4. Transition back to idle with reply visible (stops 1 Hz timer).
                driver_handle.push_live_update(HudLiveUpdate {
                    working: false,
                    phase_label: Some("Idle".to_string()),
                    context_tokens: Some(19_900),
                    cached_tokens: Some(15_600),
                    tracked_threads: Some(1),
                    ..HudLiveUpdate::default()
                });
                // Late step-count update followed by another idle update must not leak into next turn.
                driver_handle.set_turn_step_count(9);
                driver_handle.push_live_update(HudLiveUpdate {
                    working: false,
                    phase_label: Some("Idle".to_string()),
                    ..HudLiveUpdate::default()
                });
                driver_handle.push_live_update(HudLiveUpdate {
                    working: true,
                    phase_label: None,
                    ..HudLiveUpdate::default()
                });
                sync_on_main(|mtm| {
                    let labels = visible_chrome_labels(mtm);
                    assert!(
                        !labels.iter().any(|s| s.contains("step 9")),
                        "stale step count leaked across idle boundary into new turn: {labels:?}"
                    );
                });
                driver_handle.push_live_update(HudLiveUpdate {
                    working: false,
                    phase_label: Some("Idle".to_string()),
                    ..HudLiveUpdate::default()
                });
                sync_on_main(|mtm| {
                    verify_layer_and_display(mtm, (164.0, 460.0));
                    let labels = visible_chrome_labels(mtm);
                    assert!(
                        labels.iter().any(|s| s.starts_with("Idle · ")),
                        "expected idle footer after working -> idle transition, got {labels:?}"
                    );
                });

                // 5. Hide and restore focus.
                driver_handle.hide();
                sync_on_main(|_mtm| {
                    assert!(
                        hud_panel_window_id().is_none(),
                        "HUD window ID must clear when hidden"
                    );
                });

                // 6. Inline permission prompt lifecycle while hidden:
                //    show_permission_prompt reveals & expands HUD, replacement resolves prior
                //    callback with false once, and clear_permission_prompt dismisses strip cleanly.
                let decisions = Arc::new(Mutex::new(Vec::<(&'static str, bool)>::new()));
                let d1 = Arc::clone(&decisions);
                driver_handle.show_permission_prompt(
                    HudPermissionRequest {
                        id: "smoke-perm-1".to_string(),
                        tool_name: "run_command".to_string(),
                        title: "Run cargo test".to_string(),
                        detail: Some("cargo test --workspace --locked".to_string()),
                    },
                    move |allow| d1.lock().unwrap().push(("perm-1", allow)),
                );
                sync_on_main(|mtm| {
                    assert!(
                        hud_panel_window_id().is_some(),
                        "HUD window ID must publish when permission prompt reveals hidden HUD"
                    );
                    verify_layer_and_display(mtm, (164.0, 460.0));
                    let labels = visible_chrome_labels(mtm);
                    assert!(
                        labels.iter().any(|s| s == "Allow \"Run cargo test\"?"),
                        "expected permission prompt headline in visible labels, got {labels:?}"
                    );
                    assert!(
                        labels
                            .iter()
                            .any(|s| s == "cargo test --workspace --locked"),
                        "expected permission detail line in visible labels, got {labels:?}"
                    );
                    assert!(
                        labels.iter().any(|s| s.starts_with("Waiting for approval")),
                        "expected approval footer status in visible labels, got {labels:?}"
                    );
                });

                // Supersede first prompt with a second single-line prompt.
                let d2 = Arc::clone(&decisions);
                driver_handle.show_permission_prompt(
                    HudPermissionRequest {
                        id: "smoke-perm-2".to_string(),
                        tool_name: "desktop_act".to_string(),
                        title: "Click Confirm".to_string(),
                        detail: None,
                    },
                    move |allow| d2.lock().unwrap().push(("perm-2", allow)),
                );
                sync_on_main(|mtm| {
                    verify_layer_and_display(mtm, (164.0, 460.0));
                    let labels = visible_chrome_labels(mtm);
                    assert!(
                        labels.iter().any(|s| s == "Allow \"Click Confirm\"?"),
                        "expected replacement permission headline in visible labels, got {labels:?}"
                    );
                });
                assert_eq!(
                    *decisions.lock().unwrap(),
                    vec![("perm-1", false)],
                    "superseded permission prompt must resolve false once"
                );

                // Clear active permission prompt and verify callback resolves false once.
                driver_handle.clear_permission_prompt();
                sync_on_main(|mtm| {
                    verify_layer_and_display(mtm, (164.0, 460.0));
                    let labels = visible_chrome_labels(mtm);
                    assert!(
                        !labels.iter().any(|s| s.starts_with("Allow \"")),
                        "permission headline must hide after clear_permission_prompt, got {labels:?}"
                    );
                });
                assert_eq!(
                    *decisions.lock().unwrap(),
                    vec![("perm-1", false), ("perm-2", false)],
                    "cleared permission prompt must resolve false once"
                );

                driver_handle.hide();
                sync_on_main(|_mtm| {
                    assert!(hud_panel_window_id().is_none());
                });

                // 7. Non-activating toast while hidden, then hide again.
                driver_handle.show_toast("Smoke Test", "Toast notification rendered cleanly.");
                sync_on_main(|mtm| {
                    assert!(
                        hud_panel_window_id().is_some(),
                        "HUD window ID must publish on toast"
                    );
                    verify_layer_and_display(mtm, (164.0, 460.0));
                });
                driver_handle.hide();
                sync_on_main(|_mtm| {
                    assert!(hud_panel_window_id().is_none());
                });

                // 8. Clean teardown and runloop termination.
                eprintln!("hud_live_smoke: all AppKit HUD stages passed");
                driver_handle.shutdown();
            })
            .expect("failed to spawn smoke driver thread");

        // Watchdog so a broken AppKit path can never hang indefinitely.
        std::thread::Builder::new()
            .name("hud-live-smoke-watchdog".into())
            .spawn(|| {
                std::thread::sleep(Duration::from_secs(15));
                eprintln!("hud_live_smoke: timed out waiting for shutdown");
                std::process::exit(1);
            })
            .expect("failed to spawn watchdog thread");

        app.run();
    }
}
