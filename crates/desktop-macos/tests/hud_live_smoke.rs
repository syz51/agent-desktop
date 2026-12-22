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
    use std::sync::mpsc;
    use std::time::Duration;

    use desktop_macos::hud::{
        HudConfig, HudHandle, HudLiveUpdate, MODEL_HYDROGEN_SLUG, hud_panel_window_id,
        install_hud_on_main,
    };
    use dispatch2::DispatchQueue;
    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_app_kit::{NSApplication, NSApplicationActivationPolicy, NSVisualEffectView};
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

    pub fn run() {
        let mtm = MainThreadMarker::new()
            .expect("hud_live_smoke must run on the OS main thread (harness = false)");
        let app = NSApplication::sharedApplication(mtm);
        app.setActivationPolicy(NSApplicationActivationPolicy::Accessory);

        let (cmd_tx, _cmd_rx) = mpsc::channel();
        install_hud_on_main(mtm, HudConfig::default(), cmd_tx);

        // Verify initial rounded CALayer right after install_hud_on_main.
        verify_layer_and_display(mtm, (60.0, 60.0));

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

                // 2. Push working state (spinner + step trace).
                driver_handle.push_live_update(HudLiveUpdate {
                    working: true,
                    phase_label: Some("Thinking · Step 1".to_string()),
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
                sync_on_main(|mtm| {
                    verify_layer_and_display(mtm, (164.0, 460.0));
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

                // 4. Transition back to idle with reply visible.
                driver_handle.push_live_update(HudLiveUpdate {
                    working: false,
                    phase_label: Some("Idle".to_string()),
                    context_tokens: Some(19_900),
                    cached_tokens: Some(15_600),
                    tracked_threads: Some(1),
                    ..HudLiveUpdate::default()
                });
                sync_on_main(|mtm| {
                    verify_layer_and_display(mtm, (164.0, 460.0));
                });

                // 5. Hide and restore focus.
                driver_handle.hide();
                sync_on_main(|_mtm| {
                    assert!(
                        hud_panel_window_id().is_none(),
                        "HUD window ID must clear when hidden"
                    );
                });

                // 6. Non-activating toast while hidden, then hide again.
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

                // 7. Clean teardown and runloop termination.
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
