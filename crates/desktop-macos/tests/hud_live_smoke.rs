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
    use std::path::PathBuf;
    use std::process::Command;
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    use desktop_macos::hud::{
        HudConfig, HudHandle, HudHotkeySwallowMode, HudLiveUpdate, HudPermissionRequest,
        MENU_RESET_SESSION_LABEL, MENU_RESTART_HUD_LABEL, MODEL_HYDROGEN_SLUG,
        hud_body_markdown_stats, hud_hotkey_swallow_mode, hud_menu_item_titles,
        hud_panel_window_id, install_hud_on_main,
    };
    use dispatch2::DispatchQueue;
    use objc2::msg_send;
    use objc2::rc::Retained;
    use objc2::runtime::AnyObject;
    use objc2_app_kit::{
        NSApplication, NSApplicationActivationPolicy, NSScrollView, NSTextField, NSTextView,
        NSVisualEffectView,
    };
    use objc2_foundation::{MainThreadMarker, NSPoint, NSRange, NSString};

    fn maybe_capture_hud(name: &str) {
        let Ok(dir) = std::env::var("AGENT_DESKTOP_HUD_CAPTURE_DIR") else {
            return;
        };
        let Some(wid) = hud_panel_window_id() else {
            eprintln!("hud_live_smoke: skip capture {name} (no window id)");
            return;
        };
        std::thread::sleep(Duration::from_millis(200));
        let out = PathBuf::from(dir).join(format!("{name}.png"));
        let status = Command::new("screencapture")
            .args([
                "-x",
                "-o",
                "-l",
                &wid.to_string(),
                out.to_str().expect("utf8 path"),
            ])
            .status();
        eprintln!(
            "hud_live_smoke: screencapture -> {status:?} ({})",
            out.display()
        );
    }

    fn body_scroll_and_view(
        mtm: MainThreadMarker,
    ) -> (Retained<NSScrollView>, Retained<NSTextView>) {
        let app = NSApplication::sharedApplication(mtm);
        let panel = app
            .windows()
            .iter()
            .find(|w| w.class().name() == c"AgentDesktopHudPanel")
            .expect("AgentDesktopHudPanel must exist");
        let content = panel.contentView().expect("contentView");
        for chrome in content.subviews() {
            for view in chrome.subviews() {
                if let Ok(scroll) = view.downcast::<NSScrollView>()
                    && let Some(doc) = scroll.documentView()
                    && let Ok(tv) = doc.downcast::<NSTextView>()
                    && !tv.isEditable()
                {
                    return (scroll, tv);
                }
            }
        }
        panic!("read-only body NSTextView not found inside AgentDesktopHudPanel");
    }

    fn set_composer_text(mtm: MainThreadMarker, text: &str) {
        let app = NSApplication::sharedApplication(mtm);
        let panel = app
            .windows()
            .iter()
            .find(|w| w.class().name() == c"AgentDesktopHudPanel")
            .expect("AgentDesktopHudPanel must exist");
        let content = panel.contentView().expect("contentView");
        for chrome in content.subviews() {
            for view in chrome.subviews() {
                if let Ok(scroll) = view.downcast::<NSScrollView>()
                    && let Some(doc) = scroll.documentView()
                    && let Ok(tv) = doc.downcast::<NSTextView>()
                    && tv.isEditable()
                {
                    let ns_text = NSString::from_str(text);
                    tv.setString(&ns_text);
                    tv.setSelectedRange(NSRange::new(ns_text.length(), 0));
                    tv.didChangeText();
                    let _ = panel.makeFirstResponder(Some(&tv));
                    panel.displayIfNeeded();
                    return;
                }
            }
        }
        panic!("editable HudComposerTextView not found inside AgentDesktopHudPanel");
    }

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
        let swallow_mode = hud_hotkey_swallow_mode(mtm);
        assert_ne!(
            swallow_mode,
            HudHotkeySwallowMode::ObserveOnly,
            "expected active global hotkey swallowing (EventTap or Carbon), got {swallow_mode:?}"
        );

        let handle = HudHandle::new();
        let driver_handle = handle.clone();
        std::thread::Builder::new()
            .name("hud-live-smoke-driver".into())
            .spawn(move || {
                // 1. Show collapsed 60pt HUD and verify multi-line typing auto-grows cleanly.
                driver_handle.show();
                sync_on_main(|mtm| {
                    assert!(
                        hud_panel_window_id().is_some(),
                        "HUD window ID must be published when shown"
                    );
                    verify_layer_and_display(mtm, (60.0, 60.0));
                });
                maybe_capture_hud("after_01_collapsed_empty");
                driver_handle.show();
                sync_on_main(|mtm| {
                    set_composer_text(
                        mtm,
                        "These background events shouldn't be shown to me, this is affecting my chat. Also the UI is not useful — I can't see anything, even as I'm typing.",
                    );
                    verify_layer_and_display(mtm, (80.0, 144.0));
                });
                maybe_capture_hud("after_02_typing_multiline");
                driver_handle.show();
                sync_on_main(|mtm| {
                    // Long multi-paragraph prompt clamps smoothly at MAX_INPUT_HEIGHT (144pt bar)
                    // and scrolls without overflowing off-screen.
                    set_composer_text(
                        mtm,
                        "Line 1: checking composer scrolling\nLine 2\nLine 3\nLine 4\nLine 5\nLine 6\nLine 7: end of long prompt",
                    );
                    verify_layer_and_display(mtm, (130.0, 144.0));
                    set_composer_text(mtm, "");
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
                    ephemeral_ack: None,
                });
                driver_handle.set_turn_step_count(4);
                std::thread::sleep(Duration::from_millis(1250));
                sync_on_main(|mtm| {
                    verify_layer_and_display(mtm, (176.0, 560.0));
                    let labels = visible_chrome_labels(mtm);
                    assert!(
                        labels
                            .iter()
                            .any(|s| s.contains("Working · ") && s.contains("step 4") && !s.contains("Working · 0s")),
                        "expected live 1 Hz timer + step 4 in visible HUD labels, got {labels:?}"
                    );
                });

                // 3. Push streaming partial Markdown followed by rich complete Markdown.
                driver_handle.push_live_update(HudLiveUpdate {
                    working: true,
                    append_reply_delta: Some(
                        "## Build Summary\nChecking `hud_markdown.rs` with **unclosed bold\n```rust\nfn main() {\n    println!(\"streaming"
                            .to_string(),
                    ),
                    ..HudLiveUpdate::default()
                });
                sync_on_main(|mtm| {
                    verify_layer_and_display(mtm, (176.0, 560.0));
                    let stats = hud_body_markdown_stats(mtm);
                    assert!(
                        stats.inline_code_count >= 1,
                        "expected inline code chip during streaming, got {stats:?}"
                    );
                    assert_eq!(
                        stats.code_block_count, 1,
                        "unclosed streaming fence must render as code block immediately: {stats:?}"
                    );
                    assert_eq!(
                        stats.visible_code_copy_buttons, 1,
                        "expected visible Copy button on streaming code block: {stats:?}"
                    );
                });
                maybe_capture_hud("after_03a_streaming_partial_markdown");

                let rich_markdown = "\
# Release Check Summary

Everything in `desktop-macos` built cleanly with **zero warnings**, *streaming safety*, **nested *bold+italic***, and ~~legacy plain-text~~ replaced — 你好世界 🚀 (don’t… wait).

## What Changed
- Added `hud_markdown.rs` for pure-Rust parsing
  - Handles **bold**, *italic*, ***both***, and ~~strikethrough~~
  - Preserves `snake_case_ids` cleanly
1. Inline code chips like `cargo test --workspace`
2. Clickable links: [Rust Docs](https://doc.rust-lang.org) and [`DESIGN.md`](file:///tmp/DESIGN.md#L1) (unsafe [script](javascript:alert(1)) & [bad](file://中文测试一下) stay plain text)

> Tip: click **Copy** on any fenced block to grab raw code without fences.

```rust
pub fn render_hud_markdown(input: &str) -> usize {
    let blocks = parse_markdown(input);
    blocks.len()
}
```";
                driver_handle.push_live_update(HudLiveUpdate {
                    working: true,
                    reply_text: Some(rich_markdown.to_string()),
                    ..HudLiveUpdate::default()
                });
                sync_on_main(|mtm| {
                    verify_layer_and_display(mtm, (176.0, 560.0));
                    let stats = hud_body_markdown_stats(mtm);
                    assert!(
                        stats.inline_code_count >= 4,
                        "expected inline code chips, got {stats:?}"
                    );
                    assert_eq!(
                        stats.code_block_count, 1,
                        "expected 1 fenced code block, got {stats:?}"
                    );
                    assert_eq!(
                        stats.visible_code_copy_buttons, 1,
                        "expected 1 visible code-block Copy button, got {stats:?}"
                    );
                    assert_eq!(
                        stats.link_run_count, 2,
                        "expected exactly 2 safe clickable links (javascript: blocked), got {stats:?}"
                    );
                });
                maybe_capture_hud("after_03b_rich_markdown");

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
                driver_handle.show();
                sync_on_main(|mtm| {
                    set_composer_text(
                        mtm,
                        "Great — can you also check whether the background watcher events are persisted cleanly in history.db?",
                    );
                    verify_layer_and_display(mtm, (176.0, 560.0));
                    let labels = visible_chrome_labels(mtm);
                    assert!(
                        labels.iter().any(|s| s.starts_with("Idle · ")),
                        "expected idle footer after working -> idle transition, got {labels:?}"
                    );
                });
                maybe_capture_hud("after_03_expanded_reply_and_typing");
                driver_handle.show();
                sync_on_main(|mtm| {
                    set_composer_text(mtm, "");
                });

                // 4b. Verify latest reply is rendered at the top (ahead of activity trace) and
                // that new replies snap the scroll view to y=0 while metadata-only refreshes
                // preserve manual scroll position.
                let long_reply = (1..=35)
                    .map(|i| format!("Latest reply line {i}: verifying top-pinned HUD scrolling."))
                    .collect::<Vec<_>>()
                    .join("\n");
                driver_handle.push_live_update(HudLiveUpdate {
                    working: false,
                    phase_label: Some("Idle".to_string()),
                    activity_lines: Some(vec!["✓ desktop_snapshot: PowerPoint slide".to_string()]),
                    reply_text: Some(long_reply),
                    ..HudLiveUpdate::default()
                });
                sync_on_main(|mtm| {
                    let (scroll, tv) = body_scroll_and_view(mtm);
                    let rendered = tv.string().to_string();
                    let reply_pos = rendered
                        .find("Latest reply line 1:")
                        .expect("latest reply must appear in rendered body");
                    let trace_pos = rendered
                        .find("desktop_snapshot: PowerPoint slide")
                        .expect("activity trace must appear in rendered body");
                    assert!(
                        reply_pos < trace_pos,
                        "latest reply must render above completed tool trace (reply={reply_pos}, trace={trace_pos})"
                    );
                    let top_y = scroll.contentView().bounds().origin.y;
                    assert!(
                        top_y <= 1.0,
                        "latest reply must keep body scroll pinned at top (got y={top_y})"
                    );

                    // Scroll down manually, then verify a quiet metadata-only update preserves it.
                    tv.scrollPoint(NSPoint::new(0.0, 140.0));
                    let scrolled_y = scroll.contentView().bounds().origin.y;
                    assert!(
                        scrolled_y > 20.0,
                        "manual scroll down should move body origin.y > 20 (got {scrolled_y})"
                    );
                });
                driver_handle.push_live_update(HudLiveUpdate {
                    working: false,
                    tracked_threads: Some(2),
                    context_tokens: Some(20_100),
                    ..HudLiveUpdate::default()
                });
                sync_on_main(|mtm| {
                    let (scroll, _) = body_scroll_and_view(mtm);
                    let preserved_y = scroll.contentView().bounds().origin.y;
                    assert!(
                        preserved_y > 20.0,
                        "metadata-only update must preserve manual scroll (got y={preserved_y})"
                    );
                });
                // Delivering a newer overflowing reply must snap back to y=0 actively (not merely
                // via document shrinking) while keeping document height > viewport height.
                let newer_long_reply = (1..=35)
                    .map(|i| format!("Brand-new top-pinned reply line {i}: still overflows viewport."))
                    .collect::<Vec<_>>()
                    .join("\n");
                driver_handle.push_live_update(HudLiveUpdate {
                    working: false,
                    reply_text: Some(newer_long_reply),
                    ..HudLiveUpdate::default()
                });
                sync_on_main(|mtm| {
                    let (scroll, tv) = body_scroll_and_view(mtm);
                    assert!(
                        tv.string()
                            .to_string()
                            .starts_with("Brand-new top-pinned reply line 1:"),
                        "newest reply must start at top of body, got: {:?}",
                        tv.string().to_string()
                    );
                    let clip_h = scroll.contentView().bounds().size.height;
                    let doc_h = tv.frame().size.height;
                    assert!(
                        doc_h > clip_h + 40.0,
                        "replacement reply must overflow viewport so snap-to-top is genuinely exercised (doc_h={doc_h}, clip_h={clip_h})"
                    );
                    let top_y = scroll.contentView().bounds().origin.y;
                    assert!(
                        top_y <= 1.0,
                        "new overflowing reply must snap scroll back to top (got y={top_y})"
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
                    verify_layer_and_display(mtm, (176.0, 560.0));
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
                maybe_capture_hud("after_04_permission_strip");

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
                    verify_layer_and_display(mtm, (176.0, 560.0));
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
                    verify_layer_and_display(mtm, (176.0, 560.0));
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
                    verify_layer_and_display(mtm, (176.0, 560.0));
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
