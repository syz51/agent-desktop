use std::sync::Arc;
use std::time::Duration;

use desktop_core::mock::MockBackend;
use desktop_core::{AuditLog, DesktopEngine, PolicyStore, ResolvedOverlayGeometry, SystemClock};
use desktop_daemon::server::serve_uds;
use desktop_proto::{OverlayStyle, Rect};
use serde_json::Value;
use tempfile::TempDir;
use tokio::process::Command;
use tokio::sync::watch;

#[tokio::test]
async fn cli_overlay_subcommand_renders_ref_rect_point_items_json_and_clears() {
    let tmp = TempDir::new().unwrap();
    let sock = tmp.path().join("desktopd.sock");
    let backend = Arc::new(MockBackend::new());
    let engine = Arc::new(DesktopEngine::new(
        backend.clone(),
        Arc::new(SystemClock),
        PolicyStore::new(tmp.path().join("policy.toml")),
        AuditLog::new(tmp.path()),
    ));
    let (tx, rx) = watch::channel(false);
    let s_sock = sock.clone();
    let server = tokio::spawn(async move { serve_uds(s_sock, engine, rx).await });
    for _ in 0..50 {
        if sock.exists() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let bin = env!("CARGO_BIN_EXE_desktop");

    // 1. Target an @e3 ref with callout + dismissible + ttl-ms.
    let out = Command::new(bin)
        .args([
            "--socket",
            sock.to_str().unwrap(),
            "--json",
            "overlay",
            "--id",
            "save-callout",
            "--ref",
            "@e3",
            "--style",
            "callout",
            "--label",
            "Click Save",
            "--color",
            "blue",
            "--ttl-ms",
            "8000",
            "--dismissible",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out.status.success(),
        "desktop overlay --ref failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let parsed: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(parsed["kind"], "overlay");
    assert_eq!(parsed["active"], 1);
    assert_eq!(parsed["ids"][0], "save-callout");

    // Verify backend received the resolved @e3 live screen bounds and retained it after CLI exit.
    {
        let st = backend.state.lock().unwrap();
        assert_eq!(st.active_overlay_annotations.len(), 1);
        assert_eq!(
            st.active_overlay_annotations[0].style,
            OverlayStyle::Callout
        );
        assert!(st.active_overlay_annotations[0].dismissible);
        assert_eq!(
            st.active_overlay_annotations[0].geometry,
            ResolvedOverlayGeometry::Rect(Rect {
                x: 340.0,
                y: 120.0,
                width: 80.0,
                height: 28.0,
            })
        );
    }

    // 2. Add a second item using --point and --style pointer.
    let out_pt = Command::new(bin)
        .args([
            "--socket",
            sock.to_str().unwrap(),
            "overlay",
            "--point",
            "420,260",
            "--style",
            "pointer",
            "--color",
            "#EF4444",
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out_pt.status.success(),
        "desktop overlay --point failed: stderr={}",
        String::from_utf8_lossy(&out_pt.stderr)
    );
    assert!(String::from_utf8_lossy(&out_pt.stdout).contains("overlay: 2 active"));

    // 3. Replace all overlays via --clear --items-json.
    let out_batch = Command::new(bin)
        .args([
            "--socket",
            sock.to_str().unwrap(),
            "overlay",
            "--clear",
            "--items-json",
            r#"[{"id":"r1","target":{"x":10,"y":20,"width":200,"height":40},"style":"box","label":"Search"},{"id":"a1","target":{"x":120,"y":60},"style":"arrow"}]"#,
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out_batch.status.success(),
        "desktop overlay --items-json failed: stderr={}",
        String::from_utf8_lossy(&out_batch.stderr)
    );
    assert!(String::from_utf8_lossy(&out_batch.stdout).contains("overlay: replaced (2 active"));

    // 4. Clear all overlays via --clear.
    let out_clear = Command::new(bin)
        .args(["--socket", sock.to_str().unwrap(), "overlay", "--clear"])
        .output()
        .await
        .unwrap();
    assert!(out_clear.status.success());
    assert_eq!(
        String::from_utf8_lossy(&out_clear.stdout).trim(),
        "overlay: cleared"
    );
    assert!(
        backend
            .state
            .lock()
            .unwrap()
            .active_overlay_annotations
            .is_empty()
    );

    // 5. `desktop act --dry-run` resolves targets, renders numbered preview overlays, and does not mutate.
    let out_dry = Command::new(bin)
        .args([
            "--socket",
            sock.to_str().unwrap(),
            "act",
            "--dry-run",
            r#"[{"op":"click","ref":"@e3"},{"op":"set_text","ref":"@e2","text":"preview","confirm":true}]"#,
        ])
        .output()
        .await
        .unwrap();
    assert!(
        out_dry.status.success(),
        "desktop act --dry-run failed: stderr={}",
        String::from_utf8_lossy(&out_dry.stderr)
    );
    let dry_val: Value = serde_json::from_slice(&out_dry.stdout).unwrap();
    assert_eq!(dry_val["kind"], "act");
    assert_eq!(dry_val["dry_run"], true);
    assert_eq!(dry_val["completed"], 2);
    assert!(dry_val["steps"][0]["preview_bounds"].is_object());
    {
        let st = backend.state.lock().unwrap();
        assert!(st.actions_log.is_empty(), "dry-run must not execute steps");
        assert_eq!(st.active_overlay_annotations.len(), 2);
        assert_eq!(st.active_overlay_annotations[0].id, "dry-run-1");
        assert_eq!(st.active_overlay_annotations[1].id, "dry-run-2");
    }

    // 6. `desktop act` with per-step confirm: true executes on Allow and aborts cleanly on Cancel.
    let out_confirm_ok = Command::new(bin)
        .args([
            "--socket",
            sock.to_str().unwrap(),
            "act",
            r#"[{"op":"click","ref":"@e3","confirm":true}]"#,
        ])
        .output()
        .await
        .unwrap();
    assert!(out_confirm_ok.status.success());
    let ok_val: Value = serde_json::from_slice(&out_confirm_ok.stdout).unwrap();
    assert_eq!(ok_val["completed"], 1);
    assert_eq!(ok_val["steps"][0]["confirmed"], true);

    backend.state.lock().unwrap().actions_log.clear();
    backend.state.lock().unwrap().confirm_result = false;
    let out_confirm_cancel = Command::new(bin)
        .args([
            "--socket",
            sock.to_str().unwrap(),
            "act",
            r#"[{"op":"click","ref":"@e3","confirm":true}]"#,
        ])
        .output()
        .await
        .unwrap();
    assert!(out_confirm_cancel.status.success());
    let cancel_val: Value = serde_json::from_slice(&out_confirm_cancel.stdout).unwrap();
    assert_eq!(cancel_val["completed"], 0);
    assert_eq!(cancel_val["steps"][0]["confirmed"], false);
    assert_eq!(cancel_val["error"]["code"], "policy_denied");
    assert!(backend.state.lock().unwrap().actions_log.is_empty());

    let _ = tx.send(true);
    let _ = server.await;
}
