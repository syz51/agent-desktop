use std::process::Stdio;
use std::sync::Arc;

use desktop_core::mock::MockBackend;
use desktop_core::{AuditLog, DesktopEngine, PolicyStore, SystemClock};
use desktop_daemon::server::serve_uds;
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::io::{AsyncBufReadExt as _, AsyncWriteExt as _, BufReader};
use tokio::process::Command;
use tokio::sync::watch;

async fn rpc_roundtrip(
    stdin: &mut tokio::process::ChildStdin,
    stdout: &mut BufReader<tokio::process::ChildStdout>,
    msg: Value,
) -> Value {
    let mut line = serde_json::to_vec(&msg).unwrap();
    line.push(b'\n');
    stdin.write_all(&line).await.unwrap();
    stdin.flush().await.unwrap();

    let mut resp = String::new();
    let n = stdout.read_line(&mut resp).await.unwrap();
    assert!(n > 0, "MCP server exited before responding to {msg}");
    serde_json::from_str(&resp).unwrap()
}

#[tokio::test]
async fn compiled_desktop_mcp_binary_full_jsonrpc_flow() {
    let tmp = TempDir::new().unwrap();
    let sock = tmp.path().join("desktopd.sock");

    let engine = Arc::new(DesktopEngine::new(
        Arc::new(MockBackend::new()),
        Arc::new(SystemClock),
        PolicyStore::new(tmp.path().join("policy.toml")),
        AuditLog::new(tmp.path()),
    ));
    let (tx, rx) = watch::channel(false);
    let server_sock = sock.clone();
    let server = tokio::spawn(async move { serve_uds(server_sock, engine, rx).await });
    for _ in 0..50 {
        if sock.exists() {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    let bin = env!("CARGO_BIN_EXE_desktop");
    let mut child = Command::new(bin)
        .args(["--socket", sock.to_str().unwrap(), "mcp"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("spawn desktop mcp");

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    // 1. Initialize handshake.
    let init = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": { "name": "integration-test", "version": "0.1" }
            }
        }),
    )
    .await;
    assert_eq!(init["result"]["serverInfo"]["name"], "agent-desktop");

    // 2. Send initialized notification.
    let mut notif = serde_json::to_vec(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }))
    .unwrap();
    notif.push(b'\n');
    stdin.write_all(&notif).await.unwrap();
    stdin.flush().await.unwrap();

    // 3. tools/list returns all 14 tools with rich schemas for act, wait, overlay, and resume.
    let list = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
    )
    .await;
    let tools = list["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 14);
    assert!(tools.iter().any(|t| t["name"] == "resume"));
    assert!(tools.iter().any(|t| t["name"] == "overlay"));

    let screenshot_tool = tools.iter().find(|t| t["name"] == "screenshot").unwrap();
    assert_eq!(
        screenshot_tool["inputSchema"]["properties"]["max_width"]["type"],
        "integer"
    );

    let act_tool = tools.iter().find(|t| t["name"] == "act").unwrap();
    let act_ops: Vec<&str> = act_tool["inputSchema"]["properties"]["steps"]["items"]["properties"]
        ["op"]["enum"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(act_ops.len(), 18);
    assert!(act_ops.contains(&"open_url"));
    assert!(act_ops.contains(&"open_file"));
    assert!(act_ops.contains(&"move_window"));
    assert!(act_ops.contains(&"read_text"));
    assert!(act_ops.contains(&"set_clipboard"));
    assert!(act_ops.contains(&"overlay"));
    assert!(act_ops.contains(&"session_end"));
    assert_eq!(
        act_tool["inputSchema"]["properties"]["release_after"]["type"],
        "boolean"
    );
    assert_eq!(
        act_tool["inputSchema"]["properties"]["dry_run"]["type"],
        "boolean"
    );
    assert_eq!(
        act_tool["inputSchema"]["properties"]["steps"]["items"]["properties"]["confirm"]["type"],
        "boolean"
    );
    assert_eq!(
        act_tool["inputSchema"]["properties"]["steps"]["items"]["properties"]["until"]["properties"]
            ["kind"]["enum"]
            .as_array()
            .unwrap()
            .len(),
        8
    );

    let wait_tool = tools.iter().find(|t| t["name"] == "wait").unwrap();
    let wait_kinds: Vec<&str> =
        wait_tool["inputSchema"]["properties"]["condition"]["properties"]["kind"]["enum"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
    assert_eq!(wait_kinds.len(), 8);
    assert!(wait_kinds.contains(&"window_title_contains"));
    assert!(wait_kinds.contains(&"title_changed"));
    assert!(wait_kinds.contains(&"settled"));
    assert!(wait_kinds.contains(&"visual_change"));
    assert!(wait_kinds.contains(&"any_of"));
    assert_eq!(
        wait_tool["inputSchema"]["properties"]["after"]["enum"],
        json!(["none", "snapshot", "diff", "screenshot", "annotated"])
    );

    // 4. Call status.
    let status = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": { "name": "status", "arguments": {} }
        }),
    )
    .await;
    assert_eq!(status["result"]["isError"], Value::Bool(false));
    assert!(
        status["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("mock-mac")
    );

    // 5. Call snapshot + batched act + screenshot + session_end.
    let snap = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": { "name": "snapshot", "arguments": {} }
        }),
    )
    .await;
    assert!(
        snap["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("@e3 button \"Save\"")
    );

    let act = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "act",
                "arguments": {
                    "steps": [
                        { "op": "open_app", "app": "Notes" },
                        { "op": "set_text", "ref": "@e2", "text": "fast rust", "replace": true },
                        { "op": "click", "ref": "@e3" },
                        { "op": "read_text", "mode": "value", "ref": "@e2" },
                        { "op": "menu", "app": "Notes", "path": ["File", "New Note"] }
                    ],
                    "after": "snapshot",
                    "release_after": true
                }
            }
        }),
    )
    .await;
    let act_text = act["result"]["content"][0]["text"].as_str().unwrap();
    assert!(act_text.contains("5/5 steps succeeded"));
    assert!(act_text.contains("mock-Value-@e2"));
    assert!(act_text.contains("session released"));

    let shot = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": { "name": "screenshot", "arguments": { "annotate": true, "max_width": 800 } }
        }),
    )
    .await;
    assert_eq!(shot["result"]["content"][0]["type"], "image");
    assert_eq!(shot["result"]["content"][0]["mimeType"], "image/jpeg");
    assert!(
        shot["result"]["content"][1]["text"]
            .as_str()
            .unwrap()
            .contains("800x500")
    );

    let end = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": { "name": "session_end", "arguments": {} }
        }),
    )
    .await;
    assert!(
        end["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("released")
    );

    let ov = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "overlay",
                "arguments": {
                    "items": [
                        { "id": "guide-1", "target": { "ref": "@e3" }, "style": "arrow", "label": "Click here", "ttl_ms": 5000 }
                    ]
                }
            }
        }),
    )
    .await;
    assert_eq!(ov["result"]["isError"], Value::Bool(false));
    assert!(
        ov["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("overlay: 1 active (guide-1)")
    );

    let ov_clear = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": { "name": "overlay", "arguments": { "clear": true } }
        }),
    )
    .await;
    assert_eq!(ov_clear["result"]["content"][0]["text"], "overlay: cleared");

    let dry_act = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {
                "name": "act",
                "arguments": {
                    "dry_run": true,
                    "steps": [
                        { "op": "click", "ref": "@e3", "confirm": true }
                    ]
                }
            }
        }),
    )
    .await;
    assert_eq!(dry_act["result"]["isError"], Value::Bool(false));
    let dry_text = dry_act["result"]["content"][0]["text"].as_str().unwrap();
    assert!(dry_text.contains("act (dry_run): 1/1 steps planned"));
    assert!(dry_text.contains("[confirm]"));

    // Close stdin -> MCP exits cleanly.
    drop(stdin);
    let exit = child.wait().await.unwrap();
    assert!(exit.success());

    let _ = tx.send(true);
    let _ = server.await;
}

#[tokio::test]
async fn compiled_desktop_copilot_mcp_binary_full_jsonrpc_flow() {
    let tmp = TempDir::new().unwrap();
    let mem_dir = tmp.path().join("copilot-mem");
    let missing_sock = tmp.path().join("no-hud.sock");

    let mut child = Command::new(env!("CARGO_BIN_EXE_desktop"))
        .args([
            "copilot",
            "--memory-dir",
            mem_dir.to_str().unwrap(),
            "mcp",
            "--control-socket",
            missing_sock.to_str().unwrap(),
        ])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .expect("spawn desktop copilot mcp");

    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());

    let init = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "test", "version": "0.1" }
            }
        }),
    )
    .await;
    assert_eq!(
        init["result"]["serverInfo"]["name"],
        "agent-desktop-copilot"
    );

    let mut notif = serde_json::to_string(&json!({
        "jsonrpc": "2.0",
        "method": "notifications/initialized"
    }))
    .unwrap();
    notif.push('\n');
    stdin.write_all(notif.as_bytes()).await.unwrap();
    stdin.flush().await.unwrap();

    let list = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list" }),
    )
    .await;
    let tools = list["result"]["tools"].as_array().unwrap();
    assert_eq!(tools.len(), 6);
    for expected in [
        "notify",
        "reminder",
        "history_search",
        "threads",
        "fleet_status",
        "allowlist",
    ] {
        assert!(
            tools.iter().any(|t| t["name"] == expected),
            "expected copilot MCP tool {expected} in tools/list"
        );
    }
    for retired in [
        "host_projects_list",
        "host_sessions_list",
        "host_session_read",
        "host_session_launch",
        "host_session_send",
    ] {
        assert!(
            !tools.iter().any(|t| t["name"] == retired),
            "retired host wrapper tool {retired} must not appear in copilot MCP tools/list"
        );
    }

    // Calling retired host_session_launch on copilot MCP returns an unknown-tool error.
    let retired_call = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 25,
            "method": "tools/call",
            "params": {
                "name": "host_session_launch",
                "arguments": {
                    "project": "agent-desktop",
                    "prompt": "test"
                }
            }
        }),
    )
    .await;
    assert_eq!(retired_call["result"]["isError"], Value::Bool(true));
    assert!(
        retired_call["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("unknown copilot tool")
    );

    // Add and list a reminder over live stdio MCP.
    let add_rem = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "reminder",
                "arguments": {
                    "action": "add",
                    "title": "Check CI",
                    "in_seconds": 120
                }
            }
        }),
    )
    .await;
    assert_eq!(add_rem["result"]["isError"], Value::Bool(false));
    assert!(
        add_rem["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("reminder #1 scheduled")
    );

    // Watch, pin, and list a thread over live stdio MCP.
    let watch = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "threads",
                "arguments": {
                    "action": "watch",
                    "thread_id": "t3-stdio-1",
                    "project": "agent-desktop",
                    "topic": "stdio test",
                    "notify_on_settle": true
                }
            }
        }),
    )
    .await;
    assert_eq!(watch["result"]["isError"], Value::Bool(false));
    assert!(
        watch["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("watching t3-stdio-1")
    );

    // Watch omitting notify_on_settle defaults to false when copilot.toml omits [watcher].
    let watch_default = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "threads",
                "arguments": {
                    "action": "watch",
                    "thread_id": "t3-stdio-default"
                }
            }
        }),
    )
    .await;
    assert_eq!(watch_default["result"]["isError"], Value::Bool(false));
    assert!(
        watch_default["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("notify=false")
    );

    // history_search with omitted query succeeds and lists recent episodes (0 on fresh DB).
    let history_empty = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "history_search",
                "arguments": { "kind": "episodes", "limit": 5 }
            }
        }),
    )
    .await;
    assert_eq!(history_empty["result"]["isError"], Value::Bool(false));
    assert!(
        history_empty["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("0 recent episodes found")
    );

    // fleet_status and allowlist list/add work cleanly over live stdio MCP.
    let fleet_st = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "fleet_status",
                "arguments": { "include_tailscale": false }
            }
        }),
    )
    .await;
    assert_eq!(fleet_st["result"]["isError"], Value::Bool(false));
    assert!(
        fleet_st["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("sandbox_mode=auto")
    );

    let allow_add = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {
                "name": "allowlist",
                "arguments": {
                    "action": "add",
                    "rule": "command(ps)",
                    "reason": "Inspect local processes"
                }
            }
        }),
    )
    .await;
    assert_eq!(allow_add["result"]["isError"], Value::Bool(false));
    assert!(
        allow_add["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("added `command(ps)`")
    );

    let allow_list = rpc_roundtrip(
        &mut stdin,
        &mut stdout,
        json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "allowlist",
                "arguments": { "action": "list" }
            }
        }),
    )
    .await;
    assert_eq!(allow_list["result"]["isError"], Value::Bool(false));
    assert!(
        allow_list["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("command(ps)")
    );

    drop(stdin);
    let exit = child.wait().await.unwrap();
    assert!(exit.success());
}
