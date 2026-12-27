use std::collections::{HashMap, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use desktop_core::menu::{
    MenuTitleMatchRank, classify_menu_title_match, ensure_menu_item_enabled, resolve_menu_segment,
};
use desktop_core::tree::{
    AxNodeData, DEFAULT_PRIMARY_FANOUT, RecordOutcome, SnapshotWalkBuilder, WalkBudget,
    is_decorative_container,
};
use desktop_core::{ResolvedRef, SnapshotRefLru};
use desktop_proto::{
    AppInfo, AppMatchRank, ElementAction, ErrorCode, ReadTextMode, ReadTextResult, Rect, RpcError,
    Snapshot, SnapshotParams, UiNode, WindowInfo, best_matching_window, sanitize_text,
};
use futures_util::future::join_all;
use uuid::Uuid;
use zbus::connection::Builder as ConnBuilder;
use zbus::proxy::{Builder as ProxyBuilder, CacheProperties};
use zbus::{Connection, OwnedObjectPath, Proxy};

const DEFAULT_MAX_DEPTH: usize = 24;
const DEFAULT_MAX_NODES: usize = 250;
const WALK_BUDGET: Duration = Duration::from_millis(250);
const ATSPI_LIVENESS_TIMEOUT: Duration = Duration::from_millis(150);
const ATSPI_REGISTRY_DEST: &str = "org.a11y.atspi.Registry";
const ATSPI_ROOT_PATH: &str = "/org/a11y/atspi/accessible/root";

/// Cached AT-SPI2 bus address resolved from `org.a11y.Bus.GetAddress` so reconnects avoid a
/// redundant session D-Bus round-trip while the accessibility bus stays at the same socket.
static CACHED_ATSPI_ADDR: Mutex<Option<String>> = Mutex::new(None);

#[derive(Clone)]
struct CachedAtSpiConn<C> {
    generation: u64,
    env_addr: Option<String>,
    runtime_id: tokio::runtime::Id,
    conn: C,
}

static NEXT_CONN_GENERATION: AtomicU64 = AtomicU64::new(1);

/// Persistent AT-SPI2 `zbus::Connection` cache keyed by `(AT_SPI_BUS_ADDRESS, runtime_id)` so hot
/// snapshots and semantic actions reuse a single multiplexed D-Bus connection instead of opening
/// a new socket + Hello handshake on every call.
static CACHED_ATSPI_CONN: Mutex<Option<CachedAtSpiConn<Connection>>> = Mutex::new(None);

tokio::task_local! {
    /// Only persist `zbus::Connection` handles created on a long-lived ambient Tokio runtime
    /// (never on a throwaway per-call `current_thread` runtime dropped when `block_on_dbus` exits).
    static ALLOW_CONN_CACHE: bool;
}

/// Outcome of an AT-SPI2 snapshot attempt so callers only fall back when the bus is unavailable.
pub enum AtSpiSnapshotResult {
    Snapshot(Box<Snapshot>),
    /// AT-SPI2 bus is not running or has no registered accessible applications.
    Unavailable,
}

/// Stored AT-SPI2 reference handle mapped to an `@eN` ID.
#[derive(Debug, Clone)]
pub struct AtSpiRefEntry {
    pub ref_id: String,
    pub bus_name: String,
    pub object_path: String,
    pub app: AppInfo,
    pub window_id: Option<u32>,
    pub bounds: Option<Rect>,
    pub actions: Vec<ElementAction>,
    pub is_password: bool,
}

/// Thread-safe LRU store mapping `@eN` element IDs from the most recent snapshots to AT-SPI2
/// object addresses or X11 fallback refs.
#[derive(Default)]
pub struct LinuxRefStore {
    inner: Mutex<SnapshotRefLru<AtSpiRefEntry>>,
}

impl LinuxRefStore {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            inner: Mutex::new(SnapshotRefLru::with_capacity(capacity)),
        }
    }

    pub fn alloc_ref_start(&self, count: usize) -> usize {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc_ref_start(count)
    }

    pub fn insert(&self, snapshot_id: impl Into<String>, entries: HashMap<String, AtSpiRefEntry>) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(snapshot_id, entries);
    }

    pub fn alias_snapshot_refs(&self, snapshot_id: &str, aliases: &[(String, String)]) {
        self.inner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alias_refs(snapshot_id, aliases);
    }

    pub fn get(&self, ref_id: &str) -> Result<AtSpiRefEntry, RpcError> {
        let mut lru = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        lru.get(ref_id).cloned().ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::StaleRef,
                format!("unknown or stale element ref {ref_id:?}"),
                "Take a fresh snapshot to obtain current @eN element refs.",
            )
        })
    }

    pub fn resolve(&self, ref_id: &str) -> Result<ResolvedRef, RpcError> {
        let entry = self.get(ref_id)?;
        Ok(ResolvedRef {
            ref_id: ref_id.to_string(),
            app: entry.app,
            window_id: entry.window_id,
            bounds: entry.bounds,
            actions: entry.actions,
        })
    }
}

/// Run an async D-Bus future safely from synchronous `PlatformBackend` methods.
pub(crate) fn block_on_dbus<F, T>(fut: F) -> Result<T, RpcError>
where
    F: std::future::Future<Output = Result<T, RpcError>> + Send,
    T: Send,
{
    if let Ok(handle) = tokio::runtime::Handle::try_current() {
        tokio::task::block_in_place(|| handle.block_on(ALLOW_CONN_CACHE.scope(true, fut)))
    } else {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("tokio runtime: {e}")))?;
        rt.block_on(ALLOW_CONN_CACHE.scope(false, fut))
    }
}

/// Build a non-caching D-Bus proxy (`CacheProperties::No`) to avoid `AddMatch`/`GetAll` overhead.
pub(crate) async fn uncached_proxy<'a>(
    conn: &'a Connection,
    dest: &'a str,
    path: &'a str,
    iface: &'a str,
) -> Result<Proxy<'a>, RpcError> {
    ProxyBuilder::new(conn)
        .destination(dest)
        .path(path)
        .interface(iface)
        .cache_properties(CacheProperties::No)
        .build()
        .await
        .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("D-Bus proxy build: {e}")))
}

/// Probe whether the AT-SPI2 accessibility D-Bus is reachable.
#[must_use]
pub fn is_atspi_available() -> bool {
    block_on_dbus(async { connect_atspi_bus().await.map(|_| true) }).unwrap_or(false)
}

/// Verify that a cached AT-SPI2 `zbus::Connection` is still open and responsive to D-Bus `Peer.Ping`.
async fn is_atspi_conn_alive(conn: &Connection) -> bool {
    if conn.is_closed() {
        return false;
    }
    tokio::time::timeout(
        ATSPI_LIVENESS_TIMEOUT,
        conn.call_method(
            Some("org.freedesktop.DBus"),
            "/org/freedesktop/DBus",
            Some("org.freedesktop.DBus.Peer"),
            "Ping",
            &(),
        ),
    )
    .await
    .is_ok_and(|res| res.is_ok())
}

fn evict_closed_atspi_conn(conn: &Connection) {
    if !conn.is_closed() {
        return;
    }
    let evicted = {
        let mut guard = CACHED_ATSPI_CONN.lock().unwrap_or_else(|e| e.into_inner());
        if guard.as_ref().is_some_and(|c| c.conn.is_closed()) {
            *guard = None;
            true
        } else {
            false
        }
    };
    if evicted {
        *CACHED_ATSPI_ADDR.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

async fn get_or_connect_cached<C, AliveFn, AliveFut, ConnFn, ConnFut, EvictFn>(
    cache: &Mutex<Option<CachedAtSpiConn<C>>>,
    env_addr: Option<String>,
    runtime_id: tokio::runtime::Id,
    cacheable: bool,
    is_alive: AliveFn,
    connect: ConnFn,
    on_dead_evict: EvictFn,
) -> Result<C, RpcError>
where
    C: Clone,
    AliveFn: FnOnce(C) -> AliveFut,
    AliveFut: std::future::Future<Output = bool>,
    ConnFn: FnOnce() -> ConnFut,
    ConnFut: std::future::Future<Output = Result<C, RpcError>>,
    EvictFn: FnOnce(),
{
    let candidate = if cacheable {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        guard
            .as_ref()
            .filter(|c| c.env_addr == env_addr && c.runtime_id == runtime_id)
            .map(|c| (c.generation, c.conn.clone()))
    } else {
        None
    };

    if let Some((candidate_gen, conn)) = candidate {
        if is_alive(conn.clone()).await {
            return Ok(conn);
        }
        // Only evict and invalidate the cached bus address if this exact connection generation
        // is still in the slot (a concurrent caller may already have replaced it with a live one).
        let evicted = {
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if guard
                .as_ref()
                .is_some_and(|c| c.generation == candidate_gen)
            {
                *guard = None;
                true
            } else {
                false
            }
        };
        if evicted {
            on_dead_evict();
        }
    }

    let fresh = connect().await?;
    if cacheable {
        let generation = NEXT_CONN_GENERATION.fetch_add(1, Ordering::Relaxed);
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        *guard = Some(CachedAtSpiConn {
            generation,
            env_addr,
            runtime_id,
            conn: fresh.clone(),
        });
    }
    Ok(fresh)
}

async fn dial_atspi_bus(env_addr: Option<&str>) -> Result<Connection, RpcError> {
    if let Some(addr) = env_addr {
        return ConnBuilder::address(addr)
            .build()
            .await
            .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("AT-SPI connect: {e}")));
    }

    let cached = CACHED_ATSPI_ADDR
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    if let Some(addr) = cached {
        if let Ok(conn) = ConnBuilder::address(addr.as_str()).build().await {
            return Ok(conn);
        }
        // Clear stale address if the accessibility bus restarted and re-resolve once below.
        *CACHED_ATSPI_ADDR.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }

    let session = Connection::session().await.map_err(|e| {
        RpcError::new(
            ErrorCode::BackendError,
            format!("session D-Bus unavailable: {e}"),
        )
    })?;
    let proxy = uncached_proxy(&session, "org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus").await?;
    let addr: String = proxy.call("GetAddress", &()).await.map_err(|e| {
        RpcError::new(
            ErrorCode::BackendError,
            format!("org.a11y.Bus.GetAddress failed: {e}"),
        )
    })?;
    let trimmed = addr.trim();
    if trimmed.is_empty() {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            "org.a11y.Bus returned empty accessibility bus address",
        ));
    }
    let conn = ConnBuilder::address(trimmed)
        .build()
        .await
        .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("AT-SPI connect: {e}")))?;
    *CACHED_ATSPI_ADDR.lock().unwrap_or_else(|e| e.into_inner()) = Some(trimmed.to_string());
    Ok(conn)
}

async fn connect_atspi_bus() -> Result<Connection, RpcError> {
    let env_addr = std::env::var("AT_SPI_BUS_ADDRESS")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let runtime_id = tokio::runtime::Handle::current().id();
    let cacheable = ALLOW_CONN_CACHE.try_with(|v| *v).unwrap_or(false);
    let dial_env = env_addr.clone();
    get_or_connect_cached(
        &CACHED_ATSPI_CONN,
        env_addr,
        runtime_id,
        cacheable,
        |conn| async move { is_atspi_conn_alive(&conn).await },
        || async move { dial_atspi_bus(dial_env.as_deref()).await },
        || {
            *CACHED_ATSPI_ADDR.lock().unwrap_or_else(|e| e.into_inner()) = None;
        },
    )
    .await
}

/// Take an AT-SPI2 accessibility snapshot.
///
/// Propagates caller errors (`StaleRef`, explicit app `NotFound`) rather than clobbering `store`;
/// returns `Ok(AtSpiSnapshotResult::Unavailable)` only when the AT-SPI2 bus itself is unavailable.
pub fn take_atspi_snapshot(
    store: &LinuxRefStore,
    params: &SnapshotParams,
    fallback_window: Option<&WindowInfo>,
    redact_passwords: bool,
) -> Result<AtSpiSnapshotResult, RpcError> {
    take_atspi_snapshot_inner(store, params, fallback_window, redact_passwords, true)
}

/// Take an ephemeral AT-SPI2 accessibility snapshot without inserting refs into `store`, so
/// internal `WaitCondition::Settled` polling never evicts caller-held `@eN` refs.
pub fn take_atspi_snapshot_ephemeral(
    store: &LinuxRefStore,
    params: &SnapshotParams,
    fallback_window: Option<&WindowInfo>,
    redact_passwords: bool,
) -> Result<AtSpiSnapshotResult, RpcError> {
    take_atspi_snapshot_inner(store, params, fallback_window, redact_passwords, false)
}

fn take_atspi_snapshot_inner(
    store: &LinuxRefStore,
    params: &SnapshotParams,
    fallback_window: Option<&WindowInfo>,
    redact_passwords: bool,
    store_refs: bool,
) -> Result<AtSpiSnapshotResult, RpcError> {
    let started = Instant::now();
    let max_depth = params.max_depth.unwrap_or(DEFAULT_MAX_DEPTH).min(48);
    let max_nodes = params.max_nodes.unwrap_or(DEFAULT_MAX_NODES).min(1000);
    let app_filter = params.app.clone();
    // Validate `root_ref` up-front so expired refs always return `StaleRef`.
    let existing_root = match params.root_ref.as_deref() {
        Some(r) => Some(store.get(r)?),
        None => None,
    };
    let win_hint = fallback_window.cloned();

    let result = block_on_dbus(async move {
        let Ok(conn) = connect_atspi_bus().await else {
            return Ok(None);
        };

        let (start_bus, start_path, app_info, window_title, window_id) =
            if let Some(root_entry) = existing_root {
                if root_entry.bus_name.is_empty() || root_entry.object_path.is_empty() {
                    return Ok(None);
                }
                (
                    root_entry.bus_name,
                    root_entry.object_path,
                    root_entry.app,
                    None,
                    win_hint.as_ref().map(|w| w.id).or(root_entry.window_id),
                )
            } else {
                match find_atspi_target(&conn, app_filter.as_deref(), win_hint.as_ref()).await? {
                    Some(target) => target,
                    None => return Ok(None),
                }
            };

        let fallback_root = UiNode {
            ref_id: "@e1".into(),
            role: "window".into(),
            subrole: None,
            title: window_title.clone(),
            label: None,
            value: None,
            bounds: win_hint.as_ref().map(|w| w.bounds),
            enabled: true,
            focused: win_hint.as_ref().is_some_and(|w| w.focused),
            selected: false,
            actions: Vec::new(),
            children: Vec::new(),
        };

        struct LazyChildrenTail {
            bus: String,
            path: String,
            parent_idx: usize,
            child_depth: usize,
            next_idx: usize,
            total: usize,
        }

        let deadline = Instant::now() + WALK_BUDGET;
        let mut builder = SnapshotWalkBuilder::new(
            (start_bus, start_path),
            WalkBudget::new(max_depth, max_nodes),
        );
        // Defer D-Bus `GetChildAtIndex` calls past `DEFAULT_PRIMARY_FANOUT` until shallower panes
        // finish so wide lists do not burn the 250 ms budget fetching tail items up front.
        let mut lazy_tails: VecDeque<LazyChildrenTail> = VecDeque::new();

        loop {
            let pending = match builder.next_pending() {
                Some(p) => p,
                None => {
                    if builder.is_budget_saturated() {
                        if !lazy_tails.is_empty() {
                            builder.mark_truncated();
                        }
                        break;
                    }
                    if Instant::now() >= deadline {
                        if !lazy_tails.is_empty() {
                            builder.mark_truncated();
                        }
                        break;
                    }
                    let Some(mut tail) = lazy_tails.pop_front() else {
                        break;
                    };
                    if let Ok(p) =
                        uncached_proxy(&conn, &tail.bus, &tail.path, "org.a11y.atspi.Accessible")
                            .await
                    {
                        let batch_end = (tail.next_idx + DEFAULT_PRIMARY_FANOUT).min(tail.total);
                        let batch = get_children_range(&p, tail.next_idx, batch_end).await;
                        builder.enqueue_children_from(
                            tail.parent_idx,
                            tail.child_depth,
                            tail.next_idx,
                            batch,
                        );
                        tail.next_idx = batch_end;
                        if tail.next_idx < tail.total {
                            lazy_tails.push_back(tail);
                        }
                    }
                    continue;
                }
            };
            if Instant::now() >= deadline {
                builder.mark_truncated();
                break;
            }
            let ((bus, path), meta) = pending.into_parts();
            let depth = meta.depth();

            // Single non-caching Accessible proxy reused for role, name, description, interfaces, and children.
            let Ok(acc_proxy) =
                uncached_proxy(&conn, &bus, &path, "org.a11y.atspi.Accessible").await
            else {
                continue;
            };

            // Fetch all 4 independent node properties concurrently in a single D-Bus RTT.
            let (raw_role_res, name_res, desc_res, ifaces_res) = tokio::join!(
                acc_proxy.call::<_, _, String>("GetRoleName", &()),
                acc_proxy.get_property::<String>("Name"),
                acc_proxy.get_property::<String>("Description"),
                acc_proxy.call::<_, _, Vec<String>>("GetInterfaces", &()),
            );
            let raw_role = raw_role_res.unwrap_or_default();
            let (role, is_password) = normalize_atspi_role(&raw_role);
            let name = name_res
                .ok()
                .map(|s| sanitize_text(&s, 120))
                .filter(|s| !s.is_empty());
            let desc = desc_res
                .ok()
                .map(|s| sanitize_text(&s, 120))
                .filter(|s| !s.is_empty());

            let interfaces = ifaces_res.unwrap_or_default();
            let has_action = interfaces.iter().any(|i| i == "org.a11y.atspi.Action");
            let has_editable = interfaces
                .iter()
                .any(|i| i == "org.a11y.atspi.EditableText");
            let has_text = interfaces.iter().any(|i| i == "org.a11y.atspi.Text");
            let has_component = interfaces.iter().any(|i| i == "org.a11y.atspi.Component");

            let mut actions = Vec::new();
            if has_action {
                actions.push(ElementAction::Press);
            }
            if has_editable {
                actions.push(ElementAction::SetValue);
            }

            let want_text_preview = !(is_password && redact_passwords)
                && has_text
                && matches!(role.as_str(), "textfield" | "textarea" | "textfield:secure");
            let likely_decorative = !want_text_preview
                && is_decorative_container(
                    depth,
                    &role,
                    name.as_deref(),
                    desc.as_deref(),
                    None,
                    false,
                    false,
                    &actions,
                );
            let want_extents = !likely_decorative && has_component;

            // Fetch text preview and component geometry concurrently when both are needed.
            let (raw_value, bounds) = tokio::join!(
                async {
                    if is_password && redact_passwords {
                        Some("<redacted>".to_string())
                    } else if want_text_preview {
                        get_text_preview(&conn, &bus, &path)
                            .await
                            .map(|s| sanitize_text(&s, 120))
                            .filter(|s| !s.is_empty())
                    } else {
                        None
                    }
                },
                async {
                    if want_extents {
                        get_extents(&conn, &bus, &path).await
                    } else {
                        None
                    }
                },
            );
            let value = raw_value;
            let decorative = is_decorative_container(
                depth,
                &role,
                name.as_deref(),
                desc.as_deref(),
                value.as_deref(),
                false,
                false,
                &actions,
            );
            let bounds = if decorative { None } else { bounds };

            let entry = (!decorative).then(|| AtSpiRefEntry {
                ref_id: String::new(),
                bus_name: bus.clone(),
                object_path: path.clone(),
                app: app_info.clone(),
                window_id,
                bounds,
                actions: actions.clone(),
                is_password,
            });

            let data = AxNodeData {
                role,
                subrole: None,
                title: name,
                label: desc,
                value,
                bounds,
                enabled: true,
                focused: false,
                selected: false,
                actions,
            };

            match builder.record_node(meta, data, entry) {
                RecordOutcome::Expand(node_idx) => {
                    let raw_count: i32 = acc_proxy.get_property("ChildCount").await.unwrap_or(0);
                    let total = raw_count.clamp(0, 64) as usize;
                    if raw_count > 64 {
                        builder.mark_truncated();
                    }
                    let first_end = total.min(DEFAULT_PRIMARY_FANOUT);
                    let first_batch = get_children_range(&acc_proxy, 0, first_end).await;
                    builder.enqueue_children_from(node_idx, depth + 1, 0, first_batch);
                    if first_end < total {
                        lazy_tails.push_back(LazyChildrenTail {
                            bus,
                            path,
                            parent_idx: node_idx,
                            child_depth: depth + 1,
                            next_idx: first_end,
                            total,
                        });
                    }
                }
                RecordOutcome::CheckChildrenForTruncation => {
                    let count: i32 = acc_proxy.get_property("ChildCount").await.unwrap_or(0);
                    if count > 0 {
                        builder.mark_truncated();
                    }
                }
                RecordOutcome::Done => {}
            }
        }

        let mut output = if store_refs {
            builder.finish_with_seq(fallback_root, |count| store.alloc_ref_start(count))
        } else {
            builder.finish_with_seq(fallback_root, |_| 1)
        };
        if store_refs {
            for (ref_id, entry) in &mut output.refs {
                entry.ref_id.clone_from(ref_id);
            }
        }

        let snapshot = Snapshot {
            snapshot_id: if store_refs {
                format!("snap_{}", Uuid::new_v4().simple())
            } else {
                "ephemeral".into()
            },
            app: app_info,
            window_id,
            window_title,
            window_bounds: win_hint.as_ref().map(|w| w.bounds).or(output.root.bounds),
            truncated: output.truncated,
            total_nodes: output.total_visited,
            emitted_nodes: output.emitted_nodes,
            elapsed_ms: started.elapsed().as_millis() as u64,
            root: output.root,
        };
        Ok(Some((snapshot, output.refs)))
    })?;

    match result {
        Some((snapshot, entries)) => {
            if store_refs {
                store.insert(snapshot.snapshot_id.clone(), entries);
            }
            Ok(AtSpiSnapshotResult::Snapshot(Box::new(snapshot)))
        }
        None => Ok(AtSpiSnapshotResult::Unavailable),
    }
}

/// Build a clean fallback snapshot from X11 windows when AT-SPI2 is absent (e.g. minimal Xvfb).
pub fn fallback_window_snapshot(
    store: &LinuxRefStore,
    windows: &[WindowInfo],
    params: &SnapshotParams,
) -> Snapshot {
    fallback_window_snapshot_inner(store, windows, params, true)
}

/// Ephemeral X11 fallback snapshot that does not allocate or evict `LinuxRefStore` slots.
pub fn fallback_window_snapshot_ephemeral(
    store: &LinuxRefStore,
    windows: &[WindowInfo],
    params: &SnapshotParams,
) -> Snapshot {
    fallback_window_snapshot_inner(store, windows, params, false)
}

fn fallback_window_snapshot_inner(
    store: &LinuxRefStore,
    windows: &[WindowInfo],
    params: &SnapshotParams,
    store_refs: bool,
) -> Snapshot {
    let mut entries = HashMap::new();
    let ref_id = if store_refs {
        format!("@e{}", store.alloc_ref_start(1))
    } else {
        "@e1".into()
    };
    let chosen = params
        .window_id
        .and_then(|wid| windows.iter().find(|w| w.id == wid))
        .or_else(|| {
            params
                .app
                .as_deref()
                .and_then(|q| best_matching_window(windows, q))
        })
        .or_else(|| windows.iter().find(|w| w.focused))
        .or_else(|| windows.first());

    let (app, window_id, window_title, window_bounds, root) = if let Some(w) = chosen {
        entries.insert(
            ref_id.clone(),
            AtSpiRefEntry {
                ref_id: ref_id.clone(),
                bus_name: String::new(),
                object_path: String::new(),
                app: w.app.clone(),
                window_id: Some(w.id),
                bounds: Some(w.bounds),
                actions: vec![ElementAction::Press],
                is_password: false,
            },
        );
        let root = UiNode {
            ref_id,
            role: "window".into(),
            subrole: None,
            title: (!w.title.is_empty()).then(|| sanitize_text(&w.title, 120)),
            label: Some(sanitize_text(&w.app.name, 80)),
            value: None,
            bounds: Some(w.bounds),
            enabled: true,
            focused: w.focused,
            selected: false,
            actions: vec![ElementAction::Press],
            children: Vec::new(),
        };
        (
            w.app.clone(),
            Some(w.id),
            Some(w.title.clone()),
            Some(w.bounds),
            root,
        )
    } else {
        let app = AppInfo {
            name: "desktop".into(),
            bundle_id: None,
            pid: None,
            path: None,
            running: true,
        };
        entries.insert(
            ref_id.clone(),
            AtSpiRefEntry {
                ref_id: ref_id.clone(),
                bus_name: String::new(),
                object_path: String::new(),
                app: app.clone(),
                window_id: None,
                bounds: None,
                actions: Vec::new(),
                is_password: false,
            },
        );
        let root = UiNode {
            ref_id,
            role: "application".into(),
            subrole: None,
            title: Some("desktop (AT-SPI2 unavailable; use screenshot + coordinates)".into()),
            label: None,
            value: None,
            bounds: None,
            enabled: true,
            focused: false,
            selected: false,
            actions: Vec::new(),
            children: Vec::new(),
        };
        (app, None, None, None, root)
    };

    let snapshot_id = if store_refs {
        let id = format!("snap_{}", Uuid::new_v4().simple());
        store.insert(id.clone(), entries);
        id
    } else {
        "ephemeral".into()
    };
    Snapshot {
        snapshot_id,
        app,
        window_id,
        window_title,
        window_bounds,
        truncated: false,
        total_nodes: 1,
        emitted_nodes: 1,
        elapsed_ms: 0,
        root,
    }
}

/// Perform semantic background click via AT-SPI2 `Action.DoAction(0)`.
pub fn do_action(entry: &AtSpiRefEntry) -> Result<bool, RpcError> {
    if entry.bus_name.is_empty() || entry.object_path.is_empty() {
        return Ok(false);
    }
    let bus = entry.bus_name.clone();
    let path = entry.object_path.clone();
    block_on_dbus(async move {
        let conn = connect_atspi_bus().await?;
        let proxy =
            uncached_proxy(&conn, bus.as_str(), path.as_str(), "org.a11y.atspi.Action").await?;
        let ok: bool = proxy.call("DoAction", &(0i32,)).await.map_err(|e| {
            evict_closed_atspi_conn(&conn);
            RpcError::new(ErrorCode::BackendError, format!("DoAction failed: {e}"))
        })?;
        Ok(ok)
    })
}

/// Perform zero-focus background text entry via AT-SPI2 `EditableText.SetTextContents`.
pub fn set_editable_text(entry: &AtSpiRefEntry, text: &str) -> Result<bool, RpcError> {
    if entry.bus_name.is_empty() || entry.object_path.is_empty() {
        return Ok(false);
    }
    let bus = entry.bus_name.clone();
    let path = entry.object_path.clone();
    let text_owned = text.to_string();
    block_on_dbus(async move {
        let conn = connect_atspi_bus().await?;
        let proxy = uncached_proxy(
            &conn,
            bus.as_str(),
            path.as_str(),
            "org.a11y.atspi.EditableText",
        )
        .await?;
        let ok: bool = proxy
            .call("SetTextContents", &(text_owned,))
            .await
            .map_err(|e| {
                evict_closed_atspi_conn(&conn);
                RpcError::new(
                    ErrorCode::BackendError,
                    format!("SetTextContents failed: {e}"),
                )
            })?;
        Ok(ok)
    })
}

/// Read text from an AT-SPI2 element (`Text.GetText` or `Text.GetSelection`).
pub fn read_atspi_text(
    entry: &AtSpiRefEntry,
    mode: ReadTextMode,
    redact_passwords: bool,
) -> Result<ReadTextResult, RpcError> {
    if entry.is_password && redact_passwords {
        return Ok(ReadTextResult {
            text: "<redacted>".into(),
            source: "atspi:redacted".into(),
        });
    }
    if entry.bus_name.is_empty() || entry.object_path.is_empty() {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            "element has no live AT-SPI2 handle",
            "Use mode=\"clipboard\" or ensure at-spi2-core is running.",
        ));
    }
    let bus = entry.bus_name.clone();
    let path = entry.object_path.clone();
    block_on_dbus(async move {
        let conn = connect_atspi_bus().await?;
        let proxy =
            uncached_proxy(&conn, bus.as_str(), path.as_str(), "org.a11y.atspi.Text").await?;
        let (raw, source): (String, &str) = match mode {
            ReadTextMode::Selection => {
                let (start, end): (i32, i32) =
                    proxy.call("GetSelection", &(0i32,)).await.unwrap_or((0, 0));
                let s = if end > start {
                    proxy
                        .call("GetText", &(start, end))
                        .await
                        .unwrap_or_default()
                } else {
                    String::new()
                };
                (s, "atspi:selection")
            }
            _ => (
                proxy
                    .call("GetText", &(0i32, -1i32))
                    .await
                    .unwrap_or_default(),
                "atspi:text",
            ),
        };
        Ok(ReadTextResult {
            text: raw,
            source: source.into(),
        })
    })
}

const MAX_MENU_SEARCH_NODES: usize = 512;
const LINUX_MENU_NOT_FOUND_FALLBACK_NEXT: &str =
    "Verify the menu item names with a snapshot of the application.";

/// AT-SPI2 `AtspiStateType` bit positions from `at-spi2-core/atspi/atspi-constants.h`
/// (`org.a11y.atspi.Accessible.GetState` returns a `Vec<u32>` bitmask).
const ATSPI_STATE_INVALID_BIT: u32 = 0;
const ATSPI_STATE_ENABLED_BIT: u32 = 8;
const ATSPI_STATE_SENSITIVE_BIT: u32 = 24;

fn atspi_state_has_bit(states: &[u32], bit: u32) -> bool {
    let word = (bit / 32) as usize;
    let shift = bit % 32;
    states
        .get(word)
        .is_some_and(|bits| (bits & (1u32 << shift)) != 0)
}

/// Decode whether an AT-SPI2 node is enabled and sensitive from `Accessible.GetState()`.
///
/// Returns `None` when the state bitset is empty or contains no valid state bits (e.g.
/// toolkits that do not report AT-SPI2 states) so callers degrade safely. Otherwise requires
/// both `ATSPI_STATE_ENABLED` (bit 8) and `ATSPI_STATE_SENSITIVE` (bit 24).
fn decode_atspi_enabled(states: &[u32]) -> Option<bool> {
    let has_valid_state = states.iter().enumerate().any(|(idx, &word)| {
        let effective = if idx == 0 {
            word & !(1u32 << ATSPI_STATE_INVALID_BIT)
        } else {
            word
        };
        effective != 0
    });
    if !has_valid_state {
        return None;
    }
    Some(
        atspi_state_has_bit(states, ATSPI_STATE_ENABLED_BIT)
            && atspi_state_has_bit(states, ATSPI_STATE_SENSITIVE_BIT),
    )
}

async fn get_states(conn: &Connection, bus: &str, path: &str) -> Option<Vec<u32>> {
    let proxy = uncached_proxy(conn, bus, path, "org.a11y.atspi.Accessible")
        .await
        .ok()?;
    match proxy.call::<_, _, Vec<u32>>("GetState", &()).await {
        Ok(states) => Some(states),
        Err(_) => {
            evict_closed_atspi_conn(conn);
            None
        }
    }
}

async fn invoke_menu_node_with<FStates, StatesFut, FAction, ActionFut>(
    app_name: &str,
    path: &[String],
    fetch_states: FStates,
    do_action: FAction,
) -> Result<String, RpcError>
where
    FStates: FnOnce() -> StatesFut,
    StatesFut: std::future::Future<Output = Option<Vec<u32>>>,
    FAction: FnOnce() -> ActionFut,
    ActionFut: std::future::Future<Output = Result<bool, RpcError>>,
{
    let enabled = fetch_states()
        .await
        .as_deref()
        .and_then(decode_atspi_enabled);
    ensure_menu_item_enabled(enabled, app_name, path)?;
    let invoked = do_action().await?;
    if !invoked {
        return Err(RpcError::with_next(
            ErrorCode::BackendError,
            format!(
                "AT-SPI menu action returned false for {} in {app_name}",
                path.join(" > ")
            ),
            "Ensure the menu item is enabled and activatable in the current window state, or verify the menu path with a snapshot.",
        ));
    }
    Ok(format!(
        "invoked AT-SPI menu {} > {}",
        app_name,
        path.join(" > ")
    ))
}

/// Invoke an application menu item via AT-SPI2 by path (e.g. `["File", "New"]`).
pub fn invoke_menu(app: &str, path: &[String]) -> Result<String, RpcError> {
    if path.is_empty() {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            "menu path cannot be empty",
        ));
    }
    let app_owned = app.to_string();
    let path_owned = path.to_vec();
    block_on_dbus(async move {
        let conn = connect_atspi_bus().await?;
        let Some((bus, root_path, _, _, _)) =
            find_atspi_target(&conn, Some(&app_owned), None).await?
        else {
            return Err(RpcError::with_next(
                ErrorCode::NotFound,
                format!("no accessible application found for {app_owned:?}"),
                "Ensure at-spi2-core is running and the target app is open.",
            ));
        };

        let mut current = (bus, root_path);
        for segment in &path_owned {
            current =
                find_menu_child(&conn, &app_owned, &current.0, &current.1, segment, 4).await?;
        }
        let (target_bus, target_path) = current;
        invoke_menu_node_with(
            &app_owned,
            &path_owned,
            || get_states(&conn, &target_bus, &target_path),
            || async {
                let proxy = uncached_proxy(
                    &conn,
                    target_bus.as_str(),
                    target_path.as_str(),
                    "org.a11y.atspi.Action",
                )
                .await?;
                proxy.call("DoAction", &(0i32,)).await.map_err(|e| {
                    evict_closed_atspi_conn(&conn);
                    RpcError::with_next(
                        ErrorCode::BackendError,
                        format!("menu DoAction failed: {e}"),
                        "Verify the target app and menu item are still available with a snapshot.",
                    )
                })
            },
        )
        .await
    })
}

async fn find_menu_child(
    conn: &Connection,
    app_name: &str,
    bus: &str,
    path: &str,
    segment: &str,
    max_depth: usize,
) -> Result<(String, String), RpcError> {
    find_menu_child_with(
        app_name,
        (bus.to_string(), path.to_string()),
        segment,
        max_depth,
        MAX_MENU_SEARCH_NODES,
        |cur_bus, cur_path| async move {
            let Ok(proxy) =
                uncached_proxy(conn, &cur_bus, &cur_path, "org.a11y.atspi.Accessible").await
            else {
                return Vec::new();
            };
            get_children_via(&proxy).await
        },
        |cbus, cpath| async move {
            let Ok(cproxy) = uncached_proxy(conn, &cbus, &cpath, "org.a11y.atspi.Accessible").await
            else {
                return None;
            };
            Some(cproxy.get_property("Name").await.unwrap_or_default())
        },
    )
    .await
}

async fn find_menu_child_with<FChildren, ChildrenFut, FName, NameFut>(
    app_name: &str,
    root: (String, String),
    segment: &str,
    max_depth: usize,
    max_nodes: usize,
    mut fetch_children: FChildren,
    mut fetch_name: FName,
) -> Result<(String, String), RpcError>
where
    FChildren: FnMut(String, String) -> ChildrenFut,
    ChildrenFut: std::future::Future<Output = Vec<(String, String)>>,
    FName: FnMut(String, String) -> NameFut,
    NameFut: std::future::Future<Output = Option<String>>,
{
    let mut queue = VecDeque::new();
    queue.push_back((root.0, root.1, 0usize));
    let mut visited = 0usize;
    let mut candidates: Vec<(String, String, String)> = Vec::new();

    while let Some((cur_bus, cur_path, depth)) = queue.pop_front() {
        if depth >= max_depth || visited >= max_nodes {
            continue;
        }
        for (cbus, cpath) in fetch_children(cur_bus, cur_path).await {
            if visited >= max_nodes {
                break;
            }
            visited += 1;
            let Some(name) = fetch_name(cbus.clone(), cpath.clone()).await else {
                continue;
            };
            if classify_menu_title_match(segment, &name) == Some(MenuTitleMatchRank::Exact) {
                return Ok((cbus, cpath));
            }
            if !name.trim().is_empty() {
                candidates.push((name, cbus.clone(), cpath.clone()));
            }
            if depth + 1 < max_depth {
                queue.push_back((cbus, cpath, depth + 1));
            }
        }
    }

    let idx = resolve_menu_segment(
        app_name,
        segment,
        candidates.iter().map(|(name, _, _)| name.as_str()),
        LINUX_MENU_NOT_FOUND_FALLBACK_NEXT,
    )?;
    let (_, found_bus, found_path) = candidates.swap_remove(idx);
    Ok((found_bus, found_path))
}

async fn find_atspi_target(
    conn: &Connection,
    app_filter: Option<&str>,
    win_hint: Option<&WindowInfo>,
) -> Result<Option<(String, String, AppInfo, Option<String>, Option<u32>)>, RpcError> {
    let Ok(root_proxy) = uncached_proxy(
        conn,
        ATSPI_REGISTRY_DEST,
        ATSPI_ROOT_PATH,
        "org.a11y.atspi.Accessible",
    )
    .await
    else {
        return Ok(None);
    };
    let apps = get_children_via(&root_proxy).await;
    if apps.is_empty() {
        return Ok(None);
    }

    if let Some(explicit) = app_filter
        && explicit.trim().is_empty()
    {
        return Err(RpcError::with_next(
            ErrorCode::NotFound,
            format!("no accessible AT-SPI2 application matching {explicit:?}"),
            "Open the application or call list_windows to inspect available apps.",
        ));
    }

    // Fetch all registered AT-SPI2 app names concurrently with a tight per-app timeout so a
    // single hung or suspended desktop app cannot stall discovery for zbus's 25 s default timeout.
    const APP_NAME_TIMEOUT: Duration = Duration::from_millis(150);
    let named_apps: Vec<Option<(String, String, String)>> =
        join_all(apps.iter().map(|(bus, path)| async move {
            tokio::time::timeout(APP_NAME_TIMEOUT, async {
                let p = uncached_proxy(conn, bus, path, "org.a11y.atspi.Accessible")
                    .await
                    .ok()?;
                let name: String = p.get_property("Name").await.unwrap_or_default();
                Some((bus.clone(), path.clone(), name))
            })
            .await
            .ok()
            .flatten()
        }))
        .await;

    let mut chosen: Option<(AppMatchRank, String, String, String)> = None;
    for (bus, path, name) in named_apps.into_iter().flatten() {
        if let Some(explicit) = app_filter {
            let probe = AppInfo {
                name: name.clone(),
                bundle_id: None,
                pid: None,
                path: None,
                running: true,
            };
            let rank = probe.match_rank(explicit).or_else(|| {
                win_hint
                    .filter(|w| w.app.matches_query(explicit))
                    .map(|w| w.app.name.as_str())
                    .and_then(|hint_name| probe.match_rank(hint_name))
            });
            if let Some(rank) = rank {
                let better = chosen
                    .as_ref()
                    .is_none_or(|(best_rank, _, _, _)| rank > *best_rank);
                if better {
                    chosen = Some((rank, bus, path, name));
                    if rank == AppMatchRank::Exact {
                        break;
                    }
                }
            }
        } else if let Some(hint) = win_hint {
            let probe = AppInfo {
                name: name.clone(),
                bundle_id: None,
                pid: None,
                path: None,
                running: true,
            };
            if let Some(rank) = probe.match_rank(&hint.app.name) {
                let better = chosen
                    .as_ref()
                    .is_none_or(|(best_rank, _, _, _)| rank > *best_rank);
                if better {
                    chosen = Some((rank, bus, path, name));
                    if rank == AppMatchRank::Exact {
                        break;
                    }
                }
            }
        } else if !name.is_empty() {
            chosen = Some((AppMatchRank::Exact, bus, path, name));
            break;
        }
    }

    let Some((_, app_bus, app_path, app_name)) = chosen else {
        if let Some(explicit) = app_filter {
            return Err(RpcError::with_next(
                ErrorCode::NotFound,
                format!("no accessible AT-SPI2 application matching {explicit:?}"),
                "Open the application or call list_windows to inspect available apps.",
            ));
        }
        return Ok(None);
    };

    let app_info = win_hint.map(|w| w.app.clone()).unwrap_or(AppInfo {
        name: app_name,
        bundle_id: None,
        pid: None,
        path: None,
        running: true,
    });

    // Prefer first frame/window child of the application so the tree starts at the window.
    if let Ok(app_proxy) =
        uncached_proxy(conn, &app_bus, &app_path, "org.a11y.atspi.Accessible").await
    {
        let windows = get_children_via(&app_proxy).await;
        if let Some((wbus, wpath)) = windows.into_iter().next() {
            let wtitle = if let Ok(wp) =
                uncached_proxy(conn, &wbus, &wpath, "org.a11y.atspi.Accessible").await
            {
                wp.get_property::<String>("Name").await.ok()
            } else {
                None
            };
            return Ok(Some((
                wbus,
                wpath,
                app_info,
                wtitle,
                win_hint.map(|w| w.id),
            )));
        }
    }

    Ok(Some((
        app_bus,
        app_path,
        app_info,
        None,
        win_hint.map(|w| w.id),
    )))
}

async fn get_children_via(proxy: &Proxy<'_>) -> Vec<(String, String)> {
    let count: i32 = proxy.get_property("ChildCount").await.unwrap_or(0);
    let capped = count.clamp(0, 64) as usize;
    get_children_range(proxy, 0, capped).await
}

async fn get_children_range(proxy: &Proxy<'_>, start: usize, end: usize) -> Vec<(String, String)> {
    if start >= end {
        return Vec::new();
    }
    // Issue all `GetChildAtIndex` calls in this batch concurrently, preserving sibling order.
    let results = join_all((start..end).map(|idx| async move {
        proxy
            .call::<_, _, (String, OwnedObjectPath)>("GetChildAtIndex", &(idx as i32,))
            .await
            .ok()
            .filter(|(cbus, cpath)| !cbus.is_empty() && cpath.as_str() != "/org/a11y/atspi/null")
            .map(|(cbus, cpath)| (cbus, cpath.to_string()))
    }))
    .await;
    results.into_iter().flatten().collect()
}

async fn get_extents(conn: &Connection, bus: &str, path: &str) -> Option<Rect> {
    let proxy = uncached_proxy(conn, bus, path, "org.a11y.atspi.Component")
        .await
        .ok()?;
    // coord_type 0 = ATSPI_COORD_TYPE_SCREEN
    let (x, y, w, h): (i32, i32, i32, i32) = proxy.call("GetExtents", &(0u32,)).await.ok()?;
    if w <= 0 || h <= 0 {
        return None;
    }
    Some(Rect {
        x: f64::from(x),
        y: f64::from(y),
        width: f64::from(w),
        height: f64::from(h),
    })
}

async fn get_text_preview(conn: &Connection, bus: &str, path: &str) -> Option<String> {
    let proxy = uncached_proxy(conn, bus, path, "org.a11y.atspi.Text")
        .await
        .ok()?;
    proxy
        .call::<_, _, String>("GetText", &(0i32, 256i32))
        .await
        .ok()
}

/// Normalize AT-SPI2 role names to match `desktop-macos` canonical role names.
#[must_use]
pub fn normalize_atspi_role(raw: &str) -> (String, bool) {
    let lower = raw.trim().to_ascii_lowercase();
    match lower.as_str() {
        "push button" | "push-button" | "toggle button" | "toggle-button" => {
            ("button".into(), false)
        }
        "password text" | "password-text" => ("textfield:secure".into(), true),
        "text" | "entry" | "spin button" | "spin-button" => ("textfield".into(), false),
        "document web" | "document-web" | "document frame" => ("textarea".into(), false),
        "check box" | "check-box" | "check menu item" => ("checkbox".into(), false),
        "radio button" | "radio-button" => ("radio".into(), false),
        "page tab" | "page-tab" => ("tab".into(), false),
        "link" => ("link".into(), false),
        "menu item" | "menu-item" | "menu" => ("menuitem".into(), false),
        "combo box" | "combo-box" => ("popup".into(), false),
        "label" | "static" | "heading" => ("text".into(), false),
        "frame" | "dialog" | "alert" | "window" => ("window".into(), false),
        "application" => ("application".into(), false),
        "panel" | "filler" | "grouping" | "section" | "scroll pane" | "viewport" => {
            ("group".into(), false)
        }
        "" => ("generic".into(), false),
        other => (other.replace(' ', "_"), false),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_atspi_roles_and_marks_passwords() {
        assert_eq!(
            normalize_atspi_role("push button"),
            ("button".into(), false)
        );
        assert_eq!(
            normalize_atspi_role("password text"),
            ("textfield:secure".into(), true)
        );
        assert_eq!(normalize_atspi_role("entry"), ("textfield".into(), false));
        assert_eq!(normalize_atspi_role("page tab"), ("tab".into(), false));
        assert_eq!(normalize_atspi_role("filler"), ("group".into(), false));
    }

    #[test]
    fn fallback_window_snapshot_populates_ref_store() {
        let store = LinuxRefStore::new();
        let win = WindowInfo {
            id: 42,
            app: AppInfo {
                name: "xterm".into(),
                bundle_id: Some("xterm".into()),
                pid: Some(1234),
                path: None,
                running: true,
            },
            title: "Terminal".into(),
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            },
            layer: 0,
            alpha: 1.0,
            display_index: Some(0),
            focused: true,
            minimized: false,
            on_screen: true,
        };
        let snap = fallback_window_snapshot(&store, &[win], &SnapshotParams::default());
        assert_eq!(snap.root.ref_id, "@e1");
        assert_eq!(snap.window_id, Some(42));
        let resolved = store.resolve("@e1").unwrap();
        assert_eq!(resolved.app.name, "xterm");
    }

    fn make_window(id: u32, name: &str, pid: u32) -> WindowInfo {
        WindowInfo {
            id,
            app: AppInfo {
                name: name.into(),
                bundle_id: Some(name.into()),
                pid: Some(pid),
                path: None,
                running: true,
            },
            title: format!("{name} window"),
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            },
            layer: 0,
            alpha: 1.0,
            display_index: Some(0),
            focused: true,
            minimized: false,
            on_screen: true,
        }
    }

    #[test]
    fn linux_ref_store_retains_multi_snapshot_lru_across_apps() {
        let store = LinuxRefStore::new();
        let win_a = make_window(1, "Notes", 1001);
        let win_b = make_window(2, "Calculator", 1002);
        let win_c = make_window(3, "Firefox", 1003);
        let win_d = make_window(4, "Terminal", 1004);

        let snap_a = fallback_window_snapshot(&store, &[win_a], &SnapshotParams::default());
        let snap_b = fallback_window_snapshot(&store, &[win_b], &SnapshotParams::default());
        assert_eq!(snap_a.root.ref_id, "@e1");
        assert_eq!(snap_b.root.ref_id, "@e2");

        // Taking a snapshot of App B does not invalidate App A's ref.
        assert_eq!(
            store.resolve(&snap_a.root.ref_id).unwrap().app.name,
            "Notes"
        );
        assert_eq!(
            store.resolve(&snap_b.root.ref_id).unwrap().app.name,
            "Calculator"
        );

        let snap_c = fallback_window_snapshot(&store, &[win_c], &SnapshotParams::default());
        assert_eq!(snap_c.root.ref_id, "@e3");

        // Touch App A so App B becomes least-recently-used.
        assert_eq!(
            store.resolve(&snap_a.root.ref_id).unwrap().app.name,
            "Notes"
        );

        // Snapshot 4 evicts App B (LRU) while App A, C, and D stay valid.
        let snap_d = fallback_window_snapshot(&store, &[win_d], &SnapshotParams::default());
        assert_eq!(snap_d.root.ref_id, "@e4");

        assert_eq!(
            store.resolve(&snap_b.root.ref_id).unwrap_err().code,
            ErrorCode::StaleRef
        );
        assert_eq!(
            store.resolve(&snap_a.root.ref_id).unwrap().app.name,
            "Notes"
        );
        assert_eq!(
            store.resolve(&snap_c.root.ref_id).unwrap().app.name,
            "Firefox"
        );
        assert_eq!(
            store.resolve(&snap_d.root.ref_id).unwrap().app.name,
            "Terminal"
        );
    }

    #[tokio::test]
    async fn atspi_connection_cache_reuses_live_evicts_dead_and_respects_env_and_runtime() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        #[derive(Clone)]
        struct FakeConn {
            id: usize,
            alive: Arc<AtomicBool>,
        }

        let cache: Mutex<Option<CachedAtSpiConn<FakeConn>>> = Mutex::new(None);
        let rt_id = tokio::runtime::Handle::current().id();
        let dials = Arc::new(AtomicUsize::new(0));
        let evictions = Arc::new(AtomicUsize::new(0));

        let dial_one = |dials: Arc<AtomicUsize>| async move {
            let id = dials.fetch_add(1, Ordering::SeqCst) + 1;
            Ok(FakeConn {
                id,
                alive: Arc::new(AtomicBool::new(true)),
            })
        };

        // 1. Initial call dials and populates cache.
        let c1 = get_or_connect_cached(
            &cache,
            None,
            rt_id,
            true,
            |c: FakeConn| async move { c.alive.load(Ordering::SeqCst) },
            || dial_one(Arc::clone(&dials)),
            || {
                evictions.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await
        .unwrap();
        assert_eq!(c1.id, 1);
        assert_eq!(dials.load(Ordering::SeqCst), 1);

        // 2. Second call while alive reuses c1 without dialing again.
        let c2 = get_or_connect_cached(
            &cache,
            None,
            rt_id,
            true,
            |c: FakeConn| async move { c.alive.load(Ordering::SeqCst) },
            || dial_one(Arc::clone(&dials)),
            || {
                evictions.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await
        .unwrap();
        assert_eq!(c2.id, 1);
        assert_eq!(dials.load(Ordering::SeqCst), 1);
        assert_eq!(evictions.load(Ordering::SeqCst), 0);

        // 3. When c1 dies, liveness probe fails -> evicts stale address & reconnects as c3.
        c1.alive.store(false, Ordering::SeqCst);
        let c3 = get_or_connect_cached(
            &cache,
            None,
            rt_id,
            true,
            |c: FakeConn| async move { c.alive.load(Ordering::SeqCst) },
            || dial_one(Arc::clone(&dials)),
            || {
                evictions.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await
        .unwrap();
        assert_eq!(c3.id, 2);
        assert_eq!(dials.load(Ordering::SeqCst), 2);
        assert_eq!(evictions.load(Ordering::SeqCst), 1);

        // 4. Changing AT_SPI_BUS_ADDRESS does not reuse the previous address's connection.
        let c4 = get_or_connect_cached(
            &cache,
            Some("unix:path=/tmp/custom-atspi".into()),
            rt_id,
            true,
            |c: FakeConn| async move { c.alive.load(Ordering::SeqCst) },
            || dial_one(Arc::clone(&dials)),
            || {
                evictions.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await
        .unwrap();
        assert_eq!(c4.id, 3);
        assert_eq!(dials.load(Ordering::SeqCst), 3);

        // 5. A distinct Tokio runtime ID never reuses a connection tied to another runtime.
        let other_rt_id = std::thread::spawn(|| {
            tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap()
                .handle()
                .id()
        })
        .join()
        .unwrap();
        assert_ne!(rt_id, other_rt_id);
        let c5 = get_or_connect_cached(
            &cache,
            Some("unix:path=/tmp/custom-atspi".into()),
            other_rt_id,
            true,
            |c: FakeConn| async move { c.alive.load(Ordering::SeqCst) },
            || dial_one(Arc::clone(&dials)),
            || {
                evictions.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await
        .unwrap();
        assert_eq!(c5.id, 4);
        assert_eq!(dials.load(Ordering::SeqCst), 4);

        // 6. Non-cacheable throwaway runtime calls neither read nor overwrite the cache.
        let uncached = get_or_connect_cached(
            &cache,
            Some("unix:path=/tmp/custom-atspi".into()),
            other_rt_id,
            false,
            |c: FakeConn| async move { c.alive.load(Ordering::SeqCst) },
            || dial_one(Arc::clone(&dials)),
            || {
                evictions.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await
        .unwrap();
        assert_eq!(uncached.id, 5);
        assert_eq!(cache.lock().unwrap().as_ref().unwrap().conn.id, 4);

        // 7. A slow liveness failure on a stale generation must NOT evict a concurrently replaced
        //    healthy connection or run `on_dead_evict`.
        let stale_evictions = Arc::new(AtomicUsize::new(0));
        let cache_arc = Arc::new(Mutex::new(Some(CachedAtSpiConn {
            generation: 100,
            env_addr: None,
            runtime_id: rt_id,
            conn: FakeConn {
                id: 10,
                alive: Arc::new(AtomicBool::new(false)),
            },
        })));
        let cache_for_alive = Arc::clone(&cache_arc);
        let stale_ev_clone = Arc::clone(&stale_evictions);
        let replaced_during_probe = get_or_connect_cached(
            &cache_arc,
            None,
            rt_id,
            true,
            move |_stale: FakeConn| async move {
                // Simulate concurrent caller B already replacing generation 100 with live 101.
                *cache_for_alive.lock().unwrap() = Some(CachedAtSpiConn {
                    generation: 101,
                    env_addr: None,
                    runtime_id: rt_id,
                    conn: FakeConn {
                        id: 11,
                        alive: Arc::new(AtomicBool::new(true)),
                    },
                });
                false
            },
            || async {
                Err::<FakeConn, _>(RpcError::new(
                    ErrorCode::BackendError,
                    "simulated dial fail",
                ))
            },
            move || {
                stale_ev_clone.fetch_add(1, Ordering::SeqCst);
            },
        )
        .await;
        assert!(replaced_during_probe.is_err());
        assert_eq!(
            stale_evictions.load(Ordering::SeqCst),
            0,
            "stale liveness failure must not run on_dead_evict after concurrent replacement"
        );
        assert_eq!(
            cache_arc.lock().unwrap().as_ref().unwrap().conn.id,
            11,
            "concurrently installed healthy connection must stay cached"
        );
    }

    #[test]
    fn linux_ephemeral_snapshot_and_alias_refs_preserve_lru_slots() {
        let store = LinuxRefStore::with_capacity(3);
        let win = WindowInfo {
            id: 42,
            title: "Editor".into(),
            app: AppInfo {
                name: "Code".into(),
                bundle_id: Some("code".into()),
                pid: Some(100),
                path: None,
                running: true,
            },
            bounds: Rect {
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            },
            layer: 0,
            alpha: 1.0,
            focused: true,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        };
        let s1 = fallback_window_snapshot(
            &store,
            std::slice::from_ref(&win),
            &SnapshotParams::default(),
        );
        assert_eq!(s1.root.ref_id, "@e1");
        assert!(store.get("@e1").is_ok());

        // 5 ephemeral snapshots must NOT evict s1 or advance the ref sequence.
        for _ in 0..5 {
            let eph = fallback_window_snapshot_ephemeral(
                &store,
                std::slice::from_ref(&win),
                &SnapshotParams::default(),
            );
            assert_eq!(eph.snapshot_id, "ephemeral");
        }
        assert!(store.get("@e1").is_ok());

        // 4 real snapshots with alias_snapshot_refs keep "@e1" resolvable past the 3-slot LRU.
        for _ in 0..4 {
            let next = fallback_window_snapshot(
                &store,
                std::slice::from_ref(&win),
                &SnapshotParams::default(),
            );
            store.alias_snapshot_refs(
                &next.snapshot_id,
                &[("@e1".into(), next.root.ref_id.clone())],
            );
        }
        assert_eq!(store.resolve("@e1").unwrap().ref_id, "@e1");
    }

    #[tokio::test]
    async fn find_menu_child_with_matches_unicode_ellipsis_and_reports_available_titles() {
        let tree: HashMap<&str, (&str, Vec<&str>)> = HashMap::from([
            ("/file", ("File", vec!["/file/menu"])),
            (
                "/file/menu",
                (
                    "",
                    vec![
                        "/file/sep",
                        "/file/open_ellipsis",
                        "/file/open_exact",
                        "/file/save_as",
                        "/file/uber",
                    ],
                ),
            ),
            ("/file/sep", ("", vec![])),
            ("/file/open_ellipsis", ("Open…", vec![])),
            ("/file/open_exact", ("Open", vec![])),
            ("/file/save_as", ("Save As…", vec![])),
            ("/file/uber", ("Über…", vec![])),
        ]);

        let search = |segment: &str| {
            let tree = &tree;
            let segment = segment.to_string();
            async move {
                find_menu_child_with(
                    "Editor",
                    ("bus".into(), "/file".into()),
                    &segment,
                    4,
                    64,
                    |_, path| {
                        let children = tree
                            .get(path.as_str())
                            .map(|(_, c)| {
                                c.iter()
                                    .map(|p| ("bus".to_string(), (*p).to_string()))
                                    .collect()
                            })
                            .unwrap_or_default();
                        async move { children }
                    },
                    |_, path| {
                        let name = tree.get(path.as_str()).map(|(n, _)| (*n).to_string());
                        async move { name }
                    },
                )
                .await
            }
        };

        // Exact match beats earlier ellipsis-relaxed sibling.
        let (_, path) = search("Open").await.unwrap();
        assert_eq!(path, "/file/open_exact");

        // ASCII `...` prefers `Open…` over plain `Open`.
        let (_, path) = search("Open...").await.unwrap();
        assert_eq!(path, "/file/open_ellipsis");

        // Omitted ellipsis and Unicode case-folding both match cleanly.
        let (_, path) = search("save as").await.unwrap();
        assert_eq!(path, "/file/save_as");
        let (_, path) = search("über").await.unwrap();
        assert_eq!(path, "/file/uber");

        // NotFound lists discovered non-empty titles and omits empty container/separator names.
        let err = search("Export").await.unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);
        let next = err.next.as_deref().unwrap_or("");
        assert!(next.contains("\"Open…\""), "next: {next}");
        assert!(next.contains("\"Open\""), "next: {next}");
        assert!(next.contains("\"Save As…\""), "next: {next}");
        assert!(next.contains("\"Über…\""), "next: {next}");
        assert!(
            !next.contains("\"\""),
            "empty titles must be filtered: {next}"
        );
    }

    #[test]
    fn decode_atspi_enabled_handles_enabled_disabled_insensitive_and_empty_bitsets() {
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;
        const SHOWING: u32 = 1u32 << 25;
        const VISIBLE: u32 = 1u32 << 30;
        const INVALID: u32 = 1u32 << ATSPI_STATE_INVALID_BIT;

        // Enabled + sensitive (with or without extra states) => Some(true).
        assert_eq!(decode_atspi_enabled(&[ENABLED | SENSITIVE, 0]), Some(true));
        assert_eq!(
            decode_atspi_enabled(&[ENABLED | SENSITIVE | SHOWING | VISIBLE, 1 << 9]),
            Some(true)
        );

        // Missing ENABLED (disabled) => Some(false).
        assert_eq!(decode_atspi_enabled(&[SENSITIVE | VISIBLE, 0]), Some(false));

        // Missing SENSITIVE (insensitive) => Some(false).
        assert_eq!(decode_atspi_enabled(&[ENABLED | VISIBLE, 0]), Some(false));

        // Non-empty valid state bits lacking both ENABLED and SENSITIVE => Some(false).
        assert_eq!(decode_atspi_enabled(&[VISIBLE, 0]), Some(false));
        assert_eq!(decode_atspi_enabled(&[0, 1 << 9]), Some(false));

        // Empty, all-zero, or INVALID-only bitsets => None (unavailable / degrade safely).
        assert_eq!(decode_atspi_enabled(&[]), None);
        assert_eq!(decode_atspi_enabled(&[0]), None);
        assert_eq!(decode_atspi_enabled(&[0, 0]), None);
        assert_eq!(decode_atspi_enabled(&[INVALID, 0]), None);
    }

    #[tokio::test]
    async fn invoke_menu_node_with_guards_disabled_checks_do_action_and_succeeds() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;
        const VISIBLE: u32 = 1u32 << 30;
        let path = vec!["File".to_string(), "Save".to_string()];

        // 1. Enabled + sensitive item succeeds when DoAction returns true.
        let called = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&called);
        let ok = invoke_menu_node_with(
            "Editor",
            &path,
            || async { Some(vec![ENABLED | SENSITIVE | VISIBLE, 0]) },
            || async move {
                called_clone.store(true, Ordering::SeqCst);
                Ok(true)
            },
        )
        .await
        .unwrap();
        assert_eq!(ok, "invoked AT-SPI menu Editor > File > Save");
        assert!(called.load(Ordering::SeqCst));

        // 2. Disabled item (missing ENABLED) returns BackendError and never calls DoAction.
        let called = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&called);
        let err = invoke_menu_node_with(
            "Editor",
            &path,
            || async { Some(vec![SENSITIVE | VISIBLE, 0]) },
            || async move {
                called_clone.store(true, Ordering::SeqCst);
                Ok(true)
            },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(
            err.message.contains("File > Save") && err.message.contains("disabled"),
            "msg: {}",
            err.message
        );
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(
            !called.load(Ordering::SeqCst),
            "disabled menu item must not invoke DoAction"
        );

        // 3. Insensitive item (missing SENSITIVE) returns BackendError and never calls DoAction.
        let called = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&called);
        let err = invoke_menu_node_with(
            "Editor",
            &path,
            || async { Some(vec![ENABLED | VISIBLE, 0]) },
            || async move {
                called_clone.store(true, Ordering::SeqCst);
                Ok(true)
            },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.message.contains("disabled"), "msg: {}", err.message);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(
            !called.load(Ordering::SeqCst),
            "insensitive menu item must not invoke DoAction"
        );

        // 4. Empty or unavailable GetState degrades safely and still invokes DoAction.
        for states in [None, Some(Vec::new()), Some(vec![0, 0])] {
            let called = Arc::new(AtomicBool::new(false));
            let called_clone = Arc::clone(&called);
            let res = invoke_menu_node_with(
                "Editor",
                &path,
                || async move { states },
                || async move {
                    called_clone.store(true, Ordering::SeqCst);
                    Ok(true)
                },
            )
            .await;
            assert!(res.is_ok(), "unavailable states should degrade safely");
            assert!(called.load(Ordering::SeqCst));
        }

        // 5. DoAction returning false reports BackendError with actionable Next hint.
        let called = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&called);
        let err = invoke_menu_node_with(
            "Editor",
            &path,
            || async { Some(vec![ENABLED | SENSITIVE, 0]) },
            || async move {
                called_clone.store(true, Ordering::SeqCst);
                Ok(false)
            },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(
            err.message.contains("File > Save") && err.message.contains("false"),
            "msg: {}",
            err.message
        );
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(called.load(Ordering::SeqCst));

        // 6. DoAction transport error propagates unchanged.
        let err = invoke_menu_node_with(
            "Editor",
            &path,
            || async { Some(vec![ENABLED | SENSITIVE, 0]) },
            || async {
                Err(RpcError::with_next(
                    ErrorCode::BackendError,
                    "menu DoAction failed: bus error",
                    "retry",
                ))
            },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.message.contains("bus error"), "msg: {}", err.message);
    }
}
