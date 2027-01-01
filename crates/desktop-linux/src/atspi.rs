use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use desktop_core::menu::{
    MenuTitleMatchRank, classify_menu_title_match, ensure_menu_item_enabled, resolve_menu_segment,
};
use desktop_core::tree::{
    AxNodeData, DEFAULT_PRIMARY_FANOUT, RecordOutcome, SnapshotWalkBuilder, WalkBudget,
    is_decorative_container, is_label_inheriting_wrapper_role, is_primary_interactive_role,
};
use desktop_core::{FastFindResult, ResolvedRef, SnapshotRefLru};
use desktop_proto::{
    AppInfo, AppMatchRank, ElementAction, ErrorCode, FindMatch, FindParams, ReadTextMode,
    ReadTextResult, Rect, RpcError, Snapshot, SnapshotParams, UiNode, WindowInfo,
    best_matching_window, rendered_display_name, sanitize_text,
};
use futures_util::future::join_all;
use uuid::Uuid;
use zbus::connection::Builder as ConnBuilder;
use zbus::proxy::{Builder as ProxyBuilder, CacheProperties};
use zbus::{Connection, OwnedObjectPath, Proxy};

const DEFAULT_MAX_DEPTH: usize = 24;
const DEFAULT_MAX_NODES: usize = 250;
const FIND_MAX_DEPTH: usize = 16;
const FIND_MAX_VISITS: usize = 2_500;
const WALK_BUDGET: Duration = Duration::from_millis(250);
const ATSPI_LIVENESS_TIMEOUT: Duration = Duration::from_millis(150);
const ATSPI_DIAL_TIMEOUT: Duration = Duration::from_millis(1000);
pub(crate) const ATSPI_CALL_TIMEOUT: Duration = Duration::from_millis(500);
const ATSPI_APP_NAME_TIMEOUT: Duration = Duration::from_millis(150);
const ATSPI_MENU_SEARCH_BUDGET: Duration = Duration::from_millis(1000);
const ATSPI_REGISTRY_DEST: &str = "org.a11y.atspi.Registry";
const ATSPI_ROOT_PATH: &str = "/org/a11y/atspi/accessible/root";
/// Maximum number of descendant `Component` refs probed for [`WaylandAtSpiTransform`] detection
/// when `include_bounds=false` on a stored Wayland snapshot whose root frame reports no bounds.
const WAYLAND_TRANSFORM_PROBE_LIMIT: usize = 16;
/// Maximum number of AT-SPI2 nodes visited during bounded `read_text` window/focused target
/// resolution (mirrors `WINDOW_READ_TEXT_MAX_NODES` on macOS).
const WINDOW_READ_TEXT_MAX_NODES: usize = 120;
const REDACTED_PASSWORD_TEXT: &str = "<redacted>";

fn atspi_timeout_error(op: &str, timeout: Duration, next: impl Into<String>) -> RpcError {
    RpcError::with_next(
        ErrorCode::Timeout,
        format!("AT-SPI2 {op} timed out after {}ms", timeout.as_millis()),
        next,
    )
}

async fn run_with_timeout<T, F>(
    timeout: Duration,
    op: &str,
    next: &str,
    fut: F,
) -> Result<T, RpcError>
where
    F: std::future::Future<Output = Result<T, RpcError>>,
{
    match tokio::time::timeout(timeout, fut).await {
        Ok(res) => res,
        Err(_) => Err(atspi_timeout_error(op, timeout, next)),
    }
}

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

/// Coordinate normalization transform mapping raw AT-SPI2 `GetExtents(ATSPI_COORD_TYPE_SCREEN)`
/// rectangles into compositor global logical coordinates:
/// `logical = (raw / scale) + offset`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WaylandAtSpiTransform {
    /// Divisor converting raw physical AT-SPI2 pixels to logical compositor points (`1.0` = unscaled).
    pub scale: f64,
    /// Translation added after dividing by `scale` to reach global compositor coordinates.
    pub offset: (f64, f64),
    /// Whether raw AT-SPI2 coordinates originate in window-local space so follow-up
    /// `snapshot(root_ref = ...)` subtree walks adopt a moved window's compositor origin.
    pub window_local: bool,
}

impl WaylandAtSpiTransform {
    #[must_use]
    pub fn window_local(dx: f64, dy: f64) -> Self {
        Self {
            scale: 1.0,
            offset: (dx, dy),
            window_local: true,
        }
    }

    #[must_use]
    pub fn is_identity(self) -> bool {
        (self.scale - 1.0).abs() <= 1e-6 && self.offset.0 == 0.0 && self.offset.1 == 0.0
    }

    #[must_use]
    pub fn apply(self, bounds: Rect) -> Rect {
        if !bounds.is_finite()
            || !self.scale.is_finite()
            || self.scale <= 0.0
            || !self.offset.0.is_finite()
            || !self.offset.1.is_finite()
        {
            return bounds;
        }
        Rect {
            x: bounds.x / self.scale + self.offset.0,
            y: bounds.y / self.scale + self.offset.1,
            width: bounds.width / self.scale,
            height: bounds.height / self.scale,
        }
    }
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
    /// Coordinate transform applied when this element originated from a Wayland AT-SPI2 client
    /// reporting physical HiDPI pixels and/or `(0, 0)`-based window-local extents.
    /// Preserved so live `resolve_ref` refreshes and follow-up `snapshot(root_ref = ...)` subtree
    /// walks stay aligned with compositor logical coordinates.
    pub wayland_transform: Option<WaylandAtSpiTransform>,
}

/// Thread-safe LRU store mapping `@eN` element IDs from the most recent snapshots to AT-SPI2
/// object addresses or X11 fallback refs.
///
/// Scopes ref LRU windows by the active per-session isolated output (when present) while using a
/// shared monotonic `@eN` allocator so concurrent sessions on distinct outputs never evict or
/// cross-resolve each other's `@eN` handles.
pub struct LinuxRefStore {
    capacity: usize,
    next_ref_seq: AtomicUsize,
    scopes: Mutex<HashMap<Option<String>, SnapshotRefLru<AtSpiRefEntry>>>,
}

impl Default for LinuxRefStore {
    fn default() -> Self {
        Self::new()
    }
}

impl LinuxRefStore {
    #[must_use]
    pub fn new() -> Self {
        Self::with_capacity(desktop_core::DEFAULT_REF_SNAPSHOT_CAPACITY)
    }

    #[must_use]
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            next_ref_seq: AtomicUsize::new(1),
            scopes: Mutex::new(HashMap::new()),
        }
    }

    fn current_scope_key() -> Option<String> {
        desktop_core::current_session_output().map(|o| o.name)
    }

    pub fn alloc_ref_start(&self, count: usize) -> usize {
        let n = count.max(1);
        self.next_ref_seq.fetch_add(n, Ordering::Relaxed)
    }

    pub fn insert(&self, snapshot_id: impl Into<String>, entries: HashMap<String, AtSpiRefEntry>) {
        let key = Self::current_scope_key();
        let cap = self.capacity;
        let mut scopes = self.scopes.lock().unwrap_or_else(|e| e.into_inner());
        scopes
            .entry(key)
            .or_insert_with(|| SnapshotRefLru::with_capacity(cap))
            .insert(snapshot_id, entries);
    }

    pub fn alias_snapshot_refs(&self, snapshot_id: &str, aliases: &[(String, String)]) {
        let key = Self::current_scope_key();
        let mut scopes = self.scopes.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(lru) = scopes.get_mut(&key) {
            lru.alias_refs(snapshot_id, aliases);
        }
    }

    /// Discard all cached `@eN` refs owned by an isolated output when that session ends.
    pub fn remove_scope(&self, output_name: &str) {
        self.scopes
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .remove(&Some(output_name.to_string()));
    }

    pub fn get(&self, ref_id: &str) -> Result<AtSpiRefEntry, RpcError> {
        let key = Self::current_scope_key();
        let mut scopes = self.scopes.lock().unwrap_or_else(|e| e.into_inner());
        scopes
            .get_mut(&key)
            .and_then(|lru| lru.get(ref_id))
            .cloned()
            .ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::StaleRef,
                    format!("unknown or stale element ref {ref_id:?}"),
                    "Take a fresh snapshot to obtain current @eN element refs.",
                )
            })
    }

    /// Return the cached [`ResolvedRef`] without issuing AT-SPI2 D-Bus probes.
    ///
    /// Live resolution (liveness check + bounds refresh) goes through [`resolve_ref`].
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

/// Owned-address variant of [`uncached_proxy`] so the returned `Proxy` borrows only `conn`.
async fn uncached_proxy_owned<'a>(
    conn: &'a Connection,
    dest: String,
    path: String,
    iface: &'static str,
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

async fn dial_atspi_bus_with<C, DialFn, DialFut, ResolveFn, ResolveFut>(
    addr_cache: &Mutex<Option<String>>,
    env_addr: Option<&str>,
    timeout: Duration,
    mut dial: DialFn,
    resolve_addr: ResolveFn,
) -> Result<C, RpcError>
where
    DialFn: FnMut(String) -> DialFut,
    DialFut: std::future::Future<Output = Result<C, RpcError>>,
    ResolveFn: FnOnce() -> ResolveFut,
    ResolveFut: std::future::Future<Output = Result<String, RpcError>>,
{
    let deadline = tokio::time::Instant::now() + timeout;
    let timeout_err = || {
        atspi_timeout_error(
            "bus connection",
            timeout,
            "Check that at-spi2-core / dbus-daemon is responsive and retry, or pass AT_SPI_BUS_ADDRESS.",
        )
    };

    if let Some(addr) = env_addr {
        return tokio::time::timeout_at(deadline, dial(addr.to_string()))
            .await
            .map_err(|_| timeout_err())?;
    }

    let cached = addr_cache.lock().unwrap_or_else(|e| e.into_inner()).clone();
    if let Some(addr) = cached {
        match tokio::time::timeout_at(deadline, dial(addr)).await {
            Ok(Ok(conn)) => return Ok(conn),
            Ok(Err(_)) => {
                // Clear stale address if the accessibility bus restarted and re-resolve once below.
                *addr_cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
            }
            Err(_) => {
                // Clear unresponsive cached address so the next attempt re-resolves fresh.
                *addr_cache.lock().unwrap_or_else(|e| e.into_inner()) = None;
                return Err(timeout_err());
            }
        }
    }

    let addr = tokio::time::timeout_at(deadline, resolve_addr())
        .await
        .map_err(|_| timeout_err())??;
    let trimmed = addr.trim();
    if trimmed.is_empty() {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            "org.a11y.Bus returned empty accessibility bus address",
        ));
    }
    let conn = tokio::time::timeout_at(deadline, dial(trimmed.to_string()))
        .await
        .map_err(|_| timeout_err())??;
    *addr_cache.lock().unwrap_or_else(|e| e.into_inner()) = Some(trimmed.to_string());
    Ok(conn)
}

async fn dial_atspi_bus(env_addr: Option<&str>) -> Result<Connection, RpcError> {
    dial_atspi_bus_with(
        &CACHED_ATSPI_ADDR,
        env_addr,
        ATSPI_DIAL_TIMEOUT,
        |addr| async move {
            ConnBuilder::address(addr.as_str())
                .build()
                .await
                .map_err(|e| RpcError::new(ErrorCode::BackendError, format!("AT-SPI connect: {e}")))
        },
        || async {
            let session = Connection::session().await.map_err(|e| {
                RpcError::new(
                    ErrorCode::BackendError,
                    format!("session D-Bus unavailable: {e}"),
                )
            })?;
            let proxy =
                uncached_proxy(&session, "org.a11y.Bus", "/org/a11y/bus", "org.a11y.Bus").await?;
            proxy.call("GetAddress", &()).await.map_err(|e| {
                RpcError::new(
                    ErrorCode::BackendError,
                    format!("org.a11y.Bus.GetAddress failed: {e}"),
                )
            })
        },
    )
    .await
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
    monitor_scale: Option<f64>,
    redact_passwords: bool,
    wayland_session: bool,
) -> Result<AtSpiSnapshotResult, RpcError> {
    take_atspi_snapshot_inner(
        store,
        params,
        fallback_window,
        monitor_scale,
        redact_passwords,
        wayland_session,
        true,
    )
}

/// Take an ephemeral AT-SPI2 accessibility snapshot without inserting refs into `store`, so
/// internal `WaitCondition::Settled` polling never evicts caller-held `@eN` refs.
pub fn take_atspi_snapshot_ephemeral(
    store: &LinuxRefStore,
    params: &SnapshotParams,
    fallback_window: Option<&WindowInfo>,
    monitor_scale: Option<f64>,
    redact_passwords: bool,
    wayland_session: bool,
) -> Result<AtSpiSnapshotResult, RpcError> {
    take_atspi_snapshot_inner(
        store,
        params,
        fallback_window,
        monitor_scale,
        redact_passwords,
        wayland_session,
        false,
    )
}

struct AtSpiNodeProps {
    data: AxNodeData,
    is_password: bool,
    decorative: bool,
    has_component: bool,
}

#[allow(clippy::too_many_arguments)]
async fn build_atspi_node_props_with<FText, TextFut, FExtents, ExtentsFut>(
    depth: usize,
    raw_role: &str,
    raw_name: Option<&str>,
    raw_desc: Option<&str>,
    interfaces: &[String],
    states: &[u32],
    redact_passwords: bool,
    include_bounds: bool,
    fetch_text_preview: FText,
    fetch_extents: FExtents,
) -> AtSpiNodeProps
where
    FText: FnOnce() -> TextFut,
    TextFut: std::future::Future<Output = Option<String>>,
    FExtents: FnOnce() -> ExtentsFut,
    ExtentsFut: std::future::Future<Output = Option<Rect>>,
{
    let (role, is_password) = normalize_atspi_role(raw_role);
    let name = raw_name
        .map(|s| sanitize_text(s, 120))
        .filter(|s| !s.is_empty());
    let desc = raw_desc
        .map(|s| sanitize_text(s, 120))
        .filter(|s| !s.is_empty());

    let node_states = decode_atspi_node_states(states);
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
            node_states.focused,
            node_states.selected,
            &actions,
        );
    let want_extents = include_bounds && !likely_decorative && has_component;

    // Fetch text preview and component geometry concurrently when both are needed.
    let (value, bounds) = tokio::join!(
        async {
            if is_password && redact_passwords {
                Some(REDACTED_PASSWORD_TEXT.to_string())
            } else if want_text_preview {
                fetch_text_preview()
                    .await
                    .map(|s| sanitize_text(&s, 120))
                    .filter(|s| !s.is_empty())
            } else {
                None
            }
        },
        async {
            if want_extents {
                fetch_extents().await
            } else {
                None
            }
        },
    );
    let decorative = is_decorative_container(
        depth,
        &role,
        name.as_deref(),
        desc.as_deref(),
        value.as_deref(),
        node_states.focused,
        node_states.selected,
        &actions,
    );
    let bounds = if decorative { None } else { bounds };

    let data = AxNodeData {
        role,
        subrole: None,
        title: name,
        label: desc,
        value,
        bounds,
        enabled: node_states.enabled,
        focused: node_states.focused,
        selected: node_states.selected,
        actions,
    };
    AtSpiNodeProps {
        data,
        is_password,
        decorative,
        has_component,
    }
}

struct LazyChildrenTail {
    bus: String,
    path: String,
    parent_idx: usize,
    child_depth: usize,
    next_idx: usize,
    total: usize,
}

#[allow(clippy::too_many_arguments)]
async fn walk_atspi_tree_with<
    H,
    FNode,
    NodeFut,
    FChildCount,
    ChildCountFut,
    FChildrenRange,
    ChildrenRangeFut,
    FLazyRange,
    LazyRangeFut,
>(
    start: (String, String),
    budget: WalkBudget,
    walk_budget: Duration,
    app_info: &AppInfo,
    window_id: Option<u32>,
    mut fetch_node: FNode,
    mut fetch_child_count: FChildCount,
    mut fetch_children_range: FChildrenRange,
    mut fetch_lazy_range: FLazyRange,
) -> SnapshotWalkBuilder<(String, String), AtSpiRefEntry>
where
    H: Clone,
    FNode: FnMut(String, String, usize) -> NodeFut,
    NodeFut: std::future::Future<Output = Option<(AtSpiNodeProps, H)>>,
    FChildCount: FnMut(H) -> ChildCountFut,
    ChildCountFut: std::future::Future<Output = i32>,
    FChildrenRange: FnMut(H, usize, usize) -> ChildrenRangeFut,
    ChildrenRangeFut: std::future::Future<Output = Vec<(String, String)>>,
    FLazyRange: FnMut(String, String, usize, usize) -> LazyRangeFut,
    LazyRangeFut: std::future::Future<Output = Option<Vec<(String, String)>>>,
{
    let deadline = tokio::time::Instant::now() + walk_budget;
    let mut builder = SnapshotWalkBuilder::new(start, budget);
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
                if tokio::time::Instant::now() >= deadline {
                    if !lazy_tails.is_empty() {
                        builder.mark_truncated();
                    }
                    break;
                }
                let Some(mut tail) = lazy_tails.pop_front() else {
                    break;
                };
                let batch_end = (tail.next_idx + DEFAULT_PRIMARY_FANOUT).min(tail.total);
                let Ok(batch_opt) = tokio::time::timeout_at(
                    deadline,
                    fetch_lazy_range(
                        tail.bus.clone(),
                        tail.path.clone(),
                        tail.next_idx,
                        batch_end,
                    ),
                )
                .await
                else {
                    builder.mark_truncated();
                    break;
                };
                if let Some(batch) = batch_opt {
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
        if tokio::time::Instant::now() >= deadline {
            builder.mark_truncated();
            break;
        }
        let ((bus, path), meta) = pending.into_parts();
        let depth = meta.depth();

        let Ok(fetched) =
            tokio::time::timeout_at(deadline, fetch_node(bus.clone(), path.clone(), depth)).await
        else {
            builder.mark_truncated();
            break;
        };
        let Some((props, handle)) = fetched else {
            continue;
        };

        let entry = (!props.decorative).then(|| AtSpiRefEntry {
            ref_id: String::new(),
            bus_name: bus.clone(),
            object_path: path.clone(),
            app: app_info.clone(),
            window_id,
            bounds: props.data.bounds,
            actions: props.data.actions.clone(),
            is_password: props.is_password,
            wayland_transform: None,
        });

        match builder.record_node(meta, props.data, entry) {
            RecordOutcome::Expand(node_idx) => {
                let Ok(raw_count) =
                    tokio::time::timeout_at(deadline, fetch_child_count(handle.clone())).await
                else {
                    builder.mark_truncated();
                    break;
                };
                let total = raw_count.clamp(0, 64) as usize;
                if raw_count > 64 {
                    builder.mark_truncated();
                }
                let first_end = total.min(DEFAULT_PRIMARY_FANOUT);
                let first_batch = if first_end > 0 {
                    let Ok(batch) = tokio::time::timeout_at(
                        deadline,
                        fetch_children_range(handle, 0, first_end),
                    )
                    .await
                    else {
                        builder.mark_truncated();
                        break;
                    };
                    batch
                } else {
                    Vec::new()
                };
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
                let Ok(count) = tokio::time::timeout_at(deadline, fetch_child_count(handle)).await
                else {
                    builder.mark_truncated();
                    break;
                };
                if count > 0 {
                    builder.mark_truncated();
                }
            }
            RecordOutcome::Done => {}
        }
    }

    builder
}

struct RawAtSpiNode<H> {
    raw_role: String,
    name: Option<String>,
    desc: Option<String>,
    interfaces: Vec<String>,
    states: Vec<u32>,
    handle: H,
}

struct AtSpiSnapshotConfig<'a> {
    start: (String, String),
    app_info: AppInfo,
    window_title: Option<String>,
    window_id: Option<u32>,
    win_hint: Option<WindowInfo>,
    monitor_scale: Option<f64>,
    max_depth: usize,
    max_nodes: usize,
    walk_budget: Duration,
    include_bounds: bool,
    redact_passwords: bool,
    wayland_session: bool,
    store_refs: bool,
    existing_is_subtree: bool,
    inherited_transform: Option<WaylandAtSpiTransform>,
    started: Instant,
    store: &'a LinuxRefStore,
}

struct AtSpiWalkHooks<FRaw, FText, FExtents, FChildCount, FChildrenRange, FLazyRange> {
    fetch_raw_node: FRaw,
    fetch_text_preview: FText,
    fetch_extents: FExtents,
    fetch_child_count: FChildCount,
    fetch_children_range: FChildrenRange,
    fetch_lazy_range: FLazyRange,
}

struct AtSpiFindConfig<'a> {
    start: (String, String),
    app_info: AppInfo,
    window_id: Option<u32>,
    win_hint: Option<WindowInfo>,
    monitor_scale: Option<f64>,
    query: &'a str,
    role_filter: Option<&'a str>,
    limit: usize,
    max_depth: usize,
    max_visits: usize,
    walk_budget: Duration,
    redact_passwords: bool,
    wayland_session: bool,
    store: &'a LinuxRefStore,
}

fn pop_round_robin<T>(buckets: &mut VecDeque<VecDeque<T>>) -> Option<T> {
    while let Some(mut bucket) = buckets.pop_front() {
        if let Some(item) = bucket.pop_front() {
            if !bucket.is_empty() {
                buckets.push_back(bucket);
            }
            return Some(item);
        }
    }
    None
}

async fn probe_wayland_transform_for_find<FExtents, ExtentsFut>(
    root_probe: Option<(String, String, String, bool)>,
    first_window_child: Option<(String, String)>,
    component_nodes: Vec<(String, String)>,
    win: Rect,
    monitor_scale: Option<f64>,
    probe_timeout: Duration,
    fetch_extents: &FExtents,
) -> Option<WaylandAtSpiTransform>
where
    FExtents: Fn(String, String) -> ExtentsFut,
    ExtentsFut: std::future::Future<Output = Option<Rect>>,
{
    let deadline = tokio::time::Instant::now() + probe_timeout;
    let mut already_probed: HashSet<(String, String)> = HashSet::new();

    if let Some((bus, path, role, has_component)) = root_probe {
        if has_component {
            already_probed.insert((bus.clone(), path.clone()));
            let probed = tokio::time::timeout_at(deadline, fetch_extents(bus, path))
                .await
                .ok()
                .flatten()
                .filter(|b| b.is_finite() && !b.is_empty());
            if let Some(rb) = probed {
                return detect_wayland_transform_from_root_frame(rb, win, monitor_scale);
            }
        }
        if role == "application"
            && let Some((wbus, wpath)) = first_window_child
        {
            already_probed.insert((wbus.clone(), wpath.clone()));
            let probed = tokio::time::timeout_at(deadline, fetch_extents(wbus, wpath))
                .await
                .ok()
                .flatten()
                .filter(|b| b.is_finite() && !b.is_empty());
            if let Some(rb) = probed {
                return detect_wayland_transform_from_root_frame(rb, win, monitor_scale);
            }
        }
    }

    let mut seen = already_probed;
    let mut candidates = Vec::new();
    for (bus, path) in component_nodes {
        if !bus.is_empty() && !path.is_empty() && seen.insert((bus.clone(), path.clone())) {
            candidates.push((bus, path));
        }
    }
    if candidates.is_empty() {
        return None;
    }

    let selected: Vec<(String, String)> = if candidates.len() <= WAYLAND_TRANSFORM_PROBE_LIMIT {
        candidates
    } else {
        (0..WAYLAND_TRANSFORM_PROBE_LIMIT)
            .map(|i| {
                let idx = i * candidates.len() / WAYLAND_TRANSFORM_PROBE_LIMIT;
                candidates[idx].clone()
            })
            .collect()
    };

    let rects: Vec<Rect> = join_all(selected.into_iter().map(|(bus, path)| async move {
        tokio::time::timeout_at(deadline, fetch_extents(bus, path))
            .await
            .ok()
            .flatten()
            .filter(|b| b.is_finite() && !b.is_empty())
    }))
    .await
    .into_iter()
    .flatten()
    .collect();

    if rects.is_empty() {
        return None;
    }

    let mut stats_1x = DescendantFitStats::new();
    for &r in &rects {
        stats_1x.record_rect(r, win, 1.0);
    }
    detect_wayland_transform_from_descendants(
        stats_1x,
        |scale| {
            let mut stats_sx = DescendantFitStats::new();
            for &r in &rects {
                stats_sx.record_rect(r, win, scale);
            }
            stats_sx
        },
        win,
        monitor_scale,
    )
}

async fn find_atspi_elements_with<
    H,
    FRaw,
    RawFut,
    FText,
    TextFut,
    FExtents,
    ExtentsFut,
    FChildCount,
    ChildCountFut,
    FChildrenRange,
    ChildrenRangeFut,
    FLazyRange,
    LazyRangeFut,
>(
    config: AtSpiFindConfig<'_>,
    mut hooks: AtSpiWalkHooks<FRaw, FText, FExtents, FChildCount, FChildrenRange, FLazyRange>,
) -> FastFindResult
where
    H: Clone,
    FRaw: Fn(String, String) -> RawFut,
    RawFut: std::future::Future<Output = Option<RawAtSpiNode<H>>>,
    FText: Fn(String, String) -> TextFut,
    TextFut: std::future::Future<Output = Option<String>>,
    FExtents: Fn(String, String) -> ExtentsFut,
    ExtentsFut: std::future::Future<Output = Option<Rect>>,
    FChildCount: FnMut(H) -> ChildCountFut,
    ChildCountFut: std::future::Future<Output = i32>,
    FChildrenRange: FnMut(H, usize, usize) -> ChildrenRangeFut,
    ChildrenRangeFut: std::future::Future<Output = Vec<(String, String)>>,
    FLazyRange: FnMut(String, String, usize, usize) -> LazyRangeFut,
    LazyRangeFut: std::future::Future<Output = Option<Vec<(String, String)>>>,
{
    let AtSpiFindConfig {
        start,
        app_info,
        window_id,
        win_hint,
        monitor_scale,
        query,
        role_filter,
        limit,
        max_depth,
        max_visits,
        walk_budget,
        redact_passwords,
        wayland_session,
        store,
    } = config;

    let q = query.trim().to_ascii_lowercase();
    let role_q = role_filter
        .map(|r| r.trim().to_ascii_lowercase())
        .filter(|r| !r.is_empty());
    let limit = limit.max(1);

    struct PendingFindItem {
        bus: String,
        path: String,
        depth: usize,
        path_segs: Vec<String>,
        inherited_wrapper_label: Option<String>,
    }

    struct FindLazyChildrenTail {
        bus: String,
        path: String,
        child_depth: usize,
        child_path_segs: Vec<String>,
        child_inherited_label: Option<String>,
        next_idx: usize,
        total: usize,
    }

    let deadline = tokio::time::Instant::now() + walk_budget;
    let mut cur_level: VecDeque<VecDeque<PendingFindItem>> = VecDeque::new();
    let mut next_level: VecDeque<VecDeque<PendingFindItem>> = VecDeque::new();
    let mut lazy_tails: VecDeque<FindLazyChildrenTail> = VecDeque::new();
    let mut root_bucket = VecDeque::with_capacity(1);
    root_bucket.push_back(PendingFindItem {
        bus: start.0,
        path: start.1,
        depth: 0,
        path_segs: Vec::new(),
        inherited_wrapper_label: None,
    });
    cur_level.push_back(root_bucket);

    let win_bounds = win_hint
        .as_ref()
        .map(|w| w.bounds)
        .filter(|b| b.is_finite());
    let need_wayland_detect = wayland_session && win_bounds.is_some();
    let mut root_probe: Option<(String, String, String, bool)> = None;
    let mut first_window_child: Option<(String, String)> = None;
    let mut component_nodes: Vec<(String, String)> = Vec::new();

    let mut total_visited = 0usize;
    let mut truncated = false;
    let mut raw_matches: Vec<(FindMatch, AtSpiRefEntry)> = Vec::new();

    while raw_matches.len() < limit {
        let next_item = if let Some(item) = pop_round_robin(&mut cur_level) {
            Some(item)
        } else if !next_level.is_empty() {
            cur_level = std::mem::take(&mut next_level);
            pop_round_robin(&mut cur_level)
        } else if !lazy_tails.is_empty() {
            if total_visited >= max_visits || tokio::time::Instant::now() >= deadline {
                truncated = true;
                break;
            }
            let mut tail = lazy_tails.pop_front().expect("checked non-empty");
            let batch_end = (tail.next_idx + DEFAULT_PRIMARY_FANOUT).min(tail.total);
            let Ok(batch_opt) = tokio::time::timeout_at(
                deadline,
                (hooks.fetch_lazy_range)(
                    tail.bus.clone(),
                    tail.path.clone(),
                    tail.next_idx,
                    batch_end,
                ),
            )
            .await
            else {
                truncated = true;
                break;
            };
            if let Some(batch) = batch_opt {
                let mut wave = VecDeque::with_capacity(batch.len());
                for (cbus, cpath) in batch {
                    wave.push_back(PendingFindItem {
                        bus: cbus,
                        path: cpath,
                        depth: tail.child_depth,
                        path_segs: tail.child_path_segs.clone(),
                        inherited_wrapper_label: tail.child_inherited_label.clone(),
                    });
                }
                if !wave.is_empty() {
                    cur_level.push_back(wave);
                }
                tail.next_idx = batch_end;
                if tail.next_idx < tail.total {
                    lazy_tails.push_back(tail);
                }
            }
            continue;
        } else {
            None
        };

        let Some(item) = next_item else {
            break;
        };
        if total_visited >= max_visits || tokio::time::Instant::now() >= deadline {
            truncated = true;
            break;
        }
        total_visited += 1;

        let Ok(raw_opt) = tokio::time::timeout_at(
            deadline,
            (hooks.fetch_raw_node)(item.bus.clone(), item.path.clone()),
        )
        .await
        else {
            truncated = true;
            break;
        };
        let Some(raw) = raw_opt else {
            continue;
        };

        let text_bus = item.bus.clone();
        let text_path = item.path.clone();
        let fetch_text = &hooks.fetch_text_preview;
        let Ok(props) = tokio::time::timeout_at(
            deadline,
            build_atspi_node_props_with(
                item.depth,
                &raw.raw_role,
                raw.name.as_deref(),
                raw.desc.as_deref(),
                &raw.interfaces,
                &raw.states,
                redact_passwords,
                false,
                || fetch_text(text_bus, text_path),
                || async { None },
            ),
        )
        .await
        else {
            truncated = true;
            break;
        };

        if need_wayland_detect {
            if item.depth == 0 {
                root_probe = Some((
                    item.bus.clone(),
                    item.path.clone(),
                    props.data.role.clone(),
                    props.has_component,
                ));
            } else {
                if item.depth == 1
                    && first_window_child.is_none()
                    && props.data.role == "window"
                    && props.has_component
                {
                    first_window_child = Some((item.bus.clone(), item.path.clone()));
                }
                if props.has_component && !props.decorative {
                    component_nodes.push((item.bus.clone(), item.path.clone()));
                }
            }
        }

        if !props.decorative {
            let role_matches = role_q
                .as_deref()
                .is_none_or(|rf| props.data.role.to_ascii_lowercase().contains(rf));
            let has_own_text = props
                .data
                .title
                .as_deref()
                .is_some_and(|s| !s.trim().is_empty())
                || props
                    .data
                    .label
                    .as_deref()
                    .is_some_and(|s| !s.trim().is_empty())
                || props.data.value.as_deref().is_some_and(|s| !s.is_empty());
            let inherited_match = !has_own_text
                && is_primary_interactive_role(&props.data.role)
                && item
                    .inherited_wrapper_label
                    .as_deref()
                    .is_some_and(|lbl| lbl.contains(&q));
            let text_matches = q.is_empty()
                || props
                    .data
                    .title
                    .as_deref()
                    .is_some_and(|t| t.to_ascii_lowercase().contains(&q))
                || props
                    .data
                    .label
                    .as_deref()
                    .is_some_and(|l| l.to_ascii_lowercase().contains(&q))
                || props
                    .data
                    .value
                    .as_deref()
                    .is_some_and(|v| v.to_ascii_lowercase().contains(&q))
                || props.data.role.to_ascii_lowercase().contains(&q)
                || inherited_match;

            if role_matches && text_matches {
                let m = FindMatch {
                    ref_id: String::new(),
                    role: props.data.role.clone(),
                    title: props.data.title.clone(),
                    label: props.data.label.clone(),
                    value: props.data.value.clone(),
                    bounds: None,
                    actions: props.data.actions.clone(),
                    path: item.path_segs.clone(),
                };
                let entry = AtSpiRefEntry {
                    ref_id: String::new(),
                    bus_name: item.bus.clone(),
                    object_path: item.path.clone(),
                    app: app_info.clone(),
                    window_id,
                    bounds: None,
                    actions: props.data.actions.clone(),
                    is_password: props.is_password,
                    wayland_transform: None,
                };
                raw_matches.push((m, entry));
                if raw_matches.len() >= limit {
                    break;
                }
            }
        }

        if item.depth < max_depth {
            let Ok(raw_count) =
                tokio::time::timeout_at(deadline, (hooks.fetch_child_count)(raw.handle.clone()))
                    .await
            else {
                truncated = true;
                break;
            };
            let total = raw_count.clamp(0, 64) as usize;
            if raw_count > 64 {
                truncated = true;
            }
            let first_end = total.min(DEFAULT_PRIMARY_FANOUT);
            if first_end > 0 {
                let Ok(first_batch) = tokio::time::timeout_at(
                    deadline,
                    (hooks.fetch_children_range)(raw.handle, 0, first_end),
                )
                .await
                else {
                    truncated = true;
                    break;
                };
                let mut child_path = item.path_segs;
                let next_inherited = if props.decorative {
                    // Transparently pass an immediate wrapper label through anonymous decorative containers.
                    item.inherited_wrapper_label
                } else {
                    let own_display = rendered_display_name(
                        props.data.title.as_deref(),
                        props.data.label.as_deref(),
                    );
                    let seg = own_display
                        .as_deref()
                        .map(|s| format!("{}:{s}", props.data.role))
                        .unwrap_or_else(|| props.data.role.clone());
                    child_path.push(seg);
                    if is_label_inheriting_wrapper_role(&props.data.role) {
                        if let Some(d) = own_display {
                            Some(d.to_ascii_lowercase())
                        } else {
                            item.inherited_wrapper_label
                        }
                    } else {
                        None
                    }
                };
                let mut bucket = VecDeque::with_capacity(first_batch.len());
                for (cbus, cpath) in first_batch {
                    bucket.push_back(PendingFindItem {
                        bus: cbus,
                        path: cpath,
                        depth: item.depth + 1,
                        path_segs: child_path.clone(),
                        inherited_wrapper_label: next_inherited.clone(),
                    });
                }
                if !bucket.is_empty() {
                    next_level.push_back(bucket);
                }
                if first_end < total {
                    lazy_tails.push_back(FindLazyChildrenTail {
                        bus: item.bus,
                        path: item.path,
                        child_depth: item.depth + 1,
                        child_path_segs: child_path,
                        child_inherited_label: next_inherited,
                        next_idx: first_end,
                        total,
                    });
                }
            }
        }
    }

    let wayland_transform = if !raw_matches.is_empty()
        && need_wayland_detect
        && let Some(win) = win_bounds
    {
        probe_wayland_transform_for_find(
            root_probe,
            first_window_child,
            component_nodes,
            win,
            monitor_scale,
            walk_budget,
            &hooks.fetch_extents,
        )
        .await
    } else {
        None
    };

    let emitted_nodes = raw_matches.len();
    let snapshot_id = format!("snap_{}", Uuid::new_v4().simple());
    let mut matches = Vec::with_capacity(emitted_nodes);
    if emitted_nodes > 0 {
        let start_seq = store.alloc_ref_start(emitted_nodes);
        let mut refs = HashMap::with_capacity(emitted_nodes);
        for (idx, (mut m, mut entry)) in raw_matches.into_iter().enumerate() {
            let ref_id = format!("@e{}", start_seq + idx);
            m.ref_id = ref_id.clone();
            entry.ref_id = ref_id.clone();
            entry.wayland_transform = wayland_transform;
            refs.insert(ref_id, entry);
            matches.push(m);
        }
        // Never insert empty find results into SnapshotRefLru, so polling `Target::Query` or
        // `wait(exists)` with 0 matches cannot evict active `@eN` refs held by the caller.
        store.insert(snapshot_id.clone(), refs);
    }

    FastFindResult {
        snapshot_id,
        app: app_info,
        window_id,
        matches,
        truncated,
        total_nodes: total_visited,
        emitted_nodes,
    }
}

async fn run_atspi_find_session_with<C, FConn, ConnFut, FTarget, TargetFut, FRun, RunFut>(
    connect: FConn,
    find_target: FTarget,
    run_find: FRun,
) -> Result<Option<FastFindResult>, RpcError>
where
    C: Clone,
    FConn: FnOnce() -> ConnFut,
    ConnFut: std::future::Future<Output = Result<C, RpcError>>,
    FTarget: FnOnce(C) -> TargetFut,
    TargetFut: std::future::Future<
            Output = Result<
                Option<(String, String, AppInfo, Option<String>, Option<u32>)>,
                RpcError,
            >,
        >,
    FRun: FnOnce(C, (String, String, AppInfo, Option<String>, Option<u32>)) -> RunFut,
    RunFut: std::future::Future<Output = FastFindResult>,
{
    let conn = match connect().await {
        Ok(conn) => conn,
        Err(err) if err.code == ErrorCode::Timeout => return Err(err),
        Err(_) => return Ok(None),
    };
    let Some(target) = find_target(conn.clone()).await? else {
        return Ok(None);
    };
    Ok(Some(run_find(conn, target).await))
}

fn strip_ui_node_bounds(node: &mut UiNode) {
    node.bounds = None;
    for child in &mut node.children {
        strip_ui_node_bounds(child);
    }
}

fn apply_probed_bounds(node: &mut UiNode, probed: &HashMap<String, Rect>) {
    if let Some(&rect) = probed.get(&node.ref_id) {
        node.bounds = Some(rect);
    }
    for child in &mut node.children {
        apply_probed_bounds(child, probed);
    }
}

fn collect_wayland_probe_candidates(
    node: &UiNode,
    refs: &HashMap<String, AtSpiRefEntry>,
    component_nodes: &HashSet<(String, String)>,
    exclude_ref_id: Option<&str>,
    out: &mut Vec<(String, String, String)>,
) {
    for child in &node.children {
        if Some(child.ref_id.as_str()) != exclude_ref_id
            && let Some(entry) = refs.get(&child.ref_id)
            && !entry.bus_name.is_empty()
            && !entry.object_path.is_empty()
            && component_nodes.contains(&(entry.bus_name.clone(), entry.object_path.clone()))
        {
            out.push((
                child.ref_id.clone(),
                entry.bus_name.clone(),
                entry.object_path.clone(),
            ));
        }
        collect_wayland_probe_candidates(child, refs, component_nodes, exclude_ref_id, out);
    }
}

async fn probe_wayland_bounds_for_transform<FExtents, ExtentsFut>(
    root: &mut UiNode,
    refs: &HashMap<String, AtSpiRefEntry>,
    component_nodes: &HashSet<(String, String)>,
    probe_timeout: Duration,
    fetch_extents: &FExtents,
) where
    FExtents: Fn(String, String) -> ExtentsFut,
    ExtentsFut: std::future::Future<Output = Option<Rect>>,
{
    let deadline = tokio::time::Instant::now() + probe_timeout;
    let is_live_component = |entry: &AtSpiRefEntry| {
        !entry.bus_name.is_empty()
            && !entry.object_path.is_empty()
            && component_nodes.contains(&(entry.bus_name.clone(), entry.object_path.clone()))
    };

    // Fast path: when root is an `application` node (no frame extents of its own),
    // `atspi_root_frame_bounds` only needs the first direct `window` child's extents.
    let mut already_probed: Option<String> = None;
    if root.role == "application"
        && let Some(win_child_ref_id) = root
            .children
            .iter()
            .find(|c| c.role == "window")
            .map(|c| c.ref_id.clone())
        && let Some(entry) = refs.get(&win_child_ref_id).filter(|e| is_live_component(e))
    {
        already_probed = Some(win_child_ref_id.clone());
        let probed = tokio::time::timeout_at(
            deadline,
            fetch_extents(entry.bus_name.clone(), entry.object_path.clone()),
        )
        .await
        .ok()
        .flatten()
        .filter(|b| b.is_finite() && !b.is_empty());
        if let Some(rect) = probed {
            if let Some(win_child) = root
                .children
                .iter_mut()
                .find(|c| c.ref_id == win_child_ref_id)
            {
                win_child.bounds = Some(rect);
            }
            return;
        }
    }

    // Fallback when root frame bounds are absent: probe a bounded, evenly distributed sample
    // of descendant Component refs so `detect_wayland_atspi_transform` can infer HiDPI scale
    // and/or window-local offset without querying the whole tree.
    let mut candidates = Vec::new();
    collect_wayland_probe_candidates(
        root,
        refs,
        component_nodes,
        already_probed.as_deref(),
        &mut candidates,
    );
    if candidates.is_empty() {
        return;
    }

    let selected: Vec<(String, String, String)> =
        if candidates.len() <= WAYLAND_TRANSFORM_PROBE_LIMIT {
            candidates
        } else {
            (0..WAYLAND_TRANSFORM_PROBE_LIMIT)
                .map(|i| {
                    let idx = i * candidates.len() / WAYLAND_TRANSFORM_PROBE_LIMIT;
                    candidates[idx].clone()
                })
                .collect()
        };

    let results = join_all(selected.into_iter().map(|(ref_id, bus, path)| async move {
        let rect = tokio::time::timeout_at(deadline, fetch_extents(bus, path))
            .await
            .ok()
            .flatten()
            .filter(|b| b.is_finite() && !b.is_empty());
        (ref_id, rect)
    }))
    .await;

    let probed_map: HashMap<String, Rect> = results
        .into_iter()
        .filter_map(|(ref_id, rect)| rect.map(|r| (ref_id, r)))
        .collect();
    if !probed_map.is_empty() {
        apply_probed_bounds(root, &probed_map);
    }
}

async fn collect_atspi_snapshot_with<
    H,
    FRaw,
    RawFut,
    FText,
    TextFut,
    FExtents,
    ExtentsFut,
    FChildCount,
    ChildCountFut,
    FChildrenRange,
    ChildrenRangeFut,
    FLazyRange,
    LazyRangeFut,
>(
    config: AtSpiSnapshotConfig<'_>,
    hooks: AtSpiWalkHooks<FRaw, FText, FExtents, FChildCount, FChildrenRange, FLazyRange>,
) -> (Snapshot, HashMap<String, AtSpiRefEntry>)
where
    H: Clone,
    FRaw: Fn(String, String) -> RawFut,
    RawFut: std::future::Future<Output = Option<RawAtSpiNode<H>>>,
    FText: Fn(String, String) -> TextFut,
    TextFut: std::future::Future<Output = Option<String>>,
    FExtents: Fn(String, String) -> ExtentsFut,
    ExtentsFut: std::future::Future<Output = Option<Rect>>,
    FChildCount: FnMut(H) -> ChildCountFut,
    ChildCountFut: std::future::Future<Output = i32>,
    FChildrenRange: FnMut(H, usize, usize) -> ChildrenRangeFut,
    ChildrenRangeFut: std::future::Future<Output = Vec<(String, String)>>,
    FLazyRange: FnMut(String, String, usize, usize) -> LazyRangeFut,
    LazyRangeFut: std::future::Future<Output = Option<Vec<(String, String)>>>,
{
    let AtSpiSnapshotConfig {
        start,
        app_info,
        window_title,
        window_id,
        win_hint,
        monitor_scale,
        max_depth,
        max_nodes,
        walk_budget,
        include_bounds,
        redact_passwords,
        wayland_session,
        store_refs,
        existing_is_subtree,
        inherited_transform,
        started,
        store,
    } = config;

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

    let win_hint_is_none = win_hint.is_none();
    let need_wayland_detect =
        store_refs && wayland_session && inherited_transform.is_none() && win_hint.is_some();
    let track_component_nodes = !include_bounds && need_wayland_detect;
    let component_nodes: Mutex<HashSet<(String, String)>> = Mutex::new(HashSet::new());
    let component_nodes_ref = &component_nodes;

    let fetch_raw_node = &hooks.fetch_raw_node;
    let fetch_text_preview = &hooks.fetch_text_preview;
    let fetch_extents = &hooks.fetch_extents;

    let builder = walk_atspi_tree_with(
        start,
        WalkBudget::new(max_depth, max_nodes),
        walk_budget,
        &app_info,
        window_id,
        |bus, path, depth| async move {
            let raw = fetch_raw_node(bus.clone(), path.clone()).await?;
            let is_wayland_root_candidate = need_wayland_detect
                && !(existing_is_subtree && normalize_atspi_role(&raw.raw_role).0 != "window");
            let fetch_node_bounds =
                include_bounds || (depth == 0 && (win_hint_is_none || is_wayland_root_candidate));
            let text_bus = bus.clone();
            let text_path = path.clone();
            let ext_bus = bus.clone();
            let ext_path = path.clone();
            let props = build_atspi_node_props_with(
                depth,
                &raw.raw_role,
                raw.name.as_deref(),
                raw.desc.as_deref(),
                &raw.interfaces,
                &raw.states,
                redact_passwords,
                fetch_node_bounds,
                || fetch_text_preview(text_bus, text_path),
                || fetch_extents(ext_bus, ext_path),
            )
            .await;
            if track_component_nodes && props.has_component && !props.decorative {
                component_nodes_ref
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .insert((bus, path));
            }
            Some((props, raw.handle))
        },
        hooks.fetch_child_count,
        hooks.fetch_children_range,
        hooks.fetch_lazy_range,
    )
    .await;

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
    if track_component_nodes
        && !output.refs.is_empty()
        && !(existing_is_subtree && output.root.role != "window")
        && atspi_root_frame_bounds(&output.root).is_none()
    {
        let components = component_nodes
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
        probe_wayland_bounds_for_transform(
            &mut output.root,
            &output.refs,
            &components,
            walk_budget,
            fetch_extents,
        )
        .await;
    }
    if !output.refs.is_empty() {
        normalize_wayland_atspi_bounds(
            &mut output.root,
            &mut output.refs,
            win_hint.as_ref().map(|w| w.bounds),
            monitor_scale,
            wayland_session,
            existing_is_subtree,
            inherited_transform,
        );
    }

    let window_bounds = win_hint.as_ref().map(|w| w.bounds).or(output.root.bounds);
    if !include_bounds {
        strip_ui_node_bounds(&mut output.root);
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
        window_bounds,
        truncated: output.truncated,
        total_nodes: output.total_visited,
        emitted_nodes: output.emitted_nodes,
        elapsed_ms: started.elapsed().as_millis() as u64,
        root: output.root,
    };
    (snapshot, output.refs)
}

async fn fetch_raw_node_dbus<'a>(
    conn: &'a Connection,
    bus: String,
    path: String,
) -> Option<RawAtSpiNode<Proxy<'a>>> {
    // Single non-caching Accessible proxy reused for role, name, description,
    // interfaces, state, and children.
    let acc_proxy = uncached_proxy_owned(conn, bus, path, "org.a11y.atspi.Accessible")
        .await
        .ok()?;

    // Fetch all 5 independent node properties concurrently in a single D-Bus RTT.
    let (raw_role_res, name_res, desc_res, ifaces_res, states_res) = tokio::join!(
        acc_proxy.call::<_, _, String>("GetRoleName", &()),
        acc_proxy.get_property::<String>("Name"),
        acc_proxy.get_property::<String>("Description"),
        acc_proxy.call::<_, _, Vec<String>>("GetInterfaces", &()),
        acc_proxy.call::<_, _, Vec<u32>>("GetState", &()),
    );
    Some(RawAtSpiNode {
        raw_role: raw_role_res.unwrap_or_default(),
        name: name_res.ok(),
        desc: desc_res.ok(),
        interfaces: ifaces_res.unwrap_or_default(),
        states: states_res.unwrap_or_default(),
        handle: acc_proxy,
    })
}

async fn collect_dbus_atspi_snapshot<'a>(
    conn: &'a Connection,
    config: AtSpiSnapshotConfig<'_>,
) -> (Snapshot, HashMap<String, AtSpiRefEntry>) {
    collect_atspi_snapshot_with(
        config,
        AtSpiWalkHooks {
            fetch_raw_node: |bus: String, path: String| fetch_raw_node_dbus(conn, bus, path),
            fetch_text_preview: |bus: String, path: String| async move {
                get_text_preview(conn, &bus, &path).await
            },
            fetch_extents: |bus: String, path: String| async move {
                get_extents(conn, &bus, &path).await
            },
            fetch_child_count: |acc_proxy: Proxy<'a>| async move {
                acc_proxy.get_property("ChildCount").await.unwrap_or(0)
            },
            fetch_children_range: |acc_proxy: Proxy<'a>, start, end| async move {
                get_children_range(&acc_proxy, start, end).await
            },
            fetch_lazy_range: |bus: String, path: String, start, end| async move {
                let proxy = uncached_proxy(conn, &bus, &path, "org.a11y.atspi.Accessible")
                    .await
                    .ok()?;
                Some(get_children_range(&proxy, start, end).await)
            },
        },
    )
    .await
}

async fn find_dbus_atspi_elements<'a>(
    conn: &'a Connection,
    config: AtSpiFindConfig<'_>,
) -> FastFindResult {
    find_atspi_elements_with(
        config,
        AtSpiWalkHooks {
            fetch_raw_node: |bus: String, path: String| fetch_raw_node_dbus(conn, bus, path),
            fetch_text_preview: |bus: String, path: String| async move {
                get_text_preview(conn, &bus, &path).await
            },
            fetch_extents: |bus: String, path: String| async move {
                get_extents(conn, &bus, &path).await
            },
            fetch_child_count: |acc_proxy: Proxy<'a>| async move {
                acc_proxy.get_property("ChildCount").await.unwrap_or(0)
            },
            fetch_children_range: |acc_proxy: Proxy<'a>, start, end| async move {
                get_children_range(&acc_proxy, start, end).await
            },
            fetch_lazy_range: |bus: String, path: String, start, end| async move {
                let proxy = uncached_proxy(conn, &bus, &path, "org.a11y.atspi.Accessible")
                    .await
                    .ok()?;
                Some(get_children_range(&proxy, start, end).await)
            },
        },
    )
    .await
}

/// Fast early-exit AT-SPI2 accessibility element search that skips `Component.GetExtents`
/// during traversal, stops immediately once `params.limit` matches are collected, preserves
/// [`WaylandAtSpiTransform`] on matched refs, and skips [`LinuxRefStore::insert`] on 0 matches.
///
/// Returns `Ok(None)` when the AT-SPI2 bus is unavailable or has no matching accessible target
/// so callers fall back cleanly to X11/Xvfb window snapshots. Propagates explicit caller errors
/// (`NotFound` on explicit `app`, bus `Timeout`).
pub fn find_atspi_elements(
    store: &LinuxRefStore,
    params: &FindParams,
    fallback_window: Option<&WindowInfo>,
    monitor_scale: Option<f64>,
    redact_passwords: bool,
    wayland_session: bool,
) -> Result<Option<FastFindResult>, RpcError> {
    let app_filter = params.app.clone();
    let query = params.query.clone();
    let role_filter = params.role.clone();
    let limit = params.limit;
    let win_hint = fallback_window.cloned();

    block_on_dbus(async move {
        let target_app = app_filter.clone();
        let target_win = win_hint.clone();
        run_atspi_find_session_with(
            connect_atspi_bus,
            move |conn| async move {
                find_atspi_target(&conn, target_app.as_deref(), target_win.as_ref()).await
            },
            move |conn, (start_bus, start_path, app_info, _window_title, window_id)| async move {
                find_dbus_atspi_elements(
                    &conn,
                    AtSpiFindConfig {
                        start: (start_bus, start_path),
                        app_info,
                        window_id,
                        win_hint,
                        monitor_scale,
                        query: &query,
                        role_filter: role_filter.as_deref(),
                        limit,
                        max_depth: FIND_MAX_DEPTH,
                        max_visits: FIND_MAX_VISITS,
                        walk_budget: WALK_BUDGET,
                        redact_passwords,
                        wayland_session,
                        store,
                    },
                )
                .await
            },
        )
        .await
    })
}

fn take_atspi_snapshot_inner(
    store: &LinuxRefStore,
    params: &SnapshotParams,
    fallback_window: Option<&WindowInfo>,
    monitor_scale: Option<f64>,
    redact_passwords: bool,
    wayland_session: bool,
    store_refs: bool,
) -> Result<AtSpiSnapshotResult, RpcError> {
    let started = Instant::now();
    let max_depth = params.max_depth.unwrap_or(DEFAULT_MAX_DEPTH).min(48);
    let max_nodes = params.max_nodes.unwrap_or(DEFAULT_MAX_NODES).min(1000);
    let include_bounds = params.include_bounds;
    let app_filter = params.app.clone();
    // Validate `root_ref` up-front so expired refs always return `StaleRef`.
    let existing_root = match params.root_ref.as_deref() {
        Some(r) => Some(store.get(r)?),
        None => None,
    };
    let (existing_is_subtree, inherited_transform) = match existing_root.as_ref() {
        Some(entry) => (true, entry.wayland_transform),
        None => (false, None),
    };
    let win_hint = fallback_window.cloned();

    let result = block_on_dbus(async move {
        let conn = match connect_atspi_bus().await {
            Ok(conn) => conn,
            Err(err) if err.code == ErrorCode::Timeout => return Err(err),
            Err(_) => return Ok(None),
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

        let (snapshot, refs) = collect_dbus_atspi_snapshot(
            &conn,
            AtSpiSnapshotConfig {
                start: (start_bus, start_path),
                app_info,
                window_title,
                window_id,
                win_hint,
                monitor_scale,
                max_depth,
                max_nodes,
                walk_budget: WALK_BUDGET,
                include_bounds,
                redact_passwords,
                wayland_session,
                store_refs,
                existing_is_subtree,
                inherited_transform,
                started,
                store,
            },
        )
        .await;
        Ok(Some((snapshot, refs)))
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
                wayland_transform: None,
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
                wayland_transform: None,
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

async fn do_action_with<F, Fut>(timeout: Duration, action: F) -> Result<bool, RpcError>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Result<bool, RpcError>>,
{
    run_with_timeout(
        timeout,
        "Action.DoAction",
        "The target application did not respond to AT-SPI2 DoAction; check if it is hung, or retry with click_mode=\"pointer\".",
        action(),
    )
    .await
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
        do_action_with(ATSPI_CALL_TIMEOUT, || async {
            let proxy =
                uncached_proxy(&conn, bus.as_str(), path.as_str(), "org.a11y.atspi.Action").await?;
            proxy.call("DoAction", &(0i32,)).await.map_err(|e| {
                evict_closed_atspi_conn(&conn);
                RpcError::new(ErrorCode::BackendError, format!("DoAction failed: {e}"))
            })
        })
        .await
    })
}

async fn set_editable_text_with<F, Fut>(timeout: Duration, set_text: F) -> Result<bool, RpcError>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Result<bool, RpcError>>,
{
    run_with_timeout(
        timeout,
        "EditableText.SetTextContents",
        "The target application did not respond to AT-SPI2 SetTextContents; check if it is hung, or retry with method=\"paste\" or method=\"type\".",
        set_text(),
    )
    .await
}

async fn set_editable_text_with_mode<FRead, ReadFut, FWrite, WriteFut>(
    timeout: Duration,
    text: &str,
    replace: bool,
    fetch_current: FRead,
    set_contents: FWrite,
) -> Result<bool, RpcError>
where
    FRead: FnOnce() -> ReadFut,
    ReadFut: std::future::Future<Output = Result<Option<String>, RpcError>>,
    FWrite: FnOnce(String) -> WriteFut,
    WriteFut: std::future::Future<Output = Result<bool, RpcError>>,
{
    let target_text = if replace {
        text.to_string()
    } else {
        let current = run_with_timeout(
            timeout,
            "Text.GetText",
            "The target application did not respond to AT-SPI2 Text.GetText while appending; check if it is hung, or retry with method=\"paste\" or method=\"type\".",
            fetch_current(),
        )
        .await?;
        let Some(current) = current else {
            return Ok(false);
        };
        if current.is_empty() {
            text.to_string()
        } else {
            format!("{current}{text}")
        }
    };
    set_editable_text_with(timeout, || set_contents(target_text)).await
}

/// Perform zero-focus background text entry via AT-SPI2 `EditableText.SetTextContents`.
///
/// When `replace` is `false`, reads existing contents via `org.a11y.atspi.Text.GetText(0, -1)`
/// within [`ATSPI_CALL_TIMEOUT`] and writes `"{current}{text}"`; returns `Ok(false)` without
/// overwriting if `Text.GetText` is unavailable.
pub fn set_editable_text(
    entry: &AtSpiRefEntry,
    text: &str,
    replace: bool,
) -> Result<bool, RpcError> {
    if entry.bus_name.is_empty() || entry.object_path.is_empty() {
        return Ok(false);
    }
    let bus = entry.bus_name.clone();
    let path = entry.object_path.clone();
    let text_owned = text.to_string();
    block_on_dbus(async move {
        let conn = connect_atspi_bus().await?;
        let conn_ref = &conn;
        let bus_ref = bus.as_str();
        let path_ref = path.as_str();
        set_editable_text_with_mode(
            ATSPI_CALL_TIMEOUT,
            &text_owned,
            replace,
            || async move { Ok(get_full_text(conn_ref, bus_ref, path_ref).await) },
            |contents| async move {
                let proxy =
                    uncached_proxy(conn_ref, bus_ref, path_ref, "org.a11y.atspi.EditableText")
                        .await?;
                proxy
                    .call("SetTextContents", &(contents,))
                    .await
                    .map_err(|e| {
                        evict_closed_atspi_conn(conn_ref);
                        RpcError::new(
                            ErrorCode::BackendError,
                            format!("SetTextContents failed: {e}"),
                        )
                    })
            },
        )
        .await
    })
}

async fn get_full_text(conn: &Connection, bus: &str, path: &str) -> Option<String> {
    let proxy = uncached_proxy(conn, bus, path, "org.a11y.atspi.Text")
        .await
        .ok()?;
    match proxy.call::<_, _, String>("GetText", &(0i32, -1i32)).await {
        Ok(text) => Some(text),
        Err(_) => {
            evict_closed_atspi_conn(conn);
            None
        }
    }
}

async fn get_selected_text(conn: &Connection, bus: &str, path: &str) -> Option<String> {
    let proxy = uncached_proxy(conn, bus, path, "org.a11y.atspi.Text")
        .await
        .ok()?;
    let (start, end): (i32, i32) = match proxy.call("GetSelection", &(0i32,)).await {
        Ok(range) => range,
        Err(_) => {
            evict_closed_atspi_conn(conn);
            return None;
        }
    };
    if start < 0 || end <= start {
        return None;
    }
    match proxy.call::<_, _, String>("GetText", &(start, end)).await {
        Ok(text) => Some(text),
        Err(_) => {
            evict_closed_atspi_conn(conn);
            None
        }
    }
}

async fn get_accessible_property(
    conn: &Connection,
    bus: &str,
    path: &str,
    prop: &str,
) -> Option<String> {
    let proxy = uncached_proxy(conn, bus, path, "org.a11y.atspi.Accessible")
        .await
        .ok()?;
    match proxy.get_property::<String>(prop).await {
        Ok(val) => Some(val),
        Err(_) => {
            evict_closed_atspi_conn(conn);
            None
        }
    }
}

async fn read_atspi_text_with<F, Fut>(
    timeout: Duration,
    read_text: F,
) -> Result<ReadTextResult, RpcError>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = Result<ReadTextResult, RpcError>>,
{
    run_with_timeout(
        timeout,
        "Text.GetText",
        "The target application did not respond to AT-SPI2 text read; check if it is hung, or retry with mode=\"clipboard\".",
        read_text(),
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn extract_atspi_node_text_with<
    FSelected,
    SelectedFut,
    FText,
    TextFut,
    FName,
    NameFut,
    FDesc,
    DescFut,
>(
    mode: ReadTextMode,
    is_password: bool,
    redact_passwords: bool,
    fetch_selected: FSelected,
    fetch_text: FText,
    fetch_name: FName,
    fetch_desc: FDesc,
) -> String
where
    FSelected: FnOnce() -> SelectedFut,
    SelectedFut: std::future::Future<Output = Option<String>>,
    FText: FnOnce() -> TextFut,
    TextFut: std::future::Future<Output = Option<String>>,
    FName: FnOnce() -> NameFut,
    NameFut: std::future::Future<Output = Option<String>>,
    FDesc: FnOnce() -> DescFut,
    DescFut: std::future::Future<Output = Option<String>>,
{
    if is_password && redact_passwords {
        return REDACTED_PASSWORD_TEXT.into();
    }
    match mode {
        ReadTextMode::Selection => fetch_selected().await.unwrap_or_default(),
        ReadTextMode::Value => {
            if let Some(text) = fetch_text().await.filter(|s| !s.is_empty()) {
                return text;
            }
            if let Some(name) = fetch_name().await.filter(|s| !s.is_empty()) {
                return name;
            }
            if let Some(desc) = fetch_desc().await.filter(|s| !s.is_empty()) {
                return desc;
            }
            String::new()
        }
        ReadTextMode::Clipboard => String::new(),
    }
}

#[allow(clippy::too_many_arguments)]
async fn read_atspi_entry_text_with<
    FSelected,
    SelectedFut,
    FText,
    TextFut,
    FName,
    NameFut,
    FDesc,
    DescFut,
>(
    mode: ReadTextMode,
    is_password: bool,
    redact_passwords: bool,
    timeout: Duration,
    fetch_selected: FSelected,
    fetch_text: FText,
    fetch_name: FName,
    fetch_desc: FDesc,
) -> Result<ReadTextResult, RpcError>
where
    FSelected: FnOnce() -> SelectedFut,
    SelectedFut: std::future::Future<Output = Option<String>>,
    FText: FnOnce() -> TextFut,
    TextFut: std::future::Future<Output = Option<String>>,
    FName: FnOnce() -> NameFut,
    NameFut: std::future::Future<Output = Option<String>>,
    FDesc: FnOnce() -> DescFut,
    DescFut: std::future::Future<Output = Option<String>>,
{
    if is_password && redact_passwords {
        return Ok(ReadTextResult {
            text: REDACTED_PASSWORD_TEXT.into(),
            source: "atspi:redacted".into(),
        });
    }
    let source = match mode {
        ReadTextMode::Selection => "atspi:selection",
        ReadTextMode::Value | ReadTextMode::Clipboard => "atspi:text",
    };
    read_atspi_text_with(timeout, || async move {
        let text = extract_atspi_node_text_with(
            mode,
            is_password,
            redact_passwords,
            fetch_selected,
            fetch_text,
            fetch_name,
            fetch_desc,
        )
        .await;
        Ok(ReadTextResult {
            text,
            source: source.into(),
        })
    })
    .await
}

/// Read text from an AT-SPI2 element (`Text.GetText` -> `Accessible.Name` ->
/// `Accessible.Description` in `Value` mode, or `Text.GetSelection` in `Selection` mode).
pub fn read_atspi_text(
    entry: &AtSpiRefEntry,
    mode: ReadTextMode,
    redact_passwords: bool,
) -> Result<ReadTextResult, RpcError> {
    if entry.is_password && redact_passwords {
        return Ok(ReadTextResult {
            text: REDACTED_PASSWORD_TEXT.into(),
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
    let is_password = entry.is_password;
    block_on_dbus(async move {
        let conn = match connect_atspi_bus().await {
            Ok(conn) => conn,
            Err(err) if err.code == ErrorCode::Timeout => return Err(err),
            Err(err) => {
                return Err(RpcError::with_next(
                    ErrorCode::BackendError,
                    format!("AT-SPI2 accessibility bus unavailable: {}", err.message),
                    "Use mode=\"clipboard\" or ensure at-spi2-core is running.",
                ));
            }
        };
        let conn_ref = &conn;
        let bus_ref = bus.as_str();
        let path_ref = path.as_str();
        read_atspi_entry_text_with(
            mode,
            is_password,
            redact_passwords,
            ATSPI_CALL_TIMEOUT,
            || get_selected_text(conn_ref, bus_ref, path_ref),
            || get_full_text(conn_ref, bus_ref, path_ref),
            || get_accessible_property(conn_ref, bus_ref, path_ref, "Name"),
            || get_accessible_property(conn_ref, bus_ref, path_ref, "Description"),
        )
        .await
    })
}

fn is_atspi_text_control(role: &str, interfaces: &[String]) -> bool {
    matches!(
        role,
        "textfield" | "textarea" | "textfield:secure" | "terminal" | "popup"
    ) || interfaces
        .iter()
        .any(|i| i == "org.a11y.atspi.EditableText")
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct AtSpiReadTarget<N> {
    node: N,
    is_password: bool,
    has_text: bool,
    name: Option<String>,
    desc: Option<String>,
    prefetched_text: Option<String>,
}

fn missing_atspi_read_target_error(source: &str) -> RpcError {
    if source == "focused" {
        RpcError::with_next(
            ErrorCode::NotFound,
            "no focused accessible AT-SPI2 window or element found",
            "Focus an accessible application window, pass window_id or ref_id, or use mode=\"clipboard\".",
        )
    } else {
        RpcError::with_next(
            ErrorCode::NotFound,
            format!("window {source} has no accessible AT-SPI2 tree"),
            "Ensure the application exposes AT-SPI2 accessibility, pass ref_id from snapshot, or use mode=\"clipboard\".",
        )
    }
}

#[allow(clippy::too_many_arguments)]
async fn select_atspi_read_target_with<
    N,
    H,
    FNode,
    NodeFut,
    FText,
    TextFut,
    FSelected,
    SelectedFut,
    FChildren,
    ChildrenFut,
>(
    root: N,
    mode: ReadTextMode,
    redact_passwords: bool,
    max_nodes: usize,
    budget: Duration,
    mut fetch_node: FNode,
    mut fetch_text: FText,
    mut fetch_selected: FSelected,
    mut fetch_children: FChildren,
) -> Result<Option<AtSpiReadTarget<N>>, RpcError>
where
    N: Clone,
    FNode: FnMut(N) -> NodeFut,
    NodeFut: std::future::Future<Output = Option<RawAtSpiNode<H>>>,
    FText: FnMut(N) -> TextFut,
    TextFut: std::future::Future<Output = Option<String>>,
    FSelected: FnMut(N) -> SelectedFut,
    SelectedFut: std::future::Future<Output = Option<String>>,
    FChildren: FnMut(H) -> ChildrenFut,
    ChildrenFut: std::future::Future<Output = Vec<N>>,
{
    let max_nodes = max_nodes.max(1);
    let deadline = tokio::time::Instant::now() + budget;

    let Ok(root_raw_opt) = tokio::time::timeout_at(deadline, fetch_node(root.clone())).await else {
        return Err(atspi_timeout_error(
            "read_text target lookup",
            budget,
            "The target application did not respond to AT-SPI2 read_text; check if it is hung, or retry with mode=\"clipboard\".",
        ));
    };
    let Some(root_raw) = root_raw_opt else {
        return Ok(None);
    };
    if atspi_state_has_bit(&root_raw.states, ATSPI_STATE_DEFUNCT_BIT) {
        return Ok(None);
    }

    let (_, root_is_password) = normalize_atspi_role(&root_raw.raw_role);
    let root_has_text = root_raw
        .interfaces
        .iter()
        .any(|i| i == "org.a11y.atspi.Text");
    let root_target = AtSpiReadTarget {
        node: root,
        is_password: root_is_password,
        has_text: root_has_text,
        name: root_raw.name,
        desc: root_raw.desc,
        prefetched_text: None,
    };

    let mut visited = 1usize;
    if visited >= max_nodes || tokio::time::Instant::now() >= deadline {
        return Ok(Some(root_target));
    }

    let mut queue: VecDeque<N> = VecDeque::new();
    let Ok(root_children) =
        tokio::time::timeout_at(deadline, fetch_children(root_raw.handle)).await
    else {
        return Ok(Some(root_target));
    };
    queue.extend(root_children);

    let mut first_text_candidate: Option<AtSpiReadTarget<N>> = None;
    let mut first_password_candidate: Option<AtSpiReadTarget<N>> = None;

    while let Some(node) = queue.pop_front() {
        if visited >= max_nodes || tokio::time::Instant::now() >= deadline {
            break;
        }
        visited += 1;

        let Ok(raw_opt) = tokio::time::timeout_at(deadline, fetch_node(node.clone())).await else {
            break;
        };
        let Some(raw) = raw_opt else {
            continue;
        };
        if atspi_state_has_bit(&raw.states, ATSPI_STATE_DEFUNCT_BIT) {
            continue;
        }

        let (role, is_password) = normalize_atspi_role(&raw.raw_role);
        let is_focused = atspi_state_has_bit(&raw.states, ATSPI_STATE_FOCUSED_BIT);
        let has_text = raw.interfaces.iter().any(|i| i == "org.a11y.atspi.Text");
        let is_container_window = matches!(role.as_str(), "window" | "application");

        if !is_container_window {
            match mode {
                ReadTextMode::Selection => {
                    if is_focused && is_password {
                        return Ok(Some(AtSpiReadTarget {
                            node,
                            is_password: true,
                            has_text,
                            name: raw.name,
                            desc: raw.desc,
                            prefetched_text: None,
                        }));
                    }
                    if !(is_password && redact_passwords) && has_text {
                        let Ok(sel_opt) =
                            tokio::time::timeout_at(deadline, fetch_selected(node.clone())).await
                        else {
                            break;
                        };
                        if let Some(sel) = sel_opt.filter(|s| !s.is_empty()) {
                            return Ok(Some(AtSpiReadTarget {
                                node,
                                is_password,
                                has_text,
                                name: raw.name,
                                desc: raw.desc,
                                prefetched_text: Some(sel),
                            }));
                        }
                    }
                }
                ReadTextMode::Value => {
                    if is_focused {
                        return Ok(Some(AtSpiReadTarget {
                            node,
                            is_password,
                            has_text,
                            name: raw.name,
                            desc: raw.desc,
                            prefetched_text: None,
                        }));
                    }
                    if first_text_candidate.is_none()
                        && is_atspi_text_control(&role, &raw.interfaces)
                    {
                        if is_password && redact_passwords {
                            if first_password_candidate.is_none() {
                                first_password_candidate = Some(AtSpiReadTarget {
                                    node: node.clone(),
                                    is_password: true,
                                    has_text,
                                    name: raw.name,
                                    desc: raw.desc,
                                    prefetched_text: None,
                                });
                            }
                        } else if has_text {
                            let Ok(val_opt) =
                                tokio::time::timeout_at(deadline, fetch_text(node.clone())).await
                            else {
                                break;
                            };
                            if let Some(val) = val_opt.filter(|s| !s.is_empty()) {
                                first_text_candidate = Some(AtSpiReadTarget {
                                    node: node.clone(),
                                    is_password,
                                    has_text,
                                    name: raw.name,
                                    desc: raw.desc,
                                    prefetched_text: Some(val),
                                });
                            }
                        }
                    }
                }
                ReadTextMode::Clipboard => {}
            }
        }

        if visited >= max_nodes || tokio::time::Instant::now() >= deadline {
            break;
        }
        let Ok(children) = tokio::time::timeout_at(deadline, fetch_children(raw.handle)).await
        else {
            break;
        };
        queue.extend(children);
    }

    Ok(Some(
        first_text_candidate
            .or(first_password_candidate)
            .unwrap_or(root_target),
    ))
}

async fn select_dbus_atspi_read_target<'a>(
    conn: &'a Connection,
    root: (String, String),
    mode: ReadTextMode,
    redact_passwords: bool,
) -> Result<Option<AtSpiReadTarget<(String, String)>>, RpcError> {
    select_atspi_read_target_with(
        root,
        mode,
        redact_passwords,
        WINDOW_READ_TEXT_MAX_NODES,
        ATSPI_CALL_TIMEOUT,
        |(bus, path)| fetch_raw_node_dbus(conn, bus, path),
        |(bus, path)| async move { get_full_text(conn, &bus, &path).await },
        |(bus, path)| async move { get_selected_text(conn, &bus, &path).await },
        |acc_proxy: Proxy<'a>| async move { get_children_via(&acc_proxy).await },
    )
    .await
}

#[allow(clippy::too_many_arguments)]
async fn run_atspi_window_read_with<
    C,
    FConn,
    ConnFut,
    FTarget,
    TargetFut,
    FSelect,
    SelectFut,
    FSelected,
    SelectedFut,
    FText,
    TextFut,
>(
    source: &str,
    mode: ReadTextMode,
    redact_passwords: bool,
    call_timeout: Duration,
    connect: FConn,
    find_target: FTarget,
    select_target: FSelect,
    fetch_selected: FSelected,
    fetch_text: FText,
) -> Result<ReadTextResult, RpcError>
where
    C: Clone,
    FConn: FnOnce() -> ConnFut,
    ConnFut: std::future::Future<Output = Result<C, RpcError>>,
    FTarget: FnOnce(C) -> TargetFut,
    TargetFut: std::future::Future<
            Output = Result<
                Option<(String, String, AppInfo, Option<String>, Option<u32>)>,
                RpcError,
            >,
        >,
    FSelect: FnOnce(C, (String, String)) -> SelectFut,
    SelectFut:
        std::future::Future<Output = Result<Option<AtSpiReadTarget<(String, String)>>, RpcError>>,
    FSelected: FnOnce(C, String, String) -> SelectedFut,
    SelectedFut: std::future::Future<Output = Option<String>>,
    FText: FnOnce(C, String, String) -> TextFut,
    TextFut: std::future::Future<Output = Option<String>>,
{
    let conn = match connect().await {
        Ok(conn) => conn,
        Err(err) if err.code == ErrorCode::Timeout => return Err(err),
        Err(err) => {
            return Err(RpcError::with_next(
                ErrorCode::BackendError,
                format!("AT-SPI2 accessibility bus unavailable: {}", err.message),
                "Use mode=\"clipboard\" or ensure at-spi2-core is running.",
            ));
        }
    };
    let Some((start_bus, start_path, _app_info, _window_title, _window_id)) =
        find_target(conn.clone()).await?
    else {
        return Err(missing_atspi_read_target_error(source));
    };
    let Some(target) = select_target(conn.clone(), (start_bus, start_path)).await? else {
        return Err(missing_atspi_read_target_error(source));
    };

    if target.is_password && redact_passwords {
        return Ok(ReadTextResult {
            text: REDACTED_PASSWORD_TEXT.into(),
            source: source.to_string(),
        });
    }
    if let Some(prefetched) = target.prefetched_text {
        return Ok(ReadTextResult {
            text: prefetched,
            source: source.to_string(),
        });
    }

    let (bus, path) = target.node;
    let has_text = target.has_text;
    let name = target.name;
    let desc = target.desc;
    let source_owned = source.to_string();
    let conn_sel = conn.clone();
    let bus_sel = bus.clone();
    let path_sel = path.clone();

    read_atspi_text_with(call_timeout, || async move {
        let text = extract_atspi_node_text_with(
            mode,
            target.is_password,
            redact_passwords,
            || async move {
                if has_text {
                    fetch_selected(conn_sel, bus_sel, path_sel).await
                } else {
                    None
                }
            },
            || async move {
                if has_text {
                    fetch_text(conn, bus, path).await
                } else {
                    None
                }
            },
            || async move { name },
            || async move { desc },
        )
        .await;
        Ok(ReadTextResult {
            text,
            source: source_owned,
        })
    })
    .await
}

/// Read text from the focused element or first matching text/selection node in an AT-SPI2
/// window (`win_hint = Some(win)` for an explicit `window_id` or active window, `None` for
/// AT-SPI2 active fallback), bounded by [`ATSPI_CALL_TIMEOUT`] and [`WINDOW_READ_TEXT_MAX_NODES`].
pub fn read_atspi_window_text(
    win_hint: Option<&WindowInfo>,
    mode: ReadTextMode,
    redact_passwords: bool,
    source: &str,
) -> Result<ReadTextResult, RpcError> {
    let win_owned = win_hint.cloned();
    let source_owned = source.to_string();
    block_on_dbus(async move {
        run_atspi_window_read_with(
            &source_owned,
            mode,
            redact_passwords,
            ATSPI_CALL_TIMEOUT,
            connect_atspi_bus,
            move |conn| async move { find_atspi_target(&conn, None, win_owned.as_ref()).await },
            move |conn, root| async move {
                select_dbus_atspi_read_target(&conn, root, mode, redact_passwords).await
            },
            |conn, bus, path| async move { get_selected_text(&conn, &bus, &path).await },
            |conn, bus, path| async move { get_full_text(&conn, &bus, &path).await },
        )
        .await
    })
}

const MAX_MENU_SEARCH_NODES: usize = 512;
const LINUX_MENU_NOT_FOUND_FALLBACK_NEXT: &str =
    "Verify the menu item names with a snapshot of the application.";

/// AT-SPI2 `AtspiStateType` bit positions from `at-spi2-core/atspi/atspi-constants.h`
/// (`org.a11y.atspi.Accessible.GetState` returns a `Vec<u32>` bitmask).
const ATSPI_STATE_INVALID_BIT: u32 = 0;
const ATSPI_STATE_ACTIVE_BIT: u32 = 1;
const ATSPI_STATE_CHECKED_BIT: u32 = 4;
pub(crate) const ATSPI_STATE_DEFUNCT_BIT: u32 = 6;
pub(crate) const ATSPI_STATE_ENABLED_BIT: u32 = 8;
const ATSPI_STATE_FOCUSED_BIT: u32 = 12;
const ATSPI_STATE_SELECTED_BIT: u32 = 23;
pub(crate) const ATSPI_STATE_SENSITIVE_BIT: u32 = 24;

fn apply_wayland_atspi_transform(bounds: Rect, transform: Option<WaylandAtSpiTransform>) -> Rect {
    match transform {
        Some(t) => t.apply(bounds),
        None => bounds,
    }
}

pub(crate) async fn resolve_atspi_entry_with<FStates, StatesFut, FExtents, ExtentsFut>(
    ref_id: &str,
    entry: AtSpiRefEntry,
    call_timeout: Duration,
    fetch_states: FStates,
    fetch_extents: FExtents,
) -> Result<ResolvedRef, RpcError>
where
    FStates: FnOnce() -> StatesFut,
    StatesFut: std::future::Future<Output = Option<Vec<u32>>>,
    FExtents: FnOnce() -> ExtentsFut,
    ExtentsFut: std::future::Future<Output = Option<Rect>>,
{
    if entry.bus_name.is_empty() || entry.object_path.is_empty() {
        return Ok(ResolvedRef {
            ref_id: ref_id.to_string(),
            app: entry.app,
            window_id: entry.window_id,
            bounds: entry.bounds,
            actions: entry.actions,
        });
    }

    let states = tokio::time::timeout(call_timeout, fetch_states())
        .await
        .map_err(|_| {
            atspi_timeout_error(
                &format!("Accessible.GetState for {ref_id} in {}", entry.app.name),
                call_timeout,
                "The target application did not respond while verifying element liveness; check if it is hung and retry.",
            )
        })?;

    let Some(states) = states else {
        return Err(RpcError::with_next(
            ErrorCode::StaleRef,
            format!("element {ref_id} is no longer valid in {}", entry.app.name),
            "Take a fresh snapshot to inspect updated UI elements.",
        ));
    };

    if atspi_state_has_bit(&states, ATSPI_STATE_DEFUNCT_BIT) {
        return Err(RpcError::with_next(
            ErrorCode::StaleRef,
            format!("element {ref_id} is defunct in {}", entry.app.name),
            "Take a fresh snapshot to inspect updated UI elements.",
        ));
    }

    let live_bounds = tokio::time::timeout(call_timeout, fetch_extents())
        .await
        .map_err(|_| {
            atspi_timeout_error(
                &format!("Component.GetExtents for {ref_id} in {}", entry.app.name),
                call_timeout,
                "The target application did not respond while refreshing element bounds; check if it is hung and retry.",
            )
        })?;

    let bounds = live_bounds
        .filter(|rect| rect.is_finite() && !rect.is_empty())
        .map(|rect| apply_wayland_atspi_transform(rect, entry.wayland_transform))
        .or(entry.bounds);

    Ok(ResolvedRef {
        ref_id: ref_id.to_string(),
        app: entry.app,
        window_id: entry.window_id,
        bounds,
        actions: entry.actions,
    })
}

/// Probe live AT-SPI2 liveness (`Accessible.GetState`) and refresh live geometry
/// (`Component.GetExtents(0)`) for an already-fetched [`AtSpiRefEntry`], preserving any
/// Wayland [`WaylandAtSpiTransform`] (HiDPI scale and/or window-local offset) and keeping
/// fallback non-AT-SPI2 entries working without D-Bus probes.
pub fn resolve_entry(ref_id: &str, entry: AtSpiRefEntry) -> Result<ResolvedRef, RpcError> {
    if entry.bus_name.is_empty() || entry.object_path.is_empty() {
        return Ok(ResolvedRef {
            ref_id: ref_id.to_string(),
            app: entry.app,
            window_id: entry.window_id,
            bounds: entry.bounds,
            actions: entry.actions,
        });
    }

    let ref_id_owned = ref_id.to_string();
    block_on_dbus(async move {
        let conn = connect_atspi_bus().await?;
        let bus = entry.bus_name.clone();
        let path = entry.object_path.clone();
        let extents_bus = bus.clone();
        let extents_path = path.clone();
        resolve_atspi_entry_with(
            &ref_id_owned,
            entry,
            ATSPI_CALL_TIMEOUT,
            || get_states(&conn, &bus, &path),
            || get_extents(&conn, &extents_bus, &extents_path),
        )
        .await
    })
}

/// Resolve a stored `@eN` element ref, probing live AT-SPI2 liveness (`Accessible.GetState`)
/// and refreshing live geometry (`Component.GetExtents(0)`) for AT-SPI2-backed refs while
/// keeping fallback non-AT-SPI2 window refs working without D-Bus probes.
pub fn resolve_ref(store: &LinuxRefStore, ref_id: &str) -> Result<ResolvedRef, RpcError> {
    let entry = store.get(ref_id)?;
    resolve_entry(ref_id, entry)
}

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct AtSpiNodeStates {
    enabled: bool,
    focused: bool,
    selected: bool,
}

/// Decode `enabled`, `focused`, and `selected` flags from an AT-SPI2 `Accessible.GetState()`
/// bitmask.
///
/// Defaults `enabled` to `true` when [`decode_atspi_enabled`] returns `None` (empty, all-zero,
/// or `INVALID`-only bitsets) so toolkits without AT-SPI2 state reporting degrade safely.
/// `focused` tracks `ATSPI_STATE_FOCUSED` (bit 12), and `selected` tracks either
/// `ATSPI_STATE_SELECTED` (bit 23) or `ATSPI_STATE_CHECKED` (bit 4).
fn decode_atspi_node_states(states: &[u32]) -> AtSpiNodeStates {
    AtSpiNodeStates {
        enabled: decode_atspi_enabled(states).unwrap_or(true),
        focused: atspi_state_has_bit(states, ATSPI_STATE_FOCUSED_BIT),
        selected: atspi_state_has_bit(states, ATSPI_STATE_SELECTED_BIT)
            || atspi_state_has_bit(states, ATSPI_STATE_CHECKED_BIT),
    }
}

/// Fetch raw AT-SPI2 state bitmask (`Accessible.GetState`); callers bound this call with a timeout.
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
    call_timeout: Duration,
    fetch_states: FStates,
    do_action: FAction,
) -> Result<String, RpcError>
where
    FStates: FnOnce() -> StatesFut,
    StatesFut: std::future::Future<Output = Option<Vec<u32>>>,
    FAction: FnOnce() -> ActionFut,
    ActionFut: std::future::Future<Output = Result<bool, RpcError>>,
{
    let states = tokio::time::timeout(call_timeout, fetch_states())
        .await
        .map_err(|_| {
            atspi_timeout_error(
                &format!("menu GetState for {} in {app_name}", path.join(" > ")),
                call_timeout,
                "The target application did not respond while checking menu item state; verify the app is responsive and retry.",
            )
        })?;
    let enabled = states.as_deref().and_then(decode_atspi_enabled);
    ensure_menu_item_enabled(enabled, app_name, path)?;
    let invoked = run_with_timeout(
        call_timeout,
        &format!("menu DoAction for {} in {app_name}", path.join(" > ")),
        "The target application did not respond to menu DoAction; verify the app is responsive and retry.",
        do_action(),
    )
    .await?;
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
    invoke_menu_for_window(app, None, path)
}

/// Invoke an application menu item via AT-SPI2 by path, optionally scoping the target application
/// and window with `win_hint` (including its Unix PID so concurrent instances of the same app on
/// sibling isolated outputs resolve to the exact process).
pub fn invoke_menu_for_window(
    app: &str,
    win_hint: Option<&WindowInfo>,
    path: &[String],
) -> Result<String, RpcError> {
    if path.is_empty() {
        return Err(RpcError::new(
            ErrorCode::InvalidInput,
            "menu path cannot be empty",
        ));
    }
    let app_owned = app.to_string();
    let win_hint_owned = win_hint.cloned();
    let path_owned = path.to_vec();
    block_on_dbus(async move {
        let conn = connect_atspi_bus().await?;
        let Some((bus, root_path, _, _, _)) =
            find_atspi_target(&conn, Some(&app_owned), win_hint_owned.as_ref()).await?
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
            ATSPI_CALL_TIMEOUT,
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
        ATSPI_MENU_SEARCH_BUDGET,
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

#[allow(clippy::too_many_arguments)]
async fn find_menu_child_with<FChildren, ChildrenFut, FName, NameFut>(
    app_name: &str,
    root: (String, String),
    segment: &str,
    max_depth: usize,
    max_nodes: usize,
    search_budget: Duration,
    mut fetch_children: FChildren,
    mut fetch_name: FName,
) -> Result<(String, String), RpcError>
where
    FChildren: FnMut(String, String) -> ChildrenFut,
    ChildrenFut: std::future::Future<Output = Vec<(String, String)>>,
    FName: FnMut(String, String) -> NameFut,
    NameFut: std::future::Future<Output = Option<String>>,
{
    let deadline = tokio::time::Instant::now() + search_budget;
    let timeout_err = || {
        atspi_timeout_error(
            &format!("menu search for {segment:?} in {app_name}"),
            search_budget,
            "The target application's accessibility tree did not respond in time; verify the app is responsive and retry.",
        )
    };

    let mut queue = VecDeque::new();
    queue.push_back((root.0, root.1, 0usize));
    let mut visited = 0usize;
    let mut candidates: Vec<(String, String, String)> = Vec::new();

    while let Some((cur_bus, cur_path, depth)) = queue.pop_front() {
        if depth >= max_depth || visited >= max_nodes {
            continue;
        }
        if tokio::time::Instant::now() >= deadline {
            return Err(timeout_err());
        }
        let children = tokio::time::timeout_at(deadline, fetch_children(cur_bus, cur_path))
            .await
            .map_err(|_| timeout_err())?;
        for (cbus, cpath) in children {
            if visited >= max_nodes {
                break;
            }
            if tokio::time::Instant::now() >= deadline {
                return Err(timeout_err());
            }
            visited += 1;
            let Some(name) =
                tokio::time::timeout_at(deadline, fetch_name(cbus.clone(), cpath.clone()))
                    .await
                    .map_err(|_| timeout_err())?
            else {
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

/// Normalize separator variants (`google-chrome` <-> `Google Chrome`, `vs_code` <-> `vs code`)
/// so Wayland/X11 window classes match AT-SPI2 application names cleanly.
pub(crate) fn match_atspi_app_name(atspi_name: &str, query: &str) -> Option<AppMatchRank> {
    let probe = AppInfo {
        name: atspi_name.to_string(),
        bundle_id: None,
        pid: None,
        path: None,
        running: true,
    };
    if let Some(rank) = probe.match_rank(query) {
        return Some(rank);
    }
    let norm_name: String = atspi_name
        .chars()
        .map(|c| if c == '-' || c == '_' { ' ' } else { c })
        .collect();
    let norm_query: String = query
        .chars()
        .map(|c| if c == '-' || c == '_' { ' ' } else { c })
        .collect();
    if norm_name == atspi_name && norm_query == query {
        return None;
    }
    AppInfo {
        name: norm_name,
        bundle_id: None,
        pid: None,
        path: None,
        running: true,
    }
    .match_rank(&norm_query)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum WindowTitleMatchRank {
    None,
    Substring,
    Prefix,
    Exact,
}

fn classify_window_title_match(candidate_title: &str, hint_title: &str) -> WindowTitleMatchRank {
    let cand = candidate_title.trim().to_lowercase();
    let hint = hint_title.trim().to_lowercase();
    if cand.is_empty() || hint.is_empty() {
        return WindowTitleMatchRank::None;
    }
    if cand == hint {
        WindowTitleMatchRank::Exact
    } else if cand.starts_with(&hint) || hint.starts_with(&cand) {
        WindowTitleMatchRank::Prefix
    } else if cand.contains(&hint) || hint.contains(&cand) {
        WindowTitleMatchRank::Substring
    } else {
        WindowTitleMatchRank::None
    }
}

async fn select_atspi_window_with<FWindows, WindowsFut, FProbe, ProbeFut>(
    win_hint: Option<&WindowInfo>,
    fetch_windows: FWindows,
    mut probe_window: FProbe,
) -> Option<(String, String, Option<String>)>
where
    FWindows: FnOnce() -> WindowsFut,
    WindowsFut: std::future::Future<Output = Option<Vec<(String, String)>>>,
    FProbe: FnMut(String, String, bool) -> ProbeFut,
    ProbeFut: std::future::Future<Output = (Option<String>, Option<Vec<u32>>)>,
{
    let windows = fetch_windows().await?;
    if windows.is_empty() {
        return None;
    }

    let prefer_active = win_hint.is_none_or(|w| w.focused);
    let hint_title = win_hint
        .map(|w| w.title.trim())
        .filter(|title| !title.is_empty());

    // Fast path: <=1 window child, or an unfocused hint without a title to rank against.
    // Avoids extra per-window D-Bus calls (including GetState).
    if windows.len() == 1 || (hint_title.is_none() && !prefer_active) {
        let (wbus, wpath) = windows.into_iter().next()?;
        let (wtitle, _) = probe_window(wbus.clone(), wpath.clone(), false).await;
        return Some((wbus, wpath, wtitle));
    }

    // Multiple child windows: probe titles (and active states when relevant) concurrently.
    let probe_futs: Vec<_> = windows
        .into_iter()
        .map(|(wbus, wpath)| {
            let fut = probe_window(wbus.clone(), wpath.clone(), prefer_active);
            async move {
                let (wtitle, states) = fut.await;
                let active = prefer_active
                    && states
                        .as_deref()
                        .is_some_and(|s| atspi_state_has_bit(s, ATSPI_STATE_ACTIVE_BIT));
                (wbus, wpath, wtitle, active)
            }
        })
        .collect();
    let candidates = join_all(probe_futs).await;

    let mut best = None;
    for (wbus, wpath, wtitle, active) in candidates {
        let title_rank = match (hint_title, wtitle.as_deref()) {
            (Some(hint), Some(title)) => classify_window_title_match(title, hint),
            _ => WindowTitleMatchRank::None,
        };
        let key = (title_rank, active);
        if best.as_ref().is_none_or(|(best_key, _)| key > *best_key) {
            best = Some((key, (wbus, wpath, wtitle)));
        }
    }
    best.map(|(_, chosen)| chosen)
}

#[allow(clippy::too_many_arguments)]
async fn find_atspi_target_with<
    FRoot,
    RootFut,
    FAppName,
    AppNameFut,
    FAppPid,
    AppPidFut,
    FAppWindows,
    AppWindowsFut,
    FWindowProbe,
    WindowProbeFut,
>(
    app_filter: Option<&str>,
    win_hint: Option<&WindowInfo>,
    call_timeout: Duration,
    app_name_timeout: Duration,
    fetch_root_apps: FRoot,
    mut fetch_app_name: FAppName,
    mut fetch_app_pid: FAppPid,
    fetch_app_windows: FAppWindows,
    probe_window: FWindowProbe,
) -> Result<Option<(String, String, AppInfo, Option<String>, Option<u32>)>, RpcError>
where
    FRoot: FnOnce() -> RootFut,
    RootFut: std::future::Future<Output = Option<Vec<(String, String)>>>,
    FAppName: FnMut(String, String) -> AppNameFut,
    AppNameFut: std::future::Future<Output = Option<String>>,
    FAppPid: FnMut(String) -> AppPidFut,
    AppPidFut: std::future::Future<Output = Option<u32>>,
    FAppWindows: FnOnce(String, String) -> AppWindowsFut,
    AppWindowsFut: std::future::Future<Output = Option<Vec<(String, String)>>>,
    FWindowProbe: FnMut(String, String, bool) -> WindowProbeFut,
    WindowProbeFut: std::future::Future<Output = (Option<String>, Option<Vec<u32>>)>,
{
    let Some(apps) = tokio::time::timeout(call_timeout, fetch_root_apps())
        .await
        .map_err(|_| {
            atspi_timeout_error(
                "registry root lookup",
                call_timeout,
                "AT-SPI2 registry did not respond in time; retry or ensure at-spi2-registryd is responsive.",
            )
        })?
    else {
        return Ok(None);
    };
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

    let hint_matches_filter = |hint: &WindowInfo, explicit: &str| {
        hint.app.matches_query(explicit)
            || match_atspi_app_name(&hint.app.name, explicit).is_some()
            || hint
                .app
                .bundle_id
                .as_deref()
                .is_some_and(|bid| match_atspi_app_name(bid, explicit).is_some())
    };
    let target_pid = win_hint.and_then(|hint| {
        let pid = hint.app.pid?;
        match app_filter {
            Some(explicit) if !hint_matches_filter(hint, explicit) => None,
            _ => Some(pid),
        }
    });

    // Fetch all registered AT-SPI2 app names (and Unix PIDs when `win_hint.app.pid` is known)
    // concurrently with a tight per-app timeout so a single hung or suspended desktop app cannot
    // stall discovery for zbus's 25 s default timeout.
    let name_futs: Vec<_> = apps
        .iter()
        .map(|(bus, path)| {
            let name_fut = fetch_app_name(bus.clone(), path.clone());
            let pid_fut = target_pid.map(|_| fetch_app_pid(bus.clone()));
            let bus = bus.clone();
            let path = path.clone();
            async move {
                let (name_opt, pid_opt) = match pid_fut {
                    Some(pf) => tokio::join!(
                        async {
                            tokio::time::timeout(app_name_timeout, name_fut)
                                .await
                                .ok()
                                .flatten()
                        },
                        async {
                            tokio::time::timeout(app_name_timeout, pf)
                                .await
                                .ok()
                                .flatten()
                        },
                    ),
                    None => (
                        tokio::time::timeout(app_name_timeout, name_fut)
                            .await
                            .ok()
                            .flatten(),
                        None,
                    ),
                };
                name_opt.map(|name| (bus, path, name, pid_opt))
            }
        })
        .collect();
    let named_apps = join_all(name_futs).await;

    let mut chosen: Option<(bool, Option<AppMatchRank>, String, String, String)> = None;
    for (bus, path, name, app_pid) in named_apps.into_iter().flatten() {
        let pid_matched = target_pid.is_some_and(|want| app_pid == Some(want));
        let name_rank = if let Some(explicit) = app_filter {
            match_atspi_app_name(&name, explicit).or_else(|| {
                win_hint
                    .filter(|w| hint_matches_filter(w, explicit))
                    .map(|w| w.app.name.as_str())
                    .and_then(|hint_name| match_atspi_app_name(&name, hint_name))
            })
        } else if let Some(hint) = win_hint {
            match_atspi_app_name(&name, &hint.app.name).or_else(|| {
                hint.app
                    .bundle_id
                    .as_deref()
                    .and_then(|bid| match_atspi_app_name(&name, bid))
            })
        } else if !name.is_empty() {
            Some(AppMatchRank::Exact)
        } else {
            None
        };

        if !pid_matched && name_rank.is_none() {
            continue;
        }

        let candidate_score = (pid_matched, name_rank);
        let better = chosen
            .as_ref()
            .is_none_or(|(best_pid, best_rank, _, _, _)| candidate_score > (*best_pid, *best_rank));
        if better {
            chosen = Some((pid_matched, name_rank, bus, path, name));
            let exact_done = if target_pid.is_some() {
                pid_matched && name_rank == Some(AppMatchRank::Exact)
            } else {
                name_rank == Some(AppMatchRank::Exact)
            };
            if exact_done {
                break;
            }
        }
    }

    let Some((_, _, app_bus, app_path, app_name)) = chosen else {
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

    // Prefer the matching or active frame/window child of the application so the tree starts at
    // the requested window rather than blindly walking window 0.
    let window = tokio::time::timeout(
        call_timeout,
        select_atspi_window_with(
            win_hint,
            || fetch_app_windows(app_bus.clone(), app_path.clone()),
            probe_window,
        ),
    )
    .await
    .map_err(|_| {
        atspi_timeout_error(
            &format!("window lookup for {}", app_info.name),
            call_timeout,
            "The target application did not respond while enumerating its windows; verify the app is responsive and retry.",
        )
    })?;
    if let Some((wbus, wpath, wtitle)) = window {
        return Ok(Some((
            wbus,
            wpath,
            app_info,
            wtitle,
            win_hint.map(|w| w.id),
        )));
    }

    Ok(Some((
        app_bus,
        app_path,
        app_info,
        None,
        win_hint.map(|w| w.id),
    )))
}

async fn find_atspi_target(
    conn: &Connection,
    app_filter: Option<&str>,
    win_hint: Option<&WindowInfo>,
) -> Result<Option<(String, String, AppInfo, Option<String>, Option<u32>)>, RpcError> {
    find_atspi_target_with(
        app_filter,
        win_hint,
        ATSPI_CALL_TIMEOUT,
        ATSPI_APP_NAME_TIMEOUT,
        || async {
            let root_proxy = uncached_proxy(
                conn,
                ATSPI_REGISTRY_DEST,
                ATSPI_ROOT_PATH,
                "org.a11y.atspi.Accessible",
            )
            .await
            .ok()?;
            Some(get_children_via(&root_proxy).await)
        },
        |bus, path| async move {
            let p = uncached_proxy(conn, &bus, &path, "org.a11y.atspi.Accessible")
                .await
                .ok()?;
            Some(p.get_property("Name").await.unwrap_or_default())
        },
        |bus| async move {
            let dbus_proxy = uncached_proxy(
                conn,
                "org.freedesktop.DBus",
                "/org/freedesktop/DBus",
                "org.freedesktop.DBus",
            )
            .await
            .ok()?;
            match dbus_proxy
                .call::<_, _, u32>("GetConnectionUnixProcessID", &(bus.as_str(),))
                .await
            {
                Ok(pid) => Some(pid),
                Err(_) => {
                    evict_closed_atspi_conn(conn);
                    None
                }
            }
        },
        |app_bus, app_path| async move {
            let app_proxy = uncached_proxy(conn, &app_bus, &app_path, "org.a11y.atspi.Accessible")
                .await
                .ok()?;
            Some(get_children_via(&app_proxy).await)
        },
        |wbus, wpath, include_state| async move {
            let Ok(wp) = uncached_proxy(conn, &wbus, &wpath, "org.a11y.atspi.Accessible").await
            else {
                return (None, None);
            };
            if include_state {
                let (name_res, state_res) = tokio::join!(
                    wp.get_property::<String>("Name"),
                    wp.call::<_, _, Vec<u32>>("GetState", &()),
                );
                if name_res.is_err() || state_res.is_err() {
                    evict_closed_atspi_conn(conn);
                }
                (name_res.ok(), state_res.ok())
            } else {
                let name = match wp.get_property::<String>("Name").await {
                    Ok(name) => Some(name),
                    Err(_) => {
                        evict_closed_atspi_conn(conn);
                        None
                    }
                };
                (name, None)
            }
        },
    )
    .await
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

/// Maximum distance (in logical points) from `(0, 0)` for an AT-SPI2 root window frame to be
/// recognized as reporting Wayland window-local coordinates instead of global screen coordinates.
const WAYLAND_LOCAL_ORIGIN_TOLERANCE: f64 = 4.0;

fn atspi_root_frame_bounds(root: &UiNode) -> Option<Rect> {
    if let Some(b) = root.bounds.filter(|b| b.is_finite()) {
        return Some(b);
    }
    if root.role == "application" {
        return root
            .children
            .iter()
            .find(|c| c.role == "window")
            .and_then(|c| c.bounds)
            .filter(|b| b.is_finite());
    }
    None
}

fn rect_within_bounds(rect: Rect, container: Rect, tol: f64) -> bool {
    rect.x >= container.x - tol
        && rect.y >= container.y - tol
        && rect.x + rect.width <= container.x + container.width + tol
        && rect.y + rect.height <= container.y + container.height + tol
}

/// Minimum monitor scale above `1.0` considered HiDPI for AT-SPI2 physical-vs-logical detection.
const HIDPI_SCALE_THRESHOLD: f64 = 1.01;

fn root_bounds_match_scale(rb: Rect, win: Rect, scale: f64) -> bool {
    if !scale.is_finite() || scale <= HIDPI_SCALE_THRESHOLD {
        return false;
    }
    if !rb.is_finite() || !win.is_finite() || rb.is_empty() || win.is_empty() {
        return false;
    }
    let rw = rb.width / win.width;
    let rh = rb.height / win.height;
    let w_closer_to_scale = (rw - scale).abs() < (rw - 1.0).abs();
    let h_closer_to_scale = (rh - scale).abs() < (rh - 1.0).abs();
    let avg_rel_err = ((rw - scale).abs() + (rh - scale).abs()) / (2.0 * scale);
    let max_rel_err = ((rw - scale).abs() / scale).max((rh - scale).abs() / scale);
    w_closer_to_scale && h_closer_to_scale && avg_rel_err <= 0.15 && max_rel_err <= 0.25
}

#[derive(Debug, Default)]
struct DescendantFitStats {
    total: usize,
    untranslated_inside: usize,
    translated_inside: usize,
    min_x: f64,
    min_y: f64,
    horizontal_overflow: bool,
}

impl DescendantFitStats {
    fn new() -> Self {
        Self {
            total: 0,
            untranslated_inside: 0,
            translated_inside: 0,
            min_x: f64::INFINITY,
            min_y: f64::INFINITY,
            horizontal_overflow: false,
        }
    }

    fn record_rect(&mut self, raw: Rect, win: Rect, scale: f64) {
        if !raw.is_finite() || raw.is_empty() {
            return;
        }
        let b = Rect {
            x: raw.x / scale,
            y: raw.y / scale,
            width: raw.width / scale,
            height: raw.height / scale,
        };
        self.total += 1;
        self.min_x = self.min_x.min(b.x);
        self.min_y = self.min_y.min(b.y);
        let fits_x_global = b.x >= win.x - WAYLAND_LOCAL_ORIGIN_TOLERANCE
            && b.x + b.width <= win.x + win.width + WAYLAND_LOCAL_ORIGIN_TOLERANCE;
        let fits_x_local = b.x >= -WAYLAND_LOCAL_ORIGIN_TOLERANCE
            && b.x + b.width <= win.width + WAYLAND_LOCAL_ORIGIN_TOLERANCE;
        if !fits_x_global && !fits_x_local {
            self.horizontal_overflow = true;
        }
        if rect_within_bounds(b, win, WAYLAND_LOCAL_ORIGIN_TOLERANCE) {
            self.untranslated_inside += 1;
        }
        let shifted = Rect {
            x: b.x + win.x,
            y: b.y + win.y,
            width: b.width,
            height: b.height,
        };
        if rect_within_bounds(shifted, win, WAYLAND_LOCAL_ORIGIN_TOLERANCE) {
            self.translated_inside += 1;
        }
    }

    fn best_inside(&self, has_origin_offset: bool) -> usize {
        let local_valid = has_origin_offset
            && self.min_x >= -WAYLAND_LOCAL_ORIGIN_TOLERANCE
            && self.min_y >= -WAYLAND_LOCAL_ORIGIN_TOLERANCE;
        if local_valid {
            self.untranslated_inside.max(self.translated_inside)
        } else {
            self.untranslated_inside
        }
    }
}

fn collect_descendant_fit_stats_at_scale(
    node: &UiNode,
    win: Rect,
    scale: f64,
    stats: &mut DescendantFitStats,
) {
    for child in &node.children {
        if let Some(raw) = child.bounds {
            stats.record_rect(raw, win, scale);
        }
        collect_descendant_fit_stats_at_scale(child, win, scale, stats);
    }
}

fn detect_wayland_transform_from_root_frame(
    rb: Rect,
    win: Rect,
    monitor_scale: Option<f64>,
) -> Option<WaylandAtSpiTransform> {
    let has_origin_offset = win.x.hypot(win.y) >= 0.5;
    let candidate_scale = monitor_scale.filter(|&s| s.is_finite() && s > HIDPI_SCALE_THRESHOLD);
    let scale = match candidate_scale {
        Some(s) if root_bounds_match_scale(rb, win, s) => s,
        _ => 1.0,
    };
    let rb_scaled = Rect {
        x: rb.x / scale,
        y: rb.y / scale,
        width: rb.width / scale,
        height: rb.height / scale,
    };
    let (window_local, offset) = if has_origin_offset {
        let dist_to_zero = rb_scaled.x.hypot(rb_scaled.y);
        let dist_to_win = (rb_scaled.x - win.x).hypot(rb_scaled.y - win.y);
        if dist_to_zero <= WAYLAND_LOCAL_ORIGIN_TOLERANCE && dist_to_zero < dist_to_win {
            (true, (win.x, win.y))
        } else {
            (false, (0.0, 0.0))
        }
    } else {
        (false, (0.0, 0.0))
    };
    let transform = WaylandAtSpiTransform {
        scale,
        offset,
        window_local,
    };
    (!transform.is_identity()).then_some(transform)
}

fn detect_wayland_transform_from_descendants<FScaled>(
    stats_1x: DescendantFitStats,
    compute_scaled: FScaled,
    win: Rect,
    monitor_scale: Option<f64>,
) -> Option<WaylandAtSpiTransform>
where
    FScaled: FnOnce(f64) -> DescendantFitStats,
{
    if stats_1x.total == 0 {
        return None;
    }
    let has_origin_offset = win.x.hypot(win.y) >= 0.5;
    let candidate_scale = monitor_scale.filter(|&s| s.is_finite() && s > HIDPI_SCALE_THRESHOLD);

    let (scale, chosen_stats) = if let Some(s) = candidate_scale
        && stats_1x.horizontal_overflow
    {
        let stats_sx = compute_scaled(s);
        if stats_sx.best_inside(has_origin_offset) > stats_1x.best_inside(has_origin_offset) {
            (s, stats_sx)
        } else {
            (1.0, stats_1x)
        }
    } else {
        (1.0, stats_1x)
    };

    let (window_local, offset) = if has_origin_offset
        && chosen_stats.translated_inside > chosen_stats.untranslated_inside
        && chosen_stats.min_x >= -WAYLAND_LOCAL_ORIGIN_TOLERANCE
        && chosen_stats.min_y >= -WAYLAND_LOCAL_ORIGIN_TOLERANCE
    {
        (true, (win.x, win.y))
    } else {
        (false, (0.0, 0.0))
    };

    let transform = WaylandAtSpiTransform {
        scale,
        offset,
        window_local,
    };
    (!transform.is_identity()).then_some(transform)
}

/// Compute the [`WaylandAtSpiTransform`] needed to map raw Wayland AT-SPI2
/// `GetExtents(ATSPI_COORD_TYPE_SCREEN)` coordinates (which may be physical HiDPI pixels and/or
/// window-local `(0, 0)`-based coordinates) into global compositor logical coordinates, or `None`
/// when the tree already reports global logical coordinates.
fn detect_wayland_atspi_transform(
    root: &UiNode,
    win_bounds: Option<Rect>,
    monitor_scale: Option<f64>,
    is_subtree: bool,
    inherited_transform: Option<WaylandAtSpiTransform>,
) -> Option<WaylandAtSpiTransform> {
    if let Some(prev) = inherited_transform {
        let scale = if prev.scale > HIDPI_SCALE_THRESHOLD {
            monitor_scale
                .filter(|&s| s.is_finite() && s > 0.0)
                .unwrap_or(prev.scale)
        } else {
            1.0
        };
        let offset = if prev.window_local {
            win_bounds
                .filter(|b| b.is_finite())
                .map(|b| (b.x, b.y))
                .unwrap_or(prev.offset)
        } else {
            prev.offset
        };
        if !scale.is_finite() || scale <= 0.0 || !offset.0.is_finite() || !offset.1.is_finite() {
            return None;
        }
        let next = WaylandAtSpiTransform {
            scale,
            offset,
            window_local: prev.window_local,
        };
        return (!next.is_identity() || next.window_local).then_some(next);
    }

    if is_subtree && root.role != "window" {
        return None;
    }

    let win = win_bounds.filter(|b| b.is_finite())?;

    if let Some(rb) = atspi_root_frame_bounds(root) {
        return detect_wayland_transform_from_root_frame(rb, win, monitor_scale);
    }

    let mut stats_1x = DescendantFitStats::new();
    collect_descendant_fit_stats_at_scale(root, win, 1.0, &mut stats_1x);
    detect_wayland_transform_from_descendants(
        stats_1x,
        |s| {
            let mut stats_sx = DescendantFitStats::new();
            collect_descendant_fit_stats_at_scale(root, win, s, &mut stats_sx);
            stats_sx
        },
        win,
        monitor_scale,
    )
}

fn transform_ui_node_bounds(node: &mut UiNode, transform: WaylandAtSpiTransform) {
    if let Some(ref mut rect) = node.bounds
        && rect.is_finite()
    {
        *rect = transform.apply(*rect);
    }
    for child in &mut node.children {
        transform_ui_node_bounds(child, transform);
    }
}

/// Normalize Wayland AT-SPI2 bounds (HiDPI physical scale and/or window-local origin) in-place
/// for both the emitted `UiNode` tree and the stored `AtSpiRefEntry` table so Set-of-Marks boxes
/// and pointer-fallback clicks align with compositor logical coordinates without double-offsetting
/// or mis-scaling X11/XWayland or logical-coordinate clients.
fn normalize_wayland_atspi_bounds(
    root: &mut UiNode,
    refs: &mut HashMap<String, AtSpiRefEntry>,
    win_bounds: Option<Rect>,
    monitor_scale: Option<f64>,
    is_wayland: bool,
    is_subtree: bool,
    inherited_transform: Option<WaylandAtSpiTransform>,
) -> Option<WaylandAtSpiTransform> {
    if !is_wayland {
        return None;
    }
    let transform = detect_wayland_atspi_transform(
        root,
        win_bounds,
        monitor_scale,
        is_subtree,
        inherited_transform,
    )?;
    if !transform.is_identity() {
        transform_ui_node_bounds(root, transform);
        for entry in refs.values_mut() {
            if let Some(ref mut rect) = entry.bounds
                && rect.is_finite()
            {
                *rect = transform.apply(*rect);
            }
        }
    }
    for entry in refs.values_mut() {
        entry.wayland_transform = Some(transform);
    }
    Some(transform)
}

async fn get_extents(conn: &Connection, bus: &str, path: &str) -> Option<Rect> {
    let proxy = uncached_proxy(conn, bus, path, "org.a11y.atspi.Component")
        .await
        .ok()?;
    // coord_type 0 = ATSPI_COORD_TYPE_SCREEN
    let (x, y, w, h): (i32, i32, i32, i32) = match proxy.call("GetExtents", &(0u32,)).await {
        Ok(extents) => extents,
        Err(_) => {
            evict_closed_atspi_conn(conn);
            return None;
        }
    };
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
                    ATSPI_MENU_SEARCH_BUDGET,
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

    #[test]
    fn decode_atspi_node_states_decodes_enabled_focused_selected_and_fallbacks() {
        const INVALID: u32 = 1u32 << ATSPI_STATE_INVALID_BIT;
        const CHECKED: u32 = 1u32 << ATSPI_STATE_CHECKED_BIT;
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const FOCUSED: u32 = 1u32 << ATSPI_STATE_FOCUSED_BIT;
        const SELECTED: u32 = 1u32 << ATSPI_STATE_SELECTED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;
        const VISIBLE: u32 = 1u32 << 30;

        // Empty, zero, and INVALID-only bitsets degrade safely to enabled=true, focused=false, selected=false.
        for empty in [&[][..], &[0][..], &[0, 0][..], &[INVALID, 0][..]] {
            assert_eq!(
                decode_atspi_node_states(empty),
                AtSpiNodeStates {
                    enabled: true,
                    focused: false,
                    selected: false,
                }
            );
        }

        // Enabled + sensitive baseline.
        assert_eq!(
            decode_atspi_node_states(&[ENABLED | SENSITIVE | VISIBLE, 0]),
            AtSpiNodeStates {
                enabled: true,
                focused: false,
                selected: false,
            }
        );

        // Disabled variants (missing ENABLED, missing SENSITIVE, or non-zero upper word).
        for disabled in [
            &[SENSITIVE | VISIBLE, 0][..],
            &[ENABLED | VISIBLE, 0][..],
            &[VISIBLE, 0][..],
            &[0, 1 << 9][..],
        ] {
            assert_eq!(
                decode_atspi_node_states(disabled),
                AtSpiNodeStates {
                    enabled: false,
                    focused: false,
                    selected: false,
                }
            );
        }

        // Focused control (bit 12).
        assert_eq!(
            decode_atspi_node_states(&[ENABLED | SENSITIVE | FOCUSED, 0]),
            AtSpiNodeStates {
                enabled: true,
                focused: true,
                selected: false,
            }
        );

        // Selected item/tab (bit 23).
        assert_eq!(
            decode_atspi_node_states(&[ENABLED | SENSITIVE | SELECTED, 0]),
            AtSpiNodeStates {
                enabled: true,
                focused: false,
                selected: true,
            }
        );

        // Checked checkbox/radio (bit 4) maps to selected=true, including when disabled.
        assert_eq!(
            decode_atspi_node_states(&[ENABLED | SENSITIVE | CHECKED, 0]),
            AtSpiNodeStates {
                enabled: true,
                focused: false,
                selected: true,
            }
        );
        assert_eq!(
            decode_atspi_node_states(&[VISIBLE | CHECKED, 0]),
            AtSpiNodeStates {
                enabled: false,
                focused: false,
                selected: true,
            }
        );

        // Combined focused + selected + checked.
        assert_eq!(
            decode_atspi_node_states(&[ENABLED | SENSITIVE | FOCUSED | SELECTED | CHECKED, 0]),
            AtSpiNodeStates {
                enabled: true,
                focused: true,
                selected: true,
            }
        );
    }

    #[tokio::test]
    async fn build_atspi_node_props_with_preserves_focused_and_selected_containers_and_states() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        const CHECKED: u32 = 1u32 << ATSPI_STATE_CHECKED_BIT;
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const FOCUSED: u32 = 1u32 << ATSPI_STATE_FOCUSED_BIT;
        const SELECTED: u32 = 1u32 << ATSPI_STATE_SELECTED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;
        const VISIBLE: u32 = 1u32 << 30;

        let comp_ifaces = vec!["org.a11y.atspi.Component".to_string()];
        let rect = Rect {
            x: 10.0,
            y: 20.0,
            width: 100.0,
            height: 32.0,
        };

        // 1. Plain anonymous panel is decorative and skips Component.GetExtents.
        let extents_called = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&extents_called);
        let props = build_atspi_node_props_with(
            1,
            "panel",
            None,
            None,
            &comp_ifaces,
            &[ENABLED | SENSITIVE, 0],
            true,
            true,
            || async { None },
            || async move {
                called_clone.store(true, Ordering::SeqCst);
                Some(rect)
            },
        )
        .await;
        assert!(props.decorative);
        assert!(!extents_called.load(Ordering::SeqCst));
        assert_eq!(props.data.bounds, None);
        assert!(props.data.enabled);
        assert!(!props.data.focused);
        assert!(!props.data.selected);

        // 2. Focused anonymous panel is NOT decorative, fetches extents, and preserves bounds.
        let extents_called = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&extents_called);
        let props = build_atspi_node_props_with(
            1,
            "panel",
            None,
            None,
            &comp_ifaces,
            &[ENABLED | SENSITIVE | FOCUSED, 0],
            true,
            true,
            || async { None },
            || async move {
                called_clone.store(true, Ordering::SeqCst);
                Some(rect)
            },
        )
        .await;
        assert!(!props.decorative);
        assert!(extents_called.load(Ordering::SeqCst));
        assert_eq!(props.data.bounds, Some(rect));
        assert!(props.data.enabled);
        assert!(props.data.focused);
        assert!(!props.data.selected);

        // 3. Selected (or checked) anonymous panel is NOT decorative and fetches extents.
        for bit in [SELECTED, CHECKED] {
            let extents_called = Arc::new(AtomicBool::new(false));
            let called_clone = Arc::clone(&extents_called);
            let props = build_atspi_node_props_with(
                1,
                "panel",
                None,
                None,
                &comp_ifaces,
                &[ENABLED | SENSITIVE | bit, 0],
                true,
                true,
                || async { None },
                || async move {
                    called_clone.store(true, Ordering::SeqCst);
                    Some(rect)
                },
            )
            .await;
            assert!(!props.decorative);
            assert!(extents_called.load(Ordering::SeqCst));
            assert_eq!(props.data.bounds, Some(rect));
            assert!(props.data.enabled);
            assert!(!props.data.focused);
            assert!(props.data.selected);
        }

        // 4. Disabled button reports enabled=false while empty GetState degrades to enabled=true.
        let disabled = build_atspi_node_props_with(
            1,
            "push button",
            Some("Submit"),
            None,
            &[
                "org.a11y.atspi.Action".to_string(),
                "org.a11y.atspi.Component".to_string(),
            ],
            &[SENSITIVE | VISIBLE, 0],
            true,
            true,
            || async { None },
            || async { Some(rect) },
        )
        .await;
        assert!(!disabled.decorative);
        assert!(!disabled.data.enabled);
        assert!(!disabled.data.focused);
        assert!(!disabled.data.selected);

        let fallback = build_atspi_node_props_with(
            1,
            "push button",
            Some("Fallback"),
            None,
            &["org.a11y.atspi.Action".to_string()],
            &[],
            true,
            true,
            || async { None },
            || async { Some(rect) },
        )
        .await;
        assert!(fallback.data.enabled);
        assert!(!fallback.data.focused);
        assert!(!fallback.data.selected);
    }

    #[tokio::test]
    async fn walk_atspi_tree_with_preserves_disabled_focused_selected_and_prioritizes_them() {
        const CHECKED: u32 = 1u32 << ATSPI_STATE_CHECKED_BIT;
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const FOCUSED: u32 = 1u32 << ATSPI_STATE_FOCUSED_BIT;
        const SELECTED: u32 = 1u32 << ATSPI_STATE_SELECTED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;
        const VISIBLE: u32 = 1u32 << 30;

        #[derive(Clone)]
        struct FakeNode {
            role: &'static str,
            name: Option<&'static str>,
            ifaces: Vec<String>,
            states: Vec<u32>,
            bounds: Option<Rect>,
            children: Vec<&'static str>,
        }

        let comp = vec!["org.a11y.atspi.Component".to_string()];
        let btn_ifaces = vec![
            "org.a11y.atspi.Action".to_string(),
            "org.a11y.atspi.Component".to_string(),
        ];
        let normal_rect = Some(Rect {
            x: 10.0,
            y: 10.0,
            width: 80.0,
            height: 24.0,
        });
        let sliver_rect = Some(Rect {
            x: 10.0,
            y: 10.0,
            width: 1.0,
            height: 1.0,
        });

        let nodes: HashMap<&str, FakeNode> = HashMap::from([
            (
                "/root",
                FakeNode {
                    role: "frame",
                    name: Some("Settings"),
                    ifaces: comp.clone(),
                    states: vec![ENABLED | SENSITIVE | VISIBLE, 0],
                    bounds: Some(Rect {
                        x: 0.0,
                        y: 0.0,
                        width: 800.0,
                        height: 600.0,
                    }),
                    children: vec![
                        "/wrapper",
                        "/focused_sliver_panel",
                        "/selected_panel",
                        "/checked_box",
                        "/focused_entry",
                    ],
                },
            ),
            (
                "/wrapper",
                FakeNode {
                    role: "panel",
                    name: None,
                    ifaces: comp.clone(),
                    states: vec![ENABLED | SENSITIVE, 0],
                    bounds: normal_rect,
                    children: vec!["/disabled_btn"],
                },
            ),
            (
                "/disabled_btn",
                FakeNode {
                    role: "push button",
                    name: Some("Apply"),
                    ifaces: btn_ifaces.clone(),
                    states: vec![SENSITIVE | VISIBLE, 0],
                    bounds: normal_rect,
                    children: vec![],
                },
            ),
            (
                "/focused_sliver_panel",
                FakeNode {
                    role: "panel",
                    name: None,
                    ifaces: comp.clone(),
                    states: vec![ENABLED | SENSITIVE | FOCUSED, 0],
                    bounds: sliver_rect,
                    children: vec![],
                },
            ),
            (
                "/selected_panel",
                FakeNode {
                    role: "panel",
                    name: None,
                    ifaces: comp.clone(),
                    states: vec![ENABLED | SENSITIVE | SELECTED, 0],
                    bounds: normal_rect,
                    children: vec![],
                },
            ),
            (
                "/checked_box",
                FakeNode {
                    role: "check box",
                    name: Some("Enable telemetry"),
                    ifaces: btn_ifaces.clone(),
                    states: vec![ENABLED | SENSITIVE | CHECKED, 0],
                    bounds: normal_rect,
                    children: vec![],
                },
            ),
            (
                "/focused_entry",
                FakeNode {
                    role: "entry",
                    name: Some("Search"),
                    ifaces: vec![
                        "org.a11y.atspi.EditableText".to_string(),
                        "org.a11y.atspi.Component".to_string(),
                    ],
                    states: vec![ENABLED | SENSITIVE | FOCUSED, 0],
                    bounds: normal_rect,
                    children: vec![],
                },
            ),
        ]);

        let app = test_app_info("Settings");
        let builder = walk_atspi_tree_with(
            ("bus".into(), "/root".into()),
            WalkBudget::new(8, 64),
            Duration::from_secs(1),
            &app,
            Some(1),
            |_bus, path, depth| {
                let node = nodes.get(path.as_str()).cloned();
                async move {
                    let node = node?;
                    let props = build_atspi_node_props_with(
                        depth,
                        node.role,
                        node.name,
                        None,
                        &node.ifaces,
                        &node.states,
                        true,
                        true,
                        || async { None },
                        || async { node.bounds },
                    )
                    .await;
                    Some((props, path))
                }
            },
            |path| {
                let count = nodes
                    .get(path.as_str())
                    .map_or(0, |n| n.children.len() as i32);
                async move { count }
            },
            |path, start, end| {
                let children: Vec<(String, String)> = nodes
                    .get(path.as_str())
                    .map(|n| {
                        n.children[start.min(n.children.len())..end.min(n.children.len())]
                            .iter()
                            .map(|c| ("bus".to_string(), (*c).to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                async move { children }
            },
            |_bus, _path, _start, _end| async { Some(Vec::new()) },
        )
        .await;

        let out = builder.finish_with_seq(test_fallback_root(), |_| 1);
        assert_eq!(out.root.children.len(), 5);

        // Plain wrapper was flattened, lifting the disabled Apply button directly under root.
        let apply = &out.root.children[0];
        assert_eq!(apply.role, "button");
        assert_eq!(apply.title.as_deref(), Some("Apply"));
        assert!(!apply.enabled);
        assert!(!apply.focused);
        assert!(!apply.selected);

        // Focused anonymous sliver panel was NOT flattened and NOT pruned by is_clipped_sliver.
        let focused_panel = &out.root.children[1];
        assert_eq!(focused_panel.role, "group");
        assert!(focused_panel.enabled);
        assert!(focused_panel.focused);
        assert!(!focused_panel.selected);
        assert_eq!(focused_panel.bounds, sliver_rect);
        assert!(out.refs.contains_key(&focused_panel.ref_id));

        // Selected anonymous panel was NOT flattened as decorative.
        let selected_panel = &out.root.children[2];
        assert_eq!(selected_panel.role, "group");
        assert!(selected_panel.enabled);
        assert!(!selected_panel.focused);
        assert!(selected_panel.selected);
        assert!(out.refs.contains_key(&selected_panel.ref_id));

        // Checked checkbox reports selected=true.
        let checkbox = &out.root.children[3];
        assert_eq!(checkbox.role, "checkbox");
        assert!(checkbox.enabled);
        assert!(!checkbox.focused);
        assert!(checkbox.selected);

        // Focused entry reports focused=true.
        let entry = &out.root.children[4];
        assert_eq!(entry.role, "textfield");
        assert!(entry.enabled);
        assert!(entry.focused);
        assert!(!entry.selected);

        // Tight max_nodes budget prioritizes focused/selected labels ahead of plain informative text.
        let tight_nodes: HashMap<&str, FakeNode> = HashMap::from([
            (
                "/root",
                FakeNode {
                    role: "frame",
                    name: Some("List"),
                    ifaces: comp.clone(),
                    states: vec![ENABLED | SENSITIVE, 0],
                    bounds: normal_rect,
                    children: vec!["/plain_1", "/plain_2", "/focused_lbl", "/selected_lbl"],
                },
            ),
            (
                "/plain_1",
                FakeNode {
                    role: "label",
                    name: Some("Plain 1"),
                    ifaces: comp.clone(),
                    states: vec![ENABLED | SENSITIVE, 0],
                    bounds: normal_rect,
                    children: vec![],
                },
            ),
            (
                "/plain_2",
                FakeNode {
                    role: "label",
                    name: Some("Plain 2"),
                    ifaces: comp.clone(),
                    states: vec![ENABLED | SENSITIVE, 0],
                    bounds: normal_rect,
                    children: vec![],
                },
            ),
            (
                "/focused_lbl",
                FakeNode {
                    role: "label",
                    name: Some("Focused item"),
                    ifaces: comp.clone(),
                    states: vec![ENABLED | SENSITIVE | FOCUSED, 0],
                    bounds: normal_rect,
                    children: vec![],
                },
            ),
            (
                "/selected_lbl",
                FakeNode {
                    role: "label",
                    name: Some("Selected item"),
                    ifaces: comp.clone(),
                    states: vec![ENABLED | SENSITIVE | SELECTED, 0],
                    bounds: normal_rect,
                    children: vec![],
                },
            ),
        ]);
        let tight_builder = walk_atspi_tree_with(
            ("bus".into(), "/root".into()),
            WalkBudget::new(8, 3),
            Duration::from_secs(1),
            &app,
            Some(1),
            |_bus, path, depth| {
                let node = tight_nodes.get(path.as_str()).cloned();
                async move {
                    let node = node?;
                    let props = build_atspi_node_props_with(
                        depth,
                        node.role,
                        node.name,
                        None,
                        &node.ifaces,
                        &node.states,
                        true,
                        true,
                        || async { None },
                        || async { node.bounds },
                    )
                    .await;
                    Some((props, path))
                }
            },
            |path| {
                let count = tight_nodes
                    .get(path.as_str())
                    .map_or(0, |n| n.children.len() as i32);
                async move { count }
            },
            |path, start, end| {
                let children: Vec<(String, String)> = tight_nodes
                    .get(path.as_str())
                    .map(|n| {
                        n.children[start.min(n.children.len())..end.min(n.children.len())]
                            .iter()
                            .map(|c| ("bus".to_string(), (*c).to_string()))
                            .collect()
                    })
                    .unwrap_or_default();
                async move { children }
            },
            |_bus, _path, _start, _end| async { Some(Vec::new()) },
        )
        .await;
        let tight_out = tight_builder.finish_with_seq(test_fallback_root(), |_| 1);
        let titles: Vec<Option<&str>> = tight_out
            .root
            .children
            .iter()
            .map(|c| c.title.as_deref())
            .collect();
        assert_eq!(titles, vec![Some("Focused item"), Some("Selected item")]);
        assert!(tight_out.root.children[0].focused);
        assert!(tight_out.root.children[1].selected);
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
            ATSPI_CALL_TIMEOUT,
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
            ATSPI_CALL_TIMEOUT,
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
            ATSPI_CALL_TIMEOUT,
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
                ATSPI_CALL_TIMEOUT,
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
            ATSPI_CALL_TIMEOUT,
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
            ATSPI_CALL_TIMEOUT,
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

    fn test_app_info(name: &str) -> AppInfo {
        AppInfo {
            name: name.into(),
            bundle_id: None,
            pid: Some(4242),
            path: None,
            running: true,
        }
    }

    fn test_fallback_root() -> UiNode {
        UiNode {
            ref_id: "@e1".into(),
            role: "window".into(),
            subrole: None,
            title: Some("Fallback".into()),
            label: None,
            value: None,
            bounds: None,
            enabled: true,
            focused: true,
            selected: false,
            actions: Vec::new(),
            children: Vec::new(),
        }
    }

    fn test_node_props(role: &str, title: &str) -> AtSpiNodeProps {
        AtSpiNodeProps {
            data: AxNodeData {
                role: role.into(),
                subrole: None,
                title: Some(title.into()),
                label: None,
                value: None,
                bounds: None,
                enabled: true,
                focused: false,
                selected: false,
                actions: vec![ElementAction::Press],
            },
            is_password: false,
            decorative: false,
            has_component: true,
        }
    }

    #[tokio::test]
    async fn dial_atspi_bus_with_bounds_env_cached_and_session_resolution() {
        let short = Duration::from_millis(30);

        // 1. Stalled env_addr dial returns ErrorCode::Timeout promptly with actionable Next hint.
        let cache = Mutex::new(None);
        let started = Instant::now();
        let err = dial_atspi_bus_with(
            &cache,
            Some("unix:path=/tmp/stalled-env"),
            short,
            |_addr| std::future::pending::<Result<u32, RpcError>>(),
            || async { Ok("unix:path=/tmp/unused".to_string()) },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));

        // 2. Stalled cached address dial returns Timeout promptly and clears the stale cache slot.
        let cache = Mutex::new(Some("unix:path=/tmp/stalled-cached".to_string()));
        let started = Instant::now();
        let err = dial_atspi_bus_with(
            &cache,
            None,
            short,
            |_addr| std::future::pending::<Result<u32, RpcError>>(),
            || async { Ok("unix:path=/tmp/unused".to_string()) },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            cache.lock().unwrap().is_none(),
            "timed-out cached AT-SPI address must be evicted"
        );

        // 3. Stalled session D-Bus GetAddress returns Timeout promptly.
        let cache = Mutex::new(None);
        let started = Instant::now();
        let err = dial_atspi_bus_with(
            &cache,
            None,
            short,
            |_addr| async { Ok(7u32) },
            std::future::pending::<Result<String, RpcError>>,
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));

        // 4. Stalled dial after resolving address returns Timeout promptly without caching.
        let cache = Mutex::new(None);
        let started = Instant::now();
        let err = dial_atspi_bus_with(
            &cache,
            None,
            short,
            |_addr| std::future::pending::<Result<u32, RpcError>>(),
            || async { Ok("unix:path=/tmp/resolved-stalled".to_string()) },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(cache.lock().unwrap().is_none());

        // 5. Fast resolve + dial succeeds and caches the trimmed bus address.
        let cache = Mutex::new(None);
        let conn = dial_atspi_bus_with(
            &cache,
            None,
            Duration::from_secs(1),
            |addr| async move {
                assert_eq!(addr, "unix:path=/tmp/atspi-ok");
                Ok(42u32)
            },
            || async { Ok("  unix:path=/tmp/atspi-ok \n".to_string()) },
        )
        .await
        .unwrap();
        assert_eq!(conn, 42);
        assert_eq!(
            cache.lock().unwrap().as_deref(),
            Some("unix:path=/tmp/atspi-ok")
        );
    }

    #[tokio::test]
    async fn walk_atspi_tree_with_truncates_promptly_on_stalled_node_and_child_fetches() {
        let app = test_app_info("FrozenApp");
        let short = Duration::from_millis(40);

        // 1. Stalled per-node fetch on second child truncates promptly and preserves completed nodes.
        let started = Instant::now();
        let builder = walk_atspi_tree_with(
            ("bus".into(), "/root".into()),
            WalkBudget::new(8, 64),
            short,
            &app,
            Some(1),
            |_bus, path, _depth| async move {
                if path == "/hung" {
                    std::future::pending::<Option<(AtSpiNodeProps, String)>>().await
                } else {
                    Some((test_node_props("button", &path), path))
                }
            },
            |handle| async move { if handle == "/root" { 2 } else { 0 } },
            |handle, start, end| async move {
                if handle == "/root" {
                    let all = [
                        ("bus".to_string(), "/ok".to_string()),
                        ("bus".to_string(), "/hung".to_string()),
                    ];
                    all[start.min(all.len())..end.min(all.len())].to_vec()
                } else {
                    Vec::new()
                }
            },
            |_bus, _path, _start, _end| async { Some(Vec::new()) },
        )
        .await;
        assert!(started.elapsed() < Duration::from_secs(1));
        let out = builder.finish_with_seq(test_fallback_root(), |_| 1);
        assert!(
            out.truncated,
            "stalled per-node fetch must mark snapshot truncated"
        );
        assert_eq!(out.root.title.as_deref(), Some("/root"));
        assert_eq!(out.root.children.len(), 1);
        assert_eq!(out.root.children[0].title.as_deref(), Some("/ok"));

        // 2. Stalled ChildCount during Expand truncates promptly and keeps the root node.
        let started = Instant::now();
        let builder = walk_atspi_tree_with(
            ("bus".into(), "/root".into()),
            WalkBudget::new(8, 64),
            short,
            &app,
            Some(1),
            |_bus, path, _depth| async move { Some((test_node_props("window", &path), path)) },
            |_handle| std::future::pending::<i32>(),
            |_handle, _start, _end| async { Vec::new() },
            |_bus, _path, _start, _end| async { Some(Vec::new()) },
        )
        .await;
        assert!(started.elapsed() < Duration::from_secs(1));
        let out = builder.finish_with_seq(test_fallback_root(), |_| 1);
        assert!(
            out.truncated,
            "stalled ChildCount must mark snapshot truncated"
        );
        assert_eq!(out.root.title.as_deref(), Some("/root"));

        // 3. Stalled get_children_range during primary Expand batch truncates promptly.
        let started = Instant::now();
        let builder = walk_atspi_tree_with(
            ("bus".into(), "/root".into()),
            WalkBudget::new(8, 64),
            short,
            &app,
            Some(1),
            |_bus, path, _depth| async move { Some((test_node_props("window", &path), path)) },
            |_handle| async { 3 },
            |_handle, _start, _end| std::future::pending::<Vec<(String, String)>>(),
            |_bus, _path, _start, _end| async { Some(Vec::new()) },
        )
        .await;
        assert!(started.elapsed() < Duration::from_secs(1));
        let out = builder.finish_with_seq(test_fallback_root(), |_| 1);
        assert!(
            out.truncated,
            "stalled primary children fetch must mark snapshot truncated"
        );

        // 4. Stalled lazy-tail child batch truncates promptly.
        let wide_count = (DEFAULT_PRIMARY_FANOUT + 2) as i32;
        let started = Instant::now();
        let builder = walk_atspi_tree_with(
            ("bus".into(), "/root".into()),
            WalkBudget::new(8, 64),
            short,
            &app,
            Some(1),
            |_bus, path, _depth| async move { Some((test_node_props("button", &path), path)) },
            |handle| async move { if handle == "/root" { wide_count } else { 0 } },
            |handle, start, end| async move {
                if handle == "/root" {
                    (start..end)
                        .map(|i| ("bus".to_string(), format!("/child/{i}")))
                        .collect()
                } else {
                    Vec::new()
                }
            },
            |_bus, _path, _start, _end| std::future::pending::<Option<Vec<(String, String)>>>(),
        )
        .await;
        assert!(started.elapsed() < Duration::from_secs(1));
        let out = builder.finish_with_seq(test_fallback_root(), |_| 1);
        assert!(
            out.truncated,
            "stalled lazy tail fetch must mark snapshot truncated"
        );
        assert_eq!(out.root.children.len(), DEFAULT_PRIMARY_FANOUT);

        // 5. Stalled ChildCount during CheckChildrenForTruncation (max_depth = 0) truncates promptly.
        let started = Instant::now();
        let builder = walk_atspi_tree_with(
            ("bus".into(), "/root".into()),
            WalkBudget::new(0, 64),
            short,
            &app,
            Some(1),
            |_bus, path, _depth| async move { Some((test_node_props("window", &path), path)) },
            |_handle| std::future::pending::<i32>(),
            |_handle, _start, _end| async { Vec::new() },
            |_bus, _path, _start, _end| async { Some(Vec::new()) },
        )
        .await;
        assert!(started.elapsed() < Duration::from_secs(1));
        let out = builder.finish_with_seq(test_fallback_root(), |_| 1);
        assert!(
            out.truncated,
            "stalled truncation ChildCount probe must mark snapshot truncated"
        );
    }

    #[tokio::test]
    async fn find_atspi_target_with_bounds_root_and_window_lookups() {
        let short = Duration::from_millis(30);

        // 1. Stalled registry root lookup returns ErrorCode::Timeout promptly with Next hint.
        let started = Instant::now();
        let err = find_atspi_target_with(
            Some("Editor"),
            None,
            short,
            short,
            std::future::pending::<Option<Vec<(String, String)>>>,
            |_bus, _path| async { Some("Editor".to_string()) },
            |_bus| async { None },
            |_bus, _path| async { None },
            |_bus, _path, _include_state| async { (None, None) },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));

        // 2. Stalled window child enumeration returns ErrorCode::Timeout promptly with Next hint.
        let started = Instant::now();
        let err = find_atspi_target_with(
            Some("Editor"),
            None,
            short,
            Duration::from_millis(200),
            || async { Some(vec![("bus.ed".to_string(), "/app/ed".to_string())]) },
            |_bus, _path| async { Some("Editor".to_string()) },
            |_bus| async { None },
            |_bus, _path| std::future::pending::<Option<Vec<(String, String)>>>(),
            |_bus, _path, _include_state| async { (None, None) },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.message.contains("Editor"), "msg: {}", err.message);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));

        // 3. Stalled multi-window metadata probe is also bounded by call_timeout.
        let started = Instant::now();
        let err = find_atspi_target_with(
            Some("Editor"),
            None,
            short,
            Duration::from_millis(200),
            || async { Some(vec![("bus.ed".to_string(), "/app/ed".to_string())]) },
            |_bus, _path| async { Some("Editor".to_string()) },
            |_bus| async { None },
            |bus, _path| async move {
                Some(vec![
                    (bus.clone(), "/win/0".to_string()),
                    (bus, "/win/1".to_string()),
                ])
            },
            |_bus, path, _include_state| async move {
                if path == "/win/1" {
                    std::future::pending::<(Option<String>, Option<Vec<u32>>)>().await
                } else {
                    (Some("First".to_string()), Some(vec![0, 0]))
                }
            },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.message.contains("Editor"), "msg: {}", err.message);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));

        // 4. Hung sibling app during app-name fan-out does not block resolving a healthy app.
        let started = Instant::now();
        let (wbus, wpath, app, wtitle, _) = find_atspi_target_with(
            Some("Notes"),
            None,
            Duration::from_millis(200),
            short,
            || async {
                Some(vec![
                    ("bus.hung".to_string(), "/app/hung".to_string()),
                    ("bus.notes".to_string(), "/app/notes".to_string()),
                ])
            },
            |bus, _path| async move {
                if bus == "bus.hung" {
                    std::future::pending::<Option<String>>().await
                } else {
                    Some("Notes".to_string())
                }
            },
            |_bus| async { None },
            |bus, _path| async move { Some(vec![(bus, "/win/1".to_string())]) },
            |_bus, _path, include_state| async move {
                assert!(
                    !include_state,
                    "single-window fast path must not request GetState"
                );
                (Some("Main".to_string()), None)
            },
        )
        .await
        .unwrap()
        .expect("healthy app should resolve despite hung sibling");
        assert_eq!(wbus, "bus.notes");
        assert_eq!(wpath, "/win/1");
        assert_eq!(app.name, "Notes");
        assert_eq!(wtitle.as_deref(), Some("Main"));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn find_atspi_target_with_selects_matching_or_active_window_and_fast_paths_single_window()
    {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tokio::sync::Barrier;

        const ACTIVE: u32 = 1u32 << ATSPI_STATE_ACTIVE_BIT;
        const VISIBLE: u32 = 1u32 << 30;

        let make_hint = |id: u32, title: &str, focused: bool| {
            let mut w = make_window(id, "Google Chrome", 2001);
            w.title = title.into();
            w.focused = focused;
            w
        };

        // 1. Multi-window exact match (case-insensitive, trimmed) beats windows[0], partial
        //    matches, and an unrelated ATSPI_STATE_ACTIVE sibling, while probing concurrently.
        let barrier = Arc::new(Barrier::new(4));
        let hint_exact = make_hint(22, "  docs - google chrome ", false);
        let state_calls = Arc::new(AtomicUsize::new(0));
        let state_calls_clone = Arc::clone(&state_calls);
        let (_, wpath, _, wtitle, wid) = find_atspi_target_with(
            Some("Google Chrome"),
            Some(&hint_exact),
            Duration::from_secs(1),
            Duration::from_secs(1),
            || async { Some(vec![("bus.chrome".into(), "/app/chrome".into())]) },
            |_, _| async { Some("Google Chrome".into()) },
            |_| async { Some(2001) },
            |bus, _| async move {
                Some(vec![
                    (bus.clone(), "/win/0".into()),
                    (bus.clone(), "/win/1".into()),
                    (bus.clone(), "/win/2".into()),
                    (bus, "/win/3".into()),
                ])
            },
            |_, path, include_state| {
                let barrier = Arc::clone(&barrier);
                let state_calls = Arc::clone(&state_calls_clone);
                async move {
                    // Barrier only releases if all 4 window probes are polled concurrently.
                    barrier.wait().await;
                    if include_state {
                        state_calls.fetch_add(1, Ordering::SeqCst);
                    }
                    match path.as_str() {
                        "/win/0" => (Some("Inbox - Google Chrome".into()), Some(vec![ACTIVE, 0])),
                        "/win/1" => (
                            Some("My Docs - Google Chrome".into()),
                            Some(vec![VISIBLE, 0]),
                        ),
                        "/win/2" => (
                            Some("Docs - Google Chrome (Beta)".into()),
                            Some(vec![VISIBLE, 0]),
                        ),
                        "/win/3" => (Some("Docs - Google Chrome".into()), Some(vec![VISIBLE, 0])),
                        _ => (None, None),
                    }
                }
            },
        )
        .await
        .unwrap()
        .expect("should resolve exact title match");
        assert_eq!(wpath, "/win/3");
        assert_eq!(wtitle.as_deref(), Some("Docs - Google Chrome"));
        assert_eq!(wid, Some(22));
        assert_eq!(
            state_calls.load(Ordering::SeqCst),
            0,
            "unfocused win_hint should not query GetState"
        );

        // 2. Prefix match beats substring match, and substring beats windows[0] / ACTIVE sibling.
        let hint_partial = make_hint(23, "Settings", true);
        let (_, wpath, _, _, _) = find_atspi_target_with(
            None,
            Some(&hint_partial),
            Duration::from_secs(1),
            Duration::from_secs(1),
            || async { Some(vec![("bus.chrome".into(), "/app/chrome".into())]) },
            |_, _| async { Some("Google Chrome".into()) },
            |_| async { Some(2001) },
            |bus, _| async move {
                Some(vec![
                    (bus.clone(), "/win/0".into()),
                    (bus.clone(), "/win/1".into()),
                    (bus, "/win/2".into()),
                ])
            },
            |_, path, _| async move {
                match path.as_str() {
                    "/win/0" => (Some("Home".into()), Some(vec![ACTIVE, 0])),
                    "/win/1" => (
                        Some("User Settings - Chrome".into()),
                        Some(vec![VISIBLE, 0]),
                    ),
                    "/win/2" => (Some("Settings - Chrome".into()), Some(vec![VISIBLE, 0])),
                    _ => (None, None),
                }
            },
        )
        .await
        .unwrap()
        .expect("should resolve prefix match over substring and active non-match");
        assert_eq!(wpath, "/win/2");

        let hint_sub = make_hint(24, "Release Notes", true);
        let (_, wpath, _, _, _) = find_atspi_target_with(
            None,
            Some(&hint_sub),
            Duration::from_secs(1),
            Duration::from_secs(1),
            || async { Some(vec![("bus.chrome".into(), "/app/chrome".into())]) },
            |_, _| async { Some("Google Chrome".into()) },
            |_| async { Some(2001) },
            |bus, _| async move {
                Some(vec![
                    (bus.clone(), "/win/0".into()),
                    (bus.clone(), "/win/1".into()),
                    (bus, "/win/2".into()),
                ])
            },
            |_, path, _| async move {
                match path.as_str() {
                    "/win/0" => (Some("   ".into()), Some(vec![ACTIVE, 0])),
                    "/win/1" => (Some("Home".into()), Some(vec![VISIBLE, 0])),
                    "/win/2" => (
                        Some("v2.0 Release Notes - Docs".into()),
                        Some(vec![VISIBLE, 0]),
                    ),
                    _ => (None, None),
                }
            },
        )
        .await
        .unwrap()
        .expect("should resolve substring match over whitespace/non-matching active window");
        assert_eq!(wpath, "/win/2");

        // Bidirectional prefix: shorter AT-SPI2 title that prefixes win_hint.title beats a
        // generic suffix substring of win_hint.title.
        let hint_long = make_hint(240, "README.md - Google Chrome", false);
        let (_, wpath, _, _, _) =
            find_atspi_target_with(
                None,
                Some(&hint_long),
                Duration::from_secs(1),
                Duration::from_secs(1),
                || async { Some(vec![("bus.chrome".into(), "/app/chrome".into())]) },
                |_, _| async { Some("Google Chrome".into()) },
                |_| async { Some(2001) },
                |bus, _| async move {
                    Some(vec![(bus.clone(), "/win/0".into()), (bus, "/win/1".into())])
                },
                |_, path, _| async move {
                    match path.as_str() {
                        "/win/0" => (Some("Google Chrome".into()), Some(vec![VISIBLE, 0])),
                        "/win/1" => (Some("README.md".into()), Some(vec![VISIBLE, 0])),
                        _ => (None, None),
                    }
                },
            )
            .await
            .unwrap()
            .expect("prefix of win_hint.title should beat suffix substring");
        assert_eq!(wpath, "/win/1");

        // 3. Ambiguous duplicate titles break tie via ATSPI_STATE_ACTIVE when win_hint is focused.
        let hint_dup = make_hint(25, "New Tab - Google Chrome", true);
        let (_, wpath, _, _, _) =
            find_atspi_target_with(
                None,
                Some(&hint_dup),
                Duration::from_secs(1),
                Duration::from_secs(1),
                || async { Some(vec![("bus.chrome".into(), "/app/chrome".into())]) },
                |_, _| async { Some("Google Chrome".into()) },
                |_| async { Some(2001) },
                |bus, _| async move {
                    Some(vec![(bus.clone(), "/win/0".into()), (bus, "/win/1".into())])
                },
                |_, path, include_state| async move {
                    assert!(
                        include_state,
                        "focused multi-window lookup must query GetState"
                    );
                    match path.as_str() {
                        "/win/0" => (
                            Some("New Tab - Google Chrome".into()),
                            Some(vec![VISIBLE, 0]),
                        ),
                        "/win/1" => (
                            Some("New Tab - Google Chrome".into()),
                            Some(vec![ACTIVE | VISIBLE, 0]),
                        ),
                        _ => (None, None),
                    }
                },
            )
            .await
            .unwrap()
            .expect("should break ambiguous title tie with ACTIVE");
        assert_eq!(wpath, "/win/1");

        // 4. ATSPI_STATE_ACTIVE wins when win_hint is absent or has empty/unavailable title.
        for hint in [None, Some(make_hint(26, "   ", true))] {
            let (_, wpath, _, wtitle, _) = find_atspi_target_with(
                Some("Google Chrome"),
                hint.as_ref(),
                Duration::from_secs(1),
                Duration::from_secs(1),
                || async { Some(vec![("bus.chrome".into(), "/app/chrome".into())]) },
                |_, _| async { Some("Google Chrome".into()) },
                |_| async { Some(2001) },
                |bus, _| async move {
                    Some(vec![(bus.clone(), "/win/0".into()), (bus, "/win/1".into())])
                },
                |_, path, include_state| async move {
                    assert!(include_state);
                    match path.as_str() {
                        "/win/0" => (Some("Background".into()), Some(vec![VISIBLE, 0])),
                        "/win/1" => (Some("Foreground".into()), Some(vec![ACTIVE, 0])),
                        _ => (None, None),
                    }
                },
            )
            .await
            .unwrap()
            .expect("should select ACTIVE window");
            assert_eq!(wpath, "/win/1");
            assert_eq!(wtitle.as_deref(), Some("Foreground"));
        }

        // 5. Deterministic fallback to windows[0] when titles do not match and either no window
        //    is ACTIVE or win_hint explicitly targets an unfocused window.
        let (_, wpath, _, _, _) =
            find_atspi_target_with(
                Some("Google Chrome"),
                None,
                Duration::from_secs(1),
                Duration::from_secs(1),
                || async { Some(vec![("bus.chrome".into(), "/app/chrome".into())]) },
                |_, _| async { Some("Google Chrome".into()) },
                |_| async { Some(2001) },
                |bus, _| async move {
                    Some(vec![(bus.clone(), "/win/0".into()), (bus, "/win/1".into())])
                },
                |_, path, _| async move {
                    match path.as_str() {
                        "/win/0" => (Some("First".into()), Some(vec![VISIBLE, 0])),
                        "/win/1" => (Some("Second".into()), Some(vec![VISIBLE, 0])),
                        _ => (None, None),
                    }
                },
            )
            .await
            .unwrap()
            .expect("should fall back to first window");
        assert_eq!(wpath, "/win/0");

        let unfocused_no_match = make_hint(27, "Other", false);
        let (_, wpath, _, _, _) =
            find_atspi_target_with(
                None,
                Some(&unfocused_no_match),
                Duration::from_secs(1),
                Duration::from_secs(1),
                || async { Some(vec![("bus.chrome".into(), "/app/chrome".into())]) },
                |_, _| async { Some("Google Chrome".into()) },
                |_| async { Some(2001) },
                |bus, _| async move {
                    Some(vec![(bus.clone(), "/win/0".into()), (bus, "/win/1".into())])
                },
                |_, path, include_state| async move {
                    assert!(!include_state);
                    match path.as_str() {
                        "/win/0" => (Some("First".into()), Some(vec![VISIBLE, 0])),
                        "/win/1" => (Some("Second".into()), Some(vec![ACTIVE, 0])),
                        _ => (None, None),
                    }
                },
            )
            .await
            .unwrap()
            .expect("unfocused miss should deterministically fall back to windows[0]");
        assert_eq!(wpath, "/win/0");

        // 6. Single-window and zero-window fast paths avoid extra per-window D-Bus calls.
        let single_probes = Arc::new(AtomicUsize::new(0));
        let single_probes_clone = Arc::clone(&single_probes);
        let hint_single = make_hint(28, "Only Window", true);
        let (_, wpath, _, wtitle, _) = find_atspi_target_with(
            None,
            Some(&hint_single),
            Duration::from_secs(1),
            Duration::from_secs(1),
            || async { Some(vec![("bus.chrome".into(), "/app/chrome".into())]) },
            |_, _| async { Some("Google Chrome".into()) },
            |_| async { Some(2001) },
            |bus, _| async move { Some(vec![(bus, "/win/only".into())]) },
            |_, _, include_state| {
                let count = Arc::clone(&single_probes_clone);
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    assert!(
                        !include_state,
                        "single-window fast path must not request GetState"
                    );
                    (Some("Only Window".into()), None)
                }
            },
        )
        .await
        .unwrap()
        .expect("single window fast path");
        assert_eq!(wpath, "/win/only");
        assert_eq!(wtitle.as_deref(), Some("Only Window"));
        assert_eq!(single_probes.load(Ordering::SeqCst), 1);

        let zero_probes = Arc::new(AtomicUsize::new(0));
        let zero_probes_clone = Arc::clone(&zero_probes);
        let (bus, path, _, wtitle, wid) = find_atspi_target_with(
            None,
            Some(&hint_single),
            Duration::from_secs(1),
            Duration::from_secs(1),
            || async { Some(vec![("bus.chrome".into(), "/app/chrome".into())]) },
            |_, _| async { Some("Google Chrome".into()) },
            |_| async { Some(2001) },
            |_, _| async { Some(Vec::new()) },
            |_, _, _| {
                let count = Arc::clone(&zero_probes_clone);
                async move {
                    count.fetch_add(1, Ordering::SeqCst);
                    (None, None)
                }
            },
        )
        .await
        .unwrap()
        .expect("zero-window fallback returns app root");
        assert_eq!(bus, "bus.chrome");
        assert_eq!(path, "/app/chrome");
        assert_eq!(wtitle, None);
        assert_eq!(wid, Some(28));
        assert_eq!(zero_probes.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn find_atspi_target_with_prefers_matching_pid_among_same_name_apps() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        // Two concurrent isolated workers both run Chromium (same AT-SPI2 app name) with
        // distinct Unix PIDs; Worker A (pid 1001) appears first in the AT-SPI2 registry.
        let worker_b_hint = make_window(77, "Chromium", 2002);
        let (bus, path, app, wtitle, wid) = find_atspi_target_with(
            Some("Chromium"),
            Some(&worker_b_hint),
            Duration::from_secs(1),
            Duration::from_secs(1),
            || async {
                Some(vec![
                    ("bus.worker1".into(), "/app/1".into()),
                    ("bus.worker2".into(), "/app/2".into()),
                ])
            },
            |_, _| async { Some("Chromium".into()) },
            |bus| async move {
                match bus.as_str() {
                    "bus.worker1" => Some(1001),
                    "bus.worker2" => Some(2002),
                    _ => None,
                }
            },
            |bus, _| async move { Some(vec![(bus, "/win/0".into())]) },
            |bus, _, _| async move { (Some(format!("Window on {bus}")), None) },
        )
        .await
        .unwrap()
        .expect("must select worker 2 by matching PID");
        assert_eq!(bus, "bus.worker2");
        assert_eq!(path, "/win/0");
        assert_eq!(app.pid, Some(2002));
        assert_eq!(wtitle.as_deref(), Some("Window on bus.worker2"));
        assert_eq!(wid, Some(77));

        // Same isolation when `app_filter` is None (focused/window-hinted snapshot/read_text).
        let (bus, _, _, _, _) = find_atspi_target_with(
            None,
            Some(&worker_b_hint),
            Duration::from_secs(1),
            Duration::from_secs(1),
            || async {
                Some(vec![
                    ("bus.worker1".into(), "/app/1".into()),
                    ("bus.worker2".into(), "/app/2".into()),
                ])
            },
            |_, _| async { Some("Chromium".into()) },
            |bus| async move {
                match bus.as_str() {
                    "bus.worker1" => Some(1001),
                    "bus.worker2" => Some(2002),
                    _ => None,
                }
            },
            |bus, _| async move { Some(vec![(bus, "/win/0".into())]) },
            |_, _, _| async { (Some("Tab".into()), None) },
        )
        .await
        .unwrap()
        .expect("window-hinted lookup must select worker 2 by PID");
        assert_eq!(bus, "bus.worker2");

        // PID match also wins when AT-SPI2 app name differs from Hyprland class (e.g. Electron).
        let code_hint = make_window(88, "code", 3003);
        let (bus, _, _, _, _) = find_atspi_target_with(
            None,
            Some(&code_hint),
            Duration::from_secs(1),
            Duration::from_secs(1),
            || async {
                Some(vec![
                    ("bus.other".into(), "/app/1".into()),
                    ("bus.code".into(), "/app/2".into()),
                ])
            },
            |_, _| async { Some("Electron".into()) },
            |bus| async move {
                match bus.as_str() {
                    "bus.other" => Some(1111),
                    "bus.code" => Some(3003),
                    _ => None,
                }
            },
            |bus, _| async move { Some(vec![(bus, "/win/0".into())]) },
            |_, _, _| async { (Some("Editor".into()), None) },
        )
        .await
        .unwrap()
        .expect("PID match should succeed even when AT-SPI2 name differs from class");
        assert_eq!(bus, "bus.code");

        // Graceful fallback to name match when GetConnectionUnixProcessID is unavailable (None).
        let (bus, _, _, _, _) = find_atspi_target_with(
            Some("Chromium"),
            Some(&worker_b_hint),
            Duration::from_secs(1),
            Duration::from_secs(1),
            || async { Some(vec![("bus.only".into(), "/app/1".into())]) },
            |_, _| async { Some("Chromium".into()) },
            |_| async { None },
            |bus, _| async move { Some(vec![(bus, "/win/0".into())]) },
            |_, _, _| async { (Some("Tab".into()), None) },
        )
        .await
        .unwrap()
        .expect("should fall back to name match when PID lookup returns None");
        assert_eq!(bus, "bus.only");

        // No PID lookups are issued when win_hint is None.
        let pid_calls = Arc::new(AtomicUsize::new(0));
        let pid_calls_clone = Arc::clone(&pid_calls);
        let (bus, _, _, _, _) = find_atspi_target_with(
            Some("Chromium"),
            None,
            Duration::from_secs(1),
            Duration::from_secs(1),
            || async { Some(vec![("bus.only".into(), "/app/1".into())]) },
            |_, _| async { Some("Chromium".into()) },
            |_| {
                let c = Arc::clone(&pid_calls_clone);
                async move {
                    c.fetch_add(1, Ordering::SeqCst);
                    Some(1001)
                }
            },
            |bus, _| async move { Some(vec![(bus, "/win/0".into())]) },
            |_, _, _| async { (Some("Tab".into()), None) },
        )
        .await
        .unwrap()
        .expect("name lookup without win_hint should resolve");
        assert_eq!(bus, "bus.only");
        assert_eq!(pid_calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn atspi_semantic_actions_return_timeout_error_on_stalled_futures() {
        let short = Duration::from_millis(30);

        // do_action_with timeout & success
        let started = Instant::now();
        let err = do_action_with(short, std::future::pending::<Result<bool, RpcError>>)
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            do_action_with(Duration::from_secs(1), || async { Ok(true) })
                .await
                .unwrap()
        );

        // set_editable_text_with timeout & success
        let started = Instant::now();
        let err = set_editable_text_with(short, std::future::pending::<Result<bool, RpcError>>)
            .await
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            set_editable_text_with(Duration::from_secs(1), || async { Ok(true) })
                .await
                .unwrap()
        );

        // read_atspi_text_with timeout & success
        let started = Instant::now();
        let err = read_atspi_text_with(
            short,
            std::future::pending::<Result<ReadTextResult, RpcError>>,
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));
        let res = read_atspi_text_with(Duration::from_secs(1), || async {
            Ok(ReadTextResult {
                text: "hello".into(),
                source: "atspi:text".into(),
            })
        })
        .await
        .unwrap();
        assert_eq!(res.text, "hello");
    }

    #[tokio::test]
    async fn set_editable_text_with_mode_handles_replace_append_missing_text_and_errors() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let short = Duration::from_millis(30);
        let ok_timeout = Duration::from_secs(1);

        // 1. replace=true skips Text.GetText completely and writes verbatim text.
        let mut written = None;
        let ok = set_editable_text_with_mode(
            ok_timeout,
            "fresh\nvalue 🚀",
            true,
            || async { unreachable!("replace=true must not read Text.GetText") },
            |contents| {
                written = Some(contents);
                async { Ok(true) }
            },
        )
        .await
        .unwrap();
        assert!(ok);
        assert_eq!(written.as_deref(), Some("fresh\nvalue 🚀"));

        // 2. replace=false reads Text.GetText and appends verbatim (including Unicode/multiline).
        let mut written = None;
        let ok = set_editable_text_with_mode(
            ok_timeout,
            " world\n🌍",
            false,
            || async { Ok(Some("hello".to_string())) },
            |contents| {
                written = Some(contents);
                async { Ok(true) }
            },
        )
        .await
        .unwrap();
        assert!(ok);
        assert_eq!(written.as_deref(), Some("hello world\n🌍"));

        // 3. replace=false on an empty field writes the new text directly.
        let mut written = None;
        let ok = set_editable_text_with_mode(
            ok_timeout,
            "first",
            false,
            || async { Ok(Some(String::new())) },
            |contents| {
                written = Some(contents);
                async { Ok(true) }
            },
        )
        .await
        .unwrap();
        assert!(ok);
        assert_eq!(written.as_deref(), Some("first"));

        // 4. replace=false when Text.GetText is unavailable (None) returns Ok(false) without
        //    calling SetTextContents so existing field contents are never silently overwritten.
        let write_called = Arc::new(AtomicBool::new(false));
        let write_called_clone = Arc::clone(&write_called);
        let ok = set_editable_text_with_mode(
            ok_timeout,
            "suffix",
            false,
            || async { Ok(None) },
            |_contents| async move {
                write_called_clone.store(true, Ordering::SeqCst);
                Ok(true)
            },
        )
        .await
        .unwrap();
        assert!(!ok);
        assert!(
            !write_called.load(Ordering::SeqCst),
            "unavailable Text.GetText must never overwrite existing field contents"
        );

        // 5. Stalled Text.GetText returns ErrorCode::Timeout promptly with Next hint and skips write.
        let write_called = Arc::new(AtomicBool::new(false));
        let write_called_clone = Arc::clone(&write_called);
        let started = Instant::now();
        let err = set_editable_text_with_mode(
            short,
            "suffix",
            false,
            std::future::pending::<Result<Option<String>, RpcError>>,
            |_contents| async move {
                write_called_clone.store(true, Ordering::SeqCst);
                Ok(true)
            },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            !write_called.load(Ordering::SeqCst),
            "timed-out Text.GetText must not invoke SetTextContents"
        );

        // 6. Stalled SetTextContents during append returns ErrorCode::Timeout promptly with Next hint.
        let started = Instant::now();
        let err = set_editable_text_with_mode(
            short,
            "suffix",
            false,
            || async { Ok(Some("prefix ".to_string())) },
            |contents| {
                assert_eq!(contents, "prefix suffix");
                std::future::pending::<Result<bool, RpcError>>()
            },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));

        // 7. StoppedByUser and Timeout errors from Text.GetText propagate without writing, and
        //    from SetTextContents propagate directly.
        for code in [ErrorCode::Timeout, ErrorCode::StoppedByUser] {
            let err = set_editable_text_with_mode(
                ok_timeout,
                "suffix",
                false,
                || async move { Err(RpcError::new(code, "read failed")) },
                |_| async { unreachable!("read error must not invoke SetTextContents") },
            )
            .await
            .unwrap_err();
            assert_eq!(err.code, code);

            let err = set_editable_text_with_mode(
                ok_timeout,
                "suffix",
                false,
                || async { Ok(Some("pre".to_string())) },
                |_| async move { Err(RpcError::new(code, "write failed")) },
            )
            .await
            .unwrap_err();
            assert_eq!(err.code, code);
        }

        // 8. Empty AT-SPI bus/path returns Ok(false) offline for both replace=true and replace=false.
        let mut fallback_entry = test_live_ref_entry(None, None);
        fallback_entry.bus_name.clear();
        assert!(!set_editable_text(&fallback_entry, "abc", true).unwrap());
        assert!(!set_editable_text(&fallback_entry, "abc", false).unwrap());
    }

    #[tokio::test]
    async fn find_menu_child_with_returns_timeout_on_stalled_children_or_name() {
        let short = Duration::from_millis(30);

        // 1. Stalled fetch_children returns ErrorCode::Timeout promptly with Next hint.
        let started = Instant::now();
        let err = find_menu_child_with(
            "Editor",
            ("bus".into(), "/root".into()),
            "Save",
            4,
            64,
            short,
            |_bus, _path| std::future::pending::<Vec<(String, String)>>(),
            |_bus, _path| async { Some("Save".to_string()) },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));

        // 2. Stalled fetch_name returns ErrorCode::Timeout promptly with Next hint.
        let started = Instant::now();
        let err = find_menu_child_with(
            "Editor",
            ("bus".into(), "/root".into()),
            "Save",
            4,
            64,
            short,
            |_bus, path| async move {
                if path == "/root" {
                    vec![("bus".to_string(), "/item".to_string())]
                } else {
                    Vec::new()
                }
            },
            |_bus, _path| std::future::pending::<Option<String>>(),
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn invoke_menu_node_with_returns_timeout_on_stalled_states_or_action() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;
        let path = vec!["File".to_string(), "Save".to_string()];
        let short = Duration::from_millis(30);

        // 1. Stalled GetState returns ErrorCode::Timeout promptly and never invokes DoAction.
        let called = Arc::new(AtomicBool::new(false));
        let called_clone = Arc::clone(&called);
        let started = Instant::now();
        let err = invoke_menu_node_with(
            "Editor",
            &path,
            short,
            std::future::pending::<Option<Vec<u32>>>,
            || async move {
                called_clone.store(true, Ordering::SeqCst);
                Ok(true)
            },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            !called.load(Ordering::SeqCst),
            "timed-out GetState must not proceed to DoAction"
        );

        // 2. Stalled DoAction returns ErrorCode::Timeout promptly with Next hint.
        let started = Instant::now();
        let err = invoke_menu_node_with(
            "Editor",
            &path,
            short,
            || async { Some(vec![ENABLED | SENSITIVE, 0]) },
            std::future::pending::<Result<bool, RpcError>>,
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[test]
    fn match_atspi_app_name_normalizes_hyphens_underscores_and_spaces() {
        assert_eq!(
            match_atspi_app_name("Google Chrome", "google-chrome"),
            Some(AppMatchRank::Exact)
        );
        assert_eq!(
            match_atspi_app_name("google-chrome", "Google Chrome"),
            Some(AppMatchRank::Exact)
        );
        assert_eq!(
            match_atspi_app_name("Visual Studio Code", "visual_studio_code"),
            Some(AppMatchRank::Exact)
        );
        assert_eq!(match_atspi_app_name("Firefox", "google-chrome"), None);
    }

    fn make_atspi_node_and_ref(
        ref_id: &str,
        role: &str,
        title: &str,
        bounds: Option<Rect>,
        actions: Vec<ElementAction>,
        children: Vec<UiNode>,
        refs: &mut HashMap<String, AtSpiRefEntry>,
    ) -> UiNode {
        refs.insert(
            ref_id.to_string(),
            AtSpiRefEntry {
                ref_id: ref_id.to_string(),
                bus_name: ":1.42".into(),
                object_path: format!("/org/a11y/atspi/accessible/{ref_id}"),
                app: test_app_info("google-chrome"),
                window_id: Some(77),
                bounds,
                actions: actions.clone(),
                is_password: false,
                wayland_transform: None,
            },
        );
        UiNode {
            ref_id: ref_id.to_string(),
            role: role.to_string(),
            subrole: None,
            title: Some(title.to_string()),
            label: None,
            value: None,
            bounds,
            enabled: true,
            focused: false,
            selected: false,
            actions,
            children,
        }
    }

    #[test]
    fn wayland_atspi_normalizes_window_local_bounds_and_aligns_som_annotations() {
        let win_bounds = Rect {
            x: 12.0,
            y: 38.0,
            width: 200.0,
            height: 140.0,
        };
        let mut refs = HashMap::new();
        let back_btn = make_atspi_node_and_ref(
            "@e2",
            "button",
            "Back",
            Some(Rect {
                x: 10.0,
                y: 42.0,
                width: 30.0,
                height: 28.0,
            }),
            vec![ElementAction::Press],
            Vec::new(),
            &mut refs,
        );
        let addr_bar = make_atspi_node_and_ref(
            "@e3",
            "textfield",
            "Address and search bar",
            Some(Rect {
                x: 50.0,
                y: 42.0,
                width: 120.0,
                height: 28.0,
            }),
            vec![ElementAction::SetValue],
            Vec::new(),
            &mut refs,
        );
        let mut root = make_atspi_node_and_ref(
            "@e1",
            "window",
            "Example - Google Chrome",
            Some(Rect {
                x: 0.0,
                y: 0.0,
                width: 200.0,
                height: 140.0,
            }),
            Vec::new(),
            vec![back_btn, addr_bar],
            &mut refs,
        );

        let transform = normalize_wayland_atspi_bounds(
            &mut root,
            &mut refs,
            Some(win_bounds),
            Some(1.0),
            true,
            false,
            None,
        );
        assert_eq!(
            transform,
            Some(WaylandAtSpiTransform::window_local(12.0, 38.0))
        );
        assert_eq!(root.bounds, Some(win_bounds));
        assert_eq!(
            root.children[0].bounds,
            Some(Rect {
                x: 22.0,
                y: 80.0,
                width: 30.0,
                height: 28.0,
            })
        );
        assert_eq!(
            root.children[1].bounds,
            Some(Rect {
                x: 62.0,
                y: 80.0,
                width: 120.0,
                height: 28.0,
            })
        );
        assert_eq!(refs["@e1"].bounds, Some(win_bounds));
        assert_eq!(refs["@e2"].bounds, root.children[0].bounds);
        assert_eq!(refs["@e3"].bounds, root.children[1].bounds);
        assert_eq!(
            refs["@e2"].wayland_transform,
            Some(WaylandAtSpiTransform::window_local(12.0, 38.0))
        );

        // Pointer-fallback clicks resolve the translated global center (37, 94) instead of (25, 56).
        let store = LinuxRefStore::new();
        store.insert("snap_wayland", refs);
        let resolved = store.resolve("@e2").unwrap();
        let center = resolved.bounds.unwrap().center();
        assert_eq!((center.x, center.y), (37.0, 94.0));

        // Set-of-Marks annotated window screenshot (`display_bounds = win_bounds`) draws the
        // `@e2` outline tightly at window-local pixel (10, 42) rather than shifted by (-12, -38).
        let snap = Snapshot {
            snapshot_id: "snap_wayland".into(),
            app: test_app_info("google-chrome"),
            window_id: Some(77),
            window_title: Some("Example - Google Chrome".into()),
            window_bounds: Some(win_bounds),
            truncated: false,
            total_nodes: 3,
            emitted_nodes: 3,
            elapsed_ms: 1,
            root,
        };
        let boxes = desktop_core::tree::collect_annotate_boxes(&snap, 80);
        assert_eq!(boxes.len(), 2);
        let img_w = 200usize;
        let img_h = 140usize;
        let mut pixels = vec![0u8; img_w * img_h * 4];
        desktop_core::draw_annotations_rgba(
            &mut pixels,
            img_w,
            img_h,
            img_w * 4,
            win_bounds,
            &boxes,
        );
        let back_outline_off = 42 * img_w * 4 + 10 * 4;
        assert_eq!(
            &pixels[back_outline_off..back_outline_off + 4],
            &[255, 68, 58, 255],
            "SoM outline for @e2 must land at exact window-local pixel (10, 42)"
        );
        let shifted_off = 4 * img_w * 4;
        assert_eq!(
            &pixels[shifted_off..shifted_off + 4],
            &[0, 0, 0, 0],
            "stale un-offset position must not be drawn"
        );

        // Full-display annotated screenshot (`display_bounds = [0, 0, 300, 200]`) draws `@e2`
        // at global pixel (22, 80) = (10 + 12, 42 + 38).
        let disp_w = 300usize;
        let disp_h = 200usize;
        let mut disp_pixels = vec![0u8; disp_w * disp_h * 4];
        desktop_core::draw_annotations_rgba(
            &mut disp_pixels,
            disp_w,
            disp_h,
            disp_w * 4,
            Rect {
                x: 0.0,
                y: 0.0,
                width: 300.0,
                height: 200.0,
            },
            &boxes,
        );
        let disp_back_off = 80 * disp_w * 4 + 22 * 4;
        assert_eq!(
            &disp_pixels[disp_back_off..disp_back_off + 4],
            &[255, 68, 58, 255],
            "full-display SoM outline for @e2 must land at global pixel (22, 80)"
        );
    }

    #[test]
    fn wayland_atspi_does_not_double_offset_global_xwayland_or_x11_coords() {
        // 1. XWayland client inside a Wayland session reports global (12, 38) already.
        let win_bounds = Rect {
            x: 12.0,
            y: 38.0,
            width: 800.0,
            height: 600.0,
        };
        let mut refs = HashMap::new();
        let btn = make_atspi_node_and_ref(
            "@e2",
            "button",
            "OK",
            Some(Rect {
                x: 22.0,
                y: 80.0,
                width: 60.0,
                height: 28.0,
            }),
            vec![ElementAction::Press],
            Vec::new(),
            &mut refs,
        );
        let mut root = make_atspi_node_and_ref(
            "@e1",
            "window",
            "XWayland App",
            Some(win_bounds),
            Vec::new(),
            vec![btn],
            &mut refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut root,
                &mut refs,
                Some(win_bounds),
                Some(1.0),
                true,
                false,
                None
            ),
            None
        );
        assert_eq!(root.bounds, Some(win_bounds));
        assert_eq!(
            root.children[0].bounds,
            Some(Rect {
                x: 22.0,
                y: 80.0,
                width: 60.0,
                height: 28.0,
            })
        );
        assert_eq!(refs["@e2"].wayland_transform, None);

        // 2. XWayland window positioned very close to origin at [2, 2] reporting (2, 2) must not
        //    be mistaken for a window-local client.
        let near_origin = Rect {
            x: 2.0,
            y: 2.0,
            width: 500.0,
            height: 400.0,
        };
        let mut refs2 = HashMap::new();
        let mut root2 = make_atspi_node_and_ref(
            "@e1",
            "window",
            "Near-Origin XWayland",
            Some(near_origin),
            Vec::new(),
            Vec::new(),
            &mut refs2,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut root2,
                &mut refs2,
                Some(near_origin),
                Some(1.0),
                true,
                false,
                None
            ),
            None
        );
        assert_eq!(root2.bounds, Some(near_origin));

        // 3. XWayland window with 24px server-side titlebar at (12, 62) must not be offset.
        let mut refs3 = HashMap::new();
        let mut root3 = make_atspi_node_and_ref(
            "@e1",
            "window",
            "Decorated XWayland",
            Some(Rect {
                x: 12.0,
                y: 62.0,
                width: 800.0,
                height: 576.0,
            }),
            Vec::new(),
            Vec::new(),
            &mut refs3,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut root3,
                &mut refs3,
                Some(win_bounds),
                Some(1.0),
                true,
                false,
                None
            ),
            None
        );

        // 4. Non-Wayland (X11 / Xvfb) session never offsets even if root reports (0, 0).
        let mut refs4 = HashMap::new();
        let mut root4 = make_atspi_node_and_ref(
            "@e1",
            "window",
            "X11 App",
            Some(Rect {
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            }),
            Vec::new(),
            Vec::new(),
            &mut refs4,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut root4,
                &mut refs4,
                Some(win_bounds),
                Some(2.0),
                false,
                false,
                None
            ),
            None
        );
        assert_eq!(
            root4.bounds,
            Some(Rect {
                x: 0.0,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            })
        );
    }

    #[test]
    fn wayland_atspi_handles_edge_origins_wrappers_descendant_fallback_and_subtrees() {
        // 1. Left-edge window below Waybar ([0, 38]) and negative-origin left monitor ([-1920, 38]).
        for win_bounds in [
            Rect {
                x: 0.0,
                y: 38.0,
                width: 1920.0,
                height: 1042.0,
            },
            Rect {
                x: -1920.0,
                y: 38.0,
                width: 1920.0,
                height: 1042.0,
            },
            Rect {
                x: 2.0,
                y: 2.0,
                width: 600.0,
                height: 400.0,
            },
        ] {
            let mut refs = HashMap::new();
            let child = make_atspi_node_and_ref(
                "@e2",
                "button",
                "Reload",
                Some(Rect {
                    x: 15.0,
                    y: 40.0,
                    width: 24.0,
                    height: 24.0,
                }),
                vec![ElementAction::Press],
                Vec::new(),
                &mut refs,
            );
            let mut root = make_atspi_node_and_ref(
                "@e1",
                "window",
                "Chrome",
                Some(Rect {
                    x: 0.0,
                    y: 0.0,
                    width: win_bounds.width,
                    height: win_bounds.height,
                }),
                Vec::new(),
                vec![child],
                &mut refs,
            );
            assert_eq!(
                normalize_wayland_atspi_bounds(
                    &mut root,
                    &mut refs,
                    Some(win_bounds),
                    Some(1.0),
                    true,
                    false,
                    None
                ),
                Some(WaylandAtSpiTransform::window_local(
                    win_bounds.x,
                    win_bounds.y
                ))
            );
            assert_eq!(
                root.children[0].bounds,
                Some(Rect {
                    x: 15.0 + win_bounds.x,
                    y: 40.0 + win_bounds.y,
                    width: 24.0,
                    height: 24.0,
                })
            );
        }

        // 2. Application root without bounds wrapping a (0, 0) window child.
        let win_bounds = Rect {
            x: 12.0,
            y: 38.0,
            width: 1200.0,
            height: 800.0,
        };
        let mut app_refs = HashMap::new();
        let win_child = make_atspi_node_and_ref(
            "@e2",
            "window",
            "Electron",
            Some(Rect {
                x: 0.0,
                y: 0.0,
                width: 1200.0,
                height: 800.0,
            }),
            Vec::new(),
            Vec::new(),
            &mut app_refs,
        );
        let mut app_root = make_atspi_node_and_ref(
            "@e1",
            "application",
            "Electron",
            None,
            Vec::new(),
            vec![win_child],
            &mut app_refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut app_root,
                &mut app_refs,
                Some(win_bounds),
                Some(1.0),
                true,
                false,
                None
            ),
            Some(WaylandAtSpiTransform::window_local(12.0, 38.0))
        );
        assert_eq!(app_root.children[0].bounds, Some(win_bounds));

        // 3. Root with bounds=None: Wayland window-local descendants translate, XWayland globals do not.
        let mut local_refs = HashMap::new();
        let tab = make_atspi_node_and_ref(
            "@e2",
            "tab",
            "Tab 1",
            Some(Rect {
                x: 8.0,
                y: 4.0,
                width: 180.0,
                height: 30.0,
            }),
            vec![ElementAction::Press],
            Vec::new(),
            &mut local_refs,
        );
        let mut local_root = make_atspi_node_and_ref(
            "@e1",
            "window",
            "Unbounded Frame",
            None,
            Vec::new(),
            vec![tab],
            &mut local_refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut local_root,
                &mut local_refs,
                Some(win_bounds),
                Some(1.0),
                true,
                false,
                None
            ),
            Some(WaylandAtSpiTransform::window_local(12.0, 38.0))
        );
        assert_eq!(
            local_root.children[0].bounds,
            Some(Rect {
                x: 20.0,
                y: 42.0,
                width: 180.0,
                height: 30.0,
            })
        );

        let mut global_refs = HashMap::new();
        let global_btn = make_atspi_node_and_ref(
            "@e2",
            "button",
            "Bottom Action",
            Some(Rect {
                x: 1100.0,
                y: 800.0,
                width: 100.0,
                height: 30.0,
            }),
            vec![ElementAction::Press],
            Vec::new(),
            &mut global_refs,
        );
        let mut global_root = make_atspi_node_and_ref(
            "@e1",
            "window",
            "Unbounded XWayland Frame",
            None,
            Vec::new(),
            vec![global_btn],
            &mut global_refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut global_root,
                &mut global_refs,
                Some(win_bounds),
                Some(1.0),
                true,
                false,
                None
            ),
            None
        );

        // 4. Subtree (`root_ref`) inherits window-local mode and picks up moved window origin;
        //    XWayland subtree (inherited = None) never shifts interior controls.
        let moved_win = Rect {
            x: 240.0,
            y: 48.0,
            width: 1200.0,
            height: 800.0,
        };
        let mut sub_refs = HashMap::new();
        let mut sub_root = make_atspi_node_and_ref(
            "@e10",
            "toolbar",
            "Navigation",
            Some(Rect {
                x: 10.0,
                y: 42.0,
                width: 800.0,
                height: 32.0,
            }),
            Vec::new(),
            Vec::new(),
            &mut sub_refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut sub_root,
                &mut sub_refs,
                Some(moved_win),
                Some(1.0),
                true,
                true,
                Some(WaylandAtSpiTransform::window_local(12.0, 38.0)),
            ),
            Some(WaylandAtSpiTransform::window_local(240.0, 48.0))
        );
        assert_eq!(
            sub_root.bounds,
            Some(Rect {
                x: 250.0,
                y: 90.0,
                width: 800.0,
                height: 32.0,
            })
        );
        assert_eq!(
            sub_refs["@e10"].wayland_transform,
            Some(WaylandAtSpiTransform::window_local(240.0, 48.0))
        );

        let mut xw_sub_refs = HashMap::new();
        let mut xw_sub_root = make_atspi_node_and_ref(
            "@e10",
            "toolbar",
            "XWayland Toolbar",
            Some(Rect {
                x: 12.0,
                y: 80.0,
                width: 800.0,
                height: 32.0,
            }),
            Vec::new(),
            Vec::new(),
            &mut xw_sub_refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut xw_sub_root,
                &mut xw_sub_refs,
                Some(win_bounds),
                Some(1.0),
                true,
                true,
                None,
            ),
            None
        );
        assert_eq!(
            xw_sub_root.bounds,
            Some(Rect {
                x: 12.0,
                y: 80.0,
                width: 800.0,
                height: 32.0,
            })
        );
    }

    #[test]
    fn wayland_atspi_scales_hidpi_physical_bounds_to_logical_and_preserves_logical_clients() {
        // 1. 2x HiDPI Wayland Chrome window at logical (12, 38, 1416, 850) reporting raw physical
        //    AT-SPI2 extents (0, 0, 2832, 1700): divides by 2.0 then adds logical origin (12, 38).
        let win_bounds = Rect {
            x: 12.0,
            y: 38.0,
            width: 1416.0,
            height: 850.0,
        };
        let mut refs = HashMap::new();
        let btn = make_atspi_node_and_ref(
            "@e2",
            "button",
            "Submit",
            Some(Rect {
                x: 200.0,
                y: 100.0,
                width: 160.0,
                height: 60.0,
            }),
            vec![ElementAction::Press],
            Vec::new(),
            &mut refs,
        );
        let mut root = make_atspi_node_and_ref(
            "@e1",
            "window",
            "Chrome",
            Some(Rect {
                x: 0.0,
                y: 0.0,
                width: 2832.0,
                height: 1700.0,
            }),
            Vec::new(),
            vec![btn],
            &mut refs,
        );

        let expected_transform = WaylandAtSpiTransform {
            scale: 2.0,
            offset: (12.0, 38.0),
            window_local: true,
        };
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut root,
                &mut refs,
                Some(win_bounds),
                Some(2.0),
                true,
                false,
                None,
            ),
            Some(expected_transform)
        );
        assert_eq!(root.bounds, Some(win_bounds));
        assert_eq!(
            root.children[0].bounds,
            Some(Rect {
                x: 112.0,
                y: 88.0,
                width: 80.0,
                height: 30.0,
            })
        );
        assert_eq!(refs["@e2"].bounds, root.children[0].bounds);
        assert_eq!(refs["@e2"].wayland_transform, Some(expected_transform));

        // 2. Fullscreen 2x HiDPI Chrome at logical (0, 0, 1440, 900) still scales even when
        //    window origin is (0, 0).
        let fs_win = Rect {
            x: 0.0,
            y: 0.0,
            width: 1440.0,
            height: 900.0,
        };
        let mut fs_refs = HashMap::new();
        let fs_btn = make_atspi_node_and_ref(
            "@e2",
            "button",
            "OK",
            Some(Rect {
                x: 600.0,
                y: 400.0,
                width: 200.0,
                height: 80.0,
            }),
            vec![ElementAction::Press],
            Vec::new(),
            &mut fs_refs,
        );
        let mut fs_root = make_atspi_node_and_ref(
            "@e1",
            "window",
            "Fullscreen Chrome",
            Some(Rect {
                x: 0.0,
                y: 0.0,
                width: 2880.0,
                height: 1800.0,
            }),
            Vec::new(),
            vec![fs_btn],
            &mut fs_refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut fs_root,
                &mut fs_refs,
                Some(fs_win),
                Some(2.0),
                true,
                false,
                None,
            ),
            Some(WaylandAtSpiTransform {
                scale: 2.0,
                offset: (0.0, 0.0),
                window_local: false,
            })
        );
        assert_eq!(
            fs_root.children[0].bounds,
            Some(Rect {
                x: 300.0,
                y: 200.0,
                width: 100.0,
                height: 40.0,
            })
        );

        // 3. Fractional HiDPI (1.5x) scales physical bounds cleanly.
        let frac_win = Rect {
            x: 0.0,
            y: 30.0,
            width: 1280.0,
            height: 720.0,
        };
        let mut frac_refs = HashMap::new();
        let frac_btn = make_atspi_node_and_ref(
            "@e2",
            "button",
            "Go",
            Some(Rect {
                x: 150.0,
                y: 90.0,
                width: 120.0,
                height: 45.0,
            }),
            vec![ElementAction::Press],
            Vec::new(),
            &mut frac_refs,
        );
        let mut frac_root = make_atspi_node_and_ref(
            "@e1",
            "window",
            "Chrome 1.5x",
            Some(Rect {
                x: 0.0,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            }),
            Vec::new(),
            vec![frac_btn],
            &mut frac_refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut frac_root,
                &mut frac_refs,
                Some(frac_win),
                Some(1.5),
                true,
                false,
                None,
            ),
            Some(WaylandAtSpiTransform {
                scale: 1.5,
                offset: (0.0, 30.0),
                window_local: true,
            })
        );
        assert_eq!(
            frac_root.children[0].bounds,
            Some(Rect {
                x: 100.0,
                y: 90.0,
                width: 80.0,
                height: 30.0,
            })
        );

        // 4. Native Wayland client already reporting 1x logical bounds on a 2x monitor (e.g. GTK4/
        //    Firefox) must NOT be halved — only translated by window origin.
        let mut logical_refs = HashMap::new();
        let logical_btn = make_atspi_node_and_ref(
            "@e2",
            "button",
            "Preferences",
            Some(Rect {
                x: 100.0,
                y: 50.0,
                width: 80.0,
                height: 30.0,
            }),
            vec![ElementAction::Press],
            Vec::new(),
            &mut logical_refs,
        );
        let mut logical_root = make_atspi_node_and_ref(
            "@e1",
            "window",
            "GTK4 App",
            Some(Rect {
                x: 0.0,
                y: 0.0,
                width: 1416.0,
                height: 850.0,
            }),
            Vec::new(),
            vec![logical_btn],
            &mut logical_refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut logical_root,
                &mut logical_refs,
                Some(win_bounds),
                Some(2.0),
                true,
                false,
                None,
            ),
            Some(WaylandAtSpiTransform::window_local(12.0, 38.0))
        );
        assert_eq!(
            logical_root.children[0].bounds,
            Some(Rect {
                x: 112.0,
                y: 88.0,
                width: 80.0,
                height: 30.0,
            })
        );

        // 5. Global physical bounds (24, 76, 2832, 1700) scale by 2.0 without double-offsetting.
        let mut gphys_refs = HashMap::new();
        let gphys_btn = make_atspi_node_and_ref(
            "@e2",
            "button",
            "Save",
            Some(Rect {
                x: 224.0,
                y: 176.0,
                width: 160.0,
                height: 60.0,
            }),
            vec![ElementAction::Press],
            Vec::new(),
            &mut gphys_refs,
        );
        let mut gphys_root = make_atspi_node_and_ref(
            "@e1",
            "window",
            "Global Physical App",
            Some(Rect {
                x: 24.0,
                y: 76.0,
                width: 2832.0,
                height: 1700.0,
            }),
            Vec::new(),
            vec![gphys_btn],
            &mut gphys_refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut gphys_root,
                &mut gphys_refs,
                Some(win_bounds),
                Some(2.0),
                true,
                false,
                None,
            ),
            Some(WaylandAtSpiTransform {
                scale: 2.0,
                offset: (0.0, 0.0),
                window_local: false,
            })
        );
        assert_eq!(gphys_root.bounds, Some(win_bounds));
        assert_eq!(
            gphys_root.children[0].bounds,
            Some(Rect {
                x: 112.0,
                y: 88.0,
                width: 80.0,
                height: 30.0,
            })
        );

        // 6. Unbounded root on 2x HiDPI: physical descendants overflowing horizontally scale by 2x,
        //    while a vertically scrolled 1x logical document does NOT falsely scale by 2x.
        let mut unb_phys_refs = HashMap::new();
        let top_tab = make_atspi_node_and_ref(
            "@e2",
            "tab",
            "Tab 1",
            Some(Rect {
                x: 16.0,
                y: 8.0,
                width: 360.0,
                height: 60.0,
            }),
            vec![ElementAction::Press],
            Vec::new(),
            &mut unb_phys_refs,
        );
        let wide_bar = make_atspi_node_and_ref(
            "@e3",
            "textfield",
            "Address",
            Some(Rect {
                x: 100.0,
                y: 84.0,
                width: 2400.0,
                height: 56.0,
            }),
            vec![ElementAction::SetValue],
            Vec::new(),
            &mut unb_phys_refs,
        );
        let mut unb_phys_root = make_atspi_node_and_ref(
            "@e1",
            "window",
            "Unbounded Physical",
            None,
            Vec::new(),
            vec![top_tab, wide_bar],
            &mut unb_phys_refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut unb_phys_root,
                &mut unb_phys_refs,
                Some(win_bounds),
                Some(2.0),
                true,
                false,
                None,
            ),
            Some(WaylandAtSpiTransform {
                scale: 2.0,
                offset: (12.0, 38.0),
                window_local: true,
            })
        );
        assert_eq!(
            unb_phys_root.children[0].bounds,
            Some(Rect {
                x: 20.0,
                y: 42.0,
                width: 180.0,
                height: 30.0,
            })
        );
        assert_eq!(
            unb_phys_root.children[1].bounds,
            Some(Rect {
                x: 62.0,
                y: 80.0,
                width: 1200.0,
                height: 28.0,
            })
        );

        let mut scrolled_refs = HashMap::new();
        let top_item = make_atspi_node_and_ref(
            "@e2",
            "link",
            "Top",
            Some(Rect {
                x: 20.0,
                y: 100.0,
                width: 400.0,
                height: 24.0,
            }),
            vec![ElementAction::Press],
            Vec::new(),
            &mut scrolled_refs,
        );
        let below_fold = make_atspi_node_and_ref(
            "@e3",
            "link",
            "Footer",
            Some(Rect {
                x: 20.0,
                y: 1400.0,
                width: 400.0,
                height: 24.0,
            }),
            vec![ElementAction::Press],
            Vec::new(),
            &mut scrolled_refs,
        );
        let mut scrolled_root = make_atspi_node_and_ref(
            "@e1",
            "window",
            "Scrolled 1x Page",
            None,
            Vec::new(),
            vec![top_item, below_fold],
            &mut scrolled_refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut scrolled_root,
                &mut scrolled_refs,
                Some(win_bounds),
                Some(2.0),
                true,
                false,
                None,
            ),
            None
        );

        // 7. Subtree (`root_ref`) inherits 2x HiDPI transform, updates moved origin, and adapts
        //    if the window moves to a 1x monitor.
        let moved_win = Rect {
            x: 200.0,
            y: 44.0,
            width: 1416.0,
            height: 850.0,
        };
        let mut sub_refs = HashMap::new();
        let mut sub_root = make_atspi_node_and_ref(
            "@e10",
            "toolbar",
            "Navigation",
            Some(Rect {
                x: 200.0,
                y: 100.0,
                width: 160.0,
                height: 60.0,
            }),
            Vec::new(),
            Vec::new(),
            &mut sub_refs,
        );
        assert_eq!(
            normalize_wayland_atspi_bounds(
                &mut sub_root,
                &mut sub_refs,
                Some(moved_win),
                Some(2.0),
                true,
                true,
                Some(expected_transform),
            ),
            Some(WaylandAtSpiTransform {
                scale: 2.0,
                offset: (200.0, 44.0),
                window_local: true,
            })
        );
        assert_eq!(
            sub_root.bounds,
            Some(Rect {
                x: 300.0,
                y: 94.0,
                width: 80.0,
                height: 30.0,
            })
        );
    }

    fn test_live_ref_entry(
        bounds: Option<Rect>,
        wayland_transform: Option<WaylandAtSpiTransform>,
    ) -> AtSpiRefEntry {
        AtSpiRefEntry {
            ref_id: "@e7".into(),
            bus_name: ":1.42".into(),
            object_path: "/org/a11y/atspi/accessible/7".into(),
            app: test_app_info("Editor"),
            window_id: Some(77),
            bounds,
            actions: vec![ElementAction::Press],
            is_password: false,
            wayland_transform,
        }
    }

    #[tokio::test]
    async fn resolve_atspi_entry_with_refreshes_live_bounds_and_applies_wayland_offset() {
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;

        let cached = Rect {
            x: 10.0,
            y: 20.0,
            width: 80.0,
            height: 24.0,
        };
        let moved = Rect {
            x: 150.0,
            y: 260.0,
            width: 90.0,
            height: 30.0,
        };

        // 1. Live non-Wayland node refreshes bounds directly from Component.GetExtents(0).
        let resolved = resolve_atspi_entry_with(
            "@e7",
            test_live_ref_entry(Some(cached), None),
            ATSPI_CALL_TIMEOUT,
            || async { Some(vec![ENABLED | SENSITIVE, 0]) },
            || async { Some(moved) },
        )
        .await
        .unwrap();
        assert_eq!(resolved.ref_id, "@e7");
        assert_eq!(resolved.app.name, "Editor");
        assert_eq!(resolved.window_id, Some(77));
        assert_eq!(resolved.bounds, Some(moved));
        assert_eq!(resolved.actions, vec![ElementAction::Press]);

        // 2. Wayland window-local ref re-applies entry.wayland_transform to live GetExtents(0).
        let wayland_cached = Rect {
            x: 22.0,
            y: 80.0,
            width: 30.0,
            height: 28.0,
        };
        let wayland_live_local = Rect {
            x: 40.0,
            y: 62.0,
            width: 36.0,
            height: 28.0,
        };
        let resolved = resolve_atspi_entry_with(
            "@e7",
            test_live_ref_entry(
                Some(wayland_cached),
                Some(WaylandAtSpiTransform::window_local(12.0, 38.0)),
            ),
            ATSPI_CALL_TIMEOUT,
            || async { Some(vec![ENABLED | SENSITIVE, 0]) },
            || async { Some(wayland_live_local) },
        )
        .await
        .unwrap();
        assert_eq!(
            resolved.bounds,
            Some(Rect {
                x: 52.0,
                y: 100.0,
                width: 36.0,
                height: 28.0,
            })
        );

        // 2b. 2x HiDPI Wayland ref divides live raw physical GetExtents(0) by 2.0 and adds origin.
        let hidpi_transform = WaylandAtSpiTransform {
            scale: 2.0,
            offset: (12.0, 38.0),
            window_local: true,
        };
        let hidpi_live_raw = Rect {
            x: 200.0,
            y: 100.0,
            width: 160.0,
            height: 60.0,
        };
        let resolved = resolve_atspi_entry_with(
            "@e7",
            test_live_ref_entry(Some(wayland_cached), Some(hidpi_transform)),
            ATSPI_CALL_TIMEOUT,
            || async { Some(vec![ENABLED | SENSITIVE, 0]) },
            || async { Some(hidpi_live_raw) },
        )
        .await
        .unwrap();
        assert_eq!(
            resolved.bounds,
            Some(Rect {
                x: 112.0,
                y: 88.0,
                width: 80.0,
                height: 30.0,
            })
        );

        // 3. Live node without Component extents falls back to cached entry.bounds without
        //    double-applying wayland_transform (and empty state bitsets still count as alive).
        let resolved = resolve_atspi_entry_with(
            "@e7",
            test_live_ref_entry(Some(wayland_cached), Some(hidpi_transform)),
            ATSPI_CALL_TIMEOUT,
            || async { Some(Vec::new()) },
            || async { None },
        )
        .await
        .unwrap();
        assert_eq!(resolved.bounds, Some(wayland_cached));

        // 4. Empty or non-finite live extents also fall back cleanly to cached entry.bounds.
        let resolved = resolve_atspi_entry_with(
            "@e7",
            test_live_ref_entry(Some(cached), None),
            ATSPI_CALL_TIMEOUT,
            || async { Some(vec![0, 0]) },
            || async {
                Some(Rect {
                    x: 1.0,
                    y: 2.0,
                    width: 0.0,
                    height: 10.0,
                })
            },
        )
        .await
        .unwrap();
        assert_eq!(resolved.bounds, Some(cached));
    }

    #[tokio::test]
    async fn resolve_atspi_entry_with_returns_stale_ref_for_defunct_or_vanished_objects() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        const DEFUNCT: u32 = 1u32 << ATSPI_STATE_DEFUNCT_BIT;
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        let cached = Some(Rect {
            x: 10.0,
            y: 20.0,
            width: 80.0,
            height: 24.0,
        });

        // 1. Missing/vanished object on D-Bus (GetState -> None) returns StaleRef with Next hint
        //    and never queries GetExtents.
        let extents_called = Arc::new(AtomicBool::new(false));
        let extents_called_clone = Arc::clone(&extents_called);
        let err = resolve_atspi_entry_with(
            "@e7",
            test_live_ref_entry(cached, None),
            ATSPI_CALL_TIMEOUT,
            || async { None },
            || async move {
                extents_called_clone.store(true, Ordering::SeqCst);
                cached
            },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::StaleRef);
        assert!(err.message.contains("@e7"), "msg: {}", err.message);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(
            !extents_called.load(Ordering::SeqCst),
            "vanished object must not invoke GetExtents"
        );

        // 2. Object carrying ATSPI_STATE_DEFUNCT (bit 6) returns StaleRef with Next hint and
        //    never queries GetExtents.
        for states in [vec![DEFUNCT, 0], vec![DEFUNCT | ENABLED, 0]] {
            let extents_called = Arc::new(AtomicBool::new(false));
            let extents_called_clone = Arc::clone(&extents_called);
            let err = resolve_atspi_entry_with(
                "@e7",
                test_live_ref_entry(cached, None),
                ATSPI_CALL_TIMEOUT,
                || async move { Some(states) },
                || async move {
                    extents_called_clone.store(true, Ordering::SeqCst);
                    cached
                },
            )
            .await
            .unwrap_err();
            assert_eq!(err.code, ErrorCode::StaleRef);
            assert!(err.message.contains("@e7"), "msg: {}", err.message);
            assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
            assert!(
                !extents_called.load(Ordering::SeqCst),
                "defunct object must not invoke GetExtents"
            );
        }
    }

    #[tokio::test]
    async fn resolve_atspi_entry_with_propagates_timeout_on_stalled_get_state_or_get_extents() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        let short = Duration::from_millis(30);
        let cached = Some(Rect {
            x: 10.0,
            y: 20.0,
            width: 80.0,
            height: 24.0,
        });

        // 1. Stalled GetState returns ErrorCode::Timeout promptly with Next hint and skips GetExtents.
        let extents_called = Arc::new(AtomicBool::new(false));
        let extents_called_clone = Arc::clone(&extents_called);
        let started = Instant::now();
        let err = resolve_atspi_entry_with(
            "@e7",
            test_live_ref_entry(cached, None),
            short,
            std::future::pending::<Option<Vec<u32>>>,
            || async move {
                extents_called_clone.store(true, Ordering::SeqCst);
                cached
            },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));
        assert!(
            !extents_called.load(Ordering::SeqCst),
            "timed-out GetState must not invoke GetExtents"
        );

        // 2. Stalled GetExtents returns ErrorCode::Timeout promptly with Next hint.
        let started = Instant::now();
        let err = resolve_atspi_entry_with(
            "@e7",
            test_live_ref_entry(cached, None),
            short,
            || async { Some(vec![ENABLED, 0]) },
            std::future::pending::<Option<Rect>>,
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
        assert!(started.elapsed() < Duration::from_secs(1));
    }

    #[tokio::test]
    async fn resolve_ref_skips_atspi_probes_for_fallback_non_atspi_refs() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, Ordering};

        let cached = Rect {
            x: 5.0,
            y: 15.0,
            width: 800.0,
            height: 600.0,
        };
        let fallback_entry = AtSpiRefEntry {
            ref_id: "@e1".into(),
            bus_name: String::new(),
            object_path: String::new(),
            app: test_app_info("xterm"),
            window_id: Some(42),
            bounds: Some(cached),
            actions: vec![ElementAction::Press],
            is_password: false,
            wayland_transform: None,
        };

        // 1. Helper short-circuits fallback refs without invoking GetState or GetExtents.
        let probed = Arc::new(AtomicBool::new(false));
        let probed_states = Arc::clone(&probed);
        let probed_extents = Arc::clone(&probed);
        let resolved = resolve_atspi_entry_with(
            "@e1",
            fallback_entry,
            ATSPI_CALL_TIMEOUT,
            || async move {
                probed_states.store(true, Ordering::SeqCst);
                None
            },
            || async move {
                probed_extents.store(true, Ordering::SeqCst);
                None
            },
        )
        .await
        .unwrap();
        assert!(!probed.load(Ordering::SeqCst));
        assert_eq!(resolved.ref_id, "@e1");
        assert_eq!(resolved.app.name, "xterm");
        assert_eq!(resolved.window_id, Some(42));
        assert_eq!(resolved.bounds, Some(cached));

        // 2. Public resolve_ref works synchronously on fallback window snapshot refs without a D-Bus bus,
        //    and returns StaleRef with Next hint for unknown refs.
        let store = LinuxRefStore::new();
        let win = make_window(42, "xterm", 1234);
        let snap = fallback_window_snapshot(&store, &[win], &SnapshotParams::default());
        let resolved = resolve_ref(&store, &snap.root.ref_id).unwrap();
        assert_eq!(resolved.ref_id, "@e1");
        assert_eq!(resolved.app.name, "xterm");
        assert_eq!(resolved.window_id, Some(42));
        assert_eq!(resolved.bounds, Some(make_window(42, "xterm", 1234).bounds));

        let direct = resolve_entry("@e1", store.get("@e1").unwrap()).unwrap();
        assert_eq!(direct.ref_id, "@e1");
        assert_eq!(direct.bounds, resolved.bounds);

        let err = resolve_ref(&store, "@e999").unwrap_err();
        assert_eq!(err.code, ErrorCode::StaleRef);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
    }

    #[tokio::test]
    async fn build_atspi_node_props_with_honors_include_bounds_flag() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const FOCUSED: u32 = 1u32 << ATSPI_STATE_FOCUSED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;

        let rect = Rect {
            x: 10.0,
            y: 20.0,
            width: 120.0,
            height: 32.0,
        };
        let entry_ifaces = vec![
            "org.a11y.atspi.EditableText".to_string(),
            "org.a11y.atspi.Text".to_string(),
            "org.a11y.atspi.Component".to_string(),
        ];

        // 1. include_bounds=false skips fetch_extents while still fetching text preview and
        //    preserving role, states, actions, and has_component metadata.
        let extents_calls = Arc::new(AtomicUsize::new(0));
        let ext_clone = Arc::clone(&extents_calls);
        let props = build_atspi_node_props_with(
            1,
            "entry",
            Some("Search"),
            Some("Find files"),
            &entry_ifaces,
            &[ENABLED | SENSITIVE | FOCUSED, 0],
            true,
            false,
            || async { Some("hello".to_string()) },
            || async move {
                ext_clone.fetch_add(1, Ordering::SeqCst);
                Some(rect)
            },
        )
        .await;
        assert_eq!(extents_calls.load(Ordering::SeqCst), 0);
        assert_eq!(props.data.bounds, None);
        assert_eq!(props.data.role, "textfield");
        assert_eq!(props.data.title.as_deref(), Some("Search"));
        assert_eq!(props.data.label.as_deref(), Some("Find files"));
        assert_eq!(props.data.value.as_deref(), Some("hello"));
        assert!(props.data.enabled);
        assert!(props.data.focused);
        assert_eq!(props.data.actions, vec![ElementAction::SetValue]);
        assert!(props.has_component);
        assert!(!props.decorative);

        // 2. include_bounds=true still fetches extents and populates bounds.
        let ext_clone = Arc::clone(&extents_calls);
        let props_with = build_atspi_node_props_with(
            1,
            "entry",
            Some("Search"),
            None,
            &entry_ifaces,
            &[ENABLED | SENSITIVE, 0],
            true,
            true,
            || async { Some("hello".to_string()) },
            || async move {
                ext_clone.fetch_add(1, Ordering::SeqCst);
                Some(rect)
            },
        )
        .await;
        assert_eq!(extents_calls.load(Ordering::SeqCst), 1);
        assert_eq!(props_with.data.bounds, Some(rect));
        assert!(props_with.has_component);
    }

    #[derive(Clone)]
    struct MockAtSpiSnapshotNode {
        role: String,
        name: Option<String>,
        desc: Option<String>,
        text_preview: Option<String>,
        ifaces: Vec<String>,
        states: Vec<u32>,
        bounds: Option<Rect>,
        children: Vec<String>,
    }

    impl MockAtSpiSnapshotNode {
        fn new(
            role: impl Into<String>,
            name: Option<&str>,
            ifaces: Vec<String>,
            states: Vec<u32>,
            bounds: Option<Rect>,
            children: Vec<String>,
        ) -> Self {
            Self {
                role: role.into(),
                name: name.map(str::to_string),
                desc: None,
                text_preview: None,
                ifaces,
                states,
                bounds,
                children,
            }
        }
    }

    fn assert_all_ui_node_bounds_none(node: &UiNode) {
        assert_eq!(
            node.bounds, None,
            "expected omitted UiNode.bounds for {} ({})",
            node.ref_id, node.role
        );
        for child in &node.children {
            assert_all_ui_node_bounds_none(child);
        }
    }

    async fn run_mock_atspi_snapshot(
        nodes: &HashMap<String, MockAtSpiSnapshotNode>,
        config: AtSpiSnapshotConfig<'_>,
    ) -> (Snapshot, HashMap<String, AtSpiRefEntry>, Vec<String>) {
        let queried_extents: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let queried_ref = &queried_extents;
        let (snap, refs) = collect_atspi_snapshot_with(
            config,
            AtSpiWalkHooks {
                fetch_raw_node: |_bus: String, path: String| async move {
                    let node = nodes.get(&path)?;
                    Some(RawAtSpiNode {
                        raw_role: node.role.clone(),
                        name: node.name.clone(),
                        desc: node.desc.clone(),
                        interfaces: node.ifaces.clone(),
                        states: node.states.clone(),
                        handle: path,
                    })
                },
                fetch_text_preview: |_bus: String, path: String| async move {
                    nodes.get(&path).and_then(|n| n.text_preview.clone())
                },
                fetch_extents: |_bus: String, path: String| async move {
                    queried_ref
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(path.clone());
                    nodes.get(&path).and_then(|n| n.bounds)
                },
                fetch_child_count: |path: String| async move {
                    nodes.get(&path).map_or(0, |n| n.children.len() as i32)
                },
                fetch_children_range: |path: String, start: usize, end: usize| async move {
                    nodes
                        .get(&path)
                        .map(|n| {
                            n.children[start.min(n.children.len())..end.min(n.children.len())]
                                .iter()
                                .map(|c| (":1.42".to_string(), c.clone()))
                                .collect()
                        })
                        .unwrap_or_default()
                },
                fetch_lazy_range: |_bus: String, path: String, start: usize, end: usize| async move {
                    let children = nodes.get(&path).map(|n| {
                        n.children[start.min(n.children.len())..end.min(n.children.len())]
                            .iter()
                            .map(|c| (":1.42".to_string(), c.clone()))
                            .collect()
                    })?;
                    Some(children)
                },
            },
        )
        .await;
        let calls = queried_extents
            .into_inner()
            .unwrap_or_else(|e| e.into_inner());
        (snap, refs, calls)
    }

    #[tokio::test]
    async fn collect_atspi_snapshot_with_skips_extents_on_x11_and_ephemeral_and_preserves_window_bounds()
     {
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;

        let comp = vec!["org.a11y.atspi.Component".to_string()];
        let btn_ifaces = vec![
            "org.a11y.atspi.Action".to_string(),
            "org.a11y.atspi.Component".to_string(),
        ];
        let root_rect = Rect {
            x: 100.0,
            y: 50.0,
            width: 800.0,
            height: 600.0,
        };
        let btn1_rect = Rect {
            x: 120.0,
            y: 90.0,
            width: 80.0,
            height: 30.0,
        };
        let btn2_rect = Rect {
            x: 220.0,
            y: 90.0,
            width: 80.0,
            height: 30.0,
        };

        let nodes = HashMap::from([
            (
                "/root".to_string(),
                MockAtSpiSnapshotNode::new(
                    "frame",
                    Some("Editor"),
                    comp.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(root_rect),
                    vec!["/btn1".into(), "/btn2".into()],
                ),
            ),
            (
                "/btn1".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Save"),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(btn1_rect),
                    vec![],
                ),
            ),
            (
                "/btn2".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Close"),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(btn2_rect),
                    vec![],
                ),
            ),
        ]);

        let win_hint = make_window(42, "Editor", 1234);
        let store = LinuxRefStore::new();

        // 1. X11 stored snapshot with include_bounds=false & win_hint=Some: 0 GetExtents calls,
        //    omitted UiNode.bounds, preserved window_bounds.
        let (snap, refs, calls) = run_mock_atspi_snapshot(
            &nodes,
            AtSpiSnapshotConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Editor"),
                window_title: Some("Editor".into()),
                window_id: Some(42),
                win_hint: Some(win_hint.clone()),
                monitor_scale: None,
                max_depth: 12,
                max_nodes: 64,
                walk_budget: Duration::from_secs(1),
                include_bounds: false,
                redact_passwords: true,
                wayland_session: false,
                store_refs: true,
                existing_is_subtree: false,
                inherited_transform: None,
                started: Instant::now(),
                store: &store,
            },
        )
        .await;
        assert!(
            calls.is_empty(),
            "expected 0 GetExtents calls, got {calls:?}"
        );
        assert_eq!(snap.window_bounds, Some(win_hint.bounds));
        assert_all_ui_node_bounds_none(&snap.root);
        assert_eq!(snap.root.children.len(), 2);
        let save_ref = snap.root.children[0].ref_id.clone();
        assert_eq!(refs[&save_ref].bounds, None);

        // Live resolve_atspi_entry_with still populates live bounds on demand when entry.bounds is None.
        let resolved = resolve_atspi_entry_with(
            &save_ref,
            refs[&save_ref].clone(),
            ATSPI_CALL_TIMEOUT,
            || async { Some(vec![ENABLED | SENSITIVE, 0]) },
            || async { Some(btn1_rect) },
        )
        .await
        .unwrap();
        assert_eq!(resolved.bounds, Some(btn1_rect));

        // 2. X11 snapshot with include_bounds=false & win_hint=None: queries ONLY depth==0 root
        //    to populate Snapshot.window_bounds while omitting UiNode.bounds.
        let (snap_no_hint, _refs, calls) = run_mock_atspi_snapshot(
            &nodes,
            AtSpiSnapshotConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Editor"),
                window_title: Some("Editor".into()),
                window_id: None,
                win_hint: None,
                monitor_scale: None,
                max_depth: 12,
                max_nodes: 64,
                walk_budget: Duration::from_secs(1),
                include_bounds: false,
                redact_passwords: true,
                wayland_session: false,
                store_refs: true,
                existing_is_subtree: false,
                inherited_transform: None,
                started: Instant::now(),
                store: &store,
            },
        )
        .await;
        assert_eq!(calls, vec!["/root".to_string()]);
        assert_eq!(snap_no_hint.window_bounds, Some(root_rect));
        assert_all_ui_node_bounds_none(&snap_no_hint.root);

        // 3. Wayland ephemeral snapshot with include_bounds=false & win_hint=Some: 0 GetExtents calls.
        let (snap_eph, _refs, calls) = run_mock_atspi_snapshot(
            &nodes,
            AtSpiSnapshotConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Editor"),
                window_title: Some("Editor".into()),
                window_id: Some(42),
                win_hint: Some(win_hint.clone()),
                monitor_scale: Some(2.0),
                max_depth: 12,
                max_nodes: 64,
                walk_budget: Duration::from_secs(1),
                include_bounds: false,
                redact_passwords: true,
                wayland_session: true,
                store_refs: false,
                existing_is_subtree: false,
                inherited_transform: None,
                started: Instant::now(),
                store: &store,
            },
        )
        .await;
        assert!(
            calls.is_empty(),
            "ephemeral Wayland snapshot must skip GetExtents: {calls:?}"
        );
        assert_eq!(snap_eph.snapshot_id, "ephemeral");
        assert_eq!(snap_eph.window_bounds, Some(win_hint.bounds));
        assert_all_ui_node_bounds_none(&snap_eph.root);

        // 3b. Wayland ephemeral snapshot with include_bounds=false & win_hint=None: queries ONLY
        //     depth==0 root for Snapshot.window_bounds while omitting UiNode.bounds.
        let (snap_eph_no_hint, _refs, calls) = run_mock_atspi_snapshot(
            &nodes,
            AtSpiSnapshotConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Editor"),
                window_title: Some("Editor".into()),
                window_id: None,
                win_hint: None,
                monitor_scale: Some(2.0),
                max_depth: 12,
                max_nodes: 64,
                walk_budget: Duration::from_secs(1),
                include_bounds: false,
                redact_passwords: true,
                wayland_session: true,
                store_refs: false,
                existing_is_subtree: false,
                inherited_transform: None,
                started: Instant::now(),
                store: &store,
            },
        )
        .await;
        assert_eq!(calls, vec!["/root".to_string()]);
        assert_eq!(snap_eph_no_hint.snapshot_id, "ephemeral");
        assert_eq!(snap_eph_no_hint.window_bounds, Some(root_rect));
        assert_all_ui_node_bounds_none(&snap_eph_no_hint.root);

        // 4. include_bounds=true keeps existing behavior: queries every component node and emits bounds.
        let (snap_with_bounds, refs_with, calls) = run_mock_atspi_snapshot(
            &nodes,
            AtSpiSnapshotConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Editor"),
                window_title: Some("Editor".into()),
                window_id: Some(42),
                win_hint: Some(win_hint.clone()),
                monitor_scale: None,
                max_depth: 12,
                max_nodes: 64,
                walk_budget: Duration::from_secs(1),
                include_bounds: true,
                redact_passwords: true,
                wayland_session: false,
                store_refs: true,
                existing_is_subtree: false,
                inherited_transform: None,
                started: Instant::now(),
                store: &store,
            },
        )
        .await;
        assert_eq!(calls.len(), 3);
        assert_eq!(snap_with_bounds.root.bounds, Some(root_rect));
        assert_eq!(snap_with_bounds.root.children[0].bounds, Some(btn1_rect));
        assert_eq!(snap_with_bounds.root.children[1].bounds, Some(btn2_rect));
        assert_eq!(
            refs_with[&snap_with_bounds.root.children[0].ref_id].bounds,
            Some(btn1_rect)
        );
    }

    #[tokio::test]
    async fn collect_atspi_snapshot_with_preserves_wayland_transform_when_include_bounds_false() {
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;

        let comp = vec!["org.a11y.atspi.Component".to_string()];
        let btn_ifaces = vec![
            "org.a11y.atspi.Action".to_string(),
            "org.a11y.atspi.Component".to_string(),
        ];
        let mut win_hint = make_window(7, "Chrome", 2222);
        win_hint.bounds = Rect {
            x: 12.0,
            y: 38.0,
            width: 1416.0,
            height: 850.0,
        };
        let expected_transform = WaylandAtSpiTransform {
            scale: 2.0,
            offset: (12.0, 38.0),
            window_local: true,
        };
        let store = LinuxRefStore::new();

        // 1. Bounded Wayland window root: queries ONLY depth==0 root frame (1 GetExtents call),
        //    omits UiNode.bounds, and stamps WaylandAtSpiTransform onto all stored refs.
        let bounded_nodes = HashMap::from([
            (
                "/root".to_string(),
                MockAtSpiSnapshotNode::new(
                    "frame",
                    Some("Chrome"),
                    comp.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 0.0,
                        y: 0.0,
                        width: 2832.0,
                        height: 1700.0,
                    }),
                    vec!["/btn1".into(), "/btn2".into()],
                ),
            ),
            (
                "/btn1".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Back"),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 200.0,
                        y: 100.0,
                        width: 160.0,
                        height: 60.0,
                    }),
                    vec![],
                ),
            ),
            (
                "/btn2".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Reload"),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 400.0,
                        y: 100.0,
                        width: 160.0,
                        height: 60.0,
                    }),
                    vec![],
                ),
            ),
        ]);

        let (snap, refs, calls) = run_mock_atspi_snapshot(
            &bounded_nodes,
            AtSpiSnapshotConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Chrome"),
                window_title: Some("Chrome".into()),
                window_id: Some(7),
                win_hint: Some(win_hint.clone()),
                monitor_scale: Some(2.0),
                max_depth: 12,
                max_nodes: 64,
                walk_budget: Duration::from_secs(1),
                include_bounds: false,
                redact_passwords: true,
                wayland_session: true,
                store_refs: true,
                existing_is_subtree: false,
                inherited_transform: None,
                started: Instant::now(),
                store: &store,
            },
        )
        .await;
        assert_eq!(calls, vec!["/root".to_string()]);
        assert_eq!(snap.window_bounds, Some(win_hint.bounds));
        assert_all_ui_node_bounds_none(&snap.root);
        assert_eq!(refs.len(), 3);
        for entry in refs.values() {
            assert_eq!(entry.wayland_transform, Some(expected_transform));
        }
        let back_ref = snap.root.children[0].ref_id.clone();
        let resolved = resolve_atspi_entry_with(
            &back_ref,
            refs[&back_ref].clone(),
            ATSPI_CALL_TIMEOUT,
            || async { Some(vec![ENABLED | SENSITIVE, 0]) },
            || async {
                Some(Rect {
                    x: 200.0,
                    y: 100.0,
                    width: 160.0,
                    height: 60.0,
                })
            },
        )
        .await
        .unwrap();
        assert_eq!(
            resolved.bounds,
            Some(Rect {
                x: 112.0,
                y: 88.0,
                width: 80.0,
                height: 30.0,
            })
        );

        // 2. Application root with direct window child: probes ONLY the window child (1 call total)
        //    and skips probing all descendant buttons.
        let mut app_nodes = HashMap::from([
            (
                "/app".to_string(),
                MockAtSpiSnapshotNode::new(
                    "application",
                    Some("Chrome"),
                    vec![],
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    vec!["/win".into()],
                ),
            ),
            (
                "/win".to_string(),
                MockAtSpiSnapshotNode::new(
                    "frame",
                    Some("Main"),
                    comp.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 0.0,
                        y: 0.0,
                        width: 2832.0,
                        height: 1700.0,
                    }),
                    (0..20).map(|i| format!("/item_{i}")).collect(),
                ),
            ),
        ]);
        for i in 0..20 {
            app_nodes.insert(
                format!("/item_{i}"),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some(&format!("Item {i}")),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 100.0,
                        y: 80.0 + (i as f64) * 40.0,
                        width: 2400.0,
                        height: 32.0,
                    }),
                    vec![],
                ),
            );
        }

        let (app_snap, app_refs, app_calls) = run_mock_atspi_snapshot(
            &app_nodes,
            AtSpiSnapshotConfig {
                start: (":1.42".into(), "/app".into()),
                app_info: test_app_info("Chrome"),
                window_title: Some("Main".into()),
                window_id: Some(7),
                win_hint: Some(win_hint.clone()),
                monitor_scale: Some(2.0),
                max_depth: 12,
                max_nodes: 64,
                walk_budget: Duration::from_secs(1),
                include_bounds: false,
                redact_passwords: true,
                wayland_session: true,
                store_refs: true,
                existing_is_subtree: false,
                inherited_transform: None,
                started: Instant::now(),
                store: &store,
            },
        )
        .await;
        assert_eq!(app_calls, vec!["/win".to_string()]);
        assert_all_ui_node_bounds_none(&app_snap.root);
        assert!(app_refs.len() >= 22);
        for entry in app_refs.values() {
            assert_eq!(entry.wayland_transform, Some(expected_transform));
        }

        // 3. Unbounded Wayland window root with 30 component descendants + non-component labels:
        //    probing is bounded to WAYLAND_TRANSFORM_PROBE_LIMIT, skips non-component nodes,
        //    omits UiNode.bounds, and stamps WaylandAtSpiTransform on EVERY stored ref.
        let mut unbounded_nodes = HashMap::from([(
            "/root".to_string(),
            MockAtSpiSnapshotNode::new(
                "frame",
                Some("Unbounded Chrome"),
                comp.clone(),
                vec![ENABLED | SENSITIVE, 0],
                None,
                (0..30)
                    .map(|i| format!("/comp_{i}"))
                    .chain((0..5).map(|i| format!("/nocomp_{i}")))
                    .collect(),
            ),
        )]);
        for i in 0..30 {
            unbounded_nodes.insert(
                format!("/comp_{i}"),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some(&format!("Action {i}")),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 100.0,
                        y: 40.0 + (i as f64) * 30.0,
                        width: if i % 5 == 0 { 2400.0 } else { 320.0 },
                        height: 28.0,
                    }),
                    vec![],
                ),
            );
        }
        for i in 0..5 {
            unbounded_nodes.insert(
                format!("/nocomp_{i}"),
                MockAtSpiSnapshotNode::new(
                    "label",
                    Some(&format!("Static {i}")),
                    vec![],
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 20.0,
                        y: 20.0,
                        width: 200.0,
                        height: 20.0,
                    }),
                    vec![],
                ),
            );
        }

        let (unb_snap, unb_refs, unb_calls) = run_mock_atspi_snapshot(
            &unbounded_nodes,
            AtSpiSnapshotConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Chrome"),
                window_title: Some("Unbounded Chrome".into()),
                window_id: Some(7),
                win_hint: Some(win_hint.clone()),
                monitor_scale: Some(2.0),
                max_depth: 12,
                max_nodes: 100,
                walk_budget: Duration::from_secs(1),
                include_bounds: false,
                redact_passwords: true,
                wayland_session: true,
                store_refs: true,
                existing_is_subtree: false,
                inherited_transform: None,
                started: Instant::now(),
                store: &store,
            },
        )
        .await;
        // 1 root check + WAYLAND_TRANSFORM_PROBE_LIMIT bounded probes (never all 30 components).
        assert_eq!(unb_calls.len(), 1 + WAYLAND_TRANSFORM_PROBE_LIMIT);
        assert_eq!(unb_calls[0], "/root");
        assert!(
            unb_calls.iter().all(|p| !p.starts_with("/nocomp_")),
            "non-component nodes must not be probed: {unb_calls:?}"
        );
        assert_all_ui_node_bounds_none(&unb_snap.root);
        assert_eq!(unb_refs.len(), 36);
        for entry in unb_refs.values() {
            assert_eq!(entry.wayland_transform, Some(expected_transform));
        }

        // Verify an unprobed stored ref still resolves accurately via resolve_atspi_entry_with.
        let unprobed_entry = unb_refs
            .values()
            .find(|e| e.object_path.starts_with("/comp_") && !unb_calls.contains(&e.object_path))
            .expect("should have at least one unprobed component ref")
            .clone();
        let resolved_unprobed = resolve_atspi_entry_with(
            &unprobed_entry.ref_id,
            unprobed_entry.clone(),
            ATSPI_CALL_TIMEOUT,
            || async { Some(vec![ENABLED | SENSITIVE, 0]) },
            || async {
                Some(Rect {
                    x: 200.0,
                    y: 100.0,
                    width: 160.0,
                    height: 60.0,
                })
            },
        )
        .await
        .unwrap();
        assert_eq!(
            resolved_unprobed.bounds,
            Some(Rect {
                x: 112.0,
                y: 88.0,
                width: 80.0,
                height: 30.0,
            })
        );

        // 4. Wayland subtree with inherited_transform=Some and include_bounds=false:
        //    0 GetExtents calls, omitted UiNode.bounds, updated origin stamped on all refs.
        let mut moved_win = win_hint.clone();
        moved_win.bounds = Rect {
            x: 200.0,
            y: 44.0,
            width: 1416.0,
            height: 850.0,
        };
        let subtree_nodes = HashMap::from([
            (
                "/toolbar".to_string(),
                MockAtSpiSnapshotNode::new(
                    "toolbar",
                    Some("Navigation"),
                    comp.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 0.0,
                        y: 0.0,
                        width: 2832.0,
                        height: 80.0,
                    }),
                    vec!["/sub_btn".into()],
                ),
            ),
            (
                "/sub_btn".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Home"),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 200.0,
                        y: 100.0,
                        width: 160.0,
                        height: 60.0,
                    }),
                    vec![],
                ),
            ),
        ]);
        let (sub_snap, sub_refs, sub_calls) = run_mock_atspi_snapshot(
            &subtree_nodes,
            AtSpiSnapshotConfig {
                start: (":1.42".into(), "/toolbar".into()),
                app_info: test_app_info("Chrome"),
                window_title: None,
                window_id: Some(7),
                win_hint: Some(moved_win.clone()),
                monitor_scale: Some(2.0),
                max_depth: 12,
                max_nodes: 64,
                walk_budget: Duration::from_secs(1),
                include_bounds: false,
                redact_passwords: true,
                wayland_session: true,
                store_refs: true,
                existing_is_subtree: true,
                inherited_transform: Some(expected_transform),
                started: Instant::now(),
                store: &store,
            },
        )
        .await;
        assert!(
            sub_calls.is_empty(),
            "Wayland subtree with inherited_transform must skip GetExtents: {sub_calls:?}"
        );
        assert_all_ui_node_bounds_none(&sub_snap.root);
        let expected_moved = WaylandAtSpiTransform {
            scale: 2.0,
            offset: (200.0, 44.0),
            window_local: true,
        };
        for entry in sub_refs.values() {
            assert_eq!(entry.wayland_transform, Some(expected_moved));
        }

        // 5. Wayland non-window subtree with inherited_transform=None and include_bounds=false:
        //    0 GetExtents calls (detect_wayland_atspi_transform skips non-window subtrees).
        let (plain_sub_snap, plain_sub_refs, plain_sub_calls) = run_mock_atspi_snapshot(
            &subtree_nodes,
            AtSpiSnapshotConfig {
                start: (":1.42".into(), "/toolbar".into()),
                app_info: test_app_info("Chrome"),
                window_title: None,
                window_id: Some(7),
                win_hint: Some(moved_win),
                monitor_scale: Some(2.0),
                max_depth: 12,
                max_nodes: 64,
                walk_budget: Duration::from_secs(1),
                include_bounds: false,
                redact_passwords: true,
                wayland_session: true,
                store_refs: true,
                existing_is_subtree: true,
                inherited_transform: None,
                started: Instant::now(),
                store: &store,
            },
        )
        .await;
        assert!(
            plain_sub_calls.is_empty(),
            "non-window subtree without inherited_transform must skip GetExtents: {plain_sub_calls:?}"
        );
        assert_all_ui_node_bounds_none(&plain_sub_snap.root);
        for entry in plain_sub_refs.values() {
            assert_eq!(entry.wayland_transform, None);
        }
    }

    struct MockFindTrace {
        visited: Vec<String>,
        extents_calls: Vec<String>,
        text_calls: Vec<String>,
        child_count_calls: Vec<String>,
        lazy_calls: Vec<(String, usize, usize)>,
    }

    async fn run_mock_atspi_find(
        nodes: &HashMap<String, MockAtSpiSnapshotNode>,
        config: AtSpiFindConfig<'_>,
    ) -> (FastFindResult, MockFindTrace) {
        let visited: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let extents_calls: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let text_calls: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let child_count_calls: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let lazy_calls: Mutex<Vec<(String, usize, usize)>> = Mutex::new(Vec::new());

        let visited_ref = &visited;
        let extents_ref = &extents_calls;
        let text_ref = &text_calls;
        let child_count_ref = &child_count_calls;
        let lazy_ref = &lazy_calls;

        let res = find_atspi_elements_with(
            config,
            AtSpiWalkHooks {
                fetch_raw_node: |_bus: String, path: String| async move {
                    visited_ref
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(path.clone());
                    let node = nodes.get(&path)?;
                    Some(RawAtSpiNode {
                        raw_role: node.role.clone(),
                        name: node.name.clone(),
                        desc: node.desc.clone(),
                        interfaces: node.ifaces.clone(),
                        states: node.states.clone(),
                        handle: path,
                    })
                },
                fetch_text_preview: |_bus: String, path: String| async move {
                    text_ref
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(path.clone());
                    nodes.get(&path).and_then(|n| n.text_preview.clone())
                },
                fetch_extents: |_bus: String, path: String| async move {
                    extents_ref
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(path.clone());
                    nodes.get(&path).and_then(|n| n.bounds)
                },
                fetch_child_count: |path: String| async move {
                    child_count_ref
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(path.clone());
                    nodes.get(&path).map_or(0, |n| n.children.len() as i32)
                },
                fetch_children_range: |path: String, start: usize, end: usize| async move {
                    nodes
                        .get(&path)
                        .map(|n| {
                            n.children[start.min(n.children.len())..end.min(n.children.len())]
                                .iter()
                                .map(|c| (":1.42".to_string(), c.clone()))
                                .collect()
                        })
                        .unwrap_or_default()
                },
                fetch_lazy_range: |_bus: String, path: String, start: usize, end: usize| async move {
                    lazy_ref
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push((path.clone(), start, end));
                    let children = nodes.get(&path).map(|n| {
                        n.children[start.min(n.children.len())..end.min(n.children.len())]
                            .iter()
                            .map(|c| (":1.42".to_string(), c.clone()))
                            .collect()
                    })?;
                    Some(children)
                },
            },
        )
        .await;

        let trace = MockFindTrace {
            visited: visited.into_inner().unwrap_or_else(|e| e.into_inner()),
            extents_calls: extents_calls
                .into_inner()
                .unwrap_or_else(|e| e.into_inner()),
            text_calls: text_calls.into_inner().unwrap_or_else(|e| e.into_inner()),
            child_count_calls: child_count_calls
                .into_inner()
                .unwrap_or_else(|e| e.into_inner()),
            lazy_calls: lazy_calls.into_inner().unwrap_or_else(|e| e.into_inner()),
        };
        (res, trace)
    }

    #[tokio::test]
    async fn find_atspi_elements_with_exits_early_drains_lazy_tails_and_skips_extents() {
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;
        let btn_ifaces = vec![
            "org.a11y.atspi.Action".to_string(),
            "org.a11y.atspi.Component".to_string(),
        ];
        let comp = vec!["org.a11y.atspi.Component".to_string()];

        let mut nodes = HashMap::from([
            (
                "/root".to_string(),
                MockAtSpiSnapshotNode::new(
                    "frame",
                    Some("Editor"),
                    comp.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 0.0,
                        y: 0.0,
                        width: 800.0,
                        height: 600.0,
                    }),
                    vec!["/list_wrap".into(), "/toolbar".into()],
                ),
            ),
            (
                "/list_wrap".to_string(),
                MockAtSpiSnapshotNode::new(
                    "panel",
                    None,
                    vec![],
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    (0..20).map(|i| format!("/row_{i}")).collect(),
                ),
            ),
            (
                "/toolbar".to_string(),
                MockAtSpiSnapshotNode::new(
                    "toolbar",
                    Some("Actions"),
                    comp.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    vec!["/save_now".into(), "/save_later".into()],
                ),
            ),
            (
                "/save_now".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Save Now"),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 10.0,
                        y: 10.0,
                        width: 80.0,
                        height: 30.0,
                    }),
                    vec!["/save_now_icon".into()],
                ),
            ),
            (
                "/save_now_icon".to_string(),
                MockAtSpiSnapshotNode::new(
                    "label",
                    Some("Save icon"),
                    vec![],
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    vec![],
                ),
            ),
            (
                "/save_later".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Save Later"),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 100.0,
                        y: 10.0,
                        width: 80.0,
                        height: 30.0,
                    }),
                    vec![],
                ),
            ),
        ]);
        for i in 0..20 {
            nodes.insert(
                format!("/row_{i}"),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some(if i == 18 {
                        "Target Overflow"
                    } else {
                        "Row Item"
                    }),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 10.0,
                        y: 50.0 + (i as f64) * 24.0,
                        width: 120.0,
                        height: 22.0,
                    }),
                    vec![],
                ),
            );
        }

        let store = LinuxRefStore::new();
        let win_hint = make_window(42, "Editor", 1234);

        // 1. Early exit at limit=1 stops immediately without visiting trailing sibling /save_later,
        //    without calling ChildCount on /save_now, without draining lazy tails, and with 0 GetExtents.
        let (early, trace) = run_mock_atspi_find(
            &nodes,
            AtSpiFindConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Editor"),
                window_id: Some(42),
                win_hint: Some(win_hint.clone()),
                monitor_scale: None,
                query: "save",
                role_filter: Some("button"),
                limit: 1,
                max_depth: FIND_MAX_DEPTH,
                max_visits: FIND_MAX_VISITS,
                walk_budget: Duration::from_secs(1),
                redact_passwords: true,
                wayland_session: false,
                store: &store,
            },
        )
        .await;
        assert!(!early.truncated);
        assert_eq!(early.matches.len(), 1);
        assert_eq!(early.emitted_nodes, 1);
        assert_eq!(early.matches[0].title.as_deref(), Some("Save Now"));
        assert_eq!(early.matches[0].bounds, None);
        assert_eq!(early.matches[0].actions, vec![ElementAction::Press]);
        assert_eq!(
            early.matches[0].path,
            vec!["window:Editor", "toolbar:Actions"]
        );
        assert!(
            !trace.visited.iter().any(|p| p == "/save_later"),
            "early exit must stop before trailing sibling /save_later: {:?}",
            trace.visited
        );
        assert!(
            !trace.visited.iter().any(|p| p == "/save_now_icon"),
            "early exit must not descend into matched node children: {:?}",
            trace.visited
        );
        assert!(
            !trace.child_count_calls.iter().any(|p| p == "/save_now"),
            "early exit must skip ChildCount on final matched node: {:?}",
            trace.child_count_calls
        );
        assert!(
            trace.lazy_calls.is_empty(),
            "early exit must not drain lazy tails: {:?}",
            trace.lazy_calls
        );
        assert!(
            trace.extents_calls.is_empty(),
            "X11 find must issue 0 GetExtents calls: {:?}",
            trace.extents_calls
        );
        assert_eq!(early.total_nodes, trace.visited.len());
        let stored = store.get(&early.matches[0].ref_id).unwrap();
        assert_eq!(stored.object_path, "/save_now");
        assert_eq!(stored.bounds, None);

        // 2. Lazy tail draining finds /row_18 (past DEFAULT_PRIMARY_FANOUT=16) and omits the
        //    anonymous decorative panel (/list_wrap) from its path.
        let (overflow, overflow_trace) = run_mock_atspi_find(
            &nodes,
            AtSpiFindConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Editor"),
                window_id: Some(42),
                win_hint: Some(win_hint),
                monitor_scale: None,
                query: "target overflow",
                role_filter: Some("button"),
                limit: 1,
                max_depth: FIND_MAX_DEPTH,
                max_visits: FIND_MAX_VISITS,
                walk_budget: Duration::from_secs(1),
                redact_passwords: true,
                wayland_session: false,
                store: &store,
            },
        )
        .await;
        assert!(!overflow.truncated);
        assert_eq!(overflow.matches.len(), 1);
        assert_eq!(
            overflow.matches[0].title.as_deref(),
            Some("Target Overflow")
        );
        assert_eq!(overflow.matches[0].path, vec!["window:Editor"]);
        assert_eq!(
            overflow_trace.lazy_calls,
            vec![("/list_wrap".to_string(), DEFAULT_PRIMARY_FANOUT, 20)]
        );
        assert!(
            !overflow_trace.visited.iter().any(|p| p == "/row_19"),
            "must stop before visiting trailing overflow sibling /row_19"
        );
        assert!(overflow_trace.extents_calls.is_empty());
    }

    #[tokio::test]
    async fn find_atspi_elements_with_inherits_wrapper_label_through_decorative_containers() {
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;
        let btn_ifaces = vec!["org.a11y.atspi.Action".to_string()];

        // `<frame "T3 Code"> -> <panel desc="Copy thread ID"> -> <filler (decorative)> -> <push button (unlabeled)>`
        // plus sibling `<push button "Delete">` (must NOT inherit) and `<toolbar "Tools"> -> <push button (unlabeled)>`
        // (toolbar is NOT a label-inheriting wrapper so must NOT pass its label down).
        let mut wrapper = MockAtSpiSnapshotNode::new(
            "panel",
            None,
            vec![],
            vec![ENABLED | SENSITIVE, 0],
            None,
            vec!["/anon_filler".into(), "/delete_btn".into()],
        );
        wrapper.desc = Some("Copy thread ID".into());

        let nodes = HashMap::from([
            (
                "/root".to_string(),
                MockAtSpiSnapshotNode::new(
                    "frame",
                    Some("T3 Code"),
                    vec![],
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    vec!["/wrapper".into(), "/toolbar".into()],
                ),
            ),
            ("/wrapper".to_string(), wrapper),
            (
                "/anon_filler".to_string(),
                MockAtSpiSnapshotNode::new(
                    "filler",
                    None,
                    vec![],
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    vec!["/copy_btn".into()],
                ),
            ),
            (
                "/copy_btn".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    None,
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    vec![],
                ),
            ),
            (
                "/delete_btn".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Delete"),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    vec![],
                ),
            ),
            (
                "/toolbar".to_string(),
                MockAtSpiSnapshotNode::new(
                    "toolbar",
                    Some("Copy toolbar"),
                    vec![],
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    vec!["/toolbar_btn".into()],
                ),
            ),
            (
                "/toolbar_btn".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    None,
                    btn_ifaces,
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    vec![],
                ),
            ),
        ]);

        let store = LinuxRefStore::new();
        let (res, _) = run_mock_atspi_find(
            &nodes,
            AtSpiFindConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("T3 Code"),
                window_id: Some(1),
                win_hint: None,
                monitor_scale: None,
                query: "copy",
                role_filter: Some("button"),
                limit: 5,
                max_depth: FIND_MAX_DEPTH,
                max_visits: FIND_MAX_VISITS,
                walk_budget: Duration::from_secs(1),
                redact_passwords: true,
                wayland_session: false,
                store: &store,
            },
        )
        .await;

        assert_eq!(res.matches.len(), 1);
        assert_eq!(
            store.get(&res.matches[0].ref_id).unwrap().object_path,
            "/copy_btn"
        );
        assert_eq!(
            res.matches[0].path,
            vec!["window:T3 Code", "group:Copy thread ID"]
        );
    }

    #[tokio::test]
    async fn find_atspi_elements_with_redacts_passwords_and_matches_unredacted_when_disabled() {
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;
        let text_ifaces = vec![
            "org.a11y.atspi.Text".to_string(),
            "org.a11y.atspi.EditableText".to_string(),
        ];

        let mut pw_node = MockAtSpiSnapshotNode::new(
            "password text",
            Some("Account Password"),
            text_ifaces.clone(),
            vec![ENABLED | SENSITIVE, 0],
            None,
            vec![],
        );
        pw_node.text_preview = Some("hunter2-secret".into());

        let mut search_node = MockAtSpiSnapshotNode::new(
            "entry",
            Some("Filter"),
            text_ifaces,
            vec![ENABLED | SENSITIVE, 0],
            None,
            vec![],
        );
        search_node.text_preview = Some("needle-in-value".into());

        let nodes = HashMap::from([
            (
                "/root".to_string(),
                MockAtSpiSnapshotNode::new(
                    "frame",
                    Some("Login"),
                    vec![],
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    vec!["/pw".into(), "/search".into()],
                ),
            ),
            ("/pw".to_string(), pw_node),
            ("/search".to_string(), search_node),
        ]);

        let store = LinuxRefStore::new();

        // 1. With redact_passwords=true, secret text is never fetched or matched.
        let (secret_res, secret_trace) = run_mock_atspi_find(
            &nodes,
            AtSpiFindConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Login"),
                window_id: Some(1),
                win_hint: None,
                monitor_scale: None,
                query: "hunter2",
                role_filter: None,
                limit: 5,
                max_depth: FIND_MAX_DEPTH,
                max_visits: FIND_MAX_VISITS,
                walk_budget: Duration::from_secs(1),
                redact_passwords: true,
                wayland_session: false,
                store: &store,
            },
        )
        .await;
        assert!(secret_res.matches.is_empty());
        assert!(
            !secret_trace.text_calls.iter().any(|p| p == "/pw"),
            "redacted password field must not query Text.GetText: {:?}",
            secret_trace.text_calls
        );

        // 2. Matching the password field by title returns `<redacted>` value and stamps is_password=true.
        let (pw_res, _) = run_mock_atspi_find(
            &nodes,
            AtSpiFindConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Login"),
                window_id: Some(1),
                win_hint: None,
                monitor_scale: None,
                query: "account password",
                role_filter: Some("textfield"),
                limit: 5,
                max_depth: FIND_MAX_DEPTH,
                max_visits: FIND_MAX_VISITS,
                walk_budget: Duration::from_secs(1),
                redact_passwords: true,
                wayland_session: false,
                store: &store,
            },
        )
        .await;
        assert_eq!(pw_res.matches.len(), 1);
        assert_eq!(pw_res.matches[0].role, "textfield:secure");
        assert_eq!(pw_res.matches[0].value.as_deref(), Some("<redacted>"));
        assert!(store.get(&pw_res.matches[0].ref_id).unwrap().is_password);

        // 3. Regular text fields still match by Text.GetText value.
        let (val_res, _) = run_mock_atspi_find(
            &nodes,
            AtSpiFindConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Login"),
                window_id: Some(1),
                win_hint: None,
                monitor_scale: None,
                query: "needle-in-value",
                role_filter: None,
                limit: 5,
                max_depth: FIND_MAX_DEPTH,
                max_visits: FIND_MAX_VISITS,
                walk_budget: Duration::from_secs(1),
                redact_passwords: true,
                wayland_session: false,
                store: &store,
            },
        )
        .await;
        assert_eq!(val_res.matches.len(), 1);
        assert_eq!(val_res.matches[0].title.as_deref(), Some("Filter"));
        assert_eq!(val_res.matches[0].value.as_deref(), Some("needle-in-value"));

        // 4. With redact_passwords=false, password field value is fetched and matchable.
        let (unredacted_res, _) = run_mock_atspi_find(
            &nodes,
            AtSpiFindConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Login"),
                window_id: Some(1),
                win_hint: None,
                monitor_scale: None,
                query: "hunter2",
                role_filter: None,
                limit: 5,
                max_depth: FIND_MAX_DEPTH,
                max_visits: FIND_MAX_VISITS,
                walk_budget: Duration::from_secs(1),
                redact_passwords: false,
                wayland_session: false,
                store: &store,
            },
        )
        .await;
        assert_eq!(unredacted_res.matches.len(), 1);
        assert_eq!(
            unredacted_res.matches[0].value.as_deref(),
            Some("hunter2-secret")
        );
    }

    #[tokio::test]
    async fn find_atspi_elements_with_skips_ref_store_insert_on_empty_results() {
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;

        let store = LinuxRefStore::with_capacity(2);
        let win_a = make_window(1, "Notes", 1001);
        let win_b = make_window(2, "Terminal", 1002);
        let snap_a = fallback_window_snapshot(&store, &[win_a], &SnapshotParams::default());
        let snap_b = fallback_window_snapshot(&store, &[win_b], &SnapshotParams::default());
        assert_eq!(snap_a.root.ref_id, "@e1");
        assert_eq!(snap_b.root.ref_id, "@e2");

        let nodes = HashMap::from([
            (
                "/root".to_string(),
                MockAtSpiSnapshotNode::new(
                    "frame",
                    Some("Notes"),
                    vec!["org.a11y.atspi.Component".into()],
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 0.0,
                        y: 0.0,
                        width: 800.0,
                        height: 600.0,
                    }),
                    vec!["/btn".into()],
                ),
            ),
            (
                "/btn".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Save"),
                    vec![
                        "org.a11y.atspi.Action".into(),
                        "org.a11y.atspi.Component".into(),
                    ],
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 20.0,
                        y: 20.0,
                        width: 80.0,
                        height: 30.0,
                    }),
                    vec![],
                ),
            ),
        ]);

        // Poll 5 times with 0 matches (even on Wayland): must NOT evict @e1/@e2 and must issue 0 GetExtents.
        for _ in 0..5 {
            let (empty, trace) = run_mock_atspi_find(
                &nodes,
                AtSpiFindConfig {
                    start: (":1.42".into(), "/root".into()),
                    app_info: test_app_info("Notes"),
                    window_id: Some(1),
                    win_hint: Some(make_window(1, "Notes", 1001)),
                    monitor_scale: Some(2.0),
                    query: "nonexistent-control",
                    role_filter: None,
                    limit: 1,
                    max_depth: FIND_MAX_DEPTH,
                    max_visits: FIND_MAX_VISITS,
                    walk_budget: Duration::from_secs(1),
                    redact_passwords: true,
                    wayland_session: true,
                    store: &store,
                },
            )
            .await;
            assert!(empty.matches.is_empty());
            assert_eq!(empty.emitted_nodes, 0);
            assert!(
                trace.extents_calls.is_empty(),
                "0-match Wayland find must issue 0 GetExtents calls: {:?}",
                trace.extents_calls
            );
        }

        // Both caller-held refs remain valid after repeated empty polls.
        assert_eq!(store.resolve("@e1").unwrap().app.name, "Notes");
        assert_eq!(store.resolve("@e2").unwrap().app.name, "Terminal");

        // Next matching find allocates @e3 directly (empty polls did not burn ref IDs) and inserts it.
        let (hit, _) = run_mock_atspi_find(
            &nodes,
            AtSpiFindConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Notes"),
                window_id: Some(1),
                win_hint: None,
                monitor_scale: None,
                query: "Save",
                role_filter: Some("button"),
                limit: 1,
                max_depth: FIND_MAX_DEPTH,
                max_visits: FIND_MAX_VISITS,
                walk_budget: Duration::from_secs(1),
                redact_passwords: true,
                wayland_session: false,
                store: &store,
            },
        )
        .await;
        assert_eq!(hit.matches.len(), 1);
        assert_eq!(hit.matches[0].ref_id, "@e3");
        assert_eq!(store.get("@e3").unwrap().object_path, "/btn");
    }

    #[tokio::test]
    async fn find_atspi_elements_with_preserves_wayland_transform_on_matched_refs() {
        const ENABLED: u32 = 1u32 << ATSPI_STATE_ENABLED_BIT;
        const SENSITIVE: u32 = 1u32 << ATSPI_STATE_SENSITIVE_BIT;

        let comp = vec!["org.a11y.atspi.Component".to_string()];
        let btn_ifaces = vec![
            "org.a11y.atspi.Action".to_string(),
            "org.a11y.atspi.Component".to_string(),
        ];
        let mut win_hint = make_window(7, "Chrome", 2222);
        win_hint.bounds = Rect {
            x: 12.0,
            y: 38.0,
            width: 1416.0,
            height: 850.0,
        };
        let expected_transform = WaylandAtSpiTransform {
            scale: 2.0,
            offset: (12.0, 38.0),
            window_local: true,
        };
        let store = LinuxRefStore::new();

        // 1. Bounded Wayland window root: probes ONLY /root (1 GetExtents call), emits bounds: None,
        //    and stamps WaylandAtSpiTransform on matched AtSpiRefEntry so live resolve_ref transforms accurately.
        let bounded_nodes = HashMap::from([
            (
                "/root".to_string(),
                MockAtSpiSnapshotNode::new(
                    "frame",
                    Some("Chrome"),
                    comp.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 0.0,
                        y: 0.0,
                        width: 2832.0,
                        height: 1700.0,
                    }),
                    vec!["/btn1".into(), "/btn2".into()],
                ),
            ),
            (
                "/btn1".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Back"),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 200.0,
                        y: 100.0,
                        width: 160.0,
                        height: 60.0,
                    }),
                    vec![],
                ),
            ),
            (
                "/btn2".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Reload"),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 400.0,
                        y: 100.0,
                        width: 160.0,
                        height: 60.0,
                    }),
                    vec![],
                ),
            ),
        ]);

        let (res, trace) = run_mock_atspi_find(
            &bounded_nodes,
            AtSpiFindConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Chrome"),
                window_id: Some(7),
                win_hint: Some(win_hint.clone()),
                monitor_scale: Some(2.0),
                query: "Back",
                role_filter: Some("button"),
                limit: 1,
                max_depth: FIND_MAX_DEPTH,
                max_visits: FIND_MAX_VISITS,
                walk_budget: Duration::from_secs(1),
                redact_passwords: true,
                wayland_session: true,
                store: &store,
            },
        )
        .await;
        assert_eq!(res.matches.len(), 1);
        assert_eq!(res.matches[0].bounds, None);
        assert_eq!(trace.extents_calls, vec!["/root".to_string()]);
        let entry = store.get(&res.matches[0].ref_id).unwrap();
        assert_eq!(entry.bounds, None);
        assert_eq!(entry.wayland_transform, Some(expected_transform));

        let resolved = resolve_atspi_entry_with(
            &entry.ref_id,
            entry.clone(),
            ATSPI_CALL_TIMEOUT,
            || async { Some(vec![ENABLED | SENSITIVE, 0]) },
            || async {
                Some(Rect {
                    x: 200.0,
                    y: 100.0,
                    width: 160.0,
                    height: 60.0,
                })
            },
        )
        .await
        .unwrap();
        assert_eq!(
            resolved.bounds,
            Some(Rect {
                x: 112.0,
                y: 88.0,
                width: 80.0,
                height: 30.0,
            })
        );

        // 2. Application root with direct window child: probes ONLY /win (1 call).
        let app_nodes = HashMap::from([
            (
                "/app".to_string(),
                MockAtSpiSnapshotNode::new(
                    "application",
                    Some("Chrome"),
                    vec![],
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    vec!["/win".into()],
                ),
            ),
            (
                "/win".to_string(),
                MockAtSpiSnapshotNode::new(
                    "frame",
                    Some("Main"),
                    comp.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 0.0,
                        y: 0.0,
                        width: 2832.0,
                        height: 1700.0,
                    }),
                    vec!["/btn".into()],
                ),
            ),
            (
                "/btn".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Submit"),
                    btn_ifaces.clone(),
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 100.0,
                        y: 100.0,
                        width: 120.0,
                        height: 40.0,
                    }),
                    vec![],
                ),
            ),
        ]);
        let (app_res, app_trace) = run_mock_atspi_find(
            &app_nodes,
            AtSpiFindConfig {
                start: (":1.42".into(), "/app".into()),
                app_info: test_app_info("Chrome"),
                window_id: Some(7),
                win_hint: Some(win_hint.clone()),
                monitor_scale: Some(2.0),
                query: "Submit",
                role_filter: Some("button"),
                limit: 1,
                max_depth: FIND_MAX_DEPTH,
                max_visits: FIND_MAX_VISITS,
                walk_budget: Duration::from_secs(1),
                redact_passwords: true,
                wayland_session: true,
                store: &store,
            },
        )
        .await;
        assert_eq!(app_res.matches.len(), 1);
        assert_eq!(app_trace.extents_calls, vec!["/win".to_string()]);
        assert_eq!(
            store
                .get(&app_res.matches[0].ref_id)
                .unwrap()
                .wayland_transform,
            Some(expected_transform)
        );

        // 3. Unbounded Wayland root (returns None for /root): falls back to probing visited
        //    component nodes and still infers WaylandAtSpiTransform.
        let unbounded_nodes = HashMap::from([
            (
                "/root".to_string(),
                MockAtSpiSnapshotNode::new(
                    "frame",
                    Some("Unbounded"),
                    comp,
                    vec![ENABLED | SENSITIVE, 0],
                    None,
                    vec!["/wide_bar".into()],
                ),
            ),
            (
                "/wide_bar".to_string(),
                MockAtSpiSnapshotNode::new(
                    "push button",
                    Some("Wide Action"),
                    btn_ifaces,
                    vec![ENABLED | SENSITIVE, 0],
                    Some(Rect {
                        x: 100.0,
                        y: 40.0,
                        width: 2400.0,
                        height: 60.0,
                    }),
                    vec![],
                ),
            ),
        ]);
        let (unb_res, unb_trace) = run_mock_atspi_find(
            &unbounded_nodes,
            AtSpiFindConfig {
                start: (":1.42".into(), "/root".into()),
                app_info: test_app_info("Chrome"),
                window_id: Some(7),
                win_hint: Some(win_hint),
                monitor_scale: Some(2.0),
                query: "Wide Action",
                role_filter: Some("button"),
                limit: 1,
                max_depth: FIND_MAX_DEPTH,
                max_visits: FIND_MAX_VISITS,
                walk_budget: Duration::from_secs(1),
                redact_passwords: true,
                wayland_session: true,
                store: &store,
            },
        )
        .await;
        assert_eq!(unb_res.matches.len(), 1);
        assert_eq!(
            unb_trace.extents_calls,
            vec!["/root".to_string(), "/wide_bar".to_string()]
        );
        assert_eq!(
            store
                .get(&unb_res.matches[0].ref_id)
                .unwrap()
                .wayland_transform,
            Some(expected_transform)
        );
    }

    #[tokio::test]
    async fn run_atspi_find_session_with_falls_back_when_unavailable_and_propagates_real_errors() {
        // 1. AT-SPI2 bus unavailable (BackendError) -> Ok(None) fallback.
        let unavail = run_atspi_find_session_with(
            || async {
                Err::<(), _>(RpcError::new(
                    ErrorCode::BackendError,
                    "session D-Bus unavailable",
                ))
            },
            |_| async { unreachable!("must not lookup target when bus unavailable") },
            |_, _| async { unreachable!("must not walk tree when bus unavailable") },
        )
        .await
        .unwrap();
        assert!(unavail.is_none());

        // 2. AT-SPI2 bus timeout -> propagates Err(Timeout).
        let timed_out = run_atspi_find_session_with(
            || async { Err::<(), _>(RpcError::new(ErrorCode::Timeout, "AT-SPI bus timed out")) },
            |_| async { unreachable!() },
            |_, _| async { unreachable!() },
        )
        .await
        .unwrap_err();
        assert_eq!(timed_out.code, ErrorCode::Timeout);

        // 3. Empty AT-SPI2 registry / no matching default app -> Ok(None) fallback.
        let no_apps = run_atspi_find_session_with(
            || async { Ok::<_, RpcError>(()) },
            |_| async { Ok(None) },
            |_, _| async { unreachable!() },
        )
        .await
        .unwrap();
        assert!(no_apps.is_none());

        // 4. Explicit app filter missing on live AT-SPI2 bus -> propagates Err(NotFound).
        let missing_app = run_atspi_find_session_with(
            || async { Ok::<_, RpcError>(()) },
            |_| async {
                Err(RpcError::new(
                    ErrorCode::NotFound,
                    "no accessible AT-SPI2 application matching \"Missing\"",
                ))
            },
            |_, _| async { unreachable!() },
        )
        .await
        .unwrap_err();
        assert_eq!(missing_app.code, ErrorCode::NotFound);
    }

    #[tokio::test]
    async fn read_atspi_entry_text_with_covers_value_fallback_selection_redaction_and_timeout() {
        use std::sync::atomic::AtomicUsize;

        // 1. Value mode prefers non-empty Text.GetText without querying Name or Description.
        let name_calls = AtomicUsize::new(0);
        let desc_calls = AtomicUsize::new(0);
        let res = read_atspi_entry_text_with(
            ReadTextMode::Value,
            false,
            true,
            Duration::from_secs(1),
            || async { unreachable!("Value mode must not query GetSelection") },
            || async { Some("typed value".into()) },
            || async {
                name_calls.fetch_add(1, Ordering::SeqCst);
                Some("Field Name".into())
            },
            || async {
                desc_calls.fetch_add(1, Ordering::SeqCst);
                Some("Field Desc".into())
            },
        )
        .await
        .unwrap();
        assert_eq!(res.text, "typed value");
        assert_eq!(res.source, "atspi:text");
        assert_eq!(name_calls.load(Ordering::SeqCst), 0);
        assert_eq!(desc_calls.load(Ordering::SeqCst), 0);

        // 2. Empty Text.GetText falls back to Accessible.Name without querying Description.
        let desc_calls = AtomicUsize::new(0);
        let res = read_atspi_entry_text_with(
            ReadTextMode::Value,
            false,
            true,
            Duration::from_secs(1),
            || async { None },
            || async { Some(String::new()) },
            || async { Some("Submit".into()) },
            || async {
                desc_calls.fetch_add(1, Ordering::SeqCst);
                Some("Submit form".into())
            },
        )
        .await
        .unwrap();
        assert_eq!(res.text, "Submit");
        assert_eq!(res.source, "atspi:text");
        assert_eq!(desc_calls.load(Ordering::SeqCst), 0);

        // 3. Missing Text interface + empty Name falls back to Accessible.Description.
        let res = read_atspi_entry_text_with(
            ReadTextMode::Value,
            false,
            true,
            Duration::from_secs(1),
            || async { None },
            || async { None },
            || async { Some(String::new()) },
            || async { Some("Close active tab".into()) },
        )
        .await
        .unwrap();
        assert_eq!(res.text, "Close active tab");
        assert_eq!(res.source, "atspi:text");

        // 4. All sources absent/empty yields empty string.
        let res = read_atspi_entry_text_with(
            ReadTextMode::Value,
            false,
            true,
            Duration::from_secs(1),
            || async { None },
            || async { None },
            || async { None },
            || async { Some(String::new()) },
        )
        .await
        .unwrap();
        assert_eq!(res.text, "");
        assert_eq!(res.source, "atspi:text");

        // 5. Selection mode returns selected text and does not fall back to Name/Description.
        let res = read_atspi_entry_text_with(
            ReadTextMode::Selection,
            false,
            true,
            Duration::from_secs(1),
            || async { Some("highlighted".into()) },
            || async { unreachable!("Selection mode must not query full GetText") },
            || async { unreachable!("Selection mode must not query Accessible.Name") },
            || async { unreachable!("Selection mode must not query Accessible.Description") },
        )
        .await
        .unwrap();
        assert_eq!(res.text, "highlighted");
        assert_eq!(res.source, "atspi:selection");

        let empty_sel = read_atspi_entry_text_with(
            ReadTextMode::Selection,
            false,
            true,
            Duration::from_secs(1),
            || async { None },
            || async { Some("full value".into()) },
            || async { Some("Button Name".into()) },
            || async { Some("Button Desc".into()) },
        )
        .await
        .unwrap();
        assert_eq!(empty_sel.text, "");
        assert_eq!(empty_sel.source, "atspi:selection");

        // 6. Password redaction short-circuits both Value and Selection without calling D-Bus.
        for mode in [ReadTextMode::Value, ReadTextMode::Selection] {
            let redacted = read_atspi_entry_text_with(
                mode,
                true,
                true,
                Duration::from_secs(1),
                || async { unreachable!("redacted password must not query GetSelection") },
                || async { unreachable!("redacted password must not query GetText") },
                || async { unreachable!("redacted password must not query Name") },
                || async { unreachable!("redacted password must not query Description") },
            )
            .await
            .unwrap();
            assert_eq!(redacted.text, REDACTED_PASSWORD_TEXT);
            assert_eq!(redacted.source, "atspi:redacted");
        }

        // 7. With redact_passwords=false, password node text and selection are readable.
        let unredacted_val = read_atspi_entry_text_with(
            ReadTextMode::Value,
            true,
            false,
            Duration::from_secs(1),
            || async { None },
            || async { Some("s3cr3t".into()) },
            || async { None },
            || async { None },
        )
        .await
        .unwrap();
        assert_eq!(unredacted_val.text, "s3cr3t");
        assert_eq!(unredacted_val.source, "atspi:text");

        let unredacted_sel = read_atspi_entry_text_with(
            ReadTextMode::Selection,
            true,
            false,
            Duration::from_secs(1),
            || async { Some("s3c".into()) },
            || async { None },
            || async { None },
            || async { None },
        )
        .await
        .unwrap();
        assert_eq!(unredacted_sel.text, "s3c");
        assert_eq!(unredacted_sel.source, "atspi:selection");

        // 8. Stalled Name fallback is bounded by timeout and returns actionable ErrorCode::Timeout.
        let err = read_atspi_entry_text_with(
            ReadTextMode::Value,
            false,
            true,
            Duration::from_millis(30),
            || async { None },
            || async { None },
            std::future::pending::<Option<String>>,
            || async { None },
        )
        .await
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::Timeout);
        assert!(err.next.as_deref().is_some_and(|n| !n.is_empty()));
    }

    #[tokio::test]
    async fn select_atspi_read_target_with_resolves_focused_text_selection_passwords_and_budgets() {
        #[derive(Clone)]
        struct FakeNode {
            role: &'static str,
            name: Option<&'static str>,
            desc: Option<&'static str>,
            interfaces: Vec<&'static str>,
            states: Vec<u32>,
            text: Option<&'static str>,
            selected: Option<&'static str>,
            children: Vec<&'static str>,
        }

        let focused_bit = 1u32 << ATSPI_STATE_FOCUSED_BIT;
        let defunct_bit = 1u32 << ATSPI_STATE_DEFUNCT_BIT;

        let build_raw = |tree: &HashMap<&'static str, FakeNode>, id: &'static str| {
            tree.get(id).map(|n| RawAtSpiNode {
                raw_role: n.role.into(),
                name: n.name.map(str::to_string),
                desc: n.desc.map(str::to_string),
                interfaces: n.interfaces.iter().map(|s| (*s).to_string()).collect(),
                states: n.states.clone(),
                handle: n.children.clone(),
            })
        };

        // 1. Root frame with FOCUSED bit descends into children and picks the focused button over
        //    an earlier non-focused text field.
        let mut tree: HashMap<&'static str, FakeNode> = HashMap::new();
        tree.insert(
            "root",
            FakeNode {
                role: "frame",
                name: Some("Editor Window"),
                desc: None,
                interfaces: vec!["org.a11y.atspi.Accessible"],
                states: vec![focused_bit],
                text: None,
                selected: None,
                children: vec!["field", "defunct", "btn"],
            },
        );
        tree.insert(
            "field",
            FakeNode {
                role: "entry",
                name: Some("Title"),
                desc: None,
                interfaces: vec!["org.a11y.atspi.Text", "org.a11y.atspi.EditableText"],
                states: vec![],
                text: Some("Draft note"),
                selected: Some("Draft"),
                children: vec![],
            },
        );
        tree.insert(
            "defunct",
            FakeNode {
                role: "entry",
                name: Some("Gone"),
                desc: None,
                interfaces: vec!["org.a11y.atspi.Text"],
                states: vec![focused_bit | defunct_bit],
                text: Some("stale"),
                selected: Some("stale"),
                children: vec![],
            },
        );
        tree.insert(
            "btn",
            FakeNode {
                role: "push button",
                name: Some("Save"),
                desc: Some("Save document"),
                interfaces: vec!["org.a11y.atspi.Accessible", "org.a11y.atspi.Action"],
                states: vec![focused_bit],
                text: None,
                selected: None,
                children: vec![],
            },
        );

        let target = select_atspi_read_target_with(
            "root",
            ReadTextMode::Value,
            true,
            WINDOW_READ_TEXT_MAX_NODES,
            Duration::from_secs(1),
            |id| {
                let raw = build_raw(&tree, id);
                async move { raw }
            },
            |id| {
                let txt = tree.get(id).and_then(|n| n.text).map(str::to_string);
                async move { txt }
            },
            |id| {
                let sel = tree.get(id).and_then(|n| n.selected).map(str::to_string);
                async move { sel }
            },
            |children| async move { children },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(target.node, "btn");
        assert_eq!(target.name.as_deref(), Some("Save"));
        assert!(!target.has_text);

        // 2. Without a focused descendant, Value mode picks the first non-empty text control
        //    with prefetched text; Selection mode picks the first non-empty selected text node.
        tree.get_mut("btn").unwrap().states.clear();
        let target_val = select_atspi_read_target_with(
            "root",
            ReadTextMode::Value,
            true,
            WINDOW_READ_TEXT_MAX_NODES,
            Duration::from_secs(1),
            |id| {
                let raw = build_raw(&tree, id);
                async move { raw }
            },
            |id| {
                let txt = tree.get(id).and_then(|n| n.text).map(str::to_string);
                async move { txt }
            },
            |id| {
                let sel = tree.get(id).and_then(|n| n.selected).map(str::to_string);
                async move { sel }
            },
            |children| async move { children },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(target_val.node, "field");
        assert_eq!(target_val.prefetched_text.as_deref(), Some("Draft note"));

        let target_sel = select_atspi_read_target_with(
            "root",
            ReadTextMode::Selection,
            true,
            WINDOW_READ_TEXT_MAX_NODES,
            Duration::from_secs(1),
            |id| {
                let raw = build_raw(&tree, id);
                async move { raw }
            },
            |id| {
                let txt = tree.get(id).and_then(|n| n.text).map(str::to_string);
                async move { txt }
            },
            |id| {
                let sel = tree.get(id).and_then(|n| n.selected).map(str::to_string);
                async move { sel }
            },
            |children| async move { children },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(target_sel.node, "field");
        assert_eq!(target_sel.prefetched_text.as_deref(), Some("Draft"));

        // 3. Focused password field in Selection mode returns immediately without probing
        //    GetSelection; unfocused password field never probes GetText/GetSelection when
        //    redact_passwords=true.
        let mut pw_tree: HashMap<&'static str, FakeNode> = HashMap::new();
        pw_tree.insert(
            "root",
            FakeNode {
                role: "dialog",
                name: Some("Unlock"),
                desc: None,
                interfaces: vec!["org.a11y.atspi.Accessible"],
                states: vec![],
                text: None,
                selected: None,
                children: vec!["pw"],
            },
        );
        pw_tree.insert(
            "pw",
            FakeNode {
                role: "password text",
                name: Some("Password"),
                desc: None,
                interfaces: vec!["org.a11y.atspi.Text", "org.a11y.atspi.EditableText"],
                states: vec![focused_bit],
                text: Some("s3cr3t"),
                selected: Some("s3c"),
                children: vec![],
            },
        );

        let mut pw_sel_probed = 0usize;
        let pw_sel_target = select_atspi_read_target_with(
            "root",
            ReadTextMode::Selection,
            true,
            WINDOW_READ_TEXT_MAX_NODES,
            Duration::from_secs(1),
            |id| {
                let raw = build_raw(&pw_tree, id);
                async move { raw }
            },
            |_| async { unreachable!("Selection mode must not call fetch_text") },
            |_| {
                pw_sel_probed += 1;
                async { Some("s3c".into()) }
            },
            |children| async move { children },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(pw_sel_target.node, "pw");
        assert!(pw_sel_target.is_password);
        assert_eq!(pw_sel_probed, 0);

        // Unfocused password field (only text control in dialog) is chosen as redacted fallback
        // without querying GetText.
        pw_tree.get_mut("pw").unwrap().states.clear();
        let mut pw_text_probed = 0usize;
        let pw_unfocused = select_atspi_read_target_with(
            "root",
            ReadTextMode::Value,
            true,
            WINDOW_READ_TEXT_MAX_NODES,
            Duration::from_secs(1),
            |id| {
                let raw = build_raw(&pw_tree, id);
                async move { raw }
            },
            |_| {
                pw_text_probed += 1;
                async { Some("s3cr3t".into()) }
            },
            |_| async { None },
            |children| async move { children },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(pw_unfocused.node, "pw");
        assert!(pw_unfocused.is_password);
        assert!(pw_unfocused.prefetched_text.is_none());
        assert_eq!(pw_text_probed, 0);

        // Unfocused password followed by a non-password text field: never probes password
        // text/selection when redact_passwords=true, and picks the non-password text/selection.
        pw_tree.get_mut("root").unwrap().children = vec!["pw", "note"];
        pw_tree.insert(
            "note",
            FakeNode {
                role: "entry",
                name: Some("Note"),
                desc: None,
                interfaces: vec!["org.a11y.atspi.Text"],
                states: vec![],
                text: Some("public note"),
                selected: Some("public"),
                children: vec![],
            },
        );
        let mut pw_val_probes = 0usize;
        let prefer_non_pw_val = select_atspi_read_target_with(
            "root",
            ReadTextMode::Value,
            true,
            WINDOW_READ_TEXT_MAX_NODES,
            Duration::from_secs(1),
            |id| {
                let raw = build_raw(&pw_tree, id);
                async move { raw }
            },
            |id| {
                if id == "pw" {
                    pw_val_probes += 1;
                }
                let txt = pw_tree.get(id).and_then(|n| n.text).map(str::to_string);
                async move { txt }
            },
            |_| async { None },
            |children| async move { children },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(prefer_non_pw_val.node, "note");
        assert_eq!(
            prefer_non_pw_val.prefetched_text.as_deref(),
            Some("public note")
        );
        assert_eq!(pw_val_probes, 0);

        let mut pw_sel_probes = 0usize;
        let prefer_non_pw_sel = select_atspi_read_target_with(
            "root",
            ReadTextMode::Selection,
            true,
            WINDOW_READ_TEXT_MAX_NODES,
            Duration::from_secs(1),
            |id| {
                let raw = build_raw(&pw_tree, id);
                async move { raw }
            },
            |_| async { None },
            |id| {
                if id == "pw" {
                    pw_sel_probes += 1;
                }
                let sel = pw_tree.get(id).and_then(|n| n.selected).map(str::to_string);
                async move { sel }
            },
            |children| async move { children },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(prefer_non_pw_sel.node, "note");
        assert_eq!(prefer_non_pw_sel.prefetched_text.as_deref(), Some("public"));
        assert_eq!(pw_sel_probes, 0);

        // 4. Node budget halts BFS cleanly and falls back to root without visiting excess nodes.
        let mut visited_ids = Vec::new();
        let capped = select_atspi_read_target_with(
            "root",
            ReadTextMode::Value,
            true,
            1,
            Duration::from_secs(1),
            |id| {
                visited_ids.push(id);
                let raw = build_raw(&tree, id);
                async move { raw }
            },
            |_| async { unreachable!("budget=1 must not inspect descendants") },
            |_| async { unreachable!() },
            |_| async { unreachable!("budget=1 must not fetch root children") },
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(capped.node, "root");
        assert_eq!(capped.name.as_deref(), Some("Editor Window"));
        assert_eq!(visited_ids, vec!["root"]);

        // 5. Stalled root node fetch times out with ErrorCode::Timeout and Next hint.
        let timeout_err = select_atspi_read_target_with(
            "root",
            ReadTextMode::Value,
            true,
            WINDOW_READ_TEXT_MAX_NODES,
            Duration::from_millis(30),
            |_| std::future::pending::<Option<RawAtSpiNode<Vec<&'static str>>>>(),
            |_| async { None },
            |_| async { None },
            |_| async { Vec::new() },
        )
        .await
        .unwrap_err();
        assert_eq!(timeout_err.code, ErrorCode::Timeout);
        assert!(timeout_err.next.as_deref().is_some_and(|n| !n.is_empty()));
    }

    #[tokio::test]
    async fn run_atspi_window_read_with_covers_window_focused_redaction_and_errors() {
        let app = test_app_info("Editor");
        let fake_target = (
            ":1.50".to_string(),
            "/org/a11y/atspi/accessible/1".to_string(),
            app.clone(),
            Some("Doc".to_string()),
            Some(42u32),
        );

        // 1. Explicit window_id ("w42") focused button with no Text interface falls back to Name.
        let res_w42 = run_atspi_window_read_with(
            "w42",
            ReadTextMode::Value,
            true,
            Duration::from_secs(1),
            || async { Ok::<_, RpcError>(()) },
            |_| {
                let target = fake_target.clone();
                async move { Ok(Some(target)) }
            },
            |_, root| async move {
                Ok(Some(AtSpiReadTarget {
                    node: root,
                    is_password: false,
                    has_text: false,
                    name: Some("Apply".into()),
                    desc: Some("Apply settings".into()),
                    prefetched_text: None,
                }))
            },
            |_, _, _| async { unreachable!() },
            |_, _, _| async { unreachable!("has_text=false must skip Text.GetText") },
        )
        .await
        .unwrap();
        assert_eq!(res_w42.text, "Apply");
        assert_eq!(res_w42.source, "w42");

        // 2. Focused icon button with empty Name falls back to Description and returns "focused".
        let res_desc = run_atspi_window_read_with(
            "focused",
            ReadTextMode::Value,
            true,
            Duration::from_secs(1),
            || async { Ok::<_, RpcError>(()) },
            |_| {
                let target = fake_target.clone();
                async move { Ok(Some(target)) }
            },
            |_, root| async move {
                Ok(Some(AtSpiReadTarget {
                    node: root,
                    is_password: false,
                    has_text: false,
                    name: Some(String::new()),
                    desc: Some("Pin panel".into()),
                    prefetched_text: None,
                }))
            },
            |_, _, _| async { unreachable!() },
            |_, _, _| async { unreachable!() },
        )
        .await
        .unwrap();
        assert_eq!(res_desc.text, "Pin panel");
        assert_eq!(res_desc.source, "focused");

        // 3. Password redaction in both window ("w42") and "focused" paths preserves source and
        //    never invokes Text.GetText / Text.GetSelection; redact_passwords=false reads secret.
        for (source, mode) in [
            ("w42", ReadTextMode::Value),
            ("focused", ReadTextMode::Selection),
        ] {
            let redacted = run_atspi_window_read_with(
                source,
                mode,
                true,
                Duration::from_secs(1),
                || async { Ok::<_, RpcError>(()) },
                |_| {
                    let target = fake_target.clone();
                    async move { Ok(Some(target)) }
                },
                |_, root| async move {
                    Ok(Some(AtSpiReadTarget {
                        node: root,
                        is_password: true,
                        has_text: true,
                        name: Some("Password".into()),
                        desc: None,
                        prefetched_text: None,
                    }))
                },
                |_, _, _| async { unreachable!("redacted password must not fetch selection") },
                |_, _, _| async { unreachable!("redacted password must not fetch text") },
            )
            .await
            .unwrap();
            assert_eq!(redacted.text, REDACTED_PASSWORD_TEXT);
            assert_eq!(redacted.source, source);
        }

        let unredacted = run_atspi_window_read_with(
            "focused",
            ReadTextMode::Value,
            false,
            Duration::from_secs(1),
            || async { Ok::<_, RpcError>(()) },
            |_| {
                let target = fake_target.clone();
                async move { Ok(Some(target)) }
            },
            |_, root| async move {
                Ok(Some(AtSpiReadTarget {
                    node: root,
                    is_password: true,
                    has_text: true,
                    name: Some("Password".into()),
                    desc: None,
                    prefetched_text: None,
                }))
            },
            |_, _, _| async { None },
            |_, _, _| async { Some("top-secret".into()) },
        )
        .await
        .unwrap();
        assert_eq!(unredacted.text, "top-secret");
        assert_eq!(unredacted.source, "focused");

        // 4. AT-SPI2 bus unavailable returns actionable BackendError with Next hint.
        let unavail = run_atspi_window_read_with(
            "w42",
            ReadTextMode::Value,
            true,
            Duration::from_secs(1),
            || async {
                Err::<(), _>(RpcError::new(
                    ErrorCode::BackendError,
                    "session D-Bus unavailable",
                ))
            },
            |_| async { unreachable!() },
            |_, _| async { unreachable!() },
            |_, _, _| async { unreachable!() },
            |_, _, _| async { unreachable!() },
        )
        .await
        .unwrap_err();
        assert_eq!(unavail.code, ErrorCode::BackendError);
        assert!(unavail.next.as_deref().is_some_and(|n| !n.is_empty()));

        // 5. Missing AT-SPI2 target returns actionable NotFound with Next hint for both w{wid}
        //    and focused sources.
        let missing_win = run_atspi_window_read_with(
            "w42",
            ReadTextMode::Value,
            true,
            Duration::from_secs(1),
            || async { Ok::<_, RpcError>(()) },
            |_| async { Ok(None) },
            |_, _| async { unreachable!() },
            |_, _, _| async { unreachable!() },
            |_, _, _| async { unreachable!() },
        )
        .await
        .unwrap_err();
        assert_eq!(missing_win.code, ErrorCode::NotFound);
        assert!(missing_win.message.contains("w42"));
        assert!(missing_win.next.as_deref().is_some_and(|n| !n.is_empty()));

        let missing_focused = run_atspi_window_read_with(
            "focused",
            ReadTextMode::Selection,
            true,
            Duration::from_secs(1),
            || async { Ok::<_, RpcError>(()) },
            |_| async { Ok(None) },
            |_, _| async { unreachable!() },
            |_, _, _| async { unreachable!() },
            |_, _, _| async { unreachable!() },
        )
        .await
        .unwrap_err();
        assert_eq!(missing_focused.code, ErrorCode::NotFound);
        assert!(missing_focused.message.contains("focused"));
        assert!(
            missing_focused
                .next
                .as_deref()
                .is_some_and(|n| !n.is_empty())
        );
    }

    #[test]
    fn linux_ref_store_isolates_concurrent_session_outputs_without_cross_eviction() {
        let store = LinuxRefStore::new();
        let make_output = |name: &str, id: i64| desktop_core::SessionOutput {
            name: name.into(),
            monitor_id: Some(id),
            display_index: Some(0),
            workspace_id: Some(10 + id),
            workspace_name: Some(format!("{}", 10 + id)),
            bounds: Some(Rect {
                x: 1920.0 * id as f64,
                y: 0.0,
                width: 1920.0,
                height: 1080.0,
            }),
        };
        let make_entry = |ref_id: &str, app_name: &str, wid: u32| AtSpiRefEntry {
            ref_id: ref_id.into(),
            bus_name: format!(":1.{wid}"),
            object_path: format!("/org/a11y/atspi/accessible/{wid}"),
            app: AppInfo {
                name: app_name.into(),
                bundle_id: None,
                pid: Some(1000 + wid),
                path: None,
                running: true,
            },
            window_id: Some(wid),
            bounds: Some(Rect {
                x: 100.0,
                y: 100.0,
                width: 80.0,
                height: 28.0,
            }),
            actions: vec![ElementAction::Press],
            is_password: false,
            wayland_transform: None,
        };

        // Simulate 4 concurrent isolated workers (exceeding the default 3-slot LRU capacity).
        let mut refs_by_worker = Vec::new();
        for idx in 1..=4usize {
            let out = make_output(&format!("AD-worker-{idx}"), idx as i64);
            let _guard = desktop_core::enter_session_output_scope(Some(out));
            let start = store.alloc_ref_start(2);
            let ref_id = format!("@e{start}");
            store.insert(
                format!("snap-w{idx}"),
                HashMap::from([(
                    ref_id.clone(),
                    make_entry(&ref_id, &format!("Browser-{idx}"), idx as u32),
                )]),
            );
            refs_by_worker.push((format!("AD-worker-{idx}"), ref_id));
        }

        // Every worker's ref remains live (zero cross-eviction) and invisible to other workers.
        for (idx, (out_name, ref_id)) in refs_by_worker.iter().enumerate() {
            let _guard = desktop_core::enter_session_output_scope(Some(make_output(
                out_name,
                (idx + 1) as i64,
            )));
            let entry = store.get(ref_id).expect("own ref must remain valid");
            assert_eq!(entry.app.name, format!("Browser-{}", idx + 1));

            let (_, other_ref) = &refs_by_worker[(idx + 1) % refs_by_worker.len()];
            assert_eq!(
                store.get(other_ref).unwrap_err().code,
                ErrorCode::StaleRef,
                "worker must not resolve another session output's ref"
            );
        }

        // Primary unscoped session also cannot resolve isolated worker refs.
        assert_eq!(
            store.get(&refs_by_worker[0].1).unwrap_err().code,
            ErrorCode::StaleRef
        );

        // Removing worker 1's scope drops only worker 1's refs without touching workers 2..4.
        store.remove_scope("AD-worker-1");
        {
            let _guard =
                desktop_core::enter_session_output_scope(Some(make_output("AD-worker-1", 1)));
            assert_eq!(
                store.get(&refs_by_worker[0].1).unwrap_err().code,
                ErrorCode::StaleRef
            );
        }
        {
            let _guard =
                desktop_core::enter_session_output_scope(Some(make_output("AD-worker-2", 2)));
            assert_eq!(
                store.get(&refs_by_worker[1].1).unwrap().app.name,
                "Browser-2"
            );
        }
    }
}
