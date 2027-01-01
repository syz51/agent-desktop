use std::collections::{HashMap, VecDeque};
use std::ffi::c_void;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

use desktop_core::tree::{
    AxNodeData, DEFAULT_PRIMARY_FANOUT, RecordOutcome, SnapshotWalkBuilder, WalkBudget,
    is_clipped_sliver, is_decorative_container, is_label_inheriting_wrapper_role,
    is_primary_interactive_role,
};
use desktop_core::{FastFindResult, ResolvedRef, SnapshotRefLru};
use desktop_proto::{
    AppInfo, ElementAction, ErrorCode, FindMatch, FindParams, FocusMode, Point, ReadTextMode,
    ReadTextResult, Rect, RpcError, Snapshot, SnapshotParams, UiNode, WindowInfo,
    rendered_display_name,
};
use objc2_app_kit::{NSPasteboard, NSPasteboardTypeString};

use crate::ffi::{
    self, AXError, AXObserverRef, AXUIElementRef, CFArrayRef, CFRunLoopRef, CFStringRef, CFTypeRef,
    CGPoint, CGRect, CGSize, CfOwned, K_AX_COPY_MULTIPLE_ATTRIBUTE_OPTION_NONE,
    K_AX_ERROR_ATTRIBUTE_UNSUPPORTED, K_AX_ERROR_FAILURE, K_AX_ERROR_NO_VALUE,
    K_AX_ERROR_NOT_IMPLEMENTED, K_AX_ERROR_SUCCESS, K_AX_VALUE_CGPOINT_TYPE,
    K_AX_VALUE_CGRECT_TYPE, K_AX_VALUE_CGSIZE_TYPE, K_CF_NUMBER_FLOAT64_TYPE, cf_string,
    cf_to_bool, cf_to_f64, cf_to_string,
};
use crate::windows;

const DEFAULT_MAX_DEPTH: usize = 24;
const DEFAULT_MAX_NODES: usize = 250;
const FIND_MAX_DEPTH: usize = 16;
const FIND_MAX_VISITS: usize = 2_500;
const SNAPSHOT_BUDGET: Duration = Duration::from_millis(250);
/// Bounded per-element Accessibility messaging timeout applied to application, window, and
/// unpacked child elements so stalled renderers never inherit macOS's 6-second default.
const AX_ELEMENT_TIMEOUT_SECS: f32 = 0.5;
const WEB_AX_READY_MAX_WAIT: Duration = Duration::from_millis(600);
const WEB_AX_PROBE_MAX_DEPTH: usize = 16;
const WEB_AX_PROBE_MAX_NODES: usize = 192;
const MAX_WEB_AX_WAIT_ATTEMPTS: u8 = 2;
/// Bounded retry budget for live element bounds hydration (e.g., Electron elements right after
/// an initial `include_bounds=false` snapshot while renderer geometry settles).
const BOUNDS_RETRY_DELAY: Duration = Duration::from_millis(15);
const MAX_BOUNDS_RETRIES: usize = 1;

#[cfg(test)]
std::thread_local! {
    static RECORDED_TIMEOUTS: std::cell::RefCell<Option<Vec<(usize, f32)>>> =
        const { std::cell::RefCell::new(None) };
}

/// Thread-safe RAII wrapper over `AXUIElementRef`.
#[derive(Clone)]
pub struct AxElement(CfOwned);

impl AxElement {
    fn from_owned_bounded(owned: CfOwned) -> Self {
        let elem = Self(owned);
        elem.set_timeout(AX_ELEMENT_TIMEOUT_SECS);
        elem
    }

    pub fn system_wide() -> Self {
        // SAFETY: `AXUIElementCreateSystemWide` returns an owned +1 AXUIElementRef.
        let ptr = unsafe { ffi::AXUIElementCreateSystemWide() };
        // SAFETY: `ptr` is a newly created +1 AXUIElementRef (or null on failure).
        let owned = unsafe { CfOwned::from_owned(ptr.cast_const()) }
            .expect("AXUIElementCreateSystemWide returned null");
        Self(owned)
    }

    pub fn application(pid: i32) -> Self {
        // SAFETY: `AXUIElementCreateApplication` returns an owned +1 AXUIElementRef.
        let ptr = unsafe { ffi::AXUIElementCreateApplication(pid) };
        // SAFETY: `ptr` is a newly created +1 AXUIElementRef (or null on failure).
        let owned = unsafe { CfOwned::from_owned(ptr.cast_const()) }
            .expect("AXUIElementCreateApplication returned null");
        Self::from_owned_bounded(owned)
    }

    #[must_use]
    pub fn as_raw(&self) -> AXUIElementRef {
        self.0.as_mut_ptr()
    }

    pub fn set_timeout(&self, secs: f32) {
        // SAFETY: `self.as_raw()` is a valid retained AXUIElementRef.
        unsafe {
            ffi::AXUIElementSetMessagingTimeout(self.as_raw(), secs);
        }
        #[cfg(test)]
        RECORDED_TIMEOUTS.with(|slot| {
            if let Some(log) = slot.borrow_mut().as_mut() {
                log.push((self.as_raw() as usize, secs));
            }
        });
    }

    pub fn pid(&self) -> Option<i32> {
        let mut pid: i32 = 0;
        // SAFETY: `self.as_raw()` is valid and `pid` is a valid out pointer.
        let err = unsafe { ffi::AXUIElementGetPid(self.as_raw(), &mut pid) };
        (err == K_AX_ERROR_SUCCESS && pid > 0).then_some(pid)
    }

    pub fn copy_attr(&self, name: &str) -> Result<CfOwned, AXError> {
        let attr = cf_string(name);
        let mut value: CFTypeRef = ptr::null();
        // SAFETY: `self.as_raw()` and `attr` are valid CF refs; `value` receives a +1 ref on success.
        let err =
            unsafe { ffi::AXUIElementCopyAttributeValue(self.as_raw(), attr.as_ptr(), &mut value) };
        if err != K_AX_ERROR_SUCCESS {
            return Err(err);
        }
        // SAFETY: `value` is a newly created +1 CF object on `K_AX_ERROR_SUCCESS` (or null).
        unsafe { CfOwned::from_owned(value) }.ok_or(K_AX_ERROR_NO_VALUE)
    }

    pub fn string_attr(&self, name: &str) -> Option<String> {
        let val = self.copy_attr(name).ok()?;
        // SAFETY: `val` is a valid retained CFTypeRef.
        unsafe { cf_to_string(val.as_ptr()) }
    }

    pub fn bool_attr(&self, name: &str) -> Option<bool> {
        let val = self.copy_attr(name).ok()?;
        // SAFETY: `val` is a valid retained CFTypeRef.
        unsafe { cf_to_bool(val.as_ptr()) }
    }

    pub fn f64_attr(&self, name: &str) -> Option<f64> {
        let val = self.copy_attr(name).ok()?;
        // SAFETY: `val` is a valid retained CFTypeRef.
        unsafe { cf_to_f64(val.as_ptr()) }
    }

    pub fn set_f64_attr(&self, name: &str, value: f64) -> Result<(), AXError> {
        let attr = cf_string(name);
        // SAFETY: Creates an owned CFNumber wrapping `value`.
        let num = unsafe {
            CfOwned::from_owned(ffi::CFNumberCreate(
                ptr::null(),
                K_CF_NUMBER_FLOAT64_TYPE,
                (&value as *const f64).cast(),
            ))
        }
        .ok_or(K_AX_ERROR_FAILURE)?;
        // SAFETY: `self.as_raw()`, `attr`, and `num` are valid CF refs.
        let err = unsafe {
            ffi::AXUIElementSetAttributeValue(self.as_raw(), attr.as_ptr(), num.as_ptr())
        };
        if err == K_AX_ERROR_SUCCESS {
            Ok(())
        } else {
            Err(err)
        }
    }

    /// Fetch core snapshot attributes in a single `AXUIElementCopyMultipleAttributeValues` IPC
    /// round-trip (cutting 9-12 serial Mach IPCs per element down to 1), falling back to
    /// individual reads if the target app rejects batch queries.
    #[cfg(test)]
    pub fn read_node_attrs(&self, include_bounds: bool) -> BatchedNodeAttrs {
        self.read_node_attrs_batched(include_bounds, false)
    }

    /// Fetch core snapshot attributes (and optionally `AXChildren`) in a single
    /// `AXUIElementCopyMultipleAttributeValues` Mach IPC round-trip.
    pub fn read_node_attrs_batched(
        &self,
        include_bounds: bool,
        include_children: bool,
    ) -> BatchedNodeAttrs {
        let keys = cached_snapshot_attr_keys(include_bounds, include_children);
        let mut raw_values: CFArrayRef = ptr::null();
        // SAFETY: `self.as_raw()` and `keys` are valid retained CF refs; `raw_values` receives
        // an owned +1 CFArray on `K_AX_ERROR_SUCCESS`.
        let err = unsafe {
            ffi::AXUIElementCopyMultipleAttributeValues(
                self.as_raw(),
                keys.as_ptr(),
                K_AX_COPY_MULTIPLE_ATTRIBUTE_OPTION_NONE,
                &mut raw_values,
            )
        };
        let batch_result: Result<Option<BatchedNodeAttrs>, AXError> = if err == K_AX_ERROR_SUCCESS {
            // SAFETY: `raw_values` is an owned +1 CFArray on `K_AX_ERROR_SUCCESS` (or null).
            let parsed = unsafe { CfOwned::from_owned(raw_values) }.and_then(|arr| {
                let base_count = if include_bounds { 12 } else { 9 };
                let expected = base_count + isize::from(include_children);
                // SAFETY: `arr` is an owned CFArray returned by `AXUIElementCopyMultipleAttributeValues`.
                let count = unsafe { ffi::CFArrayGetCount(arr.as_ptr()) };
                if count < expected {
                    return None;
                }
                // SAFETY: Indices `0..expected` are in bounds; `cf_to_*`, `unpack_ax_bounds`,
                // `unpack_ax_frame`, and `unpack_ax_children` validate CFTypeIDs so
                // `kAXValueAXErrorType` placeholders cleanly yield `None`/`Vec::new()`.
                unsafe {
                    let get = |i: isize| ffi::CFArrayGetValueAtIndex(arr.as_ptr(), i);
                    let raw_role = cf_to_string(get(0)).unwrap_or_default();
                    let raw_subrole = cf_to_string(get(1));
                    let title = cf_to_string(get(2)).filter(|s| !s.trim().is_empty());
                    let label = cf_to_string(get(3))
                        .or_else(|| cf_to_string(get(4)))
                        .filter(|s| !s.trim().is_empty());
                    let value = cf_to_string(get(5)).filter(|s| !s.is_empty());
                    let focused = cf_to_bool(get(6)).unwrap_or(false);
                    let selected = cf_to_bool(get(7)).unwrap_or(false);
                    let enabled = cf_to_bool(get(8)).unwrap_or(true);
                    let bounds = if include_bounds {
                        resolve_bounds_once(
                            || unpack_ax_bounds(get(9), get(10)),
                            || unpack_ax_frame(get(11)),
                        )
                    } else {
                        None
                    };
                    let children = if include_children {
                        unpack_ax_children(get(base_count))
                    } else {
                        Vec::new()
                    };
                    Some(BatchedNodeAttrs {
                        raw_role,
                        raw_subrole,
                        title,
                        label,
                        value,
                        focused,
                        selected,
                        enabled,
                        bounds,
                        children,
                    })
                }
            });
            Ok(parsed)
        } else {
            Err(err)
        };

        resolve_batched_node_attrs(batch_result, || {
            // Fallback for apps that do not support `AXUIElementCopyMultipleAttributeValues`
            // or returned a truncated batch array.
            let raw_role = self.string_attr("AXRole").unwrap_or_default();
            let raw_subrole = self.string_attr("AXSubrole");
            let title = self.string_attr("AXTitle").filter(|s| !s.trim().is_empty());
            let label = self
                .string_attr("AXDescription")
                .or_else(|| self.string_attr("AXHelp"))
                .filter(|s| !s.trim().is_empty());
            let value = self.string_attr("AXValue").filter(|s| !s.is_empty());
            let focused = self.bool_attr("AXFocused").unwrap_or(false);
            let selected = self.bool_attr("AXSelected").unwrap_or(false);
            let enabled = self.bool_attr("AXEnabled").unwrap_or(true);
            let bounds = if include_bounds {
                self.bounds_once()
            } else {
                None
            };
            let children = if include_children {
                self.element_array_attr("AXChildren")
            } else {
                Vec::new()
            };
            BatchedNodeAttrs {
                raw_role,
                raw_subrole,
                title,
                label,
                value,
                focused,
                selected,
                enabled,
                bounds,
                children,
            }
        })
    }

    pub fn element_attr(&self, name: &str) -> Option<AxElement> {
        let val = self.copy_attr(name).ok()?;
        // SAFETY: Verify CFTypeID matches AXUIElement before wrapping.
        if unsafe { ffi::CFGetTypeID(val.as_ptr()) == ffi::AXUIElementGetTypeID() } {
            Some(Self::from_owned_bounded(val))
        } else {
            None
        }
    }

    pub fn element_array_attr(&self, name: &str) -> Vec<AxElement> {
        let Ok(arr) = self.copy_attr(name) else {
            return Vec::new();
        };
        // SAFETY: `arr` is a valid retained `CFTypeRef`.
        unsafe { unpack_ax_children(arr.as_ptr()) }
    }

    fn bounds_pos_size(&self) -> Option<Rect> {
        let pos_val = self.copy_attr("AXPosition").ok()?;
        let size_val = self.copy_attr("AXSize").ok()?;
        // SAFETY: `pos_val` and `size_val` are valid retained `CFTypeRef`s.
        unsafe { unpack_ax_bounds(pos_val.as_ptr(), size_val.as_ptr()) }
    }

    fn bounds_frame(&self) -> Option<Rect> {
        let frame_val = self.copy_attr("AXFrame").ok()?;
        // SAFETY: `frame_val` is a valid retained `CFTypeRef`.
        unsafe { unpack_ax_frame(frame_val.as_ptr()) }
    }

    /// Single-attempt bounds read (`AXPosition` + `AXSize`, falling back to `AXFrame`) without
    /// retry sleep; used during multi-element tree walks and window list scans.
    pub fn bounds_once(&self) -> Option<Rect> {
        resolve_bounds_once(|| self.bounds_pos_size(), || self.bounds_frame())
    }

    /// Read live screen bounds for an element, falling back from `AXPosition`/`AXSize` to
    /// `AXFrame` (`kAXValueCGRectType`) and performing one bounded 15 ms retry if the element is
    /// still live (`AXRole` IPC succeeds) yet its geometry has not yet hydrated (common right
    /// after Electron `include_bounds=false` snapshots).
    pub fn bounds(&self) -> Option<Rect> {
        resolve_bounds_with_retry(
            || self.bounds_pos_size(),
            || self.bounds_frame(),
            // Probe `AXRole` over IPC rather than `pid()`, since `AXUIElementGetPid` only reads
            // the local struct field and still returns `Some(pid)` on destroyed/stale elements.
            || self.string_attr("AXRole").is_some(),
            MAX_BOUNDS_RETRIES,
            || std::thread::sleep(BOUNDS_RETRY_DELAY),
        )
    }

    pub fn action_names(&self) -> Vec<String> {
        let mut arr_raw: CFArrayRef = ptr::null();
        // SAFETY: `arr_raw` receives an owned CFArray of CFString action names.
        let err = unsafe { ffi::AXUIElementCopyActionNames(self.as_raw(), &mut arr_raw) };
        if err != K_AX_ERROR_SUCCESS {
            return Vec::new();
        }
        let Some(arr) = (unsafe { CfOwned::from_owned(arr_raw) }) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        // SAFETY: `arr` is a valid CFArrayRef.
        unsafe {
            let count = ffi::CFArrayGetCount(arr.as_ptr());
            for i in 0..count {
                let item = ffi::CFArrayGetValueAtIndex(arr.as_ptr(), i);
                if let Some(name) = cf_to_string(item) {
                    out.push(name);
                }
            }
        }
        out
    }

    pub fn perform_action(&self, action: &str) -> Result<(), AXError> {
        let act = cf_string(action);
        // SAFETY: `self.as_raw()` and `act` are valid CF refs.
        let err = unsafe { ffi::AXUIElementPerformAction(self.as_raw(), act.as_ptr()) };
        if err == K_AX_ERROR_SUCCESS {
            Ok(())
        } else {
            Err(err)
        }
    }

    pub fn set_string_attr(&self, name: &str, value: &str) -> Result<(), AXError> {
        let attr = cf_string(name);
        let val = cf_string(value);
        // SAFETY: `self.as_raw()`, `attr`, and `val` are valid CF refs.
        let err = unsafe {
            ffi::AXUIElementSetAttributeValue(self.as_raw(), attr.as_ptr(), val.as_ptr())
        };
        if err == K_AX_ERROR_SUCCESS {
            Ok(())
        } else {
            Err(err)
        }
    }

    pub fn is_attr_settable(&self, name: &str) -> Option<bool> {
        let attr = cf_string(name);
        let mut settable: u8 = 0;
        // SAFETY: `self.as_raw()` and `attr` are valid CF refs and `settable` points to valid stack storage.
        let err = unsafe {
            ffi::AXUIElementIsAttributeSettable(self.as_raw(), attr.as_ptr(), &mut settable)
        };
        (err == K_AX_ERROR_SUCCESS).then_some(settable != 0)
    }

    pub fn set_bool_true(&self, name: &str) -> Result<(), AXError> {
        self.set_bool_attr(name, true)
    }

    pub fn set_bool_attr(&self, name: &str, value: bool) -> Result<(), AXError> {
        let attr = cf_string(name);
        // SAFETY: `kCFBooleanTrue` and `kCFBooleanFalse` are static CoreFoundation singletons.
        let cf_bool = unsafe {
            if value {
                ffi::kCFBooleanTrue
            } else {
                ffi::kCFBooleanFalse
            }
        };
        // SAFETY: `self.as_raw()`, `attr`, and `cf_bool` are valid CF refs.
        let err =
            unsafe { ffi::AXUIElementSetAttributeValue(self.as_raw(), attr.as_ptr(), cf_bool) };
        if err == K_AX_ERROR_SUCCESS {
            Ok(())
        } else {
            Err(err)
        }
    }

    pub fn set_position(&self, pos: Point) -> Result<(), AXError> {
        let cg_pt = CGPoint { x: pos.x, y: pos.y };
        // SAFETY: `AXValueCreate` returns an owned +1 `AXValueRef` encoding `cg_pt`.
        let raw = unsafe {
            ffi::AXValueCreate(K_AX_VALUE_CGPOINT_TYPE, (&raw const cg_pt).cast::<c_void>())
        };
        // SAFETY: `raw` is a newly created +1 owned CF object (or null on failure).
        let Some(val) = (unsafe { CfOwned::from_owned(raw) }) else {
            return Err(K_AX_ERROR_FAILURE);
        };
        let attr = cf_string("AXPosition");
        // SAFETY: `self.as_raw()`, `attr`, and `val` are valid CF refs.
        let err = unsafe {
            ffi::AXUIElementSetAttributeValue(self.as_raw(), attr.as_ptr(), val.as_ptr())
        };
        if err == K_AX_ERROR_SUCCESS {
            Ok(())
        } else {
            Err(err)
        }
    }

    pub fn set_size(&self, width: f64, height: f64) -> Result<(), AXError> {
        let cg_sz = CGSize { width, height };
        // SAFETY: `AXValueCreate` returns an owned +1 `AXValueRef` encoding `cg_sz`.
        let raw = unsafe {
            ffi::AXValueCreate(K_AX_VALUE_CGSIZE_TYPE, (&raw const cg_sz).cast::<c_void>())
        };
        // SAFETY: `raw` is a newly created +1 owned CF object (or null on failure).
        let Some(val) = (unsafe { CfOwned::from_owned(raw) }) else {
            return Err(K_AX_ERROR_FAILURE);
        };
        let attr = cf_string("AXSize");
        // SAFETY: `self.as_raw()`, `attr`, and `val` are valid CF refs.
        let err = unsafe {
            ffi::AXUIElementSetAttributeValue(self.as_raw(), attr.as_ptr(), val.as_ptr())
        };
        if err == K_AX_ERROR_SUCCESS {
            Ok(())
        } else {
            Err(err)
        }
    }
}

pub struct BatchedNodeAttrs {
    pub raw_role: String,
    pub raw_subrole: Option<String>,
    pub title: Option<String>,
    pub label: Option<String>,
    pub value: Option<String>,
    pub focused: bool,
    pub selected: bool,
    pub enabled: bool,
    pub bounds: Option<Rect>,
    pub children: Vec<AxElement>,
}

impl Default for BatchedNodeAttrs {
    fn default() -> Self {
        Self {
            raw_role: String::new(),
            raw_subrole: None,
            title: None,
            label: None,
            value: None,
            focused: false,
            selected: false,
            enabled: true,
            bounds: None,
            children: Vec::new(),
        }
    }
}

/// Decide whether an error returned by `AXUIElementCopyMultipleAttributeValues` warrants
/// falling back to individual `AXUIElementCopyAttributeValue` IPCs.
///
/// Only errors indicating that batched attribute queries are unsupported by the target app
/// (`kAXErrorNotImplemented = -25208`, `kAXErrorAttributeUnsupported = -25205`) fall back.
/// Terminal or timeout errors (`kAXErrorCannotComplete = -25204`,
/// `kAXErrorInvalidUIElement = -25202`, `kAXErrorAPIDisabled = -25211`,
/// `kAXErrorNoValue = -25212`, etc.) short-circuit immediately so a stalled or destroyed node
/// never multiplies a single timeout into 10-13 serial Mach IPCs.
#[must_use]
fn should_fallback_from_batch_ax_error(err: AXError) -> bool {
    matches!(
        err,
        K_AX_ERROR_NOT_IMPLEMENTED | K_AX_ERROR_ATTRIBUTE_UNSUPPORTED
    )
}

fn resolve_batched_node_attrs<T: Default>(
    batch_result: Result<Option<T>, AXError>,
    fallback: impl FnOnce() -> T,
) -> T {
    match batch_result {
        Ok(Some(attrs)) => attrs,
        Ok(None) => fallback(),
        Err(err) if should_fallback_from_batch_ax_error(err) => fallback(),
        Err(_) => T::default(),
    }
}

/// Unpack a borrowed `CFTypeRef` from `AXChildren` (or any `AXUIElement` array attribute) into
/// owned [`AxElement`] handles with a bounded [`AX_ELEMENT_TIMEOUT_SECS`] messaging timeout.
///
/// # Safety
/// `val` must be null or a valid `CFTypeRef`.
unsafe fn unpack_ax_children(val: CFTypeRef) -> Vec<AxElement> {
    if val.is_null() {
        return Vec::new();
    }
    // SAFETY: Verify `val` is a `CFArray` before reading its items; `kAXValueAXErrorType`
    // placeholders cleanly return an empty vector. Each valid `AXUIElementRef` item is retained
    // via `CfOwned::from_borrowed` and assigned a bounded messaging timeout.
    unsafe {
        if ffi::CFGetTypeID(val) != ffi::CFArrayGetTypeID() {
            return Vec::new();
        }
        let count = ffi::CFArrayGetCount(val);
        let ax_type = ffi::AXUIElementGetTypeID();
        let mut out = Vec::with_capacity(count.max(0) as usize);
        for i in 0..count {
            let item = ffi::CFArrayGetValueAtIndex(val, i);
            if !item.is_null()
                && ffi::CFGetTypeID(item) == ax_type
                && let Some(owned) = CfOwned::from_borrowed(item)
            {
                out.push(AxElement::from_owned_bounded(owned));
            }
        }
        out
    }
}

fn build_cf_string_array(names: &[&str]) -> CfOwned {
    let owned: Vec<CfOwned> = names.iter().map(|s| cf_string(s)).collect();
    let ptrs: Vec<CFTypeRef> = owned.iter().map(CfOwned::as_ptr).collect();
    // SAFETY: `ptrs` holds `ptrs.len()` valid CFStringRef pointers; `&raw const` passes the
    // opaque `kCFTypeArrayCallBacks` symbol address without creating a Rust reference.
    let arr = unsafe {
        ffi::CFArrayCreate(
            ptr::null(),
            ptrs.as_ptr(),
            ptrs.len() as ffi::CFIndex,
            (&raw const ffi::kCFTypeArrayCallBacks).cast(),
        )
    };
    // SAFETY: `arr` is a newly created +1 CFArrayRef.
    unsafe { CfOwned::from_owned(arr) }.expect("CFArrayCreate failed")
}

fn cached_snapshot_attr_keys(include_bounds: bool, include_children: bool) -> &'static CfOwned {
    static NO_BOUNDS: OnceLock<CfOwned> = OnceLock::new();
    static WITH_BOUNDS: OnceLock<CfOwned> = OnceLock::new();
    static NO_BOUNDS_CHILDREN: OnceLock<CfOwned> = OnceLock::new();
    static WITH_BOUNDS_CHILDREN: OnceLock<CfOwned> = OnceLock::new();
    match (include_bounds, include_children) {
        (true, true) => WITH_BOUNDS_CHILDREN.get_or_init(|| {
            build_cf_string_array(&[
                "AXRole",
                "AXSubrole",
                "AXTitle",
                "AXDescription",
                "AXHelp",
                "AXValue",
                "AXFocused",
                "AXSelected",
                "AXEnabled",
                "AXPosition",
                "AXSize",
                "AXFrame",
                "AXChildren",
            ])
        }),
        (true, false) => WITH_BOUNDS.get_or_init(|| {
            build_cf_string_array(&[
                "AXRole",
                "AXSubrole",
                "AXTitle",
                "AXDescription",
                "AXHelp",
                "AXValue",
                "AXFocused",
                "AXSelected",
                "AXEnabled",
                "AXPosition",
                "AXSize",
                "AXFrame",
            ])
        }),
        (false, true) => NO_BOUNDS_CHILDREN.get_or_init(|| {
            build_cf_string_array(&[
                "AXRole",
                "AXSubrole",
                "AXTitle",
                "AXDescription",
                "AXHelp",
                "AXValue",
                "AXFocused",
                "AXSelected",
                "AXEnabled",
                "AXChildren",
            ])
        }),
        (false, false) => NO_BOUNDS.get_or_init(|| {
            build_cf_string_array(&[
                "AXRole",
                "AXSubrole",
                "AXTitle",
                "AXDescription",
                "AXHelp",
                "AXValue",
                "AXFocused",
                "AXSelected",
                "AXEnabled",
            ])
        }),
    }
}

/// Unpack a borrowed `(AXPosition, AXSize)` pair into `Rect` when both are valid `AXValueRef`s.
///
/// # Safety
/// `pos_val` and `size_val` must be null or valid CFTypeRefs.
unsafe fn unpack_ax_bounds(pos_val: CFTypeRef, size_val: CFTypeRef) -> Option<Rect> {
    if pos_val.is_null() || size_val.is_null() {
        return None;
    }
    let mut pt = CGPoint::default();
    let mut sz = CGSize::default();
    // SAFETY: Verify both values are AXValueRef before unpacking CGPoint/CGSize.
    unsafe {
        let ax_val_ty = ffi::AXValueGetTypeID();
        if ffi::CFGetTypeID(pos_val) != ax_val_ty || ffi::CFGetTypeID(size_val) != ax_val_ty {
            return None;
        }
        if !ffi::AXValueGetValue(
            pos_val,
            K_AX_VALUE_CGPOINT_TYPE,
            (&mut pt as *mut CGPoint).cast(),
        ) || !ffi::AXValueGetValue(
            size_val,
            K_AX_VALUE_CGSIZE_TYPE,
            (&mut sz as *mut CGSize).cast(),
        ) {
            return None;
        }
    }
    let rect = Rect {
        x: pt.x,
        y: pt.y,
        width: sz.width,
        height: sz.height,
    };
    rect.is_finite().then_some(rect)
}

/// Unpack a borrowed `AXFrame` `AXValueRef` (`kAXValueCGRectType`) into a finite `Rect`.
///
/// # Safety
/// `frame_val` must be null or a valid `CFTypeRef`.
unsafe fn unpack_ax_frame(frame_val: CFTypeRef) -> Option<Rect> {
    if frame_val.is_null() {
        return None;
    }
    let mut cg_rect = CGRect::default();
    // SAFETY: Caller guarantees `frame_val` is a valid non-null `CFTypeRef`; we check its
    // `CFTypeID` matches `AXValueGetTypeID()` before calling `AXValueGetValue` to unpack a
    // `CGRect` into our stack-allocated `cg_rect`.
    unsafe {
        if ffi::CFGetTypeID(frame_val) != ffi::AXValueGetTypeID() {
            return None;
        }
        if !ffi::AXValueGetValue(
            frame_val,
            K_AX_VALUE_CGRECT_TYPE,
            (&mut cg_rect as *mut CGRect).cast(),
        ) {
            return None;
        }
    }
    let rect = Rect {
        x: cg_rect.origin.x,
        y: cg_rect.origin.y,
        width: cg_rect.size.width,
        height: cg_rect.size.height,
    };
    rect.is_finite().then_some(rect)
}

fn resolve_bounds_once(
    mut read_pos_size: impl FnMut() -> Option<Rect>,
    mut read_frame: impl FnMut() -> Option<Rect>,
) -> Option<Rect> {
    match read_pos_size().filter(|r| r.is_finite()) {
        Some(rect) if !rect.is_empty() => Some(rect),
        pos_size => read_frame()
            .filter(|r| r.is_finite() && !r.is_empty())
            .or(pos_size),
    }
}

fn resolve_bounds_with_retry(
    mut read_pos_size: impl FnMut() -> Option<Rect>,
    mut read_frame: impl FnMut() -> Option<Rect>,
    mut is_alive: impl FnMut() -> bool,
    max_retries: usize,
    mut on_retry: impl FnMut(),
) -> Option<Rect> {
    let mut best = resolve_bounds_once(&mut read_pos_size, &mut read_frame);
    if best.as_ref().is_some_and(|r| !r.is_empty()) {
        return best;
    }
    if max_retries == 0 || !is_alive() {
        return best;
    }
    for _ in 0..max_retries {
        on_retry();
        let next = resolve_bounds_once(&mut read_pos_size, &mut read_frame);
        if next.as_ref().is_some_and(|r| !r.is_empty()) {
            return next;
        }
        if best.is_none() {
            best = next;
        }
    }
    best
}

/// Event-driven wait for an accessibility notification on `pid` (or the frontmost app),
/// returning immediately when a UI change fires or once `timeout` / `stop` expires.
pub fn wait_for_ui_event(pid: Option<u32>, timeout: Duration, stop: &AtomicBool) {
    if timeout.is_zero() || stop.load(Ordering::Acquire) {
        return;
    }
    if !crate::power::permissions().accessibility {
        std::thread::sleep(timeout.min(Duration::from_millis(40)));
        return;
    }
    let Some(target_pid) = pid
        .and_then(|p| i32::try_from(p).ok())
        .filter(|&p| p > 0)
        .or_else(windows::frontmost_pid)
    else {
        std::thread::sleep(timeout.min(Duration::from_millis(40)));
        return;
    };

    struct ObserverCtx {
        run_loop: CFRunLoopRef,
        triggered: AtomicBool,
    }

    unsafe extern "C" fn on_ax_event(
        _observer: AXObserverRef,
        _element: AXUIElementRef,
        _notification: CFStringRef,
        refcon: *mut c_void,
    ) {
        if refcon.is_null() {
            return;
        }
        // SAFETY: `refcon` points to the stack-pinned `ObserverCtx` for the duration of
        // `CFRunLoopRunInMode` on this exact thread; source is removed before `ctx` drops.
        let ctx = unsafe { &*(refcon.cast::<ObserverCtx>()) };
        ctx.triggered.store(true, Ordering::Release);
        unsafe {
            ffi::CFRunLoopStop(ctx.run_loop);
        }
    }

    let mut raw_obs: AXObserverRef = ptr::null_mut();
    // SAFETY: `on_ax_event` matches `AXObserverCallback`; `raw_obs` receives a +1 AXObserverRef.
    let err = unsafe { ffi::AXObserverCreate(target_pid, on_ax_event, &mut raw_obs) };
    let Some(observer) = (err == K_AX_ERROR_SUCCESS)
        .then(|| unsafe { CfOwned::from_owned(raw_obs.cast_const()) })
        .flatten()
    else {
        std::thread::sleep(timeout.min(Duration::from_millis(40)));
        return;
    };

    // SAFETY: `CFRunLoopGetCurrent()` returns the current thread's non-null run loop.
    let run_loop = unsafe { ffi::CFRunLoopGetCurrent() };
    let ctx = ObserverCtx {
        run_loop,
        triggered: AtomicBool::new(false),
    };
    // Shared raw pointer derived without `&mut` so concurrent reads of `ctx.triggered` and
    // callback writes via interior mutability (`AtomicBool`) satisfy Stacked Borrows.
    let refcon = (&raw const ctx).cast_mut().cast::<c_void>();

    let app_el = AxElement::application(target_pid);
    const NOTIFICATIONS: &[&str] = &[
        "AXCreated",
        "AXUIElementDestroyed",
        "AXTitleChanged",
        "AXValueChanged",
        "AXFocusedWindowChanged",
        "AXFocusedUIElementChanged",
        "AXWindowCreated",
        "AXLayoutChanged",
        "AXApplicationActivated",
        "AXApplicationDeactivated",
    ];

    /// RAII guard guaranteeing the run-loop source is detached and every notification is removed
    /// before `ctx` or `observer` can drop (even if a panic unwinds).
    struct ObserverCleanup<'a> {
        observer: &'a CfOwned,
        app_el: &'a AxElement,
        run_loop: CFRunLoopRef,
        source: Option<ffi::CFRunLoopSourceRef>,
        added: Vec<CfOwned>,
    }

    impl Drop for ObserverCleanup<'_> {
        fn drop(&mut self) {
            if let Some(source) = self.source.take() {
                // SAFETY: `source` was attached to `self.run_loop` in `kCFRunLoopDefaultMode`.
                unsafe {
                    ffi::CFRunLoopRemoveSource(self.run_loop, source, ffi::kCFRunLoopDefaultMode);
                }
            }
            for cf_name in &self.added {
                // SAFETY: Matches every notification successfully registered on `self.observer`.
                unsafe {
                    ffi::AXObserverRemoveNotification(
                        self.observer.as_mut_ptr(),
                        self.app_el.as_raw(),
                        cf_name.as_ptr(),
                    );
                }
            }
        }
    }

    let mut cleanup = ObserverCleanup {
        observer: &observer,
        app_el: &app_el,
        run_loop,
        source: None,
        added: Vec::with_capacity(NOTIFICATIONS.len()),
    };
    for &name in NOTIFICATIONS {
        let cf_name = cf_string(name);
        // SAFETY: `observer`, `app_el`, `cf_name`, and `refcon` remain valid until `cleanup` drops.
        let rc = unsafe {
            ffi::AXObserverAddNotification(
                observer.as_mut_ptr(),
                app_el.as_raw(),
                cf_name.as_ptr(),
                refcon,
            )
        };
        if rc == K_AX_ERROR_SUCCESS {
            cleanup.added.push(cf_name);
        }
    }

    if cleanup.added.is_empty() {
        std::thread::sleep(timeout.min(Duration::from_millis(40)));
        return;
    }

    // SAFETY: `observer` is valid and `source` is borrowed from it until `observer` drops.
    let source = unsafe { ffi::AXObserverGetRunLoopSource(observer.as_mut_ptr()) };
    if source.is_null() {
        std::thread::sleep(timeout.min(Duration::from_millis(40)));
        return;
    }

    // SAFETY: Attach source to current thread's run loop; `cleanup` detaches it on all exits.
    unsafe {
        ffi::CFRunLoopAddSource(run_loop, source, ffi::kCFRunLoopDefaultMode);
    }
    cleanup.source = Some(source);

    let deadline = Instant::now().checked_add(timeout);
    while !ctx.triggered.load(Ordering::Acquire) && !stop.load(Ordering::Acquire) {
        let slice = match deadline {
            Some(dl) => {
                let now = Instant::now();
                if now >= dl {
                    break;
                }
                dl.saturating_duration_since(now)
                    .min(Duration::from_millis(50))
            }
            None => Duration::from_millis(50),
        };
        // SAFETY: Runs current thread's run loop in default mode, returning immediately when
        // `on_ax_event` fires or `slice` elapses.
        unsafe {
            ffi::CFRunLoopRunInMode(ffi::kCFRunLoopDefaultMode, slice.as_secs_f64(), 1);
        }
    }
}

#[derive(Clone)]
pub struct LiveRef {
    pub element: AxElement,
    pub role: String,
    pub app: AppInfo,
    pub window_id: Option<u32>,
    pub actions: Vec<ElementAction>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ManualAxState {
    /// Renderer `AXWebArea` populated for this PID; skip future waits.
    Ready,
    /// Number of readiness waits that timed out without seeing a populated `AXWebArea`.
    /// Capped at `MAX_WEB_AX_WAIT_ATTEMPTS` so non-web dialogs do not stall repeatedly.
    TimedOut(u8),
}

/// Live LRU store mapping `@eN` refs from the most recent snapshots to retained `AXUIElement`
/// handles, so inspecting another app does not immediately invalidate earlier `@eN` refs.
pub struct AxRefStore {
    seq: AtomicU64,
    refs: Mutex<SnapshotRefLru<LiveRef>>,
    /// Per-PID Chromium/Electron web-AX readiness state (evicted on process exit).
    manual_ax_state: Mutex<HashMap<i32, ManualAxState>>,
}

impl AxRefStore {
    #[must_use]
    pub fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            refs: Mutex::new(SnapshotRefLru::new()),
            manual_ax_state: Mutex::new(HashMap::new()),
        }
    }

    /// Returns `true` if `pid` should poll for Chromium/Electron `AXWebArea` readiness, evicting
    /// any previously tracked PIDs whose processes have exited.
    pub fn should_wait_for_web_ax(&self, pid: i32) -> bool {
        self.should_wait_for_web_ax_with(pid, ffi::is_pid_alive)
    }

    fn should_wait_for_web_ax_with(&self, pid: i32, is_alive: impl Fn(i32) -> bool) -> bool {
        let mut guard = self
            .manual_ax_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.retain(|&p, _| p == pid || is_alive(p));
        match guard.get(&pid).copied() {
            Some(ManualAxState::Ready) => false,
            Some(ManualAxState::TimedOut(n)) => n < MAX_WEB_AX_WAIT_ATTEMPTS,
            None => true,
        }
    }

    /// Record whether `wait_for_web_ax_ready` observed a populated `AXWebArea` for `pid`.
    pub fn record_web_ax_wait_outcome(&self, pid: i32, ready: bool) {
        self.record_web_ax_wait_outcome_with(pid, ready, ffi::is_pid_alive);
    }

    fn record_web_ax_wait_outcome_with(
        &self,
        pid: i32,
        ready: bool,
        is_alive: impl Fn(i32) -> bool,
    ) {
        let mut guard = self
            .manual_ax_state
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.retain(|&p, _| p == pid || is_alive(p));
        if ready {
            guard.insert(pid, ManualAxState::Ready);
        } else {
            let next = match guard.get(&pid).copied() {
                Some(ManualAxState::Ready) => return,
                Some(ManualAxState::TimedOut(n)) => n.saturating_add(1),
                None => 1,
            };
            guard.insert(pid, ManualAxState::TimedOut(next));
        }
    }

    pub fn next_snapshot_id(&self) -> String {
        let n = self.seq.fetch_add(1, Ordering::Relaxed) + 1;
        format!("s{n}")
    }

    pub fn alloc_ref_start(&self, count: usize) -> usize {
        self.refs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alloc_ref_start(count)
    }

    pub fn insert_snapshot(&self, snapshot_id: impl Into<String>, map: HashMap<String, LiveRef>) {
        self.refs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(snapshot_id, map);
    }

    pub fn alias_snapshot_refs(&self, snapshot_id: &str, aliases: &[(String, String)]) {
        self.refs
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .alias_refs(snapshot_id, aliases);
    }

    pub fn get(&self, ref_id: &str) -> Result<LiveRef, RpcError> {
        let mut guard = self.refs.lock().unwrap_or_else(|e| e.into_inner());
        guard.get(ref_id).cloned().ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::StaleRef,
                format!("unknown or expired element ref {ref_id:?}"),
                "Take a fresh snapshot or find call to obtain current @eN refs.",
            )
        })
    }

    pub fn resolve(&self, ref_id: &str) -> Result<ResolvedRef, RpcError> {
        let live = self.get(ref_id)?;
        // Probe live PID or role to confirm the underlying AX element is still alive.
        let alive = live.element.pid().is_some() || live.element.string_attr("AXRole").is_some();
        if !alive {
            return Err(RpcError::with_next(
                ErrorCode::StaleRef,
                format!("element {ref_id} is no longer valid in {}", live.app.name),
                "Take a fresh snapshot to inspect updated UI elements.",
            ));
        }
        let bounds = live.element.bounds();
        Ok(ResolvedRef {
            ref_id: ref_id.to_string(),
            app: live.app,
            window_id: live.window_id,
            bounds,
            actions: live.actions,
        })
    }
}

pub fn require_accessibility() -> Result<(), RpcError> {
    if !crate::power::permissions().accessibility {
        return Err(RpcError::with_next(
            ErrorCode::PermissionDenied,
            "Accessibility permission is not granted",
            "Grant Accessibility to AgentDesktop.app (or the host app running desktop) in System Settings > Privacy & Security.",
        ));
    }
    Ok(())
}

pub fn focused_app() -> Result<Option<AppInfo>, RpcError> {
    require_accessibility()?;
    let sys = AxElement::system_wide();
    sys.set_timeout(0.5);
    if let Some(app_el) = sys.element_attr("AXFocusedApplication")
        && let Some(pid) = app_el.pid()
        && let Some(app) = windows::running_app_for_pid(pid)
    {
        return Ok(Some(app));
    }
    Ok(windows::frontmost_app())
}

/// Result of classifying whether the currently focused macOS UI element accepts text input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FocusedInputState {
    /// An editable text input, rich-text editor, or terminal text area is focused.
    Editable,
    /// A known non-editable element (or desktop / no focused window) is focused.
    NotEditable,
    /// Editability could not be determined reliably (e.g., Accessibility unavailable, custom
    /// canvas terminal/editor without AX text attributes, or an unhydrated web/Electron view).
    #[default]
    Unknown,
}

/// Focused macOS application, window, and text-input editability metadata captured around
/// standalone dictation delivery.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FocusedTextTarget {
    pub app_name: Option<String>,
    pub bundle_id: Option<String>,
    pub window_title: Option<String>,
    pub input_state: FocusedInputState,
    pub focused_role: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct FocusedElementProbe {
    pub bundle_id: Option<String>,
    pub has_focused_window: bool,
    pub role: Option<String>,
    pub subrole: Option<String>,
    pub enabled: Option<bool>,
    pub editable: Option<bool>,
    pub has_editable_ancestor: bool,
    pub value_settable: Option<bool>,
    pub has_insertion_point: bool,
    pub is_web_engine: bool,
    pub web_ax_hydrated: bool,
}

fn is_non_text_value_role(role: &str) -> bool {
    matches!(
        role,
        "AXSlider"
            | "AXCheckBox"
            | "AXRadioButton"
            | "AXSwitch"
            | "AXPopUpButton"
            | "AXMenuButton"
            | "AXScrollBar"
            | "AXIncrementor"
            | "AXColorWell"
            | "AXSplitter"
            | "AXTabGroup"
            | "AXDisclosureTriangle"
            | "AXValueIndicator"
            | "AXMenuItem"
            | "AXLevelIndicator"
    )
}

fn is_known_terminal_or_canvas_editor(bundle_id: Option<&str>) -> bool {
    let Some(id) = bundle_id else {
        return false;
    };
    let lower = id.to_ascii_lowercase();
    lower.starts_with("com.mitchellh.ghostty")
        || lower.starts_with("org.alacritty")
        || lower.starts_with("net.kovidgoyal.kitty")
        || lower.starts_with("com.github.wez.wezterm")
        || lower.starts_with("dev.warp.warp")
        || lower.starts_with("dev.zed.zed")
        || lower.starts_with("org.gnu.emacs")
        || lower.starts_with("org.vim.macvim")
        || lower.starts_with("com.neovide.neovide")
        || lower.starts_with("com.sublimetext.")
        || lower.starts_with("com.jetbrains.")
        || lower.starts_with("com.googlecode.iterm2")
        || lower == "com.apple.terminal"
        || lower == "co.zeit.hyper"
        || lower.starts_with("com.raphaelamorim.rio")
}

/// Pure, deterministic classifier deciding whether a probed focused element accepts text input.
pub(crate) fn classify_focused_element(probe: &FocusedElementProbe) -> FocusedInputState {
    if let Some(role) = probe.role.as_deref() {
        if probe.enabled == Some(false) || probe.editable == Some(false) {
            return FocusedInputState::NotEditable;
        }
        if probe.editable == Some(true) || probe.has_editable_ancestor {
            return FocusedInputState::Editable;
        }
        if matches!(
            role,
            "AXTextField" | "AXTextArea" | "AXSearchField" | "AXComboBox" | "AXSecureTextField"
        ) || matches!(
            probe.subrole.as_deref(),
            Some("AXSearchField" | "AXSecureTextField" | "AXTextArea")
        ) {
            return FocusedInputState::Editable;
        }
        if probe.value_settable == Some(true) && !is_non_text_value_role(role) {
            return FocusedInputState::Editable;
        }
        if probe.has_insertion_point
            && matches!(
                role,
                "AXGroup" | "AXWebArea" | "AXDocument" | "AXGeneric" | "AXUnknown"
            )
        {
            return FocusedInputState::Editable;
        }

        if role == "AXWebArea" {
            // An unhydrated Chromium/Electron view may report its host `AXWebArea` before
            // `AXManualAccessibility` finishes populating child inputs; avoid false-positive
            // blocks until hydrated, while Safari/WebKit and hydrated Chromium report `AXWebArea`
            // reliably when page body (not an input) has focus.
            if probe.is_web_engine && !probe.web_ax_hydrated {
                return FocusedInputState::Unknown;
            }
            return FocusedInputState::NotEditable;
        }

        if matches!(
            role,
            "AXButton"
                | "AXCheckBox"
                | "AXRadioButton"
                | "AXSwitch"
                | "AXPopUpButton"
                | "AXMenuButton"
                | "AXMenu"
                | "AXMenuItem"
                | "AXMenuBar"
                | "AXMenuBarItem"
                | "AXToolbar"
                | "AXTabGroup"
                | "AXLink"
                | "AXImage"
                | "AXSlider"
                | "AXScrollBar"
                | "AXOutline"
                | "AXTable"
                | "AXList"
                | "AXRow"
                | "AXCell"
                | "AXColumn"
                | "AXBrowser"
                | "AXSplitter"
                | "AXDisclosureTriangle"
                | "AXProgressIndicator"
                | "AXBusyIndicator"
                | "AXStaticText"
                | "AXHeading"
                | "AXDockItem"
                | "AXDesktop"
                | "AXIconGroup"
                | "AXRadioGroup"
                | "AXIncrementor"
                | "AXColorWell"
                | "AXValueIndicator"
                | "AXLevelIndicator"
                | "AXRelevanceIndicator"
                | "AXRuler"
                | "AXMatte"
                | "AXGrowArea"
        ) {
            return FocusedInputState::NotEditable;
        }

        if matches!(
            role,
            "AXWindow"
                | "AXApplication"
                | "AXSheet"
                | "AXDialog"
                | "AXPopover"
                | "AXScrollArea"
                | "AXGroup"
                | "AXSplitGroup"
                | "AXLayoutArea"
                | "AXUnknown"
        ) {
            if is_known_terminal_or_canvas_editor(probe.bundle_id.as_deref()) {
                return FocusedInputState::Unknown;
            }
            if probe.is_web_engine
                && (matches!(role, "AXWindow" | "AXApplication")
                    || (!probe.web_ax_hydrated && matches!(role, "AXGroup" | "AXScrollArea")))
            {
                return FocusedInputState::Unknown;
            }
            return FocusedInputState::NotEditable;
        }

        return FocusedInputState::Unknown;
    }

    if probe.bundle_id.as_deref() == Some("com.apple.finder") || !probe.has_focused_window {
        return FocusedInputState::NotEditable;
    }
    if is_known_terminal_or_canvas_editor(probe.bundle_id.as_deref()) || probe.is_web_engine {
        return FocusedInputState::Unknown;
    }
    FocusedInputState::NotEditable
}

/// Inspect the currently focused macOS application, window title, and focused UI element to
/// determine whether an editable text input currently holds keyboard focus.
///
/// Always best-effort and fast (`<= 250 ms` AX timeout): never errors if Accessibility is
/// unavailable (returns frontmost app metadata with [`FocusedInputState::Unknown`]).
#[must_use]
pub fn inspect_focused_text_target() -> FocusedTextTarget {
    let mut app_info = windows::frontmost_app();
    if !crate::power::permissions().accessibility {
        return FocusedTextTarget {
            app_name: app_info.as_ref().map(|a| a.name.clone()),
            bundle_id: app_info.as_ref().and_then(|a| a.bundle_id.clone()),
            window_title: None,
            input_state: FocusedInputState::Unknown,
            focused_role: None,
        };
    }

    let sys = AxElement::system_wide();
    sys.set_timeout(0.25);

    let app_el = sys.element_attr("AXFocusedApplication").or_else(|| {
        app_info
            .as_ref()
            .and_then(|a| a.pid)
            .map(|pid| AxElement::application(pid as i32))
    });
    if let Some(ref el) = app_el {
        el.set_timeout(0.25);
        if let Some(pid) = el.pid()
            && let Some(running) = windows::running_app_for_pid(pid)
        {
            app_info = Some(running);
        }
    }

    let focused_win = app_el.as_ref().and_then(|el| {
        el.element_attr("AXFocusedWindow")
            .or_else(|| el.element_attr("AXMainWindow"))
    });
    let has_focused_window = focused_win.is_some();
    let window_title = focused_win.as_ref().and_then(|w| {
        w.set_timeout(0.25);
        w.string_attr("AXTitle")
            .map(|t| t.trim().to_string())
            .filter(|t| !t.is_empty())
    });

    let is_web_engine = app_info.as_ref().is_some_and(is_web_engine_app);
    let web_ax_hydrated = is_web_engine
        && app_el.as_ref().is_some_and(|a| {
            a.bool_attr("AXManualAccessibility").unwrap_or(false)
                || a.bool_attr("AXEnhancedUserInterface").unwrap_or(false)
        });

    let mut focused_el = sys.element_attr("AXFocusedUIElement").or_else(|| {
        app_el
            .as_ref()
            .and_then(|a| a.element_attr("AXFocusedUIElement"))
    });
    if is_web_engine && !web_ax_hydrated {
        let needs_web_ax = match focused_el.as_ref() {
            None => true,
            Some(el) => {
                el.set_timeout(0.25);
                matches!(
                    el.string_attr("AXRole").as_deref(),
                    None | Some(
                        "AXWindow" | "AXApplication" | "AXGroup" | "AXScrollArea" | "AXWebArea"
                    )
                )
            }
        };
        if needs_web_ax
            && let Some(ref app) = app_el
            && app.set_bool_true("AXManualAccessibility").is_ok()
            && let Some(refreshed) = sys
                .element_attr("AXFocusedUIElement")
                .or_else(|| app.element_attr("AXFocusedUIElement"))
        {
            focused_el = Some(refreshed);
        }
    }

    let probe = if let Some(el) = focused_el {
        el.set_timeout(0.25);
        let role = el.string_attr("AXRole");
        let subrole = el.string_attr("AXSubrole");
        let enabled = el.bool_attr("AXEnabled");
        let editable = el.bool_attr("AXEditable");
        let has_editable_ancestor = el.element_attr("AXEditableAncestor").is_some();
        let value_settable = el.is_attr_settable("AXValue");
        let has_insertion_point = el.copy_attr("AXInsertionPointLineNumber").is_ok();
        FocusedElementProbe {
            bundle_id: app_info.as_ref().and_then(|a| a.bundle_id.clone()),
            has_focused_window,
            role,
            subrole,
            enabled,
            editable,
            has_editable_ancestor,
            value_settable,
            has_insertion_point,
            is_web_engine,
            web_ax_hydrated,
        }
    } else {
        FocusedElementProbe {
            bundle_id: app_info.as_ref().and_then(|a| a.bundle_id.clone()),
            has_focused_window,
            is_web_engine,
            web_ax_hydrated,
            ..FocusedElementProbe::default()
        }
    };

    let input_state = classify_focused_element(&probe);
    FocusedTextTarget {
        app_name: app_info.as_ref().map(|a| a.name.clone()),
        bundle_id: app_info.as_ref().and_then(|a| a.bundle_id.clone()),
        window_title,
        input_state,
        focused_role: probe.role,
    }
}

fn raise_window_for_info_with<W>(
    candidates: Vec<W>,
    target_title: &str,
    target_bounds: Rect,
    title_of: impl FnMut(&W) -> Option<String>,
    bounds_of: impl FnMut(&W) -> Option<Rect>,
    mut perform_action: impl FnMut(&W, &str),
    mut set_bool_true: impl FnMut(&W, &str),
) -> bool {
    let Some(win) =
        pick_ax_window_for_info_with(candidates, target_title, target_bounds, title_of, bounds_of)
    else {
        return false;
    };
    perform_action(&win, "AXRaise");
    set_bool_true(&win, "AXMain");
    true
}

pub fn raise_window_for_info(win: &WindowInfo) -> bool {
    let Some(pid) = win
        .app
        .pid
        .and_then(|p| i32::try_from(p).ok())
        .filter(|&p| p > 0)
    else {
        return false;
    };
    let app = AxElement::application(pid);
    app.set_timeout(0.5);
    raise_window_for_info_with(
        app_ax_windows_with_timeout(&app),
        &win.title,
        win.bounds,
        |w| w.string_attr("AXTitle"),
        AxElement::bounds_once,
        |w, action| {
            let _ = w.perform_action(action);
        },
        |w, attr| {
            let _ = w.set_bool_true(attr);
        },
    )
}

/// Raise and make main the macOS window matching `window_id` via Accessibility (`AXRaise` +
/// `AXMain`), resolving its `AXWindow` from `CGWindowInfo` via [`pick_ax_window_for_info`].
/// Returns `true` if either `AXRaise` or `AXMain` succeeded.
pub(crate) fn raise_window_by_id(window_id: u32, app_query: Option<&str>) -> bool {
    if window_id == 0 {
        return false;
    }
    let find_win = |query: Option<&str>| {
        windows::windows(query)
            .ok()
            .and_then(|all| all.into_iter().find(|w| w.id == window_id))
    };
    let Some(win) = app_query
        .filter(|q| !q.trim().is_empty())
        .and_then(|q| find_win(Some(q)))
        .or_else(|| find_win(None))
    else {
        return false;
    };
    let Some(pid) = win.app.pid.filter(|&p| p > 0) else {
        return false;
    };
    let app_el = AxElement::application(pid as i32);
    let Some(ax_win) = pick_ax_window_for_info(&app_el, &win) else {
        return false;
    };
    let raised = ax_win.perform_action("AXRaise").is_ok();
    let mained = ax_win.set_bool_true("AXMain").is_ok();
    raised || mained
}

/// Apply `AXPosition` and/or `AXSize` with cross-display macOS WindowServer safeguards:
/// 1. Shrink first when moving a window that is larger than the requested target size, so macOS
///    does not clamp the move back onto the source display.
/// 2. Set `AXPosition` to the target global origin.
/// 3. Apply final `AXSize` if resizing.
/// 4. Re-read live bounds and re-apply `AXPosition` (and `AXSize`) once if macOS clamped the
///    first cross-display / mixed-DPI move at a display boundary.
fn apply_ax_window_geometry(
    current_bounds: Rect,
    position: Option<Point>,
    size: Option<(f64, f64)>,
    window_id: u32,
    mut set_pos: impl FnMut(Point) -> Result<(), AXError>,
    mut set_size: impl FnMut(f64, f64) -> Result<(), AXError>,
    mut read_bounds: impl FnMut() -> Option<Rect>,
) -> Result<Option<Rect>, RpcError> {
    if let (Some(_), Some((tw, th))) = (position, size)
        && current_bounds.is_finite()
        && (tw < current_bounds.width || th < current_bounds.height)
    {
        let pre_w = tw.min(current_bounds.width).max(1.0);
        let pre_h = th.min(current_bounds.height).max(1.0);
        let _ = set_size(pre_w, pre_h);
    }

    if let Some(pos) = position {
        set_pos(pos).map_err(|code| {
            RpcError::with_next(
                ErrorCode::BackendError,
                format!("failed to move window w{window_id} via Accessibility (AXError {code})"),
                "Ensure the window is movable (not fullscreen or modal) and Accessibility permission is granted.",
            )
        })?;
    }

    if let Some((tw, th)) = size {
        set_size(tw, th).map_err(|code| {
            RpcError::with_next(
                ErrorCode::BackendError,
                format!("failed to resize window w{window_id} via Accessibility (AXError {code})"),
                "Ensure the window is resizable (not fullscreen or fixed-size) and Accessibility permission is granted.",
            )
        })?;
    }

    let mut actual = read_bounds();
    let needs_retry = position.is_some()
        && actual.is_some_and(|b| {
            let pos_drift =
                position.is_some_and(|pos| (b.x - pos.x).abs() > 2.0 || (b.y - pos.y).abs() > 2.0);
            let size_drift = size
                .is_some_and(|(tw, th)| (b.width - tw).abs() > 2.0 || (b.height - th).abs() > 2.0);
            pos_drift || size_drift
        });
    if needs_retry {
        if let Some(pos) = position {
            let _ = set_pos(pos);
        }
        if let Some((tw, th)) = size {
            let _ = set_size(tw, th);
        }
        actual = read_bounds();
    }
    Ok(actual)
}

pub fn move_window(
    window_id: u32,
    position: Option<Point>,
    size: Option<(f64, f64)>,
    focus_mode: FocusMode,
) -> Result<(WindowInfo, bool), RpcError> {
    require_accessibility()?;
    let mut win = windows::windows(None)?
        .into_iter()
        .find(|w| w.id == window_id)
        .ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("window w{window_id} not found"),
                "Call list_windows to inspect currently open window IDs.",
            )
        })?;
    let pid = win.app.pid.ok_or_else(|| {
        RpcError::new(
            ErrorCode::NotFound,
            format!("{} has no active PID", win.app.name),
        )
    })? as i32;
    let app_el = AxElement::application(pid);
    app_el.set_timeout(0.5);
    let win_el = pick_ax_window_for_info(&app_el, &win).ok_or_else(|| {
        RpcError::with_next(
            ErrorCode::NotFound,
            format!(
                "accessibility window handle not found for w{window_id} ({})",
                win.app.name
            ),
            "Ensure the window is open on the current Space (not minimized) and Accessibility permission is granted.",
        )
    })?;
    win_el.set_timeout(0.5);

    // Temporarily disable AXEnhancedUserInterface while repositioning/resizing so Electron/Chromium
    // and Safari do not animate or ignore AXPosition/AXSize updates; restore unconditionally on exit.
    struct EnhancedUiGuard<'a> {
        app_el: &'a AxElement,
        restore: bool,
    }
    impl Drop for EnhancedUiGuard<'_> {
        fn drop(&mut self) {
            if self.restore {
                let _ = self.app_el.set_bool_attr("AXEnhancedUserInterface", true);
            }
        }
    }
    let was_enhanced = app_el.bool_attr("AXEnhancedUserInterface").unwrap_or(false);
    if was_enhanced {
        let _ = app_el.set_bool_attr("AXEnhancedUserInterface", false);
    }
    let enhanced_guard = EnhancedUiGuard {
        app_el: &app_el,
        restore: was_enhanced,
    };

    let updated_bounds = apply_ax_window_geometry(
        win.bounds,
        position,
        size,
        window_id,
        |pos| win_el.set_position(pos),
        |w, h| win_el.set_size(w, h),
        || win_el.bounds_once(),
    )?;
    drop(enhanced_guard);

    let used_background = focus_mode != FocusMode::Foreground;
    if !used_background {
        windows::activate_pid(pid);
        let _ = win_el.perform_action("AXRaise");
        let _ = win_el.set_bool_true("AXMain");
    }

    if let Some(b) = updated_bounds.filter(|r| !r.is_empty()) {
        win.bounds = b;
    } else if let Ok(all) = windows::windows(None)
        && let Some(fresh) = all.into_iter().find(|w| w.id == window_id)
    {
        win = fresh;
    }
    if let Ok(displays) = windows::displays() {
        win.display_index = displays
            .iter()
            .find(|d| d.bounds.contains(win.bounds.center()))
            .map(|d| d.index);
    }
    Ok((win, used_background))
}

struct ResolvedWindowTarget {
    root_el: AxElement,
    app: AppInfo,
    window_id: Option<u32>,
    window_title: Option<String>,
    window_bounds: Option<Rect>,
}

fn resolve_window_target(
    store: &AxRefStore,
    app_query: Option<&str>,
    window_id: Option<u32>,
    focus_mode: FocusMode,
    stop: &AtomicBool,
) -> Result<ResolvedWindowTarget, RpcError> {
    let (app, pid, app_el, window_id, window_title, target_win_bounds) = if let Some(wid) =
        window_id
    {
        let all = windows::windows(None)?;
        let w = all.into_iter().find(|w| w.id == wid).ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("window w{wid} not found"),
                "Call list_windows to see active window IDs.",
            )
        })?;
        let pid = w.app.pid.ok_or_else(|| {
            RpcError::new(
                ErrorCode::NotFound,
                format!("{} has no active PID", w.app.name),
            )
        })? as i32;
        if focus_mode == FocusMode::Foreground && windows::frontmost_pid() != Some(pid) {
            windows::activate_pid(pid);
        }
        let app_el = AxElement::application(pid);
        (
            w.app,
            pid,
            app_el,
            Some(w.id),
            Some(w.title),
            Some(w.bounds),
        )
    } else {
        let app = if let Some(query) = app_query {
            windows::find_app(query).ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("app {query:?} not found"),
                    "Pass a running app name or bundle ID, or open it first.",
                )
            })?
        } else {
            focused_app()?
                .ok_or_else(|| RpcError::new(ErrorCode::NotFound, "no focused application found"))?
        };
        let pid = app.pid.ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("{} is not running", app.name),
                "Open the app first with open_app.",
            )
        })? as i32;
        if app_query.is_some()
            && focus_mode == FocusMode::Foreground
            && windows::frontmost_pid() != Some(pid)
        {
            windows::activate_pid(pid);
        }
        let app_el = AxElement::application(pid);
        let preferred_hints = preferred_ax_window_hints(&app_el);
        let win = resolve_window_for_app(&app, &preferred_hints);
        (
            app,
            pid,
            app_el,
            win.as_ref().map(|w| w.id),
            win.as_ref().map(|w| w.title.clone()),
            win.as_ref().map(|w| w.bounds),
        )
    };

    // Enable manual accessibility for Chromium/Electron apps (safe no-op for native AppKit apps).
    // Check per-PID readiness state first so native AppKit apps and already-ready web engines do
    // not re-scan `<App>.app/Contents/Frameworks` on every snapshot/find/wait call.
    let manual_ok = app_el.set_bool_true("AXManualAccessibility").is_ok();
    let enhanced_ok = app_el.set_bool_true("AXEnhancedUserInterface").is_ok();
    if store.should_wait_for_web_ax(pid) {
        if manual_ok || (enhanced_ok && is_web_engine_app(&app)) {
            match wait_for_web_ax_ready(
                pid,
                &app_el,
                window_title.as_deref(),
                target_win_bounds,
                WEB_AX_READY_MAX_WAIT,
                stop,
            ) {
                WebAxWaitOutcome::Ready => store.record_web_ax_wait_outcome(pid, true),
                WebAxWaitOutcome::TimedOut => store.record_web_ax_wait_outcome(pid, false),
                WebAxWaitOutcome::Stopped => {}
            }
        } else {
            // Native non-web AppKit process: mark settled once so future snapshots skip disk checks.
            store.record_web_ax_wait_outcome(pid, true);
        }
    }

    // Pick the best AX window: match by bounds/title if known, else prefer real focused/main window.
    let root_el =
        pick_ax_window(&app_el, window_title.as_deref(), target_win_bounds).unwrap_or(app_el);
    let actual_title = root_el
        .string_attr("AXTitle")
        .filter(|s| !s.is_empty())
        .or(window_title);
    let actual_bounds = root_el.bounds_once().or(target_win_bounds);

    Ok(ResolvedWindowTarget {
        root_el,
        app,
        window_id,
        window_title: actual_title,
        window_bounds: actual_bounds,
    })
}

/// Take a fast, bounded Accessibility tree snapshot of a target window or app.
pub fn take_snapshot(
    store: &AxRefStore,
    params: &SnapshotParams,
    redact_passwords: bool,
    stop: &AtomicBool,
) -> Result<Snapshot, RpcError> {
    take_snapshot_inner(store, params, redact_passwords, stop, true)
}

/// Take an ephemeral Accessibility tree snapshot without inserting refs into `store`,
/// so internal settle polling never evicts caller-held `@eN` refs from the LRU cache.
pub fn take_snapshot_ephemeral(
    store: &AxRefStore,
    params: &SnapshotParams,
    redact_passwords: bool,
    stop: &AtomicBool,
) -> Result<Snapshot, RpcError> {
    take_snapshot_inner(store, params, redact_passwords, stop, false)
}

fn take_snapshot_inner(
    store: &AxRefStore,
    params: &SnapshotParams,
    redact_passwords: bool,
    stop: &AtomicBool,
    store_refs: bool,
) -> Result<Snapshot, RpcError> {
    require_accessibility()?;
    let start = Instant::now();

    // Optional subtree drilldown from an existing @eN ref.
    if let Some(root_ref) = &params.root_ref {
        let live = store.get(root_ref)?;
        return build_snapshot_from_root(
            store,
            live.element,
            live.app,
            params.window_id.or(live.window_id),
            None,
            None,
            params,
            redact_passwords,
            start,
            store_refs,
        );
    }

    let target = resolve_window_target(
        store,
        params.app.as_deref(),
        params.window_id,
        params.focus_mode,
        stop,
    )?;

    build_snapshot_from_root(
        store,
        target.root_el,
        target.app,
        target.window_id,
        target.window_title,
        target.window_bounds,
        params,
        redact_passwords,
        start,
        store_refs,
    )
    .map(|mut s| {
        if s.window_bounds.is_none() {
            s.window_bounds = target.window_bounds;
        }
        s
    })
}

struct FindNodeAttrs<N> {
    raw_role: String,
    raw_subrole: Option<String>,
    title: Option<String>,
    label: Option<String>,
    value: Option<String>,
    focused: bool,
    selected: bool,
    children: Vec<N>,
}

/// Pure, sans-IO round-robin BFS early-exit search core used by [`find_elements`].
#[allow(clippy::too_many_arguments)]
fn find_elements_with<N, FRead, FActions, FDeadline>(
    root: N,
    query: &str,
    role_filter: Option<&str>,
    limit: usize,
    redact_passwords: bool,
    mut read_node: FRead,
    mut read_actions: FActions,
    mut is_past_deadline: FDeadline,
) -> (Vec<(FindMatch, N)>, bool, usize)
where
    N: Clone,
    FRead: FnMut(&N, bool) -> FindNodeAttrs<N>,
    FActions: FnMut(&N, &str) -> Vec<ElementAction>,
    FDeadline: FnMut() -> bool,
{
    let q = query.trim().to_ascii_lowercase();
    let role_q = role_filter
        .map(|r| r.trim().to_ascii_lowercase())
        .filter(|r| !r.is_empty());
    let limit = limit.max(1);

    struct PendingFind<N> {
        el: N,
        depth: usize,
        path: Vec<String>,
        inherited_wrapper_label: Option<String>,
    }

    let mut cur_level: VecDeque<VecDeque<PendingFind<N>>> = VecDeque::new();
    let mut next_level: VecDeque<VecDeque<PendingFind<N>>> = VecDeque::new();
    let mut deferred: VecDeque<VecDeque<PendingFind<N>>> = VecDeque::new();
    let mut root_bucket = VecDeque::with_capacity(1);
    root_bucket.push_back(PendingFind {
        el: root,
        depth: 0,
        path: Vec::new(),
        inherited_wrapper_label: None,
    });
    cur_level.push_back(root_bucket);

    let pop_rr = |buckets: &mut VecDeque<VecDeque<PendingFind<N>>>| -> Option<PendingFind<N>> {
        while let Some(mut bucket) = buckets.pop_front() {
            if let Some(item) = bucket.pop_front() {
                if !bucket.is_empty() {
                    buckets.push_back(bucket);
                }
                return Some(item);
            }
        }
        None
    };

    let mut total_visited = 0usize;
    let mut truncated = false;
    let mut raw_matches: Vec<(FindMatch, N)> = Vec::new();

    while raw_matches.len() < limit {
        let next_item = if let Some(item) = pop_rr(&mut cur_level) {
            Some(item)
        } else if !next_level.is_empty() {
            cur_level = std::mem::take(&mut next_level);
            pop_rr(&mut cur_level)
        } else if !deferred.is_empty() {
            let mut remaining = VecDeque::new();
            while let Some(mut bucket) = deferred.pop_front() {
                let mut wave = VecDeque::new();
                for _ in 0..DEFAULT_PRIMARY_FANOUT {
                    if let Some(item) = bucket.pop_front() {
                        wave.push_back(item);
                    } else {
                        break;
                    }
                }
                if !wave.is_empty() {
                    cur_level.push_back(wave);
                }
                if !bucket.is_empty() {
                    remaining.push_back(bucket);
                }
            }
            deferred = remaining;
            pop_rr(&mut cur_level)
        } else {
            None
        };

        let Some(item) = next_item else {
            break;
        };
        if total_visited >= FIND_MAX_VISITS || is_past_deadline() {
            truncated = true;
            break;
        }
        total_visited += 1;

        let attrs = read_node(&item.el, item.depth < FIND_MAX_DEPTH);
        let role = normalize_role(&attrs.raw_role);
        let is_secure = attrs.raw_subrole.as_deref() == Some("AXSecureTextField")
            || attrs.raw_role == "AXSecureTextField";
        let value = if is_secure && redact_passwords {
            Some("[REDACTED]".into())
        } else {
            attrs.value
        };

        let decorative = is_decorative_container(
            item.depth,
            &role,
            attrs.title.as_deref(),
            attrs.label.as_deref(),
            value.as_deref(),
            attrs.focused,
            attrs.selected,
            &[],
        );

        if !decorative {
            let role_matches = role_q
                .as_deref()
                .is_none_or(|rf| role.to_ascii_lowercase().contains(rf));
            let has_own_text = attrs.title.as_deref().is_some_and(|s| !s.trim().is_empty())
                || attrs.label.as_deref().is_some_and(|s| !s.trim().is_empty())
                || value.as_deref().is_some_and(|s| !s.is_empty());
            let inherited_match = !has_own_text
                && is_primary_interactive_role(&role)
                && item
                    .inherited_wrapper_label
                    .as_deref()
                    .is_some_and(|lbl| lbl.contains(&q));
            let text_matches = q.is_empty()
                || attrs
                    .title
                    .as_deref()
                    .is_some_and(|t| t.to_ascii_lowercase().contains(&q))
                || attrs
                    .label
                    .as_deref()
                    .is_some_and(|l| l.to_ascii_lowercase().contains(&q))
                || value
                    .as_deref()
                    .is_some_and(|v| v.to_ascii_lowercase().contains(&q))
                || role.to_ascii_lowercase().contains(&q)
                || inherited_match;

            if role_matches && text_matches {
                let actions = if should_query_action_names(
                    item.depth,
                    &role,
                    attrs.title.as_deref(),
                    attrs.label.as_deref(),
                    value.as_deref(),
                    attrs.focused,
                    attrs.selected,
                ) {
                    read_actions(&item.el, &role)
                } else {
                    Vec::new()
                };
                let m = FindMatch {
                    ref_id: String::new(),
                    role: role.clone(),
                    title: attrs.title.clone(),
                    label: attrs.label.clone(),
                    value: value.clone(),
                    bounds: None,
                    actions,
                    path: item.path.clone(),
                };
                raw_matches.push((m, item.el.clone()));
                if raw_matches.len() >= limit {
                    break;
                }
            }
        }

        if item.depth < FIND_MAX_DEPTH && !attrs.children.is_empty() {
            let mut child_path = item.path;
            let next_inherited = if decorative {
                // Transparently pass an immediate wrapper label through anonymous decorative divs.
                item.inherited_wrapper_label
            } else {
                let own_display =
                    rendered_display_name(attrs.title.as_deref(), attrs.label.as_deref());
                let seg = own_display
                    .as_deref()
                    .map(|s| format!("{role}:{s}"))
                    .unwrap_or_else(|| role.clone());
                child_path.push(seg);
                if is_label_inheriting_wrapper_role(&role) {
                    own_display.map(|s| s.to_ascii_lowercase())
                } else {
                    None
                }
            };
            let mut primary = VecDeque::new();
            let mut overflow = VecDeque::new();
            for (offset, child) in attrs.children.into_iter().enumerate() {
                let pending = PendingFind {
                    el: child,
                    depth: item.depth + 1,
                    path: child_path.clone(),
                    inherited_wrapper_label: next_inherited.clone(),
                };
                if offset < DEFAULT_PRIMARY_FANOUT {
                    primary.push_back(pending);
                } else {
                    overflow.push_back(pending);
                }
            }
            if !primary.is_empty() {
                next_level.push_back(primary);
            }
            if !overflow.is_empty() {
                deferred.push_back(overflow);
            }
        }
    }

    (raw_matches, truncated, total_visited)
}

/// Fast early-exit Accessibility element search that uses single-IPC batched attribute+children
/// reads, skips `action_names()` on non-matching nodes, and stops immediately once `params.limit`
/// matches have been collected.
pub fn find_elements(
    store: &AxRefStore,
    params: &FindParams,
    redact_passwords: bool,
    stop: &AtomicBool,
) -> Result<FastFindResult, RpcError> {
    require_accessibility()?;
    let target = resolve_window_target(
        store,
        params.app.as_deref(),
        params.window_id,
        FocusMode::Background,
        stop,
    )?;

    let deadline = Instant::now() + SNAPSHOT_BUDGET;
    let (raw_matches, truncated, total_visited) = find_elements_with(
        target.root_el,
        &params.query,
        params.role.as_deref(),
        params.limit,
        redact_passwords,
        |el, include_children| {
            let a = el.read_node_attrs_batched(false, include_children);
            FindNodeAttrs {
                raw_role: a.raw_role,
                raw_subrole: a.raw_subrole,
                title: a.title,
                label: a.label,
                value: a.value,
                focused: a.focused,
                selected: a.selected,
                children: a.children,
            }
        },
        |el, role| map_actions(&el.action_names(), role),
        || Instant::now() >= deadline,
    );

    let emitted_nodes = raw_matches.len();
    let start_seq = store.alloc_ref_start(emitted_nodes.max(1));
    let mut refs = HashMap::with_capacity(emitted_nodes);
    let mut matches = Vec::with_capacity(emitted_nodes);
    for (idx, (mut m, el)) in raw_matches.into_iter().enumerate() {
        let ref_id = format!("@e{}", start_seq + idx);
        m.ref_id = ref_id.clone();
        let live = LiveRef {
            element: el,
            role: m.role.clone(),
            app: target.app.clone(),
            window_id: target.window_id,
            actions: m.actions.clone(),
        };
        refs.insert(ref_id, live);
        matches.push(m);
    }

    let snapshot_id = store.next_snapshot_id();
    // Never insert empty find results into SnapshotRefLru, so polling `Target::Query` or
    // `wait(exists)` with 0 matches cannot evict active `@eN` refs held by the caller.
    if !refs.is_empty() {
        store.insert_snapshot(snapshot_id.clone(), refs);
    }

    Ok(FastFindResult {
        snapshot_id,
        app: target.app,
        window_id: target.window_id,
        matches,
        truncated,
        total_nodes: total_visited,
        emitted_nodes,
    })
}

/// Minimum geometry for a window to count as a real primary/document window rather than a
/// degenerate tiny auxiliary placeholder (such as a `66x20` `"Window"` overlay left behind by
/// sheets or screen sharing) when a larger real window exists for the same app PID.
const MIN_PRIMARY_WINDOW_WIDTH: f64 = 120.0;
const MIN_PRIMARY_WINDOW_HEIGHT: f64 = 60.0;
const MIN_PRIMARY_WINDOW_AREA: f64 = 15_000.0;

#[derive(Debug, Clone)]
pub(crate) struct AxWindowHint {
    pub title: Option<String>,
    pub bounds: Option<Rect>,
}

fn is_tiny_auxiliary_window(bounds: Rect) -> bool {
    !bounds.is_finite()
        || bounds.width < MIN_PRIMARY_WINDOW_WIDTH
        || bounds.height < MIN_PRIMARY_WINDOW_HEIGHT
        || (bounds.width * bounds.height) < MIN_PRIMARY_WINDOW_AREA
}

pub(crate) fn preferred_ax_window_hints(app_el: &AxElement) -> Vec<AxWindowHint> {
    let mut hints = Vec::with_capacity(2);
    let focused = app_el.element_attr("AXFocusedWindow");
    let main = app_el.element_attr("AXMainWindow");
    if let Some(ref f) = focused {
        f.set_timeout(0.5);
        hints.push(AxWindowHint {
            title: f.string_attr("AXTitle").filter(|s| !s.is_empty()),
            bounds: f.bounds_once(),
        });
    }
    if let Some(ref m) = main
        && !focused.as_ref().is_some_and(|f| ax_elements_equal(f, m))
    {
        m.set_timeout(0.5);
        hints.push(AxWindowHint {
            title: m.string_attr("AXTitle").filter(|s| !s.is_empty()),
            bounds: m.bounds_once(),
        });
    }
    hints
}

fn resolve_window_for_app(app: &AppInfo, preferred_hints: &[AxWindowHint]) -> Option<WindowInfo> {
    let filter = app
        .bundle_id
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(&app.name);
    let wins = windows::windows(Some(filter)).ok()?;
    pick_primary_window(&wins, app.pid, preferred_hints).cloned()
}

pub(crate) fn pick_primary_window<'a>(
    wins: &'a [WindowInfo],
    pid: Option<u32>,
    preferred_ax: &[AxWindowHint],
) -> Option<&'a WindowInfo> {
    if wins.is_empty() {
        return None;
    }

    let pid_pool: Vec<&WindowInfo> = match pid {
        Some(target_pid) => {
            let matching: Vec<&WindowInfo> = wins
                .iter()
                .filter(|w| w.app.pid == Some(target_pid))
                .collect();
            if matching.is_empty() {
                wins.iter().collect()
            } else {
                matching
            }
        }
        None => wins.iter().collect(),
    };

    let real_layer0: Vec<&WindowInfo> = pid_pool
        .iter()
        .copied()
        .filter(|w| w.layer == 0 && !is_tiny_auxiliary_window(w.bounds))
        .collect();
    let real_any_layer: Vec<&WindowInfo> = if real_layer0.is_empty() {
        pid_pool
            .iter()
            .copied()
            .filter(|w| w.layer >= 0 && !is_tiny_auxiliary_window(w.bounds))
            .collect()
    } else {
        Vec::new()
    };
    let has_real_windows = !real_layer0.is_empty() || !real_any_layer.is_empty();
    let pool = if !real_layer0.is_empty() {
        real_layer0
    } else if !real_any_layer.is_empty() {
        real_any_layer
    } else {
        let layer0: Vec<&WindowInfo> = pid_pool.iter().copied().filter(|w| w.layer == 0).collect();
        if layer0.is_empty() { pid_pool } else { layer0 }
    };

    for hint in preferred_ax {
        // If real document windows exist, do not let a tiny auxiliary AXFocusedWindow/AXMainWindow
        // hint pull selection away from a real window.
        if has_real_windows && hint.bounds.is_some_and(is_tiny_auxiliary_window) {
            continue;
        }
        if let Some(hint_bounds) = hint.bounds.filter(|r| r.is_finite())
            && let Some(matched) = pool
                .iter()
                .enumerate()
                .filter_map(|(idx, &w)| {
                    if !w.bounds.is_finite() {
                        return None;
                    }
                    let dist = bounds_distance(w.bounds, hint_bounds);
                    if dist > WINDOW_BOUNDS_MATCH_TOLERANCE {
                        return None;
                    }
                    let title_mismatch = match hint.title.as_deref().filter(|t| !t.is_empty()) {
                        Some(t) if w.title == t => 0u8,
                        _ => 1u8,
                    };
                    Some((w, title_mismatch, dist, idx))
                })
                .min_by(|a, b| {
                    a.1.cmp(&b.1)
                        .then_with(|| a.2.total_cmp(&b.2))
                        .then_with(|| a.3.cmp(&b.3))
                })
                .map(|(w, _, _, _)| w)
        {
            return Some(matched);
        }
        if let Some(hint_title) = hint.title.as_deref().filter(|t| !t.is_empty())
            && let Some(&matched) = pool.iter().find(|w| w.title == hint_title)
        {
            return Some(matched);
        }
    }

    pool.iter()
        .copied()
        .find(|w| w.focused)
        .or_else(|| pool.first().copied())
}

/// Detect Chromium/Electron/CEF app bundles so `AXEnhancedUserInterface` readiness polling and
/// omnibox submit fallbacks only run for web-engine apps (never adding latency to native AppKit
/// apps like Finder/Notes/Terminal).
pub(crate) fn is_web_engine_app(app: &AppInfo) -> bool {
    if let Some(path) = app.path.as_deref().filter(|s| !s.is_empty())
        && has_web_engine_frameworks(Path::new(path))
    {
        return true;
    }
    app.bundle_id
        .as_deref()
        .is_some_and(is_known_chromium_bundle_id)
}

fn has_web_engine_frameworks(bundle_path: &Path) -> bool {
    let frameworks_dir = bundle_path.join("Contents/Frameworks");
    let Ok(entries) = std::fs::read_dir(&frameworks_dir) else {
        return false;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name_str) = name.to_str() else {
            continue;
        };
        if name_str == "Electron Framework.framework"
            || name_str == "Chromium Embedded Framework.framework"
            || name_str.ends_with("Helper (Renderer).app")
        {
            return true;
        }
        if name_str.ends_with(".framework")
            && entry
                .path()
                .join("Versions/Current/Helpers/chrome_crashpad_handler")
                .exists()
        {
            return true;
        }
    }
    false
}

fn is_known_chromium_bundle_id(bundle_id: &str) -> bool {
    let lower = bundle_id.to_ascii_lowercase();
    lower.starts_with("com.google.chrome")
        || lower.starts_with("org.chromium.")
        || lower.starts_with("net.imput.helium")
        || lower.starts_with("com.brave.browser")
        || lower.starts_with("com.microsoft.edgemac")
        || lower.starts_with("company.thebrowser.browser")
        || lower.starts_with("com.vivaldi.vivaldi")
        || lower.starts_with("com.operasoftware.opera")
        || lower.starts_with("com.electron.")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WebAxWaitOutcome {
    Ready,
    TimedOut,
    Stopped,
}

const WEB_AX_MIN_PROBE_INTERVAL: Duration = Duration::from_millis(20);

fn wait_for_web_ax_ready(
    pid: i32,
    app_el: &AxElement,
    title: Option<&str>,
    target_bounds: Option<Rect>,
    max_wait: Duration,
    stop: &AtomicBool,
) -> WebAxWaitOutcome {
    let deadline = Instant::now() + max_wait;
    let observe_pid = u32::try_from(pid).ok().filter(|&p| p > 0);
    loop {
        if stop.load(Ordering::Acquire) {
            return WebAxWaitOutcome::Stopped;
        }
        if let Some(win) = pick_ax_window(app_el, title, target_bounds)
            && window_has_populated_web_area(&win, deadline)
        {
            return WebAxWaitOutcome::Ready;
        }
        let wait_start = Instant::now();
        if wait_start >= deadline {
            return WebAxWaitOutcome::TimedOut;
        }
        let step = deadline
            .saturating_duration_since(wait_start)
            .min(Duration::from_millis(80));
        wait_for_ui_event(observe_pid, step, stop);
        if stop.load(Ordering::Acquire) {
            return WebAxWaitOutcome::Stopped;
        }
        // Debounce rapid bursty startup notifications so we do not thrash AXObserver creation and
        // full probe BFS loops sub-millisecond before the renderer populates AXWebArea.
        let elapsed = wait_start.elapsed();
        if elapsed < WEB_AX_MIN_PROBE_INTERVAL {
            let now = Instant::now();
            if now < deadline {
                let pad = (WEB_AX_MIN_PROBE_INTERVAL - elapsed)
                    .min(deadline.saturating_duration_since(now));
                std::thread::sleep(pad);
            }
        }
    }
}

/// Returns `true` once a Chromium/Electron window contains a populated `AXWebArea` subtree.
///
/// Uses a bounded BFS restricted to structural containers (excluding `AXTabGroup` and toolbars)
/// and checks `deadline` mid-walk so large tab strips or slow cold-starting renderers never starve
/// discovery or overrun `WEB_AX_READY_MAX_WAIT`.
fn window_has_populated_web_area(win: &AxElement, deadline: Instant) -> bool {
    window_has_populated_web_area_with(
        win.clone(),
        |el| el.string_attr("AXRole").unwrap_or_default(),
        |el| el.element_array_attr("AXChildren"),
        || Instant::now() >= deadline,
    )
}

fn window_has_populated_web_area_with<N, F, G, D>(
    root: N,
    mut role_of: F,
    mut children_of: G,
    mut is_past_deadline: D,
) -> bool
where
    F: FnMut(&N) -> String,
    G: FnMut(&N) -> Vec<N>,
    D: FnMut() -> bool,
{
    let mut queue = VecDeque::new();
    queue.push_back((root, 0usize));
    let mut visited = 0usize;

    while let Some((node, depth)) = queue.pop_front() {
        if visited >= WEB_AX_PROBE_MAX_NODES || is_past_deadline() {
            break;
        }
        visited += 1;

        let role = role_of(&node);
        if role == "AXWebArea" {
            if !children_of(&node).is_empty() {
                return true;
            }
            continue;
        }

        // Descend only through content containers; skip `AXTabGroup` and `AXToolbar` so dozens of
        // browser tabs or bookmark buttons cannot exhaust `WEB_AX_PROBE_MAX_NODES`.
        let descend = depth == 0
            || matches!(
                role.as_str(),
                "AXGroup"
                    | "AXSplitGroup"
                    | "AXScrollArea"
                    | "AXLayoutArea"
                    | "AXSheet"
                    | "AXDialog"
                    | "AXGeneric"
                    | "AXUnknown"
            );
        if descend && depth < WEB_AX_PROBE_MAX_DEPTH {
            for child in children_of(&node) {
                queue.push_back((child, depth + 1));
            }
        }
    }
    false
}

fn pick_ax_window(
    app_el: &AxElement,
    title: Option<&str>,
    target_bounds: Option<Rect>,
) -> Option<AxElement> {
    let mut ordered = Vec::new();
    let push_unique = |list: &mut Vec<AxElement>, el: AxElement| {
        if !list.iter().any(|existing| ax_elements_equal(existing, &el)) {
            el.set_timeout(0.5);
            list.push(el);
        }
    };
    if let Some(f) = app_el.element_attr("AXFocusedWindow") {
        push_unique(&mut ordered, f);
    }
    if let Some(m) = app_el.element_attr("AXMainWindow") {
        push_unique(&mut ordered, m);
    }
    for w in app_el.element_array_attr("AXWindows") {
        push_unique(&mut ordered, w);
    }
    pick_ax_window_with(
        ordered,
        title,
        target_bounds,
        |w| w.string_attr("AXTitle"),
        AxElement::bounds_once,
    )
}

fn pick_ax_window_with<W>(
    candidates: Vec<W>,
    title: Option<&str>,
    target_bounds: Option<Rect>,
    mut title_of: impl FnMut(&W) -> Option<String>,
    mut bounds_of: impl FnMut(&W) -> Option<Rect>,
) -> Option<W> {
    if candidates.is_empty() {
        return None;
    }

    let wanted_title = title.filter(|t| !t.is_empty());
    let finite_target = target_bounds.filter(|r| r.is_finite());
    let entries: Vec<(W, Option<String>, Option<Rect>)> = candidates
        .into_iter()
        .map(|w| {
            let t = title_of(&w).filter(|s| !s.is_empty());
            let b = bounds_of(&w).filter(|r| r.is_finite());
            (w, t, b)
        })
        .collect();

    if let Some(tb) = finite_target
        && let Some((best_idx, _, _, _)) = entries
            .iter()
            .enumerate()
            .filter_map(|(idx, (_, t, b))| {
                let rect = (*b)?;
                let dist = bounds_distance(rect, tb);
                if dist > WINDOW_BOUNDS_MATCH_TOLERANCE {
                    return None;
                }
                let title_mismatch = match wanted_title {
                    Some(wt) if t.as_deref() == Some(wt) => 0u8,
                    _ => 1u8,
                };
                Some((idx, title_mismatch, dist, idx))
            })
            .min_by(|a, b| {
                a.1.cmp(&b.1)
                    .then_with(|| a.2.total_cmp(&b.2))
                    .then_with(|| a.3.cmp(&b.3))
            })
    {
        return Some(entries.into_iter().nth(best_idx).unwrap().0);
    }

    let target_is_real = finite_target.is_some_and(|tb| !is_tiny_auxiliary_window(tb));
    if let Some(wt) = wanted_title
        && let Some(idx) = entries.iter().position(|(_, t, b)| {
            t.as_deref() == Some(wt) && !(target_is_real && b.is_some_and(is_tiny_auxiliary_window))
        })
    {
        return Some(entries.into_iter().nth(idx).unwrap().0);
    }

    if let Some(idx) = entries
        .iter()
        .position(|(_, _, b)| b.is_some_and(|r| !is_tiny_auxiliary_window(r)))
    {
        return Some(entries.into_iter().nth(idx).unwrap().0);
    }

    entries.into_iter().next().map(|(w, _, _)| w)
}

/// Returns `false` for nodes where `AXUIElementCopyActionNames` is guaranteed redundant
/// (anonymous structural wrappers, list markers, and unfocused/unselected static text/headings/
/// images), eliminating ~60-80% of serial Mach IPCs during Chromium/Electron tree walks.
#[must_use]
fn should_query_action_names(
    depth: usize,
    role: &str,
    title: Option<&str>,
    label: Option<&str>,
    value: Option<&str>,
    focused: bool,
    selected: bool,
) -> bool {
    if depth == 0 || focused || selected {
        return true;
    }
    if matches!(role, "listmarker" | "list_marker" | "text" | "heading") {
        return false;
    }
    let has_text = title.is_some_and(|s| !s.trim().is_empty())
        || label.is_some_and(|s| !s.trim().is_empty())
        || value.is_some_and(|s| !s.is_empty());
    has_text
        || !matches!(
            role,
            "image"
                | "group"
                | "generic"
                | "scrollarea"
                | "splitgroup"
                | "panel"
                | "filler"
                | "unknown"
                | "cell"
                | "table_cell"
        )
}

#[allow(clippy::too_many_arguments)]
fn build_snapshot_from_root(
    store: &AxRefStore,
    root_el: AxElement,
    app: AppInfo,
    window_id: Option<u32>,
    window_title: Option<String>,
    known_root_bounds: Option<Rect>,
    params: &SnapshotParams,
    redact_passwords: bool,
    start: Instant,
    store_refs: bool,
) -> Result<Snapshot, RpcError> {
    let max_depth = params.max_depth.unwrap_or(DEFAULT_MAX_DEPTH);
    let max_nodes = params.max_nodes.unwrap_or(DEFAULT_MAX_NODES);
    let root_bounds = known_root_bounds.or_else(|| root_el.bounds_once());
    // Start the tree-walk budget after any cold-start web-AX readiness wait and root bounds lookup
    // so waiting for a Chromium/Electron renderer never starves the walk itself (`elapsed_ms`
    // still uses `start`).
    let deadline = Instant::now() + SNAPSHOT_BUDGET;
    let fallback_root = UiNode {
        ref_id: "@e1".into(),
        role: "window".into(),
        subrole: None,
        title: window_title.clone(),
        label: None,
        value: None,
        bounds: root_bounds,
        enabled: true,
        focused: false,
        selected: false,
        actions: vec![],
        children: vec![],
    };

    let mut builder = SnapshotWalkBuilder::new(root_el, WalkBudget::new(max_depth, max_nodes));
    let fetch_bounds = params.include_bounds;

    while let Some(pending) = builder.next_pending() {
        if Instant::now() >= deadline {
            builder.mark_truncated();
            break;
        }
        let (el, meta) = pending.into_parts();
        let depth = meta.depth();

        // Single batched IPC call for scalar attributes + AXChildren (skipping AXPosition/AXSize
        // unless requested).
        let attrs = el.read_node_attrs_batched(fetch_bounds, true);
        let role = normalize_role(&attrs.raw_role);
        let subrole = attrs
            .raw_subrole
            .as_deref()
            .map(normalize_subrole)
            .filter(|s| !s.is_empty());

        let is_secure = attrs.raw_subrole.as_deref() == Some("AXSecureTextField")
            || attrs.raw_role == "AXSecureTextField";
        let value = if is_secure && redact_passwords {
            Some("[REDACTED]".into())
        } else {
            attrs.value
        };

        let clipped_sliver = is_clipped_sliver(depth, attrs.bounds, attrs.focused);
        let actions = if clipped_sliver
            || !should_query_action_names(
                depth,
                &role,
                attrs.title.as_deref(),
                attrs.label.as_deref(),
                value.as_deref(),
                attrs.focused,
                attrs.selected,
            ) {
            Vec::new()
        } else {
            map_actions(&el.action_names(), &role)
        };

        let decorative = clipped_sliver
            || is_decorative_container(
                depth,
                &role,
                attrs.title.as_deref(),
                attrs.label.as_deref(),
                value.as_deref(),
                attrs.focused,
                attrs.selected,
                &actions,
            );

        let (bounds, enabled, live_ref) = if decorative {
            // Preserve clipped sliver bounds so `SnapshotWalkBuilder::record_node` classifies
            // the element identically as decorative (spliced out, never emitted).
            let sliver_bounds = if clipped_sliver { attrs.bounds } else { None };
            (sliver_bounds, true, None)
        } else {
            let bounds = if fetch_bounds {
                if depth == 0 {
                    root_bounds.or(attrs.bounds)
                } else {
                    attrs.bounds
                }
            } else if depth == 0 {
                root_bounds
            } else {
                None
            };
            let live = LiveRef {
                element: el.clone(),
                role: role.clone(),
                app: app.clone(),
                window_id,
                actions: actions.clone(),
            };
            (bounds, attrs.enabled, Some(live))
        };

        let data = AxNodeData {
            role,
            subrole,
            title: attrs.title,
            label: attrs.label,
            value,
            bounds,
            enabled,
            focused: attrs.focused,
            selected: attrs.selected,
            actions,
        };

        match builder.record_node(meta, data, live_ref) {
            RecordOutcome::Expand(node_idx) => {
                builder.enqueue_children(node_idx, depth + 1, attrs.children);
            }
            RecordOutcome::CheckChildrenForTruncation => {
                if !attrs.children.is_empty() {
                    builder.mark_truncated();
                }
            }
            RecordOutcome::Done => {}
        }
    }

    let output = if store_refs {
        builder.finish_with_seq(fallback_root, |count| store.alloc_ref_start(count))
    } else {
        builder.finish_with_seq(fallback_root, |_| 1)
    };
    let snapshot_id = if store_refs {
        let id = store.next_snapshot_id();
        store.insert_snapshot(id.clone(), output.refs);
        id
    } else {
        "ephemeral".into()
    };

    Ok(Snapshot {
        snapshot_id,
        app,
        window_id,
        window_title,
        window_bounds: root_bounds,
        truncated: output.truncated,
        total_nodes: output.total_visited,
        emitted_nodes: output.emitted_nodes,
        elapsed_ms: start.elapsed().as_millis() as u64,
        root: output.root,
    })
}

fn normalize_role(raw: &str) -> String {
    match raw {
        "AXWindow" => "window",
        "AXApplication" => "application",
        "AXButton" => "button",
        "AXTextField" | "AXSearchField" | "AXSecureTextField" => "textfield",
        "AXTextArea" => "textarea",
        "AXStaticText" => "text",
        "AXCheckBox" => "checkbox",
        "AXRadioButton" => "radio",
        "AXPopUpButton" | "AXComboBox" | "AXMenuButton" => "popup",
        "AXTabGroup" => "tabgroup",
        "AXTab" => "tab",
        "AXToolbar" => "toolbar",
        "AXMenuBar" => "menubar",
        "AXMenu" => "menu",
        "AXMenuItem" | "AXMenuBarItem" => "menuitem",
        "AXList" => "list",
        "AXOutline" => "tree",
        "AXTable" => "table",
        "AXRow" => "row",
        "AXCell" => "cell",
        "AXLink" => "link",
        "AXImage" => "image",
        "AXSlider" => "slider",
        "AXSheet" | "AXDialog" => "dialog",
        "AXScrollArea" => "scrollarea",
        "AXSplitGroup" => "splitgroup",
        "AXWebArea" => "webarea",
        "AXGroup" => "group",
        "" => "unknown",
        other => other.strip_prefix("AX").unwrap_or(other),
    }
    .to_ascii_lowercase()
}

fn normalize_subrole(raw: &str) -> String {
    match raw {
        "AXSecureTextField" => "secure".into(),
        "AXSearchField" => "search".into(),
        "AXCloseButton" => "close".into(),
        "AXMinimizeButton" => "minimize".into(),
        "AXFullScreenButton" => "fullscreen".into(),
        "AXTabButton" => "tab".into(),
        _ => String::new(),
    }
}

fn map_actions(raw: &[String], role: &str) -> Vec<ElementAction> {
    let mut out = Vec::new();
    for a in raw {
        let mapped = match a.as_str() {
            "AXPress" => Some(ElementAction::Press),
            "AXConfirm" => Some(ElementAction::Confirm),
            "AXShowMenu" => Some(ElementAction::ShowMenu),
            "AXRaise" => Some(ElementAction::Raise),
            "AXIncrement" => Some(ElementAction::Increment),
            "AXDecrement" => Some(ElementAction::Decrement),
            _ => None,
        };
        if let Some(m) = mapped
            && !out.contains(&m)
        {
            out.push(m);
        }
    }
    if matches!(role, "textfield" | "textarea") && !out.contains(&ElementAction::SetValue) {
        out.push(ElementAction::SetValue);
    }
    out
}

const MACOS_MENU_NOT_FOUND_FALLBACK_NEXT: &str =
    "Check the exact menu bar item title (e.g. [\"File\", \"New Window\"]).";

#[allow(clippy::too_many_arguments)]
fn invoke_menu_nodes<T, FChildren, FTitle, FSubmenu, FEnabled, FPress>(
    app_name: &str,
    path: &[String],
    root: T,
    mut children_of: FChildren,
    mut title_of: FTitle,
    mut submenu_of: FSubmenu,
    mut enabled_of: FEnabled,
    mut press: FPress,
) -> Result<String, RpcError>
where
    FChildren: FnMut(&T) -> Vec<T>,
    FTitle: FnMut(&T) -> Option<String>,
    FSubmenu: FnMut(&T) -> Option<T>,
    FEnabled: FnMut(&T) -> Option<bool>,
    FPress: FnMut(&T) -> Result<(), RpcError>,
{
    let mut current_container = root;
    let mut last_item: Option<T> = None;

    for (idx, segment) in path.iter().enumerate() {
        let mut children = children_of(&current_container);
        let titles: Vec<String> = children
            .iter()
            .map(|child| title_of(child).unwrap_or_default())
            .collect();
        let matched_idx = desktop_core::menu::resolve_menu_segment(
            app_name,
            segment,
            titles.iter().map(String::as_str),
            MACOS_MENU_NOT_FOUND_FALLBACK_NEXT,
        )?;
        let item = children.swap_remove(matched_idx);
        if idx + 1 < path.len() {
            let sub = submenu_of(&item).ok_or_else(|| {
                RpcError::with_next(
                    ErrorCode::NotFound,
                    format!("menu item {segment:?} has no submenu in {app_name}"),
                    "Invoke this menu item directly without further path segments, or choose a submenu item.",
                )
            })?;
            current_container = sub;
        }
        last_item = Some(item);
    }

    let target = last_item.ok_or_else(|| RpcError::new(ErrorCode::InvalidInput, "empty path"))?;
    desktop_core::menu::ensure_menu_item_enabled(enabled_of(&target), app_name, path)?;
    press(&target)?;
    Ok(format!("invoked {} in {app_name}", path.join(" > ")))
}

/// Invoke a native macOS app menu-bar item directly via AX without visual menu animation.
pub fn invoke_menu(app_query: &str, path: &[String]) -> Result<String, RpcError> {
    require_accessibility()?;
    let app = windows::find_app(app_query).ok_or_else(|| {
        RpcError::new(ErrorCode::NotFound, format!("app {app_query:?} not found"))
    })?;
    let pid = app
        .pid
        .ok_or_else(|| RpcError::new(ErrorCode::NotFound, format!("{} is not running", app.name)))?
        as i32;
    let app_el = AxElement::application(pid);
    let menu_bar = app_el.element_attr("AXMenuBar").ok_or_else(|| {
        RpcError::new(
            ErrorCode::NotFound,
            format!("{} exposes no AXMenuBar", app.name),
        )
    })?;

    invoke_menu_nodes(
        &app.name,
        path,
        menu_bar,
        |container| container.element_array_attr("AXChildren"),
        |child| child.string_attr("AXTitle"),
        |item| {
            item.element_array_attr("AXChildren")
                .into_iter()
                .find(|c| c.string_attr("AXRole").as_deref() == Some("AXMenu"))
        },
        |target| target.bool_attr("AXEnabled"),
        |target| {
            target.perform_action("AXPress").map_err(|err| {
                RpcError::new(
                    ErrorCode::BackendError,
                    format!("AXPress on menu item failed (AXError {err})"),
                )
            })
        },
    )
}

/// Bounded BFS node cap and wall-clock budget when locating a text/selection target inside a
/// specific AX window.
const WINDOW_READ_TEXT_MAX_NODES: usize = 120;
const WINDOW_READ_TEXT_BUDGET: Duration = Duration::from_millis(500);
/// Maximum combined center + dimension delta (points) when matching a CGWindowInfo to an AXWindow
/// by bounds without a matching title.
const WINDOW_BOUNDS_MATCH_TOLERANCE: f64 = 24.0;

/// Write plain UTF-8 text directly to the macOS general pasteboard without stealing focus
/// or moving the cursor.
pub fn set_clipboard(text: &str) -> Result<(), RpcError> {
    let pb = NSPasteboard::generalPasteboard();
    pb.clearContents();
    let ns_text = objc2_foundation::NSString::from_str(text);
    // SAFETY: `NSPasteboardTypeString` is a static AppKit pasteboard type constant and `ns_text`
    // is a valid retained `NSString`.
    let ok = unsafe { pb.setString_forType(&ns_text, NSPasteboardTypeString) };
    if !ok {
        return Err(RpcError::new(
            ErrorCode::BackendError,
            "failed to write string to macOS NSPasteboard",
        ));
    }
    Ok(())
}

/// Read text directly from an AX element, window, focused selection, or system clipboard.
pub fn read_text(
    store: &AxRefStore,
    ref_id: Option<&str>,
    window_id: Option<u32>,
    mode: ReadTextMode,
    redact_passwords: bool,
) -> Result<ReadTextResult, RpcError> {
    match mode {
        ReadTextMode::Clipboard => {
            let pb = NSPasteboard::generalPasteboard();
            // SAFETY: `NSPasteboardTypeString` is a static AppKit pasteboard type constant.
            let text = unsafe { pb.stringForType(NSPasteboardTypeString) }
                .map(|s| s.to_string())
                .unwrap_or_default();
            Ok(ReadTextResult {
                text,
                source: "clipboard".into(),
            })
        }
        ReadTextMode::Selection | ReadTextMode::Value => {
            require_accessibility()?;
            let (el, source) = if let Some(r) = ref_id {
                (store.get(r)?.element, r.to_string())
            } else if let Some(wid) = window_id {
                let target = resolve_window_read_element(wid, mode)?;
                (target, format!("w{wid}"))
            } else {
                let sys = AxElement::system_wide();
                sys.set_timeout(0.5);
                let focused = sys.element_attr("AXFocusedUIElement").ok_or_else(|| {
                    RpcError::new(ErrorCode::NotFound, "no focused UI element found")
                })?;
                (focused, "focused".into())
            };
            let is_secure = is_secure_ax_element(&el);
            let text = extract_read_text(
                mode,
                is_secure,
                redact_passwords,
                || el.string_attr("AXSelectedText"),
                || {
                    el.string_attr("AXValue")
                        .or_else(|| el.string_attr("AXTitle"))
                        .or_else(|| el.string_attr("AXDescription"))
                },
            );
            Ok(ReadTextResult { text, source })
        }
    }
}

fn extract_read_text(
    mode: ReadTextMode,
    is_secure: bool,
    redact_passwords: bool,
    selected_text: impl FnOnce() -> Option<String>,
    value_text: impl FnOnce() -> Option<String>,
) -> String {
    if is_secure && redact_passwords {
        return "[REDACTED]".into();
    }
    match mode {
        ReadTextMode::Selection => selected_text().unwrap_or_default(),
        ReadTextMode::Value => value_text().unwrap_or_default(),
        ReadTextMode::Clipboard => unreachable!(),
    }
}

fn is_secure_ax_element(el: &AxElement) -> bool {
    el.string_attr("AXSubrole").as_deref() == Some("AXSecureTextField")
        || el.string_attr("AXRole").as_deref() == Some("AXSecureTextField")
}

fn ax_elements_equal(a: &AxElement, b: &AxElement) -> bool {
    // SAFETY: Both `a` and `b` hold valid retained `AXUIElementRef` (CFTypeRef) pointers.
    unsafe { ffi::CFEqual(a.as_raw().cast(), b.as_raw().cast()) != 0 }
}

fn app_ax_windows_with_timeout(app_el: &AxElement) -> Vec<AxElement> {
    let candidates = app_el.element_array_attr("AXWindows");
    for candidate in &candidates {
        candidate.set_timeout(0.5);
    }
    candidates
}

fn pick_ax_window_for_info(app_el: &AxElement, win: &WindowInfo) -> Option<AxElement> {
    pick_ax_window_for_info_with(
        app_ax_windows_with_timeout(app_el),
        &win.title,
        win.bounds,
        |w| w.string_attr("AXTitle"),
        AxElement::bounds_once,
    )
}

fn bounds_distance(a: Rect, b: Rect) -> f64 {
    let ca = a.center();
    let cb = b.center();
    (ca.x - cb.x).hypot(ca.y - cb.y) + (a.width - b.width).abs() + (a.height - b.height).abs()
}

fn pick_ax_window_for_info_with<W>(
    candidates: Vec<W>,
    target_title: &str,
    target_bounds: Rect,
    mut title_of: impl FnMut(&W) -> Option<String>,
    mut bounds_of: impl FnMut(&W) -> Option<Rect>,
) -> Option<W> {
    if candidates.is_empty() {
        return None;
    }

    let mut exact_title_matches = Vec::new();
    let mut others = Vec::new();
    if !target_title.is_empty() {
        for cand in candidates {
            if title_of(&cand).as_deref() == Some(target_title) {
                exact_title_matches.push(cand);
            } else {
                others.push(cand);
            }
        }
    } else {
        others = candidates;
    }

    if !exact_title_matches.is_empty() {
        if exact_title_matches.len() == 1 {
            return exact_title_matches.into_iter().next();
        }
        if !target_bounds.is_finite() {
            return exact_title_matches.into_iter().next();
        }
        return exact_title_matches
            .into_iter()
            .map(|w| {
                let dist = bounds_of(&w)
                    .filter(|r| r.is_finite())
                    .map(|r| bounds_distance(r, target_bounds))
                    .unwrap_or(f64::INFINITY);
                (w, dist)
            })
            .min_by(|(_, da), (_, db)| da.total_cmp(db))
            .map(|(w, _)| w);
    }

    // No exact title match (e.g. untitled window, no Screen Recording title, or title drift):
    // require a finite bounds match within tolerance so we never silently read a different window.
    if !target_bounds.is_finite() {
        return None;
    }
    others
        .into_iter()
        .filter_map(|w| {
            let rect = bounds_of(&w).filter(|r| r.is_finite())?;
            let dist = bounds_distance(rect, target_bounds);
            (dist <= WINDOW_BOUNDS_MATCH_TOLERANCE).then_some((w, dist))
        })
        .min_by(|(_, da), (_, db)| da.total_cmp(db))
        .map(|(w, _)| w)
}

fn resolve_window_read_element(wid: u32, mode: ReadTextMode) -> Result<AxElement, RpcError> {
    let win = windows::windows(None)?
        .into_iter()
        .find(|w| w.id == wid)
        .ok_or_else(|| {
            RpcError::with_next(
                ErrorCode::NotFound,
                format!("window w{wid} not found"),
                "Call list_windows to inspect currently open window IDs.",
            )
        })?;
    let pid = win.app.pid.ok_or_else(|| {
        RpcError::new(
            ErrorCode::NotFound,
            format!("window w{wid} has no owning process PID"),
        )
    })?;
    let app_el = AxElement::application(pid as i32);
    let ax_win = pick_ax_window_for_info(&app_el, &win).ok_or_else(|| {
        RpcError::with_next(
            ErrorCode::NotFound,
            format!("window w{wid} has no accessible AX window"),
            "The window may be minimized or on another Space.",
        )
    })?;
    ax_win.set_timeout(0.5);
    let app_focused = app_el.element_attr("AXFocusedUIElement");
    if let Some(ref focused) = app_focused {
        focused.set_timeout(0.5);
    }
    let deadline = Instant::now() + WINDOW_READ_TEXT_BUDGET;
    Ok(select_window_read_target_with(
        ax_win,
        app_focused,
        mode,
        |el, target_win| {
            !ax_elements_equal(el, target_win)
                && el
                    .element_attr("AXWindow")
                    .is_some_and(|w| ax_elements_equal(&w, target_win))
        },
        |el| el.string_attr("AXRole").unwrap_or_default(),
        |el| el.string_attr("AXSubrole"),
        |el| el.bool_attr("AXFocused").unwrap_or(false),
        |el| el.string_attr("AXValue"),
        |el| el.string_attr("AXSelectedText"),
        |el| {
            let children = el.element_array_attr("AXChildren");
            for c in &children {
                c.set_timeout(0.5);
            }
            children
        },
        || Instant::now() >= deadline,
    ))
}

#[allow(clippy::too_many_arguments)]
fn select_window_read_target_with<N: Clone>(
    ax_win: N,
    app_focused: Option<N>,
    mode: ReadTextMode,
    mut belongs_to_window: impl FnMut(&N, &N) -> bool,
    mut role_of: impl FnMut(&N) -> String,
    mut subrole_of: impl FnMut(&N) -> Option<String>,
    mut is_focused: impl FnMut(&N) -> bool,
    mut value_of: impl FnMut(&N) -> Option<String>,
    mut selected_text_of: impl FnMut(&N) -> Option<String>,
    mut children_of: impl FnMut(&N) -> Vec<N>,
    mut is_past_deadline: impl FnMut() -> bool,
) -> N {
    if let Some(focused) = app_focused
        && belongs_to_window(&focused, &ax_win)
    {
        return focused;
    }

    let mut queue = VecDeque::new();
    queue.push_back(ax_win.clone());
    let mut visited = 0usize;
    let mut first_text_candidate: Option<N> = None;

    while let Some(node) = queue.pop_front() {
        if visited >= WINDOW_READ_TEXT_MAX_NODES || is_past_deadline() {
            break;
        }
        visited += 1;

        if visited > 1 {
            match mode {
                ReadTextMode::Selection => {
                    if is_focused(&node) {
                        let is_secure = subrole_of(&node).as_deref() == Some("AXSecureTextField")
                            || role_of(&node) == "AXSecureTextField";
                        if is_secure {
                            return node;
                        }
                    }
                    if selected_text_of(&node).is_some_and(|s| !s.is_empty()) {
                        return node;
                    }
                }
                ReadTextMode::Value => {
                    if is_focused(&node) {
                        return node;
                    }
                    if first_text_candidate.is_none() {
                        let role = role_of(&node);
                        let is_text_control = matches!(
                            role.as_str(),
                            "AXTextArea"
                                | "AXTextField"
                                | "AXSearchField"
                                | "AXComboBox"
                                | "AXSecureTextField"
                        );
                        if is_text_control && value_of(&node).is_some_and(|v| !v.is_empty()) {
                            first_text_candidate = Some(node.clone());
                        }
                    }
                }
                ReadTextMode::Clipboard => {}
            }
        }

        if visited >= WINDOW_READ_TEXT_MAX_NODES || is_past_deadline() {
            break;
        }
        for child in children_of(&node) {
            queue.push_back(child);
        }
    }

    first_text_candidate.unwrap_or(ax_win)
}

const NC_BANNER_AX_TIMEOUT_SECS: f32 = 0.15;
const NC_BANNER_MAX_DEPTH: usize = 6;
const NC_BANNER_MAX_NODES: usize = 64;
const NC_BANNER_DEADLINE: Duration = Duration::from_millis(80);

/// Best-effort bounded Accessibility walk over `com.apple.notificationcenterui` to narrow a
/// full-display `CGWindowListCopyWindowInfo` container rect down to exact visible banner/alert
/// rects (e.g. `[1560, 40, 345x80]`). Returns an empty `Vec` if Accessibility is unavailable,
/// the walk times out, or macOS does not expose concrete sub-rects — callers then fall back to
/// warning on the full-display container rect.
pub fn notification_center_banner_rects(pid: i32, container_rect: Rect) -> Vec<Rect> {
    if pid <= 0 || container_rect.is_empty() || !crate::power::permissions().accessibility {
        return Vec::new();
    }
    let app = AxElement::application(pid);
    app.set_timeout(NC_BANNER_AX_TIMEOUT_SECS);
    let roots = app.element_array_attr("AXWindows");
    if roots.is_empty() {
        return Vec::new();
    }
    let deadline = Instant::now() + NC_BANNER_DEADLINE;
    collect_notification_banner_rects_with(
        roots,
        container_rect,
        NC_BANNER_MAX_DEPTH,
        NC_BANNER_MAX_NODES,
        || Instant::now() >= deadline,
        |el| {
            el.set_timeout(NC_BANNER_AX_TIMEOUT_SECS);
            el.string_attr("AXSubrole")
        },
        |el| el.bounds_once(),
        |el| el.element_array_attr("AXChildren"),
    )
}

fn is_concrete_banner_rect(bounds: Rect, container: Rect) -> bool {
    if bounds.is_empty() || container.is_empty() {
        return false;
    }
    if bounds.width < 40.0 || bounds.height < 20.0 || !bounds.intersects(container) {
        return false;
    }
    let area = bounds.width * bounds.height;
    let container_area = container.width * container.height;
    area.is_finite() && container_area.is_finite() && area < container_area * 0.75
}

#[allow(clippy::too_many_arguments)]
fn collect_notification_banner_rects_with<N, D, S, B, C>(
    roots: Vec<N>,
    container_rect: Rect,
    max_depth: usize,
    max_nodes: usize,
    mut is_past_deadline: D,
    mut subrole_of: S,
    mut bounds_of: B,
    mut children_of: C,
) -> Vec<Rect>
where
    D: FnMut() -> bool,
    S: FnMut(&N) -> Option<String>,
    B: FnMut(&N) -> Option<Rect>,
    C: FnMut(&N) -> Vec<N>,
{
    let mut queue: VecDeque<(N, usize)> = roots.into_iter().map(|r| (r, 0)).collect();
    let mut visited = 0usize;
    let mut rects: Vec<Rect> = Vec::new();

    while let Some((node, depth)) = queue.pop_front() {
        if visited >= max_nodes || is_past_deadline() {
            break;
        }
        visited += 1;

        let subrole = subrole_of(&node);
        let is_banner_subrole = matches!(
            subrole.as_deref(),
            Some("AXNotificationCenterBanner" | "AXNotificationCenterAlert")
        );
        if is_banner_subrole {
            if let Some(bounds) = bounds_of(&node)
                && is_concrete_banner_rect(bounds, container_rect)
            {
                push_merged_rect(&mut rects, bounds);
                continue;
            }
        } else if depth == 0
            && let Some(bounds) = bounds_of(&node)
            && is_concrete_banner_rect(bounds, container_rect)
        {
            push_merged_rect(&mut rects, bounds);
            continue;
        }

        if depth < max_depth {
            for child in children_of(&node) {
                queue.push_back((child, depth + 1));
            }
        }
    }

    rects
}

fn push_merged_rect(rects: &mut Vec<Rect>, incoming: Rect) {
    for existing in rects.iter_mut() {
        if existing.intersects(incoming) {
            let x1 = existing.x.min(incoming.x);
            let y1 = existing.y.min(incoming.y);
            let x2 = (existing.x + existing.width).max(incoming.x + incoming.width);
            let y2 = (existing.y + existing.height).max(incoming.y + incoming.height);
            *existing = Rect {
                x: x1,
                y: y1,
                width: x2 - x1,
                height: y2 - y1,
            };
            return;
        }
    }
    rects.push(incoming);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batched_node_attrs_skips_bounds_when_not_requested_and_observer_respects_stop() {
        let stop = AtomicBool::new(true);
        let t0 = Instant::now();
        wait_for_ui_event(Some(1), Duration::from_millis(200), &stop);
        assert!(
            t0.elapsed() < Duration::from_millis(50),
            "wait_for_ui_event must return immediately when stop_flag is set"
        );

        if !crate::power::permissions().accessibility {
            return;
        }
        let Some(finder) = windows::find_app("Finder").and_then(|a| a.pid) else {
            return;
        };
        let app_el = AxElement::application(finder as i32);
        let without_bounds = app_el.read_node_attrs(false);
        assert_eq!(without_bounds.raw_role, "AXApplication");
        assert!(without_bounds.bounds.is_none());

        let with_bounds = app_el.read_node_attrs(true);
        assert_eq!(with_bounds.raw_role, "AXApplication");

        let with_children = app_el.read_node_attrs_batched(false, true);
        assert_eq!(with_children.raw_role, "AXApplication");
        assert!(with_children.bounds.is_none());
    }

    #[test]
    fn should_query_action_names_skips_anonymous_wrappers_and_static_leaves() {
        // Root, focused, and selected nodes always query actions.
        assert!(should_query_action_names(
            0, "window", None, None, None, false, false
        ));
        assert!(should_query_action_names(
            2,
            "text",
            Some("Hi"),
            None,
            None,
            true,
            false
        ));
        assert!(should_query_action_names(
            2, "group", None, None, None, false, true
        ));

        // Anonymous structural containers and unfocused static text/headings/images/listmarkers skip.
        assert!(!should_query_action_names(
            1, "group", None, None, None, false, false
        ));
        assert!(!should_query_action_names(
            2,
            "generic",
            Some("  "),
            None,
            None,
            false,
            false
        ));
        assert!(!should_query_action_names(
            3,
            "scrollarea",
            None,
            None,
            None,
            false,
            false
        ));
        assert!(!should_query_action_names(
            2,
            "text",
            Some("Hello"),
            None,
            None,
            false,
            false
        ));
        assert!(!should_query_action_names(
            2,
            "heading",
            Some("Title"),
            None,
            None,
            false,
            false
        ));
        assert!(!should_query_action_names(
            2, "image", None, None, None, false, false
        ));
        assert!(!should_query_action_names(
            2,
            "listmarker",
            Some("•"),
            None,
            None,
            false,
            false
        ));

        // Labeled images, labeled containers, and interactive controls still query actions.
        assert!(should_query_action_names(
            2,
            "image",
            Some("Logo"),
            None,
            None,
            false,
            false
        ));
        assert!(should_query_action_names(
            2,
            "group",
            Some("Copy key"),
            None,
            None,
            false,
            false
        ));
        assert!(should_query_action_names(
            2,
            "button",
            Some("Save"),
            None,
            None,
            false,
            false
        ));
        assert!(should_query_action_names(
            2, "button", None, None, None, false, false
        ));
        assert!(should_query_action_names(
            2,
            "textfield",
            None,
            None,
            None,
            false,
            false
        ));
        assert!(should_query_action_names(
            2,
            "checkbox",
            Some("Write"),
            None,
            None,
            false,
            false
        ));
    }

    #[test]
    fn web_ax_probe_discovers_deeply_nested_electron_web_area() {
        // Depth-12 chain of AXGroup / AXLayoutArea wrappers around a populated AXWebArea
        // (previously missed when WEB_AX_PROBE_MAX_DEPTH was 8).
        let roles = [
            "AXWindow",
            "AXGroup",
            "AXSplitGroup",
            "AXGroup",
            "AXLayoutArea",
            "AXGroup",
            "AXGroup",
            "AXScrollArea",
            "AXGroup",
            "AXGroup",
            "AXGroup",
            "AXGroup",
            "AXWebArea",
            "AXStaticText",
        ];
        let ready = window_has_populated_web_area_with(
            0usize,
            |&idx| roles[idx].to_string(),
            |&idx| {
                if idx + 1 < roles.len() {
                    vec![idx + 1]
                } else {
                    Vec::new()
                }
            },
            || false,
        );
        assert!(
            ready,
            "probe must discover populated AXWebArea nested at depth 12 through AXLayoutArea"
        );
    }

    #[test]
    fn find_elements_with_handles_overflow_redaction_paths_and_early_exit() {
        #[derive(Clone)]
        struct FakeNode {
            role: &'static str,
            subrole: Option<&'static str>,
            title: Option<&'static str>,
            value: Option<&'static str>,
            children: Vec<usize>,
        }

        let mut nodes: Vec<FakeNode> = vec![
            FakeNode {
                role: "AXWindow",
                subrole: None,
                title: Some("App"),
                value: None,
                children: vec![1, 20],
            },
            FakeNode {
                role: "AXGroup",
                subrole: None,
                title: None,
                value: None,
                children: (2..20).collect(),
            },
        ];
        for i in 0..18usize {
            nodes.push(FakeNode {
                role: "AXButton",
                subrole: None,
                title: if i == 17 {
                    Some("Target Overflow")
                } else {
                    Some("Row Item")
                },
                value: None,
                children: vec![],
            });
        }
        nodes.push(FakeNode {
            role: "AXGroup",
            subrole: None,
            title: Some("Credentials"),
            value: None,
            children: vec![21, 22, 23],
        });
        nodes.push(FakeNode {
            role: "AXTextField",
            subrole: Some("AXSecureTextField"),
            title: Some("Password"),
            value: Some("hunter2"),
            children: vec![],
        });
        nodes.push(FakeNode {
            role: "AXButton",
            subrole: None,
            title: Some("Save Now"),
            value: None,
            children: vec![],
        });
        nodes.push(FakeNode {
            role: "AXButton",
            subrole: None,
            title: Some("Save Later"),
            value: None,
            children: vec![],
        });

        let read_fake = |&idx: &usize, include_children: bool| {
            let n = &nodes[idx];
            FindNodeAttrs {
                raw_role: n.role.into(),
                raw_subrole: n.subrole.map(str::to_string),
                title: n.title.map(str::to_string),
                label: None,
                value: n.value.map(str::to_string),
                focused: false,
                selected: false,
                children: if include_children {
                    n.children.clone()
                } else {
                    vec![]
                },
            }
        };

        // 1. Overflow draining finds node #19 (past DEFAULT_PRIMARY_FANOUT=16) and omits the
        //    anonymous decorative group (1) from its ancestor path.
        let mut action_queries = 0usize;
        let (hits, truncated, _visited) = find_elements_with(
            0usize,
            "Target Overflow",
            Some("button"),
            5,
            true,
            read_fake,
            |_idx, _role| {
                action_queries += 1;
                vec![ElementAction::Press]
            },
            || false,
        );
        assert!(!truncated);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].1, 19);
        assert_eq!(hits[0].0.path, vec!["window:App"]);
        assert_eq!(
            action_queries, 1,
            "action_names must only be queried for matched nodes"
        );

        // 2. Password redaction hides AXSecureTextField value when redact_passwords=true.
        let (sec_hits, _, _) = find_elements_with(
            0usize,
            "hunter2",
            None,
            5,
            true,
            read_fake,
            |_, _| vec![],
            || false,
        );
        assert!(
            sec_hits.is_empty(),
            "redacted password must not match secret value"
        );
        let (pw_hits, _, _) = find_elements_with(
            0usize,
            "Password",
            None,
            5,
            true,
            read_fake,
            |_, _| vec![ElementAction::SetValue],
            || false,
        );
        assert_eq!(pw_hits.len(), 1);
        assert_eq!(pw_hits[0].0.value.as_deref(), Some("[REDACTED]"));
        assert_eq!(pw_hits[0].0.path, vec!["window:App", "group:Credentials"]);

        // 3. Early exit stops immediately at limit=1 without visiting trailing matches.
        let mut visited_ids = Vec::new();
        let (early_hits, _, total_visited) = find_elements_with(
            0usize,
            "Save",
            Some("button"),
            1,
            true,
            |&idx, inc| {
                visited_ids.push(idx);
                read_fake(&idx, inc)
            },
            |_, _| vec![ElementAction::Press],
            || false,
        );
        assert_eq!(early_hits.len(), 1);
        assert_eq!(early_hits[0].0.title.as_deref(), Some("Save Now"));
        assert!(
            !visited_ids.contains(&23),
            "early exit must stop before visiting trailing sibling #23"
        );
        assert_eq!(total_visited, visited_ids.len());
    }

    fn make_live_ref(app_name: &str, window_id: u32) -> LiveRef {
        LiveRef {
            element: AxElement::application(std::process::id() as i32),
            role: "button".into(),
            app: AppInfo {
                name: app_name.into(),
                bundle_id: Some(format!("com.example.{}", app_name.to_ascii_lowercase())),
                pid: Some(std::process::id()),
                path: None,
                running: true,
            },
            window_id: Some(window_id),
            actions: vec![ElementAction::Press],
        }
    }

    #[test]
    fn ax_ref_store_retains_multi_snapshot_lru_and_evicts_least_recently_used() {
        let store = AxRefStore::new();

        // Snapshot 1: App A gets @e1..@e2.
        let s1_start = store.alloc_ref_start(2);
        assert_eq!(s1_start, 1);
        let s1_id = store.next_snapshot_id();
        store.insert_snapshot(
            s1_id,
            HashMap::from([
                ("@e1".into(), make_live_ref("Notes", 10)),
                ("@e2".into(), make_live_ref("Notes", 10)),
            ]),
        );

        // Snapshot 2: App B gets @e3..@e4 without invalidating App A's refs.
        let s2_start = store.alloc_ref_start(2);
        assert_eq!(s2_start, 3);
        let s2_id = store.next_snapshot_id();
        store.insert_snapshot(
            s2_id,
            HashMap::from([
                ("@e3".into(), make_live_ref("Calculator", 20)),
                ("@e4".into(), make_live_ref("Calculator", 20)),
            ]),
        );

        assert_eq!(store.get("@e2").unwrap().app.name, "Notes");
        assert_eq!(store.get("@e4").unwrap().app.name, "Calculator");

        // Snapshot 3: App C gets @e5.
        let s3_start = store.alloc_ref_start(1);
        assert_eq!(s3_start, 5);
        let s3_id = store.next_snapshot_id();
        store.insert_snapshot(
            s3_id,
            HashMap::from([("@e5".into(), make_live_ref("Safari", 30))]),
        );

        // Touch App A (@e1) so App B (s2) becomes the least-recently-used snapshot.
        assert_eq!(store.get("@e1").unwrap().app.name, "Notes");

        // Snapshot 4: App D gets @e6, evicting App B (s2) while preserving App A, C, and D.
        let s4_start = store.alloc_ref_start(1);
        assert_eq!(s4_start, 6);
        let s4_id = store.next_snapshot_id();
        store.insert_snapshot(
            s4_id,
            HashMap::from([("@e6".into(), make_live_ref("Terminal", 40))]),
        );

        assert_eq!(store.get("@e3").err().unwrap().code, ErrorCode::StaleRef);
        assert_eq!(store.get("@e4").err().unwrap().code, ErrorCode::StaleRef);
        assert_eq!(store.get("@e2").unwrap().app.name, "Notes");
        assert_eq!(store.get("@e5").unwrap().app.name, "Safari");
        assert_eq!(store.get("@e6").unwrap().app.name, "Terminal");
    }

    #[test]
    fn manual_ax_state_retries_once_on_timeout_latches_on_ready_and_evicts_exited_pids() {
        use std::collections::HashSet;

        let store = AxRefStore::new();

        // Deterministic check with injectable liveness predicate.
        let alive = HashSet::from([100, 200]);
        // PID 100 succeeds on first wait -> latched Ready immediately.
        assert!(store.should_wait_for_web_ax_with(100, |p| alive.contains(&p)));
        store.record_web_ax_wait_outcome_with(100, true, |p| alive.contains(&p));
        assert!(!store.should_wait_for_web_ax_with(100, |p| alive.contains(&p)));

        // PID 200 times out once -> allowed one bounded retry, then settles after 2nd timeout.
        assert!(store.should_wait_for_web_ax_with(200, |p| alive.contains(&p)));
        store.record_web_ax_wait_outcome_with(200, false, |p| alive.contains(&p));
        assert!(store.should_wait_for_web_ax_with(200, |p| alive.contains(&p)));
        store.record_web_ax_wait_outcome_with(200, false, |p| alive.contains(&p));
        assert!(!store.should_wait_for_web_ax_with(200, |p| alive.contains(&p)));

        // Simulate PID 100 exiting before PID 300 is checked.
        let alive_after_exit = HashSet::from([200, 300]);
        assert!(store.should_wait_for_web_ax_with(300, |p| alive_after_exit.contains(&p)));
        store.record_web_ax_wait_outcome_with(300, true, |p| alive_after_exit.contains(&p));
        {
            let tracked = store.manual_ax_state.lock().unwrap();
            assert!(
                !tracked.contains_key(&100),
                "exited PID 100 must be evicted"
            );
            assert!(tracked.contains_key(&200));
            assert!(tracked.contains_key(&300));
        }

        // If PID 100 is later recycled for a new process, waiting is enabled again.
        let recycled = HashSet::from([100, 200, 300]);
        assert!(store.should_wait_for_web_ax_with(100, |p| recycled.contains(&p)));

        // Real OS liveness check via `ffi::is_pid_alive` using an exited child process.
        let real_store = AxRefStore::new();
        let current_pid = std::process::id() as i32;
        assert!(ffi::is_pid_alive(current_pid));
        assert!(!ffi::is_pid_alive(0));
        assert!(!ffi::is_pid_alive(-1));

        let mut child = std::process::Command::new("/usr/bin/true")
            .spawn()
            .expect("spawn /usr/bin/true");
        let exited_pid = child.id() as i32;
        let _ = child.wait();
        assert!(!ffi::is_pid_alive(exited_pid));

        real_store
            .manual_ax_state
            .lock()
            .unwrap()
            .insert(exited_pid, ManualAxState::Ready);
        assert!(real_store.should_wait_for_web_ax(current_pid));
        real_store.record_web_ax_wait_outcome(current_pid, true);
        let tracked = real_store.manual_ax_state.lock().unwrap();
        assert!(!tracked.contains_key(&exited_pid));
        assert_eq!(tracked.get(&current_pid), Some(&ManualAxState::Ready));
    }

    #[test]
    fn web_area_probe_ignores_chrome_shell_and_finds_nested_populated_webarea() {
        #[derive(Clone)]
        struct FakeNode {
            role: &'static str,
            children: Vec<FakeNode>,
        }

        // Chromium window with 8 chrome children + non-empty toolbar/group, but NO AXWebArea yet.
        let chrome_only = FakeNode {
            role: "AXWindow",
            children: vec![
                FakeNode {
                    role: "AXToolbar",
                    children: vec![FakeNode {
                        role: "AXButton",
                        children: vec![],
                    }],
                },
                FakeNode {
                    role: "AXToolbar",
                    children: vec![],
                },
                FakeNode {
                    role: "AXGroup",
                    children: vec![FakeNode {
                        role: "AXStaticText",
                        children: vec![],
                    }],
                },
                FakeNode {
                    role: "AXTabGroup",
                    children: vec![FakeNode {
                        role: "AXRadioButton",
                        children: vec![],
                    }],
                },
                FakeNode {
                    role: "AXButton",
                    children: vec![],
                },
                FakeNode {
                    role: "AXButton",
                    children: vec![],
                },
                FakeNode {
                    role: "AXButton",
                    children: vec![],
                },
                FakeNode {
                    role: "AXButton",
                    children: vec![],
                },
            ],
        };
        assert!(
            !window_has_populated_web_area_with(
                chrome_only.clone(),
                |n| n.role.to_string(),
                |n| n.children.clone(),
                || false,
            ),
            "chrome-only browser window with >6 children must not short-circuit as ready"
        );

        // Empty placeholder AXWebArea is also not ready yet.
        let mut empty_webarea = chrome_only.clone();
        empty_webarea.children.push(FakeNode {
            role: "AXGroup",
            children: vec![FakeNode {
                role: "AXWebArea",
                children: vec![],
            }],
        });
        assert!(
            !window_has_populated_web_area_with(
                empty_webarea,
                |n| n.role.to_string(),
                |n| n.children.clone(),
                || false,
            ),
            "empty placeholder AXWebArea must not short-circuit as ready"
        );

        // Large tab strip (120 tabs under AXTabGroup) before the content container must not starve
        // discovery of a populated AXWebArea.
        let mut many_tabs = chrome_only;
        many_tabs.children.insert(
            0,
            FakeNode {
                role: "AXTabGroup",
                children: (0..120)
                    .map(|_| FakeNode {
                        role: "AXRadioButton",
                        children: vec![],
                    })
                    .collect(),
            },
        );
        many_tabs.children.push(FakeNode {
            role: "AXGroup",
            children: vec![FakeNode {
                role: "AXScrollArea",
                children: vec![FakeNode {
                    role: "AXWebArea",
                    children: vec![FakeNode {
                        role: "AXHeading",
                        children: vec![],
                    }],
                }],
            }],
        });
        assert!(window_has_populated_web_area_with(
            many_tabs.clone(),
            |n| n.role.to_string(),
            |n| n.children.clone(),
            || false,
        ));

        // Exceeded deadline stops the BFS cleanly.
        assert!(!window_has_populated_web_area_with(
            many_tabs,
            |n| n.role.to_string(),
            |n| n.children.clone(),
            || true,
        ));
    }

    #[test]
    fn is_web_engine_app_matches_chromium_and_electron_not_native_apps() {
        let native_finder = AppInfo {
            name: "Finder".into(),
            bundle_id: Some("com.apple.finder".into()),
            pid: Some(10),
            path: Some("/System/Library/CoreServices/Finder.app".into()),
            running: true,
        };
        assert!(!is_web_engine_app(&native_finder));

        let native_notes = AppInfo {
            name: "Notes".into(),
            bundle_id: Some("com.apple.Notes".into()),
            pid: Some(11),
            path: None,
            running: true,
        };
        assert!(!is_web_engine_app(&native_notes));

        let helium_by_bundle = AppInfo {
            name: "Helium".into(),
            bundle_id: Some("net.imput.helium".into()),
            pid: Some(12),
            path: None,
            running: true,
        };
        assert!(is_web_engine_app(&helium_by_bundle));

        // Synthetic app bundle with Chromium crashpad marker under a branded framework name.
        let tmp =
            std::env::temp_dir().join(format!("agent-desktop-web-test-{}", std::process::id()));
        let crashpad = tmp.join("Contents/Frameworks/Custom Browser Framework.framework/Versions/Current/Helpers/chrome_crashpad_handler");
        std::fs::create_dir_all(crashpad.parent().unwrap()).unwrap();
        std::fs::write(&crashpad, b"").unwrap();
        let custom_chromium = AppInfo {
            name: "CustomBrowser".into(),
            bundle_id: Some("com.example.custombrowser".into()),
            pid: Some(13),
            path: Some(tmp.to_string_lossy().into_owned()),
            running: true,
        };
        assert!(is_web_engine_app(&custom_chromium));
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn select_window_read_target_honors_window_scope_and_ignores_other_window_focus() {
        #[derive(Clone)]
        struct FakeAx {
            id: &'static str,
            win_id: &'static str,
            role: &'static str,
            subrole: Option<&'static str>,
            focused: bool,
            value: Option<&'static str>,
            selected: Option<&'static str>,
            children: Vec<FakeAx>,
        }

        let target_field = FakeAx {
            id: "w1-field",
            win_id: "w1",
            role: "AXTextArea",
            subrole: None,
            focused: false,
            value: Some("background window note text"),
            selected: Some("window note"),
            children: vec![],
        };
        let target_win = FakeAx {
            id: "w1",
            win_id: "w1",
            role: "AXWindow",
            subrole: None,
            focused: false,
            value: None,
            selected: None,
            children: vec![target_field.clone()],
        };
        let other_win_focused = FakeAx {
            id: "w2-secret",
            win_id: "w2",
            role: "AXTextField",
            subrole: None,
            focused: true,
            value: Some("other window text"),
            selected: Some("other selection"),
            children: vec![],
        };

        // 1. Focused element belongs to a DIFFERENT window (`w2`) -> MUST ignore it and read from `w1`.
        let picked_val = select_window_read_target_with(
            target_win.clone(),
            Some(other_win_focused.clone()),
            ReadTextMode::Value,
            |el, w| el.id != w.id && el.win_id == w.win_id,
            |el| el.role.into(),
            |el| el.subrole.map(str::to_string),
            |el| el.focused,
            |el| el.value.map(str::to_string),
            |el| el.selected.map(str::to_string),
            |el| el.children.clone(),
            || false,
        );
        assert_eq!(picked_val.id, "w1-field");

        let mut role_calls_unfocused = 0usize;
        let picked_sel = select_window_read_target_with(
            target_win.clone(),
            Some(other_win_focused),
            ReadTextMode::Selection,
            |el, w| el.id != w.id && el.win_id == w.win_id,
            |el| {
                role_calls_unfocused += 1;
                el.role.into()
            },
            |el| el.subrole.map(str::to_string),
            |el| el.focused,
            |el| el.value.map(str::to_string),
            |el| el.selected.map(str::to_string),
            |el| el.children.clone(),
            || false,
        );
        assert_eq!(picked_sel.id, "w1-field");
        assert_eq!(
            role_calls_unfocused, 0,
            "unfocused nodes in Selection mode should not trigger AXRole IPCs"
        );

        // 2. Focused element belongs to the target window (`w1`) -> returns it directly.
        let mut in_win_focused = target_field;
        in_win_focused.id = "w1-focused";
        in_win_focused.focused = true;
        let picked_in_win = select_window_read_target_with(
            target_win.clone(),
            Some(in_win_focused),
            ReadTextMode::Value,
            |el, w| el.id != w.id && el.win_id == w.win_id,
            |el| el.role.into(),
            |el| el.subrole.map(str::to_string),
            |el| el.focused,
            |el| el.value.map(str::to_string),
            |el| el.selected.map(str::to_string),
            |el| el.children.clone(),
            || false,
        );
        assert_eq!(picked_in_win.id, "w1-focused");

        // 3. When app_focused is the AXWindow itself, descend into children instead of
        //    short-circuiting on the container window.
        let picked_from_win_self_focus = select_window_read_target_with(
            target_win.clone(),
            Some(target_win.clone()),
            ReadTextMode::Value,
            |el, w| el.id != w.id && el.win_id == w.win_id,
            |el| el.role.into(),
            |el| el.subrole.map(str::to_string),
            |el| el.focused,
            |el| el.value.map(str::to_string),
            |el| el.selected.map(str::to_string),
            |el| el.children.clone(),
            || false,
        );
        assert_eq!(picked_from_win_self_focus.id, "w1-field");

        // 4. Focused secure text field inside the window is picked in Selection mode without
        //    probing AXSelectedText over IPC, and extract_read_text redacts passwords in both
        //    Value and Selection modes.
        let secure_field = FakeAx {
            id: "w1-password",
            win_id: "w1",
            role: "AXTextField",
            subrole: Some("AXSecureTextField"),
            focused: true,
            value: Some("s3cr3t"),
            selected: Some("s3c"),
            children: vec![],
        };
        let secure_win = FakeAx {
            id: "w1",
            win_id: "w1",
            role: "AXWindow",
            subrole: None,
            focused: false,
            value: None,
            selected: None,
            children: vec![secure_field],
        };
        let mut selected_text_calls = 0usize;
        let picked_secure = select_window_read_target_with(
            secure_win,
            None,
            ReadTextMode::Selection,
            |el, w| el.id != w.id && el.win_id == w.win_id,
            |el| el.role.into(),
            |el| el.subrole.map(str::to_string),
            |el| el.focused,
            |el| el.value.map(str::to_string),
            |el| {
                selected_text_calls += 1;
                el.selected.map(str::to_string)
            },
            |el| el.children.clone(),
            || false,
        );
        assert_eq!(picked_secure.id, "w1-password");
        assert_eq!(
            selected_text_calls, 0,
            "focused secure field should return before querying AXSelectedText"
        );

        // 5. Wall-clock deadline immediately halts BFS and falls back to ax_win without
        //    fetching children.
        let mut children_calls = 0usize;
        let picked_timeout = select_window_read_target_with(
            target_win,
            None,
            ReadTextMode::Value,
            |el, w| el.id != w.id && el.win_id == w.win_id,
            |el| el.role.into(),
            |el| el.subrole.map(str::to_string),
            |el| el.focused,
            |el| el.value.map(str::to_string),
            |el| el.selected.map(str::to_string),
            |el| {
                children_calls += 1;
                el.children.clone()
            },
            || true,
        );
        assert_eq!(picked_timeout.id, "w1");
        assert_eq!(children_calls, 0);

        assert_eq!(
            extract_read_text(
                ReadTextMode::Selection,
                true,
                true,
                || Some("s3c".into()),
                || Some("s3cr3t".into()),
            ),
            "[REDACTED]"
        );
        assert_eq!(
            extract_read_text(
                ReadTextMode::Value,
                true,
                true,
                || Some("s3c".into()),
                || Some("s3cr3t".into()),
            ),
            "[REDACTED]"
        );
        assert_eq!(
            extract_read_text(
                ReadTextMode::Selection,
                false,
                true,
                || Some("hello".into()),
                || Some("world".into()),
            ),
            "hello"
        );
    }

    #[test]
    fn pick_ax_window_for_info_matches_title_disambiguates_bounds_and_fails_closed() {
        #[derive(Clone, Debug, PartialEq)]
        struct FakeWin {
            id: &'static str,
            title: Option<&'static str>,
            bounds: Option<Rect>,
        }

        let r_a = Rect {
            x: 0.0,
            y: 0.0,
            width: 400.0,
            height: 300.0,
        };
        let r_b = Rect {
            x: 800.0,
            y: 100.0,
            width: 900.0,
            height: 700.0,
        };

        // 1. Exact title match wins even when another window is present.
        let picked = pick_ax_window_for_info_with(
            vec![
                FakeWin {
                    id: "other",
                    title: Some("Private"),
                    bounds: Some(r_b),
                },
                FakeWin {
                    id: "draft",
                    title: Some("Draft"),
                    bounds: Some(r_a),
                },
            ],
            "Draft",
            r_a,
            |w| w.title.map(str::to_string),
            |w| w.bounds,
        );
        assert_eq!(picked.unwrap().id, "draft");

        // 2. Duplicate titles disambiguate by closest finite bounds (querying bounds once each).
        let mut bounds_queries = 0usize;
        let picked_dup = pick_ax_window_for_info_with(
            vec![
                FakeWin {
                    id: "dup-far",
                    title: Some("Untitled"),
                    bounds: Some(r_b),
                },
                FakeWin {
                    id: "dup-missing",
                    title: Some("Untitled"),
                    bounds: None,
                },
                FakeWin {
                    id: "dup-near",
                    title: Some("Untitled"),
                    bounds: Some(Rect {
                        x: 2.0,
                        y: 1.0,
                        width: 400.0,
                        height: 300.0,
                    }),
                },
            ],
            "Untitled",
            r_a,
            |w| w.title.map(str::to_string),
            |w| {
                bounds_queries += 1;
                w.bounds
            },
        );
        assert_eq!(picked_dup.unwrap().id, "dup-near");
        assert_eq!(bounds_queries, 3);

        // 3. Empty CGWindow title matches by bounds within tolerance (e.g. without Screen Recording).
        let picked_empty_title = pick_ax_window_for_info_with(
            vec![
                FakeWin {
                    id: "far",
                    title: Some("Private"),
                    bounds: Some(r_b),
                },
                FakeWin {
                    id: "near",
                    title: Some("Draft"),
                    bounds: Some(Rect {
                        x: 4.0,
                        y: 2.0,
                        width: 400.0,
                        height: 300.0,
                    }),
                },
            ],
            "",
            r_a,
            |w| w.title.map(str::to_string),
            |w| w.bounds,
        );
        assert_eq!(picked_empty_title.unwrap().id, "near");

        // 4. Unrelated AXWindow with mismatched title AND bounds must return None (fail closed),
        //    never silently read from another window of the same app.
        let missing = pick_ax_window_for_info_with(
            vec![FakeWin {
                id: "private",
                title: Some("Private"),
                bounds: Some(r_b),
            }],
            "Draft",
            r_a,
            |w| w.title.map(str::to_string),
            |w| w.bounds,
        );
        assert!(missing.is_none());

        // 5. Non-finite target or candidate bounds without a title match fails closed.
        let non_finite = pick_ax_window_for_info_with(
            vec![FakeWin {
                id: "nan-win",
                title: Some("Other"),
                bounds: Some(Rect {
                    x: f64::NAN,
                    y: 0.0,
                    width: 400.0,
                    height: 300.0,
                }),
            }],
            "",
            r_a,
            |w| w.title.map(str::to_string),
            |w| w.bounds,
        );
        assert!(non_finite.is_none());
    }

    #[test]
    fn raise_window_for_info_disambiguates_duplicate_empty_drifted_and_fails_closed() {
        #[derive(Clone, Debug)]
        struct FakeWin {
            id: &'static str,
            title: Option<&'static str>,
            bounds: Option<Rect>,
        }

        let r_first = Rect {
            x: 0.0,
            y: 0.0,
            width: 800.0,
            height: 600.0,
        };
        let r_second = Rect {
            x: 900.0,
            y: 120.0,
            width: 800.0,
            height: 600.0,
        };
        let r_second_near = Rect {
            x: 902.0,
            y: 121.0,
            width: 800.0,
            height: 600.0,
        };

        // 1. Duplicate titles disambiguate by closest bounds and raise only the target window.
        let ops = std::cell::RefCell::new(Vec::new());
        let raised = raise_window_for_info_with(
            vec![
                FakeWin {
                    id: "tab-1",
                    title: Some("New Tab"),
                    bounds: Some(r_first),
                },
                FakeWin {
                    id: "tab-2",
                    title: Some("New Tab"),
                    bounds: Some(r_second),
                },
            ],
            "New Tab",
            r_second_near,
            |w| w.title.map(str::to_string),
            |w| w.bounds,
            |w, action| ops.borrow_mut().push((w.id, action.to_string())),
            |w, attr| ops.borrow_mut().push((w.id, attr.to_string())),
        );
        assert!(raised);
        assert_eq!(
            ops.borrow().as_slice(),
            &[
                ("tab-2", "AXRaise".to_string()),
                ("tab-2", "AXMain".to_string()),
            ]
        );

        // 2. Empty CGWindow title matches by bounds instead of blindly raising the first window.
        ops.borrow_mut().clear();
        let raised_empty = raise_window_for_info_with(
            vec![
                FakeWin {
                    id: "front",
                    title: Some("Front Window"),
                    bounds: Some(r_first),
                },
                FakeWin {
                    id: "secondary",
                    title: Some("Secondary Window"),
                    bounds: Some(r_second),
                },
            ],
            "",
            r_second_near,
            |w| w.title.map(str::to_string),
            |w| w.bounds,
            |w, action| ops.borrow_mut().push((w.id, action.to_string())),
            |w, attr| ops.borrow_mut().push((w.id, attr.to_string())),
        );
        assert!(raised_empty);
        assert_eq!(
            ops.borrow().as_slice(),
            &[
                ("secondary", "AXRaise".to_string()),
                ("secondary", "AXMain".to_string()),
            ]
        );

        // 3. Drifted title between CGWindowList and AXTitle falls back to bounded bounds match.
        ops.borrow_mut().clear();
        let raised_drifted = raise_window_for_info_with(
            vec![
                FakeWin {
                    id: "compose",
                    title: Some("Compose"),
                    bounds: Some(r_first),
                },
                FakeWin {
                    id: "inbox",
                    title: Some("Inbox (3) - Mail"),
                    bounds: Some(r_second),
                },
            ],
            "Inbox (2) - Mail",
            r_second_near,
            |w| w.title.map(str::to_string),
            |w| w.bounds,
            |w, action| ops.borrow_mut().push((w.id, action.to_string())),
            |w, attr| ops.borrow_mut().push((w.id, attr.to_string())),
        );
        assert!(raised_drifted);
        assert_eq!(
            ops.borrow().as_slice(),
            &[
                ("inbox", "AXRaise".to_string()),
                ("inbox", "AXMain".to_string()),
            ]
        );

        // 4. Fail-closed: mismatched title and out-of-tolerance bounds must invoke no AX actions.
        ops.borrow_mut().clear();
        let far_target = Rect {
            x: 2400.0,
            y: 900.0,
            width: 800.0,
            height: 600.0,
        };
        let raised_mismatch = raise_window_for_info_with(
            vec![
                FakeWin {
                    id: "win-1",
                    title: Some("Other"),
                    bounds: Some(r_first),
                },
                FakeWin {
                    id: "win-2",
                    title: Some("Another"),
                    bounds: Some(r_second),
                },
            ],
            "Missing",
            far_target,
            |w| w.title.map(str::to_string),
            |w| w.bounds,
            |w, action| ops.borrow_mut().push((w.id, action.to_string())),
            |w, attr| ops.borrow_mut().push((w.id, attr.to_string())),
        );
        assert!(!raised_mismatch);
        assert!(ops.borrow().is_empty());

        // 5. Fail-closed: empty title with out-of-tolerance bounds invokes no AX actions.
        let raised_empty_far = raise_window_for_info_with(
            vec![FakeWin {
                id: "win-1",
                title: Some("Front"),
                bounds: Some(r_first),
            }],
            "",
            far_target,
            |w| w.title.map(str::to_string),
            |w| w.bounds,
            |w, action| ops.borrow_mut().push((w.id, action.to_string())),
            |w, attr| ops.borrow_mut().push((w.id, attr.to_string())),
        );
        assert!(!raised_empty_far);
        assert!(ops.borrow().is_empty());

        // 6. Fail-closed: non-finite target bounds without exact title match invokes no AX actions.
        let raised_non_finite = raise_window_for_info_with(
            vec![FakeWin {
                id: "win-1",
                title: Some("Front"),
                bounds: Some(r_first),
            }],
            "",
            Rect {
                x: f64::NAN,
                y: 0.0,
                width: 800.0,
                height: 600.0,
            },
            |w| w.title.map(str::to_string),
            |w| w.bounds,
            |w, action| ops.borrow_mut().push((w.id, action.to_string())),
            |w, attr| ops.borrow_mut().push((w.id, attr.to_string())),
        );
        assert!(!raised_non_finite);
        assert!(ops.borrow().is_empty());

        // 7. Fail-closed: empty candidate list invokes no AX actions.
        let raised_empty_candidates = raise_window_for_info_with(
            Vec::<FakeWin>::new(),
            "New Tab",
            r_first,
            |w| w.title.map(str::to_string),
            |w| w.bounds,
            |w, action| ops.borrow_mut().push((w.id, action.to_string())),
            |w, attr| ops.borrow_mut().push((w.id, attr.to_string())),
        );
        assert!(!raised_empty_candidates);
        assert!(ops.borrow().is_empty());

        // 8. Missing or non-positive PID returns false immediately without touching AX APIs.
        let mut no_pid = make_window(1, 100, "New Tab", r_first, false);
        no_pid.app.pid = None;
        assert!(!raise_window_for_info(&no_pid));
        no_pid.app.pid = Some(0);
        assert!(!raise_window_for_info(&no_pid));
    }

    fn make_window(id: u32, pid: u32, title: &str, bounds: Rect, focused: bool) -> WindowInfo {
        WindowInfo {
            id,
            title: title.into(),
            app: AppInfo {
                name: "Helium".into(),
                bundle_id: Some("net.imput.helium".into()),
                pid: Some(pid),
                path: None,
                running: true,
            },
            bounds,
            layer: 0,
            alpha: 1.0,
            focused,
            minimized: false,
            on_screen: true,
            display_index: Some(0),
        }
    }

    #[test]
    fn pick_primary_window_skips_tiny_auxiliary_window_and_prefers_ax_focused_or_main() {
        let tiny_rect = Rect {
            x: 7.0,
            y: 40.0,
            width: 66.0,
            height: 20.0,
        };
        let main_rect = Rect {
            x: 0.0,
            y: 30.0,
            width: 1470.0,
            height: 833.0,
        };
        let second_rect = Rect {
            x: 120.0,
            y: 80.0,
            width: 960.0,
            height: 640.0,
        };

        let tiny = make_window(6177, 42, "Window", tiny_rect, true);
        let browser = make_window(6155, 42, "Docs - Helium", main_rect, false);
        let secondary = make_window(6200, 42, "Settings - Helium", second_rect, false);

        let two_wins = [tiny.clone(), browser.clone()];
        let three_wins = [tiny.clone(), browser, secondary];

        // 1. Without AX hints, skip degenerate 66x20 "Window" and pick the real 1470x833 browser window.
        let picked = pick_primary_window(&two_wins, Some(42), &[]);
        assert_eq!(picked.map(|w| w.id), Some(6155));

        // 2. Even if AXFocusedWindow points at the tiny 66x20 placeholder while AXMainWindow is
        //    the real browser window, skip the tiny hint and pick the real browser window.
        let hints_tiny_focused = vec![
            AxWindowHint {
                title: Some("Window".into()),
                bounds: Some(tiny_rect),
            },
            AxWindowHint {
                title: Some("Docs - Helium".into()),
                bounds: Some(main_rect),
            },
        ];
        let picked_main = pick_primary_window(&two_wins, Some(42), &hints_tiny_focused);
        assert_eq!(picked_main.map(|w| w.id), Some(6155));

        // 3. When two real windows exist, prefer the AXFocusedWindow even if it is not first in CGWindow order.
        let hints_second_focused = vec![
            AxWindowHint {
                title: Some("Settings - Helium".into()),
                bounds: Some(second_rect),
            },
            AxWindowHint {
                title: Some("Docs - Helium".into()),
                bounds: Some(main_rect),
            },
        ];
        let picked_focused = pick_primary_window(&three_wins, Some(42), &hints_second_focused);
        assert_eq!(picked_focused.map(|w| w.id), Some(6200));

        // 4. If an app ONLY has tiny windows, still return it rather than returning None.
        let picked_only_tiny = pick_primary_window(std::slice::from_ref(&tiny), Some(42), &[]);
        assert_eq!(picked_only_tiny.map(|w| w.id), Some(6177));

        // 5. Accessory/floating-panel app with a tiny layer-0 host placeholder and a real layer-3
        //    panel prefers the real floating panel over the tiny layer-0 placeholder.
        let mut floating_panel = make_window(6300, 42, "Panel", second_rect, false);
        floating_panel.layer = 3;
        let panel_wins = [tiny, floating_panel];
        let picked_panel = pick_primary_window(&panel_wins, Some(42), &[]);
        assert_eq!(picked_panel.map(|w| w.id), Some(6300));
    }

    #[test]
    fn pick_ax_window_matches_bounds_and_skips_tiny_auxiliary_windows() {
        #[derive(Clone, Debug)]
        struct FakeAxWin {
            id: &'static str,
            title: Option<&'static str>,
            bounds: Option<Rect>,
        }

        let tiny_rect = Rect {
            x: 7.0,
            y: 40.0,
            width: 66.0,
            height: 20.0,
        };
        let main_rect = Rect {
            x: 0.0,
            y: 30.0,
            width: 1470.0,
            height: 833.0,
        };

        let candidates = vec![
            FakeAxWin {
                id: "tiny",
                title: Some("Window"),
                bounds: Some(tiny_rect),
            },
            FakeAxWin {
                id: "browser",
                title: Some("Docs - Helium"),
                bounds: Some(main_rect),
            },
        ];

        // 1. Bounds match selects the real browser window even when title is empty or generic.
        let by_bounds = pick_ax_window_with(
            candidates.clone(),
            Some("Window"),
            Some(main_rect),
            |w| w.title.map(str::to_string),
            |w| w.bounds,
        );
        assert_eq!(by_bounds.unwrap().id, "browser");

        // 2. Fallback with no title/bounds skips tiny focused window in favor of real main window.
        let fallback = pick_ax_window_with(
            candidates.clone(),
            None,
            None,
            |w| w.title.map(str::to_string),
            |w| w.bounds,
        );
        assert_eq!(fallback.unwrap().id, "browser");

        // 3. Explicit tiny target bounds (e.g. caller requested specific window_id) still matches it.
        let explicit_tiny = pick_ax_window_with(
            candidates,
            Some("Window"),
            Some(tiny_rect),
            |w| w.title.map(str::to_string),
            |w| w.bounds,
        );
        assert_eq!(explicit_tiny.unwrap().id, "tiny");

        // 4. Stacked windows within bounds tolerance prefer exact title match over 1-2pt frame drift.
        let stacked = vec![
            FakeAxWin {
                id: "private",
                title: Some("Private"),
                bounds: Some(main_rect),
            },
            FakeAxWin {
                id: "docs",
                title: Some("Docs"),
                bounds: Some(Rect {
                    x: main_rect.x + 1.0,
                    y: main_rect.y + 1.0,
                    width: main_rect.width,
                    height: main_rect.height,
                }),
            },
        ];
        let picked_stacked = pick_ax_window_with(
            stacked,
            Some("Docs"),
            Some(main_rect),
            |w| w.title.map(str::to_string),
            |w| w.bounds,
        );
        assert_eq!(picked_stacked.unwrap().id, "docs");
    }

    #[test]
    fn unpack_ax_frame_decodes_cgrect_and_rejects_wrong_type() {
        let input = CGRect {
            origin: CGPoint { x: 120.5, y: 240.0 },
            size: CGSize {
                width: 310.0,
                height: 44.5,
            },
        };
        // SAFETY: `AXValueCreate` returns an owned +1 `AXValueRef` encoding `input`.
        let raw = unsafe {
            ffi::AXValueCreate(K_AX_VALUE_CGRECT_TYPE, (&raw const input).cast::<c_void>())
        };
        let owned = unsafe { CfOwned::from_owned(raw) }.expect("AXValueCreate(CGRect) failed");
        // SAFETY: `owned` holds a valid retained `AXValueRef`.
        let decoded = unsafe { unpack_ax_frame(owned.as_ptr()) }.expect("unpack_ax_frame failed");
        assert_eq!(
            decoded,
            Rect {
                x: 120.5,
                y: 240.0,
                width: 310.0,
                height: 44.5,
            }
        );

        // Wrong AXValue type (CGPoint instead of CGRect) must cleanly return None.
        let pt = CGPoint { x: 1.0, y: 2.0 };
        // SAFETY: `AXValueCreate` returns an owned +1 `AXValueRef` encoding `pt`.
        let raw_pt = unsafe {
            ffi::AXValueCreate(K_AX_VALUE_CGPOINT_TYPE, (&raw const pt).cast::<c_void>())
        };
        let owned_pt = unsafe { CfOwned::from_owned(raw_pt) }.expect("AXValueCreate(CGPoint)");
        // SAFETY: `owned_pt` holds a valid retained `AXValueRef`.
        assert!(unsafe { unpack_ax_frame(owned_pt.as_ptr()) }.is_none());
        // Non-AXValue CFType (CFString) and null also cleanly return None.
        let s = cf_string("not-a-rect");
        // SAFETY: `s` holds a valid retained `CFStringRef`.
        assert!(unsafe { unpack_ax_frame(s.as_ptr()) }.is_none());
        // SAFETY: `unpack_ax_frame` explicitly handles null pointers.
        assert!(unsafe { unpack_ax_frame(ptr::null()) }.is_none());
    }

    #[test]
    fn resolve_bounds_falls_back_to_ax_frame_and_retries_once_when_alive() {
        let valid = Rect {
            x: 100.0,
            y: 200.0,
            width: 80.0,
            height: 28.0,
        };
        let empty = Rect {
            x: 0.0,
            y: 0.0,
            width: 0.0,
            height: 0.0,
        };

        // 1. Fast path: valid AXPosition+AXSize skips AXFrame, liveness check, and retry.
        let mut frame_calls = 0usize;
        let mut alive_calls = 0usize;
        let mut retries = 0usize;
        let got = resolve_bounds_with_retry(
            || Some(valid),
            || {
                frame_calls += 1;
                Some(valid)
            },
            || {
                alive_calls += 1;
                true
            },
            MAX_BOUNDS_RETRIES,
            || retries += 1,
        );
        assert_eq!(got, Some(valid));
        assert_eq!(frame_calls, 0);
        assert_eq!(alive_calls, 0);
        assert_eq!(retries, 0);

        // 2. AXPosition+AXSize missing -> falls back to AXFrame without sleeping/retrying.
        let mut retries = 0usize;
        let got = resolve_bounds_with_retry(
            || None,
            || Some(valid),
            || true,
            MAX_BOUNDS_RETRIES,
            || retries += 1,
        );
        assert_eq!(got, Some(valid));
        assert_eq!(retries, 0);

        // 3. AXPosition+AXSize returns degenerate 0x0 -> AXFrame non-empty wins immediately.
        let mut retries = 0usize;
        let got = resolve_bounds_with_retry(
            || Some(empty),
            || Some(valid),
            || true,
            MAX_BOUNDS_RETRIES,
            || retries += 1,
        );
        assert_eq!(got, Some(valid));
        assert_eq!(retries, 0);

        // 4. Both missing on first attempt on an alive Electron element -> retries once and hydrates.
        let mut pos_attempts = 0usize;
        let mut retries = 0usize;
        let got = resolve_bounds_with_retry(
            || {
                pos_attempts += 1;
                if pos_attempts == 1 { None } else { Some(valid) }
            },
            || None,
            || true,
            MAX_BOUNDS_RETRIES,
            || retries += 1,
        );
        assert_eq!(got, Some(valid));
        assert_eq!(pos_attempts, 2);
        assert_eq!(retries, 1);

        // 5. Dead/stale element (is_alive == false) must NOT retry or sleep.
        let mut retries = 0usize;
        let got = resolve_bounds_with_retry(
            || None,
            || None,
            || false,
            MAX_BOUNDS_RETRIES,
            || retries += 1,
        );
        assert_eq!(got, None);
        assert_eq!(retries, 0);
    }

    #[test]
    fn find_elements_with_inherits_labeled_wrapper_through_decorative_div() {
        #[derive(Clone)]
        struct FakeAx {
            id: &'static str,
            role: &'static str,
            title: Option<&'static str>,
            label: Option<&'static str>,
            children: Vec<FakeAx>,
        }

        // `<div role="group" aria-label="Copy thread ID"><div><button/></div><button title="Delete"/></div>`
        let root = FakeAx {
            id: "win",
            role: "AXWindow",
            title: Some("T3 Code"),
            label: None,
            children: vec![FakeAx {
                id: "wrapper",
                role: "AXGroup",
                title: None,
                label: Some("Copy thread ID"),
                children: vec![
                    FakeAx {
                        id: "anon-div",
                        role: "AXGroup",
                        title: None,
                        label: None,
                        children: vec![FakeAx {
                            id: "copy-btn",
                            role: "AXButton",
                            title: None,
                            label: None,
                            children: vec![],
                        }],
                    },
                    FakeAx {
                        id: "delete-btn",
                        role: "AXButton",
                        title: Some("Delete"),
                        label: None,
                        children: vec![],
                    },
                ],
            }],
        };

        let (matches, truncated, _) = find_elements_with(
            root,
            "Copy thread ID",
            Some("button"),
            5,
            false,
            |node, include_children| FindNodeAttrs {
                raw_role: node.role.into(),
                raw_subrole: None,
                title: node.title.map(str::to_string),
                label: node.label.map(str::to_string),
                value: None,
                focused: false,
                selected: false,
                children: if include_children {
                    node.children.clone()
                } else {
                    vec![]
                },
            },
            |_node, role| {
                if role == "button" {
                    vec![ElementAction::Press]
                } else {
                    vec![]
                }
            },
            || false,
        );

        assert!(!truncated);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].1.id, "copy-btn");
        assert_eq!(matches[0].0.role, "button");
        assert!(
            matches[0]
                .0
                .path
                .iter()
                .any(|seg| seg.contains("Copy thread ID")),
            "path should preserve wrapper label: {:?}",
            matches[0].0.path
        );
    }

    #[test]
    fn apply_ax_window_geometry_shrinks_before_move_and_retries_clamped_cross_display_move() {
        let current = Rect {
            x: 100.0,
            y: 80.0,
            width: 1600.0,
            height: 1050.0,
        };
        let target_pos = Point {
            x: -1728.0,
            y: -1117.0,
        };
        let target_size = (1440.0, 900.0);
        let ops = std::cell::RefCell::new(Vec::new());
        let mut reads = 0usize;

        let actual = apply_ax_window_geometry(
            current,
            Some(target_pos),
            Some(target_size),
            42,
            |p| {
                ops.borrow_mut().push(format!("pos:{:.0},{:.0}", p.x, p.y));
                Ok(())
            },
            |w, h| {
                ops.borrow_mut().push(format!("size:{w:.0}x{h:.0}"));
                Ok(())
            },
            || {
                reads += 1;
                if reads == 1 {
                    // Simulate macOS clamping the first cross-display move at the display edge.
                    Some(Rect {
                        x: -1440.0,
                        y: -900.0,
                        width: 1440.0,
                        height: 900.0,
                    })
                } else {
                    Some(Rect {
                        x: target_pos.x,
                        y: target_pos.y,
                        width: target_size.0,
                        height: target_size.1,
                    })
                }
            },
        )
        .unwrap();

        assert_eq!(
            *ops.borrow(),
            vec![
                "size:1440x900",
                "pos:-1728,-1117",
                "size:1440x900",
                "pos:-1728,-1117",
                "size:1440x900",
            ]
        );
        assert_eq!(
            actual,
            Some(Rect {
                x: -1728.0,
                y: -1117.0,
                width: 1440.0,
                height: 900.0,
            })
        );
    }

    #[test]
    fn apply_ax_window_geometry_skips_pre_shrink_when_growing_or_moving_only() {
        let current = Rect {
            x: 100.0,
            y: 80.0,
            width: 800.0,
            height: 600.0,
        };
        let target_pos = Point {
            x: -1628.0,
            y: -1037.0,
        };
        let ops = std::cell::RefCell::new(Vec::new());
        let actual = apply_ax_window_geometry(
            current,
            Some(target_pos),
            None,
            7,
            |p| {
                ops.borrow_mut().push(format!("pos:{:.0},{:.0}", p.x, p.y));
                Ok(())
            },
            |w, h| {
                ops.borrow_mut().push(format!("size:{w:.0}x{h:.0}"));
                Ok(())
            },
            || {
                Some(Rect {
                    x: target_pos.x,
                    y: target_pos.y,
                    width: 800.0,
                    height: 600.0,
                })
            },
        )
        .unwrap();

        assert_eq!(*ops.borrow(), vec!["pos:-1628,-1037"]);
        assert_eq!(actual.unwrap().x, -1628.0);
    }

    #[test]
    fn apply_ax_window_geometry_retries_when_size_was_clamped_after_cross_display_move() {
        let current = Rect {
            x: 100.0,
            y: 80.0,
            width: 800.0,
            height: 600.0,
        };
        let target_pos = Point {
            x: 1500.0,
            y: 100.0,
        };
        let target_size = (2000.0, 1200.0);
        let ops = std::cell::RefCell::new(Vec::new());
        let mut reads = 0usize;

        let actual = apply_ax_window_geometry(
            current,
            Some(target_pos),
            Some(target_size),
            9,
            |p| {
                ops.borrow_mut().push(format!("pos:{:.0},{:.0}", p.x, p.y));
                Ok(())
            },
            |w, h| {
                ops.borrow_mut().push(format!("size:{w:.0}x{h:.0}"));
                Ok(())
            },
            || {
                reads += 1;
                if reads == 1 {
                    // Position landed accurately, but AXSize was clamped to source display dims.
                    Some(Rect {
                        x: target_pos.x,
                        y: target_pos.y,
                        width: 1440.0,
                        height: 900.0,
                    })
                } else {
                    Some(Rect {
                        x: target_pos.x,
                        y: target_pos.y,
                        width: target_size.0,
                        height: target_size.1,
                    })
                }
            },
        )
        .unwrap();

        assert_eq!(
            *ops.borrow(),
            vec![
                "pos:1500,100",
                "size:2000x1200",
                "pos:1500,100",
                "size:2000x1200",
            ]
        );
        assert_eq!(
            actual,
            Some(Rect {
                x: 1500.0,
                y: 100.0,
                width: 2000.0,
                height: 1200.0,
            })
        );
    }

    #[test]
    fn classify_focused_element_distinguishes_editable_non_editable_and_unknown() {
        // Native text inputs and terminals are Editable.
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.apple.Notes".into()),
                has_focused_window: true,
                role: Some("AXTextArea".into()),
                enabled: Some(true),
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::Editable
        );
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.apple.Safari".into()),
                has_focused_window: true,
                role: Some("AXTextField".into()),
                subrole: Some("AXSearchField".into()),
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::Editable
        );

        // Read-only or disabled text fields are NotEditable.
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                has_focused_window: true,
                role: Some("AXTextField".into()),
                enabled: Some(false),
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::NotEditable
        );
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                has_focused_window: true,
                role: Some("AXTextArea".into()),
                editable: Some(false),
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::NotEditable
        );

        // Rich contenteditable web elements (`AXEditableAncestor`, `AXEditable`, or
        // `AXInsertionPointLineNumber`) are Editable even when the focused leaf is `AXStaticText`
        // or `AXGroup`/`AXWebArea`.
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.apple.Safari".into()),
                has_focused_window: true,
                role: Some("AXStaticText".into()),
                has_editable_ancestor: true,
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::Editable
        );
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.google.Chrome".into()),
                has_focused_window: true,
                role: Some("AXGroup".into()),
                editable: Some(true),
                is_web_engine: true,
                web_ax_hydrated: true,
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::Editable
        );
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.google.Chrome".into()),
                has_focused_window: true,
                role: Some("AXGroup".into()),
                has_insertion_point: true,
                is_web_engine: true,
                web_ax_hydrated: true,
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::Editable
        );

        // Read-only web page body in Safari or hydrated Chromium (`AXWebArea` without editable
        // ancestor / insertion point / settable value) is NotEditable, while an unhydrated
        // web-engine container (`AXWebArea` / `AXGroup` / `AXScrollArea`) returns Unknown so we
        // never falsely block pasting into an unhydrated Electron/Chromium editor.
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.apple.Safari".into()),
                has_focused_window: true,
                role: Some("AXWebArea".into()),
                is_web_engine: false,
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::NotEditable
        );
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.google.Chrome".into()),
                has_focused_window: true,
                role: Some("AXWebArea".into()),
                is_web_engine: true,
                web_ax_hydrated: true,
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::NotEditable
        );
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.google.Chrome".into()),
                has_focused_window: true,
                role: Some("AXWebArea".into()),
                is_web_engine: true,
                web_ax_hydrated: false,
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::Unknown
        );
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.microsoft.VSCode".into()),
                has_focused_window: true,
                role: Some("AXGroup".into()),
                is_web_engine: true,
                web_ax_hydrated: false,
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::Unknown
        );

        // Buttons, sliders (even with settable AXValue), lists, and Finder desktop are NotEditable.
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                has_focused_window: true,
                role: Some("AXSlider".into()),
                value_settable: Some(true),
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::NotEditable
        );
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.apple.finder".into()),
                has_focused_window: false,
                role: None,
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::NotEditable
        );
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.apple.Preview".into()),
                has_focused_window: true,
                role: Some("AXScrollArea".into()),
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::NotEditable
        );

        // Custom GPU terminals/editors and unhydrated web views return Unknown so paste is not blocked.
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.mitchellh.ghostty".into()),
                has_focused_window: true,
                role: Some("AXWindow".into()),
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::Unknown
        );
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("com.google.Chrome".into()),
                has_focused_window: true,
                role: Some("AXWindow".into()),
                is_web_engine: true,
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::Unknown
        );
        assert_eq!(
            classify_focused_element(&FocusedElementProbe {
                bundle_id: Some("dev.zed.Zed".into()),
                has_focused_window: true,
                role: None,
                ..FocusedElementProbe::default()
            }),
            FocusedInputState::Unknown
        );
    }

    #[test]
    fn invoke_menu_nodes_handles_ellipsis_precedence_not_found_hints_and_disabled_items() {
        #[derive(Clone)]
        struct FakeMenuNode {
            id: &'static str,
            title: Option<&'static str>,
            enabled: Option<bool>,
            children: Vec<FakeMenuNode>,
            submenu: Option<Box<FakeMenuNode>>,
        }

        let menu_bar = FakeMenuNode {
            id: "menubar",
            title: None,
            enabled: None,
            submenu: None,
            children: vec![
                FakeMenuNode {
                    id: "app",
                    title: Some("Safari"),
                    enabled: Some(true),
                    children: vec![],
                    submenu: Some(Box::new(FakeMenuNode {
                        id: "app-menu",
                        title: None,
                        enabled: None,
                        submenu: None,
                        children: vec![
                            FakeMenuNode {
                                id: "about",
                                title: Some("About Safari"),
                                enabled: Some(true),
                                children: vec![],
                                submenu: None,
                            },
                            FakeMenuNode {
                                id: "sep-1",
                                title: Some(""),
                                enabled: None,
                                children: vec![],
                                submenu: None,
                            },
                            FakeMenuNode {
                                id: "settings",
                                title: Some("Settings…"),
                                enabled: Some(true),
                                children: vec![],
                                submenu: None,
                            },
                        ],
                    })),
                },
                FakeMenuNode {
                    id: "file",
                    title: Some("File"),
                    enabled: Some(true),
                    children: vec![],
                    submenu: Some(Box::new(FakeMenuNode {
                        id: "file-menu",
                        title: None,
                        enabled: None,
                        submenu: None,
                        children: vec![
                            FakeMenuNode {
                                id: "open-ellipsis",
                                title: Some("Open…"),
                                enabled: Some(true),
                                children: vec![],
                                submenu: None,
                            },
                            FakeMenuNode {
                                id: "open-exact",
                                title: Some("Open"),
                                enabled: Some(true),
                                children: vec![],
                                submenu: None,
                            },
                            FakeMenuNode {
                                id: "copy-disabled",
                                title: Some("Copy"),
                                enabled: Some(false),
                                children: vec![],
                                submenu: None,
                            },
                            FakeMenuNode {
                                id: "paste-unknown-enabled",
                                title: Some("Paste"),
                                enabled: None,
                                children: vec![],
                                submenu: None,
                            },
                        ],
                    })),
                },
            ],
        };

        let run = |path: &[&str]| -> (Result<String, RpcError>, Vec<&'static str>) {
            let owned: Vec<String> = path.iter().map(|s| (*s).to_string()).collect();
            let mut pressed = Vec::new();
            let res = invoke_menu_nodes(
                "Safari",
                &owned,
                menu_bar.clone(),
                |n| n.children.clone(),
                |n| n.title.map(str::to_string),
                |n| n.submenu.as_deref().cloned(),
                |n| n.enabled,
                |n| {
                    pressed.push(n.id);
                    Ok(())
                },
            );
            (res, pressed)
        };

        // Ellipsis normalization: ASCII `...` and omitted ellipsis both invoke `Settings…`.
        let (res, pressed) = run(&["Safari", "Settings..."]);
        assert!(res.is_ok(), "expected ok, got {res:?}");
        assert_eq!(pressed, vec!["settings"]);

        let (res, pressed) = run(&["Safari", "Settings"]);
        assert!(res.is_ok(), "expected ok, got {res:?}");
        assert_eq!(pressed, vec!["settings"]);

        // Exact match strictly beats earlier ellipsis-relaxed sibling (`Open` over `Open…`).
        let (res, pressed) = run(&["File", "Open"]);
        assert!(res.is_ok(), "expected ok, got {res:?}");
        assert_eq!(pressed, vec!["open-exact"]);

        // ASCII `...` prefers `Open…` over plain `Open`.
        let (res, pressed) = run(&["File", "Open..."]);
        assert!(res.is_ok(), "expected ok, got {res:?}");
        assert_eq!(pressed, vec!["open-ellipsis"]);

        // Disabled item (`AXEnabled == Some(false)`) returns BackendError and never calls AXPress.
        let (res, pressed) = run(&["File", "Copy"]);
        let err = res.unwrap_err();
        assert_eq!(err.code, ErrorCode::BackendError);
        assert!(err.message.contains("disabled"), "msg: {}", err.message);
        assert!(err.next.is_some());
        assert!(pressed.is_empty(), "disabled item must not be pressed");

        // Missing AXEnabled (`None`) is still invocable.
        let (res, pressed) = run(&["File", "Paste"]);
        assert!(res.is_ok(), "expected ok, got {res:?}");
        assert_eq!(pressed, vec!["paste-unknown-enabled"]);

        // NotFound lists non-empty sibling titles and filters out empty separator titles.
        let (res, pressed) = run(&["Safari", "Preferences"]);
        let err = res.unwrap_err();
        assert_eq!(err.code, ErrorCode::NotFound);
        let next = err.next.as_deref().unwrap_or("");
        assert!(next.contains("\"About Safari\""), "next: {next}");
        assert!(next.contains("\"Settings…\""), "next: {next}");
        assert!(!next.contains("\"\""), "separator must be filtered: {next}");
        assert!(pressed.is_empty());
    }

    #[test]
    fn should_fallback_from_batch_ax_error_classifies_terminal_vs_unsupported_errors() {
        // Unsupported batch query errors must fall back to individual attribute IPCs.
        assert!(should_fallback_from_batch_ax_error(
            ffi::K_AX_ERROR_NOT_IMPLEMENTED
        ));
        assert!(should_fallback_from_batch_ax_error(
            ffi::K_AX_ERROR_ATTRIBUTE_UNSUPPORTED
        ));

        // Terminal, timeout, invalid-element, and no-value errors must short-circuit.
        for err in [
            ffi::K_AX_ERROR_CANNOT_COMPLETE,
            ffi::K_AX_ERROR_INVALID_UI_ELEMENT,
            ffi::K_AX_ERROR_API_DISABLED,
            ffi::K_AX_ERROR_NO_VALUE,
            ffi::K_AX_ERROR_FAILURE,
            ffi::K_AX_ERROR_ILLEGAL_ARGUMENT,
            ffi::K_AX_ERROR_SUCCESS,
        ] {
            assert!(
                !should_fallback_from_batch_ax_error(err),
                "expected no fallback for AXError {err}"
            );
        }
    }

    #[test]
    fn resolve_batched_node_attrs_short_circuits_terminal_errors_and_falls_back_on_unsupported_or_truncated()
     {
        let make_attrs = |role: &str| BatchedNodeAttrs {
            raw_role: role.to_string(),
            title: Some("ok".to_string()),
            ..BatchedNodeAttrs::default()
        };

        // Complete batch result returns directly without running fallback.
        let mut fallback_calls = 0usize;
        let attrs = resolve_batched_node_attrs(Ok(Some(make_attrs("AXButton"))), || {
            fallback_calls += 1;
            make_attrs("AXFallback")
        });
        assert_eq!(attrs.raw_role, "AXButton");
        assert_eq!(fallback_calls, 0);

        // Truncated or null batch array (`Ok(None)`) runs fallback.
        let mut fallback_calls = 0usize;
        let attrs = resolve_batched_node_attrs(Ok(None), || {
            fallback_calls += 1;
            make_attrs("AXFallback")
        });
        assert_eq!(attrs.raw_role, "AXFallback");
        assert_eq!(fallback_calls, 1);

        // Batch-unsupported errors run fallback.
        for err in [
            ffi::K_AX_ERROR_NOT_IMPLEMENTED,
            ffi::K_AX_ERROR_ATTRIBUTE_UNSUPPORTED,
        ] {
            let mut fallback_calls = 0usize;
            let attrs = resolve_batched_node_attrs(Err(err), || {
                fallback_calls += 1;
                make_attrs("AXFallback")
            });
            assert_eq!(attrs.raw_role, "AXFallback", "AXError {err}");
            assert_eq!(fallback_calls, 1, "AXError {err}");
        }

        // Terminal/timeout errors skip fallback and return default empty attrs (`enabled: true`).
        for err in [
            ffi::K_AX_ERROR_CANNOT_COMPLETE,
            ffi::K_AX_ERROR_INVALID_UI_ELEMENT,
            ffi::K_AX_ERROR_API_DISABLED,
            ffi::K_AX_ERROR_NO_VALUE,
        ] {
            let mut fallback_calls = 0usize;
            let attrs = resolve_batched_node_attrs(Err(err), || {
                fallback_calls += 1;
                make_attrs("AXFallback")
            });
            assert_eq!(fallback_calls, 0, "AXError {err} must not invoke fallback");
            assert!(attrs.raw_role.is_empty());
            assert!(attrs.raw_subrole.is_none());
            assert!(attrs.title.is_none());
            assert!(attrs.label.is_none());
            assert!(attrs.value.is_none());
            assert!(!attrs.focused);
            assert!(!attrs.selected);
            assert!(attrs.enabled);
            assert!(attrs.bounds.is_none());
            assert!(attrs.children.is_empty());
        }
    }

    #[test]
    fn unpack_ax_children_sets_bounded_timeout_on_every_unpacked_child() {
        struct TimeoutRecorderGuard;
        impl TimeoutRecorderGuard {
            fn start() -> Self {
                RECORDED_TIMEOUTS.with(|slot| *slot.borrow_mut() = Some(Vec::new()));
                Self
            }
            fn take(&self) -> Vec<(usize, f32)> {
                RECORDED_TIMEOUTS.with(|slot| {
                    slot.borrow_mut()
                        .as_mut()
                        .map(std::mem::take)
                        .unwrap_or_default()
                })
            }
        }
        impl Drop for TimeoutRecorderGuard {
            fn drop(&mut self) {
                RECORDED_TIMEOUTS.with(|slot| *slot.borrow_mut() = None);
            }
        }

        const {
            assert!(AX_ELEMENT_TIMEOUT_SECS > 0.0 && AX_ELEMENT_TIMEOUT_SECS <= 0.5);
        }

        let pid = std::process::id() as i32;
        let child_a = AxElement::application(pid);
        let child_b = AxElement::application(1);
        let placeholder = cf_string("not-an-ax-element");
        let ptrs: [CFTypeRef; 3] = [
            child_a.as_raw().cast_const(),
            placeholder.as_ptr(),
            child_b.as_raw().cast_const(),
        ];
        // SAFETY: `ptrs` holds 3 valid CoreFoundation object pointers and `&raw const` passes
        // CoreFoundation's static callback table without creating a Rust reference.
        let raw_arr = unsafe {
            ffi::CFArrayCreate(
                ptr::null(),
                ptrs.as_ptr(),
                ptrs.len() as ffi::CFIndex,
                (&raw const ffi::kCFTypeArrayCallBacks).cast(),
            )
        };
        // SAFETY: `raw_arr` is a newly created +1 owned CFArrayRef (or null on failure).
        let arr = unsafe { CfOwned::from_owned(raw_arr) }.expect("CFArrayCreate failed");

        let recorder = TimeoutRecorderGuard::start();

        // SAFETY: `arr` is a valid retained `CFArrayRef`.
        let children = unsafe { unpack_ax_children(arr.as_ptr()) };
        let recorded = recorder.take();

        assert_eq!(children.len(), 2, "non-AX placeholder must be filtered out");
        assert_eq!(recorded.len(), 2, "each unpacked child must get a timeout");
        for (child, (raw_ptr, secs)) in children.iter().zip(recorded.iter()) {
            assert_eq!(*raw_ptr, child.as_raw() as usize);
            assert!(
                (*secs - AX_ELEMENT_TIMEOUT_SECS).abs() < f32::EPSILON && *secs <= 0.5,
                "expected timeout <= 0.5s, got {secs}"
            );
        }

        // Null and non-array inputs cleanly return empty and record no timeouts.
        // SAFETY: `unpack_ax_children` explicitly accepts null or any valid `CFTypeRef`.
        assert!(unsafe { unpack_ax_children(ptr::null()) }.is_empty());
        // SAFETY: `placeholder` is a valid retained `CFStringRef`.
        assert!(unsafe { unpack_ax_children(placeholder.as_ptr()) }.is_empty());
        assert!(recorder.take().is_empty());
    }

    #[test]
    fn collect_notification_banner_rects_extracts_exact_banners_and_falls_back_on_empty() {
        #[derive(Clone)]
        struct FakeNode {
            subrole: Option<&'static str>,
            bounds: Option<Rect>,
            children: Vec<FakeNode>,
        }

        let container = Rect {
            x: 0.0,
            y: 0.0,
            width: 1920.0,
            height: 1080.0,
        };
        let banner_a = Rect {
            x: 1560.0,
            y: 40.0,
            width: 345.0,
            height: 80.0,
        };
        let banner_b = Rect {
            x: 1560.0,
            y: 130.0,
            width: 345.0,
            height: 80.0,
        };

        // 1. Full-screen AXWindow wrapping two distinct Notification Center banners.
        let tree = vec![FakeNode {
            subrole: None,
            bounds: Some(container),
            children: vec![FakeNode {
                subrole: None,
                bounds: Some(container),
                children: vec![
                    FakeNode {
                        subrole: Some("AXNotificationCenterBanner"),
                        bounds: Some(banner_a),
                        children: vec![],
                    },
                    FakeNode {
                        subrole: Some("AXNotificationCenterAlert"),
                        bounds: Some(banner_b),
                        children: vec![],
                    },
                ],
            }],
        }];
        let found = collect_notification_banner_rects_with(
            tree,
            container,
            6,
            64,
            || false,
            |n| n.subrole.map(str::to_string),
            |n| n.bounds,
            |n| n.children.clone(),
        );
        assert_eq!(found, vec![banner_a, banner_b]);

        // 2. Full-screen container with no concrete sub-rects -> returns empty so caller keeps
        // the conservative full-display container warning.
        let opaque = vec![FakeNode {
            subrole: None,
            bounds: Some(container),
            children: vec![FakeNode {
                subrole: None,
                bounds: Some(Rect {
                    x: 10.0,
                    y: 10.0,
                    width: 10.0,
                    height: 10.0,
                }),
                children: vec![],
            }],
        }];
        let empty = collect_notification_banner_rects_with(
            opaque,
            container,
            6,
            64,
            || false,
            |n| n.subrole.map(str::to_string),
            |n| n.bounds,
            |n| n.children.clone(),
        );
        assert!(empty.is_empty());

        // 3. Compact top-level AXWindow without explicit banner subrole is also captured directly.
        let compact = vec![FakeNode {
            subrole: None,
            bounds: Some(banner_a),
            children: vec![],
        }];
        let compact_found = collect_notification_banner_rects_with(
            compact,
            container,
            6,
            64,
            || false,
            |n| n.subrole.map(str::to_string),
            |n| n.bounds,
            |n| n.children.clone(),
        );
        assert_eq!(compact_found, vec![banner_a]);
    }
}
