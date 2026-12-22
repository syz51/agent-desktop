use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use desktop_proto::{DEFAULT_MOUSE_DEADBAND_PX, Point};

use crate::clock::{Clock, SystemClock};

/// Maximum interval between two physical Esc presses to trigger the kill-switch.
pub const DOUBLE_ESC_WINDOW: Duration = Duration::from_millis(450);

#[derive(Default)]
struct KillSwitchState {
    last_esc: Option<Instant>,
    triggered_at: Option<DateTime<Utc>>,
}

/// Shared physical kill-switch state coordinating the OS global Esc monitor, the floating
/// Stop button, and the daemon's active control lease lifecycle.
///
/// Key invariants:
/// - Physical Esc presses are ignored completely while `control_active` is `false` (idle or
///   read-only observation), so normal user Esc presses never latch `stop_flag`.
/// - While `control_active` is `true`, triggering via Esc requires two physical Esc presses
///   within [`DOUBLE_ESC_WINDOW`] (450 ms) with no intervening non-Esc physical key.
/// - Clicking the floating Stop button immediately latches `stop_flag` while `control_active`
///   is `true`.
/// - Every state transition synchronizes through `state` so disarming and re-arming cannot race
///   with an in-flight Esc or Stop-button callback.
pub struct EscKillSwitch {
    stop_flag: Arc<AtomicBool>,
    control_active: Arc<AtomicBool>,
    clock: Arc<dyn Clock>,
    state: Mutex<KillSwitchState>,
}

impl EscKillSwitch {
    #[must_use]
    pub fn new(stop_flag: Arc<AtomicBool>, control_active: Arc<AtomicBool>) -> Self {
        Self::with_clock(stop_flag, control_active, Arc::new(SystemClock))
    }

    #[must_use]
    pub fn with_clock(
        stop_flag: Arc<AtomicBool>,
        control_active: Arc<AtomicBool>,
        clock: Arc<dyn Clock>,
    ) -> Self {
        Self {
            stop_flag,
            control_active,
            clock,
            state: Mutex::new(KillSwitchState::default()),
        }
    }

    #[must_use]
    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop_flag)
    }

    #[must_use]
    pub fn control_active(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.control_active)
    }

    #[must_use]
    pub fn is_control_active(&self) -> bool {
        self.control_active.load(Ordering::Acquire)
    }

    /// Arm or disarm the physical kill-switch when a mutating control lease starts or ends.
    /// Always clears any pending single-Esc timestamp so presses cannot span across sessions.
    pub fn set_control_active(&self, active: bool) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.last_esc = None;
        if active {
            st.triggered_at = None;
        }
        self.control_active.store(active, Ordering::Release);
    }

    /// Take the timestamp recorded when the user last triggered double-Esc or the Stop button.
    #[must_use]
    pub fn take_triggered_at(&self) -> Option<DateTime<Utc>> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .triggered_at
            .take()
    }

    /// Record a non-synthetic, non-repeat physical Esc press at `Instant::now()`.
    /// Returns `true` if this press completed a double-Esc and latched `stop_flag`.
    pub fn on_physical_esc(&self) -> bool {
        self.on_physical_esc_at(Instant::now())
    }

    /// Record a non-synthetic, non-repeat physical Esc press at an explicit timestamp `now`.
    /// Returns `true` if this press completed a double-Esc within [`DOUBLE_ESC_WINDOW`].
    pub fn on_physical_esc_at(&self, now: Instant) -> bool {
        if !self.control_active.load(Ordering::Acquire) {
            return false;
        }

        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if !self.control_active.load(Ordering::Acquire) {
            st.last_esc = None;
            return false;
        }

        if let Some(prev) = st.last_esc
            && now
                .checked_duration_since(prev)
                .is_some_and(|elapsed| elapsed <= DOUBLE_ESC_WINDOW)
        {
            st.last_esc = None;
            if self.control_active.swap(false, Ordering::AcqRel) {
                st.triggered_at = Some(self.clock.now());
                self.stop_flag.store(true, Ordering::Release);
                return true;
            }
            return false;
        }

        st.last_esc = Some(now);
        false
    }

    /// Clear any pending single-Esc arm when the user presses a different physical key, so
    /// unrelated sequences like `Esc -> j -> Esc` do not accidentally trigger the kill-switch.
    pub fn on_other_physical_key(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.last_esc = None;
    }

    /// Trigger an immediate stop from the floating Stop button while a control lease is active.
    /// Returns `true` if a control lease was active and `stop_flag` was latched.
    pub fn trigger_stop_button(&self) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.last_esc = None;
        if self.control_active.swap(false, Ordering::AcqRel) {
            st.triggered_at = Some(self.clock.now());
            self.stop_flag.store(true, Ordering::Release);
            true
        } else {
            false
        }
    }
}

/// Lifecycle state of the human-priority physical input yield-pause controller.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum YieldState {
    /// Not armed (idle or read-only observation); physical input is ignored.
    Disarmed,
    /// Armed during active HID control; physical mouse displacement past deadband or
    /// physical mouse click / non-Esc key press transitions to [`YieldState::Paused`].
    Running,
    /// Soft-paused because the human took control. The session lease stays alive until
    /// resumed (`resume()`) or hard-stopped (`EscKillSwitch`).
    Paused,
}

/// Physical user input event that caused [`YieldPause`] to pause active HID control.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PauseReason {
    MouseMoved,
    MouseClick,
    KeyPress,
}

impl PauseReason {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::MouseMoved => "physical mouse movement",
            Self::MouseClick => "physical mouse click",
            Self::KeyPress => "physical key press",
        }
    }
}

impl fmt::Display for PauseReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

struct YieldPauseInner {
    state: YieldState,
    enabled: bool,
    deadband_px: f64,
    anchor: Option<Point>,
    pause_reason: Option<PauseReason>,
    paused_at: Option<DateTime<Utc>>,
    resumed_at: Option<DateTime<Utc>>,
}

impl Default for YieldPauseInner {
    fn default() -> Self {
        Self {
            state: YieldState::Disarmed,
            enabled: true,
            deadband_px: DEFAULT_MOUSE_DEADBAND_PX,
            anchor: None,
            pause_reason: None,
            paused_at: None,
            resumed_at: None,
        }
    }
}

fn sanitize_deadband(deadband_px: f64) -> f64 {
    if deadband_px.is_finite() && deadband_px >= 0.0 {
        deadband_px
    } else {
        DEFAULT_MOUSE_DEADBAND_PX
    }
}

fn is_finite_point(pt: Point) -> bool {
    pt.x.is_finite() && pt.y.is_finite()
}

/// Human-priority physical mouse/keyboard yield-pause state machine.
///
/// Key invariants:
/// - Completely inert while [`YieldState::Disarmed`] (idle or read-only observation).
/// - When armed during active HID control and `enabled` is `true`, physical mouse displacement
///   strictly past `deadband_px` (Euclidean distance from the cursor anchor), physical mouse
///   clicks (`LeftMouseDown`/`RightMouseDown`), or physical non-Esc key presses transition
///   `Running -> Paused` without releasing the session lease.
/// - Synthetic agent events (stamped with `SYNTHETIC_MARK`) never trigger pause. Synthetic mouse
///   moves update the cursor anchor while `Running` so subsequent small physical jitter does not
///   measure displacement from a stale pre-action cursor position.
/// - Physical `Esc` is ignored here so [`EscKillSwitch`] continues to own instant Double-Esc hard
///   abort in both `Running` and `Paused` states.
pub struct YieldPause {
    paused_flag: Arc<AtomicBool>,
    armed_flag: Arc<AtomicBool>,
    clock: Arc<dyn Clock>,
    state: Mutex<YieldPauseInner>,
}

impl YieldPause {
    #[must_use]
    pub fn new(paused_flag: Arc<AtomicBool>) -> Self {
        Self::with_clock(paused_flag, Arc::new(SystemClock))
    }

    #[must_use]
    pub fn with_clock(paused_flag: Arc<AtomicBool>, clock: Arc<dyn Clock>) -> Self {
        Self {
            paused_flag,
            armed_flag: Arc::new(AtomicBool::new(false)),
            clock,
            state: Mutex::new(YieldPauseInner::default()),
        }
    }

    #[must_use]
    pub fn paused_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.paused_flag)
    }

    #[must_use]
    pub fn is_paused(&self) -> bool {
        self.paused_flag.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn is_armed(&self) -> bool {
        self.armed_flag.load(Ordering::Acquire)
    }

    #[must_use]
    pub fn state(&self) -> YieldState {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).state
    }

    #[must_use]
    pub fn pause_reason(&self) -> Option<PauseReason> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .pause_reason
    }

    #[must_use]
    pub fn paused_at(&self) -> Option<DateTime<Utc>> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .paused_at
    }

    #[must_use]
    pub fn resumed_at(&self) -> Option<DateTime<Utc>> {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .resumed_at
    }

    #[must_use]
    pub fn anchor(&self) -> Option<Point> {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).anchor
    }

    #[must_use]
    pub fn config(&self) -> (bool, f64) {
        let st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        (st.enabled, st.deadband_px)
    }

    /// Update yield-pause policy (`yield_on_mouse_move` and `mouse_deadband_px`).
    pub fn configure(&self, enabled: bool, deadband_px: f64) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.enabled = enabled;
        st.deadband_px = sanitize_deadband(deadband_px);
    }

    /// Arm yield-pause for active HID control with an optional initial cursor anchor.
    ///
    /// If already [`YieldState::Paused`], remains paused so racing control calls never silently
    /// override a user yield-pause without an explicit `resume()`.
    pub fn arm(&self, anchor: Option<Point>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let clean_anchor = anchor.filter(|p| is_finite_point(*p));
        match st.state {
            YieldState::Disarmed => {
                st.state = YieldState::Running;
                st.anchor = clean_anchor;
                st.pause_reason = None;
                st.paused_at = None;
                self.paused_flag.store(false, Ordering::Release);
                self.armed_flag.store(true, Ordering::Release);
            }
            YieldState::Running => {
                if clean_anchor.is_some() {
                    st.anchor = clean_anchor;
                }
                self.armed_flag.store(true, Ordering::Release);
            }
            YieldState::Paused => {
                // Keep paused until explicitly resumed or disarmed.
            }
        }
    }

    /// Disarm yield-pause completely (on lease release, expiry, or hard stop).
    pub fn disarm(&self) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        st.state = YieldState::Disarmed;
        st.anchor = None;
        st.pause_reason = None;
        st.paused_at = None;
        self.paused_flag.store(false, Ordering::Release);
        self.armed_flag.store(false, Ordering::Release);
    }

    /// Re-anchor cursor position while running (e.g. after synthetic pointer motion).
    pub fn reset_anchor(&self, anchor: Option<Point>) {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.state == YieldState::Running {
            st.anchor = anchor.filter(|p| is_finite_point(*p));
        }
    }

    /// Process a mouse-moved event at `point`.
    ///
    /// Returns `true` iff this event transitioned `Running -> Paused`.
    pub fn on_mouse_move(&self, point: Point, synthetic: bool) -> bool {
        if !self.armed_flag.load(Ordering::Acquire) || !is_finite_point(point) {
            return false;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.state != YieldState::Running {
            return false;
        }
        if synthetic {
            // Keep anchor synchronized with synthetic cursor warps so the next tiny physical
            // tremor is measured from the current cursor location, not a stale anchor.
            st.anchor = Some(point);
            return false;
        }
        if !st.enabled {
            return false;
        }
        let Some(anchor) = st.anchor else {
            st.anchor = Some(point);
            return false;
        };
        let distance = (point.x - anchor.x).hypot(point.y - anchor.y);
        if distance > st.deadband_px {
            self.enter_paused(&mut st, PauseReason::MouseMoved);
            true
        } else {
            false
        }
    }

    /// Process a mouse button press (`LeftMouseDown` / `RightMouseDown`).
    ///
    /// Returns `true` iff this event transitioned `Running -> Paused`.
    pub fn on_mouse_down(&self, synthetic: bool) -> bool {
        if synthetic || !self.armed_flag.load(Ordering::Acquire) {
            return false;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.state != YieldState::Running || !st.enabled {
            return false;
        }
        self.enter_paused(&mut st, PauseReason::MouseClick);
        true
    }

    /// Process a key-down event. Synthetic events and physical `Esc` presses are ignored here
    /// (`Esc` is reserved for [`EscKillSwitch`] Double-Esc hard abort).
    ///
    /// Returns `true` iff this event transitioned `Running -> Paused`.
    pub fn on_key_down(&self, synthetic: bool, is_esc: bool) -> bool {
        if synthetic || is_esc || !self.armed_flag.load(Ordering::Acquire) {
            return false;
        }
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.state != YieldState::Running || !st.enabled {
            return false;
        }
        self.enter_paused(&mut st, PauseReason::KeyPress);
        true
    }

    /// Manually pause an armed running session (primarily for tests or direct triggers).
    pub fn pause(&self, reason: PauseReason) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.state != YieldState::Running {
            return false;
        }
        self.enter_paused(&mut st, reason);
        true
    }

    /// Resume a paused session back into [`YieldState::Running`] with an optional fresh cursor
    /// anchor. Returns `true` iff the state was [`YieldState::Paused`].
    pub fn resume(&self, new_anchor: Option<Point>) -> bool {
        let mut st = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if st.state != YieldState::Paused {
            return false;
        }
        st.state = YieldState::Running;
        st.anchor = new_anchor.filter(|p| is_finite_point(*p));
        st.pause_reason = None;
        st.resumed_at = Some(self.clock.now());
        self.paused_flag.store(false, Ordering::Release);
        true
    }

    fn enter_paused(&self, st: &mut YieldPauseInner, reason: PauseReason) {
        st.state = YieldState::Paused;
        st.pause_reason = Some(reason);
        st.paused_at = Some(self.clock.now());
        self.paused_flag.store(true, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use chrono::Duration as ChronoDuration;

    use super::*;
    use crate::clock::MockClock;

    fn make_switch() -> EscKillSwitch {
        EscKillSwitch::new(
            Arc::new(AtomicBool::new(false)),
            Arc::new(AtomicBool::new(false)),
        )
    }

    fn pt(x: f64, y: f64) -> Point {
        Point { x, y }
    }

    #[test]
    fn idle_esc_never_latches_stop_flag() {
        let ks = make_switch();
        let t0 = Instant::now();

        assert!(!ks.on_physical_esc_at(t0));
        assert!(!ks.on_physical_esc_at(t0 + Duration::from_millis(100)));
        assert!(!ks.on_physical_esc_at(t0 + Duration::from_millis(200)));
        assert!(!ks.stop_flag().load(Ordering::Acquire));

        // Even activating control immediately afterward must not pair with an idle Esc.
        ks.set_control_active(true);
        assert!(!ks.on_physical_esc_at(t0 + Duration::from_millis(250)));
        assert!(!ks.stop_flag().load(Ordering::Acquire));
    }

    #[test]
    fn single_esc_ignored_and_double_esc_within_450ms_triggers() {
        let ks = make_switch();
        ks.set_control_active(true);
        let t0 = Instant::now();

        // First Esc only arms the window; stop_flag stays false.
        assert!(!ks.on_physical_esc_at(t0));
        assert!(!ks.stop_flag().load(Ordering::Acquire));
        assert!(ks.is_control_active());

        // Second Esc outside 450 ms (451 ms) does NOT trigger; becomes the new first Esc.
        let t1 = t0 + Duration::from_millis(451);
        assert!(!ks.on_physical_esc_at(t1));
        assert!(!ks.stop_flag().load(Ordering::Acquire));

        // Exact 450 ms boundary from t1 DOES trigger.
        let t2 = t1 + DOUBLE_ESC_WINDOW;
        assert!(ks.on_physical_esc_at(t2));
        assert!(ks.stop_flag().load(Ordering::Acquire));
        assert!(!ks.is_control_active());
        assert!(ks.take_triggered_at().is_some());
    }

    #[test]
    fn intervening_physical_key_resets_double_esc_window() {
        let ks = make_switch();
        ks.set_control_active(true);
        let t0 = Instant::now();

        assert!(!ks.on_physical_esc_at(t0));
        ks.on_other_physical_key();
        assert!(!ks.on_physical_esc_at(t0 + Duration::from_millis(150)));
        assert!(!ks.stop_flag().load(Ordering::Acquire));

        // Follow-up Esc within 450 ms of the second Esc triggers cleanly.
        assert!(ks.on_physical_esc_at(t0 + Duration::from_millis(350)));
        assert!(ks.stop_flag().load(Ordering::Acquire));
    }

    #[test]
    fn disarming_clears_pending_first_esc_across_sessions() {
        let ks = make_switch();
        ks.set_control_active(true);
        let t0 = Instant::now();

        assert!(!ks.on_physical_esc_at(t0));
        ks.set_control_active(false);
        ks.set_control_active(true);

        // Esc within 100 ms in the new session must not pair with the previous session's Esc.
        assert!(!ks.on_physical_esc_at(t0 + Duration::from_millis(100)));
        assert!(!ks.stop_flag().load(Ordering::Acquire));
    }

    #[test]
    fn stop_button_only_latches_when_active() {
        let ks = make_switch();
        assert!(!ks.trigger_stop_button());
        assert!(!ks.stop_flag().load(Ordering::Acquire));

        ks.set_control_active(true);
        assert!(ks.trigger_stop_button());
        assert!(ks.stop_flag().load(Ordering::Acquire));
        assert!(!ks.is_control_active());
        assert!(ks.take_triggered_at().is_some());
    }

    #[test]
    fn yield_pause_ignores_events_while_disarmed_or_disabled() {
        let clock = Arc::new(MockClock::new(Utc::now()));
        let yp = YieldPause::with_clock(Arc::new(AtomicBool::new(false)), clock);

        assert_eq!(yp.state(), YieldState::Disarmed);
        assert!(!yp.is_armed());
        assert!(!yp.is_paused());

        // Disarmed: ignores all mouse/key events.
        assert!(!yp.on_mouse_move(pt(0.0, 0.0), false));
        assert!(!yp.on_mouse_move(pt(500.0, 500.0), false));
        assert!(!yp.on_mouse_down(false));
        assert!(!yp.on_key_down(false, false));
        assert!(!yp.is_paused());

        // Armed but disabled via policy (`yield_on_mouse_move = false`).
        yp.configure(false, 16.0);
        yp.arm(Some(pt(100.0, 100.0)));
        assert_eq!(yp.state(), YieldState::Running);
        assert!(!yp.on_mouse_move(pt(400.0, 400.0), false));
        assert!(!yp.on_mouse_down(false));
        assert!(!yp.on_key_down(false, false));
        assert!(!yp.is_paused());
    }

    #[test]
    fn yield_pause_euclidean_deadband_boundary_math() {
        let t0 = Utc::now();
        let clock = Arc::new(MockClock::new(t0));
        let yp = YieldPause::with_clock(Arc::new(AtomicBool::new(false)), clock.clone());

        yp.configure(true, 16.0);
        yp.arm(Some(pt(100.0, 200.0)));

        // Exactly on axis at 16.0 px -> within deadband (does NOT pause).
        assert!(!yp.on_mouse_move(pt(116.0, 200.0), false));
        assert!(!yp.on_mouse_move(pt(100.0, 184.0), false));
        assert!(!yp.is_paused());

        // Diagonal 11x11 => hypot ≈ 15.556 <= 16.0 -> within deadband.
        assert!(!yp.on_mouse_move(pt(111.0, 211.0), false));
        assert!(!yp.is_paused());

        // Non-finite coordinates are safely ignored.
        assert!(!yp.on_mouse_move(pt(f64::NAN, 200.0), false));
        assert!(!yp.on_mouse_move(pt(f64::INFINITY, 200.0), false));
        assert!(!yp.is_paused());

        // Diagonal 12x12 => hypot ≈ 16.97 > 16.0 -> triggers pause!
        clock.advance(ChronoDuration::seconds(3));
        assert!(yp.on_mouse_move(pt(112.0, 212.0), false));
        assert!(yp.is_paused());
        assert_eq!(yp.state(), YieldState::Paused);
        assert_eq!(yp.pause_reason(), Some(PauseReason::MouseMoved));
        assert_eq!(yp.paused_at(), Some(t0 + ChronoDuration::seconds(3)));

        // Subsequent moves while already paused return false (edge-triggered).
        assert!(!yp.on_mouse_move(pt(500.0, 500.0), false));

        // Exact integer 3-4-5 diagonal at deadband = 20.0: dx=12, dy=16 => hypot == 20.0 stays running,
        // while dx=12, dy=16.1 => hypot > 20.0 pauses.
        yp.resume(Some(pt(100.0, 200.0)));
        yp.configure(true, 20.0);
        assert!(!yp.on_mouse_move(pt(112.0, 216.0), false));
        assert!(!yp.is_paused());
        assert!(yp.on_mouse_move(pt(112.0, 216.1), false));
        assert!(yp.is_paused());

        // Zero deadband: any strictly positive displacement triggers pause, 0.0 does not.
        yp.resume(Some(pt(50.0, 50.0)));
        yp.configure(true, 0.0);
        assert!(!yp.on_mouse_move(pt(50.0, 50.0), false));
        assert!(yp.on_mouse_move(pt(50.5, 50.0), false));
        assert!(yp.is_paused());
    }

    #[test]
    fn yield_pause_lazy_anchor_when_armed_without_cursor_position() {
        let yp = YieldPause::new(Arc::new(AtomicBool::new(false)));
        yp.arm(None);
        assert_eq!(yp.anchor(), None);

        // First physical move establishes anchor without pausing.
        assert!(!yp.on_mouse_move(pt(300.0, 400.0), false));
        assert_eq!(yp.anchor(), Some(pt(300.0, 400.0)));
        assert!(!yp.is_paused());

        // Second move within 16 px stays running.
        assert!(!yp.on_mouse_move(pt(310.0, 405.0), false));
        assert!(!yp.is_paused());

        // Move > 16 px from anchor pauses.
        assert!(yp.on_mouse_move(pt(317.0, 400.0), false));
        assert!(yp.is_paused());
    }

    #[test]
    fn yield_pause_filters_synthetic_events_and_reanchors_on_synthetic_moves() {
        let yp = YieldPause::new(Arc::new(AtomicBool::new(false)));
        yp.arm(Some(pt(10.0, 10.0)));

        // Synthetic mouse moves, clicks, and key presses NEVER trigger pause.
        assert!(!yp.on_mouse_move(pt(800.0, 600.0), true));
        assert!(!yp.on_mouse_down(true));
        assert!(!yp.on_key_down(true, false));
        assert!(!yp.is_paused());

        // Anchor moved with synthetic pointer to (800, 600), so small physical jitter stays running.
        assert_eq!(yp.anchor(), Some(pt(800.0, 600.0)));
        assert!(!yp.on_mouse_move(pt(805.0, 604.0), false));
        assert!(!yp.is_paused());

        // Physical displacement > 16 px from the synthetic location pauses cleanly.
        assert!(yp.on_mouse_move(pt(820.0, 600.0), false));
        assert!(yp.is_paused());
    }

    #[test]
    fn yield_pause_physical_click_and_non_esc_key_pause_while_esc_stays_with_kill_switch() {
        let t0 = Utc::now();
        let clock = Arc::new(MockClock::new(t0));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let control_active = Arc::new(AtomicBool::new(false));
        let ks = EscKillSwitch::with_clock(
            Arc::clone(&stop_flag),
            Arc::clone(&control_active),
            clock.clone(),
        );
        let yp = YieldPause::with_clock(Arc::new(AtomicBool::new(false)), clock.clone());

        ks.set_control_active(true);
        yp.arm(Some(pt(0.0, 0.0)));

        // Physical Esc is ignored by YieldPause (handled by EscKillSwitch).
        assert!(!yp.on_key_down(false, true));
        assert!(!yp.is_paused());

        // Physical non-Esc key pauses cleanly.
        assert!(yp.on_key_down(false, false));
        assert_eq!(yp.pause_reason(), Some(PauseReason::KeyPress));
        assert!(yp.is_paused());

        // Re-arming while paused must NOT silently unpause.
        yp.arm(Some(pt(50.0, 50.0)));
        assert!(yp.is_paused());

        // Resume transitions back to Running and records resumed_at timestamp.
        clock.advance(ChronoDuration::seconds(5));
        assert!(yp.resume(Some(pt(50.0, 50.0))));
        assert!(!yp.is_paused());
        assert_eq!(yp.state(), YieldState::Running);
        assert_eq!(yp.resumed_at(), Some(t0 + ChronoDuration::seconds(5)));
        assert!(!yp.resume(None)); // Already running.

        // Physical click pauses cleanly.
        assert!(yp.on_mouse_down(false));
        assert_eq!(yp.pause_reason(), Some(PauseReason::MouseClick));
        assert!(yp.is_paused());

        // Even while paused, Double-Esc via EscKillSwitch remains an instant hard stop.
        let now = Instant::now();
        assert!(!ks.on_physical_esc_at(now));
        assert!(ks.on_physical_esc_at(now + Duration::from_millis(120)));
        assert!(stop_flag.load(Ordering::Acquire));
        assert!(!ks.is_control_active());

        // Disarm clears paused state cleanly on hard stop / teardown.
        yp.disarm();
        assert_eq!(yp.state(), YieldState::Disarmed);
        assert!(!yp.is_paused());
        assert!(!yp.is_armed());
    }

    #[test]
    fn yield_pause_sanitizes_invalid_deadband_config() {
        let yp = YieldPause::new(Arc::new(AtomicBool::new(false)));
        yp.configure(true, -5.0);
        assert!((yp.config().1 - DEFAULT_MOUSE_DEADBAND_PX).abs() < f64::EPSILON);
        yp.configure(true, f64::NAN);
        assert!((yp.config().1 - DEFAULT_MOUSE_DEADBAND_PX).abs() < f64::EPSILON);
    }
}
