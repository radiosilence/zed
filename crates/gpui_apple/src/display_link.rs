use block2::RcBlock;
use gpui::FrameCadence;
use objc2::{
    AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, Message, define_class, msg_send,
    rc::Retained,
    runtime::{AnyObject, Sel},
    sel,
};
use objc2_core_foundation::{CFRetained, CFRunLoop, kCFRunLoopCommonModes};
use objc2_foundation::{
    NSDefaultRunLoopMode, NSObject, NSObjectProtocol, NSPort, NSRunLoop, NSRunLoopCommonModes,
};
pub use objc2_quartz_core::CADisplayLink;
use objc2_quartz_core::{CAFrameRateRange, CAFrameRateRangeDefault};
use std::{
    cell::{Cell, RefCell},
    marker::PhantomData,
    sync::OnceLock,
    thread::ThreadId,
    time::Duration,
};

struct DisplayLinkTargetIvars {
    callback: Box<dyn Fn()>,
}

define_class!(
    // SAFETY: `NSObject` has no subclassing requirements.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = DisplayLinkTargetIvars]
    struct DisplayLinkTarget;

    unsafe impl NSObjectProtocol for DisplayLinkTarget {}

    impl DisplayLinkTarget {
        #[unsafe(method(displayLinkFired:))]
        fn display_link_fired(&self, _link: &CADisplayLink) {
            // The callback may drop its `DisplayLink`, which calls `invalidate`
            // and releases the link's strong reference to `self`.
            let target = self.retain();
            (target.ivars().callback)();
        }
    }
);

impl DisplayLinkTarget {
    fn new(main_thread: MainThreadMarker, callback: impl Fn() + 'static) -> Retained<Self> {
        let this = Self::alloc(main_thread).set_ivars(DisplayLinkTargetIvars {
            callback: Box::new(callback),
        });
        // SAFETY: `NSObject`'s `init` is its designated initializer.
        unsafe { msg_send![super(this), init] }
    }
}

struct PresentThreadTargetIvars {
    callback: Box<dyn Fn(&CADisplayLink) + Send + Sync>,
}

define_class!(
    // SAFETY: `NSObject` has no subclassing requirements.
    #[unsafe(super(NSObject))]
    #[ivars = PresentThreadTargetIvars]
    struct PresentThreadTarget;

    unsafe impl NSObjectProtocol for PresentThreadTarget {}

    impl PresentThreadTarget {
        #[unsafe(method(displayLinkFired:))]
        fn display_link_fired(&self, link: &CADisplayLink) {
            // The link may be invalidated while this runs.
            let target = self.retain();
            (target.ivars().callback)(link);
        }
    }
);

impl PresentThreadTarget {
    fn new(callback: impl Fn(&CADisplayLink) + Send + Sync + 'static) -> Retained<Self> {
        let this = Self::alloc().set_ivars(PresentThreadTargetIvars {
            callback: Box::new(callback),
        });
        // SAFETY: `NSObject`'s `init` is its designated initializer.
        unsafe { msg_send![super(this), init] }
    }
}

/// The thread that presents frames off the main thread, started the first
/// time a link is put on it and kept for the process.
struct PresentThread {
    run_loop: Retained<NSRunLoop>,
    cf_run_loop: CFRetained<CFRunLoop>,
    thread: ThreadId,
}

// SAFETY: the run loop is only handed to `addToRunLoop:forMode:`, which adds
// the link as a source of it, and to `CFRunLoopPerformBlock` and
// `CFRunLoopWakeUp`; all three may be called from any thread.
unsafe impl Send for PresentThread {}
// SAFETY: as for `Send`.
unsafe impl Sync for PresentThread {}

impl PresentThread {
    fn get() -> &'static Self {
        static THREAD: OnceLock<PresentThread> = OnceLock::new();
        THREAD.get_or_init(|| {
            let (sender, receiver) = std::sync::mpsc::sync_channel(1);
            std::thread::Builder::new()
                .name("gpui-present".into())
                .spawn(move || {
                    // Presents are on the display's deadline, as the main
                    // thread's are.
                    // SAFETY: sets this thread's own QoS class.
                    unsafe {
                        libc::pthread_set_qos_class_self_np(
                            libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE,
                            0,
                        );
                    }
                    let run_loop = NSRunLoop::currentRunLoop();
                    let cf_run_loop = CFRunLoop::current().expect("the thread's run loop");
                    // A port keeps the run loop waiting while no link is on it.
                    let port = NSPort::port();
                    // SAFETY: the port and mode are valid, and this is the
                    // run loop's own thread.
                    unsafe { run_loop.addPort_forMode(&port, NSDefaultRunLoopMode) };
                    sender
                        .send(PresentThread {
                            run_loop: run_loop.clone(),
                            cf_run_loop,
                            thread: std::thread::current().id(),
                        })
                        .ok();
                    run_loop.run();
                })
                .expect("spawning the present thread");
            receiver.recv().expect("the present thread's run loop")
        })
    }

    /// Runs `work` on the present thread as its run loop next turns, after
    /// any work asked for before it.
    fn perform(&self, work: impl FnOnce() + 'static) {
        let work = Cell::new(Some(work));
        let block = RcBlock::new(move || {
            if let Some(work) = work.take() {
                work();
            }
        });
        // SAFETY: the mode is the run loop's common modes, which its default
        // mode is among, and the run loop copies the block. The block runs
        // once, on the present thread, which is the only place its captures
        // are used.
        unsafe {
            self.cf_run_loop.perform_block(
                kCFRunLoopCommonModes.map(|mode| mode.as_ref()),
                Some(&block),
            );
        }
        self.cf_run_loop.wake_up();
    }

    /// Runs `work` on the present thread after any work asked for before
    /// it, and returns once it has run. Work on the present thread never
    /// waits for the main thread, so the main thread may wait for it.
    fn perform_and_wait(&self, work: impl FnOnce() + 'static) {
        if std::thread::current().id() == self.thread {
            work();
            return;
        }
        let (sender, receiver) = std::sync::mpsc::sync_channel(1);
        self.perform(move || {
            work();
            sender.send(()).ok();
        });
        receiver.recv().ok();
    }
}

/// A `CADisplayLink` whose ticks run on the present thread, shared by every
/// such link, for presenting frames there while the main thread sleeps.
/// It starts paused; it is paused, resumed, paced and invalidated on the
/// present thread, in the order asked.
pub struct PresentThreadLink {
    link: Retained<CADisplayLink>,
    // The link retains its target; holding it too keeps it alive until the
    // link is invalidated on the present thread.
    target: Retained<NSObject>,
    _not_send: PhantomData<*const ()>,
}

impl PresentThreadLink {
    /// Makes the link with `create(target, selector)` on this thread, as
    /// `NSView`'s `displayLinkWithTarget:selector:` must be, and puts it on
    /// the present thread, where `callback` runs at each tick.
    pub fn new(
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn(&CADisplayLink) + Send + Sync + 'static,
    ) -> Self {
        let target = PresentThreadTarget::new(callback);
        let link = create(&target, sel!(displayLinkFired:));
        link.setPaused(true);
        // SAFETY: the present thread's run loop runs for the life of the
        // process, and its sources may be added from any thread.
        unsafe { link.addToRunLoop_forMode(&PresentThread::get().run_loop, NSRunLoopCommonModes) };
        Self {
            link,
            target: Retained::into_super(target),
            _not_send: PhantomData,
        }
    }

    pub fn set_paused(&self, paused: bool) {
        let link = self.link.clone();
        PresentThread::get().perform(move || link.setPaused(paused));
    }

    /// Asks the link for `range`, the rates a paced cadence wants.
    pub fn set_frame_rate_range(&self, range: CAFrameRateRange) {
        let link = self.link.clone();
        PresentThread::get().perform(move || link.setPreferredFrameRateRange(range));
    }

    pub fn is_paused(&self) -> bool {
        self.link.isPaused()
    }
}

impl Drop for PresentThreadLink {
    fn drop(&mut self) {
        // The link is invalidated on the thread its ticks run on, and the
        // target lives until then, so no tick runs without it. The drop waits,
        // so the window the callback serves outlives every tick.
        let link = self.link.clone();
        let target = self.target.clone();
        PresentThread::get().perform_and_wait(move || {
            link.invalidate();
            drop(target);
        });
    }
}

/// A main-run-loop `CADisplayLink` shared across Apple platforms (macOS 14+ and
/// iOS/iPadOS).
///
/// Unlike `CAMetalDisplayLink`, `CADisplayLink` only paces frames: the renderer
/// acquires drawables from `CAMetalLayer` and presents them immediately instead
/// of queuing them for a `targetPresentationTimestamp` several refreshes ahead.
pub struct DisplayLink {
    link: Retained<CADisplayLink>,
    target: Retained<DisplayLinkTarget>,
    invalidated: Cell<bool>,
    _main_thread: MainThreadMarker,
}

impl DisplayLink {
    /// Starts delivering vsync ticks on the main run loop in common modes using
    /// the `CADisplayLink` returned by `create(target, selector)`.
    pub fn new(
        main_thread: MainThreadMarker,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        Self::build(main_thread, false, create, callback)
    }

    /// Creates a `CADisplayLink` registered on the main run loop in common
    /// modes, initially paused until [`Self::set_paused`] resumes it.
    pub fn new_paused(
        main_thread: MainThreadMarker,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        Self::build(main_thread, true, create, callback)
    }

    fn build(
        main_thread: MainThreadMarker,
        paused: bool,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        let target = DisplayLinkTarget::new(main_thread, callback);
        let link = Self::attach(&target, paused, create);
        Self {
            link,
            target,
            invalidated: Cell::new(false),
            _main_thread: main_thread,
        }
    }

    fn attach(
        target: &DisplayLinkTarget,
        paused: bool,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
    ) -> Retained<CADisplayLink> {
        let link = create(target, sel!(displayLinkFired:));
        link.setPaused(paused);
        // SAFETY: `DisplayLinkTarget` is main-thread-only, so this runs on the
        // main thread, and the main run loop outlives the link.
        unsafe { link.addToRunLoop_forMode(&NSRunLoop::mainRunLoop(), NSRunLoopCommonModes) };
        link
    }

    /// Replaces the `CADisplayLink` with a new one from `create`, keeping the
    /// callback and paused state. Does nothing once invalidated.
    pub fn recreate(&mut self, create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>) {
        if self.is_invalidated() {
            return;
        }
        let paused = self.is_paused();
        self.link.invalidate();
        self.link = Self::attach(&self.target, paused, create);
    }

    /// Starts delivering vsync ticks for the main display on iOS/iPadOS.
    #[cfg(target_os = "ios")]
    pub fn for_main_display(main_thread: MainThreadMarker, callback: impl Fn() + 'static) -> Self {
        Self::new(
            main_thread,
            |target, selector| {
                // SAFETY: `DisplayLink::new` supplies a target implementing `selector`.
                unsafe { CADisplayLink::displayLinkWithTarget_selector(target, selector) }
            },
            callback,
        )
    }

    pub fn set_paused(&self, paused: bool) {
        self.link.setPaused(paused);
    }

    pub fn is_paused(&self) -> bool {
        self.link.isPaused()
    }

    pub fn invalidate(&self) {
        if !self.invalidated.replace(true) {
            self.link.invalidate();
        }
    }

    pub fn is_invalidated(&self) -> bool {
        self.invalidated.get()
    }
}

impl Drop for DisplayLink {
    fn drop(&mut self) {
        self.invalidate();
    }
}

/// The frame rates a display link is asked for while the windows it serves
/// want frames at `cadence`: the display's own range for every refresh, and
/// as often as a paced cadence asks and no more, so that the display can
/// refresh no faster. `None` while they want none, leaving the range as it
/// is: an idle link is paused instead.
pub fn frame_rate_range(cadence: FrameCadence) -> Option<CAFrameRateRange> {
    match cadence {
        // SAFETY: a constant QuartzCore exports, read by value.
        FrameCadence::EveryRefresh => Some(unsafe { CAFrameRateRangeDefault }),
        FrameCadence::Paced(interval) => {
            // Slower than a frame a second gains nothing a link can show.
            let rate = (1.0 / interval.as_secs_f64()).max(1.0) as f32;
            Some(CAFrameRateRange {
                minimum: rate,
                maximum: rate,
                preferred: rate,
            })
        }
        FrameCadence::Idle => None,
    }
}

/// The slowest pace at which a window's link keeps its rate for a present
/// asked for with no frame drawn: a shader's uniforms written, a dynamic
/// colour set turning. At most a twentieth of a second late, it is shown
/// without the link going back to every refresh, and so a shader written
/// as often as it is paced, as level meters are, never flips the rate.
const PRESENT_PACE: Duration = Duration::from_millis(50);

/// Whether a window wanting frames at `cadence` can wait for its next
/// paced frame to show a present asked for with no frame drawn, rather
/// than its link going back to every refresh.
pub fn paces_presents(cadence: FrameCadence) -> bool {
    matches!(cadence, FrameCadence::Paced(interval) if interval <= PRESENT_PACE)
}

#[derive(Debug, Clone, Copy)]
pub struct DisplayLinkDebugState {
    pub attached: bool,
    pub active: bool,
    pub paused: bool,
    pub woken: bool,
}

#[derive(Default)]
struct FrameDemand {
    /// Whether the owner currently permits display-link ticks (e.g. visible and
    /// not inside a synchronous transaction draw).
    active: Cell<bool>,
    /// Whether GPUI asked for a frame since the current tick began.
    woken: Cell<bool>,
    /// Whether GPUI has presented since the previous tick began.
    presented: Cell<bool>,
}

impl FrameDemand {
    fn stop(&self) {
        self.active.set(false);
        self.presented.set(false);
    }

    fn wake(&self) -> bool {
        self.woken.set(true);
        self.active.get()
    }

    fn can_draw_early(&self) -> bool {
        self.active.get() && !self.presented.get()
    }

    fn begin_frame(&self) {
        self.woken.set(false);
        self.presented.set(false);
    }

    fn should_pause_after_frame(&self) -> bool {
        !self.presented.get() && !self.woken.get()
    }
}

/// Demand-driven `CADisplayLink` frame state shared with GPUI's frame waker so
/// that waking a paused link does not need to acquire a platform window lock.
///
/// The link pauses after any tick in which GPUI neither presented nor asked for
/// another frame, so an idle window receives no callbacks.
pub struct DisplayLinkFrames {
    link: RefCell<DisplayLink>,
    demand: FrameDemand,
}

impl DisplayLinkFrames {
    pub fn new(
        main_thread: MainThreadMarker,
        create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>,
        callback: impl Fn() + 'static,
    ) -> Self {
        Self {
            link: RefCell::new(DisplayLink::new_paused(main_thread, create, callback)),
            demand: FrameDemand::default(),
        }
    }

    pub fn resume(&self) {
        self.demand.active.set(true);
        self.link.borrow().set_paused(false);
    }

    pub fn stop(&self) {
        self.demand.stop();
        self.link.borrow().set_paused(true);
    }

    pub fn invalidate(&self) {
        self.demand.stop();
        self.link.borrow().invalidate();
    }

    /// Replaces the `CADisplayLink` with a new one from `create`, keeping the
    /// frame demand and paused state.
    pub fn rebuild(&self, create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>) {
        self.link.borrow_mut().recreate(create);
    }

    pub fn wake(&self) {
        if self.demand.wake() {
            self.link.borrow().set_paused(false);
        }
    }

    pub fn has_pending_wake(&self) -> bool {
        self.demand.woken.get()
    }

    pub fn clear_pending_wake(&self) {
        self.demand.woken.set(false);
    }

    pub fn did_present(&self) {
        self.demand.presented.set(true);
    }

    /// Whether an input-triggered draw can present immediately without
    /// presenting more than once in the current refresh interval.
    pub fn can_draw_early(&self) -> bool {
        self.demand.can_draw_early()
    }

    pub fn begin_frame(&self) {
        self.demand.begin_frame();
    }

    /// Ends a tick, pausing the link if GPUI neither presented nor asked for
    /// another frame while it ran. Returns whether it paused.
    pub fn end_frame(&self) -> bool {
        let pause = self.demand.should_pause_after_frame();
        if pause {
            self.link.borrow().set_paused(true);
        }
        pause
    }

    pub fn debug_state(&self) -> DisplayLinkDebugState {
        DisplayLinkDebugState {
            attached: !self.link.borrow().is_invalidated(),
            active: self.demand.active.get(),
            paused: self.link.borrow().is_paused(),
            woken: self.demand.woken.get(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs `work` on the present thread and waits for it.
    fn on_present_thread<R: Send + 'static>(work: impl FnOnce() -> R + Send + 'static) -> R {
        let (sender, receiver) = std::sync::mpsc::channel();
        PresentThread::get().perform(move || sender.send(work()).unwrap());
        receiver.recv().unwrap()
    }

    #[test]
    fn frames_pause_only_when_gpui_neither_presents_nor_asks_again() {
        let demand = FrameDemand::default();

        demand.begin_frame();
        demand.presented.set(true);
        assert!(
            !demand.should_pause_after_frame(),
            "a frame that presented keeps the link running"
        );

        demand.begin_frame();
        demand.wake();
        assert!(
            !demand.should_pause_after_frame(),
            "a wake during the tick, like a throttled frame's retry, keeps it running"
        );

        demand.wake();
        demand.begin_frame();
        assert!(
            demand.should_pause_after_frame(),
            "a wake before the tick was served by it"
        );

        demand.presented.set(true);
        demand.begin_frame();
        assert!(
            demand.should_pause_after_frame(),
            "a present before the tick, like an input-driven frame, was not this tick's"
        );

        demand.begin_frame();
        assert!(
            demand.should_pause_after_frame(),
            "an idle tick pauses the link"
        );
    }

    #[test]
    fn early_draws_cap_at_one_present_until_next_tick() {
        let demand = FrameDemand::default();
        assert!(
            !demand.can_draw_early(),
            "an inactive link does not draw early"
        );

        demand.active.set(true);
        assert!(
            demand.can_draw_early(),
            "idle active window draws the first keypress immediately"
        );

        demand.presented.set(true);
        assert!(
            !demand.can_draw_early(),
            "a second keypress before vsync waits for the display-link tick"
        );

        demand.begin_frame();
        assert!(
            demand.can_draw_early(),
            "the next vsync tick re-allows an early draw once idle"
        );

        demand.presented.set(true);
        demand.stop();
        assert!(!demand.can_draw_early());
        demand.active.set(true);
        assert!(
            demand.can_draw_early(),
            "stopping resets the presented flag"
        );
    }

    #[test]
    fn a_paced_cadence_asks_for_its_own_rate_and_no_faster() {
        let range = frame_rate_range(FrameCadence::Paced(Duration::from_millis(50)))
            .expect("a paced cadence asks for a rate");
        for rate in [range.minimum, range.maximum, range.preferred] {
            assert!((rate - 20.0).abs() < 1e-3, "{rate}");
        }
        let slowest = frame_rate_range(FrameCadence::Paced(Duration::from_secs(10)))
            .expect("a paced cadence asks for a rate");
        assert_eq!(slowest.maximum, 1.0, "never below a frame a second");
        assert!(frame_rate_range(FrameCadence::Idle).is_none());
        assert!(paces_presents(FrameCadence::Paced(Duration::from_millis(
            33
        ))));
        assert!(!paces_presents(FrameCadence::Paced(Duration::from_millis(
            200
        ))));
        assert!(!paces_presents(FrameCadence::EveryRefresh));
        assert!(!paces_presents(FrameCadence::Idle));
    }

    #[test]
    fn the_present_thread_runs_at_user_interactive_qos() {
        let qos = on_present_thread(|| {
            let mut qos = libc::qos_class_t::QOS_CLASS_UNSPECIFIED;
            let mut relative = 0;
            // SAFETY: both out-pointers are valid for the call.
            unsafe {
                libc::pthread_get_qos_class_np(libc::pthread_self(), &mut qos, &mut relative)
            };
            qos as u32
        });
        assert_eq!(qos, libc::qos_class_t::QOS_CLASS_USER_INTERACTIVE as u32);
    }
}
