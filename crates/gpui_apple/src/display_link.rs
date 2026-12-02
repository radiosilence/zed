use block2::RcBlock;
use gpui::FrameCadence;
use objc2::{
    AnyThread, DefinedClass, MainThreadMarker, MainThreadOnly, Message, define_class, msg_send,
    rc::Retained,
    runtime::{AnyClass, ProtocolObject},
};
use objc2_core_foundation::{CFRetained, CFRunLoop, kCFRunLoopCommonModes};
use objc2_foundation::{
    NSDefaultRunLoopMode, NSObject, NSObjectProtocol, NSPort, NSRunLoop, NSRunLoopCommonModes,
};
use objc2_quartz_core::{
    CAFrameRateRange, CAFrameRateRangeDefault, CAMetalDisplayLink, CAMetalDisplayLinkDelegate,
    CAMetalDisplayLinkUpdate, CAMetalLayer,
};
use std::{
    cell::Cell,
    collections::HashMap,
    marker::PhantomData,
    sync::{Mutex, OnceLock, PoisonError},
    thread::ThreadId,
    time::Duration,
};

struct MetalDisplayLinkDelegateIvars {
    callback: Box<dyn Fn(&CAMetalDisplayLinkUpdate)>,
}

define_class!(
    // SAFETY: `NSObject` has no subclassing requirements.
    #[unsafe(super(NSObject))]
    #[thread_kind = MainThreadOnly]
    #[ivars = MetalDisplayLinkDelegateIvars]
    struct MetalDisplayLinkDelegate;

    unsafe impl NSObjectProtocol for MetalDisplayLinkDelegate {}

    unsafe impl CAMetalDisplayLinkDelegate for MetalDisplayLinkDelegate {
        #[unsafe(method(metalDisplayLink:needsUpdate:))]
        fn needs_update(&self, _link: &CAMetalDisplayLink, update: &CAMetalDisplayLinkUpdate) {
            // The callback may destroy its frame source, releasing our owner's retain.
            let delegate = self.retain();
            (delegate.ivars().callback)(update);
        }
    }
);

impl MetalDisplayLinkDelegate {
    fn new(
        main_thread: MainThreadMarker,
        callback: impl Fn(&CAMetalDisplayLinkUpdate) + 'static,
    ) -> Retained<Self> {
        let this = Self::alloc(main_thread).set_ivars(MetalDisplayLinkDelegateIvars {
            callback: Box::new(callback),
        });
        // SAFETY: `NSObject`'s `init` is its designated initializer.
        unsafe { msg_send![super(this), init] }
    }
}

struct PresentThreadDelegateIvars {
    callback: Box<dyn Fn(&CAMetalDisplayLinkUpdate) + Send + Sync>,
}

define_class!(
    // SAFETY: `NSObject` has no subclassing requirements.
    #[unsafe(super(NSObject))]
    #[ivars = PresentThreadDelegateIvars]
    struct PresentThreadDelegate;

    unsafe impl NSObjectProtocol for PresentThreadDelegate {}

    unsafe impl CAMetalDisplayLinkDelegate for PresentThreadDelegate {
        #[unsafe(method(metalDisplayLink:needsUpdate:))]
        fn needs_update(&self, _link: &CAMetalDisplayLink, update: &CAMetalDisplayLinkUpdate) {
            // The frame source may be dropped while this runs.
            let delegate = self.retain();
            (delegate.ivars().callback)(update);
        }
    }
);

impl PresentThreadDelegate {
    fn new(callback: impl Fn(&CAMetalDisplayLinkUpdate) + Send + Sync + 'static) -> Retained<Self> {
        let this = Self::alloc().set_ivars(PresentThreadDelegateIvars {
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

/// The layers a `CAMetalDisplayLink` holds, by address: from the link's
/// creation until its invalidation has completed. While a link holds a
/// layer, the layer's `nextDrawable` raises.
static LINKED_LAYERS: Mutex<Option<HashMap<usize, usize>>> = Mutex::new(None);

fn set_layer_linked(layer: usize, linked: bool) {
    let mut layers = LINKED_LAYERS.lock().unwrap_or_else(PoisonError::into_inner);
    let layers = layers.get_or_insert_with(HashMap::default);
    let links = layers.entry(layer).or_default();
    if linked {
        *links += 1;
    } else {
        *links = links.saturating_sub(1);
        if *links == 0 {
            layers.remove(&layer);
        }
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

/// Whether a display link still holds `layer`, so that calling its
/// `nextDrawable` would raise.
pub fn is_layer_linked(layer: &CAMetalLayer) -> bool {
    LINKED_LAYERS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .as_ref()
        .is_some_and(|layers| layers.contains_key(&(layer as *const CAMetalLayer as usize)))
}

/// A source of Metal drawables on macOS 14+ and iOS/iPadOS 17+.
///
/// Callbacks run on the run loop the link is registered with:
/// <https://developer.apple.com/documentation/quartzcore/cametaldisplaylink>.
/// [`MetalFrameSource::new`] uses the main run loop, for a renderer drawing
/// each frame on the foreground thread; [`MetalFrameSource::off_main`] a
/// thread of its own, for presenting frames there.
pub struct MetalFrameSource {
    link: Retained<CAMetalDisplayLink>,
    // The link holds its delegate weakly.
    delegate: Retained<NSObject>,
    /// The address of the layer the link holds.
    layer: usize,
    /// Whether the link runs on the present thread, where it is then paused
    /// and invalidated, never from the main thread under its updates.
    on_present_thread: bool,
    _not_send: PhantomData<*const ()>,
}

impl MetalFrameSource {
    /// Whether this system has `CAMetalDisplayLink` (macOS 14+, iOS/iPadOS 17+).
    pub fn is_available() -> bool {
        AnyClass::get(c"CAMetalDisplayLink").is_some()
    }

    /// Starts delivering updates for `layer` on the main thread, or returns
    /// `None` where `CAMetalDisplayLink` is unavailable.
    pub fn new(
        layer: &CAMetalLayer,
        main_thread: MainThreadMarker,
        callback: impl Fn(&CAMetalDisplayLinkUpdate) + 'static,
    ) -> Option<Self> {
        if !Self::is_available() {
            return None;
        }
        let delegate = MetalDisplayLinkDelegate::new(main_thread, callback);
        let link = CAMetalDisplayLink::initWithMetalLayer(CAMetalDisplayLink::alloc(), layer);
        link.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        // The default range follows the display and system power policy:
        // https://developer.apple.com/documentation/quartzcore/cametaldisplaylink/preferredframeraterange
        // SAFETY: the retained marker confines the source to the main thread,
        // and the main run loop outlives the source.
        unsafe { link.addToRunLoop_forMode(&NSRunLoop::mainRunLoop(), NSRunLoopCommonModes) };
        let layer = layer as *const CAMetalLayer as usize;
        set_layer_linked(layer, true);
        Some(Self {
            link,
            delegate: Retained::into_super(delegate),
            layer,
            on_present_thread: false,
            _not_send: PhantomData,
        })
    }

    /// Starts delivering updates for `layer` on a thread presenting frames
    /// off the main thread, shared by every such link, or returns `None`
    /// where `CAMetalDisplayLink` is unavailable. The callback hands the
    /// main thread whatever it does not present itself.
    pub fn off_main(
        layer: &CAMetalLayer,
        callback: impl Fn(&CAMetalDisplayLinkUpdate) + Send + Sync + 'static,
    ) -> Option<Self> {
        if !Self::is_available() {
            return None;
        }
        let delegate = PresentThreadDelegate::new(callback);
        let link = CAMetalDisplayLink::initWithMetalLayer(CAMetalDisplayLink::alloc(), layer);
        link.setDelegate(Some(ProtocolObject::from_ref(&*delegate)));
        // SAFETY: the present thread's run loop runs for the life of the
        // process, and its sources may be added from any thread.
        unsafe { link.addToRunLoop_forMode(&PresentThread::get().run_loop, NSRunLoopCommonModes) };
        let layer = layer as *const CAMetalLayer as usize;
        set_layer_linked(layer, true);
        Some(Self {
            link,
            delegate: Retained::into_super(delegate),
            layer,
            on_present_thread: true,
            _not_send: PhantomData,
        })
    }

    /// A paused link delivers no updates and acquires no drawables. A link
    /// on the present thread is paused there, in the order asked.
    pub fn set_paused(&self, paused: bool) {
        if self.on_present_thread {
            let link = self.link.clone();
            PresentThread::get().perform(move || link.setPaused(paused));
        } else {
            self.link.setPaused(paused);
        }
    }

    pub fn is_paused(&self) -> bool {
        self.link.isPaused()
    }

    /// Asks the link for updates at `range`'s frame rates. A link on the
    /// present thread is asked there, in the order asked, as it is paused.
    pub fn set_frame_rate_range(&self, range: CAFrameRateRange) {
        if self.on_present_thread {
            let link = self.link.clone();
            PresentThread::get().perform(move || link.setPreferredFrameRateRange(range));
        } else {
            self.link.setPreferredFrameRateRange(range);
        }
    }
}

impl Drop for MetalFrameSource {
    fn drop(&mut self) {
        if self.on_present_thread {
            // The link is invalidated on the thread its updates run on, and
            // the delegate lives until then, so none runs without it. The
            // drop waits for the invalidation: until it completes the link
            // holds the layer, and a synchronous draw's `nextDrawable` on it
            // raises.
            let link = self.link.clone();
            let delegate = self.delegate.clone();
            PresentThread::get().perform_and_wait(move || {
                link.invalidate();
                drop(delegate);
            });
        } else {
            self.link.invalidate();
        }
        set_layer_linked(self.layer, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::MTLCreateSystemDefaultDevice;

    /// Runs `work` on the present thread and waits for it.
    fn on_present_thread<R: Send + 'static>(work: impl FnOnce() -> R + Send + 'static) -> R {
        let (sender, receiver) = std::sync::mpsc::channel();
        PresentThread::get().perform(move || sender.send(work()).unwrap());
        receiver.recv().unwrap()
    }

    // A link on the present thread is paused there, after the work asked of
    // the thread before it, not from the thread asking.
    #[test]
    fn a_present_thread_link_is_paused_on_the_present_thread() {
        if !MetalFrameSource::is_available() {
            return;
        }
        let layer = CAMetalLayer::new();
        layer.setDevice(MTLCreateSystemDefaultDevice().as_deref());
        let source = MetalFrameSource::off_main(&layer, |_| {}).expect("a link");
        // What the present thread was asked before this has run.
        let settled = || on_present_thread(|| ());
        settled();
        assert!(!source.link.isPaused());

        let (release, wait) = std::sync::mpsc::channel::<()>();
        PresentThread::get().perform(move || wait.recv().unwrap());
        source.set_paused(true);
        assert!(
            !source.link.isPaused(),
            "the pause waits for the present thread"
        );
        release.send(()).unwrap();
        settled();
        assert!(source.link.isPaused());
        source.set_paused(false);
        settled();
        assert!(!source.link.isPaused());
        assert_eq!(
            on_present_thread(|| std::thread::current().name().map(str::to_owned)),
            Some("gpui-present".to_owned())
        );
        drop(source);
    }

    // Dropping a present-thread link returns only once the link has let go
    // of its layer, even while the present thread is busy, so the main
    // thread can draw into the layer at once.
    #[test]
    fn a_dropped_present_thread_link_has_released_its_layer() {
        if !MetalFrameSource::is_available() {
            return;
        }
        let layer = CAMetalLayer::new();
        layer.setDevice(MTLCreateSystemDefaultDevice().as_deref());
        layer.setDrawableSize(objc2_core_foundation::CGSize::new(16.0, 16.0));
        let source = MetalFrameSource::off_main(&layer, |_| {}).expect("a link");
        assert!(is_layer_linked(&layer));
        PresentThread::get().perform(|| std::thread::sleep(std::time::Duration::from_millis(100)));
        drop(source);
        assert!(!is_layer_linked(&layer));
        assert!(layer.nextDrawable().is_some());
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
