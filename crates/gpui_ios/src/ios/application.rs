use super::{CallbackSlot, forwarding, platform::IosPlatformState, window::IosWindowState};
use gpui::{AppLifecyclePhase, FrameCadence, WindowVisibility};
use gpui_apple::{display_link::frame_rate_range, main_thread_marker};
use objc2::{
    ClassType, DefinedClass, MainThreadOnly, Message, define_class, extern_class, extern_methods,
    msg_send,
    rc::{Allocated, Retained},
    runtime::{AnyObject, Sel},
    sel,
};
use objc2_foundation::{
    NSDictionary, NSObject, NSObjectProtocol, NSRunLoop, NSRunLoopCommonModes, NSSet, NSString,
    NSUserActivity, NSUserActivityTypeBrowsingWeb,
};
use objc2_quartz_core::{CADisplayLink, CAFrameRateRange};
use objc2_ui_kit::{
    UIApplication, UIApplicationDelegate, UIApplicationLaunchOptionsKey, UIOpenURLContext, UIScene,
    UISceneConfiguration, UISceneConnectionOptions, UISceneDelegate, UISceneSession, UIWindowScene,
    UIWindowSceneDelegate,
};
use std::{
    cell::{Cell, RefCell},
    rc::{Rc, Weak},
};

#[derive(Default)]
pub(super) struct IosApplicationState {
    running: Cell<bool>,
    finish_launching: CallbackSlot<Box<dyn FnOnce()>>,
    pub(super) quit: CallbackSlot<Box<dyn FnMut()>>,
    pub(super) open_urls: CallbackSlot<Box<dyn FnMut(Vec<String>)>>,
    pub(super) app_lifecycle: CallbackSlot<Box<dyn FnMut(AppLifecyclePhase)>>,
    pub(super) memory_warning: CallbackSlot<Box<dyn FnMut()>>,
    scene: RefCell<Option<Retained<UIWindowScene>>>,
    // The link retains its delegate target, which only weakly references this state.
    display_link: RefCell<Option<Retained<CADisplayLink>>>,
    windows: RefCell<Vec<Weak<IosWindowState>>>,
    /// Whether the scene is in the foreground, the only time the link runs.
    foreground: Cell<bool>,
    /// Whether the link is paused, as last set.
    link_paused: Cell<bool>,
    /// Whether the link's tick is delivering frames to the windows now.
    in_tick: Cell<bool>,
    /// Whether a window asked for a frame since the current tick began.
    woken: Cell<bool>,
    /// Whether a window presented during the current tick.
    presented: Cell<bool>,
    /// Ticks in a row in which no window presented, asked for a frame, or
    /// wanted frames at a cadence.
    idle_ticks: Cell<u32>,
    /// The frame rates the link was last asked for; `None` for the range it
    /// was made with.
    frame_rate: Cell<Option<CAFrameRateRange>>,
}

/// Idle ticks in a row after which the link pauses. GPUI asks for every
/// frame it wants, so one would do; a second covers demand that arrives
/// between a tick and the window's next wake for the cost of one more tick.
const IDLE_TICKS_BEFORE_PAUSE: u32 = 2;

thread_local! {
    // UIKit constructs delegates by class name, including on scene restoration.
    // Only delegate initialization and the legacy status-bar setter consult this.
    static CURRENT_PLATFORM: RefCell<Weak<IosPlatformState>> = RefCell::default();
}

pub(super) fn current_platform() -> Option<Rc<IosPlatformState>> {
    CURRENT_PLATFORM.with_borrow(Weak::upgrade)
}

pub(super) fn run(platform: &Rc<IosPlatformState>, on_finish_launching: Box<dyn FnOnce()>) {
    let main_thread = main_thread_marker().expect("UIKit requires the main thread");
    CURRENT_PLATFORM.with_borrow_mut(|current| {
        assert!(
            current.upgrade().is_none(),
            "the iOS application is already running"
        );
        *current = Rc::downgrade(platform);
    });
    assert!(
        !platform.application.running.replace(true),
        "the iOS application is already running"
    );
    platform
        .application
        .finish_launching
        .set(on_finish_launching);
    // UIKit can restore a scene delegate by class name without asking for a new configuration.
    SceneDelegate::class();
    let delegate_class = NSString::from_class(AppDelegate::class());
    UIApplication::main(None, Some(&delegate_class), main_thread);
}

impl IosApplicationState {
    fn set_display_link_paused(&self, paused: bool) {
        if self.link_paused.get() == paused {
            return;
        }
        let display_link = self.display_link.borrow().clone();
        if let Some(display_link) = display_link {
            display_link.setPaused(paused);
            self.link_paused.set(paused);
        }
    }

    /// Takes a new link, made paused, for the scene that just connected.
    fn attach_display_link(&self, display_link: Retained<CADisplayLink>) {
        self.stop_display_link();
        *self.display_link.borrow_mut() = Some(display_link);
        self.link_paused.set(true);
        self.frame_rate.set(None);
    }

    fn stop_display_link(&self) {
        let display_link = self.display_link.borrow_mut().take();
        if let Some(display_link) = display_link {
            display_link.invalidate();
        }
    }

    /// A window wants a frame: the link ticks again, at every refresh if the
    /// window asked from outside a frame. In the background the wish waits
    /// for the foreground, which draws every window anyway.
    pub(super) fn wake_display_link(&self) {
        self.woken.set(true);
        if !self.in_tick.get() {
            self.ask_frame_rate();
        }
        if self.foreground.get() {
            self.idle_ticks.set(0);
            self.set_display_link_paused(false);
        }
    }

    /// A window presented: drew a frame, or showed its last one again.
    pub(super) fn note_present(&self) {
        self.presented.set(true);
    }

    /// Asks the link for the frame rates the windows' fastest cadence
    /// wants, and returns that cadence.
    fn ask_frame_rate(&self) -> FrameCadence {
        let cadence = self
            .windows
            .borrow()
            .iter()
            .filter_map(Weak::upgrade)
            .fold(FrameCadence::Idle, |cadence, window| {
                cadence.faster(window.frame_cadence())
            });
        if let Some(range) = frame_rate_range(cadence) {
            let current = self
                .frame_rate
                .get()
                .or_else(|| frame_rate_range(FrameCadence::EveryRefresh));
            let display_link = self.display_link.borrow().clone();
            if current != Some(range)
                && let Some(display_link) = display_link
            {
                display_link.setPreferredFrameRateRange(range);
                self.frame_rate.set(Some(range));
            }
        }
        cadence
    }

    fn begin_tick(&self) {
        self.in_tick.set(true);
        self.woken.set(false);
        self.presented.set(false);
    }

    /// Ends a tick: the link pauses once ticks in a row have passed in which
    /// no window presented, asked for a frame, or wanted frames at a
    /// cadence, and otherwise runs at the rates the windows want.
    fn end_tick(&self) {
        self.in_tick.set(false);
        let cadence = self.ask_frame_rate();
        if self.presented.get() || self.woken.get() || cadence != FrameCadence::Idle {
            self.idle_ticks.set(0);
            return;
        }
        let idle_ticks = self.idle_ticks.get() + 1;
        if idle_ticks < IDLE_TICKS_BEFORE_PAUSE {
            self.idle_ticks.set(idle_ticks);
            return;
        }
        self.idle_ticks.set(0);
        self.set_display_link_paused(true);
    }

    /// The scene came to the foreground: the link runs again, and every
    /// window draws its next frame whole, so nothing from before is left on
    /// screen however long the link was paused.
    fn enter_foreground(&self) {
        self.foreground.set(true);
        self.with_windows(IosWindowState::force_frame);
        self.idle_ticks.set(0);
        self.ask_frame_rate();
        self.set_display_link_paused(false);
    }

    /// The scene left the foreground: the link stops until it returns,
    /// whatever the windows ask for.
    fn leave_foreground(&self) {
        self.foreground.set(false);
        self.set_display_link_paused(true);
    }

    pub(super) fn window_scene(&self) -> Option<Retained<UIWindowScene>> {
        self.scene.borrow().clone()
    }

    pub(super) fn register_window(&self, window: &Rc<IosWindowState>) {
        self.windows.borrow_mut().push(Rc::downgrade(window));
    }

    pub(super) fn unregister_window(&self, window: &Rc<IosWindowState>) {
        let window = Rc::downgrade(window);
        self.windows
            .borrow_mut()
            .retain(|entry| !entry.ptr_eq(&window));
    }

    pub(super) fn with_windows(&self, mut callback: impl FnMut(&IosWindowState)) {
        // Native callbacks may open or close windows. Do not hold a registry borrow
        // across them, and skip snapshot entries that have since been unregistered.
        let windows = self.windows.borrow().clone();
        for window in windows {
            if self
                .windows
                .borrow()
                .iter()
                .any(|entry| entry.ptr_eq(&window))
            {
                // The snapshot's Weak keeps its allocation identity from being reused.
                // The strong guard survives synchronous closure of this window.
                if let Some(window) = window.upgrade() {
                    callback(&window);
                }
            }
        }
    }

    fn finish_launching(&self) {
        let callback = self.finish_launching.take();
        if let Some(callback) = callback {
            callback();
        }
    }

    fn notify_memory_warning(&self) {
        self.memory_warning.with(|callback| callback());
    }

    fn notify_app_lifecycle(&self, phase: AppLifecyclePhase) {
        match phase {
            AppLifecyclePhase::Foreground => self.with_windows(|window| {
                window.notify_visibility_change(WindowVisibility::Visible);
            }),
            AppLifecyclePhase::Active => {
                self.with_windows(|window| window.notify_active_status_change(true));
            }
            AppLifecyclePhase::Inactive => {
                self.with_windows(|window| window.notify_active_status_change(false));
            }
            AppLifecyclePhase::Background | AppLifecyclePhase::Disconnected => {
                self.with_windows(|window| window.notify_active_status_change(false));
                // An activation observer may have closed a window; revisit the registry.
                self.with_windows(|window| {
                    window.notify_visibility_change(WindowVisibility::Hidden)
                });
            }
        }
        self.app_lifecycle.with(|callback| callback(phase));
    }

    fn open_urls(&self, contexts: &NSSet<UIOpenURLContext>) {
        if contexts.is_empty() {
            return;
        }
        let urls = contexts
            .iter()
            .filter_map(|context| context.URL().absoluteString().map(|url| url.to_string()))
            .collect();
        self.open_urls.with(|callback| callback(urls));
    }

    fn continue_user_activity(&self, activity: &NSUserActivity) {
        if &*activity.activityType() != unsafe { NSUserActivityTypeBrowsingWeb } {
            return;
        }
        let Some(url) = activity.webpageURL().and_then(|url| url.absoluteString()) else {
            return;
        };
        self.open_urls
            .with(|callback| callback(vec![url.to_string()]));
    }
}

impl Drop for IosApplicationState {
    fn drop(&mut self) {
        self.stop_display_link();
    }
}

extern_class!(
    #[unsafe(super = NSObject)]
    #[name = "UISceneConnectionOptions"]
    struct SceneConnectionOptions;
);

impl SceneConnectionOptions {
    extern_methods!(
        // iOS 18 can return nil on an ordinary launch despite the SDK's nonnull annotation.
        #[unsafe(method(URLContexts))]
        #[unsafe(method_family = none)]
        fn url_contexts(&self) -> Option<Retained<NSSet<UIOpenURLContext>>>;

        #[unsafe(method(userActivities))]
        #[unsafe(method_family = none)]
        fn user_activities(&self) -> Option<Retained<NSSet<NSUserActivity>>>;
    );
}

define_class!(
    #[unsafe(super = NSObject)]
    #[thread_kind = MainThreadOnly]
    #[name = "GPUIIosAppDelegate"]
    #[ivars = Weak<IosPlatformState>]
    struct AppDelegate;

    unsafe impl NSObjectProtocol for AppDelegate {}

    impl AppDelegate {
        #[unsafe(method_id(init))]
        fn init(this: Allocated<Self>) -> Retained<Self> {
            let platform = current_platform()
                .map(|platform| Rc::downgrade(&platform))
                .unwrap_or_default();
            let this = this.set_ivars(platform);
            unsafe { msg_send![super(this), init] }
        }

        // The application's forwarded delegate answers for what this one
        // does not implement; see `forward_application_delegate`.
        #[unsafe(method(respondsToSelector:))]
        fn responds_to_selector(&self, selector: Sel) -> bool {
            let own: bool = unsafe { msg_send![super(self), respondsToSelector: selector] };
            own || forwarding::forwarded_for(selector).is_some()
        }

        #[unsafe(method(forwardingTargetForSelector:))]
        fn forwarding_target_for_selector(&self, selector: Sel) -> *mut AnyObject {
            forwarding::forwarding_target(selector)
        }
    }

    unsafe impl UIApplicationDelegate for AppDelegate {
        #[unsafe(method(application:didFinishLaunchingWithOptions:))]
        unsafe fn did_finish_launching(
            &self,
            application: &UIApplication,
            options: Option<&NSDictionary<UIApplicationLaunchOptionsKey, AnyObject>>,
        ) -> bool {
            // GPUI's launch callback runs when a scene is ready to host its window.
            if let Some(delegate) =
                forwarding::forwarded_for(sel!(application:didFinishLaunchingWithOptions:))
            {
                unsafe { delegate.application_didFinishLaunchingWithOptions(application, options) };
            }
            true
        }

        #[unsafe(method_id(application:configurationForConnectingSceneSession:options:))]
        fn configuration_for_scene(
            &self,
            _application: &UIApplication,
            session: &UISceneSession,
            _options: &UISceneConnectionOptions,
        ) -> Retained<UISceneConfiguration> {
            let configuration = UISceneConfiguration::initWithName_sessionRole(
                UISceneConfiguration::alloc(self.mtm()),
                Some(&NSString::from_str("Default Configuration")),
                &session.role(),
            );
            unsafe {
                configuration.setDelegateClass(Some(SceneDelegate::class()));
            }
            configuration
        }

        #[unsafe(method(applicationDidReceiveMemoryWarning:))]
        fn did_receive_memory_warning(&self, _application: &UIApplication) {
            if let Some(platform) = self.ivars().upgrade() {
                platform.application.notify_memory_warning();
            }
        }

        #[unsafe(method(applicationWillTerminate:))]
        fn will_terminate(&self, _application: &UIApplication) {
            if let Some(platform) = self.ivars().upgrade() {
                if let Some(mut callback) = platform.application.quit.take() {
                    callback();
                }
            }
        }
    }
);

define_class!(
    #[unsafe(super = NSObject)]
    #[thread_kind = MainThreadOnly]
    #[name = "GPUIIosSceneDelegate"]
    #[ivars = Weak<IosPlatformState>]
    struct SceneDelegate;

    unsafe impl NSObjectProtocol for SceneDelegate {}
    unsafe impl UIWindowSceneDelegate for SceneDelegate {}

    impl SceneDelegate {
        #[unsafe(method_id(init))]
        fn init(this: Allocated<Self>) -> Retained<Self> {
            let platform = current_platform()
                .map(|platform| Rc::downgrade(&platform))
                .unwrap_or_default();
            let this = this.set_ivars(platform);
            unsafe { msg_send![super(this), init] }
        }

        #[unsafe(method(renderFrame:))]
        fn render_frame(&self, display_link: &CADisplayLink) {
            if let Some(platform) = self.ivars().upgrade() {
                let present_at = super::events::instant_from_uptime(display_link.targetTimestamp());
                let application = &platform.application;
                application.begin_tick();
                application.with_windows(|window| window.request_frame(present_at));
                application.end_tick();
            }
        }
    }

    unsafe impl UISceneDelegate for SceneDelegate {
        #[unsafe(method(scene:willConnectToSession:options:))]
        fn will_connect(
            &self,
            scene: &UIScene,
            _session: &UISceneSession,
            options: &SceneConnectionOptions,
        ) {
            let Some(scene) = scene.downcast_ref::<UIWindowScene>() else {
                return;
            };
            let Some(platform) = self.ivars().upgrade() else {
                return;
            };
            let application = &platform.application;
            if application.window_scene().is_some() {
                log::error!("GPUI iOS currently supports one connected window scene");
                return;
            }
            *application.scene.borrow_mut() = Some(scene.retain());
            application.finish_launching();
            // UIKit can reconnect a scene without restarting the Rust application.
            application.with_windows(|window| window.attach_to_scene(scene));
            if let Some(contexts) = options.url_contexts() {
                application.open_urls(&contexts);
            }
            if let Some(activities) = options.user_activities() {
                for activity in activities.iter() {
                    application.continue_user_activity(&activity);
                }
            }

            // Paused until the scene comes to the foreground, and from then
            // whenever no window wants frames.
            let display_link = unsafe {
                let display_link =
                    CADisplayLink::displayLinkWithTarget_selector(self, sel!(renderFrame:));
                display_link.setPaused(true);
                display_link.addToRunLoop_forMode(
                    &NSRunLoop::mainRunLoop(),
                    NSRunLoopCommonModes,
                );
                display_link
            };
            application.attach_display_link(display_link);
        }

        #[unsafe(method(sceneDidDisconnect:))]
        fn did_disconnect(&self, scene: &UIScene) {
            if let Some(platform) = self.platform_for_scene(scene) {
                platform.application.leave_foreground();
                platform.application.stop_display_link();
                platform.application.scene.borrow_mut().take();
                platform.application.notify_app_lifecycle(AppLifecyclePhase::Disconnected);
            }
        }

        #[unsafe(method(sceneWillEnterForeground:))]
        fn will_enter_foreground(&self, scene: &UIScene) {
            if let Some(platform) = self.platform_for_scene(scene) {
                platform.application.enter_foreground();
                platform.application.notify_app_lifecycle(AppLifecyclePhase::Foreground);
            }
        }

        #[unsafe(method(sceneDidBecomeActive:))]
        fn did_become_active(&self, scene: &UIScene) {
            if let Some(platform) = self.platform_for_scene(scene) {
                platform.application.notify_app_lifecycle(AppLifecyclePhase::Active);
            }
        }

        #[unsafe(method(sceneWillResignActive:))]
        fn will_resign_active(&self, scene: &UIScene) {
            if let Some(platform) = self.platform_for_scene(scene) {
                platform.application.notify_app_lifecycle(AppLifecyclePhase::Inactive);
            }
        }

        #[unsafe(method(sceneDidEnterBackground:))]
        fn did_enter_background(&self, scene: &UIScene) {
            if let Some(platform) = self.platform_for_scene(scene) {
                platform.application.leave_foreground();
                platform.application.notify_app_lifecycle(AppLifecyclePhase::Background);
            }
        }

        #[unsafe(method(scene:openURLContexts:))]
        fn open_url_contexts(&self, scene: &UIScene, contexts: &NSSet<UIOpenURLContext>) {
            if let Some(platform) = self.platform_for_scene(scene) {
                platform.application.open_urls(contexts);
            }
        }

        #[unsafe(method(scene:continueUserActivity:))]
        fn continue_user_activity(&self, scene: &UIScene, activity: &NSUserActivity) {
            if let Some(platform) = self.platform_for_scene(scene) {
                platform.application.continue_user_activity(activity);
            }
        }
    }
);

impl SceneDelegate {
    fn platform_for_scene(&self, scene: &UIScene) -> Option<Rc<IosPlatformState>> {
        let platform = self.ivars().upgrade()?;
        let owns_scene = platform
            .application
            .window_scene()
            .is_some_and(|current| std::ptr::eq::<UIScene>(&**current, scene));
        owns_scene.then_some(platform)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{cell::Cell, rc::Rc};

    #[test]
    fn browsing_activity_delivers_url_without_losing_query_or_fragment() {
        use objc2::AnyThread;
        use objc2_foundation::NSURL;

        let state = IosApplicationState::default();
        let received = Rc::new(RefCell::new(Vec::new()));
        state.open_urls.set(Box::new({
            let received = received.clone();
            move |urls| received.borrow_mut().extend(urls)
        }));
        let url_string = "https://example.com/thread/123?source=link#selection";
        let url = NSURL::URLWithString(&NSString::from_str(url_string)).expect("test URL is valid");
        let activity = NSUserActivity::initWithActivityType(NSUserActivity::alloc(), unsafe {
            NSUserActivityTypeBrowsingWeb
        });
        state.continue_user_activity(&activity);
        assert!(received.borrow().is_empty());

        activity.setWebpageURL(Some(&url));
        state.continue_user_activity(&activity);
        assert_eq!(*received.borrow(), vec![url_string.to_string()]);

        let unrelated = NSUserActivity::initWithActivityType(
            NSUserActivity::alloc(),
            &NSString::from_str("com.example.edit"),
        );
        unrelated.setWebpageURL(Some(&url));
        state.continue_user_activity(&unrelated);
        assert_eq!(*received.borrow(), vec![url_string.to_string()]);
    }

    // The link runs only in the foreground and only while frames are wanted:
    // a wake there unpauses it, ticks with nothing to do pause it again, and
    // a wake in the background waits for the foreground.
    #[test]
    fn the_display_link_runs_only_while_frames_are_wanted_in_the_foreground() {
        let state = IosApplicationState::default();
        let target = NSObject::new();
        // SAFETY: the link is never added to a run loop, so it never sends
        // its selector, which the target answers anyway.
        let display_link =
            unsafe { CADisplayLink::displayLinkWithTarget_selector(&target, sel!(description)) };
        state.attach_display_link(display_link.clone());
        assert!(display_link.isPaused());

        state.wake_display_link();
        assert!(
            display_link.isPaused(),
            "a wake before the foreground waits for it"
        );
        state.enter_foreground();
        assert!(!display_link.isPaused());

        for _ in 1..IDLE_TICKS_BEFORE_PAUSE {
            state.begin_tick();
            state.end_tick();
        }
        state.begin_tick();
        state.note_present();
        state.end_tick();
        assert!(
            !display_link.isPaused(),
            "a tick that presented starts the count again"
        );
        for _ in 0..IDLE_TICKS_BEFORE_PAUSE {
            assert!(!display_link.isPaused());
            state.begin_tick();
            state.end_tick();
        }
        assert!(display_link.isPaused(), "idle ticks pause the link");

        state.wake_display_link();
        assert!(!display_link.isPaused());
        state.begin_tick();
        state.wake_display_link();
        state.end_tick();
        for _ in 1..IDLE_TICKS_BEFORE_PAUSE {
            state.begin_tick();
            state.end_tick();
        }
        assert!(
            !display_link.isPaused(),
            "a wake during a tick counts as wanting the next"
        );

        state.leave_foreground();
        assert!(display_link.isPaused());
        state.wake_display_link();
        assert!(
            display_link.isPaused(),
            "nothing unpauses the link in the background"
        );
        state.stop_display_link();
    }

    #[test]
    fn launch_callback_runs_once_and_can_register_callbacks() {
        let state = Rc::new(IosApplicationState::default());
        let launches = Rc::new(Cell::new(0));
        state.finish_launching.set(Box::new({
            let state = Rc::downgrade(&state);
            let launches = launches.clone();
            move || {
                launches.set(launches.get() + 1);
                state.upgrade().unwrap().memory_warning.set(Box::new(|| {}));
            }
        }));
        state.finish_launching();
        state.finish_launching();
        assert_eq!(launches.get(), 1);
        assert!(state.memory_warning.take().is_some());
    }

    #[test]
    fn lifecycle_callback_replacement_survives_dispatch() {
        let state = Rc::new(IosApplicationState::default());
        let events = Rc::new(RefCell::new(Vec::new()));
        state.app_lifecycle.set(Box::new({
            let state = Rc::downgrade(&state);
            let events = events.clone();
            move |phase| {
                events.borrow_mut().push((0, phase));
                state.upgrade().unwrap().app_lifecycle.set(Box::new({
                    let events = events.clone();
                    move |phase| events.borrow_mut().push((1, phase))
                }));
            }
        }));
        state.notify_app_lifecycle(AppLifecyclePhase::Foreground);
        state.notify_app_lifecycle(AppLifecyclePhase::Active);
        assert_eq!(
            *events.borrow(),
            [
                (0, AppLifecyclePhase::Foreground),
                (1, AppLifecyclePhase::Active)
            ]
        );
    }

    #[test]
    fn memory_warning_callback_is_restored_after_dispatch() {
        let state = Rc::new(IosApplicationState::default());
        let warnings = Rc::new(Cell::new(0));
        state.memory_warning.set(Box::new({
            let state = Rc::downgrade(&state);
            let warnings = warnings.clone();
            move || {
                warnings.set(warnings.get() + 1);
                state.upgrade().unwrap().quit.set(Box::new(|| {}));
            }
        }));
        state.notify_memory_warning();
        state.notify_memory_warning();
        assert_eq!(warnings.get(), 2);
        assert!(state.quit.take().is_some());
    }

    #[test]
    fn lifecycle_removal_survives_reentrant_dispatch() {
        let state = Rc::new(IosApplicationState::default());
        let events = Rc::new(RefCell::new(Vec::new()));
        state.app_lifecycle.set(Box::new({
            let state = Rc::downgrade(&state);
            let events = events.clone();
            move |phase| {
                events.borrow_mut().push(phase);
                let state = state.upgrade().unwrap();
                state.app_lifecycle.take();
                state.notify_app_lifecycle(AppLifecyclePhase::Inactive);
            }
        }));
        state.notify_app_lifecycle(AppLifecyclePhase::Disconnected);
        state.notify_app_lifecycle(AppLifecyclePhase::Foreground);
        assert_eq!(*events.borrow(), [AppLifecyclePhase::Disconnected]);
    }

    #[test]
    fn application_callbacks_are_not_shared_between_platforms() {
        let first = IosApplicationState::default();
        let second = IosApplicationState::default();
        let warnings = Rc::new(Cell::new(0));
        first.memory_warning.set(Box::new({
            let warnings = warnings.clone();
            move || warnings.set(warnings.get() + 1)
        }));
        second.notify_memory_warning();
        assert_eq!(warnings.get(), 0);
        first.notify_memory_warning();
        assert_eq!(warnings.get(), 1);
    }
}
