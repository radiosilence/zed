//! Presents of a window's moving shaders, made off the main thread.
//!
//! While GPUI asks for no frame and only shaders move, a window's last frame
//! is presented again from its present plan on the present thread, at each
//! tick of a `CADisplayLink` there, and the main thread sleeps. The view's own
//! link, on the main thread, draws every frame GPUI asks for. A tick the plan
//! cannot show (the window resized, a layer group moving) asks the main
//! thread for a frame instead.

use dispatch2::{
    _dispatch_source_type_data_add, DispatchObject, DispatchQueue, DispatchRetained, DispatchSource,
};
use gpui::FrameCadence;
use gpui_apple::{
    display_link::{CADisplayLink, PresentThreadLink, frame_rate_range, paces_presents},
    metal_renderer::PresentPlan,
};
use objc2::{
    rc::Retained,
    runtime::{AnyObject, Sel},
};
use objc2_quartz_core::{CACurrentMediaTime, CAMetalLayer};
use scheduler::Instant;
use std::{
    cell::{Cell, RefCell},
    ffi::c_void,
    sync::{
        Arc, Mutex, MutexGuard, PoisonError, TryLockError,
        atomic::{AtomicBool, Ordering},
    },
    time::Duration,
};

/// A window's presents made on the present thread.
pub struct ShaderPresents {
    shared: Arc<Shared>,
    link: RefCell<Option<PresentThreadLink>>,
    /// How often GPUI wants presents, as its last frame said.
    cadence: Cell<FrameCadence>,
    /// Whether the window is shown, the only time its link runs.
    active: Cell<bool>,
}

/// What a window's link reads on the present thread.
struct Shared {
    /// GPUI asked the main thread for a frame since its last began.
    wanted: AtomicBool,
    /// The window's last frame drawn with shaders. The main thread holds it
    /// while it draws, so no older frame is presented after a newer one.
    plan: Mutex<Option<Arc<PresentPlan>>>,
    layer: Layer,
    /// Asks the main thread for a frame, from any thread.
    frame_requests: DispatchRetained<DispatchSource>,
}

struct Layer(Retained<CAMetalLayer>);

// SAFETY: the present thread calls only `nextDrawable` and `drawableSize` on
// the layer, which Metal allows from any thread, as rendering on a background
// thread does.
unsafe impl Send for Layer {}
// SAFETY: as for `Send`.
unsafe impl Sync for Layer {}

impl ShaderPresents {
    /// Presents into `layer` once a link is attached. A tick the plan cannot
    /// show calls `callback(data)` on the main queue, to draw a frame.
    pub fn new(
        layer: Retained<CAMetalLayer>,
        data: *mut c_void,
        callback: extern "C" fn(*mut c_void),
    ) -> Self {
        // SAFETY: the source is resumed before it can be dropped, as a
        // suspended dispatch source must never be (#50875), and its context
        // is cancelled with the window (`close`).
        let frame_requests = unsafe {
            let source = DispatchSource::new(
                &raw const _dispatch_source_type_data_add as *mut _,
                0,
                0,
                Some(DispatchQueue::main()),
            );
            source.set_context(data);
            source.set_event_handler_f(callback);
            source.resume();
            source
        };
        Self {
            shared: Arc::new(Shared {
                wanted: AtomicBool::new(true),
                plan: Mutex::new(None),
                layer: Layer(layer),
                frame_requests,
            }),
            link: RefCell::new(None),
            cadence: Cell::new(FrameCadence::Idle),
            active: Cell::new(false),
        }
    }

    /// The window is shown: its link runs while shaders move.
    pub fn start(&self) {
        self.active.set(true);
        self.apply_cadence(true);
    }

    /// The window is hidden: its link stops until it is shown again.
    pub fn stop(&self) {
        self.active.set(false);
        if let Some(link) = self.link.borrow().as_ref() {
            link.set_paused(true);
        }
    }

    /// Replaces the link with a new one from `create`, as the view's link is
    /// replaced when the window becomes visible. Does nothing once closed.
    pub fn rebuild(&self, create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>) {
        if self.link.borrow_mut().take().is_none() {
            return;
        }
        self.attach(create);
        self.apply_cadence(true);
    }

    /// Makes the window's link with `create(target, selector)`, paused until
    /// the window is shown and shaders move.
    pub fn attach(&self, create: impl FnOnce(&AnyObject, Sel) -> Retained<CADisplayLink>) {
        let shared = self.shared.clone();
        let link = PresentThreadLink::new(create, move |link| shared.tick(link));
        *self.link.borrow_mut() = Some(link);
    }

    /// The window closes: its link is gone, and the main queue's handler,
    /// whose context is the window's view, never runs again.
    pub fn close(&self) {
        self.active.set(false);
        self.link.borrow_mut().take();
        self.shared.frame_requests.cancel();
    }

    /// GPUI asked for a frame, which the main thread draws.
    pub fn wake(&self) {
        self.shared.wanted.store(true, Ordering::Relaxed);
    }

    /// The main thread's frame begins: until GPUI asks again, the present
    /// thread presents what moves.
    pub fn begin_frame(&self) {
        self.shared.wanted.store(false, Ordering::Relaxed);
    }

    /// How often GPUI wants presents after the frame just drawn: the link
    /// runs at that pace, and stops while nothing moves. A link a tick
    /// paused runs again even at an unchanged cadence: a frame asking for
    /// presents means something moves again.
    pub fn set_cadence(&self, cadence: FrameCadence) {
        let changed = self.cadence.replace(cadence) != cadence;
        self.apply_cadence(changed);
    }

    /// Runs the link at the cadence's pace, its rate range set again only
    /// when `changed`, or stops it while nothing moves or the window is not
    /// shown.
    fn apply_cadence(&self, changed: bool) {
        let link = self.link.borrow();
        let Some(link) = link.as_ref() else {
            return;
        };
        match frame_rate_range(self.cadence.get()) {
            Some(range) if self.active.get() => {
                if changed {
                    link.set_frame_rate_range(range);
                }
                link.set_paused(false);
            }
            _ => link.set_paused(true),
        }
    }

    /// A shader asks to be shown with no frame drawn: the link runs, if the
    /// window is shown, and presents it. A quick enough pace is kept; from a
    /// slow one or from rest the link runs at every refresh, so the present
    /// is not held back by the last cadence's rate.
    pub fn wake_for_present(&self) {
        if !self.active.get() {
            return;
        }
        let cadence = self.cadence.get();
        if paces_presents(cadence) {
            self.apply_cadence(false);
        } else {
            self.cadence.set(FrameCadence::EveryRefresh);
            self.apply_cadence(cadence != FrameCadence::EveryRefresh);
        }
    }

    /// The plan the present thread presents from, to be replaced by the
    /// main thread as it draws, while held.
    pub fn hold(&self) -> MutexGuard<'_, Option<Arc<PresentPlan>>> {
        self.shared
            .plan
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub fn debug_state(&self) -> serde_json::Value {
        serde_json::json!({
            "attached": self.link.borrow().is_some(),
            "active": self.active.get(),
            "paused": self.link.borrow().as_ref().map(PresentThreadLink::is_paused),
            "cadence": format!("{:?}", self.cadence.get()),
        })
    }
}

impl Drop for ShaderPresents {
    fn drop(&mut self) {
        self.close();
    }
}

/// What a tick of the present thread's link does.
#[derive(Debug, PartialEq, Eq)]
enum Tick {
    /// The main thread draws this refresh, or is drawing now.
    Leave,
    /// The plan was presented here.
    Presented,
    /// Nothing shown has changed: the drawable is not taken.
    Wait,
    /// Nothing moves: the link stops until asked again.
    Pause,
    /// The plan cannot show this present: the main thread draws it.
    Draw,
}

impl Shared {
    fn tick(&self, link: &CADisplayLink) {
        // When the tick's present reaches the screen, on the link's clock.
        let lead = link.targetTimestamp() - CACurrentMediaTime();
        let at =
            Instant::now() + Duration::try_from_secs_f64(lead.clamp(0.0, 0.1)).unwrap_or_default();
        match self.step(at) {
            Tick::Pause => link.setPaused(true),
            Tick::Draw => self.frame_requests.merge_data(1),
            Tick::Leave | Tick::Presented | Tick::Wait => {}
        }
    }

    /// Never waits for the plan: the thread is shared by every window, so
    /// one drawing on the main thread must not hold up the rest.
    fn step(&self, at: Instant) -> Tick {
        if self.wanted.load(Ordering::Relaxed) {
            return Tick::Leave;
        }
        let plan = match self.plan.try_lock() {
            Ok(plan) => plan,
            Err(TryLockError::Poisoned(poisoned)) => poisoned.into_inner(),
            Err(TryLockError::WouldBlock) => return Tick::Leave,
        };
        let Some(plan) = plan.as_ref() else {
            return Tick::Pause;
        };
        // Before liveness: a write to a shader at rest is due to be shown,
        // though nothing on the plan is live.
        if plan.moving(at) {
            return match self.layer.0.nextDrawable() {
                Some(drawable) if plan.present(&drawable, at) => Tick::Presented,
                _ => Tick::Draw,
            };
        }
        if !plan.live(at) {
            return Tick::Pause;
        }
        let size = self.layer.0.drawableSize();
        if plan.waiting(size.width as usize, size.height as usize, at) {
            Tick::Wait
        } else {
            Tick::Draw
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2::Message;

    extern "C" fn no_frame(_: *mut c_void) {}

    // A tick presents on the present thread only while GPUI wants no frame,
    // no frame is being drawn, and the window's last frame has a shader that
    // moves; it waits while nothing due has changed, stops the link while
    // nothing moves, and hands the rest to the main thread.
    #[test]
    fn a_tick_presents_off_the_main_thread_only_while_only_shaders_move() {
        static PROGRAM: gpui::ShaderProgram = gpui::ShaderProgram {
            name: "test-off-main",
            msl: r#"
float4 shade(float2 position, float2 size, float time, constant float *u, texture2d<float> image, float4 tile) {
    return float4(1.0, 0.0, 0.0, 1.0);
}
"#,
            wgsl: "",
            prepare: None,
        };
        let mut renderer =
            crate::renderer::MetalRenderer::new(Default::default(), false, false).unwrap();
        renderer.set_keeps_present_plan(true);
        renderer.update_drawable_size(gpui::size(gpui::DevicePixels(64), gpui::DevicePixels(64)));
        let layer = renderer
            .layer()
            .expect("a window renderer's layer")
            .retain();
        // No link: the test steps the ticks itself.
        let presents = ShaderPresents::new(layer, std::ptr::null_mut(), no_frame);
        let shared = presents.shared.clone();

        assert_eq!(
            shared.step(Instant::now()),
            Tick::Leave,
            "a new window wants its first frame"
        );
        presents.begin_frame();
        assert_eq!(
            shared.step(Instant::now()),
            Tick::Pause,
            "nothing drawn yet to present"
        );

        let uniforms = Arc::new(gpui::ShaderUniforms::new());
        let bounds = gpui::Bounds {
            origin: gpui::point(gpui::ScaledPixels(8.0), gpui::ScaledPixels(8.0)),
            size: gpui::size(gpui::ScaledPixels(16.0), gpui::ScaledPixels(16.0)),
        };
        let mut scene = gpui::Scene::default();
        scene.insert_primitive(gpui::PaintShader {
            order: 0,
            bounds,
            content_mask: gpui::ContentMask { bounds },
            program: &PROGRAM,
            uniforms: uniforms.clone(),
            image: None,
            group: None,
            group_inset: Default::default(),
        });
        scene.finish();
        {
            let mut plan = presents.hold();
            renderer.draw(&scene);
            *plan = renderer.present_plan();
        }
        assert_eq!(
            shared.step(Instant::now()),
            Tick::Pause,
            "a shader at rest moves nothing"
        );
        uniforms.set(0, 0.5);
        assert_eq!(
            shared.step(Instant::now()),
            Tick::Presented,
            "a write to a shader at rest is presented here"
        );
        assert_eq!(
            shared.step(Instant::now()),
            Tick::Pause,
            "and once shown, it rests again"
        );

        uniforms.present_continuously();
        assert_eq!(
            shared.step(Instant::now()),
            Tick::Presented,
            "a moving shader is presented here"
        );

        presents.wake();
        assert_eq!(
            shared.step(Instant::now()),
            Tick::Leave,
            "a frame GPUI wants is the main thread's"
        );
        presents.begin_frame();
        {
            let _drawing = presents.hold();
            assert_eq!(
                shared.step(Instant::now()),
                Tick::Leave,
                "a tick while the window draws leaves it, unwaited"
            );
        }
        assert_eq!(
            shared.step(Instant::now()),
            Tick::Presented,
            "and the next is presented here"
        );

        uniforms.set_present_interval(Duration::from_secs(3600));
        assert_eq!(
            shared.step(Instant::now()),
            Tick::Wait,
            "a paced shader short of its interval shows nothing new"
        );
        uniforms.set(0, 1.0);
        assert_eq!(
            shared.step(Instant::now()),
            Tick::Presented,
            "a write to it is presented here at once"
        );

        renderer.update_drawable_size(gpui::size(gpui::DevicePixels(32), gpui::DevicePixels(32)));
        uniforms.set(0, 2.0);
        assert_eq!(
            shared.step(Instant::now()),
            Tick::Draw,
            "a plan drawn at another size is the main thread's to redraw"
        );
    }
}
