//! Shader quads: a quad drawn by a fragment program the app supplies, whose
//! uniforms the app writes from any thread and the renderer reads as each
//! frame is presented.
//!
//! A window presents the last frame again, with no layout or paint, while a
//! shader on screen asks it to: when its uniforms change, and at every
//! refresh until the deadline its uniforms set ([`ShaderUniforms::present_until`]),
//! or every so often for motion paced to an interval
//! ([`ShaderUniforms::set_present_interval`]). So motion that a program
//! works out from `time` costs a present per refresh, or per interval, and
//! nothing more, and a window at rest presents nothing.

use scheduler::Instant;
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::time::Duration;

use parking_lot::{Mutex, ReentrantMutex, ReentrantMutexGuard};

use crate::{AtlasTile, Bounds, ContentMask, DrawOrder, Hsla, Primitive, ScaledPixels};

/// How many floats a shader's uniforms hold: twenty blocks of four.
pub const SHADER_UNIFORMS: usize = 80;

/// A fragment program drawing a quad.
///
/// `msl` and `wgsl` each define `shade`, given the pixel's position within
/// the quad and the quad's size in device pixels, `time` in seconds, the
/// uniforms, and the quad's image:
///
/// ```text
/// float4 shade(float2 position, float2 size, float time, constant float *u,
///              texture2d<float> image, float4 tile)
/// fn shade(position: vec2<f32>, size: vec2<f32>, time: f32,
///          u: array<vec4<f32>, 20>, tile: vec4<f32>) -> vec4<f32>
/// ```
///
/// The colour returned is straight, not premultiplied. `sample_image(image,
/// tile, uv)` in MSL and `sample_image(tile, uv)` in WGSL read the quad's
/// image at `uv`, 0 to 1 across it.
///
/// A program is compiled the first time it is drawn and kept for as long as
/// the renderer lives, by the address of its `static`.
pub struct ShaderProgram {
    /// What the compiled program is labelled with in a GPU debugger.
    pub name: &'static str,
    /// The program's `shade` in the Metal Shading Language.
    pub msl: &'static str,
    /// The program's `shade` in WGSL.
    pub wgsl: &'static str,
    /// Run on the CPU once per quad as each frame is presented, on whichever
    /// thread presents it, with a copy of the uniforms and the seconds from
    /// the uniforms' origin to the frame's presentation, in double precision.
    /// It may rewrite the copy, and returns the `time` the program sees, so
    /// an app can keep `time` small and exact however long it runs. Without
    /// it, the program sees that time as an `f32`. A function, or a closure
    /// made once and kept, so one can serve several programs.
    pub prepare: Option<&'static (dyn Fn(&mut [f32; SHADER_UNIFORMS], f64) -> f32 + Send + Sync)>,
}

impl std::fmt::Debug for ShaderProgram {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShaderProgram")
            .field("name", &self.name)
            .field("prepare", &self.prepare.is_some())
            .finish_non_exhaustive()
    }
}

static GPU_TIMING: AtomicBool = AtomicBool::new(false);
static GPU_TIMES: Mutex<Vec<f64>> = Mutex::new(Vec::new());

/// Starts or stops keeping each command buffer's time on the GPU, which the
/// renderers report through [`record_gpu_time`]: what a frame of shaders
/// costs, read without a GPU profiler.
pub fn gpu_timing(on: bool) {
    GPU_TIMING.store(on, Ordering::Relaxed);
}

/// Whether GPU times are being kept.
pub fn gpu_timing_on() -> bool {
    GPU_TIMING.load(Ordering::Relaxed)
}

/// A command buffer's time on the GPU, in seconds, kept while timing is on.
pub fn record_gpu_time(seconds: f64) {
    if gpu_timing_on() {
        GPU_TIMES.lock().push(seconds);
    }
}

/// The GPU times kept since last taken, in seconds.
pub fn take_gpu_times() -> Vec<f64> {
    std::mem::take(&mut *GPU_TIMES.lock())
}

/// The instant shader time counts from when the uniforms set no origin.
pub fn shader_epoch() -> Instant {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    *EPOCH.get_or_init(Instant::now)
}

/// Signed nanoseconds from [`shader_epoch`] to `at`.
fn since_epoch(at: Instant) -> i64 {
    let epoch = shader_epoch();
    match at.checked_duration_since(epoch) {
        Some(after) => after.as_nanos() as i64,
        None => -(epoch.duration_since(at).as_nanos() as i64),
    }
}

/// A shader's uniforms, shared between the app and the renderer: written by
/// the app from any thread, read as each frame is presented.
///
/// Writes that belong together are made one with [`publish`](Self::publish):
/// a present sees all of them or none. A present never waits for a writer: a
/// block a writer holds is shown as the last present took it, and the
/// window presents again at its next refresh.
#[derive(Debug)]
pub struct ShaderUniforms {
    values: [AtomicU32; SHADER_UNIFORMS],
    /// Nanoseconds from [`shader_epoch`] to the origin `time` counts from,
    /// negative for an origin before it.
    origin: AtomicI64,
    changed: AtomicBool,
    /// Nanoseconds from [`shader_epoch`] until which the window presents at
    /// every refresh; 0 for none, `u64::MAX` for no end.
    until: AtomicU64,
    /// The present after `until` passes, not yet made.
    landing: AtomicBool,
    /// The least nanoseconds between presents made because the shader
    /// moves; 0 for every refresh.
    interval: AtomicU64,
    /// Nanoseconds from [`shader_epoch`] to the latest present that showed
    /// the shader, which its next paced present counts from; `i64::MIN`
    /// for none yet.
    last_present: AtomicI64,
    /// Odd while a publish is being made.
    sequence: AtomicU64,
    /// Held for a whole publish, reentrantly, with the publish's depth.
    writer: ReentrantMutex<Cell<u32>>,
    /// The thread publishing, by [`thread_number`]; 0 for none.
    owner: AtomicU64,
    /// The block as the last present took it, shown again while a writer
    /// holds the block. Touched only by presents.
    presented: Mutex<Option<Taken>>,
    /// The last present showed `presented` in place of a held block.
    stale: AtomicBool,
    /// Per block of four, the dynamic colour the block draws, plus one; 0
    /// for a plain colour or none. Resolved as each present is made.
    colors: [AtomicU16; SHADER_UNIFORMS / 4],
    /// How many of `colors` name a dynamic colour: with none, a write or a
    /// present does no colour work.
    colored: AtomicU32,
    /// Whether the dynamic colours were moving at the last present: the
    /// present after they stop lands them.
    colors_moved: AtomicBool,
}

/// The origin, every value, and the dynamic colour each block of four
/// names, as one publish left them.
type Taken = (i64, [f32; SHADER_UNIFORMS], [u16; SHADER_UNIFORMS / 4]);

/// How many times a present looks again at a publish in progress before it
/// shows the last copy instead.
const READ_SPINS: u32 = 64;

/// The most a paced present may come before its interval has passed: about
/// half a 120 Hz refresh, and never more than an eighth of the interval, so
/// a refresh arriving a little early is not put off by a whole refresh.
const PACING_SLACK: Duration = Duration::from_millis(4);

/// A number for each thread, from 1.
fn thread_number() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    thread_local! {
        static NUMBER: u64 = NEXT.fetch_add(1, Ordering::Relaxed);
    }
    NUMBER.with(|number| *number)
}

/// Closes a publish however its closure ends, unwinding included.
struct Published<'a> {
    uniforms: &'a ShaderUniforms,
    held: ReentrantMutexGuard<'a, Cell<u32>>,
    depth: u32,
}

impl Drop for Published<'_> {
    fn drop(&mut self) {
        self.held.set(self.depth);
        if self.depth == 0 {
            self.uniforms.owner.store(0, Ordering::Relaxed);
            self.uniforms.sequence.fetch_add(1, Ordering::Release);
        }
    }
}

impl Default for ShaderUniforms {
    fn default() -> Self {
        Self {
            values: std::array::from_fn(|_| AtomicU32::new(0)),
            origin: AtomicI64::new(0),
            changed: AtomicBool::new(false),
            until: AtomicU64::new(0),
            landing: AtomicBool::new(false),
            interval: AtomicU64::new(0),
            last_present: AtomicI64::new(i64::MIN),
            sequence: AtomicU64::new(0),
            writer: ReentrantMutex::new(Cell::new(0)),
            owner: AtomicU64::new(0),
            presented: Mutex::new(None),
            stale: AtomicBool::new(false),
            colors: std::array::from_fn(|_| AtomicU16::new(0)),
            colored: AtomicU32::new(0),
            colors_moved: AtomicBool::new(false),
        }
    }
}

impl ShaderUniforms {
    /// Uniforms all zero, counting time from [`shader_epoch`], at rest.
    pub fn new() -> Self {
        Self::default()
    }

    /// Runs `write` as one publish: a present sees what it writes all at
    /// once, and no other thread writes in between. Reentrant: a write
    /// inside it joins it.
    pub fn publish<R>(&self, write: impl FnOnce() -> R) -> R {
        let held = self.writer.lock();
        let depth = held.get();
        if depth == 0 {
            // Odd before any value is stored; the fence keeps the stores
            // that follow from being seen ahead of it.
            self.sequence.fetch_add(1, Ordering::Acquire);
            std::sync::atomic::fence(Ordering::Release);
            self.owner.store(thread_number(), Ordering::Relaxed);
        }
        held.set(depth + 1);
        let _published = Published {
            uniforms: self,
            held,
            depth,
        };
        write()
    }

    /// Runs `read` until it saw one whole publish, waiting for a writer if
    /// it must: for the app, to read several values together. Within a
    /// publish on this thread it reads as it stands.
    pub fn read<R>(&self, read: impl Fn() -> R) -> R {
        if let Some(result) = self.try_read(&read) {
            return result;
        }
        let _held = self.writer.lock();
        read()
    }

    /// `read` without waiting: `None` when a writer still holds the block
    /// after a few looks.
    fn try_read<R>(&self, read: impl Fn() -> R) -> Option<R> {
        if self.owner.load(Ordering::Relaxed) == thread_number() {
            return Some(read());
        }
        for _ in 0..READ_SPINS {
            let before = self.sequence.load(Ordering::Acquire);
            if before % 2 == 1 {
                std::hint::spin_loop();
                continue;
            }
            let result = read();
            std::sync::atomic::fence(Ordering::Acquire);
            if self.sequence.load(Ordering::Acquire) == before {
                return Some(result);
            }
        }
        let _held = self.writer.try_lock()?;
        Some(read())
    }

    /// Writes `value` at `index`. Whether it changed. A dynamic colour in
    /// the block of four holding `index` is let go: the value stands as
    /// written.
    pub fn set(&self, index: usize, value: f32) -> bool {
        self.publish(|| {
            let let_go = self.colored.load(Ordering::Relaxed) != 0 && self.put_color(index / 4, 0);
            let bits = value.to_bits();
            let changed = self.values[index].swap(bits, Ordering::Relaxed) != bits || let_go;
            if changed {
                self.changed.store(true, Ordering::Relaxed);
            }
            changed
        })
    }

    /// Writes `color` into the block of four at `block`, as red, green,
    /// blue and alpha. A colour naming a dynamic colour is read from its
    /// entry as each present is made, its alpha scaling the entry's.
    /// Whether anything changed.
    pub fn set_color(&self, block: usize, color: Hsla) -> bool {
        let entry = crate::dynamic_color_of(&color).map_or(0, |entry| entry as u16 + 1);
        let rgba = if entry == 0 {
            crate::Rgba::from(color)
        } else {
            crate::Rgba {
                r: 0.0,
                g: 0.0,
                b: 0.0,
                a: color.a,
            }
        };
        self.publish(|| {
            let mut changed = false;
            for (i, value) in [rgba.r, rgba.g, rgba.b, rgba.a].into_iter().enumerate() {
                let bits = value.to_bits();
                changed |= self.values[block * 4 + i].swap(bits, Ordering::Relaxed) != bits;
            }
            changed |= self.put_color(block, entry);
            if changed {
                self.changed.store(true, Ordering::Relaxed);
            }
            changed
        })
    }

    /// Names dynamic colour `entry` (plus one; 0 for none) at `block`,
    /// keeping `colored`'s count. Whether it changed.
    fn put_color(&self, block: usize, entry: u16) -> bool {
        let old = self.colors[block].swap(entry, Ordering::Relaxed);
        match (old != 0, entry != 0) {
            (false, true) => {
                self.colored.fetch_add(1, Ordering::Relaxed);
            }
            (true, false) => {
                self.colored.fetch_sub(1, Ordering::Relaxed);
            }
            _ => {}
        }
        old != entry
    }

    /// Whether a block names a dynamic colour, which each present resolves
    /// from the colour table.
    pub fn has_dynamic_colors(&self) -> bool {
        self.colored.load(Ordering::Relaxed) != 0
    }

    /// Whether a dynamic colour a block names moves at `now`: entries the
    /// uniforms do not name may move without keeping them presenting.
    fn colors_moving(&self, now: Instant) -> bool {
        self.colored.load(Ordering::Relaxed) != 0
            && crate::dynamic_colors_moving(now)
            && self.colors.iter().any(|entry| {
                let entry = entry.load(Ordering::Relaxed);
                entry != 0 && crate::dynamic_color_moving(entry as usize - 1, now)
            })
    }

    /// The value at `index` as it stands.
    pub fn get(&self, index: usize) -> f32 {
        f32::from_bits(self.values[index].load(Ordering::Relaxed))
    }

    /// The moment `time` counts from. Whether it moved.
    pub fn set_origin(&self, origin: Instant) -> bool {
        self.publish(|| {
            let nanos = since_epoch(origin);
            let changed = self.origin.swap(nanos, Ordering::Relaxed) != nanos;
            if changed {
                self.changed.store(true, Ordering::Relaxed);
            }
            changed
        })
    }

    /// Seconds from the origin to `at`.
    pub fn time_at(&self, at: Instant) -> f64 {
        let origin = self.read(|| self.origin.load(Ordering::Relaxed));
        (since_epoch(at) - origin) as f64 / 1e9
    }

    /// Presented as it moves until `deadline`, at every refresh or as its
    /// [`present interval`](Self::set_present_interval) paces it, and once
    /// after the deadline, so a motion's last value lands; `None` to stop.
    /// A deadline of [`Instant`]'s far future runs until replaced. Replaces
    /// the last.
    pub fn present_until(&self, deadline: Option<Instant>) {
        let nanos = deadline.map_or(0, |at| since_epoch(at).max(1) as u64);
        self.until.store(nanos, Ordering::Relaxed);
        self.landing.store(nanos != 0, Ordering::Relaxed);
        self.changed.store(true, Ordering::Relaxed);
    }

    /// Presented as it moves with no end, until `present_until` is set
    /// again.
    pub fn present_continuously(&self) {
        self.until.store(u64::MAX, Ordering::Relaxed);
        self.landing.store(true, Ordering::Relaxed);
        self.changed.store(true, Ordering::Relaxed);
    }

    /// Holds the presents made because the shader moves with time at least
    /// `interval` apart, counted from the latest present that showed it,
    /// for motion too slow or too decorative to be worth every refresh: a
    /// fill creeping a few pixels a second, a background drifting. Zero,
    /// the default, presents at every refresh while it moves.
    ///
    /// A write, the present landing a deadline, a moving dynamic colour and
    /// a present that could not read the uniforms whole are still shown at
    /// once. A paced shader is still live: it keeps the window's refreshes
    /// coming, which the platform may slow to the interval while nothing
    /// else moves. The window's frame limits, such as Low Power Mode's,
    /// hold every present with no frame drawn as they hold frames.
    pub fn set_present_interval(&self, interval: Duration) {
        let nanos = u64::try_from(interval.as_nanos()).unwrap_or(u64::MAX);
        self.interval.store(nanos, Ordering::Relaxed);
    }

    /// The least time between presents made because the shader moves: see
    /// [`set_present_interval`](Self::set_present_interval).
    pub fn present_interval(&self) -> Duration {
        Duration::from_nanos(self.interval.load(Ordering::Relaxed))
    }

    fn moving(&self, now: Instant) -> bool {
        let until = self.until.load(Ordering::Relaxed);
        until != 0 && (since_epoch(now).max(0) as u64) < until
    }

    /// Whether the shader's present interval has passed at `now` since the
    /// latest present that showed it, give or take the slack refreshes
    /// arrive with.
    fn interval_passed(&self, now: Instant) -> bool {
        let interval = self.interval.load(Ordering::Relaxed);
        let last_present = self.last_present.load(Ordering::Relaxed);
        if interval == 0 || last_present == i64::MIN {
            return true;
        }
        let slack = (interval / 8).min(PACING_SLACK.as_nanos() as u64);
        let elapsed = since_epoch(now).saturating_sub(last_present);
        elapsed >= 0 && (elapsed as u64).saturating_add(slack) >= interval
    }

    /// Whether the window should keep its refreshes coming for this shader
    /// at `now`: before its deadline, paced or not, at the present that
    /// lands it, and after a present that could not read it whole.
    pub fn is_live(&self, now: Instant) -> bool {
        self.moving(now)
            || self.landing.load(Ordering::Relaxed)
            || self.stale.load(Ordering::Relaxed)
            || self.colors_moving(now)
            || self.colors_moved.load(Ordering::Relaxed)
    }

    /// Whether the present at `now` would show something new of this
    /// shader that it asks to be shown: its uniforms changed since the last
    /// present, it moves and its present interval has passed, the present
    /// landing its deadline is due, a dynamic colour it draws moves or has
    /// just stopped, or the last present was stale. Takes nothing; the
    /// present made takes it ([`take_present`](Self::take_present)).
    pub fn wants_present(&self, now: Instant) -> bool {
        let moving = self.moving(now);
        self.changed.load(Ordering::Relaxed)
            || (moving && self.interval_passed(now))
            || (!moving && self.landing.load(Ordering::Relaxed))
            || self.colors_moving(now)
            || self.colors_moved.load(Ordering::Relaxed)
            || self.stale.load(Ordering::Relaxed)
    }

    /// Takes what the present at `now`, which draws this shader, shows of
    /// it: its change, its landing and its dynamic colours' landing are
    /// shown, and its next paced present counts from `now`. Whether the
    /// present showed something the shader asked for, as
    /// [`wants_present`](Self::wants_present) would have answered.
    pub fn take_present(&self, now: Instant) -> bool {
        let changed = self.changed.swap(false, Ordering::Relaxed);
        let moving = self.moving(now);
        let due = moving && self.interval_passed(now);
        let landed = !moving && self.landing.swap(false, Ordering::Relaxed);
        let colors = self.colors_moving(now);
        let colors_landed = self.colors_moved.swap(colors, Ordering::Relaxed) && !colors;
        self.last_present
            .fetch_max(since_epoch(now), Ordering::Relaxed);
        changed || due || landed || colors || colors_landed || self.stale.load(Ordering::Relaxed)
    }

    /// How long the window may wait for its next present for this shader
    /// at `now`: zero while a change, its landing, a moving or landing
    /// dynamic colour or a stale present waits to be shown, its present
    /// interval while it only moves, and `None` while it rests.
    pub fn present_cadence(&self, now: Instant) -> Option<Duration> {
        let moving = self.moving(now);
        let waiting = self.changed.load(Ordering::Relaxed)
            || (!moving && self.landing.load(Ordering::Relaxed))
            || self.colors_moving(now)
            || self.colors_moved.load(Ordering::Relaxed)
            || self.stale.load(Ordering::Relaxed);
        if waiting {
            Some(Duration::ZERO)
        } else if moving {
            Some(self.present_interval())
        } else {
            None
        }
    }

    /// Every value, as one publish left them.
    pub fn snapshot(&self) -> [f32; SHADER_UNIFORMS] {
        self.read(|| self.take().1)
    }

    fn take(&self) -> Taken {
        let colored = self.colored.load(Ordering::Relaxed) != 0;
        (
            self.origin.load(Ordering::Relaxed),
            std::array::from_fn(|i| f32::from_bits(self.values[i].load(Ordering::Relaxed))),
            std::array::from_fn(|block| {
                if colored {
                    self.colors[block].load(Ordering::Relaxed)
                } else {
                    0
                }
            }),
        )
    }

    /// The seconds from the origin to `at` and every value, for a present:
    /// never waits on a writer. With the block held, the last present's copy,
    /// marked stale so the window presents again.
    pub fn presented_at(&self, at: Instant) -> (f64, [f32; SHADER_UNIFORMS]) {
        let mut presented = self.presented.lock();
        let taken = match self.try_read(|| self.take()) {
            Some(taken) => {
                self.stale.store(false, Ordering::Relaxed);
                taken
            }
            None => {
                self.stale.store(true, Ordering::Relaxed);
                match *presented {
                    Some(taken) => taken,
                    // Never presented: nothing to show in its place.
                    None => self.read(|| self.take()),
                }
            }
        };
        *presented = Some(taken);
        let (origin, mut values, colors) = taken;
        for (block, entry) in colors.into_iter().enumerate() {
            if entry != 0 {
                let alpha = values[block * 4 + 3];
                let rgba = crate::dynamic_color_rgba(entry as usize - 1, alpha);
                values[block * 4..block * 4 + 4].copy_from_slice(&[rgba.r, rgba.g, rgba.b, rgba.a]);
            }
        }
        ((since_epoch(at) - origin) as f64 / 1e9, values)
    }
}

/// A shader as the scene holds it.
#[derive(Clone, Debug)]
pub struct PaintShader {
    /// Where it is drawn among the scene's primitives.
    pub order: DrawOrder,
    /// The quad, in device pixels.
    pub bounds: Bounds<ScaledPixels>,
    /// What of the quad is drawn.
    pub content_mask: ContentMask<ScaledPixels>,
    /// The program drawing it.
    pub program: &'static ShaderProgram,
    /// The uniforms the program reads, shared with the app.
    pub uniforms: std::sync::Arc<ShaderUniforms>,
    /// The image the program samples, in the sprite atlas.
    pub image: Option<AtlasTile>,
    /// The layer group the program samples as its image: what was painted
    /// inside [`Window::paint_layer_group`](crate::Window::paint_layer_group),
    /// drawn into a texture of its own.
    pub group: Option<usize>,
    /// Where the shader's origin sits in its group's texture, which holds
    /// the visible part of the shader's bounds with its content moved to the
    /// texture's origin, or is the window's size with its content where it
    /// was painted. Taken when the group closes, so an enclosing group
    /// moving the shader leaves it as it is.
    pub group_inset: crate::Point<ScaledPixels>,
}

impl From<PaintShader> for Primitive {
    fn from(shader: PaintShader) -> Self {
        Primitive::Shader(shader)
    }
}

/// One shader as a renderer hands it to the GPU: its quad, its clip, and
/// its uniforms and time as they are for the frame being presented. Laid out
/// for Metal and WGSL alike: blocks of four 16-byte aligned floats.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct ShaderInstance {
    /// x, y, width, height.
    pub bounds: [f32; 4],
    /// The content mask: x, y, width, height.
    pub clip: [f32; 4],
    /// The uniforms as the frame shows them.
    pub uniforms: [f32; SHADER_UNIFORMS],
    /// `time` first; the rest pads the block.
    pub time: [f32; 4],
    /// The image's tile in its atlas texture, in texels: x, y, width, height.
    pub tile: [f32; 4],
}

impl Default for ShaderInstance {
    fn default() -> Self {
        Self {
            bounds: [0.0; 4],
            clip: [0.0; 4],
            uniforms: [0.0; SHADER_UNIFORMS],
            time: [0.0; 4],
            tile: [0.0; 4],
        }
    }
}

impl ShaderInstance {
    /// `shader` as the frame presented at `at` shows it.
    pub fn of(shader: &PaintShader, at: Instant) -> Self {
        let (seconds, mut uniforms) = shader.uniforms.presented_at(at);
        let time = match shader.program.prepare {
            Some(prepare) => prepare(&mut uniforms, seconds),
            None => seconds as f32,
        };
        let rect = |b: &Bounds<ScaledPixels>| {
            [b.origin.x.0, b.origin.y.0, b.size.width.0, b.size.height.0]
        };
        Self {
            bounds: rect(&shader.bounds),
            clip: rect(&shader.content_mask.bounds),
            uniforms,
            time: [time, 0.0, 0.0, 0.0],
            tile: match (&shader.image, shader.group) {
                (Some(tile), _) => {
                    let b = tile.bounds;
                    [
                        b.origin.x.0 as f32,
                        b.origin.y.0 as f32,
                        b.size.width.0 as f32,
                        b.size.height.0 as f32,
                    ]
                }
                // A group's texture holds the quad's bounds from its inset.
                (None, Some(_)) => [
                    shader.group_inset.x.0,
                    shader.group_inset.y.0,
                    shader.bounds.size.width.0,
                    shader.bounds.size.height.0,
                ],
                (None, None) => [0.0; 4],
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::time::Duration;

    #[test]
    fn a_change_presents_once() {
        let uniforms = ShaderUniforms::new();
        let now = Instant::now();
        assert!(uniforms.set(3, 0.25));
        assert_eq!(uniforms.get(3), 0.25);
        assert!(uniforms.take_present(now));
        assert!(!uniforms.take_present(now));
        assert!(!uniforms.set(3, 0.25), "the same value is no change");
        assert!(!uniforms.take_present(now));
        assert!(!uniforms.is_live(now));
    }

    #[test]
    fn a_deadline_presents_until_it_passes_and_once_after() {
        let uniforms = ShaderUniforms::new();
        let now = Instant::now();
        uniforms.present_until(Some(now + Duration::from_millis(50)));
        assert!(uniforms.is_live(now));
        assert!(uniforms.take_present(now));
        assert!(uniforms.take_present(now + Duration::from_millis(10)));
        let after = now + Duration::from_millis(60);
        assert!(uniforms.take_present(after), "the present that lands it");
        assert!(!uniforms.take_present(after));
        assert!(!uniforms.is_live(after), "then the window parks");
    }

    #[test]
    fn a_paced_shader_presents_as_it_moves_no_more_often_than_its_interval() {
        let uniforms = ShaderUniforms::new();
        let interval = Duration::from_millis(100);
        uniforms.set_present_interval(interval);
        assert_eq!(uniforms.present_interval(), interval);
        uniforms.present_continuously();
        let now = Instant::now();
        assert!(uniforms.wants_present(now));
        assert!(uniforms.take_present(now));
        let soon = now + Duration::from_millis(30);
        assert!(
            uniforms.is_live(soon),
            "a paced shader keeps the refreshes coming"
        );
        assert!(
            !uniforms.wants_present(soon),
            "but asks for no present within its interval"
        );
        assert_eq!(uniforms.present_cadence(soon), Some(interval));
        let due = now + interval - Duration::from_millis(2);
        assert!(
            uniforms.wants_present(due),
            "a refresh arriving a little early for the interval presents"
        );
        assert!(uniforms.take_present(due));
        assert!(
            !uniforms.wants_present(due + Duration::from_millis(50)),
            "and the next interval counts from it"
        );
        assert!(uniforms.wants_present(due + interval));
    }

    #[test]
    fn a_paced_shader_shows_a_write_and_its_landing_at_once() {
        let uniforms = ShaderUniforms::new();
        uniforms.set_present_interval(Duration::from_secs(3600));
        let now = Instant::now();
        uniforms.present_until(Some(now + Duration::from_millis(50)));
        assert!(uniforms.take_present(now));
        let moving = now + Duration::from_millis(10);
        assert!(!uniforms.wants_present(moving));
        assert!(uniforms.set(0, 1.0));
        assert!(uniforms.wants_present(moving), "a write is shown at once");
        assert_eq!(uniforms.present_cadence(moving), Some(Duration::ZERO));
        assert!(uniforms.take_present(moving));
        assert!(!uniforms.wants_present(moving + Duration::from_millis(10)));
        let after = now + Duration::from_millis(60);
        assert!(
            uniforms.wants_present(after),
            "the present landing the deadline is not paced"
        );
        assert!(uniforms.take_present(after));
        assert!(!uniforms.wants_present(after));
        assert!(!uniforms.is_live(after), "then the window parks");
        assert_eq!(uniforms.present_cadence(after), None);
    }

    #[test]
    fn any_present_drawing_a_paced_shader_restarts_its_interval() {
        let uniforms = ShaderUniforms::new();
        let interval = Duration::from_millis(100);
        uniforms.set_present_interval(interval);
        uniforms.present_continuously();
        let now = Instant::now();
        assert!(uniforms.take_present(now));
        let other = now + Duration::from_millis(60);
        assert!(
            !uniforms.take_present(other),
            "a present another shader asked for draws this one, unasked"
        );
        assert!(
            !uniforms.wants_present(now + interval),
            "its interval counts from the latest present"
        );
        assert!(uniforms.wants_present(other + interval));
    }

    #[test]
    fn asking_whether_to_present_takes_nothing() {
        let uniforms = ShaderUniforms::new();
        let now = Instant::now();
        uniforms.set(0, 1.0);
        assert!(uniforms.wants_present(now));
        assert!(uniforms.wants_present(now));
        assert!(uniforms.take_present(now));
        assert!(!uniforms.wants_present(now));
        assert_eq!(uniforms.present_cadence(now), None);
    }

    #[test]
    fn time_counts_from_the_origin() {
        let uniforms = ShaderUniforms::new();
        let origin = shader_epoch() + Duration::from_secs(1_000_000);
        uniforms.set_origin(origin);
        let (seconds, _) = uniforms.presented_at(origin + Duration::from_millis(1500));
        assert!((seconds - 1.5).abs() < 1e-9, "{seconds}");
    }

    #[test]
    fn a_panic_mid_publish_leaves_the_block_readable() {
        let uniforms = Arc::new(ShaderUniforms::new());
        let writer = uniforms.clone();
        let panicked = std::thread::spawn(move || {
            writer.publish(|| {
                writer.set(0, 1.0);
                panic!("a writer fails mid-publish");
            })
        })
        .join();
        assert!(panicked.is_err());
        assert_eq!(uniforms.snapshot()[0], 1.0);
        uniforms.set(0, 2.0);
        assert_eq!(uniforms.snapshot()[0], 2.0);
    }

    #[test]
    fn a_present_never_waits_on_a_writer() {
        let uniforms = Arc::new(ShaderUniforms::new());
        uniforms.set(0, 1.0);
        let now = Instant::now();
        assert_eq!(uniforms.presented_at(now).1[0], 1.0);
        uniforms.take_present(now);

        let (entered, inside) = std::sync::mpsc::channel();
        let (release, released) = std::sync::mpsc::channel::<()>();
        let writer = {
            let uniforms = uniforms.clone();
            std::thread::spawn(move || {
                uniforms.publish(|| {
                    uniforms.set(0, 2.0);
                    entered.send(()).unwrap();
                    released.recv().unwrap();
                })
            })
        };
        inside.recv().unwrap();
        let started = Instant::now();
        let (_, values) = uniforms.presented_at(now);
        assert!(started.elapsed() < Duration::from_millis(50));
        assert_eq!(values[0], 1.0, "the last present's copy");
        assert!(
            uniforms.is_live(now),
            "a stale present keeps the frames coming"
        );
        release.send(()).unwrap();
        writer.join().unwrap();
        assert!(uniforms.take_present(now));
        assert_eq!(uniforms.presented_at(now).1[0], 2.0);
        uniforms.take_present(now);
        assert!(!uniforms.is_live(now), "whole again: at rest");
    }

    #[test]
    fn writes_in_one_publish_are_seen_together() {
        let uniforms = Arc::new(ShaderUniforms::new());
        let reader = {
            let uniforms = uniforms.clone();
            std::thread::spawn(move || {
                for _ in 0..20_000 {
                    let values = uniforms.snapshot();
                    assert_eq!(values[0], values[1], "half a publish");
                }
            })
        };
        for i in 0..20_000 {
            let v = i as f32;
            uniforms.publish(|| {
                uniforms.set(0, v);
                uniforms.set(1, v);
            });
        }
        reader.join().unwrap();
    }

    #[test]
    fn the_instance_is_aligned_blocks() {
        assert_eq!(
            std::mem::size_of::<ShaderInstance>(),
            4 * (4 + 4 + SHADER_UNIFORMS + 4 + 4)
        );
    }

    #[test]
    fn prepare_rewrites_the_copy_and_sets_the_time() {
        static HALVED: ShaderProgram = ShaderProgram {
            name: "test-prepare",
            msl: "",
            wgsl: "",
            prepare: Some(&|u, seconds| {
                u[0] *= 0.5;
                (seconds * 2.0) as f32
            }),
        };
        let uniforms = Arc::new(ShaderUniforms::new());
        uniforms.set(0, 8.0);
        let origin = shader_epoch() + Duration::from_secs(10);
        uniforms.set_origin(origin);
        let shader = PaintShader {
            order: 0,
            bounds: Default::default(),
            content_mask: Default::default(),
            program: &HALVED,
            uniforms: uniforms.clone(),
            image: None,
            group: None,
            group_inset: Default::default(),
        };
        let instance = ShaderInstance::of(&shader, origin + Duration::from_secs(3));
        assert_eq!(instance.uniforms[0], 4.0);
        assert_eq!(instance.time[0], 6.0);
        assert_eq!(uniforms.get(0), 8.0, "the app's copy is left as it was");
    }
}
