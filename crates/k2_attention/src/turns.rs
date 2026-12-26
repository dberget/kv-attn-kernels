//! Loops whose turns do not hang on each other, for several threads.
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::OnceLock;
use std::time::Instant;

/// An array that several threads work on at the same time.
pub struct Shared<A: ?Sized>(*mut A);
unsafe impl<A: ?Sized + Send> Sync for Shared<A> {}
impl<A: ?Sized> Shared<A> {
    pub fn of(a: &mut A) -> Shared<A> {
        Shared(a)
    }
    /// # Safety
    /// No thread may touch a place that another one writes while both are at work.
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn all(&self) -> &mut A {
        unsafe { &mut *self.0 }
    }
}
impl<A: ?Sized + Room> Shared<A> {
    /// A room that each thread has for itself. The first one takes the room that is there.
    /// # Safety
    /// Only one thread may be the first, `me` 0.
    #[inline(always)]
    pub unsafe fn mine<'a>(&'a self, me: usize, own: &'a mut Option<A::Own>) -> &'a mut A {
        let there = unsafe { &mut *self.0 };
        if me == 0 { there } else { A::of(own.insert(there.like())) }
    }
}
pub trait Room {
    type Own;
    /// As long, and all 0.
    fn like(&self) -> Self::Own;
    fn of(own: &mut Self::Own) -> &mut Self;
}
impl<T: Copy + Default> Room for [T] {
    type Own = Vec<T>;
    fn like(&self) -> Vec<T> {
        vec![T::default(); self.len()]
    }
    fn of(own: &mut Vec<T>) -> &mut [T] {
        own
    }
}
impl<T: Copy + Default, const N: usize> Room for [T; N] {
    type Own = Vec<T>;
    fn like(&self) -> Vec<T> {
        vec![T::default(); N]
    }
    fn of(own: &mut Vec<T>) -> &mut [T; N] {
        (&mut own[..]).try_into().expect("it is so long")
    }
}

/// What is known of a loop: how long one of its turns takes, in thousandths of a nanosecond, 0 if nobody knows; and how often one thread did it alone.
pub struct Cost {
    turn: AtomicU64,
    alone: AtomicU64,
}
impl Cost {
    #[allow(clippy::new_without_default)]
    pub const fn new() -> Cost {
        Cost { turn: AtomicU64::new(0), alone: AtomicU64::new(0) }
    }
    fn learn(&self, took: u64, turns: u64) {
        self.turn.store((took as f64 * 1000.0 / turns as f64) as u64 + 1, Relaxed);
    }
}
/// The turns that a thread takes, some at a time. `me`: which thread it is.
pub struct Turns<'a> {
    gone: &'a AtomicU64,
    from: i64,
    turns: u64,
    some: u64,
    pub me: usize,
}
impl Iterator for Turns<'_> {
    type Item = Range<i64>;
    #[inline]
    fn next(&mut self) -> Option<Range<i64>> {
        let k = self.gone.fetch_add(self.some, Relaxed);
        if k >= self.turns {
            return None;
        }
        Some(self.from.wrapping_add(k as i64)..self.from.wrapping_add(self.turns.min(k + self.some) as i64))
    }
}
/// So many nanoseconds of work are worth a thread.
const WORTH: f64 = 50_000.0;
/// Of a loop that one thread does alone, one time of so many is measured.
const OFTEN: u64 = 32;
fn threads() -> u64 {
    static THREADS: OnceLock<u64> = OnceLock::new();
    *THREADS.get_or_init(|| {
        // THREADS=4 in front of the program: four at most, as for `ouro run`.
        let most = std::thread::available_parallelism().map_or(1, |n| n.get() as u64);
        std::env::var("THREADS").ok().and_then(|n| n.parse::<u64>().ok()).map_or(most, |n| n.clamp(1, most))
    })
}
/// Does all turns, on as many threads as what they took before is worth. When it returns, all are done.
#[inline]
pub fn share(cost: &Cost, over: Range<i64>, work: impl Fn(Turns) + Sync) {
    if over.end <= over.start {
        return;
    }
    let turns = over.end.wrapping_sub(over.start) as u64;
    let gone = AtomicU64::new(0);
    let turn = cost.turn.load(Relaxed);
    let many = if turns == 1 { 1 } else { threads().min(turns) };
    let many = if turn == 0 { many } else { many.min((turns as f64 * turn as f64 / 1000.0 / WORTH) as u64) };
    if many < 2 {
        let alone = cost.alone.load(Relaxed);
        cost.alone.store(alone.wrapping_add(1), Relaxed);
        let begun = if alone % OFTEN == 0 { Some(Instant::now()) } else { None };
        work(Turns { gone: &gone, from: over.start, turns, some: turns, me: 0 });
        if let Some(t) = begun {
            cost.learn(t.elapsed().as_nanos() as u64, turns);
        }
        return;
    }
    let took = AtomicU64::new(0);
    // Small pieces, for turns may be of very different length.
    let some = (turns / (32 * many)).max(1);
    let hand = |me: usize| {
        let begun = Instant::now();
        work(Turns { gone: &gone, from: over.start, turns, some, me });
        took.fetch_add(begun.elapsed().as_nanos() as u64, Relaxed);
    };
    std::thread::scope(|s| {
        let hand = &hand;
        for me in 1..many as usize {
            // Where there is no thread more, those that are there do it.
            if std::thread::Builder::new().spawn_scoped(s, move || hand(me)).is_err() {
                break;
            }
        }
        hand(0);
    });
    cost.learn(took.load(Relaxed), turns);
}