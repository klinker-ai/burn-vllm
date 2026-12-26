//! Persistent parked worker pool for short, frequent CPU dispatches.
//!
//! Rayon re-enters its scheduler and crossbeam-epoch's reclamation domain for
//! every split and steal; a decode step issues hundreds of small dispatches, so
//! that bookkeeping can end up a large share of the profile. Here the workers stay
//! alive between dispatches and park instead of spinning: the caller publishes
//! one job, bumps a generation counter, and every participant (caller included)
//! drains a private range, stealing half of the largest remaining range when
//! its own is empty.
//!
//! Dispatches are serialized, and a dispatch nested inside a job runs serially
//! on the calling thread instead of deadlocking. When no dispatch is installed
//! ([`install`]) the helpers fall back to Rayon, so a call site can serve both a
//! phase that wants the parked pool and one that keeps Rayon.

use std::any::Any;
use std::cell::Cell;
use std::hint;
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};

/// Never exceed this many threads, however many CPUs the host reports.
const MAX_THREADS: usize = 32;

/// Resolve the parked pool's width. `BURN_ROWPOOL_THREADS` is the pool's own
/// override; then the decode share of the resolved CPU budget when
/// `threads::CpuBudget::init` ran, then the environment fallbacks that only
/// matter for direct module users (unit tests, examples). The budget share is
/// the decode share, not `BURN_CPU_THREADS`, which is the MoE pool's budget.
/// `0` (a share of nothing) is not a width either, so it falls through.
fn thread_count() -> usize {
    let env = |name: &str| {
        std::env::var(name)
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n > 0)
    };
    env("BURN_ROWPOOL_THREADS")
        .or_else(|| {
            crate::threads::CpuBudget::initialized()
                .then(|| crate::threads::CpuBudget::resolved().decode)
        })
        .or_else(|| env("RAYON_NUM_THREADS"))
        .or_else(|| thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(8)
        .clamp(1, MAX_THREADS)
}

/// Keep a hot atomic on its own cache line: participants CAS their own range
/// while thieves snapshot every range, and sharing a line turns the snapshots
/// into a coherence storm.
#[repr(align(64))]
struct Padded<T>(T);

impl<T> std::ops::Deref for Padded<T> {
    type Target = T;
    fn deref(&self) -> &T {
        &self.0
    }
}

fn pack(start: usize, end: usize) -> u64 {
    ((start as u64) << 32) | end as u64
}

fn unpack(v: u64) -> (usize, usize) {
    ((v >> 32) as usize, (v & 0xffff_ffff) as usize)
}

/// Dispatch word: generation in the high bits, participant count in the low 6
/// (participants never exceed MAX_THREADS). Word 0 means no dispatch yet.
fn pack_word(generation: u64, participants: usize) -> u64 {
    debug_assert!(participants < 64);
    (generation << 6) | participants as u64
}

fn word_generation(word: u64) -> u64 {
    word >> 6
}

fn word_participants(word: u64) -> usize {
    (word & 0x3f) as usize
}

struct Inner {
    /// Dispatch word, stored last in [`Pool::run`] so an Acquire load publishes
    /// the whole dispatch. Workers must read the generation and the width from
    /// this one word: separate atomics let a worker act on a mix of two
    /// dispatches' state (a stale job pointer, or `done` counted for the wrong
    /// dispatch).
    generation: Padded<AtomicU64>,
    done: Padded<AtomicUsize>,
    /// `*const ErasedJob` as a usize; valid until `done` reaches `participants - 1`.
    job: Padded<AtomicUsize>,
    /// Remaining `[start, end)` range per participant, packed (steal mode).
    ranges: Box<[Padded<AtomicU64>]>,
    /// Shared cursor (cursor mode) and the dispatch length it drains.
    next: Padded<AtomicUsize>,
    len: Padded<AtomicUsize>,
    /// Thread waiting for the current dispatch, tagged with its generation so a
    /// straggler from the previous dispatch cannot consume it.
    caller: Mutex<Option<(u64, thread::Thread)>>,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
    /// One scratch value per thread, kept across dispatches: a decode step
    /// issues hundreds of them and re-allocating the per-worker rows each time
    /// is pure overhead. Slot `p` is only ever touched by participant `p`.
    scratch: Box<[Mutex<Option<Box<dyn Any + Send>>>]>,
    workers: usize,
    /// Successful steals; the dispatch delta lets tests observe balancing.
    steals: AtomicU64,
}

struct Pool {
    inner: Arc<Inner>,
    handles: Vec<JoinHandle<()>>,
}

static POOL: OnceLock<Pool> = OnceLock::new();
/// Serializes dispatches: there is one published job at a time.
static GATE: Mutex<()> = Mutex::new(());

thread_local! {
    /// Participants of the dispatch installed on this thread, 0 when the
    /// thread keeps Rayon.
    static ACTIVE: Cell<usize> = const { Cell::new(0) };
    /// Nesting depth inside a parked job.
    static DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Restores [`ACTIVE`] on drop, including when the job panics.
struct InstallGuard(usize);

impl InstallGuard {
    fn enter(participants: usize) -> Self {
        Self(ACTIVE.with(|a| a.replace(participants.max(1))))
    }
}

impl Drop for InstallGuard {
    fn drop(&mut self) {
        ACTIVE.with(|a| a.set(self.0));
    }
}

/// A type-erased dispatch: `run` is monomorphized for the concrete job and
/// recovers it from `ptr`.
struct ErasedJob {
    ptr: *const (),
    len: usize,
    run: unsafe fn(*const (), &Inner, usize),
}

// The job lives on the dispatching thread's stack for the whole dispatch and
// the concrete types behind it are `Sync`; `ptr` is only dereferenced by
// participants while the caller is still inside `run`.
unsafe impl Sync for ErasedJob {}
unsafe impl Send for ErasedJob {}

struct JobData<I, F> {
    init: I,
    f: F,
}

/// Run `f` with this participant's persistent scratch value of type `S`.
/// `init` runs only when the slot is empty or holds another type; the value
/// survives across dispatches, so callers must overwrite whatever they read
/// (the parked pool has always reused per-worker scratch this way).
fn with_scratch<S, R>(
    inner: &Inner,
    p: usize,
    init: &dyn Fn() -> S,
    f: impl FnOnce(&mut S) -> R,
) -> R
where
    S: Send + 'static,
{
    let cached = {
        let mut slot = inner.scratch[p].lock().unwrap_or_else(|e| e.into_inner());
        slot.take()
    };
    let mut scratch = match cached.and_then(|b| b.downcast::<S>().ok()) {
        Some(b) => *b,
        None => init(),
    };
    let out = f(&mut scratch);
    let mut slot = inner.scratch[p].lock().unwrap_or_else(|e| e.into_inner());
    *slot = Some(Box::new(scratch));
    out
}

fn split(p: usize, participants: usize, len: usize) -> (usize, usize) {
    let base = len / participants;
    let rem = len % participants;
    let start = p * base + p.min(rem);
    (start, start + base + usize::from(p < rem))
}

/// Take one index from participant `p`'s own range.
fn take(inner: &Inner, p: usize) -> Option<usize> {
    let slot = &inner.ranges[p];
    loop {
        let v = slot.load(Ordering::Relaxed);
        let (start, end) = unpack(v);
        if start == end {
            return None;
        }
        if slot
            .compare_exchange_weak(
                v,
                pack(start + 1, end),
                Ordering::Relaxed,
                Ordering::Relaxed,
            )
            .is_ok()
        {
            return Some(start);
        }
    }
}

/// Steal the front half of the largest remaining range. The work list is
/// ordered most-expensive-first, so the front half is the heavier one and the
/// victim keeps a shorter tail; the thief starts on it immediately.
fn steal(inner: &Inner, p: usize, participants: usize) -> bool {
    loop {
        let mut best = (0usize, 0u64, 0usize);
        for q in 0..participants {
            if q == p {
                continue;
            }
            let v = inner.ranges[q].load(Ordering::Relaxed);
            let (start, end) = unpack(v);
            if end - start > best.0 {
                best = (end - start, v, q);
            }
        }
        let (len, v, q) = best;
        if len < 2 {
            return false;
        }
        let (start, end) = unpack(v);
        let mid = start + len / 2;
        if inner.ranges[q]
            .compare_exchange(v, pack(mid, end), Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            inner.steals.fetch_add(1, Ordering::Relaxed);
            // `p`'s own range is empty here: only `p` writes its slot and it
            // just exhausted it.
            inner.ranges[p].store(pack(start, mid), Ordering::Relaxed);
            return true;
        }
        // Lost the race; look again.
    }
}

struct DepthGuard;

impl DepthGuard {
    fn enter() -> Self {
        DEPTH.with(|d| d.set(d.get() + 1));
        Self
    }
}

impl Drop for DepthGuard {
    fn drop(&mut self) {
        DEPTH.with(|d| d.set(d.get() - 1));
    }
}

unsafe fn drain<S, I, F>(ptr: *const (), inner: &Inner, p: usize)
where
    S: Send + 'static,
    I: Fn() -> S,
    F: Fn(&mut S, usize) + Sync,
{
    let job = unsafe { &*(ptr as *const JobData<I, F>) };
    with_scratch(inner, p, &job.init, |s| {
        if !steal_enabled() {
            let len = inner.len.load(Ordering::Relaxed);
            // The word cannot change while a participant is inside `drain`:
            // the dispatch completes only once every participant's guard drops.
            let participants = word_participants(inner.generation.load(Ordering::Relaxed));
            // Hand out chunks so the shared counter is touched a bounded number
            // of times even when the work list is 150k rows long.
            let chunk = (len / (participants * 8)).max(1);
            loop {
                let i = inner.next.fetch_add(chunk, Ordering::Relaxed);
                if i >= len {
                    break;
                }
                for u in i..(i + chunk).min(len) {
                    (job.f)(s, u);
                }
            }
            return;
        }
        let participants = word_participants(inner.generation.load(Ordering::Relaxed));
        loop {
            match take(inner, p) {
                Some(i) => (job.f)(s, i),
                None if steal(inner, p, participants) => {}
                None => break,
            }
        }
    });
}

/// Steal-half balancing is the default; `BURN_ROWPOOL_STEAL=0` restores the
/// single shared cursor for A/B.
fn steal_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("BURN_ROWPOOL_STEAL").as_deref() != Ok("0"))
}

struct DoneGuard<'a> {
    inner: &'a Inner,
    /// The dispatch word this participant observed.
    word: u64,
}

impl Drop for DoneGuard<'_> {
    fn drop(&mut self) {
        let target = word_participants(self.word).max(1) - 1;
        if self.inner.done.fetch_add(1, Ordering::Release) + 1 != target {
            return;
        }
        let mut slot = self.inner.caller.lock().unwrap();
        if slot.as_ref().is_some_and(|(w, _)| *w == self.word) {
            let (_, t) = slot.take().unwrap();
            drop(slot);
            t.unpark();
        }
    }
}

impl Pool {
    fn new(threads: usize) -> Self {
        // The caller participates, so only `threads - 1` extra threads.
        let workers = threads - 1;
        let ranges = (0..threads)
            .map(|_| Padded(AtomicU64::new(0)))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let scratch = (0..threads)
            .map(|_| Mutex::new(None))
            .collect::<Vec<_>>()
            .into_boxed_slice();
        let inner = Arc::new(Inner {
            generation: Padded(AtomicU64::new(0)),
            done: Padded(AtomicUsize::new(0)),
            job: Padded(AtomicUsize::new(0)),
            ranges,
            next: Padded(AtomicUsize::new(0)),
            len: Padded(AtomicUsize::new(0)),
            caller: Mutex::new(None),
            panic: Mutex::new(None),
            scratch,
            workers,
            steals: AtomicU64::new(0),
        });
        let mut handles = Vec::with_capacity(workers);
        for w in 0..workers {
            let inner = Arc::clone(&inner);
            handles.push(
                thread::Builder::new()
                    .name("rowpool".into())
                    .spawn(move || worker(inner, w + 1))
                    .expect("spawn row worker"),
            );
        }
        Pool { inner, handles }
    }

    /// Dispatch `job` and return how many steals it performed. The gate is
    /// held for the whole call, so the delta belongs to this dispatch alone.
    fn run(&self, participants: usize, job: &ErasedJob) -> u64 {
        // A job panic is re-raised below while the gate is held; recover it so
        // one bad dispatch cannot poison every later one (core/pool.rs does
        // the same).
        let _gate = GATE.lock().unwrap_or_else(|e| e.into_inner());
        let inner = &*self.inner;
        let steals_before = inner.steals.load(Ordering::Relaxed);
        let participants = participants.clamp(1, inner.workers + 1);
        if steal_enabled() {
            for p in 0..inner.workers + 1 {
                let (start, end) = if p < participants {
                    split(p, participants, job.len)
                } else {
                    (0, 0)
                };
                inner.ranges[p].store(pack(start, end), Ordering::Relaxed);
            }
        }
        inner.done.store(0, Ordering::Relaxed);
        inner.next.store(0, Ordering::Relaxed);
        inner.len.store(job.len, Ordering::Relaxed);
        inner
            .job
            .store(std::ptr::from_ref(job) as usize, Ordering::Release);
        // Publish the word last: an Acquire load of it guarantees the job
        // pointer and every counter above are already visible.
        let word = pack_word(
            word_generation(inner.generation.load(Ordering::Relaxed)) + 1,
            participants,
        );
        *inner.caller.lock().unwrap() = Some((word, thread::current()));
        inner.generation.store(word, Ordering::Release);
        for h in self.handles.iter().take(participants - 1) {
            h.thread().unpark();
        }
        let result = panic::catch_unwind(AssertUnwindSafe(|| {
            let _depth = DepthGuard::enter();
            unsafe { (job.run)(job.ptr, inner, 0) }
        }));
        if participants > 1 {
            let mut spins = 0u32;
            while inner.done.load(Ordering::Acquire) < participants - 1 {
                if spins < 1024 {
                    hint::spin_loop();
                    spins += 1;
                } else {
                    thread::park();
                    spins = 0;
                }
            }
        }
        // Every worker has stopped touching `job`, so it may be dropped.
        hint::black_box(job);
        let steals = inner.steals.load(Ordering::Relaxed) - steals_before;
        let worker_panic = inner.panic.lock().unwrap().take();
        if let Some(p) = worker_panic {
            panic::resume_unwind(p);
        }
        if let Err(p) = result {
            panic::resume_unwind(p);
        }
        steals
    }
}

fn worker(inner: Arc<Inner>, p: usize) {
    let mut seen = 0u64;
    loop {
        let mut spins = 0u32;
        loop {
            let word = inner.generation.load(Ordering::Acquire);
            if word != seen {
                seen = word;
                break;
            }
            if spins < 64 {
                hint::spin_loop();
                spins += 1;
            } else {
                thread::park();
                spins = 0;
            }
        }
        if p >= word_participants(seen) {
            continue;
        }
        let job = unsafe { &*(inner.job.load(Ordering::Acquire) as *const ErasedJob) };
        let guard = DoneGuard {
            inner: &inner,
            word: seen,
        };
        let res = panic::catch_unwind(AssertUnwindSafe(|| {
            let _depth = DepthGuard::enter();
            unsafe { (job.run)(job.ptr, &inner, p) }
        }));
        if let Err(payload) = res
            && let Ok(mut slot) = inner.panic.lock()
        {
            slot.get_or_insert(payload);
        }
        drop(guard);
    }
}

/// Run `f` with the parked pool installed for `participants` threads.
pub fn install<T>(participants: usize, f: impl FnOnce() -> T) -> T {
    let _guard = InstallGuard::enter(participants);
    f()
}

/// Participants in the parked pool, caller included.
pub fn width() -> usize {
    POOL.get_or_init(|| Pool::new(thread_count())).inner.workers + 1
}

/// Whether a parked dispatch is installed on this thread.
pub fn installed() -> bool {
    ACTIVE.with(|a| a.get() > 0)
}

fn nested() -> bool {
    DEPTH.with(|d| d.get() > 0)
}

fn dispatch(participants: usize, job: &ErasedJob) -> u64 {
    let pool = POOL.get_or_init(|| Pool::new(thread_count()));
    pool.run(participants, job)
}

/// Parallel `for_each_init` over `0..len`.
///
/// The index list is expected most-expensive-first: steal-half gives the front
/// (heavier) half to the thief while the victim keeps a shorter tail. Any order
/// stays correct - each index still runs exactly once - but only a cost-sorted
/// list balances well.
pub fn for_each_init<S, I, F>(len: usize, init: I, f: F)
where
    S: Send + 'static,
    I: Fn() -> S + Send + Sync,
    F: Fn(&mut S, usize) + Send + Sync,
{
    run_indexed_counted(len, init, f);
}

/// [`for_each_init`] that also reports how many steals the dispatch performed.
#[cfg(test)]
fn for_each_init_counted<S, I, F>(len: usize, init: I, f: F) -> u64
where
    S: Send + 'static,
    I: Fn() -> S + Send + Sync,
    F: Fn(&mut S, usize) + Send + Sync,
{
    run_indexed_counted(len, init, f)
}

fn run_indexed_counted<S, I, F>(len: usize, init: I, f: F) -> u64
where
    S: Send + 'static,
    I: Fn() -> S + Send + Sync,
    F: Fn(&mut S, usize) + Send + Sync,
{
    if len == 0 {
        return 0;
    }
    if nested() {
        let mut s = init();
        for i in 0..len {
            f(&mut s, i);
        }
        return 0;
    }
    if !installed() {
        use rayon::prelude::*;
        (0..len).into_par_iter().for_each_init(init, f);
        return 0;
    }
    let participants = ACTIVE.with(|a| a.get()).min(len);
    let job = JobData { init, f };
    let erased = ErasedJob {
        ptr: std::ptr::from_ref(&job) as *const (),
        len,
        run: drain::<S, I, F>,
    };
    dispatch(participants, &erased)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_index_runs_exactly_once() {
        let len = 4096;
        let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
        install(8, || {
            for_each_init(
                len,
                || (),
                |_, i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                },
            )
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn exhausted_workers_steal_half() {
        let len = 16;
        let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
        // One participant sleeps on its first item, so the others run dry and
        // have to steal. The count comes back from this dispatch only.
        let steals = install(4, || {
            for_each_init_counted(
                len,
                || (),
                |_, i| {
                    if i == 0 {
                        thread::sleep(std::time::Duration::from_millis(50));
                    }
                    hits[i].fetch_add(1, Ordering::Relaxed);
                },
            )
        });
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        assert!(steals > 0, "no steal happened, balancing did not run");
    }

    #[test]
    fn nested_dispatch_runs_serial() {
        let sums: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
        install(4, || {
            for_each_init(
                64,
                || (),
                |_, i| {
                    for_each_init(
                        4,
                        || (),
                        |_, j| {
                            sums[i].fetch_add(j, Ordering::Relaxed);
                        },
                    );
                },
            )
        });
        assert!(
            sums.iter()
                .all(|s| s.load(Ordering::Relaxed) == 0 + 1 + 2 + 3)
        );
    }

    #[test]
    fn falls_back_to_rayon_without_install() {
        let hits: Vec<AtomicUsize> = (0..1000).map(|_| AtomicUsize::new(0)).collect();
        for_each_init(
            1000,
            || (),
            |_, i| {
                hits[i].fetch_add(1, Ordering::Relaxed);
            },
        );
        assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
    }

    #[test]
    fn panicking_dispatch_does_not_poison_the_gate() {
        install(4, || {
            let panicked = panic::catch_unwind(|| {
                for_each_init(64, || (), |_, _| panic!("boom"));
            });
            assert!(panicked.is_err());
            // run() re-raises the job panic while holding GATE; with
            // GATE.lock().unwrap() that poisoned the gate and every later
            // dispatch panicked too.
            let hits: Vec<AtomicUsize> = (0..64).map(|_| AtomicUsize::new(0)).collect();
            for_each_init(
                64,
                || (),
                |_, i| {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                },
            );
            assert!(hits.iter().all(|h| h.load(Ordering::Relaxed) == 1));
        });
    }

    #[test]
    fn width_changes_between_dispatches() {
        // Participants are min(installed width, len), so consecutive
        // dispatches run at different widths; every index must still run
        // exactly once.
        for round in 0..64usize {
            let width = 1 + round % 8;
            let len = 64 + round * 7;
            let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
            install(width, || {
                for_each_init(
                    len,
                    || (),
                    |_, i| {
                        hits[i].fetch_add(1, Ordering::Relaxed);
                    },
                );
            });
            assert!(
                hits.iter().all(|h| h.load(Ordering::Relaxed) == 1),
                "round {round}: width {width} len {len}"
            );
        }
    }
}
