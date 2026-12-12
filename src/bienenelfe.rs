//! Bienenelfe-1 (`bienenelfe1`) CPU forward pass.
//!
//! The reference is llama.cpp `src/models/bienenelfe1.cpp` plus the
//! `llama-graph.cpp` helpers it calls. This is a CPU-first port like
//! [`crate::inkling2`]: it reads mmap'd GGUF bytes directly and uses
//! `cpu_moe` / `quant` for the matrix products, so it runs without the CubeCL
//! backend.
//!
//! Architecture summary:
//! - hybrid attention: sliding-window layers with RoPE and full-attention
//!   layers without (NoPE), GQA with per-head QK RMS norms;
//! - pre-norm residual blocks: `x += attn_post_norm(attn(norm(x)))`, then
//!   `x += post_ffw_norm(moe(norm(x)) + shared(norm(x)))`;
//! - sigmoid MoE router with a selection bias and one always-on shared expert.

use crate::cpu_moe::QuantX;
use anyhow::{Result, ensure};
use lm_loader::{GgmlType, Gguf, TensorInfo};
use std::collections::{HashMap, VecDeque};

pub use lm_loader::BienenelfeConfig as Config;

/// Validate the global and per-layer tensor inventory of a Bienenelfe-1 checkpoint.
pub fn validate(g: &Gguf) -> Result<()> {
    lm_loader::validate_bienenelfe(g)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Small f32 helpers mirroring the ggml CPU kernels
// ---------------------------------------------------------------------------

/// RMSNorm scale, summing squares in f64 like ggml's `ggml_compute_forward_rms_norm_f32`
/// (`ggml_float` is double).
fn rms_scale(x: &[f32], eps: f32) -> f32 {
    let mut sum = 0.0f64;
    for &v in x {
        sum += (v * v) as f64;
    }
    let mean = (sum / x.len() as f64) as f32;
    1.0 / (mean + eps).sqrt()
}

/// Unweighted RMSNorm output (the `norm` nodes in the llama.cpp graph).
fn rms_norm_unweighted(x: &[f32], eps: f32) -> Vec<f32> {
    let scale = rms_scale(x, eps);
    x.iter().map(|&v| v * scale).collect()
}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Softmax with max subtraction, as `ggml_soft_max` computes it.
fn softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = x.iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    exps.iter().map(|&e| e / sum).collect()
}

/// `ggml_softplus`: `log(1 + exp(x))`, linear above 20.
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { x.exp().ln_1p() }
}

/// ggml's `GGML_ROPE_TYPE_NEOX`: rotate half-split pairs `(j, j + n_dims/2)`
/// by `pos * freq_base^(-2j/n_dims)`.
fn rope(x: &mut [f32], pos: usize, n_dims: usize, freq_base: f32) {
    let theta_scale = freq_base.powf(-2.0 / n_dims as f32);
    let half = n_dims / 2;
    let mut theta = pos as f32;
    for j in 0..half {
        let (sin, cos) = theta.sin_cos();
        let x0 = x[j];
        let x1 = x[j + half];
        x[j] = x0 * cos - x1 * sin;
        x[j + half] = x0 * sin + x1 * cos;
        theta *= theta_scale;
    }
}

/// f32 dot accumulated in f64: the reference's integer dot is exact, so this
/// removes most of the difference a sequential f32 sum would introduce.
#[inline]
fn dot_f64(w: &[f32], x: &[f32]) -> f32 {
    w.iter()
        .zip(x)
        .map(|(a, b)| (*a as f64) * (*b as f64))
        .sum::<f64>() as f32
}

/// `ggml_vec_dot_f16` on aarch64 without FP16 vector arithmetic: four f32x4
/// accumulators over f16 inputs, 16 elements per step, pairwise reduction, then
/// the horizontal sum. `x`/`y` are f16 bit patterns.
fn dot_f16_ggml(x: &[u16], y: &[u16]) -> f32 {
    debug_assert_eq!(x.len(), y.len());
    let n = x.len();
    let mut sum = [[0.0f32; 4]; 4];
    let np = n & !15;
    for i in (0..np).step_by(16) {
        for (j, acc) in sum.iter_mut().enumerate() {
            for (l, a) in acc.iter_mut().enumerate() {
                let idx = i + j * 4 + l;
                *a = half::f16::from_bits(x[idx])
                    .to_f32()
                    .mul_add(half::f16::from_bits(y[idx]).to_f32(), *a);
            }
        }
    }
    for offset in [2usize, 1] {
        let (head, tail) = sum.split_at_mut(offset);
        for (a, b) in head.iter_mut().zip(tail) {
            for (l, v) in a.iter_mut().enumerate() {
                *v += b[l];
            }
        }
    }
    let v = sum[0];
    let mut head = ((v[0] + v[1]) + (v[2] + v[3])) as f64;
    for i in np..n {
        head +=
            half::f16::from_bits(x[i]).to_f32() as f64 * half::f16::from_bits(y[i]).to_f32() as f64;
    }
    head as f32
}

/// Matrix-vector product over a flat F32 weight matrix (row-major, `rows` rows).
fn matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(w.len(), rows * cols);
    let raw: &[u8] = bytemuck::cast_slice(w);
    dispatch_specs(&[MatSpec {
        ty: GgmlType::F32,
        raw,
        rows,
        cols,
        x,
    }])
    .expect("validated matrix")
    .pop()
    .expect("one output")
}

/// Q8_K activation as the `QuantX` the native dot kernels consume: i8 quants
/// from ggml's `quantize_row_q8_K_ref` (signed-max scale), the superblock scale
/// repeated for each 32-element block, and per-block sums of the dequantized
/// activations (what the K-quant min correction multiplies).
fn quant_x_q8_k(x: &[f32]) -> QuantX {
    let nb = x.len() / 32;
    let mut q = QuantX::new();
    q.qs = vec![0i8; x.len()];
    q.d = vec![0.0f32; nb];
    q.bsum = vec![0.0f32; nb];
    for (bi, xb) in x.as_chunks::<256>().0.iter().enumerate() {
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        let iscale = if amax == 0.0 { 0.0 } else { -127.0 / max };
        let d = if iscale == 0.0 { 0.0 } else { 1.0 / iscale };
        for (j, &v) in xb.iter().enumerate() {
            q.qs[bi * 256 + j] = (iscale * v).round().min(127.0) as i8;
        }
        for s in 0..8 {
            q.d[bi * 8 + s] = d;
            q.bsum[bi * 8 + s] = d * block_sum_i8(&q.qs[bi * 256 + s * 32..][..32]);
        }
    }
    q
}

/// Sequential f32 sum of an i8 block (the order the kernels' reference uses).
fn block_sum_i8(qs: &[i8]) -> f32 {
    qs.iter().fold(0.0f32, |acc, &v| acc + v as f32)
}

/// Q8_0 activation as `QuantX`, matching `quantize_row_q8_0_ref`: quants from
/// the unrounded scale, the stored scale rounded through f16.
fn quant_x_q8_0(x: &[f32]) -> QuantX {
    let mut q = QuantX::from_f32(x);
    for d in &mut q.d {
        *d = half::f16::from_f32(*d).to_f32();
    }
    q
}

/// Activation quantization matching llama.cpp's CPU `mul_mat` for weights of
/// type `ty`: Q8_K for 256-element superblock formats, Q8_0 for 32-element
/// block formats such as IQ4_NL.
fn quant_x_for(ty: GgmlType, x: &[f32]) -> QuantX {
    if ty.block().0.is_multiple_of(256) {
        quant_x_q8_k(x)
    } else {
        quant_x_q8_0(x)
    }
}

/// Expand a quantized activation back to f32 (`d * q`), for scalar fallbacks.
fn dequantize_quant_x(q: &QuantX) -> Vec<f32> {
    q.qs.iter()
        .enumerate()
        .map(|(i, &v)| v as f32 * q.d[i / 32])
        .collect()
}

/// Whether the native dot kernel for `ty` reproduces the reference arithmetic.
/// IQ2_S's NEON kernel pairs the per-32 scales differently from the reference
/// (l % 2 instead of l / 2), so it falls back to the exact dot.
fn kernel_matches(ty: GgmlType) -> bool {
    ty != GgmlType::Iq2S
}

/// Matrix-vector product over a GGUF weight row slice, using native quantized dots.
fn matvec_gguf(ty: GgmlType, raw: &[u8], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    dispatch_specs(&[MatSpec {
        ty,
        raw,
        rows,
        cols,
        x,
    }])
    .expect("validated matrix")
    .pop()
    .expect("one output")
}

/// Multi-token version of [`matvec_gguf`]: `xs` is `[cols, n]` token-major and
/// the result is `[rows, n]` token-major.
fn matvec_gguf_multi(
    ty: GgmlType,
    raw: &[u8],
    rows: usize,
    cols: usize,
    xs: &[f32],
    n: usize,
) -> Vec<f32> {
    assert_eq!(xs.len(), cols * n);
    matvec_gguf(ty, raw, rows, cols, xs)
}

// ---------------------------------------------------------------------------
// Batched row dispatch
// ---------------------------------------------------------------------------

/// One matrix-vector product in a batched dispatch: `rows` output rows of
/// `cols` weights each, dotted against `x` (`[cols, n]`, token-major).
struct MatSpec<'a> {
    ty: GgmlType,
    raw: &'a [u8],
    rows: usize,
    cols: usize,
    x: &'a [f32],
}

/// How one spec's activations are prepared for its row dots.
enum Act<'a> {
    /// F32 weights, dotted directly against the f32 activations.
    F32(&'a [f32]),
    /// The reference's activation quantization fed to the native integer dots.
    DotQ8 {
        qxs: Vec<QuantX>,
        xqs: Vec<Vec<f32>>,
    },
    /// Exact dequantized dot against the reference's quantized activations.
    Exact { xqs: Vec<Vec<f32>> },
}

struct SpecMeta<'a> {
    rb: usize,
    n: usize,
    act: Act<'a>,
}

/// Prepare one spec's activations exactly as the single-token path did.
fn prepare_act<'a>(ty: GgmlType, raw: &'a [u8], x: &[f32], cols: usize, n: usize) -> Act<'a> {
    if ty == GgmlType::F32 {
        let w: &'a [f32] = bytemuck::cast_slice(raw);
        return Act::F32(w);
    }
    let mode = std::env::var("BIENENELFE_DOT").unwrap_or_default();
    if mode == "q8_32" {
        let qxs: Vec<QuantX> = (0..n)
            .map(|t| QuantX::from_f32(&x[t * cols..(t + 1) * cols]))
            .collect();
        let xqs: Vec<Vec<f32>> = (0..n)
            .map(|t| x[t * cols..(t + 1) * cols].to_vec())
            .collect();
        return Act::DotQ8 { qxs, xqs };
    }
    if mode != "exact" && kernel_matches(ty) {
        let qxs: Vec<QuantX> = (0..n)
            .map(|t| quant_x_for(ty, &x[t * cols..(t + 1) * cols]))
            .collect();
        let xqs: Vec<Vec<f32>> = qxs.iter().map(dequantize_quant_x).collect();
        return Act::DotQ8 { qxs, xqs };
    }
    // Exact dequantized dot against the reference's quantized activations.
    Act::Exact {
        xqs: (0..n)
            .map(|t| dequantize_quant_x(&quant_x_for(ty, &x[t * cols..(t + 1) * cols])))
            .collect(),
    }
}

/// Run a batch of matrix-vector products in one pool dispatch.
///
/// Every row of every spec is an independent dot product, so batching changes
/// only who computes a row, never how: each row is still dotted exactly as a
/// single-spec dispatch did.
fn dispatch_specs(specs: &[MatSpec<'_>]) -> Result<Vec<Vec<f32>>> {
    ensure!(!specs.is_empty(), "empty matvec batch");
    let mut meta = Vec::with_capacity(specs.len());
    let mut max_cols = 0usize;
    let mut max_n = 0usize;
    for s in specs {
        ensure!(
            s.cols > 0 && s.x.len().is_multiple_of(s.cols),
            "input {} is not a multiple of {}",
            s.x.len(),
            s.cols
        );
        let n = s.x.len() / s.cols;
        let rb = s.ty.row_bytes(s.cols)?;
        ensure!(
            s.raw.len() >= s.rows * rb,
            "{} bytes for {} rows of {} bytes ({:?})",
            s.raw.len(),
            s.rows,
            rb,
            s.ty
        );
        let act = prepare_act(s.ty, s.raw, s.x, s.cols, n);
        meta.push(SpecMeta { rb, n, act });
        max_cols = max_cols.max(s.cols);
        max_n = max_n.max(n);
    }
    // Split every spec into row chunks and hand the most expensive chunks out
    // first, so a thread that draws a heavy chunk starts it early instead of
    // everybody idling behind one straggler. The chunk count follows each
    // spec's share of the total work.
    let total_cost: f64 = specs
        .iter()
        .enumerate()
        .map(|(si, s)| (s.rows * s.cols * meta[si].n) as f64)
        .sum();
    let mut units: Vec<(usize, usize, usize)> = Vec::new();
    for (si, s) in specs.iter().enumerate() {
        let cost = (s.rows * s.cols * meta[si].n) as f64;
        let target = 128.0 * cost / total_cost.max(1.0);
        let u = (target.round() as usize).clamp(1, s.rows);
        let chunk = s.rows.div_ceil(u).max(1);
        let mut r = 0;
        while r < s.rows {
            let e = (r + chunk).min(s.rows);
            units.push((si, r, e));
            r = e;
        }
    }
    if max_n > 1 {
        // Unequal per-row cost only exists once a spec carries several
        // activation columns; a decode dispatch is small enough that sorting
        // costs more than the straggler it removes.
        let cost = |&(si, a, b): &(usize, usize, usize)| {
            std::cmp::Reverse((b - a) * specs[si].cols * meta[si].n)
        };
        units.sort_by_key(cost);
    }
    let mut outs: Vec<Vec<f32>> = specs
        .iter()
        .enumerate()
        .map(|(si, s)| vec![0.0f32; s.rows * meta[si].n])
        .collect();
    let ptrs: Vec<*mut f32> = outs.iter_mut().map(|v| v.as_mut_ptr()).collect();
    let job = rowpool::RowJob {
        specs,
        meta: &meta,
        units: &units,
        outs: &ptrs,
        max_cols,
        max_n,
    };
    rowpool::run(&job);
    Ok(outs)
}

/// A persistent row-worker pool.
///
/// Every dispatch used to go through rayon's fork-join and crossbeam-epoch
/// reclamation; with hundreds of dispatches per token that bookkeeping was a
/// large slice of the profile. The workers here stay alive across dispatches:
/// the caller publishes one job, bumps a generation counter, and everybody
/// (caller included) pulls row batches from a shared atomic cursor.
mod rowpool {
    use std::any::Any;
    use std::cell::RefCell;
    use std::panic::{self, AssertUnwindSafe};
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};
    use std::thread::{self, JoinHandle};

    use super::{Act, MatSpec, SpecMeta, dot_f64};

    /// Never exceed this many threads, however many CPUs the host reports.
    const MAX_THREADS: usize = 32;

    pub(super) struct RowJob<'a> {
        pub specs: &'a [MatSpec<'a>],
        pub meta: &'a [SpecMeta<'a>],
        /// `(spec, row_start, row_end)` work units, most expensive first.
        pub units: &'a [(usize, usize, usize)],
        /// One token-major output buffer per spec.
        pub outs: &'a [*mut f32],
        pub max_cols: usize,
        pub max_n: usize,
    }

    // Rows write disjoint elements of the per-spec token-major buffers, so no
    // two workers ever touch the same element even though they share pointers.
    unsafe impl Sync for RowJob<'_> {}
    unsafe impl Send for RowJob<'_> {}

    impl RowJob<'_> {
        /// Rows `start..end` all belong to spec `si`: the activation match and
        /// the per-spec constants are hoisted out of the row loop.
        #[inline]
        fn segment(&self, si: usize, start: usize, end: usize, w: &mut [f32]) {
            let s = &self.specs[si];
            let m = &self.meta[si];
            let stride = s.rows;
            let base = self.outs[si];
            // The buffer is token-major `[rows, n]`: row r of token ti lives at
            // `ti * stride + r`. Writes go through the raw base pointer so the
            // per-row ranges never form overlapping `&mut` slices; each element
            // is written by exactly one row.
            match &m.act {
                Act::F32(wt) => {
                    for row in start..end {
                        let wr = &wt[row * s.cols..(row + 1) * s.cols];
                        for ti in 0..m.n {
                            let v = dot_f64(wr, &s.x[ti * s.cols..(ti + 1) * s.cols]);
                            unsafe { *base.add(ti * stride + row) = v };
                        }
                    }
                }
                Act::DotQ8 { qxs, xqs } => {
                    for row in start..end {
                        let row_raw = &s.raw[row * m.rb..(row + 1) * m.rb];
                        for ti in 0..m.n {
                            let v = crate::cpu_moe::dot_q8(s.ty, row_raw, &qxs[ti], &xqs[ti]);
                            unsafe { *base.add(ti * stride + row) = v };
                        }
                    }
                }
                Act::Exact { xqs } => {
                    for row in start..end {
                        crate::quant::dequant(
                            s.ty,
                            &s.raw[row * m.rb..(row + 1) * m.rb],
                            &mut w[..s.cols],
                        )
                        .expect("validated matrix row");
                        for (ti, xq) in xqs.iter().enumerate() {
                            let v = dot_f64(&w[..s.cols], xq);
                            unsafe { *base.add(ti * stride + row) = v };
                        }
                    }
                }
            }
        }

        fn run(&self, w: &mut Vec<f32>, next: &AtomicUsize) {
            let need = self.max_cols.max(self.max_n * 9);
            if w.len() < need {
                w.resize(need, 0.0);
            }
            loop {
                let u = next.fetch_add(1, Ordering::Relaxed);
                if u >= self.units.len() {
                    break;
                }
                let (si, start, end) = self.units[u];
                self.segment(si, start, end, w);
            }
        }
    }

    /// Keep each hot atomic on its own cache line: the caller polls `done`
    /// while every worker hammers `next_row`, and sharing a line turns those
    /// loads into a coherence storm.
    #[repr(align(64))]
    struct Padded<T>(T);

    impl<T> std::ops::Deref for Padded<T> {
        type Target = T;
        fn deref(&self) -> &T {
            &self.0
        }
    }

    struct Inner {
        generation: Padded<AtomicU64>,
        next_row: Padded<AtomicUsize>,
        done: Padded<AtomicUsize>,
        /// `*const RowJob` as a usize; valid until `done` reaches `workers`.
        job: Padded<AtomicUsize>,
        /// Thread waiting for the current dispatch, tagged with its generation
        /// so a straggler from the previous dispatch cannot consume it.
        caller: Mutex<Option<(u64, thread::Thread)>>,
        panic: Mutex<Option<Box<dyn Any + Send>>>,
        workers: usize,
    }

    struct Pool {
        inner: Arc<Inner>,
        handles: Vec<JoinHandle<()>>,
    }

    fn thread_count() -> usize {
        std::env::var("BURN_CPU_THREADS")
            .ok()
            .and_then(|s| s.parse().ok())
            .or_else(|| {
                std::env::var("RAYON_NUM_THREADS")
                    .ok()
                    .and_then(|s| s.parse().ok())
            })
            .or_else(|| thread::available_parallelism().ok().map(|n| n.get()))
            .unwrap_or(8)
            .clamp(1, MAX_THREADS)
    }

    static POOL: OnceLock<Pool> = OnceLock::new();
    /// Serializes dispatches: there is one published job at a time.
    static GATE: Mutex<()> = Mutex::new(());

    thread_local! {
        static CALLER_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    }

    struct DoneGuard<'a> {
        inner: &'a Inner,
        generation: u64,
    }
    impl Drop for DoneGuard<'_> {
        fn drop(&mut self) {
            if self.inner.done.fetch_add(1, Ordering::Release) + 1 != self.inner.workers {
                return;
            }
            let mut slot = self.inner.caller.lock().unwrap();
            if slot.as_ref().is_some_and(|(g, _)| *g == self.generation) {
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
            let inner = Arc::new(Inner {
                generation: Padded(AtomicU64::new(0)),
                next_row: Padded(AtomicUsize::new(0)),
                done: Padded(AtomicUsize::new(0)),
                job: Padded(AtomicUsize::new(0)),
                caller: Mutex::new(None),
                panic: Mutex::new(None),
                workers,
            });
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                let inner = Arc::clone(&inner);
                handles.push(
                    thread::Builder::new()
                        .name("bienenelfe-row".into())
                        .spawn(move || worker(inner))
                        .expect("spawn row worker"),
                );
            }
            Pool { inner, handles }
        }

        fn run(&self, job: &RowJob<'_>) {
            let _gate = GATE.lock().unwrap();
            let inner = &*self.inner;
            inner.next_row.store(0, Ordering::Relaxed);
            inner.done.store(0, Ordering::Relaxed);
            inner
                .job
                .store(std::ptr::from_ref(job) as usize, Ordering::Release);
            let generation = inner.generation.load(Ordering::Relaxed) + 1;
            *inner.caller.lock().unwrap() = Some((generation, thread::current()));
            inner.generation.fetch_add(1, Ordering::Release);
            for h in &self.handles {
                h.thread().unpark();
            }
            let result = CALLER_SCRATCH.with(|s| {
                let mut w = s.borrow_mut();
                panic::catch_unwind(AssertUnwindSafe(|| {
                    job.run(&mut w, &inner.next_row)
                }))
            });
            let mut spins = 0u32;
            while inner.done.load(Ordering::Acquire) < inner.workers {
                if spins < 1024 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::park();
                    spins = 0;
                }
            }
            // Every worker has stopped touching `job`, so it may be dropped.
            std::hint::black_box(job);
            let worker_panic = inner.panic.lock().unwrap().take();
            if let Some(p) = worker_panic {
                panic::resume_unwind(p);
            }
            if let Err(p) = result {
                panic::resume_unwind(p);
            }
        }
    }

    fn worker(inner: Arc<Inner>) {
        let mut w: Vec<f32> = Vec::new();
        let mut seen = 0u64;
        loop {
            let mut spins = 0u32;
            loop {
                let g = inner.generation.load(Ordering::Acquire);
                if g != seen {
                    seen = g;
                    break;
                }
                if spins < 64 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    thread::park();
                    spins = 0;
                }
            }
            let job = unsafe { &*(inner.job.load(Ordering::Acquire) as *const RowJob<'_>) };
            let guard = DoneGuard {
                inner: &inner,
                generation: seen,
            };
            let res = panic::catch_unwind(AssertUnwindSafe(|| job.run(&mut w, &inner.next_row)));
            if let Err(p) = res
                && let Ok(mut slot) = inner.panic.lock()
            {
                slot.get_or_insert(p);
            }
            drop(guard);
        }
    }

    pub(super) fn run(job: &RowJob<'_>) {
        POOL.get_or_init(|| Pool::new(thread_count())).run(job);
    }
}

// ---------------------------------------------------------------------------
// Trace
// ---------------------------------------------------------------------------

/// Named intermediate tensors, in the flat ggml layout (`[ne0, ne1, ...]`,
/// `ne0` fastest). Duplicate names get a `#2`, `#3`, ... suffix like the
/// llama.cpp eval trace, and a disabled trace records nothing.
#[derive(Default)]
pub struct Trace {
    enabled: bool,
    counts: HashMap<String, usize>,
    entries: Vec<(String, Vec<f32>)>,
}

impl Trace {
    /// A trace that keeps every recorded tensor.
    pub fn enabled() -> Self {
        Self {
            enabled: true,
            ..Self::default()
        }
    }

    fn rec(&mut self, name: &str, data: &[f32]) {
        if !self.enabled {
            return;
        }
        let count = self.counts.entry(name.to_owned()).or_insert(0);
        *count += 1;
        let key = if *count == 1 {
            name.to_owned()
        } else {
            format!("{name}#{count}")
        };
        self.entries.push((key, data.to_vec()));
    }

    /// Recorded `(name, flat tensor)` pairs in insertion order.
    pub fn entries(&self) -> impl Iterator<Item = (&str, &[f32])> {
        self.entries.iter().map(|(k, v)| (k.as_str(), v.as_slice()))
    }
}

// ---------------------------------------------------------------------------
// Model, state and forward pass
// ---------------------------------------------------------------------------

struct KvSlot {
    /// F16 bit patterns: the reference keeps its KV cache in F16.
    keys: VecDeque<Vec<u16>>,
    values: VecDeque<Vec<u16>>,
}

/// Per-sequence state: one KV cache per layer plus the next position.
pub struct State {
    kv: Vec<KvSlot>,
    pos: usize,
}

impl State {
    pub fn new(cfg: &Config) -> Self {
        Self {
            kv: (0..cfg.n_layers)
                .map(|_| KvSlot {
                    keys: VecDeque::new(),
                    values: VecDeque::new(),
                })
                .collect(),
            pos: 0,
        }
    }

    /// Number of tokens processed so far.
    pub fn pos(&self) -> usize {
        self.pos
    }

    /// Drop the KV cache and restart from position 0.
    pub fn reset(&mut self) {
        for slot in &mut self.kv {
            slot.keys.clear();
            slot.values.clear();
        }
        self.pos = 0;
    }
}

pub struct Model<'a> {
    g: &'a Gguf,
    cfg: Config,
}

impl<'a> Model<'a> {
    pub fn new(g: &'a Gguf) -> Result<Self> {
        validate(g)?;
        Ok(Self {
            g,
            cfg: Config::from_gguf(g)?,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    fn tensor(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let t = self.g.tensor(name)?;
        Ok((t, self.g.bytes(t)))
    }

    /// 1-D F32 tensor (RMSNorm weights, router bias).
    fn f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let (t, raw) = self.tensor(name)?;
        ensure!(
            t.ty == GgmlType::F32,
            "{name}: expected F32, got {:?}",
            t.ty
        );
        Ok(bytemuck::cast_slice(raw).to_vec())
    }

    /// Token embedding row.
    fn embedding(&self, token: u32) -> Result<Vec<f32>> {
        let (t, raw) = self.tensor("token_embd.weight")?;
        let cols = t.dims[0] as usize;
        let rb = t.ty.row_bytes(cols)?;
        let mut out = vec![0.0f32; cols];
        crate::quant::dequant(
            t.ty,
            &raw[token as usize * rb..(token as usize + 1) * rb],
            &mut out,
        )?;
        Ok(out)
    }

    /// Matrix-vector product for `n` tokens: `xs` is `[cols, n]` and the result
    /// is `[rows, n]`, both token-major (`ggml` layout).
    fn mat(&self, name: &str, xs: &[f32], n: usize) -> Result<Vec<f32>> {
        let (t, raw) = self.tensor(name)?;
        ensure!(
            t.dims.len() == 2,
            "{name}: expected a 2-D weight matrix, got {} dims",
            t.dims.len()
        );
        // ggml weights are stored [input, output]; mul_mat reads rows of dims[0] inputs.
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        ensure!(
            xs.len() == cols * n,
            "{name}: {} activations for {n} tokens of {cols}",
            xs.len()
        );
        let rb = t.ty.row_bytes(cols)?;
        ensure!(
            raw.len() >= rows * rb,
            "{name}: {} bytes for {rows} rows of {rb} bytes ({:?})",
            raw.len(),
            t.ty
        );
        Ok(matvec_gguf_multi(t.ty, raw, rows, cols, xs, n))
    }

    fn mat1(&self, name: &str, x: &[f32]) -> Result<Vec<f32>> {
        self.mat(name, x, 1)
    }

    /// One expert's slice of a 3-D `[rows, cols, experts]` tensor.
    fn expert(&self, name: &str, e: usize) -> Result<(GgmlType, &[u8], usize, usize)> {
        let (t, raw) = self.tensor(name)?;
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        let rb = t.ty.row_bytes(cols)?;
        ensure!(
            raw.len() >= (e + 1) * rows * rb,
            "{name}: expert {e} out of bounds ({} bytes, need {})",
            raw.len(),
            (e + 1) * rows * rb
        );
        Ok((t.ty, &raw[e * rows * rb..(e + 1) * rows * rb], rows, cols))
    }

    fn expert_mat(&self, name: &str, e: usize, x: &[f32]) -> Result<Vec<f32>> {
        let (ty, raw, rows, cols) = self.expert(name, e)?;
        Ok(matvec_gguf(ty, raw, rows, cols, x))
    }

    /// One transformer block over `n` tokens (`x` is `[hidden, n]` token-major).
    fn layer(
        &self,
        st: &mut State,
        il: usize,
        x: &[f32],
        n: usize,
        trace: &mut Trace,
    ) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let b = format!("blk.{il}.");
        let hidden = cfg.hidden;
        let n_heads = cfg.n_heads;
        let n_kv = cfg.n_kv_heads;
        let hd = cfg.head_dim;
        let vd = cfg.value_dim;
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();
        let v_dim = cfg.v_dim();
        let swa = cfg.is_swa(il);
        let eps = cfg.eps;
        let p0 = st.pos;

        // --- attention pre-norm -------------------------------------------------
        let an = self.f32_vec(&format!("{b}attn_norm.weight"))?;
        let mut norm_all = vec![0.0f32; hidden * n];
        let mut attn_norm = vec![0.0f32; hidden * n];
        for t in 0..n {
            let off = t * hidden;
            let r = rms_norm_unweighted(&x[off..off + hidden], eps);
            norm_all[off..off + hidden].copy_from_slice(&r);
            for i in 0..hidden {
                attn_norm[off + i] = r[i] * an[i];
            }
        }
        trace.rec(&format!("norm-{il}"), &norm_all);
        trace.rec(&format!("attn_norm-{il}"), &attn_norm);

        // --- QKV projections ----------------------------------------------------
        let q = self.mat(&format!("{b}attn_q.weight"), &attn_norm, n)?;
        let k = self.mat(&format!("{b}attn_k.weight"), &attn_norm, n)?;
        let v = self.mat(&format!("{b}attn_v.weight"), &attn_norm, n)?;
        // Projection and the [head_dim, heads, tokens] reshape share their data.
        trace.rec(&format!("Qcur-{il}"), &q);
        trace.rec(&format!("Qcur-{il}"), &q);
        trace.rec(&format!("Kcur-{il}"), &k);
        trace.rec(&format!("Kcur-{il}"), &k);
        trace.rec(&format!("Vcur-{il}"), &v);
        trace.rec(&format!("Vcur-{il}"), &v);

        // --- per-head QK RMS norms ----------------------------------------------
        let qw = self.f32_vec(&format!("{b}attn_q_norm.weight"))?;
        let kw = self.f32_vec(&format!("{b}attn_k_norm.weight"))?;
        let mut q_norm = vec![0.0f32; q_dim * n];
        let mut qn = vec![0.0f32; q_dim * n];
        let mut k_norm = vec![0.0f32; kv_dim * n];
        let mut kn = vec![0.0f32; kv_dim * n];
        for t in 0..n {
            for h in 0..n_heads {
                let off = t * q_dim + h * hd;
                let r = rms_norm_unweighted(&q[off..off + hd], eps);
                q_norm[off..off + hd].copy_from_slice(&r);
                for d in 0..hd {
                    qn[off + d] = r[d] * qw[d];
                }
            }
            for h in 0..n_kv {
                let off = t * kv_dim + h * hd;
                let r = rms_norm_unweighted(&k[off..off + hd], eps);
                k_norm[off..off + hd].copy_from_slice(&r);
                for d in 0..hd {
                    kn[off + d] = r[d] * kw[d];
                }
            }
        }
        trace.rec(&format!("norm-{il}"), &q_norm);
        trace.rec(&format!("norm-{il}"), &k_norm);

        // --- RoPE on sliding-window layers only (global layers are NoPE) --------
        if swa {
            trace.rec(&format!("Qcur_normed-{il}"), &qn);
            trace.rec(&format!("Kcur_normed-{il}"), &kn);
        }
        let mut qr = qn.clone();
        let mut kr = kn.clone();
        if swa {
            for t in 0..n {
                for h in 0..n_heads {
                    rope(
                        &mut qr[t * q_dim + h * hd..t * q_dim + (h + 1) * hd],
                        p0 + t,
                        cfg.rope_dim,
                        cfg.rope_theta,
                    );
                }
                for h in 0..n_kv {
                    rope(
                        &mut kr[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd],
                        p0 + t,
                        cfg.rope_dim,
                        cfg.rope_theta,
                    );
                }
            }
        }
        // For NoPE layers the weighted norm tensor itself is named Qcur_rope.
        trace.rec(&format!("Qcur_rope-{il}"), &qr);
        trace.rec(&format!("Kcur_rope-{il}"), &kr);

        // --- KV cache -----------------------------------------------------------
        // llama.cpp keeps K/V in an F16 cache by default; store the f16 bit
        // patterns so the attention dot sees exactly the reference's values.
        let window = cfg.sliding_window;
        let slot = &mut st.kv[il];
        for t in 0..n {
            slot.keys.push_back(
                kr[t * kv_dim..(t + 1) * kv_dim]
                    .iter()
                    .map(|&x| half::f16::from_f32(x).to_bits())
                    .collect(),
            );
            slot.values.push_back(
                v[t * v_dim..(t + 1) * v_dim]
                    .iter()
                    .map(|&x| half::f16::from_f32(x).to_bits())
                    .collect(),
            );
        }
        let base_abs = (p0 + n) - slot.keys.len();
        // Attention for this batch sees the whole cache; trim the sliding window
        // only afterwards so early tokens in the batch still see their window.
        let kqv = {
            let slot = &*slot;
            let mut out = vec![0.0f32; q_dim * n];
            let scale = 1.0 / (hd as f32).sqrt();
            let group = n_heads / n_kv;
            for t in 0..n {
                let pos = p0 + t;
                let start = if swa {
                    (pos + 1).saturating_sub(window)
                } else {
                    0
                };
                for h in 0..n_heads {
                    let kh = h / group;
                    // Flash attention converts Q to the K cache type (F16).
                    let qh: Vec<u16> = qr[t * q_dim + h * hd..t * q_dim + (h + 1) * hd]
                        .iter()
                        .map(|&x| half::f16::from_f32(x).to_bits())
                        .collect();
                    // Online softmax exactly as ggml's CPU flash attention.
                    let mut m = f32::NEG_INFINITY;
                    let mut ssum = 0.0f32;
                    let mut vkq = vec![0.0f32; vd];
                    for j in start..=pos {
                        let rel = j - base_abs;
                        let key = &slot.keys[rel];
                        let s = dot_f16_ggml(&qh, &key[kh * hd..(kh + 1) * hd]) * scale;
                        let mold = m;
                        let (ms, vs) = if s > m {
                            m = s;
                            ((mold - m).exp(), 1.0f32)
                        } else {
                            (1.0f32, (s - m).exp())
                        };
                        if s > mold {
                            for value in &mut vkq {
                                *value *= ms;
                            }
                        }
                        let vv = &slot.values[rel][kh * vd..(kh + 1) * vd];
                        for (o, &vbits) in vkq.iter_mut().zip(vv) {
                            *o = half::f16::from_bits(vbits).to_f32().mul_add(vs, *o);
                        }
                        ssum = ssum * ms + vs;
                    }
                    let inv = if ssum == 0.0 { 0.0 } else { 1.0 / ssum };
                    for value in &mut vkq {
                        *value *= inv;
                    }
                    out[t * q_dim + h * vd..t * q_dim + (h + 1) * vd].copy_from_slice(&vkq);
                }
            }
            out
        };
        if swa {
            while slot.keys.len() > window {
                slot.keys.pop_front();
                slot.values.pop_front();
            }
        }
        trace.rec(&format!("kqv_out-{il}"), &kqv);

        let attn_out = self.mat(&format!("{b}attn_output.weight"), &kqv, n)?;
        trace.rec(&format!("attn_out-{il}"), &attn_out);

        // --- attention post-norm and residual -----------------------------------
        let apn = self.f32_vec(&format!("{b}post_attention_norm.weight"))?;
        let mut norm_all = vec![0.0f32; hidden * n];
        let mut attn_post = vec![0.0f32; hidden * n];
        for t in 0..n {
            let off = t * hidden;
            let r = rms_norm_unweighted(&attn_out[off..off + hidden], eps);
            norm_all[off..off + hidden].copy_from_slice(&r);
            for i in 0..hidden {
                attn_post[off + i] = r[i] * apn[i];
            }
        }
        trace.rec(&format!("norm-{il}"), &norm_all);
        trace.rec(&format!("attn_post_norm-{il}"), &attn_post);

        // The last layer only keeps the output rows (llama.cpp `inp_out_ids`).
        let keep = if il == cfg.n_layers - 1 && n > 1 {
            1
        } else {
            n
        };
        let src0 = n - keep;
        let mut ffn_inp = vec![0.0f32; hidden * keep];
        for t in 0..keep {
            let src = (src0 + t) * hidden;
            for i in 0..hidden {
                ffn_inp[t * hidden + i] = x[src + i] + attn_post[src + i];
            }
        }
        trace.rec(&format!("ffn_inp-{il}"), &ffn_inp);

        // --- MoE pre-norm -------------------------------------------------------
        let ffn_w = self.f32_vec(&format!("{b}ffn_norm.weight"))?;
        let mut norm_all = vec![0.0f32; hidden * keep];
        let mut ffn_norm = vec![0.0f32; hidden * keep];
        for t in 0..keep {
            let off = t * hidden;
            let r = rms_norm_unweighted(&ffn_inp[off..off + hidden], eps);
            norm_all[off..off + hidden].copy_from_slice(&r);
            for i in 0..hidden {
                ffn_norm[off + i] = r[i] * ffn_w[i];
            }
        }
        trace.rec(&format!("norm-{il}"), &norm_all);
        trace.rec(&format!("ffn_norm-{il}"), &ffn_norm);

        // --- routed MoE + shared expert -----------------------------------------
        let moe_out = self.moe(&b, &ffn_norm, keep, il, trace)?;
        let mut cur = moe_out;

        // --- FFN post-norm and residual ----------------------------------------
        let pfn = self.f32_vec(&format!("{b}post_ffw_norm.weight"))?;
        let mut norm_all = vec![0.0f32; hidden * keep];
        for t in 0..keep {
            let off = t * hidden;
            let r = rms_norm_unweighted(&cur[off..off + hidden], eps);
            norm_all[off..off + hidden].copy_from_slice(&r);
            for i in 0..hidden {
                cur[off + i] = r[i] * pfn[i];
            }
        }
        trace.rec(&format!("norm-{il}"), &norm_all);
        for t in 0..keep {
            let off = t * hidden;
            for i in 0..hidden {
                cur[off + i] += ffn_inp[off + i];
            }
        }
        trace.rec(&format!("l_out-{il}"), &cur);
        Ok(cur)
    }

    /// Routed MoE (sigmoid router, top-k with a selection bias, no weight
    /// renormalization) plus the always-on shared expert, from llama.cpp
    /// `build_moe_ffn` / `build_ffn`.
    fn moe(&self, b: &str, x: &[f32], n: usize, il: usize, trace: &mut Trace) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let hidden = cfg.hidden;
        let k = cfg.n_expert_used;
        let ne = cfg.n_experts;
        let ff = cfg.expert_ff;
        let sff = cfg.shared_expert_ff;

        let router = self.f32_vec(&format!("{b}ffn_gate_inp.weight"))?;
        let bias = self.f32_vec(&format!("{b}exp_probs_b.bias"))?;

        let mut logits_all = vec![0.0f32; ne * n];
        let mut probs_all = vec![0.0f32; ne * n];
        let mut biased_all = vec![0.0f32; ne * n];
        let mut topk_all = vec![0.0f32; k * n];
        let mut weights_all = vec![0.0f32; k * n];
        let mut gate_all = vec![0.0f32; ff * k * n];
        let mut up_all = vec![0.0f32; ff * k * n];
        let mut swiglu_all = vec![0.0f32; ff * k * n];
        let mut down_all = vec![0.0f32; hidden * k * n];
        let mut weighted_all = vec![0.0f32; hidden * k * n];
        let mut moe_out = vec![0.0f32; hidden * n];
        let mut sgate_all = vec![0.0f32; sff * n];
        let mut sup_all = vec![0.0f32; sff * n];
        let mut sswiglu_all = vec![0.0f32; sff * n];
        let mut shexp_out = vec![0.0f32; hidden * n];

        for t in 0..n {
            let h = &x[t * hidden..(t + 1) * hidden];
            let logits = matvec_f32(&router, ne, hidden, h);
            let probs: Vec<f32> = match cfg.expert_gating {
                lm_loader::ExpertGating::Sigmoid => logits.iter().map(|&l| sigmoid(l)).collect(),
                lm_loader::ExpertGating::Softmax => softmax(&logits),
                lm_loader::ExpertGating::SoftmaxWeight => logits.clone(),
                lm_loader::ExpertGating::SqrtSoftplus => {
                    logits.iter().map(|&l| softplus(l).sqrt()).collect()
                }
            };
            let biased: Vec<f32> = logits.iter().zip(&bias).map(|(&l, &b)| l + b).collect();

            let mut order: Vec<usize> = (0..ne).collect();
            order.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]));
            let selected = &order[..k];

            let mut weights: Vec<f32> = selected.iter().map(|&e| probs[e]).collect();
            if cfg.expert_gating == lm_loader::ExpertGating::SoftmaxWeight {
                weights = softmax(&weights);
            }
            if cfg.expert_weights_norm {
                // llama.cpp clamps the sum to the smallest f16 before dividing.
                let sum: f32 = weights
                    .iter()
                    .sum::<f32>()
                    .max(half::f16::MIN_POSITIVE.to_f32());
                for w in &mut weights {
                    *w /= sum;
                }
            }

            for (kk, &e) in selected.iter().enumerate() {
                let gate = self.expert_mat(&format!("{b}ffn_gate_exps.weight"), e, h)?;
                let up = self.expert_mat(&format!("{b}ffn_up_exps.weight"), e, h)?;
                let act: Vec<f32> = gate.iter().zip(&up).map(|(&g, &u)| silu(g) * u).collect();
                let down = self.expert_mat(&format!("{b}ffn_down_exps.weight"), e, &act)?;
                let w = weights[kk];
                let base = t * k + kk;
                gate_all[base * ff..(base + 1) * ff].copy_from_slice(&gate);
                up_all[base * ff..(base + 1) * ff].copy_from_slice(&up);
                swiglu_all[base * ff..(base + 1) * ff].copy_from_slice(&act);
                down_all[base * hidden..(base + 1) * hidden].copy_from_slice(&down);
                for i in 0..hidden {
                    let wd = w * down[i];
                    weighted_all[base * hidden + i] = wd;
                    moe_out[t * hidden + i] += wd;
                }
                topk_all[t * k + kk] = e as f32;
                weights_all[t * k + kk] = w;
            }

            logits_all[t * ne..(t + 1) * ne].copy_from_slice(&logits);
            probs_all[t * ne..(t + 1) * ne].copy_from_slice(&probs);
            biased_all[t * ne..(t + 1) * ne].copy_from_slice(&biased);

            // Shared expert: silu(gate) * up, then down.
            let sgate = self.mat1(&format!("{b}ffn_gate_shexp.weight"), h)?;
            let sup = self.mat1(&format!("{b}ffn_up_shexp.weight"), h)?;
            let sact: Vec<f32> = sgate.iter().zip(&sup).map(|(&g, &u)| silu(g) * u).collect();
            let sout = self.mat1(&format!("{b}ffn_down_shexp.weight"), &sact)?;
            sgate_all[t * sff..(t + 1) * sff].copy_from_slice(&sgate);
            sup_all[t * sff..(t + 1) * sff].copy_from_slice(&sup);
            sswiglu_all[t * sff..(t + 1) * sff].copy_from_slice(&sact);
            shexp_out[t * hidden..(t + 1) * hidden].copy_from_slice(&sout);
        }

        trace.rec(&format!("ffn_moe_logits-{il}"), &logits_all);
        trace.rec(&format!("ffn_moe_probs-{il}"), &probs_all);
        trace.rec(&format!("ffn_moe_logits_biased-{il}"), &biased_all);
        trace.rec(&format!("ffn_moe_topk-{il}"), &topk_all);
        trace.rec(&format!("ffn_moe_weights-{il}"), &weights_all);
        trace.rec(&format!("ffn_moe_gate-{il}"), &gate_all);
        trace.rec(&format!("ffn_moe_up-{il}"), &up_all);
        trace.rec(&format!("ffn_moe_swiglu-{il}"), &swiglu_all);
        trace.rec(&format!("ffn_moe_down-{il}"), &down_all);
        trace.rec(&format!("ffn_moe_weighted-{il}"), &weighted_all);
        trace.rec(&format!("ffn_moe_out-{il}"), &moe_out);
        trace.rec(&format!("ffn_gate-{il}"), &sgate_all);
        trace.rec(&format!("ffn_up-{il}"), &sup_all);
        trace.rec(&format!("ffn_swiglu-{il}"), &sswiglu_all);
        trace.rec(&format!("ffn_shexp_out-{il}"), &shexp_out);

        for (c, s) in moe_out.iter_mut().zip(&shexp_out) {
            *c += s;
        }
        Ok(moe_out)
    }

    /// Run `tokens` through the network and return the last token's logits.
    pub fn forward(&self, st: &mut State, tokens: &[u32]) -> Result<Vec<f32>> {
        let mut trace = Trace::default();
        self.forward_traced(st, tokens, &mut trace)
    }

    /// [`Self::forward`] while recording the named intermediate tensors.
    pub fn forward_traced(
        &self,
        st: &mut State,
        tokens: &[u32],
        trace: &mut Trace,
    ) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "forward needs at least one token");
        let cfg = &self.cfg;
        let n = tokens.len();
        let p0 = st.pos;

        let mut x = Vec::with_capacity(cfg.hidden * n);
        for &token in tokens {
            x.extend_from_slice(&self.embedding(token)?);
        }
        trace.rec("embd", &x);

        for il in 0..cfg.n_layers {
            x = self.layer(st, il, &x, n, trace)?;
        }
        st.pos = p0 + n;

        // The last layer kept only the output rows, so `x` is one token wide.
        let on = self.f32_vec("output_norm.weight")?;
        let r = rms_norm_unweighted(&x, cfg.eps);
        trace.rec("norm", &r);
        let normed: Vec<f32> = r.iter().zip(&on).map(|(a, b)| a * b).collect();
        trace.rec("result_norm", &normed);
        let logits = self.mat1("output.weight", &normed)?;
        trace.rec("result_output", &logits);
        Ok(logits)
    }
}

/// Greedy token: the last index of the maximum, matching `max_by(total_cmp)`.
pub fn argmax(x: &[f32]) -> usize {
    crate::vec::backend().argmax(x)
}
