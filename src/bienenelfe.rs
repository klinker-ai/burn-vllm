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
/// Per-position RoPE factors `(sin, cos)` for the first `n_dims/2` pairs, in
/// the exact `theta *= theta_scale` order the per-head loop used to compute them.
fn rope_table(pos: usize, n_dims: usize, freq_base: f32, out: &mut [(f32, f32)]) {
    let theta_scale = freq_base.powf(-2.0 / n_dims as f32);
    let mut theta = pos as f32;
    for e in out {
        *e = theta.sin_cos();
        theta *= theta_scale;
    }
}

/// Apply precomputed RoPE factors to one head.
fn rope_apply(x: &mut [f32], trig: &[(f32, f32)]) {
    let half = trig.len();
    for (j, &(sin, cos)) in trig.iter().enumerate() {
        let x0 = x[j];
        let x1 = x[j + half];
        // ggml's rotate_pairs contracts to one fused multiply-add per output:
        // dst0 = fma(-x1, sin, x0*cos), dst1 = fma(x0, sin, x1*cos).
        x[j] = (-x1).mul_add(sin, x0 * cos);
        x[j + half] = x0.mul_add(sin, x1 * cos);
    }
}

/// f32 dot accumulated in f64: the reference's integer dot is exact, so this
/// removes most of the difference a sequential f32 sum would introduce.
#[inline]
fn dot_f64(w: &[f32], x: &[f32]) -> f32 {
    // The f32 x f32 product is exact in f64 (24+24 <= 53 significand bits),
    // so the fused multiply-add rounds exactly like mul-then-add.
    w.iter()
        .zip(x)
        .fold(0.0f64, |acc, (a, b)| (*a as f64).mul_add(*b as f64, acc)) as f32
}

/// Four independent [`dot_f64`] chains against one activation, interleaved so
/// the f64 add latency of one chain is hidden by the other three. Every chain
/// keeps dot_f64's exact element order, so each result is bit-identical.
#[inline]
fn dot_f64x4(w: [&[f32]; 4], x: &[f32]) -> [f32; 4] {
    let n = x.len();
    let [w0, w1, w2, w3] = w.map(|w| &w[..n]);
    let mut a = [0.0f64; 4];
    for j in 0..n {
        let xv = x[j] as f64;
        a[0] = (w0[j] as f64).mul_add(xv, a[0]);
        a[1] = (w1[j] as f64).mul_add(xv, a[1]);
        a[2] = (w2[j] as f64).mul_add(xv, a[2]);
        a[3] = (w3[j] as f64).mul_add(xv, a[3]);
    }
    a.map(|v| v as f32)
}

/// `ggml_vec_dot_f16` on aarch64 without FP16 vector arithmetic: four f32x4
/// accumulators over f16 inputs, 16 elements per step, pairwise reduction, then
/// the horizontal sum. `x`/`y` are f16 bit patterns.
#[cfg(any(test, not(target_arch = "aarch64")))]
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

/// [`dot_f16_ggml`] with the widest kernel the host has.
#[inline]
fn dot_f16(x: &[u16], y: &[u16]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        dot_f16_neon(x, y)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dot_f16_ggml(x, y)
    }
}

/// Exact f16-to-f32 widening of four values (`fcvtl`).
///
/// # Safety
/// `p` must point at four readable `u16` half-floats.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn load_f16x4(p: *const u16) -> std::arch::aarch64::float32x4_t {
    use std::arch::aarch64::*;
    // SAFETY: the caller guarantees four readable values. The F16 load intrinsic
    // is unstable, so load the same register as u16 and reinterpret it.
    unsafe { vcvt_f32_f16(std::mem::transmute(vld1_u16(p))) }
}

/// NEON form of [`dot_f16_ggml`]: one four-lane accumulator per `j`, so every
/// lane keeps the scalar chain's exact element order (and its FMA rounding);
/// only the pairwise reduction is shared.
#[cfg(target_arch = "aarch64")]
fn dot_f16_neon(x: &[u16], y: &[u16]) -> f32 {
    use std::arch::aarch64::*;
    debug_assert_eq!(x.len(), y.len());
    let n = x.len();
    // SAFETY: NEON is baseline on aarch64.
    let mut sum = unsafe { [vdupq_n_f32(0.0); 4] };
    let np = n & !15;
    // SAFETY: NEON is baseline on aarch64 and every load stays inside the
    // 16-element block the loop bound guarantees.
    unsafe {
        let mut i = 0;
        while i < np {
            for (j, acc) in sum.iter_mut().enumerate() {
                *acc = vfmaq_f32(
                    *acc,
                    load_f16x4(x.as_ptr().add(i + 4 * j)),
                    load_f16x4(y.as_ptr().add(i + 4 * j)),
                );
            }
            i += 16;
        }
    }
    let a = unsafe { vaddq_f32(sum[0], sum[2]) };
    let b = unsafe { vaddq_f32(sum[1], sum[3]) };
    let c = unsafe { vaddq_f32(a, b) };
    let mut head = unsafe {
        (vgetq_lane_f32::<0>(c) + vgetq_lane_f32::<1>(c))
            + (vgetq_lane_f32::<2>(c) + vgetq_lane_f32::<3>(c))
    } as f64;
    for i in np..n {
        head +=
            half::f16::from_bits(x[i]).to_f32() as f64 * half::f16::from_bits(y[i]).to_f32() as f64;
    }
    head as f32
}

/// `vkq[o] = f16(vv[o]).mul_add(vs, vkq[o])` in place, four lanes at a time.
#[inline]
fn kv_fma(vkq: &mut [f32], vv: &[u16], vs: f32) {
    debug_assert_eq!(vkq.len(), vv.len());
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut d = 0;
        // SAFETY: NEON is baseline on aarch64 and the loop keeps full loads and
        // stores inside both slices.
        unsafe {
            let vsv = vdupq_n_f32(vs);
            while d + 4 <= vkq.len() {
                let acc = vld1q_f32(vkq.as_ptr().add(d));
                let x = load_f16x4(vv.as_ptr().add(d));
                vst1q_f32(vkq.as_mut_ptr().add(d), vfmaq_f32(acc, x, vsv));
                d += 4;
            }
        }
        while d < vkq.len() {
            vkq[d] = half::f16::from_bits(vv[d]).to_f32().mul_add(vs, vkq[d]);
            d += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (o, &vbits) in vkq.iter_mut().zip(vv) {
        *o = half::f16::from_bits(vbits).to_f32().mul_add(vs, *o);
    }
}

/// `v[o] *= s` for every lane.
#[inline]
fn scale_in_place(v: &mut [f32], s: f32) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut d = 0;
        // SAFETY: NEON is baseline on aarch64 and the loop keeps full loads and
        // stores inside `v`.
        unsafe {
            let sv = vdupq_n_f32(s);
            while d + 4 <= v.len() {
                vst1q_f32(
                    v.as_mut_ptr().add(d),
                    vmulq_f32(vld1q_f32(v.as_ptr().add(d)), sv),
                );
                d += 4;
            }
        }
        while d < v.len() {
            v[d] *= s;
            d += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for e in v {
        *e *= s;
    }
}

/// f32 to f16 bit patterns with IEEE round-to-nearest-even, like `f16::from_f32`.
#[inline]
fn f32_to_f16_bits(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    let n = src.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut i = 0;
        // SAFETY: NEON is baseline on aarch64 and the loop keeps full loads and
        // stores inside both slices.
        unsafe {
            while i + 4 <= n {
                let f = vcvt_f16_f32(vld1q_f32(src.as_ptr().add(i)));
                vst1_u16(dst.as_mut_ptr().add(i), std::mem::transmute(f));
                i += 4;
            }
        }
        for j in i..n {
            dst[j] = half::f16::from_f32(src[j]).to_bits();
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for j in 0..n {
        dst[j] = half::f16::from_f32(src[j]).to_bits();
    }
}

/// `(max |v|, the first v attaining it)` over a block, matching the scalar
/// `if ax > amax` update: strict comparisons keep the first maximum.
#[inline]
fn block_abs_max(xb: &[f32]) -> (f32, f32) {
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut i = 0;
        // SAFETY: NEON is baseline on aarch64 and the loop keeps full loads inside `xb`.
        // The horizontal reduction folds pairwise with `vmaxq` (maxnum, like the
        // scalar `if ax > amax`) because `vmaxvq_f32` would propagate a NaN lane.
        let amax = unsafe {
            let mut acc = vdupq_n_f32(0.0);
            while i + 4 <= xb.len() {
                acc = vmaxq_f32(acc, vabsq_f32(vld1q_f32(xb.as_ptr().add(i))));
                i += 4;
            }
            // `f32::max` ignores a NaN lane exactly like the scalar update; the
            // NEON `FMAX` behind the vector ops would propagate it instead.
            let mut a = 0.0f32;
            for lane in [
                vgetq_lane_f32::<0>(acc),
                vgetq_lane_f32::<1>(acc),
                vgetq_lane_f32::<2>(acc),
                vgetq_lane_f32::<3>(acc),
            ] {
                a = a.max(lane);
            }
            while i < xb.len() {
                a = a.max(xb[i].abs());
                i += 1;
            }
            a
        };
        if amax == 0.0 {
            return (0.0, 0.0);
        }
        let max = xb.iter().copied().find(|v| v.abs() == amax).unwrap_or(0.0);
        (amax, max)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let mut max = 0.0f32;
        let mut amax = 0.0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        (amax, max)
    }
}

/// `qs[j] = (iscale * x[j]).round().min(127) as i8`, four lanes at a time.
/// `f32::round` is ties-away-from-zero (`frinta`) and `f32::min` ignores NaN
/// (`fminnm`), so the vector form rounds exactly like the scalar expression.
#[inline]
fn quantize_q8_k_block(xb: &[f32], iscale: f32, qs: &mut [i8]) {
    debug_assert_eq!(xb.len(), qs.len());
    let n = xb.len();
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        let mut j = 0;
        // SAFETY: NEON is baseline on aarch64 and the loop keeps full loads and
        // stores inside both slices.
        unsafe {
            let isv = vdupq_n_f32(iscale);
            let maxv = vdupq_n_f32(127.0);
            while j + 8 <= n {
                let q0 = vminnmq_f32(
                    vrndaq_f32(vmulq_f32(isv, vld1q_f32(xb.as_ptr().add(j)))),
                    maxv,
                );
                let q1 = vminnmq_f32(
                    vrndaq_f32(vmulq_f32(isv, vld1q_f32(xb.as_ptr().add(j + 4)))),
                    maxv,
                );
                let i16v =
                    vcombine_s16(vqmovn_s32(vcvtq_s32_f32(q0)), vqmovn_s32(vcvtq_s32_f32(q1)));
                vst1_s8(qs.as_mut_ptr().add(j), vqmovn_s16(i16v));
                j += 8;
            }
        }
        for (d, &v) in qs[j..].iter_mut().zip(&xb[j..]) {
            *d = (iscale * v).round().min(127.0) as i8;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for (d, &v) in qs.iter_mut().zip(xb) {
        *d = (iscale * v).round().min(127.0) as i8;
    }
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
        let (amax, max) = block_abs_max(xb);
        let iscale = if amax == 0.0 { 0.0 } else { -127.0 / max };
        let d = if iscale == 0.0 { 0.0 } else { 1.0 / iscale };
        quantize_q8_k_block(xb, iscale, &mut q.qs[bi * 256..(bi + 1) * 256]);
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
struct MatSpec<'w, 'x> {
    ty: GgmlType,
    raw: &'w [u8],
    rows: usize,
    cols: usize,
    x: &'x [f32],
}

/// How one spec's activations are prepared for its row dots.
enum Act {
    /// F32 weights, dotted directly against the f32 activations.
    F32,
    /// The reference's activation quantization fed to the native integer dots.
    DotQ8 {
        qxs: Vec<QuantX>,
        xqs: Vec<Vec<f32>>,
    },
    /// Exact dequantized dot against the reference's quantized activations.
    Exact {
        xqs: Vec<Vec<f32>>,
        /// The same activations widened to f64 once per token, so the fused
        /// IQ2_S kernel does not repeat the conversion for every row group.
        xqs64: Vec<Vec<f64>>,
    },
}

struct SpecMeta {
    rb: usize,
    n: usize,
    /// Shared between specs whose activation is the same tensor and type.
    act: std::sync::Arc<Act>,
    /// Native row dot resolved once, when the host has one for this type.
    dot: Option<unsafe fn(&[u8], &QuantX) -> f32>,
}

/// Expand one IQ2_S group of 8 weights exactly as `iq2s_block` does:
/// `y[j] = (db * grid[j]) * sign[j]`, with the sign applied as an exact ±1.
#[cfg(not(target_arch = "aarch64"))]
#[inline]
fn iq2s_expand(y: &mut [f32; 8], grid: u64, sg: u8, db: f32) {
    let g = grid.to_le_bytes();
    for j in 0..8 {
        let sgn = if sg & (1 << j) != 0 { -1.0 } else { 1.0 };
        y[j] = db * g[j] as f32 * sgn;
    }
}

/// NEON form of [`iq2s_expand`]: widen the 8 grid bytes to f32 lanes, scale by
/// `db`, then flip the sign bit where the sign byte says so. Every operation is
/// the same IEEE one the scalar reference performs, so the values are identical.
#[cfg(target_arch = "aarch64")]
#[inline]
fn iq2s_expand(y: &mut [f32; 8], grid: u64, sg: u8, db: f32) {
    use std::arch::aarch64::*;
    // Per-lane sign masks for each 8-bit sign byte (0x8000_0000 = negative).
    const fn sign_masks() -> [u32; 2048] {
        let mut t = [0u32; 2048];
        let mut i = 0usize;
        while i < 256 {
            let mut j = 0usize;
            while j < 8 {
                if i & (1 << j) != 0 {
                    t[8 * i + j] = 0x8000_0000u32;
                }
                j += 1;
            }
            i += 1;
        }
        t
    }
    static SIGN_MASKS: [u32; 2048] = sign_masks();
    // SAFETY: NEON is baseline on aarch64; the table indices are in bounds.
    unsafe {
        let g = grid.to_le_bytes();
        let g16 = vmovl_u8(vld1_u8(g.as_ptr()));
        let lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16)));
        let hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16)));
        let dbv = vdupq_n_f32(db);
        let mlo = vld1q_u32(SIGN_MASKS[8 * sg as usize..].as_ptr());
        let mhi = vld1q_u32(SIGN_MASKS[8 * sg as usize + 4..].as_ptr());
        let ylo = veorq_u32(vreinterpretq_u32_f32(vmulq_f32(lo, dbv)), mlo);
        let yhi = veorq_u32(vreinterpretq_u32_f32(vmulq_f32(hi, dbv)), mhi);
        vst1q_f32(y.as_mut_ptr(), vreinterpretq_f32_u32(ylo));
        vst1q_f32(y.as_mut_ptr().add(4), vreinterpretq_f32_u32(yhi));
    }
}

/// One row pair's f64x2 chain: lane 0 accumulates row `y0`, lane 1 row `y1`,
/// each in the scalar chain's exact element order. Interleaving the two rows
/// into the lanes halves the f64 instruction count.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn iq2s_pair_fma(
    acc: &mut std::arch::aarch64::float64x2_t,
    y0: &[f32; 8],
    y1: &[f32; 8],
    xb: &[f64],
) {
    use std::arch::aarch64::*;
    unsafe {
        let y0l = vld1q_f32(y0.as_ptr());
        let y0h = vld1q_f32(y0.as_ptr().add(4));
        let y1l = vld1q_f32(y1.as_ptr());
        let y1h = vld1q_f32(y1.as_ptr().add(4));
        let z0 = vzip1q_f32(y0l, y1l);
        let z1 = vzip2q_f32(y0l, y1l);
        let z2 = vzip1q_f32(y0h, y1h);
        let z3 = vzip2q_f32(y0h, y1h);
        *acc = vfmaq_f64(*acc, vcvt_f64_f32(vget_low_f32(z0)), vdupq_n_f64(xb[0]));
        *acc = vfmaq_f64(*acc, vcvt_f64_f32(vget_high_f32(z0)), vdupq_n_f64(xb[1]));
        *acc = vfmaq_f64(*acc, vcvt_f64_f32(vget_low_f32(z1)), vdupq_n_f64(xb[2]));
        *acc = vfmaq_f64(*acc, vcvt_f64_f32(vget_high_f32(z1)), vdupq_n_f64(xb[3]));
        *acc = vfmaq_f64(*acc, vcvt_f64_f32(vget_low_f32(z2)), vdupq_n_f64(xb[4]));
        *acc = vfmaq_f64(*acc, vcvt_f64_f32(vget_high_f32(z2)), vdupq_n_f64(xb[5]));
        *acc = vfmaq_f64(*acc, vcvt_f64_f32(vget_low_f32(z3)), vdupq_n_f64(xb[6]));
        *acc = vfmaq_f64(*acc, vcvt_f64_f32(vget_high_f32(z3)), vdupq_n_f64(xb[7]));
    }
}

/// Four-row version of [`iq2s_rows_dot_f64`] using the paired f64x2 chains.
#[cfg(target_arch = "aarch64")]
fn iq2s_rows4_dot_f64(rows: &[&[u8]; 4], xq: &[f64]) -> [f32; 4] {
    use lm_loader::iq_grids::IQ2S_GRID;
    use std::arch::aarch64::*;
    // SAFETY: NEON is baseline on aarch64; the lanes are constants.
    unsafe {
        let mut acc01 = vdupq_n_f64(0.0);
        let mut acc23 = vdupq_n_f64(0.0);
        let mut y = [[0.0f32; 8]; 4];
        let nb = rows[0].len() / 82;
        for blk in 0..nb {
            let xb = &xq[blk * 256..(blk + 1) * 256];
            for s in 0..8 {
                let mut db = [[0.0f32; 2]; 4];
                for (r, row) in rows.iter().enumerate() {
                    let b = &row[blk * 82..(blk + 1) * 82];
                    let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
                    db[r][0] = d * (0.5 + (b[74 + s] & 0xF) as f32) * 0.25;
                    db[r][1] = d * (0.5 + (b[74 + s] >> 4) as f32) * 0.25;
                }
                for l in 0..4 {
                    for (r, row) in rows.iter().enumerate() {
                        let b = &row[blk * 82..(blk + 1) * 82];
                        let idx = b[2 + 4 * s + l] as usize
                            | (((b[66 + s] as usize) << (8 - 2 * l)) & 0x300);
                        let sg = b[34 + 4 * s + l];
                        iq2s_expand(&mut y[r], IQ2S_GRID[idx], sg, db[r][l / 2]);
                    }
                    let xg = &xb[32 * s + 8 * l..32 * s + 8 * l + 8];
                    iq2s_pair_fma(&mut acc01, &y[0], &y[1], xg);
                    iq2s_pair_fma(&mut acc23, &y[2], &y[3], xg);
                }
            }
        }
        [
            vgetq_lane_f64::<0>(acc01) as f32,
            vgetq_lane_f64::<1>(acc01) as f32,
            vgetq_lane_f64::<0>(acc23) as f32,
            vgetq_lane_f64::<1>(acc23) as f32,
        ]
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn iq2s_rows4_dot_f64(rows: &[&[u8]; 4], xq: &[f64]) -> [f32; 4] {
    iq2s_rows_dot_f64::<4>(rows, xq)
}

/// Fused IQ2_S dequant + exact f64 dot for `R` rows against one activation.
///
/// Each row is dequantized exactly as `dequant` would and accumulated in f64
/// in the same element order; the rows are independent, so their chains are
/// interleaved to hide the f64 add latency.
fn iq2s_rows_dot_f64<const R: usize>(rows: &[&[u8]; R], xq: &[f64]) -> [f32; R] {
    use lm_loader::iq_grids::IQ2S_GRID;
    let mut sum = [0.0f64; R];
    let mut y = [[0.0f32; 8]; R];
    let nb = rows[0].len() / 82;
    for blk in 0..nb {
        let xb = &xq[blk * 256..(blk + 1) * 256];
        for s in 0..8 {
            let mut db = [[0.0f32; 2]; R];
            for (r, row) in rows.iter().enumerate() {
                let b = &row[blk * 82..(blk + 1) * 82];
                let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
                db[r][0] = d * (0.5 + (b[74 + s] & 0xF) as f32) * 0.25;
                db[r][1] = d * (0.5 + (b[74 + s] >> 4) as f32) * 0.25;
            }
            for l in 0..4 {
                for (r, row) in rows.iter().enumerate() {
                    let b = &row[blk * 82..(blk + 1) * 82];
                    let idx =
                        b[2 + 4 * s + l] as usize | (((b[66 + s] as usize) << (8 - 2 * l)) & 0x300);
                    let sg = b[34 + 4 * s + l];
                    iq2s_expand(&mut y[r], IQ2S_GRID[idx], sg, db[r][l / 2]);
                }
                for j in 0..8 {
                    let xv = xb[32 * s + 8 * l + j];
                    for r in 0..R {
                        // Exact product in f64, so fma rounds like mul-then-add.
                        sum[r] = (y[r][j] as f64).mul_add(xv, sum[r]);
                    }
                }
            }
        }
    }
    std::array::from_fn(|r| sum[r] as f32)
}

/// Whether the native dot kernel for `ty` reproduces the reference arithmetic.
/// The IQ2_S NEON kernel matches `ggml_vec_dot_iq2_s_q8_K` bit for bit, so
/// every type with a native kernel is enabled; `BIENENELFE_DOT=exact` still
/// forces the exact dequantized f64 dot for debugging.
fn kernel_matches(_ty: GgmlType) -> bool {
    true
}

/// Prepare one spec's activations exactly as the single-token path did.
fn prepare_act(ty: GgmlType, x: &[f32], cols: usize, n: usize) -> Act {
    if ty == GgmlType::F32 {
        return Act::F32;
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
        // The f32 expansion is only read by the portable fallback dot.
        let xqs: Vec<Vec<f32>> = if crate::cpu_moe::row_dot_kernel(ty).is_some() {
            Vec::new()
        } else {
            qxs.iter().map(dequantize_quant_x).collect()
        };
        return Act::DotQ8 { qxs, xqs };
    }
    // Exact dequantized dot against the reference's quantized activations.
    let xqs: Vec<Vec<f32>> = (0..n)
        .map(|t| dequantize_quant_x(&quant_x_for(ty, &x[t * cols..(t + 1) * cols])))
        .collect();
    let xqs64 = xqs
        .iter()
        .map(|v| v.iter().map(|&e| e as f64).collect())
        .collect();
    Act::Exact { xqs, xqs64 }
}

/// Run a batch of matrix-vector products in one pool dispatch.
///
/// Every row of every spec is an independent dot product, so batching changes
/// only who computes a row, never how: each row is still dotted exactly as a
/// single-spec dispatch did.
fn dispatch_specs<'x>(specs: &[MatSpec<'_, 'x>]) -> Result<Vec<Vec<f32>>> {
    ensure!(!specs.is_empty(), "empty matvec batch");
    // One prepared activation per distinct (type, tensor), so QKV or gate/up
    // specs that share an activation quantize it once.
    let mut uniq: Vec<(GgmlType, &'x [f32], usize)> = Vec::new();
    let mut spec_act: Vec<usize> = Vec::with_capacity(specs.len());
    let mut shapes: Vec<(usize, usize)> = Vec::with_capacity(specs.len());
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
        let ai = match uniq.iter().position(|u| {
            u.0 == s.ty
                && std::ptr::eq(u.1.as_ptr(), s.x.as_ptr())
                && u.1.len() == s.x.len()
                && u.2 == s.cols
        }) {
            Some(i) => i,
            None => {
                uniq.push((s.ty, s.x, s.cols));
                uniq.len() - 1
            }
        };
        spec_act.push(ai);
        shapes.push((rb, n));
    }
    // The distinct activations are independent: prepare them in parallel once
    // there is enough work to pay for the dispatch.
    let prep = |&(ty, x, cols): &(GgmlType, &'x [f32], usize)| {
        std::sync::Arc::new(prepare_act(ty, x, cols, x.len() / cols))
    };
    let total: usize = uniq.iter().map(|u| u.1.len()).sum();
    let tq = mark();
    let acts: Vec<std::sync::Arc<Act>> = if total >= (1 << 16) {
        use rayon::prelude::*;
        uniq.par_iter().map(prep).collect()
    } else {
        uniq.iter().map(prep).collect()
    };
    end(SEC_QUANT, tq);
    let mut meta = Vec::with_capacity(specs.len());
    let mut max_cols = 0usize;
    let mut max_n = 0usize;
    for ((si, s), (rb, n)) in specs.iter().enumerate().zip(shapes) {
        let act = std::sync::Arc::clone(&acts[spec_act[si]]);
        let dot = match act.as_ref() {
            Act::DotQ8 { .. } => crate::cpu_moe::row_dot_kernel(s.ty),
            _ => None,
        };
        meta.push(SpecMeta { rb, n, act, dot });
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
        // Row kernels work four rows at a time (F32 dots, exact IQ2_S), so keep
        // chunks a multiple of four: a 3-row chunk would always fall back to
        // the single-row path.
        let chunk = s.rows.div_ceil(u).max(1).next_multiple_of(4).min(s.rows);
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

    use super::{
        Act, MatSpec, SpecMeta, dot_f64, dot_f64x4, iq2s_rows_dot_f64, iq2s_rows4_dot_f64,
    };
    use lm_loader::GgmlType;

    /// Never exceed this many threads, however many CPUs the host reports.
    const MAX_THREADS: usize = 32;

    pub(super) struct RowJob<'s, 'w, 'x> {
        pub specs: &'s [MatSpec<'w, 'x>],
        pub meta: &'s [SpecMeta],
        /// `(spec, row_start, row_end)` work units, most expensive first.
        pub units: &'s [(usize, usize, usize)],
        /// One token-major output buffer per spec.
        pub outs: &'s [*mut f32],
        pub max_cols: usize,
        pub max_n: usize,
    }

    // Rows write disjoint elements of the per-spec token-major buffers, so no
    // two workers ever touch the same element even though they share pointers.
    unsafe impl Sync for RowJob<'_, '_, '_> {}
    unsafe impl Send for RowJob<'_, '_, '_> {}

    impl RowJob<'_, '_, '_> {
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
            match m.act.as_ref() {
                Act::F32 => {
                    let wt: &[f32] = bytemuck::cast_slice(s.raw);
                    // Four rows at a time: each row's f64 chain is independent,
                    // so interleaving them hides the add latency without
                    // changing any chain's order.
                    let mut row = start;
                    while row + 4 <= end {
                        let w: [&[f32]; 4] = std::array::from_fn(|r| {
                            &wt[(row + r) * s.cols..(row + r + 1) * s.cols]
                        });
                        for ti in 0..m.n {
                            let vals = dot_f64x4(w, &s.x[ti * s.cols..(ti + 1) * s.cols]);
                            for (i, &v) in vals.iter().enumerate() {
                                unsafe { *base.add(ti * stride + row + i) = v };
                            }
                        }
                        row += 4;
                    }
                    for row in row..end {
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
                        // Four tokens at a time, so the weight row is unpacked
                        // once for the whole group.
                        let mut ti = 0;
                        while ti + 8 <= m.n {
                            let q8: [&crate::cpu_moe::QuantX; 8] =
                                std::array::from_fn(|i| &qxs[ti + i]);
                            // SAFETY: the eight destinations are this row's
                            // disjoint output elements and the row is in bounds.
                            unsafe {
                                crate::cpu_moe::dot_q8_multi8(
                                    s.ty,
                                    row_raw,
                                    &q8,
                                    &s.x[ti * s.cols..(ti + 8) * s.cols],
                                    base.add(ti * stride + row),
                                    stride,
                                );
                            }
                            ti += 8;
                        }
                        while ti + 4 <= m.n {
                            let q4 = [&qxs[ti], &qxs[ti + 1], &qxs[ti + 2], &qxs[ti + 3]];
                            // SAFETY: the four destinations are this row's
                            // disjoint output elements and the row is in bounds.
                            unsafe {
                                crate::cpu_moe::dot_q8_multi4(
                                    s.ty,
                                    row_raw,
                                    &q4,
                                    &s.x[ti * s.cols..(ti + 4) * s.cols],
                                    base.add(ti * stride + row),
                                    stride,
                                );
                            }
                            ti += 4;
                        }
                        for (ti, qx) in qxs.iter().enumerate().skip(ti) {
                            let v = match m.dot {
                                // SAFETY: resolved only on a host with the kernel's features.
                                Some(kernel) => unsafe { kernel(row_raw, qx) },
                                None => crate::cpu_moe::dot_q8(s.ty, row_raw, qx, &xqs[ti]),
                            };
                            unsafe { *base.add(ti * stride + row) = v };
                        }
                    }
                }
                Act::Exact { xqs, xqs64 } => {
                    if s.ty == GgmlType::Iq2S {
                        for (ti, xq) in xqs64.iter().enumerate() {
                            let mut row = start;
                            while row + 4 <= end {
                                let rows = [
                                    &s.raw[row * m.rb..(row + 1) * m.rb],
                                    &s.raw[(row + 1) * m.rb..(row + 2) * m.rb],
                                    &s.raw[(row + 2) * m.rb..(row + 3) * m.rb],
                                    &s.raw[(row + 3) * m.rb..(row + 4) * m.rb],
                                ];
                                let vals = iq2s_rows4_dot_f64(&rows, xq);
                                for (i, &v) in vals.iter().enumerate() {
                                    unsafe { *base.add(ti * stride + row + i) = v };
                                }
                                row += 4;
                            }
                            while row < end {
                                let rows = [&s.raw[row * m.rb..(row + 1) * m.rb]];
                                let [v] = iq2s_rows_dot_f64::<1>(&rows, xq);
                                unsafe { *base.add(ti * stride + row) = v };
                                row += 1;
                            }
                        }
                    } else {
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
    static DISPATCHES: AtomicU64 = AtomicU64::new(0);
    static POOL_NANOS: AtomicU64 = AtomicU64::new(0);

    /// `(dispatches, seconds)` spent inside row-pool jobs since process start.
    pub(super) fn stats() -> (u64, f64) {
        (
            DISPATCHES.load(Ordering::Relaxed),
            POOL_NANOS.load(Ordering::Relaxed) as f64 / 1.0e9,
        )
    }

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

        fn run(&self, job: &RowJob<'_, '_, '_>) {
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
                panic::catch_unwind(AssertUnwindSafe(|| job.run(&mut w, &inner.next_row)))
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
            let job = unsafe { &*(inner.job.load(Ordering::Acquire) as *const RowJob<'_, '_, '_>) };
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

    pub(super) fn run(job: &RowJob<'_, '_, '_>) {
        let started = std::time::Instant::now();
        POOL.get_or_init(|| Pool::new(thread_count())).run(job);
        DISPATCHES.fetch_add(1, Ordering::Relaxed);
        POOL_NANOS.fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// `(row-pool dispatches, seconds spent in them)` since process start, for
/// measuring how much of a forward is parallel work versus serial prologue.
pub fn pool_stats() -> (u64, f64) {
    rowpool::stats()
}

/// Serial sections of the forward, broken down by `BURN_POOL_STATS`.
const SERIAL_SECTIONS: [&str; 7] = [
    "norms",
    "rope",
    "kv push",
    "attention",
    "activation quant",
    "moe regroup",
    "moe staging",
];
static SERIAL_NANOS: [std::sync::atomic::AtomicU64; SERIAL_SECTIONS.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; SERIAL_SECTIONS.len()];
const SEC_NORMS: usize = 0;
const SEC_ROPE: usize = 1;
const SEC_KV_PUSH: usize = 2;
const SEC_ATTN: usize = 3;
const SEC_QUANT: usize = 4;
#[allow(dead_code)]
const SEC_MOE_REGROUP: usize = 5;
#[allow(dead_code)]
const SEC_MOE_STAGE: usize = 6;

fn serial_stats_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("BURN_POOL_STATS").is_some())
}

/// Start a section timer, or `None` when the stats are off.
#[must_use]
fn mark() -> Option<std::time::Instant> {
    serial_stats_enabled().then(std::time::Instant::now)
}

/// Add a section's elapsed time to its total.
fn end(section: usize, t: Option<std::time::Instant>) {
    if let Some(t) = t {
        SERIAL_NANOS[section].fetch_add(
            t.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// `(section name, seconds)` for every serial section since process start.
pub fn serial_stats() -> Vec<(&'static str, f64)> {
    SERIAL_SECTIONS
        .iter()
        .enumerate()
        .map(|(i, name)| {
            (
                *name,
                SERIAL_NANOS[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1.0e9,
            )
        })
        .collect()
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

    /// Whether anything is recorded: lets callers skip building the
    /// intermediate buffers a trace would copy.
    pub fn is_enabled(&self) -> bool {
        self.enabled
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

    /// [`Self::mat`] as one entry of a batched dispatch: `x` is `[cols, n]`.
    fn spec<'b>(&self, name: &str, x: &'b [f32], n: usize) -> Result<MatSpec<'_, 'b>> {
        let (t, raw) = self.tensor(name)?;
        ensure!(
            t.dims.len() == 2,
            "{name}: expected a 2-D weight matrix, got {} dims",
            t.dims.len()
        );
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        ensure!(
            x.len() == cols * n,
            "{name}: {} activations for {n} tokens of {cols}",
            x.len()
        );
        Ok(MatSpec {
            ty: t.ty,
            raw,
            rows,
            cols,
            x,
        })
    }

    /// One expert's slice of a 3-D tensor as a batched-dispatch entry.
    fn expert_spec<'b>(&self, name: &str, e: usize, x: &'b [f32]) -> Result<MatSpec<'_, 'b>> {
        let (ty, raw, rows, cols) = self.expert(name, e)?;
        ensure!(
            x.len().is_multiple_of(cols),
            "{name}: {} activations for rows of {cols}",
            x.len()
        );
        Ok(MatSpec {
            ty,
            raw,
            rows,
            cols,
            x,
        })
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
        let tnorms = mark();
        for t in 0..n {
            let off = t * hidden;
            let r = rms_norm_unweighted(&x[off..off + hidden], eps);
            norm_all[off..off + hidden].copy_from_slice(&r);
            for i in 0..hidden {
                attn_norm[off + i] = r[i] * an[i];
            }
        }
        end(SEC_NORMS, tnorms);
        trace.rec(&format!("norm-{il}"), &norm_all);
        trace.rec(&format!("attn_norm-{il}"), &attn_norm);

        // --- QKV projections (one dispatch) -------------------------------------
        let qkv = dispatch_specs(&[
            self.spec(&format!("{b}attn_q.weight"), &attn_norm, n)?,
            self.spec(&format!("{b}attn_k.weight"), &attn_norm, n)?,
            self.spec(&format!("{b}attn_v.weight"), &attn_norm, n)?,
        ])?;
        let q = &qkv[0];
        let k = &qkv[1];
        let v = &qkv[2];
        // Projection and the [head_dim, heads, tokens] reshape share their data.
        trace.rec(&format!("Qcur-{il}"), q);
        trace.rec(&format!("Qcur-{il}"), q);
        trace.rec(&format!("Kcur-{il}"), k);
        trace.rec(&format!("Kcur-{il}"), k);
        trace.rec(&format!("Vcur-{il}"), v);
        trace.rec(&format!("Vcur-{il}"), v);

        // --- per-head QK RMS norms ----------------------------------------------
        let qw = self.f32_vec(&format!("{b}attn_q_norm.weight"))?;
        let kw = self.f32_vec(&format!("{b}attn_k_norm.weight"))?;
        let mut q_norm = vec![0.0f32; q_dim * n];
        let mut qn = vec![0.0f32; q_dim * n];
        let mut k_norm = vec![0.0f32; kv_dim * n];
        let mut kn = vec![0.0f32; kv_dim * n];
        let tnorms = mark();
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
        end(SEC_NORMS, tnorms);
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
            let trope = mark();
            let half = cfg.rope_dim / 2;
            let mut trig = vec![(0.0f32, 0.0f32); n * half];
            for t in 0..n {
                rope_table(
                    p0 + t,
                    cfg.rope_dim,
                    cfg.rope_theta,
                    &mut trig[t * half..(t + 1) * half],
                );
            }
            for t in 0..n {
                let tr = &trig[t * half..(t + 1) * half];
                for h in 0..n_heads {
                    rope_apply(&mut qr[t * q_dim + h * hd..t * q_dim + (h + 1) * hd], tr);
                }
                for h in 0..n_kv {
                    rope_apply(&mut kr[t * kv_dim + h * hd..t * kv_dim + (h + 1) * hd], tr);
                }
            }
            end(SEC_ROPE, trope);
        }
        // For NoPE layers the weighted norm tensor itself is named Qcur_rope.
        trace.rec(&format!("Qcur_rope-{il}"), &qr);
        trace.rec(&format!("Kcur_rope-{il}"), &kr);

        // --- KV cache -----------------------------------------------------------
        // llama.cpp keeps K/V in an F16 cache by default; store the f16 bit
        // patterns so the attention dot sees exactly the reference's values.
        let window = cfg.sliding_window;
        let slot = &mut st.kv[il];
        let tkv = mark();
        for t in 0..n {
            let mut krow = vec![0u16; kv_dim];
            f32_to_f16_bits(&kr[t * kv_dim..(t + 1) * kv_dim], &mut krow);
            slot.keys.push_back(krow);
            let mut vrow = vec![0u16; v_dim];
            f32_to_f16_bits(&v[t * v_dim..(t + 1) * v_dim], &mut vrow);
            slot.values.push_back(vrow);
        }
        end(SEC_KV_PUSH, tkv);
        let base_abs = (p0 + n) - slot.keys.len();
        // Attention for this batch sees the whole cache; trim the sliding window
        // only afterwards so early tokens in the batch still see their window.
        let kqv = {
            let tattn = mark();
            use rayon::prelude::*;
            let slot = &*slot;
            let mut out = vec![0.0f32; q_dim * n];
            let scale = 1.0 / (hd as f32).sqrt();
            let group = n_heads / n_kv;
            // Flash attention converts Q to the K cache type (F16) once per layer.
            let mut qf16 = vec![0u16; q_dim * n];
            for (dst, &src) in qf16.iter_mut().zip(&qr) {
                *dst = half::f16::from_f32(src).to_bits();
            }
            // Each token's row is independent; the row keeps the exact per-head
            // operation order, so parallelizing changes no result.
            out.par_chunks_mut(q_dim).enumerate().for_each(|(t, row)| {
                let pos = p0 + t;
                let start = if swa {
                    (pos + 1).saturating_sub(window)
                } else {
                    0
                };
                let mut vkq = vec![0.0f32; vd];
                for h in 0..n_heads {
                    let kh = h / group;
                    let qh = &qf16[t * q_dim + h * hd..t * q_dim + (h + 1) * hd];
                    // Online softmax exactly as ggml's CPU flash attention.
                    let mut m = f32::NEG_INFINITY;
                    let mut ssum = 0.0f32;
                    vkq.fill(0.0);
                    for j in start..=pos {
                        let rel = j - base_abs;
                        let key = &slot.keys[rel];
                        let s = dot_f16(qh, &key[kh * hd..(kh + 1) * hd]) * scale;
                        let mold = m;
                        let (ms, vs) = if s > m {
                            m = s;
                            ((mold - m).exp(), 1.0f32)
                        } else {
                            (1.0f32, (s - m).exp())
                        };
                        if s > mold {
                            scale_in_place(&mut vkq, ms);
                        }
                        let vv = &slot.values[rel][kh * vd..(kh + 1) * vd];
                        kv_fma(&mut vkq, vv, vs);
                        ssum = ssum * ms + vs;
                    }
                    let inv = if ssum == 0.0 { 0.0 } else { 1.0 / ssum };
                    scale_in_place(&mut vkq, inv);
                    row[h * vd..(h + 1) * vd].copy_from_slice(&vkq);
                }
            });
            end(SEC_ATTN, tattn);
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
        let tnorms = mark();
        for t in 0..n {
            let off = t * hidden;
            let r = rms_norm_unweighted(&attn_out[off..off + hidden], eps);
            norm_all[off..off + hidden].copy_from_slice(&r);
            for i in 0..hidden {
                attn_post[off + i] = r[i] * apn[i];
            }
        }
        trace.rec(&format!("norm-{il}"), &norm_all);
        end(SEC_NORMS, tnorms);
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
        let tnorms = mark();
        for t in 0..keep {
            let off = t * hidden;
            let r = rms_norm_unweighted(&ffn_inp[off..off + hidden], eps);
            norm_all[off..off + hidden].copy_from_slice(&r);
            for i in 0..hidden {
                ffn_norm[off + i] = r[i] * ffn_w[i];
            }
        }
        trace.rec(&format!("norm-{il}"), &norm_all);
        end(SEC_NORMS, tnorms);
        trace.rec(&format!("ffn_norm-{il}"), &ffn_norm);

        // --- routed MoE + shared expert -----------------------------------------
        let moe_out = self.moe(&b, &ffn_norm, keep, il, trace)?;
        let mut cur = moe_out;

        // --- FFN post-norm and residual ----------------------------------------
        let pfn = self.f32_vec(&format!("{b}post_ffw_norm.weight"))?;
        let mut norm_all = vec![0.0f32; hidden * keep];
        let tnorms = mark();
        for t in 0..keep {
            let off = t * hidden;
            let r = rms_norm_unweighted(&cur[off..off + hidden], eps);
            norm_all[off..off + hidden].copy_from_slice(&r);
            for i in 0..hidden {
                cur[off + i] = r[i] * pfn[i];
            }
        }
        end(SEC_NORMS, tnorms);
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
        let tracing = trace.is_enabled();

        let bias = self.f32_vec(&format!("{b}exp_probs_b.bias"))?;

        // Router for every token in one dispatch.
        let logits_all = self.mat(&format!("{b}ffn_gate_inp.weight"), x, n)?;
        // Trace-only buffers: a decode with tracing off allocates none of them.
        let mut probs_all = if tracing {
            vec![0.0f32; ne * n]
        } else {
            Vec::new()
        };
        let mut biased_all = if tracing {
            vec![0.0f32; ne * n]
        } else {
            Vec::new()
        };
        let mut topk_all = if tracing {
            vec![0.0f32; k * n]
        } else {
            Vec::new()
        };
        let mut weights_all = if tracing {
            vec![0.0f32; k * n]
        } else {
            Vec::new()
        };

        // Per-token gating, selection and (expert, weight) list.
        let tgroup = mark();
        let mut selected: Vec<Vec<(usize, f32)>> = Vec::with_capacity(n);
        for t in 0..n {
            let logits = &logits_all[t * ne..(t + 1) * ne];
            let probs: Vec<f32> = match cfg.expert_gating {
                lm_loader::ExpertGating::Sigmoid => logits.iter().map(|&l| sigmoid(l)).collect(),
                lm_loader::ExpertGating::Softmax => softmax(logits),
                lm_loader::ExpertGating::SoftmaxWeight => logits.to_vec(),
                lm_loader::ExpertGating::SqrtSoftplus => {
                    logits.iter().map(|&l| softplus(l).sqrt()).collect()
                }
            };
            let biased: Vec<f32> = logits.iter().zip(&bias).map(|(&l, &b)| l + b).collect();

            let mut order: Vec<usize> = (0..ne).collect();
            order.sort_by(|&a, &b| biased[b].total_cmp(&biased[a]));
            let top = &order[..k];

            let mut weights: Vec<f32> = top.iter().map(|&e| probs[e]).collect();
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

            if tracing {
                probs_all[t * ne..(t + 1) * ne].copy_from_slice(&probs);
                biased_all[t * ne..(t + 1) * ne].copy_from_slice(&biased);
                for (kk, &e) in top.iter().enumerate() {
                    topk_all[t * k + kk] = e as f32;
                    weights_all[t * k + kk] = weights[kk];
                }
            }
            selected.push(top.iter().copied().zip(weights).collect());
        }

        // Bucket (token, slot) pairs by expert so each expert's weights are
        // read once for all its tokens.
        let mut buckets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); ne];
        for (t, sel) in selected.iter().enumerate() {
            for (kk, &(e, _)) in sel.iter().enumerate() {
                buckets[e].push((t, kk));
            }
        }
        let used: Vec<usize> = (0..ne).filter(|&e| !buckets[e].is_empty()).collect();
        let gx: Vec<Vec<f32>> = used
            .iter()
            .map(|&e| {
                let mut v = Vec::with_capacity(hidden * buckets[e].len());
                for &(t, _) in &buckets[e] {
                    v.extend_from_slice(&x[t * hidden..(t + 1) * hidden]);
                }
                v
            })
            .collect();

        end(SEC_MOE_REGROUP, tgroup);
        // gate/up of every used expert and of the shared expert: one dispatch.
        let mut gu_specs = Vec::with_capacity(2 * used.len() + 2);
        for (i, &e) in used.iter().enumerate() {
            gu_specs.push(self.expert_spec(&format!("{b}ffn_gate_exps.weight"), e, &gx[i])?);
            gu_specs.push(self.expert_spec(&format!("{b}ffn_up_exps.weight"), e, &gx[i])?);
        }
        gu_specs.push(self.spec(&format!("{b}ffn_gate_shexp.weight"), x, n)?);
        gu_specs.push(self.spec(&format!("{b}ffn_up_shexp.weight"), x, n)?);
        let gu = dispatch_specs(&gu_specs)?;

        // SwiGLU per (expert, token) and for the shared expert, remembering
        // where each (token, slot) landed for the down pass.
        let tact = mark();
        let mut dact: Vec<Vec<f32>> = Vec::with_capacity(used.len());
        let mut place = vec![(0usize, 0usize); n * k];
        for (i, &e) in used.iter().enumerate() {
            let slots = &buckets[e];
            let gate = &gu[2 * i];
            let up = &gu[2 * i + 1];
            let mut act = vec![0.0f32; ff * slots.len()];
            for (c, &(t, kk)) in slots.iter().enumerate() {
                for j in 0..ff {
                    act[c * ff + j] = silu(gate[c * ff + j]) * up[c * ff + j];
                }
                place[t * k + kk] = (i, c);
            }
            dact.push(act);
        }
        let sgate = &gu[2 * used.len()];
        let sup = &gu[2 * used.len() + 1];
        let mut sact = vec![0.0f32; sff * n];
        for ((sa, &g), &u) in sact.iter_mut().zip(sgate).zip(sup) {
            *sa = silu(g) * u;
        }

        end(SEC_MOE_STAGE, tact);
        // Down projection of every used expert and of the shared expert: one dispatch.
        let mut down_specs = Vec::with_capacity(used.len() + 1);
        for (i, &e) in used.iter().enumerate() {
            down_specs.push(self.expert_spec(&format!("{b}ffn_down_exps.weight"), e, &dact[i])?);
        }
        down_specs.push(self.spec(&format!("{b}ffn_down_shexp.weight"), &sact, n)?);
        let down = dispatch_specs(&down_specs)?;

        // Accumulate the selected experts in top-k order, then the shared one.
        let tacc = mark();
        let mut moe_out = vec![0.0f32; hidden * n];
        for t in 0..n {
            for (kk, sel) in selected[t].iter().enumerate() {
                let (si, c) = place[t * k + kk];
                let w = sel.1;
                let d = &down[si][c * hidden..(c + 1) * hidden];
                for (o, &v) in moe_out[t * hidden..(t + 1) * hidden].iter_mut().zip(d) {
                    *o += w * v;
                }
            }
        }
        end(SEC_MOE_STAGE, tacc);
        if tracing {
            let mut gate_all = vec![0.0f32; ff * k * n];
            let mut up_all = vec![0.0f32; ff * k * n];
            let mut swiglu_all = vec![0.0f32; ff * k * n];
            let mut down_all = vec![0.0f32; hidden * k * n];
            let mut weighted_all = vec![0.0f32; hidden * k * n];
            let mut shexp_out = vec![0.0f32; hidden * n];
            for t in 0..n {
                for (kk, sel) in selected[t].iter().enumerate() {
                    let base = t * k + kk;
                    let (si, c) = place[base];
                    let w = sel.1;
                    gate_all[base * ff..(base + 1) * ff]
                        .copy_from_slice(&gu[2 * si][c * ff..(c + 1) * ff]);
                    up_all[base * ff..(base + 1) * ff]
                        .copy_from_slice(&gu[2 * si + 1][c * ff..(c + 1) * ff]);
                    swiglu_all[base * ff..(base + 1) * ff]
                        .copy_from_slice(&dact[si][c * ff..(c + 1) * ff]);
                    let d = &down[si][c * hidden..(c + 1) * hidden];
                    down_all[base * hidden..(base + 1) * hidden].copy_from_slice(d);
                    for i in 0..hidden {
                        weighted_all[base * hidden + i] = w * d[i];
                    }
                }
                shexp_out[t * hidden..(t + 1) * hidden]
                    .copy_from_slice(&down[used.len()][t * hidden..(t + 1) * hidden]);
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
            trace.rec(&format!("ffn_gate-{il}"), sgate);
            trace.rec(&format!("ffn_up-{il}"), sup);
            trace.rec(&format!("ffn_swiglu-{il}"), &sact);
            trace.rec(&format!("ffn_shexp_out-{il}"), &shexp_out);
            for (c, s) in moe_out.iter_mut().zip(&shexp_out) {
                *c += s;
            }
        } else {
            for (o, &v) in moe_out.iter_mut().zip(&down[used.len()]) {
                *o += v;
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Small deterministic PRNG so the test needs no dependency.
    struct Lcg(u64);

    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }

        /// Finite f16 bit pattern: any sign, exponent and mantissa except Inf/NaN.
        fn f16(&mut self) -> u16 {
            ((self.next() & 0x8000) | (self.next() & 0x7bff)) as u16
        }
    }

    #[test]
    fn vectorized_f16_dot_matches_the_scalar_reference_bit_for_bit() {
        let mut rng = Lcg(0x1234_5678_9abc_def0);
        // Lengths around the 16-element step and the f64 tail, plus a real head size.
        for len in [1usize, 3, 15, 16, 17, 31, 32, 33, 64, 127, 256] {
            let x: Vec<u16> = (0..len).map(|_| rng.f16()).collect();
            let y: Vec<u16> = (0..len).map(|_| rng.f16()).collect();
            let fast = dot_f16(&x, &y);
            let reference = dot_f16_ggml(&x, &y);
            assert_eq!(
                fast.to_bits(),
                reference.to_bits(),
                "len {len}: {fast} != {reference}"
            );
        }
    }

    #[test]
    fn vectorized_kv_fma_and_scale_match_the_scalar_math() {
        let mut rng = Lcg(0xdead_beef_0bad_f00d);
        for len in [1usize, 4, 7, 8, 256] {
            let vv: Vec<u16> = (0..len).map(|_| rng.f16()).collect();
            let init: Vec<f32> = (0..len).map(|_| (rng.next() as f32) / 1e6).collect();
            let vs = (rng.next() as f32) / 1e9;
            let mut got = init.clone();
            kv_fma(&mut got, &vv, vs);
            for i in 0..len {
                let want = half::f16::from_bits(vv[i]).to_f32().mul_add(vs, init[i]);
                assert_eq!(got[i].to_bits(), want.to_bits(), "kv_fma len {len} at {i}");
            }
            let s = (rng.next() as f32) / 1e7;
            let mut got = init.clone();
            scale_in_place(&mut got, s);
            for i in 0..len {
                assert_eq!(
                    got[i].to_bits(),
                    (init[i] * s).to_bits(),
                    "scale len {len} at {i}"
                );
            }
        }
    }

    #[test]
    fn q8_k_quantization_matches_the_scalar_expression() {
        let mut rng = Lcg(0x5eed_0000_1234_abcd);
        let specials = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            1e30,
            -1e30,
            f32::NAN,
            f32::INFINITY,
            -f32::INFINITY,
        ];
        for len in [4usize, 8, 12, 256] {
            let xb: Vec<f32> = (0..len)
                .map(|_| {
                    if rng.next() as usize % 3 == 0 {
                        specials[(rng.next() as usize) % specials.len()]
                    } else {
                        (rng.next() as f32 - 2.0e9) / (1 + rng.next() % 1000) as f32
                    }
                })
                .collect();
            let iscale = (rng.next() as f32) / 1.0e3 - 2.0e5;
            let mut got = vec![0i8; len];
            quantize_q8_k_block(&xb, iscale, &mut got);
            let want: Vec<i8> = xb
                .iter()
                .map(|&v| (iscale * v).round().min(127.0) as i8)
                .collect();
            assert_eq!(got, want, "len {len} iscale {iscale}");
        }
    }

    #[test]
    fn f16_push_matches_the_half_crate_bit_for_bit() {
        let mut rng = Lcg(0x0f0f_1234_5678_9abc);
        let specials = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            65504.0,
            65519.0,
            65520.0,
            f32::MIN_POSITIVE,
            f32::from_bits(1),
            1e-8,
            -1e-8,
            f32::MAX,
            f32::MIN,
        ];
        for len in [0usize, 1, 3, 4, 5, 7, 8, 31, 32, 33, 256] {
            // Finite f32 of any magnitude (exponent 0..=0xfe), random sign.
            let src: Vec<f32> = (0..len)
                .map(|_| {
                    if rng.next() as usize % 4 == 0 {
                        specials[(rng.next() as usize) % specials.len()]
                    } else {
                        f32::from_bits((rng.next() & 0x8000_0000) | (rng.next() & 0x7f7f_ffff))
                    }
                })
                .collect();
            let mut got = vec![0u16; len];
            f32_to_f16_bits(&src, &mut got);
            let want: Vec<u16> = src
                .iter()
                .map(|&v| half::f16::from_f32(v).to_bits())
                .collect();
            assert_eq!(got, want, "len {len}");
        }
    }

    #[test]
    fn abs_max_scan_matches_the_scalar_update() {
        fn scalar(xb: &[f32]) -> (f32, f32) {
            let mut max = 0.0f32;
            let mut amax = 0.0f32;
            for &v in xb {
                let ax = v.abs();
                if ax > amax {
                    amax = ax;
                    max = v;
                }
            }
            (amax, max)
        }
        let mut rng = Lcg(0xfeed_face_cafe_0001);
        // Ties (the same max twice, with different signs) and NaN entries are the
        // cases where a naive vector max would pick a different representative.
        for len in [0usize, 1, 3, 4, 5, 7, 8, 15, 16, 255, 256] {
            for _ in 0..8 {
                let mut xb: Vec<f32> = (0..len)
                    .map(|_| (rng.next() as f32 - 2.0e9) / (1 + rng.next() % 1000) as f32)
                    .collect();
                if len > 4 {
                    xb[len / 2] = -xb[0];
                }
                if len > 8 && rng.next() % 3 == 0 {
                    xb[3] = f32::NAN;
                }
                let (a, m) = block_abs_max(&xb);
                let (sa, sm) = scalar(&xb);
                assert_eq!(a.to_bits(), sa.to_bits(), "amax len {len}: {xb:?}");
                assert_eq!(m.to_bits(), sm.to_bits(), "max len {len}: {xb:?}");
            }
        }
    }
}
