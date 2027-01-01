//! FP8 block-scaled matvec: BF16 weights with one UE8M0 scale per 32-input
//! block, the `fp8_block_matvec` contract of `docs/kernel-specs.md` §7.2.
//!
//! The checkpoint stores these weights as BF16 (already fake-quantized to
//! E4M3), so decoding a weight is exact: BF16 is the upper half of an f32. The
//! effective weight is `bf16(w) * qscale`, with the scale applied per row and
//! per 32-input block. A row is reduced block by block: each 32-value partial
//! accumulates in ascending `j`, then one f32 accumulator per row takes
//! `partial * qscale` in ascending block order.

use anyhow::{Result, ensure};

use super::LinearOp;

/// Input values per scale block (`block_size_in` in params.json).
pub const BLOCK: usize = 32;

/// BF16 bit pattern to `f32` (exact: BF16 is the upper half of an f32).
#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// OCP E4M3FN (`F8_E4M3`) byte to `f32`, as ggml's `ggml_f8_e4m3_to_fp32`.
///
/// There is no infinity; only `0x7f`/`0xff` are NaN. Subnormals are `m * 2^-9`,
/// normals `(1 + m/8) * 2^(e-7)`.
pub fn e4m3_to_f32(b: u8) -> f32 {
    let ax = b & 0x7f;
    if ax == 0x7f {
        return f32::NAN;
    }
    let exp = (ax >> 3) as u32;
    let man = (ax & 7) as u32;
    let value = if exp == 0 {
        man as f32 * (1.0 / 512.0)
    } else {
        f32::from_bits(((exp + 120) << 23) | (man << 20))
    };
    f32::from_bits(value.to_bits() | (((b & 0x80) as u32) << 24))
}

/// Whether `s` is a legal UE8M0 block scale: positive and an exact power of two.
///
/// The smallest UE8M0 scale is `2^-127` (exponent field 0), the only subnormal
/// f32 power a byte can produce; smaller subnormals are rejected.
pub fn is_ue8m0_scale(s: f32) -> bool {
    if !(s > 0.0) || !s.is_finite() {
        return false;
    }
    let bits = s.to_bits();
    let exp = (bits >> 23) & 0xff;
    let man = bits & 0x7f_ffff;
    if exp == 0 {
        // Subnormal: `man * 2^-149`, so only 2^22 is 2^-127.
        man == 0x40_0000
    } else {
        man == 0
    }
}

fn check_scales(qscale: &[f32]) -> Result<()> {
    if scales_all_ue8m0(qscale) {
        return Ok(());
    }
    for (i, &s) in qscale.iter().enumerate() {
        ensure!(
            is_ue8m0_scale(s),
            "nemochonk fp8: qscale[{i}] = {s} is not a positive power of two"
        );
    }
    Ok(())
}

/// Whole-slice UE8M0 test, same predicate as [`is_ue8m0_scale`]. `false`
/// sends the caller down the scalar loop that reports the first bad scale.
/// The scan runs on every matvec call, so it is SIMD over the raw bits with a
/// scalar tail; the predicate only inspects sign, exponent and mantissa.
fn scales_all_ue8m0(qscale: &[f32]) -> bool {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is baseline on aarch64.
    unsafe {
        scales_all_ue8m0_neon(qscale)
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is baseline on x86_64.
    unsafe {
        scales_all_ue8m0_sse2(qscale)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        scalar_tail_ue8m0(qscale)
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
fn scales_all_ue8m0_neon(qscale: &[f32]) -> bool {
    use core::arch::aarch64::*;
    let mut acc = vdupq_n_u32(u32::MAX);
    let mut chunks = qscale.chunks_exact(4);
    for c in &mut chunks {
        // SAFETY: `c` is 4 f32s, readable for 16 bytes; f32/u32 share layout.
        let b = unsafe { vld1q_u32(c.as_ptr().cast::<u32>()) };
        let man = vandq_u32(b, vdupq_n_u32(0x7f_ffff));
        let exp = vandq_u32(vshrq_n_u32::<23>(b), vdupq_n_u32(0xff));
        let sign_zero = vceqzq_u32(vshrq_n_u32::<31>(b));
        let exp_zero = vceqzq_u32(exp);
        let normal = vandq_u32(
            vandq_u32(vceqzq_u32(man), vmvnq_u32(exp_zero)),
            vandq_u32(vmvnq_u32(vceqq_u32(exp, vdupq_n_u32(0xff))), sign_zero),
        );
        let subnormal = vandq_u32(
            vandq_u32(exp_zero, vceqq_u32(man, vdupq_n_u32(0x40_0000))),
            sign_zero,
        );
        acc = vandq_u32(acc, vorrq_u32(normal, subnormal));
    }
    let mut lanes = [0u32; 4];
    // SAFETY: `lanes` is 4 u32s, writable for 16 bytes.
    unsafe { vst1q_u32(lanes.as_mut_ptr(), acc) };
    lanes.iter().all(|&v| v == u32::MAX) && scalar_tail_ue8m0(chunks.remainder())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
fn scales_all_ue8m0_sse2(qscale: &[f32]) -> bool {
    use core::arch::x86_64::*;
    let mut acc = _mm_set1_epi32(-1);
    let mut chunks = qscale.chunks_exact(4);
    for c in &mut chunks {
        // SAFETY: `c` is 4 f32s, readable for 16 bytes; loadu allows any alignment.
        let b = unsafe { _mm_loadu_si128(c.as_ptr().cast::<__m128i>()) };
        let man = _mm_and_si128(b, _mm_set1_epi32(0x7f_ffff));
        let exp = _mm_and_si128(_mm_srli_epi32::<23>(b), _mm_set1_epi32(0xff));
        let sign_zero = _mm_cmpeq_epi32(_mm_srli_epi32::<31>(b), _mm_setzero_si128());
        let exp_zero = _mm_cmpeq_epi32(exp, _mm_setzero_si128());
        let not = |v: __m128i| _mm_xor_si128(v, _mm_set1_epi32(-1));
        let normal = _mm_and_si128(
            _mm_and_si128(_mm_cmpeq_epi32(man, _mm_setzero_si128()), not(exp_zero)),
            _mm_and_si128(not(_mm_cmpeq_epi32(exp, _mm_set1_epi32(0xff))), sign_zero),
        );
        let subnormal = _mm_and_si128(
            _mm_and_si128(exp_zero, _mm_cmpeq_epi32(man, _mm_set1_epi32(0x40_0000))),
            sign_zero,
        );
        acc = _mm_and_si128(acc, _mm_or_si128(normal, subnormal));
    }
    let mut lanes = [0i32; 4];
    // SAFETY: `lanes` is 4 i32s, writable for 16 bytes.
    unsafe { _mm_storeu_si128(lanes.as_mut_ptr().cast::<__m128i>(), acc) };
    lanes.iter().all(|&v| v == -1) && scalar_tail_ue8m0(chunks.remainder())
}

fn scalar_tail_ue8m0(qscale: &[f32]) -> bool {
    qscale.iter().all(|&s| {
        let b = s.to_bits();
        let man = b & 0x7f_ffff;
        let exp = (b >> 23) & 0xff;
        let sign = b >> 31;
        (man == 0 && exp != 0 && exp != 0xff && sign == 0)
            || (exp == 0 && man == 0x40_0000 && sign == 0)
    })
}

fn check_matrix(w_bf16: &[u16], qscale: &[f32], rows: usize, cols: usize) -> Result<()> {
    ensure!(
        cols.is_multiple_of(BLOCK),
        "nemochonk fp8: cols {cols} is not a multiple of {BLOCK}"
    );
    ensure!(
        w_bf16.len() == rows * cols,
        "nemochonk fp8: weights have {} values, expected {rows}x{cols}",
        w_bf16.len()
    );
    ensure!(
        qscale.len() == rows * (cols / BLOCK),
        "nemochonk fp8: qscale has {} values, expected {rows}x{}",
        qscale.len(),
        cols / BLOCK
    );
    check_scales(qscale)
}

/// One weight row against `x` in the §7.2 order: per 32-value block, ascending
/// `j`, then `y += partial * qscale`.
fn block_dot(w_row: &[u16], qs_row: &[f32], x: &[f32]) -> f32 {
    let mut y = 0.0f32;
    for (block, &scale) in qs_row.iter().enumerate() {
        let base = block * BLOCK;
        let mut partial = 0.0f32;
        for j in base..base + BLOCK {
            partial += bf16_to_f32(w_row[j]) * x[j];
        }
        y += partial * scale;
    }
    y
}

fn matvec_into(
    w_bf16: &[u16],
    qscale: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let nb = cols / BLOCK;
    debug_assert_eq!(w_bf16.len(), rows * cols);
    debug_assert_eq!(qscale.len(), rows * nb);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    if rows == 0 {
        return;
    }
    if cols == 0 {
        out.fill(0.0);
        return;
    }
    // Rows are independent and each keeps its own accumulation order.
    crate::core::stage("fp8.matvec", || {
        crate::core::for_each_chunk_mut(out, 4, |g, o| {
            let w = &w_bf16[g * 4 * cols..];
            let qs = &qscale[g * 4 * nb..];
            if o.len() == 4 {
                o.copy_from_slice(&block_dot4(w, qs, x));
            } else {
                for (r, v) in o.iter_mut().enumerate() {
                    *v = block_dot(&w[r * cols..][..cols], &qs[r * nb..][..nb], x);
                }
            }
        });
    });
}

/// Four independent [`block_dot`] chains interleaved: same per-row block order,
/// four accumulators so the f32 dependency chain of one row does not stall.
#[inline]
fn block_dot4(w: &[u16], qs: &[f32], x: &[f32]) -> [f32; 4] {
    let cols = x.len();
    let nb = cols / BLOCK;
    let (w0, w1, w2, w3) = (
        &w[..cols],
        &w[cols..2 * cols],
        &w[2 * cols..3 * cols],
        &w[3 * cols..4 * cols],
    );
    let (s0, s1, s2, s3) = (
        &qs[..nb],
        &qs[nb..2 * nb],
        &qs[2 * nb..3 * nb],
        &qs[3 * nb..4 * nb],
    );
    let mut y = [0.0f32; 4];
    for b in 0..nb {
        let (mut p0, mut p1, mut p2, mut p3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for j in b * BLOCK..(b + 1) * BLOCK {
            let xj = x[j];
            p0 += bf16_to_f32(w0[j]) * xj;
            p1 += bf16_to_f32(w1[j]) * xj;
            p2 += bf16_to_f32(w2[j]) * xj;
            p3 += bf16_to_f32(w3[j]) * xj;
        }
        y[0] += p0 * s0[b];
        y[1] += p1 * s1[b];
        y[2] += p2 * s2[b];
        y[3] += p3 * s3[b];
    }
    y
}

/// `out[r] = sum_b qscale[r,b] * sum_{j in b} bf16(w[r,j]) * x[j]`.
///
/// `w_bf16` is `[rows, cols]` row-major BF16 bits, `qscale` is
/// `[rows, cols/32]` row-major, `x` is `[cols]` and `out` is `[rows]`.
/// `cols == 0` yields zeros and `rows == 0` is a no-op; every `qscale` must be
/// a positive power of two. A NaN in `w` or `x` propagates to its rows.
pub fn block_matvec(
    w_bf16: &[u16],
    qscale: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    check_matrix(w_bf16, qscale, rows, cols)?;
    ensure!(
        x.len() == cols,
        "nemochonk fp8: input has {} values, expected {cols}",
        x.len()
    );
    ensure!(
        out.len() == rows,
        "nemochonk fp8: output has {} slots, expected {rows}",
        out.len()
    );
    matvec_into(w_bf16, qscale, rows, cols, x, out);
    Ok(())
}

/// Batch form of [`block_matvec`]: `x` is `[n, cols]` token-major and `out` is
/// `[n, rows]` token-major, `n = x.len() / cols`.
///
/// Each token's row follows the same accumulation order as [`block_matvec`],
/// so the results are bit-identical to calling it per token.
pub fn block_matmul(
    w_bf16: &[u16],
    qscale: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) -> Result<()> {
    ensure!(cols > 0, "nemochonk fp8: batch matmul needs cols > 0");
    ensure!(
        x.len().is_multiple_of(cols),
        "nemochonk fp8: input has {} values, not a multiple of cols {cols}",
        x.len()
    );
    let n = x.len() / cols;
    ensure!(
        out.len() == n * rows,
        "nemochonk fp8: output has {} slots, expected {n}x{rows}",
        out.len()
    );
    check_matrix(w_bf16, qscale, rows, cols)?;
    for t in 0..n {
        matvec_into(
            w_bf16,
            qscale,
            rows,
            cols,
            &x[t * cols..(t + 1) * cols],
            &mut out[t * rows..(t + 1) * rows],
        );
    }
    Ok(())
}

/// `T` independent [`block_matvec`]s over the same weights: each weight row is
/// read once and drives one accumulator chain per token. Every token's chain
/// is the same block-then-`j` order as [`block_dot`].
pub fn block_matmul_tokens<const T: usize>(
    w_bf16: &[u16],
    qscale: &[f32],
    rows: usize,
    cols: usize,
    xs: &[&[f32]; T],
) -> Result<[Vec<f32>; T]> {
    check_matrix(w_bf16, qscale, rows, cols)?;
    for x in xs {
        ensure!(
            x.len() == cols,
            "nemochonk fp8: input has {} values, expected {cols}",
            x.len()
        );
    }
    let nb = cols / BLOCK;
    // Token-major transpose: `xt[j * T + t] = xs[t][j]`.
    let xt: Vec<f32> = (0..cols)
        .flat_map(|j| (0..T).map(move |t| xs[t][j]))
        .collect();
    let mut out = vec![[0.0f32; T]; rows];
    crate::core::stage("fp8.matvec.tok", || {
        crate::core::for_each_row_mut(&mut out, |r, o| {
            let w_row = &w_bf16[r * cols..(r + 1) * cols];
            let qs_row = &qscale[r * nb..(r + 1) * nb];
            #[cfg(target_arch = "aarch64")]
            {
                if T == 16 {
                    block_dot_t16_neon(w_row, qs_row, &xt, o);
                    return;
                }
            }
            let mut y = [0.0f32; T];
            for (b, &scale) in qs_row.iter().enumerate() {
                let mut p = [0.0f32; T];
                for j in b * BLOCK..(b + 1) * BLOCK {
                    let wj = bf16_to_f32(w_row[j]);
                    for (t, x) in xs.iter().enumerate() {
                        p[t] += wj * x[j];
                    }
                }
                for (t, a) in y.iter_mut().enumerate() {
                    *a += p[t] * scale;
                }
            }
            *o = y;
        });
    });
    Ok(std::array::from_fn(|t| out.iter().map(|a| a[t]).collect()))
}

/// Sixteen token chains as four NEON vectors, one lane per token: the block
/// partial and its `* scale` are the same mul-then-add as [`block_dot`].
#[cfg(target_arch = "aarch64")]
#[inline]
fn block_dot_t16_neon(w_row: &[u16], qs_row: &[f32], xt: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(out.len(), 16);
    debug_assert_eq!(xt.len(), w_row.len() * 16);
    // SAFETY: NEON is baseline on aarch64; every load/store is four in-bounds
    // lanes of `xt` (w_row.len() * 16 long) or of `out` (16 long).
    unsafe {
        let mut y = [
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
        ];
        for (b, &scale) in qs_row.iter().enumerate() {
            let mut p = [
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            ];
            for j in b * BLOCK..(b + 1) * BLOCK {
                let w = vdupq_n_f32(bf16_to_f32(w_row[j]));
                let x = xt[j * 16..].as_ptr();
                for (g, pg) in p.iter_mut().enumerate() {
                    *pg = vaddq_f32(*pg, vmulq_f32(w, vld1q_f32(x.add(4 * g))));
                }
            }
            let s = vdupq_n_f32(scale);
            for (g, yg) in y.iter_mut().enumerate() {
                *yg = vaddq_f32(*yg, vmulq_f32(p[g], s));
            }
        }
        let p = out.as_mut_ptr();
        for (g, yg) in y.into_iter().enumerate() {
            vst1q_f32(p.add(4 * g), yg);
        }
    }
}

/// [`block_dot_t16_neon`] on full f32 weights: the same per-block, per-`j`
/// accumulation order with separate mul/add, loading the weights directly
/// instead of widening BF16 bits.
#[cfg(target_arch = "aarch64")]
fn block_dot_t16_f32_neon(w_row: &[f32], qs_row: &[f32], xt: &[f32], out: &mut [f32]) {
    use std::arch::aarch64::*;
    debug_assert_eq!(out.len(), 16);
    debug_assert_eq!(xt.len(), w_row.len() * 16);
    // SAFETY: NEON is baseline on aarch64; every load/store is four in-bounds
    // lanes of `xt` (w_row.len() * 16 long) or of `out` (16 long).
    unsafe {
        let mut y = [
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
            vdupq_n_f32(0.0),
        ];
        for (b, &scale) in qs_row.iter().enumerate() {
            let mut p = [
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
                vdupq_n_f32(0.0),
            ];
            for j in b * BLOCK..(b + 1) * BLOCK {
                let w = vdupq_n_f32(w_row[j]);
                let x = xt[j * 16..].as_ptr();
                for (g, pg) in p.iter_mut().enumerate() {
                    *pg = vaddq_f32(*pg, vmulq_f32(w, vld1q_f32(x.add(4 * g))));
                }
            }
            let s = vdupq_n_f32(scale);
            for (g, yg) in y.iter_mut().enumerate() {
                *yg = vaddq_f32(*yg, vmulq_f32(p[g], s));
            }
        }
        let p = out.as_mut_ptr();
        for (g, yg) in y.into_iter().enumerate() {
            vst1q_f32(p.add(4 * g), yg);
        }
    }
}

/// Round-to-nearest-even f32 to BF16 bits (NaN maps to the canonical 0x7FC0):
/// the load-time rounding of the legacy BF16-expanded FP8 weights
/// (`NEMO_FP8_LEGACY_BF16=1`) and of native-BF16 loader paths.
pub(crate) fn to_bf16(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7FC0;
    }
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    ((bits.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

/// Whether dense projections fall back to the legacy load-time BF16 expansion
/// (`NEMO_FP8_LEGACY_BF16=1`). The default keeps the packed Q6_K rows and dots
/// them through the fused kernel at full f32 dequant precision (bit-identical
/// weight values to the reference dequant); the legacy path rounds every
/// weight to BF16 first.
pub fn fp8_legacy_bf16() -> bool {
    static LEGACY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *LEGACY.get_or_init(|| {
        matches!(
            std::env::var("NEMO_FP8_LEGACY_BF16").as_deref(),
            Ok("1") | Ok("true") | Ok("on")
        )
    })
}

/// Front-end of the Q6_K group decode: the 16 quantized values as f32
/// vectors and the group scale `t = d * sc`. Shared by the BF16-rounded
/// ([`q6k_group_bf16`]) and unrounded ([`q6k_group_f32`]) decode variants.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn q6k_group_raw(
    row: *const u8,
    c: usize,
    g: usize,
    d: f32,
) -> ([std::arch::aarch64::float32x4_t; 4], f32) {
    use std::arch::aarch64::*;
    let blk = row.add(c * 210);
    let half = g / 8;
    let gg = g % 8;
    let l = (gg % 2) * 16;
    let k = gg / 2;
    // SAFETY: group geometry keeps every load inside the row's 210-byte block.
    let ql = vld1q_u8(blk.add(64 * half + l + if k % 2 == 1 { 32 } else { 0 }));
    let qh = vld1q_u8(blk.add(128 + 32 * half + l));
    let nib = if k < 2 {
        vandq_u8(ql, vdupq_n_u8(0xF))
    } else {
        vshrq_n_u8::<4>(ql)
    };
    let hi = vandq_u8(vshlq_u8(qh, vdupq_n_s8(-((2 * k) as i8))), vdupq_n_u8(3));
    let q = vorrq_u8(nib, vshlq_n_u8(hi, 4));
    let qi = vsubq_s8(vreinterpretq_s8_u8(q), vdupq_n_s8(32));
    let lo16 = vmovl_s8(vget_low_s8(qi));
    let hi16 = vmovl_s8(vget_high_s8(qi));
    let qf = [
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))),
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))),
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))),
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))),
    ];
    // SAFETY: the scale byte is inside the block; i8 -> f32 is exact.
    let sc = unsafe { *blk.add(192 + g) } as i8 as f32;
    (qf, d * sc)
}

/// Sixteen elements of one Q6_K row (group `g` of 256-block `c`) dequantized
/// to full f32 precision: the same `round(round(d * sc) * q)` chain as the
/// scalar Q6_K decoder (two separate multiplies, no FMA), so every value is
/// bit-identical to the reference dequant. Non-finite super-scales propagate
/// naturally, as in the reference.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn q6k_group_f32(
    row: *const u8,
    c: usize,
    g: usize,
    d: f32,
) -> [std::arch::aarch64::float32x4_t; 4] {
    use std::arch::aarch64::*;
    let (qf, t) = q6k_group_raw(row, c, g, d);
    let mut w = [vdupq_n_f32(0.0); 4];
    for i in 0..4 {
        w[i] = vmulq_n_f32(qf[i], t);
    }
    w
}

/// 4x4 f32 transpose: input vectors are four rows of four consecutive
/// columns, results hold one column across the four rows.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn transpose4x4_f32(
    a: std::arch::aarch64::float32x4_t,
    b: std::arch::aarch64::float32x4_t,
    c: std::arch::aarch64::float32x4_t,
    d: std::arch::aarch64::float32x4_t,
) -> [std::arch::aarch64::float32x4_t; 4] {
    use std::arch::aarch64::*;
    let t0 = vtrn1q_f32(a, b);
    let t1 = vtrn2q_f32(a, b);
    let t2 = vtrn1q_f32(c, d);
    let t3 = vtrn2q_f32(c, d);
    [
        vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)),
        vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)),
        vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)),
        vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)),
    ]
}

/// Four Q6_K rows against one activation over the transposed row-lane dot:
/// per row, per 32-input block, the partial sums `w * x` in ascending `j`
/// with separate mul/add roundings on the full f32 dequantized weights (the
/// same accumulation order as [`block_dot4`], without its BF16 weight round),
/// then `y += partial` (unit block scales, `p * 1.0` is `p` exactly). The
/// per-column products come from a register 4x4 transpose, so the four rows
/// share one row-lane accumulator vector (lane r is row r's chain). Rows past
/// `nrows` decode as zero vectors; their lanes are discarded by the caller.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fused_dot4_q6k(
    rows: &[*const u8; 4],
    nrows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32; 4],
) {
    use std::arch::aarch64::*;
    let mut y = vdupq_n_f32(0.0);
    let xp = x.as_ptr();
    for c in 0..cols / 256 {
        let mut d = [0.0f32; 4];
        for r in 0..nrows {
            // SAFETY: the f16 super scale sits at bytes 208..210 of the block.
            let b = unsafe { rows[r].add(c * 210) };
            d[r] =
                half::f16::from_le_bytes([unsafe { *b.add(208) }, unsafe { *b.add(209) }]).to_f32();
        }
        for fb in 0..8 {
            let mut p = vdupq_n_f32(0.0);
            for gg in 0..2 {
                let g = fb * 2 + gg;
                let mut w = [[vdupq_n_f32(0.0); 4]; 4];
                for r in 0..nrows {
                    // SAFETY: row pointers are valid for their row bytes.
                    w[r] = unsafe { q6k_group_f32(rows[r], c, g, d[r]) };
                }
                for i in 0..4 {
                    // SAFETY: `x` has `cols` values; the index stays in range.
                    let xv = unsafe { vld1q_f32(xp.add(c * 256 + fb * 32 + gg * 16 + i * 4)) };
                    let t = transpose4x4_f32(w[0][i], w[1][i], w[2][i], w[3][i]);
                    p = vaddq_f32(p, vmulq_laneq_f32::<0>(t[0], xv));
                    p = vaddq_f32(p, vmulq_laneq_f32::<1>(t[1], xv));
                    p = vaddq_f32(p, vmulq_laneq_f32::<2>(t[2], xv));
                    p = vaddq_f32(p, vmulq_laneq_f32::<3>(t[3], xv));
                }
            }
            y = vaddq_f32(y, p);
        }
    }
    // SAFETY: `out` holds four f32 slots.
    unsafe { vst1q_f32(out.as_mut_ptr(), y) };
}

/// Decode one Q6_K row to full f32 dequant precision (bit-identical values to
/// the reference dequant), for the scratch-fed token path and tests.
fn q6k_row_to_f32(row: &[u8], cols: usize, out: &mut [f32]) {
    debug_assert_eq!(row.len(), cols / 256 * 210);
    debug_assert_eq!(out.len(), cols);
    #[cfg(target_arch = "aarch64")]
    {
        use std::arch::aarch64::*;
        // SAFETY: NEON is baseline on aarch64; group geometry keeps loads in
        // the row's blocks and stores in `out`.
        unsafe {
            for c in 0..cols / 256 {
                let b = row.as_ptr().add(c * 210);
                let d = half::f16::from_le_bytes([*b.add(208), *b.add(209)]).to_f32();
                for g in 0..16 {
                    let w = q6k_group_f32(row.as_ptr(), c, g, d);
                    for (i, wv) in w.iter().enumerate() {
                        vst1q_f32(out.as_mut_ptr().add(c * 256 + g * 16 + i * 4), *wv);
                    }
                }
            }
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        lm_loader::ggml::dequant(crate::quant::GgmlType::Q6K, row, out).expect("Q6_K row dequant");
    }
}

/// Fused Q6_K block matvec at full f32 dequant precision: streams the packed
/// Q6_K rows (210 bytes per 256 columns) and dots them in the [`block_dot`]
/// accumulation order on the unrounded dequantized values (unit block
/// scales), instead of the legacy load-time BF16 expansion.
pub fn fused_block_matvec_q6k(data: &[u8], rows: usize, cols: usize, x: &[f32], out: &mut [f32]) {
    let row_bytes = cols / 256 * 210;
    debug_assert_eq!(data.len(), rows * row_bytes);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    #[cfg(target_arch = "aarch64")]
    {
        crate::core::stage("fp8.matvec", || {
            crate::core::for_each_chunk_mut(out, 4, |g, o| {
                let base = g * 4;
                let n = o.len().min(4);
                let mut rp = [std::ptr::null(); 4];
                for (r, p) in rp.iter_mut().enumerate().take(n) {
                    *p = data.as_ptr().wrapping_add((base + r) * row_bytes);
                }
                let mut o4 = [0.0f32; 4];
                // SAFETY: NEON is baseline on aarch64; `rp[..n]` point at
                // in-bounds rows and `x`/`o4` match `cols`.
                unsafe {
                    fused_dot4_q6k(&rp, n, cols, x, &mut o4);
                }
                o.copy_from_slice(&o4[..o.len()]);
            });
        });
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        fused_block_matvec_q6k_scalar(data, rows, cols, x, out);
    }
}

/// Scalar reference and non-aarch64 fallback of [`fused_block_matvec_q6k`]:
/// the plain `dequant -> block_dot order on f32 values` chain per row.
fn fused_block_matvec_q6k_scalar(
    data: &[u8],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
) {
    let row_bytes = cols / 256 * 210;
    let mut f = vec![0.0f32; cols];
    for r in 0..rows {
        lm_loader::ggml::dequant(
            crate::quant::GgmlType::Q6K,
            &data[r * row_bytes..(r + 1) * row_bytes],
            &mut f,
        )
        .expect("Q6_K row dequant");
        out[r] = block_dot_f32(&f, x);
    }
}

/// [`block_dot`] on full f32 weights with unit block scales: per 32-input
/// block the partial sums in ascending `j` with separate mul/add roundings,
/// then `y += partial`.
fn block_dot_f32(w_row: &[f32], x: &[f32]) -> f32 {
    debug_assert_eq!(w_row.len(), x.len());
    debug_assert_eq!(w_row.len() % BLOCK, 0);
    let mut y = 0.0f32;
    for base in (0..w_row.len()).step_by(BLOCK) {
        let mut partial = 0.0f32;
        for j in base..base + BLOCK {
            partial += w_row[j] * x[j];
        }
        y += partial;
    }
    y
}

/// Token-batched fused Q6_K matvec at full f32 dequant precision: decodes
/// each row to an f32 thread-local scratch (bit-identical values to the
/// reference dequant) and runs the token dot in the [`block_matmul_tokens`]
/// accumulation order on the unrounded values, so DRAM traffic is the packed
/// Q6_K bytes (the scratch stays in cache).
pub fn fused_block_matmul_tokens_q6k<const T: usize>(
    data: &[u8],
    rows: usize,
    cols: usize,
    xs: &[&[f32]; T],
) -> Result<[Vec<f32>; T]> {
    for x in xs {
        ensure!(
            x.len() == cols,
            "nemochonk fp8: input has {} values, expected {cols}",
            x.len()
        );
    }
    let nb = cols / BLOCK;
    let row_bytes = cols / 256 * 210;
    debug_assert_eq!(data.len(), rows * row_bytes);
    let xt: Vec<f32> = (0..cols)
        .flat_map(|j| (0..T).map(move |t| xs[t][j]))
        .collect();
    let qs = vec![1.0f32; nb];
    let mut out = vec![[0.0f32; T]; rows];
    crate::core::stage("fp8.matvec.tok", || {
        crate::core::for_each_row_mut(&mut out, |r, o| {
            with_f32_scratch(cols, |wbuf| {
                q6k_row_to_f32(&data[r * row_bytes..(r + 1) * row_bytes], cols, wbuf);
                #[cfg(target_arch = "aarch64")]
                if T == 16 {
                    block_dot_t16_f32_neon(wbuf, &qs, &xt, &mut o[..]);
                    return;
                }
                let mut y = [0.0f32; T];
                for (b, &scale) in qs.iter().enumerate() {
                    let mut p = [0.0f32; T];
                    for j in b * BLOCK..(b + 1) * BLOCK {
                        let wj = wbuf[j];
                        for (t, x) in xs.iter().enumerate() {
                            p[t] += wj * x[j];
                        }
                    }
                    for (t, a) in y.iter_mut().enumerate() {
                        *a += p[t] * scale;
                    }
                }
                *o = y;
            });
        });
    });
    Ok(std::array::from_fn(|t| out.iter().map(|a| a[t]).collect()))
}

thread_local! {
    static F32_SCRATCH: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn with_f32_scratch<R>(len: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    F32_SCRATCH.with(|cell| {
        let mut buf = cell.borrow_mut();
        if buf.len() < len {
            buf.resize(len, 0.0);
        }
        f(&mut buf[..len])
    })
}

/// One FP8 block-scaled projection: BF16 weights `[rows, cols]` and a UE8M0
/// scale per 32-input block `[rows, cols/32]`.
#[derive(Debug, Clone)]
pub struct Fp8Block {
    w: Vec<u16>,
    qscale: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Fp8Block {
    /// Validates the shapes and that every scale is a positive power of two.
    pub fn new(w_bf16: &[u16], qscale: &[f32], rows: usize, cols: usize) -> Result<Self> {
        check_matrix(w_bf16, qscale, rows, cols)?;
        Ok(Self {
            w: w_bf16.to_vec(),
            qscale: qscale.to_vec(),
            rows,
            cols,
        })
    }

    /// Batch matmul; see [`block_matmul`].
    pub fn matmul(&self, x: &[f32], out: &mut [f32]) -> Result<()> {
        block_matmul(&self.w, &self.qscale, self.rows, self.cols, x, out)
    }
}

impl LinearOp for Fp8Block {
    fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    fn dot(&self, row: usize, x: &[f32]) -> Result<f32> {
        ensure!(
            row < self.rows,
            "nemochonk fp8: row {row} out of bounds ({} rows)",
            self.rows
        );
        ensure!(
            x.len() == self.cols,
            "nemochonk fp8: input has {} values, expected {}",
            x.len(),
            self.cols
        );
        let nb = self.cols / BLOCK;
        Ok(block_dot(
            &self.w[row * self.cols..(row + 1) * self.cols],
            &self.qscale[row * nb..(row + 1) * nb],
            x,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemochonk::selftest::{Dump, Tolerance, compare};

    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }

        /// Uniform in `[-1, 1)`.
        fn f32(&mut self) -> f32 {
            (self.next_u32() as f64 / u32::MAX as f64) as f32 * 2.0 - 1.0
        }
    }

    /// Dequant-then-dot in f64: `wq[r,j] = bf16(w[r,j]) * qs[r, j/32]`.
    fn reference_f64(w: &[u16], qs: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f64> {
        let nb = cols / BLOCK;
        let mut y = vec![0.0f64; rows];
        for (r, yr) in y.iter_mut().enumerate() {
            for j in 0..cols {
                let wq =
                    f64::from(bf16_to_f32(w[r * cols + j])) * f64::from(qs[r * nb + j / BLOCK]);
                *yr += wq * f64::from(x[j]);
            }
        }
        y
    }

    fn assert_close(name: &str, ours: &[f32], reference: &[f64], tol: Tolerance) {
        let ours = [Dump {
            step: 0,
            name: name.into(),
            data: ours.to_vec(),
        }];
        let reference = [Dump {
            step: 0,
            name: name.into(),
            data: reference.iter().map(|&v| v as f32).collect(),
        }];
        let report = compare(&ours, &reference, tol);
        assert!(report.ok(), "{report}");
    }

    #[test]
    fn e4m3_decodes_ocp_values() {
        let cases: &[(u8, f32)] = &[
            (0x00, 0.0),
            (0x01, 1.0 / 512.0),
            (0x07, 7.0 / 512.0),
            (0x08, 1.0 / 64.0),
            (0x0f, 1.875 / 64.0),
            (0x38, 1.0),
            (0x3f, 1.875),
            (0x40, 2.0),
            (0x7e, 448.0),
            (0x80, -0.0),
            (0xc0, -2.0),
            (0xfe, -448.0),
        ];
        for &(b, want) in cases {
            assert_eq!(e4m3_to_f32(b).to_bits(), want.to_bits(), "byte {b:#04x}");
        }
        for b in [0x7f, 0xff] {
            assert!(e4m3_to_f32(b).is_nan(), "byte {b:#04x}");
        }
        // Every finite byte agrees with the OCP formula in f64.
        for b in 0..=255u8 {
            if b & 0x7f == 0x7f {
                continue;
            }
            let exp = ((b >> 3) & 0xf) as i32;
            let man = (b & 7) as f64;
            let mag = if exp == 0 {
                man * 2f64.powi(-9)
            } else {
                (1.0 + man / 8.0) * 2f64.powi(exp - 7)
            };
            let want = if b & 0x80 != 0 { -mag } else { mag };
            assert_eq!(f64::from(e4m3_to_f32(b)), want, "byte {b:#04x}");
        }
    }

    #[test]
    fn bf16_is_the_upper_half_of_f32() {
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xbf80), -1.0);
        assert_eq!(bf16_to_f32(0x0000), 0.0);
        let mut rng = Lcg::new(3);
        for _ in 0..1000 {
            let v = rng.f32() * 1000.0;
            let round = bf16_to_f32(to_bf16(v));
            assert!((round - v).abs() <= v.abs() * (1.0 / 256.0) + 1e-30);
        }
    }

    #[test]
    fn ue8m0_scales_are_positive_powers_of_two() {
        for s in [
            1.0f32,
            0.5,
            2.0,
            2f32.powi(-71),
            2f32.powi(127),
            2f32.powi(-127),
        ] {
            assert!(is_ue8m0_scale(s), "{s}");
        }
        for s in [0.0f32, -0.0, -1.0, -2.0, 3.0, 0.75, f32::NAN, f32::INFINITY] {
            assert!(!is_ue8m0_scale(s), "{s}");
        }
        // Only 2^-127 is a subnormal UE8M0 scale; smaller powers of two cannot
        // come from a byte.
        for s in [2f32.powi(-128), 2f32.powi(-140), 2f32.powi(-149)] {
            assert!(!is_ue8m0_scale(s), "{s}");
        }
    }

    #[test]
    fn fast_scale_scan_agrees_with_the_scalar_predicate() {
        // The fast predicate only inspects sign, exponent and two mantissa
        // values, so sweep every sign/exponent against the mantissa classes
        // that decide the outcome, then random bit patterns.
        let mut cases: Vec<f32> = Vec::new();
        for sign in [0u32, 1] {
            for exp in 0..0x100u32 {
                for man in [0u32, 1, 0x40_0000, 0x40_0001, 0x7f_ffff] {
                    cases.push(f32::from_bits((sign << 31) | (exp << 23) | man));
                }
            }
        }
        let mut rng = Lcg::new(11);
        for _ in 0..100_000 {
            cases.push(f32::from_bits(rng.next_u32()));
        }
        for (i, &s) in cases.iter().enumerate() {
            assert_eq!(
                scales_all_ue8m0(std::slice::from_ref(&s)),
                is_ue8m0_scale(s),
                "case {i}: bits {:#010x}",
                s.to_bits()
            );
        }
        // A slice passes only when every element passes.
        let good: Vec<f32> = (0..64).map(|i| 2f32.powi(i % 8 - 4)).collect();
        assert!(scales_all_ue8m0(&good));
        let mut bad = good.clone();
        bad[37] = 0.75;
        assert!(!scales_all_ue8m0(&bad));
        assert!(check_scales(&good).is_ok());
        assert!(check_scales(&bad).is_err());
        assert!(scales_all_ue8m0(&[]));
    }

    #[test]
    fn matvec_matches_f64_dequant_then_dot() {
        let mut rng = Lcg::new(7);
        let (rows, cols) = (5, 96);
        let nb = cols / BLOCK;
        let w: Vec<u16> = (0..rows * cols).map(|_| to_bf16(rng.f32() * 4.0)).collect();
        let qs: Vec<f32> = (0..rows * nb)
            .map(|i| 2f32.powi(-((i % 9) as i32) - 1))
            .collect();
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let mut out = vec![0.0f32; rows];
        block_matvec(&w, &qs, rows, cols, &x, &mut out).unwrap();
        assert_close(
            "fp8.matvec",
            &out,
            &reference_f64(&w, &qs, rows, cols, &x),
            Tolerance::QUANTIZED_DOT,
        );
    }

    #[test]
    fn block_scale_applies_to_its_own_block_only() {
        let mut rng = Lcg::new(11);
        let (rows, cols) = (3, 64);
        let w: Vec<u16> = (0..rows * cols).map(|_| to_bf16(rng.f32())).collect();
        // x lives in the second block only: the first partial is exactly zero.
        let mut x = vec![0.0f32; cols];
        for v in &mut x[BLOCK..] {
            *v = rng.f32();
        }
        let qs_one = vec![1.0f32; rows * 2];
        let qs_scaled: Vec<f32> = (0..rows * 2)
            .map(|i| if i % 2 == 1 { 4.0 } else { 1.0 })
            .collect();
        let mut y_one = vec![0.0f32; rows];
        let mut y_scaled = vec![0.0f32; rows];
        block_matvec(&w, &qs_one, rows, cols, &x, &mut y_one).unwrap();
        block_matvec(&w, &qs_scaled, rows, cols, &x, &mut y_scaled).unwrap();
        for r in 0..rows {
            assert_ne!(y_one[r], 0.0);
            // A power-of-two scale multiply is exact.
            assert_eq!(y_scaled[r], y_one[r] * 4.0, "row {r}");
        }
    }

    #[test]
    fn unit_qscale_matches_plain_bf16_dot() {
        let mut rng = Lcg::new(13);
        let (rows, cols) = (2, 512);
        let w: Vec<u16> = (0..rows * cols).map(|_| to_bf16(rng.f32() * 2.0)).collect();
        let qs = vec![1.0f32; rows * (cols / BLOCK)];
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let mut out = vec![0.0f32; rows];
        block_matvec(&w, &qs, rows, cols, &x, &mut out).unwrap();
        for r in 0..rows {
            let mut plain = 0.0f32;
            for j in 0..cols {
                plain += bf16_to_f32(w[r * cols + j]) * x[j];
            }
            let rel = (out[r] - plain).abs() / plain.abs().max(1e-12);
            assert!(rel <= 1e-6, "row {r}: {} vs {plain} (rel {rel})", out[r]);
        }
    }

    #[test]
    fn batch_matches_per_token_matvec() {
        let mut rng = Lcg::new(17);
        let (rows, cols, n) = (4, 64, 3);
        let w: Vec<u16> = (0..rows * cols).map(|_| to_bf16(rng.f32())).collect();
        let qs: Vec<f32> = (0..rows * 2).map(|i| 2f32.powi(-(i as i32 % 5))).collect();
        let x: Vec<f32> = (0..n * cols).map(|_| rng.f32()).collect();
        let mut batched = vec![0.0f32; n * rows];
        block_matmul(&w, &qs, rows, cols, &x, &mut batched).unwrap();
        for t in 0..n {
            let mut one = vec![0.0f32; rows];
            block_matvec(&w, &qs, rows, cols, &x[t * cols..(t + 1) * cols], &mut one).unwrap();
            assert_eq!(one, batched[t * rows..(t + 1) * rows], "token {t}");
        }
    }

    #[test]
    fn fp8_block_implements_linear_op() {
        let mut rng = Lcg::new(19);
        let (rows, cols) = (3, 96);
        let w: Vec<u16> = (0..rows * cols).map(|_| to_bf16(rng.f32())).collect();
        let qs: Vec<f32> = (0..rows * 3).map(|i| 2f32.powi(-(i as i32 % 4))).collect();
        let x: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
        let op = Fp8Block::new(&w, &qs, rows, cols).unwrap();
        assert_eq!(op.shape(), (rows, cols));
        let mut out = vec![0.0f32; rows];
        op.matvec(&x, &mut out).unwrap();
        for r in 0..rows {
            assert_eq!(out[r], op.dot(r, &x).unwrap(), "row {r}");
        }
        let mut batched = vec![0.0f32; 2 * rows];
        op.matmul(&[x.clone(), x.clone()].concat(), &mut batched)
            .unwrap();
        assert_eq!(&batched[..rows], &out[..]);
        assert!(op.dot(rows, &x).is_err());
        assert!(op.dot(0, &x[..cols - 1]).is_err());
        assert!(op.matvec(&x[..cols - 1], &mut out).is_err());
        assert!(op.matvec(&x, &mut out[..rows - 1]).is_err());
    }

    #[test]
    fn rejects_bad_shapes_and_scales() {
        let w = vec![to_bf16(1.0); 2 * BLOCK];
        let qs = vec![1.0f32; 2];
        let x = vec![1.0f32; BLOCK];
        let mut out = vec![0.0f32; 2];
        assert!(block_matvec(&w, &qs, 2, BLOCK, &x, &mut out).is_ok());

        // K not a multiple of 32, wrong operand lengths, wrong weight sizes.
        assert!(block_matvec(&w, &qs, 2, BLOCK - 1, &x[..BLOCK - 1], &mut out).is_err());
        assert!(block_matvec(&w, &qs, 2, BLOCK, &x[..BLOCK - 1], &mut out).is_err());
        assert!(block_matvec(&w, &qs, 2, BLOCK, &x, &mut out[..1]).is_err());
        assert!(block_matvec(&w[..1], &qs, 2, BLOCK, &x, &mut out).is_err());
        assert!(block_matvec(&w, &qs[..1], 2, BLOCK, &x, &mut out).is_err());

        // A scale that is not a positive power of two is rejected.
        for bad in [0.0f32, -1.0, 3.0, f32::NAN] {
            let qs = vec![bad; 2];
            assert!(block_matvec(&w, &qs, 2, BLOCK, &x, &mut out).is_err());
            assert!(Fp8Block::new(&w, &qs, 2, BLOCK).is_err());
        }

        // Empty shapes: rows == 0 is a no-op, cols == 0 yields zeros.
        assert!(block_matvec(&[], &[], 0, BLOCK, &x, &mut []).is_ok());
        let mut zeros = vec![1.0f32; 2];
        block_matvec(&[], &[], 2, 0, &[], &mut zeros).unwrap();
        assert_eq!(zeros, [0.0, 0.0]);

        // The batch form needs a non-zero cols to infer the token count.
        assert!(block_matmul(&[], &[], 0, 0, &[], &mut []).is_err());
        assert!(block_matmul(&w, &qs, 2, BLOCK, &x, &mut out).is_ok());
        assert!(block_matmul(&w, &qs, 2, BLOCK, &x, &mut out[..1]).is_err());
    }

    #[test]
    fn nan_input_propagates() {
        let w = vec![to_bf16(1.0); BLOCK];
        let qs = vec![1.0f32];
        let mut x = vec![0.0f32; BLOCK];
        x[5] = f32::NAN;
        let mut out = [0.0f32];
        block_matvec(&w, &qs, 1, BLOCK, &x, &mut out).unwrap();
        assert!(out[0].is_nan());
    }

    /// Synthetic Q6_K rows (`rows` x `cols`, `cols` a multiple of 256):
    /// random quants, high bits and scale bytes, with each 256-block's f16
    /// super-scale taken from `d_bits` (raw f16 bits, cycling).
    fn q6k_fixture(lcg: &mut Lcg, rows: usize, cols: usize, d_bits: &[u16]) -> Vec<u8> {
        let blocks = rows * (cols / 256);
        let mut data = vec![0u8; blocks * 210];
        for (i, b) in data.chunks_exact_mut(210).enumerate() {
            for x in &mut b[..208] {
                *x = lcg.next_u32() as u8;
            }
            b[208..210].copy_from_slice(&d_bits[i % d_bits.len()].to_le_bytes());
        }
        data
    }

    fn assert_bits_eq(want: &[f32], got: &[f32], what: &str) {
        for (i, (a, b)) in want.iter().zip(got).enumerate() {
            if a.is_nan() || b.is_nan() {
                assert!(
                    a.is_nan() && b.is_nan(),
                    "{what} element {i}: {a:?} vs {b:?}"
                );
            } else {
                assert_eq!(a.to_bits(), b.to_bits(), "{what} element {i}: {a} vs {b}");
            }
        }
    }

    #[test]
    fn fused_q6k_matvec_matches_f32_reference() {
        let mut lcg = Lcg::new(0x5EED);
        // Finite super-scales (including signed zero, the f16 extremes and a
        // subnormal) plus the raw f16 NaN and infinity encodings.
        let d_bits: Vec<u16> = [
            0.0137f32, -0.0031, 0.0, -0.0, 1.0, 65504.0, 6.1e-5, 5.96e-8, 123.25,
        ]
        .iter()
        .map(|&v| half::f16::from_f32(v).to_bits())
        .chain([0x7E00u16, 0x7C00, 0xFC00])
        .collect();
        let (rows, cols) = (7, 512);
        let data = q6k_fixture(&mut lcg, rows, cols, &d_bits);
        let x: Vec<f32> = (0..cols).map(|_| lcg.f32()).collect();

        // Reference: the reference dequant per row, then the block_dot
        // accumulation order on the unrounded f32 values.
        let row_bytes = cols / 256 * 210;
        let mut want = vec![0.0f32; rows];
        let mut f = vec![0.0f32; cols];
        for r in 0..rows {
            lm_loader::ggml::dequant(
                crate::quant::GgmlType::Q6K,
                &data[r * row_bytes..(r + 1) * row_bytes],
                &mut f,
            )
            .unwrap();
            want[r] = block_dot_f32(&f, &x);
        }
        let mut got = vec![0.0f32; rows];
        fused_block_matvec_q6k(&data, rows, cols, &x, &mut got);
        assert_bits_eq(&want, &got, "fused matvec");

        // A full two-chunk row count exercises the kernel without tails.
        let (rows8, cols8) = (8, 512);
        let data8 = q6k_fixture(&mut lcg, rows8, cols8, &d_bits);
        let x8: Vec<f32> = (0..cols8).map(|_| lcg.f32()).collect();
        let mut want8 = vec![0.0f32; rows8];
        let mut f8 = vec![0.0f32; cols8];
        for r in 0..rows8 {
            lm_loader::ggml::dequant(
                crate::quant::GgmlType::Q6K,
                &data8[r * (cols8 / 256 * 210)..(r + 1) * (cols8 / 256 * 210)],
                &mut f8,
            )
            .unwrap();
            want8[r] = block_dot_f32(&f8, &x8);
        }
        let mut got8 = vec![0.0f32; rows8];
        fused_block_matvec_q6k(&data8, rows8, cols8, &x8, &mut got8);
        assert_bits_eq(&want8, &got8, "fused matvec rows8");

        // The row decode feeding the token path must match the reference
        // dequant element-wise, bit for bit.
        let mut got_row = vec![0.0f32; cols];
        let mut ref_row = vec![0.0f32; cols];
        for r in 0..rows {
            let row = &data[r * row_bytes..(r + 1) * row_bytes];
            q6k_row_to_f32(row, cols, &mut got_row);
            lm_loader::ggml::dequant(crate::quant::GgmlType::Q6K, row, &mut ref_row).unwrap();
            assert_bits_eq(&ref_row, &got_row, "row decode");
        }
    }

    #[test]
    fn fused_q6k_tokens_match_f32_reference() {
        let mut lcg = Lcg::new(0xC0FFEE);
        let d_bits: Vec<u16> = [0.0137f32, -2.5, 0.0, 1.0]
            .iter()
            .map(|&v| half::f16::from_f32(v).to_bits())
            .chain([0x7E00u16, 0x7C00])
            .collect();
        let (rows, cols) = (5, 256);
        let data = q6k_fixture(&mut lcg, rows, cols, &d_bits);
        let xs: Vec<Vec<f32>> = (0..16)
            .map(|_| (0..cols).map(|_| lcg.f32()).collect())
            .collect();
        let refs: Vec<&[f32]> = xs.iter().map(|v| v.as_slice()).collect();

        // Reference: reference-dequantized f32 rows through the
        // block_matmul_tokens accumulation order (per 32-block, per j,
        // separate mul/add into per-token partials, then y += partial*scale),
        // returned per token like the kernel's output.
        let row_bytes = cols / 256 * 210;
        let nb = cols / BLOCK;
        let mut w = vec![0.0f32; rows * cols];
        for r in 0..rows {
            lm_loader::ggml::dequant(
                crate::quant::GgmlType::Q6K,
                &data[r * row_bytes..(r + 1) * row_bytes],
                &mut w[r * cols..(r + 1) * cols],
            )
            .unwrap();
        }
        let reference = |xs: &[&[f32]]| -> Vec<Vec<f32>> {
            (0..xs.len())
                .map(|t| {
                    (0..rows)
                        .map(|r| {
                            let mut y = 0.0f32;
                            for b in 0..nb {
                                let mut p = 0.0f32;
                                for j in b * BLOCK..(b + 1) * BLOCK {
                                    p += w[r * cols + j] * xs[t][j];
                                }
                                y += p;
                            }
                            y
                        })
                        .collect()
                })
                .collect()
        };

        let want16 = reference(&refs[..16]);
        let got16 =
            fused_block_matmul_tokens_q6k::<16>(&data, rows, cols, refs[..16].try_into().unwrap())
                .unwrap();
        for t in 0..16 {
            assert_bits_eq(&want16[t], &got16[t], "tokens T=16");
        }

        // The scalar token fallback (T != 16) against the same reference.
        let want4 = reference(&refs[..4]);
        let got4 =
            fused_block_matmul_tokens_q6k::<4>(&data, rows, cols, refs[..4].try_into().unwrap())
                .unwrap();
        for t in 0..4 {
            assert_bits_eq(&want4[t], &got4[t], "tokens T=4");
        }
    }
}
