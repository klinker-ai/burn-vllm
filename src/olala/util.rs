//! Shared GGUF weight helpers for the Olala CPU forward lanes.
//!
//! Convention: GGUF `dims[0]` is contiguous, so a 2-D tensor with `dims = [cols,
//! rows]` is row-major with `rows` output rows of `cols` elements. 3-D expert stacks
//! have `dims = [cols, rows, n_expert]`; expert `e` occupies rows `e*rows..(e+1)*rows`.
//! Every dot is exact f32 dequant followed by a **single** f32 accumulator per
//! output row, matching the summation order used by the reference CPU port -
//! with one deliberate exception: on AArch64 the batched matvecs dot a
//! quantized activation for Q8_0, Q6_K and Q5_K weights (see
//! [`q8_batch_enabled`]), which changes the arithmetic for those types only.
//!
//! Fused dequant+dot is the default for F32/F16/BF16/Q8_0/Q6_K: it skips the
//! dequant-to-scratch round trip without changing any rounding or summation
//! order. Set `OLALA_NO_FUSED_DOTS=1` for A/B against the old path. All other
//! types keep the old path.
//!
//! The default AArch64 fused path uses one four-wide f32 accumulator over K
//! with a horizontal sum at the end (including Q6_K and Q5_K). It changes the
//! reduction order (so it is **not** bit-identical to the reference) but passes
//! all BF16 oracle gates. `OLALA_NO_FAST_DOTS=1` restores the bit-exact scalar
//! path for A/B; `OLALA_NO_Q5K_NEON=1` does the same for Q5_K alone.

// Public helpers for the P2 mixer/MoE lanes; the P1 binary itself only validates.
#![allow(dead_code)]

use crate::{
    olala::q8dots,
    quant::{self, GgmlType},
};
use anyhow::{Result, ensure};
use half::f16;
use lm_loader::gguf::{Gguf, TensorInfo};
use rayon::prelude::*;
use std::sync::OnceLock;

/// Dot of a dequantized row with `x`, accumulating into one f32 (no pairwise sum).
fn dot_exact(w: &[f32], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    for (&a, &b) in w.iter().zip(x) {
        acc += a * b;
    }
    acc
}

/// Bit-identical fused dequant+dot path, ON by default because it is both faster
/// and proven identical to dequant-to-scratch + sequential dot. `OLALA_NO_FUSED_DOTS=1`
/// restores the old path for A/B checks; `OLALA_FUSED_DOTS=0` does the same.
static FUSED_DOTS: OnceLock<bool> = OnceLock::new();

/// Rayon minimum task length for row-parallel matvecs. 48 measured fastest on
/// aarch64 at both 32 and 64 threads (bigger chunks: less crossbeam pin/steal
/// per token); `OLALA_MIN_LEN` overrides it for experiments.
static MIN_LEN: std::sync::OnceLock<usize> = std::sync::OnceLock::new();

pub fn rayon_min_len() -> usize {
    *MIN_LEN.get_or_init(|| {
        std::env::var("OLALA_MIN_LEN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(48)
    })
}

pub fn fused_enabled() -> bool {
    *FUSED_DOTS.get_or_init(|| {
        std::env::var("OLALA_FUSED_DOTS").as_deref() != Ok("0")
            && std::env::var_os("OLALA_NO_FUSED_DOTS").is_none()
    })
}

/// Types with a fused kernel. Every type but Q5_K is bit-identical to
/// `quant::dequant` + `dot_exact`; Q5_K's NEON kernel changes the reduction
/// order and fuses the multiply-add. Everything else keeps the exact path even
/// when the gate is on.
pub(crate) fn fused_supported(ty: GgmlType) -> bool {
    matches!(
        ty,
        GgmlType::F32
            | GgmlType::F16
            | GgmlType::Bf16
            | GgmlType::Q8_0
            | GgmlType::Q6K
            | GgmlType::Q5K
    )
}

/// `dot_exact(dequant(ty, src), x)` without materializing the dequantized row.
///
/// Each weight is decoded with exactly the expression used by `quant::dequant`
/// and accumulated into one sequential f32, in the same element order, so the
/// result is bit-identical (including Q8_0's `d * q` and Q6_K's `d * sc * q`
/// intermediate roundings). No SIMD: a lane-wise sum would change the order.
/// The 6-bit scale and min of sub-block `j` of a K-quant superblock, exactly as
/// `lm_loader::ggml::dequant` reads them.
fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

pub fn fused_dot(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    let mut acc = 0.0f32;
    match ty {
        GgmlType::F32 => {
            for (c, &b) in src.chunks_exact(4).zip(x) {
                acc += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * b;
            }
        }
        GgmlType::F16 => {
            for (c, &b) in src.chunks_exact(2).zip(x) {
                acc += f16::from_le_bytes([c[0], c[1]]).to_f32() * b;
            }
        }
        GgmlType::Bf16 => {
            for (c, &b) in src.chunks_exact(2).zip(x) {
                acc += f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) * b;
            }
        }
        GgmlType::Q8_0 => {
            for (blk, xs) in src.chunks_exact(34).zip(x.chunks_exact(32)) {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                for j in 0..32 {
                    acc += (d * (blk[2 + j] as i8) as f32) * xs[j];
                }
            }
        }
        GgmlType::Q5K => {
            for (blk, xs) in src.chunks_exact(176).zip(x.chunks_exact(256)) {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                let scales = &blk[4..16];
                let qh = &blk[16..48];
                let qs = &blk[48..176];
                for s in 0..8 {
                    let (sc, m) = scale_min_k4(s, scales);
                    let (d1, m1) = (d * sc as f32, dmin * m as f32);
                    let ql = &qs[32 * (s / 2)..];
                    for l in 0..32 {
                        let lo = (ql[l] >> (4 * (s & 1))) & 0xF;
                        let hi = ((qh[l] >> s) & 1) << 4;
                        acc += (d1 * (lo | hi) as f32 - m1) * xs[s * 32 + l];
                    }
                }
            }
        }
        GgmlType::Q6K => {
            for (blk, xs) in src.chunks_exact(210).zip(x.chunks_exact(256)) {
                // ggml's decode order is l, l+32, l+64, l+96 but the reference
                // dot walks the resulting row sequentially. A stack block keeps
                // both orders without a heap allocation or a second pass over x.
                let mut w = [0.0f32; 256];
                let ql = &blk[0..128];
                let qh = &blk[128..192];
                let sc = &blk[192..208];
                let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                for n in 0..2 {
                    for l in 0..32 {
                        let is = l / 16;
                        let h = qh[32 * n + l];
                        let sc = &sc[8 * n..];
                        let base = 64 * n + l;
                        let off = 128 * n;
                        let q1 = ((ql[base] & 0xF) | ((h & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[base + 32] & 0xF) | (((h >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[base] >> 4) | (((h >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[base + 32] >> 4) | (((h >> 6) & 3) << 4)) as i32 - 32;
                        w[off + l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        w[off + l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        w[off + l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        w[off + l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
                for (&a, &b) in w.iter().zip(xs) {
                    acc += a * b;
                }
            }
        }
        _ => unreachable!("fused_dot: unsupported type {ty:?}"),
    }
    acc
}

/// Four-wide NEON accumulation, ON by default on aarch64 because it passes every
/// oracle gate while being ~1.3x faster. `OLALA_NO_FAST_DOTS=1` (or
/// `OLALA_FAST_DOTS=0`) restores the bit-exact scalar fused path for A/B.
static FAST_DOTS: OnceLock<bool> = OnceLock::new();

pub fn fast_enabled() -> bool {
    *FAST_DOTS.get_or_init(|| {
        std::env::var("OLALA_FAST_DOTS").as_deref() != Ok("0")
            && std::env::var_os("OLALA_NO_FAST_DOTS").is_none()
    })
}

/// The fast kernels are independent of the quantized-activation dots: a weight
/// now picks its dot per type inside the same dispatch, so one tensor no longer
/// turns the fused kernels off for the whole model.
fn fast_active() -> bool {
    fast_enabled()
}

/// Batched paths whose weight dot uses a quantized activation: Q8_0 with
/// Q8_0 blocks (32 elements, f16 scale, exactly ggml's `vec_dot_type`), Q5_K
/// and Q6_K with Q8_K blocks (256 elements, f32 scale). The vector kernels
/// behind them are AArch64-only, so other targets keep the exact path.
fn q8_batch_enabled(ty: GgmlType, cols: usize) -> bool {
    if !cfg!(target_arch = "aarch64") {
        return false;
    }
    match ty {
        GgmlType::Q8_0 => cols.is_multiple_of(32) && q8dots::q8_0_enabled(),
        GgmlType::Q5K => cols.is_multiple_of(crate::q8k::QK_K) && q5_k_enabled(),
        GgmlType::Q6K => cols.is_multiple_of(crate::q8k::QK_K) && q8dots::q6_k_enabled(),
        _ => false,
    }
}

/// `OLALA_Q8_DOTS_Q5K=0` keeps Q5_K on the exact f32 kernels for A/B. It only
/// applies to the batched paths: the single-token row kernels are slower for
/// Q5_K, so decode never takes it.
fn q5_k_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("OLALA_Q8_DOTS_Q5K").as_deref() != Ok("0"))
}

/// `OLALA_NO_Q5K_NEON=1` (or `OLALA_Q5K_NEON=0`) keeps Q5_K on the exact scalar
/// dot while every other type keeps its NEON kernel, so this one kernel can be
/// A/B'd on the same build.
static Q5K_NEON: OnceLock<bool> = OnceLock::new();

fn q5k_neon_enabled() -> bool {
    *Q5K_NEON.get_or_init(|| {
        std::env::var("OLALA_Q5K_NEON").as_deref() != Ok("0")
            && std::env::var_os("OLALA_NO_Q5K_NEON").is_none()
    })
}

/// Single entry point used by every fused matvec helper. With the flag off this
/// is exactly `fused_dot`, so default behavior is unchanged.
pub fn dot_row(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    if fast_active() {
        fused_dot_fast(ty, src, x)
    } else {
        fused_dot(ty, src, x)
    }
}

/// NEON dequant+dot: one 4-wide f32 accumulator across all K, horizontal sum at
/// the end (the mistral.rs Olala GEMV shape). Weights are decoded straight into
/// vector registers; no dequantized row is materialized. Unsupported types and
/// non-AArch64 hosts fall back to the exact scalar `fused_dot`.
pub fn fused_dot_fast(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        match ty {
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0 | GgmlType::Q6K => {
                fused_dot_neon(ty, src, x)
            }
            GgmlType::Q5K if q5k_neon_enabled() => fused_dot_neon(ty, src, x),
            _ => fused_dot(ty, src, x),
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = ty;
        let _ = src;
        let _ = x;
        fused_dot(ty, src, x)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn neon_sum(acc: std::arch::aarch64::float32x4_t) -> f32 {
    use std::arch::aarch64::vaddvq_f32;
    unsafe { vaddvq_f32(acc) }
}

/// Decode 16 consecutive Q6_K elements into four f32x4 words and FMA them into
/// `acc`. `ql` holds the 16 packed 4-bit lows/highs, `qh` the matching 16 high
/// bits, `x` 16 activations and `scale` is `d * sc` for this half-block.
///
/// ggml's decode order for one quarter is
/// `((ql & 0xF) | ((qh >> 2k & 3) << 4)) - 32` (or the high nibble of `ql`), so
/// each element stays in an i8 and widens losslessly to f32 before the scale.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn q6k_16(
    acc: &mut std::arch::aarch64::float32x4_t,
    ql: *const u8,
    qh: *const u8,
    x: *const f32,
    scale: f32,
    high_nibble: bool,
    hshift: u32,
) {
    use std::arch::aarch64::{
        vandq_u8, vcvtq_f32_s32, vdupq_n_f32, vdupq_n_u8, vfmaq_f32, vget_high_s16, vget_low_s8,
        vget_low_s16, vld1q_f32, vld1q_u8, vmovl_s8, vmovl_s16, vmulq_f32, vorrq_u8,
        vreinterpretq_s8_u8, vshlq_n_u8, vshrq_n_u8, vsubq_u8,
    };

    unsafe {
        let nib = vandq_u8(
            if high_nibble {
                vshrq_n_u8(vld1q_u8(ql), 4)
            } else {
                vld1q_u8(ql)
            },
            vdupq_n_u8(0x0F),
        );
        // `vshrq_n_u8` needs an immediate; the four quarters only use 0/2/4/6.
        let h = vld1q_u8(qh);
        let shifted = match hshift {
            0 => h,
            2 => vshrq_n_u8(h, 2),
            4 => vshrq_n_u8(h, 4),
            _ => vshrq_n_u8(h, 6),
        };
        let hb = vshlq_n_u8(vandq_u8(shifted, vdupq_n_u8(3)), 4);
        let q = vreinterpretq_s8_u8(vsubq_u8(vorrq_u8(nib, hb), vdupq_n_u8(32)));
        let lo = vmovl_s8(vget_low_s8(q));
        let hi = vmovl_s8(std::arch::aarch64::vget_high_s8(q));
        let sv = vdupq_n_f32(scale);
        let w = [
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), sv),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), sv),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), sv),
            vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), sv),
        ];
        for (i, wi) in w.into_iter().enumerate() {
            *acc = vfmaq_f32(*acc, wi, vld1q_f32(x.add(4 * i)));
        }
    }
}

/// The Q6_K half-block loop over an already-dequantized row. Chunk order,
/// accumulator rotation and the four FMAs per 16 elements match the Q6_K
/// branch of `fused_dot_neon`, so for `w = dequant(Q6K, src)` the result is
/// bit-identical to `fused_dot_fast(GgmlType::Q6K, src, x)` while the row is
/// decoded once and shared by every token.
#[cfg(target_arch = "aarch64")]
fn q6k_decoded_dot(w: &[f32], x: &[f32]) -> f32 {
    use std::arch::aarch64::{float32x4_t, vdupq_n_f32, vfmaq_f32, vld1q_f32};

    unsafe {
        let mut accs: [float32x4_t; 4] = [vdupq_n_f32(0.0); 4];
        for (wb, xb) in w.chunks_exact(256).zip(x.chunks_exact(256)) {
            for n in 0..2usize {
                for k in 0..4usize {
                    let acc = &mut accs[(2 * n + k) % 4];
                    for half in 0..2usize {
                        let off = 128 * n + 32 * k + 16 * half;
                        for i in 0..4usize {
                            let o = off + 4 * i;
                            *acc = vfmaq_f32(
                                *acc,
                                vld1q_f32(wb.as_ptr().add(o)),
                                vld1q_f32(xb.as_ptr().add(o)),
                            );
                        }
                    }
                }
            }
        }
        neon_sum(accs[0]) + neon_sum(accs[1]) + neon_sum(accs[2]) + neon_sum(accs[3])
    }
}

/// Decode 16 consecutive Q5_K elements into four f32x4 words and FMA them into
/// `acc`. `ql` holds the 16 packed 4-bit lows, `h` the matching 16 high bits
/// loaded once per half-block, `x` 16 activations, and `d1v`/`m1v` are the
/// broadcast `d * sc` / `dmin * m` for this sub-block. Each weight keeps the
/// scalar expression `(d1 * q as f32) - m1` with the same two roundings; the
/// reduction order differs and the multiply-add is fused.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn q5k_16(
    acc: &mut std::arch::aarch64::float32x4_t,
    ql: *const u8,
    h: std::arch::aarch64::uint8x16_t,
    x: *const f32,
    d1v: std::arch::aarch64::float32x4_t,
    m1v: std::arch::aarch64::float32x4_t,
    high_nibble: bool,
    hshift: std::arch::aarch64::int8x16_t,
) {
    use std::arch::aarch64::{
        vandq_u8, vcvtq_f32_u32, vdupq_n_u8, vfmaq_f32, vget_high_u8, vget_high_u16, vget_low_u8,
        vget_low_u16, vld1q_f32, vld1q_u8, vmovl_u8, vmovl_u16, vmulq_f32, vshlq_u8, vshrq_n_u8,
        vsliq_n_u8, vsubq_f32,
    };

    unsafe {
        let raw = vld1q_u8(ql);
        let nib = if high_nibble { vshrq_n_u8(raw, 4) } else { raw };
        // Bit `s` of qh becomes bit 4 of the weight index; SLI inserts it over
        // the low nibble, folding the mask and the OR into one instruction:
        // equivalent to `(nib & 0x0F) | (bit << 4)`. The hoisted loads and
        // broadcasts only remove redundant work; the FMA sequence is unchanged.
        let hi_bit = vandq_u8(vshlq_u8(h, hshift), vdupq_n_u8(1));
        let q = vsliq_n_u8(nib, hi_bit, 4);
        let lo = vmovl_u8(vget_low_u8(q));
        let hi = vmovl_u8(vget_high_u8(q));
        let w = [
            vsubq_f32(
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))), d1v),
                m1v,
            ),
            vsubq_f32(
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo))), d1v),
                m1v,
            ),
            vsubq_f32(
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))), d1v),
                m1v,
            ),
            vsubq_f32(
                vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi))), d1v),
                m1v,
            ),
        ];
        for (i, wi) in w.into_iter().enumerate() {
            *acc = vfmaq_f32(*acc, wi, vld1q_f32(x.add(4 * i)));
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn fused_dot_neon(ty: GgmlType, src: &[u8], x: &[f32]) -> f32 {
    use std::arch::aarch64::{
        float32x4_t, vcvtq_f32_s32, vdupq_n_f32, vdupq_n_s8, vfmaq_f32, vget_high_s16,
        vget_high_u16, vget_low_s8, vget_low_s16, vget_low_u16, vld1q_f32, vld1q_s8, vld1q_u8,
        vld1q_u16, vmovl_s8, vmovl_s16, vmovl_u16, vmulq_f32, vreinterpretq_f32_u32, vshlq_n_u32,
    };

    unsafe {
        let n = x.len();
        let mut acc: float32x4_t = vdupq_n_f32(0.0);
        match ty {
            GgmlType::F32 => {
                let mut i = 0;
                while i + 4 <= n {
                    let w = vld1q_f32(src.as_ptr().add(i * 4).cast::<f32>());
                    let xv = vld1q_f32(x.as_ptr().add(i));
                    acc = vfmaq_f32(acc, w, xv);
                    i += 4;
                }
                let mut out = neon_sum(acc);
                for j in i..n {
                    let c = &src[j * 4..j * 4 + 4];
                    out += f32::from_le_bytes([c[0], c[1], c[2], c[3]]) * x[j];
                }
                out
            }
            GgmlType::F16 => {
                // fp16 conversion is not in Rust's default aarch64 target features;
                // decode four halves to f32 lanes, then accumulate in the vectors.
                let mut i = 0;
                while i + 4 <= n {
                    let mut w = [0.0f32; 4];
                    for k in 0..4 {
                        let c = &src[(i + k) * 2..(i + k) * 2 + 2];
                        w[k] = f16::from_le_bytes([c[0], c[1]]).to_f32();
                    }
                    acc = vfmaq_f32(acc, vld1q_f32(w.as_ptr()), vld1q_f32(x.as_ptr().add(i)));
                    i += 4;
                }
                let mut out = neon_sum(acc);
                for j in i..n {
                    let c = &src[j * 2..j * 2 + 2];
                    out += f16::from_le_bytes([c[0], c[1]]).to_f32() * x[j];
                }
                out
            }
            GgmlType::Bf16 => {
                let mut i = 0;
                while i + 8 <= n {
                    // Eight bf16 values = four u32 lanes after a 16-bit left shift.
                    let raw = vld1q_u16(src.as_ptr().add(i * 2).cast::<u16>());
                    let lo = vshlq_n_u32(vmovl_u16(vget_low_u16(raw)), 16);
                    let hi = vshlq_n_u32(vmovl_u16(vget_high_u16(raw)), 16);
                    acc = vfmaq_f32(acc, vreinterpretq_f32_u32(lo), vld1q_f32(x.as_ptr().add(i)));
                    acc = vfmaq_f32(
                        acc,
                        vreinterpretq_f32_u32(hi),
                        vld1q_f32(x.as_ptr().add(i + 4)),
                    );
                    i += 8;
                }
                let mut out = neon_sum(acc);
                for j in i..n {
                    let c = &src[j * 2..j * 2 + 2];
                    out += f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16) * x[j];
                }
                out
            }
            GgmlType::Q8_0 => {
                // For each 32-element block: widen 16 signed bytes into four f32x4
                // vectors, scale by the block's f16 `d`, FMA into four independent
                // accumulators. The block/accumulator rotation breaks the long
                // FMA dependency chain; reduction order differs from the scalar
                // kernel, so parity is gated end-to-end.
                let mut accs = [
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                ];
                for (bi, (blk, xs)) in src.chunks_exact(34).zip(x.chunks_exact(32)).enumerate() {
                    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let dv = vdupq_n_f32(d);
                    let acc = &mut accs[bi % 4];
                    for j in [0usize, 16] {
                        let q = vld1q_s8(blk.as_ptr().add(2 + j).cast::<i8>());
                        let lo = vmovl_s8(vget_low_s8(q));
                        let hi = vmovl_s8(std::arch::aarch64::vget_high_s8(q));
                        let w0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo))), dv);
                        let w1 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo))), dv);
                        let w2 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi))), dv);
                        let w3 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi))), dv);
                        *acc = vfmaq_f32(*acc, w0, vld1q_f32(xs.as_ptr().add(j)));
                        *acc = vfmaq_f32(*acc, w1, vld1q_f32(xs.as_ptr().add(j + 4)));
                        *acc = vfmaq_f32(*acc, w2, vld1q_f32(xs.as_ptr().add(j + 8)));
                        *acc = vfmaq_f32(*acc, w3, vld1q_f32(xs.as_ptr().add(j + 12)));
                    }
                }
                neon_sum(accs[0]) + neon_sum(accs[1]) + neon_sum(accs[2]) + neon_sum(accs[3])
            }
            GgmlType::Q6K => {
                // 210-byte blocks: ql[128] (packed 4-bit), qh[64] (high 2 bits),
                // sc[16] (i8 scales), d (f16). The scalar kernel decodes in ggml
                // order l, l+32, l+64, l+96 into a 256-f32 scratch row and then
                // walks it; here every 16-element half is decoded straight into
                // f32x4 words. Rotate the eight quarter-groups across four
                // independent accumulators to shorten the FMA dependency chain;
                // reduction order differs, so parity is gated end-to-end. The
                // scale of a 16-element half is constant (`d * sc`), matching
                // the scalar `(d * sc) * q` rounding.
                let mut accs = [
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                ];
                for (blk, xs) in src.chunks_exact(210).zip(x.chunks_exact(256)) {
                    let ql = blk.as_ptr();
                    let qh = blk.as_ptr().add(128);
                    let sc = blk.as_ptr().add(192);
                    let d = f16::from_le_bytes([blk[208], blk[209]]).to_f32();
                    for n in 0..2usize {
                        for k in 0..4usize {
                            // k = 0,2 use ql[64n .. 64n+32]; k = 1,3 use
                            // ql[64n+32 .. 64n+64]. The nibble (low for k<2,
                            // high for k>=2) is chosen inside `q6k_16`.
                            let qbase = ql.add(64 * n + 32 * (k % 2));
                            let hbase = qh.add(32 * n);
                            let xbase = xs.as_ptr().add(128 * n + 32 * k);
                            let acc = &mut accs[(2 * n + k) % 4];
                            for half in 0..2usize {
                                let scale = d * *sc.add(8 * n + 2 * k + half) as i8 as f32;
                                q6k_16(
                                    acc,
                                    qbase.add(16 * half),
                                    hbase.add(16 * half),
                                    xbase.add(16 * half),
                                    scale,
                                    k >= 2,
                                    2 * k as u32,
                                );
                            }
                        }
                    }
                }
                neon_sum(accs[0]) + neon_sum(accs[1]) + neon_sum(accs[2]) + neon_sum(accs[3])
            }
            GgmlType::Q5K => {
                // 176-byte blocks: d, dmin (f16), scales[12], qh[32], qs[128].
                // Each of the 8 sub-blocks is 32 elements: the 4-bit low nibble
                // comes from qs, the high bit from qh, and the sub-block's 6-bit
                // scale/min from `scale_min_k4`. Decode 16 elements at a time
                // into f32x4 words and rotate four accumulators across the 16
                // half-blocks of a superblock to shorten the FMA chain. The
                // per-element expression matches the scalar kernel; the
                // reduction order differs and the multiply-add is fused.
                let mut accs = [
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                    vdupq_n_f32(0.0),
                ];
                for (blk, xs) in src.chunks_exact(176).zip(x.chunks_exact(256)) {
                    let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32();
                    let dmin = f16::from_le_bytes([blk[2], blk[3]]).to_f32();
                    let scales = &blk[4..16];
                    let qh = blk.as_ptr().add(16);
                    let qs = blk.as_ptr().add(48);
                    // The high-bit bytes and the per-sub-block broadcasts depend
                    // only on `s` (or not at all), so they are hoisted out of the
                    // two 16-element halves.
                    let h0 = vld1q_u8(qh);
                    let h1 = vld1q_u8(qh.add(16));
                    for s in 0..8usize {
                        let (sc, m) = scale_min_k4(s, scales);
                        let (d1, m1) = (d * sc as f32, dmin * m as f32);
                        let d1v = vdupq_n_f32(d1);
                        let m1v = vdupq_n_f32(m1);
                        let hshift = vdupq_n_s8(-(s as i8));
                        let ql = qs.add(32 * (s / 2));
                        let acc = &mut accs[s % 4];
                        q5k_16(
                            acc,
                            ql,
                            h0,
                            xs.as_ptr().add(s * 32),
                            d1v,
                            m1v,
                            s & 1 == 1,
                            hshift,
                        );
                        q5k_16(
                            acc,
                            ql.add(16),
                            h1,
                            xs.as_ptr().add(s * 32 + 16),
                            d1v,
                            m1v,
                            s & 1 == 1,
                            hshift,
                        );
                    }
                }
                neon_sum(accs[0]) + neon_sum(accs[1]) + neon_sum(accs[2]) + neon_sum(accs[3])
            }
            _ => fused_dot(ty, src, x),
        }
    }
}

fn check_row(t: &TensorInfo, cols: usize) -> Result<()> {
    let (be, _) = t.ty.block();
    ensure!(
        cols > 0 && cols % be == 0,
        "olala: {} row width {cols} is not a multiple of {be}",
        t.name
    );
    Ok(())
}

/// Dequantize one contiguous row (`dims[0]` elements) of a tensor, where `row`
/// is flattened over `dims[1..]`.
pub fn dequant_row(g: &Gguf, name: &str, row: usize) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() >= 2, "olala: {name} is not a row matrix");
    let cols = t.dims[0] as usize;
    let rows: usize = t.dims[1..]
        .iter()
        .try_fold(1usize, |acc, d| acc.checked_mul(*d as usize))
        .ok_or_else(|| anyhow::anyhow!("olala: {name} row count overflow"))?;
    ensure!(
        row < rows,
        "olala: row {row} out of range for {name} ({rows} rows)"
    );
    check_row(t, cols)?;
    let rb = t.ty.row_bytes(cols)?;
    let start = row * rb;
    let mut out = vec![0.0f32; cols];
    quant::dequant(t.ty, &g.bytes(t)[start..start + rb], &mut out);
    Ok(out)
}

/// Dequantize an entire tensor to f32 (all dims flattened in GGUF order).
pub fn f32_vec(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    let n = t.numel() as usize;
    check_row(t, t.dims[0] as usize)?;
    let mut out = vec![0.0f32; n];
    quant::dequant(t.ty, g.bytes(t), &mut out);
    Ok(out)
}

/// `y = W x` for a 2-D GGUF tensor (`rows = dims[1]`, `cols = dims[0]`).
pub fn matvec2(g: &Gguf, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    matvec2_impl(g, name, x, fast_active())
}

/// `fast` is explicit so parity tests can always exercise the exact kernel even
/// when `OLALA_FAST_DOTS=1` is set in the environment.
fn matvec2_impl(g: &Gguf, name: &str, x: &[f32], fast: bool) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    ensure!(
        t.dims.len() == 2,
        "olala: {name}: expected a 2-D weight, got dims {:?}",
        t.dims
    );
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    ensure!(
        cols == x.len(),
        "olala: {name}: {} cols vs {} input",
        cols,
        x.len()
    );
    check_row(t, cols)?;
    let rb = t.ty.row_bytes(cols)?;
    let raw = g.bytes(t);
    if fused_enabled() && fused_supported(t.ty) {
        let dot = if fast { fused_dot_fast } else { fused_dot };
        // No scratch round trip; `with_min_len` amortizes Rayon scheduling over
        // several rows without changing the output order or the dot order.
        return Ok((0..rows)
            .into_par_iter()
            .with_min_len(rayon_min_len())
            .map(|r| dot(t.ty, &raw[r * rb..(r + 1) * rb], x))
            .collect());
    }
    // One scratch row per Rayon worker, reused across the rows it processes.
    // `dequant` overwrites every element of a row, so reuse cannot carry stale
    // values between iterations; each row still gets its own single f32 dot.
    let out: Vec<f32> = (0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols],
            |w, r| {
                quant::dequant(t.ty, &raw[r * rb..(r + 1) * rb], w);
                dot_exact(w, x)
            },
        )
        .collect();
    Ok(out)
}

/// `y = W[e] x` for a 3-D expert stack (`dims = [cols, rows, n_expert]`).
pub fn matvec3(g: &Gguf, name: &str, expert: usize, x: &[f32]) -> Result<Vec<f32>> {
    matvec3_impl(g, name, expert, x, fast_active())
}

fn matvec3_impl(g: &Gguf, name: &str, expert: usize, x: &[f32], fast: bool) -> Result<Vec<f32>> {
    let t = g.tensor(name)?;
    ensure!(
        t.dims.len() == 3,
        "olala: {name}: expected a 3-D expert weight, got dims {:?}",
        t.dims
    );
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    ensure!(
        expert < t.dims[2] as usize,
        "olala: expert {expert} out of range for {name}"
    );
    ensure!(
        cols == x.len(),
        "olala: {name}: {cols} cols vs {} input",
        x.len()
    );
    check_row(t, cols)?;
    let rb = t.ty.row_bytes(cols)?;
    let raw = g.bytes(t);
    let base = expert * rows * rb;
    if fused_enabled() && fused_supported(t.ty) {
        let dot = if fast { fused_dot_fast } else { fused_dot };
        return Ok((0..rows)
            .into_par_iter()
            .with_min_len(rayon_min_len())
            .map(|r| {
                let start = base + r * rb;
                dot(t.ty, &raw[start..start + rb], x)
            })
            .collect());
    }
    let out: Vec<f32> = (0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols],
            |w, r| {
                let start = base + r * rb;
                quant::dequant(t.ty, &raw[start..start + rb], w);
                dot_exact(w, x)
            },
        )
        .collect();
    Ok(out)
}

/// Pre-quantized activation for one batched dispatch, token-major: the blocks
/// of token `t` start at `t * nb`. Q8_0 weights take Q8_0 blocks, Q5_K/Q6_K
/// weights Q8_K blocks; everything else stays exact.
enum ActPlan {
    Exact,
    Q80(Vec<q8dots::Q80>),
    Q8K(Vec<crate::q8k::Q8K>),
}

impl ActPlan {
    fn new(ty: GgmlType, xs: &[&[f32]], fast: bool) -> Result<Self> {
        let cols = xs.first().map_or(0, |x| x.len());
        if !fast || !q8_batch_enabled(ty, cols) {
            return Ok(Self::Exact);
        }
        // One quantization per token, spread over the pool: at prefill widths
        // it is a measurable serial section in front of the row loop.
        match ty {
            GgmlType::Q8_0 => {
                let per: Vec<Vec<q8dots::Q80>> = xs
                    .par_iter()
                    .map(|x| {
                        q8dots::quantize_activation_q8_0(x, q8dots::Q8Dots::Neon)
                            .map_err(anyhow::Error::msg)
                    })
                    .collect::<Result<_>>()?;
                Ok(Self::Q80(per.concat()))
            }
            GgmlType::Q5K | GgmlType::Q6K => {
                let per: Vec<Vec<crate::q8k::Q8K>> = xs
                    .par_iter()
                    .map(|x| crate::q8k::quantize_q8_k_blocks(x))
                    .collect::<Result<_>>()?;
                Ok(Self::Q8K(per.concat()))
            }
            _ => Ok(Self::Exact),
        }
    }

    fn quantized(&self) -> bool {
        !matches!(self, Self::Exact)
    }

    /// Activation blocks per token in this plan.
    fn nb(&self, cols: usize) -> usize {
        match self {
            Self::Q80(_) => cols / 32,
            Self::Q8K(_) => cols / crate::q8k::QK_K,
            Self::Exact => 0,
        }
    }

    /// Dot tokens `t0..t1` of one weight row of type `ty` into `out[..t1 - t0]`.
    /// `scratch` needs `8 * (t1 - t0)` floats for the K-quant kernels.
    fn dot(
        &self,
        ty: GgmlType,
        src: &[u8],
        cols: usize,
        t0: usize,
        t1: usize,
        out: &mut [f32],
        scratch: &mut [f32],
    ) {
        let nb = self.nb(cols);
        let n = t1 - t0;
        match self {
            Self::Q80(q) => q8dots::dot_q8_0_q8_0_multi(src, &q[t0 * nb..t1 * nb], n, out),
            Self::Q8K(q) => match ty {
                GgmlType::Q5K => {
                    crate::q8k::dot_q5_k_q8_k_row_multi_vdot(src, &q[t0 * nb..t1 * nb], n, out)
                        .expect("olala: Q5_K multi-row dot")
                }
                GgmlType::Q6K => {
                    crate::q8k::dot_q6_k_q8_k_row_multi(src, &q[t0 * nb..t1 * nb], n, out, scratch)
                        .expect("olala: Q6_K multi-row dot")
                }
                _ => unreachable!("olala: Q8_K plan for {ty:?}"),
            },
            Self::Exact => unreachable!("olala: exact plan has no quantized dot"),
        }
    }
}

/// One row of a batched exact matvec: the fused kernel, or dequant-to-scratch
/// plus the reference dot for types without one.
fn batched_dot_exact(
    ty: GgmlType,
    src: &[u8],
    x: &[f32],
    fast: bool,
    scratch: &mut Vec<f32>,
) -> f32 {
    if fused_enabled() && fused_supported(ty) {
        if fast {
            fused_dot_fast(ty, src, x)
        } else {
            fused_dot(ty, src, x)
        }
    } else {
        let cols = x.len();
        if scratch.len() < cols {
            scratch.resize(cols, 0.0);
        }
        quant::dequant(ty, src, &mut scratch[..cols]);
        dot_exact(&scratch[..cols], x)
    }
}

/// Batch several 2-D matvecs that share the same input into ONE Rayon dispatch.
/// Row order, per-row kernel selection and collection order match `matvec2`
/// exactly, so results are bit-identical to separate calls.
pub fn matvec2_many(g: &Gguf, names: &[&str], x: &[f32]) -> Result<Option<Vec<Vec<f32>>>> {
    if names.is_empty() {
        return Ok(None);
    }
    let fast = fast_active();
    let mut plans = Vec::with_capacity(names.len());
    let mut starts = Vec::with_capacity(names.len() + 1);
    starts.push(0usize);
    let mut total = 0usize;
    for name in names {
        let t = g.tensor(name)?;
        ensure!(
            t.dims.len() == 2,
            "olala: {name}: expected a 2-D weight, got dims {:?}",
            t.dims
        );
        let cols = t.dims[0] as usize;
        let rows = t.dims[1] as usize;
        ensure!(cols == x.len(), "olala: {name}: {cols} cols vs {}", x.len());
        check_row(t, cols)?;
        let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
        plans.push((t.ty, g.bytes(t), rows, rb));
        total += rows;
        starts.push(total);
    }

    let values: Vec<f32> = (0..total)
        .into_par_iter()
        .with_min_len(rayon_min_len())
        .map_init(Vec::new, |scratch, global| {
            let i = starts.partition_point(|&s| s <= global) - 1;
            let (ty, raw, _rows, rb) = &plans[i];
            let r = global - starts[i];
            let src = &raw[r * rb..(r + 1) * rb];
            batched_dot_exact(*ty, src, x, fast, scratch)
        })
        .collect();

    let outs = starts
        .windows(2)
        .map(|w| values[w[0]..w[1]].to_vec())
        .collect::<Vec<_>>();
    Ok(Some(outs))
}

/// Batch `matvec3` over several experts of one 3-D stack in ONE Rayon dispatch.
/// `xs[ei]` is the input for `experts[ei]` (pass the same slice repeatedly when
/// every expert shares one input). Results are bit-identical to separate
/// `matvec3` calls on the exact path.
pub fn matvec3_many(
    g: &Gguf,
    name: &str,
    experts: &[usize],
    xs: &[&[f32]],
) -> Result<Option<Vec<Vec<f32>>>> {
    if experts.is_empty() {
        return Ok(None);
    }
    ensure!(
        xs.len() == experts.len(),
        "olala: experts/xs length mismatch"
    );
    let t = g.tensor(name)?;
    ensure!(
        t.dims.len() == 3,
        "olala: {name}: expected a 3-D weight, got dims {:?}",
        t.dims
    );
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let n_exp = t.dims[2] as usize;
    let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
    let per = rows * rb;
    let raw = g.bytes(t);
    for (&e, xi) in experts.iter().zip(xs) {
        ensure!(e < n_exp, "olala: expert {e} out of range for {name}");
        ensure!(xi.len() == cols, "olala: {name}: {cols} cols vs input");
    }
    check_row(t, cols)?;
    let fast = fast_active();
    let total = experts.len() * rows;
    let values: Vec<f32> = (0..total)
        .into_par_iter()
        .with_min_len(rayon_min_len())
        .map_init(Vec::new, |scratch, global| {
            let ei = global / rows;
            let r = global % rows;
            let base = experts[ei] * per;
            let src = &raw[base + r * rb..base + (r + 1) * rb];
            batched_dot_exact(t.ty, src, xs[ei], fast, scratch)
        })
        .collect();
    Ok(Some(
        (0..experts.len())
            .map(|ei| values[ei * rows..(ei + 1) * rows].to_vec())
            .collect(),
    ))
}

/// Whether the AArch64 NEON fast kernel has a type-specific loop. Types outside
/// this set make `fused_dot_fast` fall back to the exact scalar `fused_dot`, so
/// their rows can be dequantized once and shared across tokens.
fn fast_neon_supported(ty: GgmlType) -> bool {
    cfg!(target_arch = "aarch64")
        && matches!(
            ty,
            GgmlType::F32 | GgmlType::F16 | GgmlType::Bf16 | GgmlType::Q8_0 | GgmlType::Q6K
        )
}

/// Whether the decoded weight row can be shared across the token batch. Only
/// when every token would take the same NEON kernel; otherwise each token keeps
/// its own kernel and the row is not reused.
fn can_share_row(fast: bool, ty: GgmlType) -> bool {
    !(fast && fused_enabled() && fused_supported(ty) && fast_neon_supported(ty))
}

/// One weight row dotted against several activation vectors. `out[t]` is
/// bit-identical to `dot_row(ty, src, xs[t])` for every type but Q5_K: when the
/// row cannot be shared (the NEON kernels accumulate in their own lane order),
/// the exact per-token kernel is called instead, and Q5_K's NEON kernel is
/// never selected here.
fn dot_row_many(
    ty: GgmlType,
    src: &[u8],
    xs: &[&[f32]],
    out: &mut [f32],
    fast: bool,
    scratch: &mut [f32],
) {
    debug_assert_eq!(out.len(), xs.len());
    if !can_share_row(fast, ty) {
        for (o, x) in out.iter_mut().zip(xs) {
            *o = fused_dot_fast(ty, src, x);
        }
        return;
    }
    let cols = xs.first().map_or(0, |x| x.len());
    quant::dequant(ty, src, &mut scratch[..cols]);
    for (o, x) in out.iter_mut().zip(xs) {
        *o = dot_exact(&scratch[..x.len()], x);
    }
}

/// Tokens per packed activation block.
const TOK_BLK: usize = 8;
/// Weight rows dotted per packed pass.
const ROW_BLK: usize = 8;
/// Tokens per task in the batched matvecs.
const TOK_TASK: usize = 64;

/// Pack token-major activations into token blocks:
/// `xp[(b * cols + k) * TOK_BLK + t]` is token `b * TOK_BLK + t`'s element `k`.
/// One block's weights then stream contiguously instead of striding by `n`.
fn pack_activations(xs: &[&[f32]], cols: usize) -> Vec<f32> {
    let nb = xs.len().div_ceil(TOK_BLK);
    let mut xp = vec![0.0f32; nb * TOK_BLK * cols];
    for (t, x) in xs.iter().enumerate() {
        let (b, r) = (t / TOK_BLK, t % TOK_BLK);
        for (k, &v) in x.iter().enumerate() {
            xp[(b * cols + k) * TOK_BLK + r] = v;
        }
    }
    xp
}

/// One decoded row over packed activations. `out[t]` accumulates in ascending
/// `k` order with a single f32 accumulator, so it is bit-identical to
/// `dot_exact(w, xs[t])`.
fn dot_row_packed(w: &[f32], xp: &[f32], cols: usize, n: usize, out: &mut [f32]) {
    for b in 0..n.div_ceil(TOK_BLK) {
        let t0 = b * TOK_BLK;
        let tn = (n - t0).min(TOK_BLK);
        let x = &xp[b * cols * TOK_BLK..];
        if tn < TOK_BLK {
            dot_tail_packed(w, x, tn, out, t0);
            continue;
        }
        let mut acc = [0.0f32; TOK_BLK];
        for k in 0..cols {
            let a = w[k];
            let xk: &[f32; TOK_BLK] = x[k * TOK_BLK..][..TOK_BLK].try_into().unwrap();
            for (o, &v) in acc.iter_mut().zip(xk) {
                *o += a * v;
            }
        }
        out[t0..t0 + TOK_BLK].copy_from_slice(&acc);
    }
}

/// [`dot_row_packed`] for [`ROW_BLK`] decoded rows at once: one activation load
/// feeds [`ROW_BLK`] accumulators, which cuts the activation traffic per row and
/// keeps the accumulators in registers. `out[r * n + t]` is still the ascending
/// `k` sum for row `r`, so every value is bit-identical to the per-row kernel.
fn dot_rows_packed(ws: &[f32], xp: &[f32], cols: usize, n: usize, out: &mut [f32]) {
    debug_assert_eq!(ws.len(), ROW_BLK * cols);
    debug_assert_eq!(out.len(), ROW_BLK * n);
    for b in 0..n.div_ceil(TOK_BLK) {
        let t0 = b * TOK_BLK;
        let tn = (n - t0).min(TOK_BLK);
        let x = &xp[b * cols * TOK_BLK..];
        if tn < TOK_BLK {
            for r in 0..ROW_BLK {
                dot_tail_packed(
                    &ws[r * cols..(r + 1) * cols],
                    x,
                    tn,
                    &mut out[r * n..(r + 1) * n],
                    t0,
                );
            }
            continue;
        }
        let mut acc = [[0.0f32; TOK_BLK]; ROW_BLK];
        for k in 0..cols {
            let xk: &[f32; TOK_BLK] = x[k * TOK_BLK..][..TOK_BLK].try_into().unwrap();
            for r in 0..ROW_BLK {
                let a = ws[r * cols + k];
                for (o, &v) in acc[r].iter_mut().zip(xk) {
                    *o += a * v;
                }
            }
        }
        for r in 0..ROW_BLK {
            out[r * n + t0..r * n + t0 + TOK_BLK].copy_from_slice(&acc[r]);
        }
    }
}

/// Short last block of [`dot_rows_packed`]: `tn < TOK_BLK` real tokens.
fn dot_tail_packed(w: &[f32], x: &[f32], tn: usize, out: &mut [f32], t0: usize) {
    out[t0..t0 + tn].fill(0.0);
    for (k, &a) in w.iter().enumerate() {
        for (o, &v) in out[t0..t0 + tn].iter_mut().zip(&x[k * TOK_BLK..]) {
            *o += a * v;
        }
    }
}

/// Batch `matvec2` over several inputs of the same weight: one Rayon dispatch
/// covers every row, and each row is dequantized/decoded once for the whole
/// token batch. On AArch64, Q8_0, Q6_K and Q5_K quantize each token's
/// activation once and dot the shared weight row against all of them; their
/// results are close to, not bit-identical to, per-token `matvec2`. Every
/// other type keeps the exact path and is bit-identical to separate calls
/// (Q5_K's per-token NEON kernel is the one exception there).
pub fn matvec2_batch(g: &Gguf, name: &str, xs: &[&[f32]]) -> Result<Option<Vec<Vec<f32>>>> {
    if xs.is_empty() {
        return Ok(None);
    }
    let t = g.tensor(name)?;
    ensure!(
        t.dims.len() == 2,
        "olala: {name}: expected a 2-D weight, got dims {:?}",
        t.dims
    );
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    for x in xs {
        ensure!(x.len() == cols, "olala: {name}: {cols} cols vs {}", x.len());
    }
    check_row(t, cols)?;
    let rb = t.ty.row_bytes(cols)?;
    let raw = g.bytes(t);
    let fast = fast_active();
    let n = xs.len();
    if fast && q8_batch_enabled(t.ty, cols) {
        let plan = ActPlan::new(t.ty, xs, true)?;
        let per_row: Vec<Vec<f32>> = (0..rows.div_ceil(ROW_BLK))
            .into_par_iter()
            .map_init(
                || vec![0.0f32; 8 * TOK_TASK],
                |scratch, grp| {
                    let mut vals = vec![0.0f32; ROW_BLK * n];
                    let r0 = grp * ROW_BLK;
                    let rn = ROW_BLK.min(rows - r0);
                    for i in 0..rn {
                        let src = &raw[(r0 + i) * rb..(r0 + i + 1) * rb];
                        let out = &mut vals[i * n..(i + 1) * n];
                        for t0 in (0..n).step_by(TOK_TASK) {
                            let t1 = (t0 + TOK_TASK).min(n);
                            plan.dot(t.ty, src, cols, t0, t1, &mut out[t0..t1], scratch);
                        }
                    }
                    vals
                },
            )
            .collect();
        return Ok(Some(untranspose_rows(&per_row, rows, n)));
    }
    // The exact path shares the decoded row across tokens; pack the activations
    // once so its weight stream stays contiguous per token block.
    let share_row = can_share_row(fast, t.ty);
    let xp = if share_row {
        pack_activations(xs, cols)
    } else {
        Vec::new()
    };
    // Q6_K's fast kernel decodes 210 bytes per token. With the row decoded once
    // it can be replayed for every token, and blocking the tokens keeps the
    // activation block in L2 while a whole row group streams past.
    #[cfg(target_arch = "aarch64")]
    let decoded_q6k = !share_row && t.ty == GgmlType::Q6K;
    // No `with_min_len`: one row group per job measured fastest at both 32 and
    // 64 threads, where balancing the pool matters more than the per-job overhead.
    let per_row: Vec<Vec<f32>> = (0..rows.div_ceil(ROW_BLK))
        .into_par_iter()
        .map_init(
            || vec![0.0f32; ROW_BLK * cols],
            |scratch, grp| {
                let mut vals = vec![0.0f32; ROW_BLK * n];
                let r0 = grp * ROW_BLK;
                let rn = ROW_BLK.min(rows - r0);
                #[cfg(target_arch = "aarch64")]
                if decoded_q6k {
                    for i in 0..rn {
                        let src = &raw[(r0 + i) * rb..(r0 + i + 1) * rb];
                        quant::dequant(t.ty, src, &mut scratch[i * cols..(i + 1) * cols])
                            .expect("olala: dequant row");
                    }
                    for t0 in (0..n).step_by(TOK_TASK) {
                        let t1 = (t0 + TOK_TASK).min(n);
                        for i in 0..rn {
                            let w = &scratch[i * cols..(i + 1) * cols];
                            for t in t0..t1 {
                                vals[i * n + t] = q6k_decoded_dot(w, xs[t]);
                            }
                        }
                    }
                    return vals;
                }
                for i in 0..rn {
                    let src = &raw[(r0 + i) * rb..(r0 + i + 1) * rb];
                    if share_row {
                        quant::dequant(t.ty, src, &mut scratch[i * cols..(i + 1) * cols])
                            .expect("olala: dequant row");
                    } else {
                        dot_row_many(t.ty, src, xs, &mut vals[i * n..(i + 1) * n], fast, scratch);
                    }
                }
                if share_row {
                    if rn == ROW_BLK {
                        dot_rows_packed(scratch, &xp, cols, n, &mut vals);
                    } else {
                        for i in 0..rn {
                            dot_row_packed(
                                &scratch[i * cols..(i + 1) * cols],
                                &xp,
                                cols,
                                n,
                                &mut vals[i * n..(i + 1) * n],
                            );
                        }
                    }
                }
                vals
            },
        )
        .collect();
    Ok(Some(untranspose_rows(&per_row, rows, n)))
}

/// `per_row[grp][i * n + t]` (row-group-major, token-minor) -> `out[t][row]`.
fn untranspose_rows(per_row: &[Vec<f32>], rows: usize, n: usize) -> Vec<Vec<f32>> {
    let mut out = vec![vec![0.0f32; rows]; n];
    out.par_iter_mut().enumerate().for_each(|(t, o)| {
        for (grp, vals) in per_row.iter().enumerate() {
            let r0 = grp * ROW_BLK;
            let rn = ROW_BLK.min(rows - r0);
            for i in 0..rn {
                o[r0 + i] = vals[i * n + t];
            }
        }
    });
    out
}

/// Batch `matvec3` over `(expert, input)` pairs, grouping the pairs of one
/// expert so its weight rows are decoded once and shared. On AArch64, Q8_0,
/// Q6_K and Q5_K quantize each group's activations once and dot the shared
/// weight rows against all of them; their results are close to, not
/// bit-identical to, per-pair `matvec3`. Every other type keeps the exact path
/// and is bit-identical to separate calls (Q5_K's per-token NEON kernel is the
/// one exception there).
pub fn matvec3_batch(
    g: &Gguf,
    name: &str,
    experts: &[usize],
    xs: &[&[f32]],
) -> Result<Option<Vec<Vec<f32>>>> {
    if experts.is_empty() {
        return Ok(None);
    }
    ensure!(
        xs.len() == experts.len(),
        "olala: experts/xs length mismatch"
    );
    let t = g.tensor(name)?;
    ensure!(
        t.dims.len() == 3,
        "olala: {name}: expected a 3-D expert weight, got dims {:?}",
        t.dims
    );
    let cols = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let n_exp = t.dims[2] as usize;
    let rb = t.ty.row_bytes(cols)?;
    let per = rows * rb;
    let raw = g.bytes(t);
    for (&e, xi) in experts.iter().zip(xs) {
        ensure!(e < n_exp, "olala: expert {e} out of range for {name}");
        ensure!(xi.len() == cols, "olala: {name}: {cols} cols vs input");
    }
    check_row(t, cols)?;
    let fast = fast_active();
    let mut order: Vec<usize> = (0..experts.len()).collect();
    order.sort_by_key(|&i| experts[i]);
    let mut groups: Vec<(usize, Vec<usize>)> = Vec::new();
    for i in order {
        match groups.last_mut() {
            Some((e, ids)) if *e == experts[i] => ids.push(i),
            _ => groups.push((experts[i], vec![i])),
        }
    }
    // Task space: (expert group, row block). A group alone can be several times
    // the fair share of one thread, and a whole group's activation block can
    // exceed L2, so both the rows and the tokens are blocked inside a task.
    // 32 rows keeps a task well under a thread's fair share while still
    // amortizing per-task setup; 64 tokens keeps the activation block in L2.
    const ROW_TASK: usize = 32;
    let mut task_group: Vec<usize> = Vec::new();
    let mut task_row: Vec<usize> = Vec::new();
    for (gi, _) in groups.iter().enumerate() {
        for r0 in (0..rows).step_by(ROW_TASK) {
            task_group.push(gi);
            task_row.push(r0);
        }
    }
    let share_row = can_share_row(fast, t.ty);
    let use_q8 = fast && q8_batch_enabled(t.ty, cols);
    // Q8 path: quantize each expert group's tokens once, token-major.
    let qps: Vec<ActPlan> = if use_q8 {
        groups
            .iter()
            .map(|(_, ids)| {
                let gx: Vec<&[f32]> = ids.iter().map(|&i| xs[i]).collect();
                ActPlan::new(t.ty, &gx, true)
            })
            .collect::<Result<Vec<_>>>()?
    } else {
        Vec::new()
    };
    // Exact path: a group's tokens all use the same rows, so pack their
    // activations once per group and stream each decoded row block past them.
    let xps: Vec<Vec<f32>> = if share_row && !use_q8 {
        groups
            .iter()
            .map(|(_, ids)| {
                let gx: Vec<&[f32]> = ids.iter().map(|&i| xs[i]).collect();
                pack_activations(&gx, cols)
            })
            .collect()
    } else {
        Vec::new()
    };
    let parts: Vec<(usize, usize, Vec<f32>)> = (0..task_group.len())
        .into_par_iter()
        .map(|ti| {
            let gi = task_group[ti];
            let r0 = task_row[ti];
            let (expert, ids) = &groups[gi];
            let rn = ROW_TASK.min(rows - r0);
            let nids = ids.len();
            let base = expert * per + r0 * rb;
            let mut vals = vec![0.0f32; rn * nids];
            if use_q8 {
                let plan = &qps[gi];
                let mut scratch = vec![0.0f32; 8 * TOK_TASK];
                for t0 in (0..nids).step_by(TOK_TASK) {
                    let t1 = (t0 + TOK_TASK).min(nids);
                    for i in 0..rn {
                        let start = base + i * rb;
                        plan.dot(
                            t.ty,
                            &raw[start..start + rb],
                            cols,
                            t0,
                            t1,
                            &mut vals[i * nids + t0..i * nids + t1],
                            &mut scratch,
                        );
                    }
                }
            } else if share_row {
                let xp = &xps[gi];
                let mut scratch = vec![0.0f32; ROW_BLK * cols];
                let mut i = 0;
                while i < rn {
                    let k = ROW_BLK.min(rn - i);
                    for j in 0..k {
                        let start = base + (i + j) * rb;
                        quant::dequant(
                            t.ty,
                            &raw[start..start + rb],
                            &mut scratch[j * cols..(j + 1) * cols],
                        )
                        .expect("olala: dequant row");
                    }
                    if k == ROW_BLK {
                        dot_rows_packed(
                            &scratch,
                            xp,
                            cols,
                            nids,
                            &mut vals[i * nids..(i + ROW_BLK) * nids],
                        );
                    } else {
                        for j in 0..k {
                            dot_row_packed(
                                &scratch[j * cols..(j + 1) * cols],
                                xp,
                                cols,
                                nids,
                                &mut vals[(i + j) * nids..(i + j + 1) * nids],
                            );
                        }
                    }
                    i += k;
                }
            } else {
                // Token block outermost: its activation block stays in L2 while
                // every row streams past, instead of re-reading the whole group
                // from L3 once per row. Each value is still one fused_dot_fast.
                let gx: Vec<&[f32]> = ids.iter().map(|&i| xs[i]).collect();
                for t0 in (0..nids).step_by(TOK_TASK) {
                    let t1 = (t0 + TOK_TASK).min(nids);
                    for i in 0..rn {
                        let start = base + i * rb;
                        let row = &raw[start..start + rb];
                        let out = &mut vals[i * nids + t0..i * nids + t1];
                        for (o, x) in out.iter_mut().zip(&gx[t0..t1]) {
                            *o = fused_dot_fast(t.ty, row, x);
                        }
                    }
                }
            }
            (gi, r0, vals)
        })
        .collect();
    let mut out: Vec<Vec<f32>> = vec![Vec::new(); experts.len()];
    for (gi, r0, vals) in parts {
        let ids = &groups[gi].1;
        let nids = ids.len();
        for (i, chunk) in vals.chunks(nids).enumerate() {
            for (p, &id) in ids.iter().enumerate() {
                if out[id].is_empty() {
                    out[id] = vec![0.0f32; rows];
                }
                out[id][r0 + i] = chunk[p];
            }
        }
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::GgmlType;
    use std::path::Path;

    #[test]
    fn dot_uses_one_accumulator() {
        assert_eq!(dot_exact(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
        assert_eq!(dot_exact(&[], &[]), 0.0);
    }

    /// Serial reference: identical byte slice, dequant call and one-accumulator
    /// dot per row as the pre-parallel implementation.
    fn serial_rows(
        ty: GgmlType,
        raw: &[u8],
        cols: usize,
        rows: usize,
        base: usize,
        x: &[f32],
    ) -> Vec<f32> {
        let rb = ty.row_bytes(cols).expect("olala: row_bytes");
        (0..rows)
            .map(|r| {
                let mut w = vec![0.0f32; cols];
                let start = base + r * rb;
                quant::dequant(ty, &raw[start..start + rb], &mut w);
                dot_exact(&w, x)
            })
            .collect()
    }

    fn assert_bits_eq(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (&a, &b)) in got.iter().zip(want).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "row {i} differs");
        }
    }

    /// Quantized-activation dots change the arithmetic on purpose: compare by
    /// cosine and relative L2 drift instead of bits.
    fn assert_close(got: &[f32], want: &[f32], what: &str) {
        assert_close_with(got, want, what, 0.999, 5e-2);
    }

    /// Q8_0 activation blocks are only 32 wide with an f16 scale, so a 384-wide
    /// latent with outliers drifts more than the K-quant paths; this is the one
    /// case that needs the looser bound.
    fn assert_close_q80(got: &[f32], want: &[f32], what: &str) {
        assert_close_with(got, want, what, 0.995, 1e-1);
    }

    fn assert_close_with(got: &[f32], want: &[f32], what: &str, min_cos: f64, max_rel: f64) {
        assert_eq!(got.len(), want.len());
        let (mut dd, mut aa, mut bb, mut ab) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in got.iter().zip(want) {
            let (a, b) = (a as f64, b as f64);
            dd += (a - b) * (a - b);
            aa += a * a;
            bb += b * b;
            ab += a * b;
        }
        let rel = (dd / bb.max(1e-30)).sqrt();
        let cos = ab / (aa * bb).sqrt().max(1e-30);
        assert!(
            cos >= min_cos && rel < max_rel,
            "{what}: cos {cos:.6} rel_l2 {rel:.3e}"
        );
    }

    #[test]
    fn parallel_matvec_is_bit_identical_to_serial() {
        let paths = [
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf",
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf",
        ];
        let mut checked = false;
        for path in paths {
            let path = Path::new(path);
            if !path.exists() {
                eprintln!("skipping: pinned GGUF {path:?} not present");
                continue;
            }
            let g = Gguf::open(path).unwrap();
            let name = "blk.0.ffn_gate_inp.weight";
            let t = g.tensor(name).unwrap();
            let cols = t.dims[0] as usize;
            let rows = t.dims[1] as usize;
            let x: Vec<f32> = (0..cols).map(|i| ((i % 17) as f32 - 8.0) * 0.125).collect();
            let want = serial_rows(t.ty, g.bytes(t), cols, rows, 0, &x);
            assert_bits_eq(&matvec2_impl(&g, name, &x, false).unwrap(), &want);
            checked = true;

            let name = "blk.0.ffn_up_exps.weight";
            let t = g.tensor(name).unwrap();
            let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
            let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
            let x: Vec<f32> = (0..cols).map(|i| ((i % 13) as f32 - 6.0) * 0.25).collect();
            for expert in 0..2 {
                let want = serial_rows(t.ty, g.bytes(t), cols, rows, expert * rows * rb, &x);
                assert_bits_eq(&matvec3_impl(&g, name, expert, &x, false).unwrap(), &want);
            }
            checked = true;
        }
        if !checked {
            // CI hosts have no pinned GGUFs; skip instead of failing.
            eprintln!("skipping: no pinned GGUF with an exact weight row installed");
        }
    }

    #[test]
    fn batched_matvec_matches_per_token() {
        let path = Path::new("/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf");
        if !path.exists() {
            eprintln!("skipping: pinned GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        for name in [
            "blk.0.ffn_gate_inp.weight",
            "blk.0.ffn_latent_down.weight",
            "blk.0.ffn_up_shexp.weight",
            "blk.0.ffn_down_shexp.weight",
        ] {
            let cols = g.tensor(name).unwrap().dims[0] as usize;
            // 11 tokens: more than one 8-token block, so a multi-block batch
            // is covered.
            let xs: Vec<Vec<f32>> = (0..11)
                .map(|k| {
                    (0..cols)
                        .map(|i| ((i + 7 * k) % 19) as f32 * 0.125 - 1.0)
                        .collect()
                })
                .collect();
            let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            let ty = g.tensor(name).unwrap().ty;
            let got = matvec2_batch(&g, name, &refs).unwrap().unwrap();
            for (k, x) in xs.iter().enumerate() {
                let want = matvec2(&g, name, x).unwrap();
                if q8_batch_enabled(ty, cols) {
                    assert_close(&got[k], &want, name);
                } else {
                    assert_bits_eq(&got[k], &want);
                }
            }
        }

        let name = "blk.0.ffn_up_exps.weight";
        let cols = g.tensor(name).unwrap().dims[0] as usize;
        let xs: Vec<Vec<f32>> = (0..10)
            .map(|k| {
                (0..cols)
                    .map(|i| ((i + 5 * k) % 23) as f32 * 0.0625 - 0.5)
                    .collect()
            })
            .collect();
        let experts = [3usize, 0, 3, 1, 0, 3, 0, 1, 3, 0];
        let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let ty = g.tensor(name).unwrap().ty;
        let got = matvec3_batch(&g, name, &experts, &refs).unwrap().unwrap();
        for i in 0..experts.len() {
            let want = matvec3(&g, name, experts[i], &xs[i]).unwrap();
            if q8_batch_enabled(ty, cols) {
                assert_close(&got[i], &want, name);
            } else {
                assert_bits_eq(&got[i], &want);
            }
        }

        // Q5_K is outside the NEON fast set, so the exact path shares each
        // decoded row across tokens. Compare it with the previous per-row
        // dequant + per-token scalar dot on a pinned expert stack.
        let path = Path::new("/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q5_k_m.gguf");
        if !path.exists() {
            eprintln!("skipping: pinned Q5_K GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let name = "blk.4.ffn_down_exps.weight";
        let t = g.tensor(name).unwrap();
        assert_eq!(t.ty, GgmlType::Q5K);
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
        // 43 tokens keeps a short last packed block on the long expert run.
        let n = 43;
        let xs: Vec<Vec<f32>> = (0..n)
            .map(|k| {
                (0..cols)
                    .map(|i| ((i + 11 * k) % 29) as f32 * 0.0625 - 0.75)
                    .collect()
            })
            .collect();
        // Most tokens on expert 0 and a shorter run on expert 1, so both full
        // packed blocks and a short last block are compared.
        let experts: Vec<usize> = (0..n).map(|i| usize::from(i % 5 == 4)).collect();
        let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let got = matvec3_batch(&g, name, &experts, &refs).unwrap().unwrap();
        for i in 0..n {
            let want = serial_rows(t.ty, g.bytes(t), cols, rows, experts[i] * rows * rb, &xs[i]);
            if q8_batch_enabled(t.ty, cols) {
                assert_close(&got[i], &want, name);
            } else {
                assert_bits_eq(&got[i], &want);
            }
        }

        // The Q8_0 expert stack and the Q6_K 2-D weight take the quantized
        // batch paths when their opt-in switches are set; pin both against the
        // exact rows then.
        if cfg!(target_arch = "aarch64") {
            let name = "blk.0.ffn_up_exps.weight";
            let t = g.tensor(name).unwrap();
            assert_eq!(t.ty, GgmlType::Q8_0);
            let (cols, rows, n_exp) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
            let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
            let n = 10usize;
            let xs: Vec<Vec<f32>> = (0..n)
                .map(|k| {
                    (0..cols)
                        .map(|i| ((i + 3 * k) % 17) as f32 * 0.125 - 1.0)
                        .collect()
                })
                .collect();
            let experts: Vec<usize> = (0..n).map(|i| (i * 37) % n_exp).collect();
            let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            if q8_batch_enabled(t.ty, cols) {
                let got = matvec3_batch(&g, name, &experts, &refs).unwrap().unwrap();
                for i in 0..n {
                    let want =
                        serial_rows(t.ty, g.bytes(t), cols, rows, experts[i] * rows * rb, &xs[i]);
                    assert_close_q80(&got[i], &want, name);
                }
            } else {
                eprintln!("skipping: Q8_0 batch path disabled (set OLALA_Q8_DOTS_Q80=1)");
            }

            let name = "blk.0.ffn_down_shexp.weight";
            let t = g.tensor(name).unwrap();
            assert_eq!(t.ty, GgmlType::Q6K);
            let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
            let xs: Vec<Vec<f32>> = (0..9)
                .map(|k| {
                    (0..cols)
                        .map(|i| ((i + 5 * k) % 13) as f32 * 0.0625 - 0.25)
                        .collect()
                })
                .collect();
            let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            if q8_batch_enabled(t.ty, cols) {
                let got = matvec2_batch(&g, name, &refs).unwrap().unwrap();
                for (k, x) in xs.iter().enumerate() {
                    let want = serial_rows(t.ty, g.bytes(t), cols, rows, 0, x);
                    assert_close(&got[k], &want, name);
                }
            } else {
                eprintln!("skipping: Q6_K batch path disabled (set OLALA_Q8_DOTS_Q6K=1)");
            }
        } else {
            eprintln!("skipping: quantized batch dots are AArch64-only");
        }
    }

    /// Q5_K's per-token NEON kernel changes the reduction order and fuses the
    /// multiply-add, so compare it with the exact path by drift, not bits.
    fn assert_q5k_close(exact: &[f32], fast: &[f32]) {
        let (mut aa, mut bb, mut ab, mut dd) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
        for (&a, &b) in exact.iter().zip(fast) {
            let (a, b) = (a as f64, b as f64);
            aa += a * a;
            bb += b * b;
            ab += a * b;
            dd += (a - b) * (a - b);
        }
        let cos = ab / (aa * bb).sqrt().max(1e-30);
        let rel = dd.sqrt() / aa.sqrt().max(1e-30);
        eprintln!("Q5K per-token vs exact: cos {cos:.10} rel_l2 {rel:.3e}");
        assert!(cos >= 0.999_999, "Q5K per-token cosine drift: {cos}");
        assert!(rel < 1e-5, "Q5K per-token relative drift: {rel:.3e}");
    }

    /// Pin Q5_K's two approximations on one pinned tensor: the batched path
    /// (Q8_K activation, or exact when disabled) against the exact dequant
    /// rows, and the per-token fused NEON kernel against the same exact rows.
    #[test]
    fn q5k_batch_matches_exact_and_per_token_is_close() {
        let path = Path::new("/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q5_k_m.gguf");
        if !path.exists() {
            eprintln!("skipping: pinned Q5_K GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let name = "blk.0.ffn_latent_down.weight";
        let t = g.tensor(name).unwrap();
        assert_eq!(t.ty, GgmlType::Q5K);
        let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
        let xs: Vec<Vec<f32>> = (0..9)
            .map(|k| {
                (0..cols)
                    .map(|i| ((i + 7 * k) % 23) as f32 * 0.0625 - 0.5)
                    .collect()
            })
            .collect();
        let refs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
        let got = matvec2_batch(&g, name, &refs).unwrap().unwrap();
        for (k, x) in xs.iter().enumerate() {
            let exact = serial_rows(t.ty, g.bytes(t), cols, rows, 0, x);
            if q8_batch_enabled(t.ty, cols) {
                assert_close(&got[k], &exact, name);
            } else {
                assert_bits_eq(&got[k], &exact);
            }
            assert_q5k_close(&exact, &matvec2(&g, name, x).unwrap());
        }
    }

    /// Reference: the exact pre-fused path, one dequantized row + one accumulator.
    fn dequant_dot(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
        let mut w = vec![0.0f32; x.len()];
        quant::dequant(ty, row, &mut w);
        dot_exact(&w, x)
    }

    fn assert_fused_bits(ty: GgmlType, row: &[u8], x: &[f32], tag: &str) {
        let want = dequant_dot(ty, row, x);
        let got = fused_dot(ty, row, x);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{tag}: {ty:?} fused dot differs: {got} != {want}"
        );
    }

    fn lcg_byte(s: &mut u64) -> u8 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*s >> 56) as u8
    }

    #[test]
    fn fused_dot_matches_dequant_dot_synthetic() {
        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Bf16,
            GgmlType::Q8_0,
            GgmlType::Q6K,
        ];
        let cols = 256;
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.0625)
            .collect();
        for (ti, ty) in types.iter().enumerate() {
            for variant in 0..3 {
                let rb = ty.row_bytes(cols).expect("olala: row_bytes");
                let mut seed = 0x9E37_79B9_7F4A_7C15u64
                    .wrapping_add((ti as u64) << 32)
                    .wrapping_add(variant);
                let mut raw = vec![0u8; rb];
                for b in &mut raw {
                    *b = lcg_byte(&mut seed);
                }
                // Keep scales finite so the comparison exercises normal f32 rounding.
                let (_, bb) = ty.block();
                match ty {
                    GgmlType::F32 => {
                        for (c, &v) in raw.chunks_exact_mut(4).zip(&x) {
                            c.copy_from_slice(&v.to_le_bytes());
                        }
                    }
                    GgmlType::F16 | GgmlType::Bf16 => {
                        for (j, c) in raw.chunks_exact_mut(2).enumerate() {
                            let v = ((j % 29) as f32 - 14.0) * 0.25;
                            let bits = if *ty == GgmlType::F16 {
                                half::f16::from_f32(v).to_le_bytes()
                            } else {
                                ((v.to_bits() >> 16) as u16).to_le_bytes()
                            };
                            c.copy_from_slice(&bits);
                        }
                    }
                    GgmlType::Q8_0 => {
                        for b in raw.chunks_exact_mut(bb) {
                            let d = half::f16::from_f32(((ti as f32) + 1.0) * 0.0078125);
                            b[..2].copy_from_slice(&d.to_le_bytes());
                        }
                    }
                    GgmlType::Q6K => {
                        for b in raw.chunks_exact_mut(bb) {
                            let d = half::f16::from_f32(((ti as f32) + 1.0) * 0.00390625);
                            b[208..210].copy_from_slice(&d.to_le_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
                assert_fused_bits(*ty, &raw, &x, &format!("synthetic variant {variant}"));
            }
        }
    }

    /// Opt-in NEON kernel: same inputs, different reduction order. Report
    /// cosine/max-abs across a vector of row dots (a cosine of two scalars
    /// would always be 1); do not require bit equality.
    #[test]
    fn fast_dot_agrees_with_scalar_synthetic() {
        let types = [
            GgmlType::F32,
            GgmlType::F16,
            GgmlType::Bf16,
            GgmlType::Q8_0,
            GgmlType::Q6K,
            GgmlType::Q5K,
        ];
        let (cols, rows) = (256usize, 64usize);
        // Non-power-of-two factors make the f32 products inexact so the two
        // reduction orders actually differ (nice binary fractions do not).
        let x: Vec<f32> = (0..cols)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.0712304)
            .collect();
        for (ti, ty) in types.iter().enumerate() {
            let rb = ty.row_bytes(cols).expect("olala: row_bytes");
            let (_, bb) = ty.block();
            let mut scalar = vec![0.0f32; rows];
            let mut fast = vec![0.0f32; rows];
            for r in 0..rows {
                let mut seed = 0x9E37_79B9_7F4A_7C15u64
                    .wrapping_add((ti as u64) << 32)
                    .wrapping_add(r as u64);
                let mut raw = vec![0u8; rb];
                for b in &mut raw {
                    *b = lcg_byte(&mut seed);
                }
                match ty {
                    GgmlType::F32 => {
                        for c in raw.chunks_exact_mut(4) {
                            // Finite positive f32 in [0.25, 0.5), random mantissa.
                            let bits = 0x3E80_0000u32
                                | ((lcg_byte(&mut seed) as u32) << 16)
                                | ((lcg_byte(&mut seed) as u32) << 8)
                                | lcg_byte(&mut seed) as u32;
                            c.copy_from_slice(&bits.to_le_bytes());
                        }
                    }
                    GgmlType::F16 | GgmlType::Bf16 => {
                        for (j, c) in raw.chunks_exact_mut(2).enumerate() {
                            let v = (j % 29) as f32 * 0.137 - 2.0;
                            let bits = if *ty == GgmlType::F16 {
                                half::f16::from_f32(v).to_le_bytes()
                            } else {
                                ((v.to_bits() >> 16) as u16).to_le_bytes()
                            };
                            c.copy_from_slice(&bits);
                        }
                    }
                    GgmlType::Q8_0 => {
                        for b in raw.chunks_exact_mut(bb) {
                            let d = half::f16::from_f32(((ti as f32) + 1.0) * 0.01371625);
                            b[..2].copy_from_slice(&d.to_le_bytes());
                        }
                    }
                    GgmlType::Q6K => {
                        for b in raw.chunks_exact_mut(bb) {
                            let d = half::f16::from_f32(((ti as f32) + 1.0) * 0.00513725);
                            b[208..210].copy_from_slice(&d.to_le_bytes());
                        }
                    }
                    GgmlType::Q5K => {
                        for b in raw.chunks_exact_mut(bb) {
                            let d = half::f16::from_f32(((ti as f32) + 1.0) * 0.00213725);
                            let dmin = half::f16::from_f32(((ti as f32) + 1.0) * 0.00113725);
                            b[..2].copy_from_slice(&d.to_le_bytes());
                            b[2..4].copy_from_slice(&dmin.to_le_bytes());
                        }
                    }
                    _ => unreachable!(),
                }
                scalar[r] = fused_dot(*ty, &raw, &x);
                fast[r] = fused_dot_fast(*ty, &raw, &x);
            }
            let dot: f64 = scalar
                .iter()
                .zip(&fast)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let sa: f64 = scalar.iter().map(|&v| v as f64 * v as f64).sum();
            let sb: f64 = fast.iter().map(|&v| v as f64 * v as f64).sum();
            let cos = dot / (sa * sb).sqrt().max(1e-30);
            let max_abs = scalar
                .iter()
                .zip(&fast)
                .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs() as f64));
            eprintln!("FAST {ty:?}: cos {cos:.10} max_abs {max_abs:.3e}");
            assert!(cos >= 0.999, "{ty:?} fast dot drift: cos {cos}");
        }
    }

    /// Q6_K gets a four-wide NEON accumulator in the fast path. Report cosine
    /// and max-abs over a vector of row dots (a single scalar cosine would
    /// always be 1); the reduction order differs, so do not assert bit equality.
    #[test]
    fn fast_q6k_dot_agrees_with_scalar() {
        fn agreement(scalar: &[f32], fast: &[f32]) -> (f64, f64) {
            let dot: f64 = scalar
                .iter()
                .zip(fast)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let sa: f64 = scalar.iter().map(|&v| v as f64 * v as f64).sum();
            let sb: f64 = fast.iter().map(|&v| v as f64 * v as f64).sum();
            let cos = dot / (sa * sb).sqrt().max(1e-30);
            let max_abs = scalar
                .iter()
                .zip(fast)
                .fold(0.0f64, |m, (&a, &b)| m.max((a - b).abs() as f64));
            (cos, max_abs)
        }

        let x: Vec<f32> = (0..256)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.0712304)
            .collect();

        // Synthetic blocks: random bytes with a finite f16 `d`, like the other
        // fast-dot tests. Non-binary-fraction activations make the two reduction
        // orders actually differ.
        let mut scalar = Vec::new();
        let mut fast = Vec::new();
        for r in 0..64usize {
            let mut seed = 0x9E37_79B9_7F4A_7C15u64.wrapping_add(r as u64);
            let mut raw = vec![0u8; 210];
            for b in &mut raw {
                *b = lcg_byte(&mut seed);
            }
            let d = half::f16::from_f32(0.00513725);
            raw[208..210].copy_from_slice(&d.to_le_bytes());
            scalar.push(fused_dot(GgmlType::Q6K, &raw, &x));
            fast.push(fused_dot_fast(GgmlType::Q6K, &raw, &x));
        }
        let (cos, max_abs) = agreement(&scalar, &fast);
        let differ = scalar
            .iter()
            .zip(&fast)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!("FAST Q6K synthetic: cos {cos:.10} max_abs {max_abs:.3e} differ {differ}/64");
        assert!(cos >= 0.999, "synthetic Q6K fast dot drift: cos {cos}");
        assert!(
            max_abs < 1e-3,
            "synthetic Q6K fast dot drift: max_abs {max_abs}"
        );
        if fast_neon_supported(GgmlType::Q6K) {
            assert!(
                differ > 0,
                "synthetic Q6K fast dot never differs: the reduction orders are not exercised"
            );
        }

        // Real Q6_K weights from the pinned export, if installed.
        let path = Path::new("/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q6_k.gguf");
        if !path.exists() {
            eprintln!("skipping: pinned Q6_K GGUF {path:?} not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let mut names: Vec<String> = g.tensors.keys().cloned().collect();
        names.sort();
        let Some(name) = names.into_iter().find(|n| {
            let t = &g.tensors[n];
            t.ty == GgmlType::Q6K && t.dims.len() >= 2 && t.dims[0] as usize % 256 == 0
        }) else {
            eprintln!("skipping: no Q6_K row matrix in pinned GGUF");
            return;
        };
        let t = &g.tensors[&name];
        let cols = t.dims[0] as usize;
        let raw = g.bytes(t);
        let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
        let rows = t.dims[1..].iter().fold(1usize, |a, d| a * *d as usize);
        let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.125).collect();
        let mut scalar = Vec::new();
        let mut fast = Vec::new();
        for r in (0..rows).step_by((rows / 64).max(1)).take(64) {
            let row = &raw[r * rb..(r + 1) * rb];
            scalar.push(fused_dot(GgmlType::Q6K, row, &x));
            fast.push(fused_dot_fast(GgmlType::Q6K, row, &x));
        }
        let (cos, max_abs) = agreement(&scalar, &fast);
        let differ = scalar
            .iter()
            .zip(&fast)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count();
        eprintln!(
            "FAST Q6K pinned {name} rows ({}x{}): cos {cos:.10} max_abs {max_abs:.3e} differ {differ}/{}",
            rows,
            cols,
            scalar.len()
        );
        assert!(cos >= 0.999, "pinned Q6K fast dot drift: cos {cos}");
        assert!(
            max_abs < 1e-3,
            "pinned Q6K fast dot drift: max_abs {max_abs}"
        );
        if fast_neon_supported(GgmlType::Q6K) {
            assert!(
                differ > 0,
                "pinned Q6K fast dot never differs: the test exercises nothing"
            );
        }
    }

    /// The batched Q6_K path decodes a row once and replays the fast kernel's
    /// FMA order over the decoded weights; every token must match the per-token
    /// fast kernel bit for bit.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn decoded_q6k_dot_is_bit_identical_to_fast() {
        let x: Vec<f32> = (0..512)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.0712304)
            .collect();
        let mut w = vec![0.0f32; 512];
        for r in 0..64usize {
            let mut seed = 0x517C_C1B7_2722_0A95u64.wrapping_add(r as u64);
            let mut raw = vec![0u8; 420];
            for b in &mut raw {
                *b = lcg_byte(&mut seed);
            }
            for blk in 0..2 {
                let d = half::f16::from_f32(0.00513725 * (blk + 1) as f32);
                raw[blk * 210 + 208..blk * 210 + 210].copy_from_slice(&d.to_le_bytes());
            }
            quant::dequant(GgmlType::Q6K, &raw, &mut w);
            let want = fused_dot_fast(GgmlType::Q6K, &raw, &x);
            let got = q6k_decoded_dot(&w, &x);
            assert_eq!(got.to_bits(), want.to_bits(), "row {r} differs");
        }
    }

    /// Q5_K gets a four-wide NEON accumulator in the fast path. Report the
    /// numeric impact against the scalar kernel: max abs/rel error and how many
    /// of the row dots differ at all. The reduction order differs by design, so
    /// this checks agreement, not bit equality.
    #[test]
    fn fast_q5k_dot_agrees_with_scalar() {
        fn report(tag: &str, scalar: &[f32], fast: &[f32]) -> (f64, usize) {
            let dot: f64 = scalar
                .iter()
                .zip(fast)
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let sa: f64 = scalar.iter().map(|&v| v as f64 * v as f64).sum();
            let sb: f64 = fast.iter().map(|&v| v as f64 * v as f64).sum();
            let cos = dot / (sa * sb).sqrt().max(1e-30);
            let (mut max_abs, mut max_rel, mut differ) = (0.0f64, 0.0f64, 0usize);
            for (&a, &b) in scalar.iter().zip(fast) {
                let err = (a - b).abs() as f64;
                max_abs = max_abs.max(err);
                max_rel = max_rel.max(err / (a.abs() as f64).max(1e-30));
                differ += usize::from(a.to_bits() != b.to_bits());
            }
            eprintln!(
                "FAST Q5K {tag}: cos {cos:.10} max_abs {max_abs:.3e} max_rel {max_rel:.3e} \
                 differ {differ}/{}",
                scalar.len()
            );
            assert!(cos >= 0.999, "{tag}: Q5K fast dot drift: cos {cos}");
            assert!(
                max_rel < 1e-3,
                "{tag}: Q5K fast dot drift: max_rel {max_rel:.3e}"
            );
            (max_rel, differ)
        }

        let x: Vec<f32> = (0..256)
            .map(|i| ((i % 23) as f32 - 11.0) * 0.0712304)
            .collect();

        let mut scalar = Vec::new();
        let mut fast = Vec::new();
        for r in 0..64usize {
            let mut seed = 0x9E37_79B9_7F4A_7C15u64.wrapping_add(r as u64);
            let mut raw = vec![0u8; 176];
            for b in &mut raw {
                *b = lcg_byte(&mut seed);
            }
            let d = half::f16::from_f32(0.00313725);
            let dmin = half::f16::from_f32(0.00113725);
            raw[..2].copy_from_slice(&d.to_le_bytes());
            raw[2..4].copy_from_slice(&dmin.to_le_bytes());
            scalar.push(fused_dot(GgmlType::Q5K, &raw, &x));
            fast.push(fused_dot_fast(GgmlType::Q5K, &raw, &x));
        }
        let (_, differ) = report("synthetic", &scalar, &fast);
        if cfg!(target_arch = "aarch64") && q5k_neon_enabled() {
            assert!(
                differ > 0,
                "synthetic Q5K NEON path matched the scalar bits"
            );
        }

        let path = Path::new("/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q5_k_m.gguf");
        if !path.exists() {
            eprintln!("skipping: pinned Q5_K GGUF {path:?} not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let t = g.tensor("blk.4.ffn_down_exps.weight").unwrap();
        assert_eq!(t.ty, GgmlType::Q5K);
        assert!(t.dims.len() >= 2 && t.dims[0] as usize % 256 == 0);
        let cols = t.dims[0] as usize;
        let raw = g.bytes(t);
        let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
        let rows = t.dims[1..].iter().fold(1usize, |a, d| a * *d as usize);
        let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.125).collect();
        let mut scalar = Vec::new();
        let mut fast = Vec::new();
        for r in (0..rows).step_by((rows / 64).max(1)).take(64) {
            let row = &raw[r * rb..(r + 1) * rb];
            scalar.push(fused_dot(GgmlType::Q5K, row, &x));
            fast.push(fused_dot_fast(GgmlType::Q5K, row, &x));
        }
        report(
            &format!("pinned {} rows ({}x{})", scalar.len(), rows, cols),
            &scalar,
            &fast,
        );
    }

    #[test]
    fn fused_dot_matches_dequant_dot_pinned_gguf() {
        let paths = [
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf",
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q6_k.gguf",
            "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf",
        ];
        let mut seen = std::collections::HashSet::new();
        for path in paths {
            let path = Path::new(path);
            if !path.exists() {
                eprintln!("skipping: pinned GGUF {path:?} not present");
                continue;
            }
            let g = Gguf::open(path).unwrap();
            for t in g.tensors.values() {
                if t.dims.len() < 2 || !fused_supported(t.ty) || !seen.insert(t.ty) {
                    continue;
                }
                let cols = t.dims[0] as usize;
                let rows = t.dims[1] as usize;
                let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
                let raw = g.bytes(t);
                let x: Vec<f32> = (0..cols).map(|i| ((i % 19) as f32 - 9.0) * 0.125).collect();
                for r in [0usize, rows / 2, rows - 1] {
                    assert_fused_bits(
                        t.ty,
                        &raw[r * rb..(r + 1) * rb],
                        &x,
                        &format!("pinned {} row {r}", t.name),
                    );
                }
            }
        }
        if seen.is_empty() {
            eprintln!("skipping: no pinned GGUF installed");
            return;
        }
        // F16 is not used by the pinned Olala exports; it is covered synthetically.
        assert!(
            seen.len() >= 4,
            "pinned GGUFs lack fused weight types: {seen:?}"
        );
    }

    #[test]
    fn pinned_gguf_weight_helpers_agree() {
        let path = Path::new("/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf");
        if !path.exists() {
            eprintln!("skipping: olala bf16 GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let t = g.tensor("blk.0.ffn_gate_inp.weight").unwrap();
        assert_eq!(t.ty, GgmlType::F32);
        assert_eq!(t.dims, vec![1536, 256]);
        let x = vec![0.5f32; 1536];
        // Exact kernel: the opt-in NEON kernel has a different reduction order,
        // so this bit-level helper check must select the scalar path explicitly.
        let y = matvec2_impl(&g, "blk.0.ffn_gate_inp.weight", &x, false).unwrap();
        assert_eq!(y.len(), 256);
        let w = f32_vec(&g, "blk.0.ffn_gate_inp.weight").unwrap();
        for r in [0, 7, 255] {
            assert_eq!(y[r], dot_exact(&w[r * 1536..(r + 1) * 1536], &x));
        }
        // 3-D indexing: expert 0 starts at byte 0 and expert 1 after `rows * rb`.
        let up = g.tensor("blk.0.ffn_up_exps.weight").unwrap();
        assert_eq!(up.dims, vec![384, 768, 256]);
        let x = vec![1.0f32; 384];
        let y0 = matvec3(&g, "blk.0.ffn_up_exps.weight", 0, &x).unwrap();
        let y1 = matvec3(&g, "blk.0.ffn_up_exps.weight", 1, &x).unwrap();
        assert_eq!(y0.len(), 768);
        assert_eq!(y1.len(), 768);
        assert_eq!(
            dequant_row(&g, "blk.0.ffn_up_exps.weight", 0)
                .unwrap()
                .len(),
            384
        );
    }

    #[test]
    fn fused_q5k_matches_dequant_then_dot() {
        // Two superblocks of pseudo-random Q5_K with finite scales.
        let mut raw = vec![0u8; 2 * 176];
        let mut seed = 0x1234_5678u32;
        for b in raw.chunks_exact_mut(176) {
            for (i, v) in b.iter_mut().enumerate() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *v = (seed >> 24) as u8;
                if i == 0 || i == 2 {
                    *v = 0x00; // low byte of a finite f16
                } else if i == 1 {
                    *v = 0x3c; // 1.0
                } else if i == 3 {
                    *v = 0x38; // 0.5
                }
            }
        }
        let x: Vec<f32> = (0..512).map(|i| (i as f32) * 0.001 - 0.25).collect();
        let mut w = vec![0.0f32; 512];
        quant::dequant(GgmlType::Q5K, &raw, &mut w).unwrap();
        let want = dot_exact(&w, &x);
        let got = fused_dot(GgmlType::Q5K, &raw, &x);
        assert_eq!(got.to_bits(), want.to_bits(), "{got} != {want}");
    }

    #[test]
    fn transposed_row_dots_match_per_token_exact() {
        // Same synthetic Q5_K row as the fused-dot test: finite scales and a
        // full 512-element activation block.
        let mut raw = vec![0u8; 2 * 176];
        let mut seed = 0x1234_5678u32;
        for b in raw.chunks_exact_mut(176) {
            for (i, v) in b.iter_mut().enumerate() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                *v = (seed >> 24) as u8;
                if i == 0 || i == 2 {
                    *v = 0x00;
                } else if i == 1 {
                    *v = 0x3c;
                } else if i == 3 {
                    *v = 0x38;
                }
            }
        }
        // Fewer tokens than one packed block, and not a multiple of it: both
        // the full-block and the tail paths run.
        for n in [5, TOK_BLK + 1] {
            let xs: Vec<Vec<f32>> = (0..n)
                .map(|t| {
                    (0..512)
                        .map(|i| ((i + 13 * t) as f32) * 0.001 - 0.25)
                        .collect()
                })
                .collect();
            let xrefs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
            let xp = pack_activations(&xrefs, 512);
            let mut ws = vec![0.0f32; ROW_BLK * 512];
            for r in 0..ROW_BLK {
                quant::dequant(GgmlType::Q5K, &raw, &mut ws[r * 512..(r + 1) * 512]).unwrap();
            }
            let want: Vec<Vec<f32>> = (0..ROW_BLK)
                .map(|r| {
                    xs.iter()
                        .map(|x| dot_exact(&ws[r * 512..(r + 1) * 512], x))
                        .collect()
                })
                .collect();
            let mut got = vec![0.0f32; ROW_BLK * n];
            dot_rows_packed(&ws, &xp, 512, n, &mut got);
            for r in 0..ROW_BLK {
                for (i, (a, b)) in got[r * n..(r + 1) * n].iter().zip(&want[r]).enumerate() {
                    assert_eq!(
                        a.to_bits(),
                        b.to_bits(),
                        "n {n} row {r} token {i}: {a} != {b}"
                    );
                }
            }
            let mut got1 = vec![0.0f32; n];
            dot_row_packed(&ws[..512], &xp, 512, n, &mut got1);
            for (i, (a, b)) in got1.iter().zip(&want[0]).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "n {n} single token {i}: {a} != {b}"
                );
            }
        }
    }
}
