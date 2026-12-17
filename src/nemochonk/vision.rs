//! ViT tower (C10 owner): the Pixtral-style vision encoder, 2x2 patch merger
//! and the vision-language adapter that turns image patches into decoder token
//! embeddings.
//!
//! Geometry from `params.json` `vision_encoder` for NemoChonk.2026.Nano:
//! hidden 2048, 16 heads of 128, intermediate 6144, 30 layers, patch 14,
//! image/max image 1540, 2x2 merge, 2D RoPE theta 1e4, RMSNorm eps 1e-5, and the
//! image placeholder ids 10/12/13. `VisionW` carries this geometry because the
//! frozen [`NemoConfig`] is text-only; the loader fills it from the same
//! `params.json` fields.
//!
//! The reference is vLLM's Pixtral implementation
//! (`vllm/model_executor/models/pixtral.py`: `VisionTransformer`,
//! `Attention`, `FeedForward`, `PatchMerger`, `VisionLanguageAdapter`):
//!
//! 1. patch convolution (`patch x patch`, stride `patch`, no bias), then RMSNorm;
//! 2. `num_hidden_layers` pre-norm blocks: RMSNorm, full multi-head attention
//!    (bidirectional over one image's patches, scale `1/sqrt(head_dim)`) with
//!    **2D RoPE**, residual, RMSNorm, SwiGLU, residual. The text decoder is
//!    NoPE; the ViT is not;
//! 3. RMSNorm (`pre_mm_projector_norm`), 2x2 merge, linear merger, then the
//!    adapter `w_in -> GELU(tanh) -> w_out` into the decoder width.
//!
//! The merged image tokens replace the `[IMG]` placeholders of the prompt: a
//! row of merged tokens ends with `[IMG_BREAK]`, the last row with `[IMG_END]`
//! (`image_token_ids` / `splice_image_tokens`). No vision weights are published
//! yet, so every path here is exercised with synthetic weights against an f64
//! reference.

use anyhow::{Result, ensure};
use rayon::prelude::*;

use super::NemoConfig;

/// `[IMG]` placeholder id (`vision_encoder.image_token_id`).
pub const IMAGE_TOKEN_ID: u32 = 10;
/// `[IMG_BREAK]` row separator (`image_break_token_id`).
pub const IMAGE_BREAK_TOKEN_ID: u32 = 12;
/// `[IMG_END]` final separator (`image_end_token_id`).
pub const IMAGE_END_TOKEN_ID: u32 = 13;
/// Longest image side the reference image processor allows (`max_image_size`).
pub const MAX_IMAGE_SIZE: usize = 1540;

/// Image normalization `[reading]`: Pixtral's image processor normalizes with
/// the CLIP mean/std (the values `src/imageproc.rs` uses too); the exact
/// mistral-common constants are not vendored, so this is the chosen reading.
const MEAN: [f32; 3] = [0.48145466, 0.4578275, 0.40821073];
const STD: [f32; 3] = [0.26862954, 0.26130258, 0.27577711];

/// Vision tower weights and geometry.
///
/// Every matrix is row-major `[rows, cols]` with `out = W x`, stored as
/// effective f32. The vision group of the index carries no block-scale or bias
/// tensors (276 tensors = 30 layers x 9 + patch_conv, ln_pre, merger,
/// pre_mm_projector_norm, w_in, w_out), so one f32 matrix per projection is
/// enough; the on-disk dtype is BF16-shaped metadata we cannot read yet.
/// Checkpoint names are given per field.
#[derive(Debug, Default, Clone)]
pub struct VisionW {
    /// Patches per side (`patch_size`, 14).
    pub patch: usize,
    /// Tower width (`hidden_size`, 2048).
    pub hidden: usize,
    /// Attention heads (`num_attention_heads`, 16).
    pub heads: usize,
    /// FFN width (`intermediate_size`, 6144).
    pub inter: usize,
    /// Patches merged per token side (`spatial_merge_size`, 2).
    pub merge: usize,
    /// 2D RoPE base (`rope_theta`, 1e4).
    pub rope_theta: f32,
    /// RMSNorm epsilon (1e-5).
    pub eps: f32,
    /// `vision_encoder.patch_conv.weight` `[hidden, 3, patch, patch]`.
    pub patch_conv: Vec<f32>,
    /// `vision_encoder.ln_pre.weight` `[hidden]`.
    pub ln_pre: Vec<f32>,
    /// `vision_encoder.transformer.layers.N` blocks, in order.
    pub layers: Vec<VitLayerW>,
    /// `patch_merger.merging_layer.weight` `[hidden, hidden * merge^2]`.
    pub merger: Vec<f32>,
    /// `pre_mm_projector_norm.weight` `[hidden]`.
    pub pre_mm_norm: Vec<f32>,
    /// `vision_language_adapter.w_in.weight` `[dim, hidden]`.
    pub w_in: Vec<f32>,
    /// `vision_language_adapter.w_out.weight` `[dim, dim]`.
    pub w_out: Vec<f32>,
}

/// One ViT transformer block.
#[derive(Debug, Default, Clone)]
pub struct VitLayerW {
    /// `attention_norm.weight` `[hidden]`.
    pub attn_norm: Vec<f32>,
    /// `attention.wq.weight` `[hidden, hidden]`.
    pub wq: Vec<f32>,
    /// `attention.wk.weight` `[hidden, hidden]`.
    pub wk: Vec<f32>,
    /// `attention.wv.weight` `[hidden, hidden]`.
    pub wv: Vec<f32>,
    /// `attention.wo.weight` `[hidden, hidden]`.
    pub wo: Vec<f32>,
    /// `ffn_norm.weight` `[hidden]`.
    pub ffn_norm: Vec<f32>,
    /// `feed_forward.w1.weight` (SwiGLU gate) `[inter, hidden]`.
    pub w_gate: Vec<f32>,
    /// `feed_forward.w3.weight` (SwiGLU up) `[inter, hidden]`.
    pub w_up: Vec<f32>,
    /// `feed_forward.w2.weight` (down) `[hidden, inter]`.
    pub w_down: Vec<f32>,
}

/// Shape constants shared by a forward pass.
#[derive(Debug, Clone, Copy)]
struct VitDims {
    hidden: usize,
    heads: usize,
    inter: usize,
    eps: f32,
}

impl VitDims {
    fn head_dim(&self) -> usize {
        self.hidden / self.heads
    }
}

impl VisionW {
    fn dims(&self) -> VitDims {
        VitDims {
            hidden: self.hidden,
            heads: self.heads,
            inter: self.inter,
            eps: self.eps,
        }
    }

    /// Checks every geometry and weight shape `embed_images` relies on.
    fn validate(&self, cfg: &NemoConfig) -> Result<()> {
        ensure!(
            self.hidden > 0 && self.heads > 0,
            "nemochonk: vision tower needs a non-zero hidden size and head count"
        );
        ensure!(
            self.hidden % self.heads == 0,
            "nemochonk: vision hidden {} is not divisible by {} heads",
            self.hidden,
            self.heads
        );
        ensure!(
            self.dims().head_dim() % 2 == 0,
            "nemochonk: 2D RoPE needs an even head width, got {}",
            self.dims().head_dim()
        );
        ensure!(
            self.patch > 0 && self.merge > 0 && self.inter > 0,
            "nemochonk: vision tower needs non-zero patch, merge and intermediate sizes"
        );
        ensure!(
            self.rope_theta > 0.0 && self.eps > 0.0,
            "nemochonk: vision tower needs a positive RoPE theta and norm epsilon"
        );
        ensure!(
            self.patch_conv.len() == self.hidden * 3 * self.patch * self.patch,
            "nemochonk: vision patch_conv has {} values, expected {}",
            self.patch_conv.len(),
            self.hidden * 3 * self.patch * self.patch
        );
        ensure!(
            self.ln_pre.len() == self.hidden,
            "nemochonk: vision ln_pre has {} values, expected {}",
            self.ln_pre.len(),
            self.hidden
        );
        for (i, layer) in self.layers.iter().enumerate() {
            layer.validate(self, i)?;
        }
        ensure!(
            self.merger.len() == self.hidden * self.hidden * self.merge * self.merge,
            "nemochonk: vision merger has {} values, expected {}",
            self.merger.len(),
            self.hidden * self.hidden * self.merge * self.merge
        );
        ensure!(
            self.pre_mm_norm.len() == self.hidden,
            "nemochonk: vision pre_mm_projector_norm has {} values, expected {}",
            self.pre_mm_norm.len(),
            self.hidden
        );
        ensure!(
            cfg.dim > 0,
            "nemochonk: vision adapter needs a non-zero decoder width"
        );
        ensure!(
            self.w_in.len() == cfg.dim * self.hidden,
            "nemochonk: vision w_in has {} values, expected {}",
            self.w_in.len(),
            cfg.dim * self.hidden
        );
        ensure!(
            self.w_out.len() == cfg.dim * cfg.dim,
            "nemochonk: vision w_out has {} values, expected {}",
            self.w_out.len(),
            cfg.dim * cfg.dim
        );
        Ok(())
    }
}

impl VitLayerW {
    fn validate(&self, v: &VisionW, i: usize) -> Result<()> {
        let (h, inter) = (v.hidden, v.inter);
        ensure!(
            self.attn_norm.len() == h,
            "nemochonk: vision layer {i} attention_norm has {} values, expected {h}",
            self.attn_norm.len()
        );
        for (name, m) in [
            ("wq", &self.wq),
            ("wk", &self.wk),
            ("wv", &self.wv),
            ("wo", &self.wo),
        ] {
            ensure!(
                m.len() == h * h,
                "nemochonk: vision layer {i} {name} has {} values, expected {}",
                m.len(),
                h * h
            );
        }
        ensure!(
            self.ffn_norm.len() == h,
            "nemochonk: vision layer {i} ffn_norm has {} values, expected {h}",
            self.ffn_norm.len()
        );
        for (name, m) in [("w1", &self.w_gate), ("w3", &self.w_up)] {
            ensure!(
                m.len() == inter * h,
                "nemochonk: vision layer {i} {name} has {} values, expected {}",
                m.len(),
                inter * h
            );
        }
        ensure!(
            self.w_down.len() == h * inter,
            "nemochonk: vision layer {i} w2 has {} values, expected {}",
            self.w_down.len(),
            h * inter
        );
        Ok(())
    }
}

/// Embeds one RGB image into image tokens `[tokens, dim]`.
///
/// `pixels` is `width * height * 3` interleaved f32 RGB in `[0, 1]`, row-major.
/// Dimensions must be multiples of `patch * merge` (the reference processor
/// resizes to that grid) and at most [`MAX_IMAGE_SIZE`] per side. The returned
/// rows replace the `[IMG]` placeholders of `image_token_ids`, in order.
///
/// Practical limits: at the 1540 px cap the tower sees 12100 patch tokens, so
/// attention is the `O(tokens^2 * hidden)` term (tens of TFLOP) and a CPU run
/// is minutes even on many cores; each activation buffer is
/// `tokens * hidden * 4` bytes (about 100 MB at the cap), which is the memory
/// floor. Independent outputs are Rayon-parallel (attention over head and
/// query token, matmuls over token rows, norms and merging over rows), which
/// never changes the per-output reduction order: one f32 accumulator over
/// ascending inputs.
pub fn embed_images(
    cfg: &NemoConfig,
    w: &VisionW,
    pixels: &[f32],
    width: usize,
    height: usize,
) -> Result<Vec<f32>> {
    w.validate(cfg)?;
    ensure!(
        width > 0 && height > 0,
        "nemochonk: image needs a non-zero width and height"
    );
    ensure!(
        width <= MAX_IMAGE_SIZE && height <= MAX_IMAGE_SIZE,
        "nemochonk: image {width}x{height} exceeds the {MAX_IMAGE_SIZE} px encoder limit"
    );
    ensure!(
        width % w.patch == 0 && height % w.patch == 0,
        "nemochonk: image {width}x{height} is not a multiple of the patch size {}",
        w.patch
    );
    ensure!(
        pixels.len() == width * height * 3,
        "nemochonk: image has {} RGB values, expected {} for {width}x{height}",
        pixels.len(),
        width * height * 3
    );
    let (rows, cols) = (height / w.patch, width / w.patch);
    ensure!(
        rows % w.merge == 0 && cols % w.merge == 0,
        "nemochonk: patch grid {rows}x{cols} is not a multiple of the {}-way merge",
        w.merge
    );

    let d = w.dims();
    let (patches, gh, gw) = patchify(pixels, width, height, w.patch);
    debug_assert_eq!((gh, gw), (rows, cols));
    let mut x = linear(&w.patch_conv, w.hidden, 3 * w.patch * w.patch, &patches);
    x = rms_norm(&x, &w.ln_pre, d.eps);

    let (cos, sin) = rope_2d(rows, cols, d.head_dim(), w.rope_theta);
    for layer in &w.layers {
        x = layer_forward(layer, &x, d, &cos, &sin);
    }

    x = rms_norm(&x, &w.pre_mm_norm, d.eps);
    let merged = merge_patches(&x, rows, cols, w.hidden, w.merge);
    let mut y = linear(&w.merger, w.hidden, w.hidden * w.merge * w.merge, &merged);
    y = linear(&w.w_in, cfg.dim, w.hidden, &y);
    for v in &mut y {
        *v = gelu_tanh(*v);
    }
    Ok(linear(&w.w_out, cfg.dim, cfg.dim, &y))
}

/// Non-overlapping `patch x patch` patches in convolution-column order
/// `(channel, kh, kw)` - the `patch_conv` weight order - with each RGB value
/// normalized by [`MEAN`]/[`STD`]. Token `row * grid_w + col`.
fn patchify(pixels: &[f32], width: usize, height: usize, patch: usize) -> (Vec<f32>, usize, usize) {
    let (gh, gw) = (height / patch, width / patch);
    let k = 3 * patch * patch;
    let mut out = vec![0f32; gh * gw * k];
    out.par_chunks_mut(k).enumerate().for_each(|(token, o)| {
        let (r, c) = (token / gw, token % gw);
        let mut i = 0;
        for ch in 0..3 {
            for kh in 0..patch {
                for kw in 0..patch {
                    let px = ((r * patch + kh) * width + c * patch + kw) * 3 + ch;
                    o[i] = (pixels[px] - MEAN[ch]) / STD[ch];
                    i += 1;
                }
            }
        }
    });
    (out, gh, gw)
}

/// `y = W x` for a row-major `[rows, cols]` matrix, applied to each row of a
/// flat `[tokens, cols]` input. Token rows run in parallel; each output keeps
/// one f32 accumulator over ascending `k`.
fn linear(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    debug_assert_eq!(x.len() % cols, 0);
    let tokens = x.len() / cols;
    let mut out = vec![0f32; tokens * rows];
    out.par_chunks_mut(rows).enumerate().for_each(|(t, o)| {
        let xt = &x[t * cols..(t + 1) * cols];
        for (r, o) in o.iter_mut().enumerate() {
            let row = &w[r * cols..(r + 1) * cols];
            *o = row.iter().zip(xt).map(|(a, b)| a * b).sum();
        }
    });
    out
}

/// RMSNorm over the last axis of a flat `[tokens, weight.len()]` buffer.
fn rms_norm(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    let width = weight.len();
    let mut out = vec![0f32; x.len()];
    out.par_chunks_mut(width)
        .enumerate()
        .for_each(|(t, row_out)| {
            let row_in = &x[t * width..(t + 1) * width];
            let mean = row_in.iter().map(|v| v * v).sum::<f32>() / width as f32;
            let scale = 1.0 / (mean + eps).sqrt();
            for i in 0..width {
                row_out[i] = row_in[i] * scale * weight[i];
            }
        });
    out
}

/// 2D RoPE cos/sin tables `[tokens, head_dim / 2]` for a `rows x cols` grid.
///
/// Pair `k` of the first `head_dim / 4` pairs rotates by the row index at
/// `theta^(-4k/head_dim)`; the remaining pairs rotate by the column index at
/// `theta^(-2(2j+1)/head_dim)`. This is the interleaved layout of the
/// reference's `precompute_freqs_cis_2d` (row frequencies in even slots,
/// column frequencies in odd slots).
fn rope_2d(rows: usize, cols: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let n_row = half.div_ceil(2);
    let freq = |i: usize| (theta as f64).powf(-2.0 * i as f64 / head_dim as f64);
    let mut cos = Vec::with_capacity(rows * cols * half);
    let mut sin = Vec::with_capacity(rows * cols * half);
    for r in 0..rows {
        for c in 0..cols {
            for k in 0..half {
                let angle = if k < n_row {
                    r as f64 * freq(2 * k)
                } else {
                    c as f64 * freq(2 * (k - n_row) + 1)
                };
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
    }
    (cos, sin)
}

/// Rotates consecutive pairs `(x[2k], x[2k+1])` of every head.
fn apply_rope(x: &mut [f32], cos: &[f32], sin: &[f32], heads: usize, head_dim: usize) {
    let half = head_dim / 2;
    x.par_chunks_mut(heads * head_dim)
        .enumerate()
        .for_each(|(t, token)| {
            for head in token.chunks_exact_mut(head_dim) {
                for k in 0..half {
                    let (c, s) = (cos[t * half + k], sin[t * half + k]);
                    let (a, b) = (head[2 * k], head[2 * k + 1]);
                    head[2 * k] = a * c - b * s;
                    head[2 * k + 1] = a * s + b * c;
                }
            }
        });
}

/// Bidirectional multi-head attention over one image's tokens, `[tokens,
/// heads, head_dim]` layout. Softmax is max-subtracted and normalized in f32.
///
/// One Rayon task per (query token, head); each task keeps the reference
/// order: scores over ascending key positions, one f32 dot accumulator over
/// ascending head dimensions, softmax sum over ascending keys.
fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tokens: usize,
    heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut out = vec![0f32; tokens * heads * head_dim];
    out.par_chunks_mut(head_dim)
        .enumerate()
        .for_each(|(th, o)| {
            let (t, h) = (th / heads, th % heads);
            let q_off = t * heads * head_dim + h * head_dim;
            let q_t = &q[q_off..q_off + head_dim];
            let mut scores = vec![0f32; tokens];
            let mut max = f32::NEG_INFINITY;
            for (s, score) in scores.iter_mut().enumerate() {
                let k_off = s * heads * head_dim + h * head_dim;
                let dot: f32 = q_t
                    .iter()
                    .zip(&k[k_off..k_off + head_dim])
                    .map(|(a, b)| a * b)
                    .sum();
                *score = dot * scale;
                max = max.max(*score);
            }
            let mut sum = 0f32;
            for score in &mut scores {
                *score = (*score - max).exp();
                sum += *score;
            }
            for (s, score) in scores.iter().enumerate() {
                let p = score / sum;
                let v_off = s * heads * head_dim + h * head_dim;
                for (o, v) in o.iter_mut().zip(&v[v_off..v_off + head_dim]) {
                    *o += p * v;
                }
            }
        });
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// `nn.GELU(approximate="tanh")`: the adapter sets it from
/// `projector_gelu_tanh_approximate: true`.
fn gelu_tanh(x: f32) -> f32 {
    let c = (2.0 / std::f32::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
}

/// One pre-norm ViT block: attention with 2D RoPE, then SwiGLU.
fn layer_forward(w: &VitLayerW, x: &[f32], d: VitDims, cos: &[f32], sin: &[f32]) -> Vec<f32> {
    let tokens = x.len() / d.hidden;
    let hd = d.head_dim();
    let n = rms_norm(x, &w.attn_norm, d.eps);
    let mut q = linear(&w.wq, d.hidden, d.hidden, &n);
    let mut k = linear(&w.wk, d.hidden, d.hidden, &n);
    let v = linear(&w.wv, d.hidden, d.hidden, &n);
    apply_rope(&mut q, cos, sin, d.heads, hd);
    apply_rope(&mut k, cos, sin, d.heads, hd);
    let attn = attention(&q, &k, &v, tokens, d.heads, hd);
    let o = linear(&w.wo, d.hidden, d.hidden, &attn);
    let h: Vec<f32> = x.iter().zip(&o).map(|(a, b)| a + b).collect();

    let n2 = rms_norm(&h, &w.ffn_norm, d.eps);
    let gate = linear(&w.w_gate, d.inter, d.hidden, &n2);
    let up = linear(&w.w_up, d.inter, d.hidden, &n2);
    let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
    let down = linear(&w.w_down, d.hidden, d.inter, &act);
    h.iter().zip(&down).map(|(a, b)| a + b).collect()
}

/// 2x2 patch merge in the reference's `unfold` ordering: per merged cell the
/// `merge^2` source tokens are interleaved per channel,
/// `[c0(t00, t01, t10, t11), c1(...), ...]`.
fn merge_patches(x: &[f32], rows: usize, cols: usize, hidden: usize, merge: usize) -> Vec<f32> {
    let (mrows, mcols) = (rows / merge, cols / merge);
    let per = hidden * merge * merge;
    let mut out = vec![0f32; mrows * mcols * per];
    out.par_chunks_mut(per).enumerate().for_each(|(cell, o)| {
        let (mr, mc) = (cell / mcols, cell % mcols);
        let mut i = 0;
        for c in 0..hidden {
            for dr in 0..merge {
                for dc in 0..merge {
                    let t = (mr * merge + dr) * cols + mc * merge + dc;
                    o[i] = x[t * hidden + c];
                    i += 1;
                }
            }
        }
    });
    out
}

/// Placeholder ids for one image over a merged `rows x cols` grid:
/// `[IMG] * cols + [IMG_BREAK]` per row, the last `[IMG_BREAK]` turned into
/// `[IMG_END]`. The `[IMG]` count equals the number of merged image tokens.
fn image_token_ids(rows: usize, cols: usize) -> Vec<u32> {
    let mut ids = Vec::with_capacity(rows * (cols + 1));
    for r in 0..rows {
        ids.extend(std::iter::repeat_n(IMAGE_TOKEN_ID, cols));
        ids.push(if r + 1 == rows {
            IMAGE_END_TOKEN_ID
        } else {
            IMAGE_BREAK_TOKEN_ID
        });
    }
    ids
}

/// Replaces the `[IMG]` positions of `text` (`[ids.len(), dim]`) with the rows
/// of `image` in order; `[IMG_BREAK]`/`[IMG_END]` keep their text embeddings.
fn splice_image_tokens(text: &[f32], image: &[f32], ids: &[u32], dim: usize) -> Result<Vec<f32>> {
    ensure!(
        dim > 0 && text.len() == ids.len() * dim,
        "nemochonk: text embeddings have {} values, expected {} for {} tokens of width {dim}",
        text.len(),
        ids.len() * dim,
        ids.len()
    );
    ensure!(
        image.len() % dim == 0,
        "nemochonk: image embeddings of {} values do not split into rows of width {dim}",
        image.len()
    );
    let slots = ids.iter().filter(|&&id| id == IMAGE_TOKEN_ID).count();
    ensure!(
        slots * dim == image.len(),
        "nemochonk: {} image rows for {slots} [IMG] placeholders",
        image.len() / dim
    );
    let mut out = text.to_vec();
    let mut next = 0;
    for (i, &id) in ids.iter().enumerate() {
        if id == IMAGE_TOKEN_ID {
            out[i * dim..(i + 1) * dim].copy_from_slice(&image[next * dim..(next + 1) * dim]);
            next += 1;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic weights in `[-1, 1)` without a rand dependency.
    struct Lcg(u64);

    impl Lcg {
        fn new(seed: u64) -> Self {
            Self(seed)
        }

        fn f32(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
        }

        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32() * scale).collect()
        }
    }

    fn tower(
        hidden: usize,
        heads: usize,
        inter: usize,
        patch: usize,
        merge: usize,
        n_layers: usize,
        seed: u64,
    ) -> VisionW {
        let mut rng = Lcg::new(seed);
        let patch_conv = rng.vec(hidden * 3 * patch * patch, 0.5);
        let ln_pre = rng.vec(hidden, 1.0);
        let mut layers = Vec::new();
        for _ in 0..n_layers {
            layers.push(VitLayerW {
                attn_norm: rng.vec(hidden, 1.0),
                wq: rng.vec(hidden * hidden, 0.5),
                wk: rng.vec(hidden * hidden, 0.5),
                wv: rng.vec(hidden * hidden, 0.5),
                wo: rng.vec(hidden * hidden, 0.5),
                ffn_norm: rng.vec(hidden, 1.0),
                w_gate: rng.vec(inter * hidden, 0.5),
                w_up: rng.vec(inter * hidden, 0.5),
                w_down: rng.vec(hidden * inter, 0.5),
            });
        }
        VisionW {
            patch,
            hidden,
            heads,
            inter,
            merge,
            rope_theta: 1e4,
            eps: 1e-5,
            patch_conv,
            ln_pre,
            layers,
            merger: rng.vec(hidden * hidden * merge * merge, 0.5),
            pre_mm_norm: rng.vec(hidden, 1.0),
            w_in: rng.vec(6 * hidden, 0.5),
            w_out: rng.vec(36, 0.5),
        }
    }

    fn tiny() -> VisionW {
        tower(8, 2, 12, 2, 2, 2, 3)
    }

    fn cfg() -> NemoConfig {
        NemoConfig {
            dim: 6,
            ..Default::default()
        }
    }

    #[test]
    fn patchify_has_the_conv_column_order() {
        // 4x2 image, 2x2 patches: one row of two tokens, 12 columns each.
        let pixels = vec![0.5f32; 4 * 2 * 3];
        let (cols, gh, gw) = patchify(&pixels, 4, 2, 2);
        assert_eq!((gh, gw), (1, 2));
        assert_eq!(cols.len(), 2 * 12);
        // Channel-major within a patch: 4 values per channel, then the next.
        for token in cols.chunks_exact(12) {
            for ch in 0..3 {
                for j in 0..4 {
                    let want = (0.5 - MEAN[ch]) / STD[ch];
                    assert!((token[ch * 4 + j] - want).abs() < 1e-6);
                }
            }
        }
        // A distinct pixel lands in its own slot: token 1 (12 columns in),
        // channel 2, (kh, kw) = (1, 1) -> 2 * 4 + 1 * 2 + 1 = 11.
        let mut pixels = vec![0.0f32; 4 * 2 * 3];
        pixels[((1 * 4 + 3) * 3) + 2] = 1.0;
        let (cols, _, _) = patchify(&pixels, 4, 2, 2);
        let slot = 12 + 11;
        for (i, v) in cols.iter().enumerate() {
            let ch = (i % 12) / 4;
            let want = if i == slot {
                (1.0 - MEAN[ch]) / STD[ch]
            } else {
                -MEAN[ch] / STD[ch]
            };
            assert_eq!(*v, want, "slot {i}");
        }
    }

    #[test]
    fn rope_2d_puts_rows_in_even_and_columns_in_odd_slots() {
        // head_dim 4: pair 0 rotates by row, pair 1 by column.
        let (cos, sin) = rope_2d(2, 3, 4, 1e4);
        // token (r, c) = index r * 3 + c.
        for r in 0..2 {
            for c in 0..3 {
                let t = r * 3 + c;
                assert!((cos[t * 2] - (r as f32).cos()).abs() < 1e-6);
                assert!((sin[t * 2] - (r as f32).sin()).abs() < 1e-6);
                let col = c as f64 * (1e4f64).powf(-2.0 / 4.0);
                assert!((cos[t * 2 + 1] as f64 - col.cos()).abs() < 1e-6);
                assert!((sin[t * 2 + 1] as f64 - col.sin()).abs() < 1e-6);
            }
        }

        // Rotating [1, 0, 1, 0] at token (1, 1) of a 2x2 grid gives
        // [cos a, sin a, cos b, sin b] with a = 1 and b = theta^(-1/2).
        let mut x = [1.0f32, 0.0, 1.0, 0.0].repeat(4);
        let (cos, sin) = rope_2d(2, 2, 4, 1e4);
        apply_rope(&mut x, &cos, &sin, 1, 4);
        let b = (1e4f32).powf(-0.5);
        let want = [1.0f32.cos(), 1.0f32.sin(), b.cos(), b.sin()];
        for (got, want) in x[3 * 4..].iter().zip(want) {
            assert!((got - want).abs() < 1e-6, "{got} vs {want}");
        }

        // Odd half (head_dim 6): two row pairs, then one column pair.
        let (cos, _) = rope_2d(1, 2, 6, 1e4);
        let col = (1e4f64).powf(-2.0 / 6.0);
        assert_eq!(&cos[..5], &[1.0; 5]);
        assert!((cos[5] as f64 - col.cos()).abs() < 1e-6, "{}", cos[5]);
    }

    #[test]
    fn merge_interleaves_channels_within_a_cell() {
        // 2 rows x 4 cols of 2-wide tokens -> one merged row of 2 cells.
        let x: Vec<f32> = (0..8)
            .flat_map(|t| [t as f32 * 10.0, t as f32 * 10.0 + 1.0])
            .collect();
        let merged = merge_patches(&x, 2, 4, 2, 2);
        // Cell 0 gathers tokens 0, 1, 4, 5 channel-interleaved.
        assert_eq!(
            merged,
            [
                0.0, 10.0, 40.0, 50.0, 1.0, 11.0, 41.0, 51.0, 20.0, 30.0, 60.0, 70.0, 21.0, 31.0,
                61.0, 71.0
            ]
        );
    }

    #[test]
    fn image_tokens_and_splice_positions() {
        // Merged 2x3 grid: three [IMG] per row, then break/end.
        let ids = image_token_ids(2, 3);
        assert_eq!(ids, [10, 10, 10, 12, 10, 10, 10, 13]);

        let dim = 2;
        let text: Vec<f32> = (0..ids.len())
            .flat_map(|i| [-(i as f32), -(i as f32)])
            .collect();
        let image: Vec<f32> = (0..6).flat_map(|i| [i as f32, i as f32 + 0.5]).collect();
        let out = splice_image_tokens(&text, &image, &ids, dim).unwrap();
        let row = |i: usize| &out[i * dim..(i + 1) * dim];
        // Placeholders get image rows in order.
        assert_eq!(row(0), [0.0, 0.5]);
        assert_eq!(row(2), [2.0, 2.5]);
        assert_eq!(row(6), [5.0, 5.5]);
        // Break and end keep their text embeddings.
        assert_eq!(row(3), [-3.0, -3.0]);
        assert_eq!(row(7), [-7.0, -7.0]);

        assert!(splice_image_tokens(&text, &image[..4], &ids, dim).is_err());
        assert!(splice_image_tokens(&text[..4], &image, &ids, dim).is_err());
        assert!(splice_image_tokens(&text, &image, &ids, 0).is_err());
    }

    #[test]
    fn tower_produces_finite_embeddings() {
        let w = tiny();
        let c = cfg();
        // 8x8 image, patch 2 -> 4x4 patches, merge 2 -> 2x2 = 4 image tokens.
        let pixels = vec![0.25f32; 8 * 8 * 3];
        let out = embed_images(&c, &w, &pixels, 8, 8).unwrap();
        assert_eq!(out.len(), 4 * c.dim);
        assert!(out.iter().all(|v| v.is_finite()), "{out:?}");
        // Deterministic: same input, same output.
        assert_eq!(out, embed_images(&c, &w, &pixels, 8, 8).unwrap());
        // The placeholder layout has exactly one [IMG] per returned row.
        let ids = image_token_ids(2, 2);
        assert_eq!(
            ids.iter().filter(|&&id| id == IMAGE_TOKEN_ID).count(),
            out.len() / c.dim
        );
    }

    #[test]
    fn rejects_bad_geometry_and_shapes() {
        let c = cfg();
        // The empty default fails honestly.
        assert!(embed_images(&c, &VisionW::default(), &[], 0, 0).is_err());
        let w = tiny();
        let pixels = vec![0.5f32; 8 * 8 * 3];
        // Pixel buffer must match width x height.
        assert!(embed_images(&c, &w, &pixels[..10], 8, 8).is_err());
        // Dimensions must be patch-aligned...
        assert!(embed_images(&c, &w, &pixels, 7, 8).is_err());
        // ...and merge-aligned (a 1-patch-high image cannot merge 2x2).
        assert!(embed_images(&c, &w, &pixels[..8 * 2 * 3], 8, 2).is_err());
        // Truncated weights.
        for bad in [
            VisionW {
                ln_pre: w.ln_pre[..3].to_vec(),
                ..w.clone()
            },
            VisionW {
                merger: w.merger[..3].to_vec(),
                ..w.clone()
            },
            VisionW {
                w_out: w.w_out[..3].to_vec(),
                ..w.clone()
            },
            VisionW {
                layers: vec![VitLayerW {
                    wq: vec![0.0; 3],
                    ..w.layers[0].clone()
                }],
                ..w.clone()
            },
        ] {
            assert!(embed_images(&c, &bad, &pixels, 8, 8).is_err());
        }
    }

    // ---- f64 reference for one ViT block ----

    fn f64_rms_norm(x: &[f64], weight: &[f32], eps: f32) -> Vec<f64> {
        let width = weight.len();
        let mut out = vec![0.0f64; x.len()];
        for (t, row) in x.chunks_exact(width).enumerate() {
            let mean = row.iter().map(|&v| v * v).sum::<f64>() / width as f64;
            let scale = 1.0 / (mean + f64::from(eps)).sqrt();
            for j in 0..width {
                out[t * width + j] = row[j] * scale * f64::from(weight[j]);
            }
        }
        out
    }

    fn f64_linear(w: &[f32], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
        let tokens = x.len() / cols;
        let mut out = vec![0.0f64; tokens * rows];
        for t in 0..tokens {
            for r in 0..rows {
                out[t * rows + r] = (0..cols)
                    .map(|j| f64::from(w[r * cols + j]) * x[t * cols + j])
                    .sum();
            }
        }
        out
    }

    /// Independent f64 RoPE from the reference definition: `freqs[i] =
    /// theta^(-2i/head_dim)`, pair `k` rotates by row*`freqs[2k]` for the first
    /// `head_dim/4` pairs, then column*`freqs[2j+1]`.
    fn f64_rope(
        x: &mut [f64],
        rows: usize,
        cols: usize,
        heads: usize,
        head_dim: usize,
        theta: f32,
    ) {
        let half = head_dim / 2;
        let quarter = head_dim / 4;
        let freq = |i: usize| (f64::from(theta)).powf(-2.0 * i as f64 / head_dim as f64);
        for t in 0..rows * cols {
            let (r, c) = (t / cols, t % cols);
            for h in 0..heads {
                for k in 0..half {
                    let angle = if k < quarter {
                        r as f64 * freq(2 * k)
                    } else {
                        c as f64 * freq(2 * (k - quarter) + 1)
                    };
                    let (co, si) = (angle.cos(), angle.sin());
                    let base = t * heads * head_dim + h * head_dim + 2 * k;
                    let (a, b) = (x[base], x[base + 1]);
                    x[base] = a * co - b * si;
                    x[base + 1] = a * si + b * co;
                }
            }
        }
    }

    fn f64_attention(
        q: &[f64],
        k: &[f64],
        v: &[f64],
        tokens: usize,
        heads: usize,
        head_dim: usize,
    ) -> Vec<f64> {
        let scale = 1.0 / (head_dim as f64).sqrt();
        let mut out = vec![0.0f64; tokens * heads * head_dim];
        for h in 0..heads {
            for t in 0..tokens {
                let q_off = t * heads * head_dim + h * head_dim;
                let scores: Vec<f64> = (0..tokens)
                    .map(|s| {
                        let k_off = s * heads * head_dim + h * head_dim;
                        (0..head_dim)
                            .map(|j| q[q_off + j] * k[k_off + j])
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exp: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let sum: f64 = exp.iter().sum();
                for (s, e) in exp.iter().enumerate() {
                    let v_off = s * heads * head_dim + h * head_dim;
                    for j in 0..head_dim {
                        out[q_off + j] += e / sum * v[v_off + j];
                    }
                }
            }
        }
        out
    }

    fn f64_layer(
        w: &VitLayerW,
        x: &[f32],
        d: VitDims,
        rows: usize,
        cols: usize,
        theta: f32,
    ) -> Vec<f64> {
        let hd = d.head_dim();
        let x64: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let n = f64_rms_norm(&x64, &w.attn_norm, d.eps);
        let mut q = f64_linear(&w.wq, d.hidden, d.hidden, &n);
        let mut k = f64_linear(&w.wk, d.hidden, d.hidden, &n);
        let v = f64_linear(&w.wv, d.hidden, d.hidden, &n);
        f64_rope(&mut q, rows, cols, d.heads, hd, theta);
        f64_rope(&mut k, rows, cols, d.heads, hd, theta);
        let attn = f64_attention(&q, &k, &v, rows * cols, d.heads, hd);
        let o = f64_linear(&w.wo, d.hidden, d.hidden, &attn);
        let h: Vec<f64> = x64.iter().zip(&o).map(|(a, b)| a + b).collect();

        let n2 = f64_rms_norm(&h, &w.ffn_norm, d.eps);
        let gate = f64_linear(&w.w_gate, d.inter, d.hidden, &n2);
        let up = f64_linear(&w.w_up, d.inter, d.hidden, &n2);
        let act: Vec<f64> = gate
            .iter()
            .zip(&up)
            .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
            .collect();
        let down = f64_linear(&w.w_down, d.hidden, d.inter, &act);
        h.iter().zip(&down).map(|(a, b)| a + b).collect()
    }

    #[test]
    fn one_layer_matches_f64_reference() {
        let d = VitDims {
            hidden: 8,
            heads: 2,
            inter: 6,
            eps: 1e-5,
        };
        let (rows, cols) = (2, 3);
        let mut rng = Lcg::new(11);
        let w = VitLayerW {
            attn_norm: rng.vec(d.hidden, 1.0),
            wq: rng.vec(d.hidden * d.hidden, 0.5),
            wk: rng.vec(d.hidden * d.hidden, 0.5),
            wv: rng.vec(d.hidden * d.hidden, 0.5),
            wo: rng.vec(d.hidden * d.hidden, 0.5),
            ffn_norm: rng.vec(d.hidden, 1.0),
            w_gate: rng.vec(d.inter * d.hidden, 0.5),
            w_up: rng.vec(d.inter * d.hidden, 0.5),
            w_down: rng.vec(d.hidden * d.inter, 0.5),
        };
        let x = rng.vec(rows * cols * d.hidden, 1.5);
        let (cos, sin) = rope_2d(rows, cols, d.head_dim(), 1e4);
        let got = layer_forward(&w, &x, d, &cos, &sin);
        let want = f64_layer(&w, &x, d, rows, cols, 1e4);

        assert_eq!(got.len(), want.len());
        for (i, (g, r)) in got.iter().zip(&want).enumerate() {
            let err = (f64::from(*g) - r).abs();
            assert!(
                err <= 1e-4 * r.abs() + 1e-6,
                "index {i}: {g} vs {r} (err {err})"
            );
        }
    }

    #[test]
    fn larger_image_stays_finite_and_deterministic() {
        // 64x64 image, patch 2 -> 32x32 = 1024 patch tokens, 2x2 merge -> 16x16.
        let w = tower(32, 4, 48, 2, 2, 2, 9);
        let c = cfg();
        let pixels: Vec<f32> = (0..64 * 64 * 3).map(|i| (i % 251) as f32 / 251.0).collect();
        let a = embed_images(&c, &w, &pixels, 64, 64).unwrap();
        assert_eq!(a.len(), 16 * 16 * c.dim);
        assert!(a.iter().all(|v| v.is_finite()));
        let b = embed_images(&c, &w, &pixels, 64, 64).unwrap();
        assert_eq!(a, b);
    }
}
