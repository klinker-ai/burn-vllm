//! Gemma4 (`gemma4`) dense CPU forward pass.
//!
//! Reference: llama.cpp `src/models/gemma4.cpp` and HF `Gemma4TextDecoderLayer`
//! (`modeling_gemma4.py`). Per-layer QK RMS norms, an unweighted RMS norm on V
//! (the raw K projection when a full-attention layer has no V tensor), attention
//! scale 1.0, proportional RoPE on full-attention layers (only the first quarter
//! of the head rotates) and default RoPE on sliding-window layers, GELU
//! (tanh approximation) MLP, post-attention/feed-forward RMS norms before each
//! residual add, an optional per-layer output scale, and final-logit softcapping
//! over the tied embedding head. MoE, per-layer embeddings and shared-KV layers
//! are rejected at load time; this path covers the dense text checkpoints.

use crate::cpu_moe::{QuantX, dot_q8};
#[cfg(feature = "cubecl")]
use crate::gpu::{Gpu, QWeight};
use crate::quant::{self, GgmlType};
use anyhow::{Result, ensure};
use lm_loader::{Gguf, TensorInfo};
use rayon::prelude::*;

fn dims<'a>(g: &'a Gguf, name: &str, want: &[u64]) -> Result<&'a TensorInfo> {
    let t = g.tensor(name)?;
    ensure!(
        t.dims.as_slice() == want,
        "{name}: dims {:?}, expected {want:?}",
        t.dims
    );
    Ok(t)
}

#[derive(Debug, Clone)]
pub struct Config {
    pub layers: usize,
    pub hidden: usize,
    pub vocab: usize,
    pub ff: usize,
    pub heads: usize,
    /// Per-layer KV head counts (1 on full-attention layers of the 12B shape).
    pub kv_heads: Vec<usize>,
    /// Per-layer head dims (global vs sliding-window differ).
    pub head_dim: Vec<usize>,
    pub is_swa: Vec<bool>,
    pub eps: f32,
    pub sliding_window: usize,
    pub rope_theta: f32,
    pub rope_theta_swa: f32,
    /// Rotated pairs on full-attention layers (proportional rope).
    pub rope_pairs_full: usize,
    /// Rotated pairs on sliding-window layers.
    pub rope_pairs_swa: usize,
    pub softcap: f32,
    pub ctx: usize,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let p = "gemma4.";
        let u = |s: &str| g.meta_u64(&format!("{p}{s}")).map(|v| v as usize);
        let f = |s: &str| g.meta_f64(&format!("{p}{s}")).map(|v| v as f32);
        let layers = u("block_count")?;
        let is_swa: Vec<bool> = g
            .meta_array(&format!("{p}attention.sliding_window_pattern"))?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0) != 0)
            .collect();
        ensure!(
            is_swa.len() == layers,
            "gemma4: sliding_window_pattern has {} entries for {layers} layers",
            is_swa.len()
        );
        let kv_heads: Vec<usize> = match g.meta_array(&format!("{p}attention.head_count_kv")) {
            Ok(a) if a.len() == layers => {
                a.iter().map(|v| v.as_u64().unwrap_or(0) as usize).collect()
            }
            _ => vec![u("attention.head_count_kv")?; layers],
        };
        let hd_full = u("attention.key_length")?;
        let hd_swa = u("attention.key_length_swa").unwrap_or(hd_full);
        let head_dim: Vec<usize> = is_swa
            .iter()
            .map(|&s| if s { hd_swa } else { hd_full })
            .collect();
        // Proportional rope on full layers: `rope_freqs.weight` holds 1.0 for the
        // rotated entries and 1e30 for the unrotated ones (converter encoding).
        let rope_pairs_full = match g.tensor("rope_freqs.weight") {
            Ok(t) => {
                let raw = g.bytes(t);
                let freqs: &[f32] = bytemuck::cast_slice(raw);
                freqs.iter().filter(|&&x| x < 1e29).count()
            }
            Err(_) => hd_full / 4,
        };
        let rope_dim_swa = u("rope.dimension_count_swa").unwrap_or(hd_swa);
        Ok(Self {
            layers,
            hidden: u("embedding_length")?,
            vocab: g.tensor("token_embd.weight")?.dims[1] as usize,
            ff: u("feed_forward_length")?,
            heads: u("attention.head_count")?,
            kv_heads,
            head_dim,
            is_swa,
            eps: f("attention.layer_norm_rms_epsilon")?,
            sliding_window: u("attention.sliding_window").unwrap_or(0),
            rope_theta: f("rope.freq_base")?,
            rope_theta_swa: f("rope.freq_base_swa").or_else(|_| f("rope.freq_base"))?,
            rope_pairs_full,
            rope_pairs_swa: rope_dim_swa / 2,
            softcap: f("final_logit_softcapping").unwrap_or(0.0),
            ctx: u("context_length").unwrap_or(usize::MAX),
        })
    }
}

/// Check every tensor family needed by the forward pass before attempting to load.
pub fn validate(g: &Gguf) -> Result<()> {
    ensure!(
        g.meta_str("general.architecture")? == "gemma4",
        "not a gemma4 GGUF"
    );
    let shared = g.meta_u64("gemma4.attention.shared_kv_layers").unwrap_or(0);
    ensure!(shared == 0, "gemma4: shared-KV layers are not supported");
    let per_layer = g
        .meta_u64("gemma4.embedding_length_per_layer_input")
        .unwrap_or(0);
    ensure!(
        per_layer == 0,
        "gemma4: per-layer embeddings are not supported"
    );
    let cfg = Config::from_gguf(g)?;
    ensure!(
        cfg.kv_heads.iter().all(|&k| k > 0) && cfg.head_dim.iter().all(|&d| d > 0),
        "gemma4: zero KV heads or head dim"
    );
    let h = cfg.hidden as u64;
    dims(g, "token_embd.weight", &[h, cfg.vocab as u64])?;
    if g.tensors.contains_key("output.weight") {
        dims(g, "output.weight", &[h, cfg.vocab as u64])?;
    }
    dims(g, "output_norm.weight", &[h])?;
    for i in 0..cfg.layers {
        let b = format!("blk.{i}.");
        ensure!(
            !g.tensors.contains_key(&format!("{b}ffn_gate_inp.weight")),
            "gemma4: MoE layers are not supported (dense path only)"
        );
        let hd = cfg.head_dim[i] as u64;
        let q = (cfg.heads as u64) * hd;
        let kv = cfg.kv_heads[i] as u64 * hd;
        dims(g, &format!("{b}attn_norm.weight"), &[h])?;
        dims(g, &format!("{b}attn_q.weight"), &[h, q])?;
        dims(g, &format!("{b}attn_q_norm.weight"), &[hd])?;
        dims(g, &format!("{b}attn_k.weight"), &[h, kv])?;
        dims(g, &format!("{b}attn_k_norm.weight"), &[hd])?;
        // Full-attention layers may omit V: the K projection is reused as V.
        if g.tensors.contains_key(&format!("{b}attn_v.weight")) {
            dims(g, &format!("{b}attn_v.weight"), &[h, kv])?;
        }
        dims(g, &format!("{b}attn_output.weight"), &[q, h])?;
        dims(g, &format!("{b}post_attention_norm.weight"), &[h])?;
        dims(g, &format!("{b}ffn_norm.weight"), &[h])?;
        dims(g, &format!("{b}ffn_gate.weight"), &[h, cfg.ff as u64])?;
        dims(g, &format!("{b}ffn_up.weight"), &[h, cfg.ff as u64])?;
        dims(g, &format!("{b}ffn_down.weight"), &[cfg.ff as u64, h])?;
        dims(g, &format!("{b}post_ffw_norm.weight"), &[h])?;
        if g.tensors
            .contains_key(&format!("{b}layer_output_scale.weight"))
        {
            dims(g, &format!("{b}layer_output_scale.weight"), &[1])?;
        }
    }
    Ok(())
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let sum: f32 = x.iter().map(|v| v * v).sum();
    let s = 1.0 / (sum / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &k)| v * s * k).collect()
}

/// RMS normalization without a scale weight (the Gemma4 V norm).
fn rms_norm_plain(x: &mut [f32], head_dim: usize, eps: f32) {
    for head in x.chunks_exact_mut(head_dim) {
        let sum: f32 = head.iter().map(|v| v * v).sum();
        let s = 1.0 / (sum / head_dim as f32 + eps).sqrt();
        for v in head.iter_mut() {
            *v *= s;
        }
    }
}

fn matvec_f32(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .into_par_iter()
        .with_min_len(16)
        .map(|r| {
            w[r * cols..(r + 1) * cols]
                .iter()
                .zip(x)
                .map(|(a, b)| a * b)
                .sum()
        })
        .collect()
}

/// GGML 2-D weights are [input, output]; `rows` is the output dimension.
fn matvec(t: &TensorInfo, raw: &[u8], x: &[f32], qx: Option<&QuantX>) -> Vec<f32> {
    matvec_multi(&[(t, raw)], x, qx).remove(0)
}

/// Several projections of one input in a single parallel loop.
fn matvec_multi(ws: &[(&TensorInfo, &[u8])], x: &[f32], qx: Option<&QuantX>) -> Vec<Vec<f32>> {
    let owned;
    let qx = match qx {
        Some(q) => q,
        None => {
            owned = QuantX::from_f32(x);
            &owned
        }
    };
    // F32 weights take a separate path; fall back to sequential calls then.
    if ws.iter().any(|(t, _)| t.ty == GgmlType::F32) {
        return ws
            .iter()
            .map(|(t, raw)| {
                let cols = t.dims[0] as usize;
                let rows = t.dims[1] as usize;
                let w: &[f32] = bytemuck::cast_slice(&raw[..rows * cols * 4]);
                matvec_f32(w, rows, cols, x)
            })
            .collect();
    }
    let rows: Vec<usize> = ws.iter().map(|(t, _)| t.dims[1] as usize).collect();
    let offsets: Vec<usize> = rows
        .iter()
        .scan(0usize, |acc, &r| {
            let o = *acc;
            *acc += r;
            Some(o)
        })
        .collect();
    let mut flat = vec![0.0f32; rows.iter().sum()];
    flat.par_iter_mut()
        .enumerate()
        .with_min_len(16)
        .for_each(|(idx, dst)| {
            let wi = offsets.partition_point(|&o| o <= idx) - 1;
            let (t, raw) = ws[wi];
            let cols = t.dims[0] as usize;
            let rb = t.ty.row_bytes(cols).expect("gemma4: row_bytes");
            let row = idx - offsets[wi];
            *dst = dot_q8(t.ty, &raw[row * rb..(row + 1) * rb], qx, x);
        });
    let mut out = Vec::with_capacity(rows.len());
    let mut off = 0;
    for r in rows {
        out.push(flat[off..off + r].to_vec());
        off += r;
    }
    out
}

const GELU_COEF: f32 = 0.797_884_6; // sqrt(2/pi)

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (GELU_COEF * (x + 0.044_715 * x * x * x)).tanh())
}

fn rope_table(pos: usize, pairs: usize, theta: f32, denom: usize) -> Vec<(f32, f32)> {
    (0..pairs)
        .map(|j| {
            let angle = pos as f32 * theta.powf(-2.0 * j as f32 / denom as f32);
            (angle.cos(), angle.sin())
        })
        .collect()
}

/// NeoX-style rotation: pair `j` with `j + head_dim/2`, first `pairs` pairs only.
fn apply_rope(x: &mut [f32], head_dim: usize, table: &[(f32, f32)]) {
    for chunk in x.chunks_exact_mut(head_dim) {
        for (j, &(c, s)) in table.iter().enumerate() {
            let a = chunk[j];
            let b = chunk[j + head_dim / 2];
            chunk[j] = a * c - b * s;
            chunk[j + head_dim / 2] = a * s + b * c;
        }
    }
}

pub struct State {
    /// Per-layer flattened KV rows: `[pos][kv_heads * head_dim]`.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
    pos: usize,
}

impl State {
    pub fn new(cfg: &Config) -> Self {
        Self {
            keys: (0..cfg.layers).map(|_| Vec::new()).collect(),
            values: (0..cfg.layers).map(|_| Vec::new()).collect(),
            pos: 0,
        }
    }
}

/// One layer's projection weights resident on the GPU (hybrid offload: layers
/// not resident here run the identical matvecs on the CPU path).
#[cfg(feature = "cubecl")]
struct GpuLayer {
    q: QWeight,
    k: QWeight,
    v: Option<QWeight>,
    o: QWeight,
    gate: QWeight,
    up: QWeight,
    down: QWeight,
}

#[cfg(feature = "cubecl")]
impl GpuLayer {
    fn bytes(&self) -> usize {
        self.q.bytes()
            + self.k.bytes()
            + self.v.as_ref().map_or(0, QWeight::bytes)
            + self.o.bytes()
            + self.gate.bytes()
            + self.up.bytes()
            + self.down.bytes()
    }
}

pub struct Model<'a> {
    g: &'a Gguf,
    cfg: Config,
    #[cfg(feature = "cubecl")]
    gpu: Option<Gpu>,
    #[cfg(feature = "cubecl")]
    gpu_layers: Vec<Option<GpuLayer>>,
    #[cfg(feature = "cubecl")]
    gpu_lm_head: Option<QWeight>,
}

impl<'a> Model<'a> {
    #[cfg(not(feature = "cubecl"))]
    pub fn new(g: &'a Gguf) -> Result<Self> {
        validate(g)?;
        let cfg = Config::from_gguf(g)?;
        Ok(Self { g, cfg })
    }

    #[cfg(feature = "cubecl")]
    pub fn new(g: &'a Gguf) -> Result<Self> {
        validate(g)?;
        let cfg = Config::from_gguf(g)?;
        let gpu_layers = (0..cfg.layers).map(|_| None).collect();
        Ok(Self {
            g,
            cfg,
            gpu: None,
            gpu_layers,
            gpu_lm_head: None,
        })
    }

    /// Hybrid GPU offload: upload whole layers (front to back) until `budget`
    /// bytes of device weights are resident, capped at `max_layers` layers.
    /// The tied lm_head is uploaded only when budget remains after all layers.
    /// Returns the number of resident layers.
    #[cfg(feature = "cubecl")]
    pub fn new_with_gpu(
        g: &'a Gguf,
        gpu: Gpu,
        budget: usize,
        max_layers: Option<usize>,
    ) -> Result<(Self, usize)> {
        let mut model = Self::new(g)?;
        let cfg = model.cfg.clone();
        let mut used = 0usize;
        let mut gpu_layers: Vec<Option<GpuLayer>> = Vec::with_capacity(cfg.layers);
        for il in 0..cfg.layers {
            if max_layers.is_some_and(|m| il >= m) {
                gpu_layers.push(None);
                continue;
            }
            let b = format!("blk.{il}.");
            let layer = GpuLayer {
                q: model.upload(&gpu, &format!("{b}attn_q.weight"))?,
                k: model.upload(&gpu, &format!("{b}attn_k.weight"))?,
                v: match model.g.tensor(&format!("{b}attn_v.weight")) {
                    Ok(_) => Some(model.upload(&gpu, &format!("{b}attn_v.weight"))?),
                    Err(_) => None,
                },
                o: model.upload(&gpu, &format!("{b}attn_output.weight"))?,
                gate: model.upload(&gpu, &format!("{b}ffn_gate.weight"))?,
                up: model.upload(&gpu, &format!("{b}ffn_up.weight"))?,
                down: model.upload(&gpu, &format!("{b}ffn_down.weight"))?,
            };
            if used.saturating_add(layer.bytes()) > budget {
                gpu_layers.push(None);
                // Later layers are the same size classes; stop trying to fit more.
                gpu_layers.extend((il + 1..cfg.layers).map(|_| None));
                break;
            }
            used += layer.bytes();
            gpu_layers.push(Some(layer));
        }
        while gpu_layers.len() < cfg.layers {
            gpu_layers.push(None);
        }
        let resident = gpu_layers.iter().filter(|l| l.is_some()).count();
        let gpu_lm_head = if resident == cfg.layers {
            let head_name = if g.tensors.contains_key("output.weight") {
                "output.weight"
            } else {
                "token_embd.weight"
            };
            let head = model.upload(&gpu, head_name)?;
            if used.saturating_add(head.bytes()) <= budget {
                Some(head)
            } else {
                None
            }
        } else {
            None
        };
        model.gpu = Some(gpu);
        model.gpu_layers = gpu_layers;
        model.gpu_lm_head = gpu_lm_head;
        Ok((model, resident))
    }

    #[cfg(feature = "cubecl")]
    fn upload(&self, gpu: &Gpu, name: &str) -> Result<QWeight> {
        let (t, raw) = self.tensor(name)?;
        let p = quant::repack(t.ty, raw);
        Ok(QWeight {
            fmt: p.fmt,
            k: t.dims[0] as usize,
            n: t.dims[1] as usize,
            w0: gpu.upload_u32(&p.w0),
            w1: gpu.upload_u32(&p.w1),
        })
    }

    /// GPU matvec for one resident weight; `x` is uploaded once per call.
    #[cfg(feature = "cubecl")]
    fn gpu_mat(&self, w: &QWeight, x: &[f32]) -> Vec<f32> {
        let gpu = self.gpu.as_ref().expect("gpu_mat without gpu");
        let xb = gpu.upload_f32(x);
        let out = gpu.linear(w, &xb, 1, usize::MAX);
        gpu.read_f32(&out)
    }

    #[cfg(feature = "cubecl")]
    fn gpu_mat_multi(&self, ws: &[&QWeight], x: &[f32]) -> Vec<Vec<f32>> {
        let gpu = self.gpu.as_ref().expect("gpu_mat_multi without gpu");
        let xb = gpu.upload_f32(x);
        ws.iter()
            .map(|w| {
                let out = gpu.linear(w, &xb, 1, usize::MAX);
                gpu.read_f32(&out)
            })
            .collect()
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    fn tensor(&self, name: &str) -> Result<(&TensorInfo, &[u8])> {
        let t = self.g.tensor(name)?;
        Ok((t, self.g.bytes(t)))
    }

    fn mat(&self, name: &str, x: &[f32], qx: Option<&QuantX>) -> Result<Vec<f32>> {
        let (t, raw) = self.tensor(name)?;
        Ok(matvec(t, raw, x, qx))
    }

    fn vec(&self, name: &str) -> Result<Vec<f32>> {
        let (_, raw) = self.tensor(name)?;
        Ok(bytemuck::cast_slice::<u8, f32>(raw).to_vec())
    }

    /// Run one token, returning logits over the full vocabulary.
    pub fn forward(&self, st: &mut State, token: u32) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let pos = st.pos;
        ensure!(
            pos < cfg.ctx,
            "gemma4: position {pos} beyond context {}",
            cfg.ctx
        );
        let (et, eraw) = self.tensor("token_embd.weight")?;
        let rb = et.ty.row_bytes(cfg.hidden).expect("gemma4: row_bytes");
        let mut x = vec![0.0f32; cfg.hidden];
        crate::quant::dequant(
            et.ty,
            &eraw[token as usize * rb..(token as usize + 1) * rb],
            &mut x,
        )?;
        let emb_scale = (cfg.hidden as f32).sqrt();
        for v in &mut x {
            *v *= emb_scale;
        }

        for il in 0..cfg.layers {
            let b = format!("blk.{il}.");
            let hd = cfg.head_dim[il];
            let kv_heads = cfg.kv_heads[il];
            let residual = x.clone();
            let h = rms_norm(&x, &self.vec(&format!("{b}attn_norm.weight"))?, cfg.eps);
            let qx_h = QuantX::from_f32(&h);
            let has_v = self.g.tensor(&format!("{b}attn_v.weight")).is_ok();
            #[cfg(feature = "cubecl")]
            let mut proj = if let Some(gl) = &self.gpu_layers[il] {
                let mut ws: Vec<&QWeight> = vec![&gl.q, &gl.k];
                if let Some(v) = &gl.v {
                    ws.push(v);
                }
                self.gpu_mat_multi(&ws, &h)
            } else {
                let (qt, qr) = self.tensor(&format!("{b}attn_q.weight"))?;
                let (kt, kr) = self.tensor(&format!("{b}attn_k.weight"))?;
                let vt = self.g.tensor(&format!("{b}attn_v.weight")).ok();
                if let Some(vt) = vt {
                    let vr = self.g.bytes(vt);
                    matvec_multi(&[(qt, qr), (kt, kr), (vt, vr)], &h, Some(&qx_h))
                } else {
                    matvec_multi(&[(qt, qr), (kt, kr)], &h, Some(&qx_h))
                }
            };
            #[cfg(not(feature = "cubecl"))]
            let mut proj = {
                let (qt, qr) = self.tensor(&format!("{b}attn_q.weight"))?;
                let (kt, kr) = self.tensor(&format!("{b}attn_k.weight"))?;
                let vt = self.g.tensor(&format!("{b}attn_v.weight")).ok();
                if let Some(vt) = vt {
                    let vr = self.g.bytes(vt);
                    matvec_multi(&[(qt, qr), (kt, kr), (vt, vr)], &h, Some(&qx_h))
                } else {
                    matvec_multi(&[(qt, qr), (kt, kr)], &h, Some(&qx_h))
                }
            };
            let mut q = proj.remove(0);
            let mut k = proj.remove(0);
            // No V tensor on full-attention layers: K doubles as V (pre-norm).
            let mut v = if has_v { proj.remove(0) } else { k.clone() };
            // Per-head QK norms before RoPE; V gets an unweighted RMS norm.
            for (buf, name) in [
                (&mut q, "attn_q_norm.weight"),
                (&mut k, "attn_k_norm.weight"),
            ] {
                let w = self.vec(&format!("{b}{name}"))?;
                for head in buf.chunks_exact_mut(hd) {
                    let sum: f32 = head.iter().map(|v| v * v).sum();
                    let s = 1.0 / (sum / hd as f32 + cfg.eps).sqrt();
                    for (val, &wk) in head.iter_mut().zip(&w) {
                        *val *= s * wk;
                    }
                }
            }
            let (pairs, theta) = if cfg.is_swa[il] {
                (cfg.rope_pairs_swa, cfg.rope_theta_swa)
            } else {
                (cfg.rope_pairs_full, cfg.rope_theta)
            };
            let table = rope_table(pos, pairs.min(hd / 2), theta, hd);
            apply_rope(&mut q, hd, &table);
            apply_rope(&mut k, hd, &table);
            rms_norm_plain(&mut v, hd, cfg.eps);

            st.keys[il].extend_from_slice(&k);
            st.values[il].extend_from_slice(&v);
            let kv_len = pos + 1;
            let row = kv_heads * hd;
            let start = if cfg.is_swa[il] && cfg.sliding_window > 0 {
                kv_len.saturating_sub(cfg.sliding_window)
            } else {
                0
            };
            let group = cfg.heads / kv_heads;
            let keys = &st.keys[il][start * row..kv_len * row];
            let values = &st.values[il][start * row..kv_len * row];
            let mut attn = vec![0.0f32; cfg.heads * hd];
            attn.par_chunks_mut(hd).enumerate().for_each(|(head, out)| {
                let kh = head / group;
                let qh = &q[head * hd..(head + 1) * hd];
                let n = kv_len - start;
                let mut scores = Vec::with_capacity(n);
                for t in 0..n {
                    let kk = &keys[t * row + kh * hd..t * row + (kh + 1) * hd];
                    // Attention scale is 1.0 for Gemma4 (llama.cpp hparams).
                    scores.push(qh.iter().zip(kk).map(|(a, b)| a * b).sum::<f32>());
                }
                let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for s in &mut scores {
                    *s = (*s - max).exp();
                    sum += *s;
                }
                for (t, &w) in scores.iter().enumerate() {
                    let w = w / sum;
                    let vv = &values[t * row + kh * hd..t * row + (kh + 1) * hd];
                    for (o, &val) in out.iter_mut().zip(vv) {
                        *o += w * val;
                    }
                }
            });
            let qx_attn = QuantX::from_f32(&attn);
            #[cfg(feature = "cubecl")]
            let a = match &self.gpu_layers[il] {
                Some(gl) => self.gpu_mat(&gl.o, &attn),
                None => self.mat(&format!("{b}attn_output.weight"), &attn, Some(&qx_attn))?,
            };
            #[cfg(not(feature = "cubecl"))]
            let a = self.mat(&format!("{b}attn_output.weight"), &attn, Some(&qx_attn))?;
            let a = rms_norm(
                &a,
                &self.vec(&format!("{b}post_attention_norm.weight"))?,
                cfg.eps,
            );
            let attn_out: Vec<f32> = residual.iter().zip(&a).map(|(r, v)| r + v).collect();

            let residual = attn_out.clone();
            let z = rms_norm(
                &attn_out,
                &self.vec(&format!("{b}ffn_norm.weight"))?,
                cfg.eps,
            );
            let qx_z = QuantX::from_f32(&z);
            #[cfg(feature = "cubecl")]
            let mut gu = match &self.gpu_layers[il] {
                Some(gl) => self.gpu_mat_multi(&[&gl.gate, &gl.up], &z),
                None => {
                    let (gt, gr) = self.tensor(&format!("{b}ffn_gate.weight"))?;
                    let (ut, ur) = self.tensor(&format!("{b}ffn_up.weight"))?;
                    matvec_multi(&[(gt, gr), (ut, ur)], &z, Some(&qx_z))
                }
            };
            #[cfg(not(feature = "cubecl"))]
            let mut gu = {
                let (gt, gr) = self.tensor(&format!("{b}ffn_gate.weight"))?;
                let (ut, ur) = self.tensor(&format!("{b}ffn_up.weight"))?;
                matvec_multi(&[(gt, gr), (ut, ur)], &z, Some(&qx_z))
            };
            let gate = gu.remove(0);
            let up = gu.remove(0);
            let act: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(&gv, &uv)| gelu_tanh(gv) * uv)
                .collect();
            let qx_act = QuantX::from_f32(&act);
            #[cfg(feature = "cubecl")]
            let down = match &self.gpu_layers[il] {
                Some(gl) => self.gpu_mat(&gl.down, &act),
                None => self.mat(&format!("{b}ffn_down.weight"), &act, Some(&qx_act))?,
            };
            #[cfg(not(feature = "cubecl"))]
            let down = self.mat(&format!("{b}ffn_down.weight"), &act, Some(&qx_act))?;
            let down = rms_norm(
                &down,
                &self.vec(&format!("{b}post_ffw_norm.weight"))?,
                cfg.eps,
            );
            x = residual.iter().zip(&down).map(|(r, v)| r + v).collect();

            if let Ok(scale) = self.vec(&format!("{b}layer_output_scale.weight")) {
                let s = scale.first().copied().unwrap_or(1.0);
                for v in &mut x {
                    *v *= s;
                }
            }
        }

        let norm = rms_norm(&x, &self.vec("output_norm.weight")?, cfg.eps);
        let qx_norm = QuantX::from_f32(&norm);
        let head = if self.g.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        #[cfg(feature = "cubecl")]
        let mut logits = match &self.gpu_lm_head {
            Some(w) => self.gpu_mat(w, &norm),
            None => self.mat(head, &norm, Some(&qx_norm))?,
        };
        #[cfg(not(feature = "cubecl"))]
        let mut logits = self.mat(head, &norm, Some(&qx_norm))?;
        if cfg.softcap > 0.0 {
            for v in &mut logits {
                *v = cfg.softcap * (*v / cfg.softcap).tanh();
            }
        }
        st.pos += 1;
        Ok(logits)
    }
}

/// Minimal Gemma4 chat rendering (no tools): `<bos>` then
/// `<|turn>{role}\n{content}<turn|>\n` per message (system first if present),
/// ending with the model turn left open. Mirrors the GGUF chat template's
/// non-tool path; `think` selects whether the thought channel is pre-opened.
pub fn chat_prompt<'a>(
    messages: impl IntoIterator<Item = (&'a str, &'a str)>,
    think: bool,
) -> String {
    let mut text = String::from("<bos>");
    for (role, content) in messages {
        let role = if role == "assistant" { "model" } else { role };
        text.push_str(&format!("<|turn>{role}\n{}<turn|>\n", content.trim()));
    }
    text.push_str("<|turn>model\n");
    if think {
        text.push_str("<|channel>thought\n");
    } else {
        text.push_str("<|channel>thought\n<channel|>");
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    #[test]
    fn gemma4_inventory() {
        let path = Path::new(
            "/home/theo/.cache/huggingface/hub/models--UltimateIntent--DommyMommy-12B/snapshots/a8b591f17f6e0567615cc41cf4de678b45f7d648/DOMMYMOMMY-12B-q8_0.gguf",
        );
        if !path.exists() {
            eprintln!("skipping: Gemma4 GGUF not present");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let cfg = Config::from_gguf(&g).unwrap();
        assert_eq!(cfg.layers, 48);
        assert_eq!(cfg.hidden, 3840);
        validate(&g).unwrap();
        let tok = crate::tokenizer::Tokenizer::from_gguf(&g).unwrap();
        let ids = tok.encode("Hello world").unwrap();
        assert_eq!(ids.first(), tok.token_id("<bos>").as_ref());
        let bytes: Vec<u8> = ids[1..].iter().flat_map(|&i| tok.token_bytes(i)).collect();
        assert_eq!(String::from_utf8(bytes).unwrap(), "Hello world");
    }
}
