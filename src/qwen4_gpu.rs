//! Burn/CubeCL forward pass for Qwen4 (`qwen4exp`).
//!
//! Dense weights remain on the device. Routed experts are repacked into a compact
//! per-layer buffer on demand, while token and PLE rows are gathered from the GGUF.
//! All transformer math, including routing and expert projections, runs on the GPU.

use crate::gpu::{Buf, Gpu, QWeight};
use crate::kernels;
use crate::model::LoadOptions;
use crate::quant::{self, fmt, repack};
use crate::tier::gpu_tensor_bytes;
use anyhow::{Result, anyhow, ensure};
use burn_cubecl::cubecl::{CubeCount, CubeDim};
use lm_loader::{
    ActivationDot, GgmlType, Gguf, TensorInfo, activation_dot, models::qwen4::Qwen4Config,
};
use rayon::prelude::*;
use std::{ops::Deref, time::Instant};

const WG: u32 = 256;
const PROF_N: usize = 9;
const PROF_EMBED: usize = 0;
const PROF_MIXER: usize = 1;
const PROF_ROUTE: usize = 2;
const PROF_PACK: usize = 3;
const PROF_UPLOAD: usize = 4;
const PROF_EXPERTS: usize = 5;
const PROF_SHARED: usize = 6;
const PROF_OTHER: usize = 7;
const PROF_HEAD: usize = 8;
const PROF_NAMES: [&str; PROF_N] = [
    "embed", "mixer", "route", "pack", "upload", "experts", "shared", "other", "head",
];

struct Prof {
    on: bool,
    t: Instant,
    acc: [f64; PROF_N],
    expert_host_bytes: usize,
    expert_upload_bytes: usize,
    download_bytes: usize,
}

impl Prof {
    fn new(on: bool) -> Self {
        Self {
            on,
            t: Instant::now(),
            acc: [0.0; PROF_N],
            expert_host_bytes: 0,
            expert_upload_bytes: 0,
            download_bytes: 0,
        }
    }

    fn tick(&mut self, gpu: &Gpu, cat: usize) {
        if self.on {
            gpu.sync();
            self.acc[cat] += self.t.elapsed().as_secs_f64();
            self.t = Instant::now();
        }
    }

    fn downloaded(&mut self, bytes: usize) {
        if self.on {
            self.download_bytes += bytes;
        }
    }

    fn report(&self, tokens: usize) {
        if self.on {
            let total: f64 = self.acc.iter().sum();
            let mut line = format!("qwen4gpu profile: tokens={tokens} total={total:.3}s");
            for (name, seconds) in PROF_NAMES.iter().zip(self.acc) {
                line += &format!(" {name}={seconds:.3}s");
            }
            eprintln!("{line}");
            eprintln!(
                "qwen4gpu profile io: tokens={tokens} expert_host={:.3}MiB expert_upload={:.3}MiB download={:.3}MiB",
                self.expert_host_bytes as f64 / (1 << 20) as f64,
                self.expert_upload_bytes as f64 / (1 << 20) as f64,
                self.download_bytes as f64 / (1 << 20) as f64,
            );
        }
    }
}

fn grid(n: usize) -> CubeCount {
    let (gx, gy) = crate::gpu::fold((n as u32).div_ceil(WG));
    CubeCount::Static(gx, gy, 1)
}

fn cubes(n: usize) -> CubeCount {
    let (gx, gy) = crate::gpu::fold(n as u32);
    CubeCount::Static(gx, gy, 1)
}

type GpuTrace = Vec<(String, Vec<f32>)>;

struct Weight {
    inner: QWeight,
    activation: ActivationDot,
}

impl Weight {
    fn new(inner: QWeight, ty: GgmlType, name: &str) -> Result<Self> {
        let activation = activation_dot(ty)
            .ok_or_else(|| anyhow!("{name}: Q8_1 activation dots are not supported"))?;
        Ok(Self { inner, activation })
    }
}

impl Deref for Weight {
    type Target = QWeight;

    fn deref(&self) -> &Self::Target {
        &self.inner
    }
}

fn record(trace: &mut Option<&mut GpuTrace>, gpu: &Gpu, name: String, buf: &Buf) {
    if let Some(entries) = trace.as_deref_mut() {
        entries.push((name, gpu.read_f32(buf)));
    }
}

struct HC {
    norm: Buf,
    up: Weight,
    down_inject: Weight,
}

struct Ple {
    key: Weight,
    value: Weight,
    norm_key: Buf,
    norm_query: Buf,
    norm_conv: Buf,
    conv: Buf,
}

struct FullAttn {
    q: Weight,
    k: Weight,
    v: Weight,
    q_norm: Buf,
    k_norm: Buf,
    out: Weight,
    idx_q: Weight,
    idx_k: Weight,
    idx_q_norm: Buf,
    idx_k_norm: Buf,
}

struct RecurrentAttn {
    qkvz: Weight,
    beta_alpha: Weight,
    a: Buf,
    dt_bias: Buf,
    conv: Buf,
    norm: Buf,
    out: Weight,
}

enum Mixer {
    Full(FullAttn),
    Recurrent(RecurrentAttn),
}

struct ResidentExperts {
    gate: Weight,
    up: Weight,
    down: Weight,
}

struct Ffn {
    router: Weight,
    shared_gate_inp: Buf,
    shared_gate: Weight,
    shared_up: Weight,
    shared_down: Weight,
    gate: TensorInfo,
    up: TensorInfo,
    down: TensorInfo,
    resident: Option<ResidentExperts>,
}

struct Layer {
    hc_attn: HC,
    hc_ffn: HC,
    ple: Option<Ple>,
    mixer: Mixer,
    ffn: Ffn,
}

#[derive(Default)]
struct LayerState {
    k_cache: Option<Buf>,
    v_cache: Option<Buf>,
    idx_keys: Option<Buf>,
    conv_state: Option<Buf>,
    ssm_state: Option<Buf>,
    ple_state: Option<Buf>,
}

/// Qwen4 weights and device context shared by one or more sequences.
pub struct Model {
    gpu: Gpu,
    cfg: Qwen4Config,
    gguf: Gguf,
    max_ctx: usize,
    emb: TensorInfo,
    ple_table: Option<TensorInfo>,
    ple_scale: f32,
    out_head: Weight,
    out_hc_norm: Buf,
    out_hc_down: Weight,
    out_hc_up: Weight,
    layers: Vec<Layer>,
    prof_on: bool,
}

/// Per-sequence token history and device-resident recurrent/KV caches.
pub struct State {
    pub tokens: Vec<u32>,
    pub pos: usize,
    layers: Vec<LayerState>,
}

fn qw(gpu: &Gpu, g: &Gguf, name: &str) -> Result<Weight> {
    let t = g.tensor(name)?;
    ensure!(t.dims.len() == 2, "{name}: expected a 2-D weight");
    let raw = g.read_tensor_all(t)?;
    let p = repack(t.ty, &raw);
    Weight::new(
        QWeight {
            w0: gpu.upload_u32(&p.w0),
            w1: gpu.upload_u32(&p.w1),
            fmt: p.fmt,
            n: t.dims[1] as usize,
            k: t.dims[0] as usize,
        },
        t.ty,
        name,
    )
}

fn f32_buf(gpu: &Gpu, g: &Gguf, name: &str, n: usize) -> Result<Buf> {
    let v = g.read_f32(name)?;
    ensure!(v.len() == n, "{name}: expected {n} values, got {}", v.len());
    Ok(gpu.upload_f32(&v))
}

fn dequant_row(g: &Gguf, info: &TensorInfo, row: usize, width: usize) -> Result<Vec<f32>> {
    ensure!(
        info.dims.len() == 2 && info.dims[0] as usize == width,
        "{}: expected {width}-wide rows",
        info.name
    );
    ensure!(
        row < info.dims[1] as usize,
        "{} row {row} out of range",
        info.name
    );
    let rb = info.ty.row_bytes(width)?;
    let raw = g.read_tensor_bytes(info, row * rb, rb)?;
    let mut out = vec![0.0f32; width];
    lm_loader::dequant(info.ty, &raw, &mut out)?;
    Ok(out)
}

fn full_expert_residency(slots: Option<usize>, n_experts: usize) -> Result<bool> {
    match slots {
        None | Some(0) => Ok(false),
        Some(slots) if slots >= n_experts => Ok(true),
        Some(slots) => anyhow::bail!(
            "qwen4exp --expert-slots must be 0 or at least {n_experts} for full residency, got {slots}; partial expert caches are not supported"
        ),
    }
}

fn compact_expert_ids(ids: &[u32], n_experts: usize) -> Result<(Vec<usize>, Vec<u32>)> {
    let mut slots = vec![u32::MAX; n_experts];
    let mut unique = Vec::new();
    let mut remapped = Vec::with_capacity(ids.len());
    for &id in ids {
        let e = id as usize;
        ensure!(e < n_experts, "expert {e} out of range");
        if slots[e] == u32::MAX {
            slots[e] = unique.len() as u32;
            unique.push(e);
        }
        remapped.push(slots[e]);
    }
    Ok((unique, remapped))
}

impl Model {
    /// Validate and upload dense weights and, when requested, all routed experts.
    pub fn load(gpu: Gpu, gguf: Gguf, opts: &LoadOptions) -> Result<Self> {
        let started = Instant::now();
        let cfg = lm_loader::validate_qwen4_with_ple(&gguf, None)?;
        for info in gguf.tensors.values() {
            ensure!(
                activation_dot(info.ty).is_some(),
                "qwen4exp does not support Q8_1 activation dots: {}",
                info.name
            );
        }
        ensure!(
            cfg.n_mtp == 0,
            "qwen4exp MTP blocks are not supported by this runner"
        );
        ensure!(
            cfg.n_expert_used <= kernels::MOE_MAXM,
            "qwen4exp top-k {} exceeds the kernel limit {}",
            cfg.n_expert_used,
            kernels::MOE_MAXM
        );
        ensure!(
            cfg.head_dim_k == 256 && cfg.head_dim_v == 256,
            "qwen4exp GPU attention requires 256-wide K/V heads"
        );
        ensure!(
            cfg.ssm_conv_kernel >= 2,
            "GDN convolution must have at least two taps"
        );
        for (name, width) in [
            ("full-attention head", cfg.head_dim_k),
            ("GDN head", cfg.ssm_state),
            ("indexer head", cfg.indexer_head_dim),
        ] {
            ensure!(
                width > 0 && (width as u32) % gpu.plane == 0 && width <= 256,
                "{name} width {width} is incompatible with the device plane size {} and the 256-thread portable workgroup limit",
                gpu.plane
            );
        }
        ensure!(
            cfg.rope_dim % 2 == 0 && cfg.rope_dim <= cfg.head_dim_k,
            "qwen4exp RoPE dimension {} must be even and fit the full-attention head",
            cfg.rope_dim
        );
        if (0..cfg.n_layers).any(|l| !cfg.is_recurrent(l) && cfg.compress_ratio(l) > 0) {
            ensure!(
                cfg.rope_dim <= cfg.indexer_head_dim,
                "qwen4exp RoPE dimension {} exceeds the indexer head width {}",
                cfg.rope_dim,
                cfg.indexer_head_dim
            );
        }
        ensure!(opts.max_ctx > 0, "context length must be positive");
        let max_ctx = opts.max_ctx.min(cfg.context_length);
        let g = &gguf;
        let full_expert_residency = full_expert_residency(opts.expert_slots, cfg.n_experts)?;

        let mut resident_bytes = 0usize;
        let mut total_expert_bytes = 0usize;
        let mut max_expert_bytes = 0usize;
        for l in 0..cfg.n_layers {
            let p = format!("blk.{l}.");
            let mut layer_experts = 0usize;
            for suffix in [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ] {
                let info = g.tensor(&format!("{p}{suffix}"))?;
                layer_experts += gpu_tensor_bytes(info.ty, info.numel() as usize);
            }
            total_expert_bytes += layer_experts;
            max_expert_bytes = max_expert_bytes.max(layer_experts);
        }
        for info in g.tensors.values() {
            let name = info.name.as_str();
            let routed = name.ends_with("ffn_gate_exps.weight")
                || name.ends_with("ffn_up_exps.weight")
                || name.ends_with("ffn_down_exps.weight");
            let streamed_table = name == "per_layer_token_embd.weight"
                || (name == "token_embd.weight" && g.contains_tensor("output.weight"));
            if !routed && !streamed_table {
                resident_bytes += gpu_tensor_bytes(info.ty, info.numel() as usize);
            }
        }
        let full_layers = (0..cfg.n_layers).filter(|&l| !cfg.is_recurrent(l)).count();
        let qsa_layers = (0..cfg.n_layers)
            .filter(|&l| !cfg.is_recurrent(l) && cfg.compress_ratio(l) > 0)
            .count();
        let recurrent_layers = cfg.n_layers - full_layers;
        let state_bytes = full_layers * 2 * max_ctx * cfg.kv_dim() * 4
            + qsa_layers * max_ctx * cfg.indexer_head_dim * 4
            + recurrent_layers
                * (cfg.ssm_time_step_rank * cfg.ssm_state * cfg.ssm_state
                    + (cfg.ssm_conv_kernel - 1) * cfg.ssm_conv_dim())
                * 4
            + cfg.ple_layers.len()
                * (cfg.ple_conv_kernel.saturating_sub(1))
                * cfg.ple_ngram
                * cfg.hc_dim()
                * 4;
        let total_vram = opts
            .vram_budget
            .or(gpu.client.properties().memory.max_memory())
            .unwrap_or(8 << 30) as usize;
        let expert_bytes = if full_expert_residency {
            total_expert_bytes
        } else {
            max_expert_bytes
        };
        let required = resident_bytes + state_bytes + expert_bytes;
        ensure!(
            required < total_vram * 9 / 10,
            "qwen4exp needs at least {:.2} GiB for resident weights, one state and {}; budget is {:.2} GiB (reduce --ctx)",
            required as f64 / (1 << 30) as f64,
            if full_expert_residency {
                "full expert residency"
            } else {
                "expert staging"
            },
            total_vram as f64 / (1 << 30) as f64
        );

        let emb = g.tensor("token_embd.weight")?.clone();
        let ple_table = if cfg.ple_heads > 0 {
            Some(g.tensor("per_layer_token_embd.weight")?.clone())
        } else {
            None
        };
        let ple_scale = if g.tensors.contains_key("per_layer_token_embd.scale") {
            let info = g.tensor("per_layer_token_embd.scale")?;
            ensure!(
                info.ty == GgmlType::F32 && info.numel() == 1,
                "PLE scale must be one F32 value"
            );
            g.read_f32("per_layer_token_embd.scale")?[0]
        } else {
            1.0
        };
        let out_name = if g.contains_tensor("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let out_head = qw(&gpu, g, out_name)?;
        let out_hc_norm = f32_buf(&gpu, g, "output_hc_norm.weight", cfg.hc_dim())?;
        let out_hc_down = qw(&gpu, g, "output_hc_down.weight")?;
        let out_hc_up = qw(&gpu, g, "output_hc_up.weight")?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let all_experts: Vec<usize> = (0..cfg.n_experts).collect();
        for l in 0..cfg.n_layers {
            let p = format!("blk.{l}.");
            let hc = |tag: &str| -> Result<HC> {
                let down_name = format!("{p}{tag}_down_inject.weight");
                ensure!(
                    g.contains_tensor(&down_name),
                    "{down_name}: split HC down/inject tensors are not supported"
                );
                Ok(HC {
                    norm: f32_buf(&gpu, g, &format!("{p}{tag}_norm.weight"), cfg.hc_dim())?,
                    up: qw(&gpu, g, &format!("{p}{tag}_up.weight"))?,
                    down_inject: qw(&gpu, g, &down_name)?,
                })
            };
            let mixer = if cfg.is_recurrent(l) {
                Mixer::Recurrent(RecurrentAttn {
                    qkvz: qw(&gpu, g, &format!("{p}attn_qkv_gate.weight"))?,
                    beta_alpha: qw(&gpu, g, &format!("{p}ssm_beta_alpha.weight"))?,
                    a: f32_buf(&gpu, g, &format!("{p}ssm_a"), cfg.ssm_time_step_rank)?,
                    dt_bias: f32_buf(&gpu, g, &format!("{p}ssm_dt.bias"), cfg.ssm_time_step_rank)?,
                    conv: f32_buf(
                        &gpu,
                        g,
                        &format!("{p}ssm_conv1d.weight"),
                        cfg.ssm_conv_kernel * cfg.ssm_conv_dim(),
                    )?,
                    norm: f32_buf(&gpu, g, &format!("{p}ssm_norm.weight"), cfg.ssm_state)?,
                    out: qw(&gpu, g, &format!("{p}ssm_out.weight"))?,
                })
            } else {
                ensure!(
                    !g.contains_tensor(&format!("{p}attn_qkv.weight"))
                        && !g.contains_tensor(&format!("{p}attn_qkv.bias"))
                        && !g.contains_tensor(&format!("{p}attn_q.bias"))
                        && !g.contains_tensor(&format!("{p}attn_k.bias"))
                        && !g.contains_tensor(&format!("{p}attn_v.bias")),
                    "qwen4exp fused/biased full-attention projections are not supported"
                );
                Mixer::Full(FullAttn {
                    q: qw(&gpu, g, &format!("{p}attn_q.weight"))?,
                    k: qw(&gpu, g, &format!("{p}attn_k.weight"))?,
                    v: qw(&gpu, g, &format!("{p}attn_v.weight"))?,
                    q_norm: f32_buf(&gpu, g, &format!("{p}attn_q_norm.weight"), cfg.head_dim_k)?,
                    k_norm: f32_buf(&gpu, g, &format!("{p}attn_k_norm.weight"), cfg.head_dim_k)?,
                    out: qw(&gpu, g, &format!("{p}attn_output.weight"))?,
                    idx_q: qw(&gpu, g, &format!("{p}indexer.q_proj.weight"))?,
                    idx_k: qw(&gpu, g, &format!("{p}indexer.k_proj.weight"))?,
                    idx_q_norm: f32_buf(
                        &gpu,
                        g,
                        &format!("{p}indexer.q_norm.weight"),
                        cfg.indexer_head_dim,
                    )?,
                    idx_k_norm: f32_buf(
                        &gpu,
                        g,
                        &format!("{p}indexer.k_norm.weight"),
                        cfg.indexer_head_dim,
                    )?,
                })
            };
            let ple = if cfg.is_ple(l) {
                Some(Ple {
                    key: qw(&gpu, g, &format!("{p}ple_key.weight"))?,
                    value: qw(&gpu, g, &format!("{p}ple_value.weight"))?,
                    norm_key: f32_buf(&gpu, g, &format!("{p}ple_norm_key.weight"), cfg.hc_dim())?,
                    norm_query: f32_buf(
                        &gpu,
                        g,
                        &format!("{p}ple_norm_query.weight"),
                        cfg.hc_dim(),
                    )?,
                    norm_conv: f32_buf(&gpu, g, &format!("{p}ple_norm_conv.weight"), cfg.hc_dim())?,
                    conv: f32_buf(
                        &gpu,
                        g,
                        &format!("{p}ple_conv1d.weight"),
                        cfg.ple_conv_kernel * cfg.hc_dim(),
                    )?,
                })
            } else {
                None
            };
            ensure!(
                !g.contains_tensor(&format!("{p}ffn_gate_up_exps.weight")),
                "qwen4exp fused gate/up experts are not supported"
            );
            let gate = g.tensor(&format!("{p}ffn_gate_exps.weight"))?.clone();
            let up = g.tensor(&format!("{p}ffn_up_exps.weight"))?.clone();
            let down = g.tensor(&format!("{p}ffn_down_exps.weight"))?.clone();
            let resident = if full_expert_residency {
                Some(ResidentExperts {
                    gate: Self::pack_experts(&gpu, g, &gate, &all_experts, None)?,
                    up: Self::pack_experts(&gpu, g, &up, &all_experts, None)?,
                    down: Self::pack_experts(&gpu, g, &down, &all_experts, None)?,
                })
            } else {
                None
            };
            let ffn = Ffn {
                router: qw(&gpu, g, &format!("{p}ffn_gate_inp.weight"))?,
                shared_gate_inp: f32_buf(
                    &gpu,
                    g,
                    &format!("{p}ffn_gate_inp_shexp.weight"),
                    cfg.hidden,
                )?,
                shared_gate: qw(&gpu, g, &format!("{p}ffn_gate_shexp.weight"))?,
                shared_up: qw(&gpu, g, &format!("{p}ffn_up_shexp.weight"))?,
                shared_down: qw(&gpu, g, &format!("{p}ffn_down_shexp.weight"))?,
                gate,
                up,
                down,
                resident,
            };
            layers.push(Layer {
                hc_attn: hc("hc_attn")?,
                hc_ffn: hc("hc_ffn")?,
                ple,
                mixer,
                ffn,
            });
        }
        let expert_status = if full_expert_residency {
            format!(
                "{:.2} GiB resident",
                total_expert_bytes as f64 / (1 << 30) as f64
            )
        } else {
            "streamed".into()
        };
        eprintln!(
            "qwen4gpu: {} layers, {:.2} GiB dense weights, {:.2} GiB state, experts {expert_status}; loaded in {:.1}s",
            cfg.n_layers,
            resident_bytes as f64 / (1 << 30) as f64,
            state_bytes as f64 / (1 << 30) as f64,
            started.elapsed().as_secs_f64()
        );
        Ok(Self {
            gpu,
            cfg,
            gguf,
            max_ctx,
            emb,
            ple_table,
            ple_scale,
            out_head,
            out_hc_norm,
            out_hc_down,
            out_hc_up,
            layers,
            prof_on: std::env::var_os("BURN_PROF").is_some(),
        })
    }

    /// Effective context capacity after clamping to the checkpoint limit.
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Allocate independent zeroed caches for one sequence.
    pub fn new_state(&self) -> State {
        let cfg = &self.cfg;
        let layers = (0..cfg.n_layers)
            .map(|l| {
                let full = !cfg.is_recurrent(l);
                LayerState {
                    k_cache: full.then(|| self.gpu.zeros(self.max_ctx * cfg.kv_dim())),
                    v_cache: full.then(|| self.gpu.zeros(self.max_ctx * cfg.kv_dim())),
                    idx_keys: (full && cfg.compress_ratio(l) > 0)
                        .then(|| self.gpu.zeros(self.max_ctx * cfg.indexer_head_dim)),
                    conv_state: (!full).then(|| {
                        self.gpu
                            .zeros((cfg.ssm_conv_kernel - 1) * cfg.ssm_conv_dim())
                    }),
                    ssm_state: (!full).then(|| {
                        self.gpu
                            .zeros(cfg.ssm_time_step_rank * cfg.ssm_state * cfg.ssm_state)
                    }),
                    ple_state: cfg.is_ple(l).then(|| {
                        self.gpu.zeros(
                            (cfg.ple_conv_kernel.saturating_sub(1)) * cfg.ple_ngram * cfg.hc_dim(),
                        )
                    }),
                }
            })
            .collect();
        State {
            tokens: Vec::new(),
            pos: 0,
            layers,
        }
    }

    /// Run one prompt chunk and return the final position's vocabulary logits.
    pub fn forward(&self, st: &mut State, tokens: &[u32]) -> Result<Vec<f32>> {
        self.forward_inner(st, tokens, None)
    }

    /// Run one prompt chunk and return the greedy (argmax) token ID computed on the GPU.
    /// Only the 4-byte token ID is read back, not the full-vocabulary logits.
    pub fn forward_greedy(&self, st: &mut State, tokens: &[u32]) -> Result<u32> {
        ensure!(!tokens.is_empty(), "empty prompt");
        ensure!(
            tokens.len() <= 65_535 && tokens.len() * self.cfg.n_expert_used <= 65_535,
            "qwen4exp chunk is too large for the GPU grid; reduce --chunk"
        );
        ensure!(
            st.tokens.len() == st.pos,
            "qwen4exp state position mismatch"
        );
        ensure!(
            st.pos + tokens.len() <= self.max_ctx,
            "qwen4exp context length {} exceeded by {} tokens at position {}",
            self.max_ctx,
            tokens.len(),
            st.pos
        );
        let mut prof = Prof::new(self.prof_on);
        let res = self.forward_impl(st, tokens, st.pos, None, &mut prof)?;
        let token = self.output_token(&res)?;
        prof.tick(&self.gpu, PROF_HEAD);
        st.tokens.extend_from_slice(tokens);
        st.pos += tokens.len();
        prof.report(tokens.len());
        Ok(token)
    }

    fn forward_inner(
        &self,
        st: &mut State,
        tokens: &[u32],
        mut trace: Option<&mut GpuTrace>,
    ) -> Result<Vec<f32>> {
        ensure!(!tokens.is_empty(), "empty prompt");
        ensure!(
            tokens.len() <= 65_535 && tokens.len() * self.cfg.n_expert_used <= 65_535,
            "qwen4exp chunk is too large for the GPU grid; reduce --chunk"
        );
        ensure!(
            st.tokens.len() == st.pos,
            "qwen4exp state position mismatch"
        );
        ensure!(
            st.pos + tokens.len() <= self.max_ctx,
            "qwen4exp context length {} exceeded by {} tokens at position {}",
            self.max_ctx,
            tokens.len(),
            st.pos
        );
        let mut prof = Prof::new(self.prof_on);
        let res = self.forward_impl(st, tokens, st.pos, trace.as_deref_mut(), &mut prof)?;
        let logits = self.output(&res)?;
        prof.downloaded(self.out_head.n * 4);
        prof.tick(&self.gpu, PROF_HEAD);
        st.tokens.extend_from_slice(tokens);
        st.pos += tokens.len();
        prof.report(tokens.len());
        Ok(logits)
    }

    fn forward_impl(
        &self,
        st: &mut State,
        tokens: &[u32],
        pos0: usize,
        mut trace: Option<&mut GpuTrace>,
        prof: &mut Prof,
    ) -> Result<Buf> {
        let cfg = &self.cfg;
        let t = tokens.len();
        let hc_dim = cfg.hc_dim();
        let emb = self.embed(tokens)?;
        record(&mut trace, &self.gpu, "model.input_embed".into(), &emb);
        let ple_emb = if cfg.ple_heads > 0 {
            let emb = self.ple_embed(st, tokens)?;
            record(&mut trace, &self.gpu, "ple_embd".into(), &emb);
            Some(emb)
        } else {
            None
        };
        let total = t * hc_dim;
        let mut res = self.gpu.alloc(total);
        // SAFETY: `emb` holds t*hidden f32 and `res` is alloc(total) with total = t*hc_dim;
        // the kernel guards i < total and reads emb[r*hidden + i%hidden] with r < t, so all
        // accesses stay in bounds; grid(total) covers every element within the grid limits.
        unsafe {
            kernels::q4_hc_init::launch_unchecked(
                &self.gpu.client,
                grid(total),
                CubeDim::new_1d(WG),
                emb.arg(),
                res.arg(),
                cfg.hc as u32,
                cfg.hidden as u32,
                total as u32,
            );
        }
        record(&mut trace, &self.gpu, "hc_init".into(), &res);
        prof.tick(&self.gpu, PROF_EMBED);
        let mut n_eff = t;
        for l in 0..cfg.n_layers {
            if cfg.is_ple(l) {
                let emb = ple_emb.as_ref().expect("PLE layer implies PLE embeddings");
                res = self.ple_layer(l, st, &res, emb, n_eff)?;
            }
            let (mixed, inj) = self.hc_mix(l, true, &res, n_eff, trace.as_deref_mut(), "");
            record(&mut trace, &self.gpu, format!("hc_mixed-{l}"), &mixed);
            record(&mut trace, &self.gpu, format!("hc_inject-{l}"), &inj);
            let mut attn = if cfg.is_recurrent(l) {
                self.attn_linear(l, st, &mixed, n_eff)?
            } else {
                self.attn_full(l, st, &mixed, n_eff, pos0)?
            };
            let attn_trace = if cfg.is_recurrent(l) {
                format!("linear_attn_out-{l}")
            } else {
                format!("attn_output-{l}")
            };
            record(&mut trace, &self.gpu, attn_trace, &attn);
            let mut inj = inj;
            if l + 1 == cfg.n_layers && n_eff > 1 {
                attn = self
                    .gpu
                    .copy_tail(&attn, (n_eff - 1) * cfg.hidden, cfg.hidden);
                inj = self.gpu.copy_tail(&inj, (n_eff - 1) * cfg.hc, cfg.hc);
                res = self.gpu.copy_tail(&res, (n_eff - 1) * hc_dim, hc_dim);
                n_eff = 1;
            }
            let total = n_eff * hc_dim;
            // SAFETY: `res` (inout, total = n_eff*hc_dim), `attn` (n_eff*hidden) and `inj`
            // (n_eff*hc) are sized as allocated above; the kernel guards i < total and its
            // block_out[r*hidden + d] / inject[r*hc + s] reads stay within those lengths.
            unsafe {
                kernels::q4_hc_combine::launch_unchecked(
                    &self.gpu.client,
                    grid(total),
                    CubeDim::new_1d(WG),
                    res.arg(),
                    attn.arg(),
                    inj.arg(),
                    cfg.hc as u32,
                    cfg.hidden as u32,
                    total as u32,
                );
            }
            record(&mut trace, &self.gpu, format!("hc_combine-{l}"), &res);
            let (mixed, inj) = self.hc_mix(l, false, &res, n_eff, trace.as_deref_mut(), "@2");
            record(&mut trace, &self.gpu, format!("hc_mixed-{l}@2"), &mixed);
            record(&mut trace, &self.gpu, format!("hc_inject-{l}@2"), &inj);
            prof.tick(&self.gpu, PROF_MIXER);
            let ffn = self.ffn(l, &mixed, n_eff, trace.as_deref_mut(), prof)?;
            record(&mut trace, &self.gpu, format!("ffn_out-{l}"), &ffn);
            // SAFETY: `res` (total = n_eff*hc_dim), `ffn` (n_eff*hidden) and `inj` (n_eff*hc)
            // match the kernel's guarded i < total accesses (block_out[r*hidden + d],
            // inject[r*hc + s]); grid(total) covers all elements.
            unsafe {
                kernels::q4_hc_combine::launch_unchecked(
                    &self.gpu.client,
                    grid(total),
                    CubeDim::new_1d(WG),
                    res.arg(),
                    ffn.arg(),
                    inj.arg(),
                    cfg.hc as u32,
                    cfg.hidden as u32,
                    total as u32,
                );
            }
            record(&mut trace, &self.gpu, format!("hc_combine-{l}@2"), &res);
            record(&mut trace, &self.gpu, format!("l_last-{l}"), &res);
            prof.tick(&self.gpu, PROF_OTHER);
        }
        Ok(res)
    }

    fn activation(&self, gpu: &Gpu, activation: ActivationDot, x: &Buf, total: usize) -> Buf {
        if matches!(activation, ActivationDot::F32) {
            return Buf {
                h: x.h.clone(),
                len: x.len,
            };
        }
        let rounded = gpu.alloc(total);
        match activation {
            // SAFETY: `x` has at least total = m*k elements (callers pass exact-size buffers;
            // `linear_independent` asserts the same for the dot) and `rounded` is alloc(total);
            // the kernel guards i < n = total; grid(total) covers all elements.
            ActivationDot::Bf16 => unsafe {
                kernels::q4_bf16_round::launch_unchecked(
                    &gpu.client,
                    grid(total),
                    CubeDim::new_1d(WG),
                    x.arg(),
                    rounded.arg(),
                    total as u32,
                );
            },
            ActivationDot::Q8K => {
                assert!(total % 256 == 0);
                // SAFETY: the assert above fixes total % 256 == 0; `x` and `rounded` both hold total
                // elements and the kernel guards block < blocks = total/256, each cube touching only
                // its own 256-element block; cubes(total/256) with 256 threads covers all blocks.
                unsafe {
                    kernels::q4_q8k_round::launch_unchecked(
                        &gpu.client,
                        cubes(total / 256),
                        CubeDim::new_1d(256),
                        x.arg(),
                        rounded.arg(),
                        (total / 256) as u32,
                    );
                }
            }
            ActivationDot::Q8_0 => {
                assert!(total % 32 == 0);
                // SAFETY: the assert above fixes total % 32 == 0; `x` and `rounded` both hold total
                // elements and the kernel guards block < blocks = total/32, each cube touching only
                // its own 32-element block; cubes(total/32) with 32 threads covers all blocks.
                unsafe {
                    kernels::q4_q80_round::launch_unchecked(
                        &gpu.client,
                        cubes(total / 32),
                        CubeDim::new_1d(32),
                        x.arg(),
                        rounded.arg(),
                        (total / 32) as u32,
                    );
                }
            }
            ActivationDot::F32 => unreachable!(),
        }
        rounded
    }

    fn linear(&self, gpu: &Gpu, w: &Weight, x: &Buf, m: usize) -> Buf {
        let x = self.activation(gpu, w.activation, x, m * w.k);
        gpu.linear_independent(w, &x, m)
    }

    /// Compute the final position's vocabulary logits on the GPU. Returns the device
    /// buffer; the caller decides whether to read it back or reduce it on-device.
    fn output_logits(&self, res: &Buf) -> Buf {
        let cfg = &self.cfg;
        let gpu = &self.gpu;
        let xn = gpu.alloc(cfg.hc_dim());
        // SAFETY: `res` and `xn` hold hc_dim = hc*hidden elements and `out_hc_norm` holds
        // hc_dim weights; the kernel guards idx < total = hc (one cube per group, row 0)
        // and reads x[base + i] / w[group*hidden + i] with base + i < hc_dim; cubes(hc).
        unsafe {
            kernels::q4_grouped_norm::launch_unchecked(
                &gpu.client,
                cubes(cfg.hc),
                CubeDim::new_1d(WG),
                res.arg(),
                self.out_hc_norm.arg(),
                xn.arg(),
                cfg.hc as u32,
                cfg.hidden as u32,
                cfg.hc as u32,
                cfg.eps,
            );
        }
        let down = self.linear(gpu, &self.out_hc_down, &xn, 1);
        let lo = gpu.alloc(cfg.hc_low_rank);
        // SAFETY: `down` is the m = 1 linear output (out_hc_down.n = hc_low_rank,
        // shape-checked at load) and `lo` is alloc(hc_low_rank); the kernel guards
        // i < n = hc_low_rank and grid(n) covers all elements.
        unsafe {
            kernels::q4_silu::launch_unchecked(
                &gpu.client,
                grid(cfg.hc_low_rank),
                CubeDim::new_1d(WG),
                down.arg(),
                lo.arg(),
                cfg.hc_low_rank as u32,
                1.0 / cfg.hc as f32,
            );
        }
        let gate = self.linear(gpu, &self.out_hc_up, &lo, 1);
        let mixed = gpu.alloc(cfg.hidden);
        // SAFETY: `xn` holds hc_dim elements, `gate` is the m = 1 linear output with
        // out_hc_up.n = hc*hidden (shape-checked at load) and `mixed` is alloc(hidden);
        // the kernel guards i < total = hidden (r = 0) and reads xn/gate[base + s*hidden] < hc_dim.
        unsafe {
            kernels::q4_hc_gate_mix::launch_unchecked(
                &gpu.client,
                grid(cfg.hidden),
                CubeDim::new_1d(WG),
                xn.arg(),
                gate.arg(),
                mixed.arg(),
                cfg.hc as u32,
                cfg.hidden as u32,
                1.0 / cfg.hc as f32,
                cfg.hidden as u32,
            );
        }
        self.linear(gpu, &self.out_head, &mixed, 1)
    }

    fn output(&self, res: &Buf) -> Result<Vec<f32>> {
        let logits = self.output_logits(res);
        Ok(self.gpu.read_f32(&logits)[..self.cfg.vocab].to_vec())
    }

    /// Greedy argmax of the final position's logits, computed entirely on the GPU.
    /// Only the 4-byte token ID is read back.
    fn output_token(&self, res: &Buf) -> Result<u32> {
        let logits = self.output_logits(res);
        let ids = self.gpu.argmax_rows(&logits, 1, self.cfg.vocab);
        Ok(ids[0])
    }

    fn embed(&self, tokens: &[u32]) -> Result<Buf> {
        let mut values = Vec::with_capacity(tokens.len() * self.cfg.hidden);
        for &token in tokens {
            values.extend_from_slice(&dequant_row(
                &self.gguf,
                &self.emb,
                token as usize,
                self.cfg.hidden,
            )?);
        }
        Ok(self.gpu.upload_f32(&values))
    }

    fn ple_rows(&self, st: &State, tokens: &[u32]) -> Vec<u32> {
        let cfg = &self.cfg;
        let base = st.tokens.len();
        let mut indices = vec![0u32; cfg.ple_heads * tokens.len()];
        let tok_at = |abs: usize| -> Option<u32> {
            if abs < base {
                st.tokens.get(abs).copied()
            } else {
                tokens.get(abs - base).copied()
            }
        };
        for (i, &token) in tokens.iter().enumerate() {
            let abs = base + i;
            let mut ctx = vec![0u32; cfg.ple_ngram];
            ctx[0] = token;
            let mut cut = false;
            for (s, slot) in ctx.iter_mut().enumerate().skip(1) {
                let previous = if cut {
                    None
                } else {
                    abs.checked_sub(s).and_then(tok_at)
                };
                cut = cut || previous.is_none() || previous == Some(cfg.ple_eos_token);
                *slot = if cut {
                    cfg.ple_eos_token
                } else {
                    previous.unwrap()
                };
            }
            for n in 2..=cfg.ple_ngram {
                let mut mixed = (ctx[0] as u64).wrapping_mul(cfg.ple_layer_multipliers[0]);
                for j in 1..n {
                    mixed ^= (ctx[j] as u64).wrapping_mul(cfg.ple_layer_multipliers[j]);
                }
                let hbase = (n - 2) * cfg.ple_heads_per_ngram;
                for g in 0..cfg.ple_heads_per_ngram {
                    let h = hbase + g;
                    indices[i * cfg.ple_heads + h] =
                        (mixed % cfg.ple_head_vocab_sizes[h] + cfg.ple_head_offsets[h]) as u32;
                }
            }
        }
        indices
    }

    fn ple_embed(&self, st: &State, tokens: &[u32]) -> Result<Buf> {
        let rows = self.ple_rows(st, tokens);
        let table = self.ple_table.as_ref().expect("validated PLE table");
        let mut values = Vec::with_capacity(rows.len() * self.cfg.ple_head_dim);
        for &row in &rows {
            values.extend(
                dequant_row(&self.gguf, table, row as usize, self.cfg.ple_head_dim)?
                    .into_iter()
                    .map(|value| value * self.ple_scale),
            );
        }
        Ok(self.gpu.upload_f32(&values))
    }

    fn hc_mix(
        &self,
        l: usize,
        attn: bool,
        res: &Buf,
        n: usize,
        mut trace: Option<&mut GpuTrace>,
        occ: &str,
    ) -> (Buf, Buf) {
        let cfg = &self.cfg;
        let gpu = &self.gpu;
        let layer = &self.layers[l];
        let hc = if attn { &layer.hc_attn } else { &layer.hc_ffn };
        let xn = gpu.alloc(n * cfg.hc_dim());
        // SAFETY: `res`/`xn` hold n*hc_dim elements and `hc.norm` holds hc_dim weights;
        // the kernel guards idx < total = n*hc and reads x[(row*hc + group)*hidden + i] < n*hc_dim
        // and w[group*hidden + i] < hc_dim; cubes(n*hc) covers all (row, group) pairs.
        unsafe {
            kernels::q4_grouped_norm::launch_unchecked(
                &gpu.client,
                cubes(n * cfg.hc),
                CubeDim::new_1d(WG),
                res.arg(),
                hc.norm.arg(),
                xn.arg(),
                cfg.hc as u32,
                cfg.hidden as u32,
                (n * cfg.hc) as u32,
                cfg.eps,
            );
        }
        record(&mut trace, gpu, format!("hc_norm-{l}{occ}"), &xn);
        let down = self.linear(gpu, &hc.down_inject, &xn, n);
        let lo = gpu.alloc(n * cfg.hc_low_rank);
        let inj = gpu.alloc(n * cfg.hc);
        let down_total = n * (cfg.hc_low_rank + cfg.hc);
        // SAFETY: `down` is the linear output with n*(hc_low_rank + hc) elements
        // (down_inject.n, shape-checked at load), `lo` is alloc(n*hc_low_rank) and `inj` is
        // alloc(n*hc); the kernel guards i < down_total and writes lo[r*lr + c] /
        // inject[r*hc + c - lr] in bounds.
        unsafe {
            kernels::q4_hc_down_split::launch_unchecked(
                &gpu.client,
                grid(down_total),
                CubeDim::new_1d(WG),
                down.arg(),
                lo.arg(),
                inj.arg(),
                cfg.hc_low_rank as u32,
                cfg.hc as u32,
                1.0 / cfg.hc as f32,
                down_total as u32,
            );
        }
        let gate = self.linear(gpu, &hc.up, &lo, n);
        record(&mut trace, gpu, format!("hc_gate-{l}{occ}"), &gate);
        let mixed = gpu.alloc(n * cfg.hidden);
        let total = n * cfg.hidden;
        // SAFETY: `xn` and `gate` hold n*hc_dim elements (hc.up.n = hc*hidden, shape-checked
        // at load) and `mixed` is alloc(n*hidden); the kernel guards i < total = n*hidden
        // with r < n and reads xn/gate[base + s*hidden] < n*hc_dim; grid(total) covers all.
        unsafe {
            kernels::q4_hc_gate_mix::launch_unchecked(
                &gpu.client,
                grid(total),
                CubeDim::new_1d(WG),
                xn.arg(),
                gate.arg(),
                mixed.arg(),
                cfg.hc as u32,
                cfg.hidden as u32,
                1.0 / cfg.hc as f32,
                total as u32,
            );
        }
        (mixed, inj)
    }

    fn ple_layer(&self, l: usize, st: &mut State, x: &Buf, emb: &Buf, n: usize) -> Result<Buf> {
        let cfg = &self.cfg;
        let gpu = &self.gpu;
        let ple = self.layers[l].ple.as_ref().expect("PLE layer");
        let key = self.linear(gpu, &ple.key, emb, n);
        let value = self.linear(gpu, &ple.value, emb, n);
        let key_n = gpu.alloc(n * cfg.hc_dim());
        let query_n = gpu.alloc(n * cfg.hc_dim());
        for (src, weight, dst) in [
            (&key, &ple.norm_key, &key_n),
            (x, &ple.norm_query, &query_n),
        ] {
            // SAFETY: `key` (n*hc_dim elements, ple.key.n = hc*hidden, shape-checked at load),
            // `norm_key` (hc_dim) and `key_n` (alloc(n*hc_dim)) match the kernel's guarded
            // idx < total = n*hc accesses: x[(row*hc + group)*hidden + i] < n*hc_dim,
            // w[group*hidden + i] < hc_dim.
            unsafe {
                kernels::q4_grouped_norm::launch_unchecked(
                    &gpu.client,
                    cubes(n * cfg.hc),
                    CubeDim::new_1d(WG),
                    src.arg(),
                    weight.arg(),
                    dst.arg(),
                    cfg.hc as u32,
                    cfg.hidden as u32,
                    (n * cfg.hc) as u32,
                    cfg.eps,
                );
            }
        }
        let gated = gpu.alloc(n * cfg.hc_dim());
        // SAFETY: `key_n`/`query_n` hold n*hc_dim, `value` holds n*hidden (ple.value.n =
        // hidden, shape-checked at load) and `gated` is alloc(n*hc_dim); the kernel guards
        // idx < total = n*hc and reads key_n/query_n[base + i] < n*hc_dim and
        // value[r*hidden + i] < n*hidden.
        unsafe {
            kernels::q4_ple_gate::launch_unchecked(
                &gpu.client,
                cubes(n * cfg.hc),
                CubeDim::new_1d(WG),
                key_n.arg(),
                query_n.arg(),
                value.arg(),
                gated.arg(),
                cfg.hc as u32,
                cfg.hidden as u32,
                (n * cfg.hc) as u32,
            );
        }
        let normalized = gpu.alloc(n * cfg.hc_dim());
        // SAFETY: `gated`/`normalized` hold n*hc_dim elements and `norm_conv` holds hc_dim
        // weights; the kernel guards idx < total = n*hc and reads
        // x[(row*hc + group)*hidden + i] < n*hc_dim and w[group*hidden + i] < hc_dim.
        unsafe {
            kernels::q4_grouped_norm::launch_unchecked(
                &gpu.client,
                cubes(n * cfg.hc),
                CubeDim::new_1d(WG),
                gated.arg(),
                ple.norm_conv.arg(),
                normalized.arg(),
                cfg.hc as u32,
                cfg.hidden as u32,
                (n * cfg.hc) as u32,
                cfg.eps,
            );
        }
        let out = gpu.alloc(n * cfg.hc_dim());
        gpu.copy_f32(&out, x, 0, n * cfg.hc_dim());
        let state = st.layers[l].ple_state.as_ref().expect("PLE state");
        // SAFETY: `out`/`gated`/`normalized` hold n*hc_dim, `ple.conv` holds kern*hc_dim and
        // `state` holds hist_rows*hc_dim with hist_rows = (kern - 1)*ple_ngram; the kernel
        // guards ch < c = hc_dim and every index (ti*c + ch, idx*c + ch, ch*kn + kw) stays
        // within those lengths; grid(hc_dim) covers all channels.
        unsafe {
            kernels::q4_ple_conv::launch_unchecked(
                &gpu.client,
                grid(cfg.hc_dim()),
                CubeDim::new_1d(WG),
                out.arg(),
                gated.arg(),
                normalized.arg(),
                ple.conv.arg(),
                state.arg(),
                n as u32,
                cfg.hc_dim() as u32,
                cfg.ple_conv_kernel as u32,
                cfg.ple_ngram as u32,
                ((cfg.ple_conv_kernel.saturating_sub(1)) * cfg.ple_ngram) as u32,
            );
        }
        Ok(out)
    }

    fn attn_linear(&self, l: usize, st: &mut State, x: &Buf, n: usize) -> Result<Buf> {
        let cfg = &self.cfg;
        let gpu = &self.gpu;
        let Mixer::Recurrent(attn) = &self.layers[l].mixer else {
            unreachable!()
        };
        let kd = cfg.ssm_key_dim();
        let vd = cfg.ssm_value_dim();
        let nk = cfg.ssm_group_count;
        let nv = cfg.ssm_time_step_rank;
        let hd = cfg.ssm_state;
        let qkv_width = 2 * kd + vd;
        let qkvz_width = qkv_width + vd;
        let qkvz = self.linear(gpu, &attn.qkvz, x, n);
        let ba = self.linear(gpu, &attn.beta_alpha, x, n);
        let conv = gpu.alloc(n * qkv_width);
        let z = gpu.alloc(n * vd);
        let layer_state = &mut st.layers[l];
        let conv_state = layer_state.conv_state.as_ref().expect("GDN conv state");
        // SAFETY: `qkvz` holds n*qkvz_width (qkvz.n, shape-checked at load), `conv` is
        // alloc(n*qkv_width), `z` is alloc(n*vd), `conv_state` holds (kern - 1)*conv_dim and
        // `attn.conv` holds kern*conv_dim (conv_dim >= qkv_width from the config); the kernel
        // guards ch < qkvz_width and all ti/lag indexes stay within those lengths.
        unsafe {
            kernels::q4_gdn_conv_split::launch_unchecked(
                &gpu.client,
                grid(qkvz_width),
                CubeDim::new_1d(WG),
                qkvz.arg(),
                attn.conv.arg(),
                conv_state.arg(),
                conv.arg(),
                z.arg(),
                n as u32,
                qkvz_width as u32,
                qkv_width as u32,
                vd as u32,
                cfg.ssm_conv_kernel as u32,
                cfg.ssm_conv_dim() as u32,
            );
        }
        let out = gpu.alloc(n * vd);
        let ssm_state = layer_state.ssm_state.as_ref().expect("GDN state");
        // SAFETY: one cube per value head (grid x = nv) with dk = ssm_state threads (<= 256
        // and plane-aligned, checked at load); `conv` (n*(2*kd + vd)), `ba` (n*2*nv),
        // `z`/`out` (n*vd), `ssm_a`/`dt_bias` (nv), `norm` (dk) and `state` (nv*dk*dk) bound
        // every kernel index; comptime dk is the per-head width, runtime kd = nk*dk.
        unsafe {
            kernels::q4_gdn_recurrent::launch_unchecked(
                &gpu.client,
                CubeCount::Static(nv as u32, 1, 1),
                CubeDim::new_1d(hd as u32),
                conv.arg(),
                ba.arg(),
                z.arg(),
                attn.a.arg(),
                attn.dt_bias.arg(),
                attn.norm.arg(),
                ssm_state.arg(),
                out.arg(),
                n as u32,
                nk as u32,
                nv as u32,
                kd as u32,
                vd as u32,
                cfg.eps,
                hd,
            );
        }
        Ok(self.linear(gpu, &attn.out, &out, n))
    }

    fn attn_full(&self, l: usize, st: &mut State, x: &Buf, n: usize, pos0: usize) -> Result<Buf> {
        let cfg = &self.cfg;
        let gpu = &self.gpu;
        let Mixer::Full(attn) = &self.layers[l].mixer else {
            unreachable!()
        };
        let nh = cfg.n_heads;
        let nkv = cfg.n_heads_kv;
        let hd = cfg.head_dim_k;
        let kv_dim = cfg.kv_dim();
        let qg = self.linear(gpu, &attn.q, x, n);
        let kp = self.linear(gpu, &attn.k, x, n);
        let vp = self.linear(gpu, &attn.v, x, n);
        let q = gpu.alloc(n * nh * hd);
        let gate = gpu.alloc(n * nh * hd);
        let k = gpu.alloc(n * kv_dim);
        // SAFETY: grid is (nh + nkv, n) cubes of hd = 256 threads (head_dim_k == 256 checked
        // at load); `qg` (n*nh*2*hd), `kp` (n*kv_dim), `q_norm`/`k_norm` (hd), `q`/`gate`
        // (n*nh*hd) and `k` (n*kv_dim) bound every access for head < nh + nkv, t < n;
        // rope_dim <= hd is checked at load.
        unsafe {
            kernels::q4_full_norm::launch_unchecked(
                &gpu.client,
                CubeCount::Static((nh + nkv) as u32, n as u32, 1),
                CubeDim::new_1d(hd as u32),
                qg.arg(),
                kp.arg(),
                attn.q_norm.arg(),
                attn.k_norm.arg(),
                q.arg(),
                gate.arg(),
                k.arg(),
                nh as u32,
                nkv as u32,
                pos0 as u32,
                cfg.rope_dim as u32,
                cfg.rope_theta,
                cfg.eps,
                hd,
            );
        }
        let use_qsa = cfg.compress_ratio(l) > 0;
        let mask = if use_qsa {
            let idx_q = self.linear(gpu, &attn.idx_q, x, n);
            let idx_k = self.linear(gpu, &attn.idx_k, x, n);
            self.qsa_mask(l, st, &idx_q, &idx_k, n, pos0)?
        } else {
            gpu.zeros(n * self.max_ctx)
        };
        let layer_state = &mut st.layers[l];
        let k_cache = layer_state.k_cache.as_ref().expect("K cache");
        let v_cache = layer_state.v_cache.as_ref().expect("V cache");
        // SAFETY: `k`/`vp` hold n*kv_dim and the caches hold max_ctx*kv_dim; the kernel
        // guards i < t*width and pos = pos0 + ti < max_ctx (the caller also ensures
        // pos0 + n <= max_ctx); grid(n*kv_dim) covers all elements.
        unsafe {
            kernels::q4_store_kv::launch_unchecked(
                &gpu.client,
                grid(n * kv_dim),
                CubeDim::new_1d(WG),
                k.arg(),
                vp.arg(),
                k_cache.arg(),
                v_cache.arg(),
                pos0 as u32,
                n as u32,
                kv_dim as u32,
                self.max_ctx as u32,
            );
        }
        let nkeys = pos0 + n;
        let scores = gpu.alloc(n * nh * nkeys);
        let maxima = gpu.alloc(n * nh);
        let out = gpu.alloc(n * nh * hd);
        // SAFETY: `q`/`gate`/`out` hold n*nh*hd, the caches hold max_ctx*kv_dim, `mask` holds
        // n*max_ctx, `scores` holds n*nh*nkeys (nkeys = pos0 + n) and `maxima` holds n*nh;
        // both kernels guard their logical count (n*nh) and the key loop p < nkeys <= max_ctx
        // bounds every cache/mask/scores access; hd = 256 matches the comptime parameter.
        unsafe {
            kernels::q4_attention_scores::launch_unchecked(
                &gpu.client,
                grid(n * nh),
                CubeDim::new_1d(WG),
                q.arg(),
                k_cache.arg(),
                mask.arg(),
                scores.arg(),
                maxima.arg(),
                nh as u32,
                nkv as u32,
                pos0 as u32,
                nkeys as u32,
                self.max_ctx as u32,
                1.0 / (hd as f32).sqrt(),
                (n * nh) as u32,
                hd,
            );
            kernels::q4_attention_value::launch_unchecked(
                &gpu.client,
                cubes(n * nh),
                CubeDim::new_1d(hd as u32),
                gate.arg(),
                v_cache.arg(),
                mask.arg(),
                scores.arg(),
                maxima.arg(),
                out.arg(),
                nh as u32,
                nkv as u32,
                pos0 as u32,
                nkeys as u32,
                self.max_ctx as u32,
                (n * nh) as u32,
                hd,
            );
        }
        Ok(self.linear(gpu, &attn.out, &out, n))
    }

    fn qsa_mask(
        &self,
        l: usize,
        st: &mut State,
        iq: &Buf,
        ik: &Buf,
        n: usize,
        pos0: usize,
    ) -> Result<Buf> {
        let cfg = &self.cfg;
        let gpu = &self.gpu;
        let Mixer::Full(attn) = &self.layers[l].mixer else {
            unreachable!()
        };
        let ratio = cfg.compress_ratio(l);
        ensure!(ratio > 0, "QSA mask requested for a dense layer");
        let dim = cfg.indexer_head_dim;
        let n_idx = cfg.indexer_heads;
        let n_kv = pos0 + n;
        let n_pool = n_kv.div_ceil(ratio);
        let mask = gpu.alloc(n * self.max_ctx);
        let idx_keys = st.layers[l].idx_keys.as_ref().expect("indexer key cache");
        // SAFETY: `ik` holds n*dim (idx_k.n = indexer_head_dim, shape-checked at load) and
        // `idx_keys` holds max_ctx*dim; the kernel guards i < t*width, and
        // dst[(pos0 + ti)*dim + d] stays below max_ctx*dim because the caller ensures
        // pos0 + n <= max_ctx (this kernel has no max_ctx guard of its own).
        unsafe {
            kernels::q4_store_rows::launch_unchecked(
                &gpu.client,
                grid(n * dim),
                CubeDim::new_1d(WG),
                ik.arg(),
                idx_keys.arg(),
                pos0 as u32,
                n as u32,
                dim as u32,
            );
        }
        let pooled = gpu.alloc(n_pool * dim);
        // SAFETY: `idx_keys` holds max_ctx*dim, `idx_k_norm` holds dim and `pooled` is
        // alloc(n_pool*dim); the kernel guards p < n_pool (from n_kv = pos0 + n <= max_ctx)
        // and reads idx_keys[c*dim + d] with c < n_kv; cubes(n_pool) uses dim threads
        // (indexer_head_dim <= 256 and plane-aligned, checked at load).
        unsafe {
            kernels::q4_qsa_pool::launch_unchecked(
                &gpu.client,
                cubes(n_pool),
                CubeDim::new_1d(dim as u32),
                idx_keys.arg(),
                attn.idx_k_norm.arg(),
                pooled.arg(),
                ratio as u32,
                n_kv as u32,
                cfg.rope_dim as u32,
                cfg.rope_theta,
                cfg.eps,
                dim,
            );
        }
        let q = gpu.alloc(n * n_idx * dim);
        // SAFETY: `iq` holds n*n_idx*dim (idx_q.n, shape-checked at load), `idx_q_norm` holds
        // dim and `q` is alloc(n*n_idx*dim); the kernel guards h < total = n*n_idx and
        // base = h*dim bounds every read/write; cubes(n*n_idx) uses dim threads.
        unsafe {
            kernels::q4_qsa_query::launch_unchecked(
                &gpu.client,
                cubes(n * n_idx),
                CubeDim::new_1d(dim as u32),
                iq.arg(),
                attn.idx_q_norm.arg(),
                q.arg(),
                pos0 as u32,
                n_idx as u32,
                (n * n_idx) as u32,
                cfg.rope_dim as u32,
                cfg.rope_theta,
                cfg.eps,
                dim,
            );
        }
        let scores = gpu.alloc(n * n_pool);
        // SAFETY: `q` holds n*n_idx*dim, `pooled` holds n_pool*dim and `scores` is
        // alloc(n*n_pool); the kernel guards idx < total = n*n_pool and its dot loops stay
        // within dim and p < nv <= n_pool; cubes(n*n_pool) uses dim threads.
        unsafe {
            kernels::q4_qsa_scores::launch_unchecked(
                &gpu.client,
                cubes(n * n_pool),
                CubeDim::new_1d(dim as u32),
                q.arg(),
                pooled.arg(),
                scores.arg(),
                n_idx as u32,
                n_pool as u32,
                pos0 as u32,
                ratio as u32,
                1.0 / (dim as f32).sqrt(),
                dim as u32,
                (n * n_pool) as u32,
            );
        }
        let top_pool = (cfg.indexer_top_k / ratio).min(n_pool);
        // SAFETY: `scores` holds n*n_pool and `mask` is alloc(n*max_ctx); the kernel guards
        // ti < total = n and thread 0 writes mask[ti*max_ctx + p] only for
        // p <= pos0 + ti < max_ctx (caller ensure) and touches scores[ti*n_pool + p] with
        // p < n_pool; cubes(n) covers all tokens.
        unsafe {
            kernels::q4_qsa_sel::launch_unchecked(
                &gpu.client,
                cubes(n),
                CubeDim::new_1d(WG),
                scores.arg(),
                mask.arg(),
                n_kv as u32,
                n_pool as u32,
                ratio as u32,
                top_pool as u32,
                pos0 as u32,
                self.max_ctx as u32,
                n as u32,
            );
        }
        Ok(mask)
    }

    fn pack_experts(
        gpu: &Gpu,
        gguf: &Gguf,
        info: &TensorInfo,
        experts: &[usize],
        mut prof: Option<&mut Prof>,
    ) -> Result<Weight> {
        ensure!(
            info.dims.len() == 3,
            "{}: expected an expert stack",
            info.name
        );
        ensure!(!experts.is_empty(), "empty expert selection");
        let n_experts = info.dims[2] as usize;
        let rows = info.dims[1] as usize;
        let cols = info.dims[0] as usize;
        let expert_bytes = info.nbytes / n_experts;
        let per_numel = info.numel() as usize / n_experts;
        let format = quant::gpu_fmt(info.ty);
        if fmt::has_per_block_w1(format) {
            ensure!(
                per_numel % 32 == 0 && (per_numel / 32) % fmt::scale_block_align(format) == 0,
                "{}: expert blocks are misaligned for packed scales",
                info.name
            );
        }
        let w0_len = fmt::w0_words(format, per_numel * experts.len());
        let w1_len = if fmt::has_per_block_w1(format) {
            fmt::w1_words(format, per_numel * experts.len())
        } else {
            fmt::w1_words(format, per_numel)
        };
        let mut w0 = Vec::with_capacity(w0_len);
        let mut w1 = Vec::with_capacity(w1_len);
        for batch in experts.chunks(16) {
            let packed: Result<Vec<quant::Packed>> = batch
                .par_iter()
                .map(|&expert| {
                    let raw = gguf.read_tensor_bytes(info, expert * expert_bytes, expert_bytes)?;
                    Ok(repack(info.ty, &raw))
                })
                .collect();
            for (index, packed) in packed?.into_iter().enumerate() {
                w0.extend_from_slice(&packed.w0);
                if fmt::has_per_block_w1(format) {
                    w1.extend_from_slice(&packed.w1);
                } else if index == 0 && w1.is_empty() {
                    w1 = packed.w1;
                }
            }
        }
        ensure!(
            w0.len() == w0_len,
            "{}: packed expert size mismatch",
            info.name
        );
        ensure!(
            w1.len() == w1_len,
            "{}: packed expert scale size mismatch",
            info.name
        );
        if let Some(prof) = prof.as_mut() {
            prof.tick(gpu, PROF_PACK);
        }
        let weight = Weight::new(
            QWeight {
                fmt: format,
                n: rows * experts.len(),
                k: cols,
                w0: gpu.upload_u32(&w0),
                w1: gpu.upload_u32(&w1),
            },
            info.ty,
            &info.name,
        )?;
        if let Some(prof) = prof.as_mut() {
            prof.tick(gpu, PROF_UPLOAD);
            if prof.on {
                prof.expert_host_bytes += expert_bytes * experts.len();
                prof.expert_upload_bytes += weight.bytes();
            }
        }
        Ok(weight)
    }

    fn ffn(
        &self,
        l: usize,
        x: &Buf,
        n: usize,
        mut trace: Option<&mut GpuTrace>,
        prof: &mut Prof,
    ) -> Result<Buf> {
        let cfg = &self.cfg;
        let gpu = &self.gpu;
        let ffn = &self.layers[l].ffn;
        let ne = cfg.n_experts;
        let topk = cfg.n_expert_used;
        let inter = cfg.expert_ff(l);
        let hidden = cfg.hidden;
        let logits = if ffn.router.fmt == fmt::F32 {
            let out = gpu.alloc(n * ne);
            // SAFETY: `router.w0` holds ne*hidden u32 words (F32 weights, shape-checked at load),
            // `x` holds n*hidden and `out` is alloc(n*ne); the kernel guards i < total = n*ne and
            // reads w[expert*hidden + k] / x[token*hidden + k] with expert < ne, token < n, k < hidden.
            unsafe {
                kernels::q4_router_f32::launch_unchecked(
                    &gpu.client,
                    grid(n * ne),
                    CubeDim::new_1d(WG),
                    ffn.router.w0.arg(),
                    x.arg(),
                    out.arg(),
                    ne as u32,
                    hidden as u32,
                    (n * ne) as u32,
                );
            }
            out
        } else {
            self.linear(gpu, &ffn.router, x, n)
        };
        record(&mut trace, gpu, format!("ffn_router-{l}"), &logits);
        let (ids, wts) = gpu.moe_route(&logits, n, ne, ne, topk);
        let host_ids = if ffn.resident.is_none() || trace.is_some() {
            let host_ids = gpu.read_u32(&ids);
            prof.downloaded(host_ids.len() * 4);
            Some(host_ids)
        } else {
            None
        };
        if let Some(entries) = trace.as_deref_mut() {
            let host_ids = host_ids.as_ref().expect("traced router IDs are read back");
            entries.push((
                format!("ffn_moe_topk-{l}"),
                host_ids.iter().map(|&id| id as f32).collect(),
            ));
        }
        record(&mut trace, gpu, format!("ffn_moe_weights-{l}"), &wts);
        prof.tick(gpu, PROF_ROUTE);
        let npairs = n * topk;
        let streamed;
        let (gate, up, down, desc) = if let Some(resident) = &ffn.resident {
            let desc = gpu.moe_direct_desc(&ids, npairs);
            (&resident.gate, &resident.up, &resident.down, desc)
        } else {
            let host_ids = host_ids
                .as_ref()
                .expect("streamed router IDs are read back");
            let (experts, remapped) = compact_expert_ids(host_ids, ne)?;
            streamed = (
                Self::pack_experts(gpu, &self.gguf, &ffn.gate, &experts, Some(&mut *prof))?,
                Self::pack_experts(gpu, &self.gguf, &ffn.up, &experts, Some(&mut *prof))?,
                Self::pack_experts(gpu, &self.gguf, &ffn.down, &experts, Some(&mut *prof))?,
            );
            let ids = gpu.upload_u32(&remapped);
            let desc = gpu.moe_direct_desc(&ids, npairs);
            (&streamed.0, &streamed.1, &streamed.2, desc)
        };
        ensure!(gate.fmt == up.fmt, "expert gate/up format mismatch");
        prof.tick(gpu, PROF_UPLOAD);
        let act = gpu.alloc(npairs * inter);
        let y = gpu.alloc(npairs * hidden);
        let expert_x = self.activation(gpu, gate.activation, x, n * hidden);
        gpu.moe_gate_up(
            (&gate.w0, &gate.w1),
            (&up.w0, &up.w1),
            gate.fmt,
            &expert_x,
            &desc,
            npairs,
            &act,
            inter,
            hidden,
            topk,
            1,
        );
        let expert_act = self.activation(gpu, down.activation, &act, npairs * inter);
        gpu.moe_down(
            (&down.w0, &down.w1),
            down.fmt,
            &expert_act,
            &desc,
            npairs,
            &y,
            hidden,
            inter,
            1,
        );
        let out = gpu.alloc(n * hidden);
        // SAFETY: `y` holds n*topk*hidden, `wts` holds n*topk and `out` is alloc(n*hidden);
        // the kernel guards i < t*hidden = n*hidden and reads y[(r*topk + k)*hidden + c] /
        // wts[r*topk + k] with r < n, k < topk; grid(n*hidden) covers all elements.
        unsafe {
            kernels::q4_combine_topk::launch_unchecked(
                &gpu.client,
                grid(n * hidden),
                CubeDim::new_1d(WG),
                y.arg(),
                wts.arg(),
                out.arg(),
                n as u32,
                hidden as u32,
                topk as u32,
            );
        }
        prof.tick(gpu, PROF_EXPERTS);

        let shared_inter = cfg.shared_expert_ff;
        let sh_g = self.linear(gpu, &ffn.shared_gate, x, n);
        let sh_u = self.linear(gpu, &ffn.shared_up, x, n);
        let sh_act = gpu.swiglu(&sh_g, &sh_u, n * shared_inter);
        let sh_d = self.linear(gpu, &ffn.shared_down, &sh_act, n);
        let sh_scale = gpu.alloc(n);
        // SAFETY: `shared_gate_inp` holds hidden, `x`/`sh_d` hold n*hidden and `sh_scale` is
        // alloc(n); q4_sigmoid_vec guards r < rows = n with dot indexes j < hidden, and
        // q4_scale_rows guards i < rows*cols = n*hidden with scale[i/cols] < n; the grids
        // cubes(n) / grid(n*hidden) cover all work.
        unsafe {
            kernels::q4_sigmoid_vec::launch_unchecked(
                &gpu.client,
                cubes(n),
                CubeDim::new_1d(WG),
                ffn.shared_gate_inp.arg(),
                x.arg(),
                sh_scale.arg(),
                hidden as u32,
                n as u32,
            );
            kernels::q4_scale_rows::launch_unchecked(
                &gpu.client,
                grid(n * hidden),
                CubeDim::new_1d(WG),
                sh_d.arg(),
                sh_scale.arg(),
                n as u32,
                hidden as u32,
            );
        }
        gpu.add_inplace(&out, &sh_d, n * hidden);
        prof.tick(gpu, PROF_SHARED);
        Ok(out)
    }
}

fn activation_selftest(gpu: &Gpu) -> Result<()> {
    let mut values = vec![0.0f32; 512];
    for (i, v) in values[256..].iter_mut().enumerate() {
        *v = ((i * 37 % 255) as f32 - 127.0) / 17.0;
    }
    for (i, value) in [
        127.0,
        -127.0,
        0.5,
        -0.5,
        2.5,
        -2.5,
        1.5,
        -1.5,
        0.499_999_97,
        -0.499_999_97,
        2.499_999_8,
        -2.499_999_8,
        0.0,
        -0.0,
        1.0,
        -1.0,
    ]
    .into_iter()
    .enumerate()
    {
        values[i] = value;
    }
    let input = gpu.upload_f32(&values);
    let q8k = gpu.alloc(values.len());
    // SAFETY: `input` and `q8k` both hold 512 f32; blocks = 2 with cubes(2) x 256 threads
    // and the kernel guards block < 2, each cube touching only its own 256-element block.
    unsafe {
        kernels::q4_q8k_round::launch_unchecked(
            &gpu.client,
            cubes(2),
            CubeDim::new_1d(256),
            input.arg(),
            q8k.arg(),
            2,
        );
    }
    let got = gpu.read_f32(&q8k);
    for block in 0..2 {
        let want = crate::q8k::quantize_q8_k(&values[block * 256..(block + 1) * 256])?.dequantize();
        for (i, (&g, &w)) in got[block * 256..(block + 1) * 256]
            .iter()
            .zip(&want)
            .enumerate()
        {
            ensure!(
                g.to_bits() == w.to_bits(),
                "Q8_K block {block} element {i}: got {g:?}, want {w:?}"
            );
        }
    }

    let q80 = gpu.alloc(values.len());
    // SAFETY: `input` and `q80` both hold 512 f32; blocks = 16 with cubes(16) x 32
    // threads and the kernel guards block < 16, each cube touching its own 32-element
    // block.
    unsafe {
        kernels::q4_q80_round::launch_unchecked(
            &gpu.client,
            cubes(values.len() / 32),
            CubeDim::new_1d(32),
            input.arg(),
            q80.arg(),
            (values.len() / 32) as u32,
        );
    }
    let got = gpu.read_f32(&q80);
    for (block, src) in values.chunks_exact(32).enumerate() {
        let amax = src.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let d16 = half::f16::from_f32(d).to_f32();
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        for (i, &v) in src.iter().enumerate() {
            let want = d16 * (v * id).round();
            let g = got[block * 32 + i];
            ensure!(
                g.to_bits() == want.to_bits(),
                "Q8_0 block {block} element {i}: got {g:?}, want {want:?}"
            );
        }
    }
    eprintln!("qwen4gpu selftest activation_rounding: PASS");
    Ok(())
}

fn launch_boundary_selftest(gpu: &Gpu) -> Result<()> {
    const BLOCKS: usize = 65_537;
    const SENTINEL: f32 = -7.0;

    let total = BLOCKS * 32;
    let mut input_values = vec![0.0f32; total + 32];
    input_values[total..].fill(1.0);
    let input = gpu.upload_f32(&input_values);
    let output = gpu.upload_f32(&vec![SENTINEL; total + 32]);
    // SAFETY: `input`/`output` hold BLOCKS*32 + 32 elements; the kernel guards
    // block < BLOCKS = 65_537, so the 32 trailing sentinel elements are never touched
    // (this launch is the negative control); cubes(BLOCKS) folds within the grid limits.
    unsafe {
        kernels::q4_q80_round::launch_unchecked(
            &gpu.client,
            cubes(BLOCKS),
            CubeDim::new_1d(32),
            input.arg(),
            output.arg(),
            BLOCKS as u32,
        );
    }
    let got = gpu.read_f32(&output);
    ensure!(
        got[..total].iter().all(|&value| value == 0.0),
        "Q8_0 launch boundary changed an active output"
    );
    ensure!(
        got[total..]
            .iter()
            .all(|&value| value.to_bits() == SENTINEL.to_bits()),
        "Q8_0 padding cube wrote past the logical output"
    );

    let n_pool = BLOCKS;
    let dim = 32usize;
    let q = gpu.zeros(dim);
    let pooled = gpu.zeros(n_pool * dim);
    let scores = gpu.upload_f32(&vec![SENTINEL; BLOCKS + 32]);
    // SAFETY: `q` holds 32, `pooled` holds BLOCKS*32 and `scores` holds BLOCKS + 32; the
    // kernel guards idx < total = BLOCKS and with pos0 = 0, ratio = 4 no q/pooled reads
    // occur (nv = 0), so only scores[idx] < BLOCKS is written and the sentinels survive.
    unsafe {
        kernels::q4_qsa_scores::launch_unchecked(
            &gpu.client,
            cubes(BLOCKS),
            CubeDim::new_1d(dim as u32),
            q.arg(),
            pooled.arg(),
            scores.arg(),
            1,
            n_pool as u32,
            0,
            4,
            1.0 / (dim as f32).sqrt(),
            dim as u32,
            BLOCKS as u32,
        );
    }
    let got = gpu.read_f32(&scores);
    ensure!(
        got[..BLOCKS].iter().all(|&value| value == -1.0e30),
        "QSA launch boundary changed an active score"
    );
    ensure!(
        got[BLOCKS..]
            .iter()
            .all(|&value| value.to_bits() == SENTINEL.to_bits()),
        "QSA padding cube wrote past the logical scores"
    );
    eprintln!("qwen4gpu selftest launch_boundaries: PASS");
    Ok(())
}

fn f16_selftest(gpu: &Gpu) -> Result<()> {
    let values = [
        0.0,
        -0.0,
        1.0,
        -2.0,
        2f32.powi(-25),
        2f32.powi(-24),
        2f32.powi(-15),
        2f32.powi(-14),
        1.000_488_281_25,
        1.001_464_843_75,
        65_504.0,
        65_520.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let input = gpu.upload_f32(&values);
    let keys = gpu.zeros(values.len());
    let values_out = gpu.zeros(values.len());
    // SAFETY: `input` (used as both k and v) and `keys`/`values_out` all hold 14 f32;
    // with t = 1, width = 14, pos0 = 0, max_ctx = 1 the kernel guards i < t*width = 14
    // and pos < max_ctx, so every access is in bounds; grid(14) covers all elements.
    unsafe {
        kernels::q4_store_kv::launch_unchecked(
            &gpu.client,
            grid(values.len()),
            CubeDim::new_1d(WG),
            input.arg(),
            input.arg(),
            keys.arg(),
            values_out.arg(),
            0,
            1,
            values.len() as u32,
            1,
        );
    }
    let got = gpu.read_f32(&keys);
    for (i, (&g, &v)) in got.iter().zip(&values).enumerate() {
        let want = half::f16::from_f32(v).to_f32();
        ensure!(
            if v.is_nan() {
                g.is_nan()
            } else {
                g.to_bits() == want.to_bits()
            },
            "f16 edge {i}: got {g:?}, want {want:?}"
        );
    }
    eprintln!("qwen4gpu selftest f16_edges: PASS");
    Ok(())
}

/// Grouped norm with distinct per-group weights: using the input row's slice
/// instead of the group's own weight slice changes the output by O(1).
fn grouped_norm_selftest(gpu: &Gpu) -> Result<()> {
    const GROUPS: usize = 3;
    const D: usize = 64;
    const ROWS: usize = 2;
    let total = ROWS * GROUPS;
    let mut x = vec![0.0f32; ROWS * GROUPS * D];
    for (i, v) in x.iter_mut().enumerate() {
        *v = ((i * 37 % 251) as f32 - 125.0) / 64.0;
    }
    let mut w = vec![0.0f32; GROUPS * D];
    for (i, v) in w.iter_mut().enumerate() {
        *v = 1.0 + (i / D) as f32 * 0.5 + (i % D) as f32 * 0.01;
    }
    let xb = gpu.upload_f32(&x);
    let wb = gpu.upload_f32(&w);
    let out = gpu.alloc(x.len());
    // SAFETY: `xb`/`out` hold ROWS*GROUPS*D f32 and `wb` holds GROUPS*D; the
    // kernel guards idx < total = ROWS*GROUPS and reads
    // x[(row*GROUPS + group)*D + i] < ROWS*GROUPS*D and w[group*D + i] < GROUPS*D;
    // cubes(total) covers all (row, group) pairs.
    unsafe {
        kernels::q4_grouped_norm::launch_unchecked(
            &gpu.client,
            cubes(total),
            CubeDim::new_1d(WG),
            xb.arg(),
            wb.arg(),
            out.arg(),
            GROUPS as u32,
            D as u32,
            total as u32,
            1e-5,
        );
    }
    let got = gpu.read_f32(&out);
    let eps = 1e-5f32;
    let mut max_abs = 0.0f32;
    for r in 0..ROWS {
        for g in 0..GROUPS {
            let base = (r * GROUPS + g) * D;
            let ss: f32 = (0..D).map(|i| x[base + i] * x[base + i]).sum();
            let inv = 1.0 / (ss / D as f32 + eps).sqrt();
            for i in 0..D {
                let want = x[base + i] * inv * w[g * D + i];
                max_abs = max_abs.max((got[base + i] - want).abs());
            }
        }
    }
    eprintln!("qwen4gpu selftest grouped_norm_distinct_weights: max_abs={max_abs:.6e}");
    ensure!(
        max_abs < 1e-3,
        "grouped norm distinct weights: max_abs {max_abs} exceeds 1e-3"
    );
    Ok(())
}

/// QSA negative controls on synthetic buffers: incomplete pooled blocks stay
/// zero, invisible blocks score -1e30, and score ties keep the lowest indices.
fn qsa_selftest(gpu: &Gpu) -> Result<()> {
    const DIM: usize = 32;
    const RATIO: u32 = 4;
    const N_KV: u32 = 10; // two complete blocks plus one incomplete tail block
    let n_pool = (N_KV as usize).div_ceil(RATIO as usize);

    let mut idx_keys = vec![0.0f32; N_KV as usize * DIM];
    for (i, v) in idx_keys.iter_mut().enumerate() {
        *v = ((i * 53 % 199) as f32 - 99.0) / 32.0;
    }
    let mut k_norm = vec![0.0f32; DIM];
    for (i, v) in k_norm.iter_mut().enumerate() {
        *v = 1.0 + i as f32 * 0.02;
    }
    let keys = gpu.upload_f32(&idx_keys);
    let norm = gpu.upload_f32(&k_norm);
    let pooled = gpu.alloc(n_pool * DIM);
    // SAFETY: `keys` holds N_KV*DIM, `norm` holds DIM and `pooled` is
    // alloc(n_pool*DIM) with n_pool = ceil(N_KV/RATIO) as the kernel computes;
    // the kernel guards p < n_pool and reads keys[c*DIM + d] with c < N_KV;
    // cubes(n_pool) uses DIM threads (DIM <= 256).
    unsafe {
        kernels::q4_qsa_pool::launch_unchecked(
            &gpu.client,
            cubes(n_pool),
            CubeDim::new_1d(DIM as u32),
            keys.arg(),
            norm.arg(),
            pooled.arg(),
            RATIO,
            N_KV,
            8,
            10_000.0,
            1e-5,
            DIM,
        );
    }
    let got = gpu.read_f32(&pooled);
    ensure!(
        got[2 * DIM..]
            .iter()
            .all(|&v| v.to_bits() == 0.0f32.to_bits()),
        "QSA incomplete pooled block is not exactly zero"
    );
    ensure!(
        got[..2 * DIM].iter().all(|v| v.is_finite()) && got[..2 * DIM].iter().any(|&v| v != 0.0),
        "QSA complete pooled blocks look wrong"
    );

    // Score ties: equal scores must keep the lowest block indices first.
    const N_POOL: u32 = 4;
    const MAX_CTX: u32 = 16;
    let scores = gpu.upload_f32(&vec![0.5f32; N_POOL as usize]);
    let mask = gpu.upload_f32(&vec![-7.0f32; MAX_CTX as usize]);
    // One token at pos0 = 3 (n_kv = 4): nv = (3+1)/2 = 2 complete blocks visible.
    // SAFETY: `scores` holds N_POOL and `mask` holds MAX_CTX; the kernel guards
    // ti < total = 1 and thread 0 writes mask[ti*MAX_CTX + p] only for p <= pos0
    // and p < n_kv <= MAX_CTX, and touches scores[ti*N_POOL + p] with p < N_POOL;
    // cubes(1) covers the single token.
    unsafe {
        kernels::q4_qsa_sel::launch_unchecked(
            &gpu.client,
            cubes(1),
            CubeDim::new_1d(WG),
            scores.arg(),
            mask.arg(),
            4,
            N_POOL,
            2,
            2,
            3,
            MAX_CTX,
            1,
        );
    }
    let got_mask = gpu.read_f32(&mask);
    let got_scores = gpu.read_f32(&scores);
    ensure!(
        got_mask[..4].iter().all(|&v| v == 0.0),
        "QSA score ties did not keep the lowest blocks: {:?}",
        &got_mask[..8]
    );
    ensure!(
        got_mask[4..]
            .iter()
            .all(|&v| v.to_bits() == (-7.0f32).to_bits()),
        "QSA sel wrote past the visible keys: {:?}",
        &got_mask[4..]
    );
    ensure!(
        got_scores[0].to_bits() == (-1.0e30f32).to_bits()
            && got_scores[1].to_bits() == (-1.0e30f32).to_bits(),
        "QSA sel did not consume the selected scores: {got_scores:?}"
    );

    // Invisible (incomplete or future) blocks must score -1e30.
    let q = gpu.upload_f32(&vec![0.25f32; DIM]);
    let pooled_b = gpu.upload_f32(&vec![0.5f32; n_pool * DIM]);
    let scores2 = gpu.alloc(n_pool);
    // One token at pos0 = 3 with ratio 4: nv = (3+0+1)/4 = 1 block visible.
    // SAFETY: `q` holds DIM (one query head), `pooled_b` holds n_pool*DIM and
    // `scores2` is alloc(n_pool); the kernel guards idx < total = n_pool and its
    // dot loops stay within DIM and p < nv <= n_pool; cubes(n_pool) uses DIM
    // threads.
    unsafe {
        kernels::q4_qsa_scores::launch_unchecked(
            &gpu.client,
            cubes(n_pool),
            CubeDim::new_1d(DIM as u32),
            q.arg(),
            pooled_b.arg(),
            scores2.arg(),
            1,
            n_pool as u32,
            3,
            RATIO,
            1.0 / (DIM as f32).sqrt(),
            DIM as u32,
            n_pool as u32,
        );
    }
    let got2 = gpu.read_f32(&scores2);
    ensure!(got2[0].is_finite(), "QSA scores: visible block not scored");
    ensure!(
        got2[1].to_bits() == (-1.0e30f32).to_bits() && got2[2].to_bits() == (-1.0e30f32).to_bits(),
        "QSA scores: invisible blocks must be -1e30, got {got2:?}"
    );
    eprintln!("qwen4gpu selftest qsa_controls: PASS");
    Ok(())
}

fn compare_trace(label: &str, got: &GpuTrace, want: &[(String, Vec<f32>)]) -> Result<()> {
    let mut expert_mismatches = 0usize;
    let mut expert_slots = 0usize;
    for (name, got) in got {
        let want = want
            .iter()
            .find(|(candidate, _)| candidate == name)
            .map(|(_, values)| values)
            .ok_or_else(|| anyhow::anyhow!("{label}: missing CPU trace {name}"))?;
        ensure!(got.len() == want.len(), "{label} {name}: length mismatch");
        let mut max_abs = 0.0f32;
        let mut sum_abs = 0.0f64;
        for (&g, &w) in got.iter().zip(want) {
            ensure!(
                g.is_finite() && w.is_finite(),
                "{label} {name}: non-finite value"
            );
            let diff = (g - w).abs();
            max_abs = max_abs.max(diff);
            sum_abs += diff as f64;
        }
        let mean_abs = sum_abs / got.len().max(1) as f64;
        if name.starts_with("ffn_moe_topk-") {
            expert_slots += got.len();
            expert_mismatches += got
                .iter()
                .zip(want)
                .filter(|(got, want)| got != want)
                .count();
        }
        if name.starts_with("l_last-") || max_abs > 1.0e-3 {
            eprintln!(
                "qwen4gpu trace {label} {name}: max_abs={max_abs:.6e} mean_abs={mean_abs:.6e}"
            );
        }
    }
    if expert_mismatches > 0 {
        let rate_pct = 100.0 * expert_mismatches as f64 / expert_slots.max(1) as f64;
        eprintln!(
            "qwen4gpu trace {label}: WARNING: {expert_mismatches}/{expert_slots} expert ID slots mismatch ({rate_pct:.1}%); trace coverage is partial and single-prompt mismatches are not gated — the qwen4-cpu-ref band gates the rate over many tokens"
        );
    }
    Ok(())
}

const REFERENCE_REL_L2_LIMIT: f64 = 0.20;

/// Exactness class `qwen4-cpu-ref` (lossy): the GPU forward against the native
/// CPU reference is gated by a quality band over [`BAND_TOKENS`] greedily
/// generated, teacher-forced tokens, not by per-op equivalence. PROVISIONAL
/// thresholds: the band prints its measured statistics — calibrate these
/// against them and the reviewer discussion before landing.
const BAND_TOKENS: usize = 32;
const EXPERT_MISMATCH_RATE_LIMIT: f64 = 0.40;

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Relative L2 distance between two logit vectors, the band's quality metric.
fn relative_l2(got: &[f32], want: &[f32]) -> f64 {
    let mut diff_l2 = 0.0f64;
    let mut want_l2 = 0.0f64;
    for (&g, &w) in got.iter().zip(want) {
        let diff = (g - w) as f64;
        diff_l2 += diff * diff;
        want_l2 += (w as f64) * (w as f64);
    }
    (diff_l2 / want_l2.max(1.0e-30)).sqrt()
}

fn compare_exact(label: &str, got: &[f32], want: &[f32]) -> Result<()> {
    ensure!(got.len() == want.len(), "{label}: length mismatch");
    ensure!(
        got.iter()
            .zip(want)
            .all(|(g, w)| g.to_bits() == w.to_bits()),
        "{label}: chunk-dependent output"
    );
    eprintln!("qwen4gpu selftest {label}: bit-exact");
    Ok(())
}

fn compare_logits(label: &str, got: &[f32], want: &[f32]) -> Result<()> {
    ensure!(got.len() == want.len(), "{label}: logits length mismatch");
    ensure!(
        got.iter().all(|v| v.is_finite()) && want.iter().all(|v| v.is_finite()),
        "{label}: non-finite logits"
    );
    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (&g, &w) in got.iter().zip(want) {
        let diff = (g - w).abs();
        max_abs = max_abs.max(diff);
        max_rel = max_rel.max(diff / w.abs().max(1.0e-5));
    }
    let rel_l2 = relative_l2(got, want);
    let got_top = argmax(got);
    let want_top = argmax(want);
    eprintln!(
        "qwen4gpu selftest {label}: max_abs={max_abs:.6e} max_rel={max_rel:.6e} rel_l2={rel_l2:.6e} argmax got={got_top} want={want_top}"
    );
    ensure!(got_top == want_top, "{label}: greedy token mismatch");
    ensure!(
        rel_l2 <= REFERENCE_REL_L2_LIMIT,
        "{label}: relative L2 {rel_l2} exceeds {REFERENCE_REL_L2_LIMIT}"
    );
    Ok(())
}

/// CPU reference data for the `qwen4-cpu-ref` quality band: a continuation
/// generated greedily by the native CPU reference, with the reference logits
/// and router expert IDs recorded at each generated position.
struct BandRef {
    tokens: Vec<u32>,
    prompt_len: usize,
    logits: Vec<Vec<f32>>,
    topk: Vec<Vec<(String, Vec<f32>)>>,
}

fn reference_band_cpu(cpu: &crate::qwen4::Model, prompt: &[u32]) -> Result<BandRef> {
    let mut st = crate::qwen4::State::new(cpu.config());
    let mut tokens = prompt.to_vec();
    let mut logits = cpu.forward(&mut st, prompt)?;
    let mut band_logits = Vec::new();
    let mut band_topk = Vec::new();
    for _ in 0..BAND_TOKENS {
        let next = argmax(&logits) as u32;
        tokens.push(next);
        let mut trace = crate::qwen4::Trace::default();
        logits = cpu.forward_traced(&mut st, &[next], &mut trace)?;
        band_logits.push(logits.clone());
        band_topk.push(
            trace
                .entries()
                .iter()
                .filter(|(name, _)| name.starts_with("ffn_moe_topk-"))
                .map(|(name, values)| (name.clone(), values.clone()))
                .collect(),
        );
    }
    Ok(BandRef {
        tokens,
        prompt_len: prompt.len(),
        logits: band_logits,
        topk: band_topk,
    })
}

/// Teacher-force the GPU model over the band sequence and gate the
/// `qwen4-cpu-ref` class: the mean per-token relative L2 and the expert-ID
/// mismatch rate against the CPU reference must stay within their (provisional)
/// limits.
fn reference_band_gpu(model: &Model, band: &BandRef) -> Result<()> {
    let mut st = model.new_state();
    model.forward(&mut st, &band.tokens[..band.prompt_len])?;
    let mut sum_rel_l2 = 0.0f64;
    let mut max_rel_l2 = 0.0f64;
    let mut greedy_agree = 0usize;
    let mut mismatches = 0usize;
    let mut slots = 0usize;
    for (i, &token) in band.tokens[band.prompt_len..].iter().enumerate() {
        let mut trace = GpuTrace::new();
        let logits = model.forward_inner(&mut st, &[token], Some(&mut trace))?;
        let want = &band.logits[i];
        let rel = relative_l2(&logits, want);
        sum_rel_l2 += rel;
        max_rel_l2 = max_rel_l2.max(rel);
        if argmax(&logits) == argmax(want) {
            greedy_agree += 1;
        }
        for (name, got_ids) in trace.iter() {
            if !name.starts_with("ffn_moe_topk-") {
                continue;
            }
            let want_ids = band.topk[i]
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, values)| values)
                .ok_or_else(|| anyhow::anyhow!("band: missing CPU trace {name}"))?;
            ensure!(
                got_ids.len() == want_ids.len(),
                "band {name}: length mismatch"
            );
            slots += got_ids.len();
            mismatches += got_ids.iter().zip(want_ids).filter(|(g, w)| g != w).count();
        }
    }
    let n = band.logits.len();
    let mean_rel_l2 = sum_rel_l2 / n as f64;
    let rate = mismatches as f64 / slots.max(1) as f64;
    eprintln!(
        "qwen4gpu selftest band: {n} tokens, mean rel_l2={mean_rel_l2:.6e} max rel_l2={max_rel_l2:.6e} greedy agree={greedy_agree}/{n} expert mismatch={mismatches}/{slots} ({:.1}%)",
        rate * 100.0
    );
    ensure!(
        mean_rel_l2 <= REFERENCE_REL_L2_LIMIT,
        "band: mean relative L2 {mean_rel_l2} exceeds {REFERENCE_REL_L2_LIMIT}"
    );
    ensure!(
        rate <= EXPERT_MISMATCH_RATE_LIMIT,
        "band: expert ID mismatch rate {rate} exceeds {EXPERT_MISMATCH_RATE_LIMIT}"
    );
    Ok(())
}

fn linear_chunk_selftest(model: &Model) -> Result<()> {
    let Mixer::Recurrent(attn) = &model.layers[0].mixer else {
        unreachable!()
    };
    for w in [&model.layers[0].hc_attn.down_inject, &attn.qkvz, &attn.out] {
        let values: Vec<f32> = (0..5 * w.k)
            .map(|i| ((i * 37 % 251) as f32 - 125.0) / 64.0)
            .collect();
        let x = model.gpu.upload_f32(&values);
        let whole = model.gpu.read_f32(&model.linear(&model.gpu, w, &x, 5));
        let mut max_abs = 0.0f32;
        for token in 0..5 {
            let xi = Buf {
                h: x.h.clone().offset_start((token * w.k * 4) as u64),
                len: w.k,
            };
            let part = model.gpu.read_f32(&model.linear(&model.gpu, w, &xi, 1));
            for row in 0..w.n {
                let diff = (whole[token * w.n + row] - part[row]).abs();
                ensure!(diff.is_finite(), "non-finite projection comparison");
                max_abs = max_abs.max(diff);
            }
        }
        eprintln!(
            "qwen4gpu selftest linear_chunk fmt={}: max_abs={max_abs:.6e}",
            w.fmt
        );
        ensure!(max_abs == 0.0, "linear chunk mismatch for format {}", w.fmt);
    }
    Ok(())
}

fn print_chunk_diff(
    model: &Model,
    label: &str,
    whole: &Buf,
    parts: &[Buf],
    width: usize,
) -> Result<()> {
    let whole = model.gpu.read_f32(whole);
    let mut max_abs = 0.0f32;
    for (token, part) in parts.iter().enumerate() {
        let part = model.gpu.read_f32(part);
        for i in 0..width {
            max_abs = max_abs.max((whole[token * width + i] - part[i]).abs());
        }
    }
    eprintln!("qwen4gpu selftest chunk_{label}: max_abs={max_abs:.6e}");
    ensure!(max_abs == 0.0, "{label}: chunk-dependent output");
    Ok(())
}

fn chunk_ops_selftest(model: &Model) -> Result<()> {
    let hidden = model.cfg.hidden;
    let values: Vec<f32> = (0..5 * hidden)
        .map(|i| ((i * 37 % 251) as f32 - 125.0) / 64.0)
        .collect();
    let x = model.gpu.upload_f32(&values);
    let row = |token: usize| Buf {
        h: x.h.clone().offset_start((token * hidden * 4) as u64),
        len: hidden,
    };

    // Warm both states with the same token first so the recurrence starts from
    // nonzero state; chunk parity must still hold.
    let mut whole_state = model.new_state();
    let mut part_state = model.new_state();
    model.attn_linear(0, &mut whole_state, &row(0), 1)?;
    model.attn_linear(0, &mut part_state, &row(0), 1)?;
    let whole = model.attn_linear(0, &mut whole_state, &x, 5)?;
    let mut parts = Vec::new();
    for token in 0..5 {
        parts.push(model.attn_linear(0, &mut part_state, &row(token), 1)?);
    }
    print_chunk_diff(model, "gdn", &whole, &parts, hidden)?;

    let residual_values: Vec<f32> = (0..5 * model.cfg.hc_dim())
        .map(|i| ((i * 19 % 241) as f32 - 120.0) / 32.0)
        .collect();
    let residual = model.gpu.upload_f32(&residual_values);
    let residual_row = |token: usize| Buf {
        h: residual
            .h
            .clone()
            .offset_start((token * model.cfg.hc_dim() * 4) as u64),
        len: model.cfg.hc_dim(),
    };
    let mut whole_state = model.new_state();
    let mut part_state = model.new_state();
    model.ple_layer(1, &mut whole_state, &residual_row(0), &row(0), 1)?;
    model.ple_layer(1, &mut part_state, &residual_row(0), &row(0), 1)?;
    let whole = model.ple_layer(1, &mut whole_state, &residual, &x, 5)?;
    let mut parts = Vec::new();
    for token in 0..5 {
        parts.push(model.ple_layer(1, &mut part_state, &residual_row(token), &row(token), 1)?);
    }
    print_chunk_diff(model, "ple", &whole, &parts, model.cfg.hc_dim())?;

    let mut whole_state = model.new_state();
    let mut part_state = model.new_state();
    model.attn_full(3, &mut whole_state, &row(0), 1, 0)?;
    model.attn_full(3, &mut part_state, &row(0), 1, 0)?;
    let whole = model.attn_full(3, &mut whole_state, &x, 5, 1)?;
    let mut parts = Vec::new();
    for token in 0..5 {
        parts.push(model.attn_full(3, &mut part_state, &row(token), 1, 1 + token)?);
    }
    print_chunk_diff(model, "attention", &whole, &parts, hidden)?;

    // QSA layers (when the checkpoint has one): chunk parity here also exercises
    // mask construction over growing, possibly incomplete pooled blocks.
    if let Some(l) = (0..model.cfg.n_layers)
        .find(|&l| !model.cfg.is_recurrent(l) && model.cfg.compress_ratio(l) > 0)
    {
        let mut whole_state = model.new_state();
        let mut part_state = model.new_state();
        let whole = model.attn_full(l, &mut whole_state, &x, 5, 0)?;
        let mut parts = Vec::new();
        for token in 0..5 {
            parts.push(model.attn_full(l, &mut part_state, &row(token), 1, token)?);
        }
        print_chunk_diff(model, "qsa_attention", &whole, &parts, hidden)?;
    } else {
        eprintln!("qwen4gpu selftest qsa_attention: skipped (no QSA layer in this checkpoint)");
    }

    let whole = model.ffn(0, &x, 5, None, &mut Prof::new(false))?;
    let mut parts = Vec::new();
    for token in 0..5 {
        parts.push(model.ffn(0, &row(token), 1, None, &mut Prof::new(false))?);
    }
    print_chunk_diff(model, "moe", &whole, &parts, hidden)?;
    Ok(())
}

/// Real-checkpoint CPU/GPU comparison for prefill and a subsequent decode step.
pub fn selftest(gpu: Gpu, gguf: Gguf, opts: &LoadOptions) -> Result<()> {
    let tokens: Vec<u32> = match std::env::var("QWEN4_PROMPT_IDS") {
        Ok(v) => v
            .split(',')
            .filter_map(|s| s.trim().parse::<u32>().ok())
            .collect(),
        Err(_) => vec![1, 2, 3, 4, 5],
    };
    ensure!(!tokens.is_empty(), "empty selftest prompt");
    let test_cfg = Qwen4Config::from_gguf(&gguf)?;
    ensure!(
        test_cfg.n_layers > 3
            && test_cfg.is_recurrent(0)
            && test_cfg.is_ple(1)
            && !test_cfg.is_recurrent(3),
        "qwen4gpu selftest requires recurrent layer 0, PLE layer 1 and full-attention layer 3"
    );
    let decode = tokens.last().unwrap().wrapping_add(1);
    ensure!(
        tokens.len() + 1 <= opts.max_ctx,
        "selftest context is too small"
    );
    ensure!(
        tokens.len() + BAND_TOKENS <= opts.max_ctx,
        "selftest context is too small for the qwen4-cpu-ref band ({BAND_TOKENS} tokens)"
    );
    activation_selftest(&gpu)?;
    grouped_norm_selftest(&gpu)?;
    launch_boundary_selftest(&gpu)?;
    qsa_selftest(&gpu)?;
    f16_selftest(&gpu)?;
    let (want_prefill, want_decode, want_prefill_trace, want_decode_trace, band) = {
        let model = crate::qwen4::Model::new(&gguf)?;
        let mut state = crate::qwen4::State::new(model.config());
        let mut prefill_trace = crate::qwen4::Trace::default();
        let mut decode_trace = crate::qwen4::Trace::default();
        let prefill = model.forward_traced(&mut state, &tokens, &mut prefill_trace)?;
        let mut chunked_state = crate::qwen4::State::new(model.config());
        let mut chunked = Vec::new();
        for &token in &tokens {
            chunked = model.forward(&mut chunked_state, &[token])?;
        }
        compare_exact("cpu_chunked_prefill", &chunked, &prefill)?;
        let decode = model.forward_traced(&mut state, &[decode], &mut decode_trace)?;
        let band = reference_band_cpu(&model, &tokens)?;
        (
            prefill,
            decode,
            prefill_trace.entries().to_vec(),
            decode_trace.entries().to_vec(),
            band,
        )
    };

    let model = Model::load(gpu, gguf, opts)?;
    linear_chunk_selftest(&model)?;
    chunk_ops_selftest(&model)?;
    let mut state = model.new_state();
    let mut got_prefill_trace = GpuTrace::new();
    let got_prefill = model.forward_inner(&mut state, &tokens, Some(&mut got_prefill_trace))?;
    compare_trace("prefill", &got_prefill_trace, &want_prefill_trace)?;
    compare_logits("prefill", &got_prefill, &want_prefill)?;
    let mut chunked_state = model.new_state();
    let mut chunked_logits = Vec::new();
    for &token in &tokens {
        chunked_logits = model.forward(&mut chunked_state, &[token])?;
    }
    compare_exact("chunked_prefill", &chunked_logits, &got_prefill)?;
    let mut got_decode_trace = GpuTrace::new();
    let got_decode = model.forward_inner(&mut state, &[decode], Some(&mut got_decode_trace))?;
    compare_trace("decode", &got_decode_trace, &want_decode_trace)?;
    compare_logits("decode", &got_decode, &want_decode)?;

    // Independent sequences: the same tokens on two fresh states must give
    // bit-identical logits (no cross-sequence state sharing).
    let mut seq_a = model.new_state();
    let mut seq_b = model.new_state();
    let out_a = model.forward(&mut seq_a, &tokens)?;
    let out_b = model.forward(&mut seq_b, &tokens)?;
    compare_exact("independent_sequences", &out_a, &out_b)?;

    // Context limit: with the position forged to max_ctx - 1 (the caches stay
    // zero, so this checks bounds and the ensure, not numerics), one more token
    // is accepted and reaches exactly max_ctx; a further token must be rejected
    // by the context-length ensure, not by a kernel fault.
    let mut full = model.new_state();
    full.tokens = vec![tokens[0]; model.max_ctx() - 1];
    full.pos = model.max_ctx() - 1;
    model.forward(&mut full, &[tokens[0]])?;
    match model.forward(&mut full, &[tokens[0]]) {
        Err(err) => ensure!(
            err.to_string().contains("context length"),
            "context limit rejection returned an unexpected error: {err}"
        ),
        Ok(_) => anyhow::bail!("context limit: forward past max_ctx was accepted"),
    }
    eprintln!("qwen4gpu selftest context_limit: PASS");
    reference_band_gpu(&model, &band)?;
    eprintln!("qwen4gpu selftest band: PASS");
    eprintln!("qwen4gpu selftest: PASS");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{compact_expert_ids, full_expert_residency};

    #[test]
    fn expert_residency_requires_all_or_none() {
        assert!(!full_expert_residency(None, 256).unwrap());
        assert!(!full_expert_residency(Some(0), 256).unwrap());
        assert!(full_expert_residency(Some(256), 256).unwrap());
        assert!(full_expert_residency(Some(512), 256).unwrap());
        assert!(full_expert_residency(Some(128), 256).is_err());
    }

    #[test]
    fn expert_compaction_preserves_pair_order() {
        let (experts, ids) = compact_expert_ids(&[7, 3, 7, 9, 3], 16).unwrap();
        assert_eq!(experts, [7, 3, 9]);
        assert_eq!(ids, [0, 1, 0, 2, 1]);
    }
}
