//! End-to-end Olala CPU forward pass.
//!
//! One token is: L2-normalized embedding -> 36 blocks
//! (mixer -> geodesic -> MoE -> geodesic) -> output-head matvec. All arithmetic
//! is f32 with a single f32 accumulator per dot, matching the llama.cpp oracle.
//!
//! `OLALA_DUMP` (or `OLALA_DUMP_DIR`) enables oracle-compatible per-block dumps:
//! `block_XX_in.bin` and `final_hidden.bin`, each `int32[4] = (hidden, 2, 1, 1)`
//! followed by the f32 hidden of the first two tokens.
//!
//! Parity status: BF16 is strict-oracle-exact (logit cos >= 0.9998, argmax
//! [11, 0], 32/32 greedy tokens). Q8_0-safe2 drifts on the exact-dequant path
//! because ggml quantizes activations into 8-bit blocks before the dot.
//! Batched prefill quantizes activations per tensor for Q8_0/Q6_K (and Q5_K
//! through the batched paths only), which moves each projection closer to
//! ggml's arithmetic; it is a deliberate approximation, not a parity gate.

use crate::{
    olala::{
        OlalaConfig, geodesic::geodesic, mamba::mamba_forward, mamba::mamba_forward_batch,
        moe::moe_forward, moe::moe_forward_batch, state::OlalaState, tpa::tpa_forward,
        tpa::tpa_forward_batch, util,
    },
    quant::{self, GgmlType},
};
use anyhow::{Result, ensure};
use lm_loader::{Gguf, TensorInfo};
use rayon::prelude::*;
use std::{
    fs::{File, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

/// The pinned GGUFs and their model-specific oracle files. The q8_0-safe2 and
/// bf16 greedy chains agree for the first 17 tokens and then diverge, so each
/// variant must be compared against its own reference.
pub const PINNED_Q8: &str = "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-q8_0-safe2.gguf";
pub const PINNED_BF16: &str = "/mnt/models/olala-v1-mini/Olala-v1.0-mini-7A1B-bf16.gguf";
pub const REF_LOGITS_Q8: &str = "/tmp/opencode/olala-ref-logits-q8.bin";
pub const REF_LOGITS_BF16: &str = "/tmp/opencode/olala-ref-logits-bf16.bin";
pub const GREEDY_Q8: &str = "/tmp/opencode/olala-greedy-prefill-ids.txt";
pub const GREEDY_BF16: &str = "/tmp/opencode/olala-greedy-bf16-ids.txt";

/// Olala model bound to a memory-mapped GGUF.
pub struct Model<'a> {
    gguf: &'a Gguf,
    cfg: OlalaConfig,
    dump_dir: Option<PathBuf>,
}

impl<'a> Model<'a> {
    /// Load config from the GGUF and pick up the optional dump directory.
    pub fn new(gguf: &'a Gguf) -> Result<Self> {
        let cfg = OlalaConfig::from_gguf(gguf)?;
        Ok(Self::from_cfg(gguf, cfg))
    }

    /// Construct from an already parsed config (used by tests/tooling).
    pub fn from_cfg(gguf: &'a Gguf, cfg: OlalaConfig) -> Self {
        let dump_dir = std::env::var_os("OLALA_DUMP")
            .or_else(|| std::env::var_os("OLALA_DUMP_DIR"))
            .map(PathBuf::from);
        Self {
            gguf,
            cfg,
            dump_dir,
        }
    }

    pub fn config(&self) -> &OlalaConfig {
        &self.cfg
    }

    /// Run one token and return the (unnormalized, unpadded) logits.
    pub fn forward(&self, state: &mut OlalaState, token: u32) -> Result<Vec<f32>> {
        self.forward_dump(state, token, self.dump_dir.as_deref())
    }

    /// Embedding: llama.cpp's ggml_l2_norm, with NO sqrt(n) and no final norm.
    fn embed_norm(&self, token: u32) -> Result<Vec<f32>> {
        let emb = util::dequant_row(self.gguf, "token_embd.weight", token as usize)?;
        let sum_sq: f32 = emb.iter().map(|&v| v * v).sum();
        let norm = sum_sq.sqrt().max(1e-12);
        Ok(emb.iter().map(|&v| v / norm).collect())
    }

    /// One token through the trunk: mixer, MoE and the residual block chain.
    /// Returns the final hidden state; the vocabulary projection is the
    /// caller's.
    fn step_inner(
        &self,
        state: &mut OlalaState,
        token: u32,
        dump_dir: Option<&Path>,
    ) -> Result<Vec<f32>> {
        ensure!(
            (token as usize) < self.cfg.vocab,
            "olala: token {token} >= vocab {}",
            self.cfg.vocab
        );
        if state.pos == 0 {
            state.reset(&self.cfg);
        }
        let pos = state.pos;
        let cfg = &self.cfg;
        let g = self.gguf;
        let all_dumps = std::env::var_os("OLALA_DUMP_ALL").is_some();

        let mut x = self.embed_norm(token)?;

        let mut m_slot = 0usize;
        let mut v_slot = 0usize;
        for (layer, &is_v) in cfg.layer_types.iter().enumerate() {
            self.dump_hidden(dump_dir, pos, &format!("block_{layer:02}_in.bin"), &x)?;

            let mixer = if is_v {
                let out = tpa_forward(g, layer, &x, pos, &mut state.v[v_slot], cfg)?;
                v_slot += 1;
                out
            } else {
                let out = mamba_forward(g, layer, &x, &mut state.m[m_slot], cfg)?;
                m_slot += 1;
                out
            };
            if all_dumps {
                self.dump_hidden(
                    dump_dir,
                    pos,
                    &format!("q8d_mixer_out_{layer:02}.bin"),
                    &mixer,
                )?;
            }

            let p = format!("blk.{layer}.");
            let mix_scale = scalar(g, &format!("{p}geo_mixer_scale"))?;
            let mix_bias = scalar(g, &format!("{p}geo_mixer_bias"))?;
            let cur = geodesic(&x, &mixer, mix_scale, mix_bias, layer);
            if all_dumps {
                self.dump_hidden(
                    dump_dir,
                    pos,
                    &format!("q8d_geo_mix_out_{layer:02}.bin"),
                    &cur,
                )?;
            }

            if let Some(dir) = dump_dir {
                let sel = topk_ids(g, layer, &cur, cfg)?;
                self.dump_f32(
                    dir,
                    pos,
                    &format!("moe_topk_blk{layer:02}.bin"),
                    &sel,
                    cfg.moe_topk,
                )?;
            }
            let mlp = moe_forward(g, layer, &cur, cfg)?;
            if all_dumps {
                self.dump_hidden(dump_dir, pos, &format!("q8d_mlp_out_{layer:02}.bin"), &mlp)?;
            }
            let mlp_scale = scalar(g, &format!("{p}geo_mlp_scale"))?;
            let mlp_bias = scalar(g, &format!("{p}geo_mlp_bias"))?;
            x = geodesic(&cur, &mlp, mlp_scale, mlp_bias, layer);
            if all_dumps {
                self.dump_hidden(dump_dir, pos, &format!("q8d_l_out_{layer:02}.bin"), &x)?;
            }
        }
        debug_assert_eq!(m_slot, state.m.len());
        debug_assert_eq!(v_slot, state.v.len());

        self.dump_hidden(dump_dir, pos, "final_hidden.bin", &x)?;
        state.pos = pos + 1;
        state.tokens.push(token);
        Ok(x)
    }

    /// Like [`Model::forward`], but with an explicit dump directory. The oracle
    /// dumps hold the first two tokens of a sequence; later tokens are ignored.
    pub fn forward_dump(
        &self,
        state: &mut OlalaState,
        token: u32,
        dump_dir: Option<&Path>,
    ) -> Result<Vec<f32>> {
        let x = self.step_inner(state, token, dump_dir)?;
        self.output_head(&x)
    }

    /// One token through the trunk without the vocabulary projection. Prefill
    /// only reads the last token's logits, and the head is as expensive as the
    /// rest of the token.
    pub fn forward_hidden(&self, state: &mut OlalaState, token: u32) -> Result<()> {
        self.step_inner(state, token, None).map(|_| ())
    }

    /// Prefill a chunk: the stateful mixers keep their per-token recurrence, but
    /// their projections and each layer's MoE FFN are dispatched once for the
    /// whole chunk. Every per-token operation is identical to
    /// [`Model::forward_hidden`].
    pub fn forward_chunk_hidden(&self, state: &mut OlalaState, tokens: &[u32]) -> Result<()> {
        if tokens.len() <= 1 {
            for &t in tokens {
                self.forward_hidden(state, t)?;
            }
            return Ok(());
        }
        for &t in tokens {
            ensure!(
                (t as usize) < self.cfg.vocab,
                "olala: token {t} >= vocab {}",
                self.cfg.vocab
            );
        }
        if state.pos == 0 {
            state.reset(&self.cfg);
        }
        let pos0 = state.pos;
        let n = tokens.len();
        let cfg = &self.cfg;
        let g = self.gguf;
        let mut xs = tokens
            .iter()
            .map(|&t| self.embed_norm(t))
            .collect::<Result<Vec<_>>>()?;

        let mut m_slot = 0usize;
        let mut v_slot = 0usize;
        for (layer, &is_v) in cfg.layer_types.iter().enumerate() {
            let p = format!("blk.{layer}.");
            let mix_scale = scalar(g, &format!("{p}geo_mixer_scale"))?;
            let mix_bias = scalar(g, &format!("{p}geo_mixer_bias"))?;
            let mixers = {
                let xrefs: Vec<&[f32]> = xs.iter().map(Vec::as_slice).collect();
                if is_v {
                    tpa_forward_batch(g, layer, &xrefs, pos0, &mut state.v[v_slot], cfg)?
                } else {
                    mamba_forward_batch(g, layer, &xrefs, &mut state.m[m_slot], cfg)?
                }
            };
            if is_v {
                v_slot += 1;
            } else {
                m_slot += 1;
            }
            let curs: Vec<Vec<f32>> = xs
                .par_iter()
                .zip(&mixers)
                .map(|(x, mixer)| geodesic(x, mixer, mix_scale, mix_bias, layer))
                .collect();

            let mlp_scale = scalar(g, &format!("{p}geo_mlp_scale"))?;
            let mlp_bias = scalar(g, &format!("{p}geo_mlp_bias"))?;
            let cur_refs: Vec<&[f32]> = curs.iter().map(Vec::as_slice).collect();
            let mlps = moe_forward_batch(g, layer, &cur_refs, cfg)?;
            xs.par_iter_mut()
                .zip(&curs)
                .zip(&mlps)
                .for_each(|((x, cur), mlp)| *x = geodesic(cur, mlp, mlp_scale, mlp_bias, layer));
        }
        debug_assert_eq!(m_slot, state.m.len());
        debug_assert_eq!(v_slot, state.v.len());
        state.pos = pos0 + n;
        state.tokens.extend_from_slice(tokens);
        Ok(())
    }

    /// Prefill a prompt and return the last token's logits.
    pub fn forward_prompt(&self, state: &mut OlalaState, tokens: &[u32]) -> Result<Vec<f32>> {
        let Some((&last, rest)) = tokens.split_last() else {
            anyhow::bail!("olala: empty prompt");
        };
        self.forward_chunk_hidden(state, rest)?;
        self.forward(state, last)
    }

    /// `output.weight @ x`, with one reusable dequant buffer. Numerically
    /// identical to `util::matvec2`, without 151936 temporary allocations/token.
    fn output_head(&self, x: &[f32]) -> Result<Vec<f32>> {
        let t = self.gguf.tensor("output.weight")?;
        matvec2_reuse(t, self.gguf.bytes(t), x)
    }

    fn dump_hidden(
        &self,
        dir: Option<&Path>,
        pos: usize,
        name: &str,
        hidden: &[f32],
    ) -> Result<()> {
        let Some(dir) = dir else { return Ok(()) };
        if pos > 1 {
            return Ok(());
        }
        self.dump_f32(dir, pos, name, hidden, self.cfg.hidden)
    }

    fn dump_f32(&self, dir: &Path, pos: usize, name: &str, vals: &[f32], n0: usize) -> Result<()> {
        if pos > 1 {
            return Ok(());
        }
        std::fs::create_dir_all(dir)?;
        let path = dir.join(name);
        let mut f = if pos == 0 {
            let mut f = File::create(&path)?;
            let dims = [n0 as i32, 2i32, 1i32, 1i32];
            f.write_all(bytemuck::cast_slice(&dims))?;
            f
        } else {
            OpenOptions::new().append(true).open(&path)?
        };
        f.write_all(bytemuck::cast_slice(vals))?;
        Ok(())
    }
}

/// Selected expert ids for this layer/token, in oracle dump format. Used for
/// diagnostics only: the production router lives in `olala::moe`.
fn topk_ids(g: &Gguf, layer: usize, x: &[f32], cfg: &OlalaConfig) -> Result<Vec<f32>> {
    let logits = util::matvec2(g, &format!("blk.{layer}.ffn_gate_inp.weight"), x)?;
    let bias = util::f32_vec(g, &format!("blk.{layer}.exp_probs_b"))?;
    let scores: Vec<f32> = logits
        .iter()
        .zip(&bias)
        .map(|(&l, &b)| 1.0 / (1.0 + (-l).exp()) + b)
        .collect();
    let mut used = vec![false; scores.len()];
    let mut out = Vec::with_capacity(cfg.moe_topk);
    for _ in 0..cfg.moe_topk {
        let mut best = None;
        let mut best_score = f32::NEG_INFINITY;
        for (e, &s) in scores.iter().enumerate() {
            if !used[e] && s > best_score {
                best = Some(e);
                best_score = s;
            }
        }
        let e = best.unwrap_or(0);
        used[e] = true;
        out.push(e as f32);
    }
    Ok(out)
}

fn scalar(g: &Gguf, name: &str) -> Result<f32> {
    let v = util::f32_vec(g, name)?;
    ensure!(!v.is_empty(), "olala: {name} has no values");
    Ok(v[0])
}

fn matvec2_reuse(t: &TensorInfo, raw: &[u8], x: &[f32]) -> Result<Vec<f32>> {
    ensure!(t.dims.len() == 2, "olala: output.weight dims {:?}", t.dims);
    let (cols, rows) = (t.dims[0] as usize, t.dims[1] as usize);
    ensure!(
        cols == x.len(),
        "olala: output.weight cols {cols} vs {}",
        x.len()
    );
    let (be, _) = t.ty.block();
    ensure!(cols % be == 0, "olala: output.weight row width {cols}");
    let rb = t.ty.row_bytes(cols).expect("olala: row_bytes");
    ensure!(raw.len() >= rows * rb, "olala: output.weight truncated");
    if util::fused_enabled() && util::fused_supported(t.ty) {
        return Ok((0..rows)
            .into_par_iter()
            .with_min_len(crate::olala::util::rayon_min_len())
            .map(|r| util::dot_row(t.ty, &raw[r * rb..(r + 1) * rb], x))
            .collect());
    }
    // 151936 output rows per token: parallelize with one reusable scratch row per
    // worker. Per-row dequant and single-accumulator dot order are unchanged.
    Ok((0..rows)
        .into_par_iter()
        .map_init(
            || vec![0.0f32; cols],
            |w, r| {
                quant::dequant(t.ty, &raw[r * rb..(r + 1) * rb], w);
                let mut acc = 0.0f32;
                for (&a, &b) in w.iter().zip(x) {
                    acc += a * b;
                }
                acc
            },
        )
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn cfg(n_layers: usize) -> OlalaConfig {
        OlalaConfig {
            n_layers,
            hidden: 8,
            vocab: 16,
            layer_types: (0..n_layers).map(|i| i % 4 == 3).collect(),
            ssm_inner: 8,
            ssm_state: 4,
            ssm_dtrank: 2,
            ssm_headdim: 2,
            ssm_mimo_r: 2,
            ssm_n_ang: 1,
            ..Default::default()
        }
    }

    /// Read an oracle binary: `int32 n, int32 v, f32[n*v]` or
    /// `int32[4] dims, f32[...]`.
    fn read_dump(path: &Path, want: Option<[i32; 4]>) -> Option<(Vec<i32>, Vec<f32>)> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() < 16 {
            return None;
        }
        let mut head = Vec::new();
        for i in 0..4 {
            head.push(i32::from_le_bytes(
                bytes[4 * i..4 * i + 4].try_into().unwrap(),
            ));
        }
        if let Some(want) = want {
            if head.as_slice() != want {
                eprintln!("skipping {}: header {head:?} != {want:?}", path.display());
                return None;
            }
        }
        let vals = bytes[16..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Some((head, vals))
    }

    /// Logit binary: `int32 n_tokens, int32 n_vocab, f32[n*v]`.
    fn read_logits(path: &Path) -> Option<(usize, usize, Vec<f32>)> {
        let bytes = std::fs::read(path).ok()?;
        if bytes.len() < 8 {
            return None;
        }
        let n = i32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let v = i32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let vals = bytes[8..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        Some((n, v, vals))
    }

    fn cosine(a: &[f32], b: &[f32]) -> f64 {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, &y) in a.iter().zip(b) {
            dot += x as f64 * y as f64;
            na += x as f64 * x as f64;
            nb += y as f64 * y as f64;
        }
        dot / (na.sqrt() * nb.sqrt())
    }

    fn argmax(v: &[f32]) -> usize {
        v.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i)
            .unwrap_or(0)
    }

    #[test]
    fn layer_slot_covers_every_block_of_the_pinned_pattern() {
        // MMMM V MMMM V ... : 29 M + 7 V, V at 4,9,...,34.
        let types: Vec<bool> = (0..36).map(|i| i >= 4 && (i - 4) % 5 == 0).collect();
        let cfg = OlalaConfig {
            n_layers: 36,
            layer_types: types.clone(),
            ssm_inner: 8,
            ssm_dtrank: 2,
            ssm_state: 4,
            ssm_headdim: 2,
            ssm_mimo_r: 2,
            ssm_n_ang: 1,
            ..Default::default()
        };
        let st = OlalaState::new(&cfg);
        assert_eq!(st.m.len(), 29);
        assert_eq!(st.v.len(), 7);
        for (i, &is_v) in types.iter().enumerate() {
            let (got_v, slot) = OlalaState::layer_slot(&cfg, i).unwrap();
            assert_eq!(got_v, is_v, "layer {i}");
            if is_v {
                assert!(slot < st.v.len());
            } else {
                assert!(slot < st.m.len());
            }
        }
    }

    #[test]
    fn model_state_mapping_without_a_model_file() {
        // `Model::new` needs a GGUF, but the forward's layer-to-state mapping
        // is pure config data and can be checked independently.
        let cfg = cfg(8);
        let st = OlalaState::new(&cfg);
        assert_eq!(st.m.len(), 6);
        assert_eq!(st.v.len(), 2);
        assert_eq!(OlalaState::layer_slot(&cfg, 3), Some((true, 0)));
        assert_eq!(OlalaState::layer_slot(&cfg, 7), Some((true, 1)));
        assert_eq!(OlalaState::layer_slot(&cfg, 8), None);
    }

    fn check_logits(model_path: &str, ref_path: &str, strict: bool) -> bool {
        let variants = [(model_path, ref_path)];
        let mut checked = false;
        for (model_path, ref_path) in variants {
            let path = Path::new(model_path);
            let r = Path::new(ref_path);
            if !path.exists() || !r.exists() {
                eprintln!("skipping: {model_path} or {ref_path} not installed");
                continue;
            }
            let Some((n, v, want)) = read_logits(r) else {
                eprintln!("skipping malformed reference {ref_path}");
                continue;
            };
            let g = Gguf::open(path).unwrap();
            let model = Model::new(&g).unwrap();
            assert_eq!((n, v), (2, model.config().vocab), "{ref_path} header");
            assert_eq!(want.len(), n * v);
            let mut st = OlalaState::new(model.config());
            let mut ours = Vec::new();
            for &t in &[9707u32, 1879] {
                ours.push(model.forward(&mut st, t).unwrap());
            }
            assert_eq!(st.pos, 2);
            assert_eq!(st.tokens, vec![9707, 1879]);
            if let Ok(path) = std::env::var("OLALA_LOGITS_OUT") {
                let mut bytes =
                    Vec::with_capacity(8 + 4 * ours.iter().map(Vec::len).sum::<usize>());
                bytes.extend_from_slice(&(ours.len() as i32).to_le_bytes());
                bytes.extend_from_slice(&(v as i32).to_le_bytes());
                for row in &ours {
                    for &v in row {
                        bytes.extend_from_slice(&v.to_le_bytes());
                    }
                }
                std::fs::write(path, bytes).unwrap();
            }
            let mut bad = Vec::new();
            for t in 0..n {
                let a = &want[t * v..(t + 1) * v];
                let b = &ours[t];
                let cos = cosine(a, b);
                println!(
                    "{ref_path} token {t}: cos {cos:.7} argmax {} / {}",
                    argmax(a),
                    argmax(b)
                );
                if strict {
                    if cos < 0.999 {
                        bad.push(format!("{ref_path} token {t} cos {cos} < 0.999"));
                    }
                    if argmax(a) != argmax(b) {
                        bad.push(format!("{ref_path} token {t} argmax mismatch"));
                    }
                    if argmax(b) != if t == 0 { 11 } else { 0 } {
                        bad.push(format!(
                            "{ref_path} token {t} unexpected argmax {}",
                            argmax(b)
                        ));
                    }
                } else {
                    // Diagnostic only: exact-dequant q8_0 dots drift.
                    eprintln!(
                        "known q8 divergence at token {t}: cos {cos:.7} argmax {} / {}",
                        argmax(a),
                        argmax(b)
                    );
                }
            }
            assert!(bad.is_empty(), "{}", bad.join("; "));
            checked = true;
        }
        checked
    }

    #[test]
    fn pinned_bf16_logits_match_reference() {
        // Skip cleanly on hosts without the pinned GGUF/oracle files (e.g. CI).
        if !check_logits(PINNED_BF16, REF_LOGITS_BF16, true) {
            eprintln!("skipping: bf16 GGUF or logits reference not installed");
        }
    }

    /// Diagnostic, not a parity gate: see module docs for the q8_0 drift investigation.
    #[test]
    fn pinned_q8_logits_known_divergence() {
        if !check_logits(PINNED_Q8, REF_LOGITS_Q8, false) {
            eprintln!("skipping: q8 GGUF or logits reference not installed");
        }
    }

    fn check_hidden(model_path: &str, dump_ref: &str, tag: &str, strict: bool) -> bool {
        let path = Path::new(model_path);
        let dump_ref = Path::new(dump_ref);
        if !path.exists() || !dump_ref.exists() {
            eprintln!("skipping: olala GGUF or oracle block dumps not installed");
            return false;
        }
        let dir = PathBuf::from(format!(
            "/tmp/opencode/olala-dump-ours-{}-{}",
            tag,
            std::process::id()
        ));
        let g = Gguf::open(path).unwrap();
        let model = Model::new(&g).unwrap();
        let mut st = OlalaState::new(model.config());
        for &t in &[9707u32, 1879] {
            model.forward_dump(&mut st, t, Some(&dir)).unwrap();
        }
        let hidden = model.config().hidden;
        let mut worst = (1.0f64, 0usize, 0usize);
        for layer in 0..model.config().n_layers {
            let name = format!("block_{layer:02}_in.bin");
            let Some((_, want)) = read_dump(&dump_ref.join(&name), Some([hidden as i32, 2, 1, 1]))
            else {
                continue;
            };
            let Some((_, got)) = read_dump(&dir.join(&name), Some([hidden as i32, 2, 1, 1])) else {
                panic!("missing our dump {}", dir.join(&name).display());
            };
            assert_eq!(want.len(), 2 * hidden);
            assert_eq!(got.len(), 2 * hidden);
            for t in 0..2 {
                let cos = cosine(
                    &want[t * hidden..(t + 1) * hidden],
                    &got[t * hidden..(t + 1) * hidden],
                );
                if cos < worst.0 {
                    worst = (cos, layer, t);
                }
                println!("{tag} block {layer:02} token {t}: cos {cos:.7}");
            }
        }
        eprintln!(
            "{tag} worst block hidden cos {:.7} at block {} token {}",
            worst.0, worst.1, worst.2
        );
        if strict {
            assert!(worst.0 >= 0.997, "{tag} block hidden cos {worst:?} < 0.997");
        } else {
            eprintln!("known q8 hidden divergence: worst cos {:.7}", worst.0);
        }
        true
    }

    /// `/tmp/opencode/olala-dump-ref` was captured from the bf16 GGUF; the q8
    /// reference was regenerated with `OLALA_DUMP_DIR` on the q8_0-safe2 GGUF.
    const DUMP_REF_BF16: &str = "/tmp/opencode/olala-dump-ref";
    const DUMP_REF_Q8: &str = "/tmp/opencode/olala-dump-q8ref";

    #[test]
    fn pinned_bf16_block_hidden_match_oracle_dump() {
        if !check_hidden(PINNED_BF16, DUMP_REF_BF16, "bf16", true) {
            eprintln!("skipping: bf16 GGUF or oracle block dumps not installed");
        }
    }

    /// Diagnostic, not a parity gate: see module docs for the q8_0 drift investigation.
    #[test]
    fn pinned_q8_block_hidden_known_divergence() {
        if !check_hidden(PINNED_Q8, DUMP_REF_Q8, "q8", false) {
            eprintln!("skipping: q8 GGUF or oracle block dumps not installed");
        }
    }

    #[test]
    fn batched_prefill_matches_per_token_prefill() {
        let path = Path::new(PINNED_BF16);
        if !path.exists() {
            eprintln!("skipping: bf16 GGUF not installed");
            return;
        }
        let g = Gguf::open(path).unwrap();
        let model = Model::new(&g).unwrap();
        // Enough tokens to pass the MoE batch threshold.
        let tokens: Vec<u32> = vec![9707, 1879, 612, 345, 88, 1234, 55, 9012];
        let mut per_token = OlalaState::new(model.config());
        let mut batched = OlalaState::new(model.config());
        for &t in &tokens {
            model.step_inner(&mut per_token, t, None).unwrap();
        }
        model.forward_chunk_hidden(&mut batched, &tokens).unwrap();
        assert_eq!(per_token.pos, batched.pos);
        assert_eq!(per_token.tokens, batched.tokens);
        assert_eq!(per_token.v.len(), batched.v.len());
        for (a, b) in per_token.v.iter().zip(&batched.v) {
            assert_eq!(a.shift, b.shift);
            assert_eq!(a.keys, b.keys);
            assert_eq!(a.vals, b.vals);
        }
        // The Mamba state is private; an identical next-token logits row after
        // the chunk exercises it end to end.
        let a = model.forward(&mut per_token, 42).unwrap();
        let b = model.forward(&mut batched, 42).unwrap();
        for (i, (&x, &y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x.to_bits(), y.to_bits(), "logit {i}");
        }
    }

    /// Slow state-carry check; run with `OLALA_GREEDY_TEST=1 cargo test`.
    #[test]
    fn pinned_greedy_chains_match_repeated_prefill_oracles() {
        if std::env::var_os("OLALA_GREEDY_TEST").is_none() {
            eprintln!("skipping slow greedy chain (set OLALA_GREEDY_TEST=1)");
            return;
        }
        let variants = [(PINNED_Q8, GREEDY_Q8), (PINNED_BF16, GREEDY_BF16)];
        let mut checked = false;
        for (model_path, golden_path) in variants {
            let path = Path::new(model_path);
            let golden = Path::new(golden_path);
            if !path.exists() || !golden.exists() {
                eprintln!("skipping: {model_path} or {golden_path} not installed");
                continue;
            }
            let want: Vec<u32> = std::fs::read_to_string(golden)
                .unwrap()
                .split_whitespace()
                .map(|s| s.parse().unwrap())
                .collect();
            let g = Gguf::open(path).unwrap();
            let model = Model::new(&g).unwrap();
            let mut st = OlalaState::new(model.config());
            let mut logits = Vec::new();
            for &t in &[9707u32, 1879] {
                logits = model.forward(&mut st, t).unwrap();
            }
            for (i, &expect) in want.iter().enumerate() {
                let next = argmax(&logits) as u32;
                assert_eq!(
                    next, expect,
                    "{model_path}: first divergent token at step {i}: {next} != {expect}"
                );
                if i + 1 < want.len() {
                    logits = model.forward(&mut st, next).unwrap();
                }
            }
            checked = true;
        }
        assert!(checked, "skipping: no olala GGUF/greedy oracles installed");
    }

    /// KL harness: dump one next-token logits row per prompt position by
    /// re-prefilling every prefix, so each step goes through the same batched
    /// path as the benchmark. `OLALA_LOGITS_MODEL` and `OLALA_LOGITS_PROMPT`
    /// (comma-separated ids) select the input, `OLALA_LOGITS_DIR` the output;
    /// `step_NNN.bin` is `u32 n_vocab` followed by the f32 logits. Run with
    /// `cargo test --release --no-default-features dump_step_logits -- --ignored`.
    #[test]
    #[ignore]
    fn dump_step_logits() {
        let (Ok(model_path), Ok(dir), Ok(ids)) = (
            std::env::var("OLALA_LOGITS_MODEL"),
            std::env::var("OLALA_LOGITS_DIR"),
            std::env::var("OLALA_LOGITS_PROMPT"),
        ) else {
            eprintln!("skipping: set OLALA_LOGITS_MODEL/DIR/PROMPT");
            return;
        };
        let prompt: Vec<u32> = ids
            .split(',')
            .filter_map(|s| s.trim().parse().ok())
            .collect();
        if prompt.is_empty() {
            return;
        }
        let g = Gguf::open(&model_path).unwrap();
        let model = Model::new(&g).unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        for l in 1..=prompt.len() {
            let mut st = OlalaState::new(model.config());
            let logits = model.forward_prompt(&mut st, &prompt[..l]).unwrap();
            let mut bytes = Vec::with_capacity(4 + 4 * logits.len());
            bytes.extend_from_slice(&(logits.len() as u32).to_le_bytes());
            for v in logits {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(format!("{dir}/step_{:03}.bin", l - 1), bytes).unwrap();
        }
    }
}
