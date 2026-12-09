//! PHOTON hierarchical autoregressive language model runtime built on `photon-lm`.
//!
//! Loads either a `.photon` (`PHOTONB1` binary) / `.json` weight bundle or a GGUF with
//! `general.architecture == "photon"`, places encoder/decoder levels on the selected GPU
//! backend while keeping large token embeddings and `lm_head` on CPU (`flex`), and runs
//! streaming generation with `burn-vllm`'s sampler across all three PHOTON schedules
//! (`hierarchical`, `hierarchical-append`, `recursive`).

use crate::{generate as chat, sampler, tokenizer::Tokenizer};
use anyhow::{Context, Result, bail, ensure};
use lm_loader::Gguf;
use photon_lm::{
    Photon,
    bundle::{BUNDLE_MAGIC, PhotonBundle},
    burn_tensor::{DType, Device, FloatDType, Int, Tensor, TensorData},
    encoder::EncoderCache,
    generate::GenerationMode,
};
use std::{
    fs::File,
    io::{Read, Write},
    path::Path,
    time::Instant,
};

/// Options passed from the CLI to run a PHOTON model.
pub struct RunOptions<'a> {
    pub backend: Option<&'a str>,
    pub prompts: &'a [String],
    pub raw: bool,
    pub no_think: bool,
    pub tokenizer: Option<&'a Path>,
    pub mode: GenerationMode,
    pub dtype: FloatDType,
    pub max_new: usize,
    pub sampling: sampler::Params,
}

/// Generation knobs for one PHOTON turn.
pub struct GenerateParams {
    pub max_new: usize,
    pub mode: GenerationMode,
    pub sampling: sampler::Params,
    pub stop: Vec<u32>,
}

/// Timing and length summary for one PHOTON generation turn.
pub struct Outcome {
    pub prompt_len: usize,
    pub padded_len: usize,
    pub generated: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
}

/// Returns `true` when `path` is a PHOTON bundle (`.photon`, `.json`, or starts with `PHOTONB1`).
pub fn is_bundle_path(path: &Path) -> bool {
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        if ext.eq_ignore_ascii_case("photon") || ext.eq_ignore_ascii_case("json") {
            return true;
        }
    }
    let Ok(mut file) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic).is_ok() && &magic == BUNDLE_MAGIC
}

/// Parse a CLI schedule name into a [`GenerationMode`].
pub fn parse_mode(name: &str) -> Result<GenerationMode> {
    match name {
        "hierarchical" | "hier" => Ok(GenerationMode::Hierarchical),
        "hierarchical-append" | "hier-append" => Ok(GenerationMode::HierarchicalAppend),
        "recursive" | "rec" => Ok(GenerationMode::Recursive),
        other => bail!(
            "unknown --photon-mode {other:?} (expected hierarchical, hierarchical-append, or recursive)"
        ),
    }
}

fn mode_name(mode: GenerationMode) -> &'static str {
    match mode {
        GenerationMode::Hierarchical => "hierarchical",
        GenerationMode::HierarchicalAppend => "hierarchical-append",
        GenerationMode::Recursive => "recursive",
    }
}

/// Parse a CLI floating-point dtype name (`f32`, `bf16`, `f16`).
pub fn parse_dtype(name: &str) -> Result<FloatDType> {
    match name {
        "f32" | "fp32" => Ok(FloatDType::F32),
        "bf16" | "bfloat16" => Ok(FloatDType::BF16),
        "f16" | "fp16" => Ok(FloatDType::F16),
        other => bail!("unknown --photon-dtype {other:?} (expected f32, bf16, or f16)"),
    }
}

fn dtype_name(dtype: FloatDType) -> &'static str {
    match dtype {
        FloatDType::F32 => "f32",
        FloatDType::BF16 => "bf16",
        FloatDType::F16 => "f16",
        _ => "other",
    }
}

/// Resolve `--backend` to a `photon-lm` compute [`Device`] and whether to split
/// embeddings / `lm_head` onto CPU (`flex`) while placing `level.*` on GPU.
pub fn resolve_device(backend: Option<&str>) -> Result<(Device, bool)> {
    match backend {
        Some("flex") => Ok((Device::flex(), false)),
        #[cfg(feature = "cuda")]
        Some("cuda") | None => Ok((Device::cuda(0), true)),
        #[cfg(feature = "wgpu")]
        Some("wgpu") => Ok((Device::wgpu(Default::default()), true)),
        #[cfg(all(feature = "wgpu", not(feature = "cuda")))]
        None => Ok((Device::wgpu(Default::default()), true)),
        #[cfg(feature = "cpu")]
        Some("cpu") => Ok((Device::cpu(), false)),
        #[cfg(all(feature = "cpu", not(any(feature = "cuda", feature = "wgpu"))))]
        None => Ok((Device::cpu(), false)),
        #[cfg(not(feature = "cpu"))]
        Some("cpu") => Ok((Device::flex(), false)),
        #[cfg(not(any(feature = "cuda", feature = "wgpu", feature = "cpu")))]
        None => Ok((Device::flex(), false)),
        Some(other) => bail!("backend {other} not available in this build"),
    }
}

/// Read a `.photon` binary bundle or `.json` bundle using `mmap` so the raw file
/// does not stay resident as an anonymous heap allocation during deserialization.
pub fn load_bundle(path: &Path) -> Result<PhotonBundle> {
    let file = File::open(path).with_context(|| format!("opening {}", path.display()))?;
    // SAFETY: the bundle file is read-only for the duration of this mapping and
    // dropped before returning.
    let bytes = unsafe { memmap2::Mmap::map(&file) }
        .with_context(|| format!("mapping {}", path.display()))?;
    let bundle = if bytes.starts_with(BUNDLE_MAGIC) {
        PhotonBundle::from_bytes(&bytes)
            .with_context(|| format!("parsing binary PHOTON bundle {}", path.display()))?
    } else {
        serde_json::from_slice(&bytes)
            .with_context(|| format!("parsing JSON PHOTON bundle {}", path.display()))?
    };
    drop(bytes);
    drop(file);
    Ok(bundle)
}

/// Build a [`Photon`] model from a bundle, splitting embeddings / `lm_head` onto
/// CPU (`flex`) when `split_embed_to_cpu` is enabled for a GPU compute device.
pub fn load_placed(
    bundle: PhotonBundle,
    compute_device: &Device,
    split_embed_to_cpu: bool,
    dtype: FloatDType,
) -> Result<Photon> {
    let model = if split_embed_to_cpu {
        Photon::from_bundle_placed_dtype(
            bundle,
            &|name| {
                if name.starts_with("level.") {
                    compute_device.clone()
                } else {
                    Device::flex()
                }
            },
            dtype,
        )
    } else {
        Photon::from_bundle_placed_dtype(bundle, &|_| compute_device.clone(), dtype)
    };
    model.context("loading PHOTON weights")
}

/// Load a [`Photon`] model from a `.photon` or `.json` bundle file.
pub fn load_from_bundle(path: &Path, backend: Option<&str>, dtype: FloatDType) -> Result<Photon> {
    let (compute, split) = resolve_device(backend)?;
    let bundle = load_bundle(path)?;
    load_placed(bundle, &compute, split, dtype)
}

/// Load a [`Photon`] model from a `general.architecture == "photon"` GGUF.
pub fn load_from_gguf(gguf: &Gguf, backend: Option<&str>, dtype: FloatDType) -> Result<Photon> {
    let (compute, split) = resolve_device(backend)?;
    let converted = photon_convert::convert_gguf(gguf).context("converting PHOTON GGUF")?;
    load_placed(converted.bundle, &compute, split, dtype)
}

/// Run a PHOTON model from a `.photon` or `.json` bundle file.
pub fn run_bundle(path: &Path, opts: &RunOptions<'_>) -> Result<()> {
    let model = load_from_bundle(path, opts.backend, opts.dtype)?;
    let tok = opts
        .tokenizer
        .map(Tokenizer::from_hf_json)
        .transpose()
        .context("loading --tokenizer")?;
    run_loaded(&model, tok.as_ref(), opts)
}

/// Run a PHOTON model from an already-opened `photon` GGUF file.
pub fn run_gguf(gguf: &Gguf, opts: &RunOptions<'_>) -> Result<()> {
    let tok = match opts.tokenizer {
        Some(path) => Some(Tokenizer::from_hf_json(path).context("loading --tokenizer")?),
        None => Tokenizer::from_gguf(gguf).ok(),
    };
    let model = load_from_gguf(gguf, opts.backend, opts.dtype)?;
    run_loaded(&model, tok.as_ref(), opts)
}

fn run_loaded(model: &Photon, tok: Option<&Tokenizer>, opts: &RunOptions<'_>) -> Result<()> {
    let levels = model.config.levels();
    let compression = model.config.cumulative_chunk(levels);
    eprintln!(
        "photon: vocab={}, d_model={}, levels={}, compression={}, mode={}, dtype={}",
        model.config.vocab,
        model.config.d_model,
        levels,
        compression,
        mode_name(opts.mode),
        dtype_name(opts.dtype),
    );

    let stop: Vec<u32> = match tok {
        Some(tok) => ["<|im_end|>", "<|endoftext|>"]
            .iter()
            .filter_map(|s| tok.token_id(s))
            .chain([tok.eos])
            .collect(),
        None => Vec::new(),
    };

    let params = GenerateParams {
        max_new: opts.max_new,
        mode: opts.mode,
        sampling: opts.sampling.clone(),
        stop,
    };

    for (pi, raw_prompt) in opts.prompts.iter().enumerate() {
        let (prompt, header_text) = match tok {
            Some(tok) => {
                let text = if opts.raw {
                    raw_prompt.clone()
                } else {
                    chat::chat_prompt([("user", raw_prompt.as_str())], !opts.no_think)
                };
                let ids = tok.encode(&text)?;
                (ids, Some(text))
            }
            None => {
                let ids = parse_token_ids(raw_prompt).with_context(|| {
                    "no tokenizer loaded; pass --tokenizer tokenizer.json or pass comma-separated token IDs via --prompt"
                })?;
                (ids, None)
            }
        };

        if opts.prompts.len() > 1 {
            eprintln!("--- prompt {}: {} tokens ---", pi + 1, prompt.len());
        } else {
            eprintln!("prompt: {} tokens", prompt.len());
        }

        if let Some(text) = &header_text {
            print!("{text}");
            std::io::stdout().flush()?;
        }

        let mut out_bytes = Vec::new();
        let mut printed = 0usize;
        let mut first_id = true;
        let out = generate(model, &prompt, &params, |next| {
            match tok {
                Some(tok) => {
                    out_bytes.extend(tok.token_bytes(next));
                    let valid = match std::str::from_utf8(&out_bytes[printed..]) {
                        Ok(s) => s.len(),
                        Err(e) => e.valid_up_to(),
                    };
                    print!(
                        "{}",
                        std::str::from_utf8(&out_bytes[printed..printed + valid]).unwrap()
                    );
                    printed += valid;
                }
                None => {
                    if !first_id {
                        print!(" ");
                    }
                    print!("{next}");
                    first_id = false;
                }
            }
            std::io::stdout().flush()?;
            Ok(false)
        })?;
        println!();
        eprintln!(
            "prefill: {} tok ({} padded) in {:.2}s ({:.1} tok/s) | decode: {} tok in {:.2}s ({:.2} tok/s)",
            out.prompt_len,
            out.padded_len,
            out.prefill_secs,
            out.padded_len as f64 / out.prefill_secs.max(1e-9),
            out.generated,
            out.decode_secs,
            out.generated as f64 / out.decode_secs.max(1e-9),
        );
    }

    Ok(())
}

fn parse_token_ids(text: &str) -> Result<Vec<u32>> {
    let ids: Vec<u32> = text
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| {
            part.trim()
                .parse::<u32>()
                .with_context(|| format!("invalid token id {part:?}"))
        })
        .collect::<Result<_>>()?;
    ensure!(!ids.is_empty(), "empty token id list");
    Ok(ids)
}

/// Prefill `prompt` (right-padded with token 0 to the meta-context boundary) and
/// decode up to `params.max_new` tokens, streaming each emitted token to `on_token`.
///
/// Mirrors `photon_lm::generate::run_schedule` so greedy decoding (`temperature <= 0`
/// or `top_k == 1`) matches `Photon::generate_greedy` token-for-token while adding
/// streaming, stop tokens, and temperature/top-k/top-p sampling.
pub fn generate(
    model: &Photon,
    prompt: &[u32],
    params: &GenerateParams,
    on_token: impl FnMut(u32) -> Result<bool>,
) -> Result<Outcome> {
    generate_with_cond(model, prompt, None, params, on_token)
}

/// Same as [`generate`], with optional per-token conditioning states
/// (`[prompt.len(), cond_dim]` flattened row-major) for hidden-state-conditioned
/// PHOTON drafters.
pub fn generate_with_cond(
    model: &Photon,
    prompt: &[u32],
    cond: Option<&[f32]>,
    params: &GenerateParams,
    mut on_token: impl FnMut(u32) -> Result<bool>,
) -> Result<Outcome> {
    ensure!(!prompt.is_empty(), "prompt cannot be empty");
    let vocab = model.config.vocab;
    for &id in prompt {
        ensure!(
            (id as usize) < vocab,
            "token id {id} is outside vocabulary (0..{vocab})"
        );
    }

    let levels = model.config.levels();
    let batch = model.config.cumulative_chunk(levels);
    let prompt_len = prompt.len();
    let padded_len = prompt_len.div_ceil(batch) * batch;
    let mut all_tokens: Vec<i32> = Vec::with_capacity(padded_len + params.max_new);
    all_tokens.extend(prompt.iter().map(|&id| id as i32));
    all_tokens.resize(padded_len, 0);

    let cond_tensor = match (cond, model.config.cond_dim) {
        (Some(slice), Some(cond_dim)) => {
            ensure!(
                slice.len() == prompt_len * cond_dim,
                "conditioning slice length {} != prompt_len ({prompt_len}) * cond_dim ({cond_dim})",
                slice.len()
            );
            let mut padded = Vec::with_capacity(padded_len * cond_dim);
            padded.extend_from_slice(slice);
            padded.resize(padded_len * cond_dim, 0.0);
            Some(Tensor::<2>::from_data(
                TensorData::new(padded, [padded_len, cond_dim]),
                &model.device,
            ))
        }
        _ => None,
    };

    let t0 = Instant::now();
    let encoder_states = model.encode_with_cond(
        Tensor::<1, Int>::from_ints(all_tokens.as_slice(), &model.device),
        cond_tensor,
    );
    let top_cfg = &model.config.levels[levels - 1];
    let mut top_inputs = model.encoder[levels - 1].chunker.forward(
        encoder_states[levels - 1].clone(),
        top_cfg.chunk_len,
        top_cfg.hidden,
    );
    let top_states = encoder_states[levels].clone();
    let last_top = top_states.dims()[0] - 1;
    let mut top_state = top_states.narrow(0, last_top, 1);

    let mut prev_latents: Vec<Tensor<1>> = (1..=levels)
        .map(|l| {
            let units = encoder_states[l].dims()[0];
            encoder_states[l]
                .clone()
                .narrow(0, units - 1, 1)
                .squeeze_dim::<1>(0)
        })
        .collect();
    let steps = params.max_new.div_ceil(batch);
    let mut top_cache: Option<EncoderCache> = if steps > 1 {
        let mut cache = model.encoder[levels - 1].new_cache();
        let _ = model.encoder[levels - 1].encode_summaries_cached(top_inputs.clone(), &mut cache);
        Some(cache)
    } else {
        None
    };
    let prefill_secs = t0.elapsed().as_secs_f64();

    let t1 = Instant::now();
    let mut sampler = sampler::Sampler::new(params.sampling.clone());
    let greedy = sampler.is_greedy();
    let mut generated = 0usize;

    'outer: for _ in 0..steps {
        let mut latents = top_state.clone();
        let mut bottleneck = None;
        let mut stopped = false;

        for l in (1..=levels).rev() {
            let cfg = &model.config.levels[l - 1];
            let units = latents.dims()[0];
            let mut produced: Vec<Tensor<1>> = Vec::with_capacity(units * cfg.chunk_len);

            for g in 0..units {
                let prev = if g == 0 {
                    prev_latents[l - 1].clone()
                } else {
                    latents.clone().narrow(0, g - 1, 1).squeeze_dim::<1>(0)
                };
                let prefix = model.decoder[l - 1]
                    .converter
                    .forward(prev.unsqueeze_dim::<2>(0))
                    .squeeze_dim::<2>(0);
                let local = &model.decoder[l - 1].local;
                let mut cache = local.start(&prefix);
                let mut state = cache.last.clone();

                for j in 0..cfg.chunk_len {
                    if j > 0 {
                        state = local.step_cached(&mut cache, state);
                    }
                    if l == 1 {
                        let logits_t = model.lm_head.forward(state.clone().unsqueeze_dim::<2>(0));
                        let next = if greedy {
                            // Keep argmax on device (4-byte scalar read instead of copying the
                            // entire vocab logits row to host on every drafted token).
                            logits_t.argmax(1).squeeze_dim::<1>(1).into_scalar::<i32>() as u32
                        } else {
                            let logits_t = if logits_t.dtype() == DType::F32 {
                                logits_t
                            } else {
                                logits_t.cast(FloatDType::F32)
                            };
                            let logits: Vec<f32> =
                                logits_t.into_data().try_to_vec().map_err(|err| {
                                    anyhow::anyhow!("cannot read PHOTON logits: {err}")
                                })?;
                            sampler.sample(&logits)
                        };
                        if params.stop.contains(&next) {
                            stopped = true;
                            break;
                        }
                        all_tokens.push(next as i32);
                        generated += 1;
                        if on_token(next)? || generated >= params.max_new {
                            stopped = true;
                            break;
                        }
                    }
                    produced.push(state.clone());
                }
                if stopped {
                    break;
                }
            }

            if stopped {
                break 'outer;
            }
            prev_latents[l - 1] = latents.narrow(0, units - 1, 1).squeeze_dim::<1>(0);
            latents = Tensor::stack(produced, 0);
            if l == levels {
                bottleneck = Some(latents.clone());
            }
        }

        if generated >= params.max_new {
            break;
        }

        let cache = top_cache
            .as_mut()
            .expect("top_cache initialized when steps > 1");
        match params.mode {
            GenerationMode::Hierarchical => {
                top_inputs = reencode_top_inputs(model, &all_tokens, &mut prev_latents);
                *cache = model.encoder[levels - 1].new_cache();
                let states =
                    model.encoder[levels - 1].encode_summaries_cached(top_inputs.clone(), cache);
                let last = states.dims()[0] - 1;
                top_state = states.narrow(0, last, 1);
            }
            GenerationMode::HierarchicalAppend => {
                let all = reencode_top_inputs(model, &all_tokens, &mut prev_latents);
                let rows = all.dims()[0];
                let last = all.narrow(0, rows - 1, 1);
                top_inputs = Tensor::cat(vec![top_inputs, last.clone()], 0);
                top_state = model.encoder[levels - 1].encode_summaries_cached(last, cache);
            }
            GenerationMode::Recursive => {
                let bottleneck = bottleneck.expect("at least one PHOTON level");
                let summary = model.encoder[levels - 1].chunker.forward(
                    bottleneck,
                    top_cfg.chunk_len,
                    top_cfg.hidden,
                );
                top_inputs = Tensor::cat(vec![top_inputs, summary.clone()], 0);
                top_state = model.encoder[levels - 1].encode_summaries_cached(summary, cache);
            }
        }
    }

    Ok(Outcome {
        prompt_len,
        padded_len,
        generated,
        prefill_secs,
        decode_secs: t1.elapsed().as_secs_f64(),
    })
}

fn reencode_top_inputs(
    model: &Photon,
    all_tokens: &[i32],
    prev_latents: &mut [Tensor<1>],
) -> Tensor<2> {
    let levels = model.config.levels();
    let encoder_states = model.encode(Tensor::<1, Int>::from_ints(all_tokens, &model.device));
    for l in 1..=levels {
        let units = encoder_states[l].dims()[0];
        prev_latents[l - 1] = encoder_states[l]
            .clone()
            .narrow(0, units - 1, 1)
            .squeeze_dim::<1>(0);
    }
    let top = &model.config.levels[levels - 1];
    model.encoder[levels - 1].chunker.forward(
        encoder_states[levels - 1].clone(),
        top.chunk_len,
        top.hidden,
    )
}

/// Lightweight PHOTON drafter adapter for speculative decoding alongside any base
/// `burn-vllm` model (`--photon-draft <adapter.photon>`).
pub struct PhotonDrafter {
    model: Photon,
    mode: GenerationMode,
    /// Maximum context window (in tokens, rounded up to a compression multiple) fed to
    /// the drafter per step so draft latency stays bounded O(1).
    window: usize,
}

impl PhotonDrafter {
    /// Load a PHOTON drafter bundle (`.photon` or `.json`) on `backend` / `dtype`.
    ///
    /// Drafters are small enough to stay fully resident on the compute device (no
    /// CPU offload of `embed`/`lm_head`), avoiding per-token host transfers.
    pub fn load(
        path: &Path,
        backend: Option<&str>,
        dtype: FloatDType,
        mode: GenerationMode,
    ) -> Result<Self> {
        let (compute, _) = resolve_device(backend)?;
        let bundle = load_bundle(path)?;
        let model = load_placed(bundle, &compute, false, dtype)?;
        let compression = model.config.cumulative_chunk(model.config.levels());
        let window = (compression * 4).min(model.config.max_seq_len);
        let drafter = Self {
            model,
            mode,
            window,
        };
        // Warm up once at load time with the fixed window shape so CUDA/CubeCL
        // kernel compilation and autotuning never stall decode steps.
        let t0 = Instant::now();
        if let Some(h) = drafter.eagle_hidden_dim() {
            let zeros = vec![0.0f32; window * h];
            let _ = drafter.draft_eagle_with(
                &zeros,
                &zeros,
                compression,
                |_| vec![0.0f32; h],
                |_| 0u32,
            )?;
        } else {
            let warm_cond = drafter.cond_dim().map(|cd| vec![0.0f32; window * cd]);
            let _ = drafter.draft_conditioned(
                &vec![0u32; window],
                warm_cond.as_deref(),
                compression,
            )?;
        }
        eprintln!(
            "photon-draft: warmed up (window={window}, k={compression}, cond_dim={:?}, eagle_hidden_dim={:?}) in {:.2}s",
            drafter.cond_dim(),
            drafter.eagle_hidden_dim(),
            t0.elapsed().as_secs_f64()
        );
        Ok(drafter)
    }

    /// Vocabulary size of the drafter (must match the base model).
    pub fn vocab(&self) -> usize {
        self.model.config.vocab
    }

    /// Base-model hidden dimension expected by this drafter (`None` for token-only drafters).
    pub fn cond_dim(&self) -> Option<usize> {
        self.model.config.cond_dim
    }

    /// Base-model hidden dimension when this is an EAGLE shared-`embed`/`lm_head` drafter.
    pub fn eagle_hidden_dim(&self) -> Option<usize> {
        self.model.config.eagle_hidden_dim
    }

    /// Fixed context window length (in tokens) fed to the drafter per step.
    pub fn window(&self) -> usize {
        self.window
    }

    /// Draft `k` greedy candidate tokens using EAGLE-style hidden-state prediction
    /// from pre-embedded `[rows, H]` token embeddings and `[rows, H]` base hidden states.
    pub fn draft_eagle_embedded(
        &self,
        base: &crate::model::Model,
        head: &crate::model::DraftLmHead,
        embed_tail: &[f32],
        h_prev: &[f32],
        k: usize,
    ) -> Result<Vec<u32>> {
        if k == 0 || embed_tail.is_empty() {
            return Ok(Vec::new());
        }
        let h = self
            .model
            .config
            .eagle_hidden_dim
            .context("draft_eagle_embedded called on non-EAGLE drafter")?;
        let pad_tail = |src: &[f32]| -> Vec<f32> {
            let rows = src.len() / h;
            let mut out = vec![0.0f32; self.window * h];
            if rows >= self.window {
                let start = (rows - self.window) * h;
                out.copy_from_slice(&src[start..start + self.window * h]);
            } else if rows > 0 {
                let pad = (self.window - rows) * h;
                out[pad..].copy_from_slice(&src[..rows * h]);
            }
            out
        };
        let embed_padded = pad_tail(embed_tail);
        let h_padded = pad_tail(h_prev);
        self.draft_eagle_with(
            &embed_padded,
            &h_padded,
            k,
            |tok| base.embed_tokens(&[tok]),
            |hidden| head.argmax(base, hidden),
        )
    }

    /// Draft `k` greedy candidate tokens using EAGLE-style hidden-state prediction,
    /// reusing the base model's frozen `embed` and GPU `lm_head`.
    pub fn draft_eagle(
        &self,
        base: &crate::model::Model,
        context: &[u32],
        h_prev: &[f32],
        k: usize,
    ) -> Result<Vec<u32>> {
        if k == 0 || context.is_empty() {
            return Ok(Vec::new());
        }
        let h = self
            .model
            .config
            .eagle_hidden_dim
            .context("draft_eagle called on non-EAGLE drafter")?;
        let mut tok_buf;
        let slice = if context.len() >= self.window {
            &context[context.len() - self.window..]
        } else {
            tok_buf = vec![0u32; self.window];
            let pad = self.window - context.len();
            tok_buf[pad..].copy_from_slice(context);
            tok_buf.as_slice()
        };
        let embed_f32 = base.embed_tokens(slice);
        let rows = h_prev.len() / h;
        let mut h_padded = vec![0.0f32; self.window * h];
        if rows >= self.window {
            let start = (rows - self.window) * h;
            h_padded.copy_from_slice(&h_prev[start..start + self.window * h]);
        } else if rows > 0 {
            let pad = (self.window - rows) * h;
            h_padded[pad..].copy_from_slice(&h_prev[..rows * h]);
        }
        self.draft_eagle_with(
            &embed_f32,
            &h_padded,
            k,
            |tok| base.embed_tokens(&[tok]),
            |hidden| base.lm_head_argmax(hidden),
        )
    }

    fn draft_eagle_with(
        &self,
        embed_f32: &[f32],
        h_prev_f32: &[f32],
        k: usize,
        mut embed_one: impl FnMut(u32) -> Vec<f32>,
        mut lm_head_argmax: impl FnMut(&[f32]) -> u32,
    ) -> Result<Vec<u32>> {
        let h = self
            .model
            .config
            .eagle_hidden_dim
            .context("draft_eagle_with requires eagle_hidden_dim")?;
        let eagle_out = self
            .model
            .eagle_out
            .as_ref()
            .context("missing eagle_out head")?;
        let levels = self.model.config.levels();
        ensure!(
            levels == 1,
            "EAGLE drafter currently supports 1-level PHOTON adapters (got {levels})"
        );
        let chunk_len = self.model.config.levels[0].chunk_len;
        let steps = k.min(chunk_len);

        let e_t = Tensor::<2>::from_data(
            TensorData::new(embed_f32.to_vec(), [self.window, h]),
            &self.model.device,
        );
        let h_t = Tensor::<2>::from_data(
            TensorData::new(h_prev_f32.to_vec(), [self.window, h]),
            &self.model.device,
        );
        let x0 = self.model.eagle_project_input(e_t, h_t);
        let enc_states = self.model.encode_features(x0);
        let units = enc_states[1].dims()[0];
        let last_latent = enc_states[1]
            .clone()
            .narrow(0, units - 1, 1)
            .squeeze_dim::<1>(0);
        let prefix = self.model.decoder[0]
            .converter
            .forward(last_latent.unsqueeze_dim::<2>(0))
            .squeeze_dim::<2>(0);
        let local = &self.model.decoder[0].local;
        let mut cache = local.start(&prefix);
        let mut state = cache.last.clone();

        let mut drafts = Vec::with_capacity(steps);
        let mut prev_tok = 0u32;
        let mut prev_h: Option<Tensor<2>> = None;
        for j in 0..steps {
            if j > 0 {
                let next_e = Tensor::<2>::from_data(
                    TensorData::new(embed_one(prev_tok), [1, h]),
                    &self.model.device,
                );
                let next_x0 = self
                    .model
                    .eagle_project_input(next_e, prev_h.take().unwrap())
                    .squeeze_dim::<1>(0);
                state = local.step_cached(&mut cache, next_x0);
            }
            let h_hat = eagle_out.forward(state.clone().unsqueeze_dim::<2>(0));
            let h_f32 = if h_hat.dtype() == DType::F32 {
                h_hat.clone()
            } else {
                h_hat.clone().cast(FloatDType::F32)
            };
            let h_vec: Vec<f32> = h_f32
                .into_data()
                .try_to_vec()
                .map_err(|err| anyhow::anyhow!("cannot read EAGLE hidden state: {err}"))?;
            let next_tok = lm_head_argmax(&h_vec);
            drafts.push(next_tok);
            prev_tok = next_tok;
            prev_h = Some(h_hat);
        }
        Ok(drafts)
    }

    /// Draft `k` greedy candidate tokens given the accepted `context` token history.
    pub fn draft(&self, context: &[u32], k: usize) -> Result<Vec<u32>> {
        self.draft_conditioned(context, None, k)
    }

    /// Draft `k` greedy candidate tokens given the accepted `context` token history
    /// and optional aligned base-model hidden states `h_prev` (`[rows, cond_dim]`
    /// covering the tail of `context`).
    ///
    /// Always feeds a fixed `self.window`-token slice (left-padded with 0 when shorter)
    /// so every draft step reuses the exact same compiled/autotuned GPU kernel shapes.
    pub fn draft_conditioned(
        &self,
        context: &[u32],
        h_prev: Option<&[f32]>,
        k: usize,
    ) -> Result<Vec<u32>> {
        if k == 0 || context.is_empty() {
            return Ok(Vec::new());
        }
        let mut buf;
        let slice = if context.len() >= self.window {
            &context[context.len() - self.window..]
        } else {
            buf = vec![0u32; self.window];
            let pad = self.window - context.len();
            buf[pad..].copy_from_slice(context);
            buf.as_slice()
        };
        let cond_buf = match (self.model.config.cond_dim, h_prev) {
            (Some(cd), Some(h)) => {
                let rows = h.len() / cd;
                let mut padded = vec![0.0f32; self.window * cd];
                if rows >= self.window {
                    let start = (rows - self.window) * cd;
                    padded.copy_from_slice(&h[start..start + self.window * cd]);
                } else if rows > 0 {
                    let pad = (self.window - rows) * cd;
                    padded[pad..].copy_from_slice(&h[..rows * cd]);
                }
                Some(padded)
            }
            (Some(cd), None) => Some(vec![0.0f32; self.window * cd]),
            (None, _) => None,
        };
        let mut drafts = Vec::with_capacity(k);
        let params = GenerateParams {
            max_new: k,
            mode: self.mode,
            sampling: sampler::Params {
                temperature: 0.0,
                ..sampler::Params::default()
            },
            stop: Vec::new(),
        };
        generate_with_cond(&self.model, slice, cond_buf.as_deref(), &params, |tok| {
            drafts.push(tok);
            Ok(false)
        })?;
        Ok(drafts)
    }
}

/// Magic bytes for a sparse top-K teacher logit shard (`photon-distill` `KLOGITS1` format).
pub const KLOGITS_MAGIC: &[u8; 8] = b"KLOGITS1";
/// Magic bytes for a sparse top-K teacher logit + BF16 hidden-state shard (`KLOGITS2` format).
pub const KLOGITS2_MAGIC: &[u8; 8] = b"KLOGITS2";
/// Magic bytes for an EAGLE hidden-state + token-embedding shard (`EAGLE1` format).
pub const EAGLE_MAGIC: &[u8; 8] = b"EAGLE1\0\0";

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding_bias = 0x7fff + lsb;
    (bits.wrapping_add(rounding_bias) >> 16) as u16
}

/// Extract the top-`k` `(token_id, logit)` pairs from one logits row, descending by logit.
fn top_k_row(row: &[f32], k: usize) -> (Vec<u32>, Vec<f32>) {
    let k = k.min(row.len());
    let mut idx: Vec<u32> = (0..row.len() as u32).collect();
    if k < idx.len() {
        idx.select_nth_unstable_by(k, |&a, &b| row[b as usize].total_cmp(&row[a as usize]));
        idx.truncate(k);
    }
    idx.sort_by(|&a, &b| row[b as usize].total_cmp(&row[a as usize]));
    let logits = idx.iter().map(|&i| row[i as usize]).collect();
    (idx, logits)
}

/// Run a teacher `burn-vllm` [`crate::model::Model`] over `tokens` in context windows,
/// writing aligned sparse top-`top_k` teacher logits in `KLOGITS1` format for `photon-distill`.
///
/// Alignment: PHOTON's `reconstruction_logits[t]` predicts `tokens[t]` from `tokens[..t]`,
/// which matches the causal teacher's logits at position `t - 1`. Position `0` of each
/// window receives a peaked target on `tokens[0]`.
pub fn dump_klogits(
    model: &mut crate::model::Model,
    tokens: &[u32],
    out_path: &Path,
    top_k: usize,
    chunk: usize,
    ctx: usize,
    include_hidden: bool,
) -> Result<()> {
    ensure!(
        !tokens.is_empty(),
        "empty token sequence for --dump-klogits"
    );
    ensure!(top_k > 0, "--klogits-top-k must be > 0");
    let vocab = model.cfg.vocab;
    let hidden_dim = if include_hidden { model.cfg.hidden } else { 0 };
    let k = top_k.min(vocab);
    let seq_len = tokens.len();

    let mut all_ids: Vec<u32> = Vec::with_capacity(seq_len * k);
    let mut all_logits: Vec<f32> = Vec::with_capacity(seq_len * k);
    let mut all_hidden_bf16: Vec<u16> = if include_hidden {
        Vec::with_capacity(seq_len * hidden_dim)
    } else {
        Vec::new()
    };
    let started = Instant::now();

    let mut pos = 0usize;
    while pos < seq_len {
        let win_end = (pos + ctx).min(seq_len);
        let window = &tokens[pos..win_end];
        let mut st = model.new_state(ctx, 0);

        // Position 0 of the window has no preceding token in the teacher; emit a
        // peaked target on window[0] and a zero hidden state so every row is well-defined.
        all_ids.push(window[0]);
        all_logits.push(10.0);
        for j in 1..k {
            let filler = if j as u32 == window[0] { 0 } else { j as u32 };
            all_ids.push(filler);
            all_logits.push(0.0);
        }
        if include_hidden {
            all_hidden_bf16.resize(all_hidden_bf16.len() + hidden_dim, 0);
        }

        // Run the teacher over window[0..window.len() - 1] in chunks of `chunk` tokens.
        // Teacher row `i` predicts `window[i + 1]` and its hidden state is `h_prev[i + 1]`.
        let feed_len = window.len().saturating_sub(1);
        let mut off = 0usize;
        while off < feed_len {
            let end = (off + chunk).min(feed_len);
            let out = model.forward_ext(
                &window[off..end],
                &mut st,
                crate::model::FwdOpts {
                    all_rows: true,
                    keep_hidden: include_hidden,
                    ..Default::default()
                },
            )?;
            let rows = end - off;
            for r in 0..rows {
                let row = &out.logits[r * vocab..(r + 1) * vocab];
                let (ids, vals) = top_k_row(row, k);
                all_ids.extend_from_slice(&ids);
                all_logits.extend_from_slice(&vals);
            }
            if include_hidden {
                let h_buf = out.hidden.expect("hidden requested");
                let h_f32 = model.read_hidden_rows(&h_buf, rows);
                all_hidden_bf16.extend(h_f32.into_iter().map(f32_to_bf16_bits));
            }
            off = end;
        }
        model.release_state(st);
        pos = win_end;
        eprintln!(
            "klogits: {pos}/{seq_len} tokens ({:.1} tok/s)",
            pos as f64 / started.elapsed().as_secs_f64().max(1e-6)
        );
    }

    let mut file = std::io::BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(out_path).with_context(|| format!("creating {}", out_path.display()))?,
    );
    if include_hidden {
        file.write_all(KLOGITS2_MAGIC)?;
        file.write_all(&(seq_len as u64).to_le_bytes())?;
        file.write_all(&(k as u32).to_le_bytes())?;
        file.write_all(&(hidden_dim as u32).to_le_bytes())?;
    } else {
        file.write_all(KLOGITS_MAGIC)?;
        file.write_all(&(seq_len as u64).to_le_bytes())?;
        file.write_all(&(k as u32).to_le_bytes())?;
    }
    for &t in tokens {
        file.write_all(&t.to_le_bytes())?;
    }
    for &id in &all_ids {
        file.write_all(&id.to_le_bytes())?;
    }
    for &v in &all_logits {
        file.write_all(&v.to_le_bytes())?;
    }
    for &h in &all_hidden_bf16 {
        file.write_all(&h.to_le_bytes())?;
    }
    let header_bytes = if include_hidden { 24 } else { 20 };
    let total_bytes = header_bytes + seq_len * 4 + seq_len * k * 8 + seq_len * hidden_dim * 2;
    eprintln!(
        "klogits: wrote {} ({seq_len} tokens, top-{k}, hidden={hidden_dim}, {:.2} MiB)",
        out_path.display(),
        total_bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

/// Export an `EAGLE1` shard (`tokens`, BF16 base token embeddings `e[t]`, and aligned
/// BF16 base hidden states `h_prev[t] = h[t - 1]`) for training a shared-head EAGLE
/// PHOTON drafter without running `lm_head` on every token.
pub fn dump_eagle(
    model: &mut crate::model::Model,
    tokens: &[u32],
    out_path: &Path,
    chunk: usize,
    ctx: usize,
) -> Result<()> {
    ensure!(!tokens.is_empty(), "empty token sequence for --dump-eagle");
    let hidden_dim = model.cfg.hidden;
    let seq_len = tokens.len();

    let mut all_embed_bf16: Vec<u16> = Vec::with_capacity(seq_len * hidden_dim);
    let mut all_hidden_bf16: Vec<u16> = Vec::with_capacity(seq_len * hidden_dim);
    let started = Instant::now();

    let mut pos = 0usize;
    while pos < seq_len {
        let win_end = (pos + ctx).min(seq_len);
        let window = &tokens[pos..win_end];
        let mut st = model.new_state(ctx, 0);

        let emb_f32 = model.embed_tokens(window);
        all_embed_bf16.extend(emb_f32.into_iter().map(f32_to_bf16_bits));

        // Position 0 of each window has no preceding hidden state.
        all_hidden_bf16.resize(all_hidden_bf16.len() + hidden_dim, 0);

        let feed_len = window.len().saturating_sub(1);
        let mut off = 0usize;
        while off < feed_len {
            let end = (off + chunk).min(feed_len);
            let out = model.forward_ext(
                &window[off..end],
                &mut st,
                crate::model::FwdOpts {
                    all_rows: false,
                    keep_hidden: true,
                    greedy: true,
                    ..Default::default()
                },
            )?;
            let rows = end - off;
            let h_buf = out.hidden.expect("hidden requested");
            let h_f32 = model.read_hidden_rows(&h_buf, rows);
            all_hidden_bf16.extend(h_f32.into_iter().map(f32_to_bf16_bits));
            off = end;
        }
        model.release_state(st);
        pos = win_end;
        eprintln!(
            "eagle: {pos}/{seq_len} tokens ({:.1} tok/s)",
            pos as f64 / started.elapsed().as_secs_f64().max(1e-6)
        );
    }

    let mut file = std::io::BufWriter::with_capacity(
        4 * 1024 * 1024,
        File::create(out_path).with_context(|| format!("creating {}", out_path.display()))?,
    );
    file.write_all(EAGLE_MAGIC)?;
    file.write_all(&(seq_len as u64).to_le_bytes())?;
    file.write_all(&(hidden_dim as u32).to_le_bytes())?;
    for &t in tokens {
        file.write_all(&t.to_le_bytes())?;
    }
    for &e in &all_embed_bf16 {
        file.write_all(&e.to_le_bytes())?;
    }
    for &h in &all_hidden_bf16 {
        file.write_all(&h.to_le_bytes())?;
    }
    file.flush()?;
    let total_bytes = 20 + seq_len * 4 + seq_len * hidden_dim * 4;
    eprintln!(
        "eagle: wrote {} ({seq_len} tokens, hidden={hidden_dim}, {:.2} MiB)",
        out_path.display(),
        total_bytes as f64 / (1024.0 * 1024.0)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use photon_lm::{PhotonConfig, generate::GenerateConfig};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn greedy_params(mode: GenerationMode, max_new: usize, stop: Vec<u32>) -> GenerateParams {
        GenerateParams {
            max_new,
            mode,
            sampling: sampler::Params {
                temperature: 0.0,
                ..sampler::Params::default()
            },
            stop,
        }
    }

    #[test]
    fn parse_mode_accepts_known_names_and_rejects_unknown() {
        assert_eq!(
            parse_mode("hierarchical").unwrap(),
            GenerationMode::Hierarchical
        );
        assert_eq!(parse_mode("hier").unwrap(), GenerationMode::Hierarchical);
        assert_eq!(
            parse_mode("hierarchical-append").unwrap(),
            GenerationMode::HierarchicalAppend
        );
        assert_eq!(
            parse_mode("hier-append").unwrap(),
            GenerationMode::HierarchicalAppend
        );
        assert_eq!(parse_mode("recursive").unwrap(), GenerationMode::Recursive);
        assert_eq!(parse_mode("rec").unwrap(), GenerationMode::Recursive);
        assert!(parse_mode("unknown").is_err());
    }

    #[test]
    fn bundle_round_trip_binary_and_json() {
        let device = Device::flex();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let bundle = model.to_bundle();

        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("burn-vllm-photon-test-{stamp}"));
        std::fs::create_dir_all(&dir).unwrap();

        let bin_path = dir.join("tiny.photon");
        let json_path = dir.join("tiny.json");
        std::fs::write(&bin_path, bundle.to_bytes()).unwrap();
        std::fs::write(&json_path, serde_json::to_vec(&bundle).unwrap()).unwrap();

        assert!(is_bundle_path(&bin_path));
        assert!(is_bundle_path(&json_path));

        for path in [&bin_path, &json_path] {
            let loaded = load_from_bundle(path, Some("flex"), FloatDType::F32).unwrap();
            assert_eq!(loaded.to_bundle(), bundle);
        }

        for dtype in [FloatDType::BF16, FloatDType::F16] {
            let loaded = load_from_bundle(&bin_path, Some("flex"), dtype).unwrap();
            assert_eq!(loaded.embed.dtype(), DType::from(dtype));
            let mut got = Vec::new();
            let outcome = generate(
                &loaded,
                &[1, 2, 3, 4],
                &greedy_params(GenerationMode::Recursive, 4, vec![]),
                |tok| {
                    got.push(tok);
                    Ok(false)
                },
            )
            .unwrap();
            assert_eq!(outcome.generated, 4);
            assert_eq!(got.len(), 4);
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn parse_dtype_accepts_known_names_and_rejects_unknown() {
        assert_eq!(parse_dtype("f32").unwrap(), FloatDType::F32);
        assert_eq!(parse_dtype("bf16").unwrap(), FloatDType::BF16);
        assert_eq!(parse_dtype("f16").unwrap(), FloatDType::F16);
        assert!(parse_dtype("fp8").is_err());
    }

    #[test]
    fn generate_greedy_matches_photon_lm_all_schedules() {
        let device = Device::flex();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let prompt = [1u32, 2, 3, 4];

        for mode in [
            GenerationMode::Hierarchical,
            GenerationMode::HierarchicalAppend,
            GenerationMode::Recursive,
        ] {
            let expected: Vec<i32> = model
                .generate_greedy(
                    Tensor::<1, Int>::from_ints([1i32, 2, 3, 4], &device),
                    GenerateConfig {
                        max_new_tokens: 8,
                        mode,
                    },
                )
                .into_data()
                .try_to_vec()
                .unwrap();

            let mut got = Vec::new();
            let outcome = generate(&model, &prompt, &greedy_params(mode, 8, vec![]), |tok| {
                got.push(tok as i32);
                Ok(false)
            })
            .unwrap();

            assert_eq!(outcome.prompt_len, 4);
            assert_eq!(outcome.padded_len, 4);
            assert_eq!(outcome.generated, 8);
            assert_eq!(got, expected[4..], "mismatch for {mode:?}");
        }
    }

    #[test]
    fn generate_respects_max_new_and_stop_tokens() {
        let device = Device::flex();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let prompt = [1u32, 2, 3, 4];

        let mut full = Vec::new();
        generate(
            &model,
            &prompt,
            &greedy_params(GenerationMode::Recursive, 6, vec![]),
            |tok| {
                full.push(tok);
                Ok(false)
            },
        )
        .unwrap();
        assert_eq!(full.len(), 6);

        let stop_tok = full[2];
        let mut stopped = Vec::new();
        let outcome = generate(
            &model,
            &prompt,
            &greedy_params(GenerationMode::Recursive, 6, vec![stop_tok]),
            |tok| {
                stopped.push(tok);
                Ok(false)
            },
        )
        .unwrap();
        assert_eq!(outcome.generated, stopped.len());
        assert!(stopped.len() <= 2);
        assert!(!stopped.contains(&stop_tok));
    }

    #[test]
    fn generate_pads_unaligned_prompts() {
        let device = Device::flex();
        let model = Photon::new(PhotonConfig::tiny(), &device);
        let prompt = [1u32, 2, 3]; // tiny has compression = 4

        let mut got = Vec::new();
        let outcome = generate(
            &model,
            &prompt,
            &greedy_params(GenerationMode::Hierarchical, 3, vec![]),
            |tok| {
                got.push(tok);
                Ok(false)
            },
        )
        .unwrap();
        assert_eq!(outcome.prompt_len, 3);
        assert_eq!(outcome.padded_len, 4);
        assert_eq!(outcome.generated, 3);
        assert_eq!(got.len(), 3);
    }
}
