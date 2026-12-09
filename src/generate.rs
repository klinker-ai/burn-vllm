//! One generation turn on a loaded model, shared by the CLI and the server: prefill with
//! RadixAttention prefix reuse, then decode greedily, by sampling, or with MTP speculation.

use crate::{
    model::{Model, State, Stats},
    sampler,
};
use anyhow::Result;
use std::{fmt::Write, time::Instant};

/// Chat-ML prompt that ends where the model writes its answer. `think` pre-opens a
/// `<think>` block; otherwise the block is closed empty.
pub fn chat_prompt<'a>(
    messages: impl IntoIterator<Item = (&'a str, &'a str)>,
    think: bool,
) -> String {
    let mut text = String::new();
    for (role, content) in messages {
        let _ = write!(text, "<|im_start|>{role}\n{content}<|im_end|>\n");
    }
    text.push_str("<|im_start|>assistant\n");
    text.push_str(if think {
        "<think>\n"
    } else {
        "<think>\n\n</think>\n\n"
    });
    text
}

pub struct Params {
    pub max_new: usize,
    /// Prefill chunk size in tokens.
    pub chunk: usize,
    pub sampling: sampler::Params,
    /// MTP draft tokens per step (0 = plain decoding). Only used if the model has an MTP head.
    pub spec_k: usize,
    /// Tokens that end generation and are not emitted.
    pub stop: Vec<u32>,
}

#[derive(Default)]
pub struct SpecStats {
    pub steps: usize,
    pub drafted: usize,
    pub accepted: usize,
}

/// Decode path chosen for one turn. The requested draft count is clamped to zero when the
/// model has no MTP head (and no external drafter); the chosen mode then drives both prefill
/// and decode.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DecodeMode {
    SpeculativeMtp(usize),
    SpeculativeExternal(usize),
    Greedy,
    Sampled,
}

/// Speculative decoding verifies the pending token plus `k` drafts in one pass, so it must
/// reserve `k + 1` context slots ahead of the plain decode paths.
fn has_room_for_verify(st: &State, k: usize) -> bool {
    st.pos + k + 1 < st.max_ctx
}

#[derive(Default)]
pub struct Outcome {
    pub radix_hit: usize,
    pub generated: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub prefill_stats: Stats,
    pub decode_stats: Stats,
    pub spec: Option<SpecStats>,
}

/// Prefill `prompt` into `st` (a fresh state from `Model::new_state`), then decode until a stop
/// token, `p.max_new` tokens, or the context fills. `on_token` receives each emitted token and
/// returns `true` to stop early.
pub fn generate(
    model: &mut Model,
    st: &mut State,
    prompt: &[u32],
    p: &Params,
    on_token: impl FnMut(u32) -> Result<bool>,
) -> Result<Outcome> {
    generate_with_drafter(model, st, prompt, p, None, None, on_token)
}

/// Same as [`generate`], with an optional external [`crate::photon::PhotonDrafter`] adapter
/// for speculative decoding on models without a built-in MTP head.
pub fn generate_with_drafter(
    model: &mut Model,
    st: &mut State,
    prompt: &[u32],
    p: &Params,
    drafter: Option<&crate::photon::PhotonDrafter>,
    draft_head: Option<&crate::model::DraftLmHead>,
    mut on_token: impl FnMut(u32) -> Result<bool>,
) -> Result<Outcome> {
    let mut sampler = sampler::Sampler::new(p.sampling.clone());
    let mode = if drafter.is_some() && p.spec_k > 0 {
        DecodeMode::SpeculativeExternal(p.spec_k)
    } else if model.has_mtp() && p.spec_k > 0 {
        DecodeMode::SpeculativeMtp(p.spec_k)
    } else if sampler.is_greedy() {
        DecodeMode::Greedy
    } else {
        DecodeMode::Sampled
    };
    let stats_before = model.stats.clone();

    let t0 = Instant::now();
    let cond_dim = drafter.and_then(|d| d.eagle_hidden_dim().or_else(|| d.cond_dim()));
    let mut ext_tail_hidden: Vec<f32> = Vec::new();
    let (mut logits, mut h_prev, radix_hit) = if matches!(mode, DecodeMode::SpeculativeMtp(_)) {
        let (l, h, hit) = model.prefill_spec(prompt, p.chunk, st)?;
        (l, Some(h), hit)
    } else if matches!(mode, DecodeMode::SpeculativeExternal(_)) && cond_dim.is_some() {
        let win = drafter.unwrap().window();
        let (l, h_tail) = model.prefill_with_hidden(prompt, p.chunk, st, win)?;
        ext_tail_hidden = h_tail;
        (l, None, 0)
    } else {
        let (l, hit) = model.prefill_radix(prompt, p.chunk, st)?;
        (l, None, hit)
    };
    let prefill_secs = t0.elapsed().as_secs_f64();
    let stats0 = model.stats.clone();

    let t1 = Instant::now();
    let mut generated = 0usize;
    let mut emit = |next: u32| -> Result<bool> {
        if p.stop.contains(&next) {
            return Ok(true);
        }
        generated += 1;
        on_token(next)
    };
    let mut spec = SpecStats::default();
    match mode {
        DecodeMode::SpeculativeMtp(k) => {
            let mut pending_token = sampler.sample(&logits);
            let mut emitted = 0usize;
            while emitted < p.max_new {
                if emit(pending_token)? {
                    break;
                }
                emitted += 1;
                if emitted >= p.max_new || !has_room_for_verify(st, k) {
                    break;
                }
                let hidden = h_prev
                    .as_ref()
                    .expect("speculative prefill provides a hidden state");
                let out = model.spec_step(st, pending_token, hidden, k, &mut sampler)?;
                spec.steps += 1;
                spec.drafted += out.drafted;
                spec.accepted += out.accepted.len();
                let mut stopped_while_drafting = false;
                for d in out.accepted {
                    if emitted >= p.max_new || emit(d)? {
                        stopped_while_drafting = true;
                        break;
                    }
                    emitted += 1;
                }
                if stopped_while_drafting {
                    break;
                }
                pending_token = out.next;
                h_prev = Some(out.hidden);
            }
        }
        DecodeMode::SpeculativeExternal(k) => {
            let drafter = drafter.expect("external drafter present");
            let mut context = prompt.to_vec();
            let hdim = cond_dim.unwrap_or(0);
            let win = drafter.window();
            let is_eagle = drafter.eagle_hidden_dim().is_some();
            let owned_head = if is_eagle && draft_head.is_none() {
                Some(model.build_draft_lm_head(0, &p.stop)?)
            } else {
                None
            };
            let eagle_head = draft_head.or(owned_head.as_ref());
            let mut h_history: Vec<Vec<f32>> = Vec::new();
            let mut e_history: Vec<Vec<f32>> = Vec::new();
            let mut pending_h: Vec<f32> = Vec::new();
            if hdim > 0 {
                // ext_tail_hidden holds [h[n - m], ..., h[n - 1]] for the last m prompt tokens.
                // Token i's conditioning state is h[i - 1], and pending_token's is h[n - 1].
                let m = ext_tail_hidden.len() / hdim;
                let prompt_tail = prompt.len().min(win);
                h_history.reserve(prompt_tail + 1);
                let zeros_prefix = prompt_tail.saturating_sub(m.saturating_sub(1));
                for _ in 0..zeros_prefix {
                    h_history.push(vec![0.0f32; hdim]);
                }
                if m > 1 {
                    let take = (m - 1).min(prompt_tail);
                    let start = (m - 1) - take;
                    for r in start..(m - 1) {
                        h_history.push(ext_tail_hidden[r * hdim..(r + 1) * hdim].to_vec());
                    }
                }
                pending_h = ext_tail_hidden[(m - 1) * hdim..m * hdim].to_vec();
                if is_eagle {
                    let tail_toks = &prompt[prompt.len() - prompt_tail..];
                    let emb = model.embed_tokens(tail_toks);
                    e_history.reserve(prompt_tail + 1);
                    for i in 0..prompt_tail {
                        e_history.push(emb[i * hdim..(i + 1) * hdim].to_vec());
                    }
                }
            }
            let mut pending_token = sampler.sample(&logits);
            let mut emitted = 0usize;
            while emitted < p.max_new {
                if emit(pending_token)? {
                    break;
                }
                context.push(pending_token);
                if hdim > 0 {
                    h_history.push(std::mem::take(&mut pending_h));
                    if h_history.len() > win {
                        let drop_n = h_history.len() - win;
                        h_history.drain(..drop_n);
                    }
                    if is_eagle {
                        e_history.push(model.embed_tokens(&[pending_token]));
                        if e_history.len() > win {
                            let drop_n = e_history.len() - win;
                            e_history.drain(..drop_n);
                        }
                    }
                }
                emitted += 1;
                if emitted >= p.max_new || !has_room_for_verify(st, k) {
                    break;
                }
                let drafts = if is_eagle {
                    let mut flat_e = Vec::with_capacity(e_history.len() * hdim);
                    for row in &e_history {
                        flat_e.extend_from_slice(row);
                    }
                    let mut flat_h = Vec::with_capacity(h_history.len() * hdim);
                    for row in &h_history {
                        flat_h.extend_from_slice(row);
                    }
                    drafter.draft_eagle_embedded(
                        model,
                        eagle_head.expect("eagle draft_head present"),
                        &flat_e,
                        &flat_h,
                        k,
                    )?
                } else if hdim > 0 {
                    let mut flat_h = Vec::with_capacity(h_history.len() * hdim);
                    for row in &h_history {
                        flat_h.extend_from_slice(row);
                    }
                    drafter.draft_conditioned(&context, Some(&flat_h), k)?
                } else {
                    drafter.draft(&context, k)?
                };
                let out =
                    model.verify_drafts(st, pending_token, &drafts, &mut sampler, hdim > 0)?;
                spec.steps += 1;
                spec.drafted += out.drafted;
                spec.accepted += out.accepted.len();
                let verified_h = if hdim > 0 {
                    model.read_hidden_rows(&out.hidden, out.accepted.len() + 1)
                } else {
                    Vec::new()
                };
                let accepted_emb = if is_eagle && !out.accepted.is_empty() {
                    model.embed_tokens(&out.accepted)
                } else {
                    Vec::new()
                };
                let mut stopped_while_drafting = false;
                for (j, d) in out.accepted.into_iter().enumerate() {
                    if emitted >= p.max_new || emit(d)? {
                        stopped_while_drafting = true;
                        break;
                    }
                    context.push(d);
                    if hdim > 0 {
                        h_history.push(verified_h[j * hdim..(j + 1) * hdim].to_vec());
                        if is_eagle {
                            e_history.push(accepted_emb[j * hdim..(j + 1) * hdim].to_vec());
                        }
                    }
                    emitted += 1;
                }
                if stopped_while_drafting {
                    break;
                }
                pending_token = out.next;
                if hdim > 0 {
                    let last_row = verified_h.len() / hdim - 1;
                    pending_h = verified_h[last_row * hdim..(last_row + 1) * hdim].to_vec();
                }
            }
        }
        DecodeMode::Greedy => {
            let mut next = sampler.sample(&logits);
            for _ in 0..p.max_new {
                if emit(next)? || st.pos >= st.max_ctx {
                    break;
                }
                next = model.forward_greedy(&[next], st)?;
            }
        }
        DecodeMode::Sampled => {
            for _ in 0..p.max_new {
                let next = sampler.sample(&logits);
                if emit(next)? || st.pos >= st.max_ctx {
                    break;
                }
                logits = model.forward(&[next], st)?;
            }
        }
    }
    drop(emit);

    Ok(Outcome {
        radix_hit,
        generated,
        prefill_secs,
        decode_secs: t1.elapsed().as_secs_f64(),
        prefill_stats: stats0.since(&stats_before),
        decode_stats: model.stats.since(&stats0),
        spec: matches!(
            mode,
            DecodeMode::SpeculativeMtp(_) | DecodeMode::SpeculativeExternal(_)
        )
        .then_some(spec),
    })
}
