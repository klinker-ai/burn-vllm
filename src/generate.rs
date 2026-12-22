//! One generation turn on a loaded model, shared by the CLI and the server: prefill with
//! RadixAttention prefix reuse, then decode greedily, by sampling, or with MTP speculation.

#[cfg(feature = "cubecl")]
use crate::model::{Model, State, Stats};
use crate::sampler;
#[cfg(feature = "cubecl")]
use anyhow::Result;
use std::fmt::Write;
#[cfg(feature = "cubecl")]
use std::time::Instant;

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

/// Drain everything decidable from `tail` into a String: valid UTF-8 is
/// emitted as-is, bytes that can never become valid are replaced with one
/// U+FFFD each, and an incomplete trailing character stays in `tail` for the
/// next call. Shared by TokenPrinter and the server's streaming decoder so a
/// bad byte can never stall later output (or stop-string matching) behind it.
pub(crate) fn drain_utf8(tail: &mut Vec<u8>) -> String {
    let mut out = String::new();
    loop {
        match std::str::from_utf8(tail) {
            Ok(s) => {
                out.push_str(s);
                tail.clear();
                return out;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    out.push_str(std::str::from_utf8(&tail[..valid]).expect("valid prefix"));
                    tail.drain(..valid);
                    continue;
                }
                match e.error_len() {
                    // An incomplete character: wait for its remaining bytes.
                    None => return out,
                    // Bytes that can never be valid: one replacement char, then
                    // continue so the rest of the stream is not stuck behind them.
                    Some(bad) => {
                        out.push('\u{FFFD}');
                        tail.drain(..bad);
                    }
                }
            }
        }
    }
}

/// Incremental UTF-8 printer for a stream of token bytes. A character split across
/// tokens is held until its remaining bytes arrive; bytes that can never become valid
/// UTF-8 are replaced and dropped so they cannot block later output.
#[derive(Default)]
pub struct TokenPrinter {
    /// Unprinted bytes: at most an incomplete UTF-8 character (3 bytes).
    tail: Vec<u8>,
}

impl TokenPrinter {
    /// Append one token and write everything that is now decidable.
    pub fn push(&mut self, tok: &[u8], out: &mut impl std::io::Write) -> std::io::Result<()> {
        self.tail.extend_from_slice(tok);
        out.write_all(drain_utf8(&mut self.tail).as_bytes())?;
        out.flush()
    }
}

#[cfg_attr(not(feature = "cubecl"), allow(dead_code))]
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

#[cfg(feature = "cubecl")]
#[derive(Default)]
pub struct SpecStats {
    pub steps: usize,
    pub drafted: usize,
    pub accepted: usize,
}

/// Decode path chosen for one turn. The requested draft count is clamped to zero when the
/// model has no MTP head; the chosen mode then drives both prefill and decode.
#[cfg(feature = "cubecl")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum DecodeMode {
    Speculative(usize),
    Greedy,
    Sampled,
}

#[cfg(feature = "cubecl")]
impl Params {
    /// Requested drafts, clamped to zero when the model has no MTP head.
    pub fn effective_spec_k(requested: usize, has_mtp: bool) -> usize {
        if has_mtp { requested } else { 0 }
    }
}

/// Why the decode loop ended, so the caller does not have to infer it from counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StopReason {
    /// A stop token was sampled; it is not emitted.
    StopToken,
    /// `max_new` tokens were emitted.
    #[default]
    MaxNew,
    /// The context has no room for another token.
    ContextFull,
    /// The token callback asked to stop (a stop string, or the client went away).
    Callback,
}

#[cfg(feature = "cubecl")]
#[derive(Default)]
pub struct Outcome {
    pub radix_hit: usize,
    pub generated: usize,
    pub stop: StopReason,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub prefill_stats: Stats,
    pub decode_stats: Stats,
    pub spec: Option<SpecStats>,
    pub passes: PassStats,
}

/// Per-pass decode timings. Warm-up passes carry graph capture and lazy module
/// loading, so they are reported separately and never folded into the
/// steady-state number.
#[cfg(feature = "cubecl")]
#[derive(Default)]
pub struct PassStats {
    pub warmup_secs: Vec<f64>,
    pub steady_median_secs: f64,
    pub steady_mean_secs: f64,
    pub steady: usize,
}

#[cfg(feature = "cubecl")]
impl PassStats {
    /// `BENCH_WARMUP` passes are warm-up (default 1).
    fn from_passes(passes: &[f64], warmup: usize) -> Self {
        let warmup = warmup.min(passes.len());
        let steady = &passes[warmup..];
        let mut sorted = steady.to_vec();
        sorted.sort_by(f64::total_cmp);
        Self {
            warmup_secs: passes[..warmup].to_vec(),
            steady_median_secs: sorted.get(sorted.len() / 2).copied().unwrap_or(0.0),
            steady_mean_secs: if steady.is_empty() {
                0.0
            } else {
                steady.iter().sum::<f64>() / steady.len() as f64
            },
            steady: steady.len(),
        }
    }

    /// One summary line; `None` when nothing decoded.
    pub fn summary(&self) -> Option<String> {
        if self.steady == 0 && self.warmup_secs.is_empty() {
            return None;
        }
        let warm = if self.warmup_secs.is_empty() {
            "none".to_string()
        } else {
            format!(
                "{} pass(es), first {:.2} ms",
                self.warmup_secs.len(),
                self.warmup_secs[0] * 1e3
            )
        };
        Some(format!(
            "steady state: median pass {:.2} ms, mean {:.2} ms over {} passes (warm-up: {warm})",
            self.steady_median_secs * 1e3,
            self.steady_mean_secs * 1e3,
            self.steady
        ))
    }
}

/// Prefill `prompt` into `st` (a fresh state from `Model::new_state`), then decode until a stop
/// token, `p.max_new` tokens, or the context fills. `on_token` receives each emitted token and
/// returns `true` to stop early.
#[cfg(feature = "cubecl")]
pub fn generate(
    model: &mut Model,
    st: &mut State,
    prompt: &[u32],
    p: &Params,
    mut on_token: impl FnMut(u32) -> Result<bool>,
) -> Result<Outcome> {
    let spec_k = Params::effective_spec_k(p.spec_k, model.has_mtp());
    let mut sampler = sampler::Sampler::new(p.sampling.clone());
    let mode = if spec_k > 0 {
        DecodeMode::Speculative(spec_k)
    } else {
        match sampler.mode() {
            sampler::SamplingMode::Greedy => DecodeMode::Greedy,
            sampler::SamplingMode::Sampled => DecodeMode::Sampled,
        }
    };
    let stats_before = model.stats.clone();

    let t0 = Instant::now();
    let (mut logits, mut h_prev, radix_hit) = if matches!(mode, DecodeMode::Speculative(_)) {
        let (l, h, hit) = model.prefill_spec(prompt, p.chunk, st)?;
        (l, Some(h), hit)
    } else {
        let (l, hit) = model.prefill_radix(prompt, p.chunk, st)?;
        (l, None, hit)
    };
    let prefill_secs = t0.elapsed().as_secs_f64();
    let stats0 = model.stats.clone();

    let t1 = Instant::now();
    // Parity plumbing: append each logits row (prefill + every decode step)
    // as raw little-endian f32 when HY4_DUMP_LOGITS points at a file.
    let logits_dump: Option<std::path::PathBuf> = std::env::var("HY4_DUMP_LOGITS")
        .ok()
        .map(std::path::PathBuf::from);
    let dump_row = |logits: &[f32]| {
        if let Some(path) = &logits_dump {
            use std::io::Write;
            if let Ok(mut f) = std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(path)
            {
                for v in logits {
                    let _ = f.write_all(&v.to_le_bytes());
                }
            }
        }
    };
    dump_row(&logits);
    let mut generated = 0usize;
    let mut emit = |next: u32| -> Result<Option<StopReason>> {
        if p.stop.contains(&next) {
            return Ok(Some(StopReason::StopToken));
        }
        generated += 1;
        Ok(on_token(next)?.then_some(StopReason::Callback))
    };
    let mut stop = StopReason::MaxNew;
    let mut spec = SpecStats::default();
    let warmup = std::env::var("BENCH_WARMUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1);
    let mut pass_times: Vec<f64> = Vec::new();
    match mode {
        DecodeMode::Speculative(k) => {
            let mut pending_token = sampler.sample(&logits);
            let mut emitted = 0usize;
            while emitted < p.max_new {
                if let Some(why) = emit(pending_token)? {
                    stop = why;
                    break;
                }
                emitted += 1;
                if emitted >= p.max_new {
                    break;
                }
                if !st.can_verify(k) {
                    stop = StopReason::ContextFull;
                    break;
                }
                let hidden = h_prev
                    .as_ref()
                    .expect("speculative prefill provides a hidden state");
                let step = Instant::now();
                let out = model.spec_step(st, pending_token, hidden, k, &mut sampler)?;
                pass_times.push(step.elapsed().as_secs_f64());
                spec.steps += 1;
                spec.drafted += out.drafted;
                spec.accepted += out.accepted.len();
                let mut stopped_while_drafting = false;
                for d in out.accepted {
                    if emitted >= p.max_new {
                        stopped_while_drafting = true;
                        break;
                    }
                    if let Some(why) = emit(d)? {
                        stop = why;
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
        DecodeMode::Greedy => {
            let mut next = sampler.sample(&logits);
            for _ in 0..p.max_new {
                if let Some(why) = emit(next)? {
                    stop = why;
                    break;
                }
                if !st.can_decode() {
                    stop = StopReason::ContextFull;
                    break;
                }
                let step = Instant::now();
                next = model.forward_greedy(&[next], st)?;
                pass_times.push(step.elapsed().as_secs_f64());
            }
        }
        DecodeMode::Sampled => {
            for _ in 0..p.max_new {
                let next = sampler.sample(&logits);
                if let Some(why) = emit(next)? {
                    stop = why;
                    break;
                }
                if !st.can_decode() {
                    stop = StopReason::ContextFull;
                    break;
                }
                let step = Instant::now();
                logits = model.forward(&[next], st)?;
                pass_times.push(step.elapsed().as_secs_f64());
                dump_row(&logits);
            }
        }
    }
    drop(emit);

    Ok(Outcome {
        radix_hit,
        generated,
        stop,
        prefill_secs,
        decode_secs: t1.elapsed().as_secs_f64(),
        prefill_stats: stats0.since(&stats_before),
        decode_stats: model.stats.since(&stats0),
        spec: matches!(mode, DecodeMode::Speculative(_)).then_some(spec),
        passes: PassStats::from_passes(&pass_times, warmup),
    })
}

#[cfg(test)]
mod tests {
    use super::TokenPrinter;

    #[cfg(feature = "cubecl")]
    #[test]
    fn pass_stats_keep_warmup_out_of_the_median() {
        let p = super::PassStats::from_passes(&[100.0, 10.0, 20.0, 30.0], 1);
        assert_eq!(p.warmup_secs, vec![100.0]);
        assert_eq!(p.steady, 3);
        assert!((p.steady_median_secs - 20.0).abs() < 1e-12);
        assert!((p.steady_mean_secs - 20.0).abs() < 1e-12);
        assert!(p.summary().unwrap().contains("warm-up"));
        // More warm-up than passes: nothing steady, still reported.
        let p = super::PassStats::from_passes(&[5.0], 4);
        assert_eq!(p.steady, 0);
        assert!(p.summary().is_some());
    }

    #[test]
    fn token_printer_reassembles_split_chars() {
        let mut p = TokenPrinter::default();
        let mut out = Vec::new();
        for s in ["é", "€", "😀"] {
            for b in s.as_bytes() {
                p.push(std::slice::from_ref(b), &mut out).unwrap();
                assert!(p.tail.len() < 4, "an incomplete char is at most 3 bytes");
            }
        }
        assert_eq!(out, "é€😀".as_bytes());
    }

    #[test]
    fn token_printer_replaces_invalid_bytes_and_keeps_going() {
        let mut p = TokenPrinter::default();
        let mut out = Vec::new();
        p.push(b"ok\xFF", &mut out).unwrap();
        p.push(b"!", &mut out).unwrap();
        assert_eq!(out, "ok\u{FFFD}!".as_bytes());
        assert!(p.tail.is_empty());
    }

    #[test]
    fn drain_utf8_holds_only_incomplete_chars() {
        let mut tail = b"abc\xC3".to_vec(); // \xC3 starts a two-byte character
        assert_eq!(super::drain_utf8(&mut tail), "abc");
        assert_eq!(tail, b"\xC3");
        tail.push(0xA9); // completes é (U+00E9)
        assert_eq!(super::drain_utf8(&mut tail), "\u{E9}");
        assert!(tail.is_empty());
    }

    #[test]
    fn drain_utf8_never_stalls_behind_invalid_bytes() {
        // The server's old take_utf8 kept everything from the first invalid byte
        // onward, so one bad byte held all later text - and stop strings - until
        // generation ended.
        let mut tail = b"ok\xFF hello STOP more".to_vec();
        assert_eq!(super::drain_utf8(&mut tail), "ok\u{FFFD} hello STOP more");
        assert!(tail.is_empty());
        let mut tail = b"\xFF\xFE".to_vec();
        assert_eq!(super::drain_utf8(&mut tail), "\u{FFFD}\u{FFFD}");
        assert!(tail.is_empty());
    }
}
