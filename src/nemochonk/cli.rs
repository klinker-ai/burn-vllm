//! Command-line entry point for NemoChonk checkpoint directories (C9 owner).
//!
//! A NemoChonk checkpoint is a directory (`params.json` plus the consolidated
//! safetensors index), not a GGUF, so `main` checks [`is_checkpoint`] before
//! opening the GGUF and routes the directory here. Generation reuses the shared
//! CLI flags: `--prompt`, `-n`, `--ctx`, `--chunk`, the sampling flags and
//! `--serve`.
//!
//! Prompt token ids come from `NEMO_PROMPT_IDS` when set, otherwise the text
//! is encoded with `--tokenizer` (Hugging Face or Tekken JSON), otherwise with
//! the checkpoint's own `tekken.json`; with none of those the model still runs
//! end to end and prints token ids.

use std::io::Write;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use lm_loader::models::nemochonk::INDEX_FILE;

use crate::sampler::SamplingMode;
use crate::{Cli, CpuAdapter, cpu_options, generate, sampler, server, tokenizer};

use super::model::NemoSpec;
use super::mtp::{SpecTarget, spec_cycle};
use super::{NemoModel, NemoState};

/// Whether `path` is a NemoChonk checkpoint directory: `params.json` plus the
/// consolidated safetensors index. `main` checks this before any GGUF open, so
/// a checkpoint directory never reaches the GGUF loader.
pub fn is_checkpoint(path: &Path) -> bool {
    path.is_dir() && path.join("params.json").is_file() && path.join(INDEX_FILE).is_file()
}

/// Whether an open GGUF is a NemoChonk checkpoint.
pub fn is_gguf_checkpoint(gguf: &lm_loader::Gguf) -> Result<bool> {
    Ok(gguf.architecture()? == lm_loader::GGUF_ARCH)
}

/// The checkpoint tokenizer: `--tokenizer` wins (Hugging Face or Tekken JSON,
/// auto-detected), then the checkpoint's own `tekken.json`; `None` when the
/// checkpoint carries neither.
fn load_tokenizer(
    dir: &Path,
    tokenizer_flag: Option<&Path>,
) -> Result<Option<tokenizer::Tokenizer>> {
    if let Some(path) = tokenizer_flag {
        return Ok(Some(tokenizer::Tokenizer::from_hf_json(path)?));
    }
    let tekken = dir.join("tekken.json");
    if tekken.is_file() {
        return Ok(Some(tokenizer::Tokenizer::from_tekken_json(&tekken)?));
    }
    Ok(None)
}

/// Prompt token ids: `NEMO_PROMPT_IDS` wins (the other CPU paths' escape hatch),
/// otherwise the text is encoded with the loaded tokenizer.
fn prompt_ids(tok: Option<&tokenizer::Tokenizer>, text: &str) -> Result<Vec<u32>> {
    let env = std::env::var("NEMO_PROMPT_IDS").ok();
    prompt_ids_from(env.as_deref(), tok, text)
}

fn prompt_ids_from(
    ids: Option<&str>,
    tok: Option<&tokenizer::Tokenizer>,
    text: &str,
) -> Result<Vec<u32>> {
    if let Some(ids) = ids {
        // Empty entries (e.g. a trailing comma) are tolerated; anything else
        // that does not parse is an error, not a silently dropped token.
        return ids
            .split(',')
            .filter(|t| !t.trim().is_empty())
            .map(|t| {
                t.trim()
                    .parse::<u32>()
                    .with_context(|| format!("nemochonk: bad NEMO_PROMPT_IDS entry {t:?}"))
            })
            .collect();
    }
    let tok = tok.context(
        "nemochonk: no tokenizer found; pass --tokenizer <tokenizer.json> or set NEMO_PROMPT_IDS",
    )?;
    tok.encode(text)
}

/// Runs a NemoChonk checkpoint directory: prefill then sampled decode, or the
/// OpenAI-compatible server with `--serve`.
pub fn run(args: &Cli) -> Result<()> {
    let dir = args
        .model
        .as_deref()
        .context("nemochonk: --model <checkpoint dir> is required")?;
    let model = NemoModel::load(dir)?;
    let tok = load_tokenizer(dir, args.tokenizer.as_deref())?;
    run_model(args, model, tok)
}

/// Runs a NemoChonk GGUF. `--tokenizer` wins (Hugging Face or Tekken JSON,
/// auto-detected) for GGUFs whose embedded pre-tokenizer is not recognized;
/// otherwise the file's own tokenizer is used (`NEMO_PROMPT_IDS` still
/// overrides the prompt text).
pub fn run_gguf(args: &Cli, gguf: lm_loader::Gguf) -> Result<()> {
    let model = NemoModel::load_gguf(&gguf)?;
    let tok = Some(match args.tokenizer.as_deref() {
        Some(path) => tokenizer::Tokenizer::from_hf_json(path)?,
        None => tokenizer::Tokenizer::from_gguf(&gguf)?,
    });
    // The model and tokenizer own everything they read; release the file
    // mapping so its pages leave RSS before generation instead of staying
    // resident for the whole run.
    drop(gguf);
    run_model(args, model, tok)
}

fn run_model(args: &Cli, mut model: NemoModel, tok: Option<tokenizer::Tokenizer>) -> Result<()> {
    let cfg = model.cfg.clone();
    eprintln!(
        "nemochonk CPU: {} slots, dim {}, {} heads x {}, vocab {}",
        cfg.n_layers, cfg.dim, cfg.n_heads, cfg.head_dim, cfg.vocab
    );

    if let Some(addr) = args.serve {
        if args.mtp > 0 {
            eprintln!("warning: --mtp is not wired into the server path; serving plain decode");
        }
        let tok = tok.context(
            "nemochonk: --serve needs a tokenizer; pass --tokenizer <tokenizer.json> or add \
             tekken.json to the checkpoint",
        )?;
        // The server calls the runner through `&self`; the decoder needs
        // `&mut`, so the model is interior-mutable on the one engine thread.
        return server::serve_cpu(
            CpuAdapter {
                model: std::cell::RefCell::new(model),
                new_state: |m: &std::cell::RefCell<NemoModel>| {
                    NemoState::new(&m.borrow().cfg).expect("nemochonk: state for a loaded model")
                },
                prefill: |m, st, chunk| m.borrow_mut().forward(st, chunk),
                decode: |m, st, t| m.borrow_mut().forward(st, &[t]),
            },
            tok,
            cpu_options(args, addr, "burn-vllm-nemochonk"),
        );
    }

    let mut sampler = sampler::Sampler::new(args.sampling());
    let stop: Vec<u32> = tok.iter().map(|t| t.eos).collect();
    for raw_prompt in &args.prompts {
        let prompt = prompt_ids(tok.as_ref(), raw_prompt)?;
        ensure!(!prompt.is_empty(), "nemochonk: empty prompt");
        let mut st = NemoState::new(&cfg)?;
        let mut printer = generate::TokenPrinter::default();

        // `--mtp K` drafts up to K tokens, but never more than the depth the
        // MTP head was trained for. The speculative loop is greedy-only.
        let spec_depth = if args.mtp == 0 {
            None
        } else if !model.has_mtp() {
            eprintln!(
                "warning: --mtp needs the checkpoint's MTP head (MTP weights and \
                 mtp_depth > 0); decoding plainly"
            );
            None
        } else if sampler.mode() != SamplingMode::Greedy {
            eprintln!(
                "warning: --mtp speculative decode is greedy-only; decoding plainly with \
                 sampling (use --temp 0 or --top-k 1)"
            );
            None
        } else {
            Some(args.mtp.min(cfg.mtp_depth))
        };

        let started = Instant::now();
        let sampling = crate::core::stats::sampling();
        let mut logits = Vec::new();
        let mut spec = None;
        let mut st = Some(st);
        if let Some(depth) = spec_depth {
            let mut mtp = model.mtp_state(depth).expect("checked has_mtp above");
            let (hidden, l) = model.prefill_spec(
                st.as_mut().expect("state is not taken yet"),
                &mut mtp,
                &prompt,
                args.chunk.max(1),
            )?;
            logits = l;
            spec = Some((
                NemoSpec::new(
                    &mut model,
                    st.take().expect("state is not taken yet"),
                    hidden,
                    &prompt,
                )?,
                mtp,
            ));
        } else {
            let st = st.as_mut().expect("state is not taken yet");
            let all = std::env::var_os("NEMO_LOGITS_ALL").is_some();
            let chunks = prompt.len().div_ceil(args.chunk.max(1));
            for (i, chunk) in prompt.chunks(args.chunk.max(1)).enumerate() {
                if all {
                    // Every prompt position, for a teacher-forced logits dump.
                    let rows = model.forward_hidden_all(st, chunk)?;
                    for row in rows.chunks(cfg.dim) {
                        dump_logits(&model.logits(row)?);
                    }
                    logits = model.logits(&rows[rows.len() - cfg.dim..])?;
                } else if i + 1 == chunks {
                    // Only the last chunk's logits are read or dumped; the head
                    // over the earlier chunks was a full weight pass per chunk.
                    logits = model.forward(st, chunk)?;
                } else {
                    model.forward_hidden(st, chunk)?;
                }
            }
        }
        if std::env::var_os("NEMO_LOGITS_ALL").is_none() {
            dump_logits(&logits);
        }
        let prefill = started.elapsed();

        let decode = Instant::now();
        let mut generated = 0usize;
        match spec {
            Some((mut target, mut mtp)) => {
                let depth = spec_depth.expect("speculative decode has a depth");
                let limit = args.ctx.min(cfg.max_pos);
                let mut pending = sampler.sample(&logits);
                let mut can_spec = true;
                while generated < args.n {
                    if stop.contains(&pending) {
                        break;
                    }
                    print_token(tok.as_ref(), &mut printer, pending)?;
                    generated += 1;
                    if generated >= args.n {
                        break;
                    }
                    if can_spec && target.pos() + depth + 1 <= limit {
                        let cycle = spec_cycle(&mut target, &mut mtp, pending)?;
                        let last = cycle.tokens.len() - 1;
                        pending = cycle.tokens[last];
                        let mut stop_cycle = false;
                        for &t in &cycle.tokens[1..last] {
                            if stop.contains(&t) {
                                stop_cycle = true;
                                break;
                            }
                            print_token(tok.as_ref(), &mut printer, t)?;
                            generated += 1;
                            if generated >= args.n {
                                stop_cycle = true;
                                break;
                            }
                        }
                        if stop_cycle {
                            break;
                        }
                    } else if target.pos() < limit {
                        // No room for a full window: finish plainly. The MTP
                        // caches stop advancing, so no further draft runs.
                        can_spec = false;
                        let v = target.verify(&[pending])?;
                        pending = v.greedy[0];
                    } else {
                        eprintln!("nemochonk: context limit {} reached", args.ctx);
                        break;
                    }
                }
            }
            None => {
                let st = st.as_mut().expect("plain decode keeps its state");
                // Same limit as the speculative path: never decode past the
                // model's maximum position, whatever --ctx says.
                let limit = args.ctx.min(cfg.max_pos);
                for _ in 0..args.n {
                    if st.pos >= limit {
                        eprintln!("nemochonk: context limit {} reached", limit);
                        break;
                    }
                    let next = sampler.sample(&logits);
                    if stop.contains(&next) {
                        break;
                    }
                    print_token(tok.as_ref(), &mut printer, next)?;
                    generated += 1;
                    logits = model.forward(st, &[next])?;
                    dump_logits(&logits);
                }
            }
        }
        println!();
        let decode_secs = decode.elapsed().as_secs_f64();
        eprintln!(
            "prefill: {} tok in {:.2}s ({:.1} tok/s) | decode: {} tok in {:.2}s ({:.2} tok/s)",
            prompt.len(),
            prefill.as_secs_f64(),
            prompt.len() as f64 / prefill.as_secs_f64().max(1e-9),
            generated,
            decode_secs,
            generated as f64 / decode_secs.max(1e-9),
        );
        crate::core::stats::report(started.elapsed(), sampling);
    }
    Ok(())
}

/// Appends next-token logits to `$NEMO_LOGITS` as raw little-endian f32 (the
/// format the L2 harness reads); a no-op when the variable is unset.
/// Appends next-token logits to `$NEMO_LOGITS` as raw little-endian f32 (the
/// format the L2 harness reads); a no-op when the variable is unset, and
/// open/write failures are reported on stderr rather than swallowed.
fn dump_logits(logits: &[f32]) {
    let Some(path) = std::env::var_os("NEMO_LOGITS") else {
        return;
    };
    let mut f = match std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
    {
        Ok(f) => f,
        Err(e) => {
            eprintln!("nemochonk: cannot open {}: {e}", path.to_string_lossy());
            return;
        }
    };
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    if let Err(e) = f.write_all(&bytes) {
        eprintln!("nemochonk: cannot write {}: {e}", path.to_string_lossy());
    }
}

/// Prints one generated token: its bytes through the tokenizer, or the id.
fn print_token(
    tok: Option<&tokenizer::Tokenizer>,
    printer: &mut generate::TokenPrinter,
    next: u32,
) -> Result<()> {
    match tok {
        Some(t) => Ok(printer.push(&t.token_bytes(next), &mut std::io::stdout())?),
        None => {
            print!("{next} ");
            std::io::stdout().flush()?;
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_checkpoint_directories() {
        let dir = std::env::temp_dir().join(format!(
            "nemochonk-cli-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(
            !is_checkpoint(&dir),
            "an empty directory is not a checkpoint"
        );
        std::fs::write(dir.join("params.json"), "{}").unwrap();
        assert!(
            !is_checkpoint(&dir),
            "params.json alone is not a checkpoint"
        );
        std::fs::write(dir.join(INDEX_FILE), "{}").unwrap();
        assert!(is_checkpoint(&dir), "params.json + index is a checkpoint");
        assert!(
            !is_checkpoint(&dir.join("params.json")),
            "a file is never a checkpoint"
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn prompt_ids_prefer_the_environment() {
        assert_eq!(
            prompt_ids_from(Some("1, 2,3"), None, "ignored").unwrap(),
            [1, 2, 3]
        );
        assert!(prompt_ids_from(None, None, "text").is_err());
    }

    #[test]
    fn prompt_ids_reject_bad_entries() {
        assert!(prompt_ids_from(Some("1,x,3"), None, "ignored").is_err());
        // A trailing comma is tolerated, garbage is not.
        assert_eq!(
            prompt_ids_from(Some("1,2,"), None, "ignored").unwrap(),
            [1, 2]
        );
    }

    #[test]
    fn load_tokenizer_without_any_tokenizer_is_none() {
        let dir = std::env::temp_dir().join(format!("nemochonk-cli-tok-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert!(load_tokenizer(&dir, None).unwrap().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// The real recipient checkpoint, when present (same skip pattern as the
    /// tekken tests in `tokenizer.rs`).
    const TEKKEN_CHECKPOINT: &str = "/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview";

    #[test]
    fn load_tokenizer_reads_the_checkpoint_tekken() {
        let dir = Path::new(TEKKEN_CHECKPOINT);
        let tekken = dir.join("tekken.json");
        if !tekken.is_file() {
            eprintln!("skipping: {TEKKEN_CHECKPOINT} not present");
            return;
        }
        // The checkpoint's own tekken.json is picked up without any flag.
        let tok = load_tokenizer(dir, None)
            .unwrap()
            .expect("checkpoint tekken.json loads");
        assert_eq!(tok.eos, 2);
        // Round-trip: the piece bytes decode back to the input text.
        let ids = tok.encode("Hello").unwrap();
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| tok.token_bytes(i)).collect();
        assert_eq!(bytes, b"Hello");
        // The flag still wins, and from_hf_json auto-detects the tekken layout.
        let flagged = load_tokenizer(dir, Some(&tekken))
            .unwrap()
            .expect("--tokenizer tekken.json loads");
        assert_eq!(flagged.eos, 2);
    }
}
