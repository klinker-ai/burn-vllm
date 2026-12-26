//! Logit dump over a fixed corpus, so two numeric variants of the Bienenelfe
//! forward can be compared (perplexity, top-1 agreement and KL per position).
//!
//! The model returns the last token's logits, and the multi-token kernels only
//! run for a real batch, so each position is predicted from a fresh 16-token
//! window stepping by 4.
//!
//! ```sh
//! RAYON_NUM_THREADS=32 cargo run --release --example bienenelfe_quality -- \
//!     MODEL CORPUS LOGITS.bin [TOKENS]
//! ```
//!
//! Writes the raw little-endian f32 logits of every window (one row of `vocab`
//! values per predicted next token) and prints the windowed perplexity.

#[path = "../src/bienenelfe.rs"]
#[allow(dead_code)]
mod bienenelfe;
#[path = "../src/cpu_moe.rs"]
#[allow(dead_code, clippy::all)]
mod cpu_moe;

#[path = "../src/quant.rs"]
#[allow(dead_code, unused_imports, clippy::all)]
mod quant;
#[path = "../src/threads.rs"]
#[allow(dead_code, clippy::all)]
mod threads;
#[path = "../src/tokenizer.rs"]
#[allow(dead_code, clippy::all)]
mod tokenizer;
#[path = "../src/vec.rs"]
#[allow(dead_code, clippy::all)]
mod vec;

use bienenelfe::{Model, State};
use lm_loader::Gguf;
use std::io::Write;

const DEFAULT_MODEL: &str =
    "/mnt/models/Aleph-Alpha-Bienenelfe-Mini-GGUF/Bienenelfe-Mini-IQ3_XXS.gguf";
/// Window length fed per forward (a real batch, so the multi-token kernels run).
const WINDOW: usize = 16;
/// How far the window advances between predictions.
const STEP: usize = 4;

fn main() -> anyhow::Result<()> {
    let mut args = std::env::args().skip(1);
    let model_path = args.next().unwrap_or_else(|| DEFAULT_MODEL.into());
    let corpus_path = args.next().expect("corpus path");
    let out_path = args.next().expect("logits output path");
    let n_tokens: usize = args.next().and_then(|v| v.parse().ok()).unwrap_or(256);

    let gguf = Gguf::open(&model_path)?;
    let tok = tokenizer::Tokenizer::from_gguf(&gguf)?;
    let text = std::fs::read_to_string(&corpus_path)?;
    let ids = tok.encode(&text)?;
    let ids = &ids[..ids.len().min(n_tokens)];
    anyhow::ensure!(
        ids.len() > WINDOW,
        "corpus tokenizes to {} tokens",
        ids.len()
    );

    let model = Model::new(&gguf)?;
    let mut out = std::io::BufWriter::new(std::fs::File::create(&out_path)?);
    let mut nll = 0.0f64;
    let mut count = 0usize;
    let mut w = 0;
    while w + WINDOW < ids.len() {
        let mut st = State::new(model.config());
        let logits = model.forward(&mut st, &ids[w..w + WINDOW])?;
        let mx = logits.iter().copied().fold(f32::MIN, f32::max) as f64;
        let z: f64 = logits.iter().map(|&l| ((l as f64) - mx).exp()).sum();
        nll -= (logits[ids[w + WINDOW] as usize] as f64) - mx - z.ln();
        count += 1;
        for l in logits {
            out.write_all(&l.to_le_bytes())?;
        }
        w += STEP;
    }
    out.flush()?;
    eprintln!(
        "positions {count} vocab {} perplexity {:.4}",
        model.config().vocab,
        (nll / count as f64).exp()
    );
    Ok(())
}
