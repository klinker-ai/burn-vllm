//! CPU dot-kernel microbenchmark for the quantized expert matvecs.
//!
//! End-to-end timings on a shared host move by ~10% between runs, which hides
//! kernel-sized changes. This times one kernel directly over many rows and
//! repeats, so a change can be compared against its own baseline.
//!
//! ```sh
//! RAYON_NUM_THREADS=32 cargo run --release --example cpu_dot_bench
//! ```

#[path = "../src/cpu_moe.rs"]
#[allow(dead_code, clippy::all)]
mod cpu_moe;

#[path = "../src/quant.rs"]
#[allow(dead_code, unused_imports, clippy::all)]
mod quant;
#[path = "../src/threads.rs"]
#[allow(dead_code, clippy::all)]
mod threads;
#[path = "../src/vec.rs"]
#[allow(dead_code, clippy::all)]
mod vec;

use cpu_moe::QuantX;
use lm_loader::GgmlType;
use std::time::Instant;

/// Activation width: a real hidden size, a whole number of 256-blocks.
const COLS: usize = 2048;
/// Tokens dotted per weight row.
const TOKENS: usize = 8;
/// Weight rows per timed pass.
const ROWS: usize = 512;
/// Timed passes; the best and median are reported. `BENCH_REPS` overrides it
/// (useful under perf, where a short run yields too few samples).
const REPS: usize = 30;

/// Small deterministic PRNG, so runs are comparable.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        (self.0 >> 33) as u32
    }

    fn f32(&mut self) -> f32 {
        (self.next() as f32 / u32::MAX as f32) - 0.5
    }
}

fn main() {
    let mut rng = Lcg(0x5eed_1234_5678_9abc);
    // Sixteen token activations, so tile widths 4/8/16 can share one dataset.
    let x: Vec<f32> = (0..16 * COLS).map(|_| rng.f32()).collect();
    let qxs: Vec<QuantX> = (0..16)
        .map(|t| QuantX::from_f32(&x[t * COLS..(t + 1) * COLS]))
        .collect();
    let q8: [&QuantX; 8] = std::array::from_fn(|i| &qxs[i]);
    let mut out = vec![0.0f32; 16 * ROWS];
    let stride = ROWS;

    println!(
        "{:<8} {:>10} {:>12} {:>12} {:>10}",
        "format", "pass", "ns/(row*tok)", "GMAC/s", "rows"
    );
    for ty in [
        GgmlType::Iq2S,
        GgmlType::Iq3S,
        GgmlType::Iq3Xxs,
        GgmlType::Iq4Nl,
    ] {
        let rb = match ty.row_bytes(COLS) {
            Ok(rb) => rb,
            Err(e) => {
                eprintln!("{ty:?}: {e}");
                continue;
            }
        };
        // Random valid blocks; the f16 scale of each block is forced to 1.0 so
        // the timing is not dominated by denormals.
        let mut raw: Vec<u8> = (0..ROWS * rb).map(|_| rng.next() as u8).collect();
        let blocks = ROWS * COLS / ty.block().0;
        let bs = rb / (COLS / ty.block().0);
        for blk in 0..blocks {
            let b = &mut raw[blk * bs..(blk + 1) * bs];
            b[0] = 0x00;
            b[1] = 0x3c; // f16 1.0, little endian
        }

        let reps = std::env::var("BENCH_REPS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(REPS);
        for (label, ntok) in [("multi4", 4usize), ("multi8", 8), ("multi16", 16)] {
            let mut samples: Vec<u128> = Vec::new();
            for rep in 0..reps {
                let started = Instant::now();
                for row in 0..ROWS {
                    let row_raw = &raw[row * rb..(row + 1) * rb];
                    // SAFETY: the destinations are disjoint (stride == ROWS)
                    // and the row is in bounds.
                    unsafe {
                        match ntok {
                            4 => {
                                let q4: [&QuantX; 4] = std::array::from_fn(|i| &qxs[i]);
                                cpu_moe::dot_q8_multi4(
                                    ty,
                                    row_raw,
                                    &q4,
                                    &x,
                                    out.as_mut_ptr().add(row),
                                    stride,
                                );
                            }
                            8 => {
                                cpu_moe::dot_q8_multi8(
                                    ty,
                                    row_raw,
                                    &q8,
                                    &x,
                                    out.as_mut_ptr().add(row),
                                    stride,
                                );
                            }
                            _ => {
                                let q16: [&QuantX; 16] = std::array::from_fn(|i| &qxs[i]);
                                cpu_moe::dot_q8_multi16(
                                    ty,
                                    row_raw,
                                    &q16,
                                    &x,
                                    out.as_mut_ptr().add(row),
                                    stride,
                                );
                            }
                        }
                    }
                }
                let ns = started.elapsed().as_nanos();
                // The first pass warms the caches and the kernel's data.
                if rep > 0 {
                    samples.push(ns);
                }
            }
            samples.sort();
            let median = samples[samples.len() / 2];
            let per_row_tok = median as f64 / (ROWS * ntok) as f64;
            let macs = (ROWS * ntok * COLS) as f64;
            let gmacs = macs / (median as f64 / 1.0e9) / 1.0e9;
            println!(
                "{:<8} {:>10} {:>12.2} {:>12.1} {:>10}",
                format!("{ty:?}"),
                label,
                per_row_tok,
                gmacs,
                ROWS
            );
        }
    }
}
