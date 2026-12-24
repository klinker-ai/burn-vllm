//! Env-gated real-checkpoint smoke test for F8_E4M3 dequant.
//!
//! F8_E4M3_CHECKPOINT=/path/to/model.gguf cargo test -p lm-loader --test f8_e4m3_checkpoint
//! (a checkpoint carrying raw type 43 tensors, e.g. the AngelSlim Hy4.1-flash
//! GGUF shard-2 files, whose per_layer_token_embd.weight is F8_E4M3).

use std::env;
use std::path::Path;

fn checkpoint() -> Option<lm_loader::Gguf> {
    let Ok(path) = env::var("F8_E4M3_CHECKPOINT") else {
        eprintln!("skipping: F8_E4M3_CHECKPOINT is not set");
        return None;
    };
    Some(lm_loader::Gguf::open(Path::new(&path)).unwrap())
}

#[test]
fn decodes_real_f8_e4m3_tensors() {
    let Some(g) = checkpoint() else {
        return;
    };
    let mut f8: Vec<&lm_loader::TensorInfo> = g
        .tensors
        .values()
        .filter(|t| t.ty == lm_loader::GgmlType::F8E4M3)
        .collect();
    assert!(!f8.is_empty(), "checkpoint has no F8_E4M3 tensors");
    f8.sort_by_key(|t| t.nbytes);
    let (be, bb) = lm_loader::GgmlType::F8E4M3.block();
    for (label, take) in [("smallest", 64usize), ("largest", 4usize)] {
        let t = if label == "smallest" {
            f8[0]
        } else {
            f8[f8.len() - 1]
        };
        let raw = g.bytes(t);
        let row_elems = t.dims[0] as usize;
        let rb = row_elems / be * bb;
        let rows = raw.len() / rb;
        let take = take.min(rows);
        let mut out = vec![0f32; row_elems];
        let mut gmin = f32::INFINITY;
        let mut gmax = f32::NEG_INFINITY;
        let mut nans = 0usize;
        let mut nonzero = 0usize;
        for r in 0..take {
            lm_loader::dequant(
                lm_loader::GgmlType::F8E4M3,
                &raw[r * rb..(r + 1) * rb],
                &mut out,
            )
            .unwrap();
            for &v in out.iter() {
                if v.is_nan() {
                    nans += 1;
                    continue;
                }
                assert!(
                    v.is_finite() && v.abs() <= 448.0,
                    "{label} row {r} of {} value {v} outside the E4M3 range",
                    t.name
                );
                gmin = gmin.min(v);
                gmax = gmax.max(v);
                if v != 0.0 {
                    nonzero += 1;
                }
            }
        }
        eprintln!(
            "{label} {} rows={rows} decoded={take} range=[{gmin}, {gmax}] nans={nans} nonzero={nonzero}",
            t.name
        );
        assert!(nonzero > 0, "{label} {} has nonzero values", t.name);
    }
}
