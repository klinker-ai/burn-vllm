//! Env-gated real-checkpoint smoke test for Q2_0 dequant.
//!
//! Q2_0_CHECKPOINT=/path/to/model.gguf cargo test -p lm-loader --test q2_0_checkpoint
//! (a checkpoint carrying raw type 42 tensors, e.g. an unsloth UD mix).

use std::env;
use std::path::Path;

fn checkpoint() -> Option<lm_loader::Gguf> {
    let Ok(path) = env::var("Q2_0_CHECKPOINT") else {
        eprintln!("skipping: Q2_0_CHECKPOINT is not set");
        return None;
    };
    Some(lm_loader::Gguf::open(Path::new(&path)).unwrap())
}

#[test]
fn decodes_real_q2_0_tensors() {
    let Some(g) = checkpoint() else {
        return;
    };
    let mut q2_0: Vec<&lm_loader::TensorInfo> = g
        .tensors
        .values()
        .filter(|t| t.ty == lm_loader::GgmlType::Q2_0)
        .collect();
    assert!(!q2_0.is_empty(), "checkpoint has no Q2_0 tensors");
    q2_0.sort_by_key(|t| t.nbytes);
    let (be, bb) = lm_loader::GgmlType::Q2_0.block();
    for (label, take) in [("smallest", 64usize), ("largest", 4usize)] {
        let t = if label == "smallest" {
            q2_0[0]
        } else {
            q2_0[q2_0.len() - 1]
        };
        let raw = g.bytes(t);
        let row_elems = t.dims[0] as usize;
        let rb = row_elems / be * bb;
        let rows = raw.len() / rb;
        let take = take.min(rows);
        let mut out = vec![0f32; row_elems];
        let mut gmin = f32::INFINITY;
        let mut gmax = f32::NEG_INFINITY;
        for r in 0..take {
            lm_loader::dequant(
                lm_loader::GgmlType::Q2_0,
                &raw[r * rb..(r + 1) * rb],
                &mut out,
            )
            .unwrap();
            assert!(
                out.iter().all(|v| v.is_finite()),
                "{label} row {r} of {} not finite",
                t.name
            );
            for &v in out.iter() {
                gmin = gmin.min(v);
                gmax = gmax.max(v);
            }
        }
        eprintln!(
            "{label} {} rows={rows} decoded={take} range=[{gmin}, {gmax}]",
            t.name
        );
        assert!(
            gmin < 0.0 && gmax > 0.0,
            "{label} {} has both signs",
            t.name
        );
        assert!(gmax < 1e4, "{label} {} range sane", t.name);
    }
}
