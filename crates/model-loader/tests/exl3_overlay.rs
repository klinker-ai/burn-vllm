//! Real-weight checks of an EXL3 overlay against its base checkpoint.
//!
//! Gated on both `EXL3_OVERLAY` (the overlay directory) and `NEMOCHONK_DIR`
//! (the base checkpoint directory), so CI runs it as a no-op with no weights:
//!
//! ```text
//! EXL3_OVERLAY=/mnt/models/TandemLLM-NemoChonk-EXL3-H2-MXFP4 \
//! NEMOCHONK_DIR=/mnt/models-3/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-Preview \
//!   cargo test -p lm-loader --test exl3_overlay -- --nocapture
//! ```

use std::collections::BTreeMap;
use std::env;
use std::path::{Path, PathBuf};

use lm_loader::models::nemochonk::INDEX_FILE;
use lm_loader::safetensors::{Dtype, SafeTensors};
use lm_loader::{Exl3Tensor, OverlayCheckpoint, ShardedSafeTensors};

fn dirs() -> Option<(PathBuf, PathBuf)> {
    let overlay = env::var_os("EXL3_OVERLAY")?;
    let base = env::var_os("NEMOCHONK_DIR")?;
    Some((PathBuf::from(overlay), PathBuf::from(base)))
}

/// Every `*.safetensors` file in the overlay directory, sorted by name.
fn overlay_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|entry| {
            let path = entry.unwrap().path();
            (path.extension().is_some_and(|e| e == "safetensors")).then_some(path)
        })
        .collect();
    files.sort();
    files
}

/// A base tensor as f32 (the NemoChonk trunk is BF16).
fn base_f32(base: &ShardedSafeTensors, name: &str) -> Option<(Vec<usize>, Vec<f32>)> {
    let t = base.tensor(name)?;
    let data = match t.dtype {
        Dtype::F32 => t
            .data
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        Dtype::BF16 => t
            .data
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect(),
        other => panic!("{name}: unsupported base dtype {other:?}"),
    };
    Some((t.shape.to_vec(), data))
}

/// One EXL3 group: bit width, `k`, `n` and the overlay file that stores it.
#[derive(Clone, Copy)]
struct Group {
    bits: usize,
    k: usize,
    n: usize,
    file: usize,
}

/// Every EXL3 group in every overlay shard, including a prefix stored twice
/// (the output head is both 6-bit in the trunk file and 5-bit in its own file).
fn groups(files: &[PathBuf]) -> Vec<(String, Group)> {
    let mut out = Vec::new();
    for (file, path) in files.iter().enumerate() {
        let shard = SafeTensors::open(path).unwrap();
        for tensor in shard.tensors() {
            let Some(prefix) = tensor.name.strip_suffix(".trellis") else {
                continue;
            };
            let shape = &tensor.shape;
            assert_eq!(shape.len(), 3, "{prefix}: trellis is rank 3");
            out.push((
                prefix.to_string(),
                Group {
                    bits: shape[2] / 16,
                    k: shape[0] * 16,
                    n: shape[1] * 16,
                    file,
                },
            ));
        }
    }
    out
}

#[test]
fn every_exl3_group_replaces_a_base_weight_of_the_same_shape() {
    let Some((overlay_dir, base_dir)) = dirs() else {
        eprintln!("skipping: EXL3_OVERLAY / NEMOCHONK_DIR are not both set");
        return;
    };
    let base = ShardedSafeTensors::open_with_index(&base_dir, INDEX_FILE).unwrap();
    let groups = groups(&overlay_files(&overlay_dir));
    assert!(!groups.is_empty(), "no EXL3 groups in the overlay");

    let mut unmatched = Vec::new();
    for (prefix, group) in &groups {
        let (k, n) = (group.k, group.n);
        match base_f32(&base, &format!("{prefix}.weight")) {
            Some((shape, _)) if shape == [n, k] => {}
            Some((shape, _)) => panic!("{prefix}: base shape {shape:?} is not [{n}, {k}]"),
            None => unmatched.push(prefix.clone()),
        }
    }
    assert!(
        unmatched.is_empty(),
        "overlay groups with no base tensor: {unmatched:?}"
    );
    let mut bits = BTreeMap::new();
    for (_, group) in &groups {
        *bits.entry(group.bits).or_insert(0usize) += 1;
    }
    eprintln!(
        "{} EXL3 groups replace base weights ({bits:?} by bit width)",
        groups.len()
    );
}

/// Relative Frobenius error and cosine of a decoded EXL3 block against the
/// base weight (both `[n, k]`).
fn compare(label: &str, decoded: &[f32], base: &[f32], k: usize, n: usize, bits: usize) {
    let mut dot = 0.0f64;
    let mut nd = 0.0f64;
    let mut nb = 0.0f64;
    let mut err = 0.0f64;
    for r in 0..n {
        for c in 0..k {
            let a = f64::from(decoded[r * k + c]);
            let b = f64::from(base[r * k + c]);
            dot += a * b;
            nd += a * a;
            nb += b * b;
            err += (a - b) * (a - b);
        }
    }
    let rel = (err / nb).sqrt();
    let cosine = dot / (nd.sqrt() * nb.sqrt());
    eprintln!("{label:<44} bits={bits} k={k:<5} n={n:<6} rel_fro={rel:.4e} cosine={cosine:.6}");
    assert!(cosine > 0.98, "{label}: cosine {cosine} too low");
    assert!(rel < 0.3, "{label}: relative error {rel} too high");
}

/// Decodes the full linear, or a 128x128 top-left block of it when it is large.
/// Tiles are independent tail-biting streams and 16 divides the Hadamard block
/// size, so a block of whole tiles is a valid EXL3 tensor.
fn decode_sampled(tensor: &Exl3Tensor<'_>) -> (Vec<f32>, usize, usize) {
    const MAX: usize = 32_000_000;
    if tensor.k * tensor.n <= MAX {
        let mut out = vec![0.0f32; tensor.k * tensor.n];
        tensor.dequantize_transposed(&mut out).unwrap();
        return (out, tensor.k, tensor.n);
    }
    let (tile_rows, tile_cols) = (8, 8);
    let tile_bytes = 16 * tensor.bits * 2;
    let tiles_n = tensor.n / 16;
    let mut trellis = Vec::with_capacity(tile_rows * tile_cols * tile_bytes);
    for i in 0..tile_rows {
        for j in 0..tile_cols {
            let start = (i * tiles_n + j) * tile_bytes;
            trellis.extend_from_slice(&tensor.trellis[start..start + tile_bytes]);
        }
    }
    let (k, n) = (tile_rows * 16, tile_cols * 16);
    let sub = Exl3Tensor {
        trellis: &trellis,
        suh: tensor.suh[..k].to_vec(),
        svh: tensor.svh[..n].to_vec(),
        k,
        n,
        bits: tensor.bits,
        codebook: tensor.codebook,
    };
    let mut out = vec![0.0f32; k * n];
    sub.dequantize_transposed(&mut out).unwrap();
    (out, k, n)
}

#[test]
fn decoded_projections_track_the_base_weights() {
    let Some((overlay_dir, base_dir)) = dirs() else {
        eprintln!("skipping: EXL3_OVERLAY / NEMOCHONK_DIR are not both set");
        return;
    };
    let base = ShardedSafeTensors::open_with_index(&base_dir, INDEX_FILE).unwrap();
    let files = overlay_files(&overlay_dir);
    let groups = groups(&files);

    // The smallest group at each bit width, plus one 4-bit attention
    // projection, so both a tiny and a full-width linear are decoded.
    let mut smallest: BTreeMap<usize, usize> = BTreeMap::new();
    for (i, (_, group)) in groups.iter().enumerate() {
        let size = group.k * group.n;
        let replace = smallest
            .get(&group.bits)
            .is_none_or(|best| size < groups[*best].1.k * groups[*best].1.n);
        if replace {
            smallest.insert(group.bits, i);
        }
    }
    if let Some(i) = groups
        .iter()
        .position(|(prefix, g)| g.bits == 4 && prefix.contains("attention."))
    {
        smallest.insert(4, i);
    }

    let shards: Vec<SafeTensors> = files
        .iter()
        .map(|p| SafeTensors::open(p).unwrap())
        .collect();
    for (bits, i) in smallest {
        let (prefix, group) = &groups[i];
        assert_eq!(group.bits, bits);
        let tensor = Exl3Tensor::from_shard(&shards[group.file], prefix).unwrap();
        assert_eq!(
            (tensor.bits, tensor.k, tensor.n),
            (group.bits, group.k, group.n)
        );

        let (decoded, k, n) = decode_sampled(&tensor);
        let (_, base_w) = base_f32(&base, &format!("{prefix}.weight")).unwrap();
        let mut base_block = vec![0.0f32; k * n];
        for r in 0..n {
            for c in 0..k {
                base_block[r * k + c] = base_w[r * group.k + c];
            }
        }
        compare(prefix, &decoded, &base_block, k, n, bits);
    }
}

#[test]
fn overlay_resolves_projection_prefixes() {
    let Some((overlay_dir, base_dir)) = dirs() else {
        eprintln!("skipping: EXL3_OVERLAY / NEMOCHONK_DIR are not both set");
        return;
    };
    let files = overlay_files(&overlay_dir);
    let reader = OverlayCheckpoint::open(&base_dir, INDEX_FILE, &files).unwrap();
    let groups = groups(&files);
    let (prefix, group) = &groups[0];
    assert!(reader.has_exl3(prefix));
    let decoded = reader.exl3_f32(prefix, group.k * group.n).unwrap().unwrap();
    assert_eq!(decoded.len(), group.k * group.n);
    assert!(decoded.iter().all(|v| v.is_finite()));
    // A base-only tensor still resolves through the same overlay reader.
    assert!(reader.tensor("tok_embeddings.weight").is_some());
}
