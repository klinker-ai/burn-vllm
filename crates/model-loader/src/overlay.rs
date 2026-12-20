//! Overlay checkpoints: an ordered set of safetensors files layered over a
//! base checkpoint.
//!
//! A lookup is overlay-first: the first overlay shard holding the name wins,
//! then the base checkpoint. An EXL3-quantized linear is stored as a group
//! (`<prefix>.trellis`, `.suh`, `.svh` and a codebook marker), so a projection
//! prefix is resolved as a group rather than through one tensor name.

use std::path::{Path, PathBuf};

use crate::error::Result;
use crate::exl3::Exl3Tensor;
use crate::safetensors::{SafeTensors, ShardedSafeTensors, TensorView};

/// A base checkpoint with zero or more overlay shards in precedence order.
pub struct OverlayCheckpoint {
    base: ShardedSafeTensors,
    overlays: Vec<SafeTensors>,
}

impl OverlayCheckpoint {
    /// A checkpoint with no overlay.
    pub fn new(base: ShardedSafeTensors) -> Self {
        Self {
            base,
            overlays: Vec::new(),
        }
    }

    /// Open the base checkpoint through `index_file` and layer `overlays` on
    /// top of it. Earlier overlay files take precedence over later ones.
    pub fn open(base_dir: &Path, index_file: &str, overlays: &[PathBuf]) -> Result<Self> {
        let base = ShardedSafeTensors::open_with_index(base_dir, index_file)?;
        let overlays = overlays
            .iter()
            .map(|path| SafeTensors::open(path))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { base, overlays })
    }

    /// The base checkpoint.
    pub fn base(&self) -> &ShardedSafeTensors {
        &self.base
    }

    /// Overlay shards in precedence order.
    pub fn overlays(&self) -> &[SafeTensors] {
        &self.overlays
    }

    /// The first overlay tensor named `name`, else the base tensor.
    pub fn tensor(&self, name: &str) -> Option<TensorView<'_>> {
        self.overlays
            .iter()
            .find_map(|shard| shard.tensor(name))
            .or_else(|| self.base.tensor(name))
    }

    /// The EXL3 group stored under `prefix`, if any overlay shard holds its
    /// trellis. A malformed group is an error, not an absent group.
    pub fn exl3(&self, prefix: &str) -> Result<Option<Exl3Tensor<'_>>> {
        let trellis = format!("{prefix}.trellis");
        let Some(shard) = self
            .overlays
            .iter()
            .find(|shard| shard.tensor(&trellis).is_some())
        else {
            return Ok(None);
        };
        Exl3Tensor::from_shard(shard, prefix).map(Some)
    }

    /// Whether `prefix` is replaced by an EXL3 group.
    pub fn has_exl3(&self, prefix: &str) -> bool {
        let trellis = format!("{prefix}.trellis");
        self.overlays
            .iter()
            .any(|shard| shard.tensor(&trellis).is_some())
    }

    /// The EXL3 linear stored under `prefix`, decoded to `[rows, cols]` f32 in
    /// the Hugging Face `.weight` layout, when an overlay shard has the group.
    pub fn exl3_f32(&self, prefix: &str, expect: usize) -> Result<Option<Vec<f32>>> {
        let Some(tensor) = self.exl3(prefix)? else {
            return Ok(None);
        };
        if tensor.k * tensor.n != expect {
            return Err(crate::Exl3Error(format!(
                "{prefix}: {}x{} values do not match the expected {expect}",
                tensor.k, tensor.n
            ))
            .into());
        }
        let mut out = vec![0.0f32; expect];
        tensor.dequantize_transposed(&mut out)?;
        Ok(Some(out))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    use crate::exl3::{Codebook, dequantize_linear};

    /// Builds a safetensors file from (name, dtype, shape, raw bytes) entries.
    fn st_bytes(entries: &[(&str, &str, &[usize], &[u8])]) -> Vec<u8> {
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for (name, dtype, shape, raw) in entries {
            let start = data.len();
            data.extend_from_slice(raw);
            header.insert(
                (*name).to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [start, data.len()],
                }),
            );
        }
        let header = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(&header);
        file.extend_from_slice(&data);
        file
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn f16_bytes(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
            .collect()
    }

    fn i32_bytes(value: i32) -> Vec<u8> {
        value.to_le_bytes().to_vec()
    }

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(label: &str) -> Self {
            let dir = std::env::temp_dir()
                .join(format!("lm-loader-overlay-{label}-{}", std::process::id()));
            let _ = fs::remove_dir_all(&dir);
            fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// A base directory with `a.weight`, `b.weight` and `c.weight` in one shard.
    fn base_dir(label: &str) -> TempDir {
        let dir = TempDir::new(label);
        fs::write(
            dir.path().join("base.safetensors"),
            st_bytes(&[
                ("a.weight", "BF16", &[2], &[0x80, 0x3f, 0x00, 0x40]),
                ("b.weight", "F32", &[2], &f32_bytes(&[1.0, 2.0])),
                ("c.weight", "F32", &[2], &f32_bytes(&[3.0, 4.0])),
            ]),
        )
        .unwrap();
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::json!({
                "weight_map": {
                    "a.weight": "base.safetensors",
                    "b.weight": "base.safetensors",
                    "c.weight": "base.safetensors",
                },
            })
            .to_string(),
        )
        .unwrap();
        dir
    }

    const INDEX: &str = "model.safetensors.index.json";

    #[test]
    fn overlay_tensors_shadow_the_base_and_keep_order() {
        let dir = base_dir("precedence");
        let first = dir.path().join("first.safetensors");
        fs::write(
            &first,
            st_bytes(&[("b.weight", "F32", &[2], &f32_bytes(&[10.0, 20.0]))]),
        )
        .unwrap();
        let second = dir.path().join("second.safetensors");
        fs::write(
            &second,
            st_bytes(&[("b.weight", "F32", &[2], &f32_bytes(&[30.0, 40.0]))]),
        )
        .unwrap();

        let reader = OverlayCheckpoint::open(dir.path(), INDEX, &[first, second]).unwrap();

        // Overlay-first, and the earlier overlay file wins.
        assert_eq!(
            reader.tensor("b.weight").unwrap().data,
            f32_bytes(&[10.0, 20.0])
        );
        // Base-only names still resolve.
        assert_eq!(
            reader.tensor("c.weight").unwrap().data,
            f32_bytes(&[3.0, 4.0])
        );
        assert_eq!(
            reader.tensor("a.weight").unwrap().dtype,
            crate::safetensors::Dtype::BF16
        );
        assert!(reader.tensor("missing.weight").is_none());
        assert_eq!(reader.overlays().len(), 2);
    }

    #[test]
    fn no_overlay_is_a_plain_base_lookup() {
        let dir = base_dir("empty");
        let reader = OverlayCheckpoint::open(dir.path(), INDEX, &[]).unwrap();
        assert_eq!(
            reader.tensor("b.weight").unwrap().data,
            f32_bytes(&[1.0, 2.0])
        );
        assert!(reader.overlays().is_empty());
        assert!(!reader.has_exl3("b"));
        assert!(reader.exl3("b").unwrap().is_none());
    }

    /// A synthetic 128x128 3-bit EXL3 group named `d`.
    fn write_exl3(dir: &Path, prefix: &str, bits: usize) -> (Vec<u8>, Vec<f32>, Vec<f32>) {
        let (k, n) = (128, 128);
        let tile_bytes = 16 * bits * 2;
        let trellis: Vec<u8> = (0..k / 16 * n / 16 * tile_bytes)
            .map(|i| (i.wrapping_mul(37) % 251) as u8)
            .collect();
        let suh: Vec<f32> = (0..k).map(|i| 0.5 + (i % 7) as f32 * 0.1).collect();
        let svh: Vec<f32> = (0..n).map(|i| 0.25 + (i % 5) as f32 * 0.2).collect();
        fs::write(
            dir.join("overlay.safetensors"),
            st_bytes(&[
                (
                    &format!("{prefix}.trellis"),
                    "I16",
                    &[k / 16, n / 16, 16 * bits],
                    &trellis,
                ),
                (&format!("{prefix}.suh"), "F16", &[k], &f16_bytes(&suh)),
                (&format!("{prefix}.svh"), "F16", &[n], &f16_bytes(&svh)),
                (&format!("{prefix}.mul1"), "I32", &[], &i32_bytes(0)),
            ]),
        )
        .unwrap();
        (trellis, suh, svh)
    }

    #[test]
    fn exl3_group_resolves_and_dequantizes_transposed() {
        let dir = base_dir("exl3");
        let bits = 3;
        let (trellis, suh, svh) = write_exl3(dir.path(), "d", bits);
        let overlay = dir.path().join("overlay.safetensors");
        let reader = OverlayCheckpoint::open(dir.path(), INDEX, &[overlay]).unwrap();

        assert!(reader.has_exl3("d"));
        assert!(!reader.has_exl3("c"));
        // The group is not a plain `.weight` entry.
        assert!(reader.tensor("d.weight").is_none());

        let tensor = reader.exl3("d").unwrap().unwrap();
        assert_eq!((tensor.k, tensor.n, tensor.bits), (128, 128, bits));
        assert_eq!(tensor.codebook, Codebook::Mul1);

        // `[n, k]` is exactly the transpose of the documented `[k, n]` decode.
        let suh_bits: Vec<u16> = suh
            .iter()
            .map(|v| half::f16::from_f32(*v).to_bits())
            .collect();
        let svh_bits: Vec<u16> = svh
            .iter()
            .map(|v| half::f16::from_f32(*v).to_bits())
            .collect();
        let mut kn = vec![0.0f32; 128 * 128];
        dequantize_linear(
            &trellis,
            &suh_bits,
            &svh_bits,
            128,
            128,
            bits,
            Codebook::Mul1,
            &mut kn,
        )
        .unwrap();
        let mut nk = vec![0.0f32; 128 * 128];
        tensor.dequantize_transposed(&mut nk).unwrap();
        for i in 0..128 {
            for j in 0..128 {
                assert_eq!(nk[j * 128 + i].to_bits(), kn[i * 128 + j].to_bits());
            }
        }
        assert!(nk.iter().all(|v| v.is_finite()));

        // The same decode through the projection helper.
        let resolved = reader.exl3_f32("d", 128 * 128).unwrap().unwrap();
        assert_eq!(resolved, nk);
        assert!(reader.exl3_f32("d", 64).is_err());
        assert!(reader.exl3_f32("c", 64).unwrap().is_none());
    }

    #[test]
    fn malformed_exl3_group_is_an_error() {
        let dir = base_dir("bad-exl3");
        // A trellis without its scales: the group is present but invalid.
        fs::write(
            dir.path().join("overlay.safetensors"),
            st_bytes(&[("d.trellis", "I16", &[1, 1, 48], &[0u8; 32 * 96])]),
        )
        .unwrap();
        let overlay = dir.path().join("overlay.safetensors");
        let reader = OverlayCheckpoint::open(dir.path(), INDEX, &[overlay]).unwrap();
        assert!(reader.has_exl3("d"));
        assert!(reader.exl3("d").is_err());
    }
}
