//! One row per GGML tensor format: block geometry, GGUF type id, host decoder,
//! codebook, GPU path and capability bits.
//!
//! [`FORMATS`] is indexed by [`GgmlType::index`], so a row's position must match
//! its variant; [`spec`] is the lookup the rest of the workspace reads. Adding a
//! format means adding a `GgmlType` variant, its `index` arm and one row here -
//! the completeness tests at the bottom fail if any of the three is missing.

use crate::ggml::{
    GgmlType, dq_bf16, dq_f8_e4m3, dq_f16, dq_f32, dq_iq1m, dq_iq1s, dq_iq2s, dq_iq2xs, dq_iq2xxs,
    dq_iq3s, dq_iq3xxs, dq_iq4nl, dq_iq4xs, dq_mxfp4, dq_nvfp4, dq_q2_0, dq_q2k, dq_q3k, dq_q4_0,
    dq_q4k, dq_q5_0, dq_q5_1, dq_q5k, dq_q6k, dq_q8_0,
};
use crate::iq_grids::{IQ2S_GRID, IQ3S_GRID, IQ3XXS_GRID};

/// Family a GGML format belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FormatKind {
    /// Unquantized elements, or the legacy round-to-nearest quants.
    Plain,
    /// 256-element K-quant superblocks.
    KQuant,
    /// Importance-matrix quants read through an IQ grid.
    Iq,
    /// Microscaling FP4 (E8M0 or UE4M3 block scales).
    Mx,
}

/// Where a format goes on the GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuPath {
    /// A native GPU repack/kernel exists. The payload is an opaque kernel
    /// format id interpreted by the GPU repack in the caller.
    Native(u32),
    /// No dedicated GPU kernel: the host dequantizes into f32 words.
    DequantF32,
}

/// Activation format selected by GGML's CPU `vec_dot_type` traits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ActivationDot {
    F32,
    Bf16,
    Q8_0,
    Q8K,
}

/// A per-format codebook.
///
/// The IQ grids are `u32` tables except IQ2_S, whose 64-bit entries the GPU
/// splits into two `u32` words, so the registry keeps the grid in its native
/// width instead of duplicating it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IqCodebook {
    /// One `u32` codeword per entry.
    U32(&'static [u32]),
    /// One `u64` codeword per entry, stored as two `u32` words on the GPU.
    U64(&'static [u64]),
}

impl IqCodebook {
    /// The codebook as the `u32` words a GPU `w1` tensor holds.
    pub fn to_u32_words(self) -> Vec<u32> {
        match self {
            Self::U32(grid) => grid.to_vec(),
            Self::U64(grid) => grid
                .iter()
                .flat_map(|&g| [g as u32, (g >> 32) as u32])
                .collect(),
        }
    }
}

/// Capability bits for a format, as plain consts (no `bitflags` dependency).
///
/// Only facts that are not already a [`FormatSpec`] field live here: the GPU
/// native-vs-dequant decision is [`FormatSpec::gpu`] and codebook presence is
/// [`FormatSpec::codebook`], so neither is repeated as a bit.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct FormatCaps(u32);

impl FormatCaps {
    /// A dedicated quantized-dot kernel exists on at least one CPU backend
    /// (AVX2, NEON or NEON DotProd); which one runs is the backend's choice.
    pub const CPU_DOT: Self = Self(1 << 0);
    /// An 8-row tiled CPU kernel exists for this format.
    pub const CPU_TILE: Self = Self(1 << 1);
    /// Accepted by the fused expert dot of the Olala path.
    pub const FUSED_MOE: Self = Self(1 << 2);

    /// `true` if every bit of `other` is set.
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    /// Set union.
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

impl std::ops::BitOr for FormatCaps {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl std::fmt::Debug for FormatCaps {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let bits = [
            (Self::CPU_DOT, "cpu_dot"),
            (Self::CPU_TILE, "cpu_tile"),
            (Self::FUSED_MOE, "fused_moe"),
        ];
        let mut first = true;
        for (bit, name) in bits {
            if self.contains(bit) {
                if !first {
                    f.write_str("|")?;
                }
                f.write_str(name)?;
                first = false;
            }
        }
        if first {
            f.write_str("none")?;
        }
        Ok(())
    }
}

/// Everything the workspace needs to know about one GGML format.
#[derive(Debug, Clone, Copy)]
pub struct FormatSpec {
    /// The variant this row describes.
    pub ty: GgmlType,
    /// Canonical GGML name.
    pub name: &'static str,
    /// GGUF on-disk type id.
    pub gguf_id: u32,
    /// Scalar elements per block.
    pub block_elems: usize,
    /// Encoded bytes per block.
    pub block_bytes: usize,
    /// Format family.
    pub kind: FormatKind,
    /// Host f32 decoder for a block-aligned buffer, when one exists.
    pub decode: Option<fn(&[u8], &mut [f32])>,
    /// Per-tensor codebook, if the GPU layout keeps one in `w1`.
    pub codebook: Option<IqCodebook>,
    /// GPU repack path.
    pub gpu: GpuPath,
    /// Backend capability bits.
    pub caps: FormatCaps,
}

/// Every supported format, indexed by [`GgmlType::index`].
pub static FORMATS: &[FormatSpec] = &[
    FormatSpec {
        ty: GgmlType::F32,
        name: "F32",
        gguf_id: 0,
        block_elems: 1,
        block_bytes: 4,
        kind: FormatKind::Plain,
        decode: Some(dq_f32),
        codebook: None,
        gpu: GpuPath::Native(0),
        caps: FormatCaps::FUSED_MOE,
    },
    FormatSpec {
        ty: GgmlType::F16,
        name: "F16",
        gguf_id: 1,
        block_elems: 1,
        block_bytes: 2,
        kind: FormatKind::Plain,
        decode: Some(dq_f16),
        codebook: None,
        gpu: GpuPath::Native(13),
        caps: FormatCaps::FUSED_MOE,
    },
    FormatSpec {
        ty: GgmlType::Q4_0,
        name: "Q4_0",
        gguf_id: 2,
        block_elems: 32,
        block_bytes: 18,
        kind: FormatKind::Plain,
        decode: Some(dq_q4_0),
        codebook: None,
        gpu: GpuPath::Native(11),
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Q8_0,
        name: "Q8_0",
        gguf_id: 8,
        block_elems: 32,
        block_bytes: 34,
        kind: FormatKind::Plain,
        decode: Some(dq_q8_0),
        codebook: None,
        gpu: GpuPath::Native(1),
        caps: FormatCaps::CPU_DOT.union(FormatCaps::FUSED_MOE),
    },
    FormatSpec {
        ty: GgmlType::Q5_1,
        name: "Q5_1",
        gguf_id: 7,
        block_elems: 32,
        block_bytes: 24,
        kind: FormatKind::Plain,
        decode: Some(dq_q5_1),
        codebook: None,
        gpu: GpuPath::DequantF32,
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Q3K,
        name: "Q3_K",
        gguf_id: 11,
        block_elems: 256,
        block_bytes: 110,
        kind: FormatKind::KQuant,
        decode: Some(dq_q3k),
        codebook: None,
        gpu: GpuPath::Native(7),
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Q4K,
        name: "Q4_K",
        gguf_id: 12,
        block_elems: 256,
        block_bytes: 144,
        kind: FormatKind::KQuant,
        decode: Some(dq_q4k),
        codebook: None,
        gpu: GpuPath::Native(6),
        caps: FormatCaps::CPU_DOT.union(FormatCaps::CPU_TILE),
    },
    FormatSpec {
        ty: GgmlType::Q5K,
        name: "Q5_K",
        gguf_id: 13,
        block_elems: 256,
        block_bytes: 176,
        kind: FormatKind::KQuant,
        decode: Some(dq_q5k),
        codebook: None,
        gpu: GpuPath::Native(3),
        caps: FormatCaps::CPU_DOT.union(FormatCaps::FUSED_MOE),
    },
    FormatSpec {
        ty: GgmlType::Q6K,
        name: "Q6_K",
        gguf_id: 14,
        block_elems: 256,
        block_bytes: 210,
        kind: FormatKind::KQuant,
        decode: Some(dq_q6k),
        codebook: None,
        gpu: GpuPath::Native(4),
        caps: FormatCaps::CPU_DOT
            .union(FormatCaps::CPU_TILE)
            .union(FormatCaps::FUSED_MOE),
    },
    FormatSpec {
        ty: GgmlType::Iq3S,
        name: "IQ3_S",
        gguf_id: 21,
        block_elems: 256,
        block_bytes: 110,
        kind: FormatKind::Iq,
        decode: Some(dq_iq3s),
        codebook: Some(IqCodebook::U32(&IQ3S_GRID)),
        gpu: GpuPath::Native(8),
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Iq3Xxs,
        name: "IQ3_XXS",
        gguf_id: 18,
        block_elems: 256,
        block_bytes: 98,
        kind: FormatKind::Iq,
        decode: Some(dq_iq3xxs),
        codebook: Some(IqCodebook::U32(&IQ3XXS_GRID)),
        gpu: GpuPath::Native(10),
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Iq2S,
        name: "IQ2_S",
        gguf_id: 22,
        block_elems: 256,
        block_bytes: 82,
        kind: FormatKind::Iq,
        decode: Some(dq_iq2s),
        codebook: Some(IqCodebook::U64(&IQ2S_GRID)),
        gpu: GpuPath::Native(9),
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Bf16,
        name: "BF16",
        gguf_id: 30,
        block_elems: 1,
        block_bytes: 2,
        kind: FormatKind::Plain,
        decode: Some(dq_bf16),
        codebook: None,
        gpu: GpuPath::Native(5),
        caps: FormatCaps::FUSED_MOE,
    },
    FormatSpec {
        ty: GgmlType::Mxfp4,
        name: "MXFP4",
        gguf_id: 39,
        block_elems: 32,
        block_bytes: 17,
        kind: FormatKind::Mx,
        decode: Some(dq_mxfp4),
        codebook: None,
        gpu: GpuPath::Native(2),
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Nvfp4,
        name: "NVFP4",
        gguf_id: 40,
        block_elems: 64,
        block_bytes: 36,
        kind: FormatKind::Mx,
        decode: Some(dq_nvfp4),
        codebook: None,
        gpu: GpuPath::DequantF32,
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Iq2Xxs,
        name: "IQ2_XXS",
        gguf_id: 16,
        block_elems: 256,
        block_bytes: 66,
        kind: FormatKind::Iq,
        decode: Some(dq_iq2xxs),
        codebook: None,
        gpu: GpuPath::DequantF32,
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Iq2Xs,
        name: "IQ2_XS",
        gguf_id: 17,
        block_elems: 256,
        block_bytes: 74,
        kind: FormatKind::Iq,
        decode: Some(dq_iq2xs),
        codebook: None,
        gpu: GpuPath::DequantF32,
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Iq4Nl,
        name: "IQ4_NL",
        gguf_id: 20,
        block_elems: 32,
        block_bytes: 18,
        kind: FormatKind::Iq,
        decode: Some(dq_iq4nl),
        codebook: None,
        gpu: GpuPath::Native(12),
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Iq1S,
        name: "IQ1_S",
        gguf_id: 19,
        block_elems: 256,
        block_bytes: 50,
        kind: FormatKind::Iq,
        decode: Some(dq_iq1s),
        codebook: None,
        gpu: GpuPath::DequantF32,
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Iq1M,
        name: "IQ1_M",
        gguf_id: 29,
        block_elems: 256,
        block_bytes: 56,
        kind: FormatKind::Iq,
        decode: Some(dq_iq1m),
        codebook: None,
        gpu: GpuPath::DequantF32,
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Iq4Xs,
        name: "IQ4_XS",
        gguf_id: 23,
        block_elems: 256,
        block_bytes: 136,
        kind: FormatKind::Iq,
        decode: Some(dq_iq4xs),
        codebook: None,
        gpu: GpuPath::DequantF32,
        caps: FormatCaps::CPU_DOT,
    },
    FormatSpec {
        ty: GgmlType::Q2K,
        name: "Q2_K",
        gguf_id: 10,
        block_elems: 256,
        block_bytes: 84,
        kind: FormatKind::KQuant,
        decode: Some(dq_q2k),
        codebook: None,
        gpu: GpuPath::DequantF32,
        caps: FormatCaps(0),
    },
    FormatSpec {
        ty: GgmlType::Q5_0,
        name: "Q5_0",
        gguf_id: 6,
        block_elems: 32,
        block_bytes: 22,
        kind: FormatKind::Plain,
        decode: Some(dq_q5_0),
        codebook: None,
        gpu: GpuPath::DequantF32,
        caps: FormatCaps(0),
    },
    FormatSpec {
        ty: GgmlType::Q2_0,
        name: "Q2_0",
        gguf_id: 42,
        block_elems: 64,
        block_bytes: 18,
        kind: FormatKind::Plain,
        decode: Some(dq_q2_0),
        codebook: None,
        gpu: GpuPath::DequantF32,
        caps: FormatCaps(0),
    },
    FormatSpec {
        ty: GgmlType::F8E4M3,
        name: "F8_E4M3",
        gguf_id: 43,
        block_elems: 1,
        block_bytes: 1,
        kind: FormatKind::Plain,
        decode: Some(dq_f8_e4m3),
        codebook: None,
        gpu: GpuPath::DequantF32,
        caps: FormatCaps(0),
    },
];

/// Metadata for `ty`.
pub fn spec(ty: GgmlType) -> &'static FormatSpec {
    &FORMATS[ty.index()]
}

/// Activation format required by the reference CPU dot for `ty`.
///
/// `None` marks Q8_1 dots, which this workspace does not implement.
pub fn activation_dot(ty: GgmlType) -> Option<ActivationDot> {
    match ty {
        GgmlType::F32 | GgmlType::F16 | GgmlType::F8E4M3 => Some(ActivationDot::F32),
        GgmlType::Bf16 => Some(ActivationDot::Bf16),
        GgmlType::Q4_0
        | GgmlType::Q8_0
        | GgmlType::Q5_0
        | GgmlType::Q2_0
        | GgmlType::Mxfp4
        | GgmlType::Nvfp4
        | GgmlType::Iq4Nl => Some(ActivationDot::Q8_0),
        GgmlType::Q3K
        | GgmlType::Q4K
        | GgmlType::Q5K
        | GgmlType::Q6K
        | GgmlType::Q2K
        | GgmlType::Iq3S
        | GgmlType::Iq3Xxs
        | GgmlType::Iq2S
        | GgmlType::Iq2Xxs
        | GgmlType::Iq2Xs
        | GgmlType::Iq1S
        | GgmlType::Iq1M
        | GgmlType::Iq4Xs => Some(ActivationDot::Q8K),
        GgmlType::Q5_1 => None,
    }
}

/// The format with GGUF type id `id`, if any.
pub fn from_gguf_id(id: u32) -> Option<GgmlType> {
    FORMATS.iter().find(|s| s.gguf_id == id).map(|s| s.ty)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn every_variant_has_exactly_one_row() {
        assert_eq!(FORMATS.len(), GgmlType::COUNT);
        assert_eq!(GgmlType::ALL.len(), GgmlType::COUNT);
        assert_eq!(
            GgmlType::ALL.iter().collect::<HashSet<_>>().len(),
            GgmlType::COUNT
        );
        for (i, s) in FORMATS.iter().enumerate() {
            assert_eq!(s.ty.index(), i, "{} is out of index order", s.name);
        }
        for &ty in GgmlType::ALL {
            assert_eq!(spec(ty).ty, ty);
        }
    }

    #[test]
    fn gguf_ids_names_and_layouts_round_trip() {
        assert_eq!(
            FORMATS
                .iter()
                .map(|s| s.gguf_id)
                .collect::<HashSet<_>>()
                .len(),
            FORMATS.len()
        );
        assert_eq!(
            FORMATS.iter().map(|s| s.name).collect::<HashSet<_>>().len(),
            FORMATS.len()
        );
        for s in FORMATS {
            assert_eq!(from_gguf_id(s.gguf_id), Some(s.ty));
            assert_eq!(s.ty.to_u32(), s.gguf_id);
            assert_eq!(s.ty.as_str(), s.name);
            assert_eq!(s.ty.block(), (s.block_elems, s.block_bytes));
        }
        assert_eq!(from_gguf_id(u32::MAX), None);
    }

    #[test]
    fn decoders_match_registered_block_geometry() {
        for s in FORMATS {
            let decode = s
                .decode
                .expect("every registered format has a host decoder");
            let src = vec![0u8; s.block_bytes];
            let mut out = vec![f32::NAN; s.block_elems];
            decode(&src, &mut out);
            assert!(
                out.iter().all(|v| !v.is_nan()),
                "{} left elements unwritten",
                s.name
            );
        }
    }

    #[test]
    fn activation_dots_match_the_reference_traits() {
        use ActivationDot::{Bf16, F32, Q8_0, Q8K};

        for &ty in &[GgmlType::F32, GgmlType::F16, GgmlType::F8E4M3] {
            assert_eq!(activation_dot(ty), Some(F32), "{ty:?}");
        }
        assert_eq!(activation_dot(GgmlType::Bf16), Some(Bf16));
        for &ty in &[
            GgmlType::Q4_0,
            GgmlType::Q8_0,
            GgmlType::Q5_0,
            GgmlType::Q2_0,
            GgmlType::Mxfp4,
            GgmlType::Nvfp4,
            GgmlType::Iq4Nl,
        ] {
            assert_eq!(activation_dot(ty), Some(Q8_0), "{ty:?}");
        }
        for &ty in &[
            GgmlType::Q2K,
            GgmlType::Q3K,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
            GgmlType::Iq2Xxs,
            GgmlType::Iq2Xs,
            GgmlType::Iq3Xxs,
            GgmlType::Iq3S,
            GgmlType::Iq2S,
            GgmlType::Iq1S,
            GgmlType::Iq1M,
            GgmlType::Iq4Xs,
        ] {
            assert_eq!(activation_dot(ty), Some(Q8K), "{ty:?}");
        }
        assert_eq!(activation_dot(GgmlType::Q5_1), None);
    }

    #[test]
    fn iq2s_codebook_splits_like_the_gpu_repack() {
        let want: Vec<u32> = IQ2S_GRID
            .iter()
            .flat_map(|g| [*g as u32, (*g >> 32) as u32])
            .collect();
        assert_eq!(IqCodebook::U64(&IQ2S_GRID).to_u32_words(), want);
        assert_eq!(IqCodebook::U32(&IQ3S_GRID).to_u32_words(), IQ3S_GRID);
    }
}
