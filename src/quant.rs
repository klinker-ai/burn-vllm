//! CubeCL GPU repacking for GGML quant types: repacks raw GGML blocks into the
//! 4-byte-aligned layouts the GPU kernels read.
//!
//! GPU layouts (all indexed by the global 32-element block index `b`):
//! - `F32`:   w0 = raw f32 bits.
//! - `Q8_0`:  w0 = int8 quants, 8 words per block; w1 = f16 scales, 2 per word.
//! - `MXFP4`: w0 = packed nibbles, 4 words per block; w1 = E8M0 exponents, 4 per word.
//! - `Q5_K`:  w0 = raw 176-byte superblocks (44 words), w1 unused.
//! - `Q6_K`:  w0 = raw 210-byte superblocks padded to 212 bytes (53 words), w1 unused.
//! - `BF16`:  w0 = raw bf16 pairs (2 per word), w1 unused.
//! - `Q4_K`:  w0 = raw 144-byte superblocks (36 words), w1 unused.
//! - `Q3_K`:  w0 = raw 110-byte superblocks padded to 112 bytes (28 words), w1 unused.
//! - `IQ3_S`: w0 = raw 110-byte superblocks padded to 112 bytes (28 words), w1 = codebook.
//! - `IQ2_S`: w0 = raw 82-byte superblocks padded to 84 bytes (21 words), w1 = codebook.
//! - Every format the registry marks [`GpuPath::DequantF32`]: host-dequantized into
//!   F32 words (the `Q5_1` layout).

use half::f16;
use lm_loader::formats::{FormatCaps, GpuPath, IqCodebook, spec};
pub use lm_loader::{GgmlType, ksign, q3k_scale};
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};

// These two GGML helpers moved into model-loader but are private there. The
// NEON IQ4_NL/NVFP4 kernels need them locally; keep the values in sync.
pub(crate) const KVALUES_IQ4NL: [i8; 16] = [
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
];

pub(crate) fn ue4m3_half(e: u8) -> f32 {
    if e == 0 || e == 0x7F {
        return 0.0;
    }
    let (exp, man) = ((e >> 3) as i32 & 0xF, (e & 7) as f32);
    let raw = if exp == 0 {
        man * (-9f32).exp2()
    } else {
        (1.0 + man / 8.0) * ((exp - 7) as f32).exp2()
    };
    raw * 0.5
}

/// What the GPU does with a format's payload.
///
/// This is the registry's [`GpuPath`] made nameable: `Native(id)` runs the GPU
/// kernel with that id, `DequantF32` host-dequantizes into f32 words and reuses
/// the F32 kernel. `gpu_fmt` collapses both to a kernel id, but a deopt is
/// greppable here as `DequantF32` instead of hiding in a `fmt::F32` arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuFmt {
    /// A dedicated GPU repack/kernel exists for this format.
    Native(u32),
    /// No dedicated GPU kernel: the host dequantizes into f32 words.
    DequantF32,
}

impl GpuFmt {
    /// The path the registry records for `ty`.
    pub fn of(ty: GgmlType) -> Self {
        match spec(ty).gpu {
            GpuPath::Native(id) => Self::Native(id),
            GpuPath::DequantF32 => Self::DequantF32,
        }
    }

    /// The comptime format id the CubeCL kernels dispatch on.
    pub fn kernel_id(self) -> u32 {
        match self {
            Self::Native(id) => id,
            Self::DequantF32 => fmt::F32,
        }
    }

    /// Short name for the startup format report.
    pub fn label(self) -> &'static str {
        match self {
            Self::Native(_) => "native",
            Self::DequantF32 => "dequant-f32",
        }
    }
}

/// The comptime format id the CubeCL kernels dispatch on.
pub fn gpu_fmt(ty: GgmlType) -> u32 {
    GpuFmt::of(ty).kernel_id()
}

/// Whether the GPU layout keeps a per-tensor codebook in w1 (not poolable per expert).
#[allow(dead_code)]
pub fn has_codebook(ty: GgmlType) -> bool {
    spec(ty).codebook.is_some()
}

/// The per-tensor codebook (GPU w1 contents) of a codebook format.
pub fn codebook(ty: GgmlType) -> Option<Vec<u32>> {
    spec(ty).codebook.map(IqCodebook::to_u32_words)
}

/// Kernel format ids.
pub mod fmt {
    pub const F32: u32 = 0;
    pub const Q8_0: u32 = 1;
    pub const MXFP4: u32 = 2;
    pub const Q5K: u32 = 3;
    pub const Q6K: u32 = 4;
    pub const BF16: u32 = 5;
    pub const Q4K: u32 = 6;
    pub const Q3K: u32 = 7;
    pub const IQ3S: u32 = 8;
    pub const IQ2S: u32 = 9;
    pub const IQ3XXS: u32 = 10;
    pub const Q4_0: u32 = 11;
    pub const IQ4_NL: u32 = 12;
    pub const F16: u32 = 13;

    /// Whether `w1` stores per-32-block scales (pooled per expert slot, concatenated on fuse).
    ///
    /// Scale packing is a kernel-side layout the registry does not describe, so
    /// it stays here next to [`w1_words`] and [`scale_block_align`].
    pub fn has_per_block_w1(f: u32) -> bool {
        matches!(f, Q8_0 | MXFP4 | Q4_0 | IQ4_NL)
    }

    /// Block alignment required in `w1` when vertically concatenating matrices.
    pub fn scale_block_align(f: u32) -> usize {
        match f {
            Q8_0 | Q4_0 | IQ4_NL => 2,
            MXFP4 => 4,
            _ => 1,
        }
    }

    /// u32 words of w0 per 32-element block (K-quants: per 256-element superblock).
    ///
    /// How a block is split between `w0` and `w1` is the kernel's layout, not
    /// registry metadata: the registry knows the block geometry but not that
    /// Q8_0/Q4_0/IQ4_NL/MXFP4 move the scale to `w1` or that F16 packs two
    /// elements per word. [`super::tests::every_registered_gpu_format_has_a_layout`]
    /// keeps this table in step with the registry.
    pub fn w0_words(f: u32, numel: usize) -> usize {
        match f {
            F32 => numel,
            Q8_0 => numel / 32 * 8,
            MXFP4 | Q4_0 | IQ4_NL => numel / 32 * 4,
            Q5K => numel / 256 * 44,
            Q6K => numel / 256 * 53,
            BF16 | F16 => numel / 2,
            Q4K => numel / 256 * 36,
            Q3K | IQ3S => numel / 256 * 28,
            IQ2S => numel / 256 * 21,
            IQ3XXS => numel / 256 * 25,
            other => unreachable!("w0_words: unregistered GPU format id {other}"),
        }
    }

    pub fn w1_words(f: u32, numel: usize) -> usize {
        // Codebook formats hold the registry's codebook, so its length decides.
        if let Some(c) = super::native_spec(f).and_then(|s| s.codebook) {
            return super::codebook_words(c);
        }
        match f {
            Q8_0 | Q4_0 | IQ4_NL => (numel / 32).div_ceil(2),
            MXFP4 => (numel / 32).div_ceil(4),
            _ => 1,
        }
    }
}

/// The registry row for native kernel id `f`, if any.
///
/// Every native id belongs to exactly one format (F32 is the only row with id 0;
/// the `DequantF32` formats share the F32 kernel but are not native rows), so the
/// reverse lookup is unambiguous.
fn native_spec(f: u32) -> Option<&'static lm_loader::FormatSpec> {
    lm_loader::FORMATS
        .iter()
        .find(|s| matches!(s.gpu, GpuPath::Native(id) if id == f))
}

/// u32 words a codebook occupies in `w1`.
fn codebook_words(c: IqCodebook) -> usize {
    match c {
        IqCodebook::U32(grid) => grid.len(),
        IqCodebook::U64(grid) => grid.len() * 2,
    }
}

/// Formats whose effective paths were already reported, indexed by [`GgmlType::index`].
static REPORTED: [AtomicBool; GgmlType::COUNT] =
    [const { AtomicBool::new(false) }; GgmlType::COUNT];

/// One `quant:` line with the effective path of every format-dependent kernel.
fn format_line(ty: GgmlType) -> String {
    let s = spec(ty);
    // CPU_DOT means a dedicated dot exists on at least one backend; the name is
    // the one this process selected. Without it the dot is scalar everywhere.
    let cpu = if s.caps.contains(FormatCaps::CPU_DOT) {
        format!("dot({})", crate::vec::backend().name())
    } else {
        "fallback".to_string()
    };
    let fused = if s.caps.contains(FormatCaps::FUSED_MOE) {
        "yes"
    } else {
        "no"
    };
    format!(
        "quant: {} cpu={cpu} gpu={} fused={fused}",
        s.name,
        GpuFmt::of(ty).label()
    )
}

/// Print `ty`'s effective paths once per process.
///
/// A format that silently dequantizes to f32 on the GPU or drops to the scalar
/// dot is a slowdown with no message today; this makes it visible at startup.
/// [`repack`] and [`dequant`] call it on first use, and a loader that knows the
/// whole tensor inventory can call it upfront for every distinct format.
pub fn report_format(ty: GgmlType) {
    if cfg!(test) {
        return;
    }
    // Plain load first: this runs per dequantized row and the swap is an RMW
    // on a cache line shared by every format; under thread contention the
    // LL/SC retries cost more than the dequant itself.
    if REPORTED[ty.index()].load(Ordering::Relaxed) {
        return;
    }
    if REPORTED[ty.index()].swap(true, Ordering::Relaxed) {
        return;
    }
    eprintln!("{}", format_line(ty));
}

/// Host dequantization, reporting the format once per process like [`repack`].
#[inline]
pub fn dequant(ty: GgmlType, src: &[u8], out: &mut [f32]) -> Result<(), lm_loader::LayoutError> {
    report_format(ty);
    lm_loader::dequant(ty, src, out)
}

/// A tensor repacked into the GPU layout described in the module docs.
pub struct Packed {
    pub fmt: u32,
    pub w0: Vec<u32>,
    pub w1: Vec<u32>,
}

const PAR_CHUNK_BLOCKS: usize = 1 << 14;

/// Repack raw ggml bytes (a whole number of blocks) into the GPU layout.
pub fn repack(ty: GgmlType, src: &[u8]) -> Packed {
    report_format(ty);
    let (be, bb) = ty.block();
    let nblocks = src.len() / bb;
    let numel = nblocks * be;
    let f = gpu_fmt(ty);
    let mut w0 = vec![0u32; fmt::w0_words(f, numel)];
    let mut w1 = vec![0u32; fmt::w1_words(f, numel)];
    match ty {
        GgmlType::F32 | GgmlType::Q5K | GgmlType::F16 => copy_words(&mut w0, src),
        GgmlType::Q4_0 | GgmlType::Iq4Nl => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            let w1h: &mut [u16] = bytemuck::cast_slice_mut(&mut w1);
            if nblocks >= PAR_CHUNK_BLOCKS * 2 {
                w0b.par_chunks_mut(16 * PAR_CHUNK_BLOCKS)
                    .zip(w1h.par_chunks_mut(PAR_CHUNK_BLOCKS))
                    .zip(src.par_chunks(18 * PAR_CHUNK_BLOCKS))
                    .for_each(|((dst0, dst1), s)| {
                        for ((d0, d1), b) in dst0
                            .chunks_exact_mut(16)
                            .zip(dst1.iter_mut())
                            .zip(s.chunks_exact(18))
                        {
                            *d1 = u16::from_le_bytes([b[0], b[1]]);
                            d0.copy_from_slice(&b[2..18]);
                        }
                    });
            } else {
                for ((d0, d1), b) in w0b
                    .chunks_exact_mut(16)
                    .zip(w1h.iter_mut())
                    .zip(src.chunks_exact(18))
                {
                    *d1 = u16::from_le_bytes([b[0], b[1]]);
                    d0.copy_from_slice(&b[2..18]);
                }
            }
        }
        GgmlType::Q5_1
        | GgmlType::Nvfp4
        | GgmlType::Iq2Xxs
        | GgmlType::Iq2Xs
        | GgmlType::Iq1S
        | GgmlType::Iq1M
        | GgmlType::Iq4Xs
        | GgmlType::Q2K
        | GgmlType::Q5_0
        | GgmlType::Q2_0
        | GgmlType::F8E4M3 => {
            // Host-dequantized into F32 words for formats without a dedicated GPU kernel.
            let mut f = vec![0f32; numel];
            dequant(ty, src, &mut f).expect("repack: invalid quantized buffer");
            for (o, v) in w0.iter_mut().zip(f) {
                *o = v.to_bits();
            }
        }
        GgmlType::Q8_0 => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            let w1h: &mut [u16] = bytemuck::cast_slice_mut(&mut w1);
            if nblocks >= PAR_CHUNK_BLOCKS * 2 {
                w0b.par_chunks_mut(32 * PAR_CHUNK_BLOCKS)
                    .zip(w1h.par_chunks_mut(PAR_CHUNK_BLOCKS))
                    .zip(src.par_chunks(34 * PAR_CHUNK_BLOCKS))
                    .for_each(|((dst0, dst1), s)| {
                        for ((d0, d1), b) in dst0
                            .chunks_exact_mut(32)
                            .zip(dst1.iter_mut())
                            .zip(s.chunks_exact(34))
                        {
                            *d1 = u16::from_le_bytes([b[0], b[1]]);
                            d0.copy_from_slice(&b[2..34]);
                        }
                    });
            } else {
                for ((d0, d1), b) in w0b
                    .chunks_exact_mut(32)
                    .zip(w1h.iter_mut())
                    .zip(src.chunks_exact(34))
                {
                    *d1 = u16::from_le_bytes([b[0], b[1]]);
                    d0.copy_from_slice(&b[2..34]);
                }
            }
        }
        GgmlType::Mxfp4 => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            let w1b: &mut [u8] = bytemuck::cast_slice_mut(&mut w1);
            if nblocks >= PAR_CHUNK_BLOCKS * 2 {
                w0b.par_chunks_mut(16 * PAR_CHUNK_BLOCKS)
                    .zip(w1b.par_chunks_mut(PAR_CHUNK_BLOCKS))
                    .zip(src.par_chunks(17 * PAR_CHUNK_BLOCKS))
                    .for_each(|((dst0, dst1), s)| {
                        for ((d0, d1), b) in dst0
                            .chunks_exact_mut(16)
                            .zip(dst1.iter_mut())
                            .zip(s.chunks_exact(17))
                        {
                            *d1 = b[0];
                            d0.copy_from_slice(&b[1..17]);
                        }
                    });
            } else {
                for ((d0, d1), b) in w0b
                    .chunks_exact_mut(16)
                    .zip(w1b.iter_mut())
                    .zip(src.chunks_exact(17))
                {
                    *d1 = b[0];
                    d0.copy_from_slice(&b[1..17]);
                }
            }
        }
        GgmlType::Q6K => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            for (d, b) in w0b.chunks_exact_mut(212).zip(src.chunks_exact(210)) {
                d[..210].copy_from_slice(b);
            }
        }
        GgmlType::Bf16 | GgmlType::Q4K => copy_words(&mut w0, src),
        GgmlType::Q3K | GgmlType::Iq3S => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            for (d, b) in w0b.chunks_exact_mut(112).zip(src.chunks_exact(110)) {
                d[..110].copy_from_slice(b);
            }
            if let Some(cb) = codebook(ty) {
                w1.copy_from_slice(&cb);
            }
        }
        GgmlType::Iq2S => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            for (d, b) in w0b.chunks_exact_mut(84).zip(src.chunks_exact(82)) {
                d[..82].copy_from_slice(b);
            }
            w1.copy_from_slice(&codebook(ty).expect("IQ2_S codebook"));
        }
        GgmlType::Iq3Xxs => {
            let w0b: &mut [u8] = bytemuck::cast_slice_mut(&mut w0);
            for (d, b) in w0b.chunks_exact_mut(100).zip(src.chunks_exact(98)) {
                d[..98].copy_from_slice(b);
            }
            w1.copy_from_slice(&codebook(ty).expect("IQ3_XXS codebook"));
        }
    }
    Packed { fmt: f, w0, w1 }
}

fn copy_words(dst: &mut [u32], src: &[u8]) {
    #[cfg(target_endian = "little")]
    {
        let dst_b: &mut [u8] = bytemuck::cast_slice_mut(dst);
        dst_b.copy_from_slice(&src[..dst_b.len()]);
    }
    #[cfg(not(target_endian = "little"))]
    {
        dst.par_chunks_mut(1 << 16)
            .zip(src.par_chunks(4 << 16))
            .for_each(|(d, s)| {
                for (o, c) in d.iter_mut().zip(s.chunks_exact(4)) {
                    *o = u32::from_le_bytes(c.try_into().unwrap());
                }
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repack_q8_0() {
        let mut block = [0u8; 34];
        let scale = f16::from_f32(0.5).to_bits();
        block[0..2].copy_from_slice(&scale.to_le_bytes());
        for i in 0..32u8 {
            block[2 + i as usize] = i;
        }
        let p = repack(GgmlType::Q8_0, &block);
        assert_eq!(p.fmt, fmt::Q8_0);
        assert_eq!(p.w0.len(), 8);
        assert_eq!(p.w1.len(), 1);
        assert_eq!(p.w1[0] as u16, scale);
        assert_eq!(bytemuck::cast_slice::<u32, u8>(&p.w0), &block[2..34]);
    }

    #[test]
    fn repack_q5_1_falls_back_to_f32() {
        let mut block = [0u8; 24];
        block[0..2].copy_from_slice(&f16::from_f32(0.5).to_le_bytes());
        block[2..4].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        block[8] = 0x10;
        let p = repack(GgmlType::Q5_1, &block);
        assert_eq!(p.fmt, fmt::F32);
        assert_eq!(p.w0.len(), 32);
        // ggml: y[j] = d * x + m, value j+16 from the high nibble of qs[j].
        assert_eq!(f32::from_bits(p.w0[0]), 1.0);
        assert_eq!(f32::from_bits(p.w0[1]), 1.0);
        assert_eq!(f32::from_bits(p.w0[16]), 1.5);
    }

    #[test]
    fn repack_iq3s_populates_codebook() {
        let block = [0u8; 110];
        let p = repack(GgmlType::Iq3S, &block);
        assert_eq!(p.fmt, fmt::IQ3S);
        assert_eq!(p.w0.len(), 28);
        assert_eq!(p.w1, codebook(GgmlType::Iq3S).unwrap());
    }

    #[test]
    fn codebook_presence_and_contents_agree() {
        for &ty in GgmlType::ALL {
            assert_eq!(has_codebook(ty), codebook(ty).is_some(), "{ty}");
        }
    }

    #[test]
    fn every_registered_gpu_format_has_a_layout() {
        for s in lm_loader::FORMATS {
            if let GpuPath::Native(id) = s.gpu {
                // Panics in w0_words if the layout table is missing a registry format.
                assert!(fmt::w0_words(id, 256) > 0, "{}: empty w0", s.name);
                assert!(fmt::w1_words(id, 256) > 0, "{}: empty w1", s.name);
            }
            if let Some(cb) = s.codebook {
                assert_eq!(
                    fmt::w1_words(gpu_fmt(s.ty), 256),
                    codebook_words(cb),
                    "{}: w1 codebook words",
                    s.name
                );
            }
        }
    }

    #[test]
    fn native_kernel_ids_are_unique() {
        let mut seen = std::collections::HashSet::new();
        for s in lm_loader::FORMATS {
            if let GpuPath::Native(id) = s.gpu {
                assert!(seen.insert(id), "{} reuses GPU id {id}", s.name);
                assert_eq!(native_spec(id).map(|n| n.ty), Some(s.ty));
            }
        }
    }

    #[test]
    fn format_report_names_the_effective_paths() {
        let line = format_line(GgmlType::Q5K);
        assert!(line.starts_with("quant: Q5_K cpu=dot("), "{line}");
        assert!(line.ends_with(" gpu=native fused=yes"), "{line}");
        assert_eq!(
            format_line(GgmlType::Iq1S),
            format!(
                "quant: IQ1_S cpu=dot({}) gpu=dequant-f32 fused=no",
                crate::vec::backend().name()
            )
        );
    }
}
