//! The CPU inference core: thread structure shared by the model walks.
//!
//! [`crate::pool::barrier`] is one persistent barrier pool for wide, frequent
//! stages; [`work`] partitions rows across it; [`stats`] measures stage wall
//! time and thread states. The dispatchers below pick the pool or Rayon for
//! the whole process from `NEMO_CPU_CORE` (unset selects the pool, `0` keeps
//! Rayon), so one call site serves both A/B sides. The pool is the default: it
//! measured faster than Rayon on both prefill and decode, with bit-identical
//! outputs.

pub mod arena;
pub mod pmu;
pub mod stats;
pub mod work;

use std::sync::OnceLock;

/// Times one stage and attributes it to `name` when `CORE_STATS` is set.
pub use stats::stage;

/// Whether the persistent barrier pool replaces Rayon for this process.
/// Default is the pool; `NEMO_CPU_CORE=0` keeps Rayon for A/B.
pub fn use_pool() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !matches!(std::env::var("NEMO_CPU_CORE").as_deref(), Ok("0")))
}

/// Pool width: the CLI thread budget, one participant per allowed CPU.
pub fn width() -> usize {
    static WIDTH: OnceLock<usize> = OnceLock::new();
    *WIDTH.get_or_init(|| {
        crate::threads::CpuBudget::resolved()
            .total
            .clamp(1, work::MAX_WIDTH)
    })
}

/// [`for_each_row_mut`] over fixed-size chunks: `f(chunk_index, chunk)`, the
/// last chunk possibly shorter.
pub fn for_each_chunk_mut<T, F>(out: &mut [T], chunk: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Send + Sync,
{
    if use_pool() {
        crate::pool::barrier::for_each_chunk_mut(out, chunk, f);
    } else {
        use rayon::prelude::*;
        out.par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(c, s)| f(c, s));
    }
}

/// [`for_each_row`] handing each row its own mutable output slot.
pub fn for_each_row_mut<T, F>(out: &mut [T], f: F)
where
    T: Send,
    F: Fn(usize, &mut T) + Send + Sync,
{
    if use_pool() {
        crate::pool::barrier::for_each_mut(out, &f);
    } else {
        use rayon::prelude::*;
        out.par_iter_mut()
            .enumerate()
            .for_each(|(i, slot)| f(i, slot));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_row_writes_its_own_slot_once() {
        let len = 1000;
        let mut out = vec![0u32; len];
        for_each_row_mut(&mut out, |i, slot| *slot = i as u32 * 7 + 1);
        for (i, slot) in out.iter().enumerate() {
            assert_eq!(*slot, i as u32 * 7 + 1);
        }
    }
}
