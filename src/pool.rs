//! Persistent worker pools for frequent CPU dispatches.
//!
//! Two protocols live in this module. Each keeps its own worker set, dispatch
//! gate, nesting state and cache-line wrapper: their safety arguments are
//! protocol-specific and not interchangeable, and each file stays
//! self-contained so examples can path-include a single protocol.
//!
//! - [`parked`] runs a dispatch with a dynamic participant count over an
//!   indexed work list, stealing half of the largest remaining range when a
//!   participant runs dry; workers park between dispatches. The qwen4
//!   batched matvecs reach it through `install`/`for_each_init`, and the
//!   helpers fall back to Rayon when no dispatch is installed.
//! - [`barrier`] runs every dispatch at a fixed width over static contiguous
//!   row partitions, and every worker arrives at every dispatch so the job
//!   slot can be recycled safely. The nemochonk walks reach it through
//!   `crate::core`'s dispatchers, which A/B it against Rayon via
//!   `NEMO_CPU_CORE`.

pub mod barrier;
pub mod parked;
