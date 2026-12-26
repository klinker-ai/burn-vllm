//! Central CPU thread budget.
//!
//! Every component used to pick its own thread count: Rayon defaulted to all 128 logical
//! CPUs, `MOE_POOL` to 10, and Tokio to 128. That oversubscribes the host and makes results
//! depend on whichever pool happened to initialize first. This module owns one budget;
//! [`CpuBudget::init`] stores it and builds the global Rayon pool at the decode share,
//! and every other component reads its share from [`CpuBudget::resolved`].
//!
//! Call [`CpuBudget::init`] once at the very start of `main`, before the first Rayon
//! iterator, `MOE_POOL` access or Tokio runtime is built.
//!
//! `--cpu-threads` is the maximum, not what every phase gets: a CPU path that can
//! split prefill from decode runs decode on [`decode_phase_threads`], because a
//! single-token step exposes far fewer parallel tasks than a prompt chunk and
//! pays for idle workers that spin looking for stolen work. The dedicated Olala
//! prefill/decode pools built from those numbers live outside [`CpuBudget`]: they
//! are phase-exclusive, so only one of them runs work at a time and their OS
//! threads do not add concurrent workers to the per-component shares below.

use std::sync::OnceLock;

const TOTAL_VAR: &str = "BURN_CPU_BUDGET";
/// Overrides [`CpuBudget::decode`]. It is a budget, not a promise: a latency-bound
/// phase may use less (see [`decode_phase_threads`]).
const DECODE_VAR: &str = "BURN_DECODE_THREADS";
const MOE_VAR: &str = "BURN_CPU_THREADS";
const SERVER_VAR: &str = "BURN_SERVER_THREADS";

/// The budget resolved once by [`CpuBudget::init`]. Consumers that run later read
/// this instead of re-deriving it from the environment.
static BUDGET: OnceLock<CpuBudget> = OnceLock::new();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CpuBudget {
    /// Total threads this process is allowed to use.
    pub total: usize,
    /// Global Rayon pool: Inkling-2/Kolibri matvecs, expert repacking, MC scoring.
    /// `BURN_DECODE_THREADS` overrides this share, but Olala's decode pool is
    /// still capped at [`decode_phase_threads`] of it because more decode
    /// workers measured slower than fewer.
    pub decode: usize,
    /// `cpu_moe::MOE_POOL`: missed-expert CPU work on the GPU path.
    pub moe: usize,
    /// Tokio runtime workers for the OpenAI-compatible server.
    pub server: usize,
}

impl CpuBudget {
    /// Resolve a budget from the CLI total and explicit overrides. `None` means
    /// "use the default". Every override is passed together so a total cannot
    /// silently discard one. Shares are clamped so the three pools together never
    /// exceed `total`. `BURN_DECODE_ALL_THREADS=1` gives the whole budget to
    /// `decode`; this is useful for CPU-only model paths that never touch the MoE
    /// or server pools.
    pub fn resolve(
        total: Option<usize>,
        decode: Option<usize>,
        moe: Option<usize>,
        server: Option<usize>,
    ) -> Self {
        Self::resolve_inner(total, decode, moe, server, all_decode_env())
    }

    /// Budget for a CPU-only path (olala, or nemochonk without `--serve`): the
    /// whole total goes to `decode` because the MoE and server pools are never
    /// touched. An explicit `BURN_DECODE_ALL_THREADS` still wins either way.
    pub fn resolve_cpu_only(total: Option<usize>) -> Self {
        let all_decode = match std::env::var("BURN_DECODE_ALL_THREADS") {
            Ok(v) => v == "1",
            Err(_) => true,
        };
        Self::resolve_inner(total, None, None, None, all_decode)
    }

    fn resolve_inner(
        total: Option<usize>,
        decode: Option<usize>,
        moe: Option<usize>,
        server: Option<usize>,
        all_decode: bool,
    ) -> Self {
        let total = total
            .or(env_usize(TOTAL_VAR))
            .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
            .unwrap_or(8)
            .max(1);
        let mut decode = decode
            .or(env_usize(DECODE_VAR))
            .unwrap_or(total.min(64))
            .clamp(1, total);
        let moe = if all_decode {
            0
        } else {
            moe.or(env_usize(MOE_VAR))
                .unwrap_or((decode / 8).clamp(1, 10))
                .clamp(1, total)
        };
        let server = if all_decode {
            0
        } else {
            server
                .or(env_usize(SERVER_VAR))
                .unwrap_or((total / 32).clamp(1, 4))
                .clamp(1, total)
        };
        // Keep the sum within the budget on small hosts; on this 128-CPU machine the
        // defaults (64 + 8 + 4) already leave headroom for other work.
        if decode + moe + server > total {
            decode = if all_decode {
                total
            } else {
                total.saturating_sub(moe + server).max(1)
            };
        }
        Self {
            total,
            decode,
            moe,
            server,
        }
    }

    pub fn from_env() -> Self {
        Self::resolve(None, None, None, None)
    }

    /// Store the resolved budget and build the global Rayon pool at the decode
    /// share. Every other component reads its share from [`CpuBudget::resolved`],
    /// so this must run before the first Rayon iterator, `MOE_POOL` access or
    /// Tokio runtime is built.
    pub fn init(self) {
        debug_assert!(
            BUDGET.get().is_none(),
            "CpuBudget::init runs once, before any pool reads a share"
        );
        let budget = *BUDGET.get_or_init(|| self);
        rayon::ThreadPoolBuilder::new()
            .num_threads(budget.decode)
            .build_global()
            .expect("cpu budget: global Rayon pool initialized before CpuBudget::init");
        // Report what the pool actually got, not just the plan; the lazy pools
        // (MOE_POOL, parked) read the same budget when they first initialize.
        debug_assert_eq!(rayon::current_num_threads(), budget.decode);
        eprintln!(
            "cpu budget: total={} decode={} moe={} server={} (global rayon: {})",
            budget.total,
            budget.decode,
            budget.moe,
            budget.server,
            rayon::current_num_threads()
        );
    }

    /// Whether [`CpuBudget::init`] ran. Pools use this to prefer the resolved
    /// share over their environment fallbacks, which only matter for direct
    /// module users (unit tests, examples) that never init.
    pub fn initialized() -> bool {
        BUDGET.get().is_some()
    }

    /// The budget [`CpuBudget::init`] resolved. Falls back to re-deriving from the
    /// environment only when `init` was never called, so direct users (unit tests)
    /// still work - but that fallback is a guess at the shares, not the width the
    /// global pools were actually built with.
    pub fn resolved() -> Self {
        BUDGET.get().copied().unwrap_or_else(Self::from_env)
    }

    /// When running a GPU-accelerated MoE model (`qwen35moe`), the global decode pool is idle
    /// during token decode and `MOE_POOL` is the primary CPU compute pool. Return the budget
    /// with `moe` expanded to ~5/8 of host threads (capped at 12) unless the caller pinned
    /// `BURN_CPU_THREADS`. Call before [`CpuBudget::init`]: the architecture is known once
    /// the GGUF is open, so the tuning needs no post-init mutation.
    pub fn tuned_for_gpu_moe(self, user_pinned_moe: bool) -> Self {
        if user_pinned_moe || self.moe == 0 {
            return self;
        }
        let target = ((self.total * 5) / 8).clamp(4, 12).min(self.total);
        if target > self.moe {
            eprintln!("cpu budget (gpu-moe): moe={} (was {})", target, self.moe);
            Self {
                moe: target,
                ..self
            }
        } else {
            self
        }
    }

    /// Whether the user explicitly pinned `BURN_CPU_THREADS` before `init()`.
    pub fn moe_env_set() -> bool {
        env_usize(MOE_VAR).is_some()
    }

    /// Tokio reads this at runtime construction, after `init`, so it can use the share.
    pub fn server_workers() -> usize {
        Self::resolved().server
    }
}

/// Threads for a latency-bound decode phase when a path splits its Rayon share
/// between prefill and decode. Decode exposes few parallel tasks, so extra
/// workers only spin: on aarch64 at 64 threads, tg128 is 26.0 tok/s at 32
/// versus 21.8 at 64, while prefill needs the whole budget (pp512 134 tok/s at
/// 64 versus 98 at 32). The cap is a task-count limit, not a fraction of the
/// budget: at 32 threads decode already uses all of them.
pub fn decode_phase_threads(rayon_threads: usize) -> usize {
    rayon_threads.min(32).max(1)
}

fn all_decode_env() -> bool {
    std::env::var("BURN_DECODE_ALL_THREADS").as_deref() == Ok("1")
}

fn env_usize(name: &str) -> Option<usize> {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .filter(|&n| n > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_budget_leaves_headroom() {
        let b = CpuBudget::resolve(Some(128), None, None, None);
        assert_eq!(b.decode, 64);
        assert_eq!(b.moe, 8);
        assert_eq!(b.server, 4);
        assert!(b.decode + b.moe + b.server <= b.total);
    }

    #[test]
    fn small_host_partitions_without_oversubscribing() {
        let b = CpuBudget::resolve(Some(8), None, None, None);
        assert_eq!(b.moe, 1);
        assert_eq!(b.server, 1);
        assert_eq!(b.decode, 6);
        assert!(b.decode + b.moe + b.server <= b.total);
    }

    #[test]
    fn overrides_are_honored_and_clamped() {
        let b = CpuBudget::resolve(Some(16), Some(100), Some(2), Some(3));
        assert_eq!(b.decode, 11); // 16 - 2 - 3
        assert_eq!(b.moe, 2);
        assert_eq!(b.server, 3);
    }

    #[test]
    fn cpu_only_budget_gives_the_whole_total_to_decode() {
        let b = CpuBudget::resolve_inner(Some(32), None, None, None, true);
        assert_eq!((b.decode, b.moe, b.server), (32, 0, 0));
        // The same total split across pools keeps the sum within the total.
        let b = CpuBudget::resolve_inner(Some(32), None, None, None, false);
        assert_eq!((b.decode, b.moe, b.server), (27, 4, 1));
    }

    #[test]
    fn cli_total_keeps_explicit_overrides() {
        let b = CpuBudget::resolve(Some(16), Some(4), Some(2), Some(1));
        assert_eq!(b.decode, 4);
        assert_eq!(b.moe, 2);
        assert_eq!(b.server, 1);
    }

    #[test]
    fn gpu_moe_tuning_expands_moe_unless_pinned() {
        let b = CpuBudget::resolve(Some(128), None, None, None);
        assert_eq!(b.moe, 8);
        // 5/8 of 128 is 80, capped at 12.
        assert_eq!(b.tuned_for_gpu_moe(false).moe, 12);
        // A user-pinned share is left alone.
        assert_eq!(b.tuned_for_gpu_moe(true).moe, 8);
        // A budget already at the cap is left alone.
        let capped = CpuBudget {
            total: 128,
            decode: 64,
            moe: 12,
            server: 4,
        };
        assert_eq!(capped.tuned_for_gpu_moe(false).moe, 12);
        // An all-decode budget (moe == 0) is left alone.
        let all_decode = CpuBudget {
            total: 32,
            decode: 32,
            moe: 0,
            server: 0,
        };
        assert_eq!(all_decode.tuned_for_gpu_moe(false).moe, 0);
    }

    #[test]
    fn decode_phase_caps_at_32_without_undersizing_small_budgets() {
        assert_eq!(decode_phase_threads(64), 32);
        assert_eq!(decode_phase_threads(32), 32);
        assert_eq!(decode_phase_threads(8), 8);
        assert_eq!(decode_phase_threads(1), 1);
    }
}
