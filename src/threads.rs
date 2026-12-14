//! Central CPU thread budget.
//!
//! Every component used to pick its own thread count: Rayon defaulted to all 128 logical
//! CPUs, `MOE_POOL` to 10, and Tokio to 128. That oversubscribes the host and makes results
//! depend on whichever pool happened to initialize first. This module owns one budget and
//! hands each component an explicit share before any pool is created.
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
        let all_decode = std::env::var("BURN_DECODE_ALL_THREADS").as_deref() == Ok("1");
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

    /// Publish the shares through the environment variables each pool already reads,
    /// and remember the resolved budget for later consumers. Rayon's global pool and
    /// `MOE_POOL` are `LazyLock`s, so this must run before either is first touched.
    pub fn init(self) {
        debug_assert!(
            BUDGET.get().is_none(),
            "CpuBudget::init runs once, before any pool reads a share"
        );
        let budget = *BUDGET.get_or_init(|| self);
        // SAFETY: called single-threaded at the top of main, before any pool initializes.
        unsafe {
            std::env::set_var("RAYON_NUM_THREADS", budget.decode.to_string());
            std::env::set_var(MOE_VAR, budget.moe.to_string());
            std::env::set_var(SERVER_VAR, budget.server.to_string());
        }
        eprintln!(
            "cpu budget: total={} decode={} moe={} server={}",
            budget.total, budget.decode, budget.moe, budget.server
        );
    }

    /// The budget [`CpuBudget::init`] resolved. Falls back to re-deriving from the
    /// environment only when `init` was never called, so direct users (unit tests)
    /// still work - but that fallback is a guess at the shares, not the width the
    /// global pools were actually built with.
    pub fn resolved() -> Self {
        BUDGET.get().copied().unwrap_or_else(Self::from_env)
    }

    /// When running a GPU-accelerated MoE model (`qwen35moe`), the global decode pool is idle
    /// during token decode and `MOE_POOL` is the primary CPU compute pool. Expand `MOE_POOL`
    /// to ~5/8 of host threads (capped at 12) unless the caller pinned `BURN_CPU_MOE_THREADS`.
    /// Must be called before `MOE_POOL` is first touched.
    pub fn tune_for_gpu_moe(self, user_pinned_moe: bool) {
        if user_pinned_moe || self.moe == 0 {
            return;
        }
        let target = ((self.total * 5) / 8).clamp(4, 12).min(self.total);
        if target > self.moe {
            // SAFETY: called single-threaded during startup before `MOE_POOL` initializes.
            unsafe {
                std::env::set_var(MOE_VAR, target.to_string());
            }
            eprintln!("cpu budget (gpu-moe): moe={} (was {})", target, self.moe);
        }
    }

    /// Whether the user explicitly pinned `BURN_CPU_MOE_THREADS` before `init()`.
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
    fn cli_total_keeps_explicit_overrides() {
        let b = CpuBudget::resolve(Some(16), Some(4), Some(2), Some(1));
        assert_eq!(b.decode, 4);
        assert_eq!(b.moe, 2);
        assert_eq!(b.server, 1);
    }

    #[test]
    fn decode_phase_caps_at_32_without_undersizing_small_budgets() {
        assert_eq!(decode_phase_threads(64), 32);
        assert_eq!(decode_phase_threads(32), 32);
        assert_eq!(decode_phase_threads(8), 8);
        assert_eq!(decode_phase_threads(1), 1);
    }
}
