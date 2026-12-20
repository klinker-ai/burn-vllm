# Benchmark protocol for keep decisions

`--bench` times kernels in one process with a mean over a fixed iteration count. That
number cannot decide whether a change should be kept: unpaired runs manufacture wins
(a change that read 4-6% faster sequentially was 1-2% slower when interleaved), memory
placement alone moves identical code by several percent, and the first passes of a new
shape pay graph capture and lazy module loading. This protocol adds the missing pieces:

- interleaved paired A/B with order swap (`--bench-ab`),
- an A/A calibration that measures the noise floor and derives the keep rule (`--bench-aa`),
- median-of-passes for end-to-end runs,
- a bit-exact determinism gate for dumps (`--bench-gate`),
- an environment record printed with every result.

The modes orchestrate child processes and need no model or device, so they work in any
build. All flags are additive; plain `--bench` is unchanged.

## Arms

An arm is a command, given as `--bench-arm NAME=COMMAND` (repeatable, at most two):

```sh
--bench-arm 'A=./target/release/burn-vllm --model m.gguf --bench'
--bench-arm 'B=env NEMO_SMMLA=1 ./target/release/burn-vllm --model m.gguf --bench'
```

The command is split on whitespace with single/double quotes (no escapes, no shell).
`NAME=` is a label; write `env FOO=1 cmd` to set variables. Every run is a **fresh
process**, so JIT, expert and radix caches cannot leak from one arm into the other. An
arm that wants in-process repeats does them itself and prints one aggregate metric.

## Metric contract

An arm prints its metric as a line `metric=<number>` or `bench_metric=<number>`; the
last such line wins. `--bench` prints `bench_metric=` as the sum of the measured case
times (in microseconds), so isolate the case under test with
`SELFTEST_FILTER=<label>` / `SELFTEST_M=<m,...>` and the value is that case's time.
An arm that prints no metric is measured by wall time, which is the right number for
whole-process arms and a poor one for kernels. The metric is read as a cost (lower is
better: microseconds, seconds); pass `--bench-higher-is-better` for a throughput
metric. The report keeps the raw B/A ratio and also prints the *gain* of B over A
(`A/B` for a cost, `B/A` for throughput), which is what the keep rule uses.

## Interleaved A/B (`--bench-ab`)

Each round runs A-B-B-A; odd rounds run B-A-A-B so neither arm always goes first. With
`--bench-rounds N` (default 3) that is `4N` processes per pair. The report lists every
run (metric and wall time), each arm's median, the B/A ratio, the gain of B over A,
every round's paired gain, and the baseline drift (spread of the A medians across
rounds).

`--bench-floor PCT` cites a floor from an A/A calibration. The verdict is:

- `NEUTRAL` when the gain is inside `1 ± floor` - no keep.
- `KEEP A/B` when it clears the floor, but only if the baseline drift is below half the
  claimed delta. Otherwise `INCONCLUSIVE`: rerun rather than trust the number.
- Without `--bench-floor` the ratio is reported and the verdict is withheld, because a
  keep decision has to cite the floor it beat.

## A/A calibration (`--bench-aa`)

Both arms are the same command, so every ratio is noise. With `--bench-placements N`,
each round exports `BENCH_PLACEMENT=<round % N>` (and `BENCH_PAD_MIB=8 * placement`) to
the arm; `--bench` allocates that pad on the device before the timed buffers, which
moves their physical placement the way the L2-slice / DRAM-channel noise model
describes. The floor is twice the worst round deviation from 1, with a 0.3% minimum
(the corpus's rule), and the keep rule is printed with it:

```
A/A floor for A: 0.429% (worst round deviation 0.214%, minimum 0.300%)
keep rule (from the measured A/A floor):
  keep a change only if all of: (1) the paired A/B ratio clears 1 + 0.429% ...
  (2) every round's ratio agrees with the median's sign, (3) baseline drift is below
  half the claimed delta, (4) 3 fresh confirmation runs keep a median above 1 + 0.214%.
```

Pass that floor to the A/B as `--bench-floor 0.429`.

## Median-of-passes

An end-to-end run reports, next to the mean, the median decode pass:

```
steady state: median pass 14.21 ms, mean 14.40 ms over 63 passes (warm-up: 1 pass(es), first 19.87 ms)
```

Warm-up passes (graph capture, lazy module loading) are excluded from the median and
reported separately; `BENCH_WARMUP` sets how many (default 1). For per-kernel event
timings the mean is still the right statistic (event timers quantize); the median is for
whole steps.

## Determinism gate (`--bench-gate`)

```sh
burn-vllm --bench-gate dump-a --bench-gate dump-b
```

Loads two `NEMO_DUMP` directories (one raw little-endian f32 file per tensor,
`{step:02}_{name}.f32`), compares them bit-exactly and exits non-zero on any
difference. Use it for same-process, same-state identity claims (two dumps of one run,
a determinism check, or a pinned golden). A prefill-vs-per-token comparison that
legitimately reassociates reductions is not an identity claim: use
`Tolerance::SELF_CONSISTENCY` in `src/nemochonk/selftest.rs` for that.

**Cross-process caveat:** greedy `T=0` is *not* reproducible across processes in
general. MoE routing, RAM-fetched expert paths, adaptive caches and reduction order all
differ between runs, so two separate processes can produce different dumps with no bug.
A cross-process mismatch is evidence of non-determinism, not of a wrong kernel: pin the
trajectory, fix placement/adaptation, or compare with a tolerance.

## Environment record

Every protocol run prints the full argv, the executable path and its sha256, the CPU
set (`Cpus_allowed_list`), hardware threads, the thread budget, the model path, the CPU
governor and the load average (with a warning above 1). Cite that block with any number:
a result without its CPU set, thread count, model and binary hash is not reproducible.

## What this does not cover

- GPU power limit / temperature and an exclusive-GPU lock check: read them before a run
  and keep them out of the A/B (both arms must see the same box state).
- Freezing auto-chosen configuration (`--kv-quant auto`, expert slots, thread shares):
  pass explicit values so the two arms differ only in the thing under test.
- Cross-box comparison: pair only on one box; an absolute number needs that box's
  calibration against the judge.
