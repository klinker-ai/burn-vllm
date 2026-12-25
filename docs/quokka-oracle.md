# Quokka / Hy4 llama.cpp oracle

The pinned secondary reference for the `quokka` architecture (Matilda-Quokka 1 40B)
and for `hy_v4_flash` (Hy4-flash / Hy4.1-flash GGUFs), in the spirit of the other
oracle entries: pin the oracle, the weights and the recipe, and only claim what
was actually built and run.

## Pins

- llama.cpp base for `quokka`: tag `b13085` (`aa16847d7c49c1094d076dc8e1cdd2413b485a98`,
  2026-12-07).
- Patch: `tools/oracle/quokka-architecture.patch`, from
  `Maincode/Matilda-Quokka-1-40B-GGUF` (`llama.cpp/0001-quokka-architecture.patch`),
  sha256 `269260b4068989cba22b3533a1306de60f56e69afe3ef39791ea8a2656f24b20`.
  It applies cleanly to `b13085` (`git apply --check`).
- llama.cpp base for `hy_v4_flash`: PR #32517 head
  `6234f7e6b5a0dfabd9e6d5918f3ff7f881504b5a` (branch `hy4-flash`, via
  `git fetch origin pull/32517/head:hy4-flash`), per the AngelSlim
  Hy4.1-flash-GGUF README (fetched 2026-12-24), which states the support
  is not merged and instructs checking out the PR branch. The PR itself
  was closed unmerged on 2026-11-26. Empirical 2026-12-24, CPU-only
  builds on this host: release `v1.2.0` (`d05926e...`) and current master
  both refuse the AngelSlim Hy4.1-flash Q4_K_M shards at model load -
  `per_layer_token_embd.weight` is bare F8_E4M3 without the companion
  `.scale` tensor that `ggml_needs_scale` requires (check present in
  `src/llama-model-loader.cpp` on both) - and ik_llama.cpp master also
  fails to load the file. The PR #32517 head build loads and runs the
  same shards (222.68 B params recognized). burn-vllm loads them through
  its own `hy_v4_flash` path, which reads the table without a scale.
- The quokka patch does NOT apply to `v1.2.0` (`git apply --check` fails on
  `src/llama-arch.h` and `src/llama-model.cpp`, verified 2026-12-24 on a shallow
  clone), so the Matilda-Quokka recipe below stays pinned to `b13085`.
- Weights measured: `Matilda-Quokka-1-40B-Q4_K_M.gguf`, 24,333,398,304 bytes,
  sha256 `d0bde88a1025f24dc2ca199b2980e33e7c929ecc3fc976cae8373e5d1947a616`,
  repo `Maincode/Matilda-Quokka-1-40B-GGUF` at revision
  `6ab5a41f4ae27297d2be76e0d4afbc649adada77` (license per that repo's README).
- Host: aarch64 Ampere Altra, 128 cores, 4 NUMA nodes; CPU-only build.

## Build

```sh
git checkout b13085
git apply tools/oracle/quokka-architecture.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
cmake --build build -j 32
```

ggml selects `-mcpu=ampere1a+crc+dotprod+i8mm+nosve+nosme` on this host.

## Measure

llama.cpp (32 threads pinned to one NUMA node):

```sh
taskset -c 0-31 ./build/bin/llama-bench -m Matilda-Quokka-1-40B-Q4_K_M.gguf \
    -p 512 -n 128 -t 32 -r 3 -o md
```

burn-vllm (same file, same pinning, `--cpu-threads 32`), with 512 prompt ids via
`QWEN35_PROMPT_IDS` and `--raw -n 128 --temp 0`.

## Recorded result (2026-12-17)

| engine | pp512 tok/s | tg128 tok/s | peak RSS |
|---|---:|---:|---:|
| llama.cpp b13085 + patch | 33.13 +/- 0.48 | 2.70 | ~44.6 GiB |
| burn-vllm (quokka + tekken) | ~3.01 | 1.41 | ~45.5 GiB |

Caveats: `llama-bench` sizes the context to the test (640 tokens) while burn-vllm
ran with its default 8192-token KV capacity, and llama.cpp stores f16 KV where the
CPU path stores f32. Prompt token sequences differ (generated vs synthetic ids),
both raw, no chat template.

## Logits parity (2026-12-17)

Pins unchanged. The timing oracle was extended to a logits oracle: a small helper
(`tools/oracle/llama_logits.cpp`, built against the same patched tree) loads the
pinned file, runs a fixed token-id prompt and dumps the raw pre-softmax logits of
every step; burn-vllm dumps the same rows through `QWEN35_LOGITS`.

Prompt: the first 10 ids of "The quick brown fox jumps over the lazy dog."

```
760 3841 13477 37550 33075 888 279 15217 5388 13
```

Both sides then greedily decode 8 steps and both choose the same ids:

```
271 760 3841 13477 37550 33075 888 279
```

Dump format (both sides): little-endian `u32 rows`, `u32 vocab`, then
`rows * vocab` f32 values. Row 0 is the logits after the prompt prefill (last
position), row i+1 the logits after generated token i was fed back. The burn-vllm
writer stores the two counts as i32, which is the same bytes for these values.

llama.cpp side: `n_gpu_layers=0`, 32 threads, `n_ctx = prompt + steps + 8`,
`n_batch = n_ubatch = 10` so the prompt is one ubatch like burn-vllm's prefill
chunk, decode one token at a time.

```sh
g++ -O2 -std=c++17 -I llama-quokka/include -I llama-quokka/ggml/include \
    tools/oracle/llama_logits.cpp -o /tmp/opencode/llama_logits \
    -L llama-quokka/build/bin -Wl,-rpath,/tmp/opencode/llama-quokka/build/bin \
    -lllama -lggml -lggml-base -lggml-cpu
taskset -c 0-31 /tmp/opencode/llama_logits \
    Matilda-Quokka-1-40B-Q4_K_M.gguf /tmp/opencode/llama.bin 8 760,3841,13477,37550,33075,888,279,15217,5388,13
taskset -c 0-31 env \
    QWEN35_PROMPT_IDS=760,3841,13477,37550,33075,888,279,15217,5388,13 \
    QWEN35_LOGITS=/tmp/opencode/burn.bin \
    target/release/burn-vllm --model Matilda-Quokka-1-40B-Q4_K_M.gguf --raw \
    -n 8 --temp 0 --cpu-threads 32 --ctx 32 -p ignored
```

Measured per step (vocab 248320; `maxabs` on raw logits, KL in nats with both
sides softmaxed at temperature 1, cosine over the full row):

| step | maxabs | cosine | top-1 | KL(llama‖burn) | KL(burn‖llama) |
|---:|---:|---:|:---:|---:|---:|
| 0 (prefill) | 7.04 | 0.9826 | 271 | 9.2e-2 | 8.1e-2 |
| 1 | 3.43 | 0.9868 | 760 | 9.2e-2 | 1.1e-1 |
| 2 | 1.78 | 0.9968 | 3841 | 4.4e-2 | 3.9e-2 |
| 3 | 2.66 | 0.9947 | 13477 | 7.9e-4 | 1.2e-3 |
| 4 | 2.12 | 0.9966 | 37550 | 8.3e-4 | 1.2e-3 |
| 5 | 3.47 | 0.9931 | 33075 | 1.2e-3 | 1.5e-3 |
| 6 | 2.84 | 0.9947 | 888 | 1.4e-4 | 2.3e-4 |
| 7 | 2.49 | 0.9973 | 279 | 2.0e-4 | 3.0e-4 |
| 8 | 4.12 | 0.9866 | 15217 | 1.3e-3 | 6.4e-4 |

Band: max abs diff <= 7.05, cosine in [0.9826, 0.9973], KL <= 0.11 either
direction, top-1 9/9, top-5 overlap 4-5 of 5. The logits themselves span roughly
15-26 in magnitude, so the worst row differs by a few units out of ~15.

Caveats:

- Not bit-identical. Top-1 survives these 9 steps, but the step-0 top-1 margin is
  only 0.83 (llama.cpp) vs 0.58 (ours), so a different prompt could flip it.
- KV type is not the visible cause: rerunning the helper with `kv=f32` (the CPU
  path stores f32) gave bit-identical dumps to the default f16 on this
  build/model. The drift is in the quantized matmul/reduction order, not KV
  precision.
- Only the last position of each step is compared in the table above; the
  per-token rows of a prefill are available through the all-position mode below,
  with its own caveat.

## All-position dump (2026-12-17)

Per-position prefill rows can be dumped on both sides for bisecting. Nothing
changes by default: the main dump keeps its format and row 0 is still the last
prompt position.

- llama.cpp: pass `allpos` as an extra argument to `llama_logits` (after the
  prompt, next to `kv=f16|f32`). It requests logits for every batch entry - the
  modern `logits_all`, i.e. `llama_batch_ext_set_output_logits` on each token -
  and writes a second file `<out>.allpos`: same header (`u32 rows`, `u32 vocab`,
  f32 data), one row per prompt token in prompt order. `<out>` is byte-identical
  to a run without the flag.
- burn-vllm: `QWEN35_SEQ_PREFILL=1` prefills token by token, and with
  `QWEN35_LOGITS=<out>` set it also writes `<out>.allpos`, one row per prompt
  token. The main dump keeps its layout (row 0 = last prefill position).

Check, same 10-id prompt as above, 8 threads, no pinning: the main dump has 9
rows on both sides (prefill + 8 decode steps) and `.allpos` has 10 rows. On the
llama.cpp side the last `.allpos` row is bitwise equal to the main dump's row 0
(max abs diff 0). On ours the last `.allpos` row is close to, but not
bit-identical with, the batched prefill row: cosine 0.9783, same top-1 (271),
top-5 overlap 5/5, max abs diff 7.35, KL 0.12 nats either direction.

Caveat: token-by-token prefill is not necessarily bit-identical to the batched
ubatch path. A bisect in `QWEN35_SEQ_PREFILL=1` mode isolates a token boundary,
not the batched arithmetic, and its decode rows diverge from a batched run as a
consequence. Per position it is in fact closer to the llama.cpp per-position
rows (max abs diff <= 1.04, cosine >= 0.9989) than the batched prefill row is
(7.04, 0.9826), so use it to locate a position-level divergence, not to
reproduce the batched numbers.

## Status

This is a secondary oracle by necessity, not by rank: it is the only quokka
implementation available outside the model author's own tooling. It is gateable
for what was demonstrated above - the patched build runs the pinned file,
produces timings, and its per-step logits agree with ours on top-1 for the
recorded prompt with cosine >= 0.98 - but the band is too wide to gate on the
logits themselves.

## Hy4.1-flash comparison (2026-12-24)

Weights: AngelSlim Hy4.1-flash-GGUF Q4_K_M shards
(`Hy4.1-flash-Q4_K_M-0000{1,2}-of-00002.gguf`, 156.78 GiB, 222.68 B params),
in `/mnt/models-3/Hy4.1-flash-GGUF`. Host: same Ampere Altra, CPU-only, both
engines pinned to NUMA node 0 (cores 0-31), 32 threads, warm page cache.

| engine | build | pp512 tok/s | tg128 tok/s |
|---|---|---:|---:|
| llama.cpp | PR #32517 head `6234f7e` | 45.55 +/- 0.55 (3 reps) | 4.63 +/- 0.01 (3 reps) |
| burn-vllm | branch `add-f8-e4m3` (master + F8_E4M3) | ~7.8 (65.4 s wall / 512) | ~2.5 (52.3 s wall / 128) |

burn-vllm wall times include ~0.7 s mmap load and first-touch page faults;
its default prefill is token-by-token (batched prefill is opt-in), the likely
main prefill gap. Other lanes were active on the host during parts of the
runs, so treat the burn-vllm numbers as upper-bound noise.

Engine loadability of these shards (empirical, same day): llama.cpp v1.2.0
and master refuse them (bare F8_E4M3 PLE table without `.scale`,
`ggml_needs_scale`); ik_llama.cpp master also fails; the PR #32517 head build
and burn-vllm load and run them. Strata PR #7120, the README's other endorsed
engine, is also closed unmerged. A one-line patch to current master
(downgrading the `done_getting_tensors` missing-scale throw to a warning;
commit `a0e0368` on branch `loader-tolerance`) makes master load the shards
and generate output identical to the PR #32517 head build on the same prompt
and seed - matmul weights are already scale-checked at creation time, so the
post-pass only ever fired for non-matmul uses such as embedding lookups.
