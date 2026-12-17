# Quokka llama.cpp oracle

The pinned secondary reference for the `quokka` architecture (Matilda-Quokka 1 40B),
in the spirit of the other oracle entries: pin the oracle, the weights and the recipe,
and only claim what was actually built and run.

## Pins

- llama.cpp base: tag `b13085` (`aa16847d7c49c1094d076dc8e1cdd2413b485a98`).
- Patch: `tools/oracle/quokka-architecture.patch`, from
  `Maincode/Matilda-Quokka-1-40B-GGUF` (`llama.cpp/0001-quokka-architecture.patch`),
  sha256 `269260b4068989cba22b3533a1306de60f56e69afe3ef39791ea8a2656f24b20`.
  It applies cleanly to `b13085` (`git apply --check`).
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

## Status

This is a secondary oracle by necessity, not by rank: it is the only quokka
implementation available outside the model author's own tooling. It is gateable
only for what was demonstrated above - the patched build runs the pinned file and
produces timings; it is not a logits-level parity reference until its outputs are
dumped and compared.
