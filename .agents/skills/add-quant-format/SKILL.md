---
name: add-quant-format
description: Load when adding support for a new GGML/GGUF quant format to burn-vllm (registry row, host dequant, CPU/GPU kernels), when a checkpoint fails with UnsupportedGgmlType, or when asked which quant formats are missing. The invocation may name target formats after the skill name, e.g. /add-quant-format Q2_K Q2_0.
---

# Add a quant format

## Pick the targets first

- The invocation line may carry target format names after the skill name
  (`/add-quant-format Q2_K Q2_0`). Those names are the formats to add. When
  several are named, confirm the list and the order with the user before
  starting; one format per branch/PR.
- When no targets are named, do not guess: run `scan-gguf-types.py` over the
  local model directories, cross-check the raw ids against `ggml-type-enum.md`
  and the registry in `crates/model-loader/src/formats.rs`, present the missing
  set with where each appears, and ask the user which formats to focus on.
- Never start implementing a format the user has not picked.

## Depth policy

- Minimum acceptable PR: registry row + host dequant + scalar CPU dot + tests +
  the kernel-specs contract section. CPU-only is the floor; a format that
  compiles and runs a recorded fallback is visible, not silent.
- Nice to have: SIMD kernels for the host architecture (aarch64: the `neon::`
  and dotprod columns of `dot_kernels!`; x86_64: the `avx2::` column). Verify
  on local hardware only.
- GPU (CubeCL) kernels only when they can be verified (`--selftest` on a GPU
  host). Otherwise keep `GpuPath::DequantF32` and say so in the PR body.
- Never report a kernel as verified without having run it; say plainly what
  was not run.

## Procedure (per format)

1. **Identify the format.** Map the raw GGUF type id to its canonical name via
   `ggml-type-enum.md`, then get the block layout from the upstream ggml
   source (`ggml.h` block struct + `ggml-quants.c` `dequantize_row_*`). Never
   guess a layout; for types newer than what you know, fetch the current ggml
   source. Custom non-upstream ids (e.g. prism-ml 142/143) are out of scope
   for these PRs — track them as a research issue instead.
2. **Registry and enum** (`crates/model-loader`): add the `GgmlType` variant
   in `src/ggml.rs` (enum, `COUNT`, `ALL`, `index` arms), the `FORMATS` row in
   `src/formats.rs` (`name`, `gguf_id`, `block_elems`/`block_bytes`, `kind`,
   `decode`, `codebook`, `gpu`, `caps` — set capability bits only as actually
   implemented), and the `dq_*` host decoder in `src/ggml.rs` following the
   existing `chunks_exact` pattern. Match the upstream reduction order
   exactly; do not "improve" it. The completeness tests
   (`every_variant_has_exactly_one_row`,
   `decoders_match_registered_block_geometry`) fail the build until the enum,
   `ALL`, `FORMATS` and the decoder agree — every registered format must have
   a host decoder that writes every element of the block.
3. **CPU matrix** (`src/cpu_moe.rs`, `dot_kernels!`): add one row per format.
   The scalar column must be populated (the build fails otherwise); `[]`
   records a fallback for the other columns. Let the compiler enumerate the
   other exhaustive matches on `GgmlType` (dispatch in `src/vec.rs`, model
   code) — they fail the build until handled; generic dequant fallbacks need
   nothing.
4. **GPU**: only for `GpuPath::Native(id)` — the comptime `decode` branch in
   `src/kernels.rs`, the `repack` arm in `src/quant.rs`, the launch wrapper in
   `src/gpu.rs`. Otherwise `DequantF32`: correct, slower, and visible in the
   startup `quant:` report.
5. **Numerics contract**: add a `docs/kernel-specs.md` section (shapes,
   reduction order, tolerance, negative controls) and golden tests before
   merging, and update the supported-formats list in section 1. If the math
   changes, the spec changes in the same commit.
6. **Verify**: `cargo fmt --all --check`,
   `cargo check --workspace --all-targets`,
   `cargo check --workspace --no-default-features`,
   `cargo test --workspace` (or `-p lm-loader` for loader-only changes). When
   a local checkpoint carries the format, add an env-gated real-weight test
   (pattern: `crates/model-loader/tests/exl3_checkpoint.rs`,
   `engram_sidecar.rs`) and run it against the real file.
7. **Commit and PR**: one format per branch off master, in a separate worktree
   so other lanes are undisturbed. Conventional commit, scope matching the
   layers touched (`model-loader`, `cpu_moe`, `kernels`), `Assisted-by` trailer
   per AGENTS.md. The PR body states what was run and what was not. Do not
   push or open the PR without the user's go-ahead.

## Support files

- `ggml-type-enum.md` — upstream GGML type id table with burn-vllm
  registration status and the last empirical scan of local checkpoints. Keep
  it updated when formats land.
- `scan-gguf-types.py` — GGUF header scanner:
  `python3 scan-gguf-types.py <dir>...` prints every raw tensor type id per
  file and flags ids missing from the registry (registered set inline, keep in
  sync with `ggml-type-enum.md`).
