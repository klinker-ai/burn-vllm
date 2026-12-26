# Contributing

burn-vllm is a Rust/[CubeCL](https://github.com/tracel-ai/cubecl) inference engine for GGUF
and safetensors checkpoints (Qwen3.5 MoE, Inkling-2, Kolibri, Olmicro, Olala, Clipstral).
Bug reports, kernels, model support, documentation and benchmarks are all welcome.

Be respectful in issues and reviews. One topic per pull request. Never commit model
weights, tokenizers or other model data.

## Provenance and third-party code

This project is a port: the model math comes from reference implementations (vllm.cpp,
llama.cpp, Hugging Face `modeling_*` code) and from papers. Read them for behavior and
math; do not copy them carelessly.

- **Check the license before bringing code in.** This repository is MIT. Third-party code
  keeps its copyright and license notice; if the terms are incompatible with MIT, or the
  provenance is unclear, stop and ask before including it.
- **Cite the reference.** A ported algorithm names its source in the module or function
  docs (project, file, function), so a reviewer can compare the math side by side.
- **`docs/kernel-specs.md` is the contract.** It is written so that another backend can
  reimplement a kernel from the spec without reading our CubeCL. When you change a
  kernel's math, reduction order, tolerance or edge cases, update the spec in the same
  change.
- **Weights stay out of the tree.** GGUF, safetensors, tokenizer files and dumps belong in
  a cache directory, passed with `--model` / `--tokenizer`. `.gitignore` only covers
  `target/`, so this one is on you.

## AI-assisted contributions

AI tools are welcome, with two rules:

1. **You are accountable.** You must have reviewed, tested and understood every line you
   submit, and be able to explain its behavior. Unreviewed agent output is not a
   contribution.
2. **Be transparent.** A commit significantly assisted by a tool carries an
   `Assisted-by: AGENT:MODEL` trailer (kernel format), for example
   `Assisted-by: Claude:claude-opus-5-5`. List specialized analysis tools after the
   model. Do not use `Co-Authored-By:` for this, and do not add a `Signed-off-by:` on
   someone else's behalf.

## Getting started

You need [rustup](https://rustup.rs/) and a stable toolchain; the crates use edition 2024.
There is no declared MSRV; CI builds with the current stable compiler. No CUDA toolkit or
nvcc is needed: kernels are CubeCL, compiled at runtime (NVRTC on CUDA, WGSL/SPIR-V on
wgpu).

```sh
cargo build --release                      # default features: cuda + wgpu
cargo build --release --no-default-features --features cpu   # CPU-only build
cargo build --release --no-default-features --features wgpu  # wgpu only
```

Run it with your own model file (the built-in `--model` default is a snapshot path on the
author's machine):

```sh
./target/release/burn-vllm --model model.gguf --prompt "Why is the sky blue?" -n 64
./target/release/burn-vllm --backend wgpu --model model.gguf --prompt "..."
./target/release/burn-vllm --model model.gguf --serve 127.0.0.1:8000
```

`--selftest` checks GPU kernels against CPU references on real tensors from the GGUF, and
`--bench` times decode-shaped kernels. Both need a model file; the kernel comparison is
only meaningful on a GPU backend:

```sh
./target/release/burn-vllm --model model.gguf --selftest
SELFTEST_FILTER=attn SELFTEST_M=1,8 ./target/release/burn-vllm --model model.gguf --selftest
./target/release/burn-vllm --model model.gguf --bench
```

`--bench` is a single-process mean and does not decide whether a change is kept. Keep
decisions use the paired protocol in [`docs/bench-protocol.md`](./docs/bench-protocol.md)
(`--bench-ab`, `--bench-aa`, `--bench-gate`) and cite the measured A/A floor.

## Checks

This is what CI runs (`.github/workflows/ci.yml`) on x86_64 and aarch64:

```sh
cargo fmt --all --check                                # x86_64 job only
cargo check --locked --workspace --all-targets
cargo check --locked --workspace --no-default-features
cargo test --locked --workspace
```

Run the same locally, plus clippy (not in CI yet, but expected):

```sh
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

`cargo test` covers the CPU-side unit tests. Tests that need a real checkpoint are opt-in
and skip when it is absent: `BURN_TEST_GGUF=path/to.gguf` and
`BURN_TEST_TOKENIZER_JSON=path/to/tokenizer.json`. GPU kernel correctness is gated by
`--selftest`, so a kernel change without a selftest run is unverified, not done.

If you cannot run something (no GPU, no model), say so in the pull request instead of
implying it passed.

## Where things live

[`README.md`](./README.md#layout) has the file-by-file table. The rules behind it:

- The root package is a single binary crate: every module is declared in `src/main.rs`
  and there is no `lib.rs`. Add a module there or it does not build.
- `examples/` are standalone binaries that include shared modules with
  `#[path = "../src/..."] mod ...;` (see `examples/inkling2_selfspec.rs`). If an example
  needs a new module, declare it in the example too.
- `crates/model-loader` (package `lm-loader`) is backend-neutral: GGUF/safetensors
  parsing, GGML block layouts, dequantization, per-architecture config and inventory
  validation. It must not depend on burn or CubeCL.
- `docs/kernel-specs.md` is the backend-neutral kernel contract; `docs/olmicro.md`
  records one model family's architecture and what has been verified.
- Keep the README layout table true when you add, move or rename a file.

## Numerics

Correctness here means matching the reference math within a documented tolerance, not
looking plausible.

- Accumulation is `f32`; quantized block scales are applied per block. The reduction
  order is part of the result, and `docs/kernel-specs.md` records it per kernel.
- The CPU path is the reference for the GPU kernels (`--selftest`). Cross-architecture
  differences are expected; a refactor that should not change results must be
  bit-identical on the same host (see the note in `src/vec.rs`).
- Do not change a tolerance, a reduction order or an edge case without a reason and a
  matching update to the spec. Tolerances are evidence, not knobs.
- Negative controls matter: a kernel must not write out of bounds on padding lanes, and
  must reject a bad layout at load time rather than compute garbage.

## Performance

This is an inference engine; speed is a feature, but only measured speed counts.

- Measure before and after: `--bench` for decode-shaped kernels, `BURN_PROF=1` for
  per-phase forward timings (it synchronizes the device, so use it for attribution, not
  for throughput), and wall-clock tokens/s for end-to-end.
- Report the hardware, backend, quantization, context length and shape with any number
  you quote. Numbers from different hosts or models do not compare.
- Watch for host synchronizations in the decode loop, extra allocations per token, and
  expert-cache misses. The expert residency budget is sized by `--vram-gb` /
  `--expert-slots`.
- Thread pools come from `src/threads.rs` and its budget (`--cpu-threads`,
  `BURN_CPU_BUDGET`). Do not create another Rayon or Tokio pool ad hoc.
- Experimental fast paths stay behind an opt-in environment variable until measured;
  the default is the correct, portable path.

## Style

- `rustfmt` with default settings (100-column code width); no `rustfmt.toml`. Edition 2024.
- Module-level `//!` docs on every module; `///` docs on public items, including what the
  numeric contract of a kernel wrapper is.
- Comments say *why*, briefly: a hidden constraint, a workaround, an invariant. Do not
  restate the code or cite a task, commit or issue number.
- No dead code and no unused dependencies; do not park experiments behind
  `#[allow(dead_code)]`.
- Error handling: `anyhow` at the binary boundary (`Result`, `bail!`, `ensure!` with
  context); `crates/model-loader` keeps its typed error enums (`LayoutError`,
  `ParseError`, `ValidationError`, ...). Do not flatten a typed error into a string.
- `unsafe` is accepted where it buys something real: SIMD in `src/cpu_moe.rs`, raw CubeCL
  handles in `src/gpu.rs`. Keep it local, justify it with `// SAFETY:`, and prefer the safe
  wrapper. CubeCL kernels in `src/kernels.rs` use the `#[cube]` DSL and need no `unsafe`.
- Tests live next to the code in `#[cfg(test)] mod tests`, at the decision point (a
  branch, an edge case, a regression), not as a mirror of every function.

## Commits and pull requests

- Branch off `master`; open the pull request against `klinker-ai/burn-vllm`.
- Commits follow [Conventional Commits](https://www.conventionalcommits.org/):
  `type(scope): summary`, imperative, one topic per commit. Types: `feat`, `fix`,
  `perf` (quote the numbers), `refactor`, `docs`, `test`, `build`, `ci`, `chore`.
  The scope is the area touched: `cpu_moe`, `vec`, `kernels`, `server`, `model-loader`,
  `ci`, ... Examples: `feat(cpu_moe): NEON DotProd dots for Q5_K`,
  `fix(server): handle a stop sequence at the stream boundary`,
  `perf(model): avoid a host sync per decode step`.
- A breaking change is marked `!` after the type/scope and explained in the body.
- Body: what changed, why, what you measured, and what you ran (tests, selftest, which
  hardware/backend). Quote numbers rather than adjectives.
- Keep the pull request itself short. Title in the commit format above; body in plain
  prose, first person singular ("I", not "we"), no section headers or bold labels, no
  marketing adjectives, no restating the diff. Prefer "could" over "could be possible".
  Link logs and benchmark receipts instead of pasting them. If the body needs a table
  of contents, split the change into smaller pull requests.
- `Cargo.lock` is committed. Renovate updates dependencies; do not hand-bump a crate
  unless the change needs it.
- Add the `Assisted-by:` trailer when it applies (see above).
