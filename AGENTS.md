# For coding agents

[`CONTRIBUTING.md`](./CONTRIBUTING.md) is the project's conventions: provenance, setup,
checks, numerics, performance, style, commits. Read it first. This file adds what an agent
in particular gets wrong here.

## Slop warning

This codebase is largely AI-generated and heavily experimental. Be skeptical of existing
code, comments and docs: a pattern being there does not make it correct, and a comment
explaining a hack does not make the hack right. The reference implementations and
`docs/kernel-specs.md`, not the nearest existing function, define correct behavior.

## Working here

- The worktree you were started in is yours. This repository usually has many worktrees
  and branches checked out at once; do not edit, rebase or clean another one.
- The fast gates are `cargo check --workspace --all-targets`, `cargo test --workspace`
  and `cargo fmt --all --check`. `cargo check --workspace --no-default-features` catches
  `#[cfg]` mistakes in the backend split.
- GPU work needs a GPU and a model file: `--selftest` for kernel correctness, `--bench`
  for timings. If you cannot run them, say that plainly; never report a kernel as
  verified because it compiled.
- Do not download models, weights or tokenizers, and never commit one. Do not assume a
  checkpoint exists at the default `--model` path.
- Do not invent benchmark numbers. Run the benchmark, quote the output, and include the
  hardware, backend and quantization; otherwise say no measurement was made.
- Renovate owns dependency bumps. Touch `Cargo.toml` versions only when the change
  requires it, and leave `Cargo.lock` to cargo.

## Know which layer you are editing

- `src/kernels.rs` - CubeCL kernels (the `#[cube]` DSL). They must compile for both CUDA
  and wgpu: no backend-specific intrinsics, no host-only types.
- `src/gpu.rs` - device buffers and launch wrappers around those kernels; the raw CubeCL
  handles live here.
- `src/quant.rs` - repacking GGML blocks into the 4-byte-aligned kernel layouts.
- `src/cpu_moe.rs`, `src/vec.rs`, `src/q8k.rs` - CPU paths: SIMD behind `#[cfg]` and
  `#[target_feature]`, selected once at startup through `VecBackend`. Every new format or
  architecture is one more impl there, not a new `match` at the call sites.
- `src/model.rs`, `src/model/`, `src/inkling2*.rs`, `src/kolibri.rs`, `src/olala/`,
  `src/olmicro.rs`, `src/embed.rs` - per-architecture weights and forwards.
- `src/generate.rs`, `src/server.rs`, `src/tokenizer.rs`, `src/radix.rs`,
  `src/sampler.rs` - the runtime around the model: one generation turn shared by the CLI
  and the HTTP server, KV cache, tokenizer, sampling.
- `src/threads.rs` - the single CPU thread budget. Pools are initialized from it once.
- `crates/model-loader` (package `lm-loader`) - backend-neutral file formats, layouts,
  dequantization and config/inventory validation. It must never depend on burn or CubeCL.
- `docs/kernel-specs.md` - the numeric contract of the kernels. If your change alters
  math, reduction order, tolerance or edge cases, the spec changes in the same commit.

## Unslop rules

The failure modes below are what to avoid.

**Comments**
- Default to no comment. Add one only when the *why* is non-obvious: a hidden constraint,
  a workaround for a specific bug, an invariant a reader would break without warning.
- Do not restate what the names say, cite the task/PR/session, or leave commented-out
  code. Git is the history.
- A paragraph of justification for three lines of code means the code needs simplifying,
  or the justification belongs in the commit message or `docs/kernel-specs.md`.

**Dead weight**
- No speculative abstraction for a single call site: no knob, trait, env variable or
  feature flag without a second caller that needs it today.
- No error handling or fallback for a case the caller's guarantees rule out.
- `#[allow(dead_code)]` does not keep something "just in case": delete it.

**Tests**
- Test the project's logic, not the standard library: no assertion that would hold for
  any correct implementation of the primitive underneath.
- One test at the real decision point beats a test added so that "added a function, added
  a test" is true.
- GPU kernels are tested by `--selftest` against the CPU reference, not by a unit test
  that only checks shapes.

**Numerics**
- Do not "improve" a reduction order, a tolerance or a rounding choice because it looks
  cleaner. Match the reference math and the spec; if the spec is wrong, fix it with
  evidence.
- Never report a kernel as passing without the selftest output.

**Scope**
- Stay inside what you were asked for. When work surfaces a different subsystem, stop
  and report before editing it; agreement that an idea has merit is not authorization.
- A signature change that cascades through many call sites is a point to confirm the
  shape before the mechanical part.
- A change that was reverted once needs fresh, explicit confirmation to try again.

## Kernel-change checklist

1. Read the kernel's section in `docs/kernel-specs.md` first; it names the shapes,
   reduction order, tolerance and negative controls.
2. Change the CubeCL kernel and the CPU reference together when the math changes.
3. `cargo check --workspace --all-targets` and `cargo check --workspace --no-default-features`.
4. `--selftest` on the affected kernels: `SELFTEST_FILTER=<label> SELFTEST_M=<m,...>` for a
   targeted A/B, the full run before claiming success.
5. `--bench` for a performance claim; quote the numbers with hardware and shape.
6. Update the spec if any contract moved, and say in the pull request what you ran.

## Commits

[Conventional Commits](https://www.conventionalcommits.org/): `type(scope): summary`,
imperative, scope is the area (`cpu_moe`, `vec`, `kernels`, `server`, `model-loader`,
`ci`, ...), `!` for a breaking change. The body says why, what was measured, and what was
verified. When a commit was significantly assisted by a tool, add
`Assisted-by: AGENT:MODEL`; never `Co-Authored-By:` for an agent, and never a
`Signed-off-by:` for someone else.
