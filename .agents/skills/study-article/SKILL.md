---
name: study-article
description: Study an article, paper, or project (URL or local path) against burn-vllm and prepare draft research issues for relevant techniques we do not already cover. Load when the user shares a link and asks to study, evaluate, or turn it into research issues.
---

# Study an article into research issues

## Steps

1. **Fetch the source.** Use `gh api` / raw URLs for GitHub and HF repos (README, FORMAT/spec docs, docs/), web search for papers. Prefer primary material (spec, conformance vectors, docs/) over README marketing.
2. **Extract claims.** List the technical claims relevant to burn-vllm: model architectures, quant formats, weight-decode/kernel techniques, KV-cache and long-context ideas, serving/runtime. For each, record the claim, the source section, and whether the source *verifies* it (benchmarks, conformance vectors, reference code) or only *asserts* it.
3. **Check existing coverage before drafting anything:**
   - code: `grep -rli <technique> src crates docs` in the repo
   - quant formats: `crates/model-loader/src/formats.rs`, `docs/kernel-specs.md`, `crates/model-loader/EXL3.md`-style format docs
   - existing research issues: `gh issue list --repo klinker-ai/burn-vllm --label research --state all`
   - merged work: `gh pr list --repo klinker-ai/burn-vllm --state merged`
4. **Draft research issues for genuine gaps only**, following the existing style: title like `research: <topic>` or `<Name> (<source>, <date>): <one-line claim> — review and fit assessment`. Body: source link, the claim and its evidence status, why it matters for burn-vllm (name the layer: model-loader / kernels / cpu_moe / runtime), what already exists, and the first verification step. One issue per distinct technique; apply the `research` label when filing.
5. **Present drafts to the user. Never file an issue without explicit go-ahead.**

## Conventions

- Distinguish *verified by the source* (ran benchmarks, ships conformance vectors) from *asserted* (marketing claims).
- For format specs, note the license: spec text under CC BY is fine to read and implement from; check code licenses before copying anything (clean-room rules in AGENTS.md apply).
- Cross-reference related open research issues instead of duplicating them.
