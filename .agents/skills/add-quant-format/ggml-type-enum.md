# GGML type ids and burn-vllm registration status

Upstream enum per ggml `ggml.h` / `docs/gguf.md`; ggml 1.0 (Nov 2025) added
the 41+ entries. Verify against the current ggml source before implementing
anything — never guess a block layout. Status checked 2026-12-24 against
`crates/model-loader/src/formats.rs` (25 registered formats; Q5_0, Q2_K and
Q2_0 landed in PR #162, F8_E4M3 in this PR).

| id | name | registered | notes |
|----|------|-----------|-------|
| 0 | F32 | yes | |
| 1 | F16 | yes | |
| 2 | Q4_0 | yes | |
| 3 | Q4_1 | no | legacy round-to-nearest |
| 4–5 | Q4_2, Q4_3 | removed upstream | do not use |
| 6 | Q5_0 | yes | landed in PR #162; legacy, 9 tensors in local scan |
| 7 | Q5_1 | yes | host-dequant only on GPU |
| 8 | Q8_0 | yes | |
| 9 | Q8_1 | no | legacy; rarely a weight type |
| 10 | Q2_K | yes | landed in PR #162; 344 tensors in local scan, incl. a full model (Kolibri-1-Q2_K) |
| 11 | Q3_K | yes | |
| 12 | Q4_K | yes | |
| 13 | Q5_K | yes | |
| 14 | Q6_K | yes | |
| 15 | Q8_K | no | mostly an activation type upstream |
| 16 | IQ2_XXS | yes | host-dequant only on GPU |
| 17 | IQ2_XS | yes | host-dequant only on GPU |
| 18 | IQ3_XXS | yes | |
| 19 | IQ1_S | yes | host-dequant only on GPU |
| 20 | IQ4_NL | yes | |
| 21 | IQ3_S | yes | |
| 22 | IQ2_S | yes | |
| 23 | IQ4_XS | yes | host-dequant only on GPU |
| 24–28 | I8, I16, I32, I64, F64 | no | integer/wide types, rare as weights |
| 29 | IQ1_M | yes | host-dequant only on GPU |
| 30 | BF16 | yes | |
| 31–33 | Q4_0_4_4/4_8/8_8 | removed upstream | do not use |
| 34 | TQ1_0 | no | ternary, upstream |
| 35 | TQ2_0 | no | ternary, upstream |
| 36–38 | IQ4_NL_4_4/4_8/8_8 | removed upstream | do not use |
| 39 | MXFP4 | yes | |
| 40 | NVFP4 | yes | host-dequant only on GPU |
| 41 | Q1_0 | no | ggml 1.0 |
| 42 | Q2_0 | yes | landed in PR #162; ggml 1.0, 73 tensors in local scan (unsloth Inkling-2-Mini UD-*) |
| 43 | F8_E4M3 | yes | ggml 1.0; 3 tensors in local scan (AngelSlim Hy4.1-flash-GGUF `per_layer_token_embd.weight`, one per shard-2 file) |
| 142 | PQ2_0 | no | prism-ml custom (Ternary Bonsai), NOT upstream; 402 tensors in local scan |
| 143 | PTQ1_0 | no | prism-ml custom (Ternary Bonsai), NOT upstream |

Custom ids (142/143) are out of scope for quant-support PRs: upstream ggml
does not define them (llama.cpp tracks them only as an open feature request).
Track as a research issue instead.

## Last empirical scan (2026-12-21)

140 GGUF files under `/mnt/models` and `/mnt/models-3`, header-only scan with
`scan-gguf-types.py`. Raw ids appearing but not registered at scan time.
Update 2026-12-22: Q5_0 (6), Q2_K (10) and Q2_0 (42) landed in PR #162 and
are now registered. Update 2026-12-24: F8_E4M3 (43) registered (this PR);
only the custom prism-ml ids (142/143) remain
unsupported:

| id | tensors | where | status |
|----|---------|-------|--------|
| 6 (Q5_0) | 9 | unsloth MTP drafts (`hc_attn_up`/`hc_ffn_up`), Inkling-2-Mini-UD-IQ4_XS experts | registered in #162 |
| 10 (Q2_K) | 344 | Kolibri-1-Q2_K (301, full model), GSQ-RCO IQ3_S/IQ3_XXS mixes, kolibri apex token_embd, DeepSeek-V4.1 donor ffn_down_exps | registered in #162 |
| 42 (Q2_0) | 73 | unsloth Inkling-2-Mini UD-IQ1_M/UD-IQ1_S/UD-IQ2_XXS/UD-Q2_K_XL `ffn_down_exps` | registered in #162 |
| 43 (F8_E4M3) | 3 | AngelSlim Hy4.1-flash-GGUF shard-2 files (`per_layer_token_embd.weight`) | registered in this PR |
| 142 (PQ2_0) | 402 | prism-ml Ternary-Bonsai-2-27B-PQ2_0 (custom) | still unsupported |

Re-run the scan after adding models; update this table and the registered
column when formats land.
