# Continuous batching: scheduler, per-sequence block tables, ragged decode

Status: proposal for milestone 2. Milestone 1 (paged KV cache, block-table
indirection, shared prefix blocks) is implemented in `src/radix.rs` /
`src/model.rs`; this document describes how to admit and run several sequences per
step without changing any sequence's output.

## 1. Where we are

- `KvPool` holds fixed-size physical pages (`KV_PAGE_SIZE = 16` tokens) of
  FP16-packed K/V for every full-attention layer (plus the MTP layer).
  `PageAllocator` owns the free list, per-page reference counts and radix-tree
  ownership. `State::page_table` is the per-sequence logical-block -> physical-page
  map, uploaded to `State::page_table_buf`.
- `RadixTree` caches page-aligned prefixes. `match_prefix` pins the matched pages
  (refcount += 1) and returns the GDN checkpoint at the match boundary;
  `insert_prefix` marks pages as radix-owned; `evict_one` frees unreferenced LRU
  leaves. A prefix can therefore be shared by any number of sequences.
- The runtime is strictly single-sequence: one engine thread in `src/server.rs`
  runs queued jobs one at a time, and `generate.rs` alternates chunked prefill
  with single-token decode (optionally MTP speculation) for one `State`.
- `State` also owns the hybrid model's non-KV state: per GDN layer a convolution
  rolling state and an SSM recurrent state (plus rollback snapshots for MTP).
  These are per-sequence and are *not* shared through the radix tree; a cached
  prefix is only reusable together with a `GdnCheckpoint`.

The goal of milestone 2 is to replace "one State per step" with "a set of
sequences per step" while keeping each sequence's arithmetic identical to what
it is today.

## 2. Target architecture

```
            ┌──────────── Scheduler (host) ────────────┐
 jobs ───►  │ waiting ──admit──► running ──finish──► ✕  │
            │    ▲                 │  │                 │
            │    └── preempt ◄─────┘  └──► swapped      │
            └───────────────────┬──────────────────────┘
                                │ BatchPlan
                                ▼
                     ┌──── Model::forward_batch ────┐
                     │ per-row pos / block-table    │
                     │ paged attention (ragged)     │
                     │ batched GDN + MoE            │
                     └──────────────┬───────────────┘
                                    │ logits for selected rows
                                    ▼
                            sampler / detokenizer
```

### 2.1 Core data structures

```rust
/// Logical position -> physical page for one sequence.
/// `pages.len() == ceil(num_tokens / KV_PAGE_SIZE)`.
pub struct BlockTable {
    pages: Vec<u32>,        // mirrors the sequence's page_table_buf
    num_tokens: usize,     // tokens whose KV is materialized
}

pub struct Sequence {
    id: SeqId,
    tokens: Vec<u32>,        // prompt + generated (the full context)
    num_computed: usize,    // KV materialized for tokens[..num_computed]
    block_table: BlockTable,
    gdn: GdnState,          // per-layer conv + ssm device buffers
    sampler: SamplerState,
    prefix_hit: usize,      // radix-matched prefix
    max_new: usize,
    stop: Vec<u32>,
    status: SeqStatus,      // Waiting | Running | Swapped | Finished
    arrival: u64,
}

pub struct GdnState {
    conv: Vec<Option<Buf>>,  // [(conv_k - 1) * conv_dim] per GDN layer
    ssm: Vec<Option<Buf>>,   // [ssm_nv * ssm_dk * ssm_dk] per GDN layer
}

/// One forward step. Rows are tokens, grouped by sequence.
pub struct BatchPlan {
    rows: Vec<Row>,          // one per token fed this step
    num_tokens: usize,
    logits_rows: Vec<usize>, // rows whose logits are sampled
}

pub struct Row {
    seq: SeqId,
    pos: usize,             // absolute position of this token
    block_table_off: usize, // offset into the concatenated page-table buffer
}
```

The scheduler keeps `waiting: VecDeque<SeqId>`, `running: Vec<SeqId>`,
`swapped: Vec<SeqId>`, and a block budget derived from
`PageAllocator::free_count()` plus the reserve kept for radix hits.

### 2.2 Scheduler step

1. **Admit** waiting sequences in FIFO order while
   `running.len() < max_seqs`, the batch token budget allows at least one
   chunk/decode row, and the sequence can obtain its next blocks (after radix
   match and, if needed, preemption). Admission runs `match_prefix` once and
   restores the GDN checkpoint if the prefix has one.
2. **Plan** each running sequence: a prefill chunk (`num_computed < tokens.len()`),
   otherwise one decode token. Chunks are rounded so that prefill ends on a
   `KV_PAGE_SIZE` boundary whenever possible, which keeps the prefix cacheable.
3. **Build** `BatchPlan` and a concatenated `page_table_buf` (one row per
   sequence, `Row::block_table_off` selects it) plus `pos[row]`.
4. **Forward** once over the ragged batch.
5. **Sample** only `logits_rows`; append the chosen token, advance
   `num_computed`, and finish sequences that hit a stop token or `max_new`.
6. **Release**: unpin finished blocks; optionally `cache_sequence` their aligned
   prefix in the radix tree; return unused blocks to `PageAllocator`.

### 2.3 Preemption

When the pool cannot satisfy the next step:

- Prefer **recompute**: drop the sequence's blocks (keeping its tokens and a GDN
  checkpoint at an aligned prefix if one exists), move it to `waiting`, and
  re-prefill later. Cheap when the radix tree already holds the prefix.
- Otherwise **swap**: copy the GDN state and block table to host memory, keep
  the pages pinned or release them, and restore on resume. GDN state is the
  dominant cost (`ssm_nv * ssm_dk^2 + (conv_k - 1) * conv_dim` f32 per layer),
  so swapping is a last resort.

Victim selection is LRU over running sequences, preferring sequences with a
large un-cached suffix (most recompute cost) only after fair-queue candidates.

## 3. Kernel and model changes

### 3.1 Paged attention over ragged rows

Today `attn_prep_paged` and `attention_paged` take a uniform `pos0`, `t` rows
and a single `page_table`. A batch needs, per row `r`:

- `pos0[r]` for RoPE and the causal range,
- `local_len[r]` (prefill chunk length; 1 for decode),
- `table_off[r]` into the concatenated block table,
- the row's KV head mapping (unchanged).

Kernel signature additions: `pos0: &[u32]`, `table_off: &[u32]`. Inside the key
loop, replace `page_table[s / page_sz]` with
`page_table[table_off[r] + s / page_sz]` and `nkeys = pos0[r] + local_len[r] + 1`.
The causal predicate for a prefill chunk also needs the chunk's start position:
keys `s < pos0[r]` are always visible, keys in `[pos0[r], pos0[r] + local_len[r])`
are visible up to the local row index.

The split-K plan currently depends on `(t, nh, nkeys)`. Splitting changes the
floating-point reduction order, so to preserve exactness the plan must be a
function of each row's own `nkeys` and be identical to the single-sequence plan
for that row (or split-K must be disabled in the exactness test). This is the
single most important numerical risk in the batching milestone.

### 3.2 GDN layers

GDN is a per-token recurrence with per-sequence state. Two options:

1. **State gather (preferred)**: add a `state_idx[row]` indirection so each row
   reads/writes its sequence's conv/ssm buffers. The kernel already processes
   rows independently; the state pointer becomes a lookup.
2. **Per-sequence launches**: run the GDN kernel once per sequence over its
   slice. Simpler and exact, but loses batching benefit for 30 of the 40 layers.

Snapshots for MTP rollback become per-sequence as well.

### 3.3 MoE and LM head

The MoE router/combine already operate on `t` rows, so a ragged batch works
unchanged; only the routing readback latency grows with the batch. The LM head
should run only on `logits_rows` (last token of each sequence, or every row when
the caller asks for all logits).

### 3.4 MTP

Speculative decoding verifies `k + 1` positions per sequence and rolls back GDN
state on rejection. Batching verify windows across sequences is possible but
multiplies the snapshot memory by the batch size. Recommended: keep MTP on the
single-sequence path for milestone 2 and batch plain decode first; revisit once
the ragged kernels are stable.

## 4. Risks and mitigations

| Risk | Why it matters | Mitigation |
|---|---|---|
| Numerical drift from varied split-K / tile shapes | The gate is exact token and logit equality | Make kernel reduction order depend only on a row's own `(pos, local_len, nkeys)`; force `nsplit = 1` in the exactness tests; compare per-row logits bit-for-bit against single-sequence runs |
| KV exhaustion / thrashing | Admission can starve or livelock | Reserve blocks for the worst-case next step; preempt before allocating; cap `max_seqs` and batch tokens |
| Fragmentation | Fixed 16-token blocks waste the tail block per sequence | Small (<= 15 tokens each); share full blocks via the radix tree; CoW for a shared tail (`PageAllocator::writable`) |
| Radix eviction of live blocks | Must never free a pinned page | `evict_one` already skips `refs > 0`; add an invariant test `free + active + cached == num_pages` under churn |
| GDN state memory / swapping | Dominates preemption cost | Recompute from a radix checkpoint when possible; swap only as a last resort; bound swapped sequences |
| Exactness vs FP16 KV | The paged pool stores FP16-packed K/V, while the old contiguous reference was f32 | If bit-identity with the f32 path is required, add an f32 page variant; otherwise define the gate against a single-sequence run of the same paged path |
| MTP rollback with batches | Snapshots are per sequence and large | Defer MTP batching (section 3.4) |
| Dynamic shapes | No CUDA graph capture for ragged batches | Keep the eager path; graph-capture only fixed-shape decode subgraphs if profiling demands it |
| Fairness / latency | Long prefills can starve decode | Chunked prefill with a per-step token budget and a decode-first policy |
| Radix checkpoint correctness | A reused prefix needs matching GDN state | Only accept a prefix match at a checkpoint boundary (`MatchMode::NeedGdn`), as today |

## 5. Implementation plan

1. **2a - Scheduler skeleton**: `Sequence`, `BlockTable`, admission/finish/
   release, still running one sequence per forward. Unit-test block accounting
   and CoW.
2. **2b - Ragged decode**: per-row `pos0`/`table_off` in the paged attention
   kernels; batched GDN via `state_idx`; batched MoE; exactness gate comparing
   `[A]` alone vs `[A, B, C]` batched.
3. **2c - Batched chunked prefill**: per-row local lengths and causal masks;
   align chunks to block boundaries for radix caching.
4. **2d - Preemption and radix integration**: recompute/swap policies, prefix
   caching of finished sequences, stress tests with random lengths.
5. **2e - MTP in batches** (optional).

## 6. Testing

- Allocator/radix/CoW unit tests (already in `src/radix.rs::tests`) extended
  with multi-sequence forks and churn, asserting the page accounting invariant.
- Kernel exactness: contiguous vs paged gather (done), then single-sequence vs
  batched paged attention on the same K/V, bit-for-bit per row.
- End-to-end (needs a model checkpoint): fixed prompt alone vs interleaved with
  other sequences; compare generated token ids and logits exactly.
- Soak test: mixed prompt lengths, arrivals, preemptions, radix hits; assert no
  page leaks and stable throughput.

## 7. Open questions

- Should the per-sequence block table live in one device buffer with row
  offsets (one upload per step), or one buffer per sequence (more copies, less
  bookkeeping)?
- How much of the GDN recurrence can be batched before the state gather costs
  more than per-sequence launches?
- What is the admission policy under a fixed block budget: worst-case reserve
  per sequence or optimistic over-admission with preemption?
- Do we need an f32 KV variant to make the exactness gate bit-identical with
  the historical contiguous path, or is a same-path single-vs-batched gate
  sufficient?
