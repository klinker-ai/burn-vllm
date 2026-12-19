//! Paged KV-cache pool and RadixAttention prefix tree with GDN state checkpoints.
//!
//! Full-attention layers store packed K/V in fixed-size physical pages
//! (`KV_PAGE_SIZE` tokens): FP16-packed (`u32`, 2x f16 per word) by default, or
//! per-head symmetric INT8 + `f32` scale (`KvQuant::Q8`, ~49% VRAM savings). A sequence
//! owns a *block table* mapping each logical block of its context to a physical page;
//! `PageAllocator` owns the free list and the per-page reference counts, so a cached
//! prefix block can be shared by any number of sequences. A radix tree tracks cached
//! prefix blocks and evicts unreferenced leaf blocks in LRU order when physical pages run
//! low; evicted leaves can be offloaded to host RAM (`RadixTree::with_host_offload`) and
//! restored to VRAM on a later prefix match.
//!
//! Because Qwen3.5 is a hybrid Gated-DeltaNet + full-attention architecture, a reusable
//! prefix requires both the full-attention KV pages and a GDN recurrent/conv state
//! checkpoint at or before the matched prefix length.

use crate::gpu::{Buf, Gpu};
use std::collections::HashMap;
use std::sync::Arc;

pub const KV_PAGE_SIZE: usize = 16;

/// Host-RAM snapshot of all GDN layers' recurrent and convolution states at a prefix boundary.
#[derive(Clone)]
pub struct GdnCheckpoint {
    /// Conv rolling state per layer (`None` for full-attention layers).
    pub conv: Vec<Option<Vec<f32>>>,
    /// SSM recurrent state per layer (`None` for full-attention layers).
    pub ssm: Vec<Option<Vec<f32>>>,
    /// Main-model normed hidden state at the last token before the checkpoint (`[hidden]`).
    pub last_hidden: Option<Vec<f32>>,
}

/// KV cache precision.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvQuant {
    /// FP16-packed KV (2 bytes/element).
    #[default]
    F16,
    /// Per-head symmetric INT8 KV + `f32` scale (~1.015 bytes/element, ~49% VRAM savings).
    Q8,
}

/// User-facing KV precision selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum KvQuantMode {
    /// Automatically choose `Q8` on low-VRAM cards (<=12.5 GiB) with `max_ctx >= 4096`
    /// or whenever FP16 KV would exceed 25% of VRAM; otherwise `F16`.
    #[default]
    Auto,
    F16,
    Q8,
}

impl KvQuantMode {
    pub fn resolve(
        self,
        total_vram_bytes: usize,
        n_attn_layers: usize,
        num_pages: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> KvQuant {
        match self {
            Self::F16 => KvQuant::F16,
            Self::Q8 => KvQuant::Q8,
            Self::Auto => {
                let f16_bytes =
                    KvPool::bytes_for(n_attn_layers, num_pages, n_kv, head_dim, KvQuant::F16);
                let ctx = num_pages * KV_PAGE_SIZE;
                let low_vram = total_vram_bytes <= (12usize << 30) + (512usize << 20);
                if (low_vram && ctx >= 4096) || f16_bytes.saturating_mul(4) > total_vram_bytes {
                    KvQuant::Q8
                } else {
                    KvQuant::F16
                }
            }
        }
    }
}

/// Host-RAM copy of one physical KV page across all full-attention layers.
#[derive(Clone)]
pub struct HostKvPage {
    k_words: Vec<Vec<u32>>,
    v_words: Vec<Vec<u32>>,
    k_scales: Vec<Vec<u32>>,
    v_scales: Vec<Vec<u32>>,
    bytes: usize,
}

impl HostKvPage {
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

/// Host-side bookkeeping for the fixed-size KV pages backing a [`KvPool`]: the free list,
/// per-page reference counts and radix-tree ownership.
///
/// A page is free iff `refs == 0 && !in_radix`. `alloc_page` hands out a free page with
/// `refs = 1`; `pin`/`unpin` track active sequences (and radix prefix matches), and a page
/// cached in the radix tree stays allocated after its last sequence unpins it until the
/// tree evicts it. Sharing a page (`share`) makes `refs > 1`; `writable` then returns a
/// private replacement so a sequence can append to a shared block without mutating it
/// (copy-on-write).
///
/// This type deliberately owns no device buffers, so the allocator policy is unit-testable
/// without a GPU.
pub struct PageAllocator {
    num_pages: usize,
    free_pages: Vec<u32>,
    /// Number of active sequences / prefix matches holding each page. The radix tree's
    /// ownership is tracked separately in `in_radix` (one implicit owner per cached page).
    refs: Vec<u32>,
    in_radix: Vec<bool>,
}

// Sharing / copy-on-write is exercised by the allocator tests today and will be used by
// the continuous-batching scheduler, so keep the full API in non-test builds.
#[cfg_attr(not(test), allow(dead_code))]
impl PageAllocator {
    pub fn new(num_pages: usize) -> Self {
        Self {
            num_pages,
            free_pages: (0..num_pages as u32).rev().collect(),
            refs: vec![0; num_pages],
            in_radix: vec![false; num_pages],
        }
    }

    pub fn num_pages(&self) -> usize {
        self.num_pages
    }

    pub fn free_count(&self) -> usize {
        self.free_pages.len()
    }

    pub fn active_count(&self) -> usize {
        self.refs.iter().filter(|&&c| c > 0).count()
    }

    pub fn cached_count(&self) -> usize {
        self.in_radix.iter().filter(|&&b| b).count()
    }

    pub fn ref_count(&self, page: u32) -> u32 {
        self.refs[page as usize]
    }

    pub fn is_cached(&self, page: u32) -> bool {
        self.in_radix[page as usize]
    }

    /// Allocate one physical page, evicting an unreferenced LRU radix leaf if needed.
    pub fn alloc_page(&mut self, radix: &mut RadixTree) -> Option<u32> {
        if let Some(p) = self.take_free() {
            return Some(p);
        }
        if radix.evict_one(&self.refs, &mut self.in_radix, &mut self.free_pages) {
            return self.take_free();
        }
        None
    }

    fn take_free(&mut self) -> Option<u32> {
        let p = self.free_pages.pop()?;
        debug_assert_eq!(self.refs[p as usize], 0);
        debug_assert!(!self.in_radix[p as usize]);
        self.refs[p as usize] = 1;
        Some(p)
    }

    /// Pin an existing page for an active sequence or a matched prefix.
    pub fn pin(&mut self, page: u32) {
        debug_assert!(self.refs[page as usize] >= 1 || self.in_radix[page as usize]);
        self.refs[page as usize] += 1;
    }

    /// Unpin a page when a sequence releases it. If not retained in the radix tree,
    /// returns immediately to the free list.
    pub fn unpin(&mut self, page: u32) {
        let idx = page as usize;
        debug_assert!(self.refs[idx] > 0);
        self.refs[idx] -= 1;
        if self.refs[idx] == 0 && !self.in_radix[idx] {
            // A page must never be on the free list and owned at the same time.
            debug_assert!(!self.free_pages.contains(&page));
            self.free_pages.push(page);
        }
    }

    /// Add another owner to `page` (a forked sequence or a shared prefix block).
    pub fn share(&mut self, page: u32) {
        debug_assert!(self.refs[page as usize] > 0);
        self.refs[page as usize] += 1;
    }

    /// Whether writing `page` in place would corrupt another owner's KV data.
    pub fn needs_copy(&self, page: u32) -> bool {
        self.refs[page as usize] > 1 || self.in_radix[page as usize]
    }

    /// Make `page` writable by the calling sequence. Returns `page` itself when it is
    /// already private, or a freshly allocated page (releasing one reference to the old
    /// one) whose KV contents the caller must copy from `page` before writing. Returns
    /// `None` only when the pool is exhausted.
    pub fn writable(&mut self, page: u32, radix: &mut RadixTree) -> Option<u32> {
        if !self.needs_copy(page) {
            return Some(page);
        }
        let fresh = self.alloc_page(radix)?;
        self.unpin(page);
        Some(fresh)
    }

    /// Mark a page as owned by a radix tree node (if not already marked).
    fn mark_radix(&mut self, page: u32) {
        self.in_radix[page as usize] = true;
    }
}

/// Physical paged KV pool shared across active sequences and cached RadixAttention prefixes.
pub struct KvPool {
    pub page_size: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub quant: KvQuant,
    /// Per full-attention layer (including optional MTP layer):
    /// - `F16`: `[num_pages, page_size, n_kv, hd/2]` u32
    /// - `Q8`:  `[num_pages, page_size, n_kv, hd/4]` u32
    pub k_pools: Vec<Buf>,
    pub v_pools: Vec<Buf>,
    /// Per full-attention layer `f32` per-head scales (`[num_pages, page_size, n_kv]`, Q8 only;
    /// F16 pools carry a 1-word dummy so indexing is unconditional).
    pub k_scales: Vec<Buf>,
    pub v_scales: Vec<Buf>,
    /// Free list, reference counts and radix ownership for the pages in `k_pools`/`v_pools`.
    pub pages: PageAllocator,
}

impl KvPool {
    /// Exact VRAM byte footprint for a `KvPool` with the given geometry and precision.
    pub fn bytes_for(
        n_attn_layers: usize,
        num_pages: usize,
        n_kv: usize,
        head_dim: usize,
        quant: KvQuant,
    ) -> usize {
        let slots = num_pages * KV_PAGE_SIZE * n_kv;
        match quant {
            KvQuant::F16 => n_attn_layers * 2 * slots * (head_dim / 2) * 4,
            KvQuant::Q8 => n_attn_layers * 2 * (slots * (head_dim / 4) * 4 + slots * 4),
        }
    }

    pub fn new(
        gpu: &Gpu,
        n_attn_layers: usize,
        num_pages: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> Self {
        Self::new_with_quant(gpu, n_attn_layers, num_pages, n_kv, head_dim, KvQuant::F16)
    }

    pub fn new_with_quant(
        gpu: &Gpu,
        n_attn_layers: usize,
        num_pages: usize,
        n_kv: usize,
        head_dim: usize,
        quant: KvQuant,
    ) -> Self {
        match quant {
            KvQuant::F16 => assert_eq!(head_dim % 2, 0, "FP16-packed KV requires even head_dim"),
            KvQuant::Q8 => assert_eq!(head_dim % 4, 0, "Q8-packed KV requires head_dim % 4 == 0"),
        }
        let words_per_head = match quant {
            KvQuant::F16 => head_dim / 2,
            KvQuant::Q8 => head_dim / 4,
        };
        let words_per_layer = num_pages * KV_PAGE_SIZE * n_kv * words_per_head;
        let scales_per_layer = match quant {
            KvQuant::F16 => 1,
            KvQuant::Q8 => num_pages * KV_PAGE_SIZE * n_kv,
        };
        let (k_pools, v_pools, k_scales, v_scales) =
            gpu.client.memory_persistent_allocation((), |_| {
                let mut ks = Vec::with_capacity(n_attn_layers);
                let mut vs = Vec::with_capacity(n_attn_layers);
                let mut ksc = Vec::with_capacity(n_attn_layers);
                let mut vsc = Vec::with_capacity(n_attn_layers);
                for _ in 0..n_attn_layers {
                    ks.push(gpu.alloc(words_per_layer));
                    vs.push(gpu.alloc(words_per_layer));
                    ksc.push(gpu.alloc(scales_per_layer));
                    vsc.push(gpu.alloc(scales_per_layer));
                }
                (ks, vs, ksc, vsc)
            });
        Self {
            page_size: KV_PAGE_SIZE,
            n_kv,
            head_dim,
            quant,
            k_pools,
            v_pools,
            k_scales,
            v_scales,
            pages: PageAllocator::new(num_pages),
        }
    }

    /// Allocate one physical page, evicting an unreferenced LRU radix leaf if needed.
    pub fn alloc_page(&mut self, radix: &mut RadixTree) -> Option<u32> {
        self.pages.alloc_page(radix)
    }

    /// Allocate one physical page; when VRAM pages are full, offloads the evicted LRU
    /// radix leaf to host RAM (if `radix.host_offload_budget > 0`) instead of discarding it.
    pub fn alloc_page_with_offload(&mut self, gpu: &Gpu, radix: &mut RadixTree) -> Option<u32> {
        let Self {
            k_pools,
            v_pools,
            k_scales,
            v_scales,
            pages,
            page_size,
            n_kv,
            head_dim,
            quant,
            ..
        } = self;
        let view = KvView {
            k_pools: k_pools.as_slice(),
            v_pools: v_pools.as_slice(),
            k_scales: k_scales.as_slice(),
            v_scales: v_scales.as_slice(),
            page_size: *page_size,
            n_kv: *n_kv,
            head_dim: *head_dim,
            quant: *quant,
        };
        alloc_page_offload(&view, pages, radix, gpu)
    }

    /// Match a cached prefix, restoring any matched host-offloaded nodes back to VRAM.
    pub fn match_prefix_restore(
        &mut self,
        radix: &mut RadixTree,
        gpu: &Gpu,
        tokens: &[u32],
        mode: MatchMode,
        leave_last: bool,
    ) -> PrefixMatch {
        let Self {
            k_pools,
            v_pools,
            k_scales,
            v_scales,
            pages,
            page_size,
            n_kv,
            head_dim,
            quant,
            ..
        } = self;
        let view = KvView {
            k_pools: k_pools.as_slice(),
            v_pools: v_pools.as_slice(),
            k_scales: k_scales.as_slice(),
            v_scales: v_scales.as_slice(),
            page_size: *page_size,
            n_kv: *n_kv,
            head_dim: *head_dim,
            quant: *quant,
        };
        radix.match_prefix_restoring(tokens, &view, pages, gpu, mode, leave_last)
    }

    /// Unpin a page when a sequence releases it.
    pub fn unpin(&mut self, page: u32) {
        self.pages.unpin(page);
    }

    pub fn free_count(&self) -> usize {
        self.pages.free_count()
    }
}

/// Read-only view of a pool's device buffers and geometry, for host<->device page copies.
/// Constructed field-wise so callers can hold it alongside `&mut PageAllocator`.
struct KvView<'a> {
    k_pools: &'a [Buf],
    v_pools: &'a [Buf],
    k_scales: &'a [Buf],
    v_scales: &'a [Buf],
    page_size: usize,
    n_kv: usize,
    head_dim: usize,
    quant: KvQuant,
}

impl KvView<'_> {
    fn words_per_page(&self) -> usize {
        let wph = match self.quant {
            KvQuant::F16 => self.head_dim / 2,
            KvQuant::Q8 => self.head_dim / 4,
        };
        self.page_size * self.n_kv * wph
    }

    fn scales_per_page(&self) -> usize {
        match self.quant {
            KvQuant::F16 => 0,
            KvQuant::Q8 => self.page_size * self.n_kv,
        }
    }

    /// Copy one physical page across all full-attention layers from VRAM to host RAM.
    fn read_page_to_host(&self, gpu: &Gpu, page_id: u32) -> HostKvPage {
        let n_layers = self.k_pools.len();
        let wpp = self.words_per_page();
        let spp = self.scales_per_page();
        let w_off = page_id as usize * wpp;
        let s_off = page_id as usize * spp;
        let mut k_words = Vec::with_capacity(n_layers);
        let mut v_words = Vec::with_capacity(n_layers);
        let mut k_scales = Vec::with_capacity(n_layers);
        let mut v_scales = Vec::with_capacity(n_layers);
        let mut bytes = 0usize;
        for ai in 0..n_layers {
            let kw = gpu.read_u32_range(&self.k_pools[ai], w_off, wpp);
            let vw = gpu.read_u32_range(&self.v_pools[ai], w_off, wpp);
            bytes += (kw.len() + vw.len()) * 4;
            k_words.push(kw);
            v_words.push(vw);
            if spp > 0 {
                let ks = gpu.read_u32_range(&self.k_scales[ai], s_off, spp);
                let vs = gpu.read_u32_range(&self.v_scales[ai], s_off, spp);
                bytes += (ks.len() + vs.len()) * 4;
                k_scales.push(ks);
                v_scales.push(vs);
            }
        }
        HostKvPage {
            k_words,
            v_words,
            k_scales,
            v_scales,
            bytes,
        }
    }

    /// Restore a host-RAM [`HostKvPage`] into VRAM physical page `dst_page_id`.
    fn write_page_from_host(&self, gpu: &Gpu, dst_page_id: u32, saved: &HostKvPage) {
        let n_layers = self.k_pools.len();
        let wpp = self.words_per_page();
        let spp = self.scales_per_page();
        let w_off = dst_page_id as usize * wpp;
        let s_off = dst_page_id as usize * spp;
        let mut writes = Vec::with_capacity(n_layers * if spp > 0 { 4 } else { 2 });
        for ai in 0..n_layers {
            writes.push((&self.k_pools[ai], w_off, saved.k_words[ai].clone()));
            writes.push((&self.v_pools[ai], w_off, saved.v_words[ai].clone()));
            if spp > 0 {
                writes.push((&self.k_scales[ai], s_off, saved.k_scales[ai].clone()));
                writes.push((&self.v_scales[ai], s_off, saved.v_scales[ai].clone()));
            }
        }
        gpu.write_many(writes);
    }
}

/// Allocate one page, offloading an evicted LRU radix leaf to host RAM when the tree has
/// a host-offload budget; plain LRU eviction otherwise.
fn alloc_page_offload(
    view: &KvView,
    pages: &mut PageAllocator,
    radix: &mut RadixTree,
    gpu: &Gpu,
) -> Option<u32> {
    if let Some(p) = pages.take_free() {
        return Some(p);
    }
    if radix.evict_one_offload(view, pages, gpu) {
        pages.take_free()
    } else {
        None
    }
}

type BlockKey = [u32; KV_PAGE_SIZE];

/// Physical pages backing a radix node: resident in VRAM, or offloaded to host RAM so
/// prefix reuse survives VRAM KV eviction.
enum NodePages {
    Vram(Vec<u32>),
    Host(Vec<HostKvPage>),
}

impl NodePages {
    fn len(&self) -> usize {
        match self {
            Self::Vram(v) => v.len(),
            Self::Host(h) => h.len(),
        }
    }

    fn host_bytes(&self) -> usize {
        match self {
            Self::Vram(_) => 0,
            Self::Host(h) => h.iter().map(HostKvPage::bytes).sum(),
        }
    }
}

struct RadixNode {
    /// Page-aligned token blocks along this incoming edge (`len % KV_PAGE_SIZE == 0`).
    tokens: Vec<u32>,
    /// Physical KV pages (resident in VRAM or offloaded to host RAM) 1:1 with blocks.
    pages: NodePages,
    /// Optional GDN state checkpoint valid right after `tokens` of this node.
    gdn_ckpt: Option<Arc<GdnCheckpoint>>,
    /// Children keyed by their first `KV_PAGE_SIZE`-token block.
    children: HashMap<BlockKey, usize>,
    parent: Option<usize>,
    last_access: u64,
}

pub struct PrefixMatch {
    /// Number of matched tokens (multiple of `KV_PAGE_SIZE`).
    pub matched_tokens: usize,
    /// Pinned physical page IDs for `0..matched_tokens / KV_PAGE_SIZE`.
    pub pages: Vec<u32>,
    /// GDN checkpoint at `matched_tokens`, if that boundary has one. `NeedGdn` only
    /// matches such boundaries, so it is always `Some` there when `matched_tokens > 0`.
    pub gdn_ckpt: Option<Arc<GdnCheckpoint>>,
}

/// How a prefix match may end. `Any` accepts the longest block-aligned match; `NeedGdn`
/// only accepts boundaries that have a checkpoint to restore GDN state from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum MatchMode {
    Any,
    NeedGdn,
}

/// Radix prefix tree mapping `KV_PAGE_SIZE`-aligned token blocks to physical KV pages
/// and optional GDN state checkpoints.
pub struct RadixTree {
    nodes: Vec<Option<RadixNode>>,
    free_ids: Vec<usize>,
    clock: u64,
    max_gdn_ckpts: usize,
    gdn_ckpt_count: usize,
    host_offload_budget: usize,
    host_offload_used: usize,
    pub host_offloads: u64,
    pub host_restores: u64,
}

/// Result of the shared prefix walk: per-node (node_id, blocks taken, checkpoint at the
/// node end), the deepest checkpoint boundary paired with its checkpoint, and the total
/// matched blocks.
struct PrefixWalk {
    path: Vec<(usize, usize, Option<Arc<GdnCheckpoint>>)>,
    best: Option<(usize, Arc<GdnCheckpoint>)>,
    pos_blocks: usize,
}

impl RadixTree {
    pub fn new(max_gdn_ckpts: usize) -> Self {
        Self::with_host_offload(max_gdn_ckpts, 0)
    }

    pub fn with_host_offload(max_gdn_ckpts: usize, host_offload_budget: usize) -> Self {
        let root = RadixNode {
            tokens: Vec::new(),
            pages: NodePages::Vram(Vec::new()),
            gdn_ckpt: None,
            children: HashMap::new(),
            parent: None,
            last_access: 0,
        };
        Self {
            nodes: vec![Some(root)],
            free_ids: Vec::new(),
            clock: 0,
            max_gdn_ckpts,
            gdn_ckpt_count: 0,
            host_offload_budget,
            host_offload_used: 0,
            host_offloads: 0,
            host_restores: 0,
        }
    }

    /// Attach a checkpoint to a node. This and `clear_checkpoint` are the only places that
    /// adjust `gdn_ckpt_count`, so the count cannot drift from the tree.
    fn attach_checkpoint(&mut self, id: usize, ckpt: Arc<GdnCheckpoint>) {
        let node = self.nodes[id].as_mut().expect("checkpoint node must exist");
        if node.gdn_ckpt.is_none() {
            self.gdn_ckpt_count += 1;
        }
        node.gdn_ckpt = Some(ckpt);
    }

    fn clear_checkpoint(&mut self, id: usize) {
        if let Some(node) = self.nodes[id].as_mut()
            && node.gdn_ckpt.take().is_some()
        {
            self.gdn_ckpt_count = self.gdn_ckpt_count.saturating_sub(1);
        }
    }

    fn debug_assert_ckpt_count(&self) {
        debug_assert_eq!(
            self.gdn_ckpt_count,
            self.nodes
                .iter()
                .filter(|n| n.as_ref().is_some_and(|n| n.gdn_ckpt.is_some()))
                .count(),
            "gdn_ckpt_count drifted from the tree"
        );
    }

    fn alloc_node(&mut self, node: RadixNode) -> usize {
        if let Some(id) = self.free_ids.pop() {
            self.nodes[id] = Some(node);
            id
        } else {
            let id = self.nodes.len();
            self.nodes.push(Some(node));
            id
        }
    }

    fn free_node(&mut self, id: usize) {
        if let Some(node) = self.nodes[id].as_ref() {
            let hb = node.pages.host_bytes();
            self.host_offload_used = self.host_offload_used.saturating_sub(hb);
            self.clear_checkpoint(id);
            self.nodes[id] = None;
            self.free_ids.push(id);
            self.debug_assert_ckpt_count();
        }
    }

    fn block_key(tokens: &[u32]) -> BlockKey {
        tokens[..KV_PAGE_SIZE].try_into().unwrap()
    }

    /// Split node `nid` after `keep_blocks` (`1 <= keep_blocks < node.pages.len()`).
    fn split_node(&mut self, nid: usize, keep_blocks: usize) {
        let orig = self.nodes[nid].take().unwrap();
        debug_assert!(keep_blocks >= 1 && keep_blocks < orig.pages.len());
        let keep_toks = keep_blocks * KV_PAGE_SIZE;
        let child_tokens = orig.tokens[keep_toks..].to_vec();
        let (parent_pages, child_pages) = match orig.pages {
            NodePages::Vram(mut v) => {
                let tail = v.split_off(keep_blocks);
                (NodePages::Vram(v), NodePages::Vram(tail))
            }
            NodePages::Host(mut h) => {
                let tail = h.split_off(keep_blocks);
                (NodePages::Host(h), NodePages::Host(tail))
            }
        };
        let child_key = Self::block_key(&child_tokens);
        let child = RadixNode {
            tokens: child_tokens,
            pages: child_pages,
            gdn_ckpt: orig.gdn_ckpt,
            children: orig.children,
            parent: Some(nid),
            last_access: orig.last_access,
        };
        let child_id = self.alloc_node(child);
        // Reparent grandchildren to `child_id`.
        let grand_ids: Vec<usize> = self.nodes[child_id]
            .as_ref()
            .unwrap()
            .children
            .values()
            .copied()
            .collect();
        for gid in grand_ids {
            if let Some(g) = self.nodes[gid].as_mut() {
                g.parent = Some(child_id);
            }
        }
        let mut parent_children = HashMap::new();
        parent_children.insert(child_key, child_id);
        self.nodes[nid] = Some(RadixNode {
            tokens: orig.tokens[..keep_toks].to_vec(),
            pages: parent_pages,
            gdn_ckpt: None,
            children: parent_children,
            parent: orig.parent,
            last_access: orig.last_access,
        });
        // The checkpoint moved from the old node to the new child. Ownership changed, not
        // the number of checkpoints, so `gdn_ckpt_count` is deliberately untouched here.
        self.debug_assert_ckpt_count();
    }

    /// Shared prefix walk. When `through_host` is false, the walk stops at the first
    /// host-offloaded node (its pages are not addressable as VRAM page IDs); when true,
    /// host nodes are walked so a later restore can materialize them.
    fn walk_prefix(&mut self, tokens: &[u32], max_blocks: usize, through_host: bool) -> PrefixWalk {
        self.clock += 1;
        let now = self.clock;
        let mut cur = 0usize;
        let mut pos_blocks = 0usize;
        let mut path = Vec::new();
        // Deepest boundary that has a checkpoint, paired with that checkpoint so the
        // two can never be returned from different positions.
        let mut best: Option<(usize, Arc<GdnCheckpoint>)> = None;

        while pos_blocks < max_blocks {
            let key = Self::block_key(&tokens[pos_blocks * KV_PAGE_SIZE..]);
            let next_id = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.children.get(&key).copied());
            let Some(nid) = next_id else {
                break;
            };
            let node = self.nodes[nid].as_mut().unwrap();
            if !through_host && matches!(node.pages, NodePages::Host(_)) {
                break;
            }
            node.last_access = now;
            let nblocks = node.pages.len();
            let mut matched = 0usize;
            while matched < nblocks && pos_blocks + matched < max_blocks {
                let a = &node.tokens[matched * KV_PAGE_SIZE..(matched + 1) * KV_PAGE_SIZE];
                let b = &tokens[(pos_blocks + matched) * KV_PAGE_SIZE
                    ..(pos_blocks + matched + 1) * KV_PAGE_SIZE];
                if a == b {
                    matched += 1;
                } else {
                    break;
                }
            }
            if matched == 0 {
                break;
            }
            pos_blocks += matched;
            let ckpt_here = if matched == nblocks {
                node.gdn_ckpt.as_ref().map(Arc::clone)
            } else {
                None
            };
            path.push((nid, matched, ckpt_here.clone()));
            if matched == nblocks {
                if let Some(ckpt) = ckpt_here {
                    best = Some((pos_blocks, ckpt));
                }
                cur = nid;
            } else {
                break;
            }
        }
        PrefixWalk {
            path,
            best,
            pos_blocks,
        }
    }

    /// Find the longest cached `KV_PAGE_SIZE`-aligned prefix of `tokens` resident in VRAM.
    /// `NeedGdn` truncates back to the deepest node on the path that holds a
    /// `GdnCheckpoint`; both modes leave at least 1 token unconsumed when `leave_last`, so
    /// the logits/last-token forward still runs. Host-offloaded nodes are not matchable
    /// here; use [`KvPool::match_prefix_restore`] to restore them.
    pub fn match_prefix(
        &mut self,
        tokens: &[u32],
        pool: &mut PageAllocator,
        mode: MatchMode,
        leave_last: bool,
    ) -> PrefixMatch {
        let usable_len = if leave_last {
            tokens.len().saturating_sub(1)
        } else {
            tokens.len()
        };
        let max_blocks = usable_len / KV_PAGE_SIZE;
        if max_blocks == 0 {
            return PrefixMatch {
                matched_tokens: 0,
                pages: Vec::new(),
                gdn_ckpt: None,
            };
        }
        let walk = self.walk_prefix(tokens, max_blocks, false);
        let keep_blocks = match mode {
            MatchMode::NeedGdn => walk.best.as_ref().map_or(0, |(blocks, _)| *blocks),
            MatchMode::Any => walk.pos_blocks,
        };
        let mut result = Vec::with_capacity(keep_blocks);
        let mut rem = keep_blocks;
        for (nid, take, _) in &walk.path {
            if rem == 0 {
                break;
            }
            let use_n = (*take).min(rem);
            if let NodePages::Vram(ps) = &self.nodes[*nid].as_ref().unwrap().pages {
                result.extend_from_slice(&ps[..use_n]);
            }
            rem -= use_n;
        }
        for &p in &result {
            pool.pin(p);
        }
        PrefixMatch {
            matched_tokens: keep_blocks * KV_PAGE_SIZE,
            pages: result,
            gdn_ckpt: walk
                .best
                .filter(|(blocks, _)| *blocks == keep_blocks)
                .map(|(_, ckpt)| ckpt),
        }
    }

    /// Like [`Self::match_prefix`], and automatically restores any matched nodes whose KV
    /// pages had been offloaded to host RAM back into VRAM.
    fn match_prefix_restoring(
        &mut self,
        tokens: &[u32],
        view: &KvView,
        pages: &mut PageAllocator,
        gpu: &Gpu,
        mode: MatchMode,
        leave_last: bool,
    ) -> PrefixMatch {
        let usable_len = if leave_last {
            tokens.len().saturating_sub(1)
        } else {
            tokens.len()
        };
        let max_blocks = usable_len / KV_PAGE_SIZE;
        if max_blocks == 0 {
            return PrefixMatch {
                matched_tokens: 0,
                pages: Vec::new(),
                gdn_ckpt: None,
            };
        }
        let walk = self.walk_prefix(tokens, max_blocks, true);
        let keep_blocks = match mode {
            MatchMode::NeedGdn => walk.best.as_ref().map_or(0, |(blocks, _)| *blocks),
            MatchMode::Any => walk.pos_blocks,
        };
        if keep_blocks == 0 {
            return PrefixMatch {
                matched_tokens: 0,
                pages: Vec::new(),
                gdn_ckpt: None,
            };
        }

        // First pin all already-resident VRAM pages along the kept path so restoring any
        // host-offloaded descendant can never evict an ancestor we need.
        let mut pinned_vram: Vec<u32> = Vec::new();
        let mut rem = keep_blocks;
        for (nid, take, _) in &walk.path {
            if rem == 0 {
                break;
            }
            let use_n = (*take).min(rem);
            if let NodePages::Vram(ps) = &self.nodes[*nid].as_ref().unwrap().pages {
                for &p in &ps[..use_n] {
                    pages.pin(p);
                    pinned_vram.push(p);
                }
            }
            rem -= use_n;
        }

        // Now materialize pages in order, restoring any host-offloaded nodes back to VRAM.
        let mut result_pages = Vec::with_capacity(keep_blocks);
        let mut valid_blocks = 0usize;
        let mut valid_ckpt: Option<Arc<GdnCheckpoint>> = None;
        let mut rem = keep_blocks;
        let mut restored_ok = true;
        for (nid, take, ckpt) in &walk.path {
            if rem == 0 {
                break;
            }
            let use_n = (*take).min(rem);
            let is_host = matches!(
                self.nodes[*nid].as_ref().map(|n| &n.pages),
                Some(NodePages::Host(_))
            );
            if is_host {
                // Take the host pages temporarily while allocating VRAM pages.
                let host_pages = match std::mem::replace(
                    &mut self.nodes[*nid].as_mut().unwrap().pages,
                    NodePages::Vram(Vec::new()),
                ) {
                    NodePages::Host(h) => h,
                    _ => unreachable!(),
                };
                let host_bytes: usize = host_pages.iter().map(HostKvPage::bytes).sum();
                let mut new_vram = Vec::with_capacity(host_pages.len());
                for hp in &host_pages {
                    if let Some(pid) = alloc_page_offload(view, pages, self, gpu) {
                        view.write_page_from_host(gpu, pid, hp);
                        pages.mark_radix(pid);
                        new_vram.push(pid);
                    } else {
                        // Out of VRAM pages: roll back partial allocation and keep node in host RAM.
                        for &p in &new_vram {
                            pages.in_radix[p as usize] = false;
                            pages.unpin(p);
                        }
                        self.nodes[*nid].as_mut().unwrap().pages = NodePages::Host(host_pages);
                        restored_ok = false;
                        break;
                    }
                }
                if !restored_ok {
                    break;
                }
                // `alloc_page_offload` pinned every allocated page with ref_count = 1;
                // unpin any trailing blocks beyond `use_n` (they remain owned by radix).
                for &p in &new_vram[use_n..] {
                    pages.unpin(p);
                }
                result_pages.extend_from_slice(&new_vram[..use_n]);
                self.nodes[*nid].as_mut().unwrap().pages = NodePages::Vram(new_vram);
                self.host_offload_used = self.host_offload_used.saturating_sub(host_bytes);
                self.host_restores += 1;
            } else if let NodePages::Vram(ps) = &self.nodes[*nid].as_ref().unwrap().pages {
                result_pages.extend_from_slice(&ps[..use_n]);
            }
            valid_blocks += use_n;
            if ckpt.is_some() && use_n == *take {
                valid_ckpt = ckpt.clone();
            }
            rem -= use_n;
        }

        if !restored_ok {
            // Unpin any pre-pinned VRAM pages beyond `valid_blocks`.
            for &p in &pinned_vram {
                if !result_pages.contains(&p) {
                    pages.unpin(p);
                }
            }
            if mode == MatchMode::NeedGdn && valid_ckpt.is_none() {
                for &p in &result_pages {
                    pages.unpin(p);
                }
                return PrefixMatch {
                    matched_tokens: 0,
                    pages: Vec::new(),
                    gdn_ckpt: None,
                };
            }
        } else {
            valid_ckpt = walk
                .best
                .filter(|(blocks, _)| *blocks == keep_blocks)
                .map(|(_, ckpt)| ckpt);
        }

        PrefixMatch {
            matched_tokens: result_pages.len() * KV_PAGE_SIZE,
            pages: result_pages,
            gdn_ckpt: if valid_blocks > 0 { valid_ckpt } else { None },
        }
    }

    /// Insert a `KV_PAGE_SIZE`-aligned prefix (full pages `pages[..nblocks]`) and an
    /// optional GDN checkpoint at the end of those `nblocks * KV_PAGE_SIZE` tokens.
    pub fn insert_prefix(
        &mut self,
        tokens: &[u32],
        pages: &[u32],
        gdn_ckpt: Option<Arc<GdnCheckpoint>>,
        pool: &mut PageAllocator,
    ) {
        let nblocks = (tokens.len() / KV_PAGE_SIZE).min(pages.len());
        if nblocks == 0 {
            return;
        }
        self.clock += 1;
        let now = self.clock;
        let mut cur = 0usize;
        let mut pos_blocks = 0usize;

        while pos_blocks < nblocks {
            let key = Self::block_key(&tokens[pos_blocks * KV_PAGE_SIZE..]);
            let next_id = self.nodes[cur]
                .as_ref()
                .and_then(|n| n.children.get(&key).copied());
            let Some(nid) = next_id else {
                // Insert new leaf with remaining blocks.
                let rem_toks = tokens[pos_blocks * KV_PAGE_SIZE..nblocks * KV_PAGE_SIZE].to_vec();
                let rem_pages = pages[pos_blocks..nblocks].to_vec();
                for &p in &rem_pages {
                    pool.mark_radix(p);
                }
                let leaf = RadixNode {
                    tokens: rem_toks,
                    pages: NodePages::Vram(rem_pages),
                    gdn_ckpt: None,
                    children: HashMap::new(),
                    parent: Some(cur),
                    last_access: now,
                };
                let leaf_id = self.alloc_node(leaf);
                self.nodes[cur]
                    .as_mut()
                    .unwrap()
                    .children
                    .insert(key, leaf_id);
                if let Some(ckpt) = gdn_ckpt {
                    self.attach_checkpoint(leaf_id, ckpt);
                    self.trim_gdn_ckpts();
                }
                self.debug_assert_ckpt_count();
                return;
            };

            let node_nblocks = self.nodes[nid].as_ref().unwrap().pages.len();
            let mut matched = 0usize;
            {
                let node = self.nodes[nid].as_ref().unwrap();
                while matched < node_nblocks && pos_blocks + matched < nblocks {
                    let a = &node.tokens[matched * KV_PAGE_SIZE..(matched + 1) * KV_PAGE_SIZE];
                    let b = &tokens[(pos_blocks + matched) * KV_PAGE_SIZE
                        ..(pos_blocks + matched + 1) * KV_PAGE_SIZE];
                    if a == b {
                        matched += 1;
                    } else {
                        break;
                    }
                }
            }
            if matched < node_nblocks {
                self.split_node(nid, matched);
            }
            pos_blocks += matched;
            self.nodes[nid].as_mut().unwrap().last_access = now;
            if pos_blocks == nblocks {
                if let Some(ckpt) = gdn_ckpt {
                    self.attach_checkpoint(nid, ckpt);
                    self.trim_gdn_ckpts();
                }
                self.debug_assert_ckpt_count();
                return;
            }
            cur = nid;
        }
    }

    fn trim_gdn_ckpts(&mut self) {
        while self.gdn_ckpt_count > self.max_gdn_ckpts {
            let victim = self
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(id, n)| {
                    let n = n.as_ref()?;
                    n.gdn_ckpt.as_ref().map(|_| (id, n.last_access))
                })
                .min_by_key(|&(_, ts)| ts)
                .map(|(id, _)| id);
            let Some(vid) = victim else { break };
            self.clear_checkpoint(vid);
        }
        self.debug_assert_ckpt_count();
    }

    /// Drop LRU host-offloaded leaf nodes while `used + keep_free` exceeds the budget.
    fn trim_host_offload(&mut self, keep_free: usize) {
        while self.host_offload_used.saturating_add(keep_free) > self.host_offload_budget {
            let victim = self
                .nodes
                .iter()
                .enumerate()
                .skip(1)
                .filter_map(|(id, n)| {
                    let n = n.as_ref()?;
                    if !n.children.is_empty() {
                        return None;
                    }
                    matches!(n.pages, NodePages::Host(_)).then_some((id, n.last_access))
                })
                .min_by_key(|&(_, ts)| ts)
                .map(|(id, _)| id);
            let Some(vid) = victim else {
                break;
            };
            let key = Self::block_key(&self.nodes[vid].as_ref().unwrap().tokens);
            let parent = self.nodes[vid].as_ref().unwrap().parent;
            if let Some(pid) = parent
                && let Some(pnode) = self.nodes[pid].as_mut()
            {
                pnode.children.remove(&key);
            }
            self.free_node(vid);
        }
    }

    /// Evict the least-recently-used unreferenced leaf node, freeing its physical pages.
    pub fn evict_one(
        &mut self,
        ref_counts: &[u32],
        in_radix: &mut [bool],
        free_pages: &mut Vec<u32>,
    ) -> bool {
        let victim = self
            .nodes
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(id, n)| {
                let n = n.as_ref()?;
                if !n.children.is_empty() {
                    return None;
                }
                let NodePages::Vram(ps) = &n.pages else {
                    return None;
                };
                if ps.iter().any(|&p| ref_counts[p as usize] > 0) {
                    return None;
                }
                Some((id, n.last_access))
            })
            .min_by_key(|&(_, ts)| ts)
            .map(|(id, _)| id);
        let Some(vid) = victim else {
            return false;
        };
        let vram_pages = match &self.nodes[vid].as_ref().unwrap().pages {
            NodePages::Vram(ps) => ps.clone(),
            NodePages::Host(_) => unreachable!(),
        };
        let key = Self::block_key(&self.nodes[vid].as_ref().unwrap().tokens);
        let parent = self.nodes[vid].as_ref().unwrap().parent;
        for &p in &vram_pages {
            // The victim filter above already ruled out pinned pages.
            debug_assert!(in_radix[p as usize]);
            debug_assert!(!free_pages.contains(&p));
            in_radix[p as usize] = false;
            free_pages.push(p);
        }
        if let Some(pid) = parent
            && let Some(pnode) = self.nodes[pid].as_mut()
        {
            pnode.children.remove(&key);
        }
        self.free_node(vid);
        true
    }

    /// Evict the LRU unreferenced VRAM leaf, offloading it to host RAM first when the
    /// tree has a host-offload budget and the copy fits; the node stays cached as
    /// `NodePages::Host` in that case. Falls back to plain eviction when it does not fit.
    fn evict_one_offload(&mut self, view: &KvView, pages: &mut PageAllocator, gpu: &Gpu) -> bool {
        let victim = self
            .nodes
            .iter()
            .enumerate()
            .skip(1)
            .filter_map(|(id, n)| {
                let n = n.as_ref()?;
                if !n.children.is_empty() {
                    return None;
                }
                let NodePages::Vram(ps) = &n.pages else {
                    return None;
                };
                if ps.iter().any(|&p| pages.refs[p as usize] > 0) {
                    return None;
                }
                Some((id, n.last_access))
            })
            .min_by_key(|&(_, ts)| ts)
            .map(|(id, _)| id);
        let Some(vid) = victim else {
            return false;
        };

        let vram_pages = match &self.nodes[vid].as_ref().unwrap().pages {
            NodePages::Vram(ps) => ps.clone(),
            NodePages::Host(_) => unreachable!(),
        };

        if self.host_offload_budget > 0 {
            let host_pages: Vec<HostKvPage> = vram_pages
                .iter()
                .map(|&p| view.read_page_to_host(gpu, p))
                .collect();
            let bytes: usize = host_pages.iter().map(HostKvPage::bytes).sum();
            for &p in &vram_pages {
                debug_assert!(pages.in_radix[p as usize]);
                debug_assert!(!pages.free_pages.contains(&p));
                pages.in_radix[p as usize] = false;
                pages.free_pages.push(p);
            }
            if bytes <= self.host_offload_budget {
                self.trim_host_offload(bytes);
                if self.host_offload_used.saturating_add(bytes) <= self.host_offload_budget {
                    self.nodes[vid].as_mut().unwrap().pages = NodePages::Host(host_pages);
                    self.host_offload_used += bytes;
                    self.host_offloads += 1;
                    return true;
                }
            }
            // Does not fit the host budget: drop the node (its VRAM pages are already freed).
            let key = Self::block_key(&self.nodes[vid].as_ref().unwrap().tokens);
            let parent = self.nodes[vid].as_ref().unwrap().parent;
            if let Some(pid) = parent
                && let Some(pnode) = self.nodes[pid].as_mut()
            {
                pnode.children.remove(&key);
            }
            self.free_node(vid);
            return true;
        }

        let key = Self::block_key(&self.nodes[vid].as_ref().unwrap().tokens);
        let parent = self.nodes[vid].as_ref().unwrap().parent;
        for &p in &vram_pages {
            debug_assert!(pages.in_radix[p as usize]);
            debug_assert!(!pages.free_pages.contains(&p));
            pages.in_radix[p as usize] = false;
            pages.free_pages.push(p);
        }
        if let Some(pid) = parent
            && let Some(pnode) = self.nodes[pid].as_mut()
        {
            pnode.children.remove(&key);
        }
        self.free_node(vid);
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ckpt(v: f32) -> Arc<GdnCheckpoint> {
        Arc::new(GdnCheckpoint {
            conv: vec![Some(vec![v; 4])],
            ssm: vec![Some(vec![v; 4])],
            last_hidden: Some(vec![v; 8]),
        })
    }

    #[test]
    fn allocator_tracks_refcounts_and_free_list() {
        let mut pages = PageAllocator::new(4);
        let mut radix = RadixTree::new(1);
        assert_eq!(pages.num_pages(), 4);
        let p0 = pages.alloc_page(&mut radix).unwrap();
        let p1 = pages.alloc_page(&mut radix).unwrap();
        assert_ne!(p0, p1);
        assert_eq!(pages.free_count(), 2);
        assert_eq!(pages.active_count(), 2);

        // Two sequences share p0; it only returns to the free list after both release it.
        pages.share(p0);
        assert_eq!(pages.ref_count(p0), 2);
        pages.unpin(p0);
        assert_eq!(pages.free_count(), 2);
        pages.unpin(p0);
        assert_eq!(pages.free_count(), 3);
        assert_eq!(pages.ref_count(p0), 0);

        pages.unpin(p1);
        assert_eq!(pages.free_count(), 4);
        assert_eq!(pages.active_count(), 0);
    }

    #[test]
    fn radix_prefix_shares_pages_between_sequences() {
        let mut pages = PageAllocator::new(8);
        let mut radix = RadixTree::new(4);
        let p0 = pages.alloc_page(&mut radix).unwrap();
        let p1 = pages.alloc_page(&mut radix).unwrap();
        let toks: Vec<u32> = (0..32).collect();
        radix.insert_prefix(&toks, &[p0, p1], Some(ckpt(1.0)), &mut pages);
        pages.unpin(p0);
        pages.unpin(p1);
        assert_eq!(pages.free_count(), 6, "cached pages stay allocated");
        assert_eq!(pages.cached_count(), 2);

        let mut extended = toks.clone();
        extended.push(999);
        let a = radix.match_prefix(&extended, &mut pages, MatchMode::NeedGdn, true);
        let b = radix.match_prefix(&extended, &mut pages, MatchMode::NeedGdn, true);
        assert_eq!(a.matched_tokens, 32);
        assert_eq!(a.pages, vec![p0, p1]);
        assert_eq!(b.pages, vec![p0, p1]);
        assert_eq!(
            pages.ref_count(p0),
            2,
            "both sequences pin the shared block"
        );
        assert_eq!(a.gdn_ckpt.unwrap().conv[0].as_ref().unwrap()[0], 1.0);

        for p in a.pages.into_iter().chain(b.pages) {
            pages.unpin(p);
        }
        assert_eq!(pages.ref_count(p0), 0);
        assert_eq!(pages.cached_count(), 2);
    }

    #[test]
    fn checkpoint_is_paired_with_its_boundary() {
        let mut pages = PageAllocator::new(8);
        let mut radix = RadixTree::new(4);
        let p0 = pages.alloc_page(&mut radix).unwrap();
        let p1 = pages.alloc_page(&mut radix).unwrap();
        // A checkpoint on the first block, then a longer match without one.
        radix.insert_prefix(
            &(0..16).collect::<Vec<_>>(),
            &[p0],
            Some(ckpt(1.0)),
            &mut pages,
        );
        radix.insert_prefix(&(0..32).collect::<Vec<_>>(), &[p0, p1], None, &mut pages);
        pages.unpin(p0);
        pages.unpin(p1);

        let toks: Vec<u32> = (0..32).collect();
        let any = radix.match_prefix(&toks, &mut pages, MatchMode::Any, false);
        assert_eq!(any.matched_tokens, 32);
        assert!(
            any.gdn_ckpt.is_none(),
            "no checkpoint at the deepest boundary"
        );
        let gdn = radix.match_prefix(&toks, &mut pages, MatchMode::NeedGdn, false);
        assert_eq!(gdn.matched_tokens, 16);
        assert_eq!(gdn.gdn_ckpt.unwrap().conv[0].as_ref().unwrap()[0], 1.0);
        for p in any.pages.into_iter().chain(gdn.pages) {
            pages.unpin(p);
        }
    }

    #[test]
    fn shared_blocks_are_copied_before_writing() {
        let mut pages = PageAllocator::new(8);
        let mut radix = RadixTree::new(4);
        let p = pages.alloc_page(&mut radix).unwrap();
        // A private page is writable in place.
        assert_eq!(pages.writable(p, &mut radix), Some(p));

        // A page owned by the radix tree must not be mutated even with one sequence ref.
        let toks: Vec<u32> = (0..16).collect();
        radix.insert_prefix(&toks, &[p], None, &mut pages);
        pages.unpin(p);
        let m = radix.match_prefix(&toks, &mut pages, MatchMode::Any, false);
        assert_eq!(m.pages, vec![p]);
        assert!(pages.needs_copy(p));

        let q = pages.writable(p, &mut radix).unwrap();
        assert_ne!(p, q);
        assert_eq!(pages.ref_count(p), 0, "old ref released");
        assert!(pages.is_cached(p), "radix keeps the original block");
        assert_eq!(pages.ref_count(q), 1);
        assert!(!pages.needs_copy(q));
        pages.unpin(q);

        // A merely shared page (refs > 1, not cached) is also copied.
        let a = pages.alloc_page(&mut radix).unwrap();
        pages.share(a);
        let b = pages.writable(a, &mut radix).unwrap();
        assert_ne!(a, b);
        assert_eq!(pages.ref_count(a), 1);
        assert_eq!(pages.ref_count(b), 1);
    }

    #[test]
    fn eviction_reclaims_unreferenced_radix_leaves() {
        let mut pages = PageAllocator::new(2);
        let mut radix = RadixTree::new(2);
        let p0 = pages.alloc_page(&mut radix).unwrap();
        let p1 = pages.alloc_page(&mut radix).unwrap();
        radix.insert_prefix(&(0..16).collect::<Vec<_>>(), &[p0], None, &mut pages);
        radix.insert_prefix(&(100..116).collect::<Vec<_>>(), &[p1], None, &mut pages);
        pages.unpin(p0);
        pages.unpin(p1);
        assert_eq!(pages.free_count(), 0);
        assert_eq!(pages.cached_count(), 2);

        let p2 = pages.alloc_page(&mut radix).expect("evicts an LRU leaf");
        assert_eq!(pages.ref_count(p2), 1);
        assert_eq!(pages.cached_count(), 1, "one cached leaf was evicted");
        assert_eq!(pages.free_count(), 0);
    }

    /// The exactness gate for the block-table indirection: writing K/V through a
    /// (permuted) block table and gathering it back is bit-identical to a contiguous
    /// cache, including the partially filled tail block.
    #[test]
    fn block_table_gather_is_bit_identical_to_contiguous() {
        const BLOCK: usize = KV_PAGE_SIZE;
        const WIDTH: usize = 8;
        let n = 100usize;
        let nblocks = n.div_ceil(BLOCK);
        // A permutation so logical blocks map non-contiguously into physical pages.
        let block_table: Vec<usize> = (0..nblocks).map(|b| nblocks - 1 - b).collect();

        let mut contiguous_k = vec![0f32; n * WIDTH];
        let mut contiguous_v = vec![0f32; n * WIDTH];
        let mut paged_k = vec![0f32; nblocks * BLOCK * WIDTH];
        let mut paged_v = vec![0f32; nblocks * BLOCK * WIDTH];
        let value = |s: usize, d: usize| (s as f32 * 0.25) - (d as f32 * 1.5) + 0.125;
        for s in 0..n {
            let (page, off) = (block_table[s / BLOCK], s % BLOCK);
            for d in 0..WIDTH {
                let k = value(s, d);
                let v = -k * 0.5 + 3.0;
                contiguous_k[s * WIDTH + d] = k;
                contiguous_v[s * WIDTH + d] = v;
                paged_k[(page * BLOCK + off) * WIDTH + d] = k;
                paged_v[(page * BLOCK + off) * WIDTH + d] = v;
            }
        }
        // Causal gathers, including a query that ends inside the tail block.
        for q in [0usize, 1, BLOCK - 1, BLOCK, BLOCK + 1, n - 1] {
            for s in 0..=q {
                let (page, off) = (block_table[s / BLOCK], s % BLOCK);
                for d in 0..WIDTH {
                    let pk = paged_k[(page * BLOCK + off) * WIDTH + d];
                    let pv = paged_v[(page * BLOCK + off) * WIDTH + d];
                    assert_eq!(pk.to_bits(), contiguous_k[s * WIDTH + d].to_bits());
                    assert_eq!(pv.to_bits(), contiguous_v[s * WIDTH + d].to_bits());
                }
            }
        }
    }

    #[test]
    fn kv_quant_sizing_and_auto_policy() {
        let f16 = KvPool::bytes_for(10, 512, 2, 256, KvQuant::F16);
        let q8 = KvPool::bytes_for(10, 512, 2, 256, KvQuant::Q8);
        // Q8 must save nearly half (~49%) of KV VRAM.
        assert!(q8 * 100 < f16 * 52, "f16={f16}, q8={q8}");

        // 8 GiB VRAM at 8192 ctx -> Auto picks Q8.
        assert_eq!(
            KvQuantMode::Auto.resolve(8 << 30, 10, 512, 2, 256),
            KvQuant::Q8
        );
        // 24 GiB VRAM at 2048 ctx -> Auto keeps F16.
        assert_eq!(
            KvQuantMode::Auto.resolve(24 << 30, 10, 128, 2, 256),
            KvQuant::F16
        );
        // Explicit overrides always win.
        assert_eq!(
            KvQuantMode::F16.resolve(4 << 30, 10, 512, 2, 256),
            KvQuant::F16
        );
        assert_eq!(
            KvQuantMode::Q8.resolve(80 << 30, 10, 64, 2, 256),
            KvQuant::Q8
        );
    }
}
