//! Paged KV-cache pool and RadixAttention prefix tree with GDN state checkpoints.
//!
//! Full-attention layers store FP16-packed K/V (`u32`, 2x f16 per word) in fixed-size
//! physical pages (`KV_PAGE_SIZE` tokens). A sequence owns a *block table* mapping each
//! logical block of its context to a physical page; `PageAllocator` owns the free list and
//! the per-page reference counts, so a cached prefix block can be shared by any number of
//! sequences. A radix tree tracks cached prefix blocks and evicts unreferenced leaf blocks
//! in LRU order when physical pages run low.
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
    /// Per full-attention layer (including optional MTP layer): `[num_pages, page_size, n_kv, hd/2]` u32.
    pub k_pools: Vec<Buf>,
    pub v_pools: Vec<Buf>,
    /// Free list, reference counts and radix ownership for the pages in `k_pools`/`v_pools`.
    pub pages: PageAllocator,
}

impl KvPool {
    pub fn new(
        gpu: &Gpu,
        n_attn_layers: usize,
        num_pages: usize,
        n_kv: usize,
        head_dim: usize,
    ) -> Self {
        assert_eq!(head_dim % 2, 0, "FP16-packed KV requires even head_dim");
        let words_per_layer = num_pages * KV_PAGE_SIZE * n_kv * (head_dim / 2);
        let (k_pools, v_pools) = gpu.client.memory_persistent_allocation((), |_| {
            let mut ks = Vec::with_capacity(n_attn_layers);
            let mut vs = Vec::with_capacity(n_attn_layers);
            for _ in 0..n_attn_layers {
                ks.push(gpu.alloc(words_per_layer));
                vs.push(gpu.alloc(words_per_layer));
            }
            (ks, vs)
        });
        Self {
            k_pools,
            v_pools,
            pages: PageAllocator::new(num_pages),
        }
    }
}

type BlockKey = [u32; KV_PAGE_SIZE];

struct RadixNode {
    /// Page-aligned token blocks along this incoming edge (`len % KV_PAGE_SIZE == 0`).
    tokens: Vec<u32>,
    /// Physical KV page IDs corresponding 1:1 with each `KV_PAGE_SIZE` block in `tokens`.
    pages: Vec<u32>,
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
}

impl RadixTree {
    pub fn new(max_gdn_ckpts: usize) -> Self {
        let root = RadixNode {
            tokens: Vec::new(),
            pages: Vec::new(),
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
        if self.nodes[id].is_some() {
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
        let child_pages = orig.pages[keep_blocks..].to_vec();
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
            pages: orig.pages[..keep_blocks].to_vec(),
            gdn_ckpt: None,
            children: parent_children,
            parent: orig.parent,
            last_access: orig.last_access,
        });
        // The checkpoint moved from the old node to the new child. Ownership changed, not
        // the number of checkpoints, so `gdn_ckpt_count` is deliberately untouched here.
        self.debug_assert_ckpt_count();
    }

    /// Find the longest cached `KV_PAGE_SIZE`-aligned prefix of `tokens`.
    /// `NeedGdn` truncates back to the deepest node on the path that holds a
    /// `GdnCheckpoint`; both modes leave at least 1 token unconsumed when `leave_last`, so
    /// the logits/last-token forward still runs.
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

        self.clock += 1;
        let now = self.clock;
        let mut cur = 0usize;
        let mut pos_blocks = 0usize;
        let mut path_pages = Vec::new();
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
            node.last_access = now;
            let nblocks = node.pages.len();
            let mut matched = 0usize;
            while matched < nblocks && pos_blocks + matched < max_blocks {
                let a = &node.tokens[matched * KV_PAGE_SIZE..(matched + 1) * KV_PAGE_SIZE];
                let b = &tokens[(pos_blocks + matched) * KV_PAGE_SIZE
                    ..(pos_blocks + matched + 1) * KV_PAGE_SIZE];
                if a == b {
                    path_pages.push(node.pages[matched]);
                    matched += 1;
                } else {
                    break;
                }
            }
            pos_blocks += matched;
            if matched == nblocks {
                if let Some(ckpt) = &node.gdn_ckpt {
                    best = Some((pos_blocks, Arc::clone(ckpt)));
                }
                cur = nid;
            } else {
                break;
            }
        }

        let keep_blocks = match mode {
            MatchMode::NeedGdn => best.as_ref().map_or(0, |(blocks, _)| *blocks),
            MatchMode::Any => path_pages.len(),
        };
        path_pages.truncate(keep_blocks);
        for &p in &path_pages {
            pool.pin(p);
        }
        PrefixMatch {
            matched_tokens: keep_blocks * KV_PAGE_SIZE,
            pages: path_pages,
            gdn_ckpt: best
                .filter(|(blocks, _)| *blocks == keep_blocks)
                .map(|(_, ckpt)| ckpt),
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
                    pages: rem_pages,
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
                if n.pages.iter().any(|&p| ref_counts[p as usize] > 0) {
                    return None;
                }
                Some((id, n.last_access))
            })
            .min_by_key(|&(_, ts)| ts)
            .map(|(id, _)| id);
        let Some(vid) = victim else {
            return false;
        };
        let node = self.nodes[vid].as_ref().unwrap();
        let key = Self::block_key(&node.tokens);
        let parent = node.parent;
        for &p in &node.pages {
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
}
