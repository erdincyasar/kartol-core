//! Slab-allocated synapse store (32-slot fixed blocks, SoA).
//!
//! Zero heap allocation during the simulation loop: all arrays are
//! pre-allocated at construction; freed slots return to a fixed `free_slabs`
//! stack. Targets are `u32` (`u16` is forbidden).
//!
//! Phase 11 Step 1A: zero-heap intrusive outgoing/incoming adjacency lists
//! (`first_out`/`next_out` + `first_in`/`next_in`) let every per-neuron
//! walk (rewire, eligibility queries, plasticity rules, spike propagation)
//! run in O(degree) instead of scanning `0..capacity`. The lists are
//! maintained by `add_synapse`/`free_slot` and rebuilt from the `alive`
//! bitmap inside [`SynapseSlabAllocator::rebuild_free_slots_and_count`],
//! which already runs on every checkpoint load.

use super::neuron_arena::{FreeList, NeuronArena, NEURON_CAPACITY};

/// Fixed slab size (synapses per slab).
pub const SLAB_SIZE: usize = 32;

/// Sentinel synapse id meaning "no synapse" (end of an adjacency chain).
pub const SYNAPSE_NONE: u32 = u32::MAX;

/// Default connectome capacity: 1 048 576 synapse slots (Phase 18 Step
/// 3A) — sized so the full 65 536-neuron × ~16-synapse connectome fits
/// without reallocation (~48 MiB of SoA arrays pre-allocated in `new`).
/// Checkpoints record their own slab capacity; the loader accepts any
/// allocator with `capacity >= saved_slab_cap` (legacy 16 384-slot
/// KRTLCHK1..5 files load losslessly into a 1M allocator: saved prefix
/// restored, tail zeroed). Only a SMALLER allocator is a
/// `CheckpointError::CapacityMismatch`.
pub const DEFAULT_SYNAPSE_CAPACITY: usize = 1_048_576;

/// Phase 18 Step 3A: default eligibility decay time constant τ_e (ms).
/// The three-factor eligibility trace decays as
/// `e(t) = e(last) · exp(−Δt_ms / τ_e)`; 15 s bridges typical reward
/// delays without holding stale credit forever.
pub const DEFAULT_TAU_E_MS: f32 = 15_000.0;

/// τ_e clamp bounds (ms): below 5 000 the trace is too short to bridge
/// delayed reward; above 30 000 decay effectively stops and stale credit
/// would dominate three-factor credit assignment.
pub const TAU_E_MIN_MS: f32 = 5_000.0;
pub const TAU_E_MAX_MS: f32 = 30_000.0;

pub struct SynapseSlabAllocator {
    /// Total synapse slot capacity (multiple of [`SLAB_SIZE`]).
    pub capacity: usize,
    pub n_slabs: usize,
    free_slots: FreeList,
    pub alive_count: usize,

    // SoA arrays (u16 targets are forbidden; u32 only).
    pub sources: Vec<u32>,
    pub targets: Vec<u32>,
    pub weights: Vec<f32>,
    pub eligibility: Vec<f32>,
    /// Phase 18 Step 3A: u64 timestamp (µs) of each slot's last
    /// eligibility write; 0 = never touched. Drives the O(1) lazy
    /// exponential decay (`decayed_eligibility` / `touch_eligibility`).
    /// Runtime-only state: NOT part of the KRTLCHK binary layout.
    pub last_elig_us: Vec<u64>,
    pub metaplasticity: Vec<f32>,
    /// Phase 18 Step 3C: per-slot importance score `F_ij` (0.0..=10.0)
    /// accumulating with `|dw|` on every successful three-factor update.
    /// Drives the importance-protected effective learning rate
    /// (`ThreeFactorStdp::effective_eta`) so high-importance synapses resist
    /// catastrophic forgetting. Pre-allocated once in `new` (~4 MiB at
    /// 1M slots); runtime-only state: NOT part of the KRTLCHK binary layout
    /// (always 0.0 after checkpoint load).
    pub importance: Vec<f32>,
    pub delays_us: Vec<u32>,
    pub alive: Vec<bool>,
    /// Phase 18.1 — 64-bit packed liveness bitmap (`cap.div_ceil(64)` words,
    /// 128 KiB at 1M slots — fits inside L2 cache). Enables `trailing_zeros()`
    /// iteration over alive synapses without scanning all 1_048_576 slots.
    alive_bitset: Vec<u64>,

    // Phase 11 Step 1A: zero-heap intrusive adjacency lists.
    // `first_out[n]` heads the outgoing chain of neuron `n` (linked via
    // `next_out[slot]`); `first_in[n]` heads the incoming chain (linked via
    // `next_in[slot]`). Pre-allocated once in `new`; never reallocated.
    pub first_out: Vec<u32>,
    pub next_out: Vec<u32>,
    pub first_in: Vec<u32>,
    pub next_in: Vec<u32>,
}

impl SynapseSlabAllocator {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.div_ceil(SLAB_SIZE) * SLAB_SIZE;
        let n_slabs = cap / SLAB_SIZE;
        let mut free_slots = FreeList::new(cap);
        for i in (0..cap as u32).rev() {
            free_slots.push(i);
        }
        SynapseSlabAllocator {
            capacity: cap,
            n_slabs,
            free_slots,
            alive_count: 0,
            sources: vec![0; cap],
            targets: vec![0; cap],
            weights: vec![0.0; cap],
            eligibility: vec![0.0; cap],
            last_elig_us: vec![0u64; cap],
            metaplasticity: vec![0.0; cap],
            importance: vec![0.0; cap],
            delays_us: vec![0; cap],
            alive: vec![false; cap],
            alive_bitset: vec![0u64; cap.div_ceil(64)],
            first_out: vec![SYNAPSE_NONE; NEURON_CAPACITY],
            next_out: vec![SYNAPSE_NONE; cap],
            first_in: vec![SYNAPSE_NONE; NEURON_CAPACITY],
            next_in: vec![SYNAPSE_NONE; cap],
        }
    }

    #[inline]
    pub fn slab_of(&self, syn: usize) -> usize {
        syn / SLAB_SIZE
    }

    /// Prepend `slot` to the outgoing chain of its source and the incoming
    /// chain of its target (intrusive O(1) list insertion, zero heap).
    /// Endpoints beyond [`NEURON_CAPACITY`] are silently skipped.
    #[inline]
    fn link_slot(&mut self, slot: usize) {
        let from = self.sources[slot];
        let to = self.targets[slot];
        if (from as usize) < NEURON_CAPACITY {
            self.next_out[slot] = self.first_out[from as usize];
            self.first_out[from as usize] = slot as u32;
        }
        if (to as usize) < NEURON_CAPACITY {
            self.next_in[slot] = self.first_in[to as usize];
            self.first_in[to as usize] = slot as u32;
        }
    }

    /// Remove `slot` from both intrusive chains in O(degree) and reset its
    /// chain pointers to [`SYNAPSE_NONE`] (zero heap).
    #[inline]
    fn unlink_slot(&mut self, slot: usize) {
        let s = slot as u32;
        let from = self.sources[slot];
        if (from as usize) < NEURON_CAPACITY {
            let head = &mut self.first_out[from as usize];
            if *head == s {
                *head = self.next_out[slot];
            } else if *head != SYNAPSE_NONE {
                let mut prev = *head;
                let mut cur = self.next_out[prev as usize];
                while cur != SYNAPSE_NONE && cur != s {
                    prev = cur;
                    cur = self.next_out[cur as usize];
                }
                if cur == s {
                    self.next_out[prev as usize] = self.next_out[slot];
                }
            }
        }
        let to = self.targets[slot];
        if (to as usize) < NEURON_CAPACITY {
            let head = &mut self.first_in[to as usize];
            if *head == s {
                *head = self.next_in[slot];
            } else if *head != SYNAPSE_NONE {
                let mut prev = *head;
                let mut cur = self.next_in[prev as usize];
                while cur != SYNAPSE_NONE && cur != s {
                    prev = cur;
                    cur = self.next_in[cur as usize];
                }
                if cur == s {
                    self.next_in[prev as usize] = self.next_in[slot];
                }
            }
        }
        self.next_out[slot] = SYNAPSE_NONE;
        self.next_in[slot] = SYNAPSE_NONE;
    }

    /// Allocate a synapse from the `free_slabs` stack (zero heap).
    pub fn add_synapse(&mut self, from: u32, to: u32, w: f32, delay_us: u32) -> Option<u32> {
        let slot = self.free_slots.pop()? as usize;
        self.sources[slot] = from;
        self.targets[slot] = to;
        self.weights[slot] = w;
        self.eligibility[slot] = 0.0;
        self.last_elig_us[slot] = 0;
        self.metaplasticity[slot] = 0.0;
        self.importance[slot] = 0.0;
        self.delays_us[slot] = delay_us;
        self.alive[slot] = true;
        self.alive_bitset[slot >> 6] |= 1u64 << (slot & 63);
        self.alive_count += 1;
        self.link_slot(slot);
        Some(slot as u32)
    }

    #[inline]
    fn free_slot(&mut self, slot: usize) {
        if self.alive[slot] {
            self.unlink_slot(slot);
            self.alive[slot] = false;
            self.alive_bitset[slot >> 6] &= !(1u64 << (slot & 63));
            // Phase 18 Step 3A: a freed slot must never carry stale
            // lazy-decay state into its next life.
            self.last_elig_us[slot] = 0;
            // Phase 18 Step 3C: importance score is runtime-only state and
            // must not leak into the slot's next life.
            self.importance[slot] = 0.0;
            self.alive_count -= 1;
            self.free_slots.push(slot as u32);
        }
    }

    /// Zero-heap bitset-accelerated iteration over every alive synapse slot
    /// (`trailing_zeros()` skips empty 64-slot blocks in a single instruction).
    #[inline]
    pub fn for_each_alive(&self, mut f: impl FnMut(usize)) {
        for (word_idx, &word_val) in self.alive_bitset.iter().enumerate() {
            let mut w = word_val;
            let base = word_idx << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let s = base + tz;
                if s < self.capacity {
                    f(s);
                }
                w &= w - 1;
            }
        }
    }

    /// Bitset-accelerated mean weight across all alive synapses (zero heap).
    #[inline]
    pub fn mean_alive_weight(&self) -> f32 {
        if self.alive_count == 0 {
            return 0.0;
        }
        let mut sum = 0.0f32;
        let mut cnt = 0usize;
        self.for_each_alive(|s| {
            sum += self.weights[s];
            cnt += 1;
        });
        if cnt == 0 { 0.0 } else { sum / cnt as f32 }
    }

    /// Public single-slot release: unlinks the slot from the intrusive
    /// adjacency chains and returns it to `free_slots` (used by
    /// `reclaim_neuron_synapses` in `kartol-daemon.rs` so despawned young
    /// neurons never leak slab slots).
    #[inline]
    pub fn remove_synapse(&mut self, slot: usize) {
        self.free_slot(slot);
    }

    /// Prune synapses with |w| below `threshold` (returns count pruned).
    /// Phase 18.1: iterates `alive_bitset` via `trailing_zeros()` instead of
    /// scanning all `1_048_576` slots. Zero heap allocation.
    pub fn prune_weak_synapses(&mut self, threshold: f32) -> usize {
        let mut pruned = 0;
        let n_words = self.alive_bitset.len();
        for word_idx in 0..n_words {
            let mut w = self.alive_bitset[word_idx];
            let base = word_idx << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let s = base + tz;
                w &= w - 1;
                if s < self.capacity && self.alive[s] && self.weights[s].abs() < threshold {
                    self.free_slot(s);
                    pruned += 1;
                }
            }
        }
        pruned
    }

    /// Phase 11 Step 2A — pacemaker-safe homeostatic pruning: free weak
    /// unused synapses (|w| < `threshold`) back to the `free_slots` stack,
    /// but NEVER sever an outgoing synapse sourced from an
    /// `EndogenousPacemaker` seed neuron (Boundary 3: the endogenous rhythm
    /// is guaranteed forever). Zero heap; Phase 18.1 bitset-accelerated.
    pub fn prune_weak_plastic_synapses(
        &mut self,
        arena: &NeuronArena,
        threshold: f32,
    ) -> usize {
        let mut pruned = 0;
        let n_words = self.alive_bitset.len();
        for word_idx in 0..n_words {
            let mut w = self.alive_bitset[word_idx];
            let base = word_idx << 6;
            while w != 0 {
                let tz = w.trailing_zeros() as usize;
                let s = base + tz;
                w &= w - 1;
                if s < self.capacity
                    && self.alive[s]
                    && !arena.is_pacemaker(self.sources[s])
                    && self.weights[s].abs() < threshold
                {
                    self.free_slot(s);
                    pruned += 1;
                }
            }
        }
        pruned
    }

    /// SET-based structural plasticity rewire: add `src -> dst` only if the
    /// pair is not already present (set semantics, no duplicates), using the
    /// `free_slots` stack. Returns the new synapse id, or `None` if the pair
    /// already exists or the pool is exhausted.
    ///
    /// Phase 11 Step 1A: the duplicate check walks the intrusive outgoing
    /// chain of `src` in O(degree) instead of scanning `0..capacity`.
    pub fn rewire_synapses(
        &mut self,
        src: u32,
        dst: u32,
        w: f32,
        delay_us: u32,
    ) -> Option<u32> {
        let mut s_cur = if (src as usize) < NEURON_CAPACITY {
            self.first_out[src as usize]
        } else {
            SYNAPSE_NONE
        };
        while s_cur != SYNAPSE_NONE {
            let s = s_cur as usize;
            s_cur = self.next_out[s];
            if self.targets[s] == dst {
                return None; // set semantics: pair already present
            }
        }
        self.add_synapse(src, dst, w, delay_us)
    }

    /// Rebuild `free_slots`, `alive_count` AND the intrusive adjacency
    /// chains directly from `alive` after checkpoint restore (zero heap
    /// allocation).
    pub fn rebuild_free_slots_and_count(&mut self) {
        self.free_slots.clear();
        self.first_out.fill(SYNAPSE_NONE);
        self.next_out.fill(SYNAPSE_NONE);
        self.first_in.fill(SYNAPSE_NONE);
        self.next_in.fill(SYNAPSE_NONE);
        self.alive_bitset.fill(0);
        let mut alive = 0usize;
        for s in (0..self.capacity).rev() {
            if self.alive[s] {
                alive += 1;
                self.alive_bitset[s >> 6] |= 1u64 << (s & 63);
            } else {
                self.free_slots.push(s as u32);
            }
        }
        self.alive_count = alive;
        for s in 0..self.capacity {
            if self.alive[s] {
                self.link_slot(s);
            }
        }
    }

    /// Total eligibility contribution of synapses sourced from `src`
    /// (used by silent-synapse neurogenesis evaluation). Phase 11 Step 1A:
    /// walks the intrusive outgoing chain in O(degree).
    pub fn source_eligibility(&self, src: u32) -> f32 {
        let mut acc = 0.0;
        let mut s_cur = if (src as usize) < NEURON_CAPACITY {
            self.first_out[src as usize]
        } else {
            SYNAPSE_NONE
        };
        while s_cur != SYNAPSE_NONE {
            let s = s_cur as usize;
            s_cur = self.next_out[s];
            if self.alive[s] {
                acc += self.eligibility[s];
            }
        }
        acc
    }

    /// Total eligibility accumulated on synapses targeting `dst` (the
    /// silent-synapse contribution a young neuron collects while immature).
    /// Phase 11 Step 1A: walks the intrusive incoming chain in O(degree).
    pub fn target_eligibility(&self, dst: u32) -> f32 {
        let mut acc = 0.0;
        let mut s_cur = if (dst as usize) < NEURON_CAPACITY {
            self.first_in[dst as usize]
        } else {
            SYNAPSE_NONE
        };
        while s_cur != SYNAPSE_NONE {
            let s = s_cur as usize;
            s_cur = self.next_in[s];
            if self.alive[s] {
                acc += self.eligibility[s];
            }
        }
        acc
    }

    // ---- Phase 18 Step 3A: lazy eligibility decay (1M-slot slabs) ----
    //
    // With `DEFAULT_SYNAPSE_CAPACITY = 1_048_576` a per-tick full scan of
    // the eligibility array is forbidden (100 Hz budget: 10 ms/tick). Each
    // slot instead stores the u64 timestamp of its last eligibility write
    // (`last_elig_us`); the exponential trace is materialised lazily in
    // O(1), only for slots the tick actually touches:
    //
    //   e(now) = e(last) · exp(−Δt_ms / τ_e),  Δt_ms = (now − last)/1000
    //
    // `last_elig_us[s] == 0` marks "never touched": the trace reads back
    // 0.0 and the first touch stores only the incoming delta.

    /// O(1) read of the eligibility of `slot` as it would be at `now_us`
    /// under the exponential trace `e(t) = e(last) · exp(−Δt_ms / τ_e)`,
    /// without mutating the slab. `τ_e` is clamped to `[TAU_E_MIN_MS,
    /// TAU_E_MAX_MS]`. Untouched slots (`last_elig_us == 0`) read back
    /// `0.0`.
    #[inline]
    pub fn decayed_eligibility(&self, slot: usize, now_us: u64, tau_e_ms: f32) -> f32 {
        let last = self.last_elig_us[slot];
        let e = self.eligibility[slot];
        if last == 0 || e == 0.0 {
            return e;
        }
        let dt_ms = (now_us.saturating_sub(last) as f64 / 1000.0) as f32;
        let tau = tau_e_ms.clamp(TAU_E_MIN_MS, TAU_E_MAX_MS);
        e * (-dt_ms / tau).exp()
    }

    /// O(1) lazy materialisation + update: decays the stored trace to
    /// `now_us`, adds `delta` (the three-factor learning signal) and
    /// stamps `last_elig_us[slot] = now_us`. Returns the new stored
    /// eligibility. A slot never touched before (`last_elig_us == 0`)
    /// stores exactly `delta`.
    pub fn touch_eligibility(
        &mut self,
        slot: usize,
        now_us: u64,
        delta: f32,
        tau_e_ms: f32,
    ) -> f32 {
        let tau = tau_e_ms.clamp(TAU_E_MIN_MS, TAU_E_MAX_MS);
        let last = self.last_elig_us[slot];
        let cur = if last == 0 {
            0.0
        } else {
            let dt_ms = (now_us.saturating_sub(last) as f64 / 1000.0) as f32;
            self.eligibility[slot] * (-dt_ms / tau).exp()
        };
        let next = cur + delta;
        self.eligibility[slot] = next;
        self.last_elig_us[slot] = now_us;
        next
    }

    /// Flush variant of [`Self::touch_eligibility`]: commits the decayed
    /// trace (delta = 0) and stamps the new trace time. Use when a tick
    /// observes a slot without a learning signal (e.g. a pure decay pass).
    #[inline]
    pub fn flush_eligibility(&mut self, slot: usize, now_us: u64, tau_e_ms: f32) -> f32 {
        self.touch_eligibility(slot, now_us, 0.0, tau_e_ms)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        DEFAULT_SYNAPSE_CAPACITY, DEFAULT_TAU_E_MS, SynapseSlabAllocator, SYNAPSE_NONE,
    };

    /// Phase 11 Step 2A — structural turnover: pacemaker-safe pruning plus
    /// DMN-guided synaptogenesis sprouting real physical bridges.
    #[test]
    fn structural_turnover_prunes_weak_non_pacemaker_and_sprouts_dmn_bridges() {
        use crate::arena::neuron_arena::{NeuronArena, REGION_ASSOCIATIVE};
        use crate::cognition::epistemic_bridge::{FeatureChunk, FeatureChunker};
        use crate::dmn::episodic_replay::{apply_dmn_synaptogenesis, AssocLink};

        let mut arena = NeuronArena::new(512);
        // First spawn is id 0 (free list yields ascending ids): make it the
        // pacemaker seed; ids 1..399 are ordinary associative neurons.
        let pm = arena.spawn_neuron(REGION_ASSOCIATIVE, true, true).unwrap();
        assert_eq!(pm, 0);
        for _ in 1..400 {
            arena.spawn_neuron(REGION_ASSOCIATIVE, true, false).unwrap();
        }
        let mut slabs = SynapseSlabAllocator::new(512);

        // 1) Pacemaker seed fan-out (w = 0.01) must survive pruning...
        let s_pm = slabs.add_synapse(pm, 10, 0.01, 1_000).unwrap();
        // ...while a weak non-pacemaker synapse (source = 90, w = 0.02) is pruned.
        let s_weak = slabs.add_synapse(90, 91, 0.02, 1_000).unwrap();
        let alive_before = slabs.alive_count;
        let pruned = slabs.prune_weak_plastic_synapses(&arena, 0.08);
        assert_eq!(pruned, 1, "only the weak non-pacemaker synapse may be pruned");
        assert!(slabs.alive[s_pm as usize], "pacemaker fan-out must never be severed");
        assert!(!slabs.alive[s_weak as usize]);
        assert_eq!(slabs.alive_count, alive_before - 1);
        // The freed slot is recycled through the fixed free_slots stack.
        let s_reuse = slabs.add_synapse(92, 93, 1.0, 1_000).unwrap();
        assert_eq!(s_reuse, s_weak, "pruned slot must be recycled via free_slots");

        // 2) DMN-guided synaptogenesis: high-salience links sprout real
        // physical bridges in the associative anchor range 80..320.
        let mut chunker = FeatureChunker::new();
        chunker.chunks[0] = FeatureChunk {
            id: 0,
            n_a: 100,
            n_b: 50,
            co_count: 3,
            promoted: true,
        };
        chunker.len = 1;
        let mut links = [AssocLink::default(); 4];
        // Chunker path: from = 0 (chunk 0), to = 1 (no chunk -> fallback).
        links[0] = AssocLink { from: 0, to: 7, strength: 0.5 };
        // Fallback path for both ends: 80 + (5 % 240) -> 80 + (9 % 240).
        links[1] = AssocLink { from: 5, to: 9, strength: 0.3 };
        // Sub-threshold strength (0.1 < 0.20) must NOT sprout.
        links[2] = AssocLink { from: 11, to: 13, strength: 0.1 };

        // Chunker path: src = 80 + ((100*7 + 50) % 240) = 110, dst = 80 + (7 % 240) = 87.
        let sprouted = apply_dmn_synaptogenesis(&arena, &mut slabs, &chunker, &links, 3, 4);
        assert_eq!(sprouted, 2, "only the two high-salience links may sprout");
        // Locate the sprouted physical bridges directly (test-only O(capacity)
        // scan; `rewire_synapses` returns None precisely when a pair exists).
        let find_edge = |slabs: &SynapseSlabAllocator, src: u32, dst: u32| -> Option<u32> {
            for s in 0..slabs.capacity {
                if slabs.alive[s] && slabs.sources[s] == src && slabs.targets[s] == dst {
                    return Some(s as u32);
                }
            }
            None
        };
        let s_chunk = find_edge(&slabs, 110, 87).expect("chunker-path bridge must exist");
        assert_eq!(slabs.weights[s_chunk as usize], 0.45);
        let s_fb = find_edge(&slabs, 85, 89).expect("fallback-path bridge must exist");
        assert_eq!(slabs.weights[s_fb as usize], 0.45);

        // Set semantics: re-running the same links sprouts nothing (no duplicates).
        let sprouted2 = apply_dmn_synaptogenesis(&arena, &mut slabs, &chunker, &links, 3, 4);
        assert_eq!(sprouted2, 0, "rewire set semantics must prevent duplicate edges");
    }

    /// Collect an intrusive chain (out or in) into a sorted `Vec` for exact
    /// set comparison; asserts every visited slot is alive (zero orphans).
    fn chain_set(slabs: &SynapseSlabAllocator, head: u32, next: &[u32]) -> Vec<u32> {
        let mut v = Vec::new();
        let mut cur = head;
        while cur != SYNAPSE_NONE {
            let s = cur as usize;
            assert!(slabs.alive[s], "orphan synapse {} in adjacency chain", s);
            v.push(cur);
            cur = next[s];
        }
        v.sort_unstable();
        v
    }

    #[test]
    fn intrusive_out_and_in_lists_track_add_prune_and_rebuild() {
        let mut slabs = SynapseSlabAllocator::new(64);

        // 6 synapses sharing sources {1, 2, 3} and targets {10, 11, 12}.
        let s0 = slabs.add_synapse(1, 10, 0.50, 1_000).unwrap();
        let s1 = slabs.add_synapse(1, 11, 0.90, 1_000).unwrap();
        let _s2 = slabs.add_synapse(2, 10, 0.01, 1_000).unwrap(); // weak
        let s3 = slabs.add_synapse(2, 11, 0.70, 1_000).unwrap();
        let _s4 = slabs.add_synapse(3, 12, 0.02, 1_000).unwrap(); // weak
        let s5 = slabs.add_synapse(3, 10, 0.60, 1_000).unwrap();
        assert_eq!(slabs.alive_count, 6);

        // Prune the 2 weak synapses (s2, s4).
        let pruned = slabs.prune_weak_synapses(0.05);
        assert_eq!(pruned, 2);
        assert_eq!(slabs.alive_count, 4);

        let pair = |a: u32, b: u32| {
            let mut v = vec![a, b];
            v.sort_unstable();
            v
        };

        // Outgoing chains visit the exact remaining alive synapses.
        assert_eq!(chain_set(&slabs, slabs.first_out[1], &slabs.next_out), pair(s0, s1));
        assert_eq!(chain_set(&slabs, slabs.first_out[2], &slabs.next_out), vec![s3]);
        assert_eq!(chain_set(&slabs, slabs.first_out[3], &slabs.next_out), vec![s5]);

        // Incoming chains likewise, with zero orphans.
        assert_eq!(chain_set(&slabs, slabs.first_in[10], &slabs.next_in), pair(s0, s5));
        assert_eq!(chain_set(&slabs, slabs.first_in[11], &slabs.next_in), pair(s1, s3));
        assert_eq!(slabs.first_in[12], SYNAPSE_NONE, "pruned target must be unlinked");

        // Total chain visits must equal alive_count (no duplicates/orphans).
        let mut total = 0;
        for n in 0..4u32 {
            let mut cur = slabs.first_out[n as usize];
            while cur != SYNAPSE_NONE {
                total += 1;
                cur = slabs.next_out[cur as usize];
            }
        }
        assert_eq!(total, 4);

        // Rebuild from the alive bitmap: chains must remain exact.
        slabs.rebuild_free_slots_and_count();
        assert_eq!(slabs.alive_count, 4);
        assert_eq!(chain_set(&slabs, slabs.first_out[1], &slabs.next_out), pair(s0, s1));
        assert_eq!(chain_set(&slabs, slabs.first_out[2], &slabs.next_out), vec![s3]);
        assert_eq!(chain_set(&slabs, slabs.first_out[3], &slabs.next_out), vec![s5]);
        assert_eq!(chain_set(&slabs, slabs.first_in[10], &slabs.next_in), pair(s0, s5));
        assert_eq!(chain_set(&slabs, slabs.first_in[11], &slabs.next_in), pair(s1, s3));
        assert_eq!(slabs.first_in[12], SYNAPSE_NONE);

        // remove_synapse cleanly unlinks and returns the slot to free_slots.
        slabs.remove_synapse(s0 as usize);
        assert_eq!(slabs.alive_count, 3);
        assert_eq!(chain_set(&slabs, slabs.first_out[1], &slabs.next_out), vec![s1]);
        assert_eq!(chain_set(&slabs, slabs.first_in[10], &slabs.next_in), vec![s5]);
        let reused = slabs.add_synapse(9, 9, 0.3, 1_000).expect("freed slot must be reusable");
        assert_eq!(reused, s0, "slot must return to the free pool");
    }

    #[test]
    fn unlink_and_double_remove_never_panic() {
        let mut slabs = SynapseSlabAllocator::new(64);
        let s = slabs.add_synapse(1, 2, 0.5, 1_000).unwrap() as usize;
        slabs.remove_synapse(s);
        assert_eq!(slabs.alive_count, 0);
        // Second remove on an already-dead slot with SYNAPSE_NONE heads must not panic.
        slabs.remove_synapse(s);
        assert_eq!(slabs.alive_count, 0);
    }

    /// Phase 18 Step 3A — the lazy trace must equal the exact exponential
    /// `e0 · exp(−Δt_ms/τ_e)` without any full-slab scan, and the first
    /// touch on an untouched slot must store only the incoming delta.
    #[test]
    fn lazy_eligibility_decay_matches_exact_exponential_without_full_scan() {
        let mut slabs = SynapseSlabAllocator::new(64);
        let syn = slabs.add_synapse(1, 2, 0.5, 1_000).unwrap() as usize;

        // Seed a trace as if it had been written at t0 (add_synapse zeroes
        // both arrays, so stamp them explicitly).
        let e0 = 0.7f32;
        let t0 = 1_000_000u64; // 1 s
        slabs.eligibility[syn] = e0;
        slabs.last_elig_us[syn] = t0;

        // τ_e = 10 000 ms, Δt = 10 s → e0 · e^(−1.0), within 1e-5.
        let tau_ms = 10_000.0f32;
        let now = t0 + 10_000_000;
        let expected = e0 * (-1.0f32).exp();
        let got = slabs.decayed_eligibility(syn, now, tau_ms);
        assert!((got - expected).abs() < 1e-5, "got {got}, expected {expected}");

        // Touch materialises the decay, adds the delta and stamps the time.
        let touched = slabs.touch_eligibility(syn, now, 0.25, tau_ms);
        assert!((touched - (expected + 0.25)).abs() < 1e-5);
        assert_eq!(slabs.last_elig_us[syn], now);

        // A later decay uses the freshly stamped base: +5 s = τ/2.
        let later = now + 5_000_000;
        let expected2 = touched * (-0.5f32).exp();
        let got2 = slabs.decayed_eligibility(syn, later, tau_ms);
        assert!((got2 - expected2).abs() < 1e-5);

        // Flush commits the decay without a delta and stamps the time.
        let flushed = slabs.flush_eligibility(syn, later, tau_ms);
        assert!((flushed - expected2).abs() < 1e-5);
        assert_eq!(slabs.last_elig_us[syn], later);

        // τ_e clamping: τ = 1 ms is clamped to TAU_E_MIN_MS = 5 000 ms, so
        // Δt = 5 s decays by exactly e^(−1.0).
        let clamped = slabs.decayed_eligibility(syn, later + 5_000_000, 1.0);
        let expected_clamped = flushed * (-1.0f32).exp();
        assert!((clamped - expected_clamped).abs() < 1e-5);

        // First touch on an untouched slot stores only the delta.
        let syn2 = slabs.add_synapse(1, 2, 0.5, 1_000).unwrap() as usize;
        assert_eq!(slabs.last_elig_us[syn2], 0);
        assert_eq!(slabs.decayed_eligibility(syn2, now, tau_ms), 0.0);
        let first = slabs.touch_eligibility(syn2, now, 0.4, tau_ms);
        assert!((first - 0.4).abs() < 1e-6);
        assert_eq!(slabs.last_elig_us[syn2], now);

        // Freeing a slot resets its lazy-decay timestamp.
        slabs.remove_synapse(syn2);
        assert_eq!(slabs.last_elig_us[syn2], 0);
    }

    /// Phase 18 Step 3A — at the default 1M-slot capacity a 100 Hz SNN
    /// tick (adjacency walk + O(1) lazy eligibility touches over the
    /// active population, zero full-slab scans) must keep p99 ≤ 10 ms.
    #[test]
    fn one_million_synapse_slab_tick_p99_under_10ms() {
        use std::time::Instant;

        let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
        assert_eq!(slabs.capacity, 1_048_576);

        // Small active topology on top of the 1M slab: 128 sources × 8
        // outgoing synapses each = 1024 alive synapses.
        let n = 128usize;
        let src: Vec<u32> = (0..n as u32).collect();
        for (i, &s) in src.iter().enumerate() {
            for k in 0..8u32 {
                let t = ((i + k as usize + 1) % n) as u32;
                assert!(slabs.add_synapse(s, t, 0.1, 1).is_some());
            }
        }
        assert_eq!(slabs.alive_count, n * 8);

        // 5 warm-up ticks (page/TLB warm-up on the 48 MiB slab), then 200
        // measured ticks at 100 Hz (10 ms of virtual time each).
        let mut now_us: u64 = 1_000_000;
        let mut times_us = [0u64; 200];
        for warm in 0..5 {
            now_us += 10_000;
            let mut acc = 0.0f32;
            for i in 0..n {
                let mut cur = slabs.first_out[src[i] as usize];
                while cur != SYNAPSE_NONE {
                    acc += slabs.touch_eligibility(cur as usize, now_us, 0.001, DEFAULT_TAU_E_MS);
                    cur = slabs.next_out[cur as usize];
                }
            }
            assert!(acc.is_finite(), "warm-up tick {warm} produced non-finite eligibility");
        }
        for t in times_us.iter_mut() {
            now_us += 10_000; // 100 Hz → 10 ms per tick
            let start = Instant::now();
            let mut acc = 0.0f32;
            // Adjacency walk over the active population only — O(degree),
            // never O(capacity).
            for i in 0..n {
                let mut cur = slabs.first_out[src[i] as usize];
                while cur != SYNAPSE_NONE {
                    acc += slabs.touch_eligibility(cur as usize, now_us, 0.001, DEFAULT_TAU_E_MS);
                    cur = slabs.next_out[cur as usize];
                }
            }
            *t = start.elapsed().as_micros() as u64;
            assert!(acc.is_finite(), "tick produced non-finite eligibility");
        }

        times_us.sort_unstable();
        let p99 = times_us[197]; // nearest-rank p99 of 200 samples
        eprintln!("1M-slab 100 Hz tick: p99 = {p99} µs (budget 10 000 µs)");
        assert!(p99 <= 10_000, "p99 tick {p99} µs exceeds the 10 ms budget");
    }
}