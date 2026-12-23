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

/// Default connectome capacity: 16 384 synapse slots (Phase 11 expanded
/// connectome). Checkpoints record the slab capacity, so every site that
/// loads a daemon/trainer checkpoint MUST construct with this exact value
/// (`CheckpointError::CapacityMismatch` stays strictly enforced).
pub const DEFAULT_SYNAPSE_CAPACITY: usize = 16_384;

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
    pub metaplasticity: Vec<f32>,
    pub delays_us: Vec<u32>,
    pub alive: Vec<bool>,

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
            metaplasticity: vec![0.0; cap],
            delays_us: vec![0; cap],
            alive: vec![false; cap],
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
        self.metaplasticity[slot] = 0.0;
        self.delays_us[slot] = delay_us;
        self.alive[slot] = true;
        self.alive_count += 1;
        self.link_slot(slot);
        Some(slot as u32)
    }

    #[inline]
    fn free_slot(&mut self, slot: usize) {
        if self.alive[slot] {
            self.unlink_slot(slot);
            self.alive[slot] = false;
            self.alive_count -= 1;
            self.free_slots.push(slot as u32);
        }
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
    pub fn prune_weak_synapses(&mut self, threshold: f32) -> usize {
        let mut pruned = 0;
        for s in 0..self.capacity {
            if self.alive[s] && self.weights[s].abs() < threshold {
                self.free_slot(s);
                pruned += 1;
            }
        }
        pruned
    }

    /// Phase 11 Step 2A — pacemaker-safe homeostatic pruning: free weak
    /// unused synapses (|w| < `threshold`) back to the `free_slots` stack,
    /// but NEVER sever an outgoing synapse sourced from an
    /// `EndogenousPacemaker` seed neuron (Boundary 3: the endogenous rhythm
    /// is guaranteed forever). Zero heap; slots return through the intrusive
    /// adjacency unlink + fixed `free_slots` stack.
    pub fn prune_weak_plastic_synapses(
        &mut self,
        arena: &NeuronArena,
        threshold: f32,
    ) -> usize {
        let mut pruned = 0;
        for s in 0..self.capacity {
            if self.alive[s]
                && !arena.is_pacemaker(self.sources[s])
                && self.weights[s].abs() < threshold
            {
                self.free_slot(s);
                pruned += 1;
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
        let mut alive = 0usize;
        for s in (0..self.capacity).rev() {
            if self.alive[s] {
                alive += 1;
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
}

#[cfg(test)]
mod tests {
    use super::{SynapseSlabAllocator, SYNAPSE_NONE};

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
}