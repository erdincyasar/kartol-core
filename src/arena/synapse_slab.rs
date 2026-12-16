//! Slab-allocated synapse store (32-slot fixed blocks, SoA).
//!
//! Zero heap allocation during the simulation loop: all arrays are
//! pre-allocated at construction; freed slots return to a fixed `free_slabs`
//! stack. Targets are `u32` (`u16` is forbidden).

use super::neuron_arena::FreeList;

/// Fixed slab size (synapses per slab).
pub const SLAB_SIZE: usize = 32;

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
        }
    }

    #[inline]
    pub fn slab_of(&self, syn: usize) -> usize {
        syn / SLAB_SIZE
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
        Some(slot as u32)
    }

    #[inline]
    fn free_slot(&mut self, slot: usize) {
        if self.alive[slot] {
            self.alive[slot] = false;
            self.alive_count -= 1;
            self.free_slots.push(slot as u32);
        }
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

    /// SET-based structural plasticity rewire: add `src -> dst` only if the
    /// pair is not already present (set semantics, no duplicates), using the
    /// `free_slots` stack. Returns the new synapse id, or `None` if the pair
    /// already exists or the pool is exhausted.
    pub fn rewire_synapses(
        &mut self,
        src: u32,
        dst: u32,
        w: f32,
        delay_us: u32,
    ) -> Option<u32> {
        for s in 0..self.capacity {
            if self.alive[s] && self.sources[s] == src && self.targets[s] == dst {
                return None; // set semantics: pair already present
            }
        }
        self.add_synapse(src, dst, w, delay_us)
    }

    /// Rebuild `free_slots` and `alive_count` directly from `alive` after
    /// checkpoint restore (zero heap allocation).
    pub fn rebuild_free_slots_and_count(&mut self) {
        self.free_slots.clear();
        let mut alive = 0usize;
        for s in (0..self.capacity).rev() {
            if self.alive[s] {
                alive += 1;
            } else {
                self.free_slots.push(s as u32);
            }
        }
        self.alive_count = alive;
    }

    /// Total eligibility contribution of synapses sourced from `src`
    /// (used by silent-synapse neurogenesis evaluation).
    pub fn source_eligibility(&self, src: u32) -> f32 {
        let mut acc = 0.0;
        for s in 0..self.capacity {
            if self.alive[s] && self.sources[s] == src {
                acc += self.eligibility[s];
            }
        }
        acc
    }

    /// Total eligibility accumulated on synapses targeting `dst` (the
    /// silent-synapse contribution a young neuron collects while immature).
    pub fn target_eligibility(&self, dst: u32) -> f32 {
        let mut acc = 0.0;
        for s in 0..self.capacity {
            if self.alive[s] && self.targets[s] == dst {
                acc += self.eligibility[s];
            }
        }
        acc
    }
}