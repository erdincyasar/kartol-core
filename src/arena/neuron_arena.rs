//! SoA (Structure of Arrays) neuron arena with cache-aware partitioning.
//!
//! Zero heap allocation during the simulation loop: every array is
//! pre-allocated at construction time to [`NEURON_CAPACITY`]. `spawn_neuron`
//! and `despawn_neuron` operate exclusively through bitsets and a fixed
//! free-list (swap pattern, no dynamic growth).

/// Arena capacity: 65_536 neurons (multiple of 64).
pub const NEURON_CAPACITY: usize = 65_536;
/// Default cache-aware partition size (neurons per partition).
pub const DEFAULT_PARTITION_SIZE: usize = 512;

/// Region identifiers (SoA `region_id`).
pub const REGION_SENSORY: u8 = 0;
/// Associative / DMN region.
pub const REGION_ASSOCIATIVE: u8 = 1;
/// Homeostatic region.
pub const REGION_HOMEOSTATIC: u8 = 2;
/// Action region.
pub const REGION_ACTION: u8 = 3;
/// Phase 20 Step 1B: Visual & proprioceptive dorsal region (`384..512`).
pub const REGION_VISUAL: u8 = 4;

/// Fixed-capacity free list. Pre-allocated at construction; `push`/`pop`
/// never grow the backing `Vec` (zero heap during the simulation loop).
pub struct FreeList {
    ids: Vec<u32>,
    len: usize,
}

impl FreeList {
    pub fn new(capacity: usize) -> Self {
        let mut ids = Vec::with_capacity(capacity);
        ids.resize(capacity, 0);
        FreeList { ids, len: 0 }
    }

    #[inline]
    pub fn push(&mut self, id: u32) {
        self.ids[self.len] = id;
        self.len += 1;
    }

    #[inline]
    pub fn pop(&mut self) -> Option<u32> {
        if self.len == 0 {
            None
        } else {
            self.len -= 1;
            Some(self.ids[self.len])
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// Cache-aware SoA neuron arena.
pub struct NeuronArena {
    /// Cache-aware partitioning granularity (neurons per partition).
    pub partition_size: usize,
    n_partitions: usize,
    free: FreeList,
    active_count: usize,

    // Bitset masks (silence/synapse vs maturity vs pacemaker separation).
    pub active_mask: Vec<u64>,
    pub mature_mask: Vec<u64>,
    pub pacemaker_mask: Vec<u64>,

    // Aligned SoA arrays.
    pub v: Vec<f32>,
    pub theta: Vec<f32>,
    pub s_trace: Vec<f32>,
    /// Presynaptic STD resource (starts at 1.0).
    pub x_resource: Vec<f32>,
    /// Local branching-rate estimate.
    pub sigma_est: Vec<f32>,
    pub pre_trace: Vec<f32>,
    pub post_trace: Vec<f32>,
    pub t_last: Vec<u64>,
    pub t_spike: Vec<u64>,
    /// 0: Sensory, 1: Associative/DMN, 2: Homeostatic, 3: Action.
    pub region_id: Vec<u8>,
    /// Per-neuron spike counter (used by experiments).
    pub spike_count: Vec<u64>,
}

impl NeuronArena {
    pub fn new(partition_size: usize) -> Self {
        let ps = partition_size.max(1);
        let n_part = NEURON_CAPACITY.div_ceil(ps);
        let mut free = FreeList::new(NEURON_CAPACITY);
        // Fill free list with every id (descending so pop() yields 0..N).
        for i in (0..NEURON_CAPACITY as u32).rev() {
            free.push(i);
        }
        let words = NEURON_CAPACITY / 64;
        NeuronArena {
            partition_size: ps,
            n_partitions: n_part,
            free,
            active_count: 0,
            active_mask: vec![0u64; words],
            mature_mask: vec![0u64; words],
            pacemaker_mask: vec![0u64; words],
            v: vec![0.0; NEURON_CAPACITY],
            theta: vec![0.0; NEURON_CAPACITY],
            s_trace: vec![0.0; NEURON_CAPACITY],
            x_resource: vec![1.0; NEURON_CAPACITY],
            sigma_est: vec![0.0; NEURON_CAPACITY],
            pre_trace: vec![0.0; NEURON_CAPACITY],
            post_trace: vec![0.0; NEURON_CAPACITY],
            t_last: vec![u64::MAX; NEURON_CAPACITY],
            t_spike: vec![u64::MAX; NEURON_CAPACITY],
            region_id: vec![0; NEURON_CAPACITY],
            spike_count: vec![0; NEURON_CAPACITY],
        }
    }

    // ---- bitset helpers ----

    #[inline]
    pub fn bit_set(mask: &mut [u64], id: usize) {
        mask[id >> 6] |= 1u64 << (id & 63);
    }

    #[inline]
    pub fn bit_get(mask: &[u64], id: usize) -> bool {
        mask[id >> 6] & (1u64 << (id & 63)) != 0
    }

    #[inline]
    pub fn bit_clear(mask: &mut [u64], id: usize) {
        mask[id >> 6] &= !(1u64 << (id & 63));
    }

    // ---- partitioning ----

    #[inline]
    pub fn partition_of(&self, id: u32) -> usize {
        (id as usize) / self.partition_size
    }

    #[inline]
    pub fn n_partitions(&self) -> usize {
        self.n_partitions
    }

    /// Cache-aware scan: iterate active neurons inside one partition.
    pub fn for_each_active_in_partition(&self, p: usize, f: &mut impl FnMut(u32)) {
        let start = p * self.partition_size;
        let end = (start + self.partition_size).min(NEURON_CAPACITY);
        for id in start..end {
            if Self::bit_get(&self.active_mask, id) {
                f(id as u32);
            }
        }
    }

    /// Iterate all active neurons (partition-ordered).
    pub fn for_each_active(&self, f: &mut impl FnMut(u32)) {
        for p in 0..self.n_partitions {
            self.for_each_active_in_partition(p, f);
        }
    }

    #[inline]
    pub fn active_count(&self) -> usize {
        self.active_count
    }

    // ---- lifecycle (bitset-only) ----

    pub fn spawn_neuron(&mut self, region: u8, mature: bool, is_pacemaker: bool) -> Option<u32> {
        let id = self.free.pop()? as usize;
        Self::bit_set(&mut self.active_mask, id);
        if mature {
            Self::bit_set(&mut self.mature_mask, id);
        } else {
            Self::bit_clear(&mut self.mature_mask, id);
        }
        if is_pacemaker {
            Self::bit_set(&mut self.pacemaker_mask, id);
        } else {
            Self::bit_clear(&mut self.pacemaker_mask, id);
        }
        self.v[id] = 0.0;
        self.theta[id] = 1.0;
        self.s_trace[id] = 0.0;
        self.x_resource[id] = 1.0;
        self.sigma_est[id] = Self::sigma_target(region);
        self.pre_trace[id] = 0.0;
        self.post_trace[id] = 0.0;
        self.t_last[id] = u64::MAX;
        self.t_spike[id] = u64::MAX;
        self.region_id[id] = region;
        self.spike_count[id] = 0;
        self.active_count += 1;
        Some(id as u32)
    }

    pub fn despawn_neuron(&mut self, id: u32) {
        let id = id as usize;
        if !Self::bit_get(&self.active_mask, id) {
            return;
        }
        Self::bit_clear(&mut self.active_mask, id);
        Self::bit_clear(&mut self.mature_mask, id);
        Self::bit_clear(&mut self.pacemaker_mask, id);
        self.free.push(id as u32);
        self.active_count -= 1;
    }

    #[inline]
    pub fn is_active(&self, id: u32) -> bool {
        Self::bit_get(&self.active_mask, id as usize)
    }

    #[inline]
    pub fn is_mature(&self, id: u32) -> bool {
        Self::bit_get(&self.mature_mask, id as usize)
    }

    #[inline]
    pub fn set_mature(&mut self, id: u32, mature: bool) {
        if mature {
            Self::bit_set(&mut self.mature_mask, id as usize);
        } else {
            Self::bit_clear(&mut self.mature_mask, id as usize);
        }
    }

    #[inline]
    pub fn is_pacemaker(&self, id: u32) -> bool {
        Self::bit_get(&self.pacemaker_mask, id as usize)
    }

    /// Phase 12 Step 1A — Deterministic 80/20 Dale's Law split in the
    /// associative cortex: non-pacemaker associative neurons at `id >= 80`
    /// with `id % 5 == 4` (~20%) act as GABAergic inhibitory interneurons
    /// (signed negative outgoing current; stored `weights[s] >= 0.0`
    /// represent conductance magnitude).
    #[inline]
    pub fn is_inhibitory(&self, id: u32) -> bool {
        let i = id as usize;
        i >= 80
            && i < NEURON_CAPACITY
            && self.region_id[i] == REGION_ASSOCIATIVE
            && !self.is_pacemaker(id)
            && (id % 5 == 4)
    }

    /// Rebuild `free` list and `active_count` directly from `active_mask`
    /// after checkpoint restore (zero heap allocation).
    pub fn rebuild_free_list_and_count(&mut self) {
        self.free.clear();
        let mut active = 0usize;
        for id in (0..NEURON_CAPACITY).rev() {
            if Self::bit_get(&self.active_mask, id) {
                active += 1;
            } else {
                self.free.push(id as u32);
            }
        }
        self.active_count = active;
    }

    // ---- regional firing-probability (sigma) homeostasis ----

    /// Target per-event spike probability matching the `[0.03, 0.35]`
    /// physiological homeostatic band (`0.20` in associative/DMN, `0.15` elsewhere).
    #[inline]
    pub fn sigma_target(region: u8) -> f32 {
        if region == REGION_ASSOCIATIVE {
            0.20
        } else {
            0.15
        }
    }

    /// EMA update of the local per-event spike-probability estimate (`[0.0, 1.0]`).
    pub fn update_sigma(&mut self, id: u32, spiked: bool, alpha: f32) {
        let i = id as usize;
        let est = self.sigma_est[i];
        self.sigma_est[i] = est + alpha * ((spiked as u8) as f32 - est);
    }

    /// Local homeostatic threshold multiplier keeping per-event firing rate near
    /// its regional physiological target (negative feedback):
    /// - quiet neurons (`est < target`) ease threshold gently down to `0.80`
    ///   (excitable on real input, zero spontaneous spikes when `v = 0`),
    /// - hyper-active neurons (`est > target`) raise threshold up to `3.0` to
    ///   damp runaway Pacemaker/DMN oscillations back into the ~1-3 Hz band.
    pub fn sigma_gain(&self, id: u32) -> f32 {
        let i = id as usize;
        let target = Self::sigma_target(self.region_id[i]).max(1e-3);
        let est = self.sigma_est[i];
        (est / target).clamp(0.80, 3.0)
    }
}