//! DMN episodic replay: a fixed-capacity ring buffer of episodic traces and
//! an associative replay step that merges past events sharing common
//! intermediate nodes into an associative hypothesis vector.

/// Maximum nodes recorded per episode.
pub const TRACE_NODES: usize = 8;
/// Maximum links produced per replay step (fixed, no allocation).
pub const MAX_LINKS: usize = 64;

/// One episodic trace: an ordered node sequence with an optional reward.
#[derive(Clone, Copy, Debug)]
pub struct EpisodicTrace {
    pub t_us: u64,
    pub nodes: [u32; TRACE_NODES],
    pub n_nodes: u8,
    pub reward: f32,
}

impl EpisodicTrace {
    pub fn new(t_us: u64, reward: f32) -> Self {
        EpisodicTrace {
            t_us,
            nodes: [0; TRACE_NODES],
            n_nodes: 0,
            reward,
        }
    }

    #[inline]
    pub fn push_node(&mut self, node: u32) {
        if (self.n_nodes as usize) < TRACE_NODES {
            self.nodes[self.n_nodes as usize] = node;
            self.n_nodes += 1;
        }
    }

    #[inline]
    pub fn first(&self) -> Option<u32> {
        (self.n_nodes > 0).then_some(self.nodes[0])
    }

    #[inline]
    pub fn last(&self) -> Option<u32> {
        (self.n_nodes > 0).then_some(self.nodes[(self.n_nodes - 1) as usize])
    }
}

/// Fixed-capacity ring buffer. Pre-allocated at construction; `push` overwrites
/// the oldest slot when full (zero heap allocation afterwards).
pub struct RingBuffer<T, const N: usize> {
    buf: Vec<T>,
    len: usize,
    head: usize,
}

impl<T: Copy, const N: usize> RingBuffer<T, N> {
    pub fn new(fill: T) -> Self {
        RingBuffer {
            buf: vec![fill; N],
            len: 0,
            head: 0,
        }
    }

    pub fn push(&mut self, item: T) {
        if self.len < N {
            self.buf[self.len] = item;
            self.len += 1;
        } else {
            self.buf[self.head] = item;
            self.head = (self.head + 1) % N;
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.head = 0;
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Logical index (0 = oldest when full).
    #[inline]
    pub fn get(&self, i: usize) -> Option<T> {
        if i >= self.len {
            return None;
        }
        let phys = if self.len < N {
            i
        } else {
            (self.head + i) % N
        };
        Some(self.buf[phys])
    }
}

/// DMN ring buffer over episodic traces (spec capacity: 4096).
pub type EpisodicBuffer = RingBuffer<EpisodicTrace, 4096>;

/// One associative link produced by a replay step.
#[derive(Clone, Copy, Debug, Default)]
pub struct AssocLink {
    pub from: u32,
    pub to: u32,
    pub strength: f32,
}

/// DMN replay step: merge past events sharing a common intermediate node and
/// fill (a) a fixed `links` array of associative hypotheses and (b) a
/// hypothesis vector `hypo` indexed by neuron id (evidence accumulated on
/// shared intermediate nodes). Returns the number of links written. Zero
/// heap allocation.
pub fn run_dmn_replay_step(
    buf: &EpisodicBuffer,
    links: &mut [AssocLink; MAX_LINKS],
    hypo: &mut [f32],
) -> usize {
    for k in 0..links.len() {
        links[k] = AssocLink::default();
    }
    for j in 0..hypo.len() {
        hypo[j] = 0.0;
    }
    let mut n_links = 0;
    let n = buf.len();
    for i in 0..n {
        let Some(ti) = buf.get(i) else { continue };
        if ti.n_nodes < 2 {
            continue;
        }
        for k in (i + 1)..n {
            if n_links >= MAX_LINKS {
                return n_links;
            }
            let Some(tj) = buf.get(k) else { continue };
            if tj.n_nodes < 2 {
                continue;
            }
            // Common intermediate node check: any non-start node of `ti`
            // matching any non-end node of `tj` bridges `ti.first() -> tj.last()`.
            let shared = (1..ti.n_nodes as usize).any(|a| {
                (0..tj.n_nodes as usize - 1).any(|b| ti.nodes[a] == tj.nodes[b])
            });
            if !shared {
                continue;
            }
            let (Some(from), Some(to)) = (ti.first(), tj.last()) else {
                continue;
            };
            if from == to {
                continue;
            }
            let strength = (ti.reward.abs() + tj.reward.abs() + 0.5)
                / ((ti.t_us.abs_diff(tj.t_us) as f32 / 1_000_000.0) + 1.0);
            links[n_links] = AssocLink { from, to, strength };
            n_links += 1;
            // Hypothesis vector: evidence on every shared intermediate node.
            for a in 1..ti.n_nodes as usize {
                if (0..tj.n_nodes as usize - 1).any(|b| ti.nodes[a] == tj.nodes[b]) {
                    let node = ti.nodes[a] as usize;
                    if node < hypo.len() {
                        hypo[node] += strength;
                    }
                }
            }
        }
    }
    n_links
}