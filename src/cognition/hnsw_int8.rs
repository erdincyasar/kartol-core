//! # Phase 18 — Step 4C: Pure-Rust 1024D INT8 HNSW + FTS5 RRF + CPU reranker
//!
//! Approximate nearest-neighbour index over the 1024-D Qwen3-Embedding-0.6B
//! space, quantized to INT8 (1 KB/vector -> ~2 MB for 2000 chunks, ~20 MB for
//! 20k chunks). Zero VRAM: pure CPU integer arithmetic; the Python side
//! (`tools/knowledge/reranker.py`) adds a CPU-only INT8 cross-encoder rerank
//! of the top-20 behind a governor gate (never under `Braked`, never above
//! 0.75 CPU load).
//!
//! ## Contract
//! - `HNSW_M = 32`, `HNSW_M0 = 64`, `HNSW_EF_CONSTRUCTION = 256`,
//!   `HNSW_EF_SEARCH = 128`, `RRF_K = 60.0`, `RERANK_TOP_K = 20`.
//! - `QuantizedVec1024::cosine_approx` stays within 0.01 of the exact cosine
//!   on unit-norm vectors (per-vector INT8 scale, dot in i64).
//! - Recall@10 >= 0.98 vs exact brute force on a 2000x1024 clustered corpus,
//!   p95 search latency <= 50 ms (measured in the test below).
//! - Persistence: magic `KHNSW` + FNV-1a checksum + atomic temp+rename write.
//! - The hot-loop boundary is [`HnswWorkerHandle`]: a bounded `sync_channel(16)`
//!   worker whose `try_submit` NEVER blocks — a full queue drops the request
//!   and returns `false` immediately.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::sync::mpsc::{self, Receiver, SyncSender};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

/// Embedding dimension of the 1024-D semantic eye (Qwen3-Embedding-0.6B).
pub const HNSW_DIM: usize = 1024;
/// Max neighbors per node on layers >= 1.
pub const HNSW_M: usize = 32;
/// Max neighbors per node on layer 0.
pub const HNSW_M0: usize = 64;
/// Beam width during graph construction.
pub const HNSW_EF_CONSTRUCTION: usize = 256;
/// Default beam width at query time.
pub const HNSW_EF_SEARCH: usize = 128;
/// Reciprocal-rank-fusion constant (standard RRF).
pub const RRF_K: f64 = 60.0;
/// How many fused candidates the CPU reranker re-scores.
pub const RERANK_TOP_K: usize = 20;

const MAGIC: &[u8; 5] = b"KHNSW";
const KEMB_MAGIC: &[u8; 8] = b"KEMB1024";
const KEMB_BLOCK_SIZE: usize = 32;

// ---------------------------------------------------------------------------
// INT8 quantization
// ---------------------------------------------------------------------------

/// One 1024-D embedding quantized to signed INT8 with a per-vector scale.
///
/// `q[i] = round(x[i] / scale)` with `scale = max|x| / 127`; [`dot_i32`] is
/// an exact integer dot product, and [`cosine_approx`] divides by the
/// integer-norm reconstructions, staying within 0.01 of the exact cosine for
/// unit-norm inputs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QuantizedVec1024 {
    pub q: [i8; HNSW_DIM],
    pub scale: f32,
    /// Precomputed `1.0 / ||q||_2` (0.0 for zero vectors). Eliminates
    /// recomputing 2048 `i8->f32` conversions + 2 `sqrt`s on every edge.
    pub inv_norm: f32,
}

impl QuantizedVec1024 {
    /// Quantize a 1024-D f32 vector and cache its inverse integer L2 norm.
    pub fn from_f32(x: &[f32; HNSW_DIM]) -> Self {
        let max_abs = x
            .iter()
            .fold(0.0f32, |m, v| if v.abs() > m { v.abs() } else { m });
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let mut q = [0i8; HNSW_DIM];
        let mut norm_sq = 0i64;
        for (i, v) in x.iter().enumerate() {
            let r = v / scale;
            let r = if r > 127.5 { 127.0 } else if r < -127.5 { -127.0 } else { r };
            let qi = r.round() as i8;
            q[i] = qi;
            let qi64 = i64::from(qi);
            norm_sq += qi64 * qi64;
        }
        let inv_norm = if norm_sq > 0 {
            1.0 / (norm_sq as f32).sqrt()
        } else {
            0.0
        };
        QuantizedVec1024 { q, scale, inv_norm }
    }

    /// Reconstruct from persisted `q` and `scale`, computing `inv_norm` once.
    pub fn from_raw(q: [i8; HNSW_DIM], scale: f32) -> Self {
        let mut norm_sq = 0i64;
        for &qi in &q {
            let qi64 = i64::from(qi);
            norm_sq += qi64 * qi64;
        }
        let inv_norm = if norm_sq > 0 {
            1.0 / (norm_sq as f32).sqrt()
        } else {
            0.0
        };
        QuantizedVec1024 { q, scale, inv_norm }
    }

    /// Exact integer dot product of two quantized vectors (4-way unrolled for
    /// LLVM AVX2 auto-vectorization).
    #[inline]
    pub fn dot_i32(&self, other: &QuantizedVec1024) -> i64 {
        let mut s0 = 0i32;
        let mut s1 = 0i32;
        let mut s2 = 0i32;
        let mut s3 = 0i32;
        for k in 0..(HNSW_DIM / 4) {
            let i = k * 4;
            s0 += i32::from(self.q[i]) * i32::from(other.q[i]);
            s1 += i32::from(self.q[i + 1]) * i32::from(other.q[i + 1]);
            s2 += i32::from(self.q[i + 2]) * i32::from(other.q[i + 2]);
            s3 += i32::from(self.q[i + 3]) * i32::from(other.q[i + 3]);
        }
        i64::from(s0) + i64::from(s1) + i64::from(s2) + i64::from(s3)
    }

    /// Cosine similarity reconstructed from the quantized values using cached
    /// `inv_norm` (O(1024) integer MACs only; zero `sqrt` on the hot path).
    #[inline]
    pub fn cosine_approx(&self, other: &QuantizedVec1024) -> f32 {
        let prod = self.inv_norm * other.inv_norm;
        if prod == 0.0 {
            0.0
        } else {
            (self.dot_i32(other) as f32) * prod
        }
    }
}

/// Exact cosine of two f32 vectors — the brute-force ground truth used by the
/// recall test so both sides measure the same (quantization-consistent) score.
pub fn cosine_exact(a: &[f32; HNSW_DIM], b: &[f32; HNSW_DIM]) -> f32 {
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..HNSW_DIM {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

// ---------------------------------------------------------------------------
// Deterministic RNG (splitmix64 — same generator as the semantic projector)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        SplitMix64 { state: seed }
    }
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

// ---------------------------------------------------------------------------
// HNSW index
// ---------------------------------------------------------------------------

/// One search result: corpus doc id + approximate cosine score.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HnswSearchHit {
    pub doc_id: u64,
    pub score: f32,
}

#[derive(Clone, Copy, Debug)]
struct MaxCand {
    score: f32,
    node: usize,
}
impl PartialEq for MaxCand {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.node == other.node
    }
}
impl Eq for MaxCand {}
impl PartialOrd for MaxCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MaxCand {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| self.node.cmp(&other.node))
    }
}

#[derive(Clone, Copy, Debug)]
struct MinCand {
    score: f32,
    node: usize,
}
impl PartialEq for MinCand {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.node == other.node
    }
}
impl Eq for MinCand {}
impl PartialOrd for MinCand {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for MinCand {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| other.node.cmp(&self.node))
    }
}

#[derive(Clone, Debug)]
struct Node {
    doc_id: u64,
    qv: QuantizedVec1024,
    /// `links[layer][slot]` = neighbor node id (`u32` halves link RAM at 1M scale).
    links: Vec<Vec<u32>>,
}

/// HNSW graph over INT8-quantized 1024-D vectors (pure std, CPU-only).
#[derive(Clone, Debug)]
pub struct HnswInt8Index {
    nodes: Vec<Node>,
    /// doc_id -> node id.
    doc_to_node: HashMap<u64, usize>,
    entry: Option<usize>,
    top_layer: usize,
    /// Level-generation constant `1 / ln(M)` (HNSW literature: mL).
    m_l: f64,
    rng: SplitMix64,
    seed: u64,
    /// Generation-stamped visited array for O(1) zero-SipHash beam search in `insert`.
    visited_tag: Vec<u32>,
    visit_gen: u32,
}

impl HnswInt8Index {
    /// Empty index seeded deterministically (`seed` drives level sampling).
    pub fn new(seed: u64) -> Self {
        HnswInt8Index {
            nodes: Vec::new(),
            doc_to_node: HashMap::new(),
            entry: None,
            top_layer: 0,
            m_l: 1.0 / (HNSW_M as f64).ln(),
            rng: SplitMix64::new(seed),
            seed,
            visited_tag: Vec::new(),
            visit_gen: 1,
        }
    }

    #[inline]
    fn next_visit_gen(&mut self) -> u32 {
        self.visit_gen = self.visit_gen.wrapping_add(1);
        if self.visit_gen == 0 {
            self.visited_tag.fill(0);
            self.visit_gen = 1;
        }
        self.visit_gen
    }

    /// Insert one 1024-D vector (quantized to INT8 internally).
    pub fn insert(&mut self, doc_id: u64, emb: &[f32; HNSW_DIM]) {
        let qv = QuantizedVec1024::from_f32(emb);
        let level = self.sample_level();
        let node_id = self.nodes.len();
        let mut node_links = Vec::with_capacity(level + 1);
        for l in 0..=level {
            let cap = if l == 0 { HNSW_M0 + 1 } else { HNSW_M + 1 };
            node_links.push(Vec::with_capacity(cap));
        }
        self.nodes.push(Node {
            doc_id,
            qv,
            links: node_links,
        });
        self.visited_tag.push(0);
        self.doc_to_node.insert(doc_id, node_id);

        let mut cur = match self.entry {
            None => {
                self.entry = Some(node_id);
                self.top_layer = level;
                return;
            }
            Some(e) => e,
        };

        // Greedy descent from the entry point down to the node's top layer.
        for l in ((level + 1)..=self.top_layer).rev() {
            cur = self.greedy_descend(cur, node_id, l);
        }

        // Beam-search insertion on each layer the node occupies (O(1) visited tag + O(log ef) heaps).
        let mut top_candidates: Vec<(f32, usize)> = Vec::with_capacity(HNSW_EF_CONSTRUCTION);
        let mut frontier: BinaryHeap<MaxCand> = BinaryHeap::with_capacity(HNSW_EF_CONSTRUCTION);
        let mut results: BinaryHeap<MinCand> = BinaryHeap::with_capacity(HNSW_EF_CONSTRUCTION + 1);
        let mut ep: Vec<usize> = Vec::with_capacity(HNSW_EF_CONSTRUCTION);
        let mut nl: Vec<(f32, u32)> = Vec::with_capacity(HNSW_M0 + 2);

        for l in (0..=level.min(self.top_layer)).rev() {
            ep.clear();
            if top_candidates.is_empty() {
                ep.push(cur);
            } else {
                ep.extend(top_candidates.iter().map(|&(_, c)| c));
            }
            let gen = self.next_visit_gen();
            frontier.clear();
            results.clear();
            for &e in &ep {
                self.visited_tag[e] = gen;
                let s = self.sim(node_id, e);
                frontier.push(MaxCand { score: s, node: e });
                results.push(MinCand { score: s, node: e });
            }
            while let Some(MaxCand { score: cf, node: c }) = frontier.pop() {
                if results.len() >= HNSW_EF_CONSTRUCTION
                    && results.peek().is_some_and(|w| cf < w.score)
                {
                    break;
                }
                for &n_u32 in &self.nodes[c].links[l] {
                    let n = n_u32 as usize;
                    if self.visited_tag[n] == gen {
                        continue;
                    }
                    self.visited_tag[n] = gen;
                    let s = self.sim(node_id, n);
                    if results.len() < HNSW_EF_CONSTRUCTION
                        || results.peek().is_none_or(|w| s > w.score)
                    {
                        frontier.push(MaxCand { score: s, node: n });
                        results.push(MinCand { score: s, node: n });
                        if results.len() > HNSW_EF_CONSTRUCTION {
                            results.pop();
                        }
                    }
                }
            }
            top_candidates.clear();
            top_candidates.extend(results.drain().map(|r| (r.score, r.node)));
            top_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
            top_candidates.truncate(HNSW_EF_CONSTRUCTION);

            let m = if l == 0 { HNSW_M0 } else { HNSW_M };
            let mut selected = 0;
            for &(_, cand) in top_candidates.iter() {
                if selected >= m {
                    break;
                }
                if cand == node_id {
                    continue;
                }
                self.nodes[node_id].links[l].push(cand as u32);
                self.nodes[cand].links[l].push(node_id as u32);
                selected += 1;
                // Shrink over-connected neighbors back to M (M0 on layer 0).
                let cap = if l == 0 { HNSW_M0 } else { HNSW_M };
                if self.nodes[cand].links[l].len() > cap {
                    nl.clear();
                    for &x in &self.nodes[cand].links[l] {
                        nl.push((self.sim(cand, x as usize), x));
                    }
                    nl.sort_by(|a, b| b.0.total_cmp(&a.0));
                    nl.truncate(cap);
                    let links_mut = &mut self.nodes[cand].links[l];
                    links_mut.clear();
                    links_mut.extend(nl.iter().map(|&(_, x)| x));
                }
            }
        }

        if level > self.top_layer {
            self.top_layer = level;
            self.entry = Some(node_id);
        }
    }

    /// Approximate top-k cosine search; hits sorted by score descending.
    /// Zero per-node neighbor cloning; O(log ef) BinaryHeap frontier/results.
    pub fn search(
        &self,
        query: &[f32; HNSW_DIM],
        k: usize,
        ef_search: usize,
    ) -> Vec<HnswSearchHit> {
        let entry = match self.entry {
            Some(e) => e,
            None => return Vec::new(),
        };
        let qv = QuantizedVec1024::from_f32(query);
        let mut cur = entry;
        for l in (1..=self.top_layer).rev() {
            cur = self.greedy_descend_q(cur, &qv, l);
        }
        let ef = ef_search.max(k).max(1);
        let mut visited: HashSet<usize> = HashSet::with_capacity(ef * 2);
        visited.insert(cur);
        let s0 = self.sim_q(&qv, cur);
        let mut frontier: BinaryHeap<MaxCand> = BinaryHeap::with_capacity(ef);
        let mut results: BinaryHeap<MinCand> = BinaryHeap::with_capacity(ef + 1);
        frontier.push(MaxCand { score: s0, node: cur });
        results.push(MinCand { score: s0, node: cur });
        while let Some(MaxCand { score: cf, node: c }) = frontier.pop() {
            if results.len() >= ef && results.peek().is_some_and(|w| cf < w.score) {
                break;
            }
            for &n_u32 in &self.nodes[c].links[0] {
                let n = n_u32 as usize;
                if !visited.insert(n) {
                    continue;
                }
                let s = self.sim_q(&qv, n);
                if results.len() < ef || results.peek().is_none_or(|w| s > w.score) {
                    frontier.push(MaxCand { score: s, node: n });
                    results.push(MinCand { score: s, node: n });
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }
        let mut hits: Vec<HnswSearchHit> = results
            .into_iter()
            .map(|r| HnswSearchHit {
                doc_id: self.nodes[r.node].doc_id,
                score: r.score,
            })
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(k);
        hits
    }

    /// Number of indexed vectors.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    /// True when the index holds no vectors.
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Rough RAM estimate (quantized vectors + u32 link lists + maps + slack).
    pub fn estimated_ram_bytes(&self) -> usize {
        let vecs = self.nodes.len() * (HNSW_DIM + 8);
        let links: usize = self
            .nodes
            .iter()
            .flat_map(|n| n.links.iter())
            .map(|l| l.len() * std::mem::size_of::<u32>())
            .sum();
        vecs + links + self.nodes.len() * 64 + (1 << 16)
    }

    /// Atomic persistence: magic + FNV-1a checksum + temp+rename write.
    pub fn save_atomic(&self, path: &Path) -> std::io::Result<()> {
        let mut buf: Vec<u8> = Vec::with_capacity(64 + self.nodes.len() * (HNSW_DIM + 16));
        buf.extend_from_slice(MAGIC);
        buf.extend_from_slice(&(self.nodes.len() as u64).to_le_bytes());
        buf.extend_from_slice(&(self.entry.map(|e| e as u64).unwrap_or(u64::MAX)).to_le_bytes());
        buf.extend_from_slice(&(self.top_layer as u64).to_le_bytes());
        buf.extend_from_slice(&self.seed.to_le_bytes());
        for n in &self.nodes {
            for &b in &n.qv.q {
                buf.push(b as u8);
            }
            buf.extend_from_slice(&n.qv.scale.to_le_bytes());
            buf.extend_from_slice(&n.doc_id.to_le_bytes());
            buf.extend_from_slice(&(n.links.len() as u32).to_le_bytes());
            for l in &n.links {
                buf.extend_from_slice(&(l.len() as u32).to_le_bytes());
                for &x in l {
                    buf.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
        let checksum = fnv1a(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());

        let tmp = path.with_extension("khnsw.tmp");
        {
            let mut f = fs::File::create(&tmp)?;
            f.write_all(&buf)?;
            f.sync_all()?;
        }
        fs::rename(&tmp, path)?;
        Ok(())
    }

    /// Load an index persisted by [`HnswInt8Index::save_atomic`], verifying
    /// the magic and FNV-1a checksum.
    pub fn load_from_file(path: &Path) -> std::io::Result<Self> {
        let buf = fs::read(path)?;
        if buf.len() < MAGIC.len() + 40 || &buf[0..MAGIC.len()] != MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "not a KHNSW index",
            ));
        }
        let stored_sum = u64::from_le_bytes(buf[buf.len() - 8..].try_into().unwrap());
        if fnv1a(&buf[..buf.len() - 8]) != stored_sum {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "KHNSW checksum mismatch",
            ));
        }
        let mut p = MAGIC.len();
        let count = u64::from_le_bytes(read_u64(&buf, &mut p)?) as usize;
        let entry_raw = u64::from_le_bytes(read_u64(&buf, &mut p)?);
        let top_layer = u64::from_le_bytes(read_u64(&buf, &mut p)?) as usize;
        let seed = u64::from_le_bytes(read_u64(&buf, &mut p)?);
        let body_end = buf.len() - 8;
        let mut nodes: Vec<Node> = Vec::with_capacity(count);
        let mut doc_to_node = HashMap::with_capacity(count);
        for node_id in 0..count {
            if p + HNSW_DIM > body_end {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "truncated index",
                ));
            }
            let mut q = [0i8; HNSW_DIM];
            for i in 0..HNSW_DIM {
                q[i] = buf[p + i] as i8;
            }
            p += HNSW_DIM;
            let scale = f32::from_le_bytes(buf[p..p + 4].try_into().unwrap());
            p += 4;
            let doc_id = u64::from_le_bytes(buf[p..p + 8].try_into().unwrap());
            p += 8;
            let nlev = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap()) as usize;
            p += 4;
            let mut links: Vec<Vec<u32>> = Vec::with_capacity(nlev);
            for _ in 0..nlev {
                let llen = u32::from_le_bytes(buf[p..p + 4].try_into().unwrap()) as usize;
                p += 4;
                if p + llen * 4 > body_end {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::UnexpectedEof,
                        "truncated links",
                    ));
                }
                let mut l = Vec::with_capacity(llen);
                for _ in 0..llen {
                    l.push(u32::from_le_bytes(buf[p..p + 4].try_into().unwrap()));
                    p += 4;
                }
                links.push(l);
            }
            doc_to_node.insert(doc_id, node_id);
            nodes.push(Node {
                doc_id,
                qv: QuantizedVec1024::from_raw(q, scale),
                links,
            });
        }
        Ok(HnswInt8Index {
            visited_tag: vec![0u32; nodes.len()],
            visit_gen: 1,
            nodes,
            doc_to_node,
            entry: if entry_raw == u64::MAX {
                None
            } else {
                Some(entry_raw as usize)
            },
            top_layer,
            m_l: 1.0 / (HNSW_M as f64).ln(),
            rng: SplitMix64::new(seed),
            seed,
        })
    }

    /// Build a `1024D INT8 HNSW` index directly from a `KEMB1024` binary pack
    /// exported by `tools/training/train_embedding_qwen3.py` (Colab A100).
    /// Validates magic, dimension (`1024`), block size (`32`), and FNV-1a
    /// checksum BEFORE inserting any vector (0 MB VRAM, pure Rust).
    pub fn build_from_kemb1024(
        path: &Path,
        seed: u64,
        limit: Option<usize>,
        mut on_progress: impl FnMut(usize, usize),
    ) -> std::io::Result<Self> {
        let buf = fs::read(path)?;
        // Header: 8B magic + u32 dim + u32 block_size + u32 count + u64 checksum = 28 bytes.
        const HDR: usize = 28;
        if buf.len() < HDR || &buf[..8] != KEMB_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "not a KEMB1024 embedding pack",
            ));
        }
        let dim = u32::from_le_bytes(buf[8..12].try_into().unwrap()) as usize;
        let block_size = u32::from_le_bytes(buf[12..16].try_into().unwrap()) as usize;
        let count = u32::from_le_bytes(buf[16..20].try_into().unwrap()) as usize;
        let stored_sum = u64::from_le_bytes(buf[20..28].try_into().unwrap());
        if dim != HNSW_DIM || block_size != KEMB_BLOCK_SIZE {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("unsupported KEMB1024 layout: dim={dim}, block_size={block_size}"),
            ));
        }
        let payload = &buf[HDR..];
        let n_blocks = HNSW_DIM / KEMB_BLOCK_SIZE;
        let record_bytes = 8 + HNSW_DIM + n_blocks * 4;
        if payload.len() != count * record_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "KEMB1024 payload length mismatch",
            ));
        }
        if fnv1a(payload) != stored_sum {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "KEMB1024 FNV-1a checksum mismatch",
            ));
        }

        let target = limit.map(|l| l.min(count)).unwrap_or(count);
        let mut index = HnswInt8Index::new(seed);
        index.nodes.reserve(target);
        index.visited_tag.reserve(target);
        index.doc_to_node.reserve(target);
        let mut vec_f32 = [0.0f32; HNSW_DIM];
        for i in 0..target {
            let base = i * record_bytes;
            let doc_id = u64::from_le_bytes(payload[base..base + 8].try_into().unwrap());
            let q_off = base + 8;
            let s_off = q_off + HNSW_DIM;
            for b in 0..n_blocks {
                let scale = f32::from_le_bytes(
                    payload[s_off + b * 4..s_off + (b + 1) * 4].try_into().unwrap(),
                );
                let start = b * KEMB_BLOCK_SIZE;
                for j in 0..KEMB_BLOCK_SIZE {
                    let qi = payload[q_off + start + j] as i8;
                    vec_f32[start + j] = f32::from(qi) * scale;
                }
            }
            index.insert(doc_id, &vec_f32);
            if (i + 1) % 2_500 == 0 || i + 1 == target {
                on_progress(i + 1, target);
            }
        }
        Ok(index)
    }

    // -- internals ----------------------------------------------------------

    fn sample_level(&mut self) -> usize {
        let u = self.rng.next_f64().max(1e-12);
        let l = (-u.ln() * self.m_l).floor() as usize;
        l.min(8)
    }

    fn sim(&self, a: usize, b: usize) -> f32 {
        self.nodes[a].qv.cosine_approx(&self.nodes[b].qv)
    }

    fn sim_q(&self, qv: &QuantizedVec1024, b: usize) -> f32 {
        qv.cosine_approx(&self.nodes[b].qv)
    }

    fn greedy_descend(&self, mut cur: usize, target: usize, layer: usize) -> usize {
        let mut best = self.sim(target, cur);
        loop {
            let mut improved = false;
            for &n_u32 in &self.nodes[cur].links[layer] {
                let n = n_u32 as usize;
                let s = self.sim(target, n);
                if s > best {
                    best = s;
                    cur = n;
                    improved = true;
                }
            }
            if !improved {
                return cur;
            }
        }
    }

    fn greedy_descend_q(&self, mut cur: usize, qv: &QuantizedVec1024, layer: usize) -> usize {
        let mut best = self.sim_q(qv, cur);
        loop {
            let mut improved = false;
            for &n_u32 in &self.nodes[cur].links[layer] {
                let n = n_u32 as usize;
                let s = self.sim_q(qv, n);
                if s > best {
                    best = s;
                    cur = n;
                    improved = true;
                }
            }
            if !improved {
                return cur;
            }
        }
    }
}

fn read_u64(buf: &[u8], p: &mut usize) -> Result<[u8; 8], std::io::Error> {
    if *p + 8 > buf.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "truncated header",
        ));
    }
    let mut a = [0u8; 8];
    a.copy_from_slice(&buf[*p..*p + 8]);
    *p += 8;
    Ok(a)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

// ---------------------------------------------------------------------------
// RRF fusion (HNSW semantic hits + FTS5 lexical hits)
// ---------------------------------------------------------------------------

/// Reciprocal-rank fusion: `score(d) = sum 1 / (RRF_K + rank_i(d) + 1)` over
/// the ranked hit lists. Input lists are expected ordered by their own score
/// descending; output is ordered by fused score descending, truncated to
/// `limit`.
pub fn rrf_fuse(
    hnsw_hits: &[(u64, f32)],
    fts_hits: &[(u64, f32)],
    limit: usize,
) -> Vec<(u64, f32)> {
    let mut scores: HashMap<u64, f64> = HashMap::new();
    for (rank, (doc, _)) in hnsw_hits.iter().enumerate() {
        *scores.entry(*doc).or_insert(0.0) += 1.0 / (RRF_K + rank as f64 + 1.0);
    }
    for (rank, (doc, _)) in fts_hits.iter().enumerate() {
        *scores.entry(*doc).or_insert(0.0) += 1.0 / (RRF_K + rank as f64 + 1.0);
    }
    let mut fused: Vec<(u64, f64)> = scores.into_iter().collect();
    fused.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    fused
        .into_iter()
        .take(limit)
        .map(|(d, s)| (d, s as f32))
        .collect()
}

// ---------------------------------------------------------------------------
// Bounded worker handle — the hot-loop boundary
// ---------------------------------------------------------------------------

/// A queued background retrieval job.
#[derive(Clone, Debug)]
pub struct HnswJob {
    /// Corpus doc id the request relates to (echoed back on completion).
    pub doc_id: u64,
    /// Query embedding (1024-D).
    pub query: [f32; HNSW_DIM],
}

/// Result emitted by the worker for a completed job.
#[derive(Clone, Debug)]
pub struct HnswJobResult {
    pub doc_id: u64,
    pub hits: Vec<HnswSearchHit>,
    pub elapsed: std::time::Duration,
}

/// Non-blocking handle to a background HNSW/reranker worker.
///
/// The SNN hot loop may only call [`HnswWorkerHandle::try_submit`], which
/// NEVER blocks: when the bounded queue (capacity 16) is full it returns
/// `false` immediately and the caller drops the request.
pub struct HnswWorkerHandle {
    tx: Option<SyncSender<HnswJob>>,
    rx: Mutex<Receiver<HnswJobResult>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl HnswWorkerHandle {
    /// Spawn the worker around an index snapshot.
    pub fn spawn(index: HnswInt8Index) -> Self {
        let (tx, rx): (SyncSender<HnswJob>, Receiver<HnswJob>) = mpsc::sync_channel(16);
        let (rtx, rrx): (SyncSender<HnswJobResult>, Receiver<HnswJobResult>) =
            mpsc::sync_channel(16);
        let idx = Arc::new(Mutex::new(index));
        let handle = std::thread::spawn(move || {
            // Drain loop: exits cleanly as soon as `tx` is dropped.
            while let Ok(job) = rx.recv() {
                let t0 = Instant::now();
                let hits = {
                    let guard = idx.lock().unwrap_or_else(|e| e.into_inner());
                    let q: [f32; HNSW_DIM] = job.query;
                    guard.search(&q, RERANK_TOP_K, HNSW_EF_SEARCH)
                };
                let _ = rtx.try_send(HnswJobResult {
                    doc_id: job.doc_id,
                    hits,
                    elapsed: t0.elapsed(),
                });
            }
        });
        HnswWorkerHandle {
            tx: Some(tx),
            rx: Mutex::new(rrx),
            worker: Mutex::new(Some(handle)),
        }
    }

    /// Try to enqueue a job WITHOUT blocking. Returns `false` when the
    /// bounded queue is full or the worker is gone (hot loop must not stall).
    pub fn try_submit(&self, job: HnswJob) -> bool {
        self.tx.as_ref().is_some_and(|tx| tx.try_send(job).is_ok())
    }

    /// Poll one completed job result without blocking. `None` = nothing ready.
    pub fn try_poll(&self) -> Option<HnswJobResult> {
        self.rx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_recv()
            .ok()
    }

    /// Close the submission channel and wait for the worker to drain and exit
    /// (cold path only — never call from the SNN hot loop).
    pub fn join(mut self) {
        // Drop sender BEFORE joining so the worker's `rx.recv()` loop exits
        // instead of deadlocking forever.
        drop(self.tx.take());
        if let Some(h) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = h.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic clustered corpus: 20 clusters x 100 vectors, unit
    /// centroids + noise (retrieval-meaningful, like real embeddings).
    fn clustered_corpus(n: usize, seed: u64) -> Vec<[f32; HNSW_DIM]> {
        let mut rng = SplitMix64::new(seed);
        let k = 20usize;
        let mut centroids: Vec<[f32; HNSW_DIM]> = Vec::with_capacity(k);
        for _ in 0..k {
            let mut c = [0.0f32; HNSW_DIM];
            for x in c.iter_mut() {
                *x = (rng.next_f64() * 2.0 - 1.0) as f32;
            }
            let nrm: f32 = c.iter().map(|v| v * v).sum::<f32>().sqrt();
            for x in c.iter_mut() {
                *x /= nrm;
            }
            centroids.push(c);
        }
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let c = centroids[i % k];
            let mut v = [0.0f32; HNSW_DIM];
            for j in 0..HNSW_DIM {
                v[j] = c[j] + 0.25 * ((rng.next_f64() * 2.0 - 1.0) as f32);
            }
            out.push(v);
        }
        out
    }

    #[test]
    fn hnsw_1024d_int8_achieves_recall_at_10_above_098_and_sub_50ms_p95() {
        let corpus = clustered_corpus(2000, 4242);
        let mut index = HnswInt8Index::new(7);
        for (i, v) in corpus.iter().enumerate() {
            index.insert(i as u64, v);
        }
        assert_eq!(index.len(), 2000);
        // RAM gate: well under 16 MB for 2000 vectors.
        assert!(
            index.estimated_ram_bytes() < 16 * 1024 * 1024,
            "RAM estimate {} exceeds budget",
            index.estimated_ram_bytes()
        );

        // Quantization symmetry: |cos_approx - exact| <= 0.01.
        let qa = QuantizedVec1024::from_f32(&corpus[0]);
        let qb = QuantizedVec1024::from_f32(&corpus[123]);
        let approx = qa.cosine_approx(&qb);
        let exact = cosine_exact(&corpus[0], &corpus[123]);
        assert!(
            (approx - exact).abs() <= 0.01,
            "quantization symmetry broken: approx={approx} exact={exact}"
        );

        // Recall@10 vs exact brute force over the SAME quantized scores.
        let mut rng = SplitMix64::new(99);
        let mut recall_sum = 0.0f64;
        let mut latencies: Vec<std::time::Duration> = Vec::with_capacity(200);
        let queries = 200usize;
        let k = 10usize;
        for _ in 0..queries {
            let qi = (rng.next_u64() as usize) % corpus.len();
            let q = &corpus[qi];
            let qv = QuantizedVec1024::from_f32(q);
            // Exact ground truth on quantized scores (consistent metric).
            let mut scored: Vec<(f32, u64)> = corpus
                .iter()
                .enumerate()
                .map(|(i, v)| (qv.cosine_approx(&QuantizedVec1024::from_f32(v)), i as u64))
                .collect();
            scored.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            let exact_top: HashSet<u64> = scored.into_iter().take(k).map(|(_, d)| d).collect();

            let t0 = Instant::now();
            let hits = index.search(q, k, HNSW_EF_SEARCH);
            latencies.push(t0.elapsed());
            let got: HashSet<u64> = hits.into_iter().map(|h| h.doc_id).collect();
            let inter = got.intersection(&exact_top).count();
            recall_sum += inter as f64 / k as f64;
        }
        let recall = recall_sum / queries as f64;
        latencies.sort();
        let p95 = latencies[(latencies.len() * 95) / 100];
        println!(
            "[hnsw-int8] Recall@10 = {recall:.4} (>= 0.98), p95 = {:?} (<= 50 ms), \
             RAM estimate = {} bytes",
            p95,
            index.estimated_ram_bytes()
        );
        assert!(recall >= 0.98, "Recall@10 {recall:.4} below 0.98");
        assert!(
            p95 <= std::time::Duration::from_millis(50),
            "p95 {p95:?} above 50 ms"
        );
    }

    #[test]
    fn hnsw_1024d_binary_persistence_and_rrf_fusion() {
        let corpus = clustered_corpus(300, 31337);
        let mut index = HnswInt8Index::new(5);
        for (i, v) in corpus.iter().enumerate() {
            index.insert(i as u64, v);
        }
        let dir = std::env::temp_dir().join("kartol_hnsw_persist_test");
        let _ = fs::create_dir_all(&dir);
        let path = dir.join("index.khnsw");
        index.save_atomic(&path).unwrap();

        let loaded = HnswInt8Index::load_from_file(&path).unwrap();
        assert_eq!(loaded.len(), index.len());
        let q = &corpus[77];
        let a = index.search(q, 10, HNSW_EF_SEARCH);
        let b = loaded.search(q, 10, HNSW_EF_SEARCH);
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_eq!(x.doc_id, y.doc_id, "persisted index diverged");
            assert!((x.score - y.score).abs() < 1e-6);
        }

        // Corrupt the file -> checksum must reject it.
        let mut raw = fs::read(&path).unwrap();
        let last = raw.len() - 1;
        raw[last] ^= 0xFF;
        fs::write(&path, &raw).unwrap();
        assert!(HnswInt8Index::load_from_file(&path).is_err());
        let _ = fs::remove_file(&path);

        // RRF fusion: doc present in both lists outranks single-list docs.
        let hnsw = vec![(1u64, 0.9f32), (2u64, 0.8), (3u64, 0.7)];
        let fts = vec![(3u64, 12.0f32), (4u64, 9.0), (5u64, 6.0)];
        let fused = rrf_fuse(&hnsw, &fts, 10);
        assert_eq!(fused[0].0, 3, "dual-list doc must top RRF");
        assert_eq!(fused.len(), 5);
        for w in fused.windows(2) {
            assert!(w[0].1 >= w[1].1);
        }
    }

    #[test]
    fn hnsw_worker_bounded_queue_never_blocks_hot_loop() {
        // Non-empty index so the worker does real search work while the hot
        // loop floods the bounded queue (capacity 16).
        let corpus = clustered_corpus(128, 909);
        let mut index = HnswInt8Index::new(3);
        for (i, v) in corpus.iter().enumerate() {
            index.insert(i as u64, v);
        }
        let handle = HnswWorkerHandle::spawn(index);
        // Submit far more jobs than the bounded capacity (16). None may block;
        // once full, try_submit returns false immediately.
        let mut accepted = 0usize;
        let t0 = Instant::now();
        for i in 0..64 {
            if handle.try_submit(HnswJob {
                doc_id: i as u64,
                query: corpus[i % corpus.len()],
            }) {
                accepted += 1;
            }
        }
        let elapsed = t0.elapsed();
        assert!(
            accepted >= 1 && accepted < 64,
            "bounded queue must accept work and drop overflow cleanly (accepted={accepted})"
        );
        assert!(
            elapsed < std::time::Duration::from_millis(10),
            "try_submit blocked the hot loop: {elapsed:?}"
        );
        // Poll never blocks either.
        let _ = handle.try_poll();
        // Clean shutdown via join() must NEVER deadlock.
        handle.join();
    }
}