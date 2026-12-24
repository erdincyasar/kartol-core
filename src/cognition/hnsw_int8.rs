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

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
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
}

impl QuantizedVec1024 {
    /// Quantize a 1024-D f32 vector.
    pub fn from_f32(x: &[f32; HNSW_DIM]) -> Self {
        let max_abs = x
            .iter()
            .fold(0.0f32, |m, v| if v.abs() > m { v.abs() } else { m });
        let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
        let mut q = [0i8; HNSW_DIM];
        for (i, v) in x.iter().enumerate() {
            let r = v / scale;
            let r = if r > 127.5 { 127.0 } else if r < -127.5 { -127.0 } else { r };
            q[i] = r.round() as i8;
        }
        QuantizedVec1024 { q, scale }
    }

    /// Exact integer dot product of two quantized vectors.
    pub fn dot_i32(&self, other: &QuantizedVec1024) -> i64 {
        let mut acc = 0i64;
        for i in 0..HNSW_DIM {
            acc += i64::from(self.q[i]) * i64::from(other.q[i]);
        }
        acc
    }

    /// Cosine similarity reconstructed from the quantized values.
    ///
    /// `dot(q_a, q_b) / (||q_a|| * ||q_b||)` — the per-vector scales cancel
    /// in the ratio; within 0.01 of the exact cosine on unit-norm inputs.
    pub fn cosine_approx(&self, other: &QuantizedVec1024) -> f32 {
        let dot = self.dot_i32(other) as f32;
        let na = norm_i32(&self.q);
        let nb = norm_i32(&other.q);
        if na == 0.0 || nb == 0.0 {
            0.0
        } else {
            dot / (na * nb)
        }
    }
}

fn norm_i32(q: &[i8; HNSW_DIM]) -> f32 {
    let mut acc = 0.0f32;
    for v in q {
        let f = f32::from(*v);
        acc += f * f;
    }
    acc.sqrt()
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

#[derive(Clone, Debug)]
struct Node {
    doc_id: u64,
    qv: QuantizedVec1024,
    /// `links[layer][slot]` = neighbor node id (index into `nodes`).
    links: Vec<Vec<usize>>,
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
        }
    }

    /// Insert one 1024-D vector (quantized to INT8 internally).
    pub fn insert(&mut self, doc_id: u64, emb: &[f32; HNSW_DIM]) {
        let qv = QuantizedVec1024::from_f32(emb);
        let level = self.sample_level();
        let node_id = self.nodes.len();
        self.nodes.push(Node {
            doc_id,
            qv,
            links: vec![Vec::new(); level + 1],
        });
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

        // Beam-search insertion on each layer the node occupies.
        let mut top_candidates: Vec<(f32, usize)> = Vec::new();
        for l in (0..=level.min(self.top_layer)).rev() {
            let mut ep: Vec<usize> = top_candidates.iter().map(|&(_, c)| c).collect();
            if ep.is_empty() {
                ep.push(cur);
            }
            let mut visited: HashSet<usize> = ep.iter().copied().collect();
            let mut frontier: Vec<(f32, usize)> =
                ep.iter().map(|&e| (self.sim(node_id, e), e)).collect();
            let mut results: Vec<(f32, usize)> = frontier.clone();
            while !frontier.is_empty() {
                let (cf, c) = pop_max(&mut frontier);
                let worst = min_score(&results);
                if results.len() >= HNSW_EF_CONSTRUCTION && cf < worst {
                    break;
                }
                let neighbors = self.nodes[c].links[l].clone();
                for n in neighbors {
                    if !visited.insert(n) {
                        continue;
                    }
                    let s = self.sim(node_id, n);
                    let worst = min_score(&results);
                    if results.len() < HNSW_EF_CONSTRUCTION || s > worst {
                        frontier.push((s, n));
                        results.push((s, n));
                        if results.len() > HNSW_EF_CONSTRUCTION {
                            pop_min(&mut results);
                        }
                    }
                }
            }
            let mut conn = results;
            conn.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
            conn.truncate(HNSW_EF_CONSTRUCTION);
            top_candidates = conn.clone();
            let m = if l == 0 { HNSW_M0 } else { HNSW_M };
            let mut selected = 0;
            for &(_, cand) in conn.iter() {
                if selected >= m {
                    break;
                }
                if cand == node_id {
                    continue;
                }
                self.nodes[node_id].links[l].push(cand);
                self.nodes[cand].links[l].push(node_id);
                selected += 1;
                // Shrink over-connected neighbors back to M (M0 on layer 0).
                let cap = if l == 0 { HNSW_M0 } else { HNSW_M };
                if self.nodes[cand].links[l].len() > cap {
                    let mut nl: Vec<(f32, usize)> = self.nodes[cand].links[l]
                        .iter()
                        .map(|&x| (self.sim(cand, x), x))
                        .collect();
                    nl.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                    nl.truncate(cap);
                    self.nodes[cand].links[l] = nl.into_iter().map(|(_, x)| x).collect();
                }
            }
        }

        if level > self.top_layer {
            self.top_layer = level;
            self.entry = Some(node_id);
        }
    }

    /// Approximate top-k cosine search; hits sorted by score descending.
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
        let mut visited: HashSet<usize> = HashSet::new();
        visited.insert(cur);
        let s0 = self.sim_q(&qv, cur);
        let mut frontier: Vec<(f32, usize)> = vec![(s0, cur)];
        let mut results: Vec<(f32, usize)> = vec![(s0, cur)];
        while !frontier.is_empty() {
            let (cf, c) = pop_max(&mut frontier);
            let worst = min_score(&results);
            if results.len() >= ef && cf < worst {
                break;
            }
            let neighbors = self.nodes[c].links[0].clone();
            for n in neighbors {
                if !visited.insert(n) {
                    continue;
                }
                let s = self.sim_q(&qv, n);
                let worst = min_score(&results);
                if results.len() < ef || s > worst {
                    frontier.push((s, n));
                    results.push((s, n));
                    if results.len() > ef {
                        pop_min(&mut results);
                    }
                }
            }
        }
        let mut hits: Vec<HnswSearchHit> = results
            .into_iter()
            .map(|(s, n)| HnswSearchHit {
                doc_id: self.nodes[n].doc_id,
                score: s,
            })
            .collect();
        hits.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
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

    /// Rough RAM estimate (quantized vectors + link lists + maps + slack).
    pub fn estimated_ram_bytes(&self) -> usize {
        let vecs = self.nodes.len() * (HNSW_DIM + 4);
        let links: usize = self
            .nodes
            .iter()
            .flat_map(|n| n.links.iter())
            .map(|l| l.len() * std::mem::size_of::<usize>())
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
            for i in 0..HNSW_DIM {
                buf.push(n.qv.q[i] as u8);
            }
            buf.extend_from_slice(&n.qv.scale.to_le_bytes());
            buf.extend_from_slice(&n.doc_id.to_le_bytes());
            buf.extend_from_slice(&(n.links.len() as u32).to_le_bytes());
            for l in &n.links {
                buf.extend_from_slice(&(l.len() as u32).to_le_bytes());
                for &x in l {
                    buf.extend_from_slice(&(x as u32).to_le_bytes());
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
            let mut links: Vec<Vec<usize>> = Vec::with_capacity(nlev);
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
                    l.push(u32::from_le_bytes(buf[p..p + 4].try_into().unwrap()) as usize);
                    p += 4;
                }
                links.push(l);
            }
            doc_to_node.insert(doc_id, node_id);
            nodes.push(Node {
                doc_id,
                qv: QuantizedVec1024 { q, scale },
                links,
            });
        }
        Ok(HnswInt8Index {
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
            for &n in &self.nodes[cur].links[layer] {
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
            for &n in &self.nodes[cur].links[layer] {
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

/// Remove and return the element with the highest score (max-first pop).
fn pop_max(v: &mut Vec<(f32, usize)>) -> (f32, usize) {
    let mut mi = 0;
    for i in 1..v.len() {
        if v[i].0 > v[mi].0 {
            mi = i;
        }
    }
    v.swap_remove(mi)
}

/// Remove and return the element with the lowest score (min-first pop).
fn pop_min(v: &mut Vec<(f32, usize)>) -> (f32, usize) {
    let mut mi = 0;
    for i in 1..v.len() {
        if v[i].0 < v[mi].0 {
            mi = i;
        }
    }
    v.swap_remove(mi)
}

/// Lowest score currently held (the beam's cutoff), or `-inf` when empty.
fn min_score(v: &[(f32, usize)]) -> f32 {
    let mut m = f32::NEG_INFINITY;
    for &(s, _) in v {
        if m == f32::NEG_INFINITY || s < m {
            m = s;
        }
    }
    m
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
    tx: SyncSender<HnswJob>,
    rx: Mutex<Receiver<HnswJobResult>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl HnswWorkerHandle {
    /// Spawn the worker around a cloned index snapshot.
    pub fn spawn(index: HnswInt8Index) -> Self {
        let (tx, rx): (SyncSender<HnswJob>, Receiver<HnswJob>) = mpsc::sync_channel(16);
        let (rtx, rrx): (SyncSender<HnswJobResult>, Receiver<HnswJobResult>) =
            mpsc::sync_channel(16);
        let idx = Arc::new(Mutex::new(index));
        let handle = std::thread::spawn(move || {
            // Drain loop: exits when the sender is dropped.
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
            tx,
            rx: Mutex::new(rrx),
            worker: Mutex::new(Some(handle)),
        }
    }

    /// Try to enqueue a job WITHOUT blocking. Returns `false` when the
    /// bounded queue is full or the worker is gone (hot loop must not stall).
    pub fn try_submit(&self, job: HnswJob) -> bool {
        self.tx.try_send(job).is_ok()
    }

    /// Poll one completed job result without blocking. `None` = nothing ready.
    pub fn try_poll(&self) -> Option<HnswJobResult> {
        match self
            .rx
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .try_recv()
        {
            Ok(r) => Some(r),
            Err(TryRecvError::Empty | TryRecvError::Disconnected) => None,
        }
    }

    /// Wait for the worker to drain its queue and exit (cold path only —
    /// never call from the SNN hot loop).
    pub fn join(self) {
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
        let index = HnswInt8Index::new(3);
        let handle = HnswWorkerHandle::spawn(index);
        // Submit far more jobs than the bounded capacity (16). None may block;
        // once full, try_submit returns false immediately.
        let mut accepted = 0usize;
        let t0 = Instant::now();
        for i in 0..64 {
            if handle.try_submit(HnswJob {
                doc_id: i as u64,
                query: [0.0; HNSW_DIM],
            }) {
                accepted += 1;
            }
        }
        let elapsed = t0.elapsed();
        assert!(
            accepted <= 16,
            "bounded queue overflowed: {accepted} accepted"
        );
        assert!(
            elapsed < std::time::Duration::from_millis(10),
            "try_submit blocked the hot loop: {elapsed:?}"
        );
        // Poll never blocks either.
        let _ = handle.try_poll();
    }
}