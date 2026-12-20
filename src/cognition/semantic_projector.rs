//! Zero-heap deterministic FlyHash-style Locality-Sensitive Projection of
//! dense 384D multilingual embeddings into the existing [`Sdr2048`] sparse
//! distributed representation.
//!
//! Each of the `SDR_BITS = 2048` output units sums `FAN_IN = 16` deterministic
//! `(input_idx, sign)` taps generated on-the-fly from a splitmix64 hash of
//! `(seed, bit_idx, tap)` — zero memory overhead, zero heap. Cosine-similar
//! embeddings therefore activate overlapping SDR bit populations, giving the
//! SNN sensory populations a cross-lingual semantic input channel that is
//! fully independent of [`PopulationEncoder`]'s character n-gram behavior.

use super::population_encoder::{
    PopulationEncoder, Sdr2048, DEFAULT_SDR_ACTIVE_BITS, MAX_SDR_ACTIVE_BITS, MIN_SDR_ACTIVE_BITS,
    SDR_BITS, SDR_WORDS, TOP_K_SPIKES,
};

/// Dimensionality of the multilingual sentence embeddings (e.g. paraphrase
/// multilingual MiniLM-class models exported by the knowledge pipeline).
pub const EMBEDDING_DIM: usize = 384;

/// Sparse signed random projection fan-in: each output bit sums this many
/// deterministic `(input_idx, sign)` taps.
const FAN_IN: usize = 16;

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Deterministic tap `(input_idx, sign)` for output bit `bit` and tap slot
/// `tap`, derived purely from `(seed, bit, tap)` — no stored projection
/// matrix, zero heap.
#[inline]
fn tap(seed: u64, bit: usize, tap: usize) -> (usize, f32) {
    let h = splitmix64(
        seed ^ (bit as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (tap as u64).wrapping_mul(0xa076_1d64_78bd_642f),
    );
    let idx = ((h >> 32) as usize) % EMBEDDING_DIM;
    let sign = if h & 1 != 0 { 1.0 } else { -1.0 };
    (idx, sign)
}

/// FlyHash-style locality-sensitive projection of dense 384D embeddings into
/// a WTA-sparsified 2048-bit SDR. Copy-only; every buffer lives on the stack.
#[derive(Clone, Copy, Debug)]
pub struct SemanticProjector {
    seed: u64,
    active_bits: usize,
}

impl Default for SemanticProjector {
    fn default() -> Self {
        Self::default_projector()
    }
}

impl SemanticProjector {
    pub fn new(seed: u64, active_bits: usize) -> Self {
        SemanticProjector {
            seed,
            active_bits: active_bits.clamp(MIN_SDR_ACTIVE_BITS, MAX_SDR_ACTIVE_BITS),
        }
    }

    /// Canonical projector used across the cognitive core.
    pub fn default_projector() -> Self {
        Self::new(0x4B41_5254_4F4C_3902, DEFAULT_SDR_ACTIVE_BITS)
    }

    #[inline]
    pub fn active_bits(&self) -> usize {
        self.active_bits
    }

    /// Project a dense 384D embedding into an `Sdr2048`. Stack-only: one
    /// 8 KiB score array plus the WTA taken-mask. Zero-score bits remain
    /// eligible so `popcount()` is always exactly `active_bits`.
    pub fn project_384(&self, emb: &[f32; EMBEDDING_DIM]) -> Sdr2048 {
        // Sparse signed random projection: scores[b] = sum_t sign * emb[idx].
        let mut scores = [0f32; SDR_BITS];
        for (b, row) in scores.iter_mut().enumerate() {
            let mut acc = 0f32;
            for t in 0..FAN_IN {
                let (idx, sign) = tap(self.seed, b, t);
                acc += sign * emb[idx];
            }
            *row = acc;
        }

        // WTA: pick top `active_bits` (ties -> lower index). Stack-only sorted
        // top-k with binary-search insertion; zero heap.
        let mut sdr = Sdr2048::default();
        let k = self.active_bits;
        let mut top = [f32::MIN; MAX_SDR_ACTIVE_BITS];
        let mut top_idx = [0usize; MAX_SDR_ACTIVE_BITS];
        let mut count = 0usize;
        for (i, &v) in scores.iter().enumerate() {
            if count == k && v <= top[k - 1] {
                continue;
            }
            if count < k {
                // fill phase: append in sorted position within [0, count)
                let mut lo = count;
                while lo > 0 && top[lo - 1] < v {
                    lo -= 1;
                }
                for j in (lo + 1..=count).rev() {
                    top[j] = top[j - 1];
                    top_idx[j] = top_idx[j - 1];
                }
                top[lo] = v;
                top_idx[lo] = i;
                count += 1;
            } else {
                // binary search first position with top[pos] < v (descending
                // array: v belongs just after the block of entries >= v).
                let mut lo = 0usize;
                let mut hi = k;
                while lo < hi {
                    let mid = (lo + hi) / 2;
                    if top[mid] < v {
                        hi = mid;
                    } else {
                        lo = mid + 1;
                    }
                }
                // v > top[k-1] here, so lo <= k-1 and the entry at k-1 (the
                // current minimum) is the one evicted by the shift below.
                sdr.words[top_idx[k - 1] >> 6] &= !(1u64 << (top_idx[k - 1] & 63));
                for j in (lo + 1..k).rev() {
                    top[j] = top[j - 1];
                    top_idx[j] = top_idx[j - 1];
                }
                top[lo] = v;
                top_idx[lo] = i;
            }
            sdr.words[i >> 6] |= 1u64 << (i & 63);
        }
        sdr
    }

    /// Project any embedding slice: delegates when `emb.len() == EMBEDDING_DIM`;
    /// otherwise wraps/pads safely into a stack buffer (shorter slices wrap
    /// modulo their length; empty input yields the default zero-score bits).
    pub fn project_slice(&self, emb: &[f32]) -> Sdr2048 {
        let mut buf = [0f32; EMBEDDING_DIM];
        if emb.is_empty() {
            return self.project_384(&buf);
        }
        if emb.len() == EMBEDDING_DIM {
            buf.copy_from_slice(emb);
        } else {
            for (i, slot) in buf.iter_mut().enumerate() {
                *slot = emb[i % emb.len()];
            }
        }
        self.project_384(&buf)
    }

    /// Project straight onto the 64-neuron SNN bridge: Top-8 32-bit block
    /// indices by popcount (ties -> lower index). Zero heap.
    pub fn project_to_snn_top_k(&self, emb: &[f32; EMBEDDING_DIM]) -> [u32; TOP_K_SPIKES] {
        PopulationEncoder::project_to_snn_top_k(&self.project_384(emb))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    /// Deterministic pseudo-random unit-ish vector from a seed (no heap).
    fn pseudo_vector(seed: u64) -> [f32; EMBEDDING_DIM] {
        let mut v = [0f32; EMBEDDING_DIM];
        for (i, slot) in v.iter_mut().enumerate() {
            let h = splitmix64(seed ^ (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            *slot = ((h >> 11) as f32 / ((1u64 << 52) as f32)) - 1.0; // [-1, 1)
        }
        v
    }

    /// Small-magnitude noise for the cross-lingual "translation" vector.
    fn small_noise(seed: u64) -> [f32; EMBEDDING_DIM] {
        let mut v = [0f32; EMBEDDING_DIM];
        for (i, slot) in v.iter_mut().enumerate() {
            let h = splitmix64(seed ^ (i as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9));
            *slot = (((h >> 11) as f32 / ((1u64 << 52) as f32)) - 1.0) * 0.05;
        }
        v
    }

    #[test]
    fn similar_embeddings_yield_high_sdr_overlap_and_orthogonal_yield_low() {
        let p = SemanticProjector::default_projector();
        let v_en = pseudo_vector(0x1111_2222_3333_4444);

        // Cross-lingual analogue: same semantics + small translation noise.
        let noise = small_noise(0x5555_6666_7777_8888);
        let v_tr: [f32; EMBEDDING_DIM] = {
            let mut out = [0f32; EMBEDDING_DIM];
            for i in 0..EMBEDDING_DIM {
                out[i] = v_en[i] + noise[i];
            }
            out
        };

        // Unrelated embedding (different content seed).
        let v_other = pseudo_vector(0x9999_8888_7777_6666);

        let s_en = p.project_384(&v_en);
        let s_tr = p.project_384(&v_tr);
        let s_other = p.project_384(&v_other);

        let j_similar = s_en.jaccard(&s_tr);
        let j_orth = s_en.jaccard(&s_other);
        assert!(
            j_similar > 0.45,
            "similar embeddings must overlap heavily, jaccard={j_similar}"
        );
        assert!(
            j_orth < 0.10,
            "unrelated embeddings must barely overlap, jaccard={j_orth}"
        );
        assert_eq!(s_en.popcount(), DEFAULT_SDR_ACTIVE_BITS as u32);
        assert_eq!(s_tr.popcount(), DEFAULT_SDR_ACTIVE_BITS as u32);
        assert_eq!(s_other.popcount(), DEFAULT_SDR_ACTIVE_BITS as u32);

        // Opposite embeddings activate disjoint bit populations.
        let v_neg: [f32; EMBEDDING_DIM] = {
            let mut out = [0f32; EMBEDDING_DIM];
            for i in 0..EMBEDDING_DIM {
                out[i] = -v_en[i];
            }
            out
        };
        let s_neg = p.project_384(&v_neg);
        assert!(
            s_en.jaccard(&s_neg) < 0.10,
            "opposite embeddings must not overlap"
        );

        // Slice path agrees with the array path exactly.
        assert_eq!(p.project_slice(&v_en), s_en);
    }

    #[test]
    fn projection_is_deterministic_and_fast() {
        let p = SemanticProjector::default_projector();
        let v = pseudo_vector(0x0f1e_2d3c_4b5a_6978);

        // Exact bit equality across identical inputs.
        let a = p.project_384(&v);
        let b = p.project_384(&pseudo_vector(0x0f1e_2d3c_4b5a_6978));
        assert_eq!(a, b);

        // 1000 projections complete with p99 < 1_000 us.
        let mut durations = [0u128; 1000];
        for d in durations.iter_mut() {
            let t0 = Instant::now();
            let s = p.project_384(&v);
            *d = t0.elapsed().as_micros();
            assert_eq!(s.popcount(), DEFAULT_SDR_ACTIVE_BITS as u32);
        }
        durations.sort_unstable();
        let p99 = durations[989];
        assert!(p99 < 1_000, "p99 projection latency {p99} us exceeds 1_000 us");

        // SNN bridge path returns Top-8 in-range block indices.
        let topk = p.project_to_snn_top_k(&v);
        assert_eq!(topk.len(), TOP_K_SPIKES);
        for &blk in topk.iter() {
            assert!((blk as usize) < SDR_BITS / 32);
        }
    }
}