//! Zero-heap 2048-bit n-gram FlyHash SDR encoder + 64-neuron Top-K bridge.
//!
//! Text labels (window titles, room utterances) are hashed into sparse
//! distributed representations so that lexically similar inputs activate
//! overlapping SNN sensory populations. All buffers live on the stack.

pub const SDR_BITS: usize = 2048;
pub const SDR_WORDS: usize = SDR_BITS / 64;
pub const DEFAULT_SDR_ACTIVE_BITS: usize = 64;
pub const MIN_SDR_ACTIVE_BITS: usize = 41;
pub const MAX_SDR_ACTIVE_BITS: usize = 102;
pub const TOP_K_SPIKES: usize = 8;
const HASHES_PER_NGRAM: u64 = 8;
const N_BLOCKS: usize = 64;

/// 2048-bit sparse distributed representation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sdr2048 {
    pub words: [u64; SDR_WORDS],
}

impl Default for Sdr2048 {
    fn default() -> Self {
        Sdr2048 { words: [0; SDR_WORDS] }
    }
}

impl Sdr2048 {
    #[inline]
    pub fn popcount(&self) -> u32 {
        self.words.iter().map(|w| w.count_ones()).sum()
    }

    #[inline]
    pub fn overlap(&self, other: &Self) -> u32 {
        self.words
            .iter()
            .zip(other.words.iter())
            .map(|(a, b)| (a & b).count_ones())
            .sum()
    }

    #[inline]
    pub fn jaccard(&self, other: &Self) -> f32 {
        let union: u32 = self
            .words
            .iter()
            .zip(other.words.iter())
            .map(|(a, b)| (a | b).count_ones())
            .sum();
        if union == 0 {
            0.0
        } else {
            self.overlap(other) as f32 / union as f32
        }
    }

    #[inline]
    fn set(&mut self, bit: usize) {
        self.words[bit >> 6] |= 1u64 << (bit & 63);
    }
}

#[inline]
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn splitmix64(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// FlyHash-style population encoder (random expansion + WTA sparsification).
#[derive(Clone, Copy, Debug)]
pub struct PopulationEncoder {
    active_bits: usize,
}

impl Default for PopulationEncoder {
    fn default() -> Self {
        Self::new(DEFAULT_SDR_ACTIVE_BITS)
    }
}

impl PopulationEncoder {
    pub fn new(active_bits: usize) -> Self {
        PopulationEncoder {
            active_bits: active_bits.clamp(MIN_SDR_ACTIVE_BITS, MAX_SDR_ACTIVE_BITS),
        }
    }

    #[inline]
    pub fn active_bits(&self) -> usize {
        self.active_bits
    }

    /// Encode `input` (ASCII-lowercased byte 3-grams; 1-grams if shorter)
    /// into a WTA-sparsified 2048-bit SDR. Zero heap.
    pub fn encode_ngram_flyhash(&self, input: &str) -> Sdr2048 {
        let bytes = input.as_bytes();
        let mut acc = [0i32; SDR_BITS];
        let n = if bytes.len() < 3 { 1 } else { 3 };
        if !bytes.is_empty() {
            let mut gram = [0u8; 3];
            for start in 0..=(bytes.len() - n) {
                for k in 0..n {
                    gram[k] = bytes[start + k].to_ascii_lowercase();
                }
                let base = fnv1a(&gram[..n]);
                for j in 0..HASHES_PER_NGRAM {
                    let h = splitmix64(base ^ j.wrapping_mul(0xa076_1d64_78bd_642f));
                    acc[(h as usize) & (SDR_BITS - 1)] += 1;
                }
            }
        }

        // WTA: pick top `active_bits` (ties -> lower index). Zero-score bits are
        // still eligible so popcount is always exactly `active_bits`.
        let mut sdr = Sdr2048::default();
        let mut taken = [0u64; SDR_WORDS];
        for _ in 0..self.active_bits {
            let mut best = usize::MAX;
            let mut best_v = i32::MIN;
            for (i, &v) in acc.iter().enumerate() {
                if taken[i >> 6] & (1u64 << (i & 63)) != 0 {
                    continue;
                }
                if v > best_v {
                    best_v = v;
                    best = i;
                }
            }
            taken[best >> 6] |= 1u64 << (best & 63);
            sdr.set(best);
        }
        sdr
    }

    /// Project the SDR onto 64 neurons (32-bit blocks) and return Top-8 block
    /// indices by popcount (ties -> lower index). Zero heap.
    pub fn project_to_snn_top_k(sdr: &Sdr2048) -> [u32; TOP_K_SPIKES] {
        let mut counts = [0u32; N_BLOCKS];
        for (w, &word) in sdr.words.iter().enumerate() {
            counts[2 * w] = (word as u32).count_ones();
            counts[2 * w + 1] = ((word >> 32) as u32).count_ones();
        }
        let mut out = [0u32; TOP_K_SPIKES];
        let mut used = 0u64;
        for slot in out.iter_mut() {
            let mut best = 0usize;
            let mut best_v = -1i64;
            for (i, &c) in counts.iter().enumerate() {
                if used & (1u64 << i) == 0 && c as i64 > best_v {
                    best_v = c as i64;
                    best = i;
                }
            }
            used |= 1u64 << best;
            *slot = best as u32;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn determinism_popcount_and_clamp() {
        let e = PopulationEncoder::new(DEFAULT_SDR_ACTIVE_BITS);
        let a = e.encode_ngram_flyhash("vscode:kartol-daemon.rs");
        let b = e.encode_ngram_flyhash("vscode:kartol-daemon.rs");
        assert_eq!(a, b);
        assert_eq!(a.popcount(), 64);
        assert_eq!(e.encode_ngram_flyhash("ab").popcount(), 64);
        assert_eq!(e.encode_ngram_flyhash("").popcount(), 64);
        assert_eq!(PopulationEncoder::new(1).active_bits(), 41);
        assert_eq!(PopulationEncoder::new(10_000).active_bits(), 102);
        assert_eq!(PopulationEncoder::new(1).encode_ngram_flyhash("x").popcount(), 41);
    }

    #[test]
    fn similarity_preservation() {
        let e = PopulationEncoder::default();
        let a = e.encode_ngram_flyhash("vscode:kartol-daemon.rs");
        let b = e.encode_ngram_flyhash("vscode:llm_organ.rs");
        let c = e.encode_ngram_flyhash("firefox:youtube.com");
        assert!(a.overlap(&b) > a.overlap(&c), "{} vs {}", a.overlap(&b), a.overlap(&c));
        assert!(a.jaccard(&b) > a.jaccard(&c));
    }

    #[test]
    fn top_k_block_separability() {
        let e = PopulationEncoder::default();
        let shared = |x: &str, y: &str| {
            let tx = PopulationEncoder::project_to_snn_top_k(&e.encode_ngram_flyhash(x));
            let ty = PopulationEncoder::project_to_snn_top_k(&e.encode_ngram_flyhash(y));
            tx.iter().filter(|n| ty.contains(n)).count()
        };
        let top = PopulationEncoder::project_to_snn_top_k(&e.encode_ngram_flyhash("abc"));
        assert!(top.iter().all(|&n| n < 64));
        let similar = shared("vscode:kartol-daemon.rs", "vscode:kartol-daemon.rs ~ edited")
            + shared("firefox:youtube.com", "firefox:youtube.com/watch");
        let unrelated = shared("vscode:kartol-daemon.rs", "firefox:youtube.com/watch")
            + shared("firefox:youtube.com", "vscode:kartol-daemon.rs ~ edited");
        assert!(similar > unrelated, "similar={similar} unrelated={unrelated}");
    }
}
