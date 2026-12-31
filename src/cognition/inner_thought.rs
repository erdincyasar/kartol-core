//! Phase 1 (ADR v2) — Structured Inner Thought Reservoir & Causal Broadcast Guard.
//!
//! Strictly separates:
//! - **Hot-path (zero-heap, `Copy`, fixed-size):** [`ThoughtReservoir`] (`64` slots),
//!   [`ActiveBroadcastRing`] (`32` slots), and [`EventIdempotencyRing`] (`64` slots),
//!   tracking five strictly distinct causal IDs:
//!   `EventId` ≠ `ThoughtId` ≠ `SummonId` ≠ `GenerationId` ≠ `BroadcastId`.
//!   Zero heap allocation, `< 0.2 µs` in release.
//! - **Cold-path (outreach gate & sidecar persistence only — never called inside SNN hot-loop):**
//!   [`ClaimFingerprint`] (pure-Rust **384D signed feature-hash vector** over Turkish
//!   5-char stemmed unigrams + bigrams + 64-bit lead SimHash + `O(32)` lead stem overlap)
//!   and [`ExpressedClaimArchive`] (topic/claim indexed, bounded retrieval
//!   `O(1) + O(<=16) + O(<=32)` — never scans the full archive), persisted via a
//!   versioned, corrupt-tolerant, POSIX-atomic `KIT1` sidecar (`flock` + PID/nonce
//!   `.tmp` + per-line FNV-1a checksum + `sync_all` + `rename` + parent dir `fsync`).
//!
//! ## Honest Similarity Scope & Limitations
//! [`ClaimFingerprint`] uses **deterministic 384D signed feature hashing** (NOT a neural
//! `SemanticProjector` dense sentence embedding). It requires 0 extra crates and 0 MB VRAM
//! and handles Turkish agglutinative morphology well, but pure synonym paraphrases sharing
//! zero lexical stems cannot be detected by feature hashing alone.
//!
//! ## Architectural Invariants (ADR v2)
//! - `topic_hash` != `thought_id`/`claim_hash` != `evidence_hash` != `revision_id`.
//! - Same topic with a genuinely different claim is NEVER suppressed.
//! - Changing `evidence_hash` alone without a meaningful revision (new claim,
//!   contradiction/refutation, or `|Δconfidence| >= MEANINGFUL_CONFIDENCE_DELTA`)
//!   does NOT increment `revision_id` and does NOT re-broadcast an already
//!   expressed thought.
//! - Archive insertion happens ONLY after verified delivery (`broadcast_delivered == true`).

use std::collections::{HashMap, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, Write};
use std::os::unix::io::AsRawFd;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

/// Sidecar magic + format version for `ExpressedClaimArchive` persistence.
pub const INNER_THOUGHT_SIDECAR_MAGIC: &str = "KIT1";
pub const INNER_THOUGHT_SIDECAR_VERSION: u32 = 1;
static SIDECAR_TMP_NONCE: AtomicU64 = AtomicU64::new(1);

/// Fixed capacity of the zero-heap covert/active thought reservoir.
pub const THOUGHT_RESERVOIR_CAPACITY: usize = 64;
/// Fixed capacity of the zero-heap hot-path broadcast ring.
pub const ACTIVE_BROADCAST_CAPACITY: usize = 32;
/// Fixed capacity of the zero-heap event/summon idempotency ring.
pub const IDEMPOTENCY_RING_CAPACITY: usize = 64;

/// Dimensionality of the cold-path pure-Rust signed feature-hash claim vector
/// (NOT a neural `SemanticProjector` dense sentence embedding).
pub const CLAIM_VEC_DIM: usize = 384;
/// Lead-claim window in UTF-8 characters (captures the core thesis of an utterance).
pub const LEAD_CLAIM_MAX_CHARS: usize = 260;
/// Maximum unique lead stem hashes stored in a fixed stack array for O(32) overlap.
pub const MAX_LEAD_STEMS: usize = 32;

/// Minimum `|Δconfidence|` required to qualify as a meaningful revision.
pub const MEANINGFUL_CONFIDENCE_DELTA: f32 = 0.15;

/// Empirically calibrated hybrid similarity threshold on real `insights.jsonl`
/// (chronological 30-utterance benchmark: 0.0% FP, 83.3% recall vs 0.0% baseline).
pub const DEFAULT_CLAIM_SIMILARITY_THRESHOLD: f32 = 0.40;
/// Strong SimHash Hamming shortcut on the lead claim (near-verbatim duplicate).
pub const STRONG_SIMHASH_HAMMING_MAX: u32 = 10;

/// Bounded archive constants — guarantees `ExpressedClaimArchive` never grows
/// unboundedly and never performs a full archive scan.
pub const MAX_ARCHIVE_ENTRIES: usize = 2048;
pub const MAX_ARCHIVE_PER_TOPIC: usize = 16;
pub const MAX_ARCHIVE_RECENCY_BAND: usize = 32;

// ---------------------------------------------------------------------------
// Deterministic pure-Rust hashing primitives (zero external crates)
// ---------------------------------------------------------------------------

#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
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

// ---------------------------------------------------------------------------
// Hot-path zero-heap data structures (`Copy`, fixed-size)
// ---------------------------------------------------------------------------

/// Lifecycle status of a structured inner thought.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThoughtStatus {
    Empty = 0,
    Covert = 1,
    Candidate = 2,
    Expressed = 3,
    Revised = 4,
    Contradicted = 5,
    Archived = 6,
}

impl Default for ThoughtStatus {
    fn default() -> Self {
        Self::Empty
    }
}

impl ThoughtStatus {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "EMPTY",
            Self::Covert => "COVERT",
            Self::Candidate => "CANDIDATE",
            Self::Expressed => "EXPRESSED",
            Self::Revised => "REVISED",
            Self::Contradicted => "CONTRADICTED",
            Self::Archived => "ARCHIVED",
        }
    }
}

/// Zero-heap structured inner thought record.
#[derive(Clone, Copy, Debug)]
pub struct ThoughtRecord {
    pub thought_id: u64,
    pub origin_event_id: u64,
    /// Topic grouping key ONLY — never suppresses a distinct claim on the same topic.
    pub topic_hash: u64,
    /// Claim/proposition fingerprint — core identity of the thought's assertion.
    pub claim_hash: u64,
    /// Supporting evidence digest — changing this alone does NOT force re-speech.
    pub evidence_hash: u64,
    /// Meaningful revision counter — increments only on claim shift, contradiction,
    /// or calibrated confidence/verdict shift (`|Δconfidence| >= 0.15`).
    pub revision_id: u32,
    pub status: ThoughtStatus,
    pub created_us: u64,
    pub updated_us: u64,
    pub last_expressed_us: u64,
    pub last_broadcast_id: u64,
    pub salience: f32,
    pub novelty: f32,
    pub urgency: f32,
    pub confidence: f32,
    pub contradicts_id: u64,
    pub parent_id: u64,
}

impl Default for ThoughtRecord {
    fn default() -> Self {
        Self {
            thought_id: 0,
            origin_event_id: 0,
            topic_hash: 0,
            claim_hash: 0,
            evidence_hash: 0,
            revision_id: 0,
            status: ThoughtStatus::Empty,
            created_us: 0,
            updated_us: 0,
            last_expressed_us: 0,
            last_broadcast_id: 0,
            salience: 0.0,
            novelty: 0.0,
            urgency: 0.0,
            confidence: 0.0,
            contradicts_id: 0,
            parent_id: 0,
        }
    }
}

/// Result of upserting an observation/thought into [`ThoughtReservoir`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThoughtUpsertResult {
    pub thought_id: u64,
    pub revision_id: u32,
    pub status: ThoughtStatus,
    pub is_new: bool,
    pub meaningfully_revised: bool,
}

/// Zero-heap fixed-size reservoir of active/covert inner thoughts (`64` slots).
#[derive(Clone, Copy, Debug)]
pub struct ThoughtReservoir {
    slots: [ThoughtRecord; THOUGHT_RESERVOIR_CAPACITY],
    next_thought_id: u64,
    active_count: usize,
}

impl Default for ThoughtReservoir {
    fn default() -> Self {
        Self::new()
    }
}

impl ThoughtReservoir {
    pub fn new() -> Self {
        Self {
            slots: [ThoughtRecord::default(); THOUGHT_RESERVOIR_CAPACITY],
            next_thought_id: 1,
            active_count: 0,
        }
    }

    #[inline]
    pub fn active_count(&self) -> usize {
        self.active_count
    }

    #[inline]
    pub fn next_thought_id(&self) -> u64 {
        self.next_thought_id
    }

    #[inline]
    pub fn set_next_thought_id_at_least(&mut self, min_id: u64) {
        if min_id > self.next_thought_id {
            self.next_thought_id = min_id;
        }
    }

    /// Look up a thought by `thought_id` (`O(64)` zero-heap).
    #[inline]
    pub fn get(&self, thought_id: u64) -> Option<&ThoughtRecord> {
        if thought_id == 0 {
            return None;
        }
        self.slots
            .iter()
            .find(|r| r.status != ThoughtStatus::Empty && r.thought_id == thought_id)
    }

    /// Look up a thought by exact `claim_hash` (`O(64)` zero-heap).
    #[inline]
    pub fn find_by_claim_hash(&self, claim_hash: u64) -> Option<&ThoughtRecord> {
        if claim_hash == 0 {
            return None;
        }
        self.slots
            .iter()
            .find(|r| r.status != ThoughtStatus::Empty && r.claim_hash == claim_hash)
    }

    /// Insert a new thought or update an existing thought with the same `claim_hash`
    /// (or explicit `existing_thought_id`).
    ///
    /// Crucial ADR v2 invariant:
    /// - Updating `evidence_hash` alone without a claim shift, contradiction, or
    ///   `|Δconfidence| >= MEANINGFUL_CONFIDENCE_DELTA` does **NOT** increment
    ///   `revision_id` and leaves an `Expressed` thought as `Expressed`.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_thought(
        &mut self,
        now_us: u64,
        origin_event_id: u64,
        topic_hash: u64,
        claim_hash: u64,
        evidence_hash: u64,
        salience: f32,
        novelty: f32,
        urgency: f32,
        confidence: f32,
        contradicts_id: u64,
        parent_id: u64,
        existing_thought_id: Option<u64>,
    ) -> ThoughtUpsertResult {
        // 1. Check if matching existing thought exists (by explicit ID or exact claim_hash).
        let match_idx = if let Some(tid) = existing_thought_id {
            self.slots
                .iter()
                .position(|r| r.status != ThoughtStatus::Empty && r.thought_id == tid)
        } else {
            self.slots
                .iter()
                .position(|r| r.status != ThoughtStatus::Empty && r.claim_hash == claim_hash)
        };

        if let Some(idx) = match_idx {
            let rec = &mut self.slots[idx];
            let claim_changed = rec.claim_hash != claim_hash;
            let conf_shifted = (rec.confidence - confidence).abs() >= MEANINGFUL_CONFIDENCE_DELTA;
            let newly_contradicted = contradicts_id != 0 && rec.contradicts_id != contradicts_id;
            let meaningful = claim_changed || conf_shifted || newly_contradicted;

            rec.evidence_hash = evidence_hash;
            rec.updated_us = now_us;
            rec.salience = rec.salience.max(salience);
            rec.novelty = novelty;
            rec.urgency = rec.urgency.max(urgency);
            if topic_hash != 0 {
                rec.topic_hash = topic_hash;
            }
            if meaningful {
                rec.claim_hash = claim_hash;
                rec.confidence = confidence;
                rec.revision_id = rec.revision_id.saturating_add(1);
                if newly_contradicted {
                    rec.contradicts_id = contradicts_id;
                    rec.status = ThoughtStatus::Contradicted;
                } else {
                    rec.status = ThoughtStatus::Revised;
                }
            }
            return ThoughtUpsertResult {
                thought_id: rec.thought_id,
                revision_id: rec.revision_id,
                status: rec.status,
                is_new: false,
                meaningfully_revised: meaningful,
            };
        }

        // 2. Allocate a free slot, or evict the stalest/lowest-salience slot.
        let slot_idx = if let Some(empty) = self
            .slots
            .iter()
            .position(|r| r.status == ThoughtStatus::Empty)
        {
            self.active_count = self.active_count.saturating_add(1);
            empty
        } else {
            // Prefer evicting Archived or Expressed thoughts with lowest salience / oldest update.
            let mut best_idx = 0usize;
            let mut best_score = f32::INFINITY;
            for (i, r) in self.slots.iter().enumerate() {
                let status_bias = match r.status {
                    ThoughtStatus::Archived => -2.0,
                    ThoughtStatus::Expressed => -1.0,
                    _ => 0.0,
                };
                let age_penalty = ((now_us.saturating_sub(r.updated_us)) as f32 / 60_000_000.0)
                    .min(5.0)
                    * 0.1;
                let score = r.salience + status_bias - age_penalty;
                if score < best_score {
                    best_score = score;
                    best_idx = i;
                }
            }
            best_idx
        };

        let tid = self.next_thought_id;
        self.next_thought_id = self.next_thought_id.saturating_add(1);
        let status = if contradicts_id != 0 {
            ThoughtStatus::Contradicted
        } else {
            ThoughtStatus::Candidate
        };
        self.slots[slot_idx] = ThoughtRecord {
            thought_id: tid,
            origin_event_id,
            topic_hash,
            claim_hash,
            evidence_hash,
            revision_id: 1,
            status,
            created_us: now_us,
            updated_us: now_us,
            last_expressed_us: 0,
            last_broadcast_id: 0,
            salience,
            novelty,
            urgency,
            confidence,
            contradicts_id,
            parent_id,
        };
        ThoughtUpsertResult {
            thought_id: tid,
            revision_id: 1,
            status,
            is_new: true,
            meaningfully_revised: true,
        }
    }

    /// Mark a thought as `Expressed` after it actually reached the room/TTS.
    pub fn mark_expressed(&mut self, thought_id: u64, broadcast_id: u64, now_us: u64) -> bool {
        if let Some(rec) = self
            .slots
            .iter_mut()
            .find(|r| r.status != ThoughtStatus::Empty && r.thought_id == thought_id)
        {
            rec.status = ThoughtStatus::Expressed;
            rec.last_broadcast_id = broadcast_id;
            rec.last_expressed_us = now_us;
            rec.updated_us = now_us;
            true
        } else {
            false
        }
    }

    /// Explicitly transition a thought's lifecycle status (e.g. `Covert` when held
    /// silently, or `Candidate` when promoted for social evaluation). Zero-heap `O(64)`.
    pub fn set_status(&mut self, thought_id: u64, status: ThoughtStatus, now_us: u64) -> bool {
        if let Some(rec) = self
            .slots
            .iter_mut()
            .find(|r| r.status != ThoughtStatus::Empty && r.thought_id == thought_id)
        {
            rec.status = status;
            rec.updated_us = now_us;
            true
        } else {
            false
        }
    }

    /// Exponentially decay salience of active thoughts and archive stale expressed ones.
    /// Zero-heap `O(64)`.
    pub fn decay_and_archive(&mut self, decay_factor: f32, archive_salience_floor: f32) {
        let factor = decay_factor.clamp(0.0, 1.0);
        for rec in &mut self.slots {
            if rec.status == ThoughtStatus::Empty {
                continue;
            }
            rec.salience *= factor;
            if rec.status == ThoughtStatus::Expressed && rec.salience < archive_salience_floor {
                rec.status = ThoughtStatus::Archived;
            }
        }
    }
}

/// Zero-heap hot-path record of a broadcast utterance.
#[derive(Clone, Copy, Debug, Default)]
pub struct BroadcastSlot {
    pub valid: bool,
    pub event_id: u64,
    pub thought_id: u64,
    pub topic_hash: u64,
    pub claim_hash: u64,
    pub revision_id: u32,
    pub summon_id: u64,
    pub generation_id: u64,
    pub broadcast_id: u64,
    pub expressed_us: u64,
}

/// Zero-heap 32-slot hot-path causal broadcast ring.
#[derive(Clone, Copy, Debug)]
pub struct ActiveBroadcastRing {
    slots: [BroadcastSlot; ACTIVE_BROADCAST_CAPACITY],
    cursor: usize,
    len: usize,
    next_broadcast_id: u64,
}

impl Default for ActiveBroadcastRing {
    fn default() -> Self {
        Self::new()
    }
}

impl ActiveBroadcastRing {
    pub fn new() -> Self {
        Self {
            slots: [BroadcastSlot::default(); ACTIVE_BROADCAST_CAPACITY],
            cursor: 0,
            len: 0,
            next_broadcast_id: 1,
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn next_broadcast_id(&self) -> u64 {
        self.next_broadcast_id
    }

    #[inline]
    pub fn set_next_broadcast_id_at_least(&mut self, min_id: u64) {
        if min_id > self.next_broadcast_id {
            self.next_broadcast_id = min_id;
        }
    }

    /// Restore a previously persisted broadcast slot on startup without
    /// allocating a fresh BroadcastId.
    #[allow(clippy::too_many_arguments)]
    pub fn restore_slot(
        &mut self,
        event_id: u64,
        thought_id: u64,
        topic_hash: u64,
        claim_hash: u64,
        revision_id: u32,
        broadcast_id: u64,
        expressed_us: u64,
    ) {
        self.slots[self.cursor] = BroadcastSlot {
            valid: true,
            event_id,
            thought_id,
            topic_hash,
            claim_hash,
            revision_id,
            summon_id: 0,
            generation_id: 0,
            broadcast_id,
            expressed_us,
        };
        self.cursor = (self.cursor + 1) % ACTIVE_BROADCAST_CAPACITY;
        if self.len < ACTIVE_BROADCAST_CAPACITY {
            self.len += 1;
        }
        if broadcast_id >= self.next_broadcast_id {
            self.next_broadcast_id = broadcast_id.saturating_add(1);
        }
    }

    /// Check if `(summon_id, generation_id)` was already broadcast (`O(32)` zero-heap).
    #[inline]
    pub fn has_summon_generation(&self, summon_id: u64, generation_id: u64) -> bool {
        if summon_id == 0 {
            return false;
        }
        self.slots
            .iter()
            .any(|s| s.valid && s.summon_id == summon_id && s.generation_id == generation_id)
    }

    /// Hot-path `O(32)` check: returns the matching `BroadcastSlot` if the same
    /// `thought_id` (at `<= revision_id`), exact `claim_hash` (at `<= revision_id`),
    /// or near-verbatim SimHash (`hamming <= STRONG_SIMHASH_HAMMING_MAX`, at `<= revision_id`)
    /// was already broadcast.
    #[inline]
    pub fn find_hot_duplicate(
        &self,
        thought_id: u64,
        claim_hash: u64,
        revision_id: u32,
    ) -> Option<BroadcastSlot> {
        for s in &self.slots {
            if !s.valid {
                continue;
            }
            if revision_id <= s.revision_id {
                if thought_id != 0 && s.thought_id == thought_id {
                    return Some(*s);
                }
                if claim_hash != 0
                    && s.claim_hash != 0
                    && (s.claim_hash ^ claim_hash).count_ones() <= STRONG_SIMHASH_HAMMING_MAX
                {
                    return Some(*s);
                }
            }
        }
        None
    }

    /// Record a new broadcast and return its monotonically increasing `BroadcastId`.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        event_id: u64,
        thought_id: u64,
        topic_hash: u64,
        claim_hash: u64,
        revision_id: u32,
        summon_id: u64,
        generation_id: u64,
        now_us: u64,
    ) -> u64 {
        let bid = self.next_broadcast_id;
        self.next_broadcast_id = self.next_broadcast_id.saturating_add(1);
        self.slots[self.cursor] = BroadcastSlot {
            valid: true,
            event_id,
            thought_id,
            topic_hash,
            claim_hash,
            revision_id,
            summon_id,
            generation_id,
            broadcast_id: bid,
            expressed_us: now_us,
        };
        self.cursor = (self.cursor + 1) % ACTIVE_BROADCAST_CAPACITY;
        if self.len < ACTIVE_BROADCAST_CAPACITY {
            self.len += 1;
        }
        bid
    }
}

/// Zero-heap ring buffer for `EventId` idempotency (`O(64)`).
#[derive(Clone, Copy, Debug)]
pub struct EventIdempotencyRing {
    ids: [u64; IDEMPOTENCY_RING_CAPACITY],
    cursor: usize,
}

impl Default for EventIdempotencyRing {
    fn default() -> Self {
        Self::new()
    }
}

impl EventIdempotencyRing {
    pub fn new() -> Self {
        Self {
            ids: [0; IDEMPOTENCY_RING_CAPACITY],
            cursor: 0,
        }
    }

    /// Returns `true` if `event_id` is new (and records it), `false` if duplicate.
    #[inline]
    pub fn mark_if_new(&mut self, event_id: u64) -> bool {
        if event_id == 0 {
            return true;
        }
        if self.ids.contains(&event_id) {
            return false;
        }
        self.ids[self.cursor] = event_id;
        self.cursor = (self.cursor + 1) % IDEMPOTENCY_RING_CAPACITY;
        true
    }
}

// ---------------------------------------------------------------------------
// Cold-path semantic claim fingerprinting & indexed bounded archive
// (NEVER called in the SNN hot-loop; invoked only at the LLM outreach gate)
// ---------------------------------------------------------------------------

const TR_STOPWORDS: &[&str] = &[
    "bir", "bu", "ve", "ile", "icin", "daha", "cok", "ama", "degil", "gibi", "olan", "olarak",
    "olara", "kadar", "sonra", "once", "senin", "benim", "beni", "erdin", "gerce", "sadec",
    "ancak", "cunku", "yine", "hala", "var", "yok", "oldu", "olur", "oluyo", "sey", "ben", "sen",
    "biz", "hem", "burad", "bunun", "bunu", "boyle", "sekli", "kendi", "uzeri", "hakli", "bence",
    "simdi", "zaten", "aslin", "tamam",
];

/// Fold Turkish diacritics to ASCII and truncate to a 5-char root prefix to
/// handle Turkish agglutinative morphology without external crates.
fn normalize_turkish_stem(word: &str) -> String {
    let mut out = String::with_capacity(word.len().min(8));
    let mut char_count = 0usize;
    for ch in word.chars() {
        for lc in ch.to_lowercase() {
            let folded = match lc {
                'ç' => 'c',
                'ğ' => 'g',
                'ı' | 'î' => 'i',
                'ö' => 'o',
                'ş' => 's',
                'ü' | 'û' => 'u',
                'â' => 'a',
                '\u{0307}' => continue, // combining dot above from Turkish 'İ'.to_lowercase()
                other => other,
            };
            out.push(folded);
            char_count += 1;
            if char_count >= 5 {
                return out;
            }
        }
    }
    out
}

fn is_stopword(stem: &str) -> bool {
    TR_STOPWORDS.contains(&stem)
}

/// Cold-path tokenizer extracting Turkish-folded 5-char content stems.
fn tokenize_stems(text: &str, max_chars: Option<usize>) -> Vec<String> {
    let slice = match max_chars {
        Some(limit) => {
            let mut end = text.len();
            for (count, (byte_idx, _)) in text.char_indices().enumerate() {
                if count == limit {
                    end = byte_idx;
                    break;
                }
            }
            &text[..end]
        }
        None => text,
    };

    let mut out = Vec::new();
    let mut start: Option<usize> = None;
    for (idx, ch) in slice.char_indices() {
        if ch.is_alphanumeric() {
            if start.is_none() {
                start = Some(idx);
            }
        } else if let Some(s) = start.take() {
            let raw = &slice[s..idx];
            if raw.chars().count() >= 3 {
                let stem = normalize_turkish_stem(raw);
                if stem.len() >= 3 && !is_stopword(&stem) {
                    out.push(stem);
                }
            }
        }
    }
    if let Some(s) = start {
        let raw = &slice[s..];
        if raw.chars().count() >= 3 {
            let stem = normalize_turkish_stem(raw);
            if stem.len() >= 3 && !is_stopword(&stem) {
                out.push(stem);
            }
        }
    }
    out
}

fn compute_simhash64(stems: &[String]) -> u64 {
    if stems.is_empty() {
        return 0;
    }
    let mut acc = [0i32; 64];
    for w in stems {
        let h = splitmix64(fnv1a64(w.as_bytes()));
        for (b, slot) in acc.iter_mut().enumerate() {
            *slot += if (h >> b) & 1 != 0 { 2 } else { -2 };
        }
    }
    for pair in stems.windows(2) {
        let mut buf = String::with_capacity(pair[0].len() + pair[1].len() + 1);
        buf.push_str(&pair[0]);
        buf.push('_');
        buf.push_str(&pair[1]);
        let h = splitmix64(fnv1a64(buf.as_bytes()) ^ 0x1234_5678_9abc_def0);
        for (b, slot) in acc.iter_mut().enumerate() {
            *slot += if (h >> b) & 1 != 0 { 3 } else { -3 };
        }
    }
    let mut out = 0u64;
    for (b, &v) in acc.iter().enumerate() {
        if v >= 0 {
            out |= 1u64 << b;
        }
    }
    out
}

fn compute_vec384(stems: &[String]) -> [f32; CLAIM_VEC_DIM] {
    let mut v = [0.0f32; CLAIM_VEC_DIM];
    if stems.is_empty() {
        return v;
    }
    // TF-capped (<= 3) bag of stems + stem bigrams with 2 signed projections per feature.
    let mut counts: HashMap<&str, u8> = HashMap::with_capacity(stems.len().min(128));
    for w in stems {
        let c = counts.entry(w.as_str()).or_insert(0);
        *c = c.saturating_add(1);
        if *c > 3 {
            continue;
        }
        let h = splitmix64(fnv1a64(w.as_bytes()));
        let i1 = ((h >> 32) as usize) % CLAIM_VEC_DIM;
        let i2 = ((h >> 16) as usize) % CLAIM_VEC_DIM;
        v[i1] += if (h & 1) != 0 { 1.0 } else { -1.0 };
        v[i2] += if (h & 2) != 0 { 1.0 } else { -1.0 };
    }
    for pair in stems.windows(2) {
        let mut buf = String::with_capacity(pair[0].len() + pair[1].len() + 1);
        buf.push_str(&pair[0]);
        buf.push('_');
        buf.push_str(&pair[1]);
        let h = splitmix64(fnv1a64(buf.as_bytes()) ^ 0x1234_5678_9abc_def0);
        let i1 = ((h >> 32) as usize) % CLAIM_VEC_DIM;
        let i2 = ((h >> 16) as usize) % CLAIM_VEC_DIM;
        v[i1] += if (h & 1) != 0 { 1.8 } else { -1.8 };
        v[i2] += if (h & 2) != 0 { 1.8 } else { -1.8 };
    }
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 1e-6 {
        let inv = 1.0 / norm;
        for x in &mut v {
            *x *= inv;
        }
    }
    v
}

#[inline]
fn dot384(a: &[f32; CLAIM_VEC_DIM], b: &[f32; CLAIM_VEC_DIM]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..CLAIM_VEC_DIM {
        sum += a[i] * b[i];
    }
    sum
}

/// Cold-path semantic fingerprint of an utterance / claim.
#[derive(Clone, Debug)]
pub struct ClaimFingerprint {
    /// 64-bit SimHash of the lead claim (first 260 chars).
    pub claim_hash: u64,
    /// Coarse topic hash (top-4 most frequent stems of the full text, sorted).
    pub topic_hash: u64,
    /// 384D unit-normalized signed vector of the lead claim.
    pub lead_vec: [f32; CLAIM_VEC_DIM],
    /// 384D unit-normalized signed vector of the full utterance.
    pub full_vec: [f32; CLAIM_VEC_DIM],
    /// Unique sorted hashes of up to 32 lead stems for `O(32)` overlap coefficient.
    pub lead_stem_hashes: [u64; MAX_LEAD_STEMS],
    pub lead_stem_len: usize,
}

impl ClaimFingerprint {
    /// Cold-path extraction from utterance text (and optional topic hint).
    pub fn from_text(utterance: &str, topic_hint: Option<&str>) -> Self {
        let full_stems = tokenize_stems(utterance, None);
        let lead_stems = tokenize_stems(utterance, Some(LEAD_CLAIM_MAX_CHARS));

        let claim_hash = compute_simhash64(&lead_stems);
        let lead_vec = compute_vec384(&lead_stems);
        let full_vec = compute_vec384(&full_stems);

        // Coarse topic hash: derived from explicit topic_hint if given, else top-4
        // frequent content stems of the utterance.
        let topic_hash = if let Some(hint) = topic_hint {
            let h_stems = tokenize_stems(hint, Some(128));
            if h_stems.is_empty() {
                fnv1a64(hint.trim().as_bytes())
            } else {
                compute_simhash64(&h_stems)
            }
        } else {
            let mut freq: HashMap<&str, u32> = HashMap::with_capacity(full_stems.len().min(64));
            for w in &full_stems {
                *freq.entry(w.as_str()).or_insert(0) += 1;
            }
            let mut ranked: Vec<(&str, u32)> = freq.into_iter().collect();
            ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));
            let mut top_keys: Vec<&str> = ranked.into_iter().take(4).map(|(k, _)| k).collect();
            top_keys.sort_unstable();
            let mut acc = 0xcbf2_9ce4_8422_2325u64;
            for k in top_keys {
                acc ^= fnv1a64(k.as_bytes());
                acc = acc.wrapping_mul(0x0000_0100_0000_01b3);
            }
            acc
        };

        // Deduplicated sorted lead stem hashes (capped at 32).
        let mut uniq: Vec<u64> = lead_stems.iter().map(|s| fnv1a64(s.as_bytes())).collect();
        uniq.sort_unstable();
        uniq.dedup();
        let mut lead_stem_hashes = [0u64; MAX_LEAD_STEMS];
        let lead_stem_len = uniq.len().min(MAX_LEAD_STEMS);
        lead_stem_hashes[..lead_stem_len].copy_from_slice(&uniq[..lead_stem_len]);

        Self {
            claim_hash,
            topic_hash,
            lead_vec,
            full_vec,
            lead_stem_hashes,
            lead_stem_len,
        }
    }

    /// Cold-path hybrid similarity score calibrated on real `insights.jsonl`:
    /// `0.55 * cos384(lead) + 0.30 * cos384(full) + 0.15 * overlap(lead_stems)`.
    #[inline]
    pub fn hybrid_similarity(&self, other: &Self) -> f32 {
        let cos_lead = dot384(&self.lead_vec, &other.lead_vec);
        let cos_full = dot384(&self.full_vec, &other.full_vec);
        let overlap = self.lead_overlap(other);
        0.55 * cos_lead + 0.30 * cos_full + 0.15 * overlap
    }

    #[inline]
    fn lead_overlap(&self, other: &Self) -> f32 {
        let min_len = self.lead_stem_len.min(other.lead_stem_len);
        if min_len == 0 {
            return 0.0;
        }
        let a = &self.lead_stem_hashes[..self.lead_stem_len];
        let b = &other.lead_stem_hashes[..other.lead_stem_len];
        let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
        while i < a.len() && j < b.len() {
            if a[i] == b[j] {
                inter += 1;
                i += 1;
                j += 1;
            } else if a[i] < b[j] {
                i += 1;
            } else {
                j += 1;
            }
        }
        inter as f32 / min_len as f32
    }
}

/// Entry stored in the cold-path indexed [`ExpressedClaimArchive`].
#[derive(Clone, Debug)]
pub struct ArchivedClaim {
    pub thought_id: u64,
    pub topic_hash: u64,
    pub claim_hash: u64,
    pub revision_id: u32,
    pub broadcast_id: u64,
    pub expressed_us: u64,
    pub salience: f32,
    pub fingerprint: ClaimFingerprint,
}

/// Cold-path, topic/claim-indexed, bounded archive of expressed claims.
///
/// Guarantees:
/// - **No full-archive scan:** lookup inspects only (1) `O(1)` exact `claim_hash`,
///   (2) at most `MAX_ARCHIVE_PER_TOPIC = 16` entries in `topic_index[topic_hash]`,
///   and (3) at most `MAX_ARCHIVE_RECENCY_BAND = 32` recent entries in `recency_band`.
/// - **Bounded memory:** capped at `MAX_ARCHIVE_ENTRIES = 2048` with deterministic
///   oldest-first eviction.
#[derive(Clone, Debug)]
pub struct ExpressedClaimArchive {
    entries: HashMap<u64, ArchivedClaim>,
    topic_index: HashMap<u64, VecDeque<u64>>,
    recency_band: VecDeque<u64>,
    eviction_order: VecDeque<u64>,
    similarity_threshold: f32,
    max_entries: usize,
}

impl Default for ExpressedClaimArchive {
    fn default() -> Self {
        Self::new(DEFAULT_CLAIM_SIMILARITY_THRESHOLD, MAX_ARCHIVE_ENTRIES)
    }
}

impl ExpressedClaimArchive {
    pub fn new(similarity_threshold: f32, max_entries: usize) -> Self {
        Self {
            entries: HashMap::new(),
            topic_index: HashMap::new(),
            recency_band: VecDeque::with_capacity(MAX_ARCHIVE_RECENCY_BAND),
            eviction_order: VecDeque::with_capacity(max_entries.min(MAX_ARCHIVE_ENTRIES)),
            similarity_threshold,
            max_entries: max_entries.clamp(32, MAX_ARCHIVE_ENTRIES),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Bounded lookup (`O(1) + O(<=16) + O(<=32)`) returning the highest-scoring
    /// matching archived claim if it exceeds `similarity_threshold` (or matches
    /// exact `claim_hash` / strong SimHash) and `candidate_revision <= archived.revision_id`.
    pub fn find_duplicate(
        &self,
        fp: &ClaimFingerprint,
        candidate_revision: u32,
    ) -> Option<(u64, f32)> {
        // 1. O(1) exact claim_hash lookup.
        if let Some(exact) = self.entries.get(&fp.claim_hash) {
            if candidate_revision <= exact.revision_id {
                return Some((exact.broadcast_id, 1.0));
            }
        }

        let mut best: Option<(u64, f32)> = None;
        let mut check_candidate = |entry: &ArchivedClaim| {
            if candidate_revision > entry.revision_id {
                return;
            }
            let ham = (fp.claim_hash ^ entry.claim_hash).count_ones();
            let sim = if fp.claim_hash != 0 && entry.claim_hash != 0 && ham <= STRONG_SIMHASH_HAMMING_MAX {
                1.0
            } else {
                fp.hybrid_similarity(&entry.fingerprint)
            };
            if sim >= self.similarity_threshold {
                if best.map(|(_, s)| sim > s).unwrap_or(true) {
                    best = Some((entry.broadcast_id, sim));
                }
            }
        };

        // 2. Bounded topic bucket lookup (<= MAX_ARCHIVE_PER_TOPIC = 16).
        if let Some(bucket) = self.topic_index.get(&fp.topic_hash) {
            for &ch in bucket {
                if let Some(entry) = self.entries.get(&ch) {
                    check_candidate(entry);
                }
            }
        }

        // 3. Bounded recency band lookup (<= MAX_ARCHIVE_RECENCY_BAND = 32).
        for &ch in &self.recency_band {
            if let Some(entry) = self.entries.get(&ch) {
                if entry.topic_hash == fp.topic_hash {
                    continue; // Already evaluated in step 2.
                }
                check_candidate(entry);
            }
        }

        best
    }

    /// Insert or refresh an expressed claim in the indexed bounded archive.
    pub fn insert(&mut self, claim: ArchivedClaim) {
        let ch = claim.claim_hash;
        let th = claim.topic_hash;
        let is_new = !self.entries.contains_key(&ch);

        self.entries.insert(ch, claim);

        if is_new {
            self.eviction_order.push_back(ch);
            let bucket = self.topic_index.entry(th).or_default();
            if !bucket.contains(&ch) {
                if bucket.len() >= MAX_ARCHIVE_PER_TOPIC {
                    bucket.pop_front();
                }
                bucket.push_back(ch);
            }
        }

        // Update bounded recency band (<= 32).
        if let Some(pos) = self.recency_band.iter().position(|&x| x == ch) {
            self.recency_band.remove(pos);
        }
        if self.recency_band.len() >= MAX_ARCHIVE_RECENCY_BAND {
            self.recency_band.pop_front();
        }
        self.recency_band.push_back(ch);

        // Enforce total archive cap (deterministic oldest-first eviction).
        while self.entries.len() > self.max_entries {
            if let Some(oldest_ch) = self.eviction_order.pop_front() {
                if let Some(removed) = self.entries.remove(&oldest_ch) {
                    if let Some(bucket) = self.topic_index.get_mut(&removed.topic_hash) {
                        if let Some(pos) = bucket.iter().position(|&x| x == oldest_ch) {
                            bucket.remove(pos);
                        }
                        if bucket.is_empty() {
                            self.topic_index.remove(&removed.topic_hash);
                        }
                    }
                }
            } else {
                break;
            }
        }
    }

    /// Age salience across archived entries (cold-path maintenance).
    pub fn decay_salience(&mut self, factor: f32) {
        let f = factor.clamp(0.0, 1.0);
        for entry in self.entries.values_mut() {
            entry.salience *= f;
        }
    }

    /// Deterministic oldest-to-newest iterator over archived claims for
    /// cold-path sidecar serialization.
    pub fn iter_ordered(&self) -> impl Iterator<Item = &ArchivedClaim> {
        self.eviction_order
            .iter()
            .filter_map(|ch| self.entries.get(ch))
    }
}

// ---------------------------------------------------------------------------
// Cold-path KIT1 versioned, corrupt-tolerant, POSIX-atomic sidecar helpers
// ---------------------------------------------------------------------------

/// Summary returned by [`InnerThoughtGuard::save_archive_sidecar_atomic`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SidecarSaveStats {
    pub saved_claims: usize,
}

/// Summary returned by [`InnerThoughtGuard::load_archive_sidecar`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SidecarLoadStats {
    pub loaded_claims: usize,
    pub skipped_corrupt: usize,
    pub cleaned_orphan_tmps: usize,
}

fn encode_hex_u8(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn decode_hex_u8(s: &str) -> Option<Vec<u8>> {
    if s.len() % 2 != 0 {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = (pair[0] as char).to_digit(16)?;
        let lo = (pair[1] as char).to_digit(16)?;
        out.push(((hi << 4) | lo) as u8);
    }
    Some(out)
}

fn quantize_vec384_i8(v: &[f32; CLAIM_VEC_DIM]) -> [u8; CLAIM_VEC_DIM] {
    let mut out = [0u8; CLAIM_VEC_DIM];
    for i in 0..CLAIM_VEC_DIM {
        let q = (v[i].clamp(-1.0, 1.0) * 127.0).round() as i8;
        out[i] = q as u8;
    }
    out
}

fn dequantize_vec384_i8(bytes: &[u8]) -> Option<[f32; CLAIM_VEC_DIM]> {
    if bytes.len() != CLAIM_VEC_DIM {
        return None;
    }
    let mut v = [0.0f32; CLAIM_VEC_DIM];
    let mut norm_sq = 0.0f32;
    for i in 0..CLAIM_VEC_DIM {
        let val = (bytes[i] as i8) as f32 / 127.0;
        v[i] = val;
        norm_sq += val * val;
    }
    let norm = norm_sq.sqrt();
    if norm > 1e-6 {
        let inv = 1.0 / norm;
        for x in &mut v {
            *x *= inv;
        }
    }
    Some(v)
}

fn encode_u64_slice_hex(vals: &[u64]) -> String {
    let mut raw = Vec::with_capacity(vals.len() * 8);
    for &v in vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    encode_hex_u8(&raw)
}

fn decode_u64_slice_hex(s: &str, max_len: usize) -> Option<([u64; MAX_LEAD_STEMS], usize)> {
    let raw = decode_hex_u8(s)?;
    if raw.len() % 8 != 0 {
        return None;
    }
    let count = raw.len() / 8;
    if count > max_len || count > MAX_LEAD_STEMS {
        return None;
    }
    let mut arr = [0u64; MAX_LEAD_STEMS];
    for (i, chunk) in raw.chunks_exact(8).enumerate() {
        arr[i] = u64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
    }
    Some((arr, count))
}

/// Cold-path POSIX-atomic, `flock`-serialized, versioned (`KIT1`) sidecar
/// persistence notes:
/// - **Data-loss window:** `KIT1` is saved on periodic checkpoints (`--checkpoint-secs`)
///   and graceful shutdown (`SIGINT`/`SIGTERM`). A sudden power loss or `SIGKILL` can
///   lose archived claims broadcast since the last periodic checkpoint (bounded by
///   `checkpoint_secs`); `KRTLCHK6` itself is never touched.
/// - **Persisted across restart:** `next_thought_id`, `next_broadcast_id`,
///   `next_event_id`, and all archived `CLAIM` records (`thought_id`, `topic_hash`,
///   `claim_hash`, `revision_id`, `broadcast_id`, `expressed_us`, `salience`,
///   quantized 384D `ClaimFingerprint`), plus `ActiveBroadcastRing<32>` seeded
///   from the 32 most recent recovered claims.
/// - **Ephemeral (not persisted in `KIT1`):** `EventIdempotencyRing<64>` transient
///   transport window, `SummonId` (`tag_id`), `GenerationId` (`human_generation`),
///   and unexpressed covert `ThoughtReservoir` slots.
fn fsync_parent_dir(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        let dir_path = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        let dir = File::open(dir_path)?;
        dir.sync_all()?;
    }
    Ok(())
}

/// Exclusive advisory `flock` guard for concurrent writer protection on sidecar writes.
struct SidecarLockGuard {
    file: File,
}

impl SidecarLockGuard {
    fn acquire(sidecar_path: &Path) -> io::Result<Self> {
        let lock_path = sidecar_path.with_extension("kit1.lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(&lock_path)?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { file })
    }
}

impl Drop for SidecarLockGuard {
    fn drop(&mut self) {
        unsafe {
            let _ = libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

// ---------------------------------------------------------------------------
// Unified Phase 1 Guard (combines hot-path reservoir/ring + cold-path archive)
// ---------------------------------------------------------------------------

/// Outcome of the Phase 1 causal broadcast gate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BroadcastGateDecision {
    /// Allowed to broadcast; carries the associated `(thought_id, revision_id)`.
    Allow {
        thought_id: u64,
        revision_id: u32,
    },
    /// Blocked because `(summon_id, generation_id)` was already broadcast.
    BlockedDuplicateSummon,
    /// Blocked by zero-heap hot-path [`ActiveBroadcastRing`] (`thought_id` / `claim_hash`).
    BlockedHotRepeat {
        matched_broadcast_id: u64,
    },
    /// Blocked by cold-path indexed [`ExpressedClaimArchive`] hybrid similarity.
    BlockedArchiveRepeat {
        matched_broadcast_id: u64,
        similarity: f32,
    },
}

impl BroadcastGateDecision {
    #[inline]
    pub fn is_allowed(&self) -> bool {
        matches!(self, Self::Allow { .. })
    }
}

/// Phase 1 Causal Inner-Thought & Broadcast Guard.
///
/// Layered on top of the existing daemon repeat guard without altering
/// `ActionCore`, `BasalGanglia`, `GlobalWorkspaceV2`, or `KRTLCHK6`.
#[derive(Clone, Debug)]
pub struct InnerThoughtGuard {
    pub reservoir: ThoughtReservoir,
    pub hot_ring: ActiveBroadcastRing,
    pub event_idem: EventIdempotencyRing,
    pub archive: ExpressedClaimArchive,
    next_event_id: u64,
    pub blocked_duplicates: u64,
    pub duplicate_events_dropped: u64,
    pub failed_broadcasts_unarchived: u64,
    pub allowed_broadcasts: u64,
}

impl Default for InnerThoughtGuard {
    fn default() -> Self {
        Self::new()
    }
}

impl InnerThoughtGuard {
    pub fn new() -> Self {
        Self {
            reservoir: ThoughtReservoir::new(),
            hot_ring: ActiveBroadcastRing::new(),
            event_idem: EventIdempotencyRing::new(),
            archive: ExpressedClaimArchive::default(),
            next_event_id: 1,
            blocked_duplicates: 0,
            duplicate_events_dropped: 0,
            failed_broadcasts_unarchived: 0,
            allowed_broadcasts: 0,
        }
    }

    /// Allocate a monotonically increasing `EventId` strictly distinct from
    /// `ThoughtId`, `SummonId`, `GenerationId`, and `BroadcastId`.
    #[inline]
    pub fn allocate_event_id(&mut self) -> u64 {
        let id = self.next_event_id;
        self.next_event_id = self.next_event_id.saturating_add(1);
        id
    }

    #[inline]
    pub fn next_event_id(&self) -> u64 {
        self.next_event_id
    }

    /// Hot-path `O(64)` zero-heap `EventId` idempotency gate. Returns `true`
    /// if `event_id` has not been processed before; returns `false` and bumps
    /// `duplicate_events_dropped` if duplicate.
    #[inline]
    pub fn accept_event(&mut self, event_id: u64) -> bool {
        if self.event_idem.mark_if_new(event_id) {
            true
        } else {
            self.duplicate_events_dropped = self.duplicate_events_dropped.saturating_add(1);
            false
        }
    }

    /// Cold-path evaluation for a candidate **proactive** utterance before
    /// broadcasting to `RoomServer`.
    #[allow(clippy::too_many_arguments)]
    pub fn evaluate_proactive_outreach(
        &mut self,
        now_us: u64,
        origin_event_id: u64,
        summon_id: u64,
        generation_id: u64,
        utterance: &str,
        evidence_summary: &str,
        topic_hint: Option<&str>,
        confidence: f32,
        is_contradicted: bool,
    ) -> (BroadcastGateDecision, ClaimFingerprint) {
        let fp = ClaimFingerprint::from_text(utterance, topic_hint);
        if self.hot_ring.has_summon_generation(summon_id, generation_id) {
            self.blocked_duplicates = self.blocked_duplicates.saturating_add(1);
            return (BroadcastGateDecision::BlockedDuplicateSummon, fp);
        }

        let evidence_hash = fnv1a64(evidence_summary.as_bytes());
        let contradicts_id = if is_contradicted { origin_event_id.max(1) } else { 0 };
        let upsert = self.reservoir.upsert_thought(
            now_us,
            origin_event_id,
            fp.topic_hash,
            fp.claim_hash,
            evidence_hash,
            0.7,
            0.5,
            0.2,
            confidence,
            contradicts_id,
            0,
            None,
        );

        // 1. Hot-path O(32) causal check.
        if let Some(slot) = self
            .hot_ring
            .find_hot_duplicate(upsert.thought_id, fp.claim_hash, upsert.revision_id)
        {
            self.blocked_duplicates = self.blocked_duplicates.saturating_add(1);
            return (
                BroadcastGateDecision::BlockedHotRepeat {
                    matched_broadcast_id: slot.broadcast_id,
                },
                fp,
            );
        }

        // 2. Cold-path indexed bounded archive check (O(1) + O(<=16) + O(<=32)).
        if let Some((matched_bid, sim)) = self.archive.find_duplicate(&fp, upsert.revision_id) {
            self.blocked_duplicates = self.blocked_duplicates.saturating_add(1);
            return (
                BroadcastGateDecision::BlockedArchiveRepeat {
                    matched_broadcast_id: matched_bid,
                    similarity: sim,
                },
                fp,
            );
        }

        (
            BroadcastGateDecision::Allow {
                thought_id: upsert.thought_id,
                revision_id: upsert.revision_id,
            },
            fp,
        )
    }

    /// Record an utterance ONLY after delivery has been verified (`delivered == true`).
    ///
    /// If `delivered == false` (e.g., 0 connected peers received the frame AND
    /// `insights.jsonl` write failed), the thought is NOT marked `Expressed` and
    /// is NOT inserted into `ActiveBroadcastRing` or `ExpressedClaimArchive`, so
    /// a legitimate retry can succeed.
    #[allow(clippy::too_many_arguments)]
    pub fn record_verified_broadcast(
        &mut self,
        now_us: u64,
        origin_event_id: u64,
        summon_id: u64,
        generation_id: u64,
        thought_id: u64,
        revision_id: u32,
        fp: ClaimFingerprint,
        delivered: bool,
    ) -> Option<u64> {
        if !delivered {
            self.failed_broadcasts_unarchived = self.failed_broadcasts_unarchived.saturating_add(1);
            return None;
        }
        let bid = self.hot_ring.record(
            origin_event_id,
            thought_id,
            fp.topic_hash,
            fp.claim_hash,
            revision_id,
            summon_id,
            generation_id,
            now_us,
        );
        self.reservoir.mark_expressed(thought_id, bid, now_us);
        self.archive.insert(ArchivedClaim {
            thought_id,
            topic_hash: fp.topic_hash,
            claim_hash: fp.claim_hash,
            revision_id,
            broadcast_id: bid,
            expressed_us: now_us,
            salience: 1.0,
            fingerprint: fp,
        });
        self.allowed_broadcasts = self.allowed_broadcasts.saturating_add(1);
        Some(bid)
    }

    /// Cold-path POSIX-atomic, `flock`-serialized, versioned (`KIT1`) sidecar
    /// save for [`ExpressedClaimArchive`] and monotonic ID counters.
    ///
    /// Protocol:
    /// 1. Acquire exclusive `flock(LOCK_EX)` on `<path>.kit1.lock`.
    /// 2. Write header + per-line FNV-1a-checksummed `CLAIM` records to a
    ///    PID/nonce-tagged temp file `<path>.tmp.<pid>.<seq>`.
    /// 3. `tmp.sync_all()` (flush file data).
    /// 4. Atomic `fs::rename(&tmp, path)`.
    /// 5. `fsync` parent directory so the directory entry survives power loss.
    pub fn save_archive_sidecar_atomic(&self, path: &Path) -> io::Result<SidecarSaveStats> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let _lock = SidecarLockGuard::acquire(path)?;

        let pid = std::process::id();
        let nonce = SIDECAR_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("inner_thought_archive.kit1");
        let tmp_path = path.with_file_name(format!("{file_name}.tmp.{pid}.{nonce}"));

        let write_result = (|| -> io::Result<usize> {
            let mut f = File::create(&tmp_path)?;
            writeln!(
                f,
                "{}\tv={}\tnext_tid={}\tnext_bid={}\tnext_eid={}",
                INNER_THOUGHT_SIDECAR_MAGIC,
                INNER_THOUGHT_SIDECAR_VERSION,
                self.reservoir.next_thought_id(),
                self.hot_ring.next_broadcast_id(),
                self.next_event_id,
            )?;
            let mut saved = 0usize;
            for claim in self.archive.iter_ordered() {
                let lead_q = quantize_vec384_i8(&claim.fingerprint.lead_vec);
                let full_q = quantize_vec384_i8(&claim.fingerprint.full_vec);
                let stems_hex = encode_u64_slice_hex(
                    &claim.fingerprint.lead_stem_hashes[..claim.fingerprint.lead_stem_len],
                );
                let lead_hex = encode_hex_u8(&lead_q);
                let full_hex = encode_hex_u8(&full_q);
                let payload = format!(
                    "CLAIM\t{}\t{:016x}\t{:016x}\t{}\t{}\t{}\t{:08x}\t{}\t{}\t{}\t{}",
                    claim.thought_id,
                    claim.topic_hash,
                    claim.claim_hash,
                    claim.revision_id,
                    claim.broadcast_id,
                    claim.expressed_us,
                    claim.salience.to_bits(),
                    claim.fingerprint.lead_stem_len,
                    stems_hex,
                    lead_hex,
                    full_hex,
                );
                let csum = fnv1a64(payload.as_bytes());
                writeln!(f, "{payload}\t{csum:016x}")?;
                saved += 1;
            }
            f.sync_all()?;
            Ok(saved)
        })();

        match write_result {
            Ok(saved_claims) => {
                if let Err(e) = fs::rename(&tmp_path, path) {
                    let _ = fs::remove_file(&tmp_path);
                    return Err(e);
                }
                fsync_parent_dir(path)?;
                Ok(SidecarSaveStats { saved_claims })
            }
            Err(e) => {
                let _ = fs::remove_file(&tmp_path);
                Err(e)
            }
        }
    }

    /// Cold-path corrupt/truncated-tolerant loader for `KIT1` archive sidecars.
    ///
    /// - Cleans orphaned `<filename>.tmp.*` artifacts left behind by crashes.
    /// - Missing file returns cleanly with `loaded_claims = 0`.
    /// - Truncated, malformed, or FNV-1a-mismatched lines are skipped and
    ///   counted in `skipped_corrupt` while all valid claims are recovered.
    /// - Restores `ExpressedClaimArchive`, seeds `ActiveBroadcastRing<32>` with
    ///   the most recent recovered broadcasts, and advances monotonic IDs.
    pub fn load_archive_sidecar(&mut self, path: &Path) -> io::Result<SidecarLoadStats> {
        let mut stats = SidecarLoadStats::default();

        // If the parent directory does not exist yet and the file is absent,
        // return cleanly without creating directories.
        if !path.exists() {
            let parent_exists = path
                .parent()
                .map(|p| p.as_os_str().is_empty() || p.exists())
                .unwrap_or(true);
            if !parent_exists {
                return Ok(stats);
            }
        }

        // Acquire the SAME exclusive flock as save_archive_sidecar_atomic BEFORE
        // cleaning orphan `.tmp.*` files or reading, so concurrent writers' live
        // temp files can never be deleted mid-write.
        let _lock = SidecarLockGuard::acquire(path)?;

        // 1. Clean up orphaned `.tmp.*` files in the parent directory under lock.
        if let (Some(parent), Some(fname)) = (
            path.parent(),
            path.file_name().and_then(|s| s.to_str()),
        ) {
            let prefix = format!("{fname}.tmp.");
            if let Ok(entries) = fs::read_dir(parent) {
                for ent in entries.flatten() {
                    if let Some(name) = ent.file_name().to_str() {
                        if name.starts_with(&prefix) && fs::remove_file(ent.path()).is_ok() {
                            stats.cleaned_orphan_tmps += 1;
                        }
                    }
                }
            }
        }

        if !path.exists() {
            return Ok(stats);
        }

        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut header_seen = false;
        let mut recovered: Vec<ArchivedClaim> = Vec::new();

        for line_res in reader.lines() {
            let line = match line_res {
                Ok(l) => l,
                Err(_) => {
                    stats.skipped_corrupt += 1;
                    continue;
                }
            };
            let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
            if trimmed.is_empty() {
                continue;
            }
            if !header_seen {
                header_seen = true;
                let parts: Vec<&str> = trimmed.split('\t').collect();
                if parts.first().copied() != Some(INNER_THOUGHT_SIDECAR_MAGIC) {
                    stats.skipped_corrupt += 1;
                    return Ok(stats);
                }
                let mut version_ok = false;
                for kv in &parts[1..] {
                    if let Some(v) = kv.strip_prefix("v=") {
                        if v.parse::<u32>().ok() == Some(INNER_THOUGHT_SIDECAR_VERSION) {
                            version_ok = true;
                        }
                    } else if let Some(v) = kv.strip_prefix("next_tid=") {
                        if let Ok(n) = v.parse::<u64>() {
                            self.reservoir.set_next_thought_id_at_least(n);
                        }
                    } else if let Some(v) = kv.strip_prefix("next_bid=") {
                        if let Ok(n) = v.parse::<u64>() {
                            self.hot_ring.set_next_broadcast_id_at_least(n);
                        }
                    } else if let Some(v) = kv.strip_prefix("next_eid=") {
                        if let Ok(n) = v.parse::<u64>() {
                            if n > self.next_event_id {
                                self.next_event_id = n;
                            }
                        }
                    }
                }
                if !version_ok {
                    stats.skipped_corrupt += 1;
                    return Ok(stats);
                }
                continue;
            }

            if let Some(claim) = parse_kit1_claim_line(trimmed) {
                recovered.push(claim);
                stats.loaded_claims += 1;
            } else {
                stats.skipped_corrupt += 1;
            }
        }

        // Insert into indexed archive and seed hot_ring with the last 32 claims.
        let total = recovered.len();
        let hot_start = total.saturating_sub(ACTIVE_BROADCAST_CAPACITY);
        for (idx, claim) in recovered.into_iter().enumerate() {
            self.reservoir
                .set_next_thought_id_at_least(claim.thought_id.saturating_add(1));
            self.hot_ring
                .set_next_broadcast_id_at_least(claim.broadcast_id.saturating_add(1));
            if idx >= hot_start {
                self.hot_ring.restore_slot(
                    0,
                    claim.thought_id,
                    claim.topic_hash,
                    claim.claim_hash,
                    claim.revision_id,
                    claim.broadcast_id,
                    claim.expressed_us,
                );
            }
            self.archive.insert(claim);
        }

        Ok(stats)
    }
}

fn parse_kit1_claim_line(line: &str) -> Option<ArchivedClaim> {
    let last_tab = line.rfind('\t')?;
    let payload = &line[..last_tab];
    let csum_hex = &line[last_tab + 1..];
    let expected_csum = u64::from_str_radix(csum_hex, 16).ok()?;
    if fnv1a64(payload.as_bytes()) != expected_csum {
        return None;
    }

    let cols: Vec<&str> = payload.split('\t').collect();
    if cols.len() != 12 || cols[0] != "CLAIM" {
        return None;
    }
    let thought_id = cols[1].parse::<u64>().ok()?;
    let topic_hash = u64::from_str_radix(cols[2], 16).ok()?;
    let claim_hash = u64::from_str_radix(cols[3], 16).ok()?;
    let revision_id = cols[4].parse::<u32>().ok()?;
    let broadcast_id = cols[5].parse::<u64>().ok()?;
    let expressed_us = cols[6].parse::<u64>().ok()?;
    let salience_bits = u32::from_str_radix(cols[7], 16).ok()?;
    let salience = f32::from_bits(salience_bits);
    if !salience.is_finite() {
        return None;
    }
    let lead_stem_len = cols[8].parse::<usize>().ok()?;
    let (lead_stem_hashes, decoded_len) = decode_u64_slice_hex(cols[9], MAX_LEAD_STEMS)?;
    if decoded_len != lead_stem_len {
        return None;
    }
    let lead_bytes = decode_hex_u8(cols[10])?;
    let full_bytes = decode_hex_u8(cols[11])?;
    let lead_vec = dequantize_vec384_i8(&lead_bytes)?;
    let full_vec = dequantize_vec384_i8(&full_bytes)?;

    Some(ArchivedClaim {
        thought_id,
        topic_hash,
        claim_hash,
        revision_id,
        broadcast_id,
        expressed_us,
        salience,
        fingerprint: ClaimFingerprint {
            claim_hash,
            topic_hash,
            lead_vec,
            full_vec,
            lead_stem_hashes,
            lead_stem_len,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ab_ping_pong_blocked() {
        let mut guard = InnerThoughtGuard::new();
        let msg_a1 = "Erdinç, senin 'durumların üst üste binmesini engelleyen mekanizma' tanımın beni gerçekten düşündürüyor — kuantum dekoherans ile zamanın yönü arasında derin bir bağ var.";
        let msg_b1 = "Erdinç, sorularına dönersem: Deterministik mi, olasılıksal mı? Dekoheransın kendisi deterministik bir süreçtir, olasılıksal görünüm gözlemci alt sisteminden doğar.";
        let msg_a2 = "Erdinç, senin 'zamanı durumların üst üste binmesini engelleyen mekanizma' tanımın beni gerçekten düşündürüyor — kuantum dekoherans süreciyle doğrudan örtüşüyor.";
        let msg_b2 = "Erdinç, bu iki soruyu düşündükçe: Deterministik mi, olasılıksal mı? Dekoherans tamamen deterministik bir süreçtir, olasılıksal görünüm lokal gözlemden gelir.";

        // A1 allowed
        let e1 = guard.allocate_event_id();
        let (d_a1, fp_a1) = guard.evaluate_proactive_outreach(1_000, e1, 10, 1, msg_a1, "ev1", Some("dekoherans"), 0.85, false);
        assert!(d_a1.is_allowed(), "A1 must be allowed: {:?}", d_a1);
        if let BroadcastGateDecision::Allow { thought_id, revision_id } = d_a1 {
            assert!(guard.record_verified_broadcast(1_000, e1, 10, 1, thought_id, revision_id, fp_a1, true).is_some());
        }

        // B1 allowed (same topic "dekoherans", different claim!)
        let e2 = guard.allocate_event_id();
        let (d_b1, fp_b1) = guard.evaluate_proactive_outreach(2_000, e2, 20, 1, msg_b1, "ev2", Some("dekoherans"), 0.85, false);
        assert!(d_b1.is_allowed(), "B1 must be allowed (different claim on same topic): {:?}", d_b1);
        if let BroadcastGateDecision::Allow { thought_id, revision_id } = d_b1 {
            assert!(guard.record_verified_broadcast(2_000, e2, 20, 1, thought_id, revision_id, fp_b1, true).is_some());
        }

        // A2 blocked (A->B->A' ping-pong!)
        let e3 = guard.allocate_event_id();
        let (d_a2, _) = guard.evaluate_proactive_outreach(3_000, e3, 30, 1, msg_a2, "ev3", Some("dekoherans"), 0.85, false);
        assert!(!d_a2.is_allowed(), "A2 ping-pong MUST be blocked: {:?}", d_a2);

        // B2 blocked (A->B->A'->B' ping-pong!)
        let e4 = guard.allocate_event_id();
        let (d_b2, _) = guard.evaluate_proactive_outreach(4_000, e4, 40, 1, msg_b2, "ev4", Some("dekoherans"), 0.85, false);
        assert!(!d_b2.is_allowed(), "B2 ping-pong MUST be blocked: {:?}", d_b2);
    }

    #[test]
    fn test_same_topic_different_thought_allowed() {
        let mut guard = InnerThoughtGuard::new();
        let topic = Some("mimari_tasarim");
        let claim_1 = "Önce deterministik bir mekanizma öneriyorum: sabit kurallar ve kesin durum geçişleriyle hatayı sıfırlayabiliriz.";
        let claim_2 = "Yeni gözlemler olasılıksal yaklaşımın daha iyi olduğunu gösteriyor: belirsizlik altında entropi ve softmax dağılımı çok daha esnek.";

        let e1 = guard.allocate_event_id();
        let (d1, fp1) = guard.evaluate_proactive_outreach(10_000, e1, 10, 1, claim_1, "ev1", topic, 0.80, false);
        assert!(d1.is_allowed());
        if let BroadcastGateDecision::Allow { thought_id, revision_id } = d1 {
            guard.record_verified_broadcast(10_000, e1, 10, 1, thought_id, revision_id, fp1, true);
        }

        let e2 = guard.allocate_event_id();
        let (d2, _) = guard.evaluate_proactive_outreach(11_000, e2, 11, 1, claim_2, "ev2", topic, 0.82, false);
        assert!(
            d2.is_allowed(),
            "Different claim on the same topic must NEVER be suppressed: {:?}",
            d2
        );
    }

    #[test]
    fn test_evidence_change_without_meaningful_revision_stays_quiet() {
        let mut guard = InnerThoughtGuard::new();
        let utt = "BIST 100 endeksi 610 günlük ortalamanın üzerinde kapanış yaptı ve hacim dengeli seyrediyor.";

        let e1 = guard.allocate_event_id();
        let (d1, fp1) = guard.evaluate_proactive_outreach(1_000, e1, 10, 1, utt, "evidence_v1", Some("bist"), 0.80, false);
        let (tid, rev1) = match d1 {
            BroadcastGateDecision::Allow { thought_id, revision_id } => (thought_id, revision_id),
            other => panic!("expected allow, got {:?}", other),
        };
        guard.record_verified_broadcast(1_000, e1, 10, 1, tid, rev1, fp1, true);

        // Evidence hash changes slightly, confidence shifts by only 0.04 (< 0.15) -> NO meaningful revision -> stays quiet!
        let e2 = guard.allocate_event_id();
        let (d2, _) = guard.evaluate_proactive_outreach(2_000, e2, 20, 1, utt, "evidence_v2_minor_tick", Some("bist"), 0.84, false);
        assert!(
            !d2.is_allowed(),
            "Evidence change without meaningful revision must stay quiet: {:?}",
            d2
        );

        // Confidence shifts meaningfully (|0.80 - 0.55| = 0.25 >= 0.15) -> revision_id increments -> allowed immediately!
        let e3 = guard.allocate_event_id();
        let (d3, _) = guard.evaluate_proactive_outreach(3_000, e3, 30, 1, utt, "evidence_v3_major_shift", Some("bist"), 0.55, false);
        assert!(
            d3.is_allowed(),
            "Meaningful confidence revision must reopen immediately with 0 delay: {:?}",
            d3
        );
    }

    #[test]
    fn test_archived_thought_beyond_32_does_not_resurface() {
        let mut guard = InnerThoughtGuard::new();
        let target_utt = "Kuantum dekoherans mekanizması süperpozisyonun çevreyle etkileşerek klasik durumlara ayrışmasını açıklar.";
        let e0 = guard.allocate_event_id();
        let (d0, fp0) = guard.evaluate_proactive_outreach(1_000, e0, 10, 1, target_utt, "ev0", Some("kuantum"), 0.85, false);
        let (tid0, rev0) = match d0 {
            BroadcastGateDecision::Allow { thought_id, revision_id } => (thought_id, revision_id),
            other => panic!("expected allow: {:?}", other),
        };
        guard.record_verified_broadcast(1_000, e0, 10, 1, tid0, rev0, fp0, true);

        let vocab = [
            "astronomi", "jeoloji", "biyoloji", "kimya", "ekonomi", "hukuk", "mimarlik", "muzik",
            "edebiyat", "tarih", "cografya", "felsefe", "sosyoloji", "psikoloji", "botanik", "zooloji",
            "meteoroloji", "okyanus", "volkan", "buzul", "kanyon", "orman", "nehi", "yayla",
            "liman", "kopru", "tunel", "istasyon", "havalimani", "rasathane", "kutuphane", "muze",
            "tiyatro", "sinema", "seramik", "heykel", "dokuma", "maden", "enerji", "tarim",
        ];
        for (idx, word) in vocab.iter().enumerate() {
            let k = idx as u64 + 2;
            let ek = guard.allocate_event_id();
            let distinct = format!(
                "{word} k{k}a{a} m{b}n{c} p{d}r{k} v{a}w{b}",
                word = word,
                k = k,
                a = k * 17 + 3,
                b = k * 31 + 7,
                c = k * 53 + 11,
                d = k * 79 + 13
            );
            let topic_str = format!("t_{word}_{k}");
            let (dk, fpk) = guard.evaluate_proactive_outreach(
                k * 1_000,
                ek,
                k * 10,
                1,
                &distinct,
                &distinct,
                Some(&topic_str),
                0.75,
                false,
            );
            assert!(dk.is_allowed(), "distinct broadcast {} must be allowed: {:?}", k, dk);
            if let BroadcastGateDecision::Allow { thought_id, revision_id } = dk {
                guard.record_verified_broadcast(k * 1_000, ek, k * 10, 1, thought_id, revision_id, fpk, true);
            }
        }
        assert_eq!(guard.hot_ring.len(), ACTIVE_BROADCAST_CAPACITY);
        assert!(
            guard.hot_ring.find_hot_duplicate(tid0, 0, rev0).is_none(),
            "target_utt must be evicted from hot 32-slot ring"
        );

        let e_last = guard.allocate_event_id();
        let (d_resurface, _) = guard.evaluate_proactive_outreach(
            50_000,
            e_last,
            999,
            1,
            target_utt,
            "ev99",
            Some("kuantum"),
            0.85,
            false,
        );
        assert!(
            matches!(d_resurface, BroadcastGateDecision::BlockedArchiveRepeat { .. }),
            "Archived thought beyond 32 slots must NOT resurface: {:?}",
            d_resurface
        );
    }

    #[test]
    fn test_distinct_five_ids_event_dedup_and_retry() {
        let mut guard = InnerThoughtGuard::new();
        // Allocate distinct EventId and verify EventIdempotencyRing dedup.
        let ev1 = guard.allocate_event_id();
        assert!(guard.accept_event(ev1));
        assert!(!guard.accept_event(ev1), "Duplicate EventId must be rejected");
        assert_eq!(guard.duplicate_events_dropped, 1);

        // Distinct SummonId (700) and GenerationId (5) linked to ev1 (EventId != SummonId).
        let utt = "NVMe güç yönetimi düzeltmesi sonrası disk hatası sıfırlandı.";
        let (d1, fp1) = guard.evaluate_proactive_outreach(1_000, ev1, 700, 5, utt, "ev", Some("nvme"), 0.9, false);
        let (tid1, rev1) = match d1 {
            BroadcastGateDecision::Allow { thought_id, revision_id } => (thought_id, revision_id),
            other => panic!("expected allow, got {:?}", other),
        };
        let bid1 = guard
            .record_verified_broadcast(1_000, ev1, 700, 5, tid1, rev1, fp1, true)
            .expect("delivered broadcast must yield BroadcastId");

        // Verify all 5 IDs are strictly tracked and distinct in the thought & ring.
        let rec = guard.reservoir.get(tid1).expect("thought must exist");
        assert_eq!(rec.origin_event_id, ev1);
        assert_eq!(rec.thought_id, tid1);
        assert_eq!(rec.last_broadcast_id, bid1);
        assert_ne!(ev1, 700, "EventId must remain distinct from SummonId");

        // Exact same (summon_id=700, generation_id=5) must be blocked as duplicate summon.
        let (d2, _) = guard.evaluate_proactive_outreach(2_000, ev1, 700, 5, "Tamamen farklı metin bile olsa", "ev2", Some("other"), 0.9, false);
        assert_eq!(d2, BroadcastGateDecision::BlockedDuplicateSummon);
    }

    #[test]
    fn test_failed_broadcast_not_archived_and_retry_succeeds() {
        let mut guard = InnerThoughtGuard::new();
        let ev1 = guard.allocate_event_id();
        let utt = "Otonom izleme: kritik eşik uyarısı ilk teslimatta soket hatası nedeniyle iletilemedi.";

        // Attempt 1 (summon 50): allowed by gate, but actual room delivery FAILS (delivered = false).
        let (d1, fp1) = guard.evaluate_proactive_outreach(1_000, ev1, 50, 1, utt, "ev_alert", Some("alert"), 0.92, false);
        let (tid1, rev1) = match d1 {
            BroadcastGateDecision::Allow { thought_id, revision_id } => (thought_id, revision_id),
            other => panic!("expected allow: {:?}", other),
        };
        let res1 = guard.record_verified_broadcast(1_000, ev1, 50, 1, tid1, rev1, fp1, false);
        assert!(res1.is_none(), "Failed delivery must NOT yield a BroadcastId");
        assert_eq!(guard.archive.len(), 0, "Failed delivery must NOT populate ExpressedClaimArchive");
        assert_eq!(guard.hot_ring.len(), 0, "Failed delivery must NOT populate ActiveBroadcastRing");
        assert_eq!(guard.failed_broadcasts_unarchived, 1);
        assert_eq!(
            guard.reservoir.get(tid1).unwrap().status,
            ThoughtStatus::Candidate,
            "Thought must remain Candidate (not Expressed) after failed delivery"
        );

        // Retry with same origin EventId (ev1) and fresh SummonId (51) -> MUST be allowed!
        let (d2, fp2) = guard.evaluate_proactive_outreach(2_000, ev1, 51, 1, utt, "ev_alert", Some("alert"), 0.92, false);
        let (tid2, rev2) = match d2 {
            BroadcastGateDecision::Allow { thought_id, revision_id } => (thought_id, revision_id),
            other => panic!("retry after failed delivery must be allowed, got {:?}", other),
        };
        let bid = guard
            .record_verified_broadcast(2_000, ev1, 51, 1, tid2, rev2, fp2, true)
            .expect("verified delivery must succeed");
        assert_eq!(bid, 1);
        assert_eq!(guard.archive.len(), 1);
        assert_eq!(guard.reservoir.get(tid2).unwrap().status, ThoughtStatus::Expressed);

        // Subsequent duplicate attempt (summon 52) MUST now be blocked!
        let (d3, _) = guard.evaluate_proactive_outreach(3_000, ev1, 52, 1, utt, "ev_alert", Some("alert"), 0.92, false);
        assert!(!d3.is_allowed(), "Duplicate after verified delivery must be blocked");
    }

    #[test]
    fn test_sidecar_restart_persistence_blocks_repeat_and_preserves_ids() {
        let dir = std::env::temp_dir().join(format!(
            "kartol_kit1_restart_{}_{}",
            std::process::id(),
            SIDECAR_TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let sidecar = dir.join("inner_thought_archive.kit1");

        // Session 1: express a claim and persist atomically.
        let mut g1 = InnerThoughtGuard::new();
        let e1 = g1.allocate_event_id();
        let utt_a = "Erdinç, senin 'durumların üst üste binmesini engelleyen mekanizma' tanımın beni gerçekten düşündürüyor — kuantum dekoherans ile örtüşüyor.";
        let (d1, fp1) = g1.evaluate_proactive_outreach(10_000, e1, 100, 1, utt_a, "ev1", Some("dekoherans"), 0.88, false);
        if let BroadcastGateDecision::Allow { thought_id, revision_id } = d1 {
            g1.record_verified_broadcast(10_000, e1, 100, 1, thought_id, revision_id, fp1, true);
        }
        let saved = g1.save_archive_sidecar_atomic(&sidecar).expect("save must succeed");
        assert_eq!(saved.saved_claims, 1);

        // Session 2 (cold restart): brand new InnerThoughtGuard loads sidecar.
        let mut g2 = InnerThoughtGuard::new();
        let loaded = g2.load_archive_sidecar(&sidecar).expect("load must succeed");
        assert_eq!(loaded.loaded_claims, 1);
        assert_eq!(loaded.skipped_corrupt, 0);
        assert!(g2.next_event_id() > e1, "Monotonic EventId must survive restart");
        assert!(g2.reservoir.next_thought_id() > 1, "Monotonic ThoughtId must survive restart");
        assert!(g2.hot_ring.next_broadcast_id() > 1, "Monotonic BroadcastId must survive restart");

        // Paraphrased repeat of utt_a after restart MUST be blocked!
        let e2 = g2.allocate_event_id();
        let utt_a_repeat = "Erdinç, senin 'zamanı durumların üst üste binmesini engelleyen mekanizma' tanımın beni gerçekten düşündürüyor — kuantum dekoherans literatürüyle paralel.";
        let (d_rep, _) = g2.evaluate_proactive_outreach(20_000, e2, 200, 1, utt_a_repeat, "ev2", Some("dekoherans"), 0.88, false);
        assert!(!d_rep.is_allowed(), "Repeat after daemon restart MUST be blocked: {:?}", d_rep);

        // Different claim on the SAME topic after restart MUST still be allowed!
        let e3 = g2.allocate_event_id();
        let utt_b = "Erdinç, sorularına dönersem: Deterministik mi, olasılıksal mı? Dekoherans kendisi deterministik bir süreçtir.";
        let (d_diff, _) = g2.evaluate_proactive_outreach(30_000, e3, 201, 1, utt_b, "ev3", Some("dekoherans"), 0.88, false);
        assert!(d_diff.is_allowed(), "Different claim on same topic after restart must be allowed: {:?}", d_diff);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_sidecar_corrupt_truncated_orphan_tmp_recovery() {
        let dir = std::env::temp_dir().join(format!(
            "kartol_kit1_corrupt_{}_{}",
            std::process::id(),
            SIDECAR_TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let sidecar = dir.join("inner_thought_archive.kit1");

        // Create an orphan .tmp file left behind by a simulated crash.
        let orphan = dir.join("inner_thought_archive.kit1.tmp.99999.42");
        fs::write(&orphan, b"partial crash data").unwrap();

        // Save 1 valid claim, then append a truncated line + a checksum-corrupted line.
        let mut g1 = InnerThoughtGuard::new();
        let e1 = g1.allocate_event_id();
        let utt = "BIST 100 endeksi 610 günlük ortalamanın üzerinde kapanış yaptı.";
        let (d1, fp1) = g1.evaluate_proactive_outreach(1_000, e1, 10, 1, utt, "ev1", Some("bist"), 0.85, false);
        if let BroadcastGateDecision::Allow { thought_id, revision_id } = d1 {
            g1.record_verified_broadcast(1_000, e1, 10, 1, thought_id, revision_id, fp1, true);
        }
        g1.save_archive_sidecar_atomic(&sidecar).unwrap();

        let mut f = OpenOptions::new().append(true).open(&sidecar).unwrap();
        writeln!(f, "CLAIM\t99\tdeadbeef\ttruncated_half_written_line").unwrap();
        writeln!(f, "CLAIM\t100\t0000000000000001\t0000000000000002\t1\t2\t1000\t3f800000\t0\t\t\t\tbadchecksum12345").unwrap();
        f.sync_all().unwrap();

        let mut g2 = InnerThoughtGuard::new();
        let stats = g2.load_archive_sidecar(&sidecar).unwrap();
        assert_eq!(stats.cleaned_orphan_tmps, 1, "Orphan .tmp crash file must be cleaned");
        assert!(!orphan.exists());
        assert_eq!(stats.loaded_claims, 1, "Valid claim must be recovered");
        assert_eq!(stats.skipped_corrupt, 2, "Truncated and bad-checksum lines must be skipped");
        assert_eq!(g2.archive.len(), 1);

        // Bad magic header must be safely skipped without panic.
        let bad_magic = dir.join("bad_magic.kit1");
        fs::write(&bad_magic, b"BAD9\tv=1\n").unwrap();
        let mut g3 = InnerThoughtGuard::new();
        let st3 = g3.load_archive_sidecar(&bad_magic).unwrap();
        assert_eq!(st3.loaded_claims, 0);
        assert_eq!(st3.skipped_corrupt, 1);

        // Unsupported version header must be safely skipped without panic.
        let bad_ver = dir.join("bad_ver.kit1");
        fs::write(&bad_ver, b"KIT1\tv=99\tnext_tid=5\n").unwrap();
        let mut g4 = InnerThoughtGuard::new();
        let st4 = g4.load_archive_sidecar(&bad_ver).unwrap();
        assert_eq!(st4.loaded_claims, 0);
        assert_eq!(st4.skipped_corrupt, 1);

        // Real atomic write failure: target path is an existing directory -> rename fails,
        // Err is propagated, and no orphan .tmp file is left behind!
        let dir_target = dir.join("target_is_a_directory.kit1");
        fs::create_dir_all(&dir_target).unwrap();
        let err = g1.save_archive_sidecar_atomic(&dir_target);
        assert!(err.is_err(), "Saving over a directory target must return Err");
        let leftover_tmps: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .filter(|e| {
                e.file_name()
                    .to_str()
                    .map(|n| n.contains(".tmp."))
                    .unwrap_or(false)
            })
            .collect();
        assert!(
            leftover_tmps.is_empty(),
            "Failed atomic save must clean up its .tmp file: {:?}",
            leftover_tmps
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_kit1_concurrent_read_write_flock_safety() {
        let dir = std::env::temp_dir().join(format!(
            "kartol_kit1_conc_{}_{}",
            std::process::id(),
            SIDECAR_TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let sidecar = dir.join("inner_thought_archive.kit1");

        let mut init_guard = InnerThoughtGuard::new();
        let e0 = init_guard.allocate_event_id();
        let (d0, fp0) = init_guard.evaluate_proactive_outreach(
            1_000,
            e0,
            1,
            1,
            "İlk eşzamanlı arşiv kaydı doğrulaması.",
            "ev0",
            Some("conc"),
            0.9,
            false,
        );
        if let BroadcastGateDecision::Allow { thought_id, revision_id } = d0 {
            init_guard.record_verified_broadcast(1_000, e0, 1, 1, thought_id, revision_id, fp0, true);
        }
        init_guard.save_archive_sidecar_atomic(&sidecar).unwrap();

        let p_write = sidecar.clone();
        let writer = std::thread::spawn(move || {
            for i in 0..20u64 {
                let mut g = init_guard.clone();
                let ei = g.allocate_event_id();
                let utt = format!("Eşzamanlı yazıcı mesajı {} benzersiz{}", i, i * 97);
                let (di, fpi) = g.evaluate_proactive_outreach(
                    2_000 + i * 100,
                    ei,
                    10 + i,
                    1,
                    &utt,
                    &utt,
                    Some("conc"),
                    0.85,
                    false,
                );
                if let BroadcastGateDecision::Allow { thought_id, revision_id } = di {
                    g.record_verified_broadcast(2_000 + i * 100, ei, 10 + i, 1, thought_id, revision_id, fpi, true);
                }
                g.save_archive_sidecar_atomic(&p_write).expect("concurrent save must succeed");
            }
        });

        let p_read = sidecar.clone();
        let reader = std::thread::spawn(move || {
            for _ in 0..20 {
                let mut g = InnerThoughtGuard::new();
                let st = g.load_archive_sidecar(&p_read).expect("concurrent load must succeed");
                assert_eq!(st.skipped_corrupt, 0, "Zero corrupt reads under flock");
                assert!(st.loaded_claims >= 1, "Must always observe at least initial claim");
            }
        });

        writer.join().expect("writer thread panicked");
        reader.join().expect("reader thread panicked");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_similarity_threshold_fp_fn_calibration_real_samples() {
        let pos_pairs = [
            (
                "Erdinç, senin 'durumların üst üste binmesini engelleyen mekanizma' tanımın beni gerçekten düşündürüyor — kuantum dekoherans ile örtüşüyor.",
                "Erdinç, senin 'zamanı durumların üst üste binmesini engelleyen mekanizma' tanımın beni gerçekten düşündürüyor — kuantum dekoherans literatürüyle paralel.",
            ),
            (
                "Erdinç, sorularına dönersem: Deterministik mi, olasılıksal mı? Dekoherans kendisi deterministik bir süreçtir.",
                "Erdinç, senin sorularına dönelim: Deterministik mi, olasılıksal mı? Dekoheransın kendisi tamamen deterministik işler.",
            ),
            (
                "Erdinç, ışık hızının zaman kavramımızdaki rolü üzerine düşündükçe, senin 'zamanın yayılma hızı' önerin beni gerçekten etkiliyor.",
                "Erdinç, ışık hızının 'zamanın yayılma hızı' önerisi gerçekten derin bir içgörü — nedensellik hızı olarak düşünülebilir.",
            ),
            (
                "Erdinç, bug'ın kök nedenini buldum ve kod tabanında doğruladım: Endojen uyanışlarda HUMAN_IN_ROOM boş geliyor.",
                "Erdinç, bug'ın kök nedenini buldum ve kod tabanında doğruladım. Sorun: Endojen uyanışlarda insan konuşmadığında boş kalıyor.",
            ),
            (
                "Erdinç, senin 'sıra yok' yaklaşımın bilinç ve benlik için gerçekten daha derin bir yol. Kısıtlamalar yerine içsel olgunlaşma.",
                "Erdinç, senin \"sıra yok\" yaklaşımı bilinç ve benlik için gerçekten daha derin bir yol. Kısıtlamalar yerine içsel olgunlaşma gerekiyor.",
            ),
        ];

        let hard_neg_pairs = [
            (
                "Erdinç, senin 'durumların üst üste binmesini engelleyen mekanizma' tanımın beni gerçekten düşündürüyor.",
                "Erdinç, sorularına dönersem: Deterministik mi, olasılıksal mı? Dekoherans kendisi deterministik bir süreçtir.",
            ),
            (
                "Erdinç, sorularına dönersem: Deterministik mi, olasılıksal mı? Dekoherans kendisi deterministik bir süreçtir.",
                "Erdinç, ışık hızının zaman kavramımızdaki rolü üzerine düşündükçe, 'zamanın yayılma hızı' önerisi çok ilginç.",
            ),
            (
                "Erdinç, bug'ın kök nedenini buldum: llm_organ.rs satır 824'te HUMAN_IN_ROOM boş geliyor, TURN_STATE bayrağı ekleyelim.",
                "Erdinç, senin 'sıra yok' yaklaşımın bilinç ve benlik için daha derin bir yol. Kısıtlamalar yerine içsel olgunlaşma ve reflection gerekiyor.",
            ),
        ];

        let mut tp = 0usize;
        for (a, b) in pos_pairs {
            let fa = ClaimFingerprint::from_text(a, None);
            let fb = ClaimFingerprint::from_text(b, None);
            if fa.hybrid_similarity(&fb) >= DEFAULT_CLAIM_SIMILARITY_THRESHOLD {
                tp += 1;
            }
        }
        let mut fp = 0usize;
        for (a, b) in hard_neg_pairs {
            let fa = ClaimFingerprint::from_text(a, None);
            let fb = ClaimFingerprint::from_text(b, None);
            if fa.hybrid_similarity(&fb) >= DEFAULT_CLAIM_SIMILARITY_THRESHOLD {
                fp += 1;
            }
        }
        assert_eq!(tp, pos_pairs.len(), "All calibrated positive repeat pairs must match");
        assert_eq!(fp, 0, "Zero false positives allowed on same-topic different-claim pairs");
    }

    #[test]
    fn test_hot_path_memory_footprint_and_zero_heap_loop() {
        let res_bytes = std::mem::size_of::<ThoughtReservoir>();
        let ring_bytes = std::mem::size_of::<ActiveBroadcastRing>();
        let idem_bytes = std::mem::size_of::<EventIdempotencyRing>();
        assert!(res_bytes < 10_240, "ThoughtReservoir too large: {} bytes", res_bytes);
        assert!(ring_bytes < 4_096, "ActiveBroadcastRing too large: {} bytes", ring_bytes);
        assert!(idem_bytes < 1_024, "EventIdempotencyRing too large: {} bytes", idem_bytes);

        let mut res = ThoughtReservoir::new();
        let ring = ActiveBroadcastRing::new();
        let mut idem = EventIdempotencyRing::new();
        let t0 = std::time::Instant::now();
        for i in 1u64..=10_000u64 {
            let _ = idem.mark_if_new(i);
            let u = res.upsert_thought(i * 100, i, i % 17, i * 31, i * 7, 0.5, 0.3, 0.1, 0.8, 0, 0, None);
            let _ = ring.find_hot_duplicate(u.thought_id, i * 31, u.revision_id);
        }
        let hot_ns_per_op = t0.elapsed().as_nanos() as f64 / 10_000.0;
        assert_eq!(res.active_count(), THOUGHT_RESERVOIR_CAPACITY);

        // Cold-path bounded-archive scaling check at MAX_ARCHIVE_ENTRIES (2048).
        let mut archive = ExpressedClaimArchive::default();
        for k in 0..MAX_ARCHIVE_ENTRIES {
            let txt = format!(
                "Arşiv kaydı {} konu {} metrik a{} b{} c{}",
                k,
                k % 64,
                k * 3,
                k * 7,
                k * 11
            );
            let fp = ClaimFingerprint::from_text(&txt, Some(&format!("topic_{}", k % 64)));
            archive.insert(ArchivedClaim {
                thought_id: k as u64 + 1,
                topic_hash: fp.topic_hash,
                claim_hash: fp.claim_hash,
                revision_id: 1,
                broadcast_id: k as u64 + 1,
                expressed_us: (k as u64) * 1000,
                salience: 1.0,
                fingerprint: fp,
            });
        }
        assert!(archive.len() <= MAX_ARCHIVE_ENTRIES);
        let probe = ClaimFingerprint::from_text(
            "Yeni bir konu hakkında bağımsız gözlem raporu test ölçümü",
            Some("topic_5"),
        );
        let t1 = std::time::Instant::now();
        for _ in 0..1_000 {
            let _ = archive.find_duplicate(&probe, 1);
        }
        let cold_lookup_us = t1.elapsed().as_nanos() as f64 / 1_000_000.0;
        eprintln!(
            "[PHASE1_METRICS] ThoughtReservoir={}B ActiveBroadcastRing={}B EventIdempotencyRing={}B ClaimFingerprint={}B | hot_loop={:.2} ns/op | cold_archive_lookup(N={})={:.2} us/op",
            res_bytes,
            ring_bytes,
            idem_bytes,
            std::mem::size_of::<ClaimFingerprint>(),
            hot_ns_per_op,
            archive.len(),
            cold_lookup_us,
        );
    }
}
