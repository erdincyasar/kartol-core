//! Inside-Out Brain: Corollary Discharge, Causal Contingency Tracking
//! (Self / Object / Social-Other emergence), and Zero-Heap Symbol Grounding.

pub const LEXICON_SLOTS: usize = 64;
pub const SYMBOL_BYTES: usize = 128;

/// A single grounded sensory symbol bound to a sensory neuron slot.
#[derive(Clone, Copy, Debug)]
pub struct SensorySymbol {
    pub label: [u8; SYMBOL_BYTES],
    pub len: u8,
    pub mask: u32,
    pub last_t_us: u64,
    pub hits: u64,
}

impl Default for SensorySymbol {
    fn default() -> Self {
        SensorySymbol {
            label: [0u8; SYMBOL_BYTES],
            len: 0,
            mask: 0,
            last_t_us: 0,
            hits: 0,
        }
    }
}

/// Zero-heap bidirectional sensory lexicon (`64 slots x 128 bytes`).
pub struct SensoryLexicon {
    pub slots: [SensorySymbol; LEXICON_SLOTS],
}

impl Default for SensoryLexicon {
    fn default() -> Self {
        Self::new()
    }
}

impl SensoryLexicon {
    pub fn new() -> Self {
        SensoryLexicon {
            slots: [SensorySymbol::default(); LEXICON_SLOTS],
        }
    }

    /// Bind raw label bytes and inotify mask to a sensory neuron slot without heap allocation.
    pub fn bind(&mut self, slot: usize, name_bytes: &[u8], mask: u32, now_us: u64) {
        if slot >= LEXICON_SLOTS {
            return;
        }
        let s = &mut self.slots[slot];
        let mut copy_len = name_bytes.len().min(SYMBOL_BYTES);
        // Ensure valid UTF-8 boundary when truncating.
        while copy_len > 0 && core::str::from_utf8(&name_bytes[..copy_len]).is_err() {
            copy_len -= 1;
        }
        s.label[..copy_len].copy_from_slice(&name_bytes[..copy_len]);
        s.len = copy_len as u8;
        s.mask = mask;
        s.last_t_us = now_us;
        s.hits = s.hits.saturating_add(1);
    }

    /// Return the grounded UTF-8 label string for a slot (empty if unbound).
    #[inline]
    pub fn label_str(&self, slot: usize) -> &str {
        if slot >= LEXICON_SLOTS {
            return "";
        }
        let s = &self.slots[slot];
        let n = (s.len as usize).min(SYMBOL_BYTES);
        core::str::from_utf8(&s.label[..n]).unwrap_or("")
    }
}

/// Endogenous action categories emitting a corollary discharge trace.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ActionKind {
    SelfWrite = 0,
    SaccadeInspect = 1,
    VocalProbe = 2,
}

pub const N_ACTION_KINDS: usize = 3;
pub const MAX_CHANNELS: usize = 64;
pub const CONTINGENCY_WINDOW_US: u64 = 1_000_000;
const MAX_EFF_TRACES: usize = 16;

#[derive(Clone, Copy, Debug)]
struct EffTrace {
    active: bool,
    kind: ActionKind,
    t_us: u64,
    responded_mask: u64,
}

impl Default for EffTrace {
    fn default() -> Self {
        EffTrace {
            active: false,
            kind: ActionKind::SelfWrite,
            t_us: 0,
            responded_mask: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ChannelStats {
    pub trials: [u32; N_ACTION_KINDS],
    pub hits: [u32; N_ACTION_KINDS],
    pub bg_events: u32,
    pub bg_windows: u32,
    pub mean_latency_ms: f32,
    pub novelty_ema: f32,
    pub last_payload_sig: u64,
    pub has_payload: bool,
    pub total_events: u32,
}

/// Continuous contingency profile separating Self, Object, and Social-Other.
#[derive(Clone, Copy, Debug, Default)]
pub struct ContingencyProfile {
    pub self_score: f32,
    pub object_score: f32,
    pub agency_score: f32,
    pub vocal_contingency: f32,
}

/// Zero-heap Inside-Out causal contingency tracker over up to 64 channels.
pub struct ContingencyTracker {
    traces: [EffTrace; MAX_EFF_TRACES],
    channels: [ChannelStats; MAX_CHANNELS],
}

impl Default for ContingencyTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ContingencyTracker {
    pub fn new() -> Self {
        ContingencyTracker {
            traces: [EffTrace::default(); MAX_EFF_TRACES],
            channels: [ChannelStats::default(); MAX_CHANNELS],
        }
    }

    /// Record an outgoing action's corollary discharge at `now_us`.
    pub fn record_action(&mut self, kind: ActionKind, now_us: u64) {
        self.expire_due(now_us);
        // Place into first inactive slot (or overwrite oldest if full).
        let mut target_idx = 0usize;
        let mut oldest_t = u64::MAX;
        let mut found_free = false;
        for (idx, tr) in self.traces.iter().enumerate() {
            if !tr.active {
                target_idx = idx;
                found_free = true;
                break;
            }
            if tr.t_us < oldest_t {
                oldest_t = tr.t_us;
                target_idx = idx;
            }
        }
        if !found_free {
            self.finalize_trace(target_idx);
        }
        self.traces[target_idx] = EffTrace {
            active: true,
            kind,
            t_us: now_us,
            responded_mask: 0,
        };
    }

    fn finalize_trace(&mut self, idx: usize) {
        let tr = self.traces[idx];
        if !tr.active {
            return;
        }
        let k = tr.kind as usize;
        for ch in 0..MAX_CHANNELS {
            self.channels[ch].trials[k] = self.channels[ch].trials[k].saturating_add(1);
            if (tr.responded_mask & (1u64 << ch)) != 0 {
                self.channels[ch].hits[k] = self.channels[ch].hits[k].saturating_add(1);
            }
        }
        self.traces[idx].active = false;
    }

    /// Close all action windows whose `CONTINGENCY_WINDOW_US` has elapsed by `now_us`.
    pub fn expire_due(&mut self, now_us: u64) {
        for idx in 0..MAX_EFF_TRACES {
            let tr = self.traces[idx];
            if tr.active && now_us.saturating_sub(tr.t_us) >= CONTINGENCY_WINDOW_US {
                self.finalize_trace(idx);
            }
        }
    }

    /// Advance background-window denominator across all channels when no action is probing.
    pub fn tick_background_window(&mut self) {
        for ch in 0..MAX_CHANNELS {
            self.channels[ch].bg_windows = self.channels[ch].bg_windows.saturating_add(1);
        }
    }

    /// Observe an incoming sensory event on `channel` at `now_us` with payload hash `payload_sig`.
    pub fn observe_sensory(&mut self, channel: usize, now_us: u64, payload_sig: u64) {
        if channel >= MAX_CHANNELS {
            return;
        }
        self.expire_due(now_us);

        let st = &mut self.channels[channel];
        if st.has_payload {
            let diff = if payload_sig != st.last_payload_sig {
                1.0
            } else {
                0.0
            };
            st.novelty_ema = 0.85 * st.novelty_ema + 0.15 * diff;
        } else {
            st.has_payload = true;
        }
        st.last_payload_sig = payload_sig;
        st.total_events = st.total_events.saturating_add(1);

        let mut matched_any = false;
        let mut min_lat_ms = f32::MAX;
        for tr in self.traces.iter_mut() {
            if tr.active && now_us >= tr.t_us && (now_us - tr.t_us) < CONTINGENCY_WINDOW_US {
                tr.responded_mask |= 1u64 << channel;
                let lat_ms = (now_us - tr.t_us) as f32 / 1000.0;
                if lat_ms < min_lat_ms {
                    min_lat_ms = lat_ms;
                }
                matched_any = true;
            }
        }

        if matched_any {
            if st.total_events == 1 || st.mean_latency_ms == 0.0 {
                st.mean_latency_ms = min_lat_ms;
            } else {
                st.mean_latency_ms = 0.8 * st.mean_latency_ms + 0.2 * min_lat_ms;
            }
        } else {
            st.bg_events = st.bg_events.saturating_add(1);
        }
    }

    /// Compute continuous Self / Object / Social-Other scores from local contingency stats.
    pub fn profile(&self, channel: usize) -> ContingencyProfile {
        if channel >= MAX_CHANNELS {
            return ContingencyProfile::default();
        }
        let st = &self.channels[channel];
        let p_bg = (st.bg_events as f32 / st.bg_windows.max(1) as f32).min(1.0);

        let mut p_act = [0.0f32; N_ACTION_KINDS];
        let mut c_max = 0.0f32;
        for a in 0..N_ACTION_KINDS {
            p_act[a] = st.hits[a] as f32 / st.trials[a].max(1) as f32;
            let c_a = (p_act[a] - p_bg).max(0.0);
            if c_a > c_max {
                c_max = c_a;
            }
        }
        let c_vocal = (p_act[ActionKind::VocalProbe as usize] - p_bg).max(0.0);

        let k_echo =
            c_max * (-st.mean_latency_ms / 15.0).exp() * (-st.novelty_ema * 4.0).exp();
        let l_social = 1.0 - (-st.mean_latency_ms / 25.0).exp();

        let self_score = k_echo.clamp(0.0, 1.0);
        let agency_score =
            (c_vocal * l_social * (0.25 + 0.75 * st.novelty_ema)).clamp(0.0, 1.0);
        let object_score = ((1.0 - self_score) * (1.0 - c_vocal)).clamp(0.0, 1.0);

        ContingencyProfile {
            self_score,
            object_score,
            agency_score,
            vocal_contingency: c_vocal,
        }
    }

    /// Access raw channel statistics (zero allocation).
    #[inline]
    pub fn stats(&self, channel: usize) -> Option<&ChannelStats> {
        self.channels.get(channel)
    }
}
