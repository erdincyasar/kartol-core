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

// ---------------------------------------------------------------------------
// KRTLCHK2: pure-Rust little-endian binary codec (cold path only; zero-heap
// hot loops are untouched). No external crates — std + to_le_bytes only.
// ---------------------------------------------------------------------------

fn put_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_bool(out: &mut Vec<u8>, v: bool) {
    out.push(if v { 1u8 } else { 0u8 });
}

fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_bits().to_le_bytes());
}

fn get_u8(bytes: &[u8], cur: &mut usize) -> Result<u8, &'static str> {
    if *cur + 1 > bytes.len() {
        return Err("truncated");
    }
    let v = bytes[*cur];
    *cur += 1;
    Ok(v)
}

fn get_u32(bytes: &[u8], cur: &mut usize) -> Result<u32, &'static str> {
    if *cur + 4 > bytes.len() {
        return Err("truncated");
    }
    let mut b = [0u8; 4];
    b.copy_from_slice(&bytes[*cur..*cur + 4]);
    *cur += 4;
    Ok(u32::from_le_bytes(b))
}

fn get_u64(bytes: &[u8], cur: &mut usize) -> Result<u64, &'static str> {
    if *cur + 8 > bytes.len() {
        return Err("truncated");
    }
    let mut b = [0u8; 8];
    b.copy_from_slice(&bytes[*cur..*cur + 8]);
    *cur += 8;
    Ok(u64::from_le_bytes(b))
}

fn get_bool(bytes: &[u8], cur: &mut usize) -> Result<bool, &'static str> {
    let v = get_u8(bytes, cur)?;
    Ok(v != 0)
}

fn get_f32(bytes: &[u8], cur: &mut usize) -> Result<f32, &'static str> {
    Ok(f32::from_bits(get_u32(bytes, cur)?))
}

fn get_action_kind(bytes: &[u8], cur: &mut usize) -> Result<ActionKind, &'static str> {
    match get_u8(bytes, cur)? {
        0 => Ok(ActionKind::SelfWrite),
        1 => Ok(ActionKind::SaccadeInspect),
        2 => Ok(ActionKind::VocalProbe),
        _ => Err("invalid enum tag"),
    }
}

impl SensoryLexicon {
    /// Serialize all 64 slots in fixed little-endian layout (cold path).
    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        for s in self.slots.iter() {
            out.extend_from_slice(&s.label);
            put_u8(out, s.len);
            put_u32(out, s.mask);
            put_u64(out, s.last_t_us);
            put_u64(out, s.hits);
        }
    }

    /// Deserialize from `bytes` starting at `cursor`; `Err("truncated")` on short buffers.
    pub fn decode_binary(bytes: &[u8], cursor: &mut usize) -> Result<Self, &'static str> {
        let mut lex = SensoryLexicon::new();
        for s in lex.slots.iter_mut() {
            if *cursor + SYMBOL_BYTES > bytes.len() {
                return Err("truncated");
            }
            s.label.copy_from_slice(&bytes[*cursor..*cursor + SYMBOL_BYTES]);
            *cursor += SYMBOL_BYTES;
            s.len = get_u8(bytes, cursor)?;
            s.mask = get_u32(bytes, cursor)?;
            s.last_t_us = get_u64(bytes, cursor)?;
            s.hits = get_u64(bytes, cursor)?;
        }
        Ok(lex)
    }
}

impl ContingencyTracker {
    /// Serialize traces + channel stats in fixed little-endian layout (cold path).
    pub fn encode_binary(&self, out: &mut Vec<u8>) {
        for tr in self.traces.iter() {
            put_bool(out, tr.active);
            put_u8(out, tr.kind as u8);
            put_u64(out, tr.t_us);
            put_u64(out, tr.responded_mask);
        }
        for ch in self.channels.iter() {
            for &t in ch.trials.iter() {
                put_u32(out, t);
            }
            for &h in ch.hits.iter() {
                put_u32(out, h);
            }
            put_u32(out, ch.bg_events);
            put_u32(out, ch.bg_windows);
            put_f32(out, ch.mean_latency_ms);
            put_f32(out, ch.novelty_ema);
            put_u64(out, ch.last_payload_sig);
            put_bool(out, ch.has_payload);
            put_u32(out, ch.total_events);
        }
    }

    /// Deserialize from `bytes` starting at `cursor`; `Err("truncated")` / `Err("invalid enum tag")`.
    pub fn decode_binary(bytes: &[u8], cursor: &mut usize) -> Result<Self, &'static str> {
        let mut t = ContingencyTracker::new();
        for tr in t.traces.iter_mut() {
            tr.active = get_bool(bytes, cursor)?;
            tr.kind = get_action_kind(bytes, cursor)?;
            tr.t_us = get_u64(bytes, cursor)?;
            tr.responded_mask = get_u64(bytes, cursor)?;
        }
        for ch in t.channels.iter_mut() {
            for dst in ch.trials.iter_mut() {
                *dst = get_u32(bytes, cursor)?;
            }
            for dst in ch.hits.iter_mut() {
                *dst = get_u32(bytes, cursor)?;
            }
            ch.bg_events = get_u32(bytes, cursor)?;
            ch.bg_windows = get_u32(bytes, cursor)?;
            ch.mean_latency_ms = get_f32(bytes, cursor)?;
            ch.novelty_ema = get_f32(bytes, cursor)?;
            ch.last_payload_sig = get_u64(bytes, cursor)?;
            ch.has_payload = get_bool(bytes, cursor)?;
            ch.total_events = get_u32(bytes, cursor)?;
        }
        Ok(t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_contingency_tracker_binary_roundtrip() {
        let mut t = ContingencyTracker::new();
        t.record_action(ActionKind::SelfWrite, 1_000);
        t.record_action(ActionKind::VocalProbe, 2_000);
        t.observe_sensory(3, 3_000, 0xAA);
        t.observe_sensory(3, 50_000, 0xBB);
        t.observe_sensory(7, 60_000, 0xCC);
        t.tick_background_window();
        t.expire_due(CONTINGENCY_WINDOW_US + 1);

        let mut buf = Vec::new();
        t.encode_binary(&mut buf);
        let mut cur = 0usize;
        let d = ContingencyTracker::decode_binary(&buf, &mut cur).expect("decode");
        assert_eq!(cur, buf.len());

        for ch in 0..MAX_CHANNELS {
            let a = t.stats(ch).unwrap();
            let b = d.stats(ch).unwrap();
            assert_eq!(a.trials, b.trials);
            assert_eq!(a.hits, b.hits);
            assert_eq!(a.bg_events, b.bg_events);
            assert_eq!(a.bg_windows, b.bg_windows);
            assert_eq!(a.mean_latency_ms.to_bits(), b.mean_latency_ms.to_bits());
            assert_eq!(a.novelty_ema.to_bits(), b.novelty_ema.to_bits());
            assert_eq!(a.last_payload_sig, b.last_payload_sig);
            assert_eq!(a.has_payload, b.has_payload);
            assert_eq!(a.total_events, b.total_events);
        }

        let mut cur = 0usize;
        assert!(ContingencyTracker::decode_binary(&buf[..buf.len() - 1], &mut cur).is_err());
    }

    #[test]
    fn test_sensory_lexicon_binary_roundtrip() {
        let mut lex = SensoryLexicon::new();
        lex.bind(0, b"input_node_0", 0x0000_0080, 1_000);
        lex.bind(1, b"watchdog", 0x0000_0002, 2_000);
        lex.bind(63, b"deep_slot", 0xFFFF_FFFF, 3_000);

        let mut buf = Vec::new();
        lex.encode_binary(&mut buf);
        let mut cur = 0usize;
        let d = SensoryLexicon::decode_binary(&buf, &mut cur).expect("decode");
        assert_eq!(cur, buf.len());

        for i in 0..LEXICON_SLOTS {
            assert_eq!(lex.slots[i].label, d.slots[i].label);
            assert_eq!(lex.slots[i].len, d.slots[i].len);
            assert_eq!(lex.slots[i].mask, d.slots[i].mask);
            assert_eq!(lex.slots[i].last_t_us, d.slots[i].last_t_us);
            assert_eq!(lex.slots[i].hits, d.slots[i].hits);
        }

        let mut cur = 0usize;
        assert!(SensoryLexicon::decode_binary(&buf[..buf.len() - 1], &mut cur).is_err());
    }
}
