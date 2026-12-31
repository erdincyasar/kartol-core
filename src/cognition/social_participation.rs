//! Phase 22 Step 2 (ADR v2 Phase 2) — Zero-Heap Autonomous Social Participation Layer.
//!
//! Evaluates seven social communication actions (`OBSERVE`, `THINK`, `WAIT`,
//! `BACKCHANNEL`, `CONTRIBUTE`, `QUESTION`, `INTERRUPT`) via a two-stage,
//! Boundary-7-compliant mechanism:
//!
//! 1. **Stage 1 — First-class silence + continuous utility competition:**
//!    `OBSERVE` and `WAIT` compete with genuine positive conservation/deferral
//!    utilities (`V_silent`), never as leftover zeros. A max-subtracted
//!    temperature softmax computes `probs[0..7]`.
//! 2. **Stage 2 — Adaptive activation threshold (`θ_speak` / `θ_interrupt`):**
//!    Even if an outreach action wins softmax, it must clear its calibrated
//!    utility threshold (`U[winner] >= θ_eff`) AND minimum probability margin;
//!    otherwise it resolves cleanly to silence (`OBSERVE` or `WAIT` by higher
//!    continuous utility).
//!
//! ## Omission ≠ Automatic Negative Feedback
//! Online calibration of `θ_speak` (`[0.25, 0.85]`) explicitly separates
//! [`SocialFeedbackKind::BenignOmission`] (user busy/away/closing remark — `Δθ = 0.0`)
//! from [`SocialFeedbackKind::NegativeValencePushback`] and
//! [`SocialFeedbackKind::UnansweredDirectProbe`].
//!
//! ## Architectural Boundaries Preserved
//! - **Boundary 1:** Never touches `HardwareGovernor` or `bus.serotonin`.
//! - **Boundary 7:** `ActionCore` stays 4 channels; social scores project only
//!   as bounded continuous evidence priors (`[-0.20, +0.20]`) into `ActionSelection`.
//! - **Zero-heap:** Every struct is `Copy` and stack-resident (`< 128 B`).

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cognition::intrinsic_motivation::N_CORE_EVIDENCE;

static SOCIAL_STATE_TMP_NONCE: AtomicU64 = AtomicU64::new(1);

#[inline]
fn social_state_fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct SocialStateLock {
    file: File,
}

impl SocialStateLock {
    fn acquire(path: &Path) -> io::Result<Self> {
        let mut lock_os = path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let lock_path = PathBuf::from(lock_os);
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

impl Drop for SocialStateLock {
    fn drop(&mut self) {
        unsafe {
            let _ = libc::flock(self.file.as_raw_fd(), libc::LOCK_UN);
        }
    }
}

fn fsync_social_parent_dir(path: &Path) -> io::Result<()> {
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

/// Number of social participation actions.
pub const N_SOCIAL_ACTIONS: usize = 7;

pub const THETA_SPEAK_MIN: f32 = 0.25;
pub const THETA_SPEAK_MAX: f32 = 0.85;
pub const THETA_SPEAK_DEFAULT: f32 = 0.45;
pub const THETA_INTERRUPT_DEFAULT: f32 = 0.68;
pub const DEFAULT_MIN_PROB_MARGIN: f32 = 0.18;
pub const DEFAULT_SOCIAL_TEMPERATURE: f32 = 0.45;
pub const MAX_SOCIAL_PRIOR_DELTA: f32 = 0.20;

/// Seven autonomous social communication actions (separate from 4-channel `ActionCore`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SocialAction {
    /// Active decision to stay silent (outreach value insufficient or redundant).
    Observe = 0,
    /// Continue covert reflection / DMN linking before speaking.
    Think = 1,
    /// Valuable thought held while human is busy/speaking until TRP opens.
    Wait = 2,
    /// Ultra-short non-intrusive acknowledgment without taking the floor.
    Backchannel = 3,
    /// Autonomous, novel or meaningfully revised contribution.
    Contribute = 4,
    /// Targeted epistemic question under high self-uncertainty.
    Question = 5,
    /// Urgent intervention (safety / critical alert) overriding floor cost.
    Interrupt = 6,
}

impl SocialAction {
    #[inline]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    pub const fn from_index(i: usize) -> Self {
        match i {
            0 => Self::Observe,
            1 => Self::Think,
            2 => Self::Wait,
            3 => Self::Backchannel,
            4 => Self::Contribute,
            5 => Self::Question,
            6 => Self::Interrupt,
            _ => Self::Observe,
        }
    }

    /// Returns `true` for actions that produce external social output.
    #[inline]
    pub const fn is_outreach(self) -> bool {
        matches!(
            self,
            Self::Backchannel | Self::Contribute | Self::Question | Self::Interrupt
        )
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Observe => "OBSERVE",
            Self::Think => "THINK",
            Self::Wait => "WAIT",
            Self::Backchannel => "BACKCHANNEL",
            Self::Contribute => "CONTRIBUTE",
            Self::Question => "QUESTION",
            Self::Interrupt => "INTERRUPT",
        }
    }
}

/// Conversational floor state of the human peer (shared by text now and STT/TTS in Phase 4).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HumanFloorState {
    Idle = 0,
    Typing = 1,
    Speaking = 2,
    Away = 3,
}

impl Default for HumanFloorState {
    fn default() -> Self {
        Self::Idle
    }
}

/// Continuous cognitive & social inputs to [`SocialParticipationLayer::evaluate`].
/// Every field is clamped internally to `[0.0, 1.0]`. Zero-heap `Copy`.
#[derive(Clone, Copy, Debug)]
pub struct SocialParticipationInputs {
    /// Salience of the active thought / GlobalWorkspaceV2 focus (`0..=1`).
    pub salience: f32,
    /// Novelty / WorldModel PE / Hawkes surprise (`0..=1`).
    pub novelty: f32,
    /// Urgency (alarm, risk, critical discovery, `0..=1`).
    pub urgency: f32,
    /// Calibrated `SelfModel` confidence (`0..=1`).
    pub self_confidence: f32,
    /// `SelfModel` / `WorldModel` epistemic uncertainty (`0..=1`).
    pub self_uncertainty: f32,
    /// `SelfModel` calibration ECE (`0..=1`, raises effective `θ_speak`).
    pub calibration_ece: f32,
    /// Bonus when a thought contradicts or revises an earlier belief (`0..=1`).
    pub contradiction_bonus: f32,
    /// Penalty when the active thought overlaps already-expressed claims (`0..=1`).
    pub redundancy_penalty: f32,
    /// Current floor state of the human peer.
    pub human_floor: HumanFloorState,
    /// Transition-Relevance Place readiness (`0..=1`, 1.0 = natural pause to speak).
    pub trp_readiness: f32,
    /// Backchannel-Relevance Place readiness (`0..=1`).
    pub brp_readiness: f32,
    /// Whether an unexpressed or meaningfully revised `ThoughtRecord` is ready.
    pub has_unexpressed_candidate: bool,
    /// Whether a peer is currently present in the room.
    pub peer_present: bool,
}

impl Default for SocialParticipationInputs {
    fn default() -> Self {
        Self {
            salience: 0.0,
            novelty: 0.0,
            urgency: 0.0,
            self_confidence: 0.5,
            self_uncertainty: 0.3,
            calibration_ece: 0.05,
            contradiction_bonus: 0.0,
            redundancy_penalty: 0.0,
            human_floor: HumanFloorState::Idle,
            trp_readiness: 1.0,
            brp_readiness: 0.0,
            has_unexpressed_candidate: false,
            peer_present: false,
        }
    }
}

/// Distinguished social feedback classes for adaptive `θ_speak` calibration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SocialFeedbackKind {
    /// Positive engagement / confirmation from human (`strength` in `0..=1`).
    PositiveEngagement { strength: f32 },
    /// Negative social valence / explicit correction / pushback (`severity` in `0..=1`).
    NegativeValencePushback { severity: f32 },
    /// Kartol actively asked a `Question` or triggered `Interrupt` while human was
    /// present/active and received no response.
    UnansweredDirectProbe,
    /// Human did not reply while busy/away or after a closing/silent turn — NOT a penalty!
    BenignOmission,
}

/// Result of one zero-heap [`SocialParticipationLayer::evaluate`] call.
#[derive(Clone, Copy, Debug)]
pub struct SocialParticipationDecision {
    pub chosen: SocialAction,
    pub softmax_winner: SocialAction,
    pub threshold_gated: bool,
    pub utilities: [f32; N_SOCIAL_ACTIONS],
    pub probs: [f32; N_SOCIAL_ACTIONS],
    pub effective_speak_threshold: f32,
    pub effective_interrupt_threshold: f32,
}

/// Zero-heap, `Copy` autonomous social participation evaluator and calibrator.
#[derive(Clone, Copy, Debug)]
pub struct SocialParticipationLayer {
    pub theta_speak: f32,
    pub theta_interrupt: f32,
    pub min_prob_margin: f32,
    pub temperature: f32,
    pub total_evaluations: u64,
    pub total_threshold_gates: u64,
    pub total_benign_omissions: u64,
}

impl Default for SocialParticipationLayer {
    fn default() -> Self {
        Self::new()
    }
}

impl SocialParticipationLayer {
    pub const fn new() -> Self {
        Self {
            theta_speak: THETA_SPEAK_DEFAULT,
            theta_interrupt: THETA_INTERRUPT_DEFAULT,
            min_prob_margin: DEFAULT_MIN_PROB_MARGIN,
            temperature: DEFAULT_SOCIAL_TEMPERATURE,
            total_evaluations: 0,
            total_threshold_gates: 0,
            total_benign_omissions: 0,
        }
    }

    /// Evaluate all 7 social actions using continuous utility scoring + softmax +
    /// two-stage adaptive threshold gating. Zero heap.
    pub fn evaluate(&mut self, inp: &SocialParticipationInputs) -> SocialParticipationDecision {
        self.total_evaluations = self.total_evaluations.saturating_add(1);

        let sal = inp.salience.clamp(0.0, 1.0);
        let nov = inp.novelty.clamp(0.0, 1.0);
        let urg = inp.urgency.clamp(0.0, 1.0);
        let conf = inp.self_confidence.clamp(0.0, 1.0);
        let unc = inp.self_uncertainty.clamp(0.0, 1.0);
        let ece = inp.calibration_ece.clamp(0.0, 1.0);
        let contra = inp.contradiction_bonus.clamp(0.0, 1.0);
        let red = inp.redundancy_penalty.clamp(0.0, 1.0);
        let trp = inp.trp_readiness.clamp(0.0, 1.0);
        let brp = inp.brp_readiness.clamp(0.0, 1.0);

        let (human_busy, human_speaking, interruption_cost) = match inp.human_floor {
            HumanFloorState::Idle => (0.0f32, 0.0f32, 0.12f32),
            HumanFloorState::Typing => (0.70, 0.0, 0.55),
            HumanFloorState::Speaking => (0.95, 1.0, 0.80),
            HumanFloorState::Away => (0.60, 0.0, 0.45),
        };

        let cand_factor = if inp.has_unexpressed_candidate { 1.0 } else { 0.25 };
        let peer_factor = if inp.peer_present { 1.0 } else { 0.15 };

        // Stage 1: Continuous utilities for all 7 actions (OBSERVE & WAIT are first-class).
        let u_observe = 0.34 + 0.28 * (1.0 - urg) + 0.45 * red + 0.20 * (1.0 - sal);
        let u_wait =
            (0.22 + 0.55 * interruption_cost * human_busy + 0.35 * (1.0 - trp) * sal) * (1.0 - 0.65 * urg);
        let u_think = 0.24 + 0.48 * nov * (1.0 - conf) + 0.35 * contra + 0.22 * unc;
        let u_backchannel =
            peer_factor * (0.65 * human_speaking * brp + 0.20 * sal) - 0.35 * red;
        let u_contribute = peer_factor * cand_factor * (1.15 * nov * sal * (0.45 + 0.55 * conf) + 0.25 * contra)
            - 0.55 * interruption_cost
            - 0.70 * red;
        let u_question = peer_factor * (0.95 * unc * sal + 0.20 * nov)
            - 0.50 * interruption_cost
            - 0.55 * red;
        let u_interrupt = peer_factor * (1.35 * urg * urg) - 0.45 * interruption_cost;

        let utilities = [
            u_observe,
            u_think,
            u_wait,
            u_backchannel,
            u_contribute,
            u_question,
            u_interrupt,
        ];

        // Max-subtracted temperature softmax (zero-heap, NaN-free).
        let temp = self.temperature.max(1e-3);
        let mut max_u = f32::NEG_INFINITY;
        for &u in &utilities {
            if u > max_u {
                max_u = u;
            }
        }
        let mut exp_vals = [0.0f32; N_SOCIAL_ACTIONS];
        let mut exp_sum = 0.0f32;
        for i in 0..N_SOCIAL_ACTIONS {
            let e = ((utilities[i] - max_u) / temp).exp();
            exp_vals[i] = e;
            exp_sum += e;
        }
        let inv_sum = if exp_sum > 0.0 { 1.0 / exp_sum } else { 1.0 / (N_SOCIAL_ACTIONS as f32) };
        let mut probs = [0.0f32; N_SOCIAL_ACTIONS];
        let mut winner_idx = 0usize;
        for i in 0..N_SOCIAL_ACTIONS {
            probs[i] = exp_vals[i] * inv_sum;
            if probs[i] > probs[winner_idx] {
                winner_idx = i;
            }
        }
        let softmax_winner = SocialAction::from_index(winner_idx);

        // Stage 2: Adaptive activation threshold gate (calibrated by SelfModel ECE).
        let effective_speak_threshold =
            (self.theta_speak + ece * 0.20).clamp(THETA_SPEAK_MIN, THETA_SPEAK_MAX);
        let effective_interrupt_threshold =
            (self.theta_interrupt + ece * 0.10).clamp(0.45, 0.92);

        let mut chosen = softmax_winner;
        let mut threshold_gated = false;
        if softmax_winner.is_outreach() {
            let required_thr = if softmax_winner == SocialAction::Interrupt {
                effective_interrupt_threshold
            } else {
                effective_speak_threshold
            };
            let u_win = utilities[winner_idx];
            let p_win = probs[winner_idx];
            if u_win < required_thr || p_win < self.min_prob_margin {
                threshold_gated = true;
                self.total_threshold_gates = self.total_threshold_gates.saturating_add(1);
                // Continuous fallback between OBSERVE and WAIT by higher utility.
                chosen = if utilities[SocialAction::Wait.index()]
                    > utilities[SocialAction::Observe.index()]
                {
                    SocialAction::Wait
                } else {
                    SocialAction::Observe
                };
            }
        }

        SocialParticipationDecision {
            chosen,
            softmax_winner,
            threshold_gated,
            utilities,
            probs,
            effective_speak_threshold,
            effective_interrupt_threshold,
        }
    }

    /// Online calibration of `theta_speak` that explicitly separates benign omission
    /// from genuine negative social feedback.
    pub fn calibrate(&mut self, feedback: SocialFeedbackKind) {
        match feedback {
            SocialFeedbackKind::PositiveEngagement { strength } => {
                let s = strength.clamp(0.0, 1.0);
                // Gently relax toward equilibrium (0.42) without dropping below THETA_SPEAK_MIN.
                let step = 0.025 * s;
                self.theta_speak = (self.theta_speak - step).clamp(THETA_SPEAK_MIN, THETA_SPEAK_MAX);
            }
            SocialFeedbackKind::NegativeValencePushback { severity } => {
                let sev = severity.clamp(0.0, 1.0);
                let step = 0.04 + 0.04 * sev;
                self.theta_speak = (self.theta_speak + step).clamp(THETA_SPEAK_MIN, THETA_SPEAK_MAX);
            }
            SocialFeedbackKind::UnansweredDirectProbe => {
                self.theta_speak = (self.theta_speak + 0.03).clamp(THETA_SPEAK_MIN, THETA_SPEAK_MAX);
            }
            SocialFeedbackKind::BenignOmission => {
                // Omission alone is NOT negative feedback when staying silent was right.
                self.total_benign_omissions = self.total_benign_omissions.saturating_add(1);
            }
        }
    }

    /// Boundary-7-compliant projection of the 7-action social distribution into
    /// bounded continuous evidence deltas for the 4 core `ActionCore` channels:
    /// `[N_OBSERVE, N_EXPLORE, N_CONSOLIDATE, N_SUMMON_LLM]`.
    ///
    /// Every delta is clamped to `[-MAX_SOCIAL_PRIOR_DELTA, +MAX_SOCIAL_PRIOR_DELTA]`.
    #[inline]
    pub fn project_to_core_evidence_deltas(
        decision: &SocialParticipationDecision,
    ) -> [f32; N_CORE_EVIDENCE] {
        let silent_mass =
            decision.probs[SocialAction::Observe.index()] + decision.probs[SocialAction::Wait.index()];
        let think_mass = decision.probs[SocialAction::Think.index()];
        let outreach_mass = decision.probs[SocialAction::Contribute.index()]
            + decision.probs[SocialAction::Question.index()]
            + decision.probs[SocialAction::Interrupt.index()];

        let gate_scale = if decision.threshold_gated { -0.10 } else { 0.0 };

        let d_observe = ((silent_mass - 0.35) * 0.25).clamp(-MAX_SOCIAL_PRIOR_DELTA, MAX_SOCIAL_PRIOR_DELTA);
        let d_explore = ((think_mass - 0.15) * 0.25).clamp(-MAX_SOCIAL_PRIOR_DELTA, MAX_SOCIAL_PRIOR_DELTA);
        let d_consolidate = 0.0f32;
        let d_summon = ((outreach_mass - silent_mass) * 0.25 + gate_scale)
            .clamp(-MAX_SOCIAL_PRIOR_DELTA, MAX_SOCIAL_PRIOR_DELTA);

        [d_observe, d_explore, d_consolidate, d_summon]
    }

    /// Cold-path POSIX-atomic, `flock`-serialized persistence for adaptive
    /// `theta_speak` (without touching `KIT1` or `KRTLCHK6`).
    pub fn save_state_atomic(&self, path: &Path) -> io::Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let _lock = SocialStateLock::acquire(path)?;
        let pid = std::process::id();
        let nonce = SOCIAL_STATE_TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let mut tmp_os = path.as_os_str().to_os_string();
        tmp_os.push(format!(".tmp.{pid}.{nonce}"));
        let tmp_path = PathBuf::from(tmp_os);

        let payload = format!(
            "KSP1\tv=1\ttheta_speak={:08x}\ttheta_interrupt={:08x}\tbenign_omissions={}",
            self.theta_speak.to_bits(),
            self.theta_interrupt.to_bits(),
            self.total_benign_omissions,
        );
        let csum = social_state_fnv1a64(payload.as_bytes());
        let write_res = (|| -> io::Result<()> {
            let mut f = File::create(&tmp_path)?;
            writeln!(f, "{payload}\t{csum:016x}")?;
            f.sync_all()?;
            Ok(())
        })();
        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        if let Err(e) = fs::rename(&tmp_path, path) {
            let _ = fs::remove_file(&tmp_path);
            return Err(e);
        }
        fsync_social_parent_dir(path)
    }

    /// Cold-path `flock`-protected loader for adaptive `theta_speak`.
    /// Missing or corrupt files keep safe defaults without panicking.
    pub fn load_state(&mut self, path: &Path) -> io::Result<bool> {
        if !path.exists() {
            return Ok(false);
        }
        let _lock = SocialStateLock::acquire(path)?;
        if let (Some(parent), Some(fname)) = (
            path.parent(),
            path.file_name().and_then(|s| s.to_str()),
        ) {
            let prefix = format!("{fname}.tmp.");
            if let Ok(entries) = fs::read_dir(parent) {
                for ent in entries.flatten() {
                    if let Some(name) = ent.file_name().to_str() {
                        if name.starts_with(&prefix) {
                            let _ = fs::remove_file(ent.path());
                        }
                    }
                }
            }
        }
        let content = fs::read_to_string(path)?;
        let line = match content.lines().find(|l| !l.trim().is_empty()) {
            Some(l) => l.trim(),
            None => return Ok(false),
        };
        let last_tab = match line.rfind('\t') {
            Some(idx) => idx,
            None => return Ok(false),
        };
        let payload = &line[..last_tab];
        let csum_hex = &line[last_tab + 1..];
        let expected = match u64::from_str_radix(csum_hex, 16) {
            Ok(v) => v,
            Err(_) => return Ok(false),
        };
        if social_state_fnv1a64(payload.as_bytes()) != expected {
            return Ok(false);
        }
        let parts: Vec<&str> = payload.split('\t').collect();
        if parts.first().copied() != Some("KSP1") {
            return Ok(false);
        }
        let mut loaded = false;
        for kv in &parts[1..] {
            if let Some(hex) = kv.strip_prefix("theta_speak=") {
                if let Ok(bits) = u32::from_str_radix(hex, 16) {
                    let v = f32::from_bits(bits);
                    if v.is_finite() {
                        self.theta_speak = v.clamp(THETA_SPEAK_MIN, THETA_SPEAK_MAX);
                        loaded = true;
                    }
                }
            } else if let Some(hex) = kv.strip_prefix("theta_interrupt=") {
                if let Ok(bits) = u32::from_str_radix(hex, 16) {
                    let v = f32::from_bits(bits);
                    if v.is_finite() {
                        self.theta_interrupt = v.clamp(0.45, 0.90);
                    }
                }
            } else if let Some(n) = kv.strip_prefix("benign_omissions=") {
                if let Ok(v) = n.parse::<u64>() {
                    self.total_benign_omissions = v;
                }
            }
        }
        Ok(loaded)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_social_participation_null_action_and_threshold_calibration() {
        let mut layer = SocialParticipationLayer::new();

        // Low-salience, low-novelty state -> active silence (OBSERVE / WAIT), never forced outreach.
        let low_inp = SocialParticipationInputs {
            salience: 0.15,
            novelty: 0.10,
            urgency: 0.0,
            self_confidence: 0.6,
            self_uncertainty: 0.2,
            calibration_ece: 0.05,
            peer_present: true,
            has_unexpressed_candidate: true,
            ..Default::default()
        };
        let dec = layer.evaluate(&low_inp);
        assert!(
            !dec.chosen.is_outreach(),
            "Low-value state must actively stay silent, got {:?}",
            dec.chosen
        );

        // Omission calibration check: BenignOmission MUST NOT raise theta_speak!
        let before = layer.theta_speak;
        layer.calibrate(SocialFeedbackKind::BenignOmission);
        assert_eq!(layer.theta_speak, before, "BenignOmission must never penalize theta_speak");
        assert_eq!(layer.total_benign_omissions, 1);

        // Negative pushback raises theta_speak; UnansweredDirectProbe moderately raises it.
        layer.calibrate(SocialFeedbackKind::NegativeValencePushback { severity: 0.8 });
        let after_neg = layer.theta_speak;
        assert!(after_neg > before);

        layer.calibrate(SocialFeedbackKind::UnansweredDirectProbe);
        assert!(layer.theta_speak > after_neg);

        // Positive engagement relaxes theta_speak smoothly within [THETA_SPEAK_MIN, THETA_SPEAK_MAX].
        let peak = layer.theta_speak;
        layer.calibrate(SocialFeedbackKind::PositiveEngagement { strength: 1.0 });
        assert!(layer.theta_speak < peak);
        assert!(layer.theta_speak >= THETA_SPEAK_MIN && layer.theta_speak <= THETA_SPEAK_MAX);
    }

    #[test]
    fn test_high_calibration_ece_raises_effective_threshold() {
        let mut layer = SocialParticipationLayer::new();
        let base = SocialParticipationInputs {
            salience: 0.85,
            novelty: 0.80,
            urgency: 0.10,
            self_confidence: 0.85,
            self_uncertainty: 0.15,
            calibration_ece: 0.02,
            peer_present: true,
            has_unexpressed_candidate: true,
            ..Default::default()
        };
        let d_cal = layer.evaluate(&base);
        let mut miscal = base;
        miscal.calibration_ece = 0.75;
        let d_miscal = layer.evaluate(&miscal);
        assert!(
            d_miscal.effective_speak_threshold > d_cal.effective_speak_threshold,
            "Higher SelfModel ECE must raise effective speak threshold"
        );
    }

    #[test]
    fn test_human_speaking_defers_contribute_to_wait_while_urgent_interrupts() {
        let mut layer = SocialParticipationLayer::new();

        // Normal contribution while human is speaking -> defers to WAIT / OBSERVE.
        let speaking_normal = SocialParticipationInputs {
            salience: 0.85,
            novelty: 0.75,
            urgency: 0.10,
            self_confidence: 0.85,
            human_floor: HumanFloorState::Speaking,
            trp_readiness: 0.05,
            brp_readiness: 0.10,
            peer_present: true,
            has_unexpressed_candidate: true,
            ..Default::default()
        };
        let d_wait = layer.evaluate(&speaking_normal);
        assert!(
            matches!(d_wait.chosen, SocialAction::Wait | SocialAction::Observe | SocialAction::Think),
            "Normal contribution while human speaks must defer, got {:?}",
            d_wait.chosen
        );

        // Critical urgency while human is speaking -> INTERRUPT clears theta_interrupt!
        let speaking_urgent = SocialParticipationInputs {
            urgency: 0.96,
            ..speaking_normal
        };
        let d_int = layer.evaluate(&speaking_urgent);
        assert_eq!(
            d_int.chosen,
            SocialAction::Interrupt,
            "Critical urgency must select INTERRUPT: {:?}",
            d_int
        );
    }

    #[test]
    fn test_continuous_prior_projection_bounded_and_zero_heap() {
        assert!(
            std::mem::size_of::<SocialParticipationLayer>() <= 64,
            "SocialParticipationLayer should be tiny stack-only struct"
        );
        let mut layer = SocialParticipationLayer::new();
        let inp = SocialParticipationInputs {
            salience: 0.9,
            novelty: 0.85,
            urgency: 0.2,
            self_confidence: 0.85,
            peer_present: true,
            has_unexpressed_candidate: true,
            ..Default::default()
        };
        let t0 = std::time::Instant::now();
        let mut last_deltas = [0.0f32; N_CORE_EVIDENCE];
        for _ in 0..10_000 {
            let dec = layer.evaluate(&inp);
            last_deltas = SocialParticipationLayer::project_to_core_evidence_deltas(&dec);
        }
        let ns_per_op = t0.elapsed().as_nanos() as f64 / 10_000.0;
        for d in last_deltas {
            assert!(d.is_finite() && d.abs() <= MAX_SOCIAL_PRIOR_DELTA + 1e-6);
        }
        eprintln!(
            "[PHASE2_METRICS] SocialParticipationLayer={}B | evaluate+project={:.2} ns/op",
            std::mem::size_of::<SocialParticipationLayer>(),
            ns_per_op,
        );
    }

    #[test]
    fn test_theta_speak_persistence_restart_and_corrupt_recovery() {
        let dir = std::env::temp_dir().join(format!(
            "kartol_ksp1_{}_{}",
            std::process::id(),
            SOCIAL_STATE_TMP_NONCE.fetch_add(1, Ordering::Relaxed)
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let state_path = dir.join("social_participation.state");

        let mut layer = SocialParticipationLayer::new();
        layer.calibrate(SocialFeedbackKind::NegativeValencePushback { severity: 1.0 });
        layer.calibrate(SocialFeedbackKind::NegativeValencePushback { severity: 1.0 });
        layer.calibrate(SocialFeedbackKind::BenignOmission);
        let expected_theta = layer.theta_speak;
        assert!(expected_theta > THETA_SPEAK_DEFAULT);
        layer.save_state_atomic(&state_path).expect("save must succeed");

        let mut restarted = SocialParticipationLayer::new();
        assert!(restarted.load_state(&state_path).expect("load must succeed"));
        assert!((restarted.theta_speak - expected_theta).abs() < 1e-6);
        assert_eq!(restarted.total_benign_omissions, 1);

        // Corrupt checksum keeps default safely without panicking.
        fs::write(&state_path, b"KSP1\tv=1\ttheta_speak=3f400000\tbadchecksum12345\n").unwrap();
        let mut corrupt_check = SocialParticipationLayer::new();
        assert!(!corrupt_check.load_state(&state_path).unwrap());
        assert_eq!(corrupt_check.theta_speak, THETA_SPEAK_DEFAULT);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_ece_monotonic_threshold_and_500_step_calibration_stability() {
        let mut layer = SocialParticipationLayer::new();
        let mut prev_eff = 0.0f32;
        for step in 0..=10 {
            let ece = step as f32 * 0.1;
            let dec = layer.evaluate(&SocialParticipationInputs {
                salience: 0.7,
                novelty: 0.7,
                calibration_ece: ece,
                peer_present: true,
                has_unexpressed_candidate: true,
                ..Default::default()
            });
            assert!(
                dec.effective_speak_threshold >= prev_eff - 1e-6,
                "Effective speak threshold must be monotonic in ECE"
            );
            prev_eff = dec.effective_speak_threshold;
        }

        // 500-step online calibration stress test: stays finite and strictly bounded.
        for i in 0..500u32 {
            let fb = match i % 4 {
                0 => SocialFeedbackKind::PositiveEngagement { strength: 0.7 },
                1 => SocialFeedbackKind::NegativeValencePushback { severity: 0.5 },
                2 => SocialFeedbackKind::BenignOmission,
                _ => SocialFeedbackKind::UnansweredDirectProbe,
            };
            layer.calibrate(fb);
            assert!(layer.theta_speak.is_finite());
            assert!(
                layer.theta_speak >= THETA_SPEAK_MIN && layer.theta_speak <= THETA_SPEAK_MAX,
                "theta_speak escaped bounds: {}",
                layer.theta_speak
            );
        }
        assert_eq!(layer.total_benign_omissions, 125);
    }
}
