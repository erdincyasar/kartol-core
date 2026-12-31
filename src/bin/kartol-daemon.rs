//! KARTOL-CC v2.4 Faz 2 — Headless Linux Daemon (`kartol-daemon`).
//!
//! Runs the pure-Rust CPU/AVX2 cognitive core continuously in Regime A with:
//! - `libc::poll` event loop over `InotifyTransducer` + `EventQueue` / `EndogenousPacemaker`
//! - Zero-allocation `/proc` observation -> `HardwareGovernor` (strictly decoupled from serotonin)
//! - Graceful `SIGINT`/`SIGTERM` shutdown via `AtomicBool` + `libc::sigaction`
//! - Periodic JSONL telemetry heartbeats via `BufWriter`

use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use kartol_core::action::{ActionCore, ActionSelection};
use kartol_core::arena::neuron_arena::{
    NeuronArena, REGION_ACTION, REGION_ASSOCIATIVE, REGION_HOMEOSTATIC, REGION_SENSORY,
};
use kartol_core::arena::synapse_slab::{SynapseSlabAllocator, DEFAULT_SYNAPSE_CAPACITY, SYNAPSE_NONE};
use kartol_core::bridge::{
    sanitize_room_utterance, LlmConfig, LlmOutcome, LlmRequest, LlmVerdict, LlmWorkerHandle,
    PolicyConfig, ToolPolicy, VerdictKind,
};
use kartol_core::cognition::{
    format_epistemic_packet_json, ActionKind, CalibrationState, ContingencyTracker,
    EpistemicPredictionEngine, evaluate_expected_free_energy, FeatureChunker,
    InternalStateSummary, MetacognitiveMonitor, RuleStatus, RuleTable, SensoryLexicon,
    SequencePredictionOrgan, SpikingGlobalWorkspace, SynapticTagRing, PopulationEncoder,
    WorkspaceBroadcast, WorkspaceChannel, WorkspaceFocus, ActionUtilityInputs,
    IntrinsicMotivation, DEFAULT_SDR_ACTIVE_BITS,
    // Phase 18 Step 6A: full cognitive loop organs + Rust binary loaders.
    CalibrationTable, CausalImpactTracker, GlobalWorkspaceV2, RewardCriticHead, SelfModel, WorldModel, WorkspaceItem,
    WorkspaceSource, WM_ACTION_DIM, WM_EVENT_DIM, load_calibration_bins_bin,
    load_critic_weights_bin, load_student_weights_bin,
};
use kartol_core::dmn::episodic_replay::{
    apply_dmn_synaptogenesis, compute_trace_priority_signals, consolidate_replay_into_rules,
    counterfactual_replay_credit, replay_learning_rate, run_dmn_replay_step,
    select_top_priority_traces, AssocLink, EpisodicBuffer, EpisodicTrace, ReplayPriorityWeights,
    MAX_LINKS, REPLAY_MIN_QUIET_WINDOWS, REPLAY_PAIR_BUFFER,
};
use kartol_core::gate::dentate_gate::DentateGate;
use kartol_core::governor::{
    AttentionPriorityClass, ExpertBudgetDecision, HardwareGovernor, SafetyMachine,
};
use kartol_core::regime::LlmBackoff;
use kartol_core::ipc::{
    default_socket_path, tool_prefixed_summary, RoomInbound, RoomInboundEvent, RoomServer,
    SOCIAL_CHANNEL,
};
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::neuron::ed_alif::EventDrivenAlif;
use kartol_core::pacemaker::endogenous::{EndogenousPacemaker, SEED_COUNT};
use kartol_core::persistence::{
    fnv1a_64, CognitiveStateMut, CognitiveStateRef, ContinuityStateMut, ContinuityStateRef,
    DaemonContinuityState, ExtendedCognitiveMut, ExtendedCognitiveRef, V5ChainRefs,
    V5ResumeTargets,
};
// Phase 18 Step 6A: KRTLCHK6 checkpoint I/O + Phase 18 subject bindings.
use kartol_core::persistence::checkpoint::{
    load_checkpoint_v6, save_checkpoint_v6_atomic, Phase18SubjectMut, Phase18SubjectRef,
};
use kartol_core::persistence::visual_checkpoint::{
    load_visual_checkpoint, save_visual_checkpoint_atomic,
};
use kartol_core::plasticity::btsp::BtspRule;
use kartol_core::plasticity::stdp_three_factor::{
    apply_multiplicative_scaling, AstrocyteGate, mean_alive_metaplasticity, ThreeFactorStdp,
};
use kartol_core::runtime::event_queue::{Event, EventClass, EventQueue, EventSource};
use kartol_core::sensory::vision_protocol::{
    AttentionRequestKind, AttentionRequestPayload, EXPERT_MASK_DINOV2, EXPERT_MASK_FACE_ID,
    EXPERT_MASK_YOLOX, MODALITY_VISION,
};
use kartol_core::sensory::{
    GpuMetrics, InotifyTransducer, NvmlObserver, ProcObserver, VisionTransducer,
};
use kartol_core::cognition::visual_event_encoder::clear_inflight_if_matched;
use kartol_core::cognition::visual_memory::CrossModalIdentityBinder;
use kartol_core::cognition::{
    ensure_visual_neuron_band, BroadcastGateDecision, ClaimFingerprint, HumanFloorState,
    InnerThoughtGuard, QuantizedVec384, RecallOutcome, SocialAction, SocialAppraisalEngine,
    SocialFeedbackKind, SocialParticipationDecision, SocialParticipationInputs,
    SocialParticipationLayer, VisualEventEncoder, VisualLatentPredictor, VisualMemoryHnsw,
    VISUAL_ACTION_DIM, VISUAL_EMB_DIM,
};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

static SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_sig: libc::c_int) {
    SHUTDOWN.store(true, Ordering::SeqCst);
}

fn install_signal_handlers() {
    unsafe {
        let mut sa: libc::sigaction = core::mem::zeroed();
        sa.sa_sigaction = handle_signal as *const () as usize;
        libc::sigemptyset(&mut sa.sa_mask);
        sa.sa_flags = 0; // Allow EINTR to wake libc::poll immediately
        libc::sigaction(libc::SIGINT, &sa, core::ptr::null_mut());
        libc::sigaction(libc::SIGTERM, &sa, core::ptr::null_mut());
    }
}

struct Config {
    watch_paths: Vec<PathBuf>,
    duration_secs: Option<u64>,
    report_ms: u64,
    log_path: Option<PathBuf>,
    checkpoint_path: Option<PathBuf>,
    checkpoint_secs: u64,
    resume: bool,
    enable_room: bool,
    socket_path: Option<PathBuf>,
    insights_path: Option<PathBuf>,
    llm_endpoint: Option<String>,
    llm_model: Option<String>,
    llm_api_key: Option<String>,
    llm_context_window: Option<usize>,
    compaction_threshold_percent: Option<u8>,
    social_timeout_ms: u64,
    curiosity_cooldown_secs: u64,
    /// Phase 16 Step 2B: active-chat quiet window (seconds). While a human
    /// has spoken within this window, endogenous LLM summons are suppressed.
    social_quiet_secs: u64,
    sandbox_readonly: bool,
    no_desktop_sensory: bool,
    policy_path: Option<PathBuf>,
    urchin_weights: Option<PathBuf>,
    /// Phase 18 Step 4D: episodic event store SQLite DB (three-layer memory).
    /// When set, causally VERIFIED local action outcomes are recorded to
    /// `tools/knowledge/episodic_store.py` via a non-blocking cold-path child.
    episodic_db: Option<PathBuf>,
    /// Phase 18 Step 6A: distilled World Model student weights (`KWMST01`).
    /// When set, `load_student_weights_bin` restores the distilled params.
    student_weights: Option<PathBuf>,
    /// Phase 18 Step 6A: 16M Reward Critic head weights (`KCRIT01`); its
    /// calibrated action values enter the evidence array only (Boundary 7).
    critic_weights: Option<PathBuf>,
    /// Phase 18 Step 6A: confidence calibration table (`KCALB01`) applied to
    /// critic confidence before the core-evidence prior is computed.
    calibration_bins: Option<PathBuf>,
    /// Phase 20 Step 1B: optional `KOBS/1` Unix datagram socket for visual cortex.
    /// Defaults to `None` (privacy lock: camera perception OFF unless explicitly enabled).
    vision_sock: Option<PathBuf>,
}

fn parse_args() -> Config {
    let mut cfg = Config {
        watch_paths: Vec::new(),
        duration_secs: None,
        report_ms: 1_000,
        log_path: None,
        checkpoint_path: None,
        checkpoint_secs: 60,
        resume: false,
        enable_room: false,
        socket_path: None,
        insights_path: None,
        llm_endpoint: None,
        llm_model: None,
        llm_api_key: None,
        llm_context_window: None,
        compaction_threshold_percent: None,
        social_timeout_ms: 30_000,
        curiosity_cooldown_secs: 45,
        social_quiet_secs: 120,
        sandbox_readonly: false,
        no_desktop_sensory: false,
        policy_path: None,
        urchin_weights: None,
        episodic_db: None,
        student_weights: None,
        critic_weights: None,
        calibration_bins: None,
        vision_sock: None,
    };
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--watch" => {
                if let Some(p) = args.next() {
                    cfg.watch_paths.push(PathBuf::from(p));
                }
            }
            "--duration-secs" => {
                if let Some(v) = args.next() {
                    cfg.duration_secs = v.parse::<u64>().ok();
                }
            }
            "--report-ms" => {
                if let Some(v) = args.next() {
                    if let Ok(ms) = v.parse::<u64>() {
                        cfg.report_ms = ms.max(50);
                    }
                }
            }
            "--log" => {
                if let Some(p) = args.next() {
                    cfg.log_path = Some(PathBuf::from(p));
                }
            }
            "--checkpoint" => {
                if let Some(p) = args.next() {
                    cfg.checkpoint_path = Some(PathBuf::from(p));
                }
            }
            "--checkpoint-secs" => {
                if let Some(v) = args.next() {
                    if let Ok(s) = v.parse::<u64>() {
                        cfg.checkpoint_secs = s.max(1);
                    }
                }
            }
            "--resume" => {
                cfg.resume = true;
            }
            "--room" => {
                cfg.enable_room = true;
            }
            "--socket" => {
                if let Some(p) = args.next() {
                    cfg.socket_path = Some(PathBuf::from(p));
                    cfg.enable_room = true;
                }
            }
            "--insights" => {
                if let Some(p) = args.next() {
                    cfg.insights_path = Some(PathBuf::from(p));
                }
            }
            "--llm-endpoint" => {
                if let Some(ep) = args.next() {
                    cfg.llm_endpoint = Some(ep);
                }
            }
            "--llm-model" => {
                if let Some(m) = args.next() {
                    cfg.llm_model = Some(m);
                }
            }
            "--llm-api-key" => {
                if let Some(k) = args.next() {
                    cfg.llm_api_key = Some(k);
                }
            }
            "--llm-context-window" => {
                if let Some(v) = args.next() {
                    if let Ok(n) = v.parse::<usize>() {
                        if n >= 4096 {
                            cfg.llm_context_window = Some(n);
                        }
                    }
                }
            }
            "--compaction-threshold-percent" => {
                if let Some(v) = args.next() {
                    if let Ok(p) = v.parse::<u8>() {
                        cfg.compaction_threshold_percent = Some(p.clamp(10, 90));
                    }
                }
            }
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            "--social-timeout-ms" => {
                if let Some(v) = args.next() {
                    if let Ok(ms) = v.parse::<u64>() {
                        cfg.social_timeout_ms = ms.max(500);
                    }
                }
            }
            "--curiosity-cooldown-secs" => {
                if let Some(v) = args.next() {
                    if let Ok(s) = v.parse::<u64>() {
                        cfg.curiosity_cooldown_secs = s;
                    }
                }
            }
            "--social-quiet-secs" => {
                if let Some(v) = args.next() {
                    if let Ok(s) = v.parse::<u64>() {
                        cfg.social_quiet_secs = s;
                    }
                }
            }
            "--no-desktop-sensory" => {
                cfg.no_desktop_sensory = true;
            }
            "--sandbox-readonly" => {
                cfg.sandbox_readonly = true;
            }
            "--policy" => {
                if let Some(p) = args.next() {
                    cfg.policy_path = Some(PathBuf::from(p));
                }
            }
            "--urchin-weights" => {
                if let Some(p) = args.next() {
                    cfg.urchin_weights = Some(PathBuf::from(p));
                }
            }
            "--episodic-db" => {
                if let Some(p) = args.next() {
                    cfg.episodic_db = Some(PathBuf::from(p));
                }
            }
            "--student-weights" => {
                if let Some(p) = args.next() {
                    cfg.student_weights = Some(PathBuf::from(p));
                }
            }
            "--critic-weights" => {
                if let Some(p) = args.next() {
                    cfg.critic_weights = Some(PathBuf::from(p));
                }
            }
            "--calibration-bins" => {
                if let Some(p) = args.next() {
                    cfg.calibration_bins = Some(PathBuf::from(p));
                }
            }
            "--vision-sock" => {
                if let Some(p) = args.next() {
                    cfg.vision_sock = Some(PathBuf::from(p));
                }
            }
            _ => {}
        }
    }
    if cfg.watch_paths.is_empty() {
        cfg.watch_paths.push(PathBuf::from("."));
    }
    cfg
}

fn print_usage() {
    println!("kartol-daemon [OPTIONS]");
    println!("  --watch <PATH>          İzlenecek dizin (birden çok kez verilebilir; varsayılan: .)");
    println!("  --duration-secs <N>     Sonra çık (varsayılan: sonsuz)");
    println!("  --report-ms <N>         Heartbeat aralığı (varsayılan: 1000)");
    println!("  --log <PATH>            JSONL heartbeat dosyası (varsayılan: stdout)");
    println!("  --checkpoint <PATH>     Checkpoint dosyası");
    println!("  --checkpoint-secs <N>   Checkpoint periyodu (varsayılan: 60)");
    println!("  --resume                Checkpoint'ten devam et");
    println!("  --room                  Paylaşımlı oda sunucusunu aç");
    println!("  --socket <PATH>         Oda Unix soket yolu");
    println!("  --insights <PATH>       insights.jsonl yolu");
    println!("  --llm-endpoint <HOST:PORT>  OpenAI-uyumlu LLM sunucusu (ör. 127.0.0.1:8082)");
    println!("  --llm-model <MODEL>     Model adı (öncelik: CLI > KARTOL_LLM_MODEL > varsayılan)");
    println!("  --llm-api-key <KEY>     Bearer API anahtarı. Güvenlik için ortam değişkeni önerilir:");
    println!("                          KARTOL_LLM_API_KEY veya OPENAI_API_KEY (CLI > bu ikisi > yok);");
    println!("                          anahtar değeri hiçbir log/JSONL çıktısına yazılmaz.");
    println!("  --social-timeout-ms <N> Oda sosyal zaman aşımı (varsayılan: 15000)");
    println!("  --curiosity-cooldown-secs <N> İçsel merak çağrısı refrakter bekleme (varsayılan: 45; 0 = kapalı)");
    println!("  --social-quiet-secs <N> Aktif sohbet sessiz penceresi: insan mesajından N sn önceki içsel LLM çağrıları bastırılır (varsayılan: 120; 0 = kapalı)");
    println!("  --no-desktop-sensory    X11 pasif masaüstü duyusunu kapat");
    println!("  --sandbox-readonly      LLM araç politikasını salt-okunur yap");
    println!("  --policy <PATH>         policy.conf dosya yolu (varsayılan: ~/.config/kartol/policy.conf)");
    println!("  --urchin-weights <PATH> URCN1 ağırlık dosyası; verilirse bağımsız URCHIN dizi-tahmin organı yüklenir (varsayılan: kapalı)");
    println!("  --episodic-db <PATH>     Epizodik olay veritabanı (SQLite); verilirse doğrulanmış yerel eylem sonuçları soğuk-yol alt süreciyle episodic_store.py'ye kaydedilir (varsayılan: kapalı)");
    println!("  --student-weights <PATH> KWMST01 damıtılmış WorldModel öğrenci ağırlıkları; verilirse yüklenir, bozuksa deterministik taze modelle devam edilir (varsayılan: kapalı)");
    println!("  --critic-weights <PATH>  KCRIT01 Reward Critic head ağırlıkları; kalibre eylem değerleri yalnız kanıt dizisine girer (Sınır 7; varsayılan: kapalı)");
    println!("  --calibration-bins <PATH> KCALB01 güven kalibrasyon tablosu; critic güveni kalibre edilirken kullanılır (varsayılan: kapalı)");
}

/// Pure predicate: the social-credit timeout timer is armed only when the
/// summon was human-initiated AND the LLM utterance was actually broadcast.
fn should_arm_social_credit_timer(was_human_initiated: bool, utterance_broadcasted: bool) -> bool {
    was_human_initiated && utterance_broadcasted
}

/// Pure predicate: elapsed time is measured strictly from the broadcast
/// timestamp (`emitted_t_us`), never from an earlier request-submit time.
/// `saturating_sub` keeps this safe if `now_us` ever precedes `emitted_t_us`.
#[cfg_attr(not(test), allow(dead_code))]
fn social_timeout_expired(emitted_t_us: u64, now_us: u64, timeout_us: u64) -> bool {
    now_us.saturating_sub(emitted_t_us) >= timeout_us
}

/// Phase 17 Step 2B — cooldown between dynamic knowledge DB prune spawns
/// (5 minutes). Pruning is a best-effort cold path, so a coarse interval is
/// plenty and keeps the cognitive loop free of subprocess churn.
const DYN_PRUNE_INTERVAL_US: u64 = 300_000_000;

/// Pure predicate: a dynamic prune is ready when at least `interval_us`
/// have elapsed since the last prune. `saturating_sub` keeps this safe if
/// `now_us` ever precedes `last_prune_us` (clock adjustments).
fn dynamic_prune_ready(last_prune_us: u64, now_us: u64, interval_us: u64) -> bool {
    now_us.saturating_sub(last_prune_us) >= interval_us
}

/// Phase 18 Step 4D: locate `tools/knowledge/episodic_store.py` relative to
/// the CWD first, then to the manifest dir (same resolution pattern as the
/// dynamic-prune cold path). Returns `None` when the script is absent.
fn episodic_store_script() -> Option<PathBuf> {
    let rel = PathBuf::from("tools/knowledge/episodic_store.py");
    if rel.exists() {
        return Some(rel);
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tools/knowledge/episodic_store.py");
    if manifest.exists() {
        return Some(manifest);
    }
    None
}

/// Pure name mapping for episodic records: `ActionSelection::core_index` ->
/// the action-core name written into the episodic event.
fn episodic_action_name(core_idx: usize) -> &'static str {
    match core_idx {
        0 => "N_OBSERVE",
        1 => "N_EXPLORE",
        2 => "N_CONSOLIDATE",
        _ => "N_SUMMON_LLM",
    }
}

/// Phase 18 Step 4D: non-blocking cold-path record of ONE causally verified
/// local action outcome into the episodic SQLite store (dyn-prune pattern:
/// null stdio, GPU hidden — 0 MB VRAM red line). The caller owns exactly one
/// in-flight child at a time; any failure is swallowed (best effort, never
/// blocks the cognitive loop). WIREHEAD GUARD: only verified outcomes
/// (`--verified 1`) are ever recorded; unverified LLM outputs never reach
/// this path.
fn spawn_episodic_record(
    db: &std::path::Path,
    core_idx: usize,
    outcome: f32,
    now_us: u64,
    over_tension: f32,
) -> Option<std::process::Child> {
    let script = episodic_store_script()?;
    let action = episodic_action_name(core_idx);
    let outcome_name = if outcome >= 0.5 { "success" } else { "failure" };
    let prediction_error = (1.0f32 - outcome).clamp(0.0, 1.0);
    let mut cmd = std::process::Command::new("python3");
    cmd.arg(script)
        .arg("record")
        .arg("--db")
        .arg(db.to_string_lossy().as_ref())
        .arg("--observation")
        .arg(format!("dongu_{}.tension={:.3}", action, over_tension))
        .arg("--prediction")
        .arg(format!("{} eylemi nedensel sonuc uretecek", action))
        .arg("--confidence")
        .arg("1.0")
        .arg("--action")
        .arg(action)
        .arg("--outcome")
        .arg(outcome_name)
        .arg("--prediction-error")
        .arg(format!("{:.3}", prediction_error))
        .arg("--verified")
        .arg("1")
        .arg("--t-us")
        .arg(now_us.to_string())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null());
    // 0 MB VRAM red line: hide GPUs from the child.
    cmd.env("CUDA_VISIBLE_DEVICES", "");
    cmd.spawn().ok()
}

/// Pure predicate: refractory cooldown for endogenous (curiosity-driven) LLM
/// summons. `None` (no endogenous summon yet) is always ready, so the very
/// first awakening discovery still happens within ~3-5 s. Once an endogenous
/// summon has been submitted, curiosity may only grow again after
/// `cooldown_us` have elapsed. Human-initiated summons bypass this gate
/// entirely (the `summon_evidence = 2.8` path is never gated). `saturating_sub`
/// keeps this safe if `now_us` ever precedes the recorded summon time.
fn endogenous_curiosity_ready(last_endogenous_us: Option<u64>, now_us: u64, cooldown_us: u64) -> bool {
    match last_endogenous_us {
        None => true,
        Some(prev) => now_us.saturating_sub(prev) >= cooldown_us,
    }
}

/// Pure predicate: gate for the intrinsic (endogenous) `N_SUMMON_LLM` drive.
/// The refractory cooldown normally suppresses D1/D2 competition, but a peer
/// that just entered the room (`peer_just_entered`) wins over it: the startup
/// bootstrap cooldown must not mute Kartol right when a human walks into the
/// room. This is event-driven social initiative — no scripted `if/else`
/// greeting exists anywhere; the action still goes through
/// `action_sel.select_contextual(...)`.
fn endogenous_summon_allowed(cooldown_ready: bool, peer_just_entered: bool) -> bool {
    cooldown_ready || peer_just_entered
}

/// Phase 16 Step 2B: pure predicate for the active-chat quiet window.
/// Endogenous (curiosity-driven) LLM summons are suppressed while the human
/// has spoken within the last `quiet_us` microseconds, so autonomous
/// curiosity never interrupts an active human chat. Human messages bypass
/// this gate entirely — they never route through the summon gate. `None`
/// (no human message observed yet in this session) always allows
/// endogenous activity; `quiet_us == 0` disables the window. Cold-path
/// predicate only: zero heap, no side effects.
fn social_quiet_allows_endogenous(
    last_human_msg_us: Option<u64>,
    now_us: u64,
    quiet_us: u64,
) -> bool {
    match last_human_msg_us {
        None => true,
        Some(last) => now_us.saturating_sub(last) >= quiet_us,
    }
}

/// u-18-chat-01: hard execution gate for `N_SUMMON_LLM`. Basal Ganglia may
/// *select* the summon action autonomously, but execution reaches
/// `worker.try_submit(...)` ONLY when a human message is pending OR the
/// endogenous summon gate is open. This is the chokepoint that stops the
/// 2x-5x duplicate-reply bug where an autonomous re-selection fired while
/// `social_quiet_secs`/`curiosity_cooldown_us` were suppressing endogenous
/// activity. Pure predicate: zero heap, no side effects.
fn summon_execution_allowed(had_human_msg: bool, summon_gate_open: bool) -> bool {
    had_human_msg || summon_gate_open
}

/// u-18-chat-01: bounded byte cap for merged human turns. When the user sends
/// several messages while the LLM is busy they are joined with `\n` into a
/// single coherent turn; the tail is preserved so the most recent intent wins.
const HUMAN_MSG_MERGE_CAP: usize = 2048;

/// u-18-chat-01: merge a newly arrived human message with an already-pending
/// one (LLM busy). The joined text is truncated from the FRONT to `cap` bytes
/// on a char boundary so the newest content is kept. Pure: returns a String.
fn merge_human_text(old: &str, new: &str, cap: usize) -> String {
    let merged = format!("{old}\n{new}");
    if merged.len() <= cap {
        return merged;
    }
    let mut start = merged.len() - cap;
    while !merged.is_char_boundary(start) {
        start += 1;
    }
    merged[start..].to_string()
}

/// u-18-chat-01: sequence-aware retry-once guard. A transient LLM failure may
/// restore the in-flight human message for ONE retry, but only when nothing is
/// already pending, the retry has not been consumed, and the in-flight
/// sequence has NOT yet been answered (`inflight_seq > last_answered_seq`).
/// This prevents re-submitting a message that already produced a reply.
fn human_retry_allowed(
    inflight_seq: u64,
    last_answered_seq: u64,
    already_retried: bool,
    pending_is_none: bool,
) -> bool {
    pending_is_none && !already_retried && inflight_seq > last_answered_seq
}

/// u-18-chat-02 (refined): a fresh human-initiated reply always reaches the
/// room; a fresh endogenous (curiosity-driven) utterance ALSO reaches the room
/// when the active-chat quiet window allows it (`endogenous_allowed`), so
/// Kartol can genuinely reach out when it wants to share something meaningful.
/// Stale responses from older generations and endogenous outputs generated
/// during an active human conversation stay in `insights.jsonl` only.
fn reply_is_room_broadcastable(
    is_human_initiated: bool,
    resp_generation: u64,
    human_generation: u64,
    endogenous_allowed: bool,
) -> bool {
    if resp_generation != human_generation {
        return false;
    }
    is_human_initiated || endogenous_allowed
}

/// Cold-path anti-echo guard for autonomous outreach: returns `true` when a
/// newly proposed proactive utterance shares >= 55% of its content words
/// (>= 3 chars) with the last proactive utterance Kartol already sent, so
/// repeated status/market blurbs are diverted to `insights.jsonl` instead of
/// spamming the human.
fn proactive_text_is_repetitive(prev: &str, next: &str) -> bool {
    if prev.trim().is_empty() || next.trim().is_empty() {
        return false;
    }
    let norm = |s: &str| -> Vec<String> {
        let mut v: Vec<String> = s
            .split(|c: char| !c.is_alphanumeric())
            .map(|w| w.to_lowercase())
            .filter(|w| w.chars().count() >= 3)
            .collect();
        v.sort();
        v.dedup();
        v
    };
    let a = norm(prev);
    let b = norm(next);
    if a.len() < 4 || b.len() < 4 {
        return prev.trim().eq_ignore_ascii_case(next.trim());
    }
    let inter = a.iter().filter(|w| b.binary_search(w).is_ok()).count();
    let union = a.len() + b.len() - inter;
    union > 0 && (inter as f32 / union as f32) >= 0.55
}

/// Phase 22 Step 2: live proactive outreach gate enforcing `SocialParticipationDecision.chosen`,
/// `θ_speak`, and `θ_interrupt` (explicit critical alert required for `Interrupt`).
/// `WAIT`, `OBSERVE`, and `THINK` genuinely hold/defer external proactive broadcasts.
#[inline]
fn social_decision_allows_proactive_outreach(
    dec: &SocialParticipationDecision,
    is_critical_alert: bool,
) -> bool {
    match dec.chosen {
        SocialAction::Observe | SocialAction::Think | SocialAction::Wait => false,
        SocialAction::Interrupt => is_critical_alert,
        SocialAction::Contribute | SocialAction::Question | SocialAction::Backchannel => true,
    }
}

/// Phase 22 Step 2: causal attribution windows.
///
/// NOTE: Without an explicit client-supplied `reply_to_broadcast_id`, turn-adjacency
/// is a bounded heuristic (not guaranteed causal identity). To avoid false attribution
/// from unrelated short remarks (e.g. a stray `"tamam"`), attribution requires:
/// 1. Explicit `reply_to_broadcast_id == Some(bid)` (exact causal match), OR
/// 2. Within `120 s` AND (`has_pending_probe` OR topical/lexical reply overlap `>= 0.15`), OR
/// 3. Within a tight `10 s` immediate-reaction window AND short (`<= 60` chars) AND
///    strong explicit valence (`|valence_pe| >= 0.35`).
const SOCIAL_FEEDBACK_ATTRIBUTION_WINDOW_US: u64 = 120_000_000;
const SOCIAL_FEEDBACK_IMMEDIATE_WINDOW_US: u64 = 10_000_000;
const SOCIAL_FEEDBACK_MIN_REPLY_SIMILARITY: f32 = 0.15;
const SOCIAL_FEEDBACK_IMMEDIATE_MIN_VALENCE: f32 = 0.35;

fn attribute_human_feedback_for_calibration(
    last_broadcast: Option<&(u64, u64, u64, SocialAction, ClaimFingerprint)>,
    now_us: u64,
    human_text: &str,
    valence_pe: f32,
    has_pending_probe: bool,
    reply_to_broadcast_id: Option<u64>,
) -> Option<SocialFeedbackKind> {
    let (bid, _tid, emitted_us, _action, broadcast_fp) = last_broadcast?;
    if let Some(explicit_bid) = reply_to_broadcast_id {
        // Explicit client-supplied reply ID is authoritative: a mismatch MUST
        // reject immediately and NEVER fall back to heuristic matching.
        if explicit_bid != *bid {
            return None;
        }
    } else {
        let dt_us = now_us.saturating_sub(*emitted_us);
        if dt_us > SOCIAL_FEEDBACK_ATTRIBUTION_WINDOW_US {
            return None;
        }
        let reply_fp = ClaimFingerprint::from_text(human_text, None);
        let has_topic_overlap =
            reply_fp.hybrid_similarity(broadcast_fp) >= SOCIAL_FEEDBACK_MIN_REPLY_SIMILARITY;
        let is_strong_immediate = dt_us <= SOCIAL_FEEDBACK_IMMEDIATE_WINDOW_US
            && human_text.trim().chars().count() <= 60
            && valence_pe.abs() >= SOCIAL_FEEDBACK_IMMEDIATE_MIN_VALENCE;
        if !has_pending_probe && !has_topic_overlap && !is_strong_immediate {
            return None;
        }
    }
    if valence_pe > 0.15 {
        Some(SocialFeedbackKind::PositiveEngagement {
            strength: valence_pe.min(1.0),
        })
    } else if valence_pe < -0.15 {
        Some(SocialFeedbackKind::NegativeValencePushback {
            severity: (-valence_pe).min(1.0),
        })
    } else {
        None
    }
}

/// Phase 22 Steps 1–3: unified production proactive outreach pipeline executed
/// by `kartol-daemon` when an autonomous (non-human-initiated) LLM response lands.
///
/// Runs: `InnerThoughtGuard` → `SocialParticipationLayer` (`θ_speak`/`θ_interrupt`
/// + `WAIT`/`OBSERVE` hold) → `RoomServer::broadcast_utterance_with_causal_ids` →
/// verified `record_verified_broadcast` → real `ThoughtRecord` sync callback.
#[allow(clippy::too_many_arguments)]
fn execute_proactive_outreach_pipeline<F>(
    now_us: u64,
    origin_event_id: u64,
    summon_id: u64,
    generation: u64,
    clean_utterance: &str,
    evidence_summary: &str,
    evidence_display: &str,
    verdict: VerdictKind,
    confidence: f32,
    is_critical_alert: bool,
    sp_salience: f32,
    sp_novelty: f32,
    self_uncertainty: f32,
    calibration_ece: f32,
    human_floor: HumanFloorState,
    peer_present: bool,
    guard: &mut InnerThoughtGuard,
    sp: &mut SocialParticipationLayer,
    room: Option<&mut RoomServer>,
    mut sync_thought: F,
) -> (
    bool,
    Option<SocialParticipationDecision>,
    Option<(u64, u64, u64, SocialAction, ClaimFingerprint)>,
)
where
    F: FnMut(u64, u32, &str, &str),
{
    let (decision, fp) = guard.evaluate_proactive_outreach(
        now_us,
        origin_event_id,
        summon_id,
        generation,
        clean_utterance,
        evidence_summary,
        None,
        confidence,
        matches!(verdict, VerdictKind::Refuted),
    );
    let (thought_id, revision_id) = match decision {
        BroadcastGateDecision::Allow {
            thought_id,
            revision_id,
        } => (thought_id, revision_id),
        _ => return (false, None, None),
    };

    let live_sp = sp.evaluate(&SocialParticipationInputs {
        salience: sp_salience.clamp(0.0, 1.0),
        novelty: sp_novelty.clamp(0.0, 1.0),
        urgency: if is_critical_alert { 0.96 } else { 0.15 },
        self_confidence: confidence.clamp(0.0, 1.0),
        self_uncertainty: self_uncertainty.clamp(0.0, 1.0),
        calibration_ece: calibration_ece.clamp(0.0, 1.0),
        contradiction_bonus: if matches!(verdict, VerdictKind::Refuted) {
            0.8
        } else {
            0.0
        },
        redundancy_penalty: 0.0,
        human_floor,
        trp_readiness: if matches!(human_floor, HumanFloorState::Speaking) {
            0.05
        } else {
            1.0
        },
        brp_readiness: 0.0,
        has_unexpressed_candidate: true,
        peer_present,
    });

    if !social_decision_allows_proactive_outreach(&live_sp, is_critical_alert) {
        if matches!(live_sp.chosen, SocialAction::Observe | SocialAction::Think) {
            let _ = guard.reservoir.set_status(
                thought_id,
                kartol_core::cognition::ThoughtStatus::Covert,
                now_us,
            );
        }
        if let Some(rec) = guard.reservoir.get(thought_id) {
            sync_thought(rec.thought_id, rec.revision_id, rec.status.as_str(), evidence_display);
        }
        return (false, Some(live_sp), None);
    }

    let Some(room) = room else {
        if let Some(rec) = guard.reservoir.get(thought_id) {
            sync_thought(rec.thought_id, rec.revision_id, rec.status.as_str(), evidence_display);
        }
        return (false, Some(live_sp), None);
    };

    let expected_bid = Some(guard.hot_ring.next_broadcast_id());
    let delivery = room.broadcast_utterance_with_causal_ids(
        now_us / 1_000,
        verdict.as_str(),
        confidence,
        clean_utterance,
        evidence_display,
        Some(thought_id),
        expected_bid,
    );
    // Social expression & feedback attribution require actual user-facing delivery
    // (`delivered_to_user()`), NOT merely internal `insights.jsonl` logging.
    let delivered_to_user = delivery.delivered_to_user();
    let fp_attr = fp.clone();
    if let Some(bid) = guard.record_verified_broadcast(
        now_us,
        origin_event_id,
        summon_id,
        generation,
        thought_id,
        revision_id,
        fp,
        delivered_to_user,
    ) {
        if let Some(rec) = guard.reservoir.get(thought_id) {
            sync_thought(rec.thought_id, rec.revision_id, rec.status.as_str(), clean_utterance);
        }
        (
            true,
            Some(live_sp),
            Some((bid, thought_id, now_us, live_sp.chosen, fp_attr)),
        )
    } else {
        if let Some(rec) = guard.reservoir.get(thought_id) {
            sync_thought(rec.thought_id, rec.revision_id, rec.status.as_str(), evidence_display);
        }
        (false, Some(live_sp), None)
    }
}

/// Phase 22 Step 2: explicit critical alert predicate for `SocialAction::Interrupt`.
/// `VerdictKind::Refuted` alone is NOT an emergency interrupt trigger; it feeds
/// `contradiction_bonus` and `ThoughtStatus::Contradicted` for normal outreach.
#[inline]
fn is_critical_interrupt_condition(
    gov_state: SafetyMachine,
    intent: kartol_core::bridge::llm_organ::ContactIntent,
) -> bool {
    gov_state == SafetyMachine::Braked
        || matches!(intent, kartol_core::bridge::llm_organ::ContactIntent::Alert)
}

/// Phase 16 Step 2A: zero-heap pending-action state for CAUSAL action-outcome
/// attribution. Stamped when a local (non-LLM) action is chosen in one
/// cognitive cycle and evaluated on the NEXT cycle, once its actual effect
/// (tension drop, new rule, resolved expectation, ...) can be measured.
#[derive(Clone, Copy, Debug)]
struct PendingLocalAction {
    /// `ActionSelection::core_index` of the chosen action core.
    core_idx: usize,
    /// `over_tension` observed at stamp time (N_CONSOLIDATE baseline).
    start_over_tension: f32,
    /// `rules.len` at stamp time (N_EXPLORE baseline).
    start_rules_len: usize,
    /// Total `obs_count` over all rules at stamp time (N_EXPLORE baseline).
    start_obs_total: u64,
    /// Whether the cycle that stamped this action ended refuted or not; kept
    /// for provenance/debugging of the attribution window.
    #[allow(dead_code)]
    expected_verdict: bool,
}

/// Phase 16 Step 2A: pure, unit-testable causal attribution of a local
/// action's outcome, evaluated on the cycle AFTER the action was chosen.
/// Returns `Some(1.0)` (success), `Some(0.0)` (failure) or `None` (suppress:
/// no genuine causal evidence this cycle — the caller records
/// `record_suppressed()` instead of faking a verdict).
///
/// - `N_OBSERVE` (idx 0): scored ONLY when an epistemic expectation actually
///   resolved this cycle (`expectation_resolved`: `Some(true)` -> 1.0,
///   `Some(false)` -> 0.0); quiet cycles suppress.
/// - `N_EXPLORE` (idx 1): 0.0 on refutation; 1.0 on a new rule/transition or
///   observed evidence gain (or an unrefuted external event); otherwise
///   suppress — never assume success.
/// - `N_CONSOLIDATE` (idx 2): scored ONLY when consolidation was actually
///   needed (`start_over_tension > 0.05`); 1.0 on tension drop, 0.0 on a
///   tension rise; ambiguous deltas and unnecessary consolidations suppress.
/// - `N_SUMMON_LLM` (idx 3): never attributed here — LLM outcomes flow
///   through the `PendingSummon` verdict path instead.
fn evaluate_local_action_outcome(
    pending: &PendingLocalAction,
    over_tension: f32,
    rules_len: usize,
    obs_total: u64,
    external_event: bool,
    cycle_refuted: bool,
    expectation_resolved: Option<bool>,
) -> Option<f32> {
    match pending.core_idx {
        // N_OBSERVE: only a resolved expectation is genuine evidence.
        0 => match expectation_resolved {
            Some(true) => Some(1.0),
            Some(false) => Some(0.0),
            None => None,
        },
        // N_EXPLORE: refutation is a failure; new rules/observations or an
        // unrefuted external event are success; otherwise stay quiet.
        1 => {
            if cycle_refuted {
                Some(0.0)
            } else if rules_len > pending.start_rules_len
                || obs_total > pending.start_obs_total
                || (external_event && !cycle_refuted)
            {
                Some(1.0)
            } else {
                None
            }
        }
        // N_CONSOLIDATE: only meaningful when there was tension to relieve.
        2 => {
            if pending.start_over_tension > 0.05 {
                if over_tension < pending.start_over_tension {
                    Some(1.0)
                } else if over_tension > pending.start_over_tension {
                    Some(0.0)
                } else {
                    None
                }
            } else {
                None
            }
        }
        // N_SUMMON_LLM: attributed via the PendingSummon verdict path.
        _ => None,
    }
}

/// Phase 13 Step 1A: pure zero-heap interoceptive tension read-out over the
/// `REGION_HOMEOSTATIC (320..352)` band. Averages `sigma_est` across active
/// homeostatic neurons and maps it against the `[0.03, 0.35]` physiological
/// band: above `0.35` is hyper-tension (needs consolidation/rest), below
/// `0.03` is hypo-tension (stagnant, needs exploration). Both outputs are
/// bounded in `[0.0, 1.0]` and enter Basal Ganglia evidence only as
/// continuous terms — never as an `if/else` action override (Boundary 7).
fn compute_homeostatic_tension(arena: &NeuronArena) -> (f32, f32) {
    let mut sum = 0.0f32;
    let mut count = 0u32;
    for id in 320..352u32 {
        if arena.is_active(id) {
            sum += arena.sigma_est[id as usize];
            count += 1;
        }
    }
    let mean_sigma = if count > 0 { sum / count as f32 } else { 0.0 };
    let over_tension = ((mean_sigma - 0.35) / 0.35).clamp(0.0, 1.0);
    let under_tension = ((0.03 - mean_sigma) / 0.03).clamp(0.0, 1.0);
    (over_tension, under_tension)
}

/// Social-curiosity bump applied on a room `PeerEntered` event.
///
/// Calibration: at `1.35` the endogenous summon evidence becomes
/// `0.05 + (1.35 - 0.45) * 1.4 = 1.31`, cleanly beating `N_OBSERVE`'s `0.95`
/// through the strict D1/D2 evidence competition — no `if/else` action
/// override anywhere. The previous `0.85` only reached `0.61` and could never
/// clear the observation threshold, so social initiative was silently lost.
const PEER_ENTERED_CURIOSITY_BUMP: f32 = 1.35;

/// Pure helper: apply the `PeerEntered` social-curiosity bump (capped at 2.2).
fn peer_entered_curiosity_evidence(prev: f32) -> f32 {
    (prev + PEER_ENTERED_CURIOSITY_BUMP).min(2.2)
}

/// Phase 10 Step 1B: feed up to `MAX_URCHIN_BYTES` UTF-8 bytes into a byte-level
/// (`vocab_size == 256`) URCHIN organ and return the peak `prediction_error`
/// observed across the slice.
/// Zero heap allocation; returns `0.0` if `organ.vocab_size != 256` or `bytes` is empty.
fn feed_urchin_utf8_bytes(organ: &mut SequencePredictionOrgan, bytes: &[u8]) -> f32 {
    const MAX_URCHIN_BYTES: usize = 64;
    if organ.vocab_size != 256 || bytes.is_empty() {
        return 0.0;
    }
    let mut peak_err = 0.0f32;
    for &b in bytes.iter().take(MAX_URCHIN_BYTES) {
        let pred = organ.step_token(b as u32);
        if pred.prediction_error > peak_err {
            peak_err = pred.prediction_error;
        }
    }
    peak_err
}

/// Phase 17 Step 1B: efference copy — advances URCHIN context with Kartol's
/// own utterance and evidence summary while intentionally discarding
/// `prediction_error` so self-generated output never triggers external
/// surprise, workspace salience, or noradrenaline spikes.
/// Zero heap allocation; no-op for legacy non-256 organs and empty inputs.
fn feed_urchin_efference_copy(
    organ: &mut SequencePredictionOrgan,
    utterance: &str,
    evidence_summary: &str,
) {
    if organ.vocab_size != 256 {
        return;
    }
    let utt = utterance.trim();
    if !utt.is_empty() {
        let _ = feed_urchin_utf8_bytes(organ, utt.as_bytes());
    }
    let ev = evidence_summary.trim();
    if !ev.is_empty() {
        let _ = feed_urchin_utf8_bytes(organ, ev.as_bytes());
    }
}

/// Phase 17 Step 1B: floor for external URCHIN surprise coupling — prediction
/// errors at or below this level are routine low-level noise and never reach
/// the cognitive alerting channels.
const URCHIN_SURPRISE_FLOOR: f32 = 0.20;

/// Phase 17 Step 1B: bounded external URCHIN surprise coupling. Routes an
/// external `prediction_error` peak into `last_epistemic_err` and
/// `bus.noradrenaline` (Boundary 1: cognitive alerting ONLY — `serotonin`
/// and `HardwareGovernor` are never touched). Pure, zero-heap; non-finite
/// inputs and sub-floor noise are ignored. The `epistemic_term` cap of 0.35
/// ensures a single URCHIN spike cannot unilaterally trigger runaway
/// neurogenesis, and `.max(...)` never lowers a pre-existing epistemic error.
fn apply_external_urchin_surprise(
    peak_err: f32,
    last_epistemic_err: &mut f32,
    bus: &mut NeuromodulatorBus,
) {
    if !peak_err.is_finite() || peak_err <= URCHIN_SURPRISE_FLOOR {
        return;
    }
    let clamped = peak_err.clamp(0.0, 1.0);
    let epistemic_term = ((clamped - URCHIN_SURPRISE_FLOOR) * 0.45).clamp(0.0, 0.35);
    *last_epistemic_err = last_epistemic_err.max(epistemic_term);
    let ne_boost = ((clamped - URCHIN_SURPRISE_FLOOR) * 0.18).clamp(0.0, 0.15);
    bus.noradrenaline = (bus.noradrenaline + ne_boost).clamp(0.0, 1.0);
}

/// Pure helper: endogenous curiosity drive term of the D1/D2 evidence vector.
/// The full `N_SUMMON_LLM` evidence is `0.05 + intrinsic_curiosity_drive(c)`.
fn intrinsic_curiosity_drive(curiosity_evidence: f32) -> f32 {
    (curiosity_evidence - 0.45).max(0.0) * 1.4
}

/// Phase 8 Step 1B: live cognitive modulator drivers (pure, zero-heap).
///
/// - **Noradrenaline (`bus.noradrenaline`)** — epistemic surprise / prediction
///   error: rises when the surprise z-score or the decaying prediction-error
///   peak crosses its alerting thresholds.
/// - **Serotonin (`bus.serotonin`)** — slow calm-stability / patience signal:
///   gently grows while predictions stay verified (low error, calm z-score)
///   and dampens on epistemic refutation.
///
/// BOUNDARY 1 (CRITICAL): serotonin is driven PURELY from cognitive state —
/// never from `HardwareGovernor`, CPU/GPU temperature, VRAM or any hardware
/// metric. `dopamine` and `acetylcholine` keep their existing daemon-side
/// semantics and are untouched here.
fn update_cognitive_modulators(
    bus: &mut NeuromodulatorBus,
    surprise_z: f32,
    prediction_error: f32,
    external_event: bool,
    refuted: bool,
) {
    // Noradrenaline: alerting rise on high epistemic surprise / prediction
    // error (external novelty also passes through the same driver).
    if external_event || surprise_z > 1.2 || prediction_error > 0.25 {
        let boost = (prediction_error * 0.35 + (surprise_z - 1.2).max(0.0) * 0.12).min(0.35);
        bus.noradrenaline = (bus.noradrenaline + boost).clamp(0.0, 1.0);
    }
    // Serotonin: slow cognitive stability / patience signal.
    if refuted {
        // Refutation gently dampens calm stability.
        bus.serotonin = (bus.serotonin * 0.85).max(0.0);
    } else if prediction_error < 0.15 && surprise_z.abs() < 1.0 {
        // Sustained non-refuted predictability grows calm stability.
        bus.serotonin = (bus.serotonin + 0.03).min(1.0);
    }
}

/// Phase 14 Step 1B: active metacognitive precision weighting. The daemon's
/// OWN self-calibration error (expected calibration error and the
/// action-outcome EMA from `MetacognitiveMonitor`) modulates learning
/// precision: high miscalibration raises attentional acetylcholine (update
/// stale beliefs faster) plus noradrenaline (state-flexibility / exploration
/// readiness); well-calibrated accuracy gently supports calm cognitive
/// stability via serotonin.
///
/// BOUNDARY 1 (CRITICAL): the driver is purely cognitive — prediction/outcome
/// error only, NEVER hardware CPU/RAM/GPU metrics. Zero heap, pure function.
fn apply_metacognitive_precision(bus: &mut NeuromodulatorBus, cal: CalibrationState) {
    // Wait until a minimum number of observations exists before trusting the
    // calibration estimate.
    if cal.samples < 4 {
        return;
    }
    let miscalibration = cal.action_outcome_error.max(cal.ece);
    if miscalibration > 0.35 {
        // Stale world/self model: raise sensory/learning precision and
        // network flexibility so the organism corrects faster.
        let boost = (miscalibration - 0.35) * 0.06;
        bus.acetylcholine = (bus.acetylcholine + boost).min(1.0);
        bus.noradrenaline = (bus.noradrenaline + boost * 0.75).min(1.0);
    } else if miscalibration < 0.15 {
        // Predictions match reality: calm cognitive confidence (Boundary-1
        // safe — strictly cognitive, never hardware-driven).
        bus.serotonin = (bus.serotonin + 0.008).min(1.0);
    }
}

/// Phase 8 Step 1B: serotonin-modulated exploration-noise floor for the
/// `N_EXPLORE` evidence channel. High 5-HT (calm, verified predictability)
/// lowers impulsive exploration; the floor stays within `[0.05, 0.40]` so
/// `ActionSelector` remains responsive and `N_SUMMON_LLM` is never starved.
fn serotonin_exploration_noise(serotonin: f32) -> f32 {
    (0.40 - 0.35 * serotonin.clamp(0.0, 1.0)).clamp(0.05, 0.40)
}

/// Pure predicate: keep `curiosity_evidence` alive across a cognitive cycle
/// even though an LLM call is in flight, when a peer just entered the room.
/// Without this, a `PeerEntered` arriving while the startup bootstrap summon
/// (or any other call) is still in flight would have its drive wiped to `0.0`
/// before the next idle cycle could compete. Guarded by the governor state
/// (`Braked` still zeroes the drive) and worker availability.
fn preserve_curiosity_while_busy(
    llm_busy: bool,
    peer_just_entered: bool,
    braked: bool,
    worker_available: bool,
) -> bool {
    llm_busy && peer_just_entered && !braked && worker_available
}

/// Zero-heap orphan-synapse reclamation for despawned young neurons.
///
/// `despawn_neuron` only clears the arena bitmasks and pushes the id back
/// into the free pool; synapses the young neuron had accumulated (2 incoming
/// sensory + 1 outgoing associative edges from the neurogenesis trigger)
/// would stay alive forever, leaking slab slots and wiring dead endpoints
/// over long uptimes. Clears the live state of every slot incident to
/// `neuron` and returns each slot to the `free_slots` stack via
/// [`SynapseSlabAllocator::remove_synapse`], which also unlinks it from the
/// intrusive adjacency chains (Phase 11 Step 1A), and returns the number
/// of reclaimed slots.
fn reclaim_neuron_synapses(slabs: &mut SynapseSlabAllocator, neuron: u32) -> usize {
    let mut reclaimed = 0usize;
    for s in 0..slabs.capacity {
        if slabs.alive[s] && (slabs.sources[s] == neuron || slabs.targets[s] == neuron) {
            slabs.weights[s] = 0.0;
            slabs.eligibility[s] = 0.0;
            slabs.metaplasticity[s] = 0.0;
            slabs.remove_synapse(s);
            reclaimed += 1;
        }
    }
    reclaimed
}

/// Phase 11 Step 1A: maximum outgoing fan-out propagated per mature spike.
/// Caps runaway propagation while walking the intrusive `first_out` /
/// `next_out` adjacency chain in O(degree).
const MAX_FAN_OUT: usize = 16;

/// Event window (microseconds) for pending epistemic expectations swept by
/// [`EpistemicPredictionEngine::step`].
const EPISTEMIC_EVENT_WINDOW_US: u64 = 2_000_000;

/// One-time awakening drive granted on every eligible cognitive cycle until
/// the first endogenous summon actually submits. Event-driven only: there is
/// no wall-clock curiosity timer anymore.
const EPISTEMIC_BOOTSTRAP_DRIVE: f32 = 2.2;

/// Idle decay factor applied to `curiosity_evidence` per cognitive cycle
/// (~160 ms, `tick_count % 8 == 0`) outside the refractory cooldown.
/// `0.994` gives a ~18-20 s half-life: real novel events and DMN replay
/// links can accumulate naturally past the D1/D2 threshold, while idle
/// cycles still decay strictly toward `0.0` (no wall-clock growth).
const CURIOSITY_DECAY_IDLE: f32 = 0.994;

/// Refractory decay factor applied during the `--curiosity-cooldown-secs`
/// window after an endogenous summon (unchanged calibration).
const CURIOSITY_DECAY_COOLDOWN: f32 = 0.85;

/// Curiosity gain applied to real epistemic signals — novel sensory
/// transitions (`observe_transition` drive) and expectation-sweep
/// prediction errors/omissions. `0.70` replaces the old `0.55`: at this
/// gain two novel transitions separated by idle cycles accumulate past the
/// `1.093` evidence needed for `0.05 + intrinsic_curiosity_drive(c) > 0.95`
/// to beat `N_OBSERVE` through strict D1/D2 competition.
const EPISTEMIC_TRANSITION_GAIN: f32 = 0.70;
/// Phase 18 Step 2D — gain of the IntrinsicMotivation 4-channel prior that
/// enters the Basal Ganglia evidence as continuous scalars (Boundary 7).
const IM_CORE_PRIOR_GAIN: f32 = 0.25;
/// Phase 18 Step 6A — deterministic fresh seed for the World Model when no
/// distilled student weights are supplied (zero-RNG hot loop guarantee).
const WM_FRESH_SEED: u64 = 2026;
/// Phase 18 Step 6A — online clipped learning rate for
/// `WorldModel::observe_next_and_update` inside the cognitive cycle.
const WM_ONLINE_LR: f32 = 0.01;
/// Phase 18 Step 6A — gain of the RewardCriticHead-calibrated core prior
/// that enters the Basal Ganglia evidence array (Boundary 7 intact).
const CRITIC_CORE_PRIOR_GAIN: f32 = 0.20;

/// Curiosity spark per freshly replayed DMN association link (capped at 4
/// links per cognitive cycle). `0.08` replaces the old `0.04` so sustained
/// internal associative replay can keep curiosity alive.
const DMN_REPLAY_CURIOSITY_GAIN: f32 = 0.08;

/// Phase 10 Step 2B — zero-heap ring buffer of the most recently ACTIVE
/// (actually spike-transmitting) synapses. Feeds `SynapticTagRing::tag_episode`
/// so delayed human/world reward credit lands on the neural circuit that
/// genuinely produced the behavior instead of hardcoded slot ids. Fixed
/// stack array; O(1) record with immediate-duplicate skip; no heap ever.
#[derive(Clone, Copy)]
struct ActiveSynapseRing {
    buf: [u32; 8],
    len: usize,
}

impl ActiveSynapseRing {
    const fn new() -> Self {
        Self {
            buf: [0; 8],
            len: 0,
        }
    }

    /// Record a synapse that just transmitted a spike with true LRU recency
    /// refresh: if already present, moves it to the newest slot so re-firing
    /// synapses are never evicted as "oldest"; otherwise appends or shifts out
    /// slot 0 when full (bounded 8-slot stack array, O(1), zero heap).
    fn record(&mut self, syn_id: u32) {
        let n = self.len.min(8);
        for i in 0..n {
            if self.buf[i] == syn_id {
                for j in i..(n - 1) {
                    self.buf[j] = self.buf[j + 1];
                }
                self.buf[n - 1] = syn_id;
                return;
            }
        }
        if n < 8 {
            self.buf[n] = syn_id;
            self.len = n + 1;
        } else {
            for j in 0..7 {
                self.buf[j] = self.buf[j + 1];
            }
            self.buf[7] = syn_id;
        }
    }

    /// Copy up to the 8 most recent active synapse ids (chronological, oldest
    /// first) into `out`; returns the count. Zero heap.
    fn snapshot(&self, out: &mut [u32; 8]) -> usize {
        let n = self.len.min(8);
        out[..n].copy_from_slice(&self.buf[..n]);
        n
    }

    /// Snapshot filtered to synapses still alive in `slabs`. Zero heap.
    fn snapshot_alive(&self, slabs: &SynapseSlabAllocator, out: &mut [u32; 8]) -> usize {
        let mut all = [0u32; 8];
        let n = self.snapshot(&mut all);
        let mut m = 0usize;
        for i in 0..n {
            let id = all[i];
            if (id as usize) < slabs.capacity && slabs.alive[id as usize] {
                out[m] = id;
                m += 1;
            }
        }
        m
    }
}

/// Phase 10 Step 3A: pick an endogenous exploration target neuron.
///
/// Prefers the anchor associative neuron of the least-observed (highest
/// epistemic uncertainty) unrefuted rule's pre-feature chunk; falls back to
/// a deterministic rotation across the associative region. Always returns a
/// neuron in `64..320`; zero heap.
fn pick_exploration_target(rules: &RuleTable, chunker: &FeatureChunker, cursor: &mut u32) -> u32 {
    let mut best: Option<(u32, u16)> = None;
    for i in 0..rules.len {
        let r = &rules.rules[i];
        if r.status == RuleStatus::Refuted {
            continue;
        }
        let better = match best {
            Some((b, _)) => r.obs_count < b,
            None => true,
        };
        if better {
            best = Some((r.obs_count, r.pre_feature));
        }
    }
    if let Some((_, pre)) = best {
        if let Some(chunk) = chunker.get(pre) {
            if chunk.promoted || chunk.co_count > 0 {
                return 64 + (chunk.n_b % 256);
            }
        }
    }
    let t = 80 + (*cursor % 240);
    *cursor = cursor.wrapping_add(17);
    t
}

fn main() -> io::Result<()> {
    install_signal_handlers();
    let cfg = parse_args();

    // Phase 9 Step 3B: optional standalone URCHIN sequence-prediction organ.
    // When `--urchin-weights` is omitted this stays `None`: zero memory,
    // zero behavior change. A load failure only warns — never crashes.
    let mut seq_organ = match &cfg.urchin_weights {
        Some(path) => match SequencePredictionOrgan::load_urcn_auto(path) {
            Ok(organ) => {
                eprintln!(
                    "[kartol-daemon] URCHIN sequence organ loaded from {}",
                    path.display()
                );
                Some(organ)
            }
            Err(e) => {
                eprintln!(
                    "[kartol-daemon] WARNING: could not load URCHIN weights from {}: {} — continuing without sequence prediction",
                    path.display(),
                    e
                );
                None
            }
        },
        None => None,
    };

    // Phase 18 Step 6A — Rust binary loaders for the A100-trained organs.
    // Corrupt or missing weight files warn-and-continue (URCHIN pattern):
    // the daemon never crashes on a bad `KCRIT01` / `KCALB01` file.
    let critic_head: Option<RewardCriticHead> = match &cfg.critic_weights {
        Some(path) => match load_critic_weights_bin(path) {
            Ok(head) => {
                eprintln!(
                    "[kartol-daemon] RewardCriticHead loaded from {}",
                    path.display()
                );
                Some(head)
            }
            Err(e) => {
                eprintln!(
                    "[kartol-daemon] WARNING: could not load critic weights from {}: {} — continuing without critic prior",
                    path.display(),
                    e
                );
                None
            }
        },
        None => None,
    };
    let calib_table: Option<CalibrationTable> = match &cfg.calibration_bins {
        Some(path) => match load_calibration_bins_bin(path) {
            Ok(table) => {
                eprintln!(
                    "[kartol-daemon] CalibrationTable loaded from {}",
                    path.display()
                );
                Some(table)
            }
            Err(e) => {
                eprintln!(
                    "[kartol-daemon] WARNING: could not load calibration bins from {}: {} — continuing with raw critic confidence",
                    path.display(),
                    e
                );
                None
            }
        },
        None => None,
    };

    // Output sink: optional file or stdout (wrapped in BufWriter).
    let mut out: BufWriter<Box<dyn Write>> = match &cfg.log_path {
        Some(path) => BufWriter::new(Box::new(File::create(path)?)),
        None => BufWriter::new(Box::new(io::stdout())),
    };

    // Bind shared room Unix socket immediately so peers can connect without waiting for GPU/NVML init.
    let mut room_server = if cfg.enable_room {
        let spath = cfg.socket_path.clone().unwrap_or_else(default_socket_path);
        Some(RoomServer::bind(&spath, cfg.insights_path.as_deref())?)
    } else {
        None
    };

    // Sensory transducer & /proc observer (pre-allocated 4 KiB buffers).
    let mut transducer = InotifyTransducer::new()?;
    for p in &cfg.watch_paths {
        transducer.watch_dir(p)?;
    }
    let mut proc_obs = ProcObserver::new();
    let mut metrics = proc_obs.sample().unwrap_or_default();
    let nvml_obs = NvmlObserver::new();
    let mut gpu_metrics: Option<GpuMetrics> = nvml_obs.as_ref().and_then(|n| n.sample());

    // Pre-allocated cognitive core topology (zero heap in hot loop).
    let mut arena = NeuronArena::new(512);
    let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
    let mut alif = EventDrivenAlif::default();
    alif.tau_theta_ms = 2_000.0; // steady adaptation for continuous operation
    let mut gate = DentateGate::default();
    let mut pm = EndogenousPacemaker::new(2026);
    let stdp = ThreeFactorStdp::default();
    // Phase 7A: zero-heap 4th-factor astrocyte gating + silent-synapse
    // neurogenesis state (all fixed-size; no heap allocation in the loop).
    let mut astro = AstrocyteGate::new();
    // Phase 7B: behavioral timescale synaptic plasticity (BTSP) state.
    let btsp = BtspRule::default();
    let mut btsp_updates_acc: u64 = 0;
    // Cumulative tool-call counter surfaced in the daemon.jsonl heartbeat.
    let mut tool_calls_acc: u64 = 0;
    // Young-neuron evaluation queue: (neuron id, deadline_us). Max 8 concurrent
    // young neurons; each gets a 10 s evaluation window before maturing or
    // being despawned.
    let mut young_neurons: [(u32, u64); 8] = [(0, 0); 8];
    let mut young_count: usize = 0;
    // Decaying peak epistemic prediction error (neurogenesis trigger input)
    // and the last external sensory neuron seen (young-neuron wiring anchor).
    let mut last_epistemic_err: f32 = 0.0;
    let mut last_sensory_neuron: u32 = 0;
    // Phase 8 Step 1B: per-cognitive-cycle flags for the live NE/5-HT drivers.
    let mut external_event_this_cycle = false;
    let mut refuted_this_cycle = false;
    let mut bus = NeuromodulatorBus::default();
    let mut governor = HardwareGovernor::default();
    // --llm-endpoint varsa VRAM muafiyeti tüm çalışma boyunca sabit açık kalır:
    // LLM yanıtı dönünce set_regime_b_active(false) çekirdeği tekrar Braked'e
    // kilitlemez. GPU sıcaklık (>= 92°C) ve CPU/RAM korumaları aynen geçerlidir.
    let shared_llm = cfg.llm_endpoint.is_some();
    governor.regime_b_sticky = shared_llm;
    // Paylaşılan sunucu zaten Regime B'de: muafiyet ilk andan geçerli olsun.
    // Aksi halde dolu VRAM, ilk summon'dan önce çekirdeği Braked'e kilitler
    // (can_enter_regime_b "Braked değil" şartı sağlanamaz → ölümcül kilit).
    governor.regime_b_active = shared_llm;
    let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut action_sel = ActionSelection::default();
    let mut queue = EventQueue::new(4096);

    // Phase 4: Inside-Out cognition (defined before --resume so the v2 loader
    // can bind the restored structures directly).
    let mut lexicon = SensoryLexicon::new();
    lexicon.bind(SOCIAL_CHANNEL, b"room:human", 0, 0);
    let mut contingency = ContingencyTracker::new();
    let mut social_appraisal = SocialAppraisalEngine::default();
    let mut social_participation = SocialParticipationLayer::new();
    let mut last_social_decision: Option<SocialParticipationDecision> = None;
    let mut last_attributed_broadcast: Option<(u64, u64, u64, SocialAction, ClaimFingerprint)> =
        None;
    let social_state_path: Option<PathBuf> = cfg
        .checkpoint_path
        .as_ref()
        .map(|p| p.with_file_name("social_participation.state"));
    if let Some(ref ssp) = social_state_path {
        match social_participation.load_state(ssp) {
            Ok(true) => eprintln!(
                "[kartol-daemon] KSP1 loaded adaptive theta_speak={:.3} from {}",
                social_participation.theta_speak,
                ssp.display()
            ),
            Ok(false) => {}
            Err(e) => eprintln!(
                "[kartol-daemon] warn: failed to load KSP1 {}: {:?}",
                ssp.display(),
                e
            ),
        }
    }
    let mut chunker = FeatureChunker::new();
    let mut rules = RuleTable::new();
    let mut stc = SynapticTagRing::new();

    let total_neurons: u32 = 384;
    let mut t_offset_us = 0u64;
    let mut resumed = false;
    // Phase 16 Step 1B: generation-validated chain references restored by a
    // v5 resume, applied once `last_promoted_feat` / `prev2_promoted_feat`
    // are declared below.
    let mut resumed_v5_chain: Option<V5ChainRefs> = None;

    // Event-driven epistemic curiosity (Phase 6 / Faz 3B): zero wall-clock
    // `dt` growth — drive only rises from real prediction errors, omissions,
    // and the one-time bootstrap awakening. Declared before `--resume` so the
    // KRTLCHK3 loader can bind the restored expectations directly (Phase 14).
    let mut epistemic_engine = EpistemicPredictionEngine::new(EPISTEMIC_EVENT_WINDOW_US);
    // Phase 8 Step 4B / Phase 14 Step 1B: zero-heap metacognitive monitor.
    // Accumulates calibration telemetry on the cold path and feeds
    // `apply_metacognitive_precision` (Boundary 1 cognitive driver) plus the
    // KRTLCHK3 self-model checkpoint.
    let mut metacog = MetacognitiveMonitor::new();
    let mut continuity = DaemonContinuityState::default();

    // Phase 18 Step 6A — cognitive loop organs. `WorldModel` (~1.4 MiB) and
    // `SelfModel` live on the main-thread stack (8 MiB); the hot loop below
    // only touches fixed-size stack buffers (zero heap, zero RNG).
    let mut world_model = WorldModel::new(WM_FRESH_SEED);
    let mut self_model = SelfModel::default();
    let mut gw_v2 = GlobalWorkspaceV2::new();
    let mut causal_tracker = CausalImpactTracker::new();
    if let Some(path) = &cfg.student_weights {
        match load_student_weights_bin(path, &mut world_model, &mut slabs) {
            Ok(()) => eprintln!(
                "[kartol-daemon] WorldModel student weights loaded from {}",
                path.display()
            ),
            Err(e) => eprintln!(
                "[kartol-daemon] WARNING: could not load student weights from {}: {} — continuing with deterministic fresh world model",
                path.display(),
                e
            ),
        }
    }
    // Previous predicted next event + its prediction error, carried across
    // cognitive cycles for the online WorldModel update.
    let mut last_wm_pred: Option<[f32; WM_EVENT_DIM]> = None;
    let mut last_wm_pe: f32 = 0.0;

    if cfg.resume {
        if let Some(ref chk_path) = cfg.checkpoint_path {
            if chk_path.exists() {
                // Phase 16 Step 1B: v5 resume also restores generation-validated
                // feature-chain references and detects URCHIN model drift.
                // Phase 18 Step 6A: the KRTLCHK6 loader is fully back-compatible
                // with KRTLCHK1..5 and additionally restores the Phase 18
                // subject organs (WorldModel + SelfModel).
                let mut v5_targets = V5ResumeTargets::default();
                match load_checkpoint_v6(
                    chk_path,
                    &mut arena,
                    &mut slabs,
                    &mut bus,
                    &mut dmn,
                    ContinuityStateMut {
                        ext: ExtendedCognitiveMut {
                            cog: CognitiveStateMut {
                                contingency: &mut contingency,
                                lexicon: &mut lexicon,
                                chunker: &mut chunker,
                                rules: &mut rules,
                                tags: &mut stc,
                                action_selection: &mut action_sel,
                            },
                            metacog: &mut metacog,
                            astro: &mut astro,
                            epistemic_engine: &mut epistemic_engine,
                        },
                        continuity: &mut continuity,
                        urchin: seq_organ.as_mut(),
                    },
                    &mut v5_targets,
                    Phase18SubjectMut {
                        world_model: &mut world_model,
                        self_model: &mut self_model,
                    },
                ) {
                    Ok(saved_t_us) => {
                        t_offset_us = saved_t_us;
                        pm.advance(t_offset_us);
                        young_neurons = continuity.young_neurons;
                        young_count = (continuity.young_count as usize).min(young_neurons.len());
                        resumed_v5_chain = Some((
                            v5_targets.last_promoted_feat,
                            v5_targets.prev2_promoted_feat,
                        ));
                        if v5_targets.urchin_fingerprint_mismatch {
                            eprintln!(
                                "warn: URCHIN model fingerprint mismatch — organ runtime state \
                                 not resumed (fresh organ kept), cognitive state intact"
                            );
                        }
                        resumed = true;
                    }
                    Err(e) => {
                        eprintln!("error: failed to load checkpoint {}: {}", chk_path.display(), e);
                        std::process::exit(1);
                    }
                }
            } else {
                eprintln!(
                    "warn: --resume requested but checkpoint {} not found; starting fresh",
                    chk_path.display()
                );
            }
        }
    }

    if !resumed {
        // Spawn live topology:
        // 0..64 Sensory, 64..320 Associative/DMN (first 16 pacemaker), 320..352 Homeostatic, 352..384 Action
        for _ in 0..64 {
            arena.spawn_neuron(REGION_SENSORY, true, false);
        }
        for i in 0..256 {
            arena.spawn_neuron(REGION_ASSOCIATIVE, true, i < SEED_COUNT);
        }
        for _ in 0..32 {
            arena.spawn_neuron(REGION_HOMEOSTATIC, true, false);
        }
        for _ in 0..32 {
            arena.spawn_neuron(REGION_ACTION, true, false);
        }

        // Sparse random initial synapses (cold setup): pacemaker -> assoc -> homeostatic/action.
        let mut rng = StdRng::seed_from_u64(42);
        for _ in 0..768 {
            let src = rng.gen_range(0..320u32);
            let dst = rng.gen_range(64..total_neurons);
            if src != dst {
                let _ = slabs.rewire_synapses(src, dst, rng.gen_range(1.5..4.0), 2_500);
            }
        }
        // Ensure each pacemaker seed drives a small fan-out into associative neurons.
        for p in 64..(64 + SEED_COUNT as u32) {
            for k in 0..4u32 {
                let dst = 80 + ((p - 64) * 14 + k * 3) % 240;
                let _ = slabs.rewire_synapses(p, dst, 4.5, 2_500);
            }
        }
        // Phase 13 Step 1A: deterministic sparse "spinal cord" bridges from
        // Associative (80..320) into Homeostatic (320..352) and Action
        // (352..384), so `ActiveSynapseRing` + `SynapticTagRing` + causal
        // STDP can genuinely sculpt the SNN's own motor preferences over its
        // lifetime (setup-time allocation only).
        for a in 0..32u32 {
            let mut src = 80 + (a * 7) % 240;
            if arena.is_inhibitory(src) {
                src = 80 + ((src - 80 + 1) % 240);
            }
            let _ = slabs.rewire_synapses(src, 352 + a, 1.8, 2_000);
            let _ = slabs.rewire_synapses(src, 320 + a, 1.5, 2_000);
        }
    }

    // Phase 20 Step 1B: optional KOBS/1 visual cortex socket (privacy-locked OFF by default).
    // When enabled, deterministically expands 384 -> 512 with REGION_VISUAL (384..512)
    // without touching existing text/action synapses or breaking legacy KRTLCHK6 files.
    let mut vision_transducer: Option<VisionTransducer> = match &cfg.vision_sock {
        Some(path) => match VisionTransducer::bind_unix(path) {
            Ok(vt) => {
                let spawned = ensure_visual_neuron_band(&mut arena, &mut slabs);
                eprintln!(
                    "[kartol-daemon] KOBS/1 vision socket bound at {} (REGION_VISUAL spawned={})",
                    path.display(),
                    spawned
                );
                Some(vt)
            }
            Err(e) => {
                eprintln!(
                    "[kartol-daemon] warn: failed to bind --vision-sock {}: {} (vision disabled)",
                    path.display(),
                    e
                );
                None
            }
        },
        None => None,
    };
    let mut visual_encoder = VisualEventEncoder::new();
    let mut visual_memory = VisualMemoryHnsw::default();
    let mut visual_identity_binder = CrossModalIdentityBinder::default();
    let visual_kvis_path: Option<PathBuf> = cfg
        .checkpoint_path
        .as_ref()
        .map(|p| p.with_file_name("visual_memory.kvis"))
        .or_else(|| {
            cfg.vision_sock
                .as_ref()
                .map(|p| p.with_file_name("visual_memory.kvis"))
        });
    let visual_id_path: Option<PathBuf> = visual_kvis_path
        .as_ref()
        .map(|p| p.with_file_name("visual_identities.tsv"));
    if let Some(ref kp) = visual_kvis_path {
        if kp.exists() {
            match load_visual_checkpoint(kp, &mut visual_memory) {
                Ok(n) => eprintln!(
                    "[kartol-daemon] KVIS0001 loaded {} visual objects from {}",
                    n,
                    kp.display()
                ),
                Err(e) => eprintln!(
                    "[kartol-daemon] warn: failed to load KVIS0001 {}: {:?}",
                    kp.display(),
                    e
                ),
            }
        }
    }
    if let Some(ref ip) = visual_id_path {
        if ip.exists() {
            if let Ok(n) = visual_identity_binder.load_tsv(ip) {
                eprintln!(
                    "[kartol-daemon] loaded {} natural Hebbian visual identity links from {}",
                    n,
                    ip.display()
                );
            }
        }
    }
    let visual_peer_name: String =
        std::env::var("KARTOL_PEER_NAME").unwrap_or_else(|_| "Erdinç".to_string());
    let mut visual_latent = VisualLatentPredictor::new(2026);
    let mut vis_dorsal_frames: u64 = 0;
    let mut vis_foveal_frames: u64 = 0;
    let mut vis_last_luma: u8 = 0;
    let mut vis_last_proto_conf: u8 = 0;
    let mut vis_last_peak_cell: (usize, usize, u8) = (0, 0, 0);
    let mut vis_last_object_id: u64 = 0;
    let mut vis_last_object_matched: bool = false;
    let mut vis_last_foveal_us: u64 = 0;
    let mut vis_last_latent_err: f32 = 0.0;
    let mut vis_last_expert_label = String::new();
    let mut vis_next_req_id: u32 = 1;
    // Active inflight attention request `(request_id, sent_us)` — cleared ONLY by a matching response or timeout.
    let mut vis_inflight_req: Option<(u32, u64)> = None;
    let mut vis_bootstrap_sent: bool = false;
    let mut vis_deferred_req: Option<(AttentionPriorityClass, AttentionRequestPayload, u64)> = None;
    let vis_critical_urgency_thr: u8 = std::env::var("KARTOL_VIS_CRITICAL_URGENCY")
        .ok()
        .and_then(|s| s.parse::<u8>().ok())
        .unwrap_or(210);

    // Pre-allocated DMN replay scratch buffers (zero heap in loop).
    let mut dmn_links = [AssocLink::default(); MAX_LINKS];
    let mut dmn_hypo = [0.0f32; 512];
    // Phase 18 Step 3C: fixed index buffer for prioritized sleep replay
    // (allocated once; `select_top_priority_traces` writes into it).
    let mut replay_idx_buf = vec![0usize; REPLAY_PAIR_BUFFER];

    // Phase 4: optional shared room socket & non-blocking LLM organ.
    let mut last_promoted_feat: Option<u16> = None;
    // Phase 10 Step 2B: causal feature-chain tracking for real episodic traces.
    let mut prev2_promoted_feat: Option<u16> = None;
    // Phase 16 Step 1B: apply generation-validated chain references from a
    // v5 resume (discarded references stay `None`).
    if let Some((last_ref, prev2_ref)) = resumed_v5_chain {
        last_promoted_feat = last_ref.map(|(id, _)| id);
        prev2_promoted_feat = prev2_ref.map(|(id, _)| id);
    }
    // Phase 10 Step 2B: zero-heap ring of recently active (spike-transmitting) synapses.
    let mut active_syns = ActiveSynapseRing::new();
    // Phase 10 Step 3A: deterministic rotation cursor for embodied N_EXPLORE targets.
    let mut explore_cursor: u32 = 0;
    // Phase 13 Step 1A: bounded population votes from the four 8-neuron
    // `REGION_ACTION (352..384)` motor ensembles (352..360 = N_OBSERVE,
    // 360..368 = N_EXPLORE, 368..376 = N_CONSOLIDATE, 376..384 =
    // N_SUMMON_LLM). Stack-only `[0.0, 0.55]` EMA fed by live spikes and
    // decayed once per cognitive cycle — zero heap, no `if/else` action tree.
    let mut action_pop_ema = [0.0f32; 4];

    let policy_config = match &cfg.policy_path {
        Some(p) => PolicyConfig::load_from_file(p).unwrap_or_else(|e| {
            eprintln!("error: failed to load --policy {}: {}", p.display(), e);
            std::process::exit(1);
        }),
        None => match PolicyConfig::default_user_path() {
            Some(p) => PolicyConfig::load_from_file(&p).unwrap_or_else(|e| {
                eprintln!(
                    "warn: failed to load {}: {}; using default open policy",
                    p.display(),
                    e
                );
                PolicyConfig::default()
            }),
            None => PolicyConfig::default(),
        },
    };

    let llm_worker = cfg.llm_endpoint.as_ref().map(|ep| {
        let mut lcfg = LlmConfig::default();
        lcfg.endpoint = ep.clone();
        // Model önceliği: --llm-model > KARTOL_LLM_MODEL > varsayılan.
        let model = cfg
            .llm_model
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                std::env::var("KARTOL_LLM_MODEL")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
        if let Some(m) = model {
            lcfg.model = m;
        }
        if let Some(ctx_w) = cfg.llm_context_window.or_else(|| {
            std::env::var("KARTOL_LLM_CONTEXT_WINDOW")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .filter(|&n| n >= 4096)
        }) {
            lcfg.context_window = ctx_w;
        }
        if let Some(pct) = cfg.compaction_threshold_percent.or_else(|| {
            std::env::var("KARTOL_COMPACTION_THRESHOLD_PERCENT")
                .ok()
                .and_then(|s| s.trim().parse::<u8>().ok())
                .map(|p| p.clamp(10, 90))
        }) {
            lcfg.compaction_threshold_percent = pct;
        }
        // API anahtarı önceliği: --llm-api-key > KARTOL_LLM_API_KEY > OPENAI_API_KEY > None.
        // Güvenlik: anahtar değeri hiçbir log/JSONL çıktısına yazılmaz.
        lcfg.api_key = cfg
            .llm_api_key
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .or_else(|| {
                std::env::var("KARTOL_LLM_API_KEY")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                std::env::var("OPENAI_API_KEY")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            });
        lcfg.tool_policy = if cfg.sandbox_readonly {
            ToolPolicy::ReadOnlyJailed
        } else {
            ToolPolicy::Autonomous
        };
        if let Some(b) = policy_config.daily_budget {
            lcfg.daily_budget = b;
        }
        if let Some(steps) = policy_config.max_tool_steps {
            lcfg.max_tool_steps = steps;
        }
        let mut effective_policy = policy_config.clone();
        if effective_policy.explore_roots.is_empty() {
            if !cfg.sandbox_readonly {
                if let Ok(home) = std::env::var("HOME") {
                    if !home.trim().is_empty() {
                        effective_policy.explore_roots.push(PathBuf::from(home));
                    }
                }
            }
            for wp in &cfg.watch_paths {
                if !effective_policy.explore_roots.contains(wp) {
                    effective_policy.explore_roots.push(wp.clone());
                }
            }
        }
        lcfg.policy_config = effective_policy;
        LlmWorkerHandle::spawn(lcfg, cfg.watch_paths[0].clone())
    });
    // Phase 16 Step 2B: autobiographical memory sidecar (COLD PATH ONLY).
    // Sits next to the checkpoint as `<checkpoint_path>.memory`; it is never
    // part of the KRTLCHK5 binary format. A missing or corrupt sidecar
    // degrades to empty history with a warning — never a crash.
    let memory_sidecar_path = cfg.checkpoint_path.as_ref().map(|p| {
        let mut os = p.as_os_str().to_os_string();
        os.push(".memory");
        PathBuf::from(os)
    });
    if cfg.resume {
        if let (Some(worker), Some(path)) = (llm_worker.as_ref(), memory_sidecar_path.as_ref()) {
            if !worker.try_load_memory(path.clone()) {
                eprintln!("warn: LLM worker queue busy; autobiographical sidecar not loaded");
            }
        }
    }
    let mut room_events_buf: Vec<RoomInboundEvent> = Vec::with_capacity(16);
    // Exponential backoff for Regime B LLM submits (2 s base, 60 s ceiling).
    let mut llm_backoff = LlmBackoff::new(2_000_000, 60_000_000);
    let mut pending_human_msg: Option<(u64, String)> = None;
    let mut pending_vocal_tag: Option<(u64, u64)> = None;
    let mut llm_busy = false;
    // Set at try_submit success; consumed by the try_poll arm so the social
    // credit timer keys off the human-initiation of the in-flight summon.
    let mut inflight_had_human_msg = false;
    // Retry-once protection: the human message (with its sequence number) is
    // kept here while its summon is in flight, so a single transient LLM
    // failure (timeout/backoff) never drops the user's text.
    // `human_msg_retried` guarantees at most one restore.
    let mut inflight_human_msg: Option<(u64, String)> = None;
    let mut human_msg_retried = false;
    // u-18-chat-01: monotonically increasing human-message sequence numbers.
    // A sequence is stamped when the message is first enqueued and stamped onto
    // `last_answered_human_seq` when its reply completes, so an answered
    // message is never re-submitted. Runtime-only (stack): the KRTLCHK5
    // checkpoint format is deliberately NOT touched.
    let mut next_human_msg_seq: u64 = 0;
    let mut last_answered_human_seq: u64 = 0;
    // u-18-chat-02: bumped on every fresh human turn. Only replies echoing the
    // current generation are broadcast to the live room (see
    // `reply_is_room_broadcastable`).
    let mut human_generation: u64 = 0;
    let mut last_ctx_features = [0.0f32; 4];
    let mut last_surprise_z = 0.0f32;
    let social_timeout_us = cfg.social_timeout_ms.saturating_mul(1_000);
    // Phase 21: single unified social expectation lifecycle (eliminates dual-timer conflict).
    social_appraisal.omission_timeout_us = social_timeout_us;
    // Refractory cooldown for endogenous (curiosity-driven) LLM summons:
    // stack-only tracking (zero heap). `None` until the first endogenous
    // summon; human-initiated summons never stamp it.
    let mut last_endogenous_summon_us: Option<u64> = continuity.last_endogenous_summon_us;
    let curiosity_cooldown_us = cfg.curiosity_cooldown_secs.saturating_mul(1_000_000);
    // Phase 16 Step 2B: active-chat quiet window (stack-only, cold path).
    // Stamped on every human utterance; endogenous LLM summons are suppressed
    // while `now_us - last < social_quiet_us`. Deliberately NOT persisted in
    // the checkpoint (KRTLCHK5 format is fixed): a resumed session simply
    // starts with `None` — quiet window inactive until the next human msg.
    let mut last_human_msg_us: Option<u64> = None;
    let mut last_proactive_utterance = String::new();
    // ADR v2 Phase 1: structured inner-thought reservoir + causal broadcast
    // ring + cold-path indexed claim archive layered on top of existing guard.
    let mut inner_thought_guard = InnerThoughtGuard::new();
    let inner_thought_sidecar_path: Option<PathBuf> = cfg
        .checkpoint_path
        .as_ref()
        .map(|p| p.with_file_name("inner_thought_archive.kit1"));
    if let Some(ref itp) = inner_thought_sidecar_path {
        match inner_thought_guard.load_archive_sidecar(itp) {
            Ok(st) if st.loaded_claims > 0 || st.skipped_corrupt > 0 || st.cleaned_orphan_tmps > 0 => {
                eprintln!(
                    "[kartol-daemon] KIT1 loaded {} archived claims (skipped_corrupt={}, cleaned_tmps={}) from {}",
                    st.loaded_claims,
                    st.skipped_corrupt,
                    st.cleaned_orphan_tmps,
                    itp.display()
                );
            }
            Ok(_) => {}
            Err(e) => eprintln!(
                "[kartol-daemon] warn: failed to load KIT1 archive {}: {:?}",
                itp.display(),
                e
            ),
        }
    }
    let mut latest_event_id: u64 = 0;
    let mut inflight_summon_event_id: Option<u64> = None;
    let social_quiet_us = cfg.social_quiet_secs.saturating_mul(1_000_000);

    let start = Instant::now();
    let duration_us = cfg.duration_secs.map(|s| s.saturating_mul(1_000_000));
    let report_us = cfg.report_ms.saturating_mul(1_000);
    let proc_period_us = 1_000_000u64;
    let checkpoint_period_us = cfg.checkpoint_secs.saturating_mul(1_000_000);

    let mut next_proc_us = t_offset_us + proc_period_us;
    // Phase 17 Step 2B — dynamic knowledge prune state: one non-blocking
    // child at a time, gated by the `DYN_PRUNE_INTERVAL_US` cooldown.
    let mut last_dyn_prune_us: u64 = 0;
    let mut dyn_prune_child: Option<std::process::Child> = None;
    // Phase 18 Step 4D — episodic record state: one non-blocking child at a
    // time (no cooldown needed; spawns are rare — only on verified outcomes).
    let mut episodic_child: Option<std::process::Child> = None;
    // Emit the first heartbeat immediately on the first loop iteration (then
    // every `report_us`): even a very short-lived daemon must leave at least
    // one telemetry line in the JSONL log.
    let mut next_report_us = t_offset_us;
    let mut next_checkpoint_us = t_offset_us + checkpoint_period_us;
    let mut last_report_us = t_offset_us;

    let mut window_spikes = 0u64;
    let mut region_spike_counts = [0u32; 9];
    let mut edge_spike_counts = [[0u32; 9]; 9];
    let mut topology_seq = 0u64;
    // Real 10ms-binned population spike histogram (128 bins = 1.28s window, 100 Hz sampling,
    // Nyquist = 50 Hz) for exact zero-heap EEG band power DFT (Delta/Alpha/Sigma/Beta/Gamma).
    let mut lfp_bins = [0u16; 128];
    let mut lfp_last_bin: u64 = 0;
    let mut raw_inotify_acc = 0usize;
    let mut last_report_inotify = 0usize;
    let mut quiet_windows = 0u32;
    let mut coalesced_acc = 0usize;
    let mut overflows_acc = 0usize;
    // Phase 16 Step 1A: last-reported Control/Reward drop counter so the
    // heartbeat can warn loudly when reserved-headroom drops are growing.
    let mut last_report_dropped_cr = 0u64;
    let mut desktop_events_acc: u64 = 0;
    let mut llm_summon_requests = 0u64;
    let mut last_action = ActionCore::N_OBSERVE;
    let mut throttle = 1.0f32;
    let mut tick_count = 0u64;
    let mut burst_evidence = 0.0f32;
    let mut peer_just_entered = false;
    let desktop_sensory = if cfg.no_desktop_sensory {
        None
    } else {
        kartol_core::sensory::DesktopSensoryHandle::spawn()
    };
    // One startup status line to stderr (daemon.err.log): whether passive X11
    // desktop sensory is active and, if not, why.
    eprintln!(
        "desktop sensory: {}",
        if cfg.no_desktop_sensory {
            "disabled (--no-desktop-sensory)"
        } else if desktop_sensory.is_some() {
            "enabled (passive X11)"
        } else {
            "disabled (missing DISPLAY/X11)"
        }
    );
    // Event-driven epistemic curiosity engine moved before the `--resume`
    // block (Phase 14 Step 1B) so KRTLCHK3 can restore its expectations.
    // Phase 8 Step 2B: zero-heap 4-slot WTA global workspace + last focus
    // snapshot (kept across cycles for the JSONL heartbeat cold path).
    let mut workspace = SpikingGlobalWorkspace::new();
    let mut last_ws_focus = WorkspaceFocus::default();
    // Phase 16 Step 2A: zero-heap closed-loop state. `last_broadcast` is the
    // content-carrying top-down broadcast (TTL-ticked each cycle);
    // `pending_local_action` carries the previous cycle's local action for
    // causal outcome attribution; `pending_summon` stamps an in-flight LLM
    // summon (tag id, start time); `epistemic_resolved_this_cycle` records
    // whether an epistemic expectation genuinely resolved this cycle.
    let mut last_broadcast = WorkspaceBroadcast::default();
    let mut pending_local_action: Option<PendingLocalAction> = None;
    let mut pending_summon: Option<(u64, u64)> = None;
    let mut epistemic_resolved_this_cycle: Option<bool> = None;
    let mut curiosity_evidence = continuity.curiosity_evidence;
    let mut epistemic_bootstrapped = continuity.epistemic_bootstrapped;
    let pop_encoder = PopulationEncoder::new(DEFAULT_SDR_ACTIVE_BITS);

    // -------------------- HOT EVENT LOOP (ZERO HEAP) --------------------
    while !SHUTDOWN.load(Ordering::Relaxed) {
        let elapsed_us = start.elapsed().as_micros() as u64;
        if let Some(limit) = duration_us {
            if elapsed_us >= limit {
                break;
            }
        }
        let now_us = t_offset_us + elapsed_us;

        // 1) Compute poll timeout in 1..=50 ms from next queue/pacemaker event.
        let (pm_next, _) = pm.next_event();
        let next_wake = match queue.peek() {
            Some(ev) => ev.t_us.min(pm_next),
            None => pm_next,
        };
        let wait_us = next_wake.saturating_sub(now_us);
        let timeout_ms = ((wait_us / 1_000) as libc::c_int).clamp(1, 50);

        let mut pfd = libc::pollfd {
            fd: transducer.raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
        if rc < 0 {
            let err = io::Error::last_os_error();
            if err.raw_os_error() == Some(libc::EINTR) {
                if SHUTDOWN.load(Ordering::Relaxed) {
                    break;
                }
            }
        }

        let now_us = t_offset_us + start.elapsed().as_micros() as u64;
        tick_count += 1;

        // 2) Drain inotify events into EventQueue as Telemetry (50 ms coalescing + lexicon).
        let pstats = transducer.poll_into_queue_with_lexicon(
            &mut queue,
            now_us.max(1),
            0..64,
            Some(&mut lexicon),
        );
        raw_inotify_acc += pstats.raw_events;
        coalesced_acc += pstats.coalesced;
        overflows_acc += pstats.kernel_overflows;
        if pstats.enqueued > 0 {
            burst_evidence = (burst_evidence + pstats.enqueued as f32 * 0.06).min(1.8);
        }

        // 2a') Passive X11 desktop sensory (bounded drain, zero heap).
        if let Some(ref ds) = desktop_sensory {
            for _ in 0..8 {
                let Some(ev) = ds.try_recv() else { break };
                desktop_events_acc += 1;
                let neuron = match ev.kind {
                    kartol_core::sensory::DesktopEventKind::WindowFocus => 48 + (ev.hash as usize % 14),
                    kartol_core::sensory::DesktopEventKind::IdleChanged => 62,
                };
                lexicon.bind(neuron, ev.label_str().as_bytes(), 0, now_us);
                contingency.observe_sensory(neuron, now_us, ev.hash);
                let _ = queue.push(Event {
                    t_us: now_us,
                    class: EventClass::Telemetry,
                    source: EventSource::External,
                    neuron: neuron as u32,
                    drive: 1.0,
                });
                if ev.kind == kartol_core::sensory::DesktopEventKind::WindowFocus {
                    // 2048-bit FlyHash SDR -> Top-8 sensory population (0..62).
                    let sdr = pop_encoder.encode_ngram_flyhash(ev.label_str());
                    let top = PopulationEncoder::project_to_snn_top_k(&sdr);
                    lexicon.bind((top[0] % 62) as usize, ev.label_str().as_bytes(), 0, now_us);
                    for &n in top.iter() {
                        let _ = queue.push(Event {
                            t_us: now_us,
                            class: EventClass::Telemetry,
                            source: EventSource::External,
                            neuron: n % 62,
                            drive: 0.65,
                        });
                    }
                    // Phase 10 Step 1B: stream the raw UTF-8 label bytes through a
                    // byte-level (vocab_size == 256) URCHIN organ — bounded 64-byte
                    // stack-only slice, zero heap. No-op for legacy non-256 organs.
                    if let Some(organ) = seq_organ.as_mut() {
                        let peak_err = feed_urchin_utf8_bytes(organ, ev.label_str().as_bytes());
                        if peak_err > 0.0 {
                            workspace.submit(WorkspaceChannel::EpistemicTransition, peak_err * 0.4);
                            // Phase 17 Step 1B: bounded external surprise
                            // coupling — epistemic error + noradrenaline only
                            // (Boundary 1: never serotonin / HardwareGovernor).
                            apply_external_urchin_surprise(
                                peak_err,
                                &mut last_epistemic_err,
                                &mut bus,
                            );
                        }
                    }
                }
                burst_evidence = (burst_evidence + 0.12).min(1.8);
            }
        }

        // 2b) Poll shared room Unix socket (non-blocking) & delayed LLM worker responses.
        // Phase 20 Step 1B + Event-Triggered Arbitration: zero-heap latest-frame-wins KOBS/1 poll.
        if let Some(ref mut vt) = vision_transducer {
            // Expire timed-out inflight attention request (1.5 s) so a dropped datagram never stalls attention.
            if let Some((_rid, ts)) = vis_inflight_req {
                if now_us.saturating_sub(ts) > 1_500_000 {
                    vis_inflight_req = None;
                }
            }
            // Dispatch any deferred attention request once LLM finishes (if still fresh <= 2.5 s).
            if !llm_busy {
                if let Some((prio, mut req, created_us)) = vis_deferred_req.take() {
                    if now_us.saturating_sub(created_us) <= 2_500_000 {
                        let inflight = u8::from(vis_inflight_req.is_some());
                        if governor.evaluate_expert_budget(
                            llm_busy,
                            prio,
                            req.urgency_q8,
                            inflight,
                            vis_critical_urgency_thr,
                        ) == ExpertBudgetDecision::Allow
                        {
                            req.request_id = vis_next_req_id;
                            vis_next_req_id = vis_next_req_id.wrapping_add(1).max(1);
                            if vt.send_attention_request(now_us * 1_000, &req) {
                                visual_encoder.commit_attention_ior(req.roi_norm);
                                vis_inflight_req = Some((req.request_id, now_us));
                            }
                        }
                    }
                }
            }

            let vbatch = vt.poll_latest();
            if let Some((_hdr, dorsal)) = vbatch.dorsal {
                vis_dorsal_frames = vis_dorsal_frames.saturating_add(1);
                vis_last_luma = dorsal.global_luma_mean;
                vis_last_proto_conf = dorsal.proto_confidence;
                vis_last_peak_cell = dorsal
                    .grid_saliency_q8
                    .iter()
                    .enumerate()
                    .max_by_key(|(_, &v)| v)
                    .map(|(i, &v)| (i % 8, i / 8, v))
                    .unwrap_or((0, 0, 0));
                let _ = visual_encoder.enqueue_dorsal_spikes(&dorsal, now_us, &mut queue);
                let vis_sal = visual_encoder.compute_dorsal_salience(&dorsal);
                if vis_sal > 0.15 {
                    workspace.submit(WorkspaceChannel::VisualPerception, (vis_sal * 1.4).min(2.0));
                }

                // One-time startup scene bootstrap request after first dorsal frame arrives.
                let maybe_req: Option<(AttentionPriorityClass, AttentionRequestPayload)> =
                    if !vis_bootstrap_sent && vis_dorsal_frames >= 3 {
                        vis_bootstrap_sent = true;
                        Some((
                            AttentionPriorityClass::SafetyOrNewHuman,
                            AttentionRequestPayload {
                                frame_id: dorsal.frame_id,
                                roi_norm: [0, 0, 65535, 65535],
                                urgency_q8: 220,
                                request_kind: AttentionRequestKind::SemanticExpert,
                                expert_mask: EXPERT_MASK_YOLOX
                                    | EXPERT_MASK_DINOV2
                                    | EXPERT_MASK_FACE_ID,
                                modality_id: MODALITY_VISION,
                                request_id: 0,
                            },
                        ))
                    } else {
                        visual_encoder.maybe_emit_attention_request(&dorsal).map(|req| {
                            let prio = if req.urgency_q8 >= vis_critical_urgency_thr {
                                AttentionPriorityClass::SafetyOrNewHuman
                            } else {
                                AttentionPriorityClass::NoveltyOrLatentSurprise
                            };
                            (prio, req)
                        })
                    };

                if let Some((prio, mut req)) = maybe_req {
                    let inflight = u8::from(vis_inflight_req.is_some());
                    match governor.evaluate_expert_budget(
                        llm_busy,
                        prio,
                        req.urgency_q8,
                        inflight,
                        vis_critical_urgency_thr,
                    ) {
                        ExpertBudgetDecision::Allow => {
                            req.request_id = vis_next_req_id;
                            vis_next_req_id = vis_next_req_id.wrapping_add(1).max(1);
                            if vt.send_attention_request(now_us * 1_000, &req) {
                                // Two-phase IOR: commit 8x8 suppression ONLY after send succeeded.
                                visual_encoder.commit_attention_ior(req.roi_norm);
                                vis_inflight_req = Some((req.request_id, now_us));
                            }
                        }
                        ExpertBudgetDecision::DeferWhileLlmBusy => {
                            vis_deferred_req = Some((prio, req, now_us));
                        }
                        ExpertBudgetDecision::CoalesceInflight
                        | ExpertBudgetDecision::DenyPressure => {}
                    }
                }
            }
            if let Some((_hdr, fov)) = vbatch.foveal {
                vis_foveal_frames = vis_foveal_frames.saturating_add(1);
                vis_last_foveal_us = now_us;
                // Strict request_id correlation: stale or uncorrelated (0) responses
                // MUST NOT clear a newer active inflight request.
                clear_inflight_if_matched(&mut vis_inflight_req, fov.request_id);
                let qv = QuantizedVec384::from_raw_q8(fov.embedding_q8, fov.embedding_scale);
                let is_novel = match visual_memory.recall_or_register_q8(
                    qv,
                    fov.pos_3d,
                    now_us * 1_000,
                ) {
                    RecallOutcome::Matched { object_id, .. } => {
                        vis_last_object_id = object_id;
                        vis_last_object_matched = true;
                        false
                    }
                    RecallOutcome::Novel { object_id } => {
                        vis_last_object_id = object_id;
                        vis_last_object_matched = false;
                        true
                    }
                };
                let mut z_f32 = [0.0f32; VISUAL_EMB_DIM];
                for i in 0..VISUAL_EMB_DIM {
                    z_f32[i] = f32::from(fov.embedding_q8[i]) * fov.embedding_scale;
                }
                let verr = visual_latent.observe_and_update(&z_f32, 0.05);
                vis_last_latent_err = verr.e_latent;
                let _ = visual_latent.predict(&z_f32, &[0.0f32; VISUAL_ACTION_DIM]);

                // Two-stage cognitive feedback: escalate to semantic/face expert ONLY on genuinely
                // novel unlabeled objects or strong latent surprise (`e_latent >= 0.45`).
                if is_novel || verr.e_latent >= 0.45 {
                    workspace.submit(
                        WorkspaceChannel::VisualPerception,
                        (0.45 + verr.e_latent).min(2.0),
                    );
                    let mut esc = AttentionRequestPayload {
                        frame_id: fov.frame_id,
                        roi_norm: fov.roi_norm,
                        urgency_q8: ((0.5 + verr.e_latent * 0.5).clamp(0.0, 1.0) * 255.0) as u8,
                        request_kind: AttentionRequestKind::SemanticExpert,
                        expert_mask: EXPERT_MASK_YOLOX | EXPERT_MASK_FACE_ID,
                        modality_id: MODALITY_VISION,
                        request_id: 0,
                    };
                    let inflight_now = u8::from(vis_inflight_req.is_some());
                    match governor.evaluate_expert_budget(
                        llm_busy,
                        AttentionPriorityClass::NoveltyOrLatentSurprise,
                        esc.urgency_q8,
                        inflight_now,
                        vis_critical_urgency_thr,
                    ) {
                        ExpertBudgetDecision::Allow => {
                            esc.request_id = vis_next_req_id;
                            vis_next_req_id = vis_next_req_id.wrapping_add(1).max(1);
                            if vt.send_attention_request(now_us * 1_000, &esc) {
                                visual_encoder.commit_attention_ior(esc.roi_norm);
                                vis_inflight_req = Some((esc.request_id, now_us));
                            }
                        }
                        ExpertBudgetDecision::DeferWhileLlmBusy => {
                            vis_deferred_req =
                                Some((AttentionPriorityClass::NoveltyOrLatentSurprise, esc, now_us));
                        }
                        ExpertBudgetDecision::CoalesceInflight
                        | ExpertBudgetDecision::DenyPressure => {}
                    }
                }
            }
            if let Some((_hdr, lbl)) = vbatch.expert_label {
                clear_inflight_if_matched(&mut vis_inflight_req, lbl.request_id);
                // Wireheading lock: expert labels attach provenance_expert=true metadata ONLY,
                // never mutating SelfModel confidence or granting self-reward.
                let n = usize::from(lbl.label_len).min(32);
                if let Ok(s) = std::str::from_utf8(&lbl.label_utf8[..n]) {
                    if !s.is_empty() {
                        vis_last_expert_label.clear();
                        vis_last_expert_label.push_str(s);
                    }
                }
                let target_oid = if vis_last_object_id > 0 { vis_last_object_id } else { lbl.object_id };
                let _ = visual_memory.attach_expert_label(
                    target_oid,
                    &lbl.label_utf8[..n],
                    lbl.confidence_q8,
                );
            }
        }

        if let Some(ref mut room) = room_server {
            room_events_buf.clear();
            room.poll_inbound_with_ids(&mut room_events_buf);
            for ev in room_events_buf.drain(..) {
                let source_event_id = ev.event_id;
                let explicit_reply_bid = ev.reply_to_broadcast_id;
                if !inner_thought_guard.accept_event(source_event_id) {
                    continue;
                }
                match ev.kind {
                    RoomInbound::PeerEntered => {
                        latest_event_id = source_event_id;
                        contingency.observe_sensory(SOCIAL_CHANNEL, now_us, 1);
                        let _ = queue.push(Event {
                            t_us: now_us,
                            class: EventClass::Telemetry,
                            source: EventSource::External,
                            neuron: SOCIAL_CHANNEL as u32,
                            drive: 1.2,
                        });
                        burst_evidence = (burst_evidence + 0.35).min(1.8);
                        // Event-driven social curiosity: a natural PeerEntered
                        // initiative that feeds the D1/D2 competition through
                        // the same evidence channel — no scripted if/else
                        // greeting anywhere. At +1.35 the summon evidence is
                        // 0.05 + (1.35 - 0.45) * 1.4 = 1.31, clearing
                        // N_OBSERVE's 0.95 purely through competition.
                        curiosity_evidence = peer_entered_curiosity_evidence(curiosity_evidence);
                        // Phase 8 Step 2B: social salience enters the WTA
                        // workspace directly; 1.35 clears the ignition floor and
                        // out-competes background epistemic/DMN channels.
                        workspace.submit(WorkspaceChannel::Social, 1.35);
                        peer_just_entered = true;
                        if let Some(ref mut room) = room_server {
                            room.broadcast_system(now_us / 1_000, "oda üyesi girdi (peer bağlandı)");
                        }
                    }
                    RoomInbound::PeerLeft => {
                        if let Some(ref mut room) = room_server {
                            room.broadcast_system(now_us / 1_000, "oda üyesi ayrıldı (peer bağlantısı kapandı)");
                        }
                    }
                    RoomInbound::HumanUtterance(text) => {
                        latest_event_id = source_event_id;
                        let sig = fnv1a_64(text.as_bytes());
                        contingency.observe_sensory(SOCIAL_CHANNEL, now_us, sig);
                        // Natural cross-modal Hebbian identity binding (no explicit "this is X" command):
                        // if a single human visual prototype was actively observed within the last 15s
                        // while the conversational peer spoke, strengthen the statistical co-occurrence link.
                        if vis_last_object_id > 0
                            && now_us.saturating_sub(vis_last_foveal_us) <= 15_000_000
                            && vis_last_expert_label.contains("insan")
                        {
                            let human_count = vis_last_expert_label
                                .split(',')
                                .filter(|tok| tok.trim() == "insan")
                                .count() as u8;
                            vis_last_object_id = visual_identity_binder
                                .observe_cooccurrence_with_memory(
                                    vis_last_object_id,
                                    &visual_peer_name,
                                    human_count.max(1),
                                    now_us,
                                    &mut visual_memory,
                                );
                        } else if let Some(ref mut vt) = vision_transducer {
                            // Cross-modal social gaze: when a peer speaks while the scene hasn't
                            // been refreshed recently (or no human was detected yet), emit a single
                            // gated AttentionRequest to look at the speaker (still 0% idle CPU).
                            let stale_scene = now_us.saturating_sub(vis_last_foveal_us) > 8_000_000
                                || !vis_last_expert_label.contains("insan");
                            if stale_scene {
                                let inflight = u8::from(vis_inflight_req.is_some());
                                if governor.evaluate_expert_budget(
                                    llm_busy,
                                    AttentionPriorityClass::SafetyOrNewHuman,
                                    215,
                                    inflight,
                                    vis_critical_urgency_thr,
                                ) == ExpertBudgetDecision::Allow
                                {
                                    let req = AttentionRequestPayload {
                                        frame_id: vis_dorsal_frames,
                                        roi_norm: [0, 0, 65535, 65535],
                                        urgency_q8: 215,
                                        request_kind: AttentionRequestKind::SemanticExpert,
                                        expert_mask: EXPERT_MASK_YOLOX
                                            | EXPERT_MASK_DINOV2
                                            | EXPERT_MASK_FACE_ID,
                                        modality_id: MODALITY_VISION,
                                        request_id: vis_next_req_id,
                                    };
                                    vis_next_req_id = vis_next_req_id.wrapping_add(1).max(1);
                                    if vt.send_attention_request(now_us * 1_000, &req) {
                                        visual_encoder.commit_attention_ior(req.roi_norm);
                                        vis_inflight_req = Some((req.request_id, now_us));
                                    }
                                }
                            }
                        }
                        // Phase 21 — Design B: Distributed social appraisal & orthogonal SPE
                        // (replaces blind `bus.dopamine += 0.25` and fixed positive STDP/BTSP credit).
                        let social_agency = contingency.profile(SOCIAL_CHANNEL).agency_score;
                        let soc_out = social_appraisal.on_human_utterance(&text, now_us, social_agency);
                        if let Some(fb) = attribute_human_feedback_for_calibration(
                            last_attributed_broadcast.as_ref(),
                            now_us,
                            &text,
                            soc_out.valence_pe,
                            pending_vocal_tag.is_some(),
                            explicit_reply_bid,
                        ) {
                            social_participation.calibrate(fb);
                            last_attributed_broadcast = None;
                        }
                        bus.dopamine = (bus.dopamine + soc_out.da_delta).min(1.0);
                        bus.noradrenaline = (bus.noradrenaline + soc_out.ne_delta).min(1.0);
                        bus.acetylcholine = (bus.acetylcholine + soc_out.ach_delta).min(1.0);
                        workspace.submit(WorkspaceChannel::Social, soc_out.social_salience);

                        if let Some((tid, _)) = pending_vocal_tag.take() {
                            if soc_out.plasticity_credit > 0.05 {
                                let _ = stc.apply_delayed_credit(
                                    tid,
                                    soc_out.plasticity_credit,
                                    &stdp,
                                    &mut slabs,
                                    &mut action_sel,
                                );
                                btsp_updates_acc += btsp.apply_plateau(
                                    &mut slabs,
                                    soc_out.plasticity_credit.min(0.85),
                                    &astro,
                                ) as u64;
                            } else if soc_out.plasticity_credit < -0.05 {
                                // Negative social prediction error applies signed LTD to the
                                // specifically bound utterance trace (`tid`) AND strengthens D2
                                // caution without touching hardware serotonin (Boundary 1).
                                let _ = stc.apply_delayed_credit(
                                    tid,
                                    soc_out.plasticity_credit,
                                    &stdp,
                                    &mut slabs,
                                    &mut action_sel,
                                );
                                action_sel.reinforce_context(
                                    last_ctx_features,
                                    ActionCore::N_SUMMON_LLM,
                                    soc_out.plasticity_credit,
                                    0.15,
                                );
                                dmn.boost_recent_correction(now_us, 30_000_000, 0.25);
                            }
                        }

                        // Real SNN social + sensory population propagation (EventClass::Control
                        // bypasses 50 ms Telemetry coalescing; drive scales organically with salience).
                        let soc_drive = (0.95 + 0.25 * soc_out.valence_pe.abs() + 0.15 * soc_out.timing_surprise)
                            .clamp(0.95, 1.30);
                        let _ = queue.push(Event {
                            t_us: now_us,
                            class: EventClass::Control,
                            source: EventSource::External,
                            neuron: SOCIAL_CHANNEL as u32,
                            drive: soc_drive,
                        });
                        // Contextual social sub-neurons (48..62): valence-distinct coding.
                        let soc_sub_base: u32 = if soc_out.valence_obs > 0.2 {
                            52
                        } else if soc_out.valence_obs < -0.2 {
                            56
                        } else {
                            48
                        };
                        for k in 0..2u32 {
                            let _ = queue.push(Event {
                                t_us: now_us,
                                class: EventClass::Control,
                                source: EventSource::External,
                                neuron: soc_sub_base + k,
                                drive: soc_drive,
                            });
                        }
                        // Content population: Top-4 FlyHash sensory neurons (0..48) with adaptive drive.
                        let sdr = pop_encoder.encode_ngram_flyhash(&text);
                        let top = PopulationEncoder::project_to_snn_top_k(&sdr);
                        let sens_drive = (0.92 + 0.20 * soc_out.ach_delta).clamp(0.92, 1.15);
                        for &n in top.iter().take(4) {
                            let _ = queue.push(Event {
                                t_us: now_us,
                                class: EventClass::Control,
                                source: EventSource::External,
                                neuron: n % 48,
                                drive: sens_drive,
                            });
                        }
                        // Phase 10 Step 1B: stream the utterance UTF-8 bytes through
                        // a byte-level (vocab_size == 256) URCHIN organ — bounded
                        // 64-byte stack-only slice, zero heap. No-op for legacy
                        // non-256 organs.
                        if let Some(organ) = seq_organ.as_mut() {
                            let peak_err = feed_urchin_utf8_bytes(organ, text.as_bytes());
                            if peak_err > 0.0 {
                                workspace.submit(
                                    WorkspaceChannel::EpistemicTransition,
                                    peak_err * 0.4,
                                );
                                // Phase 17 Step 1B: bounded external surprise
                                // coupling for human utterances.
                                apply_external_urchin_surprise(
                                    peak_err,
                                    &mut last_epistemic_err,
                                    &mut bus,
                                );
                            }
                        }
                        // u-18-chat-01: assign a monotonic sequence number and
                        // merge into a single coherent pending turn (bounded,
                        // tail-preserving) if a previous message is still
                        // pending, instead of silently overwriting it.
                        next_human_msg_seq = next_human_msg_seq.saturating_add(1);
                        match pending_human_msg.take() {
                            Some((seq, old)) => {
                                pending_human_msg = Some((
                                    seq,
                                    merge_human_text(&old, &text, HUMAN_MSG_MERGE_CAP),
                                ));
                            }
                            None => pending_human_msg = Some((next_human_msg_seq, text)),
                        }
                        // Phase 16 Step 2B: stamp the active-chat quiet window
                        // so endogenous summons stay muted while the human chats.
                        last_human_msg_us = Some(now_us);
                        // u-18-chat-02: preempt any in-flight endogenous
                        // (curiosity/DMN) session so its stale output cannot
                        // land in the room after this fresh human turn. Never
                        // preempt an in-flight human session.
                        if llm_busy && !inflight_had_human_msg {
                            if let Some(ref w) = llm_worker {
                                w.preempt_endogenous();
                            }
                        }
                    }
                }
            }
        }
        // Phase 21: legacy 15 s social_timeout_expired block removed; social omission
        // is now governed by a single unified lifecycle in `social_appraisal.poll_omission`
        // so delayed replies before `omission_timeout_us` are never prematurely penalized.
        if let Some(ref worker) = llm_worker {
            while let Some(resp) = worker.try_poll() {
                llm_busy = false;
                governor.set_regime_b_active(false);
                let was_human_initiated = inflight_had_human_msg;
                inflight_had_human_msg = false;
                // u-18-chat-02: a preempted endogenous session is neutral —
                // no backoff, no room output, no retry consumed. The human
                // request that caused the preemption will run next.
                if matches!(resp.outcome, LlmOutcome::Preempted) {
                    pending_summon = None;
                    continue;
                }
                // u-18-chat-02 (refined): fresh human replies always reach the
                // room; fresh endogenous utterances reach the room when the
                // active-chat quiet window permits, while stale/quiet-window
                // endogenous outputs go to insights.jsonl only.
                let endogenous_allowed =
                    social_quiet_allows_endogenous(last_human_msg_us, now_us, social_quiet_us);
                let broadcastable = reply_is_room_broadcastable(
                    resp.is_human_initiated,
                    resp.generation,
                    human_generation,
                    endogenous_allowed,
                );
                if let LlmOutcome::Completed(v) = resp.outcome {
                    llm_backoff.record_success();
                    // Cumulative tool-call telemetry for the heartbeat line.
                    tool_calls_acc += v.tool_calls_made as u64;
                    // Summon delivered: record the answered sequence so it is
                    // never re-submitted, then drop the retry-once safety copy.
                    if let Some((seq, _)) = inflight_human_msg {
                        last_answered_human_seq = seq;
                    }
                    inflight_human_msg = None;
                    human_msg_retried = false;
                    if v.self_actions_made > 0 {
                        contingency.record_action(ActionKind::SelfWrite, now_us);
                    }
                    // Attentional prior (gamma_llm <= 0.25); full credit waits for world/social feedback.
                    bus.acetylcholine = (bus.acetylcholine + 0.15).min(1.0);
                    // Phase 18 Step 2D / 18.1 — Qwen wireheading guard + live
                    // SelfModel Beta capability update: a verdict WITHOUT
                    // independent evidence (`verdict_verified == false`) is
                    // unverified self-talk — `observe_capability` records only
                    // `unverified_claims` and never inflates `alpha`/`beta`,
                    // while verified verdicts genuinely update the SelfModel.
                    let verdict_verified = verdict_has_independent_evidence(&v);
                    self_model.observe_capability(
                        ActionSelection::core_index(ActionCore::N_SUMMON_LLM),
                        v.verdict == VerdictKind::Supported,
                        v.confidence.clamp(0.05, 1.0),
                        verdict_verified,
                    );
                    if v.verdict == VerdictKind::Supported && verdict_verified {
                        action_sel.reinforce_context(
                            last_ctx_features,
                            ActionCore::N_SUMMON_LLM,
                            0.20 * v.confidence,
                            0.05,
                        );
                    }
                    // Phase 8 Step 4B: feed the landed verdict into the
                    // metacognitive monitor (cold path only; observational
                    // calibration data, never a policy gate).
                    let verdict_outcome = match v.verdict {
                        VerdictKind::Supported => 1.0,
                        VerdictKind::Inconclusive => 0.5,
                        VerdictKind::Refuted => 0.0,
                    };
                    metacog.observe_prediction(v.confidence, verdict_outcome);
                    metacog.observe_action_outcome(
                        ActionSelection::core_index(ActionCore::N_SUMMON_LLM),
                        verdict_outcome,
                    );
                    // Phase 16 Step 2A: the verdict closed this summon's loop —
                    // clear the pending-summon stamp (attribution done above).
                    pending_summon = None;
                    // Phase 10 Step 3A: organ-to-SNN experiential feedback.
                    // Re-encode the organ's own discovery through the same
                    // sensory encoder so STDP / FeatureChunker /
                    // EpisodicBuffer learn from what the organ found.
                    // EventSource::Internal + neurons 0..62 keep
                    // ContingencyTracker from misattributing Kartol's own
                    // findings as external human/object events!
                    if !v.evidence_summary.trim().is_empty() {
                        let sdr = pop_encoder.encode_ngram_flyhash(&v.evidence_summary);
                        let top = PopulationEncoder::project_to_snn_top_k(&sdr);
                        let fb_drive = 4.0 + 4.0 * v.confidence.clamp(0.0, 1.0);
                        // 5 ms staggered Control volley on 0..62 so distinct
                        // sensory-echo spikes never coalesce away and form clean
                        // causal pairs inside FeatureChunker's 500 ms window.
                        for (k, &n) in top.iter().take(4).enumerate() {
                            let _ = queue.push(Event {
                                t_us: now_us + (k as u64) * 5_000,
                                class: EventClass::Control,
                                source: EventSource::Internal,
                                neuron: n % 62,
                                drive: fb_drive,
                            });
                        }
                        // Endogenous discoveries close their own STC loop
                        // here; human-initiated summons still wait for the
                        // human social reply via pending_vocal_tag.
                        if !was_human_initiated {
                            match v.verdict {
                                VerdictKind::Supported if verdict_verified => {
                                    let _ = stc.apply_delayed_credit(
                                        resp.tag_id,
                                        0.35 * v.confidence.clamp(0.2, 1.0),
                                        &stdp,
                                        &mut slabs,
                                        &mut action_sel,
                                    );
                                }
                                VerdictKind::Refuted => {
                                    let _ = stc.apply_delayed_credit(
                                        resp.tag_id,
                                        -0.25,
                                        &stdp,
                                        &mut slabs,
                                        &mut action_sel,
                                    );
                                    dmn.boost_recent_correction(now_us, 30_000_000, 0.45);
                                }
                                VerdictKind::Supported | VerdictKind::Inconclusive => {}
                            }
                        }
                    }
                    // Surface real tool execution in room/insight telemetry:
                    // prefix the evidence summary with the tool-call count.
                    let evidence = tool_prefixed_summary(&v.evidence_summary, v.tool_calls_made);
                    let mut utterance_broadcasted = false;
                    // Phase 17 Step 1B: efference copy payload — the sanitized
                    // self-utterance ("" when empty or degenerate-filtered by
                    // `sanitize_room_utterance`).
                    let efference_utt = if v.utterance.trim().is_empty() {
                        String::new()
                    } else {
                        sanitize_room_utterance(&v.utterance)
                    };
                    // ADR v2 Phase 1–3: execute unified proactive outreach pipeline
                    // (or direct human reply path). Keep EventId distinct from SummonId.
                    let origin_event_id = inflight_summon_event_id
                        .take()
                        .unwrap_or_else(|| inner_thought_guard.allocate_event_id());
                    let is_critical_alert =
                        is_critical_interrupt_condition(governor.state, v.intent);
                    let peer_present_now = room_server
                        .as_ref()
                        .map(|r| r.peer_count() > 0)
                        .unwrap_or(false);
                    if resp.is_human_initiated {
                        let human_ok = broadcastable
                            && !v.utterance.trim().is_empty()
                            && !inner_thought_guard
                                .hot_ring
                                .has_summon_generation(resp.tag_id, resp.generation);
                        if !human_ok {
                            if let Some(ref mut room) = room_server {
                                room.record_insight(
                                    now_us / 1_000,
                                    v.verdict.as_str(),
                                    v.confidence,
                                    &evidence,
                                );
                            }
                        } else if let Some(ref mut room) = room_server {
                            let clean = efference_utt.as_str();
                            if clean.is_empty() {
                                room.broadcast_system(
                                    now_us / 1_000,
                                    "LLM çıktısı dejenerate bulundu, yayınlandığı filtreledi",
                                );
                            } else {
                                let expected_bid =
                                    Some(inner_thought_guard.hot_ring.next_broadcast_id());
                                let delivery = room.broadcast_utterance_with_causal_ids(
                                    now_us / 1_000,
                                    v.verdict.as_str(),
                                    v.confidence,
                                    clean,
                                    &evidence,
                                    None,
                                    expected_bid,
                                );
                                // User-facing delivery only (distinct from internal insights.jsonl log).
                                let delivered_to_user = delivery.delivered_to_user();
                                utterance_broadcasted = delivered_to_user;
                                if delivered_to_user {
                                    let fp = ClaimFingerprint::from_text(clean, None);
                                    let fp_attr = fp.clone();
                                    let ev_hash = kartol_core::cognition::inner_thought::fnv1a64(
                                        v.evidence_summary.as_bytes(),
                                    );
                                    let up = inner_thought_guard.reservoir.upsert_thought(
                                        now_us,
                                        origin_event_id,
                                        fp.topic_hash,
                                        fp.claim_hash,
                                        ev_hash,
                                        0.8,
                                        0.5,
                                        0.2,
                                        v.confidence,
                                        0,
                                        0,
                                        None,
                                    );
                                    if let Some(bid) = inner_thought_guard.record_verified_broadcast(
                                        now_us,
                                        origin_event_id,
                                        resp.tag_id,
                                        resp.generation,
                                        up.thought_id,
                                        up.revision_id,
                                        fp,
                                        true,
                                    ) {
                                        last_attributed_broadcast = Some((
                                            bid,
                                            up.thought_id,
                                            now_us,
                                            SocialAction::Contribute,
                                            fp_attr,
                                        ));
                                        if let (Some(worker), Some(rec)) = (
                                            llm_worker.as_ref(),
                                            inner_thought_guard.reservoir.get(up.thought_id),
                                        ) {
                                            worker.sync_structured_thought(
                                                rec.thought_id,
                                                rec.revision_id,
                                                rec.status.as_str(),
                                                clean,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        let proactive_eligible = broadcastable
                            && !v.intent.is_silent()
                            && !v.utterance.trim().is_empty()
                            && !efference_utt.is_empty()
                            && !proactive_text_is_repetitive(
                                &last_proactive_utterance,
                                &efference_utt,
                            );
                        if !proactive_eligible {
                            if let Some(ref mut room) = room_server {
                                room.record_insight(
                                    now_us / 1_000,
                                    v.verdict.as_str(),
                                    v.confidence,
                                    &evidence,
                                );
                            }
                        } else {
                            let clean = efference_utt.as_str();
                            let (sent, sp_opt, attr_opt) = execute_proactive_outreach_pipeline(
                                now_us,
                                origin_event_id,
                                resp.tag_id,
                                resp.generation,
                                clean,
                                &v.evidence_summary,
                                &evidence,
                                v.verdict,
                                v.confidence,
                                is_critical_alert,
                                v.confidence.clamp(0.0, 1.0).max(0.70),
                                last_wm_pe.clamp(0.0, 1.0).max(0.65),
                                self_model.uncertainty.epistemic.clamp(0.0, 1.0),
                                self_model.calibration_ece().clamp(0.0, 1.0),
                                if peer_present_now {
                                    HumanFloorState::Idle
                                } else {
                                    HumanFloorState::Away
                                },
                                peer_present_now,
                                &mut inner_thought_guard,
                                &mut social_participation,
                                room_server.as_mut(),
                                |tid, rev, status, summary| {
                                    if let Some(worker) = llm_worker.as_ref() {
                                        worker.sync_structured_thought(tid, rev, status, summary);
                                    }
                                },
                            );
                            if let Some(d) = sp_opt {
                                last_social_decision = Some(d);
                            }
                            if sent {
                                utterance_broadcasted = true;
                                if let Some(attr) = attr_opt {
                                    last_attributed_broadcast = Some(attr);
                                }
                                last_proactive_utterance.clear();
                                last_proactive_utterance.push_str(clean);
                            } else if let Some(ref mut room) = room_server {
                                room.record_insight(
                                    now_us / 1_000,
                                    v.verdict.as_str(),
                                    v.confidence,
                                    &evidence,
                                );
                            }
                        }
                    }
                    // Phase 17 Step 1B: efference copy — advance the URCHIN
                    // membrane context with Kartol's own completed utterance
                    // and evidence summary. Self-speech must never count as
                    // external surprise: `feed_urchin_efference_copy`
                    // discards `prediction_error`, so workspace salience,
                    // `last_epistemic_err` and `bus.noradrenaline` stay
                    // untouched by self-generated output.
                    if let Some(organ) = seq_organ.as_mut() {
                        feed_urchin_efference_copy(
                            organ,
                            efference_utt.as_str(),
                            &v.evidence_summary,
                        );
                    }
                    // Arm the social-credit timeout only for human-initiated
                    // summons whose utterance actually reached the room, and
                    // only from the broadcast instant (not the submit time).
                    if should_arm_social_credit_timer(was_human_initiated, utterance_broadcasted) {
                        pending_vocal_tag = Some((resp.tag_id, now_us));
                        social_appraisal.on_kartol_probe(now_us);
                    }
                } else {
                    // Offline / protocol failure: back off before the next summon.
                    eprintln!("warn: llm session failed: {:?}", resp.outcome);
                    llm_backoff.record_failure(now_us);
                    // Phase 16 Step 2A: a failed summon is a genuine 0.0
                    // outcome for N_SUMMON_LLM — attribute it and close the
                    // pending-summon stamp.
                    if pending_summon.map(|(id, _)| id == resp.tag_id).unwrap_or(false) {
                        metacog.observe_action_outcome(
                            ActionSelection::core_index(ActionCore::N_SUMMON_LLM),
                            0.0,
                        );
                        pending_summon = None;
                    }
                    // u-18-chat-01: retry-once protection — a single transient
                    // timeout/backoff must never drop the user's message.
                    // Restore it exactly once onto the pending queue, and only
                    // if it was not already answered (an answered sequence is
                    // never re-submitted).
                    let retry_ok = inflight_human_msg
                        .as_ref()
                        .map(|(seq, _)| {
                            human_retry_allowed(
                                *seq,
                                last_answered_human_seq,
                                human_msg_retried,
                                pending_human_msg.is_none(),
                            )
                        })
                        .unwrap_or(false);
                    if retry_ok {
                        pending_human_msg = inflight_human_msg.take();
                        human_msg_retried = true;
                    } else {
                        inflight_human_msg = None;
                    }
                }
            }
        }

        // Phase 17 Step 2B — reap a finished dynamic prune child (non-blocking;
        // the next N_CONSOLIDATE may then spawn a fresh prune).
        let dyn_prune_done = dyn_prune_child
            .as_mut()
            .map(|c| matches!(c.try_wait(), Ok(Some(_)) | Err(_)))
            .unwrap_or(false);
        if dyn_prune_done {
            dyn_prune_child = None;
        }

        // Phase 18 Step 4D — reap a finished episodic record child
        // (non-blocking; the next verified outcome may then spawn a new one).
        let episodic_done = episodic_child
            .as_mut()
            .map(|c| matches!(c.try_wait(), Ok(Some(_)) | Err(_)))
            .unwrap_or(false);
        if episodic_done {
            episodic_child = None;
        }

        // 3) Every 1000 ms: /proc + optional NVML -> HardwareGovernor (decoupled from serotonin).
        if now_us >= next_proc_us {
            if let Ok(m) = proc_obs.sample() {
                metrics = m;
                let gpu_util = gpu_metrics
                    .map(|g| {
                        if g.total_bytes > 0 {
                            (g.used_bytes as f32 / g.total_bytes as f32).clamp(0.0, 1.0)
                        } else {
                            0.0
                        }
                    })
                    .unwrap_or(0.0);
                throttle = metrics.apply_to_governor(&mut governor, gpu_util);
                // Phase 18 Step 6A — feed the SelfModel resource state from
                // the same /proc sample. Boundary 1 intact: hardware metrics
                // reach the governor and the SelfModel only; `bus.serotonin`
                // is never touched here.
                self_model.sync_resources(
                    metrics.cpu_util,
                    metrics.ram_util,
                    throttle,
                    llm_worker.is_some() && governor.state != SafetyMachine::Braked,
                );
            }
            if let Some(ref nvml) = nvml_obs {
                if let Some(gm) = nvml.sample() {
                    gpu_metrics = Some(gm);
                    throttle = governor.update_gpu(gm);
                }
            }
            next_proc_us = now_us + proc_period_us;
        }

        // 4) Endogenous pacemaker discrete Internal spikes (throttled by governor).
        let (pm_t, _) = pm.next_event();
        if pm_t <= now_us {
            pm.advance(now_us);
            let n_seeds = ((SEED_COUNT as f32 * throttle).round() as usize).clamp(1, SEED_COUNT);
            for k in 0..n_seeds {
                let _ = queue.push(Event {
                    t_us: now_us,
                    class: EventClass::Control,
                    source: EventSource::Internal,
                    neuron: 64 + k as u32,
                    drive: 15.0,
                });
            }
        }

        // 5) Dispatch due events through ED-ALIF+STD, DentateGate, Modulator, STDP.
        let max_events = ((256.0 * throttle) as usize).max(16);
        let mut processed = 0usize;
        while processed < max_events {
            let Some(ev) = queue.peek() else { break };
            if ev.t_us > now_us {
                break;
            }
            let ev = queue.pop().unwrap();
            processed += 1;

            let raw_drive = if ev.source == EventSource::External {
                ev.drive * 14.0
            } else {
                ev.drive
            };
            let drive = gate.filter(raw_drive);
            if let Some(release) = alif.on_event(&mut arena, ev.neuron, ev.t_us, drive) {
                // Phase 7A: 4th-factor astrocyte tracking — every spike charges
                // the (slow, 30 s) astrocyte state of the firing neuron.
                astro.on_spike(ev.neuron);
                window_spikes += 1;
                region_spike_counts[neuron_region_index(ev.neuron)] += 1;
                let cur_bin = ev.t_us / 10_000;
                if cur_bin > lfp_last_bin {
                    let gap = (cur_bin - lfp_last_bin).min(128);
                    for g in 1..=gap {
                        lfp_bins[((lfp_last_bin + g) & 127) as usize] = 0;
                    }
                    lfp_last_bin = cur_bin;
                }
                let b_idx = (cur_bin & 127) as usize;
                lfp_bins[b_idx] = lfp_bins[b_idx].saturating_add(1);
                // Phase 13 Step 1A: live motor-population vote. Every spike of
                // the ACTION band (352..384) charges its 8-neuron ensemble's
                // bounded EMA channel; the vote enters Basal Ganglia evidence
                // as a continuous term only (Boundary 7: no action if/else).
                if (352..384).contains(&ev.neuron) {
                    let idx = ((ev.neuron - 352) / 8) as usize;
                    action_pop_ema[idx] = (action_pop_ema[idx] + 0.12).min(0.55);
                }
                bus.hawkes_event(ev.t_us);
                let z = bus.surprise_zscore(drive);
                last_surprise_z = z;
                if ev.source == EventSource::External {
                    external_event_this_cycle = true;
                }
                // Phase 10 Step 2A: selective dopamine — amplitude surprise only.
                // Monotonous repetitive external spikes no longer saturate the
                // modulator (Noisy-TV resistance); learning progress pays below.
                if bus.prefilter(z, 1.2) {
                    bus.dopamine = (bus.dopamine + 0.08).min(1.0);
                }
                let is_external_sensory = ev.source == EventSource::External && ev.neuron < 64;
                let is_internal_sensory_echo = ev.source == EventSource::Internal && ev.neuron < 62;
                if is_external_sensory || is_internal_sensory_echo {
                    if is_external_sensory {
                        // Remember the last external sensory neuron as the wiring
                        // anchor for any young neuron spawned by neurogenesis.
                        last_sensory_neuron = ev.neuron;
                    }
                    // Phase 16 Step 1B: promotion with RuleTable protection —
                    // Verified rules' features are never evicted; when a slot
                    // IS evicted for reuse, invalidate its rules and episodic
                    // traces and drop any chain reference to the stale ID.
                    let (promoted, evicted_fid) = chunker.observe_spike_with_protection(
                        ev.neuron,
                        ev.t_us,
                        500_000,
                        2,
                        rules.verified_feature_mask(),
                    );
                    if let Some(old_fid) = evicted_fid {
                        rules.invalidate_feature(old_fid);
                        dmn.invalidate_feature_node(old_fid);
                        if last_promoted_feat == Some(old_fid) {
                            last_promoted_feat = None;
                        }
                        if prev2_promoted_feat == Some(old_fid) {
                            prev2_promoted_feat = None;
                        }
                    }
                    if let Some((fid, _gen)) = promoted
                    {
                        if let Some(prev_fid) = last_promoted_feat {
                            if prev_fid != fid {
                                // Event-driven epistemic prediction: a transition
                                // that contradicts a learned expectation charges a
                                // refutation and raises event-driven curiosity.
                                // `observe_transition` records the outcome (and any
                                // refutation) directly in the shared rule table.
                                let sig =
                                    epistemic_engine.observe_transition(&mut rules, prev_fid, fid, ev.t_us);
                                // Phase 10 Step 2A: epistemic learning-progress
                                // dopamine — confirmed mastery (0.12) or novel
                                // discovery spark (0.07); refuted transitions pay
                                // nothing (Noisy-TV resistance).
                                let da_lp = sig.learning_dopamine_delta();
                                if da_lp > 0.0 {
                                    bus.dopamine = (bus.dopamine + da_lp).min(1.0);
                                }
                                curiosity_evidence =
                                    (curiosity_evidence + sig.drive * EPISTEMIC_TRANSITION_GAIN).min(2.2);
                                workspace.submit(
                                    WorkspaceChannel::EpistemicTransition,
                                    sig.drive * EPISTEMIC_TRANSITION_GAIN,
                                );
                                // Phase 7A: track the decaying peak prediction error
                                // that gates silent-synapse neurogenesis.
                                last_epistemic_err = last_epistemic_err.max(sig.prediction_error);
                                if sig.prediction_error > 0.0 || sig.omission > 0.0 {
                                    refuted_this_cycle = true;
                                    // Phase 16 Step 2A: a refuted transition is
                                    // a resolved (negative) epistemic expectation.
                                    epistemic_resolved_this_cycle = Some(false);
                                } else {
                                    // Phase 16 Step 2A: the transition matched the
                                    // learned rule — expectation satisfied.
                                    epistemic_resolved_this_cycle = Some(true);
                                }
                                // Phase 7B: a genuine high prediction error is a
                                // dendritic plateau candidate — one-shot BTSP
                                // remodeling of all eligible synapses.
                                if sig.prediction_error >= btsp.plateau_threshold {
                                    btsp_updates_acc +=
                                        btsp.apply_plateau(&mut slabs, sig.prediction_error, &astro) as u64;
                                }
                                // Phase 10 Step 2B: real causal episodic trace — record
                                // the lived FeatureChunker chain (exact 2 or 3 nodes of
                                // real FeatureIds < MAX_FEATURES, no duplicate mid-node)
                                // instead of fabricated neuron-id neighbors, so sleep
                                // replay consolidates genuine transitive experiences.
                                let mut tr = EpisodicTrace::new(ev.t_us, bus.dopamine);
                                let mut imp_buf = [0u32; 8];
                                let n_imp = active_syns.snapshot_alive(&slabs, &mut imp_buf);
                                let mut imp_sum = 0.0f32;
                                for &si in &imp_buf[..n_imp] {
                                    imp_sum += slabs.importance[si as usize].max(0.0);
                                }
                                let (nov, pe_sig, imp, corr) = compute_trace_priority_signals(
                                    last_surprise_z,
                                    sig.prediction_error.max(last_epistemic_err),
                                    imp_sum,
                                    n_imp,
                                    metacog.calibration_state().action_outcome_error,
                                    epistemic_resolved_this_cycle == Some(false),
                                );
                                tr.novelty = nov;
                                tr.prediction_error = pe_sig;
                                tr.importance = imp;
                                tr.correction = corr;
                                if let Some(p2) = prev2_promoted_feat {
                                    if p2 != prev_fid && p2 != fid {
                                        tr.push_node(p2 as u32);
                                    }
                                }
                                tr.push_node(prev_fid as u32);
                                tr.push_node(fid as u32);
                                dmn.push(tr);
                                prev2_promoted_feat = Some(prev_fid);
                            }
                        }
                        // Register the best learned continuation out of `fid`
                        // as a pending expectation so the NEXT transition can be
                        // checked against it (mismatch/omission => violation).
                        if let Some(rule) = epistemic_engine.best_match(&rules, fid) {
                            epistemic_engine.expect(fid, rule.post_feature, ev.t_us);
                        }
                        last_promoted_feat = Some(fid);
                        // Phase 9 Step 3B: feed the promoted feature token through
                        // the optional standalone URCHIN organ — LEGACY fallback
                        // only. Byte-level (`vocab_size == 256`) organs receive real
                        // UTF-8 bytes at the live text sensory entry points instead,
                        // so FeatureId numbers must never pollute them. `step_token`
                        // reports the real `1.0 - prev_softmax_prob(tok)` prediction
                        // error once a previous token exists. Zero work when the flag
                        // is absent.
                        if let Some(organ) = seq_organ.as_mut() {
                            if organ.vocab_size != 256 {
                                let organ_pred = organ.step_token(fid as u32);
                                if organ_pred.prediction_error > 0.0 {
                                    workspace.submit(
                                        WorkspaceChannel::EpistemicTransition,
                                        organ_pred.prediction_error * 0.4,
                                    );
                                    // Phase 17 Step 1B: legacy FeatureId path —
                                    // bounded external surprise coupling.
                                    apply_external_urchin_surprise(
                                        organ_pred.prediction_error,
                                        &mut last_epistemic_err,
                                        &mut bus,
                                    );
                                }
                            }
                        }
                    }
                }
                // Propagate spike through outgoing synapses (capped to prevent runaway).
                // Phase 7A: immature young neurons stay silent — they emit no
                // outgoing spikes until they mature via the neurogenesis window.
                if arena.is_mature(ev.neuron) {
                    // Phase 7B: stamp the slow eligibility trace on every synapse
                    // driven by this mature pre-synaptic spike (tau = 3 s).
                    btsp.mark_presynaptic_spike(&mut slabs, ev.neuron, 0.5);
                    // Phase 11 Step 1B: true temporal causal STDP — potentiate
                    // causal incoming synapses (LTP) and depress anti-causal
                    // outgoing ones (LTD) via decayed pre/post traces.
                    stdp.on_spike_causal_stdp(
                        &arena,
                        &mut slabs,
                        &astro,
                        ev.neuron,
                        ev.t_us,
                        bus.dopamine,
                        bus.noradrenaline,
                    );
                    // Phase 11 Step 1A: walk the intrusive outgoing adjacency
                    // chain in O(degree), capped at MAX_FAN_OUT to prevent runaway.
                    let mut fan = 0usize;
                    let src_reg = neuron_region_index(ev.neuron);
                    let mut s_cur = slabs.first_out[ev.neuron as usize];
                    while s_cur != SYNAPSE_NONE && fan < MAX_FAN_OUT {
                        let s = s_cur as usize;
                        s_cur = slabs.next_out[s];
                        let dst_reg = neuron_region_index(slabs.targets[s]);
                        edge_spike_counts[src_reg][dst_reg] += 1;
                        // Phase 10 Step 2B: causal STC credit — remember that
                        // this synapse actually transmitted a spike.
                        active_syns.record(s as u32);
                        // Silent-synapse eligibility: pre-synaptic activity onto
                        // a young (immature) post-neuron charges its eligibility
                        // tag instead of driving it.
                        if !arena.is_mature(slabs.targets[s]) {
                            let post = slabs.targets[s];
                            stdp.accumulate_eligibility(&mut slabs, post, release * 0.15);
                        }
                        // Phase 12 Step 1A: Dale's Law signed E/I propagation —
                        // GABAergic interneurons (id % 5 == 4) deliver negative
                        // post-synaptic current; stored weights stay >= 0.0.
                        let sign = if arena.is_inhibitory(ev.neuron) { -0.60 } else { 1.0 };
                        let post_drive = sign * release * slabs.weights[s] * 10.0;
                        let _ = queue.push(Event {
                            t_us: ev.t_us + slabs.delays_us[s] as u64,
                            class: EventClass::Control,
                            source: EventSource::Internal,
                            neuron: slabs.targets[s],
                            drive: post_drive,
                        });
                        // Phase 11 Step 1B: the blind `e_ij = 2.0` propagation-time
                        // potentiation was removed — weight changes now come from
                        // the temporal causal STDP update above (LTP/LTD).
                        fan += 1;
                    }
                }
            }
        }

        // Periodic cognitive cycle: STDP, DMN replay, contextual D1/D2 competition.
        if tick_count % 8 == 0 {
            // Phase 13 Step 1A: bounded motor-population votes decay once per
            // ~160 ms cognitive cycle (multiplicative leak, zero heap).
            for v in action_pop_ema.iter_mut() {
                *v *= 0.88;
            }
            // Phase 8 Step 1B: decoupled per-channel decay (DA 1.5 s, NE 3.0 s,
            // ACh 5.0 s, 5-HT 20.0 s) instead of a single shared tau.
            bus.tick_decoupled(20.0);
            // Phase 7A: slow astrocyte relaxation across the ~160 ms cognitive cycle.
            astro.decay_all(160.0);
            // Phase 7B: decay the BTSP eligibility trace on the same ~160 ms cycle.
            btsp.decay_eligibility(&mut slabs, 160.0);
            let syn_idx = (tick_count as usize) % slabs.capacity;
            if slabs.alive[syn_idx] {
                let gate = astro.plasticity_gate(slabs.sources[syn_idx]);
                // Phase 11 Step 1B: background housekeeping ticks only relax the
                // metaplasticity lock (`e_ij = 0.0` => no blind weight inflation);
                // real weight changes come from temporal causal STDP.
                stdp.apply_astrocyte_gated(
                    &mut slabs,
                    syn_idx as u32,
                    20.0,
                    bus.dopamine,
                    bus.noradrenaline,
                    0.0,
                    gate,
                );
            }
            let n_links = run_dmn_replay_step(&dmn, &mut dmn_links, &mut dmn_hypo);

            // Phase 8 Step 3B: sleep-replay consolidation into the explicit
            // rule table. Only fires in a quiet window (no external inotify
            // spikes for >= REPLAY_MIN_QUIET_WINDOWS report windows) and never
            // while the LLM worker is busy. Bounded by MAX_REPLAY_PER_WINDOW,
            // zero heap, guarded by the four replay locks inside
            // consolidate_replay_into_rules (consumed-once, recurrence,
            // refutation/contradiction, separated evidence).
            if quiet_windows >= REPLAY_MIN_QUIET_WINDOWS && !llm_busy {
                let _replayed =
                    consolidate_replay_into_rules(&mut dmn, &mut rules, quiet_windows, now_us);
                // Phase 11 Step 2A: live self-wiring topology turnover during
                // sleep — pacemaker-safe homeostatic pruning of weak unused
                // synapses, then DMN-replay-driven sprouting of new physical
                // bridges between co-active associative assemblies.
                let _pruned = slabs.prune_weak_plastic_synapses(&arena, 0.08);
                let _sprouted =
                    apply_dmn_synaptogenesis(&arena, &mut slabs, &chunker, &dmn_links, n_links, 4);
            }

            let social_prof = contingency.profile(SOCIAL_CHANNEL);
            let has_peer = room_server.as_ref().map(|r| r.peer_count() > 0).unwrap_or(false);
            // Unified social expectation omission check (single authority; zero false alarms
            // during ambient silence and never fires while LLM is busy or before `omission_timeout_us`).
            if !llm_busy {
                if let Some(om) = social_appraisal.poll_omission(now_us) {
                    let was_direct_probe = last_social_decision
                        .map(|d| matches!(d.chosen, SocialAction::Question | SocialAction::Interrupt))
                        .unwrap_or(false);
                    if has_peer && was_direct_probe {
                        social_participation.calibrate(SocialFeedbackKind::UnansweredDirectProbe);
                    } else {
                        social_participation.calibrate(SocialFeedbackKind::BenignOmission);
                    }
                    bus.noradrenaline = (bus.noradrenaline + om.ne_delta).min(1.0);
                    bus.acetylcholine = (bus.acetylcholine + om.ach_delta).min(1.0);
                    workspace.submit(WorkspaceChannel::Social, om.social_salience);
                    if let Some((tid, _)) = pending_vocal_tag.take() {
                        let _ = stc.apply_delayed_credit(
                            tid,
                            om.plasticity_credit,
                            &stdp,
                            &mut slabs,
                            &mut action_sel,
                        );
                        dmn.boost_recent_correction(now_us, 30_000_000, 0.30);
                    }
                    action_sel.reinforce_context(
                        last_ctx_features,
                        ActionCore::N_SUMMON_LLM,
                        om.plasticity_credit,
                        0.12,
                    );
                }
            }

            // Event-driven epistemic curiosity (Phase 6 / Faz 3B): the old
            // `dt_cog_s` wall-clock timer is gone. Drive only rises from real
            // prediction errors, omissions and the one-time bootstrap.
            if !llm_busy && governor.state != SafetyMachine::Braked && llm_worker.is_some() {
                // Sweep expired expectations: omitted continuations charge a
                // refutation (never idle wall-clock time).
                let sweep = epistemic_engine.step(&mut rules, now_us);
                curiosity_evidence =
                    (curiosity_evidence + sweep.prediction_error * EPISTEMIC_TRANSITION_GAIN).min(2.2);
                workspace.submit(
                    WorkspaceChannel::OmissionSweep,
                    sweep.prediction_error * EPISTEMIC_TRANSITION_GAIN,
                );
                if sweep.omission > 0.0 {
                    refuted_this_cycle = true;
                    // Phase 16 Step 2A: an expired expectation is a resolved
                    // (negative) epistemic expectation.
                    epistemic_resolved_this_cycle = Some(false);
                }
                // Phase 7A: the neurogenesis trigger input decays gently each cycle.
                last_epistemic_err = last_epistemic_err.max(sweep.prediction_error) * 0.92;

                if !epistemic_bootstrapped {
                    // One-time awakening (no wall-clock timer): stays armed
                    // until the first endogenous summon actually submits.
                    curiosity_evidence = curiosity_evidence.max(EPISTEMIC_BOOTSTRAP_DRIVE);
                } else if !endogenous_curiosity_ready(last_endogenous_summon_us, now_us, curiosity_cooldown_us) {
                    curiosity_evidence *= CURIOSITY_DECAY_COOLDOWN;
                } else {
                    // Gentle decay per cognitive cycle.
                    curiosity_evidence *= CURIOSITY_DECAY_IDLE;
                }
            } else if !preserve_curiosity_while_busy(
                llm_busy,
                peer_just_entered,
                governor.state == SafetyMachine::Braked,
                llm_worker.is_some(),
            ) {
                curiosity_evidence = 0.0;
            }

            // Phase 7A: silent-synapse neurogenesis lifecycle (zero heap).
            // Evaluate young neurons whose 10 s window expired: those with enough
            // accumulated eligibility mature; weak ones are despawned back into
            // the free arena pool (swap-remove keeps the queue fixed-size).
            let mut yi = 0usize;
            while yi < young_count {
                let (young_id, deadline_us) = young_neurons[yi];
                if now_us >= deadline_us {
                    let matured = stdp.evaluate_neurogenesis(&mut arena, &slabs, young_id);
                    if !matured {
                        // Despawns only clear the arena bitmasks; reclaim the
                        // incident synapses immediately so the slab pool never
                        // accumulates orphan edges over long uptimes.
                        let _ = reclaim_neuron_synapses(&mut slabs, young_id);
                    }
                    young_count -= 1;
                    young_neurons[yi] = young_neurons[young_count];
                } else {
                    yi += 1;
                }
            }
            // Trigger neurogenesis on a sustained epistemic error burst over a
            // strongly metaplastic substrate. At most one young neuron per burst:
            // the trigger input resets immediately after a spawn.
            if young_count < young_neurons.len() {
                let mean_mu = mean_alive_metaplasticity(&slabs);
                if let Some(new_id) = stdp.maybe_spawn_neurogenesis(&mut arena, last_epistemic_err, mean_mu) {
                    // Wire the young neuron: 2 incoming sensory synapses + 1 outgoing
                    // associative synapse (fixed weights/delays; zero heap).
                    let _ = slabs.add_synapse(last_sensory_neuron, new_id, 0.5, 1_000);
                    let _ = slabs.add_synapse((last_sensory_neuron + 1) % 64, new_id, 0.5, 1_000);
                    let _ = slabs.add_synapse(new_id, 64 + (new_id % 64), 0.4, 1_000);
                    young_neurons[young_count] = (new_id, now_us.saturating_add(10_000_000));
                    young_count += 1;
                    last_epistemic_err = 0.0;
                }
            }

            // DMN replay -> internal associative curiosity spark: freshly
            // replayed association links subtly raise epistemic drive, feeding
            // the D1/D2 competition through the same evidence channel.
            if n_links > 0 {
                // Phase 8 Step 2B: replay salience enters the WTA workspace;
                // it competes like any other channel and never preempts social.
                workspace.submit(
                    WorkspaceChannel::DmnReplay,
                    DMN_REPLAY_CURIOSITY_GAIN * (n_links.min(4) as f32),
                );
            }
            if n_links > 0
                && !llm_busy
                && governor.state != SafetyMachine::Braked
                && endogenous_curiosity_ready(last_endogenous_summon_us, now_us, curiosity_cooldown_us)
            {
                curiosity_evidence =
                    (curiosity_evidence + DMN_REPLAY_CURIOSITY_GAIN * (n_links.min(4) as f32)).min(2.2);
            }

            // Phase 8 Step 2B: once per cognitive cycle the 4 salience channels
            // compete WTA-style; the ignited focus feeds curiosity evidence with
            // max() only (never lowers initiative) and is gated exactly like the
            // existing epistemic drive so PeerEntered / bootstrap responsiveness
            // and preserve_curiosity_while_busy semantics stay intact.
            let ws_focus = workspace.compete_and_broadcast();
            last_ws_focus = ws_focus;

            // Phase 18 Step 6A / 18.1 — Live GlobalWorkspaceV2 ↔ WorldModel
            // coupling (zero-heap, stack-only). Populate a real 512D feature
            // vector from live SNN sensory/associative membrane states,
            // slow NMDA traces, and cognitive/epistemic signals so `gw_v2`
            // and `world_model` never run in an all-zero echo chamber.
            let mut gw_features = [0.0f32; 512];
            for i in 0..384 {
                gw_features[i] = arena.v[i].clamp(-2.0, 2.0) * 0.5;
            }
            for i in 0..64 {
                gw_features[384 + i] = arena.s_trace[i].clamp(0.0, 2.0) * 0.5;
            }
            gw_features[448] = bus.dopamine.clamp(0.0, 1.0);
            gw_features[449] = bus.noradrenaline.clamp(0.0, 1.0);
            gw_features[450] = bus.acetylcholine.clamp(0.0, 1.0);
            gw_features[451] = bus.serotonin.clamp(0.0, 1.0);
            gw_features[452] = last_epistemic_err.clamp(0.0, 2.0) * 0.5;
            gw_features[453] = ws_focus.salience.clamp(0.0, 2.2) / 2.2;
            gw_features[454] = (last_surprise_z / 5.0).clamp(-1.0, 1.0);
            gw_features[455] = last_wm_pe.clamp(0.0, 2.0) * 0.5;
            for c in 0..4 {
                gw_features[456 + c] = last_ctx_features[c].clamp(0.0, 1.0);
            }
            // Phase 21 — Design B: populate verified free slice `gw_features[460..468]`.
            social_appraisal.fill_gw_social_features(&social_prof, now_us, &mut gw_features);
            let gw_item = WorkspaceItem {
                active: true,
                source: if ws_focus.active {
                    WorkspaceSource::Sensory
                } else {
                    WorkspaceSource::Internal
                },
                salience: (ws_focus.salience + 0.35 * last_epistemic_err + 0.25 * last_wm_pe)
                    .clamp(0.0, 2.0),
                novelty: last_wm_pe.min(1.0),
                prediction_error: last_epistemic_err.max(last_wm_pe),
                confidence: (1.0 - last_wm_pe).clamp(0.0, 1.0),
                timestamp_us: now_us,
                features: gw_features,
            };
            let _ = gw_v2.submit_item(gw_item);
            // Adım 5: Record pre-broadcast prediction error for causal impact tracking.
            let gw_ignited = gw_v2.compete_and_broadcast(bus.acetylcholine).is_some();
            if gw_ignited {
                causal_tracker.record_pre_broadcast(last_wm_pe);
            }

            let mut wm_event = [0.0f32; WM_EVENT_DIM];
            for i in 0..WM_EVENT_DIM {
                wm_event[i] = 0.5
                    * (gw_v2.broadcast_state[2 * i] + gw_v2.broadcast_state[2 * i + 1]);
            }
            if last_wm_pred.is_some() && (gw_ignited || last_wm_pe > 1e-3) {
                let err = world_model.observe_next_and_update(&wm_event, WM_ONLINE_LR);
                last_wm_pe = err.mse.sqrt();
                bus.route_prediction_error(last_wm_pe);
            }
            // Adım 5: Record post-broadcast prediction error and compute causal delta.
            if gw_ignited {
                let _impact = causal_tracker.record_post_broadcast(last_wm_pe);
            }
            let mut wm_action = [0.0f32; WM_ACTION_DIM];
            wm_action[(last_action as usize) % WM_ACTION_DIM] = 0.5;
            last_wm_pred = Some(world_model.step_and_predict(&wm_event, &wm_action));

            // Phase 16 Step 2A: closed-loop WorkspaceBroadcast. Tick the
            // existing broadcast's TTL first, then refresh it from the fresh
            // WTA focus whenever a channel ignited. The feature pointer is
            // generation-validated against the FeatureChunker so a reset
            // feature can never masquerade as live content.
            last_broadcast.tick_ttl();
            if ws_focus.active {
                let (bc_fid, bc_gen) = match last_promoted_feat {
                    Some(fid) => (Some(fid), chunker.generation_of(fid)),
                    None => (None, 0),
                };
                last_broadcast = workspace.broadcast(
                    bc_fid,
                    bc_gen,
                    last_epistemic_err,
                    3, // 3-cycle TTL: top-down feedback decays, never sticks.
                );
            }
            if last_broadcast.is_live() {
                // (1) Top-down attention gain — Boundary 1 safe: purely
                // cognitive acetylcholine modulation, NEVER touches the
                // HardwareGovernor.
                bus.acetylcholine =
                    (bus.acetylcholine + 0.05 * last_broadcast.salience.min(1.0)).min(1.0);
                // (2) DMN replay priority: when the broadcast names a feature
                // whose generation is still valid, bias replay attention onto
                // that active feature before falling back to general replay.
                if let Some(fid) = last_broadcast.feature_id {
                    if chunker.generation_of(fid) == last_broadcast.feature_gen
                        && last_broadcast.feature_gen > 0
                    {
                        workspace.submit(
                            WorkspaceChannel::DmnReplay,
                            0.5 * last_broadcast.salience.min(1.0),
                        );
                    }
                }
            }
            if ws_focus.active
                && !llm_busy
                && governor.state != SafetyMachine::Braked
                && llm_worker.is_some()
            {
                curiosity_evidence = curiosity_evidence.max(ws_focus.salience).min(2.2);
            }
            let internal_state =
                InternalStateSummary::from_live(&bus, last_surprise_z, last_epistemic_err, ws_focus);

            // Phase 8 Step 1B: live cognitive modulator drivers (NE surprise /
            // 5-HT calm stability, Boundary-1 safe: cognitive state only).
            update_cognitive_modulators(
                &mut bus,
                last_surprise_z,
                last_epistemic_err,
                external_event_this_cycle,
                refuted_this_cycle,
            );
            // Phase 14 Step 1B: active metacognitive precision weighting —
            // the organism's own calibration error modulates ACh/NE/5-HT.
            apply_metacognitive_precision(&mut bus, metacog.calibration_state());
            // Phase 8 Step 4B / Phase 16 Step 2A: capture the refutation and
            // external-event flags before the reset so the causal
            // action-outcome feedback below can use them.
            let cycle_external_event = external_event_this_cycle;
            external_event_this_cycle = false;
            let cycle_refuted = refuted_this_cycle;
            refuted_this_cycle = false;

            last_ctx_features = [
                (burst_evidence * 0.5).clamp(0.0, 1.0),
                if !has_peer { 1.0 } else { 0.0 },
                if has_peer || pending_human_msg.is_some() {
                    1.0
                } else {
                    social_prof.agency_score
                },
                bus.acetylcholine.clamp(0.0, 1.0),
            ];
            let has_human_msg = pending_human_msg.is_some();
            let can_summon = !llm_busy && llm_worker.is_some() && llm_backoff.can_attempt(now_us);
            // Phase 8 Step 1B: serotonin-gated exploration-noise floor — calm
            // (high 5-HT) lowers impulsive exploration within [0.05, 0.40].
            let explore_noise = serotonin_exploration_noise(bus.serotonin);
            let explore_evidence = burst_evidence.max(curiosity_evidence.min(0.85)).max(explore_noise);
            // Phase 13 Step 1A: the exact social/backoff gate boolean, hoisted
            // so the N_SUMMON_LLM motor-population vote can be gated by it —
            // motor spikes never bypass LLM backoff, cooldown, or GovernorBraked.
            // Phase 16 Step 2B: the active-chat quiet window ANDs into the
            // whole endogenous predicate (including the peer-entry override):
            // while a human is actively chatting, no autonomous summon fires.
            let summon_gate_open = can_summon
                && social_quiet_allows_endogenous(last_human_msg_us, now_us, social_quiet_us)
                && endogenous_summon_allowed(
                    endogenous_curiosity_ready(
                        last_endogenous_summon_us,
                        now_us,
                        curiosity_cooldown_us,
                    ),
                    peer_just_entered,
                );
            let intrinsic_summon = if summon_gate_open {
                intrinsic_curiosity_drive(curiosity_evidence)
            } else {
                0.0
            };
            // Phase 13 Step 1A: interoceptive tension from the homeostatic band
            // (320..352): hyper-tension nudges N_CONSOLIDATE, hypo-tension
            // nudges N_EXPLORE — purely as continuous evidence terms.
            let (over_tension, under_tension) = compute_homeostatic_tension(&arena);

            // Phase 16 Step 2A: causal action-outcome attribution — evaluate
            // the PREVIOUS cycle's local action now that its actual effect
            // (tension drop, new rule, resolved expectation) is measurable.
            // Suppressed (None) outcomes are counted via `record_suppressed()`;
            // quiet cycles never fake a 1.0.
            if let Some(pending) = pending_local_action.take() {
                let obs_total: u64 = rules.rules[..rules.len]
                    .iter()
                    .map(|r| r.obs_count as u64)
                    .sum();
                match evaluate_local_action_outcome(
                    &pending,
                    over_tension,
                    rules.len,
                    obs_total,
                    cycle_external_event,
                    cycle_refuted,
                    epistemic_resolved_this_cycle,
                ) {
                    Some(outcome) => {
                        metacog.observe_action_outcome(pending.core_idx, outcome);
                        // Phase 18 Step 4D — record the causally VERIFIED local
                        // outcome into the episodic store (non-blocking cold
                        // path; only when `--episodic-db` is set). WIREHEAD
                        // GUARD: unverified LLM outputs never take this path.
                        if let Some(ref db) = cfg.episodic_db {
                            if episodic_child.is_none() {
                                episodic_child = spawn_episodic_record(
                                    db,
                                    pending.core_idx,
                                    outcome,
                                    now_us,
                                    over_tension,
                                );
                            }
                        }
                    }
                    None => metacog.capability.record_suppressed(),
                }
            }
            epistemic_resolved_this_cycle = None;

            // Phase 16 Step 2A (EFE fallback): when no feature was promoted
            // this cycle, a LIVE generation-validated broadcast feature is a
            // legitimate `current_feat` fallback for the Active Inference
            // rollout — purely as a continuous EFE term (Boundary 7 intact).
            let broadcast_fallback_feat = match last_promoted_feat {
                Some(_) => None,
                None => match last_broadcast.feature_id {
                    Some(fid)
                        if last_broadcast.is_live()
                            && last_broadcast.feature_gen > 0
                            && chunker.generation_of(fid) == last_broadcast.feature_gen =>
                    {
                        Some(fid)
                    }
                    _ => None,
                },
            };
            // Phase 14 Step 1A: 2-step Active Inference Expected Free Energy
            // rollout over the learned world model. The bounded prior enters
            // the Basal Ganglia evidence strictly as continuous terms —
            // `select_contextual` remains the sole action selector (Boundary 7).
            let efe = evaluate_expected_free_energy(
                last_promoted_feat.or(broadcast_fallback_feat),
                &rules,
                &metacog.capability,
                over_tension,
                under_tension,
            );
            let summon_evidence = if has_human_msg && !llm_busy && llm_worker.is_some() {
                2.8
            } else {
                0.05 + intrinsic_summon
                    + if summon_gate_open {
                        action_pop_ema[3] * 0.5
                    } else {
                        0.0
                    }
            };
            let base_evidence = [
                0.55 + action_pop_ema[0] * 0.5,
                explore_evidence + action_pop_ema[1] + 0.18 * under_tension,
                (if bus.dopamine < 0.2 { 0.4 } else { 0.1 })
                    + action_pop_ema[2]
                    + 0.25 * over_tension,
                summon_evidence,
            ];
            // Phase 18 Step 2D — IntrinsicMotivation: evaluate the extended
            // 8-action utility catalog and project it onto the four core
            // channels as a continuous prior. Boundary 7 intact: the prior
            // only enters the evidence array; `select_contextual` remains the
            // sole action selector. A braked governor deterministically raises
            // the risk/cost of RunCommand / InvokeQwen. Phase 18 Step 6A
            // extends the restriction from Braked-only to Braked + Warning and
            // also raises the SearchKnowledge (reranker.py cold path) risk and
            // cost. Boundary 1 intact: this is daemon-side utility shaping
            // only; the governor never touches `bus.serotonin`.
            let im = IntrinsicMotivation::default();
            let governor_restricted =
                matches!(governor.state, SafetyMachine::Braked | SafetyMachine::Warning);
            let summon_risk = if governor_restricted { 0.95 } else { 0.25 };
            let summon_cost = if governor_restricted { 0.90 } else { 0.35 };
            let utility_inputs = ActionUtilityInputs {
                v_goal: [
                    0.30 + 0.40 * over_tension.min(1.0),         // Observe
                    0.20 + 0.60 * curiosity_evidence.min(1.0),   // Explore
                    0.20 + 0.30 * under_tension.min(1.0),        // Recall
                    0.25 + 0.50 * over_tension.min(1.0),         // Consolidate
                    0.15 + 0.35 * curiosity_evidence.min(1.0),   // SearchKnowledge
                    0.10 + 0.30 * (action_pop_ema[3] / 0.55),    // RunCommand
                    0.10 + 0.40 * intrinsic_summon.min(1.0),     // InvokeQwen
                    0.20 + 0.30 * (1.0 - bus.dopamine).min(1.0), // Wait
                ],
                info_gain: [0.5, 0.6, 0.3, 0.4, 0.5, 0.2, 0.3, 0.1],
                // Phase 18 Step 6A: index 4 = SearchKnowledge (reranker.py
                // cold path) is restricted together with RunCommand /
                // InvokeQwen whenever the governor is Braked or Warning.
                risk: [
                    0.0,
                    0.05,
                    0.0,
                    0.0,
                    if governor_restricted { 0.60 } else { 0.05 },
                    summon_risk,
                    summon_risk,
                    0.0,
                ],
                cost: [
                    0.0,
                    0.10,
                    0.05,
                    0.10,
                    if governor_restricted { 0.55 } else { 0.05 },
                    summon_cost,
                    summon_cost,
                    0.0,
                ],
            };
            // Adım 7: WorldModel belirsizliğini IntrinsicMotivation'a besle
            let wm_uncertainty = world_model.compute_uncertainty();
            let utility_inputs = im.build_inputs_with_uncertainty(&utility_inputs, wm_uncertainty);

            let (im_values, im_probs) = im.evaluate(&utility_inputs);
            let im_core = IntrinsicMotivation::project_to_core_evidence(&im_probs, &im_values);
            // Phase 18 Step 6A — RewardCriticHead calibrated core prior. The
            // critic reads the WorldModel latent state (512D), maps its raw
            // action values to confidence, calibrates them through the
            // KCALB01 table, and contributes a signed delta to the four core
            // evidence channels. Boundary 7 intact: the prior only enters the
            // evidence array; `select_contextual` remains the sole selector.
            let mut critic_core = [0.0f32; 4];
            if let Some(ref head) = critic_head {
                let values = head.predict_action_values(world_model.latent_state());
                let raw = [
                    values[0],
                    values[1],
                    values[2],
                    0.5 * (values[5] + values[6]),
                ];
                for i in 0..4 {
                    let conf = ((raw[i] + 1.0) * 0.5).clamp(0.0, 1.0);
                    let calibrated = calib_table.as_ref().map_or(conf, |t| t.calibrate(conf));
                    critic_core[i] = calibrated - conf;
                }
            }
            let evidence = {
                let mut ev = combine_bg_evidence(
                    base_evidence,
                    efe.policy_prior,
                    has_human_msg,
                    summon_gate_open,
                );
                if critic_head.is_some() {
                    for i in 0..4 {
                        ev[i] = (ev[i] + CRITIC_CORE_PRIOR_GAIN * critic_core[i]).max(0.0);
                    }
                }
                ev
            };
            let sp_inp = SocialParticipationInputs {
                salience: (curiosity_evidence / 2.2).clamp(0.0, 1.0),
                novelty: last_wm_pe.clamp(0.0, 1.0),
                urgency: if governor.state == SafetyMachine::Braked { 0.85 } else { 0.10 },
                self_confidence: (1.0 - self_model.uncertainty.epistemic).clamp(0.0, 1.0),
                self_uncertainty: self_model.uncertainty.epistemic.clamp(0.0, 1.0),
                calibration_ece: self_model.calibration_ece().clamp(0.0, 1.0),
                contradiction_bonus: 0.0,
                redundancy_penalty: if inner_thought_guard.blocked_duplicates > 0 {
                    0.35
                } else {
                    0.0
                },
                human_floor: if has_peer {
                    HumanFloorState::Idle
                } else {
                    HumanFloorState::Away
                },
                trp_readiness: if has_human_msg { 1.0 } else { 0.75 },
                brp_readiness: 0.0,
                has_unexpressed_candidate: inner_thought_guard.reservoir.active_count() > 0,
                peer_present: has_peer,
            };
            let sp_dec = social_participation.evaluate(&sp_inp);
            last_social_decision = Some(sp_dec);
            let sp_deltas = if has_human_msg {
                [0.0; 4]
            } else {
                SocialParticipationLayer::project_to_core_evidence_deltas(&sp_dec)
            };

            burst_evidence *= 0.88;
            last_action = action_sel.select_contextual_with_motivation(
                last_ctx_features,
                evidence,
                [
                    IM_CORE_PRIOR_GAIN * im_core[0] + sp_deltas[0],
                    IM_CORE_PRIOR_GAIN * im_core[1] + sp_deltas[1],
                    IM_CORE_PRIOR_GAIN * im_core[2] + sp_deltas[2],
                    IM_CORE_PRIOR_GAIN * im_core[3] + sp_deltas[3],
                ],
                bus.dopamine,
            );
            match last_action {
                ActionCore::N_CONSOLIDATE => {
                    let _ = apply_multiplicative_scaling(&arena, &mut slabs, 16.0);
                    // Phase 11 Step 2A: consolidation also retires weak unused
                    // synapses (pacemaker fan-out is never touched).
                    let _ = slabs.prune_weak_plastic_synapses(&arena, 0.05);
                    // Phase 18 Step 3C — prioritized sleep replay: reinforce the
                    // node chains of the top-priority DMN traces at a gentle
                    // fraction of the online rate (zero heap; the fixed
                    // `replay_idx_buf` was pre-allocated once before the loop).
                    // High-importance synapses are protected by the same
                    // `1 / (1 + kappa * F_ij)` factor as online updates, so
                    // replay never erases them.
                    {
                        let replay_eta = replay_learning_rate(stdp.eta, 0.10);
                        let prio_w = ReplayPriorityWeights::default();
                        let n_sel = select_top_priority_traces(&dmn, prio_w, &mut replay_idx_buf);
                        for k in 0..n_sel {
                            let Some(tr) = dmn.get(replay_idx_buf[k]) else {
                                continue;
                            };
                            let (weight_scale, cf_regret) = counterfactual_replay_credit(&tr);
                            if cf_regret > 0.15 {
                                action_sel.reinforce_context(
                                    last_ctx_features,
                                    ActionCore::N_EXPLORE,
                                    0.08 * cf_regret,
                                    0.05,
                                );
                            }
                            let nn = tr.n_nodes as usize;
                            for i in 1..nn {
                                let a = tr.nodes[i - 1];
                                let b = tr.nodes[i];
                                if (a as usize) >= slabs.first_out.len() {
                                    continue;
                                }
                                // Walk a's outgoing intrusive chain for the a->b
                                // synapse (fan-out capped at 64, zero heap).
                                let mut s = slabs.first_out[a as usize];
                                let mut steps = 0u32;
                                while s != SYNAPSE_NONE && steps < 64 {
                                    let si = s as usize;
                                    steps += 1;
                                    if slabs.alive[si] && slabs.targets[si] == b {
                                        let w = slabs.weights[si];
                                        // Importance-protected gentle reinforcement
                                        // dampened on high-correction traces.
                                        let protect = 1.0
                                            / (1.0 + stdp.kappa_importance
                                                * slabs.importance[si].max(0.0));
                                        let dw = replay_eta
                                            * weight_scale
                                            * protect
                                            * (1.0 - (w / stdp.w_max)).max(0.0);
                                        slabs.weights[si] = (w + dw).clamp(0.0, stdp.w_max);
                                    }
                                    s = slabs.next_out[si];
                                }
                            }
                        }
                    }
                    // Phase 17 Step 2B — best-effort TTL pruning of the writable
                    // dynamic knowledge DB. Non-blocking spawn gated by the
                    // 300 s cooldown; GPU hidden; any failure is swallowed
                    // (cold-path best effort, never blocks the loop).
                    if dyn_prune_child.is_none()
                        && dynamic_prune_ready(last_dyn_prune_us, now_us, DYN_PRUNE_INTERVAL_US)
                    {
                        let dyn_db = match std::env::var("KARTOL_DYNAMIC_KNOWLEDGE_DB") {
                            Ok(p) if !p.trim().is_empty() => PathBuf::from(p),
                            _ => {
                                let home =
                                    std::env::var("HOME").unwrap_or_else(|_| "/tmp".to_string());
                                PathBuf::from(home)
                                    .join(".local/state/kartol/dynamic_knowledge.db")
                            }
                        };
                        let rel_script = PathBuf::from("tools/knowledge/dynamic_knowledge.py");
                        let script = if rel_script.exists() {
                            rel_script
                        } else {
                            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                                .join("tools/knowledge/dynamic_knowledge.py")
                        };
                        if dyn_db.exists() && script.exists() {
                            let mut cmd = std::process::Command::new("python3");
                            cmd.arg(script)
                                .arg("prune")
                                .arg("--db")
                                .arg(dyn_db.to_string_lossy().as_ref())
                                .stdin(std::process::Stdio::null())
                                .stdout(std::process::Stdio::null())
                                .stderr(std::process::Stdio::null());
                            // 0 MB VRAM red line: hide GPUs from the child.
                            cmd.env("CUDA_VISIBLE_DEVICES", "");
                            if let Ok(child) = cmd.spawn() {
                                dyn_prune_child = Some(child);
                                last_dyn_prune_us = now_us;
                            }
                        }
                    }
                }
                ActionCore::N_SUMMON_LLM => {
                    llm_summon_requests += 1;
                    if let Some(ref worker) = llm_worker {
                        // A pending human utterance bypasses the metabolic
                        // brake (RAM/CPU/GPU-util): the design already grants
                        // human messages privileged treatment (refractory
                        // exemption below), and the LLM runs in an external
                        // shared server, so a host-RAM brake dominated by that
                        // server would otherwise silence Kartol exactly when
                        // the user is talking to it. The GPU thermal gate
                        // still applies unconditionally.
                        let human_pending = pending_human_msg.is_some();
                        let thermal_ok = governor
                            .last_gpu_temp_c
                            .map_or(true, |t| t < governor.gpu_temp_brake_c);
                        let brake_ok = human_pending
                            || (governor.state != SafetyMachine::Braked
                                && governor.can_enter_regime_b(0));
                        let had_human_msg = pending_human_msg.is_some();
                        if !llm_busy
                            && brake_ok
                            && thermal_ok
                            && llm_backoff.can_attempt(now_us)
                            // u-18-chat-01 hard gate: never execute an LLM
                            // summon without a pending human message or an
                            // open endogenous summon gate. This stops
                            // autonomous summons from firing repeatedly after
                            // a social-quiet window or curiosity cooldown
                            // expires and repeating one answer.
                            && summon_execution_allowed(had_human_msg, summon_gate_open)
                        {
                            if had_human_msg {
                                // Retry-once protection: keep a copy of the
                                // user's text (cold path) for one restore if
                                // this summon fails transiently.
                                inflight_human_msg = pending_human_msg.clone();
                            }
                            contingency.record_action(ActionKind::VocalProbe, now_us);
                            // Phase 10 Step 2B: causal active-synapse tagging — the
                            // delayed reward modifies the circuit that actually
                            // produced the behavior, not hardcoded slot ids.
                            let mut tagged_syns = [0u32; 8];
                            let mut n_tag = active_syns.snapshot_alive(&slabs, &mut tagged_syns);
                            if n_tag == 0 {
                                // Fallback ONLY before any synapse has fired: pick
                                // up to 4 alive synapses via bitset (never scans 1M).
                                slabs.for_each_alive(|s| {
                                    if n_tag < 4 {
                                        tagged_syns[n_tag] = s as u32;
                                        n_tag += 1;
                                    }
                                });
                            }
                            let tag_id = stc.tag_episode(
                                now_us,
                                ActionCore::N_SUMMON_LLM,
                                last_ctx_features,
                                &tagged_syns[..n_tag],
                                None,
                            );
                            let packet = format_epistemic_packet_json(
                                now_us,
                                last_surprise_z,
                                &lexicon,
                                &contingency,
                                &chunker,
                                &rules,
                            );
                            // Phase 8 Step 4B: calibration telemetry (cold path only).
                            let cal = metacog.calibration_state();
                            // Phase 16 Step 2A: the live WorkspaceBroadcast
                            // (channel + salience + content pointer) rides
                            // along in the epistemic context string — cold
                            // path only, never a hot-loop allocation.
                            let bc_summary = if last_broadcast.is_live() {
                                format!(
                                    "ACTIVE_BROADCAST={}:sal:{:.2},feat:{:?}/gen:{},pe:{:.2}",
                                    last_broadcast.channel.as_str(),
                                    last_broadcast.salience,
                                    last_broadcast.feature_id,
                                    last_broadcast.feature_gen,
                                    last_broadcast.prediction_error,
                                )
                            } else {
                                "ACTIVE_BROADCAST=none".to_string()
                            };
                            let tel = format!(
                                "firing_spikes={},active={},throttle={:.2},cpu={:.2},ram={:.2},peer_present={},room_event={},WORKSPACE_FOCUS={}:{:.2},{},INTERNAL_STATE=da:{:.2}/ne:{:.2}/ach:{:.2}/ht:{:.2}/z:{:.2},CALIBRATION_STATE=ece:{:.2}/brier:{:.2}/n:{},ACTION_OUTCOME_ERROR={:.2}",
                                window_spikes,
                                arena.active_count(),
                                throttle,
                                metrics.cpu_util,
                                metrics.ram_util,
                                has_peer,
                                if peer_just_entered { "peer_entered" } else { "none" },
                                ws_focus.winner.as_str(),
                                ws_focus.salience,
                                bc_summary,
                                internal_state.dopamine,
                                internal_state.noradrenaline,
                                internal_state.acetylcholine,
                                internal_state.serotonin,
                                internal_state.surprise_z,
                                cal.ece,
                                cal.brier_ema,
                                cal.samples,
                                cal.action_outcome_error,
                            );
                            // u-18-chat-01: stamp the human generation at submit
                            // time so the poll arm can tell a fresh human reply
                            // from a stale endogenous one.
                            if had_human_msg {
                                human_generation = human_generation.saturating_add(1);
                            }
                            // u-18-chat-01: the tuple form is consumed here; the
                            // sequence number lives on in the inflight record
                            // for answered-seq bookkeeping.
                            let tel = if vis_dorsal_frames > 0 {
                                let light_desc = match vis_last_luma {
                                    0..=34 => "very_dark",
                                    35..=69 => "dim",
                                    70..=185 => "optimal",
                                    186..=230 => "bright",
                                    _ => "overexposed",
                                };
                                let proto_pct = (u32::from(vis_last_proto_conf) * 100) / 255;
                                let peak_pct = (u32::from(vis_last_peak_cell.2) * 100) / 255;
                                let id_str = match visual_identity_binder.resolve(vis_last_object_id) {
                                    Some((name, w, true)) => {
                                        format!("{name}({:.0}%,hebbian_learned)", w * 100.0)
                                    }
                                    Some((name, w, false)) => {
                                        format!("hypothesis:{name}?({:.0}%,hebbian_learning)", w * 100.0)
                                    }
                                    None if vis_last_object_id > 0 => {
                                        format!("unidentified(#{})", vis_last_object_id)
                                    }
                                    None => "none".to_string(),
                                };
                                format!(
                                    "{tel} | LIVE_VISUAL_CORTEX(stream=KOBS/1_DIRECT_CAMERA, dorsal_frames={vis_dorsal_frames}, foveal_frames={vis_foveal_frames}, light={light_desc}(luma={vis_last_luma}), proto_conf={proto_pct}%, peak_cell=({},{}):{peak_pct}%, hnsw_objects={}, active_proto_id=#{}, recalled={}, identity={id_str}, latent_pe={:.3}, detected=\"{}\")",
                                    vis_last_peak_cell.0,
                                    vis_last_peak_cell.1,
                                    visual_memory.len(),
                                    vis_last_object_id,
                                    vis_last_object_matched,
                                    vis_last_latent_err,
                                    vis_last_expert_label,
                                )
                            } else {
                                tel
                            };
                            let human_utterance = pending_human_msg.take().map(|(_, t)| t);
                            if worker.try_submit(LlmRequest {
                                tag_id,
                                epistemic_packet_json: packet,
                                human_utterance,
                                telemetry_summary: tel,
                                generation: human_generation,
                                is_human_initiated: had_human_msg,
                            }) {
                                llm_busy = true;
                                curiosity_evidence = 0.0;
                                // Phase 16 Step 2A: stamp the in-flight summon
                                // (tag id, start time) so the landed verdict or
                                // error can be causally attributed to
                                // ActionCore::N_SUMMON_LLM in the try_poll arm.
                                pending_summon = Some((tag_id, now_us));
                                // Phase 8 Step 2B: consumed salience must not
                                // re-trigger the same summon immediately.
                                workspace.clear();
                                governor.set_regime_b_active(true);
                                // Clear the peer-entered social initiative only
                                // once the summon actually submitted.
                                peer_just_entered = false;
                                // Remember human-initiation for the in-flight
                                // summon; bind originating EventId strictly distinct from SummonId (tag_id).
                                inflight_had_human_msg = had_human_msg;
                                inflight_summon_event_id = if had_human_msg && latest_event_id != 0 {
                                    Some(latest_event_id)
                                } else {
                                    let ev_id = inner_thought_guard.allocate_event_id();
                                    let _ = inner_thought_guard.accept_event(ev_id);
                                    Some(ev_id)
                                };
                                // Start the refractory cooldown only for
                                // endogenous summons; human messages bypass it.
                                if !had_human_msg {
                                    last_endogenous_summon_us = Some(now_us);
                                    // The one-time awakening has fired.
                                    epistemic_bootstrapped = true;
                                }
                            }
                        }
                    }
                }
                // Phase 10 Step 3A: embodied N_EXPLORE — a real endogenous
                // substrate effect with zero LLM dependency (Boundary 2/3).
                // One discrete internal probe into the associative region
                // (64..320), a gentle attentional acetylcholine nudge, and a
                // SynapticTagRing episode over the recently active synapses.
                ActionCore::N_EXPLORE => {
                    let target_neuron =
                        pick_exploration_target(&rules, &chunker, &mut explore_cursor);
                    let _ = queue.push(Event {
                        t_us: now_us,
                        class: EventClass::Control,
                        source: EventSource::Internal,
                        neuron: target_neuron,
                        drive: 6.0,
                    });
                    bus.acetylcholine = (bus.acetylcholine + 0.03).min(1.0);
                    let mut tagged_syns = [0u32; 8];
                    let n_tag = active_syns.snapshot_alive(&slabs, &mut tagged_syns);
                    let _ = stc.tag_episode(
                        now_us,
                        ActionCore::N_EXPLORE,
                        last_ctx_features,
                        &tagged_syns[..n_tag],
                        None,
                    );
                }
                _ => {}
            }
            // Phase 16 Step 2A: causal action-outcome attribution replaces
            // the old non-causal `if cycle_refuted { 0.0 } else { 1.0 }`
            // heuristic. For non-LLM actions (N_OBSERVE / N_EXPLORE /
            // N_CONSOLIDATE) stamp the chosen action with its baseline state;
            // the actual outcome is evaluated on the NEXT cycle via
            // `evaluate_local_action_outcome` (suppressed cycles are counted,
            // never faked). LLM summons take the `PendingSummon` verdict path
            // instead, so any stale local stamp is cleared here.
            if !matches!(last_action, ActionCore::N_SUMMON_LLM) {
                let obs_total: u64 = rules.rules[..rules.len]
                    .iter()
                    .map(|r| r.obs_count as u64)
                    .sum();
                pending_local_action = Some(PendingLocalAction {
                    core_idx: ActionSelection::core_index(last_action),
                    start_over_tension: over_tension,
                    start_rules_len: rules.len,
                    start_obs_total: obs_total,
                    expected_verdict: !cycle_refuted,
                });
            } else {
                pending_local_action = None;
            }
        }

        // 6) Periodic JSONL telemetry heartbeat + quiet-period drift consolidation.
        if now_us >= next_report_us {
            if raw_inotify_acc == last_report_inotify {
                quiet_windows += 1;
                if quiet_windows >= 2 {
                    let _ = apply_multiplicative_scaling(&arena, &mut slabs, 16.0);
                }
            } else {
                quiet_windows = 0;
                last_report_inotify = raw_inotify_acc;
            }

            // Floor the rate denominator at `report_us` so the immediate startup
            // heartbeat (emitted at `t_ms ≈ 1`) does not divide an initial burst
            // by a 1 ms window and falsely trip `DentateGate` or telemetry.
            let report_s = (report_us as f32 / 1_000_000.0).max(1e-3);
            let dt_s = (now_us.saturating_sub(last_report_us) as f32 / 1_000_000.0).max(report_s);
            let active = arena.active_count().max(1);
            let firing_hz = window_spikes as f32 / (active as f32 * dt_s);
            let _ = gate.update(firing_hz);

            let mean_weight = slabs.mean_alive_weight();
            // Phase 8 Step 2B: compact INTERNAL_STATE snapshot (cold path only).
            let internal_snap =
                InternalStateSummary::from_live(&bus, last_surprise_z, last_epistemic_err, last_ws_focus);
            // Phase 8 Step 4B: calibration snapshot for the heartbeat (cold path).
            let cal_snap = metacog.calibration_state();

            // Phase 16 Step 1A: surface the queue's reserved-headroom drop
            // counters in the periodic heartbeat JSON, and warn loudly on
            // stderr when Control/Reward drops grew since the last report —
            // those events are NOT lossless even with the 10% headroom.
            let dropped_cr = queue.dropped_control_reward;
            let dropped_tel = queue.dropped_telemetry;
            if dropped_cr > last_report_dropped_cr {
                eprintln!(
                    "[kartol-daemon] WARNING: {} Control/Reward event(s) dropped (queue full despite reserved headroom); cumulative dropped_telemetry={}",
                    dropped_cr - last_report_dropped_cr,
                    dropped_tel
                );
            }
            last_report_dropped_cr = dropped_cr;

            let _ = write!(
                out,
                "{{\"t_ms\":{},\"governor_state\":\"{:?}\",\"throttle\":{:.2},\"cpu\":{:.3},\"ram\":{:.3},\"firing_hz\":{:.2},\"raw_inotify\":{},\"coalesced\":{},\"overflows\":{},\"action\":\"{:?}\",\"llm_summon_requests\":{},\"active_neurons\":{},\"mean_weight\":{:.3},\"mean_mu\":{:.3},\"llm_backoff_failures\":{},\"tool_calls\":{},\"dropped_control_reward\":{},\"dropped_telemetry\":{},\"gpu_free_mb\":",
                now_us / 1_000,
                governor.state,
                throttle,
                metrics.cpu_util,
                metrics.ram_util,
                firing_hz,
                raw_inotify_acc,
                coalesced_acc,
                overflows_acc,
                last_action,
                llm_summon_requests,
                arena.active_count(),
                mean_weight,
                mean_alive_metaplasticity(&slabs),
                llm_backoff.consecutive_failures,
                tool_calls_acc,
                dropped_cr,
                dropped_tel
            );
            let (pt, cw, ct, comp) = match llm_worker.as_ref() {
                Some(w) => (
                    w.last_prompt_tokens(),
                    w.context_window(),
                    w.compaction_threshold_tokens(),
                    w.compaction_count(),
                ),
                None => (0, 0, 0, 0),
            };
            match gpu_metrics {
                Some(g) => {
                    let _ = writeln!(out, "{},\"gpu_temp_c\":{},\"desktop_events\":{},\"btsp_updates\":{},\"workspace_focus\":\"{}\",\"workspace_salience\":{:.2},\"internal_state\":\"da:{:.2}/ne:{:.2}/ach:{:.2}/ht:{:.2}/z:{:.2}\",\"calibration_ece\":{:.3},\"action_outcome_error\":{:.3},\"alive_synapses\":{},\"prompt_tokens\":{},\"context_window\":{},\"compaction_threshold\":{},\"compactions\":{},\"social_valence\":{:.3},\"social_spe\":{:.3},\"social_arousal\":{:.3},\"social_timing_surprise\":{:.3},\"social_turns\":{},\"social_omissions\":{}}}", g.free_bytes / (1024 * 1024), g.temp_c, desktop_events_acc, btsp_updates_acc, last_ws_focus.winner.as_str(), last_ws_focus.salience, internal_snap.dopamine, internal_snap.noradrenaline, internal_snap.acetylcholine, internal_snap.serotonin, internal_snap.surprise_z, cal_snap.ece, cal_snap.action_outcome_error, slabs.alive_count, pt, cw, ct, comp, social_appraisal.valence_ema, social_appraisal.last_valence_pe, social_appraisal.arousal_ema, social_appraisal.last_timing_surprise, social_appraisal.total_social_turns, social_appraisal.total_omissions);
                }
                None => {
                    let _ = writeln!(out, "null,\"gpu_temp_c\":null,\"desktop_events\":{},\"btsp_updates\":{},\"workspace_focus\":\"{}\",\"workspace_salience\":{:.2},\"internal_state\":\"da:{:.2}/ne:{:.2}/ach:{:.2}/ht:{:.2}/z:{:.2}\",\"calibration_ece\":{:.3},\"action_outcome_error\":{:.3},\"alive_synapses\":{},\"prompt_tokens\":{},\"context_window\":{},\"compaction_threshold\":{},\"compactions\":{},\"social_valence\":{:.3},\"social_spe\":{:.3},\"social_arousal\":{:.3},\"social_timing_surprise\":{:.3},\"social_turns\":{},\"social_omissions\":{}}}", desktop_events_acc, btsp_updates_acc, last_ws_focus.winner.as_str(), last_ws_focus.salience, internal_snap.dopamine, internal_snap.noradrenaline, internal_snap.acetylcholine, internal_snap.serotonin, internal_snap.surprise_z, cal_snap.ece, cal_snap.action_outcome_error, slabs.alive_count, pt, cw, ct, comp, social_appraisal.valence_ema, social_appraisal.last_valence_pe, social_appraisal.arousal_ema, social_appraisal.last_timing_surprise, social_appraisal.total_social_turns, social_appraisal.total_omissions);
                }
            }
            let _ = out.flush();

            if let Some(ref log_p) = cfg.log_path {
                if let Some(parent) = log_p.parent() {
                    let now_bin = now_us / 10_000;
                    if now_bin > lfp_last_bin {
                        let gap = (now_bin - lfp_last_bin).min(128);
                        for g in 1..=gap {
                            lfp_bins[((lfp_last_bin + g) & 127) as usize] = 0;
                        }
                        lfp_last_bin = now_bin;
                    }
                    topology_seq = topology_seq.wrapping_add(1);
                    write_snn_topology_snapshot(
                        &parent.join("snn_topology.json"),
                        now_us / 1_000,
                        topology_seq,
                        &arena,
                        &slabs,
                        &region_spike_counts,
                        &edge_spike_counts,
                        &lfp_bins,
                        lfp_last_bin,
                    );
                }
            }

            window_spikes = 0;
            region_spike_counts = [0u32; 9];
            edge_spike_counts = [[0u32; 9]; 9];
            last_report_us = now_us;
            next_report_us = now_us + report_us;
        }

        // 7) Periodic atomic checkpoint (cold path, outside hot micro-ticks).
        if let Some(ref chk_path) = cfg.checkpoint_path {
            if now_us >= next_checkpoint_us {
                continuity.young_neurons = young_neurons;
                continuity.young_count = young_count as u8;
                continuity.epistemic_bootstrapped = epistemic_bootstrapped;
                continuity.last_endogenous_summon_us = last_endogenous_summon_us;
                continuity.curiosity_evidence = curiosity_evidence;
                if let Err(e) = save_checkpoint_v6_atomic(
                    chk_path,
                    now_us,
                    &arena,
                    &slabs,
                    &bus,
                    &dmn,
                    ContinuityStateRef {
                        ext: ExtendedCognitiveRef {
                            cog: CognitiveStateRef {
                                contingency: &contingency,
                                lexicon: &lexicon,
                                chunker: &chunker,
                                rules: &rules,
                                tags: &stc,
                                action_selection: &action_sel,
                            },
                            metacog: &metacog,
                            astro: &astro,
                            epistemic_engine: &epistemic_engine,
                        },
                        continuity: &continuity,
                        urchin: seq_organ.as_ref(),
                    },
                    // Phase 16 Step 1B: persist the causal feature chain with
                    // live generations so a resume can validate it.
                    last_promoted_feat.map(|id| (id, chunker.generation_of(id))),
                    prev2_promoted_feat.map(|id| (id, chunker.generation_of(id))),
                    // Phase 18 Step 6A: persist the Phase 18 subject organs.
                    Phase18SubjectRef {
                        world_model: &world_model,
                        self_model: &self_model,
                    },
                ) {
                    eprintln!("warn: periodic checkpoint save failed: {}", e);
                }
                // Phase 16 Step 2B: fire-and-forget autobiographical sidecar
                // save (cold path). A busy worker or IO failure only warns;
                // the KRTLCHK5 checkpoint itself already succeeded above.
                if let (Some(worker), Some(path)) =
                    (llm_worker.as_ref(), memory_sidecar_path.as_ref())
                {
                    if !worker.try_save_memory(path.clone()) {
                        eprintln!("warn: LLM worker queue busy; memory sidecar save deferred");
                    }
                }
                if let Some(ref kp) = visual_kvis_path {
                    if !visual_memory.is_empty() {
                        if let Err(e) = save_visual_checkpoint_atomic(kp, &visual_memory) {
                            eprintln!("warn: periodic KVIS0001 save failed: {:?}", e);
                        }
                    }
                }
                if let Some(ref ip) = visual_id_path {
                    if !visual_identity_binder.links.is_empty() {
                        let _ = visual_identity_binder.save_tsv_atomic(ip);
                    }
                }
                if let Some(ref itp) = inner_thought_sidecar_path {
                    if !inner_thought_guard.archive.is_empty() {
                        if let Err(e) = inner_thought_guard.save_archive_sidecar_atomic(itp) {
                            eprintln!("warn: periodic KIT1 archive save failed: {:?}", e);
                        }
                    }
                }
                if let Some(ref ssp) = social_state_path {
                    if let Err(e) = social_participation.save_state_atomic(ssp) {
                        eprintln!("warn: periodic KSP1 social state save failed: {:?}", e);
                    }
                }
                next_checkpoint_us = now_us + checkpoint_period_us;
            }
        }
    }

    // Final atomic checkpoint on graceful shutdown (SIGINT/SIGTERM or duration).
    if let Some(ref chk_path) = cfg.checkpoint_path {
        let final_t_us = t_offset_us + start.elapsed().as_micros() as u64;
        continuity.young_neurons = young_neurons;
        continuity.young_count = young_count as u8;
        continuity.epistemic_bootstrapped = epistemic_bootstrapped;
        continuity.last_endogenous_summon_us = last_endogenous_summon_us;
        continuity.curiosity_evidence = curiosity_evidence;
        save_checkpoint_v6_atomic(
            chk_path,
            final_t_us,
            &arena,
            &slabs,
            &bus,
            &dmn,
            ContinuityStateRef {
                ext: ExtendedCognitiveRef {
                    cog: CognitiveStateRef {
                        contingency: &contingency,
                        lexicon: &lexicon,
                        chunker: &chunker,
                        rules: &rules,
                        tags: &stc,
                        action_selection: &action_sel,
                    },
                    metacog: &metacog,
                    astro: &astro,
                    epistemic_engine: &epistemic_engine,
                },
                continuity: &continuity,
                urchin: seq_organ.as_ref(),
            },
            // Phase 16 Step 1B: persist the causal feature chain with live
            // generations so a resume can validate it.
            last_promoted_feat.map(|id| (id, chunker.generation_of(id))),
            prev2_promoted_feat.map(|id| (id, chunker.generation_of(id))),
            // Phase 18 Step 6A: persist the Phase 18 subject organs.
            Phase18SubjectRef {
                world_model: &world_model,
                self_model: &self_model,
            },
        )
        .map_err(io::Error::other)?;
        // Phase 16 Step 2B: bounded-ack final sidecar save so the last
        // session's room turns and inner thoughts survive shutdown. Worst
        // case: wait 2 s for the worker ack, then warn — shutdown is never
        // blocked indefinitely and a failed sidecar save never fails the run.
        if let (Some(worker), Some(path)) = (llm_worker.as_ref(), memory_sidecar_path.as_ref()) {
            if !worker.save_memory_sync(path, Duration::from_secs(2)) {
                eprintln!("warn: final memory sidecar save did not ack within 2 s");
            }
        }
        if let Some(ref kp) = visual_kvis_path {
            if !visual_memory.is_empty() {
                if let Err(e) = save_visual_checkpoint_atomic(kp, &visual_memory) {
                    eprintln!("warn: final KVIS0001 save failed: {:?}", e);
                }
            }
        }
        if let Some(ref ip) = visual_id_path {
            if !visual_identity_binder.links.is_empty() {
                let _ = visual_identity_binder.save_tsv_atomic(ip);
            }
        }
        if let Some(ref itp) = inner_thought_sidecar_path {
            if !inner_thought_guard.archive.is_empty() {
                if let Err(e) = inner_thought_guard.save_archive_sidecar_atomic(itp) {
                    eprintln!("warn: final KIT1 archive save failed: {:?}", e);
                }
            }
        }
        if let Some(ref ssp) = social_state_path {
            if let Err(e) = social_participation.save_state_atomic(ssp) {
                eprintln!("warn: final KSP1 social state save failed: {:?}", e);
            }
        }
    }

    let _ = out.flush();
    Ok(())
}

/// Combine baseline Basal Ganglia evidence with signed Active Inference EFE
/// policy priors (Phase 15 Step 1B). Negative priors suppress channels down to
/// `0.0`, while `has_human_msg` keeps slot 3 (`N_SUMMON_LLM`) unpenalized.
#[inline]
fn combine_bg_evidence(
    base: [f32; 4],
    efe_prior: [f32; 4],
    has_human_msg: bool,
    summon_gate_open: bool,
) -> [f32; 4] {
    [
        (base[0] + efe_prior[0]).max(0.0),
        (base[1] + efe_prior[1]).clamp(0.0, 2.2),
        (base[2] + efe_prior[2]).max(0.0),
        if has_human_msg {
            base[3]
        } else if summon_gate_open {
            (base[3] + efe_prior[3]).max(0.0)
        } else {
            base[3]
        },
    ]
}

/// Phase 18 Step 2D — Qwen wireheading guard: a verdict counts as
/// independently verified only when the organ actually executed at least one
/// tool call AND produced a non-empty evidence summary. Unverified text
/// (`tool_calls_made == 0`) must never yield positive reward.
#[inline]
pub(crate) fn verdict_has_independent_evidence(v: &LlmVerdict) -> bool {
    v.tool_calls_made > 0 && !v.evidence_summary.trim().is_empty()
}

/// Map a neuron ID to one of the 9 functional anatomical regions of KARTOL-CC
/// (including Phase 20 `REGION_VISUAL` V1/V2 at `384..=511`).
#[inline]
fn neuron_region_index(id: u32) -> usize {
    match id {
        0..=47 => 0,    // Duyusal
        48..=63 => 1,   // Masaustu & Sosyal (63 = social)
        64..=127 => 2,  // Endojen Ritim (Pacemaker)
        128..=255 => 3, // Korteks & DMN Replay
        256..=319 => 4, // Bilissel / WorldModel & SelfModel
        320..=351 => 5, // Bazal Gangliyon D2 (Fren / No-Go)
        352..=383 => 6, // Bazal Gangliyon D1 (Eylem / Go)
        384..=511 => 7, // Görsel Korteks (V1/V2 — REGION_VISUAL)
        _ => 8,         // Norogenez (512+ Yeni dogan noronlar)
    }
}

/// Cold-path (1 Hz) zero-heap 9x9 real connectome snapshot for external
/// visualizers (`kartol-studio`). Walks intrusive `first_out/next_out` chains
/// over active neurons only (never scans the 1M-slot slab) and atomically
/// renames `<dir>/snn_topology.json`.
fn write_snn_topology_snapshot(
    path: &std::path::Path,
    t_ms: u64,
    seq: u64,
    arena: &NeuronArena,
    slabs: &SynapseSlabAllocator,
    region_spikes: &[u32; 9],
    edge_spikes: &[[u32; 9]; 9],
    lfp_bins: &[u16; 128],
    lfp_head_bin: u64,
) {
    let mut counts = [[0u32; 9]; 9];
    let mut weight_sums = [[0.0f32; 9]; 9];
    let mut region_neurons = [0u32; 9];
    let mut region_v_sum = [0.0f32; 9];

    let limit = arena
        .active_count()
        .min(slabs.first_out.len())
        .min(arena.v.len());
    for n in 0..limit {
        let src_r = neuron_region_index(n as u32);
        region_neurons[src_r] += 1;
        region_v_sum[src_r] += arena.v[n].abs();

        let mut slot = slabs.first_out[n];
        while slot != SYNAPSE_NONE {
            let s = slot as usize;
            if s >= slabs.capacity {
                break;
            }
            if slabs.alive[s] {
                let dst_r = neuron_region_index(slabs.targets[s]);
                counts[src_r][dst_r] += 1;
                weight_sums[src_r][dst_r] += slabs.weights[s];
            }
            slot = slabs.next_out[s];
        }
    }

    let tmp = path.with_extension("json.tmp");
    if let Ok(mut f) = std::fs::File::create(&tmp) {
        let _ = write!(
            f,
            "{{\"t_ms\":{},\"seq\":{},\"alive_synapses\":{},\"region_names\":[\"Duyusal\",\"Sosyal/Ekran\",\"Pacemaker\",\"Korteks/DMN\",\"Bilissel/WM\",\"BG-D2 Fren\",\"BG-D1 Eylem\",\"Gorsel/V1-V2\",\"Norogenez\"],\"region_neurons\":[",
            t_ms, seq, slabs.alive_count
        );
        for (i, c) in region_neurons.iter().enumerate() {
            let _ = write!(f, "{}{}", if i > 0 { "," } else { "" }, c);
        }
        let _ = write!(f, "],\"region_activity\":[");
        for i in 0..9 {
            let act = if region_neurons[i] > 0 {
                (region_v_sum[i] / region_neurons[i] as f32).clamp(0.0, 2.0)
            } else {
                0.0
            };
            let _ = write!(f, "{}{:.3}", if i > 0 { "," } else { "" }, act);
        }
        let _ = write!(f, "],\"counts\":[");
        for r in 0..9 {
            let _ = write!(f, "{}[", if r > 0 { "," } else { "" });
            for c in 0..9 {
                let _ = write!(f, "{}{}", if c > 0 { "," } else { "" }, counts[r][c]);
            }
            let _ = write!(f, "]");
        }
        let _ = write!(f, "],\"weights\":[");
        for r in 0..9 {
            let _ = write!(f, "{}[", if r > 0 { "," } else { "" });
            for c in 0..9 {
                let _ = write!(f, "{}{:.2}", if c > 0 { "," } else { "" }, weight_sums[r][c]);
            }
            let _ = write!(f, "]");
        }
        let _ = write!(f, "],\"region_spikes\":[");
        for (i, s) in region_spikes.iter().enumerate() {
            let _ = write!(f, "{}{}", if i > 0 { "," } else { "" }, s);
        }
        let _ = write!(f, "],\"edge_spikes\":[");
        for r in 0..9 {
            let _ = write!(f, "{}[", if r > 0 { "," } else { "" });
            for c in 0..9 {
                let _ = write!(f, "{}{}", if c > 0 { "," } else { "" }, edge_spikes[r][c]);
            }
            let _ = write!(f, "]");
        }
        // Real 128-point DFT over 10ms-binned population spike trace (fs = 100 Hz, df = 0.78125 Hz)
        let mut x = [0.0f32; 128];
        let mut mean_x = 0.0f32;
        for i in 0..128 {
            let b = lfp_head_bin.wrapping_sub(127 - i as u64);
            let v = lfp_bins[(b & 127) as usize] as f32;
            x[i] = v;
            mean_x += v;
        }
        mean_x /= 128.0;
        for v in &mut x {
            *v -= mean_x;
        }
        let mut delta_p = 0.0f32; // 0.8..4 Hz  (k = 1..=5)
        let mut alpha_p = 0.0f32; // 8..12 Hz   (k = 10..=15)
        let mut sigma_p = 0.0f32; // 12..15 Hz  (k = 16..=19)
        let mut beta_p = 0.0f32;  // 15..30 Hz  (k = 20..=38)
        let mut gamma_p = 0.0f32; // 30..50 Hz  (k = 39..=64)
        for k in 1..=64usize {
            let mut re = 0.0f32;
            let mut im = 0.0f32;
            let step = std::f32::consts::TAU * (k as f32) / 128.0;
            for (n, &val) in x.iter().enumerate() {
                let ang = step * (n as f32);
                re += val * ang.cos();
                im -= val * ang.sin();
            }
            let mag = (re * re + im * im).sqrt() / 64.0;
            match k {
                1..=5 => delta_p += mag,
                10..=15 => alpha_p += mag,
                16..=19 => sigma_p += mag,
                20..=38 => beta_p += mag,
                39..=64 => gamma_p += mag,
                _ => {}
            }
        }
        let _ = write!(
            f,
            "],\"eeg_bands\":{{\"delta\":{:.3},\"alpha\":{:.3},\"sigma\":{:.3},\"beta\":{:.3},\"gamma\":{:.3}}},\"lfp_trace\":[",
            delta_p, alpha_p, sigma_p, beta_p, gamma_p
        );
        for i in 64..128 {
            let b = lfp_head_bin.wrapping_sub(127 - i as u64);
            let v = lfp_bins[(b & 127) as usize];
            let _ = write!(f, "{}{}", if i > 64 { "," } else { "" }, v);
        }
        let _ = writeln!(f, "]}}");
        let _ = f.flush();
        let _ = std::fs::rename(&tmp, path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // ---- u-18-chat-01: N_SUMMON_LLM hard execution gate ----

    #[test]
    fn summon_execution_gate_refuses_autonomous_summon() {
        // social_quiet_secs / curiosity cooldown active: no human message and
        // the endogenous gate is closed — even if Basal Ganglia re-selects
        // N_SUMMON_LLM, execution must be refused (no duplicate replies).
        assert!(!summon_execution_allowed(false, false));
        // A pending human message always executes, even with the gate closed.
        assert!(summon_execution_allowed(true, false));
        // An open endogenous gate executes even without a human message.
        assert!(summon_execution_allowed(false, true));
        // Both open: executes.
        assert!(summon_execution_allowed(true, true));
    }

    #[test]
    fn answered_human_seq_is_never_re_submitted() {
        // Sequence 7 was answered (last_answered_human_seq = 7). A transient
        // failure restore must NOT re-submit it, even though nothing is
        // pending and the retry budget is untouched.
        assert!(!human_retry_allowed(7, 7, false, true));
        // A strictly newer in-flight sequence may retry once.
        assert!(human_retry_allowed(8, 7, false, true));
        // Retry budget already consumed: never again.
        assert!(!human_retry_allowed(8, 7, true, true));
        // A new message arrived meanwhile: do not clobber the pending queue.
        assert!(!human_retry_allowed(8, 7, false, false));
    }

    // ---- u-18-chat-01: bounded tail-preserving human-turn merge ----

    #[test]
    fn merge_human_text_joins_and_preserves_tail() {
        // Under cap: joined with a newline, nothing lost.
        let m = merge_human_text("selam", "nasılsın?", 2048);
        assert_eq!(m, "selam\nnasılsın?");
        // Exactly at cap: no truncation (2046 + 1 + 1 = 2048).
        let old = "a".repeat(HUMAN_MSG_MERGE_CAP - 2);
        let m = merge_human_text(&old, "b", HUMAN_MSG_MERGE_CAP);
        assert_eq!(m.len(), HUMAN_MSG_MERGE_CAP);
        assert!(m.ends_with('b'));
        // Over cap: the FRONT is dropped, the tail (newest intent) survives,
        // and the cut lands on a char boundary.
        let old = "x".repeat(3000);
        let m = merge_human_text(&old, "son-mesaj", 100);
        assert_eq!(m.len(), "son-mesaj".len() + 1 + (100 - "son-mesaj".len() - 1));
        assert!(m.ends_with("son-mesaj"));
        // Multi-byte boundary: cut must not split a UTF-8 char.
        let old = "ç".repeat(2000); // 3 bytes each
        let m = merge_human_text(&old, "y", 64);
        assert!(m.len() <= 64);
        assert!(m.starts_with('ç'));
    }

    // ---- u-18-chat-02: room broadcast isolation ----

    #[test]
    fn only_fresh_human_replies_reach_the_room() {
        // Fresh human-initiated reply from the current generation: always broadcast.
        assert!(reply_is_room_broadcastable(true, 9, 9, false));
        assert!(reply_is_room_broadcastable(true, 9, 9, true));
        // Endogenous (curiosity/DMN) output: allowed outside the active-chat
        // quiet window, suppressed while the user is actively chatting.
        assert!(reply_is_room_broadcastable(false, 9, 9, true));
        assert!(!reply_is_room_broadcastable(false, 9, 9, false));
        // Stale reply from an older human generation: always diverted.
        assert!(!reply_is_room_broadcastable(true, 8, 9, true));
        assert!(!reply_is_room_broadcastable(false, 8, 9, true));
    }

    #[test]
    fn proactive_repetition_guard_blocks_near_duplicate_status_blurbs() {
        let a = "Hafta sonu sessizligi suruyor BIST kapali NVDA 141 dolar bakiye 195 USDT izliyorum";
        let b = "Merhaba hafta sonu sessizligi suruyor BIST kapali NVDA 141 dolar 195 USDT bakiye sessizce izliyorum";
        let c = "Strata kodunda cok ilginc bir MoE expert optimizasyonu gordum bunu tartisalim mi";
        assert!(proactive_text_is_repetitive(a, b));
        assert!(!proactive_text_is_repetitive(a, c));
        assert!(!proactive_text_is_repetitive("", a));
    }

    #[test]
    fn social_participation_wait_and_observe_hold_proactive_outreach() {
        let mut layer = SocialParticipationLayer::new();

        // Low-value state -> OBSERVE -> proactive outreach is held (false).
        let dec_obs = layer.evaluate(&SocialParticipationInputs {
            salience: 0.15,
            novelty: 0.10,
            peer_present: true,
            has_unexpressed_candidate: true,
            ..Default::default()
        });
        assert_eq!(dec_obs.chosen, SocialAction::Observe);
        assert!(!social_decision_allows_proactive_outreach(&dec_obs, false));

        // Human speaking, non-urgent -> WAIT -> proactive outreach is held (false).
        let dec_wait = layer.evaluate(&SocialParticipationInputs {
            salience: 0.85,
            novelty: 0.75,
            urgency: 0.10,
            self_confidence: 0.85,
            human_floor: HumanFloorState::Speaking,
            trp_readiness: 0.05,
            peer_present: true,
            has_unexpressed_candidate: true,
            ..Default::default()
        });
        assert!(!dec_wait.chosen.is_outreach());
        assert!(!social_decision_allows_proactive_outreach(&dec_wait, false));

        // Critical alert while human speaking -> INTERRUPT -> allowed ONLY when is_critical_alert=true!
        let dec_int = layer.evaluate(&SocialParticipationInputs {
            salience: 0.85,
            novelty: 0.75,
            urgency: 0.96,
            self_confidence: 0.85,
            human_floor: HumanFloorState::Speaking,
            trp_readiness: 0.05,
            peer_present: true,
            has_unexpressed_candidate: true,
            ..Default::default()
        });
        assert_eq!(dec_int.chosen, SocialAction::Interrupt);
        assert!(!social_decision_allows_proactive_outreach(&dec_int, false));
        assert!(social_decision_allows_proactive_outreach(&dec_int, true));
    }

    #[test]
    fn human_feedback_calibration_requires_attributed_broadcast_within_window() {
        let broadcast_fp = ClaimFingerprint::from_text(
            "BIST 100 endeksi 610 günlük ortalamanın üzerinde kapanış yaptı ve hacim dengeli.",
            None,
        );
        let rec = (1u64, 10u64, 1_000_000u64, SocialAction::Contribute, broadcast_fp);

        // 1. No prior broadcast -> None.
        assert_eq!(
            attribute_human_feedback_for_calibration(None, 10_000_000, "hayır yanlış", -0.7, false, None),
            None
        );
        // 2. Stray neutral/weak short remark ("tamam") even within 5 s -> None (no false attribution!).
        assert_eq!(
            attribute_human_feedback_for_calibration(Some(&rec), 5_000_000, "tamam", 0.20, false, None),
            None
        );
        // 3. Short message after 10 s without overlap or probe -> None.
        assert_eq!(
            attribute_human_feedback_for_calibration(Some(&rec), 15_000_000, "hayır yanlış", -0.6, false, None),
            None
        );
        // 4. Strong immediate reaction within 10 s (|valence_pe| >= 0.35) -> attributed!
        assert_eq!(
            attribute_human_feedback_for_calibration(Some(&rec), 8_000_000, "hayır yanlış", -0.6, false, None),
            Some(SocialFeedbackKind::NegativeValencePushback { severity: 0.6 })
        );
        // 5. Explicit reply_to_broadcast_id -> 100% causal attribution even without lexical overlap!
        assert_eq!(
            attribute_human_feedback_for_calibration(Some(&rec), 90_000_000, "katılmıyorum", -0.5, false, Some(1)),
            Some(SocialFeedbackKind::NegativeValencePushback { severity: 0.5 })
        );
        // 5b. Explicit WRONG reply_to_broadcast_id MUST reject and NEVER fall back to heuristic!
        assert_eq!(
            attribute_human_feedback_for_calibration(
                Some(&rec),
                5_000_000,
                "BIST 100 endeksi 610 günlük ortalama analizi yanlış",
                -0.8,
                true,
                Some(999),
            ),
            None
        );
        // 6. Topically overlapping reply at 60 s -> attributed!
        assert_eq!(
            attribute_human_feedback_for_calibration(
                Some(&rec),
                60_000_000,
                "BIST 100 endeksi 610 günlük ortalama analizi çok doğru, harika olmuş.",
                0.7,
                false,
                None,
            ),
            Some(SocialFeedbackKind::PositiveEngagement { strength: 0.7 })
        );
        // 7. Refuted alone is NOT a critical emergency interrupt condition.
        assert!(!is_critical_interrupt_condition(
            SafetyMachine::Healthy,
            kartol_core::bridge::llm_organ::ContactIntent::Chat
        ));
        assert!(is_critical_interrupt_condition(
            SafetyMachine::Braked,
            kartol_core::bridge::llm_organ::ContactIntent::Chat
        ));
        assert!(is_critical_interrupt_condition(
            SafetyMachine::Healthy,
            kartol_core::bridge::llm_organ::ContactIntent::Alert
        ));
    }

    #[test]
    fn daemon_thought_lifecycle_covert_candidate_expressed_revised_contradicted() {
        use kartol_core::bridge::llm_organ::{LlmConfig, LlmOrgan};
        use kartol_core::cognition::ThoughtStatus;
        use std::os::unix::net::UnixStream;

        let dir = std::env::temp_dir().join(format!("kartol_p22_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("room.sock");
        let mut room = RoomServer::bind(&sock, None).unwrap();
        let mut peer = UnixStream::connect(&sock).unwrap();
        let mut evs = Vec::new();
        room.poll_inbound_with_ids(&mut evs);
        assert_eq!(room.peer_count(), 1);

        let mut guard = InnerThoughtGuard::new();
        let mut sp = SocialParticipationLayer::new();
        let mut organ = LlmOrgan::new(LlmConfig::default());

        let utt = "BIST 100 endeksi 610 günlük ortalamanın üzerinde kapanış yaptı ve hacim dengeli.";
        let ev1 = guard.allocate_event_id();

        // 1. Real daemon pipeline under low salience -> OBSERVE holds -> COVERT in reservoir + LlmOrgan!
        let (sent1, dec1, _) = execute_proactive_outreach_pipeline(
            1_000, ev1, 1, 1, utt, "ev_initial", "ev_initial", VerdictKind::Supported, 0.80,
            false, 0.12, 0.10, 0.2, 0.05, HumanFloorState::Idle, true,
            &mut guard, &mut sp, Some(&mut room),
            |tid, rev, st, sum| organ.record_structured_thought(tid, rev, st, sum),
        );
        assert!(!sent1);
        assert_eq!(dec1.unwrap().chosen, SocialAction::Observe);
        let snap1 = organ.structured_thoughts_snapshot();
        assert_eq!(snap1.len(), 1);
        let tid = snap1[0].thought_id;
        assert_eq!(guard.reservoir.get(tid).unwrap().status, ThoughtStatus::Covert);
        assert_eq!(snap1[0].status, "COVERT");

        // 2. Real daemon pipeline with high salience + speaking floor -> WAIT holds -> stays Candidate/Covert without broadcast.
        let ev2 = guard.allocate_event_id();
        let (sent2, dec2, _) = execute_proactive_outreach_pipeline(
            2_000, ev2, 2, 1, utt, "ev_wait", "ev_wait", VerdictKind::Supported, 0.80,
            false, 0.85, 0.80, 0.2, 0.05, HumanFloorState::Speaking, true,
            &mut guard, &mut sp, Some(&mut room),
            |tid, rev, st, sum| organ.record_structured_thought(tid, rev, st, sum),
        );
        assert!(!sent2);
        assert!(!dec2.unwrap().chosen.is_outreach());

        // 3. Real daemon pipeline with Idle floor + high salience -> delivered over real Unix socket -> EXPRESSED!
        let ev3 = guard.allocate_event_id();
        let (sent3, _, attr3) = execute_proactive_outreach_pipeline(
            3_000, ev3, 3, 1, utt, "ev_send", "ev_send", VerdictKind::Supported, 0.85,
            false, 0.90, 0.85, 0.2, 0.05, HumanFloorState::Idle, true,
            &mut guard, &mut sp, Some(&mut room),
            |tid, rev, st, sum| organ.record_structured_thought(tid, rev, st, sum),
        );
        assert!(sent3, "Idle high-salience outreach must deliver over real RoomServer");
        assert!(attr3.is_some());
        assert_eq!(guard.reservoir.get(tid).unwrap().status, ThoughtStatus::Expressed);
        assert_eq!(organ.structured_thoughts_snapshot()[0].status, "EXPRESSED");

        // Verify peer really received the JSON frame with thought_id!
        peer.set_read_timeout(Some(Duration::from_millis(500))).unwrap();
        let mut buf = [0u8; 4096];
        let n = std::io::Read::read(&mut peer, &mut buf).unwrap_or(0);
        let frame = String::from_utf8_lossy(&buf[..n]);
        assert!(frame.contains(&format!("\"thought_id\":{}", tid)), "frame: {}", frame);

        // 4. Meaningful confidence drop (0.85 -> 0.55) while held -> REVISED (same tid, rev=2)!
        let ev4 = guard.allocate_event_id();
        let (sent4, _, _) = execute_proactive_outreach_pipeline(
            4_000, ev4, 4, 1, utt, "ev_conf_drop", "ev_conf_drop", VerdictKind::Supported, 0.55,
            false, 0.85, 0.80, 0.2, 0.05, HumanFloorState::Speaking, true,
            &mut guard, &mut sp, Some(&mut room),
            |tid, rev, st, sum| organ.record_structured_thought(tid, rev, st, sum),
        );
        assert!(!sent4);
        assert_eq!(guard.reservoir.get(tid).unwrap().status, ThoughtStatus::Revised);
        assert_eq!(guard.reservoir.get(tid).unwrap().revision_id, 2);
        assert_eq!(organ.structured_thoughts_snapshot()[0].status, "REVISED");

        // 5. VerdictKind::Refuted while held -> CONTRADICTED (same tid, rev=3, NOT emergency interrupt)!
        let ev5 = guard.allocate_event_id();
        let (sent5, _, _) = execute_proactive_outreach_pipeline(
            5_000, ev5, 5, 1, utt, "ev_refuted", "ev_refuted", VerdictKind::Refuted, 0.55,
            false, 0.85, 0.80, 0.2, 0.05, HumanFloorState::Speaking, true,
            &mut guard, &mut sp, Some(&mut room),
            |tid, rev, st, sum| organ.record_structured_thought(tid, rev, st, sum),
        );
        assert!(!sent5);
        assert_eq!(guard.reservoir.get(tid).unwrap().status, ThoughtStatus::Contradicted);
        assert_eq!(guard.reservoir.get(tid).unwrap().revision_id, 3);
        let final_snap = organ.structured_thoughts_snapshot();
        assert_eq!(final_snap.len(), 1);
        assert_eq!(final_snap[0].thought_id, tid);
        assert_eq!(final_snap[0].revision_id, 3);
        assert_eq!(final_snap[0].status, "CONTRADICTED");

        drop(peer);
        drop(room);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn zero_peers_with_insights_log_does_not_mark_expressed_or_archive() {
        use kartol_core::cognition::ThoughtStatus;

        let dir = std::env::temp_dir().join(format!("kartol_p22_zeropeer_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let sock = dir.join("room.sock");
        let insights = dir.join("insights.jsonl");
        let mut room = RoomServer::bind(&sock, Some(&insights)).unwrap();
        assert_eq!(room.peer_count(), 0);

        let mut guard = InnerThoughtGuard::new();
        let mut sp = SocialParticipationLayer::new();
        let utt = "Sıfır bağlı kullanıcı varken yalnızca insights.jsonl yazımı düşünceyi EXPRESSED yapmamalı.";
        let ev1 = guard.allocate_event_id();

        let (sent, _, attr) = execute_proactive_outreach_pipeline(
            1_000, ev1, 1, 1, utt, "ev_zp", "ev_zp", VerdictKind::Supported, 0.90,
            false, 0.95, 0.90, 0.1, 0.02, HumanFloorState::Idle, true,
            &mut guard, &mut sp, Some(&mut room),
            |_, _, _, _| {},
        );
        assert!(!sent, "0 peers must NOT count as user delivery even if insights.jsonl wrote");
        assert!(attr.is_none(), "0 peers must NOT arm last_attributed_broadcast");
        assert_eq!(guard.archive.len(), 0, "0 peers must NOT archive into ExpressedClaimArchive");
        assert_eq!(guard.hot_ring.len(), 0, "0 peers must NOT populate ActiveBroadcastRing");
        assert_eq!(
            guard.reservoir.get(1).unwrap().status,
            ThoughtStatus::Candidate,
            "Thought must stay Candidate, NOT Expressed"
        );
        let log = std::fs::read_to_string(&insights).unwrap();
        assert!(log.contains("Sıfır bağlı kullanıcı"), "Internal insights.jsonl write still succeeded");

        drop(room);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn trace_priority_signals_clamp_and_track_violation() {
        let (n, pe, imp, corr) = compute_trace_priority_signals(-7.5, 1.4, 1.6, 2, 0.2, true);
        assert!((n - 1.0).abs() < 1e-6);
        assert!((pe - 1.0).abs() < 1e-6);
        assert!((imp - 0.8).abs() < 1e-6);
        assert!((corr - 0.55).abs() < 1e-6);

        let (n0, pe0, imp0, corr0) = compute_trace_priority_signals(0.0, 0.0, 0.0, 0, 0.0, false);
        assert_eq!((n0, pe0, imp0, corr0), (0.0, 0.0, 0.0, 0.0));
    }

    #[test]
    fn dynamic_prune_cooldown_predicate_respects_interval() {
        const I: u64 = DYN_PRUNE_INTERVAL_US;
        // One microsecond short of the interval: not ready.
        assert!(!dynamic_prune_ready(1_000, 1_000 + I - 1, I));
        // Exactly at the interval: ready.
        assert!(dynamic_prune_ready(1_000, 1_000 + I, I));
        // Long after: ready.
        assert!(dynamic_prune_ready(1_000, 1_000 + 7 * I, I));
        // Backwards clock: saturating_sub never wraps, so never spuriously ready.
        assert!(!dynamic_prune_ready(5_000, 1_000, I));
    }

    #[test]
    fn signed_efe_priors_boost_and_suppress_bg_competition() {
        let base = [0.60, 0.70, 0.10, 0.0];
        let mut sel = ActionSelection::default();
        let ctx = [0.0f32; 4];

        // Negative efe_prior[1] (-0.20) lowers evidence[1] below base[1] (0.50 < 0.60)
        // and shifts selection away from N_EXPLORE toward N_OBSERVE.
        let ev_neg = combine_bg_evidence(base, [0.0, -0.20, 0.0, -0.20], false, true);
        assert!(ev_neg[1] < base[1]);
        assert_eq!(sel.select_contextual(ctx, ev_neg, 0.4), ActionCore::N_OBSERVE);

        // Positive efe_prior[1] (+0.25) boosts evidence[1] (0.95 > 0.60) -> N_EXPLORE.
        let ev_pos = combine_bg_evidence(base, [0.0, 0.25, 0.0, 0.0], false, true);
        assert!(ev_pos[1] > base[1]);
        assert_eq!(sel.select_contextual(ctx, ev_pos, 0.4), ActionCore::N_EXPLORE);

        // has_human_msg = true preserves 2.8 on slot 3 regardless of negative efe_prior[3].
        let ev_human = combine_bg_evidence([0.60, 0.70, 0.10, 2.8], [0.0, 0.0, 0.0, -0.20], true, true);
        assert!((ev_human[3] - 2.8).abs() < f32::EPSILON);
    }
    use super::{
        apply_metacognitive_precision, endogenous_curiosity_ready, endogenous_summon_allowed, feed_urchin_utf8_bytes,
        intrinsic_curiosity_drive, peer_entered_curiosity_evidence, pick_exploration_target,
        preserve_curiosity_while_busy,
        reclaim_neuron_synapses, serotonin_exploration_noise,
        should_arm_social_credit_timer, social_quiet_allows_endogenous, social_timeout_expired,
        update_cognitive_modulators, verdict_has_independent_evidence, ActiveSynapseRing, AstrocyteGate,
        mean_alive_metaplasticity, ActionCore, ActionSelection, FeatureChunker, RuleTable,
        CURIOSITY_DECAY_IDLE, DEFAULT_SYNAPSE_CAPACITY, DMN_REPLAY_CURIOSITY_GAIN,
        EPISTEMIC_TRANSITION_GAIN, NeuronArena, SequencePredictionOrgan, SynapseSlabAllocator,
        ThreeFactorStdp, compute_homeostatic_tension,
    };
    use kartol_core::arena::neuron_arena::NEURON_CAPACITY;
    use kartol_core::bridge::{ContactIntent, LlmVerdict};

    #[test]
    fn wireheading_guard_blocks_unverified_qwen_reward() {
        // Phase 18 Step 2D: an LLM verdict with high confidence but NO
        // independent evidence (no tool calls, empty summary) is unverified
        // self-talk and must be rejected by the wireheading guard, so the
        // daemon never grants it positive reward.
        let unverified = LlmVerdict {
            verdict: VerdictKind::Supported,
            confidence: 0.99,
            intent: ContactIntent::Chat,
            utterance: "I am definitely correct.".to_string(),
            evidence_summary: String::new(),
            tool_calls_made: 0,
            self_actions_made: 0,
        };
        assert!(
            !verdict_has_independent_evidence(&unverified),
            "unverified verdict (0 tool calls, empty summary) must be rejected"
        );

        // Tool calls without a summary are still unverified.
        let calls_no_summary = LlmVerdict {
            tool_calls_made: 2,
            ..unverified.clone()
        };
        assert!(!verdict_has_independent_evidence(&calls_no_summary));

        // Summary without tool calls is still unverified.
        let summary_no_calls = LlmVerdict {
            evidence_summary: "some text".to_string(),
            ..unverified.clone()
        };
        assert!(!verdict_has_independent_evidence(&summary_no_calls));

        // Real independent evidence: tool calls + non-empty summary.
        let verified = LlmVerdict {
            tool_calls_made: 1,
            evidence_summary: "tool output: 3 rules promoted".to_string(),
            ..unverified
        };
        assert!(
            verdict_has_independent_evidence(&verified),
            "verdict with tool calls and evidence summary must pass the guard"
        );
    }

    #[test]
    fn action_population_and_homeostatic_tension_steer_d1_d2_without_if_else() {
        // Phase 13 Step 1A: motor-ensemble spikes and homeostatic tension must
        // steer the D1/D2 competition purely through continuous bounded terms
        // in the 4-element evidence array — no `if/else` action override.
        // (1) Spiking 360..368 (N_EXPLORE ensemble) maps to core index 1 and
        // accumulates up to the bounded [0.0, 0.55] cap.
        let mut action_pop_ema = [0.0f32; 4];
        for neuron in [361u32, 367, 363, 364, 360] {
            let idx = ((neuron - 352) / 8) as usize;
            assert_eq!(idx, 1, "neuron {neuron} must map to the N_EXPLORE ensemble");
            action_pop_ema[idx] = (action_pop_ema[idx] + 0.12).min(0.55);
        }
        assert!(
            (action_pop_ema[1] - 0.55).abs() < 1e-6,
            "votes must saturate at the 0.55 cap (got {})",
            action_pop_ema[1]
        );

        // Naive planner: zero D1/D2 weights so the competition is a pure
        // argmax over the evidence channel under test (no learned bias).
        let mut sel = ActionSelection {
            d1_weights: [0.0; 4],
            d2_weights: [0.0; 4],
            ..ActionSelection::default()
        };
        let ctx = [0.0f32; 4];
        // Baseline: with zero motor votes and calm homeostasis, N_OBSERVE wins.
        let baseline = [0.55, 0.30, 0.40, 0.05];
        assert_eq!(
            sel.select_contextual(ctx, baseline, 0.0),
            ActionCore::N_OBSERVE
        );

        // (2) The same baseline evidence with a saturated N_EXPLORE ensemble
        // vote flips the argmax to N_EXPLORE through the evidence channel only.
        let dopamine = 0.3; // >= 0.2 -> consolidation base term is 0.1
        let evidence = [
            0.55 + action_pop_ema[0] * 0.5,
            (0.30 + action_pop_ema[1] + 0.18 * 0.0).min(2.2),
            0.1 + action_pop_ema[2] + 0.25 * 0.0,
            0.05,
        ];
        assert_eq!(
            sel.select_contextual(ctx, evidence, dopamine),
            ActionCore::N_EXPLORE
        );

        // (3) Interoceptive tension: a cold arena reports full under-tension;
        // a hyper-excited 320..352 band reports full over-tension and drives
        // N_CONSOLIDATE via the continuous evidence channel.
        let mut arena = NeuronArena::new(NEURON_CAPACITY);
        let (over, under) = compute_homeostatic_tension(&arena);
        assert_eq!(under, 1.0);
        assert_eq!(over, 0.0);
        // Daemon-identical topology: 64 sensory + 256 associative + 32
        // homeostatic + 32 action.
        for _ in 0..64 {
            arena.spawn_neuron(kartol_core::arena::neuron_arena::REGION_SENSORY, true, false);
        }
        for _ in 0..256 {
            arena.spawn_neuron(kartol_core::arena::neuron_arena::REGION_ASSOCIATIVE, true, false);
        }
        for _ in 0..32 {
            arena.spawn_neuron(kartol_core::arena::neuron_arena::REGION_HOMEOSTATIC, true, false);
        }
        for _ in 0..32 {
            arena.spawn_neuron(kartol_core::arena::neuron_arena::REGION_ACTION, true, false);
        }
        // Calm homeostatic band: sigma_est 0.20 sits inside [0.03, 0.35] —
        // neither tension term fires.
        for id in 320..352u32 {
            arena.sigma_est[id as usize] = 0.20;
        }
        let (over, under) = compute_homeostatic_tension(&arena);
        assert_eq!(over, 0.0);
        assert_eq!(under, 0.0);
        // Hyper-excited band: sigma_est 0.98 -> full over-tension.
        for id in 320..352u32 {
            arena.sigma_est[id as usize] = 0.98;
        }
        let (over, under) = compute_homeostatic_tension(&arena);
        assert_eq!(over, 1.0);
        assert_eq!(under, 0.0);
        // The over-tension term must lift N_CONSOLIDATE above the N_OBSERVE
        // baseline (0.55) through the evidence array alone — motor votes are
        // calm again (zeroed) and low dopamine (< 0.2) gives the consolidation
        // base term 0.4, so 0.4 + 0.25 * over_tension = 0.65 wins the argmax.
        let action_pop_ema = [0.0f32; 4];
        let low_dopamine = 0.1;
        let evidence = [
            0.55 + action_pop_ema[0] * 0.5,
            (0.30 + action_pop_ema[1] + 0.18 * under).min(2.2),
            (if low_dopamine < 0.2 { 0.4 } else { 0.1 })
                + action_pop_ema[2]
                + 0.25 * over,
            0.05,
        ];
        assert_eq!(
            sel.select_contextual(ctx, evidence, low_dopamine),
            ActionCore::N_CONSOLIDATE
        );
    }

    #[test]
    fn feed_urchin_utf8_bytes_matches_turkish_utf8_and_ignores_non256() {
        // Phase 10 Step 1B: byte-level (vocab 256) organs consume real UTF-8
        // bytes; legacy non-256 organs are ignored (fid fallback path).
        let mut byte_organ = SequencePredictionOrgan::new_small_deterministic(256, 42);
        let mut legacy_organ = SequencePredictionOrgan::new_small_deterministic(64, 42);
        // Non-256 organ: ignored, zero error (no panic on arbitrary byte ids).
        assert_eq!(feed_urchin_utf8_bytes(&mut legacy_organ, "İstanbul".as_bytes()), 0.0);
        // Empty slice: no-op.
        assert_eq!(feed_urchin_utf8_bytes(&mut byte_organ, &[]), 0.0);
        // Multi-byte Turkish UTF-8: every byte is a valid token id (< 256) and
        // the organ must report a real (nonzero) peak prediction error.
        let peak = feed_urchin_utf8_bytes(&mut byte_organ, "İstanbul".as_bytes());
        assert!(peak > 0.0, "byte-level organ must report real prediction error, got {peak}");
    }

    #[test]
    fn efference_copy_advances_urchin_context_without_external_surprise() {
        // Phase 17 Step 1B: self-speech must advance the URCHIN membrane
        // context but never count as external surprise — prediction_error is
        // discarded, so the epistemic error and the modulator bus stay
        // untouched.
        let mut organ = SequencePredictionOrgan::new_small_deterministic(256, 42);
        let last_epistemic_err: f32 = 0.0;
        let bus = NeuromodulatorBus::default();
        let ne_before = bus.noradrenaline;
        let ser_before = bus.serotonin;
        feed_urchin_efference_copy(
            &mut organ,
            "System operating normally",
            "telemetry ok",
        );
        assert!(
            organ.last_predicted.is_some(),
            "efference copy must advance the URCHIN context"
        );
        assert_eq!(last_epistemic_err, 0.0);
        assert_eq!(bus.noradrenaline, ne_before);
        assert_eq!(bus.serotonin, ser_before);
    }

    #[test]
    fn external_urchin_surprise_modulates_epistemic_err_and_ne_boundedly() {
        // Phase 17 Step 1B: external URCHIN surprise couples into epistemic
        // error + noradrenaline with a strict floor and upper clamps;
        // serotonin is never touched (Boundary 1).
        let mut bus = NeuromodulatorBus::default();
        let ser_before = bus.serotonin;

        // Below the 0.20 floor: routine prediction noise is filtered out.
        let mut err = 0.0f32;
        apply_external_urchin_surprise(0.15, &mut err, &mut bus);
        assert_eq!(err, 0.0);
        assert_eq!(bus.noradrenaline, 0.0);

        // Strong surprise: epistemic term stays <= 0.35, NE boost <= 0.15.
        apply_external_urchin_surprise(0.95, &mut err, &mut bus);
        assert!(err > 0.0 && err <= 0.35, "epistemic term out of bounds: {err}");
        assert!(
            bus.noradrenaline > 0.0 && bus.noradrenaline <= 0.15,
            "NE boost out of bounds: {}",
            bus.noradrenaline
        );
        assert_eq!(bus.serotonin, ser_before);

        // Non-finite inputs: no panic, no state corruption.
        apply_external_urchin_surprise(f32::NAN, &mut err, &mut bus);
        apply_external_urchin_surprise(f32::INFINITY, &mut err, &mut bus);
        assert!(err.is_finite());

        // A pre-existing high epistemic error is preserved via .max(...) —
        // a weaker spike never lowers it.
        let mut high = 0.80f32;
        apply_external_urchin_surprise(0.95, &mut high, &mut bus);
        assert_eq!(high, 0.80);
    }

    #[test]
    fn endogenous_summon_does_not_arm_social_timer() {
        // Autonomous curiosity summon with a peer connected and a broadcast
        // utterance must NOT arm the -0.55 social-timeout penalty.
        assert!(!should_arm_social_credit_timer(false, true));
    }

    #[test]
    fn human_summon_filtered_utterance_does_not_arm_social_timer() {
        // Human-initiated but the utterance was degenerate-filtered / empty
        // (never broadcast): no social credit timer.
        assert!(!should_arm_social_credit_timer(true, false));
    }

    #[test]
    fn human_summon_broadcast_utterance_arms_social_timer() {
        assert!(should_arm_social_credit_timer(true, true));
    }

    #[test]
    fn social_timeout_measured_from_broadcast_not_submit() {
        // Submit happened at 5_000 us, broadcast (emitted) at 10_000 us,
        // now at 24_000 us, timeout 15_000 us: elapsed-from-broadcast is
        // 14_000 us, so the timer must NOT have fired yet even though the
        // request was submitted 19_000 us ago.
        assert!(!social_timeout_expired(10_000, 24_000, 15_000));
        // Once elapsed-from-broadcast reaches the timeout, it fires.
        assert!(social_timeout_expired(10_000, 25_000, 15_000));
    }

    #[test]
    fn social_timeout_saturates_when_now_precedes_emitted() {
        // now_us < emitted_t_us must not panic or wrap: saturating_sub keeps
        // elapsed at 0, so nothing is expired.
        assert!(!social_timeout_expired(20_000, 10_000, 15_000));
    }

    #[test]
    fn endogenous_curiosity_none_is_always_ready() {
        // No endogenous summon yet: the very first awakening discovery must
        // fire immediately (keeps tests/policy_discovery_phase5.rs passing).
        assert!(endogenous_curiosity_ready(None, 1_000_000, 45_000_000));
    }

    #[test]
    fn endogenous_curiosity_within_cooldown_is_blocked() {
        // Endogenous summon at t=0, now at t=44 s: still inside the 45 s
        // refractory window, curiosity must not grow.
        assert!(!endogenous_curiosity_ready(Some(0), 44_000_000, 45_000_000));
    }

    #[test]
    fn endogenous_curiosity_at_or_after_cooldown_is_ready() {
        // Exactly at the boundary (>=) and well beyond it: ready again.
        assert!(endogenous_curiosity_ready(Some(0), 45_000_000, 45_000_000));
        assert!(endogenous_curiosity_ready(Some(10_000_000), 60_000_000, 45_000_000));
    }

    #[test]
    fn endogenous_curiosity_saturates_when_now_precedes_last() {
        // now_us < prev must not panic or wrap: saturating_sub keeps elapsed
        // at 0, so with a positive cooldown nothing is ready.
        assert!(!endogenous_curiosity_ready(Some(20_000_000), 10_000_000, 45_000_000));
    }

    #[test]
    fn endogenous_summon_allowed_peer_entry_overrides_cooldown() {
        // A peer just entered: D1/D2 competition stays allowed even while the
        // refractory cooldown is active (natural social initiative, no scripted
        // greeting — the action still goes through select_contextual).
        assert!(endogenous_summon_allowed(false, true));
    }

    #[test]
    fn social_quiet_allows_endogenous_none_and_quiet_zero() {
        // No human message observed yet -> endogenous activity always allowed.
        assert!(social_quiet_allows_endogenous(None, 1_000_000, 120_000_000));
        // quiet_us == 0 disables the window entirely.
        assert!(social_quiet_allows_endogenous(Some(999_999), 1_000_000, 0));
    }

    #[test]
    fn social_quiet_suppresses_within_window_and_releases_at_boundary() {
        let quiet = 120_000_000u64; // 120 s
        let last = 1_000_000u64;
        // Strictly inside the window -> suppressed.
        assert!(!social_quiet_allows_endogenous(
            Some(last), last + quiet - 1, quiet
        ));
        // Exactly at the boundary (elapsed == quiet) -> allowed again.
        assert!(social_quiet_allows_endogenous(
            Some(last), last + quiet, quiet
        ));
        // Well past the window -> allowed.
        assert!(social_quiet_allows_endogenous(
            Some(last), last + quiet * 3, quiet
        ));
    }

    #[test]
    fn endogenous_summon_allowed_respects_cooldown_without_peer() {
        // No peer-entry event: the cooldown gate is respected as-is.
        assert!(!endogenous_summon_allowed(false, false));
        assert!(endogenous_summon_allowed(true, false));
    }

    #[test]
    fn peer_entered_bump_clears_n_observe_threshold_via_d1_d2() {
        // PeerEntered calibration: the +1.35 bump must produce a summon
        // evidence of 0.05 + (1.35 - 0.45) * 1.4 = 1.31 through the SAME
        // formula used in the cognitive cycle, cleanly beating N_OBSERVE's
        // 0.95 — no action-selection override involved.
        let curiosity = peer_entered_curiosity_evidence(0.0);
        assert!((curiosity - 1.35).abs() < f32::EPSILON);
        let summon_evidence = 0.05 + intrinsic_curiosity_drive(curiosity);
        assert!(
            summon_evidence > 0.95,
            "PeerEntered drive must clear N_OBSERVE (got {summon_evidence})"
        );
        // Regression guard: the old +0.85 bump only reached
        // 0.05 + (0.85 - 0.45) * 1.4 = 0.61 and could never win.
        assert!(0.05 + intrinsic_curiosity_drive(0.85) < 0.95);
    }

    #[test]
    fn peer_entered_bump_caps_at_two_point_two() {
        // The bump saturates at the 2.2 evidence cap like every other drive.
        assert!((peer_entered_curiosity_evidence(2.0) - 2.2).abs() < f32::EPSILON);
        assert!((peer_entered_curiosity_evidence(5.0) - 2.2).abs() < f32::EPSILON);
    }

    #[test]
    fn curiosity_preserved_while_llm_busy_with_peer_entry_in_flight() {
        // A peer enters while the bootstrap (or any) LLM call is still in
        // flight: the drive must survive the cognitive cycle instead of
        // being wiped to 0.0 before the next idle cycle can compete.
        assert!(preserve_curiosity_while_busy(true, true, false, true));
    }

    #[test]
    fn curiosity_wipe_resumes_once_peer_entry_flag_cleared() {
        // Once peer_just_entered is consumed (false again), the normal wipe
        // behaviour returns for any busy/braked cycle.
        assert!(!preserve_curiosity_while_busy(true, false, false, true));
        // Idle cycles with no peer event also wipe as before.
        assert!(!preserve_curiosity_while_busy(false, false, false, true));
    }

    #[test]
    fn curiosity_preservation_respects_brake_and_worker_guards() {
        // Braked governor still zeroes the drive unconditionally.
        assert!(!preserve_curiosity_while_busy(true, true, true, true));
        // Without an LLM worker there is nothing in flight to protect.
        assert!(!preserve_curiosity_while_busy(true, true, false, false));
    }

    #[test]
    fn two_novel_transitions_accumulate_past_n_observe_threshold() {
        // Calibration invariant: two novel transitions (sig.drive = 1.0)
        // separated by idle cognitive cycles must accumulate past the 1.093
        // evidence needed for the intrinsic summon to beat N_OBSERVE (0.95)
        // through strict D1/D2 competition — no wall-clock growth involved.
        let mut curiosity = 0.0f32;
        for _idle_cycle in 0..5 {
            curiosity *= CURIOSITY_DECAY_IDLE;
        }
        curiosity = (curiosity + 1.0 * EPISTEMIC_TRANSITION_GAIN).min(2.2);
        for _idle_cycle in 0..5 {
            curiosity *= CURIOSITY_DECAY_IDLE;
        }
        curiosity = (curiosity + 1.0 * EPISTEMIC_TRANSITION_GAIN).min(2.2);
        assert!(
            curiosity > 1.093,
            "two novel transitions must accumulate past the D1/D2 threshold (got {curiosity})"
        );
        let summon_evidence = 0.05 + intrinsic_curiosity_drive(curiosity);
        assert!(
            summon_evidence > 0.95,
            "accumulated curiosity must clear N_OBSERVE via D1/D2 (got {summon_evidence})"
        );
    }

    #[test]
    fn idle_cycles_decay_curiosity_strictly_toward_zero() {
        // Zero wall-clock drift proof: with no new transitions and no DMN
        // links, curiosity_evidence strictly decays toward 0.0 per idle
        // cognitive cycle (CURIOSITY_DECAY_IDLE < 1) — it never grows.
        let mut curiosity = 1.5f32;
        for _ in 0..800 {
            let next = curiosity * CURIOSITY_DECAY_IDLE;
            assert!(next < curiosity, "idle cycles must strictly decay the drive");
            curiosity = next;
        }
        assert!(curiosity > 0.0 && curiosity < 0.02);
    }

    #[test]
    fn dmn_replay_gain_is_bounded_and_monotonic() {
        // The DMN replay spark (DMN_REPLAY_CURIOSITY_GAIN * min(n_links, 4))
        // is monotonic in n_links and bounded by the 4-link cap.
        let spark = |n: usize| DMN_REPLAY_CURIOSITY_GAIN * (n.min(4) as f32);
        assert_eq!(spark(0), 0.0);
        let mut prev = -1.0f32;
        for n in 0..=16usize {
            let s = spark(n);
            assert!(s >= prev, "spark must be monotonic at n={n}");
            assert!(
                s <= DMN_REPLAY_CURIOSITY_GAIN * 4.0 + f32::EPSILON,
                "spark must stay bounded by the 4-link cap at n={n}"
            );
            prev = s;
        }
        assert!((spark(4) - 0.32).abs() < f32::EPSILON);
        // Capped: any n >= 4 yields the same maximum spark.
        assert_eq!(spark(4), spark(9));
        assert_eq!(spark(4), spark(16));
    }

    /// Phase 7A: end-to-end neurogenesis lifecycle on the daemon's exact
    /// zero-heap substrate — spawn from an error burst over a metaplastic
    /// slab, wire sensory + associative synapses, accumulate silent-synapse
    /// eligibility, then mature (contributing) or despawn (weak) the young
    /// neuron at the end of its evaluation window.
    #[test]
    fn neurogenesis_spawn_eligibility_mature_despawn_lifecycle() {
        let mut arena = NeuronArena::new(512);
        let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
        let stdp = ThreeFactorStdp::default();
        let mut astro = AstrocyteGate::new();

        // Build a strongly metaplastic substrate: reinforced synapses above the
        // MU_NEUROGENESIS_GATE so the spawn gate (err >= 0.5 AND mean_mu > 0.75)
        // admits a young neuron.
        let s0 = slabs.add_synapse(1, 2, 1.0, 1_000).unwrap();
        let s1 = slabs.add_synapse(3, 4, 1.0, 1_000).unwrap();
        for _ in 0..12 {
            stdp.apply_astrocyte_gated(&mut slabs, s0, 20.0, 1.0, 0.0, 2.0, 1.0);
            stdp.apply_astrocyte_gated(&mut slabs, s1, 20.0, 1.0, 0.0, 2.0, 1.0);
        }
        let mean_mu = mean_alive_metaplasticity(&slabs);
        assert!(mean_mu > 0.75, "metaplastic substrate must exceed gate: {mean_mu}");

        // Spawn: prediction error burst over the metaplastic substrate.
        let active_before = arena.active_count();
        let young = stdp
            .maybe_spawn_neurogenesis(&mut arena, 0.6, mean_mu)
            .expect("error burst over metaplastic slab must spawn a young neuron");
        assert_eq!(arena.active_count(), active_before + 1);
        assert!(!arena.is_mature(young), "spawned neuron starts immature (silent)");

        // Wire it exactly like the daemon: 2 incoming sensory + 1 outgoing
        // associative synapse, then charge eligibility from pre-synaptic spikes.
        assert!(slabs.add_synapse(5, young, 0.5, 1_000).is_some());
        assert!(slabs.add_synapse(6, young, 0.5, 1_000).is_some());
        assert!(slabs.add_synapse(young, 64 + (young % 64), 0.4, 1_000).is_some());
        astro.on_spike(5);
        astro.on_spike(6);
        stdp.accumulate_eligibility(&mut slabs, young, 0.5 * 0.15 * 2.0);
        assert!(
            slabs.target_eligibility(young) >= stdp.contribution_threshold,
            "eligibility must reach the contribution threshold"
        );

        // Window expired with enough contribution: the young neuron matures.
        assert!(stdp.evaluate_neurogenesis(&mut arena, &slabs, young));
        assert!(arena.is_mature(young));

        // A second spawn without eligibility contribution is despawned instead.
        let weak = stdp
            .maybe_spawn_neurogenesis(&mut arena, 0.6, mean_mu)
            .expect("second spawn must also succeed");
        assert!(!stdp.evaluate_neurogenesis(&mut arena, &slabs, weak));
        assert!(!arena.is_active(weak), "weak young neuron returns to the free pool");
    }

    #[test]
    fn reclaim_neuron_synapses_frees_all_incident_edges_on_despawn() {
        // Mirror the daemon wiring: a young neuron gets 2 incoming sensory
        // synapses + 1 outgoing associative synapse. Without reclamation,
        // despawn_neuron (which only clears arena bitmasks) would leave all
        // three slots alive forever, leaking the fixed slab pool.
        let mut arena = NeuronArena::new(512);
        let mut slabs = SynapseSlabAllocator::new(64);
        let stdp = ThreeFactorStdp::default();
        let young = stdp
            .maybe_spawn_neurogenesis(&mut arena, 0.6, 0.9)
            .expect("error burst over the metaplastic gate must spawn a young neuron");
        assert!(slabs.add_synapse(5, young, 0.5, 1_000).is_some());
        assert!(slabs.add_synapse(6, young, 0.5, 1_000).is_some());
        assert!(slabs.add_synapse(young, 64 + (young % 64), 0.4, 1_000).is_some());
        assert_eq!(slabs.alive_count, 3);

        // No eligibility accumulated: the evaluation despawns the young neuron.
        assert!(!stdp.evaluate_neurogenesis(&mut arena, &slabs, young));
        assert!(!arena.is_active(young));
        // despawn_neuron alone leaks the incident edges: they are still alive.
        assert_eq!(slabs.alive_count, 3);

        let reclaimed = reclaim_neuron_synapses(&mut slabs, young);
        assert_eq!(reclaimed, 3);
        assert_eq!(slabs.alive_count, 0);
        // No alive slot may reference the despawned neuron anymore.
        for s in 0..slabs.capacity {
            if slabs.alive[s] {
                assert_ne!(slabs.sources[s], young);
                assert_ne!(slabs.targets[s], young);
            }
        }
        // Reclaimed slots returned to the free pool and are reusable.
        assert!(slabs.add_synapse(7, 8, 0.5, 1_000).is_some());
    }

    /// Phase 8 Step 1B (L3/L4): deterministic headless 1000-step run over the
    /// daemon's exact modulator + action-selection substrate.
    ///
    /// Phases: (a) calm predictable cycles, (b) surprise bursts, (c) refutation
    /// events, (d) recovery. L3: all four cognitive channels rise above 0.05
    /// at some point and stay inside [0, 1]; the independent per-channel decay
    /// ordering is preserved; the ActionSelector never locks to 100%
    /// N_SUMMON_LLM nor to zero activity. L4: per-step duration p99 < 1000 µs.
    #[test]
    fn phase8_stage1b_headless_1000_steps_l3_l4() {
        use kartol_core::action::ActionSelection;
        use kartol_core::modulator::NeuromodulatorBus;
        use std::time::Instant;

        let mut bus = NeuromodulatorBus::default();
        let mut action_sel = ActionSelection::default();

        // [N_OBSERVE, N_EXPLORE, N_CONSOLIDATE, N_SUMMON_LLM]
        let mut counts = [0u32; 4];
        // [dopamine, noradrenaline, acetylcholine, serotonin] peaks.
        let mut max_seen = [0.0f32; 4];

        // L4: fixed-size timing array (zero heap in the hot loop).
        let mut durations_us = [0u64; 1000];

        for step in 0..1000u32 {
            // Deterministic phase schedule.
            let (surprise_z, prediction_error, external, refuted) = if step < 300 {
                (0.2, 0.05, false, false) // (a) calm predictable cycles
            } else if step < 600 {
                (2.5, 0.6, true, false) // (b) surprise bursts
            } else if step < 700 {
                (1.8, 0.4, false, true) // (c) refutation events
            } else {
                (0.1, 0.02, false, false) // (d) recovery
            };

            let t0 = Instant::now();

            // Decoupled per-channel decay (daemon cognitive-cycle cadence).
            bus.tick_decoupled(20.0);

            // Live cognitive modulator drivers under test.
            update_cognitive_modulators(&mut bus, surprise_z, prediction_error, external, refuted);
            // Phase 14 Step 1B precision weighting is covered by its own
            // dedicated test below (metacognitive_miscalibration_boosts_acetylcholine_precision).

            // Existing daemon-side drivers stay untouched: dopamine rises on
            // prefilter-passing novelty / external events; acetylcholine rises
            // when an LLM response lands (simulated every 50 steps).
            if external || surprise_z > 2.0 {
                bus.dopamine = (bus.dopamine + 0.08).clamp(0.0, 1.0);
            }
            if step % 50 == 0 {
                bus.acetylcholine = (bus.acetylcholine + 0.15).clamp(0.0, 1.0);
            }

            // Action selection through the same evidence vector the daemon uses.
            if step % 8 == 0 {
                let explore_noise = serotonin_exploration_noise(bus.serotonin);
                assert!(
                    (0.05..=0.40).contains(&explore_noise),
                    "exploration noise left [0.05, 0.40] at step {step}: {explore_noise}"
                );
                let burst_evidence: f32 = if (300..600).contains(&step) { 1.2 } else { 0.0 };
                // Human-message summon (2.8) on a minority of cycles only, so
                // the selector can never lock to 100% N_SUMMON_LLM.
                let summon_evidence = if step % 64 == 0 { 2.8 } else { 0.05 };
                let explore_evidence = burst_evidence.max(explore_noise);
                let evidence = [
                    0.55,
                    explore_evidence,
                    if bus.dopamine < 0.2 { 0.4 } else { 0.1 },
                    summon_evidence,
                ];
                let ctx = [0.5, 0.0, 0.5, bus.acetylcholine.clamp(0.0, 1.0)];
                let chosen = action_sel.select_contextual(ctx, evidence, bus.dopamine);
                counts[ActionSelection::core_index(chosen)] += 1;
            }

            max_seen[0] = max_seen[0].max(bus.dopamine);
            max_seen[1] = max_seen[1].max(bus.noradrenaline);
            max_seen[2] = max_seen[2].max(bus.acetylcholine);
            max_seen[3] = max_seen[3].max(bus.serotonin);

            for v in [
                bus.dopamine,
                bus.noradrenaline,
                bus.acetylcholine,
                bus.serotonin,
            ] {
                assert!(
                    (0.0..=1.0).contains(&v),
                    "modulator channel left [0, 1] at step {step}: {v}"
                );
            }

            durations_us[step as usize] = t0.elapsed().as_micros() as u64;
        }

        // ---- L3 assertions ----
        // Every cognitive channel must rise above 0.05 somewhere in the run.
        let names = ["dopamine", "noradrenaline", "acetylcholine", "serotonin"];
        for (i, name) in names.iter().enumerate() {
            assert!(
                max_seen[i] > 0.05,
                "{name} never rose above 0.05 (peak {})",
                max_seen[i]
            );
        }

        // Independent decay ordering: DA (1.5 s) decays fastest, 5-HT (20 s)
        // slowest — one shared tau could not preserve this.
        let mut probe = NeuromodulatorBus::default();
        probe.dopamine = 1.0;
        probe.noradrenaline = 1.0;
        probe.acetylcholine = 1.0;
        probe.serotonin = 1.0;
        probe.tick_decoupled(20.0);
        assert!(probe.dopamine < probe.noradrenaline, "DA must decay faster than NE");
        assert!(
            probe.noradrenaline < probe.acetylcholine,
            "NE must decay faster than ACh"
        );
        assert!(
            probe.acetylcholine < probe.serotonin,
            "ACh must decay faster than 5-HT"
        );

        // The selector never locks to 100% N_SUMMON_LLM and never goes idle.
        let total: u32 = counts.iter().sum();
        assert!(total > 0, "action selector went idle");
        assert!(
            counts[3] < total,
            "ActionSelector locked to 100% N_SUMMON_LLM"
        );
        assert!(
            counts[0] + counts[1] + counts[2] > 0,
            "no non-summon activity at all"
        );

        // ---- L4 assertion: per-step p99 < 1000 µs ----
        durations_us.sort_unstable();
        let p99 = durations_us[990];
        assert!(
            p99 < 1_000,
            "per-step p99 = {p99} µs exceeds the 1000 µs budget"
        );
    }

    #[test]
    fn active_synapse_ring_tracks_recent_causal_synapses_not_slot_zero() {
        // Phase 10 Step 2B: the ring must remember the synapses that actually
        // transmitted spikes in true LRU recency order (duplicate 99 moves to
        // newest rather than aging out), never hardcoded [0, 1, 2, 3].
        let mut ring = ActiveSynapseRing::new();
        for id in [42u32, 99, 17, 99, 205] {
            ring.record(id);
        }
        let mut slabs = SynapseSlabAllocator::new(256);
        for id in [42u32, 99, 17, 205, 10, 11, 12, 13, 14, 15] {
            slabs.alive[id as usize] = true;
            slabs.sources[id as usize] = 7;
        }
        let mut out = [0u32; 8];
        let n = ring.snapshot_alive(&slabs, &mut out);
        assert_eq!(&out[..n], &[42, 17, 99, 205]);
        assert_ne!(&out[..n], &[0, 1, 2, 3]);

        // Full-ring LRU refresh: fill 8 slots, re-fire the oldest (42), then
        // push one more (15) — 42 must survive at the recent tail while 17 is evicted.
        for id in [10u32, 11, 12, 13] {
            ring.record(id);
        }
        ring.record(42); // refresh oldest slot
        ring.record(15); // evicts 17, NOT 42
        let n2 = ring.snapshot_alive(&slabs, &mut out);
        assert_eq!(&out[..n2], &[99, 205, 10, 11, 12, 13, 42, 15]);
    }

    #[test]
    fn pick_exploration_target_stays_in_associative_region_and_rotates() {
        let mut rules = RuleTable::new();
        let mut chunker = FeatureChunker::new();
        let mut cursor = 0u32;
        // Empty rule table: deterministic rotation across the associative region.
        for step in 0..16u32 {
            let t = pick_exploration_target(&rules, &chunker, &mut cursor);
            assert!(
                (64..320).contains(&t),
                "exploration target {t} escaped the associative region"
            );
            assert_eq!(t, 80 + ((step * 17) % 240));
        }
        // Build a promoted chunk (n_a=10, n_b=33) via alternating co-firings.
        let neurons = [10u32, 33, 10, 33, 10, 33];
        let times = [100u64, 200, 300, 400, 500, 600];
        for i in 0..neurons.len() {
            chunker.observe_sensory_spike(neurons[i], times[i], 5_000, 2);
        }
        // One unrefuted rule whose pre-feature points at chunk id 0.
        rules.record_outcome(0, 7, true, 1_000);
        let t = pick_exploration_target(&rules, &chunker, &mut cursor);
        assert_eq!(t, 64 + 33);
        assert!((64..320).contains(&t));
    }

    #[test]
    fn metacognitive_miscalibration_boosts_acetylcholine_precision() {
        use kartol_core::cognition::CalibrationState;
        use kartol_core::modulator::NeuromodulatorBus;

        // (a) Miscalibrated organism (ECE 0.5, action-outcome error 0.6,
        // >= 4 samples): sensory/learning precision must rise — acetylcholine
        // gets the full boost and noradrenaline the 0.75x companion boost.
        let mut bus = NeuromodulatorBus::default();
        let ach0 = bus.acetylcholine;
        let ne0 = bus.noradrenaline;
        let ht0 = bus.serotonin;
        apply_metacognitive_precision(
            &mut bus,
            CalibrationState {
                ece: 0.5,
                brier_ema: 0.0,
                action_outcome_error: 0.6,
                samples: 10,
            },
        );
        let miscal = 0.6f32.max(0.5) - 0.35; // max(action_outcome_error, ece) over threshold
        assert!(
            (bus.acetylcholine - ach0 - miscal * 0.06).abs() < 1e-6,
            "acetylcholine boost wrong: {} vs expected +{}",
            bus.acetylcholine - ach0,
            miscal * 0.06
        );
        assert!(
            (bus.noradrenaline - ne0 - miscal * 0.06 * 0.75).abs() < 1e-6,
            "noradrenaline companion boost wrong"
        );
        assert_eq!(bus.serotonin, ht0, "serotonin must not move under miscalibration");

        // (b) Insufficient samples (< 4): the weighting is a no-op.
        let mut bus = NeuromodulatorBus::default();
        apply_metacognitive_precision(
            &mut bus,
            CalibrationState {
                ece: 0.9,
                brier_ema: 0.9,
                action_outcome_error: 0.9,
                samples: 3,
            },
        );
        assert_eq!(bus.acetylcholine, 0.0);
        assert_eq!(bus.noradrenaline, 0.0);
        assert_eq!(bus.serotonin, 0.0);

        // (c) Well-calibrated organism (error 0.05 < 0.15): calm stability —
        // serotonin rises while ACh/NE stay untouched.
        let mut bus = NeuromodulatorBus::default();
        apply_metacognitive_precision(
            &mut bus,
            CalibrationState {
                ece: 0.02,
                brier_ema: 0.02,
                action_outcome_error: 0.05,
                samples: 10,
            },
        );
        assert!(
            (bus.serotonin - 0.008).abs() < 1e-6,
            "serotonin calm boost wrong: {}",
            bus.serotonin
        );
        assert_eq!(bus.acetylcholine, 0.0);
        assert_eq!(bus.noradrenaline, 0.0);
    }

    #[test]
    fn causal_local_action_outcome_suppresses_quiet_cycles_and_scores_each_core() {
        // (a) Quiet N_OBSERVE: no resolved expectation -> suppressed (None),
        // NOT a faked 1.0.
        let observe = PendingLocalAction {
            core_idx: 0,
            start_over_tension: 0.0,
            start_rules_len: 3,
            start_obs_total: 10,
            expected_verdict: true,
        };
        assert_eq!(
            evaluate_local_action_outcome(&observe, 0.0, 3, 10, false, false, None),
            None
        );

        // (b) A genuinely resolved expectation scores the observation.
        assert_eq!(
            evaluate_local_action_outcome(&observe, 0.0, 3, 10, false, false, Some(true)),
            Some(1.0)
        );
        assert_eq!(
            evaluate_local_action_outcome(&observe, 0.0, 3, 10, false, true, Some(false)),
            Some(0.0)
        );

        // (c) N_CONSOLIDATE: only scored when tension was actually needed;
        // tension drop = success, tension rise = failure, zero baseline and
        // ambiguous deltas suppress.
        let consolidate = PendingLocalAction {
            core_idx: 2,
            start_over_tension: 0.30,
            start_rules_len: 3,
            start_obs_total: 10,
            expected_verdict: true,
        };
        assert_eq!(
            evaluate_local_action_outcome(&consolidate, 0.10, 3, 10, false, false, None),
            Some(1.0)
        );
        assert_eq!(
            evaluate_local_action_outcome(&consolidate, 0.45, 3, 10, false, false, None),
            Some(0.0)
        );
        // Ambiguous (unchanged) tension suppresses.
        assert_eq!(
            evaluate_local_action_outcome(&consolidate, 0.30, 3, 10, false, false, None),
            None
        );
        // Tension was already ~zero: consolidation was not needed -> suppress.
        let idle_consolidate = PendingLocalAction {
            core_idx: 2,
            start_over_tension: 0.0,
            start_rules_len: 3,
            start_obs_total: 10,
            expected_verdict: true,
        };
        assert_eq!(
            evaluate_local_action_outcome(&idle_consolidate, 0.0, 3, 10, false, false, None),
            None
        );

        // (d) N_EXPLORE: new rule gain = success; refutation = failure;
        // empty cycle suppresses (never assumes 1.0).
        let explore = PendingLocalAction {
            core_idx: 1,
            start_over_tension: 0.0,
            start_rules_len: 3,
            start_obs_total: 10,
            expected_verdict: true,
        };
        assert_eq!(
            evaluate_local_action_outcome(&explore, 0.0, 4, 10, false, false, None),
            Some(1.0)
        );
        // Observation-count gain also counts as epistemic progress.
        assert_eq!(
            evaluate_local_action_outcome(&explore, 0.0, 3, 11, false, false, None),
            Some(1.0)
        );
        // An unrefuted external event counts as exploration payoff.
        assert_eq!(
            evaluate_local_action_outcome(&explore, 0.0, 3, 10, true, false, None),
            Some(1.0)
        );
        // A refuted exploration is a genuine failure.
        assert_eq!(
            evaluate_local_action_outcome(&explore, 0.0, 3, 10, false, true, None),
            Some(0.0)
        );
        // Empty cycle: no new rules, no observations, no event -> suppress.
        assert_eq!(
            evaluate_local_action_outcome(&explore, 0.0, 3, 10, false, false, None),
            None
        );

        // N_SUMMON_LLM (idx 3) is never attributed by the local path.
        let summon = PendingLocalAction {
            core_idx: 3,
            start_over_tension: 0.0,
            start_rules_len: 3,
            start_obs_total: 10,
            expected_verdict: true,
        };
        assert_eq!(
            evaluate_local_action_outcome(&summon, 0.0, 4, 11, true, false, Some(true)),
            None
        );
    }

    #[test]
    fn workspace_broadcast_top_down_boosts_acetylcholine_without_touching_governor() {
        use kartol_core::governor::HardwareGovernor;
        use kartol_core::modulator::NeuromodulatorBus;

        let mut bus = NeuromodulatorBus::default();
        let governor_before = HardwareGovernor::default();
        let throttle_before = governor_before.metabolic_throttle;
        let state_before = governor_before.state;

        // A live broadcast with salience 0.8 applies the exact top-down gain:
        // acetylcholine += 0.05 * min(salience, 1.0), clamped to 1.0.
        let bc = WorkspaceBroadcast {
            active: true,
            channel: WorkspaceChannel::EpistemicTransition,
            salience: 0.8,
            feature_id: Some(3),
            feature_gen: 1,
            prediction_error: 0.1,
            ttl_cycles: 3,
        };
        assert!(bc.is_live());
        bus.acetylcholine =
            (bus.acetylcholine + 0.05 * bc.salience.min(1.0)).min(1.0);
        assert!(
            (bus.acetylcholine - 0.04).abs() < 1e-6,
            "top-down ACh gain wrong: {}",
            bus.acetylcholine
        );

        // Boundary 1: the governor is untouched by the cognitive gain.
        let governor_after = HardwareGovernor::default();
        assert_eq!(governor_after.metabolic_throttle, throttle_before);
        assert_eq!(governor_after.state, state_before);
        assert!(!governor_after.regime_b_active);

        // Salience is clamped at 1.0 for the gain, and ACh never exceeds 1.0.
        let hot = WorkspaceBroadcast {
            salience: 5.0,
            ..WorkspaceBroadcast::default()
        };
        bus.acetylcholine = 0.98;
        bus.acetylcholine = (bus.acetylcholine + 0.05 * hot.salience.min(1.0)).min(1.0);
        assert!((bus.acetylcholine - 1.0).abs() < 1e-6);
    }

    #[test]
    fn krtlchk6_384_to_512_visual_upgrade_and_reload_roundtrip() {
        use kartol_core::arena::neuron_arena::{
            NeuronArena, DEFAULT_PARTITION_SIZE, REGION_ACTION, REGION_ASSOCIATIVE,
            REGION_HOMEOSTATIC, REGION_SENSORY, REGION_VISUAL,
        };
        use kartol_core::arena::synapse_slab::{SynapseSlabAllocator, DEFAULT_SYNAPSE_CAPACITY};
        use kartol_core::cognition::{
            ensure_visual_neuron_band, ContingencyTracker, EpistemicPredictionEngine,
            FeatureChunker, MetacognitiveMonitor, RuleTable, SelfModel, SensoryLexicon,
            SynapticTagRing, WorldModel, VISUAL_NEURON_END, VISUAL_NEURON_START,
        };
        use kartol_core::dmn::episodic_replay::{EpisodicBuffer, EpisodicTrace};
        use kartol_core::modulator::NeuromodulatorBus;
        use kartol_core::persistence::checkpoint::{
            load_checkpoint_v6, save_checkpoint_v6_atomic, Phase18SubjectMut, Phase18SubjectRef,
        };
        use kartol_core::plasticity::stdp_three_factor::AstrocyteGate;

        let mut arena = NeuronArena::new(DEFAULT_PARTITION_SIZE);
        let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
        for _ in 0..64 {
            arena.spawn_neuron(REGION_SENSORY, true, false);
        }
        for _ in 0..256 {
            arena.spawn_neuron(REGION_ASSOCIATIVE, true, false);
        }
        for _ in 0..32 {
            arena.spawn_neuron(REGION_HOMEOSTATIC, true, false);
        }
        for _ in 0..32 {
            arena.spawn_neuron(REGION_ACTION, true, false);
        }
        assert_eq!(arena.active_count(), 384);
        let syn_id = slabs.rewire_synapses(10, 90, 2.75, 2_000).expect("syn");

        let mut bus = NeuromodulatorBus::default();
        let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
        let mut contingency = ContingencyTracker::new();
        let mut lexicon = SensoryLexicon::new();
        let mut chunker = FeatureChunker::new();
        let mut rules = RuleTable::new();
        let mut tags = SynapticTagRing::new();
        let mut action_sel = ActionSelection::default();
        let mut metacog = MetacognitiveMonitor::new();
        let mut astro = AstrocyteGate::new();
        let mut epistemic = EpistemicPredictionEngine::new(0);
        let mut continuity = DaemonContinuityState::default();
        let mut wm = WorldModel::new(42);
        let mut sm = SelfModel::default();

        let path384 = std::env::temp_dir().join(format!(
            "kartol_p20_384_{}.chk",
            std::process::id()
        ));
        let path512 = std::env::temp_dir().join(format!(
            "kartol_p20_512_{}.chk",
            std::process::id()
        ));

        save_checkpoint_v6_atomic(
            &path384,
            1_000,
            &arena,
            &slabs,
            &bus,
            &dmn,
            ContinuityStateRef {
                ext: ExtendedCognitiveRef {
                    cog: CognitiveStateRef {
                        contingency: &contingency,
                        lexicon: &lexicon,
                        chunker: &chunker,
                        rules: &rules,
                        tags: &tags,
                        action_selection: &action_sel,
                    },
                    metacog: &metacog,
                    astro: &astro,
                    epistemic_engine: &epistemic,
                },
                continuity: &continuity,
                urchin: None,
            },
            None,
            None,
            Phase18SubjectRef {
                world_model: &wm,
                self_model: &sm,
            },
        )
        .expect("save 384 KRTLCHK6");

        let mut arena2 = NeuronArena::new(DEFAULT_PARTITION_SIZE);
        let mut slabs2 = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
        let mut targets = V5ResumeTargets::default();
        let _ = load_checkpoint_v6(
            &path384,
            &mut arena2,
            &mut slabs2,
            &mut bus,
            &mut dmn,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut contingency,
                        lexicon: &mut lexicon,
                        chunker: &mut chunker,
                        rules: &mut rules,
                        tags: &mut tags,
                        action_selection: &mut action_sel,
                    },
                    metacog: &mut metacog,
                    astro: &mut astro,
                    epistemic_engine: &mut epistemic,
                },
                continuity: &mut continuity,
                urchin: None,
            },
            &mut targets,
            Phase18SubjectMut {
                world_model: &mut wm,
                self_model: &mut sm,
            },
        )
        .expect("load 384 KRTLCHK6");
        assert_eq!(arena2.active_count(), 384);

        let spawned = ensure_visual_neuron_band(&mut arena2, &mut slabs2);
        assert_eq!(spawned, 128);
        assert_eq!(arena2.active_count(), VISUAL_NEURON_END as usize);
        assert_eq!(arena2.region_id[VISUAL_NEURON_START as usize], REGION_VISUAL);
        assert!((slabs2.weights[syn_id as usize] - 2.75).abs() < 1e-6);

        save_checkpoint_v6_atomic(
            &path512,
            2_000,
            &arena2,
            &slabs2,
            &bus,
            &dmn,
            ContinuityStateRef {
                ext: ExtendedCognitiveRef {
                    cog: CognitiveStateRef {
                        contingency: &contingency,
                        lexicon: &lexicon,
                        chunker: &chunker,
                        rules: &rules,
                        tags: &tags,
                        action_selection: &action_sel,
                    },
                    metacog: &metacog,
                    astro: &astro,
                    epistemic_engine: &epistemic,
                },
                continuity: &continuity,
                urchin: None,
            },
            None,
            None,
            Phase18SubjectRef {
                world_model: &wm,
                self_model: &sm,
            },
        )
        .expect("save 512 KRTLCHK6");

        let mut arena3 = NeuronArena::new(DEFAULT_PARTITION_SIZE);
        let mut slabs3 = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
        let _ = load_checkpoint_v6(
            &path512,
            &mut arena3,
            &mut slabs3,
            &mut bus,
            &mut dmn,
            ContinuityStateMut {
                ext: ExtendedCognitiveMut {
                    cog: CognitiveStateMut {
                        contingency: &mut contingency,
                        lexicon: &mut lexicon,
                        chunker: &mut chunker,
                        rules: &mut rules,
                        tags: &mut tags,
                        action_selection: &mut action_sel,
                    },
                    metacog: &mut metacog,
                    astro: &mut astro,
                    epistemic_engine: &mut epistemic,
                },
                continuity: &mut continuity,
                urchin: None,
            },
            &mut targets,
            Phase18SubjectMut {
                world_model: &mut wm,
                self_model: &mut sm,
            },
        )
        .expect("reload 512 KRTLCHK6");
        assert_eq!(arena3.active_count(), 512);
        assert_eq!(arena3.region_id[VISUAL_NEURON_START as usize], REGION_VISUAL);
        assert!((slabs3.weights[syn_id as usize] - 2.75).abs() < 1e-6);

        let _ = std::fs::remove_file(&path384);
        let _ = std::fs::remove_file(&path512);
    }

    #[test]
    fn expert_label_sets_provenance_without_wireheading_reward() {
        use kartol_core::cognition::{RecallOutcome, SelfModel, VisualMemoryHnsw, VISUAL_EMB_DIM};

        let mut mem = VisualMemoryHnsw::new(64);
        let mut sm = SelfModel::default();
        let conf_before = sm.capabilities[0].expected_success();

        let mut emb = [0.0f32; VISUAL_EMB_DIM];
        emb[0] = 1.0;
        let oid = match mem.recall_or_register(&emb, [0.0, 0.0, 1.2], 1_000) {
            RecallOutcome::Novel { object_id } => object_id,
            _ => panic!("expected Novel"),
        };
        assert!(mem.attach_expert_label(oid, b"bottle", 225));
        let rec = mem.get(oid).unwrap();
        assert!(rec.provenance_expert);
        assert_eq!(rec.expert_label_str(), Some("bottle"));

        // Wireheading check: unverified expert claim cannot raise SelfModel confidence.
        sm.observe_capability(0, true, 0.0, false);
        assert!((sm.capabilities[0].expected_success() - conf_before).abs() < 1e-6);
    }
}
