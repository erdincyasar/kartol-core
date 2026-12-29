//! KARTOL-CC v2.4 — Evolvable Artificial Cognitive Core (Phase 1A).
//!
//! Pure-Rust CPU/AVX2 neural engine. No GPU/CUDA dependency in Phase 1A;
//! the [`runtime::GpuWorkerController`] trait defines the child-process
//! isolation boundary for future GPU workers.
//!
//! Zero heap allocation during the simulation loop: all neuron and synapse
//! pools are pre-allocated at construction time.

pub mod arena;
pub mod neuron;
pub mod gate;
pub mod pacemaker;
pub mod plasticity;
pub mod modulator;
pub mod governor;
pub mod dmn;
pub mod action;
pub mod runtime;
pub mod sensory;
pub mod persistence;
pub mod regime;
pub mod cognition;
pub mod bridge;
pub mod ipc;

pub use arena::neuron_arena::NeuronArena;
pub use arena::synapse_slab::SynapseSlabAllocator;
pub use neuron::ed_alif::EventDrivenAlif;
pub use gate::dentate_gate::DentateGate;
pub use pacemaker::endogenous::EndogenousPacemaker;
pub use plasticity::stdp_three_factor::{
    apply_multiplicative_scaling, AstrocyteGate, mean_alive_metaplasticity, ThreeFactorStdp,
};
pub use modulator::bus::NeuromodulatorBus;
pub use governor::HardwareGovernor;
pub use dmn::episodic_replay::{
    consolidate_replay_into_rules, EpisodicBuffer, EpisodicTrace, MAX_REPLAY_PER_WINDOW,
    REPLAY_MIN_DOPAMINE, REPLAY_MIN_QUIET_WINDOWS, REPLAY_MIN_SOURCE_CONF_Q8,
};
pub use action::basal_ganglia::{ActionSelection, ActionCore};
pub use runtime::event_queue::{Event, EventClass, EventQueue, EventSource};
pub use runtime::{
    load_recorded_utterances_from_jsonl, run_developmental_sim, SimConfig, SimReport,
    SimScenario,
};
pub use runtime::GpuWorkerController;
pub use sensory::{
    decode_packet, encode_attention_request, encode_dorsal, encode_expert_label, encode_foveal,
    encode_health, AttentionRequestKind, AttentionRequestPayload, DesktopEvent, DesktopEventKind,
    DesktopSensoryHandle, DorsalObservationPayload, EventCoalescer, ExpertLabelPayload,
    FovealEmbeddingPayload, GpuMetrics, HealthTelemetryPayload, InotifyTransducer, KobsError,
    KobsHeader, KobsMsgType, KobsPacket, NvmlObserver, PollStats, ProcObserver, SystemMetrics,
    VisionPollBatch, VisionTransducer, VisionTransducerStats, KOBS_MAX_PACKET_BYTES,
};
pub use persistence::{
    load_checkpoint, load_checkpoint_v2, load_visual_checkpoint, save_checkpoint_atomic,
    save_checkpoint_v2_atomic, save_visual_checkpoint_atomic, CheckpointError, CheckpointHeader,
    CheckpointState, CognitiveStateMut, CognitiveStateRef, VisualCheckpointError, KVIS_MAGIC,
    KVIS_VERSION,
};
pub use regime::{RegimeError, RegimeManager, RegimeState};
pub use cognition::{
    format_epistemic_packet_json, ActionKind, AgentCapabilityModel, ContingencyProfile, ContingencyTracker, EpistemicPredictionEngine,
    EpistemicSignal, EfeEvaluation, evaluate_expected_free_energy, FeatureChunk,
    FeatureChunker, GlobalWorkspaceV2, InternalStateSummary, PopulationEncoder, Sdr2048, SpikingGlobalWorkspace,
    DEFAULT_SDR_ACTIVE_BITS, SDR_BITS, TOP_K_SPIKES,
    RuleProvenance, RuleStatus, RuleTable, SensoryLexicon, SynapticTag, SynapticTagRing,
    TransitionRule, WorkspaceBroadcast, WorkspaceChannel, WorkspaceFocus, WorkspaceItem,
    WorkspaceSource, GW_CAPACITY, GW_FEATURES,
    CalibrationState, MetacognitiveMonitor, CALIBRATION_BINS,
    SemanticProjector, EMBEDDING_DIM,
    HnswInt8Index, HnswSearchHit, HnswWorkerHandle, QuantizedVec1024, rrf_fuse,
    HNSW_DIM, HNSW_EF_SEARCH, RERANK_TOP_K, RRF_K,
    SequencePrediction, SequencePredictionOrgan, URCHIN_NEURONS,
    WorldModel, WorldModelError, WM_ACTION_DIM, WM_EVENT_DIM, WM_LATENT_DIM,
    CapabilityState, GoalState, ResourceState, SelfModel, UncertaintyState, CAPABILITY_SLOTS,
    GOAL_SLOTS,
    ActionUtilityInputs, ExtendedAction, IntrinsicMotivation, N_CORE_EVIDENCE, N_EXTENDED_ACTIONS,
    CalibrationTable, ModelLoadError, RewardCriticHead, load_calibration_bins_bin,
    load_critic_weights_bin, load_student_weights_bin,
    ensure_visual_neuron_band, VisualEventEncoder, ATTENTION_SUSTAIN_FRAMES, VISUAL_NEURON_COUNT,
    VISUAL_NEURON_END, VISUAL_NEURON_START,
    VisualLatentError, VisualLatentPredictor, VISUAL_ACTION_DIM, VISUAL_EMB_DIM, VISUAL_LATENT_DIM,
    QuantizedVec384, RecallOutcome, VisualMemoryHnsw, VisualMemoryRecord,
    DEFAULT_NEW_VIEW_THRESHOLD, DEFAULT_RECALL_THRESHOLD, MAX_VIEW_PROTOTYPES,
};
pub use bridge::{
    ContactIntent, HostToolBroker, LlmConfig, LlmOrgan, LlmOutcome, LlmRequest, LlmResponse,
    LlmVerdict, LlmWorkerHandle, PolicyConfig, ToolPolicy, VerdictKind,
};
pub use ipc::{default_socket_path, RoomInbound, RoomServer, SOCIAL_CHANNEL};