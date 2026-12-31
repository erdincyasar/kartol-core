pub mod active_inference;
pub mod contingency;
pub mod epistemic_bridge;
pub mod epistemic_prediction;
pub mod global_workspace;
pub mod metacognitive;
pub mod model_loader;
pub mod population_encoder;
pub mod sequence_organ;
pub mod self_model;
pub mod semantic_projector;

pub use active_inference::{evaluate_expected_free_energy, EfeEvaluation};
pub use contingency::{
    ActionKind, ChannelStats, ContingencyProfile, ContingencyTracker, SensoryLexicon,
    SensorySymbol, CONTINGENCY_WINDOW_US, LEXICON_SLOTS, MAX_CHANNELS, N_ACTION_KINDS,
    SYMBOL_BYTES,
};
pub use epistemic_bridge::{
    format_epistemic_packet_json, FeatureChunk, FeatureChunker, RuleProvenance, RuleStatus,
    RuleTable, SynapticTag, SynapticTagRing, TransitionRule, MAX_FEATURES, MAX_PACKET_BYTES,
    MAX_RULES, STC_CAPACITY,
};
pub use epistemic_prediction::{
    EpistemicPredictionEngine, EpistemicSignal, DRIVE_MAX, EXPECTATION_VIOLATION_PENALTY,
    MAX_PENDING_EXPECTATIONS,
};
pub use global_workspace::{
    AgentCapabilityModel, GlobalWorkspaceV2, InternalStateSummary, SpikingGlobalWorkspace,
    WorkspaceBroadcast, WorkspaceChannel, WorkspaceFocus, WorkspaceItem, WorkspaceSource,
    GW_CAPACITY, GW_FEATURES, CausalImpactTracker,
};
pub use metacognitive::{CalibrationState, MetacognitiveMonitor, CALIBRATION_BINS};
pub use model_loader::{
    load_calibration_bins_bin, load_critic_weights_bin, load_student_weights_bin, CalibrationTable,
    ModelLoadError, RewardCriticHead,
};
pub use population_encoder::{
    PopulationEncoder, Sdr2048, DEFAULT_SDR_ACTIVE_BITS, SDR_BITS, TOP_K_SPIKES,
};
pub use sequence_organ::{SequencePrediction, SequencePredictionOrgan, URCHIN_NEURONS};
pub use semantic_projector::{SemanticProjector, EMBEDDING_DIM};
pub mod hnsw_int8;
pub use hnsw_int8::{
    HnswInt8Index, HnswSearchHit, HnswWorkerHandle, QuantizedVec1024, rrf_fuse, HNSW_DIM,
    HNSW_EF_SEARCH, RERANK_TOP_K, RRF_K,
};
pub mod world_model;
pub use world_model::{WorldModel, WorldModelError, WM_ACTION_DIM, WM_EVENT_DIM, WM_LATENT_DIM};
pub use self_model::{
    CapabilityState, GoalState, ResourceState, SelfModel, UncertaintyState, CAPABILITY_SLOTS,
    GOAL_SLOTS,
};
pub mod intrinsic_motivation;
pub use intrinsic_motivation::{
    ActionUtilityInputs, ExtendedAction, IntrinsicMotivation, N_CORE_EVIDENCE,
    N_EXTENDED_ACTIONS,
};
pub mod visual_event_encoder;
pub use visual_event_encoder::{
    ensure_visual_neuron_band, VisualEventEncoder, ATTENTION_SUSTAIN_FRAMES, VISUAL_NEURON_COUNT,
    VISUAL_NEURON_END, VISUAL_NEURON_START,
};
pub mod visual_latent;
pub use visual_latent::{
    VisualLatentError, VisualLatentPredictor, VISUAL_ACTION_DIM, VISUAL_EMB_DIM, VISUAL_LATENT_DIM,
};
pub mod visual_memory;
pub use visual_memory::{
    QuantizedVec384, RecallOutcome, VisualMemoryHnsw, VisualMemoryRecord,
    DEFAULT_NEW_VIEW_THRESHOLD, DEFAULT_RECALL_THRESHOLD, MAX_VIEW_PROTOTYPES,
};
pub mod social_appraisal;
pub use social_appraisal::{
    SocialAppraisalEngine, SocialAppraisalOutcome, SocialEventClass, DEFAULT_SOCIAL_OMISSION_US,
    GW_SOCIAL_LEN, GW_SOCIAL_OFFSET,
};
pub mod social_participation;
pub use social_participation::{
    HumanFloorState, SocialAction, SocialFeedbackKind, SocialParticipationDecision,
    SocialParticipationInputs, SocialParticipationLayer, MAX_SOCIAL_PRIOR_DELTA, N_SOCIAL_ACTIONS,
    THETA_SPEAK_DEFAULT, THETA_SPEAK_MAX, THETA_SPEAK_MIN,
};
pub mod inner_thought;
pub use inner_thought::{
    ActiveBroadcastRing, ArchivedClaim, BroadcastGateDecision, BroadcastSlot, ClaimFingerprint,
    EventIdempotencyRing, ExpressedClaimArchive, InnerThoughtGuard, SidecarLoadStats,
    SidecarSaveStats, ThoughtRecord, ThoughtReservoir, ThoughtStatus, ThoughtUpsertResult,
    ACTIVE_BROADCAST_CAPACITY, CLAIM_VEC_DIM, DEFAULT_CLAIM_SIMILARITY_THRESHOLD,
    IDEMPOTENCY_RING_CAPACITY, INNER_THOUGHT_SIDECAR_MAGIC, INNER_THOUGHT_SIDECAR_VERSION,
    MAX_ARCHIVE_ENTRIES, MAX_ARCHIVE_PER_TOPIC, MAX_ARCHIVE_RECENCY_BAND,
    MEANINGFUL_CONFIDENCE_DELTA, THOUGHT_RESERVOIR_CAPACITY,
};
