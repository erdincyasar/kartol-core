pub mod contingency;
pub mod epistemic_bridge;

pub use contingency::{
    ActionKind, ChannelStats, ContingencyProfile, ContingencyTracker, SensoryLexicon,
    SensorySymbol, CONTINGENCY_WINDOW_US, LEXICON_SLOTS, MAX_CHANNELS, N_ACTION_KINDS,
    SYMBOL_BYTES,
};
pub use epistemic_bridge::{
    format_epistemic_packet_json, FeatureChunk, FeatureChunker, RuleStatus, RuleTable,
    SynapticTag, SynapticTagRing, TransitionRule, MAX_FEATURES, MAX_PACKET_BYTES, MAX_RULES,
    STC_CAPACITY,
};
