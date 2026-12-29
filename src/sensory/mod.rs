pub mod desktop_sensory;
pub mod inotify_transducer;
pub mod nvml_observer;
pub mod proc_observer;
pub mod vision_protocol;
pub mod vision_transducer;

pub use desktop_sensory::{DesktopEvent, DesktopEventKind, DesktopSensoryHandle, EventCoalescer};
pub use inotify_transducer::{InotifyTransducer, PollStats};
pub use nvml_observer::{GpuMetrics, NvmlObserver};
pub use proc_observer::{ProcObserver, SystemMetrics};
pub use vision_protocol::{
    decode_packet, encode_attention_request, encode_dorsal, encode_expert_label, encode_foveal,
    encode_health, AttentionRequestKind, AttentionRequestPayload, DorsalObservationPayload,
    ExpertLabelPayload, FovealEmbeddingPayload, HealthTelemetryPayload, KobsError, KobsHeader,
    KobsMsgType, KobsPacket, KOBS_FLAG_CAMERA_MOVING, KOBS_FLAG_HAS_IMU, KOBS_FLAG_HAS_TOF,
    KOBS_FLAG_LOW_LIGHT, KOBS_FLAG_STANDALONE_MODE, KOBS_HEADER_BYTES, KOBS_MAGIC,
    KOBS_MAX_PACKET_BYTES, KOBS_VERSION,
};
pub use vision_transducer::{VisionPollBatch, VisionTransducer, VisionTransducerStats};
