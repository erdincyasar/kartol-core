//! Runtime: 3-class event queue (P0) and the GPU worker isolation boundary.
//! Phase 1A has NO GPU/CUDA dependency: [`GpuWorkerController`] is only the
//! trait contract for future child-process GPU workers.

pub mod developmental_sim;
pub mod event_queue;

pub use event_queue::{COALESCE_WINDOW_US, Event, EventClass, EventQueue, EventSource};
pub use developmental_sim::{
    load_recorded_utterances_from_jsonl, run_developmental_sim, SimConfig, SimReport,
    SimScenario, SOCIAL_CHANNEL,
};

/// A unit of work handed to an isolated GPU worker child-process.
#[derive(Clone, Copy, Debug)]
pub struct GpuJob {
    /// Worker-defined job kind.
    pub kind: u32,
    /// Opaque payload handle (shared-memory slot in the child process).
    pub payload_ptr: usize,
    pub len: usize,
}

/// Worker lifecycle status.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GpuStatus {
    Idle,
    Running,
    Done,
    Failed,
}

/// Child-process GPU worker isolation contract (Phase 1A: trait only, no
/// GPU/CUDA implementation).
pub trait GpuWorkerController {
    /// Submit a job to the isolated worker.
    fn submit(&mut self, job: GpuJob) -> Result<(), ()>;
    /// Non-blocking poll; returns the latest status transition.
    fn poll(&mut self) -> Option<GpuStatus>;
    /// Graceful shutdown of the child process.
    fn shutdown(&mut self);
}