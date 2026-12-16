//! P0 3-class event queue: `Control` and `Reward` events are processed
//! losslessly; only `Telemetry` is subject to selective coalescing inside a
//! 50 ms window. Time ordering uses a 4-ary Min-Heap over a fixed,
//! pre-allocated flat array (zero heap allocation during the simulation
//! loop).

use super::event_queue::EventClass::*;
use crate::arena::neuron_arena::NEURON_CAPACITY;

/// Telemetry coalescing window (50 ms, in microseconds).
pub const COALESCE_WINDOW_US: u64 = 50_000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EventClass {
    Control,
    Reward,
    Telemetry,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EventSource {
    External,
    Internal,
}

#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub t_us: u64,
    pub class: EventClass,
    pub source: EventSource,
    pub neuron: u32,
    pub drive: f32,
}

/// Fixed-capacity 4-ary Min-Heap event queue.
pub struct EventQueue {
    heap: Vec<Event>,
    len: usize,
    /// Per-neuron last accepted telemetry time (coalescing bookkeeping).
    last_tel_us: Vec<u64>,
}

impl EventQueue {
    pub fn new(capacity: usize) -> Self {
        EventQueue {
            heap: vec![
                Event {
                    t_us: 0,
                    class: EventClass::Control,
                    source: EventSource::External,
                    neuron: 0,
                    drive: 0.0,
                };
                capacity
            ],
            len: 0,
            last_tel_us: vec![0; NEURON_CAPACITY],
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
    pub fn capacity(&self) -> usize {
        self.heap.len()
    }

    /// Push an event. Control/Reward are always accepted (lossless).
    /// Telemetry within [`COALESCE_WINDOW_US`] of the previously accepted
    /// telemetry for the same neuron is coalesced (dropped). Returns false
    /// when the event was coalesced or the heap is full.
    pub fn push(&mut self, ev: Event) -> bool {
        if ev.class == Telemetry {
            let slot = self.last_tel_us[ev.neuron as usize] as usize;
            let last = self.last_tel_us[ev.neuron as usize];
            if last != 0 && ev.t_us.saturating_sub(last) < COALESCE_WINDOW_US {
                return false; // coalesced into the earlier telemetry event
            }
            self.last_tel_us[ev.neuron as usize] = ev.t_us;
            let _ = slot;
        }
        if self.len == self.heap.len() {
            return false;
        }
        self.heap[self.len] = ev;
        self.sift_up(self.len);
        self.len += 1;
        true
    }

    /// Pop the earliest event (4-ary Min-Heap).
    pub fn pop(&mut self) -> Option<Event> {
        if self.len == 0 {
            return None;
        }
        self.len -= 1;
        let top = self.heap[0];
        self.heap[0] = self.heap[self.len];
        if self.len > 0 {
            self.sift_down(0);
        }
        Some(top)
    }

    #[inline]
    pub fn peek(&self) -> Option<Event> {
        (self.len > 0).then_some(self.heap[0])
    }

    // ---- 4-ary min-heap internals ----

    #[inline]
    fn sift_up(&mut self, mut i: usize) {
        while i > 0 {
            let parent = (i - 1) >> 2;
            if self.heap[i].t_us < self.heap[parent].t_us {
                self.heap.swap(i, parent);
                i = parent;
            } else {
                break;
            }
        }
    }

    fn sift_down(&mut self, mut i: usize) {
        loop {
            let mut smallest = i;
            for c in (4 * i + 1)..=(4 * i + 4) {
                if c < self.len && self.heap[c].t_us < self.heap[smallest].t_us {
                    smallest = c;
                }
            }
            if smallest == i {
                break;
            }
            self.heap.swap(i, smallest);
            i = smallest;
        }
    }
}