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
    /// Phase 16 Step 1A: observable drop counters, so Control/Reward and
    /// Telemetry rejections are never silent.
    pub dropped_control_reward: u64,
    pub dropped_telemetry: u64,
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
            dropped_control_reward: 0,
            dropped_telemetry: 0,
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

    /// Push an event.
    ///
    /// Phase 16 Step 1A: Telemetry is capped at 90% of heap capacity with
    /// 50 ms per-neuron coalescing; the final 10% headroom is reserved for
    /// Control/Reward. Any overflow (including a completely full queue)
    /// increments `dropped_control_reward` / `dropped_telemetry` and returns
    /// false — unconditional losslessness is NOT claimed. Events with an
    /// out-of-range neuron id are counted and rejected instead of panicking.
    pub fn push(&mut self, ev: Event) -> bool {
        if !self.valid_neuron(ev.neuron) {
            if ev.class == Telemetry {
                self.dropped_telemetry += 1;
            } else {
                self.dropped_control_reward += 1;
            }
            return false;
        }
        if ev.class == Telemetry {
            // Reserve the top 10% of heap capacity for Control/Reward.
            let tel_cap = ((self.heap.len() * 9) / 10).max(1);
            if self.len >= tel_cap {
                // Rejected BEFORE touching last_tel_us: a rejected event must
                // never coalesce away the next telemetry event.
                self.dropped_telemetry += 1;
                return false;
            }
            let idx = ev.neuron as usize;
            let last = self.last_tel_us[idx];
            if last != 0 && ev.t_us.saturating_sub(last) < COALESCE_WINDOW_US {
                return false; // coalesced into the earlier telemetry event
            }
            self.last_tel_us[idx] = ev.t_us;
        } else if self.len == self.heap.len() {
            // Heap entirely full, headroom included: observable drop.
            self.dropped_control_reward += 1;
            return false;
        }
        self.heap[self.len] = ev;
        self.sift_up(self.len);
        self.len += 1;
        true
    }

    /// Bounds check for `ev.neuron` against the coalescing bookkeeping array.
    #[inline]
    fn valid_neuron(&self, neuron: u32) -> bool {
        (neuron as usize) < self.last_tel_us.len()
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

#[cfg(test)]
mod tests {
    use super::{Event, EventClass, EventQueue, EventSource};

    fn ev(t_us: u64, class: EventClass, neuron: u32) -> Event {
        Event {
            t_us,
            class,
            source: EventSource::External,
            neuron,
            drive: 1.0,
        }
    }

    /// Phase 16 Step 1A: an out-of-range neuron id must be rejected and
    /// counted, never panic.
    #[test]
    fn invalid_neuron_id_does_not_panic_and_counts_drop() {
        let mut q = EventQueue::new(16);
        let bad = ev(1_000, EventClass::Telemetry, u32::MAX);
        assert!(!q.push(bad));
        assert_eq!(q.dropped_telemetry, 1);
        let bad_ctrl = ev(1_000, EventClass::Control, u32::MAX);
        assert!(!q.push(bad_ctrl));
        assert_eq!(q.dropped_control_reward, 1);
        // Valid events still work.
        assert!(q.push(ev(2_000, EventClass::Telemetry, 7)));
    }

    /// Phase 16 Step 1A: a Telemetry event rejected by the 90% cap must not
    /// poison the coalescing timestamp of its neuron.
    #[test]
    fn rejected_telemetry_does_not_poison_coalesce_timestamp() {
        // Capacity 20 -> tel_cap = 18.
        let mut q = EventQueue::new(20);
        // Accept one Telemetry on neuron 5 at t = 1_000 ...
        assert!(q.push(ev(1_000, EventClass::Telemetry, 5)));
        // ... then fill the heap completely with Control events.
        for i in 0..19u64 {
            assert!(q.push(ev(2_000 + i, EventClass::Control, 3)));
        }
        // Heap full: this Telemetry is rejected by the 90% cap ...
        assert!(!q.push(ev(60_000, EventClass::Telemetry, 5)));
        assert_eq!(q.dropped_telemetry, 1);
        // Pop below the cap so telemetry fits again ...
        for _ in 0..3 {
            let _ = q.pop();
        }
        // ... and confirm the rejected event never touched last_tel_us[5]:
        // t = 61_000 is outside the 50 ms window of the accepted t = 1_000
        // event, so it must be ACCEPTED (a poisoned timestamp of 60_000 would
        // falsely coalesce it).
        assert!(q.push(ev(61_000, EventClass::Telemetry, 5)));
        assert_eq!(q.dropped_telemetry, 1);
    }

    /// Phase 16 Step 1A: Control/Reward use the reserved 10% headroom past
    /// the telemetry cap, and a completely full queue counts observable drops.
    #[test]
    fn control_and_reward_use_reserved_headroom_and_track_full_overflow() {
        // Capacity 20 -> tel_cap = 18.
        let mut q = EventQueue::new(20);
        // Distinct neurons keep the coalescing window out of the picture.
        for i in 0..18u32 {
            assert!(q.push(ev(1_000 + u64::from(i), EventClass::Telemetry, 100 + i)));
        }
        // Telemetry is now capped ...
        assert!(!q.push(ev(200_000, EventClass::Telemetry, 2)));
        assert_eq!(q.dropped_telemetry, 1);
        // ... but Control and Reward still fit in the reserved headroom.
        assert!(q.push(ev(500, EventClass::Control, 4)));
        assert!(q.push(ev(600, EventClass::Reward, 4)));
        assert_eq!(q.len(), 20);
        // Queue entirely full: next Control is an observable drop.
        assert!(!q.push(ev(700, EventClass::Control, 4)));
        assert_eq!(q.dropped_control_reward, 1);
        // Popping restores headroom; the next Control is accepted again.
        let first = q.pop().unwrap();
        assert_eq!(first.t_us, 500);
        assert!(q.push(ev(800, EventClass::Control, 4)));
        assert_eq!(q.dropped_control_reward, 1);
    }
}