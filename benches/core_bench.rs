//! KARTOL-CC v2.4 Faz 1A — Criterion benchmarks.
//!
//! 1. Tek nöron ED-ALIF + Tsodyks-Markram STD güncelleme süresi (ns).
//! 2. Önbellek bölümleme (cache-aware partitioning) taraması:
//!    256, 512, 1024 ve 2048 nöron/bölüm boyutlarında 10.000 olay işleme.

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use kartol_core::arena::neuron_arena::{NeuronArena, REGION_ASSOCIATIVE};
use kartol_core::neuron::ed_alif::EventDrivenAlif;
use kartol_core::runtime::event_queue::{Event, EventClass, EventQueue, EventSource};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

fn bench_single_neuron_ed_alif(c: &mut Criterion) {
    let mut arena = NeuronArena::new(512);
    let alif = EventDrivenAlif::default();
    let id = arena.spawn_neuron(REGION_ASSOCIATIVE, true, false).unwrap();
    let mut t_us = 0u64;

    c.bench_function("ed_alif_std_single_neuron", |b| {
        b.iter(|| {
            t_us = t_us.wrapping_add(5_000);
            black_box(alif.on_event(&mut arena, black_box(id), black_box(t_us), black_box(1.2)));
        })
    });
}

fn bench_cache_aware_partitioning(c: &mut Criterion) {
    const N_NEURONS: usize = 8_192;
    const N_EVENTS: usize = 10_000;

    let mut rng = StdRng::seed_from_u64(2026);
    let events: Vec<Event> = (0..N_EVENTS)
        .map(|i| Event {
            t_us: (i as u64) * 100 + rng.gen_range(0..50),
            class: EventClass::Control,
            source: EventSource::Internal,
            neuron: rng.gen_range(0..N_NEURONS as u32),
            drive: 1.5,
        })
        .collect();

    let alif = EventDrivenAlif::default();
    let mut group = c.benchmark_group("cache_aware_partition_10k_events");

    for &part_size in &[256usize, 512, 1024, 2048] {
        let mut arena = NeuronArena::new(part_size);
        for _ in 0..N_NEURONS {
            arena.spawn_neuron(REGION_ASSOCIATIVE, true, false);
        }
        let mut queue = EventQueue::new(N_EVENTS + 64);

        group.bench_with_input(
            BenchmarkId::from_parameter(part_size),
            &part_size,
            |b, _| {
                b.iter(|| {
                    // 10.000 olayı 4-ary Min-Heap kuyruğuna al ve işle (sıfır heap).
                    for &ev in &events {
                        queue.push(ev);
                    }
                    let mut spikes = 0u64;
                    while let Some(ev) = queue.pop() {
                        if alif
                            .on_event(&mut arena, ev.neuron, ev.t_us, ev.drive)
                            .is_some()
                        {
                            spikes += 1;
                        }
                    }
                    // Bölüm sıralı önbellek dostu aktif tarama.
                    let mut active_seen = 0u64;
                    arena.for_each_active(&mut |id| {
                        active_seen += arena.spike_count[id as usize];
                    });
                    black_box(spikes + active_seen);
                })
            },
        );
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_single_neuron_ed_alif,
    bench_cache_aware_partitioning
);
criterion_main!(benches);
