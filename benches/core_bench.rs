//! KARTOL-CC v2.4 Faz 1A — Criterion benchmarks.
//!
//! 1. Tek nöron ED-ALIF + Tsodyks-Markram STD güncelleme süresi (ns).
//! 2. Önbellek bölümleme (cache-aware partitioning) taraması:
//!    256, 512, 1024 ve 2048 nöron/bölüm boyutlarında 10.000 olay işleme.
//! 3. Faz 18 Taban Çizgi (18-1A): 384 nöron + 2048 sinaps ile tek 10 ms
//!    tick iş yükü (sıfır heap sıcak döngü, aktif sinaps yürüyüşü).

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use kartol_core::arena::neuron_arena::{NeuronArena, REGION_ASSOCIATIVE, REGION_SENSORY};
use kartol_core::arena::synapse_slab::{
    SynapseSlabAllocator, DEFAULT_SYNAPSE_CAPACITY, DEFAULT_TAU_E_MS, SYNAPSE_NONE,
};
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

fn bench_snn_tick_active_synapses(c: &mut Criterion) {
    // Phase 18 Step 1A baseline: 384 nöron + 2048 sinaps üzerinden tek bir
    // 10 ms tick iş yükü. Tüm yapılar (arena, slabs, kuyruk, aktif bayrakları)
    // döngü DIŞINDA bir kez tahsis edilir — sıcak döngüde sıfır heap.
    const N_SENSORY: u32 = 64;
    const N_NEURONS: u32 = 384;
    const N_SYNAPSES: usize = 2048;
    const MAX_FAN_OUT: u32 = 64;

    let mut rng = StdRng::seed_from_u64(2026);
    let mut arena = NeuronArena::new(64);
    let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
    for _ in 0..N_SENSORY {
        arena.spawn_neuron(REGION_SENSORY, true, false).unwrap();
    }
    for _ in 0..(N_NEURONS - N_SENSORY) {
        arena.spawn_neuron(REGION_ASSOCIATIVE, true, false).unwrap();
    }
    let mut added = 0usize;
    while added < N_SYNAPSES {
        let from = rng.gen_range(0..N_NEURONS);
        let to = rng.gen_range(0..N_NEURONS);
        if from == to {
            continue;
        }
        if slabs
            .add_synapse(from, to, rng.gen_range(0.05f32..0.5), rng.gen_range(200u32..2_000))
            .is_some()
        {
            added += 1;
        }
    }

    let alif = EventDrivenAlif::default();
    let mut queue = EventQueue::new(8192);
    let mut active_flags = vec![false; DEFAULT_SYNAPSE_CAPACITY];
    let mut tick = 0u64;
    let mut t_us = 0u64;

    c.bench_function("snn_tick_active_synapses_384n_2048s", |b| {
        b.iter(|| {
            tick += 1;
            // Dönen duyusal enjeksiyon (sıcak döngüde allocation yok).
            let inj = (tick % N_SENSORY as u64) as u32;
            let _ = alif.on_event(&mut arena, inj, t_us, 12.0);

            // Kuyruğu sür ve ateşleyen nöronların çıkış komşuluk listesini yürü.
            let mut work = 0u64;
            while let Some(ev) = queue.pop() {
                if let Some(release) = alif.on_event(&mut arena, ev.neuron, ev.t_us, ev.drive) {
                    work += 1;
                    let sign = if arena.is_inhibitory(ev.neuron) { -0.60 } else { 1.0 };
                    let mut s_cur = slabs.first_out[ev.neuron as usize];
                    let mut fan = 0u32;
                    while s_cur != SYNAPSE_NONE && fan < MAX_FAN_OUT {
                        let s = s_cur as usize;
                        s_cur = slabs.next_out[s];
                        fan += 1;
                        active_flags[s] = true;
                        let _ = queue.push(Event {
                            t_us: ev.t_us + slabs.delays_us[s] as u64,
                            class: EventClass::Control,
                            source: EventSource::Internal,
                            neuron: slabs.targets[s],
                            drive: sign * release * slabs.weights[s] * 10.0,
                        });
                    }
                }
            }
            t_us += 10_000;
            black_box(work);
        })
    });
}

fn bench_lazy_eligibility_1m_slab(c: &mut Criterion) {
    // Phase 18 Step 3A: 1M kapasiteli slab üzerinde 100 Hz tick. Sıcak
    // döngü yalnız aktif sinaps zincirlerini (first_out/next_out) yürür ve
    // O(1) tembel eligibility güncellemesi yapar — 1M slotun tam taraması
    // YOK. İlgili birim test (one_million_synapse_slab_tick_p99_under_10ms)
    // p99 <= 10 ms sınırını doğrular.
    const N_SOURCES: u32 = 128;
    const FAN_OUT: u32 = 8;

    let mut arena = NeuronArena::new(64);
    let mut slabs = SynapseSlabAllocator::new(DEFAULT_SYNAPSE_CAPACITY);
    for _ in 0..N_SOURCES {
        arena.spawn_neuron(REGION_SENSORY, true, false).unwrap();
    }
    for s in 0..N_SOURCES {
        for k in 0..FAN_OUT {
            let to = N_SOURCES + k;
            assert!(slabs
                .add_synapse(s, to, 0.1 + 0.01 * k as f32, 500)
                .is_some());
        }
    }

    let mut t_us = 0u64;
    let mut acc = 0f32;
    c.bench_function("lazy_eligibility_1m_slab_100hz_tick", |b| {
        b.iter(|| {
            t_us = t_us.wrapping_add(10_000); // 100 Hz sanal saat
            let mut work = 0u64;
            for src in 0..N_SOURCES {
                let mut s_cur = slabs.first_out[src as usize];
                while s_cur != SYNAPSE_NONE {
                    let s = s_cur as usize;
                    s_cur = slabs.next_out[s];
                    // O(1) tembel üstel çözülme + ödünme dokunuşu.
                    acc += slabs.touch_eligibility(s, t_us, 0.001, DEFAULT_TAU_E_MS);
                    work += 1;
                }
            }
            black_box(acc + work as f32);
        })
    });
}

criterion_group!(
    benches,
    bench_single_neuron_ed_alif,
    bench_cache_aware_partitioning,
    bench_snn_tick_active_synapses,
    bench_lazy_eligibility_1m_slab
);
criterion_main!(benches);
