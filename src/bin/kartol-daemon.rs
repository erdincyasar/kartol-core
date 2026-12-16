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
use std::time::Instant;

use kartol_core::action::{ActionCore, ActionSelection};
use kartol_core::arena::neuron_arena::{
    NeuronArena, REGION_ACTION, REGION_ASSOCIATIVE, REGION_HOMEOSTATIC, REGION_SENSORY,
};
use kartol_core::arena::synapse_slab::SynapseSlabAllocator;
use kartol_core::dmn::episodic_replay::{
    run_dmn_replay_step, AssocLink, EpisodicBuffer, EpisodicTrace, MAX_LINKS,
};
use kartol_core::gate::dentate_gate::DentateGate;
use kartol_core::governor::HardwareGovernor;
use kartol_core::modulator::NeuromodulatorBus;
use kartol_core::neuron::ed_alif::EventDrivenAlif;
use kartol_core::pacemaker::endogenous::{EndogenousPacemaker, SEED_COUNT};
use kartol_core::persistence::{load_checkpoint, save_checkpoint_atomic, CheckpointState};
use kartol_core::plasticity::stdp_three_factor::{apply_multiplicative_scaling, ThreeFactorStdp};
use kartol_core::runtime::event_queue::{Event, EventClass, EventQueue, EventSource};
use kartol_core::sensory::{GpuMetrics, InotifyTransducer, NvmlObserver, ProcObserver};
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
            _ => {}
        }
    }
    if cfg.watch_paths.is_empty() {
        cfg.watch_paths.push(PathBuf::from("."));
    }
    cfg
}

fn main() -> io::Result<()> {
    install_signal_handlers();
    let cfg = parse_args();

    // Output sink: optional file or stdout (wrapped in BufWriter).
    let mut out: BufWriter<Box<dyn Write>> = match &cfg.log_path {
        Some(path) => BufWriter::new(Box::new(File::create(path)?)),
        None => BufWriter::new(Box::new(io::stdout())),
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
    let mut slabs = SynapseSlabAllocator::new(2048);
    let mut alif = EventDrivenAlif::default();
    alif.tau_theta_ms = 2_000.0; // steady adaptation for continuous operation
    let mut gate = DentateGate::default();
    let mut pm = EndogenousPacemaker::new(2026);
    let stdp = ThreeFactorStdp::default();
    let mut bus = NeuromodulatorBus::default();
    let mut governor = HardwareGovernor::default();
    let mut dmn = EpisodicBuffer::new(EpisodicTrace::new(0, 0.0));
    let mut action_sel = ActionSelection::default();
    let mut queue = EventQueue::new(4096);

    let total_neurons: u32 = 384;
    let mut t_offset_us = 0u64;
    let mut resumed = false;

    if cfg.resume {
        if let Some(ref chk_path) = cfg.checkpoint_path {
            if chk_path.exists() {
                match load_checkpoint(chk_path, &mut arena, &mut slabs, &mut bus, &mut dmn) {
                    Ok(saved_t_us) => {
                        t_offset_us = saved_t_us;
                        pm.advance(t_offset_us);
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
    }

    // Pre-allocated DMN replay scratch buffers (zero heap in loop).
    let mut dmn_links = [AssocLink::default(); MAX_LINKS];
    let mut dmn_hypo = [0.0f32; 512];

    let start = Instant::now();
    let duration_us = cfg.duration_secs.map(|s| s.saturating_mul(1_000_000));
    let report_us = cfg.report_ms.saturating_mul(1_000);
    let proc_period_us = 1_000_000u64;
    let checkpoint_period_us = cfg.checkpoint_secs.saturating_mul(1_000_000);

    let mut next_proc_us = t_offset_us + proc_period_us;
    let mut next_report_us = t_offset_us + report_us;
    let mut next_checkpoint_us = t_offset_us + checkpoint_period_us;
    let mut last_report_us = t_offset_us;

    let mut window_spikes = 0u64;
    let mut raw_inotify_acc = 0usize;
    let mut last_report_inotify = 0usize;
    let mut quiet_windows = 0u32;
    let mut coalesced_acc = 0usize;
    let mut overflows_acc = 0usize;
    let mut llm_summon_requests = 0u64;
    let mut last_action = ActionCore::N_OBSERVE;
    let mut throttle = 1.0f32;
    let mut tick_count = 0u64;
    let mut burst_evidence = 0.0f32;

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

        // 2) Drain inotify events into EventQueue as Telemetry (50 ms coalescing).
        let pstats = transducer.poll_into_queue(&mut queue, now_us.max(1), 0..64);
        raw_inotify_acc += pstats.raw_events;
        coalesced_acc += pstats.coalesced;
        overflows_acc += pstats.kernel_overflows;
        if pstats.enqueued > 0 {
            burst_evidence = (burst_evidence + pstats.enqueued as f32 * 0.06).min(1.8);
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
                window_spikes += 1;
                bus.hawkes_event(ev.t_us);
                let z = bus.surprise_zscore(drive);
                if bus.prefilter(z, 1.2) || ev.source == EventSource::External {
                    bus.dopamine = (bus.dopamine + 0.08).min(1.0);
                }
                // Propagate spike through outgoing synapses (capped to prevent runaway).
                let mut fan = 0usize;
                for s in 0..slabs.capacity {
                    if slabs.alive[s] && slabs.sources[s] == ev.neuron {
                        let post_drive = release * slabs.weights[s] * 10.0;
                        let _ = queue.push(Event {
                            t_us: ev.t_us + slabs.delays_us[s] as u64,
                            class: EventClass::Control,
                            source: EventSource::Internal,
                            neuron: slabs.targets[s],
                            drive: post_drive,
                        });
                        if bus.dopamine > 0.15 {
                            stdp.apply(&mut slabs, s as u32, 20.0, bus.dopamine, bus.noradrenaline, 2.0);
                        }
                        fan += 1;
                        if fan >= 4 {
                            break;
                        }
                    }
                }
                // Record sparse episodic trace for DMN.
                if window_spikes % 16 == 0 {
                    let mut tr = EpisodicTrace::new(ev.t_us, bus.dopamine);
                    tr.push_node(ev.neuron);
                    tr.push_node((ev.neuron + 1) % total_neurons);
                    tr.push_node((ev.neuron + 2) % total_neurons);
                    dmn.push(tr);
                }
            }
        }

        // Periodic cognitive cycle: STDP, DMN replay, D1/D2 action competition.
        if tick_count % 8 == 0 {
            bus.tick(20.0, 2_000.0);
            let syn_idx = (tick_count as usize) % slabs.capacity;
            if slabs.alive[syn_idx] {
                stdp.apply(&mut slabs, syn_idx as u32, 20.0, bus.dopamine, bus.noradrenaline, 1.0);
            }
            let _n_links = run_dmn_replay_step(&dmn, &mut dmn_links, &mut dmn_hypo);

            let evidence = [
                0.55,
                burst_evidence,
                if bus.dopamine < 0.2 { 0.4 } else { 0.1 },
                0.05,
            ];
            burst_evidence *= 0.88;
            last_action = action_sel.select(evidence, bus.dopamine);
            match last_action {
                ActionCore::N_CONSOLIDATE => {
                    let _ = apply_multiplicative_scaling(&arena, &mut slabs, 16.0);
                }
                ActionCore::N_SUMMON_LLM => {
                    llm_summon_requests += 1;
                }
                _ => {}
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

            let dt_s = (now_us.saturating_sub(last_report_us) as f32 / 1_000_000.0).max(1e-3);
            let active = arena.active_count().max(1);
            let firing_hz = window_spikes as f32 / (active as f32 * dt_s);
            let _ = gate.update(firing_hz);

            let mut w_sum = 0.0f32;
            let mut w_cnt = 0usize;
            for s in 0..slabs.capacity {
                if slabs.alive[s] {
                    w_sum += slabs.weights[s];
                    w_cnt += 1;
                }
            }
            let mean_weight = if w_cnt > 0 { w_sum / w_cnt as f32 } else { 0.0 };

            let _ = write!(
                out,
                "{{\"t_ms\":{},\"governor_state\":\"{:?}\",\"throttle\":{:.2},\"cpu\":{:.3},\"ram\":{:.3},\"firing_hz\":{:.2},\"raw_inotify\":{},\"coalesced\":{},\"overflows\":{},\"action\":\"{:?}\",\"llm_summon_requests\":{},\"active_neurons\":{},\"mean_weight\":{:.3},\"gpu_free_mb\":",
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
                mean_weight
            );
            match gpu_metrics {
                Some(g) => {
                    let _ = writeln!(out, "{},\"gpu_temp_c\":{}}}", g.free_bytes / (1024 * 1024), g.temp_c);
                }
                None => {
                    let _ = writeln!(out, "null,\"gpu_temp_c\":null}}");
                }
            }
            let _ = out.flush();

            window_spikes = 0;
            last_report_us = now_us;
            next_report_us = now_us + report_us;
        }

        // 7) Periodic atomic checkpoint (cold path, outside hot micro-ticks).
        if let Some(ref chk_path) = cfg.checkpoint_path {
            if now_us >= next_checkpoint_us {
                let state = CheckpointState {
                    t_us: now_us,
                    arena: &arena,
                    slabs: &slabs,
                    bus: &bus,
                    dmn: &dmn,
                };
                if let Err(e) = save_checkpoint_atomic(chk_path, &state) {
                    eprintln!("warn: periodic checkpoint save failed: {}", e);
                }
                next_checkpoint_us = now_us + checkpoint_period_us;
            }
        }
    }

    // Final atomic checkpoint on graceful shutdown (SIGINT/SIGTERM or duration).
    if let Some(ref chk_path) = cfg.checkpoint_path {
        let final_t_us = t_offset_us + start.elapsed().as_micros() as u64;
        let state = CheckpointState {
            t_us: final_t_us,
            arena: &arena,
            slabs: &slabs,
            bus: &bus,
            dmn: &dmn,
        };
        save_checkpoint_atomic(chk_path, &state)?;
    }

    let _ = out.flush();
    Ok(())
}
