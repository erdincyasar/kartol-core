//! KARTOL-CC Phase 18.1 — Pure-Rust 1024D INT8 HNSW Index Builder & Artifact Verifier
//! (`kartol-hnsw`, 0 MB VRAM, zero external crates beyond `kartol-core`).
//!
//! Subcommands:
//!   kartol-hnsw build --in <embeddings_1024d_int8.bin> --out <knowledge_1024d.khnsw> [--limit N] [--seed S]
//!   kartol-hnsw verify [--index <khnsw>] [--student <student_weights.bin>] [--critic <critic_weights.bin>] [--calib <calibration_bins.bin>]

use std::env;
use std::path::PathBuf;
use std::time::Instant;

use kartol_core::arena::synapse_slab::SynapseSlabAllocator;
use kartol_core::cognition::{
    load_calibration_bins_bin, load_critic_weights_bin, load_student_weights_bin, HnswInt8Index,
    WorldModel, WM_ACTION_DIM, WM_EVENT_DIM,
};

fn print_usage() {
    eprintln!("kartol-hnsw — Pure-Rust 1024D INT8 HNSW builder & Phase 18 artifact verifier (0 MB VRAM)");
    eprintln!("  kartol-hnsw build  --in <KEMB1024.bin> --out <index.khnsw> [--limit N] [--seed S]");
    eprintln!("  kartol-hnsw verify [--index <index.khnsw>] [--student <student_weights.bin>]");
    eprintln!("                     [--critic <critic_weights.bin>] [--calib <calibration_bins.bin>]");
}

fn cmd_build(args: &[String]) -> Result<(), String> {
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut limit: Option<usize> = None;
    let mut seed: u64 = 42;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--in" => {
                i += 1;
                input = Some(PathBuf::from(args.get(i).ok_or("--in requires a path")?));
            }
            "--out" => {
                i += 1;
                output = Some(PathBuf::from(args.get(i).ok_or("--out requires a path")?));
            }
            "--limit" => {
                i += 1;
                let n: usize = args
                    .get(i)
                    .ok_or("--limit requires an integer")?
                    .parse()
                    .map_err(|_| "--limit must be a positive integer")?;
                if n > 0 {
                    limit = Some(n);
                }
            }
            "--seed" => {
                i += 1;
                seed = args
                    .get(i)
                    .ok_or("--seed requires u64")?
                    .parse()
                    .map_err(|_| "--seed must be u64")?;
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }
    let in_path = input.ok_or("missing --in <embeddings_1024d_int8.bin>")?;
    let out_path = output.ok_or("missing --out <knowledge_1024d.khnsw>")?;

    let t0 = Instant::now();
    println!(
        "[kartol-hnsw] Building 1024D INT8 HNSW (M=32, efC=256) from {}...",
        in_path.display()
    );
    let idx = HnswInt8Index::build_from_kemb1024(&in_path, seed, limit, |done, total| {
        let secs = t0.elapsed().as_secs_f64().max(1e-3);
        let rate = done as f64 / secs;
        println!(
            "[kartol-hnsw] indexed {done}/{total} ({:.1}%, {:.0} vec/s, elapsed {:.1}s)",
            (done as f64 / total.max(1) as f64) * 100.0,
            rate,
            secs
        );
    })
    .map_err(|e| format!("failed to build from {}: {e}", in_path.display()))?;

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("mkdir failed: {e}"))?;
        }
    }
    idx.save_atomic(&out_path)
        .map_err(|e| format!("save_atomic failed: {e}"))?;
    println!(
        "[kartol-hnsw] DONE: {} vectors -> {} (est. RAM {:.1} MiB, {:.1}s)",
        idx.len(),
        out_path.display(),
        idx.estimated_ram_bytes() as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn cmd_verify(args: &[String]) -> Result<(), String> {
    let mut index_p: Option<PathBuf> = None;
    let mut student_p: Option<PathBuf> = None;
    let mut critic_p: Option<PathBuf> = None;
    let mut calib_p: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--index" => {
                i += 1;
                index_p = Some(PathBuf::from(args.get(i).ok_or("--index requires a path")?));
            }
            "--student" => {
                i += 1;
                student_p = Some(PathBuf::from(args.get(i).ok_or("--student requires a path")?));
            }
            "--critic" => {
                i += 1;
                critic_p = Some(PathBuf::from(args.get(i).ok_or("--critic requires a path")?));
            }
            "--calib" => {
                i += 1;
                calib_p = Some(PathBuf::from(args.get(i).ok_or("--calib requires a path")?));
            }
            other => return Err(format!("unknown flag: {other}")),
        }
        i += 1;
    }

    let mut checked = 0usize;
    if let Some(p) = index_p {
        let idx = HnswInt8Index::load_from_file(&p)
            .map_err(|e| format!("KHNSW load failed ({}): {e}", p.display()))?;
        println!(
            "[PASS] KHNSW index: {} vectors ({:.1} MiB est. RAM) from {}",
            idx.len(),
            idx.estimated_ram_bytes() as f64 / (1024.0 * 1024.0),
            p.display()
        );
        checked += 1;
    }
    if let Some(p) = student_p {
        let mut wm = WorldModel::new(42);
        let mut slabs = SynapseSlabAllocator::new(65_536);
        load_student_weights_bin(&p, &mut wm, &mut slabs)
            .map_err(|e| format!("KWMST01 load failed ({}): {e}", p.display()))?;
        let pred = wm.step_and_predict(&[0.1f32; WM_EVENT_DIM], &[0.05f32; WM_ACTION_DIM]);
        if !pred.iter().all(|v| v.is_finite()) {
            return Err("KWMST01 produced non-finite WorldModel prediction".into());
        }
        println!(
            "[PASS] KWMST01 student_weights: 7/7 WorldModel matrices + {} SNN synapses verified ({})",
            slabs.alive_count,
            p.display()
        );
        checked += 1;
    }
    if let Some(p) = critic_p {
        let head = load_critic_weights_bin(&p)
            .map_err(|e| format!("KCRIT01 load failed ({}): {e}", p.display()))?;
        let q = head.predict_action_values(&[0.1f32; 512]);
        if !q.iter().all(|v| v.is_finite()) {
            return Err("KCRIT01 produced non-finite Q values".into());
        }
        println!(
            "[PASS] KCRIT01 critic_weights: Q[0..8] finite (sample Q[0]={:.4}) ({})",
            q[0],
            p.display()
        );
        checked += 1;
    }
    if let Some(p) = calib_p {
        let tab = load_calibration_bins_bin(&p)
            .map_err(|e| format!("KCALB01 load failed ({}): {e}", p.display()))?;
        let p_lo = tab.calibrate(0.1);
        let p_hi = tab.calibrate(0.9);
        if p_hi < p_lo || !(0.0..=1.0).contains(&p_lo) || !(0.0..=1.0).contains(&p_hi) {
            return Err(format!("KCALB01 non-monotonic calibration: lo={p_lo} hi={p_hi}"));
        }
        println!(
            "[PASS] KCALB01 calibration_bins: T={:.3}, cal(0.1)={:.3} <= cal(0.9)={:.3} ({})",
            tab.temperature(),
            p_lo,
            p_hi,
            p.display()
        );
        checked += 1;
    }
    if checked == 0 {
        return Err("verify requires at least one artifact flag (--index/--student/--critic/--calib)".into());
    }
    println!("[kartol-hnsw] ALL {checked} Phase 18 artifact(s) verified cleanly (0 MB VRAM).");
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }
    let res = match args[0].as_str() {
        "build" => cmd_build(&args[1..]),
        "verify" => cmd_verify(&args[1..]),
        other => Err(format!("unknown subcommand: {other}")),
    };
    if let Err(e) = res {
        eprintln!("[kartol-hnsw] error: {e}");
        print_usage();
        std::process::exit(1);
    }
}
