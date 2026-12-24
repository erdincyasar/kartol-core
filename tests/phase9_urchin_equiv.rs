//! Phase 9 — Step 3B: Python-to-Rust numerical equivalence test.
//!
//! Invokes `tools/urchin/export_urcn1.py --make-test-fixture` (stdlib-only:
//! `struct`, `math`, `json`, `argparse` — no PyTorch required) into
//! `std::env::temp_dir()` to produce a deterministic URCN1 binary plus an
//! expected reference JSON of spikes/predictions. The binary is then loaded
//! via `SequencePredictionOrgan::load_urcn1`, the exact same token sequence
//! is replayed, and we assert:
//!   - `predicted_token` matches Python 100% (exact),
//!   - `spike_count` matches Python 100% (exact),
//!   - `confidence` matches within 1e-4.

use std::path::{Path, PathBuf};
use std::process::Command;

use kartol_core::cognition::SequencePredictionOrgan;

fn fixture_script() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/urchin/export_urcn1.py")
}

/// Run the stdlib-only fixture generator; returns (bin_path, json_path).
fn generate_fixture(dir: &Path) -> (PathBuf, PathBuf) {
    generate_fixture_with_neurons(dir, 128, "phase9_urchin_fixture")
}

/// Run the stdlib-only fixture generator for a given neuron count
/// (Phase 17 Step 3B: 128 -> URCN1, 256 -> URCN2); returns (bin_path, json_path).
fn generate_fixture_with_neurons(dir: &Path, neurons: u32, tag: &str) -> (PathBuf, PathBuf) {
    let bin = dir.join(format!("{tag}.bin"));
    let json = dir.join(format!("{tag}.json"));
    let _ = std::fs::remove_file(&bin);
    let _ = std::fs::remove_file(&json);
    let out = Command::new("python3")
        .arg(fixture_script())
        .arg("--make-test-fixture")
        .arg("--neurons")
        .arg(neurons.to_string())
        .arg("--out-bin")
        .arg(&bin)
        .arg("--out-ref")
        .arg(&json)
        .output()
        .expect("failed to spawn python3 (is it on PATH?)");
    assert!(
        out.status.success(),
        "export_urcn1.py --make-test-fixture failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(bin.exists() && json.exists(), "fixture files not created");
    (bin, json)
}

/// Extract the raw contents of `"key": [ ... ]` from a flat fixture JSON.
fn array_body(json: &str, key: &str) -> String {
    let marker = format!("\"{}\"", key);
    let start = json
        .find(&marker)
        .unwrap_or_else(|| panic!("fixture JSON missing key `{}`", key))
        + marker.len();
    let lb = start + json[start..].find('[').expect("array opening bracket");
    let rb = lb + json[lb..].find(']').expect("array closing bracket");
    json[lb + 1..rb].to_string()
}

fn parse_array(json: &str, key: &str) -> Vec<String> {
    array_body(json, key)
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn parse_f64_array(json: &str, key: &str) -> Vec<f64> {
    parse_array(json, key)
        .iter()
        .map(|s| s.parse::<f64>().unwrap_or_else(|_| panic!("bad number `{}` in `{}`", s, key)))
        .collect()
}

#[test]
fn python_rust_urchin_equivalence() {
    let dir = std::env::temp_dir();
    let (bin, json) = generate_fixture(&dir);

    let text = std::fs::read_to_string(&json).expect("read reference JSON");
    let tokens = parse_f64_array(&text, "tokens");
    let predicted = parse_f64_array(&text, "predicted");
    let spike_counts = parse_f64_array(&text, "spike_counts");
    let confidences = parse_f64_array(&text, "confidences");
    assert!(!tokens.is_empty(), "fixture produced no tokens");
    assert_eq!(tokens.len(), predicted.len());
    assert_eq!(tokens.len(), spike_counts.len());
    assert_eq!(tokens.len(), confidences.len());

    let mut organ = SequencePredictionOrgan::load_urcn1(&bin)
        .expect("Rust failed to load the Python-generated URCN1 fixture");

    for (i, &tok) in tokens.iter().enumerate() {
        let p = organ.step_token(tok as u32);
        assert_eq!(
            p.predicted_token, predicted[i] as u32,
            "predicted_token mismatch at step {i} (token {tok})"
        );
        assert_eq!(
            p.spike_count, spike_counts[i] as u32,
            "spike_count mismatch at step {i} (token {tok})"
        );
        let conf_diff = (p.confidence as f64 - confidences[i]).abs();
        assert!(
            conf_diff < 1e-4,
            "confidence mismatch at step {i}: rust={} python={} (diff={conf_diff:e})",
            p.confidence,
            confidences[i]
        );
    }

    let _ = std::fs::remove_file(&bin);
    let _ = std::fs::remove_file(&json);
}

/// Phase 17 Step 3B: same equivalence contract for the 256-neuron URCN2
/// variant. The fixture is generated with `--neurons 256` (URCN2 magic) and
/// loaded through `load_urcn_auto`, which dispatches on the magic bytes.
#[test]
fn python_rust_urchin_urcn2_256_equivalence() {
    let dir = std::env::temp_dir();
    let (bin, json) = generate_fixture_with_neurons(&dir, 256, "phase9_urchin_urcn2_fixture");

    // The fixture must carry the URCN2 magic and n_neurons = 256.
    let head = std::fs::read(&bin).expect("read URCN2 fixture");
    assert_eq!(&head[0..8], b"URCN2\0\0\0", "fixture magic must be URCN2");
    let n_neurons = u32::from_le_bytes(head[12..16].try_into().expect("n_neurons slice"));
    assert_eq!(n_neurons, 256);

    let text = std::fs::read_to_string(&json).expect("read reference JSON");
    let tokens = parse_f64_array(&text, "tokens");
    let predicted = parse_f64_array(&text, "predicted");
    let spike_counts = parse_f64_array(&text, "spike_counts");
    let confidences = parse_f64_array(&text, "confidences");
    assert!(!tokens.is_empty(), "fixture produced no tokens");
    assert_eq!(tokens.len(), predicted.len());
    assert_eq!(tokens.len(), spike_counts.len());
    assert_eq!(tokens.len(), confidences.len());

    let mut organ = SequencePredictionOrgan::load_urcn_auto(&bin)
        .expect("Rust failed to load the Python-generated URCN2 fixture");
    assert_eq!(organ.n_neurons, 256);

    for (i, &tok) in tokens.iter().enumerate() {
        let p = organ.step_token(tok as u32);
        assert_eq!(
            p.predicted_token, predicted[i] as u32,
            "predicted_token mismatch at step {i} (token {tok})"
        );
        assert_eq!(
            p.spike_count, spike_counts[i] as u32,
            "spike_count mismatch at step {i} (token {tok})"
        );
        let conf_diff = (p.confidence as f64 - confidences[i]).abs();
        assert!(
            conf_diff < 1e-4,
            "confidence mismatch at step {i}: rust={} python={} (diff={conf_diff:e})",
            p.confidence,
            confidences[i]
        );
    }

    let _ = std::fs::remove_file(&bin);
    let _ = std::fs::remove_file(&json);
}