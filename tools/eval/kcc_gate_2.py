#!/usr/bin/env python3
"""Automated 12-metric Final Graduation Gate (``KCC-GATE-2``) for KARTOL-CC.

Pure Python stdlib only (``json``, ``argparse``, ``os``, ``sys``,
``datetime``). The gate audits every Phase 18 graduation threshold in
``GATE_2_THRESHOLDS`` and emits per-metric JSONL plus a PASS/FAIL summary
JSON; exit code 0 when the gate passes, 1 otherwise.

Zero-compromise rule: a single missed threshold out of the 12 flips
``gate_passed`` to ``False`` and the exit code to 1 (e.g.
``recall_at_10 = 0.96 < 0.98``, ``kartol_vram_mb > 0.0`` or
``snn_tick_p99_ms > 10.0`` is a hard FAIL).

Modes:

* ``--mock``: built-in deterministic metric set (offline CI, no daemon).
* ``--from-json PATH``: audit real measurement files (a flat JSON object
  mapping metric name -> numeric value).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone

# (metric name, direction, threshold). direction: "min" = value >= threshold,
# "max" = value <= threshold, "eq" = value == threshold exactly.
GATE_2_METRICS = (
    ("gw_broadcast_pct", "min", 95.0),
    ("wm_mse_improvement_pct", "min", 15.0),
    ("ece", "max", 0.08),
    ("brier_improvement_pct", "min", 15.0),
    ("self_model_ece", "max", 0.10),
    ("recall_at_10", "min", 0.98),
    ("ndcg_at_10", "min", 0.85),
    ("retrieval_p95_ms", "max", 50.0),
    ("learning_gain_200_tasks", "min", 10.0),
    ("forgetting_loss_pct", "max", 5.0),
    ("snn_tick_p99_ms", "max", 10.0),
    ("kartol_vram_mb", "eq", 0.0),
)

GATE_2_THRESHOLDS = {name: threshold for name, _direction, threshold in GATE_2_METRICS}


def run_mock_suite() -> dict:
    """Deterministic metric set matching the verified Phase 18 measurements.

    Every value passes its threshold; used by ``--mock`` and by unit tests.
    """
    return {
        "gw_broadcast_pct": 100.0,
        "wm_mse_improvement_pct": 92.9,
        "ece": 0.007,
        "brier_improvement_pct": 21.2,
        "self_model_ece": 0.007,
        "recall_at_10": 1.0,
        "ndcg_at_10": 0.94,
        "retrieval_p95_ms": 5.95,
        "learning_gain_200_tasks": 24.47,
        "forgetting_loss_pct": 0.72,
        "snn_tick_p99_ms": 4.1,
        "kartol_vram_mb": 0.0,
    }


def _check(value, direction: str, threshold: float):
    """Return (passed, reason) for one metric value against its threshold."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False, "missing or non-numeric metric"
    if direction == "min":
        return value >= threshold, None
    if direction == "max":
        return value <= threshold, None
    return value == threshold, None


def evaluate_gate_2(metrics: dict) -> dict:
    """Audit a flat metric dict against all 12 KCC-GATE-2 thresholds."""
    per_metric = {}
    for name, direction, threshold in GATE_2_METRICS:
        value = metrics.get(name)
        passed, reason = _check(value, direction, threshold)
        entry = {
            "value": value,
            "direction": direction,
            "threshold": threshold,
            "passed": bool(passed),
        }
        if reason is not None:
            entry["reason"] = reason
        per_metric[name] = entry

    gate_passed = all(entry["passed"] for entry in per_metric.values())
    return {
        "gate": "KCC-GATE-2",
        "metrics": per_metric,
        "thresholds": dict(GATE_2_THRESHOLDS),
        "gate_passed": gate_passed,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _atomic_write_json(path: str, payload) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="KCC-GATE-2: automated 12-metric final graduation gate."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--mock",
        action="store_true",
        help="audit the built-in deterministic metric set (offline CI)",
    )
    mode.add_argument(
        "--from-json",
        default=None,
        metavar="PATH",
        help="audit real measurements from a flat JSON metric file",
    )
    parser.add_argument(
        "--out-jsonl",
        default="kcc_gate_2_results.jsonl",
        help="per-metric results JSONL path (default: %(default)s)",
    )
    parser.add_argument(
        "--out-summary",
        default="kcc_gate_2_summary.json",
        help="PASS/FAIL summary JSON path (default: %(default)s)",
    )
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)

    if args.mock:
        metrics = run_mock_suite()
    else:
        with open(args.from_json, "r", encoding="utf-8") as handle:
            metrics = json.load(handle)
        if not isinstance(metrics, dict):
            print("KCC-GATE-2: FAIL — metric file must contain a JSON object")
            return 1

    summary = evaluate_gate_2(metrics)

    with open(args.out_jsonl, "w", encoding="utf-8") as handle:
        for name, entry in summary["metrics"].items():
            record = {"metric": name, **entry}
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    _atomic_write_json(args.out_summary, summary)

    status = "PASS" if summary["gate_passed"] else "FAIL"
    print(f"KCC-GATE-2: {status}")
    for name, entry in summary["metrics"].items():
        flag = "ok" if entry["passed"] else "MISS"
        print(f"  [{flag}] {name}: {json.dumps(entry, ensure_ascii=False)}")
    return 0 if summary["gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())