#!/usr/bin/env python3
"""Dated probabilistic thesis ledger with Brier score and 5-bin ECE reports.

Pure Python stdlib only (``json``, ``os``, ``re``, ``argparse``, ``datetime``).
The ledger is a JSONL file where each line is one forecast record:

    {
      "id": "fc-0001",
      "created_at": "2026-12-24T10:00:00Z",
      "thesis": "URCN2 256-neuron CPU latency stays < 0.5 ms",
      "prob": 0.85,
      "falsification_criteria": "release p99 >= 500 us falsifies thesis",
      "resolve_date": "2026-12-31",
      "outcome": null,
      "resolved_at": null,
      "notes": ""
    }

The 5-bin Expected Calibration Error uses the exact same fixed-bin
boundaries as ``MetacognitiveMonitor`` in ``src/cognition/metacognitive.rs``
(``[0.0..0.2)``, ``[0.2..0.4)``, ``[0.4..0.6)``, ``[0.6..0.8)``,
``[0.8..1.0]``): a probability ``p`` maps to bin ``min(int(p * 5), 4)``
and empty bins contribute nothing to the ECE sum.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone

# Number of fixed confidence bins, matching CALIBRATION_BINS in
# src/cognition/metacognitive.rs.
CALIBRATION_BINS = 5

_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

LEDGER_FIELDS = (
    "id",
    "created_at",
    "thesis",
    "prob",
    "falsification_criteria",
    "resolve_date",
    "outcome",
    "resolved_at",
    "notes",
)


def _utc_now_iso() -> str:
    """Current UTC timestamp as ``YYYY-MM-DDTHH:MM:SSZ``."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_resolve_date(resolve_date: str) -> None:
    """Reject anything that is not a real ``YYYY-MM-DD`` calendar date."""
    if not isinstance(resolve_date, str) or not _DATE_RE.match(resolve_date):
        raise ValueError(
            f"resolve_date must be YYYY-MM-DD, got: {resolve_date!r}"
        )
    try:
        datetime.strptime(resolve_date, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"invalid resolve_date {resolve_date!r}: {exc}") from exc


def _validate_prob(prob: float) -> None:
    if isinstance(prob, bool) or not isinstance(prob, (int, float)):
        raise ValueError(f"prob must be a number, got: {prob!r}")
    if not (0.0 <= float(prob) <= 1.0):
        raise ValueError(f"prob must satisfy 0.0 <= prob <= 1.0, got: {prob!r}")


def load_entries(path: str) -> list:
    """Load every record from a JSONL ledger, skipping blank lines."""
    entries = []
    if not os.path.exists(path):
        return entries
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            entries.append(json.loads(line))
    return entries


def _next_id(entries: list) -> str:
    max_n = 0
    for entry in entries:
        raw = str(entry.get("id", ""))
        if raw.startswith("fc-"):
            try:
                max_n = max(max_n, int(raw[3:]))
            except ValueError:
                continue
    return f"fc-{max_n + 1:04d}"


def _atomic_write_jsonl(path: str, entries: list) -> None:
    """Write all entries atomically via a ``.tmp`` file + ``os.replace``."""
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        for entry in entries:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def add_forecast(
    path: str,
    thesis: str,
    prob: float,
    falsification_criteria: str,
    resolve_date: str,
    notes: str = "",
) -> dict:
    """Append a new open forecast to the ledger and return its record."""
    if not isinstance(thesis, str) or not thesis.strip():
        raise ValueError("thesis must be a non-empty string")
    if not isinstance(falsification_criteria, str) or not falsification_criteria.strip():
        raise ValueError("falsification_criteria must be a non-empty string")
    _validate_prob(prob)
    _validate_resolve_date(resolve_date)

    entries = load_entries(path)
    entry = {
        "id": _next_id(entries),
        "created_at": _utc_now_iso(),
        "thesis": thesis,
        "prob": float(prob),
        "falsification_criteria": falsification_criteria,
        "resolve_date": resolve_date,
        "outcome": None,
        "resolved_at": None,
        "notes": notes or "",
    }
    entries.append(entry)
    _atomic_write_jsonl(path, entries)
    return entry


def resolve_forecast(
    path: str,
    forecast_id: str,
    outcome: int,
    notes: str = "",
) -> dict:
    """Resolve an open forecast with ``outcome`` in ``(0, 1)``."""
    if isinstance(outcome, bool) or outcome not in (0, 1):
        raise ValueError(f"outcome must be 0 or 1, got: {outcome!r}")

    entries = load_entries(path)
    for entry in entries:
        if entry.get("id") == forecast_id:
            entry["outcome"] = int(outcome)
            entry["resolved_at"] = _utc_now_iso()
            if notes:
                entry["notes"] = notes
            _atomic_write_jsonl(path, entries)
            return entry
    raise ValueError(f"unknown forecast id: {forecast_id!r}")


def _bin_index(prob: float, n_bins: int = CALIBRATION_BINS) -> int:
    """Fixed-bin mapping identical to ``MetacognitiveMonitor`` (1.0 -> last bin)."""
    bin_idx = int(float(prob) * n_bins)
    if bin_idx >= n_bins:
        bin_idx = n_bins - 1
    if bin_idx < 0:
        bin_idx = 0
    return bin_idx


def compute_brier_and_ece(entries: list, n_bins: int = CALIBRATION_BINS) -> dict:
    """Brier score and 5-bin ECE over the resolved entries of a ledger.

    Returns ``{"total", "resolved", "pending", "brier", "ece"}``; ``brier``
    and ``ece`` are ``None`` when there are no resolved entries.
    """
    resolved = [e for e in entries if e.get("outcome") in (0, 1)]
    n = len(resolved)
    if n == 0:
        return {
            "total": len(entries),
            "resolved": 0,
            "pending": len(entries),
            "brier": None,
            "ece": None,
        }

    brier = sum((float(e["prob"]) - float(e["outcome"])) ** 2 for e in resolved) / n

    bin_counts = [0] * n_bins
    bin_conf_sum = [0.0] * n_bins
    bin_acc_sum = [0.0] * n_bins
    for e in resolved:
        idx = _bin_index(float(e["prob"]), n_bins)
        bin_counts[idx] += 1
        bin_conf_sum[idx] += float(e["prob"])
        bin_acc_sum[idx] += float(e["outcome"])

    ece = 0.0
    for b in range(n_bins):
        count = bin_counts[b]
        if count == 0:
            continue
        avg_conf = bin_conf_sum[b] / count
        avg_acc = bin_acc_sum[b] / count
        ece += (count / n) * abs(avg_conf - avg_acc)

    return {
        "total": len(entries),
        "resolved": n,
        "pending": len(entries) - n,
        "brier": brier,
        "ece": ece,
    }


def _cmd_add(args: argparse.Namespace) -> int:
    entry = add_forecast(
        args.ledger,
        args.thesis,
        args.prob,
        args.falsification_criteria,
        args.resolve_date,
        notes=args.notes or "",
    )
    print(json.dumps(entry, ensure_ascii=False))
    return 0


def _cmd_resolve(args: argparse.Namespace) -> int:
    entry = resolve_forecast(
        args.ledger, args.id, args.outcome, notes=args.notes or ""
    )
    print(json.dumps(entry, ensure_ascii=False))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    stats = compute_brier_and_ece(load_entries(args.ledger))
    print(json.dumps(stats, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Dated probabilistic thesis ledger with Brier/ECE reports."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="append a new open forecast")
    p_add.add_argument("--ledger", required=True, help="path to the JSONL ledger")
    p_add.add_argument("--thesis", required=True, help="non-empty thesis text")
    p_add.add_argument("--prob", required=True, type=float, help="probability in [0, 1]")
    p_add.add_argument(
        "--falsification-criteria", required=True, help="non-empty criteria text"
    )
    p_add.add_argument("--resolve-date", required=True, help="YYYY-MM-DD")
    p_add.add_argument("--notes", default="", help="optional notes")
    p_add.set_defaults(func=_cmd_add)

    p_resolve = sub.add_parser("resolve", help="resolve an open forecast")
    p_resolve.add_argument("--ledger", required=True, help="path to the JSONL ledger")
    p_resolve.add_argument("--id", required=True, help="forecast id (fc-XXXX)")
    p_resolve.add_argument("--outcome", required=True, type=int, choices=(0, 1))
    p_resolve.add_argument("--notes", default="", help="optional notes")
    p_resolve.set_defaults(func=_cmd_resolve)

    p_report = sub.add_parser("report", help="print Brier/ECE report as JSON")
    p_report.add_argument("--ledger", required=True, help="path to the JSONL ledger")
    p_report.set_defaults(func=_cmd_report)

    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())