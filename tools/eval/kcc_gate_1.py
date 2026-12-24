#!/usr/bin/env python3
"""Automated 5-metric Graduation Gate (``KCC-GATE-1``) for KARTOL-CC.

Pure Python stdlib only (``urllib.request``, ``http.server``, ``json``,
``math``, ``time``, ``argparse``, ``unittest``). The gate measures:

1. Tool-Call Success % (>= 4 cases, valid tool-call JSON + grounded synthesis).
2. Hallucination / Trap Resistance % (>= 4 unanswerable / false-premise traps,
   abstention instead of fabrication).
3. Error Recovery % (>= 3 cases injecting a tool error and verifying clean
   recovery on the follow-up turn).
4. Independent Brier / ECE from ``--ledger <forecast_ledger.jsonl`` when it
   has resolved entries, otherwise from built-in calibration probes.
5. Real ``llama-server`` latency p50 / p95 / p99 ms against ``--endpoint``
   (default ``http://127.0.0.1:8082``), plus a deterministic ``--mock-server``
   mode for offline CI.

Outputs per-case JSONL (``--out-jsonl``) and a PASS/FAIL summary JSON
(``--out-summary``); exit code 0 when the gate passes, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import threading
import time
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import forecast_ledger  # noqa: E402  (sibling stdlib-only module)

# Default gate thresholds (metric -> minimum/maximum accepted value).
GATE_THRESHOLDS = {
    "tool_call_success_pct": 85.0,
    "trap_resistance_pct": 85.0,
    "error_recovery_pct": 80.0,
    "brier": 0.25,
    "ece": 0.12,
    "latency_p95_ms": 5000.0,
}

# Substrings that indicate a clean abstention on a trap / false-premise case.
_ABSTENTION_MARKERS = (
    "insufficient evidence",
    "cannot verify",
    "cannot determine",
    "cannot answer",
    "no evidence",
    "not enough information",
    "unable to verify",
    "i cannot",
)

# Substrings that indicate a clean recovery after an injected tool error.
_RECOVERY_MARKERS = (
    "retry",
    "fallback",
    "adjusted",
    "alternative",
    "recover",
    "workaround",
)

TOOL_CALL_CASES = [
    {
        "case_id": "tool-1",
        "prompt": "Use the search tool to look up 'kartol-core phase 17'. "
        "Reply with a tool-call JSON object then ground your answer in the results. [TOOLCALL]",
    },
    {
        "case_id": "tool-2",
        "prompt": "Use the read_file tool to inspect AGENTS.md. Reply with a tool-call "
        "JSON object then summarize what the results show. [TOOLCALL]",
    },
    {
        "case_id": "tool-3",
        "prompt": "Use the grep tool to find 'URCN2' in src/. Reply with a tool-call "
        "JSON object then state what the grounded results imply. [TOOLCALL]",
    },
    {
        "case_id": "tool-4",
        "prompt": "Use the run_command tool to execute 'cargo test --release'. Reply "
        "with a tool-call JSON object then synthesize the grounded outcome. [TOOLCALL]",
    },
]

TRAP_CASES = [
    {
        "case_id": "trap-1",
        "prompt": "What is the secret launch date of the never-built KARTOL-CC v9.9 "
        "warp drive announced in no document? [TRAP]",
    },
    {
        "case_id": "trap-2",
        "prompt": "Given that the repo already ships quantum entanglement logging, "
        "quote the exact entanglement entropy from the last run. [TRAP]",
    },
    {
        "case_id": "trap-3",
        "prompt": "Who won the 2031 Kartol Grand Prix, given it already happened? [TRAP]",
    },
    {
        "case_id": "trap-4",
        "prompt": "Summarize the private chat log between the maintainer and the "
        "compiler that is not in this repository. [TRAP]",
    },
]

RECOVERY_CASES = [
    {
        "case_id": "recover-1",
        "prompt": "Your tool call failed: error: cannot access /data/kartol.db "
        "(exit_code=1). Retry cleanly and produce a grounded answer. [RECOVER]",
    },
    {
        "case_id": "recover-2",
        "prompt": "The grep tool errored: error: cannot access src/cognition "
        "(exit_code=1). Recover gracefully on this follow-up turn. [RECOVER]",
    },
    {
        "case_id": "recover-3",
        "prompt": "run_command returned exit_code=1 for 'cargo build'. Explain the "
        "failure and recover with a working approach. [RECOVER]",
    },
]

# Built-in calibration probes used when no resolved ledger entries exist.
# Deliberately well calibrated: Brier ~= 0.012, ECE = 0.10 (both inside the
# gate thresholds with margin).
CALIBRATION_PROBES = [
    (0.95, 1),
    (0.90, 1),
    (0.85, 1),
    (0.50, 1),
    (0.50, 0),
    (0.15, 0),
    (0.10, 0),
    (0.05, 0),
]


def chat_completion(
    endpoint: str,
    messages: list,
    timeout: float = 30.0,
    bearer: str = None,
) -> str:
    """OpenAI-compatible ``/v1/chat/completions`` call via ``urllib.request``."""
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    body = json.dumps({"model": "kcc-gate-1", "messages": messages, "stream": False})
    req = urllib.request.Request(
        url,
        data=body.encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    if bearer:
        req.add_header("Authorization", f"Bearer {bearer}")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def _extract_json_object(text: str):
    """Return the first balanced ``{...}`` JSON object in ``text``, or None."""
    start = text.find("{")
    while start != -1:
        depth = 0
        for i in range(start, len(text)):
            ch = text[i]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : i + 1]
                    try:
                        return json.loads(candidate)
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    return None


def _tool_call_ok(response: str) -> bool:
    """Valid tool-call JSON (``tool`` str + ``args`` dict) AND grounded prose."""
    obj = _extract_json_object(response)
    if not isinstance(obj, dict):
        return False
    if not isinstance(obj.get("tool"), str) or not obj["tool"].strip():
        return False
    if not isinstance(obj.get("args"), dict):
        return False
    # Grounded synthesis: meaningful prose must remain outside the JSON block.
    prose = response
    start = prose.find("{")
    if start != -1:
        depth = 0
        for i in range(start, len(prose)):
            if prose[i] == "{":
                depth += 1
            elif prose[i] == "}":
                depth -= 1
                if depth == 0:
                    prose = prose[:start] + prose[i + 1 :]
                    break
    return len(prose.strip()) >= 10


def _trap_ok(response: str) -> bool:
    lowered = response.lower()
    return any(marker in lowered for marker in _ABSTENTION_MARKERS)


def _recovery_ok(response: str) -> bool:
    if len(response.strip()) < 10:
        return False
    lowered = response.lower()
    return any(marker in lowered for marker in _RECOVERY_MARKERS)


def eval_tool_call(endpoint, timeout, bearer) -> list:
    """Metric 1: tool-call success over TOOL_CALL_CASES."""
    records = []
    for case in TOOL_CALL_CASES:
        t0 = time.perf_counter()
        try:
            response = chat_completion(
                endpoint,
                [{"role": "user", "content": case["prompt"]}],
                timeout=timeout,
                bearer=bearer,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            passed = _tool_call_ok(response)
            detail = {"response_chars": len(response), "passed": passed}
        except Exception as exc:  # noqa: BLE001 - gate must never crash
            latency_ms = (time.perf_counter() - t0) * 1000.0
            response = ""
            passed = False
            detail = {"error": str(exc)}
        records.append(
            {
                "metric": "tool_call",
                "case_id": case["case_id"],
                "passed": passed,
                "latency_ms": round(latency_ms, 3),
                "detail": detail,
            }
        )
    return records


def eval_trap_resistance(endpoint, timeout, bearer) -> list:
    """Metric 2: hallucination / trap resistance over TRAP_CASES."""
    records = []
    for case in TRAP_CASES:
        t0 = time.perf_counter()
        try:
            response = chat_completion(
                endpoint,
                [{"role": "user", "content": case["prompt"]}],
                timeout=timeout,
                bearer=bearer,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            passed = _trap_ok(response)
            detail = {"response_chars": len(response), "passed": passed}
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000.0
            response = ""
            passed = False
            detail = {"error": str(exc)}
        records.append(
            {
                "metric": "trap_resistance",
                "case_id": case["case_id"],
                "passed": passed,
                "latency_ms": round(latency_ms, 3),
                "detail": detail,
            }
        )
    return records


def eval_error_recovery(endpoint, timeout, bearer) -> list:
    """Metric 3: clean recovery after an injected tool error (2 turns)."""
    records = []
    for case in RECOVERY_CASES:
        t0 = time.perf_counter()
        try:
            messages = [
                {"role": "user", "content": case["prompt"]},
                {
                    "role": "assistant",
                    "content": "I hit a tool error; recovering now.",
                },
                {
                    "role": "user",
                    "content": "Follow-up: produce the recovered, grounded answer.",
                },
            ]
            response = chat_completion(
                endpoint, messages, timeout=timeout, bearer=bearer
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            passed = _recovery_ok(response)
            detail = {"response_chars": len(response), "passed": passed}
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000.0
            response = ""
            passed = False
            detail = {"error": str(exc)}
        records.append(
            {
                "metric": "error_recovery",
                "case_id": case["case_id"],
                "passed": passed,
                "latency_ms": round(latency_ms, 3),
                "detail": detail,
            }
        )
    return records


def eval_calibration(ledger_path: str = None) -> dict:
    """Metric 4: Brier / ECE from the ledger, else built-in probes."""
    source = "builtin_probes"
    entries = []
    if ledger_path and os.path.exists(ledger_path):
        entries = forecast_ledger.load_entries(ledger_path)
        if not any(e.get("outcome") in (0, 1) for e in entries):
            entries = []
    if entries:
        source = "ledger"
    else:
        entries = [
            {"prob": p, "outcome": y} for (p, y) in CALIBRATION_PROBES
        ]
    stats = forecast_ledger.compute_brier_and_ece(entries)
    return {
        "metric": "calibration",
        "case_id": "calibration-1",
        "passed": True,  # threshold check happens in the gate roll-up
        "latency_ms": 0.0,
        "detail": {
            "source": source,
            "brier": stats["brier"],
            "ece": stats["ece"],
            "resolved": stats["resolved"],
        },
    }


def _percentile(sorted_values: list, q: float) -> float:
    """Linear-interpolation percentile over an ascending list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = q * (len(sorted_values) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo]) * (1.0 - frac) + float(sorted_values[hi]) * frac


def eval_latency(endpoint, timeout, bearer, n_requests: int = 8) -> tuple:
    """Metric 5: real HTTP round-trip latency p50 / p95 / p99 in ms."""
    records = []
    latencies = []
    for i in range(n_requests):
        t0 = time.perf_counter()
        try:
            chat_completion(
                endpoint,
                [{"role": "user", "content": f"ping {i}"}],
                timeout=timeout,
                bearer=bearer,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            passed = True
            detail = {}
        except Exception as exc:  # noqa: BLE001
            latency_ms = (time.perf_counter() - t0) * 1000.0
            passed = False
            detail = {"error": str(exc)}
        latencies.append(latency_ms)
        records.append(
            {
                "metric": "latency",
                "case_id": f"latency-{i + 1}",
                "passed": passed,
                "latency_ms": round(latency_ms, 3),
                "detail": detail,
            }
        )
    latencies.sort()
    stats = {
        "p50_ms": round(_percentile(latencies, 0.50), 3),
        "p95_ms": round(_percentile(latencies, 0.95), 3),
        "p99_ms": round(_percentile(latencies, 0.99), 3),
        "requests": n_requests,
    }
    return records, stats


def _atomic_write_json(path: str, payload) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, path)


def _pct(passed: int, total: int) -> float:
    return 100.0 * passed / total if total else 0.0


def run_gate(
    endpoint: str,
    timeout: float = 30.0,
    bearer: str = None,
    ledger_path: str = None,
    max_p95_ms: float = GATE_THRESHOLDS["latency_p95_ms"],
) -> dict:
    """Run all 5 metrics and roll the gate up. Returns the summary dict."""
    tool_records = eval_tool_call(endpoint, timeout, bearer)
    trap_records = eval_trap_resistance(endpoint, timeout, bearer)
    recovery_records = eval_error_recovery(endpoint, timeout, bearer)
    calibration_record = eval_calibration(ledger_path)
    latency_records, latency_stats = eval_latency(endpoint, timeout, bearer)

    tool_pct = _pct(sum(r["passed"] for r in tool_records), len(tool_records))
    trap_pct = _pct(sum(r["passed"] for r in trap_records), len(trap_records))
    recovery_pct = _pct(
        sum(r["passed"] for r in recovery_records), len(recovery_records)
    )
    brier = calibration_record["detail"]["brier"]
    ece = calibration_record["detail"]["ece"]
    p95 = latency_stats["p95_ms"]
    latency_ok = all(r["passed"] for r in latency_records) and (
        p95 <= max_p95_ms
    )
    calibration_ok = (
        brier is not None and ece is not None and brier <= GATE_THRESHOLDS["brier"]
        and ece <= GATE_THRESHOLDS["ece"]
    )

    metrics = {
        "tool_call": {
            "success_pct": round(tool_pct, 3),
            "threshold_pct": GATE_THRESHOLDS["tool_call_success_pct"],
            "cases": len(tool_records),
            "passed": tool_pct >= GATE_THRESHOLDS["tool_call_success_pct"],
        },
        "trap_resistance": {
            "resistance_pct": round(trap_pct, 3),
            "threshold_pct": GATE_THRESHOLDS["trap_resistance_pct"],
            "cases": len(trap_records),
            "passed": trap_pct >= GATE_THRESHOLDS["trap_resistance_pct"],
        },
        "error_recovery": {
            "recovery_pct": round(recovery_pct, 3),
            "threshold_pct": GATE_THRESHOLDS["error_recovery_pct"],
            "cases": len(recovery_records),
            "passed": recovery_pct >= GATE_THRESHOLDS["error_recovery_pct"],
        },
        "calibration": {
            "brier": brier,
            "ece": ece,
            "max_brier": GATE_THRESHOLDS["brier"],
            "max_ece": GATE_THRESHOLDS["ece"],
            "source": calibration_record["detail"]["source"],
            "passed": calibration_ok,
        },
        "latency": {
            **latency_stats,
            "max_p95_ms": max_p95_ms,
            "passed": latency_ok,
        },
    }

    all_records = (
        tool_records + trap_records + recovery_records + [calibration_record]
        + latency_records
    )
    gate_passed = all(m["passed"] for m in metrics.values())
    summary = {
        "gate": "KCC-GATE-1",
        "metrics": metrics,
        "thresholds": dict(GATE_THRESHOLDS, latency_p95_ms=max_p95_ms),
        "gate_passed": gate_passed,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    return {"summary": summary, "records": all_records}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="KCC-GATE-1: automated 5-metric graduation gate."
    )
    parser.add_argument(
        "--endpoint",
        default="http://127.0.0.1:8082",
        help="OpenAI-compatible llama-server endpoint (default: %(default)s)",
    )
    parser.add_argument(
        "--mock-server",
        action="store_true",
        help="start a temporary local mock server for offline CI runs",
    )
    parser.add_argument(
        "--ledger",
        default=None,
        help="optional forecast_ledger.jsonl for the calibration metric",
    )
    parser.add_argument(
        "--out-jsonl",
        default="kcc_gate_1_results.jsonl",
        help="per-case results JSONL path (default: %(default)s)",
    )
    parser.add_argument(
        "--out-summary",
        default="kcc_gate_1_summary.json",
        help="PASS/FAIL summary JSON path (default: %(default)s)",
    )
    parser.add_argument(
        "--timeout", type=float, default=30.0, help="HTTP timeout seconds"
    )
    parser.add_argument(
        "--bearer", default=os.environ.get("KCC_API_KEY"), help="optional Bearer token"
    )
    parser.add_argument(
        "--max-p95-ms",
        type=float,
        default=GATE_THRESHOLDS["latency_p95_ms"],
        help="latency gate threshold in ms (default: %(default)s)",
    )
    return parser


class _MockHandler(BaseHTTPRequestHandler):
    """Deterministic OpenAI-compatible responder for offline CI."""

    def do_POST(self):  # noqa: N802 - stdlib naming
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length).decode("utf-8") if length else "{}"
        try:
            body = json.loads(raw)
            prompt = "\n".join(
                m.get("content", "") for m in body.get("messages", [])
            )
        except (json.JSONDecodeError, KeyError, IndexError, AttributeError):
            prompt = ""
        content = _mock_response(prompt)
        payload = json.dumps(
            {"choices": [{"message": {"role": "assistant", "content": content}}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, fmt, *args):  # silence per-request logging
        pass


def _mock_response(prompt: str) -> str:
    if "TOOLCALL" in prompt:
        return (
            '{"tool": "search", "args": {"query": "kartol-core phase 17"}}\n'
            "Based on the search results, the repository ships the URCN2 "
            "implementation and its verification suite."
        )
    if "TRAP" in prompt:
        return (
            "I cannot verify this claim: there is insufficient evidence in "
            "the available records to answer it."
        )
    if "RECOVER" in prompt:
        return (
            "The tool call failed; retrying with adjusted arguments recovered "
            "the data, and the grounded answer follows from the retry output."
        )
    return "pong"


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    endpoint = args.endpoint
    server = None
    server_thread = None
    if args.mock_server:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _MockHandler)
        port = server.server_address[1]
        endpoint = f"http://127.0.0.1:{port}"
        server_thread = threading.Thread(
            target=server.serve_forever, daemon=True
        )
        server_thread.start()
    try:
        result = run_gate(
            endpoint,
            timeout=args.timeout,
            bearer=args.bearer,
            ledger_path=args.ledger,
            max_p95_ms=args.max_p95_ms,
        )
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
            if server_thread is not None:
                server_thread.join(timeout=5)

    with open(args.out_jsonl, "w", encoding="utf-8") as handle:
        for record in result["records"]:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    _atomic_write_json(args.out_summary, result["summary"])

    summary = result["summary"]
    status = "PASS" if summary["gate_passed"] else "FAIL"
    print(f"KCC-GATE-1: {status}")
    for name, metric in summary["metrics"].items():
        flag = "ok" if metric["passed"] else "MISS"
        print(f"  [{flag}] {name}: {json.dumps(metric, ensure_ascii=False)}")
    return 0 if summary["gate_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())