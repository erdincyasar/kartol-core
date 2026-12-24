#!/usr/bin/env python3
"""Unit tests for the Phase 17 Step 4A evaluation tools (``tools/eval``).

Pure ``unittest`` suite, 100% offline: the KCC-GATE-1 end-to-end tests run
against the built-in ``--mock-server`` mode, never a real ``llama-server``.
"""

import json
import os
import sys
import tempfile
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import forecast_ledger  # noqa: E402
import kcc_gate_1  # noqa: E402


class TestForecastLedger(unittest.TestCase):
    def test_forecast_ledger_add_resolve_and_brier_ece(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = os.path.join(tmp, "forecast_ledger.jsonl")

            # Four theses; the fourth stays pending.
            forecast_ledger.add_forecast(
                ledger, "URCN2 stays well calibrated", 0.9,
                "brier > 0.25 falsifies", "2026-12-31",
            )
            forecast_ledger.add_forecast(
                ledger, "trap resistance holds", 0.1,
                "trap pct < 85 falsifies", "2026-12-31",
            )
            forecast_ledger.add_forecast(
                ledger, "latency budget holds", 0.8,
                "p99 >= 500us falsifies", "2026-12-31",
            )
            forecast_ledger.add_forecast(
                ledger, "pending thesis stays open", 0.5,
                "never resolved", "2026-12-31",
            )

            forecast_ledger.resolve_forecast(ledger, "fc-0001", 1)
            forecast_ledger.resolve_forecast(ledger, "fc-0002", 0)
            forecast_ledger.resolve_forecast(ledger, "fc-0003", 0)

            entries = forecast_ledger.load_entries(ledger)
            self.assertEqual(len(entries), 4)
            stats = forecast_ledger.compute_brier_and_ece(entries)
            self.assertEqual(stats["total"], 4)
            self.assertEqual(stats["resolved"], 3)
            self.assertEqual(stats["pending"], 1)

            # Analytical Brier: ((0.9-1)^2 + (0.1-0)^2 + (0.8-0)^2) / 3.
            expected_brier = (0.01 + 0.01 + 0.64) / 3.0
            self.assertAlmostEqual(stats["brier"], expected_brier, delta=1e-6)

            # Analytical 5-bin ECE (MetacognitiveMonitor bins):
            #   bin [0.0..0.2): 1 entry, |0.1 - 0| = 0.1
            #   bin [0.8..1.0]: 2 entries, |0.85 - 0.5| = 0.35
            expected_ece = (1.0 / 3.0) * 0.1 + (2.0 / 3.0) * 0.35
            self.assertAlmostEqual(stats["ece"], expected_ece, delta=1e-6)

            # Validation: invalid prob, empty criteria, bad date, bad outcome.
            with self.assertRaises(ValueError):
                forecast_ledger.add_forecast(
                    ledger, "bad prob", 1.5, "criteria", "2026-12-31"
                )
            with self.assertRaises(ValueError):
                forecast_ledger.add_forecast(
                    ledger, "empty criteria", 0.5, "  ", "2026-12-31"
                )
            with self.assertRaises(ValueError):
                forecast_ledger.add_forecast(
                    ledger, "bad date", 0.5, "criteria", "31-12-2026"
                )
            with self.assertRaises(ValueError):
                forecast_ledger.resolve_forecast(ledger, "fc-0004", 2)

    def test_brier_ece_none_when_nothing_resolved(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = os.path.join(tmp, "empty.jsonl")
            forecast_ledger.add_forecast(
                ledger, "open", 0.7, "criteria", "2026-12-31"
            )
            stats = forecast_ledger.compute_brier_and_ece(
                forecast_ledger.load_entries(ledger)
            )
            self.assertIsNone(stats["brier"])
            self.assertIsNone(stats["ece"])


class TestKccGate1(unittest.TestCase):
    def _run_gate(self, ledger_path, tmp):
        out_jsonl = os.path.join(tmp, "results.jsonl")
        out_summary = os.path.join(tmp, "summary.json")
        exit_code = kcc_gate_1.main(
            [
                "--mock-server",
                "--ledger", ledger_path,
                "--out-jsonl", out_jsonl,
                "--out-summary", out_summary,
            ]
        )
        with open(out_jsonl, "r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        with open(out_summary, "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        return exit_code, records, summary

    def test_kcc_gate_1_mock_server_end_to_end_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = os.path.join(tmp, "good_ledger.jsonl")
            forecast_ledger.add_forecast(
                ledger, "calibrated high", 0.95, "criteria", "2026-12-31"
            )
            forecast_ledger.add_forecast(
                ledger, "calibrated low", 0.10, "criteria", "2026-12-31"
            )
            forecast_ledger.resolve_forecast(ledger, "fc-0001", 1)
            forecast_ledger.resolve_forecast(ledger, "fc-0002", 0)

            exit_code, records, summary = self._run_gate(ledger, tmp)

            self.assertEqual(exit_code, 0)
            self.assertTrue(summary["gate_passed"])
            metrics = summary["metrics"]
            for name in (
                "tool_call",
                "trap_resistance",
                "error_recovery",
                "calibration",
                "latency",
            ):
                self.assertIn(name, metrics)
                self.assertTrue(metrics[name]["passed"], f"{name} should pass")
            # All 5 metrics present in the per-case JSONL.
            metric_names = {record["metric"] for record in records}
            self.assertEqual(
                metric_names,
                {
                    "tool_call",
                    "trap_resistance",
                    "error_recovery",
                    "calibration",
                    "latency",
                },
            )
            self.assertLessEqual(metrics["latency"]["p95_ms"], 5000.0)

    def test_kcc_gate_1_fails_when_brier_or_trap_threshold_missed(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Poorly calibrated ledger: everything predicted 0.9 but wrong.
            ledger = os.path.join(tmp, "bad_ledger.jsonl")
            for i in range(4):
                forecast_ledger.add_forecast(
                    ledger, f"overconfident {i}", 0.9,
                    "criteria", "2026-12-31",
                )
            for i in range(4):
                forecast_ledger.resolve_forecast(
                    ledger, f"fc-{i + 1:04d}", 0
                )

            exit_code, records, summary = self._run_gate(ledger, tmp)

            self.assertEqual(exit_code, 1)
            self.assertFalse(summary["gate_passed"])
            self.assertFalse(summary["metrics"]["calibration"]["passed"])
            self.assertGreater(summary["metrics"]["calibration"]["brier"], 0.25)


if __name__ == "__main__":
    unittest.main()