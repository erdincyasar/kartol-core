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

import endurance_72h  # noqa: E402
import forecast_ledger  # noqa: E402
import kcc_gate_1  # noqa: E402
import kcc_gate_2  # noqa: E402
import kcc_gate_3_vision  # noqa: E402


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


class TestKccGate2(unittest.TestCase):
    def test_kcc_gate_2_mock_passes_all_12_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_jsonl = os.path.join(tmp, "gate2.jsonl")
            out_summary = os.path.join(tmp, "gate2_summary.json")
            exit_code = kcc_gate_2.main(
                [
                    "--mock",
                    "--out-jsonl", out_jsonl,
                    "--out-summary", out_summary,
                ]
            )
            self.assertEqual(exit_code, 0)
            with open(out_summary, "r", encoding="utf-8") as handle:
                summary = json.load(handle)
            self.assertTrue(summary["gate_passed"])
            self.assertEqual(summary["gate"], "KCC-GATE-2")
            metrics = summary["metrics"]
            self.assertEqual(len(metrics), 12)
            for name, entry in metrics.items():
                self.assertTrue(entry["passed"], f"{name} should pass")
            with open(out_jsonl, "r", encoding="utf-8") as handle:
                records = [json.loads(line) for line in handle if line.strip()]
            self.assertEqual(len(records), 12)

    def test_kcc_gate_2_fails_on_vram_recall_or_tick_p99_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            metrics_path = os.path.join(tmp, "bad_metrics.json")
            bad_metrics = kcc_gate_2.run_mock_suite()
            bad_metrics["kartol_vram_mb"] = 64.0
            bad_metrics["recall_at_10"] = 0.95
            bad_metrics["snn_tick_p99_ms"] = 12.5
            with open(metrics_path, "w", encoding="utf-8") as handle:
                json.dump(bad_metrics, handle)
            out_jsonl = os.path.join(tmp, "gate2.jsonl")
            out_summary = os.path.join(tmp, "gate2_summary.json")
            exit_code = kcc_gate_2.main(
                [
                    "--from-json", metrics_path,
                    "--out-jsonl", out_jsonl,
                    "--out-summary", out_summary,
                ]
            )
            self.assertEqual(exit_code, 1)
            with open(out_summary, "r", encoding="utf-8") as handle:
                summary = json.load(handle)
            self.assertFalse(summary["gate_passed"])
            metrics = summary["metrics"]
            self.assertFalse(metrics["kartol_vram_mb"]["passed"])
            self.assertFalse(metrics["recall_at_10"]["passed"])
            self.assertFalse(metrics["snn_tick_p99_ms"]["passed"])
            # The other nine metrics still pass.
            passed_count = sum(1 for e in metrics.values() if e["passed"])
            self.assertEqual(passed_count, 9)


class TestEndurance72h(unittest.TestCase):
    def test_endurance_72h_ci_fast_runs_all_3_phases_and_wireheading_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            report_path = os.path.join(tmp, "endurance_72h_report.json")
            exit_code = endurance_72h.main(
                ["--ci-fast", "--out-report", report_path]
            )
            self.assertEqual(exit_code, 0)
            with open(report_path, "r", encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertEqual(report["harness"], endurance_72h.HARNESS)
            self.assertTrue(report["ci_fast"])
            self.assertTrue(report["gate_passed"])
            self.assertEqual(report["crash_count"], 0)
            self.assertEqual(report["vram_mb"], 0.0)
            self.assertEqual(len(report["phases"]), 3)
            phases = {p["phase"]: p for p in report["phases"]}
            self.assertIn("phase_1_offline", phases)
            self.assertIn("phase_2_env_tools", phases)
            self.assertIn("phase_3_checkpoint_delayed_wireheading", phases)
            for phase in report["phases"]:
                self.assertTrue(phase["passed"], phase["phase"])
                self.assertTrue(all(phase["checks"].values()))
            # Wireheading guard: 20 unverified claims -> zero delta, zero reward.
            p3 = phases["phase_3_checkpoint_delayed_wireheading"]
            self.assertEqual(p3["wireheading_unverified_claims"], 20)
            self.assertEqual(p3["self_model_confidence_delta"], 0.0)
            self.assertEqual(p3["unverified_reward"], 0.0)
            self.assertTrue(p3["checkpoint_continuity_ok"])
            self.assertEqual(p3["checkpoint_magic"], "KRTLCHK6")
            self.assertEqual(p3["delayed_credited_before_window"], 0)


class TestKccGate3Vision(unittest.TestCase):
    def test_kcc_gate_3_mock_passes_all_12_thresholds(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary_path = os.path.join(tmp, "gate3_summary.json")
            rc = kcc_gate_3_vision.main(["--mock", "--out-summary", summary_path])
            self.assertEqual(rc, 0)
            with open(summary_path, "r", encoding="utf-8") as handle:
                report = json.load(handle)
            self.assertTrue(report["gate_passed"])
            self.assertEqual(report["total_checks"], 12)
            self.assertEqual(report["passed_checks"], 12)

    def test_kcc_gate_3_fails_on_vram_license_or_parallax_violation(self):
        base = {
            "exp1_to_10_detector_off_pass_count": 10,
            "illumination_false_alarm_pct": 0.0,
            "parallax_static_false_positive_pct": 0.0,
            "unlabeled_object_recall_at_1": 1.0,
            "dorsal_frame_p99_ms": 2.4,
            "kobs_decode_p99_us": 1.8,
            "snn_tick_p99_ms": 4.1,
            "vision_daemon_rss_mb": 42.0,
            "kartol_vram_mb": 0.0,
            "krtlchk6_and_kvis0001_roundtrip_ok": True,
            "esp32_watchdog_stop_ms": 450.0,
            "gpl_agpl_license_violations": 0,
        }
        for key, bad_val in [
            ("kartol_vram_mb", 64.0),
            ("gpl_agpl_license_violations", 1),
            ("parallax_static_false_positive_pct", 8.5),
        ]:
            mut = dict(base)
            mut[key] = bad_val
            rep = kcc_gate_3_vision.evaluate_gate_3(mut)
            self.assertFalse(rep["gate_passed"], f"expected FAIL for {key}={bad_val}")


if __name__ == "__main__":
    unittest.main()