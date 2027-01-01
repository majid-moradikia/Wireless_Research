"""Regression checks for the V4 gate boundary and cross-condition pairing."""
import contextlib
import copy
from hashlib import sha256
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1] / "v4_recovery/evaluation"
sys.path.insert(0, str(HERE))
import activation_diagnostics as diag

SUMMARY = HERE / "adaptive_summary.csv"


def synthetic_histories():
    """Construct test inputs with a known paired contrast, never study evidence."""
    rows = []
    for j in range(32):
        x = float(40 + j)
        rows.extend([("switch_current", "B5-R", j, x),
                     ("switch_delayed", "B5-R", j, x + 2 * j),
                     ("switch_delayed", "B2-A", j, 300.)])
    return pd.DataFrame(rows, columns=["case", "policy", "j", "risk_ppm"])


class ActivationTests(unittest.TestCase):
    def setUp(self):
        self.summary = pd.read_csv(SUMMARY, float_precision="round_trip")

    def test_switch_exactly_at_activation_and_multiple_switches(self):
        # Each assessment counts at most once. A return to the previous state
        # is detectable even when the first and last labels are identical.
        gate = np.array([[1, 1, 1, 1, 1, 0, 0],
                         [0, 0, 1, 0, 0, 0, 0],
                         [0, 0, 0, 0, 0, 0, 1],
                         [0, 0, 0, 0, 1, 1, 1]], dtype=np.uint8)
        old, new = diag.lag_flags(gate, np.array([0]), 5)
        np.testing.assert_array_equal(old[:, 0], [False, True, False, True])
        np.testing.assert_array_equal(new[:, 0], [True, True, False, True])
        with self.assertRaises(ValueError):
            diag.lag_flags(gate, np.array([2]), 5)

    def test_legacy_gate_schedule_unchanged(self):
        s2 = diag.regimes(6000)[2] & 1
        actual, shifts = diag.switching_gates(s2, 32, 41052399)
        for j in range(32):
            rng = np.random.default_rng(np.random.SeedSequence([41052399, j, 2501]))
            shift = rng.integers(0, 200)
            self.assertEqual(shift, shifts[j])
            np.testing.assert_array_equal(actual[j], s2[(np.arange(6000)+shift) % 200])
        np.testing.assert_array_equal(actual[2, 50:56], [1, 1, 1, 1, 1, 0])

    def test_summary_only_export(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            out = Path(tmp) / "public"
            diag.export(SUMMARY, out)
            path = out / "activation_diagnostics.json"
            data = json.loads(path.read_bytes())
            self.assertEqual(data["summary_sha256"], sha256(SUMMARY.read_bytes()).hexdigest())
            self.assertIsNone(data["paired_statistics"])
            self.assertFalse((out / "observation_delay_pairs.csv").exists())
            with self.assertRaisesRegex(ValueError, "session provenance"):
                diag.check(SUMMARY, out)
            self.assertAlmostEqual(data["delayed_minus_current_ppm"], 12.0276513001348)
            for case in diag.CASES:
                self.assertEqual(data["physical_gate_by_case"][case], {
                    "assessments": 3840, "lag_gate_total": 180,
                    "lag_gate_total_through_activation": 210})
            self.assertEqual(data["additional_assessments_in_each_case"], [
                dict(j=2, phase_advance=72, ticks=list(range(50, 6000, 200)))])
            with self.assertRaises(FileExistsError):
                diag.export(SUMMARY, out)

    def test_gate_mismatch_in_one_case_is_rejected(self):
        sel = self.summary.case.eq("switch_delayed") & self.summary.policy.eq("B2-A")
        self.summary.loc[sel, "lag_gate_total"] = 210
        with self.assertRaisesRegex(ValueError, "switch_delayed"):
            diag.diagnostics(self.summary)

    def test_released_compact_evidence(self):
        with contextlib.redirect_stdout(io.StringIO()):
            diag.check(SUMMARY, HERE / "activation_v1")

    def export_fixture(self, root):
        rows = synthetic_histories().sample(frac=1, random_state=3)
        for case in diag.CASES:
            match = self.summary.case.eq(case) & self.summary.policy.eq("B5-R")
            self.summary.loc[match, "mean_risk_ppm"] = rows.loc[
                rows.case.eq(case) & rows.policy.eq("B5-R"), "risk_ppm"].mean()
        rows.to_csv(root / "test_sessions.csv", index=False)
        self.summary.to_csv(root / "test_summary.csv", index=False)
        out = root / "paired"
        diag.export(root / "test_summary.csv", out, root / "test_sessions.csv")
        return root / "test_summary.csv", out

    def test_paired_export_joins_shuffled_sessions_by_history(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            summary, out = self.export_fixture(Path(tmp))
            diag.check(summary, out)
            pairs = pd.read_csv(out / "observation_delay_pairs.csv")
            info = json.loads((out / "activation_diagnostics.json").read_bytes())
            values = info["paired_statistics"]
            np.testing.assert_array_equal(pairs.j, np.arange(32))
            np.testing.assert_array_equal(pairs.delta_ppm, 2 * np.arange(32))
            self.assertEqual(values["df"], 31)
            self.assertEqual(values["mean_ppm"], 31.)
            # Paired differences 0, 2, ..., 62 have sample variance 352.
            self.assertAlmostEqual(values["se_ppm"], np.sqrt(11))
            radius = 2.0395134464 * np.sqrt(11)
            np.testing.assert_allclose(values["history_only_95_ppm"], [31-radius, 31+radius])

    def test_compact_check_validates_all_scenario_counts_and_statistics(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            summary, out = self.export_fixture(Path(tmp))
            report = out / "activation_diagnostics.json"
            info = json.loads(report.read_bytes())
            # Independent full replays may have a different session digest.
            info["sessions_sha256"] = "f" * 64
            report.write_text(json.dumps(info), encoding="utf8")
            diag.check(summary, out)
            errors = [
                (("summary_sha256",), "0" * 64),
                (("sessions_sha256",), "g" * 64),
                (("physical_gate_by_case", "switch_current", "lag_gate_total"), 210),
                (("physical_gate_by_case", "switch_delayed", "lag_gate_total_through_activation"), 180),
                (("additional_assessments_in_each_case", 0, "j"), 3),
                (("paired_statistics", "n_pairs"), 31),
                (("paired_statistics", "df"), 32),
                (("paired_statistics", "mean_ppm"), -31),
                (("paired_statistics", "se_ppm"), 0),
                (("paired_statistics", "history_only_95_ppm", 0), 0),
                (("paired_statistics", "history_only_95_ppm", 1), 0),
            ]
            for keys, wrong in errors:
                changed = copy.deepcopy(info)
                obj = changed
                for key in keys[:-1]:
                    obj = obj[key]
                obj[keys[-1]] = wrong
                report.write_text(json.dumps(changed), encoding="utf8")
                with self.subTest(keys=keys), self.assertRaises(ValueError):
                    diag.check(summary, out)
            # Even a matching digest must not hide an incorrect non-switched count.
            self.summary.loc[0, "gate_windows_total"] += 1
            self.summary.to_csv(summary, index=False)
            info["summary_sha256"] = sha256(summary.read_bytes()).hexdigest()
            report.write_text(json.dumps(info), encoding="utf8")
            with self.assertRaisesRegex(ValueError, "S0 gate_windows_total"):
                diag.check(summary, out)

    def test_compact_check_rejects_invalid_histories_and_risks(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            summary, out = self.export_fixture(Path(tmp))
            path = out / "observation_delay_pairs.csv"
            pairs = pd.read_csv(path)
            invalid = [
                pairs.iloc[::-1], pairs.iloc[1:], pairs.assign(j=0),
                pairs.assign(delta_ppm=-pairs.delta_ppm),
                pairs.assign(switch_current_ppm=np.inf),
                pairs.assign(switch_current_ppm=pairs.switch_current_ppm+1,
                             switch_delayed_ppm=pairs.switch_delayed_ppm+1),
            ]
            for index, changed in enumerate(invalid):
                changed.to_csv(path, index=False)
                with self.subTest(index=index), self.assertRaises(ValueError):
                    diag.check(summary, out)

    def test_invalid_pairs_and_incompatible_summaries_fail(self):
        rows = synthetic_histories()
        means = dict(switch_current=55.5, switch_delayed=86.5)
        problems = [pd.concat([rows, rows.iloc[[0]]]), rows.iloc[1:],
                    rows.assign(j=rows.j + 1),
                    rows.assign(risk_ppm=rows.risk_ppm.mask(rows.index == 0, np.nan))]
        for table in problems:
            with self.assertRaises(ValueError):
                diag.paired_delay(table, means)
        with self.assertRaisesRegex(ValueError, "disagrees"):
            diag.paired_delay(rows, dict(means, switch_delayed=90.))


if __name__ == "__main__":
    unittest.main()
