"""Reproducibility checks that do not require the private receiver banks."""
import json
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "v4_recovery/evaluation"
sys.path.insert(0, str(EVAL))
import static_replay as replay


class ProtocolTests(unittest.TestCase):
    def test_persistence_grid_and_legacy_alias(self):
        check = replay.C.validate_persistence
        check(replay.C.P)
        for name in ("tau_external_us", "external_tau_us"):
            check({name: [250, 8000, 2000]})
            for bad in (None, True, [], [250, 2000], [250, 250, 8000],
                        [250, 2000, 8000, 8000], [250, 2000, 8001], ["250", 2000, 8000]):
                with self.subTest(key=name, values=bad), self.assertRaises(ValueError):
                    check({name: bad})
        with self.assertRaises(ValueError):
            check({})
        with self.assertRaises(ValueError):
            check({"external_tau_us": [250], "tau_external_us": [250, 2000, 8000]})

    def test_static_specification(self):
        original = json.loads((EVAL / "protocol_original.json").read_bytes())
        current = json.loads((EVAL / "protocol.json").read_bytes())
        self.assertTrue(original["frozen_before_results"])
        self.assertFalse(current["frozen_before_results"])
        for key in original.keys() - {"policies", "static_decisions", "frozen_before_results"}:
            self.assertEqual(original[key], current[key])
        self.assertEqual(current["static_figure"]["panel_a"], original["policies"])
        replay.validate_selectors(current)
        with self.assertRaises(ValueError):
            replay.validate_selectors(original)
        with self.assertRaises(ValueError):
            replay.validate_selectors(dict(current, policies=list(reversed(replay.POL))))

    def test_selector_row_identity_and_feasibility(self):
        # Three starts: full passes, reduced only, and no feasible map.
        ind = np.full((38, 3), 2 * replay.EPS)
        ordered = ind.copy()
        ind[0, 0] = ordered[0, 0] = 0
        ind[36, :2] = .9 * replay.EPS
        ind[2, :2] = ordered[3, :2] = .5 * replay.EPS
        selected = replay.select(ind, ordered, 36)
        self.assertEqual(dict(zip(replay.POL, selected.tolist(), strict=True)), {
            "B0": [0, 0, 0], "B1": [0, 36, -1], "B2": [0, 2, -1], "B3": [0, 3, -1],
            "B1-K36": [36, 36, 36], "B2-K36": [2, 2, 1], "B3-K36": [3, 3, 1]})

    def test_static_evidence(self):
        rows = pd.read_csv(EVAL / "static_summary.csv")
        self.assertEqual(len(rows), 56)
        self.assertTrue(rows.n_starts.eq(65536).all())
        self.assertTrue((rows.unavailable + rows.n_full + rows.n_reduced).eq(rows.n_starts).all())
        self.assertTrue(rows.held_common_pass.le(rows.n_starts - rows.unavailable).all())
        for _, group in rows.groupby(["gate", "horizon"]):
            self.assertEqual(tuple(group.policy), replay.POL)
        pairs = pd.read_csv(EVAL / "static_same_map_replay.csv")
        self.assertEqual(len(pairs), 97)
        self.assertFalse(pairs.duplicated(["start", "map"]).any())
        self.assertEqual(set(pairs.start), set(replay.STARTS))
        self.assertEqual(((pairs["map"] == 36) & (pairs.policy_count == 1)).sum(), 30)
        saved = json.loads((EVAL / "static_same_map_mae.json").read_bytes())
        for column, value in saved["MAE_ppm"].items():
            self.assertAlmostEqual(abs(pairs[column] - pairs.held_replay_ppm).mean(), value, places=11)


if __name__ == "__main__":
    unittest.main()
