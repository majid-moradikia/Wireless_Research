"""Run from the checkout with PYTHONPATH=src python scripts/stage24_25/test_traffic.py."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from unittest.mock import Mock, call

import numpy as np

from afh.reliability import enumerate_outcome
from traffic import _gamma_intervals, _lag_transitions, draws, evaluate, gate_labels

ROOT = Path(__file__).resolve().parents[2]
BLE = json.loads((ROOT / "configs/pilot.json").read_text(encoding="utf-8"))["ble"]
MASTER = 25012411


class TrafficTests(unittest.TestCase):
    def test_static_stage23(self):
        # Frozen hashes of the actual outputs of run23.radio_draws(ble, tau, 3, 23012027).
        reference = {
            250: "ec7c26d24d640024654a0a1e4da4d627bfc97387acd5d1d392676c9bf53a7c27",
            2000: "e685b2bd2eb98eb12efebf446f29d1ae5b04b75c2f718f631683fb5c7ea4e440",
            8000: "88ae5ef7588ea8b8f623b0ca48b846402e3551342e0e21a36b0b523d04e7ba94",
        }
        for tau, digest in reference.items():
            labels, busy, uniforms, meta = draws(BLE, 3, 23012027, tau)
            np.testing.assert_array_equal(labels, np.full(6000, 3, np.uint8), strict=True)
            self.assertEqual(sha256(busy.astype("<f8").tobytes()).hexdigest(), digest)
            self.assertEqual(sha256(uniforms.astype("<f8").tobytes()).hexdigest(),
                             "8d17e90b1090c5830a9fd454b205f562a9180f0e375c450ce2c1f027fd1ea9fa")
            self.assertEqual(meta["lag_transitions"], 0)

    def test_stationary_residual_and_censoring(self):
        rng = Mock()
        rng.random.side_effect = [.01, .25]
        rng.gamma.side_effect = [40., 100.]
        rng.exponential.return_value = 20.
        spans = _gamma_intervals(rng, .1, 1800, 75)
        self.assertEqual(rng.gamma.call_args_list, [call(3, 1000.), call(2, 1000.)])
        rng.exponential.assert_called_once_with(18000.)
        np.testing.assert_array_equal(spans, [[0., 10.], [30., 75.]])

    def test_stressor_pairing(self):
        _, base, uniforms, m = draws(BLE, 2, MASTER)
        for options in (dict(dynamic=True), dict(law="gamma"), dict(pi=.25)):
            labels, busy, u, meta = draws(BLE, 2, MASTER, **options)
            np.testing.assert_array_equal(uniforms, u)
            self.assertEqual(meta["collocated_sha256"], m["collocated_sha256"])
            if options.get("dynamic"):
                self.assertEqual(meta["external_sha256"], m["external_sha256"])
                np.testing.assert_array_equal(labels[:5], [0, 1, 1, 1, 1])
                self.assertEqual(meta["lag_transitions"], 30)
                np.testing.assert_array_equal(busy[:2], base[:2] * (labels & 1)[:, None])
                np.testing.assert_array_equal(busy[2], base[2] * (labels >> 1)[:, None])
            else:
                np.testing.assert_array_equal(busy[2], base[2])
                self.assertNotEqual(meta["external_sha256"], m["external_sha256"])
                self.assertAlmostEqual(meta["external_occupancy"], options.get("pi", .1), delta=.01)
                if options.get("law") == "gamma":
                    self.assertAlmostEqual(meta["external_theory_lag1ms"], .555048091, places=8)
                    self.assertAlmostEqual(meta["external_sampled_lag1ms"], .55505, delta=.03)

    def test_lag_boundaries_and_full_design(self):
        for offset in range(6):
            labels = np.zeros(100, np.uint8)
            labels[50 + offset:] = 1
            self.assertEqual(_lag_transitions(labels), int(0 < offset < 5))
        labels[1:4] = 2  # local gate changes only
        self.assertEqual(_lag_transitions(labels), 0)
        affected = []
        for j in range(32):
            labels, shift = gate_labels(j, MASTER, True)
            t = (np.arange(6000) + shift) % 200
            external = (t >= 37) & (t < 127)
            local = (t >= 83) & (t < 169)
            np.testing.assert_array_equal(labels, external + 2 * local)
            changes = np.flatnonzero(np.diff(external)) + 1
            count = sum(0 < k % 50 < 5 for k in changes)
            self.assertEqual(_lag_transitions(labels), count)
            if count:
                affected.append(j)
        self.assertEqual(affected, [2, 3, 14, 21, 23, 25])


class PacketTests(unittest.TestCase):
    def test_independent_tree_and_sampled_history(self):
        # Three deterministic paths and one probabilistic path, repeated 1500 times.
        d = np.array([[1., 1., 1., 1.], [0., 0., 0., 0.], [0., 1., 1., 1.], [.6, .2, .4, .9]])
        a = np.array([[0., 0., 0., 0.], [1., 1., 1., 1.], [1., 0., 1., 1.], [.7, .8, .5, .1]])
        radio = Mock()
        radio.eval.return_value = (None, None, np.tile(d, (1500, 1)), np.tile(a, (1500, 1)))
        busy = np.zeros((3, 6000, 4))
        uniform = np.full_like(busy, .35)
        risk, got = evaluate(radio, np.zeros((6000, 4), int), busy, uniform)
        ref = np.array([enumerate_outcome(x, y).as_array() for x, y in zip(d, a)])
        np.testing.assert_allclose(risk, np.tile(ref[:, 0], 1500))
        u, r, _, data, dup, response = ref.mean(axis=0)
        for key, expected in dict(data=data, dup=dup, response=response, unconfirmed=u + r,
                                  received_unconfirmed=r).items():
            self.assertAlmostEqual(got[key], expected, places=11)
        # U despite NAKs, R despite repeats, C on a corrupt duplicate, C on the last reply.
        self.assertEqual(got["miss_count"], 1500)
        self.assertEqual(got["actual_received_unconfirmed"], 1500)
        self.assertEqual(got["actual_unconfirmed"], 3000)
        self.assertEqual(got["actual_data"], (4 + 4 + 2 + 4) / 4)
        self.assertEqual(got["actual_dup"], (0 + 3 + 1 + 2) / 4)


if __name__ == "__main__":
    unittest.main()
