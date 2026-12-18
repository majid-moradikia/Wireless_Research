"""Run from the checkout with PYTHONPATH=src python scripts/stage24_25/test_erlang.py."""

import json
import unittest
from pathlib import Path

import numpy as np
from scipy.linalg import expm, expm_frechet
from scipy.stats import poisson

from afh.phy import Radio
from erlang import _occupancy_measure, gamma_forward

ROOT = Path(__file__).resolve().parents[2]
# Independently construct the generator from the two requested mean dwell times.
IDLE, ON = 20000., 2000. / .9
GEN = np.array([[-1/IDLE, 1/IDLE, 0], [0, -2/ON, 2/ON], [2/ON, 0, -2/ON]])
REWARD = np.diag([0., 1., 1.])
TRANSITION = expm(1000 * GEN)
REMAINDER = expm(440 * GEN)


def _radio(phase=0):
    cfg = json.loads((ROOT / "configs/pilot.json").read_text(encoding="utf-8"))
    cfg["link"]["second_path_phase_rad"] += phase * np.pi / 2
    return cfg["ble"], Radio(cfg, ROOT / "data/fixtures")


class ErlangTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ble, cls.radio = _radio()
        cls.prior, cls.forward = gamma_forward(cls.ble, cls.radio)
        cls.x, cls.measure = _occupancy_measure(cls.radio)

    def test_exact_transition_and_endpoint_atoms(self):
        np.testing.assert_array_equal(self.prior, [.9, .05, .05])
        np.testing.assert_allclose(self.prior @ TRANSITION, self.prior, rtol=0, atol=1e-15)
        np.testing.assert_allclose(self.measure.sum(0), TRANSITION, rtol=0, atol=1e-14)
        self.assertTrue((self.measure >= 0).all())
        self.assertLess(poisson.sf(16, 560 * 2 / ON), 1.53e-20)
        # No exit from OFF, or no exit from the two-state ON set, throughout DATA.
        off, on = np.zeros((3, 3)), np.zeros((3, 3))
        off[0, 0] = np.exp(-560 / IDLE)
        on[1:, 1:] = expm(560 * GEN[1:, 1:])
        np.testing.assert_array_equal(self.x[[0, -1]], [0., 1.])
        np.testing.assert_allclose(self.measure[0], off @ REMAINDER, rtol=0, atol=1e-15)
        np.testing.assert_allclose(self.measure[-1], on @ REMAINDER, rtol=0, atol=1e-15)

    def test_joint_mean_and_laplace_transform(self):
        # Feynman–Kac gives E[exp(-s X) 1{Z(1000)=j} | Z(0)=i].
        # Its derivative at zero independently checks the joint first moment.
        mean = np.einsum("x,xij->ij", self.x, self.measure)
        exact = expm_frechet(560 * GEN, REWARD, compute_expm=False) @ REMAINDER
        np.testing.assert_allclose(mean, exact, rtol=0, atol=1e-14)
        self.assertAlmostEqual((self.prior @ mean).sum(), .1, places=14)
        for s in (.1, 1., 25.):
            got = np.einsum("x,xij->ij", np.exp(-s * self.x), self.measure)
            expected = expm(560 * GEN - s * REWARD) @ REMAINDER
            np.testing.assert_allclose(got, expected, rtol=0, atol=1e-14)

    def test_per_bounds_and_uncoupled_channels(self):
        self.assertEqual(self.forward.shape, (37, 3, 3))
        k = np.arange(37)
        low = self.radio.eval(k, 0., 0., 0.)[2]
        high = self.radio.eval(k, 1., 0., 0.)[2]
        self.assertTrue((self.forward >= low[:, None, None] * TRANSITION - 1e-14).all())
        self.assertTrue((self.forward <= high[:, None, None] * TRANSITION + 1e-14).all())
        quiet = k[self.radio.ext_e == 0]
        np.testing.assert_allclose(self.forward[quiet], low[quiet, None, None] * TRANSITION,
                                   rtol=0, atol=1e-14)
        # With no coupling, the deadline miss reduces to a product of marginal errors.
        state = self.prior
        for hop in quiet[:4]:
            state = state @ self.forward[hop]
        np.testing.assert_allclose(state, self.prior * np.prod(low[quiet[:4]]), rtol=1e-12, atol=0)

    def test_convergence_all_channel_phases(self):
        for phase in range(4):
            ble, radio = _radio(phase) if phase else (self.ble, self.radio)
            prior, base = gamma_forward(ble, radio)
            _, refined = gamma_forward(ble, radio, order=32, max_jumps=24)
            np.testing.assert_allclose(base, refined, rtol=0, atol=2e-14)
            np.testing.assert_allclose((prior @ base).sum(-1), (prior @ refined).sum(-1),
                                       rtol=0, atol=2e-14)


if __name__ == "__main__":
    unittest.main()
