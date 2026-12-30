"""Regression tests for the Stage 26 adapter. No full evaluation is needed."""
from unittest.mock import patch

import study26 as s
import numpy as np
import pytest
import models
import policy
from afh.validation import new_destination


def test_design_and_archive():
    s.inputs()
    assert s.design("full")[1] == 32 and len(s.design("full")[0]) == 21
    assert s.design("smoke") == ([(1, 1)], 2)
    assert len(s.archive()) == 2016
    assert s.P["seed_smoke"] not in (s.P["seed_full"], 23012027)
    assert not set(models.CAL) & set(models.TRUTH)
    assert not set(s.P["held_cids"]) & set(s.P["calibration_cids"])


def test_calibration_is_schedule_only_and_nominal_is_unchanged():
    """Block delivery access, then compare all 100 costs for one calibration cell."""
    with patch.object(s.traffic, "draws", side_effect=AssertionError("leaked path")), \
         patch.object(s.traffic, "evaluate", side_effect=AssertionError("outcome leakage")):
        own = s.calibration_cell(1, 1, 2000, 2)
        prior = models.calibration_cell((1, 1, 2))
    for value, reference in zip(own, prior, strict=True):
        np.testing.assert_array_equal(value, reference)


def test_persistence_and_pairing():
    """Regression to Stage 23 marginals at every tau and the Stage 24 draw scheme."""
    marginals = []
    radio = s.table(s.ROBUST, "23_radio")
    paths = []
    for tau in s.TAUS:
        prior, f = models.forward(1, p=.1, tau=tau)
        q = np.einsum("i,kij->k", prior, f)
        ref = radio.loc[(radio.phase == 1) & (radio.tau_us == tau)].sort_values("channel")
        np.testing.assert_allclose(q, ref.marginal_qd, rtol=5e-12, atol=1e-15)
        marginals.append(q.tobytes())
        labels, busy, u, meta = s.path(tau, 0, s.P["seed_full"])
        assert meta["tau_us"] == tau and np.all(labels == 3)
        old_busy, old_u, _ = s.run23.radio_draws(models.BLE, tau, 0, s.P["seed_full"])
        np.testing.assert_array_equal(busy, old_busy)
        np.testing.assert_array_equal(u, old_u)
        paths.append(meta)
    assert len(set(marginals)) == 3
    assert len({p["external_sha256"] for p in paths}) == 3
    for k in ("collocated_sha256", "uniform_sha256"):
        assert len({p[k] for p in paths}) == 1


def test_tau_and_disjoint_starts_reach_both_models():
    """Observe the API boundary, including the factor-calibration path."""
    for calibration in (False, True):
        for tau in s.TAUS:
            with patch.object(models, "planned") as plan, patch.object(models, "forward") as forward, \
                 patch.object(models, "event_tables", return_value=(1, 2)), \
                 patch.object(models, "tick_scores", side_effect=lambda x, c: (x, c)):
                scores = s.forecast(3, 2, tau, 2, calibration)
            forward.assert_called_once_with(2, p=.1, tau=tau)
            plan.assert_called_once_with(3, calibration=calibration)
            for i, (x, c) in enumerate(scores):
                assert x == i + 1
                np.testing.assert_array_equal(c, np.array([0, 2048]) + 1024 * calibration)


def test_match_priority_and_factor_lock():
    costs = np.full((100, 2), [.95, 20.])
    costs[0] = [.49, 19.]
    costs[1] = [.51, 21.]
    costs[2] = [.52, 20.]
    # Equal time and update gaps prefer the larger factor, even though
    # factor .03 would match updates exactly.
    _, lock = s.matched([(costs, [.50, 20.])])
    assert lock["factor"] == .02
    costs[0, 1] = 20.
    costs[0, 0] -= 1e-14  # equal at 12 decimals, now changes break the tie
    assert s.matched([(costs, [.50, 20.])])[1]["factor"] == .01


def test_activation_and_detected_corruption(tmp_path):
    scores = np.ones((2, 120, 38))
    scores[:, :, 3] = 0
    d = {k: v[0] for k, v in policy.schedule(scores, [1.]).items()}
    trace = policy.expand(d["chosen"])
    assert (trace[:, 5:] == 3).all() and not trace[:, :5].any()
    s.check_trace(trace, d)
    trace[1, -1] = 0
    with pytest.raises(AssertionError):
        s.check_trace(trace, d)
    with pytest.raises(FileExistsError):
        new_destination(tmp_path, s.ROOT)
