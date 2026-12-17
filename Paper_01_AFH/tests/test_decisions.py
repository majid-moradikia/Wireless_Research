"""Exercise the selector and causal clock against held-out archive fixtures."""

import numpy as np
import pytest

from afh.channel_selection import horizon, map_id
from afh.context import project_root
from afh.controller import Controller, H, L, MARGIN, MODEL, POLICIES, regimes, replay, select
from afh.optimization import BANK, EPS, ROWS_20B, circular_mean, marginal_index, select_static, window_scores
from afh.phy import Radio
from afh.reliability import build_kernel


FIXTURES = project_root() / "data" / "fixtures"


def test_static_archived_selections():
    """Direct sums of original event arrays at six starts, including wrap."""
    with np.load(FIXTURES / "static_choices.npz") as z:
        np.testing.assert_array_equal([map_id(m) for m in BANK], z["map_id"])
        for s in range(4):
            for k, h in enumerate(z["horizon"]):
                picks = select_static(*z["scores"][s, k], int(z["b1_index"][s]))
                np.testing.assert_array_equal(picks[ROWS_20B], z["choice20b"][s, k])
                if h == 50:
                    np.testing.assert_array_equal(picks, z["choice20c"][s])


def test_kernel_to_decision():
    """Recompute the real infeasible case from calibrated overlap fractions."""
    from afh.context import start

    cfg = start("reference").config("pilot")
    link = Radio(cfg, FIXTURES)
    k = build_kernel(cfg, link, FIXTURES / "bridges_primary.npz", "combined")
    hops = np.array([horizon(int(cfg["ble"]["access_address_test_hex"], 16), 31819, m, H) for m in BANK])
    values = window_scores(k, hops)
    with np.load(FIXTURES / "static_choices.npz") as z:
        np.testing.assert_allclose(values, z["scores"][3, 1, :, :, 3], atol=1e-23, rtol=1e-13)
    choices = select_static(*values, marginal_index(k.qd))
    assert choices[2] > 0 and tuple(choices[3:6]) == (-1, -1, -1)
    assert choices[8] > 0 and choices[9] == choices[10] == -1


def test_rank_ties_threshold_and_wrap():
    np.testing.assert_allclose(circular_mean([1, 2, 3], 2), [1.5, 2.5, 2])
    assert marginal_index(np.zeros(37)) == 1
    r = np.full(38, EPS)
    d = np.ones(38)
    t = np.full(38, 2.0)
    d[2] = 0
    t[3] = 1
    assert np.all(select_static(r, r, d, t, 1)[:6] == 0)
    r[0] = np.nextafter(EPS, np.inf)
    assert tuple(select_static(r, r, d, t, 1)[3:6]) == (1, 2, 3)
    t[2] = 1  # T tie, then duplicates
    assert select_static(r, r, d, t, 1)[5] == 2
    d[3] = 0
    r[3] /= 2  # T and D tie, then risk
    assert select_static(r, r, d, t, 1)[5] == 3
    r[:] = 2 * EPS
    assert np.all(select_static(r, r, d, t, 1)[1:6] == -1)


def test_guard_wait_reset_emergency_and_fallback():
    a = np.zeros((38, 3))
    a[0, 0] = MARGIN
    assert select("B5-R", a, 5, 0, 36).reason == "guard_wait"
    assert select("B5-R", a, 5, 1, 36).reason == "restore"
    a[0, 0] = np.nextafter(MARGIN, np.inf)
    held = select("B5-R", a, 5, 1, 36)
    assert (held.reason, held.chosen, held.streak_out) == ("guard_margin", 5, 0)
    a[5, 0] = 2 * EPS
    assert select("B5-R", a, 5, 0, 36).reason == "urgent"
    a[:, 0] = 2 * EPS
    assert select("B5-R", a, 5, 1, 36).chosen == 0  # larger K on tied fallback
    a[4, 0] = 1.5 * EPS
    fallback = select("B5-R", a, 5, 1, 36)
    assert fallback.fallback and fallback.chosen == 4 and fallback.streak_out == 0
    assert select("B1-A", a, 5, 1, 36).chosen == 0  # row 4 excluded


def test_pending_no_lookahead_and_wrap():
    seen = []

    def lookup(label, ca):
        seen.append((label, ca))
        scores = np.zeros((38, 3))
        scores[0, 0] = label * EPS
        return scores, 36

    ctrl = Controller("B5-R")
    ctrl.begin_event(0)
    ctrl.assess(65534, 3, lookup)
    assert seen == [(3, 3)] and ctrl.pending == (L, 1)
    with pytest.raises(ValueError):
        ctrl.assess(65534, 0, lookup)
    for n in range(1, L):
        assert not ctrl.begin_event(n) and ctrl.active == 0
    assert ctrl.begin_event(L) and ctrl.active == 1 and ctrl.pending is None
    x, _ = replay("B5-R", np.full(H, 3), 65534, lookup)
    y, _ = replay("B5-R", np.r_[3, np.zeros(H - 1)], 65534, lookup)
    np.testing.assert_array_equal(x, y)


@pytest.mark.parametrize("policy", POLICIES)
def test_first_twelve_seconds(policy):
    with np.load(FIXTURES / "controller_s1.npz") as z:
        scores, b1 = z["scores"], z["b1_index"]
        labels = regimes(1200)[1]
        np.testing.assert_array_equal(labels, z["regime"])

        def lookup(s, ca):
            i = (ca - L) // H
            assert labels[i * H] == s
            return scores[i, MODEL[policy]], int(b1[s])

        active, trace = replay(policy, labels, 0, lookup)
        np.testing.assert_array_equal(active, z["active"][POLICIES.index(policy)])
        np.testing.assert_array_equal(np.flatnonzero(np.diff(active)) + 1, trace[trace.request].na)
        assert np.all(trace.ca == trace.nd + L)
        assert not trace.request.iloc[0]
