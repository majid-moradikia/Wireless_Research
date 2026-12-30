"""Run with python -B scripts/stage24_25/test_policy.py from the paper directory."""

from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from afh import controller
from afh.optimization import EPS, MOD
from policy import expand, match, operating, schedule


def cases(factors):
    rng = np.random.default_rng(24025)
    random = rng.uniform(0, 3 * EPS, size=(3, 120, 38))
    # Alternating passing and forced-continuation windows with many exact ties.
    tied = rng.integers(0, 4, size=(2, 120, 38)) * EPS / 2
    tied[:, 1::3] += 2 * EPS
    special = []
    for f in factors:
        cutoff = f * EPS
        margin = 0.8 * cutoff
        s = np.full((120, 38), 3 * cutoff)
        s[:5, [3, 37]] = cutoff  # minimum tie, prefer 3
        s[1:5, 0] = [margin, np.nextafter(margin, np.inf), margin, margin]
        s[5, [0, 4]] = 2 * cutoff  # fallback tie, prefer all37
        s[6, [4, 6]] = 2 * cutoff  # fallback tie, prefer 4
        s[7, 0] = cutoff  # urgent return, previous map fails
        s[8, 0] = np.nextafter(cutoff, np.inf)
        s[8:10, 37] = cutoff
        s[9, 0] = margin
        s[10, 0] = 2 * cutoff  # fallback clears the qualifying streak
        s[11:13, 37] = cutoff
        s[11:13, 0] = margin
        s[13:, 0] = cutoff
        s[13:, 2] = 0  # feasible full map outranks a safer reduced map
        s[-1, 0] = 2 * cutoff  # change on the final tick
        special.append(s)
    return np.concatenate((special, random, tied))


def test_replay():
    factors = np.array([1.0, 0.43, 0.75])
    scores = cases(factors)
    decisions = schedule(scores, factors)
    active = expand(decisions["chosen"])
    costs = operating(scores, factors)
    assert decisions["chosen"].dtype == np.uint8
    assert decisions["raw"].dtype == np.uint8
    assert costs.shape == (len(factors), len(scores), 2)
    labels = controller.regimes()[2]
    reasons = set()
    for i, factor in enumerate(factors):
        cutoff = EPS * factor
        # Use the scalar controller unchanged, substituting only the two
        # comparison constants in memory for the duration of this check.
        with patch.multiple(controller, EPS=cutoff, MARGIN=0.8 * cutoff):
            for j, risk in enumerate(scores):
                start = MOD - 5 - 50 * j
                ticks = np.arange(0, 6000, 50)
                activation = (start + ticks + 5) % MOD
                index = {int(counter): t for t, counter in enumerate(activation)}
                forecasts = np.zeros((120, 38, 3))
                forecasts[..., 0] = risk

                def lookup(label, counter):
                    tick = index[counter]
                    assert label == labels[ticks[tick]]
                    return forecasts[tick], 1

                for policy in ("B2-A", "B5-R"):
                    trace, log = controller.replay(policy, labels, start, lookup)
                    reasons.update(log.reason)
                    np.testing.assert_array_equal(activation, log.ca)
                    np.testing.assert_array_equal(active[i, j], trace)
                    expected = dict(
                        raw=log.raw, chosen=log.chosen, changed=log.request,
                        fallback=log.fallback, held=log.reason.isin(["guard_wait", "guard_margin"]),
                        passed=risk[np.arange(120), log.chosen.to_numpy()] <= cutoff,
                    )
                    assert decisions.keys() == expected.keys()
                    for name, reference in expected.items():
                        np.testing.assert_array_equal(decisions[name][i, j], reference, err_msg=name)
                    np.testing.assert_array_equal(
                        costs[i, j], [np.mean(trace != 0), np.count_nonzero(np.diff(trace))]
                    )
    assert reasons == {"urgent", "guard_wait", "guard_margin", "restore", "same_k", "fallback"}


def test_clock():
    scheduled = np.ones(120, dtype=np.uint8)
    scheduled[-1] = 37
    np.testing.assert_array_equal(expand(scheduled), np.repeat([0, 1, 37], [5, 5950, 45]))


def test_match():
    grid = [0.95, 0.4, 0.8]
    costs = [[0.7, 1], [0.3, 4], [0.1, 8]]
    assert match(grid, costs, [0.2, 3]) == 0.4  # rounded tie in K36 gap
    assert match(grid, costs, [0.2, 6]) == 0.8  # both gaps tie
    assert match(grid, costs, [0.31, 1]) == 0.4  # K36 takes priority
    assert match(grid, costs, [0.5, 2.5]) == 0.95
    for bad in ([], [0], [-1], [np.nan], [1.01]):
        with np.testing.assert_raises(ValueError):
            schedule(np.zeros((1, 120, 38)), bad)
    with np.testing.assert_raises(ValueError):
        match(grid, costs, [np.nan, 0])


if __name__ == "__main__":
    test_replay()
    test_clock()
    test_match()
    print("Passed scalar replay, counter wrap, activation timing, operating costs and matching.")
