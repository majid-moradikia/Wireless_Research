"""Finite-bank decisions from Stage 20B cycle20b and Stage 20C objective20c.

Each column describes a possible first counter. No held outcomes enter a
decision. Index 0 enables all channels. Remaining rows are sorted by their
*enabled tuples*, so row 1 omits 36 and row 37 omits 0. An unavailable
decision is -1 and must never be interpreted as a Python negative index.
"""

from math import fsum
from pathlib import Path

import numpy as np

EPS = 1e-4
MOD = 65_536
CHANNELS = tuple(range(37))
BANK = (CHANNELS,) + tuple(tuple(i for i in CHANNELS if i != excluded) for excluded in reversed(CHANNELS))
SCENARIOS = ("quiet", "external_only", "local_only", "combined")
NATURAL = ("B0", "B1", "B2", "B3", "B4-D", "B4-T")
FIXED = NATURAL[1:]
# Stage 20B has no total-attempt alternative. Its B4 is Stage 20C's B4-D.
ROWS_20B = [0, 1, 2, 3, 4, 6, 7, 8, 9]


def marginal_index(q_data: np.ndarray) -> int:
    """B1 keeps the best 36 marginal DATA PERs with channel-index tie breaks.

    For example, marginal_index(np.zeros(37)) returns 1, excluding channel 36.
    ACK costs do not enter this baseline.
    """
    q = np.asarray(q_data, dtype=float)
    if q.shape != (37,) or not np.all((0 <= q) & (q <= 1)):
        raise ValueError("Expected 37 channel probabilities")
    return BANK.index(tuple(sorted(sorted(CHANNELS, key=lambda i: (q[i], i))[:36])))


def _best(allowed: np.ndarray, *criteria: np.ndarray) -> np.ndarray:
    """Lexicographically minimize K36 objectives and finally the enabled tuple."""
    remaining = allowed[1:].copy()
    for cost in criteria:
        best = np.where(remaining, cost[1:], np.inf).min(axis=0)
        remaining &= cost[1:] == best
    # argmax returns the first surviving row in tuple order, even on exact ties.
    return np.where(remaining.any(axis=0), remaining.argmax(axis=0) + 1, -1)


def select_static(independent, markov, duplicates, total, b1: int) -> np.ndarray:
    """Return one row per policy in NATURAL followed by FIXED order.

    Inputs are four [38, starts] matrices or four length-38 vectors. The
    first two give mean miss probabilities. The latter two give Markov
    duplicate and total DATA attempts per generated payload. b1 is the row
    returned by marginal_index. Natural policies prioritize feasible K.
    Fixed B1 and B2/B3 retain failed baselines or minima for diagnosis.
    """
    i, r, d, t = (np.asarray(v, dtype=float) for v in (independent, markov, duplicates, total))
    if (
        i.ndim not in (1, 2)
        or i.shape[0] != len(BANK)
        or not 1 <= b1 <= 37
        or any(v.shape != i.shape or not np.isfinite(v).all() for v in (i, r, d, t))
    ):
        raise ValueError("Expected matching finite score arrays in bank order and a K36 B1 row")
    if np.any((i < 0) | (i > 1) | (r < 0) | (r > 1) | (d < 0) | (t < 0)):
        raise ValueError("Invalid risk or count")
    ix = np.arange(i.shape[1]) if i.ndim == 2 else None
    b2, b3 = i[1:].argmin(axis=0) + 1, r[1:].argmin(axis=0) + 1
    by_d = _best(r <= EPS, d, r)
    by_t = _best(r <= EPS, t, d, r)

    def natural(risk, row):
        # A negative fixed row is unavailable even if the last map passes.
        valid = np.maximum(row, 0)
        reduced = risk[valid] if ix is None else risk[valid, ix]
        return np.where(risk[0] <= EPS, 0, np.where((row >= 0) & (reduced <= EPS), row, -1))

    return np.stack(
        [
            np.zeros_like(b2),
            natural(i, b1),
            natural(i, b2),
            natural(r, b3),
            natural(r, by_d),
            natural(r, by_t),
            np.full_like(b2, b1),
            b2,
            b3,
            by_d,
            by_t,
        ]
    ).astype(np.int8)


def window_scores(kernels, hops: np.ndarray) -> np.ndarray:
    """Compute the four decision inputs for one start from a calibrated kernel.

    hops has shape (38, H, 4), including all planned subevents. Output rows
    are independent risk, Markov risk, Markov duplicates and Markov attempts.
    For instance, select_static(*window_scores(k, hops), marginal_index(k.qd))
    returns the eleven choices. Each event starts in state U.
    """
    if hops.ndim != 3 or hops.shape[0] != 38 or hops.shape[-1] != 4 or not hops.shape[1]:
        raise ValueError("Expected 38 maps, positive horizon and four subevents")
    ind = kernels.score(hops, "independent")[0]
    cor = kernels.score(hops, "Markov")[0]
    return np.array(
        [[fsum(v) / len(v) for v in arr] for arr in (ind[..., 0], cor[..., 0], cor[..., 4], cor[..., 3])]
    )


def circular_mean(values: np.ndarray, h: int) -> np.ndarray:
    """Average H consecutive events from each start, wrapping the last axis.

    Use nonnegative H-block suffixes plus the next block's prefix as in
    Stage 20B. Subtracting long accumulated sums can erase small probabilities.
    Example: circular_mean([1, 2, 3], 2) gives [1.5, 2.5, 2].
    """
    x = np.asarray(values, dtype=float)
    n = x.shape[-1]
    if not 1 <= h <= n:
        raise ValueError("H must fit within one cycle")
    blocks = (n + h - 1) // h
    padded = np.take(x, np.arange((blocks + 1) * h) % n, axis=-1)
    v = padded.reshape(*x.shape[:-1], blocks + 1, h)
    means = np.cumsum(v[..., :-1, ::-1], axis=-1)[..., ::-1]
    means[..., 1:] += np.cumsum(v[..., 1:, :-1], axis=-1)
    return means.reshape(*x.shape[:-1], -1)[..., :n] / h


def _cycle_metrics(scores, index, h):
    """Recreate the archive's summation guards before any exact comparisons."""
    events = [scores[m, :, k][index] for m, k in ((0, 0), (1, 0), (1, 1), (1, 2))]
    means = [circular_mean(v, h) for v in events]

    def recalculate(k, where):
        for m, c in zip(*np.nonzero(where)):
            means[k][m, c] = fsum(events[k][m, (c + np.arange(h)) % MOD]) / h

    for k in (0, 1):
        recalculate(k, abs(means[k] - EPS) <= 1e-15)
    if h == 50:
        row = events[1][0]
        windows = np.lib.stride_tricks.sliding_window_view(np.r_[row, row[: h - 1]], h)
        means[1][0] = np.fromiter((fsum(w) / h for w in windows), float, MOD)

    def refine(k, allowed):
        # A guard only requests a more stable sum. It never grants feasibility
        # or merges two distinct scores into an artificial tie.
        contenders = np.where(allowed, means[k], np.inf)
        best = contenders[1:].min(axis=0)
        near = allowed & (contenders <= best * (1 + 1e-12))
        near[0] = False
        recalculate(k, near & (near.sum(axis=0) > 1))
        return near & (means[k] == np.where(near, means[k], np.inf).min(axis=0))

    for k in (0, 1):
        refine(k, np.ones_like(means[k], dtype=bool))
    eligible = means[1] <= EPS
    tie_d = refine(2, eligible)
    tie_t = refine(3, eligible)
    refine(1, tie_d)
    refine(1, refine(2, tie_t))
    return means


def verify_static(stage20b: Path, stage20c: Path) -> dict[str, int]:
    """Optional full parity audit from two extracted results/ directories.

    Recompute all policy decisions and packed feasibility flags using frozen
    event scores, without drawing radio paths. Raise on the first mismatch.
    """
    with np.load(stage20b / "hops.npz") as z:
        index = z["sequence_index"]
    counts = dict(stage20b=0, stage20c=0, flags=0)
    for scenario in SCENARIOS:
        with np.load(stage20b / f"events_{scenario}.npz") as z:
            scores = z["scores"]
        for h in (10, 50, 100, 200):
            filename = f"selections_{scenario}_H{h}.npz"
            values = _cycle_metrics(scores, index, h)
            bits = np.packbits(np.stack(values[:2]) <= EPS, axis=-1, bitorder="little")
            with np.load(stage20b / filename) as ref:
                picks = select_static(*values, int(ref["b1_index"]))
                np.testing.assert_array_equal(bits, ref["pass_bits"])
                np.testing.assert_array_equal(picks[ROWS_20B], ref["choice"])
                counts["stage20b"] += ref["choice"].size
                counts["flags"] += 8 * bits.size
            if h == 50:
                with np.load(stage20c / filename) as ref:
                    np.testing.assert_array_equal(picks, ref["choice"])
                    np.testing.assert_array_equal(bits, ref["pass_bits"])
                    counts["stage20c"] += picks.size
    return counts
