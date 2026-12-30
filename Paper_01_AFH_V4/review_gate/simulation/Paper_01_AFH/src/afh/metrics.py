"""Pointwise intervals and consistency checks for the paired study design."""

import numpy as np
import pandas as pd
from scipy.stats import t


def interval(values, confidence: float = 0.95) -> tuple[float, float, float]:
    """Mean and untruncated Student interval across independent histories.

    Supply one number per history in common units. For example, pass the 32
    within-history risk differences, never the 192,000 frame indicators.
    """
    x = np.asarray(values, float)
    if x.ndim != 1 or len(x) < 2 or not np.isfinite(x).all() or not 0 < confidence < 1:
        raise ValueError("Need finite one-dimensional independent observations")
    mu = float(x.mean())
    half = float(t.ppf((1 + confidence) / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))
    return mu, mu - half, mu + half


def paired(rows: pd.DataFrame, metric: str, left: str, right: str) -> dict:
    """Contrast two policies for one profile and, where relevant, one clip.

    Pivoting on j rejects repeats. Missing pairs are errors for stages 21A/22.
    The reduction is a ratio of means, not a mean of unstable individual ratios.
    Example: paired(s0, 'risk', 'B5-R', 'B0').
    """
    for key in ("profile", "clip"):
        if key in rows and rows[key].nunique() != 1:
            raise ValueError("Select one " + key)
    if left == right:
        raise ValueError("Select two different policies")
    x = rows.pivot(index="j", columns="policy", values=metric).reindex(columns=[left, right])
    if x.index.tolist() != list(range(32)) or x.isna().any().any():
        raise ValueError("Need 32 complete labeled history pairs")
    delta = x[left] - x[right]
    mu, lo, hi = interval(delta)
    denom = x[right].mean()
    return dict(
        mean=mu,
        low=lo,
        high=hi,
        reduction=-mu / denom if denom > 0 else np.nan,
        lower=int((delta < 0).sum()),
        tied=int((delta == 0).sum()),
        higher=int((delta > 0).sum()),
    )


def audio_intervals(sessions: pd.DataFrame) -> pd.DataFrame:
    """Rebuild all 72 expected-D contrasts from labeled 28-block session means.

    Input is 22_audio_sessions, D in clean-energy fractions. The per-session
    estimates already include the sampled remainder. Do not add its SE again.
    """
    from itertools import combinations

    rows = []
    for (profile, clip), block in sessions.groupby(["profile", "clip"]):
        for right, left in combinations(["B0", "B1-A", "B2-A", "B5-R"], 2):
            result = paired(block, "expected", left, right)
            rows.append(dict(profile=profile, clip=clip, left=left, right=right, **result))
    return pd.DataFrame(rows)


def audit_audio(ctx) -> float:
    """Check exact terms, all expected-D intervals and reported reductions.

    Returns the maximum absolute difference in D or fractional reductions.
    The bound of 5e-13 covers floating arithmetic in re-aggregation only.
    """
    data = ctx.table("22_audio_sessions")
    np.testing.assert_allclose(data.expected, data.single + data.adjacent + data.residual, rtol=2e-12, atol=0)
    estimates = audio_intervals(data)
    fields = ["profile", "clip", "left", "right"]
    reference = ctx.table("22_audio_paired_summary")
    z = estimates.merge(reference, on=fields, validate="one_to_one")
    if len(z) != 72 or len(estimates) != 72 or len(reference) != 72:
        raise ValueError("Missing audio comparison")
    observed = z[["mean", "low", "high", "reduction"]].to_numpy()
    expected = z[["expected", "expected_lo", "expected_hi", "expected_reduction"]].to_numpy()
    np.testing.assert_allclose(observed, expected, rtol=0, atol=5e-13)
    return float(np.max(np.abs(observed - expected)))
