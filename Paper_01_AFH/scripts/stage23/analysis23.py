"""Paired, fixed-grid summaries for the Stage 23 persistence experiment.

Run with the repository's src directory on PYTHONPATH, or install the
repository in editable mode. Calling this file directly runs a synthetic
test in a temporary directory. Real use is summarize(sessions, out).
"""

from pathlib import Path

import numpy as np
import pandas as pd

from afh.metrics import interval

TAUS = (250, 2000, 8000)
POLICIES = {"B0": "b0", "B2-A": "b2", "B5-R": "b5"}
KEY = ["uid", "phase", "tau_us", "j"]
METRICS = ["risk", "data", "dup", "mean_K", "changes", "frames_K36", "fallback_count", "miss_count"]
COUNT_LIMITS = {"changes": 120, "frames_K36": 5995, "fallback_count": 120, "miss_count": 6000}


def _validate(sessions: pd.DataFrame) -> pd.DataFrame:
    """Reject missing cells, fake replication, non-finite data and physical impossibilities."""
    required = KEY + ["policy", "c0", "n_frames"] + METRICS
    if not sessions.columns.is_unique or not set(required).issubset(sessions.columns):
        raise ValueError(f"Need unique columns including {required}")
    x = sessions[required].copy()
    for k in required:
        if k == "policy":
            continue
        if not pd.api.types.is_numeric_dtype(x[k]) or pd.api.types.is_bool_dtype(x[k]):
            raise ValueError(f"Expected a numeric column for {k}")
        if x[k].isna().any() or not np.isfinite(x[k].to_numpy(dtype=float)).all():
            raise ValueError(f"Non-finite values in {k}")

    axes = [range(8), range(4), TAUS, range(32), list(POLICIES)]
    expected = pd.MultiIndex.from_product(axes, names=KEY + ["policy"])
    actual = pd.MultiIndex.from_frame(x[KEY + ["policy"]])
    if not actual.is_unique or len(actual) != len(expected) or not actual.isin(expected).all():
        raise ValueError("Need exactly one row per (uid, phase, tau_us, j, policy) in the full grid")
    if not (x.c0 == 2048 * x.j.astype(int)).all() or not x.n_frames.eq(6000).all():
        raise ValueError("Unexpected counter start or session length")
    for name, limit in COUNT_LIMITS.items():
        if not (x[name].between(0, limit) & x[name].eq(np.floor(x[name]))).all():
            raise ValueError(f"Invalid {name}")
    if not x.risk.between(0, 1).all():
        raise ValueError("risk must be a probability")
    if not (x.data.between(1 - 1e-12, 4 + 1e-12) & x.dup.between(-1e-12, x.data - 1 + 1e-12)).all():
        raise ValueError("Invalid expected DATA or duplicate attempts per frame")
    if not np.allclose(x.mean_K, 37 - x.frames_K36 / 6000, rtol=0, atol=1e-10):
        raise ValueError("mean_K must use all 6000 active maps including startup")
    if x.loc[x.policy.eq("B0"), ["frames_K36", "changes", "fallback_count"]].ne(0).any().any():
        raise ValueError("B0 is static with all channels and no fallback")
    return x


def _pairs(x: pd.DataFrame) -> pd.DataFrame:
    """Align the three policy rows exactly before reducing over histories or cells."""
    by_policy = {}
    for policy, prefix in POLICIES.items():
        m = x.loc[x.policy.eq(policy)].set_index(KEY)[METRICS].sort_index()
        by_policy[prefix] = m
    # Subtract before scaling for greater accuracy when the risks are close.
    delta = (by_policy["b5"].risk - by_policy["b2"].risk) * 1e6
    parts = []
    for prefix, m in by_policy.items():
        m["risk_ppm"] = m.pop("risk") * 1e6
        parts.append(m.add_prefix(prefix + "_"))
    return pd.concat(parts, axis=1).assign(delta_ppm=delta).reset_index()


def _stats(x: pd.Series, name: str) -> dict:
    """Pointwise t interval over histories only. Exact ties use unrounded differences."""
    if x.size != 32:
        raise ValueError("Need 32 matched history blocks")
    mean, lo, hi = interval(x.to_numpy(dtype=float))
    return {name: mean, "lo_ppm": lo, "hi_ppm": hi, "n_histories": len(x),
            "lower": int((x < 0).sum()), "tied": int((x == 0).sum()), "higher": int((x > 0).sum())}


def _estimate(blocks: pd.DataFrame) -> dict:
    return {**blocks.drop(columns="delta_ppm").mean().to_dict(), **_stats(blocks.delta_ppm, "delta_ppm")}


def summarize(sessions: pd.DataFrame, out: Path) -> None:
    """Write five tables. Each grid cell has equal weight within its subset.

    Risk is the conditional expected receiver miss probability per million
    frames. miss_count is a separate sampled count per 6000 frames. Policy
    means keep the input units for the remaining measures. Positive delta
    means higher risk for B5-R. The intervals condition on the grid and model.
    """
    p = _pairs(_validate(sessions))
    values = [k for k in p if k not in KEY]
    cell_rows = []
    for (u, f, tau), g in p.groupby(["uid", "phase", "tau_us"], sort=True):
        cell_rows.append(dict(uid=u, phase=f, tau_us=tau, **_estimate(g[values])))
    cells = pd.DataFrame(cell_rows)

    # Replication is by j. Every (uid, phase) within j shares a radio history.
    # The original grid coordinate here uses fresh histories, like other cells.
    rules = {"new_both": lambda x: (x.uid > 0) & (x.phase > 0),
             "all": lambda x: x.uid >= 0,
             "original": lambda x: (x.uid == 0) & (x.phase == 0)}
    blocks, summaries, contrasts, interactions = [], [], [], []
    for subset, keep in rules.items():
        b = p.loc[keep(p)].groupby(["tau_us", "j"], sort=True)[values].mean().reset_index()
        b.insert(0, "subset", subset)
        blocks.append(b)
        for tau, g in b.groupby("tau_us", sort=True):
            grid = cells.loc[keep(cells) & cells.tau_us.eq(tau)]
            d = grid.delta_ppm
            worst = grid.loc[d.idxmax()]  # first uid/phase in sorted order on ties
            summaries.append(dict(
                subset=subset, tau_us=tau, is_primary=(subset == "new_both" and tau == 2000),
                n_cells=len(grid), **_estimate(g[values]),
                cells_lower=int((d < 0).sum()), cells_tied=int((d == 0).sum()),
                cells_higher=int((d > 0).sum()), median_cell_ppm=d.median(), worst_cell_ppm=d.max(),
                worst_uid=int(worst.uid), worst_phase=int(worst.phase)))

        # Subtract matched blocks, never independently computed confidence limits.
        z = b.pivot(index="j", columns="tau_us", values="delta_ppm")
        h = pd.DataFrame({"subset": subset, "j": z.index, "short_ppm": z[250],
                          "long_ppm": z[8000], "interaction_ppm": z[8000] - z[250]})
        contrasts.append(h)
        interactions.append(dict(subset=subset, **_stats(h.interaction_ppm, "interaction_ppm")))

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"cells": cells, "blocks": pd.concat(blocks), "summary": pd.DataFrame(summaries),
              "interaction_blocks": pd.concat(contrasts), "interaction": pd.DataFrame(interactions)}
    for name, table in tables.items():
        table.to_csv(out / f"23_{name}.csv", index=False, float_format="%.17g", lineterminator="\n")


if __name__ == "__main__":
    from tempfile import TemporaryDirectory

    # Known effects in binary fractions. A large opposite effect on the reference
    # row and column checks that new_both excludes both of them. Shuffle to test pairing.
    test = pd.MultiIndex.from_product(
        [range(8), range(4), TAUS, range(32), list(POLICIES)], names=KEY + ["policy"]
    ).to_frame(index=False)
    unit = 2.0 ** -20
    signal = np.where((test.uid > 0) & (test.phase > 0), test.j - 16, 50)
    shift = test.tau_us.map({250: 0, 2000: 1, 8000: 2})
    test = test.assign(c0=2048 * test.j, n_frames=6000, data=1.1, dup=0.01, mean_K=37,
                       frames_K36=0, fallback_count=0, changes=0, miss_count=0,
                       risk=unit * (100 + np.where(test.policy.eq("B5-R"), signal + shift, 0)))
    with TemporaryDirectory() as tmp:
        summarize(test.sample(frac=1, random_state=23), Path(tmp))
        summary = pd.read_csv(Path(tmp) / "23_summary.csv")
        primary = summary.loc[summary.is_primary].iloc[0]
        assert len(summary) == 9 and summary.is_primary.sum() == 1 and primary.n_cells == 21
        assert (primary.lower, primary.tied, primary.higher) == (15, 1, 16)
        np.testing.assert_allclose([primary.delta_ppm, primary.lo_ppm, primary.hi_ppm],
                                   interval((np.arange(32) - 15) * unit * 1e6))
        inter = pd.read_csv(Path(tmp) / "23_interaction.csv")
        np.testing.assert_allclose(inter[["interaction_ppm", "lo_ppm", "hi_ppm"]], 2 * unit * 1e6)
        for bad in (test.iloc[1:], pd.concat([test.iloc[1:], test.iloc[[1]]]), test.assign(risk=np.nan)):
            try:
                _validate(bad)
            except ValueError:
                continue
            raise AssertionError("Invalid synthetic input accepted")
    print("Stage 23 synthetic paired-analysis checks passed.")
