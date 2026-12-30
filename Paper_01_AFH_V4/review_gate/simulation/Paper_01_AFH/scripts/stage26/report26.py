"""Stage 26 tables from completed policy sessions, with the history as the unit.

Every difference is B5-R minus the named comparator. All intervals are
pointwise, including those alongside the two Holm-adjusted p-values.
The 2 ms rows describe the existing Stage 24 evidence in the full study.
"""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from afh.metrics import interval
from stage24_25.report import KEY, METRICS, _holm, _paired


TAUS = (250, 2000, 8000)
POLICIES = ("B2-A", "B2-M", "B5-R")
COMPARATORS = ("B2-M", "B2-A")
MEANS = [*METRICS, "response", "unconfirmed", "received_unconfirmed", "own_pass_pct"]


def _check(frame):
    """Reject duplicate or missing pairs and inconsistent metric denominators."""
    histories = frame.j.nunique()
    if histories not in (2, 32):
        raise ValueError("Expected the smoke or full history grid")
    ids, phases = ((1,), (1,)) if histories == 2 else (range(1, 8), range(1, 4))
    keys = ["tau_us", *KEY, "policy"]
    requested = set(product(TAUS, ids, phases, range(histories), POLICIES))
    observed = set(frame[keys].itertuples(index=False, name=None))
    if len(frame) != len(requested) or observed != requested:
        raise ValueError("Unexpected Stage 26 session grid")
    if frame.source.isna().any() or not frame.groupby("tau_us").source.nunique().eq(1).all():
        raise ValueError("Missing or mixed sources within a persistence setting")
    if not frame.n_frames.eq(6000).all() or not frame.n_complete.eq(119).all():
        raise ValueError("Require 6,000 payloads and 119 complete windows per minute")
    if not np.isfinite(frame[MEANS]).all().all():
        raise ValueError("Non-finite session metric")
    if not frame.groupby(["tau_us", "policy"]).factor.nunique().eq(1).all():
        raise ValueError("Threshold changed during evaluation")
    if not frame.loc[frame.policy.ne("B2-M"), "factor"].eq(1).all():
        raise ValueError("Original thresholds changed")
    if not frame.factor.between(0, 1, inclusive="right").all():
        raise ValueError("Threshold factor outside (0, 1]")
    for field in ("actual_received_unconfirmed", "actual_unconfirmed", "miss_count"):
        if not (frame[field].between(0, 6000) & frame[field].eq(np.floor(frame[field]))).all():
            raise ValueError(f"Invalid count in {field}")
    if not frame.actual_unconfirmed.eq(frame.actual_received_unconfirmed + frame.miss_count).all():
        raise ValueError("Unconfirmed payloads must include both losses and received payloads")
    np.testing.assert_allclose(frame.unconfirmed, frame.received_unconfirmed + frame.risk_ppm / 1e6,
                               atol=1e-14, rtol=1e-12)
    return histories


def _counts(values):
    """Recover integer frame/window counts only for exact count-based fractions."""
    rounded = np.rint(values)
    np.testing.assert_allclose(values, rounded, rtol=0, atol=1e-9)
    return int(rounded.sum())


def _absolute(meta, policy, rows):
    """Preserve Stage 24 mean fields and distinguish sampled and expected totals."""
    histories = rows[MEANS].groupby(level="j").mean()
    mean, lo, hi = interval(histories.risk_ppm)
    # One column at a time keeps the summation order independent of
    # pandas' internal block layout. The locked factor is a constant.
    rates = {key: histories[key].mean() for key in MEANS}
    rates["factor"] = rows.factor.iloc[0]
    offered = int(rows.n_frames.sum())
    # Session-level miss_count is averaged as in Stage 24. miss_total is
    # the integer sum across all links and histories, unlike expected_misses.
    rates["risk_ppm"] = mean
    return dict(
        **meta, policy=policy, n_cells=len(rows) // len(histories), n_histories=len(histories),
        n_sessions=len(rows), offered=offered, windows=int(rows.n_complete.sum()),
        **rates, lo_ppm=lo, hi_ppm=hi, mean_K=37 - rates["frac36"],
        expected_misses=mean * offered / 1e6, miss_total=int(rows.miss_count.sum()),
        expected_unconfirmed=rates["unconfirmed"] * offered,
        expected_received_unconfirmed=rates["received_unconfirmed"] * offered,
        actual_unconfirmed=int(rows.actual_unconfirmed.sum()),
        actual_received_unconfirmed=int(rows.actual_received_unconfirmed.sum()),
        frames_K36=_counts(rows.frac36 * rows.n_frames),
        pass_total=_counts(rows.pass_pct * rows.n_complete / 100),
        changes_total=int(rows.changes.sum()), fallback_total=int(rows.fallback_count.sum()),
        guard_holds_total=int(rows.guard_holds.sum()),
    )


def _matched(meta, risk, matched, pair):
    """Compare exclusion time to the 1 percentage point tolerance on held links."""
    # Integer frame counts avoid a floating-point decision on the boundary.
    gap = risk["frames_K36"] - matched["frames_K36"]
    return dict(
        **meta, factor=matched["factor"], b5r_frac36=risk["frac36"], b2m_frac36=matched["frac36"],
        delta_frac36_pp=pair["delta_frac36_pp"], tolerance_pp=1.0,
        matched=100 * abs(gap) <= matched["offered"],
        b5r_changes=risk["changes"], b2m_changes=matched["changes"],
        delta_changes=pair["delta_changes"],
    )


def _contrast(meta, comparator, rows, means, full):
    """Use the frozen Stage 24 paired estimator, changing only the contrast labels."""
    left, right = rows["B5-R"], rows[comparator]
    # The inherited function subtracts within (uid, phase, j) before taking
    # the mean across links within j. Its case label has no role in the math.
    stats, links, blocks = _paired("S0", comparator, left, right)
    stats.pop("case")
    stats["is_primary"] = full and meta["tau_us"] == 8000 and comparator == "B2-M"
    baseline = means[comparator]["risk_ppm"]
    stats.update(b5r_ppm=means["B5-R"]["risk_ppm"], comparator_ppm=baseline,
                 reduction_pct=-100 * stats["delta_ppm"] / baseline if baseline > 0 else np.nan)

    # Keep both absolute rates alongside each difference. Each keyed merge
    # prevents positional misalignment when input sessions are reordered.
    def enrich(table, keys):
        out = table.drop(columns="case").assign(**meta)
        for prefix, group in (("b5r", left), ("comparator", right)):
            by_key = group.groupby(level=keys).agg(ppm=("risk_ppm", "mean"),
                                                   misses=("miss_count", "sum"))
            out = out.join(by_key.add_prefix(prefix + "_"), on=keys, validate="one_to_one")
        return out

    return {**meta, **stats}, enrich(links, ["uid", "phase"]), enrich(blocks, ["j"])


def _interaction(blocks):
    """Describe the 8 ms minus 0.25 ms difference of differences using matched j."""
    results, rows = [], []
    for comparator in COMPARATORS:
        subset = blocks.loc[blocks.comparator.eq(comparator)]
        wide = subset.pivot(index="j", columns="tau_us", values="delta_ppm").sort_index()
        delta = wide[8000] - wide[250]
        mean, lo, hi = interval(delta)
        results.append(dict(comparator=comparator, n_histories=len(delta), delta_ppm=mean,
                            lo_ppm=lo, hi_ppm=hi, lower=int((delta < 0).sum()),
                            tied=int((delta == 0).sum()), higher=int((delta > 0).sum())))
        rows.append(pd.DataFrame(dict(comparator=comparator, j=wide.index, long_ppm=wide[8000],
                                      short_ppm=wide[250], delta_ppm=delta)))
    return pd.DataFrame(results), pd.concat(rows, ignore_index=True)


def summarize(frame):
    """Recompute every analysis table from a complete, balanced session frame."""
    full = _check(frame) == 32
    summaries, pairs, links, blocks, balances = [], [], [], [], []
    for tau in TAUS:
        subset = frame.loc[frame.tau_us.eq(tau)]
        meta = dict(tau_us=tau, source=subset.source.iloc[0])
        rows = {p: subset.loc[subset.policy.eq(p)].set_index(KEY).sort_index() for p in POLICIES}
        means = {p: _absolute(meta, p, rows[p]) for p in POLICIES}
        summaries.extend(means.values())
        for name in COMPARATORS:
            pair, cell, history = _contrast(meta, name, rows, means, full)
            pairs.append(pair)
            links.append(cell)
            blocks.append(history)
            if name == "B2-M":
                balances.append(_matched(meta, means["B5-R"], means[name], pair))

    # The reused nominal contrast and all equal-threshold comparisons
    # are outside the two-test family. Leave their adjusted fields blank.
    paired = pd.DataFrame(pairs)
    family = paired.tau_us.isin([250, 8000]) & paired.comparator.eq("B2-M")
    paired.loc[family, "p_holm"] = _holm(paired.loc[family, "p_raw"])
    history = pd.concat(blocks, ignore_index=True)
    interaction, differences = _interaction(history)
    return dict(summary=pd.DataFrame(summaries), paired=paired, per_link=pd.concat(links, ignore_index=True),
                blocks=history, matched_balance=pd.DataFrame(balances), interaction=interaction,
                interaction_blocks=differences)


def build(folder):
    """Save round-trip precision tables beside sessions.csv in a new run."""
    folder = Path(folder)
    tables = summarize(pd.read_csv(folder / "sessions.csv", float_precision="round_trip"))
    for name, table in tables.items():
        table.to_csv(folder / f"{name}.csv", mode="x", index=False, float_format="%.17g", lineterminator="\n")
    return tables
