"""Stages 24–25. Pair policies within link and history, then reduce over histories."""

from itertools import product
import json
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import t

from afh.metrics import interval

LABELS = {
    "nominal": "Nominal",
    "low_p": "Assume 5% busy",
    "high_p": "Assume 15% busy",
    "short_tau": "Assume 1 ms",
    "long_tau": "Assume 4 ms",
    "fade_error": "Phase error +15°",
    "switch_current": "S2, current label",
    "switch_delayed": "S2, delayed label",
    "gamma": "Gamma ON times",
    "high_load": "Known 25% busy",
}
KEY = ["uid", "phase", "j"]
MODEL = ["model_ppm", "pass_pct", "overshoot_ppm", "false_pass_pct"]
COUNTS = {"miss_count": 6000, "changes": 120, "fallback_count": 120, "guard_holds": 120}
COSTS = ["frac36", "held_exceed_pct", "held_overshoot_ppm", "data", "dup", "actual_data", "actual_dup"]
METRICS = ["factor", "risk_ppm", *MODEL, *COUNTS, *COSTS]
CONTRASTS = {
    "risk_ppm": "ppm", "frac36": "frac36_pp", "changes": "changes",
    "pass_pct": "pass_pp", "held_exceed_pct": "held_exceed_pp",
    "fallback_count": "fallback_count", "data": "data", "dup": "dup",
    "overshoot_ppm": "overshoot_ppm", "held_overshoot_ppm": "held_overshoot_ppm",
    "false_pass_pct": "false_pass_pp", "guard_holds": "guard_holds",
}


def _check(x, grid, lock):
    """Reject incomplete pairs and inconsistent calibration or session units."""
    factors = {"B2-A": 1., "B2-M": lock["factor"], "B2-U": lock["changes_factor"], "B5-R": 1.}
    if set(x["case"]) != set(LABELS):
        raise ValueError("Expected the nominal comparison and nine stress cases")
    # The reduced grid exercises the same code paths as the study.
    smoke = x.j.nunique() == 2
    links = [(1, 1)] if smoke else list(product(range(1, 8), range(1, 4)))
    for case, group in x.groupby("case"):
        expected = {(u, p, j, pol) for u, p in links for j in range(2 if smoke else 32)
                    for pol in factors if case == "nominal" or pol != "B2-U"}
        actual = group[KEY + ["policy"]].itertuples(index=False, name=None)
        if len(group) != len(expected) or set(actual) != expected:
            raise ValueError(f"Missing, repeated or unexpected session keys in {case}")
    if not x.n_frames.eq(6000).all() or not np.allclose(x.factor, x.policy.map(factors), rtol=0, atol=1e-12):
        raise ValueError("Session length or threshold factor inconsistent with design")
    for name in METRICS:
        col = x[name]
        if name in MODEL and col[x["case"] == "gamma"].isna().all():
            col = col[x["case"] != "gamma"]
        limit = COUNTS.get(name, 100 if name.endswith("_pct") else 1e6)
        if not col.between(-1e-10, limit + 1e-10).all():
            raise ValueError(f"Invalid or missing {name}")
        if name in COUNTS and not col.eq(np.floor(col)).all():
            raise ValueError(f"Nonintegral {name}")
    if (x.frac36 > 5995 / 6000 + 1e-12).any() or not np.allclose(
            x.frac36 * 6000, np.rint(x.frac36 * 6000), atol=1e-8, rtol=0):
        raise ValueError("Impossible time on reduced maps")
    for prefix in ("", "actual_"):
        data = x[prefix + "data"]
        if (data > 4 + 1e-10).any() or (x[prefix + "dup"] > data - 1 + 1e-10).any():
            raise ValueError("Inconsistent transmission rates")
    if (not grid.factor.is_unique or not grid.factor.between(0, 1, inclusive="right").all()
            or not grid.frac36.between(0, 1).all() or not grid.changes.between(0, 120).all()):
        raise ValueError("Invalid threshold calibration curve")
    # Reconstruct both matches from calibration costs alone, with the
    # protocol's 12-place tie rule. A larger factor wins residual ties.
    time_gap = np.round(np.abs(grid.frac36.to_numpy() - lock["target_fraction"]), 12)
    rate_gap = np.round(np.abs(grid.changes.to_numpy() - lock["target_changes"]), 12)
    if not (0 <= lock["target_fraction"] <= 1 and 0 <= lock["target_changes"] <= 120):
        raise ValueError("Invalid calibration target")
    for key, first, second in (("factor", time_gap, rate_gap), ("changes_factor", rate_gap, time_gap)):
        winner = np.lexsort((-grid.factor.to_numpy(), second, first))[0]
        if not np.isclose(grid.factor.iloc[winner], lock[key], atol=1e-12, rtol=0):
            raise ValueError(f"Locked {key} inconsistent with calibration costs")


def _holm(p):
    """Step-down adjusted p-values returned in the original case order."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    scaled = p[order] * np.arange(len(p), 0, -1)
    return np.minimum(1., np.maximum.accumulate(scaled))[np.argsort(order)]


def _paired(case, comparator, left, right):
    # Subtract before reducing. Each j shares a radio trajectory across links.
    d = (left[list(CONTRASTS)] - right[list(CONTRASTS)]).rename(columns=CONTRASTS)
    d["frac36_pp"] *= 100
    d = d.add_prefix("delta_")
    blocks = d.groupby(level="j", sort=True).mean()
    cells = d.groupby(level=KEY[:2], sort=True).mean()
    meta = dict(case=case, comparator=comparator)
    out = dict(**meta, contrast="B5-R minus " + comparator,
               is_primary=(case == "nominal" and comparator == "B2-M"),
               n_cells=len(cells), n_histories=len(blocks))
    for suffix in CONTRASTS.values():
        z = blocks["delta_" + suffix]
        mean, lo, hi = (np.nan,) * 3 if z.isna().all() else interval(z)
        out.update({"delta_" + suffix: mean, "lo_" + suffix: lo, "hi_" + suffix: hi})

    x = blocks.delta_ppm.to_numpy()
    if np.ptp(x) == 0:
        p = float(x[0] == 0)
    else:
        p = 2 * t.sf(abs(x.mean()) * np.sqrt(len(x)) / x.std(ddof=1), df=len(x) - 1)
    leave_one_out = (x.sum() - x) / (len(x) - 1)
    c = cells.delta_ppm
    worst_uid, worst_phase = c.idxmax()
    out.update(p_raw=p, lower=(x < 0).sum(), tied=(x == 0).sum(), higher=(x > 0).sum(),
               cells_lower=(c < 0).sum(), cells_tied=(c == 0).sum(), cells_higher=(c > 0).sum(),
               median_cell_ppm=c.median(), worst_cell_ppm=c.max(), worst_uid=worst_uid,
               worst_phase=worst_phase, loo_min_ppm=leave_one_out.min(), loo_max_ppm=leave_one_out.max())
    return out, cells.reset_index().assign(**meta), blocks.reset_index().assign(**meta)


def summarize(x):
    """Input must be a validated balanced grid. All links receive equal weight."""
    summary, paired, cells, blocks = [], [], [], []
    for case in LABELS:
        policy_rows = {}
        for policy, rows in x.loc[x["case"].eq(case)].groupby("policy"):
            m = rows.set_index(KEY)[METRICS].sort_index()
            policy_rows[policy] = m
            histories = m.groupby(level="j").mean()
            mean, lo, hi = interval(histories.risk_ppm)
            result = histories.mean().to_dict()
            result.update(case=case, policy=policy, risk_ppm=mean, lo_ppm=lo, hi_ppm=hi,
                          n_cells=len(m) // len(histories), n_histories=len(histories),
                          miss_total=int(m.miss_count.sum()))
            summary.append(result)
        for comparator in ("B2-M", "B2-A", "B2-U"):
            if comparator not in policy_rows:
                continue
            stats, link, hist = _paired(case, comparator, policy_rows["B5-R"], policy_rows[comparator])
            paired.append(stats)
            cells.append(link)
            blocks.append(hist)

    pairs = pd.DataFrame(paired)
    family = pairs["case"].ne("nominal") & pairs.comparator.eq("B2-M")
    if family.sum() != 9:
        raise ValueError("Need exactly nine B5-R minus B2-M stress comparisons")
    pairs.loc[family, "p_holm"] = _holm(pairs.loc[family, "p_raw"])
    return dict(summary=pd.DataFrame(summary), paired=pairs,
                cells=pd.concat(cells, ignore_index=True), blocks=pd.concat(blocks, ignore_index=True))


INK, BLUE, RUST = "#203142", "#075C9C", "#A44C12"


def _axes(ax, title, xlabel):
    ax.set_title(title, loc="left", size=9, weight="bold", pad=7)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#94A3AE")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=2.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel(xlabel)
    ax.set_axisbelow(True)


def _forest(ax, rows, suffix, labels, title, xlabel):
    _axes(ax, title, xlabel)
    y = np.arange(len(rows))[::-1]
    ax.set_ylim(-.6, y[0] + .6)
    ax.set_yticks(y, labels)
    ax.axhspan(y[0] - .5, y[0] + .5, color="#EAF2F8", zorder=-5)
    ax.grid(axis="x", lw=.4, color="#D7E2EC")
    ax.axvline(0, color=INK, lw=.9, ls=(0, (3, 2)))
    mu, lo, hi = (rows[k + "_" + suffix].to_numpy() for k in ("delta", "lo", "hi"))
    ax.errorbar(mu, y, xerr=[mu - lo, hi - mu], fmt="D", ms=4, color=BLUE, lw=1.3, capsize=3)
    ax.margins(x=.08)


def _threshold(grid, lock, pairs):
    fig = Figure(figsize=(7.16, 5.15))
    ax = fig.subplots(2, 2)
    fig.subplots_adjust(top=.88, bottom=.135, left=.105, right=.97, wspace=.30, hspace=.97)
    fig.text(.02, .96, "Calibration links", weight="bold", size=9, va="center")
    grid = grid.sort_values("factor")
    for a, field, scale, target, factor, title, label in [
        (ax[0, 0], "frac36", 100, "target_fraction", "factor", "(a)  Time on 36 channels (%)", "B2-M"),
        (ax[0, 1], "changes", 1, "target_changes", "changes_factor", "(b)  Map changes per minute", "B2-U"),
    ]:
        _axes(a, title, "B2 threshold factor")
        a.grid(axis="y", lw=.4, color="#D7E2EC")
        a.plot(grid.factor, grid[field] * scale, color=BLUE, lw=1.4, label="B2 sweep")
        a.axhline(lock[target] * scale, color=RUST, lw=1.1, ls="--", label="B5-R target")
        chosen = grid.iloc[np.argmin(abs(grid.factor.to_numpy() - lock[factor]))]
        a.plot(chosen.factor, chosen[field] * scale, "D", color=INK, ms=4, label="Locked factor")
        a.set_xlabel(f"{label} threshold factor = {lock[factor]:.4g}")
        a.yaxis.set_major_locator(MaxNLocator(nbins=4))
    fig.legend(*ax[0, 1].get_legend_handles_labels(), loc="center right", bbox_to_anchor=(.99, .96),
               ncol=3, frameon=False)
    nominal = pairs.loc[pairs["case"] == "nominal"]
    fig.text(.02, .49, "Held links   /   B5-R minus each comparator", weight="bold", size=9, va="center")
    _forest(ax[1, 0], nominal, "ppm", nominal.comparator, "(c)  Receiver risk",
            "Expected misses per million payloads")
    _forest(ax[1, 1], nominal, "frac36_pp", nominal.comparator, "(d)  Time on 36 channels",
            "Percentage points")
    return fig


def _mismatch(pairs):
    fig = Figure(figsize=(7.16, 3.96))
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(top=.83, bottom=.17, left=.215, right=.97, wspace=.16)
    rows = pairs.loc[pairs.comparator == "B2-M"]
    fig.text(.02, .95, "B5-R minus B2-M", weight="bold", size=9, va="center")
    _forest(left, rows, "ppm", rows["case"].map(LABELS), "(a)  Receiver risk",
            "Expected misses per million payloads")
    _forest(right, rows, "frac36_pp", [""] * len(rows), "(b)  Time on 36 channels", "Percentage points")
    return fig


def build(folder):
    """Validate a run and write four analysis tables and two figures in place."""
    folder = Path(folder)
    x = pd.read_csv(folder / "sessions.csv", float_precision="round_trip")
    grid = pd.read_csv(folder / "calibration.csv", float_precision="round_trip")
    lock = json.loads((folder / "factor.json").read_text(encoding="utf-8"))
    _check(x, grid, lock)
    tables = summarize(x)
    for stem, table in tables.items():
        table.to_csv(folder / (stem + ".csv"), index=False, float_format="%.17g", lineterminator="\n")
    pairs = tables["paired"]
    n = int(pairs.n_histories.iloc[0])
    caption = f"Mean and pointwise 95% CI over {n} paired histories"
    if n != 32:
        caption = "Smoke test only   /   " + caption
    style = {"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK, "axes.labelcolor": INK,
             "xtick.color": INK, "ytick.color": INK, "pdf.fonttype": 42}
    with rc_context(style):
        for stem, fig in [("24_threshold", _threshold(grid, lock, pairs)), ("25_mismatch", _mismatch(pairs))]:
            fig.text(.97, .025 if stem.startswith("24") else .95, caption, va="center", ha="right", size=7.5)
            fig.savefig(folder / (stem + ".png"), dpi=360)
            fig.savefig(folder / (stem + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
