"""Verify the matched and sensitivity contrasts, including the post hoc replay."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel, t

here = Path(__file__).resolve().parent
study = here / "data" / "matched"
replay = study
if not study.is_dir():
    study = here.parent / "results" / "stage24_25"
    replay = here
read = lambda p: pd.read_csv(p, float_precision="round_trip")
check = lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-10)
pairs, blocks, summary = (read(study / (stem + ".csv")) for stem in ("paired", "blocks", "summary"))
assert pairs.is_primary.sum() == 1 and len(pairs) == 21
assert summary.n_cells.eq(21).all() and summary.n_histories.eq(32).all()
assert not blocks.duplicated(["case", "comparator", "j"]).any()
raw = []
for row in pairs.itertuples():
    costs = summary[summary.case == row.case].set_index("policy")
    group = blocks[(blocks.case == row.case) & (blocks.comparator == row.comparator)]
    assert len(group) == 32
    check(costs.at["B5-R", "risk_ppm"] - costs.at[row.comparator, "risk_ppm"], row.delta_ppm)
    check((costs.at["B5-R", "frac36"] - costs.at[row.comparator, "frac36"]) * 100,
          row.delta_frac36_pp)
    diff = group.delta_ppm
    res = ttest_rel(diff, np.zeros(32))
    check([diff.mean(), *res.confidence_interval(), res.pvalue],
          [row.delta_ppm, row.lo_ppm, row.hi_ppm, row.p_raw])
    if row.case != "nominal" and row.comparator == "B2-M":
        raw.append((res.pvalue, row.p_holm))
assert len(raw) == 9
prior = 0
for rank, (p, adjusted) in enumerate(sorted(raw)):
    prior = max(prior, min(1, p * (len(raw) - rank)))
    check(prior, adjusted)

summary = read(replay / "decisions.csv").set_index("decision")
detail = read(replay / "by_link_and_history.csv")
assert len(detail) == 21 * 32 * 4
assert detail.groupby(["uid", "phase", "j"]).events.sum().eq(6000).all()
assert not detail.duplicated(["uid", "phase", "j", "decision"]).any()
counts = detail.groupby("decision").events.sum()
grouped = detail.groupby(["j", "decision"]).contribution_ppm.mean().unstack()
for tab in (counts, grouped):
    tab["Only one policy excludes"] = tab["Only B5-R excludes"] + tab["Only B2-M excludes"]
    tab["All events"] = tab["Only one policy excludes"] + tab["Different exclusions"] + tab["Same map"]
check(counts.reindex(summary.index), summary.events)
check(summary.events * 100 / 4032000, summary.event_pct)
avg = grouped.mean().reindex(summary.index)
half = grouped.std(ddof=1).reindex(summary.index) * t.ppf(.975, 31) / np.sqrt(32)
check(np.column_stack([avg, avg-half, avg+half]), summary[["delta_ppm", "lo_ppm", "hi_ppm"]])
nominal = blocks[(blocks.case == "nominal") & (blocks.comparator == "B2-M")].set_index("j")
check(grouped["All events"].sort_index(), nominal.delta_ppm.sort_index())
print("Verified 21 paired contrasts, nine Holm adjustments and the 32 history totals.")
print(summary.round(5).to_string())
