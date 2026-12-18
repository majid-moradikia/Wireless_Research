"""Decompose the nominal B5-R vs B2-M result using the committed inputs.

Run with the Paper_01_AFH folder as the current directory. See README.md.
The script only reads the checkout and writes two files to a new output folder.
"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json
import os
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path.cwd()
RUN = ROOT / "results" / "stage24_25"
sys.path[:0] = [str(ROOT / name) for name in ("scripts/stage24_25", "scripts/stage23", "src")]

import numpy as np
import pandas as pd
from scipy.stats import t

from evaluate import E, build_schedules, digest, paired_paths
from models import TRUTH, event_tables, forward, planned, receiver, tick_scores

CATEGORIES = ("Same map", "Only B5-R excludes", "Only B2-M excludes", "Different exclusions")


def replay(uid):
    """Recreate the two decided maps, then compute delivery risk on each shared path."""
    plan = json.loads((RUN / "plan.json").read_text(encoding="utf-8"))
    lock = json.loads((RUN / "factor.json").read_text(encoding="utf-8"))
    assert plan["mode"] == "full" and plan["trajectories"] == len(TRUTH) == 32
    seed = plan["seed"]
    factors = {"B2-A": 1., "B2-M": lock["factor"], "B2-U": lock["changes_factor"], "B5-R": 1.}
    frame = pd.read_csv(RUN / "sessions.csv", float_precision="round_trip")
    selected = frame[(frame["case"] == "nominal") & (frame.uid == uid)]
    archive = selected.set_index(["phase", "policy", "j"])
    assert archive.index.is_unique
    hops = planned(uid)
    rows = []
    for phase in (1, 2, 3):
        radio = receiver(phase)
        tables = event_tables(hops, forward(phase))
        scores = [tick_scores(table, TRUTH) for table in tables]
        schedules = build_schedules("nominal", TRUTH, seed, factors, scores, None)
        for j, path in enumerate(paired_paths("nominal", len(TRUTH), seed)):
            results = []
            for policy in ("B5-R", "B2-M"):
                maps = schedules[policy][0][j]
                saved = archive.loc[(phase, policy, j)]
                assert digest(maps) == saved.schedule_sha256
                assert len(maps) == saved.n_frames == 6000
                channels = hops[maps, (TRUTH[j] + E) % len(hops[0])]
                # Given the realized Wi-Fi overlap, miss means all four DATA
                # opportunities fail. ACK loss alone cannot cause a receiver miss.
                q_data = radio.eval(channels, *path[1])[2]
                risk = q_data.prod(axis=1) * 1e6
                np.testing.assert_allclose(risk.mean(), saved.risk_ppm, atol=1e-9, rtol=1e-10)
                results.append((maps, risk))
            (left, risk_l), (right, risk_r) = results
            masks = [left == right, (left != 0) & (right == 0), (left == 0) & (right != 0),
                     (left != right) & (left != 0) & (right != 0)]
            assert np.all(sum(masks) == 1)
            np.testing.assert_array_equal(risk_l[masks[0]], risk_r[masks[0]])
            for label, mask in zip(CATEGORIES, masks):
                rows.append(dict(uid=uid, phase=phase, j=j, decision=label,
                                 events=int(mask.sum()), contribution_ppm=float(
                                     (risk_l[mask] - risk_r[mask]).sum() / len(maps))))
    return rows


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--jobs", type=int, choices=range(1, 9), default=2)
    args = cli.parse_args()
    if not __debug__ or args.out.exists() or args.out.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError("Enable assertions and choose a new output folder outside Paper_01_AFH.")
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        detail = pd.DataFrame([row for group in pool.map(replay, range(1, 8)) for row in group])
    assert len(detail) == 21 * 32 * 4 and detail.events.sum() == 4032000
    # The same 32 histories are shared across links. Reduce across links first.
    blocks = detail.groupby(["j", "decision"]).contribution_ppm.mean().unstack()[list(CATEGORIES)]
    totals = detail.groupby("decision").events.sum()
    counts = [totals[k] for k in CATEGORIES]
    blocks["Only one policy excludes"] = blocks[CATEGORIES[1]] + blocks[CATEGORIES[2]]
    blocks["All events"] = blocks[list(CATEGORIES)].sum(axis=1)
    counts.extend([counts[1] + counts[2], sum(counts)])
    mean = blocks.mean()
    half = t.ppf(.975, 31) * blocks.std(ddof=1) / np.sqrt(32)
    summary = pd.DataFrame({"events": counts, "event_pct": np.array(counts) / 40320,
                            "delta_ppm": mean, "lo_ppm": mean - half, "hi_ppm": mean + half})
    primary = pd.read_csv(RUN / "paired.csv").query("is_primary").iloc[0]
    np.testing.assert_allclose(summary.iloc[-1, 2:].values.astype(float),
                               [primary.delta_ppm, primary.lo_ppm, primary.hi_ppm],
                               atol=1e-9, rtol=1e-10)
    args.out.mkdir(parents=True, exist_ok=False)
    detail.to_csv(args.out / "by_link_and_history.csv", index=False)
    summary.to_csv(args.out / "decisions.csv")
    print(summary.round(6).to_string())


if __name__ == "__main__":
    main()
