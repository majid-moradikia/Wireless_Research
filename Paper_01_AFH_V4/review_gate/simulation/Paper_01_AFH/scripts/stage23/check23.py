"""Verify a completed Stage 23 run in place, including its paired analysis."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from afh.context import project_root
from run23 import PLAN, check_inputs, digest, grid, verify_anchor


def verify(folder: Path, mode: str):
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    root = project_root()
    manifest = json.loads((folder / "completed.json").read_text(encoding="utf-8"))
    assert manifest["plan"] == PLAN and manifest["code"] == check_inputs(root)
    assert manifest["mode"] == mode and manifest["seed"] == PLAN["seed_" + mode]
    assert manifest["cells"] == len(grid(mode))
    assert manifest["rows"] == {"anchor": 96, "smoke": 12, "full": 9216}[mode]
    for name, sha in manifest["tables"].items():
        assert Path(name).name == name and name.endswith(".csv")
        assert digest((folder / name).read_bytes()) == sha, name

    def read(name):
        file = f"23_{name}.csv"
        assert file in manifest["tables"]
        data = pd.read_csv(folder / file, float_precision="round_trip")
        assert not data.isna().any().any() and np.isfinite(data.select_dtypes("number")).all().all()
        return data

    key = ["uid", "phase", "tau_us", "j"]
    raw, part = read("sessions"), read("mechanism")
    traffic, radio, cov = read("traffic"), read("radio"), read("coverage")
    J = 2 if mode == "smoke" else 32
    cases = set(grid(mode))
    expected = {(*k, j, pol) for k in cases for j in range(J) for pol in PLAN["policies"]}
    assert len(raw) == len(expected) == manifest["rows"]
    assert set(raw[key + ["policy"]].itertuples(index=False, name=None)) == expected
    assert (raw.c0 == raw.j * 2048).all() and raw.n_frames.eq(6000).all()
    assert raw.n_complete.eq(119).all() and raw.common_pass_fraction.between(0, 1).all()
    assert raw.risk.between(0, 1).all() and raw.miss_count.between(0, 6000).all()
    assert (raw.cid == raw.uid.map(lambda u: "0x" + PLAN["channel_id_hex"][u])).all()
    assert len(cov) == len(cases) and set(cov[key[:3]].itertuples(index=False, name=None)) == cases
    assert (cov.b3_pass + cov.b3_none == 65536).all()
    assert (cov.b3_only - cov.b2_only == cov.b3_pass - cov.b2_pass).all()
    assert (cov.b3_only_fixed36 - cov.b2_only_fixed36 == cov.b3_fixed36_pass - cov.b2_fixed36_pass).all()
    assert (cov.b3_only == cov[["full_to_reduced", "other_exclusion", "b2_unavailable",
                                "reduced_to_full"]].sum(axis=1)).all()
    assert len(radio) == 37 * len({(p, tau) for _, p, tau in cases})
    assert radio.groupby(["phase", "tau_us"]).channel.nunique().eq(37).all()
    assert len(traffic) == J * len({tau for _, _, tau in cases})
    assert traffic.groupby("tau_us").j.nunique().eq(J).all()
    assert traffic.groupby("j")[["uniform_sha256", "collocated_sha256"]].nunique().eq(1).all().all()
    assert traffic.external_sha256.nunique() == len(traffic)
    np.testing.assert_allclose(traffic.external_theory_lag1ms, np.exp(-1000 / traffic.tau_us))
    np.testing.assert_allclose(traffic.collocated_theory_lag1ms, np.exp(-.5))
    print("Average realized occupancy by external correlation time (us)")
    print(traffic.groupby("tau_us")[["external_occupancy", "collocated_occupancy"]].mean().to_string())

    # The four map cases must partition every frame and reconstruct the paired effect.
    z = raw.pivot(index=key, columns="policy", values="risk").sort_index()
    delta = (z["B5-R"] - z["B2-A"]) * 1e6
    assert set(part.category) == {"same_map", "b2_full_b5_reduced", "b2_reduced_b5_full", "different_reduced"}
    assert not part.duplicated(key + ["category"]).any() and len(part) == 4 * len(delta)
    assert part.loc[part.category == "same_map", "contribution_ppm"].eq(0).all()
    sums = part.groupby(key)[["frames", "contribution_ppm"]].sum().sort_index()
    assert sums.index.equals(z.index) and sums.frames.eq(6000).all()
    np.testing.assert_allclose(sums.contribution_ppm, delta, atol=1e-8, rtol=5e-10)

    if mode == "anchor":
        verify_anchor(root, raw, cov.iloc[0].to_dict())
    if mode == "full":
        summary, cells, blocks = read("summary"), read("cells"), read("blocks")
        x, xi = read("interaction_blocks"), read("interaction")
        assert (len(summary), len(cells), len(blocks), len(x), len(xi)) == (9, 96, 288, 96, 3)
        assert summary.is_primary.sum() == 1
        primary = summary.loc[summary.is_primary].iloc[0]
        assert (primary["subset"], primary.tau_us, primary.n_cells) == ("new_both", 2000, 21)
        means = delta.groupby(level=key[:3]).mean().sort_index()
        np.testing.assert_allclose(means, cells.set_index(key[:3]).delta_ppm.sort_index(), atol=1e-10, rtol=1e-12)

        def compare(vals, r, label):
            a = np.array(vals)
            assert len(a) == 32
            avg = a.mean()
            radius = t.ppf(.975, 31) * a.std(ddof=1) / np.sqrt(32)
            np.testing.assert_allclose([avg, avg - radius, avg + radius],
                                       [r[label], r.lo_ppm, r.hi_ppm], atol=1e-10, rtol=1e-12)

        for name, mask in {
            "all": lambda u, p: True,
            "new_both": lambda u, p: u > 0 and p > 0,
            "original": lambda u, p: u == p == 0,
        }.items():
            d = delta.reset_index(name="difference")
            d = d.loc[[mask(u, p) for u, p in zip(d.uid, d.phase)]]
            wide = d.groupby(["j", "tau_us"]).difference.mean().unstack()
            for tau in PLAN["tau_external_us"]:
                a = blocks.loc[(blocks.subset == name) & (blocks.tau_us == tau)].sort_values("j")
                np.testing.assert_allclose(wide[tau], a.delta_ppm, atol=1e-10, rtol=1e-12)
                r = summary.loc[(summary.subset == name) & (summary.tau_us == tau)].iloc[0]
                compare(wide[tau], r, "delta_ppm")
            long_short = wide[8000] - wide[250]
            np.testing.assert_allclose(long_short, x.loc[x.subset == name].sort_values("j").interaction_ppm,
                                       atol=1e-10, rtol=1e-12)
            compare(long_short, xi.loc[xi.subset == name].iloc[0], "interaction_ppm")
        print("Primary paired difference per million, with pointwise bounds")
        print(primary[["delta_ppm", "lo_ppm", "hi_ppm", "cells_lower", "cells_tied", "cells_higher"]])
    print("PASS", mode, "table and pairing checks")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--mode", required=True, choices=["anchor", "smoke", "full"])
    args = parser.parse_args()
    verify(args.folder, args.mode)
