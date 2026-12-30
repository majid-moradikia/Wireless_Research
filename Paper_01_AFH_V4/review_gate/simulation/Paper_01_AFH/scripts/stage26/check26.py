"""Verify a Stage 26 package without rerunning any delivery simulations."""
import argparse
from pathlib import Path
import study26 as s
import numpy as np
import pandas as pd
import models
import policy
import report26


def verify_calibration(out, mode):
    """Recover the locked choices from operating costs alone."""
    locked = s.read(out / "frozen_factors.json")
    assert locked["calibration_sha256"] == s.sha(out / "calibration.csv")
    grid = s.table(out, "calibration")
    assert len(grid) == 300
    for tau in s.TAUS:
        g = grid.loc[grid.tau_us.eq(tau)].reset_index(drop=True)
        np.testing.assert_array_equal(g.factor, models.GRID)
        item = locked["settings"][str(tau)]
        target = [item["target_fraction"], item["target_changes"]]
        assert item["n_links"] == len(s.design(mode)[0])
        assert policy.match(g.factor, g[["frac36", "changes"]], target) == item["factor"]
        if mode == "full" and tau == 2000:
            ref = s.read(s.OLD / "factor.json")
            assert all(ref[k] == v for k, v in item.items())
            pd.testing.assert_frame_equal(g.drop(columns="tau_us"), s.table(s.OLD, "calibration"),
                                          check_exact=True)
    return locked["settings"]


def verify_nominal_schedules(entries):
    """Schedules depend on the modeled law, independent of the seed of the path."""
    prior = {(r["tau_us"], r["uid"], r["phase"]): r["hashes"]
             for r in s.read(s.ROBUST / "schedule_lock.json")}
    archived = s.archive().set_index(["uid", "phase", "policy", "j"], verify_integrity=True)
    n23 = n24 = 0
    for entry in entries:
        t, u, p, name = (entry[k] for k in ("tau_us", "uid", "phase", "policy"))
        if name in ("B2-A", "B5-R"):
            assert entry["sha256"] == prior[t, u, p][name], (t, u, p, name)
            n23 += 1
        if t == 2000:
            for j, digest in enumerate(entry["traces"]):
                assert digest == archived.at[(u, p, name, j), "schedule_sha256"]
                n24 += 1
    assert (n23, n24) == (126, 2016)


def check_anchor(x, tables):
    """Require original nominal values exactly, including integer outcomes."""
    old = s.archive()
    keys = ["uid", "phase", "j", "policy"]
    current = x[x.tau_us.eq(2000)][old.columns]
    pd.testing.assert_frame_equal(current.sort_values(keys).reset_index(drop=True),
                                  old.sort_values(keys).reset_index(drop=True), check_exact=True)
    for name, key in [("summary", "policy"), ("paired", "comparator")]:
        a = tables[name].query("tau_us == 2000").set_index(key)
        b = s.table(s.OLD, name).query("case == 'nominal'").set_index(key).loc[a.index]
        # Stage 26 has a different primary contrast. Compare every shared numeric field.
        fields = a.select_dtypes("number").columns.intersection(b.columns)
        np.testing.assert_allclose(a[fields], b[fields], rtol=1e-13, atol=1e-14, equal_nan=True)


def audit(out, mode):
    plan = s.read(out / "plan.json")
    links, count = s.design(mode)
    assert plan["mode"] == mode and plan["seed"] == s.P["seed_" + mode]
    assert plan["protocol"] == s.P and plan["links"] == list(map(list, links))
    assert plan["histories"] == count and plan["workers"] == 1
    assert plan["code"] == s.code() and plan["inputs"] == s.inputs()
    fence = s.read(out / "replay_lock.json")
    assert set(fence) == {"plan.json", "calibration.csv", "frozen_factors.json", "schedule_lock.json"}
    assert all(s.sha(out / k) == h for k, h in fence.items())
    locks = verify_calibration(out, mode)
    x, paths = s.table(out, "sessions"), s.table(out, "traffic")
    for data in (x, paths):
        assert np.isfinite(data.select_dtypes("number")).all().all()
        assert (data.source == data.tau_us.map(lambda t: s.source(mode, t))).all()
    assert len(x) == 9 * len(links) * count and len(paths) == 3 * count
    assert x.groupby(["tau_us", "policy"]).size().eq(len(links)*count).all()
    assert (x.c0 == x.j * 2048).all()
    assert (x["case"] == "nominal").all() and not x.lag_transitions.any()
    assert (paths["pi"] == .1).all() and not paths.dynamic.any()
    np.testing.assert_allclose(paths.external_theory_lag1ms, np.exp(-1000/paths.tau_us))
    np.testing.assert_allclose(paths.collocated_theory_lag1ms, np.exp(-.5))
    for field in ("uniform_sha256", "collocated_sha256"):
        assert paths.groupby("j")[field].nunique().eq(1).all()
        assert paths[field].nunique() == count
    assert paths.external_sha256.nunique() == len(paths)
    matched = x.merge(paths, on=["tau_us", "j", *s.HASHES], validate="m:1")
    assert len(matched) == len(x)
    entries = s.read(out / "schedule_lock.json")
    assert len(entries) == 9 * len(links)
    index = {(r["tau_us"], r["uid"], r["phase"], r["policy"]): r for r in entries}
    assert len(index) == len(entries)
    for key, group in x.groupby(["tau_us", "uid", "phase", "policy"]):
        assert group.sort_values("j").schedule_sha256.tolist() == index[key]["traces"]
        assert group.changes.sum() == index[key]["changes"]
        expected = 1. if key[3] != "B2-M" else locks[str(key[0])]["factor"]
        assert group.factor.eq(expected).all()
    tables = report26.summarize(x)
    for name, expected in tables.items():
        observed = s.table(out, name)
        pd.testing.assert_frame_equal(expected, observed, check_dtype=False, check_exact=False,
                                      atol=1e-12, rtol=1e-12)
    if mode == "full":
        verify_nominal_schedules(entries)
        check_anchor(x, tables)
    return dict(status="PASS", mode=mode, rows=len(x), fresh=int((x.source != "stage24_archive").sum()),
                archived=int((x.source == "stage24_archive").sum()), histories=count, paths=len(paths),
                complete_windows_per_session=119, frames=int(x.n_frames.sum()),
                trace_hashes=len(x), stage23_digests=126 if mode == "full" else 0,
                stage24_cost_rows=100 if mode == "full" else 0,
                assessment_changes=int(x.changes.sum()), report_tables=len(tables))


def verify(out, mode):
    done = s.read(out / "completed.json")
    assert done["mode"] == mode and done["code"] == s.code()
    assert set(done["files"]) == {p.name for p in out.iterdir() if p.is_file()} - {"completed.json"}
    for key, h in done["files"].items():
        assert Path(key).name == key and s.sha(out / key) == h, key
    result = audit(out, mode)
    assert result == s.read(out / "validation.json") and done["rows"] == result["rows"]
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("--mode", choices=["smoke", "full"], default="full")
    args = cli.parse_args()
    print(verify(args.folder, args.mode))
