"""Single-worker matched persistence study. Run from Paper_01_AFH, never with -O."""
import argparse
from pathlib import Path
import platform
from time import monotonic

import study26 as s
import numpy as np
import pandas as pd
import scipy

import evaluate
import models
import plot26
import report26
from afh.validation import new_destination
from check26 import audit, verify, verify_calibration, verify_nominal_schedules

STEM = "26_matched_persistence"


def progress(label, i, n, key, began):
    print(f"{label} {i:02d}/{n} | {key} | elapsed {monotonic()-began:.1f} s", flush=True)


def freeze(out, links, count, mode, began):
    """Commit to the three calibration results before any evaluation forecasts."""
    rows, settings = [], {}
    for tau in s.TAUS:
        costs = []
        for i, (uid, phase) in enumerate(links, 1):
            costs.append(s.calibration_cell(uid, phase, tau, count))
            progress("calibration", i, len(links), (tau, uid, phase), began)
        sweep, lock = s.matched(costs)
        settings[str(tau)] = lock
        rows.extend(dict(tau_us=tau, factor=f, frac36=x, changes=y)
                    for f, (x, y) in zip(models.GRID, sweep, strict=True))
        print(f"{tau} us | schedule-only selection {lock}", flush=True)
    s.write_table(pd.DataFrame(rows), out / "calibration.csv")
    s.write(out / "frozen_factors.json", dict(settings=settings,
                                             calibration_sha256=s.sha(out / "calibration.csv")))
    verify_calibration(out, mode)
    return s.sha(out / "frozen_factors.json")


def cell_file(out, key):
    return out / "work" / ("maps_%d_%d_%d.npz" % key)


def plan_all(out, cells, count, mode, locks, began):
    """Write all activation traces before generating any held radio draw."""
    entries = []
    for i, (tau, uid, phase) in enumerate(cells, 1):
        key = (tau, uid, phase)
        selected = s.schedules(uid, phase, tau, count, locks[str(tau)]["factor"])
        bundle = {}
        for name, (active, decisions) in selected.items():
            bundle[name] = active
            bundle.update({name + "_" + k: v for k, v in decisions.items()})
            entries.append(dict(tau_us=tau, uid=uid, phase=phase, policy=name,
                                sha256=evaluate.digest(active), changes=int(decisions["changed"].sum()),
                                traces=[evaluate.digest(trace) for trace in active]))
        with cell_file(out, key).open("xb") as handle:
            np.savez_compressed(handle, **bundle)
        progress("schedule", i, len(cells), key, began)
    s.write(out / "schedule_lock.json", entries)
    if mode == "full":
        verify_nominal_schedules(entries)
        print("PASS 126 B2-A/B5-R Stage 23 link digests and 2,016 Stage 24 session digests")
    return s.sha(out / "schedule_lock.json")


def recover(path, entries):
    """Verify the actual expanded maps again before passing them to the radio."""
    selected = {}
    with np.load(path, allow_pickle=False) as bundle:
        for name in s.POLICIES:
            active = bundle[name]
            decisions = {k[len(name)+1:]: bundle[k] for k in bundle if k.startswith(name + "_")}
            assert evaluate.digest(active) == entries[name]["sha256"]
            s.check_trace(active, decisions)
            selected[name] = active, decisions
    return selected


def fresh_rows(key, selected, paths, factor):
    """Score a locked schedule on the common, correctly specified S0 paths."""
    tau, uid, phase = key
    radio, plan = models.receiver(phase), models.planned(uid)
    # Only the common Markov table is needed for the evaluation-window diagnostic.
    reference = models.event_tables(plan, models.forward(phase, p=.1, tau=tau))[1]
    cache = {}
    rows = []
    for j, path in enumerate(paths):
        c0 = int(models.TRUTH[j])
        indices = (c0 + evaluate.E) % models.MOD
        for name, entry in selected.items():
            # The inherited routine computes both conditional risk and sampled
            # receiver/confirmation flags. Its cache is local to this physical cell.
            stats = evaluate.held_metrics(radio, plan, path, entry, j, indices, reference, None, cache)
            rows.append(dict(case="nominal", uid=uid, phase=phase, j=j, c0=c0, policy=name,
                             factor=factor if name == "B2-M" else 1., **stats))
    return pd.DataFrame(rows)


def replay(out, mode, cells, count, seed, locks, began):
    entries = {(r["tau_us"], r["uid"], r["phase"], r["policy"]): r
               for r in s.read(out / "schedule_lock.json")}
    all_rows, traffic_rows = [], []
    if mode == "full":
        anchor = s.archive()
        prior = s.table(s.OLD, "traffic").query("kind == 'nominal'").set_index("j")
    # Keep only one persistence level of paired paths resident at a time.
    for tau in s.TAUS:
        source = s.source(mode, tau)
        paths = [s.path(tau, j, seed) for j in range(count)]
        metadata = []
        for j, (labels, busy, uniforms, meta) in enumerate(paths):
            assert np.all(labels == 3) and busy.shape == uniforms.shape == (3, 6000, 4)
            assert meta["tau_us"] == tau and meta["j"] == j
            if source == "stage24_archive":
                # Regenerate only the path fingerprints, never the nominal outcomes.
                assert all(meta[k] == prior.loc[j, k] for k in s.HASHES)
            metadata.append(dict(kind="nominal", source=source, **meta))
        traffic_rows.extend(metadata)
        for i, key in enumerate(cells, 1):
            if key[0] != tau:
                continue
            _, uid, phase = key
            chosen = recover(cell_file(out, key), {p: entries[(*key, p)] for p in s.POLICIES})
            if source == "stage24_archive":
                frame = anchor.loc[anchor.uid.eq(uid) & anchor.phase.eq(phase)].copy()
            else:
                frame = fresh_rows(key, chosen, paths, locks[str(tau)]["factor"])
            # Associate each row with the same shared radio inputs and verify
            # the selected K, guard and update counts even on the archived rows.
            for row in frame.itertuples():
                maps, dec = chosen[row.policy]
                assert row.schedule_sha256 == evaluate.digest(maps[row.j])
                assert row.changes == dec["changed"][row.j].sum()
                assert row.guard_holds == dec["held"][row.j].sum()
                assert row.fallback_count == dec["fallback"][row.j].sum()
                assert row.frac36 == (maps[row.j] != 0).mean()
            frame["source"], frame["tau_us"] = source, tau
            for k in s.HASHES:
                frame[k] = frame.j.map({j: meta[k] for j, meta in enumerate(metadata)})
            assert len(frame) == 3 * count
            all_rows.append(frame)
            progress(source, i, len(cells), key, began)
        del paths
    rows = pd.concat(all_rows, ignore_index=True).sort_values(["tau_us", "uid", "phase", "j", "policy"])
    s.write_table(rows, out / "sessions.csv")
    s.write_table(pd.DataFrame(traffic_rows), out / "traffic.csv")


def run(mode, destination, smoke=None):
    began = monotonic()
    inputs, code = s.inputs(), s.code()
    if mode == "full":
        if smoke is None:
            raise ValueError("Supply a completed, verified --smoke folder")
        verify(smoke, "smoke")
    links, count = s.design(mode)
    cells = [(t, u, p) for t in s.TAUS for u, p in links]
    seed = s.P["seed_" + mode]
    out = new_destination(destination, s.ROOT)
    out.mkdir(parents=True)
    (out / "work").mkdir()
    plan = dict(mode=mode, seed=seed, protocol=s.P, links=links, histories=count,
                workers=1, code=code, inputs=inputs, python=platform.python_version(),
                numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__,
                smoke_manifest=s.sha(smoke / "completed.json") if mode == "full" else None)
    s.write(out / "plan.json", plan)
    print(f"{mode} | {len(cells)} cells, {count} histories, seed {seed}", flush=True)
    calibration_hash = freeze(out, links, count, mode, began)
    locks = s.read(out / "frozen_factors.json")["settings"]
    schedule_hash = plan_all(out, cells, count, mode, locks, began)
    fence = {"plan.json": s.sha(out / "plan.json"), "calibration.csv": s.sha(out / "calibration.csv"),
             "frozen_factors.json": calibration_hash, "schedule_lock.json": schedule_hash}
    s.write(out / "replay_lock.json", fence)
    print("Locked before replay", fence, flush=True)
    replay(out, mode, cells, count, seed, locks, began)
    assert all(s.sha(out / file) == h for file, h in fence.items())
    report26.build(out)
    checks = audit(out, mode)
    plot26.save(out)
    assert s.inputs() == inputs and s.code() == code
    s.write(out / "validation.json", checks)
    files = {f.name: s.sha(f) for f in sorted(out.iterdir()) if f.is_file()}
    elapsed = round(monotonic() - began, 3)
    s.write(out / "completed.json", dict(mode=mode, rows=checks["rows"], files=files,
                                         seconds=elapsed, code=code))
    verify(out, mode)
    print(f"PASS {mode} | {checks['rows']} rows | {elapsed} s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=["smoke", "full"], required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--smoke", type=Path)
    args = cli.parse_args()
    run(args.mode, args.out, args.smoke)
