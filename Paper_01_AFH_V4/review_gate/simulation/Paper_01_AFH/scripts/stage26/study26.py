"""Adapter for the frozen Stage 24 model. Only external persistence varies."""
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# The inherited research scripts use sibling imports. Prefer this checkout.
sys.path[:0] = [str(ROOT / location) for location in
                ("src", "scripts", "scripts/stage24_25", "scripts/stage23")]
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["MPLBACKEND"] = "Agg"

import numpy as np
import pandas as pd

import models
import policy
import run as original
import run23
import traffic

OLD = ROOT / "results/stage24_25"
ROBUST = ROOT / "results/stage23"
P = json.loads((HERE / "protocol.json").read_bytes())
TAUS = P["external_tau_us"]
POLICIES = P["policies"]
HASHES = ["external_sha256", "collocated_sha256", "busy_sha256", "uniform_sha256"]


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def table(folder, name):
    """Round-trip parsing preserves the archived binary64 values."""
    return pd.read_csv(folder / (name + ".csv"), float_precision="round_trip")


def write_table(frame, path):
    frame.to_csv(path, mode="x", index=False, float_format="%.17g", lineterminator="\n")


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(obj, stream, allow_nan=False, sort_keys=True, indent=2)
        stream.write("\n")


def design(mode):
    if mode not in ("smoke", "full"):
        raise ValueError("Choose smoke or full")
    grid = list(product(P["held_uid"], P["phase_quarter_turns"]))
    return (grid, 32) if mode == "full" else (grid[:1], 2)


def source(mode, tau):
    if mode == "smoke":
        return "smoke"
    return "stage24_archive" if tau == 2000 else "stage26_new"


def inputs():
    """Fail before use if the reviewed code, data or either archive has drifted."""
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    assert models.ROOT == ROOT and original.ROOT == ROOT
    inherited = original.source_check()  # includes verify_results integrity and Stage 23
    original.validate(OLD, "full", inherited)
    manifests = [(ROBUST / "SHA256SUMS.txt", P["stage23_manifest_sha256"]),
                 (ROOT / "docs/STAGES24_25_SHA256SUMS.txt", P["stage24_25_manifest_sha256"])]
    hashes = dict(run23.PLAN["input_sha256"])
    for file, expected in manifests:
        assert sha(file) == expected, file.name
        hashes[file.relative_to(ROOT).as_posix()] = expected
        for line in file.read_text(encoding="utf8").splitlines():
            h, rel = line.split("  ", 1)
            assert sha(ROOT / rel) == h, rel
            hashes[rel] = h
    for path in (ROOT / "src/afh").glob("*.py"):
        hashes[path.relative_to(ROOT).as_posix()] = sha(path)
    plan = read(OLD / "plan.json")
    assert plan["protocol"] == models.PROTOCOL and plan["code"] == inherited
    assert plan["mode"] == "full" and plan["seed"] == P["seed_full"] == 25012411
    assert P["seed_smoke"] == 26012610 and P["seed_full"] != run23.PLAN["seed_full"]
    assert plan["trajectories"] == P["histories"] == 32
    assert plan["links"] == [list(k) for k in design("full")[0]]
    assert P["nominal"]["factor"] == read(OLD / "factor.json")["factor"] == .4
    assert P["nominal"]["target_fraction"] == read(OLD / "factor.json")["target_fraction"]
    for k in ("held_uid", "calibration_cids", "calibration_offset", "grid_hundredths"):
        assert P[k] == models.PROTOCOL[k]
    assert P["phase_quarter_turns"] == models.PROTOCOL["both_phase_quarter_turns"]
    assert P["held_cids"] == run23.PLAN["channel_id_hex"][1:]
    assert not set(P["held_cids"]).intersection(P["calibration_cids"])
    assert P["counter_stride"] == 2048 and P["calibration_offset"] == 1024
    np.testing.assert_array_equal(models.TRUTH, 2048 * np.arange(32))
    np.testing.assert_array_equal(models.CAL, models.TRUTH + 1024)
    assert not set(models.TRUTH).intersection(models.CAL)
    cfg = read(ROOT / "configs/pilot.json")
    for k in ("channel_count", "nse", "iso_interval_us", "subevent_spacing_us", "transport_deadline_us"):
        assert P[k] == cfg["ble"][k]
    assert P["phase_origin_rad"] == cfg["link"]["second_path_phase_rad"] == .8
    assert TAUS == [250, 2000, 8000] and P["collocated_tau_us"] == 2000
    assert P["external_busy"] == P["collocated_busy"] == .1 and P["scenario"] == "S0"
    assert POLICIES == ["B2-A", "B2-M", "B5-R"] and P["fraction_tolerance"] == .01
    assert (P["horizon"], P["lag"], P["events"], P["maps"], P["epsilon"]) == (
        policy.H, policy.L, policy.EVENTS, len(policy.BANK), policy.EPS)
    assert (P["restore_fraction"], P["restore_checks"], P["complete_windows"]) == (.8, 2, 119)
    return hashes


def code():
    return {f.name: sha(f) for f in [*sorted(HERE.glob("*.py")), HERE / "protocol.json"]}


def forecast(uid, phase, tau, count, calibration):
    """Use the same external kernel for the marginal product and ordered recursion."""
    assert tau in TAUS
    plan = models.planned(uid, calibration=calibration)
    kernel = models.forward(phase, p=P["external_busy"], tau=tau)
    events = models.event_tables(plan, kernel)
    starts = models.CAL if calibration else models.TRUTH
    return tuple(models.tick_scores(risk, starts[:count]) for risk in events)


def calibration_cell(uid, phase, tau, count):
    """Stage 24 calibration_cell with an explicit persistence and no path inputs."""
    marginal, ordered = forecast(uid, phase, tau, count, calibration=True)
    sweep = policy.operating(marginal, models.GRID).mean(axis=1)
    target = policy.operating(ordered, [1.])[0].mean(axis=0)
    return sweep, target


def matched(costs):
    """Use the original time-first rule without evaluating a B2-U policy."""
    sweep, target = (np.mean(x, axis=0) for x in zip(*costs))
    factor = policy.match(models.GRID, sweep, target)
    return sweep, dict(factor=factor, target_fraction=float(target[0]),
                       target_changes=float(target[1]), n_links=len(costs))


def schedules(uid, phase, tau, count, factor):
    """Apply the unchanged Stage 24 guard and expand proposals after the lag.

    The original nominal build_schedules() also emits B2-U. Select just the
    three requested policies here using exactly its schedule/expand calls.
    """
    scores = forecast(uid, phase, tau, count, calibration=False)
    results = {}
    for name in POLICIES:
        scale = factor if name == "B2-M" else 1.
        trial = policy.schedule(scores[int(name == "B5-R")], [scale])
        decisions = {k: a[0] for k, a in trial.items()}
        active = policy.expand(decisions["chosen"])
        check_trace(active, decisions)
        results[name] = active, decisions
    return results


def check_trace(active, decisions):
    """Every change is at the requested activation, including the partial tail."""
    assert active.dtype == np.uint8 and active.max() < 38
    assert not active[:, :policy.L].any()
    np.testing.assert_array_equal(active[:, policy.L::policy.H], decisions["chosen"])
    np.testing.assert_array_equal(active, policy.expand(decisions["chosen"]))
    np.testing.assert_array_equal((active[:, 1:] != active[:, :-1]).sum(1),
                                  decisions["changed"].sum(1))


def path(tau, j, seed):
    """Only the external dwell law changes. The collocated source stays at 2 ms."""
    assert tau in TAUS
    return traffic.draws(models.BLE, j, seed, tau_us=tau, law="markov", dynamic=False, pi=.1)


def archive():
    frame = table(OLD, "sessions")
    return frame.loc[frame["case"].eq("nominal") & frame.policy.isin(POLICIES)].copy()
