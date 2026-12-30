"""Independently reconstruct full Stage 26 results from the saved tables.

From Paper_01_AFH run
    python -B scripts/stage26/independent26.py results/stage26

An optional second argument names a new JSON report outside the study folder.
This audit reads the archived Stage 24 evidence and verifies the saved outputs
without importing a simulator, a project helper, pandas or the report writer.
It never generates a radio path or changes a study file.
"""

import argparse
import csv
from hashlib import sha256
from itertools import product
import json
from math import exp, fsum, isclose, isfinite, sqrt
from pathlib import Path
from statistics import fmean, median, stdev

from scipy.special import betainc, stdtrit


TAUS = (250, 2000, 8000)
HISTORIES = range(32)
LINKS = tuple(product(range(1, 8), range(1, 4)))
A, M, R = POLICIES = ("B2-A", "B2-M", "B5-R")
N, WINDOWS, DECISIONS = 6000, 119, 120
SESSIONS = len(HISTORIES) * len(LINKS)
OFFERED = SESSIONS * N
ARCHIVE = Path("results/stage24_25")
PATH_FIELDS = ("busy_sha256", "uniform_sha256", "external_sha256", "collocated_sha256")
CONTRASTS = {
    "ppm": "risk_ppm", "frac36_pp": "frac36", "changes": "changes",
    "pass_pp": "pass_pct", "held_exceed_pp": "held_exceed_pct",
    "false_pass_pp": "false_pass_pct", "fallback_count": "fallback_count",
    "guard_holds": "guard_holds", "overshoot_ppm": "overshoot_ppm",
    "held_overshoot_ppm": "held_overshoot_ppm", "data": "data", "dup": "dup",
}
MEANS = (*CONTRASTS.values(), "factor", "miss_count", "model_ppm", "actual_data",
         "actual_dup", "response", "unconfirmed", "received_unconfirmed", "own_pass_pct")
MAX_ERRORS = {}


def close(name, actual, expected, atol=1e-10):
    """Check round-off and retain its magnitude for review."""
    actual = float(actual)
    assert isclose(actual, expected, rel_tol=1e-12, abs_tol=atol), (name, actual, expected)
    MAX_ERRORS[name] = max(MAX_ERRORS.get(name, 0.), abs(actual - expected))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(root, name):
    with (root / (name + ".csv")).open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            assert None not in row and None not in row.values(), name
            yield row


def index(root, name, fields, count):
    """Join by natural keys, regardless of the row order chosen by the runner."""
    result = {}
    for row in read(root, name):
        key = tuple(row[k] if k in ("policy", "comparator") else int(row[k]) for k in fields)
        assert key not in result, (name, key)
        result[key] = row
    assert len(result) == count, (name, len(result), count)
    return result


def identical(current, archived):
    """Allow equivalent numeric formatting but no rounding of archived values."""
    for name, old in archived.items():
        new = current[name]
        if new != old:
            assert float(new) == float(old), (name, new, old)


def provenance(tau):
    return "stage24_archive" if tau == 2000 else "stage26_new"


def check_archive():
    manifest = Path("docs/STAGES24_25_SHA256SUMS.txt")
    assert digest(manifest) == "6c9c584952a68b3cf85038049b980e189042ac9e8b801a18ecf3d4d243966f4f"
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        assert digest(Path(name)) == expected, name
    assert json.loads((ARCHIVE / "plan.json").read_bytes())["seed"] == 25012411
    rows = {(int(r["uid"]), int(r["phase"]), int(r["j"]), r["policy"]): r
            for r in read(ARCHIVE, "sessions") if r["case"] == "nominal" and r["policy"] in POLICIES}
    assert len(rows) == 2016
    return rows


def check_calibration(folder):
    """Apply the exclusion-first tie rule to all 100 rows, before looking at replay."""
    locked = json.loads((folder / "frozen_factors.json").read_bytes())
    assert locked["calibration_sha256"] == digest(folder / "calibration.csv")
    grid = {}
    for row in read(folder, "calibration"):
        key = int(row["tau_us"]), float(row["factor"])
        assert key not in grid
        grid[key] = (float(row["frac36"]), float(row["changes"]))
        assert 0 <= grid[key][0] <= (N - 5) / N and 0 <= grid[key][1] <= DECISIONS
    factors = [k / 100 for k in range(1, 101)]
    assert set(grid) == set(product(TAUS, factors))
    archive = json.loads((ARCHIVE / "factor.json").read_bytes())
    for row in read(ARCHIVE, "calibration"):
        point = grid[2000, float(row["factor"])]
        for field, value in zip(("frac36", "changes"), point):
            close("nominal_sweep", value, float(row[field]), atol=1e-12)

    choices = {}
    for tau in TAUS:
        info = locked["settings"][str(tau)]
        assert info["n_links"] == 21
        if tau == 2000:
            assert info["factor"] == archive["factor"] == .40
            for field in ("target_fraction", "target_changes"):
                close("nominal_target", info[field], archive[field], atol=1e-12)

        def score(factor):
            fraction, changes = grid[tau, factor]
            return (round(abs(fraction - info["target_fraction"]), 12),
                    round(abs(changes - info["target_changes"]), 12), -factor)

        pick = min(factors, key=score)
        assert pick == info["factor"], (tau, pick, info)
        choices[tau] = pick
    return choices


def check_paths(folder):
    """The external paths change with persistence. The other streams stay paired."""
    paths = index(folder, "traffic", ("tau_us", "j"), 96)
    for row in read(ARCHIVE, "traffic"):
        if row["kind"] == "nominal":
            identical(paths[2000, int(row["j"])], row)
    for tau, j in product(TAUS, HISTORIES):
        r = paths[tau, j]
        assert r["source"] == provenance(tau) and r["law"] == "markov"
        assert float(r["pi"]) == .1 and r["dynamic"] == "False"
        assert int(r["phase_events"]) == int(r["lag_transitions"]) == 0
        for key in PATH_FIELDS:
            assert len(bytes.fromhex(r[key])) == 32
        close("external_lag", r["external_theory_lag1ms"], exp(-1000 / tau))
        close("collocated_lag", r["collocated_theory_lag1ms"], exp(-.5))
        for field in ("uniform_sha256", "collocated_sha256", "labels_sha256"):
            assert r[field] == paths[2000, j][field]
    for field, count in zip(PATH_FIELDS, (96, 32, 96, 32)):
        assert len({r[field] for r in paths.values()}) == count, field
    return paths


def check_session(row, policy, j, factor):
    assert int(row["c0"]) == 2048 * j and int(row["lag_transitions"]) == 0
    assert int(row["n_frames"]) == N and int(row["n_complete"]) == WINDOWS
    assert len(bytes.fromhex(row["schedule_sha256"])) == 32
    x = {k: float(row[k]) for k in (*MEANS, "actual_unconfirmed", "actual_received_unconfirmed")}
    assert all(isfinite(v) and v >= 0 for v in x.values())
    assert x["factor"] == (factor if policy == M else 1.)
    for field in ("fallback_count", "guard_holds", "changes"):
        assert x[field].is_integer() and x[field] <= DECISIONS
    assert x["guard_holds"] + max(x["fallback_count"], x["changes"]) <= DECISIONS
    # Every reduced window lasts 50 events, except a final partial window of 45.
    frames = round(x["frac36"] * N)
    close("reduced_frames", x["frac36"] * N, frames)
    assert 0 <= frames <= N - 5 and frames % 50 in (0, 45)
    counts = {}
    for field in ("pass_pct", "own_pass_pct", "false_pass_pct", "held_exceed_pct"):
        count = x[field] * WINDOWS / 100
        counts[field] = round(count)
        close("windows", count, counts[field])
        assert 0 <= counts[field] <= WINDOWS
    assert counts["own_pass_pct"] + x["fallback_count"] in (WINDOWS, DECISIONS)
    assert counts["false_pass_pct"] <= min(counts["own_pass_pct"], WINDOWS - counts["pass_pct"])
    for field in ("actual_unconfirmed", "actual_received_unconfirmed", "miss_count"):
        assert x[field].is_integer() and x[field] <= N
    assert x["actual_unconfirmed"] == x["actual_received_unconfirmed"] + x["miss_count"]
    close("probability", x["unconfirmed"], x["risk_ppm"] / 1e6 + x["received_unconfirmed"], 1e-14)
    assert x["unconfirmed"] <= 1
    for prefix in ("", "actual_"):
        assert 1 - 1e-12 <= x[prefix + "data"] <= 4 + 1e-12
        assert x[prefix + "dup"] <= x[prefix + "data"] - 1 + 1e-12
    for field in ("actual_data", "actual_dup"):
        close("sampled_attempts", x[field] * N, round(x[field] * N))
    return x


def sessions(folder, archived, factors, paths):
    table = index(folder, "sessions", ("tau_us", "uid", "phase", "j", "policy"), 6048)
    data = {}
    for tau, (u, p), j, policy in product(TAUS, LINKS, HISTORIES, POLICIES):
        row = table[tau, u, p, j, policy]
        assert row["source"] == provenance(tau)
        if tau == 2000:
            identical(row, archived[u, p, j, policy])
        for field in PATH_FIELDS:
            assert row[field] == paths[tau, j][field]
        data[tau, policy, (u, p), j] = check_session(row, policy, j, factors[tau])
    return data


def interval(values):
    """Two-sided Student limits across 32 history means, with 31 df."""
    assert len(values) == 32
    mean = fmean(values)
    half = float(stdtrit(31, .975)) * stdev(values) / sqrt(32)
    return mean, mean - half, mean + half


def probability(values):
    # Student's two-sided tail via the regularized incomplete beta function.
    sd = stdev(values)
    if sd == 0:
        return float(values[0] == 0)
    t_squared = 32 * (fmean(values) / sd) ** 2
    return float(betainc(15.5, .5, 31 / (31 + t_squared)))


def signs(row, values, prefix=""):
    observed = [sum(x < 0 for x in values), sum(x == 0 for x in values), sum(x > 0 for x in values)]
    assert observed == [int(row[prefix + name]) for name in ("lower", "tied", "higher")]
    return observed


def absolute(data, row, tau, policy):
    group = [data[tau, policy, g, j] for g, j in product(LINKS, HISTORIES)]
    history = [fmean(data[tau, policy, g, j]["risk_ppm"] for g in LINKS) for j in HISTORIES]
    assert row["source"] == provenance(tau)
    for field in MEANS:
        close("means", row[field], fmean(x[field] for x in group))
    risk = interval(history)
    for k, v in zip(("risk_ppm", "lo_ppm", "hi_ppm"), risk):
        close("absolute_interval", row[k], v)
    frames = sum(round(x["frac36"] * N) for x in group)
    close("mean_K", row["mean_K"], 37 - frames / OFFERED)
    moments = dict(expected_misses=risk[0] * OFFERED / 1e6,
                   expected_unconfirmed=N * fsum(x["unconfirmed"] for x in group),
                   expected_received_unconfirmed=N * fsum(x["received_unconfirmed"] for x in group))
    for field, value in moments.items():
        close("expected_counts", row[field], value)
    totals = dict(n_sessions=SESSIONS, n_histories=32, n_cells=21, offered=OFFERED,
                  windows=WINDOWS * SESSIONS, frames_K36=frames,
                  pass_total=sum(round(x["pass_pct"] * WINDOWS / 100) for x in group))
    for field, original in [("miss_total", "miss_count"), ("changes_total", "changes"),
                            ("guard_holds_total", "guard_holds"), ("fallback_total", "fallback_count"),
                            ("actual_unconfirmed", "actual_unconfirmed"),
                            ("actual_received_unconfirmed", "actual_received_unconfirmed")]:
        totals[field] = sum(int(x[original]) for x in group)
    for field, value in totals.items():
        assert int(row[field]) == value, (tau, policy, field)
    return dict(risk_interval=risk, **moments, **totals)


def contrast(data, tables, tau, comparator):
    """Subtract pairs before forming link and history summaries."""
    row = tables["paired"][tau, comparator]
    assert row["is_primary"] == str(tau == 8000 and comparator == M)
    assert int(row["n_histories"]) == 32 and int(row["n_cells"]) == 21
    assert row["source"] == provenance(tau)
    group = {p: {(g, j): data[tau, p, g, j] for g, j in product(LINKS, HISTORIES)}
             for p in (R, comparator)}
    report = {}
    for prefix, policy in (("b5r", R), ("comparator", comparator)):
        raw = group[policy]
        overall = fmean(x["risk_ppm"] for x in raw.values())
        report[prefix + "_ppm"] = overall
        close("paired_absolute", row[prefix + "_ppm"], overall)
        for g in LINKS:
            tab = tables["per_link"][tau, comparator, *g]
            close("link_absolute", tab[prefix + "_ppm"], fmean(raw[g, j]["risk_ppm"] for j in HISTORIES))
            assert int(tab[prefix + "_misses"]) == sum(raw[g, j]["miss_count"] for j in HISTORIES)
        for j in HISTORIES:
            tab = tables["blocks"][tau, comparator, j]
            close("block_absolute", tab[prefix + "_ppm"], fmean(raw[g, j]["risk_ppm"] for g in LINKS))
            assert int(tab[prefix + "_misses"]) == sum(raw[g, j]["miss_count"] for g in LINKS)
    for suffix, field in CONTRASTS.items():
        scale = 100 if field == "frac36" else 1
        diffs = {key: scale * (r[field] - group[comparator][key][field]) for key, r in group[R].items()}
        links = {g: fmean(diffs[g, j] for j in HISTORIES) for g in LINKS}
        blocks = [fmean(diffs[g, j] for g in LINKS) for j in HISTORIES]
        for g, x in links.items():
            close("link", tables["per_link"][tau, comparator, *g]["delta_" + suffix], x)
        for j, x in enumerate(blocks):
            close("history", tables["blocks"][tau, comparator, j]["delta_" + suffix], x)
        report[suffix] = interval(blocks)
        for label, x in zip(("delta_", "lo_", "hi_"), report[suffix]):
            close("paired_interval", row[label + suffix], x)
        if field != "risk_ppm":
            continue
        worst = max(links, key=links.get)
        loo = [fmean(blocks[:j] + blocks[j+1:]) for j in HISTORIES]
        checks = dict(median_cell_ppm=median(links.values()), worst_cell_ppm=links[worst],
                      worst_uid=worst[0], worst_phase=worst[1], loo_min_ppm=min(loo), loo_max_ppm=max(loo),
                      reduction_pct=-100 * fmean(blocks) / report["comparator_ppm"])
        for name, value in checks.items():
            close("influence_and_reduction", row[name], value)
        report.update(**checks, by_history=blocks, p_raw=probability(blocks),
                      history_signs=signs(row, blocks), link_signs=signs(row, links.values(), "cells_"),
                      adverse_links=[(u, p, d) for (u, p), d in links.items() if d > 0],
                      adverse_histories=[(j, d) for j, d in enumerate(blocks) if d > 0],
                      worst_interval=interval([diffs[worst, j] for j in HISTORIES]),
                      largest_session_difference=max(diffs.values()))
        close("p_raw", row["p_raw"], report["p_raw"], atol=1e-13)
    return report


def balance(tables, tau, factor, rates):
    row = tables["matched_balance"][tau,]
    assert row["source"] == provenance(tau)
    gap = rates[R]["frames_K36"] - rates[M]["frames_K36"]
    matched = abs(gap) * 100 <= OFFERED
    assert row["matched"] == str(matched)
    result = dict(factor=factor, tolerance_pp=1, delta_frac36_pp=100 * gap / OFFERED,
                  delta_changes=(rates[R]["changes_total"] - rates[M]["changes_total"]) / SESSIONS)
    for label, policy in (("b5r", R), ("b2m", M)):
        result[label + "_frac36"] = rates[policy]["frames_K36"] / OFFERED
        result[label + "_changes"] = rates[policy]["changes_total"] / SESSIONS
    for name, value in result.items():
        close("balance", row[name], value)
    return dict(**result, matched=matched)


def audit(folder):
    MAX_ERRORS.clear()
    archived = check_archive()
    factors = check_calibration(folder)
    paths = check_paths(folder)
    data = sessions(folder, archived, factors, paths)
    tables = {
        "summary": index(folder, "summary", ("tau_us", "policy"), 9),
        "matched_balance": index(folder, "matched_balance", ("tau_us",), 3),
        "paired": index(folder, "paired", ("tau_us", "comparator"), 6),
        "blocks": index(folder, "blocks", ("tau_us", "comparator", "j"), 192),
        "per_link": index(folder, "per_link", ("tau_us", "comparator", "uid", "phase"), 126),
        "interaction": index(folder, "interaction", ("comparator",), 2),
        "interaction_blocks": index(folder, "interaction_blocks", ("comparator", "j"), 64),
    }
    results = {}
    for tau in TAUS:
        rates = {p: absolute(data, tables["summary"][tau, p], tau, p) for p in POLICIES}
        paired = {c: contrast(data, tables, tau, c) for c in (M, A)}
        results[tau] = dict(source=provenance(tau), rates=rates, paired=paired,
                            balance=balance(tables, tau, factors[tau], rates))

    # Only the two new matched comparisons are in this Holm family.
    smaller, larger = sorted((250, 8000), key=lambda t: results[t]["paired"][M]["p_raw"])
    first = min(1., 2 * results[smaller]["paired"][M]["p_raw"])
    second = max(first, results[larger]["paired"][M]["p_raw"])
    for (tau, comp), row in tables["paired"].items():
        if comp != M or tau == 2000:
            assert row["p_holm"] == ""
        else:
            value = first if tau == smaller else second
            close("p_holm", row["p_holm"], value, atol=1e-13)
            results[tau]["paired"][M]["p_holm"] = value

    interactions = {}
    for comp in (M, A):
        short, long = (results[t]["paired"][comp]["by_history"] for t in (250, 8000))
        change = [long[j] - short[j] for j in HISTORIES]
        for j in HISTORIES:
            row = tables["interaction_blocks"][comp, j]
            for name, x in (("short_ppm", short[j]), ("long_ppm", long[j]), ("delta_ppm", change[j])):
                close("interaction_block", row[name], x)
        row = tables["interaction"][comp,]
        assert int(row["n_histories"]) == 32
        for key, value in zip(("delta_ppm", "lo_ppm", "hi_ppm"), interval(change)):
            close("interaction", row[key], value)
        interactions[comp] = dict(interval=interval(change), signs=signs(row, change))
    return dict(status="PASS", rows=len(data), archived_rows=len(archived), traffic_rows=len(paths),
                settings=results, long_minus_short=interactions, max_abs_errors=MAX_ERRORS.copy())


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("new_report", nargs="?", type=Path)
    args = parser.parse_args()
    report = audit(args.folder)
    if args.new_report:
        assert not args.new_report.resolve().is_relative_to(args.folder.resolve())
        with args.new_report.open("x", encoding="utf-8", newline="\n") as out:
            json.dump(report, out, indent=2, allow_nan=False)
            out.write("\n")
    print("PASS 6,048 sessions, 2,016 archived rows, 96 paths, 300 calibration rows and all paired tables.")
    for tau, values in report["settings"].items():
        row = values["paired"][M]
        print(tau, "us, factor", values["balance"]["factor"], "matched", values["balance"]["matched"],
              "B5-R minus B2-M", row["ppm"], "p", row["p_raw"], "Holm p", row.get("p_holm"))
    print("Paired 8 ms minus 0.25 ms", report["long_minus_short"][M])
    print("Maximum absolute errors", report["max_abs_errors"])
