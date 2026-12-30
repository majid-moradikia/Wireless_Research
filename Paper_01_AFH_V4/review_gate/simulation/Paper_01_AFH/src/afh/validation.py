"""Acceptance checks kept separate from the scientific implementation."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from .metrics import audit_audio, audio_intervals, paired
from .parity import digest


def new_destination(path: Path, paper: Path) -> Path:
    """Refuse existing destinations and protected study directories before writing."""
    target = path.resolve()
    if path.is_symlink() or target.exists():
        raise FileExistsError("Choose an unused run directory")
    if paper.resolve() in target.parents and (paper / "results/generated").resolve() not in target.parents:
        raise ValueError("Inside this project use results/generated/<new-run>")
    if ".git" in target.parts or target.is_relative_to((paper / "results/reference").resolve()):
        raise ValueError("Protected directory")
    return target


def integrity(paper: Path) -> int:
    """Check fixed files, relative paths and source manifests before loading results."""
    n = 0
    for path in ["data/checksums.sha256", "results/reference/manifests/checksums.sha256"]:
        seen = set()
        for line in (paper / path).read_text(encoding="utf-8").splitlines():
            expected, rel = line.split("  ", 1)
            file = (paper / rel).resolve()
            if paper.resolve() not in file.parents or file in seen or digest(file) != expected:
                raise ValueError(f"Input verification failed for {rel}")
            seen.add(file)
        if not seen:
            raise ValueError("Empty integrity manifest")
        n += len(seen)
    mapping = pd.read_csv(paper / "results/reference/manifests/source_map.csv")
    for row in mapping.drop_duplicates("file").itertuples():
        path = paper / row.file
        if digest(path) != row.file_sha256 or path.stat().st_size != row.bytes:
            raise ValueError(row.file)
    return n


def checkpoints(ctx) -> pd.DataFrame:
    """Recompute the documented checks from the selected study tables.

    The expected numbers here are external regression targets. Rounded means
    use half the final displayed unit. No target participates in map selection.
    """
    rows = []

    def check(stage, metric, value, expected, tol=0):
        actual = float(value)
        ok = np.isfinite(actual) and abs(actual - expected) <= tol
        rows.append(
            dict(
                stage=stage,
                metric=metric,
                observed=actual,
                expected=expected,
                absolute_error=abs(actual - expected),
                atol=tol,
                passed=bool(ok),
            )
        )
        if not ok:
            raise ValueError(f"{stage} {metric} observed {value}, target {expected}")

    check("20", "component passes", ctx.table("20_validation").status.eq("PASS").sum(), 9)
    for source in ("external_only", "combined"):
        data = ctx.table("20B_coverage")
        case = data[(data.scenario == source) & (data.H == 50) & (data.scope == "natural")].set_index(
            "policy"
        )
        for p, t in zip(["B0", "B1", "B2", "B3", "B4"], [56288, 60974, 62640, 65458, 65458], strict=True):
            check("20B", source + " H50 " + p, case.loc[p, "n_ref_pass"], t)
            if p in ["B3", "B4"]:
                for k, v in zip(["n37", "n36", "n_none"], [56288, 9170, 78], strict=True):
                    check("20B", source + " " + p + " " + k, case.loc[p, k], v)
    summary = ctx.table("20C_held_policy_summary")
    focus = summary.query(
        "group=='primary' and scenario=='combined' and scope=='natural' and metric=='risk'"
    ).set_index("policy")
    for p, v in zip(
        ["B0", "B1", "B2", "B3", "B4-D", "B4-T"],
        [3.284775e-5, 2.302821e-5, 2.154960e-5, 1.754520e-5, 1.962610e-5, 1.830854e-5],
        strict=True,
    ):
        check("20C", p + " mean held risk", focus.loc[p, "mean_held"], v, 5.01e-12)
        check("20C", p + " available", focus.loc[p, "n_available"], 31 if p == "B1" else 32)
    held = ctx.table("20C_held_counts")
    unique = held.query("scope=='unique' and scenario!='all' and model=='Markov'")
    for k, t in [("n_rows", 729), ("n_case_episodes", 161664), ("n_case_frames", 8083200)]:
        check("20C", k, unique[k].sum(), t)
    nat = held.query("scenario=='combined' and scope=='natural'")
    for p in ["B3", "B4-D", "B4-T"]:
        check(
            "20C",
            p + " primary resolved",
            nat.query("group=='primary' and model=='Markov' and policy==@p").n_pass.sum(),
            32,
        )
    diag = nat.query("group=='diagnostic'")
    b2 = diag.query("model=='independent' and policy=='B2'")
    check("20C", "B2 diagnostic false passes", b2.n_false_pass.sum(), 8)
    check("20C", "B2 diagnostic ambiguous", b2.n_ambiguous.sum(), 16)
    check("20C", "B3 diagnostic resolved", diag.query("model=='Markov' and policy=='B3'").n_pass.sum(), 24)
    d = ctx.table("21A_sessions")
    for k, t in [("n_frames", 3456000), ("changes", 9555), ("n_complete", 68544)]:
        check("21A", k, d[k].sum(), t)
    check("21A", "session keys", len(d[["j", "profile", "policy"]].drop_duplicates()), 576)
    for i, (profile, g) in enumerate(d.groupby("profile")):
        for p, values in [("B0", [72.87, 51.95, 43.90]), ("B5-R", [9.06, 6.28, 5.30])]:
            check("21A", profile + " " + p + " ppm", g[g.policy == p].risk.mean() * 1e6, values[i], 0.00501)
        reduced = g[g.policy == "B5-R"]
        check("21A", profile + " singleton misses", reduced.miss_count.sum(), [2, 2, 1][i])
        check("21A", profile + " longest run", reduced.max_miss_run.max(), 1)
    ci = paired(d[d.profile == "S2"], "risk", "B5-R", "B2-A")
    check("21A", "S2 includes zero", ci["low"] <= 0 <= ci["high"], 1)
    r = ctx.table("22_radio_counts")
    for key, t in [
        ("n", 2236416),
        ("blocks", 10752),
        ("actual_received_unconfirmed", 749),
        ("multi_blocks", 0),
    ]:
        check("22", key, r[key].sum(), t)
    for p, t in zip(["B0", "B1-A", "B2-A", "B5-R"], [32, 14, 12, 5], strict=True):
        check("22", p + " observed misses", r[r.policy == p].miss_count.sum(), t)
    with np.load(ctx.root / "data/fixtures/audio_draws.npz") as draws:
        check("22", "frozen draws", draws["b"].size, 24576)
        check("22", "exact adjacent exclusions", draws["exact_adjacent"].sum(), 340)
    intervals = audio_intervals(ctx.table("22_audio_sessions"))
    check("22", "expected D intervals", len(intervals), 72)
    check("22", "maximum paired discrepancy", audit_audio(ctx), 0, 5e-13)
    for p, lo, hi, count in [
        ("B0", 81.6135, 90.9374, 12),
        ("B1-A", 50.3294, 73.5797, 7),
        ("B2-A", 26.6122, 68.3382, 3),
    ]:
        sub = intervals[(intervals.left == "B5-R") & (intervals.right == p)]
        check("22", p + " minimum reduction %", 100 * sub.reduction.min(), lo, 0.000051)
        check("22", p + " maximum reduction %", 100 * sub.reduction.max(), hi, 0.000051)
        check("22", p + " negative upper endpoint", (sub.high < 0).sum(), count)
    ex = ctx.table("22_audio_summary").query("profile=='S0' and clip=='speech_1272'").set_index("policy")
    for p, v in zip(["B0", "B1-A", "B2-A", "B5-R"], [145.20, 61.64, 36.22, 18.68], strict=True):
        check("22", "S0 speech1272 " + p, ex.loc[p, "expected"] * 1e6, v, 0.00501)
    adj = ctx.table("22_prob_summary").pivot(index="profile", columns="policy", values="expected_adjacent")
    check("22", "higher B5-R pair count vs B2-A", (adj["B5-R"] > adj["B2-A"]).sum(), 3)
    return pd.DataFrame(rows)


def locked_config(ctx, path: Path | None) -> dict:
    """Read a selected mode file and reject any unreviewed changed parameters."""
    expected = ctx.config(ctx.mode)
    if path is not None and json.loads(path.read_text(encoding="utf-8")) != expected:
        raise ValueError("Expected the locked configuration for " + ctx.mode)
    return expected
