"""Reconcile the V4 activation boundary and reconstruct the B5-R latency contrast.

Run with --out NEW_DIRECTORY to verify the public summaries. For the paired
interval, add --sessions PATH_TO_VERIFIED_ADAPTIVE_SESSIONS_CSV from the V4
evidence package. Aggregate means alone do not determine a paired interval.
Use --check DIRECTORY to verify both compact files without the full sessions.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import statistics
import sys

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "review_gate/simulation/Paper_01_AFH/src"))
from afh.controller import regimes

PROTOCOL = json.loads((HERE / "protocol.json").read_bytes())
DYNAMIC = PROTOCOL["dynamic"]
N, J = DYNAMIC["events_per_history"], DYNAMIC["histories"]
H, L = PROTOCOL["nominal"]["horizon"], PROTOCOL["nominal"]["lag"]
CASES = ("switch_current", "switch_delayed")
POLICIES = {"B0", "B1-A", "B2-A", "B2-M", "B2-U", "B3-Direct", "B5-R"}
PAIRED_STATUS = "Computed from matched histories, conditional on fixed banks."


def switching_gates(s2, histories, seed):
    """Recreate the actual S2 gates for both observation conditions."""
    shifts = np.array([np.random.default_rng(np.random.SeedSequence([seed, j, 2501]))
                       .integers(0, 200) for j in range(histories)])
    gate = s2[(np.arange(len(s2)) + shifts[:, None]) % 200]
    return gate, shifts


def lag_flags(gate, ticks, lag):
    """Count an assessment once if the physical gate changes, even if it returns.

    The first flag covers the archived half-open span [n, n+L). The second
    covers [n, n+L] and is the authoritative assessment-to-activation metric.
    Both use actual gate labels, irrespective of any delay in observation.
    """
    if lag < 1 or np.any(ticks < 0) or np.any(ticks + lag >= gate.shape[-1]):
        raise ValueError("Assessment or activation outside the available gate labels")
    samples = gate[..., ticks[:, None] + np.arange(lag + 1)]
    changed = samples[..., 1:] != samples[..., :-1]
    return changed[..., :-1].any(axis=-1), changed.any(axis=-1)


def paired_delay(sessions, means):
    """Pair by history, retaining one value per B5-R case and history."""
    rows = sessions[sessions.policy.eq("B5-R") & sessions.case.isin(CASES)]
    if rows.duplicated(["case", "j"]).any():
        raise ValueError("Duplicate B5-R history")
    if not rows.j.isin(range(J)).all() or len(rows) != 2 * J:
        raise ValueError("Each switched case must supply histories 0 through 31")
    pairs = rows.pivot(index="j", columns="case", values="risk_ppm").sort_index()
    values = pairs.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any((values < 0) | (values > 1e6)):
        raise ValueError("Invalid session risk")
    for case in CASES:
        if not np.isclose(pairs[case].mean(), means[case], atol=1e-11, rtol=1e-12):
            raise ValueError(f"{case} B5-R mean disagrees with adaptive_summary.csv")
    delta = pairs["switch_delayed"] - pairs["switch_current"]
    se = float(delta.std(ddof=1) / np.sqrt(J))
    mean = float(delta.mean())
    half = float(t.ppf(.975, J - 1) * se)
    table = pairs.rename(columns={k: k + "_ppm" for k in CASES}).reset_index()
    table["delta_ppm"] = delta.to_numpy()
    return table, dict(n_pairs=J, df=J-1, mean_ppm=mean, se_ppm=se,
                       history_only_95_ppm=[mean - half, mean + half])


def diagnostics(summary, sessions=None):
    """Verify each released policy independently without pooling identical gates."""
    ticks = np.arange(0, N, H)
    gate, shifts = switching_gates(regimes(N)[2] & 1, J, DYNAMIC["seed"])
    legacy, inclusive = lag_flags(gate, ticks, L)
    counts, means = {}, {}
    for case in CASES:
        rows = summary[summary.case.eq(case)].set_index("policy", verify_integrity=True)
        if set(rows.index) != POLICIES or not rows.n_histories.eq(J).all():
            raise ValueError(f"Incomplete policy/history grid for {case}")
        if not rows.lag_gate_total.eq(legacy.sum()).all():
            raise ValueError(f"Archived gate count mismatch for {case}")
        name = "lag_gate_total_through_activation"
        if name in rows and not rows[name].eq(inclusive.sum()).all():
            raise ValueError(f"Inclusive gate count mismatch for {case}")
        means[case] = float(rows.at["B5-R", "mean_risk_ppm"])
        counts[case] = dict(assessments=int(inclusive.size),
                            lag_gate_total=int(legacy.sum()),
                            lag_gate_total_through_activation=int(inclusive.sum()))
    extra = inclusive & ~legacy
    result = dict(
        version=1, seed=DYNAMIC["seed"], lag_events=L, assessment_spacing=H,
        lag_gate_total_definition="Legacy count over [n, n+L).",
        lag_gate_total_through_activation_definition="Authoritative count over [n, n+L].",
        physical_gate_by_case=counts,
        additional_assessments_in_each_case=[
            dict(j=int(j), phase_advance=int(shifts[j]), ticks=ticks[extra[j]].tolist())
            for j in np.flatnonzero(extra.any(axis=1))],
        b5r_mean_risk_ppm=means,
        delayed_minus_current_ppm=means["switch_delayed"] - means["switch_current"],
        paired_statistics=None,
        paired_status="Requires per-history B5-R risks from adaptive_sessions.csv.",
    )
    table = None
    if sessions is not None:
        table, result["paired_statistics"] = paired_delay(sessions, means)
        result["paired_status"] = PAIRED_STATUS
    return result, table


def _check_summary_gates(summary):
    """Independently count switched windows and both lag spans for every policy."""
    profiles = regimes(N) & 1
    gates = {f"S{i}": np.broadcast_to(profiles[i], (J, N)) for i in range(3)}
    for name in ("low_p", "high_p", "short_tau", "long_tau", "fade_error", "high_load"):
        gates[name] = gates["S0"]
    switched, _ = switching_gates(profiles[2], J, DYNAMIC["seed"])
    gates.update(dict.fromkeys(CASES, switched))
    if set(summary.case) != set(gates):
        raise ValueError("Summary scenarios disagree with the adaptive experiment")
    for case, gate in gates.items():
        rows = summary[summary.case.eq(case)]
        if len(rows) != len(POLICIES) or set(rows.policy) != POLICIES or not rows.n_histories.eq(J).all():
            raise ValueError(f"Incomplete policy/history grid for {case}")
        # Compare each event to the initial label. Complete active windows
        # start at n+L, unlike the lag spans that start at assessment n.
        def count(start, width):
            return sum(np.any(gate[:, n:n+width] != gate[:, n:n+1], axis=1).sum()
                       for n in range(start, N - width + 1, H))

        expected = {"gate_windows_total": count(L, H), "lag_gate_total": count(0, L)}
        if "lag_gate_total_through_activation" in rows:
            expected["lag_gate_total_through_activation"] = count(0, L+1)
        for name, value in expected.items():
            if not rows[name].eq(value).all():
                raise ValueError(f"{case} {name} disagrees with reconstructed gates")


def check(summary_path, directory):
    """Verify compact evidence against archived means, gate labels and signed pairs.

    The full session file is external. Only the syntax of its recorded digest
    can be checked here. Recalculate the contrast with stdlib sample statistics.
    """
    report = json.loads((directory / "activation_diagnostics.json").read_bytes())
    if report.get("summary_sha256") != sha256(summary_path.read_bytes()).hexdigest():
        raise ValueError("Archived summary SHA-256 mismatch")
    digest = report.pop("sessions_sha256", None)
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-fA-F]{64}", digest):
        raise ValueError("Invalid session provenance SHA-256")
    summary = pd.read_csv(summary_path, float_precision="round_trip")
    _check_summary_gates(summary)
    expected, _ = diagnostics(summary)
    stats = report.pop("paired_statistics", None)
    expected.pop("paired_statistics")
    expected.update(paired_status=PAIRED_STATUS, summary_sha256=report["summary_sha256"])
    if report != expected:
        raise ValueError("Compact gate diagnostics or summary metadata disagree")

    pairs = pd.read_csv(directory / "observation_delay_pairs.csv", float_precision="round_trip")
    columns = [case + "_ppm" for case in CASES]
    if list(pairs) != ["j", *columns, "delta_ppm"] or not np.array_equal(pairs.j, np.arange(J)):
        raise ValueError("Expected one ordered pair per history, j=0 through 31")
    risks = pairs[columns].to_numpy(dtype=float)
    if not np.isfinite(risks).all() or np.any((risks < 0) | (risks > 1e6)):
        raise ValueError("Invalid compact risk")
    delta = risks[:, 1] - risks[:, 0]
    if not np.allclose(pairs.delta_ppm.to_numpy(dtype=float), delta, rtol=1e-12, atol=1e-11):
        raise ValueError("Signed per-history delta disagrees with delayed minus current")

    def verify(name, actual, target):
        if type(actual) not in (float, int) or not math.isclose(actual, target, rel_tol=1e-12, abs_tol=1e-11):
            raise ValueError(f"Inconsistent {name}")

    for i, case in enumerate(CASES):
        verify(case, statistics.fmean(risks[:, i]), expected["b5r_mean_risk_ppm"][case])
    mean = statistics.fmean(delta)
    se = statistics.stdev(delta) / math.sqrt(J)
    half = float(t.ppf(.975, J-1)) * se
    verify("aggregate mean difference", mean, expected["delayed_minus_current_ppm"])
    keys = {"n_pairs", "df", "mean_ppm", "se_ppm", "history_only_95_ppm"}
    if not isinstance(stats, dict) or set(stats) != keys or stats["n_pairs"] != J or stats["df"] != J-1:
        raise ValueError("Invalid paired statistics or degrees of freedom")
    verify("mean_ppm", stats["mean_ppm"], mean)
    verify("se_ppm", stats["se_ppm"], se)
    interval = stats["history_only_95_ppm"]
    if not isinstance(interval, list) or len(interval) != 2:
        raise ValueError("Invalid history-only confidence interval")
    verify("lower bound", interval[0], mean - half)
    verify("upper bound", interval[1], mean + half)
    print(f"Verified {len(summary)} policy/scenario rows and {J} signed pairs.", stats)
    print("Session SHA-256 format checked only. Full sessions are external.")


def export(summary_path, out, session_path=None):
    """Save metadata and, only with full sessions, the 32 signed pairs."""
    def read(path):
        return pd.read_csv(path, float_precision="round_trip")

    result, table = diagnostics(read(summary_path), read(session_path) if session_path else None)
    result["summary_sha256"] = sha256(summary_path.read_bytes()).hexdigest()
    out.mkdir(parents=True, exist_ok=False)
    if table is not None:
        result["sessions_sha256"] = sha256(session_path.read_bytes()).hexdigest()
        table.to_csv(out / "observation_delay_pairs.csv", index=False, lineterminator="\n")
    with (out / "activation_diagnostics.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print("Gate counts per case", result["physical_gate_by_case"])
    print("B5-R delayed minus current (ppm)", result["delayed_minus_current_ppm"])
    print(result["paired_statistics"] or result["paired_status"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, default=HERE / "adaptive_summary.csv")
    parser.add_argument("--sessions", type=Path, help="Verified V4 session table")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out", type=Path, help="New output directory")
    mode.add_argument("--check", type=Path, help="Existing directory with JSON and 32 pairs")
    args = parser.parse_args()
    if args.check is not None:
        if args.sessions is not None:
            parser.error("--sessions is only used with --out")
        check(args.summary, args.check)
    else:
        export(args.summary, args.out, args.sessions)
