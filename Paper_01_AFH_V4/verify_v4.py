"""Read-only V4 numerical checks. Run in the review tree, never inside a rerun.

The optional replay comparison distinguishes three questions:
* Did all reported risk estimates and inference reproduce?
* Did any archived operating costs differ?
* Did the review edits change any schedules or outcomes on the same platform?
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import beta, t

from prepare_replay import ROOT, V3, digest, public_files

EVAL = Path("v4_recovery/evaluation")
PRIMARY = Path("trajectory_step3/replay")
FIGURE = Path("trajectory_step3/deliverables/figure_data.csv")
DIRECT = Path("trajectory_step4/direct/direct_primary_result.json")
FEEDBACK = Path("v4_recovery/bidirectional")
sys.path.insert(0, str(ROOT / EVAL))
sys.path.insert(0, str(ROOT / FEEDBACK))
import activation_diagnostics
import feedback_intervals


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, reference, label):
    np.testing.assert_allclose(actual, reference, atol=1e-11, rtol=1e-12, err_msg=str(label))


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def data(path):
    return json.loads(path.read_bytes())


def integrity():
    files = public_files()
    # Bind the baseline independently of the review inventory. The original
    # full-package index includes the hashes of 37 files outside GitHub.
    manifest = ROOT / "MANIFEST.json"
    require(digest(manifest) == "3f5d256a149e1bc3e32d066587c7f31823adac06f9bb2bcef23e646f86bac033",
            "Unexpected original V4 manifest")
    require(digest(V3 / FIGURE) == "123a7f35dbba6c7409e72ae97f4a3eebcb697b9298f80dfbea369be20fc968f2",
            "Unexpected preserved Figure 4 data")
    records = data(manifest)
    public = {r["path"]: r["sha256"] for r in records if r["github"]}
    require(len(records) == 174 and len(public) == 137, "Incomplete frozen inventory")
    changed = {p for p, sha in public.items() if digest(files[p]) != sha}
    require(changed == {
        "trajectory_step3/replay/common.py", "vid_stage/simulation/primary_sparse.py",
        "v4_recovery/evaluation/adaptive_recovery.py", "v4_recovery/evaluation/static_replay.py",
        "v4_recovery/evaluation/protocol.json", "v4_recovery/audio/lc3_markov.py",
        "v4_recovery/bidirectional/evaluate_feedback.py",
    }, f"Unexpected baseline changes {sorted(changed)}")
    require(digest(ROOT / EVAL / "protocol_original.json") == public[(EVAL / "protocol.json").as_posix()],
            "Original protocol has changed")
    print(f"Verified {len(files)} review files and 130 unmodified original public files.")


def scientific_checks():
    """Independent identities from the public numerical evidence."""
    summary = read(ROOT / PRIMARY / "summary_all_taus.csv")
    paired = read(ROOT / PRIMARY / "paired_all_taus.csv")
    crossed = read(V3 / FIGURE).set_index("tau_us")
    require(len(summary) == 9 and len(paired) == 6, "Missing primary rows")
    require(summary.n_frames.eq(21 * 32 * 6000).all() and summary.n_complete.eq(21 * 32 * 119).all(),
            "Invalid offered or complete-window denominators")
    for row in paired.itertuples():
        by_policy = summary[summary.tau_us == row.tau_us].set_index("policy").risk_ppm
        comparator = row.comparison.split()[-1]
        diff = by_policy["B5-R"] - by_policy[comparator]
        close([row.delta_ppm, row.relative_reduction_pct], [diff, -100 * diff / by_policy[comparator]],
              row.comparison)
        width = t.ppf(.975, 31) * row.se_history
        close([row.lo_ppm, row.hi_ppm], [diff - width, diff + width], "history interval")
        close(row.paired_t_p, 2 * t.sf(abs(diff / row.se_history), 31), "paired p")
        if comparator == "B2-M":
            fig = crossed.loc[row.tau_us]
            width = t.ppf(.975, 31) * np.hypot(row.se_history, fig.bankse)
            close([fig.delta, fig.lo, fig.hi], [diff, diff - width, diff + width], "crossed interval")
            require(row.match_within_1pp and abs(row.delta_frac36_pp) <= 1, "Cost match failed")
            print(f"{row.tau_us} us, B5-R minus B2-M {diff:.8f} ppm, crossed [{fig.lo:.8f}, {fig.hi:.8f}]")
    direct = data(ROOT / DIRECT)
    require((direct["n"], direct["misses"]) == (64000, 1), "Unexpected waveform tally")
    upper = 1e6 * beta.ppf(.95, direct["misses"] + 1, direct["n"] - direct["misses"])
    close(upper, direct["upper95_one_sided_ppm"], "one-sided exact limit")
    locks = read(ROOT / "trajectory_step4/replay/paired_all.csv")
    matched = locks[locks.comparison == "B5-R minus B2-M"]
    require(len(matched) == 7 and matched.match_within_1pp.all(), "Seven locked comparisons required")
    close(matched.relative_reduction_pct, 100 * (1 - matched.b5r_ppm / matched.comparator_ppm), "locks")
    print(f"Seven calibration contrasts verified. Direct upper limit {upper:.8f} ppm.")
    activation_diagnostics.check(ROOT / EVAL / "adaptive_summary.csv", ROOT / EVAL / "activation_v1")
    compare_json(feedback_intervals.public_summary(), data(feedback_intervals.CORRECTED), "feedback")
    print("Rebuilt 216 marginal feedback diagnostics from the archived summary.")


def compare_json(new, old, label):
    """Ignore no fields. Keep exact structural and count checks separate from roundoff."""
    if isinstance(old, dict):
        require(new.keys() == old.keys(), label)
        for key, value in old.items():
            compare_json(new[key], value, f"{label}.{key}")
    elif isinstance(old, list):
        require(len(old) == len(new), label)
        for i, value in enumerate(old):
            compare_json(new[i], value, f"{label}[{i}]")
    elif isinstance(old, float):
        close(new, old, label)
    else:
        require(new == old, label)


def compare_csv(new, old, costs=(), *, added=()):
    """Return all cost differences. Fail on any scientific or structural drift."""
    a, b = read(new), read(old)
    require(len(a) == len(b) and list(a) == list(b) + list(added), f"Unexpected table shape {new}")
    differences = []
    for field in b:
        if b[field].dtype.kind != "f":
            pd.testing.assert_series_equal(a[field], b[field], check_exact=True)
        elif field in costs:
            indices = np.flatnonzero(~np.isclose(a[field], b[field], atol=1e-11, rtol=1e-12, equal_nan=True))
            for i in indices:
                differences.append((old.name, int(a.tau_us[i]), field, float(b[field][i]), float(a[field][i])))
        else:
            close(a[field], b[field], f"{old.name} {field}")
    print(f"Compared {len(a)} rows in {old.name}")
    return differences


def compare_control(run, control):
    """Hold the numerical environment and banks fixed. Compare complete raw outputs."""
    require(run.resolve() != control.resolve(), "Separate control directory required")
    frozen = {r["path"]: r["sha256"] for r in data(ROOT / "MANIFEST.json")}
    for path in (PRIMARY / "common.py", EVAL / "adaptive_recovery.py", EVAL / "static_replay.py",
                 EVAL / "protocol.json"):
        require(digest(control / path) == frozen[path.as_posix()], f"Control is not original: {path}")
        require(digest(run / path) == digest(ROOT / path), f"Review source mismatch: {path}")
    for name in ("summary_all_taus.csv", "paired_all_taus.csv"):
        require(digest(run / PRIMARY / name) == digest(control / PRIMARY / name), f"Changed {name}")
    for tau in (8000, 2000, 250):
        folder = PRIMARY / f"tau{tau}"
        bank = run / "trajectory_step3/calibration" / f"Q_tau{tau}.npz"
        for root in (run, control):
            meta = data(root / folder / "completed.json")
            require(meta["q_sha256"] == digest(bank) and meta["path_sha_matches"] == 32,
                    f"Unmatched receiver or traffic for {tau} us")
        for name in ("schedules.npz", "sessions.csv", "paired.csv", "summary.csv",
                     "history_block_contrasts.npz", "per_link.csv"):
            path = folder / name
            require(digest(run / path) == digest(control / path), f"Changed {path}")
    for name in ("adaptive_replay_strata.npz", "adaptive_schedules.npz", "factors.json",
                 "gate_labels.npz", "adaptive_contrasts.csv"):
        require(digest(run / EVAL / name) == digest(control / EVAL / name), f"Changed {name}")
    for name in ("adaptive_sessions.csv", "adaptive_summary.csv"):
        old, new = (read(folder / EVAL / name) for folder in (control, run))
        pd.testing.assert_frame_equal(new[old.columns], old, check_exact=True)
    print("Original and review runs agree on all primary and adaptive controls.")


def compare_replay(run, control=None):
    """Check newly generated results against the immutable scientific references."""
    require(run.resolve() != ROOT, "Use an external replay directory")
    costs = []
    for name, fields in (("summary_all_taus.csv", ("guard_holds", "fraction36")),
                         ("paired_all_taus.csv", ("delta_frac36_pp",))):
        costs.extend(compare_csv(run / PRIMARY / name, ROOT / PRIMARY / name, fields))
    costs.extend(compare_csv(run / FIGURE, V3 / FIGURE, ("match_pp",)))
    for delta in costs:
        print("ARCHIVE DIFFERENCE (table, us, field, archive, replay)", delta)
    # A local control does not excuse a change to the main comparison.
    require(all(tau == 250 for _, tau, *_ in costs), "Unexpected 2 or 8 ms cost change")
    regenerated = read(run / PRIMARY / "paired_all_taus.csv")
    matched = regenerated[regenerated.comparison == "B5-R minus B2-M"]
    require(matched.delta_frac36_pp.abs().le(1).all(), "Prespecified cost match failed")
    figure = read(run / FIGURE).set_index("tau_us")
    close(figure.match_pp, matched.set_index("tau_us").loc[figure.index, "delta_frac36_pp"],
          "Replayed costs in Figure 4")
    if control:
        compare_control(run, control)
    require(not costs or control is not None,
            "Cost differences require a separate unchanged-source control run")
    for name in ("static_summary", "static_same_map_replay", "adaptive_contrasts", "factor_grid",
                 "gamma_session", "gamma_summary", "robust_grid_per_case"):
        path = EVAL / (name + ".csv")
        compare_csv(run / path, ROOT / path)
    for name in ("remap", "static_same_map_mae", "robust_grid_summary"):
        path = EVAL / (name + ".json")
        compare_json(data(run / path), data(ROOT / path), name)
    adaptive = EVAL / "adaptive_summary.csv"
    compare_csv(run / adaptive, ROOT / adaptive, added=("lag_gate_total_through_activation",
                "completed_qualifying_restores", "all_returns_to_full", "sessions_ending_reduced"))
    summary = read(run / adaptive)
    activation_diagnostics._check_summary_gates(summary)
    require(summary.completed_restores.equals(summary.completed_qualifying_restores)
            and summary.censored.equals(summary.sessions_ending_reduced)
            and summary.completed_restores.le(summary.all_returns_to_full).all(),
            "Invalid restoration counts")
    report, pairs = activation_diagnostics.diagnostics(summary, read(run / EVAL / "adaptive_sessions.csv"))
    saved = ROOT / EVAL / "activation_v1"
    pd.testing.assert_frame_equal(pairs, read(saved / "observation_delay_pairs.csv"),
                                  rtol=1e-12, atol=1e-11, check_names=False)
    compare_json(report["paired_statistics"], data(saved / "activation_diagnostics.json")["paired_statistics"],
                 "paired delay")
    for path in (DIRECT, DIRECT.parent / "stationary_prediction.json"):
        a, b = data(run / path), data(ROOT / path)
        for key in b:
            if key != "elapsed_s" and not key.endswith("sha256"):
                compare_json(a[key], b[key], key)
    print("Verified direct waveform and stationary results.")
    if costs:
        print("Risk and inference checks passed with the listed historical cost differences.")


def extended(run, audio):
    for name in ("primary_sparse_configurations.csv", "primary_sparse_figure_data.csv"):
        path = Path("vid_stage/simulation") / name
        compare_csv(run / path, ROOT / path)
    for source, target in (("direct_joint_summary_replay_v2.json", "direct_joint_summary_v2.json"),
                           ("frozen_position_summary.json", "frozen_position_summary.json")):
        compare_json(data(run / FEEDBACK / source), data(ROOT / FEEDBACK / target), target)
    print("Verified direct and frozen-position feedback summaries.")
    if audio:
        folder = Path("v4_recovery/audio")
        for name in ("audio_results.csv", "pattern_probabilities.csv"):
            compare_csv(run / folder / name, ROOT / folder / name)
        replay = data(run / folder / "audio_result.json")
        original = data(ROOT / folder / "audio_result.json")
        for key in ("archive_sha256", "codec_integrity"):
            compare_json(replay[key], original[key], key)
        print("Verified all audio estimates. Decoder SHA-256", replay["liblc3_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, help="External regenerated V4 root")
    parser.add_argument("--control", type=Path, help="Same-platform run from the unchanged source")
    parser.add_argument("--extended", action="store_true", help="Also check sparse and feedback reruns")
    parser.add_argument("--audio", action="store_true", help="Also check native audio with --extended")
    args = parser.parse_args()
    if ((args.control or args.extended) and not args.replay) or (args.audio and not args.extended):
        parser.error("--control and --extended require --replay, --audio requires --extended")
    integrity()
    scientific_checks()
    if args.replay:
        compare_replay(args.replay, args.control)
        if args.extended:
            extended(args.replay, args.audio)
