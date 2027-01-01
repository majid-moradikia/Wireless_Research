"""Recompute direct feedback diagnostics from public V4 summary statistics.

Each row has independent event trials within one condition. Different rows
share random draws. Intervals are marginal for the direct-trial mean only.
They do not quantify model-bank uncertainty or simultaneous coverage.
"""
import argparse
import json
import math
from pathlib import Path

from scipy.stats import beta

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "direct_joint_summary.json"
CORRECTED = HERE / "direct_joint_summary_v2.json"
TRIALS = 2048  # direct_waveform.py, N trials per condition
METRICS = ("miss", "unconfirmed", "data", "dup", "response", "anydup")
# Four slots, at least one DATA, no duplicate before the first reception,
# and at most one emitted response per active slot.
COUNT_SUPPORT = {"data": (1, 4), "dup": (0, 3), "response": (0, 4)}


def direct_interval(metric, mean, se, n):
    """Return a marginal 95% interval from the sample mean and ddof=1 SE."""
    if metric not in METRICS or n < 2 or not math.isfinite(se) or se < 0:
        raise ValueError("Unknown metric, invalid trial count or invalid SE")
    low, high = COUNT_SUPPORT.get(metric, (0, 1))
    if not low <= mean <= high or not math.isclose(n * mean, round(n * mean), rel_tol=0, abs_tol=1e-10):
        raise ValueError(f"Inconsistent {metric} mean for {n} integer-valued trials")

    if metric not in COUNT_SUPPORT:
        # Exact two-sided Clopper-Pearson limits, including endpoint samples.
        k = round(n * mean)
        return [float(beta.ppf(.025, k, n - k + 1)) if k else 0.,
                float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.]

    # Empirical Bernstein bound (Maurer & Pontil, 2009, Thm. 4), applied
    # to the rescaled count and its complement at one-sided alpha = .025.
    # The second term remains positive even when all n counts are identical.
    log_term = math.log(2 / .025)
    radius = math.sqrt(2 * log_term) * se + 7 * (high - low) * log_term / (3 * (n - 1))
    return [max(float(low), mean - radius), min(float(high), mean + radius)]


def summarize(rows, n):
    """Apply the same diagnostics to archived or independently replayed means."""
    updated = []
    errors = [[] for _ in METRICS]
    scores = [[] for _ in METRICS]
    for row in rows:
        ci, z, direct_constant, model_constant = [], [], [], []
        for k, metric in enumerate(METRICS):
            model, direct = row["model"][k], row["direct"][k]
            block_se, direct_se = row["model_block_se"][k], row["direct_se"][k]
            if not math.isfinite(model) or not math.isfinite(block_se) or block_se < 0:
                raise ValueError(f"Invalid {metric} model summary")
            limits = direct_interval(metric, direct, direct_se, n)
            if metric not in COUNT_SUPPORT and "direct_marginal_ci95" in row:
                # Preserve the archived binary bounds exactly after checking
                # them independently. Quantile roundoff varies across systems.
                original = row["direct_marginal_ci95"][k]
                if len(original) != 2 or any(not math.isclose(a, b, abs_tol=1e-14, rel_tol=1e-12)
                                             for a, b in zip(original, limits)):
                    raise ValueError(f"Archived {metric} binary interval failed validation")
                limits = original
            ci.append(limits)
            errors[k].append(abs(model - direct))
            direct_constant.append(direct_se == 0)
            model_constant.append(block_se == 0)
            # A constant sample does not identify a zero population variance.
            # Do not let a tiny SE on the other side define the whole score.
            if direct_se == 0 or block_se == 0:
                z.append(None)
            else:
                score = abs(model - direct) / math.hypot(block_se, direct_se)
                z.append(score)
                scores[k].append(score)
        updated.append(dict(row, direct_marginal_ci95=ci, z_combined_descriptive=z,
                            direct_zero_se=direct_constant, model_block_zero_se=model_constant))

    return dict(version=2, n_per_condition=n, metrics=list(METRICS),
                direct_intervals="Marginal 95%. Binary Clopper-Pearson. Count empirical Bernstein.",
                count_support={key: list(bounds) for key, bounds in COUNT_SUPPORT.items()},
                z_scope="Descriptive only. Null if either SE is zero. Maxima exclude nulls.",
                max_abs_error=[max(values) for values in errors],
                max_z_descriptive=[max(values, default=None) for values in scores],
                n_z_available=[len(values) for values in scores], rows=updated)


def public_summary():
    """Use only the original V4 sufficient statistics, without loading private arrays."""
    source = json.loads(ARCHIVE.read_bytes())
    if tuple(source["metrics"]) != METRICS or len(source["rows"]) != 3 * 4 * 3:
        raise ValueError("Unexpected V4 direct-trial archive")
    result = summarize(source["rows"], TRIALS)
    if result["max_abs_error"] != source["max_abs_error"]:
        raise ValueError("Point estimates differ from V4")
    return result


def write_new(result, destination):
    """Require a fresh path so the V4 evidence cannot be overwritten."""
    payload = json.dumps(result, indent=2, allow_nan=False)
    with destination.open("x", encoding="utf-8", newline="\n") as file:
        file.write(payload + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="Write a new versioned summary")
    action.add_argument("--check", action="store_true", help="Check the published version")
    args = parser.parse_args()
    report = public_summary()
    if args.check:
        if report != json.loads(CORRECTED.read_bytes()):
            raise ValueError("Corrected summary differs from reconstructed diagnostics")
        print("PASS all 36 conditions and 216 intervals. Binary limits and means preserved.")
    else:
        write_new(report, args.out)
