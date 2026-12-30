"""Stage 23. From the paper checkout run scripts/stage23/run23.py --help.

Each mode starts from the same immutable repository inputs. Full additionally
requires a passed anchor. Only the evaluation functions receive radio draws.
"""

import argparse
import hashlib
import json
from math import fsum
from pathlib import Path
import platform
from time import monotonic

import numpy as np
import pandas as pd
import scipy

from afh import controller
from afh.context import project_root
from afh.interference import bridges, intervals, overlap_planes, session_rng
from afh.optimization import BANK, EPS, MOD, circular_mean, marginal_index
from afh.phy import Radio, dbm_to_w
from afh.reliability import build_kernel, conditional, sampled
from afh.validation import integrity, new_destination

from analysis23 import summarize
from hops23 import hops, risks

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "protocol23.json").read_text(encoding="utf-8"))
POLICIES = PLAN["policies"]
N, H, L = PLAN["events"], controller.H, controller.L
T = N * 10000
LABELS = np.full(N, 3, dtype=np.uint8)
TICKS = np.arange(0, N, H)
STARTS = np.arange(32) * 2048
DEADLINES = (STARTS[:, None] + TICKS + L) % MOD


def digest(x):
    return hashlib.sha256(x).hexdigest()


def save_csv(rows, file):
    pd.DataFrame(rows).to_csv(file, index=False, float_format="%.17g", lineterminator="\n")


def write(file, d):
    file.write_text(json.dumps(d, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def check_inputs(root):
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled")
    integrity(root)
    for name, expected in PLAN["input_sha256"].items():
        if digest((root / name).read_bytes()) != expected:
            raise ValueError(f"Check input before continuing: {name}")
    assert (N, H, L, EPS, controller.MARGIN) == (6000, 50, 5, 1e-4, .8e-4)
    assert (H, L, EPS) == (PLAN["horizon"], PLAN["lag"], PLAN["epsilon"])
    assert PLAN["scenario"] == "S0" and PLAN["restore_margin_fraction"] == .8
    assert PLAN["calibration_paths_per_pair"] == 512 and PLAN["calibration_seeds"] == [2001, 2002]
    assert len(set(PLAN["seed_" + m] for m in ("anchor", "smoke", "full"))) == 3
    assert PLAN["sessions"] == len(STARTS) and PLAN["counter_stride"] == 2048
    assert len(BANK) == 38 and list(map(len, BANK)) == [37] + [36] * 37
    assert POLICIES == ["B0", "B2-A", "B5-R"]
    assert PLAN["tau_external_us"] == [250, 2000, 8000] and PLAN["tau_collocated_us"] == 2000
    assert PLAN["phase_offset_quarter_turns"] == [0, 1, 2, 3]
    assert len(set(PLAN["channel_id_hex"])) == len(PLAN["test_aa_hex"]) == 8
    for u, value in enumerate(PLAN["test_aa_hex"]):
        aa = int(value, 16)
        cid = f"{(aa >> 16) ^ (aa & 65535):04X}"
        assert cid == PLAN["channel_id_hex"][u]
        if u:
            assert cid == digest(f"Paper01-Stage23-CID-{u}".encode())[:4].upper()
    # Changes to these files invalidate the anchor used for a full run.
    sources = [HERE / x for x in ("run23.py", "hops23.py", "analysis23.py", "protocol23.json")]
    sources += sorted((root / "src/afh").glob("*.py"))
    return {f.name: digest(f.read_bytes()) for f in sources}


def model(root, out, phase, tau):
    """Rebuild marginal errors and joint transitions at the SAME persistence."""
    cfg = json.loads((root / "configs/pilot.json").read_text(encoding="utf-8"))
    cfg["link"]["second_path_phase_rad"] += phase * np.pi / 2
    x, y = (cfg["traffic"][s] for s in ("external", "collocated"))
    assert x["busy_fraction"] == y["busy_fraction"] == PLAN["occupancy_each"] == .1
    assert y["correlation_time_us"] == 2000
    x.update(correlation_time_us=tau, mean_busy_duration_us_derived=tau / .9,
             mean_idle_duration_us_derived=tau / .1)
    fixtures = root / "data/fixtures"
    f = out / f"bridge_{tau}.npz"
    if not f.exists():
        arrays = {}
        for source, seed in zip(("external", "collocated"), PLAN["calibration_seeds"], strict=True):
            draws, _ = bridges(cfg, source, seed)
            for (a, b), v in draws.items():
                assert v.shape == (512, 2)
                arrays[f"{source}_{a}{b}"] = v
        with np.load(fixtures / "bridges_primary.npz", allow_pickle=False) as ref:
            for name, v in arrays.items():
                if tau == 2000 or name.startswith("collocated"):
                    np.testing.assert_array_equal(v, ref[name])
        np.savez(f, **arrays)
    radio = Radio(cfg, fixtures)
    kernel = build_kernel(cfg, radio, f, "combined")
    return cfg, radio, kernel


def forecasts(event):
    """All circular H50 means. Use compensated sums at every controller input.

    Away from decision counters, also recompute close static minima and
    threshold cases. The numerical guard never widens the feasible set.
    """
    means = circular_mean(event, H)
    best = means[1:].min(axis=0)
    near = means[1:] <= best * (1 + 1e-12)
    refresh = abs(means - EPS) <= 1e-15
    refresh[1:] |= near & (near.sum(axis=0) > 1)
    refresh[:, DEADLINES.ravel()] = True
    for m, row in enumerate(event):
        cols = np.flatnonzero(refresh[m])
        win = np.lib.stride_tricks.sliding_window_view(np.r_[row, row[: H - 1]], H)
        direct = np.fromiter(map(fsum, win[cols]), float, count=len(cols)) / H
        np.testing.assert_allclose(means[m, cols], direct, rtol=1e-12, atol=1e-30)
        means[m, cols] = direct
    return means


def census(ind, cor):
    """Static common-model coverage only. Unavailable is a separate category."""
    idx = np.arange(MOD)
    result = {}
    choices = []
    for name, table in (("b2", ind), ("b3", cor)):
        reduced = 1 + table[1:].argmin(axis=0)
        natural = np.where(table[0] <= EPS, 0, np.where(table[reduced, idx] <= EPS, reduced, -1))
        ok = (natural >= 0) & (cor[np.maximum(natural, 0), idx] <= EPS)
        fixed = cor[reduced, idx] <= EPS
        result.update({name + "_pass": int(ok.sum()), name + "_none": int((natural < 0).sum()),
                       name + "_fixed36_pass": int(fixed.sum())})
        choices.append((natural, ok, fixed))
    (i, a, af), (m, b, bf) = choices
    extra = b & ~a
    result.update(b3_only=int(extra.sum()), b2_only=int((a & ~b).sum()),
                  full_to_reduced=int((extra & (i == 0) & (m > 0)).sum()),
                  other_exclusion=int((extra & (i > 0) & (m > 0) & (i != m)).sum()),
                  b2_unavailable=int((extra & (i < 0)).sum()),
                  reduced_to_full=int((extra & (i > 0) & (m == 0)).sum()),
                  b3_only_fixed36=int((bf & ~af).sum()), b2_only_fixed36=int((af & ~bf).sum()))
    assert result["b3_only"] == sum(result[k] for k in
        ("full_to_reduced", "other_exclusion", "b2_unavailable", "reduced_to_full"))
    assert result["b2_only"] == result["b2_only_fixed36"] == 0
    return result


def schedules(planned, kernel, J):
    """Return [j,policy,n] active bank rows and per-session controls."""
    ind, cor = [forecasts(ev) for ev in risks(kernel, planned)]
    coverage = census(ind, cor)
    b1 = marginal_index(kernel.qd)
    trace = np.empty((J, 3, N), dtype=np.uint8)
    controls = {}
    for j in range(J):
        for p, name in enumerate(POLICIES):
            table = ind if name == "B2-A" else cor

            def lookup(label, ca):
                # For these three policies only column zero enters select().
                # The two unused columns satisfy the original shape contract.
                assert label == 3
                own = np.zeros((len(BANK), 3))
                own[:, 0] = table[:, ca]
                return own, b1

            active, log = controller.replay(name, LABELS, int(STARTS[j]), lookup)
            np.testing.assert_array_equal(log.ca, DEADLINES[j])
            np.testing.assert_array_equal(active[TICKS + L], log.chosen)
            changes = np.flatnonzero(active[1:] != active[:-1]) + 1
            np.testing.assert_array_equal(changes, log.loc[log.request, "na"])
            assert not active[:L].any() and len(log) == 120
            trace[j, p] = active
            controls[j, p] = dict(changes=len(changes), fallback_count=int(log.fallback.sum()),
                guard_holds=int(log.reason.isin(["guard_margin", "guard_wait"]).sum()),
                n_complete=119, common_pass_fraction=float(np.mean(
                    cor[log.chosen.to_numpy()[:-1], DEADLINES[j, :-1]] <= EPS)))
    return trace, controls, coverage


def radio_draws(ble, tau, j, master):
    """Use exactly one paired path per (tau,j) and a common packet draw plane."""
    spans, metadata = [], dict(tau_us=tau, j=j)
    for role, value in (("external", tau), ("collocated", 2000)):
        s = intervals(session_rng(j, role, master), .1, value, T)
        spans.append(s)
        on, off = s.T
        valid = (on > 0) & (off < T)
        busy = (off - on).sum() / T
        # Lag-one-ms correlation sampled on a 1 ms grid across the full path.
        lag = 1000
        u = np.arange(0, T, lag)
        flags = np.searchsorted(s.ravel(), u, side="right") % 2
        metadata.update({role + "_occupancy": busy, role + "_mean_on_us": (off - on)[valid].mean(),
                         role + "_mean_idle_us": (on[1:] - off[:-1]).mean(),
                         role + "_sampled_lag1ms": np.corrcoef(flags[:-1], flags[1:])[0, 1],
                         role + "_theory_lag1ms": np.exp(-lag / value),
                         role + "_sha256": digest(s.astype("<f8").tobytes())})
    overlaps = overlap_planes(ble, *spans, LABELS)
    uniforms = np.stack([session_rng(j, name, master).random((N, 4))
                         for name in ("data", "ack", "recognition")])
    metadata["uniform_sha256"] = digest(uniforms.astype("<f8").tobytes())
    return overlaps, uniforms, metadata


def evaluate(row, trace, controls, planned, cfg, radio, paths):
    """Held RF risk and sampled deliveries are different outputs."""
    alpha = cfg["ble"]["response_recognition_alpha_given_invalid_data"]
    rows, parts = [], []
    for j, (busy, uniforms, meta) in enumerate(paths):
        assert meta["tau_us"] == row["tau_us"] and meta["j"] == j
        c = (STARTS[j] + np.arange(N)) % MOD
        risk_by_policy = {}
        for p, name in enumerate(POLICIES):
            active = trace[j, p]
            k = planned[active, c]
            _, _, qd, qa = radio.eval(k, *busy)
            expected, _ = conditional(qd, qa, alpha)
            flags, received, confirmed = sampled(qd, qa, uniforms, alpha)
            assert not np.any(confirmed & ~received)
            count = int((active != 0).sum())
            risk_by_policy[name] = expected[:, 0]
            u, r, _, data, dup, response = expected.mean(axis=0)
            rows.append(dict(**row, j=j, c0=int(STARTS[j]), policy=name, n_frames=N,
                risk=u, data=data, dup=dup, response=response, received_unconfirmed=r,
                miss_count=int((~received).sum()), actual_dup=flags["duplicate_attempt"].sum() / N,
                actual_data=flags["DATA_sent"].sum() / N,
                frames_K36=count, mean_K=37 - count / N, **controls[j, p]))
        # A descriptive partition of the matched effect. Keep zero counts.
        # Each contribution uses ALL N frames in its denominator.
        a, b = trace[j, 1], trace[j, 2]
        delta = risk_by_policy["B5-R"] - risk_by_policy["B2-A"]
        assert not delta[a == b].any()
        categories = {"same_map": a == b, "b2_full_b5_reduced": (a == 0) & (b > 0),
                      "b2_reduced_b5_full": (a > 0) & (b == 0),
                      "different_reduced": (a > 0) & (b > 0) & (a != b)}
        assert np.all(np.sum(list(categories.values()), axis=0) == 1)
        for kind, mask in categories.items():
            parts.append(dict(**row, j=j, category=kind, frames=int(mask.sum()),
                              contribution_ppm=1e6 * delta[mask].sum() / N))
        np.testing.assert_allclose(sum(k["contribution_ppm"] for k in parts[-4:]),
            1e6 * (rows[-1]["risk"] - rows[-2]["risk"]), rtol=5e-10, atol=1e-8)
    return rows, parts


def verify_anchor(root, frame, coverage):
    """Use original seeds only here. Require exact decisions and sampled counts."""
    truth = pd.read_csv(root / "results/reference/tables/21A_sessions.csv", float_precision="round_trip")
    ref = truth[(truth.profile == "S0") & truth.policy.isin(POLICIES)].set_index(["j", "policy"]).sort_index()
    got = frame.set_index(["j", "policy"]).sort_index()
    assert got.index.equals(ref.index) and len(got) == 96
    for key in ("frames_K36", "changes", "fallback_count", "miss_count", "c0", "n_frames"):
        np.testing.assert_array_equal(got[key], ref[key], err_msg=key)
    for key in ("risk", "data", "dup", "mean_K", "actual_data", "actual_dup", "common_pass_fraction"):
        np.testing.assert_allclose(got[key], ref[key], rtol=5e-12, atol=1e-15, err_msg=key)
    counts = [coverage[k] for k in ("b2_pass", "b3_pass", "b3_only", "full_to_reduced",
              "other_exclusion", "b3_none", "b2_fixed36_pass", "b3_fixed36_pass")]
    assert counts == [62640, 65458, 2818, 2792, 26, 78, 65341, 65434], counts
    print("Original S0 conditional risk per million (only a regression check)")
    print(1e6 * got.groupby("policy").risk.mean())


def grid(mode):
    if mode == "anchor":
        return [(0, 0, 2000)]
    if mode == "smoke":
        return [(1, 1, 250), (1, 1, 8000)]
    return [(u, p, t) for t in PLAN["tau_external_us"] for p in range(4) for u in range(8)]


def run(mode, destination, anchor=None):
    began = monotonic()
    root = project_root()
    code = check_inputs(root)
    if mode == "full":
        if anchor is None:
            raise ValueError("Pass --anchor with the completed anchor directory")
        audit = json.loads((anchor / "completed.json").read_text(encoding="utf-8"))
        assert audit["mode"] == "anchor" and audit["code"] == code and audit["rows"] == 96
        for name, sha in audit["tables"].items():
            assert digest((anchor / name).read_bytes()) == sha
    out = new_destination(destination, root)
    out.mkdir(parents=True)
    internal = out / "work"
    internal.mkdir()
    cases, J = grid(mode), (2 if mode == "smoke" else 32)
    master = PLAN["seed_" + mode]
    base = dict(mode=mode, code=code, sessions_per_case=J, seed=master, cells=len(cases),
                python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                scipy=scipy.__version__, plan=PLAN)
    write(out / "plan_lock.json", base)
    cache = {u: hops(int(PLAN["test_aa_hex"][u], 16)) for u in sorted(set(a[0] for a in cases))}
    schedules_meta, coverage_rows, radio_rows, models = [], [], [], {}
    for i, (u, p, t) in enumerate(cases):
        print(f"[design {i+1}/{len(cases)}] uid={u}, phase={p}, tau_us={t}", flush=True)
        if (p, t) not in models:
            models[p, t] = model(root, internal, p, t)
            cfg, radio, k = models[p, t]
            gain = radio.data / dbm_to_w(cfg["link"]["desired_data_ref_dbm"])
            for n in range(37):
                radio_rows.append(dict(phase=p, tau_us=t, angle_rad=cfg["link"]["second_path_phase_rad"],
                    channel=n, freq_mhz=radio.freq[n], gain=gain[n], mean_gain=gain.mean(),
                    min_gain=gain.min(), marginal_qd=k.qd[n], marginal_qa=k.qa[n]))
        kernel = models[p, t][2]
        trace, controls, coverage = schedules(cache[u], kernel, J)
        hashes = {name: digest(trace[:, a].tobytes()) for a, name in enumerate(POLICIES)}
        if (u, p, t) == (0, 0, 2000):
            assert hashes == PLAN["s0_schedule_hashes"], hashes
        row = dict(uid=u, cid="0x" + PLAN["channel_id_hex"][u], phase=p, tau_us=t)
        np.save(internal / f"trace_{i}.npy", trace, allow_pickle=False)
        schedules_meta.append((row, controls, hashes))
        coverage_rows.append(dict(**row, **coverage))
    save_csv(coverage_rows, out / "23_coverage.csv")
    save_csv(radio_rows, out / "23_radio.csv")
    write(out / "schedule_lock.json", [dict(**r, hashes=h) for r, _, h in schedules_meta])

    # No held path is drawn until every schedule for this run has been saved.
    path_rows, records, breakdown = [], [], []
    current_tau = None
    for i, (row, controls, hashes) in enumerate(schedules_meta):
        u, p, t = row["uid"], row["phase"], row["tau_us"]
        print(f"[replay {i+1}/{len(cases)}] uid={u}, phase={p}, tau_us={t}", flush=True)
        cfg, radio, _ = models[p, t]
        if t != current_tau:
            paths = [radio_draws(cfg["ble"], t, j, master) for j in range(J)]
            path_rows += [meta for _, _, meta in paths]
            current_tau = t
        trace = np.load(internal / f"trace_{i}.npy", allow_pickle=False)
        assert hashes == {name: digest(trace[:, a].tobytes()) for a, name in enumerate(POLICIES)}
        sessions, contributions = evaluate(row, trace, controls, cache[u], cfg, radio, paths)
        records.extend(sessions)
        breakdown.extend(contributions)
    path_table = pd.DataFrame(path_rows)
    assert len(path_table) == path_table[["tau_us", "j"]].drop_duplicates().shape[0]
    assert path_table["external_sha256"].nunique() == len(path_table)
    for key in ("uniform_sha256", "collocated_sha256"):
        assert path_table[key].nunique() == J and path_table.groupby("j")[key].nunique().eq(1).all()
    assert np.isfinite(path_table.select_dtypes("number")).all().all()
    save_csv(path_rows, out / "23_traffic.csv")
    frame = pd.DataFrame(records)
    assert len(frame) == len(cases) * J * 3
    save_csv(records, out / "23_sessions.csv")
    save_csv(breakdown, out / "23_mechanism.csv")
    if mode == "anchor":
        verify_anchor(root, frame, coverage_rows[0])
    elif mode == "full":
        assert len(path_table) == 96 and len(coverage_rows) == 96 and len(radio_rows) == 444
        summarize(frame, out)
    base.update(rows=len(frame), seconds=round(monotonic() - began, 3),
                tables={f.name: digest(f.read_bytes()) for f in sorted(out.glob("*.csv"))})
    write(out / "completed.json", base)
    print(f"PASS {mode}, {len(frame):,} session rows in {base['seconds']} s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--mode", choices=("anchor", "smoke", "full"), required=True)
    cli.add_argument("--out", required=True, type=Path, help="New folder, for example results/generated/a23")
    cli.add_argument("--anchor", type=Path, help="For full mode, supply a verified anchor run")
    args = cli.parse_args()
    run(args.mode, args.out, args.anchor)
