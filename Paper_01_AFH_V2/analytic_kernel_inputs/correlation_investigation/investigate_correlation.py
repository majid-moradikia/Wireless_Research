#!/usr/bin/env python3
"""Offline deterministic DATA-kernel correlation audit; no controller rerun.

Inputs: the existing independently validated analytic_actual_per_validation.csv
(37 exact F matrices per tau). CSA #2 valid-input core follows the pinned
Paper_01_AFH/src/afh/channel_selection.py at
03428ec9750bfe805c88d6cbbe6786ff06918fc7 (no source file copied).
Writes CSV summaries and a text report alongside this script.
"""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "analytic_actual_per_validation.csv"
P = .1
PI = np.array([1 - P, P])
ONE = np.ones(2)
H = np.array([-np.sqrt(P / (1 - P)), np.sqrt((1 - P) / P)])
BASIS = np.column_stack((ONE, H))
BASIS_INV = np.linalg.inv(BASIS)
W_MS, DELTA_MS = .56, 1.
TAUS = (.25, 2., 8.)
AA, START, HORIZON, NSE = 0x8E89BED6, 1000, 50, 4
MAPS = {
    "all37": tuple(range(37)),
    "B3_K33_published": tuple(k for k in range(37) if 0x1FFFFFFE73 & (1 << k)),
    "B4_K33_published": tuple(k for k in range(37) if 0x0FDFFFBFBF & (1 << k)),
}
# Pinned publication/example_order.csv reports these particular phases.
ARCHIVED_PAIR = (22836, 41484)
ARCHIVED_MARKOV = {22836: 0.015934057739505465,
                   41484: 0.01597429653072427}
ARCHIVED_IID = 0.004250685031979865
# New all-phase audit: largest absolute exact Markov ordering contrast at tau=2
# among groups whose four enabled-channel indices are distinct.
NEW_PAIR = (17694, 52028)
PPM = 1e6


def csa2_channels(access_address, event_counter, used_channels, nse=NSE):
    """Pinned algorithm's valid-input core, returning zero-based subevent indices."""
    used = sorted(used_channels)
    count = len(used)
    assert 2 <= count <= 37 and len(set(used)) == count
    assert all(0 <= k < 37 for k in used)
    assert 0 <= access_address < 2**32 and event_counter >= 0
    assert 1 <= nse <= 31

    def permute(x):
        # Reverse bits separately in each byte (not a whole-word bit reversal).
        low = int(f"{x & 255:08b}"[::-1], 2)
        high = int(f"{(x >> 8) & 255:08b}"[::-1], 2)
        return (high << 8) | low

    def mam(a, b):
        return (17 * a + b) % 65536

    cid = (access_address >> 16) ^ (access_address & 0xFFFF)
    state = (event_counter & 0xFFFF) ^ cid
    for _ in range(3):
        state = mam(permute(state), cid)
    prn_e = state ^ cid
    unmapped = prn_e % 37
    index = used.index(unmapped) if unmapped in used else (count * prn_e) // 65536
    hops = [used[index]]

    d = max(1, min(3, count - 5), min(11, (count - 10) // 2))
    for _ in range(1, nse):
        state = mam(permute(state), cid)
        prn_se = state ^ cid
        index = (index + d + (prn_se * (count - 2 * d + 1)) // 65536) % count
        hops.append(used[index])
    return hops


def horizon(used, start=START, events=HORIZON):
    return np.array([csa2_channels(AA, start + i, used) for i in range(events)], dtype=int)


def matrices(path=INPUT):
    """Read exact validated F entries (never the archived bridge or MC columns)."""
    with path.open() as fp:
        records = list(csv.DictReader(fp))
    outputs = {}
    for tau in TAUS:
        rows = sorted([r for r in records if float(r["tau_ms"]) == tau],
                      key=lambda r: int(r["channel"]))
        assert [int(r["channel"]) for r in rows] == list(range(37))
        f = np.array([[[float(r["F00"]), float(r["F01"])],
                       [float(r["F10"]), float(r["F11"])]] for r in rows])
        marginal = np.array([float(r["exact_marginal"]) for r in rows])
        np.testing.assert_allclose((PI @ f @ ONE), marginal, rtol=1e-12, atol=1e-15)
        P_delta = np.outer(ONE, PI) + np.exp(-DELTA_MS / tau) * (np.eye(2) - np.outer(ONE, PI))
        assert f.min() >= -1e-13 and (f - P_delta).max() <= 1e-13
        outputs[tau] = f
    return outputs


def score(f, hops):
    """All-hop miss probability, averaging out stationary initial X."""
    r = np.broadcast_to(PI, (len(hops), 2)).copy()
    for j in range(hops.shape[1]):
        r = np.einsum("...i,...ij->...j", r, f[hops[:, j]])
    return r @ ONE


def evaluate(f, hops, tau):
    """Return exact, IID, chain-rule bounds and exact two-state gap residual.

    After any previous failure history the end-of-DATA ON posterior lies in
    [0,1]. The idle guard maps it to p + r(theta-p); monotone per-row loss
    sensitivity s >= 0 then bounds the next conditional failure probability.
    """
    row = f @ ONE
    q = row @ PI
    s = row[:, 1] - row[:, 0]
    assert np.min(s) >= -1e-13
    s = np.maximum(s, 0.)
    r = np.exp(-(DELTA_MS - W_MS) / tau)
    iid = np.prod(q[hops], axis=1)
    exact = score(f, hops)
    first_q = q[hops[:, 0]]
    rest = hops[:, 1:]
    lower = first_q * np.prod(np.maximum(0., q[rest] - r * P * s[rest]), axis=1)
    upper = first_q * np.prod(np.minimum(1., q[rest] + r * (1 - P) * s[rest]), axis=1)

    # Exact contrast-basis excursion expansion: all interior paths besides
    # all zeros. h contrast has unit norm in the stationary inner product.
    a = BASIS_INV @ f @ BASIS
    err_reciprocity = np.max(np.abs(a[:, 0, 1] - r * a[:, 1, 0]))
    assert err_reciprocity <= 1e-12  # stationary time-reversal of DATA occupancy
    terms = np.zeros(len(hops))
    for inside in product((0, 1), repeat=hops.shape[1] - 1):
        if not any(inside):
            continue
        trace = (0,) + inside + (0,)
        factor = np.ones(len(hops))
        for j in range(hops.shape[1]):
            factor *= a[hops[:, j], trace[j], trace[j + 1]]
        terms += factor
    gap = exact - iid
    err = np.max(np.abs(gap - terms))
    assert err <= 1e-12
    tol = 2e-14
    assert np.all(exact >= lower - tol) and np.all(exact <= upper + tol)
    assert np.all(gap >= -tol)  # nonnegative for this attractive CTMC and monotone PER
    return (exact, iid, lower, upper, gap, terms, err, err_reciprocity)


def write_csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def describe(hops):
    return " ".join(map(str, hops))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-full-phase-scan", action="store_true",
                    help="Skip the independent 65,536-phase selection audit.")
    args = ap.parse_args()
    Fs = matrices()
    summaries, events, orders, lines = [], [], [], []

    def report(s=""):
        print(s)
        lines.append(s)

    report("Deterministic correlation investigation (expected deadline misses per million offered payloads)")
    report("All inputs use exact external DATA F matrices; p=0.1; DATA=0.56 ms; subevent=1 ms; 4 opportunities.")
    report("Pinned CSA #2: AA 0x8E89BED6; 50 events starting at 1000; maps fixed.")
    report("Tau [ms] | map | exact ppm | IID ppm | gap ppm | upper gap ppm | exact/IID | bounds passed")
    for tau in TAUS:
        f = Fs[tau]
        for name, used in MAPS.items():
            hops = horizon(used)
            exact, iid, lower, upper, gap, terms, err, rec = evaluate(f, hops, tau)
            j = int(np.argmax(gap))
            cnt = int(np.count_nonzero((exact >= lower - 2e-14) & (exact <= upper + 2e-14)))
            summary = dict(
                tau_ms=tau, map=name, channels=len(used), horizon_events=len(hops),
                exact_ppm=PPM*exact.mean(), iid_ppm=PPM*iid.mean(), gap_ppm=PPM*gap.mean(),
                lower_risk_ppm=PPM*lower.mean(), upper_risk_ppm=PPM*upper.mean(),
                upper_gap_ppm=PPM*(upper-iid).mean(), ratio=exact.mean()/iid.mean(),
                max_gap_counter=START+j, max_gap_hops=describe(hops[j]), max_gap_ppm=PPM*gap[j],
                bounds_passed=cnt, max_excursion_reconstruction_error=err,
                max_time_reversal_error=rec)
            summaries.append(summary)
            report(f"{tau:g} | {name} | {summary['exact_ppm']:.10g} | {summary['iid_ppm']:.10g} "
                   f"| {summary['gap_ppm']:.10g} | {summary['upper_gap_ppm']:.10g} "
                   f"| {summary['ratio']:.7g} | {cnt}/{len(hops)}")
            for i, seq in enumerate(hops):
                events.append(dict(tau_ms=tau, map=name, event_counter=START+i, hops=describe(seq),
                                   exact_ppm=PPM*exact[i], iid_ppm=PPM*iid[i],
                                   gap_ppm=PPM*gap[i], lower_risk_ppm=PPM*lower[i],
                                   upper_risk_ppm=PPM*upper[i], upper_gap_ppm=PPM*(upper[i]-iid[i]),
                                   excursion_sum_ppm=PPM*terms[i],
                                   bound_passed=bool(exact[i]>=lower[i]-2e-14 and exact[i]<=upper[i]+2e-14)))

    report()
    report("Original and new same-multiset CSA #2 order examples (all37)")
    report("Tau [ms] | pair | counter | hops | exact ppm | IID ppm | gap ppm | upper gap ppm")
    for tau in TAUS:
        f = Fs[tau]
        for name, pair, expected in (
            ("archived_same_lag", ARCHIVED_PAIR, [(3,14,2,14),(2,14,3,14)]),
            ("new_different_lag", NEW_PAIR, [(2,28,14,0),(0,14,2,28)]),
        ):
            hops = np.array([csa2_channels(AA, c, MAPS["all37"]) for c in pair])
            assert np.array_equal(hops, expected)
            assert sorted(hops[0]) == sorted(hops[1])
            exact, iid, lower, upper, gap, terms, err, rec = evaluate(f, hops, tau)
            assert abs(iid[0]-iid[1]) < 1e-14
            # Identify the genuinely activity-sensitive hops from row span.
            span = np.diff(f @ ONE, axis=1).ravel()
            gamma = np.sqrt(P * (1-P)) * span
            r_d = np.exp(-DELTA_MS / tau)
            r = np.exp(-(DELTA_MS-W_MS) / tau)
            q = PI @ f @ ONE
            for j,c in enumerate(pair):
                seq = hops[j]
                active = [idx for idx,k in enumerate(seq) if abs(span[k])>1e-12]
                assert len(active)==2
                i1,i2=active
                lag=i2-i1
                other_q=np.prod([q[k] for idx,k in enumerate(seq) if idx not in active])
                exact_pair_gap=other_q * gamma[seq[i1]] * gamma[seq[i2]] * r * r_d**(lag-1)
                assert abs(gap[j]-exact_pair_gap) < 1e-14
                row=dict(tau_ms=tau,pair=name,event_counter=c,hops=describe(seq),
                         sensitive_hop_lag_subintervals=lag,exact_ppm=PPM*exact[j],
                         iid_ppm=PPM*iid[j],gap_ppm=PPM*gap[j],
                         upper_gap_ppm=PPM*(upper[j]-iid[j]),
                         order_pair_gap_formula_ppm=PPM*exact_pair_gap,
                         archived_bridge_markov_ppm=(PPM*ARCHIVED_MARKOV[c] if name=="archived_same_lag" and tau==2 else ""),
                         archived_bridge_iid_ppm=(PPM*ARCHIVED_IID if name=="archived_same_lag" and tau==2 else ""))
                orders.append(row)
                report(f"{tau:g} | {name} | {c} | {describe(seq)} | {row['exact_ppm']:.10g} "
                       f"| {row['iid_ppm']:.10g} | {row['gap_ppm']:.10g} | {row['upper_gap_ppm']:.10g}")
            if name=="archived_same_lag":
                assert abs(exact[1]-exact[0]) < 1e-14
            report(f"    signed order contrast (second minus first): {PPM*(exact[1]-exact[0]):.12g} ppm")
            if name=="archived_same_lag" and tau==2:
                report(f"    archived finite-bridge contrast: {PPM*(ARCHIVED_MARKOV[pair[1]]-ARCHIVED_MARKOV[pair[0]]):.10g} ppm")
    report()

    if not args.skip_full_phase_scan:
        f=Fs[2.]
        hops=horizon(MAPS['all37'],start=0,events=65536)
        risks=score(f,hops)
        groups=defaultdict(list)
        for i,seq in enumerate(hops):
            groups[tuple(sorted(seq))].append(i)
        candidates=[]
        for multiset, counters in groups.items():
            if len(set(multiset))<4 or len(counters)<2:
                continue
            i=min(counters,key=lambda c: risks[c])
            j=max(counters,key=lambda c: risks[c])
            candidates.append((float(risks[j]-risks[i]),i,j))
        best=max(candidates)
        # Reversal-equivalent sequences inside a tied group can differ at last
        # floating-point bits, so verify the selected pair reaches the maximum
        # to a tolerance as well as using the exact pinned counters.
        selected=float(risks[NEW_PAIR[1]]-risks[NEW_PAIR[0]])
        assert abs(best[0]-selected)<1e-14
        report(f"Full-phase audit: {len(hops)} all37 CSA2 phases; {len(groups)} multisets.")
        report(f"Strongest distinct-channel order contrast: {PPM*best[0]:.10g} ppm; "
               f"min/max counters = {best[1:]}; selected representative counters = {NEW_PAIR}.")

    report("All event and example bounds, exact excursion reconstructions, and time-reversal checks passed.")
    write_csv(HERE/"horizon_summary.csv", summaries)
    write_csv(HERE/"horizon_events.csv", events)
    write_csv(HERE/"order_examples.csv", orders)
    (HERE/"results.txt").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
