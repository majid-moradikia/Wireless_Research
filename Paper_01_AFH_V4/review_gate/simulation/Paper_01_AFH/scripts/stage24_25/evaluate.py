"""Generate schedules from available information, then compare them on matched paths."""
import hashlib
import json
from functools import lru_cache

import numpy as np
import pandas as pd

from erlang import gamma_forward
from models import (BLE, EPS, GRID, H, L, MOD, NAMES, PROTOCOL, ROOT, TRUTH,
                    diagnostic, event_tables, forward, planned, receiver, tick_scores)
from policy import EVENTS, expand, schedule
from traffic import draws, evaluate, gate_labels

STEP = np.arange(0, EVENTS, H)
NWIN = len(STEP)-1
E = np.arange(EVENTS)
OFFSET = np.arange(H)


@lru_cache(maxsize=4)
def paired_paths(kind, count, master):
    args = dict(pi=.25 if kind == "high_load" else .1, dynamic=kind == "switch",
                law="gamma" if kind == "gamma" else "markov")
    return [draws(BLE, j, master, **args) for j in range(count)]


def path_kind(case):
    if case.startswith("switch"):
        return "switch"
    return case if case in ("gamma", "high_load") else "nominal"


def digest(x):
    return hashlib.sha256(x.tobytes()).hexdigest()


def build_schedules(case, start, master, factors, base, quiet):
    """Only current or past gates are visible. Inputs contain no held outcomes."""
    spec = PROTOCOL["cases"][case]
    count = len(start)
    if spec.get("shift_s2"):
        # These gates are exogenous, shared by all policies. Only bit 0 affects
        # the delivery score. The controller has an initial observation at 0.
        observations = np.maximum(0, STEP - spec.get("stale_events",0))
        labels = np.stack([gate_labels(j, master, True)[0][observations] for j in range(count)])
        base = [np.where((labels[:,:,None]&1)!=0, x, quiet) for x in base]
    result = {}
    for name in NAMES if case=="nominal" else NAMES[:3]:
        scores = base[int(name=="B5-R")]
        dec = schedule(scores, [factors[name]])
        maps = expand(dec["chosen"][0])
        np.testing.assert_array_equal(maps[:,STEP+L],dec["chosen"][0])
        np.testing.assert_array_equal((np.diff(maps,axis=1)!=0).sum(axis=1),dec["changed"][0].sum(axis=1))
        assert not maps[:,:L].any()
        result[name] = (maps, {k:v[0] for k,v in dec.items()})
    return result


def complete_window_means(risk):
    """The first 5 and final 45 payloads are not complete activation windows."""
    return risk[L:L+H*NWIN].reshape(NWIN,H).mean(axis=1)


def held_metrics(radio, plan, path, entry, j, indices, reference, quiet, cache):
    maps, decisions = entry
    active = maps[j]
    labels, busy, uniforms, meta = path
    key = (j, active.tobytes())
    # Identical schedules on the same physical path have identical results.
    if key not in cache:
        cond, stats = evaluate(radio, plan[active, indices], busy, uniforms)
        model = reference[active,indices]
        if quiet is not None:
            model = np.where(labels & 1, model, quiet[active,indices])
        cum, rf = complete_window_means(model), complete_window_means(cond)
        # Only the evaluator sees the full gate sequence and the generating law.
        failed = cum > EPS
        stats.update(risk_ppm=cond.mean()*1e6, model_ppm=model.mean()*1e6,
                     frac36=(active!=0).mean(), n_frames=EVENTS, n_complete=NWIN,
                     pass_pct=100*(~failed).mean(), held_exceed_pct=100*(rf>EPS).mean(),
                     overshoot_ppm=1e6*np.maximum(0,cum-EPS).mean(),
                     held_overshoot_ppm=1e6*np.maximum(0,rf-EPS).mean(),
                     max_model_ppm=1e6*cum.max(), max_held_ppm=1e6*rf.max(),
                     lag_transitions=meta["lag_transitions"], schedule_sha256=digest(active))
        assert stats["actual_unconfirmed"] == stats["actual_received_unconfirmed"] + stats["miss_count"]
        assert 0 <= stats["miss_count"] <= EVENTS
        cache[key] = (stats,failed)
    stats, failed = cache[key]
    passed = decisions["passed"][j,:-1]
    return dict(**stats,changes=int(decisions["changed"][j].sum()),
                guard_holds=int(decisions["held"][j].sum()),
                fallback_count=int(decisions["fallback"][j].sum()),
                own_pass_pct=100*passed.mean(), false_pass_pct=100*(passed & failed).mean())


def anchor():
    """Recreate Stage 23 at one original cell from inputs, not archived scores."""
    plan = planned(0)
    phase, count = 0, 32
    scores = event_tables(plan, forward(phase))
    base = tuple(tick_scores(v, TRUTH) for v in scores)
    schedules = build_schedules("nominal",TRUTH,0,dict.fromkeys(NAMES,1.),base,None)
    saved = ROOT / "results/stage23"
    locks = json.loads((saved/"schedule_lock.json").read_text(encoding="utf-8"))
    expected = next(x for x in locks if x["phase"]==x["uid"]==0 and x["tau_us"]==2000)["hashes"]
    frame = pd.read_csv(saved/"23_sessions.csv", float_precision="round_trip")
    frame = frame.query("uid == 0 and phase == 0 and tau_us == 2000").set_index(["j","policy"])
    record = {}
    paths = paired_paths("nominal",count,23012027)
    cache = {}
    for name in ("B2-A","B5-R"):
        sha = digest(schedules[name][0])
        assert sha==expected[name], name
        record[name] = sha
        for j, path in enumerate(paths):
            x = held_metrics(receiver(phase), plan, path, schedules[name], j, (TRUTH[j]+E)%MOD,
                             scores[1], None, cache)
            gold = frame.loc[(j,name)]
            for k in ["changes","guard_holds","miss_count","fallback_count"]:
                assert x[k] == gold[k], (k,j,name)
            for k in ["data","actual_data","actual_dup","dup","response","received_unconfirmed"]:
                np.testing.assert_allclose(x[k],gold[k],rtol=5e-12,atol=1e-15)
            np.testing.assert_allclose([x["risk_ppm"]/1e6, x["pass_pct"]/100,x["frac36"]],
                                       [gold.risk,gold.common_pass_fraction,gold.frames_K36/EVENTS],
                                       rtol=5e-12,atol=1e-15)
    return record


def run_cell(task):
    uid, phase, count, master, factors = task
    plan, radio = planned(uid), receiver(phase)
    starts = TRUTH[:count]
    indices = (starts[:,None]+E)%MOD
    raw = event_tables(plan,forward(phase))
    reference = raw[1]
    base = tuple(tick_scores(t,starts) for t in raw)
    # With external activity gated off the DATA error has no shared source.
    d0 = radio.eval(np.arange(37),0.,0.,0.)[2]
    quiet = d0[plan].prod(axis=-1)
    quiet_scores = tick_scores(quiet, starts)
    start_risk = reference[0,indices[:,:L]].sum(axis=-1)
    tail = np.stack([reference[:,i[-(H-L):]].sum(axis=-1) for i in indices])
    curve = diagnostic(base[0],base[1], start_risk,tail)
    rows = []
    cache = {}
    old_kind = None
    for case, spec in PROTOCOL["cases"].items():
        kind = path_kind(case)
        if old_kind != kind:
            cache.clear()
        old_kind = kind
        forecast = base
        actual = reference
        if "assume_p" in spec or "assume_tau_us" in spec or "assume_phase_error_deg" in spec:
            alt = forward(phase, spec.get("assume_p",.1), spec.get("assume_tau_us",2000),
                          spec.get("assume_phase_error_deg",0))
            scores = event_tables(plan,alt)
            forecast = tuple(tick_scores(t,starts) for t in scores)
            if case == "high_load":
                actual = scores[1]
            del scores
        choices = build_schedules(case,starts,master,factors,forecast,quiet_scores)
        if case=="gamma":
            actual = event_tables(plan, gamma_forward(BLE,radio))[1]
        paths = paired_paths(kind, count, master)
        for j, path in enumerate(paths):
            for name, entry in choices.items():
                stats = held_metrics(radio,plan,path,entry,j,indices[j],actual,
                                     quiet if kind=="switch" else None, cache)
                rows.append(dict(case=case,uid=uid,phase=phase,j=j,c0=int(starts[j]),
                                 policy=name,factor=factors[name],**stats))
    return rows, curve
