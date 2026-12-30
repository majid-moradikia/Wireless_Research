"""Forecast and common evaluation models. Held radio draws never enter these functions."""
import hashlib
import json
from functools import lru_cache
from math import fsum
from pathlib import Path

import numpy as np

from afh.interference import bridges, transition
from afh.phy import Radio
from afh.optimization import MOD, EPS
from hops23 import hops
from policy import EVENTS, H, L, TICKS, operating, match, schedule
from run23 import PLAN

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text(encoding="utf-8"))
BLE = json.loads((ROOT / "configs/pilot.json").read_text(encoding="utf-8"))["ble"]
GRID = np.arange(PROTOCOL["grid_hundredths"][0], PROTOCOL["grid_hundredths"][1]+1)/100
TRUTH = np.arange(32) * 2048
CAL = TRUTH + PROTOCOL["calibration_offset"]
NAMES = ["B2-A", "B2-M", "B5-R", "B2-U"]


def setup():
    assert set(PROTOCOL["calibration_cids"]).isdisjoint(PLAN["channel_id_hex"])
    assert set(CAL).isdisjoint(TRUTH)
    for u, cid in enumerate(PROTOCOL["calibration_cids"], 1):
        assert cid == hashlib.sha256(f"Paper01-Stage24-CID-{u}".encode()).hexdigest()[:4].upper()
    assert (EVENTS, H, L, EPS) == (6000, 50, 5, PROTOCOL["epsilon"])
    assert len(GRID) == 100 and GRID[-1] == 1


@lru_cache(maxsize=4)
def planned(uid, calibration=False):
    # Only the XOR of address halves enters the hopping calculation. These
    # are mathematical identifiers, not over-the-air addresses for a device.
    if calibration:
        identifier = int(PROTOCOL["calibration_cids"][uid-1], 16)
        return hops((0xA3B2 << 16) | (0xA3B2 ^ identifier))
    return hops(int(PLAN["test_aa_hex"][uid], 16))


@lru_cache(maxsize=8)
def receiver(phase, err=0):
    cfg = json.loads((ROOT / "configs/pilot.json").read_text(encoding="utf-8"))
    cfg["link"]["second_path_phase_rad"] += phase * np.pi / 2 + np.deg2rad(err)
    return Radio(cfg, ROOT / "data/fixtures")


@lru_cache(maxsize=8)
def external_paths(p, tau):
    if p == .1 and tau == 2000:
        with np.load(ROOT / "data/fixtures/bridges_primary.npz", allow_pickle=False) as f:
            return {(a,b): f[f"external_{a}{b}"] for a in range(2) for b in range(2)}
    cfg = json.loads((ROOT / "configs/pilot.json").read_text(encoding="utf-8"))
    cfg["traffic"]["external"].update(busy_fraction=p, correlation_time_us=tau,
        mean_busy_duration_us_derived=tau/(1-p), mean_idle_duration_us_derived=tau/p)
    return bridges(cfg, "external", 2001)[0]


@lru_cache(maxsize=36)
def forward(phase, p=.1, tau=2000, err=0):
    """Same forward failure kernel as Stage 23. Collocated Wi-Fi affects ACK only."""
    radio = receiver(phase, err)
    pr = np.array([1-p, p])
    f = np.empty((37, 2, 2))
    trans = transition(p, tau, BLE["subevent_spacing_us"])
    for (a,b), paths in external_paths(p, tau).items():
        assert paths.shape == (512, 2)
        d = radio.eval(np.arange(37)[:, None], paths[:,0], paths[:,1], 0.)[2]
        f[:,a,b] = trans[a,b] * d.mean(axis=1)
    assert (f >= 0).all() and (f <= trans[None,:,:] + 1e-15).all()
    return pr, f


def event_tables(plan, kernel):
    """Vectorized Eq. (16) and Eq. (19), all 38 maps, all counters."""
    prior, f = kernel
    q = np.einsum("i,kij->k", prior, f)
    independent, markov = np.ones(plan.shape[:2]), np.empty(plan.shape[:2])
    for m, row in enumerate(plan):
        state = np.broadcast_to(prior, (MOD,len(prior)))
        for hop in row.T:
            independent[m] *= q[hop]
            state = np.einsum("...i,...ij->...j", state, f[hop])
        markov[m] = state.sum(axis=-1)
    return independent, markov


def tick_scores(event, starts):
    """Score 50 events after activation, including counter wrap in the last session.

    Repeated counters reuse the same sum. Compute each assessed window
    using fsum, matching Stage 23's compensated scoring at decision ticks.
    """
    ca = (starts[:,None] + np.arange(TICKS)*H + L) % MOD
    cols, ix = np.unique(ca.ravel(), return_inverse=True)
    vals = np.empty((len(cols),len(event)))
    for k, row in enumerate(event):
        windows = np.lib.stride_tricks.sliding_window_view(np.r_[row,row[:H-1]], H)
        vals[:,k] = np.fromiter(map(fsum,windows[cols]),float,count=len(cols)) / H
    return vals[ix].reshape(*ca.shape,len(event))


def calibration_cell(key):
    u, phase, J = key
    event = event_tables(planned(u, True),forward(phase))
    scores = [tick_scores(a,CAL[:J]) for a in event]
    # No replay, loss counts, validation scores or packet outcomes are used.
    baseline = operating(scores[0], GRID).mean(axis=1)
    target = operating(scores[1], [1.])[0].mean(axis=0)
    return baseline,target


def lock(costs):
    x, y = [np.mean(a,axis=0) for a in zip(*costs)]
    factor = match(GRID, x, y)
    changes_factor = match(GRID, x[:,::-1], y[::-1])
    return x, dict(factor=factor, changes_factor=changes_factor, target_fraction=float(y[0]),
                   target_changes=float(y[1]), n_links=len(costs))


def diagnostic(ind, ref, ref_start, ref_tail):
    """Secondary held-out model curve. A diagnostic only, never a choice rule."""
    dec = schedule(ind, GRID)
    chosen = dec["chosen"]
    score = np.take_along_axis(ref[None,:,:,:],chosen[...,None],axis=-1)[...,0]
    tail = np.take_along_axis(ref_tail[None,:,:],chosen[:,:,-1,None],axis=-1)[...,0]
    risk = (ref_start[None,:] + H*score[:,:,:-1].sum(axis=-1) + tail)/EVENTS
    time36 = (H*(chosen!=0).sum(axis=-1)-L*(chosen[:,:,-1]!=0))/EVENTS
    return np.column_stack([time36.mean(1), dec["changed"].sum(2).mean(1),risk.mean(1)*1e6,
                            (score[:,:,:-1]<=EPS).mean((1,2))*100])
