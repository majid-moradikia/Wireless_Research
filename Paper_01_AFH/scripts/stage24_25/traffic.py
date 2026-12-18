"""Held RF paths, exogenous gates and per-payload outcomes for Stages 24–25.

All times are in microseconds. A history keeps a common local process and
all three packet-draw planes across stressors, schedules and policies.
"""

from hashlib import sha256

import numpy as np
from scipy.linalg import expm

from afh.controller import H, L, regimes
from afh.interference import intervals, overlap_planes, session_rng
from afh.reliability import conditional, sampled

N, NSE = 6000, 4
T = N * 10000


def _rng(master, j, stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([master, j, stream])))


def gate_labels(j, master, dynamic=False):
    """Return S0 or phase-advanced S2 and the advance in events, without RF draws."""
    if not dynamic:
        return np.full(N, 3, dtype=np.uint8), 0
    phase = int(_rng(master, j, 2501).integers(0, 200))
    return regimes(200)[2, (np.arange(N) + phase) % 200], phase


def _lag_transitions(labels):
    """Count assessment windows with a new external gate state at n+1,...,n+4."""
    ticks = np.arange(0, len(labels) - L + 1, H)
    gate = labels[ticks[:, None] + np.arange(L)] & 1
    return int(np.count_nonzero(np.any(gate[:, 1:] != gate[:, :-1], axis=1)))


def _gamma_intervals(rng, pi, tau_us, duration):
    """Stationary alternating renewal with gamma(2) ON and exponential OFF.

    tau_us specifies the matched Markov dwell means. The interval containing
    the origin, conditional on ON, is length-biased gamma(3) at the same
    scale. Its residual is a uniform fraction of that length. OFF is memoryless.
    """
    scale = tau_us / (2 * (1 - pi))
    mean_off = tau_us / pi
    busy = []
    t = 0.0
    if rng.random() < pi:
        t = rng.gamma(3, scale) * rng.random()
        busy.append((0.0, min(t, duration)))
    while t < duration:
        start = t + rng.exponential(mean_off)
        if start >= duration:
            break
        t = start + rng.gamma(2, scale)
        busy.append((start, min(t, duration)))
    return np.asarray(busy, dtype=float).reshape(-1, 2)


def _gamma_lag(pi, tau_us):
    """Autocorrelation of 1{ON} at 1 ms via OFF → ON1 → ON2 → OFF."""
    up, step = pi / tau_us, 2 * (1 - pi) / tau_us
    generator = np.array([[-up, up, 0], [0, -step, step], [step, 0, -step]])
    # Given ON at a stationary time, each of the two stages is equally likely.
    p_on_given_on = expm(1000 * generator)[1:, 1:].sum() / 2
    return float((p_on_given_on - pi) / (1 - pi))


def _digest(array):
    return sha256(np.asarray(array, dtype="<f8").tobytes()).hexdigest()


def _diagnostics(spans, theory):
    """Stage 23 latent statistics, excluding incomplete dwells at either end."""
    on, off = spans.T
    complete = (on > 0) & (off < T)
    grid = np.arange(0, T, 1000)
    state = np.searchsorted(spans.ravel(), grid, side="right") % 2
    return dict(occupancy=float((off - on).sum() / T),
                mean_on_us=float((off - on)[complete].mean()),
                mean_idle_us=float((on[1:] - off[:-1]).mean()),
                sampled_lag1ms=float(np.corrcoef(state[:-1], state[1:])[0, 1]),
                theory_lag1ms=float(theory), sha256=_digest(spans))


def draws(ble, j, master, tau_us=2000, law="markov", dynamic=False, pi=.1):
    """Return labels, overlap fractions, packet uniforms and scalar diagnostics.

    Only the external source changes law, occupancy or dwell means. The local
    source remains a stationary CTMC with pi=.1 and tau=2000 us. Generate both
    complete paths before masking either, including the five initial events.
    """
    if ble["nse"] != NSE or ble["iso_interval_us"] != 10000:
        raise ValueError("Expected four subevents per 10 ms event")
    if not 0 < pi < 1 or not np.isfinite(tau_us) or tau_us <= 0:
        raise ValueError("Expected 0 < pi < 1 and positive finite tau_us")
    labels, phase = gate_labels(j, master, dynamic)
    if law == "markov":
        external = intervals(session_rng(j, "external", master), pi, tau_us, T)
        theory = np.exp(-1000 / tau_us)
    elif law == "gamma":
        external = _gamma_intervals(_rng(master, j, 2502), pi, tau_us, T)
        theory = _gamma_lag(pi, tau_us)
    else:
        raise ValueError("Expected markov or gamma")
    local = intervals(session_rng(j, "collocated", master), .1, 2000, T)
    busy = overlap_planes(ble, external, local, labels)
    uniforms = np.stack([session_rng(j, name, master).random((N, NSE))
                         for name in ("data", "ack", "recognition")])
    meta = dict(j=j, tau_us=tau_us, pi=pi, law=law, dynamic=dynamic, phase_events=phase,
                lag_transitions=_lag_transitions(labels), labels_sha256=sha256(labels.tobytes()).hexdigest(),
                busy_sha256=_digest(busy), uniform_sha256=_digest(uniforms))
    for role, spans, lag in (("external", external, theory), ("collocated", local, np.exp(-.5))):
        meta.update({role + "_" + key: value for key, value in _diagnostics(spans, lag).items()})
    return labels, busy, uniforms, meta


def evaluate(radio, channels, busy, uniforms, alpha=0.5):
    """Conditional U vector, expected and sampled rates, and sampled terminal counts.

    U is undelivered. R is delivered but unconfirmed. A missed confirmation
    includes both U and R. Transmission costs are per offered payload.
    """
    shape = (N, NSE)
    if channels.shape != shape or busy.shape != (3, *shape) or uniforms.shape != (3, *shape):
        raise ValueError("Expected one 6000 × 4 schedule and two 3 × 6000 × 4 input arrays")
    _, _, qd, qa = radio.eval(channels, *busy)
    expected, _ = conditional(qd, qa, alpha)
    flags, received, confirmed = sampled(qd, qa, uniforms, alpha)
    u, r, _, data, dup, response = expected.mean(axis=0)
    metrics = dict(miss_count=int((~received).sum()), data=float(data), dup=float(dup),
                   actual_data=float(flags["DATA_sent"].sum() / N),
                   actual_dup=float(flags["duplicate_attempt"].sum() / N),
                   response=float(response), unconfirmed=float(u + r), received_unconfirmed=float(r),
                   actual_unconfirmed=int((~confirmed).sum()),
                   actual_received_unconfirmed=int((received & ~confirmed).sum()))
    return expected[:, 0], metrics
