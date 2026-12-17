"""Stationary continuous-time source model and packet occupancy (notebook 01).

State 0 is OFF, 1 is ON. All time arguments here have units of microseconds.
Gates multiply an already generated path without resetting its hidden state.
"""

from math import expm1, ceil

import numpy as np

STREAMS = ("external", "collocated", "data", "ack", "recognition")


def session_rng(j: int, role: str, master: int = 20261218) -> np.random.Generator:
    """Return a fresh Stage 21A PCG64 stream, indexed by session and purpose only.

    Example: session_rng(0, "data").random((50, 4)) reproduces the first 50 rows
    of the full uniform plane. Keep subevents in the array even when skipped.
    """
    if role not in STREAMS or not isinstance(j, int) or not 0 <= j < 32:
        raise ValueError("Invalid session index or stream role")
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([master, j, STREAMS.index(role), 21])))


def transition(pi: float, tau: float, dt: float) -> np.ndarray:
    """Exact CTMC transition law. State order is OFF, ON."""
    if not (0 <= pi <= 1 and tau > 0 and dt >= 0 and np.isfinite([tau, dt]).all()):
        raise ValueError("Invalid CTMC parameters")
    change = -expm1(-dt / tau)
    up, down = pi * change, (1 - pi) * change
    return np.array([[1 - up, up], [down, 1 - down]])


def _path(rng, pi, tau, duration, state):
    """One conditional-start path, censored at duration, with terminal state.

    Time units are us. The mean dwell times below are the inverse CTMC rates
    in those same units. No sampling grid or truncation to integer time.
    """
    if pi in (0, 1):
        return ([(0.0, duration)] if pi else []), int(pi)
    means = (tau / pi, tau / (1 - pi))
    t, busy = 0.0, []
    for _ in range(10_000_000):
        jump = t + rng.exponential(means[state])
        if state and jump > t:
            busy.append((t, min(jump, duration)))
        if jump >= duration:
            # A jump exactly at the boundary changes Z(duration), with no
            # additional occupied time in this half-open interval.
            return busy, (1 - state if jump == duration else state)
        t, state = jump, 1 - state
    raise RuntimeError("CTMC exceeded jump limit")


def intervals(rng: np.random.Generator, pi: float, tau: float, duration: float) -> np.ndarray:
    """Return [n_on,2] ON intervals, sorted with a stationary initial state.

    pi is the long-run ON fraction. tau is the correlation time and duration is
    the censoring limit. Generate the whole latent path before applying gates.
    """
    if not (0 <= pi <= 1 and tau > 0 and duration > 0 and np.isfinite([tau, duration]).all()):
        raise ValueError("Invalid traffic parameters")
    state = int(rng.random() < pi) if 0 < pi < 1 else int(pi)
    busy, _ = _path(rng, pi, tau, duration, state)
    return np.asarray(busy, dtype=float).reshape(-1, 2)


def occupancy(intervals, starts, length):
    """Exact overlap fraction for [start,start+length) against disjoint ON spans."""
    spans = np.asarray(intervals, dtype=float).reshape(-1, 2)
    starts = np.asarray(starts, dtype=float)
    if (
        not np.isfinite(length)
        or length <= 0
        or not np.isfinite(starts).all()
        or not np.isfinite(spans).all()
        or np.any(np.diff(spans.ravel()) < 0)
    ):
        raise ValueError("Need finite windows and disjoint sorted ON spans")
    if not len(spans):
        return np.zeros_like(starts)
    on, off = spans.T
    ends = starts + length
    # i is the first possibly intersecting burst. j is past the last.
    i = np.searchsorted(off, starts, side="right")
    j = np.searchsorted(on, ends, side="left")
    durations = np.r_[0.0, np.cumsum(off - on)]
    first = np.minimum(i, len(on) - 1)
    last = np.maximum(j - 1, 0)
    single = np.minimum(off[first], ends) - np.maximum(on[first], starts)
    total = (
        (off[first] - np.maximum(starts, on[first]))
        + (durations[last] - durations[first + 1])
        + (np.minimum(ends, off[last]) - on[last])
    )
    covered = np.where(i >= j, 0.0, np.where(j == i + 1, single, total))
    return np.clip(covered / length, 0.0, 1.0)


def _supported_pairs(pi, tau, duration):
    p = transition(pi, tau, duration)
    for start, prior in enumerate((1 - pi, pi)):
        for end in (0, 1):
            if prior > 0 and p[start, end] > 0:
                yield start, end, p[start, end]


def bridges(cfg: dict, source: str, seed: int) -> tuple[dict, list]:
    """Independent rejection samples per boundary pair, preserving D/A timing."""
    rng = np.random.default_rng(seed)
    process, cal, ble = cfg["traffic"][source], cfg["kernel_calibration"], cfg["ble"]
    pi, tau = process["busy_fraction"], process["correlation_time_us"]
    n = cal["paths_per_enabled_source_per_positive_boundary_state_pair"]
    duration = cal["duration_per_interval_us"]
    windows = [(0, ble["data_duration_us"]), (ble["ack_offset_us"], ble["ack_duration_us"])]
    samples, log = {}, []
    for start, end, p in _supported_pairs(pi, tau, duration):
        accepted = []
        limit = min(1_000_000, ceil(4 * n / p))
        for draws in range(1, limit + 1):
            busy, terminal = _path(rng, pi, tau, duration, start)
            if terminal != end:
                continue
            accepted.append(
                [
                    sum(max(0.0, min(b, t + width) - max(a, t)) for a, b in busy) / width
                    for t, width in windows
                ]
            )
            if len(accepted) == n:
                break
        if len(accepted) != n:
            raise RuntimeError(
                f"{source} {seed} {start}->{end} accepted {len(accepted)} of {limit} attempts, needed {n}"
            )
        values = np.clip(np.asarray(accepted), 0.0, 1.0)
        samples[start, end] = values
        md, ma = values.mean(axis=0)
        sed, sea = values.std(axis=0, ddof=1) / np.sqrt(n)
        log.append(
            dict(
                source=source,
                seed=seed,
                start_state=start,
                end_state=end,
                exact_transition_prob=p,
                attempted=draws,
                accepted=n,
                rejection_limit=limit,
                acceptance_fraction=n / draws,
                mean_data_overlap_frac=md,
                mean_ack_overlap_frac=ma,
                se_data_overlap_frac=sed,
                se_ack_overlap_frac=sea,
            )
        )
    return samples, log


def windows(ble: dict, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Return [events, subevents] matrices of DATA and possible reply starts in µs."""
    x = np.arange(ble["nse"]) * ble["subevent_spacing_us"]
    y = x + ble["ack_offset_us"]
    if (
        not n > 0
        or y[-1] + ble["ack_duration_us"] > ble["transport_deadline_us"]
        or ble["transport_deadline_us"] > ble["iso_interval_us"]
        or ble["data_duration_us"] + ble["ifs_us"] != ble["ack_offset_us"]
        or ble["ack_offset_us"] + ble["ack_duration_us"] + ble["mss_us"] > ble["subevent_spacing_us"]
    ):
        raise ValueError("Invalid event spacing or missed deadline")
    starts = np.arange(n)[:, None] * ble["iso_interval_us"]
    return starts + x, starts + y


def overlap_planes(ble: dict, external: np.ndarray, local: np.ndarray, regimes: np.ndarray) -> np.ndarray:
    """Return [3,events,subevents] fractions in external DATA, external ACK, local ACK order.

    The enabled flags (X bit 0, Y bit 1) operate per event. Input paths continue
    through off periods. Example: regimes=np.full(50, 3) gives combined operation.
    """
    r = np.asarray(regimes)
    if r.ndim != 1 or r.dtype.kind not in "iu" or np.any((r < 0) | (r > 3)):
        raise ValueError("Expected one integer scenario code per event in 0..3")
    d, a = windows(ble, len(r))
    x, y = ((r[:, None] & flag) != 0 for flag in (1, 2))
    return np.stack(
        (
            x * occupancy(external, d, ble["data_duration_us"]),
            x * occupancy(external, a, ble["ack_duration_us"]),
            y * occupancy(local, a, ble["ack_duration_us"]),
        )
    )
