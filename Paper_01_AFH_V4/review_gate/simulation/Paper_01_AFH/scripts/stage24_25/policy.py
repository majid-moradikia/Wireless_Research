"""Forecast-only B2-A/B5-R decisions and threshold calibration for one-minute runs."""

import numpy as np

from afh.controller import H, L
from afh.optimization import BANK, EPS

EVENTS = 6000
TICKS = EVENTS // H


def _factors(values):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not values.size or not np.all((values > 0) & (values <= 1)):
        raise ValueError("Expected a nonempty vector of threshold factors in (0, 1]")
    return values


def schedule(scores, factors):
    """Return [factor, session, tick] proposals from [session, tick, map] risks.

    Scores must already refer to the activation counter at each tick. B2-A
    and B5-R share the same selection rule given their respective forecasts.
    'passed' uses the internal threshold, including at the final partial window.
    """
    risks = np.asarray(scores, dtype=float)
    if risks.ndim != 3 or risks.shape[1:] != (TICKS, len(BANK)) or not np.isfinite(risks).all():
        raise ValueError("Expected finite scores with shape [sessions, 120, 38]")
    threshold = EPS * _factors(factors)[:, None]
    margin = 0.8 * threshold
    # If the full map fails, the global minimizer is either the best
    # feasible map or the fallback. Bank order resolves ties in both cases:
    # full map first, then reduced maps ordered by their enabled tuples.
    best = risks.argmin(axis=-1).astype(np.uint8)
    raw = np.where(risks[None, ..., 0] <= threshold[..., None], np.uint8(0), best)
    chosen = np.empty_like(raw)
    changed = np.empty(raw.shape, bool)
    held = np.empty(raw.shape, bool)
    passed = np.empty(raw.shape, bool)
    sessions = np.arange(len(risks))
    active = np.zeros(raw.shape[:2], np.uint8)
    streak = np.zeros_like(active, bool)
    # L < H, so the previous proposal is active by the next assessment.
    for t in range(TICKS):
        now = risks[:, t]
        proposal = raw[..., t]
        guard = (active != 0) & (proposal == 0) & (now[sessions, active] <= threshold)
        qualifies = guard & (now[:, 0] <= margin)
        hold = guard & ~(qualifies & streak)
        selected = np.where(hold, active, proposal)
        chosen[..., t] = selected
        changed[..., t] = selected != active
        held[..., t] = hold
        passed[..., t] = now[sessions, selected] <= threshold
        active = selected
        streak = qualifies & hold
    # A guard can only retain a feasible map. Thus precisely the fallback
    # proposals fail the internal threshold, even if they stay on map zero.
    return dict(chosen=chosen, fallback=~passed, changed=changed, held=held, passed=passed, raw=raw)


def expand(chosen):
    """Convert [..., 120] proposals to [..., 6000] active maps with a five-event lag."""
    chosen = np.asarray(chosen)
    if not chosen.ndim or chosen.shape[-1] != TICKS:
        raise ValueError("Expected 120 proposals on the final axis")
    active = np.empty((*chosen.shape[:-1], EVENTS), dtype=chosen.dtype)
    active[..., :L] = 0
    active[..., L:] = chosen[..., np.arange(EVENTS - L) // H]
    return active


def operating(scores, factors):
    """Return [factor, session, 2] for fraction of time at K36 and changes/minute."""
    decisions = schedule(scores, factors)
    reduced = decisions["chosen"] != 0
    # Startup uses map 0. The final decision contributes H-L events.
    frames = H * reduced.sum(axis=-1) - L * reduced[..., -1]
    return np.stack((frames / EVENTS, decisions["changed"].sum(axis=-1)), axis=-1)


def match(grid, mean_costs, target):
    """Minimize K36 fraction gap, then change-count gap, then prefer larger factors."""
    grid = _factors(grid)
    costs = np.asarray(mean_costs, dtype=float)
    target = np.asarray(target, dtype=float)
    if costs.shape != (grid.size, 2) or target.shape != (2,):
        raise ValueError("Expected [grid size, 2] mean costs and a two-element target")
    if not np.isfinite(costs).all() or not np.isfinite(target).all():
        raise ValueError("Operating costs and target must be finite")
    fraction, changes = np.round(np.abs(costs - target), 12).T
    winner = np.lexsort((-grid, changes, fraction))[0]
    return float(grid[winner])
