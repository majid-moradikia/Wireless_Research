"""Stage 21A known-current-statistics controller and clock.

No controller call receives a future label, held outcome or packet draw.
A schedule can be replayed from exogenous labels and precomputed forecasts.
The map changes before the first subevent at both simulated endpoints.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .optimization import BANK, EPS, MOD, SCENARIOS

H, L = 50, 5  # events, each 10 ms
MARGIN = 0.8 * EPS
POLICIES = ("B0", "B1-A", "B2-A", "B3-Direct", "B5-R", "B5-T")
PROFILES = ("S0", "S1", "S2")
# Index 0 is independent, index 1 is the Markov estimator.
MODEL = dict(zip(POLICIES, (1, 0, 0, 1, 1, 1)))
Lookup = Callable[[int, int], tuple[np.ndarray, int]]


def regimes(n_events: int = 6000) -> np.ndarray:
    """Return [profile,event] scenario IDs as defined by the Stage 21A gates.

    Each gate only enables effects of a continuous source. It never resets
    that source. For example, regimes()[1, 173] is external-only (index 1).
    """
    n = np.arange(n_events)
    labels = np.array([0, 1, 3, 2, 0], dtype=np.uint8)
    return np.vstack(
        (
            np.full(n_events, 3, np.uint8),
            labels[np.searchsorted([173, 516, 863, 1037], n % 1200, side="right")],
            labels[np.searchsorted([37, 83, 127, 169], n % 200, side="right")],
        )
    )


@dataclass(frozen=True)
class Proposal:
    """One pre-activation decision. Raw precedes hysteresis, chosen follows it."""

    raw: int
    chosen: int
    reason: str
    streak_out: int
    qualifies: bool
    fallback: bool
    allowed: int
    feasible: int


def select(policy: str, own: np.ndarray, active: int, streak: int, b1: int) -> Proposal:
    """Apply the exact controller rule at one assessment, without advancing time.

    own is [38, >=3] at the future activation counter under the current label.
    Columns are mean miss probability, duplicates and DATA attempts per payload.
    active and b1 are bank indices. streak is 1 only after a qualifying wait.
    Example: select("B5-R", scores, 0, 0, 36) starts from the full map.
    """
    if policy not in POLICIES or not 0 <= active < 38 or streak not in (0, 1) or not 1 <= b1 <= 37:
        raise ValueError("Invalid policy, active map, recovery streak or marginal map")
    if own.ndim != 2 or own.shape[0] != 38 or own.shape[1] < 3 or not np.isfinite(own[:, :3]).all():
        raise ValueError("Expected forecast [38 maps, at least 3 metrics]")
    r = own[:, 0]
    if policy == "B0":
        if active or streak:
            raise ValueError("B0 must remain on the full map")
        return Proposal(0, 0, "static", 0, False, False, 1, int(r[0] <= EPS))
    allowed = tuple(dict.fromkeys((0, b1, active))) if policy == "B1-A" else range(38)
    feasible = [m for m in allowed if r[m] <= EPS]
    if not feasible:
        # No reliability claim attaches to this forced continuation.
        raw = min(allowed, key=lambda m: (r[m], -len(BANK[m]), m))
        return Proposal(raw, raw, "fallback", 0, False, True, len(allowed), 0)
    if 0 in feasible:
        raw = 0
    elif policy == "B5-T":
        raw = min(feasible, key=lambda m: (own[m, 2], own[m, 1], r[m], m))
    else:
        raw = min(feasible, key=lambda m: (r[m], m))
    chosen = raw
    qualifies = bool(active and r[active] <= EPS and r[0] <= MARGIN)
    next_streak = 0
    if policy == "B3-Direct":
        reason = "direct"
    elif r[active] > EPS:
        reason = "urgent"
    elif active != 0 and raw == 0:
        if qualifies and streak:
            reason = "restore"
        else:
            reason = "guard_wait" if qualifies else "guard_margin"
            next_streak = int(qualifies)
            chosen = active
    else:
        reason = "same_k"
    return Proposal(raw, chosen, reason, next_streak, qualifies, False, len(allowed), len(feasible))


class Controller:
    """One session with at most one in-flight map update, initially all37."""

    def __init__(self, policy: str):
        if policy not in POLICIES:
            raise ValueError(policy)
        self.policy = policy
        self.active = self.streak = 0
        self.pending: tuple[int, int] | None = None
        self.last = -1
        self.last_decision = -H

    def begin_event(self, n: int) -> bool:
        """Advance one 10 ms event. Return True only on a changed-map activation."""
        if n != self.last + 1 or n > self.last_decision + H + 1:
            raise ValueError("Events must be consecutive")
        if n > self.last_decision + H:
            raise ValueError("Missed the previous assessment")
        self.last = n
        if self.pending is not None and self.pending[0] == n:
            self.active = self.pending[1]
            self.pending = None
            return True
        return False

    def assess(self, counter: int, label: int, lookup: Lookup) -> Proposal:
        """Assess at n=0,50,… using only label(n) and counter(n) plus state.

        lookup(label, activation_counter) returns (own score matrix, B1 row).
        The five-event wait applies equally to urgent and fallback changes.
        """
        if self.last != self.last_decision + H or self.pending is not None:
            raise ValueError("Invalid assessment tick or update still pending")
        own, b1 = lookup(label, (int(counter) + L) % MOD)
        proposal = select(self.policy, own, self.active, self.streak, b1)
        self.streak = proposal.streak_out
        if proposal.chosen != self.active:
            self.pending = (self.last + L, proposal.chosen)
        self.last_decision = self.last
        return proposal


def replay(policy: str, labels: np.ndarray, c0: int, lookup: Lookup) -> tuple[np.ndarray, pd.DataFrame]:
    """Return active map at each event and one logged row per assessment.

    The chronological driver passes just the current scenario ID to assess.
    c0 is the session's initial 16-bit event counter. A truncated trace may
    end with a pending request, which is never counted as an activation.
    """
    control = Controller(policy)
    active = np.empty(len(labels), np.uint8)
    rows = []
    for n, label in enumerate(labels):
        control.begin_event(n)
        active[n] = control.active
        if n % H == 0:
            ca = (c0 + n + L) % MOD
            streak = control.streak
            result = control.assess((c0 + n) % MOD, int(label), lookup)
            rows.append(
                dict(
                    nd=n,
                    na=n + L,
                    ca=ca,
                    scenario=SCENARIOS[int(label)],
                    active=control.active,
                    streak_in=streak,
                    raw=result.raw,
                    chosen=result.chosen,
                    reason=result.reason,
                    qualifies=result.qualifies,
                    streak_out=result.streak_out,
                    fallback=result.fallback,
                    n_feasible=result.feasible,
                    request=control.pending is not None,
                )
            )
    return active, pd.DataFrame(rows)


def verify_schedule(results: Path) -> dict[str, int]:
    """Rebuild all Stage 21A assessments from its verified results/ score table.

    Check every input tick, decision, guard state, active event and activation
    against the original records. Held radio and packet outcomes are unused.
    """
    with np.load(results / "model_table.npz") as z:
        values, marginal = z["scores"], z["b1_index"]
        position = {int(c): k for k, c in enumerate(z["activation_counter"])}
        np.testing.assert_array_equal(z["scenarios"], SCENARIOS)
    with np.load(results / "schedule.npz") as z:
        expected = z["active"]
        np.testing.assert_array_equal(z["policies"], POLICIES)
        np.testing.assert_array_equal(z["profiles"], PROFILES)
        np.testing.assert_array_equal(z["regime"], regimes())
        np.testing.assert_array_equal(z["counter"], (2048 * np.arange(32)[:, None] + np.arange(6000)) % MOD)
    rows = []
    changes = 0
    labels = regimes()
    for j in range(32):
        for p, profile in enumerate(PROFILES):
            for k, policy in enumerate(POLICIES):

                def lookup(s, ca, model=MODEL[policy]):
                    return values[s, model, position[ca]], int(marginal[s])

                active, log = replay(policy, labels[p], 2048 * j, lookup)
                np.testing.assert_array_equal(active, expected[j, p, k])
                changes += np.count_nonzero(np.diff(active))
                rows.append(log.assign(j=j, profile=profile, policy=policy))
    combined = pd.concat(rows, ignore_index=True)
    old = pd.read_csv(results / "decisions.csv", usecols=combined.columns)
    pd.testing.assert_frame_equal(combined, old[combined.columns], check_exact=True, check_dtype=False)
    return dict(decisions=len(combined), activations=int(changes), frames=expected.size)
