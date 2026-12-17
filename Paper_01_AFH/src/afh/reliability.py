"""Notebook 02. Exact conditional event recursion, sampling and bridge integration.

The last result axis is U, R, C, DATA attempts, duplicate attempts, responses.
All costs are per offered payload. Attempt arrays include skipped opportunities.
The scalar tree is an independent short-event audit derived from the reference
kernel. Matrix products retain both the RF boundary and the payload state.
"""

from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
from .interference import transition
from .phy import Radio


def _probabilities(x, name):
    a = np.asarray(x, dtype=float)
    if not np.all(np.isfinite(a)) or np.any(a < 0) or np.any(a > 1):
        raise ValueError(f"{name} must be finite and in [0,1]")
    return a


@dataclass(frozen=True)
class Outcome:
    """Terminal U/R/C probabilities and three expected transmission counts."""

    delivery_miss: float
    received_not_confirmed: float
    confirmed: float
    expected_data_tx: float
    expected_duplicate_tx: float
    expected_response_tx: float

    @property
    def unconfirmed(self):
        return self.delivery_miss + self.received_not_confirmed

    def as_array(self):
        return np.array(
            [
                self.delivery_miss,
                self.received_not_confirmed,
                self.confirmed,
                self.expected_data_tx,
                self.expected_duplicate_tx,
                self.expected_response_tx,
            ]
        )


def enumerate_outcome(qd, qa, alpha=0.5):
    """Explicit probability tree of DATA/recognition/response outcomes.

    Exponential complexity; reference check for short NSE only. Separate
    branch logic checks the recursion without using its transition equations.
    """
    d = _probabilities(qd, "qd")
    a = _probabilities(qa, "qa")
    alpha = float(_probabilities(alpha, "alpha"))
    if d.ndim != 1 or a.shape != d.shape or not 1 <= d.size <= 6:
        raise ValueError("enumerator expects matched vectors for 1..6 subevents")
    # state, path weight, DATA tx, duplicate tx, response tx
    paths = [("U", 1.0, 0, 0, 0)]
    for fd, fa in zip(d, a):
        nxt = []
        for state, w, tx, dup, resp in paths:
            if state == "C":
                nxt.append((state, w, tx, dup, resp))
                continue
            for data_ok, wd in [(True, 1 - fd), (False, fd)]:
                if wd == 0:
                    continue
                delivered = state == "R" or data_ok
                state_after_data = "R" if delivered else "U"
                p_rec = 1.0 if data_ok else alpha
                common = (tx + 1, dup + int(state == "R"))
                if p_rec < 1:
                    nxt.append((state_after_data, w * wd * (1 - p_rec), *common, resp))
                if p_rec > 0:
                    for ack_ok, wa in [(True, 1 - fa), (False, fa)]:
                        if wa == 0:
                            continue
                        final = "C" if ack_ok and delivered else state_after_data
                        nxt.append((final, w * wd * p_rec * wa, *common, resp + 1))
        paths = nxt
    mass = [sum(p[1] for p in paths if p[0] == st) for st in ("U", "R", "C")]
    counts = [sum(p[1] * p[j] for p in paths) for j in (2, 3, 4)]
    return Outcome(*map(float, mass + counts))


def sampled(qd, qa, uniforms, alpha):
    """Realize an event or batch from preallocated DATA, ACK, recognition uniforms.

    PER inputs have subevents last. Uniforms prepend the three stream planes.
    Returns flag arrays and terminal delivery and confirmation booleans. A NAK
    can be received, yet never marks an undelivered payload as confirmed.
    """
    good = uniforms[0] >= qd
    recognized = uniforms[2] < alpha
    reverse_ok = uniforms[1] >= qa
    fields = {
        name: np.zeros_like(qd, dtype=bool)
        for name in (
            "DATA_sent",
            "DATA_received",
            "response_sent",
            "response_received",
            "duplicate_attempt",
            "first_delivery",
            "positive_confirmation",
        )
    }
    has = np.zeros(qd.shape[:-1], bool)
    done = np.zeros_like(has)
    for i in range(qd.shape[-1]):
        sent = ~done
        valid = sent & good[..., i]
        dup = has & sent
        new = valid & ~has
        responds = sent & (valid | recognized[..., i])
        received = responds & reverse_ok[..., i]
        has |= new
        positive = received & has
        done |= positive
        for name, x in zip(fields, (sent, valid, responds, received, dup, new, positive), strict=True):
            fields[name][..., i] = x
    assert not np.any(done & ~has)
    assert (fields["first_delivery"].sum(-1) == has).all()
    assert (fields["positive_confirmation"].sum(-1) == done).all()
    return fields, has, done


TOL = 1e-12


def _check_close(actual, expected):
    err = float(np.max(np.abs(np.asarray(actual) - expected)))
    if not np.isfinite(err) or err > TOL:
        raise ArithmeticError(f"Kernel validation error {err} exceeds {TOL}")
    return err


def _check_state(state):
    if np.any(state < -TOL):
        raise ArithmeticError("Negative state mass")
    return _check_close(state.sum(axis=-1), 1)


def conditional(qd, qa, alpha):
    """Propagate expectations on full RF paths with subevents on the last axis.

    qd and qa hold potential forward and response error probabilities. alpha
    is recognition probability after a corrupt block. Returns six terminal
    metrics and the per-subevent probability of entering in U or R.
    """
    d, a, alpha = (np.asarray(x, float) for x in (qd, qa, alpha))
    if d.shape != a.shape or d.ndim == 0 or d.shape[-1] < 1:
        raise ValueError("Expected equal non-empty DATA and response paths")
    if any(not np.all((0 <= x) & (x <= 1)) for x in (d, a, alpha)):
        raise ValueError("Invalid probability")
    u = np.ones(d.shape[:-1])
    r, c, tx, dup, responses = (np.zeros_like(u) for _ in range(5))
    active = np.empty_like(d)
    for i in range(d.shape[-1]):
        fd, fa = d[..., i], a[..., i]
        g = (1 - fd) + alpha * fd
        active[..., i] = u + r
        tx += u + r
        dup += r
        responses += (u + r) * g
        new = u * (1 - fd)
        confirmed_old = r * g * (1 - fa)
        u, r, c = u * fd, (r - confirmed_old) + new * fa, c + new * (1 - fa) + confirmed_old
        _check_state(np.stack((u, r, c), axis=-1))
    _check_close(u, np.prod(d, axis=-1))
    return np.stack((u, r, c, tx, dup, responses), axis=-1), active


@dataclass
class Kernel:
    """A[k,z,a,z',b] integrates the joint transition, including RF endpoint weight."""

    prior: np.ndarray
    A: np.ndarray
    response: np.ndarray  # E[g | k,z]
    prior_x: np.ndarray
    forward: np.ndarray  # P(x' | x) E[qD | k,x,x']
    qa: np.ndarray
    checks: list

    def __post_init__(self):
        _check_state(self.prior)
        _check_state(self.A.reshape(*self.A.shape[:3], -1))
        self.B = np.einsum("z,kzajb->kab", self.prior, self.A)
        _check_state(self.B)
        self.qd = np.einsum("i,kij->k", self.prior_x, self.forward)
        _check_close(self.B[:, 0, 0], self.qd)

    def score(self, hops, model):
        """Score integer hops [...,NSE] using "Markov" or "independent".

        Return outcomes [...,6] and pre-attempt P(U or R) [...,NSE]. The
        independent comparator averages the joint transition at each attempt.
        """
        k = np.asarray(hops)
        if k.ndim < 1 or not np.issubdtype(k.dtype, np.integer) or np.any((k < 0) | (k >= len(self.qd))):
            raise ValueError("Invalid ordered channel sequence")
        if model == "Markov":
            prior, matrix, response = self.prior, self.A, self.response
            prior_x, forward = self.prior_x, self.forward
        elif model == "independent":
            prior = prior_x = np.ones(1)
            matrix = self.B
            response = (self.response @ self.prior)[:, None]
            forward = self.qd[:, None, None]
        else:
            raise ValueError(f"Unsupported scorer {model!r}")
        # Flatten (RF boundary, payload) together. No RF reset between Markov steps.
        matrix = matrix.reshape(len(self.qd), len(prior) * 3, len(prior) * 3)
        state = np.zeros(k.shape[:-1] + (len(prior) * 3,))
        state[..., ::3] = prior
        u_x = np.broadcast_to(prior_x, k.shape[:-1] + (len(prior_x),))
        tx, dup, responses = (np.zeros(k.shape[:-1]) for _ in range(3))
        active = np.empty(k.shape)
        for i in range(k.shape[-1]):
            channel = k[..., i]
            r = state[..., 1::3]
            entering = state[..., ::3] + r
            active[..., i] = entering.sum(-1)
            tx += active[..., i]
            dup += r.sum(-1)
            responses += (entering * response[channel]).sum(-1)
            state = np.einsum("...i,...ij->...j", state, matrix[channel])
            _check_state(state)
            # Local radio only affects the reverse link. Also propagate U with it
            # summed out analytically, avoiding artificial roundoff ties in risk.
            u_x = np.einsum("...i,...ij->...j", u_x, forward[channel])
            _check_close(state[..., ::3].sum(-1), u_x.sum(-1))
        out = (u_x.sum(-1), state[..., 1::3].sum(-1), state[..., 2::3].sum(-1), tx, dup, responses)
        return np.stack(out, axis=-1), active


def _source(cfg, scenario, name):
    spec = cfg["traffic"][name]
    pi = spec["busy_fraction"] if scenario[name + "_enabled"] else 0.0
    delta = cfg["ble"]["subevent_spacing_us"]
    p = np.array([1 - pi, pi])
    support = np.flatnonzero(p > 0)
    law = transition(pi, spec["correlation_time_us"], delta)
    return support, p[support], law[np.ix_(support, support)]


def _block(d, a, alpha):
    """Average the *joint* transition over paired paths, never marginal PER products."""
    g = (1 - d) + alpha * d
    t = np.zeros((*d.shape, 3, 3))
    t[..., 0, 0] = d
    t[..., 0, 1] = (1 - d) * a
    t[..., 0, 2] = (1 - d) * (1 - a)
    t[..., 1, 2] = g * (1 - a)
    t[..., 1, 1] = 1 - t[..., 1, 2]
    t[..., 2, 2] = 1
    _check_state(t)
    return t, g


def _tree_check(d, a, alpha, mean_t, mean_g):
    """Audit one high-variation channel per endpoint over every conditional sample."""
    k = int(np.argmax(d.var(-1) + a.var(-1)))
    u, r = np.zeros(6), np.zeros(6)
    for fd, fa in zip(d[k], a[k]):
        u += enumerate_outcome([fd], [fa], alpha).as_array()
        # A valid DATA followed by a lost response places the receiver in R.
        r += enumerate_outcome([0, fd], [1, fa], alpha).as_array()
    u, r = u / d.shape[1], r / d.shape[1]
    error = max(
        _check_close(mean_t[k, 0], u[:3]),
        _check_close(mean_t[k, 1], r[:3]),
        _check_close(mean_g[k], u[5]),
        _check_close(mean_g[k], r[5] - 1),
    )
    return k, error


def _max_se(x):
    """Largest within-endpoint Monte Carlo standard error across channels/entries."""
    return float(x.std(axis=1, ddof=1).max() / np.sqrt(x.shape[1])) if x.shape[1] > 1 else 0.0


def _build(cfg, radio, scenario, bridges):
    """Pair independent X and Y bridges by index, weighted by exact endpoint laws."""
    xs, px, tx = _source(cfg, scenario, "external")
    ys, py, ty = _source(cfg, scenario, "collocated")
    prior = np.kron(px, py)
    law = np.kron(tx, ty)
    _check_state(law)
    _check_close(prior @ law, prior)
    states = list(product(xs, ys))
    channels, nz = cfg["ble"]["channel_count"], len(states)
    alpha = cfg["ble"]["response_recognition_alpha_given_invalid_data"]
    count = cfg["kernel_calibration"]["paths_per_enabled_source_per_positive_boundary_state_pair"]
    n = count if nz > 1 else 1
    A = np.zeros((channels, nz, 3, nz, 3))
    response = np.zeros((channels, nz))
    forward = np.zeros((channels, len(xs), len(xs)))
    qa = np.zeros(channels)
    checks = []
    for i, j in zip(*np.nonzero(law)):
        x, y = states[i]
        xx, yy = states[j]
        ext = bridges["external"][x, xx] if len(xs) > 1 else np.full((n, 2), x)
        loc = bridges["collocated"][y, yy] if len(ys) > 1 else np.full((n, 2), y)
        if ext.shape != (n, 2) or loc.shape != (n, 2):
            raise ValueError("Missing conditional bridge paths")
        _, _, d, a = radio.eval(np.arange(channels)[:, None], ext[:, 0], ext[:, 1], loc[:, 1])
        t, g = _block(d, a, alpha)
        mean_t, mean_g = t.mean(1), g.mean(1)
        weight = law[i, j]
        A[:, i, :, j, :] = weight * mean_t
        response[:, i] += weight * mean_g
        qa += prior[i] * weight * a.mean(1)
        # DATA depends on X alone, so each Y pair must yield the same mean qD.
        ix, jx = i // len(ys), j // len(ys)
        f = tx[ix, jx] * d.mean(1)
        if y == yy == ys[0]:
            forward[:, ix, jx] = f
        _check_close(forward[:, ix, jx], f)
        err = max(_check_state(mean_t), _check_close(A[:, i, :, j, :].sum(-1), weight))
        k, scalar_err = _tree_check(d, a, alpha, mean_t, mean_g)
        checks.append(
            dict(
                scenario=scenario["id"],
                start_state=f"X{x}Y{y}",
                end_state=f"X{xx}Y{yy}",
                exact_transition_prob=weight,
                calibration_paths=n,
                state_mass_error=err,
                scalar_reference_error=scalar_err,
                scalar_check_channel=k,
                max_qD_se=_max_se(d),
                max_qA_se=_max_se(a),
                max_transition_se=_max_se(t),
                max_recognition_se=_max_se(g),
            )
        )
    kernel = Kernel(prior, A, response, px, forward, qa, checks)
    _check_close(response @ prior, 1 - kernel.qd + alpha * kernel.qd)
    return kernel


def build_kernel(cfg: dict, radio: Radio, path: Path, scenario: str = "combined") -> Kernel:
    """Build the Stage 20 forecast from saved conditional overlap paths.

    Example: build_kernel(cfg, radio, fixtures / "bridges_primary.npz").
    The four start/end pairs for each enabled source have columns DATA, ACK.
    Calibration uses the known stationary law, never the held replay histories.
    """
    selection = next((s for s in cfg["physical_scenarios"] if s["id"] == scenario), None)
    if selection is None:
        raise ValueError("Unknown scenario")
    with np.load(path, allow_pickle=False) as data:
        samples = {
            source: {(i, j): data[f"{source}_{i}{j}"] for i, j in product(range(2), repeat=2)}
            for source in ("external", "collocated")
        }
    return _build(cfg, radio, selection, samples)
