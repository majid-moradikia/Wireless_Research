"""Post-selection deadline-risk evaluator for the gamma-ON stress.

This module uses no calibration or held paths. Only the external source affects
forward delivery. The OFF, ON1, ON2 chain has an exponential idle time followed
by two exponential stages in series, giving the gamma(shape=2) busy duration.
The forecast models used to select schedules are unchanged.
"""

from math import comb, exp

import numpy as np
from scipy.linalg import expm
from scipy.special import roots_legendre

# Rates in inverse microseconds. ON has mean 2/STEP and OFF has mean 1/UP.
UP, STEP = .1 / 2000, 2 * .9 / 2000
Q = np.array([[-UP, UP, 0], [0, -STEP, STEP], [STEP, 0, -STEP]])
PRIOR = np.array([.9, .05, .05])


def _nodes(radio, order):
    """Gauss–Legendre nodes on intervals bounded by all DATA PER slope changes."""
    coupled = radio.ext_e > 0
    db = radio.data_table.sinr_db.to_numpy()
    # Invert DATA SINR for the ON fraction at each interpolation knot.
    fractions = ((radio.data[coupled, None] * 10 ** (-db / 10) - radio.ne)
                 / radio.ext_e[coupled, None])
    edges = np.unique(np.r_[0., fractions[(fractions > 0) & (fractions < 1)], 1.])
    u, weights = roots_legendre(order)
    half = np.diff(edges)[:, None] / 2
    return (edges[:-1, None] + half * (1 + u)).ravel(), (half * weights).ravel()


def _occupancy_measure(radio, order=16, max_jumps=16):
    """Return DATA ON fractions and [node,start,end] joint transition weights.

    Given n uniformization epochs in 560 us, the n+1 spacings divided by 560
    have a Dirichlet law with unit parameters. If m spacings are ON, the ON
    fraction is beta(m,n+1-m), or an atom at 0 or 1 when all states agree
    in activity. The endpoint retained here includes the following 440 us.
    """
    x, weights = _nodes(radio, order)
    measure = np.zeros((len(x) + 2, 3, 3))
    embedded = np.eye(3) + Q / STEP
    mean = STEP * 560  # 0.504. P(N > 16) < 1.53e-20.
    poisson = exp(-mean)

    # chain[m,i,j] is the conditional probability given i and the epoch
    # count of ending in j after m ON spacings, including the first spacing.
    chain = np.zeros((max_jumps + 2, 3, 3))
    chain[0, 0, 0] = chain[1, 1, 1] = chain[1, 2, 2] = 1.
    for n in range(max_jumps + 1):
        measure[0] += poisson * chain[0]
        measure[-1] += poisson * chain[n + 1]
        for m in range(1, n + 1):
            beta = n * comb(n - 1, m - 1) * x ** (m - 1) * (1 - x) ** (n - m)
            measure[1:-1] += (poisson * weights * beta)[:, None, None] * chain[m]
        next_state = chain @ embedded
        chain[:, :, 0] = next_state[:, :, 0]
        chain[1:, :, 1:] = next_state[:-1, :, 1:]
        poisson *= mean / (n + 1)

    return np.r_[0., x, 1.], measure @ expm(Q * 440)


def gamma_forward(ble, radio, *, order=16, max_jumps=16):
    """Return stationary prior [3] and failure-weighted transitions [37,3,3].

    Entry k,i,j is E[PER_DATA(k,X) 1{Z(1000)=j} | Z(0)=i], where X is
    the fraction of [0,560) spent ON. Multiply the selected hop matrices
    in order, starting from the prior, then sum the final mass. This gives
    a deadline miss probability only. No ACK costs or policy scores are built.
    """
    if (ble["data_duration_us"], ble["subevent_spacing_us"], ble["channel_count"]) != (560, 1000, 37):
        raise ValueError("The gamma evaluator requires 560 us DATA, 1000 us spacing and 37 channels")
    x, measure = _occupancy_measure(radio, order, max_jumps)
    transition = expm(Q * 1000)
    np.testing.assert_allclose(measure.sum(axis=0), transition, rtol=0, atol=1e-13)
    qd = radio.eval(np.arange(37)[:, None], x, 0., 0.)[2]
    forward = (qd @ measure.reshape(len(x), 9)).reshape(37, 3, 3)
    if not np.all((forward >= 0) & (forward <= transition + 1e-13)):
        raise ArithmeticError("Invalid gamma failure-weighted transitions")
    return PRIOR.copy(), forward
