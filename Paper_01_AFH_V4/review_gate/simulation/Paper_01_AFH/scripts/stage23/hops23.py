"""Vectorized Stage 23 hop and deadline-risk tables for the frozen 38-map bank.

Import with the repository's Paper_01_AFH/src on PYTHONPATH, or install the
paper's package in editable mode. Both functions check a deterministic subset
against the existing implementation before returning. Neither reads results.
"""

from numbers import Integral

import numpy as np

from afh.channel_selection import csa2_channels
from afh.optimization import BANK, MOD

# Include both sides of the wrap, the historical example and later counters.
_CHECK = (0, 1, 5, 55, 1000, 2048, 12345, 32767, 65520, 65534, 65535, 65536, 65537, 65591)
_COLS = np.asarray(_CHECK) % MOD
_SHAPE = (len(BANK), MOD, 4)


def hops(aa: int) -> np.ndarray:
    """Return uint8 channels indexed by [BANK row, 16-bit counter, subevent].

    aa is a 32-bit test input. Only the XOR of its halves enters CSA #2.
    All four planned opportunities are retained even after early confirmation.
    """
    if not isinstance(aa, Integral) or not 0 <= int(aa) < 2**32:
        raise ValueError("Expected a 32-bit unsigned access-address input")
    aa = int(aa)
    cid = (aa >> 16) ^ (aa & 0xFFFF)
    reverse = np.array([int(f"{v:08b}"[::-1], 2) for v in range(256)], dtype=np.int32)

    def advance(x):
        # Reverse bits within each byte. Widen arithmetic before applying the mask.
        permuted = (reverse[x >> 8] << 8) | reverse[x & 255]
        return (17 * permuted + cid) & 0xFFFF

    # The pseudo-random numbers are independent of the enabled channel set.
    state = np.arange(MOD, dtype=np.int32) ^ cid
    for _ in range(3):
        state = advance(state)
    event = state ^ cid
    unmapped = event % 37
    following = []
    for _ in range(3):
        state = advance(state)
        following.append(state ^ cid)

    planned = np.empty(_SHAPE, dtype=np.uint8)
    for row, enabled in enumerate(BANK):
        channels = np.asarray(enabled, dtype=np.uint8)
        size = len(enabled)
        positions = np.full(37, -1, dtype=np.int32)
        positions[channels] = np.arange(size, dtype=np.int32)
        index = positions[unmapped]
        index = np.where(index >= 0, index, (size * event) // MOD)
        planned[row, :, 0] = channels[index]
        step = max(1, min(3, size - 5), min(11, (size - 10) // 2))
        for s, prn in enumerate(following, start=1):
            jump = step + (prn * (size - 2 * step + 1)) // MOD
            index = (index + jump) % size
            planned[row, :, s] = channels[index]

        expected = [csa2_channels(aa, c, enabled, 4) for c in _CHECK]
        np.testing.assert_array_equal(planned[row, _COLS], expected, err_msg=f"CSA #2 row {row}")
    return planned


def risks(kernel, planned: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return independent and Markov miss probabilities as two [38, 65536] arrays.

    For a deadline miss, the payload must remain undelivered through all four
    attempts. Only that state needs propagation for B2-A and B5-R decisions.
    Use the full bidirectional model for duplicates, DATA counts and replay.
    """
    planned = np.asarray(planned)
    if planned.shape != _SHAPE or planned.dtype.kind not in "iu":
        raise ValueError(f"Expected integer planned hops of shape {_SHAPE}")
    if planned.min() < 0 or planned.max() > 36:
        raise ValueError("Invalid channel index")

    independent = np.ones(_SHAPE[:2], dtype=np.float64)
    markov = np.empty_like(independent)
    # Work one map at a time to bound temporary storage for the RF transitions.
    for row, plan in enumerate(planned):
        u_x = np.broadcast_to(kernel.prior_x, (MOD, len(kernel.prior_x)))
        for channel in plan.T:
            independent[row] *= kernel.qd[channel]
            u_x = np.einsum("...i,...ij->...j", u_x, kernel.forward[channel])
        markov[row] = u_x.sum(axis=-1)

    for model, values in (("independent", independent), ("Markov", markov)):
        if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
            raise ArithmeticError(f"Invalid {model} deadline probabilities")
        reference = kernel.score(planned[:, _COLS], model)[0][..., 0]
        np.testing.assert_array_equal(values[:, _COLS], reference, err_msg=f"{model} oracle")
    return independent, markov
