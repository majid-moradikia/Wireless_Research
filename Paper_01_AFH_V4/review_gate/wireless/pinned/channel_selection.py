"""Bluetooth LE CSA #2 reference implementation for Paper 01.

Core Specification v6.2, Vol 6, Part B, section 4.5.8.3 and
Part C, section 3. Supports event and CIS/BIS subevent channel selection.
This is a hopping model, not an LL scheduler or radio implementation.
"""

from numbers import Integral
from collections.abc import Iterable

import numpy as np


def permute(x):
    """Reverse bits separately in each of the two bytes."""
    low = int(f"{x & 255:08b}"[::-1], 2)
    high = int(f"{(x >> 8) & 255:08b}"[::-1], 2)
    return (high << 8) | low


def mam(a, b):
    """Multiply, add and wrap to 16 bits."""
    return (17 * a + b) % 65536


def csa2_channels(
    access_address: int,
    event_counter: int,
    used_channels: Iterable[int],
    nse: int = 4,
    *,
    trace: list | None = None,
) -> list[int]:
    """Return the planned channel index for each subevent; 0-based channels.

    access_address: 32-bit CIS access address (not the associated ACL AA).
    event_counter: nonnegative CIS event counter; lower 16 bits are used.
    used_channels: iterable of enabled channel indices (2 to 37 channels).
    nse: number of subevents to model (1 to 31 for CIS).
    Optional trace records intermediate PRN and remapping state at each step.
    Actual packet transmissions may end before all planned subevents.
    """
    if not isinstance(access_address, Integral) or not 0 <= access_address < 2**32:
        raise ValueError("Access address must be a 32-bit unsigned integer")
    if not isinstance(event_counter, Integral) or event_counter < 0:
        raise ValueError("Event counter must be a nonnegative integer")
    if not isinstance(nse, Integral) or not 1 <= nse <= 31:
        raise ValueError("NSE must be an integer in [1, 31]")
    used = list(used_channels)
    if any(not isinstance(k, Integral) or not 0 <= k < 37 for k in used):
        raise ValueError("Channel indices must be integers in [0, 36]")
    if len(set(used)) != len(used) or not 2 <= len(used) <= 37:
        raise ValueError("Provide 2 to 37 distinct enabled channels")
    used = sorted(int(k) for k in used)
    N = len(used)
    aa = int(access_address)
    cid = (aa >> 16) ^ (aa & 0xFFFF)

    # First subevent: generate event pseudo-random numbers.
    state = (int(event_counter) & 0xFFFF) ^ cid
    for _ in range(3):
        state = mam(permute(state), cid)

    prn_e = state ^ cid
    unmapped = prn_e % 37
    # Event channel remapping.
    if unmapped in used:
        index = used.index(unmapped)
    else:
        index = (N * prn_e) // 65536
    channels = [used[index]]
    if trace is not None:
        trace.append(dict(s=0, state=state, prn=prn_e, index=index, channel=used[index]))

    # Remaining subevents: use recursively updated PRN and remapping index.
    d = max(1, min(3, N - 5), min(11, (N - 10) // 2))
    for s in range(1, nse):
        state = mam(permute(state), cid)
        prn_se = state ^ cid
        index = (index + d + (prn_se * (N - 2 * d + 1)) // 65536) % N
        channels.append(used[index])
        if trace is not None:
            trace.append(dict(s=s, state=state, prn=prn_se, index=index, channel=used[index]))

    return channels


def map_id(used: Iterable[int]) -> str:
    """Encode enabled channels with bit k for channel k and exactly 10 hex digits.

    For example, a fully enabled 37-channel map is m1fffffffff.
    """
    channels = tuple(used)
    if (
        not 2 <= len(channels) <= 37
        or len(set(channels)) != len(channels)
        or any(not isinstance(k, Integral) or not 0 <= k < 37 for k in channels)
    ):
        raise ValueError("Expected 2 to 37 distinct data channels")
    return f"m{sum(1 << int(k) for k in channels):010x}"


def decode_map(name: str) -> tuple[int, ...]:
    """Recover the sorted enabled tuple from a canonical mask ID and reject extra bits."""
    if not isinstance(name, str) or len(name) != 11 or not name.startswith("m"):
        raise ValueError("Expected a canonical map ID")
    bits = int(name[1:], 16)
    used = tuple(k for k in range(37) if bits & (1 << k))
    if map_id(used) != name:
        raise ValueError("Noncanonical bits")
    return used


def horizon(aa: int, start: int, used: Iterable[int], length: int, nse: int = 4) -> np.ndarray:
    """Plan ordered [event, opportunity] hops for a fixed map, wrapping every 65,536.

    All opportunities are retained even if an ACK later suppresses a transmission.
    This scalar implementation is intended for demonstrations and exact test oracles.
    """
    if not isinstance(length, Integral) or length < 1:
        raise ValueError("Expected positive horizon")
    used = tuple(used)
    return np.array([csa2_channels(aa, start + i, used, nse) for i in range(length)], dtype=np.uint8)
