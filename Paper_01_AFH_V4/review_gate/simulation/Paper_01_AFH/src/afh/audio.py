"""Stage 22 replay primitives for Notebook 05.

Use an immutable packet matrix and the receiver's delivery flags. The only random
numbers here are the original conditional quadrature draws for rare erasures.
No function changes maps, radio paths or the observations used for listening.
"""

from __future__ import annotations

import ctypes as ct
import ctypes.util
from dataclasses import dataclass
from hashlib import sha256
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

RATE_HZ = 16_000
FRAME_US = 10_000
FRAME_SAMPLES = 160
FRAME_BYTES = 60
FRAMES = 208
DRAWS = 64
SEED = 20261220
# MSYS2 UCRT64 1.1.3-1. A matching build must reproduce the PCM exactly.
REFERENCE_SHA256 = "970f6d805e215cc17df962c64e21449af3da97e09cb4a14a5f943bbd0e9c0329"


class CodecUnavailable(RuntimeError):
    """No native library can be loaded. Never fall back to synthetic PLC."""


def _library(directory: Path | None) -> tuple[ct.CDLL, str | None]:
    """Load from an explicitly configured directory, or the OS loader on Linux."""
    if directory is None and os.environ.get("PAPER01_LC3_DIR"):
        directory = Path(os.environ["PAPER01_LC3_DIR"])
    if directory is not None:
        names = ("liblc3.so.1", "liblc3-1.dll", "liblc3.dll", "liblc3.so")
        path = next((directory / n for n in names if (directory / n).is_file()), None)
        if path is None:
            raise CodecUnavailable("No native library in PAPER01_LC3_DIR.")
        name = str(path.resolve())
        digest = sha256(path.read_bytes()).hexdigest()
    else:
        name = None if os.name == "nt" else ctypes.util.find_library("lc3")
        digest = None
        if not name:
            raise CodecUnavailable("Install native liblc3 and set PAPER01_LC3_DIR.")
    try:
        return ct.CDLL(name), digest
    except OSError as exc:
        raise CodecUnavailable("Cannot load liblc3. Check architecture and dependencies.") from exc


class NativeLC3:
    """Native 16 kHz mono PCM16 interface, fixed 10 ms frames at 48 kb/s.

    Each encode/decode call starts one independent excerpt. The C state lives
    through every frame in that excerpt, including consecutive erasures. Example
    with a signed 16-bit vector x: codec.decode(codec.encode(x), loss_mask).
    """

    def __init__(self, directory: Path | None = None) -> None:
        lib, self.sha256 = _library(directory)
        self._lib = lib
        integer, ptr = ct.c_int, ct.c_void_p
        for kind in ("encoder", "decoder"):
            size = getattr(lib, "lc3_" + kind + "_size")
            size.argtypes, size.restype = [integer, integer], integer
            setup = getattr(lib, "lc3_setup_" + kind)
            setup.argtypes, setup.restype = [integer, integer, integer, ptr], ptr
        for fn in (lib.lc3_delay_samples, lib.lc3_frame_samples, lib.lc3_frame_bytes):
            fn.argtypes, fn.restype = [integer, integer], integer
        lib.lc3_encode.argtypes = [ptr, integer, ptr, integer, integer, ptr]
        lib.lc3_decode.argtypes = [ptr, ptr, integer, integer, ptr, integer]
        lib.lc3_encode.restype = lib.lc3_decode.restype = integer
        self.delay = lib.lc3_delay_samples(FRAME_US, RATE_HZ)
        if (
            self.delay != 40
            or lib.lc3_frame_samples(FRAME_US, RATE_HZ) != FRAME_SAMPLES
            or lib.lc3_frame_bytes(FRAME_US, 48_000) != FRAME_BYTES
        ):
            raise RuntimeError("The loaded liblc3 has incompatible framing or delay.")

    def _state(self, kind: str):
        """Keep the backing memory alive alongside the opaque C handle."""
        size = getattr(self._lib, "lc3_" + kind + "_size")(FRAME_US, RATE_HZ)
        memory = ct.create_string_buffer(size)
        handle = getattr(self._lib, "lc3_setup_" + kind)(FRAME_US, RATE_HZ, 0, memory)
        if not handle:
            raise RuntimeError(f"Native LC3 {kind} initialization failed")
        return memory, handle

    def encode(self, x: np.ndarray) -> np.ndarray:
        """Encode complete 160-sample frames once, returning uint8 [frame, 60]."""
        x = np.ascontiguousarray(x)
        if x.dtype != np.int16 or x.ndim != 1 or not x.size or x.size % FRAME_SAMPLES:
            raise ValueError("Expected a mono PCM16 vector of complete frames")
        frames = x.reshape(-1, FRAME_SAMPLES)
        packets = np.empty((len(frames), FRAME_BYTES), np.uint8)
        memory, h = self._state("encoder")
        for i, samples in enumerate(frames):
            status = self._lib.lc3_encode(h, 0, samples.ctypes.data, 1, FRAME_BYTES, packets[i].ctypes.data)
            if status != 0:
                raise RuntimeError(f"LC3 encode failed at frame {i}")
        return packets

    def decode(self, packets: np.ndarray, erased: np.ndarray | None = None) -> np.ndarray:
        """Decode one packet per offered frame. True in erased sends a NULL pointer."""
        packets = np.ascontiguousarray(packets)
        if packets.dtype != np.uint8 or packets.ndim != 2 or packets.shape[1] != FRAME_BYTES:
            raise ValueError("Expected a uint8 [frame, 60] packet matrix")
        lost = np.zeros(len(packets), bool) if erased is None else np.asarray(erased)
        if lost.shape != (len(packets),) or lost.dtype != bool:
            raise ValueError("Need one boolean erasure flag per packet")
        samples = np.empty((len(packets), FRAME_SAMPLES), np.int16)
        memory, h = self._state("decoder")
        for i, packet in enumerate(packets):
            data = None if lost[i] else packet.ctypes.data
            status = self._lib.lc3_decode(h, data, FRAME_BYTES, 0, samples[i].ctypes.data, 1)
            if status != int(lost[i]):
                raise RuntimeError(f"Unexpected decode or concealment status at frame {i}")
        return samples.ravel()


def read_pcm(path: Path) -> np.ndarray:
    """Return the original mono PCM16 levels of a 2.08-second Stage 22 WAV."""
    rate, samples = wavfile.read(path)
    if rate != RATE_HZ or samples.dtype != np.int16 or samples.shape != (FRAMES * FRAME_SAMPLES,):
        raise ValueError("Invalid prepared or decoded WAV")
    return samples


def packet_matrix(folder: Path, expected_digest: str) -> np.ndarray:
    """Verify the excerpt digest, then each timestamp, row index and packet digest."""
    packets = np.load(folder / "packets.npy", allow_pickle=False)
    if packets.shape != (FRAMES, FRAME_BYTES) or packets.dtype != np.uint8:
        raise ValueError("Unexpected LC3 matrix")
    if sha256(packets.tobytes()).hexdigest() != expected_digest:
        raise ValueError("Encoded payload hash mismatch")
    rows = pd.read_csv(folder / "packets.csv")
    np.testing.assert_array_equal(rows.i, np.arange(FRAMES))
    np.testing.assert_array_equal(rows.t_us, FRAME_US * np.arange(FRAMES))
    if [sha256(row).hexdigest() for row in packets] != rows.sha256.tolist():
        raise ValueError("LC3 packet hash mismatch")
    return packets


def mask_from_flags(flags: np.ndarray) -> np.ndarray:
    """Return erasures by frame from the last axis of four Stage 21A subevent flags.

    Bit 1 encodes DATA received, bit 6 positive confirmation. A missed ACK or
    duplicate attempt cannot erase a frame with any timely DATA reception.
    """
    f = np.asarray(flags)
    if f.ndim < 2 or f.shape[-1] != 4 or f.dtype != np.uint8:
        raise ValueError("Expected uint8 flags ending in [frame, 4]")
    return ~np.any((f & 2) != 0, axis=-1)


def distortion(y: np.ndarray, clean: np.ndarray) -> float:
    """Compute D in §5.3, the ratio of error energy to reference energy.

    Use the entire equal-length decode for transport error. For codec-only
    error supply y[delay:] and source[:-delay]. Cast before subtraction.
    """
    a, b = np.asarray(y, dtype=np.float64), np.asarray(clean, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or not np.any(b):
        raise ValueError("Need equal-length vectors and a nonzero reference")
    return float(np.square(a - b).sum() / np.square(b).sum())


@dataclass(frozen=True)
class Weights:
    """Block probabilities. Singletons and adjacent pairs retain their start index."""

    zero: np.ndarray
    single: np.ndarray
    adjacent: np.ndarray
    multi: np.ndarray
    other: np.ndarray


def weighted_terms(risk: np.ndarray) -> Weights:
    """Compute exact event weights from conditional risks [block, frame], §5.6.

    Prefix/suffix products avoid division by 1−r. Nonnegative recursions retain
    precision for very rare multiple losses. For a two-frame check, try
    weighted_terms([[0.2, 0.3]]).multi, which returns [0.06].
    """
    r = np.asarray(risk, dtype=np.float64)
    if r.ndim != 2 or not r.size or not np.all((r >= 0) & (r <= 1)):
        raise ValueError("Need a nonempty [block, frame] probability matrix")
    n = len(r)
    survive = 1 - r
    ones = np.ones((n, 1))
    before = np.column_stack((ones, np.cumprod(survive[:, :-1], axis=1)))
    after = np.column_stack((np.cumprod(survive[:, :0:-1], axis=1)[:, ::-1], ones))
    single = before * r * after
    adjacent = before[:, :-1] * r[:, :-1] * r[:, 1:] * after[:, 1:]
    # Only a singleton on the previous frame can become an adjacent-only pair.
    # A loss after an older singleton or after such a pair enters 'other'.
    recent, old, pair, other, multi, one = np.zeros((6, n))
    for prefix, p in zip(before.T, r.T):
        multi += one * p
        one = one * (1 - p) + prefix * p
        other += (old + pair) * p
        pair = pair * (1 - p) + recent * p
        old = (old + recent) * (1 - p)
        recent = prefix * p
    return Weights(survive.prod(axis=1), single, adjacent, multi, other)


def sample_multi(risk: np.ndarray, j: int, profile: int) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct the 64 Stage 22 conditional block IDs and masks, §5.7.

    Use the same j (0–31) and profile (0–2) stream at each policy. Inputs
    have shape [block, frame]. Zero multi-loss mass gives empty arrays.
    """
    r = np.asarray(risk, dtype=np.float64)
    multi = weighted_terms(r).multi
    total = multi.sum()
    if total == 0:
        return np.empty(0, dtype=int), np.empty((0, r.shape[1]), bool)
    rng = np.random.default_rng(np.random.SeedSequence([SEED, j, profile, 22]))
    chosen = rng.choice(len(multi), DRAWS, p=multi / total)
    p = r[chosen]
    # Suffix probabilities of at least one and at least two erasures for
    # each selected block. The empty suffix has probability zero for both.
    n = r.shape[1]
    one, two = np.zeros((2, DRAWS, n + 1))
    for i in range(n - 1, -1, -1):
        one[:, i] = p[:, i] + (1 - p[:, i]) * one[:, i + 1]
        two[:, i] = p[:, i] * one[:, i + 1] + (1 - p[:, i]) * two[:, i + 1]
    needed = np.full(DRAWS, 2)
    masks = np.empty_like(p, dtype=bool)
    for i in range(n):
        # Once two losses have occurred, the remaining draws are unconditional.
        tail = np.where(needed == 2, two[:, i], np.where(needed == 1, one[:, i], 1.0))
        after_loss = np.where(needed == 2, one[:, i + 1], 1.0)
        masks[:, i] = rng.random(DRAWS) < p[:, i] * after_loss / tail
        needed = np.maximum(needed - masks[:, i], 0)
    if np.any(needed):
        raise ArithmeticError("Conditional sampling left its support")
    return chosen, masks


def residual_vectors(masks: np.ndarray, errors: np.ndarray, mass: float) -> np.ndarray:
    """Form the weighted residual vector over draws for one clip, §5.7.

    Exactly two adjacent losses already contribute analytically. Runs with
    three erasures still count here even if some erasures are adjacent.
    """
    masks = np.asarray(masks, dtype=bool)
    errors = np.asarray(errors, dtype=np.float64)
    if masks.ndim != 2 or errors.shape != (len(masks),) or (masks.sum(axis=1) < 2).any():
        raise ValueError("Need one error per conditional multi-loss mask")
    pair = (masks.sum(axis=1) == 2) & (masks[:, 1:] & masks[:, :-1]).any(axis=1)
    return np.where(pair, 0.0, mass * errors)
