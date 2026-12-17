"""Stage 22 acceptance gates, independent of run directory or notebook state."""

from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from afh import audio

ROOT = Path(__file__).resolve().parents[1]
AUDIO = ROOT / "results/reference/audio"
FIXTURES = ROOT / "data/fixtures"


def table(name):
    """Preserve archived precision for equality and uncertainty checks."""
    return pd.read_csv(
        ROOT / f"results/reference/tables/22_{name}.csv", keep_default_na=False, float_precision="round_trip"
    )


@pytest.fixture(scope="module")
def codec():
    """Only native parity checks depend on a system codec."""
    try:
        return audio.NativeLC3()
    except audio.CodecUnavailable as exc:
        pytest.skip(str(exc))


def test_unavailable_and_deduplication(tmp_path):
    with pytest.raises(audio.CodecUnavailable):
        audio.NativeLC3(tmp_path)
    # DATA received but ACK absent, then a duplicate. Second event never delivered.
    flags = np.array([[7, 17, 17, 17], [1, 1, 1, 1]], dtype=np.uint8)
    np.testing.assert_array_equal(audio.mask_from_flags(flags), [False, True])
    with pytest.raises(ValueError):
        audio.mask_from_flags(flags[:, :3])


def test_energy_arithmetic_and_boundaries():
    # Force an overflowing int16 difference in any incorrect implementation.
    a = np.array([-32768, 32767], np.int16)
    assert audio.distortion(a, a[::-1]) == 2 * 65535**2 / (32768**2 + 32767**2)
    assert audio.distortion(a, a) == 0
    with pytest.raises(ValueError):
        audio.distortion(a, np.zeros_like(a))
    np.testing.assert_array_equal(
        audio.residual_vectors([[1, 1, 0], [1, 0, 1], [1, 1, 1]], [2, 4, 8], 0.25),
        [0, 1, 2],
    )


def test_pcm_and_832_packet_identities():
    meta = table("codec")
    assert len(meta) == 4
    for row in meta.itertuples():
        folder = AUDIO / row.clip
        source = ROOT / "data/audio" / (row.clip + ".wav")
        assert sha256(source.read_bytes()).hexdigest() == row.source_sha256
        assert audio.packet_matrix(folder, row.encoded_sha256).shape == (208, 60)
        pcm, clean = audio.read_pcm(source), audio.read_pcm(folder / "clean.wav")
        assert row.delay == row.measured_lag == 40
        assert sha256(clean.astype("<i2").tobytes()).hexdigest() == row.clean_pcm_sha256
        assert row.clean_pcm_sha256 == row.repeat_pcm_sha256
        assert audio.distortion(clean[40:], pcm[:-40]) == row.codec_D


def test_reference_reception_masks():
    examples = table("examples")
    assert len(examples) == 16
    with np.load(FIXTURES / "audio_events.npz") as raw:
        for row in examples.itertuples():
            tag = "post" if row.kind == "posthoc" else "pre"
            m = raw["policies"].tolist().index(row.policy)
            mask = audio.mask_from_flags(raw[tag + "_subevent_flags"][m])
            np.testing.assert_array_equal(mask, ~raw[tag + "_delivered"][m])
            assert sha256(np.packbits(mask)).hexdigest() == row.mask_sha256
            recovered = audio.read_pcm(AUDIO / row.wav)
            clean = audio.read_pcm(AUDIO / row.clip / "clean.wav")
            assert audio.distortion(recovered, clean) == row.D
            if not mask.any():
                np.testing.assert_array_equal(recovered, clean)


def test_native_codec_and_plc(codec):
    # Frozen Windows build enforces exact agreement. Other builds may differ
    # by one clean PCM count and ~3.01e-7 D in the cross-platform audit.
    reference = codec.sha256 == audio.REFERENCE_SHA256
    for row in table("codec").itertuples():
        folder = AUDIO / row.clip
        packets = audio.packet_matrix(folder, row.encoded_sha256)
        x = audio.read_pcm(ROOT / "data/audio" / (row.clip + ".wav"))
        np.testing.assert_array_equal(codec.encode(x), packets)
        clean = codec.decode(packets)
        np.testing.assert_array_equal(clean, codec.decode(packets))
        archived = audio.read_pcm(folder / "clean.wav")
        assert np.max(np.abs(clean.astype(int) - archived)) <= (0 if reference else 1)
        expected = pd.read_csv(folder / "errors.csv", float_precision="round_trip")
        for lost in ([55], [55, 56], [55, 56, 57]):
            mask = np.isin(np.arange(208), lost)
            y = codec.decode(packets, mask)
            np.testing.assert_array_equal(y[: 55 * 160], clean[: 55 * 160])
            if len(lost) == 2:
                target = expected.D_two_adjacent.iloc[55]
            else:
                kind = "single" if len(lost) == 1 else "burst"
                fixture = audio.read_pcm(folder / f"controlled_{kind}.wav")
                target = audio.distortion(fixture, archived)
                if reference:
                    np.testing.assert_array_equal(y, fixture)
            assert abs(audio.distortion(y, clean) - target) <= (0 if reference else 3.1e-7)


@pytest.mark.parametrize(
    "risk",
    [
        [[0.8, 0, 0.4, 0.9], [0, 1, 1, 0]],
        [[1e-12, 1e-12, 1e-12]],
        [[0.0, 1.0]],
        [[1.0]],
    ],
)
def test_positive_weights_against_enumeration(risk):
    r = np.asarray(risk)
    weights = audio.weighted_terms(r)
    observed = (weights.zero, weights.single, weights.adjacent, weights.multi, weights.other)
    zero, single, pair, multi, other = expected = [np.zeros_like(x) for x in observed]
    for m in product((False, True), repeat=r.shape[1]):
        p = np.where(m, r, 1 - r).prod(axis=1)
        pos = np.flatnonzero(m)
        if not len(pos):
            zero += p
        elif len(pos) == 1:
            single[:, pos[0]] += p
        else:
            multi += p
            if len(pos) == 2 and pos[1] == pos[0] + 1:
                pair[:, pos[0]] += p
            else:
                other += p
    for got, want in zip(observed, expected):
        np.testing.assert_allclose(got, want, rtol=1e-13, atol=0)
    b, masks = audio.sample_multi(r, j=0, profile=0)
    assert len(b) == len(masks) == (64 if multi.sum() else 0)
    assert np.all(masks.sum(axis=1) >= 2)


def test_conditional_draw_reproduction():
    with np.load(FIXTURES / "audio_events.npz") as f:
        r = f["s0_j1_b5r"]
    w = audio.weighted_terms(r)
    b, masks = audio.sample_multi(r, j=1, profile=0)
    with np.load(FIXTURES / "audio_draws.npz") as f:
        ix = (1, 0, 3)
        np.testing.assert_array_equal(b, f["b"][ix])
        np.testing.assert_array_equal(masks, f["mask"][ix])
        for c, clip in enumerate(f["clips"]):
            vectors = audio.residual_vectors(masks, f["D"][ix][:, c], w.multi.mean())
            np.testing.assert_array_equal(vectors, f["weighted"][ix][:, c])
            t = table("audio_sessions")
            row = t[(t["clip"] == clip) & (t.profile == "S0") & (t.policy == "B5-R") & (t.j == 1)].iloc[0]
            d = pd.read_csv(AUDIO / clip / "errors.csv", float_precision="round_trip")
            exact = [w.single.mean(0) @ d.D_single, w.adjacent.mean(0) @ d.D_two_adjacent[:-1]]
            np.testing.assert_allclose(exact, [row.single, row.adjacent], rtol=2e-14)
            np.testing.assert_allclose(
                [vectors.mean(), vectors.std(ddof=1) / 8], [row.residual, row.mc_se], rtol=2e-13
            )


def test_aggregate_draw_support_and_counts():
    with np.load(FIXTURES / "audio_draws.npz") as d:
        masks = d["mask"]
        assert masks.shape == (32, 3, 4, 64, 208)
        assert (masks.sum(-1) >= 2).all()
        pair = (masks.sum(-1) == 2) & (masks[..., 1:] & masks[..., :-1]).any(-1)
        np.testing.assert_array_equal(d["exact_adjacent"], pair)
        assert pair.sum() == 340 and (d["weighted"][pair] == 0).all()
    t = table("radio_counts")
    assert t.n.sum() == 2_236_416 and t.blocks.sum() == 10_752
    assert t.actual_received_unconfirmed.sum() == 749 and t.multi_blocks.sum() == 0
    assert t.groupby("policy").miss_count.sum().to_dict() == {
        "B0": 32,
        "B1-A": 14,
        "B2-A": 12,
        "B5-R": 5,
    }
