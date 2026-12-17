"""Numerical gates for notebooks 01–02 against the fixed Paper 01 campaign."""

import numpy as np
import pytest

from afh.channel_selection import csa2_channels, decode_map, horizon, map_id
from afh.context import start
from afh.interference import (
    STREAMS,
    bridges,
    intervals,
    occupancy,
    overlap_planes,
    session_rng,
    transition,
    windows,
)
from afh.phy import Radio, FS, dbm_to_w, filter_coupling, receive_filter
from afh.reliability import build_kernel, conditional, enumerate_outcome, sampled

AA = 0x8E89BED6


@pytest.fixture(scope="module")
def inputs():
    ctx = start("reference")
    cfg = ctx.config("pilot")
    f = ctx.root / "data/fixtures"
    return ctx, cfg, f, Radio(cfg, f)


@pytest.mark.parametrize(
    ("used", "start_counter", "expected"),
    [
        (range(37), 0, [[25, 1, 16, 36], [20, 36, 12, 34], [6, 18, 32, 21], [21, 4, 22, 8]]),
        ([9, 10, 21, 22, 23, 33, 34, 35, 36], 6, [[23, 35, 21, 36], [9, 22, 36, 33], [34, 9, 33, 10]]),
        ([1, 2, 8], 11, [[1, 2, 1, 8], [2, 1, 8, 2], [2, 8, 2, 1]]),
    ],
)
def test_official_csa2(used, start_counter, expected):
    """Core v6.2 Vol 6 Part C, 40 outputs across three remapping tables."""
    assert decode_map(map_id(used)) == tuple(used)
    np.testing.assert_array_equal(horizon(AA, start_counter, used, len(expected)), expected)
    assert csa2_channels(AA, start_counter + 65536, reversed(used)) == expected[0]


def test_wrap_and_masks():
    hops = horizon(AA, 65520, range(37), 50)
    np.testing.assert_array_equal(hops[16:], horizon(AA, 0, range(37), 34))
    assert map_id(range(37)) == "m1fffffffff"
    assert map_id([8, 1, 2]) == "m0000000106"
    for bad in ([0], [1, 1], [0, 37], [1, -1]):
        with pytest.raises(ValueError):
            map_id(bad)
        with pytest.raises(ValueError):
            csa2_channels(AA, 0, bad)


def test_rf_and_tables(inputs):
    ctx, cfg, _, radio = inputs
    assert np.isclose(FS * np.square(receive_filter()).sum(), 1e6, rtol=1e-10)
    np.testing.assert_allclose(filter_coupling([2437.0], 2437.0), [0.05], rtol=1e-8)
    assert np.isclose(dbm_to_w(-90.0), 1e-12, atol=0)
    for title, table, col in (
        ("DATA", radio.data_table, "per_jeffreys"),
        ("ACK", radio.ack_table, "per_jeffreys_monotone"),
    ):
        ref = table[col].to_numpy()
        np.testing.assert_allclose(ref, (table.packet_errors + 0.5) / 8001, atol=1e-15, rtol=0)
        x = np.r_[-100.0, table.sinr_db, 100.0]
        np.testing.assert_allclose(radio.lookup(x, title), np.r_[ref[0], ref, ref[-1]], rtol=0, atol=1e-12)
        assert np.all(np.diff(radio.lookup(np.linspace(-100, 100, 4201), title)) <= 1e-14)
    # Compare every scenario and RF gate, including the weak two-path channels.
    ref = ctx.table("20_channel_link").query("activity_state != 'stationary_marginal'")
    sd, sa, d, a = radio.eval(ref.channel, ref.external_on, ref.external_on, ref.local_on)
    expected = ref[["sinr_data_db", "sinr_ack_db", "per_data", "per_ack"]]
    np.testing.assert_allclose(np.column_stack((sd, sa, d, a)), expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(d, radio.eval(ref.channel, ref.external_on, 1.0, 0.0)[2])


def test_windows_ctmc_and_bridges(inputs):
    _, cfg, f, _ = inputs
    b = cfg["ble"]
    d, a = windows(b, 2)
    assert d[0, -1] + 560 == 3560 and a[0, -1] + 80 == 3790
    with pytest.raises(ValueError):
        windows(dict(b, transport_deadline_us=3789), 1)
    # Touching endpoints do not overlap half-open receiver windows.
    np.testing.assert_allclose(occupancy([[560, 710], [750, 790]], [0.0, 710.0], 560), [0, 40 / 560])
    p = transition(0.1, 2000, 1000)
    np.testing.assert_allclose(transition(0.1, 2000, 710) @ transition(0.1, 2000, 290), p)
    np.testing.assert_allclose([0.9, 0.1] @ p, [0.9, 0.1])
    with np.load(f / "bridges_primary.npz") as locked:
        for source in ("external", "collocated"):
            sample, _ = bridges(cfg, source, cfg["kernel_calibration"]["seed_" + source])
            for (i, j), values in sample.items():
                np.testing.assert_array_equal(locked[f"{source}_{i}{j}"], values)


def test_stage21a_paired_replay(inputs):
    """The first 50 B0 events include a lost response and a duplicate DATA."""
    _, cfg, f, radio = inputs
    b = cfg["ble"]
    with np.load(f / "demo_21a_j0.npz") as d:
        rng = [session_rng(0, k) for k in STREAMS]
        assert len({r.bit_generator.state["state"]["inc"] for r in rng}) == 5
        paths = []
        for source, r in zip(STREAMS[:2], rng[:2], strict=True):
            spec = cfg["traffic"][source]
            on = intervals(r, spec["busy_fraction"], spec["correlation_time_us"], 60e6)
            np.testing.assert_array_equal(on[on[:, 0] < 500000], d[source + "_on_us"])
            paths.append(on)
        draws = np.stack([r.random((50, 4)) for r in rng[2:]])
        np.testing.assert_array_equal(draws, d["uniform"])
        gates = np.full(50, 3)
        planes = overlap_planes(b, *paths, gates)
        np.testing.assert_array_equal(planes, d["overlap"])
        gates[1:3] = 0
        gated = overlap_planes(b, *paths, gates)
        assert not gated[:, 1:3].any()
        np.testing.assert_array_equal(gated[:, 3:], planes[:, 3:])
        k = horizon(AA, 0, range(37), 50)
        np.testing.assert_array_equal(k, d["hops"])
        _, _, qd, qa = radio.eval(k, *planes)
        outcome, _ = conditional(qd, qa, 0.5)
        np.testing.assert_allclose(
            outcome[:, [0, 3, 4, 5]],
            np.column_stack([d[x] for x in ("risk", "data", "dup", "response")]),
            atol=1e-14,
            rtol=0,
        )
        flags, ok, done = sampled(qd, qa, draws, 0.5)
        bits = sum(x.astype("uint8") << i for i, x in enumerate(flags.values()))
        np.testing.assert_array_equal(bits, d["subevent_flags"])
        np.testing.assert_array_equal(ok, d["delivered"])
        np.testing.assert_array_equal(done, d["confirmed"])


def test_payload_tree_and_ack():
    for d, a in [
        ([0, 1, 0, 0], [1, 0, 0, 0]),
        ([1] * 4, [0] * 4),
        ([0.2, 0.5, 0.9, 0.1], [0.6, 0.4, 0.3, 0.8]),
    ]:
        for alpha in [0, 0.5, 1]:
            out, entered = conditional(d, a, alpha)
            np.testing.assert_allclose(out, enumerate_outcome(d, a, alpha).as_array(), rtol=0, atol=1e-12)
            np.testing.assert_allclose([out[:3].sum(), out[0], out[3]], [1, np.prod(d), entered.sum()])
    out, _ = conditional([0] * 4, [1] * 4, 0.5)
    np.testing.assert_array_equal(out, [0, 1, 0, 4, 3, 4])
    out, _ = conditional([1] * 4, [0] * 4, 1)
    np.testing.assert_array_equal(out, [1, 0, 0, 4, 0, 4])


def test_model_and_saved_h50(inputs):
    ctx, cfg, f, radio = inputs
    kernel = build_kernel(cfg, radio, f / "bridges_primary.npz", "external_only")
    marginal = (
        ctx.table("20_channel_link")
        .query("scenario == 'external_only' and activity_state == 'stationary_marginal'")
        .sort_values("channel")
    )
    np.testing.assert_allclose(kernel.qd, marginal.per_data, atol=1e-13, rtol=0)
    np.testing.assert_allclose(kernel.qa, marginal.per_ack, atol=1e-13, rtol=0)
    for t in ctx.table("20B_example_windows").itertuples():
        seq = horizon(AA, t.c0, decode_map(t.map_id), 50)
        markov, _ = kernel.score(seq, "Markov")
        independent, _ = kernel.score(seq, "independent")
        np.testing.assert_allclose(markov.mean(0)[[0, 4]], [t.Markov_risk, t.Markov_dup], atol=1e-13, rtol=0)
        np.testing.assert_allclose(independent[:, 0], kernel.qd[seq].prod(axis=1), atol=1e-14, rtol=0)
        assert np.max(np.abs(markov[:, 0] - independent[:, 0])) > 1e-10
