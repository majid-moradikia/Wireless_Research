"""Regression tests for the additive radio-only study. No LC3 or archives required."""
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd
import pytest

from afh.context import project_root
from afh.interference import transition
from afh.optimization import BANK
from afh.channel_selection import csa2_channels

SOURCE = Path(__file__).resolve().parents[1] / "scripts" / "stage23"
sys.path.insert(0, str(SOURCE))
import run23 as st  # noqa: E402
from check23 import verify  # noqa: E402


def test_plan_and_transitions():
    st.check_inputs(project_root())
    assert len(set(st.grid("full"))) == 96
    assert sum(u > 0 and p > 0 and tau == 2000 for u, p, tau in st.grid("full")) == 21
    for tau in st.PLAN["tau_external_us"]:
        matrix = transition(.1, tau, 1000)
        np.testing.assert_allclose(np.array([.9, .1]) @ matrix, [.9, .1])
        np.testing.assert_allclose(matrix[1, 1] - matrix[0, 1], np.exp(-1000 / tau))


def test_hopping_wrap_and_membership():
    for hex_input in st.PLAN["test_aa_hex"]:
        aa = int(hex_input, 16)
        h = st.hops(aa)
        for m, bank in enumerate(BANK):
            assert np.isin(h[m], bank).all()
            for c in (65530, 65536, 65537, 65593):
                np.testing.assert_array_equal(h[m, c % 65536], csa2_channels(aa, c, bank, 4))


def test_bridge_and_held_inputs(tmp_path):
    root = project_root()
    for tau in st.PLAN["tau_external_us"]:
        cfg, _, kernel = st.model(root, tmp_path, 0, tau)
        np.testing.assert_allclose(kernel.prior_x, [.9, .1])
        held = st.radio_draws(cfg["ble"], tau, 0, st.PLAN["seed_full"])
        check = st.radio_draws(cfg["ble"], tau, 0, st.PLAN["seed_full"])
        assert held[2] == check[2]
        assert held[0].shape == held[1].shape == (3, 6000, 4)
        if tau == 250:
            reference = held[2]
        else:
            for key in ("uniform_sha256", "collocated_sha256"):
                assert held[2][key] == reference[key]
            assert held[2]["external_sha256"] != reference["external_sha256"]


def test_anchor_and_no_overwrite(tmp_path):
    dest = tmp_path / "anchor"
    st.run("anchor", dest)
    verify(dest, "anchor")
    assert len(pd.read_csv(dest / "23_sessions.csv")) == 96
    with pytest.raises(FileExistsError):
        st.run("anchor", dest)
    with pytest.raises(ValueError):
        st.run("full", tmp_path / "no-anchor")


def test_hand_calculation():
    runpy.run_path(str(SOURCE / "analysis23.py"), run_name="__main__")
