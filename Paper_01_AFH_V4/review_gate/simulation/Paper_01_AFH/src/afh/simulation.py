"""Small reproducible examples and equivalence checks for the held radio paths.

The original generators remain in the verified offline packages. The functions
below rebuild the corresponding calculations with the installable modules.
"""

from pathlib import Path
import numpy as np
import pandas as pd
from .channel_selection import horizon
from .interference import intervals, overlap_planes, session_rng
from .phy import Radio
from .reliability import build_kernel, conditional, sampled
from .optimization import BANK, marginal_index, select_static, window_scores


def quick(ctx) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct 50 S0/B0 events for j=0 and score the 38 maps at c=1000.

    Returns an event table (risk per payload, counts, flags) and map table
    (mean forecast risks, expected DATA and duplicates). These are mechanics
    examples using original indices, never an additional study population.
    """
    cfg = ctx.config("pilot")
    fixture = ctx.root / "data/fixtures"
    radio = Radio(cfg, fixture)
    ble = cfg["ble"]
    aa = int(ble["access_address_test_hex"], 16)
    n = 50
    channels = horizon(aa, 0, BANK[0], n)
    # Generate the original continuous paths. Shortening the simulation before
    # drawing the last holding time can change its clipping at a boundary.
    paths = []
    for role in ("external", "collocated"):
        spec = cfg["traffic"][role]
        paths.append(
            intervals(session_rng(0, role), spec["busy_fraction"], spec["correlation_time_us"], 60e6)
        )
    busy = overlap_planes(ble, *paths, np.full(n, 3))
    uniforms = np.stack([session_rng(0, name).random((n, 4)) for name in ("data", "ack", "recognition")])
    _, _, qd, qa = radio.eval(channels, *busy)
    alpha = ble["response_recognition_alpha_given_invalid_data"]
    outcomes, _ = conditional(qd, qa, alpha)
    flags, delivered, confirmed = sampled(qd, qa, uniforms, alpha)
    codes = sum(x.astype("u1") << i for i, x in enumerate(flags.values()))
    with np.load(fixture / "demo_21a_j0.npz") as z:
        for k, actual in [
            ("hops", channels),
            ("uniform", uniforms),
            ("delivered", delivered),
            ("confirmed", confirmed),
            ("subevent_flags", codes),
        ]:
            np.testing.assert_array_equal(actual, z[k], err_msg=k)
        np.testing.assert_allclose(busy, z["overlap"], atol=1e-12, rtol=0)
        np.testing.assert_allclose(outcomes[:, 0], z["risk"], atol=1e-15, rtol=5e-12)
    events = pd.DataFrame(
        dict(
            n=np.arange(n),
            risk=outcomes[:, 0],
            delivered=delivered,
            confirmed=confirmed,
            attempts=flags["DATA_sent"].sum(-1),
            duplicates=flags["duplicate_attempt"].sum(-1),
        )
    )
    kernel = build_kernel(cfg, radio, fixture / "bridges_primary.npz")
    plans = np.stack([horizon(aa, 1000, enabled, n) for enabled in BANK])
    scores = window_scores(kernel, plans)
    pick = select_static(*scores, marginal_index(kernel.qd))
    with np.load(fixture / "static_choices.npz") as z:
        s, h, i = (
            z["scenario"].tolist().index("combined"),
            z["horizon"].tolist().index(n),
            z["counter"].tolist().index(1000),
        )
        np.testing.assert_allclose(scores, z["scores"][s, h, :, :, i], rtol=5e-12, atol=1e-15)
        np.testing.assert_array_equal(pick, z["choice20c"][s, :, i])
    maps = pd.DataFrame(scores.T, columns=["independent", "Markov", "duplicates", "attempts"])
    maps["selected_by_B3"] = maps.index == pick[3]
    return events, maps


def verify_kernels(ctx, results: Path) -> pd.DataFrame:
    """Audit every ordered sequence × scenario × scorer using the original bridge file.

    Compare all five Stage 20B scores, including U+R for sender nonconfirmation.
    Memory is bounded by batches of 4,096 distinct four-subevent hop sequences.
    """
    cfg = ctx.config("pilot")
    radio = Radio(cfg, ctx.root / "data/fixtures")
    with np.load(results / "hops.npz") as z:
        seq = z["unique_hops"]
    rows = []
    for case in cfg["physical_scenarios"]:
        name = case["id"]
        kernel = build_kernel(cfg, radio, results / "bridges_primary.npz", name)
        with np.load(results / f"events_{name}.npz") as z:
            reference = z["scores"]
            for a, model in enumerate(z["models"]):
                arr = np.concatenate(
                    [kernel.score(seq[i : i + 4096], model)[0] for i in range(0, len(seq), 4096)]
                )
                u, r, _, tx, dup, response = arr.T
                scores = np.column_stack((u, dup, tx, u + r, response))
                np.testing.assert_allclose(scores, reference[a], rtol=0, atol=1e-12)
                rows.append(
                    dict(
                        scenario=name,
                        model=model,
                        tuples=len(seq),
                        max_abs_error=float(np.max(abs(scores - reference[a]))),
                    )
                )
    return pd.DataFrame(rows)
