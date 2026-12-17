"""Check the offline study interfaces and regression boundaries across stages."""

import json
from pathlib import Path
import os
import numpy as np
import pandas as pd
import pytest

from afh.context import start, project_root
from afh.metrics import interval, paired, audio_intervals
from afh.validation import checkpoints, integrity, locked_config, new_destination
from afh.visualization import series, CATALOG, export
from afh.simulation import quick

PAPER = Path(__file__).resolve().parents[1]


def test_modes_cannot_modify_evidence(tmp_path, monkeypatch):
    monkeypatch.delenv("PAPER01_FULL_ROOT", raising=False)
    with pytest.raises(ValueError):
        start("full")
    with pytest.raises(ValueError):
        start("almost-full")
    ctx = start("reference")
    assert project_root(PAPER / "notebooks") == PAPER
    assert ctx.table_path("20_validation").parent == PAPER / "results/reference/tables"
    with pytest.raises(ValueError):
        ctx.table_path("20_../20_validation")
    with pytest.raises(ValueError):
        locked_config(ctx, PAPER / "configs/quick.json")
    with pytest.raises(FileExistsError):
        new_destination(tmp_path, PAPER)
    with pytest.raises(ValueError):
        new_destination(PAPER / "results/reference/forbidden", PAPER)
    with pytest.raises(ValueError):
        export(ctx, PAPER / "results/reference/figures")
    assert new_destination(tmp_path / "child", PAPER) == tmp_path.resolve() / "child"


def test_integrity_and_calibration():
    assert integrity(PAPER) > 150
    ctx = start("reference")
    assert checkpoints(ctx).passed.all()
    m = PAPER / "results/reference/manifests"
    source = pd.read_csv(m / "source_map.csv")
    assert set(source.file[source.file.str.startswith("results/reference/tables/")]) == {
        f.relative_to(PAPER).as_posix() for f in (m.parent / "tables").glob("*.csv")
    }
    sources = pd.read_csv(PAPER / "data/sources.csv")
    for row in sources.query("distribution=='tracked'").itertuples():
        assert (PAPER / row.file).stat().st_size == row.bytes
    assert pd.read_csv(m / "archives.csv").members.sum() == 936
    assert ctx.table("20C_reference_audit").passed.all()


def test_quick_stops_at_fixture():
    events, maps = quick(start("quick"))
    assert len(events) == 50 and len(maps) == 38 and maps.selected_by_B3.sum() == 1
    assert (events.confirmed <= events.delivered).all()


def test_matched_statistics_preserve_history():
    ctx = start("reference")
    data = ctx.table("22_audio_sessions")
    assert len(audio_intervals(data)) == 72
    group = data.query("profile=='S0' and clip=='speech_1272' and policy in ['B0','B5-R']")

    def diff(g):
        return paired(g, "expected", "B5-R", "B0")

    assert diff(group) == diff(group.iloc[::-1])
    for broken in [group.iloc[:-1], pd.concat([group, group.iloc[:1]]), data]:
        with pytest.raises(ValueError):
            diff(broken)
    with pytest.raises(ValueError):
        interval([0, np.nan])
    assert interval([1, 1]) == (1, 1, 1)


def test_held_strata_are_distinct():
    ctx = start("reference")
    rows = ctx.table("20C_held_counts").query("model=='Markov' and scenario=='combined' and scope=='unique'")
    assert rows.query("group=='primary'").n_starts.sum() == 32
    assert rows.query("group=='diagnostic'").n_starts.sum() == 24
    assert set(rows.stratum) == {"low", "middle", "high", "primary"}
    for r in rows.itertuples():
        assert r.n_case_episodes == r.n_rows * (128 if r.group == "primary" else 512)


def test_all_plotted_series():
    ctx = start("reference")
    folder = PAPER / "results/reference/figures"
    for key in CATALOG:
        expected = pd.read_csv(folder / f"{key}.csv", float_precision="round_trip")
        pd.testing.assert_frame_equal(
            series(ctx, key).reset_index(drop=True), expected, check_dtype=False, atol=1e-15, rtol=5e-12
        )


@pytest.mark.skipif(not os.getenv("PAPER01_FULL_ROOT"), reason="Requires completed full drivers")
def test_complete_decisions_and_arrays():
    from afh.parity import package_parity, raw_parity

    ctx = start("full")
    baseline = PAPER / "results/reference/manifests"
    checks = package_parity(ctx)
    old = json.loads((baseline / "parity.json").read_text())
    for k in ["stage20b", "stage20c", "flags", "decisions", "activations", "frames", "ordered_tuples"]:
        assert checks[k] == old[k]
    assert checks["max_score_error"] <= 1e-12 and checks["audio_max_error"] <= 5e-13
    fresh = raw_parity(ctx.full_root, ctx.config("full")["stages"])
    saved = pd.read_csv(baseline / "parity.csv")
    keys = ["stage", "artifact", "original"]
    pd.testing.assert_frame_equal(fresh[keys], saved[keys])
    assert checkpoints(ctx).passed.all()
