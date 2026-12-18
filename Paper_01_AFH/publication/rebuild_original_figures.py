#!/usr/bin/env python3
"""Check the archived AFH results and redraw Figures 1–7 and 9 as vector PDFs.

From Paper_01_AFH, run
    python publication/rebuild_original_figures.py --out ../original-figures

Use a fresh output directory. The six small CSV extracts must sit alongside
this script. All other inputs come from the Paper_01_AFH checkout. No native
codec, private simulation archive or network connection is required. Figure 8
uses a separate analysis of the threshold and mismatch studies.
"""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import FancyArrowPatch, Rectangle
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd
from scipy.stats import t, ttest_1samp


# Staged input name -> (checkout path, SHA-256 of the archived bytes).
# The publication/ entries travel with this file when --paper is used.
INPUTS = {
    "system/pilot.json": (
        "configs/pilot.json",
        "0f99419049a065a9e059c0917831acbf50217cd34c634a8ecc8cdd6bd0d17a3d",
    ),
    "system/studies.json": (
        "configs/studies.json",
        "7713a9d85733f5e53775ed39b960522584591cddf8abcccdcc8512fa3cd50438",
    ),
    "system/controller_s1.npz": (
        "data/fixtures/controller_s1.npz",
        "dcbdc376bbdc684157041f5adf51b08f529c9d7b31eb99b1547609756c4d5905",
    ),
    "system/demo_21a_j0.npz": (
        "data/fixtures/demo_21a_j0.npz",
        "a8a239fe27a2982e48a2c38fd5e87e9ad565876545d43ee1df8727eefe17c305",
    ),
    "20_marginal.csv": (
        "publication/20_marginal.csv",
        "beebe3cdc6a39806cf709640a31da65f609b411b22c01e9b3910f47d03a629eb",
    ),
    "example/held.csv": (
        "publication/example_held.csv",
        "ee4a10d45d8b42cfb28a2cc06d3145e29b1d5e5d85768f2190b39b3ef4fe6d09",
    ),
    "example/order.csv": (
        "publication/example_order.csv",
        "3e27f9d51b3a00bfbd56d36d8871529806a302d0a65fd2a78a51ea5ff510d7d5",
    ),
    "example/paired.csv": (
        "publication/example_paired.csv",
        "94941b10b6127fef126f928fd1b5788a074e9205114802533afa60fef4eb2afb",
    ),
    "example/primary.csv": (
        "publication/example_primary.csv",
        "2807a0ad33bc357460d03417f981787cdafe1f4caed96b4a0fc68a28aa2c5157",
    ),
    "example/window.csv": (
        "publication/example_window.csv",
        "ef9069630ef5f399bec50de6d0b5c1b90c2548065f341079758b56cc7d89d233",
    ),
    "static_01.csv": (
        "results/reference/figures/static_01.csv",
        "7a2d7df2d9494e68362997462e2ff80306cd0bd058b0a06a118b359aac399291",
    ),
    "static_02.csv": (
        "results/reference/figures/static_02.csv",
        "099a0ed2a8526ba9decf0be1a602e1d2911e3dc2c310db6e6b70594e22c6e86a",
    ),
    "static_03.csv": (
        "results/reference/figures/static_03.csv",
        "3288b68a71a5f8ae098472cca171a468365414593cfa0e466e1b105370b3f520",
    ),
    "system/system_01.csv": (
        "results/reference/figures/system_01.csv",
        "98e99b43e13ea7e58eb4ffc5bce23aaaee3a716d279507bc7c1bb4fe4fd93c57",
    ),
    "20C_coverage.csv": (
        "results/reference/tables/20C_coverage.csv",
        "89aba4a339f2921caea4e017f68c11187ce05b08bad15b4dba3fe9272d1a1ef4",
    ),
    "20C_diagnostic_targets.csv": (
        "results/reference/tables/20C_diagnostic_targets.csv",
        "3fc5f0275c6ef1f5a5b1b901d44ed16d59587cfe87079a1ca1e73e5b7e90d900",
    ),
    "20C_held_counts.csv": (
        "results/reference/tables/20C_held_counts.csv",
        "9e2580312b2f5e4918b7cac80faecdbc9122dd9ac0fca183adbecd63a8530839",
    ),
    "20C_held_paired.csv": (
        "results/reference/tables/20C_held_paired.csv",
        "2a463a9efa9794053422d2646d29b4b0ad4591540a677858d3e7343db0877569",
    ),
    "20_channel_link.csv": (
        "results/reference/tables/20_channel_link.csv",
        "1b9c4a1259f7c79102c11627ba9a2249fb62b099ffd28bcaa528b6b3cb75fbbb",
    ),
    "21A_recovery.csv": (
        "results/reference/tables/21A_recovery.csv",
        "4d89bfc2c4045c234faf1cce06c759f33152b7b19dd5db3a7db3661ac1fa21cb",
    ),
    "21A_sessions.csv": (
        "results/reference/tables/21A_sessions.csv",
        "9a1ae2c9235c92632625aba1e6cbd764fb6dfae55ab620e569ddc955fab04dfe",
    ),
    "22_audio_paired_summary.csv": (
        "results/reference/tables/22_audio_paired_summary.csv",
        "6cae1dc057b216a5f7c221464830746d306e3d6e787c0f36edd20ff2fc8a639a",
    ),
    "22_audio_sessions.csv": (
        "results/reference/tables/22_audio_sessions.csv",
        "9e9a4f7d03965b4f1862c2ec2dcfaa0ee44bf057c9d3a7f6ce7449765c27fd53",
    ),
    "22_prob_paired_summary.csv": (
        "results/reference/tables/22_prob_paired_summary.csv",
        "4a1eb74cbdaec17285b91eb2ca413264d760e4afcfb20d44f5a4d806c0c041fa",
    ),
    "22_prob_summary.csv": (
        "results/reference/tables/22_prob_summary.csv",
        "e0807af9ea1820f536c10e4c25e3dacb9a6a741a1114916d2e52a6445e5bac9e",
    ),
    "22_radio_counts.csv": (
        "results/reference/tables/22_radio_counts.csv",
        "cd62bf70fab25b214867cf9953b154b78067335dbd95b50cae5df2cbb1203cd1",
    ),
    "23_cells.csv": (
        "results/stage23/23_cells.csv",
        "cd52201e7d6bad677797b1a0ea69adb253cb5ce770b0e39763759de025db18cc",
    ),
    "23_coverage.csv": (
        "results/stage23/23_coverage.csv",
        "dffcc808f226733aff419f328c78fe958c148da12360d989fff6716ee5ae7f58",
    ),
    "23_mechanism.csv": (
        "results/stage23/23_mechanism.csv",
        "a4a3ef3ad58cc652f3f780027609fa42db0bc839d126a35105144b2850161c9a",
    ),
    "23_radio.csv": (
        "results/stage23/23_radio.csv",
        "6da18edb58920439deb8fa7e5597f5fd8a83166d747953df7f4c191d327e4bf1",
    ),
    "23_sessions.csv": (
        "results/stage23/23_sessions.csv",
        "d83a47879b4be098ae0da299a130d4f921749459d84fc348fce5ea742cf7770a",
    ),
    "23_summary.csv": (
        "results/stage23/23_summary.csv",
        "ea0ec9add85ec9a93e3267dbd01d0a4c01c909d76730fc516b07fb96b08b5b8d",
    ),
}
FIGURES = (
    "Fig01_System.pdf",
    "Fig02_Restoration.pdf",
    "Fig03_Radio.pdf",
    "Fig04_Validation.pdf",
    "Fig05_Remapping.pdf",
    "Fig06_Adaptation.pdf",
    "Fig07_Robustness.pdf",
    "Fig09_Audio.pdf",
)


def stage_inputs(paper: Path, data_dir: Path) -> None:
    """Check and stage an immutable snapshot of the data used in the plots."""
    publication = Path(__file__).resolve().parent
    for name, (location, expected) in INPUTS.items():
        path = Path(location)
        source = publication / path.name if path.parent == Path("publication") else paper / path
        content = source.read_bytes()
        actual = sha256(content).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch for {source}\nExpected {expected}\nFound {actual}")
        staged = data_dir / name
        staged.parent.mkdir(exist_ok=True, parents=True)
        staged.write_bytes(content)
    print(f"Verified {len(INPUTS)} input files by SHA-256.")


def read_table(data_dir: Path, stem: str) -> pd.DataFrame:
    return pd.read_csv(data_dir / f"{stem}.csv", float_precision="round_trip")


def check_extracts(data_dir: Path) -> None:
    """Relate the six publication extracts to the archived tables and each other."""
    radio = read_table(data_dir, "20_channel_link")
    marginal = read_table(data_dir, "20_marginal")
    rows = radio.loc[radio.activity_state == "stationary_marginal", marginal.columns]
    pd.testing.assert_frame_equal(rows.reset_index(drop=True), marginal, check_exact=True)

    # Equal multisets of subevent channels have the same independent-model risk.
    order = read_table(data_dir, "example/order")
    hops = order[["s0", "s1", "s2", "s3"]].to_numpy()
    assert len(order) == 2 and not np.array_equal(hops[0], hops[1])
    np.testing.assert_array_equal(np.sort(hops[0]), np.sort(hops[1]))
    assert order.independent_risk.nunique() == 1 and order.markov_risk.nunique() == 2

    # The paired row is a CSV re-export. Allow for decimal roundoff.
    pairs = read_table(data_dir, "20C_held_paired")
    target = pairs.query(
        "group == 'primary' and scope == 'natural' and scenario == 'combined' "
        "and comparison == 'B2-B3' and c0 == 57344"
    )
    paired = read_table(data_dir, "example/paired")
    pd.testing.assert_frame_equal(
        target.reset_index(drop=True), paired, check_dtype=False, rtol=0, atol=1e-15
    )
    trial = paired.iloc[0]
    held = read_table(data_dir, "example/held").set_index("map_id")
    held = held.loc[[trial.left_map, trial.right_map]]
    primary = read_table(data_dir, "example/primary").query("c0 == 57344").set_index("map_id")
    columns = ["independent_risk", "Markov_risk", "n_episodes", "held_risk"]
    pd.testing.assert_frame_equal(held[columns], primary.loc[held.index, columns], check_exact=True)
    np.testing.assert_allclose(
        held.held_risk.iloc[0] - held.held_risk.iloc[1], trial.delta_risk, atol=1e-15, rtol=0
    )

    # Row 0 enables the entire bank. Row 36 omits channel 1.
    window = read_table(data_dir, "example/window")
    assert sorted(window.bank_row.unique()) == [0, 36]
    for _, block in window.groupby("bank_row"):
        np.testing.assert_array_equal(block.counter, np.arange(57344, 57394))
    estimates = window.groupby("bank_row")[["independent_ppm", "markov_ppm"]].mean()
    np.testing.assert_allclose(
        estimates, held[["independent_risk", "Markov_risk"]] * 1e6, rtol=0, atol=1e-9
    )


def verify_results(data_dir: Path) -> None:
    """Recompute reported comparisons from the archived simulation tables."""
    def check(a, b):
        np.testing.assert_allclose(a, b, rtol=1e-08, atol=1e-08)

    b = read_table(data_dir, '20C_coverage').query("policy=='B0' and scope=='natural'").set_index('scenario')
    print('Full map: risk per million and duplicates per thousand')
    print(b[['mean_ref_risk', 'mean_ref_dup']] * [1000000.0, 1000])
    check(b.loc['external_only', 'mean_ref_risk'], b.loc['combined', 'mean_ref_risk'])

    c = read_table(data_dir, '23_coverage').query('phase==0 and uid==0 and tau_us==2000').iloc[0]
    check([c.b3_pass, c.b2_pass, c.b3_none, c.full_to_reduced, c.other_exclusion], [65458, 62640, 78, 2792, 26])

    q = read_table(data_dir, 'example/primary')
    check([len(q), q.c0.nunique(), q.groupby(['c0', 'map_id']).ngroups], [147, 32, 147])
    for k, v in [('Markov', 2.5154649533), ('independent', 6.5351792394)]:
        check((q[k + '_risk'] - q.held_risk).abs().mean() * 1000000.0, v)

    v = read_table(data_dir, '20C_held_paired').query("group=='primary' and scope=='natural' and comparison=='B2-B3' and scenario=='combined'")
    assert len(v) == 32 and v.same_map.sum() == 31
    e = v[~v.same_map].iloc[0]
    assert e.c0 == 57344 and e.n_episodes == 128
    print('Static paired comparison at 57344', np.array([e.delta_risk, e.delta_risk_low, e.delta_risk_high]) * 1000000.0)

    q = read_table(data_dir, 'static_02').query("scope=='natural'").set_index('policy')
    check(v.delta_risk.mean() * 1000000.0, q.loc['B2', 'ppm'] - q.loc['B3', 'ppm'])
    print('Replay risk means per million', q.loc[['B2', 'B3'], 'ppm'])

    s = read_table(data_dir, '21A_sessions')
    g = s.groupby(['profile', 'policy'])[['changes', 'data', 'risk']].mean()
    assert (g.xs('B3-Direct', level=1).changes > g.xs('B5-R', level=1).changes).all()
    print('S0 statistics', g.loc['S0'])
    print('Difference in attempts per 1000', 1000 * (g.loc[('S0', 'B5-R'), 'data'] - g.loc[('S0', 'B5-T'), 'data']))

    z = read_table(data_dir, '23_sessions').query('uid>0 and phase>0')
    assert len(z) == 6048 and z.n_frames.eq(6000).all()
    m = read_table(data_dir, '23_mechanism').query('tau_us==2000 and phase>0 and uid>0')
    p = m.groupby('category')[['frames', 'contribution_ppm']].mean()
    print('B5-R alone reduced: events % and share of net gain %', 100 * p.loc['b2_full_b5_reduced'] / p.sum())
    for tau in [250, 2000, 8000]:
        q = z[z.tau_us == tau]
        r = q.pivot(index=['uid', 'phase', 'j'], columns='policy', values='risk') * 1000000.0
        diff = r['B5-R'] - r['B2-A']
        means = diff.groupby(level=['uid', 'phase']).mean()
        half = diff.groupby(level=['uid', 'phase']).std() * t.ppf(0.975, 31) / np.sqrt(32)
        archived = read_table(data_dir, '23_cells').query('tau_us==@tau and uid>0 and phase>0').set_index(['uid', 'phase']).sort_index()
        check(means, archived.delta_ppm)
        check(means + half, archived.hi_ppm)
        check(means - half, archived.lo_ppm)
        print('Correlation time in us',tau,'lower/high estimates',sum(means<0),sum(means>0),
              'wholly negative/positive intervals',sum(means+half<0),sum(means-half>0),
              'overall reduction (%)',100*(1-r['B5-R'].mean()/r['B2-A'].mean()))
        if tau == 2000:
            check([sum(means < 0), sum(means > 0), sum(means + half < 0), sum(means - half > 0)], [17, 4, 7, 0])
            assert means.idxmax() == (6, 2)
            print('Largest increase', archived.loc[(6, 2), ['delta_ppm', 'lo_ppm', 'hi_ppm']])
            agg = q.groupby('policy')[['changes', 'frames_K36', 'dup']].mean() * [1, 100 / 6000, 1000]
            print('Mean map changes/minute, reduced map %, duplicates/1000', agg)
            check(diff.mean(), p.contribution_ppm.sum())

    a = read_table(data_dir, '22_radio_counts')
    assert a.full_max_miss_run.max() == 1 and a.actual_received_unconfirmed.sum() == 749
    print(a.groupby('policy')[['n', 'miss_count', 'actual_received_unconfirmed']].sum())
    # Static results for the two overhead objectives at a fixed size.
    fixed = read_table(data_dir, 'static_03').query("scope=='fixed36'").set_index(['comparison', 'metric'])
    for comp, expected in [('B4-D-B3', [10.97, -6.14, -5.06]), ('B4-T-B3', [9.81, -2.48, -35.44])]:
        row = fixed.loc[comp].loc[['risk', 'dup', 'data'], 'mean_delta'].to_numpy() * [1000000.0, 1000, 1000]
        np.testing.assert_allclose(row, expected, rtol=0, atol=0.005)
        print(comp, 'paired change per million, per thousand and per thousand', row)
    assert fixed.loc[('B4-D-B3', 'data'), 'n_higher'] == 14
    assert round(100 * p.loc['same_map', 'frames'] / p.frames.sum(), 2) == 88.72
    assert round(s.query("profile=='S0' and policy=='B5-R'").mean_unique_channels.mean(), 2) == 29.5
    # Cross-check the interpretation of the two remapping examples.
    link = read_table(data_dir, '23_radio').query('tau_us==2000').set_index(['phase', 'channel'])
    for phase, channels in [(0, [29, 28]), (2, [25, 26])]:
        print('Phase index', phase, 'channel and marginal DATA failure probability')
        for k in channels:
            print(k, link.loc[(phase, k), 'marginal_qd'])
    trace = read_table(data_dir, 'example/window').query('counter==57372').sort_values('bank_row')
    assert trace.iloc[:, 2:6].to_numpy().tolist() == [[6, 29, 5, 29], [6, 28, 5, 28]]

    recovery = read_table(data_dir, '21A_recovery').query('restored==True').groupby(['profile', 'policy']).delay_ms.median().unstack()
    assert (recovery['B3-Direct'] == 50).all() and (recovery['B5-R'] == 550).all()
    print('Delay to full-map activation, median in ms', recovery)
    counts = read_table(data_dir, '22_radio_counts').groupby('policy')[['miss_count', 'actual_received_unconfirmed', 'actual_unconfirmed']].sum()
    assert counts.loc['B5-R'].tolist() == [5, 186, 191]

    # The diagnostic cohort was selected on model disagreement before replay.
    bank = read_table(data_dir, '20C_coverage').query("scenario=='combined' and scope=='natural' and policy=='B3'").iloc[0]
    check(bank[['n37', 'n36', 'n_none']].to_numpy(float), [56288, 9170, 78])
    print('Starts with 37, 36, or no feasible map', [int(bank.n37), int(bank.n36), int(bank.n_none)])
    targets = read_table(data_dir, '20C_diagnostic_targets')
    pairs = read_table(data_dir, '20C_held_paired').query("group=='diagnostic' and comparison=='B2-B3' and scenario=='combined'")
    assert len(pairs) == 48 and set(pairs.c0) == set(targets.c0) and (targets.c0.nunique() == 24)
    assert pairs.n_episodes.eq(512).all() and targets.groupby('stratum').size().eq(8).all()
    assert pairs.query("scope=='fixed36'").same_map.sum() == 21
    summary = read_table(data_dir, '20C_held_counts').query("group=='diagnostic' and scenario=='combined' and scope=='natural' and model=='Markov'")
    decisions = summary.groupby('policy')[['n_pass', 'n_fail', 'n_ambiguous']].sum().loc[['B2', 'B3']]
    check(decisions, [[0, 8, 16], [24, 0, 0]])
    print('Targeted disagreement cohort', decisions, sep='\n')

    # Adaptation. Weight each within-session flip rate by its number of windows.
    guard = s.query("policy=='B5-R'").copy()
    guard['flips'] = sum(((guard[k + '_epochs'] * guard[k + '_stale_flip']).fillna(0) for k in ['stable', 'transition']))
    oper = guard.groupby('profile')[['mean_K', 'mean_unique_channels', 'changes']].mean()
    oper.insert(0, 'direct_changes', g.xs('B3-Direct', level='policy').changes)
    oper[['n_complete', 'flips']] = guard.groupby('profile')[['n_complete', 'flips']].sum()
    check(oper.flips, [0, 7, 46])
    assert oper.n_complete.eq(3808).all()
    print('Direct vs guarded operation and changes to threshold decisions', oper.to_string(), sep='\n')

    # Audio comparisons. Each comparator has 12 tests across four clips and three profiles.
    audio = read_table(data_dir, '22_audio_paired_summary').query("left=='B5-R'")
    for comparator, point, adjusted in [('B0', 12, 12), ('B1-A', 7, 4), ('B2-A', 3, 0)]:
        group = audio[audio.right == comparator]
        assert len(group) == 12 and group.n.eq(32).all()
        statistic = group.expected.abs() * np.sqrt(group.n) / group.expected_sd
        pvalues = np.sort(2 * t.sf(statistic, 31))
        holm = np.minimum(1, np.maximum.accumulate(pvalues * np.arange(12, 0, -1)))
        assert (group.expected_hi < 0).sum() == point and (holm < 0.05).sum() == adjusted
        assert group.expected.lt(0).all()
        reductions = 100 * group.expected_reduction
        print(f'B5-R vs {comparator}, expected distortion reduction {reductions.min():.2f}–{reductions.max():.2f}%, '
              f'pointwise {point}/12, Holm {adjusted}/12')

    # The expected number of adjacent erasure pairs differs from a sampled count.
    adj = read_table(data_dir, '22_prob_summary').pivot(index='profile', columns='policy', values='expected_adjacent') * 1000000000.0
    contrast = read_table(data_dir, '22_prob_paired_summary').query("left=='B5-R' and right=='B2-A'").set_index('profile').sort_index()
    check(adj['B5-R'] - adj['B2-A'], contrast.expected_adjacent * 1000000000.0)
    assert (contrast.expected_adjacent_lo < 0).all() and (contrast.expected_adjacent_hi > 0).all()
    assert a.adjacent_miss_pairs.sum() == 0
    print('Expected adjacent pairs per billion 208-frame blocks', adj[['B2-A', 'B5-R']], sep='\n')
    print('Archived result checks passed.')


def plot_system(data_dir: Path, out: Path) -> None:
    """Draw Figures 1 and 2 from the exchange and restoration traces."""
    system_dir = data_dir / 'system'
    W = 7.12 * 72
    INK, MUTED, RULE = ('#202F3C', '#475764', '#D9E0E4')
    BLUE, TEAL, OCHRE, RUST = ('#175889', '#008577', '#C47916', '#B64E44')
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8.2, "pdf.fonttype": 42,
        "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.edgecolor": MUTED, "axes.linewidth": .65,
        "xtick.major.width": .7, "ytick.major.width": .7, "xtick.major.size": 2.5,
        "ytick.major.size": 2.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "axes.labelsize": 8.4, "axes.labelcolor": INK, "axes.axisbelow": True,
        "xtick.color": INK, "ytick.color": INK, "text.color": INK,
        "axes.facecolor": "white", "figure.facecolor": "white",
    })
    pilot = json.loads((system_dir / 'pilot.json').read_text(encoding='utf-8'))
    study = json.loads((system_dir / 'studies.json').read_text(encoding='utf-8'))['21A']
    ble = pilot['ble']
    clock, policy = (study['clock'], study['controller'])
    assert clock['H'] == clock['control_every_events'] == 50
    assert clock['L'] == 5 and clock['epsilon'] == 0.0001
    assert policy['qualifying_checks'] == 2 and policy['margin_factor'] == 0.8
    assert ble['nse'] == 4 and ble['iso_interval_us'] == 10000
    assert ble['data_duration_us'] == ble['data_bits'] == 560
    assert ble['ack_duration_us'] == ble['ack_bits'] == 80 and ble['ifs_us'] == 150
    assert ble['channel_count'] == 37 and ble['transport_deadline_us'] == 4000
    assert not pilot['traffic']['local_radiation_to_earbud_enabled']

    def canvas(height):
        """Use typographic points from top left for manually aligned panels."""
        fig = plt.figure(figsize=(W / 72, height / 72))
        page = fig.add_axes([0, 0, 1, 1])
        page.set_xlim(0, W)
        page.set_ylim(height, 0)
        page.axis('off')
        return (fig, page)

    def label(ax, x, y, text, color=INK, fs=8.2, bold=False, ha='center', **kwargs):
        return ax.text(x,y,text,color=color,ha=ha,va="center",fontsize=fs,
                       fontweight='bold' if bold else 'normal', **kwargs)

    def frame(ax, left, top, w, h, bg='white', edge='none', weight=0.65):
        ax.add_patch(Rectangle((left,top), w, h, facecolor=bg, edgecolor=edge,
                               linewidth=weight, clip_on=False))

    def arrow(ax, a, b, col=MUTED, dashed=False, width=1):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=8,
                                     color=col,lw=width,linestyle=(0,(3,2)) if dashed else '-',
                                     shrinkA=0,shrinkB=0,clip_on=False))

    def rule(ax, y):
        ax.plot([1, W - 1], [y, y], color=RULE, lw=0.65)

    def system():
        timing = pd.read_csv(system_dir / 'system_01.csv')
        assert np.array_equal(timing.data_start_us, np.arange(4) * ble['subevent_spacing_us'])
        assert np.all((timing.ack_start_us - timing.data_start_us) ==
                      ble['data_duration_us'] + ble['ifs_us'])
        assert timing.deadline_us.eq(4000).all() and timing.payload_bytes.eq(60).all()
        assert timing.ack_start_us.max() + ble['ack_duration_us'] == 3790
        fig, a = canvas(260)
        label(a, 2, 6, '(a) Audio transmission and Wi-Fi interference', fs=9, bold=True, ha='left')
        # A common external WLAN affects both receiving radios. Leakage from
        # the collocated WLAN is applied only while the central is receiving.
        frame(a, 3, 18, 152, 19, '#FFF2EF', RUST)
        label(a, 79, 27.5, 'Collocated Wi-Fi', RUST, 8.2, True)
        frame(a, W / 2 - 73, 18, 146, 19, '#FFF6E7', OCHRE)
        label(a, W / 2, 27.5, 'External Wi-Fi', '#93580B', 8.2, True)
        arrow(a, (72, 37.5), (72, 51), RUST, True)
        arrow(a, (W / 2 - 58, 37.5), (137, 51), OCHRE, True)
        arrow(a, (W / 2 + 58, 37.5), (W - 137, 51), OCHRE, True)
        frame(a, 3, 52, 152, 37, '#EBF3F8', BLUE)
        frame(a, W - 155, 52, 152, 37, '#E9F6F3', TEAL)
        label(a, 79, 64, 'Central (smartphone)', BLUE, 8.5, True)
        label(a, 79, 77.5, 'LC3 encoder and ACK receiver')
        label(a, W - 79, 64, 'Peripheral (earbud)', '#006C61', 8.5, True)
        label(a, W - 79, 77.5, 'LC3 decoder and concealment')
        arrow(a, (157, 66), (W - 157, 66), BLUE, width=1.4)
        label(a, W / 2, 58, 'DATA on channel $h_{n,s}$', BLUE, 8.6, True)
        arrow(a, (W - 157, 75), (157, 75), TEAL, width=1.4)
        label(a, W / 2, 83, 'Response on the same channel', '#006C61', 8.2, True)
        rule(a, 98)
        label(a, 2, 110.0, '(b) Four opportunities to deliver one payload', fs=9, bold=True, ha='left')
        label(a, W - 2, 110.0, 'Next event at 10 ms', MUTED, ha='right')
        # Scale all windows to the same horizontal distance per microsecond.

        def x(us):
            return 9 + (W - 43) * us / ble['transport_deadline_us']
        for row in timing.itertuples():
            t, q = (row.data_start_us, row.ack_start_us)
            frame(a, x(t), 135.0, x(t + ble['data_duration_us']) - x(t), 15, BLUE)
            frame(a, x(t + ble['data_duration_us']), 135.0, x(q) - x(t + ble['data_duration_us']), 15, '#D9E2E8')
            frame(a, x(q), 135.0, x(q + ble['ack_duration_us']) - x(q), 15, TEAL)
            label(a,x(t+ble['data_duration_us']/2),142.5,
                  '$h_{n,' + str(row.subevent) + '}$', 'white',9)
        for n in range(5):
            xx = x(n * 1000)
            a.plot([xx, xx], [154.0, 158.0], color=MUTED, lw=0.7)
            label(a, xx, 165.0, str(n), fs=8.2)
        a.plot([x(0), x(4000)], [154.0, 154.0], color=MUTED, lw=0.7)
        a.plot([x(4000), x(4000)], [131.0, 154.0], color=RUST, lw=1.2, ls='--')
        label(a, x(4000), 125.0, 'Deadline', RUST, 8.2, True)
        label(a, 369, 125.0, 'Last response ends at 3.79 ms', MUTED)
        frame(a, 9, 121.5, 12, 7, BLUE)
        label(a, 25, 125.0, 'DATA 560 µs', ha='left')
        frame(a, 91, 121.5, 8, 7, '#D9E2E8')
        label(a, 105, 125.0, 'Gap 150 µs', MUTED, ha='left')
        frame(a, 177, 121.5, 12, 7, TEAL)
        label(a, 193, 125.0, 'Response 80 µs', ha='left')
        label(a, (x(0) + x(4000)) / 2, 180.0, 'Time from CIS event start (ms)', fs=8.4)

        # Stage 21A nominal full map, S0, history zero. The columns align
        # with the four scheduled subevents in panel (b).
        with np.load(system_dir / 'demo_21a_j0.npz') as ex:
            n = 3
            hops, codes = (ex['hops'][n], ex['subevent_flags'][n])
            # Sent, delivered, response sent, heard, duplicate,
            # first delivery and confirmed correspond to bits 0 through 6.
            assert list(codes) == [39, 95, 0, 0]
            assert ex['actual_dup'][n] == 1 and ex['confirmed'][n]
        rule(a, 192)
        label(a, 2, 204, '(c) One payload delivered before confirmation', fs=9, bold=True, ha='left')
        label(a, W - 2, 204, 'Full map, event 3', MUTED, ha='right')
        titles = ['First delivery', 'Duplicate', 'Unused', 'Unused']
        results = ['ACK lost', 'ACK received', 'Already confirmed', 'Already confirmed']
        for i, k in enumerate(hops):
            left = 9 + i * (W - 18) / 4
            w = (W - 18) / 4 - 5
            cx = left + w / 2
            frame(a, left, 215, w, 42, ['#EBF3F8', '#E9F6F3', '#F1F4F6', '#F1F4F6'][i])
            label(a, cx, 223, f'Channel {k}', MUTED, 8)
            label(a, cx, 236, titles[i], [BLUE, TEAL, MUTED, MUTED][i], 8.4, True)
            label(a, cx, 248, results[i], [RUST, '#006C61', MUTED, MUTED][i], 8.1)
        fig.savefig(out / 'Fig01_System.pdf', metadata={'CreationDate': None, 'Title': 'The link, the payload deadline and a duplicate after successful delivery'})
        plt.close(fig)


    def recovery():
        """Recreate a complete, uninterrupted exclusion and restoration."""
        with np.load(system_dir / 'controller_s1.npz') as d:
            # S1, history zero. A row is retrieved at each decision,
            # but the scores apply to the window beginning at activation.
            pol = list(d['policies']).index('B5-R')
            markov = list(d['models']).index('Markov')
            ridx = list(d['metrics']).index('risk')
            idx = np.flatnonzero((d['nd'] >= 650) & (d['nd'] <= 750))
            nd = d['nd'][idx]
            na = d['activation_counter'][idx]
            assert np.array_equal(nd, [650, 700, 750]) and np.array_equal(na, nd + clock['L'])
            active = d['active'][pol]
            omitted = int(active[na[0]])
            assert omitted == 29 and all(active[650:655] == 0)
            assert all(active[655:755] == omitted) and all(active[755:805] == 0)
            assert all(d['regime'][650:805] == list(d['scenario']).index('combined'))
            # Map bank 0 = all. Reduced rows exclude channel 36 down to 0.
            channel = 37 - omitted
            scores = d['scores'][idx, markov, :, ridx] * 1000000.0
            full, reduced = (scores[:, 0], scores[:, omitted])
            goal = clock['epsilon'] * 1000000.0
            margin = policy['margin_factor'] * goal
            assert full[0] > goal and np.argmin(scores[0]) == omitted
            assert np.all(full[1:] <= margin) and np.all(reduced <= goal)
            print('Decision, activation window start, full and reduced scores per million')
            print(np.c_[nd, na, full, reduced])
        fig, a = canvas(165)
        label(a, 2, 6, '(a) Decision at each assessment', fs=9, bold=True, ha='left')
        label(a, W - 2, 6, 'Estimated misses per million payloads', MUTED, 8.3, ha='right')
        x0 = 145
        gap = (W - x0) / 3
        for x, ytext in enumerate(['Assessment event', 'Full map', f'Omit channel {channel}', 'Controller action']):
            h = [24, 42, 58, 76][x]
            label(a, 5, h, ytext, INK, 8.2, x in [0, 3], ha='left')
        for i, n in enumerate(nd):
            cx = x0 + gap * (i + 0.5)
            fill = ['#FCF1EA', '#EDF4F8', '#E7F4F2'][i]
            col = ['#98400E', BLUE, '#006C61'][i]
            frame(a, x0 + gap * i + 2, 15, gap - 4, 17, fill)
            label(a, cx, 24, str(n), col, 8.6, True)
            label(a, cx, 42, f'{full[i]:.2f}', col, 8.5, True)
            label(a, cx, 58, f'{reduced[i]:.2f}', INK, 8.3)
            frame(a, x0 + gap * i + 2, 67, gap - 4, 17, fill)
            label(a, cx, 76, ['Request exclusion', 'Wait for check 2', 'Request restoration'][i], col, 8.0, True)
        rule(a, 91)
        label(a, 2, 103, '(b) Map in use', fs=9, bold=True, ha='left')
        label(a, W - 2, 103, 'Five events elapse between a request and activation', MUTED, 8.2, ha='right')

        def scale(n):
            return 7 + (W - 14) * (n - 632) / (776 - 632)
        for lo, hi, c, txt in [(632, 655, BLUE, '37 channels'), (655, 755, '#007B72', '36 channels     ·     Channel 8 excluded'), (755, 776, BLUE, '37 channels')]:
            frame(a, scale(lo), 120, scale(hi) - scale(lo), 17, c)
            label(a, (scale(lo) + scale(hi)) / 2, 128.4, txt, 'white', 8.1, True)
        for n in (650, 700, 750):
            xx = scale(n)
            a.plot([xx, xx], [112, 119], lw=0.9, color=INK, ls=(0, (2, 1)))
            a.plot([xx, xx], [138, 142], lw=0.9, color=INK)
            label(a, xx - 1 if n != 700 else xx, 147, str(n), INK, 8, ha='right' if n != 700 else 'center')
        for n in (655, 755):
            xx = scale(n)
            a.plot([xx, xx], [116, 140], lw=1.1, color=INK)
            label(a, xx + 1, 147, str(n), INK, 8, True, ha='left')
        label(a, W / 2, 160, 'CIS event', INK, 8)
        fig.savefig(out / 'Fig02_Restoration.pdf', metadata={'CreationDate': None, 'Title': 'Exclusion and guarded restoration of channel 8'})
        plt.close(fig)

    system()
    recovery()


def plot_radio(data_dir: Path, out: Path) -> None:
    """Draw Figure 3 using the channel errors and static replay estimates."""
    NAVY, BLUE, TEAL = ('#152F44', '#005D96', '#008275')
    AMBER, GREY, GRID = ('#B0520D', '#526477', '#D8E0E5')
    PALE = '#E1F1F9'
    W, H = (7.12 * 72, 164)

    mpl.rcParams.update({
        'font.family': 'DejaVu Sans', 'font.size': 8,
        'axes.labelcolor': NAVY, 'text.color': NAVY,
        'xtick.color': GREY, 'ytick.color': GREY,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': .6, 'axes.edgecolor': GREY,
        'xtick.major.size': 2, 'ytick.major.size': 2,
        'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.axisbelow': True,
        'svg.fonttype': 'path', 'ps.fonttype': 42, 'pdf.fonttype': 42,
        'pdf.compression': 8, 'savefig.facecolor': 'white'})

    # Marginal packet error probabilities use a stationary interference prior
    # in the modeled DATA and response windows. The second quantity is the
    # physical error probability for a potential response, irrespective of the
    # probability of generating one. No traffic-conditioned sampling is used.
    rf = pd.read_csv(data_dir / '20_marginal.csv', float_precision='round_trip')
    assert len(rf) == 4 * 37 and rf.groupby('scenario').channel.nunique().eq(37).all()
    assert rf.groupby('channel').center_mhz.nunique().eq(1).all()
    assert rf[['per_data', 'per_ack']].gt(0).all().all()
    assert rf[['per_data', 'per_ack']].le(1).all().all()
    rf = rf.pivot(index='center_mhz', columns='scenario', values=['per_data', 'per_ack'])
    np.testing.assert_allclose(rf.per_data.quiet, rf.per_data.local_only, atol=1e-15, rtol=0)
    np.testing.assert_allclose(rf.per_data.external_only, rf.per_data.combined, atol=1e-15, rtol=0)

    # Retain only rules with results for all 32 primary starts in the combined
    # regime. B1 is unavailable for one natural and two fixed-36 starts. B0
    # always uses the full map, so it has no fixed-36 counterpart.
    held = pd.read_csv(data_dir / 'static_02.csv', float_precision='round_trip')
    held = held.query("group == 'primary' and scenario == 'combined' and metric == 'risk'")
    assert held.loc[held.policy == 'B1', 'n_available'].tolist() == [31, 30]
    held = held[held.policy != 'B1']
    assert held.n_available.eq(32).all() and held.n_total.eq(32).all()
    np.testing.assert_allclose(held.ppm, held.mean_held * 1000000.0)
    rate = held.pivot(index='policy', columns='scope', values='ppm')
    assert pd.isna(rate.loc['B0', 'fixed36']) and rate.isna().sum().sum() == 1

    fig = plt.figure(figsize=(W / 72, H / 72))
    base = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(H, 0))
    base.axis('off')

    def text(x, y, s, color=NAVY, size=8, bold=False, ha='left', **kw):
        base.text(x, y, s, ha=ha, va='center', color=color, fontsize=size,
                  fontweight='bold' if bold else 'normal', **kw)

    def rule(x, y, x2, y2, color=GRID, width=0.65, **kw):
        base.plot([x, x2], [y, y2], color=color, lw=width, solid_capstyle='butt', **kw)

    # Markers on concentric traces remain legible when the interference
    # has identical effects on the marginal DATA error probability.
    styles = {
        'local_only': dict(color=TEAL, marker='o', ms=3.7, mfc='white', mew=.95, lw=1.00, ls='-'),
        'external_only': dict(color=AMBER, marker='s', ms=3.8, mfc='white', mew=.95, lw=1.25, ls='-'),
        'quiet': dict(color=GREY, marker='o', ms=2.15, mew=0, lw=.80, ls=(0,(2,2))),
        'combined': dict(color=BLUE, marker='s', ms=2.3, mew=0, lw=1.0, ls=(0,(2,2))),
    }

    def channel_panel(metric, y):
        ax = fig.add_axes([39 / W, 1 - (y + 43) / H, 210 / W, 43 / H])
        ax.set(yscale='log', xlim=(2402.7, 2479.4), ylim=(2.9e-05, 2.1))
        ax.set_yticks([0.0001, 0.01, 1], labels=['10⁻⁴', '10⁻²', '1'])
        ax.set_xticks([2410, 2430, 2450, 2470])
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(labelsize=7.45, labelbottom=metric == 'per_ack')
        ax.grid(axis='y', color=GRID, lw=0.55)
        for name, spec in styles.items():
            ax.plot(rf.index, rf[metric][name], **spec)

    text(17, 6, '(a)  DATA at the earbud', size=8.7, bold=True)
    text(17, 66, '(b)  Response at the phone', size=8.7, bold=True)
    text(5.4, 66, 'Packet error probability', size=7.4, ha='center', rotation=90)
    channel_panel('per_data', 14)
    channel_panel('per_ack', 74)
    text(144, 135, 'Channel center frequency (MHz)', ha='center')
    for x, label, k in [(3,'Quiet','quiet'),(55,'External only','external_only'),
                         (133,'Collocated only','local_only'),(219,'Both','combined')]:
        base.plot([x, x + 5, x + 10], [154] * 3, markevery=[1], **styles[k])
        text(x + 14, 154, label, size=7.5)

    # A common scale permits comparison across both choices of channel count.
    # Print the values in aligned columns so close rates are distinguishable.
    rule(259, 2, 259, H - 3)
    text(269, 6, '(c)  Expected deadline misses per million', size=8.7, bold=True)
    text(269, 25, 'Policy', GREY, 7.7, True)
    text(358, 25, 'Static replay', GREY, 7.7, True, 'center')
    for x, label, c, m in [(420, 'Natural', BLUE, 'o'), (468, 'Fixed 36', TEAL, 's')]:
        base.plot([x], [25], marker=m, ms=4.4, mfc=c, mec=c, mew=0.65)
        text(x + 5, 25, label, c, 7.4, True)
    rule(269, 34, W - 2, 34)
    x0, span = (304, 108)

    def xp(v):
        return x0 + span * v / 35
    for i, policy in enumerate(['B0', 'B2', 'B3', 'B4-D', 'B4-T']):
        y = 45 + 22 * i
        if policy == 'B3':
            base.add_patch(Rectangle((267, y - 10), W - 268, 20, ec='none', fc=PALE, zorder=-2))
        text(269, y, policy, BLUE if policy == 'B3' else NAVY, 8.1, policy == 'B3')
        v, w = rate.loc[policy, ['natural', 'fixed36']]
        if np.isfinite(w):
            rule(xp(w), y, xp(v), y, '#8EA4B2', 1.65)
            base.plot([xp(w)], [y], marker='s', ms=4.8, mfc=TEAL, mec='white', mew=0.6)
        base.plot([xp(v)], [y], marker='o', ms=5.25, mfc=BLUE, mec='white', mew=0.6)
        text(455, y, f'{v:.2f}', BLUE, 8.25, policy == 'B3', 'right')
        text(505, y, f'{w:.2f}' if np.isfinite(w) else '—', TEAL, 8.25, policy == 'B3', 'right')
    for t in [0, 10, 20, 30]:
        rule(xp(t), 35, xp(t), 144, GRID, 0.6, zorder=-1)
        text(xp(t), 154, str(t), GREY, 7.55, ha='center')
    rule(x0, 144, x0 + span, 144, GREY, 0.65)
    fig.savefig(out / 'Fig03_Radio.pdf', metadata={'CreationDate': None, 'Title': 'Channel errors and the effect of fixing the channel count'})
    plt.close(fig)


def plot_results(data_dir: Path, out: Path) -> None:
    """Draw Figures 4–7 with shared typesetting and matched comparisons."""
    navy = '#152F44'
    blue = '#005D96'
    teal = '#008275'
    amber = '#B0520D'
    grey = '#526477'
    red = '#AE4024'
    grid = '#D8E0E5'
    light = '#EFF4F7'
    pale = '#E1F1F9'
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
     'axes.labelcolor':navy,'text.color':navy,'xtick.color':grey,'ytick.color':grey,
     'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,
     'axes.edgecolor':grey,'xtick.major.size':2,'ytick.major.size':2,
     'xtick.major.pad':2,'ytick.major.pad':2,'axes.axisbelow':True,
     'svg.fonttype':'path','ps.fonttype':42,'pdf.fonttype':42,'axes.unicode_minus':True,
     'pdf.compression':8,'savefig.facecolor':'white','svg.hashsalt':'AFH-paper-01-VI'})
    wide = 514
    col = 251

    def canvas(w, h):
        fig = plt.figure(figsize=(w / 72, h / 72))
        a = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
        a.axis('off')
        return (fig, a, w, h)

    def tx(x, y, s, c=navy, sz=8.05, b=False, h='left', **kw):
        return a.text(x, y, s, va='center', ha=h, color=c, fontsize=sz, fontweight='bold' if b else 'normal', **kw)

    def mid(x, y, s, c=navy, sz=8.05, b=False, **kw):
        return tx(x, y, s, c, sz, b, 'center', **kw)

    def ln(x1, y1, x2, y2, c=grid, lw=0.65, **kw):
        a.plot([x1, x2], [y1, y2], color=c, lw=lw, solid_capstyle='butt', **kw)

    def rect(x, y, w, h, c):
        a.add_patch(Rectangle((x, y), w, h, fc=c, ec='none', zorder=-5))

    def axes(x, y, w, h):
        return fig.add_axes([x / W, 1 - (y + h) / Y, w / W, h / Y])

    def error(x1, x2, x, y, c, fill=True, sz=4.4):
        ln(x1, y, x2, y, c, 1.05)
        for xend in (x1, x2):
            ln(xend, y - 2.3, xend, y + 2.3, c, 0.92)
        a.plot(x, y, marker='o', ms=sz, mec=c, mew=0.95, mfc=c if fill else 'white', zorder=10)

    def save(name):
        metadata = {'Title': name.replace('_', ' '), 'CreationDate': None}
        fig.savefig(out / (name + '.pdf'), dpi=360, metadata=metadata)
        plt.close(fig)

    def signed(x, p=2):
        return f'{x:+.{p}f}'.replace('-', '−')

    def interval(values):
        x = np.asarray(values)
        assert len(x) == 32
        h = t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
        return (x.mean(), x.mean() - h, x.mean() + h)

    def holm(ps):
        ps = np.array(ps)
        idx = ps.argsort()
        adj = np.zeros(len(ps))
        adj[idx] = np.minimum(1, np.maximum.accumulate(ps[idx] * (len(ps) - np.arange(len(ps)))))
        return adj

    # Fig. 4. The coverage census and the independent replay use distinct denominators.
    cov = read_table(data_dir, 'static_01')
    pair = read_table(data_dir, 'example/primary')
    assert len(pair) == 147 and pair.c0.nunique() == 32 and pair.n_episodes.eq(128).all()
    fig, a, W, Y = canvas(wide, 153)
    tx(1, 6, '(a)  Model coverage', sz=8.7, b=True)
    tx(207, 6, '(b)  Independent errors', amber, 8.7, True)
    tx(374, 6, '(c)  Markov model', blue, 8.7, True)
    ax = axes(33, 20, 105, 108)
    ax.set(xlim=(3, 208), ylim=(78.5, 101.5), xticks=[10, 50, 100, 200], yticks=[80, 85, 90, 95, 100])
    ax.grid(axis='y', color=grid, lw=0.6)
    ax.axvline(50, ls=':', color=grey, lw=0.85)
    ax.set_ylabel('Starts meeting target (%)', fontsize=8, labelpad=2)
    for k, c, m, ls in [('B0', grey, 's', '--'), ('B1', teal, '^', '-.'), ('B2', amber, 'D', ':'), ('B3', blue, 'o', '-')]:
        d = cov[cov.policy == k].sort_values('H')
        vals = d.ref_coverage * 100
        ax.plot(d.H, vals, ls=ls, marker=m, mfc=c, mec='white', mew=0.5, lw=1.35, color=c, ms=4.6)
        # Labels show the value at the highlighted horizon.
        vx = 100 * d[d.H == 50].ref_coverage.iloc[0]
        y = 20 + 108 * (101.5 - vals.iloc[-1]) / 23
        if k == 'B1':
            y += 2.2
        if k == 'B2':
            y -= 1.4
        tx(143, y, k, c, 7.7, True)
        tx(186, y, f'{vx:.2f}', c, 7.65, False, 'right')
    mid(166, 14, 'H = 50', grey, 7.2, True)
    mid(89, 148, 'Horizon H (events)')
    for i, (colname, c) in enumerate([('independent_risk', amber), ('Markov_risk', blue)]):
        xx = 224 + i * 170
        ax = axes(xx, 20, 114, 108)
        lo = 0.004
        hi = 500
        ticks = [0.01, 0.1, 1, 10, 100]
        ax.set(xscale='log', yscale='log', xlim=(lo, hi), ylim=(lo, hi))
        ax.set_xticks(ticks, labels=['0.01', '0.1', '1', '10', '100'])
        ax.set_yticks(ticks, labels=['0.01', '0.1', '1', '10', '100'])
        ax.minorticks_off()
        ax.tick_params(labelsize=7.45)
        ax.grid(color=grid, lw=0.55)
        ax.plot([lo, hi], [lo, hi], color=grey, lw=0.8)
        x = pair.held_risk * 1000000.0
        y = pair[colname] * 1000000.0
        ax.scatter(x, y, s=9, fc=c, ec='white', lw=0.16, alpha=0.77, zorder=5)
        e = abs(x - y).mean()
        ax.text(0.04, 0.93, 'MAE = %.2f' % e, va='top', transform=ax.transAxes, color=c, fontsize=8.05, weight='bold')
        if i == 0:
            ax.set_ylabel('Model estimate', fontsize=8, labelpad=2)
    mid(367, 148, 'Replay estimate (expected misses per million)')
    save('Fig04_Validation')

    # Fig. 5. Channel indices refer to one event. Risk estimates use the entire window.
    fig, a, W, Y = canvas(col, 136)
    w = read_table(data_dir, 'example/window').query('counter==57372').sort_values('bank_row')
    hd = read_table(data_dir, 'example/held').sort_values('map_id', ascending=False)
    tx(1, 6, '(a)  Subevent channels at counter 57,372', sz=8.55, b=True)
    for i, x in enumerate([88, 133, 178, 223]):
        mid(x, 20, f'$s={i}$', grey, 7.9)
        for row, vals in enumerate(w.itertuples()):
            y = 34 + 18 * row
            changed = w[f's{i}'].nunique() > 1
            rect(x - 20, y - 7.9, 40, 15.8, [amber, blue][row] if changed else light)
            mid(x, y, str(getattr(vals, f's{i}')), 'white' if changed else navy, 8.4, True)
    tx(1, 34, 'Full map', navy, 8.1, True)
    tx(1, 52, 'Omit ch. 1', navy, 8.1, True)
    ln(1, 66, 249, 66)
    tx(1, 76, '(b)  50-event window starting at 57,344', sz=8.55, b=True)
    for x, lab in [(97, 'Independent'), (159, 'Markov'), (220, 'Replay')]:
        mid(x, 91, lab, grey, 7.8, True)
    for j, row in enumerate(hd.itertuples()):
        y = 105 + 18 * j
        rect(0, y - 7.8, 250, 15.6, light if j == 0 else pale)
        tx(3, y, ['Full map', 'Omit ch. 1'][j], navy, 8, True)
        for x, val, c in zip([97, 159, 220], [row.independent_risk, row.Markov_risk, row.held_risk], [amber, blue, teal]):
            mid(x, y, f'{val * 1000000.0:.{(2 if j == 0 else 4)}f}', c, 8.1, True)
    save('Fig05_Remapping')

    # Fig. 6. Six means in each profile and paired intervals for the principal comparison.
    s = read_table(data_dir, '21A_sessions')
    fig, a, W, Y = canvas(col, 197)
    tx(1, 6, '(a)  Expected misses per million payloads', sz=8.55, b=True)
    methods = ['B0', 'B1-A', 'B2-A', 'B3-Direct', 'B5-T', 'B5-R']
    profiles = ['S0', 'S1', 'S2']
    deltas = []
    ps = []
    for i, p in enumerate(profiles):
        x = 64 + 63 * i
        mid(x + 29, 21, ['S0 · Both', 'S1 · 12 s', 'S2 · 2 s'][i], grey, 7.9, True)
        data = s[s.profile == p].pivot(index='j', columns='policy', values='risk') * 1000000.0
        delta = data['B5-R'] - data['B2-A']
        deltas.append(interval(delta))
        ps.append(ttest_1samp(delta, 0).pvalue)
        for j, k in enumerate(methods):
            c = {'B2-A': amber, 'B5-R': blue}.get(k, grey)
            y = 35 + j * 13.3
            v = data[k].mean()
            if i == 0:
                if k == 'B5-R':
                    rect(0, y - 6.4, 251, 12.8, pale)
                tx(2, y, k, c, 8, k in ('B5-R', 'B2-A'))
            ln(x, y, x + 30, y, grid, 1)
            ln(x, y, x + 30 * v / 75, y, c, 3.3)
            tx(x + 58, y, f'{v:.2f}', c, 7.9, k in ('B5-R', 'B2-A'), 'right')
    print('Adaptive differences', deltas, 'Holm p', holm(ps))
    ln(0, 112, 251, 112)
    tx(1, 121, '(b)  Paired difference, B5-R − B2-A', sz=8.55, b=True)

    def adaptive_x(v):
        return 25 + (v + 16) * 6.8
    for v in [-16, -8, 0]:
        ln(adaptive_x(v), 130, adaptive_x(v), 179, grey if not v else grid, 0.7, ls='--' if v == 0 else '-')
        mid(adaptive_x(v), 187, str(v).replace('-', '−'), grey, 7.7)
    mid(195, 133, 'Mean [95% CI]', grey, 7.6, True)
    for i, (mu, lo, hi) in enumerate(deltas):
        y = 144 + 14 * i
        tx(2, y, profiles[i], navy, 8, True)
        error(adaptive_x(lo), adaptive_x(hi), adaptive_x(mu), y, blue, hi < 0)
        mid(195, y, f'{mu:.2f} [{lo:.2f}, {hi:.2f}]'.replace('-', '−'), navy, 7.55)
    save('Fig06_Adaptation')

    # Fig. 7. First average 21 paired link differences per independent history.
    z = read_table(data_dir, '23_sessions').query('uid>0 and phase>0').copy()
    cells = read_table(data_dir, '23_cells').query('uid>0 and phase>0')
    sums = read_table(data_dir, '23_summary').query("subset=='new_both'").sort_values('tau_us')
    times = [250, 2000, 8000]
    labs = ['0.25 ms', '2 ms', '8 ms']
    assert len(z) == 3 * 21 * 3 * 32
    for v, row in zip(times, sums.itertuples()):
        d = z[z.tau_us == v].pivot(index=['j', 'uid', 'phase'], columns='policy', values='risk') * 1000000.0
        assert d.shape == (672, 3) and d.notna().all().all()
        block = (d['B5-R'] - d['B2-A']).groupby(level='j').mean()
        np.testing.assert_allclose(interval(block), [row.delta_ppm, row.lo_ppm, row.hi_ppm], atol=1e-10)
        np.testing.assert_allclose(d[['B2-A', 'B5-R']].mean(), [row.b2_risk_ppm, row.b5_risk_ppm], atol=1e-10)
        print(labs[times.index(v)],'difference and interval',np.array(interval(block)).round(5),
              'observed misses',z[z.tau_us==v].groupby('policy').miss_count.sum().to_dict())
    u = read_table(data_dir, '23_mechanism').query('phase>0 and uid>0 and tau_us==2000')
    mech = u.groupby('category')[['frames', 'contribution_ppm']].mean()
    print('Mechanism at 2 ms', mech)
    assert abs(mech.contribution_ppm.sum() - sums.delta_ppm.iloc[1]) < 1e-10
    fig, a, W, Y = canvas(wide, 198)
    tx(1, 6, '(a)  Expected misses per million payloads', sz=8.65, b=True)
    for x, lab, c in [(20, 'B2-A  Independent', amber), (132, 'B5-R  Proposed', blue)]:
        rect(x, 16, 10, 6, c)
        tx(x + 14, 19, lab, c, 8.05, True)
    ln(255, 3, 255, 195)

    def risk_x(v):
        return 47 + v * 7.55
    for v in [0, 5, 10, 15, 20]:
        ln(risk_x(v), 30, risk_x(v), 117, grid, 0.64)
        mid(risk_x(v), 124, str(v), grey, 7.6)
    for i, row in enumerate(sums.itertuples()):
        y = 44 + i * 29
        if i == 1:
            rect(0, y - 14, 249, 28, '#EFF6FA')
        tx(2, y, labs[i], navy, 8.1, i == 1)
        for val, c, yy in [(row.b2_risk_ppm, amber, y - 5.7), (row.b5_risk_ppm, blue, y + 5.7)]:
            ln(risk_x(0), yy, risk_x(val), yy, c, 6.8)
            tx(risk_x(val) + 3.3, yy, f'{val:.3f}', c, 7.8, True)
    ln(0, 131, 248, 131)
    tx(2, 141, 'Paired difference', navy, 8, True)
    tx(108, 141, 'Mean [95% CI]', navy, 8, True)

    def effect_x(v):
        return 44 + 5.2 * (v + 11)

    for i, row in enumerate(sums.itertuples()):
        y = 155 + i * 16
        tx(2, y, labs[i], navy, 7.9, i == 1)
        ln(effect_x(0), y - 7, effect_x(0), y + 7, grey, 0.75, ls='--')
        error(effect_x(row.lo_ppm), effect_x(row.hi_ppm), effect_x(row.delta_ppm), y, blue, row.hi_ppm < 0)
        tx(108, y, f'{row.delta_ppm:.3f}  [{row.lo_ppm:.3f}, {row.hi_ppm:.3f}]'.replace('-', '−'), navy, 7.85, i == 1)
    tx(265, 6, '(b)  B5-R − B2-A for each link at 2 ms', sz=8.65, b=True)
    tx(266, 20, 'Hopping ID', grey, 7.75, True)
    for i, lab in enumerate(['+90°', '+180°', '+270°']):
        mid(349 + i * 65, 20, lab, grey, 8, True)
    c2 = cells.query('tau_us==2000')
    ids = read_table(data_dir, '23_coverage').drop_duplicates('uid').set_index('uid').cid
    for i in range(7):
        y = 36 + i * 17
        tx(267, y, ids[i + 1], navy, 8)
        for p in range(3):
            row = c2[(c2.uid == i + 1) & (c2.phase == p + 1)].iloc[0]
            v = row.delta_ppm
            # One scale, centered at zero, with an explicit sign on each cell.
            h = 349 + p * 65
            col0 = blue if v < 0 else red
            strength = 0.05 + 0.94 * min(abs(v) / 13.1, 1) ** 0.72
            bg = np.ones(3) * (1 - strength) + np.array(to_rgb(col0)) * strength
            rect(h - 32, y - 8, 64, 16, bg)
            lab = signed(v, 4 if abs(v) < 0.01 else 2)
            mid(h, y, lab, 'white' if strength > 0.71 else navy if v < 0 else '#922C14', 7.9, abs(v) >= 1)
    ln(265, 149, 512, 149, grey)
    tx(267, 158, 'Mean', navy, 8, True)
    for p, v in c2.groupby('phase').delta_ppm.mean().items():
        mid(349 + (p - 1) * 65, 158, signed(v), blue if v < 0 else red, 8, True)
    tx(266, 175, '−  Lower risk with B5-R', blue, 7.7, True)
    tx(388, 175, '+  Higher risk with B5-R', red, 7.7, True)
    tx(266, 189, 'Column headings give the reflected-path phase offset.', grey, 7.75)
    save('Fig07_Robustness')


def plot_audio(data_dir: Path, out: Path) -> None:
    """Draw Figure 9 and cross-check the paired LC3 confidence intervals."""
    sessions = read_table(data_dir, '22_audio_sessions')
    paired = read_table(data_dir, '22_audio_paired_summary').set_index(['profile', 'clip', 'left', 'right'])
    profiles = ['S0', 'S1', 'S2']
    clips = {"speech_1272": "Speech 1272", "speech_237": "Speech 237",
             "music_piano": "Piano", "music_band": "Band"}
    policies = ['B0', 'B1-A', 'B2-A', 'B5-R']

    # Within each recording and profile, the 32 independent histories are the units.
    # Excerpts and repeated codec reconstructions reuse the same radio data.
    series = sessions.pivot(index=["profile", "clip", "j"], columns="policy",
                            values="expected")[policies] * 1e6
    assert series.shape == (12 * 32, 4) and series.notna().all().all()
    assert paired.index.is_unique

    def mean_ci(diff):
        assert len(diff) == 32
        half = t.ppf(0.975, 31) * diff.std(ddof=1) / np.sqrt(len(diff))
        return np.array([diff.mean(), diff.mean() - half, diff.mean() + half])

    def holm(p):
        values = np.sort(p)
        return np.minimum(1.0, np.maximum.accumulate(values * np.arange(len(values), 0, -1)))

    records = []
    for profile in profiles:
        for clip in clips:
            block = series.loc[profile, clip]
            means = block.mean()
            tests = {}
            for other in policies[:-1]:
                diff = block['B5-R'] - block[other]
                ci = mean_ci(diff)
                reduction = 1 - means['B5-R'] / means[other]
                reference = paired.loc[profile, clip, 'B5-R', other]
                target = reference[['expected', 'expected_lo', 'expected_hi']].values * 1000000.0
                np.testing.assert_allclose(ci, target, rtol=1e-09, atol=1e-09)
                np.testing.assert_allclose(reduction, reference.expected_reduction, atol=1e-10)
                tests[other] = (ci, reduction, ttest_1samp(diff, 0).pvalue)
            records.append((profile, clip, means, tests))

    for policy in policies[:-1]:
        intervals, reductions, pvalues = zip(*(row[3][policy] for row in records))
        count = sum((ci[2] < 0 for ci in intervals))
        adjusted = int((holm(pvalues) < 0.05).sum())
        print(f"B5-R vs {policy} | reduction {min(reductions):.2%} to {max(reductions):.2%}"
              f" | pointwise {count}/12 | Holm {adjusted}/12")

    navy, grey, amber, blue = ('#152F44', '#526477', '#B0520D', '#005D96')
    grid, light, pale = ('#D8E0E5', '#EFF4F7', '#E1F1F9')
    mpl.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 8})
    width, height = (514, 193)
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis('off')

    def label(x, y, text, color=navy, size=8, bold=False, align='left'):
        ax.text(x, y, text, ha=align, va="center", color=color, fontsize=size,
                fontweight="bold" if bold else "normal")

    def line(x1, y1, x2, y2, color=grid, lw=0.6, style='-'):
        ax.plot([x1, x2], [y1, y2], lw=lw, color=color, ls=style,
                solid_capstyle="butt", zorder=2)

    def band(x, y, w, h, color):
        ax.add_patch(Rectangle((x, y), w, h, ec='none', fc=color, zorder=0))

    def estimate(x, y, lo, hi, color, filled):
        line(lo, y, hi, y, color, 1.05)
        for tip in (lo, hi):
            line(tip, y - 2.15, tip, y + 2.15, color, 0.9)
        ax.plot(x, y, marker="o", ms=4.05, mec=color, mew=.95,
                mfc=color if filled else "white", zorder=4)

    # All four columns use the same zero-based scale. Displayed differences are
    # computed on unrounded matched data, never from the rounded matrix labels.
    label(1, 6, '(a)  Expected transport distortion after LC3 decoding (×10⁶)', size=8.7, bold=True)
    label(348, 6, '(b)  B5-R − B2-A (×10⁶)', size=8.7, bold=True)
    label(2, 20, 'Profile and clip', grey, 7.7, True)
    cols = [(78, 141), (150, 207), (216, 273), (282, 339)]
    colors = [grey, grey, amber, blue]
    for (left, right), policy, color in zip(cols, policies, colors):
        label((left + right) / 2, 20, policy, color, 8.0, True, 'center')

    # Grid is shared by absolute and paired results. The dashed reference is zero.
    dy = 12.3
    top = 27
    bottom = top + 12 * dy
    band(0, top + 4 * dy, width, 4 * dy, light)
    band(278, top, 65, 12 * dy, '#EFF7FB')
    band(278, top + 4 * dy, 65, 4 * dy, pale)

    def fx(v):
        return 349 + (v + 65) * 2.025

    for tick in (-60, -40, -20, 0):
        xx = fx(tick)
        label(xx, 20, str(tick).replace('-', '−'), grey, 7.7, False, 'center')
        line(xx, top, xx, bottom, grey if tick == 0 else grid, .7,
             "--" if tick == 0 else "-")
    for split in (0, 4, 8, 12):
        yy = top + split * dy
        line(0, yy, width, yy, grid, 0.65)

    for i, (profile, clip, means, tests) in enumerate(records):
        yy = top + (i + 0.5) * dy
        if i % 4 == 0:
            label(14, yy + 1.5 * dy, profile, navy, 8.15, True, 'center')
        label(21, yy, clips[clip], size=7.75)
        for (left, right), method, color in zip(cols, policies, colors):
            value = means[method]
            assert 0 <= value <= 150
            line(left, yy, left + 30, yy, grid, 1.0)
            line(left, yy, left + value / 5, yy, color, 3.55)
            label(right, yy, f'{value:.2f}', color, 7.8, method == 'B5-R', 'right')
        mu, lo, hi = tests['B2-A'][0]
        assert -65 < lo < mu < hi < 15
        estimate(fx(mu), yy, fx(lo), fx(hi), blue if hi < 0 else grey, hi < 0)

    label(2, 185, "All bars share a scale from 0 to 150. Lower values indicate less distortion.",
          grey, 7.6)
    for x, text, color, filled in [(302, "95% CI below zero", blue, True),
                                   (404, "95% CI includes zero", grey, False)]:
        estimate(x + 7, 185, x, x + 14, color, filled)
        label(x + 19, 185, text, navy, 7.6)
    fig.savefig(out / "Fig09_Audio.pdf", metadata={
        "CreationDate": None,
        "Title": "Expected LC3 transport distortion and paired change against independent adaptation"})
    plt.close(fig)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory for the eight vector PDFs."
    )
    parser.add_argument(
        "--paper",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Paper_01_AFH checkout (defaults to the parent of publication/).",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run without -O or PYTHONOPTIMIZE so all numerical checks are active.")
    if args.out.exists() or args.out.is_symlink():
        parser.error(f"Output path already exists. Choose an unused directory: {args.out}")
    if not args.paper.is_dir():
        parser.error(f"Cannot find Paper_01_AFH at {args.paper}")

    mpl.use("Agg")
    with TemporaryDirectory(prefix="afh-figures-") as folder:
        data_dir = Path(folder) / "data"
        figures = Path(folder) / "figures"
        figures.mkdir()
        stage_inputs(args.paper, data_dir)
        check_extracts(data_dir)
        verify_results(data_dir)
        for draw in (plot_system, plot_radio, plot_results, plot_audio):
            # Recreate the independent plotting environments of the original scripts.
            with mpl.rc_context():
                mpl.rcdefaults()
                draw(data_dir, figures)
        assert sorted(path.name for path in figures.iterdir()) == list(FIGURES)
        assert all((figures / name).read_bytes().startswith(b"%PDF-") for name in FIGURES)
        copytree(figures, args.out)
    print(f"All checks passed. Wrote {len(FIGURES)} vector PDFs to {args.out}.")


if __name__ == "__main__":
    main()
