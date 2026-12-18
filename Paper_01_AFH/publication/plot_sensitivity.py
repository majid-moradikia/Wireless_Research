"""Draw Figure 8 from the paired Stage 24 and Stage 25 estimates.

In the repository, run from Paper_01_AFH with --out results/generated/fig8.
In the Overleaf source archive the local data folder is used automatically.
"""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DEFAULT = HERE / 'data' / 'matched'
if not DEFAULT.is_dir():
    DEFAULT = HERE.parent / 'results' / 'stage24_25'

INK, BLUE, GREY, RUST = '#152F44', '#005D96', '#526477', '#AB4709'
GRID, WASH = '#CBD9E0', '#EAF3F8'
mpl.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42, 'ps.fonttype': 42,
                     'axes.unicode_minus': True, 'pdf.compression': 8})
CASES = [
    ('nominal', 'Nominal, matched time'),
    ('low_p', 'Assume 5% busy'),
    ('high_p', 'Assume 15% busy'),
    ('short_tau', 'Assume 1 ms'),
    ('long_tau', 'Assume 4 ms'),
    ('switch_current', 'S2, current state'),
    ('switch_delayed', 'S2, state 500 ms old'),
    ('gamma', 'Erlang-2 ON times'),
    ('high_load', 'Known 25% busy'),
    ('fade_error', 'Phase error +15°'),
]


def signed(value):
    return f'{value:+.2f}'.replace('-', '−')


def render(inputs, output):
    """Use a separate labelled linear axis for the large phase-error contrast."""
    paired = pd.read_csv(inputs / 'paired.csv', float_precision='round_trip')
    pairs = paired[paired.comparator == 'B2-M'].set_index('case')
    summary = pd.read_csv(inputs / 'summary.csv', float_precision='round_trip')
    risk = summary.pivot(index='case', columns='policy', values='risk_ppm')
    assert set(pairs.index) == {k for k, _ in CASES} and pairs.index.is_unique
    assert pairs.is_primary.sum() == 1 and pairs.loc['nominal', 'is_primary']
    assert (pairs.n_histories == 32).all() and (pairs.n_cells == 21).all()
    np.testing.assert_allclose(risk['B5-R'] - risk['B2-M'], pairs.delta_ppm.reindex(risk.index))
    assert pairs.p_holm.notna().sum() == 9
    width, height = 514, 209
    fig = plt.figure(figsize=(width / 72, height / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis('off')

    def write(x, y, text, align='left', color=INK, bold=False, size=8):
        ax.text(x, y, text, ha=align, va='center', color=color, fontsize=size,
                fontweight='bold' if bold else 'normal')

    def line(x0, y0, x1, y1, c=GRID, lw=.65):
        ax.plot([x0, x1], [y0, y1], color=c, lw=lw, solid_capstyle='butt', zorder=0)

    def xpos(v, phase):
        if phase:
            return 232 + v * 3.9
        return 232 + (v + 9) * 12

    write(3, 7, 'Condition', bold=True, size=8.5)
    write(166, 7, '(a) Expected misses', 'center', bold=True, size=8.5)
    write(310, 7, '(b) B5-R minus B2-M', 'center', bold=True, size=8.5)
    write(428, 7, 'Difference', 'center', bold=True, size=8.2)
    write(488, 7, 'Δ time', 'center', bold=True, size=8.2)
    write(3, 19, 'External Wi-Fi or link', color=GREY, size=7.6)
    write(148, 19, 'B2-M', 'right', GREY, True)
    write(200, 19, 'B5-R', 'right', BLUE, True)
    write(310, 19, 'Paired mean and 95% interval', 'center', GREY, size=7.6)
    write(428, 19, 'per million', 'center', GREY, size=7.6)
    write(488, 19, 'points', 'center', GREY, size=7.6)
    line(1, 26, 513, 26, INK, .75)
    for i in range(9):
        y = 34.5 + 13.8 * i
        if i % 2 == 0:
            ax.add_patch(Rectangle((1, y - 6.9), 512, 13.8,
                                   fc=WASH if i == 0 else '#F3F6F8', ec='none', zorder=-1))
    for phase, ticks, ymin, ymax in [(False, [-9, -6, -3, 0, 4], 27, 152),
                                    (True, [0, 10, 20, 30, 40], 180, 195)]:
        for v in ticks:
            xx = xpos(v, phase)
            line(xx, ymin, xx, ymax, GREY if v == 0 else GRID, .85 if v == 0 else .5)
            write(xx, ymax + 6.5, str(v).replace('-', '−'), 'center', GREY, size=7.5)
        line(232, ymax, 388, ymax, GREY)
    line(1, 166, 513, 166)
    write(3, 173.5, 'Propagation mismatch', bold=True)
    write(310, 173.5, 'Separate scale for phase error', 'center', GREY, size=7.5)
    for i, (key, label) in enumerate(CASES):
        phase = key == 'fade_error'
        y = 187 if phase else 34.5 + 13.8 * i
        r = pairs.loc[key]
        lo, mid, hi = [xpos(v, phase) for v in (r.lo_ppm, r.delta_ppm, r.hi_ppm)]
        assert 232 <= lo <= mid <= hi <= 388
        strong = r.p_holm < .05
        color = (BLUE if r.delta_ppm < 0 else RUST) if strong else INK
        write(3, y, label, bold=i == 0, size=7.7)
        for policy, x in [('B2-M', 148), ('B5-R', 200)]:
            write(x, y, f'{risk.loc[key, policy]:.2f}', 'right', GREY if policy == 'B2-M' else BLUE)
        line(lo, y, hi, y, color, 1.1)
        for x in (lo, hi):
            line(x, y-2.4, x, y+2.4, color, .9)
        ax.plot(mid, y, 'D' if i == 0 else 'o', ms=4.4, mec=color, mew=1.05,
                mfc=color if strong else 'white')
        write(445, y, signed(r.delta_ppm), 'right', color, bool(strong))
        delta = r.delta_frac36_pp
        write(506, y, signed(delta) if abs(delta) >= .005 else f'{delta:+.3f}'.replace('-', '−'), 'right', GREY)
    output.mkdir(exist_ok=True, parents=True)
    for ext in ['pdf', 'png']:
        fig.savefig(output / ('Fig08_Sensitivity.' + ext), dpi=340,
                    metadata={'Title': 'Delivery risk and time with one channel excluded'})
    plt.close(fig)


if __name__ == '__main__':
    cli = ArgumentParser(description=__doc__)
    cli.add_argument('--data', type=Path, default=DEFAULT)
    cli.add_argument('--out', type=Path, default=HERE / 'figures')
    opts = cli.parse_args()
    render(opts.data, opts.out)
