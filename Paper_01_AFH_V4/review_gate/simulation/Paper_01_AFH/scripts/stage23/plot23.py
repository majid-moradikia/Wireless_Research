"""Stage 23 figure. Usage: python plot23.py TABLE_DIRECTORY [--out FIGURE_DIRECTORY].

Negative values in (a) mean lower expected miss risk for B5-R. Positive values
in (b) mean more time on a reduced map. Each symbol represents one tested
identifier/phase combination averaged over 32 histories. The error bars use
the same 32 paired histories after averaging across combinations within each
history. They do not represent uncertainty over a population of channels.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from afh.metrics import interval


def _points(table):
    # Equal event durations. Both policies start on all 37 channels.
    return np.column_stack([table.delta_ppm, (table.b5_frames_K36 - table.b2_frames_K36) / 60.0])


def _spread(x, width):
    """Displace nearby dots vertically for visibility. Horizontal data never change."""
    xy = []
    offsets = [0] + [sign * n for n in range(1, 11) for sign in (1, -1)]
    for value in sorted(x):
        used = {i for other, i in xy if abs(value - other) < 0.014 * width}
        xy.append((value, next(i for i in offsets if i not in used)))
    return np.array(xy).T


def draw(folder):
    """Return a two-panel figure for the 7 × 3 new combinations only."""
    folder = Path(folder)
    cells = pd.read_csv(folder / "23_cells.csv", float_precision="round_trip")
    blocks = pd.read_csv(folder / "23_blocks.csv", float_precision="round_trip")
    cells = cells.loc[(cells.uid > 0) & (cells.phase > 0)]
    blocks = blocks.loc[blocks.subset.eq("new_both")]
    taus = (250, 2000, 8000)
    for table, keys, axes in [
        (cells, ["tau_us", "uid", "phase"], [taus, range(1, 8), range(1, 4)]),
        (blocks, ["tau_us", "j"], [taus, range(32)]),
    ]:
        index = pd.MultiIndex.from_frame(table[keys]).sort_values()
        if not index.equals(pd.MultiIndex.from_product(axes)) or not np.isfinite(_points(table)).all():
            raise ValueError("Expected complete and finite Stage 23 tables for the new combinations")
    dots, stats = [], []
    for tau in taus:
        dots.append(_points(cells.loc[cells.tau_us.eq(tau)]))
        paired = _points(blocks.loc[blocks.tau_us.eq(tau)])
        stats.append([interval(column) for column in paired.T])
        np.testing.assert_allclose(dots[-1].mean(0), paired.mean(0), rtol=1e-11, atol=1e-10)
    dots, stats = np.asarray(dots), np.asarray(stats)

    ink, blue, gray = "#203142", "#075C9C", "#697C8F"
    style = {"font.family": "DejaVu Sans", "font.size": 8, "text.color": ink,
             "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink}
    with plt.rc_context(style):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.16, 3.62), dpi=130)
        fig.subplots_adjust(left=0.144, right=0.974, wspace=0.16, bottom=0.165, top=0.814)
        axes[0].set_yticks([2, 1, 0], ["0.25 ms", "2 ms", "8 ms"])
        axes[0].set_ylabel("External Wi-Fi correlation time", labelpad=7)
        labels = [("(a)  Receiver deadline misses", "Expected misses per million payloads"),
                  ("(b)  Time using 36 channels", "Percentage points")]
        for k, (ax, (title, label)) in enumerate(zip(axes, labels)):
            ax.set_title(title, fontsize=9, weight="bold", pad=6)
            ax.set_xlabel(label, labelpad=3)
            ax.spines[["top", "left", "right"]].set_visible(False)
            ax.spines["bottom"].set_color("#8E9CA8")
            ax.tick_params(axis="y", length=0, pad=6)
            ax.tick_params(axis="x", length=2.5, pad=3)
            ax.set_ylim(-0.5, 2.5)
            limits = np.r_[0., dots[:, :, k].ravel(), stats[:, k].ravel()]
            low, high = limits.min(), limits.max()
            width = high - low if high > low else 1.
            ax.set_xlim(low - 0.08 * width, high + 0.08 * width)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
            ax.axhspan(0.5, 1.5, color="#EAF2F8", zorder=-3)
            ax.grid(axis="x", color="#D8E0E8", lw=0.45, zorder=-1)
            ax.axvline(0, color=ink, lw=0.85, ls=(0, (3, 2)), zorder=2)
            for i, y in enumerate((2, 1, 0)):
                values, offsets = _spread(dots[i, :, k], width)
                ax.scatter(values, y + 0.11 + offsets * 0.032, s=2.9, c=gray, lw=0, zorder=3)
                mu, lo, hi = stats[i, k]
                ax.errorbar(mu, y - 0.33, xerr=[[mu - lo], [hi - mu]], fmt="D", color=blue,
                            ms=3.7, lw=1.3, capsize=2.5, capthick=1.1, zorder=4)
        fig.text(0.024, 0.949, "B5-R minus B2-A", fontsize=9, weight="bold", va="center")
        legend = [Line2D([], [], color=gray, ls="none", marker="o", ms=3),
                  Line2D([], [], color=blue, lw=1.2, marker="D", ms=3.5)]
        fig.legend(legend, ["21 identifier–phase pairs", "Mean and pointwise 95% CI · 32 paired histories"],
                   loc="center right", bbox_to_anchor=(0.99, 0.949), ncol=2, fontsize=7.8,
                   frameon=False, handletextpad=0.5, columnspacing=1.3, handlelength=1.6)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.folder
    paths = [out / f"23_robustness.{ext}" for ext in ("svg", "png")]
    if any(p.exists() for p in paths):
        raise FileExistsError("Use a new figure directory to preserve existing outputs")
    fig = draw(args.folder)
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"svg.hashsalt": "paper01_stage23", "svg.fonttype": "path"}):
        for path in paths:
            with path.open("xb") as stream:
                fig.savefig(stream, format=path.suffix[1:], dpi=450, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
