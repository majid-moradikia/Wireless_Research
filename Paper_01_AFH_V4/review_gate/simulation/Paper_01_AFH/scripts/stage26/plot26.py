"""Rebuild the Stage 26 figure from three saved tables, without running a simulation."""

from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

TAUS = (250, 2000, 8000)
POLICIES = ("B2-A", "B2-M", "B5-R")
COLORS = ("#2467ac", "#b14c18", "#007565")
INK, MUTED, RULE = "#16334b", "#40596d", "#c8d6df"
STYLE = {
    "font.family": "DejaVu Sans", "font.size": 8, "text.color": INK,
    "xtick.color": MUTED, "pdf.fonttype": 42, "figure.facecolor": "white",
    "savefig.bbox": None, "text.usetex": False,
}


def _tables(folder):
    def read(name):
        return pd.read_csv(Path(folder) / (name + ".csv"), float_precision="round_trip")

    absolute = read("summary").set_index(["tau_us", "policy"], verify_integrity=True)
    pairs = read("paired")
    effect = pairs.loc[pairs.comparator == "B2-M"].set_index("tau_us", verify_integrity=True)
    balance = read("matched_balance").set_index("tau_us", verify_integrity=True)
    if set(absolute.index) != {(tau, p) for tau in TAUS for p in POLICIES}:
        raise ValueError("Expected three policies at each of the three persistence levels")
    if set(effect.index) != set(TAUS) or set(balance.index) != set(TAUS):
        raise ValueError("Missing or unexpected persistence levels")
    if absolute.n_histories.nunique() != 1 or absolute.n_histories.iloc[0] not in (2, 32):
        raise ValueError("Unexpected number of paired histories")
    return absolute, effect.loc[list(TAUS)], balance


def _signed(x):
    """Show signs even when a tiny nonzero estimate would otherwise round to zero."""
    if x == 0:
        return "0.000"
    return (f"{x:+.3f}" if abs(x) >= 0.0005 else f"{x:+.1g}").replace("-", "−")


def _axis(fig, left, width):
    ax = fig.add_axes([left, .478, width, .390])
    ax.set_ylim(-.5, 2.5)
    ax.set_yticks([])
    ax.spines[["left", "right", "top"]].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.tick_params(axis="x", length=2.5, width=.65, pad=3)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dbe4ea", linewidth=.55)
    for y in (.5, 1.5):
        ax.axhline(y, color=RULE, lw=.55)
    return ax


def _risks(fig, absolute, effect, smoke):
    fig.text(.018, .947, "(a)  Expected deadline misses", weight="bold", size=9.5)
    fig.text(.018, .895, "Per million payloads by external Wi-Fi correlation time", color=MUTED)
    fig.text(.586, .947, "(b)  B5-R minus B2-M per million", weight="bold", size=9.5)
    fig.text(.586, .895, "Pointwise 95% CI · negative favors B5-R", color=MUTED)
    rate = _axis(fig, .208, .252)
    diff = _axis(fig, .586, .382)
    # Absolute rates start at zero. The contrast axis includes zero and both CI ends.
    rate.set_xlim(0, 1.08 * max(1., absolute.risk_ppm.max()))
    left, right = min(effect.lo_ppm.min(), 0.), max(effect.hi_ppm.max(), 0.)
    pad = .12 * (right - left) if right > left else 1.
    diff.set_xlim(left - pad, right + pad)
    diff.axvline(0, color=INK, lw=1.05, ls=(0, (3, 2)))
    for y, tau in zip((2, 1, 0), TAUS):
        source = "smoke" if smoke else ("Stage 24" if tau == 2000 else "new")
        center = .478 + (y + .5) * .130
        fig.text(.018, center + .018, f"{tau / 1000:g} ms", va="center", weight="bold")
        fig.text(.018, center - .018, source, va="center", color=MUTED)
        # Separate rows keep coincident estimates and all three direct labels visible.
        for i, name in enumerate(POLICIES):
            row = y + (1 - i) * .28
            risk = absolute.at[(tau, name), "risk_ppm"]
            rate.text(-.055, row, name, ha="right", va="center", color=COLORS[i],
                      transform=rate.get_yaxis_transform())
            rate.hlines(row, 0, risk, color=COLORS[i], lw=1.35)
            rate.plot(risk, row, marker=("o", "s", "D")[i], color=COLORS[i], ms=4, clip_on=False)
            rate.text(1.35, row, f"{risk:.3f}", ha="right", va="center",
                      transform=rate.get_yaxis_transform())
        mu, lo, hi = (effect.at[tau, field] for field in ("delta_ppm", "lo_ppm", "hi_ppm"))
        diff.errorbar(mu, y + .15, xerr=[[mu - lo], [hi - mu]], fmt="D", ms=4.2,
                      lw=1.45, color=INK, capsize=3.5, capthick=1.15)
        diff.text(.5, y - .19, f"{_signed(mu)}  [{_signed(lo)}, {_signed(hi)}]",
                  transform=diff.get_yaxis_transform(), va="center", ha="center",
                  bbox=dict(facecolor="white", edgecolor="none", pad=1.2))


def _costs(fig, absolute, balance, n):
    fig.text(.018, .367, "(c)  Calibration and map use", weight="bold", size=9.5)
    fig.text(.978, .367, "Match if the absolute time gap is at most 1 percentage point",
             ha="right", color=MUTED)
    # Column groups use the same order, colors and policy names as panel (a).
    columns = (.066, .170, .273, .359, .445, .554, .649, .752, .840, .928)
    headers = ("Wi-Fi τ", "B2-M λ", *POLICIES, "Gap (pp)", "Match", *POLICIES)
    for x, label in ((.359, "Time on 36 channels (%)"), (.840, "Map changes per minute")):
        fig.text(x, .304, label, ha="center", weight="bold")
    for x, label in zip(columns, headers):
        color = COLORS[POLICIES.index(label)] if label in POLICIES else INK
        fig.text(x, .249, label, ha="center", color=color, weight="bold")
    for x0, x1, y in ((.228, .488, .285), (.706, .975, .285), (.018, .978, .230),
                      (.018, .978, .076)):
        fig.add_artist(Line2D((x0, x1), (y, y), transform=fig.transFigure, color=RULE, lw=.7))
    for y, tau in zip((.191, .141, .091), TAUS):
        gap = balance.at[tau, "delta_frac36_pp"]
        matched = balance.at[tau, "matched"]
        if not isinstance(matched, (bool, np.bool_)):
            raise ValueError("Expected a boolean match indicator")
        data = absolute.loc[tau].loc[list(POLICIES)]
        cells = (f"{tau / 1000:g} ms", f"{balance.at[tau, 'factor']:.2f}",
                 *(f"{100 * v:.3f}" for v in data.frac36), _signed(gap),
                 "Yes" if matched else "NO", *(f"{v:.2f}" for v in data.changes))
        for x, value in zip(columns, cells):
            fig.text(x, y, value, ha="center", color="#a72857" if value == "NO" else INK,
                     weight="bold" if value == "NO" else "normal")
    label = "2 ms from Stage 24." if n == 32 else "Smoke test only."
    fig.text(.018, .025, f"{label}  λ scales the B2-M threshold.  Gap = B5-R minus B2-M.  "
             f"Intervals use {n} paired histories.", color=MUTED)


def make_figure(folder):
    """Return the print-width figure from saved CSVs. Does not write any files."""
    absolute, effect, balance = _tables(folder)
    n = int(absolute.n_histories.iloc[0])
    with rc_context(STYLE):
        fig = Figure(figsize=(7.16, 4.72), dpi=140)
        _risks(fig, absolute, effect, n == 2)
        _costs(fig, absolute, balance, n)
    return fig


def save(folder):
    """Write both new figures once, with embedded TrueType text in the vector PDF."""
    stem = Path(folder) / "26_matched_persistence"
    png, pdf = stem.with_suffix(".png"), stem.with_suffix(".pdf")
    if png.exists() or pdf.exists():
        raise FileExistsError("Choose a fresh Stage 26 output directory")
    with rc_context(STYLE):
        fig = make_figure(folder)
        fig.savefig(png, dpi=360)
        fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
