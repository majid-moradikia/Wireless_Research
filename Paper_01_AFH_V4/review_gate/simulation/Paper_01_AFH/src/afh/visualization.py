"""Provisional publication series for notebooks 00 and 06.

A panel is constructed from its own exportable data frame. Forecasts, held
trajectory expectations and observed packet counts use distinct labels.
"""

import hashlib
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .metrics import interval, paired

INK, BLUE, TEAL, ORANGE, PURPLE = "#16334b", "#2467ac", "#007565", "#b14c18", "#734997"
COLORS = [INK, ORANGE, BLUE, TEAL, PURPLE, "#a72857"]
PROFILE = ["S0", "S1", "S2"]
CONTENT = ["speech_1272", "speech_237", "music_piano", "music_band"]
LABELS = ["Speech 1272", "Speech 237", "Piano", "Band"]
STYLE = {
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.titleweight": "bold",
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "legend.frameon": False,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "figure.facecolor": "white",
    "svg.hashsalt": "paper01-v1",
}

# Source names also identify stages. All studies use the versioned reference
# configuration. A full-mode export reads the original drivers' new tables.
CATALOG = {
    "system_01": ("20_validation", "Signal path and delayed control", "one modeled event", "µs and events"),
    "static_01": (
        "20B_coverage",
        "Common Markov screen over the full counter cycle",
        "65,536 circular starts",
        "pass fraction",
    ),
    "static_02": (
        "20C_held_policy_summary",
        "Held risk under combined interference",
        "available primary starts",
        "conditional misses per million",
    ),
    "static_03": (
        "20C_held_paired_summary",
        "Changing the objective at fixed K = 36",
        "matched primary starts",
        "left minus B3 per payload",
    ),
    "static_04": (
        "20C_calibration_summary",
        "Sensitivity of frozen Markov forecasts",
        "unique forward cases within stratum",
        "absolute change per million",
    ),
    "dynamic_01": (
        "21A_sessions",
        "Conditional deadline risk across 60 s sessions",
        "32 base histories",
        "conditional misses per million",
    ),
    "dynamic_02": (
        "21A_sessions",
        "Effect of the recovery guard",
        "32 matched histories",
        "changes per minute and active channels",
    ),
    "audio_01": (
        "22_audio_summary",
        "Expected transport distortion by content",
        "32 histories, 28 blocks each",
        "D × 10⁶",
    ),
    "audio_02": (
        "22_audio_paired_summary",
        "Paired transport error relative to B2-A",
        "32 matched histories",
        "B5-R minus B2-A, D × 10⁶",
    ),
    "audio_03": (
        "22_prob_summary",
        "Adjacent losses under the frozen paths",
        "896 blocks per profile and method",
        "expected pairs per billion blocks",
    ),
}


def series(ctx, key: str) -> pd.DataFrame:
    """Select a documented study population and units. Example: series(ctx,'audio_01')."""
    df = ctx.table(CATALOG[key][0])
    if key == "system_01":
        if not df.status.eq("PASS").all():
            raise ValueError("Unverified timing checks")
        ble = ctx.config("pilot")["ble"]
        return pd.DataFrame(
            {
                "subevent": np.arange(4),
                "data_start_us": np.arange(4) * ble["subevent_spacing_us"],
                "ack_start_us": np.arange(4) * ble["subevent_spacing_us"] + ble["ack_offset_us"],
                "deadline_us": ble["transport_deadline_us"],
                "payload_bytes": ble["audio_reference"]["payload_bytes"],
            }
        )
    if key == "static_01":
        return df.query("scenario=='combined' and scope=='natural'")[
            ["policy", "H", "n_start", "n_ref_pass", "ref_coverage", "n_none"]
        ].copy()
    if key == "static_02":
        return df.query("group=='primary' and scenario=='combined' and metric=='risk'").assign(
            ppm=lambda x: x.mean_held * 1e6
        )
    if key == "static_03":
        return df.query(
            "group=='primary' and scenario=='combined' and scope=='fixed36' and "
            "comparison in ['B4-T-B3','B4-D-B3'] and metric in ['risk','data','dup']"
        ).copy()
    if key == "static_04":
        return df.query("model=='Markov' and from_paths==512").assign(ppm=lambda x: x.max_abs_risk * 1e6)
    if key == "dynamic_01":
        rows = []
        for (s, p), group in df.groupby(["profile", "policy"], sort=False):
            if sorted(group.j) != list(range(32)):
                raise ValueError("Expected 32 independent sessions")
            m, lo, hi = interval(group.risk * 1e6)
            rows.append(
                dict(profile=s, policy=p, ppm=m, low=lo, high=hi, actual_misses=int(group.miss_count.sum()))
            )
        return pd.DataFrame(rows)
    if key == "dynamic_02":
        return pd.DataFrame(
            [
                dict(profile=s, metric=k, **paired(df[df.profile == s], k, "B5-R", "B3-Direct"))
                for k in ["changes", "mean_K"]
                for s in PROFILE
            ]
        )
    if key == "audio_01":
        return df[
            ["profile", "clip", "policy", "expected", "expected_lo", "expected_hi", "realized", "mc_se"]
        ].copy()
    if key == "audio_02":
        return df.query("left=='B5-R' and right=='B2-A'")[
            ["profile", "clip", "expected", "expected_lo", "expected_hi", "mc_se"]
        ].copy()
    return df.query("policy in ['B2-A','B5-R']")[
        ["profile", "policy", "expected_adjacent", "p2adj", "multi_blocks"]
    ].copy()


def architecture(cfg: dict):
    """Draw the fixed payload, RF, delivery and map paths from the pilot configuration."""
    ble = cfg["ble"]
    fig, ax = plt.subplots(figsize=(10.4, 4.3))
    ax.set(xlim=(0, 10), ylim=(0, 4.4))
    ax.axis("off")
    ax.text(0.1, 4.04, "One payload per event", weight="bold", fontsize=15, color=INK)
    ax.text(9.9, 4.04, "10 ms interval    /    4 ms delivery deadline", ha="right", color=BLUE)

    def node(x, y, title, detail, color=BLUE):
        ax.add_patch(
            FancyBboxPatch(
                (x - 0.86, y - 0.47),
                1.72,
                0.94,
                boxstyle="round,pad=0.04,rounding_size=.09",
                fc=color,
                ec="none",
            )
        )
        ax.text(x, y + 0.13, title, fontsize=10, color="white", weight="bold", ha="center", va="center")
        ax.text(x, y - 0.19, detail, fontsize=8.5, color="white", ha="center", va="center")

    def arrow(x, y, u, v):
        ax.annotate(
            "",
            xy=(u, v),
            xytext=(x, y),
            arrowprops={
                "arrowstyle": "-|>",
                "color": INK,
                "shrinkA": 0,
                "shrinkB": 0,
                "lw": 1.3,
                "mutation_scale": 10,
            },
        )

    nodes = [
        ("PCM input", "16 kHz mono"),
        ("Native LC3", f"{ble['audio_reference']['payload_bytes']} bytes"),
        ("CIS / CSA #2", f"{ble['nse']} planned hops"),
        ("Radio path", "DATA and ACK"),
        ("Receiver", "Decode or PLC"),
    ]
    for i, (name, detail) in enumerate(nodes):
        node(1 + i * 2, 3, name, detail, TEAL if i == 4 else INK)
        if i:
            arrow(2 * i - 0.09, 3, 2 * i + 0.09, 3)
    node(1, 0.99, "Statistics", "Current regime")
    node(3, 0.99, "AFH decision", "50-event forecast")
    node(5, 0.99, "Joint activation", "5 events later")
    node(7, 0.99, "Interference", "External + local", ORANGE)
    node(9, 0.99, "Error energy", "vs clean LC3", TEAL)
    arrow(1.91, 0.99, 2.09, 0.99)
    arrow(3.91, 0.99, 4.09, 0.99)
    arrow(5, 1.52, 5, 2.48)
    arrow(7, 1.52, 7, 2.48)
    arrow(9, 2.48, 9, 1.52)
    ax.text(0.1, 1.94, "Counter and incumbent map enter the next assessment.", fontsize=8.5)
    ax.text(
        0.1,
        0.05,
        "The receiver accepts the first valid DATA. Missing confirmation alone never invokes concealment.",
        fontsize=9,
    )
    fig.tight_layout(pad=0.6)
    return fig


def _panels(title, caption, count=1, height=4.2):
    fig, axes = plt.subplots(1, count, figsize=(10.2, height), squeeze=False)
    fig.subplots_adjust(left=0.091, right=0.977, bottom=0.245, top=0.74, wspace=0.36)
    fig.text(0.026, 0.922, title, weight="bold", fontsize=15)
    fig.text(0.027, 0.041, caption, fontsize=8.4, color="#40596d")
    for ax in axes[0]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe4ea", lw=0.8)
    return fig, axes[0]


def _legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.078),
        ncol=len(handles),
        handlelength=1.8,
        columnspacing=2,
    )


def _points(ax, x, y, lo, hi, index, label):
    ax.errorbar(
        x,
        y,
        yerr=[y - lo, hi - y],
        color=COLORS[index],
        fmt=["o", "s", "^", "D", "v", "P"][index],
        capsize=3,
        markersize=5,
        elinewidth=1.2,
        label=label,
    )


def panel(ctx, key: str, df: pd.DataFrame):
    """Draw one stable figure from its supplied series, with explicit denominators."""
    with plt.rc_context(STYLE):
        title = CATALOG[key][1]
        if key == "system_01":
            return architecture(ctx.config("pilot"))
        if key == "static_01":
            fig, (ax,) = _panels(
                title,
                "Combined case · Natural cardinality · 65,536 overlapping starts per horizon. Unavailable starts remain in the denominator.",
            )
            for i, (name, g) in enumerate(df.groupby("policy", sort=False)):
                g = g.sort_values("H")
                ax.plot(
                    g.H,
                    g.ref_coverage,
                    marker=["o", "s", "^", "D", "+"][i],
                    ms=7,
                    linestyle=["-", "--", "-.", "-", ":"][i],
                    lw=1.7,
                    color=COLORS[i],
                    label=name,
                )
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set(xticks=[10, 50, 100, 200], xlabel="Horizon (events)", ylabel="Starts passing screen")
            _legend(fig, ax)
        elif key == "static_02":
            fig, (ax,) = _panels(
                title,
                "Mean across available primary starts · 128 episodes per start. Natural B1 has 31 available starts. The empty fixed B0 position is intentional.",
            )
            methods = ["B0", "B1", "B2", "B3", "B4-D", "B4-T"]
            for i, scope in enumerate(["natural", "fixed36"]):
                g = df[df.scope == scope].set_index("policy").reindex(methods)
                ax.bar(
                    np.arange(6) + (i - 0.5) * 0.34,
                    g.ppm,
                    width=0.32,
                    color=[BLUE, TEAL][i],
                    label=scope,
                    hatch=["", "//"][i],
                    edgecolor="white",
                )
            ax.set(xticks=range(6), xticklabels=methods, ylabel="Misses per million")
            _legend(fig, ax)
        elif key == "static_03":
            fig, axes = _panels(
                title,
                "Combined case · Mean paired difference across primary starts. Higher risk and lower traffic can occur together.",
                3,
            )
            for ax, k, label, scale in zip(
                axes,
                ["risk", "data", "dup"],
                ["Misses / million", "DATA / payload", "Duplicates / payload"],
                [1e6, 1, 1],
            ):
                g = df[df.metric == k].set_index("comparison").loc[["B4-D-B3", "B4-T-B3"]]
                ax.bar([0, 1], g.mean_delta * scale, width=0.52, color=[BLUE, ORANGE])
                ax.axhline(0, color=INK, lw=0.9)
                ax.set(xticks=[0, 1], xticklabels=["B4-D − B3", "B4-T − B3"], title=label)
        elif key == "static_04":
            fig, (ax,) = _panels(
                title,
                "Maximum absolute shift from 512 paths per boundary pair · Diagnostic strata are selected cases. No map was reselected.",
            )
            for i, (k, g) in enumerate(df.groupby("to_paths")):
                d = g.set_index("stratum").loc[["primary", "low", "middle", "high"]]
                ax.bar(
                    np.arange(4) + (i - 0.5) * 0.34,
                    d.ppm,
                    width=0.32,
                    color=[TEAL, BLUE][i],
                    label=f"{k:,} paths",
                    hatch=["", "//"][i],
                    edgecolor="white",
                )
            ax.set(
                xticks=range(4),
                xticklabels=["Primary", "Targeted low", "Targeted middle", "Targeted high"],
                ylabel="Shift per million",
            )
            _legend(fig, ax)
        elif key == "dynamic_01":
            fig, (ax,) = _panels(
                title,
                "Mean and pointwise 95% t interval over 32 base histories · 6,000 events per session. Profiles differ in exposure.",
            )
            for i, (policy, g) in enumerate(df.groupby("policy", sort=False)):
                g = g.set_index("profile").loc[PROFILE]
                _points(ax, np.arange(3) + (i - 2.5) * 0.095, g.ppm, g.low, g.high, i, policy)
            ax.set(
                xticks=range(3),
                xticklabels=["S0   Stationary", "S1   Slow", "S2   Fast"],
                ylabel="Misses per million",
                ylim=(0, None),
            )
            _legend(fig, ax)
        elif key == "dynamic_02":
            fig, axes = _panels(
                title,
                "B5-R minus B3-Direct · Each point is a mean difference over 32 paired 60 s sessions. Bars are pointwise 95% t intervals.",
                2,
            )
            for ax, (metric, label) in zip(
                axes, [("changes", "Map changes per minute"), ("mean_K", "Mean active channel count")]
            ):
                g = df[df.metric == metric]
                _points(ax, np.arange(3), g["mean"], g.low, g.high, 3, "B5-R")
                ax.axhline(0, color=INK, lw=1)
                ax.set(xticks=range(3), xticklabels=PROFILE, xlim=(-0.5, 2.5), title=label)
        elif key in ("audio_01", "audio_02"):
            contrast = key == "audio_02"
            note = (
                "B5-R minus B2-A · Zero means equal expected distortion."
                if contrast
                else "Error energy relative to clean LC3 · Lower is better."
            )
            fig, axes = _panels(
                title, note + " Pointwise 95% t intervals use 32 matched histories per profile.", 3, 4.7
            )
            for j, (ax, s) in enumerate(zip(axes, PROFILE)):
                g = df[df.profile == s]
                groups = [("Δ", g)] if contrast else g.groupby("policy", sort=False)
                for i, (policy, d) in enumerate(groups):
                    d = d.set_index("clip").loc[CONTENT]
                    _points(
                        ax,
                        np.arange(4) + (0 if contrast else (i - 1.5) * 0.16),
                        d.expected * 1e6,
                        d.expected_lo * 1e6,
                        d.expected_hi * 1e6,
                        3 if contrast else i,
                        policy,
                    )
                ax.axhline(0, color=INK, lw=0.8)
                ax.set(
                    xticks=range(4),
                    xticklabels=["1272", "237", "Piano", "Band"],
                    title=s,
                    xlim=(-0.5, 3.5),
                    ylabel=("ΔD × 10⁶" if contrast else "D × 10⁶") if not j else "",
                )
            ymin = min(ax.get_ylim()[0] for ax in axes)
            ymax = max(ax.get_ylim()[1] for ax in axes)
            for ax in axes:
                ax.set_ylim(ymin, ymax)
            if not contrast:
                _legend(fig, axes[0])
        else:
            fig, (ax,) = _panels(
                title,
                "Expected adjacent pairs count overlapping pairs inside 208-frame blocks. All observed losses were isolated.",
            )
            for i, (policy, g) in enumerate(df.groupby("policy", sort=False)):
                g = g.set_index("profile").loc[PROFILE]
                ax.bar(
                    np.arange(3) + (i - 0.5) * 0.34,
                    g.expected_adjacent * 1e9,
                    width=0.32,
                    color=[BLUE, ORANGE][i],
                    label=policy,
                    hatch=["", "//"][i],
                    edgecolor="white",
                )
            ax.set(xticks=range(3), xticklabels=PROFILE, ylabel="Pairs / billion blocks")
            _legend(fig, ax)
        return fig


def export(ctx, dest: Path) -> pd.DataFrame:
    """Export linked vector, raster and CSV series into a new directory only.

    Figure metadata identify input hashes, units and population. Recomputations
    never modify a checked figure, including when their destination is misspelled.
    """
    dest = dest.resolve()
    frozen = (ctx.root / "results/reference").resolve()
    if dest == frozen or frozen in dest.parents:
        raise ValueError("Choose a generated directory outside results/reference")
    dest.mkdir(parents=True, exist_ok=False)
    rows = []
    for key, (source, title, unit, metric) in CATALOG.items():
        frame = series(ctx, key)
        fig = panel(ctx, key, frame)
        frame.to_csv(dest / f"{key}.csv", index=False, float_format="%.17g")
        for fmt in ("png", "svg", "pdf"):
            with plt.rc_context(STYLE):
                fig.savefig(
                    dest / f"{key}.{fmt}",
                    dpi=300,
                    bbox_inches="tight",
                    pad_inches=0.12,
                    metadata={"Creator": "Paper 01"} if fmt != "png" else {"Software": "Paper 01"},
                )
        plt.close(fig)
        rows.append(
            dict(
                id=key,
                stage=source.split("_")[0],
                population=unit,
                metric=metric,
                title=title,
                input=source + ".csv",
                input_sha256=hashlib.sha256(ctx.table_path(source).read_bytes()).hexdigest(),
                mode=ctx.mode,
                config=ctx.mode + ".json",
                notebook="06_Publication_Results",
                function="afh.visualization.panel",
                series=key + ".csv",
            )
        )
    result = pd.DataFrame(rows)
    result.to_csv(dest / "figure_index.csv", index=False)
    return result
