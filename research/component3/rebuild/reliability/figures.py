"""The two figures of RELIABILITY.md, for print: white background, PNG at 300 dpi and PDF."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import MultipleLocator, PercentFormatter  # noqa: E402

BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e4e4e4"
HORIZONS = (7, 14, 30)
STYLE = {"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
         "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
         "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "pdf.fonttype": 42}


def _save(fig, out: Path, name: str) -> None:
    fig.savefig(out / f"{name}.png", dpi=300, facecolor="white", metadata={"Software": None})
    fig.savefig(out / f"{name}.pdf", facecolor="white", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def calibration_curves(curves: pd.DataFrame, out: Path) -> None:
    """Rows: presets. Columns: horizons. Before (orange, open) and after correction (blue, filled)."""
    presets = ("complete", "typical", "poor", "factory_like")
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(4, 3, figsize=(6.6, 8.3), layout="constrained")
        for i, preset in enumerate(presets):
            for j, h in enumerate(HORIZONS):
                ax, d = axes[i, j], curves[(curves.preset == preset) & (curves.horizon == h)]
                every = curves[curves.horizon == h]
                top = max(every.forecast.max(), every.observed.max()) * 1.06
                ax.plot([0, top], [0, top], color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
                for kind, colour, face, marker in (("before", ORANGE, "white", "o"), ("after", BLUE, BLUE, "s")):
                    g = d[d.forecast_type == kind]
                    if len(g):
                        ax.plot(g.forecast, g.observed, color=colour, lw=1.4, marker=marker, ms=4.2, mfc=face, mec=colour, mew=1.1, zorder=3)
                ax.set(xlim=(0, top), ylim=(0, top), aspect="equal")
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.locator_params(nbins=5)
                if i == 0:
                    ax.set_title(f"{h} days", fontsize=9, fontweight="bold")
                if i == 3:
                    ax.set_xlabel("Forecast risk")
                if j == 0:
                    ax.set_ylabel(f"{preset}\n\nTrue breakdown rate", fontsize=8)
        handles = [plt.Line2D([], [], color=ORANGE, marker="o", ms=4.5, mfc="white", mec=ORANGE, lw=1.4, label="Before correction"),
                   plt.Line2D([], [], color=BLUE, marker="s", ms=4.5, lw=1.4, label="After correction, c from a 4-week audit"),
                   plt.Line2D([], [], color=MUTED, lw=0.8, ls=(0, (4, 3)), label="Perfect calibration")]
        fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False, fontsize=8,
                   title="SIMULATED DATA: calibration by record quality", title_fontproperties={"size": 10, "weight": "bold"})
        _save(fig, out, "figure1_calibration_by_preset")


def range_width(width: pd.DataFrame, out: Path, status: str) -> None:
    """One panel per horizon: median width of the 80% and 90% range against days observed."""
    width = width[width.machines >= 20]
    top = width.q75.max() * 1.06
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.9), layout="constrained", sharey=True)
        for ax, h in zip(axes, HORIZONS):
            for level, colour, marker, ls in ((0.9, ORANGE, "o", "--"), (0.8, BLUE, "s", "-")):
                d = width[(width.horizon == h) & (width.level == level)]
                x = d.days_from + 30
                ax.fill_between(x, d.q25, d.q75, color=colour, alpha=0.15, lw=0, zorder=2)
                ax.plot(x, d["median"], color=colour, lw=1.4, ls=ls, marker=marker, ms=3.2, zorder=3)
                if h == HORIZONS[-1]:
                    i = len(x) // 3
                    ax.annotate(f"{level:.0%} range", (x.iloc[i], d["q75" if level == 0.9 else "q25"].iloc[i]), fontsize=8,
                                xytext=(0, 5 if level == 0.9 else -12), textcoords="offset points", ha="left" if level == 0.9 else "right")
            ax.set_title(f"{h} days", fontsize=9, fontweight="bold")
            ax.set_xlim(0, None)
            ax.set_ylim(0, top)
            ax.yaxis.set_major_locator(MultipleLocator(0.1))
            ax.set_xlabel("Days observed")
        axes[0].set_ylabel("Width of the risk range\n(percentage points)")
        axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0, symbol=""))
        fig.supxlabel("Line: median. Band: middle half of machine-weeks. Windows with a factory closure are left out.", fontsize=7, color=MUTED)
        fig.suptitle(f"SIMULATED DATA (factory_like): width of the risk range. {status}", fontsize=9, fontweight="bold")
        _save(fig, out, "figure2_range_width")
