"""The figure of EXPLANATIONS.md, for print: white background, PNG at 300 dpi and PDF."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

from reliability.figures import BLUE, INK, MUTED, ORANGE, STYLE, _save, plt

AQUA = "#00b894"
LOOK = {"record": (BLUE, "o", "Own record"), "type": (ORANGE, "s", "Machine type"), "calendar": (AQUA, "D", "Planned working days")}
MODEL_NAMES = {"shrunk_rate": "Shrunk past rate\n(selected)", "logistic_regression": "Logistic\nregression", "xgboost": "XGBoost"}


def explanations(examples: pd.DataFrame, importance: pd.DataFrame, truth: pd.DataFrame, out: Path) -> None:
    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(6.8, 6.6), layout="constrained")
        grid = fig.add_gridspec(2, 2, height_ratios=(1.15, 1), width_ratios=(1, 1))
        a, b, c = fig.add_subplot(grid[0, :]), fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1])

        d = examples[examples.horizon == 30].reset_index(drop=True)
        for i, x in d.iterrows():
            for j, (g, (colour, _, _)) in enumerate(LOOK.items()):
                y, value = i + (j - 1) * 0.25, x[g]
                a.barh(y, value, height=0.22, color=colour, zorder=3)
                a.annotate(f"{100 * value:+.0f}" if abs(value) >= 0.005 else "0", (value, y), xytext=(-3 if value < -0.005 else 3, 0), textcoords="offset points",
                           ha="right" if value < -0.005 else "left", va="center", fontsize=7)
        a.axvline(0, color=MUTED, lw=0.8, zorder=2)
        a.set_yticks(range(len(d)), [f"{x.example}\n{100 * x.risk:.0f}% (average {100 * x.comparison:.0f}%)" for x in d.itertuples()], color=INK)
        a.invert_yaxis()
        limit = d[list(LOOK)].abs().to_numpy().max() * 1.18
        a.set_xlim(-limit, limit)
        a.xaxis.set_major_formatter(lambda v, _: f"{100 * v:+.0f}" if v else "0")
        a.set_xlabel("Contribution to the 30-day risk, in points")
        a.grid(axis="y", visible=False)
        a.set_title("A  What drives the forecast of five machines", loc="left", fontsize=9, fontweight="bold")

        w = importance[(importance.weeks == "open") & (importance.fold != "mean")]
        for i, m in enumerate(MODEL_NAMES):
            for j, (g, (colour, marker, _)) in enumerate(LOOK.items()):
                v = w[(w.model == m) & (w.group == g)].groupby("fold")["value"].mean()
                y = i + (j - 1) * 0.22
                b.plot([v.min(), v.max()], [y, y], color=colour, lw=1.6, zorder=2)
                b.plot([v.mean()], [y], marker=marker, ms=5.5, color=colour, mec="white", mew=0.6, zorder=3)
        b.set_yticks(range(3), MODEL_NAMES.values(), color=INK)
        b.set_ylim(2.5, -0.5)
        b.set_xlim(0, None)
        b.set_xlabel("Mean absolute contribution (log-odds)\nDot: mean of folds. Line: lowest to highest fold.")
        b.grid(axis="y", visible=False)
        b.set_title("B  Group importance, no closure weeks", loc="left", fontsize=9, fontweight="bold")

        bins = [x for x in truth.days.unique() if x != "all"]
        for k, (name, label, colour, marker) in enumerate((("quality", "Hidden quality", INK, "o"), ("true 30-day risk", "True 30-day risk", MUTED, "^"))):
            t = truth[truth.truth == name].set_index("days").loc[bins]
            x = np.arange(len(bins)) + (k - 0.5) * 0.22
            c.vlines(x, t.low, t.high, color=colour, lw=1.4, zorder=2)
            c.plot(x, t.share, ls="", marker=marker, ms=5.5, color=colour, mfc=colour if k == 0 else "white", mew=1.1, label=label, zorder=3)
        c.axhline(0.5, color=MUTED, lw=0.9, ls=(0, (4, 3)), zorder=1)
        c.text(len(bins) - 0.7, 0.496, "coin toss", ha="right", va="top", fontsize=7, color=MUTED)
        c.set_xticks(range(len(bins)), [x.replace("over ", "over\n") for x in bins], fontsize=7)
        c.set_ylim(0.45, 0.88)
        c.set_xlim(-0.5, len(bins) - 0.5)
        c.yaxis.set_major_locator(MultipleLocator(0.1))
        c.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        c.set_xlabel("Days observed")
        c.set_ylabel("Pairs in the right order")
        c.legend(loc="upper left", frameon=False, fontsize=7, handletextpad=0.3, borderaxespad=0.2)
        c.set_title("C  Own record against the truth", loc="left", fontsize=9, fontweight="bold")

        handles = [plt.Line2D([], [], ls="", marker=mk, ms=6, color=col, label=n) for col, mk, n in LOOK.values()]
        fig.legend(handles=handles, loc="outside upper center", ncols=3, frameon=False, fontsize=8,
                   title="SIMULATED DATA (factory_like): explanations of the breakdown forecasts", title_fontproperties={"size": 10, "weight": "bold"})
        _save(fig, out, "figure1_explanations")
