"""The three figures of SURVIVAL.md, for print: white background, PNG at 300 dpi and PDF."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

from reliability.figures import BLUE, INK, MUTED, STYLE, _save, plt

STEPS = ("#1757ac", "#338ced", "#84b9f3", "#b5b5b5")  # highest to lowest risk: one hue, then grey
NAMES = {"kaplan_meier": "Kaplan-Meier by machine type", "shrunk_rate": "Shrunk past rate", "cox": "Cox, ridge penalty",
         "random_survival_forest": "Random Survival Forest"}


def _percent(ax) -> None:
    ax.set_ylim(0, 1.02)
    ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))


def forecast_and_observed(groups: pd.DataFrame, out: Path) -> None:
    """One panel per model: four equal groups by forecast 30-day risk, forecast line and observed points."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.8), layout="constrained", sharex=True, sharey=True)
        for ax, (m, name) in zip(axes.flat, NAMES.items()):
            for g, colour in zip((4, 3, 2, 1), STEPS):
                d = groups[(groups.model == m) & (groups.group == g)]
                ax.plot([0, *d.day], [1, *d.forecast], color=colour, lw=1.6, zorder=2)
                ax.plot(d.day, d.observed, color=colour, ls="", marker="o", ms=3.2, mfc="white", mew=0.9, zorder=3)
            ax.set_title(name, fontsize=9, fontweight="bold")
            _percent(ax)
            ax.set_xlim(0, 30.5)
            ax.xaxis.set_major_locator(MultipleLocator(7))
        for ax in axes[1]:
            ax.set_xlabel("Days from the forecast date")
        for ax in axes[:, 0]:
            ax.set_ylabel("Share without a recorded breakdown")
        handles = [plt.Line2D([], [], color=c, lw=1.6, label=t) for c, t in zip(STEPS, ("Highest-risk quarter", "Second", "Third", "Lowest-risk quarter"))]
        handles += [plt.Line2D([], [], color=INK, lw=1.6, label="Forecast"),
                    plt.Line2D([], [], color=INK, ls="", marker="o", ms=3.6, mfc="white", mew=0.9, label="Observed")]
        fig.legend(handles=handles, loc="outside upper center", ncols=6, frameon=False, fontsize=7, columnspacing=1.2, handlelength=1.6,
                   title="SIMULATED DATA (factory_like): forecast and observed breakdown-free curves",
                   title_fontproperties={"size": 9.5, "weight": "bold"})
        _save(fig, out, "figure1_forecast_and_observed")


def app_examples(examples: pd.DataFrame, out: Path, show_median: bool) -> None:
    """The curve as the app may show it, for four machines."""
    names = list(dict.fromkeys(examples.example))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 4, figsize=(6.8, 2.6), layout="constrained", sharey=True)
        for ax, n in zip(axes, names):
            d = examples[examples.example == n]
            ax.step(d.day, d.s, where="post", color=BLUE, lw=1.6)
            m = int(d.median_day.iloc[0])
            text = f"{n[0].upper()}{n[1:]} risk".replace("r quartile", "r-quartile")
            if show_median:
                if m:
                    ax.plot([0, m, m], [0.5, 0.5, 0], color=MUTED, lw=0.8, ls=(0, (4, 3)))
                    ax.plot([m], [0.5], marker="o", ms=5, color=BLUE)
                text += f"\nMedian: {f'{m} days' if m else 'over 30 days'}"
            ax.set_title(text, fontsize=8)
            _percent(ax)
            ax.set_xlim(0, 30.5)
            ax.xaxis.set_major_locator(MultipleLocator(10))
        axes[0].set_ylabel("Chance of no recorded\nbreakdown so far")
        fig.supxlabel("Days from the forecast date", fontsize=8)
        fig.suptitle(f"SIMULATED DATA: breakdown-free curve for four machines, week of {examples.landmark.iloc[0]}", fontsize=9, fontweight="bold")
        _save(fig, out, "figure2_app_curves")


def gap_curves(curves: pd.DataFrame, table: pd.DataFrame, out: Path) -> None:
    """Descriptive: days from one recorded breakdown to the next, by machine type."""
    table = table.set_index("machine_type")
    everyone = curves[curves.machine_type == "all types"]
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(6.6, 5.4), layout="constrained", sharex=True, sharey=True)
        for ax, kind in zip(axes.flat, [k for k in table.index if k != "all types"]):
            d, t = curves[curves.machine_type == kind], table.loc[kind]
            ax.fill_between(d.day, d.low, d.high, step="post", color=BLUE, alpha=0.18, lw=0, zorder=1)
            ax.step(everyone.day, everyone.s, where="post", color=MUTED, lw=1, ls=(0, (4, 2)), zorder=2)
            ax.step(d.day, d.s, where="post", color=BLUE, lw=1.6, zorder=3)
            if t["median"] <= 180:
                ax.plot([t["median"]], [0.5], marker="o", ms=5, color=BLUE, zorder=4)
            ax.text(0.97, 0.94, f"Median {t['median']:.0f} days ({t.median_low:.0f} to {t.median_high:.0f})\n{t.gaps:,.0f} gaps, {t.censored:.0f} censored\n{t.machines:.0f} machines",
                    transform=ax.transAxes, ha="right", va="top", fontsize=7.5)
            ax.set_title(kind, fontsize=9, fontweight="bold")
            _percent(ax)
            ax.set_xlim(0, 182)
            ax.xaxis.set_major_locator(MultipleLocator(30))
        for ax in axes[1]:
            ax.set_xlabel("Days since a recorded breakdown")
        for ax in axes[:, 0]:
            ax.set_ylabel("Share of gaps still running")
        handles = [plt.Line2D([], [], color=BLUE, lw=1.6, label="This type, with 95% interval"),
                   plt.Line2D([], [], color=MUTED, lw=1, ls=(0, (4, 2)), label="All types")]
        fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False, fontsize=8,
                   title="SIMULATED DATA (factory_like): time from one recorded breakdown to the next",
                   title_fontproperties={"size": 9.5, "weight": "bold"})
        fig.supxlabel("Unlogged breakdowns make the gaps look longer than they are.", fontsize=7, color=MUTED)
        _save(fig, out, "figure3_gaps_by_type")
