"""How much is there to gain? Scores the simulator's true probability and a constant, before any model.

    python -m comparison.gap --datasets datasets --prefix simulated_v1_calibrated --out comparison

SIMULATED DATA with hidden ground truth. Writes GAP_CHECK.md and gap_check.json. Exit code 3
means the declared stop rule was met: review before fitting anything.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from dataset.fold_report import ReportError, load_preset
from dataset.protocol import HORIZONS, Protocol, common_rows, load_protocol

from .candidates import load_candidates
from .metrics import paired_bootstrap

FEATURE_SET = "breakdown_only"  # evaluation rows are the same for every feature set


def _blocks(df: pd.DataFrame, protocol: Protocol) -> dict[str, tuple[pd.DataFrame, dict[int, float]]]:
    """Per fold: evaluation rows with the constant forecast c_h, and the constants."""
    out = {}
    for fold in protocol.folds:
        rows = {b: [protocol.block_rows(df, fold, b, FEATURE_SET, h) for h in HORIZONS] for b in ("calibration", "evaluation")}
        constant = {h: float(df.loc[m, f"y{h}_true"].mean()) for h, m in zip(HORIZONS, rows["calibration"])}
        ev = df[rows["evaluation"][-1]]
        assert all((m == rows["evaluation"][-1]).all() for m in rows["evaluation"])  # one cohort for simulated data
        out[fold.name] = ev.assign(**{f"c{h}": c for h, c in constant.items()}), constant
    return out


def gap_table(df: pd.DataFrame, protocol: Protocol, rules: dict) -> tuple[pd.DataFrame, dict]:
    """One row per fold and horizon, and the summary with the stop rule applied."""
    blocks, rows = _blocks(df, protocol), []
    for name, (ev, constant) in blocks.items():
        for h in HORIZONS:
            y, p, c = (ev[x].to_numpy(dtype=float) for x in (f"y{h}_true", f"p{h}_true", f"c{h}"))
            open_ = ~ev[f"closure_{h}"].astype(bool).to_numpy()
            rows.append({"fold": name, "horizon": h, "rows": len(ev), "machines": ev.machine_id.nunique(),
                         "prevalence": y.mean(), "constant": constant[h], "sd_true_risk": p.std(),
                         "best": np.mean((p - y) ** 2), "floor": np.mean((c - y) ** 2),
                         "expected_gap": np.mean((c - p) ** 2),  # E[floor - best] over the label luck
                         "rows_no_closure": int(open_.sum()),
                         "best_no_closure": np.mean((p - y)[open_] ** 2), "floor_no_closure": np.mean((c - y)[open_] ** 2),
                         "expected_gap_no_closure": np.mean((c - p)[open_] ** 2)})
    t = pd.DataFrame(rows)
    t.insert(9, "gap", t["floor"] - t["best"])
    t["gap_no_closure"] = t["floor_no_closure"] - t["best_no_closure"]
    boot = load_candidates()["bootstrap"]
    ci = paired_bootstrap([b for b, _ in blocks.values()], "c{}", "p{}_true", "y{}_true", draws=boot["draws"], seed=boot["seed"])
    expected = float(t["expected_gap"].mean())
    limit = rules["stop_for_review_if"]["mean_expected_gap_below"]
    by_h = t.groupby("horizon")["expected_gap"].mean()
    summary = {"mean_floor": float(t["floor"].mean()), "mean_best": float(t["best"].mean()), "realised_gap": ci,
               "mean_expected_gap": expected, "stop": bool(expected < limit or ci["low"] <= 0),
               "flagged_horizons": [int(h) for h, v in by_h.items() if v < rules["flag_horizon_if_expected_gap_below"]]}
    return t, summary


def _markdown(views: dict[str, tuple[pd.DataFrame, dict]], protocol: Protocol, candidates: dict) -> str:
    rule = candidates["gap_check"]["stop_for_review_if"]["mean_expected_gap_below"]
    out = ["# Gap check: how much is there to gain?", "",
           "> **SIMULATED DATA with hidden ground truth.** Done before any model was fitted. Written by `comparison/gap.py`.", "",
           "- **Best:** Brier of the simulator's true probability on true labels. No model can reach it: the true probability "
           "knows each machine's hidden quality and wear, and the preventive maintenance that will really happen in the window.",
           "- **Floor:** Brier of one constant per horizon, the true prevalence of the fold's calibration block.",
           "- **Expected gap:** the average gap over the luck of which breakdowns happened. It is the squared distance between "
           "the constant and the true risk.",
           f"- Protocol sha256 `{protocol.sha256[:16]}`, candidates sha256 `{candidates['sha256'][:16]}`.", ""]
    for title, (t, s) in views.items():
        ci = s["realised_gap"]
        out += [f"## {title}", "",
                "| Fold | Horizon | Rows | Machines | True prevalence | Constant | Best Brier | Floor Brier | Gap | Expected gap "
                "| Gap, no closure | Expected gap, no closure |", "|" + "---|" * 12]
        out += [f"| {r.fold} | {r.horizon} | {r.rows:,} | {r.machines} | {r.prevalence:.3f} | {r.constant:.3f} | {r.best:.4f} | "
                f"{r.floor:.4f} | {r.gap:.4f} | {r.expected_gap:.4f} | {r.gap_no_closure:.4f} | {r.expected_gap_no_closure:.4f} |"
                for r in t.itertuples()]
        for h, g in t.groupby("horizon"):
            out.append(f"| **Mean** | **{h}** | | | {g.prevalence.mean():.3f} | {g.constant.mean():.3f} | {g.best.mean():.4f} | "
                       f"{g.floor.mean():.4f} | {g.gap.mean():.4f} | {g.expected_gap.mean():.4f} | {g.gap_no_closure.mean():.4f} | "
                       f"{g.expected_gap_no_closure.mean():.4f} |")
        out += ["", f"- Mean over horizons and folds: best {s['mean_best']:.4f}, floor {s['mean_floor']:.4f}, "
                f"gap {ci['difference']:.4f} (95% interval {ci['low']:.4f} to {ci['high']:.4f}, {ci['draws']:,} draws of "
                f"{ci['machines']} machines), expected gap {s['mean_expected_gap']:.4f}.", ""]
    first = next(iter(views.values()))[1]
    flagged = ", ".join(f"{h} days" for h in first["flagged_horizons"]) or "none"
    out += ["## Stop rule", "",
            f"Declared before looking: stop if the mean expected gap is below {rule}, or the interval of the gap includes 0. "
            f"Judged on the common rows: **{'STOP for review' if first['stop'] else 'continue'}**. Horizons flagged as small: {flagged}."]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m comparison.gap", description="Best possible score and floor.")
    ap.add_argument("--datasets", required=True, type=Path)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    protocol, candidates = load_protocol(), load_candidates()
    try:
        data = {p: load_preset(args.datasets, args.prefix, p, protocol)[0] for p in protocol.presets}
    except (ReportError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    keys = common_rows(data)
    common = keys.merge(data["complete"], on=["machine_id", "landmark"], validate="one_to_one")
    views = {"Common rows of the four presets": gap_table(common, protocol, candidates["gap_check"]),
             "All machines (rows of the complete preset)": gap_table(data["complete"], protocol, candidates["gap_check"])}
    (args.out / "GAP_CHECK.md").write_text(_markdown(views, protocol, candidates), encoding="utf-8", newline="\n")
    saved = {"simulated": True, "protocol_sha256": protocol.sha256, "candidates_sha256": candidates["sha256"],
             **{k: {"folds": t.to_dict("records"), "summary": s} for k, (t, s) in zip(("common", "complete"), views.values())}}
    (args.out / "gap_check.json").write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8", newline="\n")
    summary = next(iter(views.values()))[1]
    print(json.dumps(summary, indent=2))
    return 3 if summary["stop"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
