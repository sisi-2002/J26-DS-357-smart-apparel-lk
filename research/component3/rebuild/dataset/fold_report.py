"""Count landmarks, machines and positives per fold and preset. No model is involved.

    python -m dataset.fold_report --datasets datasets --prefix simulated_v1_calibrated --out protocol/FOLD_REPORT.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from .calendars import load_calendar
from .landmarks import grid
from .protocol import BLOCKS, HORIZONS, Protocol, common_rows, load_protocol
from .tables import read_meta, read_table


class ReportError(ValueError):
    pass


def load_preset(datasets: Path, prefix: str, preset: str, protocol: Protocol) -> tuple[pd.DataFrame, dict]:
    name = f"{prefix}_{preset}_s{protocol.development_seed}"
    folder, truth = datasets / name, datasets / f"{name}_truth"
    meta = read_meta(folder)
    for m in (meta, read_meta(truth)):
        if m["protocol"]["sha256"] != protocol.sha256:
            raise ReportError(f"{m['name']} was built under another version of the protocol; build it again")
    keys = ["machine_id", "landmark"]
    df = read_table(folder / "labels_recorded.csv.gz")
    df = df.merge(read_table(truth / "labels_true.csv.gz"), on=keys, validate="one_to_one")
    evidence = read_table(folder / "features.csv.gz")[[*keys, "ev_days_observed", "ev_breakdowns_recorded"]]
    df = df.merge(evidence, on=keys, validate="one_to_one")
    if len(df) != meta["rows"]:
        raise ReportError(f"{name}: tables do not line up")
    return df, meta


def _three(values) -> str:
    return " / ".join(values)


def _positives(df: pd.DataFrame, suffix: str = "") -> tuple[str, str]:
    y = [df[f"y{h}{suffix}"] for h in HORIZONS]
    return _three(f"{int(v.sum()):,}" for v in y), _three(f"{v.mean():.3f}" for v in y)


def _table(header, rows) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(str(v) for v in r) + " |" for r in rows)]


def _closure_weeks(protocol: Protocol) -> list[tuple]:
    """Weekly dates whose window contains a planned closure. Calendar only, so FINAL can be included."""
    calendar = load_calendar(protocol.simulated_calendar)
    weeks = pd.Series(grid(pd.Timestamp(protocol.folds[0].train.start), pd.Timestamp(protocol.final.evaluation.end),
                           protocol.first_landmark, protocol.step_days))
    rows = []
    for fold in [*protocol.folds, protocol.final]:
        for block in BLOCKS:
            t = weeks[getattr(fold, block).mask(weeks)]
            rows.append((fold.name, block, len(t), _three(str(int(calendar.has_closure(t, h).sum())) for h in HORIZONS)))
    return rows


def _nocal_fitting_rows(tables: dict[str, pd.DataFrame], protocol: Protocol) -> list[tuple]:
    rows = []
    for fold in [*protocol.folds, protocol.final]:
        for block in ("train", "calibration"):
            for p, df in tables.items():
                every, kept = ({h: df[protocol.block_rows(df, fold, block, s, h)] for h in HORIZONS}
                               for s in ("breakdown_only", "breakdown_only_nocal"))
                rows.append((fold.name, block, p, f"{len(every[7]):,}", _three(f"{len(kept[h]):,}" for h in HORIZONS),
                             _three(f"{every[h][f'y{h}'].mean():.3f}" for h in HORIZONS),
                             _three(f"{kept[h][f'y{h}'].mean():.3f}" for h in HORIZONS)))
    return rows


def render(data: dict[str, tuple[pd.DataFrame, dict]], protocol: Protocol) -> str:
    tables = {p: df for p, (df, _) in data.items()}
    metas = {p: m for p, (_, m) in data.items()}
    src = next(iter(metas.values()))["source"]
    config_hash = (src["config_sha256"] or "not recorded")[:16]
    out = [
        "# Fold report", "",
        "> **SIMULATED DATA.** Counts only: no model has been trained. Written by `dataset/fold_report.py`.", "",
        f"- Protocol `{protocol.name}`, sha256 `{protocol.sha256[:16]}`. Development seed {protocol.development_seed}, "
        f"config `{src['config_name']}` (sha256 `{config_hash}`).",
        f"- Weekly landmarks from {protocol.first_landmark}. A landmark is in a block only if days t to t+29 all lie "
        "inside it, so each quarter keeps 8 or 9 of its 13 weeks.",
        "- Positives and prevalence are for 7 / 14 / 30 days. Weekly windows overlap, so the number of machines is "
        "closer to the real sample size than the number of landmarks.",
        f"- The final test ({protocol.final.evaluation.start} to {protocol.final.evaluation.end}, {len(protocol.reserved_seeds)} "
        "reserved seeds) is not part of this report. Later rows of the development seed are not written.", "",
        "## Landmarks, machines and positives", "",
    ]
    rows, history, closures, common = [], [], [], []
    for fold in protocol.folds:
        blocks = {p: fold.assign(df["landmark"]) for p, df in tables.items()}
        for block in BLOCKS:
            for p, df in tables.items():
                x = df[(blocks[p] == block).fillna(False)]
                pos, prev = _positives(x)
                tpos, tprev = _positives(x, "_true")
                rows.append((fold.name, block, p, x.landmark.nunique(), f"{len(x):,}", x.machine_id.nunique(), pos, prev,
                             tpos, tprev))
        evals = {}
        for p, df in tables.items():
            tr, ev = (df[(blocks[p] == b).fillna(False)] for b in ("train", "evaluation"))
            evals[p] = ev
            history.append((fold.name, p, f"{tr.ev_days_observed.median():.0f}", f"{tr.ev_days_observed.max():.0f}",
                            f"{ev.ev_days_observed.median():.0f}", f"{ev.ev_days_observed.max():.0f}",
                            f"{(tr.ev_breakdowns_recorded == 0).mean():.1%}",
                            f"{(ev.ev_breakdowns_recorded == 0).mean():.1%}"))
            n = [ev[f"closure_{h}"].astype(bool) for h in HORIZONS]
            closures.append((fold.name, p, f"{len(ev):,}", _three(f"{int(c.sum()):,}" for c in n),
                             _three(f"{ev.loc[c, f'y{h}_true'].mean():.3f}" if c.any() else "–" for c, h in zip(n, HORIZONS)),
                             _three(f"{ev.loc[~c, f'y{h}_true'].mean():.3f}" for c, h in zip(n, HORIZONS))))
        keys = common_rows(evals)
        first = next(iter(evals.values()))
        same = keys.merge(first, on=["machine_id", "landmark"], validate="one_to_one")
        pos, prev = _positives(same, "_true")
        common.append((fold.name, f"{len(same):,}", same.machine_id.nunique(), pos, prev,
                       _three(f"{same[f'p{h}_true'].mean():.3f}" for h in HORIZONS)))
    out += _table(("Fold", "Block", "Preset", "Dates", "Landmarks", "Machines", "Recorded positives",
                   "Recorded prevalence", "True positives", "True prevalence"), rows)
    out += ["", "## Common rows for comparisons between presets (evaluation blocks)", "",
            "Rows eligible in all presets. Each preset still trains on its own eligible rows above.", "",
            *_table(("Fold", "Landmarks", "Machines", "True positives", "True prevalence", "Mean true risk"), common),
            "", "## History available: training against evaluation", "",
            "Days observed at evaluation go beyond anything seen in training, so models should lean on rates and fixed "
            "windows rather than total history.", "",
            *_table(("Fold", "Preset", "Train median days", "Train max", "Evaluation median days", "Evaluation max",
                     "Train rows with no breakdown yet", "Evaluation rows with no breakdown yet"), history),
            "", "## Evaluation rows whose window includes a planned closure", "",
            *_table(("Fold", "Preset", "Landmarks", "With a closure 7 / 14 / 30", "True prevalence, closure",
                     "True prevalence, no closure"), closures),
            "", "## Weeks whose window includes a planned closure, by block", "",
            "From the calendar alone; no final-test data has been read.", "",
            *_table(("Fold", "Block", "Weeks", "With a closure 7 / 14 / 30"), _closure_weeks(protocol)),
            "", "## Rows for fitting breakdown_only_nocal", "",
            "This feature set cannot see closures, so rows whose own horizon window includes one are left out of "
            "training and calibration (protocol: fitting_row_rules). The other feature sets keep every row, and all "
            "sets are evaluated on every row. FINAL is the seed-42 fit of the frozen model.", "",
            *_table(("Fold", "Block", "Preset", "All rows", "Rows kept 7 / 14 / 30", "Recorded prevalence, all rows",
                     "Recorded prevalence, rows kept"), _nocal_fitting_rows(tables, protocol)),
            "", "## Landmarks lost because a machine's records end early", "",
            "Weeks when the machine was still there, but fewer than 30 days of records were left.", "",
            *_table(("Preset", "Machines in source", "Machines with landmarks", "Landmarks lost", "Landmarks kept"),
                    [(p, m["machines"]["in_source"], m["machines"]["with_landmarks"],
                      m["landmarks_lost_to_early_record_end"], f"{m['rows']:,}") for p, m in metas.items()])]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m dataset.fold_report", description="Counts per fold and preset.")
    ap.add_argument("--datasets", required=True, type=Path)
    ap.add_argument("--prefix", required=True, help="dataset names are <prefix>_<preset>_s<development seed>")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(argv)
    protocol = load_protocol()
    try:
        data = {p: load_preset(args.datasets, args.prefix, p, protocol) for p in protocol.presets}
    except (ReportError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    args.out.write_text(render(data, protocol), encoding="utf-8", newline="\n")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
