"""Run the committed explanation study on seed 42, folds F1 to F4. SIMULATED DATA.

    python -m explain.run --runs simulator/runs --datasets datasets --prefix simulated_v1_calibrated \
        --results comparison/results --out explain --workers 3

Writes results.json, numbers.csv and manifest.json. Then: python -m explain.report --out explain
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from comparison.run import RunError, environment, load_table, sha256  # sets one thread per model first

import numpy as np
import pandas as pd

from comparison.metrics import machine_draws
from dataset.protocol import DEFAULT_PROTOCOL, HORIZONS, is_committed, load_protocol
from dataset.truth_labels import TruthError, hidden_quality

from .compare import contributions, importance, largest, orders, permutation_importance, record_above_type, refit_importance, training_rows
from .learned import between_groups, group_shap
from .plan import GROUPS, LEARNED, MODELS, SELECTED, ExplainError, load_rules, refit, require_committed
from .sentences import case_of, facts, problems
from .shapley import own_share, shapley
from .truth_check import days_group, judged, pair_share, size_slope
from .wording import driver, explain, level

STAGES = ("days 1-7", "days 8-14", "days 15-30")
KEEP = ["machine_id", "landmark", "machine_type", "days_observed", "bd_count_all"]


def fold_job(name: str, fold_name: str, folder: Path, results: Path) -> dict:
    """Everything of one model and fold that needs the fitted model."""
    started, protocol, rules = time.perf_counter(), load_protocol(), load_rules()
    scope, part2 = rules["scope"], rules["part2_comparison"]
    preset, fset = scope["preset"], scope["feature_set"]
    table, hashes = load_table(Path(folder), False)
    fit = refit(protocol, table, results, preset, fset, name, fold_name)
    rows, model = fit.rows, fit.model
    open_ = ~rows["closure_30"].astype(bool).to_numpy()
    training = {h: table.iloc[i] for h, i in training_rows(protocol, table, fit.fold, fset).items()}
    shuffle = part2["permutation"]
    out = {"model": name, "fold": fold_name, "files": hashes, "settings": model.params, "rows": rows[KEEP], "open": open_, "p": fit.p,
           "stage_phi": contributions(model, rows, training),
           "permutation": {k: permutation_importance(model, rows[m].reset_index(drop=True), shuffle["repeats"], shuffle["seed"])
                           for k, m in (("open", open_), ("all", np.ones(len(rows), dtype=bool)))},
           "refits": refit_importance(protocol, table, fit.fold, model, fset, rows[open_].reset_index(drop=True), part2["refits"]["number"], part2["refits"]["seed"])}
    if name in LEARNED:
        out["details"] = np.abs(group_shap(model, rows[open_], training)[1]).mean(axis=0)
    if name == "xgboost":
        out["between"] = between_groups(model, rows[open_])
    if name == SELECTED:
        normal = rules["part1_selected"]["comparison_machine"]["calendar"]
        base, phi = shapley(model, rows, normal)
        out |= {"base": base, "phi": phi, "own_share": own_share(model, rows), "facts": facts(model, rows, fit.p, base, phi, normal)}
        i = [f.name for f in protocol.folds].index(fold_name)
        if i:  # the same machine-weeks, explained by the model of the fold before
            before = refit(protocol, table, results, preset, fset, name, protocol.folds[i - 1].name).model
            p = before.predict(rows)
            b, f = shapley(before, rows, normal)
            out["facts_before"] = facts(before, rows, p, b, f, normal)
    print(f"{time.perf_counter() - started:6.1f}s {name} {fold_name}", flush=True)
    return out


def long(values: np.ndarray, **label) -> list[dict]:
    """(stages, groups) as rows."""
    return [{**label, "stage": STAGES[k], "horizon": HORIZONS[k], "group": g, "value": float(values[k, i])}
            for k in range(len(HORIZONS)) for i, g in enumerate(GROUPS)]


def part1(jobs: list[dict], rules: dict) -> tuple[dict, dict]:
    error = max(np.abs(j["base"] + j["phi"].sum(axis=2) - j["p"]).max() for j in jobs)
    spread = max(np.ptp(j["base"], axis=0).max() for j in jobs)
    comparison = pd.DataFrame([{"fold": j["fold"], "horizon": h, "comparison": float(j["base"][0, k]), "mean_forecast": float(j["p"][:, k].mean()),
                                "k": j["settings"]["k"]} for j in jobs for k, h in enumerate(HORIZONS)])
    about, levels, size = rules["part4_wording"]["about_average_within"], [], []
    p, base, phi = (np.concatenate([j[n] for j in jobs]) for n in ("p", "base", "phi"))
    for k, h in enumerate(HORIZONS):
        d = p[:, k] - base[:, k]
        levels.append({"horizon": h, "rows": len(d), "higher": float((d > about).mean()), "about": float((np.abs(d) <= about).mean()), "lower": float((d < -about).mean())})
        size += [{"horizon": h, "group": g, "mean_absolute": float(np.abs(phi[:, k, i]).mean()), "lowest": float(phi[:, k, i].min()),
                  "highest": float(phi[:, k, i].max())} for i, g in enumerate(GROUPS)]
    check = {"passes": bool(error <= rules["part1_selected"]["adds_up_within"]), "largest_error": float(error), "comparison_spread": float(spread),
             "rows": len(p), "values": int(p.size)}
    return check, {"comparison_machine": comparison, "levels": pd.DataFrame(levels), "contribution_size": pd.DataFrame(size)}


def part2(jobs: dict[str, list[dict]], rules: dict) -> tuple[dict, dict]:
    part, boot = rules["part2_comparison"], rules["bootstrap"]
    limits, table, shares, permuted, extra, stable = part["checks"], [], [], [], [], []
    judged_mean, judged_perm, folds_ok, draws_ok, refits_ok = {}, {}, {}, {}, {}
    for m, js in jobs.items():
        per_fold = {k: [importance(j["stage_phi"][j["open"] if k == "open" else slice(None)]) for j in js] for k in ("open", "all")}
        for k, values in per_fold.items():
            for j, v in zip(js, values):
                table += long(v, model=m, weeks=k, fold=j["fold"])
            table += long(np.mean(values, axis=0), model=m, weeks=k, fold="mean")
        judged_mean[m] = np.mean(per_fold["open"], axis=0)
        folds_ok[m] = np.array([record_above_type(v) for v in per_fold["open"]])  # (folds, stages)
        # draws of evaluated machines
        names = np.unique(np.concatenate([j["rows"]["machine_id"].to_numpy(dtype=str) for j in js]))
        w = machine_draws(names, boot["draws"], boot["seed"])
        drawn = np.mean([importance(j["stage_phi"][j["open"]], np.searchsorted(names, j["rows"]["machine_id"][j["open"]].to_numpy(dtype=str)), w)
                         for j in js], axis=0)
        again = np.mean([j["refits"] for j in js], axis=0)
        first = record_above_type(judged_mean[m])
        draws_ok[m], refits_ok[m] = (record_above_type(drawn) == first).mean(axis=0), (record_above_type(again) == first).mean(axis=0)
        for k in range(3):
            stable.append({"model": m, "stage": STAGES[k], "order": orders(judged_mean[m])[k], "record_above_type": bool(first[k]),
                           "folds_same": int((folds_ok[m][:, k] == first[k]).sum()), "draws_same": float(draws_ok[m][k]), "refits_same": float(refits_ok[m][k])})
        for k in ("open", "all"):
            mean = [j["permutation"][k].mean(axis=0) for j in js]
            for j, v in zip(js, mean):
                permuted += long(v, model=m, weeks=k, fold=j["fold"])
            permuted += long(np.mean(mean, axis=0), model=m, weeks=k, fold="mean")
        judged_perm[m] = np.mean([j["permutation"]["open"].mean(axis=0) for j in js], axis=0)
        if m in LEARNED:
            for k in range(3):
                extra.append({"model": m, "stage": STAGES[k], "downtime_and_wait": float(np.mean([j["details"][k] for j in js])),
                              "record": float(judged_mean[m][k, GROUPS.index("record")]),
                              "between_groups": float(np.mean([j["between"][k] for j in js])) if m == "xgboost" else 0.0})
    record = {m: [pd.DataFrame(j["stage_phi"][j["open"]][:, :, GROUPS.index("record")]) for j in js] for m, js in jobs.items()}
    for a, b in ((SELECTED, LEARNED[0]), (SELECTED, LEARNED[1]), LEARNED):
        for k in range(3):
            shares.append({"first": a, "second": b, "stage": STAGES[k], "spearman": float(np.mean([x[k].corr(y[k], method="spearman") for x, y in zip(record[a], record[b])]))})
    same = []
    for j in jobs[SELECTED]:
        for now, before in zip(j["facts"], j.get("facts_before", [])):
            for x, y in zip(now, before):
                if driver(x):
                    sign = 1 if level(x) == "higher" else -1
                    other = max(y.contributions, key=lambda g: (1 if y.risk > y.comparison else -1) * y.contributions[g])
                    same.append({"fold": j["fold"], "horizon": x.horizon, "same_driver": other == driver(x), "same_side": sign * (y.risk - y.comparison) > 0,
                                 "same_level": level(x) == level(y)})
    same = pd.DataFrame(same)
    refit_table = pd.concat([same.groupby("horizon").agg(rows=("same_driver", "size"), same_driver=("same_driver", "mean"), same_level=("same_level", "mean"),
                                                         same_side=("same_side", "mean")).reset_index().assign(fold="pooled"),
                             same.groupby(["fold", "horizon"]).agg(rows=("same_driver", "size"), same_driver=("same_driver", "mean"),
                                                                   same_level=("same_level", "mean"), same_side=("same_side", "mean")).reset_index()], ignore_index=True)
    top, top_perm = {m: largest(v) for m, v in judged_mean.items()}, {m: largest(v) for m, v in judged_perm.items()}
    need = limits["stable_machines"]["min_share"]
    pooled = refit_table[refit_table.fold == "pooled"].set_index("horizon")
    checks = {"models_agree": {"passes": all(top[m] == top[SELECTED] for m in MODELS), "largest": top},
              "permutation_agrees": {m: {"passes": top[m] == top_perm[m], "contribution": top[m], "permutation": top_perm[m]} for m in MODELS},
              "stable_folds": {m: bool((folds_ok[m] == folds_ok[m][0]).all()) for m in MODELS},
              "stable_machines": {m: {"draws": bool((draws_ok[m] >= need).all()), "refits": bool((refits_ok[m] >= need).all())} for m in MODELS},
              "stable_refit": {"passes": bool((pooled["same_driver"] >= limits["stable_refit"]["min_share"]).all()),
                               "lowest": float(pooled["same_driver"].min())}}
    return checks, {"importance": pd.DataFrame(table), "permutation": pd.DataFrame(permuted), "stability": pd.DataFrame(stable),
                    "learned_details": pd.DataFrame(extra), "record_correlation": pd.DataFrame(shares), "driver_after_refit": refit_table}


def part3(jobs: list[dict], truth: pd.DataFrame, quality: pd.Series, rules: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    part, boot = rules["part3_truth"], rules["bootstrap"]
    options, by, i = dict(draws=boot["draws"], seed=boot["seed"]), ["machine_type", "landmark"], GROUPS.index("record")
    blocks = []
    for j in jobs:
        d = j["rows"].assign(**{f"c{h}": j["phi"][:, k, i] for k, h in enumerate(HORIZONS)})
        d = d.merge(truth, on=["machine_id", "landmark"], how="left", validate="one_to_one")
        d["quality"] = d["machine_id"].astype(str).map(quality)
        if d[["quality", *(f"p{h}_true" for h in HORIZONS)]].isna().any(axis=None):
            raise ExplainError("the hidden truth does not cover every evaluation row")
        blocks.append(d.assign(days=days_group(d["days_observed"], part["days_bins"])))
    everything = pd.concat(blocks, ignore_index=True)
    out, slopes = [], []
    for truth_name, contribution, column in (("quality", "c30", "quality"), *((f"true {h}-day risk", f"c{h}", f"p{h}_true") for h in HORIZONS)):
        for group in ("all", *everything["days"].cat.categories):
            part_blocks = blocks if group == "all" else [d[d["days"] == group] for d in blocks]
            r = pair_share(part_blocks, contribution, column, by, **options)
            out.append({"truth": truth_name, "days": group, **r, "verdict": judged(r, part["judged_if"], part["limits"])})
        if truth_name != "quality":
            slopes.append({"truth": truth_name, **size_slope(everything, contribution, column, by, **options)})
    t = pd.DataFrame(out)
    return t[t.days == "all"].set_index("truth")["verdict"].to_dict(), t, pd.DataFrame(slopes)


def part4(jobs: list[dict], rules: dict) -> tuple[dict, dict]:
    part, bad, count, cases, example = rules["part4_wording"], Counter(), 0, Counter(), []
    drivers = Counter()
    for j in jobs:
        for i, row in enumerate(j["facts"]):
            for f in row:
                text = explain(f)
                count += 1
                bad.update(problems(text, f, part))
                drivers[f.horizon, level(f), driver(f) or "none named"] += 1
                cases.update((f.horizon, c) for c in case_of(f))
                if driver(f) == "record" and "little history" in case_of(f):
                    cases[f.horizon, "little history, own record named as driver"] += 1
    # examples from the last fold: fixed picks, by rule and not by hand
    j = jobs[-1]
    rows, p, h30 = j["rows"], j["p"], HORIZONS.index(part["default_horizon"])
    last = np.flatnonzero(rows["landmark"] == rows["landmark"].max())
    order = last[np.argsort(-p[last, h30], kind="stable")]
    days = np.array([r[0].working_days for r in j["facts"]])
    closed = np.flatnonzero(days == days.min())
    middle = closed[np.argsort(-p[closed, h30], kind="stable")[len(closed) // 2]]
    young = last[np.argsort(rows["days_observed"].to_numpy()[last], kind="stable")[0]]
    for n, i, k in (("Highest risk", order[0], h30), ("Middle risk", order[len(order) // 2], h30), ("Lowest risk", order[-1], h30),
                    ("Shortest record", young, h30), ("Closure week", middle, 0)):
        f = j["facts"][i][k]
        example.append({"example": n, "machine_id": str(rows["machine_id"].iloc[i]), "landmark": str(rows["landmark"].iloc[i].date()), "horizon": f.horizon,
                        "machine_type": f.machine_type, "days_observed": f.days_observed, "breakdowns": f.breakdowns, "own_share": f.own_share,
                        "risk": f.risk, "comparison": f.comparison, **{g: f.contributions[g] for g in GROUPS}, "text": explain(f)})
    new = [(j_, i) for j_ in jobs for i, r in enumerate(j_["facts"]) if r[0].days_observed == 0]
    for j_, i in new[:1]:
        f = j_["facts"][i][h30]
        example.append({"example": "New machine", "machine_id": str(j_["rows"]["machine_id"].iloc[i]), "landmark": str(j_["rows"]["landmark"].iloc[i].date()),
                        "horizon": f.horizon, "machine_type": f.machine_type, "days_observed": 0, "breakdowns": 0, "own_share": 0.0, "risk": f.risk,
                        "comparison": f.comparison, **{g: f.contributions[g] for g in GROUPS}, "text": explain(f)})
    check = {"passes": not bad, "sentences": count, "problems": dict(bad)}
    return check, {"examples": pd.DataFrame(example),
                   "drivers": pd.DataFrame([{"horizon": h, "level": a, "driver": d, "rows": n} for (h, a, d), n in sorted(drivers.items())]),
                   "cases": pd.DataFrame([{"horizon": h, "case": c, "rows": n} for (h, c), n in sorted(cases.items())])}


def study(runs: Path, datasets: Path, prefix: str, results: Path, workers: int) -> tuple[dict, dict]:
    protocol, rules = load_protocol(), load_rules()
    name = f"{prefix}_{rules['scope']['preset']}_s{protocol.development_seed}"
    folder = Path(datasets) / name
    tasks = [(m, f.name, folder, results) for m in reversed(MODELS) for f in protocol.folds]  # the slowest first
    if workers == 1:
        done = [fold_job(*t) for t in tasks]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(fold_job, *t) for t in tasks]
            try:
                done = [f.result() for f in futures]
            except BaseException:
                pool.shutdown(cancel_futures=True)
                raise
    jobs = {m: [d for d in done if d["model"] == m] for m in MODELS}
    selected = jobs[SELECTED]
    table, hashes = load_table(folder, True)
    truth = table[["machine_id", "landmark", *(f"p{h}_true" for h in HORIZONS)]]
    checks, tables = {}, {}
    checks["adds_up"], t = part1(selected, rules)
    tables |= t
    part, t = part2(jobs, rules)
    checks, tables = checks | part, tables | t
    checks["truth"], tables["truth"], tables["size_slope"] = part3(selected, truth, hidden_quality(Path(runs) / name), rules)
    checks["wording"], t = part4(selected, rules)
    tables |= t
    tables["settings"] = pd.DataFrame([{"model": d["model"], "fold": d["fold"], "settings": json.dumps(d["settings"]), "rows": len(d["rows"]),
                                        "judged_rows": int(d["open"].sum()), "machines": d["rows"]["machine_id"].nunique()} for m in MODELS for d in jobs[m]])
    return {"checks": checks, "tables": tables}, hashes


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m explain.run", description="Explanations of the forecasts (SIMULATED).")
    for a in ("runs", "datasets", "results", "out"):
        ap.add_argument(f"--{a}", required=True, type=Path)
    ap.add_argument("--prefix", required=True)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args(argv)
    try:
        require_committed()
        if not is_committed(DEFAULT_PROTOCOL):
            raise ExplainError("protocol_v1.yaml must be committed")
        args.out.mkdir(parents=True, exist_ok=True)
        out, hashes = study(args.runs, args.datasets, args.prefix, args.results, args.workers)
    except (ExplainError, RunError, TruthError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    saved = {"simulated": True, "checks": out["checks"],
             "tables": {k: json.loads(t.to_json(orient="records", double_precision=15)) for k, t in out["tables"].items()}}
    (args.out / "results.json").write_text(json.dumps(saved, indent=1) + "\n", encoding="utf-8", newline="\n")
    flat = pd.concat([t.astype(object).assign(table=k) for k, t in out["tables"].items()], ignore_index=True)
    flat[["table", *(c for c in flat if c != "table")]].assign(data="SIMULATED").to_csv(
        args.out / "numbers.csv", index=False, float_format="%.8g", lineterminator="\n")
    from importlib.metadata import version
    manifest = {"simulated": True, "protocol": load_protocol().sha256, "rules": load_rules()["sha256"], "results": sha256(args.out / "results.json"),
                "data": hashes, "environment": {**environment(), "shap": version("shap"), "matplotlib": version("matplotlib")}}
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out["checks"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
