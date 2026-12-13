import re

import pandas as pd
import pytest
from conftest import SMALL, V1_PATH

from simulator.calibrate import calibrate
from simulator.config import load_config, parse_config
from simulator.engine import simulate_truth
from simulator.recording import record
from simulator.report import compute_metrics, render, summary_status
from simulator.truth import calibration_check, compute_true_risk


@pytest.fixture(scope="module")
def small():
    h = simulate_truth(load_config(V1_PATH, SMALL), 8, keep_state=True)
    return h, calibration_check(h, compute_true_risk(h))


def test_metrics_match_direct_counts(small):
    h, check = small
    m = compute_metrics(h, check)
    ev = h.events
    bd, ms = ev[ev.event_type == "breakdown"], ev[ev.event_type == "minor_stop"]
    hours = h.operating_hours.sum()
    assert m["breakdowns_per_machine_month"] == pytest.approx(len(bd) / h.machine_months)
    assert m["stops_per_operating_hour_all"] == pytest.approx((len(bd) + len(ms)) / hours)
    assert m["stops_per_operating_hour_breakdowns"] == pytest.approx(len(bd) / hours)
    assert m["mean_downtime_breakdowns"] == pytest.approx(bd.downtime_min.mean())
    all_dt = pd.concat([bd.downtime_min, ms.downtime_min])
    assert m["mean_downtime_all"] == pytest.approx(all_dt.mean())
    assert m["downtime_pct_breakdowns"] == pytest.approx(100 * bd.downtime_min.sum() / (hours * 60))
    assert m["downtime_pct_all"] == pytest.approx(100 * all_dt.sum() / (hours * 60))
    assert m["mean_downtime_breakdowns"] > m["mean_downtime_all"]  # minor stops are short


def test_report_sections_and_labels(small):
    h, check = small
    run = record(h, h.config.recording.presets["typical"])
    text = render(h, check, run)
    assert text.startswith("# Calibration report – SIMULATED DATA")
    assert "**UNCALIBRATED.**" in text
    for row in ("Mean downtime per stop, all stops", "Mean downtime per stop, breakdowns only",
                "Downtime % of operating time, all stops", "Downtime % of operating time, breakdowns only",
                "Stops per operating hour, all stops", "Stops per operating hour, breakdowns only",
                "Machine-years with zero breakdowns"):
        assert row in text, row
    assert re.search(r"\| Breakdowns per machine-month \| [\d.]+ \| 0\.8–1\.5 \| (PASS|MISS) \(hard\) \|", text)
    assert "REPORT-ONLY" in text
    assert "## Recorded view (preset `typical`)" in text
    assert "## Truth calibration" in text and "## Burn-in check" in text
    # every table row has the same number of cells as its header
    for block in re.findall(r"(\|.+\|\n\|[-|]+\|\n(?:\|.*\|\n)+)", text):
        widths = {line.count("|") for line in block.strip().splitlines()}
        assert len(widths) == 1, block


def test_report_is_deterministic(small):
    h, check = small
    assert render(h, check) == render(h, check)


def test_calibrated_config_report(tmp_path):
    import yaml
    raw = yaml.safe_load(V1_PATH.read_text(encoding="utf-8"))
    src = tmp_path / "v1_small.yaml"
    src.write_text(yaml.safe_dump(parse_config(raw, SMALL).raw, sort_keys=False), encoding="utf-8")
    cfg = parse_config(calibrate(src).raw)
    h = simulate_truth(cfg, 77, keep_state=True)
    check = calibration_check(h, compute_true_risk(h))
    text = render(h, check)
    assert "UNCALIBRATED" not in text and "Calibrated by `calibrate.py` on seed 900001" in text
    status = summary_status(h, check)
    assert status["calibrated_config"] is True
    assert status["truth_calibration"] == "PASS"
