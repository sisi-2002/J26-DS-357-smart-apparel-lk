"""Labels at their exact boundaries, and true labels against the simulator's own outcomes."""
import numpy as np
import pandas as pd
import pytest
from dataset_helpers import small_history, small_runs

from dataset.labels import breakdown_labels
from dataset.landmarks import eligible_landmarks
from dataset.protocol import load_protocol
from dataset.records import read_records
from dataset.truth_labels import TruthError, true_labels

P = load_protocol()
T0 = pd.Timestamp("2024-01-08")


def label(*times, kind="breakdown", eligible=(True, True, True)):
    rows = pd.DataFrame({"machine_id": ["M"], "landmark": [T0],
                         **{f"eligible_{h}": [e] for h, e in zip((7, 14, 30), eligible)}})
    events = pd.DataFrame({"machine_id": "M", "timestamp": pd.to_datetime(list(times)), "event_type": kind})
    return breakdown_labels(rows, events)[["y7", "y14", "y30"]].iloc[0].tolist()


# ----------------------------------------------------------------- boundaries


@pytest.mark.parametrize("time, expected", [
    ("2024-01-07 23:59:59", [0, 0, 0]),
    ("2024-01-08 00:00:00", [1, 1, 1]),   # exactly t: in the label, not in the features
    ("2024-01-14 23:59:59", [1, 1, 1]),   # last second of day t+6
    ("2024-01-15 00:00:00", [0, 1, 1]),   # exactly t+7
    ("2024-01-21 23:59:59", [0, 1, 1]),
    ("2024-01-22 00:00:00", [0, 0, 1]),   # exactly t+14
    ("2024-02-06 23:59:59", [0, 0, 1]),   # last second of day t+29
    ("2024-02-07 00:00:00", [0, 0, 0]),   # exactly t+30
])
def test_label_boundaries(time, expected):
    assert label(time) == expected


def test_only_breakdowns_count():
    assert label("2024-01-09", kind="pm") == label("2024-01-09", kind="minor_stop") == [0, 0, 0]


def test_ineligible_horizons_are_missing_not_zero():
    y = label("2024-01-09", eligible=(True, False, False))
    assert y[0] == 1 and pd.isna(y[1]) and pd.isna(y[2])


# ----------------------------------------------------------------- true labels


def test_true_labels_equal_the_simulator_outcomes_under_every_preset(tmp_path_factory):
    from simulator.truth import realised_outcomes

    history = small_history()
    first = pd.Timestamp(history.calendar.emitted_start)
    machine = {m: i for i, m in enumerate(history.fleet.machine_id)}
    outcomes = {h: realised_outcomes(history, h) for h in (7, 14, 30)}
    for run in small_runs(tmp_path_factory).values():
        rows = eligible_landmarks(read_records(run).machines, anchor=P.first_landmark, step_days=P.step_days, mode="shared")
        events = pd.read_csv(run / "ground_truth" / "true_events.csv", parse_dates=["timestamp"])
        risk = pd.read_csv(run / "ground_truth" / "true_risk.csv.gz", parse_dates=["date"])
        truth = true_labels(rows, events, risk)
        assert len(truth) == len(rows) > 0
        day, col = (truth.landmark - first).dt.days.to_numpy(), truth.machine_id.map(machine).to_numpy()
        for h in (7, 14, 30):
            np.testing.assert_array_equal(truth[f"y{h}_true"].to_numpy(dtype=bool), outcomes[h][day, col])
        assert ((truth.y7_true <= truth.y14_true) & (truth.y14_true <= truth.y30_true)).all()
        assert ((truth.p7_true <= truth.p14_true) & (truth.p14_true <= truth.p30_true)).all()
        with pytest.raises(TruthError, match="missing"):
            true_labels(rows, events, risk.iloc[:10])
