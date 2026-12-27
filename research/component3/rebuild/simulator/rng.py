"""Named, independent random streams.

Each process draws from its own child of ``SeedSequence(seed)``. The child for a
name is fixed by its position in ``STREAM_NAMES``, so:

* the same seed always gives the same draws per stream;
* changing how much one stream is used (e.g. a different minor-stop rate or a
  recording knob) never shifts any other stream;
* new streams must be appended at the END of the tuple, never inserted.

Streams before ``FIRST_RECORDING_STREAM`` generate the true history; the
recording layer uses only the streams after it.
"""
from __future__ import annotations

import numpy as np

STREAM_NAMES: tuple[str, ...] = (
    # true history
    "fleet",
    "pm_schedule",
    "failure_draw",
    "failure_mode",
    "repair_effect",
    "breakdown_detail",
    "pm_detail",
    "minor_count",
    "minor_detail",
    # recording layer
    "rec_window",
    "rec_line_mult",
    "rec_logged",
    "rec_fault_missing",
    "rec_misclass",
    "rec_misclass_pick",
    "rec_downtime_missing",
    "rec_component_missing",
    "rec_early_end",
    "rec_wait_missing",
)
FIRST_RECORDING_STREAM = "rec_window"


def make_streams(seed: int) -> dict[str, np.random.Generator]:
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
    children = np.random.SeedSequence(int(seed)).spawn(len(STREAM_NAMES))
    return {name: np.random.Generator(np.random.PCG64(child)) for name, child in zip(STREAM_NAMES, children)}


def true_stream_names() -> tuple[str, ...]:
    return STREAM_NAMES[: STREAM_NAMES.index(FIRST_RECORDING_STREAM)]


def recording_stream_names() -> tuple[str, ...]:
    return STREAM_NAMES[STREAM_NAMES.index(FIRST_RECORDING_STREAM):]
