"""Minor stops: Poisson counts with a wear precursor signal (SIMULATOR_SPEC §4, §12)."""
from __future__ import annotations

import numpy as np

from .config import MinorStopParams
from .failure import ModeTable


def precursor_signal(v: np.ndarray, modes: ModeTable, params: MinorStopParams) -> np.ndarray:
    """s_i = mean of v_m / eta_m over the precursor modes the machine has."""
    cols = [modes.index(k) for k in params.precursor_modes]
    avail = modes.available[:, cols]
    ratio = np.where(avail, v[:, cols] / np.where(avail, modes.eta[:, cols], 1.0), 0.0)
    return ratio.sum(axis=1) / np.maximum(avail.sum(axis=1), 1)


def minor_stop_rate(v: np.ndarray, hours: np.ndarray, modes: ModeTable, params: MinorStopParams) -> np.ndarray:
    """Expected minor stops today: lambda0 * hours * (1 + gamma * s)."""
    return params.lambda0_per_hour * hours * (1.0 + params.gamma * precursor_signal(v, modes, params))
