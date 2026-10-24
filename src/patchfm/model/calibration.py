"""Post-hoc calibration of quantile forecasts.

c2_ft_v4's 10-90% band covered only 0.67-0.74 of val points, with misses about equal on both sides
and on data it trained on too: the quantiles sit too close to the median. Each level's distance from
the median gets its own factor, q'_tau = q50 + s_tau * (q_tau - q50), with s_tau minimizing that
level's pinball loss on windows the model didn't train on (held-out sweeps). The median is unchanged.
The factors are stored next to the checkpoint in calibration.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

CALIB_FILE = "calibration.json"


def _median_index(quantiles: np.ndarray) -> int:
    i50 = int(np.argmin(np.abs(np.asarray(quantiles) - 0.5)))
    if not np.isclose(quantiles[i50], 0.5):
        raise ValueError("calibration scales distances from the median, but 0.5 is not among the levels")
    return i50


def fit_spread_scales(q: np.ndarray, target: np.ndarray, quantiles: np.ndarray, lo: float = 0.05,
                      hi: float = 20.0, iters: int = 30) -> np.ndarray:
    """Scale per level [Q] (1 for the median) minimizing each level's pinball loss.

    q [n, Q, H] and target [n, H] in the same units. The loss of level tau as a function of its
    scale s is convex, with derivative mean(d * (1[r < s d] - tau)) for r = target - median and
    d = q_tau - median, so the minimum is found by bisection on that derivative.
    """
    quantiles = np.asarray(quantiles, np.float64)
    i50 = _median_index(quantiles)
    med = q[:, i50]
    r = (target - med).ravel().astype(np.float64)
    scales = np.ones(len(quantiles))
    for k, tau in enumerate(quantiles):
        if k == i50:
            continue
        d = (q[:, k] - med).ravel().astype(np.float64)
        a, b = lo, hi
        for _ in range(iters):
            s = 0.5 * (a + b)
            if np.mean(d * ((r < s * d) - tau)) < 0:
                a = s
            else:
                b = s
        scales[k] = 0.5 * (a + b)
    return scales


def apply_spread_scales(q: np.ndarray, quantiles: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """q [n, Q, ...] with each level's distance from the median scaled; levels re-sorted in case
    different scales made neighbouring levels cross."""
    i50 = _median_index(np.asarray(quantiles))
    med = q[:, i50:i50 + 1]
    shape = (1, -1) + (1,) * (q.ndim - 2)
    out = med + np.asarray(scales, q.dtype).reshape(shape) * (q - med)
    return np.sort(out, axis=1)


def save_calibration(ckpt: Path, quantiles: np.ndarray, scales: np.ndarray, info: dict) -> Path:
    path = Path(ckpt) / CALIB_FILE
    path.write_text(json.dumps({"method": "spread scales around the median (patchfm.model.calibration)",
                                "quantiles": [float(x) for x in quantiles], "scales": [float(x) for x in scales],
                                **info}, indent=1, default=str))
    return path


def load_calibration(ckpt: Path, quantiles: np.ndarray) -> np.ndarray | None:
    """The checkpoint's scales, or None if it has no calibration.json."""
    path = Path(ckpt) / CALIB_FILE
    if not path.exists():
        return None
    cal = json.loads(path.read_text())
    if len(cal["quantiles"]) != len(quantiles) or not np.allclose(cal["quantiles"], quantiles):
        raise ValueError(f"{path} was fitted for quantiles {cal['quantiles']}, the model has {list(quantiles)}")
    return np.asarray(cal["scales"], np.float32)
