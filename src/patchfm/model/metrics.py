"""Forecast metrics in physical units (mV for CC/I0 responses, pA for VC).

Chronos-2 outputs quantiles, not sample paths, so spike metrics use the median forecast.
A smeared median under-counts spikes when the timing is uncertain, so read the spike
metrics together with CRPS and 10-90% coverage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def crps(q_preds: np.ndarray, target: np.ndarray, quantiles: np.ndarray) -> np.ndarray:
    """Quantile-averaged pinball loss x2 (a discretized CRPS) per window, mean over the horizon.

    q_preds [n, Q, H], target [n, H]. For a point forecast (Q=1, level 0.5) this is the MAE.
    """
    q = np.asarray(quantiles, np.float32)[None, :, None]
    diff = target[:, None, :] - q_preds
    return 2 * np.maximum(q * diff, (q - 1) * diff).mean(axis=(1, 2))


def spike_excursions(v: np.ndarray, rate_hz: float, threshold_mV: float = -20.0, min_height_mV: float = 10.0,
                     max_width_ms: float = 5.0, refractory_ms: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Action potentials as excursions above threshold: (onset, offset) sample indices.

    An excursion counts if it peaks at least min_height_mV above threshold, which drops noise
    flickering across the threshold, and comes back down within max_width_ms, which drops
    depolarization block (some cells sit above -20 mV for a whole large step). Onsets are at
    least refractory_ms apart. An excursion still above threshold when the trace ends counts
    if it is shorter than max_width_ms so far.
    """
    above = v >= threshold_mV
    edges = np.diff(above.astype(np.int8))
    up = np.flatnonzero(edges == 1) + 1
    if up.size == 0:
        return up, up
    downs = np.append(np.flatnonzero(edges == -1) + 1, v.size)
    down = downs[np.searchsorted(downs, up)]
    bounds = np.empty(2 * up.size, np.int64)
    bounds[0::2], bounds[1::2] = up, down
    peak = np.maximum.reduceat(v, bounds[:-1] if bounds[-1] == v.size else bounds)[0::2]
    keep = (peak >= threshold_mV + min_height_mV) & (down - up <= max_width_ms * 1e-3 * rate_hz)
    up, down = up[keep], down[keep]
    if up.size > 1:
        min_gap, last, sel = refractory_ms * 1e-3 * rate_hz, up[0], [0]
        for j in range(1, up.size):
            if up[j] - last >= min_gap:
                sel.append(j)
                last = up[j]
        up, down = up[sel], down[sel]
    return up, down


def detect_spikes(v: np.ndarray, rate_hz: float, threshold_mV: float = -20.0, **kw) -> np.ndarray:
    """Spike onset indices (upward threshold crossings); see spike_excursions."""
    return spike_excursions(v, rate_hz, threshold_mV, **kw)[0]


def coincidence_factor(true_idx: np.ndarray, pred_idx: np.ndarray, n_samples: int, rate_hz: float,
                       delta_ms: float = 2.0) -> float:
    """Kistler et al. (1997) coincidence factor: 1 for identical trains, ~0 at chance.

    Spikes are matched one-to-one within +/- delta. Returns NaN when neither train has spikes.
    """
    n_d, n_m = len(true_idx), len(pred_idx)
    if n_d + n_m == 0:
        return float("nan")
    delta = delta_ms * 1e-3 * rate_hz
    used = np.zeros(n_m, bool)
    coinc = 0
    for t in true_idx:
        for j in np.flatnonzero(~used & (np.abs(pred_idx - t) <= delta)):
            used[j] = True
            coinc += 1
            break
    nu = n_m / (n_samples / rate_hz)
    expected = 2 * nu * delta_ms * 1e-3 * n_d
    norm = 1 - 2 * nu * delta_ms * 1e-3
    return float((coinc - expected) / (0.5 * (n_d + n_m)) / norm)


def spike_mask(starts: np.ndarray, ends: np.ndarray, n: int, pad: int) -> np.ndarray:
    """True from pad samples before each spike onset to pad samples after its offset."""
    m = np.zeros(n, bool)
    for a, b in zip(starts, ends):
        m[max(0, a - pad):b + pad] = True
    return m


def peak_shortfall(target: np.ndarray, pred: np.ndarray, starts: np.ndarray, ends: np.ndarray, pad: int) -> float:
    """Mean over true spikes of (true peak - highest prediction within pad samples of the spike), in
    the trace's units. Positive when the forecast undershoots. NaN without spikes.

    Unlike spike detection on the forecast, this moves before the forecast crosses threshold.
    """
    if starts.size == 0:
        return float("nan")
    gaps = [target[a:b].max() - pred[max(0, a - pad):b + pad].max() for a, b in zip(starts, ends)]
    return float(np.mean(gaps))


def window_metrics(target: np.ndarray, q_preds: np.ndarray, quantiles: np.ndarray, clamp_modes: np.ndarray,
                   rate_hz: float, *, spike_threshold_mV: float = -20.0, spike_window_ms: float = 2.0,
                   delta_ms: float = 2.0, early_ms: float = 20.0) -> pd.DataFrame:
    """One row per window. target [n, H] and q_preds [n, Q, H] in physical units.

    Spike metrics, and an RMSE that excludes true spikes padded by spike_window_ms on each
    side, are computed only for CC/I0 windows. The *_early spike metrics cover the first
    early_ms of the horizon, where spike timing still follows from the context, so a median
    forecast can contain spikes; over the whole horizon it smears them out.
    """
    quantiles = np.asarray(quantiles, np.float32)
    level = {q: int(np.argmin(np.abs(quantiles - q))) for q in (0.1, 0.5, 0.9)}
    has_band = all(np.isclose(quantiles[level[q]], q) for q in (0.1, 0.9))
    med = q_preds[:, level[0.5]]
    out = pd.DataFrame({
        "crps": crps(q_preds, target, quantiles),
        "mae_median": np.abs(med - target).mean(axis=1),
        "rmse_median": np.sqrt(((med - target) ** 2).mean(axis=1)),
    })
    if has_band:
        lo, hi = q_preds[:, level[0.1]], q_preds[:, level[0.9]]
        out["coverage_80"] = ((target >= lo) & (target <= hi)).mean(axis=1)
        # 0.1 each when calibrated: both high means bands too narrow, one high means a biased forecast
        out["below_q10"] = (target < lo).mean(axis=1)
        out["above_q90"] = (target > hi).mean(axis=1)
    n, h = target.shape
    half = int(round(spike_window_ms * 1e-3 * rate_hz))
    early = min(h, int(round(early_ms * 1e-3 * rate_hz)))
    cols = {c: np.full(n, np.nan) for c in ("rmse_subthreshold", "n_spikes_true", "n_spikes_pred", "gamma",
                                             "gamma_early", "peak_err_early")}
    for i in np.flatnonzero(np.isin(clamp_modes, ["CC", "I0"])):
        st, st_end = spike_excursions(target[i], rate_hz, spike_threshold_mV)
        sp = detect_spikes(med[i], rate_hz, spike_threshold_mV)
        keep = ~spike_mask(st, st_end, h, half)
        if keep.any():
            cols["rmse_subthreshold"][i] = np.sqrt(((med[i, keep] - target[i, keep]) ** 2).mean())
        cols["n_spikes_true"][i], cols["n_spikes_pred"][i] = st.size, sp.size
        cols["gamma"][i] = coincidence_factor(st, sp, h, rate_hz, delta_ms)
        est, est_end = spike_excursions(target[i, :early], rate_hz, spike_threshold_mV)
        esp = detect_spikes(med[i, :early], rate_hz, spike_threshold_mV)
        cols["gamma_early"][i] = coincidence_factor(est, esp, early, rate_hz, delta_ms)
        cols["peak_err_early"][i] = peak_shortfall(target[i], med[i], est, est_end, half)
    for c, v in cols.items():
        out[c] = v
    return out
