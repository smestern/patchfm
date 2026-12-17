"""Forecast metrics in physical units (mV for CC/I0 responses, pA for VC).

Chronos-2 outputs quantiles, not sample paths, so spike metrics use the median forecast.
A smeared median under-counts spikes when the timing is uncertain, so read the spike
metrics together with CRPS and 10-90% coverage.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.signal import bessel, sosfiltfilt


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


@lru_cache(maxsize=8)
def _bessel(rate_hz: float, cutoff_khz: float) -> np.ndarray:
    return bessel(4, cutoff_khz * 1e3 / (rate_hz / 2), output="sos")


def dvdt_spikes(v: np.ndarray, rate_hz: float, *, dv_cutoff: float = 20.0, min_peak_mV: float = -30.0,
                min_height_mV: float = 10.0, thresh_frac: float = 0.05, max_rise_ms: float = 5.0,
                filter_khz: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Action potentials by the Allen Institute's dV/dt method (ipfx.spike_detector): (threshold, peak) indices.

    Upward crossings of dV/dt >= dv_cutoff (mV/ms, after a 4-pole Bessel low-pass at filter_khz), one per
    upstroke (dV/dt must turn negative in between). The peak is the maximum before the next crossing and must
    reach min_peak_mV and rise min_height_mV above the crossing, and the trace must fall min_height_mV from it
    before the next crossing (or end first): without that, the fast charging at the start of a large current
    step, which runs straight into the first spike, counts as a spike of its own. The threshold is refined back
    from the steepest point of the upstroke to where dV/dt falls below thresh_frac of it, and must be within
    max_rise_ms of the peak.

    Unlike spike_excursions, the trace needn't fall back below -20 mV between spikes, so trains on a depolarized
    plateau count (000008 at high currents, troughs near -17 mV). min_height_mV is 10 rather than ipfx's 2 so
    that ripples on a forecast median don't count; on recordings that drops under 2% of spikes. filter_khz is 3
    rather than ipfx's 10 because forecasts are rougher than recordings: at 10 kHz, patch-period noise on a forecast
    breaks the fall rule (v5 val medians: 92 spikes at 10 kHz, 114 at 3). Recordings barely change: 936 of the 944
    val spikes remain, none are added, and peak times don't move, since peaks are read off the unfiltered trace.
    """
    v = np.asarray(v, np.float64)
    x = sosfiltfilt(_bessel(rate_hz, filter_khz), v) if filter_khz * 2e3 < rate_hz and v.size > 64 else v
    dvdt = np.diff(x) * (rate_hz / 1e3)
    cross = np.flatnonzero((dvdt[:-1] < dv_cutoff) & (dvdt[1:] >= dv_cutoff)) + 1
    if cross.size:
        neg = np.flatnonzero(dvdt < 0)
        keep = [cross[0]]
        for c in cross[1:]:
            j = np.searchsorted(neg, keep[-1])
            if j < neg.size and neg[j] < c:
                keep.append(c)
        cross = np.array(keep)
    thresholds, peaks, prev_peak = [], [], 0
    for c, end in zip(cross, np.append(cross[1:], v.size)):
        p = c + int(np.argmax(v[c:end]))
        if v[p] < min_peak_mV or v[p] - v[c] < min_height_mV:
            continue
        if end < v.size and v[p:end].min() > v[p] - min_height_mV:
            continue
        up = c + int(np.argmax(dvdt[c:max(p, c + 1)]))
        t = up
        while t > prev_peak and dvdt[t - 1] > thresh_frac * dvdt[up]:
            t -= 1
        if p - t <= max_rise_ms * 1e-3 * rate_hz:
            thresholds.append(t)
            peaks.append(p)
        prev_peak = p
    return np.array(thresholds, np.int64), np.array(peaks, np.int64)


def van_rossum(true_ms: np.ndarray, pred_ms: np.ndarray, tau_ms: float = 5.0) -> float:
    """Squared van Rossum (2001) distance between two spike trains (times in ms).

    The integral of the squared difference between the trains convolved with exp(-t/tau), times 2/tau, so an
    unmatched isolated spike costs 1 and a spike moved by dt costs 2 (1 - exp(-|dt|/tau)). Exact, over all time.
    """
    a, b = np.asarray(true_ms, np.float64), np.asarray(pred_ms, np.float64)

    def k(x, y):
        return float(np.exp(-np.abs(x[:, None] - y[None, :]) / tau_ms).sum()) if x.size and y.size else 0.0

    return max(0.0, k(a, a) + k(b, b) - 2 * k(a, b))


def van_rossum_rate(rate: np.ndarray, spikes: np.ndarray, tau: float) -> float:
    """Squared van Rossum distance between a spike rate (expected spikes per sample) and a spike train (sample
    indices), with tau in samples, scaled like van_rossum: the integral of the squared difference of the
    exp(-t/tau)-filtered trains times 2/tau, including the decay after the end (exact: between samples the
    filtered trace decays exponentially). spike_head.van_rossum_loss is the same in torch, for training."""
    d = np.asarray(rate, np.float64).copy()
    np.add.at(d, spikes, -1.0)
    n = d.size
    k = np.exp(-np.arange(n) / tau)
    f2 = np.fft.irfft(np.fft.rfft(d, 2 * n) * np.fft.rfft(k, 2 * n), 2 * n)[:n] ** 2
    return float(-np.expm1(-2 / tau) * f2[:-1].sum() + f2[-1])


def emd(true_idx: np.ndarray, pred_idx: np.ndarray, n: int, dt_ms: float) -> float:
    """Earth mover's distance (Sihn & Kim 2019) between two spike trains given as sample indices in [0, n), each
    scaled to unit mass, in ms: the area between their cumulative distributions, which for equal counts is the
    mean displacement of matched spikes. Blind to the spike count, so read it with a count error. A train without
    spikes counts as uniform over the n samples, so forecasting none of k spikes costs a finite distance; two empty
    trains are 0 apart. spike_emd.emd is the same in torch."""
    def cdf(idx):
        idx = np.asarray(idx, np.int64)
        if idx.size == 0:
            return np.arange(1, n + 1) / n
        return np.cumsum(np.bincount(idx, minlength=n)[:n]) / idx.size

    return float(np.abs(cdf(true_idx) - cdf(pred_idx)).sum() * dt_ms)


def emd_kept(true_idx: np.ndarray, pred: np.ndarray, n: int, dt_ms: float) -> float:
    """Earth mover's distance with spike counts kept, in spike-ms: sum_t |N_pred(t) - N_true(t)| dt over the
    cumulative counts, so spikes one train lacks are moved to the end of the n samples (a missed or extra spike at t
    costs the time left after it). true_idx are spike sample indices; pred is either spike indices too, or a
    per-sample rate [n] (expected spikes per sample, a spike head's forecast). spike_emd.transport is the same in
    torch."""
    def counts(x):
        x = np.asarray(x)
        if x.dtype.kind == "f" and x.size == n:
            return np.cumsum(x, dtype=np.float64)
        return np.cumsum(np.bincount(x.astype(np.int64), minlength=n)[:n], dtype=np.float64)

    return float(np.abs(counts(pred) - counts(true_idx)).sum() * dt_ms)


def coincidence_factor(true_idx: np.ndarray, pred_idx: np.ndarray, n_samples: int, rate_hz: float,
                       delta_ms: float = 2.0) -> float:
    """Kistler et al. (1997) coincidence factor: 1 for identical trains, ~0 at chance.

    Spikes are matched one-to-one within +/- delta. Returns NaN when neither train has spikes, and when the
    predicted rate reaches 1 / (2 delta) (250 Hz at 2 ms), where the chance correction is undefined: a noisy
    forecast trace (a sample-head sample) can have that many dV/dt spikes in the 20 ms early window.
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
    if norm <= 0:
        return float("nan")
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
                   delta_ms: float = 2.0, early_ms: float = 20.0, vr_tau_ms: float = 5.0,
                   rate: np.ndarray | None = None) -> pd.DataFrame:
    """One row per window. target [n, H] and q_preds [n, Q, H] in physical units.

    Spike metrics, and an RMSE that excludes true spikes padded by spike_window_ms on each
    side, are computed only for CC/I0 windows. The *_early spike metrics cover the first
    early_ms of the horizon, where spike timing still follows from the context, so a median
    forecast can contain spikes; over the whole horizon it smears them out.

    vr is the squared van Rossum distance (tau vr_tau_ms) between the spike peak times of the
    recording and of the median, both from dvdt_spikes; vr_none is the same against no spikes.
    Over a set of windows sum(vr) / sum(vr_none) is 0 for perfect timing and 1 for a forecast
    without spikes (vr_early and vr_early_none: spikes peaking in the first early_ms).

    emd is the earth mover's distance in ms between the same two trains, each scaled to unit mass (see emd),
    and emd_none the same against no spikes (uniform); emd_early and emd_early_none over the first early_ms.
    sum(emd) / sum(emd_none) reads like the van Rossum ratio, but ignores spike counts. kemd, kemd_none, kemd_early
    and kemd_early_none are the earth mover's distance with counts kept (emd_kept, spike-ms), which does count them.

    rate [n, H], a spike head's forecast (expected spikes per sample), adds rate_vr and rate_vr_early (its van
    Rossum distance to the recorded train, against the same *_none) and rate_count (expected spikes, against
    n_spikes_dvdt), and rate_kemd and rate_kemd_early (its emd_kept, against the same kemd*_none).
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
                                             "gamma_early", "peak_err_early", "vr", "vr_none", "vr_early",
                                             "vr_early_none", "n_spikes_dvdt", "emd", "emd_none", "emd_early",
                                             "emd_early_none", "kemd", "kemd_none", "kemd_early", "kemd_early_none")}
    if rate is not None:
        cols.update({c: np.full(n, np.nan) for c in ("rate_vr", "rate_vr_early", "rate_count", "rate_kemd",
                                                      "rate_kemd_early")})
    ms = rate_hz * 1e-3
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
        pk, pk_pred = dvdt_spikes(target[i], rate_hz)[1], dvdt_spikes(med[i], rate_hz)[1]
        t_true, t_pred = pk / ms, pk_pred / ms
        cols["n_spikes_dvdt"][i] = pk.size
        for sfx, a, b in (("", t_true, t_pred), ("_early", t_true[t_true < early_ms], t_pred[t_pred < early_ms])):
            cols[f"vr{sfx}"][i] = van_rossum(a, b, vr_tau_ms)
            cols[f"vr{sfx}_none"][i] = van_rossum(a, a[:0], vr_tau_ms)
        for sfx, a, b, length in (("", pk, pk_pred, h), ("_early", pk[pk < early], pk_pred[pk_pred < early], early)):
            cols[f"emd{sfx}"][i] = emd(a, b, length, 1 / ms)
            cols[f"emd{sfx}_none"][i] = emd(a, a[:0], length, 1 / ms)
            cols[f"kemd{sfx}"][i] = emd_kept(a, b, length, 1 / ms)
            cols[f"kemd{sfx}_none"][i] = emd_kept(a, a[:0], length, 1 / ms)
        if rate is not None:
            tau = vr_tau_ms * ms
            cols["rate_vr"][i] = van_rossum_rate(rate[i], pk, tau)
            cols["rate_vr_early"][i] = van_rossum_rate(rate[i, :early], pk[pk < early], tau)
            cols["rate_count"][i] = rate[i].sum()
            cols["rate_kemd"][i] = emd_kept(pk, rate[i].astype(np.float64), h, 1 / ms)
            cols["rate_kemd_early"][i] = emd_kept(pk[pk < early], rate[i, :early].astype(np.float64), early, 1 / ms)
    for c, v in cols.items():
        out[c] = v
    return out
