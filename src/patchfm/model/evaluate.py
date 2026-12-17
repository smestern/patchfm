"""Run a model over a fixed window set; per-window metrics, summaries and example plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch

from patchfm.data.shards import ShardStore
from patchfm.model.calibration import apply_spread_scales
from patchfm.model.chronos2 import forward, quantile_levels, to_device
from patchfm.model.metrics import window_metrics
from patchfm.model.windows import (RESP, STIM, anchors, chronos2_batch, prepare, prepare_support,
                                   response_loc_scale, spike_trains, to_physical)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

META_COLUMNS = ("dandiset_id", "clamp_mode", "stim_family", "cell_idx", "split")
SUMMARY_METRICS = ("crps", "mae_median", "rmse_median", "rmse_subthreshold", "coverage_80", "below_q10", "above_q90",
                   "n_spikes_true", "n_spikes_pred", "gamma", "gamma_early", "peak_err_early")


def _forecasts(model, norm, store, windows, rows, context_len, horizon, batch_size, loss_space, device, support=None,
               support_mode="rows", spike_emd=None, samples=True):
    """(start, windows, rows, loss, quantiles [b, Q, H] in mV/pA, spike rate [b, H] or None, samples [b, m, H] in
    mV/pA or None) per batch, with the model in eval mode. Samples come from a sample head, seeded per batch so
    evaluations are repeatable. support: (windows [n, k, >= C+H, 2], rows [n, k]) from other sweeps of each window's
    cell, or None. A model with a spike head gets the windows' spike trains, so its loss includes that head's;
    spike_emd (spike_emd.SpikeEMD) adds that loss on the median."""
    was_training = model.training
    model.eval()
    length = context_len + horizon
    head = hasattr(model, "spike_head")
    sampler = getattr(model, "sample_head", None) if samples else None
    mV = (spike_emd is not None and spike_emd.weight) or (sampler is not None and getattr(sampler, "spike_weight", 0))
    try:
        for s in range(0, len(rows), batch_size):
            w, r = windows[s:s + batch_size, :length], rows[s:s + batch_size]
            sup = None if support is None else prepare_support(
                store, (support[0][s:s + batch_size], support[1][s:s + batch_size]), norm, context_len, length)
            b = chronos2_batch(prepare(store, w, r, norm, context_len), context_len, horizon, sup, support_mode)
            if head:
                b["spike_train"] = spike_trains(store, w, r, context_len)
            if mV:
                b["resp_loc_scale"] = response_loc_scale(store, w, r, norm, context_len)
            b = to_device(b, device)
            res = {}
            if sampler is not None:
                torch.manual_seed(s)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(device).startswith("cuda")):
                loss, q, rate = forward(model, b, loss_space, spike_emd, out=res if sampler is not None else None)
            anchor = anchors(w, context_len)
            yield (s, w, r, loss, to_physical(store, q.float().cpu().numpy(), r, norm, anchor=anchor),
                   None if rate is None else rate.float().cpu().numpy(),
                   None if sampler is None else to_physical(store, res["samples"].float().cpu().numpy(), r, norm,
                                                            anchor=anchor))
    finally:
        model.train(was_training)


def predict_quantiles(model, norm: str, store: ShardStore, windows: np.ndarray, rows: np.ndarray, context_len: int,
                      horizon: int, *, batch_size: int = 16, support=None, support_mode: str = "rows",
                      device="cuda") -> np.ndarray:
    """Raw (uncalibrated) quantile forecasts [n, Q, H] in mV/pA."""
    return np.concatenate([f[4] for f in _forecasts(model, norm, store, windows, rows, context_len, horizon,
                                                    batch_size, "arcsinh", device, support, support_mode)])


def evaluate(model, norm: str, store: ShardStore, windows: np.ndarray, rows: np.ndarray, context_len: int,
             horizon: int, *, batch_size: int = 16, n_examples: int = 8, spike_threshold_mV: float = -20.0,
             early_ms: float = 20.0, loss_space: str = "arcsinh", calibration: np.ndarray | None = None,
             support=None, support_mode: str = "rows", spike_emd=None, samples: bool = True,
             device="cuda") -> tuple[pd.DataFrame, dict]:
    """Model and persistence metrics per window, plus the mean loss (in loss_space) and examples to plot.

    windows [n, >= C+H, 2] in mV/pA; each window's first C+H samples are used.
    Persistence repeats the last context value (its CRPS is the MAE). calibration: spread scales per
    quantile level (patchfm.model.calibration), applied before the metrics; the loss is the model's own.
    support: windows from other sweeps of each window's cell, for models trained with them (as extra
    rows or for the cell embedder: support_mode). A model with a spike head also gets its rate scored
    (window_metrics' rate_* columns) and drawn in the examples. spike_emd: the spike_emd loss a model was trained
    with, so the loss here includes it (the metrics don't depend on it). samples False skips a sample head's samples
    and their s_* metrics (a flow head's sampling takes most of an evaluation's time).
    """
    windows = windows[:, :context_len + horizon]
    quantiles = quantile_levels(model)
    lv = {q: int(np.argmin(np.abs(quantiles - q))) for q in (0.1, 0.5, 0.9)}
    modes = store.sweeps["clamp_mode"].to_numpy()[rows]
    frames, losses, kept = [], [], {}
    want = _example_picks(store, windows, rows, context_len, n_examples, spike_threshold_mV)
    for s, w, r, loss, q, rate, smp in _forecasts(model, norm, store, windows, rows, context_len, horizon, batch_size,
                                             loss_space, device, support, support_mode, spike_emd, samples):
        if calibration is not None:
            q = apply_spread_scales(q, quantiles, calibration)
        target = w[:, context_len:, RESP]
        m = window_metrics(target, q, quantiles, modes[s:s + batch_size], store.rate_hz,
                           spike_threshold_mV=spike_threshold_mV, early_ms=early_ms, rate=rate)
        last = np.repeat(w[:, context_len - 1:context_len, RESP][:, None], horizon, axis=2)
        p = window_metrics(target, last, np.array([0.5], np.float32), modes[s:s + batch_size], store.rate_hz,
                           spike_threshold_mV=spike_threshold_mV, early_ms=early_ms)
        parts = [m, p.add_prefix("pers_")]
        if smp is not None:   # one sample scored as a forecast trace (spike metrics), and the samples' CRPS
            sm = window_metrics(target, smp[:, :1], np.array([0.5], np.float32), modes[s:s + batch_size],
                                store.rate_hz, spike_threshold_mV=spike_threshold_mV, early_ms=early_ms)
            sm["crps"] = sample_crps(smp, target)
            parts.append(sm.add_prefix("s_"))
        frames.append(pd.concat(parts, axis=1))
        losses.append(float(loss) * len(r))
        for j in range(len(r)):
            if s + j in want:
                kept[s + j] = {"window": w[j], "row": int(r[j]),
                               "q10": q[j, lv[0.1]], "q50": q[j, lv[0.5]], "q90": q[j, lv[0.9]]}
                if rate is not None:
                    kept[s + j]["rate"] = rate[j]
                if smp is not None:
                    kept[s + j]["samples"] = smp[j, :3]
    df = pd.concat(frames, ignore_index=True)
    meta = store.sweeps.iloc[rows][list(META_COLUMNS)].reset_index()
    df = pd.concat([meta.rename(columns={"index": "row"}), df], axis=1)
    return df, {"loss": sum(losses) / len(rows), "examples": [kept[i] for i in sorted(kept)]}


def sample_crps(samples: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Per window [n]: the CRPS of samples [n, m, H] against target [n, H] (the unbiased estimate,
    E|X - y| - E|X - X'| / 2 with X' != X), averaged over the horizon."""
    m = samples.shape[1]
    fit = np.abs(samples - target[:, None]).mean(1)
    spread = np.abs(samples[:, :, None] - samples[:, None]).sum((1, 2)) / (m * (m - 1))
    return (fit - spread / 2).mean(-1)


def _example_picks(store, windows, rows, context_len, n, threshold) -> set[int]:
    """Up to n/2 CC/I0 windows that reach spike threshold in the horizon and the rest that don't,
    taken round-robin across dandisets."""
    modes = store.sweeps["clamp_mode"].to_numpy()[rows]
    dsets = store.sweeps["dandiset_id"].to_numpy()[rows]
    cc = np.isin(modes, ["CC", "I0"])
    spiking = cc & (windows[:, context_len:, RESP].max(axis=1) >= threshold)
    picks = []
    for mask, k in ((spiking, n // 2), (cc & ~spiking, n - n // 2)):
        queues = [list(np.flatnonzero(mask & (dsets == d))) for d in np.unique(dsets)]
        while k > 0 and any(queues):
            for q in queues:
                if q and k > 0:
                    picks.append(int(q.pop(0)))
                    k -= 1
    return set(picks)


def summarize(df: pd.DataFrame, by=("dandiset_id", "clamp_mode")) -> pd.DataFrame:
    """Mean of each metric per group (NaN-aware), model next to persistence, plus window counts."""
    cols = [c for c in SUMMARY_METRICS if c in df] + [f"pers_{c}" for c in ("crps", "rmse_median", "gamma") if f"pers_{c}" in df]
    g = df.groupby(list(by)) if by else df.assign(_all="all").groupby("_all")
    out = g[cols].mean()
    out.insert(0, "windows", g.size())
    return out


def headline(df: pd.DataFrame, loss: float) -> dict:
    """Scalars for logging: loss plus CC/I0 means (mV)."""
    cc = df[df.clamp_mode.isin(["CC", "I0"])]
    out = {"loss": loss}
    for c in ("crps", "rmse_median", "rmse_subthreshold", "coverage_80", "below_q10", "above_q90", "gamma",
              "gamma_early", "peak_err_early", "pers_crps"):
        if c in cc and cc[c].notna().any():
            out[f"cc_{c}"] = float(cc[c].mean())
    spk = cc[cc.n_spikes_true > 0]
    if len(spk):
        out["cc_spike_count_err"] = float((spk.n_spikes_pred - spk.n_spikes_true).abs().mean())
    if "s_crps" in cc:   # a sample head: its CRPS, and one sample scored as a trace
        for c in ("crps", "rmse_median", "rmse_subthreshold", "gamma", "gamma_early", "peak_err_early"):
            if cc[f"s_{c}"].notna().any():
                out[f"cc_s_{c}"] = float(cc[f"s_{c}"].mean())
        if len(spk):
            out["cc_s_spike_count_err"] = float((spk.s_n_spikes_pred - spk.n_spikes_true).abs().mean())
        for c in ("vr", "vr_early", "kemd", "kemd_early"):
            if f"s_{c}" in cc and cc[f"{c}_none"].sum() > 0:
                out[f"cc_s_{c}"] = float(cc[f"s_{c}"].sum() / cc[f"{c}_none"].sum())
    # van Rossum and earth mover's distance (unit mass; counts kept: kemd) relative to forecasting no spikes:
    # 0 perfect, 1 no better
    for c in ("vr", "vr_early", "emd", "emd_early", "kemd", "kemd_early"):
        for pre in ("", "rate_"):
            if f"{pre}{c}" in cc and f"{c}_none" in cc and cc[f"{c}_none"].sum() > 0:
                out[f"cc_{pre}{c}"] = float(cc[f"{pre}{c}"].sum() / cc[f"{c}_none"].sum())
    if "rate_count" in cc and cc.n_spikes_dvdt.sum() > 0:   # expected spikes / recorded: 1 when calibrated
        out["cc_rate_count"] = float(cc.rate_count.sum() / cc.n_spikes_dvdt.sum())
    return out


def plot_examples(examples: list[dict], store: ShardStore, context_len: int, out: Path, title: str,
                  show_context_ms: float = 40.0) -> None:
    if not examples:
        return
    units = store.manifest["units"]
    s = store.sweeps
    ncol = min(4, len(examples))
    nrow = -(-len(examples) // ncol)
    fig, ax = plt.subplots(2 * nrow, ncol, figsize=(4.2 * ncol, 4.0 * nrow), squeeze=False,
                           gridspec_kw={"height_ratios": [3, 1] * nrow})
    tail = int(show_context_ms * 1e-3 * store.rate_hz)
    for k, ex in enumerate(examples):
        a, b = ax[2 * (k // ncol), k % ncol], ax[2 * (k // ncol) + 1, k % ncol]
        w, i = ex["window"], ex["row"]
        t0 = context_len - min(tail, context_len)
        t = (np.arange(t0, len(w)) - context_len) / store.rate_hz * 1e3
        th = np.arange(len(w) - context_len) / store.rate_hz * 1e3
        a.plot(t, w[t0:, RESP], color="k", lw=0.6, label="recorded")
        a.fill_between(th, ex["q10"], ex["q90"], color="C0", alpha=0.3, lw=0, label="10-90%")
        for n_s, smp in enumerate(ex.get("samples", ())):
            a.plot(th, smp, color=("C2", "C4", "C5")[n_s % 3], lw=0.5, alpha=0.8, label="samples" if n_s == 0 else None)
        a.plot(th, ex["q50"], color="C0", lw=0.7, label="median")
        a.axvline(0, color="0.6", lw=0.5, ls="--")
        if "rate" in ex:   # spike head: expected spikes per ms
            per_ms = ex["rate"] * store.rate_hz * 1e-3
            c = a.twinx()
            c.fill_between(th, per_ms, color="C3", alpha=0.35, lw=0)
            c.set_ylim(0, max(0.5, float(per_ms.max()) * 1.1))
            c.set_ylabel("spike rate (/ms)", fontsize=7, color="C3")
        b.plot(t, w[t0:, STIM], color="C1", lw=0.6)
        b.axvline(0, color="0.6", lw=0.5, ls="--")
        mode = s.clamp_mode.iloc[i]
        a.set_title(f"{s.dandiset_id.iloc[i]} {mode} | {s.stim_family.iloc[i]}\ncell {s.cell_idx.iloc[i]}", fontsize=7)
        a.set_ylabel(units[mode]["response"], fontsize=7)
        b.set_ylabel(units[mode]["stimulus"], fontsize=7)
        b.set_xlabel("ms from forecast start", fontsize=7)
        if k == 0:
            a.legend(fontsize=6, loc="upper left")
    for k in range(len(examples), nrow * ncol):
        ax[2 * (k // ncol), k % ncol].axis("off")
        ax[2 * (k // ncol) + 1, k % ncol].axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
