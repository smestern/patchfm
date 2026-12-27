"""Shard windows -> Chronos-2 batches.

One example is one Chronos-2 *group*: two rows with the same group id.
  row 2i    stimulus, a known covariate: its future values go in future_covariates
  row 2i+1  response, the target: future_covariates NaN, future values in future_target
Chronos-2's loss masks known covariates, so only the response is scored.
With support windows (other sweeps of the same cell, SupportSampler), each support adds its
stimulus and response rows to the group as known covariates, past and future both given, so
the model can read how this cell responds: the model is never told which cell it is.

norm="fixed" feeds windows normalized with the manifest's train-split stats per clamp mode
(ShardStore.norm_params) and disables Chronos-2's per-row scaling (chronos2.FixedNorm).
Chronos-2's own scaling divides each row by its context std: a CC stimulus that is zero
before a step gets scale 1e-5, and a quiet baseline turns the spikes that follow into
~500-sigma values. It also discards absolute Vm. norm="instance" feeds mV/pA and keeps
Chronos-2's scaling, for comparison with the stock model.

norm="anchored" is "fixed" with the response measured from its last context value,
(v - v[C-1]) / std, so every forecast starts from 0 and the model never sees absolute Vm.
With "fixed", forecasts were pulled toward the train-split mean (-60.8 mV): +0.1 to +0.6 mV
too high when starting below -61 mV and too low above -55 mV, already in the first ms
(c2_ft_v3), which left quiet traces below the 10% quantile 38% of the time.
"""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch

from patchfm.data.shards import ShardStore
from patchfm.data.stimuli import KINDS, load_stimuli
from patchfm.model.metrics import detect_spikes, dvdt_spikes

STIM, RESP = 0, 1
PATCH = 16  # Chronos-2 input/output patch size
NORMS = ("fixed", "anchored", "instance")
PRENORMALIZED = ("fixed", "anchored")   # normalized here, with Chronos-2's own scaling off (chronos2.FixedNorm)
SUPPORT_SEED = 7919   # extra rng seed component for support draws, separate from the target windows
SUPPORT_MODES = ("rows", "embed")   # support windows as extra known rows, or to the cell embedder
# The windows whose stimulus varies most; one per kind and range of currents; or half of them nearest to the target's
SUPPORT_PICKS = ("varied", "spread", "near")
# Windows from rest, by kind of stimulus. Evenly over sweeps, 000008's steps would be most of them.
REST_SHARES = {"step": 0.5, "pulse": 0.2, "wave": 0.2, "ramp": 0.1}


def range_stats(norm_stats: dict, response_range_mV, modes=("CC", "I0")) -> dict:
    """norm_stats with the current-clamp response mapped from response_range_mV onto [-1, 1].

    The manifest's stats centre Vm on the train mean (-60.8 mV), which is also where forecasts drift
    (c2_ft_v4): a range of (-140, 80) mV moves the model's zero to -30 mV and keeps spike peaks
    (+30 mV -> 0.55) out of the arcsinh's compressed range (4.9 with the manifest's std).
    """
    lo, hi = (float(x) for x in response_range_mV)
    out = copy.deepcopy(norm_stats)
    for mode in modes:
        if mode in out:
            out[mode]["response"] = {"mean": (lo + hi) / 2, "std": (hi - lo) / 2}
    return out


def anchors(windows: np.ndarray, context_len: int) -> np.ndarray:
    """The response's last context value per window [n]: the zero of norm "anchored"."""
    return windows[:, context_len - 1, RESP].astype(np.float32)


def _loc_scale(store: ShardStore, rows: np.ndarray, norm: str, anchor: np.ndarray | None):
    if norm not in PRENORMALIZED:
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    mean, std = store.norm_params(rows)
    if norm == "anchored":
        if anchor is None:
            raise ValueError('norm "anchored" needs the anchors (last context value of each response)')
        mean[:, RESP] = anchor
    return mean, std


def prepare(store: ShardStore, windows: np.ndarray, rows: np.ndarray, norm: str,
            context_len: int | None = None) -> np.ndarray:
    """Windows [n, L, 2] in mV/pA -> model input values. "anchored" needs context_len."""
    if norm == "instance":
        return windows.astype(np.float32, copy=False)
    anchor = anchors(windows, context_len) if norm == "anchored" and context_len else None
    mean, std = _loc_scale(store, rows, norm, anchor)
    return (windows - mean[:, None]) / std[:, None]


def to_physical(store: ShardStore, x: np.ndarray, rows: np.ndarray, norm: str, channel: int = RESP,
                anchor: np.ndarray | None = None) -> np.ndarray:
    """One channel in model units, [n, ...] -> mV/pA. "anchored" needs the windows' anchors."""
    if norm == "instance":
        return x
    mean, std = _loc_scale(store, rows, norm, anchor)
    shape = (-1,) + (1,) * (x.ndim - 1)
    return x * std[:, channel].reshape(shape) + mean[:, channel].reshape(shape)


def has_spike(store: ShardStore, windows: np.ndarray, context_len: int) -> np.ndarray:
    """[n] bool: at least one spike (metrics.spike_excursions) in each window's horizon. CC/I0 windows in mV."""
    horizon = windows[:, context_len:, RESP]
    out = horizon.max(axis=1) >= -10.0                     # a spike peaks >= 10 mV above the -20 mV threshold
    for i in np.flatnonzero(out):
        out[i] = detect_spikes(horizon[i], store.rate_hz).size > 0
    return out


def random_round(rng: np.random.Generator, x: float) -> int:
    """x rounded up or down at random, so it holds on average. Whole numbers draw nothing from rng."""
    k = round(x)
    return k if abs(x - k) <= 1e-9 else int(x) + int(rng.random() < x - int(x))


def sample_with_spikes(store: ShardStore, rng: np.random.Generator, n: int, length: int, context_len: int,
                       spike_frac: float, max_rounds: int = 200, **filters) -> tuple[np.ndarray, np.ndarray]:
    """n windows like store.sample_windows, but spike_frac * n of them drawn among windows with a spike in the
    horizon (rejection sampling; ~9% of training windows have one). The rest are ordinary draws, so the
    natural mix stays in the batch. A fraction of a window is drawn at random, so the share holds on average:
    rounded, spike_frac 0.25 at batch size 2 was 0, and runs c2_ft_v7 to c2_flow_v3 had no oversampling."""
    k = random_round(rng, spike_frac * n)
    w, rows = store.sample_windows(rng, n - k, length, **filters)
    if k == 0:
        return w, rows
    got_w, got_r, have = [], [], 0
    for _ in range(max_rounds):
        cw, cr = store.sample_windows(rng, 4 * k, length, **filters)
        keep = has_spike(store, cw, context_len)
        got_w.append(cw[keep])
        got_r.append(cr[keep])
        have += int(keep.sum())
        if have >= k:
            break
    sw, sr = np.concatenate(got_w)[:k], np.concatenate(got_r)[:k]
    if len(sr) < k:                                        # a split without enough spikes: top up with ordinary draws
        fw, fr = store.sample_windows(rng, k - len(sr), length, **filters)
        sw, sr = np.concatenate([sw, fw]), np.concatenate([sr, fr])
    return np.concatenate([w, sw]), np.concatenate([rows, sr])


def rest_context(opening: np.ndarray, context_len: int) -> np.ndarray:
    """[context_len, 2] of rest ending where `opening` (the sweep's samples before the forecast, [k, 2]) ends: its last
    context_len samples, or, if it is shorter, the opening mirrored back and forth. Only for an opening at rest."""
    k = len(opening)
    if k >= context_len:
        return opening[k - context_len:]
    if k < 2:
        raise ValueError("rest_context needs at least 2 samples")
    back = np.arange(context_len)[::-1] % (2 * k)            # samples back from the forecast's start
    return opening[k - 1 - np.where(back < k, back, 2 * k - 1 - back)]


def sample_from_rest(store: ShardStore, stimuli, rng: np.random.Generator, n: int, length: int, context_len: int, *,
                     min_rest_ms: float = 32.0, max_lead_ms: float = 100.0, max_rounds: int = 200,
                     **filters) -> tuple[np.ndarray, np.ndarray]:
    """n windows like store.sample_windows whose forecast starts from rest, at most max_lead_ms before the sweep's main
    stimulus (stimuli: data.stimuli.load_stimuli): what the cell does has to come from its other sweeps. The kind of
    stimulus is drawn first (REST_SHARES), then a sweep of that kind. A rest shorter than the context is mirrored
    (rest_context), so stimuli that come earlier than context_len into a sweep are forecast too (all of 000008's do)."""
    horizon, ms = length - context_len, store.rate_hz / 1e3
    rows = store.rows(filters.get("split"), filters.get("clamp_modes"), filters.get("heldout"),
                      dandisets=filters.get("dandisets"))
    on, first, rest, kind = (stimuli[c].to_numpy() for c in ("on", "first", "rest", "kind"))
    lengths = store.sweeps["length"].to_numpy()
    least = int(min_rest_ms * ms)
    rows = rows[rest[rows] & (on[rows] >= least) & (lengths[rows] >= on[rows] + horizon)]
    of_kind = [(rows[kind[rows] == KINDS.index(k)], share) for k, share in REST_SHARES.items()]
    of_kind = [(r, share) for r, share in of_kind if r.size]
    if not of_kind:
        raise ValueError("no sweeps with a stimulus from rest match the filters")
    p = np.array([share for _, share in of_kind])
    out_w, out_r = [], []
    for _ in range(max_rounds * max(n, 1)):
        if len(out_w) == n:
            break
        i = int(rng.choice(of_kind[rng.choice(len(of_kind), p=p / p.sum())][0]))
        lead = int(rng.integers(0, min(int(max_lead_ms * ms), on[i] - least) + 1))
        start = int(on[i]) - lead
        if start < context_len and first[i] < start:
            continue                                         # a test pulse in an opening that would be mirrored
        x = store.window(i, max(0, start - context_len), min(start, context_len) + horizon)
        k = min(start, context_len)
        out_w.append(np.concatenate([rest_context(x[:k], context_len), x[k:]]))
        out_r.append(i)
    if len(out_w) < n:
        raise RuntimeError(f"found {len(out_w)} of {n} windows from rest")
    return (np.stack(out_w) if n else np.empty((0, length, 2), np.float32)), np.array(out_r, np.int64)


def chronos2_batch(x: np.ndarray, context_len: int, horizon: int, support: np.ndarray | None = None,
                   support_mode: str = "rows") -> dict:
    """Model-unit windows [n, C+H, 2] -> Chronos2Model.forward kwargs (numpy arrays).

    Each group's rows are the target's stimulus and response. With support [n, k, C+H, 2] and
    support_mode "rows", each support's stimulus and response follow as known covariates; with
    "embed", the supports go to the cell embedder as batch["embed_support"] instead. Only the target
    response is a target.
    """
    if support_mode not in SUPPORT_MODES:
        raise ValueError(f"support_mode must be one of {SUPPORT_MODES}, got {support_mode!r}")
    if support is not None and support_mode == "embed":
        out = chronos2_batch(x, context_len, horizon)
        out["embed_support"] = np.ascontiguousarray(support, dtype=np.float32)
        return out
    n, length, _ = x.shape
    if length != context_len + horizon:
        raise ValueError(f"window length {length} != context {context_len} + horizon {horizon}")
    if horizon % PATCH:
        raise ValueError(f"horizon {horizon} must be a multiple of the patch size {PATCH}")
    windows = x[:, None] if support is None else np.concatenate([x[:, None], support], axis=1)   # [n, 1+k, L, 2]
    per_group = 2 * windows.shape[1]
    series = np.ascontiguousarray(windows.transpose(0, 1, 3, 2), dtype=np.float32).reshape(n * per_group, length)
    is_target = np.zeros(n * per_group, bool)
    is_target[RESP::per_group] = True
    future = series[:, context_len:]
    future_covariates = future.copy()
    future_covariates[is_target] = np.nan        # the target response
    future_target = future.copy()
    future_target[~is_target] = np.nan           # known covariates are never scored
    return {
        "context": series[:, :context_len].copy(),
        "group_ids": np.repeat(np.arange(n, dtype=np.int64), per_group),
        "future_covariates": future_covariates,
        "future_target": future_target,
        "num_output_patches": horizon // PATCH,
    }


class SupportSampler:
    """Windows from other sweeps of a target's cell, to give the model context about the cell.

    Per support, `candidates` windows are drawn from the cell's other eligible sweeps (weighted by
    length, like training windows) and the one whose stimulus varies most is kept: steps are where
    passive properties (input resistance, time constant, sag) show. Every cell in v1_25k_f16 has at
    least 2 eligible sweeps (median ~39); a cell without another one is an error.

    With stimuli (data.stimuli.load_stimuli) the windows show the cell at work instead ("spread"). Most show steps over
    the cell's range of currents: its step sweeps are ordered by current, one is drawn from each of equal parts, and
    its window holds the step's onset (or, one time in four, its end). Which firing pattern a cell has, and from what
    current on it goes into depolarization block, shows there; random windows told the cell's rest but hardly its
    firing (ridge probes of c2_flow_v4's cell vector: R2 0.5-0.9 and 0.06-0.2). Each other kind of stimulus the cell
    has (pulses, ramps, waves) gets one window, up to half of the k. A cell with no stimuli gets windows as above.

    With `near` as well, up to half of the k windows come from the sweeps most like the target: the same kind of stimulus,
    nearest in current ("near"; the current to simulate is known, so this gives nothing away). Spread over 1500 pA,
    the nearest of 8 windows was typically 60 pA off, and c2_flow_v5's spike counts were twice as far off where it was
    far than where it was near. The same model with 4 near windows: correlation with the recorded counts of 72 whole
    sweeps 0.87 instead of 0.79.
    """

    def __init__(self, store: ShardStore, length: int, *, split=None, clamp_modes=None, heldout: bool | None = None,
                 stimuli=None, near: bool = False):
        if near and stimuli is None:
            raise ValueError("near support windows need stimuli")
        self.store, self.length, self.near = store, length, near
        self.stimuli = None if stimuli is None else {c: stimuli[c].to_numpy() for c in ("kind", "on", "off", "amp")}
        rows = store.rows(split, clamp_modes, heldout, min_length=length)
        cells = store.sweeps["cell_idx"].to_numpy()[rows]
        order = np.argsort(cells, kind="stable")
        self.rows, cells = rows[order], cells[order]
        self.cells, self.start = np.unique(cells, return_index=True)
        self.end = np.append(self.start[1:], len(self.rows))
        self.weight = (store.sweeps["length"].to_numpy()[self.rows] - length + 1).astype(np.float64)

    def sample(self, rng: np.random.Generator, rows: np.ndarray, k: int = 1, candidates: int = 8,
               vary_near: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """(windows [n, k, length, 2] in mV/pA, rows [n, k]) for target rows [n]. vary_near draws the number of near
        windows from 0 to k // 2 (for training: a cell may have no sweep near the current to simulate)."""
        lengths = self.store.sweeps["length"].to_numpy()
        target_cells = self.store.sweeps["cell_idx"].to_numpy()[rows]
        out_w = np.empty((len(rows), k, self.length, 2), np.float32)
        out_r = np.empty((len(rows), k), np.int64)
        for i, (row, cell) in enumerate(zip(rows, target_cells)):
            j = np.searchsorted(self.cells, cell)
            if j == len(self.cells) or self.cells[j] != cell:
                raise ValueError(f"cell {cell} has no eligible sweeps for support")
            cand, wts = self.rows[self.start[j]:self.end[j]], self.weight[self.start[j]:self.end[j]].copy()
            if self.stimuli is not None:
                n_near = 0 if not self.near else int(rng.integers(k // 2 + 1)) if vary_near else k // 2
                got = self._at_work(rng, row, cand[cand != row], k, n_near)
                if got is not None:
                    out_w[i], out_r[i] = got
                    continue
            wts[cand == row] = 0
            if wts.sum() == 0:
                raise ValueError(f"cell {cell} has no eligible sweep besides row {row}")
            pick = rng.choice(cand, size=candidates * k, p=wts / wts.sum())
            starts = rng.integers(0, lengths[pick] - self.length + 1)
            ws = np.stack([self.store.window(r, s0, self.length) for r, s0 in zip(pick, starts)])
            best = np.argsort(-np.ptp(ws[:, :, STIM], axis=1), kind="stable")[:k]
            out_w[i], out_r[i] = ws[best], pick[best]
        return out_w, out_r


    def _at_work(self, rng: np.random.Generator, row: int, cand: np.ndarray, k: int,
                 n_near: int = 0) -> tuple[np.ndarray, np.ndarray] | None:
        kind, on, off, amp = (self.stimuli[c] for c in ("kind", "on", "off", "amp"))
        near = cand[:0]
        if n_near and kind[row]:
            near = cand[kind[cand] == kind[row]]
            near = near[rng.permutation(len(near))]          # equal currents in random order
            near = near[np.argsort(np.abs(amp[near] - amp[row]), kind="stable")][:n_near]
        pick = self._spread(rng, np.setdiff1d(cand, near, assume_unique=True) if len(near) else cand, k - len(near))
        if pick is None and len(near):                       # nothing else to show: some sweeps twice
            pick = self._spread(rng, cand, k - len(near))
        if pick is None:
            return None
        pick = np.concatenate([near, pick])
        u, inside = rng.random(k), rng.integers(on[pick], off[pick] + 1)
        long = np.isin(kind[pick], (KINDS.index("ramp"), KINDS.index("wave")))
        at = np.where(long, inside, np.where(u < 0.25, off[pick], on[pick]))
        starts = at - rng.integers(self.length // 16, self.length // 2, k)
        # a ramp's spikes come at its end: half of the ramp windows lead up to it
        starts = np.where((kind[pick] == KINDS.index("ramp")) & (u < 0.5), off[pick] - self.length * 7 // 8, starts)
        if len(near) and not long[0]:                        # near steps and pulses: the onset, and more of what follows
            starts[:len(near)] = on[near] - rng.integers(self.length // 16, self.length // 4, len(near))
        starts = np.clip(starts, 0, self.store.sweeps["length"].to_numpy()[pick] - self.length)
        return np.stack([self.store.window(r, s, self.length) for r, s in zip(pick, starts)]), pick

    def _spread(self, rng: np.random.Generator, cand: np.ndarray, k: int) -> np.ndarray | None:
        """k sweeps of cand: one of each kind but steps, up to half, and steps spread over their currents."""
        kind, amp = self.stimuli["kind"], self.stimuli["amp"]
        by_kind = [cand[kind[cand] == KINDS.index(name)] for name in ("step", "pulse", "ramp", "wave")]
        steps, others = by_kind[0], [c for c in by_kind[1:] if len(c)]
        if len(steps) == 0 and not others:
            return None
        n_other = min(len(others), k // 2) if len(steps) else k
        order = rng.permutation(len(others))
        pick = [rng.choice(others[order[j % len(others)]]) for j in range(n_other)]
        if k > n_other:
            m = k - n_other
            steps = steps[rng.permutation(len(steps))]       # equal currents in random order
            if len(steps) < m:
                steps = np.concatenate([steps, rng.choice(steps, m - len(steps))])
            steps = steps[np.argsort(amp[steps], kind="stable")]
            edges = np.arange(m + 1) * len(steps) // m       # m parts, none empty: no sweep twice if there are m
            pick.extend(steps[rng.integers(edges[:-1], edges[1:])])
        return np.array(pick, np.int64)


def eval_windows(store: ShardStore, n: int, length: int, *, split="val", clamp_modes=None,
                 heldout: bool | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Fixed evaluation set: n windows split evenly across dandisets, deterministic in seed.

    Sampling by time alone would give 000020 ~90% of the windows.
    """
    rng = np.random.default_rng(seed)
    eligible = store.rows(split, clamp_modes, heldout, min_length=length)
    if eligible.size == 0:
        raise ValueError(f"no {split} sweeps of length >= {length} for clamp modes {clamp_modes}")
    dsets = sorted(set(store.sweeps["dandiset_id"].to_numpy()[eligible]))
    ws, rs = [], []
    for did, idx in zip(dsets, np.array_split(np.arange(n), len(dsets))):
        if idx.size:
            w, r = store.sample_windows(rng, idx.size, length, split=split, clamp_modes=clamp_modes,
                                        heldout=heldout, dandisets=did)
            ws.append(w)
            rs.append(r)
    return np.concatenate(ws), np.concatenate(rs)


def save_eval_set(path, store: ShardStore, windows: np.ndarray, rows: np.ndarray,
                  support: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    """Freeze an evaluation set: the windows themselves, plus sweep_uid to find their rows again;
    with support (windows [n, k, L, 2], rows [n, k]) from SupportSampler, those too.

    eval_windows depends on everything in the store (it splits windows across dandisets), so a
    rebuild that adds data would otherwise swap the val set mid-run.
    """
    uid = store.sweeps["sweep_uid"].to_numpy()
    extra = {} if support is None else {"support_windows": support[0].astype(np.float16),   # half the space; ~0.03 mV
                                        "support_sweep_uid": uid[support[1]].astype(str)}
    np.savez(path, windows=windows.astype(np.float32, copy=False), rows=rows, sweep_uid=uid[rows].astype(str), **extra)


def load_eval_set(path, store: ShardStore) -> tuple[np.ndarray, np.ndarray]:
    """(windows, rows) saved by save_eval_set, with rows looked up again by sweep_uid in this store."""
    with np.load(path) as f:
        windows, uids = f["windows"], f["sweep_uid"]
    rows = pd.Index(store.sweeps["sweep_uid"]).get_indexer(uids)
    if (rows < 0).any():
        raise ValueError(f"{path}: {(rows < 0).sum()} of {rows.size} sweeps are no longer in {store.root}, "
                         f"e.g. {uids[rows < 0][0]}")
    return windows, rows


def load_eval_support(path, store: ShardStore) -> tuple[np.ndarray, np.ndarray] | None:
    """(support windows [n, k, L, 2], rows [n, k]) saved with an eval set, or None if it has none."""
    with np.load(path) as f:
        if "support_windows" not in f:
            return None
        windows, uids = f["support_windows"], f["support_sweep_uid"]
    rows = pd.Index(store.sweeps["sweep_uid"]).get_indexer(uids.ravel()).reshape(uids.shape)
    if (rows < 0).any():
        raise ValueError(f"{path}: {(rows < 0).sum()} support sweeps are no longer in {store.root}")
    return windows, rows


def prepare_support(store: ShardStore, support: tuple[np.ndarray, np.ndarray], norm: str, context_len: int,
                    length: int) -> np.ndarray:
    """Support windows [n, k, >= L, 2] in mV/pA -> model units [n, k, L, 2], each with its own row's stats."""
    w, r = support
    n, k = r.shape
    return prepare(store, w[:, :, :length].reshape(n * k, length, 2), r.ravel(), norm, context_len).reshape(n, k, length, 2)


def spike_trains(store: ShardStore, windows: np.ndarray, rows: np.ndarray, context_len: int) -> np.ndarray:
    """[n, H] float32 targets for a spike head: 1 at each spike peak (metrics.dvdt_spikes, on the horizon as the
    metrics detect them) in CC/I0 windows in mV, and rows of NaN for other clamp modes."""
    horizon = windows[:, context_len:, RESP]
    out = np.zeros(horizon.shape, np.float32)
    cc = np.isin(store.sweeps["clamp_mode"].to_numpy()[rows], ["CC", "I0"])
    out[~cc] = np.nan
    for i in np.flatnonzero(cc & (horizon.max(axis=1) >= -30.0)):     # dvdt_spikes' min_peak_mV
        out[i, dvdt_spikes(horizon[i], store.rate_hz)[1]] = 1.0
    return out


def response_loc_scale(store: ShardStore, windows: np.ndarray, rows: np.ndarray, norm: str,
                       context_len: int) -> np.ndarray:
    """[n, 2] float32 (loc, scale) taking the response from model units back to mV (as to_physical) in CC/I0
    windows, NaN for other clamp modes: for the spike_emd loss, whose soft spikes are defined in mV."""
    mean, std = _loc_scale(store, rows, norm, anchors(windows, context_len) if norm == "anchored" else None)
    out = np.stack([mean[:, RESP], std[:, RESP]], axis=-1).astype(np.float32)
    out[~np.isin(store.sweeps["clamp_mode"].to_numpy()[rows], ["CC", "I0"])] = np.nan
    return out


class WindowBatches(torch.utils.data.IterableDataset):
    """Endless random batches (sampled uniformly over recorded time) for training.

    Each DataLoader worker opens its own ShardStore (memmaps don't survive Windows spawn) and
    draws from its own rng, seeded by (seed..., worker id); pass the resume step in `seed`
    so a resumed run doesn't replay the same windows. norm_stats overrides the manifest's (ShardStore).
    support_sweeps adds that many windows from other sweeps of each target's cell (SupportSampler,
    best of support_candidates draws each), as rows or for the cell embedder (support_mode), drawn
    from a separate rng so the target windows are the same as without support; support_pick "spread" picks
    them to show the cell at work: steps over its range of currents and its other kinds of stimulus (SupportSampler,
    stimuli), "near" up to half of them nearest to the target's stimulus, how many varying from window to window.
    rest_frac of each batch starts from rest just before a stimulus (sample_from_rest).
    spike_frac of each batch is drawn among windows with a spike in the horizon (sample_with_spikes). With spike_train,
    batches carry the horizon's spike trains (spike_trains) for a spike head's loss; with spike_emd, the response's
    loc/scale to mV (response_loc_scale) for the spike_emd loss.
    """

    def __init__(self, root, *, batch_size: int, context_len: int, horizon: int, norm: str,
                 seed, split="train", clamp_modes=None, heldout: bool | None = False, norm_stats: dict | None = None,
                 support_sweeps: int = 0, support_mode: str = "rows", support_candidates: int = 8,
                 spike_frac: float = 0.0, spike_train: bool = False, spike_emd: bool = False, rest_frac: float = 0.0,
                 support_pick: str = "varied"):
        super().__init__()
        self.root, self.batch_size, self.norm, self.norm_stats = root, batch_size, norm, norm_stats
        self.context_len, self.horizon, self.support_sweeps = context_len, horizon, support_sweeps
        self.support_mode, self.support_candidates, self.spike_frac = support_mode, support_candidates, spike_frac
        self.spike_train, self.spike_emd = spike_train, spike_emd
        if support_pick not in SUPPORT_PICKS:
            raise ValueError(f"support_pick must be one of {SUPPORT_PICKS}, got {support_pick!r}")
        self.rest_frac, self.support_pick = rest_frac, support_pick
        self.seed = [int(s) for s in np.atleast_1d(seed)]
        self.split, self.clamp_modes, self.heldout = split, clamp_modes, heldout

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker = info.id if info else 0
        rng = np.random.default_rng([*self.seed, worker])
        store = ShardStore(self.root, self.norm_stats)
        length = self.context_len + self.horizon
        filters = dict(split=self.split, clamp_modes=self.clamp_modes, heldout=self.heldout)
        stimuli = load_stimuli(store) if self.rest_frac or self.support_pick != "varied" else None
        if self.support_sweeps:
            sampler = SupportSampler(store, length, split=self.split, clamp_modes=self.clamp_modes, heldout=self.heldout,
                                     stimuli=stimuli if self.support_pick != "varied" else None, near=self.support_pick == "near")
            rng_support = np.random.default_rng([*self.seed, worker, SUPPORT_SEED])
        while True:
            n_rest = random_round(rng, self.rest_frac * self.batch_size) if self.rest_frac else 0
            parts = []
            if n_rest < self.batch_size:
                parts.append(sample_with_spikes(store, rng, self.batch_size - n_rest, length, self.context_len,
                                                self.spike_frac, **filters))
            if n_rest:
                parts.append(sample_from_rest(store, stimuli, rng, n_rest, length, self.context_len, **filters))
            w, rows = (np.concatenate(p) for p in zip(*parts))
            support = None
            if self.support_sweeps:
                support = prepare_support(store, sampler.sample(rng_support, rows, self.support_sweeps,
                                                                self.support_candidates, vary_near=True),
                                          self.norm, self.context_len, length)
            batch = chronos2_batch(prepare(store, w, rows, self.norm, self.context_len), self.context_len, self.horizon,
                                   support, self.support_mode)
            if self.spike_train:
                batch["spike_train"] = spike_trains(store, w, rows, self.context_len)
            if self.spike_emd:
                batch["resp_loc_scale"] = response_loc_scale(store, w, rows, self.norm, self.context_len)
            batch["rows"] = rows
            yield batch
