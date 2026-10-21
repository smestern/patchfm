"""Shard windows -> Chronos-2 batches.

One example is one Chronos-2 *group*: two rows with the same group id.
  row 2i    stimulus, a known covariate: its future values go in future_covariates
  row 2i+1  response, the target: future_covariates NaN, future values in future_target
Chronos-2's loss masks known covariates, so only the response is scored.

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

import numpy as np
import pandas as pd
import torch

from patchfm.data.shards import ShardStore

STIM, RESP = 0, 1
PATCH = 16  # Chronos-2 input/output patch size
NORMS = ("fixed", "anchored", "instance")
PRENORMALIZED = ("fixed", "anchored")   # normalized here, with Chronos-2's own scaling off (chronos2.FixedNorm)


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


def chronos2_batch(x: np.ndarray, context_len: int, horizon: int) -> dict:
    """Model-unit windows [n, C+H, 2] -> Chronos2Model.forward kwargs (numpy arrays)."""
    n, length, _ = x.shape
    if length != context_len + horizon:
        raise ValueError(f"window length {length} != context {context_len} + horizon {horizon}")
    if horizon % PATCH:
        raise ValueError(f"horizon {horizon} must be a multiple of the patch size {PATCH}")
    series = np.ascontiguousarray(x.transpose(0, 2, 1), dtype=np.float32).reshape(2 * n, length)
    future = series[:, context_len:]
    future_covariates = future.copy()
    future_covariates[RESP::2] = np.nan     # response is the target
    future_target = future.copy()
    future_target[STIM::2] = np.nan         # stimulus is known; never scored
    return {
        "context": series[:, :context_len].copy(),
        "group_ids": np.repeat(np.arange(n, dtype=np.int64), 2),
        "future_covariates": future_covariates,
        "future_target": future_target,
        "num_output_patches": horizon // PATCH,
    }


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


def save_eval_set(path, store: ShardStore, windows: np.ndarray, rows: np.ndarray) -> None:
    """Freeze an evaluation set: the windows themselves, plus sweep_uid to find their rows again.

    eval_windows depends on everything in the store (it splits windows across dandisets), so a
    rebuild that adds data would otherwise swap the val set mid-run.
    """
    np.savez(path, windows=windows.astype(np.float32, copy=False), rows=rows,
             sweep_uid=store.sweeps["sweep_uid"].to_numpy()[rows].astype(str))


def load_eval_set(path, store: ShardStore) -> tuple[np.ndarray, np.ndarray]:
    """(windows, rows) saved by save_eval_set, with rows looked up again by sweep_uid in this store."""
    with np.load(path) as f:
        windows, uids = f["windows"], f["sweep_uid"]
    rows = pd.Index(store.sweeps["sweep_uid"]).get_indexer(uids)
    if (rows < 0).any():
        raise ValueError(f"{path}: {(rows < 0).sum()} of {rows.size} sweeps are no longer in {store.root}, "
                         f"e.g. {uids[rows < 0][0]}")
    return windows, rows


class WindowBatches(torch.utils.data.IterableDataset):
    """Endless random batches (sampled uniformly over recorded time) for training.

    Each DataLoader worker opens its own ShardStore (memmaps don't survive Windows spawn) and
    draws from its own rng, seeded by (seed..., worker id); pass the resume step in `seed`
    so a resumed run doesn't replay the same windows. norm_stats overrides the manifest's (ShardStore).
    """

    def __init__(self, root, *, batch_size: int, context_len: int, horizon: int, norm: str,
                 seed, split="train", clamp_modes=None, heldout: bool | None = False, norm_stats: dict | None = None):
        super().__init__()
        self.root, self.batch_size, self.norm, self.norm_stats = root, batch_size, norm, norm_stats
        self.context_len, self.horizon = context_len, horizon
        self.seed = [int(s) for s in np.atleast_1d(seed)]
        self.split, self.clamp_modes, self.heldout = split, clamp_modes, heldout

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([*self.seed, info.id if info else 0])
        store = ShardStore(self.root, self.norm_stats)
        length = self.context_len + self.horizon
        while True:
            w, rows = store.sample_windows(rng, self.batch_size, length, split=self.split,
                                           clamp_modes=self.clamp_modes, heldout=self.heldout)
            batch = chronos2_batch(prepare(store, w, rows, self.norm, self.context_len), self.context_len, self.horizon)
            batch["rows"] = rows
            yield batch
