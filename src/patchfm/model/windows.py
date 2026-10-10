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
"""

from __future__ import annotations

import numpy as np
import torch

from patchfm.data.shards import ShardStore

STIM, RESP = 0, 1
PATCH = 16  # Chronos-2 input/output patch size
NORMS = ("fixed", "instance")


def prepare(store: ShardStore, windows: np.ndarray, rows: np.ndarray, norm: str) -> np.ndarray:
    """Windows [n, L, 2] in mV/pA -> model input values."""
    if norm == "instance":
        return windows.astype(np.float32, copy=False)
    if norm != "fixed":
        raise ValueError(f"norm must be one of {NORMS}, got {norm!r}")
    mean, std = store.norm_params(rows)
    return (windows - mean[:, None]) / std[:, None]


def to_physical(store: ShardStore, x: np.ndarray, rows: np.ndarray, norm: str, channel: int = RESP) -> np.ndarray:
    """One channel in model units, [n, ...] -> mV/pA."""
    if norm == "instance":
        return x
    mean, std = store.norm_params(rows)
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


class WindowBatches(torch.utils.data.IterableDataset):
    """Endless random batches (sampled uniformly over recorded time) for training.

    Each DataLoader worker opens its own ShardStore (memmaps don't survive Windows spawn) and
    draws from its own rng, seeded by (seed..., worker id); pass the resume step in `seed`
    so a resumed run doesn't replay the same windows.
    """

    def __init__(self, root, *, batch_size: int, context_len: int, horizon: int, norm: str,
                 seed, split="train", clamp_modes=None, heldout: bool | None = False):
        super().__init__()
        self.root, self.batch_size, self.norm = root, batch_size, norm
        self.context_len, self.horizon = context_len, horizon
        self.seed = [int(s) for s in np.atleast_1d(seed)]
        self.split, self.clamp_modes, self.heldout = split, clamp_modes, heldout

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([*self.seed, info.id if info else 0])
        store = ShardStore(self.root)
        length = self.context_len + self.horizon
        while True:
            w, rows = store.sample_windows(rng, self.batch_size, length, split=self.split,
                                           clamp_modes=self.clamp_modes, heldout=self.heldout)
            batch = chronos2_batch(prepare(store, w, rows, self.norm), self.context_len, self.horizon)
            batch["rows"] = rows
            yield batch
