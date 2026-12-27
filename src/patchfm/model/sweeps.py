"""Long windows of whole sweeps, for the causal simulator (model.causal): batches of stimulus, voltage, the cell's other
sweeps and a reference spike height.

A window holds up to `tokens` patches. Half of them (start_frac) start where the sweep starts, so the model learns to
begin from rest with nothing but the cell's other sweeps to go on; the rest start anywhere in the sweep, so the long
Allen and marmoset sweeps are seen whole over time. A sweep shorter than the window is padded with its last values,
and the padding is masked out of the loss.

Sweeps are drawn in proportion to min(length, window). kind_share (balance_kinds) sets the share of draws per stimulus
kind instead: in v1_25k_f16, ramps and waves (noise, chirps) are about 7% of draws and short pulses about a third. Since
a ramp or wave runs 7-13 s, a window that starts with the sweep sees little of it, so long_start_frac sets a smaller
share of starts at 0 for sweeps longer than two windows.

Support windows come from SupportSampler (support_pick "near": up to half of them from the sweeps nearest to the
target's stimulus, how many varying from window to window; "spread"; or "varied", which needs no stimuli.parquet).
The reference height (causal.reference_height) is matched to the window's largest current, as in simulation.

Patches whose previous patch reaches above -40 mV (inside spikes, on plateaus) weigh 1 + state_weight in the loss: they
are a few percent of the patches but most of a spike's shape. The weight depends only on what the token is given, never
on the patch it draws. A weight that depends on the patch drawn tilts the distribution that flow matching learns
towards it (weighted flow matching fits p(y | x) w(y) / Z): cs_v1 weighed patches with a spike 1 + 10, and near
threshold, where a spike in any one patch is unlikely, its simulations fired several times as often as the cells (1954
spikes in 72 sweeps whose recordings have 985; silent sweeps with 40-100). spiky marks the patches with a spike, for
reports only.
"""

from __future__ import annotations

import numpy as np
import torch

from patchfm.data.shards import ShardStore
from patchfm.data.stimuli import KINDS, load_stimuli
from patchfm.model.causal import RESP, STIM, largest_current, reference_height
from patchfm.model.windows import SUPPORT_PICKS, SUPPORT_SEED, SupportSampler

SPIKE_MV = -30.0
STATE_MV = -40.0


def eligible_rows(store: ShardStore, sampler: SupportSampler, rows: np.ndarray) -> np.ndarray:
    """The rows whose cell has a support-eligible sweep other than the row itself."""
    cells = store.sweeps["cell_idx"].to_numpy()[rows]
    j = np.clip(np.searchsorted(sampler.cells, cells), 0, max(len(sampler.cells) - 1, 0))
    found = (sampler.cells[j] == cells) if len(sampler.cells) else np.zeros(len(rows), bool)
    count = np.where(found, (sampler.end - sampler.start)[j], 0) - np.isin(rows, sampler.rows)
    return rows[count >= 1]


def _above(volt: np.ndarray, t: int, patch: int, mV: float) -> np.ndarray:
    n = volt.shape[0]
    return np.nan_to_num(volt[:, :t * patch], nan=-100.0).reshape(n, t, patch).max(-1) > mV


def state_weights(volt: np.ndarray, mask: np.ndarray, patch: int, state_weight: float) -> np.ndarray:
    """[n, T] loss weights: 1 + state_weight in patches whose previous patch reaches above STATE_MV, 0 where masked."""
    n, t = mask.shape
    hi = _above(volt, t, patch, STATE_MV)
    prev = np.zeros_like(hi)
    prev[:, 1:] = hi[:, :-1]
    return (1.0 + state_weight * prev).astype(np.float32) * mask


def spike_patches(volt: np.ndarray, mask: np.ndarray, patch: int) -> np.ndarray:
    """[n, T] patches above SPIKE_MV and their neighbours (for reports: by the patch drawn, so never a loss weight)."""
    spk = _above(volt, mask.shape[1], patch, SPIKE_MV)
    near = spk.copy()
    near[:, 1:] |= spk[:, :-1]
    near[:, :-1] |= spk[:, 1:]
    return near & mask


def sweep_batch(store: ShardStore, sampler: SupportSampler, rng: np.random.Generator, rows: np.ndarray,
                starts: np.ndarray, tokens: int, patch: int, support_sweeps: int, vary_near: bool = True,
                state_weight: float = 0.0) -> dict:
    """Windows of up to tokens * patch samples from rows at starts (patch-aligned), with support drawn by rng."""
    n, length = len(rows), tokens * patch
    stim = np.zeros((n, length), np.float32)
    volt = np.zeros((n, length), np.float32)
    mask = np.zeros((n, tokens), bool)
    ref = np.zeros(n, np.float32)
    sup, sup_rows = sampler.sample(rng, np.asarray(rows), support_sweeps, vary_near=vary_near)
    lengths = store.sweeps["length"].to_numpy()
    for i, (r, s) in enumerate(zip(rows, starts)):
        m = min(length, (int(lengths[r]) - int(s)) // patch * patch)
        w = store.window(int(r), int(s), m)
        stim[i, :m], volt[i, :m] = w[:, STIM], w[:, RESP]
        stim[i, m:], volt[i, m:] = w[-1, STIM], w[-1, RESP]
        mask[i, :m // patch] = True
        ref[i] = reference_height(sup[i], largest_current(w[:, STIM]), store.rate_hz)
    return {"stim": stim, "volt": volt, "support": sup.astype(np.float32), "ref": ref, "mask": mask,
            "weight": state_weights(volt, mask, patch, state_weight), "spiky": spike_patches(volt, mask, patch),
            "rows": np.asarray(rows), "starts": np.asarray(starts), "support_rows": sup_rows}


def draw_starts(rng: np.random.Generator, lengths: np.ndarray, tokens: int, patch: int,
                start_frac: float, long_start_frac: float | None = None) -> np.ndarray:
    """Patch-aligned starts: 0 for a share start_frac, else anywhere that leaves a full window (0 if the sweep is
    shorter than one). Sweeps longer than two windows start at 0 for a share long_start_frac instead, if given."""
    room = np.maximum(lengths - tokens * patch, 0) // patch
    anywhere = rng.integers(0, room + 1) * patch
    frac = np.full(len(lengths), start_frac)
    if long_start_frac is not None:
        frac[lengths > 2 * tokens * patch] = long_start_frac
    return np.where(rng.random(len(lengths)) < frac, 0, anywhere).astype(np.int64)


def balance_kinds(w: np.ndarray, kinds: np.ndarray, share: dict[str, float]) -> np.ndarray:
    """Draw probabilities from weights w: each stimulus kind named in share (KINDS) gets that share of the draws; the
    other kinds split what is left in their own proportions. A kind with no sweeps gets nothing and its share goes
    to the rest. Choosing by stimulus kind changes only which inputs are seen, never p(voltage | stimulus)."""
    unknown = set(share) - set(KINDS)
    if unknown:
        raise ValueError(f"kind_share names unknown kinds {sorted(unknown)}; kinds are {KINDS}")
    w = np.asarray(w, np.float64)
    out, named, used = np.zeros_like(w), np.zeros(len(w), bool), 0.0
    for name, s in share.items():
        k = kinds == KINDS.index(name)
        if k.any() and w[k].sum() > 0:
            out[k] = w[k] / w[k].sum() * s
            named |= k
            used += s
    if used > 1 + 1e-9:
        raise ValueError(f"kind_share adds up to {used:.3f} > 1")
    rest = ~named
    if rest.any() and w[rest].sum() > 0:
        out[rest] = w[rest] / w[rest].sum() * (1.0 - used)
    return out / out.sum()


class SweepBatches(torch.utils.data.IterableDataset):
    """Endless random batches of sweep windows (sweep_batch). Sweeps are drawn with weight min(length, window), so a
    long sweep counts for as much as it fills a window. Each DataLoader worker opens its own ShardStore and draws from
    its own rngs, seeded by (seed..., worker id): pass the resume step in seed."""

    def __init__(self, root, *, batch_size: int, tokens: int, patch: int, seed, split="train",
                 clamp_modes=("CC", "I0"), heldout: bool | None = False, support_sweeps: int = 8,
                 support_length: int = 8192, support_pick: str = "near", start_frac: float = 0.5,
                 state_weight: float = 0.0, min_length: int = 0, kind_share: dict[str, float] | None = None,
                 long_start_frac: float | None = None):
        super().__init__()
        if support_pick not in SUPPORT_PICKS:
            raise ValueError(f"support_pick must be one of {SUPPORT_PICKS}, got {support_pick!r}")
        self.root, self.batch_size, self.tokens, self.patch = root, batch_size, tokens, patch
        self.seed = [int(s) for s in np.atleast_1d(seed)]
        self.split, self.clamp_modes, self.heldout = split, list(clamp_modes), heldout
        self.support_sweeps, self.support_length, self.support_pick = support_sweeps, support_length, support_pick
        self.start_frac, self.state_weight, self.min_length = start_frac, state_weight, max(min_length, patch)
        self.kind_share, self.long_start_frac = dict(kind_share or {}), long_start_frac

    def setup(self, store: ShardStore) -> tuple[SupportSampler, np.ndarray, np.ndarray]:
        stimuli = load_stimuli(store) if self.support_pick != "varied" or self.kind_share else None
        sampler = SupportSampler(store, self.support_length, split=self.split, clamp_modes=self.clamp_modes,
                                 heldout=self.heldout, stimuli=stimuli if self.support_pick != "varied" else None,
                                 near=self.support_pick == "near")
        rows = eligible_rows(store, sampler, store.rows(self.split, self.clamp_modes, self.heldout, self.min_length))
        if not len(rows):
            raise ValueError("no sweeps with support to train on")
        w = np.minimum(store.sweeps["length"].to_numpy()[rows], self.tokens * self.patch).astype(np.float64)
        if self.kind_share:
            return sampler, rows, balance_kinds(w, stimuli["kind"].to_numpy()[rows], self.kind_share)
        return sampler, rows, w / w.sum()

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        worker = info.id if info else 0
        rng = np.random.default_rng([*self.seed, worker])
        rng_support = np.random.default_rng([*self.seed, worker, SUPPORT_SEED])
        store = ShardStore(self.root)
        sampler, rows, p = self.setup(store)
        lengths = store.sweeps["length"].to_numpy()
        while True:
            pick = rng.choice(rows, size=self.batch_size, p=p)
            starts = draw_starts(rng, lengths[pick], self.tokens, self.patch, self.start_frac, self.long_start_frac)
            yield sweep_batch(store, sampler, rng_support, pick, starts, self.tokens, self.patch, self.support_sweeps,
                              vary_near=True, state_weight=self.state_weight)


def fixed_batches(root, n: int, batch_size: int, *, tokens: int, patch: int, seed: int = 0, split="val",
                  support_sweeps: int = 8, support_pick: str = "near", start_frac: float = 0.5,
                  state_weight: float = 0.0) -> list[dict]:
    """The same n windows every time (for validation): n // batch_size batches."""
    ds = SweepBatches(root, batch_size=batch_size, tokens=tokens, patch=patch, seed=seed, split=split, heldout=None,
                      support_sweeps=support_sweeps, support_pick=support_pick, start_frac=start_frac,
                      state_weight=state_weight)
    it = iter(ds)
    return [next(it) for _ in range(n // batch_size)]
