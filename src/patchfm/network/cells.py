"""Recorded cells to stand behind the nodes of a simulated network.

A node is the causal simulator given one recorded cell's other sweeps (its support), as in the whole-sweep tests. Each
node also gets a stretch of that cell's recorded rest as a prompt, so it starts settled, and its holding current, so
that it stays where it was recorded. Simple features read off the cell's step sweeps (rest, rheobase, input
resistance, firing rate, spike width) help to pick cells: fast-spiking interneurons have narrow spikes and high rates.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from patchfm import paths
from patchfm.data.shards import ShardStore
from patchfm.data.stimuli import KINDS, load_stimuli
from patchfm.model.causal import reference_height
from patchfm.model.metrics import dvdt_spikes
from patchfm.model.windows import RESP, STIM, SupportSampler

STORE = "v1_25k_f16"
SUPPORT_LENGTH = 8192
STEP = KINDS.index("step")


def open_store(name: str = STORE) -> ShardStore:
    return ShardStore(paths.shards_root() / name)


@dataclass
class CellSet:
    """n recorded cells, row i for node i: support [n, K, L, 2] (pA, mV), reference spike height ref_mV [n],
    rest prompt [n, C, 2] (pA, mV), holding current hold_pA [n], and a table of what is known about each."""
    support: np.ndarray
    ref_mV: np.ndarray
    prompt: np.ndarray
    hold_pA: np.ndarray
    table: pd.DataFrame = field(default_factory=pd.DataFrame)

    def __len__(self) -> int:
        return len(self.ref_mV)

    def tile(self, replicas: int) -> "CellSet":
        """The rows repeated for replicas of the network, replica-major (row r * n + i is node i of replica r)."""
        idx = np.tile(np.arange(len(self)), replicas)
        return CellSet(self.support[idx], self.ref_mV[idx], self.prompt[idx], self.hold_pA[idx],
                       self.table.iloc[idx].reset_index(drop=True))


def _spike_peaks(v: np.ndarray, rate_hz: float) -> np.ndarray:
    return dvdt_spikes(v, rate_hz)[1] if v.size and v.max() > -25 else np.zeros(0, np.int64)


def _half_width_ms(v: np.ndarray, thr: int, peak: int, rate_hz: float) -> float:
    level = (v[thr] + v[peak]) / 2
    a = peak
    while a > 0 and v[a - 1] >= level:
        a -= 1
    b = peak
    while b < len(v) - 1 and v[b + 1] >= level:
        b += 1
    return 1000.0 * (b - a + 1) / rate_hz


def cell_stats(store: ShardStore, stimuli: pd.DataFrame, cell_idx: int, max_sweeps: int = 40) -> dict:
    """Features of a cell from its current-clamp step sweeps: rest_mV, hold_pA (median holding current),
    rheobase_pA (smallest step with a spike), rin_MOhm (from steps of -10 to -150 pA), max_rate_hz (on any step),
    width_ms (half-height width of the first spike at the smallest firing step), n_steps."""
    rate = store.rate_hz
    rows = np.array(list(store.cell_rows(cell_idx)))
    mode = store.sweeps["clamp_mode"].to_numpy()[rows]
    kind, on, off, amp = (stimuli[c].to_numpy()[rows] for c in ("kind", "on", "off", "amp"))
    ok = (mode == "CC") & (kind == STEP) & (on > 250) & (off > on)
    rows, on, off, amp = rows[ok], on[ok], off[ok], amp[ok]
    if len(rows) > max_sweeps:                          # spread over the currents
        keep = np.argsort(amp)[np.unique(np.linspace(0, len(rows) - 1, max_sweeps).round().astype(int))]
        rows, on, off, amp = rows[keep], on[keep], off[keep], amp[keep]
    out = dict(rest_mV=np.nan, hold_pA=np.nan, rheobase_pA=np.nan, rin_MOhm=np.nan, max_rate_hz=0.0,
               width_ms=np.nan, n_steps=int(len(rows)))
    rest, hold, rins, fire = [], [], [], []
    for r, a0, a1, a in zip(rows, on, off, amp):
        x = store.sweep(int(r))
        base = x[max(0, a0 - 2500):a0 - 25]
        rest.append(np.median(base[:, RESP]))
        hold.append(np.median(base[:, STIM]))
        seg = x[a0:min(len(x), a1 + 250), RESP]
        thr, peaks = dvdt_spikes(seg, rate) if seg.max() > -25 else (np.zeros(0, int), np.zeros(0, int))
        peaks_in = peaks[peaks < a1 - a0]
        dur_s = (a1 - a0) / rate
        if len(peaks_in) and a > 0:
            fire.append((a, len(peaks_in) / dur_s, _half_width_ms(seg, int(thr[0]), int(peaks_in[0]), rate)))
        elif -150 <= a <= -10:
            ss = np.median(x[a1 - min(2500, (a1 - a0) // 4):a1, RESP])
            rins.append((ss - rest[-1]) / a * 1000.0)
    if rest:
        out.update(rest_mV=float(np.median(rest)), hold_pA=float(np.median(hold)))
    if rins:
        out["rin_MOhm"] = float(np.median(rins))
    if fire:
        fire.sort(key=lambda f: f[0])
        out.update(rheobase_pA=float(fire[0][0]), max_rate_hz=float(max(f[1] for f in fire)),
                   width_ms=float(fire[0][2]))
    return out


def find_rest(store: ShardStore, stimuli: pd.DataFrame, cell_idx: int, length: int = 4096,
              rng: np.random.Generator | None = None) -> tuple[np.ndarray, int] | None:
    """A quiet stretch [length, 2] (pA, mV) of the cell's recorded rest before a stimulus, with its row: the stimulus
    steady (range < 2 pA) and the voltage within 5 mV. A rest shorter than length is mirrored, as in rollc.py.
    None if the cell has no such rest."""
    rows = np.array(list(store.cell_rows(cell_idx)))
    rows = rows[store.sweeps["clamp_mode"].to_numpy()[rows] == "CC"]
    on = stimuli["on"].to_numpy()[rows]
    rows, on = rows[on > 800], on[on > 800]
    if rng is not None:
        perm = rng.permutation(len(rows))
        rows, on = rows[perm], on[perm]
    order = np.argsort(-np.minimum(on, length + 25), kind="stable")     # whole rests first
    for r, a in zip(rows[order], on[order]):
        k = int(a) - 25
        x = store.window(int(r), 0, k)
        moved = np.flatnonzero(np.abs(x[:, STIM] - x[-1, STIM]) >= 2)  # a test pulse before the stimulus, say
        if len(moved):
            x = x[moved[-1] + 1 + 250:]                                # and 10 ms to settle after it
        if len(x) < 800 or np.ptp(x[-length:, RESP]) >= 5:
            continue
        if len(x) >= length:
            return x[-length:].copy(), int(r)
        p = np.concatenate([x, x[::-1]])
        return np.tile(p, (length // len(p) + 1, 1))[-length:].copy(), int(r)
    return None


def _any_in(want, have) -> bool:
    """want: a substring or a list of them (any matches), case ignored."""
    want = [want] if isinstance(want, str) else list(want)
    have = str(have).lower()
    return any(w.lower() in have for w in want)


def _matches(meta: pd.Series, stats: dict | None, f: dict) -> bool:
    if f.get("genotype") and not _any_in(f["genotype"], meta["genotype"]):
        return False
    if f.get("species") and f["species"].lower() not in str(meta["species"]).lower():
        return False
    if stats is None:
        return True
    lims = [("min_rate_hz", "max_rate_hz", 1), ("max_rate_hz", "max_rate_hz", -1), ("max_width_ms", "width_ms", -1), ("min_width_ms", "width_ms", 1),
            ("min_rin_MOhm", "rin_MOhm", 1), ("max_rin_MOhm", "rin_MOhm", -1)]
    for key, col, sign in lims:
        if f.get(key) is not None:
            v = stats[col]
            if not np.isfinite(v) or sign * (v - f[key]) < 0:
                return False
    return not f.get("needs_rheobase", True) or np.isfinite(stats["rheobase_pA"])


def candidates(store: ShardStore, f: dict) -> np.ndarray:
    """Cells (cell_idx) passing the metadata filters of a pick: dandisets, split, genotype, species."""
    c = store.cells
    m = np.ones(len(c), bool)
    if f.get("dandisets"):
        ds = f["dandisets"]
        m &= c["dandiset_id"].isin([ds] if isinstance(ds, str) else list(ds)).to_numpy()
    if f.get("split"):
        m &= (c["split"] == f["split"]).to_numpy()
    for key in ("genotype", "species"):
        if f.get(key):
            m &= c[key].map(lambda x: _any_in(f[key], x)).to_numpy(bool)
    return c["cell_idx"].to_numpy()[m]


def load_cells(store: ShardStore, picks: list, *, k: int = 8, prompt_len: int = 4096, seed: int = 0,
               ref_current_pA: float | None = None, max_tries: int = 200, stimuli: pd.DataFrame | None = None) -> CellSet:
    """One node per pick: a cell_uid (str), a cell_idx (int), or a dict of filters, of which a random cell is drawn
    (dandisets, split, genotype and species substrings or lists of them, min_rate_hz, max_rate_hz, max_width_ms,
    min_width_ms, min_rin_MOhm, max_rin_MOhm; uid or cell_idx name one). A cell is never used twice. ref_current_pA: the current the reference
    spike height is matched to (default 1.5 x the cell's rheobase, else 200 pA)."""
    stimuli = load_stimuli(store) if stimuli is None else stimuli
    rng = np.random.default_rng(seed)
    cells = store.cells.set_index("cell_idx", drop=False)
    by_uid = dict(zip(store.cells["cell_uid"], store.cells["cell_idx"]))
    chosen, rests, stats = [], [], []
    for pick in picks:
        f = pick if isinstance(pick, dict) else {"uid": pick} if isinstance(pick, str) else {"cell_idx": int(pick)}
        if f.get("uid") or f.get("cell_idx") is not None:
            c = int(by_uid[f["uid"]]) if f.get("uid") else int(f["cell_idx"])
            rest = find_rest(store, stimuli, c, prompt_len, rng)
            if rest is None:
                raise ValueError(f"cell {cells.loc[c, 'cell_uid']} has no quiet rest to start from")
            chosen.append(c), rests.append(rest), stats.append(cell_stats(store, stimuli, c))
            continue
        pool = [c for c in rng.permutation(candidates(store, f)) if c not in chosen]
        for c in pool[:max_tries]:
            s = cell_stats(store, stimuli, int(c))
            if not _matches(cells.loc[c], s, f):
                continue
            rest = find_rest(store, stimuli, int(c), prompt_len, rng)
            if rest is not None:
                chosen.append(int(c)), rests.append(rest), stats.append(s)
                break
        else:
            raise ValueError(f"no cell found for {f} in {min(len(pool), max_tries)} tries")
    anchors = np.array([r for _, r in rests])
    sampler = SupportSampler(store, SUPPORT_LENGTH, clamp_modes=["CC", "I0"], stimuli=stimuli)
    support, _ = sampler.sample(rng, anchors, k)
    prompt = np.stack([w for w, _ in rests]).astype(np.float32)
    ref_i = [ref_current_pA if ref_current_pA is not None else 1.5 * s["rheobase_pA"]
             if np.isfinite(s["rheobase_pA"]) else 200.0 for s in stats]
    ref = np.array([reference_height(w, i, store.rate_hz) for w, i in zip(support, ref_i)], np.float32)
    table = cells.loc[chosen, ["cell_uid", "cell_idx", "dandiset_id", "species", "genotype", "split"]].reset_index(
        drop=True)
    table = pd.concat([table, pd.DataFrame(stats)], axis=1).assign(ref_mV=ref, rest_row=anchors)
    hold = np.median(prompt[:, :, STIM], axis=1).astype(np.float32)
    return CellSet(support.astype(np.float32), ref, prompt, hold, table)
