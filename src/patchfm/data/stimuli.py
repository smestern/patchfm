"""An index of the main stimulus in each of a shard store's sweeps: its kind, where it starts and ends, how big it is.

Two things need it: training windows that start from rest just before a stimulus (model.windows.sample_from_rest), and
support sweeps that show what a cell does (model.windows.SupportSampler, pick "spread"). Windows drawn at random do
neither: ~1% of training windows go from rest into a spiking step, and none do in 000008, whose steps start at 100 ms,
before the first forecast can (after 164 ms of context).

The kind is read off the waveform, not the protocol's name, so a new dandiset needs no list of names:
    step    one level held for most of the event
    pulse   away from the holding level for less than MIN_STEP_MS in all (short squares, also in trains)
    ramp    a steady climb or fall
    wave    anything else (noise, chirps, staircases)

scripts/build_stimuli.py writes it next to the shards, one row per sweep in the order of sweeps.parquet.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from patchfm.data.shards import ShardStore

STIMULI_FILE = "stimuli.parquet"
KINDS = ("none", "step", "pulse", "ramp", "wave")       # `kind` is an index into these
COLUMNS = {"kind": np.int8, "first": np.int64, "on": np.int64, "off": np.int64, "amp": np.float32, "rest": bool}
EMPTY = {"kind": 0, "first": -1, "on": -1, "off": -1, "amp": 0.0, "rest": False}
OPENING_MS = 40.0       # the holding level is the median of this much of the start: long enough to outlast a test pulse
MIN_STEP_MS = 50.0
GAP_MS = 150.0          # events closer than this are one (a chirp's zero crossings, a train of pulses)
TEST_PULSE_MS = 30.0    # a shorter pulse that starts in the first 150 ms, 20 ms or more before anything else, is a test pulse
REST_MS = 32.0          # rest needed before an onset
REST_PTP_MV = 5.0
SCAN_S = 2.5            # read first; the rest of a sweep only if a step or ramp goes on (all of it would be 100 GB)


def find_stimulus(stim: np.ndarray, resp: np.ndarray, rate_hz: float) -> dict:
    """The main stimulus of a sweep, as sample indices: `first`, where the current first leaves its holding level;
    `on` and `off`, the first and last sample (seen) of the event that delivers the most charge; `amp`, the step's level
    or the event's largest deviation, relative to the holding level; `rest`, whether the current is held and the
    response quiet for REST_MS before `on`. See the module's docstring for `kind`."""
    ms = rate_hz / 1e3
    opening = stim[:max(1, int(OPENING_MS * ms))]
    base = float(np.median(opening))                        # some sweeps begin inside a test pulse
    noise = 1.4826 * float(np.median(np.abs(opening - base)))       # 000020's currents are commands, 001776's measured
    d = stim - base
    size = np.abs(d)
    tol = max(2.0, 0.02 * float(size.max(initial=0.0)), 5 * noise)
    moved = size > tol
    if not moved.any():
        return dict(EMPTY)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], moved.view(np.int8), [0]])))
    starts, ends = edges[::2], edges[1::2]
    first = int(starts[0])
    if (len(starts) > 1 and first < 150 * ms and ends[0] - first < TEST_PULSE_MS * ms
            and starts[1] - ends[0] > 20 * ms):
        starts, ends = starts[1:], ends[1:]
    apart = starts[1:] - ends[:-1] > GAP_MS * ms
    starts, ends = starts[np.concatenate([[True], apart])], ends[np.concatenate([apart, [True]])]
    charge = np.concatenate([[0.0], np.cumsum(np.where(moved, size, 0.0), dtype=np.float64)])
    k = int(np.argmax(charge[ends] - charge[starts]))
    on, off = int(starts[k]), int(ends[k] - 1)
    e = d[on:off + 1]
    away = moved[on:off + 1]
    kind, amp = "wave", float(e[np.argmax(np.abs(e))])
    if away.sum() < MIN_STEP_MS * ms:
        kind = "pulse"
    elif e.std() > tol and abs(np.corrcoef(np.arange(len(e)), e)[0, 1]) > 0.98:
        kind = "ramp"
    else:
        level = np.rint(e[away]).astype(np.int64)
        lo = level.min()
        mode = float(np.bincount(level - lo).argmax() + lo) if level.max() - lo < 100_000 else np.inf
        if np.mean(np.abs(e - mode) <= tol) > 0.5:
            kind, amp = "step", mode
    a, b = on - int(REST_MS * ms), on - int(ms)             # the current may take a few samples to arrive
    rest = a >= 0 and bool((size[a:b] <= tol).all() and np.ptp(resp[a:b]) < REST_PTP_MV)
    return dict(kind=KINDS.index(kind), first=first, on=on, off=off, amp=amp, rest=rest)


def _read_sweep(store: ShardStore, i: int, seconds: float = np.inf) -> np.ndarray:
    """The start of store.sweep(i), by one file read instead of page faults in the memmap."""
    mm, n = store._data(store._shard[i]), int(min(store._length[i], seconds * store.rate_hz))
    x = np.fromfile(mm.filename, mm.dtype, 2 * n, offset=mm.offset + int(store._offset[i]) * 2 * mm.dtype.itemsize)
    return x.reshape(n, 2).astype(np.float32) + store._offsets[i]


def _scan(args) -> list[dict]:
    root, rows = args
    store = ShardStore(root)
    out = []
    for i in rows:
        x = _read_sweep(store, int(i), SCAN_S)
        r = find_stimulus(x[:, 0], x[:, 1], store.rate_hz)
        length = int(store._length[i])
        if len(x) < length and r["off"] == len(x) - 1:      # it goes on
            if KINDS[r["kind"]] == "wave":
                r["off"] = length - 1
            else:
                x = _read_sweep(store, int(i))
                r = find_stimulus(x[:, 0], x[:, 1], store.rate_hz)
        out.append(r)
    return out


def build_stimuli(root: Path | str, workers: int = 8, chunk: int = 512, rows: np.ndarray | None = None,
                  progress=None) -> pd.DataFrame:
    """Scan the CC/I0 sweeps (or only `rows`, into the file that is there) and write STIMULI_FILE; the others get empty
    rows."""
    store = ShardStore(root)
    if rows is None:
        rows = store.rows(clamp_modes=["CC", "I0"])
        cols = {k: np.full(len(store), EMPTY[k]).astype(t) for k, t in COLUMNS.items()}
    else:
        old = load_stimuli(store)
        cols = {k: old[k].to_numpy(copy=True) for k in COLUMNS}
    s = store.sweeps.iloc[rows]
    rows = rows[np.lexsort((s["offset"], s["shard"]))]      # in file order
    chunks = [rows[a:a + chunk] for a in range(0, len(rows), chunk)]
    with ProcessPoolExecutor(workers) as ex:
        for n, (c, res) in enumerate(zip(chunks, ex.map(_scan, [(str(root), c) for c in chunks]))):
            for k in COLUMNS:
                cols[k][c] = [r[k] for r in res]
            if progress:
                progress(n + 1, len(chunks))
    table = pd.DataFrame(cols)
    table.to_parquet(Path(root) / STIMULI_FILE)
    return table


def load_stimuli(store: ShardStore) -> pd.DataFrame:
    f = store.root / STIMULI_FILE
    if not f.exists():
        raise FileNotFoundError(f"{f} is missing; build it with scripts/build_stimuli.py")
    t = pd.read_parquet(f)
    if len(t) != len(store):
        raise ValueError(f"{f} has {len(t)} rows for {len(store)} sweeps; rebuild it with scripts/build_stimuli.py")
    return t
