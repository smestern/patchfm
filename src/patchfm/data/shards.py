"""Write and read training shards.

Layout under <shards_root>/<version>/:
  data/<dandiset>-NNNNN.npy   float16 [T, 2] (col 0 stimulus, col 1 response), stored as x - offset
  parts/<dandiset>/{sweeps,cells,excluded}.parquet   per-dandiset build outputs
  sweeps.parquet, cells.parquet, excluded.parquet, manifest.json   merged, global ids + splits

A cell (= one NWB file x electrode) never spans two shards and its sweeps are contiguous
both on disk and in sweeps.parquet, so k sweeps of one cell are cheap to fetch together.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

from patchfm import paths
from patchfm.data.download import DandisetSpec
from patchfm.data.preprocess import CHANNELS, DISPLAY, EXPECTED_UNITS, hum_cells, process_file, select_sweeps
from patchfm.data.qc import flag_sweeps

FORMAT_VERSION = 1
CELL_META = ("subject_id", "species", "genotype", "sex", "age")


# ---------------------------------------------------------------- ids and splits

def cell_uid(dandiset_id: str, asset_path: str, electrode) -> str:
    return f"{dandiset_id}/{asset_path}#{electrode}"


def stable_unit(key: str, salt: str) -> float:
    """Deterministic hash of a string to [0, 1); independent of PYTHONHASHSEED."""
    h = hashlib.blake2b(f"{salt}|{key}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**64


def assign_split(subject_key: str, split_cfg: dict) -> str:
    u = stable_unit(subject_key, split_cfg["salt"])
    if u < split_cfg["test_frac"]:
        return "test"
    if u < split_cfg["test_frac"] + split_cfg["val_frac"]:
        return "val"
    return "train"


def is_heldout_sweep(sweep_uid: str, split_cfg: dict) -> bool:
    return stable_unit(sweep_uid, split_cfg["salt"] + "|sweep") < split_cfg["heldout_sweep_frac"]


# ---------------------------------------------------------------- writer

class ShardWriter:
    """Append whole cells; close a shard at the first cell boundary past `shard_bytes`."""

    def __init__(self, data_dir: Path, prefix: str, shard_bytes: int):
        self.data_dir, self.prefix, self.shard_bytes = data_dir, prefix, shard_bytes
        self.buf: list[np.ndarray] = []
        self.buf_len = 0
        self.buf_bytes = 0
        self.index = 0
        self.written: list[dict] = []

    @property
    def current_name(self) -> str:
        return f"{self.prefix}-{self.index:05d}.npy"

    def add_cell(self, arrays: list[np.ndarray]) -> list[tuple[str, int]]:
        positions = []
        for a in arrays:
            positions.append((self.current_name, self.buf_len))
            self.buf.append(a)
            self.buf_len += a.shape[0]
            self.buf_bytes += a.nbytes
        if self.buf_bytes >= self.shard_bytes:
            self.flush()
        return positions

    def flush(self):
        if not self.buf:
            return
        arr = np.concatenate(self.buf, axis=0)
        path = self.data_dir / self.current_name
        np.save(path, arr)
        self.written.append({"shard": self.current_name, "samples": int(arr.shape[0]), "bytes": path.stat().st_size})
        self.buf, self.buf_len, self.buf_bytes = [], 0, 0
        self.index += 1


def _bounded_ordered_map(fn, tasks: list, workers: int, in_flight: int) -> Iterator:
    """Like ProcessPoolExecutor.map (ordered) but caps queued results to bound memory."""
    if workers <= 1:
        yield from map(fn, tasks)
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        it = iter(tasks)
        q: deque = deque()
        for t in it:
            q.append(ex.submit(fn, t))
            if len(q) >= in_flight:
                break
        while q:
            yield q.popleft().result()
            nxt = next(it, None)
            if nxt is not None:
                q.append(ex.submit(fn, nxt))


# ---------------------------------------------------------------- build one dandiset

def build_dandiset(
    spec: DandisetSpec,
    index_sweeps: pd.DataFrame,
    index_files: pd.DataFrame,
    cfg: dict,
    out_dir: Path,
    *,
    raw_root: Path | None = None,
    workers: int = 4,
    progress: bool = True,
) -> dict:
    """Process one dandiset's indexed sweeps into data/<id>-*.npy + parts/<id>/*.parquet."""
    did = spec.id
    raw_root = raw_root or paths.dandiset_dir(did)
    data_dir, part_dir = out_dir / "data", out_dir / "parts" / did
    data_dir.mkdir(parents=True, exist_ok=True)
    part_dir.mkdir(parents=True, exist_ok=True)
    for old in data_dir.glob(f"{did}-*.npy"):  # full rebuild of this dandiset
        old.unlink()

    if spec.clamp_modes:  # a per-dandiset narrower selection (e.g. CC/I0 only, to save disk)
        cfg = {**cfg, "selection": {**cfg["selection"], "include_clamp_modes": list(spec.clamp_modes)}}
    flagged = flag_sweeps(index_sweeps[index_sweeps.dandiset_id == did])
    kept, excluded_idx = select_sweeps(flagged, cfg)
    files = index_files[index_files.dandiset_id == did].set_index("asset_path")

    tasks = []
    for asset, g in kept.groupby("asset_path", sort=True):
        g = g.sort_values(["sweep_number", "series_name"], na_position="last")
        tasks.append({
            "path": str(raw_root / asset),
            "rows": g.to_dict("records"),
            "unit_fix": spec.unit_fix,
            "cfg": cfg,
            "session_description": files["session_description"].get(asset) if "session_description" in files else None,
        })

    writer = ShardWriter(data_dir, did, int(cfg["shard_size_mb"]) * 2**20)
    sweep_rows, cell_rows, excl_rows = [], [], []
    results = _bounded_ordered_map(process_file, tasks, workers, in_flight=4 * max(workers, 1))
    if progress:
        from tqdm import tqdm
        results = tqdm(results, total=len(tasks), unit="file", desc=did)

    for task, res in zip(tasks, results):
        excl_rows += res["excluded"]
        by_cell: dict[str, list] = {}
        for meta, arr in res["sweeps"]:
            by_cell.setdefault(cell_uid(did, meta["asset_path"], meta["electrode"]), []).append((meta, arr))
        for cuid, items in by_cell.items():
            positions = writer.add_cell([a for _, a in items])
            asset = items[0][0]["asset_path"]
            frow = files.loc[asset] if asset in files.index else {}
            for pos, ((meta, _), (shard, offset)) in enumerate(zip(items, positions)):
                sweep_rows.append({**meta, "cell_uid": cuid, "cell_sweep_pos": pos,
                                   "sweep_uid": f"{did}/{asset}:{meta['series_name']}",
                                   "shard": shard, "offset": offset})
            cell_rows.append({
                "cell_uid": cuid, "dandiset_id": did, "asset_path": asset, "electrode": items[0][0]["electrode"],
                **{k: (frow.get(k) if hasattr(frow, "get") else None) for k in CELL_META},
                "n_sweeps": len(items), "total_s": float(sum(m["duration_s"] for m, _ in items)),
            })
    writer.flush()

    excluded = pd.concat([excluded_idx, pd.DataFrame(excl_rows)], ignore_index=True)
    sweeps_df, cells_df = pd.DataFrame(sweep_rows), pd.DataFrame(cell_rows)
    sweeps_df, cells_df, excluded = drop_cells(sweeps_df, cells_df, excluded, hum_cells(sweeps_df, cfg["selection"]),
                                               "line_noise_cell")
    sweeps_df.to_parquet(part_dir / "sweeps.parquet", index=False)
    cells_df.to_parquet(part_dir / "cells.parquet", index=False)
    excluded.to_parquet(part_dir / "excluded.parquet", index=False)
    (part_dir / "shards.json").write_text(json.dumps(writer.written, indent=1))
    return {"dandiset_id": did, "files": len(tasks), "sweeps": len(sweeps_df), "cells": len(cells_df),
            "excluded": len(excluded), "shards": len(writer.written),
            "hours": float(sweeps_df["duration_s"].sum() / 3600) if len(sweeps_df) else 0.0}


# ---------------------------------------------------------------- merge parts -> global tables

def drop_cells(sweeps: pd.DataFrame, cells: pd.DataFrame, excluded: pd.DataFrame, uids, reason: str):
    """Move whole cells out of a part's tables: their sweeps go to excluded with this reason. Their data stays in the
    shard files, unlisted."""
    gone = sweeps.cell_uid.isin(uids)
    if not gone.any():
        return sweeps, cells, excluded
    ex = sweeps.loc[gone, ["dandiset_id", "asset_path", "series_name", "clamp_mode", "stimulus_description"]].copy()
    ex["reason"], ex["detail"] = reason, None
    return (sweeps[~gone].reset_index(drop=True), cells[~cells.cell_uid.isin(uids)].reset_index(drop=True),
            pd.concat([excluded, ex], ignore_index=True))


def _git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=paths.REPO_ROOT, capture_output=True, text=True)
        if out.returncode != 0:
            return None  # e.g. no commits yet
        return out.stdout.strip() or None
    except OSError:
        return None


def norm_stats(sweeps: pd.DataFrame) -> dict:
    """Per clamp mode + channel mean/std over train-split sweeps, pooled from per-sweep stats."""
    out = {}
    tr = sweeps[sweeps["split"] == "train"]
    for mode, g in tr.groupby("clamp_mode"):
        n = g["length"].astype(np.float64)
        out[mode] = {}
        for ch in CHANNELS:
            mu, sd = g[f"{ch}_mean"], g[f"{ch}_std"]
            mean = float((n * mu).sum() / n.sum())
            var = float((n * (sd**2 + mu**2)).sum() / n.sum() - mean**2)
            std = float(np.sqrt(max(var, 0.0)))
            # Constant channels (I0 stimulus is all zeros) get std 1 so normalizing is a no-op.
            out[mode][ch] = {"mean": mean, "std": std if std > 1e-9 else 1.0}
    return out


def merge(out_dir: Path, cfg: dict, specs: Iterable[DandisetSpec]) -> dict:
    specs = list(specs)
    part_dirs = sorted(p for p in (out_dir / "parts").iterdir() if (p / "sweeps.parquet").exists())
    sweeps = pd.concat([pd.read_parquet(p / "sweeps.parquet") for p in part_dirs], ignore_index=True)
    cells = pd.concat([pd.read_parquet(p / "cells.parquet") for p in part_dirs], ignore_index=True)
    excluded = pd.concat([pd.read_parquet(p / "excluded.parquet") for p in part_dirs], ignore_index=True)
    shards = {p.name: json.loads((p / "shards.json").read_text()) for p in part_dirs}

    split_cfg = cfg["split"]
    cells["subject_key"] = cells["dandiset_id"] + "/" + cells["subject_id"].astype(str)
    cells = cells.sort_values("cell_uid").reset_index(drop=True)
    cells["cell_idx"] = np.arange(len(cells))
    subj = {k: i for i, k in enumerate(sorted(cells["subject_key"].unique()))}
    cells["subject_idx"] = cells["subject_key"].map(subj)
    dsets = {k: i for i, k in enumerate(sorted(cells["dandiset_id"].unique()))}
    cells["dandiset_idx"] = cells["dandiset_id"].map(dsets)
    cells["split"] = cells["subject_key"].map(lambda k: assign_split(k, split_cfg))

    sweeps = sweeps.merge(cells[["cell_uid", "cell_idx", "subject_idx", "dandiset_idx", "split"]], on="cell_uid", how="left")
    sweeps = sweeps.sort_values(["cell_idx", "cell_sweep_pos"]).reset_index(drop=True)
    sweeps["heldout_sweep"] = (sweeps["split"] == "train") & sweeps["sweep_uid"].map(lambda u: is_heldout_sweep(u, split_cfg))
    bounds = sweeps.reset_index().groupby("cell_idx")["index"].agg(["min", "max"])
    cells["row_start"] = cells["cell_idx"].map(bounds["min"]).astype(int)
    cells["row_end"] = cells["cell_idx"].map(bounds["max"]).astype(int) + 1

    sweeps.to_parquet(out_dir / "sweeps.parquet", index=False)
    cells.to_parquet(out_dir / "cells.parquet", index=False)
    excluded.to_parquet(out_dir / "excluded.parquet", index=False)

    counts = (sweeps.groupby(["dandiset_id", "clamp_mode", "split"])
              .agg(sweeps=("sweep_uid", "size"), cells=("cell_idx", "nunique"), hours=("duration_s", lambda x: x.sum() / 3600))
              .reset_index().to_dict("records"))
    manifest = {
        "format_version": FORMAT_VERSION,
        "version": cfg["version"],
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git_commit": _git_commit(),
        "rate_hz": cfg["rate_hz"],
        "dtype": cfg["dtype"],
        "channels": list(CHANNELS),
        "units": {mode: {"stimulus": DISPLAY[s][1], "response": DISPLAY[r][1]} for mode, (s, r) in EXPECTED_UNITS.items()},
        "storage": "value = float32(stored) + {stim,resp}_offset (per sweep, float32)",
        "stimulus_reference": ("stimulus is the protocol waveform relative to the amplifier's holding level: "
                               "CC excludes bias current (see bias_current column, when recorded); "
                               "VC commands are relative to the holding potential"),
        "resampling": "response: scipy.signal.resample_poly (padtype=line); stimulus: block mean for integer decimation",
        "config": cfg,
        "dandisets": [{"id": s.id, "version": s.version, "unit_fix": s.unit_fix} for s in specs if s.id in shards],
        "shards": shards,
        "counts": counts,
        "norm_stats": norm_stats(sweeps),
        "n_sweeps": len(sweeps), "n_cells": len(cells), "n_excluded": len(excluded),
        "hours": float(sweeps["duration_s"].sum() / 3600),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return manifest


# ---------------------------------------------------------------- reader

class ShardStore:
    """Random access to stored sweeps; numpy only (wrap in a torch Dataset later)."""

    def __init__(self, root: Path | str, norm_stats: dict | None = None):
        """norm_stats: use these instead of the manifest's, e.g. the ones a checkpoint was trained with,
        which a rebuild that adds data would otherwise change under it."""
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text())
        self.norm_stats = norm_stats or self.manifest["norm_stats"]
        self.sweeps = pd.read_parquet(self.root / "sweeps.parquet")
        self.cells = pd.read_parquet(self.root / "cells.parquet")
        self.rate_hz = float(self.manifest["rate_hz"])
        self._shard_names = sorted(self.sweeps["shard"].unique())
        code = {n: i for i, n in enumerate(self._shard_names)}
        s = self.sweeps
        self._shard = s["shard"].map(code).to_numpy()
        self._offset = s["offset"].to_numpy(np.int64)
        self._length = s["length"].to_numpy(np.int64)
        self._offsets = s[["stim_offset", "resp_offset"]].to_numpy(np.float32)
        self._cell = s["cell_idx"].to_numpy()
        self._split = s["split"].to_numpy()
        self._mode = s["clamp_mode"].to_numpy()
        self._heldout = s["heldout_sweep"].to_numpy(bool)
        self._dandiset = s["dandiset_id"].to_numpy()
        self._row_start = self.cells["row_start"].to_numpy()
        self._row_end = self.cells["row_end"].to_numpy()
        self._mm: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.sweeps)

    def _data(self, code: int) -> np.ndarray:
        if code not in self._mm:
            self._mm[code] = np.load(self.root / "data" / self._shard_names[code], mmap_mode="r")
        return self._mm[code]

    def window(self, i: int, start: int = 0, length: int | None = None) -> np.ndarray:
        """float32 [L, 2] (stimulus, response) in display units, offsets restored."""
        n = self._length[i]
        length = n - start if length is None else length
        if start < 0 or start + length > n:
            raise IndexError(f"window [{start}, {start + length}) outside sweep of length {n}")
        o = self._offset[i] + start
        out = self._data(self._shard[i])[o:o + length].astype(np.float32)
        out += self._offsets[i]
        return out

    def sweep(self, i: int) -> np.ndarray:
        return self.window(i)

    def cell_rows(self, cell_idx: int) -> range:
        return range(int(self._row_start[cell_idx]), int(self._row_end[cell_idx]))

    def rows(self, split=None, clamp_modes=None, heldout: bool | None = None, min_length: int = 0,
             dandisets=None) -> np.ndarray:
        m = self._length >= min_length
        if split is not None:
            m &= np.isin(self._split, [split] if isinstance(split, str) else list(split))
        if clamp_modes is not None:
            m &= np.isin(self._mode, list(clamp_modes))
        if heldout is not None:
            m &= self._heldout == heldout
        if dandisets is not None:
            m &= np.isin(self._dandiset, [dandisets] if isinstance(dandisets, str) else list(dandisets))
        return np.flatnonzero(m)

    def sample_windows(self, rng: np.random.Generator, n: int, length: int, *, split=None, clamp_modes=None,
                       heldout: bool | None = None, dandisets=None, same_cell_k: int | None = None):
        """Random windows, sampled uniformly over time (rows weighted by length).

        Returns (windows, rows): [n, length, 2] and [n], or with same_cell_k:
        [n, k, length, 2] and [n, k], where each group of k comes from one cell
        (distinct sweeps when the cell has at least k eligible ones).
        """
        rows = self.rows(split, clamp_modes, heldout, min_length=length, dandisets=dandisets)
        if rows.size == 0:
            raise ValueError("no sweeps match the filters / window length")
        w = (self._length[rows] - length + 1).astype(np.float64)
        if same_cell_k is None:
            pick = rng.choice(rows, size=n, p=w / w.sum())
            starts = rng.integers(0, self._length[pick] - length + 1)
            return np.stack([self.window(i, s, length) for i, s in zip(pick, starts)]), pick
        cells = self._cell[rows]
        uniq, inv = np.unique(cells, return_inverse=True)
        cw = np.bincount(inv, weights=w)
        chosen = rng.choice(len(uniq), size=n, p=cw / cw.sum())
        out_rows = np.empty((n, same_cell_k), dtype=np.int64)
        for j, c in enumerate(chosen):
            cand = rows[inv == c]
            out_rows[j] = rng.choice(cand, size=same_cell_k, replace=cand.size < same_cell_k)
        flat = out_rows.ravel()
        starts = rng.integers(0, self._length[flat] - length + 1)
        wins = np.stack([self.window(i, s, length) for i, s in zip(flat, starts)])
        return wins.reshape(n, same_cell_k, length, 2), out_rows

    def norm_params(self, rows) -> tuple[np.ndarray, np.ndarray]:
        """Per-row (mean, std), each float32 [n, 2], from the train-split stats of each row's clamp mode."""
        st = self.norm_stats
        modes = self._mode[np.asarray(rows)]
        mean = np.zeros((modes.size, 2), np.float32)
        std = np.ones((modes.size, 2), np.float32)
        for mode in np.unique(modes):
            sel = modes == mode
            mean[sel] = [st[mode][c]["mean"] for c in CHANNELS]
            std[sel] = [st[mode][c]["std"] for c in CHANNELS]
        return mean, std

    def normalize(self, x: np.ndarray, clamp_mode: str) -> np.ndarray:
        st = self.norm_stats[clamp_mode]
        mean = np.array([st[c]["mean"] for c in CHANNELS], dtype=np.float32)
        std = np.array([st[c]["std"] for c in CHANNELS], dtype=np.float32)
        return (x - mean) / np.where(std > 0, std, 1.0).astype(np.float32)
