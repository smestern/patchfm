"""Drop cells with mains hum from shard parts that are already built, without their raw files, then merge again.

New builds do this themselves (configs/shards.yaml selection.line_noise_*, preprocess.hum_cells). For parts built
before that, this measures each CC/I0 sweep's hum from the stored data, saves it in parts/<id>/sweeps.parquet
(line_amp_mV, line_ratio), moves the cells that hum_cells picks to excluded.parquet (reason line_noise_cell) and
merges. The data stays in the shard files, unlisted. The first run keeps the part tables as *.before_hum.parquet,
and later runs start from those, so the thresholds can be changed and the script run again.
stimuli.parquet is carried over by sweep_uid, so it needs no new scan.

    uv run python scripts/drop_line_noise.py                 # every part
    uv run python scripts/drop_line_noise.py --dry-run       # measure and report, change nothing
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from patchfm import paths
from patchfm.data.download import load_config
from patchfm.data.preprocess import hum_cells, line_noise, load_shard_config
from patchfm.data.shards import drop_cells, merge
from patchfm.data.stimuli import STIMULI_FILE

TABLES = ("sweeps", "cells", "excluded")


def _measure(args) -> list[tuple[int, float, float]]:
    path, rate, items = args
    data = np.load(path, mmap_mode="r")
    return [(i, *line_noise(np.asarray(data[o:o + n, 1], dtype=np.float64), rate)) for i, o, n in items]


def measure(out: Path, s: pd.DataFrame, rate: float, workers: int) -> pd.DataFrame:
    s = s.copy()
    s["line_amp_mV"], s["line_ratio"] = np.nan, np.nan
    cc = s[s.clamp_mode.isin(["CC", "I0"])]
    tasks = [(str(out / "data" / shard), rate, list(zip(g.index, g.offset, g.length))) for shard, g in cc.groupby("shard")]
    with ProcessPoolExecutor(workers) as ex:
        for res in ex.map(_measure, tasks):
            for i, a, r in res:
                s.at[i, "line_amp_mV"], s.at[i, "line_ratio"] = a, r
    return s


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", nargs="+", help="parts to check (default all)")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--remeasure", action="store_true", help="measure again even where the built tables have line_*")
    p.add_argument("--config", default=str(paths.DEFAULT_SHARDS_CONFIG))
    p.add_argument("--dandisets-config", default=str(paths.DEFAULT_CONFIG))
    args = p.parse_args()
    cfg = load_shard_config(args.config)
    sel = cfg["selection"]
    out = paths.shards_root() / cfg["version"]
    ids = [i.zfill(6) for i in args.ids] if args.ids else sorted(d.name for d in (out / "parts").iterdir())
    old_uids = pd.read_parquet(out / "sweeps.parquet", columns=["sweep_uid"]).sweep_uid
    old_stim = pd.read_parquet(out / STIMULI_FILE) if (out / STIMULI_FILE).exists() else None

    for did in ids:
        part, t0 = out / "parts" / did, time.time()
        orig = {k: part / f"{k}.before_hum.parquet" for k in TABLES}     # re-runs start from the tables as built
        tables = {k: pd.read_parquet(orig[k] if orig[k].exists() else part / f"{k}.parquet") for k in TABLES}
        s = tables["sweeps"]
        if "line_ratio" not in s or args.remeasure:
            s = measure(out, s, cfg["rate_hz"], args.workers)
        uids = hum_cells(s, sel)
        sub = s[s.clamp_mode.isin(["CC", "I0"]) & (s.response_max < -20)]
        hum = (sub.line_ratio > sel["line_noise_ratio"]) & (sub.line_amp_mV >= sel["line_noise_min_mV"])
        gone = s.cell_uid.isin(uids)
        print(f"[{did}] sweeps without spikes with hum: {int(hum.sum())}/{len(sub)}; cells dropped: {len(uids)}/"
              f"{s.cell_uid.nunique()} ({int(gone.sum())} sweeps, {s.duration_s[gone].sum() / 3600:.2f} h)  "
              f"({time.time() - t0:.0f} s)", flush=True)
        if args.dry_run:
            continue
        for k in TABLES:
            if not orig[k].exists():
                shutil.copy2(part / f"{k}.parquet", orig[k])
        s, cells, excl = drop_cells(s, tables["cells"], tables["excluded"], uids, "line_noise_cell")
        s.to_parquet(part / "sweeps.parquet", index=False)
        cells.to_parquet(part / "cells.parquet", index=False)
        excl.to_parquet(part / "excluded.parquet", index=False)

    if args.dry_run:
        return 0
    m = merge(out, cfg, load_config(args.dandisets_config))
    print(f"merged: {m['n_sweeps']} sweeps, {m['n_cells']} cells, {m['hours']:.1f} h, {m['n_excluded']} excluded")
    if old_stim is not None:
        new_uids = pd.read_parquet(out / "sweeps.parquet", columns=["sweep_uid"]).sweep_uid
        pos = pd.Series(np.arange(len(old_uids)), index=old_uids.to_numpy())
        if not new_uids.isin(pos.index).all():
            print("stimuli.parquet: some sweeps are new; run scripts/build_stimuli.py")
            return 1
        old_stim.iloc[pos[new_uids].to_numpy()].reset_index(drop=True).to_parquet(out / STIMULI_FILE)
        print(f"stimuli.parquet carried over: {len(new_uids)} rows")
    return 0


if __name__ == "__main__":
    sys.exit(main())
