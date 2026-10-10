"""Build training shards from the sweep index (see configs/shards.yaml).

Writes $PATCHFM_SHARDS_ROOT/<version>/. Each dandiset is built into its own shard files
and parts/<id>/ tables, then everything is merged (global cell/subject ids, splits,
normalization stats). Dandisets already built are kept unless listed in --ids/--force.

    uv run python scripts/build_shards.py --ids 000008 000020
    uv run python scripts/build_shards.py --ids 001776          # add later; rewrites only 001776
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

from patchfm import paths
from patchfm.data.download import load_config
from patchfm.data.preprocess import load_shard_config
from patchfm.data.shards import build_dandiset, merge


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ids", nargs="+", help="dandisets to (re)build (default: all with index rows and no part yet)")
    p.add_argument("--force", action="store_true", help="rebuild dandisets that already have a part")
    p.add_argument("--workers", type=int, default=4, help="process pool size (raw files are on an HDD)")
    p.add_argument("--config", default=str(paths.DEFAULT_SHARDS_CONFIG))
    p.add_argument("--dandisets-config", default=str(paths.DEFAULT_CONFIG))
    p.add_argument("--out", help="output dir (default: $PATCHFM_SHARDS_ROOT/<version>)")
    p.add_argument("--merge-only", action="store_true")
    args = p.parse_args()

    cfg = load_shard_config(args.config)
    specs = {s.id: s for s in load_config(args.dandisets_config)}
    out = Path(args.out) if args.out else paths.shards_root() / cfg["version"]
    out.mkdir(parents=True, exist_ok=True)
    print(paths.describe())
    print(f"shards: {out}")

    if not args.merge_only:
        idx = paths.index_dir()
        sweeps = pd.read_parquet(idx / "sweeps.parquet")
        files = pd.read_parquet(idx / "files.parquet")
        indexed = sorted(set(sweeps["dandiset_id"]))
        if args.ids:
            ids = [i.zfill(6) for i in args.ids]
            missing = [i for i in ids if i not in indexed]
            if missing:
                p.error(f"no index rows for {missing}; run scripts/build_index.py --ids {' '.join(missing)}")
        else:
            ids = [i for i in indexed if args.force or not (out / "parts" / i / "sweeps.parquet").exists()]
        for did in ids:
            n_files = (files.dandiset_id == did).sum()
            if specs[did].expected_assets and n_files < specs[did].expected_assets:
                print(f"[{did}] WARNING: index has {n_files}/{specs[did].expected_assets} files; building a partial dandiset")
            t0 = time.time()
            res = build_dandiset(specs[did], sweeps, files, cfg, out, workers=args.workers)
            print(f"[{did}] {res['sweeps']} sweeps / {res['cells']} cells / {res['hours']:.1f} h in {res['shards']} shards; "
                  f"{res['excluded']} excluded  ({(time.time() - t0) / 60:.1f} min)")

    m = merge(out, cfg, specs.values())
    print(f"merged: {m['n_sweeps']} sweeps, {m['n_cells']} cells, {m['hours']:.1f} h, {m['n_excluded']} excluded")
    print(pd.DataFrame(m["counts"]).pivot_table(index=["dandiset_id", "clamp_mode"], columns="split",
                                                 values="hours", aggfunc="sum").round(2).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
