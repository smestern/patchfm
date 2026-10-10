"""Build the sweep-level index over downloaded NWB files.

Writes <data root>/index/{files.parquet, sweeps.parquet, errors.csv}. Incremental:
files already indexed with the same size are skipped unless --force, so this can be
re-run while a download is still in progress.

    uv run python scripts/build_index.py
    uv run python scripts/build_index.py --ids 000008 --workers 4
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from patchfm import paths
from patchfm.data.download import load_config
from patchfm.data.nwb_index import index_file

KEY = ["dandiset_id", "asset_path"]


def discover(ids: list[str]) -> list[tuple[str, str, str, int]]:
    """(abs_path, dandiset_id, asset_path, size) for every complete .nwb on disk."""
    out = []
    for did in ids:
        root = paths.dandiset_dir(did)
        if not root.exists():
            print(f"[{did}] not downloaded yet ({root}); skipping")
            continue
        for p in sorted(root.rglob("*.nwb")):
            # dandi stages in-progress downloads under *.dandidownload/
            if any(part.endswith(".dandidownload") for part in p.parts):
                continue
            out.append((str(p), did, p.relative_to(root).as_posix(), p.stat().st_size))
    return out


def _read(path, kind):
    if not path.exists():
        return None
    return pd.read_parquet(path) if kind == "parquet" else pd.read_csv(path, dtype={"dandiset_id": str})


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(paths.DEFAULT_CONFIG))
    p.add_argument("--ids", nargs="+")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--force", action="store_true", help="re-index files already in the index")
    p.add_argument("--no-stats", action="store_true", help="skip reading sample data (layout only)")
    args = p.parse_args()

    print(paths.describe())
    ids = [i.zfill(6) for i in args.ids] if args.ids else [s.id for s in load_config(args.config)]
    out_dir = paths.index_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    files_pq, sweeps_pq, errors_csv = out_dir / "files.parquet", out_dir / "sweeps.parquet", out_dir / "errors.csv"

    old_files = None if args.force else _read(files_pq, "parquet")
    old_sweeps = None if args.force else _read(sweeps_pq, "parquet")
    old_errors = None if args.force else _read(errors_csv, "csv")

    todo = discover(ids)
    if old_files is not None:
        done = {(r.dandiset_id, r.asset_path, r.file_size) for r in old_files.itertuples()}
        todo = [t for t in todo if (t[1], t[2], t[3]) not in done]
    print(f"{len(todo)} files to index")

    file_rows, sweep_rows, error_rows = [], [], []
    if todo:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(index_file, path, did, rel, stats=not args.no_stats)
                    for path, did, rel, _ in todo]
            for fut in tqdm(as_completed(futs), total=len(futs), unit="file"):
                frow, srows, errs = fut.result()
                if frow is not None:
                    file_rows.append(frow)
                sweep_rows.extend(srows)
                error_rows.extend(errs)

    # Merge with the previous index, replacing any rows for files processed this run.
    processed = pd.DataFrame([(t[1], t[2]) for t in todo], columns=KEY)

    def merge(old, new_rows):
        new = pd.DataFrame(new_rows)
        if old is None or old.empty:
            return new
        keep = old.merge(processed, on=KEY, how="left", indicator=True)
        keep = keep[keep["_merge"] == "left_only"].drop(columns="_merge")
        return pd.concat([keep, new], ignore_index=True) if not new.empty else keep

    files_df = merge(old_files, file_rows)
    sweeps_df = merge(old_sweeps, sweep_rows)
    errors_df = merge(old_errors, error_rows)
    if errors_df.empty:
        errors_df = pd.DataFrame(columns=KEY + ["series_name", "error"])

    if not files_df.empty:
        files_df.sort_values(KEY).to_parquet(files_pq, index=False)
    if not sweeps_df.empty:
        sweeps_df.sort_values(KEY + ["series_name"]).to_parquet(sweeps_pq, index=False)
    errors_df.to_csv(errors_csv, index=False)

    print(f"files:  {len(files_df)} rows -> {files_pq}")
    print(f"sweeps: {len(sweeps_df)} rows -> {sweeps_pq}")
    print(f"errors: {len(errors_df)} rows -> {errors_csv}  (this run: {len(error_rows)})")
    if not files_df.empty:
        print(files_df.groupby("dandiset_id").size().rename("files").to_string())
    return 1 if error_rows else 0


if __name__ == "__main__":
    sys.exit(main())
