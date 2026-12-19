"""Index the main stimulus of each of a shard store's CC/I0 sweeps (patchfm.data.stimuli), into stimuli.parquet next to
the shards.

    uv run python scripts/build_stimuli.py v1_25k_f16
"""

import argparse
import time
from pathlib import Path

from patchfm import paths
from patchfm.data.stimuli import KINDS, build_stimuli


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("shards", help="shard dir, or its name under $PATCHFM_SHARDS_ROOT")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    root = Path(args.shards) if Path(args.shards).is_dir() else paths.shards_root() / args.shards
    t0 = time.time()

    def progress(n, total):
        if n % 25 == 0 or n == total:
            print(f"{n}/{total} chunks, {time.time() - t0:.0f} s", flush=True)

    t = build_stimuli(root, args.workers, progress=progress)
    print(f"{len(t)} sweeps: " + ", ".join(f"{(t.kind == k).sum()} {name} ({t.rest[t.kind == k].sum()} from rest)"
                                           for k, name in enumerate(KINDS) if k))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
