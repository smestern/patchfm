"""Download the configured dandisets with the dandi CLI, then verify them.

Examples:
    uv run python scripts/download.py --pilot          # one subject folder per dandiset
    uv run python scripts/download.py                  # full, all dandisets (resumable)
    uv run python scripts/download.py --ids 000008     # one dandiset
    uv run python scripts/download.py --verify-only    # just compare local vs DANDI API
"""

from __future__ import annotations

import argparse
import sys

from patchfm import paths
from patchfm.data.download import load_config, run_download, verify, verify_passed


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(paths.DEFAULT_CONFIG))
    p.add_argument("--ids", nargs="+", help="subset of dandiset ids (default: all in config)")
    p.add_argument("--pilot", action="store_true", help="download only each dandiset's pilot_path folder")
    p.add_argument("--verify-only", action="store_true", help="skip download, only verify")
    p.add_argument("-J", "--jobs", type=int, default=8, help="parallel download jobs (dandi -J)")
    # skip, not refresh: refresh re-downloads on any mtime mismatch, which hits every
    # file copied in from another cache. Integrity is checked by verify (path + size).
    p.add_argument("-e", "--existing", default="skip",
                   choices=["error", "skip", "overwrite", "overwrite-different", "refresh"])
    args = p.parse_args()

    print(paths.describe())
    specs = load_config(args.config)
    if args.ids:
        wanted = {i.zfill(6) for i in args.ids}
        unknown = wanted - {s.id for s in specs}
        if unknown:
            p.error(f"ids not in config: {sorted(unknown)}")
        specs = [s for s in specs if s.id in wanted]

    all_ok = True
    for spec in specs:
        prefix = spec.pilot_path if args.pilot else None
        if args.pilot and not prefix:
            print(f"[{spec.id}] no pilot_path configured; skipping")
            continue
        if not args.verify_only:
            rc = run_download(spec, path=prefix, jobs=args.jobs, existing=args.existing)
            if rc != 0:
                print(f"[{spec.id}] WARNING: dandi exited with {rc}; verifying anyway")
        counts = verify(spec, path_prefix=prefix)
        ok = verify_passed(counts)
        all_ok &= ok
        print(
            f"[{spec.id}] verify {'PASS' if ok else 'FAIL'}: "
            f"{counts['ok']}/{counts['remote_total']} ok, {counts['missing']} missing, "
            f"{counts['size_mismatch']} size mismatch, {counts['extra']} extra  -> {counts['csv']}"
        )
        if not args.pilot and spec.expected_assets and counts["remote_total"] != spec.expected_assets:
            print(f"[{spec.id}] NOTE: API lists {counts['remote_total']} assets, config expects {spec.expected_assets}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
