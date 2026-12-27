"""Download pinned dandisets with the dandi CLI and verify them against the DANDI API."""

from __future__ import annotations

import csv
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import yaml

from patchfm import paths

# Files dandi writes next to assets that are not assets themselves.
NON_ASSET_FILES = {"dandiset.yaml"}


@dataclass(frozen=True)
class DandisetSpec:
    id: str
    version: str
    label: str = ""
    title: str = ""
    pilot_path: str | None = None
    expected_assets: int | None = None
    unit_fix: dict | None = None  # {response_scale, stimulus_scale} applied to claimed-SI values
    clamp_modes: list | None = None  # shard build: these modes instead of shards.yaml's include_clamp_modes


def load_config(path: Path = paths.DEFAULT_CONFIG) -> list[DandisetSpec]:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    specs = []
    for d in cfg["dandisets"]:
        # YAML can turn unquoted 000008 into an int; DANDI ids are 6-digit strings.
        d = {**d, "id": str(d["id"]).zfill(6), "version": str(d["version"])}
        specs.append(DandisetSpec(**d))
    return specs


def dandi_url(spec: DandisetSpec, path: str | None = None) -> str:
    """Resource identifier for `dandi download`.

    Whole dandiset -> ``DANDI:<id>/<version>``; a folder or asset inside it ->
    ``dandi://DANDI/<id>@<version>/<path>`` (trailing slash = folder).
    """
    if path:
        return f"dandi://DANDI/{spec.id}@{spec.version}/{path.lstrip('/')}"
    return f"DANDI:{spec.id}/{spec.version}"


def dandi_executable() -> str:
    # Prefer the dandi installed alongside the running interpreter (the uv venv).
    exe = shutil.which("dandi", path=str(Path(sys.executable).parent)) or shutil.which("dandi")
    if exe is None:
        raise FileNotFoundError("dandi CLI not found; run `uv sync` first")
    return exe


def download_command(
    spec: DandisetSpec,
    output_dir: Path,
    *,
    path: str | None = None,
    jobs: int = 8,
    existing: str = "skip",
) -> list[str]:
    cmd = [
        dandi_executable(), "download",
        "-o", str(output_dir),
        "-e", existing,
        "-J", str(jobs),
    ]
    if path:
        # Keep <id>/<path> layout so pilot files land where the full download will.
        cmd.append("--preserve-tree")
    cmd.append(dandi_url(spec, path))
    return cmd


def run_download(
    spec: DandisetSpec,
    *,
    path: str | None = None,
    jobs: int = 8,
    existing: str = "skip",
) -> int:
    """Run `dandi download`, teeing output to logs/. Returns the CLI exit code."""
    out = paths.raw_dir()
    out.mkdir(parents=True, exist_ok=True)
    paths.logs_dir().mkdir(parents=True, exist_ok=True)
    tag = "pilot" if path else "full"
    log_path = paths.logs_dir() / f"download_{spec.id}_{tag}_{time.strftime('%Y%m%d-%H%M%S')}.log"
    cmd = download_command(spec, out, path=path, jobs=jobs, existing=existing)
    print(f"[{spec.id}] {' '.join(cmd)}")
    print(f"[{spec.id}] log: {log_path}")
    with open(log_path, "w", encoding="utf-8") as log:
        log.write(" ".join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            log.write(line)
            log.flush()
            sys.stdout.write(line)
        rc = proc.wait()
        log.write(f"\n[exit code {rc}]\n")
    print(f"[{spec.id}] dandi download exit code {rc}")
    return rc


def verify(spec: DandisetSpec, *, path_prefix: str | None = None) -> dict[str, int]:
    """Compare local files against the published asset list (path + size).

    Writes raw/<id>_verify[_pilot].csv (outside the dandiset folder so it is never
    mistaken for an asset) and returns counts per status.
    """
    from dandi.dandiapi import DandiAPIClient

    local_root = paths.dandiset_dir(spec.id)
    rows = []
    remote_paths = set()
    with DandiAPIClient() as client:
        ds = client.get_dandiset(spec.id, spec.version)
        assets = ds.get_assets_with_path_prefix(path_prefix) if path_prefix else ds.get_assets()
        for asset in assets:
            remote_paths.add(asset.path)
            local = local_root / asset.path
            if not local.exists():
                status, local_size = "missing", None
            else:
                local_size = local.stat().st_size
                status = "ok" if local_size == asset.size else "size_mismatch"
            rows.append({"path": asset.path, "remote_size": asset.size,
                         "local_size": local_size, "status": status})

    if local_root.exists():
        for f in local_root.rglob("*"):
            if not f.is_file():
                continue
            rel = f.relative_to(local_root).as_posix()
            if path_prefix and not rel.startswith(path_prefix):
                continue
            if rel in NON_ASSET_FILES or rel in remote_paths:
                continue
            rows.append({"path": rel, "remote_size": None,
                         "local_size": f.stat().st_size, "status": "extra"})

    suffix = "_pilot" if path_prefix else ""
    out_csv = paths.raw_dir() / f"{spec.id}_verify{suffix}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "remote_size", "local_size", "status"])
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["status"] != "ok", r["path"])))

    counts = {s: 0 for s in ("ok", "missing", "size_mismatch", "extra")}
    for r in rows:
        counts[r["status"]] += 1
    counts["remote_total"] = len(remote_paths)
    counts["csv"] = str(out_csv)  # type: ignore[assignment]
    return counts


def verify_passed(counts: dict) -> bool:
    return counts["missing"] == 0 and counts["size_mismatch"] == 0
