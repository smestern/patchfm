"""Resolve on-disk locations. Data lives outside the repo under PATCHFM_DATA_ROOT."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_VAR = "PATCHFM_DATA_ROOT"
DEFAULT_CONFIG = REPO_ROOT / "configs" / "dandisets.yaml"


def data_root() -> Path:
    env = os.environ.get(ENV_VAR)
    return Path(env) if env else REPO_ROOT / "data"


def raw_dir() -> Path:
    """Output dir passed to `dandi download -o`; dandi creates <id>/ beneath it."""
    return data_root() / "raw"


def dandiset_dir(dandiset_id: str) -> Path:
    return raw_dir() / dandiset_id


def index_dir() -> Path:
    return data_root() / "index"


def reports_dir() -> Path:
    return data_root() / "reports"


def logs_dir() -> Path:
    return data_root() / "logs"


SHARDS_ENV_VAR = "PATCHFM_SHARDS_ROOT"
DEFAULT_SHARDS_CONFIG = REPO_ROOT / "configs" / "shards.yaml"


def shards_root() -> Path:
    """Training shards live on fast storage (NVMe), separate from the raw NWB files."""
    env = os.environ.get(SHARDS_ENV_VAR)
    return Path(env) if env else data_root() / "shards"


RUNS_ENV_VAR = "PATCHFM_RUNS_ROOT"
DEFAULT_TRAIN_CONFIG = REPO_ROOT / "configs" / "train.yaml"


def runs_root() -> Path:
    """Training runs and evaluation outputs (checkpoints, TensorBoard logs, reports)."""
    env = os.environ.get(RUNS_ENV_VAR)
    return Path(env) if env else data_root() / "runs"


def describe() -> str:
    src = f"${ENV_VAR}" if os.environ.get(ENV_VAR) else f"fallback (set ${ENV_VAR} to override)"
    return f"data root: {data_root()}  [{src}]"
