"""Shared fixtures built from the real pilot NWB files (scripts/download.py --pilot)."""

import pandas as pd
import pytest

from patchfm import paths
from patchfm.data.download import load_config
from patchfm.data.nwb_index import index_file
from patchfm.data.preprocess import load_shard_config
from patchfm.data.shards import build_dandiset, merge

SPECS = {s.id: s for s in load_config()}


def pilot_path(did: str):
    return paths.dandiset_dir(did) / SPECS[did].pilot_path


def require_pilot(did: str):
    if not pilot_path(did).exists():
        pytest.skip(f"pilot file not downloaded: {pilot_path(did)}")


@pytest.fixture(scope="session")
def pilot_index():
    """(sweeps, files) index DataFrames for whichever pilot files are on disk."""
    files, sweeps = [], []
    for did, spec in SPECS.items():
        p = pilot_path(did)
        if not p.exists():
            continue
        frow, rows, errors = index_file(p, did, spec.pilot_path)
        assert errors == []
        files.append(frow)
        sweeps += rows
    if not files:
        pytest.skip("no pilot files downloaded")
    return pd.DataFrame(sweeps), pd.DataFrame(files)


@pytest.fixture(scope="session")
def shard_cfg():
    return load_shard_config()


def build_pilot_shards(out, pilot_index, cfg, workers=2):
    sweeps, files = pilot_index
    for did in sorted(set(files.dandiset_id)):
        build_dandiset(SPECS[did], sweeps, files, cfg, out, workers=workers, progress=False)
    return merge(out, cfg, SPECS.values())


@pytest.fixture(scope="session")
def pilot_shards(pilot_index, shard_cfg, tmp_path_factory):
    out = tmp_path_factory.mktemp("shards")
    build_pilot_shards(out, pilot_index, shard_cfg)
    return out
