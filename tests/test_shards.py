"""Shard build + reader on the real pilot files."""

import h5py
import numpy as np
import pandas as pd
import pytest

from conftest import SPECS, build_pilot_shards
from patchfm.data.preprocess import process_sweep
from patchfm.data.qc import flag_sweeps
from patchfm.data.shards import ShardStore


def test_roundtrip_matches_pipeline_within_float16(pilot_shards, pilot_index, shard_cfg):
    store = ShardStore(pilot_shards)
    sweeps, _ = pilot_index
    flagged = flag_sweeps(sweeps).set_index(["dandiset_id", "series_name"])
    from patchfm import paths
    for i, r in store.sweeps.iterrows():
        row = flagged.loc[(r.dandiset_id, r.series_name)].to_dict()
        row.update(dandiset_id=r.dandiset_id, series_name=r.series_name)
        with h5py.File(paths.dandiset_dir(r.dandiset_id) / r.asset_path, "r") as f:
            ref, _ = process_sweep(f, row, SPECS[r.dandiset_id].unit_fix, {**shard_cfg, "dtype": "float32"})
        got = store.sweep(i)
        offsets = np.array([r.stim_offset, r.resp_offset], np.float32)
        centered = ref  # float32 pipeline output is already x - offset
        err = np.abs(got - (centered + offsets))
        assert np.all(err <= np.abs(centered) * 2.0**-11 + 1e-4), r.sweep_uid
        near = np.abs(centered[:, 1]) < 16
        if r.clamp_mode in ("CC", "I0") and near.any():
            assert err[near, 1].max() < 0.01           # mV near rest


def test_cells_are_contiguous_and_single_shard(pilot_shards):
    store = ShardStore(pilot_shards)
    s = store.sweeps
    for c in store.cells.itertuples():
        g = s.iloc[c.row_start:c.row_end]
        assert (g.cell_idx == c.cell_idx).all() and len(g) == c.n_sweeps
        assert g.shard.nunique() == 1
        assert (g.offset.to_numpy()[1:] == (g.offset + g.length).to_numpy()[:-1]).all()
    assert store.cells.cell_uid.is_unique and len(store.cells) == s.asset_path.nunique()


def test_splits_and_heldout(pilot_shards):
    store = ShardStore(pilot_shards)
    c, s = store.cells, store.sweeps
    assert set(c.split) <= {"train", "val", "test"}
    assert c.groupby("subject_key").split.nunique().max() == 1
    assert not s.loc[s.split != "train", "heldout_sweep"].any()
    assert set(s.split) == set(c.split)


def test_rebuild_is_byte_identical(pilot_shards, pilot_index, shard_cfg, tmp_path):
    build_pilot_shards(tmp_path, pilot_index, shard_cfg, workers=1)
    for f in sorted((pilot_shards / "data").glob("*.npy")):
        assert f.read_bytes() == (tmp_path / "data" / f.name).read_bytes(), f.name
    for t in ("sweeps", "cells", "excluded"):
        pd.testing.assert_frame_equal(pd.read_parquet(pilot_shards / f"{t}.parquet"),
                                      pd.read_parquet(tmp_path / f"{t}.parquet"))


def test_sampling_windows(pilot_shards):
    store = ShardStore(pilot_shards)
    rng = np.random.default_rng(0)
    w, rows = store.sample_windows(rng, 16, 5_000, clamp_modes=["CC"])
    assert w.shape == (16, 5_000, 2) and w.dtype == np.float32
    assert (store.sweeps.clamp_mode.iloc[rows] == "CC").all()
    w, rows = store.sample_windows(rng, 6, 2_000, same_cell_k=4)
    assert w.shape == (6, 4, 2_000, 2)
    cells = store.sweeps.cell_idx.to_numpy()[rows]
    assert (cells == cells[:, :1]).all()                # each group is one cell
    x = store.normalize(w[0, 0], store.sweeps.clamp_mode.iloc[rows[0, 0]])
    assert np.isfinite(x).all()
    for mode, st in store.manifest["norm_stats"].items():   # incl. I0, whose stimulus is all zeros
        assert all(st[ch]["std"] > 0 for ch in ("stimulus", "response")), mode
    i0 = store.rows(clamp_modes=["I0"])
    if i0.size and "I0" in store.manifest["norm_stats"]:
        assert np.isfinite(store.normalize(store.sweep(int(i0[0])), "I0")).all()


def test_manifest(pilot_shards):
    store = ShardStore(pilot_shards)
    m = store.manifest
    assert m["rate_hz"] == 25_000 and m["dtype"] == "float16"
    assert m["units"]["CC"] == {"stimulus": "pA", "response": "mV"}
    assert m["units"]["VC"] == {"stimulus": "mV", "response": "pA"}
    assert m["n_sweeps"] == len(store) and m["hours"] == pytest.approx(store.sweeps.duration_s.sum() / 3600)
    if "train" in set(store.sweeps.split):
        assert "CC" in m["norm_stats"]


def test_clamp_modes_per_dandiset(pilot_index, shard_cfg, tmp_path):
    """A dandiset's clamp_modes narrows the build to those modes; the rest are excluded, not dropped silently."""
    from dataclasses import replace

    from patchfm.data.shards import build_dandiset
    sweeps, files = pilot_index
    did = next((d for d in sorted(set(sweeps.dandiset_id)) if (sweeps[sweeps.dandiset_id == d].clamp_mode == "VC").any()), None)
    if did is None:
        pytest.skip("no pilot file with VC sweeps")
    build_dandiset(replace(SPECS[did], clamp_modes=["CC", "I0"]), sweeps, files, shard_cfg, tmp_path, workers=1, progress=False)
    kept = pd.read_parquet(tmp_path / "parts" / did / "sweeps.parquet")
    excl = pd.read_parquet(tmp_path / "parts" / did / "excluded.parquet")
    assert len(kept) and set(kept.clamp_mode) <= {"CC", "I0"}
    assert (excl.clamp_mode == "VC").sum() > 0
