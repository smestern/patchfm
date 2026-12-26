"""Preprocessing on the real pilot files: unit fixes, trimming, alignment, resampling."""

import math

import h5py
import numpy as np
import pytest

import pandas as pd

from conftest import SPECS, pilot_path, require_pilot
from patchfm import paths
from patchfm.data.nwb_index import index_file
from patchfm.data.preprocess import block_mean, hum_cells, line_noise, process_file, select_sweeps, stim_family
from patchfm.data.qc import flag_sweeps


def _process(did, pilot_index, cfg):
    require_pilot(did)
    sweeps, files = pilot_index
    return _run(did, pilot_path(did), sweeps[sweeps.dandiset_id == did],
                files.loc[files.dandiset_id == did, "session_description"].iloc[0], cfg)


def _process_asset(did, asset, cfg):
    """Index + process one real file from the full download (skips if not on disk)."""
    path = paths.dandiset_dir(did) / asset
    if not path.exists():
        pytest.skip(f"not downloaded: {path}")
    frow, rows, errors = index_file(path, did, asset)
    assert errors == []
    return _run(did, path, pd.DataFrame(rows), frow["session_description"], cfg)


def _run(did, path, index_rows, session_description, cfg):
    flagged = flag_sweeps(index_rows)
    kept, excluded = select_sweeps(flagged, cfg)
    task = {"path": str(path), "rows": kept.sort_values("sweep_number").to_dict("records"),
            "unit_fix": SPECS[did].unit_fix, "cfg": cfg, "session_description": session_description}
    res = process_file(task)
    out = {m["series_name"]: (m, a.astype(np.float32) + np.array([m["stim_offset"], m["resp_offset"]], np.float32))
           for m, a in res["sweeps"]}
    return out, excluded, res["excluded"]


def test_000008_unit_fix_and_stimulus_padding(pilot_index, shard_cfg):
    out, excluded, proc_excl = _process("000008", pilot_index, shard_cfg)
    assert proc_excl == [] and len(excluded) == 0
    cc = {k: v for k, v in out.items() if v[0]["clamp_mode"] == "CC"}
    assert len(cc) == 79
    for meta, x in cc.values():
        # Pre-stimulus baseline (step starts at 0.1 s) is resting Vm in mV after the fix.
        assert np.all(x[:2_000, 0] == 0)
        assert -100 < np.median(x[:2_000, 1]) < -50
        assert meta["length"] == 25_000 and meta["stim_padded"] == 2_500
        assert meta["unit_fix_applied"] and meta["stim_family"] == "Current clamp square"
        assert np.all(x[22_500:, 0] == 0)                 # padded with the last stimulus value
    meta, x = cc["CurrentClampSeries000"]
    assert x[:, 0].min() == pytest.approx(-200, abs=0.1)  # pA
    (i0_meta, i0), = [v for v in out.values() if v[0]["clamp_mode"] == "I0"]
    assert np.all(i0[:, 0] == 0)                          # I0 kept with zero stimulus


def test_000020_excludes_test_pulses_and_trims_aborted_ramp(pilot_index, shard_cfg):
    out, excluded, proc_excl = _process("000020", pilot_index, shard_cfg)
    assert proc_excl == []
    sweeps, _ = pilot_index
    extp = sweeps[(sweeps.dandiset_id == "000020") & sweeps.stimulus_description.str.startswith("EXTP")]
    assert set(excluded.series_name) == set(extp.series_name)
    assert (excluded.reason == "excluded_stimulus").all()
    assert not any(k in out for k in extp.series_name)
    meta, x = out["data_00012_AD0"]
    assert meta["trimmed_tail"] == 1_548_030
    assert meta["length"] == math.ceil((1_701_000 - 1_548_030) / 2)   # 50 kHz -> 25 kHz
    assert meta["stim_family"] == "C1RP25PR1S"
    for m, x in out.values():
        assert m["clamp_mode"] == "CC" and -90 < m["resp_offset"] < -60


def test_001776_resampling_preserves_spike_counts(pilot_index, shard_cfg):
    out, excluded, proc_excl = _process("001776", pilot_index, shard_cfg)
    assert proc_excl == [] and len(out) == 12
    with h5py.File(pilot_path("001776"), "r") as f:
        for name, (meta, x) in out.items():
            raw = f[f"acquisition/{name}/data"][()] * 1e3       # V -> mV at 50 kHz
            up_raw = np.sum((raw[:-1] < 0) & (raw[1:] >= 0))
            up_new = np.sum((x[:-1, 1] < 0) & (x[1:, 1] >= 0))
            assert up_new == up_raw, name
            assert meta["length"] == raw.size // 2 and meta["stim_family"] == "Long Pulse"
    assert sum(np.sum((x[:-1, 1] < 0) & (x[1:, 1] >= 0)) for _, x in out.values()) > 0  # spikes exist


def test_block_mean_matches_resample_poly_length():
    from scipy.signal import resample_poly
    x = np.r_[np.zeros(1001), np.full(1000, 50.0)]
    for factor in (1, 2, 8):
        assert block_mean(x, factor).size == resample_poly(x, 1, factor).size
    assert set(np.unique(block_mean(x, 2))) <= {0.0, 25.0, 50.0}   # no ringing on steps


def test_stim_family_codes():
    assert stim_family("C1LSCOARSE150216_DA_0") == "C1LSCOARSE"
    assert stim_family("X1PS_SubThresh_DA_0") == "X1PS_SubThresh"
    assert stim_family("NA", None, "Current clamp square") == "Current clamp square"
    assert stim_family(None, "LP") == "LP"


# ---- edge cases found in the full index (specific real files; skipped if not downloaded)

def test_000008_saturated_cell_excluded_but_hyperpolarizing_steps_kept(shard_cfg):
    out, _, proc_excl = _process_asset(
        "000008", "sub-mouse-XSGCO/sub-mouse-XSGCO_ses-20190625-sample-13_slice-20190625-slice-8_cell-20190625-sample-13_icephys.nwb", shard_cfg)
    reasons = pd.Series([e["reason"] for e in proc_excl]).value_counts().to_dict()
    assert reasons.get("cc_saturated", 0) >= 41            # amplifier railed at +/-1025 mV
    for m, x in out.values():
        assert np.abs(x[:, 1]).max() <= 250
    # Whole-sweep medians beyond -120 / +60 mV from big current steps are real data.
    for asset, extreme in [
        ("sub-mouse-OVBOH/sub-mouse-OVBOH_ses-20190705-sample-4_slice-20190705-slice-4_cell-20190705-sample-4_icephys.nwb",
         lambda med: med < -120),   # deep hyperpolarizing steps
        ("sub-mouse-GHNSF/sub-mouse-GHNSF_ses-20190828-sample-6_slice-20190828-slice-6_cell-20190828-sample-6_icephys.nwb",
         lambda med: med > 60),     # strong depolarizing steps
    ]:
        out, _, proc_excl = _process_asset("000008", asset, shard_cfg)
        assert proc_excl == []
        hits = [x for m, x in out.values() if extreme(np.median(x[:, 1]))]
        assert hits, asset
        for x in hits:
            assert -100 < np.median(x[:2_000, 1]) < -40     # resting baseline is normal


def test_000020_voltage_clamp_units(shard_cfg):
    out, excluded, proc_excl = _process_asset("000020", "sub-829286767/sub-829286767_ses-832378414_icephys.nwb", shard_cfg)
    assert {e["reason"] for e in proc_excl} <= {"vc_leaky", "vc_saturated"}   # this cell has a few
    vc = [(m, x) for m, x in out.values() if m["clamp_mode"] == "VC"]
    assert len(vc) >= 10 and all(m["stim_family"].startswith("Nuc") for m, _ in vc)
    for m, x in vc:
        assert np.abs(x[:, 0]).max() <= 200                  # command in mV
        assert -100 <= np.median(x[:, 0]) <= 0               # holding potential, mV
        assert abs(m["resp_offset"]) <= 1_000                # holding current, pA (leaky ones excluded)


def test_000020_cc_protocol_run_in_vc_mode_excluded(shard_cfg):
    out, excluded, _ = _process_asset("000020", "sub-790588039/sub-790588039_ses-792728796_icephys.nwb", shard_cfg)
    row = excluded[excluded.series_name == "data_00029_AD0"]
    assert row.reason.tolist() == ["vc_command_out_of_range"] and "data_00029_AD0" not in out

def _trace(rate=25000, sec=1.0, hum_mV=0.0, hz=50.0, seed=0):
    """A subthreshold step response (-70 -> -60 mV, tau 20 ms) with 0.02 mV white noise and optional mains hum."""
    t = np.arange(int(rate * sec)) / rate
    v = -70 + 10 * (1 - np.exp(-np.clip(t - 0.1, 0, None) / 0.02)) * (t > 0.1)
    return v + np.random.default_rng(seed).normal(0, 0.02, t.size) + hum_mV * np.sin(2 * np.pi * hz * t)


def test_line_noise_finds_50_and_60_hz_hum():
    amp, ratio = line_noise(_trace(hum_mV=0.15), 25000)
    assert amp == pytest.approx(0.15, rel=0.15) and ratio > 30
    amp, ratio = line_noise(_trace(hum_mV=0.1, hz=60), 25000)
    assert amp == pytest.approx(0.1, rel=0.15) and ratio > 30
    amp, ratio = line_noise(_trace(), 25000)           # no hum: the step response is not read as hum
    assert ratio < 10
    assert all(math.isnan(x) for x in line_noise(_trace(sec=0.2), 25000))


def test_hum_cells_drops_whole_cells_by_their_sweeps_without_spikes():
    rows = []
    for cell, hum in (("a", [1, 1, 1, 0]), ("b", [1, 0, 0, 0]), ("c", [1, 0])):
        for k, h in enumerate(hum):
            rows.append(dict(cell_uid=cell, clamp_mode="CC", response_max=-50.0, line_ratio=100.0 if h else 3.0,
                             line_amp_mV=0.2))
        rows.append(dict(cell_uid=cell, clamp_mode="CC", response_max=30.0, line_ratio=2.0, line_amp_mV=0.0))  # spikes
    s = pd.DataFrame(rows)
    sel = dict(line_noise_ratio=30, line_noise_min_mV=0.05, line_noise_cell_frac=0.5)
    assert list(hum_cells(s, sel)) == ["a"]            # b: 1 of 4; c: half, but only 1 sweep
    assert len(hum_cells(s, {})) == 0                  # rule off without the config keys
