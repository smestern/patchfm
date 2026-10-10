"""Indexer tests against the real pilot NWB files (pinned versions, so contents are fixed).

Run `uv run python scripts/download.py --pilot` first (~30 MB); tests skip otherwise.
"""

import h5py
import numpy as np
import pandas as pd
import pytest

from patchfm import paths
from patchfm.data import nwb_index
from patchfm.data.download import load_config
from patchfm.data.nwb_index import index_file, series_stats
from patchfm.data.qc import flag_sweeps

PILOTS = {s.id: s.pilot_path for s in load_config() if s.pilot_path and not s.pilot_path.endswith("/")}


def _pilot_path(did):
    path = paths.dandiset_dir(did) / PILOTS[did]
    if not path.exists():
        pytest.skip(f"pilot file not downloaded: {path}")
    return path


def _index(did):
    frow, sweeps, errors = index_file(_pilot_path(did), did, PILOTS[did])
    assert errors == []
    return frow, flag_sweeps(pd.DataFrame(sweeps)).set_index("series_name")


@pytest.mark.parametrize("did", sorted(PILOTS))
def test_pilot_file_indexes_cleanly(did):
    frow, s = _index(did)
    assert frow["n_sweeps_indexed"] == len(s) > 0
    assert s["rate_hz"].gt(0).all()
    assert s["stim_series"].notna().mean() > 0.9
    assert not s["flag_no_rate"].any() and not s["flag_all_nan"].any()


def test_000008_tolias_pairs_by_sweep_number_and_flags_units():
    frow, s = _index("000008")
    assert frow["nwb_version"] == "2.2.5" and frow["has_sweep_table"]
    assert s.clamp_mode.value_counts().to_dict() == {"CC": 79, "I0": 1}
    assert s.loc["CurrentClampSeries000", "stim_series"] == "/stimulus/presentation/CurrentClampStimulusSeries000"
    assert s.loc[s.clamp_mode == "I0", "flag_no_stimulus"].all()
    assert s["starting_time"].isna().all()            # stored as NaN in this dandiset
    cc = s[s.clamp_mode == "CC"]
    # Values are mV / pA while metadata says volts / amperes.
    assert cc["flag_cc_vm_looks_mV"].all() and cc["flag_cc_stim_looks_pA"].all()
    assert (cc["stim_n_samples"] == 22500).all() and (cc["n_samples"] == 25000).all()


def test_000020_allen_mixed_clamp_modes_with_conversion():
    frow, s = _index("000020")
    assert s.clamp_mode.value_counts().to_dict() == {"CC": 42, "VC": 8}
    assert s["stim_series"].notna().all()
    assert s.loc["data_00000_AD0", "stimulus_description"] == "EXTPSMOKET141203_DA_0"
    cc = s[s.clamp_mode == "CC"]
    assert np.allclose(cc["conversion"], 1e-3)        # stored as float32 in MIES files
    assert not cc["flag_cc_vm_out_of_range"].any()    # conversion yields SI volts
    # The 34 s ramp was aborted after ~3 s and zero-filled to protocol length.
    ramp = s.loc["data_00012_AD0"]
    assert ramp["flag_padded_tail"] and ramp["resp_median"] == 0.0
    assert ramp["valid_duration_s"] == pytest.approx(3.06, abs=0.01)
    assert s["flag_padded_tail"].sum() == 1
    assert cc.drop("data_00012_AD0")["resp_median"].between(-0.09, -0.06).all()


def test_001776_uses_icephys_table():
    frow, s = _index("001776")
    assert frow["has_icephys_tables"] and frow["species"] == "Callithrix jacchus"
    assert (s["irt_protocol_type"] == "LP").all()
    assert s.loc["Sweep_0", "stim_series"] == "/stimulus/presentation/Sweep_0"
    assert s["irt_stim_current_amplitude"].notna().all()
    assert not s["flag_cc_vm_out_of_range"].any()


def test_streaming_stats_match_numpy_on_real_sweep(monkeypatch):
    path = _pilot_path("001776")
    monkeypatch.setattr(nwb_index, "CHUNK", 7_777)            # force many uneven chunks
    monkeypatch.setattr(nwb_index, "MEDIAN_SAMPLES", 10**9)   # exact median
    with h5py.File(path, "r") as f:
        ds = f["acquisition/Sweep_0/data"]
        st = series_stats(ds, 1e3, 0.0, "r_")
        y = ds[()].astype(np.float64) * 1e3
    assert st["r_mean"] == pytest.approx(y.mean())
    assert st["r_std"] == pytest.approx(y.std())
    assert st["r_median"] == pytest.approx(np.median(y))
    assert st["r_min"] == pytest.approx(y.min()) and st["r_max"] == pytest.approx(y.max())
    assert st["r_frac_nan"] == 0.0
    tail = y[::-1]
    assert st["r_trailing_const"] == (int(np.argmax(tail != tail[0])) or tail.size)


def test_unreadable_file_returns_error_row(tmp_path):
    bad = tmp_path / "bad.nwb"
    bad.write_bytes(b"not hdf5")   # truncated/corrupt download stand-in
    frow, sweeps, errors = index_file(bad, "000000", "bad.nwb")
    assert frow is None and sweeps == [] and len(errors) == 1
