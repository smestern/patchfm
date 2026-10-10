"""Index icephys NWB files with raw h5py (no pynwb), one row per file and per sweep.

h5py rather than pynwb so that files written by different converters and NWB schema
versions (2.2.5 Tolias/Allen MIES exports, 2.8 newer conversions) all open the same way.
Series are classified by their ``neurodata_type`` attribute.

Stats are computed in physical SI units (``data * conversion + offset``), so unit or
scale errors (e.g. mV stored as "volts") show up as implausible values.
"""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

import h5py
import numpy as np

RESPONSE_TYPES = {
    "CurrentClampSeries": "CC",
    "VoltageClampSeries": "VC",
    "IZeroClampSeries": "I0",
    "PatchClampSeries": "other",
}
STIMULUS_TYPES = {"CurrentClampStimulusSeries", "VoltageClampStimulusSeries", "PatchClampStimulusSeries"}

# Optional scalar amplifier settings on PatchClampSeries subtypes.
AMP_FIELDS = (
    "gain", "bias_current", "bridge_balance", "capacitance_compensation",
    "capacitance_fast", "capacitance_slow", "resistance_comp_bandwidth",
    "resistance_comp_correction", "resistance_comp_prediction",
    "whole_cell_capacitance_comp", "whole_cell_series_resistance_comp",
)

CHUNK = 4_000_000          # samples per read when computing stats
MEDIAN_SAMPLES = 1_000_000  # strided subsample size for median on very long series


# ---------------------------------------------------------------- small helpers

def _py(x: Any) -> Any:
    """Decode bytes, unwrap 1-element arrays, and convert numpy scalars to Python."""
    if isinstance(x, np.ndarray):
        if x.size == 1:
            x = x.reshape(-1)[0]
        else:
            return [_py(v) for v in x.tolist()]
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="replace")
    if isinstance(x, np.generic):
        return x.item()
    return x


def _attr(obj, name: str, default=None):
    return _py(obj.attrs[name]) if name in obj.attrs else default


def _ds(group, name: str, default=None):
    item = group.get(name)
    if isinstance(item, h5py.Dataset):
        return _py(item[()])
    return default


def _float(x) -> float | None:
    try:
        return None if x is None else float(x)
    except (TypeError, ValueError):
        return None


def _link_name(group, name: str) -> str | None:
    """Name of the object a (soft) link points to, e.g. the series' electrode."""
    link = group.get(name, getlink=True)
    if isinstance(link, h5py.SoftLink):
        return link.path.rstrip("/").split("/")[-1]
    if name in group:
        return group[name].name.rstrip("/").split("/")[-1]
    return None


# ---------------------------------------------------------------- signal stats

def series_stats(ds: h5py.Dataset, conversion: float, offset: float, prefix: str) -> dict:
    """Streaming min/max/mean/std/median/frac_nan + trailing-constant length."""
    n = int(ds.shape[0]) if ds.shape else 0
    out = {f"{prefix}{k}": None for k in ("min", "max", "mean", "std", "median", "frac_nan", "trailing_const")}
    if n == 0:
        return out
    cnt, mean, m2 = 0, 0.0, 0.0
    vmin, vmax, nan = np.inf, -np.inf, 0
    step = max(1, n // MEDIAN_SAMPLES)
    sub = []
    for start in range(0, n, CHUNK):
        x = ds[start:min(n, start + CHUNK)].astype(np.float64) * conversion + offset
        finite = x[np.isfinite(x)]
        nan += x.size - finite.size
        if finite.size:
            vmin, vmax = min(vmin, finite.min()), max(vmax, finite.max())
            c_mean, c_m2 = finite.mean(), ((finite - finite.mean()) ** 2).sum()
            tot = cnt + finite.size
            delta = c_mean - mean
            mean += delta * finite.size / tot
            m2 += c_m2 + delta**2 * cnt * finite.size / tot
            cnt = tot
        # strided subsample aligned to the global index
        sub.append(x[(-start) % step::step])
    last = x  # final chunk
    tail = last[::-1]
    if np.isnan(tail[0]):
        trailing = int(np.argmax(~np.isnan(tail))) if (~np.isnan(tail)).any() else tail.size
    else:
        diff = tail != tail[0]
        trailing = int(np.argmax(diff)) if diff.any() else tail.size
    s = np.concatenate(sub)
    s = s[np.isfinite(s)]
    out.update({
        f"{prefix}min": float(vmin) if cnt else None,
        f"{prefix}max": float(vmax) if cnt else None,
        f"{prefix}mean": float(mean) if cnt else None,
        f"{prefix}std": float(np.sqrt(m2 / cnt)) if cnt else None,
        f"{prefix}median": float(np.median(s)) if s.size else None,
        f"{prefix}frac_nan": nan / n,
        f"{prefix}trailing_const": trailing,
    })
    return out


# ---------------------------------------------------------------- series layout

def series_layout(g: h5py.Group, prefix: str = "") -> dict:
    data = g["data"]
    n = int(data.shape[0]) if data.shape else 0
    rate = starting_time = None
    if "starting_time" in g:
        st = g["starting_time"]
        starting_time = _float(_py(st[()]))
        rate = _float(_attr(st, "rate"))
    elif "timestamps" in g:
        ts = g["timestamps"]
        head = ts[: min(ts.shape[0], 10_000)]
        if head.size > 1:
            dt = float(np.median(np.diff(head)))
            rate = 1.0 / dt if dt > 0 else None
        starting_time = float(head[0]) if head.size else None
    if starting_time is not None and not np.isfinite(starting_time):
        starting_time = None
    return {
        f"{prefix}n_samples": n,
        f"{prefix}rate_hz": rate,
        f"{prefix}duration_s": n / rate if rate else None,
        f"{prefix}starting_time": starting_time,
        f"{prefix}dtype": str(data.dtype),
        f"{prefix}unit": _attr(data, "unit"),
        f"{prefix}conversion": _float(_attr(data, "conversion", 1.0)),
        f"{prefix}offset": _float(_attr(data, "offset", 0.0)),
        f"{prefix}resolution": _float(_attr(data, "resolution")),
    }


def _ntype(obj) -> str | None:
    return _attr(obj, "neurodata_type")


# ---------------------------------------------------------------- pairing

def _icephys_table(f: h5py.File) -> dict[str, dict]:
    """response series path -> {stim_path, irt_* columns} from IntracellularRecordingsTable."""
    t = f.get("general/intracellular_ephys/intracellular_recordings")
    if not isinstance(t, h5py.Group) or "responses" not in t:
        return {}
    resp = t["responses/response"][()]
    n = len(resp)
    stim = t["stimuli/stimulus"][()] if "stimuli/stimulus" in t else None

    def columns(group, prefix):
        cols = {}
        for k, v in group.items():
            if (not isinstance(v, h5py.Dataset) or k == "id" or k.endswith("_index")
                    or v.shape != (n,) or v.dtype.names is not None or k + "_index" in group):
                continue
            if v.dtype.kind == "O" and n and isinstance(v[0], h5py.Reference):
                continue
            cols[f"{prefix}{k}"] = [_py(x) for x in v[()]]
        return cols

    cols = columns(t, "irt_")
    if "stimuli" in t:
        cols.update(columns(t["stimuli"], "irt_stim_"))
    out = {}
    for i, row in enumerate(resp):
        ref = row["timeseries"]
        if not ref:
            continue
        info = {k: v[i] for k, v in cols.items()}
        if stim is not None and stim[i]["timeseries"]:
            info["stim_path"] = f[stim[i]["timeseries"]].name
        out[f[ref].name] = info
    return out


def _stim_by_sweep(f: h5py.File) -> dict[tuple, str]:
    """(sweep_number, electrode) -> stimulus series path, from /stimulus/presentation."""
    pres = f.get("stimulus/presentation")
    out: dict[tuple, str] = {}
    if not isinstance(pres, h5py.Group):
        return out
    for name, g in pres.items():
        if not isinstance(g, h5py.Group) or _ntype(g) not in STIMULUS_TYPES:
            continue
        sn = _attr(g, "sweep_number")
        if sn is not None:
            out[(int(sn), _link_name(g, "electrode"))] = g.name
    return out


# ---------------------------------------------------------------- per file

def _subject(f: h5py.File) -> dict:
    s = f.get("general/subject")
    fields = ("subject_id", "species", "sex", "age", "genotype", "strain")
    if not isinstance(s, h5py.Group):
        return {k: None for k in fields}
    return {k: _ds(s, k) for k in fields}


def index_file(nwb_path: str | Path, dandiset_id: str, asset_path: str, *, stats: bool = True):
    """Returns (file_row, sweep_rows, errors). Never raises: errors are returned as rows."""
    nwb_path = Path(nwb_path)
    errors: list[dict] = []
    sweeps: list[dict] = []
    base = {"dandiset_id": dandiset_id, "asset_path": asset_path}
    try:
        with h5py.File(nwb_path, "r") as f:
            acq = f.get("acquisition")
            acq_items = list(acq.items()) if isinstance(acq, h5py.Group) else []
            pres = f.get("stimulus/presentation")
            n_stim = len(pres) if isinstance(pres, h5py.Group) else 0
            ie = f.get("general/intracellular_ephys")
            irt = _icephys_table(f)
            by_sweep = _stim_by_sweep(f)

            for name, g in acq_items:
                ntype = _ntype(g) if isinstance(g, h5py.Group) else None
                if ntype not in RESPONSE_TYPES:
                    continue
                try:
                    sweeps.append(_index_series(f, g, name, ntype, irt, by_sweep, base, stats))
                except Exception:
                    errors.append({**base, "series_name": name, "error": traceback.format_exc()})

            file_row = {
                **base,
                "file_size": nwb_path.stat().st_size,
                "nwb_version": _attr(f, "nwb_version"),
                "identifier": _ds(f, "identifier"),
                "session_description": _ds(f, "session_description"),
                "session_start_time": _ds(f, "session_start_time"),
                "session_id": _ds(f["general"], "session_id") if "general" in f else None,
                "institution": _ds(f["general"], "institution") if "general" in f else None,
                **_subject(f),
                "n_acq_series": len(acq_items),
                "n_stim_series": n_stim,
                "n_sweeps_indexed": len(sweeps),
                "has_sweep_table": isinstance(ie, h5py.Group) and "sweep_table" in ie,
                "has_icephys_tables": bool(irt),
            }
            for k in ("species", "sex", "session_start_time"):
                if isinstance(file_row[k], list):  # some writers store 1-elem arrays of str
                    file_row[k] = ";".join(map(str, file_row[k]))
    except Exception:
        errors.append({**base, "series_name": None, "error": traceback.format_exc()})
        return None, [], errors
    return file_row, sweeps, errors


def _index_series(f, g, name, ntype, irt, by_sweep, base, stats) -> dict:
    sweep_number = _attr(g, "sweep_number")
    electrode = _link_name(g, "electrode")
    row = {
        **base,
        "series_name": name,
        "neurodata_type": ntype,
        "clamp_mode": RESPONSE_TYPES[ntype],
        "sweep_number": int(sweep_number) if sweep_number is not None else None,
        "electrode": electrode,
        "stimulus_description": _attr(g, "stimulus_description"),
        **series_layout(g),
    }
    for k in AMP_FIELDS:
        if k in g:
            row[k] = _float(_ds(g, k))

    # Pair with the stimulus: icephys table first, then sweep_number (+ electrode).
    info = irt.get(g.name, {})
    stim_path = info.pop("stim_path", None) if info else None
    row.update(info)
    if stim_path is None and sweep_number is not None:
        stim_path = by_sweep.get((int(sweep_number), electrode))
        if stim_path is None:  # electrode names may not match; accept a unique sweep match
            cands = [p for (sn, _), p in by_sweep.items() if sn == int(sweep_number)]
            stim_path = cands[0] if len(cands) == 1 else None
    row["stim_series"] = stim_path

    if stats:
        conv, off = row["conversion"] or 1.0, row["offset"] or 0.0
        row.update(series_stats(g["data"], conv, off, "resp_"))
    if stim_path is not None and stim_path in f:
        sg = f[stim_path]
        row["stim_neurodata_type"] = _ntype(sg)
        row.update({k: v for k, v in series_layout(sg, "stim_").items()
                    if k in ("stim_n_samples", "stim_rate_hz", "stim_unit", "stim_conversion", "stim_offset")})
        if stats:
            conv, off = row["stim_conversion"] or 1.0, row["stim_offset"] or 0.0
            st = series_stats(sg["data"], conv, off, "stim_")
            row.update({k: v for k, v in st.items() if not k.endswith(("median", "trailing_const"))})
    return row
