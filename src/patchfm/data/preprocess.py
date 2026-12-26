"""Turn indexed NWB sweeps into model-ready (stimulus, response) pairs at one rate.

Pipeline per sweep (see configs/shards.yaml):
  read -> SI via conversion/offset -> per-dandiset unit fix -> mV/pA -> trim padded tail
  -> align stimulus length -> CC sanity check -> resample to target rate -> float16 with
  per-sweep median offset.

Selection happens on the index (no file access); processing reads one NWB file at a time
so it can run in a process pool. Every dropped sweep gets a reason.
"""

from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import yaml
from scipy.signal import resample_poly

from patchfm import paths
from patchfm.data.nwb_index import AMP_FIELDS

# SI -> display units. Stimulus/response units per clamp mode after conversion.
DISPLAY = {"volts": (1e3, "mV"), "amperes": (1e12, "pA")}
EXPECTED_UNITS = {  # clamp_mode -> (stimulus unit, response unit)
    "CC": ("amperes", "volts"),
    "I0": ("amperes", "volts"),
    "VC": ("volts", "amperes"),
}
CHANNELS = ("stimulus", "response")
FLOAT16_MAX = 6.0e4
ALLEN_SUFFIX = re.compile(r"(\d{6})?_DA_\d+$")


class SweepExcluded(Exception):
    def __init__(self, reason: str, detail: str = ""):
        super().__init__(reason)
        self.reason, self.detail = reason, detail


def load_shard_config(path: Path | str = paths.DEFAULT_SHARDS_CONFIG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def stim_family(desc, protocol_type=None, session_description=None) -> str:
    """Protocol family: Allen codes lose their date/_DA_0 suffix (C1LSCOARSE150216_DA_0 -> C1LSCOARSE)."""
    for v in (desc, protocol_type, session_description):
        if isinstance(v, str) and v.strip() and v.strip().upper() not in {"NA", "PLACEHOLDER"}:
            return ALLEN_SUFFIX.sub("", v.strip())
    return "unknown"


# ---------------------------------------------------------------- selection (index only)

def select_sweeps(flagged: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split qc-flagged index rows into (kept, excluded-with-reason). First matching rule wins."""
    sel = cfg["selection"]
    rules = [
        ("clamp_mode_excluded", ~flagged["clamp_mode"].isin(sel["include_clamp_modes"])),
        ("excluded_stimulus", flagged["stimulus_description"].fillna("").str.contains(sel["exclude_stimulus_regex"], regex=True)),
        ("no_rate", flagged["flag_no_rate"]),
        ("all_nan", flagged["flag_all_nan"]),
        ("constant", flagged["flag_constant"]),
        ("no_stimulus", flagged["flag_no_stimulus"] & (flagged["clamp_mode"] != "I0")),
        ("vc_command_out_of_range", (flagged["clamp_mode"] == "VC") & (
            np.fmax(flagged["stim_min"].abs(), flagged["stim_max"].abs()) * 1e3 > sel["vc_max_abs_command_mV"])),
        ("too_short", flagged["valid_duration_s"] < sel["min_duration_s"]),
    ]
    reason = pd.Series(None, index=flagged.index, dtype=object)
    for name, mask in rules:
        reason = reason.where(reason.notna() | ~mask.fillna(False).astype(bool), name)
    excluded = flagged.loc[reason.notna(), ["dandiset_id", "asset_path", "series_name", "clamp_mode", "stimulus_description"]].copy()
    excluded["reason"] = reason[reason.notna()]
    excluded["detail"] = ""
    return flagged[reason.isna()].copy(), excluded


# ---------------------------------------------------------------- signal helpers

def block_mean(x: np.ndarray, factor: int) -> np.ndarray:
    """Decimate by averaging non-overlapping blocks (no ringing on step stimuli).

    Output length matches resample_poly(x, 1, factor): ceil(len / factor); the last
    partial block is edge-padded.
    """
    if factor == 1:
        return x
    n_out = -(-x.size // factor)
    pad = n_out * factor - x.size
    if pad:
        x = np.concatenate([x, np.full(pad, x[-1], dtype=x.dtype)])
    return x.reshape(n_out, factor).mean(axis=1)


def resample_pair(stim: np.ndarray, resp: np.ndarray, rate_in: float, rate_out: float):
    """Response: anti-aliased polyphase FIR. Stimulus: block mean for integer decimation."""
    ratio = Fraction(rate_out / rate_in).limit_denominator(1000)
    up, down = ratio.numerator, ratio.denominator
    if up == down:
        return stim, resp
    # padtype="line" avoids edge transients from zero-padding a signal sitting at -70 mV.
    resp_out = resample_poly(resp, up, down, padtype="line")
    if up == 1:
        stim_out = block_mean(stim, down)
    else:
        stim_out = resample_poly(stim, up, down, padtype="line")
    n = min(stim_out.size, resp_out.size)
    return stim_out[:n], resp_out[:n]


def cc_baseline(stim_pA: np.ndarray, resp_mV: np.ndarray, zero_tol_pA: float = 0.5) -> float:
    """Median Vm while no current is injected; whole-sweep median if never at zero."""
    if resp_mV.size == 0:
        return float("nan")
    quiet = np.abs(stim_pA) < zero_tol_pA
    return float(np.median(resp_mV[quiet] if quiet.any() else resp_mV))


def _read(f: h5py.File, path: str, n: int, conversion, offset) -> np.ndarray:
    conv = 1.0 if conversion is None or pd.isna(conversion) else float(conversion)
    off = 0.0 if offset is None or pd.isna(offset) else float(offset)
    return f[path]["data"][:n].astype(np.float64) * conv + off


# ---------------------------------------------------------------- per sweep

def line_noise(resp_mV: np.ndarray, rate_hz: float) -> tuple[float, float]:
    """Mains hum over the middle 70% of a sweep: (amplitude in mV at 50 or 60 Hz, whichever is larger; that amplitude
    over the median amplitude at 30-400 Hz). NaNs for sweeps shorter than 0.3 s. Slow changes (step responses) are
    removed first with a 40 ms moving mean; the amplitudes are measured at exactly 50 and 60 Hz and corrected for what
    that removes (none at 50 Hz, 13% at 60 Hz). Spikes at a steady 50 or 60 Hz read as hum too: judge cells by their
    sweeps without spikes (hum_cells)."""
    n = len(resp_mV)
    x = np.asarray(resp_mV[int(0.15 * n):int(0.85 * n)], dtype=np.float64)
    w = int(rate_hz / 25)
    if len(x) < 0.2 * rate_hz or not np.isfinite(x).all():
        return float("nan"), float("nan")
    x = x - np.median(x)
    x = (x - np.convolve(x, np.ones(w) / w, "same"))[w // 2:-(w // 2)]
    t = np.arange(len(x)) / rate_hz

    def at(f0: float) -> float:
        kept = 1 - np.sinc(f0 * w / rate_hz)       # what x minus a w-sample moving mean keeps of f0
        return 2 * abs(np.mean(x * np.exp(-2j * np.pi * f0 * t))) / kept

    f = np.fft.rfftfreq(len(x), 1 / rate_hz)
    background = np.median(np.abs(np.fft.rfft(x))[(f > 30) & (f < 400)]) * 2 / len(x)
    peak = max(at(50.0), at(60.0))
    return float(peak), float(peak / background)


def hum_cells(sweeps: pd.DataFrame, sel: dict) -> pd.Index:
    """cell_uids to drop for mains hum: at least half (line_noise_cell_frac) of a cell's CC/I0 sweeps without spikes
    (response_max below -20 mV), and at least 2 of them, have hum: line_ratio above line_noise_ratio and line_amp_mV
    at least line_noise_min_mV. Its spiking sweeps hide the hum but carry it too, hence whole cells. Empty when the
    config sets no line_noise_ratio or the table has no line_* columns."""
    if "line_noise_ratio" not in sel or "line_ratio" not in sweeps:
        return pd.Index([], name="cell_uid")
    s = sweeps[sweeps.clamp_mode.isin(["CC", "I0"]) & (sweeps.response_max < -20) & sweeps.line_ratio.notna()]
    hum = (s.line_ratio > sel["line_noise_ratio"]) & (s.line_amp_mV >= sel["line_noise_min_mV"])
    g = hum.groupby(s.cell_uid).agg(["sum", "mean"])
    return g.index[(g["sum"] >= 2) & (g["mean"] >= sel["line_noise_cell_frac"])]


def process_sweep(f: h5py.File, row: dict, unit_fix: dict | None, cfg: dict) -> tuple[np.ndarray, dict]:
    """One indexed sweep -> (float16 [L, 2] stored values, metadata). Raises SweepExcluded."""
    mode = row["clamp_mode"]
    stim_unit_exp, resp_unit_exp = EXPECTED_UNITS[mode]
    if row["unit"] != resp_unit_exp:
        raise SweepExcluded("unit_mismatch", f"response unit {row['unit']!r} for {mode}")
    has_stim = isinstance(row.get("stim_series"), str) and mode != "I0"
    if has_stim and row.get("stim_unit") != stim_unit_exp:
        raise SweepExcluded("unit_mismatch", f"stimulus unit {row.get('stim_unit')!r} for {mode}")

    n_valid = int(row["valid_n_samples"])
    fix_r = fix_s = 1.0
    if unit_fix:
        fix_r = float(unit_fix.get("response_scale", 1.0))
        fix_s = float(unit_fix.get("stimulus_scale", 1.0))

    resp = _read(f, f"/acquisition/{row['series_name']}", n_valid, row["conversion"], row["offset"])
    resp *= fix_r * DISPLAY[resp_unit_exp][0]

    # NaNs: trim a NaN tail, exclude anything else.
    finite = np.isfinite(resp)
    if not finite.all():
        last = int(np.flatnonzero(finite)[-1]) + 1 if finite.any() else 0
        resp = resp[:last]
        if not np.isfinite(resp).all():
            raise SweepExcluded("internal_nan")
    n = resp.size

    stim_padded = 0
    if has_stim:
        stim = _read(f, row["stim_series"], n, row.get("stim_conversion"), row.get("stim_offset"))
        stim *= fix_s * DISPLAY[stim_unit_exp][0]
        if not np.isfinite(stim).all():
            raise SweepExcluded("stim_nan")
        if stim.size < n:  # e.g. 000008: stimulus 0.9 s, response 1.0 s
            stim_padded = n - stim.size
            fill = stim[-1] if stim.size else 0.0
            stim = np.concatenate([stim, np.full(stim_padded, fill)])
    else:
        stim = np.zeros(n)  # I0: no injected current

    if mode in ("CC", "I0"):
        sel = cfg["selection"]
        peak = float(np.abs(resp).max()) if n else np.nan
        if peak > sel["cc_max_abs_mV"]:
            raise SweepExcluded("cc_saturated", f"max |Vm| {peak:.0f} mV")
        base = cc_baseline(stim, resp)
        lo, hi = sel["cc_baseline_range_mV"]
        if not lo <= base <= hi:
            raise SweepExcluded("vm_out_of_range_after_fix", f"baseline {base:.1f} mV")
    elif mode == "VC":
        sel = cfg["selection"]
        peak = float(np.abs(resp).max()) if n else np.nan
        if peak >= sel["vc_max_abs_pA"]:
            raise SweepExcluded("vc_saturated", f"max |I| {peak:.0f} pA")
        hold = float(np.median(resp)) if n else np.nan
        if abs(hold) > sel["vc_max_abs_holding_pA"]:
            raise SweepExcluded("vc_leaky", f"median current {hold:.0f} pA")

    rate_in = float(row["rate_hz"])
    rate_out = float(cfg["rate_hz"])
    stim, resp = resample_pair(stim, resp, rate_in, rate_out)
    length = resp.size
    if length / rate_out < cfg["selection"]["min_duration_s"]:
        raise SweepExcluded("too_short", f"{length / rate_out:.3f} s after trimming")

    x = np.stack([stim, resp], axis=1).astype(np.float32)
    offsets = np.median(x, axis=0).astype(np.float32)
    centered = x - offsets
    if np.abs(centered).max() > FLOAT16_MAX:
        raise SweepExcluded("float16_overflow", f"max |x - offset| {np.abs(centered).max():.3g}")
    stored = centered.astype(cfg.get("dtype", "float16"))

    meta = {
        "length": length,
        "stim_offset": float(offsets[0]),
        "resp_offset": float(offsets[1]),
        "orig_rate_hz": rate_in,
        "orig_n_samples": int(row["n_samples"]),
        "trimmed_tail": int(row["n_samples"]) - n,
        "stim_padded": stim_padded,
        "unit_fix_applied": bool(unit_fix),
        "duration_s": length / rate_out,
    }
    for i, ch in enumerate(CHANNELS):
        c = x[:, i].astype(np.float64)
        meta.update({f"{ch}_mean": c.mean(), f"{ch}_std": c.std(),
                     f"{ch}_min": c.min(), f"{ch}_max": c.max()})
    if mode in ("CC", "I0"):   # mains hum; the shard build drops cells by it (hum_cells)
        meta["line_amp_mV"], meta["line_ratio"] = line_noise(stored[:, 1].astype(np.float64), rate_out)
    return stored, meta


# ---------------------------------------------------------------- per file (process pool task)

KEEP_COLUMNS = ("dandiset_id", "asset_path", "series_name", "sweep_number", "electrode", "clamp_mode",
                "stimulus_description", "stim_series")


def process_file(task: dict) -> dict:
    """Process all selected sweeps of one NWB file. Never raises; failures become exclusions.

    task: {path, rows (index rows, sorted), unit_fix, cfg, session_description}
    returns: {sweeps: [(meta, array)], excluded: [dict]}
    """
    out, excluded = [], []
    rows = task["rows"]
    try:
        with h5py.File(task["path"], "r") as f:
            for row in rows:
                base = {k: row.get(k) for k in KEEP_COLUMNS}
                try:
                    arr, meta = process_sweep(f, row, task["unit_fix"], task["cfg"])
                except SweepExcluded as e:
                    excluded.append({**_excl_base(row), "reason": e.reason, "detail": e.detail})
                    continue
                except Exception as e:  # noqa: BLE001 - keep going, record why
                    excluded.append({**_excl_base(row), "reason": "processing_error", "detail": repr(e)})
                    continue
                meta.update(base)
                meta["stim_family"] = stim_family(row.get("stimulus_description"), row.get("irt_protocol_type"),
                                                  task.get("session_description"))
                for k, v in row.items():
                    if k in AMP_FIELDS or k.startswith("irt_"):
                        meta[k] = v
                out.append((meta, arr))
    except Exception as e:  # noqa: BLE001 - unreadable file
        excluded += [{**_excl_base(r), "reason": "file_error", "detail": repr(e)} for r in rows]
        out = []
    return {"sweeps": out, "excluded": excluded}


def _excl_base(row: dict) -> dict:
    return {k: row.get(k) for k in ("dandiset_id", "asset_path", "series_name", "clamp_mode", "stimulus_description")}
