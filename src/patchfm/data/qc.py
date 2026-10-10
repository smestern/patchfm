"""Sanity flags on the sweep index (sweeps.parquet). Pure pandas, no file access.

All stats in the index are in the SI units the file *claims* (data*conversion+offset),
so a flag here means the stored metadata disagrees with physiology, not necessarily
that the recording is bad. Phase B decides whether to fix (rescale) or drop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Plausible ranges in SI units.
CC_VM_RANGE = (-0.120, 0.060)  # V, median membrane potential in current clamp
CC_STIM_MAX = 1e-8             # A, |injected current| above 10 nA is implausible
VC_RESP_MAX = 1e-7             # A, |median holding current| above 100 nA is implausible
VC_STIM_MAX = 0.2              # V, |command voltage| above 200 mV is implausible
EXPECTED_UNITS = {"volts", "amperes"}
TRAILING_FRAC = 0.10           # constant tail longer than this fraction -> padded/aborted

FLAG_DESCRIPTIONS = {
    "flag_cc_vm_out_of_range": f"CC median Vm outside {CC_VM_RANGE[0]*1e3:.0f}..{CC_VM_RANGE[1]*1e3:.0f} mV",
    "flag_cc_vm_looks_mV": "CC median Vm in range only if values are mV (labelled V)",
    "flag_cc_stim_too_large": f"CC |stimulus| > {CC_STIM_MAX*1e9:.0f} nA",
    "flag_cc_stim_looks_pA": "CC stimulus plausible only if values are pA (labelled A)",
    "flag_vc_resp_too_large": f"VC |median current| > {VC_RESP_MAX*1e9:.0f} nA",
    "flag_vc_stim_too_large": f"VC |command| > {VC_STIM_MAX*1e3:.0f} mV",
    "flag_unexpected_unit": f"response or stimulus unit not in {sorted(EXPECTED_UNITS)}",
    "flag_all_nan": "response entirely NaN",
    "flag_some_nan": "response partly NaN",
    "flag_constant": "response has zero variance",
    "flag_padded_tail": f"constant tail > {TRAILING_FRAC:.0%} of samples",
    "flag_no_stimulus": "no paired stimulus series",
    "flag_stim_len_mismatch": "stimulus and response sample counts differ",
    "flag_no_rate": "sampling rate missing",
}


def flag_sweeps(s: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of the sweep index with boolean flag_* columns added."""
    s = s.copy()
    cc = s["clamp_mode"].isin(["CC", "I0"])
    vc = s["clamp_mode"] == "VC"
    med = s["resp_median"].astype(float)
    stim_absmax = np.fmax(s.get("stim_min", np.nan).astype(float).abs(),
                          s.get("stim_max", np.nan).astype(float).abs())
    lo, hi = CC_VM_RANGE

    s["flag_cc_vm_out_of_range"] = cc & med.notna() & ~med.between(lo, hi)
    s["flag_cc_vm_looks_mV"] = s["flag_cc_vm_out_of_range"] & med.between(lo * 1e3, hi * 1e3)
    s["flag_cc_stim_too_large"] = cc & (stim_absmax > CC_STIM_MAX)
    s["flag_cc_stim_looks_pA"] = s["flag_cc_stim_too_large"] & (stim_absmax * 1e-12 <= CC_STIM_MAX)
    s["flag_vc_resp_too_large"] = vc & (med.abs() > VC_RESP_MAX)
    s["flag_vc_stim_too_large"] = vc & (stim_absmax > VC_STIM_MAX)
    stim_unit = s["stim_unit"] if "stim_unit" in s else pd.Series(None, index=s.index)
    s["flag_unexpected_unit"] = ~s["unit"].isin(EXPECTED_UNITS) | (
        stim_unit.notna() & ~stim_unit.isin(EXPECTED_UNITS))
    s["flag_all_nan"] = s["resp_frac_nan"] >= 1.0
    s["flag_some_nan"] = (s["resp_frac_nan"] > 0) & ~s["flag_all_nan"]
    s["flag_constant"] = s["resp_std"].fillna(0) == 0
    s["flag_padded_tail"] = s["resp_trailing_const"] > TRAILING_FRAC * s["n_samples"]
    s["flag_no_stimulus"] = s["stim_series"].isna()
    s["flag_stim_len_mismatch"] = s["stim_n_samples"].notna() & (s["stim_n_samples"] != s["n_samples"])
    s["flag_no_rate"] = s["rate_hz"].isna() | (s["rate_hz"] <= 0)
    # Aborted sweeps (e.g. Allen MIES ramps) are zero-filled to the protocol length;
    # count only the recorded part toward usable duration.
    s["valid_n_samples"] = s["n_samples"].where(~s["flag_padded_tail"], s["n_samples"] - s["resp_trailing_const"])
    s["valid_duration_s"] = s["valid_n_samples"] / s["rate_hz"]
    return s


def flag_columns(s: pd.DataFrame) -> list[str]:
    return [c for c in s.columns if c.startswith("flag_")]
