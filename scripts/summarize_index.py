"""Summarize the sweep index into <data root>/reports/phaseA_summary.md (+ example plots).

    uv run python scripts/summarize_index.py
"""

from __future__ import annotations

import argparse
import sys
import textwrap
import time

import h5py
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from patchfm import paths  # noqa: E402
from patchfm.data.download import load_config  # noqa: E402
from patchfm.data.qc import FLAG_DESCRIPTIONS, flag_columns, flag_sweeps  # noqa: E402

DISPLAY = {"volts": (1e3, "mV"), "amperes": (1e12, "pA")}


def md(df: pd.DataFrame, **kw) -> str:
    return df.to_markdown(**kw) if not df.empty else "_(none)_"


def overview(files, s, errors, specs) -> pd.DataFrame:
    expected = {sp.id: sp.expected_assets for sp in specs}
    rows = []
    for did in sorted(set(files["dandiset_id"]) | set(expected)):
        f = files[files.dandiset_id == did]
        g = s[s.dandiset_id == did]
        e = errors[(errors.dandiset_id == did) & errors.series_name.isna()] if len(errors) else errors
        hrs = g.groupby("clamp_mode")["duration_s"].sum() / 3600
        rows.append({
            "dandiset": did,
            "assets (API)": expected.get(did),
            "files indexed": len(f),
            "file errors": len(e),
            "subjects": f.subject_id.nunique(),
            "species": ", ".join(sorted(f.species.dropna().unique())),
            "sweeps": len(g),
            "CC": int((g.clamp_mode == "CC").sum()),
            "VC": int((g.clamp_mode == "VC").sum()),
            "I0": int((g.clamp_mode == "I0").sum()),
            "hours total": round(g.duration_s.sum() / 3600, 2),
            "hours valid": round(g.valid_duration_s.sum() / 3600, 2),
            "hours CC": round(hrs.get("CC", 0.0), 2),
            "hours VC": round(hrs.get("VC", 0.0), 2),
            "samples (M)": round(g.n_samples.sum() / 1e6, 1),
        })
    return pd.DataFrame(rows).set_index("dandiset")


def plot_examples(s: pd.DataFrame, n: int, seed: int) -> list[tuple[str, str]]:
    out = []
    rng = np.random.default_rng(seed)
    for (did, mode), g in s.groupby(["dandiset_id", "clamp_mode"]):
        pick = g.iloc[rng.choice(len(g), size=min(n, len(g)), replace=False)]
        fig, axes = plt.subplots(2, len(pick), figsize=(4.2 * len(pick), 4.6), squeeze=False,
                                 sharex="col", gridspec_kw={"height_ratios": [3, 1]})
        for j, (_, r) in enumerate(pick.iterrows()):
            path = paths.dandiset_dir(did) / r.asset_path
            with h5py.File(path, "r") as f:
                for i, (spath, unit, conv, off) in enumerate([
                    (f"/acquisition/{r.series_name}", r.unit, r.conversion, r.offset),
                    (r.stim_series, r.get("stim_unit"), r.get("stim_conversion"), r.get("stim_offset")),
                ]):
                    ax = axes[i, j]
                    if not isinstance(spath, str) or spath not in f:
                        ax.text(0.5, 0.5, "no stimulus", ha="center", va="center", transform=ax.transAxes)
                        continue
                    y = f[spath]["data"][()].astype(np.float64) * (conv or 1.0) + (off or 0.0)
                    k, lab = DISPLAY.get(unit, (1.0, str(unit)))
                    t = np.arange(y.size) / r.rate_hz
                    ax.plot(t, y * k, lw=0.5, color="C0" if i == 0 else "C1")
                    ax.set_ylabel(f"{lab} (as labelled)")
            flags = [c.removeprefix("flag_") for c in flag_columns(pick) if r[c]]
            title = f"{r.series_name}\n{r.stimulus_description}"
            if flags:
                title += "\n" + textwrap.fill(f"[{', '.join(flags)}]", 60)
            axes[0, j].set_title(title, fontsize=7)
            axes[1, j].set_xlabel("s")
        fig.suptitle(f"{did} {mode}: {len(pick)} random sweeps (seed {seed})", fontsize=10)
        fig.tight_layout()
        name = f"examples_{did}_{mode}.png"
        fig.savefig(paths.reports_dir() / name, dpi=110)
        plt.close(fig)
        out.append((f"{did} {mode}", name))
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default=str(paths.DEFAULT_CONFIG))
    p.add_argument("--n-examples", type=int, default=3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--top-stimuli", type=int, default=30)
    args = p.parse_args()

    print(paths.describe())
    idx = paths.index_dir()
    files = pd.read_parquet(idx / "files.parquet")
    sweeps = pd.read_parquet(idx / "sweeps.parquet")
    errors = pd.read_csv(idx / "errors.csv", dtype={"dandiset_id": str}) if (idx / "errors.csv").exists() else pd.DataFrame()
    specs = load_config(args.config)
    paths.reports_dir().mkdir(parents=True, exist_ok=True)

    s = flag_sweeps(sweeps)
    L = [f"# Phase A data summary\n",
         f"Generated {time.strftime('%Y-%m-%d %H:%M')} from `{idx}`. "
         f"Versions: " + ", ".join(f"{sp.id}@{sp.version}" for sp in specs) + "\n"]

    L += ["## Overview\n", md(overview(files, s, errors, specs)), ""]

    L += ["## Sampling rates (sweeps)\n",
          md(pd.crosstab(s.rate_hz, s.dandiset_id)), ""]

    dur = s.groupby(["dandiset_id", "clamp_mode"])["duration_s"].describe(percentiles=[.05, .5, .95])
    L += ["## Sweep duration (s)\n", md(dur[["count", "min", "5%", "50%", "95%", "max"]].round(3)), ""]

    unit_cols = ["dandiset_id", "clamp_mode", "unit", "conversion", "stim_unit", "stim_conversion"]
    units = s[unit_cols].astype(str).value_counts().rename("sweeps").reset_index()
    L += ["## Units and conversion factors as stored\n", md(units, index=False), ""]

    L += ["## Stimuli\n"]
    for did, g in s.groupby("dandiset_id"):
        by = ["stimulus_description"] + (["irt_protocol_type"] if "irt_protocol_type" in g and g.irt_protocol_type.notna().any() else [])
        top = (g.groupby(by + ["clamp_mode"], dropna=False)
                .agg(sweeps=("series_name", "size"), hours=("duration_s", lambda x: x.sum() / 3600))
                .sort_values("sweeps", ascending=False).head(args.top_stimuli).round(3).reset_index())
        n_desc = g.stimulus_description.nunique()
        L += [f"### {did} ({n_desc} distinct descriptions; top {min(args.top_stimuli, len(top))})\n", md(top, index=False), ""]

    fc = flag_columns(s)
    counts = s.groupby("dandiset_id")[fc].sum().T
    pct = (s.groupby("dandiset_id")[fc].mean().T * 100).round(1)
    flags = counts.astype(str) + " (" + pct.astype(str) + "%)"
    flags.insert(0, "meaning", [FLAG_DESCRIPTIONS.get(c, "") for c in flags.index])
    flags.index = [c.removeprefix("flag_") for c in flags.index]
    L += ["## Sanity flags (sweeps)\n",
          "Stats use the units the file claims. `cc_vm_looks_mV` / `cc_stim_looks_pA` mean the numbers are "
          "plausible only after rescaling, i.e. the unit metadata is wrong, not the recording.\n",
          md(flags), ""]

    L += ["## Indexing errors\n"]
    if len(errors):
        e = errors.copy()
        e["last_line"] = e["error"].astype(str).str.strip().str.split("\n").str[-1]
        L += [md(e.groupby(["dandiset_id", "last_line"], dropna=False).size().rename("count").reset_index(), index=False), ""]
    else:
        L += ["_(none)_\n"]

    L += ["## Example sweeps\n", "Y axes show values in the units the file claims, scaled to mV/pA.\n"]
    for label, name in plot_examples(s, args.n_examples, args.seed):
        L += [f"### {label}\n", f"![{label}]({name})\n"]

    out = paths.reports_dir() / "phaseA_summary.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
