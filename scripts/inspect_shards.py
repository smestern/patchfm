"""Report on built shards: <shards>/report.md + plots read back from the shard files.

    uv run python scripts/inspect_shards.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from patchfm import paths  # noqa: E402
from patchfm.data.preprocess import load_shard_config  # noqa: E402
from patchfm.data.shards import ShardStore  # noqa: E402


def md(df: pd.DataFrame, **kw) -> str:
    return df.to_markdown(**kw) if not df.empty else "_(none)_"


def plot_windows(store: ShardStore, out: Path, rng, n=4, seconds=1.0) -> list[tuple[str, str]]:
    figs = []
    units = store.manifest["units"]
    s = store.sweeps
    for (did, mode), g in s.groupby(["dandiset_id", "clamp_mode"]):
        pick = g.index.to_numpy()[rng.choice(len(g), size=min(n, len(g)), replace=False)]
        fig, ax = plt.subplots(2, len(pick), figsize=(4 * len(pick), 4.2), squeeze=False,
                               gridspec_kw={"height_ratios": [3, 1]}, sharex="col")
        for j, i in enumerate(pick):
            L = int(min(store._length[i], seconds * store.rate_hz))
            start = int(rng.integers(0, store._length[i] - L + 1))
            x = store.window(i, start, L)
            t = (start + np.arange(L)) / store.rate_hz
            ax[0, j].plot(t, x[:, 1], lw=0.5)
            ax[1, j].plot(t, x[:, 0], lw=0.5, color="C1")
            ax[0, j].set_title(f"{s.series_name[i]} | {s.stim_family[i]}\ncell {s.cell_idx[i]} ({s.split[i]})", fontsize=7)
            ax[0, j].set_ylabel(units[mode]["response"])
            ax[1, j].set_ylabel(units[mode]["stimulus"])
            ax[1, j].set_xlabel("s")
        fig.suptitle(f"{did} {mode}: random {seconds:g} s windows from shards", fontsize=10)
        fig.tight_layout()
        name = f"windows_{did}_{mode}.png"
        fig.savefig(out / name, dpi=100)
        plt.close(fig)
        figs.append((f"{did} {mode}", name))
    return figs


def plot_cells(store: ShardStore, out: Path, rng, k=6) -> list[tuple[str, str]]:
    figs = []
    c = store.cells
    for did, g in c[c.n_sweeps >= 3].groupby("dandiset_id"):
        cell = g.iloc[int(rng.integers(len(g)))]
        rows = list(store.cell_rows(int(cell.cell_idx)))[:k]
        modes = store.sweeps.clamp_mode.iloc[rows]
        rows = [r for r, m in zip(rows, modes) if m == modes.iloc[0]]
        fig, ax = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
        for r in rows:
            x = store.sweep(r)
            t = np.arange(len(x)) / store.rate_hz
            ax[0].plot(t, x[:, 1], lw=0.5)
            ax[1].plot(t, x[:, 0], lw=0.5)
        u = store.manifest["units"][modes.iloc[0]]
        ax[0].set_ylabel(u["response"])
        ax[1].set_ylabel(u["stimulus"])
        ax[1].set_xlabel("s")
        fig.suptitle(f"{did}: {len(rows)} sweeps from one cell (cell_idx {cell.cell_idx}, {cell.split})\n{cell.cell_uid}", fontsize=8)
        fig.tight_layout()
        name = f"cell_{did}.png"
        fig.savefig(out / name, dpi=100)
        plt.close(fig)
        figs.append((f"{did}: one cell", name))
    return figs


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dir", help="shard dir (default: $PATCHFM_SHARDS_ROOT/<version>)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out = Path(args.dir) if args.dir else paths.shards_root() / load_shard_config()["version"]
    store = ShardStore(out)
    m, s, c = store.manifest, store.sweeps, store.cells
    excl = pd.read_parquet(out / "excluded.parquet")
    rng = np.random.default_rng(args.seed)
    n_bytes = sum(f.stat().st_size for f in (out / "data").glob("*.npy"))

    L = [f"# Shards {m['version']}\n",
         f"`{out}`. Built {m['created']} (git {m['git_commit']}). {m['rate_hz']} Hz, {m['dtype']}; "
         f"{m['n_sweeps']} sweeps, {m['n_cells']} cells, {m['hours']:.1f} h, "
         f"{len(list((out / 'data').glob('*.npy')))} shard files, {n_bytes / 1e9:.1f} GB.\n",
         "Channels: " + ", ".join(f"{k}: stimulus {v['stimulus']}, response {v['response']}" for k, v in m["units"].items()) + "\n"]

    hours = s.pivot_table(index=["dandiset_id", "clamp_mode"], columns="split", values="duration_s",
                          aggfunc="sum", fill_value=0) / 3600
    L += ["## Hours by dandiset, clamp mode and split\n", md(hours.round(2)), ""]

    cs = c.groupby(["dandiset_id", "split"]).agg(cells=("cell_idx", "size"), subjects=("subject_idx", "nunique")).unstack(fill_value=0)
    L += ["## Cells and subjects per split\n", md(cs), ""]
    held = s[s.split == "train"].groupby("dandiset_id").heldout_sweep.mean().mul(100).round(1).rename("% train sweeps held out")
    L += [md(held.to_frame()), ""]

    L += ["## Sweeps per cell\n", md(c.groupby("dandiset_id").n_sweeps.describe(percentiles=[.05, .5, .95]).round(1)), ""]
    L += ["## Seconds of recording per cell\n", md(c.groupby("dandiset_id").total_s.describe(percentiles=[.05, .5, .95]).round(1)), ""]

    fam = (s.groupby(["dandiset_id", "clamp_mode", "stim_family"])
            .agg(sweeps=("sweep_uid", "size"), hours=("duration_s", lambda x: x.sum() / 3600))
            .reset_index().sort_values("hours", ascending=False))
    L += ["## Top stimulus families by hours\n", md(fam.groupby("dandiset_id").head(15).round(3), index=False), ""]

    L += ["## Exclusions\n", md(excl.groupby(["dandiset_id", "reason"]).size().rename("sweeps").reset_index(), index=False), ""]
    if len(excl) and (excl.detail.astype(str) != "").any():
        ex = excl[excl.detail.astype(str) != ""].groupby(["reason"]).head(3)
        L += ["Examples:\n", md(ex[["dandiset_id", "asset_path", "series_name", "reason", "detail"]], index=False), ""]

    ns = pd.DataFrame({(mode, ch): v for mode, d in m["norm_stats"].items() for ch, v in d.items()}).T
    L += ["## Normalization stats (train split)\n", md(ns.round(3)), ""]

    L += ["## Random windows read back from the shards\n"]
    for label, name in plot_windows(store, out, rng):
        L += [f"### {label}\n", f"![{label}]({name})\n"]
    L += ["## Sweeps grouped by cell\n"]
    for label, name in plot_cells(store, out, rng):
        L += [f"### {label}\n", f"![{label}]({name})\n"]

    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"wrote {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
