"""Data overview figure for the blog post (Fig A): what the model learns from.

    uv run python blog/figures/make_data_figure.py

Needs PATCHFM_SHARDS_ROOT (e.g. F:/shards). Reads the shard store v1_25k_f16 (after cells with mains hum were dropped)
and counts current-clamp sweeps only (CC and I=0), as training does; the store also keeps some voltage-clamp sweeps of
the first three dandisets, which the model never sees. Labels come from each dandiset's title in configs/dandisets.yaml.
Example sweeps are drawn at random (fixed seed) among training sweeps of each kind in which the cell spikes.
Writes data_overview.png next to this script.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RATE = 25_000
MS = RATE / 1000
SEED = 1

# short labels, from the dandisets' titles (configs/dandisets.yaml)
LABEL = {"000008": "mouse motor cortex", "000020": "mouse visual cortex", "001776": "visual cortical pathways",
         "001893": "mouse locus coeruleus", "001065": "macaque layer 5 ET neurons",
         "001281": "human supragranular pyramidal cells", "001746": "macaque anterior insula",
         "000636": "human interneurons"}
KIND_NAME = {"step": "steps", "pulse": "short pulses", "ramp": "ramps", "noise": "noise", "chirp": "chirps",
             "wave": "other waveforms", "none": "no stimulus"}
SHOW = ["step", "pulse", "ramp", "noise", "chirp"]
WINDOW_MS = {"step": None, "pulse": (60, 120), "ramp": None, "noise": None, "chirp": None}   # pulse: ms before/after
CAP_MS = {"step": 3000, "pulse": 3000, "ramp": None, "noise": 3000, "chirp": 8000}   # None: whole stimulus

BAR, I_COL = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})


def load():
    import pandas as pd
    from patchfm import paths
    from patchfm.data.shards import ShardStore
    from patchfm.data.stimuli import load_stimuli, KINDS
    st = ShardStore(paths.shards_root() / "v1_25k_f16")
    s = st.sweeps.reset_index(drop=True).copy()
    q = load_stimuli(st).reset_index(drop=True)
    s["row"] = np.arange(len(s))
    s["kind"] = q.kind.map(dict(enumerate(KINDS)))
    s["on"], s["off"] = q.on, q.off
    fam = s.stim_family.fillna("").str.lower()
    wave = s.kind == "wave"
    s.loc[wave & (fam.str.contains("nsd") | fam.str.contains("noise")), "kind"] = "noise"
    s.loc[wave & fam.str.contains("chirp"), "kind"] = "chirp"
    s["hours"] = s.length / RATE / 3600
    s = s[s.clamp_mode.isin(["CC", "I0"])]
    return st, s, pd


def main():
    st, s, pd = load()
    by_ds = s.groupby("dandiset_id").agg(hours=("hours", "sum"), cells=("cell_uid", "nunique"),
                                         sweeps=("hours", "size")).sort_values("hours")
    by_kind = s.groupby("kind").hours.sum().sort_values()
    total_h, total_cells, total_sweeps = s.hours.sum(), s.cell_uid.nunique(), len(s)
    print(by_ds.round(1), by_kind.round(1), f"total {total_h:.1f} h, {total_cells} cells, {total_sweeps} sweeps",
          sep="\n")

    fig = plt.figure(figsize=(13, 7.4))
    fig.text(0.015, 0.985, "The data: open patch-clamp recordings on DANDI", fontsize=13, fontweight="bold",
             va="top")
    fig.text(0.015, 0.94, f"{len(by_ds)} datasets, {total_cells:,} cells, {total_sweeps:,} current-clamp sweeps, "
             f"{total_h:.0f} hours. Mouse, macaque and human; cortex and brainstem; several labs and rigs.",
             fontsize=9, color=INK2, va="top")

    # hours by dataset
    a = fig.add_axes([0.25, 0.42, 0.18, 0.44])
    y = np.arange(len(by_ds))
    a.barh(y, by_ds.hours, color=BAR, height=0.62)
    a.set_yticks(y, [f"{LABEL[d]}  {d}" for d in by_ds.index], fontsize=8.5)
    for k, (d, r) in enumerate(by_ds.iterrows()):
        a.text(r.hours + 4, k, f"{r.hours:.0f} h, {int(r.cells):,} cells" if r.hours >= 1 else f"{r.hours:.1f} h, {int(r.cells):,} cells",
               va="center", fontsize=8, color=INK2)
    a.set_xlim(0, by_ds.hours.max() * 1.55)
    a.set_xlabel("hours of recording")
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.xaxis.grid(True, color=GRID, lw=0.6), a.set_axisbelow(True)
    a.set_title("by dataset", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    # hours by stimulus kind
    a = fig.add_axes([0.25, 0.08, 0.18, 0.24])
    y = np.arange(len(by_kind))
    a.barh(y, by_kind.values, color=BAR, height=0.62)
    a.set_yticks(y, [KIND_NAME[k] for k in by_kind.index], fontsize=8.5)
    for k, h in enumerate(by_kind.values):
        a.text(h + 3, k, f"{h:.0f} h", va="center", fontsize=8, color=INK2)
    a.set_xlim(0, by_kind.max() * 1.25)
    a.set_xlabel("hours of recording")
    a.spines[["top", "right"]].set_visible(False)
    a.tick_params(axis="y", length=0)
    a.xaxis.grid(True, color=GRID, lw=0.6), a.set_axisbelow(True)
    a.set_title("by stimulus", loc="left", fontsize=10.5, fontweight="bold", pad=8)

    # one example of each kind
    rng = np.random.default_rng(SEED)
    h = 0.158
    for r, kind in enumerate(SHOW):
        c = s[(s.kind == kind) & (s.split == "train") & (s.response_max > 0)]
        i = int(c.row.iloc[rng.integers(len(c))])
        x = st.sweep(i).astype(np.float64)
        row = c[c.row == i].iloc[0]
        on, off = int(row.on), int(row.off)
        stim, v = x[:, 0], x[:, 1]
        if WINDOW_MS[kind]:
            a0, a1 = on - int(WINDOW_MS[kind][0] * MS), on + int(WINDOW_MS[kind][1] * MS)
        elif kind in ("noise", "chirp"):          # fixed time from onset (a chirp's table offset can come early)
            a0, a1 = on - int(200 * MS), len(v)
        else:
            a0, a1 = on - int(200 * MS), off + int(300 * MS)
        cap = CAP_MS[kind]
        a0, a1 = max(0, a0), min(len(v), a1, max(0, a0) + int(cap * MS) if cap else len(v))
        t = np.arange(a0, a1) / MS
        y0 = 0.725 - r * h
        ai = fig.add_axes([0.64, y0 + 0.097, 0.33, 0.03])
        ai.plot(t, stim[a0:a1], color=I_COL, lw=0.9)
        ai.set_xlim(t[0], t[-1]), ai.axis("off")
        av = fig.add_axes([0.64, y0, 0.33, 0.092], sharex=ai)
        av.plot(t, v[a0:a1], color=INK, lw=0.55)
        av.set_ylim(min(-100, v[a0:a1].min() - 3), max(50, v[a0:a1].max() + 3)), av.axis("off")
        d = st.sweeps.dandiset_id.iloc[i]
        span = t[-1] - t[0]
        bar = 10 if span < 400 else (100 if span < 1500 else (500 if span < 5000 else 1000))
        lab = f"{bar / 1000:g} s" if bar >= 1000 else f"{bar} ms"
        fig.text(0.63, y0 + 0.085, KIND_NAME[kind], ha="right", va="center", fontsize=10, fontweight="bold")
        fig.text(0.63, y0 + 0.055, f"{d}, {LABEL[d]}", ha="right", va="center", fontsize=7.8, color=INK2)
        if cap and a1 - a0 >= cap * MS:
            fig.text(0.63, y0 + 0.033, f"first {cap / 1000:g} s shown", ha="right", va="center", fontsize=7.8,
                     color=INK2)
        lo = av.get_ylim()[0]
        av.plot([t[-1] - bar, t[-1]], [lo, lo], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
        av.text(t[-1] + 0.01 * span, lo, lab, ha="left", va="center", fontsize=8, color=INK2)
    fig.text(0.64, 0.865, "one example of each, recorded (stimulus above, voltage below)", fontsize=10.5,
             fontweight="bold", va="bottom")
    out = HERE / "data_overview.png"
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    print(out)


if __name__ == "__main__":
    main()
