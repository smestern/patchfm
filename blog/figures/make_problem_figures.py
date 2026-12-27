"""Figures for the blog post's problem sections: why spikes are hard to fit, and why the cell matters.

    uv run python blog/figures/make_problem_figures.py

Needs PATCHFM_SHARDS_ROOT (e.g. F:/shards) for the repeats figure. Writes next to this script:
  problem_repeats.png  (Fig B) one cell given the same step 12 times, and the average of those sweeps
  problem_chunked.png  (Fig C) the same sweeps simulated in 164 ms chunks (v6) and patch by patch (cs_v3e)
  problem_cells.png    (Fig D) the same step recorded in four cells of one dataset, and their spike shapes
Inputs: the shard store v1_25k_f16; the causal test kit's frozen test set and saved simulations in
F:/runs/causal_pilot (big_v6.pkl: v6, the Chronos-based model that drew 4,096 samples per look;
cs_v3e080000_h10_s0_big.pkl: cs_v3e at 80k = cs_v3e/final, history noise 0.1). The first simulation of each is shown.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KIT = Path("F:/runs/causal_pilot")
RATE = 25_000
MS = RATE / 1000

# Fig B: a 001776 cell given +30 pA for 1 s, 12 times (picked from 250 random groups of repeated identical steps as
# the one with the most repeats whose spike count stays within 15% and whose first spikes line up). Only its longest
# run of consecutive sweeps is used (5-15; sweep 23, recorded later, fires 22 spikes against 14-16).
REPEAT_CELL = "001776/sub-M16G/sub-M16G_ses-20220420T132010_icephys.nwb#unknown electrode"
REPEAT_AMP, REPEAT_MS = 30.0, 1000.0
# Fig C: rows of the 72 test sweeps
CHUNKED = [(9, "000008, cell 786, +340 pA"), (46, "000020, cell 4641, +140 pA")]
CHUNK = 4096                                  # samples per v6 look (163.84 ms)
# Fig D: test-set rows of 000008 cells at +340 pA (as arch_support.png)
CELLS = [(9, "786", "fast, narrow spikes"), (21, "606", "regular"), (1, "1142", "strongly adapting"),
         (5, "582", "two spikes only")]

E_COL, I_COL, V6_COL, MEAN_COL, LIGHT = "#257de0", "#f47230", "#8a5cf5", "#191919", "#b3b3b3"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
INK, INK2, GRID, SHADE = "#191919", "#666666", "#d9d9d9", "#f1f1f1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
LW = 0.7


def trace_axis(ax, ylim=None):
    if ylim:
        ax.set_ylim(*ylim)
    ax.axis("off")


def scalebar(ax, ms, mv, y0, x1=None):
    lo, hi = ax.get_xlim()
    x1 = hi + 0.015 * (hi - lo) + ms if x1 is None else x1
    ax.plot([x1 - ms, x1], [y0, y0], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
    ax.plot([x1, x1], [y0, y0 + mv], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
    ax.text(x1 - ms / 2, y0 - 2, f"{ms:g} ms", ha="center", va="top", fontsize=8, color=INK2)
    ax.text(x1 + 0.008 * (hi - lo), y0 + mv / 2, f"{mv:g} mV", ha="left", va="center", fontsize=8, color=INK2)


def title(fig, text, sub, y=0.985):
    fig.text(0.015, y, text, fontsize=13, fontweight="bold", va="top")
    fig.text(0.015, y - 0.05, sub, fontsize=9, color=INK2, va="top")


def save(fig, name):
    out = HERE / name
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(out)


def spikes(v):
    from patchfm.model.metrics import dvdt_spikes
    return dvdt_spikes(np.asarray(v, np.float64), float(RATE))[1]


def stats(v):
    """Spike count, mean |change| in spike height between neighbouring spikes (mV), and the cv of the intervals in
    the second half of the train (as the test kit's rhythm cv)."""
    v = np.asarray(v, np.float64)
    p = spikes(v)
    if len(p) < 4:
        return len(p), np.nan, np.nan
    isi = np.diff(p)[len(p) // 2 - 1:]
    return len(p), np.abs(np.diff(v[p])).mean(), isi.std() / isi.mean()


# ------------------------------------------------------------------ Fig B: repeats

def repeats():
    from patchfm import paths
    from patchfm.data.shards import ShardStore
    from patchfm.data.stimuli import load_stimuli
    st = ShardStore(paths.shards_root() / "v1_25k_f16")
    q = load_stimuli(st)
    s = st.sweeps
    sel = np.flatnonzero((s.cell_uid.to_numpy() == REPEAT_CELL) & (q.kind.to_numpy() == 1)
                         & (q.amp.round(0).to_numpy() == REPEAT_AMP)
                         & (((q.off - q.on) / MS).round(0).to_numpy() == REPEAT_MS)
                         & (s.response_max.to_numpy() > 0))
    sel = sel[np.argsort(s.sweep_number.to_numpy()[sel])]
    num = s.sweep_number.to_numpy()[sel]
    runs = np.split(np.arange(len(sel)), np.flatnonzero(np.diff(num) != 1) + 1)
    sel = sel[max(runs, key=len)]          # the longest run of consecutive sweeps: the cell as it was then
    pre, post = int(100 * MS), int(100 * MS)
    V = []
    for i in sel:
        x = st.sweep(int(i))
        on = int(q.on.iloc[i])
        V.append(x[on - pre:on + int(REPEAT_MS * MS) + post, 1].astype(np.float64))
    n = min(map(len, V))
    V = np.array([v[:n] for v in V])
    mean = V.mean(0)
    t = np.arange(n) / MS - 100
    trains = [(spikes(v) - pre) / MS for v in V]
    counts = [len(p) for p in trains]
    print(f"repeats: {len(V)} sweeps {s.sweep_number.to_numpy()[sel].tolist()}, spikes {counts}")

    fig = plt.figure(figsize=(12.5, 7.6))
    title(fig, "The average of spikes is not a spike",
          f"One cell, given the same {REPEAT_AMP:+.0f} pA step {len(V)} times. The first spikes line up; later ones "
          "drift apart. Their average (bottom) keeps the first spike and loses the rest.")
    # left: four of the sweeps, the raster of all, and the average, on one voltage scale
    show = [0, 1, 2, 3]
    h = 0.115
    for r, k in enumerate(show):
        a = fig.add_axes([0.05, 0.75 - r * h, 0.56, h * 0.95])
        a.plot(t, V[k], color=INK, lw=0.55)
        trace_axis(a, (-72, 28)), a.set_xlim(t[0], t[-1])
        a.text(1.005, 0.5, f"{counts[k]} spikes", transform=a.transAxes, fontsize=8, color=INK2, va="center")
        if r == 0:
            a.text(0, 1.02, f"sweeps 1-4 of {len(V)}", transform=a.transAxes, fontsize=9, fontweight="bold",
                   va="bottom")
    a = fig.add_axes([0.05, 0.75 - 4 * h - 0.10, 0.56, 0.12], sharex=a)
    for k, p in enumerate(trains):
        a.vlines(p, k + 0.1, k + 0.9, color=INK, lw=0.7)
    a.set_ylim(len(V), 0), a.axis("off")
    a.text(0, 1.02, f"spike times, all {len(V)} sweeps", transform=a.transAxes, fontsize=9, fontweight="bold",
           va="bottom")
    am = fig.add_axes([0.05, 0.05, 0.56, h * 0.95], sharex=a)
    am.plot(t, mean, color=MEAN_COL, lw=1.1)
    trace_axis(am, (-72, 28)), am.set_xlim(t[0], t[-1])
    am.text(0, 1.02, f"average of the {len(V)} sweeps", transform=am.transAxes, fontsize=9, fontweight="bold",
            va="bottom")
    scalebar(am, 100, 40, -70)
    # right: an early and a late 60 ms, every sweep overlaid, with the average
    first = np.median([p[0] for p in trains])
    late = 800.0
    for c, (t0, name) in enumerate([(first - 10, "first spike"), (late, f"{late:.0f} ms into the step")]):
        a = fig.add_axes([0.70, 0.52 - c * 0.42, 0.27, 0.32])
        m = (t >= t0) & (t <= t0 + 60)
        for v in V:
            a.plot(t[m], v[m], color=LIGHT, lw=0.7)
        a.plot(t[m], mean[m], color=MEAN_COL, lw=2.0)
        trace_axis(a, (-72, 28)), a.set_xlim(t0, t0 + 60)
        a.text(0, 1.02, name, transform=a.transAxes, fontsize=9.5, fontweight="bold", va="bottom")
        if c == 0:
            a.text(1.0, 1.02, "every sweep (grey), their average (black)", transform=a.transAxes, fontsize=8, color=INK2,
                   ha="right", va="bottom")
        scalebar(a, 10, 40, -70, x1=t0 + 60)
    save(fig, "problem_repeats.png")


# ------------------------------------------------------------------ Fig C: chunked against patch by patch

def chunked():
    A = pd.read_pickle(KIT / "eval" / "big_v6.pkl")
    B = pd.read_pickle(KIT / "eval" / "cs_v3e080000_h10_s0_big.pkl")
    fig = plt.figure(figsize=(12.5, 8.4))
    title(fig, "Drawing in chunks breaks the rhythm",
          "v6 drew 164 ms at a look (chunk edges dotted) and re-decided spike timing and height at every look. "
          "The causal model draws 1.28 ms at a time. Height change: mean change from one spike to the next.")
    for e, (j, name) in enumerate(CHUNKED):
        ra, rb = A["sw"][j], B["sw"][j]
        n = min(len(ra), len(rb))
        assert np.array_equal(ra[:n], rb[:n]), j
        sa = np.asarray(A["sim"][np.flatnonzero(np.asarray(A["J"]) == j)[0]], np.float64)
        sb = np.asarray(B["sim"][np.flatnonzero(np.asarray(B["J"]) == j)[0]], np.float64)
        n = min(n, len(sa), len(sb))
        stim, rec = ra[:n, 0], ra[:n, 1].astype(np.float64)
        on = np.flatnonzero(np.abs(stim - stim[0]) > 0.5 * np.abs(stim - stim[0]).max())   # the step, not a test pulse
        a0, a1 = max(0, on[0] - int(100 * MS)), min(n, on[-1] + int(200 * MS))
        t = np.arange(n) / MS
        top = 0.84 - e * 0.43
        ai = fig.add_axes([0.20, top - 0.04, 0.70, 0.035])
        ai.plot(t[a0:a1], stim[a0:a1], color=I_COL, lw=1.0)
        trace_axis(ai), ai.set_xlim(t[a0], t[a1 - 1])
        ai.text(0, 1.3, name, transform=ai.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
        for r, (v, col, lab) in enumerate([(rec, INK, "recorded"), (sa[:n], V6_COL, "v6, in chunks"),
                                           (sb[:n], E_COL, "causal model")]):
            a = fig.add_axes([0.20, top - 0.155 - r * 0.115, 0.70, 0.105], sharex=ai)
            if r == 1:
                for b in np.arange(0, n, CHUNK):
                    if a0 <= b < a1:
                        a.axvline(b / MS, color=V6_COL, lw=0.7, ls=(0, (1, 2)), alpha=0.8)
            a.plot(t[a0:a1], v[a0:a1], color=col, lw=0.55)
            trace_axis(a, (-95, 60))
            k, jump, cv = stats(v[a0:a1])
            fig.text(0.19, top - 0.155 - r * 0.115 + 0.06, lab, ha="right", va="center", fontsize=9.5,
                     fontweight="bold", color=INK)
            fig.text(0.19, top - 0.155 - r * 0.115 + 0.040,
                     f"{k} spikes\nrhythm cv {cv:.2f}\nheight change {jump:.1f} mV", ha="right", va="top",
                     fontsize=7.8, color=INK2, linespacing=1.3)
            if r == 2:
                scalebar(a, 100, 40, -85)
    save(fig, "problem_chunked.png")


# ------------------------------------------------------------------ Fig D: same step, different cells

def cells():
    Z = pd.read_pickle(KIT / "testsets" / "rollc_main_6x4_after10000.pkl")
    n = int(900 * MS)
    stim = Z["sw"][CELLS[0][0]][:n, 0]
    t = np.arange(n) / MS
    fig = plt.figure(figsize=(12.5, 6.8))
    title(fig, "Same current, different cells",
          "One 340 pA step, recorded in four cells of one dataset. The stimulus alone cannot say what the "
          "voltage will do.")
    a = fig.add_axes([0.20, 0.79, 0.50, 0.05])
    a.plot(t, stim, color=I_COL, lw=1.1)
    trace_axis(a, (-50, 400)), a.set_xlim(0, t[-1])
    a.text(-8, 170, "340 pA", fontsize=8, color=I_COL, ha="right", va="center")
    h = 0.17
    shapes = []
    for r, (j, cell, pattern) in enumerate(CELLS):
        v = Z["sw"][j][:n, 1].astype(np.float64)
        p = spikes(v)
        y = 0.79 - (r + 1) * h
        a = fig.add_axes([0.20, y, 0.50, h * 0.9])
        a.plot(t, v, color=INK, lw=0.6)
        trace_axis(a, (-100, 60)), a.set_xlim(0, t[-1])
        a.text(1.0, 1.0, f"{len(p)} spikes", transform=a.transAxes, ha="right", va="bottom", fontsize=8,
               color=INK2)
        fig.text(0.185, y + h * 0.55, pattern, ha="right", va="center", fontsize=10, fontweight="bold")
        fig.text(0.185, y + h * 0.30, f"cell {cell}", ha="right", va="center", fontsize=8, color=INK2)
        k = p[0]
        shapes.append((pattern, v[k - int(2 * MS):k + int(4 * MS)] - v[k - int(2 * MS)]))
        if r == len(CELLS) - 1:
            scalebar(a, 100, 40, -98, x1=t[-1] + 60)
    # the first spike of each, aligned at its peak
    a = fig.add_axes([0.79, 0.20, 0.18, 0.50])
    ts = np.arange(len(shapes[0][1])) / MS - 2
    ends = []
    for (pattern, s), col in zip(shapes, RAMP):
        a.plot(ts, s, color=col, lw=1.6)
    a.set_xlim(-1.2, 3.0)
    trace_axis(a)
    a.text(0, 1.04, "first spike of each,\naligned at the peak", transform=a.transAxes, fontsize=9.5,
           fontweight="bold", va="bottom")
    for (pattern, s), col in zip(shapes, RAMP):
        k = int(np.argmax(s))
        w = np.flatnonzero(s[k:] < s[k] / 2)
        ends.append((pattern, col, ts[k + w[0]] if len(w) else ts[-1], s[k] / 2))
    top_ = max(sh.max() for _, sh in shapes)
    for q, (pattern, col, x, yy) in enumerate(ends):
        y_ = top_ * (0.9 - 0.13 * q)
        a.plot([3.1, 3.5], [y_, y_], color=col, lw=2.2, clip_on=False)
        a.text(3.6, y_, pattern, color=INK, fontsize=8, va="center")
    lo, hi = a.get_ylim()
    scalebar(a, 1, 20, lo, x1=-0.2)
    save(fig, "problem_cells.png")


def main():
    repeats()
    chunked()
    cells()


if __name__ == "__main__":
    main()
