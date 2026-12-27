"""Voltage-trace figures for the blog post: what the motifs and the balanced network do.

    uv run python blog/figures/make_trace_figures.py

Reads the runs in F:/runs/net (net.npz from scripts/run_network.py, spikes.npz from scripts/run_population.py) and
writes PNGs next to this script. Batch row = replica * n_nodes + node.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
NET = Path("F:/runs/net")
RATE = 25_000

E_COL, I_COL = "#257de0", "#f47230"
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]  # ordinal blue, steps 250/400/550/700
INK, INK2, GRID, SHADE = "#191919", "#666666", "#d9d9d9", "#f1f1f1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
LW = 0.7


def load(name):
    z = np.load(NET / name / "net.npz")
    return {k: z[k] for k in z.files}


def trace_axis(ax, ylim=(-95, 50)):
    ax.set_ylim(*ylim)
    ax.axis("off")


def scalebar(ax, ms, mv, y0=-100):
    """An L-shaped scale bar just right of the traces' end (time along the bottom, voltage up the right side)."""
    lo, hi = ax.get_xlim()
    x1 = hi + 0.015 * (hi - lo) + ms
    ax.plot([x1 - ms, x1], [y0, y0], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
    ax.plot([x1, x1], [y0, y0 + mv], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
    ax.text(x1 - ms / 2, y0 - 4, f"{ms:g} ms", ha="center", va="top", fontsize=8, color=INK2)
    ax.text(x1 + 0.006 * (hi - lo), y0 + mv / 2, f"{mv:g} mV", ha="left", va="center", fontsize=8, color=INK2)


def row_label(ax, text, sub=None, color=INK):
    ax.text(-0.01, 0.5, text, transform=ax.transAxes, ha="right", va="center", fontsize=10, fontweight="bold",
            color=color)
    if sub:
        ax.text(-0.01, 0.18, sub, transform=ax.transAxes, ha="right", va="center", fontsize=8, color=INK2)


def count(ax, n, x=1.005):
    ax.text(x, 0.5, f"{n} spikes", transform=ax.transAxes, ha="left", va="center", fontsize=8, color=INK2)


def shade(ax, t0, t1, label=None):
    ax.axvspan(t0, t1, color=SHADE, zorder=0, lw=0)
    if label:
        ax.text((t0 + t1) / 2, 1.0, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8,
                color=INK2)


def title(fig, text, sub):
    fig.text(0.015, 0.975, text, fontsize=13, fontweight="bold", va="top")
    fig.text(0.015, 0.925, sub, fontsize=9, color=INK2, va="top")


def save(fig, name):
    out = HERE / name
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(out)


# ------------------------------------------------------------------ chain

def chain():
    d = load("chain")
    t, v, sp = d["t_ms"], d["v"], d["spikes"]
    w = [0, 3, 8, 20]
    fig = plt.figure(figsize=(12, 6.2))
    title(fig, "Chain: A excites B",
          "A gets a current step (shaded); B sits just below threshold. Each row of B is a separate replica with a "
          "stronger synapse.")
    top, h, gap = 0.80, 0.13, 0.02
    axA = fig.add_axes([0.1, top - h, 0.52, h])
    axA.plot(t, v[3 * 2 + 0], color=E_COL, lw=LW)
    shade(axA, 100, 900, "step, 2x rheobase")
    trace_axis(axA)
    row_label(axA, "A")
    count(axA, int(sp[3 * 2].sum()))
    for r in range(4):
        ax = fig.add_axes([0.1, top - (r + 2) * h - (r + 1) * gap, 0.52, h], sharex=axA)
        ax.plot(t, v[r * 2 + 1], color=RAMP[r], lw=LW)
        shade(ax, 100, 900)
        trace_axis(ax)
        row_label(ax, "B", f"{w[r]} nS")
        count(ax, int(sp[r * 2 + 1].sum()))
    axA.set_xlim(0, 1000)
    scalebar(ax, 100, 50)

    # zoom: B around A's first spike, one line per weight
    ax = fig.add_axes([0.8, 0.17, 0.15, 0.58])
    pre, post = 5.0, 30.0
    ends = []
    for r in range(4):
        s = np.flatnonzero(sp[r * 2])
        k = s[0]
        lo, hi = k - int(pre * RATE / 1000), k + int(post * RATE / 1000)
        tt = (np.arange(lo, hi) - k) * 1000 / RATE
        y = v[r * 2 + 1, lo:hi]
        ax.plot(tt, y, color=RAMP[r], lw=1.6)
        ends.append(y[-1])
    # direct labels at the right ends, pushed at least 6 mV apart
    order = np.argsort(ends)
    ys = np.array(ends, float)[order]
    for q in range(1, len(ys)):
        ys[q] = max(ys[q], ys[q - 1] + 6)
    for q, r in enumerate(order):
        ax.text(post + 0.8, ys[q], f"{w[r]} nS", va="center", fontsize=8.5, color=INK)
    ax.axvline(0, color=GRID, lw=1, zorder=0)
    ax.text(0.4, 1.0, "A fires", transform=ax.get_xaxis_transform(), ha="left", va="top", fontsize=8, color=INK2)
    ax.set_xlim(-pre, post)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("ms after A's first spike")
    ax.set_ylabel("B (mV)")
    ax.set_title("B's response to one spike in A", loc="left", fontsize=10)
    save(fig, "traces_chain.png")


# ------------------------------------------------------------------ E-I pair

def ei_pair():
    d = load("ei_pair")
    t, v, sp, isyn = d["t_ms"], d["v"], d["spikes"], d["i_syn"]
    fig = plt.figure(figsize=(12, 5.0))
    title(fig, "Feedback inhibition",
          "E gets a current step (shaded) and excites a fast-spiking Pvalb cell (I). Right: I inhibits E back "
          "(GABA$_A$, 15 nS).")
    cols = [(0, "I does not inhibit E (control)"), (2, "I inhibits E")]
    for c, (r, name) in enumerate(cols):
        x0 = 0.08 + c * 0.47
        axes = []
        for i, (node, col) in enumerate([("E", E_COL), ("I", I_COL)]):
            ax = fig.add_axes([x0, 0.55 - i * 0.3, 0.36, 0.26], sharex=axes[0] if axes else None)
            ax.plot(t, v[r * 2 + i], color=col, lw=LW)
            shade(ax, 100, 900)
            trace_axis(ax)
            if c == 0:
                row_label(ax, node, "Slc17a7" if node == "E" else "Pvalb", )
            count(ax, int(sp[r * 2 + i].sum()))
            axes.append(ax)
        axes[0].set_xlim(0, 1000)
        axes[0].set_title(name, loc="left", fontsize=10.5, pad=14)
        if c == 1:
            scalebar(axes[-1], 100, 50)
    save(fig, "traces_ei_pair.png")


# ------------------------------------------------------------------ ring

def ring():
    d = load("ring")
    t, v, sp = d["t_ms"], d["v"], d["spikes"]
    w = [5, 10, 20, 30]
    fig = plt.figure(figsize=(12, 5.6))
    title(fig, "Excitatory ring: 1 → 2 → 3 → 4 → 1",
          "Cell 1 gets a 20 ms kick (shaded). With weak synapses the activity dies out; from 20 nS it keeps going "
          "around the ring.")
    for c in range(4):
        x0 = 0.05 + c * 0.222
        axes = []
        for i in range(4):
            ax = fig.add_axes([x0, 0.66 - i * 0.17, 0.185, 0.15], sharex=axes[0] if axes else None)
            ax.plot(t, v[c * 4 + i], color=E_COL, lw=0.6)
            shade(ax, 100, 120)
            trace_axis(ax)
            if c == 0:
                row_label(ax, str(i + 1))
            ax.text(1.02, 0.5, f"{int(sp[c * 4 + i].sum())}", transform=ax.transAxes, ha="left", va="center",
                    fontsize=8, color=INK2)
            axes.append(ax)
        axes[0].set_xlim(0, 600)
        axes[0].set_title(f"{w[c]} nS", loc="left", fontsize=10.5, pad=8)
        if c == 3:
            scalebar(axes[-1], 100, 50)
    fig.text(0.05, 0.06, "Numbers: spikes per cell over the 600 ms", ha="left", fontsize=8, color=INK2)
    save(fig, "traces_ring.png")


# ------------------------------------------------------------------ Pvalb trio

def trio():
    d = load("ring_inh_strong")
    t, v, sp = d["t_ms"], d["v"], d["spikes"]
    t0, t1 = 300, 600
    m = (t >= t0) & (t < t1)
    fig = plt.figure(figsize=(12, 4.8))
    title(fig, "Mutual inhibition between three Pvalb cells",
          f"Each cell gets its own Poisson excitation. Shown: {t0}-{t1} ms of a 1 s run; spike counts are for the "
          "whole run.")
    for c, (r, name) in enumerate([(0, "no inhibition (control)"), (2, "all pairs inhibit each other (10 nS)")]):
        x0 = 0.06 + c * 0.47
        axes = []
        for i in range(3):
            ax = fig.add_axes([x0, 0.62 - i * 0.22, 0.36, 0.19], sharex=axes[0] if axes else None)
            ax.plot(t[m], v[r * 3 + i, m], color=I_COL, lw=0.6)
            trace_axis(ax)
            if c == 0:
                row_label(ax, str(i + 1))
            count(ax, int(sp[r * 3 + i].sum()))
            axes.append(ax)
        axes[0].set_xlim(t0, t1)
        axes[0].set_title(name, loc="left", fontsize=10.5, pad=8)
        if c == 1:
            scalebar(axes[-1], 50, 50)
    save(fig, "traces_trio.png")


# ------------------------------------------------------------------ balanced network

def balanced():
    z = np.load(NET / "balanced" / "spikes.npz")
    node, ts, popu = z["node"], z["t_ms"], z["population"]
    rows, v = z["record_rows"], z["v"].astype(np.float32)
    dur = float(z["duration_ms"])
    tv = np.arange(v.shape[1]) * 1000 / RATE
    n = len(popu)
    nE = int((popu == 0).sum())
    t0 = 100.0  # warmup left out
    fig = plt.figure(figsize=(12, 8.4))
    title(fig, "Balanced network of 800 simulated cells",
          "640 excitatory and 160 Pvalb cells, random wiring. Excitatory cells fire sparsely (~2 Hz), "
          "interneurons at ~27 Hz, without synchrony.")

    ax = fig.add_axes([0.08, 0.585, 0.82, 0.275])
    isE = popu[node] == 0
    ax.scatter(ts[isE], node[isE], s=0.6, color=E_COL, lw=0, rasterized=True)
    ax.scatter(ts[~isE], node[~isE], s=0.6, color=I_COL, lw=0, rasterized=True)
    ax.axhline(nE - 0.5, color=GRID, lw=1)
    ax.set_xlim(t0, dur)
    ax.set_ylim(n, 0)
    ax.set_yticks([nE / 2, nE + (n - nE) / 2], ["E\n640", "I\n160"])
    ax.tick_params(length=0)
    ax.set_xticklabels([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Every spike (one row per simulated cell)", loc="left", fontsize=10.5)

    ax = fig.add_axes([0.08, 0.425, 0.82, 0.12], sharex=fig.axes[-1])
    b = np.arange(t0, dur + 5, 5.0)
    for p, col, lab in [(0, E_COL, "E"), (1, I_COL, "I")]:
        k = popu[node] == p
        rate = np.histogram(ts[k], b)[0] / (popu == p).sum() / 0.005
        ax.plot(b[:-1] + 2.5, rate, color=col, lw=1.3)
        ax.text(dur + 10, rate[-40:].mean(), f"{lab}  ({len(ts[k]) / (popu == p).sum() / (dur / 1000):.1f} Hz)",
                va="center", fontsize=8.5, color=INK)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylabel("rate (Hz)")
    ax.tick_params(axis="x", bottom=False, labelbottom=False)
    ax.set_title("Population rate (5 ms bins)", loc="left", fontsize=10.5)

    # example cells: the two busiest recorded E cells and one I cell
    cnt = np.bincount(node, minlength=n)
    rE = [r for r in rows if popu[r] == 0]
    rI = [r for r in rows if popu[r] == 1]
    rE = sorted(rE, key=lambda r: -cnt[r])[:2]
    rI = sorted(rI, key=lambda r: abs(cnt[r] / (dur / 1000) - 27))[:1]
    picks = [(r, E_COL, "E") for r in rE] + [(r, I_COL, "I") for r in rI]
    mt = tv >= t0
    for j, (r, col, lab) in enumerate(picks):
        ax = fig.add_axes([0.08, 0.265 - j * 0.1, 0.82, 0.09], sharex=fig.axes[1])
        k = int(np.flatnonzero(rows == r)[0])
        ax.plot(tv[mt], v[k, mt], color=col, lw=0.5)
        trace_axis(ax)
        row_label(ax, lab, f"{cnt[r] / (dur / 1000):.0f} Hz")
        if j == len(picks) - 1:
            scalebar(ax, 100, 50)
    fig.axes[1].set_xlim(t0, dur)
    fig.text(0.08, 0.375, "Three of the cells", fontsize=10.5)
    save(fig, "traces_balanced.png")


if __name__ == "__main__":
    chain()
    ei_pair()
    ring()
    trio()
    balanced()
