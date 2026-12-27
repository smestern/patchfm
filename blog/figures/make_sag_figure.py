"""Sag figure for the blog post: hyperpolarizing steps in human cells, recorded against simulated.

    uv run python blog/figures/make_sag_figure.py

Inputs: F:/runs/causal_pilot/blog_sag/sims.pkl (sim.py there): one hyperpolarizing step per validation cell of 000636
and 001281 (each cell's most negative step of at least 300 ms, from steps_b2.pkl), simulated from nothing by
cs_v3e/final (history noise 0.1), 3 draws each, given 8 windows of the cell's other sweeps (as the test kit).
Sweeps whose recorded deflection is outside 5-60 mV are left out of the scatters (artefacts and near-flat sweeps).
Sag ratio = (steady - trough) / (rest - trough): trough, the lowest 1 ms mean in the first 300 ms of the step (or half
of it); steady, the mean of its last 50 ms; rest, the median of the 100 ms before the step.
Writes sag.png next to this script.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
SIMS = Path("F:/runs/causal_pilot/blog_sag/sims.pkl")
CELL = 6006
RATE = 25_000
MS = RATE / 1000

E_COL, I_COL, OTHER_COL = "#257de0", "#f47230", "#9bbfe8"
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
DS_COL = {"000636": E_COL, "001281": "#8b5cf6"}
DS_NAME = {"000636": "human interneurons (000636)", "001281": "human supragranular pyramidal (001281)"}


def sag(v, on, off):
    """(sag ratio, deflection mV, trough index, steady mV, rest mV)."""
    s = np.convolve(v, np.ones(int(MS)) / MS, "same")
    rest = float(np.median(v[max(0, on - int(100 * MS)):on - int(MS)]))
    w = s[on:on + min(int(300 * MS), (off - on) // 2)]
    k = int(np.argmin(w))
    lo, ss = w[k], s[off - int(50 * MS):off].mean()
    return (ss - lo) / (rest - lo), rest - lo, on + k, ss, rest


def spikes(v):
    from patchfm.model.metrics import dvdt_spikes
    return dvdt_spikes(np.asarray(v, np.float64), float(RATE))[1]


def main():
    S = pd.read_pickle(SIMS)
    d, t, J = S["d"].reset_index(drop=True), S["t"].reset_index(drop=True), S["J"]
    rows = []
    for k in range(len(d)):
        on, off = int(t.on[k]), int(t.off[k])
        rec = sag(S["sw"][k][:, 1].astype(np.float64), on, off)
        sm = [sag(np.asarray(S["sim"][i], np.float64), on, off) for i in np.flatnonzero(J == k)]
        rows.append(dict(k=k, ds=d.ds[k], cell=d.cell[k], rec_sag=rec[0], rec_defl=rec[1],
                         sim_sag=np.mean([s[0] for s in sm]), sim_lo=min(s[0] for s in sm),
                         sim_hi=max(s[0] for s in sm), sim_defl=np.mean([s[1] for s in sm])))
    r = pd.DataFrame(rows)
    ok = r[(r.rec_defl >= 5) & (r.rec_defl <= 60)].copy()
    r_defl = np.corrcoef(ok.rec_defl, ok.sim_defl)[0, 1]
    r_sag = np.corrcoef(ok.rec_sag, ok.sim_sag)[0, 1]
    big = ok[ok.rec_sag >= 0.25]
    print(f"{len(ok)} sweeps; r deflection {r_defl:.2f}, r sag {r_sag:.2f}; sag >= 0.25: n={len(big)}, "
          f"median recorded {big.rec_sag.median():.2f}, simulated {big.sim_sag.median():.2f}")

    k = int(d.index[d.cell == CELL][0])
    on, off = int(t.on[k]), int(t.off[k])
    x = S["sw"][k].astype(np.float64)
    sims = [np.asarray(S["sim"][i], np.float64) for i in np.flatnonzero(J == k)]
    ex = r.loc[k]
    a_, b_ = on - int(300 * MS), min(len(x), off + int(500 * MS))           # shown: 300 ms before to 500 ms after
    tt = (np.arange(len(x)) - on) / MS
    n_rec = len(spikes(x[off:, 1]))
    n_sim = [len(spikes(v[off:])) for v in sims]
    print(f"cell {CELL}: sag {ex.rec_sag:.2f} -> {ex.sim_sag:.2f}; rebound spikes recorded {n_rec}, simulated {n_sim}")

    fig = plt.figure(figsize=(13, 6.0))
    fig.text(0.015, 0.985, "Sag: the drop is right, the sag too small", fontsize=13, fontweight="bold",
             va="top")
    fig.text(0.015, 0.935, "Hyperpolarizing steps in human validation cells, simulated from rest given only each "
             "cell's other sweeps. The model gets how far the voltage falls,\nand gives these cells sag, but where "
             "sag is large, the model's is about half the cell's.",
             fontsize=9, color=INK2, va="top", linespacing=1.5)

    # example: stimulus above, recorded and three draws overlaid
    a0 = fig.add_axes([0.03, 0.66, 0.42, 0.08])
    a0.plot(tt[a_:b_], x[a_:b_, 0], color=I_COL, lw=1.1)
    a0.set_xlim(tt[a_], tt[b_ - 1]), a0.axis("off")
    a0.text(tt[a_] - 15, t.amp[k], f"{t.amp[k]:.0f} pA", ha="right", va="center", fontsize=8, color=I_COL)
    a0.text(0, 1.35, f"Cell {CELL}, human interneurons (000636)", transform=a0.transAxes, fontsize=10.5,
            fontweight="bold", va="bottom")
    a = fig.add_axes([0.03, 0.12, 0.42, 0.52])
    for v in sims[1:]:
        a.plot(tt[a_:b_], v[a_:b_], color=OTHER_COL, lw=0.7)
    a.plot(tt[a_:b_], sims[0][a_:b_], color=E_COL, lw=0.8)
    a.plot(tt[a_:b_], x[a_:b_, 1], color=INK, lw=0.8)
    a.set_xlim(tt[a_], tt[b_ - 1])
    lo_y = min(x[on:off, 1].min(), min(v[on:off].min() for v in sims))
    a.set_ylim(lo_y - 4, -20), a.axis("off")
    a.text(0.02, 0.94, "recorded", transform=a.transAxes, color=INK, fontsize=9, fontweight="bold")
    a.text(0.02, 0.88, "simulated (three draws)", transform=a.transAxes, color=E_COL, fontsize=9, fontweight="bold")
    a.text(0.02, 0.80, f"sag ratio: recorded {ex.rec_sag:.2f}, simulated {ex.sim_sag:.2f} "
           f"(draws {ex.sim_lo:.2f}-{ex.sim_hi:.2f})", transform=a.transAxes, va="top", fontsize=8, color=INK2)
    a.text(0.02, 0.74, f"rebound spikes after the step (cut off here): recorded {n_rec}, simulated "
           f"{', '.join(map(str, n_sim))}", transform=a.transAxes, fontsize=8, color=INK2, va="top")
    x1, y0 = tt[b_ - 1], lo_y - 3
    a.plot([x1 - 200, x1], [y0, y0], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
    a.plot([x1, x1], [y0, y0 + 10], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
    a.text(x1 - 100, y0 - 0.8, "200 ms", ha="center", va="top", fontsize=8, color=INK2)
    a.text(x1 + 25, y0 + 5, "10 mV", ha="left", va="center", fontsize=8, color=INK2)

    def scatter(ax, col, lim, label, rtext, rpos=(0.96, 0.05)):
        ax.plot(lim, lim, ls="--", color=INK2, lw=0.8, zorder=0)
        for ds, g in ok.groupby("ds"):
            if col == "sag":
                ax.vlines(g.rec_sag, g.sim_lo, g.sim_hi, color=DS_COL[ds], lw=0.6, alpha=0.35)
            ax.plot(g[f"rec_{col}"], g[f"sim_{col}"], "o", ms=4.2, color=DS_COL[ds], mec="white", mew=0.5,
                    label=DS_NAME[ds])
        e = ok[ok.cell == CELL]
        ax.plot(e[f"rec_{col}"], e[f"sim_{col}"], "o", ms=9, mfc="none", mec=INK, mew=1.2)
        ax.set_xlim(*lim), ax.set_ylim(*lim), ax.set_aspect("equal")
        ax.set_xlabel(f"recorded {label}"), ax.set_ylabel(f"simulated {label}")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(True, color=GRID, lw=0.6), ax.set_axisbelow(True)
        ax.text(*rpos, rtext, transform=ax.transAxes, ha="right" if rpos[0] > 0.5 else "left", va="bottom" if rpos[1] < 0.5 else "top", fontsize=8.5)

    b = fig.add_axes([0.53, 0.14, 0.20, 0.56])
    scatter(b, "defl", (0, 62), "deflection (mV)", f"r = {r_defl:.2f}")
    b.set_title("how far it falls", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    c = fig.add_axes([0.79, 0.14, 0.20, 0.56])
    scatter(c, "sag", (-0.05, 0.6), "sag ratio", f"r = {r_sag:.2f}\nsag above 0.25: median\n"
            f"{big.rec_sag.median():.2f} recorded, {big.sim_sag.median():.2f} simulated", rpos=(0.03, 0.97))
    c.set_title("how much it sags", loc="left", fontsize=10.5, fontweight="bold", pad=8)
    b.legend(loc="upper left", fontsize=7.8, frameon=False, handletextpad=0.2, borderaxespad=0.1)
    fig.text(0.53, 0.025, f"{len(ok)} validation cells, one step each (its most negative), three simulations each; "
             "bars: range of the three. Circled: cell " + f"{CELL}.", fontsize=8, color=INK2)

    out = HERE / "sag.png"
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    print(out)


if __name__ == "__main__":
    main()
