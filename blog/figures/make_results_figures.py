"""Figures for the blog post's results section: what the model does with stimuli other than steps.

    uv run python blog/figures/make_results_figures.py

Needs PATCHFM_SHARDS_ROOT (e.g. F:/shards) to label the gallery's sweeps. Writes next to this script:
  results_kinds.png   (Fig E) one sweep of each stimulus kind, recorded and simulated
  results_whole.png   whole steps from rest, one per validation cell (the third of its four currents)
  results_switch.png  (Fig G) steps that switch current halfway, and how all 18 test cells' rates follow
Inputs: the causal test kit's saved runs of cs_v3e at 80k (= cs_v3e/final), history noise 0.1, simulated from nothing
with the cell's other sweeps as support (F:/runs/causal_pilot/eval):
  cs_v3e080000_h10_s0_big.pkl  the 72 test steps, two simulations each (rollc.py)
  cs_v3e80k_h10_kinds.pkl      16 validation sweeps each of ramps, noise and chirps, two simulations each (rollk.py)
  cs_v3e80k_h10_switch.pkl     switching steps for the 18 test cells, two simulations each (rollsw.py)
Gallery sweeps are picked by rule, not by eye: among the sweeps where the cell fired at least 5 spikes, the one with the
median spike-count error (mean of the two simulations); for chirps, which rarely drive spikes, the one with the median
voltage error among the sweeps where the cell did not fire.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
KIT = Path("F:/runs/causal_pilot")
EVAL = KIT / "eval"
RATE = 25_000
MS = RATE / 1000
SWITCH_CELL = 6224            # a 001776 test cell: silent at its 2nd current, steady firing at its 4th
CAP_S = {"step": None, "ramp": None, "noise": None, "chirp": None}   # whole stimulus shown

E_COL, I_COL = "#257de0", "#f47230"
INK, INK2, GRID, SHADE, LIGHT = "#191919", "#666666", "#d9d9d9", "#f1f1f1", "#b3b3b3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
LW = 0.6


def trace_axis(ax, ylim=None):
    if ylim:
        ax.set_ylim(*ylim)
    ax.axis("off")


def scalebar(ax, ms, mv, y0, x1=None, unit="mV"):
    lo, hi = ax.get_xlim()
    x1 = hi + 0.015 * (hi - lo) + ms if x1 is None else x1
    ax.plot([x1 - ms, x1], [y0, y0], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
    ax.plot([x1, x1], [y0, y0 + mv], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
    lab = f"{ms / 1000:g} s" if ms >= 1000 else f"{ms:g} ms"
    ax.text(x1 - ms / 2, y0 - 3, lab, ha="center", va="top", fontsize=8, color=INK2)
    ax.text(x1 + 0.008 * (hi - lo), y0 + mv / 2, f"{mv:g} {unit}", ha="left", va="center", fontsize=8, color=INK2)


def title(fig, text, sub, y=0.99):
    fig.text(0.015, y, text, fontsize=13, fontweight="bold", va="top")
    fig.text(0.015, y - 0.035, sub, fontsize=9, color=INK2, va="top", linespacing=1.4)


def save(fig, name):
    out = HERE / name
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(out)


def spikes(v):
    from patchfm.model.metrics import dvdt_spikes
    return dvdt_spikes(np.asarray(v, np.float64), float(RATE))[1]


def median_pick(err):
    """Index of the median of err (the lower middle for an even count)."""
    order = np.argsort(err, kind="stable")
    return int(order[(len(order) - 1) // 2])


def find_row(st, x, old_row, back=8000):
    """The current store row of recorded sweep x [L, 2], stored before the hum drop renumbered rows (rows only moved
    down): matched on its first second of voltage."""
    n = min(len(x), RATE)
    for r in range(old_row, max(-1, old_row - back), -1):
        y = st.sweep(r)
        if len(y) >= n and np.abs(y[:n, 1].astype(np.float64) - x[:n, 1]).max() < 0.05:
            return r
    return None


# ------------------------------------------------------------------ Fig E: one sweep of each kind

def gallery():
    from patchfm import paths
    from patchfm.data.shards import ShardStore
    st = ShardStore(paths.shards_root() / "v1_25k_f16")
    items = []
    # steps: the 72 test sweeps
    B = pd.read_pickle(EVAL / "cs_v3e080000_h10_s0_big.pkl")
    Z = pd.read_pickle(KIT / "testsets" / "rollc_main_6x4_after10000.pkl")
    t = B["t"].reset_index(drop=True)
    J = np.asarray(B["J"])
    cand = np.flatnonzero(t.n.to_numpy() >= 5)
    err = [abs(np.mean(t.sim_n[j]) - t.n[j]) for j in cand]
    j = int(cand[median_pick(err)])
    sims = [np.asarray(B["sim"][i], np.float64) for i in np.flatnonzero(J == j)[:2]]
    key = Z["keys"].iloc[j]
    items.append(dict(kind="step", x=np.asarray(B["sw"][j], np.float64), sims=sims, n=len(cand),
                      label=f"{key.dandiset_id}, cell {t.cell_idx[j]}"))
    # ramps, noise, chirps: validation sweeps
    K = pd.read_pickle(EVAL / "cs_v3e80k_h10_kinds.pkl")
    kt = K["table"]
    for kind in ("ramp", "noise", "chirp"):
        idx = np.flatnonzero(kt.family.to_numpy() == kind)
        if kind == "chirp":
            cand = [i for i in idx if kt.rec[i] == 0]
            err = []
            for i in cand:
                L = int(round(kt.secs[i] * RATE))
                rec = np.asarray(K["sw"][i], np.float64)[:L, 1]
                err.append(np.mean([np.sqrt(np.mean((np.asarray(s, np.float64)[:L] - rec) ** 2)) for s in K["sim"][i]]))
        else:
            cand = [i for i in idx if kt.rec[i] >= 5]
            err = [abs(kt.sim[i] - kt.rec[i]) for i in cand]
        i = int(cand[median_pick(np.array(err))])
        L = int(round(kt.secs[i] * RATE))
        x = np.asarray(K["sw"][i], np.float64)[:L]
        r = find_row(st, x, int(K["rows"][i]))
        label = (f"{st.sweeps.dandiset_id[r]}, cell {st.sweeps.cell_idx[r]}" if r is not None else "validation cell")
        items.append(dict(kind=kind, x=x, sims=[np.asarray(s, np.float64)[:L] for s in K["sim"][i]], n=len(cand),
                          label=label))
        print(kind, "row", K["rows"][i], "->", r, label)

    names = {"step": "Step", "ramp": "Ramp", "noise": "Noise", "chirp": "Chirp"}
    rule = {"step": "validation cell", "ramp": "validation cell", "noise": "validation cell", "chirp": "validation cell"}
    fig = plt.figure(figsize=(12.5, 13.0))
    title(fig, "One model, any stimulus",
          "Recorded (black) and simulated (blue) from rest, given only each cell's other sweeps. Each sweep is the "
          "median one of its kind by spike-count error\n(for chirps, which seldom drive spikes, by voltage error), "
          "not the best. Sweeps longer than 8 s were cut at 8 s.")
    top, bh = 0.905, 0.225
    for b, it in enumerate(items):
        x, sims, kind = it["x"], it["sims"], it["kind"]
        stim, rec = x[:, 0], x[:, 1]
        base = np.median(stim[:int(50 * MS)])
        act = np.flatnonzero(np.abs(stim - base) > 2)
        a0 = max(0, act[0] - int(200 * MS))
        a1 = min(len(rec), act[-1] + int(300 * MS))
        if CAP_S[kind]:
            a1 = min(a1, a0 + int(CAP_S[kind] * RATE))
        tt = np.arange(a0, a1) / MS
        y = top - b * bh
        ai = fig.add_axes([0.17, y - 0.035, 0.75, 0.03])
        ai.plot(tt, stim[a0:a1], color=I_COL, lw=0.8)
        trace_axis(ai), ai.set_xlim(tt[0], tt[-1])
        fig.text(0.17, y + 0.004, f"{names[kind]}", fontsize=10.5, fontweight="bold", va="bottom")
        fig.text(0.17 + 0.012 * len(names[kind]) + 0.01, y + 0.004, f"{it['label']}, a {rule[kind]}; "
                 f"median of {it['n']}", fontsize=8.5, color=INK2, va="bottom")
        if kind in ("noise", "chirp") and a1 < act[-1]:
            fig.text(0.92, y + 0.004, f"first {CAP_S[kind]:g} s shown", fontsize=8, color=INK2, va="bottom",
                     ha="right")
        lo = min(rec[a0:a1].min(), min(s[a0:a1].min() for s in sims)) - 3
        hi = max(rec[a0:a1].max(), max(s[a0:a1].max() for s in sims)) + 3
        for r, (v, col, lab) in enumerate([(rec, INK, "recorded"), (sims[0], E_COL, "simulated")]):
            a = fig.add_axes([0.17, y - 0.04 - (r + 1) * 0.08, 0.75, 0.075], sharex=ai)
            a.plot(tt, v[a0:a1], color=col, lw=LW)
            trace_axis(a, (lo, hi))
            k = len(spikes(v[a0:a1]))
            sub = f"{k} spikes"
            if r == 1:
                sub += f" (other draw: {len(spikes(sims[1][a0:a1]))})"
            fig.text(0.16, y - 0.04 - (r + 1) * 0.08 + 0.045, lab, ha="right", va="center", fontsize=9.5,
                     fontweight="bold")
            fig.text(0.16, y - 0.04 - (r + 1) * 0.08 + 0.022, sub, ha="right", va="center", fontsize=8,
                     color=INK2)
            if r == 1:
                span = tt[-1] - tt[0]
                ms = 100 if span < 1500 else (500 if span < 5000 else 1000)
                scalebar(a, ms, 20 if hi - lo < 50 else 40, lo)
    save(fig, "results_kinds.png")


# ------------------------------------------------------------------ Fig G: switching steps

def switch():
    W = pd.read_pickle(EVAL / "cs_v3e80k_h10_switch.pkl")
    Z = pd.read_pickle(KIT / "testsets" / "rollc_main_6x4_after10000.pkl")
    rows, U, sims, tab = W["rows"], W["U"], W["sim"], W["table"]
    pick = {r["plan"]: k for k, r in enumerate(rows) if r["cell"] == SWITCH_CELL}
    r0 = rows[pick["up"]]
    a2, a4 = r0["a2"], r0["a4"]
    fig = plt.figure(figsize=(12.5, 7.4))
    up = tab[tab.plan == "up"].groupby("cell")[["first", "second"]].mean()
    dn = tab[tab.plan == "down"].groupby("cell")[["first", "second"]].mean()
    n_up, n_dn = int((up.second > up.first).sum()), int((dn.second < dn.first).sum())
    after = tab[tab.plan.isin(["up", "down"])].after
    title(fig, "It follows the stimulus as it changes",
          f"Steps that switch current halfway, which the cells were never given. Left: one validation cell ({r0['dandiset']}, "
          f"cell {SWITCH_CELL}), recorded at its two currents, and simulated as the current switches.\n"
          f"Right: firing rate before and after the switch, all {len(up)} validation cells (two simulations each, "
          f"averaged). No simulation fired 100-300 ms after the stimulus ended.")
    T = np.arange(len(U[pick["up"]])) / MS
    traces = []
    for amp, i in ((a2, r0["i2"]), (a4, r0["i4"])):
        x = Z["sw"][i]
        on = int(Z["t"].iloc[i].on)                 # the step's onset (these sweeps open with a short test pulse)
        a0 = on - int(100 * MS)
        seg = x[a0:a0 + len(T)].astype(np.float64)
        traces.append((f"recorded, {amp:+.0f} pA", seg[:, 0], seg[:, 1], INK, None))
    for plan, lab in (("up", f"simulated, {a2:+.0f} then {a4:+.0f} pA"), ("down", f"simulated, {a4:+.0f} then {a2:+.0f} pA")):
        k = pick[plan]
        traces.append((lab, U[k], sims[k][0], E_COL, sims[k][1]))
    h = 0.175
    for r, (lab, stim, v, col, other) in enumerate(traces):
        y = 0.73 - r * h - (0.03 if r >= 2 else 0)
        ai = fig.add_axes([0.20, y + h * 0.66, 0.44, h * 0.22])
        ai.plot(T, stim[:len(T)], color=I_COL, lw=1.0)
        trace_axis(ai, (min(stim.min(), 0) - 20, max(stim.max(), a4) + 20)), ai.set_xlim(0, T[-1])
        a = fig.add_axes([0.20, y, 0.44, h * 0.64], sharex=ai)
        if r >= 2:
            for b in (ai, a):
                b.axvline(500, color=INK2, lw=0.6, ls=(0, (2, 2)))
        a.plot(T, v[:len(T)], color=col, lw=LW)
        trace_axis(a, (-90, 50))
        k = len(spikes(v[:len(T)]))
        sub = f"{k} spikes" + (f" (other draw: {len(spikes(other[:len(T)]))})" if other is not None else "")
        fig.text(0.19, y + h * 0.45, lab, ha="right", va="center", fontsize=9.5, fontweight="bold")
        fig.text(0.19, y + h * 0.22, sub, ha="right", va="center", fontsize=8, color=INK2)
        if r == 1:
            a.text(1.0, -0.06, "the recorded steps run on to 1.1 s", transform=a.transAxes, fontsize=7.8, color=INK2,
                   ha="right", va="top")
        if r == len(traces) - 1:
            scalebar(a, 100, 40, -88)
    # slope charts
    for c, (d, name, n) in enumerate([(up, "switch up", n_up), (dn, "switch down", n_dn)]):
        a = fig.add_axes([0.765 + c * 0.125, 0.12, 0.09, 0.62])
        for cell, q in d.iterrows():
            hl = cell == SWITCH_CELL
            a.plot([0, 1], [q["first"], q["second"]], color=E_COL if hl else LIGHT, lw=2.0 if hl else 1.0,
                   marker="o", ms=3.5, zorder=3 if hl else 2)
        a.set_xlim(-0.25, 1.25), a.set_xticks([0, 1], ["before", "after"])
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(length=0)
        a.set_ylim(0, max(up.values.max(), dn.values.max()) * 1.05)
        a.yaxis.grid(True, color=GRID, lw=0.6), a.set_axisbelow(True)
        if c == 0:
            a.set_ylabel("spikes per second")
        else:
            a.set_yticklabels([])
        a.set_title(f"{name}\n{n} of {len(d)} cells {'faster' if c == 0 else 'slower'}", fontsize=9.5,
                    loc="left", pad=8)
    fig.text(0.765, 0.045, "before: 100-500 ms; after: 500-900 ms. Blue: the cell on the left.", fontsize=8,
             color=INK2)
    assert (after == 0).all()
    save(fig, "results_switch.png")


# ------------------------------------------------------------------ Fig F: spike counts, recorded vs simulated

def counts():
    T = [pd.read_pickle(EVAL / f"cs_v3e080000_h10_s{s}_big.pkl")["t"].reset_index(drop=True) for s in range(3)]
    assert all((T[0].index == t.index).all() and (T[0].n == t.n).all() for t in T)
    t = T[0].reset_index(drop=True)
    S = np.array([[c for tt in T for c in tt.sim_n.iloc[j]] for j in range(len(t))], float)   # [72, 6]
    F = pd.read_pickle(EVAL / "cs_v3e80k_h10_fresh.pkl")["t"].reset_index(drop=True)
    SF = np.array([list(c) for c in F.sim_n], float)                                       # [72, 2]

    fig = plt.figure(figsize=(12.5, 11.0))
    title(fig, "Spike counts follow the cell",
          "Whole steps simulated from rest by cs_v3e, given only each cell's other sweeps. All cells are validation "
          "cells, never trained on. Top: spike count per sweep;\neach dot is one sweep, at the mean of its simulations, "
          "with a line from the fewest to the most. Bottom: count against current for the 18 cells on the left.")
    hi = max(S.max(), SF.max(), t.n.max(), F.n.max()) * 1.05
    for c, (rec, sim, name) in enumerate([(t.n.to_numpy(float), S, "72 sweeps of 18 cells, 6 simulations each"),
                                          (F.n.to_numpy(float), SF, "72 sweeps of 18 other cells, 2 simulations each")]):
        a = fig.add_axes([0.07 + c * 0.47, 0.56, 0.36, 0.30])
        m = sim.mean(1)
        a.plot([0, hi], [0, hi], color=INK2, lw=0.8, ls=(0, (3, 3)), zorder=1)
        a.vlines(rec, sim.min(1), sim.max(1), color=E_COL, lw=0.8, alpha=0.45, zorder=2)
        a.scatter(rec, m, s=22, color=E_COL, edgecolor="white", linewidth=0.8, zorder=3)
        r = np.corrcoef(rec, m)[0, 1]
        mae = np.abs(sim - rec[:, None]).mean()
        a.text(0.97, 0.04, f"r = {r:.2f}\nmean error {mae:.1f} spikes\nper simulation", transform=a.transAxes,
               va="bottom", ha="right", fontsize=9, linespacing=1.5)
        a.set_xlim(-2, hi), a.set_ylim(-2, hi), a.set_aspect("equal")
        a.set_xlabel("recorded spikes"), a.set_ylabel("simulated spikes")
        a.spines[["top", "right"]].set_visible(False)
        a.grid(True, color=GRID, lw=0.6), a.set_axisbelow(True)
        a.set_title(name, fontsize=9.5, loc="left", pad=8, fontweight="bold")
        print(name, f"r={r:.3f} mae={mae:.2f}")
    a.text(hi * 0.62, hi * 0.66, "simulated = recorded", fontsize=8, color=INK2, ha="center", va="center", rotation=45,
           rotation_mode="anchor", bbox=dict(fc="white", ec="none", pad=1))

    # f-I small multiples
    cells = list(t.groupby(["dandiset_id", "cell_idx"], sort=True).groups.items())
    w, h, x0, y0 = 0.135, 0.105, 0.07, 0.465
    for k, ((ds, cell), idx) in enumerate(cells):
        rr, cc = divmod(k, 6)
        a = fig.add_axes([x0 + cc * (w + 0.02), y0 - (rr + 1) * (h + 0.035), w, h])
        idx = np.sort(np.asarray(idx))
        amp, rec, sim = t.amp.to_numpy()[idx], t.n.to_numpy()[idx], S[idx]
        a.fill_between(amp, sim.min(1), sim.max(1), color=E_COL, alpha=0.18, lw=0)
        a.plot(amp, sim.mean(1), color=E_COL, lw=1.6, marker="o", ms=3.5)
        a.plot(amp, rec, color=INK, lw=1.2, marker="o", ms=3.5)
        a.set_ylim(bottom=-1)
        a.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=4))
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(labelsize=7.5, length=2)
        a.yaxis.grid(True, color=GRID, lw=0.6), a.set_axisbelow(True)
        a.set_title(f"cell {cell}", fontsize=8.5, loc="left", pad=3, color=INK2)
        if cc == 0:
            a.set_ylabel("spikes", fontsize=8.5)
            a.text(-0.40, 0.5, ds, transform=a.transAxes, fontsize=9.5, fontweight="bold", va="center", ha="right",
                   rotation=90)
        if rr == 2:
            a.set_xlabel("current (pA)", fontsize=8.5)
    lx = 0.07 + 3 * (w + 0.02)
    for i, (col, lab) in enumerate([(INK, "recorded"), (E_COL, "simulated, mean and range of 6")]):
        fig.add_artist(plt.Line2D([lx + i * 0.13, lx + i * 0.13 + 0.025], [y0 + 0.02] * 2, color=col, lw=1.6,
                                    marker="o", ms=3.5, transform=fig.transFigure))
        fig.text(lx + i * 0.13 + 0.032, y0 + 0.02, lab, fontsize=8.5, va="center")
    save(fig, "results_counts.png")


# ------------------------------------------------------------------ whole steps: one per validation cell

def whole():
    B = pd.read_pickle(EVAL / "cs_v3e080000_h10_s0_big.pkl")
    t = B["t"].reset_index(drop=True)
    J = np.asarray(B["J"])
    ds_order = ["000008", "000020", "001776"]
    ds_name = {"000008": "mouse motor cortex", "000020": "mouse visual cortex", "001776": "visual cortical pathways"}
    picks = []
    for ds in ds_order:
        for cell, g in t[t.dandiset_id == ds].groupby("cell_idx", sort=False):
            j = int(g.sort_values("amp").index[2])          # the cell's third of its four currents: by rule
            picks.append((ds, cell, j))
    ncol = 6
    fig = plt.figure(figsize=(16, 10.5))
    T = [pd.read_pickle(EVAL / f"cs_v3e080000_h10_s{s}_big.pkl")["t"].reset_index(drop=True) for s in range(3)]
    sim_all = np.array([[np.mean(tt.sim_n[j]) for tt in T] for j in range(len(t))]).mean(1)
    r_all = np.corrcoef(t.n, sim_all)[0, 1]
    title(fig, "Whole sweeps from rest, in cells it never trained on",
          "Steps simulated from rest by cs_v3e, given only each cell's other sweeps: one sweep for each of the 18 "
          "validation cells, at the third of its four test currents (chosen by rule, not by eye).\n"
          "Recorded (black) above one simulation (blue); counts for both simulations of this seed. Over all 72 "
          f"sweeps and three seeds, simulated and recorded spike counts correlate at r = {r_all:.2f} (Fig F).",
          y=0.995)
    top, rh, gap = 0.875, 0.27, 0.025
    for k, (ds, cell, j) in enumerate(picks):
        r, c = divmod(k, ncol)
        x = np.asarray(B["sw"][j], np.float64)
        sims = [np.asarray(B["sim"][i], np.float64) for i in np.flatnonzero(J == j)]
        on, off = int(t.on[j]), int(t.off[j])
        end = min(len(x), off + int(300 * MS))
        tt = np.arange(end) / MS
        x0, w = 0.04 + c * 0.157, 0.145
        y_row = top - r * (rh + gap)
        a = fig.add_axes([x0, y_row - 0.035, w, 0.03])
        a.plot(tt, x[:end, 0], color=I_COL, lw=1.0)
        a.set_xlim(0, tt[-1]), a.axis("off")
        a.text(0, 1.25, f"cell {cell}, {t.amp[j]:+.0f} pA", transform=a.transAxes, fontsize=8.5, fontweight="bold",
               va="bottom")
        n_sim = ", ".join(str(n) for n in t.sim_n[j])
        a.text(1.0, 1.25, f"{t.n[j]} | {n_sim} spikes", transform=a.transAxes, fontsize=7.5, color=INK2,
               ha="right", va="bottom")
        for q, (trace, col) in enumerate([(x[:end, 1], INK), (sims[0][:end], E_COL)]):
            a = fig.add_axes([x0, y_row - 0.04 - (q + 1) * 0.105, w, 0.1])
            a.plot(tt, trace, color=col, lw=0.5)
            a.set_xlim(0, tt[-1])
            trace_axis(a, (-105, 60))
            if c == ncol - 1 and q == 1:
                scalebar(a, 200, 40, -100)
        if c == 0:
            fig.text(x0 - 0.012, y_row - 0.04 - 0.105, f"{ds_name[ds]}\n{ds}", rotation=90, ha="right",
                     va="center", fontsize=9, fontweight="bold", linespacing=1.3)
    fig.text(0.04, top - 3 * (rh + gap) + 0.02, "Counts: recorded | simulated, two draws. Steps run 600 ms (000008) "
             "or 1 s; traces end 300 ms after the step.", fontsize=8, color=INK2)
    save(fig, "results_whole.png")


def main():
    gallery()
    switch()
    counts()
    whole()


if __name__ == "__main__":
    main()
