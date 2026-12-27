"""Connectivity figures for the blog post: the small motifs and the balanced E/I network.

    uv run python blog/figures/make_network_figures.py

Reads configs/network/*.yaml (and F:/runs/net/balanced/spikes.npz for the wiring actually drawn) and writes PNGs
next to this script.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.patches import Circle, FancyArrowPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CFG = ROOT / "configs" / "network"
RUN = Path("F:/runs/net/balanced")

E_COL, I_COL = "#257de0", "#f47230"  # categorical slots 1 and 2
INK, INK2, GRID = "#191919", "#666666", "#d9d9d9"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})

R = 0.42  # node radius in data units


def cfg(name):
    return yaml.safe_load((CFG / f"{name}.yaml").read_text())


def node(ax, xy, label, kind, r=R, sub=None):
    col = E_COL if kind == "E" else I_COL
    ax.add_patch(Circle(xy, r, facecolor=col, alpha=0.16, edgecolor="none", zorder=3))
    ax.add_patch(Circle(xy, r, facecolor="none", edgecolor=col, lw=2.5, zorder=4))
    ax.text(*xy, label, ha="center", va="center", fontsize=12, fontweight="bold", color=INK, zorder=5)
    if sub:
        ax.text(xy[0], xy[1] - r - 0.12, sub, ha="center", va="top", fontsize=8, color=INK2, zorder=5)


def synapse(ax, a, b, kind, rad=0.0, r=R, lw=2.0, label=None, loff=(0, 0), ha="center", va="center"):
    """An edge from a to b coloured by the presynaptic type: an arrowhead for excitation, a bar for inhibition.

    The arc is matplotlib's arc3 (a quadratic Bezier with control point mid + rad*L*n); its ends are moved onto the
    node circles along the arc's own tangents."""
    col = E_COL if kind == "E" else I_COL
    style = "-|>,head_length=7,head_width=4.5" if kind == "E" else "-[,widthB=4.5,lengthB=0"
    a, b = np.asarray(a, float), np.asarray(b, float)
    L = np.linalg.norm(b - a)
    d = (b - a) / L
    n = np.array([d[1], -d[0]])
    unit = lambda v: v / np.linalg.norm(v)
    gap = 0.07
    a2 = a + unit(0.5 * d + rad * n) * (r + gap)
    b2 = b - unit(0.5 * d - rad * n) * (r + gap)
    ax.add_patch(FancyArrowPatch(a2, b2, arrowstyle=style, connectionstyle=f"arc3,rad={rad}", color=col, lw=lw,
                                 shrinkA=0, shrinkB=0, mutation_scale=1.6, zorder=2))
    if label:
        m = (a2 + b2) / 2 + 0.5 * rad * np.linalg.norm(b2 - a2) * n
        ax.text(m[0] + loff[0], m[1] + loff[1], label, ha=ha, va=va, fontsize=8.5, color=INK, zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))


def loop(ax, c, r, kind, side, lw=2.2, label=None):
    """A self-connection drawn as a loop on one side ('left' or 'right') of a node."""
    col = E_COL if kind == "E" else I_COL
    style = "-|>,head_length=7,head_width=4.5" if kind == "E" else "-[,widthB=4.5,lengthB=0"
    t0, t1 = (np.deg2rad(140), np.deg2rad(220)) if side == "left" else (np.deg2rad(40), np.deg2rad(-40))
    a = np.array(c) + r * np.array([np.cos(t0), np.sin(t0)])
    b = np.array(c) + (r + 0.14) * np.array([np.cos(t1), np.sin(t1)])
    rad = 1.5 if side == "left" else -1.5
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, connectionstyle=f"arc3,rad={rad}", color=col, lw=lw,
                                 shrinkA=0, shrinkB=0, mutation_scale=1.6, zorder=2))
    if label:
        x = c[0] - r - 1.0 if side == "left" else c[0] + r + 1.0
        ax.text(x, c[1], label, ha="right" if side == "left" else "left", va="center", fontsize=8.5, color=INK,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9))


def step_glyph(ax, xy, w=0.7, h=0.28, t0=0.25, t1=0.75, base=0.25, label=None, ha="center"):
    """A tiny current-step waveform (the drive), in the secondary ink."""
    x, y = xy
    xs = x + w * np.array([0, t0, t0, t1, t1, 1])
    ys = y + h * np.array([base, base, 1, 1, base, base])
    ax.plot(xs, ys, color=INK2, lw=1.6, solid_capstyle="round", zorder=5)
    if label:
        ax.text(x + w / 2 if ha == "center" else x, y + h + 0.08, label, ha=ha, va="bottom", fontsize=8, color=INK2)


def poisson_glyph(ax, xy, w=0.7, h=0.25, n=9, seed=1, label=None):
    rng = np.random.default_rng(seed)
    x, y = xy
    for t in np.sort(rng.uniform(0, w, n)):
        ax.plot([x + t, x + t], [y, y + h], color=INK2, lw=1.2, zorder=5)
    if label:
        ax.text(x + w / 2, y + h + 0.08, label, ha="center", va="bottom", fontsize=8, color=INK2)


def feed(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>,head_length=5,head_width=3", color=INK2, lw=1.2,
                                 mutation_scale=1.4, zorder=2))


def frame(ax, title, sub, xlim, ylim):
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal")
    ax.set_anchor("NW")
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=INK, pad=18)
    ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=8.5, color=INK2, va="bottom", ha="left")


def nS(ws):
    ws = ws if isinstance(ws, list) else [ws]
    u = list(dict.fromkeys(ws))
    return f"{', '.join(f'{w:g}' for w in u)} nS"


# ------------------------------------------------------------------ motifs

def chain(ax):
    c = cfg("chain")
    con = c["connections"][0]
    node(ax, (0, 0), "A", "E", sub="Slc17a7")
    node(ax, (2.8, 0), "B", "E", sub="Slc17a7")
    synapse(ax, (0, 0), (2.8, 0), "E", label=f"AMPA\n{nS(con['weight_nS'])}", loff=(0, 0.33))
    a = c["nodes"]["A"]["drive"][0]
    step_glyph(ax, (-0.35, 0.95), label=f"step {a['amp_rheo']:g}x rheobase, {a['start_ms']}-{a['stop_ms']} ms")
    feed(ax, (0, 0.9), (0, R + 0.06))
    b = c["nodes"]["B"]["drive"][0]
    ax.text(2.8, 1.03, f"bias {b['amp_rheo']:g}x rheobase", ha="center", va="bottom", fontsize=8, color=INK2)
    feed(ax, (2.8, 0.97), (2.8, R + 0.06))
    frame(ax, "Chain", f"one weight per replica, delay {con['delay_ms']:g} ms", (-1.3, 4.1), (-1.0, 1.9))


def ei_pair(ax):
    c = cfg("ei_pair")
    ei, ie = c["connections"]
    node(ax, (0, 0), "E", "E", sub="Slc17a7")
    node(ax, (2.8, 0), "I", "I", sub="Pvalb")
    synapse(ax, (0, 0), (2.8, 0), "E", rad=-0.3, label=f"AMPA {nS(ei['weight_nS'])}", loff=(0, 0.17))
    synapse(ax, (2.8, 0), (0, 0), "I", rad=-0.3, label=f"GABA$_A$ {nS(ie['weight_nS'])}", loff=(0, -0.17))
    a = c["nodes"]["E"]["drive"][0]
    step_glyph(ax, (-1.25, 0.95), label=f"step {a['amp_rheo']:g}x rheobase")
    feed(ax, (-0.85, 0.9), (-R * 0.7 - 0.04, R * 0.7 + 0.04))
    b = c["nodes"]["I"]["drive"][0]
    ax.text(3.6, 1.03, f"bias {b['amp_rheo']:g}x rheobase", ha="center", va="bottom", fontsize=8, color=INK2)
    feed(ax, (3.5, 0.97), (2.8 + R * 0.7 + 0.04, R * 0.7 + 0.04))
    frame(ax, "Feedback inhibition", "control (0 nS) and inhibited replicas, delay 1.5 ms", (-1.6, 4.4), (-1.0, 1.9))


def ring(ax):
    c = cfg("ring")
    con = c["connections"][0]
    s = 2.0
    pos = {"c1": (0, s), "c2": (s, s), "c3": (s, 0), "c4": (0, 0)}
    for k, xy in pos.items():
        node(ax, xy, k[1], "E")
    order = ["c1", "c2", "c3", "c4", "c1"]
    for a, b in zip(order, order[1:]):
        synapse(ax, pos[a], pos[b], "E", rad=-0.2)  # bows outward
    ax.text(s + R + 0.45, s / 2, f"AMPA\n{nS(con['weight_nS'])}", ha="left", va="center", fontsize=8.5, color=INK)
    k = c["nodes"]["c1"]["drive"][1]
    step_glyph(ax, (-1.6, s + 0.55), t0=0.4, t1=0.6, label=f"kick {k['amp_rheo']:g}x rheobase\n{k['start_ms']}-{k['stop_ms']} ms")
    feed(ax, (-1.05, s + 0.5), (-R * 0.7 - 0.04, s + R * 0.7 + 0.04))
    ax.text(s / 2, -0.75, f"all cells: bias {c['nodes']['c2']['drive'][0]['amp_rheo']:g}x rheobase (Slc17a7)",
            ha="center", va="top", fontsize=8, color=INK2)
    frame(ax, "Excitatory ring", f"one weight per replica, delay {con['delay_ms']:g} ms", (-1.9, 3.7), (-1.1, 3.6))


def trio(ax):
    c = cfg("ring_inh_strong")
    bg = c["background"][0]
    pos = {"i1": (0, 0), "i2": (2.4, 0), "i3": (1.2, 2.08)}
    for k, xy in pos.items():
        node(ax, xy, k[1], "I")
    for a in pos:
        for b in pos:
            if a != b:
                synapse(ax, pos[a], pos[b], "I", rad=0.17, lw=1.8)
    ax.text(0.0, 1.45, f"GABA$_A$\n{nS(c['connections'][0]['weight_nS'])}", ha="right", va="center", fontsize=8.5,
            color=INK)
    poisson_glyph(ax, (2.45, 2.55), label=f"{bg['n_inputs']} Poisson inputs, {bg['rate_hz']:g} Hz x {bg['weight_nS']:g} nS")
    feed(ax, (2.5, 2.5), (1.2 + R * 0.7 + 0.04, 2.08 + R * 0.7 + 0.04))
    ax.text(1.2, -0.75, "each cell: bias + its own Poisson AMPA input (all Pvalb)", ha="center", va="top", fontsize=8,
            color=INK2)
    frame(ax, "Mutual inhibition", "control (0 nS) and inhibited replicas, delay 1.5 ms", (-1.6, 4.4), (-1.1, 3.6))


def legend(fig, y=0.015):
    ax = fig.add_axes([0.05, y, 0.9, 0.07])
    ax.set_xlim(0, 16)
    ax.set_ylim(-0.5, 0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    node(ax, (0.6, 0), "", "E", r=0.2); ax.text(0.95, 0, "excitatory cell", va="center", fontsize=9)
    node(ax, (4.0, 0), "", "I", r=0.2); ax.text(4.35, 0, "fast-spiking interneuron", va="center", fontsize=9)
    synapse(ax, (8.3, 0), (9.5, 0), "E", r=0); ax.text(9.75, 0, "excitatory synapse", va="center", fontsize=9)
    synapse(ax, (12.3, 0), (13.5, 0), "I", r=0); ax.text(13.75, 0, "inhibitory synapse", va="center", fontsize=9)


def motifs():
    fig, axs = plt.subplots(2, 2, figsize=(11, 8.2))
    for f, ax in zip([chain, ei_pair, ring, trio], axs.ravel()):
        f(ax)
    fig.subplots_adjust(left=0.04, right=0.98, top=0.93, bottom=0.12, hspace=0.32, wspace=0.12)
    legend(fig)
    out = HERE / "network_motifs.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(out)


# ------------------------------------------------------------------ balanced network

def balanced():
    c = cfg("balanced")
    pops, cons = c["populations"], {(k["pre"], k["post"]): k for k in c["connections"]}
    z = np.load(RUN / "spikes.npz")
    pre, post, popu = z["pre"], z["post"], z["population"]
    nE = int((popu == 0).sum())

    fig = plt.figure(figsize=(12, 4.6))
    # schematic
    ax = fig.add_axes([0.01, 0.04, 0.39, 0.78])
    pE, pI = (0, 0), (3.4, 0)
    rE, rI = 1.0, 0.62  # not to scale: the labels give the counts
    node(ax, pE, f"E\n{pops['E']['n']}", "E", r=rE)
    node(ax, pI, f"I\n{pops['I']['n']}", "I", r=rI)
    lab = lambda k: f"{cons[k]['receptor'].replace('GABA_A', 'GABA$_A$')}\n{cons[k]['weight_nS']:g} nS"
    synapse(ax, pE, pI, "E", rad=-0.3, r=0, lw=2.2)
    synapse(ax, pI, pE, "I", rad=-0.3, r=0, lw=2.2)
    for p in list(ax.patches)[-2:]:  # redraw edge to edge: the two circles differ in size
        p.remove()
    for (a, b, k, rad, ra, rb) in [(pE, pI, "E", -0.3, rE, rI), (pI, pE, "I", -0.3, rI, rE)]:
        a, b = np.asarray(a, float), np.asarray(b, float)
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([d[1], -d[0]])
        u = lambda v: v / np.linalg.norm(v)
        a2, b2 = a + u(0.5 * d + 1.6 * rad * n) * (ra + 0.05), b - u(0.5 * d - 1.6 * rad * n) * (rb + 0.07)
        style = "-|>,head_length=7,head_width=4.5" if k == "E" else "-[,widthB=4.5,lengthB=0"
        ax.add_patch(FancyArrowPatch(a2, b2, arrowstyle=style, connectionstyle=f"arc3,rad={rad}",
                                     color=E_COL if k == "E" else I_COL, lw=2.2, mutation_scale=1.6))
    bb = dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.9)
    ax.text(1.75, 0.98, lab(("E", "I")), ha="center", va="bottom", fontsize=8.5, bbox=bb)
    ax.text(1.75, -0.98, lab(("I", "E")), ha="center", va="top", fontsize=8.5, bbox=bb)
    loop(ax, pE, rE, "E", "left", label=lab(("E", "E")))
    loop(ax, pI, rI, "I", "right", label=lab(("I", "I")))
    bg = pops["E"]["background"][0]
    for c0, r0 in [(pE, rE), (pI, rI)]:
        poisson_glyph(ax, (c0[0] - 0.35, r0 + 0.55))
        feed(ax, (c0[0], r0 + 0.5), (c0[0], r0 + 0.08))
    ax.text(1.7, 1.95, f"every node: {bg['n_inputs']} Poisson inputs, {bg['rate_hz']:g} Hz x {bg['weight_nS']:g} nS (AMPA)",
            ha="center", va="bottom", fontsize=8, color=INK2)
    ax.text(1.7, -1.75, f"random wiring, p = {cons[('E', 'E')]['p']:g}; weights lognormal (CV {cons[('E', 'E')]['weight_cv']:g});\n"
            f"delays {cons[('E', 'E')]['delay_ms'][0]:g}-{cons[('E', 'E')]['delay_ms'][1]:g} ms; "
            f"{pops['E']['cells']} + {pops['I']['cells']} recorded cells, 10 nodes each", ha="center", fontsize=8,
            color=INK2, va="top")
    ax.set_xlim(-3.0, 6.3)
    ax.set_ylim(-2.5, 2.4)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.text(0.015, 0.855, "Balanced E/I network", fontsize=12.5, fontweight="bold", va="bottom")

    # adjacency of a subset, posts on rows, pres on columns, coloured by presynaptic type
    ax = fig.add_axes([0.43, 0.13, 0.27, 0.7])
    rng = np.random.default_rng(0)
    nI = len(popu) - nE
    k = 200
    keep = np.sort(np.r_[rng.choice(nE, int(k * 0.8), replace=False), nE + rng.choice(nI, int(k * 0.2), replace=False)])
    idx = -np.ones(len(popu), int)
    idx[keep] = np.arange(k)
    m = (idx[pre] >= 0) & (idx[post] >= 0)
    x, y = idx[pre[m]], idx[post[m]]
    isI = popu[pre[m]] == 1
    ax.scatter(x[~isI], y[~isI], s=2.2, color=E_COL, lw=0, label="from E")
    ax.scatter(x[isI], y[isI], s=2.2, color=I_COL, lw=0, label="from I")
    b = int(k * 0.8) - 0.5
    ax.axvline(b, color=GRID, lw=1)
    ax.axhline(b, color=GRID, lw=1)
    ax.set_xlim(-0.5, k - 0.5)
    ax.set_ylim(k - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks([b / 2, b + (k - b) / 2], ["E", "I"])
    ax.set_yticks([b / 2, b + (k - b) / 2], ["E", "I"])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.set_xlabel("presynaptic node")
    ax.set_ylabel("postsynaptic node")
    ax.set_title(f"Who connects to whom ({k} of {len(popu)} nodes)", loc="left", fontsize=10.5, pad=6)

    # in-degree from each population
    ax = fig.add_axes([0.77, 0.13, 0.21, 0.7])
    n = len(popu)
    dE = np.bincount(post[popu[pre] == 0], minlength=n)
    dI = np.bincount(post[popu[pre] == 1], minlength=n)
    bins = np.arange(0, max(dE.max(), dI.max()) + 3, 2)
    ax.hist(dE, bins=bins, color=E_COL, alpha=0.9, rwidth=0.85, label="inputs from E")
    ax.hist(dI, bins=bins, color=I_COL, alpha=0.9, rwidth=0.85, label="inputs from I")
    hE = np.histogram(dE, bins)[0].max()
    hI = np.histogram(dI, bins)[0].max()
    ax.text(np.mean(dE), hE + 6, f"from E\nmean {np.mean(dE):.0f}", ha="center", va="bottom", fontsize=8.5)
    ax.text(np.mean(dI), hI + 6, f"from I\nmean {np.mean(dI):.0f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_ylim(0, max(hE, hI) * 1.45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlabel("synapses onto one node")
    ax.set_ylabel("nodes")
    ax.set_title("Inputs per node (all 800)", loc="left", fontsize=10.5, pad=6)
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")

    out = HERE / "network_balanced.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(out)


if __name__ == "__main__":
    motifs()
    balanced()
