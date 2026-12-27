"""Architecture figures for the blog post: how CausalSim makes a sweep.

    uv run python blog/figures/make_arch_figures.py [--recompute]

Model: F:/runs/cs_v3e/final (as the network figures). Inputs: the frozen test set of the causal test kit
(F:/runs/causal_pilot/testsets/rollc_main_6x4_after10000.pkl: sweeps, each with 8 support windows from the same
cell's OTHER sweeps and a reference spike height). The four cells are 000008 cells given the same 340 pA step.
Simulations are cached in F:/runs/causal_pilot/blog_arch/arch_sims.npz; --recompute redraws them (GPU, ~1 min).

Writes next to this script: arch_overview.png, arch_tokens.png, arch_flow.png, arch_support.png.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
MODEL = Path("F:/runs/cs_v3e/final")
TESTSET = Path("F:/runs/causal_pilot/testsets/rollc_main_6x4_after10000.pkl")
CACHE = Path("F:/runs/causal_pilot/blog_arch/arch_sims.npz")
RATE, P = 25_000, 32                 # samples per second; samples per patch (1.28 ms)
MS = RATE / 1000

# rows of the test set: 000008 cells at +340 pA (identical step, 100-700 ms), chosen by firing pattern
CELLS = [(9, "786", "fast, narrow spikes"), (21, "606", "regular"), (1, "1142", "strongly adapting"),
         (5, "582", "two spikes only")]
MAIN = 2                             # CELLS index of cell 1142: the overview, tokens and flow figures
SIM_MS, DRAWS, SEED = 900, 3, 0

E_COL, I_COL = "#257de0", "#f47230"  # simulated voltage, stimulus
RAMP = ["#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
INK, INK2, GRID, SHADE = "#191919", "#666666", "#d9d9d9", "#f1f1f1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
LW = 0.7


# ------------------------------------------------------------------ helpers (as make_trace_figures.py)

def trace_axis(ax, ylim=None):
    if ylim:
        ax.set_ylim(*ylim)
    ax.axis("off")


def scalebar(ax, ms, mv, y0, x1=None, unit="mV"):
    lo, hi = ax.get_xlim()
    x1 = hi + 0.015 * (hi - lo) + ms if x1 is None else x1
    ax.plot([x1 - ms, x1], [y0, y0], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
    ax.plot([x1, x1], [y0, y0 + mv], color=INK, lw=1.4, solid_capstyle="butt", clip_on=False)
    ax.text(x1 - ms / 2, y0, f"{ms:g} ms", ha="center", va="top", fontsize=8, color=INK2,
            transform=ax.transData)
    ax.text(x1 + 0.008 * (hi - lo), y0 + mv / 2, f"{mv:g} {unit}", ha="left", va="center", fontsize=8, color=INK2)


def title(fig, text, sub):
    fig.text(0.015, 0.985, text, fontsize=13, fontweight="bold", va="top")
    fig.text(0.015, 0.935, sub, fontsize=9, color=INK2, va="top")


def save(fig, name):
    out = HERE / name
    fig.savefig(out, dpi=200, facecolor="white", bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    print(out)


def spikes(v):
    from patchfm.model.metrics import dvdt_spikes
    return dvdt_spikes(np.asarray(v, np.float64), float(RATE))[1]


def onset(v, peak, rise=20.0):
    """The first sample of the upstroke of the spike peaking at `peak`: walking back while dV/dt > `rise` mV/ms."""
    dv = np.diff(v) * MS
    k = peak
    while k > 1 and dv[k - 1] > rise:
        k -= 1
    return k


def half_width(v, peak):
    """Width (ms) at half height between the voltage 1 ms before the peak and the peak."""
    seg = v[peak - int(2 * MS):peak + int(4 * MS)]
    half = (v[peak] + v[peak - int(MS)]) / 2
    return (seg > half).sum() / MS


# ------------------------------------------------------------------ simulations (GPU)

def integrate_states(m, x, ctx, steps=16, clip=6.5):
    """CausalSim._integrate (Heun), keeping the state after every step: [steps + 1] patches' changes from their anchor
    (model units). The last is what _integrate returns."""
    import torch
    from patchfm.model.causal import decode
    c, bound = m.config, m._bound(clip)

    def v_at(x, t):
        v = m.head(x, torch.full(x.shape[:1], t, device=x.device), ctx)
        return ((x + (1 - t) * v).clamp(-bound, bound) - x) / (1 - t)

    times = [(i / steps) ** c["grid_power"] for i in range(steps + 1)]
    states = [x.clone()]
    for i, (t, t_next) in enumerate(zip(times, times[1:])):
        dt = t_next - t
        v = v_at(x, t)
        if i < steps - 1:
            v = (v + v_at(x + dt * v, t_next)) / 2
        x = x + dt * v
        states.append(x.clone())
    states[-1] = states[-1].clamp(-bound, bound)
    return [decode(s, c["scale"], c["linear_scale"]) for s in states]


def flow_draws(m, Z, j, t_patch, k, seed):
    """k draws of patch t_patch of recorded sweep j, given the recorded voltage before it: every sampler state, mV."""
    import torch
    x = Z["sw"][j]
    stim, volt = torch.from_numpy(x[:, 0].astype(np.float32)), torch.from_numpy(x[:, 1].astype(np.float32))
    sup = torch.from_numpy(Z["sup_w"][j].astype(np.float32))[None].repeat(k, 1, 1, 1).cuda()
    ref = torch.full((k,), float(Z["ref"][j])).cuda()
    g = torch.Generator(device="cuda").manual_seed(seed)
    st = m.stepper(sup, ref, graph=False, history_noise=0.0, generator=g)
    st.prime(volt[None, :t_patch * P].repeat(k, 1).cuda(), stim[None, :t_patch * P].repeat(k, 1).cuda())
    rec = {}

    def draw(x0, ctx):
        rec["states"] = integrate_states(m, x0, ctx)
        ref_out = m._integrate(x0, ctx, 16, "heun", m._bound(6.5))      # check: the same as the model's own sampler
        assert torch.allclose(ref_out, rec["states"][-1], atol=1e-5), "integrate_states differs from _integrate"
        return rec["states"][-1]

    st.draw = draw
    anchor, gain = st.prev[:, 0, -1:].clone(), st.g
    out = st.step(stim[None, t_patch * P:(t_patch + 1) * P].repeat(k, 1).cuda())
    states = torch.stack([m.unstretch(m._mV(anchor + s), gain) for s in rec["states"]])     # [steps+1, k, P]
    assert torch.allclose(states[-1], out, atol=1e-4)
    return states.cpu().numpy()


def compute(Z):
    import torch
    from patchfm.model.causal import load
    torch.manual_seed(SEED)
    m = load(MODEL, "cuda").eval()
    n = int(SIM_MS * MS)
    stim = Z["sw"][CELLS[0][0]][:n, 0].astype(np.float32)
    for j, _, _ in CELLS:     # the stimulus really is the same for every cell
        assert np.abs(Z["sw"][j][:n, 0] - stim).max() < 1.0, j
    rows = [j for j, _, _ in CELLS for _ in range(DRAWS)]
    g = torch.Generator(device="cuda").manual_seed(SEED)
    sim = m.simulate(torch.from_numpy(np.tile(stim, (len(rows), 1))).cuda(),
                     torch.from_numpy(Z["sup_w"][rows].astype(np.float32)).cuda(),
                     torch.from_numpy(Z["ref"][rows].astype(np.float32)).cuda(),
                     None, generator=g, history_noise=0.1).cpu().numpy()       # from nothing: no recorded prompt
    out = dict(stim=stim, sim=sim.reshape(len(CELLS), DRAWS, n))

    # flow figure: cell 1142's recorded sweep, between its 2nd and 3rd spikes, and where its 3rd spike starts
    v = Z["sw"][CELLS[MAIN][0]][:, 1].astype(np.float64)
    pk = spikes(v)
    on3 = onset(v, pk[2])
    quiet = (pk[1] + on3) // 2 // P
    cands = [on3 // P - 1, on3 // P]
    out["flow_quiet"] = flow_draws(m, Z, CELLS[MAIN][0], quiet, 24, SEED)
    out["flow_t"] = np.array([quiet] + cands)
    for i, t in enumerate(cands):
        s = flow_draws(m, Z, CELLS[MAIN][0], t, 24, SEED + 1)
        out[f"flow_spike{i}"] = s
        print(f"patch {t}: draws above -20 mV at the end {np.mean(s[-1].max(1) > -20):.2f}; recorded max "
              f"{v[t * P:(t + 1) * P].max():.1f} mV")
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE, **out)
    print("cached", CACHE)


# ------------------------------------------------------------------ figure 1: overview

def box(ax, x, y, w, h, text, sub=None, fc="#f6f6f6"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=fc, ec=INK2, lw=0.9))
    ax.text(x + w / 2, y + h - 0.035, text, ha="center", va="top", fontsize=10.5, fontweight="bold")
    if sub:
        ax.text(x + w / 2, y + h - 0.085, sub, ha="center", va="top", fontsize=8.3, color=INK2, linespacing=1.35)


def arrow(ax, pts, color=INK2, lw=1.1):
    pts = np.asarray(pts, float)
    if len(pts) > 2:
        ax.plot(pts[:-1, 0], pts[:-1, 1], color=color, lw=lw, solid_capstyle="butt")
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>,head_length=0.5,head_width=0.25", color=color, lw=lw,
                                shrinkA=0, shrinkB=0))


def overview(Z, S):
    j = CELLS[MAIN][0]
    sim = S["sim"][MAIN, 0]
    t = np.arange(len(sim)) / MS
    now = 430.0                                  # ms drawn so far, in the picture
    fig = plt.figure(figsize=(12.5, 5.6))
    title(fig, "How the model makes a sweep",
          "One 1.28 ms patch at a time, from rest. Each patch is drawn from noise, then fed back in as the voltage "
          "for the next. Which cell it is comes only from that cell's other sweeps.")
    ov = fig.add_axes([0, 0, 1, 1], zorder=0)
    ov.set_xlim(0, 1), ov.set_ylim(0, 1), ov.axis("off")

    # inputs: stimulus, and the support (three of its eight windows)
    ov.text(0.03, 0.83, "Stimulus", fontsize=10.5, fontweight="bold")
    ov.text(0.03, 0.795, "any current, known ahead", fontsize=8.3, color=INK2)
    a = fig.add_axes([0.03, 0.66, 0.19, 0.11])
    a.plot(t, S["stim"], color=I_COL, lw=1.2)
    trace_axis(a, (-60, 400))
    a.set_xlim(0, t[-1])
    ov.text(0.03, 0.52, "The cell's other sweeps", fontsize=10.5, fontweight="bold")
    ov.text(0.03, 0.485, "8 windows of 328 ms, never the sweep\nbeing simulated", fontsize=8.3, color=INK2, va="top")
    sup = Z["sup_w"][j]
    order = np.argsort([-np.ptp(w[:, 1]) for w in sup])[:3]
    for q, k in enumerate(order):
        a = fig.add_axes([0.03 + 0.012 * q, 0.30 - 0.075 * q, 0.18, 0.075], zorder=1 + q)
        w = sup[k]
        a.plot(np.arange(len(w)) / MS, w[:, 1], color=INK2, lw=0.5)
        a.patch.set_alpha(1), a.patch.set_facecolor("white")
        a.set_xticks([]), a.set_yticks([])
        for s in a.spines.values():
            s.set_color(GRID)
    # boxes
    box(ov, 0.33, 0.12, 0.22, 0.25, "Support encoder",
        "reads the other sweeps:\na memory to attend to,\none cell vector, and the\ncell's typical spike height")
    box(ov, 0.30, 0.50, 0.28, 0.36, "Causal transformer",
        "8 layers, 25M parameters in all\nsees only the past: 1,024 tokens (1.3 s)")
    box(ov, 0.645, 0.56, 0.12, 0.24, "Flow head", "noise to patch\nin 16 steps")
    # tokens inside the transformer: stimulus patch t over voltage patch t-1
    nt, tw, gap, x0, y0, th = 11, 0.018, 0.0055, 0.322, 0.545, 0.075
    for i in range(nt):
        x = x0 + i * (tw + gap)
        last = i == nt - 1
        ov.add_patch(Rectangle((x, y0 + th / 2), tw, th / 2, fc=I_COL, alpha=0.9 if last else 0.35, lw=0))
        ov.add_patch(Rectangle((x, y0), tw, th / 2, fc=E_COL, alpha=0.9 if last else 0.35, lw=0))
    ov.text(x0, y0 - 0.012, "tokens: stimulus patch t  +  voltage patch t-1", fontsize=7.8, color=INK2, va="top")
    xl = x0 + (nt - 1) * (tw + gap) + tw
    ov.text(xl + 0.004, y0 + th + 0.005, "t", fontsize=8.5, fontweight="bold", ha="right", va="bottom")
    # arrows
    arrow(ov, [(0.225, 0.715), (0.30, 0.715)])                         # stimulus -> transformer
    arrow(ov, [(0.23, 0.245), (0.33, 0.245)])                          # support -> encoder
    arrow(ov, [(0.44, 0.37), (0.44, 0.50)])                            # encoder -> transformer
    ov.text(0.448, 0.435, "cross-attention\nin every layer", fontsize=8, color=INK2, va="center")
    arrow(ov, [(0.58, 0.68), (0.645, 0.68)])                           # transformer -> head
    ov.text(0.6125, 0.695, "token t", fontsize=8, color=INK2, ha="center", va="bottom")
    arrow(ov, [(0.765, 0.68), (0.80, 0.68)])                           # head -> output
    # output: the sweep so far, newest patch marked
    ov.text(0.81, 0.83, "Simulated voltage", fontsize=10.5, fontweight="bold")
    ov.text(0.81, 0.795, "patch t, added to the sweep so far", fontsize=8.3, color=INK2)
    a = fig.add_axes([0.81, 0.58, 0.17, 0.2])
    k = int(now * MS)
    a.plot(t[:k], sim[:k], color=E_COL, lw=0.6)
    a.axvline(now, color=INK2, lw=0.6, ls=(0, (2, 2)))
    trace_axis(a, (-95, 60))
    a.set_xlim(0, t[-1])
    scalebar(a, 100, 40, -90, x1=t[-1])
    # feedback: the new patch becomes the voltage half of the next token
    arrow(ov, [(0.895, 0.565), (0.895, 0.44), (0.60, 0.44), (0.60, 0.53), (0.572, 0.53)], color=E_COL, lw=1.3)
    ov.text(0.75, 0.425, "fed back: patch t becomes the voltage of token t+1", fontsize=8.3, color=E_COL,
            ha="center", va="top")
    save(fig, "arch_overview.png")


# ------------------------------------------------------------------ figure 2: tokens and patches

def tokens(Z):
    j = CELLS[MAIN][0]
    x = Z["sw"][j]
    stim, v = x[:, 0], x[:, 1].astype(np.float64)
    t = np.arange(len(v)) / MS
    pk = spikes(v)
    tp = onset(v, pk[0]) // P                     # token t: the patch where the first spike starts
    a0, a1 = (tp - 8) * P, (tp + 5) * P           # the zoom: 13 patches
    fig = plt.figure(figsize=(12, 6.6))
    title(fig, "Tokens are 1.28 ms patches",
          "Token t holds the stimulus of patch t and the voltage of patch t-1. From it, and every token before it, "
          "the model draws the voltage of patch t.")
    # whole sweep
    av = fig.add_axes([0.06, 0.60, 0.88, 0.24])
    ai = fig.add_axes([0.06, 0.535, 0.88, 0.055], sharex=av)
    av.plot(t, v, color=INK, lw=LW)
    ai.plot(t, stim, color=I_COL, lw=1.1)
    for a in (av, ai):
        a.axvspan(a0 / MS, a1 / MS, color=SHADE, zorder=0, lw=0)
    trace_axis(av, (-95, 60)), trace_axis(ai, (-50, 400))
    av.set_xlim(0, t[-1])
    av.text(a0 / MS - 6, -55, "zoomed below", fontsize=8, color=INK2, ha="right", va="bottom")
    av.annotate("", xy=(t[-1], 70), xytext=(0, 70), annotation_clip=False,
                arrowprops=dict(arrowstyle="<->", color=INK2, lw=0.9, shrinkA=0, shrinkB=0))
    av.text(t[-1] / 2, 73, "all in the context: the model sees the last 1,024 tokens (1.31 s); "
            "in longer sweeps the window slides", fontsize=8, color=INK2, ha="center", va="bottom")
    scalebar(av, 100, 40, -90)
    ai.text(-8, 170, "340 pA", fontsize=8, color=I_COL, ha="right", va="center")

    # zoom
    zv = fig.add_axes([0.06, 0.14, 0.62, 0.30])
    zi = fig.add_axes([0.06, 0.05, 0.62, 0.07], sharex=zv)
    tz = np.arange(a0, a1) / MS
    for q in range(tp - 8, tp + 6):
        for a in (zv, zi):
            a.axvline(q * P / MS, color=GRID, lw=0.7, zorder=0)
    lo, hi = (tp - 1) * P / MS, tp * P / MS
    zv.axvspan(lo, hi, color=E_COL, alpha=0.18, lw=0, zorder=0)
    zi.axvspan(hi, hi + P / MS, color=I_COL, alpha=0.25, lw=0, zorder=0)
    zv.add_patch(Rectangle((hi, -91), P / MS, 145, fill=False, ec=INK, lw=1.0, ls=(0, (3, 2))))
    zv.plot(tz[:(tp * P - a0)], v[a0:tp * P], color=INK, lw=1.3)
    zv.plot(tz[(tp * P - a0) - 1:], v[tp * P - 1:a1], color=INK, lw=1.3, alpha=0.25)
    zi.plot(tz, stim[a0:a1], color=I_COL, lw=1.3)
    trace_axis(zv, (-93, 56)), trace_axis(zi, (-50, 400))
    zv.set_xlim(a0 / MS, a1 / MS)
    scalebar(zv, 2, 20, -88, x1=a1 / MS)
    zv.text((lo + hi) / 2, 58, "voltage\npatch t-1", fontsize=8, color=E_COL, ha="center", va="bottom")
    zv.text(hi + P / MS / 2, 58, "patch t:\nto draw", fontsize=8, color=INK, ha="center", va="bottom")
    zi.text(hi + P / MS / 2, -60, "stimulus patch t", fontsize=8, color=I_COL, ha="center", va="top")
    zv.text(a0 / MS, 58, "grey lines: patch boundaries, every 32 samples", fontsize=8, color=INK2, va="bottom")

    # the token, drawn as two halves, and what it predicts
    ov = fig.add_axes([0.72, 0.05, 0.27, 0.40])
    ov.set_xlim(0, 1), ov.set_ylim(0, 1), ov.axis("off")
    ov.add_patch(Rectangle((0.05, 0.55), 0.38, 0.14, fc=I_COL, alpha=0.3, ec=I_COL))
    ov.add_patch(Rectangle((0.05, 0.41), 0.38, 0.14, fc=E_COL, alpha=0.22, ec=E_COL))
    ov.text(0.24, 0.62, "stimulus patch t", ha="center", va="center", fontsize=8.5)
    ov.text(0.24, 0.48, "voltage patch t-1", ha="center", va="center", fontsize=8.5)
    ov.text(0.24, 0.73, "token t", ha="center", va="bottom", fontsize=10, fontweight="bold")
    ov.annotate("", xy=(0.60, 0.55), xytext=(0.45, 0.55),
                arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.1, shrinkA=0, shrinkB=0))
    ov.add_patch(Rectangle((0.62, 0.47), 0.33, 0.16, fill=False, ec=INK, lw=1.0, ls=(0, (3, 2))))
    ov.text(0.785, 0.55, "voltage patch t", ha="center", va="center", fontsize=8.5)
    ov.text(0.05, 0.30, "The current is known ahead, so the model sees this\npatch's stimulus. The voltage it "
            "has only up to\nthe end of the last patch: the one it drew itself.", fontsize=8, color=INK2,
            va="top", linespacing=1.4)
    save(fig, "arch_tokens.png")


# ------------------------------------------------------------------ figure 3: the flow head

def flow(Z, S):
    j = CELLS[MAIN][0]
    v = Z["sw"][j][:, 1].astype(np.float64)
    ts = S["flow_t"]
    cols = [("Between spikes", S["flow_quiet"], ts[0], "the draws agree"),
            ("One patch before a spike", S["flow_spike0"], ts[1], None),
            ("Where the spike starts", S["flow_spike1"], ts[2], None)]
    show = [0, 4, 8, 12, 16]
    fig = plt.figure(figsize=(13, 7.4))
    title(fig, "Each patch is drawn from noise",
          "The flow head turns noise into a patch in 16 steps. Here, 24 draws of one patch (blue), each given the "
          "same recorded voltage before it (black), at five of the 16 steps.")
    hist = P
    for c, (name, st, tp, note) in enumerate(cols):
        th = (np.arange(tp * P - hist, tp * P) - tp * P) / MS
        tn = np.arange(1, P + 1) / MS
        rec = v[tp * P:(tp + 1) * P]
        seen = np.r_[v[tp * P - hist:(tp + 1) * P], st.ravel()]
        lo, hi = seen.min(), seen.max()
        pad = max(1.0, 0.08 * (hi - lo))
        lo, hi = lo - pad, hi + pad
        n_up = int((st[-1].max(1) > -20).sum())
        for r, s in enumerate(show):
            a = fig.add_axes([0.11 + c * 0.30, 0.70 - r * 0.14, 0.25, 0.12])
            a.axvspan(0, P / MS, color=SHADE, lw=0, zorder=0)
            a.plot(th, v[tp * P - hist:tp * P], color=INK, lw=1.4)
            for d in st[s]:
                a.plot(np.r_[th[-1], tn], np.r_[v[tp * P - 1], d], color=E_COL, lw=0.7, alpha=0.45)
            if s == show[-1]:
                a.plot(np.r_[th[-1], tn], np.r_[v[tp * P - 1], rec], color=INK, lw=1.1, ls=(0, (3, 2)))
            a.set_ylim(lo, hi), a.set_xlim(th[0], tn[-1] + 0.03)
            a.axis("off")
            if c == 0:
                lab = {0: "start: noise", 16: "step 16: drawn"}.get(s, f"step {s}")
                a.text(-0.04, 0.5, lab, transform=a.transAxes, ha="right", va="center", fontsize=9,
                       fontweight="bold" if s in (0, 16) else "normal")
            if r == 0:
                a.text(0.0, 1.30, name, transform=a.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
                a.text(P / MS / 2, 1.04, "patch being drawn", transform=a.get_xaxis_transform(), fontsize=8,
                       color=INK2, ha="center", va="bottom")
            if s == show[-1]:
                txt = "dashed: what the cell did\n" + (note or f"{n_up} of 24 draws start a spike")
                a.text(1.0, -0.10, txt, transform=a.transAxes, fontsize=8, color=INK2, ha="right", va="top")
                bar = 2 if hi - lo < 8 else (10 if hi - lo < 40 else 40)
                scalebar(a, 0.5, bar, lo, x1=th[0] + 0.5)
    save(fig, "arch_flow.png")


# ------------------------------------------------------------------ figure 4: identity from the support

def support(Z, S):
    n = int(SIM_MS * MS)
    t = np.arange(n) / MS
    fig = plt.figure(figsize=(12, 7.4))
    title(fig, "The cell comes from its other sweeps",
          "The same 340 pA step, recorded in four cells of one dataset (left), and simulated from nothing but "
          "each cell's other sweeps (right).\nThe stimulus is identical, so the other sweeps are all that differ: "
          "give one cell's sweeps to another and the simulation follows them.")
    top, h = 0.78, 0.15
    for c, name in enumerate(["Recorded", "Simulated"]):
        a = fig.add_axes([0.20 + c * 0.40, top + 0.02, 0.36, 0.05])
        a.plot(t, S["stim"], color=I_COL, lw=1.1)
        trace_axis(a, (-50, 400)), a.set_xlim(0, t[-1])
        a.text(0, 1.25, name, transform=a.transAxes, fontsize=11, fontweight="bold", va="bottom")
        if c == 0:
            a.text(-8, 170, "340 pA", fontsize=8, color=I_COL, ha="right", va="center")
    for r, (j, cell, pattern) in enumerate(CELLS):
        y = top - (r + 1) * h - 0.005
        rec = Z["sw"][j][:n, 1]
        sims = S["sim"][r]
        ns = [len(spikes(s)) for s in sims]
        fig.text(0.185, y + h * 0.55, pattern, ha="right", va="center", fontsize=10, fontweight="bold")
        fig.text(0.185, y + h * 0.30, f"cell {cell}", ha="right", va="center", fontsize=8, color=INK2)
        for c, (trace, col, txt) in enumerate([
                (rec, INK, f"{len(spikes(rec))} spikes"),
                (sims[0], E_COL, f"{ns[0]} spikes (other draws: {ns[1]}, {ns[2]})")]):
            a = fig.add_axes([0.20 + c * 0.40, y, 0.36, h * 0.9])
            a.plot(t, trace, color=col, lw=0.6)
            trace_axis(a, (-100, 60)), a.set_xlim(0, t[-1])
            a.text(1.0, 1.04, txt, transform=a.transAxes, ha="right", va="bottom", fontsize=8, color=INK2)
            if r == len(CELLS) - 1 and c == 1:
                scalebar(a, 100, 40, -98, x1=t[-1] + 60)
    hw = [half_width(Z["sw"][j][:, 1].astype(np.float64), spikes(Z["sw"][j][:, 1])[0]) for j, _, _ in CELLS]
    fig.text(0.20, 0.12, "First-spike half-widths, recorded: " + ", ".join(f"{w:.2f}" for w in hw) + " ms. "
             "Simulations start with no recorded voltage at all; the model makes the rest before the step itself.",
             fontsize=8, color=INK2)
    save(fig, "arch_support.png")


def main():
    Z = pd.read_pickle(TESTSET)
    if "--recompute" in sys.argv or not CACHE.exists():
        compute(Z)
    S = dict(np.load(CACHE))
    overview(Z, S)
    tokens(Z)
    flow(Z, S)
    support(Z, S)


if __name__ == "__main__":
    main()
