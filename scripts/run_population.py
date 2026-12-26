"""Simulate a large network of recorded cells by population: voltages from the causal simulator, synapses from an ODE.

usage: run_population.py --config configs/network/balanced.yaml [--model DIR] [--out DIR] [--duration MS] [--seed S]
                         [--context TOKENS]

The config gives populations (n nodes, a pool of `cells` recorded cells drawn by `pick`, a drive in multiples of each
cell's rheobase, Poisson background), and random connections between them (population.build). Each recorded cell stands
behind the same number of nodes; every node is its own simulation. Writes to --out (default <runs>/net/<config name>):
spikes.npz (spike times and nodes, voltage and synaptic current of a sample of nodes), cells.csv, nodes.csv,
summary.csv, overview.png, config.yaml.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from patchfm import paths
from patchfm.model.causal import load
from patchfm.network import Background, Network, SpikeDetector, run
from patchfm.network.cells import open_store
from patchfm.network.population import build

RATE = 25_000.0


def node_drive(cfg: dict, built, length: int) -> np.ndarray:
    """External current [N, length] (pA): each node's holding current plus its population's drive (amp_rheo x its
    cell's rheobase, bias_pA, and steps [{start_ms, stop_ms, amp_rheo | amp_pA, fraction}] onto a fraction of nodes)."""
    tab = built.pool.table
    rheo = tab["rheobase_pA"].to_numpy(np.float64)[built.cell]
    d = np.zeros((built.n, length), np.float32)
    d += built.pool.hold_pA[built.cell][:, None]
    rng = np.random.default_rng(int(cfg.get("seed", 0)) + 2)
    ms = lambda t: int(round(t * RATE / 1000))
    for i, nm in enumerate(built.names):
        pc = cfg["populations"][nm]
        nodes = built.nodes(nm)
        base = pc.get("drive", {}) or {}
        d[nodes] += (base.get("amp_rheo", 0.0) * rheo[nodes] + base.get("bias_pA", 0.0))[:, None]
        for st in base.get("steps", []) or []:
            sel = nodes[rng.random(len(nodes)) < st.get("fraction", 1.0)]
            amp = st["amp_pA"] if "amp_pA" in st else st["amp_rheo"] * rheo[sel]
            d[sel, ms(st["start_ms"]):ms(st["stop_ms"])] += np.asarray(amp, np.float32).reshape(-1, 1)
    return d


def summarize(spikes: np.ndarray, built, dur_ms: float, warm_ms: float) -> pd.DataFrame:
    a = int(warm_ms * RATE / 1000)
    rows = []
    for i, nm in enumerate(built.names):
        nodes = built.nodes(nm)
        s = spikes[nodes, a:]
        t_s = (s.shape[1]) / RATE
        counts = s.sum(1)
        cvs = []
        for row in s:
            t = np.flatnonzero(row)
            if len(t) >= 4:
                isi = np.diff(t)
                cvs.append(isi.std() / isi.mean())
        b = int(5 * RATE / 1000)                                  # population rate in 5 ms bins
        pr = s[:, : s.shape[1] // b * b].reshape(len(nodes), -1, b).sum((0, 2)) / len(nodes) / (b / RATE)
        rows.append(dict(population=nm, nodes=len(nodes), rate_hz=counts.mean() / t_s, rate_sd=counts.std() / t_s,
                         active_frac=(counts > 0).mean(), cv_isi_median=np.median(cvs) if cvs else np.nan,
                         pop_rate_cv_5ms=pr.std() / pr.mean() if pr.mean() > 0 else np.nan))
    return pd.DataFrame(rows)


def plot(out: dict, built, path: Path, warm_ms: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    spikes, n = out["spikes"], built.n
    t_ms = spikes.shape[1] * 1000 / RATE
    colors = {nm: c for nm, c in zip(built.names, ["tab:red", "tab:blue", "tab:green", "tab:purple"])}
    fig = plt.figure(figsize=(14, 13))
    gs = fig.add_gridspec(5, 3, height_ratios=[3, 1, 1.4, 1.4, 1.2])
    ax = fig.add_subplot(gs[0, :])
    show = np.arange(n) if n <= 2000 else np.sort(np.random.default_rng(0).choice(n, 2000, replace=False))
    for i, nm in enumerate(built.names):
        sel = show[built.pop[show] == i]
        r, c = np.nonzero(spikes[sel])
        ax.scatter(c * 1000 / RATE, np.searchsorted(show, sel)[r], s=0.3, color=colors[nm], label=nm, linewidths=0)
    ax.set_xlim(0, t_ms), ax.set_ylabel("node"), ax.legend(loc="upper right", markerscale=20, fontsize=8)
    ax.set_title(f"{n} nodes ({', '.join(f'{nm} {len(built.nodes(nm))}' for nm in built.names)}), "
                 f"{len(built.arrays['pre'])} synapses", fontsize=9, loc="left")
    ax = fig.add_subplot(gs[1, :], sharex=ax)
    b = int(2 * RATE / 1000)
    for i, nm in enumerate(built.names):
        s = spikes[built.nodes(nm)]
        pr = s[:, : s.shape[1] // b * b].reshape(s.shape[0], -1, b).sum((0, 2)) / s.shape[0] / (b / RATE)
        ax.plot(np.arange(len(pr)) * 2 + 1, pr, color=colors[nm], lw=0.7)
    ax.axvline(warm_ms, color="k", lw=0.5, ls=":"), ax.set_ylabel("rate (Hz, 2 ms)")
    rec = out["record_rows"]
    for j, key, unit in ((2, "v", "mV"), (3, "i_syn", "pA")):
        ax = fig.add_subplot(gs[j, :], sharex=fig.axes[0])
        for i, nm in enumerate(built.names):
            rows = np.flatnonzero(built.pop[rec] == i)[:3]
            for k, r in enumerate(rows):
                ax.plot(np.arange(out[key].shape[1]) * 1000 / RATE, out[key][r] - (k * 120 if key == "v" else 0),
                        color=colors[nm], lw=0.4, alpha=0.8)
        ax.set_ylabel(f"{key} ({unit})" + (" offset" if key == "v" else ""))
    a = int(warm_ms * RATE / 1000)
    t_s = (spikes.shape[1] - a) / RATE
    for j, (what, xlabel) in enumerate((("rate", "rate (Hz)"), ("cv", "CV of ISI"), ("imax", "max |I| (pA)"))):
        ax = fig.add_subplot(gs[4, j])
        for i, nm in enumerate(built.names):
            nodes = built.nodes(nm)
            if what == "rate":
                x = spikes[nodes, a:].sum(1) / t_s
            elif what == "cv":
                x = []
                for row in spikes[nodes, a:]:
                    t = np.flatnonzero(row)
                    if len(t) >= 4:
                        x.append(np.diff(t).std() / np.diff(t).mean())
                x = np.array(x)
            else:
                x = np.abs(out["i_total"][np.flatnonzero(built.pop[rec] == i)]).max(1)
            if len(x):
                ax.hist(x, bins=30, color=colors[nm], alpha=0.5, label=nm)
        ax.set_xlabel(xlabel, fontsize=8)
    fig.axes[3].set_xlabel("ms")
    fig.tight_layout()
    fig.savefig(path / "overview.png", dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model")
    ap.add_argument("--out")
    ap.add_argument("--duration", type=float, help="ms")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--context", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for key, val in (("model", args.model), ("duration_ms", args.duration), ("seed", args.seed),
                     ("context", args.context)):
        if val is not None:
            cfg[key] = val
    seed, dur_ms = int(cfg.get("seed", 0)), float(cfg.get("duration_ms", 1000.0))
    warm_ms = float(cfg.get("warmup_ms", 100.0))
    out_dir = Path(args.out) if args.out else paths.runs_root() / "net" / Path(args.config).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(out_dir / "config.yaml", "w"), sort_keys=False)
    dev = torch.device(args.device)
    t0 = time.time()

    store = open_store(cfg.get("store", "v1_25k_f16"))
    built = build(store, cfg, seed=seed)
    built.pool.table.to_csv(out_dir / "cells.csv", index=False)
    print(built.pool.table.groupby("population")[["rest_mV", "rheobase_pA", "rin_MOhm", "max_rate_hz", "width_ms"]]
          .median().round(2).to_string(), flush=True)
    print(f"{built.n} nodes, {built.group} per recorded cell, {len(built.arrays['pre'])} synapses "
          f"({time.time() - t0:.0f} s)", flush=True)

    model_dir = Path(cfg.get("model", "cs_v3e/final"))
    model_dir = model_dir if model_dir.is_absolute() else paths.runs_root() / model_dir
    model = load(model_dir, dev)
    p = model.patch
    bg = []
    for nm in built.names:
        for b in cfg["populations"][nm].get("background", []) or []:
            bg.append(Background(b["receptor"], b["rate_hz"], b["weight_nS"], built.nodes(nm).tolist(),
                                 b.get("n_inputs", 1)))
    net = Network(built.n, background=bg, device=dev, patch=p, arrays=built.arrays)
    length = int(round(dur_ms * RATE / 1000)) // p * p
    drive = torch.from_numpy(node_drive(cfg, built, length))

    sim = dict(cfg.get("sim", {}))
    sim.setdefault("history_noise", 0.1)
    gen = torch.Generator(device=dev).manual_seed(seed)
    torch.manual_seed(seed)          # the history noise draws from the global stream, not gen
    cells = torch.from_numpy(built.cell).to(dev)
    stepper = model.stepper(torch.from_numpy(built.pool.support).to(dev),
                            torch.from_numpy(built.pool.ref_mV[built.cell]).to(dev), generator=gen,
                            context=cfg.get("context"), cells=cells, support_chunk=16, **sim)
    spk = cfg.get("spike", {})
    det = SpikeDetector(built.n, spk.get("theta_mV", -10.0), spk.get("rearm_mV", -30.0), device=dev)
    prompt = built.pool.prompt[built.cell]
    pv = torch.from_numpy(prompt[:, :, 1]).to(dev)
    stepper.prime(pv, torch.from_numpy(prompt[:, :, 0]).to(dev))
    det.reset(pv[:, -p:])
    rng = np.random.default_rng(seed + 3)
    rec = np.sort(np.concatenate([rng.choice(built.nodes(nm), min(20, len(built.nodes(nm))), replace=False)
                                  for nm in built.names]))
    if dev.type == "cuda":
        print(f"GPU memory after setup: {torch.cuda.memory_allocated(dev) / 2**30:.2f} GiB", flush=True)
    print(f"simulating {dur_ms:.0f} ms, context {stepper.w} tokens, model {model_dir}", flush=True)
    out = run(net, stepper, drive, pv[:, -1], detector=det, generator=gen, i_clip_pA=cfg.get("i_clip_pA"),
              record_g=False, record_rows=rec, progress_every=int(100 / (1000 * p / RATE)),
              v_drive_max_mV=cfg.get("v_drive_max_mV", -40.0))
    print(f"done: {out['wall_s']:.0f} s, {out['ms_per_patch']:.0f} ms per 1.28 ms patch for {built.n} nodes", flush=True)
    if dev.type == "cuda":
        print(f"GPU peak memory {torch.cuda.max_memory_allocated(dev) / 2**30:.2f} GiB", flush=True)

    summ = summarize(out["spikes"], built, dur_ms, warm_ms)
    summ.to_csv(out_dir / "summary.csv", index=False)
    print(summ.to_string(index=False, float_format=lambda x: f"{x:.2f}"), flush=True)
    nodes, samples = np.nonzero(out["spikes"])
    pd.DataFrame(dict(node=np.arange(built.n), population=np.array(built.names)[built.pop], cell=built.cell,
                      rate_hz=out["spikes"][:, int(warm_ms * RATE / 1000):].sum(1)
                      / ((length - int(warm_ms * RATE / 1000)) / RATE))).to_csv(out_dir / "nodes.csv", index=False)
    np.savez_compressed(out_dir / "spikes.npz", node=nodes.astype(np.int32), t_ms=(samples * 1000 / RATE).astype(
        np.float32), population=built.pop, cell=built.cell, names=np.array(built.names), record_rows=rec,
        v=out["v"].astype(np.float16), i_syn=out["i_syn"].astype(np.float16), duration_ms=length * 1000 / RATE,
        pre=built.arrays["pre"].astype(np.int32), post=built.arrays["post"].astype(np.int32))
    plot(out, built, out_dir, warm_ms)
    print(f"wrote {out_dir} ({time.time() - t0:.0f} s in all)", flush=True)


if __name__ == "__main__":
    main()
