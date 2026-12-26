"""Simulate a small network of recorded cells: voltages from the causal simulator, synaptic currents from an ODE.

usage: run_network.py --config configs/network/chain.yaml [--model DIR] [--out DIR] [--replicas N] [--duration MS]
                      [--seed S] [--device cuda]

The config names the nodes (each a recorded cell: a cell_uid, or filters to draw one), their drive (steps, noise; the
cell's own holding current is always added), the connections (receptor, weight in nS, delay in ms; a weight may be a
list, one value per replica) and Poisson background. Writes to --out (default <runs>/net/<config name>):
net.npz (v, i_syn, i_total, spikes, g, t_ms), cells.csv, summary.csv, traces.png, currents.png, config.yaml.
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
from patchfm.network import Background, Connection, Network, SpikeDetector, run, spike_times_ms
from patchfm.network.cells import load_cells, open_store

RATE = 25_000.0


def per_replica(x, replicas: int) -> np.ndarray:
    a = np.asarray(x, np.float64)
    a = np.broadcast_to(a, (replicas,)) if a.ndim == 0 else a
    if len(a) != replicas:
        raise ValueError(f"{len(a)} values for {replicas} replicas: {x}")
    return a


def build_drive(cfg: dict, names: list[str], table: pd.DataFrame, hold: np.ndarray, replicas: int, length: int,
                rng: np.random.Generator) -> np.ndarray:
    """External current [rows, length] (pA): each cell's holding current plus its config's drive."""
    n = len(names)
    d = np.zeros((n * replicas, length), np.float32)
    ms = lambda t: int(round(t * RATE / 1000))
    for i, name in enumerate(names):
        node = cfg["nodes"][name] or {}
        rheo = float(table.loc[i, "rheobase_pA"])
        for r in range(replicas):
            d[r * n + i] += hold[i] + float(per_replica(node.get("bias_pA", 0.0), replicas)[r])
        for item in node.get("drive", []) or []:
            if "amp_rheo" in item and not np.isfinite(rheo):
                raise ValueError(f"node {name}: amp_rheo but the cell's rheobase is unknown")
            amps = per_replica(item["amp_pA"] if "amp_pA" in item else item.get("amp_rheo", 0.0), replicas)
            amps = amps if "amp_pA" in item else amps * rheo
            a, b = ms(item.get("start_ms", 0.0)), ms(item.get("stop_ms", 1000 * length / RATE))
            for r in range(replicas):
                row = r * n + i
                if item.get("kind", "step") == "step":
                    d[row, a:b] += amps[r]
                elif item["kind"] == "ou":                    # Ornstein-Uhlenbeck noise of sd sd_pA, around amp
                    tau = item.get("tau_ms", 5.0) * RATE / 1000
                    x, k = 0.0, np.exp(-1 / tau)
                    eps = rng.standard_normal(b - a) * item["sd_pA"] * np.sqrt(1 - k * k)
                    ou = np.empty(b - a, np.float32)
                    for j in range(b - a):
                        x = k * x + eps[j]
                        ou[j] = x
                    d[row, a:b] += amps[r] + ou
                else:
                    raise ValueError(f"unknown drive kind {item['kind']!r}")
    return d


def replica_labels(cfg: dict, replicas: int) -> list[str]:
    parts = [[] for _ in range(replicas)]
    for c in cfg.get("connections", []) or []:
        if np.ndim(c["weight_nS"]):
            for r, w in enumerate(c["weight_nS"]):
                parts[r].append(f"{c['pre']}>{c['post']} {c['receptor']} {w:g} nS")
    for name, node in cfg["nodes"].items():
        for item in (node or {}).get("drive", []) or []:
            for key in ("amp_pA", "amp_rheo"):
                if np.ndim(item.get(key, 0)):
                    for r, a in enumerate(item[key]):
                        parts[r].append(f"{name} {a:g}{' x rheo' if key == 'amp_rheo' else ' pA'}")
    return [f"r{r}" + (": " + ", ".join(p) if p else "") for r, p in enumerate(parts)]


def summarize(out: dict, names: list[str], replicas: int, labels: list[str], dur_ms: float) -> pd.DataFrame:
    n = len(names)
    times = spike_times_ms(out["spikes"], RATE)
    rows = []
    for r in range(replicas):
        for i, name in enumerate(names):
            k = r * n + i
            t = times[k]
            rows.append(dict(replica=r, label=labels[r], node=name, spikes=len(t), rate_hz=len(t) / dur_ms * 1000,
                             first_ms=t[0] if len(t) else np.nan, max_abs_i_syn_pA=np.abs(out["i_syn"][k]).max(),
                             max_abs_i_total_pA=np.abs(out["i_total"][k]).max(), min_mV=out["v"][k].min(),
                             max_mV=out["v"][k].max()))
    return pd.DataFrame(rows)


def plot(out: dict, names: list[str], replicas: int, labels: list[str], table: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n, t = len(names), np.arange(out["v"].shape[1]) * 1000 / RATE
    colors = plt.get_cmap("tab10")(np.arange(n) % 10)
    show = min(replicas, 6)
    off = 130.0
    for kind, key, unit, step in (("traces", "v", "mV", off), ("currents", "i_syn", "pA", None)):
        fig, axes = plt.subplots(n + (kind == "traces"), 1, figsize=(13, 2.0 + 1.6 * show * 0.5 * (n + 1)),
                                 sharex=True, squeeze=False)
        axes = axes[:, 0]
        for i, name in enumerate(names):
            ax = axes[i]
            ys = [out[key][r * n + i] for r in range(show)]
            sp = step or max(1.0, 1.2 * max(np.ptp(y) for y in ys))
            for r, y in enumerate(ys):
                ax.plot(t, y - r * sp, color=colors[i], lw=0.5)
                ax.text(t[-1], -r * sp + (y[-1] if kind == "traces" else 0), f" r{r}", fontsize=7, va="center")
            meta = table.loc[i]
            ax.set_title(f"{name}: {meta['dandiset_id']} {str(meta['genotype'] or meta['species'])[:40]} "
                         f"(rheobase {meta['rheobase_pA']:.0f} pA, {meta['width_ms']:.2f} ms spikes)", fontsize=8,
                         loc="left")
            ax.set_ylabel(f"{unit} (r offset)")
            ax.spines[["top", "right"]].set_visible(False)
        if kind == "traces":
            ax = axes[-1]
            times = spike_times_ms(out["spikes"], RATE)
            for r in range(replicas):
                for i in range(n):
                    ax.vlines(times[r * n + i], r * (n + 1) + i, r * (n + 1) + i + 0.8, color=colors[i], lw=0.8)
            ax.set_yticks([r * (n + 1) + n / 2 for r in range(replicas)], [f"r{r}" for r in range(replicas)])
            ax.set_title("spikes (one row per node, grouped by replica)", fontsize=8, loc="left")
        axes[-1].set_xlabel("ms")
        fig.suptitle("\n".join(labels[:show]), fontsize=7, x=0.01, ha="left")
        fig.tight_layout()
        fig.savefig(path / f"{kind}.png", dpi=130)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--model")
    ap.add_argument("--out")
    ap.add_argument("--replicas", type=int)
    ap.add_argument("--duration", type=float, help="ms")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    for key, val in (("model", args.model), ("replicas", args.replicas), ("duration_ms", args.duration),
                     ("seed", args.seed)):
        if val is not None:
            cfg[key] = val
    seed, replicas = int(cfg.get("seed", 0)), int(cfg.get("replicas", 1))
    dur_ms = float(cfg.get("duration_ms", 1000.0))
    out_dir = Path(args.out) if args.out else paths.runs_root() / "net" / Path(args.config).stem
    out_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy(args.config, out_dir / "config.yaml")
    dev = torch.device(args.device)

    names = list(cfg["nodes"])
    store = open_store(cfg.get("store", "v1_25k_f16"))
    picks = [(cfg["nodes"][nm] or {}).get("pick", {}) for nm in names]
    cells = load_cells(store, picks, k=int(cfg.get("support", 8)), seed=seed, ref_current_pA=cfg.get("ref_current_pA"))
    cells.table.insert(0, "node", names)
    cells.table.to_csv(out_dir / "cells.csv", index=False)
    print(cells.table[["node", "dandiset_id", "genotype", "rest_mV", "rheobase_pA", "rin_MOhm", "max_rate_hz",
                       "width_ms", "ref_mV"]].to_string(index=False), flush=True)

    model_dir = Path(cfg.get("model", "cs_v3e/final"))
    model_dir = model_dir if model_dir.is_absolute() else paths.runs_root() / model_dir
    model = load(model_dir, dev)
    p = model.patch
    idx = {nm: i for i, nm in enumerate(names)}
    conns = [Connection(idx[c["pre"]], idx[c["post"]], c["receptor"], c["weight_nS"], c.get("delay_ms", 1.5))
             for c in cfg.get("connections", []) or []]
    bg = [Background(b["receptor"], b["rate_hz"], b["weight_nS"], None if b.get("node") is None else idx[b["node"]],
                     b.get("n_inputs", 1)) for b in cfg.get("background", []) or []]
    net = Network(len(names), conns, replicas=replicas, background=bg, device=dev, patch=p)
    length = int(round(dur_ms * RATE / 1000)) // p * p
    rng = np.random.default_rng(seed)
    drive = build_drive(cfg, names, cells.table, cells.hold_pA, replicas, length, rng)

    rows = cells.tile(replicas)
    sim = dict(cfg.get("sim", {}))
    sim.setdefault("history_noise", 0.1)
    gen = torch.Generator(device=dev).manual_seed(seed)
    torch.manual_seed(seed)          # the history noise draws from the global stream, not gen
    t0 = time.time()
    stepper = model.stepper(torch.from_numpy(rows.support).to(dev), torch.from_numpy(rows.ref_mV).to(dev),
                            generator=gen, **sim)
    spk = cfg.get("spike", {})
    det = SpikeDetector(net.rows, spk.get("theta_mV", -10.0), spk.get("rearm_mV", -30.0), device=dev)
    if cfg.get("prompt", True):
        pv = torch.from_numpy(rows.prompt[:, :, 1]).to(dev)
        stepper.prime(pv, torch.from_numpy(rows.prompt[:, :, 0]).to(dev))
        v0 = pv[:, -1]
        det.reset(pv[:, -p:])
    else:
        v0 = torch.from_numpy(rows.table["rest_mV"].to_numpy(np.float32)).to(dev)
    print(f"{len(names)} nodes x {replicas} replicas, {dur_ms:.0f} ms, {len(conns)} connections, model {model_dir}",
          flush=True)
    out = run(net, stepper, torch.from_numpy(drive), v0, detector=det, generator=gen, i_clip_pA=cfg.get("i_clip_pA"),
              progress_every=int(200 / (1000 * p / RATE)), v_drive_max_mV=cfg.get("v_drive_max_mV"))
    print(f"done in {time.time() - t0:.0f} s ({out['ms_per_patch']:.1f} ms per 1.28 ms patch for {net.rows} cells)",
          flush=True)

    labels = replica_labels(cfg, replicas)
    summ = summarize(out, names, replicas, labels, dur_ms)
    summ.to_csv(out_dir / "summary.csv", index=False)
    print(summ.drop(columns=["label"]).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    np.savez_compressed(out_dir / "net.npz", v=out["v"].astype(np.float32), i_syn=out["i_syn"].astype(np.float32),
                        i_total=out["i_total"].astype(np.float32), spikes=out["spikes"],
                        g=out["g"].astype(np.float16), receptors=out["receptors"], nodes=np.array(names),
                        replicas=replicas, t_ms=np.arange(length) * 1000 / RATE, labels=np.array(labels))
    plot(out, names, replicas, labels, cells.table, out_dir)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
