"""A network of simulated cells: synaptic currents from an ODE (synapses.SynapseBank), voltages from a stepper.

Each patch (1.28 ms):
  1. the synaptic current of every cell for the patch, from the spikes so far and its voltage at the end of the last;
  2. plus its external drive (holding current, steps, noise);
  3. the stepper draws the patch's voltage of every cell at once (CausalSim's SimStepper, or anything with step());
  4. the spikes in it are found and scheduled at their targets.

Replicas: the batch holds `replicas` independent copies of the network (row r * n_nodes + i is node i of copy r), so
one run gives several draws, or a sweep over a weight (a connection's weight may be one value per replica).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
import torch

from patchfm.network.spikes import SpikeDetector
from patchfm.network.synapses import RECEPTORS, Receptor, SynapseBank


class Stepper(Protocol):
    def step(self, stim_pA: torch.Tensor) -> torch.Tensor: ...


@dataclass
class Connection:
    pre: int
    post: int
    receptor: str
    weight_nS: float | Sequence[float]          # one value, or one per replica
    delay_ms: float = 1.5


@dataclass
class Background:
    """Poisson spikes from n_inputs virtual cells onto one node (or every node: node None), independent per replica."""
    receptor: str
    rate_hz: float
    weight_nS: float
    node: int | None = None
    n_inputs: int = 1


class Network:
    def __init__(self, n_nodes: int, connections: Sequence[Connection] = (), *, replicas: int = 1,
                 background: Sequence[Background] = (), receptors: dict[str, Receptor] | None = None,
                 rate_hz: float = 25_000.0, patch: int = 32, device="cpu"):
        self.n_nodes, self.replicas, self.rows = n_nodes, replicas, n_nodes * replicas
        self.rate_hz, self.patch, self.device = rate_hz, patch, torch.device(device)
        receptors = dict(receptors or RECEPTORS)
        pre, post, rec, w, d = [], [], [], [], []
        for c in connections:
            ws = np.broadcast_to(np.asarray(c.weight_nS, np.float64), (replicas,)) if np.ndim(c.weight_nS) == 0 \
                else np.asarray(c.weight_nS, np.float64)
            if len(ws) != replicas:
                raise ValueError(f"connection {c.pre}->{c.post}: {len(ws)} weights for {replicas} replicas")
            for r in range(replicas):
                pre.append(r * n_nodes + c.pre), post.append(r * n_nodes + c.post)
                rec.append(c.receptor), w.append(ws[r]), d.append(c.delay_ms)
        self.syn = SynapseBank(self.rows, self.rows, pre, post, rec, w, d, receptors=receptors, rate_hz=rate_hz,
                               patch=patch, device=self.device)
        rows, recs, lam, wts = [], [], [], []
        for b in background:
            nodes = range(n_nodes) if b.node is None else [b.node]
            for r in range(replicas):
                for i in nodes:
                    rows.append(r * n_nodes + i), recs.append(self.syn.names.index(b.receptor))
                    lam.append(b.rate_hz * b.n_inputs / rate_hz), wts.append(b.weight_nS)
        t = lambda a, dt: torch.as_tensor(np.asarray(a), dtype=dt, device=self.device)
        self.bg_target = t(np.asarray(rows, np.int64) * self.syn.n_rec + np.asarray(recs, np.int64), torch.int64)
        self.bg_lambda, self.bg_weight = t(lam, torch.float32), t(wts, torch.float32)

    def row(self, node: int, replica: int = 0) -> int:
        return replica * self.n_nodes + node

    def background(self, generator: torch.Generator | None = None) -> torch.Tensor | None:
        """Arrivals [patch, rows, R] of Poisson background for the next patch (nS)."""
        if not len(self.bg_target):
            return None
        p, n_rec = self.patch, self.syn.n_rec
        lam = self.bg_lambda.expand(p, -1).contiguous()
        hits = torch.poisson(lam, generator=generator) * self.bg_weight
        out = torch.zeros(p, self.rows * n_rec, device=self.device)
        out.index_add_(1, self.bg_target, hits)
        return out.view(p, self.rows, n_rec)


def run(net: Network, stepper: Stepper, drive_pA: torch.Tensor, v_init_mV: torch.Tensor, *,
        detector: SpikeDetector | None = None, generator: torch.Generator | None = None, i_clip_pA: float | None = None,
        record_g: bool = True, progress_every: int = 0) -> dict:
    """Simulate the network for drive_pA's length (external current [rows, T] pA, T a whole number of patches), from
    voltages v_init_mV [rows] (the end of the prompt, if the stepper was primed). Returns numpy arrays: v [rows, T] (mV),
    i_syn [rows, T] (pA), i_total [rows, T], spikes [rows, T] bool, g [rows, R, T] (nS; if record_g), receptors, and
    wall_s, ms_per_patch."""
    p, dev = net.patch, net.device
    rows, length = drive_pA.shape
    if rows != net.rows or length % p:
        raise ValueError(f"drive must be [{net.rows}, a multiple of {p}], got {tuple(drive_pA.shape)}")
    detector = detector or SpikeDetector(rows, device=dev)
    drive = drive_pA.to(dev, torch.float32)
    v_last = v_init_mV.to(dev, torch.float32)
    vs, i_syns, i_tots, sps, gs = [], [], [], [], []
    t0 = time.time()
    for k in range(length // p):
        i_syn, g = net.syn.current(v_last, net.background(generator))
        i = drive[:, k * p:(k + 1) * p] + i_syn
        if i_clip_pA is not None:
            i = i.clamp(-i_clip_pA, i_clip_pA)
        v = stepper.step(i).float()
        sp = detector(v)
        net.syn.push(sp)
        v_last = v[:, -1]
        vs.append(v), i_syns.append(i_syn), i_tots.append(i), sps.append(sp)
        if record_g:
            gs.append(g)
        if progress_every and (k + 1) % progress_every == 0:
            print(f"  {1000 * (k + 1) * p / net.rate_hz:.0f} ms simulated, {time.time() - t0:.0f} s", flush=True)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall = time.time() - t0
    cat = lambda xs: torch.cat(xs, -1).cpu().numpy()
    out = dict(v=cat(vs), i_syn=cat(i_syns), i_total=cat(i_tots), spikes=cat(sps), receptors=np.array(net.syn.names),
               wall_s=wall, ms_per_patch=1000 * wall / max(1, length // p))
    if record_g:
        out["g"] = cat(gs)
    return out


def spike_times_ms(spikes: np.ndarray, rate_hz: float = 25_000.0) -> list[np.ndarray]:
    return [np.flatnonzero(s) * 1000.0 / rate_hz for s in spikes]
