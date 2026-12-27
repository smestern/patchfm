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
    """Poisson spikes from n_inputs virtual cells onto one node, a list of nodes, or every node (node None);
    independent per node and replica."""
    receptor: str
    rate_hz: float
    weight_nS: float
    node: int | Sequence[int] | None = None
    n_inputs: int = 1


class Network:
    def __init__(self, n_nodes: int, connections: Sequence[Connection] = (), *, replicas: int = 1,
                 background: Sequence[Background] = (), receptors: dict[str, Receptor] | None = None,
                 rate_hz: float = 25_000.0, patch: int = 32, device="cpu", arrays: dict | None = None):
        """arrays: connections as arrays instead (pre, post, receptor, weight_nS, delay_ms; one replica only), for
        networks with many of them."""
        self.n_nodes, self.replicas, self.rows = n_nodes, replicas, n_nodes * replicas
        self.rate_hz, self.patch, self.device = rate_hz, patch, torch.device(device)
        receptors = dict(receptors or RECEPTORS)
        pre, post, rec, w, d = [], [], [], [], []
        if arrays is not None:
            if replicas != 1 or connections:
                raise ValueError("connection arrays are for one replica, without a list of connections")
            pre, post, rec, w, d = (arrays[k] for k in ("pre", "post", "receptor", "weight_nS", "delay_ms"))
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
            nodes = range(n_nodes) if b.node is None else [b.node] if np.ndim(b.node) == 0 else list(b.node)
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
        record_g: bool = True, record_rows=None, offload_every: int = 64, progress_every: int = 0,
        v_drive_max_mV: float | None = None) -> dict:
    """Simulate the network for drive_pA's length (external current [rows, T] pA, T a whole number of patches), from
    voltages v_init_mV [rows] (the end of the prompt, if the stepper was primed). Returns numpy arrays: v [R, T] (mV),
    i_syn [R, T] (pA), i_total [R, T], g [R, receptors, T] (nS; if record_g) for the rows in record_rows (default all;
    record_rows says which), spikes [rows, T] bool for every row, receptors, and wall_s, ms_per_patch. Recordings move
    to the CPU every offload_every patches, so that long runs of large networks don't fill the GPU.

    v_drive_max_mV: cap on the voltage used for the synaptic driving force. It is the voltage at the end of the patch
    before; when that patch ends on a spike's peak, the uncapped driving force would act over the next patch, by which
    time the cell has repolarised (e.g. -800 pA of GABA_A current through a +30 mV driving force)."""
    p, dev = net.patch, net.device
    rows, length = drive_pA.shape
    if rows != net.rows or length % p:
        raise ValueError(f"drive must be [{net.rows}, a multiple of {p}], got {tuple(drive_pA.shape)}")
    detector = detector or SpikeDetector(rows, device=dev)
    drive = drive_pA.to(dev, torch.float32)
    v_last = v_init_mV.to(dev, torch.float32)
    keep = None if record_rows is None else torch.as_tensor(np.asarray(record_rows), dtype=torch.int64, device=dev)
    pick = (lambda x: x) if keep is None else (lambda x: x[keep])
    names = ["v", "i_syn", "i_total", "spikes"] + (["g"] if record_g else [])
    gpu = {k: [] for k in names}
    cpu = {k: [] for k in names}

    def offload():
        for k in names:
            if gpu[k]:
                cpu[k].append(torch.cat(gpu[k], -1).cpu())
                gpu[k].clear()

    t0 = time.time()
    for k in range(length // p):
        v_drive = v_last if v_drive_max_mV is None else v_last.clamp(max=v_drive_max_mV)
        i_syn, g = net.syn.current(v_drive, net.background(generator))
        i = drive[:, k * p:(k + 1) * p] + i_syn
        if i_clip_pA is not None:
            i = i.clamp(-i_clip_pA, i_clip_pA)
        v = stepper.step(i).float()
        sp = detector(v)
        net.syn.push(sp)
        v_last = v[:, -1]
        gpu["v"].append(pick(v)), gpu["i_syn"].append(pick(i_syn)), gpu["i_total"].append(pick(i))
        gpu["spikes"].append(sp)
        if record_g:
            gpu["g"].append(pick(g))
        if (k + 1) % offload_every == 0:
            offload()
        if progress_every and (k + 1) % progress_every == 0:
            print(f"  {1000 * (k + 1) * p / net.rate_hz:.0f} ms simulated, {time.time() - t0:.0f} s", flush=True)
    offload()
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    wall = time.time() - t0
    out = {k: torch.cat(cpu[k], -1).numpy() for k in names}
    out.update(receptors=np.array(net.syn.names), wall_s=wall, ms_per_patch=1000 * wall / max(1, length // p),
               record_rows=np.arange(rows) if record_rows is None else np.asarray(record_rows))
    return out


def spike_times_ms(spikes: np.ndarray, rate_hz: float = 25_000.0) -> list[np.ndarray]:
    return [np.flatnonzero(s) * 1000.0 / rate_hz for s in spikes]
