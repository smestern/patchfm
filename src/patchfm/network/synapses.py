"""Conductance-based synapses between simulated cells, integrated exactly one patch at a time.

A spike of a presynaptic cell reaches the postsynaptic cell `delay` later and opens a conductance with the shape of a
difference of exponentials, g(t) = w * norm * (exp(-t / tau_decay) - exp(-t / tau_rise)), norm chosen so that the peak
is w (nS). The current into the cell is I = sum over receptors of g_r * B_r(V) * (E_r - V) (nS * mV = pA), where B is
1 except for NMDA's magnesium block (Jahr & Stevens 1990).

Synapses of one receptor onto one cell add linearly, so the state is two numbers per (cell, receptor), not per synapse:
a and b, each bumped by w * norm when a spike arrives and decaying with tau_decay and tau_rise; g = a - b. Over the
samples of one patch that is a linear recurrence, solved at once as a matrix of decay factors times the arrivals.

The model needs a patch's current before it draws that patch's voltage, so the current of patch k can only use spikes
up to the end of patch k - 1: every delay must be at least one patch (32 samples, 1.28 ms at 25 kHz), and V in the
driving force is the cell's voltage at the end of patch k - 1.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass(frozen=True)
class Receptor:
    tau_rise_ms: float
    tau_decay_ms: float
    e_rev_mV: float
    mg_block: bool = False


RECEPTORS = {
    "AMPA": Receptor(0.2, 2.0, 0.0),
    "NMDA": Receptor(2.0, 80.0, 0.0, mg_block=True),
    "GABA_A": Receptor(0.5, 8.0, -70.0),
    "GABA_B": Receptor(30.0, 150.0, -95.0),
}
MG_mM = 1.0


def peak_norm(tau_rise: float, tau_decay: float) -> float:
    """The factor that makes exp(-t / tau_decay) - exp(-t / tau_rise) peak at 1."""
    if tau_rise >= tau_decay:
        raise ValueError("tau_rise must be shorter than tau_decay")
    t_peak = tau_rise * tau_decay / (tau_decay - tau_rise) * math.log(tau_decay / tau_rise)
    return 1.0 / (math.exp(-t_peak / tau_decay) - math.exp(-t_peak / tau_rise))


def mg_block(v_mV: torch.Tensor, mg_mM: float = MG_mM) -> torch.Tensor:
    return 1.0 / (1.0 + mg_mM / 3.57 * torch.exp(-0.062 * v_mV))


class SynapseBank:
    """All synapses onto n_post cells, by receptor: connections (pre, post, receptor, weight nS, delay ms).

    push(spikes) schedules the spikes of the patch just drawn; current(v_last) then gives the next patch's current.
    Poisson background (virtual inputs, independent per cell) goes in through current(..., extra=...)."""

    def __init__(self, n_pre: int, n_post: int, pre, post, receptor, weight_nS, delay_ms, *,
                 receptors: dict[str, Receptor] | None = None, rate_hz: float = 25_000.0, patch: int = 32,
                 device="cpu", dtype=torch.float32):
        self.receptors = dict(receptors or RECEPTORS)
        self.names = list(self.receptors)
        self.n_pre, self.n_post, self.patch, self.rate_hz = n_pre, n_post, patch, rate_hz
        self.device, self.dtype = torch.device(device), dtype
        r_idx = np.array([self.names.index(r) for r in receptor], np.int64)
        delay = np.round(np.asarray(delay_ms, np.float64) * rate_hz / 1000).astype(np.int64)
        pre, post = np.asarray(pre, np.int64), np.asarray(post, np.int64)
        weight = np.asarray(weight_nS, np.float64)
        if not (len(pre) == len(post) == len(r_idx) == len(weight) == len(delay)):
            raise ValueError("pre, post, receptor, weight and delay must have one entry per connection")
        if len(delay) and delay.min() < patch:
            raise ValueError(f"every delay must be at least one patch ({patch} samples, "
                             f"{1000 * patch / rate_hz:.2f} ms): the model needs a patch's current before drawing it")
        if len(pre) and (pre.min() < 0 or pre.max() >= n_pre or post.min() < 0 or post.max() >= n_post):
            raise ValueError("a connection names a cell outside the network")
        if (weight < 0).any():
            raise ValueError("weights are conductances (nS) and must be >= 0; inhibition comes from the reversal")
        self.n_rec = len(self.names)
        self.depth = int(delay.max() if len(delay) else 0) + 2 * patch     # ring of future arrivals
        t = lambda a, dt=torch.int64: torch.as_tensor(a, dtype=dt, device=self.device)
        self.pre, self.delay, self.weight = t(pre), t(delay), t(weight, dtype)
        self.target = t(post * self.n_rec + r_idx)                           # flat (post, receptor)
        self.buf = torch.zeros(self.depth, n_post * self.n_rec, dtype=dtype, device=self.device)
        rec = [self.receptors[n] for n in self.names]
        dt_ms = 1000.0 / rate_hz
        self.norm = t([peak_norm(r.tau_rise_ms, r.tau_decay_ms) for r in rec], dtype)
        self.e_rev = t([r.e_rev_mV for r in rec], dtype)
        self.mg = t([r.mg_block for r in rec], torch.bool)
        j = torch.arange(patch, device=self.device, dtype=torch.float64)
        lag = (j[:, None] - j[None, :]).clamp(min=0)
        mats, carry = [], []
        for tau in ([r.tau_decay_ms for r in rec], [r.tau_rise_ms for r in rec]):
            d = torch.tensor([math.exp(-dt_ms / x) for x in tau], dtype=torch.float64, device=self.device)
            mats.append(torch.where(j[:, None] >= j[None, :], d[:, None, None] ** lag, 0.0).to(dtype))  # [R, P, P]
            carry.append((d[:, None] ** (j[None, :] + 1)).to(dtype))                                     # [R, P]
        self.k_decay, self.k_rise = mats
        self.c_decay, self.c_rise = carry
        self.a = torch.zeros(n_post, self.n_rec, dtype=dtype, device=self.device)
        self.b = torch.zeros_like(self.a)
        self.s0 = 0                                   # global sample index of the next patch

    def push(self, spikes: torch.Tensor) -> None:
        """spikes [n_pre, patch] bool, of the patch just drawn (the one before the next current), at its samples."""
        if not len(self.pre):
            return
        p = self.patch
        start = self.s0 - p                           # that patch began one patch before the next one
        hit = spikes[self.pre].to(self.dtype) * self.weight[:, None]                      # [C, P]
        slot = (start + torch.arange(p, device=self.device)[None, :] + self.delay[:, None]) % self.depth
        idx = slot * self.buf.shape[1] + self.target[:, None]
        self.buf.view(-1).index_add_(0, idx.reshape(-1), hit.reshape(-1))

    def conductance(self, extra: torch.Tensor | None = None) -> torch.Tensor:
        """Advance one patch: conductances g [n_post, R, patch] (nS). extra [patch, n_post, R]: more arrivals (nS of
        peak conductance), such as Poisson background."""
        p = self.patch
        slots = (self.s0 + torch.arange(p, device=self.device)) % self.depth
        x = self.buf[slots].view(p, self.n_post, self.n_rec)                  # [P, n, R]
        self.buf[slots] = 0
        if extra is not None:
            x = x + extra.to(self.dtype)
        x = x * self.norm
        # a_j = sum_{i<=j} d^(j-i) x_i + d^(j+1) a_prev
        a = torch.einsum("rji,inr->nrj", self.k_decay, x) + self.c_decay[None] * self.a[..., None]
        b = torch.einsum("rji,inr->nrj", self.k_rise, x) + self.c_rise[None] * self.b[..., None]
        self.a, self.b = a[..., -1], b[..., -1]
        self.s0 += p
        return a - b

    def current(self, v_last: torch.Tensor, extra: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(I [n_post, patch] pA, g [n_post, R, patch] nS) for the next patch, the driving force taken at v_last [n_post]
        (mV, the end of the patch before)."""
        g = self.conductance(extra)
        v = v_last.to(self.dtype)[:, None]
        drive = self.e_rev[None] - v                                          # [n, R]
        block = torch.where(self.mg[None], mg_block(v), torch.ones_like(drive))
        return (g * (block * drive)[..., None]).sum(1), g
