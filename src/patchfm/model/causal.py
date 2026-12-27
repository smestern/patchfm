"""A causal simulator of current-clamp sweeps, trained from scratch: stimulus in, voltage out, one patch at a time.

The Chronos-2 models forecast 164 ms at a time from the last 164 ms, and a whole sweep is simulated by feeding each
forecast back as context. Every look decides afresh whether and how fast the cell fires. Looking every 164 ms, the
rhythm breaks at every look. Looking every 20 ms, two simulations of the same sweep differ by about 13 spikes, the
frozen encoder sets the timing and the heads can't correct it, and training on the model's own output scrambled the
rhythm whatever the targets (c2_hop_v1-v4). The commitment has to come from somewhere that lasts the whole sweep.

CausalSim reads a sweep as a language model reads text, from its start, in patches of `patch` samples (32: 1.28 ms at
25 kHz). Token t gets the stimulus of patch t and the voltage of patch t - 1 (a learned start vector for t = 0), so its
output can depend on the stimulus up to the end of patch t and on the voltage before it, never on anything later. A
causal transformer (rotary positions) mixes the tokens. Every layer also looks up the cell's other sweeps by
cross-attention, as CellReader does, and a summary of them is added to every token: that is the cell. A small
flow-matching head per token draws patch t's values from noise, given the token's output. Simulating is one patch at a
time, each drawn patch fed back as the next token's voltage, so the model runs as a cell would: the same cell answers
a step, a ramp, noise or a stimulus that changes mid-sweep, and what it has done so far in the sweep (how fast it fires,
how tall its spikes are) is in its context instead of being redecided at every look. In simulation the context is a
sliding window of `context` tokens, the length it was trained on, kept in a cache.

The head draws a patch as its change from the last value of the patch before (anchor), coded as
asinh(r / scale) + r / linear_scale (FlowHead's "arcsinh_linear"): small changes near the noise level and spike
upstrokes of 100 mV both get a fair share of the latent range. Sampling clips the predicted end point to +/- clip.

Spike heights: above V0 (-30 mV) the voltage is stretched so that the sweep's reference height falls on P0 (+30 mV),
and the model learns and draws spikes at that height; simulations are squeezed back. The reference is the median peak
of the support sweeps' spikes nearest in current to the sweep's largest current (reference_height). With Chronos-2
(norm16) this kept spike heights in the right range from the first look.

Taught only on recorded histories (teacher forcing), the model learns that the next spike is about as tall as the last,
which is neutrally stable: in its own rollouts a bias of half a mV per spike compounds, and fast firing on a plateau
shrank over 50-150 ms into a damped oscillation and depolarization block, even after 100 ms of the cell's own recording
(cs_v2, step 10000; the cell kept firing at a constant amplitude). history_noise and history_scale corrupt the voltage
the tokens are given, never the patches they draw: per window, Gaussian noise with an sd drawn from [0, history_noise]
(model units), whose level the tokens are told (as GameNGen does against autoregressive drift, Valevski et al. 2024),
and everything above V0 scaled by a factor from [1 - history_scale, 1 + history_scale]. Simulation gives the level it
is asked for (simulate's history_noise, default 0) and no scaling.

The support gives the cell, the same for every sweep of it. What differs between sweeps of one cell beyond their
stimulus (it fires a little faster today, it goes into block at this current or holds on) had nowhere to live but the
sampler's noise, so it was redecided at every patch: cs_v3 fired and then fell into a flat, depolarized state that
its recordings don't show, more often the larger the current. With latent_dim > 0 a sweep latent z is drawn once per
sweep and added to the cell vector, as a VAE's (Kingma & Welling 2014): in training from the posterior, which reads the
window itself (SweepEncoder), in simulation from a prior given the cell. The posterior is charged latent_beta per nat
of its KL to the prior beyond latent_free nats (free bits, Kingma et al. 2016), so a little information per sweep is
free and more is not; the prior is fitted to the posteriors with its own term (latent_prior), never pulling them.
Taught on recorded histories, the transformer finds everything the latent could tell it in the history, and the latent
went unused (cs_v4: 0.14 nats a sweep at step 5000, with 8 free), as VAEs with strong autoregressive decoders do.
history_drop weakens the history as Bowman et al. (2016) did with word dropout: in half the windows (training only),
each token's voltage is hidden with a probability drawn from [0, history_drop] (a learned `missing` vector instead).
The head always gets the patch before its own, so what it draws joins on; what is hidden is the longer history.

Inputs and outputs are physical: stimulus in pA, voltage in mV. Inside, voltage is (v - v_mean) / v_std (the CC train
stats) and the stimulus u / i_scale together with asinh(u / (i_scale / 4)).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from patchfm.model.metrics import dvdt_spikes

MODEL_FILE = "causal_sim.pt"
STIM, RESP = 0, 1
START_LOGVAR = -4.0     # the sweep latent's posterior starts with this log variance (cs_v4, cs_v5 started at 0)

DEFAULTS = dict(patch=32, width=384, layers=8, heads=6, context=1024,
                support_width=256, support_layers=2, support_heads=4, max_support=16,
                head_width=384, head_blocks=3, draws=4, scale=0.02, linear_scale=1.0, grid_share=0.5, grid_power=2.0,
                v_mean=-60.85, v_std=18.5, i_scale=200.0, v0_mV=-30.0, p0_mV=30.0, history_noise=0.0, history_scale=0.0,
                history_drop=0.0,
                latent_dim=0, latent_width=192, latent_layers=2, latent_beta=3e-4, latent_free=8.0, latent_prior=1e-3)


def reference_height(support: np.ndarray, current_pA: float, rate_hz: float, k: int = 8, p0_mV: float = 30.0) -> float:
    """support [K, L, 2] (pA, mV) -> the median peak (mV) of the k spikes whose stimulus is nearest to current_pA,
    clipped to [0, 60]; p0_mV if the support has no spikes."""
    heights, currents = [], []
    for w in support:
        v = np.asarray(w[:, RESP], np.float64)
        if v.max() <= -25:
            continue
        peaks = dvdt_spikes(v, rate_hz)[1]
        heights.append(v[peaks])
        currents.append(w[peaks, STIM])
    h = np.concatenate(heights) if heights else np.zeros(0)
    if not len(h):
        return p0_mV
    order = np.argsort(np.abs(np.concatenate(currents) - current_pA), kind="stable")
    return float(np.clip(np.median(h[order[:k]]), 0.0, 60.0))


def largest_current(stim: np.ndarray) -> float:
    """The stimulus value of largest size (pA): what the reference height is matched to."""
    stim = np.asarray(stim)
    return float(stim[np.argmax(np.abs(stim))]) if stim.size else 0.0


def encode(r: torch.Tensor, scale: float, linear_scale: float) -> torch.Tensor:
    return torch.asinh(r / scale) + r / linear_scale


def decode(x: torch.Tensor, scale: float, linear_scale: float) -> torch.Tensor:
    """The inverse of encode: |x| = u + a sinh(u) for u = asinh(|r| / scale) is increasing and convex, and both starting
    guesses are at or above the root, so Newton's steps go down to it (as FlowHead.decode)."""
    a, y = scale / linear_scale, x.abs()
    u = torch.minimum(y, torch.asinh(y / a))
    for _ in range(12):
        u = u - (u + a * torch.sinh(u) - y) / (1 + a * torch.cosh(u))
    return scale * torch.sinh(torch.sign(x) * u)


def _rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Rotary position code: x [n, h, T, d], positions pos [T]."""
    d = x.shape[-1] // 2
    f = torch.exp(-math.log(10_000.0) * torch.arange(d, device=x.device, dtype=torch.float32) / d)
    a = pos.float()[:, None] * f
    cos, sin = a.cos().to(x.dtype), a.sin().to(x.dtype)
    x1, x2 = x[..., :d], x[..., d:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _sin_positions(n: int, width: int, device) -> torch.Tensor:
    t = torch.arange(n, device=device, dtype=torch.float32)[:, None]
    f = torch.exp(torch.arange(0, width, 2, device=device, dtype=torch.float32) * (-math.log(10_000.0) / width))
    return torch.cat([torch.sin(t * f), torch.cos(t * f)], dim=-1)[:, :width]


def _time_embedding(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
    freqs = torch.exp(-math.log(1000.0) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = 1000.0 * t[..., None] * freqs
    return torch.cat([a.sin(), a.cos()], dim=-1)


class SupportEncoder(nn.Module):
    """The cell's other sweeps [n, K, L, 2] (pA, mV) -> memory tokens [n, K * L / 64, out] for cross-attention (one per
    2.6 ms, as CellReader's) and a summary vector [n, out] of the cell."""

    def __init__(self, width: int, out: int, layers: int, heads: int, max_support: int, v_mean: float, v_std: float,
                 i_scale: float):
        super().__init__()
        self.net = nn.Sequential(                                   # 64 samples per token
            nn.Conv1d(3, 64, 16, stride=8, padding=4), nn.GELU(),
            nn.Conv1d(64, 128, 8, stride=4, padding=2), nn.GELU(),
            nn.Conv1d(128, width, 4, stride=2, padding=1),
        )
        kw = dict(dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encode = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, 4 * width, **kw), layers,
                                            norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.slot = nn.Parameter(torch.zeros(max_support, width))   # which window a token belongs to
        self.out = nn.Linear(width, out)
        self.pool = nn.Sequential(nn.Linear(2 * width, out), nn.GELU(), nn.Linear(out, out))
        self.width, self.v_mean, self.v_std, self.i_scale = width, v_mean, v_std, i_scale

    def forward(self, support: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n, k, length, _ = support.shape
        x = support.float().reshape(n * k, length, 2)
        u, v = x[..., STIM], x[..., RESP]
        x = torch.stack([u / self.i_scale, torch.asinh(4 * u / self.i_scale), (v - self.v_mean) / self.v_std], 1)
        s = self.net(torch.nan_to_num(x)).transpose(1, 2)                                    # [n k, M, w]
        s = s + _sin_positions(s.shape[1], self.width, s.device)
        s = s + self.slot[:k].repeat(n, 1)[:, None]
        s = self.encode(s)
        cell = self.pool(torch.cat([s.mean(1), s.amax(1)], -1).reshape(n, k, -1).mean(1))
        return self.out(s).reshape(n, -1, self.out.out_features), cell


class SweepEncoder(nn.Module):
    """The sweep latent's posterior: a window of the sweep itself, stimulus and voltage [n, L] (pA, mV), its valid
    samples [n, L] and the cell [n, cell_width] -> mean and log variance [n, latent]. Same front end as SupportEncoder
    (64 samples per token); pooled over the valid tokens only."""

    def __init__(self, width: int, cell_width: int, latent: int, layers: int, heads: int, v_mean: float, v_std: float,
                 i_scale: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(3, 64, 16, stride=8, padding=4), nn.GELU(),
            nn.Conv1d(64, 128, 8, stride=4, padding=2), nn.GELU(),
            nn.Conv1d(128, width, 4, stride=2, padding=1),
        )
        kw = dict(dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.encode = nn.TransformerEncoder(nn.TransformerEncoderLayer(width, heads, 4 * width, **kw), layers,
                                            norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.head = nn.Sequential(nn.Linear(2 * width + cell_width, width), nn.GELU(), nn.Linear(width, 2 * latent))
        nn.init.zeros_(self.head[-1].weight)        # starts at mean 0 and a small sd: started at the prior's N(0, 1),
        nn.init.zeros_(self.head[-1].bias)          # z was noise the tokens learned to ignore before it said anything
        nn.init.constant_(self.head[-1].bias[latent:], START_LOGVAR)
        self.width, self.v_mean, self.v_std, self.i_scale = width, v_mean, v_std, i_scale

    def forward(self, stim: torch.Tensor, volt: torch.Tensor, valid: torch.Tensor,
                cell: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pad = -stim.shape[1] % 64
        if pad:
            stim, volt = F.pad(stim, (0, pad), mode="replicate"), F.pad(volt, (0, pad), mode="replicate")
            valid = F.pad(valid, (0, pad))
        u, v = stim.float(), volt.float()
        x = torch.stack([u / self.i_scale, torch.asinh(4 * u / self.i_scale), (v - self.v_mean) / self.v_std], 1)
        s = self.net(torch.nan_to_num(x)).transpose(1, 2)                                    # [n, M, w]
        s = self.encode(s + _sin_positions(s.shape[1], self.width, s.device))
        m = valid.reshape(valid.shape[0], s.shape[1], -1).any(-1)[..., None].float()        # [n, M, 1]
        mean = (s * m).sum(1) / m.sum(1).clamp(min=1.0)
        top = s.masked_fill(m == 0, -1e4).amax(1)
        return self.head(torch.cat([mean, top, cell], -1)).float().clamp(-20.0, 20.0).chunk(2, -1)


def _kl(mu_q, lv_q, mu_p, lv_p) -> torch.Tensor:
    """KL(N(mu_q, e^lv_q) || N(mu_p, e^lv_p)) summed over the last dimension (nats)."""
    return 0.5 * (lv_p - lv_q + (lv_q.exp() + (mu_q - mu_p) ** 2) / lv_p.exp() - 1).sum(-1)


class Block(nn.Module):
    """Causal self-attention (rotary), cross-attention to the support memory, feed-forward; pre-norm."""

    def __init__(self, width: int, heads: int):
        super().__init__()
        self.heads = heads
        self.n1, self.qkv, self.proj = nn.LayerNorm(width), nn.Linear(width, 3 * width), nn.Linear(width, width)
        self.n2, self.q_x, self.kv_x = nn.LayerNorm(width), nn.Linear(width, width), nn.Linear(width, 2 * width)
        self.proj_x = nn.Linear(width, width)
        self.n3 = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width))

    def _split(self, x: torch.Tensor) -> torch.Tensor:
        n, t, w = x.shape
        return x.view(n, t, self.heads, w // self.heads).transpose(1, 2)

    def _merge(self, x: torch.Tensor) -> torch.Tensor:
        n, h, t, d = x.shape
        return x.transpose(1, 2).reshape(n, t, h * d)

    def memory(self, mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        k, v = self.kv_x(mem).chunk(2, -1)
        return self._split(k), self._split(v)

    def forward(self, x: torch.Tensor, mem_kv, pos0: int = 0, cache: dict | None = None) -> torch.Tensor:
        """x [n, T, w] at positions pos0 .. pos0 + T - 1. Without a cache: causal over x (pos0 0). With one (a ring of
        the last W keys and values): T > 1 only from position 0 (a prompt, T <= W), else one token at a time."""
        n, t, _ = x.shape
        q, k, v = (self._split(a) for a in self.qkv(self.n1(x)).chunk(3, -1))
        pos = torch.arange(pos0, pos0 + t, device=x.device)
        q, k = _rope(q, pos), _rope(k, pos)
        if cache is not None:
            if "k" not in cache:
                shape = (n, self.heads, cache["W"], k.shape[-1])
                cache["k"], cache["v"] = k.new_zeros(shape), v.new_zeros(shape)
            w = cache["W"]
            if t > 1:
                if pos0 != 0 or t > w:
                    raise ValueError("a prompt must start at position 0 and fit the cache")
                cache["k"][:, :, :t], cache["v"][:, :, :t] = k, v
            else:
                cache["k"][:, :, pos0 % w], cache["v"][:, :, pos0 % w] = k[:, :, 0], v[:, :, 0]
                filled = min(pos0 + 1, w)
                k, v = cache["k"][:, :, :filled], cache["v"][:, :, :filled]
        elif pos0 != 0:
            raise ValueError("without a cache the tokens must start at position 0")
        a = F.scaled_dot_product_attention(q, k, v, is_causal=t > 1)
        x = x + self.proj(self._merge(a))
        q = self._split(self.q_x(self.n2(x)))
        m = mem_kv[0].shape[0]
        if m == n:
            a = F.scaled_dot_product_attention(q, *mem_kv)
        else:       # rows share memories, g per memory, in memory order: their queries go in together, nothing copied
            g = n // m
            if g * m != n:
                raise ValueError(f"{n} rows cannot share {m} memories equally")
            h, d = q.shape[1], q.shape[3]
            q = q.reshape(m, g, h, t, d).permute(0, 2, 1, 3, 4).reshape(m, h, g * t, d)
            a = F.scaled_dot_product_attention(q, *mem_kv)
            a = a.reshape(m, h, g, t, d).permute(0, 2, 1, 3, 4).reshape(n, h, t, d)
        x = x + self.proj_x(self._merge(a))
        return x + self.ff(self.n3(x))


class AdaBlock(nn.Module):
    """MLP block whose norm is shifted, scaled and gated by the condition (adaLN, as DiT's); starts as the identity."""

    def __init__(self, width: int):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.mod = nn.Sequential(nn.SiLU(), nn.Linear(width, 3 * width))
        nn.init.zeros_(self.mod[-1].weight)
        nn.init.zeros_(self.mod[-1].bias)
        self.mlp = nn.Sequential(nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale, gate = self.mod(c).chunk(3, -1)
        return x + gate * self.mlp(self.norm(x) * (1 + scale) + shift)


class PatchFlow(nn.Module):
    """Velocity of one patch's coded change [N, patch] at flow time t [N], given the token's output [N, width], the
    patch before it (its shape relative to its last value, and that value) and the patch's stimulus features."""

    def __init__(self, width: int, patch: int, hidden: int, blocks: int):
        super().__init__()
        self.inp = nn.Linear(patch, hidden)
        self.cond = nn.Linear(width, hidden)
        self.prev = nn.Linear(patch + 1, hidden)
        self.stim = nn.Linear(2 * patch, hidden)
        self.time = nn.Sequential(nn.Linear(64, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(AdaBlock(hidden) for _ in range(blocks))
        self.norm = nn.LayerNorm(hidden, elementwise_affine=False)
        self.final = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden))
        self.out = nn.Linear(hidden, patch)
        for lin in (self.final[-1], self.out):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def context(self, h: torch.Tensor, prev: torch.Tensor, stim: torch.Tensor) -> torch.Tensor:
        """The part of the condition that doesn't change during sampling: [N, hidden]."""
        anchor = prev[..., -1:]
        return self.cond(h) + self.prev(torch.cat([prev - anchor, anchor], -1)) + self.stim(stim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        c = ctx + self.time(_time_embedding(t))
        y = self.inp(x)
        for b in self.blocks:
            y = b(y, c)
        shift, scale = self.final(c).chunk(2, -1)
        return self.out(self.norm(y) * (1 + scale) + shift)


class CausalSim(nn.Module):
    def __init__(self, **config):
        super().__init__()
        unknown = set(config) - set(DEFAULTS)
        if unknown:
            raise ValueError(f"unknown CausalSim settings: {sorted(unknown)}")
        c = self.config = {**DEFAULTS, **config}
        p, w = c["patch"], c["width"]
        if w % c["heads"] or (w // c["heads"]) % 2:
            raise ValueError("width / heads must be an even whole number")
        self.support = SupportEncoder(c["support_width"], w, c["support_layers"], c["support_heads"], c["max_support"],
                                      c["v_mean"], c["v_std"], c["i_scale"])
        self.inp_v = nn.Linear(p, w)
        self.inp_u = nn.Linear(2 * p, w)
        self.start = nn.Parameter(torch.zeros(w))
        self.blocks = nn.ModuleList(Block(w, c["heads"]) for _ in range(c["layers"]))
        self.norm = nn.LayerNorm(w)
        self.head = PatchFlow(w, p, c["head_width"], c["head_blocks"])
        if c["history_noise"]:
            self.inp_sigma = nn.Linear(64, w)        # the level of noise on the voltage the tokens are given
        if c["history_drop"]:
            self.missing = nn.Parameter(torch.zeros(w))   # a token whose voltage is hidden (training only)
        d = c["latent_dim"]
        if d:
            self.posterior = SweepEncoder(c["latent_width"], w, d, c["latent_layers"], c["support_heads"],
                                          c["v_mean"], c["v_std"], c["i_scale"])
            self.prior = nn.Sequential(nn.Linear(w, w), nn.GELU(), nn.Linear(w, 2 * d))
            nn.init.zeros_(self.prior[-1].weight)
            nn.init.zeros_(self.prior[-1].bias)
            self.inp_z = nn.Linear(d, w)
        self.stats: dict[str, float] = {}

    # ------------------------------------------------------------ units

    @property
    def patch(self) -> int:
        return self.config["patch"]

    def _v(self, mV: torch.Tensor) -> torch.Tensor:
        c = self.config
        return (mV - c["v_mean"]) / c["v_std"]

    def _mV(self, v: torch.Tensor) -> torch.Tensor:
        c = self.config
        return v * c["v_std"] + c["v_mean"]

    def _u(self, pA: torch.Tensor) -> torch.Tensor:
        """Stimulus [n, T * patch] (pA) -> features [n, T, 2 * patch]."""
        s = self.config["i_scale"]
        u = pA.reshape(pA.shape[0], -1, self.patch)
        return torch.cat([u / s, torch.asinh(4 * u / s)], -1)

    def gain(self, ref_mV: torch.Tensor) -> torch.Tensor:
        """Reference heights [n] (mV; NaN: none) -> the stretch [n, 1] that puts them on p0_mV."""
        c = self.config
        h = torch.nan_to_num(ref_mV.float(), nan=c["p0_mV"]).clamp(0.0, 60.0)
        return ((c["p0_mV"] - c["v0_mV"]) / (h - c["v0_mV"]))[:, None]

    def stretch(self, mV: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        v0 = self.config["v0_mV"]
        return torch.where(mV > v0, v0 + (mV - v0) * gain, mV)

    def unstretch(self, mV: torch.Tensor, gain: torch.Tensor) -> torch.Tensor:
        v0 = self.config["v0_mV"]
        return torch.where(mV > v0, v0 + (mV - v0) / gain, mV)

    # ------------------------------------------------------------ the transformer

    def _tokens(self, prev: torch.Tensor, first: torch.Tensor, stim: torch.Tensor, cell: torch.Tensor,
                sigma: torch.Tensor | None = None, drop: torch.Tensor | None = None) -> torch.Tensor:
        """prev [n, T, patch] (model units, stretched), first [T] bool, stim features [n, T, 2 patch], cell [n, w];
        sigma [n]: the sd of noise to put on prev (model units), which a history_noise model is told (else 0);
        drop [n, T] bool: tokens whose voltage is hidden (the learned `missing` vector instead)."""
        if sigma is not None:
            prev = prev + sigma[:, None, None] * torch.randn_like(prev)
        x = torch.where(first[None, :, None], self.start, self.inp_v(prev))
        if drop is not None:
            x = torch.where(drop[..., None], self.missing.to(x.dtype), x)
        x = x + self.inp_u(stim) + cell[:, None]
        if self.config["history_noise"]:
            s = torch.zeros(prev.shape[0], device=prev.device) if sigma is None else sigma
            x = x + self.inp_sigma(_time_embedding(s / self.config["history_noise"]))[:, None]
        return x

    def hidden(self, stim_pA: torch.Tensor, prev: torch.Tensor, memory, input_noise: float = 0.0) -> torch.Tensor:
        """Token outputs [n, T, w] for a window from position 0: prev [n, T, patch] is each token's voltage input
        (stretched model units; row 0 is ignored), memory = self.support(...)."""
        c = self.config
        mem, cell = memory
        n, t, _ = prev.shape
        first = torch.arange(t, device=prev.device) == 0
        sigma = None
        if self.training and c["history_scale"]:
            a = 1 + c["history_scale"] * (2 * torch.rand(n, 1, 1, device=prev.device) - 1)
            v0 = (c["v0_mV"] - c["v_mean"]) / c["v_std"]
            prev = torch.where(prev > v0, v0 + (prev - v0) * a, prev)
        if self.training and c["history_noise"]:
            sigma = c["history_noise"] * torch.rand(n, device=prev.device)
        if input_noise:
            prev = prev + input_noise * torch.randn_like(prev)
        drop = None
        if self.training and c["history_drop"]:
            rate = c["history_drop"] * torch.rand(n, device=prev.device) * (torch.rand(n, device=prev.device) < 0.5)
            drop = torch.rand(n, t, device=prev.device) < rate[:, None]
        x = self._tokens(prev, first, self._u(stim_pA), cell, sigma, drop)
        for b in self.blocks:
            x = b(x, b.memory(mem))
        return self.norm(x)

    def _prior(self, cell: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The sweep latent's prior given the cell [n, w]: mean and log variance [n, latent_dim]. It is fitted to the
        posteriors without moving them or the cell (loss), so its own weight is the only thing it trains."""
        return self.prior(cell.float()).float().clamp(-20.0, 20.0).chunk(2, -1)

    def _with_latent(self, cell: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return cell + self.inp_z(z.to(cell.dtype))

    def _latent_terms(self, stim_pA, volt_mV, mask, cell) -> tuple[torch.Tensor, torch.Tensor]:
        """Training: z drawn from the posterior of each window [n, d], and the latent's loss terms."""
        c = self.config
        valid = mask.bool().repeat_interleave(self.patch, 1)
        mu_q, lv_q = self.posterior(stim_pA, volt_mV, valid, cell)
        mu_p, lv_p = self._prior(cell.detach())
        z = mu_q + (0.5 * lv_q).exp() * torch.randn_like(mu_q)
        kl_q = _kl(mu_q, lv_q, mu_p.detach(), lv_p.detach())          # moves the posterior: free up to latent_free
        kl_p = _kl(mu_q.detach(), lv_q.detach(), mu_p, lv_p)          # moves the prior only
        extra = c["latent_beta"] * F.relu(kl_q - c["latent_free"]).mean() + c["latent_prior"] * kl_p.mean()
        self.stats = {"kl": float(kl_q.detach().mean())}
        return z, extra

    @staticmethod
    def _shift(v: torch.Tensor) -> torch.Tensor:
        """Patches [n, T, p] -> the patch before each [n, T, p], zeros before the first."""
        return torch.cat([torch.zeros_like(v[:, :1]), v[:, :-1]], 1)

    def _times(self, shape, device) -> torch.Tensor:
        c = self.config
        t = torch.sigmoid(torch.randn(shape, device=device))
        if c["grid_share"]:
            u = torch.rand(shape, device=device)
            t = torch.where(torch.rand(shape, device=device) < c["grid_share"], u ** c["grid_power"], t)
        return t

    def loss(self, stim_pA: torch.Tensor, volt_mV: torch.Tensor, support: torch.Tensor, ref_mV: torch.Tensor,
             mask: torch.Tensor | None = None, weight: torch.Tensor | None = None, input_noise: float = 0.0,
             parts: bool = False):
        """Flow-matching loss of windows that start at position 0: stimulus and voltage [n, T * patch] (pA, mV), support
        [n, K, L, 2] (pA, mV), reference heights [n] (mV), mask [n, T] of patches to score (default all), weight
        [n, T] per patch (default 1). The mean squared velocity error per value, weighted. parts: also the per-patch
        errors [n, T] (NaN where masked)."""
        c, p = self.config, self.patch
        n = stim_pA.shape[0]
        t_len = stim_pA.shape[1] // p
        v = self._v(self.stretch(volt_mV.float(), self.gain(ref_mV))).reshape(n, t_len, p)
        v = torch.nan_to_num(v)
        prev = self._shift(v)
        mask = torch.ones(n, t_len, dtype=torch.bool, device=v.device) if mask is None else mask.bool()
        mem, cell = self.support(support)
        extra = None
        if c["latent_dim"]:
            z, extra = self._latent_terms(stim_pA, volt_mV, mask, cell)
            cell = self._with_latent(cell, z)
        h = self.hidden(stim_pA, prev, (mem, cell), input_noise)
        weight = torch.ones(n, t_len, device=v.device) if weight is None else weight.float()
        with torch.autocast(v.device.type, enabled=False):
            # every patch, masked ones too: shapes that change with the mask fragment GPU memory (cs_v2 ran out of it)
            sel = mask.flatten()
            h, pv, tv = h.float().flatten(0, 1), prev.flatten(0, 1), v.flatten(0, 1)
            su = self._u(stim_pA.float()).flatten(0, 1)
            ctx = self.head.context(h, pv, su)
            x1 = encode(tv - pv[:, -1:], c["scale"], c["linear_scale"])
            k = c["draws"]
            z = torch.randn(k, *x1.shape, device=x1.device)
            t = self._times((k, x1.shape[0]), x1.device)
            xt = (1 - t[..., None]) * z + t[..., None] * x1
            pred = self.head(xt.flatten(0, 1), t.flatten(), ctx.repeat(k, 1)).reshape(k, *x1.shape)
            err = ((pred - (x1 - z)) ** 2).mean((0, 2))                                       # [n T]
            wt = weight.flatten() * sel
            total = (err * wt).sum() / wt.sum().clamp(min=1e-6)
            if extra is not None:
                self.stats["flow"] = float(total.detach())
                total = total + extra
            if not parts:
                return total
            per = torch.where(sel, err.detach(), float("nan"))
            return total, per.reshape(n, t_len)

    # ------------------------------------------------------------ simulation

    def _bound(self, clip: float | None) -> float | None:
        c = self.config
        return None if clip is None else float(encode(torch.tensor(float(clip)), c["scale"], c["linear_scale"]))

    @torch.no_grad()
    def _integrate(self, x: torch.Tensor, ctx: torch.Tensor, steps: int, solver: str,
                   bound: float | None) -> torch.Tensor:
        """From noise x [N, patch] to a patch's change from its anchor [N, patch] (model units), given the head's
        context [N, hidden]: `steps` Euler or Heun steps at the times (i / steps) ** grid_power, the predicted end point
        clipped to +/- bound (latent units). Only tensor work, so it can be captured as a CUDA graph."""
        c = self.config

        def v_at(x, t):
            v = self.head(x, torch.full(x.shape[:1], t, device=x.device), ctx)
            if bound is None:
                return v
            return ((x + (1 - t) * v).clamp(-bound, bound) - x) / (1 - t)

        times = [(i / steps) ** c["grid_power"] for i in range(steps + 1)]
        for i, (t, t_next) in enumerate(zip(times, times[1:])):
            dt = t_next - t
            v = v_at(x, t)
            if solver == "heun" and i < steps - 1:
                v = (v + v_at(x + dt * v, t_next)) / 2
            x = x + dt * v
        if bound is not None:
            x = x.clamp(-bound, bound)
        return decode(x, c["scale"], c["linear_scale"])

    def _graphed(self, n: int, steps: int, solver: str, bound: float | None, dev):
        """_integrate for n rows as a replayed CUDA graph: one launch instead of ~1,000 small ones per patch."""
        x_in = torch.zeros(n, self.patch, device=dev)
        ctx_in = torch.zeros(n, self.head.cond.out_features, device=dev)
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for _ in range(2):
                self._integrate(x_in, ctx_in, steps, solver, bound)
        torch.cuda.current_stream(dev).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = self._integrate(x_in, ctx_in, steps, solver, bound)

        def run(x, ctx):
            x_in.copy_(x)
            ctx_in.copy_(ctx)
            graph.replay()
            return out.clone()
        return run

    @torch.no_grad()
    def simulate(self, stim_pA: torch.Tensor, support: torch.Tensor, ref_mV: torch.Tensor,
                 prompt_mV: torch.Tensor | None = None, steps: int = 16, solver: str = "heun", clip: float | None = 6.5,
                 noise: float = 1.0, context: int | None = None, generator: torch.Generator | None = None,
                 autocast: bool = True, graph: bool = True, history_noise: float = 0.0, latent_noise: float = 1.0,
                 latent: torch.Tensor | None = None) -> torch.Tensor:
        """Voltage [n, L] (mV) for stimulus [n, L] (pA), drawn one patch at a time and fed back. prompt_mV [n, P]
        (P a multiple of patch, at most the context) is the recorded voltage of the first P samples: given, not drawn
        (its stimulus is stim_pA's first P values). The context is a sliding window of `context` tokens (default the
        trained length). noise scales the sampler's starting noise. graph: on CUDA, the head's sampling steps run as
        a CUDA graph (same result, several times faster). history_noise: noise (model units) on the voltage fed back,
        and the level a history_noise model is told. With a sweep latent, each sweep draws it once from the prior
        (its sd scaled by latent_noise), unless latent [n, latent_dim] gives it."""
        p = self.patch
        n, length = stim_pA.shape
        t_len = -(-length // p)
        stim = stim_pA.float()
        if t_len * p > length:
            stim = F.pad(stim, (0, t_len * p - length), mode="replicate")
        dev = stim.device
        n_prompt = 0 if prompt_mV is None else prompt_mV.shape[1] // p
        if prompt_mV is not None and (prompt_mV.shape[1] % p or n_prompt > (context or self.config["context"])
                                      or n_prompt > t_len):
            raise ValueError("the prompt must be a whole number of patches, within the context and the sweep")
        st = self.stepper(support.to(dev), ref_mV.to(dev), steps=steps, solver=solver, clip=clip, noise=noise,
                          context=context, generator=generator, autocast=autocast, graph=graph,
                          history_noise=history_noise, latent_noise=latent_noise, latent=latent)
        out = [st.prime(prompt_mV.to(dev), stim[:, :n_prompt * p])] if n_prompt else []
        out += [st.step(stim[:, t * p:(t + 1) * p]) for t in range(n_prompt, t_len)]
        return torch.cat(out, 1)[:, :length]

    def stepper(self, support: torch.Tensor, ref_mV: torch.Tensor, **kw) -> "SimStepper":
        """A simulation advanced one patch at a time by the caller (SimStepper): for stimuli that are not known
        ahead, such as synaptic currents computed from what the simulated cells have done so far."""
        with torch.no_grad():       # also picks the same attention kernels as simulate
            return SimStepper(self, support, ref_mV, **kw)


class SimStepper:
    """CausalSim.simulate one patch at a time: step(stimulus of the next patch, pA) -> its voltage (mV).

    The stimulus of a patch has to be given before its voltage is drawn (token t gets the stimulus of patch t), so a
    caller that computes the stimulus from the voltage (a synapse, a dynamic clamp) can use the voltage up to the end of
    the previous patch. The state is the sliding-window cache of every block, the cell's memory, and the last patch
    drawn (stretched model units). Arguments as simulate's; rows are independent cells, advanced together.

    cells [n] (optional): the support row each simulation row uses (support then holds m <= n cells, each used by the
    same number of rows). Rows of one cell share its memory (about 12.6 MB per cell with 8 support windows), which
    otherwise dominates the memory of large batches; each row is still its own simulation, with its own noise and
    cache. support_chunk: encode the support this many cells at a time (memory)."""

    def __init__(self, model: CausalSim, support: torch.Tensor, ref_mV: torch.Tensor, *, steps: int = 16,
                 solver: str = "heun", clip: float | None = 6.5, noise: float = 1.0, context: int | None = None,
                 generator: torch.Generator | None = None, autocast: bool = True, graph: bool = True,
                 history_noise: float = 0.0, latent_noise: float = 1.0, latent: torch.Tensor | None = None,
                 cells: torch.Tensor | None = None, support_chunk: int | None = None):
        if solver not in ("euler", "heun"):
            raise ValueError(f"solver must be euler or heun, got {solver!r}")
        m, c, p = model, model.config, model.patch
        dev = support.device
        self.order = self.inverse = None
        if cells is None:
            n, group = support.shape[0], 1
        else:
            cells = torch.as_tensor(cells, device=dev).long()
            n, counts = len(cells), torch.bincount(cells, minlength=support.shape[0])
            group = int(counts[0])
            if len(counts) != support.shape[0] or (counts != group).any() or group == 0:
                raise ValueError("every support cell must be used by the same number of rows")
            self.order = torch.argsort(cells, stable=True)      # rows in cell order inside
            self.inverse = torch.argsort(self.order)
            ref_mV = ref_mV.to(dev)[self.order]
            if latent is not None:
                latent = latent.to(dev)[self.order]
        self.model, self.n, self.device = m, n, dev
        self.g = m.gain(ref_mV.to(dev))
        self.w = context or c["context"]
        self.noise, self.generator = noise, generator
        self.autocast = autocast and dev.type == "cuda"
        self.caches = [{"W": self.w} for _ in m.blocks]
        self.sigma = torch.full((n,), float(history_noise), device=dev) if history_noise else None
        # made once: a tensor made from Python every patch waits for the GPU
        self._first, self._later = torch.ones(1, dtype=torch.bool, device=dev), torch.zeros(1, dtype=torch.bool,
                                                                                             device=dev)
        bound = m._bound(clip)
        if graph and dev.type == "cuda":
            self.draw = m._graphed(n, steps, solver, bound, dev)
        else:
            def draw(x, ctx):
                return m._integrate(x, ctx, steps, solver, bound)
            self.draw = draw
        with self._ac():
            if support_chunk:
                parts = [m.support(support[a:a + support_chunk]) for a in range(0, support.shape[0], support_chunk)]
                mem, cell = torch.cat([q[0] for q in parts]), torch.cat([q[1] for q in parts])
            else:
                mem, cell = m.support(support)
            if group > 1:
                cell = cell.repeat_interleave(group, 0)
            if c["latent_dim"]:
                if latent is None:
                    mu, lv = m._prior(cell)
                    eps = torch.randn(mu.shape, device=dev, generator=generator)
                    latent = mu + latent_noise * (0.5 * lv).exp() * eps
                cell = m._with_latent(cell, latent.to(dev))
            self.mem_kv = [b.memory(mem) for b in m.blocks]
        self.cell = cell
        self.prev = torch.zeros(n, 1, p, device=dev)
        self.t = 0                                   # patches so far (prompt included)

    def _in(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.order is None else x[self.order]

    def _out(self, x: torch.Tensor) -> torch.Tensor:
        return x if self.inverse is None else x[self.inverse]

    def _ac(self):
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.autocast)

    def _run(self, x: torch.Tensor, pos0: int) -> torch.Tensor:
        m = self.model
        for b, kv, cache in zip(m.blocks, self.mem_kv, self.caches):
            x = b(x, kv, pos0, cache)
        return m.norm(x)

    @torch.no_grad()
    def prime(self, prompt_mV: torch.Tensor, prompt_stim_pA: torch.Tensor) -> torch.Tensor:
        """Feed recorded voltage [n, P] (mV, P a multiple of patch, at most the context) and its stimulus [n, P] (pA)
        as the start, before any step. Returns the prompt as simulate does (through the stretch and back)."""
        m, p = self.model, self.model.patch
        k = prompt_mV.shape[1] // p
        if self.t:
            raise ValueError("prime comes before the first step")
        if prompt_mV.shape[1] % p or not 0 < k <= self.w or prompt_stim_pA.shape != prompt_mV.shape:
            raise ValueError("the prompt must be a whole number of patches, within the context, with its stimulus")
        v = m._v(m.stretch(self._in(prompt_mV.float().to(self.device)), self.g)).reshape(self.n, k, p)
        su = m._u(self._in(prompt_stim_pA.float().to(self.device)))
        with self._ac():
            first = torch.arange(k, device=self.device) == 0
            self._run(m._tokens(m._shift(v), first, su, self.cell, self.sigma), 0)
        self.prev, self.t = v[:, -1:], k
        return self._out(m.unstretch(m._mV(v.reshape(self.n, k * p)), self.g))

    @torch.no_grad()
    def step(self, stim_pA: torch.Tensor) -> torch.Tensor:
        """The stimulus of the next patch [n, patch] (pA) -> that patch's voltage [n, patch] (mV)."""
        m, p, dev = self.model, self.model.patch, self.device
        if stim_pA.shape != (self.n, p):
            raise ValueError(f"a step takes a stimulus of shape ({self.n}, {p}), got {tuple(stim_pA.shape)}")
        su = m._u(self._in(stim_pA.float().to(dev)))
        first = self._first if self.t == 0 else self._later
        with self._ac():
            h = self._run(m._tokens(self.prev, first, su, self.cell, self.sigma), self.t)
            with torch.autocast(dev.type, enabled=False):
                ctx = m.head.context(h[:, 0].float(), self.prev[:, 0], su[:, 0])
                x = self.noise * torch.randn(self.n, p, device=dev, generator=self.generator)
                new = self.prev[:, 0, -1:] + self.draw(x, ctx)
        self.prev, self.t = new[:, None], self.t + 1
        return self._out(m.unstretch(m._mV(new), self.g))


def n_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def save(model: CausalSim, path: Path, extra: dict | None = None) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    torch.save({"config": model.config, "state_dict": model.state_dict(), **(extra or {})}, path / MODEL_FILE)


def load(path: Path, device="cpu") -> CausalSim:
    st = torch.load(Path(path) / MODEL_FILE, map_location=device, weights_only=True)
    model = CausalSim(**st["config"]).to(device)
    model.load_state_dict(st["state_dict"])
    return model.eval()
