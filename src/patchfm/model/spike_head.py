"""Spike timing as its own forecast: a spike rate per horizon sample, trained with the van Rossum distance.

The quantile loss scores each time step on its own, so a forecast spike 1 ms off a recorded one pays twice
(a miss and a false spike) and the best median under timing uncertainty leaves spikes out. The van Rossum
(2001) distance compares spike trains after convolving them with exp(-t/tau), so a near miss costs little.

It isn't put on the voltage forecast itself. Fitting one voltage trace to time-jittered copies of real
recordings, adding the van Rossum loss kept more spikes for jitter up to ~1 ms, but beyond that it made
low hedging bumps that read as false spikes and scored worse than forecasting none: a single trace can't
say "a spike somewhere around here". A rate can, and the van Rossum loss of a rate is minimized by the
jitter-smoothed spike train itself, so the fitted rate kept the expected spike count at every jitter and
always beat forecasting no spikes (0.08 to 0.37 of the no-spike distance from 0.5 to 8 ms jitter).

SpikeHead reads the same forecast tokens as Chronos-2's quantile head (through a forward hook on it) and
outputs a rate per sample (softplus). Its last layers start at zero with a small constant rate, so a fresh
head changes nothing until it trains. Its loss flows into the shared backbone.

loss_kind "emd" trains it with an earth mover's distance instead (spike_emd.transport, counts kept): the mean over
the horizon of |N_pred(t) - N_true(t)|, the cumulative expected spikes against the recorded ones, in spikes. A
missed or extra spike costs the share of the horizon left after it, a spike moved by dt costs dt / horizon. Where
van Rossum's loss is minimized by the jitter-smoothed spike train (the expected rate), this one is minimized by the
median of the cumulative count at each time, so under timing jitter it puts sharp spikes at the median times: a
forecast of spike times rather than a rate. Not trained yet (2026-12-06).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from chronos.chronos2.layers import ResidualBlock
from torch import nn

from patchfm.model.spike_emd import transport

SPIKE_HEAD_FILE = "spike_head.pt"
LOSS_KINDS = ("vr", "emd")


def exp_filter(x: torch.Tensor, tau: float) -> torch.Tensor:
    """Causal convolution with exp(-t/tau) along the last axis (tau in samples), by FFT."""
    n = x.shape[-1]
    k = torch.exp(-torch.arange(n, device=x.device, dtype=x.dtype) / tau)
    return torch.fft.irfft(torch.fft.rfft(x, 2 * n) * torch.fft.rfft(k, 2 * n), 2 * n)[..., :n]


def van_rossum_loss(rate: torch.Tensor, train: torch.Tensor, tau: float) -> torch.Tensor:
    """Squared van Rossum distance per row [n] between a spike rate and a spike train [n, H] (expected spikes and
    spikes per sample; tau in samples): 2/tau times the integral of the squared difference of the filtered
    trains, including the decay after the horizon. The filtered trace decays exponentially between samples, so
    the integral is exact and an unmatched spike costs exactly 1, as in metrics.van_rossum."""
    with torch.autocast(rate.device.type, enabled=False):
        d2 = exp_filter(rate.float() - train.float(), tau) ** 2
        return -math.expm1(-2 / tau) * d2[..., :-1].sum(-1) + d2[..., -1]


class SpikeHead(nn.Module):
    def __init__(self, d_model: int, d_ff: int, patch: int, act: str, samples_per_ms: float, tau_ms: float = 5.0,
                 loss_weight: float = 1.0, base_rate_per_ms: float = 0.01, loss_kind: str = "vr"):
        super().__init__()
        if loss_kind not in LOSS_KINDS:
            raise ValueError(f"loss_kind must be one of {LOSS_KINDS}, got {loss_kind!r}")
        self.config = {"d_model": d_model, "d_ff": d_ff, "patch": patch, "act": act, "samples_per_ms": samples_per_ms,
                       "tau_ms": tau_ms, "loss_weight": loss_weight, "base_rate_per_ms": base_rate_per_ms,
                       "loss_kind": loss_kind}
        self.block = ResidualBlock(in_dim=d_model, h_dim=d_ff, out_dim=patch, act_fn_name=act)
        for layer in (self.block.output_layer, self.block.residual_layer):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        nn.init.constant_(self.block.output_layer.bias, math.log(math.expm1(base_rate_per_ms)))
        self.samples_per_ms = samples_per_ms
        self.tau = tau_ms * samples_per_ms               # samples
        self.loss_weight, self.loss_kind = loss_weight, loss_kind
        self.tokens = None                               # the quantile head's input, set by the hook

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Forecast tokens [n, patches, d_model] -> spike rate [n, patches * patch], expected spikes per sample.
        Runs in float32, like the quantile head."""
        with torch.autocast(tokens.device.type, enabled=False):
            return F.softplus(self.block(tokens.float())).flatten(1) / self.samples_per_ms

    def loss(self, rate: torch.Tensor, train: torch.Tensor) -> torch.Tensor:
        """Per row [n], rate and recorded train [n, H]: the squared van Rossum distance (loss_kind "vr") or the
        count-keeping earth mover's distance averaged over the horizon, in spikes ("emd")."""
        if self.loss_kind == "emd":
            return transport(rate, train, 1.0 / rate.shape[-1])
        return van_rossum_loss(rate, train, self.tau)


def attach_spike_head(model, rate_hz: float | None = None, config: dict | None = None, **kw) -> SpikeHead:
    """Give a Chronos2Model a spike_head submodule (so optimizer, EMA and grad clipping see it) and a forward
    hook on its quantile head that hands the head's input tokens to it. New heads need rate_hz; kw go to
    SpikeHead (tau_ms, loss_weight, base_rate_per_ms, loss_kind)."""
    if config is None:
        c = model.config
        config = {"d_model": c.d_model, "d_ff": c.d_ff, "patch": model.chronos_config.output_patch_size,
                  "act": c.dense_act_fn, "samples_per_ms": rate_hz * 1e-3, **kw}
    head = SpikeHead(**config).to(model.device)
    model.spike_head = head

    def keep_tokens(module, args, output):
        head.tokens = args[0]

    model.output_patch_embedding.register_forward_hook(keep_tokens)
    return head


def save_spike_head(model, path: Path) -> None:
    head = model.spike_head
    torch.save({"config": {**head.config, "loss_weight": head.loss_weight, "loss_kind": head.loss_kind},
                "state_dict": head.state_dict()},
               Path(path) / SPIKE_HEAD_FILE)


def load_spike_head(model, path: Path) -> bool:
    """Attach and load a saved spike head if path has one."""
    f = Path(path) / SPIKE_HEAD_FILE
    if not f.exists():
        return False
    st = torch.load(f, map_location=model.device, weights_only=True)
    attach_spike_head(model, config=st["config"]).load_state_dict(st["state_dict"])
    return True
