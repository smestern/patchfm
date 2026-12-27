"""Sample trajectories instead of quantiles: a noise-driven head trained with the energy score.

Quantiles are scored one time step at a time. Once spike timing is uncertain by more than a spike's width, the median
at every step is subthreshold, so a median trace never looks like a recording, and a spike loss on it learns to hedge
(c2_ft_v8*: later spikes shrank into fractional bumps and ripple). A forecast of whole trajectories can commit to
sharp spikes in every sample and carry the timing uncertainty in how the samples differ.

SampleHead reads the forecast tokens of Chronos-2's quantile head (a forward hook, as the spike head does) and maps
them, with noise, to m sample trajectories: a noise vector per sample (and with local_noise one per patch) goes onto
the tokens, a few transformer layers mix them across all horizon patches (so a sample is one coherent trajectory, not
independent patches), and a residual block gives each patch's 16 values as an offset from the median forecast. The
offset's last layer starts at zero, so a fresh head's samples are the median, and the energy score's spread term
pulls them apart.

The loss is the energy score (Gneiting & Raftery 2007), a proper scoring rule for multivariate forecasts:
ES = E||X - y|| - E||X - X'|| / 2, from the m samples of each window (the unbiased pairwise mean). In one dimension
it is the CRPS; over a whole horizon it scores trajectories jointly, so a correct spike 2 ms early is a small
distance, not a miss plus a false spike. With spike_weight > 0 the same score is added on the soft spike trains
(spike_emd.soft_spikes) after van Rossum's exp(-t/tau) filter, scaled so that its squared norm is the van Rossum
distance: the energy score of a Euclidean distance is still proper, so this rewards samples whose spike trains are
distributed like the recordings', where van Rossum on one median trace rewards hedging.

diff_lags / diff_weight add the energy score of the samples' differences at those lags (x[t + k] - x[t]). Over a
4096-step horizon the plain energy score sees little more than norms: among "median + independent noise" forecasts it
is minimized by white noise with the median's RMS error as its sd, and it scores that about as well as samples of the
right shape (c2_smp_v1: 6k steps made exactly that, every sample a band of white noise, hundreds of dV/dt "spikes").
Scored on differences too, white noise has the wrong roughness at every lag and loses (Scheuerer & Hamill 2015 pair
the energy score with their variogram score for the same weakness). Each term is a proper score of a linear transform
of the trajectory, so the sum stays proper.

FlowHead (kind "flow") replaces the energy score with conditional flow matching (Lipman et al. 2023; the per-token
head of Sundial, Liu et al. 2025, is one). Two energy-score heads found the score's blind spots instead of learning
traces: white noise with the median's RMS error as its sd (c2_smp_v1), then, with differences scored as well, constant
offsets per sample, which differences can't see (c2_smp_v2). Flow matching fits the whole conditional distribution with
a regression loss, so there is no summary statistic to game: x1 is the residual from the median, as
asinh(residual / scale) (transform "arcsinh") or residual / scale ("linear"), x_t = (1 - t) z + t x1 for noise z and a time t (logit-normal), and the head learns the velocity x1 - z from x_t, t and
the forecast tokens. Sampling integrates that velocity from noise (t = 0) to data (t = 1) in `steps` Euler steps. The
head mixes all horizon patches with self-attention, so a sample is one trajectory. Only sampling needs the steps, and
only evaluation samples; training costs one pass of the head per noise draw.

The residual is heavy-tailed: on 128 val windows of c2_ft_v7 its sd (model units) was 0.039 without spikes and 0.37
with them, its median |value| 0.015 (0.3 mV) and its 99.9% quantile 3.0 (55 mV). Linearly scaled, either the
subthreshold part sits below the noise or spikes are 30 sd out; asinh(residual / 0.02) puts them at ~0.7 and ~5.7.
The price is in the tails: sinh is exponential there, so a latent error of 1 at a spike peak is a factor of e in mV,
and c2_flow_v1's samples had spikes to +400 mV (recorded: ~+35). `clip` bounds the residual (model units) when
sampling: at every step the predicted end point x + (1 - t) v is clipped to encode(+/- clip) and the velocity
recomputed from it (the x0 clipping of diffusion samplers). `solver` "heun" takes second-order steps.

The same tails make spikes jagged: a latent jitter of fixed size grows with the distance from the median (c2_flow_v3:
0.05 mV near it, 3 mV at a spike's peak), and only 1% of its sampled spikes pass a shape check that 91% of recorded
ones do. `lowpass_khz` smooths the finished samples (zero phase, so spike times stay put); at 3 kHz 67% pass. Smoothing
the latent trace before decoding instead gave no better trade of peak height for smoothness.

Transform "arcsinh_linear" goes for the cause: x1 = asinh(r / scale) + r / linear_scale. Near the median it is the same
as arcsinh; far out the linear term takes over, so a latent error costs a fixed number of mV instead of a fixed
fraction of the distance. With linear_scale 1 (18.5 mV) a latent error of 0.1 at a typical recorded peak is 1.4 mV,
where arcsinh makes it 5.4 (c2_flow_v3's spikes varied in height by 8-10 mV within a trace, recorded ones by 0.4).
It has no closed-form inverse; decode solves for it.

The slow shape of a trace, and whether it spikes, is decided at the very start of sampling: averaged over a long
horizon the noise is small, so the slow part of x1 shows through x_t already at t ~ 0.01. Logit-normal times hardly
ever fall there (0.2% before 0.05, 0.005% before 0.02). c2_flow_v4 kept improving at every t >= 0.1 from step 10,000 to
30,000, but at t = 0 its loss on quiet windows went from 1.15 to 1.44 and the end point it predicted, which can't depend
on the noise yet, varied with it by 0.58 instead of 0.34; quiet windows with a false spike went from 7% to 12%. The
mean loss fell all the while. `grid_share` trains a share of the draws at times spread like the sampler's, u^grid_power.
`t_min` is the remedy for a head trained without: until then, sampling uses the end point predicted at t_min. It still
helped one trained with (c2_flow_v5, 0.05 instead of 0): spikes 1.7 mV too tall instead of 4.8 mV too short, 7.8 per
spiking window instead of 7.3 (recorded 8.0).

local_noise is off by default: with independent noise per patch (c2_smp_smoke, 300 steps) the samples grew jagged
5-10 mV blips on quiet traces, patches varying on their own, which the dV/dt detector counts as spikes. With one
noise vector per sample, any variation has to come out of the transformer as one trajectory.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
from chronos.chronos2.layers import ResidualBlock
from scipy.signal import bessel, sosfiltfilt
from torch import nn

from patchfm.model.spike_emd import soft_spikes
from patchfm.model.spike_head import exp_filter

SAMPLE_HEAD_FILE = "sample_head.pt"


class SampleHead(nn.Module):
    kind = "energy"

    def __init__(self, d_model: int, patch: int, act: str, samples_per_ms: float, n_samples: int = 8,
                 width: int = 256, layers: int = 3, heads: int = 4, noise_dim: int = 32, weight: float = 1.0,
                 spike_weight: float = 0.0, tau_ms: float = 5.0, theta_mV: float = 0.0, width_mV: float = 5.0,
                 rearm_mV: float = 20.0, detach_tokens: bool = False, local_noise: bool = False,
                 diff_lags: tuple = (), diff_weight: float = 0.0):
        super().__init__()
        self.config = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        self.inp = nn.Linear(d_model, width)
        self.noise_global = nn.Linear(noise_dim, width)
        self.noise_local = nn.Linear(noise_dim, width)
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.out = ResidualBlock(in_dim=width, h_dim=4 * width, out_dim=patch, act_fn_name=act)
        for lin in (self.out.output_layer, self.out.residual_layer):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)
        self.patch, self.noise_dim, self.n_samples, self.local_noise = patch, noise_dim, n_samples, local_noise
        self.samples_per_ms = samples_per_ms
        self.weight, self.spike_weight, self.detach_tokens = weight, spike_weight, detach_tokens
        self.diff_lags, self.diff_weight = tuple(int(k) for k in diff_lags), diff_weight
        self.tokens = None                               # the quantile head's input, set by the hook

    def forward(self, tokens: torch.Tensor, median: torch.Tensor, m: int | None = None,
                generator: torch.Generator | None = None) -> torch.Tensor:
        """Forecast tokens [n, P, d_model] and the median forecast [n, H <= P * patch] (model units) -> m samples
        [n, m, H]. Runs in float32."""
        m = m or self.n_samples
        if self.detach_tokens:
            tokens = tokens.detach()
        n, p, _ = tokens.shape
        with torch.autocast(tokens.device.type, enabled=False):
            h = self.inp(tokens.float())[:, None]                                          # [n, 1, P, w]
            zg = torch.randn(n, m, 1, self.noise_dim, device=h.device, generator=generator)
            h = h + self.noise_global(zg)                                                  # [n, m, P, w]
            if self.local_noise:
                h = h + self.noise_local(torch.randn(n, m, p, self.noise_dim, device=h.device, generator=generator))
            h = self.norm(self.mix(h.reshape(n * m, p, -1)))
            offset = self.out(h).reshape(n, m, p * self.patch)[..., :median.shape[-1]]
            return median.float()[:, None] + offset

    def saved_config(self) -> dict:
        return {**self.config, "weight": self.weight, "spike_weight": self.spike_weight, "n_samples": self.n_samples,
                "detach_tokens": self.detach_tokens, "diff_lags": list(self.diff_lags), "diff_weight": self.diff_weight}

    def spike_trace(self, v_mV: torch.Tensor, v0_mV: torch.Tensor) -> torch.Tensor:
        """Voltage [..., H] and last context value [...] (mV) -> soft spikes after the van Rossum filter, scaled so
        that the squared Euclidean distance between two traces is (about) their van Rossum distance."""
        c = self.config
        shape = v_mV.shape
        s = soft_spikes(v_mV.reshape(-1, shape[-1]), v0_mV.reshape(-1), c["theta_mV"], c["width_mV"], c["rearm_mV"])
        tau = c["tau_ms"] * self.samples_per_ms
        return (exp_filter(s, tau) * math.sqrt(-math.expm1(-2 / tau))).reshape(shape)


def _time_embedding(t: torch.Tensor, dim: int = 64) -> torch.Tensor:
    """t [...] in [0, 1] -> sinusoidal features [..., dim]."""
    freqs = torch.exp(-math.log(1000.0) * torch.arange(dim // 2, device=t.device) / (dim // 2))
    a = 1000.0 * t[..., None] * freqs
    return torch.cat([a.sin(), a.cos()], dim=-1)


def _position_embedding(p: int, dim: int, device) -> torch.Tensor:
    """Sinusoidal encoding [p, dim] of patch positions 0..p-1."""
    freqs = torch.exp(-math.log(10000.0) * torch.arange(dim // 2, device=device) / (dim // 2))
    a = torch.arange(p, device=device, dtype=torch.float32)[:, None] * freqs
    return torch.cat([a.sin(), a.cos()], dim=-1)


def lowpass(x: torch.Tensor, samples_per_ms: float, cutoff_khz: float) -> torch.Tensor:
    """x [..., H] through a 4-pole Bessel low-pass run forwards and backwards (zero phase), as scipy's sosfiltfilt: -3 dB
    at cutoff_khz per pass. Applied as its (symmetric) impulse response, with odd reflection at the ends, so the first
    and last values stay as they are."""
    if not 0 < 2 * cutoff_khz < samples_per_ms:
        raise ValueError(f"cutoff_khz must lie between 0 and {samples_per_ms / 2:g} kHz, got {cutoff_khz:g}")
    half = min(math.ceil(4 * samples_per_ms / cutoff_khz), x.shape[-1] - 1)
    if half < 1:
        return x
    pulse = np.zeros(8 * half + 1)
    pulse[4 * half] = 1.0
    k = sosfiltfilt(bessel(4, cutoff_khz, fs=samples_per_ms, output="sos", norm="mag"), pulse)[3 * half:5 * half + 1]
    k = torch.as_tensor(k / k.sum(), dtype=x.dtype, device=x.device)
    left = 2 * x[..., :1] - x[..., 1:half + 1].flip(-1)
    right = 2 * x[..., -1:] - x[..., -half - 1:-1].flip(-1)
    padded = torch.cat([left, x, right], dim=-1)
    return nn.functional.conv1d(padded.reshape(-1, 1, padded.shape[-1]), k[None, None]).reshape(x.shape)


TRANSFORMS = ("arcsinh", "linear", "arcsinh_linear")


class FlowHead(nn.Module):
    kind = "flow"

    def __init__(self, d_model: int, patch: int, act: str, samples_per_ms: float, n_samples: int = 8,
                 width: int = 256, layers: int = 3, heads: int = 4, weight: float = 1.0, steps: int = 32,
                 draws: int = 4, scale: float = 0.02, transform: str = "arcsinh", detach_tokens: bool = False,
                 solver: str = "euler", clip: float | None = None, lowpass_khz: float | None = None,
                 linear_scale: float = 1.0, t_min: float = 0.0, grid_power: float = 1.0, grid_share: float = 0.0):
        super().__init__()
        self.config = {k: v for k, v in locals().items() if k not in ("self", "__class__")}
        self.inp_tokens = nn.Linear(d_model, width)
        self.inp_median = nn.Linear(patch, width)
        self.inp_x = nn.Linear(patch, width)
        self.time = nn.Sequential(nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(width, heads, 4 * width, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.mix = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, patch)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.set_transform(transform, scale, linear_scale)
        self.patch, self.samples_per_ms = patch, samples_per_ms
        self.n_samples, self.weight, self.steps, self.draws = n_samples, weight, steps, draws
        self.detach_tokens = detach_tokens
        if solver not in ("euler", "heun"):
            raise ValueError(f"solver must be euler or heun, got {solver!r}")
        self.solver, self.clip, self.lowpass_khz = solver, clip, lowpass_khz
        self.t_min, self.grid_power, self.grid_share = t_min, grid_power, grid_share
        self.tokens = None                               # the quantile head's input, set by the hook

    def set_transform(self, transform: str, scale: float, linear_scale: float = 1.0) -> None:
        """The residual's scale (see encode). A trained head's weights belong to the one it was trained with."""
        if transform not in TRANSFORMS:
            raise ValueError(f"transform must be one of {TRANSFORMS}, got {transform!r}")
        self.transform, self.scale, self.linear_scale = transform, scale, linear_scale

    def transform_label(self) -> str:
        return {"arcsinh": f"asinh(residual / {self.scale:g})", "linear": f"residual / {self.scale:g}",
                "arcsinh_linear": f"asinh(residual / {self.scale:g}) + residual / {self.linear_scale:g}"}[self.transform]

    def saved_config(self) -> dict:
        return {**self.config, "transform": self.transform, "scale": self.scale, "linear_scale": self.linear_scale,
                "weight": self.weight, "n_samples": self.n_samples, "steps": self.steps,
                "draws": self.draws, "detach_tokens": self.detach_tokens, "solver": self.solver, "clip": self.clip,
                "lowpass_khz": self.lowpass_khz, "t_min": self.t_min, "grid_power": self.grid_power,
                "grid_share": self.grid_share}

    def encode(self, residual: torch.Tensor) -> torch.Tensor:
        x = residual / self.scale
        if self.transform == "linear":
            return x
        x = torch.asinh(x)
        return x + residual / self.linear_scale if self.transform == "arcsinh_linear" else x

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        if self.transform == "arcsinh_linear":
            # |x| = u + a sinh(u) for u = asinh(|r| / scale): increasing and convex, and both starting guesses are at or
            # above the root, so Newton's steps go down to it
            a, y = self.scale / self.linear_scale, x.abs()
            u = torch.minimum(y, torch.asinh(y / a))
            for _ in range(12):
                u = u - (u + a * torch.sinh(u) - y) / (1 + a * torch.cosh(u))
            x = torch.sign(x) * u
        return self.scale * (x if self.transform == "linear" else torch.sinh(x))

    def _patches(self, x: torch.Tensor, p: int) -> torch.Tensor:
        """[..., H <= p * patch] -> [..., p, patch], zero padded."""
        x = nn.functional.pad(x, (0, p * self.patch - x.shape[-1]))
        return x.reshape(*x.shape[:-1], p, self.patch)

    def _condition(self, tokens: torch.Tensor, median: torch.Tensor) -> torch.Tensor:
        """Tokens [n, P, d_model] and median [n, H] -> conditioning [n, P, width], in float32. A position encoding of
        the patches is added: self-attention alone can't tell them apart (a toy head without it put its one spike in
        any patch, the timing sd of a uniform draw over the whole horizon)."""
        if self.detach_tokens:
            tokens = tokens.detach()
        p = tokens.shape[1]
        h = self.inp_tokens(tokens.float()) + self.inp_median(self._patches(median.float(), p))
        return h + _position_embedding(p, h.shape[-1], h.device)

    def velocity(self, cond: torch.Tensor, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Conditioning [n, P, w], states x [n, k, P * patch], times t [n, k] -> velocities [n, k, P * patch]."""
        n, k, _ = x.shape
        p = cond.shape[1]
        h = cond[:, None] + self.inp_x(x.reshape(n, k, p, self.patch)) + self.time(_time_embedding(t))[:, :, None]
        h = self.norm(self.mix(h.reshape(n * k, p, -1)))
        return self.out(h).reshape(n, k, p * self.patch)

    def _times(self, n: int, k: int, device) -> torch.Tensor:
        """Training times [n, k]: logit-normal, but for a share grid_share of them, which fall as the sampler's do."""
        t = torch.sigmoid(torch.randn(n, k, device=device))
        if self.grid_share:
            on_grid = torch.rand(n, k, device=device) < self.grid_share
            t = torch.where(on_grid, torch.rand(n, k, device=device) ** self.grid_power, t)
        return t

    def loss(self, tokens: torch.Tensor, median: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Flow-matching loss (mean squared velocity error per target step) of tokens [n, P, d_model], the median [n, H]
        and the target [n, H] (model units; NaN steps left out), over `draws` noise draws per row."""
        with torch.autocast(tokens.device.type, enabled=False):
            p = tokens.shape[1]
            median = median.detach().float()
            cond = self._condition(tokens, median)
            ok = self._patches(torch.isfinite(target).float(), p).flatten(-2)[:, None]      # [n, 1, P * patch]
            x1 = self._patches(torch.nan_to_num(self.encode(target.float() - median)), p).flatten(-2)[:, None]
            n, k = x1.shape[0], self.draws
            z = torch.randn(n, k, x1.shape[-1], device=x1.device)
            t = self._times(n, k, x1.device)
            xt = (1 - t[..., None]) * z + t[..., None] * x1
            err = (self.velocity(cond, xt, t) - (x1 - z)) ** 2 * ok
            return err.sum() / (ok.sum() * k).clamp(min=1)

    @torch.no_grad()
    def forward(self, tokens: torch.Tensor, median: torch.Tensor, m: int | None = None,
                generator: torch.Generator | None = None) -> torch.Tensor:
        """m samples [n, m, H] (model units), by integrating the velocity from noise in `steps` Euler (or Heun) steps,
        at the times (i / steps) ** grid_power. The predicted end point is clipped to +/- clip (residual, model units)
        if clip is set, and the samples are low-passed at lowpass_khz if that is."""
        m = m or self.n_samples
        with torch.autocast(tokens.device.type, enabled=False):
            p = tokens.shape[1]
            cond = self._condition(tokens, median)
            x = torch.randn(tokens.shape[0], m, p * self.patch, device=tokens.device, generator=generator)
            bound = None if self.clip is None else float(self.encode(torch.tensor(float(self.clip))))

            def v_at(x, t):
                # before t_min: the end point predicted at t_min, from the state rescaled to the noise level there
                s = max(t, self.t_min)
                xs = x if s == t else x * ((1 - s) / (1 - t))
                v = self.velocity(cond, xs, torch.full(x.shape[:2], s, device=x.device))
                if s == t and bound is None:
                    return v
                end = xs + (1 - s) * v
                return ((end if bound is None else end.clamp(-bound, bound)) - x) / (1 - t)

            times = [(i / self.steps) ** self.grid_power for i in range(self.steps + 1)]
            for i, (t, t_next) in enumerate(zip(times, times[1:])):
                dt = t_next - t
                v = v_at(x, t)
                if self.solver == "heun" and i < self.steps - 1:
                    v = (v + v_at(x + dt * v, t_next)) / 2
                x = x + dt * v
            if bound is not None:
                x = x.clamp(-bound, bound)
            samples = median.float()[:, None] + self.decode(x[..., :median.shape[-1]])
            return lowpass(samples, self.samples_per_ms, self.lowpass_khz) if self.lowpass_khz else samples


HEADS = {"energy": SampleHead, "flow": FlowHead}


def energy_score(samples: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per row [n]: E||X - y|| - E||X - X'|| / 2 over samples [n, m, H] (m >= 2) and target [n, H]; NaN target
    steps are left out of every norm."""
    with torch.autocast(samples.device.type, enabled=False):
        x, y = samples.float(), target.float()
        ok = torch.isfinite(y)
        x = torch.where(ok[:, None], x, 0.0)
        y = torch.where(ok, y, 0.0)
        fit = torch.sqrt(((x - y[:, None]) ** 2).sum(-1) + eps).mean(1)
        m = x.shape[1]
        d = torch.sqrt(((x[:, :, None] - x[:, None]) ** 2).sum(-1) + eps)                   # [n, m, m]
        spread = (d.sum((1, 2)) - d.diagonal(dim1=1, dim2=2).sum(-1)) / (m * (m - 1))
        return fit - spread / 2


def diff_energy_score(samples: torch.Tensor, target: torch.Tensor, lags) -> torch.Tensor:
    """Per row [n]: the sum over lags k of the energy score of x[..., k:] - x[..., :-k] (samples [n, m, H], target
    [n, H])."""
    out = torch.zeros(samples.shape[0], device=samples.device)
    for k in lags:
        out = out + energy_score(samples[..., k:] - samples[..., :-k], target[..., k:] - target[..., :-k])
    return out


def attach_sample_head(model, rate_hz: float | None = None, config: dict | None = None, kind: str = "energy",
                       **kw) -> SampleHead | FlowHead:
    """Give a Chronos2Model a sample_head submodule (a SampleHead, kind "energy", or a FlowHead, kind "flow") and a
    forward hook on its quantile head that hands the head's input tokens to it. New heads need rate_hz; kw go to the
    head's class. A saved config carries its kind (none: "energy")."""
    if config is None:
        c = model.config
        config = {"d_model": c.d_model, "patch": model.chronos_config.output_patch_size, "act": c.dense_act_fn,
                  "samples_per_ms": rate_hz * 1e-3, **kw}
    else:
        config = dict(config)
        kind = config.pop("kind", "energy")
    if kind not in HEADS:
        raise ValueError(f"sample head kind must be one of {tuple(HEADS)}, got {kind!r}")
    head = HEADS[kind](**config).to(model.device)
    model.sample_head = head

    def keep_tokens(module, args, output):
        head.tokens = args[0]

    model.output_patch_embedding.register_forward_hook(keep_tokens)
    return head


def save_sample_head(model, path: Path) -> None:
    head = model.sample_head
    torch.save({"config": {**head.saved_config(), "kind": head.kind}, "state_dict": head.state_dict()},
               Path(path) / SAMPLE_HEAD_FILE)


def load_sample_head(model, path: Path) -> bool:
    """Attach and load a saved sample head if path has one."""
    f = Path(path) / SAMPLE_HEAD_FILE
    if not f.exists():
        return False
    st = torch.load(f, map_location=model.device, weights_only=True)
    attach_sample_head(model, config=st["config"]).load_state_dict(st["state_dict"])
    return True
