"""Spikes of simulated cells, found one patch at a time as the voltage is drawn."""

from __future__ import annotations

import torch


class SpikeDetector:
    """A spike is the first sample at or above theta_mV after the voltage has been below rearm_mV (theta > rearm).

    The armed state carries across patches, so a spike whose upstroke spans two patches counts once. Vectorised over
    the samples of a patch: the state before each sample is set by the last arming (below rearm) or disarming (at or
    above theta) sample before it."""

    def __init__(self, n: int, theta_mV: float = -10.0, rearm_mV: float = -30.0, device="cpu"):
        if rearm_mV >= theta_mV:
            raise ValueError("rearm_mV must be below theta_mV")
        self.theta, self.rearm = theta_mV, rearm_mV
        self.armed = torch.ones(n, dtype=torch.bool, device=device)

    def reset(self, v_mV: torch.Tensor) -> None:
        """Armed unless the last voltage [n, L] (e.g. a prompt) ends at or above theta without coming down."""
        self.armed = torch.ones(v_mV.shape[0], dtype=torch.bool, device=v_mV.device)
        self(v_mV)

    def __call__(self, v_mV: torch.Tensor) -> torch.Tensor:
        """Voltage [n, L] (mV) of the next patch -> spikes [n, L] bool."""
        above, below = v_mV >= self.theta, v_mV < self.rearm
        j = torch.arange(v_mV.shape[1], device=v_mV.device).expand_as(v_mV)
        last = torch.where(above | below, j, -1).cummax(1).values              # last event at or before each sample
        before = torch.cat([torch.full_like(last[:, :1], -1), last[:, :-1]], 1)
        state = torch.where(before >= 0, below.gather(1, before.clamp(min=0)), self.armed[:, None])
        spikes = above & state
        end = last[:, -1]
        self.armed = torch.where(end >= 0, below.gather(1, end.clamp(min=0)[:, None])[:, 0], self.armed)
        return spikes
