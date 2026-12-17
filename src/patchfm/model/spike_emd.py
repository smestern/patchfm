"""Spike timing on the voltage forecast itself: an earth mover's distance between spike trains.

The quantile loss scores each time step on its own, so a forecast spike 1 ms off a recorded one pays twice (a miss
and a false spike) and the best median under timing uncertainty leaves spikes out. After Sihn & Kim (2019, Front.
Comput. Neurosci. 13:82), spike trains are compared by the earth mover's distance (1-Wasserstein): how far spike
mass has to move in time to turn one train into the other. In 1D that is the area between the two cumulative
trains (Cohen 1999), so it is exact, O(H) and differentiable with a cumsum.

The paper scales each train to unit mass, which makes the distance blind to firing rate. That doesn't work for a
forecast. A median can commit to the spikes its context predicts, the first few, and not to the later ones, and
scaled to unit mass such a partial train is all early mass against a recording spread over the horizon. It scored
worse than forecasting none: on c2_ft_v5's val medians, removing their spikes lowered the scaled distance in 71% of
the windows that had any (though by van Rossum they were good spikes), and in two chronos-2-small runs the loss
wiped out the early spikes the quantile loss alone keeps (early coincidence 0.47 -> 0 by step 500).

So the trains keep their counts: the distance is the area between the cumulative spike counts, sum_t |N_pred(t) -
N_true(t)| dt, in spike-ms. A spike moved by dt costs dt; a missing or extra spike at time t costs the time left in
the horizon (as if moved to its end), so an early miss costs most, and a train that is right early and incomplete
later pays only for what it misses (removing the v5 medians' spikes raised this distance in 98% of those windows).
Over time-jittered recordings it is still minimized by sharp spikes, not a smeared bump: per time step it is the
absolute error of the count so far, minimized by its median.

Both trains come from one soft spike operator (soft_spikes), applied to the median forecast and to the recording,
so the loss is 0 when they agree. Each excursion from below theta - rearm to above theta counts as one spike, with
the sigmoid((v - theta) / width) of its peak: a Schmitt trigger. On v5's val medians a plain count of threshold
crossings found 1765 where there were 114 spikes, from ripple on medians that follow traces sitting at the
threshold (depolarization block, 000008's plateau trains); the reset level keeps that out.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F


def soft_spikes(v: torch.Tensor, v0: torch.Tensor, theta: float, width: float, rearm: float,
                hard: bool = False) -> torch.Tensor:
    """Voltage [n, H] and its last context value [n] (mV) -> soft spike train [n, H].

    s = sigmoid((v - theta) / width), rescaled to start from 0 at the floor theta - rearm / 2. The trace is cut into
    excursions, each starting where it drops below theta - rearm, and each new maximum of s within an excursion
    adds its rise at that sample. An excursion so adds s(peak): ~1 for a spike well above theta, a fraction for a
    bump that nears it, nothing for one that stays below the floor, and nothing more for ripple, however often it
    crosses theta. The excursion boundaries carry no gradient; the rises do, so the gradient raises or lowers bumps
    above the floor and moves their rising edges in time.

    The floor matters: without it, an excursion added s(peak) - s(where it started), and in training (chronos-2-small,
    500 steps) the median learnt to sit just below theta - rearm, where its ripple restarted excursions and added
    mass at every crossing, and to deepen troughs, which raised every later spike's count.

    hard: whole spikes forward, soft gradient backward (straight-through). An excursion counts 1 at the sample where
    its s first reaches 0.5, and 0 if it never does; the gradient is the soft one's. With soft counts, a median
    trained on the transport learnt to hedge where timing is uncertain (c2_ft_v8*: later spikes in a tonic train
    shrank into half-height bumps, each worth a fraction of a spike, and van Rossum went past forecasting none);
    counted whole, a bump earns nothing until it is a spike, and a spike nothing more for being taller.
    """
    x = torch.cat([v0[:, None], v], dim=-1).double()      # double: the running max below is offset per excursion
    floor = torch.sigmoid(torch.tensor(-rearm / 2 / width, dtype=x.dtype))
    s = F.relu(torch.sigmoid((x - theta) / width) - floor) / (1 - floor)
    with torch.no_grad():
        below = x < theta - rearm
        starts = below & ~F.pad(below[:, :-1], (1, 0))
        seg = 2.0 * torch.cumsum(starts, dim=-1)            # s < 1, so each excursion's max starts afresh
    m = torch.cummax(s + seg, dim=-1).values - seg
    soft = F.relu(torch.diff(m, dim=-1))
    if hard:
        with torch.no_grad():
            whole = ((m[:, :-1] < 0.5) & (m[:, 1:] >= 0.5)).to(soft.dtype)
        soft = soft + (whole - soft).detach()
    return soft.to(v.dtype)


def transport(pred: torch.Tensor, train: torch.Tensor, dt: float) -> torch.Tensor:
    """Earth mover's distance per row [n] between two spike trains [n, H] (spikes per sample) with their counts
    kept: sum_t |N_pred(t) - N_true(t)| dt over the cumulative counts, in spikes x the units of dt. Spikes one train
    has and the other lacks are moved to the end of the horizon. For trains of equal count k it is k times the
    unit-mass distance of metrics.emd."""
    with torch.autocast(pred.device.type, enabled=False):
        return (torch.cumsum(pred.float(), -1) - torch.cumsum(train.float(), -1)).abs().sum(-1) * dt


@dataclass
class SpikeEMD:
    """The spike-timing loss on the median voltage forecast, added to the quantile loss by chronos2.forward: weight x
    mean over current-clamp windows of transport() (spike-ms) between the soft spikes (soft_spikes(theta_mV,
    width_mV, rearm_mV, hard)) of the median and of the recording. dt_ms is the sample period."""
    weight: float = 0.0
    theta_mV: float = 0.0
    width_mV: float = 5.0
    rearm_mV: float = 20.0
    dt_ms: float = 0.04
    hard: bool = False

    def spikes(self, v: torch.Tensor, v0: torch.Tensor) -> torch.Tensor:
        return soft_spikes(v, v0, self.theta_mV, self.width_mV, self.rearm_mV, self.hard)

    def terms(self, pred: torch.Tensor, true: torch.Tensor, v0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(distance in spike-ms [n], |spike count error| [n], the latter for the log) between the median forecast
        pred [n, H] and the recording true [n, H], with v0 [n] the last context value (all mV)."""
        with torch.autocast(pred.device.type, enabled=False):
            s, t = self.spikes(pred.float(), v0.float()), self.spikes(true.float(), v0.float()).detach()
            return transport(s, t, self.dt_ms), (s.sum(-1) - t.sum(-1)).abs()

    def loss(self, distance: torch.Tensor, count_err: torch.Tensor | None = None) -> torch.Tensor:
        return self.weight * distance.mean()

    def to_dict(self) -> dict:
        return asdict(self)
