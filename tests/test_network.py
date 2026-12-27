"""Networks of simulated cells (patchfm.network): the synapse ODE, spike detection, and whole runs with a stand-in cell."""

import math

import numpy as np
import pytest
import torch

from patchfm.network import Background, Connection, Network, SpikeDetector, SynapseBank, run, spike_times_ms
from patchfm.network.synapses import RECEPTORS, mg_block, peak_norm

P, RATE = 32, 25_000.0
DT = 1000.0 / RATE


def kernel(n, tau_r, tau_d, w):
    t = np.arange(n) * DT
    return w * peak_norm(tau_r, tau_d) * (np.exp(-t / tau_d) - np.exp(-t / tau_r))


def spikes_at(n, samples):
    s = torch.zeros(n, P, dtype=torch.bool)
    for row, j in samples:
        s[row, j] = True
    return s


def test_one_spike_opens_a_difference_of_exponentials():
    for name, w in (("AMPA", 2.0), ("GABA_A", 3.0), ("NMDA", 1.0)):
        r = RECEPTORS[name]
        bank = SynapseBank(1, 1, [0], [0], [name], [w], [1.6], dtype=torch.float64)
        k = bank.names.index(name)
        g0 = bank.conductance()
        assert g0.abs().max() == 0
        bank.push(spikes_at(1, [(0, 5)]))              # patch 0, sample 5: arrives at 5 + 40 = 45
        g = torch.cat([bank.conductance() for _ in range(200)], -1)[0, k].numpy()
        start = 45 - P
        assert np.abs(g[:start + 1]).max() < 1e-12
        np.testing.assert_allclose(g[start:], kernel(len(g) - start, r.tau_rise_ms, r.tau_decay_ms, w)[:len(g) - start],
                                   rtol=1e-9, atol=1e-12)
        if name == "AMPA":
            assert g.max() == pytest.approx(w, rel=0.01)


def test_the_current_has_the_sign_of_the_driving_force():
    bank = SynapseBank(2, 2, [0, 1], [0, 1], ["AMPA", "GABA_A"], [2.0, 2.0], [1.28, 1.28])
    bank.conductance()
    bank.push(spikes_at(2, [(0, 0), (1, 0)]))
    i, g = bank.current(torch.tensor([-65.0, -65.0]))
    assert i[0].max() > 0 and i[1].min() < 0            # AMPA depolarises, GABA_A (E -70) hyperpolarises at -65
    i2, _ = bank.current(torch.tensor([-65.0, -80.0]))
    assert i2[1].max() > 0                              # below E_GABA the current reverses


def test_synapses_of_one_receptor_add_up():
    one = SynapseBank(2, 1, [0], [0], ["AMPA"], [1.5], [2.0], dtype=torch.float64)
    two = SynapseBank(2, 1, [0, 1], [0, 0], ["AMPA", "AMPA"], [1.5, 0.5], [2.0, 2.0], dtype=torch.float64)
    for b in (one, two):
        b.conductance()
        b.push(spikes_at(2, [(0, 3), (1, 3)]))
    a = torch.cat([one.conductance() for _ in range(10)], -1)
    b = torch.cat([two.conductance() for _ in range(10)], -1)
    torch.testing.assert_close(b, a * 4 / 3)


def test_nmda_is_blocked_near_rest():
    v = torch.tensor([-80.0, -20.0])
    blk = mg_block(v)
    assert blk[0] < 0.1 < 0.5 < blk[1]


def test_a_delay_shorter_than_a_patch_is_refused_and_the_shortest_is_causal():
    with pytest.raises(ValueError):
        SynapseBank(1, 1, [0], [0], ["AMPA"], [1.0], [1.0])
    with pytest.raises(ValueError):
        SynapseBank(1, 1, [0], [0], ["AMPA"], [-1.0], [2.0])
    bank = SynapseBank(1, 1, [0], [0], ["AMPA"], [1.0], [1000 * P / RATE], dtype=torch.float64)
    bank.conductance()                                  # patch 0's current is fixed before its spikes are known
    bank.push(spikes_at(1, [(0, P - 1)]))               # the last sample of patch 0: arrives at the last of patch 1
    g1 = bank.conductance()[0, 0]
    assert g1.abs().max() == 0                          # g is still 0 at the arrival sample
    assert bank.conductance()[0, 0, 0] > 0


def test_the_detector_counts_each_spike_once():
    det = SpikeDetector(1)
    up = torch.full((1, P), -65.0)
    up[0, -3:] = torch.tensor([-40.0, -25.0, -15.0])
    assert not det(up).any()
    top = torch.full((1, P), 10.0)                      # crosses at the first sample of the next patch
    top[0, 10:] = -15.0                                 # comes down, but not below rearm
    top[0, 20:] = 5.0
    s = det(top)
    assert s[0].nonzero().flatten().tolist() == [0]
    again = torch.full((1, P), -50.0)
    again[0, 12:] = 20.0
    assert det(again)[0].nonzero().flatten().tolist() == [12]
    det.reset(torch.full((1, 4), 20.0))                 # a prompt ending in a spike: not armed
    assert not det(torch.full((1, P), 20.0)).any()


class LIF:
    """A stand-in stepper: leaky integrate-and-fire, a one-sample spike to +20 mV, 2 ms refractory."""

    def __init__(self, n, el=-65.0, tau=10.0, r_mohm=100.0, theta=-50.0):
        self.v = torch.full((n,), el)
        self.el, self.tau, self.r, self.theta = el, tau, r_mohm, theta
        self.ref = torch.zeros(n)

    def step(self, i):
        out = torch.empty_like(i)
        for j in range(i.shape[1]):
            self.ref = (self.ref - DT).clamp(min=0)
            dv = DT / self.tau * (-(self.v - self.el) + self.r * i[:, j] * 1e-3)
            self.v = torch.where(self.ref > 0, torch.full_like(self.v, self.el), self.v + dv)
            fire = self.v >= self.theta
            out[:, j] = torch.where(fire, torch.full_like(self.v, 20.0), self.v)
            self.v = torch.where(fire, torch.full_like(self.v, self.el), self.v)
            self.ref = torch.where(fire, torch.full_like(self.ref, 2.0), self.ref)
        return out


def drive(net, ms, amps):
    t = int(ms * RATE / 1000) // P * P
    d = torch.zeros(net.rows, t)
    for (node, rep), a in amps.items():
        d[net.row(node, rep)] = a
    return d


def test_a_chain_carries_spikes_and_inhibition_slows_its_target():
    # node 0 fires; node 1 gets it through AMPA (weight 0 in replica 0); node 2 fires on its own, inhibited by node 0
    # in replica 1 only
    conns = [Connection(0, 1, "AMPA", [0.0, 30.0], delay_ms=2.0), Connection(0, 2, "GABA_A", [0.0, 20.0], 2.0)]
    net = Network(3, conns, replicas=2)
    d = drive(net, 300, {(0, 0): 300.0, (0, 1): 300.0, (2, 0): 250.0, (2, 1): 250.0})
    out = run(net, LIF(net.rows), d, torch.full((net.rows,), -65.0))
    n = out["spikes"].sum(1)
    assert n[net.row(0, 0)] == n[net.row(0, 1)] > 5     # the driven cell is the same in both copies
    assert n[net.row(1, 0)] == 0 < n[net.row(1, 1)]
    assert n[net.row(2, 1)] < n[net.row(2, 0)]
    t0, t1 = (spike_times_ms(out["spikes"])[net.row(i, 1)][0] for i in (0, 1))
    assert t1 >= t0 + 2.0
    assert out["v"].shape == out["i_syn"].shape == (net.rows, d.shape[1])
    assert out["g"].shape == (net.rows, len(RECEPTORS), d.shape[1])
    assert (out["i_syn"][net.row(1, 0)] == 0).all()


def test_background_drives_a_silent_cell():
    net = Network(2, replicas=1, background=[Background("AMPA", 2000.0, 1.0, node=1)])
    out = run(net, LIF(2), drive(net, 200, {}), torch.full((2,), -65.0), generator=torch.Generator().manual_seed(0))
    assert (out["i_syn"][0] == 0).all() and out["i_syn"][1].mean() > 10


def test_the_causal_simulator_steps_inside_a_network():
    from test_causal import data, make
    m = make(patch=P)
    _, volt, sup = data()
    net = Network(2, [Connection(0, 1, "AMPA", 5.0), Connection(1, 0, "GABA_A", 5.0)])
    st = m.stepper(sup, torch.tensor([20.0, 30.0]), steps=2, generator=torch.Generator().manual_seed(0))
    st.prime(volt[:, :2 * P], torch.zeros(2, 2 * P))
    out = run(net, st, drive(net, 10, {(0, 0): 200.0}), volt[:, 2 * P - 1])
    assert np.isfinite(out["v"]).all() and out["v"].shape == (2, 10 * 25 // P * P)
    assert math.isfinite(out["ms_per_patch"])


def test_random_connections_follow_their_rule():
    from patchfm.network.population import draw_connections
    rng = np.random.default_rng(0)
    e, i = np.arange(0, 400), np.arange(400, 500)
    c = draw_connections(rng, e, e, dict(p=0.1, receptor="AMPA", weight_nS=1.0, weight_cv=0.5, delay_ms=[0.5, 3.0]),
                         1.28)
    assert (c["pre"] != c["post"]).all()                       # no autapses
    assert abs(len(c["pre"]) / (400 * 399) - 0.1) < 0.005
    assert abs(c["weight_nS"].mean() - 1.0) < 0.02 and abs(c["weight_nS"].std() / c["weight_nS"].mean() - 0.5) < 0.03
    assert c["delay_ms"].min() >= 1.28 and c["delay_ms"].max() <= 3.0
    k = draw_connections(rng, i, e, dict(k=20, receptor="GABA_A", weight_nS=2.0), 1.28)
    assert (np.bincount(k["post"], minlength=500)[e] == 20).all() and np.isin(k["pre"], i).all()
    assert (k["weight_nS"] == 2.0).all()


def test_recording_a_subset_and_capping_the_driving_force():
    net = Network(3, [Connection(0, 1, "GABA_A", 50.0, 1.28), Connection(0, 2, "GABA_A", 50.0, 1.28)])
    d = drive(net, 40, {(0, 0): 400.0})
    full = run(net, LIF(3), d, torch.full((3,), -65.0))
    net = Network(3, [Connection(0, 1, "GABA_A", 50.0, 1.28), Connection(0, 2, "GABA_A", 50.0, 1.28)])
    part = run(net, LIF(3), d, torch.full((3,), -65.0), record_rows=[2, 0], offload_every=3)
    assert part["v"].shape == (2, d.shape[1]) and part["spikes"].shape == (3, d.shape[1])
    np.testing.assert_array_equal(part["v"], full["v"][[2, 0]])
    np.testing.assert_array_equal(part["spikes"], full["spikes"])

    class Peak(LIF):                                          # node 1 always ends its patch at +30 mV
        def step(self, i):
            out = super().step(i)
            out[1, -1] = 30.0
            return out
    net = Network(3, [Connection(0, 1, "GABA_A", 50.0, 1.28)])
    hot = run(net, Peak(3), d, torch.full((3,), -65.0))
    net = Network(3, [Connection(0, 1, "GABA_A", 50.0, 1.28)])
    capped = run(net, Peak(3), d, torch.full((3,), -65.0), v_drive_max_mV=-40.0)
    assert hot["i_syn"][1].min() < 2 * capped["i_syn"][1].min() < 0      # (-70 - 30) against (-70 + 40)
