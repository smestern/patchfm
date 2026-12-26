"""The causal simulator (model.causal) and its whole-sweep batches (model.sweeps)."""

import numpy as np
import pytest
import torch

from patchfm.data.shards import ShardStore
from patchfm.data.stimuli import STIMULI_FILE, build_stimuli
from patchfm.model.causal import (START_LOGVAR, CausalSim, decode, encode, largest_current, load, reference_height,
                                   save)
from patchfm.model.sweeps import (SweepBatches, balance_kinds, draw_starts, fixed_batches, spike_patches,
                                   state_weights)

P = 8
SMALL = dict(patch=P, width=32, layers=2, heads=2, context=16, support_width=16, support_layers=1, support_heads=2,
             head_width=32, head_blocks=2, draws=2)


def make(seed=0, awake=True, **kw):
    """A small model; awake: its zero-initialised layers (head output, adaLN) get random weights, so that its samples
    depend on what it is given."""
    torch.manual_seed(seed)
    m = CausalSim(**{**SMALL, **kw}).eval()
    if awake:
        for lin in [m.head.out, m.head.final[-1], *(b.mod[-1] for b in m.head.blocks)]:
            torch.nn.init.normal_(lin.weight, std=0.3)
    return m


def data(n=2, t=12, k=2, length=256, seed=0):
    g = torch.Generator().manual_seed(seed)
    stim = 100 * torch.randn(n, t * P, generator=g)
    volt = -65 + 5 * torch.randn(n, t * P, generator=g)
    sup = torch.stack([100 * torch.randn(n, k, length, generator=g),
                       -65 + 5 * torch.randn(n, k, length, generator=g)], -1)
    return stim, volt, sup


def prev_of(m, volt, ref=30.0):
    n = volt.shape[0]
    v = m._v(m.stretch(volt, m.gain(torch.full((n,), ref)))).reshape(n, -1, m.patch)
    return m._shift(v)


def test_coding_round_trips():
    r = torch.linspace(-7, 7, 2001, dtype=torch.float64)
    torch.testing.assert_close(decode(encode(r, 0.02, 1.0), 0.02, 1.0), r, atol=1e-6, rtol=1e-6)
    m = make()
    g = m.gain(torch.tensor([10.0, float("nan"), 50.0]))
    torch.testing.assert_close(g[:, 0], torch.tensor([1.5, 1.0, 0.75]))
    v = torch.tensor([[-70.0, -30.0, 10.0]] * 3)
    s = m.stretch(v, g)
    assert s[0, 2] == pytest.approx(30.0) and s[2, 2] == pytest.approx(0.0) and (s[:, :2] == v[:, :2]).all()
    torch.testing.assert_close(m.unstretch(s, g), v)


def test_the_tokens_see_nothing_later():
    m = make()
    stim, volt, sup = data()
    mem = m.support(sup)
    a = m.hidden(stim, prev_of(m, volt), mem)
    t0 = 5
    s2, v2 = stim.clone(), volt.clone()
    s2[:, (t0 + 1) * P:] += 300.0          # the stimulus from patch t0 + 1 on
    v2[:, t0 * P:] += 20.0                 # the voltage from patch t0 on: token t0 + 1's input
    b = m.hidden(s2, prev_of(m, v2), mem)
    torch.testing.assert_close(a[:, :t0 + 1], b[:, :t0 + 1])
    assert (a[:, t0 + 1:] - b[:, t0 + 1:]).abs().amax() > 1e-3


def run_cached(m, x, mem, w, chunks):
    caches = [{"W": w} for _ in m.blocks]
    kv = [b.memory(mem) for b in m.blocks]
    out, pos = [], 0
    for size in chunks:
        y = x[:, pos:pos + size]
        for b, k, c in zip(m.blocks, kv, caches):
            y = b(y, k, pos, c)
        out.append(m.norm(y))
        pos += size
    return torch.cat(out, 1)


def test_the_cache_gives_what_a_full_pass_does():
    m = make()
    stim, volt, sup = data()
    mem, cell = m.support(sup)
    full = m.hidden(stim, prev_of(m, volt), (mem, cell))
    t = full.shape[1]
    first = torch.arange(t) == 0
    x = m._tokens(prev_of(m, volt), first, m._u(stim), cell)
    torch.testing.assert_close(run_cached(m, x, mem, 16, [4] + [1] * (t - 4)), full, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(run_cached(m, x, mem, 16, [1] * t), full, atol=1e-5, rtol=1e-4)


def test_the_sliding_window_sees_the_last_w_tokens():
    m = make(layers=1)
    stim, volt, sup = data()
    mem, cell = m.support(sup)
    t, w = 12, 5
    x = m._tokens(prev_of(m, volt), torch.arange(t) == 0, m._u(stim), cell)
    cached = run_cached(m, x, mem, w, [1] * t)
    b, kv = m.blocks[0], m.blocks[0].memory(mem)
    for i in (w, t - 1):                  # rotary positions are relative: the last w tokens alone, from position 0
        alone = m.norm(b(x[:, i - w + 1:i + 1], kv))[:, -1]
        torch.testing.assert_close(cached[:, i], alone, atol=1e-5, rtol=1e-4)


def test_simulate_keeps_the_prompt_and_is_causal():
    m = make()
    stim, volt, sup = data()
    volt[:, 3] = 10.0                      # a prompt value above V0 goes through the stretch and back
    length = 12 * P - 3
    ref = torch.tensor([20.0, float("nan")])

    def sim(stim, seed=0, **kw):
        return m.simulate(stim[:, :length], sup, ref, steps=4, generator=torch.Generator().manual_seed(seed), **kw)

    a = sim(stim, prompt_mV=volt[:, :2 * P])
    assert a.shape == (2, length) and torch.isfinite(a).all()
    torch.testing.assert_close(a[:, :2 * P], volt[:, :2 * P], atol=1e-4, rtol=0)
    torch.testing.assert_close(sim(stim, prompt_mV=volt[:, :2 * P]), a)
    s2 = stim.clone()
    s2[:, 6 * P:] -= 500.0
    b = sim(s2, prompt_mV=volt[:, :2 * P])
    torch.testing.assert_close(b[:, :6 * P], a[:, :6 * P])
    assert (b[:, 6 * P:] - a[:, 6 * P:]).abs().amax() > 1e-4
    c = sim(stim)                          # from nothing, with a context shorter than the sweep
    assert c.shape == (2, length) and torch.isfinite(c).all()
    assert torch.isfinite(sim(stim, context=4, solver="euler")).all()
    with pytest.raises(ValueError):
        sim(stim, prompt_mV=volt[:, :P + 1])


def test_the_stepper_draws_what_simulate_draws():
    m = make()
    stim, volt, sup = data()
    ref = torch.tensor([20.0, float("nan")])
    for prompt in (None, volt[:, :2 * P]):
        a = m.simulate(stim, sup, ref, prompt, steps=4, context=6, generator=torch.Generator().manual_seed(3))
        st = m.stepper(sup, ref, steps=4, context=6, generator=torch.Generator().manual_seed(3))
        parts = [] if prompt is None else [st.prime(prompt, stim[:, :2 * P])]
        k0 = 0 if prompt is None else 2
        parts += [st.step(stim[:, t * P:(t + 1) * P]) for t in range(k0, stim.shape[1] // P)]
        torch.testing.assert_close(torch.cat(parts, 1), a, atol=0, rtol=0)
    with pytest.raises(ValueError):
        st.prime(volt[:, :P], stim[:, :P])          # after steps
    with pytest.raises(ValueError):
        st.step(stim[:, :P + 1])


def test_rows_sharing_a_cell_draw_what_copies_of_it_draw():
    m = make()
    stim, volt, sup = data(n=6)
    cells = torch.tensor([1, 0, 1, 0, 0, 1])           # 3 rows per cell, interleaved
    ref = torch.tensor([20.0, 25.0, 30.0, 35.0, 40.0, float("nan")])
    kw = dict(steps=4, context=6, noise=0.0)            # no sampler noise: rows are comparable one to one

    def roll(st):
        parts = [st.prime(volt[:, :2 * P], stim[:, :2 * P])]
        return torch.cat(parts + [st.step(stim[:, t * P:(t + 1) * P]) for t in range(2, 12)], 1)

    copied = roll(m.stepper(sup[:2][cells], ref, **kw))
    shared = roll(m.stepper(sup[:2], ref, cells=cells, **kw))
    torch.testing.assert_close(shared, copied, atol=1e-4, rtol=1e-4)
    chunked = roll(m.stepper(sup[:2], ref, cells=cells, support_chunk=1, **kw))
    torch.testing.assert_close(chunked, copied, atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError):
        m.stepper(sup[:2], ref[:5], cells=torch.tensor([0, 0, 0, 1, 1]), **kw)


def test_masked_patches_leave_the_loss_alone():
    m = make()
    stim, volt, sup = data()
    ref = torch.tensor([20.0, 30.0])
    mask = torch.ones(2, 12, dtype=torch.bool)
    mask[:, -1] = False
    torch.manual_seed(1)
    a = m.loss(stim, volt, sup, ref, mask)
    v2 = volt.clone()
    v2[:, -P:] += 40.0                     # the last patch feeds no token
    torch.manual_seed(1)
    assert m.loss(stim, v2, sup, ref, mask) == a
    torch.manual_seed(1)
    total, per = m.loss(stim, volt, sup, ref, mask, weight=torch.full((2, 12), 3.0), parts=True)
    assert float(total) == pytest.approx(a.item(), rel=1e-5)
    assert per.shape == (2, 12) and per[:, -1].isnan().all() and per[:, :-1].isfinite().all()


def test_it_learns_a_cell():
    """A toy cell: the voltage relaxes towards -65 mV + stimulus / 10 with a time constant of 4 samples."""
    torch.manual_seed(0)
    m = CausalSim(**SMALL).train()
    n, t = 8, 12
    stim = torch.repeat_interleave(100 * torch.randn(n, t // 3), 3 * P, dim=1)
    volt = torch.zeros(n, t * P)
    v = torch.full((n,), -65.0)
    for i in range(t * P):
        v = v + (-65 + stim[:, i] / 10 - v) / 4
        volt[:, i] = v
    _, _, sup = data(n=n)
    ref = torch.full((n,), 30.0)
    opt = torch.optim.Adam(m.parameters(), lr=3e-3)
    losses = []
    for _ in range(300):
        loss = m.loss(stim, volt, sup, ref)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss))
    assert np.mean(losses[-20:]) < 0.3 * np.mean(losses[:5])


def test_save_and_load(tmp_path):
    m = make()
    save(m, tmp_path / "run", {"step": 5})
    m2 = load(tmp_path / "run")
    assert m2.config == m.config
    for a, b in zip(m.state_dict().values(), m2.state_dict().values()):
        assert torch.equal(a, b)
    with pytest.raises(ValueError, match="unknown"):
        CausalSim(widht=3)


def spikes(length, at, peak):
    v = np.full(length, -65.0)
    for s in at:
        v[s:s + 12] = np.linspace(-50, peak, 12)
        v[s + 12:s + 37] = np.linspace(peak, -60, 25)
    return v


def test_reference_height_is_from_the_nearest_currents():
    sup = np.zeros((3, 4000, 2), np.float32)
    sup[0, :, 0], sup[0, :, 1] = 100.0, spikes(4000, range(200, 3800, 600), 20.0)
    sup[1, :, 0], sup[1, :, 1] = 300.0, spikes(4000, range(200, 3800, 600), 40.0)
    sup[2, :, 0], sup[2, :, 1] = -50.0, -70.0
    assert reference_height(sup, 290.0, 25_000) == pytest.approx(40.0)
    assert reference_height(sup, 110.0, 25_000) == pytest.approx(20.0)
    assert reference_height(sup[2:], 110.0, 25_000) == 30.0
    assert largest_current(np.array([0.0, 50.0, -80.0, 10.0])) == -80.0


def test_weights_go_by_the_patch_before():
    volt = np.full((1, 6 * P), -65.0)
    volt[0, 2 * P + 3] = 0.0
    mask = np.ones((1, 6), bool)
    mask[0, -1] = False
    np.testing.assert_array_equal(state_weights(volt, mask, P, 4.0), [[1, 1, 1, 5, 1, 0]])  # not the spike's patch
    np.testing.assert_array_equal(spike_patches(volt, mask, P), [[0, 1, 1, 1, 0, 0]])
    starts = draw_starts(np.random.default_rng(0), np.array([10 * P, 3 * P] * 500), 4, P, 0.5)
    assert (starts % P == 0).all() and (starts[1::2] == 0).all() and starts[::2].max() == 6 * P
    assert 0.4 < (starts[::2] == 0).mean() < 0.65


def test_sweep_batches_on_real_shards(pilot_shards):
    store = ShardStore(pilot_shards)
    if not (pilot_shards / STIMULI_FILE).exists():
        build_stimuli(pilot_shards, workers=1)
    tokens = 64
    for pick in ("near", "varied"):
        ds = SweepBatches(pilot_shards, batch_size=4, tokens=tokens, patch=P, seed=[0], clamp_modes=["CC"],
                          heldout=None, support_sweeps=3, support_length=2048, support_pick=pick, state_weight=4.0)
        b = next(iter(ds))
        assert b["stim"].shape == b["volt"].shape == (4, tokens * P)
        assert b["support"].shape == (4, 3, 2048, 2)
        assert b["mask"].shape == b["weight"].shape == b["spiky"].shape == (4, tokens)
        assert (b["support_rows"] != b["rows"][:, None]).all()
        for i, (r, s) in enumerate(zip(b["rows"], b["starts"])):
            m = int(b["mask"][i].sum()) * P
            np.testing.assert_array_equal(b["volt"][i, :m], store.window(int(r), int(s), m)[:, 1])
        assert np.isfinite(b["ref"]).all() and ((b["ref"] >= 0) & (b["ref"] <= 60)).all()
    a = fixed_batches(pilot_shards, 4, 2, tokens=tokens, patch=P, split=None, support_sweeps=3, support_pick="varied")
    b = fixed_batches(pilot_shards, 4, 2, tokens=tokens, patch=P, split=None, support_sweeps=3, support_pick="varied")
    assert len(a) == 2 and all(np.array_equal(x["volt"], y["volt"]) for x, y in zip(a, b))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_graphed_sampler_draws_the_same():
    m = make().cuda()
    stim, volt, sup = (x.cuda() for x in data())
    ref = torch.tensor([20.0, 30.0], device="cuda")

    def sim(graph):
        return m.simulate(stim, sup, ref, volt[:, :2 * P], steps=4, graph=graph,
                          generator=torch.Generator(device="cuda").manual_seed(0))

    torch.testing.assert_close(sim(True), sim(False), atol=1e-4, rtol=1e-5)


def test_history_noise_is_for_training_only():
    m = make(history_noise=0.2, history_scale=0.1)
    stim, volt, sup = data()
    ref = torch.tensor([20.0, 30.0])
    mem = m.support(sup)
    torch.testing.assert_close(m.hidden(stim, prev_of(m, volt), mem), m.hidden(stim, prev_of(m, volt), mem))  # eval
    m.train()
    a, b = m.hidden(stim, prev_of(m, volt), mem), m.hidden(stim, prev_of(m, volt), mem)
    assert (a - b).abs().amax() > 1e-4
    loss = m.loss(stim, volt, sup, ref)
    loss.backward()
    assert torch.isfinite(loss) and m.inp_sigma.weight.grad is not None
    m.eval()
    out = m.simulate(stim, sup, ref, steps=4, history_noise=0.05, generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(out).all()
    assert not hasattr(make(), "inp_sigma")                    # models without it load as before


def test_the_sweep_latent():
    """Drawn once per sweep: from the posterior in training (its KL logged), from the prior in simulation, or given."""
    kw = dict(latent_dim=4, latent_width=16, latent_layers=1)
    m = make(**kw).train()
    stim, volt, sup = data()
    ref = torch.tensor([20.0, 30.0])
    loss = m.loss(stim, volt, sup, ref)
    loss.backward()
    assert torch.isfinite(loss) and set(m.stats) == {"kl", "flow"}
    lv = START_LOGVAR                                   # the posterior starts at N(0, e^lv), the prior at N(0, 1)
    assert m.stats["kl"] == pytest.approx(4 * 0.5 * (-lv + np.exp(lv) - 1), rel=1e-4)
    for p in (m.posterior.head[-1].weight, m.inp_z.weight, m.prior[-1].weight):
        assert p.grad is not None
    assert m.posterior.head[-1].weight.grad.abs().sum() > 0

    # the prior's term moves the prior only, never the posterior or the cell it is given
    m2 = make(latent_beta=0.0, **kw).train()
    for lin in (m2.posterior.head[-1], m2.prior[-1]):
        torch.nn.init.normal_(lin.weight, std=0.3)
    _, cell = m2.support(sup)
    _, extra = m2._latent_terms(stim, volt, torch.ones(2, 12, dtype=torch.bool), cell)
    extra.backward()
    assert m2.prior[-1].weight.grad.abs().sum() > 0
    others = [*m2.posterior.parameters(), *m2.support.parameters()]
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in others)

    m.eval()
    g = lambda: torch.Generator().manual_seed(0)                    # noqa: E731
    a = m.simulate(stim, sup, ref, steps=4, generator=g())
    assert torch.isfinite(a).all()
    torch.testing.assert_close(m.simulate(stim, sup, ref, steps=4, generator=g()), a)
    z = torch.zeros(2, 4)
    b = m.simulate(stim, sup, ref, steps=4, generator=g(), latent=z)
    c = m.simulate(stim, sup, ref, steps=4, generator=g(), latent=z + 3.0)
    assert (b - c).abs().amax() > 1e-4                              # the latent reaches the voltage
    assert not hasattr(make(), "posterior") and make().stats == {}  # models without it load and train as before


def test_history_drop_is_for_training_only():
    m = make(history_drop=1.0)
    stim, volt, sup = data()
    mem = m.support(sup)
    torch.testing.assert_close(m.hidden(stim, prev_of(m, volt), mem), m.hidden(stim, prev_of(m, volt), mem))  # eval
    m.train()
    torch.manual_seed(0)
    outs = [m.hidden(stim, prev_of(m, volt), mem) for _ in range(6)]
    assert max(float((a - outs[0]).abs().amax()) for a in outs[1:]) > 1e-4
    loss = m.loss(stim, volt, sup, torch.tensor([20.0, 30.0]))
    loss.backward()
    assert torch.isfinite(loss) and m.missing.grad is not None
    assert not hasattr(make(), "missing")


def test_balance_kinds_sets_the_shares():
    kinds = np.array([1] * 6 + [2] * 3 + [3])                  # step x6, pulse x3, ramp x1
    w = np.array([1, 1, 2, 2, 3, 3, 1, 1, 1, 5.0])
    p = balance_kinds(w, kinds, {"ramp": 0.3, "pulse": 0.1})
    assert p.sum() == pytest.approx(1)
    assert p[kinds == 3].sum() == pytest.approx(0.3) and p[kinds == 2].sum() == pytest.approx(0.1)
    assert p[kinds == 1].sum() == pytest.approx(0.6)
    assert np.allclose(p[:6] / p[:6].sum(), w[:6] / w[:6].sum())     # within a kind, the old proportions
    q = balance_kinds(w, kinds, {"wave": 0.5})                       # no waves: nothing changes
    assert np.allclose(q, w / w.sum())
    with pytest.raises(ValueError):
        balance_kinds(w, kinds, {"rampp": 0.1})
    with pytest.raises(ValueError):
        balance_kinds(w, kinds, {"ramp": 0.8, "step": 0.5})


def test_long_sweeps_start_at_zero_less_often():
    rng = np.random.default_rng(0)
    lengths = np.array([30 * 8] * 2000 + [10 * 16 * 8] * 2000)      # tokens 16, patch 8: only the second half > 2 windows
    s = draw_starts(rng, lengths, 16, 8, start_frac=0.5, long_start_frac=0.1)
    assert abs((s[2000:] == 0).mean() - 0.1) < 0.03 and abs((s[:2000] == 0).mean() - 0.5) < 0.05
    assert (s % 8 == 0).all() and (s + 16 * 8 <= lengths).all()
