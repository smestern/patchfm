"""Cell context from other sweeps: the stimulus index, windows from rest, support that shows the cell at work, and the
cell reader."""

import numpy as np
import pytest
import torch

from patchfm.data.shards import ShardStore
from patchfm.data.stimuli import KINDS, _read_sweep, build_stimuli, find_stimulus, load_stimuli
from patchfm.model.cell_embedder import READER_FILE, attach_cell_reader
from patchfm.model.chronos2 import forward, load_model, save_model, to_device
from patchfm.model.windows import (RESP, STIM, SupportSampler, WindowBatches, chronos2_batch, prepare, prepare_support,
                                   rest_context, sample_from_rest)

SMALL = "autogluon/chronos-2-small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
RATE = 25_000.0


def stimulus(u, y=None):
    s = find_stimulus(u.astype(np.float32), np.full(len(u), -65, np.float32) if y is None else y, RATE)
    return KINDS[s["kind"]], s


def test_find_stimulus_step():
    u, y = np.zeros(25_000, np.float32), np.full(25_000, -65, np.float32)
    assert stimulus(u)[0] == "none"
    u[1000:1250] = -25                                       # a 10 ms test pulse
    assert stimulus(u)[0] == "pulse"                         # alone, it is the sweep's stimulus
    u[2500:17_500] = 340
    kind, s = stimulus(u)
    assert (kind, s["first"], s["on"], s["off"], s["amp"], s["rest"]) == ("step", 1000, 2500, 17_499, 340, True)
    y2 = y.copy()
    y2[2000:2050] = 20                                       # a spike just before it: not from rest
    assert not stimulus(u, y2)[1]["rest"]


def test_find_stimulus_when_the_sweep_begins_inside_the_test_pulse():
    u = np.zeros(75_000)
    u[:375] = 15                                             # C1LSFINEST: 15 ms left of it, then the step after 1 s
    u[25_500:50_500] = 130
    kind, s = stimulus(u)
    assert (kind, s["first"], s["on"], s["off"], s["amp"], s["rest"]) == ("step", 0, 25_500, 50_499, 130, True)


def test_find_stimulus_other_kinds():
    rng, t = np.random.default_rng(0), np.arange(62_500) / RATE
    tp = 50.0 * ((t >= 0.045) & (t < 0.055))
    on = t >= 0.6
    train = np.zeros_like(t)
    for a in (0.6, 0.614, 0.628):
        train[(t >= a) & (t < a + 0.003)] = 660
    kind, s = stimulus(tp + train)
    assert (kind, s["on"], s["amp"]) == ("pulse", 15_000, 660) and 15_700 < s["off"] < 15_800
    for noise in (0.0, 0.5):                                 # commands, and a measured current
        n = noise * rng.standard_normal(len(t))
        assert stimulus(tp + on * 25 * (t - 0.6) + n)[0] == "ramp"
        kind, s = stimulus(tp + on * (t < 1.6) * 60 + n)
        assert kind == "step" and abs(s["on"] - 15_000) < 3 and abs(s["amp"] - 60) <= 1
        assert stimulus(tp + on * 25 * np.sin(2 * np.pi * 0.7 * (t - 0.6)) + n)[0] == "wave"     # a chirp's start
    walk = np.convolve(rng.standard_normal(len(t)), np.ones(50) / 50, "same") * 100
    kind, s = stimulus(tp + on * (t < 2.0) * (150 + walk))   # the Allen noise blocks: noise on a raised level
    assert kind == "wave" and abs(s["on"] - 15_000) < 100 and s["rest"]


def test_rest_context_mirrors_a_short_opening():
    x = np.stack([np.zeros(5), np.arange(5)], -1).astype(np.float32)
    np.testing.assert_array_equal(rest_context(x, 3)[:, 1], [2, 3, 4])
    c = rest_context(x, 12)[:, 1]
    np.testing.assert_array_equal(c[-5:], [0, 1, 2, 3, 4])   # ends where the opening does
    np.testing.assert_array_equal(c[-10:-5], [4, 3, 2, 1, 0])
    assert np.abs(np.diff(c)).max() == 1                     # no jumps


class Cell:
    """A fake store: one cell with step sweeps of 10 currents whose response is 100 x the current level, and a sweep each
    with a pulse, a ramp and a wave, told by their rows only."""
    rate_hz = RATE

    def __init__(self, others=0):
        import pandas as pd
        self.n = 10 + others
        self.amps = np.arange(self.n, dtype=np.float32) * 20 + 20
        self.sweeps = pd.DataFrame(dict(length=[25_000] * self.n, cell_idx=[0] * self.n))
        self.stimuli = pd.DataFrame(dict(kind=([1] * 10 + [2, 3, 4])[:self.n], first=2500, on=2500, off=17_499,
                                         amp=self.amps, rest=True))

    def rows(self, *a, **k):
        return np.arange(self.n)

    def window(self, i, start, length):
        x = np.zeros((25_000, 2), np.float32)
        x[2500:17_500] = [self.amps[i], self.amps[i] * 100]
        assert start >= 0 and start + length <= 25_000
        return x[start:start + length]


def test_windows_from_rest_start_before_the_step():
    store = Cell()
    w, rows = sample_from_rest(store, store.stimuli, np.random.default_rng(0), 50, 8192, 4096)
    assert w.shape == (50, 8192, 2)
    assert (w[:, :4096] == 0).all()                          # the context is rest, though the step comes at 100 ms
    on = (w[:, 4096:, STIM] > 0).argmax(1)
    assert on.min() >= 0 and on.max() <= 2500 - 800 and on.std() > 100
    np.testing.assert_array_equal(w[:, -1, STIM], store.amps[rows])


def test_windows_from_rest_draw_every_kind():
    store = Cell(others=3)
    _, rows = sample_from_rest(store, store.stimuli, np.random.default_rng(0), 1000, 8192, 4096)
    share = np.bincount(store.stimuli.kind[rows], minlength=5) / 1000
    np.testing.assert_allclose(share, [0, 0.5, 0.2, 0.1, 0.2], atol=0.05)


def test_spread_support_covers_the_currents():
    store = Cell()
    sampler = SupportSampler(store, 8192, stimuli=store.stimuli)
    for seed in range(20):
        w, r = sampler.sample(np.random.default_rng(seed), np.array([4]), 4)
        assert 4 not in r and len(set(r[0])) == 4
        a = store.amps[r[0]]
        assert (np.diff(a) >= 0).all() and a[0] <= 80 and a[-1] >= 140
        np.testing.assert_array_equal(w[0].max(1)[:, STIM], a)      # each window shows its step
        assert (w[0].min(1)[:, STIM] == 0).all()                    # and an edge of it


def test_spread_support_shows_the_other_kinds():
    store = Cell(others=3)
    sampler = SupportSampler(store, 8192, stimuli=store.stimuli)
    kind = store.stimuli.kind.to_numpy()
    for seed in range(20):
        w, r = sampler.sample(np.random.default_rng(seed), np.array([4, 11]), 8)
        assert sorted(kind[r[0]]) == [1] * 5 + [2, 3, 4] and len(set(r[0])) == 8
        assert sorted(kind[r[1]]) == [1] * 6 + [2, 4] and 11 not in r[1]     # its own ramp is the target
        assert (w.max(2)[..., STIM] > 0).all()
        _, r = sampler.sample(np.random.default_rng(seed), np.array([4]), 4)
        assert (kind[r[0]] == 1).sum() == 2
    store.stimuli = store.stimuli.assign(kind=2)                             # a cell without steps
    _, r = SupportSampler(store, 8192, stimuli=store.stimuli).sample(np.random.default_rng(0), np.array([4]), 8)
    assert r.shape == (1, 8) and 4 not in r


def test_near_support_is_nearest_to_the_target():
    store = Cell(others=3)
    sampler = SupportSampler(store, 8192, stimuli=store.stimuli, near=True)
    kind, counts = store.stimuli.kind.to_numpy(), []
    for seed in range(20):
        w, r = sampler.sample(np.random.default_rng(seed), np.array([4, 11]), 8)
        near = r[0, :4]
        assert 4 not in r[0] and len(set(r[0])) == 8                         # the target itself is never shown
        np.testing.assert_array_equal(np.sort(np.abs(near - 4)), [1, 1, 2, 2])   # sweeps 20 pA apart, by current
        on = (w[0, :4, :, STIM] > 0).argmax(1)
        assert on.min() >= 8192 // 16 and on.max() < 8192 // 4               # their onsets, and what follows
        assert (kind[r[0, 4:]] != 1).sum() == 2                              # the rest as before: half other kinds
        assert 11 not in r[1] and (kind[r[1]] == 1).sum() == 6               # no other ramp: nothing near it to show
        r = sampler.sample(np.random.default_rng(seed), np.array([4]), 8, vary_near=True)[1][0]
        counts.append(next((j for j, x in enumerate(r) if kind[x] != 1 or abs(x - 4) > 2), 8))
    assert min(counts) == 0 and max(counts) >= 4
    store.rows = lambda *a, **k: np.array([3, 4, 5])                         # few sweeps: some are shown twice
    r = SupportSampler(store, 8192, stimuli=store.stimuli, near=True).sample(np.random.default_rng(0), np.array([4]), 8)[1]
    assert set(r[0]) == {3, 5}
    with pytest.raises(ValueError, match="stimuli"):
        SupportSampler(store, 8192, near=True)


def test_stimuli_and_batches_on_real_shards(pilot_shards):
    t = build_stimuli(pilot_shards, workers=1)
    store = ShardStore(pilot_shards)
    assert len(load_stimuli(store)) == len(store) == len(t) and (t.kind == 1).any()
    assert build_stimuli(pilot_shards, workers=1, rows=np.flatnonzero(t.kind == 1)[:5]).equals(t)
    i = int(np.flatnonzero(t.kind == 1)[0])
    x = store.sweep(i)
    np.testing.assert_array_equal(_read_sweep(store, i, 2.5), x[:int(2.5 * store.rate_hz)])
    assert abs(np.median(x[t.on[i]:t.off[i], STIM]) - np.median(x[:2500, STIM]) - t.amp[i]) < 3
    for pick in ("spread", "near"):
        b = next(iter(WindowBatches(pilot_shards, batch_size=4, context_len=2048, horizon=512, norm="fixed", seed=[0],
                                    clamp_modes=["CC"], support_sweeps=3, support_mode="embed", support_pick=pick,
                                    rest_frac=0.5)))
        assert b["embed_support"].shape == (4, 3, 2560, 2) and b["context"].shape == (8, 2048)
    with pytest.raises(ValueError, match="support_pick"):
        WindowBatches(pilot_shards, batch_size=4, context_len=2048, horizon=512, norm="fixed", seed=[0], support_pick="x")


def test_cell_reader_starts_silent_learns_and_is_saved(pilot_shards, tmp_path):
    C, H = 2048, 512
    store = ShardStore(pilot_shards)
    w, rows = store.sample_windows(np.random.default_rng(0), 4, C + H, clamp_modes=["CC"])
    sampler = SupportSampler(store, C + H, clamp_modes=["CC"])
    sup = [prepare_support(store, sampler.sample(np.random.default_rng(s), rows, 3), "fixed", C, C + H) for s in (1, 2)]
    x = prepare(store, w, rows, "fixed", C)
    plain, a, b = (to_device(chronos2_batch(x, C, H, s, "embed") if s is not None else chronos2_batch(x, C, H), DEVICE)
                   for s in (None, *sup))
    try:
        model, meta = load_model(SMALL, "fixed", device=DEVICE)
    except OSError as e:
        pytest.skip(f"{SMALL} unavailable: {e}")
    from patchfm.model.cell_embedder import attach_cell_embedder
    from patchfm.model.sample_head import attach_sample_head
    from patchfm.model.training import freeze_backbone, param_groups
    attach_cell_embedder(model)
    attach_sample_head(model, store.rate_hz, kind="flow", n_samples=2, width=32, layers=1, steps=2)
    model.eval()
    with torch.no_grad():
        q0 = forward(model, a)[1]
        reader = attach_cell_reader(model, width=64, layers=1, support_layers=1)
        torch.testing.assert_close(forward(model, a)[1], q0)                     # silent until trained
        with pytest.raises(ValueError, match="embed_support"):
            forward(model, plain)
    freeze_backbone(model)
    trained = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}
    assert trained == {"cell_reader", "output_patch_embedding", "sample_head"}
    groups = param_groups(model, 0.01, 1e-5, 50, 1e-3, 2e-3)
    assert {g["lr"] for g in groups if "lr" in g} == {1e-3, 2e-3}
    opt = torch.optim.AdamW(groups, lr=1e-5)
    for _ in range(3):
        forward(model, a, "linear")[0].backward()
        opt.step()
        opt.zero_grad()
    with torch.no_grad():
        qa, qb = forward(model, a)[1], forward(model, b)[1]
        assert not torch.allclose(qa, qb)                                        # it depends on the support now
        out = {}
        forward(model, a, "linear", out=out)                                     # the flow head sees the changed tokens
    assert out["samples"].shape == (4, 2, H) and torch.isfinite(out["samples"]).all()
    assert reader.pending is None
    save_model(model, tmp_path / "ck", meta, H)
    assert (tmp_path / "ck" / READER_FILE).exists()
    again, _ = load_model(tmp_path / "ck", "fixed", device=DEVICE)
    with torch.no_grad():
        torch.testing.assert_close(forward(again.eval(), a)[1], qa, rtol=1e-4, atol=1e-3)
