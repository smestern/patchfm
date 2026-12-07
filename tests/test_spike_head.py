"""Spike head: a spike rate forecast trained with the van Rossum loss. chronos-2-small on real pilot batches."""

import numpy as np
import pytest
import torch

from patchfm.data.shards import ShardStore
from patchfm.model.chronos2 import forward, load_model, save_model, to_device
from patchfm.model.metrics import dvdt_spikes, emd_kept, van_rossum, van_rossum_rate
from patchfm.model.spike_head import SPIKE_HEAD_FILE, SpikeHead, attach_spike_head, van_rossum_loss
from patchfm.model.training import EMA, param_groups
from patchfm.model.windows import RESP, chronos2_batch, prepare, sample_with_spikes, spike_trains

SMALL = "autogluon/chronos-2-small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
C, H = 2048, 512


def small():
    try:
        return load_model(SMALL, "fixed", device=DEVICE)
    except OSError as e:
        pytest.skip(f"{SMALL} unavailable: {e}")


@pytest.fixture(scope="module")
def spiking(pilot_shards):
    """(store, windows, rows) of 4 pilot CC windows, 3 of them with spikes in the horizon."""
    store = ShardStore(pilot_shards)
    w, rows = sample_with_spikes(store, np.random.default_rng(0), 4, C + H, C, 0.75, clamp_modes=["CC"])
    return store, w, rows


def test_spike_trains_mark_dvdt_peaks(spiking):
    store, w, rows = spiking
    t = spike_trains(store, w, rows, C)
    assert t.shape == (4, H) and t.sum() > 0
    for i in range(4):
        np.testing.assert_array_equal(np.flatnonzero(t[i]), dvdt_spikes(w[i, C:, RESP], store.rate_hz)[1])


def test_van_rossum_loss_matches_metrics(spiking):
    store, w, rows = spiking
    ms = store.rate_hz * 1e-3
    tau = 5 * ms
    train = torch.tensor(spike_trains(store, w, rows, C), dtype=torch.float64)
    pk = [np.flatnonzero(x) for x in train.numpy()]
    shifted = torch.roll(train, int(ms), dims=1)                       # every spike 1 ms late
    rate = torch.full_like(train, 0.01 / ms)                           # 0.01 spikes per ms, everywhere
    for pred in (train, shifted, torch.zeros_like(train), rate):
        loss = van_rossum_loss(pred, train, tau).numpy()
        np.testing.assert_allclose(loss, [van_rossum_rate(p, s, tau) for p, s in zip(pred.numpy(), pk)], rtol=1e-6,
                                   atol=1e-9)
    np.testing.assert_allclose(van_rossum_loss(train, train, tau).numpy(), 0, atol=1e-9)
    # trains of spikes at sample times: the same as the exact distance of metrics.van_rossum
    exact = [van_rossum(s / ms, np.flatnonzero(p) / ms) for p, s in zip(shifted.numpy(), pk)]
    np.testing.assert_allclose(van_rossum_loss(shifted, train, tau).numpy(), exact, rtol=1e-5)
    exact = [van_rossum(s / ms, []) for s in pk]
    np.testing.assert_allclose(van_rossum_loss(torch.zeros_like(train), train, tau).numpy(), exact, rtol=1e-5)


def test_emd_loss_keeps_counts(spiking):
    """loss_kind emd: the earth mover's distance with counts kept, averaged over the horizon (in spikes)."""
    store, w, rows = spiking
    ms = store.rate_hz * 1e-3
    head = SpikeHead(d_model=8, d_ff=8, patch=16, act="relu", samples_per_ms=ms, loss_kind="emd")
    train = torch.tensor(spike_trains(store, w, rows, C), dtype=torch.float64)
    pk = [np.flatnonzero(x) for x in train.numpy()]
    rate = torch.full_like(train, 0.01 / ms)
    shifted = torch.roll(train, int(ms), dims=1)
    for pred in (train, shifted, torch.zeros_like(train), rate):
        got = head.loss(pred, train).numpy()
        want = [emd_kept(t, p.astype(np.float64), H, 1 / ms) / (H / ms) for p, t in zip(pred.numpy(), pk)]
        np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(head.loss(train, train).numpy(), 0, atol=1e-12)
    # a spike 1 ms late costs 1 ms / horizon; one missed costs the share of the horizon left after it
    one = torch.zeros(1, H, dtype=torch.float64)
    one[0, 100] = 1
    assert head.loss(torch.roll(one, int(ms), 1), one).item() == pytest.approx(int(ms) / H)
    assert head.loss(torch.zeros_like(one), one).item() == pytest.approx((H - 100) / H)
    with pytest.raises(ValueError, match="loss_kind"):
        SpikeHead(d_model=8, d_ff=8, patch=16, act="relu", samples_per_ms=ms, loss_kind="victor")


def test_fresh_head_changes_nothing(spiking):
    store, w, rows = spiking
    b = to_device(chronos2_batch(prepare(store, w, rows, "fixed", C), C, H), DEVICE)
    no_target = {k: v for k, v in b.items() if k != "future_target"}
    model, _ = small()
    model.eval()
    with torch.no_grad():
        _, q0, r0 = forward(model, no_target)
        attach_spike_head(model, store.rate_hz)
        _, q1, r1 = forward(model, no_target)
    assert r0 is None and r1.shape == (4, H)
    torch.testing.assert_close(q0, q1)                                 # a separate branch off the same tokens
    torch.testing.assert_close(r1, torch.full_like(r1, 0.01 / (store.rate_hz * 1e-3)))   # the base rate
    assert model.spike_head.tokens is None                             # cleared after each call
    with pytest.raises(ValueError, match="spike_train"):
        forward(model, b)


@pytest.mark.parametrize("loss_kind", ["vr", "emd"])
def test_training_reaches_the_head_and_checkpoints_keep_it(spiking, tmp_path, loss_kind):
    store, w, rows = spiking
    batch = chronos2_batch(prepare(store, w, rows, "fixed", C), C, H)
    batch["spike_train"] = spike_trains(store, w, rows, C)
    b = to_device(batch, DEVICE)
    torch.manual_seed(0)
    model, meta = small()
    head = attach_spike_head(model, store.rate_hz, loss_weight=1.0, loss_kind=loss_kind)
    groups = param_groups(model, 0.01, lr=1e-4, embedder_lr_mult=10)
    assert [g.get("lr") for g in groups] == [None, None, 1e-3, 1e-3]     # backbone groups first, as before
    assert any(n.startswith("spike_head.") for n in EMA(model, 0.9).names)
    opt = torch.optim.AdamW(groups, lr=1e-4)

    def vr():
        model.eval()
        with torch.no_grad():
            _, _, rate = forward(model, b, "linear")
        model.train()
        return head.loss(rate, b["spike_train"]).mean().item()

    before = vr()
    with torch.no_grad():
        head.loss_weight = 0.0
        plain, _, _ = forward(model.eval(), b, "linear")
        head.loss_weight = 1.0
        both, _, _ = forward(model, b, "linear")
    assert both.item() == pytest.approx(plain.item() + before, rel=1e-3)
    model.train()
    for _ in range(25):
        loss, _, _ = forward(model, b, "linear")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)      # as in training
        opt.step()
        opt.zero_grad()
    assert vr() < 0.9 * before                                         # it learned where the spikes are
    head.loss_weight = 0.5
    save_model(model, tmp_path / "ckpt", meta, horizon=H)
    assert (tmp_path / "ckpt" / SPIKE_HEAD_FILE).exists()
    again, _ = load_model(tmp_path / "ckpt", device=DEVICE)
    assert again.spike_head.loss_weight == 0.5 and again.spike_head.loss_kind == loss_kind
    with torch.no_grad():
        _, q0, r0 = forward(model.eval(), b)
        _, q1, r1 = forward(again.eval(), b)
    torch.testing.assert_close(q0, q1)
    torch.testing.assert_close(r0, r1)
