"""Chronos-2-small on real pilot batches; skips when the checkpoint can't be loaded."""

import numpy as np
import pytest
import torch

from patchfm.data.shards import ShardStore
from patchfm.model.chronos2 import (LOSS_SPACES, FixedNorm, forward, load_model, quantile_loss, save_model,
                                    to_device)
from patchfm.model.windows import NORMS, PRENORMALIZED, chronos2_batch, prepare

SMALL = "autogluon/chronos-2-small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
C, H = 2048, 512


def small(norm):
    try:
        return load_model(SMALL, norm, device=DEVICE)
    except OSError as e:  # not cached and offline
        pytest.skip(f"{SMALL} unavailable: {e}")


def pilot_batch(root, norm, n=4, seed=0):
    store = ShardStore(root)
    w, rows = store.sample_windows(np.random.default_rng(seed), n, C + H, clamp_modes=["CC"])
    return to_device(chronos2_batch(prepare(store, w, rows, norm, C), C, H), DEVICE)


def test_fixed_norm_only_squashes():
    x = torch.linspace(-50, 50, 101).reshape(1, -1)
    norm = FixedNorm(use_arcsinh=True)
    y, loc_scale = norm(x)
    torch.testing.assert_close(y, torch.arcsinh(x))
    torch.testing.assert_close(norm.inverse(y, loc_scale), x, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("norm", NORMS)
def test_forward_on_pilot_batch(pilot_shards, norm):
    model, meta = small(norm)
    assert meta["norm"] == norm and isinstance(model.instance_norm, FixedNorm) == (norm in PRENORMALIZED)
    with torch.no_grad():
        loss, q, _ = forward(model.eval(), pilot_batch(pilot_shards, norm))
    assert torch.isfinite(loss) and q.shape == (4, len(model.chronos_config.quantiles), H)
    assert torch.isfinite(q).all()


@pytest.mark.parametrize("loss_space", LOSS_SPACES)
def test_a_few_steps_fit_one_batch(pilot_shards, loss_space):
    model, _ = small("fixed")
    b = pilot_batch(pilot_shards, "fixed")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.eval()   # no dropout, so the loss on a fixed batch is deterministic
    losses = []
    for _ in range(10):
        loss, _, _ = forward(model, b, loss_space)
        loss.backward()
        opt.step()
        opt.zero_grad()
        losses.append(loss.item())
    assert losses[-1] < 0.9 * losses[0]


def test_checkpoint_roundtrip(pilot_shards, tmp_path):
    model, meta = small("fixed")
    save_model(model, tmp_path / "ckpt", {**meta, "step": 1}, horizon=2048)
    again, meta2 = load_model(tmp_path / "ckpt", device=DEVICE)
    assert meta2["norm"] == "fixed" and isinstance(again.instance_norm, FixedNorm)
    assert again.chronos_config.max_output_patches == 2048 // 16
    b = pilot_batch(pilot_shards, "fixed")
    with torch.no_grad():
        torch.testing.assert_close(forward(model.eval(), b)[1], forward(again.eval(), b)[1])


def test_quantile_loss_matches_chronos2_in_arcsinh_space(pilot_shards):
    """Our loss on arcsinh'd forecasts and targets reproduces Chronos-2's own; linear only drops the arcsinh."""
    model, _ = small("fixed")
    b = pilot_batch(pilot_shards, "fixed")
    with torch.no_grad():
        ours, q, _ = forward(model.eval(), b, "arcsinh")
        lin, q_lin, _ = forward(model, b, "linear")
    target = b["future_target"][1::2]
    torch.testing.assert_close(q, q_lin)
    torch.testing.assert_close(quantile_loss(torch.arcsinh(q), torch.arcsinh(target), model.quantiles), ours,
                               rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(lin, quantile_loss(q, target, model.quantiles))
    with pytest.raises(ValueError):
        forward(model, b, "log")


def test_linear_loss_weights_spike_peaks_like_rest():
    """The same 10 mV miss costs the same at rest and at a spike peak; in arcsinh space the peak's is ~4.5x cheaper."""
    mean, std = -60.85, 18.5                                     # CC response stats (manifest, 2026-10-14)
    lv = torch.tensor([0.5])

    def miss(true_mv, f):
        z = torch.tensor([[(true_mv - mean) / std]])
        return quantile_loss(f(z - 10 / std)[:, None], f(z), lv)

    assert float(miss(-70.0, lambda x: x) / miss(30.0, lambda x: x)) == pytest.approx(1.0, rel=1e-4)
    assert 3.5 < float(miss(-70.0, torch.arcsinh) / miss(30.0, torch.arcsinh)) < 5.5


def test_forward_with_support(pilot_shards):
    """Groups of 4 rows (target + one support sweep): one forecast per group, for the target response."""
    from patchfm.model.windows import SupportSampler, prepare_support
    model, _ = small("fixed")
    store = ShardStore(pilot_shards)
    w, rows = store.sample_windows(np.random.default_rng(0), 4, C + H, clamp_modes=["CC"])
    sup = SupportSampler(store, C + H, clamp_modes=["CC"]).sample(np.random.default_rng(1), rows, k=1)
    x = prepare(store, w, rows, "fixed", C)
    b = to_device(chronos2_batch(x, C, H, prepare_support(store, sup, "fixed", C, C + H)), DEVICE)
    with torch.no_grad():
        lin, q, _ = forward(model.eval(), b, "linear")
        arc, q2, _ = forward(model, b, "arcsinh")
    assert q.shape == (4, len(model.chronos_config.quantiles), H) and torch.isfinite(q).all()
    torch.testing.assert_close(q, q2)
    torch.testing.assert_close(lin, quantile_loss(q, torch.as_tensor(x[:, C:, 1], device=DEVICE), model.quantiles))
    assert torch.isfinite(arc)
