"""Chronos-2-small on real pilot batches; skips when the checkpoint can't be loaded."""

import numpy as np
import pytest
import torch

from patchfm.data.shards import ShardStore
from patchfm.model.chronos2 import FixedNorm, forward, load_model, save_model, to_device
from patchfm.model.windows import NORMS, chronos2_batch, prepare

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
    return to_device(chronos2_batch(prepare(store, w, rows, norm), C, H), DEVICE)


def test_fixed_norm_only_squashes():
    x = torch.linspace(-50, 50, 101).reshape(1, -1)
    norm = FixedNorm(use_arcsinh=True)
    y, loc_scale = norm(x)
    torch.testing.assert_close(y, torch.arcsinh(x))
    torch.testing.assert_close(norm.inverse(y, loc_scale), x, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("norm", NORMS)
def test_forward_on_pilot_batch(pilot_shards, norm):
    model, meta = small(norm)
    assert meta["norm"] == norm and isinstance(model.instance_norm, FixedNorm) == (norm == "fixed")
    with torch.no_grad():
        loss, q = forward(model.eval(), pilot_batch(pilot_shards, norm))
    assert torch.isfinite(loss) and q.shape == (4, len(model.chronos_config.quantiles), H)
    assert torch.isfinite(q).all()


def test_a_few_steps_fit_one_batch(pilot_shards):
    model, _ = small("fixed")
    b = pilot_batch(pilot_shards, "fixed")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.eval()   # no dropout, so the loss on a fixed batch is deterministic
    losses = []
    for _ in range(10):
        loss, _ = forward(model, b)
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
