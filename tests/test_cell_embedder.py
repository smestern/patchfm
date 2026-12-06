"""Cell embedder: support windows from other sweeps of the same cell -> a vector on the target's tokens.
chronos-2-small on real pilot batches."""

import numpy as np
import pytest
import torch

from patchfm.data.shards import ShardStore
from patchfm.model.cell_embedder import EMBEDDER_FILE, attach_cell_embedder
from patchfm.model.chronos2 import forward, load_model, save_model, to_device
from patchfm.model.training import EMA, param_groups
from patchfm.model.windows import SupportSampler, chronos2_batch, prepare, prepare_support

SMALL = "autogluon/chronos-2-small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
C, H, K = 2048, 512, 3


def small():
    try:
        return load_model(SMALL, "fixed", device=DEVICE)
    except OSError as e:
        pytest.skip(f"{SMALL} unavailable: {e}")


@pytest.fixture(scope="module")
def batches(pilot_shards):
    """The same 4 targets as a plain batch and with K support windows for the embedder."""
    store = ShardStore(pilot_shards)
    w, rows = store.sample_windows(np.random.default_rng(0), 4, C + H, clamp_modes=["CC"])
    x = prepare(store, w, rows, "fixed", C)
    sampler = SupportSampler(store, C + H, clamp_modes=["CC"])
    sup = [prepare_support(store, sampler.sample(np.random.default_rng(s), rows, K), "fixed", C, C + H) for s in (1, 2)]
    return (chronos2_batch(x, C, H), chronos2_batch(x, C, H, sup[0], "embed"), chronos2_batch(x, C, H, sup[1], "embed"))


def test_embed_mode_adds_no_rows(batches):
    plain, emb, _ = batches
    for k in ("context", "group_ids", "future_covariates", "future_target"):
        np.testing.assert_array_equal(plain[k], emb[k])
    assert emb["embed_support"].shape == (4, K, C + H, 2) and "embed_support" not in plain


def test_fresh_embedder_changes_nothing_until_trained(batches):
    plain, emb, other = batches
    model, _ = small()
    model.eval()
    with torch.no_grad():
        _, q0, _ = forward(model, to_device(plain, DEVICE))
        attach_cell_embedder(model)
        _, q1, _ = forward(model, to_device(emb, DEVICE))
        torch.testing.assert_close(q0, q1)                               # zero-initialized last layer
        with pytest.raises(ValueError, match="embed_support"):
            forward(model, to_device(plain, DEVICE))
        torch.nn.init.normal_(model.cell_embedder.head[-1].weight, std=0.05)
        _, q2, _ = forward(model, to_device(emb, DEVICE))
        _, q3, _ = forward(model, to_device(other, DEVICE))
    assert not torch.allclose(q1, q2) and not torch.allclose(q2, q3)     # the output now depends on the cell's sweeps
    assert model.encoder.row_bias is None                                # the hook is cleared after each call


def test_training_reaches_the_embedder_and_checkpoints_keep_it(batches, tmp_path):
    _, emb, _ = batches
    model, meta = small()
    attach_cell_embedder(model)
    groups = param_groups(model, 0.01, lr=1e-4, embedder_lr_mult=50)
    assert [g.get("lr") for g in groups] == [None, None, 5e-3, 5e-3]     # backbone groups first, as before
    ema = EMA(model, 0.9)
    assert any(n.startswith("cell_embedder.") for n in ema.names)
    opt = torch.optim.AdamW(groups, lr=1e-4)
    b = to_device(emb, DEVICE)
    for _ in range(3):
        loss, _, _ = forward(model, b, "linear")
        loss.backward()
        opt.step()
        opt.zero_grad()
    assert model.cell_embedder.head[-1].weight.abs().sum() > 0           # it learned something
    save_model(model, tmp_path / "ckpt", meta, horizon=H)
    assert (tmp_path / "ckpt" / EMBEDDER_FILE).exists()
    again, _ = load_model(tmp_path / "ckpt", device=DEVICE)
    with torch.no_grad():
        torch.testing.assert_close(forward(model.eval(), b)[1], forward(again.eval(), b)[1])
