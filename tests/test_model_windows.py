"""Shard windows -> Chronos-2 batches, on the real pilot shards."""

import numpy as np

from patchfm.data.shards import ShardStore
from patchfm.model.windows import RESP, STIM, WindowBatches, chronos2_batch, eval_windows, prepare, to_physical

C, H = 2048, 1024


def test_batch_layout(pilot_shards):
    store = ShardStore(pilot_shards)
    w, rows = store.sample_windows(np.random.default_rng(0), 6, C + H, clamp_modes=["CC"])
    x = prepare(store, w, rows, "fixed")
    b = chronos2_batch(x, C, H)
    assert b["context"].shape == (12, C)
    assert b["future_covariates"].shape == b["future_target"].shape == (12, H)
    assert b["num_output_patches"] == H // 16
    assert (b["group_ids"] == np.repeat(np.arange(6), 2)).all()
    np.testing.assert_array_equal(b["context"][STIM::2], x[:, :C, STIM])
    np.testing.assert_array_equal(b["context"][RESP::2], x[:, :C, RESP])
    # stimulus: known future covariate, never a target; response: the target
    np.testing.assert_array_equal(b["future_covariates"][STIM::2], x[:, C:, STIM])
    assert np.isnan(b["future_covariates"][RESP::2]).all()
    np.testing.assert_array_equal(b["future_target"][RESP::2], x[:, C:, RESP])
    assert np.isnan(b["future_target"][STIM::2]).all()


def test_fixed_norm_matches_store_and_inverts(pilot_shards):
    store = ShardStore(pilot_shards)
    w, rows = store.sample_windows(np.random.default_rng(1), 8, 4_000)
    x = prepare(store, w, rows, "fixed")
    for i, r in enumerate(rows):
        np.testing.assert_allclose(x[i], store.normalize(w[i], store.sweeps.clamp_mode.iloc[r]), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(to_physical(store, x[..., RESP], rows, "fixed"), w[..., RESP], atol=1e-3)
    q = np.repeat(x[:, None, :, RESP], 3, axis=1)                  # [n, Q, L] like quantile output
    np.testing.assert_allclose(to_physical(store, q, rows, "fixed")[:, 1], w[..., RESP], atol=1e-3)
    np.testing.assert_array_equal(prepare(store, w, rows, "instance"), w)


def test_eval_windows_deterministic_and_balanced(pilot_shards):
    store = ShardStore(pilot_shards)
    a, ra = eval_windows(store, 30, 5_000, split="train", seed=1)
    b, rb = eval_windows(store, 30, 5_000, split="train", seed=1)
    np.testing.assert_array_equal(ra, rb)
    np.testing.assert_array_equal(a, b)
    counts = store.sweeps.dandiset_id.iloc[ra].value_counts()
    assert len(counts) == store.sweeps.dandiset_id.nunique() and counts.max() - counts.min() <= 1


def test_training_batches_exclude_heldout(pilot_shards):
    store = ShardStore(pilot_shards)
    ds = WindowBatches(pilot_shards, batch_size=8, context_len=C, horizon=H, norm="fixed", seed=[0, 0],
                       clamp_modes=["CC", "I0"])
    it = iter(ds)
    rows = np.concatenate([next(it)["rows"] for _ in range(20)])
    s = store.sweeps.iloc[rows]
    assert (s.split == "train").all() and not s.heldout_sweep.any() and s.clamp_mode.isin(["CC", "I0"]).all()
    resumed = next(iter(WindowBatches(pilot_shards, batch_size=8, context_len=C, horizon=H, norm="fixed",
                                      seed=[0, 500], clamp_modes=["CC", "I0"])))
    assert not np.array_equal(resumed["context"], next(iter(ds))["context"])   # resume draws new windows
