"""Shard windows -> Chronos-2 batches, on the real pilot shards."""

import numpy as np

from patchfm.data.shards import ShardStore
import pytest

from patchfm.model.windows import (RESP, STIM, SupportSampler, WindowBatches, anchors, chronos2_batch, eval_windows,
                                   has_spike, load_eval_set, load_eval_support, prepare, prepare_support, range_stats,
                                   sample_with_spikes, save_eval_set, to_physical)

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


def test_eval_set_survives_a_rebuild(pilot_shards, tmp_path):
    """Rows are found again by sweep_uid after the sweep table is reordered, as happens when a rebuild
    adds a dandiset; a sweep that has gone is an error."""
    store = ShardStore(pilot_shards)
    w, rows = eval_windows(store, 12, 3_000, split="train", seed=2)
    save_eval_set(tmp_path / "val_set.npz", store, w, rows)
    w2, rows2 = load_eval_set(tmp_path / "val_set.npz", store)
    np.testing.assert_array_equal(w2, w)
    np.testing.assert_array_equal(rows2, rows)
    rebuilt = ShardStore(pilot_shards)
    rebuilt.sweeps = rebuilt.sweeps.iloc[::-1].reset_index(drop=True)
    _, rows3 = load_eval_set(tmp_path / "val_set.npz", rebuilt)
    np.testing.assert_array_equal(rebuilt.sweeps.sweep_uid.to_numpy()[rows3], store.sweeps.sweep_uid.to_numpy()[rows])
    rebuilt.sweeps = rebuilt.sweeps[~rebuilt.sweeps.sweep_uid.isin(store.sweeps.sweep_uid.iloc[rows[:1]])]
    with pytest.raises(ValueError, match="no longer in"):
        load_eval_set(tmp_path / "val_set.npz", rebuilt)


def test_norm_stats_override(pilot_shards):
    """Pinned stats (a checkpoint's) replace the manifest's, in the store and in the training workers."""
    store = ShardStore(pilot_shards)
    pinned = {m: {c: {"mean": st["mean"] + 1.0, "std": st["std"] * 2} for c, st in d.items()}
              for m, d in store.manifest["norm_stats"].items()}
    cc = pinned["CC"]["response"]
    w, rows = store.sample_windows(np.random.default_rng(3), 4, 2_000, clamp_modes=["CC"])
    x = prepare(ShardStore(pilot_shards, pinned), w, rows, "fixed")
    np.testing.assert_allclose(x[..., RESP], (w[..., RESP] - cc["mean"]) / cc["std"], rtol=1e-5, atol=1e-6)
    C2, H2 = 1_008, 992
    b = next(iter(WindowBatches(pilot_shards, batch_size=4, context_len=C2, horizon=H2, norm="fixed", seed=[0],
                                clamp_modes=["CC"], norm_stats=pinned)))
    again = WindowBatches(pilot_shards, batch_size=4, context_len=C2, horizon=H2, norm="fixed", seed=[0],
                          clamp_modes=["CC"])
    a = next(iter(again))                                   # same seed, same windows, manifest stats
    np.testing.assert_array_equal(a["rows"], b["rows"])
    mv = a["context"][RESP::2] * store.manifest["norm_stats"]["CC"]["response"]["std"] \
        + store.manifest["norm_stats"]["CC"]["response"]["mean"]
    np.testing.assert_allclose(b["context"][RESP::2], (mv - cc["mean"]) / cc["std"], rtol=1e-4, atol=1e-4)


def test_anchored_norm(pilot_shards):
    """Response relative to its last context value (so it starts at 0), stimulus as with "fixed"."""
    store = ShardStore(pilot_shards)
    w, rows = store.sample_windows(np.random.default_rng(4), 8, C + H, clamp_modes=["CC"])
    x = prepare(store, w, rows, "anchored", C)
    fixed = prepare(store, w, rows, "fixed")
    _, std = store.norm_params(rows)
    np.testing.assert_allclose(x[:, C - 1, RESP], 0.0, atol=1e-6)
    np.testing.assert_allclose(x[..., RESP], (w[..., RESP] - w[:, C - 1:C, RESP]) / std[:, None, RESP], rtol=1e-5, atol=1e-5)
    np.testing.assert_array_equal(x[..., STIM], fixed[..., STIM])
    a = anchors(w, C)
    np.testing.assert_allclose(to_physical(store, x[..., RESP], rows, "anchored", anchor=a), w[..., RESP], atol=1e-3)
    q = np.repeat(x[:, None, C:, RESP], 3, axis=1)                  # [n, Q, H] like quantile output
    np.testing.assert_allclose(to_physical(store, q, rows, "anchored", anchor=a)[:, 2], w[:, C:, RESP], atol=1e-3)
    with pytest.raises(ValueError, match="anchors"):
        prepare(store, w, rows, "anchored")                         # no context_len, so no anchor
    with pytest.raises(ValueError, match="anchors"):
        to_physical(store, q, rows, "anchored")
    b = next(iter(WindowBatches(pilot_shards, batch_size=4, context_len=C, horizon=H, norm="anchored", seed=[0],
                                clamp_modes=["CC"])))
    np.testing.assert_allclose(b["context"][RESP::2, -1], 0.0, atol=1e-6)


def test_range_stats_map_the_vm_range_onto_unit_interval(pilot_shards):
    store = ShardStore(pilot_shards)
    st = range_stats(store.manifest["norm_stats"], [-140, 80])
    assert st["CC"]["response"] == {"mean": -30.0, "std": 110.0}
    assert st["CC"]["stimulus"] == store.manifest["norm_stats"]["CC"]["stimulus"]
    assert store.manifest["norm_stats"]["CC"]["response"]["mean"] != -30.0           # input left untouched
    w, rows = store.sample_windows(np.random.default_rng(5), 4, 1_000, clamp_modes=["CC"])
    w[:, 0, RESP], w[:, 1, RESP] = -140.0, 80.0
    x = prepare(ShardStore(pilot_shards, st), w, rows, "fixed")
    np.testing.assert_allclose(x[:, :2, RESP], [[-1.0, 1.0]] * 4, atol=1e-6)


def test_batch_layout_with_support(pilot_shards):
    store = ShardStore(pilot_shards)
    w, rows = store.sample_windows(np.random.default_rng(6), 3, C + H, clamp_modes=["CC"])
    sw, sr = SupportSampler(store, C + H, clamp_modes=["CC"]).sample(np.random.default_rng(7), rows, k=2)
    x, xs = prepare(store, w, rows, "fixed"), prepare_support(store, (sw, sr), "fixed", C, C + H)
    b = chronos2_batch(x, C, H, xs)
    assert b["context"].shape == (3 * 6, C) and (b["group_ids"] == np.repeat(np.arange(3), 6)).all()
    target = np.isnan(b["future_covariates"][:, 0])
    np.testing.assert_array_equal(np.flatnonzero(target), [1, 7, 13])        # one target response per group
    np.testing.assert_array_equal(b["future_target"][target], x[:, C:, RESP])
    assert np.isnan(b["future_target"][~target]).all() and not np.isnan(b["future_covariates"][~target]).any()
    np.testing.assert_array_equal(b["context"][3::6], xs[:, 0, :C, RESP])    # first support's response, past...
    np.testing.assert_array_equal(b["future_covariates"][3::6], xs[:, 0, C:, RESP])   # ...and future, both known
    np.testing.assert_array_equal(chronos2_batch(x, C, H)["context"], b["context"].reshape(3, 6, C)[:, :2].reshape(6, C))


def test_support_sampler(pilot_shards):
    store = ShardStore(pilot_shards)
    w, rows = store.sample_windows(np.random.default_rng(8), 12, C + H, clamp_modes=["CC"])
    sampler = SupportSampler(store, C + H, clamp_modes=["CC"])
    sw, sr = sampler.sample(np.random.default_rng(9), rows, k=1)
    cell = store.sweeps.cell_idx.to_numpy()
    assert (cell[sr[:, 0]] == cell[rows]).all() and (sr[:, 0] != rows).all()   # same cell, another sweep
    sw2, sr2 = sampler.sample(np.random.default_rng(9), rows, k=1)
    np.testing.assert_array_equal(sr, sr2)
    np.testing.assert_array_equal(sw, sw2)
    one = sampler.sample(np.random.default_rng(9), rows, k=1, candidates=1)[0]
    assert (np.ptp(sw[:, 0, :, STIM], axis=1) >= np.ptp(one[:, 0, :, STIM], axis=1)).all()   # most-varied of 8


def test_support_leaves_target_windows_unchanged(pilot_shards, tmp_path):
    kw = dict(batch_size=4, context_len=C, horizon=H, norm="fixed", seed=[0, 0], clamp_modes=["CC"])
    plain = next(iter(WindowBatches(pilot_shards, **kw)))
    with_support = next(iter(WindowBatches(pilot_shards, support_sweeps=1, **kw)))
    np.testing.assert_array_equal(plain["rows"], with_support["rows"])
    np.testing.assert_array_equal(plain["context"], with_support["context"].reshape(4, 4, C)[:, :2].reshape(8, C))
    store = ShardStore(pilot_shards)
    w, rows = eval_windows(store, 6, C + H, split="train", seed=3)
    sup = SupportSampler(store, C + H, split="train").sample(np.random.default_rng(1), rows, k=1)
    save_eval_set(tmp_path / "v.npz", store, w, rows, sup)
    sw, sr = load_eval_support(tmp_path / "v.npz", store)
    np.testing.assert_allclose(sw, sup[0], atol=0.07)                 # stored as float16
    np.testing.assert_array_equal(sr, sup[1])
    save_eval_set(tmp_path / "plain.npz", store, w, rows)
    assert load_eval_support(tmp_path / "plain.npz", store) is None


def test_spike_oversampling(pilot_shards):
    """Half of each batch comes from windows with a spike in the horizon; the other half are ordinary draws."""
    store = ShardStore(pilot_shards)
    rng = np.random.default_rng(10)
    natural = has_spike(store, store.sample_windows(rng, 200, C + H, clamp_modes=["CC"])[0], C).mean()
    if natural == 0:
        pytest.skip("no spikes in the pilot shards' CC windows")
    w, rows = sample_with_spikes(store, rng, 16, C + H, C, 0.5, clamp_modes=["CC"])
    assert w.shape == (16, C + H, 2) and rows.shape == (16,)
    assert has_spike(store, w[8:], C).all()                                    # the drawn-for-spikes half
    assert has_spike(store, w, C).mean() >= 0.5 > natural
    np.testing.assert_array_equal(sample_with_spikes(store, np.random.default_rng(3), 4, C + H, C, 0.0)[1],
                                  store.sample_windows(np.random.default_rng(3), 4, C + H)[1])   # off = as before
    b = next(iter(WindowBatches(pilot_shards, batch_size=8, context_len=C, horizon=H, norm="fixed", seed=[0],
                                clamp_modes=["CC"], spike_frac=0.5)))
    assert b["context"].shape == (16, C)


def test_spike_frac_holds_on_average_for_small_batches(monkeypatch):
    """spike_frac 0.25 at batch size 2 asks for half a window: it must come up every other batch, not be rounded to 0."""
    from patchfm.model import windows as mw

    class Store:
        def sample_windows(self, rng, n, length, **kw):
            return np.zeros((n, length, 2)), np.full(n, -1)

    monkeypatch.setattr(mw, "has_spike", lambda store, w, c: np.ones(len(w), bool))
    rng, drawn = np.random.default_rng(0), []

    def count(store, rng_, n, length, **kw):        # the first draw of a batch is its ordinary windows
        drawn.append(n)
        return np.zeros((n, length, 2)), np.full(n, -1)

    monkeypatch.setattr(Store, "sample_windows", count)
    for n, frac, want in ((2, 0.25, 0.25), (8, 0.25, 0.25), (3, 0.5, 0.5), (4, 0.0, 0.0)):
        ordinary = []
        for _ in range(2000):
            drawn.clear()
            _, rows = mw.sample_with_spikes(Store(), rng, n, 8, 4, frac)
            assert len(rows) == n
            ordinary.append(drawn[0])
        assert abs(1 - np.mean(ordinary) / n - want) < 0.03
