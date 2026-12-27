"""The sample head: energy score, a fresh head's samples, and its loss in the model (chronos-2-small)."""

import numpy as np
import pytest
import torch

from patchfm.model.evaluate import sample_crps
from patchfm.model.sample_head import SampleHead, diff_energy_score, energy_score
from patchfm.model.spike_head import van_rossum_loss

D, PATCH = 64, 16


def test_energy_score_is_the_crps_in_one_dimension():
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(5, 7, 1, generator=g), torch.randn(5, 1, generator=g)
    m = x.shape[1]
    want = (x - y[:, None]).abs().mean((1, 2)) - (x - x.transpose(1, 2)).abs().sum((1, 2)) / (2 * m * (m - 1))
    torch.testing.assert_close(energy_score(x, y, eps=0.0), want)
    np.testing.assert_allclose(sample_crps(x.numpy(), y.numpy()), want.numpy(), rtol=1e-5)


def test_energy_score_prefers_the_true_distribution():
    """Trajectories that are a spike at a jittered time: samples with the same jitter score better than samples all
    at the mean time (a sure forecast), and better than a smeared bump (what a median-type forecast does)."""
    g = np.random.default_rng(0)
    H, n, m = 200, 400, 16
    t = np.arange(H)

    def spikes(times):
        return np.exp(-0.5 * ((t - np.asarray(times)[..., None]) / 1.5) ** 2)

    y = torch.tensor(spikes(100 + g.normal(0, 8, n)), dtype=torch.float32)
    right = torch.tensor(spikes(100 + g.normal(0, 8, (n, m))), dtype=torch.float32)
    sure = torch.tensor(spikes(np.full((n, m), 100.0)), dtype=torch.float32)
    smear = torch.tensor(np.exp(-0.5 * ((t - 100) / 8.0) ** 2) * 0.19, dtype=torch.float32).expand(n, m, H)
    es = {k: energy_score(v, y).mean().item() for k, v in {"right": right, "sure": sure, "smear": smear}.items()}
    assert es["right"] < es["sure"] and es["right"] < es["smear"]


def test_differences_catch_white_noise():
    """Smooth random trajectories, a median that misses them: the plain energy score can't tell median + white noise
    (sd = the median's RMS error) from samples of the right kind, which c2_smp_v1's head exploited. With the energy
    score of lag differences added, white noise scores worst and the right samples best."""
    torch.manual_seed(0)
    H, n, m = 4096, 64, 8                    # the horizon trained on (at 1024 the slow parts are relatively rougher)
    t = torch.arange(H, dtype=torch.float32)

    def smooth(k):
        f, ph = torch.rand(k, 6, 1) * 8, torch.rand(k, 6, 1) * 6.28
        return torch.sin(2 * torch.pi * f * t / H + ph).sum(1) * 0.3

    y = smooth(n) + 0.02 * torch.randn(n, H)
    med = torch.zeros(n, H)
    rmse = ((y - med) ** 2).mean().sqrt()
    cands = {"median": med[:, None].expand(n, m, H), "white": med[:, None] + rmse * torch.randn(n, m, H),
             "right": torch.stack([smooth(n) for _ in range(m)], 1) + 0.02 * torch.randn(n, m, H)}
    es = {k: energy_score(x, y).mean().item() for k, x in cands.items()}
    both = {k: es[k] + diff_energy_score(x, y, (1, 8, 64)).mean().item() for k, x in cands.items()}
    assert abs(es["white"] - es["right"]) < 0.05 * es["right"] and es["white"] < es["median"]
    assert both["right"] < both["median"] < both["white"]


def test_fresh_head_samples_the_median_and_learns_to_spread():
    torch.manual_seed(0)
    head = SampleHead(D, PATCH, "relu", samples_per_ms=25.0, n_samples=6, width=32, layers=1, heads=2, noise_dim=8)
    tokens, median = torch.randn(3, 4, D), torch.randn(3, 4 * PATCH - 5)
    s = head(tokens, median)
    assert s.shape == (3, 6, 4 * PATCH - 5)
    torch.testing.assert_close(s, median[:, None].expand_as(s))
    # targets scattered around the median: the energy score pulls the samples apart
    y = median + torch.randn(3, median.shape[-1])
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    for _ in range(200):
        loss = energy_score(head(tokens, median), y + 0.5 * torch.randn_like(y)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    s = head(tokens, median).detach()
    assert s.std(1).mean() > 0.1


def test_spike_trace_distance_is_van_rossum():
    """Squared Euclidean distance between two spike traces = van Rossum distance of their soft spike trains."""
    head = SampleHead(D, PATCH, "relu", samples_per_ms=25.0, width=32, layers=1, heads=2)
    H = 2000
    v = torch.full((2, H), -65.0)
    v[0, 400:410] = 30.0                     # a spike at 16 ms
    v[1, 500:510] = 30.0                     # one at 20 ms
    v0 = torch.full((2,), -65.0)
    x = head.spike_trace(v, v0)
    from patchfm.model.spike_emd import soft_spikes
    s = soft_spikes(v, v0, 0.0, 5.0, 20.0)
    want = van_rossum_loss(s[:1], s[1:], 5.0 * 25.0).item()
    got = ((x[0] - x[1]) ** 2).sum().item()
    assert got == pytest.approx(want, rel=0.02)


# ------------------------------------------------------------------ in the model's loss (chronos-2-small)

SMALL = "autogluon/chronos-2-small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
C, HZ = 2048, 512


def test_forward_draws_samples_and_adds_the_energy_score(pilot_shards, tmp_path):
    from patchfm.data.shards import ShardStore
    from patchfm.model.chronos2 import forward, load_model, save_model, to_device
    from patchfm.model.sample_head import attach_sample_head
    from patchfm.model.windows import chronos2_batch, prepare, response_loc_scale, sample_with_spikes
    store = ShardStore(pilot_shards)
    w, rows = sample_with_spikes(store, np.random.default_rng(0), 4, C + HZ, C, 0.75, clamp_modes=["CC"])
    batch = chronos2_batch(prepare(store, w, rows, "fixed", C), C, HZ)
    batch["resp_loc_scale"] = response_loc_scale(store, w, rows, "fixed", C)
    try:
        model, meta = load_model(SMALL, "fixed", device=DEVICE)
    except OSError as e:
        pytest.skip(f"{SMALL} unavailable: {e}")
    b = to_device(batch, DEVICE)
    with torch.no_grad():
        plain, q, _ = forward(model, b, "linear")
    attach_sample_head(model, store.rate_hz, n_samples=4, width=64, layers=1, weight=0.5, spike_weight=0.1,
                       diff_lags=(1, 8), diff_weight=0.3)
    model.train()
    out, parts = {}, {}
    loss, q2, _ = forward(model, b, "linear", parts=parts, out=out)
    smp = out["samples"]
    assert smp.shape == (4, 4, HZ)
    i_med = int(torch.argmin((model.quantiles.to(q2) - 0.5).abs()))
    torch.testing.assert_close(smp, q2[:, None, i_med].expand_as(smp).float())     # fresh head: the median
    assert set(parts) == {"quantile", "energy", "energy_diff", "energy_spike"}
    torch.testing.assert_close(loss, parts["quantile"] + 0.5 * parts["energy"] + 0.3 * parts["energy_diff"]
                               + 0.1 * parts["energy_spike"])
    loss.backward()
    assert model.sample_head.out.output_layer.weight.grad.abs().sum() > 0
    # saved and loaded with the model
    save_model(model, tmp_path / "ck", meta, HZ)
    again, _ = load_model(tmp_path / "ck", "fixed", device=DEVICE)
    assert hasattr(again, "sample_head") and again.sample_head.spike_weight == 0.1
    assert again.sample_head.diff_lags == (1, 8) and again.sample_head.diff_weight == 0.3
    for a, c in zip(model.sample_head.state_dict().values(), again.sample_head.state_dict().values()):
        torch.testing.assert_close(a, c)


# ------------------------------------------------------------------ flow-matching head

def test_flow_head_learns_sharp_spikes_at_jittered_times():
    """One spike (height 1, sd 1 sample) at a uniform time in [16, 48) of 64 samples. The median of that is flat and a
    single trace that hedges is a low bump (max ~0.08); flow samples should be whole spikes whose times spread."""
    from patchfm.model.sample_head import FlowHead
    torch.manual_seed(0)
    H, n = 64, 64
    head = FlowHead(8, PATCH, "relu", samples_per_ms=25.0, width=64, layers=2, heads=4, draws=8, scale=0.1, steps=32)
    tokens, median = torch.zeros(n, H // PATCH, 8), torch.zeros(n, H)
    t = torch.arange(H, dtype=torch.float32)

    def spikes(k):
        return torch.exp(-0.5 * (t - (16 + 32 * torch.rand(k, 1))) ** 2)

    opt = torch.optim.Adam(head.parameters(), lr=2e-3)
    for _ in range(800):
        loss = head.loss(tokens, median, spikes(n))
        opt.zero_grad()
        loss.backward()
        opt.step()
    s = head(tokens[:4], median[:4], m=64).reshape(-1, H)
    peak, at = s.max(-1)
    assert peak.median() > 0.75                        # whole spikes, not hedging bumps
    # at times spread like the truth's (sd 9.2), and only where spikes are: without a position encoding the head put
    # its spike in any patch (sd ~19, half outside [16, 48))
    assert 6 < at.float().std() < 13 and ((at >= 14) & (at <= 49)).float().mean() > 0.95


def test_flow_head_in_the_model(pilot_shards, tmp_path):
    from patchfm.data.shards import ShardStore
    from patchfm.model.chronos2 import forward, load_model, save_model, to_device
    from patchfm.model.sample_head import attach_sample_head
    from patchfm.model.windows import chronos2_batch, prepare, sample_with_spikes
    store = ShardStore(pilot_shards)
    w, rows = sample_with_spikes(store, np.random.default_rng(0), 4, C + HZ, C, 0.75, clamp_modes=["CC"])
    batch = chronos2_batch(prepare(store, w, rows, "fixed", C), C, HZ)
    try:
        model, meta = load_model(SMALL, "fixed", device=DEVICE)
    except OSError as e:
        pytest.skip(f"{SMALL} unavailable: {e}")
    b = to_device(batch, DEVICE)
    attach_sample_head(model, store.rate_hz, kind="flow", n_samples=3, width=64, layers=1, weight=0.5, steps=4)
    model.train()
    parts = {}
    loss, _, _ = forward(model, b, "linear", parts=parts)
    assert set(parts) == {"quantile", "flow"} and parts["flow"] > 0
    torch.testing.assert_close(loss, parts["quantile"] + 0.5 * parts["flow"])
    loss.backward()
    assert model.sample_head.out.weight.grad.abs().sum() > 0
    model.eval()
    out = {}
    with torch.no_grad():
        forward(model, b, "linear", out=out)
    assert out["samples"].shape == (4, 3, HZ) and torch.isfinite(out["samples"]).all()
    save_model(model, tmp_path / "ck", meta, HZ)
    again, _ = load_model(tmp_path / "ck", "fixed", device=DEVICE)
    assert again.sample_head.kind == "flow" and again.sample_head.steps == 4
    for a, c in zip(model.sample_head.state_dict().values(), again.sample_head.state_dict().values()):
        torch.testing.assert_close(a, c)


def test_flow_clip_bounds_samples_and_heun_runs():
    """clip bounds the sampled residual (model units), whatever the velocity; the Heun sampler gives finite samples."""
    from patchfm.model.sample_head import FlowHead
    torch.manual_seed(0)
    head = FlowHead(8, PATCH, "relu", samples_per_ms=25.0, width=32, layers=1, heads=2, steps=8, clip=1.5)
    with torch.no_grad():
        head.out.bias.fill_(3.0)                        # a velocity that drives every sample far out
    tokens, median = torch.randn(2, 4, 8), torch.randn(2, 4 * PATCH)
    s = head(tokens, median, m=5)
    assert (s - median[:, None]).abs().max() <= 1.5 + 1e-4
    head.clip = None
    assert (head(tokens, median, m=5) - median[:, None]).abs().max() > 1.5
    head.solver, head.clip = "heun", 1.5
    s = head(tokens, median, m=5)
    assert torch.isfinite(s).all() and (s - median[:, None]).abs().max() <= 1.5 + 1e-4


def test_lowpass_matches_scipy_and_keeps_peak_times():
    """The samples' low-pass is scipy's zero-phase Bessel filter; the ends and the times of peaks stay put."""
    from scipy.signal import bessel, sosfiltfilt

    from patchfm.model.sample_head import lowpass
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.normal(size=(2, 3, 1024)), -1)
    y = lowpass(torch.as_tensor(x), 25.0, 3.0).numpy()
    ref = sosfiltfilt(bessel(4, 3.0, fs=25.0, output="sos", norm="mag"), x, axis=-1)
    np.testing.assert_allclose(y[..., 50:-50], ref[..., 50:-50], atol=1e-4)
    np.testing.assert_allclose(y[..., [0, -1]], x[..., [0, -1]], atol=1e-9)
    t = np.arange(1024)
    spike = 80 * np.exp(-0.5 * ((t - 400) / 10) ** 2)
    assert lowpass(torch.as_tensor(spike), 25.0, 3.0).argmax() == 400
    assert lowpass(torch.ones(1, 8), 25.0, 3.0).sub(1).abs().max() < 1e-6        # shorter than the filter
    with pytest.raises(ValueError):
        lowpass(torch.ones(1, 64), 25.0, 12.5)


def test_flow_lowpass_smooths_samples_and_is_saved():
    from patchfm.model.sample_head import FlowHead, lowpass
    torch.manual_seed(0)
    head = FlowHead(8, PATCH, "relu", samples_per_ms=25.0, width=32, layers=1, heads=2, steps=4)
    tokens, median = torch.randn(2, 8, 8), torch.randn(2, 8 * PATCH - 3)
    raw = head(tokens, median, m=3, generator=torch.Generator().manual_seed(1))
    head.lowpass_khz = 3.0
    s = head(tokens, median, m=3, generator=torch.Generator().manual_seed(1))
    torch.testing.assert_close(s, lowpass(raw, 25.0, 3.0))
    assert s.shape == raw.shape and s.diff().abs().mean() < raw.diff().abs().mean() / 2
    assert FlowHead(**head.saved_config()).lowpass_khz == 3.0


def test_flow_transforms_invert_and_tame_errors_at_peaks():
    """decode undoes encode for every transform; arcsinh_linear matches arcsinh near the median and turns the same
    latent error into fewer mV at a spike's peak; a changed transform is saved."""
    from patchfm.model.sample_head import TRANSFORMS, FlowHead
    r = torch.cat([-torch.logspace(-4, 1, 60), torch.zeros(1), torch.logspace(-4, 1, 60)])
    heads = {t: FlowHead(8, PATCH, "relu", samples_per_ms=25.0, width=32, layers=1, heads=2, transform=t)
             for t in TRANSFORMS}
    for h in heads.values():
        torch.testing.assert_close(h.decode(h.encode(r)), r, rtol=1e-4, atol=1e-6)
    a, b = heads["arcsinh"], heads["arcsinh_linear"]
    near, peak = torch.tensor([0.01]), torch.tensor([4.5])
    torch.testing.assert_close(a.encode(near), b.encode(near), rtol=0.03, atol=0.0)
    err = [float(h.decode(h.encode(peak) + 0.1) - peak) for h in (a, b)]
    assert err[1] < err[0] / 4
    a.set_transform("arcsinh_linear", 0.02, 2.0)
    again = FlowHead(**a.saved_config())
    assert (again.transform, again.linear_scale) == ("arcsinh_linear", 2.0)
    with pytest.raises(ValueError):
        a.set_transform("log", 0.02)


def test_freeze_backbone_trains_only_the_sample_head():
    from patchfm.model.training import EMA, freeze_backbone, param_groups

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.body = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.Dropout(0.5))
            self.sample_head = torch.nn.Linear(4, 2)

    net = Net()
    freeze_backbone(net)
    assert not net.training and not net.body[1].training
    assert [n for n, p in net.named_parameters() if p.requires_grad] == ["sample_head.weight", "sample_head.bias"]
    groups = param_groups(net, 0.01, 0.0, 50, 1e-3)
    assert [g["lr"] for g in groups] == [1e-3, 1e-3] and EMA(net, 0.9).names == ["sample_head.weight", "sample_head.bias"]
    net.sample_head(net.body(torch.ones(1, 4))).sum().backward()
    assert net.body[0].weight.grad is None and net.sample_head.weight.grad is not None
    with pytest.raises(ValueError):
        freeze_backbone(net.body)


def test_flow_start_grid_and_training_times():
    """The sampler's times follow grid_power; before t_min the head is only asked at t_min, from a state with the noise
    level there; grid_share moves training draws to the start; all three are saved."""
    from patchfm.model.sample_head import FlowHead
    torch.manual_seed(0)
    head = FlowHead(8, PATCH, "relu", samples_per_ms=25.0, width=32, layers=1, heads=2, steps=8, solver="heun",
                    scale=1.0, transform="linear")
    tokens, median = torch.randn(2, 16, 8), torch.zeros(2, 16 * PATCH)
    seen = []

    def exact(cond, x, t):                              # x1 is the constant 2: the end point 2 whatever the state
        seen.append((float(t[0, 0]), float(x.std())))
        return (2.0 - x) / (1 - t[..., None])

    head.velocity = exact
    for power, t_min in ((1.0, 0.0), (2.0, 0.0), (2.0, 0.1)):
        seen.clear()
        head.grid_power, head.t_min = power, t_min
        torch.testing.assert_close(head(tokens, median, m=4), torch.full((2, 4, 16 * PATCH), 2.0))
        want = sorted({max(t_min, (i / 8) ** power) for i in range(8)})
        assert sorted({round(t, 5) for t, _ in seen}) == [round(t, 5) for t in want]
        assert seen[0][1] == pytest.approx(1 - t_min, abs=0.05)         # all noise at the start, scaled to t_min
    t = head._times(1000, 20, "cpu")
    assert (t < 0.05).float().mean() < 0.005
    head.grid_share = 0.5
    t = head._times(1000, 20, "cpu")
    assert (t < 0.05).float().mean() == pytest.approx(0.5 * 0.05 ** 0.5, abs=0.015)
    again = FlowHead(**head.saved_config())
    assert (again.t_min, again.grid_power, again.grid_share) == (0.1, 2.0, 0.5)
