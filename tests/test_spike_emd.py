"""Earth mover's distance between spike trains (metric and loss) and the soft spike operator, on real pilot sweeps."""

import numpy as np
import pytest
import torch
from scipy.ndimage import uniform_filter1d
from scipy.stats import wasserstein_distance

from patchfm.data.shards import ShardStore
from patchfm.model.metrics import dvdt_spikes, emd
from patchfm.model.spike_emd import SpikeEMD, soft_spikes, transport
from patchfm.model.windows import RESP

H = 8_192


def troughs(v: np.ndarray, peaks: np.ndarray) -> np.ndarray:
    return np.array([v[a:b].min() for a, b in zip(peaks[:-1], peaks[1:])])


def spiking_sweep(store: ShardStore, plateau: bool) -> np.ndarray:
    """Response (mV) of the pilot CC sweep with the most dV/dt spikes, among those whose troughs between spikes
    all fall below -25 mV (plateau False) or all stay above -20 mV (plateau True: 000008 at high currents)."""
    s = store.sweeps
    best, n_best = None, 1
    for i in s.index[(s.clamp_mode == "CC") & (s.response_max > 0) & (s.length >= H)]:
        v = store.sweep(i)[:H + 1, RESP].astype(np.float32)
        pk = dvdt_spikes(v[1:], store.rate_hz)[1]
        tr = troughs(v[1:], pk)
        if pk.size > n_best and ((tr > -20).all() if plateau else (tr < -25).all()):
            best, n_best = v, pk.size
    if best is None:
        pytest.skip("no such spiking CC sweep in the pilot shards")
    return best


@pytest.fixture(scope="module")
def spiking(pilot_shards):
    """(store, response mV [H + 1]) of a pilot CC sweep with several spikes that repolarize below -25 mV."""
    store = ShardStore(pilot_shards)
    return store, spiking_sweep(store, plateau=False)


def test_emd_metric_is_the_wasserstein_distance(spiking):
    store, v = spiking
    ms = store.rate_hz * 1e-3
    pk = dvdt_spikes(v[1:], store.rate_hz)[1]
    pk = pk[pk < H - 3 * ms]
    assert pk.size >= 3
    assert emd(pk, pk, H, 1 / ms) == 0.0
    for k in (1, 2):                                  # every spike k ms late: the mean displacement is k ms
        assert emd(pk, pk + int(k * ms), H, 1 / ms) == pytest.approx(k, rel=1e-6)
    other = pk[::2] + 7
    assert emd(pk, other, H, 1 / ms) == pytest.approx(wasserstein_distance(pk, other) / ms, rel=1e-9)
    # no spikes count as uniform over the window; two empty trains are 0 apart
    grid = np.arange(H)
    assert emd(pk, [], H, 1 / ms) == pytest.approx(wasserstein_distance(pk, grid) / ms, rel=1e-6)
    assert emd([], [], H, 1 / ms) == 0.0


def test_transport_keeps_counts(spiking):
    """The loss's distance: the EMD with counts kept, so unmatched spikes move to the end of the horizon."""
    store, v = spiking
    ms = store.rate_hz * 1e-3
    pk = dvdt_spikes(v[1:], store.rate_hz)[1]
    pk = pk[pk < H - 3 * ms]
    train = torch.zeros(1, H, dtype=torch.float64)
    train[0, pk] = 1
    late = torch.zeros_like(train)
    late[0, pk + int(2 * ms)] = 1
    # equal counts: k times the unit-mass distance of the metric, i.e. 2 ms per spike here
    assert transport(late, train, 1 / ms).item() == pytest.approx(pk.size * emd(pk, pk + int(2 * ms), H, 1 / ms))
    assert transport(late, train, 1 / ms).item() == pytest.approx(2.0 * pk.size, rel=1e-6)
    # a train with only the first spike, right on time, pays for the missing ones only: each the time left after it
    first = torch.zeros_like(train)
    first[0, pk[0]] = 1
    missing = ((H - pk[1:]) / ms).sum()
    assert transport(first, train, 1 / ms).item() == pytest.approx(missing, rel=1e-6)
    assert transport(first, train, 1 / ms).item() < transport(torch.zeros_like(train), train, 1 / ms).item()
    # (the unit-mass EMD of the paper scores that partial train worse than no spikes at all)
    assert emd(pk, pk[:1], H, 1 / ms) > emd(pk, [], H, 1 / ms)


def test_soft_spikes_count_spikes_not_ripple(spiking):
    store, v = spiking
    pk = dvdt_spikes(v[1:], store.rate_hz)[1]
    x = torch.tensor(v[1:])[None]
    v0 = torch.tensor(v[:1])
    s = soft_spikes(x, v0, theta=0.0, width=5.0, rearm=20.0)
    assert s.shape == (1, H) and (s >= 0).all()
    assert s.sum().item() == pytest.approx(pk.size, rel=0.1)        # about one per spike
    # each spike's mass sits on its rising edge, before its peak
    mass_at = np.flatnonzero(s[0].numpy() > 0.05)
    assert all(np.any((mass_at <= p) & (mass_at > p - int(2e-3 * store.rate_hz))) for p in pk)
    # a quiet recording's noise (the sweep minus its 2 ms moving average) held at theta, as a trace sitting at the
    # threshold in depolarization block: it crosses theta again and again, but is one excursion, worth < 1 spike
    sw = store.sweeps
    quiet = next(i for i in sw.index[(sw.clamp_mode == "CC") & (sw.length >= H + 1)]
                 if dvdt_spikes(store.sweep(i)[:H + 1, RESP], store.rate_hz)[1].size == 0)
    noise = store.sweep(quiet)[:H + 1, RESP].astype(np.float64)
    noise -= uniform_filter1d(noise, int(2e-3 * store.rate_hz))
    q = torch.tensor(noise, dtype=torch.float32)[None]
    assert int(((q[0, :-1] < 0) & (q[0, 1:] >= 0)).sum()) > 10
    assert soft_spikes(q[:, 1:], q[:, 0], 0.0, 5.0, 20.0).sum().item() < 0.6
    # the same noise at the reset level (theta - rearm): it restarts an excursion at every crossing, but nothing
    # below the floor (theta - rearm / 2) counts or gets a gradient, so a forecast can't farm spikes there (in
    # training without the floor, the median learnt to sit just below the reset level)
    at_reset = (q - 20.0).requires_grad_(True)
    m = soft_spikes(at_reset[:, 1:], at_reset[:, 0], 0.0, 5.0, 20.0).sum()
    assert m.item() == 0.0
    m.backward()
    assert (at_reset.grad == 0).all()


def test_hard_spikes_count_whole_with_the_soft_gradient(spiking):
    """hard=True: whole spikes forward (an excursion is 1 once its soft peak passes 0.5, else 0), the soft
    operator's gradient backward. A half-height bump, which soft counting scores as a fraction of a spike, is 0."""
    store, v = spiking
    pk = dvdt_spikes(v[1:], store.rate_hz)[1]
    x, v0 = torch.tensor(v[1:])[None], torch.tensor(v[:1])
    h = soft_spikes(x, v0, 0.0, 5.0, 20.0, hard=True)
    assert set(h.unique().tolist()) <= {0.0, 1.0} and h.sum().item() == pk.size
    # the same spikes squashed to half height (peaks near theta): soft counts a fraction each, hard counts none
    rest = float(np.median(v))
    half = torch.tensor(rest + (v - rest) * (0.0 - rest) / (v.max() - rest) * 0.95, dtype=torch.float32)[None]
    soft_n = soft_spikes(half[:, 1:], half[:, 0], 0.0, 5.0, 20.0).sum().item()
    assert 0.1 * pk.size < soft_n < 0.9 * pk.size
    path = half.clone().requires_grad_(True)
    hh = soft_spikes(path[:, 1:], path[:, 0], 0.0, 5.0, 20.0, hard=True)
    assert hh.sum().item() == 0.0
    hh.sum().backward()                                                  # the gradient still raises the bumps
    assert (path.grad > 0).any() and path.grad.sum() > 0


def test_spikes_on_a_plateau_count_once(pilot_shards):
    """The limit of the reset level: a train whose troughs stay above theta - rearm (000008 at high currents) is
    one excursion, so one spike. The loss sees recording and forecast alike, so it only stops scoring those."""
    store = ShardStore(pilot_shards)
    v = torch.tensor(spiking_sweep(store, plateau=True))[None]
    assert dvdt_spikes(v[0, 1:].numpy(), store.rate_hz)[1].size >= 3
    assert soft_spikes(v[:, 1:], v[:, 0], 0.0, 5.0, 20.0).sum().item() == pytest.approx(1.0, abs=0.05)


def test_loss_is_zero_on_the_recording_and_moves_spikes(spiking):
    store, v = spiking
    ms = store.rate_hz * 1e-3
    se = SpikeEMD(weight=1.0, theta_mV=0.0, width_mV=5.0, dt_ms=1 / ms)
    n_spikes = dvdt_spikes(v[1:], store.rate_hz)[1].size
    true = torch.tensor(v[1:])[None]
    v0 = torch.tensor(v[:1])
    e, c = se.terms(true, true, v0)
    assert e.item() == pytest.approx(0, abs=1e-3) and c.item() == pytest.approx(0, abs=1e-6)
    # the recording 1 ms late: about 1 spike-ms per spike, and the gradient points the right way. (It only moves
    # rising edges, so on its own a spike shifts by fractions of its rise per step.)
    late = torch.cat([true[:, :1].expand(1, int(ms)), true[:, :-int(ms)]], dim=1)
    path = late.clone().requires_grad_(True)
    e0, c0 = se.terms(path, true, v0)
    assert e0.item() == pytest.approx(n_spikes, rel=0.15) and c0.item() < 0.05
    first = se.loss(e0, c0).item()
    opt = torch.optim.Adam([path], lr=0.01)
    for _ in range(100):
        loss = se.loss(*se.terms(path, true, v0))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert se.loss(*se.terms(path.detach(), true, v0)).item() < first - 1e-3
    # a flat forecast: no spike mass, the full count error, a finite gradient (zero: -65 mV is below the floor)
    flat = torch.full_like(true, -65.0, requires_grad=True)
    e, c = se.terms(flat, true, v0)
    assert c.item() == pytest.approx(se.spikes(true, v0).sum().item(), rel=1e-3)
    se.loss(e, c).backward()
    assert torch.isfinite(flat.grad).all()
    # counted whole: still 0 on the recording, and still moves a late train toward it
    sh = SpikeEMD(weight=1.0, theta_mV=0.0, width_mV=5.0, dt_ms=1 / ms, hard=True)
    assert sh.terms(true, true, v0)[0].item() == 0.0
    path = late.clone().requires_grad_(True)
    first = sh.loss(*sh.terms(path, true, v0)).item()
    assert first == pytest.approx(n_spikes, rel=0.15)
    opt = torch.optim.Adam([path], lr=0.01)
    for _ in range(300):
        loss = sh.loss(*sh.terms(path, true, v0))
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert sh.loss(*sh.terms(path.detach(), true, v0)).item() < first


# ------------------------------------------------------------------ in the model's loss (chronos-2-small)

SMALL = "autogluon/chronos-2-small"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
C, HZ = 2048, 512


@pytest.fixture(scope="module")
def pilot_batch(pilot_shards):
    """(store, windows, rows, batch) of 4 pilot CC windows, 3 with spikes in the horizon, plus the batch for them."""
    from patchfm.model.windows import chronos2_batch, prepare, response_loc_scale, sample_with_spikes
    store = ShardStore(pilot_shards)
    w, rows = sample_with_spikes(store, np.random.default_rng(0), 4, C + HZ, C, 0.75, clamp_modes=["CC"])
    batch = chronos2_batch(prepare(store, w, rows, "fixed", C), C, HZ)
    batch["resp_loc_scale"] = response_loc_scale(store, w, rows, "fixed", C)
    return store, w, rows, batch


def test_response_loc_scale_gives_mV(pilot_batch):
    from patchfm.model.windows import to_physical
    store, w, rows, batch = pilot_batch
    ls = batch["resp_loc_scale"]
    target = batch["future_target"][RESP::2]
    np.testing.assert_allclose(target * ls[:, 1:] + ls[:, :1], w[:, C:, RESP], atol=1e-3)
    np.testing.assert_allclose(target * ls[:, 1:] + ls[:, :1], to_physical(store, target, rows, "fixed"), atol=1e-4)
    # anchored: the loc is each window's last context value
    from patchfm.model.windows import WindowBatches, prepare, response_loc_scale
    x = prepare(store, w, rows, "anchored", C)
    ls = response_loc_scale(store, w, rows, "anchored", C)
    np.testing.assert_allclose(x[:, C:, RESP] * ls[:, 1:] + ls[:, :1], w[:, C:, RESP], atol=1e-3)
    b = next(iter(WindowBatches(store.root, batch_size=4, context_len=C, horizon=HZ, norm="fixed", seed=[0],
                                spike_emd=True)))
    assert b["resp_loc_scale"].shape == (4, 2)
    vc = store.sweeps.clamp_mode.to_numpy()[b["rows"]] == "VC"
    assert np.isnan(b["resp_loc_scale"][vc]).all() and np.isfinite(b["resp_loc_scale"][~vc]).all()


def test_forward_adds_the_spike_emd_loss(pilot_batch):
    from patchfm.model.chronos2 import forward, load_model, to_device
    store, w, rows, batch = pilot_batch
    try:
        model, _ = load_model(SMALL, "fixed", device=DEVICE)
    except OSError as e:
        pytest.skip(f"{SMALL} unavailable: {e}")
    model.eval()
    b = to_device(batch, DEVICE)
    se = SpikeEMD(weight=0.5, width_mV=5.0, dt_ms=1e3 / store.rate_hz)
    with torch.no_grad():
        plain, q, _ = forward(model, b, "linear")
        off, _, _ = forward(model, b, "linear", SpikeEMD(weight=0.0))
        parts = {}
        both, q2, _ = forward(model, b, "linear", se, parts)
    assert off.item() == plain.item()
    torch.testing.assert_close(q, q2)
    assert parts["quantile"].item() == pytest.approx(plain.item())
    assert both.item() == pytest.approx(plain.item() + 0.5 * parts["emd"].item(), rel=1e-5)
    # the same terms by hand, from the median in mV
    med = q[:, int(np.argmin(np.abs(model.chronos_config.quantiles - np.float32(0.5))))].float().cpu()
    ls = torch.tensor(batch["resp_loc_scale"])
    v0 = torch.tensor(w[:, C - 1, RESP])
    e, c = se.terms(med * ls[:, 1:] + ls[:, :1], torch.tensor(w[:, C:, RESP]), v0)
    assert parts["emd"].item() == pytest.approx(e.mean().item(), rel=1e-3, abs=1e-3)
    assert parts["count"].item() == pytest.approx(c.mean().item(), rel=1e-3, abs=1e-4)
    assert parts["count"].item() > 0            # the zero-shot median of a spiking horizon misses spikes
    with pytest.raises(ValueError, match="resp_loc_scale"):
        forward(model, {k: v for k, v in b.items() if k != "resp_loc_scale"}, "linear", se)
    # gradient reaches the backbone through the median
    model.train()
    loss, _, _ = forward(model, b, "linear", SpikeEMD(weight=1.0, dt_ms=se.dt_ms))
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
