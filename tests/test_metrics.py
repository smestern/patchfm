"""Forecast metrics on real spiking sweeps from the pilot shards."""

import numpy as np
import pytest
from scipy.signal import find_peaks

from patchfm.data.shards import ShardStore
from patchfm.model.metrics import (coincidence_factor, crps, detect_spikes, dvdt_spikes, peak_shortfall,
                                   spike_excursions, spike_mask, van_rossum, window_metrics)
from patchfm.model.windows import RESP


@pytest.fixture(scope="module")
def spiking(pilot_shards):
    """(response mV, rate) of the pilot CC sweep with the most threshold crossings."""
    store = ShardStore(pilot_shards)
    s = store.sweeps
    cand = s.index[(s.clamp_mode == "CC") & (s.response_max > 0)]
    if not len(cand):
        pytest.skip("no spiking CC sweep in the pilot shards")
    best = max(cand, key=lambda i: detect_spikes(store.sweep(i)[:, RESP], store.rate_hz).size)
    return store.sweep(best)[:, RESP], store.rate_hz


def test_detect_spikes(spiking):
    v, rate = spiking
    on, off = spike_excursions(v, rate)
    assert on.size >= 3
    assert (v[on] >= -20).all() and (v[on - 1] < -20).all()
    assert np.diff(on).min() >= 1e-3 * rate
    assert all(v[a:b].max() >= -10 and b - a <= 5e-3 * rate for a, b in zip(on, off))
    np.testing.assert_array_equal(detect_spikes(v, rate), on)


def test_threshold_flicker_is_not_a_spike(pilot_shards):
    """Noise around -20 mV on 000008 plateaus crosses the threshold for single samples."""
    store = ShardStore(pilot_shards)
    s = store.sweeps
    n_flicker = 0
    for i in s.index[(s.clamp_mode == "CC") & (s.response_max > -20)]:
        v = store.sweep(i)[:, RESP]
        up = np.flatnonzero((v[:-1] < -20) & (v[1:] >= -20)) + 1
        low = [u for u in up if v[u:u + int(5e-3 * store.rate_hz)].max() < -10]
        n_flicker += len(low)
        assert not set(low) & set(detect_spikes(v, store.rate_hz).tolist())
    if n_flicker == 0:
        pytest.skip("no threshold flicker in the pilot shards")


def test_coincidence_factor(spiking):
    v, rate = spiking
    idx = detect_spikes(v, rate)
    n = v.size
    assert coincidence_factor(idx, idx, n, rate) == pytest.approx(1.0)
    assert coincidence_factor(idx, idx + int(1e-3 * rate), n, rate) == pytest.approx(1.0)   # within +/-2 ms
    assert coincidence_factor(idx, idx + int(5e-3 * rate), n, rate) < 1.0
    assert coincidence_factor(idx, idx[:0], n, rate) == 0.0
    assert np.isnan(coincidence_factor(idx[:0], idx[:0], n, rate))
    # 5 predicted spikes in 20 ms is 250 Hz, where the chance correction divides by zero: NaN, not an error
    n20 = int(20e-3 * rate)
    assert np.isnan(coincidence_factor(np.array([10]), np.linspace(0, n20 - 1, 5).astype(int), n20, rate))


def test_depolarization_block_is_not_a_spike(pilot_shards):
    """Some pilot 000008 sweeps sit above -20 mV for a whole large step (~600 ms): depolarization block, or a
    spike train on a plateau (test_dvdt_spikes_on_a_plateau). spike_excursions counts neither."""
    store = ShardStore(pilot_shards)
    s = store.sweeps
    rate = store.rate_hz
    n_block = 0
    for i in s.index[(s.clamp_mode == "CC") & (s.response_max > -20)]:
        v = store.sweep(i)[:, RESP]
        above = np.r_[False, v >= -20, False]
        starts, ends = np.flatnonzero(~above[:-1] & above[1:]), np.flatnonzero(above[:-1] & ~above[1:])
        idx = set(detect_spikes(v, rate).tolist())
        for a, b in zip(starts, ends):
            if b - a > 5e-3 * rate and b < v.size:
                n_block += 1
                assert a not in idx
    if n_block == 0:
        pytest.skip("no depolarization block in the pilot shards")


def test_spike_mask_covers_spikes(spiking):
    v, rate = spiking
    on, off = spike_excursions(v, rate)
    m = spike_mask(on, off, v.size, int(2e-3 * rate))
    for a, b in zip(on, off):
        assert m[max(0, a - 50):b + 50].all()


def test_crps_and_window_metrics(spiking):
    v, rate = spiking
    H = 8_192
    target = np.stack([v[:H], v[-H:]]).astype(np.float32)
    perfect = np.repeat(target[:, None], 3, axis=1)
    q = np.array([0.1, 0.5, 0.9], np.float32)
    np.testing.assert_allclose(crps(perfect, target, q), 0.0, atol=1e-6)
    flat = np.full_like(target[:, None], -65.0)
    np.testing.assert_allclose(crps(flat, target, np.array([0.5], np.float32)), np.abs(target + 65).mean(axis=1), rtol=1e-5)
    m = window_metrics(target, perfect, q, np.array(["CC", "CC"]), rate)
    assert (m.crps == 0).all() and (m.rmse_median == 0).all() and (m.coverage_80 == 1).all()
    assert (m.below_q10 == 0).all() and (m.above_q90 == 0).all()
    low = window_metrics(target, np.full_like(perfect, -200.0), q, np.array(["CC", "CC"]), rate)   # far too low
    assert (low.above_q90 == 1).all() and (low.below_q10 == 0).all() and (low.coverage_80 == 0).all()
    assert (m.n_spikes_true == m.n_spikes_pred).all()
    assert ((m.gamma == 1) | m.gamma.isna()).all()
    assert (m.vr == 0).all() and (m.vr_early == 0).all()
    assert (m.emd == 0).all() and (m.emd_early == 0).all()


def test_early_spike_metrics(spiking):
    """A horizon that starts just before a real spike, so the first 20 ms contain it."""
    v, rate = spiking
    on, off = spike_excursions(v, rate)
    start = on[0] - int(2e-3 * rate)
    if start < 0 or start + 8_192 > v.size:
        pytest.skip("first spike too close to the sweep edge")
    target = v[None, start:start + 8_192].astype(np.float32)
    q = np.array([0.1, 0.5, 0.9], np.float32)
    perfect = np.repeat(target[:, None], 3, axis=1)
    m = window_metrics(target, perfect, q, np.array(["CC"]), rate)
    assert m.gamma_early[0] == pytest.approx(1.0) and m.peak_err_early[0] == pytest.approx(0.0)
    assert m.vr_early[0] == 0 and m.vr[0] == 0 and m.vr_early_none[0] >= 1 and m.vr_none[0] >= m.vr_early_none[0]
    assert m.emd_early[0] == 0 and m.emd[0] == 0 and m.emd_early_none[0] > 0 and m.emd_none[0] > 0
    m = window_metrics(target, np.full_like(perfect, -65.0), q, np.array(["CC"]), rate)
    assert m.vr[0] == pytest.approx(m.vr_none[0]) and m.vr_early[0] == pytest.approx(m.vr_early_none[0])
    assert m.emd[0] == pytest.approx(m.emd_none[0]) and m.emd_early[0] == pytest.approx(m.emd_early_none[0])
    e_on, e_off = spike_excursions(target[0, :int(20e-3 * rate)], rate)
    peaks = [target[0, a:b].max() for a, b in zip(e_on, e_off)]
    assert m.gamma_early[0] == 0.0 and m.peak_err_early[0] == pytest.approx(np.mean(peaks) + 65.0, rel=1e-5)
    # a forecast 1 ms late still reaches the peak within the +/-2 ms pad; one that is 10 mV short does not
    pad = int(2e-3 * rate)
    assert peak_shortfall(target[0], np.roll(target[0], int(1e-3 * rate)), e_on, e_off, pad) == pytest.approx(0.0)
    assert peak_shortfall(target[0], target[0] - 10, e_on, e_off, pad) == pytest.approx(10.0)
    assert np.isnan(peak_shortfall(target[0], target[0], e_on[:0], e_off[:0], pad))
    late = np.roll(perfect, int(1e-3 * rate), axis=-1)               # every spike 1 ms late
    m = window_metrics(target, late, q, np.array(["CC"]), rate)
    assert m.emd[0] == pytest.approx(1.0, abs=0.05)


def test_dvdt_spikes_find_threshold_spikes(spiking):
    v, rate = spiking
    on, off = spike_excursions(v, rate)
    th, pk = dvdt_spikes(v, rate)
    for a, b in zip(on, off):
        assert np.abs(pk - (a + np.argmax(v[a:b]))).min() <= 1e-3 * rate
    assert (th < pk).all() and (pk - th <= 5e-3 * rate).all() and (v[pk] - v[th] >= 10).all()


def test_dvdt_spikes_on_a_plateau(pilot_shards):
    """Pilot 000008 sweeps at high currents fire whole trains without falling back below -20 mV in between, which
    spike_excursions can't see: every sharp peak above 0 mV in such a stretch is a dvdt spike."""
    store = ShardStore(pilot_shards)
    s = store.sweeps
    rate = store.rate_hz
    n_trains = 0
    for i in s.index[(s.clamp_mode == "CC") & (s.response_max > 0)]:
        v = store.sweep(i)[:, RESP].astype(np.float64)
        above = np.r_[False, v >= -20, False]
        starts, ends = np.flatnonzero(~above[:-1] & above[1:]), np.flatnonzero(above[:-1] & ~above[1:])
        pk = dvdt_spikes(v, rate)[1]
        for a, b in zip(starts, ends):
            sharp = a + find_peaks(v[a:b], prominence=20, width=(None, 4e-3 * rate))[0]   # ~2.8 ms in 000008
            sharp = sharp[v[sharp] > 0]
            if b - a < 100e-3 * rate or sharp.size < 5:
                continue
            n_trains += 1
            for x in sharp:
                assert np.abs(pk - x).min() <= 1e-3 * rate
    if n_trains == 0:
        pytest.skip("no spike train on a plateau in the pilot shards")


def test_dvdt_spikes_ignore_depolarization_block(pilot_shards):
    """Flat stretches above -20 mV (depolarization block after a few spikes) hold no dvdt spikes. Fast spikelets
    of 10-15 mV as the block sets in do count, as they would with ipfx (pilot sweep 76 at 110 ms)."""
    store = ShardStore(pilot_shards)
    s = store.sweeps
    rate = store.rate_hz
    w, step = int(50e-3 * rate), int(10e-3 * rate)
    n_flat = 0
    for i in s.index[(s.clamp_mode == "CC") & (s.response_max > -20)]:
        v = store.sweep(i)[:, RESP].astype(np.float64)
        pk = dvdt_spikes(v, rate)[1]
        for a in range(0, v.size - w, step):
            seg = v[a:a + w]
            if seg.min() > -20 and np.ptp(seg) < 10:
                n_flat += 1
                assert not ((pk >= a) & (pk < a + w)).any()
    if n_flat == 0:
        pytest.skip("no depolarization block in the pilot shards")


def test_charging_at_a_large_step_is_not_a_spike(pilot_shards):
    """At a large current step the membrane charges fast enough to cross 20 mV/ms and runs straight into the first
    spike; that charge peaked near -25 mV, at the next crossing, before peaks had to be followed by a fall."""
    store = ShardStore(pilot_shards)
    s = store.sweeps
    for i in s.index[s.clamp_mode == "CC"]:
        v = store.sweep(i)[:, RESP].astype(np.float64)
        th, pk = dvdt_spikes(v, store.rate_hz)
        nxt = np.minimum(pk + 1, v.size - 1)
        assert (v[nxt] <= v[pk]).all()      # every peak is a local maximum
        assert (v[pk] > -20).all()


def test_van_rossum(spiking):
    v, rate = spiking
    t = dvdt_spikes(v, rate)[1] / (rate * 1e-3)     # ms
    assert van_rossum(t, t) == 0.0
    assert van_rossum(t, t + 1.0) == pytest.approx(van_rossum(t + 1.0, t))
    assert van_rossum(t, t[:0]) >= t.size * (1 - 1e-9)    # kernels of nearby spikes overlap, so >= 1 per spike
    one = t[:1]
    assert van_rossum(one, one[:0]) == pytest.approx(1.0)
    assert van_rossum(one, one + 2.0, tau_ms=5.0) == pytest.approx(2 * (1 - np.exp(-2.0 / 5.0)))
    assert van_rossum(one, one + 1e3) == pytest.approx(2.0)      # a miss plus a false spike


def test_spike_rate_metrics(spiking):
    """A spike head's rate: the recorded train itself scores 0, no rate scores like forecasting no spikes."""
    v, rate = spiking
    H = 8_192
    target = np.stack([v[:H], v[-H:]]).astype(np.float32)
    q = np.array([0.1, 0.5, 0.9], np.float32)
    flat = np.full((2, 3, H), -65.0, np.float32)
    train = np.zeros((2, H), np.float32)
    for i in range(2):
        train[i, dvdt_spikes(target[i], rate)[1]] = 1.0
    m = window_metrics(target, flat, q, np.array(["CC", "CC"]), rate, rate=train)
    np.testing.assert_allclose(m.rate_vr, 0, atol=1e-9)
    np.testing.assert_allclose(m.rate_count, m.n_spikes_dvdt)
    np.testing.assert_allclose(m.rate_kemd, 0, atol=1e-9)
    m = window_metrics(target, flat, q, np.array(["CC", "CC"]), rate, rate=np.zeros_like(train))
    np.testing.assert_allclose(m.rate_vr, m.vr_none, rtol=1e-6)
    np.testing.assert_allclose(m.rate_vr_early, m.vr_early_none, rtol=1e-6)
    np.testing.assert_allclose(m.rate_kemd, m.kemd_none, rtol=1e-9)
    np.testing.assert_allclose(m.rate_kemd_early, m.kemd_early_none, rtol=1e-9)
    # the flat median has no spikes: its count-keeping distance is the no-spike one too
    np.testing.assert_allclose(m.kemd, m.kemd_none, rtol=1e-9)
