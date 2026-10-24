"""Post-hoc spread calibration, on real pilot traces with forecasts whose bands are known to be off."""

import numpy as np
import pytest
from scipy.stats import norm

from patchfm.data.shards import ShardStore
from patchfm.model.calibration import apply_spread_scales, fit_spread_scales, load_calibration, save_calibration
from patchfm.model.windows import RESP

LEVELS = np.array([0.01, 0.05] + [round(0.1 + 0.05 * i, 2) for i in range(17)] + [0.95, 0.99], np.float32)
I50, I10, I90 = (int(np.argmin(abs(LEVELS - x))) for x in (0.5, 0.1, 0.9))


@pytest.fixture(scope="module")
def traces(pilot_shards):
    store = ShardStore(pilot_shards)
    w, _ = store.sample_windows(np.random.default_rng(0), 64, 2048, clamp_modes=["CC"])
    return w[..., RESP]


def forecasts(traces, sigma, width, seed=0):
    """Median = trace + N(0, sigma) noise, so each trace point lies below median + sigma * z_tau with
    probability tau; the forecast bands are `width` times those."""
    med = traces + np.random.default_rng(seed).normal(0, sigma, traces.shape)
    return (med[:, None] + width * sigma * norm.ppf(LEVELS)[None, :, None]).astype(np.float32)


def coverage(q, target):
    return float(((target >= q[:, I10]) & (target <= q[:, I90])).mean())


def test_scales_undo_narrow_bands(traces):
    q = forecasts(traces, 2.0, 0.5)
    assert coverage(q, traces) < 0.5
    s = fit_spread_scales(q, traces, LEVELS)
    assert s[I50] == 1.0
    np.testing.assert_allclose(np.delete(s, I50), 2.0, rtol=0.1)
    assert coverage(apply_spread_scales(q, LEVELS, s), traces) == pytest.approx(0.8, abs=0.01)
    fresh = forecasts(traces, 2.0, 0.5, seed=1)                     # new noise: the fit carries over
    assert coverage(apply_spread_scales(fresh, LEVELS, s), traces) == pytest.approx(0.8, abs=0.01)


def test_calibrated_bands_are_left_alone(traces):
    s = fit_spread_scales(forecasts(traces, 2.0, 1.0), traces, LEVELS)
    np.testing.assert_allclose(np.delete(s, I50), 1.0, rtol=0.1)


def test_apply_keeps_the_median_and_the_order(traces):
    q = forecasts(traces[:4], 2.0, 1.0)
    s = np.ones(len(LEVELS))
    s[I10] = 3.0                                                    # q10 would cross below q05 and q01
    out = apply_spread_scales(q, LEVELS, s)
    np.testing.assert_array_equal(out[:, I50], q[:, I50])
    assert (np.diff(out, axis=1) >= 0).all()


def test_save_and_load(tmp_path):
    s = np.linspace(1.5, 1.2, len(LEVELS))
    assert load_calibration(tmp_path, LEVELS) is None
    save_calibration(tmp_path, LEVELS, s, {"fitted_on": {"windows": 3}})
    np.testing.assert_allclose(load_calibration(tmp_path, LEVELS), s, rtol=1e-6)
    with pytest.raises(ValueError, match="fitted for quantiles"):
        load_calibration(tmp_path, LEVELS[::2])
