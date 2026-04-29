"""Port of ``tests/testthat/test-uniModelUse.R``.

Like ``test_fit.py``, the original R tests rely on R-binary fixtures
not bundled with this Python package, so we exercise the
analyse/forecast paths on a slice of the bundled AAPL data and verify
shapes, error metrics, and ``analysis``-vs-``forecast`` parity.
"""

import warnings

import numpy as np
import pytest

from intraday_cmem import (
    decompose_volume,
    fit_volume,
    forecast_volume,
    load_volume_aapl,
)


@pytest.fixture(scope="module")
def fitted_model_and_data():
    aapl = load_volume_aapl(as_array=True)
    train = aapl[:, :30]
    test = aapl[:, 30:50]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit_volume(
            train,
            control={"maxit": 500, "abstol": 1e-4, "log_switch": False, "acceleration": True},
        )
    return model, train, test


def test_decompose_analysis_shapes(fitted_model_and_data):
    model, train, _ = fitted_model_and_data
    res = decompose_volume("analysis", model, train)
    n_total = train.size
    assert res["original_signal"].shape == (n_total,)
    assert res["smooth_signal"].shape == (n_total,)
    assert "smooth_components" in res
    for k in ("daily", "dynamic", "seasonal", "residual"):
        assert res["smooth_components"][k].shape == (n_total,)
    for k in ("mae", "mape", "rmse"):
        assert np.isfinite(res["error"][k])
        assert res["error"][k] >= 0


def test_decompose_forecast_shapes(fitted_model_and_data):
    model, _, test = fitted_model_and_data
    res = decompose_volume("forecast", model, test)
    n_total = test.size
    assert res["original_signal"].shape == (n_total,)
    assert res["forecast_signal"].shape == (n_total,)
    for k in ("daily", "dynamic", "seasonal", "residual"):
        assert res["forecast_components"][k].shape == (n_total,)


def test_forecast_with_burn_in(fitted_model_and_data):
    model, train, test = fitted_model_and_data
    combined = np.column_stack([train, test])
    burn = 30
    res = forecast_volume(model, combined, burn_in_days=burn)
    expected = (combined.shape[1] - burn) * combined.shape[0]
    assert res["original_signal"].shape == (expected,)
    assert res["forecast_signal"].shape == (expected,)


def test_forecast_volume_alias_matches_decompose(fitted_model_and_data):
    """forecast_volume is a thin wrapper of decompose_volume('forecast')."""
    model, _, test = fitted_model_and_data
    a = forecast_volume(model, test)
    b = decompose_volume("forecast", model, test)
    np.testing.assert_array_equal(a["forecast_signal"], b["forecast_signal"])
    np.testing.assert_array_equal(a["original_signal"], b["original_signal"])


def test_forecast_burn_in_too_large_raises(fitted_model_and_data):
    model, _, test = fitted_model_and_data
    with pytest.raises(ValueError, match="burn_in_days"):
        forecast_volume(model, test, burn_in_days=test.shape[1] + 5)
