"""Port of ``tests/testthat/test-auxiliary.R``.

Covers ``spec_volume_model`` partial-fixed-params construction and the
``clean_pars_list`` validation pass.
"""

import warnings

import numpy as np
import pytest

from intraday_cmem import (
    clean_pars_list,
    spec_volume_model,
)
from intraday_cmem.kalman import specify_uniss, uniss_kalman
from intraday_cmem.data import load_volume_aapl


def test_spec_volume_model_partial_fixed_pars():
    """R: 'specify_uniss works with partial fixed params'."""
    n_bin = 26
    fixed_pars = {
        "a_mu": 1,
        "var_eta": 4,
        "x0": np.zeros((2, 1)),
        "phi": np.full((n_bin,), 2.0),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = spec_volume_model(fixed_pars=fixed_pars)

    # par values
    assert np.isnan(model["par"]["a_eta"])
    assert float(model["par"]["a_mu"]) == 1.0
    assert float(model["par"]["var_eta"]) == 4.0
    assert np.isnan(model["par"]["var_mu"])
    assert np.isnan(model["par"]["r"])
    np.testing.assert_array_equal(model["par"]["phi"], np.full(n_bin, 2.0))
    np.testing.assert_array_equal(model["par"]["x0"], np.zeros(2))
    assert np.all(np.isnan(np.asarray(model["par"]["V0"], dtype=float)))

    # converged flags
    assert model["converged"]["a_eta"] is False
    assert model["converged"]["a_mu"] is True
    assert model["converged"]["var_eta"] is True
    assert model["converged"]["var_mu"] is False
    assert model["converged"]["r"] is False
    assert model["converged"]["phi"] is True
    assert model["converged"]["x0"] is True
    assert model["converged"]["V0"] is False

    assert model["init"] == {}


def test_clean_pars_list_drops_invalid_and_keeps_valid():
    """R: 'cleanParsList works' — drops a_mu (NA) and V0 (non-PSD)."""
    fixed_pars = {
        "a_mu": float("nan"),                        # NaN -> dropped
        "var_eta": 4,                                # kept
        "x0": np.zeros((2, 1)),                      # kept (length 2)
        "V0": np.array([[1.0, 2.0], [3.0, 4.0]]),    # non-symmetric -> dropped
    }
    cleaned = clean_pars_list(fixed_pars)["input_list"]

    assert "a_mu" not in cleaned
    assert "V0" not in cleaned
    assert float(cleaned["var_eta"][0]) == 4.0
    np.testing.assert_array_equal(cleaned["x0"], np.zeros(2))


def test_uniss_kalman_filter_runs_on_aapl():
    """Smoke test: filter step runs without error on a small AAPL slice."""
    aapl = load_volume_aapl(as_array=True)[:, :10]  # (26, 10)
    fixed_pars = {
        "a_eta": 1.0, "a_mu": 0.0,
        "var_eta": 1e-3, "var_mu": 1e-3,
        "r": 1e-3,
        "phi": np.zeros(26),
        "x0": np.array([float(np.log(aapl).mean()), 0.0]),
        "V0": np.array([[1e-3, 0.0], [0.0, 1e-5]]),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = spec_volume_model(fixed_pars=fixed_pars)
    uniss_obj = specify_uniss(np.log(aapl), model)
    res = uniss_kalman(uniss_obj, type="filter")
    # shapes
    n_total = 26 * 10
    assert res["xtt1"].shape == (2, n_total)
    assert res["Vtt1"].shape == (2, 2, n_total)
    assert res["xtt"].shape == (2, n_total)
    assert res["Vtt"].shape == (2, 2, n_total)
    assert res["Kt"].shape == (2, n_total)
    # all finite (no NaN sneaking through)
    assert np.all(np.isfinite(res["xtt1"]))
    assert np.all(np.isfinite(res["xtt"]))
    assert np.all(np.isfinite(res["Vtt1"]))
    assert np.all(np.isfinite(res["Vtt"]))


def test_uniss_kalman_smoother_then_em_update():
    """Smoke test: smoother + em_update update parameters consistently."""
    aapl = load_volume_aapl(as_array=True)[:, :10]
    fixed_pars = {
        "phi": np.zeros(26),
        "x0": np.array([float(np.log(aapl).mean()), 0.0]),
        "V0": np.array([[1e-3, 0.0], [0.0, 1e-5]]),
    }
    init_pars = {
        "a_eta": 0.9, "a_mu": 0.1,
        "var_eta": 1e-3, "var_mu": 1e-3,
        "r": 1e-3,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = spec_volume_model(fixed_pars=fixed_pars, init_pars=init_pars)
    uniss_obj = specify_uniss(np.log(aapl), model)
    res = uniss_kalman(uniss_obj, type="em_update")
    assert "new_par" in res
    assert "xtT" in res
    new_par = res["new_par"]
    # the unfitted ones must be finite real numbers after one EM step
    for k in ("a_eta", "a_mu", "var_eta", "var_mu", "r"):
        v = float(np.asarray(new_par[k]).ravel()[0])
        assert np.isfinite(v)
    # the fitted ones must remain unchanged
    np.testing.assert_array_equal(np.asarray(new_par["phi"]), np.zeros(26))
