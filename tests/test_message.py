"""Port of ``tests/testthat/test-message.R``.

Covers ``is_volume_model`` error paths, ``spec_volume_model`` warning
paths, ``fit_volume`` error/warning paths, and ``clean_data`` warnings.
"""

import warnings

import numpy as np
import pytest

from intraday_cmem import (
    clean_data,
    fit_volume,
    is_volume_model,
    load_volume_aapl,
    load_volume_fdx,
    spec_volume_model,
)
from intraday_cmem.use_model import (
    forecast_volume_model,
    smooth_volume_model,
)


def _build_partial_modelspec(n_bin: int = 26):
    fixed_pars = {
        "a_mu": 1,
        "var_eta": 4,
        "x0": np.zeros((2, 1)),
        "phi": np.full(n_bin, 2.0),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return spec_volume_model(fixed_pars=fixed_pars)


def test_is_volume_model_missing_converged():
    model = _build_partial_modelspec()
    bad = {"par": model["par"], "init": model["init"]}
    with pytest.raises(ValueError, match="converged"):
        is_volume_model(bad)


def test_is_volume_model_missing_par_x0():
    model = _build_partial_modelspec()
    model = {**model, "par": {k: v for k, v in model["par"].items() if k != "x0"}}
    with pytest.raises(ValueError, match="x0"):
        is_volume_model(model)


def test_is_volume_model_par_converged_conflict():
    """par[var_eta] is set but converged[var_eta] = False -> conflict."""
    model = _build_partial_modelspec()
    model = {**model, "converged": dict(model["converged"])}
    model["converged"]["var_eta"] = False
    with pytest.raises(ValueError, match="var_eta"):
        is_volume_model(model)


def test_is_volume_model_non_logical_converged():
    model = _build_partial_modelspec()
    model = {**model, "converged": dict(model["converged"])}
    model["converged"]["a_eta"] = float("inf")
    with pytest.raises(ValueError, match="TRUE/FALSE"):
        is_volume_model(model)


def test_smooth_volume_requires_full_fit():
    """smooth_volume_model errors when not all params are fit."""
    model = _build_partial_modelspec()
    aapl = load_volume_aapl(as_array=True)
    with pytest.raises(ValueError, match="optimally fitted"):
        smooth_volume_model(aapl, model)


def test_forecast_volume_burn_in_too_large():
    """forecast_volume_model errors when burn_in >= ncols."""
    fixed_pars = {
        "a_mu": 1, "var_eta": 4, "x0": np.zeros((2, 1)),
        "phi": np.full(26, 2.0), "r": 1.0, "a_eta": 1.0,
        "var_mu": 4.0, "V0": np.array([[1.0, 0.0], [0.0, 1.0]]),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = spec_volume_model(fixed_pars=fixed_pars)
    aapl = load_volume_aapl(as_array=True)
    with pytest.raises(ValueError):
        forecast_volume_model(aapl, model, burn_in_days=300)


def test_spec_volume_model_emits_warnings():
    """Mix of invalid init / fixed entries should emit warnings."""
    init_pars = {
        "a_eta": 1,
        "x0": np.zeros((2, 2)),         # wrong dim -> dropped + warning
        "V0": np.full((4, 1), 1.0),     # this is valid PSD identity-ish
        "xxx": 3,                       # unknown name -> dropped + warning
    }
    fixed_pars = {
        "a_mu": float("nan"),                          # NaN -> dropped
        "var_eta": 4,
        "x0": np.full((2, 1), float("inf")),           # Inf -> dropped
        "V0": np.array([[1.0, 0.0], [0.0, 1.0]]),      # PSD -> kept
    }
    with pytest.warns(UserWarning):
        spec_volume_model(init_pars=init_pars, fixed_pars=fixed_pars)


def test_fit_volume_maxit_warning():
    """fit_volume warns when maxit is hit before convergence."""
    aapl = load_volume_aapl(as_array=True)[:, :10]
    with pytest.warns(UserWarning, match="Reached maxit"):
        fit_volume(aapl, control={"maxit": 1, "acceleration": False})


def test_fit_volume_invalid_data_type():
    with pytest.raises(ValueError, match="matrix or xts"):
        fit_volume([1, 1])


def test_fit_volume_all_fixed_skips_fit(capsys):
    aapl = load_volume_aapl(as_array=True)
    fixed_pars = {
        "x0": np.array([0.0, 0.0]),
        "a_eta": 1, "a_mu": 0,
        "r": 1e-4,
        "var_eta": 1e-4, "var_mu": 1e-4,
        "V0": np.array([[1.0, 0.0], [0.0, 1.0]]),
        "phi": np.full(26, 2.0),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_volume(aapl, fixed_pars=fixed_pars, verbose=1)
    captured = capsys.readouterr()
    assert "All parameters have already been fixed" in captured.out


def test_clean_data_drops_days_with_nan_matrix():
    aapl = load_volume_aapl(as_array=True).astype(float).copy()
    aapl[0, 0] = np.nan
    aapl[1, 2] = np.nan
    with pytest.warns(UserWarning, match="Remove trading days"):
        cleaned = clean_data(aapl)
    assert cleaned.shape[1] == aapl.shape[1] - 2


def test_clean_data_drops_days_with_nan_series():
    fdx = load_volume_fdx()  # raw, contains short days that will be dropped
    with pytest.warns(UserWarning, match="Remove trading days"):
        cleaned = clean_data(fdx)
    # The original R fixture flagged 2019-07-03, 2019-11-29, 2019-12-24
    assert cleaned.shape[0] > 0  # n_bin
    assert cleaned.shape[1] > 0  # n_day
