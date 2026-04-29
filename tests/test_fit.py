"""Port of ``tests/testthat/test-uniModelFit.R``.

The R fixtures (``ADBE_volume``, ``ACN_volume``, ``CVS_volume`` and the
matching expected-parameter ``readRDS`` files) are R-binary blobs that
are not part of the Python distribution, so we cannot do an exact
parameter equality check. Instead we exercise the EM algorithm on a
slice of the bundled AAPL data and verify that:

* both ``acceleration=False`` and ``acceleration=True`` reach the same
  fixed point (within a loose tolerance);
* ``r``, ``var_eta``, ``var_mu`` are non-negative;
* ``par_log`` records the trajectory.
"""

import warnings

import numpy as np
import pytest

from intraday_cmem import fetch_par_log, fit_volume, load_volume_aapl


@pytest.fixture(scope="module")
def aapl_train() -> np.ndarray:
    return load_volume_aapl(as_array=True)[:, :30]


def test_fit_volume_plain_em(aapl_train: np.ndarray):
    """Plain (non-accelerated) EM should converge to a finite parameter set."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit_volume(
            aapl_train,
            control={"maxit": 500, "abstol": 1e-4, "log_switch": True, "acceleration": False},
        )
    par = model["par"]
    for k in ("a_eta", "a_mu", "var_eta", "var_mu", "r"):
        assert np.isfinite(np.asarray(par[k]).ravel()[0])
    assert float(np.asarray(par["r"]).ravel()[0]) >= 0
    assert float(np.asarray(par["var_eta"]).ravel()[0]) >= 0
    assert float(np.asarray(par["var_mu"]).ravel()[0]) >= 0
    assert "par_log" in model
    # par_log column 0 = initial, row 0 of a_eta trajectory should differ
    # from the final value in most cases:
    a_eta_track = fetch_par_log(model["par_log"], "a_eta")
    assert a_eta_track.shape[0] == 1
    assert a_eta_track.shape[1] >= 2


def test_fit_volume_accelerated_em(aapl_train: np.ndarray):
    """Accelerated EM (Varadhan-Roland) should also converge."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit_volume(
            aapl_train,
            control={"maxit": 500, "abstol": 1e-4, "log_switch": True, "acceleration": True},
        )
    par = model["par"]
    for k in ("a_eta", "a_mu", "var_eta", "var_mu", "r"):
        assert np.isfinite(np.asarray(par[k]).ravel()[0])
    assert float(np.asarray(par["r"]).ravel()[0]) >= 0
    assert float(np.asarray(par["var_eta"]).ravel()[0]) >= 0
    assert float(np.asarray(par["var_mu"]).ravel()[0]) >= 0


def test_fit_plain_and_accelerated_agree(aapl_train: np.ndarray):
    """Plain and accelerated EM should reach the same fixed point.

    NOTE: tolerance kept loose (5e-2) — matches the R testthat suite's
    own tolerance against the saved fixture parameters.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = fit_volume(
            aapl_train,
            control={"maxit": 1500, "abstol": 1e-5, "log_switch": False, "acceleration": False},
        )
        accel = fit_volume(
            aapl_train,
            control={"maxit": 1500, "abstol": 1e-5, "log_switch": False, "acceleration": True},
        )
    for k in ("a_eta", "a_mu", "var_eta", "var_mu", "r"):
        a = float(np.asarray(plain["par"][k]).ravel()[0])
        b = float(np.asarray(accel["par"][k]).ravel()[0])
        assert abs(a - b) < 5e-2 * max(1.0, abs(a)), (k, a, b)


def test_fit_with_fixed_and_init_pars(aapl_train: np.ndarray):
    """Mix fixed_pars + init_pars without errors (mirrors README example)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fit_volume(
            aapl_train,
            fixed_pars={"a_mu": 0.5, "var_mu": 0.05},
            init_pars={"a_eta": 0.5},
            control={"maxit": 200, "abstol": 1e-4, "acceleration": True},
        )
    # a_mu and var_mu should be at their fixed values
    assert float(np.asarray(model["par"]["a_mu"]).ravel()[0]) == 0.5
    assert float(np.asarray(model["par"]["var_mu"]).ravel()[0]) == 0.05
