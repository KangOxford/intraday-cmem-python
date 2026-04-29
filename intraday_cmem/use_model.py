"""``decompose_volume`` and ``forecast_volume`` — port of ``R/use_model.R``.

* ``decompose_volume(purpose="analysis", ...)`` runs the Kalman smoother
  to extract daily/seasonal/intraday-dynamic components conditioned on
  past **and** future observations.
* ``decompose_volume(purpose="forecast", ...)`` runs the Kalman filter
  one-bin-ahead to extract the predictive components conditioned on
  past observations only.
* ``forecast_volume(...)`` is a convenience wrapper of the latter.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, Optional, Union

import numpy as np
import pandas as pd

from .kalman import specify_uniss, uniss_kalman
from .tools import (
    ALL_PARS_NAME,
    calculate_mae,
    calculate_mape,
    calculate_rmse,
    clean_data,
    is_volume_model,
)


def _all_converged(volume_model: Dict[str, Any]) -> bool:
    return all(volume_model["converged"].get(k, False) for k in ALL_PARS_NAME)


def smooth_volume_model(
    data: Union[np.ndarray, pd.DataFrame, pd.Series],
    volume_model: Dict[str, Any],
) -> Dict[str, Any]:
    """Internal: Kalman-smoother decomposition. Mirrors R
    ``smooth_volume_model``."""
    if not isinstance(data, (np.ndarray, pd.DataFrame, pd.Series)):
        raise ValueError("data must be matrix or xts.")
    data_mat = clean_data(data)
    is_volume_model(volume_model, data_mat.shape[0])

    if not _all_converged(volume_model):
        not_fitted = [k for k in ALL_PARS_NAME if not volume_model["converged"].get(k, False)]
        raise ValueError(
            "All parameters must be optimally fitted. Parameters "
            + ", ".join(not_fitted)
            + " are not optimally fitted."
        )

    uniss_obj = specify_uniss(np.log(data_mat), volume_model)
    Kf = uniss_kalman(uniss_obj, "smoother")

    # Components — exp() converts log-state back to multiplicative scale
    daily = np.exp(Kf["xtT"][0, :])
    dynamic = np.exp(Kf["xtT"][1, :])
    seasonal = np.exp(np.tile(np.asarray(uniss_obj["par"]["phi"], dtype=float), uniss_obj["n_day"]))

    smooth_signal = daily * dynamic * seasonal
    # column-major flatten to match R's `as.vector(matrix)`
    original_signal = data_mat.ravel(order="F")

    smooth_components = {
        "daily": daily,
        "dynamic": dynamic,
        "seasonal": seasonal,
        "residual": original_signal / smooth_signal,
    }

    error = {
        "mae": calculate_mae(original_signal, smooth_signal),
        "mape": calculate_mape(original_signal, smooth_signal),
        "rmse": calculate_rmse(original_signal, smooth_signal),
    }

    return {
        "original_signal": original_signal,
        "smooth_signal": smooth_signal,
        "smooth_components": smooth_components,
        "error": error,
        "_type": ["analysis", "smooth"],  # parity with R attr(res, "type")
    }


def forecast_volume_model(
    data: Union[np.ndarray, pd.DataFrame, pd.Series],
    volume_model: Dict[str, Any],
    burn_in_days: int = 0,
) -> Dict[str, Any]:
    """Internal: Kalman one-bin-ahead forecast. Mirrors R
    ``forecast_volume_model``."""
    if not isinstance(data, (np.ndarray, pd.DataFrame, pd.Series)):
        raise ValueError("data must be matrix or xts.")
    data_mat = clean_data(data)
    is_volume_model(volume_model, data_mat.shape[0])

    if not _all_converged(volume_model):
        not_fitted = [k for k in ALL_PARS_NAME if not volume_model["converged"].get(k, False)]
        raise ValueError(
            "All parameters must be fitted.\n Parameter "
            + ", ".join(not_fitted)
            + " is not fitted."
        )

    if burn_in_days >= data_mat.shape[1]:
        raise ValueError(
            "burn_in_days must be smaller than the number of trading days in data."
        )

    uniss_obj = specify_uniss(np.log(data_mat), volume_model)
    Kf = uniss_kalman(uniss_obj, "filter")

    # one-bin-ahead predictions are in xtt1 (the "x_{t|t-1}" estimate)
    daily = np.exp(Kf["xtt1"][0, :])
    dynamic = np.exp(Kf["xtt1"][1, :])
    seasonal = np.exp(np.tile(np.asarray(uniss_obj["par"]["phi"], dtype=float), uniss_obj["n_day"]))

    n_bin, n_day = data_mat.shape
    n_keep = n_bin * (n_day - burn_in_days)

    daily_out = daily[-n_keep:]
    dynamic_out = dynamic[-n_keep:]
    seasonal_out = seasonal[-n_keep:]
    forecast_signal = daily_out * dynamic_out * seasonal_out

    original_signal = data_mat.ravel(order="F")[-n_keep:]
    components_out = {
        "daily": daily_out,
        "dynamic": dynamic_out,
        "seasonal": seasonal_out,
        "residual": original_signal / forecast_signal,
    }

    error = {
        "mae": calculate_mae(original_signal, forecast_signal),
        "mape": calculate_mape(original_signal, forecast_signal),
        "rmse": calculate_rmse(original_signal, forecast_signal),
    }

    return {
        "original_signal": original_signal,
        "forecast_signal": forecast_signal,
        "forecast_components": components_out,
        "error": error,
        "_type": ["forecast"],
    }


def decompose_volume(
    purpose: str,
    model: Dict[str, Any],
    data: Union[np.ndarray, pd.DataFrame, pd.Series],
    burn_in_days: int = 0,
) -> Dict[str, Any]:
    """Decompose intraday volume into daily, seasonal, and dynamic components.

    Args:
        purpose: ``"analysis"`` (Kalman smoothing — uses past + future
            observations) or ``"forecast"`` (Kalman filtering —
            one-bin-ahead, past observations only).
        model: A fitted ``volume_model`` dict from
            :func:`fit_volume`.
        data: Intraday volume data (same input formats as
            :func:`fit_volume`).
        burn_in_days: For ``purpose="forecast"``, the number of leading
            days used purely to warm up the filter. These days are
            dropped from the output.

    Returns:
        A dict with keys ``original_signal``, ``smooth_signal`` /
        ``forecast_signal``, ``smooth_components`` /
        ``forecast_components``, ``error``.
    """
    purpose_l = purpose.lower()
    if purpose_l == "analysis":
        return smooth_volume_model(data, model)
    if purpose_l == "forecast":
        return forecast_volume_model(data, model, burn_in_days)

    warnings.warn("Wrong purpose for decompose_volume function.\n")
    return {}


def forecast_volume(
    model: Dict[str, Any],
    data: Union[np.ndarray, pd.DataFrame, pd.Series],
    burn_in_days: int = 0,
) -> Dict[str, Any]:
    """One-bin-ahead Kalman forecast — wrapper of
    :func:`decompose_volume` with ``purpose="forecast"``."""
    return decompose_volume("forecast", model, data, burn_in_days)
