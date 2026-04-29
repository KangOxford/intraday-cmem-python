"""Auxiliary tools — port of ``R/auxiliary_tools.R``.

This module mirrors the R reference one-for-one: it exposes
``spec_volume_model``, ``clean_data``, ``clean_pars_list``,
``check_pars_list``, ``is_volume_model`` plus the small numeric helpers
``calculate_mae`` / ``calculate_mape`` / ``calculate_rmse`` and
``fetch_par_log``.

The "volume_model" object is implemented as a plain Python ``dict`` with
the same top-level keys as the original R S3 object: ``par``,
``init``, ``converged``, and (after a fit) ``par_log``.
"""

from __future__ import annotations

import warnings
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd

# Canonical parameter names, in the canonical order used by the R code
ALL_PARS_NAME: List[str] = [
    "a_eta", "a_mu", "var_eta", "var_mu", "r", "phi", "x0", "V0",
]

# Expected length of each parameter for input validation. ``V0`` accepts
# the full 2x2 matrix on input (length 4); after validation it is stored
# as the 3 unique entries (V[0,0], V[0,1]=V[1,0], V[1,1]).
_EXPECTED_PARS_LEN: Dict[str, int] = {
    "a_eta": 1, "a_mu": 1, "var_eta": 1, "var_mu": 1, "r": 1,
    "x0": 2, "V0": 4,
}


# ---------------------------------------------------------------------------
# small numeric helpers (port of R `calculate_*` and `fetch_par_log`)
# ---------------------------------------------------------------------------

def calculate_mape(referenced: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute percent error (MAPE)."""
    referenced = np.asarray(referenced).ravel().astype(float)
    predicted = np.asarray(predicted).ravel().astype(float)
    return float(np.mean(np.abs(predicted - referenced) / referenced))


def calculate_mae(referenced: np.ndarray, predicted: np.ndarray) -> float:
    """Mean absolute error (MAE)."""
    referenced = np.asarray(referenced).ravel().astype(float)
    predicted = np.asarray(predicted).ravel().astype(float)
    return float(np.mean(np.abs(predicted - referenced)))


def calculate_rmse(referenced: np.ndarray, predicted: np.ndarray) -> float:
    """Root mean squared error (RMSE)."""
    referenced = np.asarray(referenced).ravel().astype(float)
    predicted = np.asarray(predicted).ravel().astype(float)
    return float(np.sqrt(np.mean((predicted - referenced) ** 2)))


def fetch_par_log(par_log: Sequence[Dict[str, Any]], index: str) -> np.ndarray:
    """Extract a single parameter trajectory from the EM ``par_log``.

    Mirrors R's ``fetch_par_log``: returns a 2-D array of shape
    ``(len(par[index]), len(par_log))`` — i.e. each column is the value
    of that parameter at one EM iteration.
    """
    cols: List[np.ndarray] = []
    for snapshot in par_log:
        v = np.atleast_1d(np.asarray(snapshot[index], dtype=float)).ravel()
        cols.append(v)
    if not cols:
        return np.empty((0, 0))
    return np.column_stack(cols)


# ---------------------------------------------------------------------------
# clean_pars_list — input validation for fixed_pars / init_pars
# ---------------------------------------------------------------------------

def _flatten_numeric(x: Any) -> Optional[np.ndarray]:
    """Coerce ``x`` to a flat 1-D float ndarray, or return ``None`` if not
    fully numeric / contains NaN / inf.
    """
    try:
        arr = np.asarray(x, dtype=float).ravel()
    except (TypeError, ValueError):
        return None
    if arr.size == 0:
        return None
    if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
        return None
    return arr


def clean_pars_list(input_list: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Validate & sanitise a fixed/init params dict.

    Returns ``{"input_list": <cleaned dict>, "msg": [list of warning strings]}``.
    Mirrors the behaviour of R's ``clean_pars_list``:
      * unknown names are dropped (warning)
      * non-numeric / NaN / inf values are dropped (warning)
      * length / shape mismatches are dropped (warning)
      * ``V0`` must be 2x2 symmetric PSD — flattened to 3 unique entries
      * ``r`` must be non-negative
    """
    if input_list is None:
        return {"input_list": {}, "msg": []}
    cleaned: Dict[str, Any] = dict(input_list)  # shallow copy

    invalid_param: List[str] = []
    incorrect_param: List[str] = []
    msg: List[str] = []

    for name in list(cleaned.keys()):
        if name not in ALL_PARS_NAME:
            cleaned.pop(name, None)
            invalid_param.append(name)
            continue

        flat = _flatten_numeric(cleaned[name])
        if flat is None:
            cleaned.pop(name, None)
            incorrect_param.append(name)
            continue
        cleaned[name] = flat

        if name == "phi":
            # phi length is data-dependent; not validated here
            continue

        expected_len = _EXPECTED_PARS_LEN[name]
        if flat.size != expected_len:
            cleaned.pop(name, None)
            incorrect_param.append(name)
            continue

        if name == "V0":
            # R: build 2x2 column-major from length-4 vector. NumPy default
            # reshape is row-major; emulate column-major to match R's
            # ``matrix(input_list[["V0"]], 2)``.
            V_matrix = np.asarray(flat, dtype=float).reshape(2, 2, order="F")
            eigvals = np.linalg.eigvalsh((V_matrix + V_matrix.T) / 2)
            symmetric = np.allclose(V_matrix, V_matrix.T)
            psd = symmetric and bool(eigvals[0] >= 0) and bool(eigvals[1] >= 0)
            if not psd:
                cleaned.pop(name, None)
                incorrect_param.append(name)
            else:
                # store as length-3 [V[0,0], V[1,0], V[1,1]] (same as R idx 1,2,4)
                cleaned["V0"] = np.array(
                    [V_matrix[0, 0], V_matrix[1, 0], V_matrix[1, 1]],
                    dtype=float,
                )

        elif name == "r":
            if float(flat[0]) < 0:
                cleaned.pop("r", None)
                incorrect_param.append("r")

    if invalid_param:
        msg.append(
            f"Elements {', '.join(invalid_param)} are not allowed in parameter list."
        )
    if incorrect_param:
        # de-dup but preserve order (dict trick)
        deduped = list(dict.fromkeys(incorrect_param))
        msg.append(
            f"Elements {', '.join(deduped)} are invalid (check number/dimension/PSD)."
        )

    return {"input_list": cleaned, "msg": msg}


# ---------------------------------------------------------------------------
# spec_volume_model — build the user-facing volume_model dict
# ---------------------------------------------------------------------------

def spec_volume_model(
    fixed_pars: Optional[Dict[str, Any]] = None,
    init_pars: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Construct a ``volume_model`` dict, mirroring R's ``spec_volume_model``.

    Args:
        fixed_pars: dict of parameters whose values are pinned (will not
            be updated by the EM fit).
        init_pars: dict of starting values for unfixed parameters.

    Returns:
        A dict with keys ``par``, ``init``, ``converged`` (and a
        ``__class__`` marker ``"volume_model"`` for parity with the R S3
        class — not used for dispatch but useful for round-tripping).
    """
    if init_pars is not None and not isinstance(init_pars, dict):
        raise ValueError("init_pars must be a dict (or None).")
    if fixed_pars is not None and not isinstance(fixed_pars, dict):
        raise ValueError("fixed_pars must be a dict (or None).")

    volume_model: Dict[str, Any] = {
        "par": {
            "a_eta": float("nan"),
            "a_mu": float("nan"),
            "var_eta": float("nan"),
            "var_mu": float("nan"),
            "r": float("nan"),
            "phi": float("nan"),
            "x0": np.array([np.nan, np.nan]),
            "V0": np.array([np.nan, np.nan, np.nan]),
        },
        "init": {},
        "__class__": "volume_model",
    }

    fixed_clean = clean_pars_list(fixed_pars)
    fixed_clean_pars: Dict[str, Any] = fixed_clean["input_list"]

    # init_pars cannot include keys already pinned in fixed_pars
    if init_pars is not None:
        unnecessary_init = [k for k in init_pars.keys() if k in fixed_clean_pars]
        init_pars = {k: v for k, v in init_pars.items() if k not in fixed_clean_pars}
    else:
        unnecessary_init = []
    init_clean = clean_pars_list(init_pars)
    init_clean_pars: Dict[str, Any] = init_clean["input_list"]

    msgs: List[str] = []
    if fixed_clean["msg"]:
        msgs.append("Warnings in fixed_pars:")
        for m in fixed_clean["msg"]:
            msgs.append(f"  {m}")
    if init_clean["msg"] or unnecessary_init:
        msgs.append("Warnings in init_pars:")
        for m in init_clean["msg"]:
            msgs.append(f"  {m}")
        if unnecessary_init:
            msgs.append(
                f"  Elements {', '.join(unnecessary_init)} have already been fixed."
            )
    if msgs:
        warnings.warn("\n".join(msgs))

    for name in ALL_PARS_NAME:
        if name in fixed_clean_pars:
            volume_model["par"][name] = fixed_clean_pars[name]
        elif name in init_clean_pars:
            volume_model["init"][name] = init_clean_pars[name]

    volume_model["converged"] = {}
    for name in ALL_PARS_NAME:
        v = volume_model["par"][name]
        v_arr = np.atleast_1d(np.asarray(v, dtype=float))
        volume_model["converged"][name] = not bool(np.any(np.isnan(v_arr)))

    return volume_model


# ---------------------------------------------------------------------------
# data validation — equivalent of clean_data / intraday_xts_to_matrix
# ---------------------------------------------------------------------------

def _series_to_matrix(s: pd.Series) -> np.ndarray:
    """Convert a time-indexed ``pandas.Series`` of intraday volume to an
    ``(n_bin, n_day)`` numpy matrix, dropping any day with missing or
    short bins. Equivalent to R's ``intraday_xts_to_matrix``.
    """
    if not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError(
            "Time-indexed pandas Series must use a DatetimeIndex; got "
            f"{type(s.index).__name__}."
        )

    s = s.sort_index()
    days = s.index.normalize()
    by_day = s.groupby(days)

    bin_counts = by_day.size()
    contains_na = by_day.apply(lambda x: bool(x.isna().any()))
    n_bin = int(bin_counts.max()) if len(bin_counts) else 0

    bad_days = bin_counts.index[
        contains_na.reindex(bin_counts.index, fill_value=False).values
        | (bin_counts.values != n_bin)
    ]
    good_days = [d for d in bin_counts.index if d not in set(bad_days)]

    if len(bad_days):
        bad_str = ", ".join(d.strftime("%Y-%m-%d") for d in sorted(bad_days))
        warnings.warn(
            f"For input xts:\n Remove trading days with missing bins: {bad_str}.\n"
        )

    if not good_days:
        raise ValueError("No fully-populated trading days remain after cleaning.")

    cols = []
    for d in good_days:
        chunk = s.loc[s.index.normalize() == d]
        cols.append(chunk.values[:n_bin])
    return np.column_stack(cols).astype(float)


def clean_data(data: Union[np.ndarray, pd.DataFrame, pd.Series]) -> np.ndarray:
    """Validate intraday volume data and return an ``(n_bin, n_day)`` matrix.

    Accepted inputs:
      * ``numpy.ndarray`` of shape ``(n_bin, n_day)``;
      * ``pandas.DataFrame`` of shape ``(n_bin, n_day)`` (columns = days);
      * time-indexed ``pandas.Series`` (long format).

    Days containing any NaN are dropped, with a warning.
    """
    if isinstance(data, pd.Series):
        return _series_to_matrix(data)

    if isinstance(data, pd.DataFrame):
        # Heuristic: if it looks like a long-format frame with date+time+volume
        # columns, melt it into the wide matrix. Otherwise treat as wide.
        cols = {c.lower(): c for c in data.columns}
        if {"date", "time", "volume"} <= set(cols):
            wide = data.pivot(
                index=cols["time"], columns=cols["date"], values=cols["volume"]
            )
            arr = wide.values.astype(float)
            data = wide  # keep the DataFrame for column-name reporting below
        else:
            arr = data.values.astype(float)
    elif isinstance(data, np.ndarray):
        arr = np.asarray(data, dtype=float)
        if arr.ndim != 2:
            raise ValueError("data must be a 2-D matrix (n_bin x n_day).")
    else:
        raise ValueError("data must be ndarray, DataFrame, or time-indexed Series.")

    # drop columns (days) containing any NaN
    day_has_nan = np.any(np.isnan(arr), axis=0)
    if np.any(day_has_nan):
        if isinstance(data, pd.DataFrame):
            bad = [str(c) for c in data.columns[day_has_nan]]
        else:
            bad = [str(i) for i in np.where(day_has_nan)[0]]
        warnings.warn(
            "For input matrix:\n Remove trading days with missing bins: "
            f"{', '.join(bad)}.\n"
        )
        arr = arr[:, ~day_has_nan]

    return arr


# ---------------------------------------------------------------------------
# check_pars_list / is_volume_model
# ---------------------------------------------------------------------------

_SCALAR_PAR_LIST: List[str] = ["a_eta", "a_mu", "var_eta", "var_mu", "r"]


def check_pars_list(volume_model: Dict[str, Any], n_bin: Optional[int] = None) -> List[str]:
    """Validate the parameter values inside a ``volume_model`` dict.

    Returns a list of human-readable error messages (empty on success).
    """
    converged_list = volume_model["converged"]
    par_list = volume_model["par"]
    init_list = volume_model.get("init", {})

    all_par_list = ["a_eta", "a_mu", "var_eta", "var_mu", "r", "x0", "V0"]
    len_expect: Dict[str, int] = {
        "a_eta": 1, "a_mu": 1, "var_eta": 1, "var_mu": 1, "r": 1,
        "x0": 2, "V0": 3,
    }
    if n_bin is not None:
        all_par_list.append("phi")
        len_expect["phi"] = int(n_bin)

    unfixed = [k for k in all_par_list if not converged_list.get(k, True)]
    fixed = [k for k in all_par_list if converged_list.get(k, False)]

    msgs: List[str] = []

    for name in fixed:
        v = np.atleast_1d(np.asarray(par_list[name], dtype=float))
        if np.any(np.isnan(v)) or np.any(np.isinf(v)):
            msgs.append(f"{name} must be numeric, have no NAs, and no Infs.\n")
        if name in _SCALAR_PAR_LIST and len_expect[name] != v.size:
            msgs.append(f"Length of volume_model$par${name} is wrong.\n")
        if name in ("phi", "x0", "V0") and len_expect.get(name) is not None and v.size != len_expect[name]:
            msgs.append(f"Length of volume_model$par${name} is wrong.\n")

    for name in unfixed:
        v = np.atleast_1d(np.asarray(par_list[name], dtype=float))
        if not np.all(np.isnan(v)):
            msgs.append(
                f"volume_model$par${name} and volume_model$converged${name} are conflicted.\n"
            )

    for name in fixed:
        if name in init_list:
            msgs.append(f"{name} is fixed. No need for init.\n")

    unfixed_init = [k for k in unfixed if k in init_list]
    for name in unfixed_init:
        v = np.atleast_1d(np.asarray(init_list[name], dtype=float))
        if np.any(np.isnan(v)) or np.any(np.isinf(v)):
            msgs.append(f"{name} must be numeric, have no NAs, and no Infs.\n")
        if name in _SCALAR_PAR_LIST and len_expect[name] != v.size:
            msgs.append(f"Lenght of volume_model$init${name} is wrong.\n")

    return msgs


def is_volume_model(volume_model: Dict[str, Any], n_bin: Optional[int] = None) -> None:
    """Raise ``ValueError`` if ``volume_model`` is malformed.

    Mirrors R's ``is_volume_model`` (which uses ``stop()``). On success
    returns ``None`` silently, matching the original behaviour.
    """
    el = ["converged", "par", "init"]
    missing = [k for k in el if k not in volume_model]
    if missing:
        raise ValueError(
            f"Elements {', '.join(missing)} are missing from the model.\n"
        )

    msg: List[str] = []
    missing_par = [k for k in ALL_PARS_NAME if k not in volume_model["par"]]
    if missing_par:
        msg.append(
            f"Elements {', '.join(missing_par)} are missing from volume_model$par.\n"
        )
    missing_conv = [k for k in ALL_PARS_NAME if k not in volume_model["converged"]]
    if missing_conv:
        msg.append(
            f"Elements {', '.join(missing_conv)} are missing from volume_model$converged.\n"
        )
    if msg:
        raise ValueError("".join(msg))

    bad_logical = [
        k for k, v in volume_model["converged"].items() if v is not True and v is not False
    ]
    if bad_logical:
        raise ValueError("Elements in volume_model$converged must be TRUE/FALSE.\n")

    msgs2 = check_pars_list(volume_model, n_bin)
    if msgs2:
        raise ValueError("".join(msgs2))
