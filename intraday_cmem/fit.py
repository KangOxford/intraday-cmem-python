"""``fit_volume`` — EM algorithm for the univariate state-space volume
model. Port of ``R/fit.R``.

The plain (``uniss_em_alg``) and Varadhan-Roland accelerated
(``uniss_em_alg_acc``) variants are both provided. They use the same
inner Kalman update step (``kalman.uniss_kalman``); only the
parameter-update / convergence logic differs.

Reference: Chen, Feng, Palomar (2016); Varadhan, Roland (2008).
"""

from __future__ import annotations

import sys
import warnings
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

from .kalman import specify_uniss, uniss_kalman
from .tools import (
    ALL_PARS_NAME,
    clean_data,
    is_volume_model,
    spec_volume_model,
)


def _flatten_par_norm(par: Dict[str, Any]) -> np.ndarray:
    """Flatten all parameter values into a single 1-D ndarray, using the
    canonical R order ``unlist(uniss_obj$par)``."""
    chunks: List[np.ndarray] = []
    # R's `unlist` uses the names of the list in their stored order;
    # uniss_obj$par was assembled in the canonical ALL_PARS_NAME order,
    # so we replay that to keep parity with R's L2 norm calculation.
    for name in ALL_PARS_NAME:
        if name in par:
            chunks.append(np.atleast_1d(np.asarray(par[name], dtype=float)).ravel())
    return np.concatenate(chunks) if chunks else np.array([])


def _l2(x: np.ndarray) -> float:
    """Match R's ``norm(x, type='2')`` for a vector — Euclidean L2 norm."""
    return float(np.sqrt(np.sum(np.asarray(x, dtype=float) ** 2)))


def _uniss_em_alg(uniss_obj: Dict[str, Any], verbose: int, control: Dict[str, Any]) -> Dict[str, Any]:
    """Plain EM algorithm. Mirrors R ``uniss_em_alg``."""
    convergence = False
    par_log: List[Dict[str, Any]] = [
        {k: np.array(v, copy=True) for k, v in uniss_obj["par"].items()}
    ]
    iteration = 0
    diff = float("nan")

    for i in range(1, control["maxit"] + 1):
        iteration = i
        new_par = uniss_kalman(uniss_obj, "em_update")["new_par"]

        if control["log_switch"]:
            par_log.append({k: np.array(v, copy=True) for k, v in new_par.items()})

        diff = _l2(_flatten_par_norm(uniss_obj["par"]) - _flatten_par_norm(new_par))
        if verbose >= 1 and (i % 25 == 0):
            print(f"iter:{i} diff:{diff}", flush=True)
        if diff < control["abstol"]:
            convergence = True
            uniss_obj["par"] = new_par
            break
        uniss_obj["par"] = new_par

    warning_msg: List[str] = []
    if not convergence:
        warning_msg.append(
            f"Warning! Reached maxit before parameters converged. "
            f"Maxit was {control['maxit']}.\n"
        )
    elif verbose > 0:
        print(f"Success! abstol test passed at {iteration} iterations.")

    return {
        "uniss_obj": uniss_obj,
        "convergence": convergence,
        "par_log": par_log,
        "warning_msg": warning_msg,
    }


def _uniss_em_alg_acc(uniss_obj: Dict[str, Any], verbose: int, control: Dict[str, Any]) -> Dict[str, Any]:
    """Accelerated EM algorithm (Varadhan-Roland 2008). Mirrors R
    ``uniss_em_alg_acc``."""
    convergence = False
    par_log: List[Dict[str, Any]] = [
        {k: np.array(v, copy=True) for k, v in uniss_obj["par"].items()}
    ]
    iteration = 0

    for i in range(1, control["maxit"] + 1):
        iteration = i
        # Save current
        curr_par = {k: np.array(v, copy=True) for k, v in uniss_obj["par"].items()}

        new_par_1 = uniss_kalman(uniss_obj, "em_update")["new_par"]
        uniss_obj["par"] = new_par_1
        new_par_2 = uniss_kalman(uniss_obj, "em_update")["new_par"]
        uniss_obj["par"] = new_par_2

        new_par = {k: np.array(v, copy=True) for k, v in curr_par.items()}

        # Vector-wise acceleration for phi (intraday periodic)
        if not uniss_obj["converged"].get("phi", False):
            r_vec = np.asarray(new_par_1["phi"], dtype=float) - np.asarray(curr_par["phi"], dtype=float)
            v_vec = np.asarray(new_par_2["phi"], dtype=float) - np.asarray(new_par_1["phi"], dtype=float) - r_vec
            r_norm = _l2(r_vec)
            v_norm = _l2(v_vec)
            if v_norm > 0.0:
                step_vec = -r_norm / v_norm
                new_par["phi"] = (
                    np.asarray(curr_par["phi"], dtype=float)
                    - 2.0 * step_vec * r_vec
                    + (step_vec ** 2) * v_vec
                )
            else:
                new_par["phi"] = np.asarray(new_par_2["phi"], dtype=float).copy()

        # Element-wise acceleration for everything else
        for name in curr_par.keys():
            if name == "phi":
                continue
            if np.size(curr_par[name]) == 0:
                continue
            curr_v = np.atleast_1d(np.asarray(curr_par[name], dtype=float))
            n1 = np.atleast_1d(np.asarray(new_par_1[name], dtype=float))
            n2 = np.atleast_1d(np.asarray(new_par_2[name], dtype=float))
            r_vec = n1 - curr_v
            v_vec = n2 - n1 - r_vec
            step_len = -np.abs(r_vec) / np.where(np.abs(v_vec) > 0, np.abs(v_vec), 1.0)
            out = np.empty_like(curr_v)
            for n in range(curr_v.size):
                if abs(v_vec[n]) > 1e-8:
                    out[n] = curr_v[n] - step_len[n] * r_vec[n]
                else:
                    out[n] = n2[n]
            new_par[name] = out

        # Acceleration sanity-check (R: clip negatives back to plain EM step)
        if _scalar(new_par["r"]) < 0:
            new_par["r"] = np.array(new_par_2["r"]).copy()
        if _scalar(new_par["var_eta"]) < 0:
            new_par["var_eta"] = np.array(new_par_2["var_eta"]).copy()
        if _scalar(new_par["var_mu"]) < 0:
            new_par["var_mu"] = np.array(new_par_2["var_mu"]).copy()

        if control["log_switch"]:
            par_log.append({k: np.array(v, copy=True) for k, v in new_par.items()})

        diff = _l2(_flatten_par_norm(new_par_1) - _flatten_par_norm(new_par_2))
        if verbose >= 1 and (i % 5 == 0):
            print(f"iter:{i} diff:{diff}", flush=True)
        if diff < control["abstol"]:
            convergence = True
            uniss_obj["par"] = new_par
            break
        uniss_obj["par"] = new_par

    warning_msg: List[str] = []
    if not convergence:
        warning_msg.append(
            f"Warning! Reached maxit before parameters converged. "
            f"Maxit was {control['maxit']}.\n"
        )
    elif verbose > 0:
        print(f"Success! abstol test passed at {iteration} iterations.")

    return {
        "uniss_obj": uniss_obj,
        "convergence": convergence,
        "par_log": par_log,
        "warning_msg": warning_msg,
    }


def _scalar(x) -> float:
    return float(np.asarray(x).reshape(-1)[0])


def fit_volume(
    data: Union[np.ndarray, pd.DataFrame, pd.Series],
    fixed_pars: Optional[Dict[str, Any]] = None,
    init_pars: Optional[Dict[str, Any]] = None,
    verbose: int = 0,
    control: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Fit the univariate state-space model on intraday trading volume.

    Args:
        data: Intraday volume data — either an ``(n_bin, n_day)``
            ``np.ndarray`` / wide ``pd.DataFrame``, or a long-format
            time-indexed ``pd.Series``.
        fixed_pars: dict of parameters whose values should be pinned.
            Allowed keys: ``a_eta``, ``a_mu``, ``var_eta``, ``var_mu``,
            ``r``, ``phi``, ``x0``, ``V0``.
        init_pars: dict of starting values for unfixed parameters.
        verbose: ``0`` (silent), ``1`` (progress lines), ``2`` (also
            print the final parameters).
        control: dict with optional keys
            ``acceleration`` (bool, default True),
            ``maxit`` (int, default 3000),
            ``abstol`` (float, default 1e-4),
            ``log_switch`` (bool, default True).

    Returns:
        A ``volume_model`` dict with EM-fitted ``par`` and a ``par_log``
        recording the per-iteration parameter values (if logging is
        enabled).
    """
    # error control of data
    if not isinstance(data, (np.ndarray, pd.DataFrame, pd.Series)):
        raise ValueError("data must be matrix or xts.")
    data_mat = clean_data(data)
    n_bin = data_mat.shape[0]

    volume_model = spec_volume_model(fixed_pars, init_pars)
    is_volume_model(volume_model, n_bin)

    # All parameters already pinned -> no fitting required
    if all(volume_model["converged"][k] for k in ALL_PARS_NAME):
        if verbose > 0:
            print("All parameters have already been fixed.")
        return volume_model

    control_final = {
        "acceleration": True,
        "maxit": 3000,
        "abstol": 1e-4,
        "log_switch": True,
    }
    if isinstance(control, dict):
        for k in ("acceleration", "maxit", "abstol", "log_switch"):
            if k in control:
                control_final[k] = control[k]

    # Build the inner state-space object on log(data)
    uniss_obj = specify_uniss(np.log(data_mat), volume_model)

    if not control_final["acceleration"]:
        em_result = _uniss_em_alg(uniss_obj, verbose, control_final)
    else:
        em_result = _uniss_em_alg_acc(uniss_obj, verbose, control_final)

    volume_model["par_log"] = em_result["par_log"]
    if em_result["warning_msg"]:
        warnings.warn("".join(em_result["warning_msg"]))

    volume_model["par"] = em_result["uniss_obj"]["par"]
    if em_result["convergence"]:
        for k in volume_model["converged"]:
            volume_model["converged"][k] = True
        volume_model["init"] = {}

    if verbose >= 2:
        print("--- obtained parameters ---")
        par_visual: Dict[str, Any] = {k: np.asarray(v, dtype=float) for k, v in volume_model["par"].items()}
        # Reshape V0 to a readable 2x2 matrix for the print-out
        V0 = np.asarray(par_visual["V0"], dtype=float).ravel()
        par_visual["V0"] = np.array([[V0[0], V0[1]], [V0[1], V0[2]]])
        for k in ALL_PARS_NAME:
            v = par_visual[k]
            print(f" $ {k:<7}: {np.array2string(np.asarray(v))}")
        print("---------------------------")

    return volume_model
