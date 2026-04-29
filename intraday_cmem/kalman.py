"""Kalman filter / smoother / EM update kernel — port of
``R/auxiliary_kalman.R``.

Numerical fidelity to the R implementation is the **first priority** of
this module; every formula in the recursion below is a direct
transliteration of the R source. Indexing is shifted from R's 1-based
``[1..N]`` to Python's 0-based ``[0..N-1]``; per-line comments mark the
shift wherever the original R index drove the conditional logic
(``i %% n_bin == 0`` for the day-boundary jumps).

The user-facing model dict is intentionally separate from the inner
``uniss_obj`` dict (R does the same: ``volume_model`` is the outer
interface, ``uniss_obj`` carries the heavyweight state-space data).
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np


# ---------------------------------------------------------------------------
# specify_uniss — build the inner state-space object from data + volume_model
# ---------------------------------------------------------------------------

def specify_uniss(data: np.ndarray, volume_model: Dict[str, Any]) -> Dict[str, Any]:
    """Build the inner ``uniss_obj`` from a (n_bin x n_day) **log** data
    matrix and a ``volume_model`` dict.

    Args:
        data: Log-volume matrix of shape ``(n_bin, n_day)``.
        volume_model: User-facing model dict (see ``tools.spec_volume_model``).

    Returns:
        ``uniss_obj`` dict with: ``par`` (working parameters, with
        defaults filled in for any unfixed/unspecified entry), ``y``
        (data flattened **column-major**, i.e. day-by-day), ``n_bin``,
        ``n_day``, ``n_bin_total``, ``converged``.
    """
    data = np.asarray(data, dtype=float)
    if data.ndim != 2:
        raise ValueError("data must be a 2-D array (n_bin x n_day).")
    n_bin, n_day = data.shape
    n_bin_total = n_bin * n_day

    # R's ``unlist(as.list(data))`` flattens column-major. NumPy default
    # ``ravel()`` is row-major (C order) — use ``order='F'`` to match.
    data_reform = data.ravel(order="F")

    # Default initial values — verbatim from R `init.default`
    init_default: Dict[str, Any] = {
        "x0": np.array([float(np.mean(data_reform)), 0.0]),
        "a_eta": 1.0,
        "a_mu": 0.0,
        "r": 1e-4,
        "var_eta": 1e-4,
        "var_mu": 1e-4,
        "V0": np.array([1e-3, 1e-7, 1e-5]),
        # phi default = per-bin row-mean(data) - global mean(data); R uses
        # `rowMeans(matrix(data.reform, nrow = n_bin))` — but data was
        # already a (n_bin, n_day) matrix, so this is just `rowMeans(data)`.
        "phi": np.mean(data, axis=1) - float(np.mean(data_reform)),
    }

    par: Dict[str, Any] = {}
    for name in ["a_eta", "a_mu", "var_eta", "var_mu", "r", "phi", "x0", "V0"]:
        if not volume_model["converged"][name]:
            if name in volume_model.get("init", {}):
                par[name] = np.asarray(volume_model["init"][name], dtype=float)
            else:
                par[name] = np.asarray(init_default[name], dtype=float)
        else:
            par[name] = np.asarray(volume_model["par"][name], dtype=float)

    return {
        "par": par,
        "y": data_reform,
        "n_bin": int(n_bin),
        "n_day": int(n_day),
        "n_bin_total": int(n_bin_total),
        "converged": dict(volume_model["converged"]),
    }


# ---------------------------------------------------------------------------
# uniss_kalman — single pass of filter / smoother / EM update
# ---------------------------------------------------------------------------

def _scalar(x) -> float:
    """Coerce a 1-element ndarray (or python scalar) to a Python float."""
    return float(np.asarray(x).reshape(-1)[0])


def _solve_scalar(s) -> float:
    """1x1 'solve' — just reciprocal."""
    return 1.0 / _scalar(s)


def uniss_kalman(uniss_obj: Dict[str, Any], type: str = "em_update") -> Dict[str, Any]:
    """One forward filter pass (and optionally smoother + EM update).

    ``type`` selects how far the recursion runs:
      * ``"filter"``    — forward Kalman filter only
      * ``"smoother"``  — filter + RTS-style backward smoother
      * ``"em_update"`` — filter + smoother + one EM update of the
        unfitted parameters

    The return dict mirrors the R version's keys: ``xtt1``, ``Vtt1``,
    ``Kt``, ``xtt``, ``Vtt`` (filter); plus ``x0T``, ``V0T``, ``xtT``,
    ``VtT``, ``Lt`` (smoother); plus ``new_par`` (EM).
    """
    par = uniss_obj["par"]
    n_bin = uniss_obj["n_bin"]
    n_day = uniss_obj["n_day"]
    N = uniss_obj["n_bin_total"]
    y = uniss_obj["y"]

    a_eta = _scalar(par["a_eta"])
    a_mu = _scalar(par["a_mu"])
    var_eta = _scalar(par["var_eta"])
    var_mu = _scalar(par["var_mu"])
    r = _scalar(par["r"])
    phi_arr = np.asarray(par["phi"], dtype=float).ravel()
    x0 = np.asarray(par["x0"], dtype=float).ravel()
    V0 = np.asarray(par["V0"], dtype=float).ravel()

    # Fixed transition matrices (jump = end-of-day, intra = within-day)
    A_jump = np.array([[a_eta, 0.0], [0.0, a_mu]])
    A_intra = np.array([[1.0, 0.0], [0.0, a_mu]])
    Q_jump = np.array([[var_eta, 0.0], [0.0, var_mu]])
    Q_intra = np.array([[0.0, 0.0], [0.0, var_mu]])
    C = np.array([[1.0, 1.0]])  # observation matrix (1, 2)

    # phi tiled across all days: same length as y
    phi = np.tile(phi_arr, n_day)

    # Containers
    xtt1 = np.empty((2, N))
    Vtt1 = np.empty((2, 2, N))
    xtt = np.empty((2, N))
    Vtt = np.empty((2, 2, N))
    Kt = np.empty((2, N))

    # ----- Initialise (R: MARSS tinitx = 1 rule, R index 1 -> Py 0) -----
    xtt1[:, 0] = x0
    Vtt1[:, :, 0] = np.array([[V0[0], V0[1]], [V0[1], V0[2]]])

    S0 = float(C @ Vtt1[:, :, 0] @ C.T) + r
    Kt[:, 0] = (Vtt1[:, :, 0] @ C.T).ravel() / S0
    xtt[:, 0] = xtt1[:, 0] + Kt[:, 0] * (y[0] - phi[0] - float(C @ xtt1[:, 0]))
    Vtt[:, :, 0] = Vtt1[:, :, 0] - np.outer(Kt[:, 0], C @ Vtt1[:, :, 0]).reshape(2, 2)

    # ----- Forward Kalman filter recursion -----
    # R uses 1..(N-1); Py uses 0..N-2 with off-by-one shift on the boundary.
    # In R: ``(i %% n_bin) == 0`` triggers when i is exactly the last bin
    # of a day (R index, 1-based). In Py with 0-based ``i``, that becomes
    # ``(i + 1) %% n_bin == 0`` — i.e. the *next* prediction crosses a day.
    for i in range(N - 1):
        is_jump = ((i + 1) % n_bin) == 0
        A = A_jump if is_jump else A_intra
        Q = Q_jump if is_jump else Q_intra

        # Prediction
        xtt1[:, i + 1] = A @ xtt[:, i]
        Vtt1[:, :, i + 1] = A @ Vtt[:, :, i] @ A.T + Q

        # Kalman gain
        S = float(C @ Vtt1[:, :, i + 1] @ C.T) + r
        Kt[:, i + 1] = (Vtt1[:, :, i + 1] @ C.T).ravel() / S

        # Measurement update
        innov = y[i + 1] - phi[i + 1] - float(C @ xtt1[:, i + 1])
        xtt[:, i + 1] = xtt1[:, i + 1] + Kt[:, i + 1] * innov
        Vtt[:, :, i + 1] = Vtt1[:, :, i + 1] - np.outer(Kt[:, i + 1], C @ Vtt1[:, :, i + 1]).reshape(2, 2)

    result: Dict[str, Any] = {
        "xtt1": xtt1, "Vtt1": Vtt1, "Kt": Kt, "xtt": xtt, "Vtt": Vtt,
    }
    if type == "filter":
        return result

    # ----- Backward (RTS) smoother -----
    xtT = np.empty((2, N))
    VtT = np.empty((2, 2, N))
    Lt = np.empty((2, 2, N - 1))

    xtT[:, N - 1] = xtt[:, N - 1]
    VtT[:, :, N - 1] = Vtt[:, :, N - 1]

    # In R the loop is ``for (i in (N-1):1)`` with R-index. The boundary
    # check inside is ``(i %% n_bin) == 0`` on the *current* R-index ``i``,
    # which determines which transition was used to predict step i+1.
    # In Py, the equivalent on the 0-based current index ``i`` (loop var
    # below) is ``((i + 1) % n_bin) == 0``.
    for i in range(N - 2, -1, -1):
        is_jump = ((i + 1) % n_bin) == 0
        A = A_jump if is_jump else A_intra
        Vtt1_inv = np.linalg.inv(Vtt1[:, :, i + 1])
        Lt[:, :, i] = Vtt[:, :, i] @ A.T @ Vtt1_inv
        xtT[:, i] = xtt[:, i] + Lt[:, :, i] @ (xtT[:, i + 1] - xtt1[:, i + 1])
        VtT[:, :, i] = (
            Vtt[:, :, i]
            + Lt[:, :, i] @ (VtT[:, :, i + 1] - Vtt1[:, :, i + 1]) @ Lt[:, :, i].T
        )

    x0T = xtT[:, 0]
    V0T = VtT[:, :, 0]
    result.update({"x0T": x0T, "V0T": V0T, "xtT": xtT, "VtT": VtT, "Lt": Lt})
    if type == "smoother":
        return result

    # ----- EM update -----
    unfitted = [k for k, v in uniss_obj["converged"].items() if not v]

    Pt = np.empty((2, 2, N))
    Ptt1 = np.empty((2, 2, N))
    Ptt1[:] = np.nan  # match R "NA" for first slice; never used at index 0
    for n in range(N):
        Pt[:, :, n] = VtT[:, :, n] + np.outer(xtT[:, n], xtT[:, n])
    for n in range(1, N):
        Ptt1[:, :, n] = (
            VtT[:, :, n] @ Lt[:, :, n - 1].T + np.outer(xtT[:, n], xtT[:, n - 1])
        )

    # R: jump_interval = seq(n_bin + 1, N, n_bin) — i.e. at every day
    # boundary, the FIRST bin of the *next* day. R-index n_bin+1 -> Py
    # index n_bin (0-based). So jump_interval (Py) = [n_bin, 2*n_bin, ..., (n_day-1)*n_bin].
    jump_interval = np.arange(n_bin, N, n_bin, dtype=int)
    jump_prev = jump_interval - 1  # R: jump_interval - 1

    new_par: Dict[str, Any] = {k: np.array(v, copy=True) for k, v in par.items()}

    for name in unfitted:
        if name == "x0":
            new_par["x0"] = x0T
        elif name == "V0":
            new_par["V0"] = np.array([V0T[0, 0], V0T[1, 0], V0T[1, 1]], dtype=float)
        elif name == "phi":
            # R: rowMeans(matrix(y - C %*% xtT, nrow = n_bin)); then center
            residual = y - (C @ xtT).ravel()
            mat = residual.reshape(n_bin, n_day, order="F")
            new_par["phi"] = mat.mean(axis=1)
            new_par["phi"] = new_par["phi"] - float(np.mean(new_par["phi"]))
        elif name == "r":
            if "phi" in unfitted:
                phi_matrix = np.tile(new_par["phi"], n_day)
            else:
                phi_matrix = np.tile(np.asarray(par["phi"], dtype=float).ravel(), n_day)
            CxtT = (C @ xtT).ravel()
            # apply(Pt, 3, function(p) C %*% p %*% t(C)) -> length-N vector
            CPCt = np.array([(C @ Pt[:, :, n] @ C.T).item() for n in range(N)])
            new_par["r"] = float(
                np.mean(
                    y * y
                    + CPCt
                    - 2.0 * y * CxtT
                    + phi_matrix * phi_matrix
                    - 2.0 * y * phi_matrix
                    + 2.0 * phi_matrix * CxtT
                )
            )
        elif name == "a_eta":
            num = float(np.sum(Ptt1[0, 0, jump_interval]))
            den = float(np.sum(Pt[0, 0, jump_prev]))
            new_par["a_eta"] = num / den
        elif name == "a_mu":
            num = float(np.sum(Ptt1[1, 1, 1:N]))
            den = float(np.sum(Pt[1, 1, 0 : N - 1]))
            new_par["a_mu"] = num / den
        elif name == "var_eta":
            curr_a_eta = (
                _scalar(new_par["a_eta"]) if "a_eta" in unfitted else _scalar(par["a_eta"])
            )
            new_par["var_eta"] = float(
                np.mean(
                    Pt[0, 0, jump_interval]
                    + curr_a_eta ** 2 * Pt[0, 0, jump_prev]
                    - 2.0 * curr_a_eta * Ptt1[0, 0, jump_interval]
                )
            )
        elif name == "var_mu":
            curr_a_mu = (
                _scalar(new_par["a_mu"]) if "a_mu" in unfitted else _scalar(par["a_mu"])
            )
            new_par["var_mu"] = float(
                np.mean(
                    Pt[1, 1, 1:N]
                    + curr_a_mu ** 2 * Pt[1, 1, 0 : N - 1]
                    - 2.0 * curr_a_mu * Ptt1[1, 1, 1:N]
                )
            )

    result["new_par"] = new_par
    return result
