"""Plotting helpers — port of ``R/plot.R``.

The R original uses ``ggplot2`` + ``patchwork``; here we use plain
``matplotlib``. Each plotting function returns a ``matplotlib.figure.Figure``
so callers can decide whether to ``fig.show()``, ``fig.savefig(...)`` or
embed it in a notebook.

Only the ``analysis_forecast_result`` dicts produced by
:func:`intraday_cmem.use_model.decompose_volume` /
:func:`intraday_cmem.use_model.forecast_volume` are accepted.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

# NOTE: matplotlib is imported lazily inside the functions to keep package
# import lightweight when plotting is not used.


def _components(result: Dict[str, Any]) -> Dict[str, np.ndarray]:
    for key in ("smooth_components", "forecast_components"):
        if key in result:
            return result[key]
    raise ValueError("analysis_forecast_result must contain *_components key.")


def _is_analysis(result: Dict[str, Any]) -> bool:
    return "analysis" in result.get("_type", [])


def plot_components(result: Dict[str, Any], log: bool = True):
    """Five stacked subplots — original, daily, seasonal, intraday-dynamic,
    residual. Mirrors R ``plot_components``.

    Args:
        result: dict from ``decompose_volume`` / ``forecast_volume``.
        log: if True, plot data on log10 axis (the y-axis in the R
            original switches between identity-axis-on-log10-data and
            log10 scale; here we just use ``set_yscale('log')`` for the
            two cases that benefit from log scaling).

    Returns:
        ``matplotlib.figure.Figure`` with 5 vertically stacked axes.
    """
    import matplotlib.pyplot as plt

    if _is_analysis(result):
        title = (
            "Components of Log Intraday Volume (analysis)" if log
            else "Components of Intraday Volume (analysis)"
        )
    else:
        title = (
            "Components of Log Intraday Volume (forecast)" if log
            else "Components of Intraday Volume (forecast)"
        )

    comps = _components(result)
    original = np.asarray(result["original_signal"], dtype=float)
    daily = np.asarray(comps["daily"], dtype=float)
    seasonal = np.asarray(comps["seasonal"], dtype=float)
    dynamic = np.asarray(comps["dynamic"], dtype=float)
    residual = np.asarray(comps["residual"], dtype=float)

    if log:
        # R: log10(plt_data); here we plot the raw values on a log10 scale
        # to keep tick labels readable. (NOTE: visually equivalent to the
        # ggplot version which sets ``scale_y_log10`` on the linear data.)
        plot_y_scale = "log"
    else:
        plot_y_scale = "log"  # R original also uses scale_y_log10 here

    series_list = [
        ("Original", original),
        ("Daily", daily),
        ("Seasonal", seasonal),
        ("Intraday\nDynamic", dynamic),
        ("Residual", residual),
    ]

    fig, axes = plt.subplots(5, 1, figsize=(10, 10), sharex=True)
    x = np.arange(1, original.size + 1)
    for ax, (label, y) in zip(axes, series_list):
        # Defensive: matplotlib log scale dies on non-positive values
        y_plot = y
        if np.any(y_plot <= 0):
            y_plot = np.where(y_plot <= 0, np.nan, y_plot)
        ax.plot(x, y_plot, color="steelblue", alpha=0.8, linewidth=0.8)
        ax.set_ylabel(label, fontweight="bold")
        if log and label in ("Original", "Daily"):
            ax.set_yscale(plot_y_scale)
        ax.grid(True, linestyle=":", alpha=0.4)

    axes[-1].set_xlabel("time (bins)", fontweight="bold")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_performance(result: Dict[str, Any]):
    """Overlay original signal and approximated (smooth/forecast) signal
    on a single log10-y axis. Mirrors R ``plot_performance``."""
    import matplotlib.pyplot as plt

    if _is_analysis(result):
        approximated = np.asarray(result["smooth_signal"], dtype=float)
        title = "Original and Smooth Signals (analysis)"
        legend_name = "smooth"
    else:
        approximated = np.asarray(result["forecast_signal"], dtype=float)
        title = "Original and One-bin-ahead Forecast signal (forecast)"
        legend_name = "forecast"

    original = np.asarray(result["original_signal"], dtype=float)

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(1, original.size + 1)
    ax.plot(x, original, color="steelblue", alpha=0.8, linewidth=0.8, label="original")
    ax.plot(x, approximated, color="#FD6467", alpha=0.8, linewidth=0.8, label=legend_name)
    ax.set_yscale("log")
    ax.set_xlabel("time (bins)", fontweight="bold")
    ax.set_ylabel("Intraday Volume", fontweight="bold")
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower center", ncol=2, frameon=False)
    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    return fig


def generate_plots(analysis_forecast_result: Dict[str, Any]) -> Dict[str, Any]:
    """Build the standard plot bundle.

    Args:
        analysis_forecast_result: dict from ``decompose_volume`` /
            ``forecast_volume``.

    Returns:
        dict with keys ``components``, ``log_components``, and either
        ``original_and_smooth`` or ``original_and_forecast`` (depending
        on ``_type``). Each value is a ``matplotlib.figure.Figure``.
    """
    out: Dict[str, Any] = {}
    out["components"] = plot_components(analysis_forecast_result, log=False)
    out["log_components"] = plot_components(analysis_forecast_result, log=True)
    if _is_analysis(analysis_forecast_result):
        out["original_and_smooth"] = plot_performance(analysis_forecast_result)
    else:
        out["original_and_forecast"] = plot_performance(analysis_forecast_result)
    return out
