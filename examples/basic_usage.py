"""Python port of ``vignettes/intradayModel.Rmd`` — runnable end-to-end demo.

Runs the full fit/analyze/forecast pipeline on the bundled AAPL and FDX
datasets and writes the four headline plots to ``./figures/``.

Usage:
    python examples/basic_usage.py
"""

from __future__ import annotations

import os

import matplotlib

# Use a non-interactive backend so the script also works in CI.
matplotlib.use("Agg")

from intraday_cmem import (
    decompose_volume,
    fit_volume,
    forecast_volume,
    generate_plots,
    load_volume_aapl,
    load_volume_fdx,
)


def _ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def main() -> None:
    out_dir = _ensure_dir(os.path.join(os.path.dirname(__file__), "figures"))

    # ---- AAPL: matrix dataset ---------------------------------------------
    aapl = load_volume_aapl()
    print("AAPL head:")
    print(aapl.iloc[:5, :5])

    aapl_arr = aapl.values.astype(float)
    train = aapl_arr[:, :104]
    test = aapl_arr[:, 104:]

    print("\nFitting AAPL training (104 days)...")
    model = fit_volume(train, verbose=1, control={"maxit": 1500, "acceleration": True})

    analysis = decompose_volume("analysis", model, train)
    forecast = forecast_volume(model, test)

    print(
        "AAPL forecast errors: "
        f"MAE={forecast['error']['mae']:.4f}  "
        f"MAPE={forecast['error']['mape']:.4f}  "
        f"RMSE={forecast['error']['rmse']:.4f}"
    )

    plots = generate_plots(analysis)
    plots["log_components"].savefig(os.path.join(out_dir, "aapl_log_components.png"), dpi=120)
    plots["original_and_smooth"].savefig(os.path.join(out_dir, "aapl_original_smooth.png"), dpi=120)

    plots = generate_plots(forecast)
    plots["log_components"].savefig(os.path.join(out_dir, "aapl_forecast_components.png"), dpi=120)
    plots["original_and_forecast"].savefig(os.path.join(out_dir, "aapl_original_forecast.png"), dpi=120)

    # ---- FDX: time-indexed Series dataset ----------------------------------
    print("\nFDX head:")
    fdx = load_volume_fdx()
    print(fdx.head())

    # restrict to a training slice (matches the R vignette: 2019-07-01..2019-11-30)
    fdx_train = fdx.loc["2019-07-01":"2019-11-30"]
    print("\nFitting FDX training...")
    model_fdx = fit_volume(fdx_train, verbose=1, control={"acceleration": True})

    analysis_fdx = decompose_volume("analysis", model_fdx, fdx_train)
    forecast_fdx = forecast_volume(model_fdx, fdx, burn_in_days=105)
    print(
        "FDX forecast errors: "
        f"MAE={forecast_fdx['error']['mae']:.4f}  "
        f"MAPE={forecast_fdx['error']['mape']:.4f}  "
        f"RMSE={forecast_fdx['error']['rmse']:.4f}"
    )

    plots = generate_plots(analysis_fdx)
    plots["log_components"].savefig(os.path.join(out_dir, "fdx_log_components.png"), dpi=120)
    plots["original_and_smooth"].savefig(os.path.join(out_dir, "fdx_original_smooth.png"), dpi=120)

    plots = generate_plots(forecast_fdx)
    plots["log_components"].savefig(os.path.join(out_dir, "fdx_forecast_components.png"), dpi=120)
    plots["original_and_forecast"].savefig(os.path.join(out_dir, "fdx_original_forecast.png"), dpi=120)

    print(f"\nWrote plots to {out_dir}")


if __name__ == "__main__":
    main()
