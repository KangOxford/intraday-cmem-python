"""intraday_cmem — univariate state-space (Kalman) model for intraday volume.

Python port of the R package
`convexfi/intradayModel <https://github.com/convexfi/intradayModel>`_.
The model is from Chen, Feng, and Palomar (2016) "Forecasting intraday
trading volume: A Kalman filter approach"
(https://dx.doi.org/10.2139/ssrn.3101695).
"""

from ._version import __version__
from .data import load_volume_aapl, load_volume_fdx
from .fit import fit_volume
from .kalman import specify_uniss, uniss_kalman
from .plot import generate_plots, plot_components, plot_performance
from .tools import (
    calculate_mae,
    calculate_mape,
    calculate_rmse,
    clean_data,
    clean_pars_list,
    fetch_par_log,
    is_volume_model,
    spec_volume_model,
)
from .use_model import (
    decompose_volume,
    forecast_volume,
    forecast_volume_model,
    smooth_volume_model,
)

__all__ = [
    "__version__",
    # high-level API
    "fit_volume",
    "decompose_volume",
    "forecast_volume",
    "generate_plots",
    "load_volume_aapl",
    "load_volume_fdx",
    # plotting helpers
    "plot_components",
    "plot_performance",
    # low-level / utility
    "spec_volume_model",
    "is_volume_model",
    "clean_data",
    "clean_pars_list",
    "specify_uniss",
    "uniss_kalman",
    "smooth_volume_model",
    "forecast_volume_model",
    "fetch_par_log",
    "calculate_mae",
    "calculate_mape",
    "calculate_rmse",
]
