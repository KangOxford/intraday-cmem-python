# intraday-cmem

Python port of the R package
[`convexfi/intradayModel`](https://github.com/convexfi/intradayModel) —
a univariate state-space (Kalman filter / smoother) model for intraday
trading volume, proposed by Chen, Feng, and Palomar (2016).

The model decomposes intraday volume into multiplicative
**daily**, **seasonal**, and **intraday-dynamic** components, fitted by
an EM algorithm (with the Varadhan-Roland accelerated variant), and
provides one-bin-ahead forecasting on new data.

> Reference: Chen, R., Feng, Y., and Palomar, D. (2016). Forecasting
> intraday trading volume: A Kalman filter approach. SSRN 3101695.
> <https://dx.doi.org/10.2139/ssrn.3101695>

## Installation

```bash
pip install intraday-cmem  # not yet on PyPI; clone & `pip install -e .` for now
```

## Quick start

```python
from intraday_cmem import (
    fit_volume,
    forecast_volume,
    decompose_volume,
    generate_plots,
    load_volume_aapl,
)

aapl = load_volume_aapl()           # 26 x 124 DataFrame: rows = 15-min bins, cols = trading days
train = aapl.iloc[:, :104].values   # numpy 2D array (n_bin, n_day)
test  = aapl.iloc[:, 104:].values

model = fit_volume(train)                                 # EM fit
analysis  = decompose_volume("analysis", model, train)    # Kalman smoother
forecast  = forecast_volume(model, test)                  # one-bin-ahead

plots = generate_plots(forecast)
plots["original_and_forecast"].show()
```

## Public API

```python
from intraday_cmem import (
    fit_volume,         # EM-fit a UNISS volume model
    decompose_volume,   # purpose="analysis" (smoother) or "forecast" (filter)
    forecast_volume,    # wrapper of decompose_volume(purpose="forecast")
    generate_plots,     # matplotlib plots of components & performance
    load_volume_aapl,   # 26x124 matrix, AAPL 2019-01-02 -> 2019-06-28
    load_volume_fdx,    # time-indexed Series, FDX 2019-07-01 -> 2019-12-31
    spec_volume_model,  # (low-level) build a volume_model dict
)
```

## Datasets

Two sample datasets are bundled (sourced from
[barchart.com](https://www.barchart.com), copied verbatim from the original
R package's `data/` directory):

- `load_volume_aapl()` — `pandas.DataFrame`, shape `(26, 124)`,
  15-min bins x trading days, AAPL 2019-01-02 to 2019-06-28.
- `load_volume_fdx()` — `pandas.Series` with `DatetimeIndex`,
  15-min FDX volume from 2019-07-01 to 2019-12-31 (3299 bins;
  three short trading days are present and will be filtered out
  by the model).

## Attribution

This is a verbatim algorithmic port of the original R package by
**Shengjie Xiu, Yifan Yu, and Daniel P. Palomar** (HKUST), released
under the Apache License 2.0. The Python port preserves the EM /
Kalman-filter recursions exactly; matplotlib replaces ggplot2 for
plotting.

## License

Apache License 2.0 — see `LICENSE`.
