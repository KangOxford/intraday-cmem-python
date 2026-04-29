"""Bundled sample datasets.

* :func:`load_volume_aapl` returns a 26 x 124 ``pandas.DataFrame``
  matching the R ``volume_aapl`` matrix (15-min trading volume of AAPL,
  2019-01-02 to 2019-06-28). Rows are 15-min bins (09:30 -> 04:00 PM),
  columns are trading days.
* :func:`load_volume_fdx` returns a time-indexed ``pandas.Series``
  matching the R ``volume_fdx`` xts object (15-min trading volume of
  FDX, 2019-07-01 to 2019-12-31). Three short trading days
  (2019-07-03, 2019-11-29, 2019-12-24) are present and will be filtered
  out by the model's ``clean_data`` step.

Source: barchart.com (per the original R package).
"""

from __future__ import annotations

from importlib import resources
from typing import Optional, Union

import numpy as np
import pandas as pd


def _data_csv_path(name: str) -> str:
    """Locate a bundled CSV resource. Falls back to a sibling ``data/``
    directory when running from a development checkout."""
    # 1) Try the installed-package resource location.
    try:
        ref = resources.files(__package__).joinpath("_data").joinpath(name)
        if ref.is_file():
            return str(ref)
    except (FileNotFoundError, AttributeError, ModuleNotFoundError):
        pass

    # 2) Fall back to sibling ``data/`` (development checkout).
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    candidate = os.path.normpath(os.path.join(here, "..", "data", name))
    if os.path.exists(candidate):
        return candidate

    raise FileNotFoundError(f"Could not find bundled data file: {name}")


def load_volume_aapl(as_array: bool = False) -> Union[pd.DataFrame, np.ndarray]:
    """Load the AAPL 15-min volume dataset.

    Args:
        as_array: if True, return a plain ``(26, 124)`` ``numpy`` array
            instead of a ``pandas.DataFrame``.

    Returns:
        A ``(26, 124)`` ``pandas.DataFrame`` (rows = 15-min bins, columns
        = trading days) or a numpy 2-D array.
    """
    path = _data_csv_path("volume_aapl.csv")
    long = pd.read_csv(path)
    # long format: columns date, time, volume
    wide = long.pivot(index="time", columns="date", values="volume")

    # Re-order rows by clock time (the literal AM/PM strings sort lex,
    # not chronologically). Build a sort key off pandas datetime parsing.
    parsed = pd.to_datetime(wide.index, format="%I:%M %p", errors="coerce")
    wide = wide.iloc[np.argsort(parsed)]

    # Re-order columns chronologically
    col_dt = pd.to_datetime(wide.columns)
    wide = wide.iloc[:, np.argsort(col_dt)]

    if as_array:
        return wide.values.astype(float)
    return wide


def load_volume_fdx(as_array: bool = False) -> Union[pd.Series, np.ndarray]:
    """Load the FDX 15-min volume dataset as a time-indexed Series.

    Args:
        as_array: if True, return ``(values, index)`` as a tuple of
            numpy arrays. Default ``False`` returns a ``pandas.Series``
            with a ``DatetimeIndex``.

    Returns:
        A ``pandas.Series`` of length 3299 indexed by timestamp.
    """
    path = _data_csv_path("volume_fdx.csv")
    df = pd.read_csv(path, parse_dates=["timestamp"])
    s = df.set_index("timestamp")["volume"].sort_index()
    s.name = "volume"
    if as_array:
        return s.values.astype(float)
    return s
