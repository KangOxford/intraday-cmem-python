"""Pytest fixtures shared across the intraday_cmem test suite.

Ensures the local source tree is on ``sys.path`` even when the package
has not been installed into the active environment.
"""

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.normpath(os.path.join(_HERE, ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
