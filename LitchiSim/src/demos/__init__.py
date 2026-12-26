"""Editable-install bridge for the repository-owned :mod:`demos` package.

LitchiSim deliberately keeps large demo assets outside ``src``.  The uv build
backend adds ``src`` to ``sys.path`` for editable installs, so this package can
expose the checkout's existing demo tree without copying it into site-packages.
"""

from __future__ import annotations

from pathlib import Path


_CHECKOUT_DEMOS = Path(__file__).resolve().parents[2] / "demos"
if _CHECKOUT_DEMOS.is_dir():
    __path__ = [str(_CHECKOUT_DEMOS)]
