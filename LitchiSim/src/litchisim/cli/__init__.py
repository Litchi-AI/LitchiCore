"""Command-line entry points for the unified LitchiSim platform.

The public ``main`` callable is exposed lazily so importing ``litchisim.cli``
does not pull in command implementations until it is actually used.
"""

from __future__ import annotations

from typing import Any


def main(*args: Any, **kwargs: Any) -> int:
    from .main import main as _main

    return _main(*args, **kwargs)


__all__ = ["main"]
