"""Blender-touching helpers. Imported only inside the Blender subprocess."""
from __future__ import annotations

from pathlib import Path


def _project_root() -> Path:
    return Path(__file__).resolve().parents[4]
