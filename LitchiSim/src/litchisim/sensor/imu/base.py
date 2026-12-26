"""Common IMU metadata interface."""

from __future__ import annotations

from ..base import SensorBase


class IMUSensorBase(SensorBase):
    """Base for state-history IMU adapters."""


__all__ = ["IMUSensorBase"]
