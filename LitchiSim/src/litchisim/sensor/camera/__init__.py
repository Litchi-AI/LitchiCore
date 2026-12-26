"""Camera sensor interfaces and scene-query adapters."""

from .newton import (
    CameraReading,
    CameraSensorBase,
    CameraSensorInput,
    NewtonCameraSensor,
    PinholeCameraConfig,
)

__all__ = [
    "CameraReading",
    "CameraSensorBase",
    "CameraSensorInput",
    "NewtonCameraSensor",
    "PinholeCameraConfig",
    "apply_real_c391_isp",
    "apply_real_c391_isp_3cam",
    "load_isp_profile",
]


def __getattr__(name: str):
    if name in ("apply_real_c391_isp", "apply_real_c391_isp_3cam", "load_isp_profile"):
        from . import isp

        return getattr(isp, name)
    raise AttributeError(name)
