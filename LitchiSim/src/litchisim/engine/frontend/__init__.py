"""Runtime sinks: anything that consumes the per-frame physics snapshot in-process.

See ARCHITECTURE.md §3.2 for the contract. Built-ins:

    RerunFrontend     — live viewer or .rrd recording
    RecorderFrontend  — .npz cache for the offline render layer
    HeadlessFrontend  — no-op (perf tests, batch sim)
    GenesisFrontend   — Genesis viewer (lazy-imported; needs a live spike to validate)
"""
from .base import Frontend
from .headless import HeadlessFrontend
from .pointcloud import PointCloudFrontend
from .recorder import RecorderFrontend
from .rerun import RerunFrontend

__all__ = [
    "Frontend",
    "HeadlessFrontend",
    "PointCloudFrontend",
    "RecorderFrontend",
    "RerunFrontend",
]


def make_genesis_frontend(*args, **kwargs):
    """Lazy import: only pulls in `genesis-world` if actually used."""
    from .genesis import GenesisFrontend
    return GenesisFrontend(*args, **kwargs)


def make_newton_frontend(*args, **kwargs):
    """Lazy import: only pulls in `newton.viewer` if actually used."""
    from .newton import NewtonFrontend
    return NewtonFrontend(*args, **kwargs)


def make_ovrtx_frontend(*args, **kwargs):
    """Lazy import of the USD/HDF5 OVRTX capture frontend."""
    from .ovrtx import OVRTXCaptureFrontend
    return OVRTXCaptureFrontend(*args, **kwargs)
