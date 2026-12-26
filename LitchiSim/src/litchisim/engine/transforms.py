"""Small, dependency-light transform helpers shared across runtime layers."""
from __future__ import annotations

import numpy as np


def quat_to_mat3(quaternion_xyzw: np.ndarray) -> np.ndarray:
    """Convert an ``xyzw`` quaternion to a 3x3 rotation matrix."""

    x, y, z, w = np.asarray(quaternion_xyzw, dtype=np.float32).reshape(4)
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def wxyz_to_xyzw(quaternion_wxyz: np.ndarray) -> np.ndarray:
    """Convert a legacy/library-boundary quaternion to native ``xyzw`` order."""

    q = np.asarray(quaternion_wxyz)
    if q.shape[-1] != 4:
        raise ValueError("quaternion must have a final dimension of 4")
    return q[..., [1, 2, 3, 0]]


def xyzw_to_wxyz(quaternion_xyzw: np.ndarray) -> np.ndarray:
    """Convert native ``xyzw`` to a library boundary that requires ``wxyz``."""

    q = np.asarray(quaternion_xyzw)
    if q.shape[-1] != 4:
        raise ValueError("quaternion must have a final dimension of 4")
    return q[..., [3, 0, 1, 2]]


__all__ = ["quat_to_mat3", "wxyz_to_xyzw", "xyzw_to_wxyz"]
