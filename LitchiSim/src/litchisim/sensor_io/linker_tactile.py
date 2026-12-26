"""Device semantics for LinkerHand matrix-touch PointCloud2 records.

The LinkerHand ROS 2 SDK publishes five 12-by-6 ``uint8`` finger matrices as
one flat PointCloud2 ``val`` field. The finger insertion order in the vendor
publisher is thumb, index, middle, ring, little. This adapter restores that
layout after the generic CDR boundary decoder has validated the message.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from .ros2_pointcloud import (
    decode_pointcloud2_struct,
    pointcloud2_field_array,
)


LINKER_FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
LINKER_FINGER_TACTILE_SHAPE = (12, 6)
LINKER_HAND_TACTILE_SHAPE = (
    len(LINKER_FINGER_NAMES),
    *LINKER_FINGER_TACTILE_SHAPE,
)



def decode_linker_hand_tactile(value: Mapping[str, Any]) -> np.ndarray:
    """Decode one LinkerHand matrix-touch cell as ``[finger, row, column]``.

    The output shape is ``(5, 12, 6)`` in thumb/index/middle/ring/little order.
    Values remain raw ``uint8`` sensor units; baseline subtraction, polarity,
    gain calibration, dead-taxel masking, and conversion to force are separate
    calibration operations.
    """

    cloud = decode_pointcloud2_struct(value)
    expected_width = int(np.prod(LINKER_HAND_TACTILE_SHAPE))
    if cloud.height != 1 or cloud.width != expected_width:
        raise ValueError(
            "LinkerHand matrix touch must be a 1x360 PointCloud2, got "
            f"{cloud.height}x{cloud.width}"
        )
    matches = [field for field in cloud.fields if field.name == "val"]
    if len(matches) != 1:
        raise ValueError("LinkerHand matrix touch must contain one 'val' field")
    field = matches[0]
    if field.datatype != 2 or field.count != 1:
        raise ValueError(
            "LinkerHand 'val' must be sensor_msgs/PointField.UINT8 with count=1"
        )
    values = pointcloud2_field_array(cloud, "val")
    return values.reshape(LINKER_HAND_TACTILE_SHAPE)


__all__ = [
    "LINKER_FINGER_NAMES",
    "LINKER_FINGER_TACTILE_SHAPE",
    "LINKER_HAND_TACTILE_SHAPE",
    "decode_linker_hand_tactile",
]
