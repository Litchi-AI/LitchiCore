"""Dependency-free decoding for ROS 2 sensor_msgs/PointCloud2 CDR blobs.

Some robot datasets store an entire serialized ROS 2 message in a Parquet
binary column. The decoder here covers the plain CDR representation emitted
by rosbag2 for PointCloud2 and exposes named fields without requiring a ROS
installation. It deliberately does not infer a device-specific taxel layout.
"""

from __future__ import annotations

from dataclasses import dataclass
import struct
from typing import Any, Mapping

import numpy as np


_POINT_FIELD_DTYPES = {
    1: "i1",  # INT8
    2: "u1",  # UINT8
    3: "i2",  # INT16
    4: "u2",  # UINT16
    5: "i4",  # INT32
    6: "u4",  # UINT32
    7: "f4",  # FLOAT32
    8: "f8",  # FLOAT64
}


@dataclass(frozen=True)
class Ros2PointField:
    """One sensor_msgs/PointField entry."""

    name: str
    offset: int
    datatype: int
    count: int


@dataclass(frozen=True)
class Ros2PointCloud2:
    """Decoded metadata and raw point bytes from one PointCloud2 message."""

    stamp_sec: int
    stamp_nanosec: int
    frame_id: str
    height: int
    width: int
    fields: tuple[Ros2PointField, ...]
    is_bigendian: bool
    point_step: int
    row_step: int
    data: bytes
    is_dense: bool

    @property
    def point_count(self) -> int:
        return self.height * self.width


class _CdrReader:
    def __init__(self, payload: bytes) -> None:
        if len(payload) < 4:
            raise ValueError("PointCloud2 CDR payload is shorter than its header")
        representation = int.from_bytes(payload[:2], byteorder="big")
        if representation == 0:
            self.prefix = ">"
        elif representation == 1:
            self.prefix = "<"
        else:
            raise ValueError(
                "unsupported PointCloud2 CDR representation "
                f"0x{representation:04x}; expected plain CDR big/little endian"
            )
        self.payload = payload
        self.offset = 4

    def _align(self, alignment: int) -> None:
        relative = self.offset - 4
        self.offset += (-relative) % alignment

    def _unpack(self, code: str, alignment: int) -> int:
        self._align(alignment)
        size = struct.calcsize(code)
        end = self.offset + size
        if end > len(self.payload):
            raise ValueError("truncated PointCloud2 CDR payload")
        value = struct.unpack_from(self.prefix + code, self.payload, self.offset)[0]
        self.offset = end
        return int(value)

    def int32(self) -> int:
        return self._unpack("i", 4)

    def uint32(self) -> int:
        return self._unpack("I", 4)

    def uint8(self) -> int:
        return self._unpack("B", 1)

    def boolean(self) -> bool:
        value = self.uint8()
        if value not in (0, 1):
            raise ValueError(f"invalid CDR boolean value {value}")
        return bool(value)

    def octets(self, length: int) -> bytes:
        if length < 0 or self.offset + length > len(self.payload):
            raise ValueError("truncated PointCloud2 CDR byte sequence")
        result = self.payload[self.offset : self.offset + length]
        self.offset += length
        return result

    def string(self) -> str:
        length = self.uint32()
        if length == 0:
            raise ValueError("invalid zero-length CDR string")
        encoded = self.octets(length)
        if encoded[-1] != 0:
            raise ValueError("CDR string is missing its null terminator")
        try:
            return encoded[:-1].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("PointCloud2 frame/field name is not UTF-8") from exc


def decode_pointcloud2_cdr(payload: bytes | bytearray | memoryview) -> Ros2PointCloud2:
    """Decode a plain-CDR ROS 2 sensor_msgs/PointCloud2 message.

    The returned data is the message's point-data sequence, not the outer
    serialized CDR blob.
    """

    reader = _CdrReader(bytes(payload))
    stamp_sec = reader.int32()
    stamp_nanosec = reader.uint32()
    frame_id = reader.string()
    height = reader.uint32()
    width = reader.uint32()
    field_count = reader.uint32()
    if field_count > 4096:
        raise ValueError(f"implausible PointCloud2 field count {field_count}")
    fields = []
    for _ in range(field_count):
        name = reader.string()
        offset = reader.uint32()
        datatype = reader.uint8()
        count = reader.uint32()
        if datatype not in _POINT_FIELD_DTYPES:
            raise ValueError(f"unsupported PointField datatype {datatype}")
        if count <= 0:
            raise ValueError(f"PointField {name!r} has non-positive count")
        fields.append(Ros2PointField(name, offset, datatype, count))
    is_bigendian = reader.boolean()
    point_step = reader.uint32()
    row_step = reader.uint32()
    data_length = reader.uint32()
    data = reader.octets(data_length)
    is_dense = reader.boolean()

    if height <= 0 or width <= 0:
        raise ValueError("PointCloud2 dimensions must be positive")
    if point_step <= 0:
        raise ValueError("PointCloud2 point_step must be positive")
    if row_step < width * point_step:
        raise ValueError("PointCloud2 row_step is smaller than one packed row")
    if len(data) < height * row_step:
        raise ValueError("PointCloud2 data is smaller than height * row_step")
    for field in fields:
        dtype = np.dtype(_POINT_FIELD_DTYPES[field.datatype])
        if field.offset + field.count * dtype.itemsize > point_step:
            raise ValueError(f"PointField {field.name!r} exceeds point_step")

    return Ros2PointCloud2(
        stamp_sec=stamp_sec,
        stamp_nanosec=stamp_nanosec,
        frame_id=frame_id,
        height=height,
        width=width,
        fields=tuple(fields),
        is_bigendian=is_bigendian,
        point_step=point_step,
        row_step=row_step,
        data=data,
        is_dense=is_dense,
    )


def decode_pointcloud2_struct(value: Mapping[str, Any]) -> Ros2PointCloud2:
    """Decode and cross-check a LeRobot/Parquet PointCloud2 struct."""

    if value.get("format") != "cdr":
        raise ValueError(f"unsupported point-cloud format {value.get('format')!r}")
    payload = value.get("data")
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise ValueError("point-cloud struct must contain a binary data field")
    cloud = decode_pointcloud2_cdr(payload)
    expected = {
        "height": cloud.height,
        "width": cloud.width,
        "point_count": cloud.point_count,
        "point_step": cloud.point_step,
        "row_step": cloud.row_step,
        "is_dense": cloud.is_dense,
    }
    mismatches = {
        name: (value.get(name), wanted)
        for name, wanted in expected.items()
        if value.get(name) != wanted
    }
    if mismatches:
        details = ", ".join(
            f"{name}={actual!r} (CDR {wanted!r})"
            for name, (actual, wanted) in mismatches.items()
        )
        raise ValueError(f"point-cloud struct metadata disagrees with CDR: {details}")
    return cloud


def pointcloud2_field_array(
    cloud: Ros2PointCloud2,
    name: str,
    *,
    copy: bool = True,
) -> np.ndarray:
    """Return one named field as [height, width, count?] values."""

    matches = [field for field in cloud.fields if field.name == name]
    if not matches:
        raise KeyError(name)
    if len(matches) > 1:
        raise ValueError(f"PointCloud2 contains duplicate field name {name!r}")
    field = matches[0]
    byte_order = ">" if cloud.is_bigendian else "<"
    dtype = np.dtype(byte_order + _POINT_FIELD_DTYPES[field.datatype])
    if field.count == 1:
        shape = (cloud.height, cloud.width)
        strides = (cloud.row_step, cloud.point_step)
    else:
        shape = (cloud.height, cloud.width, field.count)
        strides = (cloud.row_step, cloud.point_step, dtype.itemsize)
    result = np.ndarray(
        shape=shape,
        dtype=dtype,
        buffer=cloud.data,
        offset=field.offset,
        strides=strides,
    )
    return np.array(result, copy=True) if copy else result


__all__ = [
    "Ros2PointCloud2",
    "Ros2PointField",
    "decode_pointcloud2_cdr",
    "decode_pointcloud2_struct",
    "pointcloud2_field_array",
]
