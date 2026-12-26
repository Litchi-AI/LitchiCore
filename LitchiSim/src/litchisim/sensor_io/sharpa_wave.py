"""Reader and unloaded calibration for native Sharpa Wave optical captures.

The temporary hardware capture format stores one asynchronous optical frame
per finger.  Raw camera rasters and SDK deformation rasters deliberately remain
separate here: the current hardware emits 240-by-320 raw images and 240-by-240
deformation images, and their pixel-coordinate mapping is not declared by the
capture metadata.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path, PurePosixPath
from typing import Any, Literal
import zipfile

import numpy as np


SHARPA_WAVE_CAPTURE_FORMAT = "litchi_temp_capture_v1"
SHARPA_WAVE_FINGER_NAMES = ("thumb", "index", "middle", "ring", "pinky")
SHARPA_WAVE_RAW_SHAPE = (240, 320)
SHARPA_WAVE_DEFORMATION_SHAPE = (240, 240)


@dataclass(frozen=True, slots=True)
class SharpaWaveFingerFrames:
    """References and clocks for one physical finger in one recording."""

    finger: str
    sample_indices: np.ndarray
    control_elapsed_s: np.ndarray
    hand_timestamps_s: np.ndarray
    sensor_timestamps_s: np.ndarray
    frame_indices: np.ndarray
    wrench_native: np.ndarray
    raw_paths: tuple[str, ...]
    deformation_paths: tuple[str, ...]

    def positions_before(self, elapsed_s: float) -> np.ndarray:
        """Return explicit frame positions before a caller-chosen event time."""

        if not np.isfinite(elapsed_s):
            raise ValueError("elapsed_s must be finite")
        return np.flatnonzero(self.control_elapsed_s < float(elapsed_s))


@dataclass(frozen=True, slots=True)
class SharpaWaveCapture:
    """One validated recording held inside a capture zip."""

    archive_path: Path
    recording_name: str
    metadata: dict[str, Any]
    samples: tuple[dict[str, Any], ...]
    fingers: dict[str, SharpaWaveFingerFrames]

    def load_images(
        self,
        finger: str,
        *,
        kind: Literal["raw", "deformation"],
        positions: Sequence[int] | np.ndarray | None = None,
    ) -> np.ndarray:
        """Load selected frames, preserving the physical finger clock order."""

        if finger not in self.fingers:
            raise KeyError(f"recording has no tactile frames for finger {finger!r}")
        frames = self.fingers[finger]
        paths = frames.raw_paths if kind == "raw" else frames.deformation_paths
        expected_shape = (
            SHARPA_WAVE_RAW_SHAPE
            if kind == "raw"
            else SHARPA_WAVE_DEFORMATION_SHAPE
        )
        selected = _validate_positions(positions, len(paths))
        images: list[np.ndarray] = []
        with zipfile.ZipFile(self.archive_path) as archive:
            names = set(archive.namelist())
            for position in selected:
                member = _recording_member(self.recording_name, paths[int(position)])
                if member not in names:
                    raise ValueError(f"capture references missing image {member!r}")
                image = _decode_pgm(archive.read(member))
                if image.shape != expected_shape:
                    raise ValueError(
                        f"{kind} image {member!r} has shape {image.shape}; "
                        f"expected {expected_shape}"
                    )
                images.append(image)
        if not images:
            raise ValueError("at least one image position is required")
        return np.stack(images, axis=0)


@dataclass(frozen=True, slots=True)
class SharpaWaveOpticalSequence:
    """Baseline-corrected SDK deformation values for one physical finger."""

    finger: str
    sample_indices: np.ndarray
    control_elapsed_s: np.ndarray
    hand_timestamps_s: np.ndarray
    sensor_timestamps_s: np.ndarray
    frame_indices: np.ndarray
    wrench_native: np.ndarray
    contact_signal: np.ndarray
    valid_mask: np.ndarray


@dataclass(frozen=True, slots=True)
class SharpaWaveOpticalCalibration:
    """Explicit unloaded-frame calibration in SDK deformation-count space."""

    baseline: np.ndarray
    noise_sigma: np.ndarray
    valid_mask: np.ndarray
    noise_multiplier: float = 3.0

    @classmethod
    def from_unloaded_frames(
        cls,
        frames: Any,
        *,
        valid_mask: Any | None = None,
        noise_multiplier: float = 3.0,
    ) -> "SharpaWaveOpticalCalibration":
        values = _validate_deformation_frames(frames, name="unloaded frames")
        if values.shape[0] < 2:
            raise ValueError("at least two explicit unloaded frames are required")
        if not np.isfinite(noise_multiplier) or noise_multiplier < 0.0:
            raise ValueError("noise_multiplier must be finite and nonnegative")
        baseline = np.median(values, axis=0).astype(np.float32)
        mad = np.median(np.abs(values - baseline[None, ...]), axis=0)
        sigma = (1.4826 * mad).astype(np.float32)
        mask = _validate_static_mask(valid_mask)
        return cls(baseline, sigma, mask, float(noise_multiplier))

    def apply(
        self,
        capture: SharpaWaveCapture,
        finger: str,
        *,
        positions: Sequence[int] | np.ndarray | None = None,
        reject_saturated: bool = True,
    ) -> SharpaWaveOpticalSequence:
        """Apply a fixed per-finger baseline without inferring unloaded periods."""

        if finger not in capture.fingers:
            raise KeyError(f"recording has no tactile frames for finger {finger!r}")
        references = capture.fingers[finger]
        selected = _validate_positions(positions, len(references.raw_paths))
        frames = capture.load_images(
            finger, kind="deformation", positions=selected
        ).astype(np.float32)
        baseline = np.asarray(self.baseline, dtype=np.float32)
        sigma = np.asarray(self.noise_sigma, dtype=np.float32)
        static_valid = _validate_static_mask(self.valid_mask)
        if baseline.shape != SHARPA_WAVE_DEFORMATION_SHAPE:
            raise ValueError("calibration baseline has the wrong deformation shape")
        if sigma.shape != SHARPA_WAVE_DEFORMATION_SHAPE or np.any(sigma < 0.0):
            raise ValueError("calibration noise_sigma has the wrong shape or sign")
        floor = float(self.noise_multiplier) * sigma
        signal = np.clip(
            frames - baseline[None, ...] - floor[None, ...], 0.0, 255.0
        ).astype(np.float32)
        valid = np.broadcast_to(static_valid, signal.shape).copy()
        if reject_saturated:
            valid &= frames < 255.0
        if not np.any(valid):
            raise ValueError("calibrated sequence contains no valid pixels")
        return SharpaWaveOpticalSequence(
            finger=finger,
            sample_indices=references.sample_indices[selected].copy(),
            control_elapsed_s=references.control_elapsed_s[selected].copy(),
            hand_timestamps_s=references.hand_timestamps_s[selected].copy(),
            sensor_timestamps_s=references.sensor_timestamps_s[selected].copy(),
            frame_indices=references.frame_indices[selected].copy(),
            wrench_native=references.wrench_native[selected].copy(),
            contact_signal=signal,
            valid_mask=valid,
        )


def list_sharpa_wave_recordings(path: str | Path) -> tuple[str, ...]:
    """List capture roots with both metadata and sample streams."""

    archive_path = Path(path).expanduser().resolve()
    with zipfile.ZipFile(archive_path) as archive:
        names = set(archive.namelist())
    roots = sorted(
        PurePosixPath(name).parent.as_posix()
        for name in names
        if PurePosixPath(name).name == "metadata.json"
        and PurePosixPath(name).parent != PurePosixPath(".")
    )
    return tuple(
        root for root in roots if f"{root}/samples.jsonl" in names
    )


def load_sharpa_wave_capture(
    path: str | Path,
    recording_name: str | None = None,
) -> SharpaWaveCapture:
    """Load one native optical recording and validate clocks and references."""

    archive_path = Path(path).expanduser().resolve()
    recordings = list_sharpa_wave_recordings(archive_path)
    if recording_name is None:
        if len(recordings) != 1:
            raise ValueError(
                "recording_name is required when an archive contains "
                f"{len(recordings)} recordings"
            )
        recording_name = recordings[0]
    if recording_name not in recordings:
        raise ValueError(
            f"unknown recording {recording_name!r}; available={recordings}"
        )
    root = _safe_relative_path(recording_name, name="recording_name")
    with zipfile.ZipFile(archive_path) as archive:
        metadata = json.loads(archive.read(f"{root}/metadata.json"))
        lines = archive.read(f"{root}/samples.jsonl").decode("utf-8").splitlines()
        names = set(archive.namelist())
    if metadata.get("format") != SHARPA_WAVE_CAPTURE_FORMAT:
        raise ValueError(
            "unsupported capture format: "
            f"{metadata.get('format')!r}"
        )
    left = metadata.get("devices", {}).get("left_sharpa", {})
    if left.get("joint_schema") != "sharpa_wave_22_v1" or not left.get("tactile"):
        raise ValueError("capture does not declare tactile Sharpa Wave 22 hardware")
    samples = tuple(json.loads(line) for line in lines if line.strip())
    if not samples:
        raise ValueError("capture sample stream is empty")
    sample_indices = np.asarray(
        [sample.get("sample_index") for sample in samples], dtype=np.int64
    )
    elapsed = np.asarray(
        [sample.get("elapsed_s") for sample in samples], dtype=np.float64
    )
    if (
        not np.isfinite(elapsed).all()
        or np.any(np.diff(sample_indices) <= 0)
        or np.any(np.diff(elapsed) <= 0.0)
    ):
        raise ValueError("sample indices and elapsed times must strictly increase")

    fingers: dict[str, SharpaWaveFingerFrames] = {}
    for finger in SHARPA_WAVE_FINGER_NAMES:
        rows: list[tuple[int, float, float, dict[str, Any]]] = []
        for sample in samples:
            hand = sample.get("left_sharpa", {})
            tactile = hand.get("tactile", {})
            value = tactile.get(finger)
            if value is not None:
                rows.append(
                    (
                        int(sample["sample_index"]),
                        float(sample["elapsed_s"]),
                        float(hand["device_timestamp_s"]),
                        value,
                    )
                )
        if not rows:
            continue
        raw_paths = tuple(
            _safe_relative_path(row[3]["raw"], name="raw image path")
            for row in rows
        )
        deformation_paths = tuple(
            _safe_relative_path(
                row[3]["deformation"], name="deformation image path"
            )
            for row in rows
        )
        for relative in (*raw_paths, *deformation_paths):
            member = _recording_member(root, relative)
            if member not in names:
                raise ValueError(f"capture references missing image {member!r}")
        sensor_timestamps = np.asarray(
            [row[3]["timestamp_s"] for row in rows], dtype=np.float64
        )
        frame_indices = np.asarray(
            [row[3]["frame_index"] for row in rows], dtype=np.int64
        )
        wrench = np.asarray([row[3]["wrench"] for row in rows], dtype=np.float32)
        if (
            wrench.shape != (len(rows), 6)
            or not np.isfinite(wrench).all()
            or not np.isfinite(sensor_timestamps).all()
            or np.any(np.diff(sensor_timestamps) <= 0.0)
            or np.any(np.diff(frame_indices) <= 0)
        ):
            raise ValueError(f"invalid {finger} tactile frame clocks or wrench")
        fingers[finger] = SharpaWaveFingerFrames(
            finger=finger,
            sample_indices=np.asarray([row[0] for row in rows], dtype=np.int64),
            control_elapsed_s=np.asarray([row[1] for row in rows], dtype=np.float64),
            hand_timestamps_s=np.asarray([row[2] for row in rows], dtype=np.float64),
            sensor_timestamps_s=sensor_timestamps,
            frame_indices=frame_indices,
            wrench_native=wrench,
            raw_paths=raw_paths,
            deformation_paths=deformation_paths,
        )
    if not fingers:
        raise ValueError("capture contains no left Sharpa tactile frames")
    return SharpaWaveCapture(
        archive_path=archive_path,
        recording_name=root,
        metadata=metadata,
        samples=samples,
        fingers=fingers,
    )


def _validate_deformation_frames(frames: Any, *, name: str) -> np.ndarray:
    values = np.asarray(frames)
    if values.ndim != 3 or values.shape[1:] != SHARPA_WAVE_DEFORMATION_SHAPE:
        raise ValueError(f"{name} must have shape [T, 240, 240]")
    if values.shape[0] == 0 or not np.isfinite(values).all():
        raise ValueError(f"{name} must be nonempty and finite")
    if np.any(values < 0) or np.any(values > 255):
        raise ValueError(f"{name} must stay in the uint8 image range")
    return values.astype(np.float32, copy=False)


def _validate_static_mask(mask: Any | None) -> np.ndarray:
    if mask is None:
        return np.ones(SHARPA_WAVE_DEFORMATION_SHAPE, dtype=bool)
    value = np.asarray(mask, dtype=bool)
    if value.shape != SHARPA_WAVE_DEFORMATION_SHAPE:
        raise ValueError("valid mask must have shape [240, 240]")
    if not np.any(value):
        raise ValueError("valid mask must contain at least one pixel")
    return value.copy()


def _validate_positions(
    positions: Sequence[int] | np.ndarray | None,
    length: int,
) -> np.ndarray:
    if positions is None:
        return np.arange(length, dtype=np.int64)
    selected = np.asarray(tuple(positions), dtype=np.int64)
    if selected.ndim != 1 or selected.size == 0:
        raise ValueError("positions must be a nonempty one-dimensional sequence")
    if np.any(selected < 0) or np.any(selected >= length):
        raise IndexError("image position is outside the finger sequence")
    if np.any(np.diff(selected) <= 0):
        raise ValueError("positions must strictly increase without duplicates")
    return selected


def _safe_relative_path(value: str, *, name: str) -> str:
    path = PurePosixPath(str(value))
    if path.is_absolute() or ".." in path.parts or path == PurePosixPath("."):
        raise ValueError(f"{name} must be a safe relative POSIX path")
    return path.as_posix()


def _recording_member(recording_name: str, relative: str) -> str:
    recording = _safe_relative_path(recording_name, name="recording name")
    member = _safe_relative_path(relative, name="image path")
    return f"{recording}/{member}"


def _decode_pgm(data: bytes) -> np.ndarray:
    """Decode the capture's binary, 8-bit P5 PGM without an image dependency."""

    tokens: list[bytes] = []
    offset = 0
    while len(tokens) < 4:
        while offset < len(data) and data[offset] in b" \t\r\n":
            offset += 1
        if offset < len(data) and data[offset] == ord("#"):
            newline = data.find(b"\n", offset)
            if newline < 0:
                raise ValueError("truncated PGM comment")
            offset = newline + 1
            continue
        start = offset
        while offset < len(data) and data[offset] not in b" \t\r\n":
            offset += 1
        if start == offset:
            raise ValueError("truncated PGM header")
        tokens.append(data[start:offset])
    if tokens[0] != b"P5":
        raise ValueError("only binary P5 PGM images are supported")
    try:
        width, height, maximum = (int(token) for token in tokens[1:])
    except ValueError as exc:
        raise ValueError("invalid PGM dimensions") from exc
    if width <= 0 or height <= 0 or maximum != 255:
        raise ValueError("PGM must be nonempty 8-bit data")
    if offset >= len(data) or data[offset] not in b" \t\r\n":
        raise ValueError("PGM header is missing its raster delimiter")
    if data[offset : offset + 2] == b"\r\n":
        offset += 2
    else:
        offset += 1
    pixels = data[offset:]
    if len(pixels) != width * height:
        raise ValueError("PGM raster length does not match its dimensions")
    return np.frombuffer(pixels, dtype=np.uint8).reshape(height, width).copy()


__all__ = [
    "SHARPA_WAVE_CAPTURE_FORMAT",
    "SHARPA_WAVE_DEFORMATION_SHAPE",
    "SHARPA_WAVE_FINGER_NAMES",
    "SHARPA_WAVE_RAW_SHAPE",
    "SharpaWaveCapture",
    "SharpaWaveFingerFrames",
    "SharpaWaveOpticalCalibration",
    "SharpaWaveOpticalSequence",
    "list_sharpa_wave_recordings",
    "load_sharpa_wave_capture",
]
