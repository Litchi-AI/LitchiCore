"""Synchronized HDF5 episode recording for cherry-tomato harvesting."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Mapping

from loguru import logger
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.training import (
    CameraSpec,
    Episode,
    EpisodeFrame,
    EpisodeFrames,
    EpisodeMetadata,
)


DATASET_SCHEMA = "litchisim.cherry_tomato_pick.dataset/v1"


def next_episode_path(path: str | Path) -> Path:
    """Return the next numbered path after existing matching episodes."""

    requested = Path(path).expanduser()
    match = re.fullmatch(r"(.*?)(\d+)", requested.stem)
    if match is None:
        if not requested.exists():
            return requested
        prefix = f"{requested.stem}_"
        first_index = 1
        width = 6
    else:
        prefix, digits = match.groups()
        first_index = int(digits)
        width = len(digits)
    filename_pattern = re.compile(
        rf"{re.escape(prefix)}(\d+){re.escape(requested.suffix)}"
    )
    highest_index = first_index - 1
    if requested.parent.exists():
        for existing in requested.parent.iterdir():
            existing_match = filename_pattern.fullmatch(existing.name)
            if existing_match is not None:
                highest_index = max(highest_index, int(existing_match.group(1)))
    index = max(first_index, highest_index + 1)
    return requested.with_name(f"{prefix}{index:0{width}d}{requested.suffix}")


def world_from_pose(
    position: np.ndarray,
    quaternion_xyzw: np.ndarray,
) -> np.ndarray:
    """Return a homogeneous world-from-local transform from an ``xyzw`` pose."""

    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = Rotation.from_quat(
        np.asarray(quaternion_xyzw, dtype=np.float64)
    ).as_matrix()
    result[:3, 3] = np.asarray(position, dtype=np.float64)
    return result


class CherryTomatoEpisodeRecorder:
    """Collect synchronized samples and atomically write one HDF5 episode."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        seed: int,
        object_ids: tuple[str, ...],
        cameras: Mapping[str, CameraSpec],
        metadata: Mapping[str, Any],
        overwrite: bool = False,
        auto_increment: bool = True,
    ) -> None:
        requested_path = Path(output_path).expanduser()
        if requested_path.suffix.lower() not in {".h5", ".hdf5"}:
            raise ValueError("recording.output_path must end in .h5 or .hdf5")
        self.output_path = requested_path
        if not overwrite and auto_increment:
            self.output_path = next_episode_path(requested_path)
            if self.output_path != requested_path:
                logger.info(
                    "existing episode sequence found; recording next as {}",
                    self.output_path,
                )
        elif requested_path.exists() and not overwrite:
            raise FileExistsError(
                f"episode already exists: {requested_path}; enable "
                "recording.auto_increment, choose another "
                "recording.output_path, or set recording.overwrite=true"
            )
        self.seed = int(seed)
        self.object_ids = tuple(object_ids)
        self.cameras = dict(cameras)
        self.metadata = dict(metadata)
        self._frames: list[EpisodeFrame] = []
        self._actions: list[np.ndarray] = []
        self._terminated: list[bool] = []
        self._truncated: list[bool] = []
        self._capture_finished = False
        self._saved = False

    @property
    def frame_count(self) -> int:
        return len(self._frames)

    @property
    def capture_finished(self) -> bool:
        return self._capture_finished

    def append(
        self,
        frame: EpisodeFrame,
        *,
        transition_action: np.ndarray | None = None,
        terminated: bool = False,
    ) -> bool:
        """Append one observation and the action that led to it.

        The first frame has no preceding action. Every later frame must provide
        one transition action, preserving the episode schema's ``T`` state and
        ``T-1`` action alignment.
        """

        if self._saved:
            raise RuntimeError("cannot append after the episode was saved")
        if self._capture_finished:
            return False
        if self._frames:
            if transition_action is None:
                raise ValueError("non-initial episode frames require an action")
            self._actions.append(
                np.asarray(transition_action, dtype=np.float32).copy()
            )
            self._terminated.append(bool(terminated))
            self._truncated.append(False)
        elif transition_action is not None:
            raise ValueError("the initial episode frame cannot have an action")
        self._frames.append(frame)
        self._capture_finished = bool(terminated and len(self._frames) > 1)
        return True

    @staticmethod
    def _stack_optional(
        frames: list[EpisodeFrame], name: str
    ) -> np.ndarray | None:
        values = [getattr(frame, name) for frame in frames]
        if all(value is None for value in values):
            return None
        if any(value is None for value in values):
            raise ValueError(f"episode field {name!r} must be present consistently")
        return np.stack(values, axis=0)

    def _build(self) -> Episode:
        if not self._frames:
            raise RuntimeError("cannot build an episode without frames")
        image_names = set(self._frames[0].images)
        extra_names = set(self._frames[0].extra)
        for frame in self._frames[1:]:
            if set(frame.images) != image_names:
                raise ValueError("camera image streams changed during recording")
            if set(frame.extra) != extra_names:
                raise ValueError("extra fields changed during recording")

        if self._truncated and not any(self._terminated):
            self._truncated[-1] = True
        frames = EpisodeFrames(
            times=np.asarray([frame.time for frame in self._frames]),
            images={
                name: np.stack(
                    [frame.images[name] for frame in self._frames], axis=0
                )
                for name in sorted(image_names)
            },
            joint_pos=self._stack_optional(self._frames, "joint_pos"),
            joint_vel=self._stack_optional(self._frames, "joint_vel"),
            ee_pose=self._stack_optional(self._frames, "ee_pose"),
            gripper=self._stack_optional(self._frames, "gripper"),
            action=(
                np.stack(self._actions, axis=0) if self._actions else None
            ),
            terminated=(
                np.asarray(self._terminated, dtype=bool)
                if self._terminated
                else None
            ),
            truncated=(
                np.asarray(self._truncated, dtype=bool)
                if self._truncated
                else None
            ),
            extra={
                name: np.stack(
                    [frame.extra[name] for frame in self._frames], axis=0
                )
                for name in sorted(extra_names)
            },
        )
        metadata = dict(self.metadata)
        metadata.update(
            {
                "dataset_schema": DATASET_SCHEMA,
                "output_filename": self.output_path.name,
                "frame_count": frames.frame_count,
                "transition_count": frames.transition_count,
                "terminated": bool(
                    frames.terminated is not None and frames.terminated.any()
                ),
                "truncated": bool(
                    frames.truncated is not None and frames.truncated.any()
                ),
            }
        )
        return Episode(
            metadata=EpisodeMetadata(
                task_name="cherry_tomato_pick",
                seed=self.seed,
                object_ids=self.object_ids,
                extra=metadata,
            ),
            cameras=self.cameras,
            frames=frames,
        )

    def close(self) -> Path | None:
        """Write the episode once; partial runs are marked truncated."""

        if self._saved:
            return self.output_path
        if not self._frames:
            logger.warning(
                "cherry-tomato recorder captured no frames; not writing {}",
                self.output_path,
            )
            return None
        episode = self._build()
        result = episode.save(self.output_path)
        self._saved = True
        logger.info(
            "wrote cherry-tomato episode: {} frames, {} transitions -> {}",
            episode.frames.frame_count,
            episode.frames.transition_count,
            result,
        )
        return result


__all__ = [
    "CherryTomatoEpisodeRecorder",
    "DATASET_SCHEMA",
    "next_episode_path",
    "world_from_pose",
]
