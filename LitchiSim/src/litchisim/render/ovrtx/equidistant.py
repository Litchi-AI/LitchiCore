"""Equidistant projection for 4:3 head cameras, in 400 x 300 reference pixels."""

import math
import subprocess
from dataclasses import dataclass

from imageio_ffmpeg import get_ffmpeg_exe
from pxr import UsdGeom


@dataclass(frozen=True)
class EquidistantLens:
    """Capture a wider pinhole frustum and resample it at constant angle per pixel."""

    focal: float
    overscan: float

    def __post_init__(self):
        corner = math.atan2(250, self.overscan)
        if min(self.focal, self.overscan) <= 0 or 250 / self.focal > corner:
            raise ValueError("The capture must contain the corner ray of the sensor")

    def apply(self, stage):
        camera = UsdGeom.Camera.Get(stage, "/World/ReleaseCamera")
        aperture = camera.GetHorizontalApertureAttr().Get()
        camera.GetFocalLengthAttr().Set(aperture * self.overscan / 400)

    def capture_width(self, width):
        # Match centre resolution to within one block of eight pixels.
        return math.ceil(width * self.focal / self.overscan / 8) * 8

    def develop(self, source, target, width, height):
        """Trace the same rays into a 4:3 sensor without changing frame times."""
        target.parent.mkdir(parents=True, exist_ok=True)
        projection = (
            "v360=input=flat:output=fisheye:interp=lanczos"
            f":ih_fov={math.degrees(2 * math.atan(200 / self.overscan))}"
            f":iv_fov={math.degrees(2 * math.atan(150 / self.overscan))}"
            f":h_fov={math.degrees(400 / self.focal)}:v_fov={math.degrees(300 / self.focal)}"
            f":w={width}:h={height}"
        )
        subprocess.run(
            [
                get_ffmpeg_exe(),
                "-loglevel",
                "error",
                "-y",
                "-nostdin",
                "-i",
                str(source),
                "-vf",
                projection,
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "8",
                "-crf",
                "16",
                "-g",
                "25",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(target),
            ],
            check=True,
        )
        return target
