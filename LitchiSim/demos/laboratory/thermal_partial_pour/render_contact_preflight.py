"""OVRTX-only capture/replay for the dry articulated contact preflight.

Capture contains measured rigid-body poses, never a fabricated liquid surface.
It is a geometry/contact review artifact, not a calibrated policy observation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

from litchisim.engine.frontend.ovrtx import OVRTXCaptureFrontend
from litchisim.render.ovrtx.launcher import OVRTXLaunchResult, render_bundle


class ContactCapture(OVRTXCaptureFrontend):
    """Reject unsupported content instead of silently dropping task geometry."""

    def add_particles(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "Dry contact capture cannot render water: OVRTX bundle v1 has no "
            "particle support. A pouring rollout requires a liquid render path."
        )

    def update_particles(self, *args: Any, **kwargs: Any) -> None:
        self.add_particles(*args, **kwargs)

    def add_lines(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("OVRTX contact capture requires triangle meshes")

    def update_lines(self, *args: Any, **kwargs: Any) -> None:
        self.add_lines(*args, **kwargs)

    def add_plane(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError("Register a finite triangle mesh for the table")

    def update_mesh(self, *args: Any, **kwargs: Any) -> None:
        raise NotImplementedError(
            "OVRTX bundle v1 captures rigid poses, not changing mesh vertices"
        )


def create_capture(
    bundle_path: str | Path,
    *,
    fps: float = 60.0,
    camera: dict[str, Any] | None = None,
    rig: Any | None = None,
) -> ContactCapture:
    """Create a strict fixed-topology frontend for register/snapshot/frame/close."""
    import math

    if not math.isfinite(fps) or fps <= 0.0:
        raise ValueError("capture fps must be positive and finite")
    view: dict[str, Any] = {
        "name": "contact_review",
        "position": (1.4, -1.1, 1.2),
        "look_target": (0.5, 0.0, 0.5),
        "width": 960,
        "height": 720,
        "vertical_fov_deg": 45.0,
        "clipping_range_m": (0.01, 10.0),
    }
    view.update(camera or {})
    if camera is not None and rig is not None:
        raise ValueError("choose the shared fixed rig or an explicit spectator camera")
    if camera is None:
        from .camera_rig import FixedCameraRig
        rig = rig or FixedCameraRig()
    capture = ContactCapture(
        bundle_path,
        default_camera="rgb" if rig is not None else None,
        fallback_camera=view if rig is None else None,
        meta={
            "demo": "thermal_partial_pour_contact_preflight",
            "fps": float(fps),
            "review_scope": "dry_rigid_geometry_and_contact",
            "liquid_rendered": False,
            "policy_observation": False,
            "camera_calibrated_to_real": False,
            "shared_policy_camera_rig": rig is not None,
            "physics_validation": "consult the separate contact preflight report",
        },
    )
    if rig is not None:
        rig.register_capture(capture)
    return capture


def inspect_runtime(python: str | Path | None = None) -> dict[str, Any]:
    """Probe installed modules without importing graphics or modifying a venv."""
    executable = Path(python or sys.executable).expanduser().absolute()
    if not executable.is_file():
        raise FileNotFoundError(f"OVRTX Python does not exist: {executable}")
    probe = (
        "import importlib.util,json,sys; "
        "names=('isaaclab','isaaclab_newton','isaaclab_ov','ovrtx',"
        "'pxr','h5py','numpy','PIL','torch'); "
        "print(json.dumps({'python':sys.executable,"
        "'version':list(sys.version_info[:3]),"
        "'missing':[n for n in names if importlib.util.find_spec(n) is None]}))"
    )
    result = subprocess.run(
        [str(executable), "-c", probe],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        raise RuntimeError(f"OVRTX interpreter probe failed: {result.stderr.strip()}")
    runtime = json.loads(result.stdout)
    runtime["available"] = runtime["version"][:2] == [3, 12] and not runtime["missing"]
    return runtime


def render_capture(
    bundle_path: str | Path,
    out: str | Path,
    *,
    python: str | Path | None = None,
    frame_range: tuple[int, int | None] | None = None,
    device: str = "cuda:0",
) -> OVRTXLaunchResult:
    """Replay through the existing isolated OVRTX worker; never select a fallback."""
    runtime = inspect_runtime(python)
    if not runtime["available"]:
        raise RuntimeError(
            "OVRTX replay unavailable in " + runtime["python"]
            + ": requires Python 3.12 and the managed ovrtx group; "
            + "missing=" + ",".join(runtime["missing"])
            + ". The captured bundle is preserved; no alternate renderer was run. "
            + "Select an already prepared interpreter with --python."
        )
    return render_bundle(
        bundle_path, out, python=runtime["python"],
        frame_range=frame_range, device=device,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--python", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    args = parser.parse_args()
    render_capture(
        args.bundle, args.out, python=args.python, device=args.device,
        frame_range=(args.start, args.end),
    )


if __name__ == "__main__":
    main()
