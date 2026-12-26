"""Host-side launcher for the Isaac Lab OVRTX worker subprocess."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
import sys

from .bundle import SCHEMA_ID, load_bundle
from .lighting import resolve_lighting


@dataclass(frozen=True)
class OVRTXLaunchResult:
    """Completed external replay process."""

    output_dir: Path
    command: tuple[str, ...]
    returncode: int


def _resolve_runtime(
    *,
    isaaclab_root: str | Path | None,
    python: str | Path | None,
) -> tuple[Path, Path]:
    isaaclab_root = isaaclab_root or os.environ.get("ISAACLAB_ROOT")
    if isaaclab_root is not None:
        root = Path(isaaclab_root).expanduser().resolve()
        if not (root / "source" / "isaaclab").is_dir():
            raise FileNotFoundError(f"not an Isaac Lab source checkout: {root}")
        default_python = root / ".venv" / "bin" / "python"
    else:
        # The managed ovrtx group installs Isaac Lab into LitchiSim's own venv.
        root = Path.cwd()
        default_python = Path(sys.executable)
    # Keep the venv entry point: resolving its symlink selects base Python.
    python_path = Path(python or default_python).expanduser().absolute()
    if not python_path.is_file():
        raise FileNotFoundError(f"OVRTX Python does not exist: {python_path}")
    return root, python_path


def render_bundle(
    bundle: str | Path,
    output_dir: str | Path,
    *,
    isaaclab_root: str | Path | None = None,
    python: str | Path | None = None,
    camera: str | None = None,
    device: str = "cuda:0",
    frame_range: tuple[int, int | None] | None = None,
    warmup_frames: int = 10,
    write_png: bool = True,
    lighting_preset: str = "neutral_studio_v1",
    key_intensity: float | None = None,
    key_angle_deg: float | None = None,
    ambient_intensity: float | None = None,
    background_rgb: tuple[float, float, float] | None = None,
) -> OVRTXLaunchResult:
    """Validate a bundle and render it in an external Isaac Lab process."""

    manifest, bundle_dir = load_bundle(bundle)
    if manifest["schema"] != SCHEMA_ID:
        raise ValueError(
            f"the Isaac Lab worker renders {SCHEMA_ID} only; render per-frame "
            "textures with litchisim.render.ovrtx.render_bundle_usd"
        )
    root, python_path = _resolve_runtime(
        isaaclab_root=isaaclab_root,
        python=python,
    )
    output = Path(output_dir).expanduser().resolve()
    lighting = resolve_lighting(
        lighting_preset,
        key_intensity=key_intensity,
        key_angle_deg=key_angle_deg,
        ambient_intensity=ambient_intensity,
        background_rgb=background_rgb,
    )
    worker = Path(__file__).with_name("worker.py").resolve()
    command = [
        str(python_path),
        str(worker),
        "--bundle",
        str(bundle_dir),
        "--output",
        str(output),
        "--camera",
        camera or str(manifest["default_camera"]),
        "--device",
        device,
        "--warmup-frames",
        str(int(warmup_frames)),
        "--lighting-preset",
        lighting.preset,
        "--key-intensity",
        str(lighting.key_intensity),
        "--key-angle-deg",
        str(lighting.key_angle_deg),
        "--ambient-intensity",
        str(lighting.ambient_intensity),
        "--color-temperature-k",
        str(lighting.color_temperature_k or 0.0),
        "--dome-visible-in-primary-ray",
        "true" if lighting.dome_visible_in_primary_ray else "false",
    ]
    if lighting.background_rgb is not None:
        command.extend(
            (
                "--background-rgb",
                ",".join(str(value) for value in lighting.background_rgb),
            )
        )
    if frame_range is not None:
        start, end = frame_range
        command.extend(("--start", str(start)))
        if end is not None:
            command.extend(("--end", str(end)))
    if not write_png:
        command.append("--no-png")
    try:
        completed = subprocess.run(command, cwd=root, check=True)
    except subprocess.CalledProcessError as exc:
        raise OSError(
            f"Isaac Lab OVRTX worker exited with status {exc.returncode}"
        ) from exc
    return OVRTXLaunchResult(output, tuple(command), completed.returncode)
