"""One-time, hash-checked conversion of the authored banana scene to metres."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess


RAW_SHA256 = "cd7776a41a892f0a02897929c45c4084ac9be3748114d22f28c7a9396ac77d69"
PANDA_SOURCE_SCALE = 0.4642478
GLOBAL_SCALE = 1.0 / PANDA_SOURCE_SCALE


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class MetricScene:
    path: Path
    raw_path: Path
    raw_sha256: str
    metric_sha256: str
    qa_path: Path
    scale: float = GLOBAL_SCALE

    @property
    def qa(self) -> dict:
        return json.loads(self.qa_path.read_text(encoding="utf-8"))

    def verify_identity(self) -> None:
        if _sha256(self.raw_path) != self.raw_sha256:
            raise ValueError("source SHA changed after metric conversion")
        if _sha256(self.path) != self.metric_sha256:
            raise ValueError("metric SHA changed after metric conversion")


def build_metric_scene(raw_source: Path, *, output: Path, blender: Path) -> MetricScene:
    """Create a new metric .blend; never modify or overwrite the raw source."""
    raw_source = Path(raw_source).resolve()
    output = Path(output).resolve()
    blender = Path(blender).resolve()
    if _sha256(raw_source) != RAW_SHA256:
        raise ValueError("source SHA does not match the audited peel_banana.blend")
    if output.suffix.lower() != ".blend" or output == raw_source:
        raise ValueError("metric output must be a distinct .blend path")
    if output.exists():
        raise FileExistsError(output)
    if not blender.is_file():
        raise FileNotFoundError(blender)
    output.parent.mkdir(parents=True, exist_ok=True)
    qa_path = output.with_name(output.stem + "_qa.json")
    if qa_path.exists():
        raise FileExistsError(qa_path)
    worker = Path(__file__).with_name("_metric_worker.py")
    command = [str(blender), "--background", "--factory-startup", "--disable-autoexec",
               "--python-exit-code", "1", "--python", str(worker), "--",
               str(raw_source), str(output), str(qa_path), RAW_SHA256]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode or not output.is_file() or not qa_path.is_file():
        raise RuntimeError(f"metric Blender conversion failed ({result.returncode}):\n"
                           f"{(result.stdout + result.stderr)[-6000:]}")
    qa = json.loads(qa_path.read_text(encoding="utf-8"))
    identity = qa.get("banana_mesh_identity", {})
    if (qa.get("frame_count") != 375 or qa.get("source_sha256") != RAW_SHA256
            or max(qa.get("max_position_error_m", {}).values(), default=float("inf")) >= 1e-6
            or max(qa.get("max_shape_key_error", {}).values(), default=float("inf")) != 0
            or set(identity) != {"xiangjiaopi", "xiangjiaopi.001"}
            or any(item.get("before") != item.get("after") for item in identity.values())):
        raise ValueError("metric scene failed the all-frame geometry gate")
    scene = MetricScene(output, raw_source, RAW_SHA256, _sha256(output), qa_path)
    scene.verify_identity()
    return scene
