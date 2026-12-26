"""Explicit-path Blender operations, each executed in its own child process."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from numbers import Integral
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory, gettempdir
from typing import Literal

from .data import Frames, SceneData, load_data, normalize_frames, save_data, select_frames
from .binding import SceneBinding
from .data import MeshUpdates, load_payload, save_payload
from .motion import MotionData, ResolvedMotion
from .exchange import PreparedSimulation


def prepare_simulation(source: Path, *, binding: SceneBinding, motion: MotionData | None = None,
                       frames: Frames = "complete", objects: Sequence[str] | None = None,
                       geometry: Literal["base", "evaluated"] = "base",
                       blender: Path | None = None, timeout_s: float | None = None) -> PreparedSimulation:
    """Resolve motion, then extract base meshes and rigid boundaries in one worker.

    With motion supplied, its sample frames are authoritative. Select mesh aliases
    with objects; None selects all. Physical scale is an explicit caller input.
    """
    binding.validate()
    if geometry not in {"base", "evaluated"}:
        raise ValueError("geometry must be base or evaluated control vertices")
    if binding.meters_per_unit is None:
        raise ValueError("prepare_simulation requires an explicit meters_per_unit scale")
    if motion is not None and motion.binding_sha256 != binding.fingerprint:
        raise ValueError("motion binding does not match the supplied binding")
    selected = list(binding.meshes) if objects is None else _names(objects)
    if not selected or not set(selected) <= binding.meshes.keys() or len(set(selected)) != len(selected):
        raise ValueError("objects must select distinct bound simulation mesh aliases")
    result = _invoke("prepare_simulation", source,
        dict(binding=binding.to_dict(), frames=_frame_option(frames), objects=selected, geometry=geometry),
        payload=None if motion is None else motion.to_payload(), blender=blender, timeout_s=timeout_s)
    return PreparedSimulation.from_payload(result)


def read_motion(source: Path, *, binding: SceneBinding, frames: Frames = "complete",
                blender: Path | None = None, timeout_s: float | None = None) -> MotionData:
    """Read bound DoFs and world poses, preserving source frame IDs and units."""
    result = _invoke("read_motion", source, dict(binding=binding.to_dict(), frames=_frame_option(frames)),
                     blender=blender, timeout_s=timeout_s)
    return MotionData.from_payload(result)


def resolve_motion(source: Path, *, binding: SceneBinding, motion: MotionData,
                   blender: Path | None = None, timeout_s: float | None = None) -> ResolvedMotion:
    """Resolve one batch of edits through the source rig; reject failed IK."""
    motion.validate()
    if binding.fingerprint != motion.binding_sha256:
        raise ValueError("motion binding does not match the supplied binding")
    result = _invoke("resolve_motion", source, {}, payload=motion.to_payload(),
                     blender=blender, timeout_s=timeout_s)
    return ResolvedMotion.from_payload(result)


def apply(source: Path, *, binding: SceneBinding, output: Path,
          motion: ResolvedMotion | None = None, meshes: MeshUpdates | None = None,
          blender: Path | None = None, timeout_s: float | None = None) -> Path:
    """Write one derived scene with resolved motion and/or fixed-topology meshes.

    The output interval is the supplied consecutive sample range. Raw sources
    and existing outputs are never overwritten. Mesh scale must be declared.
    """
    binding.validate()
    if motion is None and meshes is None:
        raise ValueError("apply requires resolved motion or mesh updates")
    if motion is not None:
        motion.validate()
        if motion.motion.binding_sha256 != binding.fingerprint:
            raise ValueError("resolved motion belongs to another binding")
    if meshes is not None:
        meshes.validate()
        if meshes.binding_sha256 != binding.fingerprint:
            raise ValueError("meshes belong to another binding")
        if binding.meters_per_unit is None or not math.isclose(
                meshes.template.meters_per_unit, binding.meters_per_unit, rel_tol=1e-6, abs_tol=1e-12):
            raise ValueError("mesh updates require the binding's explicit meters_per_unit scale")
        if meshes.motion_sha256 is not None and (motion is None or meshes.motion_sha256 != motion.fingerprint):
            raise ValueError("mesh boundaries are stale: reuse the prepared resolved motion")
        if motion is not None and (motion.motion.frames != meshes.template.frames
                or motion.motion.source_sha256 != meshes.template.source_sha256
                or motion.motion.scene_frame_start != meshes.template.scene_frame_start
                or not math.isclose(motion.motion.fps, meshes.template.fps, rel_tol=1e-9)):
            raise ValueError("motion and mesh source/frames do not match")
    frames = motion.motion.frames if motion is not None else meshes.template.frames
    if any(b != a + 1 for a, b in zip(frames, frames[1:])):
        raise ValueError("apply requires consecutive integer source frames")
    source, output = Path(source).resolve(), Path(output).resolve()
    if output == source or output.suffix.lower() != ".blend":
        raise ValueError("output must be a different .blend file")
    for path in (output, output.with_suffix(".abc")):
        if path.exists():
            raise FileExistsError(path)
    payload = dict(motion=None if motion is None else motion.to_payload(),
                   meshes=None if meshes is None else meshes.to_payload())
    return Path(_invoke("apply", source, dict(binding=binding.to_dict(), output=str(output)),
                        payload=payload, blender=blender, timeout_s=timeout_s))


def inspect(source: Path, *, blender: Path | None = None,
            timeout_s: float | None = None) -> dict[str, object]:
    """Report source objects, modifiers, vertex groups, units, and frame range."""
    return _invoke("inspect", source, {}, blender=blender, timeout_s=timeout_s)


def read(source: Path, *, frames: Frames,
         objects: Sequence[str] = (), collections: Sequence[str] = (),
         geometry: Literal["base", "evaluated"] = "evaluated",
         include_vertex_groups: bool = False,
         disable_modifiers: Mapping[str, Sequence[str]] | None = None,
         blender: Path | None = None, timeout_s: float | None = None) -> SceneData:
    """Read local metre geometry and world transforms at source frame numbers.

    Base reads preserve control vertices and optional weights. Evaluated reads
    require baked stateful simulation. Names are exact, including whitespace.
    """
    if geometry not in {"base", "evaluated"}:
        raise ValueError("geometry must be 'base' or 'evaluated'")
    if include_vertex_groups and geometry != "base":
        raise ValueError("vertex groups require geometry='base'")
    options = dict(frames=_frame_option(frames), objects=_names(objects),
                   collections=_names(collections), geometry=geometry,
                   include_vertex_groups=include_vertex_groups,
                   disable_modifiers=_modifier_option(disable_modifiers))
    return _invoke("read", source, options, blender=blender, timeout_s=timeout_s)


def write(source: Path, data: SceneData, *, output: Path, frames: Frames = "all",
          keep_modifiers: Mapping[str, Sequence[str]] | None = None,
          blender: Path | None = None, timeout_s: float | None = None) -> Path:
    """Save a new snapshot or a .blend/.abc animation; preserve the source file.

    Data must retain base vertex indices. Multiple frames must be consecutive.
    For targets with modifiers, explicitly list the modifiers to keep; an empty
    list disables all original modifiers. 'all' means all frames in data.
    """
    selected = select_frames(data, frames)
    if any(b != a + 1 for a, b in zip(selected.frames, selected.frames[1:])):
        raise ValueError("animation write requires consecutive integer frames")
    source, output = Path(source).expanduser().resolve(), Path(output).expanduser().resolve()
    if output == source:
        raise ValueError("output must differ from the source .blend")
    if output.suffix.lower() != ".blend":
        raise ValueError("output must end in .blend")
    for path in (output, output.with_suffix(".abc")):
        if path.exists():
            raise FileExistsError(path)
    return Path(_invoke("write", source, dict(output=str(output),
                     keep_modifiers=_modifier_option(keep_modifiers)), data=selected,
                     blender=blender, timeout_s=timeout_s))


def render(source: Path, *, output_dir: Path,
           mode: Literal["clay", "eevee", "cycles"], frames: Frames = "all",
           objects: Sequence[str] = (), collections: Sequence[str] = (),
           camera: str | None = None, resolution: tuple[int, int] = (1280, 720),
           samples: int | None = None, device: Literal["auto", "cpu", "gpu"] = "auto",
           frame_naming: Literal["source", "index"] = "source",
           blender: Path | None = None,
           timeout_s: float | None = None) -> list[Path]:
    """Render PNGs with original frame numbers, or indexed PNGs plus frames.json.

    Without selectors, authored visibility is preserved. Explicit selectors
    isolate geometry while keeping cameras and lights. Existing PNGs are errors.
    Cycles auto prefers an available GPU; gpu requires one and cpu forces CPU.
    Workbench and Eevee already render on the GPU and do not support cpu.
    GPU compilation caches persist under the OS temporary directory unless
    OPTIX_CACHE_PATH or CUDA_CACHE_PATH is explicitly set in the environment.
    """
    if mode not in {"clay", "eevee", "cycles"}:
        raise ValueError("mode must be 'clay', 'eevee', or 'cycles'")
    if frame_naming not in {"source", "index"}:
        raise ValueError("frame_naming must be 'source' or 'index'")
    if device not in {"auto", "cpu", "gpu"}:
        raise ValueError("device must be 'auto', 'cpu', or 'gpu'")
    if mode != "cycles" and device == "cpu":
        raise ValueError("CPU device selection is only supported for Cycles")
    if len(resolution) != 2 or any(isinstance(n, bool) or not isinstance(n, Integral) or n <= 0
                                   for n in resolution):
        raise ValueError("resolution must contain two positive integers")
    if samples is not None and (isinstance(samples, bool) or not isinstance(samples, Integral)
                                or samples <= 0):
        raise ValueError("samples must be a positive integer")
    options = dict(output_dir=str(Path(output_dir).expanduser().resolve()), mode=mode,
                   frames=_frame_option(frames), objects=_names(objects),
                   collections=_names(collections), camera=camera, device=device, frame_naming=frame_naming,
                   resolution=[int(n) for n in resolution],
                   samples=None if samples is None else int(samples))
    return [Path(p) for p in _invoke("render", source, options,
                                   blender=blender, timeout_s=timeout_s)]


def _names(values: Sequence[str]) -> list[str]:
    if isinstance(values, str) or any(not isinstance(v, str) or not v for v in values):
        raise ValueError("names must be a sequence of nonempty strings")
    return list(values)


def _modifier_option(value: Mapping[str, Sequence[str]] | None) -> dict | None:
    if value is None:
        return None
    _names(list(value))
    return {name: _names(names) for name, names in value.items()}


def _frame_option(frames: Frames) -> str | list[int]:
    if isinstance(frames, str):
        if frames not in {"all", "complete"}:
            raise ValueError("frame strings must be 'all' or 'complete'")
        return frames
    try:
        values = (frames,) if isinstance(frames, Integral) else tuple(frames)
    except TypeError as exc:
        raise ValueError("frames must be an integer, sequence, range, or 'all'") from exc
    return list(normalize_frames(values, min(values, default=0), max(values, default=0)))


def _find_blender(configured: Path | None) -> Path:
    value = configured if configured is not None else os.environ.get("LITCHISIM_BLENDER")
    if value is not None:
        path = Path(value).expanduser().resolve()
        if not str(value) or not path.is_file():
            raise FileNotFoundError(f"configured Blender executable does not exist: {value}")
        return path
    found = shutil.which("blender")
    if found is None:
        raise FileNotFoundError("set LITCHISIM_BLENDER or pass blender=Path(...) to select Blender")
    return Path(found).resolve()


def _invoke(operation: str, source: Path, options: dict, *, data: SceneData | None = None,
            payload: dict | None = None,
            blender: Path | None, timeout_s: float | None) -> object:
    source = Path(source).expanduser().resolve()
    if not source.is_file():
        raise FileNotFoundError(source)
    if timeout_s is not None and (not math.isfinite(timeout_s) or timeout_s <= 0):
        raise ValueError("timeout_s must be finite and positive")
    executable = _find_blender(blender)
    with TemporaryDirectory(prefix="litchisim-blender-") as directory:
        directory = Path(directory)
        request_path, response_path = directory / "request.json", directory / "response.json"
        request = dict(operation=operation, source=str(source), options=options)
        if data is not None:
            save_data(data, directory / "input.npz")
            request["data"] = str(directory / "input.npz")
        if payload is not None:
            save_payload(payload, directory / "payload.npz")
            request["payload"] = str(directory / "payload.npz")
        request_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        command = [str(executable), "--background", "--factory-startup", "--disable-autoexec",
                   "--python-exit-code", "1", "--python", str(Path(__file__).with_name("_worker.py")),
                   "--", "--request", str(request_path), "--response", str(response_path)]
        environment = os.environ.copy()
        for name in ("PYTHONHOME", "PYTHONPATH"):
            environment.pop(name, None)
        if operation == "render" and options["mode"] == "cycles" and options.get("device") != "cpu":
            # Keep compiled kernels across workers, including when the usual
            # NVIDIA profile cache is unavailable in a restricted environment.
            cache_root = Path(gettempdir()) / "litchisim-gpu-cache"
            for variable, backend in (("OPTIX_CACHE_PATH", "optix"), ("CUDA_CACHE_PATH", "cuda")):
                if variable not in environment:
                    cache_path = cache_root / backend
                    cache_path.mkdir(parents=True, exist_ok=True)
                    environment[variable] = str(cache_path)
        with (directory / "blender.log").open("w+b") as log:
            timed_out = False
            try:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                        env=environment, timeout=timeout_s, check=False)
                returncode = result.returncode
            except subprocess.TimeoutExpired:
                timed_out, returncode = True, None
            log.seek(0, os.SEEK_END)
            log.seek(max(0, log.tell() - 8000))
            tail = log.read().decode("utf-8", errors="replace")
        context = f"Blender {operation}: {source} (exit {returncode})\n{tail}"
        if timed_out:
            raise TimeoutError(f"{context}\nTimed out after {timeout_s} seconds")
        if not response_path.is_file():
            raise RuntimeError(f"{context}\nWorker did not write a response")
        try:
            response = json.loads(response_path.read_text(encoding="utf-8"))
        except (ValueError, OSError) as exc:
            raise RuntimeError(f"{context}\nInvalid worker response") from exc
        if returncode != 0 or not response.get("ok"):
            error = response.get("error", {})
            exception = {"ValueError": ValueError, "FileNotFoundError": FileNotFoundError,
                         "FileExistsError": FileExistsError}.get(error.get("type"), RuntimeError)
            raise exception(f"{context}\n{error.get('type', 'Error')}: {error.get('message', '')}")
        if operation == "read":
            return load_data(Path(response["result"]))
        if operation in {"read_motion", "resolve_motion", "prepare_simulation"}:
            return load_payload(Path(response["result"]))
        return response["result"]
