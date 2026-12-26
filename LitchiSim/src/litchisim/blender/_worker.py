"""Private entry point executed by Blender, never by the simulation process."""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--response", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        # Load only these pure-Python modules; never add the host virtualenv.
        package_dir = Path(__file__).resolve().parent
        spec = importlib.util.spec_from_file_location(
            "_litchisim_blender", package_dir / "__init__.py",
            submodule_search_locations=[str(package_dir)],
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("cannot load Blender worker package")
        package = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = package
        spec.loader.exec_module(package)
        io = importlib.import_module("_litchisim_blender._io")
        data_module = importlib.import_module("_litchisim_blender.data")
        request = json.loads(args.request.read_text(encoding="utf-8"))
        operation, source = request["operation"], Path(request["source"])
        options = request["options"]
        if operation == "inspect":
            result = io.inspect_scene(source)
        elif operation == "read":
            data = io.read_scene(source, options)
            result = str(args.response.with_suffix(".npz"))
            data_module.save_data(data, Path(result))
        elif operation == "write":
            data = data_module.load_data(Path(request["data"]))
            result = str(io.write_scene(source, data, options))
        elif operation == "render":
            renderer = importlib.import_module("_litchisim_blender._render")
            result = [str(p) for p in renderer.render_scene(source, options)]
        elif operation in {"read_motion", "resolve_motion"}:
            rig = importlib.import_module("_litchisim_blender._rig")
            binding_module = importlib.import_module("_litchisim_blender.binding")
            motion_module = importlib.import_module("_litchisim_blender.motion")
            io._open_scene(source)
            if operation == "read_motion":
                binding = binding_module.SceneBinding.from_dict(options["binding"])
                motion = rig.read_motion(binding, io._source_digest(source),
                                         io.resolve_frames(options["frames"], complete=True))
            else:
                motion = motion_module.MotionData.from_payload(data_module.load_payload(Path(request["payload"])))
                if motion.source_sha256 != io._source_digest(source):
                    raise ValueError("source fingerprint does not match motion")
                motion = rig.resolve_motion(motion)
            result = str(args.response.with_suffix(".npz"))
            data_module.save_payload(motion.to_payload(), Path(result))
        elif operation == "apply":
            result = str(io.apply_scene(source, data_module.load_payload(Path(request["payload"])), options))
        elif operation == "prepare_simulation":
            payload = data_module.load_payload(Path(request["payload"])) if request.get("payload") else None
            prepared = io.prepare_scene(source, payload, options)
            result = str(args.response.with_suffix(".npz"))
            data_module.save_payload(prepared.to_payload(), Path(result))
        else:
            raise ValueError(f"unknown operation: {operation}")
        response = dict(ok=True, result=result)
    except Exception as exc:
        traceback.print_exc()
        response = dict(ok=False, error=dict(type=type(exc).__name__, message=str(exc)))
    args.response.write_text(json.dumps(response, ensure_ascii=False), encoding="utf-8")
    return 0 if response["ok"] else 1


if __name__ == "__main__":
    arguments = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if main(arguments):
        raise RuntimeError("Blender worker failed; see the structured response")
