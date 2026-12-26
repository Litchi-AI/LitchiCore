"""Unified, dependency-light command line interface for LitchiSim."""

from __future__ import annotations

import argparse
from importlib import import_module, metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable, Sequence, TextIO

from litchisim.cli import solver
from litchisim.core.registry import PluginDescriptor, builtin_registry
from litchisim.core.demo_registry import get_demo, list_demos


Command = Callable[[argparse.Namespace, TextIO, TextIO], int]


def _version() -> str:
    try:
        return metadata.version("litchisim")
    except metadata.PackageNotFoundError:
        from litchisim import __version__

        return __version__


def _plugin_record(plugin: PluginDescriptor) -> dict[str, Any]:
    return {
        "name": plugin.name,
        "module": plugin.module,
        "source": plugin.source,
        "capabilities": list(plugin.capabilities),
        "summary": plugin.summary,
    }


def _command_plugins_list(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    del stderr
    registry = builtin_registry(discover_external=not args.no_external)
    plugins = registry.list(capability=args.capability)
    if args.json:
        json.dump(
            [_plugin_record(plugin) for plugin in plugins],
            stdout,
            indent=2,
            sort_keys=True,
        )
        stdout.write("\n")
        return 0

    if not plugins:
        stdout.write("No plugins found.\n")
        return 0
    width = max(len("NAME"), *(len(plugin.name) for plugin in plugins))
    stdout.write(f"{'NAME':<{width}}  SOURCE       CAPABILITIES\n")
    for plugin in plugins:
        capabilities = ",".join(plugin.capabilities) or "-"
        stdout.write(
            f"{plugin.name:<{width}}  {plugin.source:<12} {capabilities}\n"
        )
    return 0


def _demo_record(demo: Any) -> dict[str, Any]:
    problems = demo.problems
    render_command = None
    if demo.render_module:
        render_command = f"litchisim demo render {demo.name} --out <directory>"
    return {
        "name": demo.name,
        "category": demo.category,
        "kind": demo.kind,
        "module": demo.module,
        "ovrtx_command": render_command,
        "config": str(demo.config_path) if demo.config_path else None,
        "assets": [str(path) for path in demo.assets],
        "available": not problems,
        "problems": list(problems),
    }


def _command_demo_list(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    del stderr
    demos = list_demos()
    if args.json:
        json.dump([_demo_record(demo) for demo in demos], stdout, indent=2)
        stdout.write("\n")
        return 0
    if not demos:
        stdout.write("No demos found in the editable checkout.\n")
        return 0
    width = max(len("NAME"), *(len(demo.name) for demo in demos))
    stdout.write(f"{'NAME':<{width}}  CATEGORY    KIND             STATUS       CONFIG\n")
    for demo in demos:
        problems = demo.problems
        status = "ready" if not problems else f"missing:{len(problems)} (demo assets {demo.name})"
        category = demo.category or "-"
        config = demo.config_path.name if demo.config_path else "-"
        stdout.write(f"{demo.name:<{width}}  {category:<10}  {demo.kind:<16} {status:<12} {config}\n")
    return 0


def _command_demo_show(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    del stderr
    demo = get_demo(args.name)
    json.dump(_demo_record(demo), stdout, indent=2)
    stdout.write("\n")
    return 0


def _command_demo_assets(args, stdout, stderr):
    del stderr
    from litchisim.core import asset_store

    demo = get_demo(args.name)
    names = asset_store.dependencies(demo.root, demo.module_name, source=args.source)
    records = (asset_store.fetch(demo.root, names) if args.fetch else
               asset_store.status(demo.root, names, verify=args.verify))
    if args.json:
        json.dump({"demo": demo.name, "bytes": sum(r["bytes"] for r in records),
                   "assets": records}, stdout, indent=2)
        stdout.write("\n")
    else:
        for r in records:
            stdout.write(f"{r['state']:<9} {r['bytes']:>12}  {r['path']}\n")
        stdout.write(f"{len(records)} assets, {sum(r['bytes'] for r in records)/1048576:.2f} MiB\n")
    if args.verify and any(record['state']!='ready' for record in records):
        return 1
    return 0


def _workbench_compat(name: str, values: Sequence[str]) -> int | None:
    """Keep old run and render commands usable as a multi-task utility."""
    if name.strip().lower().replace("-", "_") != "ego_workbench":
        return None
    args = list(values)
    if args[:1] == ["--"]:
        args.pop(0)
    tool = import_module("demos.special.ego_workbench.run")
    tool.main(argv=args, prog="litchisim run ego-workbench")
    return 0


def _command_demo_render(args: argparse.Namespace, stdout: TextIO, stderr: TextIO) -> int:
    del stdout, stderr
    result = _workbench_compat(args.name, args.render_args)
    if result is not None:
        return result
    demo = get_demo(args.name)
    module = demo.render_module
    if module is None:
        raise ValueError(f"demo {demo.name!r} does not have an OVRTX rendering workflow")
    render_args = list(args.render_args)
    if render_args[:1] == ["--"]:
        render_args.pop(0)
    selected_preset = not demo.workflow and demo.config_path.stem not in {demo.module_name, "config"}
    if selected_preset and not any(
        arg == "--config" or arg.startswith("--config=") for arg in render_args
    ):
        render_args.extend(["--config", str(demo.config_path)])
    return subprocess.run([sys.executable, "-m", module, *render_args], cwd=demo.root).returncode


def _command_run(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    del stdout, stderr
    result = _workbench_compat(args.demo, args.runner_args)
    if result is not None:
        return result
    demo = get_demo(args.demo)
    runner_args = list(args.runner_args)
    if runner_args[:1] == ["--"]:
        runner_args.pop(0)
    if demo.recorded:
        from litchisim.render.release import main as replay

        return replay(demo.module_name, argv=runner_args, prog=f"litchisim run {demo.name}")
    if demo.workflow:
        workflow = import_module(demo.module)
        workflow.main(argv=runner_args, prog=f"litchisim run {demo.name}")
        return 0
    _reexec_with_wsl_cuda_for_genesis(args.demo, args.runner_args)
    if '--help' in runner_args or '-h' in runner_args:
        runner = import_module('litchisim.engine.runner')
        runner._parse_args(runner_args,default_config=demo.config_path,prog=f'litchisim run {demo.name}')
        return 0
    try:
        build = demo.load_builder()
    except ModuleNotFoundError as exc:
        missing = exc.name or str(exc)
        raise ValueError(
            f"demo {demo.name!r} cannot be loaded; missing module {missing!r}"
        ) from exc
    runner = import_module("litchisim.engine.runner")
    runner.main(
        build,
        demo_name=demo.name,
        argv=runner_args,
        default_config=demo.config_path,
        prog=f"litchisim run {demo.name}",
    )
    return 0


def _runner_requests_frontend(values: Sequence[str], frontend: str) -> bool:
    selected: list[str] = []
    for index, value in enumerate(values):
        if value == "--frontend" and index + 1 < len(values):
            selected.extend(values[index + 1].split(","))
        elif value.startswith("--frontend="):
            selected.extend(value.partition("=")[2].split(","))
    return frontend in selected


def _reexec_with_wsl_cuda_for_genesis(
    demo: str,
    runner_args: Sequence[str],
) -> None:
    """Restart early enough for WSL's dynamic loader to find ``libcuda.so``."""

    if not _runner_requests_frontend(runner_args, "genesis"):
        return
    wsl_lib = Path("/usr/lib/wsl/lib")
    if not (wsl_lib / "libcuda.so").is_file():
        return
    current = os.environ.get("LD_LIBRARY_PATH", "")
    entries = [entry for entry in current.split(os.pathsep) if entry]
    if str(wsl_lib) in entries:
        return
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join((str(wsl_lib), *entries))
    argv = [
        sys.executable,
        "-m",
        "litchisim.cli.main",
        "run",
        demo,
        *runner_args,
    ]
    os.execvpe(sys.executable, argv, env)


def _rl_api() -> Any:
    return import_module("litchisim.rl.commands")


def _command_rl_smoke(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    del stderr
    return _rl_api().smoke(args, stdout=stdout)


def _command_rl_train(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    del stderr
    return _rl_api().train(args, stdout=stdout)


def _command_rl_evaluate(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    del stderr
    return _rl_api().evaluate(args, stdout=stdout)


def _command_render_frames(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    del stdout, stderr
    return import_module("litchisim.render.cli").render_frames(args)


def _command_render_video(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    del stderr
    module = import_module("litchisim.render.video")
    fps = module.resolve_fps(explicit=args.fps, cache=args.cache)
    module.encode_png_sequence(
        args.frames_dir,
        args.output,
        fps=fps,
        ffmpeg=args.ffmpeg,
        stdout=stdout,
    )
    return 0


def _command_render_ovrtx(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    del stderr
    frame_range = None
    if args.frames is not None:
        start_raw, separator, end_raw = args.frames.partition(":")
        if not separator:
            raise ValueError("--frames must use START:END with an optional END")
        frame_range = (int(start_raw), int(end_raw) if end_raw else None)
    background_rgb = None
    if args.background_rgb is not None:
        values = tuple(float(value) for value in args.background_rgb.split(","))
        if len(values) != 3:
            raise ValueError("--background-rgb requires R,G,B")
        background_rgb = values
    module = import_module("litchisim.render.ovrtx")
    manifest, _ = module.load_bundle(args.bundle)
    if manifest["schema"] == module.SCHEMA_ID_V2:
        # Per-frame textures need the native time-sampled USD path, which has
        # its own studio lighting and no Isaac Lab runtime.
        isaac_only = {
            "--isaaclab-root": args.isaaclab_root is not None,
            "--lighting-preset": args.lighting_preset != "neutral_studio_v1",
            "--key-intensity": args.key_intensity is not None,
            "--key-angle-deg": args.key_angle_deg is not None,
            "--ambient-intensity": args.ambient_intensity is not None,
            "--background-rgb": background_rgb is not None,
        }
        unsupported = [flag for flag, given in isaac_only.items() if given]
        if unsupported:
            raise ValueError(
                f"{', '.join(unsupported)} apply to v1 bundles only; "
                f"{manifest['schema']} renders through render_bundle_usd"
            )
        start, end = frame_range or (0, None)
        options = {} if args.samples is None else {"samples": args.samples}
        video = module.render_bundle_usd(
            args.bundle,
            args.out,
            camera=args.camera,
            start=start,
            end=None if end is None else end - 1,
            device=args.device,
            python=args.python,
            write_png=not args.no_png,
            **options,
        )
        stdout.write(f"OVRTX output: {video.parent}\n")
        return 0
    if args.samples is not None:
        raise ValueError("--samples applies to v2 bundles only")
    result = module.render_bundle(
        args.bundle,
        args.out,
        isaaclab_root=args.isaaclab_root,
        python=args.python,
        camera=args.camera,
        device=args.device,
        frame_range=frame_range,
        warmup_frames=args.warmup_frames,
        write_png=not args.no_png,
        lighting_preset=args.lighting_preset,
        key_intensity=args.key_intensity,
        key_angle_deg=args.key_angle_deg,
        ambient_intensity=args.ambient_intensity,
        background_rgb=background_rgb,
    )
    stdout.write(f"OVRTX output: {result.output_dir}\n")
    return 0


def _command_sensor_characterize(
    args: argparse.Namespace,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    del stderr
    module = import_module("litchisim.sensor.characterization")
    if args.profile == "gpu":
        default_device = "cuda:0"
        default_env_counts = (1, 64, 256)
        default_sensor_counts = (1, 5)
        default_resolutions = ((16, 16), (32, 32), (64, 64))
        default_settle = 240
        default_warmup = 20
        default_samples = 100
    else:
        default_device = "cpu"
        default_env_counts = (1,)
        default_sensor_counts = (1,)
        default_resolutions = ((8, 8),)
        default_settle = 120
        default_warmup = 3
        default_samples = 10
    config = module.CharacterizationConfig(
        device=args.device or default_device,
        env_counts=(
            module.parse_positive_ints(args.env_counts)
            if args.env_counts
            else default_env_counts
        ),
        sensors_per_env=(
            module.parse_positive_ints(args.sensor_counts)
            if args.sensor_counts
            else default_sensor_counts
        ),
        taxel_resolutions=(
            module.parse_resolutions(args.taxel_resolutions)
            if args.taxel_resolutions
            else default_resolutions
        ),
        settle_steps=(
            args.settle_steps if args.settle_steps is not None else default_settle
        ),
        warmup_steps=(
            args.warmup_steps if args.warmup_steps is not None else default_warmup
        ),
        sample_steps=(
            args.sample_steps if args.sample_steps is not None else default_samples
        ),
        include_genesis=args.include_genesis,
        genesis_backend=args.genesis_backend,
    )
    result = module.run_characterization(config)
    output = module.write_characterization(
        args.output,
        result,
        overwrite=args.overwrite,
    )
    if args.json:
        json.dump(result, stdout, indent=2, sort_keys=True)
        stdout.write("\n")
    else:
        stdout.write(f"{result['status']}: sensor characterization\n")
        stdout.write(f"result: {output}\n")
        stdout.write(
            f"newton cases: {len(result['newton_scaling'])}; "
            f"particle-field cases: {len(result['particle_field_scaling'])}; "
            f"genesis cases: {len(result['genesis_native_oracle'])}\n"
        )
    return 0 if result["status"] == "completed" else 1


def _add_rl_task_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_num_envs: bool,
) -> None:
    parser.add_argument("--registration-module", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", default="cpu")
    if include_num_envs:
        parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--profile", default="full")
    parser.add_argument(
        "--task-option",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Task-specific option; may be repeated.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="litchisim",
        description=(
            "Simulation, sensing, reinforcement learning, and rendering tools."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {_version()}")
    commands = parser.add_subparsers(dest="command", required=True)
    solver.register(commands)
    demo = commands.add_parser(
        "demo",
        help="Discover demos, fetch their assets, or render them with OVRTX.",
    )
    demo_commands = demo.add_subparsers(dest="demo_command", required=True)
    demo_list = demo_commands.add_parser("list", help="List runnable demos.")
    demo_list.add_argument("--json", action="store_true")
    demo_list.set_defaults(_handler=_command_demo_list)
    demo_show = demo_commands.add_parser(
        "show", help="Show a demo's module and default config."
    )
    demo_show.add_argument("name")
    demo_show.set_defaults(_handler=_command_demo_show)
    demo_assets = demo_commands.add_parser("assets", help="Inspect or fetch a demo's scene and robot inputs.")
    demo_assets.add_argument("name")
    demo_assets.add_argument("--fetch", action="store_true", help="Download only this demo's Git LFS inputs.")
    demo_assets.add_argument("--source", action="store_true", help="Include optional source art.")
    demo_assets.add_argument("--verify", action="store_true", help="Verify downloaded SHA-256 hashes.")
    demo_assets.add_argument("--json", action="store_true")
    demo_assets.set_defaults(_handler=_command_demo_assets)
    demo_render = demo_commands.add_parser(
        "render", help="Run a demo's LitchiSim simulation and render it with OVRTX.",
        description="Run from the LitchiSim directory with NAME --out DIRECTORY. Use NAME --help for task options.",
    )
    demo_render.add_argument("name", metavar="NAME")
    demo_render.add_argument("render_args", nargs=argparse.REMAINDER, metavar="RENDER_ARG")
    demo_render.set_defaults(_handler=_command_demo_render)

    run = commands.add_parser(
        "run",
        help="Run a demo with its default config.",
        description=(
            "Run a named demo. Arguments after DEMO are passed unchanged to "
            "the selected demo runner. Recorded demos replay through OVRTX."
        ),
    )
    run.add_argument("demo", help="Demo name from `litchisim demo list`.")
    run.add_argument(
        "runner_args",
        nargs=argparse.REMAINDER,
        metavar="RUNNER_ARG",
        help="Options accepted by the shared demo runner.",
    )
    run.set_defaults(_handler=_command_run)

    rl = commands.add_parser(
        "rl",
        help="Smoke-test, train, and evaluate registered RL tasks.",
    )
    rl_commands = rl.add_subparsers(dest="rl_command", required=True)

    rl_smoke = rl_commands.add_parser(
        "smoke",
        help="Run a deterministic or random policy through a task.",
    )
    _add_rl_task_arguments(rl_smoke, include_num_envs=True)
    rl_smoke.add_argument(
        "--policy", choices=("zero", "random", "down"), default="zero"
    )
    rl_smoke.add_argument("--steps", type=int, default=100)
    rl_smoke.add_argument("--seed", type=int, default=42)
    rl_smoke.add_argument("--decimation", type=int)
    rl_smoke.add_argument("--episode-length-s", type=float)
    rl_smoke.set_defaults(_handler=_command_rl_smoke)

    rl_train = rl_commands.add_parser(
        "train",
        help="Train a task with the optional RSL-RL backend.",
    )
    _add_rl_task_arguments(rl_train, include_num_envs=True)
    rl_train.add_argument("--log-root", type=Path, default=Path("logs/rsl_rl"))
    rl_train.add_argument("--max-iterations", type=int)
    rl_train.add_argument("--num-steps-per-env", type=int)
    rl_train.add_argument("--save-interval", type=int)
    rl_train.add_argument("--resume-checkpoint", type=Path)
    rl_train.add_argument("--decimation", type=int)
    rl_train.add_argument("--episode-length-s", type=float)
    rl_train.add_argument(
        "--init-at-random-episode-length", action="store_true"
    )
    rl_train.set_defaults(_handler=_command_rl_train)

    rl_evaluate = rl_commands.add_parser(
        "eval",
        help="Replay an RSL-RL checkpoint in Rerun.",
    )
    _add_rl_task_arguments(rl_evaluate, include_num_envs=False)
    rl_evaluate.add_argument("--checkpoint", required=True, type=Path)
    rl_evaluate.add_argument("--steps", type=int, default=100)
    rl_evaluate.add_argument("--seed", type=int, default=42)
    rl_destination = rl_evaluate.add_mutually_exclusive_group(required=True)
    rl_destination.add_argument("--live", action="store_true")
    rl_destination.add_argument("--out", type=Path)
    rl_evaluate.set_defaults(_handler=_command_rl_evaluate)

    render = commands.add_parser(
        "render",
        help="Render Recorder caches and encode frame sequences.",
    )
    render_commands = render.add_subparsers(dest="render_command", required=True)
    render_frames = render_commands.add_parser(
        "frames",
        help="Render a Recorder cache to PNG frames through Blender.",
    )
    render_frames.add_argument("--demo", required=True)
    render_frames.add_argument(
        "--style", choices=("natural", "xray"), default="natural"
    )
    render_frames.add_argument("--cache", required=True, type=Path)
    render_frames.add_argument("--out", required=True, type=Path)
    render_frames.add_argument("--samples", type=int, default=48)
    render_frames.add_argument("--res", default="1280x720")
    render_frames.add_argument("--use-gpu", action="store_true")
    render_frames.add_argument("--frames")
    render_frames.add_argument(
        "--engine", choices=("cycles", "eevee"), default="cycles"
    )
    render_frames.set_defaults(_handler=_command_render_frames)

    render_video = render_commands.add_parser(
        "video",
        help="Encode a zero-padded PNG sequence as H.264 MP4.",
    )
    render_video.add_argument("frames_dir", type=Path)
    render_video.add_argument("output", type=Path)
    render_video.add_argument("--cache", type=Path)
    render_video.add_argument("--fps", type=float)
    render_video.add_argument("--ffmpeg", type=Path)
    render_video.set_defaults(_handler=_command_render_video)

    render_ovrtx = render_commands.add_parser(
        "ovrtx",
        help="Replay a versioned bundle through OVRTX (v1: Isaac Lab; v2: time-sampled USD).",
    )
    render_ovrtx.add_argument("bundle", type=Path)
    render_ovrtx.add_argument("--out", required=True, type=Path)
    render_ovrtx.add_argument("--isaaclab-root", type=Path)
    render_ovrtx.add_argument(
        "--python",
        type=Path,
        help="Worker Python; defaults to the current interpreter, or ROOT/.venv/bin/python with --isaaclab-root.",
    )
    render_ovrtx.add_argument("--camera")
    render_ovrtx.add_argument("--device", default="cuda:0")
    render_ovrtx.add_argument(
        "--frames",
        help="Frame range START:END (end exclusive); defaults to the full bundle.",
    )
    render_ovrtx.add_argument("--warmup-frames", type=int, default=10)
    render_ovrtx.add_argument("--no-png", action="store_true")
    render_ovrtx.add_argument(
        "--samples",
        type=int,
        help="Path-tracing samples per pixel for v2 bundles (default 128).",
    )
    render_ovrtx.add_argument(
        "--lighting-preset",
        default="neutral_studio_v1",
        help="Lighting profile (neutral_studio_v1 or legacy_bright).",
    )
    render_ovrtx.add_argument("--key-intensity", type=float)
    render_ovrtx.add_argument("--key-angle-deg", type=float)
    render_ovrtx.add_argument("--ambient-intensity", type=float)
    render_ovrtx.add_argument(
        "--background-rgb",
        help="Override the background with normalized R,G,B values.",
    )
    render_ovrtx.set_defaults(_handler=_command_render_ovrtx)

    plugins = commands.add_parser(
        "plugins",
        help="Discover platform components without importing them.",
    )
    plugin_commands = plugins.add_subparsers(
        dest="plugins_command",
        required=True,
    )
    plugin_list = plugin_commands.add_parser(
        "list",
        help="List built-in and installed plugin descriptors.",
    )
    plugin_list.add_argument(
        "--capability",
        help="Only show plugins declaring this capability.",
    )
    plugin_list.add_argument(
        "--no-external",
        action="store_true",
        help="Do not discover installed litchisim.plugins entry points.",
    )
    plugin_list.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON.",
    )
    plugin_list.set_defaults(_handler=_command_plugins_list)

    sensor = commands.add_parser(
        "sensor",
        help="Validate and characterize simulation sensor contracts.",
    )
    sensor_commands = sensor.add_subparsers(
        dest="sensor_command", required=True
    )
    sensor_characterize = sensor_commands.add_parser(
        "characterize",
        help="Measure tactile scaling and run sensor correctness checks.",
    )
    sensor_characterize.add_argument(
        "--profile",
        choices=("smoke", "gpu"),
        default="smoke",
        help="Default axis/timing preset; every axis remains overrideable.",
    )
    sensor_characterize.add_argument("--device")
    sensor_characterize.add_argument(
        "--env-counts", help="Comma-separated environment counts."
    )
    sensor_characterize.add_argument(
        "--sensor-counts", help="Comma-separated sensors per environment."
    )
    sensor_characterize.add_argument(
        "--taxel-resolutions",
        help="Comma-separated WIDTHxHEIGHT values.",
    )
    sensor_characterize.add_argument("--settle-steps", type=int)
    sensor_characterize.add_argument("--warmup-steps", type=int)
    sensor_characterize.add_argument("--sample-steps", type=int)
    sensor_characterize.add_argument(
        "--include-genesis",
        action="store_true",
        help="Also run the matched Genesis native aggregate-force oracle.",
    )
    sensor_characterize.add_argument(
        "--genesis-backend", choices=("cpu", "gpu", "cuda")
    )
    sensor_characterize.add_argument("--output", type=Path, required=True)
    sensor_characterize.add_argument("--overwrite", action="store_true")
    sensor_characterize.add_argument("--json", action="store_true")
    sensor_characterize.set_defaults(_handler=_command_sensor_characterize)

    return parser


def main(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """Run the unified CLI and return a process exit code."""

    stdout = stdout or sys.stdout
    stderr = stderr or sys.stderr
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    handler: Command = args._handler
    try:
        return handler(args, stdout, stderr)
    except (
        OSError,
        ModuleNotFoundError,
        ValueError,
    ) as exc:
        stderr.write(f"litchisim: error: {exc}\n")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
