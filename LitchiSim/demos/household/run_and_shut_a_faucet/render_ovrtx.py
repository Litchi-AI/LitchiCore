"""Capture a valve episode, replay its discharge and render the two together."""

import argparse
import json
import math
from pathlib import Path
from shutil import copyfile

from litchisim.core.demo_registry import get_demo

NAME = "run-and-shut-a-faucet"


def capture(demo, args, out):
    import yaml

    from litchisim.render.ovrtx.native_capture import NativeCapture

    from .outlet import liquid_orifice_flow

    cfg = yaml.safe_load(args.config.read_text())
    cfg["device"] = args.device
    setup = demo.load_builder()(cfg)
    world = setup.runtime_backend
    fps = 1.0 / (setup.dt * setup.every)
    capture = NativeCapture(out / "bundle", fps, physics="MuJoCo")
    capture.default_camera = "evaluation_camera"
    capture.fallback_camera = dict(
        cfg["render"]["camera"], width=args.width, height=args.height, up=(0, 0, 1)
    )
    capture.meta.update(demo=NAME, dt=setup.dt, every=setup.every, view_up="z")
    setup.register(capture)
    # Match the runner and the SPH substeps. Frame zero follows step zero.
    for i in range(round(setup.duration / setup.dt)):
        t = i * setup.dt
        setup.step(t, {})
        if i % setup.every == 0:
            setup.snapshot(capture, t)
            capture.frame(t)
    report = setup.verify()
    trace = world.gpu.trace.numpy().tolist()
    report.update(
        dt=setup.dt,
        every=setup.every,
        supply_pressure_pa=world.pressure,
        rated_m3_s=liquid_orifice_flow(145000.0, 9.0e-6, 0.66, 998.0, world.resistance),
    )
    if not math.isclose(sum(trace) * setup.dt * 1e6, report["issued_ml"], abs_tol=1e-6):
        raise RuntimeError("Discharge trace and controller volume disagree")
    (out / "measurements.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    capture.close()
    return trace, report, capture.export_animation(fps)


def main(argv=None):
    demo = get_demo(NAME)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=demo.config_path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--samples", type=int, default=32)
    parser.add_argument(
        "--device", default="cuda:0", help="CUDA device for SPH and OVRTX"
    )
    parser.add_argument("--python", type=Path, help="OVRTX worker interpreter")
    parser.add_argument(
        "--reference",
        action="store_true",
        help="Use the plain studio and framing of the reference comparison",
    )
    parser.add_argument(
        "--detail", action="store_true", help="Frame the jet and the basin"
    )
    parser.add_argument(
        "--no-scattering",
        action="store_true",
        help="Hide the microbubble proxies without changing the water simulation",
    )
    args = parser.parse_args(argv)
    if (
        min(args.width, args.height, args.samples) < 1
        or args.width % 2
        or args.height % 2
    ):
        parser.error(
            "resolution must be positive and even, and samples must be positive"
        )
    if not args.device.startswith("cuda:") or not args.device[5:].isdigit():
        parser.error("--device must be cuda:INDEX")
    out = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"capture directory is not empty: {out}")
    out.mkdir(parents=True, exist_ok=True)

    import numpy as np

    from litchisim.render.ovrtx.stage import render_usd

    from .film import DETAIL, VIEW, compose
    from .particles import simulate
    from .water_layer import assemble

    rates, report, episode = capture(demo, args, out)
    dt, every = report["dt"], report["every"]
    data = out / "particles"
    result = simulate(
        data, np.asarray(rates), dt, every, report["rated_m3_s"], args.device
    )
    (out / "runoff.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    layer = out / "water.usdc"
    spacing = (result["ml_per_particle"] * 1.0e-6) ** (1 / 3)
    nframes, fps = len(result["frames"]), 1 / (dt * every)
    if args.reference:
        assemble(
            episode,
            layer,
            data,
            nframes,
            spacing,
            fps,
            detail=args.detail,
            scatter=not args.no_scattering,
        )
    else:
        compose(
            episode,
            layer,
            data,
            range(nframes),
            spacing,
            fps,
            view=DETAIL if args.detail else VIEW,
            scatter=not args.no_scattering,
        )
    video = render_usd(
        episode,
        out / "render",
        start=0,
        end=len(result["frames"]) - 1,
        fps=1.0 / (dt * every),
        resolution=(args.width, args.height),
        camera_name="camera_evaluation_camera",
        environment=layer,
        studio_lights=False,
        samples=args.samples,
        denoise=True,
        path_tracing_caches=False,
        device=args.device,
        python=args.python,
    )
    target = out / f"{NAME}.mp4"
    copyfile(video, target)
    print(target)
    return target


if __name__ == "__main__":
    main()
