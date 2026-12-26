"""CUDA heat transport on a frozen particle snapshot from a native mixing or pour capture."""

import argparse
import json
import math
from pathlib import Path
import time

import h5py
import numpy as np
import warp as wp
import yaml

from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.backend.custom.particle_thermal import ParticleThermalSolver


def run(args):
    device = cuda_device(args.device)
    n = args.num_envs
    if min(n, args.steps, args.warmup, args.repeats) < 1:
        raise ValueError("positive environment and timing counts required")
    config = yaml.safe_load((args.capture / "config.yaml").read_text())
    heat = config["sensors"]["thermal"]
    dt = config["sim"]["dt"] / config["sim"]["substeps"]
    if heat["cooling_rate_per_s"] != 0.0:
        raise ValueError("the conservation test needs an insulated sample")
    mixing = (args.capture / "particles.h5").exists()
    filename = "particles.h5" if mixing else "state.h5"
    with h5py.File(args.capture / filename) as data:
        state = (data if mixing else data["frames"])[str(args.frame)]
        x = state["simulation_positions" if mixing else "positions"][:]
        initial = state["temperature_c"][:]
    substeps = heat.get("integration_substeps", 1)
    if args.reference and n * len(x) * heat["max_neighbors"] * 4 > device.total_memory:
        raise ValueError("the reference neighbor table alone would exceed device memory")

    # Spatially separate the reference worlds in its common hash grid. Feed
    # identical float32 positions to both solvers, with different temperatures.
    h = heat["smoothing_length"]
    spacing = 0.25
    if args.overlap:
        if args.reference and n > 1:
            raise ValueError("the reference grid requires spatial separation")
        xyz = np.tile(x, (n, 1))
    else:
        if np.ptp(x, axis=0).max() + 2 * h > spacing:
            raise ValueError("captured particle cloud is too wide for this layout")
        side = math.ceil(n ** (1 / 3))
        offsets = np.column_stack(np.unravel_index(np.arange(n), (side,) * 3)).astype(np.float32)
        xyz = x[None, :, :] + spacing * offsets[:, None, :]
    t0 = initial[None, :] + np.linspace(0, 1, n, dtype=np.float32)[:, None]
    mode = "grid" if args.reference else "stream" if args.stream else "dense"
    with wp.ScopedDevice(device):
        pos = wp.array(xyz.reshape(-1, 3), dtype=wp.vec3)
        options = {} if args.reference else {f"{mode}_worlds": n}
        solver = ParticleThermalSolver(
            n * len(x), device=device, initial_temperature=t0, smoothing_length=h,
            diffusivity=heat["diffusivity_m2_s"], max_neighbors=heat["max_neighbors"],
            ambient_temperature=heat["ambient_temperature_c"], **options,
        )
        for _ in range(args.warmup):
            solver.step(pos, dt, substeps=substeps)
        wp.synchronize_device(device)
        solver.validate()
        with wp.ScopedCapture(device=device) as graph:
            solver.step(pos, dt, substeps=substeps)

        timings = []
        for _ in range(args.repeats):
            wp.synchronize_device(device)
            start = time.perf_counter()
            for _ in range(args.steps):
                wp.capture_launch(graph.graph)
            wp.synchronize_device(device)
            timings.append(time.perf_counter() - start)
        peak = wp.get_mempool_used_mem_high(device)
        solver.validate()
        result = solver.temperature.numpy().reshape(t0.shape)
    drift = np.max(np.abs((result - t0).mean(axis=1, dtype=np.float64)))
    std_ratio = result.std(axis=1) / t0.std(axis=1)
    if not np.isfinite(result).all() or drift > 1.e-3 or not np.all(std_ratio < 1):
        raise RuntimeError("heat balance or diffusion failure")
    error = None
    if args.check_world is not None:
        reference = np.load(args.check_world, allow_pickle=False)
        if reference.shape != result[0].shape:
            raise ValueError("reference and candidate must have equal particle counts")
        # Compare the full field, compensating for the initial world offsets.
        error = 0.0
        for i in range(0, n, 64):
            diff = (result[i:i + 64] - reference) - (t0[i:i + 64] - initial)
            error = max(error, float(np.max(np.abs(diff))))
        if error > 1.e-3:
            raise RuntimeError(f"temperature field mismatch: {error} C")
    if args.save_world is not None:
        args.save_world.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.save_world, result[0], allow_pickle=False)
    median = float(np.median(timings))
    return dict(
        status="passed", scope="particle heat only, frozen snapshot", mode=mode,
        device=device.name, warp=wp.__version__, worlds=n, particles_per_world=len(x),
        input_file=filename, overlap=args.overlap, integration_substeps=substeps,
        max_reference_error_c=error, max_neighbors=heat["max_neighbors"],
        frame=args.frame, warmup=args.warmup, steps=args.steps, dt=dt, windows_s=timings,
        batch_ms=1000 * median / args.steps, rate=n * args.steps / median,
        peak_warp_pool_bytes=peak, max_mean_drift_c=float(drift),
        max_final_std_ratio=float(std_ratio.max()),
        first_world_sample_c=result[0, :16].tolist(),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", required=True, type=Path)
    p.add_argument("--frame", type=int, default=0)
    runtime = p.add_mutually_exclusive_group()
    runtime.add_argument("--reference", action="store_true")
    runtime.add_argument("--stream", action="store_true")
    p.add_argument("--overlap", action="store_true", help="give every world identical coordinates")
    p.add_argument("--save-world", type=Path, help="save final temperatures of world zero to .npy")
    p.add_argument("--check-world", type=Path, help="compare all worlds to this reference .npy")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    report = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["mode"], args.num_envs, report["rate"], "env-steps/s")


if __name__ == "__main__":
    main()
