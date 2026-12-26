"""Reproducible solver-only throughput, using the flexure fixture and a measured mop contact trace."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml


def capture(cfg, path, steps):
    """Collect input poses and loads from the live robot, outside of any timed loop."""
    from demos.household.mopping.physics import MoppingWorld

    world = MoppingWorld(cfg)
    trace = []
    for _ in range(steps):
        prev = world.previous_position.copy()
        world.step()
        world.observe()
        p = world.previous_position
        trace.append(np.r_[p, world.data.xmat[world.head], (p - prev) / world.dt, world.last_forces])
    world.verify()
    np.savez(path, controls=trace)


def film_case(cfg, args, count):
    from demos.household.mopping.film import SurfaceFilm

    n = args.num_envs
    proto = SurfaceFilm(cfg)
    dt = cfg["sim"]["dt"]
    with np.load(args.contacts) as f:
        trace = f["controls"]
    starts = 360 + np.arange(n) % 200
    if (
        trace.ndim != 2
        or trace.shape[1] != 15 + proto.cells
        or len(trace) < starts.max() + count
        or not np.isfinite(trace).all()
    ):
        raise ValueError("need a longer finite contact trace with matching pad dimensions")
    meta = {
        "grid": [proto.rows, proto.cols],
        "pad_cells": proto.cells,
        "dt": dt,
        "input_sha256": hashlib.sha256(trace[: 560 + count].tobytes()).hexdigest(),
    }
    ids = np.unique([0, n // 2, n - 1])
    if args.mode == "serial":
        worlds = []
        for _ in range(n):
            w = copy.copy(proto)
            for key in ("h", "pigment", "load", "dirt_load"):
                setattr(w, key, getattr(proto, key).copy())
            worlds.append(w)

        def step(i):
            for w, base in zip(worlds, starts):
                row = trace[base + i]
                w.step(dt, row[:3], row[3:12].reshape(3, 3), row[15:], row[12:15])

        def read():
            return {
                k: np.array([getattr(worlds[j], k) for j in ids])
                for k in ("h", "pigment", "load", "dirt_load")
            }
    else:
        from litchisim.engine.backend.custom.surface_film_batch import PadInputs

        batch = proto.batch(n, device=args.device)
        inputs = []
        for i in range(count):
            rows = trace[starts + i]
            inputs.append(
                PadInputs.from_numpy(
                    rows[:, :3],
                    rows[:, 3:12].reshape(-1, 3, 3),
                    rows[:, 15:],
                    rows[:, 12:15],
                    device=args.device,
                )
            )

        def step(i):
            batch.step(dt, inputs[i])

        def read():
            if np.max(batch.validate()) > 1.0e-10:
                raise AssertionError("film conservation failed")
            samples = [batch.read_environment(int(j)) for j in ids]
            return {k: np.stack([state[k] for state in samples]) for k in samples[0]}

    return step, read, meta


def flexure_case(cfg, args):
    from benchmarks.beam_fixture import FlexureFixture

    cfg["fixture"]["control"] = args.control
    if args.mode == "batch" and args.device.startswith("cuda"):
        proto = FlexureFixture(cfg, response_device=args.device)
    else:
        proto = FlexureFixture(cfg)
    amp = proto.max_load if args.control == "force" else proto.stroke
    amplitude = np.linspace(0.85 * amp, 1.05 * amp, args.num_envs)
    start = 110
    ids = np.unique([0, args.num_envs // 2, args.num_envs - 1])
    meta = {"stations": len(proto.x), "control": args.control, "dt": proto.dt, "start_tick": start}
    if args.mode == "serial":
        worlds = []
        for value in amplitude:
            w = copy.copy(proto)
            w.steps = start
            if args.control == "force":
                w.max_load = float(value)
            else:
                w.stroke = float(value)
            worlds.append(w)

        def step(i):
            for w in worlds:
                w.step()

        def read():
            return {
                "state": np.stack(
                    [
                        np.r_[
                            worlds[j].state.deflection_m,
                            worlds[j].state.rotation_rad,
                            worlds[j].state.support_reactions_n,
                            worlds[j].depth,
                            worlds[j].nose_force,
                            worlds[j].peak_force,
                            worlds[j].peak_increment,
                            worlds[j].max_imbalance,
                        ]
                        for j in ids
                    ]
                )
            }
    else:
        from benchmarks.beam_fixture import FlexureBatch

        batch = FlexureBatch(proto, amplitude, device=args.device)
        batch.steps = start

        def step(i):
            batch.step()

        def read():
            batch.verify()
            return {"state": batch.read()[ids]}

    return step, read, meta


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["mopping", "flexure", "capture"])
    p.add_argument("--mode", choices=["serial", "batch"], default="batch")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--control", choices=["displacement", "force"], default="displacement")
    p.add_argument("--contacts", type=Path)
    p.add_argument("--warmup", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--compare", type=Path)
    a = p.parse_args()
    if a.warmup is None:
        a.warmup = 4 if a.case == "flexure" else 2
    if a.steps is None:
        a.steps = 32 if a.case == "flexure" else 3
    if min(a.num_envs, a.steps, a.repeats, a.warmup) < 1:
        p.error("counts must be positive")
    if a.case == "mopping" and not a.contacts:
        p.error("mopping requires --contacts")
    fixture = Path(__file__).with_name("beam_fixture.yaml")
    cfg = yaml.safe_load((fixture if a.case == "flexure" else Path("configs/mopping.yaml")).read_text())
    suffix = ".npz" if a.case == "capture" else ".json"
    if a.output.suffix != suffix:
        p.error(f"output must end with {suffix}")
    if a.compare and a.output.resolve() == a.compare.resolve():
        p.error("comparison would overwrite reference")
    if a.contacts and a.output.with_suffix(".npz").resolve() == a.contacts.resolve():
        p.error("sample output would overwrite the contact trace")
    a.output.parent.mkdir(exist_ok=True, parents=True)
    if a.case == "capture":
        capture(cfg, a.output, max(800, 560 + a.warmup + a.steps * a.repeats))
        return
    count = a.warmup + a.steps * a.repeats
    device = "cpu"
    gpu = False
    if a.mode == "batch":
        import warp as wp

        wp.init()
        dev = wp.get_device(a.device)
        gpu = dev.is_cuda
        device = dev.name if gpu else "cpu"

    def sync():
        if gpu:
            wp.synchronize_device(dev)

    start = time.perf_counter()
    step, read, meta = flexure_case(cfg, a) if a.case == "flexure" else film_case(cfg, a, count)
    sync()
    build = time.perf_counter() - start

    def measure(begin, size):
        sync()
        start = time.perf_counter_ns()
        for i in range(begin, begin + size):
            step(i)
        sync()
        return (time.perf_counter_ns() - start) * 1e-9

    warm = measure(0, a.warmup)
    intervals = [measure(a.warmup + j * a.steps, a.steps) for j in range(a.repeats)]
    peak = wp.get_mempool_used_mem_high(dev) if gpu and wp.is_mempool_enabled(dev) else None
    arrays = read()
    if not all(np.isfinite(v).all() for v in arrays.values()):
        raise RuntimeError("non-finite state")
    errors = {}
    if a.compare:
        original = json.loads(a.compare.read_text())
        for key, value in {
            "num_envs": a.num_envs,
            "case": a.case,
            "warmup": a.warmup,
            "steps": a.steps,
            "repeats": a.repeats,
            "dt_s": meta["dt"],
            "precision": "float64",
            "workload": {k: v for k, v in meta.items() if k != "dt"},
        }.items():
            if original[key] != value:
                raise ValueError(f"comparison workload differs in {key}")
        with np.load(a.compare.with_suffix(".npz")) as ref:
            for k, v in arrays.items():
                np.testing.assert_allclose(v, ref[k], rtol=1e-9, atol=5e-11 if k == "state" else 1e-14)
                errors[k] = float(np.max(np.abs(v - ref[k])))
    np.savez(a.output.with_suffix(".npz"), **arrays)
    rate = a.num_envs * a.steps / np.array(intervals)
    try:
        import resource

        rss = (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
            if platform.system() == "Linux"
            else None
        )
    except ImportError:
        rss = None
    record = {
        "peak_rss_bytes": rss,
        "cpu": platform.machine(),
        "host": platform.system(),
        "case": a.case,
        "mode": a.mode,
        "device": device,
        "num_envs": a.num_envs,
        "solver_only": True,
        "warmup": a.warmup,
        "steps": a.steps,
        "repeats": a.repeats,
        "dt_s": meta.pop("dt"),
        "workload": meta,
        "setup_s": build,
        "warmup_s": warm,
        "windows_s": intervals,
        "median_env_steps_s": float(np.median(rate)),
        "p10_env_steps_s": float(np.percentile(rate, 10)),
        "p90_env_steps_s": float(np.percentile(rate, 90)),
        "median_batch_ms": float(1000 * np.median(intervals) / a.steps),
        "peak_warp_pool_bytes": peak,
        "errors": errors,
        "precision": "float64",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "warp": wp.__version__ if a.mode == "batch" else None,
        "omp_threads": os.environ.get("OMP_NUM_THREADS"),
        "openblas_threads": os.environ.get("OPENBLAS_NUM_THREADS"),
        "revision": os.getenv("LITCHISIM_REVISION")
        or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    a.output.write_text(json.dumps(record, indent=2) + "\n")
    print(a.output.name, round(record["median_env_steps_s"], 2), "env-steps/s", flush=True)


if __name__ == "__main__":
    main()
