"""Measure synchronized, end-to-end physics windows from the native GPU demo builders."""

import argparse
import json
import os
import subprocess
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import warp as wp
import yaml
from litchisim.engine.backend.custom.device import cuda_device

# Include the active portions of each configured experiment. All windows follow
# each other without resampling controls, skipping steps or resetting the scene.
CASES = {
    "tea": ("food.tea", 50, 1000),
    "trash-bag": ("laboratory.trash_bag", 5, 42),
    "plastic-bag": ("household.plastic_bag", 3, 28),
    "noodle-pulling": ("food.noodle_pulling", 11, 294),
    "balloon-pump": ("household.balloon_pump", 10, 334),
    "tote-braking": ("warehouse.tote_braking", 10, 498),
    "pipette-transfer": ("laboratory.pipette_transfer", 16, 640),
    "mopping": ("household.mopping", 320, 4),
}


def vary_inputs(case, world, n):
    """World zero stays nominal. Perturb only legal starting conditions or controls."""
    if n == 1:
        return "nominal"
    ramp = np.linspace(0.0, 1.0, n)
    if case == "tea":
        world.gpu.p.offset.assign((.001*ramp).astype(np.float32))
        return "horizontal emission velocity offset from 0 to 1 mm/s"
    if case == "trash-bag":
        world.drawstring.mass.assign((world.spec.contents_mass_kg * (1. + .1*ramp)).astype(np.float32))
        world.drawstring.friction.assign((world.spec.grip_friction * (1. - .1*ramp)).astype(np.float32))
        return "contents mass 100 to 110 percent, pinch friction 100 to 90 percent"
    if case == "plastic-bag":
        # Vary only initial fruit velocities, before the physical preroll.
        v = world.state[0].particle_qd
        data = v.numpy().reshape(n, world.stride, 3)
        data[:, world.count:, 0] += 0.005*ramp[:, None]
        v.assign(data.reshape(-1, 3))
        return "initial fruit speed 0 to 5 mm/s"
    if case == "noodle-pulling":
        world.batch.young_scale.assign(1.0 + (np.arange(n) % 8)*1.e-5)
        return "Young's modulus eight cohorts, 100 to 100.007 percent"
    if case == "balloon-pump":
        world.efficiency.assign(1.0 - 0.1 * ramp)
        return "pump efficiency 100 to 90 percent"
    if case == "pipette-transfer":
        world.flight.scale.assign(1.0 - 0.02 * ramp)
        return "squeeze 100 to 98 percent"
    if case == "mopping":
        r = world.gpu.rigid
        with wp.ScopedDevice(r.device):
            q = r.data.qpos.numpy()
            q[:, world.controller.fq[0]] += ramp * 1.0e-5
            r.data.qpos.assign(q)
            r.evaluate()
        return "first finger initial offset 0 to 10 micrometres"
    world.drag.damping.assign(world.brake.damping_Ns_m * (1.0 + 0.1 * ramp))
    return "brake coefficient 100 to 110 percent"


def check_episode(case, world, report):
    """Check the configured experiment, after the last timed synchronization."""
    if case == "tea":
        values = np.array([row["retained_fraction"] for row in world.results])
        metric = "retained_fraction"
        valid = values >= .9
    elif case == "trash-bag":
        values = np.array([r["final"]["contents_dz_mm"] for r in world.results])
        metric = "contents_dz_mm"
        valid = values > 0.
    elif case == "plastic-bag":
        values = np.array([row["transfer_m"] for row in world.results])
        metric = "transfer_m"
        valid = values > 0.
    elif case == "noodle-pulling":
        values, metric = world.diameters, "maximum_diameter_mm"
        valid = values < world.motion["max_diameter_mm"]
    elif case == "balloon-pump":
        values, metric = world.states.numpy()["peak_pressure"], "peak_pressure_pa"
        valid = values > 0.0
    elif case == "tote-braking":
        values, metric = world.dock.numpy(), "dock_speed_m_s"
        valid = (world.first.numpy() >= 0) & (values > 0)
    elif case == "pipette-transfer":
        record = world.flight.records.numpy()
        values, metric = record["received"] * 1.0e9, "received_uL"
        valid = (record["spilled"] <= 1.0e-12) & (values > 0)
    else:
        if not report["complete"]:
            raise RuntimeError("mopping task did not reach the final verification")
        pickup = world.gpu.film.fields.dirt_load.numpy().sum(axis=1)
        values, metric = pickup / world.film.initial_floor_dirt, "removed_fraction"
        valid = values >= world.task["minimum_removed_fraction"]
    valid &= np.isfinite(values)
    if not valid.all():
        raise RuntimeError(f"{case}: {np.count_nonzero(~valid)}/{valid.size} worlds failed {metric}")
    return dict(
        passed=int(valid.sum()),
        metric=metric,
        minimum=float(values.min()),
        median=float(np.median(values)),
        maximum=float(values.max()),
    )


def write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def run(args):
    name, warmup, window = CASES[args.case]
    warmup = warmup if args.warmup is None else args.warmup
    window = window if args.steps is None else args.steps
    if min(args.num_envs, warmup, window, args.repeats) < 1:
        raise ValueError("positive environment, warmup, step and repeat counts are required")
    cfg = yaml.safe_load(Path("configs", name.split(".")[-1] + ".yaml").read_text())
    dev = cuda_device(args.device)
    cfg["device"] = str(dev)
    cfg["sim"]["device"] = str(dev)
    cfg["sim"]["num_envs"] = args.num_envs
    build = import_module(f"demos.{name}.scene").build
    start = time.perf_counter()
    setup = build(cfg)
    try:
        world = setup.runtime_backend
        variation = "nominal" if args.nominal else vary_inputs(args.case, world, args.num_envs)
        wp.synchronize_device(dev)
        build_s = time.perf_counter() - start
        if args.case == "tea":
            state = world.state_0.particle_q.reshape((args.num_envs, world.stride))
        elif args.case in ("plastic-bag", "trash-bag"):
            state = world.state[0].particle_q.reshape((args.num_envs, world.stride))
            for _ in range(int(setup.warmup_seconds / setup.dt)):
                setup.warmup_step()
            wp.synchronize_device(dev)
            build_s = time.perf_counter() - start
        elif args.case == "noodle-pulling":
            state = world.batch.s.q
        elif args.case == "balloon-pump":
            state = world.states
            if world.hose.model.body_count != args.num_envs * (len(world.hose.lengths) + 2):
                raise RuntimeError("hose count does not match pneumatic worlds")
        elif args.case == "pipette-transfer":
            state = world.flight.states
        elif args.case == "mopping":
            state = world.gpu.film.fields.h
        else:
            state = world.rigid.data.qpos
        if len(state) != args.num_envs or state.device != dev:
            raise RuntimeError("the scene did not allocate all environments on the requested GPU")
        # Each bag recording includes the initial state as its first recorded frame.
        total = (int if args.case in ("plastic-bag", "trash-bag") else round)(setup.duration / setup.dt)
        if warmup + window * args.repeats > total:
            raise ValueError("measurement exceeds the demo duration")
        tick = 0

        def advance(count):
            nonlocal tick
            wp.synchronize_device(dev)
            start = time.perf_counter_ns()
            for _ in range(count):
                if setup.should_stop and setup.should_stop():
                    raise RuntimeError("measurement would step a finished scene")
                setup.step(tick * setup.dt, {})
                tick += 1
            wp.synchronize_device(dev)
            return (time.perf_counter_ns() - start) * 1.0e-9

        print("setup", args.case, args.num_envs, build_s, flush=True)
        warm_s = advance(warmup)
        print("warmup", warm_s, flush=True)
        timings = [advance(window) for _ in range(args.repeats)]
        peak = wp.get_mempool_used_mem_high(dev) if wp.is_mempool_enabled(dev) else None
        report = dict(
            case=args.case,
            num_envs=args.num_envs,
            device=dev.name,
            warp=wp.__version__,
            scope="native demo physics, no rendering or observation readback",
            inputs=variation,
            revision=os.getenv("LITCHISIM_REVISION")
            or subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            setup_s=build_s,
            warmup=warmup,
            warmup_s=warm_s,
            window=window,
            dt_s=setup.dt,
            windows_s=timings,
            peak_warp_pool_bytes=peak,
        )
        finished = setup.should_stop() if setup.should_stop else tick == total
        try:
            verify_started = time.perf_counter()
            verification = setup.verify()
            report["verification_s"] = time.perf_counter() - verify_started
            if (
                args.case == "mopping"
                and warmup >= 320
                and cfg["task"]["contact_enabled"]
                and verification["contact_time_s"] <= 0
            ):
                raise RuntimeError("no loaded contact in mop benchmark")
            episode = check_episode(args.case, world, verification) if finished else None
        except (AssertionError, RuntimeError) as exc:
            # Preserve the evidence from a long run. Never publish a throughput
            # number or signal success when the batch failed final verification.
            report.update(status="failed", error=str(exc),
                          verification_s=time.perf_counter() - verify_started)
            if args.case in ("plastic-bag", "trash-bag", "tea"):
                report["failures"] = world.failures
                # Verification checks storage before individual worlds. Keep
                # valid peaks even if a subsequent task objective failed.
                if world.failures:
                    report["contact_storage"] = (
                        world.gpu.capacity(world) if args.case == "tea" else world.contact_peaks()
                    )
            if args.case == "mopping" and finished:
                g = world.gpu
                removal = g.film.fields.dirt_load.numpy().sum(axis=1) / world.film.initial_floor_dirt
                contact = g.stats.numpy()[:, 3] * setup.dt
                failed = ~(removal >= world.task["minimum_removed_fraction"]) | ~(contact > 2.0)
                report["pickup_or_contact_failed_worlds"] = np.flatnonzero(failed).tolist()
                if np.isfinite(removal).all():
                    report["minimum_removed_fraction"] = float(removal.min())
            write_report(args.output, report)
            raise
        rates = args.num_envs * window / np.asarray(timings)
        return dict(
            **report,
            status="passed",
            median_env_steps_s=float(np.median(rates)),
            median_batch_ms=1000 * float(np.median(timings)) / window,
            p10_env_steps_s=float(np.percentile(rates, 10)),
            p90_env_steps_s=float(np.percentile(rates, 90)),
            verification=verification,
            complete_episode=episode,
        )
    finally:
        setup.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=CASES)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-envs", type=int, default=4096)
    p.add_argument("--nominal", action="store_true", help="use identical initial inputs for every world")
    p.add_argument("--warmup", type=int)
    p.add_argument("--steps", type=int)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    try:
        report = run(args)
    except (ValueError, MemoryError) as exc:
        write_report(args.output, dict(case=args.case, num_envs=args.num_envs,
                                    status="failed", error=str(exc)))
        raise
    write_report(args.output, report)
    print(args.case, args.num_envs, report["median_env_steps_s"], "env-steps/s")


if __name__ == "__main__":
    main()
