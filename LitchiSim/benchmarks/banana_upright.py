"""Check and time independent, torque-driven banana peeling workcells on CUDA.

Run from the checkout root. Use --controls --num-envs 4 for an intentional
miss, low-force slip and release. --pads --num-envs 2 tests virtual tools.
Partial --probe-steps runs measure capacity only. See the banana README.
"""

import argparse
import json
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import warp as wp
import yaml

from benchmarks.check_hand_fixtures import device_only
from demos.food.banana.scene import build
from litchisim.engine.backend.custom import fracture_shell as shell
from litchisim.engine.backend.custom.device import cuda_device


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def span(values):
    return [float(x) for x in np.percentile(values, [0, 50, 100])]


def advance(setup, inputs, count):
    for _ in range(count):
        setup.step(setup.step.__self__.time, inputs)


def check_neighbors(dev):
    """Check cell wrapping and overlapping worlds against direct all-pairs distances."""
    rng = np.random.default_rng(73)
    count, side, radius = 30, 4, 0.001
    n = 2 * count
    xyz = rng.uniform(-0.002, 0.002, (2, count, 3)).astype(np.float32)
    xyz[:, :9, 0] -= side * 2 * radius  # distant particles that share bins
    xyz[0, [9, 12], :2] = 0
    xyz[0, [9, 12], 2] = (-1.0e-7, 1.0e-7)
    rest = rng.uniform(-0.004, 0.004, (count, 3)).astype(np.float32)
    vertex = np.arange(count, dtype=np.int32) % 17
    weights = rng.uniform(1, 5, count).astype(np.float32)
    tri = np.arange(count) // 3
    diff = xyz[:, :, None] - xyz[:, None, :]
    distance = np.linalg.norm(diff, axis=-1)
    limit = np.minimum(2 * radius, np.linalg.norm(rest[:, None] - rest[None, :], axis=-1))
    allowed = (tri[:, None] != tri) & (vertex[:, None] != vertex)
    hit = allowed & (distance < limit) & (distance > 1.0e-9)
    scale = weights[:, None] / (weights[:, None] + weights)
    factor = hit * scale * (limit - distance) / np.maximum(distance, 1.0e-9)
    expected = (factor[..., None] * diff).sum(2) / np.maximum(hit.sum(2, keepdims=True), 1)
    with wp.ScopedDevice(dev):
        pos = wp.array(xyz, dtype=wp.vec3)
        keys = wp.empty(2 * n, dtype=int)
        ids = wp.empty_like(keys)
        bounds = wp.zeros((2 * side**3, 2), dtype=int)
        output = wp.empty_like(pos)
        wp.launch(shell._contact_keys, pos.shape, inputs=[pos, radius, side, keys, ids])
        wp.utils.radix_sort_pairs(keys, ids, n)
        wp.launch(shell._contact_ranges, n, inputs=[keys, n, bounds])
        wp.launch(shell._self_contact, pos.shape, inputs=[
            pos, wp.array(weights), wp.array(vertex), wp.array(rest, dtype=wp.vec3),
            ids, bounds, side, radius, output,
        ])
    actual = output.numpy()
    np.testing.assert_allclose(actual, expected, atol=1.0e-9, rtol=1.0e-5)
    return float(np.max(np.abs(actual - expected)))


def check_seam_contacts(solver, dev):
    """Close a previously opened seam next to an intact copy of the same seam."""
    n = len(solver.q)
    radius = solver.material.thickness_m * 0.5
    pairs = solver.topology["original_pairs"]
    a, b = pairs.T
    rng = np.random.default_rng(81)
    closed = rng.uniform(-0.25 * radius, 0.25 * radius, (n, 3)).astype(np.float32)
    points = np.stack([closed, closed])
    points[0, :, 0] = 3.0 * radius * np.arange(n)
    weights = solver.inverse_mass.numpy()
    delta = closed[b] - closed[a]
    gap = np.linalg.norm(delta, axis=1)
    assert gap.min() > 1.e-9 and gap.max() < 2.0 * radius
    shifts = delta * ((2.0 * radius - gap) / gap / (weights[a] + weights[b]))[:, None]
    reference = np.zeros_like(closed)
    pair_changes = np.stack((-0.25 * weights[a, None] * shifts,
                              0.25 * weights[b, None] * shifts), axis=1)
    np.add.at(reference, pairs.ravel(), pair_changes.reshape(-1, 3))
    # A corner may occur on either side of a seam. Its incident pairs
    # must retain their original order regardless of which side owns it.
    starts = solver._contact_start.numpy()
    neighbors = solver._contact_neighbors.numpy()
    owner = np.repeat(np.arange(n), np.diff(starts))
    other, indices = neighbors.T
    np.testing.assert_array_equal(np.sort(indices), np.repeat(np.arange(len(pairs)), 2))
    np.testing.assert_array_equal(np.sort(np.column_stack((owner, other)), axis=1), pairs[indices])
    assert np.all((owner[1:] != owner[:-1]) | (indices[1:] > indices[:-1]))
    with wp.ScopedDevice(dev):
        q = wp.array(points, dtype=wp.vec3)
        ready = wp.zeros((2, len(pairs)), dtype=int)
        corrections = wp.zeros_like(q)

        def solve():
            wp.launch(shell._same_vertex_contact, q.shape, inputs=[
                q, solver.inverse_mass, solver._contact_start, solver._contact_neighbors,
                ready, radius, corrections,
            ])

        solve()
        assert not corrections.numpy().any()
        flags = ready.numpy()
        assert flags[0].all() and not flags[1].any()
        points[0] = closed
        q.assign(points)
        solve()
        first = corrections.numpy()
        assert not first[1].any()
        np.testing.assert_allclose(first[0], reference, rtol=1.e-5, atol=1.e-9)
        for _ in range(4):
            corrections.zero_()
            solve()
            np.testing.assert_array_equal(corrections.numpy(), first)
    return float(np.abs(first[0] - reference).max())


def check_pads(setup, dev):
    """Approach a real contact in one row and empty air in the other."""
    scene = setup.step.__self__
    rows = scene.solver.worlds
    positions = rows.tool.numpy()[:, :2] + scene.origin
    positions[1, :, 2] += 0.12
    xyz = wp.array(positions, dtype=wp.vec3, device=dev)
    rotation = wp.array(np.tile([0, 0, 0, 1], (2, 2, 1)), dtype=wp.quat, device=dev)
    phase = wp.ones((2, 2), dtype=int, device=dev)
    pressure = wp.full((2, 2), 5.0, dtype=float, device=dev)
    cmd = dict(pad_positions_m=xyz, pad_rotations_xyzw=rotation, pad_phases=phase,
               pad_preload_n=pressure)
    with device_only():
        advance(setup, cmd, 3)
    initial = rows.grip_count.numpy()[:, :2]
    require(np.all(initial[0] > 0) and not initial[1].any(), "air grasp acquired a patch")
    with device_only():
        pressure.zero_()
        phase.fill_(2)
        advance(setup, cmd, 2)
    require(not rows.grip_lambda.numpy()[rows.grip_owner.numpy() < 2].any(), "release kept grip force")
    require(not (rows.captured.numpy()[rows.grip_owner.numpy() < 2] == 1).any(), "release kept a patch")
    xyz.assign(np.ascontiguousarray(positions[::-1], dtype=np.float32))
    with device_only():
        pressure.fill_(5.0)
        advance(setup, cmd, 2)
    second = rows.grip_count.numpy()[:, :2]
    require(not second[0].any() and np.all(second[1] > 0), "reclose failed to use current geometry")
    require(not rows.error.numpy().any() and not scene.batch.invalid.numpy().any(), "invalid pad rollout")
    with device_only():
        scene.reset()
    require(not rows.grip_count.numpy().any() and not scene.batch.slip.numpy().any(), "stale pad state")
    return dict(before=initial.tolist(), after=second.tolist())


def check_controls(setup, dev):
    scene = setup.runtime_backend
    robot, batch, rows = scene.robot, scene.batch, scene.solver.worlds
    d = robot.rigid.data
    initial = d.qpos.numpy().copy()
    initial_tools = rows.tool.numpy().copy()
    try:
        setup.step(0.0, dict(motor_torque_nm=wp.zeros((1, 58), device=dev)))
    except ValueError as exc:
        require("motor_torque_nm" in str(exc) and scene.physical_steps == 0, "invalid action advanced")
    else:
        raise AssertionError("silently broadcast a motor action across worlds")
    torque = np.zeros((4, 58), np.float32)
    # Opposed shoulder/elbow torques lift the whole pinch above the stem.
    torque[1, 30] = -80.0
    torque[1, 32] = 80.0
    ramp = [wp.array(torque * (i / 8.0), device=dev) for i in range(1, 8)]
    force = np.full((4, 2), scene.cfg["grip"]["preload_n"], np.float32)
    actions = dict(motor_torque_nm=wp.array(torque, device=dev))
    commands = []
    for index, load in ((None, None), (2, 0.05), (3, 0.0)):
        if index is not None:
            force[index] = load
        commands.append(dict(**actions, pad_preload_n=wp.array(force, device=dev)))
    with device_only(), patch.object(wp.array, "assign", side_effect=AssertionError("upload")):
        advance(setup, dict(commands[0], motor_torque_nm=ramp[0]), 12)
    sample = d.qpos.numpy().copy()
    shell = rows.q.numpy().copy()
    require(abs(sample[1, 30] - sample[0, 30]) > 1.0e-4, "motor action did not change the arm")
    graph, motor_graph = scene.solver._graph, robot.rigid.graph
    with device_only():
        for action in ramp[1:]:
            advance(setup, dict(commands[0], motor_torque_nm=action), 12)
        advance(setup, commands[0], 270 - 12 * len(ramp))
    acquired = rows.grip_count.numpy()
    print("acquired", acquired.tolist(), flush=True)
    require(np.all(acquired[[0, 2, 3]] > 0), f"expected three real pinches: {acquired}")
    require(not np.any(acquired[1]), f"off-axis grasp touched the shell: {acquired[1]}")
    observed = robot.reaction.numpy()
    require(np.linalg.norm(observed[0]) > 1.0e-4, "pinch produced no reaction")
    wrench = d.xfrc_applied.numpy()
    require(np.linalg.norm(wrench[0, robot.fruit_id, :3]) > 1.0e-4, "missing reaction on fruit")
    np.testing.assert_allclose(wrench[:, :, :3].sum(1), 0.0, rtol=0, atol=2.0e-6)
    with device_only():
        advance(setup, commands[1], 40)
    # The low-pressure row has the same motor commands as both normal
    # pinches. Its changed load must propagate back into the rigid system.
    q = d.qpos.numpy()
    load_effect = np.abs(q[2] - q[0])
    control_spread = np.abs(q[3] - q[0])
    require(load_effect[:58].max() > max(1.0e-6, 2 * control_spread[:58].max()),
            "pad force did not affect the dynamic workcell")
    with device_only():
        advance(setup, commands[2], round(setup.duration / setup.dt) - 310)
    try:
        setup.verify()
    except RuntimeError:
        if not batch.failures:
            raise
    print("failed", list(batch.failures), "fractures",
          [r.get("broken_edges") for r in batch.results], flush=True)
    require(set(batch.failures) == {1, 2, 3}, f"unexpected upright failures: {batch.failures.keys()}")
    escaped = np.count_nonzero(rows.captured.numpy() == 2, axis=1)
    slip = np.linalg.norm(batch.slip.numpy(), axis=-1).max(axis=1)
    require(escaped[2] > 0 and slip[2] > 1.0e-5, "low preload did not produce physical slip")
    require(not np.any(rows.grip_lambda.numpy()[3]), "released grip retained force")
    require(batch.results[3]["active_grip_vertices"] == 0, "release retained active vertices")
    require(batch.results[0]["broken_edges"] > 0 and batch.results[1]["broken_edges"] == 0,
            "fracture did not distinguish a real pinch from the miss")
    require(not rows.error.numpy().any(), "invalid shell")
    result = dict(failed_as_expected=sorted(batch.failures), reports=list(batch.results),
                  acquired=acquired.tolist(), escaped=escaped.tolist(), slip_m=slip.tolist(),
                  low_preload_peak_delta_rad=float(load_effect[:58].max()),
                  nominal_peak_delta_rad=float(control_spread[:58].max()),
                  low_preload_core_shift_m=float(np.linalg.norm(load_effect[58:61])))
    with device_only():
        scene.reset()
    np.testing.assert_array_equal(d.qpos.numpy(), initial)
    np.testing.assert_allclose(rows.tool.numpy(), initial_tools, atol=1.0e-6, rtol=0)
    require(not d.qvel.numpy().any() and not robot.tick.numpy().any(), "motor reset failed")
    for buf in (rows.grip_count, rows.damage, rows.history, rows.captured, rows.interface_damage,
                rows.grip_lambda, rows.pad_lambda, batch.slip, robot.reaction, robot.peak, robot.action,
                robot.cross, d.xfrc_applied):
        require(not buf.numpy().any(), "reset retained contact, fracture or actuator state")
    require((batch.first.numpy() == -1).all() and not batch.results and not batch.failures,
            "reset retained diagnostics")
    np.testing.assert_array_equal(rows.q.numpy(), np.broadcast_to(scene.solver.rest.numpy(),
                                                                 (*rows.q.shape, 3)))
    with device_only():
        advance(setup, dict(commands[0], motor_torque_nm=ramp[0]), 12)
    robot.rigid.validate()
    require(graph is scene.solver._graph and motor_graph is robot.rigid.graph,
            "reset rebuilt the live step graphs")
    np.testing.assert_allclose(d.qpos.numpy(), sample, atol=1.0e-4, rtol=0.0)
    np.testing.assert_allclose(rows.q.numpy(), shell, atol=1.0e-6, rtol=0.0)
    result.update(reset_max_qpos_error=float(np.abs(sample - d.qpos.numpy()).max()),
                  reset_max_shell_error_m=float(np.abs(shell - rows.q.numpy()).max()))
    return result


def measure(setup, args, dev, report):
    scene = setup.runtime_backend
    n = args.num_envs
    robot, batch, rows = scene.robot, scene.batch, scene.solver.worlds
    total = round(setup.duration / setup.dt)
    steps = args.probe_steps or total
    if args.probe_steps and not 7 <= steps < total:
        raise ValueError("capacity probes must be at least seven steps and shorter than an episode")
    warm = 2 if args.probe_steps else 50
    warm += (steps - warm) % 5
    width = (steps - warm) // 5
    torque = np.zeros((n, 58), np.float32)
    if not args.nominal:
        torque[:, 29] = np.linspace(0.0, 0.1, n)
    cmd = dict(motor_torque_nm=wp.array(torque, device=dev))

    def timed(count):
        wp.synchronize_device(dev)
        start = time.perf_counter()
        advance(setup, cmd, count)
        wp.synchronize_device(dev)
        return time.perf_counter() - start

    report.update(steps=steps, complete=steps == total, warmup=warm, window_steps=width,
                  right_joint_1_torque_nm=span(torque[:, 29]))
    report["warmup_s"] = timed(warm)
    windows = []
    for _ in range(5):
        windows.append(timed(width))
        print("window", len(windows), windows[-1], flush=True)
    report["windows_s"] = windows
    require(scene.physical_steps == steps and robot.tick.numpy()[0] == steps * robot.substeps,
            "incomplete paired solve")
    robot.rigid.validate()
    require(not any(a.numpy().any() for a in (rows.error, robot.invalid, batch.invalid)),
            "invalid shell state or action")
    readings = list(robot.readings())
    require(len(readings) == n, "missing rigid observations")
    report.update(iteration_limit_worlds=int(sum(bool(r[3]) for r in readings)),
                  core_drift_m=span([r[1][3] for r in readings]))
    if n > 1 and not args.nominal:
        observed = robot.rigid.data.qpos.numpy()[:, 29]
        require(np.ptp(observed) > 0, "distinct commands produced identical joint coordinates")
        report["right_joint_1_rad"] = span(observed)
    if not args.probe_steps:
        start = time.perf_counter()
        try:
            setup.verify()
        finally:
            report.update(verification_s=time.perf_counter() - start,
                          failed_ids=sorted(batch.failures), world_count=len(batch.results),
                          failures=list(batch.failures.values())[:2])
            # Preserve ranges and worst cases even when one workcell fails.
            if len(batch.results) == n:
                report.update(world_zero=batch.results[0], ranges={}, min_max_worlds={})
                for name in ("broken_edges", "body_longitudinal_reach_m", "exposed_flesh_area_fraction",
                             "vertical_pull_mm", "minimum_support_digits", "maximum_tilt_deg",
                             "maximum_core_drift_mm", "peak_grip_resultant_n"):
                    if all(r.get(name) is not None for r in batch.results):
                        values = [r[name] for r in batch.results]
                        report["ranges"][name] = span(values)
                        report["min_max_worlds"][name] = [int(np.argmin(values)), int(np.argmax(values))]
        require(len(batch.results) == n and all(r["complete"] for r in batch.results),
                "incomplete upright measurements")
    key = "capacity_only" if args.probe_steps else "verified_episode"
    report[key] = dict(env_steps_s=span(n * width / np.array(windows)),
                       batch_ms=span(1000 * np.array(windows) / width))


def run(args, report):
    dev = cuda_device(args.device)
    cfg = yaml.safe_load(Path("configs/banana.yaml").read_text())
    cfg["sim"].update(num_envs=args.num_envs, device=str(dev))
    cfg["robot"]["dynamic"] = not args.pads
    report.update(device=dev.name, num_envs=args.num_envs, warp=wp.__version__)
    start = time.perf_counter()
    setup = None
    try:
        setup = build(cfg)
        wp.synchronize_device(dev)
        scene = setup.step.__self__
        solver = scene.solver
        report.update(build_s=time.perf_counter() - start, dt=setup.dt, shell_substeps=solver.substeps,
                      iterations=solver.iterations, corners=len(solver.q))
        print("setup", report, flush=True)
        if args.pads:
            report["pads"] = check_pads(setup, dev)
            report["max_contact_reference_error_m"] = check_neighbors(dev)
            report["max_seam_reference_error_m"] = check_seam_contacts(setup.step.__self__.solver, dev)
        else:
            report.update(motor_substeps=scene.robot.substeps, motor_dt=scene.robot.rigid.dt)
            if args.controls:
                report["controls"] = check_controls(setup, dev)
            else:
                measure(setup, args, dev, report)
    finally:
        report["peak_warp_pool_bytes"] = wp.get_mempool_used_mem_high(dev)
        if setup is not None:
            setup.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-envs", type=int, required=True)
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--pads", action="store_true")
    parser.add_argument("--nominal", action="store_true")
    parser.add_argument("--probe-steps", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.controls or args.pads:
        if args.controls == args.pads or args.nominal or args.probe_steps:
            parser.error("run each regression separately from timing")
        if args.num_envs != (4 if args.controls else 2):
            parser.error("use four worlds for --controls or two for --pads")
    report = {}
    try:
        run(args, report)
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        args.output.write_text(json.dumps(report, default=float, indent=2, allow_nan=False) + "\n")
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
