"""Device controls and at-cadence diagnostics for the peeling scene."""

from copy import copy

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.fracture_shell_grip import slide_patch


def _require_device(value, name, shape, dtype, device):
    """Keep live policy inputs on the simulation device, including at one world."""
    if (not isinstance(value, wp.array) or value.dtype != dtype
            or value.device != device or value.shape != shape
            or not value.is_contiguous):
        raise ValueError(f"{name} requires a contiguous Warp {dtype} array of shape "
                         f"{shape} on {device}")


def device_command(value, target, name):
    _require_device(value, name, target.shape, target.dtype, target.device)
    wp.copy(target, value)


@wp.kernel
def _begin_patch(
    owner: wp.array2d[int], captured: wp.array2d[int], phase: wp.array2d[int],
    slip: wp.array2d[wp.vec3],
):
    # A previous release ends the patch, including any corners that escaped.
    e, i = wp.tid()
    if phase[e, owner[e, i]] == 3:
        captured[e, i] = 0
        slip[e, i] = wp.vec3()


@wp.kernel
def _track(
    tick: int, xyz: wp.array2d[wp.vec3], rotation: wp.array2d[wp.quat],
    mode: wp.array2d[int], poses: wp.array[wp.transform],
    tool: wp.array2d[wp.vec3], orientation: wp.array2d[wp.quat],
    requested: wp.array2d[int], current: wp.array2d[wp.transform],
):
    e, pad = wp.tid()
    tool[e, pad] = xyz[tick, pad]
    orientation[e, pad] = rotation[tick, pad]
    requested[e, pad] = mode[tick, pad]
    if pad == 0:
        current[e, 0] = poses[tick]


@wp.kernel
def _pad_targets(
    origin: wp.vec3, position: wp.array2d[wp.vec3], rotation: wp.array2d[wp.quat],
    phase: wp.array2d[int], tool: wp.array2d[wp.vec3], orientation: wp.array2d[wp.quat],
    requested: wp.array2d[int], invalid: wp.array[int],
):
    e, j = wp.tid()
    x, q, mode = position[e, j], rotation[e, j], phase[e, j]
    if (not wp.isfinite(wp.length(x)) or not wp.isfinite(wp.length(q))
            or wp.length(q) < 1.0e-8 or mode < 0 or mode > 3):
        wp.atomic_max(invalid, e, 2)
        requested[e, j] = 3
        return
    tool[e, j] = x - origin
    orientation[e, j] = wp.normalize(q)
    requested[e, j] = mode


@wp.kernel
def _command(
    requested: wp.array2d[int], enabled: wp.array[int], pressure: wp.array2d[float],
    override: int, limit: float, preload: wp.array2d[float], phase: wp.array2d[int],
    counts: wp.array2d[int], invalid: wp.array[int],
):
    e, pad = wp.tid()
    mode = requested[e, pad]
    if pad < 2:
        if override != 0:
            force = pressure[e, pad]
            if not wp.isfinite(force) or force < 0.0:
                wp.atomic_max(invalid, e, 1)
                force = 0.0
            preload[e, pad] = wp.min(force, limit)
        if enabled[e] == 0 or preload[e, pad] == 0.0:
            mode = 3
        elif phase[e, pad] == 3 and mode == 2 and override != 0:
            # Reapplying force gives one acquisition tick. Contact is required.
            mode = 1
    if phase[e, pad] == 3 and mode < 3:
        counts[e, pad] = 0
    phase[e, pad] = mode


@wp.kernel
def _sample_faces(
    slot: int, positions: wp.array2d[wp.vec3], core: wp.array2d[wp.transform],
    tool: wp.array2d[wp.vec3], rest: wp.array[wp.vec3], area: wp.array[float],
    centers: wp.array2d[wp.vec3], moved: wp.array2d[int],
    pinch: wp.array2d[wp.vec3], weighted: wp.array2d[float], weights: wp.array2d[float],
):
    # Both rest and deformed centers are measured in the flesh frame,
    # relative to the local origin. Translation cancels in the distances.
    e, face = wp.tid()
    inverse = wp.transform_inverse(core[e, 0])
    if face == 0:
        midpoint = 0.5 * (tool[e, 0] + tool[e, 1])
        pinch[e, slot] = wp.transform_point(inverse, midpoint)
    point = wp.vec3()
    reference = wp.vec3()
    distance = float(0.0)
    for j in range(3):
        i = 3 * face + j
        local = wp.transform_point(inverse, positions[e, i])
        point += local / 3.0
        reference += rest[i] / 3.0
        distance += wp.length(local - rest[i]) / 3.0
    moved[e, face] = int(distance > 0.004)
    previous = centers[e, face]
    if slot > 0 and wp.length(previous - reference) > 0.012:
        wp.atomic_add(weighted, e, slot, area[face] * wp.length_sq(point - previous))
        wp.atomic_add(weights, e, slot, area[face])
    centers[e, face] = point


@wp.kernel
def _sample_edges(
    slot: int, positions: wp.array2d[wp.vec3], damage: wp.array2d[float],
    pairs: wp.array[wp.vec2i], faces: wp.array[wp.vec2i],
    moved: wp.array2d[int], body: wp.array[int], first: wp.array2d[int],
    peak: wp.array[float],
):
    e, i = wp.tid()
    if wp.min(damage[e, 2 * i], damage[e, 2 * i + 1]) < 1.0 - 1.0e-6:
        return
    if first[e, i] < 0:
        first[e, i] = slot
    side = faces[i]
    if body[i] and moved[e, side[0]] and moved[e, side[1]]:
        # The edge gap is invariant under a rigid change of coordinates.
        width = float(0.0)
        for j in range(2):
            link = pairs[2 * i + j]
            width += 0.5 * wp.length(positions[e, link[0]] - positions[e, link[1]])
        wp.atomic_max(peak, e, width)


class PeelBatch:
    """Share prescribed inputs, keep material and diagnostic history per world."""

    def __init__(self, task):
        solver = self.solver = task.solver
        self.device = dev = solver.device
        self.rows = b = solver.worlds
        n = solver.num_envs
        self.stride = int(task.cfg["render"]["every"])
        count = max(1, round(task.cfg["sim"]["duration"] / task.dt))
        self.times = np.cumsum(np.full(count, task.dt))
        if not task.cfg.get("robot", {}).get("dynamic", False):
            self.table = self.upload(zip(*(task.commands(t, {}) for t in self.times)))
        self.origin = wp.vec3(*task.origin)
        self.requested = wp.zeros_like(b.phase)
        self.slip = wp.zeros_like(b.offset)
        self.pressure = wp.zeros((n, 2), dtype=float, device=dev)
        self.invalid = wp.zeros(n, dtype=int, device=dev)
        self.enabled = wp.ones(n, dtype=int, device=dev)
        self.areas = wp.array(solver.topology["areas"], dtype=float, device=dev)
        frames = count // self.stride
        self.centers = wp.zeros((n, len(self.areas)), dtype=wp.vec3, device=dev)
        self.moved = wp.zeros((n, len(self.areas)), dtype=int, device=dev)
        self.pinch = wp.zeros((n, frames), dtype=wp.vec3, device=dev)
        self.weighted = wp.zeros((n, frames), dtype=float, device=dev)
        self.weights = wp.zeros_like(self.weighted)
        self.first = wp.full((n, len(solver.edge_faces)), -1, dtype=int, device=dev)
        self.peak = wp.zeros(n, dtype=float, device=dev)
        body = np.zeros(len(solver.edge_faces), dtype=np.int32)
        if task.neck_reading is not None:
            body[:] = task.neck_reading.depth > .007
        self.body = wp.array(body, dtype=int, device=dev)
        for name in ("preload", "tool"):
            wp.copy(b.initial[name], getattr(solver, name))
        solver.reset()
        self.results = []
        self.failures = {}
        self.surface_workers = 1

    def upload(self, columns):
        return tuple(wp.array(np.asarray(data), dtype=dtype, device=self.device)
                     for data, dtype in zip(columns, (wp.vec3, wp.quat, int, wp.transform)))

    def reset(self):
        self.solver.reset()
        for buf in (self.centers, self.moved, self.pinch, self.weighted, self.weights, self.peak,
                    self.pressure, self.invalid, self.requested, self.slip):
            buf.zero_()
        self.first.fill_(-1)
        self.results.clear()
        self.failures.clear()

    def pad_targets(self, inputs):
        names = ("pad_positions_m", "pad_rotations_xyzw", "pad_phases")
        if not any(isinstance(inputs.get(k), wp.array) for k in names):
            return None
        arrays = tuple(inputs.get(k) for k in names)
        for value, key, dtype in zip(arrays, names, (wp.vec3, wp.quat, wp.int32)):
            _require_device(value, key, self.pressure.shape, dtype, self.device)
        return arrays

    def step(self, tick, overrides, robot, time, inputs):
        b = self.rows
        live = "pad_preload_n" in inputs
        if live:
            device_command(inputs["pad_preload_n"], self.pressure, "pad_preload_n")
        if robot is not None:
            robot.advance(time, inputs)
            self.requested.fill_(0 if time < 0.67 else 1 if time < 0.98 else 2)
        else:
            tables, index = self.table, tick
            if overrides is not None and not isinstance(overrides[0], wp.array):
                tables = self.upload(([v] for v in overrides))
                index = 0
            wp.launch(_track, b.phase.shape, inputs=[
                index, *tables, b.tool, b.tool_rotation, self.requested, b.core_pose,
            ], device=self.device)
            if overrides is not None and isinstance(overrides[0], wp.array):
                wp.launch(_pad_targets, self.pressure.shape, inputs=[
                    self.origin, *overrides, b.tool, b.tool_rotation, self.requested, self.invalid,
                ], device=self.device)
        self.solve(live, robot)
        if (tick + 1) % self.stride == 0:
            slot = (tick + 1) // self.stride - 1
            wp.launch(_sample_faces, self.centers.shape, inputs=[
                slot, b.q, b.core_pose, b.tool, self.solver.rest, self.areas, self.centers, self.moved,
                self.pinch, self.weighted, self.weights,
            ], device=self.device)
            wp.launch(_sample_edges, self.first.shape, inputs=[
                slot, b.q, b.damage, self.solver.pairs, self.solver.edge_faces,
                self.moved, self.body, self.first, self.peak,
            ], device=self.device)

    def solve(self, live, robot):
        """Resolve the measured pad commands, slip and two-way load exchange."""
        b = self.rows
        wp.launch(_begin_patch, b.captured.shape, inputs=[
            b.grip_owner, b.captured, b.phase, self.slip,
        ], device=self.device)
        wp.launch(_command, b.phase.shape, inputs=[
            self.requested, self.enabled, self.pressure, int(live), self.solver.preload_n,
            b.preload, b.phase, b.grip_count, self.invalid,
        ], device=self.device)
        self.solver.step()
        wp.launch(slide_patch, b.q.shape, inputs=[
            b.q, b.tool, b.tool_rotation, b.preload, b.grip_count, b.grip_owner,
            b.grip_lambda, b.captured, b.offset, self.slip, self.solver.grip_k,
            self.solver.escape, (self.solver.dt / self.solver.substeps) ** 2,
        ], device=self.device)
        if robot is not None:
            robot.feedback()

    def _verification_views(self, task):
        """Bound the number of pending mesh queries and keep CUDA in the parent."""
        from collections import deque
        from concurrent.futures import ProcessPoolExecutor
        from contextlib import nullcontext
        from multiprocessing import get_context

        from .pith_layer import surface_fit

        workers = min(self.surface_workers, self.solver.num_envs)
        parallel = workers > 1 and task.pith_offsets is not None
        pool = ProcessPoolExecutor(workers, mp_context=get_context("spawn")) if parallel else nullcontext()
        pending = deque()
        with pool as executor:
            for e in range(self.solver.num_envs):
                view = copy(task)
                view.binding = copy(task.binding)
                view.solver = self.solver.world_view(e)
                if not parallel:
                    yield e, view, None
                    continue
                future = executor.submit(surface_fit, *view.surface_inputs())
                pending.append((e, view, future))
                if len(pending) >= 2 * workers:
                    yield pending.popleft()
            yield from pending

    def verify(self, task):
        if self.invalid.numpy().any():
            raise ValueError("invalid pad pose, phase or preload")
        readings = task.robot.readings() if task.robot is not None else None
        # Read the compact at-cadence observations once at verification.
        count = task.physical_steps // self.stride
        times = self.times[self.stride - 1::self.stride][:count]
        pinch = self.pinch.numpy()[:, :count].astype(float) + task.origin
        weighted = self.weighted.numpy()[:, :count]
        weights = self.weights.numpy()[:, :count]
        first = self.first.numpy()
        peak = self.peak.numpy()
        grip = task.cfg["grip"]
        elapsed = times * grip["playback_rate"]
        mid = (elapsed >= .15 * grip["source_pull_s"]) & (elapsed <= .95 * grip["source_pull_s"])
        intervals = mid[1:] & mid[:-1]
        motion = task.cfg.get("verification", {}).get("motion")
        self.results.clear()
        self.failures.clear()
        if task.pith_offsets is not None:
            # Headless runs have no renderer to prepare the immutable rest
            # mapping. Build it once, then keep each world's crack cache local.
            task._ensure_binding()
        for e, view, surface in self._verification_views(task):
            if task.neck_reading is not None:
                view.neck_reading = copy(task.neck_reading)
                onset = np.full(len(first[e]), np.inf)
                broken = first[e] >= 0
                onset[broken] = times[first[e, broken]]
                view.neck_reading.first_break = onset
            if motion and not task.custom_control and not task.cfg.get("stationary_grip", False):
                if "downstroke" in motion and view.neck_reading is not None:
                    depth = -pinch[e] @ view.neck_reading.body_axis
                    view.pinch_path = list(zip(times, pinch[e, :, 2], depth))
                if "maximum_flap_slit_m" in motion:
                    view.peak_flap_slit = float(peak[e])
                if intervals.any():
                    speeds = np.linalg.norm(np.diff(pinch[e], axis=0), axis=1) / np.diff(times)
                    view.minimum_grip_speed = float(speeds[intervals].min())
                used = intervals & (weights[e, 1:] > 0)
                if used.any():
                    rms = np.sqrt(weighted[e, 1:][used] / weights[e, 1:][used])
                    view.peak_flap_speed = float(np.max(rms / np.diff(times)[used]))
            measured = None if surface is None else surface.result()
            robot = next(readings) if readings is not None else None
            result = {}
            try:
                result = view.verify_world(measured)
                if task.robot is not None:
                    task.robot.verify(result, task.time, robot)
            except RuntimeError as exc:
                self.failures[e] = str(exc)
            self.results.append(result)
        if self.failures:
            first = next(iter(self.failures))
            raise RuntimeError(f"banana world {first} failed: {self.failures[first]}")
        return self.results[0]
