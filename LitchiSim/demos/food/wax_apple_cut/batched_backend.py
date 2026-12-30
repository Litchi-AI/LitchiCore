"""CUDA training from physical pickup to the first certified disconnection."""

from collections.abc import Mapping

import numpy as np
import torch
import warp as wp

from litchisim.engine.backend.custom.voxel_components import VoxelComponents
from litchisim.engine.backend.custom.voxel_cut import VoxelSweeps

from . import batched_fracture as cut
from .batched_contact import ContactBatch
from .cutting_load import CuttingLoad
from .device import _record_pose
from .device_control import D


@wp.kernel(enable_backward=False)
def _reset_grid(ids: wp.array(dtype=wp.int64), body: wp.array(dtype=float),
                distance: wp.array2d(dtype=float), field: wp.array2d(dtype=float),
                columns: wp.array2d(dtype=int),
                removed: wp.array(dtype=int), status: wp.array2d(dtype=int),
                normal: wp.array(dtype=wp.vec3),
                velocity: wp.array(dtype=wp.vec3)):
    row, i = wp.tid()
    e = int(ids[row])
    distance[e, i] = 1.e6
    field[e, i] = body[i]
    if i == 0:
        removed[e] = 0
        for j in range(3):
            status[e, j] = 0
        normal[e] = wp.vec3(1., 0., 0.)
        velocity[e] = wp.vec3()
    if i < columns.shape[1]:
        columns[e, i] = 0


class BatchedWaxAppleCutBackend:
    """One Newton world per policy. Only immutable geometry and pickup are shared."""

    accepts_torch = True
    supports_snapshot_reset = True
    view_up = "z"

    def __init__(self, world, controller, diagnostic, direction, minimum, *, num_envs):
        n = self.num_envs = int(num_envs)
        self.device = d = world.interval.device
        self.torch_device = torch.device(str(d))
        if n < 1 or not d.is_cuda:
            raise ValueError("wax-apple training requires a positive batch size and CUDA")
        self.physics_dt = world.dt
        cfg, fruit = world.cfg["rl"], world.cfg["fruit"]
        self.minimum = minimum
        self.threshold = float(controller.params.threshold)
        self.min_clearance = float(world.cfg["task"]["minimum_blade_hand_clearance"])
        self.radius = float(fruit["kerf_radius"])
        self.samples = int(fruit["sweep_samples"])
        self.every = int(fruit["connectivity_every"])
        self.lower = wp.vec3d(*cfg["knife_workspace_lower"])
        self.upper = wp.vec3d(*cfg["knife_workspace_upper"])
        self.direction = wp.vec3d(*direction)
        self.origin = wp.vec3d(*world.initial_center)
        self.profile = world.interval.profile
        self.s = diagnostic.params
        volume = world.volume
        self.spacing = volume.voxel_size
        self.initial_count = volume.initial_inside_voxel_count
        self.dimensions = volume.dimensions
        nx, ny, nz = self.dimensions
        self.cells = nx*ny*nz
        # Current distances and the last committed field must stay distinct.
        # First-contact and union-find storage is scratch, needed only during a
        # check. Reuse it across fixed-size batches in the same CUDA graph.
        tile = min(256, n)
        required = (n * (self.cells * 8 + ny * nz * 4)
                    + tile * (self.cells * 4 + len(volume.device_vertices) * 32))
        if required > d.total_memory:
            raise MemoryError(f"{n} wax-apple worlds require at least {required} bytes for "
                              f"voxel and visibility buffers alone, device capacity is {d.total_memory}")
        if self.cells * max(self.dimensions) >= 2**31 or self.every < 1:
            raise ValueError("unsupported voxel moment range or connectivity interval")
        mask = volume.initial_body_field.reshape(self.dimensions) > 0
        if mask[1:-1, 1:-1, 1:-1].sum() != mask.sum():
            raise ValueError("wax-apple connectivity needs one empty voxel of exterior padding")
        self.projected = int(mask.any(axis=0).sum())
        self.sweeps = VoxelSweeps(volume._body_field, self.dimensions, volume.bounds_lower,
                                  self.spacing, worlds=n)
        self.columns = wp.empty((n, ny*nz), dtype=int, device=d)
        # Rendering can remesh its own volume without moving these initial vertices.
        self.vertices = wp.clone(volume.device_vertices)
        self.keys = wp.empty((tile, len(self.vertices)), dtype=D, device=d)
        self.points = wp.empty(self.keys.shape, dtype=wp.vec3d, device=d)
        self.moments = wp.empty((tile, 2, 3), dtype=int, device=d)
        self.bridge = wp.empty(tile, dtype=int, device=d)
        topology = VoxelComponents(self.dimensions, worlds=tile,
                                   capacity=self.initial_count//minimum+1, device=d)
        self.tiles = []
        for first in range(0, n, tile):
            last = min(first + tile, n)
            rows = last - first
            t = topology
            if rows != tile:
                # The last partial batch can use the initial rows of scratch.
                t = topology.view(rows)
            self.tiles.append((first, last, t))
        self.nodes = controller.nodes
        self.faces = wp.array(world.knife_mesh.faces, dtype=wp.vec3i, device=d)
        self.mesh = wp.Mesh(points=wp.array(world.knife_mesh.vertices, dtype=wp.vec3, device=d),
                            indices=wp.array(world.knife_mesh.faces.ravel(), dtype=int, device=d))
        self.m = m = cut.Measurements()
        for name in ("frame", "damage_frames", "active", "check", "separated", "coverage",
                     "held", "loaded", "support_lost", "seen", "failure"):
            setattr(m, name, wp.empty(n, dtype=int, device=d))
        for name in ("clearance", "closest", "support", "min_support", "grip_error", "aligned", "visible2",
                     "first_gap", "peak_push"):
            setattr(m, name, wp.empty(n, dtype=D, device=d))
        m.center = wp.empty(n, dtype=wp.vec3d, device=d)
        m.path = wp.empty((n, 4), dtype=wp.vec3d, device=d)
        m.edges = wp.empty((n, 2, len(self.profile)), dtype=wp.vec3, device=d)
        m.boxes = wp.empty((n, len(self.s.parts)), dtype=wp.transformd, device=d)
        m.separation = wp.empty(n, dtype=float, device=d)
        self.previous = wp.empty((n*2, 4), dtype=D, device=d)
        self.command = wp.empty(n, dtype=wp.vec3, device=d)
        self.worlds = wp.array(np.arange(n, dtype=np.int64), device=d)
        self.rigid = ContactBatch(world, controller, n)
        self.cutting = CuttingLoad(self.rigid, self.sweeps, self.origin, self.radius, cfg)
        self._stream = wp.Stream(d)
        self.reset()
        # The uncaptured MuJoCo Warp solver reads its convergence flag on the
        # host. Compile against a disposable pickup copy, restore all worlds and
        # use a conditional CUDA graph even for the first policy tick.
        caller = wp.stream_from_torch(torch.cuda.current_stream(self.torch_device))
        self._stream.wait_stream(caller)
        with wp.ScopedStream(self._stream):
            self._advance()
            with wp.ScopedCapture(device=d) as capture:
                self._advance()
            self.graph = capture.graph
        caller.wait_stream(self._stream)
        self.reset()
        self.set_knife_velocity(torch.as_tensor(cfg.get("initial_knife_velocity", [0.]*3),
                                                 device=self.torch_device).expand(n, 3))

    def set_knife_velocity(self, velocity):
        value = torch.as_tensor(velocity, dtype=torch.float32, device=self.torch_device)
        if self.num_envs == 1 and value.shape == (3,):
            value = value[None]
        if value.shape != (self.num_envs, 3):
            raise ValueError("expected one world XYZ wrist velocity per environment")
        wp.to_torch(self.command).copy_(value.detach())

    def _measure(self, ids, previous):
        r = self.rigid
        wp.launch(cut.geometry, (len(ids), len(self.s.parts)), device=self.device, inputs=[
            ids, r.controller.geometry, self.s, self.m, r.controller.states, r.loads,
            r.a.body_q, previous, r.tool, r.stride, self.direction])
        wp.launch(cut.clearance, (len(ids), len(self.s.parts), 128), device=self.device,
                  inputs=[ids, self.s, self.m])

    def reset(self, env_ids=None):
        d, w = self.device, self.sweeps
        ids = wp.to_torch(self.worlds) if env_ids is None else torch.as_tensor(
            env_ids, dtype=torch.long, device=self.torch_device).flatten().contiguous()
        if ids.numel() == 0:
            return
        torch._assert_async(((ids >= 0) & (ids < self.num_envs)).all(), "invalid wax-apple reset index")
        # Make all Torch command writes and subsequent observations ordered with Warp.
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(self.torch_device)), sync_exit=True):
            indices = wp.from_torch(ids)
            self.rigid.reset(indices)
            self.cutting.reset(indices)
            wp.launch(cut.reset, len(ids), device=d, inputs=[indices, self.rigid.action.center, self.m])
            wp.launch(_reset_grid, (len(ids), self.cells), device=d, inputs=[
                indices, w.body, w.distance, w.combined, self.columns,
                w.removed, w.status, w.normal, self.command])
            self._measure(indices, None)

    def _advance(self):
        r, n, d = self.rigid, self.num_envs, self.device
        m, w = self.m, self.sweeps
        wp.launch(cut.command, n, device=d, inputs=[
            m, self.command, self.physics_dt, self.lower, self.upper])
        wp.launch(_record_pose, n, device=d, inputs=[r.a.body_q, r.tool, r.stride, self.previous])
        for row in range(2):
            if row == 1:
                r.advance(m.center, m.separated, self.cutting)
            wp.launch(cut.material_edge, (n, len(self.profile)), device=d, inputs=[
                m, r.a.body_q, r.fruit, r.tool, r.stride, self.profile, self.origin, row])
        self._measure(self.worlds, self.previous)
        for first, last, _ in self.tiles:
            dim = (last-first, len(self.vertices))
            wp.launch(cut.surface_distances, dim, device=d, inputs=[
                m, first, self.s, self.vertices, r.a.body_q, r.fruit, r.tool, r.stride,
                self.origin, self.points, self.keys])
            wp.launch(cut.visible, dim, device=d, inputs=[
                m, first, self.points, self.keys, self.mesh.id, self.nodes, self.faces,
                self.radius+self.spacing, self.spacing*.5])
        wp.launch(cut.gate, n, device=d, inputs=[m, r.overflow, self.spacing*.5])
        w.advance(m.edges, radius=self.radius, sweep_samples=self.samples, active=m.active,
                  removal=self.cutting.state.removal)
        self.cutting.prepare(m.edges)
        wp.launch(cut.schedule, n, device=d, inputs=[m, w.status, w.removed, r.start, self.every])
        wp.launch(cut.projection, w.shape, device=d, inputs=[
            m, w.status, w.body, w.combined, self.columns])
        for first, last, t in self.tiles:
            t.compute(w.combined[first:last], min_voxels=self.minimum, active=m.check[first:last])
            self.moments.zero_()
            self.bridge.zero_()
            wp.launch(cut.components, t.shape, device=d, inputs=[
                t.count, t.pairs, t.tree, *self.dimensions[1:], self.moments, self.bridge])
            wp.launch(cut.split, last-first, device=d, inputs=[
                m, first, t.count, t.pairs, self.moments, self.bridge, self.spacing])

    def step(self):
        caller = wp.stream_from_torch(torch.cuda.current_stream(self.torch_device))
        self._stream.wait_stream(caller)
        wp.capture_launch(self.graph, stream=self._stream)
        caller.wait_stream(self._stream)

    def read_signals(self) -> Mapping[str, torch.Tensor]:
        r, m, n = self.rigid, self.m, self.num_envs
        def values(data):
            return wp.to_torch(data).to(torch.float32)

        poses = values(r.a.body_q).view(n, r.stride, 7)
        velocities = values(r.a.body_qd).view(n, r.stride, 6)
        forces = values(r.loads).view(n, 12, 4)[:, :, :3]
        magnitude = torch.linalg.vector_norm(forces, dim=-1)
        clearance = values(m.clearance)
        minimum = values(m.closest)
        separated = values(m.separated)
        held, loaded = values(m.held), values(m.loaded)
        damage = values(self.sweeps.removed) / self.initial_count
        invalid = ((values(r.overflow) != 0) | (values(self.sweeps.status)[:, 2] != 0)
                   | ~torch.isfinite(poses).all(dim=(1, 2)) | ~torch.isfinite(forces).all(dim=(1, 2)))
        # Keep the scripted task's grip, load, alignment and safety checks.
        success = ((separated == 1) & (held == 1) & (loaded == 1)
                   & (values(m.damage_frames) >= 2) & (values(m.support_lost) == 0)
                   & (values(m.first_gap) >= 0) & (values(m.first_gap) <= .5*self.spacing)
                   & (values(m.peak_push) <= .05) & (values(m.seen) == 30)
                   & (values(m.grip_error) <= .012) & (values(m.aligned) >= .995)
                   & (minimum >= self.min_clearance) & (values(m.min_support) >= self.min_clearance)
                   & (values(m.failure) == 0) & ~invalid)
        return {
            "knife_pos": poses[:, r.tool, :3].clone(),
            "knife_velocity": velocities[:, r.tool, :3].clone(),
            "fruit_pos": poses[:, r.fruit, :3].clone(),
            "tactile_force": forces[:, :5].sum(1),
            "contact_count": (magnitude[:, :5] >= self.threshold).sum(1).float(),
            "support_forces": magnitude[:, :5],
            "knife_forces": magnitude[:, 5:11],
            "support_loaded": held,
            "knife_loaded": loaded,
            "damage_fraction": damage,
            "cutting_work_j": values(self.cutting.state.work).clone(),
            "peak_cutting_force_n": values(self.cutting.state.peak).clone(),
            "cut_coverage": values(m.coverage) / self.projected,
            "cut_separation": values(m.separation).clone(),
            "separated": separated,
            "success": success.float(),
            "blade_hand_clearance": clearance,
            "blade_hand_penetration": (-minimum).clamp_min(0.),
            "blade_hand_collision": (minimum <= 0.).float(),
            "minimum_blade_hand_clearance": minimum,
            "minimum_support_clearance": values(m.min_support),
            "cut_plane_alignment": values(m.aligned),
            "ik_failure": values(m.failure),
            "invalid_physics": invalid.float(),
        }

    def scene_step(self, _time, inputs):
        if "knife_v" in inputs:
            self.set_knife_velocity(inputs["knife_v"])
        self.step()

    def verify(self):
        success = self.read_signals()["success"]
        if not bool(success.all()):
            raise AssertionError(f"wax-apple task failed in worlds {(success == 0).nonzero().flatten().tolist()}")

    def display(self, world, controller):
        """Mirror the current first world for an explicitly requested visual frame."""
        wp.synchronize_stream(self._stream)
        wp.copy(world.solver.state_0.body_q, self.rigid.a.body_q, count=self.rigid.stride)
        controller.states = self.rigid.controller.states[:2]
        controller.latest_loads = self.rigid.loads[:12]
        volume = world.volume
        wp.copy(volume._combined_field, self.sweeps.combined[0])
        wp.copy(volume._removed, self.sweeps.removed, count=1)
        volume._rebuild_surface()

    def close(self):
        self.graph = None
