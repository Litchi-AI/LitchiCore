"""Torch interface for independent CUDA batches of the granular bag task."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml

from . import grain_contacts, training_dynamics as physics
from .geometry import GeometrySpec, build_bag
from .motion import MotionSpec, emission_schedule, grip_offset


def _canvas_mass(geometry, settings):
    # Lump triangle areas onto the original mesh, including the doubled hem.
    points = geometry.rest_vertices_world_m
    faces = points[geometry.triangles]
    a = faces[:, 1] - faces[:, 0]
    b = faces[:, 2] - faces[:, 0]
    area = 0.5 * np.linalg.norm(np.cross(a, b), axis=1)
    hem = faces[:, :, 2] >= points[:, 2].max() - settings["rim_width_m"]
    multiplier = 1.0 + (settings["rim_density_multiplier"] - 1.0) * hem.mean(axis=1)
    return float((area * multiplier).sum() * settings["cloth_density_kg_m2"])


def _model(cfg, scale, seed, dt):
    geometry = GeometrySpec(**cfg["geometry"])
    settings = cfg["physics"]
    coupling = cfg["coupling"]
    motion = MotionSpec(**cfg["motion"])
    m = physics.Model()
    m.n = settings["grain_count"] // scale**3
    m.dt = dt
    m.mass = settings["grain_density_kg_m3"] * (2.0 * scale * settings["radius_m"])**3
    m.bag_mass = _canvas_mass(build_bag(geometry), settings)
    # Match each quadrature volume with a sphere. The native 2.7 mm
    # contact radius only supplements a bulk solve that also carries volume.
    m.radius = scale * settings["radius_m"] * np.cbrt(6.0 / np.pi)
    m.stiffness = scale * coupling["grain_contact_ke_n_m"]
    # DEM dissipates impacts directly, with no MPM bulk dissipation.
    m.damping = 0.65 * np.sqrt(m.stiffness * m.mass)
    m.width = geometry.width_m
    m.depth = geometry.depth_m
    m.height = geometry.height_m
    m.rest = geometry.bottom_z_m
    m.lift = motion.lift_m
    m.friction = coupling["grain_wall_friction"]
    m.grip_mu = settings["grip_friction"]
    m.compression = settings["grip_normal_n"]
    m.rate = m.n / (motion.fill_end_s - motion.fill_start_s)
    if (m.n * scale**3 != settings["grain_count"] or m.rate * dt >= 1.0 or
            dt * np.sqrt(2.0 * m.stiffness / m.mass) > 0.5):
        raise ValueError("Incompatible grain count, emitter rate or contact timestep")
    lanes = 1 if scale > 1 else motion.emitter_lanes_per_outlet
    inlet = replace(motion, emitter_lanes_per_outlet=lanes, seed=motion.seed + seed)
    _, p, v = emission_schedule(m.n, scale * settings["radius_m"], inlet)
    m.source = wp.array(p, dtype=wp.vec3)
    m.velocity = wp.array(v, dtype=wp.vec3)
    return m, motion


def _commands(motion, dt, horizon):
    # Demonstration inputs only. Neither integration nor scoring reads this table.
    t = np.arange(horizon + 1) * dt
    q = np.stack([grip_offset(time, motion)[0] for time in t])
    velocity = np.diff(q, axis=0) / dt
    cmd = np.ones((horizon, 7), np.float32)
    cmd[:, 2] = np.where((t[:-1] >= motion.fill_start_s) & (t[:-1] < motion.fill_end_s + dt), 1, -1)
    cmd[:, 3] = velocity[:, 2] / 0.25
    cmd[:, 4] = velocity[:, 0] / 0.75
    cmd[:, 5:] = q[:-1, [2, 0]]
    return cmd


class TrainingBatch:
    """Mass-preserving DEM training profile. Set native_grains for a resolution check."""

    action_dim = 5
    obs_dim = 28
    horizon = 480
    dt = 1.0 / 30.0

    def __init__(self, num_envs, device, seed=0, *, native_grains=False):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Granular bag training requires a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("num_envs must be a positive integer")
        self.num_envs = num_envs
        cfg = yaml.safe_load(Path(__file__).with_name("config_mpm_vbd.yaml").read_text())
        self.substeps = 128 if native_grains else 64
        scale = 1 if native_grains else 4
        wp.init()
        self.cuda = wp.device_from_torch(self.device)
        with wp.ScopedDevice(self.cuda):
            self.model, motion = _model(cfg, scale, int(seed), self.dt / self.substeps)
            self._allocate(native_grains)
            wp.load_module(module=physics, device=self.cuda)
            if native_grains:
                wp.load_module(module=grain_contacts, device=self.cuda)
            with wp.ScopedCapture(device=self.cuda, force_module_load=False) as capture:
                self._record_step()
            self._graph = capture.graph
            # The graph is replayed directly on the caller's Torch stream.
            wp.synchronize_device(self.cuda)
        self._table = torch.as_tensor(_commands(motion, self.dt, self.horizon), device=self.device)
        self._all = torch.ones(num_envs, device=self.device, dtype=torch.bool)
        self._clock = wp.to_torch(self.state.tick)
        self._jaw = wp.to_torch(self.state.jaw)
        self._input = wp.to_torch(self._action)
        self._outputs = tuple(wp.to_torch(a) for a in (self._obs, self._reward, self._success, self._failure))

    def _allocate(self, native_grains):
        n, m = self.num_envs, self.model
        count = n * m.n
        if count > np.iinfo(np.int32).max:
            raise ValueError("Grain indices exceed signed int32 capacity")
        self.state = s = physics.State()
        s.q = wp.empty(count, dtype=wp.vec3)
        s.v = wp.empty_like(s.q)
        s.active = wp.empty(count, dtype=int)
        s.reaction = wp.empty(count, dtype=wp.vec4)
        self._grid = self._partial = None
        if native_grains:
            self._partial = wp.empty((n, 64), dtype=wp.vec4)
            # Reuse the demo's row-isolated spatial hash for the large rows.
            ids = np.arange(count, dtype=np.int32).reshape(n, m.n)
            self._grid = grain_contacts.GrainNormalContacts(
                ids, m.mass, m.radius, m.stiffness, m.damping, 1, m.dt, self.cuda)
            s.pair = self._grid.forces
        else:
            s.pair = wp.empty_like(s.q)
        s.bag = wp.empty(n, dtype=wp.vec4)
        s.speed = wp.empty_like(s.bag)
        s.jaw = wp.empty_like(s.bag)
        s.load = wp.empty_like(s.bag)
        s.normal = wp.empty(n, dtype=wp.vec2)
        s.demand = wp.empty_like(s.normal)
        s.peak = wp.empty_like(s.normal)
        s.lost = wp.empty(n, dtype=wp.vec2i)
        s.admitted = wp.empty(n, dtype=int)
        s.blocked = wp.empty(n, dtype=int)
        s.meter = wp.empty(n, dtype=float)
        s.travel = wp.empty(n, dtype=float)
        s.potential = wp.empty(n, dtype=float)
        s.tick = wp.empty(n, dtype=int)
        self._action = wp.empty((n, self.action_dim), dtype=float)
        self._obs = wp.empty((n, self.obs_dim), dtype=float)
        self._reward = wp.empty(n, dtype=float)
        self._success = wp.empty(n, dtype=wp.bool)
        self._failure = wp.empty(n, dtype=wp.bool)

    def _record_step(self):
        m, s, n, grid = self.model, self.state, self.num_envs, self._grid
        s.blocked.zero_()
        for _ in range(self.substeps):
            wp.launch(physics.drive, n, inputs=[m, s, self._action])
            if grid is None:
                wp.launch(physics.pairs, (n, m.n), inputs=[m, s])
            else:
                grid.heads.fill_(-1)
                wp.launch(grain_contacts._insert, n * m.n, inputs=[
                    grid.ids, m.n, grid.diameter, s.q, s.active, 1, grid.heads, grid.links, grid.cells])
                wp.launch(grain_contacts._normal_forces, n * m.n, inputs=[
                    grid.ids, m.n, grid.heads, grid.links, grid.cells, s.q, s.v, s.active, 1,
                    grid.diameter, m.stiffness, m.damping, s.pair])
            wp.launch(physics.grains, (n, m.n), inputs=[m, s])
            if grid is not None:
                wp.launch(physics.sum_reactions, self._partial.shape, inputs=[m, s, self._partial])
            wp.launch(physics.bag, n, inputs=[m, s, self._partial])
        wp.launch(physics.measure, n, inputs=[
            m, s, self.dt, self._obs, self._reward, self._success, self._failure])

    def _stream(self):
        return wp.stream_from_torch(torch.cuda.current_stream(self.device))

    def reset(self, mask=None):
        mask = self._all if mask is None else mask
        if mask.shape != (self.num_envs,) or mask.dtype != torch.bool or mask.device != self.device:
            raise ValueError("Expected a boolean reset mask of length num_envs on the batch device")
        wp.launch(physics.reset, (self.num_envs, self.model.n),
                  inputs=[self.model, self.state, wp.from_torch(mask.contiguous()), self._obs],
                  device=self.cuda, stream=self._stream())

    def observe(self):
        return self._outputs[0].clone()

    def nominal_actions(self):
        # Track the commanded carriage path. A small velocity bias would
        # otherwise accumulate throughout the entire fill and lift.
        row = self._table.index_select(0, self._clock.clamp_max(self.horizon - 1))
        command = row[:, :5].contiguous()
        error = row[:, 5:] - self._jaw[:, :2].flip(1)
        error -= error.clamp(-0.0001, 0.0001)
        command[:, 3].add_(error[:, 0], alpha=5.0 / 0.25)
        command[:, 4].add_(error[:, 1], alpha=5.0 / 0.75)
        return command.clamp_(-1., 1.)

    @torch.no_grad()
    def step(self, actions):
        if (actions.shape != (self.num_envs, self.action_dim) or actions.dtype != torch.float32
                or actions.device != self.device):
            raise ValueError("Expected CUDA float32 actions with shape [num_envs, action_dim]")
        torch.clamp(actions, -1.0, 1.0, out=self._input)
        wp.capture_launch(self._graph, stream=self._stream())
        return tuple(t.clone() for t in self._outputs[1:])

    def close(self):
        if self._graph is not None:
            torch.cuda.synchronize(self.device)
            self._graph = self._grid = self._partial = self.state = self.model = None
            self._table = self._all = self._clock = self._jaw = self._input = self._outputs = None
            self._action = self._obs = self._reward = self._success = self._failure = None
