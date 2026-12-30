"""Live CUDA training model for carrying three mandarins in a PE bag."""

from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml

from .carrier import BLOCK, carrier
from .pattern import FPS, pattern, tracks


@wp.struct
class Material:
    adj: wp.array2d(dtype=wp.vec3)
    bend: wp.array2d(dtype=wp.vec2)
    bend_ke: float
    bend_kd: float
    mass: wp.array(dtype=float)
    travel: float
    lift: float
    limit: float
    count: int
    pin0: int
    pin1: int
    steps: int
    iterations: int
    h: float
    damping: float
    drag: float
    ke: float
    kd: float
    compression: float
    contact: float
    gap: float
    floor: float
    mu: float
    normal: float
    pad_mu: float
    sx: float
    sy: float
    sz: float
    r0: float
    r1: float
    r2: float


@wp.struct
class State:
    q: wp.array2d(dtype=wp.vec3)
    v: wp.array2d(dtype=wp.vec3)
    prev_vz: wp.array2d(dtype=float)
    jaw: wp.array2d(dtype=wp.vec3)
    drive: wp.array2d(dtype=wp.vec3)
    slip: wp.array2d(dtype=wp.vec3)
    demand: wp.array2d(dtype=float)
    released: wp.array2d(dtype=wp.int32)
    strain: wp.array(dtype=float)
    bottom: wp.array(dtype=float)


@wp.func_native(Path(__file__).with_name("film.cuh").read_text())
def _solve(mat: Material, state: State, command: wp.array2d(dtype=float), world: int):
    ...


@wp.kernel(enable_backward=False)
def _advance(mat: Material, state: State, command: wp.array2d(dtype=float)):
    world, lane = wp.tid()
    _solve(mat, state, command, world)


@wp.struct
class Feedback:
    start_x: wp.array(dtype=float)
    previous: wp.array2d(dtype=float)
    peak: wp.array(dtype=float)
    carried: wp.array(dtype=float)
    obs: wp.array2d(dtype=float)
    reward: wp.array(dtype=float)
    success: wp.array(dtype=wp.bool)
    failure: wp.array(dtype=wp.bool)


@wp.kernel(enable_backward=False)
def _measure(mat: Material, state: State, result: Feedback, initial: int):
    e = wp.tid()
    for j in range(2):
        for axis in range(3):
            result.obs[e, j*3 + axis] = 2.0 * state.jaw[e, j][axis]
            result.obs[e, 6 + j*3 + axis] = 3.0 * state.drive[e, j][axis]
        result.obs[e, 12 + j] = 0.25 * state.demand[e, j]
        result.obs[e, 14 + j*2] = 100.0 * state.slip[e, j][0]
        result.obs[e, 15 + j*2] = 100.0 * state.slip[e, j][2]
        result.obs[e, 18 + j] = float(state.released[e, j])

    center = wp.vec3()
    high = float(0.0)
    speed2 = float(0.0)
    gap = float(1.0)
    radii = wp.vec3(mat.r0, mat.r1, mat.r2)
    for j in range(3):
        q = state.q[e, mat.count + j]
        v = state.v[e, mat.count + j]
        center += q / 3.0
        gap = wp.min(gap, q[2] - 0.94*radii[j])
        high = wp.max(high, q[2])
        speed2 = wp.max(speed2, wp.dot(v, v))
        for axis in range(3):
            result.obs[e, 20 + j*3 + axis] = 4.0 * q[axis]
            result.obs[e, 29 + j*3 + axis] = 2.0 * v[axis]

    # Track one continuous flight, including its landing. A new takeoff
    # replaces the previous flight. Motion along the table never contributes.
    x = center[0]
    carried = result.carried[e]
    peak = wp.max(result.peak[e], gap)
    if initial != 0:
        result.start_x[e] = x
    elif gap > 0.04:
        if result.previous[e, 1] > 0.04:
            carried += x - result.previous[e, 0]
        else:
            carried = 0.0
            peak = gap
    result.carried[e] = carried
    result.peak[e] = peak
    transfer = x - result.start_x[e]
    result.obs[e, 38] = 6.0 * gap
    result.obs[e, 39] = transfer / mat.travel
    result.obs[e, 40] = 6.0 * peak
    result.obs[e, 41] = 10.0 * state.strain[e]
    result.obs[e, 42] = 6.0 * state.bottom[e]
    result.obs[e, 43] = carried / mat.travel

    left = state.jaw[e, 0]
    right = state.jaw[e, 1]
    separation = right - left
    collision = (wp.abs(separation[0]) < 0.0435 and wp.abs(separation[1]) < 0.0325
                 and wp.abs(separation[2]) < 0.064)
    failed = (state.released[e, 0] != 0 or state.released[e, 1] != 0
              or state.strain[e] > 0.18 or collision)
    settled = gap < 0.012 and high < 0.10 and speed2 < 0.01
    placed = wp.abs(transfer-mat.travel) < 0.25*mat.travel and wp.abs(center[1]) < 0.08
    spread = separation[0] > 0.16 and wp.max(left[2], right[2]) < 0.34
    result.failure[e] = failed
    result.success[e] = (not failed and settled and placed and spread and
                         peak >= mat.lift and carried > 0.6*mat.travel)

    # Potential differences reward the measured lift and airborne delivery.
    # A hold in a fixed pose earns nothing. No clock or completion bonus.
    lift = wp.clamp(gap / 0.14, 0.0, 1.0)
    distance = wp.max(wp.abs(mat.travel-carried), wp.abs(mat.travel-transfer))
    progress = 1.0 - distance/mat.travel
    near = wp.clamp((progress - 0.55) / 0.35, 0.0, 1.0)
    height = wp.clamp(0.5*(left[2]+right[2])-0.305, -0.06, 0.10)
    value = 1.6*lift + 4.0*progress + 2.8*near*(1.0-lift)
    value += 2.0*height - 2.0*wp.abs(separation[0] - (0.09 + 0.102*near))
    value -= 2.0*wp.abs(separation[2]) + 2.0*wp.abs(center[1])
    penalty = wp.max(0.0, state.strain[e]-mat.limit)
    result.reward[e] = value - result.previous[e, 2] - penalty - 2.0*float(failed)
    result.previous[e, 0] = x
    result.previous[e, 1] = gap
    result.previous[e, 2] = value


class TrainingBatch:
    """One independent dynamic carrier per CUDA block, stepped at 24 Hz."""

    action_dim = 8
    obs_dim = 44
    horizon = FPS * 6 - 1
    dt = 1.0 / FPS
    speed = (0.36, 0.15, 0.38)
    substeps = 12
    iterations = 8

    def __init__(self, num_envs, device, seed=0):
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("expected a positive number of bags")
        self.num_envs = num_envs
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("plastic bag training requires CUDA")
        self.device = torch.empty(0, device=device).device
        wp.init()
        self._device = wp.device_from_torch(self.device)
        cfg = yaml.safe_load((Path(__file__).resolve().parents[3] / "configs/plastic_bag.yaml").read_text())
        g = self.grid = carrier(cfg)
        film, motion, contact = cfg["film"], cfg["motion"], cfg["colliders"]
        self.travel = motion["travel_m"]
        self.lift = cfg["verification"]["min_lift_m"]
        self.limit = cfg["verification"]["max_strain_p99"]
        self.count = g["count"]

        def tensor(a):
            return torch.as_tensor(a, device=self.device, dtype=torch.float32)

        mat = self.material = Material()
        mat.travel, mat.lift, mat.limit = self.travel, self.lift, self.limit
        mat.count, mat.pin0, mat.pin1 = self.count, *map(int, g["pins"])
        mat.steps, mat.iterations, mat.h = self.substeps, self.iterations, self.dt / self.substeps
        mat.ke, mat.kd = film["spring_ke_n_m"], film["spring_kd_n_s_m"]
        mat.compression = film["compression"]
        mat.drag = film["air_drag_kg_m3"] / film["areal_density_kg_m2"]
        mat.damping = motion["damping_per_s"]
        mat.contact, mat.mu = contact["contact_ke"], contact["friction"]
        mat.floor = film["contact_radius_m"]
        mat.gap = mat.floor + cfg["self_contact"]["self_contact_margin_m"]
        mat.normal, mat.pad_mu = motion["grip_normal_n"], motion["grip_friction"]
        mat.sx, mat.sy, mat.sz = self.speed
        mat.r0, mat.r1, mat.r2 = map(float, g["radii"])
        mat.adj = wp.from_torch(tensor(g["adj"]), dtype=wp.vec3)
        mat.bend = wp.from_torch(tensor(g["bend"]), dtype=wp.vec2)
        mat.bend_ke, mat.bend_kd = film["bending_ke"], film["bending_kd"]
        mat.mass = wp.from_torch(tensor(g["mass"]))
        self.radii = tensor(0.94*g["radii"])

        # Only the actuator input uses the demonstration clock.
        fine = pattern(film["cell_m"])
        targets = tracks(fine, motion, self.horizon).mean(axis=2)
        commands = np.ones((self.horizon, 2, 4), np.float32)
        commands[:, :, :3] = np.diff(targets, axis=0) / self.dt / np.asarray(self.speed)
        if np.abs(commands).max() > 1.0:
            raise ValueError("native jaw motion exceeds normalized velocity limits")
        self._nominal = tensor(commands.reshape(self.horizon, self.action_dim))
        n = self.num_envs
        self.q = tensor(g["positions"]).repeat(n, 1, 1)
        self.v = torch.zeros_like(self.q)
        self.prev_vz = torch.full((n, BLOCK), 9.81*mat.h, device=self.device, dtype=torch.float32)
        self.jaw = tensor(g["positions"][g["pins"]]).repeat(n, 1, 1)
        self.drive = torch.zeros_like(self.jaw)
        self.slip = torch.zeros_like(self.jaw)
        self.released = torch.zeros((n, 2), dtype=torch.int32, device=self.device)
        self.demand = torch.zeros((n, 2), dtype=torch.float32, device=self.device)
        self.strain = torch.zeros(n, dtype=torch.float32, device=self.device)
        self.bottom = torch.zeros_like(self.strain)
        self.ticks = torch.zeros(n, dtype=torch.int64, device=self.device)
        self._state = State()
        for name in State.vars:
            t = getattr(self, name)
            setattr(self._state, name, wp.from_torch(t, dtype=wp.vec3 if t.ndim == 3 else None))
        self._command = torch.zeros((n, 8), device=self.device, dtype=torch.float32)
        self._command[:, 3::4] = 1.
        self._input = wp.from_torch(self._command)
        # A physical preroll with held jaws, saved only as a reset state.
        # Leave world zero nominal as in the native benchmark.
        rng = torch.Generator(device=self.device).manual_seed(int(seed))
        self.fruit_v[1:, :, 0].uniform_(-.005, .005, generator=rng)
        for _ in range(cfg["solver"]["preroll_frames"]):
            self._integrate()
        self.start_x = torch.empty_like(self.strain)
        self.peak = torch.zeros_like(self.strain)
        self.carried = torch.zeros_like(self.strain)
        self.previous = torch.zeros((n, 3), dtype=torch.float32, device=self.device)
        self.obs = torch.empty((n, self.obs_dim), dtype=torch.float32, device=self.device)
        self.reward = torch.empty_like(self.strain)
        self.success = torch.empty(n, dtype=torch.bool, device=self.device)
        self.failure = torch.empty_like(self.success)
        self._feedback = Feedback()
        for name in Feedback.vars:
            setattr(self._feedback, name, wp.from_torch(getattr(self, name)))
        self._measure(1)
        fields = (*State.vars, "previous", "peak", "carried", "ticks", "obs")
        self._initial = {k: getattr(self, k).clone() for k in fields}

    @property
    def fruit(self):
        return self.q[:, self.count:self.count+3]

    @property
    def fruit_v(self):
        return self.v[:, self.count:self.count+3]

    def _integrate(self):
        wp.launch(_advance, dim=(self.num_envs, BLOCK), block_dim=BLOCK,
                  inputs=[self.material, self._state, self._input], device=self._device,
                  stream=wp.stream_from_torch(self.device))

    def _measure(self, initial):
        wp.launch(_measure, dim=self.num_envs, device=self._device,
                  inputs=[self.material, self._state, self._feedback, initial],
                  stream=wp.stream_from_torch(self.device))

    def _clearance(self):
        return (self.fruit[:, :, 2] - self.radii).amin(dim=1)

    def _check(self, tensor, shape, dtype):
        if tensor.device != self.device or tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"expected {shape} {dtype} on {self.device}")

    def reset(self, mask=None):
        if mask is not None:
            self._check(mask, (self.num_envs,), torch.bool)
        for name, initial in self._initial.items():
            current = getattr(self, name)
            if mask is None:
                current.copy_(initial)
            else:
                keep = mask.view((-1,) + (1,) * (current.ndim - 1))
                torch.where(keep, initial, current, out=current)

    def nominal_actions(self):
        return self._nominal.index_select(0, self.ticks.clamp(max=self.horizon-1))

    def observe(self):
        return self.obs.clone()

    @torch.no_grad()
    def step(self, actions):
        self._check(actions, (self.num_envs, self.action_dim), torch.float32)
        torch.clamp(actions, -1., 1., out=self._command)
        self._integrate()
        self.ticks.add_(1)
        self._measure(0)
        return self.reward.clone(), self.success.clone(), self.failure.clone()

    def close(self):
        self._initial.clear()
        self._input = self._state = self.material = self._feedback = None
        for key, value in vars(self).items():
            if isinstance(value, torch.Tensor):
                setattr(self, key, None)
