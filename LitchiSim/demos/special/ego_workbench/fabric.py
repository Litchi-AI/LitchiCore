"""Reduced, CUDA-resident garment and yarn handling mechanisms.

All positions are meters in a right-handed Z-up frame. Each 30 Hz command
specifies bounded tip velocities and jaw closure. No step reads host state.
Visual geometry is generated separately at an explicit observation boundary.
"""

from __future__ import annotations

import numpy as np
import torch
import warp as wp

from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.backend.custom.impedance import impedance_force
from litchisim.engine.backend.custom.strain import EdgeStrainLimiter
from litchisim.engine.backend.custom.strain_batch import DeviceEdgeProjection

from .fabric_visual import draw

__all__ = ["Scene", "draw"]


def _norm(x):
    return torch.linalg.vector_norm(x, dim=-1)


def _servo(dx, speed):
    return (dx / speed).clamp(-1, 1)


class _Scene:
    def __init__(self, n, device):
        self.n = n
        self.device = torch.device(device)
        self.cuda = cuda_device(str(device))
        self.state = {}
        self._arrays = {}

    def _allocate(self, **shapes):
        for k, dims in shapes.items():
            self.state[k] = torch.zeros((self.n, *dims), device=self.device)

    def _vec(self, key):
        if key not in self._arrays:
            self._arrays[key] = wp.from_torch(self.state[key].view(-1, 3), dtype=wp.vec3)
        return self._arrays[key]

    def _field(self, key):
        if key not in self._arrays:
            self._arrays[key] = wp.from_torch(self.state[key].view(-1), dtype=wp.float32)
        return self._arrays[key]

    def _stream(self):
        # Bind at every step. Capture and replay may use a non-default stream.
        return wp.ScopedStream(
            wp.stream_from_torch(torch.cuda.current_stream(self.device)), sync_enter=False, sync_exit=False
        )

    def _reset(self, mask, **init):
        for key, value in self.state.items():
            selected = mask.view((self.n,) + (1,) * (value.ndim - 1))
            value.copy_(torch.where(selected, init.get(key, 0.0), value))

    def _dwell(self, ready, frames):
        timer = self.state["stable"]
        timer.copy_(torch.where(ready, (timer + 1).clamp_max(frames), 0.0))


# A free 9x9 panel on a garment folding board. The other half is held
# flat and represented by its contact plane; only the crease is pinned.
_GRID = wp.constant(9)
_COUNT = wp.constant(81)
_DX = wp.constant(0.0375)
_DY = wp.constant(0.0255)
_FOLD_DT = wp.constant(1.0 / 210.0)


@wp.kernel
def _capture(
    q: wp.array(dtype=wp.vec3),
    hand: wp.array(dtype=wp.vec3),
    jaw: wp.array(dtype=float),
    held: wp.array(dtype=float),
):
    i = wp.tid()
    w = i // 2
    gap = wp.length(hand[i] - q[w * _COUNT + 73 + (i % 2) * 6])
    if gap < 0.014 and jaw[w] > 0.25:
        held[i] = 1.0
    if gap > 0.05 or jaw[w] < 0.08:
        held[i] = 0.0


@wp.kernel
def _predict(
    q: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    hand: wp.array(dtype=wp.vec3),
    move: wp.array(dtype=wp.vec3),
    jaw: wp.array(dtype=float),
    held: wp.array(dtype=float),
    mass: wp.array(dtype=float),
    substep: int,
    x: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    j = i % _COUNT
    w = i // _COUNT
    u = v[i] * 0.989 + wp.vec3(0.0, 0.0, -9.81 * _FOLD_DT)
    if j >= 72 and (j <= 74 or j >= 78):
        side = wp.where(j > 74, 1, 0)
        gripper = w * 2 + side
        if held[gripper] > 0.5:
            target = hand[gripper] + move[gripper] * (float(substep + 1) * _FOLD_DT)
            target[0] += _DX * float(j - 73 - side * 6)
            force = impedance_force(
                q[i], v[i], target, wp.vec3(19.0), wp.vec3(0.115),
                move[gripper] * 0.115, 0.29 * jaw[w],
            )
            u += (_FOLD_DT / mass[w]) * force
    x[i] = wp.where(j < _GRID, q[i], q[i] + u * _FOLD_DT)


@wp.func
def _edge(x: wp.vec3, y: wp.vec3, rest: float):
    d = y - x
    return d * (1.0 - rest / wp.max(wp.length(d), 1.0e-6))


@wp.kernel
def _relax(
    src: wp.array(dtype=wp.vec3),
    dst: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    j = i % _COUNT
    row = j // _GRID
    col = j % _GRID
    x = src[i]
    if row == 0:
        dst[i] = x
        return
    # Explicit structural, diagonal shear and weak cross-fibre bending
    # stencils complement the library's strict tensile limiter.
    delta = _edge(x, src[i - _GRID], _DY)
    if row <= 7:
        delta += _edge(x, src[i + _GRID], _DY)
    if row >= 2:
        delta += _edge(x, src[i - 2 * _GRID], 2.0 * _DY) * 0.085
    if row <= 6:
        delta += _edge(x, src[i + 2 * _GRID], 2.0 * _DY) * 0.085
    diag = wp.sqrt(_DX * _DX + _DY * _DY)
    for sign in range(-1, 2, 2):
        if col + sign >= 0 and col + sign <= 8:
            delta += _edge(x, src[i + sign], _DX)
            delta += 0.48 * _edge(x, src[i + sign - _GRID], diag)
            if row <= 7:
                delta += 0.48 * _edge(x, src[i + sign + _GRID], diag)
        if col + 2 * sign >= 0 and col + 2 * sign <= 8:
            delta += 0.09 * _edge(x, src[i + 2 * sign], 2.0 * _DX)
    x += 0.188 * delta
    x[2] = wp.max(x[2], wp.where(x[1] < 0.0, 0.009, 0.004))
    dst[i] = x


@wp.kernel
def _finish(
    x: wp.array(dtype=wp.vec3),
    q: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    friction: wp.array(dtype=float),
):
    i = wp.tid()
    dx = x[i] - q[i]
    if x[i][2] <= wp.where(x[i][1] < 0.0, 0.00901, 0.00401):
        planar = wp.vec3(dx[0], dx[1], 0.0)
        friction_step = friction[i // _COUNT] * (9.81 * _FOLD_DT - wp.min(0.0, v[i][2])) * _FOLD_DT
        dx -= planar * wp.min(1.0, friction_step / wp.max(1.0e-8, wp.length(planar)))
    u = dx / _FOLD_DT
    v[i] = u * wp.min(1.0, 2.4 / wp.max(wp.length(u), 1.0e-8))
    q[i] = q[i] + dx


class _Fold(_Scene):
    action_dim = 7
    horizon = 132

    def __init__(self, n, device):
        super().__init__(n, device)
        self._allocate(q=(81, 3), v=(81, 3), tool=(2, 3), jaw=(), held=(2,),
                       mass=(), friction=(), stable=(), offset=())
        q = np.array([((i % 9 - 4) * 0.0375, i // 9 * 0.0255, 0.006 if i < 9 else 0.004)
                      for i in range(81)], dtype=np.float32)
        edges = [i for i in range(72) if i % 9 != 8]
        triangles = [(i, i + 1, i + 10) for i in edges] + [(i, i + 10, i + 9) for i in edges]
        limiter = EdgeStrainLimiter(q, np.array(triangles), np.arange(9),
                                    max_ratio=1.08, iterations=4)
        with self._stream():
            self.projector = DeviceEdgeProjection(limiter, n, device=device)
        self._q, self._v = self._vec("q"), self._vec("v")
        self._hand = self._vec("tool")
        self._held, self._jaw = self._field("held"), self._field("jaw")
        self._mass, self._mu = self._field("mass"), self._field("friction")
        # Work arrays are entirely overwritten at every substep.
        self._x = wp.empty(n * 81, dtype=wp.vec3, device=self.cuda)
        self._y = wp.empty_like(self._x)
        self.rest = torch.as_tensor(q, device=device)
        self.folded = self.rest.clone()
        self.folded[9:, 1].neg_()
        self.folded[9:, 2].fill_(0.009)
        self.x_axis = self.rest.new_tensor([1, 0, 0])
        self.lower = self.rest.new_tensor([-0.22, -0.30, 0.004])
        self.upper = self.rest.new_tensor([0.22, 0.30, 0.30])

    def reset(self, mask, random):
        offset = random[:, 2] * 0.048 - 0.024
        q = self.rest + offset[:, None, None] * self.x_axis
        grip = q[:, 73::6] + torch.stack((
            0.024 * random[:, 3:5] - 0.012, 0.026 * random[:, 5:7] - 0.013,
            0.066 + 0.030 * random[:, 7:9],
        ), 2)
        self._reset(mask, q=q, tool=grip, offset=offset, mass=0.00063 + 0.00019 * random[:, 0],
                    friction=0.30 + 0.20 * random[:, 1])

    def step(self, action):
        s = self.state
        a = action.clamp(-1, 1)
        s["jaw"].copy_(a[:, -1].clamp_min(0))
        tool = s["tool"]
        step = torch.minimum(torch.maximum(tool + 0.017 * a[:, :6].view(-1, 2, 3),
                                           self.lower), self.upper) - tool
        velocity = step * 30
        count = self.n * 81
        with self._stream():
            move = wp.from_torch(velocity.view(-1, 3), dtype=wp.vec3)
            wp.launch(_capture, 2 * self.n, inputs=[
                self._q, self._hand, self._jaw, self._held,
            ], device=self.cuda)
            for sub in range(7):
                wp.launch(_predict, count, inputs=[
                    self._q, self._v, self._hand, move, self._jaw, self._held,
                    self._mass, sub, self._x,
                ], device=self.cuda)
                x, y = self._x, self._y
                for _ in range(6):
                    wp.launch(_relax, count, inputs=[x, y], device=self.cuda)
                    x, y = y, x
                wp.launch(_finish, count, inputs=[x, self._q, self._v, self._mu], device=self.cuda)
                self.projector.project(self._q, self._v, 1.0 / 210.0)
        tool.add_(step)
        err, flat = self._measure()
        quiet = _norm(s["v"]).mean(1) < 0.06
        self._dwell((err < 0.023) & (flat < 0.029) & quiet & (s["held"].sum(1) == 0), 6)

    def _measure(self):
        s = self.state
        error = s["q"] - self.folded - s["offset"][:, None, None] * self.x_axis
        return _norm(error).mean(1), s["q"][:, :, 2].amax(1)

    def observe(self):
        s = self.state
        sample = s["q"].view(-1, 9, 9, 3)[:, 2::2, 1::3]
        return torch.cat((
            s["tool"].flatten(1) * 4, s["held"], s["jaw"][:, None],
            (s["q"][:, 73::6] - s["tool"]).flatten(1) * 4,
            sample.flatten(1) * 4, s["v"][:, 73::6].flatten(1),
            torch.stack((s["stable"] / 6, s["offset"] * 30, s["mass"] * 1000, s["friction"]), 1),
        ), 1)

    def evaluate(self):
        s = self.state
        err, flat = self._measure()
        reach = torch.exp(-24 * _norm(s["tool"] - s["q"][:, 73::6]).mean(1))
        progress = (1 - err / 0.204).clamp(0, 1)
        score = 0.15 * torch.maximum(progress, reach) + 0.67 * progress + s["stable"] * 0.03
        bad = (flat > 0.305) | (s["q"].abs().amax((1, 2)) > 0.38)
        return score, (s["stable"] >= 6) & ~bad, bad

    def expert(self):
        s = self.state
        tool = s["tool"]
        delta = s["q"][:, 73::6] - tool
        ready = _norm(delta).amax(1) < 0.009
        held = s["held"].amin(1) > 0.5
        # Advance a moving radial setpoint around the crease. The command
        # depends on the measured grip pose, never a reference clock.
        theta = torch.atan2(tool[:, :, 2], tool[:, :, 1]).mean(1, keepdim=True)
        theta = (theta + 0.074).clamp_max(3.098)
        x = self.rest[73::6, 0] + s["offset"][:, None]
        arc = torch.stack((x, (0.213 * theta.cos()).expand_as(x),
                          (0.213 * theta.sin()).expand_as(x)), 2)
        done = (s["q"][:, 73::6, 1].amax(1) < -0.177) & (tool[:, :, 2].amax(1) < 0.023)
        motion = _servo(torch.where(held[:, None, None], arc - tool, delta), 0.017)
        release = done | ((s["stable"] > 0) & ~held)
        return torch.cat((
            torch.where(release[:, None], torch.zeros_like(motion.flatten(1)), motion.flatten(1)),
            ((ready | held) & ~release).float()[:, None],
        ), 1)


# Two yarn balls, each with finite mass, handled sequentially. The four
# upright walls of the open tote translate independently on damped supports.
_BAG_X = wp.constant(-0.145)
_RIM_Z = wp.constant(0.112)
_YARN_DT = wp.constant(1.0 / 300.0)


@wp.func
def _wall_delta(p: wp.vec3, wall: int, flex: float):
    axis = wall // 2
    extent = wp.where(axis == 0, 0.093, 0.132)
    side = wp.where(wall % 2 == 0, -1.0, 1.0)
    point = wp.vec3(wp.clamp(p[0], -0.093, 0.093), wp.clamp(p[1], -0.132, 0.132),
                    wp.clamp(p[2], 0.0, _RIM_Z))
    point[axis] = side * (extent + flex)
    return p - point


@wp.kernel
def _transfer(
    substeps: int,
    action: wp.array(dtype=wp.vec3),
    close: wp.array(dtype=float),
    offset: wp.array(dtype=float),
    mass: wp.array(dtype=float),
    radius: wp.array(dtype=float),
    friction: wp.array(dtype=float),
    tool: wp.array(dtype=wp.vec3),
    jaw: wp.array(dtype=float),
    q: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    held: wp.array(dtype=float),
    cleared: wp.array(dtype=float),
    rim: wp.array(dtype=float),
    rim_v: wp.array(dtype=float),
):
    w = wp.tid()
    base = w * 2
    center = wp.vec3(_BAG_X, offset[w], 0.0)
    p = tool[w]
    strength = wp.clamp(close[w], 0.0, 1.0)
    dt = _YARN_DT
    wall_mass = 0.095
    for substep in range(substeps):
        proposed = p + dt * 0.60 * action[w]
        # The wrist has its own exclusion volume, even with open fingers.
        for j in range(4):
            k = w * 4 + j
            vel = rim_v[k] - (dt / wall_mass) * (175.0 * rim[k] + 4.8 * rim_v[k])
            rim[k] = wp.clamp(rim[k] + dt * vel, -0.009, 0.023)
            rim_v[k] = wp.clamp(vel, -0.60, 0.60)
            d = _wall_delta(proposed - center, j, rim[k])
            proposed += wp.normalize(d) * wp.max(0.048 - wp.length(d), 0.0)
        proposed = wp.vec3(wp.clamp(proposed[0], -0.30, 0.30),
                           wp.clamp(proposed[1], -0.21, 0.21),
                           wp.clamp(proposed[2], 0.041, 0.28))
        hand_v = (proposed - p) / dt
        p = proposed
        for b in range(2):
            i = base + b
            r = radius[i]
            m = mass[i]
            gap = wp.length(q[i] - p)
            if gap < 0.018 and strength > 0.32 and held[base + 1 - b] == 0.0:
                held[i] = 1.0
            if gap > 0.047 or strength < 0.12:
                held[i] = 0.0
            force = impedance_force(
                q[i], v[i], p, wp.vec3(190.0), wp.vec3(4.5), 4.5 * hand_v, 5.2 * strength
            )
            u = v[i] + dt * (wp.vec3(0.0, 0.0, -9.81) + held[i] * force / m)
            u *= wp.min(1.0, 2.0 / wp.max(wp.length(u), 1.0e-6))
            pos = q[i] + dt * u
            for j in range(4):
                k = w * 4 + j
                d = _wall_delta(pos - center, j, rim[k])
                depth = r - wp.length(d)
                if depth > 0.0:
                    normal = wp.normalize(d)
                    axis = j // 2
                    component = normal[axis] * wp.where(j % 2 == 0, -1.0, 1.0)
                    inward = wp.min(wp.dot(u, normal) - component * rim_v[k], 0.0)
                    impulse = -1.10 * inward / (1.0 / m + component * component / wall_mass)
                    u += normal * (impulse / m)
                    rim_v[k] -= component * impulse / wall_mass
                    pos += normal * depth
            local = pos - center
            inside = wp.abs(local[0]) < 0.093 and wp.abs(local[1]) < 0.132
            if inside and held[i] > 0.5 and pos[2] > _RIM_Z + r:
                cleared[i] = 1.0
            floor = r + wp.where(inside, 0.004, 0.0)
            if pos[2] <= floor:
                pos[2] = floor
                flat = wp.vec3(u[0], u[1], 0.0)
                drag = wp.max(0.0, 1.0 + friction[w] * wp.min(u[2], 0.0) / wp.max(wp.length(flat), 1.0e-6))
                u = flat * drag
            q[i] = pos
            v[i] = u
        # Resolve pair contact in the same thread so impulses conserve
        # momentum without atomics or world-to-world communication.
        d = q[base + 1] - q[base]
        depth = radius[base] + radius[base + 1] - wp.length(d)
        if depth > 0.0:
            normal = wp.normalize(d)
            f = mass[base] / (mass[base] + mass[base + 1])
            correction = normal * depth
            rebound = -1.12 * wp.min(wp.dot(v[base + 1] - v[base], normal), 0.0) * normal
            q[base] -= correction * (1.0 - f)
            q[base + 1] += correction * f
            v[base] -= rebound * (1.0 - f)
            v[base + 1] += rebound * f
    tool[w] = p
    jaw[w] = strength


class _Yarn(_Scene):
    action_dim = 4
    horizon = 155
    _fields = ("offset", "mass", "radius", "friction", "tool", "jaw", "q",
               "v", "held", "cleared", "rim", "rim_v")

    def __init__(self, n, device):
        super().__init__(n, device)
        self._allocate(q=(2, 3), v=(2, 3), target=(2, 3), tool=(3,), rim=(4,), rim_v=(4,),
                       held=(2,), cleared=(2,), mass=(2,), radius=(2,), offset=(), friction=(),
                       jaw=(), stable=())
        self._args = [self._vec(k) if k in ("q", "v", "tool") else self._field(k)
                      for k in self._fields]
        self.sign = self.state["tool"].new_tensor([-1, 1])
        self.up = self.state["tool"].new_tensor([0, 0, 1])

    def reset(self, mask, random):
        offset = 0.038 * random[:, 0] - 0.019
        r = 0.042 + 0.004 * random[:, 1:3]
        q = torch.stack((0.044 * random[:, 3:5] - 0.167,
                         offset[:, None] + self.sign * (0.052 + 0.011 * random[:, 5:7]),
                         r + 0.004), 2)
        target = torch.stack((0.122 + 0.036 * random[:, 7:9],
                              self.sign * (0.064 + 0.021 * random[:, 9:11]), r), 2)
        tool = torch.stack((0.060 * random[:, 11] - 0.175, 0.040 * random[:, 12] - 0.020,
                            0.212 + offset), 1)
        self._reset(mask, q=q, target=target, tool=tool, radius=r,
                    mass=0.043 + 0.016 * random[:, 13:15], friction=0.38 + 0.16 * random[:, 15],
                    offset=offset)

    def step(self, action):
        a = action.clamp(-1, 1)
        with self._stream():
            wp.launch(_transfer, self.n, inputs=[
                10, wp.from_torch(a[:, :3].contiguous(), dtype=wp.vec3),
                wp.from_torch(a[:, 3].contiguous()), *self._args,
            ], device=self.cuda)
        self._dwell(self._placed().all(1), 8)

    def _placed(self):
        s = self.state
        return ((_norm(s["q"] - s["target"]) < 0.031) & (_norm(s["v"]) < 0.04)
                & (s["q"][:, :, 2] <= s["radius"] + 0.002)
                & (s["held"] == 0) & (s["cleared"] > 0))

    def observe(self):
        s = self.state
        return torch.cat((
            s["tool"] * 4, s["jaw"][:, None], s["held"], s["cleared"],
            (s["q"] - s["tool"][:, None]).flatten(1) * 3, s["v"].flatten(1),
            (s["target"] - s["q"]).flatten(1) * 3, s["rim"] * 40, s["rim_v"],
            s["mass"] * 18, s["radius"] * 22, s["stable"][:, None] / 8,
            s["offset"][:, None] * 40, s["friction"][:, None],
            self._placed().float(), ((s["tool"][:, 2:3]-.20)/.02).clamp(-1, 1),
            ((_norm(s["q"]-s["tool"][:, None]))/.03).clamp_max(1.),
            ((_norm(s["target"]-s["q"]))/.05).clamp_max(1.),
            ((s["target"]-s["tool"][:, None])/.04).clamp(-1., 1.).flatten(1),
            (_norm(s["q"][:, :, :2]-s["tool"][:, None, :2])/.025).clamp_max(1.),
            (_norm(s["target"][:, :, :2]-s["tool"][:, None, :2])/.025).clamp_max(1.),
        ), 1)

    def evaluate(self):
        s = self.state
        reach = torch.exp(-18 * _norm(s["q"] - s["tool"][:, None]))
        lifted = ((s["q"][:, :, 2] - s["radius"]) / 0.13).clamp(0.0, 1.0)
        moved = (1 - _norm(s["target"] - s["q"]) / 0.29).clamp(0.0, 1.0)
        placed = self._placed().float()
        score = (0.11 * torch.maximum(reach, s["cleared"])
                 + 0.20 * torch.maximum(lifted, s["cleared"])
                 + 0.14 * torch.maximum(s["held"], placed)
                 + 0.32 * moved + 0.15 * placed).mean(1) + s["stable"] * 0.01
        bad = ((s["q"][:, :, 0].abs().amax(1) > 0.34)
               | (s["q"][:, :, 1].abs().amax(1) > 0.245))
        return score, (s["stable"] >= 8) & ~bad, bad

    def expert(self):
        s = self.state
        tool = s["tool"]
        done = self._placed()
        first = ((~done[:, 0]) & (s["held"][:, 1] == 0)) | (s["held"][:, 0] > 0)
        q = torch.where(first[:, None], s["q"][:, 0], s["q"][:, 1])
        drop = torch.where(first[:, None], s["target"][:, 0], s["target"][:, 1]) + 0.021 * self.up
        carrying = s["held"].amax(1) > 0.5
        goal = torch.where(carrying[:, None], drop, q)
        # Lift above the rim before translating. Use the observed pose
        # instead of assigning waypoints by elapsed step.
        aligned = _norm(goal[:, :2] - tool[:, :2]) < 0.008
        above = tool[:, 2] > 0.199
        retract = (0.205 - tool[:, 2:3]) * self.up
        hover = (goal - tool) + (0.205 - goal[:, 2:3]) * self.up
        travel = torch.where(above[:, None], hover, retract)
        delta = torch.where(aligned[:, None], goal - tool, travel)
        at_goal = _norm(goal - tool) < 0.008
        finished = done.all(1)
        release = (carrying & at_goal) | finished
        motion = torch.where(release[:, None], retract, delta)
        grasp = (carrying | at_goal) & ~release
        return torch.cat((_servo(motion, 0.020), grasp.float()[:, None]), 1)


_SCENES = {"E222": _Fold, "N0676": _Yarn}


def Scene(task: str, num_envs: int, device: str):
    """Build an independent batch for one physical task."""
    return _SCENES[task](num_envs, device)
