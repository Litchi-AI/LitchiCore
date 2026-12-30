"""Volume balance, compliant squeeze load and side transfer in material coordinates."""

import math

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.hydraulics import bingham_tube_flow, positive
from litchisim.engine.backend.custom.hydraulics_batch import bingham_tube_flow as flow_device

from .model import AREA, BASE_Z, BEARING, HEIGHT, NOSE, RAD, WALL, N

COLUMNS, ROWS = 240, 43
DX = 2.0 * math.pi * RAD / COLUMNS
DZ = HEIGHT / ROWS
TAU = 135.0
RHO = 690.0
BORE = 0.0039
LENGTH = 0.012
EXIT = math.pi * BORE**2
SPAN = 0.005
RESERVOIR = 0.000052
D = wp.float64
CROSS = wp.constant(D(EXIT))
TUBE_RADIUS = wp.constant(D(BORE))
TUBE_LENGTH = wp.constant(D(LENGTH))
YIELD_STRESS = wp.constant(D(TAU))
PRESSURE_STEP = 5
TABLE_SIZE = 40000 // PRESSURE_STEP + 1


def table(viscosity):
    """Offline scalar reference for the shared nozzle lookup table."""
    return np.array([
        bingham_tube_flow(i * PRESSURE_STEP, BORE, LENGTH, TAU, viscosity)
        for i in range(TABLE_SIZE)
    ])


@wp.kernel(enable_backward=False)
def _tabulate(viscosity: D, rates: wp.array(dtype=D)):
    i = wp.tid()
    rates[i] = flow_device(D(i * PRESSURE_STEP), TUBE_RADIUS, TUBE_LENGTH, YIELD_STRESS, viscosity)


@wp.func
def footprint(x: float, y: float, di: int, dj: int):
    u = (x - float(di)) * DX / SPAN
    v = (y - float(dj)) * DZ / SPAN
    return wp.max(0.0, 1.0 - u * u - v * v)


@wp.func
def index(i: int, j: int):
    return j * COLUMNS + (i + COLUMNS) % COLUMNS


@wp.func
def height(vol: D):
    r = D(RAD)
    return float(wp.sqrt(r * r + D(2.0) * r * vol / D(DX * DZ)) - r)


@wp.kernel(enable_backward=False)
def extrude(
    dt: float,
    bag: int,
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    applied: wp.array2d(dtype=float),
    ext: wp.array2d(dtype=wp.spatial_vector),
    table: wp.array(dtype=D),
    surface: wp.array2d(dtype=D),
    stats: wp.array2d(dtype=D),
):
    e = wp.tid()
    p = wp.vec3(q[e, N], q[e, N + 1], q[e, N + 2])
    rot = wp.quat(q[e, N + 4], q[e, N + 5], q[e, N + 6], q[e, N + 3])
    axis = wp.quat_rotate(rot, wp.vec3(1.0, 0.0, 0.0))
    nose = p + axis * NOSE
    n = wp.vec3(nose[0], nose[1], 0.0)
    gap = wp.length(n) - RAD
    normal = wp.normalize(n)
    approach = -wp.dot(normal, axis)
    # Intersect the nozzle axis with the bare side of the cake.
    a = axis[0] * axis[0] + axis[1] * axis[1]
    b = wp.dot(n, axis)
    det = b * b - a * (wp.dot(n, n) - RAD * RAD)
    dist = (-b - wp.sqrt(wp.max(0.0, det))) / wp.max(0.0001, a)
    hit = nose + axis * dist
    theta = wp.atan2(hit[1], hit[0]) - q[e, BEARING]
    phase = theta / 6.28318530718
    x = (phase - wp.floor(phase)) * float(COLUMNS) - 0.5
    y = (hit[2] - BASE_Z) / DZ - 0.5
    i = int(wp.floor(x + 0.5))
    j = int(wp.floor(y + 0.5))
    near = (
        approach > 0.73
        and det > 0.0
        and dist > 0.0
        and dist < 0.0105
        and j >= 3
        and j < ROWS - 3
    )
    depth = wp.float32(0.0)
    if near:
        depth = height(surface[e, index(i, j)])
    # Offset the elastic reference as the bag folds. The wall can only
    # develop positive fluid pressure. The one-way outlet does not aspirate.
    out = stats[e, 0]
    wall = wp.max(0.0, q[e, WALL])
    pressure = wp.max(0.0, float((D(wall * AREA) - out) * D(1.0e9)))
    head = -RHO * 9.81 * NOSE * axis[2]
    back = wp.max(0.0, depth - gap) * 8.0e5
    dp = wp.clamp(pressure + head - back, 0.0, 40000.0)
    u = dp * 0.2
    lo = wp.min(TABLE_SIZE - 2, int(u))
    rate = wp.lerp(table[lo], table[lo + 1], D(u - float(lo)))
    dv = wp.min(wp.max(D(0.0), D(RESERVOIR) - out), rate * D(dt))
    stats[e, 0] += dv
    omega = v[e, BEARING - 1]
    torque = wp.float32(0.0)
    force = axis * (-RHO * float(rate * rate) / EXIT)
    if near:
        force += normal * (back * EXIT)
    # The extruded stub first has to reach the wall. Once attached,
    # the moving substrate draws a thinning strand, including after
    # flow at the die has stopped. Its contents remain in the balance.
    available = stats[e, 17] + dv
    capacity = CROSS * D(wp.max(0.00015, dist - depth / wp.max(0.73, approach)))
    joined = near and (available >= capacity or stats[e, 18] > D(0.5))
    stats[e, 18] = D(0.0)
    if joined:
        draw = wp.abs(omega) * RAD
        # Volume leaving a short thread under exit and tangential draw.
        freq = (float(rate) / EXIT + draw) / wp.max(0.001, dist)
        dv = wp.max(available - capacity, available * D(wp.min(1.0, freq * dt)))
        stats[e, 17] = available - dv
        if stats[e, 17] < D(0.035) * capacity:
            dv = available
            stats[e, 17] = D(0.0)
        else:
            stats[e, 18] = D(1.0)
        stats[e, 19] = capacity / CROSS
    else:
        # A strand missing the side is lost on reaching the break length.
        dv = D(0.0)
        stats[e, 17] = available
        if available >= CROSS * D(0.0105):
            stats[e, 2] += available
            stats[e, 17] = D(0.0)
        stats[e, 19] = stats[e, 17] / CROSS
    if joined and dv > D(0.0):
        # Project a finite round nozzle onto the moving surface. The local
        # footprint is normalized even when it straddles the angular seam.
        total = D(0.0)
        for k in range(25):
            total += D(footprint(x - float(i), y - float(j), k % 5 - 2, k / 5 - 2))
        taken = D(0.0)
        for k in range(25):
            di, dj = k % 5 - 2, k / 5 - 2
            cell = index(i + di, j + dj)
            weight = footprint(x - float(i), y - float(j), di, dj)
            if weight > 0.0:
                part = dv * D(weight) / total
                vol = surface[e, cell] + part
                # Gravity can shed a layer whose basal stress exceeds yield.
                hmax = TAU / (RHO * 9.81)
                vmax = D(DX * DZ * hmax * (1.0 + 0.5 * hmax / RAD))
                excess = wp.max(D(0.0), vol - vmax)
                surface[e, cell] = vol - excess
                taken += part - excess
                stats[e, 9] = wp.max(stats[e, 9], D(height(surface[e, cell])))
        stats[e, 1] += taken
        stats[e, 2] += wp.max(D(0.0), dv - taken)
        # Angular momentum required to bring extrudate up to rim speed.
        speed = wp.vec3(v[e, N], v[e, N + 1], v[e, N + 2]) + axis * (float(rate) / EXIT)
        torque = RHO * float(taken) / dt * (wp.cross(hit, speed)[2] - RAD * RAD * omega)
    relief = wp.float32(D(65.0) * out) / AREA
    applied[e, WALL - 1] = relief - AREA * pressure
    applied[e, BEARING - 1] = torque
    # Correct weight as mass leaves. Rigid inertias stay at the filled values.
    moment = wp.cross(axis * NOSE, force)
    force[2] += RHO * 9.81 * wp.float32(out)
    ext[e, bag] = wp.spatial_vector(force, moment)
    stats[e, 3] = D(pressure)
    stats[e, 4] = rate
    stats[e, 5] = D(gap)
    stats[e, 6] = D(hit[2] - BASE_Z)
    stats[e, 7] = D(theta)
    stats[e, 8] = wp.max(
        stats[e, 8], wp.abs(stats[e, 0] - stats[e, 1] - stats[e, 2] - stats[e, 17])
    )
    stats[e, 10] = D(back)
    stats[e, 11] = D(head)
    stats[e, 12] = D(torque)
    stats[e, 13] = D(pressure * AREA)
    stats[e, 14] = D(dp)
    stats[e, 15] = wp.max(stats[e, 15], D(pressure))
    stats[e, 16] = D(0.0)
    if near:
        stats[e, 16] = D(1.0)


class Cream:
    def __init__(self, rigid, m, viscosity):
        self.a = rigid
        self.bag = m.body("bag").id
        self.table = wp.empty(TABLE_SIZE, dtype=D)
        wp.launch(
            _tabulate, TABLE_SIZE, inputs=[D(positive(viscosity, "plastic viscosity"))],
            outputs=[self.table], device=self.table.device,
        )
        self.surface = wp.zeros((rigid.num_envs, COLUMNS * ROWS), dtype=D)
        self.stats = wp.zeros((rigid.num_envs, 20), dtype=D)

    def reset(self):
        self.surface.zero_()
        self.stats.zero_()

    def advance(self):
        d = self.a.data
        wp.launch(
            extrude,
            self.a.num_envs,
            inputs=[
                self.a.dt,
                self.bag,
                d.qpos,
                d.qvel,
                d.qfrc_applied,
                d.xfrc_applied,
                self.table,
                self.surface,
                self.stats,
            ],
        )
