"""CUDA shovel training with finite-mass snow clods on a crushable frozen bed.

One block owns a complete world. Its blade, field of permanent indentations,
bond state, clod impulses and material labels never cross a block boundary.
The gallery continues to use the full Newton MPM scene.
"""

from pathlib import Path

import numpy as np
import torch
import warp as wp
import yaml
from scipy.spatial.transform import Rotation

from .drive import _pose, _twist
from .motion import ShovelPlan
from .physics import _field
from .shovel import ShovelSpec
from .snowpack import cover_height

_NX, _NY = 16, 14
_Mask = wp.types.vector(7, dtype=wp.int32)
_COUNT = _NX * _NY
_SUBSTEPS = 12
_DT = 0.05 / _SUBSTEPS
# Each of the seven warps contributes exactly one value per block reduction.
assert _COUNT == 224


@wp.struct
class Patch:
    initial: wp.array(dtype=wp.vec3)
    mass: wp.array(dtype=float)
    strength: wp.array(dtype=float)
    radius: wp.array(dtype=float)
    path: wp.array(dtype=wp.transform)
    hz: float
    tau: float
    stall: float
    lever: float
    dx: float
    dy: float
    basal: float
    crush_limit: float
    pressure: float
    cohesion: float
    fracture: float
    gravity: float
    internal_mu: float
    blade_mu: float
    floor_mu: float
    half_width: float
    length: float
    thickness: float
    back: float
    rim: float
    pile: wp.vec3
    pile_x: wp.vec2
    lane: float


@wp.struct
class Blade:
    phase: float
    rate: float
    trim: wp.vec3
    trim_v: wp.vec3
    pose: wp.transform
    velocity: wp.vec3
    omega: wp.vec3
    impulse: wp.vec3
    angular: wp.vec3
    peak: float
    peak_drive: float


@wp.struct
class State:
    x: wp.array2d(dtype=wp.vec3)
    v: wp.array2d(dtype=wp.vec3)
    # Track plastic volume separately from irreversible damage.
    volume: wp.array2d(dtype=float)
    broken: wp.array2d(dtype=int)
    lifted: wp.array2d(dtype=int)
    indentation: wp.array2d(dtype=float)
    blade: wp.array(dtype=Blade)
    potential: wp.array(dtype=float)
    observation: wp.array2d(dtype=float)
    diagnostics: wp.array2d(dtype=float)


@wp.func_native("__syncthreads();")
def _sync():
    ...


@wp.func_native("""
    __shared__ float part[7];
    int lane = threadIdx.x & 31;
    int group = threadIdx.x >> 5;
    for (int i=16; i; i>>=1)
        x += __shfl_down_sync(0xffffffff, x, i);
    if (!lane) part[group] = x;
    __syncthreads();
    float result = part[0] + part[1] + part[2] + part[3] + part[4] + part[5] + part[6];
    __syncthreads();
    return result;
""")
def _sum(x: float) -> float:
    ...


@wp.func
def _total(v: wp.vec3):
    x = _sum(v[0])
    y = _sum(v[1])
    z = _sum(v[2])
    return wp.vec3(x, y, z)


# Dense small broad phase in shared memory. No capacity limit below the
# particle count, including airborne particles and clumps after deposition.
@wp.func_native("""
    __shared__ wp::vec3 p[224];
    p[threadIdx.x] = x;
    __syncthreads();
    wp::vec_t<7, int> mask(0);
    for (int k=0; k<7; ++k) {
        unsigned int bits = 0;
        #pragma unroll
        for (int j=0; j<32; ++j) {
            wp::vec3 d = wp::sub(x,p[k*32+j]);
            if (wp::dot(d,d) < cutoff2) bits |= 1u << j;
        }
        mask[k] = static_cast<int>(bits);
    }
    __syncthreads();
    return mask;
""")
def _nearby(x: wp.vec3, cutoff2: float) -> _Mask:
    ...


@wp.func_native("return __ffs(bits) - 1;")
def _first(bits: int) -> int:
    ...


@wp.func
def _drive(p: Patch, b: Blade, action: wp.vec3):
    # Native virtual work and force-speed curve. Independent compliant
    # cross-slide and height servos use the same measured blade reaction.
    s = b.phase
    start = _pose(p.path, p.hz, s)
    tangent = _twist(start, _pose(p.path, p.hz, s + _DT), _DT)
    v = wp.spatial_top(tangent)
    w = wp.spatial_bottom(tangent)
    speed = wp.sqrt(wp.dot(v, v) + p.lever * p.lever * wp.dot(w, w))
    along = (wp.dot(b.impulse, v) + wp.dot(b.angular, w)) / wp.max(speed, 1.0e-4)
    command = wp.clamp(0.5 * (action[0] + 1.0), 0.0, 1.0)
    r = (p.tau * b.rate + _DT * command + along / p.stall) / (p.tau + _DT)
    if command == 0.0:
        r = (p.tau * b.rate + along / p.stall - _DT) / p.tau
    out = Blade()
    out.rate = wp.clamp(r, 0.0, 1.0)
    out.phase = wp.min(s + _DT * out.rate, float(p.path.shape[0] - 1) / p.hz)
    end = _pose(p.path, p.hz, out.phase)
    height = wp.transform_get_translation(end)[2]
    target = wp.vec3(0.0, 0.15 * action[2], 0.12 * action[1])
    # 10 kg effective inertia and a critically damped 25 rad/s position
    # servo on each axis. Hard travel stops protect the paving.
    trim = wp.vec3()
    for k in range(1, 3):
        v_next = (b.trim_v[k] + 625.0 * _DT * (target[k] - b.trim[k])
                  + b.impulse[k] / 10.0) / (1.0 + 50.0 * _DT)
        trim[k] = b.trim[k] + _DT * wp.clamp(v_next, -0.7, 0.7)
    trim[1] = wp.clamp(trim[1], -0.15, 0.15)
    up = wp.quat_rotate_inv(wp.transform_get_rotation(end), wp.vec3(0.0, 0.0, 1.0))
    # The stroke is constrained by the lowest corner, including blade roll.
    min_z = (wp.transform_get_translation(p.path[0])[2] + p.half_width * wp.abs(up[1])
             + p.length * wp.max(0.0, up[0]))
    trim[2] = wp.clamp(trim[2], wp.max(-0.12, min_z - height), 0.12)
    out.trim = trim
    out.trim_v = (trim - b.trim) / _DT
    out.pose = wp.transform(wp.transform_get_translation(end) + trim, wp.transform_get_rotation(end))
    twist = _twist(b.pose, out.pose, _DT)
    out.velocity = wp.spatial_top(twist)
    out.omega = wp.spatial_bottom(twist)
    out.peak = b.peak
    out.peak_drive = wp.max(b.peak_drive, wp.abs(along) / _DT)
    return out


@wp.func
def _crush(p: Patch, b: Blade, i: int, old: float):
    # The frozen grains are anchored to the pavement. Integrate the
    # displaced volume under the blade over each basal cell. The irreversible
    # change does pressure-volume work against the blade at the contact point.
    x0 = p.initial[i]
    point = wp.vec3(x0[0], x0[1], p.basal)
    q = wp.transform_point(wp.transform_inverse(b.pose), point)
    covered = wp.clamp(0.5 - q[0] / p.dx, 0.0, 1.0)
    covered *= wp.clamp(0.5 + (p.half_width - wp.abs(q[1])) / p.dy, 0.0, 1.0)
    covered *= wp.clamp(0.5 + (q[0] + 0.62 * p.length) / p.dx, 0.0, 1.0)
    depth = wp.max(old, covered * wp.clamp(q[2], 0.0, p.crush_limit))
    r = point - wp.transform_get_translation(b.pose)
    vel = b.velocity + wp.cross(b.omega, r)
    work = (depth - old) * p.pressure * p.strength[i] * p.dx * p.dy
    # Regularize the Coulomb limit below 1 mm/s. The paving takes the
    # opposite impulse. Only deforming cells consume crushing work.
    j = (-work / wp.max(1.0e-6, wp.dot(vel, vel))) * vel
    return depth, j, wp.cross(r, j)


@wp.func
def _friction(relative: wp.vec3, normal: wp.vec3, normal_dv: float, mu: float):
    tangent = relative - wp.dot(relative, normal) * normal
    return -wp.min(1.0, mu * normal_dv / wp.max(1.0e-8, wp.length(tangent))) * tangent


@wp.func
def _pairs(p: Patch, f: State, e: int, i: int, x: wp.vec3, v: wp.vec3, vol: float, broken: int):
    # Jacobi impulses. Both endpoints read the same pre-step state and
    # compute equal and opposite impulses using the pair's reduced mass.
    bits = _nearby(x, 1.44 * p.dy * p.dy)
    dv = wp.vec3()
    strain = float(0.0)
    plastic = float(0.0)
    for k in range(7):
        mask = bits[k]
        while mask != 0:
            bit = _first(mask)
            mask = mask ^ (1 << bit)
            j = 32 * k + bit
            if i != j:
                delta = x - f.x[e, j]
                gap = wp.max(wp.length(delta), 1.0e-7)
                n = delta / gap
                vr = v - f.v[e, j]
                vn = wp.dot(vr, n)
                share = p.mass[j] / (p.mass[i] + p.mass[j])
                bonded = (broken == 0 and f.broken[e, j] == 0
                          and wp.abs(i // _NY - j // _NY) + wp.abs(i % _NY - j % _NY) == 1)
                if bonded:
                    rest = wp.length(p.initial[i] - p.initial[j])
                    dl = gap - rest
                    limit = p.cohesion * p.dy * p.dx * _DT / p.mass[i]
                    rel = -share * (0.20 * dl / _DT + 0.32 * vn)
                    dv += wp.clamp(rel, -limit, limit) * n
                    # Small recoverable strain in the coarse neck. Beyond
                    # this envelope dilation or crushing breaks the sinter.
                    yield_strain = 0.025 * wp.min(p.strength[i], p.strength[j])
                    excess = wp.abs(dl) / rest - yield_strain
                    strain = wp.max(strain, excess)
                    if dl < 0.0:
                        plastic = wp.max(plastic, excess)
                else:
                    rest = 0.5 * p.dx * (vol + f.volume[e, j])
                    if gap < rest:
                        kick = wp.max(0.0, 0.30 * (rest - gap) / _DT - 0.55 * vn)
                        dv += share * (kick * n + _friction(vr, n, kick, p.internal_mu))
                        plastic = wp.max(plastic, (rest - gap) / rest - 0.025)
    return dv, strain, plastic

@wp.func
def _blade_contact(p: Patch, b: Blade, x: wp.vec3, v: wp.vec3, radius: float):
    # Closest point on a finite sheet, with rising back and low side rims.
    # Use the actual local rigid wall velocity, including angular motion.
    q = wp.transform_point(wp.transform_inverse(b.pose), x)
    h = 0.5 * p.thickness
    lateral = 0.5 * p.dx + h
    vertical = radius + h
    extent = wp.max(lateral, vertical)
    dv = wp.vec3()
    torque = wp.vec3()
    compression = float(0.0)
    if (q[0] < extent and q[0] > -p.length - extent and wp.abs(q[1]) < p.half_width + extent
            and q[2] > -extent and q[2] < p.back + p.rim + extent):
        left = wp.clamp(q[1], h - p.half_width, p.half_width - h)
        # Piecewise chords approximate the elliptical rear cross-section.
        flat = p.length * 0.62
        closest = wp.vec3(wp.clamp(q[0], -flat, 0.0), left, h)
        if q[0] < -flat + extent:
            last = wp.vec3(-flat, left, h)
            for k in range(1, 5):
                angle = float(k) * 0.3926990817
                end = wp.vec3(-flat - (p.length - flat) * wp.sin(angle), left,
                              h + p.back * (1.0 - wp.cos(angle)))
                seg = end - last
                pt = last + wp.clamp(wp.dot(q - last, seg) / wp.dot(seg, seg), 0.0, 1.0) * seg
                if wp.length_sq(q - pt) < wp.length_sq(q - closest):
                    closest = pt
                last = end
        lip = wp.vec3(closest[0], wp.sign(q[1]) * (p.half_width - h),
                      wp.clamp(q[2], closest[2], closest[2] + p.rim * (1.0 + 0.75 * closest[0] / p.length)))
        if wp.length_sq(q - lip) < wp.length_sq(q - closest):
            closest = lip
        # The material fills one cell laterally and the sampled cover
        # depth vertically. An isotropic depth radius would already
        # intersect the rim at rest when the cells are narrower than tall.
        rot = wp.transform_get_rotation(b.pose)
        d = wp.quat_rotate(rot, q - closest)
        scaled = wp.vec3(d[0] / lateral, d[1] / lateral, d[2] / vertical)
        dist = wp.length(scaled)
        if dist < 1.0:
            gradient = wp.vec3(scaled[0] / lateral, scaled[1] / lateral, scaled[2] / vertical)
            normal = wp.normalize(gradient)
            r = wp.quat_rotate(rot, closest)
            rel = v - b.velocity - wp.cross(b.omega, r)
            penetration = (1.0 - dist) * wp.min(lateral, vertical)
            kick = wp.max(0.0, 0.30 * penetration / _DT - wp.dot(rel, normal))
            dv = kick * normal + _friction(rel, normal, kick, p.blade_mu)
            torque = wp.cross(r, dv)
            compression = wp.max(0.0, penetration / (2.0 * radius) - 0.025)
    return dv, torque, compression


@wp.func
def _terrain(p: Patch, f: State, e: int, x: wp.vec3):
    # Bottom grains are frozen to the paving. The old windrow is a fixed
    # ridge with its own sloping contact normal.
    u = (x[0] - p.initial[0][0]) / p.dx + 0.5
    v = (x[1] - p.initial[0][1]) / p.dy + 0.5
    h = float(0.0)
    normal = wp.vec3(0.0, 0.0, 1.0)
    if u >= 0.0 and u < float(_NX) and v >= 0.0 and v < float(_NY):
        h = p.basal - f.indentation[e, int(u) * _NY + int(v)]
    elif x[0] > p.pile_x[0] and x[0] < p.pile_x[1] and wp.abs(x[1] - p.pile[0]) < 2.5 * p.pile[2]:
        a = (x[1] - p.pile[0]) / p.pile[2]
        edge = wp.min(x[0] - p.pile_x[0], p.pile_x[1] - x[0])
        top = p.pile[1] * wp.exp(-a * a)
        h = top * wp.min(1.0, edge / 0.10)
        slope = float(0.0)
        if edge < 0.10:
            slope = 10.0 * top * wp.sign(p.pile_x[0] + p.pile_x[1] - 2.0 * x[0])
        normal = wp.normalize(wp.vec3(-slope, 2.0 * h * a / p.pile[2], 1.0))
    return h, normal


@wp.func
def _on_blade(p: Patch, b: Blade, x: wp.vec3):
    q = wp.transform_point(wp.transform_inverse(b.pose), x)
    return (q[0] > -p.length - 0.02 and q[0] < 0.02 and wp.abs(q[1]) < p.half_width + 0.02
            and q[2] > -0.01 and q[2] < p.back + 0.12)


@wp.func
def _substep(p: Patch, f: State, b: Blade, e: int, i: int):
    x = f.x[e, i]
    v = f.v[e, i]
    vol = f.volume[e, i]
    broken = f.broken[e, i]
    radius = p.radius[i] * vol
    mass = p.mass[i]
    depth, basal_j, basal_m = _crush(p, b, i, f.indentation[e, i])
    ground, up = _terrain(p, f, e, x)
    pair_dv, strain, plastic = _pairs(p, f, e, i, x, v, vol, broken)
    predicted = v + pair_dv + wp.vec3(0.0, 0.0, -p.gravity * _DT)
    blade_dv, blade_m, comp = _blade_contact(p, b, x, predicted, radius)
    free = predicted + blade_dv
    # Inelastic floor projection with Coulomb slip. Momentum change is
    # accounted independently of the impulses returned to the drive.
    gap = x[2] - ground - radius
    floor_dv = wp.vec3()
    if gap + _DT * free[2] < 0.0:
        kick = wp.max(0.0, -wp.dot(free, up) - wp.min(gap, 0.0) * 0.25 / _DT)
        floor_dv = up * kick + _friction(free, up, kick, p.floor_mu)
    new_v = free + floor_dv
    new_x = x + new_v * _DT
    # Return excess strain to the yield surface by reducing the equivalent
    # clod thickness. Irreversibility is independent of the contact label.
    crush = wp.max(plastic, comp)
    # Limit densification to the plastic work the collision can supply.
    # For a perfectly inelastic normal collision the lost kinetic energy
    # is half the effective mass times the squared approach speed.
    energy = 0.5 * mass * (wp.length_sq(pair_dv) + wp.length_sq(blade_dv))
    capacity = p.pressure * p.strength[i] * p.dx * p.dy * 2.0 * p.radius[i]
    reduction = wp.min(0.45 * vol * crush, energy / capacity)
    new_volume = wp.max(1.0 - p.crush_limit / p.basal, vol - reduction)
    damage = broken
    if strain > p.fracture or -wp.log(new_volume) > p.fracture:
        damage = 1
    lifted = f.lifted[e, i]
    if new_x[2] - p.initial[i][2] > 0.08 and _on_blade(p, b, new_x) and wp.length_sq(blade_dv) > 0.0:
        lifted = 1
    # Finish all neighbor and bed reads before updating any particle.
    _sync()
    f.v[e, i] = new_v
    f.x[e, i] = new_x
    f.indentation[e, i] = depth
    f.volume[e, i] = new_volume
    f.broken[e, i] = damage
    f.lifted[e, i] = lifted
    reaction = basal_j - mass * blade_dv
    moment = basal_m - mass * blade_m
    return reaction, moment, basal_j, mass * floor_dv


@wp.func
def _grounded(p: Patch, f: State, e: int, i: int):
    x = f.x[e, i]
    h, normal = _terrain(p, f, e, x)
    return x[2] <= h + p.radius[i] * f.volume[e, i] + 0.003 and wp.length_sq(f.v[e, i]) < 0.04


@wp.func
def _landed(p: Patch, f: State, e: int, i: int, eligible: bool):
    # A settled clod may be supported by the previous layer of the throw.
    # Reject slow ballistic apices by requiring a support path to the floor.
    x = f.x[e, i]
    neighbors = _nearby(x, 1.44 * p.dx * p.dx)
    if not eligible or wp.length_sq(f.v[e, i]) >= 0.04:
        return False
    if _grounded(p, f, e, i):
        return True
    for k in range(7):
        mask = neighbors[k]
        while mask != 0:
            bit = _first(mask)
            mask = mask ^ (1 << bit)
            j = 32 * k + bit
            d = x - f.x[e, j]
            reach = 0.5 * p.dx * (f.volume[e, i] + f.volume[e, j]) + 0.003
            if d[2] > 0.0 and wp.length(d) <= reach and _grounded(p, f, e, j):
                return True
    return False


@wp.kernel(enable_backward=False)
def _reset(p: Patch, f: State, mask: wp.array(dtype=wp.bool)):
    e, i = wp.tid()
    if mask[e]:
        f.x[e, i] = p.initial[i]
        f.v[e, i] = wp.vec3()
        f.indentation[e, i] = 0.0
        f.volume[e, i] = 1.0
        f.broken[e, i] = 0
        f.lifted[e, i] = 0
        if i == 0:
            b = Blade()
            b.pose = p.path[0]
            f.blade[e] = b
            f.potential[e] = 0.0
        if i < f.observation.shape[1]:
            f.observation[e, i] = 0.0
            if i == 7:
                f.observation[e, i] = wp.transform_get_translation(p.path[0])[2]
            if i == 10:
                f.observation[e, i] = 1.0
        if i < f.diagnostics.shape[1]:
            f.diagnostics[e, i] = 0.0


@wp.kernel(enable_backward=False)
def _step(p: Patch, f: State, actions: wp.array2d(dtype=float), reward: wp.array(dtype=float),
          success: wp.array(dtype=wp.bool), failure: wp.array(dtype=wp.bool)):
    e, i = wp.tid()
    a = wp.vec3(actions[e, 0], actions[e, 1], actions[e, 2])
    floor_j = wp.vec3()
    bed_j = wp.vec3()
    blade_j = wp.vec3()
    for sub in range(int(_SUBSTEPS)):
        if i == 0:
            f.blade[e] = _drive(p, f.blade[e], a)
        _sync()
        b = f.blade[e]
        j, m, bed, floor = _substep(p, f, b, e, i)
        bed_j += bed
        floor_j += floor
        impulse = _total(j)
        moment = _total(m)
        blade_j += impulse
        if i == 0:
            b.impulse = impulse
            b.angular = moment
            b.peak = wp.max(b.peak, wp.length(impulse) / _DT)
            f.blade[e] = b
        _sync()

    b = f.blade[e]
    x = f.x[e, i]
    v = f.v[e, i]
    mass = p.mass[i]
    contact = _on_blade(p, b, x)
    carried = f.lifted[e, i] != 0
    resting = _landed(p, f, e, i, carried and not contact)
    outside = -x[1] - p.lane
    rise = wp.clamp((x[2] - p.initial[i][2]) / 0.2, 0.0, 1.0)
    travel = wp.clamp((p.initial[i][1] - x[1]) / 0.65, 0.0, 1.0)
    invalid = (not wp.isfinite(x) or not wp.isfinite(v) or x[2] < -0.005 or wp.length_sq(v) > 100.0)
    # All reductions are collective, including the diagnostic impulse sums.
    lifted = _sum(mass * float(carried))
    on = _sum(mass * float(contact))
    held = _sum(mass * float(contact and carried))
    landed = _sum(mass * float(resting))
    far = _sum(mass * float(resting and outside >= 0.30))
    cut_area = _sum(f.indentation[e, i] / p.crush_limit * p.dx * p.dy)
    compacted = _sum(mass * (1.0 - f.volume[e, i]))
    damage = _sum(float(f.broken[e, i])) / float(_COUNT)
    transport = _sum(mass * (rise + 2.0 * travel * float(carried)))
    momentum = _total(mass * v)
    base = _total(bed_j)
    floor = _total(floor_j)
    bad = _sum(float(invalid))
    if i == 0:
        # Only physical work and mass transport contribute. A tag follows
        # a particular clod from blade contact through release and landing.
        potential = 14.0 * cut_area + transport + 1.5 * lifted + 5.0 * far
        score = potential - f.potential[e]
        f.potential[e] = potential
        failed = bad > 0.0 or not wp.isfinite(b.phase) or not wp.isfinite(score)
        reward[e] = wp.where(failed, -1.0, score)
        center = wp.transform_get_translation(b.pose)
        # A one-pass scoop has missed when it reaches the far side of the
        # lane without a viable bite. A stopped blade can still resume.
        missed = center[1] < -p.lane - p.half_width and lifted < 0.8
        failure[e] = failed or missed
        success[e] = not failed and lifted >= 0.8 and landed >= 0.8 * lifted and far >= 0.5 * landed
        normal = wp.quat_rotate(wp.transform_get_rotation(b.pose), wp.vec3(0.0, 0.0, 1.0))
        f.observation[e, 0] = b.phase / 10.4
        f.observation[e, 1] = b.rate
        f.observation[e, 2] = b.trim[1] / 0.15
        f.observation[e, 3] = b.trim[2] / 0.12
        f.observation[e, 4] = cut_area / 0.1
        for k in range(3):
            f.observation[e, 5 + k] = center[k]
            f.observation[e, 8 + k] = normal[k]
            f.observation[e, 11 + k] = b.velocity[k]
            f.observation[e, 14 + k] = blade_j[k] / (100.0 * _DT * float(_SUBSTEPS))
            f.observation[e, 21 + k] = momentum[k]
            f.diagnostics[e, k] = blade_j[k]
            f.diagnostics[e, 3 + k] = base[k]
            f.diagnostics[e, 6 + k] = floor[k]
        f.observation[e, 17] = damage
        f.observation[e, 18] = lifted
        f.observation[e, 19] = held
        f.observation[e, 20] = far
        f.diagnostics[e, 9] = b.peak
        f.diagnostics[e, 10] = b.peak_drive
        f.diagnostics[e, 11] = on
        f.diagnostics[e, 12] = landed
        f.diagnostics[e, 13] = compacted


def _make_patch(cfg, seed):
    """Build a single immutable material lattice and the planned blade track."""
    s, sol, drive = cfg["snow"], cfg["solver"], cfg["drive"]
    spec = ShovelSpec(**cfg["shovel"])
    # A rigid coordinate change removes the carrier yaw and translation.
    motion = dict(cfg["motion"], lip_start=[0.0, 0.0], yaw_deg=0.0)
    plan = ShovelPlan(spec, motion)
    p = Patch()
    p.hz = float(drive["sample_hz"])
    times = np.linspace(0, plan.duration, round(plan.duration * p.hz) + 1)
    x, rotation = zip(*(plan.pose(t) for t in times))
    p.path = wp.array(np.column_stack((x, Rotation.from_matrix(np.array(rotation)).as_quat())),
                      dtype=wp.transform)
    p.tau = float(drive["time_constant_s"])
    p.stall = float(drive["stall_force_n"])
    p.lever = float(drive["rotation_radius_m"])
    x0, x1 = s["x_range"]
    y0, y1 = s["cleared_right"], s["y_range"][1]
    p.dx, p.dy = (x1 - x0) / _NX, (y1 - y0) / _NY
    p.basal = float(s["basal_layer"])
    p.crush_limit = p.basal * (1.0 - float(s["density"]) / 917.0)
    u, v = np.meshgrid(x0 + (np.arange(_NX) + 0.5) * p.dx,
                       y0 + (np.arange(_NY) + 0.5) * p.dy, indexing="ij")
    u, v = u.ravel(), v.ravel()
    thickness = cover_height(s, u, v) - p.basal
    initial = np.column_stack((u, v, p.basal + 0.5 * thickness))
    density = float(s["density"]) * _field(initial, s["density_cov"], s["strength_length"], seed=5 + seed)
    strength = _field(initial, s["strength_cov"], s["strength_length"], seed=5 + seed)
    p.initial = wp.array(initial, dtype=wp.vec3)
    p.mass = wp.array(p.dx * p.dy * thickness * density, dtype=float)
    p.radius = wp.array(0.5 * thickness, dtype=float)
    p.strength = wp.array(strength, dtype=float)
    scale = np.sinh(-float(s["hardening"]) * np.log(float(s["initial_jp"])))
    p.pressure = float(s["yield_pressure"]) * scale
    p.cohesion = float(s["yield_stress"]) * scale
    p.fracture = float(s["fracture_strain"])
    p.gravity = -float(sol["gravity"][2])
    p.internal_mu = float(s["friction"])
    p.blade_mu = float(sol["shovel_friction"])
    p.floor_mu = float(sol["ground_friction"])
    p.half_width = 0.5 * spec.blade_width
    p.length = spec.blade_length
    p.thickness = spec.thickness
    p.back = spec.back_height
    p.rim = spec.rim_height
    pile = s["pile"]
    p.pile = wp.vec3(pile["y"], pile["height"], pile["half_width"])
    p.pile_x = wp.vec2(*pile["x"])
    p.lane = float(cfg["verify"]["band_half_width"])
    return p


class TrainingBatch:
    """GPU-only shovel control. Each row commands throttle, lift and side trim."""

    action_dim = 3
    obs_dim = 24
    horizon = 208
    dt = 0.05

    def __init__(self, num_envs, device, seed=0):
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("shovel_snow needs a positive integer num_envs")
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("shovel_snow training requires a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.num_envs = num_envs
        cfg = yaml.safe_load((Path(__file__).resolve().parents[3] / "configs/shovel_snow.yaml").read_text())
        wp.init()
        self._cuda = wp.device_from_torch(self.device)
        with wp.ScopedStream(wp.stream_from_torch(self.device)):
            self._patch = p = _make_patch(cfg, seed)
            self._state = f = State()
            shape = (num_envs, _COUNT)
            f.x = wp.empty(shape, dtype=wp.vec3)
            f.v = wp.empty_like(f.x)
            f.volume = wp.empty(shape, dtype=float)
            f.indentation = wp.empty_like(f.volume)
            f.broken = wp.empty(shape, dtype=int)
            f.lifted = wp.empty_like(f.broken)
            f.blade = wp.empty(num_envs, dtype=Blade)
            f.potential = wp.empty(num_envs, dtype=float)
            f.observation = wp.empty((num_envs, self.obs_dim), dtype=float)
            f.diagnostics = wp.empty((num_envs, 14), dtype=float)
            self._all = wp.ones(num_envs, dtype=wp.bool)
            self._observations = wp.to_torch(f.observation)
            self.diagnostics = wp.to_torch(f.diagnostics)
            self.position = wp.to_torch(f.x)
            self.velocity = wp.to_torch(f.v)
            self.mass = wp.to_torch(p.mass)
            self.volume_ratio = wp.to_torch(f.volume)
            self.damage = wp.to_torch(f.broken)
            self.lifted = wp.to_torch(f.lifted)
            self.indentation = wp.to_torch(f.indentation)
        self._nominal = torch.zeros((num_envs, self.action_dim), device=self.device, dtype=torch.float32)
        self._nominal[:, 0] = 1.0
        self.reset()

    def _validate(self, values, shape, dtype):
        if values.shape != shape or values.dtype != dtype or values.device != self.device:
            raise ValueError(f"expected {shape} {dtype} on {self.device}")
        return wp.from_torch(values.detach().contiguous())

    def _launch(self, kernel, *args):
        wp.launch(kernel, dim=(self.num_envs, _COUNT), block_dim=_COUNT,
                  inputs=[self._patch, self._state, *args], device=self._cuda,
                  stream=wp.stream_from_torch(self.device))

    def reset(self, mask=None):
        selected = self._all if mask is None else self._validate(mask, (self.num_envs,), torch.bool)
        self._launch(_reset, selected)

    def observe(self):
        return self._observations.clone()

    def nominal_actions(self):
        return self._nominal.clone()

    def step(self, actions):
        a = self._validate(actions, (self.num_envs, self.action_dim), torch.float32)
        reward = torch.empty(self.num_envs, dtype=torch.float32, device=self.device)
        success = torch.empty(self.num_envs, dtype=torch.bool, device=self.device)
        failure = torch.empty_like(success)
        self._launch(_step, a, wp.from_torch(reward), wp.from_torch(success), wp.from_torch(failure))
        return reward, success, failure

    def close(self):
        """There's no external simulation process or persistent graph."""
        self._state = self._patch = self._all = self._nominal = self._observations = None
        self.position = self.velocity = self.mass = self.volume_ratio = None
        self.damage = self.lifted = self.indentation = self.diagnostics = None
