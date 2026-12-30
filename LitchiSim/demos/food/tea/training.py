"""Reduced CUDA strainer for policy rollouts. See README for model limits."""

import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
import torch
import warp as wp
import yaml

from .liner import liner


_ROOT = Path(__file__).resolve().parents[3]
_PANELS = 16
_PARCELS = 50
_SUBSTEPS = 20
_H = 0.1 / _SUBSTEPS
_RADIUS = 0.011  # Porous agglomerate of ten leaves
_GRAVITY = 9.81
_LIP = 0.116
_RIM = 0.118
_THROAT = 0.107
_BASE = 0.095
_TABLE = -0.3014214  # TimberTop.001 upper surface relative to the pot rim
_FLOW = 20.0  # parcels per second at full opening
_AIM = 1.2  # m/s of horizontal discharge velocity
_LIFT = 0.040
_TAU = 6.283185307179586


@wp.struct
class _Model:
    # Local cylindrical section of a stationary, upright pot. Rim is at z = 0.
    profile: wp.array(dtype=wp.vec2)
    floor: float
    initial: wp.array(dtype=wp.vec3)
    drop: wp.array(dtype=float)
    mass: wp.array(dtype=wp.vec3)
    pin: int
    angle: float
    force: float
    friction: float
    sites: wp.array(dtype=wp.vec3)
    velocity: wp.array(dtype=wp.vec3)
    parcel_mass: float


@wp.struct
class _Worlds:
    control: wp.array2d(dtype=float)
    clock: wp.array(dtype=int)
    held: wp.array(dtype=int)
    traction: wp.array(dtype=float)
    charge: wp.array(dtype=float)
    count: wp.array(dtype=int)
    load: wp.array2d(dtype=float)
    reaction: wp.array2d(dtype=wp.vec4)
    potential: wp.array(dtype=float)
    obs: wp.array2d(dtype=float)
    reward: wp.array(dtype=float)
    success: wp.array(dtype=bool)
    failure: wp.array(dtype=bool)


@wp.kernel(enable_backward=False)
def _reset(
    m: _Model, w: _Worlds, mask: wp.array(dtype=bool),
    cloth: wp.array2d(dtype=wp.vec3), cloth_v: wp.array2d(dtype=wp.vec3),
    leaf: wp.array2d(dtype=wp.vec3), leaf_v: wp.array2d(dtype=wp.vec3),
):
    e, i = wp.tid()
    if not mask[e]:
        return
    if i == 0:
        w.clock[e] = 0
        w.held[e] = 1
        w.traction[e] = 0.0
        w.charge[e] = 0.0
        w.count[e] = 0
        w.potential[e] = 0.0
    if i < _PANELS:
        cloth[e, i] = m.initial[i]
        cloth_v[e, i] = wp.vec3()
        w.load[e, i] = 0.0
    leaf[e, i] = wp.vec3()
    leaf_v[e, i] = wp.vec3()
    w.reaction[e, i] = wp.vec4()


@wp.kernel(enable_backward=False)
def _feed(
    m: _Model, w: _Worlds, x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3),
):
    # A finite charge crosses the gate at the commanded mass flux. No clock
    # or target fill count enters this kernel. A blocked outlet stalls flow.
    e = wp.tid()
    i = w.count[e]
    rate = wp.max(0.0, w.control[e, 2])
    if i >= _PARCELS or rate == 0.0:
        return
    charge = w.charge[e] + rate * (_FLOW * _H)
    w.charge[e] = wp.min(charge, 1.0)
    if charge < 1.0:
        return
    p = m.sites[i]
    for j in range(i):
        if wp.length_sq(x[e, j] - p) < (2.0 * _RADIUS + 0.0001) ** 2.0:
            return
    x[e, i] = p
    v[e, i] = m.velocity[i] + _AIM * wp.vec3(w.control[e, 3], w.control[e, 4], 0.0)
    w.charge[e] = wp.where(i + 1 == _PARCELS, 0.0, charge - 1.0)
    w.count[e] = i + 1


@wp.func
def _bounce(v: wp.vec3, n: wp.vec3, surface_vz: float, mass_ratio: float):
    # Normal impulse, then tangential sliding with Coulomb friction. Only
    # the vertical DOF of a guided panel contributes to effective mass.
    rel = v - wp.vec3(0.0, 0.0, surface_vz)
    vn = wp.dot(rel, n)
    t = rel - n * vn
    impulse = 1.04 * wp.max(0.0, -vn) / (1.0 + mass_ratio * n[2] * n[2])
    return v + n * impulse - t * wp.min(1.0, 0.4 * impulse / wp.max(1.0e-8, wp.length(t)))


@wp.func
def _angle(m: _Model, x: wp.vec3):
    a = wp.atan2(x[1], x[0]) - m.angle
    return (a / _TAU - wp.floor(a / _TAU)) * float(_PANELS)


@wp.kernel(enable_backward=False)
def _fly(
    m: _Model, w: _Worlds,
    cloth: wp.array2d(dtype=wp.vec3), cloth_v: wp.array2d(dtype=wp.vec3),
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3),
    next_x: wp.array2d(dtype=wp.vec3), next_v: wp.array2d(dtype=wp.vec3),
):
    e, i = wp.tid()
    count = w.count[e]
    if i >= count:
        return

    # Equal mass, simultaneous pair impulses from the same incoming state.
    # Check every other active parcel in this world. No contact list limit.
    p = x[e, i]
    u = v[e, i]
    dv = wp.vec3()
    for j in range(count):
        d = p - x[e, j]
        d2 = wp.length_sq(d)
        if d2 < 4.0 * _RADIUS * _RADIUS and d2 > 1.0e-14:
            r = wp.sqrt(d2)
            n = d / r
            approach = wp.dot(v[e, j] - u, n)
            # Resolve overlap through equal and opposite impulses. A
            # position-only correction leaves supported stacks falling in
            # velocity space even when their centers have stopped moving.
            compression = (2.0 * _RADIUS - r) / _H
            dv += wp.max(0.0, 0.35 * approach + 0.22 * compression) * n
    u += dv + wp.vec3(0.0, 0.0, -_GRAVITY * _H)
    q = p + u * _H

    # Two adjacent meridians interpolate the fabric at the impact. Transfer
    # the vertical reaction back to their live masses in _drape.
    angle = _angle(m, q)
    a = int(angle) % _PANELS
    b = (a + 1) % _PANELS
    t = angle - wp.floor(angle)
    z = wp.lerp(cloth[e, a], cloth[e, b], t)
    vz = wp.lerp(cloth_v[e, a], cloth_v[e, b], t)
    inv = (1.0 - t) * (1.0 - t) * m.parcel_mass / m.mass[a][1] + t * t * m.parcel_mass / m.mass[b][1]
    r = wp.length(wp.vec2(q[0], q[1]))
    nr = wp.vec3(q[0], q[1], 0.0) / wp.max(r, 1.0e-8)
    up = wp.vec3(0.0, 0.0, 1.0)
    h = wp.max(z[0] - z[1], 0.02)
    slope = (_THROAT - _BASE) / h
    wpos = wp.clamp((q[2] - z[1]) / h, 0.0, 1.0)
    side = _BASE + wpos * (_THROAT - _BASE)
    inner = wp.length(wp.vec2(p[0], p[1])) <= side
    before = u[2]
    if q[2] >= z[0]:
        # Rounded top of the turned cuff can deflect a marginal shot.
        d = nr * (r - _LIP) + up * (q[2] - z[0])
        gap = wp.length(d)
        if gap < _RADIUS + 0.006:
            n = d / wp.max(gap, 1.0e-8)
            q += n * (_RADIUS + 0.006 - gap)
            u = _bounce(u, n, vz[0], inv)
    elif inner and r > side - _RADIUS:
        n = wp.normalize(-nr + slope * up)
        q -= nr * (r - side + _RADIUS)
        u = _bounce(u, n, wp.lerp(vz[1], vz[0], wpos), inv)
    elif not inner and r < _RIM + _RADIUS:
        q += nr * (_RIM + _RADIUS - r)
        u = _bounce(u, nr, 0.0, 0.0)
    side_j = m.parcel_mass * (before - u[2])
    floor_j = float(0.0)
    if q[2] < z[1] + _RADIUS and inner:
        before = u[2]
        q[2] = z[1] + _RADIUS
        u = _bounce(u, up, vz[1], inv)
        floor_j = m.parcel_mass * (before - u[2])
    if q[2] < _TABLE + _RADIUS:
        q[2] = _TABLE + _RADIUS
        u = _bounce(u, up, 0.0, 0.0)
    w.reaction[e, i] = wp.vec4(float(a), t, wpos * side_j, (1.0 - wpos) * side_j + floor_j)
    next_x[e, i] = q
    next_v[e, i] = u


@wp.func
def _hem_radius(draw: float, drop: float):
    # A turned hem rises against the shell, rolls over the crown and can
    # leave the support on the inside. draw is transported material length.
    return 0.124 - wp.clamp(draw - drop, 0.0, 0.018)


@wp.kernel(enable_backward=False)
def _drape(
    m: _Model, w: _Worlds,
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3),
    next_x: wp.array2d(dtype=wp.vec3), next_v: wp.array2d(dtype=wp.vec3),
):
    # Each meridian carries two vertical masses and a slip coordinate. The
    # hoop fixes the radii. Axial stretch is stiff, compression wrinkles.
    e, i = wp.tid()
    prev = (i + _PANELS - 1) % _PANELS
    after = (i + 1) % _PANELS
    q = x[e, i]
    mass = m.mass[i]
    mt = mass[0]
    mb = mass[1]
    load = wp.vec2()
    for j in range(w.count[e]):
        pair = w.reaction[e, j]
        a = int(pair[0])
        if a == i or a == prev:
            weight = wp.where(a == i, 1.0 - pair[1], pair[1])
            load += weight * wp.vec2(pair[2], pair[3])
    w.load[e, i] = -load[0] - load[1]
    shear = x[e, prev] + x[e, after] - 2.0 * q
    u = v[e, i]
    top_v = 0.91 * u[0] - _H * _GRAVITY + (load[0] + _H * 2.0 * shear[0]) / mt
    base_v = 0.91 * u[1] - _H * _GRAVITY + (load[1] + _H * 2.5 * shear[1]) / mb
    top = q[0] + _H * top_v
    bottom = q[1] + _H * base_v
    rest = m.initial[i][0] - m.initial[i][1] + q[2]
    supported = _hem_radius(q[2], m.drop[i]) > _RIM
    stop = wp.where(supported, 0.0, m.floor)
    # Backward Euler on tension in a panel, first with the grip as a
    # prescribed boundary, then free if the required traction exceeds mu*N.
    stiffness = 120.0
    fixed = bool(False)
    if i == m.pin:
        w.traction[e] = 0.0
    if i == m.pin and w.held[e] != 0:
        goal = m.initial[i][0] + _LIFT * w.control[e, 1]
        pad = wp.max(stop, q[0] + wp.clamp(goal - q[0], -0.2 * _H, 0.2 * _H))
        tension = wp.max(0.0, pad - wp.max(bottom, m.floor) - rest) / (1.0 / stiffness + _H * _H / mb)
        required = wp.abs(tension + mt * (pad - top) / (_H * _H))
        w.traction[e] = required
        normal = m.force * wp.max(0.0, w.control[e, 0])
        if normal > 0.0 and required <= m.friction * normal:
            top = pad
            fixed = True
        else:
            w.held[e] = 0
    top = wp.max(top, stop)
    bottom = wp.max(bottom, m.floor)
    movable = wp.where(fixed or top <= stop, 0.0, 1.0 / mt)
    tension = wp.max(0.0, top - bottom - rest) / (1.0 / stiffness + _H * _H * (movable + 1.0 / mb))
    top = wp.max(stop, top - _H * _H * movable * tension)
    bottom += _H * _H * tension / mb

    # Capstan friction on the turned cuff. Above the static limit a
    # viscous slip law dissipates excess work. No pin survives release.
    draw = q[2]
    if not fixed and top <= stop and supported:
        outer = mass[2] * _GRAVITY
        inner = wp.max(0.0, tension + (mt - mass[2]) * _GRAVITY + 0.6 * shear[2])
        ratio = wp.exp(m.friction * 3.14159265)
        drive = wp.max(0.0, inner - outer * ratio) - wp.max(0.0, outer - inner * ratio)
        draw += _H * drive / 0.4
    updated = wp.vec3(top, bottom, draw)
    next_x[e, i] = updated
    next_v[e, i] = (updated - q) / _H


@wp.func
def _inside(m: _Model, r: float, z: float, eps: float):
    if z < m.floor - eps or z > eps:
        return False
    # The same inner-wall cross sections as the native verification.
    radius = m.profile[0][1]
    for k in range(1, m.profile.shape[0]):
        a = m.profile[k - 1]
        b = m.profile[k]
        if z < b[0]:
            radius = wp.lerp(a[1], b[1], wp.max(0.0, (z - a[0]) / (b[0] - a[0])))
            break
        radius = b[1]
    return r <= radius + eps


@wp.kernel(enable_backward=False)
def _readout(
    m: _Model, w: _Worlds, resetting: bool, mask: wp.array(dtype=bool),
    cloth: wp.array2d(dtype=wp.vec3), cloth_v: wp.array2d(dtype=wp.vec3),
    x: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3),
):
    e = wp.tid()
    if resetting and not mask[e]:
        return
    mean = wp.vec3()
    moving = float(0.0)
    seated = float(0.0)
    outside = float(0.0)
    cloth_in = float(0.0)
    load = float(0.0)
    invalid = bool(False)
    for k in range(m.initial.shape[0]):
        panel = cloth[e, k]
        mean += panel
        moving += wp.abs(cloth_v[e, k][1])
        radius = _hem_radius(panel[2], m.drop[k])
        if radius > _RIM:
            outside += 1.0
            if panel[0] <= 0.001:
                seated += 1.0
        # Sample each meridian by material coordinates. The native liner has
        # 28 inner rings, seven cuff rings and 253 additional base vertices.
        if _inside(m, 0.075, panel[1], 0.00035):
            cloth_in += 253.0 / 96.0
        for j in range(28):
            f = float(j) / 27.0
            if _inside(m, wp.lerp(0.082, _THROAT, f), wp.lerp(panel[1], panel[0], f), 0.00035):
                cloth_in += 1.0
        load += w.load[e, k]
        if not wp.isfinite(wp.length_sq(panel) + wp.length_sq(cloth_v[e, k])):
            invalid = True
    mean /= float(_PANELS)
    seated /= float(_PANELS)
    outside /= float(_PANELS)
    cloth_in /= float(_PANELS) * (35.0 + 253.0 / 96.0)
    retained = int(0)
    settled = int(0)
    lost = int(0)
    centroid = wp.vec3()
    velocity = wp.vec3()
    peak = float(0.0)
    count = w.count[e]
    for i in range(count):
        p = x[e, i]
        speed = wp.length(v[e, i])
        centroid += p
        velocity += v[e, i]
        peak = wp.max(peak, speed)
        r = wp.length(wp.vec2(p[0], p[1]))
        if _inside(m, r, p[2], 0.00015):
            retained += 1
            if speed < 0.035 and p[2] < -0.10:
                settled += 1
        elif p[2] < -0.06 and r >= _RIM:
            lost += 1
        if not wp.isfinite(wp.length_sq(p) + speed) or speed > 10.0:
            invalid = True
    centroid /= float(wp.max(count, 1))
    velocity /= float(wp.max(count, 1))
    fill = float(retained) / float(_PARCELS)
    rest = float(settled) / float(_PARCELS)
    spill = float(lost) / float(_PARCELS)
    w.obs[e, 0] = float(w.held[e])
    w.obs[e, 1] = cloth[e, m.pin][0] / _LIFT
    w.obs[e, 2] = w.traction[e]
    w.obs[e, 3] = mean[0] / _LIFT
    w.obs[e, 4] = (mean[1] - m.floor) / 0.02
    w.obs[e, 5] = moving / float(_PANELS)
    w.obs[e, 6] = mean[2] / 0.02
    w.obs[e, 7] = load / _H
    w.obs[e, 8] = seated
    w.obs[e, 9] = outside
    w.obs[e, 10] = cloth_in
    w.obs[e, 11] = w.charge[e]
    w.obs[e, 12] = float(count) / float(_PARCELS)
    w.obs[e, 13] = fill
    w.obs[e, 14] = rest
    w.obs[e, 15] = spill
    for d in range(3):
        w.obs[e, 16 + d] = centroid[d] / _RIM
        w.obs[e, 19 + d] = velocity[d]
    w.obs[e, 22] = peak
    w.obs[e, 23] = float(count - lost - retained) / float(_PARCELS)
    potential = seated + 2.0 * cloth_in + 10.0 * fill + 6.0 * rest - 20.0 * spill
    w.reward[e] = wp.where(resetting, 0.0, potential - w.potential[e])
    w.potential[e] = potential
    failed = invalid or lost > 5 or outside < 0.95
    w.failure[e] = failed
    w.success[e] = (not failed and w.held[e] == 0 and seated >= 0.95 and cloth_in >= 0.8
                       and count == _PARCELS and settled >= 45 and retained + lost == count and load > 0.0)
    if not resetting:
        w.clock[e] += 1


def _pin_track(scene, cfg, cuff, top):
    """Vertical component of the source pad motion at the native pinch."""
    metadata = json.loads(scene["metadata"].tobytes())
    grip = cfg["grip"]
    hand = next(obj for obj in metadata["objects"] if obj["name"] == grip["object"])
    fps = metadata["fps"]
    transforms = scene["transforms"][:, hand["controller"]]
    start = cfg["timeline"]["source_start_s"]
    k = round(start * fps)
    u, _, vh = np.linalg.svd(transforms[:, :3, :3])
    rotations = u @ vh
    positions = cfg["scene_scale"] * transforms[:, :3, 3] - top
    local = (cuff - positions[k]) @ rotations[k]
    fingers = scene[hand["prefix"] + "_vertices"] * cfg["scene_scale"]
    gaps = cKDTree(fingers).query(local)[0]
    pins = np.argsort(gaps)[:grip["vertex_count"]]
    if gaps[pins].max() > grip["maximum_capture_gap_m"]:
        raise ValueError("tea pinch is outside the source gripper")
    height = positions[:, 2] + rotations[:, 2] @ local[pins].mean(0)
    return pins, np.arange(len(height)) / fps - start, height


def _inputs(seed, device):
    cfg = yaml.safe_load((_ROOT / "configs/tea.yaml").read_text())
    folder = _ROOT / "data/runtime/tea"
    scale = float(cfg["scene_scale"])
    if scale != 0.25:
        raise ValueError("tea training uses the quarter-scale pot")
    m = _Model()
    with np.load(folder / "physics.npz", allow_pickle=False) as pot:
        height = scale * pot["cavity_heights"]
        top = np.r_[pot["cavity_center_xy"] * scale, height[-1]]
        profile = np.column_stack((height - top[2], scale * pot["cavity_radii"]))
        m.floor = float(scale * (pot["floor_position"][2] + pot["floor_half_height"]) - top[2])
    m.profile = wp.array(profile, dtype=wp.vec2, device=device)
    # Resample the sewn rest shape, preserving its area and lifted pinch.
    rest, faces, cuff, _, lip, ring = liner(None, np.zeros(3), 1.0)
    a, b, c = rest[faces].transpose(1, 0, 2)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() * 0.5
    angles = np.arange(_PANELS) * _TAU / _PANELS
    m.pin = 0
    with np.load(folder / "scene.npz", allow_pickle=False) as scene:
        pins, key_times, heights = _pin_track(scene, cfg, rest[cuff], top)
    pinch = rest[cuff[pins]].mean(axis=0)
    m.angle = float(np.arctan2(pinch[1], pinch[0]))
    azimuth = np.arctan2(rest[cuff, 1], rest[cuff, 0])
    ids = np.cos(angles[:, None] + m.angle - azimuth).argmax(axis=1)
    initial = np.zeros((_PANELS, 3), dtype=np.float32)
    initial[:, 0] = rest[cuff[ids], 2]
    initial[:, 1] = rest[ids, 2]
    initial[m.pin, 0] = pinch[2]
    drop = -rest[lip + 5 * ring + ids, 2]
    density = cfg["cloth"]["area_density_kg_m2"]
    # Split the sidewall across the two nodes and add the hanging skirt
    # mass to the upper node. All panel masses sum to the native liner mass.
    skirt = density * 0.124 * _TAU * (drop + 0.01) / _PANELS
    body = (density * area - skirt.sum()) / _PANELS
    mass = np.column_stack((skirt + 0.4 * body, np.full_like(skirt, 0.6 * body), skirt))
    m.initial = wp.array(initial, dtype=wp.vec3, device=device)
    m.drop = wp.array(drop, dtype=float, device=device)
    m.mass = wp.array(mass, dtype=wp.vec3, device=device)
    m.force = cfg["grip"]["normal_n"]
    m.friction = cfg["grip"]["friction"]

    # One stratified sample per group of ten source discharges. Their times
    # inform only the optional nominal controller, never activation.
    with np.load(folder / "scene.npz", allow_pickle=False) as scene:
        sites = scene["tea_birth_positions_m"] * scale - top
        speeds = scene["tea_birth_velocities_m_s"] * scale
        vertices = scene["tea_leaf_vertices"] * scale
        sites[:, :2] += 0.5 * (vertices.max(axis=0) + vertices.min(axis=0))[:2]
        span = np.ptp(vertices, axis=0)
        m.parcel_mass = float(10.0 * cfg["leaves"]["area_density_kg_m2"] * span[0] * span[1])
        ids = np.arange(_PARCELS) * 10 + np.random.default_rng(seed).integers(0, 10, _PARCELS)
        m.sites = wp.array(sites[ids], dtype=wp.vec3, device=device)
        m.velocity = wp.array(speeds[ids], dtype=wp.vec3, device=device)
        births = scene["tea_birth_times_s"]
    timeline = cfg["timeline"]
    start = timeline["source_start_s"]
    delay = np.clip(births - timeline["pour_start_s"], 0.0, timeline["pour_end_s"] - timeline["pour_start_s"])
    births = births - start + delay * (timeline["pour_time_scale"] - 1.0)
    return m, births, cfg["grip"]["open_source_time_s"] - start, key_times, heights - pinch[2]


class TrainingBatch:
    """Five normalized controls on CUDA. Rewards are changes in physical state."""

    action_dim = 5
    obs_dim = 24
    horizon = 202
    dt = 0.1

    def __init__(self, num_envs, device, seed=0):
        if type(num_envs) is not int or num_envs < 1:
            raise ValueError("positive integer tea world count required")
        dev = torch.device(device)
        if dev.type != "cuda":
            raise ValueError("tea training requires CUDA")
        self.device = dev if dev.index is not None else torch.device("cuda", torch.cuda.current_device())
        self.num_envs = n = num_envs
        wp.init()
        self._device = d = wp.device_from_torch(self.device)
        m, births, opening, key_times, stroke = _inputs(seed, d)
        self._model = m
        self._state = w = _Worlds()

        def allocate(shape, dtype=wp.float32):
            return wp.empty(shape, dtype=dtype, device=d)

        w.control = allocate((n, self.action_dim))
        w.clock = allocate(n, wp.int32)
        w.held = allocate(n, wp.int32)
        w.traction = allocate(n)
        w.charge = allocate(n)
        w.count = allocate(n, wp.int32)
        w.load = allocate((n, _PANELS))
        w.reaction = allocate((n, _PARCELS), wp.vec4)
        w.potential = allocate(n)
        w.obs = allocate((n, self.obs_dim))
        w.reward = allocate(n)
        w.success = allocate(n, wp.bool)
        w.failure = allocate(n, wp.bool)
        self._actions = wp.to_torch(w.control)
        self._obs = wp.to_torch(w.obs)
        self._results = tuple(wp.to_torch(a) for a in (w.reward, w.success, w.failure))
        self.clock = wp.to_torch(w.clock)
        self._all = torch.ones(n, dtype=torch.bool, device=self.device)
        self._all_wp = wp.from_torch(self._all)
        self._data = tuple(allocate((n, k), wp.vec3) for k in (_PANELS, _PANELS, _PARCELS, _PARCELS))
        self._scratch = tuple(wp.empty_like(a) for a in self._data)
        self.cloth, self.cloth_velocity, self.leaves, self.leaf_velocity = map(wp.to_torch, self._data)
        self.emitted = wp.to_torch(w.count)

        times = np.arange(self.horizon) * self.dt
        nominal = np.zeros((self.horizon, self.action_dim), np.float32)
        nominal[:, 0] = times < opening - 1.0e-6
        # Vertical component of the native seating stroke, sampled at policy rate.
        nominal[:, 1] = np.interp(np.minimum(times + self.dt, opening), key_times, stroke) / _LIFT
        flow = np.histogram(births, bins=np.arange(self.horizon + 1) * self.dt)[0]
        nominal[:, 2] = flow / (10.0 * _FLOW * self.dt)
        # Hold the outlet open briefly for real clearances at the end of the pour.
        nominal[(times >= births[-1]) & (times < births[-1] + 0.5), 2] = 0.5
        self._nominal = torch.as_tensor(nominal, device=self.device)
        self._graph = None
        self.reset(None)
        with wp.ScopedStream(wp.Stream(d)):
            wp.load_module(module=__name__, device=d)
            with wp.ScopedCapture(device=d) as capture:
                current, scratch = self._data, self._scratch
                for _ in range(_SUBSTEPS):
                    wp.launch(_feed, n, inputs=[m, w, *current[2:]])
                    wp.launch(_fly, (n, _PARCELS), inputs=[m, w, *current, *scratch[2:]])
                    wp.launch(_drape, (n, _PANELS), inputs=[m, w, *current[:2], *scratch[:2]])
                    current, scratch = scratch, current
                assert current is self._data
                wp.launch(_readout, n, inputs=[m, w, False, self._all_wp, *current])
            self._graph = capture.graph

    def _stream(self):
        return wp.stream_from_torch(torch.cuda.current_stream(self.device))

    def reset(self, mask=None):
        if mask is None:
            mask = self._all
        if mask.shape != (self.num_envs,) or mask.device != self.device or mask.dtype != torch.bool:
            raise ValueError("tea reset expects one CUDA bool per world")
        selected = wp.from_torch(mask.contiguous())
        with wp.ScopedStream(self._stream()):
            args = [self._model, self._state]
            wp.launch(_reset, (self.num_envs, _PARCELS), inputs=[*args, selected, *self._data])
            wp.launch(_readout, self.num_envs, inputs=[*args, True, selected, *self._data])

    def nominal_actions(self):
        return self._nominal.index_select(0, self.clock.clamp(max=self.horizon - 1))

    def observe(self):
        return self._obs.clone()

    def step(self, actions):
        if (actions.shape != (self.num_envs, self.action_dim) or actions.device != self.device
                or actions.dtype != torch.float32):
            raise ValueError("tea actions must be CUDA float32 [worlds, 5]")
        if self._graph is None:
            raise RuntimeError("tea training batch is closed")
        torch.clamp(actions.detach(), -1.0, 1.0, out=self._actions)
        wp.capture_launch(self._graph, stream=self._stream())
        return tuple(a.clone() for a in self._results)

    def close(self):
        if self._graph is not None:
            wp.synchronize_device(self._device)
            self._graph = None
            self._state = self._model = self._data = self._scratch = None
            self._obs = self._results = self._actions = self._nominal = None
            self._all_wp = self._all = self.clock = self.emitted = None
            self.cloth = self.cloth_velocity = self.leaves = self.leaf_velocity = None
