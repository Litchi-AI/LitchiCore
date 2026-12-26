"""Conservative ice enthalpy, contact wetting and material feedback on CUDA."""

import numpy as np
import warp as wp

from litchisim.engine.backend.custom.phase_change import EnthalpySolid, PhaseMaterial
from litchisim.engine.backend.custom.phase_change_batch import (
    D,
    Phase,
    exchange,
    fraction,
    phase_spec,
)
from litchisim.engine.backend.custom.surface_film_batch import face_flux

# Dynamic viscosity of the cold melt film (Pa s).
WATER_VISCOSITY = 0.0013

from .model import COUNT, ICE

wp.set_module_options({"enable_backward": False})

# Surface indices. The working faces and exterior handles are disjoint.
PAD = COUNT
GRIP = PAD + 10
BIN = GRIP + 3
CUP = BIN + 15 * 10
PAN = CUP + 5 * 5
CELLS = PAN + 7 * 3
MASS = 0.0073
AREA = 6 * (2 * ICE) ** 2
HANDLE_AREA = 0.134 * 0.052
FIELDS = (
    "geom_size",
    "geom_pos",
    "geom_friction",
    "body_ipos",
    "body_mass",
    "body_inertia",
    "body_invweight0",
    "body_subtreemass",
    "dof_invweight0",
)


def surface(name, role):
    if role >= 20:
        return role - 20
    if 0 <= role < 10:
        return PAD + role
    if 10 <= role <= 12:
        if name.endswith("_grip"):
            return GRIP + role - 10
        if not name.endswith(("_stem", "_neck", "_join", "_return")):
            return (BIN, CUP, PAN)[role - 10]
    return -1


@wp.struct
class Film:
    water: wp.array2d(dtype=D)  # kg
    delta: wp.array2d(dtype=D)
    normal: wp.array2d(dtype=float)
    support: wp.array2d(dtype=float)
    links: wp.array(dtype=wp.vec2i)
    area: wp.array(dtype=D)
    patch: wp.array(dtype=int)
    thermal: wp.array2d(dtype=wp.vec4d)  # J/kg, kg melted, scale, J received
    depth: wp.array2d(dtype=float)  # micrometres
    mu: wp.array2d(dtype=float)


@wp.func
def cell(k: int, p: wp.vec3):
    if k == BIN:
        return (
            BIN
            + wp.clamp(int((p[0] + 0.15) / 0.020), 0, 14)
            + 15 * wp.clamp(int((p[1] + 0.10) / 0.020), 0, 9)
        )
    if k == CUP:
        return (
            CUP
            + wp.clamp(int((p[0] + 0.04212) / 0.016848), 0, 4)
            + 5 * wp.clamp(int((p[1] + 0.04212) / 0.016848), 0, 4)
        )
    if k == PAN:
        return (
            PAN
            + wp.clamp(int(p[0] / 0.019), 0, 6)
            + 7 * wp.clamp(int((p[1] + 0.039) / 0.026), 0, 2)
        )
    return k


@wp.kernel
def connect(
    f: Film,
    count: wp.array(dtype=int),
    world: wp.array(dtype=int),
    pair: wp.array(dtype=wp.vec2i),
    pos: wp.array(dtype=wp.vec3),
    force: wp.array(dtype=wp.spatial_vector),
    body: wp.array(dtype=int),
    origin: wp.array2d(dtype=wp.vec3),
    axes: wp.array2d(dtype=wp.mat33),
):
    i = wp.tid()
    if i >= count[0]:
        return
    e = world[i]
    a, b = pair[i][0], pair[i][1]
    x, y = f.patch[a], f.patch[b]
    load = wp.max(force[i][0], 0.0)
    f.links[i] = wp.vec2i(-1, -1)
    # Exchange with a free cube or a digit. Never smear the contents of
    # the scoop on the bin through the underside of the scoop.
    if load <= 0.0 or x < 0 or y < 0 or wp.min(x, y) >= GRIP or x == y:
        return
    lo, hi = wp.min(x, y), wp.max(x, y)
    if hi >= BIN:
        j = body[wp.where(x > y, a, b)]
        hi = cell(hi, wp.transpose(axes[e, j]) * (pos[i] - origin[e, j]))
    f.links[i] = wp.vec2i(lo, hi)
    wp.atomic_add(f.normal, e, lo, load)
    wp.atomic_add(f.normal, e, hi, load)
    if lo < PAD and hi >= PAD:
        wp.atomic_add(f.support, e, lo, load)


@wp.func
def area(f: Film, e: int, k: int):
    a = f.area[k]
    if k < PAD:
        scale = f.thermal[e, k][2]
        a *= scale * scale
    return a


@wp.kernel
def transfer(
    f: Film,
    dt: D,
    count: wp.array(dtype=int),
    world: wp.array(dtype=int),
    force: wp.array(dtype=wp.spatial_vector),
):
    i = wp.tid()
    if i >= count[0] or f.links[i][0] < 0:
        return
    e = world[i]
    a, b = f.links[i][0], f.links[i][1]
    # Fractional equilibration of two wet areas. Normalizing by the
    # larger total bounds outgoing mass even at a manifold of contacts.
    rate, preload = 6.0, 0.035
    if a >= PAD:
        rate, preload = 20.0, 0.45
    weight = force[i][0] / (preload + wp.max(f.normal[e, a], f.normal[e, b]))
    u, v = area(f, e, a), area(f, e, b)
    moved = dt * D(rate * weight) * (v * f.water[e, a] - u * f.water[e, b]) / (u + v)
    wp.atomic_add(f.delta, e, a, -moved)
    wp.atomic_add(f.delta, e, b, moved)


@wp.func
def flux(f: Film, e: int, i: int, j: int, step: D, slope: D, up: D, dt: D):
    # Same viscous depth-gradient flux as SurfaceFilm, in the moving
    # base frame. The additional velocity is downhill gravity drainage.
    m = D(1000.0) * f.area[i]
    a, b = f.water[e, i] / m, f.water[e, j] / m
    if a + b <= D(0.0):
        return
    mobility = D(9810.0) / (D(3.0) * D(WATER_VISCOSITY))
    donor = wp.where(slope >= D(0.0), a, b)
    u = mobility * slope * donor * donor
    h = face_flux(a, b, u, mobility * up, step, dt)
    # Four neighbours reserve at most 80% in total. Contact exchange
    # can take at most 20*dt of a patch over the same tick.
    change = m * wp.clamp(h, -b * D(0.2), a * D(0.2))
    wp.atomic_add(f.delta, e, i, -change)
    wp.atomic_add(f.delta, e, j, change)


@wp.kernel
def drain(
    f: Film, ids: wp.array(dtype=wp.vec2i), axes: wp.array2d(dtype=wp.mat33), dt: D
):
    e, offset = wp.tid()
    i = offset + BIN
    tool, start, width, end, dx, dy = 0, BIN, 15, CUP, D(0.020), D(0.020)
    if i >= PAN:
        tool, start, width, end, dx, dy = 2, PAN, 7, CELLS, D(0.019), D(0.026)
    elif i >= CUP:
        tool, start, width, end, dx, dy = 1, CUP, 5, PAN, D(0.016848), D(0.016848)
    r = axes[e, ids[PAD + tool][0]]
    up = D(wp.max(0.0, r[2, 2]))
    if (i - start) % width + 1 < width:
        flux(f, e, i, i + 1, dx, -D(r[2, 0]), up, dt)
    if i + width < end:
        flux(f, e, i, i + width, dy, -D(r[2, 1]), up, dt)


@wp.kernel
def initialize(f: Film, h: D, seed: D, dry: float):
    e, i = wp.tid()
    water = wp.where(i == GRIP + 2, seed, D(0.0))
    f.water[e, i] = water
    f.depth[e, i] = float(D(1000.0) * water / f.area[i])
    if i < PAD:
        f.thermal[e, i] = wp.vec4d(h, D(0.0), D(1.0), D(0.0))
    if i < GRIP:
        f.mu[e, i] = wp.where(i < PAD, dry, 1.45)


@wp.kernel
def balance(
    f: Film,
    phase: Phase,
    ambient: D,
    dry: float,
    lubricate: int,
    invalid: wp.array(dtype=int),
):
    e, k = wp.tid()
    water = f.water[e, k] + f.delta[e, k]
    if k < PAD:
        old = f.thermal[e, k]
        # Constant-temperature room and warm tools. Contact replaces
        # part of one air face, with a saturating force-area relation.
        load = D(f.support[e, k])
        touch = load / (load + D(0.035))
        a = area(f, e, k)
        g = wp.vec2d(
            D(11.0) * a * (D(1.0) - touch / D(6.0)), D(45.0) * a * touch / D(6.0)
        )
        h, q = exchange(phase, old[0], D(0.0), g, wp.vec2d(ambient, ambient))
        solid = fraction(phase, h)
        melted = phase.mass * (D(1.0) - solid)
        water += melted - old[1]
        f.thermal[e, k] = wp.vec4d(
            h, melted, wp.pow(solid, D(1.0) / D(3.0)), old[3] + q[0] + q[1]
        )
        if not wp.isfinite(h) or solid <= D(0.0):
            wp.atomic_max(invalid, e, 3)
    if water < D(-1.0e-14) or not wp.isfinite(water):
        wp.atomic_max(invalid, e, 3)
    f.water[e, k] = water
    # Water density 1000 kg/m^3. The geometric layer remains local.
    um = float(D(1000.0) * water / area(f, e, k))
    f.depth[e, k] = um
    if k < GRIP:
        if lubricate == 0:
            um = 0.0
        if k < PAD:
            f.mu[e, k] = dry * (0.43 + 0.57 / (1.0 + um / 3.0))
        else:
            f.mu[e, k] = 1.45 * (0.075 + 0.925 / (1.0 + um / 4.0))


@wp.struct
class Properties:
    geom_size: wp.array2d(dtype=wp.vec3)
    geom_pos: wp.array2d(dtype=wp.vec3)
    geom_friction: wp.array2d(dtype=wp.vec3)
    body_mass: wp.array2d(dtype=float)
    body_subtreemass: wp.array2d(dtype=float)
    body_ipos: wp.array2d(dtype=wp.vec3)
    body_inertia: wp.array2d(dtype=wp.vec3)
    body_invweight0: wp.array2d(dtype=wp.vec2)
    dof_invweight0: wp.array2d(dtype=float)


@wp.kernel
def geometry(f: Film, original: Properties, model: Properties):
    e, j = wp.tid()
    k = f.patch[j]
    if 0 <= k < GRIP:
        friction = original.geom_friction[0, j]
        friction[0] = f.mu[e, k]
        model.geom_friction[e, j] = friction
        if k < PAD:
            s = float(f.thermal[e, k][2])
            model.geom_size[e, j] = original.geom_size[0, j] * s
            model.geom_pos[e, j] = original.geom_pos[0, j] * s


@wp.kernel
def inertia(
    f: Film, original: Properties, model: Properties, ids: wp.array(dtype=wp.vec2i)
):
    e, i = wp.tid()
    b, adr = ids[i][0], ids[i][1]
    base = original.body_mass[0, b]
    scale = 1.0
    water = D(0.0)
    if i < PAD:
        scale = float(f.thermal[e, i][2])
        water = f.water[e, i] - f.thermal[e, i][1]
    else:
        first, last = BIN, CUP
        if i == PAD + 1:
            first, last = CUP, PAN
        elif i == PAD + 2:
            first, last = PAN, CELLS
        water = f.water[e, GRIP + i - PAD]
        for k in range(first, last):
            water += f.water[e, k]
    # Free bodies have no children. Approximate the small retained load
    # as distributed like the host, and shrink all cube offsets uniformly.
    mass = base + float(water)
    ratio = mass / base
    rot = ratio * scale * scale
    model.body_mass[e, b] = mass
    model.body_subtreemass[e, b] = mass
    model.body_ipos[e, b] = original.body_ipos[0, b] * scale
    model.body_inertia[e, b] = original.body_inertia[0, b] * rot
    inv = original.body_invweight0[0, b]
    model.body_invweight0[e, b] = wp.vec2(inv[0] / ratio, inv[1] / rot)
    for d in range(6):
        model.dof_invweight0[e, adr + d] = original.dof_invweight0[
            0, adr + d
        ] / wp.where(d < 3, ratio, rot)


class WetContact:
    """Each CUDA world owns its solid, film, tool and finger state."""

    def __init__(self, rigid, m, roles, friction, ice_c, room_c, handle_um, lubricate):
        self.rigid = rigid
        self.n = n = rigid.num_envs
        mat = PhaseMaterial(density=MASS / (2 * ICE) ** 3)
        self.phase = phase_spec(
            EnthalpySolid(np.ones((1, 1, 1)), 2 * ICE, ice_c, mat), rigid.dt
        )
        self.ambient, self.friction, self.lubricate = room_c, friction, int(lubricate)
        self.initial_h = ice_c * mat.solid_heat_capacity
        self.seed = handle_um * HANDLE_AREA / 1000
        self.base, self.model = Properties(), Properties()
        for key in FIELDS:
            prop = getattr(rigid.model, key)
            setattr(self.base, key, wp.clone(prop[:1]))
            setattr(self.model, key, prop)
        names = [f"ice{j}" for j in range(PAD)] + ["tray", "cup", "scoop"]
        ids = [m.body(x).id for x in names]
        self.ids = wp.array([[i, m.body_dofadr[i]] for i in ids], dtype=wp.vec2i)
        self.f = f = Film()
        patch = [surface(m.geom(i).name, roles[i]) for i in range(m.ngeom)]
        f.patch = wp.array(patch, dtype=int)
        areas = np.full(CELLS, AREA)
        areas[PAD:GRIP] = 0.00024
        areas[GRIP:BIN] = HANDLE_AREA
        areas[BIN:CUP] = 0.020**2
        areas[CUP:PAN] = 0.016848**2
        areas[PAN:] = 0.019 * 0.026
        f.area = wp.array(areas, dtype=D)
        f.water = wp.zeros((n, CELLS), dtype=D)
        f.delta = wp.zeros_like(f.water)
        f.normal = wp.zeros((n, CELLS), dtype=float)
        f.support = wp.zeros((n, PAD), dtype=float)
        f.links = wp.zeros(rigid.data.naconmax, dtype=wp.vec2i)
        f.thermal = wp.zeros((n, PAD), dtype=wp.vec4d)
        f.depth = wp.zeros_like(f.normal)
        f.mu = wp.zeros((n, GRIP), dtype=float)
        self.reset()

    def reset(self):
        wp.launch(
            initialize,
            (self.n, CELLS),
            inputs=[self.f, D(self.initial_h), D(self.seed), self.friction],
        )
        self.apply()

    def apply(self):
        args = [self.f, self.base, self.model]
        wp.launch(geometry, (self.n, len(self.f.patch)), inputs=args)
        wp.launch(inertia, (self.n, PAD + 3), inputs=[*args, self.ids])

    def advance(self, force):
        a, f = self.rigid, self.f
        d = a.data
        c = d.contact
        f.normal.zero_()
        f.support.zero_()
        f.delta.zero_()
        wp.launch(
            connect,
            d.naconmax,
            inputs=[
                f,
                d.nacon,
                c.worldid,
                c.geom,
                c.pos,
                force,
                a.model.geom_bodyid,
                d.xpos,
                d.xmat,
            ],
        )
        wp.launch(transfer, d.naconmax, inputs=[f, D(a.dt), d.nacon, c.worldid, force])
        wp.launch(drain, (self.n, CELLS - BIN), inputs=[f, self.ids, d.xmat, D(a.dt)])
        wp.launch(
            balance,
            (self.n, CELLS),
            inputs=[
                f,
                self.phase,
                D(self.ambient),
                self.friction,
                self.lubricate,
                a.invalid,
            ],
        )
        self.apply()
