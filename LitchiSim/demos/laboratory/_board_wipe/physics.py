"""The wipe's physics on Newton's SolverMuJoCo (MuJoCo Warp): the board's fixtures, the pieces in the tray,
an eraser whose felt is nx x ny small spheres (one contact each, each its own solref) and the PD gripper,
stepped at physics_hz with the medium's field updated every tick.

Fixtures are shapes on the world body. The felt and the eraser's backing meet the board through explicit
MuJoCo contact pairs whose parameters follow MuJoCo's own mixing of the two geoms (equal solmix: the mean of
solref and solimp, the larger condim, summed margin and gap), with the pair's friction: condim 1 for the
felt cells, whose friction mu f_n is applied per cell as a wrench before each tick (MuJoCo's soft elliptic
cone made the light eraser hop off the board). Authored solref values are written into the MuJoCo models
after Newton's stiffness conversion, as raw positive time constants (MuJoCo's refsafe floor, 2 dt, stays).

Each tick: the gripper's targets (host), then one CUDA graph per state parity of: clear forces, felt
friction, the solver step, the felt cells' normal forces from MuJoCo Warp's contacts and the field's tick.
The first tick runs eagerly (kernels load); the next ones are captured once and replayed.
"""

import math

import numpy as np
import warp as wp
from loguru import logger

from .gripper import Gripper

# Newton 1.9 SolverMuJoCo custom attributes (registered by SolverMuJoCo.register_custom_attributes).
MUJOCO = dict(gravcomp="mujoco:gravcomp", actuator_gravcomp="mujoco:jnt_actgravcomp",
              condim="mujoco:condim", solimp="mujoco:geom_solimp")
SOLIMP = (0.9, 0.95, 0.001, 0.5, 2.0)  # MuJoCo's default
TORSION, ROLL = 0.005, 0.0001  # every shape's torsional and rolling friction (Newton's defaults)


@wp.kernel(enable_backward=False)
def felt_probe(
    geom_to_shape: wp.array2d(dtype=wp.int32),
    shape_cell: wp.array(dtype=wp.int32),
    board_shape: int,
    nacon: wp.array(dtype=int),
    contact_geom: wp.array(dtype=wp.vec2i),
    contact_efc_address: wp.array2d(dtype=int),
    contact_adhesion: wp.array(dtype=float),
    contact_worldid: wp.array(dtype=int),
    efc_force: wp.array2d(dtype=float),
    force: wp.array(dtype=float),
):
    """Read the single normal row of each explicit condim-1 felt/board pair."""
    i = wp.tid()
    if i >= nacon[0]:
        return
    world = contact_worldid[i]
    geoms = contact_geom[i]
    s0 = geom_to_shape[world, geoms[0]]
    s1 = geom_to_shape[world, geoms[1]]
    cell = wp.int32(-1)
    if s0 == board_shape and s1 >= 0:
        cell = shape_cell[s1]
    if s1 == board_shape and s0 >= 0:
        cell = shape_cell[s0]
    if cell < 0:
        return
    row = contact_efc_address[i, 0]
    if row >= 0 and row < efc_force.shape[1]:
        normal = efc_force[world, row] - contact_adhesion[i]
        if normal > 0.0:
            wp.atomic_add(force, cell, normal)


@wp.kernel
def felt_friction(
    body_q: wp.array(dtype=wp.transform), body_qd: wp.array(dtype=wp.spatial_vector), body: int,
    com: wp.vec3, cells: wp.array(dtype=wp.vec2), force_prev: wp.array(dtype=float), mu: float,
    v_eps: float, normal: wp.vec3, body_f: wp.array(dtype=wp.spatial_vector),
):
    """Coulomb friction of each felt cell on the board, from its last measured normal force, against its
    sliding velocity (regularized below v_eps), as a wrench about the eraser's COM."""
    i = wp.tid()
    fn = force_prev[i]
    if fn <= 0.0:
        return
    X = body_q[body]
    c = cells[i]
    p = wp.transform_point(X, wp.vec3(c[0], c[1], 0.0))
    r = p - wp.transform_point(X, com)
    qd = body_qd[body]
    v = wp.vec3(qd[0], qd[1], qd[2]) + wp.cross(wp.vec3(qd[3], qd[4], qd[5]), r)
    vt = v - wp.dot(v, normal) * normal
    f = -mu * fn / wp.sqrt(wp.dot(vt, vt) + v_eps * v_eps) * vt
    wp.atomic_add(body_f, body, wp.spatial_vector(f, wp.cross(r, f)))


@wp.kernel
def end_tick(now: wp.array(dtype=wp.transform), i_now: int, before: wp.array(dtype=wp.transform),
             force: wp.array(dtype=float), force_prev: wp.array(dtype=float)):
    """Keep the pose for the next tick's slip and the forces for its friction; clear the sums."""
    i = wp.tid()
    force_prev[i] = force[i]
    force[i] = 0.0
    if i == 0:
        before[0] = now[i_now]


# ----------------------------------------------------------------------------- the scene's rigid parts
def _box(name, x, y, z):
    """An axis-aligned box from world ranges (lo, hi) per axis: (name, centre, half extents)."""
    lo, hi = np.array([min(x), min(y), min(z)]), np.array([max(x), max(y), max(z)])
    return name, (lo + hi) / 2, (hi - lo) / 2


def static_parts(L):
    """{fixture: [(shape, centre, half extents)]}: the wall, floor, podium, board, frame bars and tray."""
    s, B, F, T = L.SIDE, L.BOARD, L.FRAME, L.TRAY
    (x0, x1), (z0, z1), w, depth = B["x"], B["z"], F["width"], B["depth"]
    X = (x0 - w, x1 + w)  # the frame's outer edge
    bar = (-s * depth, s * F["proud"])
    room = L.ROOM
    parts = {
        "wall": [_box("body", room["x"], (-s * depth, -s * (depth + 0.10)), (0.0, room["height"]))],
        "floor": [_box("body", room["x"], (-s * depth, s * room["depth"]), (-0.05, 0.0))],
        "board": [_box("face", (x0, x1), (-s * depth, 0.0), (z0, z1))],
        "frame": [_box("top", X, bar, (z1, z1 + w)), _box("left", (x0 - w, x0), bar, (z0, z1)),
                  _box("right", (x1, x1 + w), bar, (z0, z1)), _box("bottom", X, bar, (z0 - w, z0))],
        "tray": [  # below the bottom bar: its back, floor, lip and end caps
            _box("back", X, bar, (T["floor"], z0 - w)),
            _box("floor", X, (-s * depth, s * T["depth"]), (T["floor"] - T["wall"], T["floor"])),
            _box("lip", X, (s * (T["depth"] - T["wall"]), s * T["depth"]), (T["floor"], T["floor"] + T["lip"])),
            _box("end_l", (X[0], X[0] + T["wall"]), (s * F["proud"], s * T["depth"]), (T["floor"], T["floor"] + T["lip"])),
            _box("end_r", (X[1] - T["wall"], X[1]), (s * F["proud"], s * T["depth"]), (T["floor"], T["floor"] + T["lip"])),
        ],
    }
    if L.PODIUM:
        P = L.PODIUM
        parts["podium"] = [_box("body", P["x"], (-s * depth, s * P["depth"]), (0.0, P["height"]))]
    return parts


def _inertia(shapes, mass):
    """(COM, 3x3 inertia about it) of primitives [(kind, centre, size)] of one uniform density (overlaps
    counted twice): box size = half extents, sphere = radius, capsule = (radius, cylinder half height) along z."""
    parts = []
    for kind, centre, size in shapes:
        if kind == "box":
            hx, hy, hz = size
            v = 8 * hx * hy * hz
            unit = np.diag([hy * hy + hz * hz, hx * hx + hz * hz, hx * hx + hy * hy]) / 3
        elif kind == "sphere":
            v = 4 / 3 * math.pi * size**3
            unit = np.eye(3) * 0.4 * size**2
        else:
            r, hh = size
            vc, vs = math.pi * r * r * 2 * hh, 4 / 3 * math.pi * r**3
            v = vc + vs
            h = 2 * hh
            ixx = vc * (3 * r * r + h * h) / 12 + vs * (0.4 * r * r + h * h / 4 + 3 * h * r / 8)
            unit = np.diag([ixx, ixx, vc * r * r / 2 + vs * 0.4 * r * r]) / v
        parts.append((v, np.asarray(centre, float), unit))
    volume = sum(v for v, _, _ in parts)
    density = mass / volume
    com = sum(v * c for v, c, _ in parts) / volume
    inertia = np.zeros((3, 3))
    for v, c, unit in parts:
        d = c - com
        inertia += density * v * (unit + np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return com, inertia


def eraser_shapes(L, seed=0):
    """[(shape, kind, centre, size, cell time constant or None)] of the eraser: the backing and the felt
    spheres, each cell its own compliance (an uneven felt)."""
    E, Fe = L.ERASER, L.FELT
    rng = np.random.default_rng(seed)
    backing = E["height"] - E["felt"]
    out = [("backing", "box", (0.0, 0.0, E["felt"] + backing / 2), (E["width"] / 2, E["length"] / 2, backing / 2), None)]
    for k, (x, y) in enumerate(L.felt_cells()):
        tc = Fe["solref"][0] * float(np.clip(1 + Fe["jitter"] * rng.standard_normal(), 0.75, 1.25))
        out.append((f"felt_{k // Fe['ny']}_{k % Fe['ny']}", "sphere", (x, y, Fe["radius"]), Fe["radius"], tc))
    return out


def piece_specs(L):
    """[(name, [(shape, kind, centre, size)], mass, position, quaternion)]: chalk sticks or capped markers."""
    P, T, F = L.PIECES, L.TRAY, L.FRAME
    along_x = (0.0, math.sqrt(0.5), 0.0, math.sqrt(0.5))  # a capsule's local z along world x
    out = []
    if L.MEDIUM == "chalk":
        r = P["radius"]
        y = L.SIDE * (F["proud"] + T["depth"] - T["wall"]) / 2
        for k, item in enumerate(P["items"]):
            cyl = item["length"] - 2 * r
            mass = P["density"] * (math.pi * r * r * cyl + 4 / 3 * math.pi * r**3)
            out.append((f"chalk_{k + 1}", [("stick", "capsule", (0.0, 0.0, 0.0), (r, cyl / 2))], mass,
                        (item["x"], y, T["floor"] + r), along_x))
        return out
    # A capped marker along its local z: barrel and cap (on the ``cap`` side, its clip on the local -x side) as
    # capsules, their ends rounded like a marker's (cylinders and a box clip cost MuJoCo Warp 4 ms a frame).
    from .layout import qmul

    length, (t, _, ln) = P["barrel"] + P["cap"], P["clip"]
    y = L.SIDE * (F["proud"] + T["depth"] - T["wall"]) / 2  # the middle of the tray's floor
    rng = np.random.default_rng(3)
    for item in P["items"]:
        side = item["cap"]
        zb, zc = -side * (length - P["barrel"]) / 2, side * (length - P["cap"]) / 2
        capsule = lambda shape, radius, total, xyz: (shape, "capsule", xyz, (radius, total / 2 - radius))  # noqa: E731
        shapes = [capsule("barrel", P["radius"], P["barrel"], (0, 0, zb)),
                  capsule("cap", P["cap_radius"], P["cap"], (0, 0, zc)),
                  capsule("clip", t / 2, ln, (-(P["cap_radius"] + t / 2), 0, side * (length / 2 - 0.004 - ln / 2)))]
        roll = float(rng.uniform(-0.6, 0.6))
        out.append((f"marker_{item['color']}", shapes, P["mass"],
                    (item["x"], y + float(rng.uniform(-0.006, 0.006)), T["floor"] + P["cap_radius"]),
                    tuple(qmul(along_x, (0.0, 0.0, math.sin(roll / 2), math.cos(roll / 2))))))
    return out


def _mix(a, b, weight_a=1.0, weight_b=1.0):
    """MuJoCo's mixing of two geoms' (solref, solimp, condim) with explicit solmix weights."""
    wa = weight_a / (weight_a + weight_b)
    wb = 1.0 - wa
    solref = tuple(wa * x + wb * y for x, y in zip(a[0], b[0], strict=True))
    solimp = tuple(wa * x + wb * y for x, y in zip(a[1], b[1], strict=True))
    return solref, solimp, max(a[2], b[2])


# ----------------------------------------------------------------------------- the simulation
class WipePhysics:
    """The model, solver and states; ``step(action)`` advances one control period of physics ticks."""

    def __init__(self, L, sim, hand, eraser_start, device="cuda:0"):
        import newton

        if not wp.get_device(device).is_cuda:
            raise ValueError("board-wipe requires a CUDA device for MuJoCo Warp and graph replay")
        self.L, self.device = L, device
        self.dt = 1.0 / L.CONTROL_HZ
        self.substep_dt = 1.0 / L.PHYSICS_HZ
        self.ticks_per_step = L.PHYSICS_HZ // L.CONTROL_HZ
        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        self.gripper = Gripper(**hand)
        self.gripper.build(builder, MUJOCO)  # first: its coordinate and DOF slots are both 0
        hard, felt = L.HARD["solref"], L.FELT
        board_contact = (tuple(felt["solref"]), tuple(felt["solimp"]), 1)
        self.solref = {}  # Newton shape -> raw positive solref, written after the solver is built

        def cfg(mu):
            return builder.ShapeConfig(density=0.0, mu=mu, restitution=0.0, margin=0.0, gap=L.HARD["gap"],
                                       ke=2500.0, kd=100.0, kf=1000.0, mu_torsional=TORSION, mu_rolling=ROLL)

        def shape(body, name, kind, centre, size, mu, contact):
            solref, solimp, condim = contact
            attrs = {MUJOCO["solimp"]: wp.types.vector(5, wp.float32)(*solimp)}
            if condim != 3:
                attrs[MUJOCO["condim"]] = condim
            xform = wp.transform(wp.vec3(*map(float, centre)), wp.quat_identity())
            if kind == "box":
                index = builder.add_shape_box(body, xform=xform, hx=size[0], hy=size[1], hz=size[2], cfg=cfg(mu),
                                              label=name, custom_attributes=attrs)
            elif kind == "sphere":
                index = builder.add_shape_sphere(body, xform=xform, radius=size, cfg=cfg(mu), label=name,
                                                 custom_attributes=attrs)
            else:
                index = builder.add_shape_capsule(body, xform=xform, radius=size[0], half_height=size[1], cfg=cfg(mu),
                                                  label=name, custom_attributes=attrs)
            self.solref[index] = solref
            return index

        default = (hard, SOLIMP, 3)
        fixture_mu = float(sim.get("fixture_friction", 0.4))
        for fixture, boxes in static_parts(L).items():
            for name, centre, half in boxes:
                # The board gets the felt's nominal compliance, so the mixing of a felt-board contact keeps the
                # felt's values, and condim 1 (a pair takes the larger).
                index = shape(-1, f"{fixture}/{name}", "box", centre, half, fixture_mu,
                              board_contact if fixture == "board" else default)
                if fixture == "board":
                    self.board_shape = index
        P = L.PIECES
        self.pieces, piece_shapes = {}, {}
        for name, shapes, mass, position, quat in piece_specs(L):
            com, inertia = _inertia([(k, c, s) for _, k, c, s in shapes], mass)
            body = builder.add_body(xform=wp.transform(wp.vec3(*position), wp.quat(*quat)), mass=mass, com=wp.vec3(*com),
                                    inertia=wp.mat33(inertia), lock_inertia=True, label=name)
            self.pieces[name] = body
            piece_shapes[name] = [shape(body, f"{name}/{s}", k, c, size, P["friction"], default) for s, k, c, size in shapes]
        E = L.ERASER
        spec = eraser_shapes(L)
        com, inertia = _inertia([(k, c, s) for _, k, c, s, _ in spec], E["mass"])
        position, quat = eraser_start
        self.eraser = builder.add_body(xform=wp.transform(wp.vec3(*position), wp.quat(*quat)), mass=E["mass"],
                                       com=wp.vec3(*com), inertia=wp.mat33(inertia), lock_inertia=True, label="eraser")
        self.felt_shapes, eraser_contacts = [], {}
        for name, kind, centre, size, tc in spec:
            contact = default if tc is None else ((tc, felt["solref"][1]), tuple(felt["solimp"]), 1)
            mu = E["friction"] if tc is None else felt["friction_board"]
            index = shape(self.eraser, f"eraser/{name}", kind, centre, size, mu, contact)
            eraser_contacts[index] = contact
            if tc is not None:
                self.felt_shapes.append(index)

        def pair(a, ca, b, cb, mu, *, weight_a=1.0, weight_b=1.0, gap=0.0):
            solref, solimp, condim = _mix(ca, cb, weight_a=weight_a, weight_b=weight_b)
            builder.add_custom_values(**{
                "mujoco:pair_world": builder.current_world, "mujoco:pair_geom1": a, "mujoco:pair_geom2": b,
                "mujoco:pair_condim": condim, "mujoco:pair_solref": wp.vec2(*solref),
                "mujoco:pair_solreffriction": wp.vec2(0.0, 0.0), "mujoco:pair_solimp": wp.types.vector(5, wp.float32)(*solimp),
                "mujoco:pair_margin": 0.0, "mujoco:pair_gap": float(gap),
                "mujoco:pair_friction": wp.types.vector(5, wp.float32)(mu, mu, TORSION, ROLL, ROLL)})

        # Felt on the board (condim 1: the felt friction is applied per cell); chalk on the slate rubs more.
        for index, contact in eraser_contacts.items():
            pair(index, contact, self.board_shape, board_contact, felt["friction_board"])
        if P.get("friction_board") is not None:
            for shapes in piece_shapes.values():
                for index in shapes:
                    pair(index, default, self.board_shape, board_contact, P["friction_board"])
        # Preserve the legacy 100:1 pad-dominant solmix for gripper contacts in Newton 1.9 (per-geom solmix ignored).
        pad_contact = ((self.gripper.contact_timeconst, 1.0), SOLIMP, 3)
        pad_gap = float(L.HARD["gap"])
        eraser_mu = max(self.gripper.friction, float(E["friction"]))
        piece_mu = max(self.gripper.friction, float(P["friction"]))
        for pad_shape in self.gripper.shape_ids:
            for index, contact in eraser_contacts.items():
                mu = max(self.gripper.friction, float(felt["friction_board"])) if index in self.felt_shapes else eraser_mu
                pair(pad_shape, pad_contact, index, contact, mu, weight_a=100.0, weight_b=1.0, gap=pad_gap)
            for shapes in piece_shapes.values():
                for index in shapes:
                    pair(pad_shape, pad_contact, index, default, piece_mu, weight_a=100.0, weight_b=1.0, gap=pad_gap)

        self.model = builder.finalize(device=device)
        self.solver = newton.solvers.SolverMuJoCo(
            self.model, iterations=int(sim["iterations"]), use_mujoco_cpu=False, nconmax=int(sim["nconmax"]),
            njmax=int(sim["njmax"]), integrator="implicitfast", cone=str(sim["cone"]), impratio=float(sim["impratio"]),
            update_data_interval=1, use_mujoco_contacts=True)
        self._native_solref()
        self.control = self.model.control()
        self.state0, self.state1 = self.model.state(), self.model.state()
        newton.eval_fk(self.model, self.state0.joint_q, self.state0.joint_qd, self.state0)
        self.gripper.bind(self.model)
        self.field = None
        self.graphs = {}
        self.ticks = 0

    def _native_solref(self):
        """Raw authored solref into both MuJoCo models (after Newton's ke/kd conversion), the timestep too."""
        native = self.solver.mj_model
        # MuJoCo sorts pairs by body. A stale upload in declaration order can
        # give felt cells the much stiffer chalk contacts and still pass a wipe.
        for name in ("pair_solref", "pair_solimp", "pair_friction"):
            actual = getattr(self.solver.mjw_model, name).numpy()[0]
            if not np.array_equal(actual, getattr(native, name).astype(actual.dtype)):
                raise ValueError(f"Board contact parameters disagree with compiled pair order: {name}")
        geom_map = self.solver.mjc_geom_to_newton_shape.numpy()[0]
        for index, solref in self.solref.items():
            geoms = np.flatnonzero(geom_map == index)
            if len(geoms) != 1:
                raise ValueError(f"MuJoCo geom mapping of shape {index} is missing or ambiguous")
            native.geom_solref[int(geoms[0])] = solref
        native.opt.timestep = self.substep_dt
        self.solver.mjw_model.geom_solref.assign(native.geom_solref[None].astype(np.float32))
        self.solver.mjw_model.opt.timestep.fill_(self.substep_dt)

    def attach(self, field, mu, v_eps):
        """Bind the medium's field: per tick, felt friction before the step and the field's tick after."""
        cells = np.full(max(self.model.shape_count, 1), -1, dtype=np.int32)
        cells[np.asarray(self.felt_shapes)] = np.arange(len(self.felt_shapes))
        self.shape_cell = wp.array(cells, dtype=wp.int32, device=self.device)
        self.cells = wp.array(np.asarray(self.L.felt_cells(), np.float32), dtype=wp.vec2, device=self.device)
        self.com = wp.vec3(*self.model.body_com.numpy()[self.eraser])
        self.normal = wp.vec3(*self.L.NORMAL)
        self.mu, self.v_eps = float(mu), float(v_eps)
        self.before = wp.zeros(1, dtype=wp.transform, device=self.device)
        self.field = field
        self.started = False
        self.graphs = {}

    # ------------------------------------------------------------------ stepping
    def _tick(self, s0, s1):
        f, solver = self.field, self.solver
        s0.clear_forces()
        wp.launch(felt_friction, dim=f.cells, device=self.device, inputs=[
            s0.body_q, s0.body_qd, self.eraser, self.com, self.cells, f.force_prev, self.mu, self.v_eps, self.normal,
            s0.body_f])
        solver.step(s0, s1, self.control, None, self.substep_dt)
        d = solver.mjw_data
        wp.launch(felt_probe, dim=d.naconmax, device=self.device, inputs=[
            solver.mjc_geom_to_newton_shape, self.shape_cell, self.board_shape, d.nacon,
            d.contact.geom, d.contact.efc_address, d.contact.adhesion, d.contact.worldid, d.efc.force],
            outputs=[f.force])
        f.wipe_tick(s1.body_q, self.eraser, self.before, 0)
        wp.launch(end_tick, dim=f.cells, device=self.device, inputs=[s1.body_q, self.eraser, self.before, f.force,
                                                                      f.force_prev])

    def tick(self, action):
        """One physics tick: the gripper's targets, then the tick (eager once, then a CUDA graph per parity)."""
        self.gripper.apply(self.control, action, self.substep_dt)
        s0, s1 = self.state0, self.state1
        if not self.started:  # the first tick has no slip, and runs eagerly (kernels load)
            wp.copy(self.before, s0.body_q, src_offset=self.eraser, count=1)
            self._tick(s0, s1)
            self.started = True
        else:
            key = self.ticks % 2
            if key not in self.graphs:
                step = self.solver._step
                try:
                    with wp.ScopedCapture(device=self.device) as capture:
                        self._tick(s0, s1)
                finally:
                    self.solver._step = step
                self.graphs[key] = capture.graph
            wp.capture_launch(self.graphs[key])
            self.solver._step += 1  # SolverMuJoCo's host counter: update_data_interval is 1
        self.state0, self.state1 = s1, s0
        self.ticks += 1

    def step(self, action):
        for _ in range(self.ticks_per_step):
            self.tick(action)

    # ------------------------------------------------------------------ state
    def body_q(self):
        """Host body poses (bodies, 7: xyz + xyzw); raises on a non-finite state."""
        q = self.state0.body_q.numpy()
        if not np.isfinite(q).all():
            raise FloatingPointError(f"board_wipe physics went non-finite at tick {self.ticks}")
        return q

    def close(self):
        self.graphs = {}
        logger.debug("board_wipe physics closed after {} ticks", self.ticks)
