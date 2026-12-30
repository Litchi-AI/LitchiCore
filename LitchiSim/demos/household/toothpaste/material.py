"""Free toothpaste. Only the velocity field inside the nozzle is prescribed."""

import numpy as np
import warp as wp
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from demos.food.dispense_soft_serve.machine import box, circle, ring_prism
from litchisim.engine.backend.newton_mpm import (
    MPMMaterialSpec,
    NewtonMPMSolver,
    ParticleVolumeSpec,
)

from .cohesion import Cohesion
from .flex import FlexibleTips
from .paste import DENSITY, EXIT, OFFSET, YIELD
from .scene import HOLE, TIP, M
from .tufts import YOUNG, envelope


@wp.kernel(enable_backward=False)
def shear_thinning(
    grad: wp.array(dtype=wp.mat33),
    yield_stress: wp.array(dtype=float),
    base: float,
):
    i = wp.tid()
    # Generalised shear rate, invariant under rigid rotation.
    d = 0.5 * (grad[i] + wp.transpose(grad[i]))
    g = wp.sqrt(2.0 * wp.ddot(d, d))
    # Cross law. A finite plateau resists slump at rest while high shear
    # in the neck reduces the plastic viscosity during dispensing.
    eta = base * (0.10 + 9.9 / (1.0 + 0.35 * g))
    # Evaluate the flow stress using the last resolved rate. Newton's
    # equivalent stress for simple shear carries a factor of sqrt(2).
    yield_stress[i] = wp.sqrt(2.0) * (YIELD + eta * g)


@wp.kernel(enable_backward=False)
def drive(
    tick: wp.array(dtype=int),
    x: wp.array2d(dtype=wp.transform),
    v: wp.array2d(dtype=wp.spatial_vector),
    x0: wp.array(dtype=wp.transform),
    v0: wp.array(dtype=wp.spatial_vector),
    x1: wp.array(dtype=wp.transform),
    v1: wp.array(dtype=wp.spatial_vector),
):
    j = wp.tid()
    i = tick[0]
    x0[j] = x[i, j]
    v0[j] = v[i, j]
    x1[j] = x[i, j]
    v1[j] = v[i, j]


@wp.kernel(enable_backward=False)
def increment(tick: wp.array(dtype=int)):
    tick[0] += 1


@wp.kernel(enable_backward=False)
def issue(
    step: wp.array(dtype=int),
    count: wp.array(dtype=int),
    samples: wp.array(dtype=wp.vec3),
    p: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    strain: wp.array(dtype=wp.mat33),
    jp: wp.array(dtype=float),
    stress: wp.array(dtype=wp.mat33),
    grad: wp.array(dtype=wp.mat33),
    transform: wp.array(dtype=wp.mat33),
    flags: wp.array(dtype=int),
    transfer: wp.array(dtype=int),
    material: wp.array(dtype=int),
    volume: wp.array(dtype=float),
    mvol: wp.array(dtype=float),
    poses: wp.array(dtype=wp.transform),
    speed: wp.array(dtype=wp.spatial_vector),
):
    j = step[0]
    i = count[j] + wp.tid()
    if i < count[j + 1]:
        point = wp.transform_point(poses[1], samples[i])
        p[i] = point
        v[i] = wp.spatial_top(speed[1]) + wp.cross(
            wp.spatial_bottom(speed[1]), point - wp.transform_get_translation(poses[1])
        )
        strain[i] = wp.identity(n=3, dtype=float)
        jp[i] = 1.0
        stress[i] = wp.mat33(0.0)
        grad[i] = wp.mat33(0.0)
        transform[i] = wp.identity(n=3, dtype=float)
        flags[i] = 1
        transfer[i] = 1
        material[i] = 1
        mvol[i] = volume[i]


@wp.kernel(enable_backward=False)
def inlet(
    uv: wp.array(dtype=wp.vec3),
    p: wp.array(dtype=wp.vec3),
    v: wp.array(dtype=wp.vec3),
    grad: wp.array(dtype=wp.mat33),
    poses: wp.array(dtype=wp.transform),
    speed: wp.array(dtype=wp.spatial_vector),
):
    j = wp.tid()
    i = p.shape[0] - uv.shape[0] + j
    off = wp.quat_rotate(wp.transform_get_rotation(poses[1]), uv[j])
    p[i] = wp.transform_get_translation(poses[1]) + off
    v[i] = wp.spatial_top(speed[1]) + wp.cross(wp.spatial_bottom(speed[1]), off)
    grad[i] = wp.mat33(0.0)


def trajectories(q, volume, depth, rate):
    n = len(q)
    x = np.arange(n)
    t = np.arange((n - 1) * (rate // 100) + 1) * 100 / rate
    pose = CubicSpline(x, q, axis=0)(t)
    nozzle = Rotation.from_quat(pose[:, 61:65], scalar_first=True)
    brush = Rotation.from_quat(pose[:, 69:73], scalar_first=True)
    head = pose[:, 66:69] + brush.apply(OFFSET)
    tip = pose[:, 58:61] + nozzle.apply([TIP * M, 0, 0])
    axis = nozzle.as_matrix()[:, :, 0]
    plane = tip - axis * depth
    poses = np.stack(
        [
            np.c_[p, r.as_quat()]
            for p, r in [(tip, nozzle), (plane, nozzle), (head, brush)]
        ],
        axis=1,
    )
    return poses, np.interp(t, x, volume) / EXIT


@wp.kernel(enable_backward=False)
def reaction(
    tick: wp.array(dtype=int),
    stride: int,
    body: int,
    impulses: wp.array(dtype=wp.vec3),
    points: wp.array(dtype=wp.vec3),
    ids: wp.array(dtype=int),
    bodies: wp.array(dtype=int),
    poses: wp.array2d(dtype=wp.transform),
    output: wp.array2d(dtype=float),
):
    j = wp.tid()
    if ids[j] >= 0 and ids[j] < bodies.shape[0] and bodies[ids[j]] == body:
        k = tick[0] - 1
        i = k // stride
        f = impulses[j] * 100.0
        lever = points[j] - wp.transform_get_translation(poses[k, body])
        tau = wp.cross(lever, f)
        for d in range(3):
            wp.atomic_add(output, i, d, f[d])
            wp.atomic_add(output, i, 3 + d, tau[d])


class Tools:
    def __init__(self, pose, rate, depth, friction, mu):
        self.poses = pose
        self.rate = rate
        self.depth = depth
        self.friction = friction
        self.mu = mu

    def add_to_builder(self, b, newton):
        def add(body, mesh, friction):
            m = newton.Mesh(
                np.asarray(mesh.vertices, "f"), np.asarray(mesh.faces, "i").ravel()
            )
            cfg = newton.ModelBuilder.ShapeConfig(
                mu=friction,
                margin=0.0,
                has_particle_collision=True,
                has_shape_collision=False,
            )
            b.add_shape_mesh(body, mesh=m, cfg=cfg)

        def body(name, i):
            p = self.poses[0, i].tolist()
            return b.add_body(
                xform=wp.transform(wp.vec3(*p[:3]), wp.quat(*p[3:])), label=name
            )

        self.neck = body("nozzle", 0)
        die = ring_prism(
            circle(0.00543, 64), circle(HOLE, 64), -self.depth - 0.003, 0.0
        )
        die.vertices = die.vertices[:, [2, 0, 1]]
        add(self.neck, die, self.mu)
        self.feed = body("inflow", 1)
        self.brush = body("tufts", 2)
        self.surface = envelope()
        import trimesh

        add(
            self.brush, trimesh.Trimesh(*self.surface[:2], process=False), self.friction
        )
        add(
            self.brush,
            box(-0.0155, 0.0155, -0.0065, 0.0065, -0.0165, -0.0115),
            self.friction,
        )

    def bind(self, model, state_0, state_1):
        self.model = model
        q = self.poses
        velocity = np.zeros((len(q), q.shape[1], 6))
        for j, com in enumerate(model.body_com.numpy()):
            r = Rotation.from_quat(q[:, j, 3:])
            center = q[:, j, :3] + r.apply(com)
            velocity[:-1, j, :3] = np.diff(center, axis=0) * self.rate
            velocity[:-1, j, 3:] = (r[1:] * r[:-1].inv()).as_rotvec() * self.rate
        velocity[:-1, 1, :3] += (
            Rotation.from_quat(q[:-1, 1, 3:]).apply([1, 0, 0])
            * np.diff(self.distance)[:, None]
            * self.rate
        )
        self.v = wp.array(velocity, dtype=wp.spatial_vector)
        self.p = wp.array(q, dtype=wp.transform)
        self.tick = wp.zeros(1, dtype=int)
        self.reaction = wp.zeros(
            (1 + (len(q) - 1) // (self.rate // 100), 6), dtype=float
        )

    def before_substep(self, state, dt):
        s = self.solver.state_1
        wp.launch(
            drive,
            3,
            inputs=[
                self.tick,
                self.p,
                self.v,
                state.body_q,
                state.body_qd,
                s.body_q,
                s.body_qd,
            ],
        )
        data = self.solver.solver._mpm_model
        a = state.mpm
        wp.launch(
            inlet,
            self.per,
            inputs=[
                self.uv,
                state.particle_q,
                state.particle_qd,
                a.particle_qd_grad,
                state.body_q,
                state.body_qd,
            ],
        )
        wp.launch(
            issue,
            self.per,
            inputs=[
                self.tick,
                self.count,
                self.samples,
                state.particle_q,
                state.particle_qd,
                a.particle_elastic_strain,
                a.particle_Jp,
                a.particle_stress,
                a.particle_qd_grad,
                a.particle_transform,
                self.model.particle_flags,
                data.particle_flags,
                data.material_particle_flags,
                data.particle_volume,
                data.material_particle_volume,
                state.body_q,
                state.body_qd,
            ],
        )
        wp.launch(
            shear_thinning,
            len(state.particle_q),
            inputs=[
                a.particle_qd_grad,
                data.material_parameters.yield_stress,
                self.viscosity,
            ],
        )
        if self.cohesion is not None:
            self.cohesion.apply(self, state, dt)
        wp.launch(increment, 1, inputs=[self.tick])


class Plug(NewtonMPMSolver):
    def __init__(self, pts, vol, tools, material, dx, its):
        self.nbc = tools.per
        self.initial = tools.initial
        self.pts = pts
        self.vol = vol
        spec = ParticleVolumeSpec(
            (0.0, 0.0, 0.0), HOLE, tools.depth / 2, density=DENSITY
        )
        super().__init__(
            spec,
            material,
            dt=1 / tools.rate,
            substeps=1,
            extensions=(tools,),
            voxel_size=dx,
            particles_per_cell=2.0,
            max_iterations=its,
            tolerance=1e-6,
            use_capture=False,
            grid_padding=0,
            ground_box_extents=(1.74, 1.48, 0.06),
            # A falling drop can travel more than a voxel diagonal in one step.
            projection_gap=max(dx * np.sqrt(3.0), 2.1 / tools.rate + dx * 0.2),
            max_active_cell_count=8192,
            solver_options={
                "grid_type": "sparse",
                "max_leaf_node_count": 512,
                "collider_velocity_mode": "forward",
                "collider_basis": "S2",
                "integration_scheme": "gimp",
            },
        )
        tools.solver = self
        self.flex = FlexibleTips(tools, self.solver._mpm_model, tools.young)

    def step(self):
        super().step()
        ext = self.extensions[0]
        impulse, x, ids = self.solver.collect_collider_impulses(self.state_0)
        wp.launch(
            reaction,
            len(ids),
            inputs=[
                ext.tick,
                ext.rate // 100,
                ext.brush,
                impulse,
                x,
                ids,
                self.solver.collider_body_index,
                ext.p,
                ext.reaction,
            ],
        )

        self.flex.step(self.state_0.body_q, impulse, x, ids)

    def emit_volume(self, builder, spec, **kwargs):
        n = len(self.pts)
        builder.add_particles(
            pos=self.pts.tolist(),
            vel=np.zeros_like(self.pts).tolist(),
            mass=[self.vol * spec.density] * (n - self.nbc) + [0.0] * self.nbc,
            radius=[0.5 * self.vol ** (1 / 3)] * n,
            flags=[1] * self.initial
            + [0] * (n - self.initial - self.nbc)
            + [1] * self.nbc,
        )
        return n


def build_plug(poses, distance, *, depth, h, per, layers, strokes, rate, dx, its,
               strength, elastic, viscosity, friction, mu, gamma, young):
    """Build the same particle domain for offline and online tool motion."""
    tools = Tools(poses, rate, depth, friction, mu)
    tools.young = young
    tools.viscosity = viscosity
    tools.distance = distance
    tools.per = per
    count = (layers + np.floor(distance / h + 1e-7).astype(int)) * per
    tools.initial = int(count[0])
    tools.count = wp.array(count, dtype=int)
    rng = np.random.default_rng(37)
    points = []
    for j in range(layers + strokes):
        d = (max(0, layers - j - 1) + 0.5) * h
        k = np.arange(per)
        radii = (HOLE - 0.32 * h) * np.sqrt((k + 0.5) / per)
        phi = 2.39996323 * k + j * 2.31
        x = d + 0.12 * h * rng.uniform(-1, 1, per)
        points.append(np.c_[x, radii * np.cos(phi), radii * np.sin(phi)])
    local = np.concatenate(points)
    tools.samples = wp.array(local, dtype=wp.vec3)
    # Newton samples the incoming velocity one half spacing upstream of
    # the fluid domain. These zero-mass quadrature points stay inside the
    # tube and are excluded from all material states, measures and meshes.
    uv = local[:per].copy()
    uv[:, 0] = -0.42 * h
    tools.uv = wp.array(uv, dtype=wp.vec3)
    local = np.vstack([local, uv])
    start = poses[0, 1]
    pts = Rotation.from_quat(start[3:]).apply(local) + start[:3]
    dvol = EXIT * h / per
    tools.cohesion = Cohesion(dvol, gamma, 1.6 * dx) if gamma else None
    mat = MPMMaterialSpec(
        young_modulus=elastic,
        poisson_ratio=0.435,
        yield_stress=YIELD * 2**0.5,
        yield_pressure=60000.0,
        tensile_yield_ratio=strength / 60000.0,
        viscosity=0.0,  # The rate-dependent yield stress already includes viscous shear.
        friction=0.0,
    )
    m = Plug(pts, dvol, tools, mat, dx, its)
    if np.any(m.solver._mpm_model.collider.material_adhesion.numpy()):
        raise RuntimeError("This experiment requires zero adhesion on every collider")
    return m, tools, count, dvol


def solve(
    q,
    volume,
    rate=800,
    dx=0.0009,
    its=56,
    strength=60.0,
    elastic=15000.0,
    viscosity=17.5,
    friction=0.6,
    mu=0.15,
    depth=0.003,
    gamma=0.055,
    young=YOUNG,
):
    """Advance the physical particles on the same step as the moving tools."""
    wp.config.use_precompiled_headers = False
    wp.config.log_level = wp.LOG_WARNING
    wp.set_device("cuda:0")
    if rate % 200 or rate < 400:
        raise ValueError("Choose a multiple of 200 Hz from 400 Hz for paired MPM steps")
    # The continuous hydraulic volume fixes the thickness of each slice.
    # Only whole slices enter the last 3 mm of the bore. Newly admitted
    # particles have positive mass and are never prescribed again.
    h = dx / 2
    per = round(EXIT / h**2)
    strokes = max(1, round(volume[-1] / (h * EXIT)))
    if volume[-1] > 0 and strokes > 1:
        h = volume[-1] / (strokes * EXIT)
    layers = max(4, round(depth / h))
    depth = h * layers
    poses, distance = trajectories(q, volume, depth, rate)
    m, tools, count, dvol = build_plug(
        poses, distance, depth=depth, h=h, per=per, layers=layers, strokes=strokes,
        rate=rate, dx=dx, its=its, strength=strength, elastic=elastic, viscosity=viscosity,
        friction=friction, mu=mu, gamma=gamma, young=young)
    stride = rate // 100
    positions = [m.particles_np().copy()]
    for i in range(1, len(q)):
        # Capture an even number of ping-pong steps after the native warmup.
        if i == 3:
            with wp.ScopedCapture() as capture:
                for _ in range(stride):
                    m.step()
            graph = capture.graph
        if i < 3:
            for _ in range(stride):
                m.step()
        else:
            wp.capture_launch(graph)
        # Public observation boundary at 100 Hz.
        p = m.state_0.particle_q.numpy().copy()
        if not np.isfinite(p[: count[i * stride]]).all():
            raise ArithmeticError(f"non-finite paste coordinates at sample {i}")
        positions.append(p)
    m.solver.check_sparse_grid_rebuild_status()
    flags = m.model.particle_flags.numpy()[:-per]
    if np.sum(flags != 0) != count[-1] or not np.all(
        m.model.particle_mass.numpy()[:-per] > 0.0
    ):
        raise RuntimeError(
            "Unexpected mass or activation mask in the discharged material"
        )
    if int(tools.tick.numpy()[0]) != len(poses) - 1:
        raise RuntimeError("MPM time mismatch")
    return {
        "particles": np.array(positions)[:, :-per],
        "particle_volume": dvol,
        "count": count[::stride],
        "wrench": tools.reaction.numpy().copy(),
        **m.flex.record(),
        "gamma": gamma,
        "rate": rate,
        "dx": dx,
    }
