"""GPU-resident staggered coupling of the stirred glass, liquid and temperature."""

from __future__ import annotations

import math

import newton
import numpy as np
import warp as wp
from newton.solvers import SolverImplicitMPM

from demos.food.newton_mpm_pour.scene import _temperature_to_rgb
from demos.food.newton_mpm_pour.stirrer import motion as paddle_motion
from litchisim.engine.backend.custom.particle_thermal import ParticleThermalSolver
from litchisim.engine.backend.mpm import NewtonParallelMPM
from litchisim.engine.frontend import HeadlessFrontend
from litchisim.engine.runner import DemoSetup

from .coupled_hand import CoupledHand, RATE


@wp.kernel(enable_backward=False)
def _boundary(
    ticks: wp.array(dtype=int), poses: wp.array2d(dtype=wp.transform),
    paddle: wp.array(dtype=wp.transform), clock: wp.array(dtype=int),
    count: int, bodies: int, source: int, stirrer: int, q: wp.array(dtype=wp.transform),
    increments: wp.array(dtype=float), phase: wp.array(dtype=float), residual: wp.array2d(dtype=float),
):
    e = wp.tid()
    # Each substep samples the completed 960 Hz interval at the MPM endpoint.
    k = clock[e]
    steps = poses.shape[1] - 1
    num = (k % count + 1) * steps
    i = ticks[e] - steps + num // count
    a = poses[e, i % (steps + 1)]
    b = poses[e, (i + 1) % (steps + 1)]
    u = float(num % count) / float(count)
    qa, qb = wp.transform_get_rotation(a), wp.transform_get_rotation(b)
    if wp.dot(qa, qb) < 0.0:
        qb = -qb
    pos = wp.lerp(wp.transform_get_translation(a), wp.transform_get_translation(b), u)
    quat = wp.normalize(qa * (1.0 - u) + qb * u)
    q[e * bodies + source] = wp.transform(pos, quat)
    index = wp.min(k, paddle.shape[0] - 1)
    base = paddle[index]
    # Integrate a speed change, never teleport to a new angular position.
    if k < increments.shape[0]:
        phase[e] += residual[e, 1] * increments[index]
    if phase[e] != 0.0:
        turn = wp.quat_from_axis_angle(wp.vec3(0., 0., 1.), phase[e])
        base = wp.transform(wp.transform_get_translation(base), turn * wp.transform_get_rotation(base))
    q[e * bodies + stirrer] = base
    clock[e] = k + 1


@wp.kernel(enable_backward=False)
def _impulses(
    impulse: wp.array(dtype=wp.vec3), point: wp.array(dtype=wp.vec3),
    ids: wp.array(dtype=int), collider_body: wp.array(dtype=int),
    bodies: int, source: int, com: wp.array2d(dtype=wp.vec3), glass: int,
    linear: wp.array(dtype=wp.vec3d), moment: wp.array(dtype=wp.vec3d),
):
    i = wp.tid()
    cid = ids[i]
    if cid < 0 or cid >= collider_body.shape[0]:
        return
    b = collider_body[cid]
    if b < 0 or b % bodies != source:
        return
    e = b // bodies
    j = wp.vec3d(impulse[i])
    # About the actual glass COM at the upcoming load application. This is
    # sum(r x J) - centre x sum(J), without subtracting large world moments.
    r = wp.vec3d(point[i]) - wp.vec3d(com[e, glass])
    wp.atomic_add(linear, e, j)
    wp.atomic_add(moment, e, wp.cross(r, j))


@wp.kernel(enable_backward=False)
def _reaction(
    linear: wp.array(dtype=wp.vec3d), moment: wp.array(dtype=wp.vec3d),
    interval: wp.float64, glass: int, applied: wp.array2d(dtype=wp.spatial_vector),
    measured: wp.array(dtype=wp.spatial_vector), peak: wp.array(dtype=wp.vec2),
):
    e = wp.tid()
    f = wp.vec3(linear[e] / interval)
    tau = wp.vec3(moment[e] / interval)
    load = wp.spatial_vector(f, tau)
    measured[e] = load
    applied[e, glass] = load
    peak[e] = wp.vec2(wp.max(peak[e][0], wp.length(f)), wp.max(peak[e][1], wp.length(tau)))


class StirredPour:
    """Replicate the native glass template, including its exact initial fill."""

    def __init__(self, cfg):
        self.cfg = cfg
        sim = cfg["sim"]
        params = cfg["coupling"]
        self.device = wp.get_device()
        self.num_envs = n = sim.get("num_envs", 1)
        self.intervals = count = params["intervals_per_frame"]
        self.dt, self.duration = float(sim["dt"]), float(sim["duration"])
        self.substeps = sim["substeps"]
        if any(type(x) is not int or x < 1 for x in (n, count, self.substeps)):
            raise ValueError("positive environment, interval and substep counts required")
        if self.substeps % count or not math.isclose(RATE * self.dt % count, 0.):
            raise ValueError("each coupling interval must contain whole rigid and liquid steps")
        self.interval, self.sub_dt = self.dt / count, self.dt / self.substeps
        self.mpm_steps = self.substeps // count
        self.rigid_steps = round(self.interval * RATE)
        self.hand_motion = CoupledHand(cfg, self.rigid_steps)

    def sample(self, t):
        # Initial template pose only. The common builder adds motion.offset_zup.
        if t != 0.:
            raise ValueError("coupled cups are sampled online")
        return [0., 0., 0.], [0., 0., 0., 1.]

    def assemble(self, template, source_count, dest_count, source, destination, stirrer, visuals):
        self.visuals = visuals
        self.source_particle_count, self.destination_particle_count = source_count, dest_count
        self.width = source_count + dest_count
        self.source_cup_body, self.destination_cup_body = source, destination
        self.stirrer_body = stirrer
        self.bodies = template.body_count
        n = self.num_envs
        cfg, opt = self.cfg, self.cfg["coupling"]
        fluid = cfg["fluid"]
        heat = cfg["sensors"]["thermal"]
        self.thermal_steps = heat.get("integration_substeps", 1)
        if not source_count or not dest_count or destination != -1 or stirrer < 0:
            raise ValueError("coupled pour requires a prefilled source, fixed receiver and paddle")
        if fluid.get("collider_velocity_mode", "auto") not in ("auto", "backward"):
            raise ValueError("measured boundary motion requires backward pose differencing")
        builder = newton.ModelBuilder()
        builder.replicate(template, n, spacing=(0., 0., 0.))
        self.model = model = builder.finalize(device=self.device)
        model.set_gravity(wp.vec3(0., 0., -9.81))
        if model.particle_count != self.width * n or model.body_count != self.bodies * n:
            raise ValueError("the template must have equal world-local body and particle strides")
        for name in ("young_modulus", "poisson_ratio", "viscosity", "tensile_yield_ratio", "yield_stress"):
            getattr(model.mpm, name).fill_(float(fluid[name]))
        model.mpm.friction.fill_(fluid["mpm_friction"])
        model.mpm.hardening_rate.fill_(fluid.get("hardening_rate", 1.))
        model.mpm.softening_rate.fill_(fluid.get("softening_rate", 1.))
        self._state = model.state()
        self._home = model.state()
        self._home.assign(self._state)
        mpm = SolverImplicitMPM.Config()
        for key in ("voxel_size", "grid_type", "transfer_scheme", "integration_scheme",
                    "velocity_basis", "strain_basis", "critical_fraction", "max_iterations",
                    "tolerance", "warmstart_mode", "collider_basis"):
            if key in fluid:
                setattr(mpm, key, fluid[key])
        # This homogeneous water model already uses Newton's incompressible
        # branch. Skip its optional elasticity storage and eager CPU flag read
        # when every particle starts beyond the native compliance threshold.
        from newton._src.solvers.implicit_mpm.implicit_mpm_solver_kernels import INFINITY
        mpm.enable_compliance = float(fluid["young_modulus"]) < float(INFINITY)
        mpm.collider_velocity_mode = "backward"
        mpm.grid_padding = 0
        mpm.max_active_cell_count = n * opt["active_cells_per_world"]
        mpm.max_leaf_node_count = n * 1024
        mpm.max_lower_node_count = n * 128
        mpm.max_upper_node_count = n * 24
        self.parallel = NewtonParallelMPM(
            model, mpm, state=self._state, dt=self.interval, substeps=self.mpm_steps,
            use_cuda_graph=opt["cuda_graph"], before_frame=self._clear,
            before_substep=self._pre, after_substep=self._post, after_frame=self._apply,
        )
        self.solver = self.parallel.native_solver
        self.solver.setup_collider(body_mass=wp.zeros_like(model.body_mass), body_q=self._state.body_q)
        self.linear = wp.zeros(n, dtype=wp.vec3d)
        self.moment = wp.zeros(n, dtype=wp.vec3d)
        self.reaction = wp.zeros(n, dtype=wp.spatial_vector)
        self.peak = wp.zeros(n, dtype=wp.vec2)
        self.clock = wp.zeros(n, dtype=int)
        center = np.array(cfg["cups"]["dest"]["pos_zup"])
        poses = [paddle_motion((k + 1) * self.sub_dt, center, **cfg["stirrer"])
                 for k in range(math.ceil(self.duration / self.dt) * self.substeps)]
        self.paddle = wp.array(np.asarray(poses, np.float32), dtype=wp.transform)
        q = np.asarray(poses)[:, 5:7]
        yaw = np.unwrap(2. * np.arctan2(q[:, 0], q[:, 1]))
        self.increments = wp.array(np.diff(yaw, prepend=0.), dtype=float)
        self.phase = wp.zeros(n, dtype=float)
        initial = np.empty(self.width, np.float32)
        initial[:source_count] = heat["source_temperature_c"]
        initial[source_count:] = heat["destination_temperature_c"]
        self.initial = initial
        self.thermal_sensor = ParticleThermalSolver(
            model.particle_count, device=self.device, initial_temperature=np.tile(initial, n),
            smoothing_length=heat["smoothing_length"], diffusivity=heat["diffusivity_m2_s"],
            ambient_temperature=heat["ambient_temperature_c"], cooling_rate=heat["cooling_rate_per_s"],
            max_neighbors=heat["max_neighbors"], stream_worlds=n,
        )
        self._home_temperature = wp.clone(self.thermal_sensor.temperature)
        return DemoSetup(
            dt=self.dt, duration=self.duration, every=cfg["render"]["every"],
            step=self.step, register=self.register, snapshot=self.snapshot,
            verify=self.verify, runtime_backend=self,
        )

    def state(self):
        return self._state

    def _clear(self):
        self.linear.zero_()
        self.moment.zero_()

    def _pre(self):
        h = self.hand_motion
        wp.launch(_boundary, self.num_envs, inputs=[
            h.tick, h.poses, self.paddle, self.clock, self.mpm_steps, self.bodies,
            self.source_cup_body, self.stirrer_body, self._state.body_q,
            self.increments, self.phase, h.residual,
        ], device=self.device)

    def _post(self):
        h = self.hand_motion
        impulses, positions, ids = self.solver.collect_collider_impulses(self._state)
        wp.launch(_impulses, len(impulses), inputs=[
            impulses, positions, ids, self.solver.collider_body_index, self.bodies,
            self.source_cup_body, h.rigid.data.xipos, h.b, self.linear, self.moment,
        ], device=self.device)
        if self.cfg["fluid"].get("project_outside", True):
            self.solver.project_outside(self._state, self._state, self.sub_dt)
        self.thermal_sensor.step(self._state.particle_q, self.sub_dt, substeps=self.thermal_steps)

    def _apply(self):
        h = self.hand_motion
        wp.launch(_reaction, self.num_envs, inputs=[
            self.linear, self.moment, self.interval, h.b, h.rigid.data.xfrc_applied,
            self.reaction, self.peak,
        ], device=self.device)

    def step(self, t, inputs):
        h = self.hand_motion
        if inputs and "action" in inputs:
            h.set_action(inputs["action"], inputs.get("action_mask"))
        for _ in range(self.intervals):
            for _ in range(self.rigid_steps):
                h.step()
            self.parallel.step()

    def reset(self):
        with wp.ScopedDevice(self.device):
            self.hand_motion.reset()
            # Newton inserts transient collider fields into the stepped
            # state. Restore persistent arrays and reset native MPM history.
            for name in ("body_q", "body_qd", "body_f", "joint_q", "joint_qd",
                         "particle_q", "particle_qd", "particle_f"):
                wp.copy(getattr(self._state, name), getattr(self._home, name))
            self.parallel.reset_history()
            self.clock.zero_()
            self.phase.zero_()
            self.reaction.zero_()
            self.peak.zero_()
            self._clear()
            self.thermal_sensor.errors.zero_()
            wp.copy(self.thermal_sensor.temperature, self._home_temperature)

    def numerical_diagnostics(self):
        return dict(
            rigid_hz=RATE, mpm_dt_s=self.sub_dt, coupling_interval_s=self.interval,
            dry_mass_kg=float(self.hand_motion.world.model.body_mass[self.hand_motion.b]),
            peak_force_n=float(self.peak.numpy()[:, 0].max()),
            peak_torque_nm=float(self.peak.numpy()[:, 1].max()),
        )

    def verify(self):
        self.parallel.validate()
        self.thermal_sensor.validate()
        self.hand_motion.validate()
        state = self._state
        for array in (state.particle_q, state.particle_qd, self.peak, self.reaction):
            if not np.isfinite(array.numpy()).all():
                raise RuntimeError("non-finite stirred pour state")
        if self.cfg["sensors"]["thermal"]["cooling_rate_per_s"] == 0.:
            temp = self.thermal_sensor.temperature.numpy().reshape(self.num_envs, self.width)
            np.testing.assert_allclose(
                temp.mean(axis=1, dtype=np.float64),
                self.initial.mean(dtype=np.float64), rtol=1.e-4,
            )

    def register(self, fe):
        if isinstance(fe, HeadlessFrontend):
            return
        self.hand_motion.register(fe)
        vertices, faces, normals, dst, stirrer, table, table_faces = self.visuals
        color = tuple(self.cfg["cups"]["visual"]["color"])
        fe.add_mesh("source_cup", vertices, faces, color=color, normals=normals, solid=True)
        fe.add_mesh("dest_cup", dst, faces, color=color, normals=normals, solid=True)
        fe.add_mesh("stirrer", stirrer.vertices, stirrer.faces, color=(.38, .40, .43, 1.), solid=True)
        if table is not None:
            fe.add_mesh("work_table", table, table_faces,
                        color=tuple(self.cfg["scene"]["table"]["color"]), solid=True)
        p = self.cfg["particles"]
        fe.add_particles("liquid", count=self.width, radius=p["display_radius"], color=tuple(p["color"]))
        for name in ("mean_temperature_c", "min_temperature_c", "max_temperature_c",
                     "std_temperature_c", "mixing_index"):
            fe.add_scalar("sensors/thermal/" + name)

    def snapshot(self, fe, t):
        if isinstance(fe, HeadlessFrontend):
            return
        self.hand_motion.snapshot(fe, t)
        pose = self._state.body_q[:self.bodies].numpy()
        for key, b in (("source_cup", self.source_cup_body), ("stirrer", self.stirrer_body)):
            fe.update_pose(key, pose[b, :3], pose[b, 3:])
        temp = self.thermal_sensor.temperature[:self.width].numpy()
        heat = self.cfg["sensors"]["thermal"]
        fe.update_particles("liquid", self._state.particle_q[:self.width].numpy(),
                            colors=_temperature_to_rgb(temp, heat["color_min_c"], heat["color_max_c"]))
        spread = float(temp.std())
        for name, value in (
            ("mean_temperature_c", temp.mean()), ("min_temperature_c", temp.min()),
            ("max_temperature_c", temp.max()), ("std_temperature_c", spread),
            ("mixing_index", 1. - spread / max(float(self.initial.std()), 1.e-8)),
        ):
            fe.update_scalar("sensors/thermal/" + name, float(value))
