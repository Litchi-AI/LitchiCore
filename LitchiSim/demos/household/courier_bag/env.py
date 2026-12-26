"""Articulated dual FR3/Sharpa courier bag with two-way hand/film contact."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import mujoco as mj
import newton
import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot.dynamic_dual_sharpa import Adapter, build_robot, vec
from .metrics import judge
from .peel_kinematics import PeelKinematics, opposed_reference, patch_masks, patch_scene
from . import bag
from .tools.physics_anim import shot_config
from .tools.previz import bag_frame
from .tools.previz_robot import _compiled_mesh


_FLOOR = (-2.5, 2.5, -2.5, 2.5, -0.76, 0.06)


@wp.kernel
def _sum_wrench(
    count: wp.array(dtype=int),
    shapes: wp.array(dtype=int),
    bodies: wp.array(dtype=int),
    records: wp.array(dtype=wp.spatial_vector),
    pose: wp.array(dtype=wp.transform),
    com: wp.array(dtype=wp.vec3),
    weight: float,
    output: wp.array(dtype=wp.spatial_vector),
    indices: wp.array(dtype=wp.vec3i),
    is_strip: wp.array(dtype=int),
    strip_load: wp.array(dtype=wp.vec3),
):
    i = wp.tid()
    if i < count[0] and shapes[i] >= 0:
        b = bodies[shapes[i]]
        if b >= 0:
            force = wp.spatial_top(records[i])
            # Every contact feature belongs to one panel, strip, or shirt element.
            vertex = indices[i][0]
            if vertex >= 0 and is_strip[vertex] != 0:
                wp.atomic_add(strip_load, b, weight * force)
            origin = wp.transform_point(pose[b], com[b])
            moment = wp.spatial_bottom(records[i]) + wp.cross(origin, force)
            wp.atomic_add(output, b, wp.spatial_vector(force, moment) * weight)


WORKPIECE_PIVOT_XY = np.array([0.30, -0.10], dtype=float)

# Explicit opt-in bag material profiles; "nominal" leaves the baseline 90 um PE config untouched.
BAG_PROFILES = {
    "nominal": {},
    # Thin 65 um LDPE courier mailer with micro-perforated easy-tear seam and viscoelastic damping.
    "easy_tear": {
        "film": {
            "film_thickness_m": 6.5e-5,
            "areal_density_kg_m2": 0.060,
            "film_young_pa": 1.7e8,
            "spring_ke_n_m": 11000.0,
            "spring_kd_n_s_m": 0.04,
            "bending_damping_s": 0.008,
            "triangle_kd": 3.0e-4,
            "air_drag_kg_m3": 1.1,
            "air_drag_linear_n_s_m3": 0.12,
        },
        "tie": {
            "tie_ke_n_m": 2000.0,
            "tie_peak_n": 2.2,
            "tie_energy_j": 0.0055,
        },
    },
}


def transform_workpiece_points(points, dx, dy, yaw_rad, *, pivot=WORKPIECE_PIVOT_XY, rotate_only=False):
    """Apply a horizontal SE(2) rigid transform (dx, dy, yaw_rad) about ``pivot``."""
    arr = np.asarray(points, dtype=float)
    out = arr.copy()
    c, s = float(np.cos(yaw_rad)), float(np.sin(yaw_rad))
    rot = np.array([[c, -s], [s, c]], dtype=float)
    if rotate_only:
        out[..., :2] = arr[..., :2] @ rot.T
    else:
        px, py = float(pivot[0]), float(pivot[1])
        rel = arr[..., :2] - np.array([px, py], dtype=float)
        out[..., :2] = rel @ rot.T + np.array([px + float(dx), py + float(dy)], dtype=float)
    return out


def transform_workpiece_box(box, dx, dy, yaw_rad, *, pivot=WORKPIECE_PIVOT_XY):
    """Rigidly translate and yaw a staging support box on the horizontal table plane."""
    xl, xr, yl, yr, top, thick = box[:6]
    base_yaw = float(box[6]) if len(box) > 6 else 0.0
    hx, hy = 0.5 * (xr - xl), 0.5 * (yr - yl)
    center = transform_workpiece_points(
        np.array([0.5 * (xl + xr), 0.5 * (yl + yr), top]), dx, dy, yaw_rad, pivot=pivot
    )
    total_yaw = base_yaw + float(yaw_rad)
    return (
        float(center[0] - hx),
        float(center[0] + hx),
        float(center[1] - hy),
        float(center[1] + hy),
        float(top),
        float(thick),
        total_yaw,
    )


def robot_model(demos, cfg, spec):
    """Assemble the robot and supports in the calibrated bag workcell frame."""

    def scene(root):
        world = root.find("worldbody")
        # Opposing fingertips also collide with each other when the grasp closes in air.
        contact = root.find("contact")
        for side in ("left", "right"):
            fingers = {side + "_thumb_DP", side + "_index_DP"}
            for exclusion in list(contact.findall("exclude")):
                if {exclusion.get("body1"), exclusion.get("body2")} == fingers:
                    contact.remove(exclusion)
        # Move the carrier pedestal with its base, keeping its top at the mounting plane.
        old_base = np.fromstring(world.find('.//body[@name="base_link"]').get("pos"), sep=" ")
        new_base = np.array(cfg["robot"]["source_mounts"]["base_link"]["pos"])
        world.find('body[@name="support_box"]').set("pos", vec(new_base - old_base))
        for name, mount in cfg["robot"]["source_mounts"].items():
            body = world.find(f'.//body[@name="{name}"]')
            body.set("pos", vec(mount["pos"]))
            body.set("quat", vec(np.asarray(mount["quat_xyzw"])[[3, 0, 1, 2]]))
        x0, x1, y0, y1 = spec.table_box
        for i, box in enumerate([(x0, x1, y0, y1, 0.0, 0.04), *spec.stand_box]):
            xl, xr, yl, yr, z, height = box[:6]
            yaw = float(box[6]) if len(box) > 6 else 0.0
            attrs = dict(
                name="support_4" if tuple(box) == _FLOOR else f"support_{i}",
                type="box",
                pos=vec([(xr + xl) / 2, (yr + yl) / 2, z - height / 2]),
                size=vec([(xr - xl) / 2, (yr - yl) / 2, height / 2]),
            )
            if yaw:
                attrs["quat"] = vec([np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)])
            ET.SubElement(world, "geom", **attrs)

    root = build_robot(demos, scene)
    return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


class CourierBagEnv:
    """Motor targets are joint angles in radians. Each step advances one 24 Hz frame."""

    scripted_frames = 440

    def __init__(
        self,
        cfg,
        animation,
        demos: Path,
        device="cuda:0",
        *,
        tie_strength_scale=1.0,
        iterations: int | None = None,
        bending_damping_s: float | None = None,
        hand_friction_scale: float = 1.0,
        tabletop_flush: bool = False,
        bag_profile="nominal",
        workpiece_pose=(0.0, 0.0, 0.0),
    ):
        self.device = wp.get_device(device)
        if bag_profile not in BAG_PROFILES:
            raise ValueError(f"Unsupported bag_profile {bag_profile!r}; expected one of {sorted(BAG_PROFILES)}")
        dx, dy, yaw_deg = (float(v) for v in workpiece_pose)
        if not np.isfinite([dx, dy, yaw_deg]).all() or abs(dx) > 0.05 or abs(dy) > 0.05 or abs(yaw_deg) > 15.0:
            raise ValueError(f"workpiece_pose out of valid bounds: {workpiece_pose!r}")
        self.bag_profile = bag_profile
        self.workpiece_pose = (dx, dy, yaw_deg)
        self.cfg = shot_config(cfg, animation)
        for section, overrides in BAG_PROFILES[bag_profile].items():
            self.cfg.setdefault(section, {}).update(overrides)
        if iterations is not None and (type(iterations) is not int or iterations < 1):
            raise ValueError("iterations must be a positive integer")
        if bending_damping_s is not None:
            if not np.isfinite(bending_damping_s) or bending_damping_s < 0:
                raise ValueError("bending_damping_s must be finite and nonnegative")
            self.cfg["film"]["bending_damping_s"] = float(bending_damping_s)
        if not np.isfinite(hand_friction_scale) or hand_friction_scale <= 0:
            raise ValueError("hand_friction_scale must be finite and positive")
        self.hand_friction_scale = float(hand_friction_scale)
        if not .85 <= tie_strength_scale <= 1.15:
            raise ValueError("Tie strength multiplier outside the T1 material range")
        # Scale peak force and fracture energy together to retain failure opening.
        for key in ("tie_peak_n", "tie_energy_j"):
            self.cfg["tie"][key] *= tie_strength_scale
        yaw_rad = float(np.radians(yaw_deg))
        origin_x, origin_y, _ = self.cfg["held"]["origin"]
        if dx or dy or yaw_rad:
            self.cfg["held"]["origin"] = transform_workpiece_points(
                self.cfg["held"]["origin"], dx, dy, yaw_rad
            ).tolist()
            for axis_key in ("u_axis", "v_axis"):
                self.cfg["held"][axis_key] = transform_workpiece_points(
                    self.cfg["held"][axis_key], dx, dy, yaw_rad, rotate_only=True
                ).tolist()
        self.tabletop_flush = tabletop_flush
        if tabletop_flush:
            self.cfg["bag"]["tab_curl_deg"] = 0.0
        spec = bag.BagSpec.from_config(self.cfg)
        # Preserve the coupon timestep. The larger bag uses eight VBD iterations
        # and a quarter-millimeter outer skin around the native 256-cell pad SDFs.
        # The thin staging shelf supports the tab with a 33 mm overhang.
        # Its underside is clear for the lower jaw. Both solvers use these same bounds.
        first, riser = spec.stand_box
        x0, x1, y0, y1, z, h = riser
        shelf = (x0, x1 + 0.005, y0, y1 + 0.035, z + 0.001, 0.001)
        if tabletop_flush:
            # Preserve clearance for the lower panel and the enclosed shirt during settling.
            _, _, _, _, top, height = first
            margin = 0.045
            half_span = spec.width_m / 2 + margin
            supports = [(
                origin_x - margin, origin_x + spec.length_m + spec.tab_extra_m + margin,
                origin_y - half_span, max(first[3] + 0.035, origin_y + half_span),
                top, height,
            )]
        else:
            supports = [first, riser, shelf]
        if dx or dy or yaw_rad:
            supports = [transform_workpiece_box(box, dx, dy, yaw_rad) for box in supports]
        self.spec = spec = replace(
            spec,
            stand_box=(*supports, _FLOOR),
            iterations=8 if iterations is None else iterations,
            sdf_resolution=256,
            contact_radius_m=45e-6,
            hand_margin_m=0.00025,
            friction_eps_m_s=0.0025,
        )
        self.hand_film_mu_eff = float(np.sqrt(spec.friction * spec.hand_friction * self.hand_friction_scale))
        if spec.substeps != 256:
            raise ValueError("The validated two-way coupling requires 256 film steps per frame")
        self.rigid_dt = 2 / (spec.fps * spec.substeps)

        self.robot = m = robot_model(demos, cfg, spec)
        self.data = d = mj.MjData(m)
        m.opt.timestep = self.rigid_dt
        self.arm = {}
        self.hand = {}
        for side in ("left", "right"):
            arm = [i for i in range(m.njnt) if m.joint(i).name.startswith(side + "_fr3")]
            hand = [i for i in range(m.njnt) if m.joint(i).name.startswith(side + "_") and i not in arm]
            self.arm[side], self.hand[side] = m.jnt_qposadr[arm], m.jnt_qposadr[hand]
            if (len(arm), len(hand)) != (7, 22):
                raise ValueError("Unexpected FR3/Sharpa coordinate layout")
            d.qpos[self.arm[side]] = cfg["robot"]["default_arm_q"]
        d.qpos[:] = np.clip(d.qpos, *m.jnt_range.T)
        # Start with neutral fingers and the pressing palm above the workpiece.
        # This avoids a joint-space swing through the side of the support.
        left_ref = d.qpos.copy()
        left_ref[self.arm["left"]] = animation["joints"][68, :7]
        left_ref[self.hand["left"]] = animation["left_hand"]
        adapter = Adapter(m, left_ref)
        hover = adapter.poses(left_ref)["left"]
        hover[:3] += [0.075, 0.106, 0.135]
        for _ in range(4):
            adapter._ik("left", hover, left_ref)
        d.qpos[self.arm["left"]] = left_ref[self.arm["left"]]
        self.open_q = d.qpos.copy()
        self.drive = m.jnt_qposadr[m.actuator_trnid[:, 0]]
        if m.nq != m.nv or not np.array_equal(self.drive, np.arange(m.nq)):
            raise ValueError("Expected one ordered hinge motor per generalized coordinate")
        mjcf.kinematics(m, d)
        self.geoms = np.array(
            [
                i
                for i in range(m.ngeom)
                if m.geom_type[i] == mj.mjtGeom.mjGEOM_MESH
                and m.geom_group[i] >= 3
                and any(
                    m.body(m.geom_bodyid[i]).name.startswith(side + "_")
                    and "fr3" not in m.body(m.geom_bodyid[i]).name
                    and "base" not in m.body(m.geom_bodyid[i]).name
                    for side in self.hand
                )
            ]
        )
        solids = []
        for i in self.geoms:
            vertices, faces = _compiled_mesh(m, i)
            body = m.body(m.geom_bodyid[i]).name
            solids.append(
                SimpleNamespace(
                    vertices=vertices,
                    faces=faces,
                    name=m.geom(i).name or f"{body}_{i}",
                    side=body.split("_")[0],
                )
            )
        if not all(
            any(s.side == side and finger + "_elastomer" in s.name for s in solids)
            for side in self.hand
            for finger in ("thumb", "index")
        ):
            raise ValueError("Missing opposing hand pads")
        self.links = m.geom_bodyid[self.geoms]
        self.right = np.array([s.side == "right" for s in solids])
        R = bag_frame(self.cfg["held"]["u_axis"], self.cfg["held"]["v_axis"])
        origin = np.array(self.cfg["held"]["origin"])
        chor = SimpleNamespace(
            cfg=self.cfg,
            fps=spec.fps,
            preroll=spec.preroll_frames,
            holds=(),
            R=R,
            solids=solids,
            solid_q=self.poses()[None],
            to_world=lambda p: R.apply(p) + origin,
            to_bag=lambda p: R.inv().apply(p - origin),
            t=np.array([0.0]),
        )
        self.sim = sim = bag.BagSimulation(spec, chor, device)
        # Use the same paired pad material and normal barrier as the coupon.
        for key, value in [
            ("shape_material_ke", 36000.0),
            ("shape_material_kd", 0.02),
            ("shape_material_mu", spec.hand_friction * self.hand_friction_scale),
        ]:
            field = getattr(sim.model, key)
            vals = field.numpy()
            vals[sim.solid_shapes] = value
            field.assign(vals)
        self._nominal_shape_mu = sim.model.shape_material_mu.numpy().copy()
        self._right_solid_shapes = np.asarray(sim.solid_shapes, dtype=np.int32)[self.right]
        sim.solver.rigid_soft_contact_use_log_barrier = True
        sim.pipeline = newton.CollisionPipeline(
            sim.model,
            soft_contact_gap=spec.soft_contact_gap_m,
            enable_rigid_soft_full_surface_contact=True,
            include_static_kinematic_pairs=False,
            soft_contact_max=65536,
        )
        sim.contacts = sim.pipeline.contacts()
        self.records = wp.zeros(sim.contacts.soft_contact_max, dtype=wp.spatial_vector, device=device)
        self.wrench = wp.zeros(len(solids), dtype=wp.spatial_vector, device=device)
        self.strip_load = wp.zeros(len(solids), dtype=wp.vec3, device=device)
        self.is_strip = wp.array(
            np.r_[np.zeros(sim.film0), sim.pattern["piece"] == 2].astype(np.int32), device=device
        )
        self.motion = wp.zeros((2, len(solids)), dtype=wp.transform, device=device)
        self.local_clock = wp.zeros(1, dtype=float, device=device)
        self.graphs = {}
        self.last_load = np.zeros((len(solids), 6))
        self.tick = 0
        self.trace = []
        # Establish neighbor lengths once in the assembled, unloaded material.
        # The cohesive law is live throughout preroll, including the gravity ramp.
        q = sim.positions()
        ij = sim.model.spring_indices.numpy().reshape(-1, 2)
        edge = sim._edge.numpy()
        ref = np.zeros_like(edge, dtype=np.float32)
        active = edge >= 0
        ends = ij[edge[active]]
        ref[active] = np.linalg.norm(q[ends[:, 1]] - q[ends[:, 0]], axis=1)
        sim._edge_ref.assign(ref)
        self.pads = [
            next(
                i
                for i, solid in enumerate(solids)
                if solid.side == "right" and finger + "_elastomer" in solid.name
            )
            for finger in ("thumb", "index")
        ]
        self.length = len(animation["joints"])
        self.commands = np.repeat(self.open_q[None], self.length, axis=0)
        for i, side in enumerate(("left", "right")):
            self.commands[:, self.arm[side]] = animation["joints"][:, 7 * i : 7 * i + 7]
            self.commands[:, self.hand[side]] = animation[side + "_hand"]

        self.reference = self.commands[68]
        self._script = None

    def set_pristine_placement(self, positions, velocities):
        """Initialize an unloaded measured placement in shirt-then-film model order."""
        if self.tick != 0 or self.trace:
            raise ValueError("A placement can only be set before the open-hand preroll")
        sim = self.sim
        x, v = np.asarray(positions), np.asarray(velocities)
        if x.shape != (sim.model.particle_count, 3) or v.shape != x.shape:
            raise ValueError("Expected a position and velocity for each modeled particle")
        # Validate the values that will actually enter the float32 solver.
        with np.errstate(over="ignore", invalid="ignore"):
            x, v = x.astype(np.float32), v.astype(np.float32)
        if not (np.isfinite(x).all() and np.isfinite(v).all()):
            raise ValueError("A placement requires finite positions and velocities")
        ties = sim.pattern["ties"] + sim.film0
        rest = sim.model.spring_rest_length.numpy()[sim.tie_springs]
        opening = np.maximum(0.0, np.linalg.norm(x[ties[:, 0]] - x[ties[:, 1]], axis=1) - rest)
        if opening.max() >= 0.5 * sim.d0:
            raise ValueError("Initial placement exceeds the unloaded cohesive-opening limit")
        for state in sim.state:
            state.particle_q.assign(x)
            state.particle_qd.assign(v)
        sim.kappa.assign(opening)
        return opening

    def scripted_target(self, shot_frame):
        """Track the settled tab, close with actuator-limited preload and draw the strip."""
        if shot_frame < 0:
            return self.open_q.copy()
        if self._script is None:
            if shot_frame != 0:
                raise ValueError("Start the scripted controller at shot frame zero")
            self._script = PeelPlan(self)
        return self._script(shot_frame)

    def poses(self):
        d = self.data
        rot = Rotation.from_matrix(d.geom_xmat[self.geoms].reshape(-1, 3, 3)).as_quat()
        return np.column_stack([d.geom_xpos[self.geoms], rot]).astype(np.float32)

    def _film_pair(self, preroll):
        s = self.sim
        p = self.spec
        dt = s.substep_dt
        self.wrench.zero_()
        self.strip_load.zero_()
        self.local_clock.zero_()
        for k in range(2):
            a, b = s.state[k], s.state[1 - k]
            a.clear_forces()
            wp.launch(
                bag.drive_bodies,
                s.n_bodies,
                [
                    self.local_clock,
                    1 / self.rigid_dt,
                    0.0,
                    dt,
                    self.motion,
                    a.body_q,
                    b.body_q,
                    a.body_qd,
                    b.body_qd,
                ],
                device=self.device,
            )
            s.pipeline.collide(a, s.contacts)
            s.solver.step(a, b, s.control, s.contacts, dt)
            s.solver._export_body_particle_contact_forces(a, b, s.contacts, dt, self.records)
            wp.launch(
                _sum_wrench,
                s.contacts.soft_contact_max,
                [
                    s.contacts.soft_contact_count,
                    s.contacts.soft_contact_shape,
                    s.model.shape_body,
                    self.records,
                    b.body_q,
                    s.model.body_com,
                    0.5,
                    self.wrench,
                    s.contacts.soft_contact_indices,
                    self.is_strip,
                    self.strip_load,
                ],
                device=self.device,
            )
            wp.launch(
                bag.cohesive_ties,
                len(s.tie_springs),
                [
                    s._tie_springs,
                    s.model.spring_indices,
                    s.model.spring_rest_length,
                    b.particle_q,
                    p.tie_ke_n_m,
                    p.spring_kd_n_s_m,
                    s.d0,
                    s.df,
                    s.clock,
                    s.step_count,
                    s.kappa,
                    s.damage,
                    s.broke_t,
                    s.broke_step,
                    s.model.spring_stiffness,
                    s.model.spring_damping,
                    s._edge,
                    s._edge_ref,
                    -1.0,
                    -1.0,
                    p.edge_stretch,
                    p.tear_strain,
                    s._hinge,
                    s.model.edge_bending_properties,
                    s.hinge_ke,
                    s.hinge_kd,
                ],
                device=self.device,
            )
            if preroll:
                wp.launch(
                    bag.settle, s.model.particle_count, [b.particle_qd, p.settle_keep], device=self.device
                )
            wp.launch(bag.tick, 1, [s.clock, dt, s.step_count], device=self.device)
            self.local_clock.fill_((k + 1) * dt)

    def set_right_hand_friction_scale(self, scale: float):
        """Update the live VBD material buffer between frames without recapturing graphs."""
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Right-hand friction scale must be finite and positive")
        values = self._nominal_shape_mu.copy()
        values[self._right_solid_shapes] *= scale
        self.sim.model.shape_material_mu.assign(values)

    def step(self, target, *, preroll=False):
        m, d, s = self.robot, self.data, self.sim
        target = np.asarray(target, float)
        if target.shape != (m.nq,) or not np.isfinite(target).all():
            raise ValueError("Expected finite joint targets")
        if preroll and not np.array_equal(target, self.open_q):
            raise ValueError("Preroll requires the open-hand command")
        g = (
            np.clip((self.tick - self.spec.weightless_frames) / self.spec.gravity_frames, 0, 1)
            if preroll
            else 1.0
        )
        s.model.gravity.assign(np.array([s.gravity * g], np.float32))
        s.solver.rebuild_bvh(s.state[0])
        right_peak = 0.0
        strip_peak = np.zeros(2)
        left_peak = 0.0
        first_pinch_step = None
        for k in range(self.spec.substeps // 2):
            before = self.poses()
            d.xfrc_applied[:] = 0.0
            force = self.last_load[:, :3]
            torque = self.last_load[:, 3:] - np.cross(d.xipos[self.links], force)
            np.add.at(d.xfrc_applied, self.links, np.column_stack([force, torque]))
            d.ctrl[:] = np.clip(
                target[self.drive] + d.qfrc_bias[self.drive] / m.actuator_gainprm[:, 0],
                *m.actuator_ctrlrange.T,
            )
            mjcf.advance(m, d, refresh=True)
            self.motion.assign(np.stack([before, self.poses()]))
            if self.tick == 0 and k == 0:
                self._film_pair(preroll)
            else:
                if preroll not in self.graphs:
                    with wp.ScopedCapture(device=self.device) as cap:
                        self._film_pair(preroll)
                    self.graphs[preroll] = cap.graph
                wp.capture_launch(self.graphs[preroll])
            self.last_load = self.wrench.numpy().astype(float)
            pad_force = np.linalg.norm(self.strip_load.numpy()[self.pads], axis=1)
            strip_peak = np.maximum(strip_peak, pad_force)
            left_peak = max(left_peak, float(np.linalg.norm(self.last_load[~self.right, :3].sum(0))))
            if first_pinch_step is None and np.all(pad_force > 0.1):
                first_pinch_step = self.tick * self.spec.substeps + 2 * k + 1
            right_peak = max(right_peak, float(np.linalg.norm(self.last_load[self.right, :3], axis=1).max()))
        steps = s.broke_step.numpy()
        row = dict(
            tick=self.tick,
            preroll=preroll,
            first_pinch_step=first_pinch_step,
            step=int(s.step_count.numpy()[0]),
            broken=int((steps >= 0).sum()),
            ratio=float(s.kappa.numpy().max() / s.d0),
            right_force=right_peak,
            strip_pad_peak=strip_peak.tolist(),
            left_force=left_peak,
            finite=bool(
                np.isfinite(s.positions()).all()
                and np.isfinite(d.qpos).all()
                and np.isfinite(self.last_load).all()
            ),
        )
        self.trace.append(row)
        self.tick += 1
        return row

    def judge(self):
        s = self.sim
        return judge(
            self.trace,
            s.broke_step.numpy(),
            s.pattern["tie_cols"],
            s.pattern["tie_layer"],
            preroll_frames=self.spec.preroll_frames,
        )


class PeelPlan(PeelKinematics):
    """Legacy native script using the same kinematics as the CoAP controller."""

    def __init__(self, env):
        self.env = env
        self.patch, base, strip = patch_masks(env.sim.pattern)
        super().__init__(env, patch_scene(env.sim.film(), self.patch, base, strip))

    def __call__(self, i):
        env = self.env
        center = env.sim.film()[self.patch].mean(0) if 60 <= i < 144 else None
        return self.command(i, env.last_load[~env.right, 2].sum(), center,
                            env.trace[-1].get("first_pinch_step") is not None,
                            env.trace[-1]["broken"], len(env.sim.tie_springs))
