"""Gravity-loaded fruit carried by a torque-controlled Panda/Sharpa pair."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot import panda_sharpa_pair as pair
from litchisim.engine.robot import sharpa_wave

BASES = ((-0.48, 0.045, 0.0), (0.46, 0.045, np.pi))
CENTER = np.array([0.0, -0.29, 0.46])


def unit(vector):
    return vector / np.linalg.norm(vector)


# Express the source fruit's long axis vertically. This is the initial
# orientation only. Subsequent positions and rotations come from the free body.
UP = unit(np.array([0.97, -0.26, 0.11]))
BACK = unit(np.cross(UP, [0.0, -0.88, 0.41]))
FRAME = np.array([np.cross(BACK, UP), BACK, UP])

# Fitted to the lower arc at the initial grip, in the workcell's joint order.
# Arm, thumb, index, middle, ring, little finger. Values are radians.
HOLD = np.array(
    [
        -0.226523400,
        0.305610303,
        -0.910459616,
        -1.760964512,
        1.202362851,
        1.205581998,
        -1.671800179,
        0.507817847,
        0.052303475,
        1.387548908,
        -0.102160924,
        0.706802830,
        0.011196210,
        -0.074349120,
        1.615646520,
        0.735257944,
        0.055515956,
        0.035937149,
        1.698505014,
        0.711119074,
        -0.128057728,
        -0.042564467,
        1.706298763,
        0.904390144,
        0.218944709,
        -0.148533011,
        0.281494190,
        1.406402,
        1.127117,
    ]
)

# Millimetres in the upright reference frame. The last two segments stop
# short of the deformable pedicel. Its motion is resolved by the peel solver.
SPINE = (
    np.array(
        [
            [-26, -0.8, -62],
            [-12, -0.8, -55],
            [0, -0.5, -45],
            [15, -0.1, -27],
            [26, 0, -9],
            [30, 0.4, 12],
            [27, 0.8, 33],
            [17, 0.9, 50],
            [5, 1, 62],
            [-10, 0.9, 70],
            [-19, 0.9, 73],
        ]
    )
    * 0.001
)
RADII = (
    np.array([10.8, 14.7, 16.1, 16.3, 16.5, 16.5, 16.2, 16.0, 15.5, 13.0, 12.0]) * 0.001
)


def decorate(xml):
    world = xml.find("worldbody")
    # Include the thickness of the soft finger covers on the support side.
    radii = {
        "thumb_DP": 0.01135,
        "index_PP": 0.00955,
        "index_DP": 0.0093,
        "middle_PP": 0.00952,
        "middle_DP": 0.00872,
        "ring_PP": 0.00918,
        "ring_DP": 0.00836,
        "pinky_PP": 0.0103,
    }
    for geom in world.iter("geom"):
        for part, radius in radii.items():
            if geom.get("name", "").startswith(f"left_{part}_"):
                geom.set("size", str(radius))
    ET.SubElement(
        world,
        "geom",
        type="box",
        pos="-.17 -.711 .157",
        size=".805 .44 .02",
        contype="0",
        conaffinity="4",
    )
    body = ET.SubElement(world, "body", name="fruit", pos=sharpa_wave.text(CENTER))
    ET.SubElement(body, "freejoint", name="core")
    ET.SubElement(
        body,
        "inertial",
        mass=".115",
        pos=".011 0 0",
        diaginertia=".000235 .00026 .000065",
    )
    for i, point in enumerate(SPINE):
        if i + 1 < len(SPINE):
            shape = {
                "type": "capsule",
                "fromto": sharpa_wave.text(np.r_[point, SPINE[i + 1]]),
            }
        else:
            shape = {"type": "sphere", "pos": sharpa_wave.text(point)}
        ET.SubElement(
            body,
            "geom",
            name=f"fruit{i}",
            size=str(RADII[i]),
            **shape,
            contype="4",
            conaffinity="3",
            friction="1.3 .004 .0003",
            solref=".003 1",
            solimp=".94 .99 .001",
            condim="4",
            priority="3",
        )


def preload(model, data):
    """Map inward force setpoints to finger torques at the initial pose."""
    torque = np.zeros(model.nv)
    for digit in ("thumb", "index", "middle", "ring"):
        ends = ("DP_pad",) if digit == "thumb" else ("DP_pad", "PP_skin")
        for end in ends:
            finger = model.geom(f"left_{digit}_{end}").id
            segment = np.zeros(6)
            best = np.inf
            for j in range(len(SPINE)):
                gap = mj.mj_geomDistance(
                    model, data, finger, model.geom(f"fruit{j}").id, 0.05, segment
                )
                if gap < best:
                    best, segment_pair = gap, segment.copy()
            a, b = segment_pair[:3], segment_pair[3:]
            normal = unit(b - a) * np.sign(best)
            magnitude = (
                10.0
                if digit == "thumb"
                else 5.0
                if digit == "index" and end == "DP_pad"
                else 4.0
            )
            mj.mj_applyFT(
                model,
                data,
                magnitude * normal,
                np.zeros(3),
                a,
                model.geom_bodyid[finger],
                torque,
            )
    return torque[7:29]


def ease(t):
    u = np.clip(t, 0.0, 1.0)
    return u**3 * (10.0 + u * (-15.0 + 6.0 * u))


class Upright:
    """Drive the arms and exchange measured finger motion and load with Warp."""

    def __init__(self, task):
        self.cfg = task.cfg["robot"]
        self.model, self.parts, hands, speeds = pair.assemble(BASES, 0.005, decorate)
        self.servo = pair.Servo(self.model, speeds)
        self.data = self.servo.data
        self.substeps = round(task.dt / self.model.opt.timestep)
        if not np.isclose(task.dt, self.substeps * self.model.opt.timestep):
            raise ValueError("the shell rate must divide the motor rate")
        self.tips = []
        self.reference = self.plan(task, hands)
        self.reset()

    def plan(self, task, hands):
        # FK and IK during planning only touch this private scratch state.
        scratch = mj.MjData(self.model)
        scratch.qpos[:29] = HOLD
        scratch.qpos[29:36] = [0.45, 0.0, 0.0, -1.9, 0.0, 1.6, 0.5]
        fingers = sharpa_wave.GRASP.copy()
        fingers[5] += self.cfg["index_flexion_rad"]
        # Leave the other three fingers open around the folded strip.
        fingers[9:13] = [0.40, -0.04, 0.88, 0.57]
        fingers[13:17] = [0.465, 0.019, 0.925, 0.59]
        fingers[17:] = [0.12, 0.52, 0.115, 0.96, 0.60]
        scratch.qpos[36:58] = fingers
        mjcf.kinematics(self.model, scratch)
        self.servo.preload[7:29] = preload(self.model, scratch)
        c, axes, gap = pair.contact_frame(self.model, scratch, hands, 1)
        flange = scratch.body("a1_panda_link8")
        for digit, sign in (("thumb", -1), ("index", 1)):
            body = scratch.body(f"right_{digit}_DP")
            point = c + sign * (task.cfg["grip"]["radius_m"] + gap / 2) * axes[:, 2]
            local = (
                flange.xpos + flange.xmat.reshape(3, 3) @ point - body.xpos
            ) @ body.xmat.reshape(3, 3)
            self.tips.append((body.id, local))

        # Retarget a portion of the original pull in fruit coordinates. The
        # robot seeks a wrist trajectory. Neither skin nor flesh is positioned by it.
        normal = unit(np.array([0.0, -1.0, -0.15]))
        x = unit(np.cross(normal, [0, 0, 1]))
        roll = Rotation.from_euler("z", self.cfg["roll_deg"], degrees=True).as_matrix()
        initial = np.column_stack([x, np.cross(normal, x), normal]) @ roll @ axes.T
        p0, q0, _, _ = task.commands(0.0, {})
        start = np.array([-0.0385, 0.0007, 0.083])
        scratch.qpos[29:36] = [0.6, 0.15, 0.45, -2.0, 0.0, 2.0, 0.78]
        samples = []
        times = np.arange(0.0, self.cfg["duration_s"] + 0.001, 1 / 60)
        for t in times:
            u = np.clip((t - 1.0) / 6.5, 0.0, 1.0)
            if 0.0 < u < 0.08:
                u = 0.08 * (u / 0.08) ** 2 * (2.0 - u / 0.08)
            if 0.92 < u < 1.0:
                u = 1.0 - 0.08 * ((1.0 - u) / 0.08) ** 2 * (2.0 - (1.0 - u) / 0.08)
            source = round(self.cfg["stroke_s"] * u / task.dt) * task.dt
            p, q, _, _ = task.commands(source, {})
            delta = Rotation.from_quat(q[0]) * Rotation.from_quat(q0[0]).inv()
            rot = (
                Rotation.from_rotvec(
                    FRAME @ delta.as_rotvec() * self.cfg["turn_fraction"]
                ).as_matrix()
                @ initial
            )
            approach = np.array([-0.008, 0.0, 0.019]) * (1.0 - ease((t - 0.17) / 0.55))
            clearance = np.array([0.016, 0.0, -0.004]) * ease((u - 0.67) / 0.33)
            wrist = (
                CENTER
                + start
                + FRAME @ (p[:2] - p0[:2]).mean(axis=0)
                - rot @ c
                + approach
                + clearance
            )
            pair.solve_wrist(self.model, scratch, 1, wrist, rot)
            target = fingers.copy()
            spread = 1.0 - ease((t - 0.59) / 0.36)
            target[4] += 0.15 * spread
            target[5] -= 0.16 * spread
            samples.append(np.r_[HOLD, scratch.qpos[29:36], target])
        return CubicSpline(times, samples, bc_type="clamped")

    def reset(self):
        self.servo.reset(self.reference(0.0))
        self.reaction = np.zeros((2, 3))
        self.max_drift = self.max_tilt = self.max_load = 0.0
        self.minimum_support = np.inf
        self.cross_contacts = 0
        self.pinch = []
        self.contact_normal = []

    def fruit(self):
        body = self.data.body("fruit")
        return body.xpos, body.xmat.reshape(3, 3) @ FRAME

    def measure(self):
        center, orientation = self.fruit()
        points, rotations = [], []
        for b, offset in self.tips:
            finger = self.data.xmat[b].reshape(3, 3)
            points.append(
                orientation.T @ (self.data.xpos[b] + finger @ offset - center)
            )
            rotations.append(orientation.T @ finger)
        return np.array(points), Rotation.from_matrix(np.array(rotations)).as_quat()

    def advance(self, t):
        """Step Newton's SolverMuJoCo at 1.92 kHz using the last measured pad reaction."""
        m, d = self.model, self.data
        dt = m.opt.timestep
        for i in range(self.substeps):
            time = t + (i + 0.5) * dt
            d.qfrc_applied.fill(0.0)
            _, orientation = self.fruit()
            for (body, local), load in zip(self.tips, self.reaction):
                point = d.xpos[body] + d.xmat[body].reshape(3, 3) @ local
                force = orientation @ load
                mj.mj_applyFT(m, d, force, np.zeros(3), point, body, d.qfrc_applied)
                mj.mj_applyFT(
                    m, d, -force, np.zeros(3), point, d.body("fruit").id, d.qfrc_applied
                )
            self.servo.step(self.reference(time), self.reference(time, 1))
            self.cross_contacts += sum(
                int({m.geom_contype[g] for g in c.geom} == {1, 2}) for c in d.contact
            )
        support = set()
        load = 0.0
        for i, c in enumerate(d.contact):
            a, b = [m.geom(g).name for g in c.geom]
            if a.startswith("fruit"):
                a, b = b, a
            if a.startswith("left_") and b.startswith("fruit"):
                wrench = np.zeros(6)
                mjcf.contact_force(m, d, i, wrench)
                load += wrench[0]
                if wrench[0] > 0.01:
                    support.add(a.split("_")[1])
        if t > 0.2:
            self.minimum_support = min(self.minimum_support, len(support))
            self.contact_normal.append(load)
        center, rot = self.fruit()
        self.max_drift = max(self.max_drift, np.linalg.norm(center - CENTER))
        self.max_tilt = max(
            self.max_tilt, np.rad2deg(np.arccos(np.clip((rot @ UP)[2], -1.0, 1.0)))
        )
        positions, rotations = self.measure()
        self.pinch.append(FRAME @ positions.mean(axis=0))
        phase = 0 if t < 0.67 else 1 if t < 0.98 else 2
        return (
            positions,
            rotations,
            np.full(2, phase, np.int32),
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        )

    def feedback(self, solver, positions):
        # The final XPBD substep stores displacement multipliers. Convert to
        # newtons and combine pad-normal contact with the finite-grip reaction.
        h = solver.dt / solver.substeps
        owner = solver.grip_owner.numpy()
        grip = solver.grip_lambda.numpy() / h**2
        pressure = solver.pad_lambda.numpy().reshape(2, -1) / h**2
        xyz = solver.q.numpy()
        for j in range(2):
            force = grip[owner == j].sum(axis=0)
            active = pressure[j] > 0
            n = xyz[active] - positions[j]
            force += np.sum(
                n
                * pressure[j, active, None]
                / np.maximum(1.0e-9, np.linalg.norm(n, axis=1, keepdims=True)),
                axis=0,
            )
            self.reaction[j] = 0.85 * self.reaction[j] - 0.15 * force
        self.max_load = max(self.max_load, np.linalg.norm(self.reaction.sum(axis=0)))

    def register(self, frontend):
        for i, part in enumerate(self.parts):
            frontend.add_mesh(
                f"robot_{i}",
                part.vertices,
                part.faces,
                color=pair.FINISH[part.finish],
                solid=True,
            )

    def snapshot(self, frontend, origin, t):
        for i, part in enumerate(self.parts):
            b = part.body
            frontend.update_pose(
                f"robot_{i}", self.data.xpos[b], self.data.xquat[b, [1, 2, 3, 0]]
            )
        position, orientation = self.fruit()
        quaternion = Rotation.from_matrix(orientation).as_quat()
        for name in (
            "banana_flesh",
            "banana_skin",
            "banana_inner_skin",
            "banana_torn_edges",
        ):
            frontend.update_pose(name, position - orientation @ origin, quaternion)
        frontend.update_camera_pose("source", *camera(t))

    def verify(self, report, t):
        grip = np.array(self.pinch)
        report.update(
            robot=self.servo.report(),
            complete=bool(t >= self.cfg["duration_s"] - 0.001),
            minimum_support_digits=int(self.minimum_support)
            if self.contact_normal
            else None,
            mean_support_normal_n=float(np.mean(self.contact_normal))
            if self.contact_normal
            else None,
            arm_pair_contacts=int(self.cross_contacts),
            maximum_core_drift_mm=float(1000 * self.max_drift),
            maximum_tilt_deg=float(self.max_tilt),
            peak_grip_resultant_n=float(self.max_load),
            vertical_pull_mm=float(1000 * (grip[:, 2].max() - grip[-1, 2])),
        )
        if report["complete"] and (
            self.cross_contacts
            or self.max_drift > 0.005
            or self.max_tilt > 5.0
            or self.minimum_support < 3
            or self.servo.maximum[1] > 1.0
            or report["components"] != 1
            or not all(report["captured_by_tool"])
            or report["active_grip_vertices"] == 0
            or report["maximum_triangle_edge_ratio"] > 2.5
            or report["distal_detached_bond_fraction"] > 0.015
            or report["moving_bands_at_25mm"] != 1
            or report["body_longitudinal_crack_fraction"] < 0.85
            or not 0.055 <= report["body_longitudinal_reach_m"] <= 0.095
            or report["exposed_flesh_area_fraction"] < 0.07
            or report["largest_exposed_patch_fraction"] < 0.9
            or report["vertical_pull_mm"] < 90.0
        ):
            raise RuntimeError(f"upright peel failed: {report}")
        return report


def camera(t):
    """Establish both mounts, then follow the grip down the front of the fruit."""
    if t < 0.67:
        azimuth, elevation, radius = -75.0, 18.0, 2.68
        target = [0.0, -0.12, 0.347]
    else:
        u = ease((t - 3.0) / 4.0)
        azimuth, elevation, radius = (
            -68.0 - 12.0 * u + 10.0 * ease((t - 5.7) / 1.8),
            12.0,
            0.675,
        )
        target = [0.008 + 0.022 * u, -0.29, 0.503 - 0.027 * u]
    a, e = np.deg2rad([azimuth, elevation])
    front = np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])
    right = np.array([-np.sin(a), np.cos(a), 0.0])
    rotation = np.column_stack([right, np.cross(front, right), front])
    return target + radius * front, Rotation.from_matrix(rotation).as_quat()
