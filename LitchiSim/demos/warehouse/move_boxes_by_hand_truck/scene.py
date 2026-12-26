"""Hand-load two loose cartons onto a passive truck, roll, and unload by hand."""

from functools import partial
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.mujoco_contacts import ContactSequence, bounded, jerk_limited
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from demos.warehouse.put_wall.carton import CARTONS
from demos.warehouse.put_wall.pouch import carton_end_image, shipping_label_image
from .mobile import MobileHand


TRAVEL = 0.90
TOE_FRONT_X = 0.292
TOE_FRONT_BOTTOM = -0.0793
TOE_HALF_WIDTH = 0.172
BALANCE_HOLD_S = 0.48
PUSH_RAMP_S = 4.3
STOCK = {"lower": ("carton_flat", "4006381333931"), "upper": ("carton_small", "5901234123457")}
MOVES = {
    0: ("lower", "floor", "toe"),
    1: ("upper", "floor", "lower_box"),
    6: ("upper", "lower_box", "floor"),
    7: ("lower", "toe", "floor"),
}


def add_toe(spec):
    # A stamped steel toe has a thin leading edge and a thicker heel.
    vertices = np.array(
        [
            (x, y, z)
            for x, bottom, top in ((0.045, -0.0783, -0.0735), (TOE_FRONT_X, TOE_FRONT_BOTTOM, -0.0786))
            for y in (-TOE_HALF_WIDTH, TOE_HALF_WIDTH)
            for z in (bottom, top)
        ]
    )
    hull = ConvexHull(vertices)
    faces = hull.simplices.copy()
    for i, (a, b, c) in enumerate(faces):
        if np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a]) @ hull.equations[i, :3] < 0:
            faces[i] = [a, c, b]
    spec.add_mesh(name="steel_toe", uservert=vertices.ravel(), userface=faces.ravel())
    spec.body("truck_frame").add_geom(
        name="toe",
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="steel_toe",
        mass=0.745,
        priority=1,
        friction=[0.47, 0.0008, 0.00005],
        rgba=[0.74, 0.25, 0.095, 1.0],
    )
    spec.body("truck_frame").add_geom(
        name="toe_heel",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        pos=[0.044, 0.0, -0.058],
        size=[0.005, 0.172, 0.018],
        mass=0.005,
        rgba=[0.69, 0.22, 0.09, 1.0],
    )


def high_approach(start, outside, t, clearance=0.0):
    height = max(max(start[2], outside[2]) + 0.085, clearance)
    up, over = start.copy(), outside.copy()
    up[2] = over[2] = height
    if t < 0.34:
        return jerk_limited(start, up, t, 0.34)
    if t < 1.08:
        return jerk_limited(up, over, t - 0.34, 0.74)
    return jerk_limited(over, outside, t - 1.08, 0.42)


class HandTruck(ContactSequence):
    def __init__(self, cfg):
        spec = fixture_spec(Path(__file__).with_name("fixture.xml"), cfg)
        params = cfg["truck"]
        self.squeeze = bounded(params.get("grip_inset_m", 0.010), "grip_inset_m", -0.03, 0.045)
        self.tip = -np.deg2rad(bounded(params["tilt_deg"], "tilt_deg", 8.0, 32.0))
        self.pull_force = bounded(params.get("pull_force_n", 60.0), "pull_force_n", 0.0, 60.0)
        self.push_limit = bounded(params.get("push_force_limit_n", 15.0), "push_force_limit_n", 0.0, 50.0)
        spec.body("upper").pos[0] += bounded(params["top_offset_m"], "top_offset_m", -0.035, 0.035)
        for name, (stock, _) in STOCK.items():
            spec.geom(name + "_box").rgba[:3] = (
                np.frombuffer(bytes.fromhex(CARTONS[stock].base[1:]), np.uint8) / 255.0
            )
        add_toe(spec)
        self.axle = np.array(spec.body("carriage").pos)
        self.hands, self.skins, self.bar_turns = [], [], []
        # Flatten the fingers for side pressure. The thumb stays clear of the top edge.
        self.palm = np.tile([.22, 0., .04, .01], 5)
        self.palm[:4] = [-.12, 0., .10, .08]
        self.signs = (-1.0, 1.0)
        for side, sign in zip(("right", "left"), self.signs):
            basis = Rotation.from_euler("x", -sign * 55.0, degrees=True)
            start = spec.body("lower").pos + np.array([0.0, sign * 0.29, 0.055])
            hand = MobileHand(
                spec, side, start, basis=basis.as_matrix(), opening=0.062, closing=-0.015, wrap=True
            )
            self.hands.append(hand)
            # Palm contact offset from the hand model’s opposed-fingertip reference.
            self.skins.append(np.array([-0.017, sign * 0.014, 0.0]))
            grip_basis = (Rotation.from_euler("x", -sign * 15.0, degrees=True)
                          * Rotation.from_euler("z", sign * 90.0, degrees=True))
            self.bar_turns.append(grip_basis * basis.inv())
        self.marks = [np.array([0.033, sign * 0.064, 0.631]) for sign in self.signs]
        super().__init__(spec)
        for hand in self.hands:
            hand.bind(self, 0.59)
        self.frame = self.data.body("truck_frame")
        self.boxes = {n: self.data.body(n) for n in STOCK}
        self.phase = 0
        self.phase_start = 0.0
        self.start_points = [h.reference().copy() for h in self.hands]
        self.park_axis = self.frame.xpos.copy()
        self.move_lifts = [0.0] * 4
        self.carry_times = [0.0] * 4
        self.release_count = 0
        self.arm_payload_time = self.peak_lift_load = self.lift_force = self.max_bar_depth = 0.0
        self.lift_impulses = [0.0] * 4
        self.load_truck_drift = 0.0
        self.rolling_contact_s = self.rolling_impulse = 0.0
        self.final_settle = 0.0
        self.wheel_start = np.zeros(2)
        self.wheel_angles = np.zeros(2)
        self.distance = 0.0
        self.starts_floor = [False, False]
        self.delivery = {}
        self.balance_time = 0.0
        self.grip_offsets = None
        self.balance_started_at = None
        self.setdown_time = None
        self.pressure_shift = np.zeros(2)
        self.handle_load = np.zeros(3)
        self.rubber_load = np.zeros(3)
        self.filtered_x = 0.0
        self.push_clock = 0.0
        self.pulled_handle = self.back_roll = self.pull_impulse = self.pull_peak = 0.0
        self.push_impulse = self.push_peak = self.handle_push_time = 0.0
        self.nonhandle_contact_s = self.both_on_handle_s = self.push_time = 0.0
        self.balanced_s = self.balanced_height = self.balanced_pitch = 0.0
        self.lowest_rolling_toe = None
        self.max_rolling_speed = 0.0
        self.handle_id = self.model.geom("handlebar").id
        self.rails = {self.model.geom(n).id for n in ("near_rail", "far_rail")}
        self.running_gear = {
            self.model.geom(n).id
            for n in (
                "axle_bar",
                "low_crossbar",
                "high_crossbar",
                "near_tire",
                "far_tire",
                "toe",
                "toe_heel",
            )
        }
        self.skins_by_id = {
            i
            for i, n in enumerate(self.geom_names)
            if n.endswith("_contact") and n.startswith(("l_", "r_"))
        }
        self.cart_dof = int(self.model.jnt_dofadr[self.model.body("carriage").jntadr[0]])
        self.start_move()

    def entered_phase(self, number):
        self.phase = number
        self.phase_start = float(self.data.time)
        self.start_points = [h.reference().copy() for h in self.hands]

    def start_move(self):
        name, _, onto = MOVES[self.stage]
        self.entered_phase(0)
        self.box = self.boxes[name]
        self.size = self.model.geom(name + "_box").size.copy()
        self.origin = self.box.xpos.copy()
        rot = self.frame.xmat.reshape(3, 3)
        if onto == "toe":
            top = self.frame.xpos + rot @ [0.208, 0.0, -0.0765]
        elif onto == "lower_box":
            lower = self.boxes["lower"]
            top = lower.xpos + lower.xmat.reshape(3, 3) @ [
                0.0,
                0.0,
                self.model.geom("lower_box").size[2],
            ]
        else:
            # Place the far carton first and keep both wrists inside the aisle.
            top = self.frame.xpos + np.array([0.93 if name == "upper" else 0.54, 0.0, 0.0])
            top[2] = 0.0
        self.end = top + [0.0, 0.0, self.size[2] - 0.001]
        if self.stage >= 6:
            self.delivery[name] = self.end.copy()
        self.apex = max(self.origin[2], self.end[2]) + 0.115
        self.set_down = 0.0

    def mark(self, sign):
        return np.array([0.012, sign * self.size[1], 0.012])

    def transfer_time(self):
        # Clear the handle and fold the elbows before returning to the lower box.
        slow = self.phase == -1 or (self.stage >= 6 and self.phase in (0, 3))
        return (self.data.time - self.phase_start) / (1.84 if slow else 1.0)

    def drive_carton(self):
        t = self.transfer_time()
        p = self.phase
        above = self.origin.copy()
        above[2] = self.apex
        over = self.end.copy()
        over[2] = self.apex
        if p == -1:
            for i, (hand, sign) in enumerate(zip(self.hands, self.signs)):
                start = self.start_points[i]
                above = start + [-0.016, sign * 0.14, 0.066]
                outside = self.origin + [0.03, sign * 0.28, 0.13]
                target = (
                    jerk_limited(start, above, t - 0.05, 0.55)
                    if t < 0.60
                    else jerk_limited(above, outside, t - 0.60, 1.22)
                )
                bend = jerk_limited(0.0, 1.0, t - 0.64, 1.14)
                turn = Rotation.from_rotvec((1.0 - bend) * self.bar_turns[i].as_rotvec())
                pose = hand.open + bend * (self.palm - hand.open)
                hand.drive(target, 0.05, turn.as_matrix(), finger_pose=pose)
            return
        if p == 0:
            center = self.box.xpos.copy()
        elif p == 1:
            center = jerk_limited(self.origin, above, t, 0.83)
        elif p == 2:
            center = jerk_limited(above, over, t, 1.35)
        else:
            center = jerk_limited(over, self.end, t, 0.73) if p == 3 else self.end
        if 1 <= p <= 3:
            center = center + np.clip(0.35 * (center - self.box.xpos), -0.014, 0.014)
        for i, (hand, sign) in enumerate(zip(self.hands, self.signs)):
            target = center + self.mark(sign) - self.skins[i]
            if p == 0:
                outside = target + [0.0, sign * 0.088, 0.0]
                if t < 1.50:
                    target = high_approach(
                        self.start_points[i], outside, t, 0.32 if self.stage == 7 else 0.0
                    )
                else:
                    target = jerk_limited(
                        outside, target - [0.0, sign * self.squeeze, 0.0], t - 1.50, 0.48
                    )
            elif p == 4:
                target = self.start_points[i] + jerk_limited(
                    np.zeros(3), np.array([0.0, sign * 0.10, 0.025]), t, 0.42
                )
            else:
                target[1] -= sign * self.squeeze
                tilt = self.box.xmat.reshape(3, 3)[:, 1]
                target[0] -= sign * 0.45 * self.size[1] * tilt[0]
                target[2] -= sign * 0.65 * self.size[1] * tilt[2]
            hand.drive(target, 0.59, finger_pose=self.palm)

    def pitch(self):
        return np.arctan2(self.frame.xmat[2], self.frame.xmat[8])

    def wheel_positions(self):
        return np.array([self.data.joint(n).qpos[0] for n in ("near_axle", "far_axle")])

    def toe_height(self):
        """Height of the lower of the two leading corners above the level floor."""
        rotation = self.frame.xmat.reshape(3, 3)
        front_midpoint = self.frame.xpos + rotation @ [TOE_FRONT_X, 0.0, TOE_FRONT_BOTTOM]
        return float(front_midpoint[2] - TOE_HALF_WIDTH * abs(rotation[2, 1]))

    def after_solve(self):
        if self.stage in MOVES:
            self.lift_force = 0.0
            carton = self.model.geom(MOVES[self.stage][0] + "_box").id
            local = np.zeros(6)
            for j, c in enumerate(self.data.contact):
                if c.efc_address < 0:
                    continue
                if c.geom1 in self.skins_by_id and c.geom2 == carton:
                    sign = 1.0
                elif c.geom2 in self.skins_by_id and c.geom1 == carton:
                    sign = -1.0
                else:
                    continue
                mjcf.contact_force(self.model, self.data, j, local)
                self.lift_force += sign * (c.frame.reshape(3, 3)[:, 2] @ local[:3])
            self.peak_lift_load = max(self.peak_lift_load, self.lift_force)
            return
        if self.stage > 5:
            return
        # Sample the step's native reaction before the next Newton evaluation refreshes the contact manifold.
        self.handle_load.fill(0.0)
        self.rubber_load.fill(0.0)
        lower_frame_contact = False
        local = np.zeros(6)
        for j, c in enumerate(self.data.contact):
            if c.efc_address < 0:
                continue
            first, second = c.geom1, c.geom2
            if first in self.skins_by_id:
                part, sign = second, 1.0
            elif second in self.skins_by_id:
                part, sign = first, -1.0
            else:
                continue
            if part in self.rails:
                height = self.frame.xmat.reshape(3, 3)[:, 2] @ (c.pos - self.frame.xpos)
                if height < 0.52:
                    lower_frame_contact |= self.data.efc_force[c.efc_address] > 1.0e-5
                    continue
            elif part != self.handle_id:
                lower_frame_contact |= (
                    part in self.running_gear and self.data.efc_force[c.efc_address] > 1.0e-5
                )
                continue
            mjcf.contact_force(self.model, self.data, j, local)
            # The contact frame stores its axes in rows. Positive X pushes the truck forward.
            reaction = sign * (c.frame.reshape(3, 3).T @ local[:3])
            self.handle_load += reaction
            if part == self.handle_id:
                self.rubber_load += reaction
                self.max_bar_depth = max(self.max_bar_depth, -c.dist)
        dt = self.model.opt.timestep
        self.filtered_x += (1.0 - np.exp(-dt / 0.055)) * (self.handle_load[0] - self.filtered_x)
        if self.stage in (3, 4):
            self.nonhandle_contact_s += dt * lower_frame_contact
        if self.stage == 3:
            self.pull_impulse += dt * max(0.0, -self.handle_load[0])
            self.pull_peak = max(self.pull_peak, -self.filtered_x)
        if self.stage == 4:
            self.push_time += dt
            self.push_impulse += dt * max(0.0, self.handle_load[0])
            self.handle_push_time += dt * (self.filtered_x > 0.4)
            self.push_peak = max(self.push_peak, self.filtered_x)

    def approach_handle(self):
        t = self.age
        for i, (hand, sign) in enumerate(zip(self.hands, self.signs)):
            start = self.start_points[i]
            clear = start + [0.0, sign * 0.11, 0.075]
            bar = self.park_axis + self.park_attitude @ self.marks[i]
            high = bar + [-0.055, 0.0, 0.135]
            if t < 0.52:
                target = jerk_limited(start, clear, t, 0.52)
            elif t < 2.95:
                target = jerk_limited(clear, high, t - 0.52, 2.43)
            else:
                target = jerk_limited(high, bar, t - 2.95, 1.0)
            turn = Rotation.from_rotvec(
                jerk_limited(0.0, 1.0, t - 0.54, 2.33) * self.bar_turns[i].as_rotvec()
            )
            spread = jerk_limited(self.palm, hand.open, t, 0.60)
            pose = jerk_limited(spread, hand.open + .78 * (hand.closed - hand.open), t - 3.95, .50)
            hand.drive(target, 0., turn.as_matrix(), finger_pose=pose)

    def handle_drive(self, hand, target, turn):
        hand.drive(target, 0.78, turn.as_matrix())

    def draw_back(self):
        force = jerk_limited(np.zeros(2), np.array([-self.pull_force, -13.0]), self.age, 0.20)
        error = np.clip(force - self.rubber_load[[0, 2]], -50.0, 50.0)
        self.pressure_shift = np.clip(
            self.pressure_shift + self.model.opt.timestep * 0.003 * error,
            [-0.047, -0.045],
            [0.016, 0.022],
        )
        rot = Rotation.from_euler("y", self.pitch())
        for i, h in enumerate(self.hands):
            bar = self.frame.xpos + self.frame.xmat.reshape(3, 3) @ self.marks[i]
            point = bar + rot.apply(self.grip_offsets[i] - self.marks[i])
            point += np.array([self.pressure_shift[0], 0.0, self.pressure_shift[1]])
            self.handle_drive(h, point, rot * self.bar_turns[i])

    def start_balance(self):
        self.balance_started_at = float(self.data.time)
        velocity = self.data.qvel[self.cart_dof : self.cart_dof + 3]
        self.balance_axle = self.frame.xpos.copy()
        # Follow the axle as it rolls back, leaving room to arrest the initial momentum.
        self.balance_axle[0] += 0.15 * velocity[0]
        self.balance_axle[2] = self.model.geom("near_tire").size[0]
        self.entry_pitch = self.pitch()
        self.entry_targets = []
        self.entry_velocities = []
        for h in self.hands:
            self.entry_targets.append(h.reference().copy())
            self.entry_velocities.append(
                velocity + np.cross(self.frame.cvel[:3], h.reference() - self.frame.xpos)
            )

    def drive_truck(self):
        if self.stage == 2:
            self.approach_handle()
            return
        if self.setdown_time is not None:
            t = self.data.time - self.setdown_time
            for i, h in enumerate(self.hands):
                retreat = jerk_limited(np.zeros(3), np.array([-0.025, 0.0, 0.065]), t - 0.20, 0.46)
                h.drive(
                    self.release_points[i] + retreat,
                    jerk_limited(0.78, 0.05, t, 0.32),
                    self.bar_turns[i].as_matrix(),
                )
            return
        if self.balance_started_at is None:
            if self.pull_force == 0.0:
                for i, h in enumerate(self.hands):
                    self.handle_drive(h, self.park_axis + self.grip_offsets[i], self.bar_turns[i])
                return
            if self.pitch() > 0.45 * self.tip:
                self.draw_back()
                return
            self.start_balance()
        duration = 0.32
        elapsed = self.data.time - self.balance_started_at
        u = jerk_limited(0.0, 1.0, elapsed, duration)
        tau = np.clip(elapsed / duration, 0.0, 1.0)
        # Preserve the incoming wrist velocity and bring its contribution smoothly to zero.
        tangent = duration * tau * (1.0 - tau) ** 3 * (1.0 + 3.0 * tau)
        tilt = self.tip
        travel = 0.0
        axis = self.balance_axle
        if self.stage == 4:
            if self.push_limit > 0.0:
                # Stall the reference at the force budget and resume as the measured load falls.
                margin = (self.push_limit - self.filtered_x) / (0.35 * self.push_limit)
                self.push_clock += self.model.opt.timestep * float(np.clip(margin, 0.0, 1.0))
            travel = jerk_limited(0.0, TRAVEL, self.push_clock, PUSH_RAMP_S)
        elif self.stage == 5:
            tilt = jerk_limited(self.lower_angle, 0.0, self.age, 1.45)
            axis = self.lower_axle
        rot = Rotation.from_euler("y", tilt)
        turn = Rotation.from_euler("y", (1.0 - u) * self.entry_pitch + u * tilt)
        trim = np.clip(0.20 * (tilt - self.pitch()) - 0.024 * self.frame.cvel[1], -0.045, 0.045)
        yaw = np.arctan2(self.frame.xmat[3], self.frame.xmat[0])
        steer = np.clip(0.20 * (yaw + 2.0 * (self.frame.xpos[1] - self.park_axis[1])), -0.023, 0.023)
        # Downward pressure on the handle supports the loaded toe until it is set down.
        pad = jerk_limited(-0.010, 0.0, self.age, 1.4) if self.stage == 5 else -0.010
        for i, (h, sign) in enumerate(zip(self.hands, self.signs)):
            target = axis + rot.apply(self.grip_offsets[i]) + [travel + sign * steer, 0.0, pad + trim]
            point = (1.0 - u) * self.entry_targets[i] + u * target + tangent * self.entry_velocities[i]
            actual = self.frame.xpos + self.frame.xmat.reshape(3, 3) @ self.marks[i]
            point = actual + np.clip(point - actual, [-0.045, -0.035, -0.075], [0.060, 0.035, 0.060])
            self.handle_drive(h, point, turn * self.bar_turns[i])

    def command(self):
        if self.stage in MOVES:
            self.drive_carton()
        elif self.stage <= 5:
            self.drive_truck()
        else:
            for hand, point in zip(self.hands, self.start_points):
                hand.drive(point, 0.59, finger_pose=self.palm)

    def observe(self):
        if any("_panda_" in name or "_track_" in name for pair in self.loads for name in pair):
            self.arm_payload_time += self.model.opt.timestep
        dt = self.model.opt.timestep
        if self.data.time < 0.15:
            for i, n in enumerate(STOCK):
                self.starts_floor[i] |= self.touches(n + "_box", "floor")
        if self.stage in (0, 1):
            self.load_truck_drift = max(
                self.load_truck_drift, float(np.linalg.norm(self.frame.xpos[:2] - self.axle[:2]))
            )
        if self.stage in MOVES:
            name, source, onto = MOVES[self.stage]
            idx = (0, 1, 6, 7).index(self.stage)
            geom = name + "_box"
            t = self.transfer_time()
            held = all(h.touches({geom}) for h in self.hands)
            free = held and not any(
                self.touches(geom, s) for s in ("floor", "toe", "lower_box") if s != geom
            )
            if free:
                self.carry_times[idx] += dt
                self.lift_impulses[idx] += dt * self.lift_force
                self.move_lifts[idx] = max(
                    self.move_lifts[idx], float(self.box.xpos[2] - self.origin[2])
                )
            if self.phase == -1 and t > 1.9:
                self.start_move()
            elif self.phase == 0 and t > 1.99 and held:
                self.origin = self.box.xpos.copy()
                self.apex = max(self.origin[2], self.end[2]) + 0.115
                self.entered_phase(1)
            elif self.phase == 1 and t > 0.84 and free and self.box.xpos[2] > self.origin[2] + 0.065:
                self.entered_phase(2)
            elif (
                self.phase == 2
                and t > 1.36
                and held
                and np.linalg.norm(self.box.xpos[:2] - self.end[:2]) < 0.036
            ):
                self.entered_phase(3)
            elif self.phase == 3 and t > 0.68 and self.touches(geom, onto):
                self.entered_phase(4)
            elif self.phase == 4:
                clear = not any(h.touches({geom}) for h in self.hands)
                supported = (
                    self.touches(geom, onto) and np.linalg.norm(self.box.xpos[:2] - self.end[:2]) < 0.042
                )
                self.set_down = self.set_down + dt if clear and supported else 0.0
                if t > 0.45 and self.set_down > 0.12 and self.carry_times[idx] > 0.24:
                    self.release_count += 1
                    self.advance()
                    if self.stage in MOVES:
                        self.start_move()
                    else:
                        self.start_points = [h.reference().copy() for h in self.hands]
                        self.park_axis = self.frame.xpos.copy()
                        self.park_attitude = self.frame.xmat.reshape(3, 3).copy()
            return
        if self.stage <= 5:
            self.observe_truck(dt)
        elif self.stage == 8:
            ok = all(
                self.touches(n + "_box", "floor")
                and not self.touches(n + "_box", "toe")
                and not any(h.touches({n + "_box"}) for h in self.hands)
                and np.linalg.norm(self.boxes[n].xpos[:2] - self.delivery[n][:2]) < 0.05
                and np.linalg.norm(self.boxes[n].cvel) < 0.07
                for n in STOCK
            )
            self.final_settle = self.final_settle + dt if ok else 0.0

    def observe_truck(self, dt):
        if self.stage == 2 and self.age > 4.78 and all(h.touches({"handlebar"}) for h in self.hands):
            self.pull_start = self.data.geom("handlebar").xpos.copy()
            self.park_axis = self.frame.xpos.copy()
            self.grip_offsets = [h.reference() - self.park_axis for h in self.hands]
            self.advance()
        elif self.stage == 3:
            self.pulled_handle = max(
                self.pulled_handle, float(self.pull_start[0] - self.data.geom("handlebar").xpos[0])
            )
            self.back_roll = max(self.back_roll, float(self.park_axis[0] - self.frame.xpos[0]))
            steady = (
                self.balance_started_at is not None
                and abs(self.pitch() - self.tip) < 0.102
                and self.toe_height() > 0.68 * TOE_FRONT_X * np.sin(-self.tip)
                and abs(self.frame.cvel[1]) < 0.23
                and abs(self.data.qvel[self.cart_dof]) < 0.075
                and self.touches("toe", "lower_box")
                and self.touches("lower_box", "upper_box")
                and all(self.touches(x, "floor") for x in ("near_tire", "far_tire"))
                and all(h.touches({"handlebar"}) for h in self.hands)
            )
            self.balance_time = self.balance_time + dt if steady else 0.0
            if self.balance_time > BALANCE_HOLD_S:
                self.balanced_s = self.balance_time
                self.balanced_height = self.toe_height()
                self.balanced_pitch = self.pitch()
                self.travel_start = self.frame.xpos.copy()
                self.wheel_start = self.wheel_positions()
                self.advance()
        elif self.stage == 4:
            self.both_on_handle_s += dt * all(h.touches({"handlebar"}) for h in self.hands)
            clearance = self.toe_height()
            self.lowest_rolling_toe = (
                min(clearance, self.lowest_rolling_toe)
                if self.lowest_rolling_toe is not None
                else clearance
            )
            self.max_rolling_speed = max(self.max_rolling_speed, float(self.data.qvel[self.cart_dof]))
            force = self.loads.get(("lower_box", "toe"), 0.0)
            if force > 0:
                self.rolling_contact_s += dt
                self.rolling_impulse += force * dt
            self.distance = float(self.frame.xpos[0] - self.travel_start[0])
            self.wheel_angles = np.abs(self.wheel_positions() - self.wheel_start)
            if (
                self.push_clock > PUSH_RAMP_S + 0.02
                and abs(self.data.qvel[self.cart_dof]) < 0.075
                and self.distance > TRAVEL - 0.10
                and self.touches("lower_box", "upper_box")
            ):
                self.lower_angle = self.pitch()
                self.lower_axle = self.frame.xpos.copy()
                self.advance()
        elif self.stage == 5:
            if (
                self.setdown_time is None
                and self.touches("toe", "floor")
                and self.touches("toe", "lower_box")
            ):
                self.setdown_time = float(self.data.time)
                self.release_points = [h.reference().copy() for h in self.hands]
            elif (
                self.setdown_time is not None
                and self.data.time - self.setdown_time > 0.72
                and all(self.touches(n, "floor") for n in ("near_tire", "far_tire", "toe"))
                and self.touches("toe", "lower_box")
                and abs(self.pitch()) < 0.055
            ):
                self.advance()
                self.start_move()
                self.entered_phase(-1)

    def measurements(self):
        return {
            **self.report(),
            **self.hands[0].arm_metrics(),
            **self.hands[1].arm_metrics(),
            "transfer_phase": self.phase,
            "peak_hand_lift_N": self.peak_lift_load,
            "max_grip_penetration_m": self.max_bar_depth,
            "lower_loading_lift_N": self.lift_impulses[0] / max(self.carry_times[0], 1e-9),
            "upper_loading_lift_N": self.lift_impulses[1] / max(self.carry_times[1], 1e-9),
            "arm_structure_contact_s": self.arm_payload_time,
            "floor_starts": int(sum(self.starts_floor)),
            "load_lower_lift_m": self.move_lifts[0],
            "load_upper_lift_m": self.move_lifts[1],
            "unload_upper_lift_m": self.move_lifts[2],
            "unload_lower_lift_m": self.move_lifts[3],
            "min_bimanual_carry_s": min(self.carry_times),
            "completed_box_transfers": self.release_count,
            "truck_motion_during_loading_m": self.load_truck_drift,
            "rear_handle_travel_m": self.pulled_handle,
            "rear_axle_travel_m": self.back_roll,
            "pull_peak_N": self.pull_peak,
            "pull_impulse_Ns": self.pull_impulse,
            "balanced_before_push_s": self.balanced_s,
            "balanced_tilt_deg": float(-np.rad2deg(self.balanced_pitch)),
            "balanced_toe_clearance_m": self.balanced_height,
            "min_rolling_toe_clearance_m": self.lowest_rolling_toe or 0.0,
            "push_positive_impulse_Ns": self.push_impulse,
            "push_peak_N": self.push_peak,
            "forward_force_s": self.handle_push_time,
            "peak_forward_speed_mps": self.max_rolling_speed,
            "both_hands_on_handle_fraction": self.both_on_handle_s / max(self.push_time, 1.0e-9),
            "lower_frame_assist_s": self.nonhandle_contact_s,
            "transport_m": self.distance,
            "wheel_rotation_rad": float(self.wheel_angles[0]),
            "far_wheel_rotation_rad": float(self.wheel_angles[1]),
            "rolling_toe_contact_s": self.rolling_contact_s,
            "mean_rolling_toe_load_N": self.rolling_impulse / max(self.rolling_contact_s, 1.0e-9),
            "unloaded_stable_s": self.final_settle,
            "success": bool(
                self.stage == 8
                and self.final_settle > 0.45
                and self.arm_payload_time == 0.0
                and self.max_bar_depth < 0.004
                and self.release_count == 4
                and all(self.starts_floor)
                and self.rolling_contact_s > 2.8
                and self.pulled_handle > 0.10
                and self.pull_impulse > 1.0
                and self.balanced_s > 0.45
                and self.push_impulse > 1.0
                and self.nonhandle_contact_s == 0.0
                and self.both_on_handle_s > 0.95 * self.push_time
                and self.lowest_rolling_toe is not None
                and self.lowest_rolling_toe > 0.55 * TOE_FRONT_X * np.sin(-self.tip)
            ),
        }


def build(cfg):
    textures = {}
    for name, (stock, code) in STOCK.items():
        spec = CARTONS[stock]
        textures[name + "_top"] = ((0, 1), partial(shipping_label_image, spec, code, carton=True))
        textures[name + "_face"] = ((0, 2), partial(carton_end_image, spec))
    world = HandTruck(cfg)
    setup = fixture_setup(cfg, world, textures=textures)
    camera = cfg["render"].get("camera", {})
    if camera.get("follow_truck"):
        home = np.array([camera["position"], camera["look_target"]], dtype=float)
        snapshot = setup.snapshot

        def inspect(frontend, time):
            snapshot(frontend, time)
            if not hasattr(frontend, "update_camera_pose") or time <= 0.0:
                return
            # Track the solved load through the aisle. Return to a full view
            # after each inspection so neither base is hidden during travel.
            frame = home.copy()
            if world.stage >= 3:
                frame[:, 0] += world.frame.xpos[0] - world.park_axis[0]
            if world.stage >= 6:
                shift = jerk_limited(0., .26, world.age, 3.0) if world.stage == 6 else .26
                frame[:, 0] += shift
            if world.stage in (0, 6):
                t = world.age if world.stage == 0 else world.age - 5.1
                blend = jerk_limited(0., 1., t - .38, 1.53) * jerk_limited(1., 0., t - 3.35, 1.72)
                aim = world.box.xpos + [0., 0., .084]
                frame += blend * (np.array([aim + [1.02, -.81, .43], aim]) - frame)
            elif world.stage in (2, 3):
                t = time - world.entered[2]
                blend = jerk_limited(0., 1., t - 1., 1.65) * jerk_limited(1., 0., t - 4.32, 1.20)
                aim = world.data.geom("handlebar").xpos + [0., 0., .057]
                frame += blend * (np.array([aim + [1.15, -.52, .18], aim]) - frame)
            eye, aim = frame
            forward = aim - eye
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0., 0., 1.])
            right /= np.linalg.norm(right)
            rotation = np.column_stack((right, np.cross(right, forward), -forward))
            frontend.update_camera_pose(camera.get("name", "evaluation_camera"),
                                        eye, Rotation.from_matrix(rotation).as_quat())

        setup.snapshot = inspect
    return setup
