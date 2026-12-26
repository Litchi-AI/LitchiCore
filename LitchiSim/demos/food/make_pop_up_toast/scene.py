"""Load the carriage, press the lever and wait for the supported slice to pop up."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from demos.food.meat_cutting.materials import wood_texture
from litchisim.engine.backend.mujoco_contacts import ContactSequence, bounded, jerk_limited
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from litchisim.engine.robot.panda_hand import PandaHand
from .bread import HEIGHT, add_slice, crumb_texture


class Toaster(ContactSequence):
    def __init__(self, cfg):
        spec = fixture_spec(Path(__file__).with_name("fixture.xml"), cfg)
        opts = cfg["toaster"]
        self.stroke = bounded(opts["press_m"], "press_m", 0.0, 0.085)
        shift = bounded(opts["slice_shift_m"], "slice_shift_m", -0.010, 0.010)
        center = np.array([-0.012 + shift, -0.066, 0.246])
        self.pick = center + [0.0, 0, 0.023]
        self.lane = np.array([shift, -0.024, 0.101 + HEIGHT / 2])
        add_slice(spec, center)
        self.left = PandaHand(
            spec, "left", self.pick, base=[-.57, -.34, 0.], yaw=15., opening=0.050, closing=-0.005
        )
        self.right_home = np.array([0.305, 0.002, 0.272])
        pressing_basis = (
            Rotation.from_euler("y", 35, degrees=True).as_matrix()
            @ Rotation.from_euler("z", 168, degrees=True).as_matrix()
        )
        self.right = PandaHand(
            spec, "right", self.right_home, base=[.74, .35, 0.], yaw=216.,
            pointing=True, basis=pressing_basis,
        )
        self.tip = self.right.surface_offset([0.0, 0.0, -1.0], 0.0, "index_finger_tip")
        for g in list(spec.geoms):
            if g.name.startswith("l_") and g.name.endswith("_contact"):
                spec.add_pair(
                    geomname1=g.name,
                    geomname2="crust",
                    condim=4,
                    friction=[0.90, 0.90, 0.003, 0.00004, 0.00004],
                    solref=[0.005, 1.0],
                )
        super().__init__(spec)
        self.parts = {"crust"}
        self.left.bind_grasp(self, self.parts, 0.77)
        self.right.bind(self)
        self.bread = self.data.body("slice")
        self.rack = self.data.body("rack")
        self.slide = self.data.joint("slide")
        self.left_start = self.pick.copy()
        self.right_start = self.right_home.copy()
        self.left_park = np.array([-0.258, -0.080, 0.284])
        self.offset = self.pick - center
        self.contact_pose = np.array([0.122, 0.0, 0.119]) - self.tip
        self.trim = np.zeros(3)
        self.latched = False
        self.unlatched = False
        self.latch_time = 0.0
        self.carried = self.rack_only = self.down = self.press_load = self.held_low = self.rise = (
            self.settled
        ) = 0.0
        self.min_height = 1.0
        self.free_pop_impulse = 0.0

    def next(self):
        self.left_start = self.left.reference().copy()
        self.right_start = self.right.reference().copy()
        self.advance()

    def command(self):
        s, t = self.stage, self.age
        left = self.left_start
        right = self.right_home
        close = 0.77
        if s == 0:
            left = self.pick
        elif s == 1:
            left = jerk_limited(self.left_start, self.lane + self.offset + [0.0, 0.0, 0.074], t, 0.59)
        elif s == 2:
            left = jerk_limited(self.left_start, self.lane + self.offset - [0.0, 0.0, 0.001], t, 0.60)
        elif s == 3:
            close = jerk_limited(0.77, 0.0, t, 0.23)
            up = self.left_start + [0.0, 0.0, 0.057]
            left = (
                jerk_limited(self.left_start, up, t - 0.22, 0.32)
                if t < 0.54
                else jerk_limited(up, self.left_park, t - 0.54, 0.88)
            )
        else:
            close = 0.0
            left = self.left_park
            if s == 4:
                right = jerk_limited(self.right_start, self.contact_pose + [0, 0, 0.011], t, 0.74)
            elif s == 5:
                right = jerk_limited(self.right_start, self.contact_pose - [0, 0, self.stroke], t, 0.70)
            else:
                right = jerk_limited(self.right_start, self.right_home, t, 0.88)
        rot = np.eye(3)
        if s <= 2:
            normal = self.bread.xmat.reshape(3, 3)[:, 1]
            err = np.cross(normal, [0.0, 1.0, 0.0])
            self.trim = np.clip(self.trim + 1.8 * self.model.opt.timestep * err, -0.20, 0.20)
            rot = Rotation.from_rotvec(self.trim + 0.35 * err).as_matrix()
        elif s == 3:
            rot = Rotation.from_rotvec(jerk_limited(self.trim, np.zeros(3), t, 0.32)).as_matrix()
        self.left.drive(left, close, rot)
        self.right.drive(right, 0.0)
        # Internal detent can only hold the depressed carriage inside its capture travel.
        q = self.slide.qpos[0]
        if self.latched and (self.data.time - self.latch_time > 1.30 or q > -0.054):
            self.latched = False
            self.unlatched = True
        self.slide.qfrc_applied[0] = (
            -np.clip(5200.0 * (q + 0.062) + 1.4 * self.slide.qvel[0], 0.0, 11.0)
            if self.latched
            else 0.0
        )

    def observe(self):
        s, dt = self.stage, self.model.opt.timestep
        supported = self.touches("rack_bar", "crust")
        held = self.left.opposed(self.parts)
        touching = self.left.touches(self.parts) or self.right.touches(self.parts)
        press = sum(
            f
            for pair, f in self.loads.items()
            if "lever" in pair and any(n.startswith("r_index_finger") for n in pair)
        )
        if s <= 2 and held and not supported:
            self.carried += dt
        if supported and not touching and s >= 3:
            self.rack_only += dt
        if s >= 5:
            self.down = max(self.down, -self.slide.qpos[0])
            self.press_load = max(self.press_load, press)
        if s == 0 and self.age > 0.24 and held:
            self.offset = self.left.reference() - self.bread.xpos
            self.next()
        elif s == 1 and self.age > 0.65 and held:
            self.next()
        elif s == 2 and self.age > 0.59 and held and supported:
            self.next()
        elif s == 3 and self.age > 1.46 and self.rack_only > 0.25:
            self.next()
        elif s == 4 and self.age > 0.80:
            self.next()
        elif s == 5 and self.down >= 0.059 and press > 0.03 and supported:
            self.latched = True
            self.latch_time = self.data.time
            self.next()
        if self.latched and not self.right.touches({"lever"}) and not touching:
            self.held_low += dt
            self.min_height = min(self.min_height, self.bread.xpos[2])
        if self.unlatched:
            self.rise = max(self.rise, self.bread.xpos[2] - self.min_height)
            self.free_pop_impulse += press * dt
            quiet = (
                supported
                and not touching
                and self.slide.qpos[0] > -0.003
                and abs(self.slide.qvel[0]) < 0.025
            )
            self.settled = self.settled + dt if quiet else 0.0

    def measurements(self):
        crown = self.bread.xpos[2] + HEIGHT / 2 * self.bread.xmat[8] - 0.1505
        return {
            **self.report(),
            **self.left.arm_metrics(),
            **self.right.arm_metrics(),
            "opposed_carry_s": self.carried,
            "rack_without_hand_s": self.rack_only,
            "index_peak_N": self.press_load,
            "press_depth_m": self.down,
            "latched_without_finger_s": self.held_low,
            "released_by_timer": self.unlatched,
            "slice_rise_m": self.rise,
            "finger_during_pop_Ns": self.free_pop_impulse,
            "exposed_crown_m": float(crown),
            "settled_on_rack_s": self.settled,
            "success": bool(
                self.unlatched
                and self.carried > 0.5
                and self.held_low > 0.35
                and self.rise > 0.045
                and crown > 0.033
                and self.free_pop_impulse < 0.001
                and self.settled > 0.30
            ),
        }


def build(cfg):
    w = Toaster(cfg)
    idx = w.model.mesh("crumb").id
    begin = w.model.mesh_vertadr[idx]
    n = w.model.mesh_vertnum[idx]
    axes = tuple(np.argsort(np.ptp(w.model.mesh_vert[begin : begin + n], axis=0))[-2:])
    setup = fixture_setup(
        cfg, w, textures={"counter": ((0, 1), wood_texture), "crumb": (axes, crumb_texture)}
    )

    # Establish both robot bases before moving in on the finger and rack.
    camera = cfg["render"].get("camera", {})
    if camera.get("closeup"):
        snapshot = setup.snapshot
        start, end = (np.array([view["position"], view["look_target"]], dtype=float)
                      for view in (camera, camera["closeup"]))

        def inspect(frontend, time):
            snapshot(frontend, time)
            if not hasattr(frontend, "update_camera_pose") or time <= 1.10:
                return
            eye, aim = jerk_limited(start, end, time - 1.10, 2.34)
            forward = aim - eye
            forward /= np.linalg.norm(forward)
            right = np.cross(forward, [0., 0., 1.])
            right /= np.linalg.norm(right)
            frame = np.column_stack((right, np.cross(right, forward), -forward))
            frontend.update_camera_pose(camera.get("name", "evaluation_camera"),
                                        eye, Rotation.from_matrix(frame).as_quat())

        setup.snapshot = inspect
    return setup
