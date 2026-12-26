"""Panda release fixture. Position references are sent only to the nine robot drives."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import warp as wp
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.frontend import HeadlessFrontend

from .panda_contact import Controller, assemble, text
from .panda_pair import HOME, PANDA_URDF


@wp.kernel
def _motor(
    t: wp.array(dtype=int),
    ref: wp.array2d(dtype=float),
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    bias: wp.array2d(dtype=float),
    u: wp.array2d(dtype=float),
    offset: int,
):
    e, j = wp.tid()
    i = j + offset
    k = wp.min(t[0], ref.shape[0] - 1)
    kp, kd, cap = 4600.0, 135.0, 87.0
    if j == 3:
        kp, kd = 3000.0, 82.0
    elif j >= 4:
        kp, kd, cap = 1100.0, 26.0, 12.0
    if j >= 7:
        kp, kd, cap = 1350.0, 20.0, 20.0
    tau = bias[e, i] + kp * (ref[k, j] - q[e, i]) + kd * (ref[k, 9 + j] - v[e, i])
    u[e, i] = wp.clamp(tau, -cap, cap)


@wp.kernel
def _advance(t: wp.array(dtype=int)):
    t[0] += 1


def _part(body, name, p, half, color, kind="box", *, active=False, mass=0.0, **attrs):
    ET.SubElement(
        body,
        "geom",
        name=name,
        pos=text(p),
        size=text(half),
        rgba=text([*color, 1.0]),
        type=kind,
        mass=str(mass),
        contype="4" if active else "0",
        conaffinity="8" if active else "0",
        friction=".14 .0001 .00001",
        solref=".006 1",
        **attrs,
    )


def prepare(path, cfg, *, pendulum_angle=None):
    """Preserve the fixture's first coordinates and append a real articulated arm."""
    root = ET.parse(path).getroot()
    root.find("compiler").set("angle", "radian")
    for elem in root.iter():
        if "euler" in elem.attrib:
            elem.set(
                "euler", text(np.radians(np.fromstring(elem.get("euler"), sep=" ")))
            )
    ET.SubElement(root, "asset")
    world = root.find("worldbody")
    steel = (0.39, 0.48, 0.56)
    dark = (0.045, 0.085, 0.125)
    yellow = (0.96, 0.48, 0.035)
    if pendulum_angle is not None:
        s, c = np.sin(pendulum_angle), np.cos(pendulum_angle)
        # Common fork tangent to both rods. Positive hinge angles lean left.
        grasp = np.array(
            [-0.185 * s + 0.0132 * c, -0.11, 0.476 - 0.185 * c - 0.0132 * s + 0.057]
        )
        base = [-0.57, -0.265, 0.024]
        yaw = 0.0
        retreat = np.array([[0.0, -0.165, 0.0], [-0.145, -0.21, 0.231]])
        for rod in root.findall(".//geom"):
            if rod.get("name", "").endswith("_rod"):
                rod.attrib.update(
                    type="capsule",
                    contype="8",
                    conaffinity="4",
                    solref=".006 1",
                    friction=".1 .0001 .00001",
                )
    else:
        rack = world.find("body[@name='rack']")
        origin = np.fromstring(rack.get("pos"), sep=" ")
        grasp = (
            origin
            + Rotation.from_euler("y", np.radians(6)).apply([0.171, 0.0, 0.085])
            + [0, 0, 0.156]
        )
        base = [-0.49, 0.46, 0.021]
        yaw = -np.pi / 2
        retreat = np.array([[0.055, 0.0, 0.18], [0.056, 0.158, 0.189]])
        root.find(".//geom[@name='nose']").attrib.update(
            contype="9", conaffinity="5", solref=".008 1", friction=".15 .0001 .00001"
        )
        for key in ("front_wall", "front_rim", "parcel", "tote_base"):
            root.find(f".//geom[@name='{key}']").attrib.update(
                contype="8",
                conaffinity="4",
                solref=".007 1",
                friction=".12 .0001 .00001",
            )
    cfg_robot = {
        "assets": {"robot": PANDA_URDF},
        "robot": {"base_position": base, "contact_friction": 1.0, "rest_q": HOME},
    }
    visuals = assemble(root, cfg_robot)
    robot = world.find("body[@name='panda_link0']")
    robot.set("quat", text([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
    for g in robot.iter("geom"):
        g.attrib.update(contype="0", conaffinity="0", rgba="0 0 0 0")
    _part(
        world,
        "robot_plinth",
        [*base[:2], base[2] - 0.0105],
        [0.102, 0.096, 0.0105],
        dark,
    )
    for i in range(4):
        _part(
            world,
            f"anchor_{i}",
            [
                base[0] + (-1) ** i * 0.084,
                base[1] + (-1) ** (i // 2) * 0.078,
                base[2] + 0.002,
            ],
            [0.006, 0.003],
            steel,
            "cylinder",
        )
    # Keyed quick-change end tool, fixed to flange. The jaws bracket its tang.
    tcp = robot.find(".//body[@name='panda_grasptarget']")
    _part(tcp, "keyed_tang", [0, 0, -0.008], [0.009, 0.012, 0.042], dark, mass=0.042)
    _part(tcp, "tang_collar", [0, 0, 0.033], [0.021, 0.022, 0.007], yellow, mass=0.035)
    if pendulum_angle is not None:
        _part(tcp, "lift_fork", [0, 0, 0.052], [0.271, 0.010, 0.012], steel, mass=0.17)
        for i, x in enumerate([-0.255, 0.255]):
            _part(
                tcp,
                f"fork_end_{i}",
                [x, 0, 0.053],
                [0.015, 0.015, 0.017],
                yellow,
                mass=0.014,
            )
            _part(
                tcp,
                f"pin_{i}",
                [x, -0.057, 0.057],
                [0.007, 0.065],
                dark,
                "capsule",
                active=True,
                mass=0.024,
                euler=text([np.pi / 2, 0, 0]),
            )
    else:
        _part(
            tcp,
            "paddle_stem",
            [0.010, 0, 0.088],
            [0.008, 0.024, 0.052],
            steel,
            mass=0.081,
        )
        _part(
            tcp,
            "paddle_shoe",
            [0, 0, 0.156],
            [0.010, 0.076, 0.021],
            yellow,
            mass=0.094,
            active=True,
            euler=text([0, -np.pi / 30, 0]),
        )
        for x in [-0.056, 0.056]:
            _part(
                tcp,
                f"paddle_tip_{int(x > 0)}",
                [0.0105, x, 0.156],
                [0.001, 0.009, 0.019],
                dark,
            )
    spec = mj.MjSpec.from_string(ET.tostring(root, encoding="unicode"))
    spec.option.timestep = float(cfg["sim"]["dt"])
    return spec, Release(
        grasp,
        retreat,
        1.24 if pendulum_angle is not None else 0.96,
        cfg_robot,
        visuals,
        cfg.get("release", {}).get("withdraw", True),
    )


class Release:
    def __init__(self, p, retreat, clear_at, cfg, visuals, withdraw):
        self.clear_at = clear_at
        self.p, self.retreat, self.cfg, self.visuals, self.withdraw = (
            p,
            retreat,
            cfg,
            visuals,
            withdraw,
        )

    def plan(self, m, d):
        control = Controller(m, d, self.cfg)
        basis = np.diag([1.0, -1.0, -1.0])
        control.initialize(self.p, basis, 0.018)
        self.offset = int(control.aq[0])
        self.body = control.ee
        start = d.qpos.copy()
        q = [start[self.offset :]]
        for delta in self.retreat:
            control.initialize(self.p + delta, basis, 0.018)
            q.append(d.qpos[self.offset :].copy())
        d.qpos[:] = start
        mjcf.kinematics(m, d)
        dt = m.opt.timestep
        keys = [0.0, 0.42, self.clear_at, 2.42]
        q = np.array([q[0], *q])
        spline = CubicHermiteSpline(keys, q, np.zeros_like(q))
        times = np.arange(0.0, keys[-1] + dt / 2, dt) if self.withdraw else np.zeros(1)
        self.path = np.column_stack([spline(times), spline(times, 1)])
        if np.max(np.abs(self.path[:, 9:16])) > 2.17:
            raise ValueError("release reference exceeds joint speed")

    def bind(self, r):
        self.r = r
        self.tick = wp.zeros(1, dtype=int, device=r.device)
        self.ref = wp.array(self.path, dtype=float, device=r.device)

    def drive(self):
        r = self.r
        d = r.data
        wp.launch(
            _motor,
            (r.num_envs, 9),
            inputs=[
                self.tick,
                self.ref,
                d.qpos,
                d.qvel,
                d.qfrc_bias,
                d.qfrc_applied,
                self.offset,
            ],
            device=r.device,
        )
        wp.launch(_advance, 1, inputs=[self.tick], device=r.device)

    def setup(self, setup):
        register, snapshot = setup.register, setup.snapshot

        def add(view):
            register(view)
            for name, body, v, f, c in self.visuals:
                view.add_mesh(name, v, f, vertex_colors=c, solid=True)

        def show(view, time):
            snapshot(view, time)
            if isinstance(view, HeadlessFrontend):
                return
            d = setup.runtime_backend.data
            for name, body, *_ in self.visuals:
                x = d.body(body)
                view.update_pose(name, x.xpos.copy(), x.xquat[[1, 2, 3, 0]])

        setup.register = add
        setup.snapshot = show
        return setup
