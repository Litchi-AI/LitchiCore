"""Torque-limited Panda and Wuji2 pressing a free spring-return piston."""

import math

import mujoco
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.cuda_hand import HandSequence, hand_contacts
from litchisim.engine.backend.mujoco_contacts import ContactSequence, bounded
from litchisim.engine.mujoco_fixture import fixture_setup
from litchisim.engine.robot.panda_hand import PandaHand

from .gpu import ChamberState


class PumpFixture(ContactSequence):
    """The fixed barrel guides the passive piston. Only the hand can depress it."""

    def __init__(self, cfg, raised, stroke, handle_size, dt):
        spec = mujoco.MjSpec.from_string("""
        <mujoco>
          <compiler angle="radian" fusestatic="false"/>
          <option cone="elliptic" integrator="implicitfast" iterations="50"/>
          <default>
            <geom friction=".81 .001 .00008" solref=".004 1" solimp=".96 .995 .0003"
                  rgba="0 0 0 0"/>
          </default>
        </mujoco>
        """)
        spec.option.timestep = dt
        scene, pump = cfg["scene"], cfg["pump"]
        world = spec.worldbody
        world.add_geom(
            name="bench",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=scene["table_center"],
            size=np.asarray(scene["table_size"]) / 2,
            contype=2,
            conaffinity=1,
        )
        world.add_geom(
            name="barrel",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            pos=pump["center"],
            size=[pump["barrel_radius_m"], pump["barrel_height_m"] / 2, 0.0],
            contype=2,
            conaffinity=1,
        )
        piston = world.add_body(name="plunger", pos=raised)
        piston.add_joint(
            name="slide",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[0.0, 0.0, -1.0],
            range=[0.0, stroke],
            limited=True,
            stiffness=79.0,
            springref=-0.015,
            damping=2.35,
            solref_limit=[0.003, 1.0],
        )
        piston.add_geom(
            name="button",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=np.asarray(handle_size) / 2,
            mass=0.069,
            contype=2,
            conaffinity=1,
        )
        self.hand = h = PandaHand(
            spec,
            "right",
            raised,
            base=cfg["robot"]["base_m"],
            yaw=cfg["robot"]["yaw_deg"],
            pointing=True,
            basis=Rotation.from_euler("x", -27.0, degrees=True).as_matrix(),
        )
        for i in range(2, 5):
            h.open[4 * i : 4 * i + 4] = h.open[4:8]
        h.closed = h.open.copy()
        self.clearance = 0.013
        self.approach = np.array([0.022, 0.032, 0.052])
        h.origin += self.approach
        h.origin += np.array([0.0, 0.0, handle_size[2] / 2 + self.clearance])
        h.origin -= h.surface_offset([0.0, 0.0, -1.0], 0.0)
        self.torque_arms = (h,)
        super().__init__(spec)
        h.bind(self)

    def measurements(self):
        return {}


@wp.struct
class Stroke:
    steps: int
    strokes: int
    returns: int
    down: int
    contact_s: float
    peak_load: float
    pressure_load: float
    peak_depth: float
    positive_travel: float
    previous: float


@wp.kernel(enable_backward=False)
def _command(
    wrist: wp.array(dtype=int),
    goals: wp.array(dtype=wp.vec3),
    records: wp.array(dtype=Stroke),
    ctrl: wp.array2d(dtype=float),
    velocity: wp.array2d(dtype=float),
    force: wp.array2d(dtype=float),
    states: wp.array(dtype=ChamberState),
    dof: int,
    area: float,
    ambient: float,
):
    e = wp.tid()
    r = records[e]
    goal = goals[r.steps]
    for k in range(3):
        ctrl[e, wrist[k]] = goal[k]
        ctrl[e, wrist[k + 3]] = 0.0
    # The outlet check valve isolates chamber pressure on the return stroke.
    # Smooth engagement near zero speed prevents valve chatter.
    opened = wp.clamp(velocity[e, dof] * 40.0, 0.0, 1.0)
    opposition = wp.max(0.0, float(states[e].pressure) - ambient) * area * opened
    force[e, dof] = -opposition
    r.pressure_load = wp.max(r.pressure_load, opposition)
    records[e] = r


@wp.kernel(enable_backward=False)
def _sense(
    records: wp.array(dtype=Stroke),
    coord: int,
    qpos: wp.array2d(dtype=float),
    loads: wp.array2d(dtype=float),
    stroke: float,
    dt: float,
    measured: wp.array(dtype=wp.float64),
):
    e = wp.tid()
    r = records[e]
    r.steps += 1
    load = loads[e, 0] + loads[e, 1] + loads[e, 2]
    depth = wp.clamp(qpos[e, coord], 0.0, stroke)
    measured[e] = wp.float64(depth / stroke)
    r.peak_depth = wp.max(r.peak_depth, depth)
    r.positive_travel += wp.max(0.0, depth - r.previous)
    r.previous = depth
    r.peak_load = wp.max(r.peak_load, load)
    if load > 0.05:
        r.contact_s += dt
        if r.down == 0 and depth > 0.90 * stroke:
            r.strokes += 1
            r.down = 1
    elif r.down == 1 and depth < 0.005 * stroke:
        r.returns += 1
        r.down = 0
    records[e] = r


class ContactPump(HandSequence):
    integrated_loads = True

    def __init__(self, cfg, raised, stroke, handle_size, controls, dt, device):
        self.substeps = max(1, math.ceil(dt * 940))
        world = PumpFixture(cfg, raised, stroke, handle_size, dt / self.substeps)
        groups = hand_contacts(world.hand, {"button"})
        config = {"sim": {**cfg["sim"], "device": device}}
        super().__init__(world, config, groups, stages=1, contacts=64, rows=256)
        self.render = fixture_setup(cfg, world, observe=self.observe)
        self.wrist = wp.array(world.hand.act, dtype=int, device=self.device)
        self.area = math.pi * float(cfg["pump"]["piston_radius_m"]) ** 2
        self.stroke = stroke
        joint = world.model.joint("slide")
        self.coord, self.dof = int(joint.qposadr[0]), int(joint.dofadr[0])
        self.expected = int(cfg["pump"]["stroke_count"])
        # Only the wrist goals are precomputed. The seven motor torques,
        # finger contacts, spring return and resulting travel are solved online.
        scale = bounded(cfg["robot"]["action_scale"], "action_scale", 0.0, 1.0)
        n = (len(controls) - 1) * self.substeps
        request = np.interp(
            np.arange(1, n + 1) / self.substeps, np.arange(len(controls)), controls
        )
        excursion = world.clearance + stroke
        t = np.arange(1, n + 1) * self.rigid.dt
        start = float(cfg["pump"]["start_time_s"])
        stop = start + self.expected * float(cfg["pump"]["stroke_period_s"])
        blend = np.clip(
            np.minimum(t, stop + 0.64 - t) / max(0.001, min(start, 0.64)), 0.0, 1.0
        )
        approach = blend**3 * (10.0 + blend * (-15.0 + 6.0 * blend))
        paths = -approach[:, None] * world.approach
        paths[:, 2] -= request * excursion
        self.goals = wp.array(scale * paths, dtype=wp.vec3, device=self.device)
        self.records = wp.zeros(self.n, dtype=Stroke, device=self.device)
        self.measured = wp.zeros(self.n, dtype=wp.float64, device=self.device)

    def connect(self, states, ambient):
        self.states, self.ambient = states, ambient

    def command(self):
        d = self.rigid.data
        wp.launch(
            _command,
            self.n,
            inputs=[
                self.wrist,
                self.goals,
                self.records,
                d.ctrl,
                d.qvel,
                d.qfrc_applied,
                self.states,
                self.dof,
                self.area,
                self.ambient,
            ],
            device=self.device,
        )

    def feedback(self):
        d = self.rigid.data
        wp.launch(
            _sense,
            self.n,
            inputs=[
                self.records,
                self.coord,
                d.qpos,
                self.loads,
                self.stroke,
                self.rigid.dt,
                self.measured,
            ],
            device=self.device,
        )

    def advance(self):
        for _ in range(self.substeps):
            self.step()

    def reset_task(self):
        self.records.zero_()
        self.measured.zero_()

    def read_visible(self):
        pass

    def register(self, frontend):
        self.render.register(frontend)

    def snapshot(self, frontend):
        self.render.snapshot(frontend, 0.0)

    def reports(self):
        stats = self.arms[0][1].numpy()
        return [
            {
                "success": bool(
                    r["returns"] == r["strokes"] == self.expected
                    and r["pressure_load"] > 0.1
                    and r["contact_s"] > 0.1
                ),
                "strokes": int(r["strokes"]),
                "returns": int(r["returns"]),
                "peak_pressure_load_N": float(r["pressure_load"]),
                "peak_finger_load_N": float(r["peak_load"]),
                "pressed_s": float(r["contact_s"]),
                "maximum_depth_m": float(r["peak_depth"]),
                "positive_travel_m": float(r["positive_travel"]),
                "final_depth_m": float(r["previous"]),
                "peak_tracking_error_m": float(error),
                "peak_torque_Nm": float(torque),
                "peak_speed_rad_s": float(speed),
            }
            for r, (error, torque, speed) in zip(self.records.numpy(), stats)
        ]

    def verify(self):
        self.validate()
        return {
            **self.results[0],
            "model": "Panda_Wuji2",
            "control": "torque_limited_wrist",
            "piston_driver": "fingertip_contact_and_return_spring",
            "failed_worlds": list(self.failures),
            "iteration_limits": self.iteration_limits,
            "achieved_fraction_range": [
                0.0,
                min(1.0, self.results[0]["maximum_depth_m"] / self.stroke),
            ],
        }
