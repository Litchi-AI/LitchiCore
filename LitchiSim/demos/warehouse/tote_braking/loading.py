"""Load a loose returnable case from the rear shelf and slide the launch gate."""

import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
import warp as wp

from litchisim.engine.backend.cuda_hand import (
    Hand,
    HandSequence,
    drive,
    hand_binding,
    hand_contacts,
    scurve,
)
from litchisim.engine.backend.custom.eddy_current import LinearEddyBrake
from litchisim.engine.backend.mujoco_contacts import ContactSequence
from litchisim.engine.mujoco_fixture import positive
from litchisim.engine.robot.panda_hand import PandaHand


def station(cfg):
    tree = ET.parse(Path(__file__).with_name("fixture.xml")).getroot()
    tree.find("compiler").set("angle", "radian")
    for node in tree.iter():
        if "euler" in node.attrib:
            node.set(
                "euler",
                " ".join(
                    map(str, np.radians(np.fromstring(node.get("euler"), sep=" ")))
                ),
            )
    opt = tree.find("option")
    opt.attrib.update(timestep=str(cfg["sim"]["dt"]), cone="elliptic", iterations="55")
    carrier = tree.find(".//body[@name='carriage']")
    for part in ("parcel", "parcel_tape"):
        carrier.remove(carrier.find("geom[@name='" + part + "']"))
    for part in (
        "front_wall",
        "back_wall",
        "near_wall",
        "far_wall",
        "tote_base",
        "nose",
    ):
        node = carrier.find("geom[@name='" + part + "']")
        node.attrib.update(
            contype="1", conaffinity="1", friction=".64 .001 .0001", solref=".004 1"
        )
    carrier.find("geom[@name='tote_base']").set(
        "mass", str(positive(cfg["tote"]["loaded_mass_kg"], "mass") - 0.12)
    )
    spec = mujoco.MjSpec.from_string(ET.tostring(tree, encoding="unicode"))
    w = spec.worldbody
    steel, amber, dark = (0.48, 0.58, 0.61), (0.93, 0.39, 0.032), (0.084, 0.139, 0.172)

    def box(body, key, xyz, half, rgb, mass=0.0, live=True, mu=0.64):
        body.add_geom(
            name=key,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=xyz,
            size=half,
            rgba=(*rgb, 1.0),
            contype=int(live),
            conaffinity=int(live),
            mass=mass,
            friction=[mu, 0.002, 0.0001],
            solref=[0.003, 1.0],
            solimp=[0.96, 0.995, 0.0003, 0.5, 2.0],
        )

    box(w, "pedestal", [-1.2, 0.17, 0.1375], [0.108, 0.108, 0.1375], dark)
    box(w, "plate", [-1.2, 0.17, 0.265], [0.12, 0.12, 0.01], steel, live=False)
    box(w, "shelf", [-0.64, 0.407, 0.344], [0.139, 0.116, 0.012], steel)
    box(w, "shelf_lip", [-0.64, 0.289, 0.339], [0.143, 0.005, 0.017], amber)
    for i in (-1, 1):
        for j in (-1, 1):
            box(
                w,
                f"post_{i}_{j}",
                [-0.64 + i * 0.12, 0.407 + j * 0.098, 0.166],
                [0.013, 0.013, 0.166],
                dark,
            )
    box(w, "locker", [-0.64, 0.517, 0.404], [0.135, 0.005, 0.048], dark)
    b = w.add_body(name="shipment", pos=[-0.64, 0.386, 0.4112])
    b.add_freejoint(name="parcel_free")
    box(b, "parcel", [0, 0, 0], [0.092, 0.068, 0.055], (0.67, 0.43, 0.215), 0.09)
    box(
        b,
        "parcel_tape",
        [0, 0, 0.0556],
        [0.012, 0.068, 0.0006],
        (0.89, 0.67, 0.321),
        live=False,
    )
    box(
        b,
        "waybill",
        [0.028, -0.069, 0.012],
        [0.037, 0.00065, 0.026],
        (0.89, 0.91, 0.896),
        live=False,
    )
    for i in range(12):
        box(
            b,
            f"label_{i}",
            [0.001 + 0.004 * i, -0.0699, 0.014],
            [0.0005 * (1 + i % 3), 0.00022, 0.012],
            dark,
            live=False,
        )
    for i in (-1, 1):
        box(
            b,
            f"handle_post_{i}",
            [i * 0.068, 0, 0.081],
            [0.006, 0.009, 0.026],
            dark,
            0.006,
        )
    box(
        b,
        "grip",
        [0, 0, 0.108],
        [0.074, 0.007, 0.007],
        (0.153, 0.197, 0.211),
        0.018,
        True,
        1.2,
    )
    gate = w.add_body(name="gate", pos=[-0.46, 0.0, 0.318])
    gate.add_joint(
        name="withdraw",
        type=mujoco.mjtJoint.mjJNT_SLIDE,
        axis=[0, 1, 0],
        range=[0, 0.302],
        limited=True,
        damping=1.8,
        frictionloss=0.78,
    )
    box(gate, "barrier", [0, 0.067, 0], [0.009, 0.172, 0.017], amber, 0.117, True, 0.15)
    box(gate, "upright", [0, 0.101, 0.094], [0.010, 0.013, 0.083], steel, 0.039)
    box(gate, "trigger", [0, 0.101, 0.172], [0.034, 0.017, 0.037], amber, 0.028)
    box(w, "guide", [-0.46, 0.424, 0.283], [0.024, 0.199, 0.014], dark)
    for j in (0, 1):
        box(
            w,
            f"gate_stilt_{j}",
            [-0.46, 0.249 + 0.31 * j, 0.135],
            [0.014, 0.014, 0.135],
            steel,
        )
    for j in (-1, 1):
        box(
            w,
            f"slide_{j}",
            [-0.462 + j * 0.015, 0.424, 0.316],
            [0.005, 0.199, 0.021],
            steel,
            live=False,
        )
    return spec


@wp.kernel
def _load(
    h: Hand,
    clock: wp.array(dtype=wp.float64),
    grip: float,
    release: int,
    ctrl: wp.array2d(dtype=float),
):
    e = wp.tid()
    t = float(clock[e])
    shelf = wp.vec3(-0.64, 0.386, 0.519)
    up = wp.vec3(-0.64, 0.386, 0.645)
    over = wp.vec3(-0.64, 0.003, 0.645)
    down = wp.vec3(-0.64, 0.003, 0.528)
    near = wp.vec3(-0.461, -0.007, 0.646)
    switch = wp.vec3(-0.461, -0.007, 0.493)
    point = shelf + wp.vec3(0.0, 0.0, 0.075 * (1.0 - scurve(t, 0.55)))
    point += (up - shelf) * scurve(t - 1.15, 0.77)
    point += (over - up) * scurve(t - 2.02, 1.67)
    point += (down - over) * scurve(t - 3.80, 0.72)
    point += (over - down) * scurve(t - 5.12, 0.75)
    point += (near - over) * scurve(t - 6.01, 0.86)
    point += (switch - near) * scurve(t - 6.98, 0.78)
    if release != 0:
        point += wp.vec3(
            0.0, 0.322 * scurve(t - 7.87, 1.33), 0.115 * scurve(t - 9.36, 0.77)
        )
    close = grip * (scurve(t - 0.57, 0.43) - scurve(t - 4.62, 0.39)) + 0.72 * scurve(
        t - 5.91, 0.43
    )
    drive(e, ctrl, h, point, close, wp.identity(n=3, dtype=float), wp.vec3())


@wp.kernel
def _measure(
    clock: wp.array(dtype=wp.float64),
    dt: wp.float64,
    body: int,
    cart: int,
    x: wp.array2d(dtype=wp.vec3),
    mat: wp.array2d(dtype=wp.mat33),
    q: wp.array2d(dtype=float),
    loads: wp.array2d(dtype=float),
    record: wp.array2d(dtype=float),
):
    e = wp.tid()
    clock[e] += dt
    p = wp.transpose(mat[e, cart]) * (x[e, body] - x[e, cart])
    record[e, 0] = wp.max(record[e, 0], x[e, body][2] - 0.4112)
    if loads[e, 0] > 0.0 and loads[e, 1] > 0.0:
        record[e, 1] += float(dt)
    if loads[e, 6] > 0.0 and wp.abs(p[0]) < 0.08 and wp.abs(p[1]) < 0.06:
        if record[e, 2] == 0.0:
            record[e, 2] = float(clock[e])
        record[e, 3] += float(dt)
    if loads[e, 3] + loads[e, 4] + loads[e, 5] > 0.0:
        record[e, 4] += float(dt)
    if q[e, 0] > 0.012 and record[e, 5] == 0.0:
        record[e, 5] = float(clock[e])
    record[e, 6] = wp.length(wp.vec2(p[0], p[1]))
    record[e, 7] = p[2]


class Delivery(HandSequence):
    integrated_loads = True

    def __init__(self, w, cfg):
        groups = hand_contacts(w.hand, {"grip"}) + hand_contacts(
            w.hand, {"trigger", "upright"}
        )
        groups.append([("parcel", "tote_base")])
        super().__init__(w, cfg, groups, stages=1, contacts=136, rows=544)
        self.palm = hand_binding(w.hand, self.device)
        self.move = int(cfg["release"]["withdraw"])
        self.grip = float(cfg["loading"]["grip"])
        self.cargo = w.model.body("shipment").id
        self.cart = w.model.body("carriage").id
        self.record = wp.zeros((self.n, 8), dtype=float, device=self.device)
        self.brake = w.brake.batch(self.n, device=self.device, offset_m=w.fin_offset)
        self.tick = wp.zeros(1, dtype=int, device=self.device)
        self.first = wp.full(self.n, -1, dtype=int, device=self.device)
        self.speed = wp.zeros_like(self.brake.speed)

    def command(self):
        d = self.rigid.data
        wp.launch(
            _load,
            self.n,
            inputs=[self.palm, self.stages.clock, self.grip, self.move, d.ctrl],
            device=self.device,
        )
        self.brake.apply(d, self.rigid.dt, 0, 0)

    def after_solve(self):
        from .scene import _record_contact, _tick

        w = self.world
        d = self.rigid.data
        wp.launch(
            _record_contact,
            d.naconmax,
            inputs=[
                d.nacon,
                d.contact.geom,
                d.contact.worldid,
                w.nose,
                w.stop,
                self.tick,
                self.brake.speed,
                self.first,
                self.speed,
            ],
            device=self.device,
        )
        wp.launch(_tick, 1, inputs=[self.tick], device=self.device)

    def feedback(self):
        d = self.rigid.data
        wp.launch(
            _measure,
            self.n,
            inputs=[
                self.stages.clock,
                self.stages.dt,
                self.cargo,
                self.cart,
                d.xpos,
                d.xmat,
                d.qpos,
                self.loads,
                self.record,
            ],
            device=self.device,
        )

    def reset_task(self):
        self.record.zero_()
        self.brake.reset()
        self.speed.zero_()
        self.tick.zero_()
        self.first.fill_(-1)

    def read_visible(self):
        self.world.result = self.reports()[0]

    def reports(self):
        rows = self.record.numpy()
        q = self.rigid.data.qpos.numpy()
        v = self.rigid.data.qvel.numpy()
        times = self.first.numpy()
        dock = self.speed.numpy()
        peak = self.brake.peak.numpy()
        work = self.brake.work.numpy()
        return [
            {
                "travel_m": float(q[i, 0]),
                "speed_m_s": float(v[i, 0]),
                "peak_speed_m_s": float(peak[i]),
                "dock_speed_m_s": float(dock[i]),
                "dock_time_s": float(times[i] * self.rigid.dt),
                "magnetic_loss_J": float(work[i]),
                "lift_m": float(r[0]),
                "opposed_s": float(r[1]),
                "on_cart_s": float(r[2]),
                "carried_s": float(r[3]),
                "pushed_s": float(r[4]),
                "departure_s": float(r[5]),
                "final_offset_m": float(r[6]),
                "relative_z_m": float(r[7]),
                "gate_slide_m": float(q[i, 8]),
                "success": bool(
                    r[0] > 0.055
                    and r[1] > 1.0
                    and 0.0 < r[2] < r[5]
                    and r[4] > 0.2
                    and times[i] > 0
                    and r[6] < 0.058
                    and 0.14 < r[7] < 0.19
                ),
            }
            for i, r in enumerate(rows)
        ]


class LoadingTrack(ContactSequence):
    def __init__(self, cfg):
        from .scene import _trim

        spec = station(cfg)
        _trim(spec, parcel=False)
        self.hand = PandaHand(
            spec,
            "right",
            [-0.64, 0.386, 0.594],
            opening=0.052,
            closing=-0.016,
            wrap=True,
            basis=np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, math.cos(0.907571), -math.sin(0.907571)],
                    [0.0, math.sin(0.907571), math.cos(0.907571)],
                ]
            ),
            base=[-1.2, 0.17, 0.275],
            yaw=-14,
            adapter=80,
        )
        self.torque_arms = (self.hand,)
        super().__init__(spec)
        self.hand.bind(self)
        m = self.model
        pole, fin = m.geom("front_pole"), m.geom("conductor")
        self.brake = LinearEddyBrake(
            float(pole.pos[0] - pole.size[0]),
            float(pole.pos[0] + pole.size[0]),
            float(2 * fin.size[0]),
            float(cfg["brake"]["damping_Ns_m"]),
        )
        self.fin_offset = float(fin.pos[0])
        self.nose, self.stop = m.geom("nose").id, m.geom("stop").id
        self.gpu = Delivery(self, cfg)
        self.observe = self.gpu.observe
        self.validate = self.gpu.validate
        self.step = self.gpu.step
        self.reset = self.gpu.reset
        self.observe()

    def measurements(self):
        return {**self.report(), **self.hand.arm_metrics(), **self.result}
