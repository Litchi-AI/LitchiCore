"""Production GPU recording. Actuators only drive arm joints, finger joints and the electric spindle."""

import argparse
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import CudaMjStep, DryData
from litchisim.engine.robot import sharpa_control as control
from litchisim.engine.robot import sharpa_wave as wave
from litchisim.engine.robot.panda_pair import tick

from .model import build
from .motion import plan


@wp.kernel
def read(i: wp.array(dtype=int), path: wp.array2d(dtype=float), u: wp.array2d(dtype=float)):
    j = wp.tid()
    u[0, j] = path[i[0], j]


@wp.kernel
def spin(
    i: wp.array(dtype=int),
    sched: wp.array(dtype=float),
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    u: wp.array2d(dtype=float),
):
    # Velocity-controlled electric spindle. The captive screw receives contact and has no motor.
    rate = sched[i[0]]
    if wp.abs(rate) < 0.001 and q[0, 74] < 0.0004:
        rate = -22.0 * (q[0, 75] - wp.round(q[0, 75] / wp.pi) * wp.pi)
    u[0, 58] = wp.clamp(0.003 * (rate - v[0, 73]), -0.043, 0.043)


@wp.kernel
def sample(
    i: wp.array(dtype=int),
    q: wp.array2d(dtype=float),
    v: wp.array2d(dtype=float),
    u: wp.array2d(dtype=float),
    reaction: wp.array2d(dtype=float),
    samples: wp.array2d(dtype=float),
):
    j = wp.tid()
    t = i[0]
    samples[t, j] = q[0, j]
    if j < 74:
        samples[t, j + 76] = v[0, j]
        samples[t, j + 76 + 74 + 59] = reaction[0, j]
    if j < 59:
        samples[t, j + 76 + 74] = u[0, j]


@wp.kernel
def collect(
    i: wp.array(dtype=int),
    n: wp.array(dtype=int),
    geoms: wp.array(dtype=wp.vec2i),
    frames: wp.array(dtype=wp.mat33),
    dist: wp.array(dtype=float),
    force: wp.array(dtype=wp.spatial_vector),
    role: wp.array(dtype=int),
    loads: wp.array2d(dtype=float),
):
    k = wp.tid()
    if k >= n[0]:
        return
    t = i[0]
    a, b = role[geoms[k][0]], role[geoms[k][1]]
    lo, hi = wp.min(a, b), wp.max(a, b)
    fn = wp.abs(force[k][0])
    r = frames[k]
    fz = force[k][0] * r[0, 2] + force[k][1] * r[1, 2] + force[k][2] * r[2, 2]
    if hi == 12 and lo >= 0 and lo < 12:
        wp.atomic_add(loads, t, lo, fn)
        z = lo // 5
        if lo >= 10:
            z = lo - 8
        wp.atomic_add(loads, t, 12 + z, fz if b == 12 else -fz)
        wp.atomic_max(loads, t, 16 if lo < 10 else 17, -dist[k])
    elif hi == 13 and lo >= 5 and lo < 10:
        wp.atomic_add(loads, t, 21 + lo - 5, fn)
        wp.atomic_add(loads, t, 26, fz if b == 13 else -fz)
        wp.atomic_max(loads, t, 27, -dist[k])
    elif hi == 15 and lo == 14:
        wp.atomic_add(loads, t, 28, fn)
        wp.atomic_add(loads, t, 29, fz if b == 15 else -fz)
        wp.atomic_max(loads, t, 30, -dist[k])
    elif lo == 16 and (hi == 17 or hi == 18):
        wp.atomic_add(loads, t, 31 + hi - 17, fn)
        wp.atomic_add(loads, t, 33, fz if b == hi else -fz)
        wp.atomic_max(loads, t, 34, -dist[k])
    else:
        wp.atomic_max(loads, t, 18, fn)
        wp.atomic_max(loads, t, 19, -dist[k])
    wp.atomic_max(loads, t, 20, fn)


def classify(name):
    if name in ("display", "rear", "rear_step", "cover"):
        return 12
    if name == "handle":
        return 13
    if name.startswith("rack"):
        return 14
    if name == "collar":
        return 15
    if name == "bit":
        return 16
    if name == "bed":
        return 17
    if name.startswith("slot"):
        return 18
    if name == "desk":
        return 10
    if name == "mat":
        return 11
    for a, side in enumerate(wave.SIDES):
        for j, f in enumerate(wave.DIGITS):
            if name.startswith(side + "_" + f + "_"):
                return 5 * a + j
    return -1


class Job:
    def __init__(self, opt):
        m, _, sp, xml = build(dt=1.0 / opt.hz, mass=opt.mass, friction=opt.friction)
        self.m = m
        self.sp = sp
        self.path = plan(
            m,
            sp,
            hz=opt.hz,
            nogrip=opt.open,
            force=opt.force,
            driver=dict(dx=opt.dx, dy=opt.dy, dz=opt.dz, grip=opt.clamp),
        )
        ts = np.arange(len(self.path)) / opt.hz
        self.sched = wp.array(
            np.where((ts >= 8.4) & (ts <= 9.8), -14.0 * opt.motor, 0.0), dtype=float
        )
        self.xml = xml
        init = DryData(m)
        init.qpos[:58] = self.path[0, :58]
        mjcf.kinematics(m, init)
        self.sim = CudaMjStep(m, init, device="cuda:0", num_envs=1, contacts=100, rows=320)
        self.i = wp.zeros(1, dtype=int)
        self.ref = wp.array(self.path, dtype=float)
        self.u = wp.zeros((1, 116), dtype=float)
        self.caps = wp.array(m.actuator_ctrlrange[:58, 1], dtype=float)
        self.roles = wp.array([classify(m.geom(j).name) for j in range(m.ngeom)], dtype=int)
        self.data = wp.zeros((len(self.path), 283), dtype=float)
        self.loads = wp.zeros((len(self.path), 35), dtype=float)
        size = self.sim.data.naconmax
        self.ids = wp.array(np.arange(size), dtype=int)
        self.forces = wp.zeros(size, dtype=wp.spatial_vector)
        self.sim.reset()

    def enqueue(self):
        a = self.sim
        d = a.data
        wp.launch(read, 116, inputs=[self.i, self.ref, self.u])
        wp.launch(
            control.effort, (1, 58), inputs=[d.qpos, d.qvel, d.qfrc_bias, self.u, self.caps, d.ctrl]
        )
        wp.launch(spin, 1, inputs=[self.i, self.sched, d.qpos, d.qvel, d.ctrl])
        a.integrate()
        a.check_step()
        a.contact_forces(self.ids, False, self.forces)
        wp.launch(
            collect,
            d.naconmax,
            inputs=[
                self.i,
                d.nacon,
                d.contact.geom,
                d.contact.frame,
                d.contact.dist,
                self.forces,
                self.roles,
                self.loads,
            ],
        )
        wp.launch(sample, 76, inputs=[self.i, d.qpos, d.qvel, d.ctrl, d.qfrc_constraint, self.data])
        wp.launch(tick, 1, inputs=[self.i])

    def run(self, opt, out):
        start = time.monotonic()
        for _ in range(len(self.path)):
            self.sim.step(self.enqueue)
        wp.synchronize_device()
        self.sim.validate()
        elapsed = time.monotonic() - start
        v = self.data.numpy()
        r = dict(
            q=v[:, :76],
            v=v[:, 76:150],
            ctrl=v[:, 150:209],
            reaction=v[:, 209:283],
            load=self.loads.numpy(),
            target=self.path.astype("f"),
        )
        assert all(np.isfinite(a).all() for a in r.values())
        assert opt.hz % 25 == 0
        np.savez_compressed(out / "ticks.npz", **r)
        ids = np.arange(0, len(v) - 1, opt.hz // 25)
        np.savez_compressed(out / "states.npz", **{k: x[ids] for k, x in r.items()}, tick=ids)
        meta = dict(
            **vars(opt),
            frames=len(ids),
            fps=25,
            ticks=len(v),
            elapsed_including_capture_s=elapsed,
            device="cuda:0",
            contact_channels=["left_" + f for f in wave.DIGITS]
            + ["right_" + f for f in wave.DIGITS]
            + [
                "desk",
                "mat",
                "left_Fz",
                "right_Fz",
                "desk_Fz",
                "mat_Fz",
                "finger_overlap_m",
                "support_overlap_m",
                "unexpected_N",
                "unexpected_overlap_m",
                "peak_N",
            ]
            + ["tool_" + f for f in wave.DIGITS]
            + [
                "tool_Fz",
                "tool_overlap",
                "rack",
                "rack_Fz",
                "rack_overlap",
                "bed",
                "slot",
                "on_screw_Fz",
                "blade_overlap",
            ],
        )
        (out / "episode.json").write_text(json.dumps(meta, indent=1))
        ET.ElementTree(self.xml).write(out / "assembly.xml")
        mj.mj_saveModel(self.m, str(out / "model.mjb"))
        print("Recorded", len(ids), "frames in", round(elapsed, 2), "s")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--record", required=True)
    p.add_argument("--hz", type=int, default=1000)
    p.add_argument("--mass", type=float, default=1.2)
    p.add_argument("--motor", type=float, default=1.0)
    p.add_argument("--clamp", type=float, default=0.81)
    for f in ["dx", "dy", "dz"]:
        p.add_argument("--" + f, type=float, default=0.0)
    p.add_argument("--force", type=float, default=0.81)
    p.add_argument("--friction", type=float, default=1.29)
    p.add_argument("--open", action="store_true")
    opt = p.parse_args()
    if opt.hz not in (1000, 2000) or opt.mass <= 0 or opt.friction < 0:
        p.error("Use a 1000 or 2000 Hz step rate, positive mass and nonnegative friction")
    out = Path(opt.record)
    out.mkdir(exist_ok=False, parents=True)
    wp.config.log_level = wp.LOG_WARNING
    with wp.ScopedDevice("cuda:0"):
        Job(opt).run(opt, out)


if __name__ == "__main__":
    main()
