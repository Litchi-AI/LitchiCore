"""Single-world offline reference. Native deformable contact with drainage."""

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from .foam import WATER_DENSITY, Pores
from .liquid import Bath
from .motion import END, Controller
from .response import Response
from .runoff import Runoff
from .scene import DEPTH, DRY_YOUNG, FLOW_HZ, FPS, model


def simulate(
    hz=2000,
    mode="wring",
    crush=1.33,
    depth=DEPTH,
    wet_ratio=2.0 / 3.0,
    wet_friction=0.80,
    carry_bias=0.20,
):
    m = model(hz)
    d = mj.MjData(m)
    t = np.arange(round(END * hz) + 1) / hz
    ctrl = Controller(m, t, mode=mode, crush=crush, carry_bias=carry_bias)
    d.qpos[:58] = ctrl.pos[0]
    mjcf.kinematics(m, d)
    pores = Pores(m, d)
    response = Response(m, pores, wet_ratio, wet_friction)
    material = []
    grip = []
    target = d.body("basin")
    rows = []
    trace = []
    tip = []
    drops = []
    force = np.zeros(6)
    palm = m.body("right_hand_C_MC").id
    thumb = np.array(["thumb" in m.body(j).name for j in m.geom_bodyid])
    fingers = np.array([palm < j < m.body("basin").id for j in m.geom_bodyid])
    colliders = np.flatnonzero(fingers & (m.geom_contype != 0))
    table = m.geom("table").id
    runoff = Runoff(d.flexvert_xpos, FLOW_HZ)
    wet = []
    loads_3d = []
    bath = Bath(depth)
    min_j = 1.0
    max_indent = 0.0
    robot_contact = set()
    arm_lim = 0.0
    hand_lim = 0.0
    for i, at in enumerate(t):
        ctrl.apply(m, d, i)
        pores.apply(d)
        min_j = min(min_j, float(pores.J.min()))
        if min_j <= 0 or d.time < at - 1.0e-6:
            raise RuntimeError(f"Element inversion or invalid step at {at:.5f}")
        loads = np.zeros(3)
        if i % (hz // FLOW_HZ) == 0:
            xyz = pores.rest + d.qpos[-pores.n :].reshape(-1, 3)
            origin = target.xpos.copy()
            axes = target.xmat.reshape(3, 3).copy()
            previous = pores.fluid_force.copy()
            immersed = bath.fingers(d, colliders, origin, axes)
            bath.soak(
                pores, xyz, d.qvel[-pores.n :].reshape(-1, 3), origin, axes, immersed
            )
            d.qfrc_applied[-pores.n :].reshape(-1, 3)[:] += pores.fluid_force - previous
            tip.append(runoff.step(pores, xyz))
            response.update(m, pores, bath.submerged)
            if pores.water or pores.stored.any():
                pores.change_mass()
            bath.step(len(trace), tip[-1], origin, axes)
            # Hydrostatic load on the free basin includes the immersed volume.
            water = bath.initial + bath.ledger[-1][3] + bath.displaced
            target.xfrc_applied[2] = -9.81 * WATER_DENSITY * water
            if i % (hz // FPS) == 0:
                loads_3d.append(pores.load.copy())
                material.append(
                    np.column_stack((response.scale * DRY_YOUNG, response.sliding))
                )
            drops.append(pores.stored.copy())
            wet.append(runoff.wetting.copy())
            trace.append(
                [at, pores.ratio, pores.water, pores.stored.sum(), pores.pressure]
            )
            if i % (hz // FPS) == 0:
                rows.append(d.qpos.copy())
        if i == len(t) - 1:
            break
        response.step(m, d)
        interface = np.zeros(3)
        # Read contact forces from the solution for this timestep.
        for j, c in enumerate(d.contact):
            a, b = c.geom
            if a < 0 or b < 0:
                h = max(a, b)
                mjcf.contact_force(m, d, j, force)
                if h == table:
                    loads[2] += force[0]
                if fingers[h]:
                    loads[0 if thumb[h] else 1] += force[0]
                    max_indent = max(max_indent, -c.dist)
                    if i % (hz // FLOW_HZ) == 0 and c.efc_address >= 0:
                        j0 = c.efc_address + 1
                        slip = np.linalg.norm(d.efc_vel[j0 : j0 + 2])
                        interface += [
                            force[0] * c.friction[0],
                            force[0] * slip,
                            np.linalg.norm(force[1:3]),
                        ]
            elif fingers[a] or fingers[b]:
                robot_contact.add(
                    (m.body(m.geom_bodyid[a]).name, m.body(m.geom_bodyid[b]).name)
                )
        if i % (hz // FLOW_HZ) == 0:
            interface[:2] /= max(float(loads[:2].sum()), 1.0e-12)
            grip.append(interface)
            trace[-1].extend([*loads, *target.xpos, *target.xmat])
            arm_lim = max(arm_lim, abs(d.qfrc_applied[29:36]).max())
            hand_lim = max(hand_lim, abs(d.qfrc_applied[36:58]).max())
    trace[-1].extend(trace[-2][5:])
    poses = np.array(rows)
    xyz = pores.rest + poses[:, -pores.n :].reshape(len(poses), -1, 3)
    return {
        **bath.record(),
        "load": np.array(loads_3d),
        "material": np.array(material),
        "grip": np.array([*grip, grip[-1]]),
        "poses": poses,
        "xyz": xyz,
        "tips": np.array(tip),
        "drops": np.array(drops),
        "wet": np.array(wet),
        "trace": np.array(trace),
        "min_J": min_j,
        "max_indent": max_indent,
        "arm_peak": arm_lim,
        "hand_peak": hand_lim,
        "other_contacts": np.array(sorted(robot_contact), dtype="U60"),
    }
