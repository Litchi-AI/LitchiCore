"""Blade draw, three-finger press, wrist roll and lifted recovery."""

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from demos.food.lime_slicing import arms
from litchisim.engine.robot import panda_grasp as hand
from litchisim.engine.robot.panda_contact import text

# Digit posture in the Wuji frames. Index, middle and ring tips form a triangle
# around the cut pole. The thumb and pinky retract away from the blade.
PRESS = np.array(
    [
        0.70482,
        0.6700,
        0.09394,
        0.23104,
        0.02329,
        0.21671,
        0.56712,
        0.59334,
        0.47804,
        0.03567,
        0.16218,
        0.29071,
        0.13394,
        -0.10593,
        0.28205,
        0.59304,
        -0.06,
        -0.08,
        0.72,
        0.48,
    ]
)
MOUNT = np.array([0.063388, -0.000078, 0.184703])
CYCLE = 2.84
START = 0.72
CUTS = 7
SECONDS = START + CUTS * CYCLE + 0.40
R = np.array([0.033, 0.033, 0.042])
HALF = 0.0224
PLACEMENT = np.array([[-0.028, 0.018, HALF], [-0.149, -0.097, HALF]])


# The distal link axis misses the contact face on a bent Wuji tip.
# Tilt the three loaded capsules towards the pad, preserving their
# 19 mm length and 8 mm radius. Share the same axes with the stock solver.
TIP_NAMES = ("thumb", "index_finger", "middle_finger", "ring_finger", "pinky")
PAD_SHIFT = np.array([0.0, 0.0010, 0.00205, 0.0017, 0.0])
TIP_AXES = (
    np.column_stack((np.zeros(5), -PAD_SHIFT, -np.sqrt(0.019**2 - PAD_SHIFT**2)))
    / 0.019
)


class Lime:
    """An ellipsoid with two trimmed poles and a stronger outer layer."""

    def __init__(self, pitch):
        self.pitch = float(pitch)
        if not 0.0008 <= pitch <= 0.0025:
            raise ValueError("Choose a spacing of 0.8 to 2.5 mm")
        half = np.ceil(np.r_[R[:2], HALF] / pitch).astype(int) + 2
        self.origin = -half.astype(np.float32) * pitch
        self.origin[2] = -HALF - 1.5 * pitch
        self.dims = tuple(2 * half + 1)
        p = self.origin + self.pitch * np.indices(self.dims).reshape(3, -1).T
        d = (1.0 - np.linalg.norm(p / R, axis=1)) * R[0]
        self.body = np.minimum(d, HALF - np.abs(p[:, 2])).astype(np.float32)
        self.cells = np.flatnonzero(self.body > 0).astype(np.int32)
        self.count = len(self.body)
        self.nodes = len(self.cells)
        self.xyz = p[self.cells]
        self.rind = (d[self.cells] < 0.0026).astype(np.int32)


def configure(root):
    world = root.find("worldbody")
    for name, axis in zip(TIP_NAMES, TIP_AXES, strict=True):
        cap = world.find(f".//geom[@name='skin_r_{name}_distal']")
        cap.set("fromto", text(np.r_[np.zeros(3), 0.019 * axis]))
    holder = world.find("body[@name='tool_body1']")
    world.remove(holder)
    palm = world.find(".//body[@name='palm1']")
    palm.set("pos", text(-arms.ORIENT[1].T @ MOUNT))
    for g in palm.findall("geom"):
        palm.remove(g)
    mount = palm.find("body")
    mount.set("pos", text(MOUNT))
    mount.set(
        "quat",
        arms.quat(Rotation.from_euler("ZX", [90, 8.985], degrees=True).as_matrix()),
    )
    palm.append(holder.find("site"))


def build(dt):
    return arms.build(dt, dex=True, configure=configure)


def initialize(m, d, x, dex):
    d.qpos[hand.JOINTS] = x
    hand.set_grip(d.qpos)
    d.qpos[34:54] = PRESS
    mj.mj_kinematics(m, d)
    i = m.body("palm0").id
    d.qpos[54:61] = np.r_[d.xpos[i], d.xquat[i]]
    mjcf.kinematics(m, d)


def interpolate(t, knots):
    for p, q in zip(knots, knots[1:]):
        if t <= q[0]:
            a = np.array(p[1:])
            u = np.clip((t - p[0]) / (q[0] - p[0]), 0, 1)
            return a + (q[1:] - a) * (u * u * (3 - 2 * u))
    return np.array(knots[-1][1:])


def plan(m, hz, seconds, depth, hold, turn, radius):
    draw = [(0.0, -radius - 0.055, -0.012, 0.089)]
    press = [(0.0, 0.047, 0.0)]
    watch = np.full((round(seconds * hz), 2), -1, np.int32)
    time = np.arange(len(watch)) / hz
    for k in range(CUTS):
        u = START + CYCLE * k
        # Splay successive peels toward different parts of the scrap pile.
        spread = 0.25 * (0.0, 0.025, -0.025, 0.018, -0.018, 0.009, -0.009)[k]
        draw.extend(
            [
                (u, -radius, -0.013, max(depth, 0.062)),
                (u + 0.43, -radius, 0.009, depth),
                (u + 0.49, -radius, 0.012, depth),
                (u + 0.74, -radius - 0.011, 0.012 + spread, max(depth, 0.008)),
                (u + 0.95, -radius - 0.027, -0.008 + spread, max(depth, 0.078)),
                (u + 1.66, -radius - 0.027, -0.013, max(depth, 0.078)),
            ]
        )
        press.append((u - 0.12, hold, 0.0))
        watch[(time >= u - 0.62) & (time < u + 0.06), 0] = 0
        watch[(time >= u - 0.57) & (time < u - 0.22), 1] = 0
        if k + 1 < CUTS:
            press.extend(
                [
                    (u + 0.74, hold, 0.0),
                    (u + 1.51, hold, turn),
                    (u + 1.66, 0.059, turn),
                    (u + 2.45, 0.059, 0.0),
                ]
            )
        else:
            press.extend([(u + 0.80, hold, 0.0), (u + 1.40, 0.108, 0.0)])
    draw.append((SECONDS - 0.5, -0.174, 0.093, 0.135))

    # Angle the entire draw about the fruit, including the blade frame and
    # withdrawal. Leave room for the spare fruit near the front left edge.
    yaw = Rotation.from_euler("z", -14.0, degrees=True).as_matrix()
    knife_frame = yaw @ arms.ORIENT[0]

    # Carry the loaded press a little further along the board on each turn.
    # Only the two wrist references move. Slip remains a contact outcome.
    stride = np.array([0.009, -0.0025, 0.0])

    def advance(t):
        phase = (np.asarray(t) - START - 0.74) / CYCLE
        cycle = np.floor(phase)
        u = np.clip((phase - cycle) * CYCLE / 0.77, 0, 1)
        return np.clip(cycle + u * u * (3 - 2 * u), 0, CUTS - 1)

    def path(t):
        z, theta = interpolate(t, press)
        retreat = interpolate(
            t, [(START + (CUTS - 1) * CYCLE + 1.25, 0.0), (SECONDS - 0.69, 1.0)]
        )[0]
        # Pivot the press around its off-centre load, then clear the board.
        # Only the arm reference moves. Friction determines the actual turn.
        target = np.array(
            [
                yaw @ interpolate(t, draw),
                [
                    -0.003 + 0.00445 * (theta / 70.0) + 0.101 * retreat,
                    -0.0058 * (theta / 70.0),
                    z,
                ],
            ]
        )
        target[:, :2] += PLACEMENT[0, :2] + advance(t) * stride[:2]
        return target, (
            knife_frame,
            Rotation.from_euler("z", theta - 26.0, degrees=True).as_matrix()
            @ arms.ORIENT[1],
        )

    x, gain = arms.tracking(m, hz, seconds, path)
    return x, gain, watch, advance(time)[:, None] * stride
