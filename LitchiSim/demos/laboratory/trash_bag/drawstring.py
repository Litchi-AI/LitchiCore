"""Offline motor-driven pinching of the two exposed drawstring loops.

The folded ends are independent rigid knots. A reduced stretch and bend
model connects each knot to the hem. No constraint targets either hand.
"""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
import trimesh
from scipy.interpolate import CubicSpline

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot import panda_sharpa_pair as pair
from litchisim.engine.robot import sharpa_wave

from . import dual_arm, shot
from .hem import RouteB, solve_lambda

RADIUS = 0.004
MASS = 0.00095
LOAD_MASS = 0.063  # kg, effective vertical inertia of the loaded bag
LOAD_STIFFNESS = 14.0  # N/m, resistance of the draped film
LOAD_DAMPING = 4.0  # N s/m
BRANCH_STIFFNESS = 22.0  # N/m per leg
FOLD_STIFFNESS = 16.0  # N/m
FOLD_LENGTH = 0.025  # m
FOLD_OUT, FOLD_DOWN = 0.034, 0.0254  # unloaded fold offset from the lips, m
KNOT_DRAG = 0.05  # N s/m
DIGITS = ("thumb", "index")
KNOTS = ("knotL", "knotR")


def workcell(route, grab):
    def decorate(xml):
        world = xml.find("worldbody")
        # Align rounded contact pads with the opposing distal visual surfaces
        # at an 8 mm gap. Preserve the proximal shaft capsules.
        for side, sign in zip(pair.SIDES, (1, -1), strict=True):
            for finger, pos in (
                ("thumb", (0.02618789, -0.00403125, sign * 0.00201310)),
                ("index", (0.02011559, -0.0004068, -sign * 0.00032554)),
            ):
                g = world.find(f".//geom[@name='{side}_{finger}_DP_pad']")
                g.set("pos", sharpa_wave.text(pos))
                g.set("size", ".006")
        # Conservative bin envelope. The arms stay outside the upper rim.
        ET.SubElement(
            world,
            "geom",
            type="cylinder",
            name="bin",
            size=".147 .21",
            pos=sharpa_wave.text(np.array(shot.BIN_C) + [0, 0, 0.21]),
            contype="0",
            conaffinity="7",
        )
        for key, name in zip("LR", KNOTS, strict=True):
            b = ET.SubElement(
                world, "body", name=name, pos=sharpa_wave.text(route.pinch(key, grab))
            )
            ET.SubElement(b, "freejoint")
            ET.SubElement(
                b,
                "geom",
                type="sphere",
                size=str(RADIUS),
                name=name,
                mass=str(MASS),
                contype="4",
                conaffinity="3",
                friction="1.65 .004 .0005",
                condim="6",
                solimp=".97 .995 .0004",
                solref=".003 1",
                priority="3",
            )

    model, parts, hands, speeds = pair.assemble(dual_arm.BASES, shot.BIN_C[2], decorate)
    bead = trimesh.creation.icosphere(subdivisions=3, radius=RADIUS)
    for name in KNOTS:
        parts.append(pair.Part(model.body(name).id, bead.vertices, bead.faces, "Knot"))
    return model, parts, hands, speeds


def plan_joints(model, hands, route, grab, compression):
    """Retarget the reference with symmetrically closing pad centers."""
    data = mj.MjData(model)
    nominal = sharpa_wave.GRASP.copy()
    nominal[5] += 0.07
    closed = nominal.copy()
    closed[5] += compression
    data.qpos[:58] = np.r_[dual_arm.START[0], nominal, dual_arm.START[1], nominal]
    mjcf.kinematics(model, data)
    contacts = [pair.contact_frame(model, data, hands, side) for side in range(2)]
    samples = []
    for frame in route.plan["frames"]:
        elapsed = frame - grab
        blend = shot.mj((elapsed + 21) / 21)
        fingers = dual_arm.OPEN + blend * (closed - dual_arm.OPEN)
        for side, key in enumerate("LR"):
            data.qpos[7 + 29 * side : 29 + 29 * side] = fingers
            mjcf.kinematics(model, data)
            flange = data.body(f"a{side}_panda_link8")
            midpoint = np.mean(
                [
                    data.geom(f"{pair.SIDES[side]}_{digit}_DP_pad").xpos
                    for digit in DIGITS
                ],
                axis=0,
            )
            offset = (midpoint - flange.xpos) @ flange.xmat.reshape(3, 3)
            contact = contacts[side]
            p, r = dual_arm._target(route.pinch(key, frame), elapsed, side, contact)
            pair.solve_wrist(model, data, side, p - r @ (offset - contact[0]), r)
        samples.append(data.qpos[:58].copy())
    return CubicSpline(np.arange(len(samples)) / shot.FPS, samples, bc_type="clamped")


def cord_load(lips, rest, position, velocity):
    """Two tension-only branches and a soft fold attached to the hem lips.

    The fold favors a small outward offset while slack. Its restoring
    force decays with extension. Coordinates and coefficients are SI.
    """
    delta = lips - position[:, None, :]
    length = np.linalg.norm(delta, axis=2)
    tension = BRANCH_STIFFNESS * np.maximum(0.0, length - rest[:, None])
    force = np.sum(delta * (tension / np.maximum(length, 1.0e-8))[:, :, None], axis=1)
    offset = np.array([[-FOLD_OUT, 0.0, -FOLD_DOWN], [FOLD_OUT, 0.0, -FOLD_DOWN]])
    error = position - (lips.mean(axis=1) + offset)
    fold = FOLD_STIFFNESS * error / (1.0 + (error**2).sum(axis=1, keepdims=True) / FOLD_LENGTH**2)
    return force - fold - KNOT_DRAG * velocity


def simulate(plan, grab, compression=0.05, verify=True):
    """Integrate 58 motors and two free knots. Feed their measured paths to VBD."""
    route = RouteB(plan)
    m, parts, hands, speeds = workcell(route, grab)
    controller = pair.Servo(m, speeds)
    reference = plan_joints(m, hands, route, grab, compression)
    controller.reset(reference(0.0))
    d = controller.data
    step = m.opt.timestep
    ticks = round(1 / (shot.FPS * step))
    if not np.isclose(ticks * step * shot.FPS, 1.0):
        raise ValueError("a video frame must span an integer number of motor steps")
    stride = round(1 / (shot.VIDEO_FPS * step))
    if not np.isclose(stride * step * shot.VIDEO_FPS, 1.0):
        raise ValueError("a film frame must span an integer number of motor steps")

    bodies = [m.body(name).id for name in KNOTS]
    bin_id = m.geom("bin").id
    pads = np.array(
        [
            [m.geom(f"{side}_{digit}_DP_pad").id for digit in DIGITS]
            for side in pair.SIDES
        ]
    )
    pairs = {
        frozenset((m.geom(name).id, pad)): (i, j)
        for i, name in enumerate(KNOTS)
        for j, pad in enumerate(pads[i])
    }
    dofs = np.array([m.body_dofadr[b] for b in bodies])[:, None] + np.arange(3)
    xyz = np.array([m.jnt_qposadr[m.body_jntadr[b]] for b in bodies])[
        :, None
    ] + np.arange(3)
    q, transforms, forces, normals, slip = [], [], [], [], []
    hem, max_indent, min_grip, bin_contacts = 0.0, 0.0, np.inf, 0
    wrench = np.zeros(6)
    pressure = np.zeros((2, 2))
    force = np.zeros((2, 3))
    measured, rises = [], []
    rise = rise_velocity = 0.0
    tick, film = 0, [d.qpos.copy()]
    for frame in plan["frames"]:
        mjcf.evaluate(m, d)
        pos = d.qpos[xyz]
        lift = rise
        rises.append(lift)
        # Update the channel state from the current knots before the next
        # motor interval. VBD later applies the route's usual smooth filter.
        if frame >= grab:
            hem = np.mean(
                [
                    solve_lambda(key, point, lift, route.gaps, hem)
                    for key, point in zip("LR", pos, strict=True)
                ]
            )
        channel = [
            route.geometry(key, hem, point, lift)
            for key, point in zip("LR", pos, strict=True)
        ]
        lips = np.array([[g["lipA"], g["lipB"]] for g in channel])
        rest = np.array([(shot.STRING_L0 - g["H"]) * 0.5 for g in channel])
        matrix = np.tile(np.eye(4), (m.nbody, 1, 1))
        matrix[:, :3, :3] = d.xmat.reshape(-1, 3, 3)
        matrix[:, :3, 3] = d.xpos
        transforms.append(matrix)
        q.append(d.qpos[:58].copy())
        measured.append(pos)
        normals.append(pressure.copy())
        forces.append(force)
        slip.append(np.linalg.norm(pos - d.geom_xpos[pads].mean(axis=1), axis=1))
        if frame == plan["frames"][-1]:
            break
        for _ in range(ticks):
            t = d.time + step
            force = cord_load(lips, rest, d.qpos[xyz], d.qvel[dofs])
            # Equal and opposite drawstring reactions lift the reduced load.
            # A unilateral support at zero represents the base of the bin.
            resistance = (
                LOAD_MASS * 9.81 + LOAD_STIFFNESS * rise + LOAD_DAMPING * rise_velocity
            )
            rise_velocity += step * (-force[:, 2].sum() - resistance) / LOAD_MASS
            previous = rise
            rise = max(0.0, rise + rise_velocity * step)
            if rise == 0.0:
                rise_velocity = 0.0
            lips[:, :, 2] += rise - previous
            d.qfrc_applied[dofs] = force
            controller.step(reference(t), reference(t, 1))
            tick += 1
            if tick % stride == 0:
                film.append(d.qpos.copy())
            pressure.fill(0.0)
            for i, c in enumerate(d.contact):
                match = pairs.get(frozenset(c.geom))
                if match is not None:
                    mjcf.contact_force(m, d, i, wrench)
                    pressure[match] += wrench[0]
                    max_indent = max(max_indent, -c.dist)
                if bin_id in c.geom:
                    bin_contacts += 1
            if frame >= grab:
                min_grip = min(min_grip, pressure.min())
    q = np.asarray(q)
    measured = np.asarray(measured)
    for i, key in enumerate("LR"):
        plan["sides"][key]["pinch"] = measured[:, i].tolist()
    limit = m.jnt_range[:58]
    summary = dict(
        model="two torque-controlled Panda/Sharpa arms and frictional free knots",
        **controller.report(),
        knot_mass_kg=MASS,
        knot_diameter_mm=2000 * RADIUS,
        minimum_limit_margin_rad=float(
            np.minimum(q - limit[:, 0], limit[:, 1] - q).min()
        ),
        minimum_pad_normal_n=float(min_grip),
        max_pad_compression_mm=float(1000 * max_indent),
        peak_cord_load_n=np.max(np.linalg.norm(forces, axis=2), axis=0).tolist(),
        max_held_offset_mm=float(1000 * np.max(slip[grab - 1 :])),
        bin_contacts=bin_contacts,
        final_channel_state=float(hem),
        final_rise_mm=float(1000 * rise),
        effective_load_mass_kg=LOAD_MASS,
    )
    if verify and (
        min_grip < 0.05
        or max_indent > 0.00075
        or bin_contacts
        or hem < 1.9
        or summary["minimum_limit_margin_rad"] < 0
        or summary["peak_speed_fraction"] > 1.0
        or summary["max_held_offset_mm"] > 1.5
        or rise < 0.03
    ):
        raise RuntimeError(f"lost a drawstring or violated workcell limits: {summary}")
    plan["arms"] = {
        "parts": parts,
        "transforms": np.array(transforms),
        "report": summary,
        "joints": q,
        "model": m,
        "measurements": {
            "loop_lift_m": np.array(rises),
            "film_qpos": np.array(film),
            "robot_q": q,
            "knot_xyz": measured,
            "pad_normal_n": np.array(normals),
            "cord_load_n": np.array(forces),
        },
    }
    return plan
