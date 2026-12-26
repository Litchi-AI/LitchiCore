"""Reduced-order filled pouches with an elastic spine and a colliding film."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from .carton import CARTONS
from .garment import SECTIONS, folded_garment
from .pouch import PACKAGES


_WXYZ = [3, 0, 1, 2]
_XYZW = [1, 2, 3, 0]
# Effective fill mass (kg) and longitudinal bend stiffness (N m / rad).
_MATERIAL = {
    "coffee": (.095, .250),
    "snack": (.040, .098),
    "refill": (.080, .143),
    "mailer": (.063, .203),
    "poly_small": (.062, .118),
    "poly_large": (.079, .150),
}
_FILL_FRACTIONS = np.array([.045, .075, .14, .17, .18, .16, .12, .08, .03])
_MAILER_BEND = (1., .35, .57, 1., 1., 1., 1., .54, .40)
_MAILER_RANGE = ((0., 0.), (-.13, .49), (-.12, .39), (-.14, .19), (-.14, .19),
                 (-.14, .19), (-.14, .19), (-.23, .36), (-.27, .39))


def _vec(data):
    return " ".join(f"{float(v):.9g}" for v in np.ravel(data))


def _mesh_asset(asset, name, points):
    hull = ConvexHull(points)
    ET.SubElement(asset, "mesh", name=name, vertex=_vec(points[hull.vertices]))


def _add_garment_section(parent, equality, name, section, mass, dx, width, depth):
    part = f"{name}_textile_{section}"
    body = ET.SubElement(parent, "body", name=part)
    # Slip and lift of the garment relative to the enclosing film. The
    # compliant stops stand in for contact with the sealed sleeve.
    ET.SubElement(body, "joint", name=f"{part}_slip", type="slide", axis="1 0 0",
                  range="-.007 .007", stiffness="7", damping=".26", armature=".002",
                  solreflimit=".006 1")
    ET.SubElement(body, "joint", name=f"{part}_normal", type="slide", axis="0 0 1",
                  range="-.0019 .0019", stiffness="101", damping=".46", armature=".002",
                  solreflimit=".005 1")
    inertia = mass / 12. * np.array((width**2 + depth**2, dx**2 + depth**2, dx**2 + width**2))
    ET.SubElement(body, "inertial", pos=_vec((dx * .40, 0., 0.)), mass=str(mass), diaginertia=_vec(inertia))
    if section != SECTIONS[0]:
        ET.SubElement(equality, "joint", joint1=f"{part}_slip",
                      joint2=f"{name}_textile_{SECTIONS[0]}_slip",
                      polycoef="0 1 0 0 0", solref=".014 1")


def _add_pouch(world, deformable, equality, asset, name, package, origin):
    envelope = package.envelope
    length, width, depth = np.ptp(envelope.points, axis=0)
    mass, stiffness = _MATERIAL[package.product]
    loaded = PACKAGES[package.product].style == "poly"
    n = len(_FILL_FRACTIONS)
    segment = np.minimum((envelope.uv[:, 0] * n + 1e-5).astype(int), n - 1)
    dx = length / n

    body = ET.SubElement(world, "body", name=name, pos=_vec(origin))
    ET.SubElement(body, "freejoint", name=name)
    root = body
    names = [name]
    owners = np.empty(len(segment), dtype=object)
    local = envelope.points.copy()
    local[:, 0] -= dx * segment
    for i, fraction in enumerate(_FILL_FRACTIONS):
        if i:
            names.append(f"{name}_section_{i}")
            body = ET.SubElement(body, "body", name=names[-1], pos=_vec((dx, 0, 0)))
            # Adjacent sections can droop and twist independently under load.
            bend = stiffness * _MAILER_BEND[i] if loaded else stiffness
            bend_range = _MAILER_RANGE[i] if loaded else (-.34, .34)
            for mode, axis, spring, limits in (
                ("bend", "0 1 0", bend, bend_range),
                ("twist", "1 0 0", 1.7 * stiffness, (-.10, .10) if loaded else (-.15, .15)),
            ):
                ET.SubElement(body, "joint", name=f"{names[-1]}_{mode}",
                              axis=axis, stiffness=str(spring),
                              damping=str((.057 if loaded else .039) * np.sqrt(mass / .08) * (n - i) / n),
                              armature="1.5e-6" if loaded else "3e-7", range=_vec(limits))
        section = segment == i
        owners[section] = names[i]
        m = float(mass * fraction * (.28 if loaded else 1.))
        if loaded and not i:
            m += .002
        inertia = m / 12. * np.array((width**2 + depth**2, dx**2 + depth**2, dx**2 + width**2))
        ET.SubElement(body, "inertial", pos=_vec((dx / 2., 0, 0)),
                      mass=str(m), diaginertia=_vec(inertia))
        if loaded and i:
            for sign, side in ((-1, "left"), (1, "right")):
                wing_name = f"{names[i]}_flap_{side}"
                pivot = sign * width * .303
                wing = ET.SubElement(body, "body", name=wing_name, pos=_vec((0., pivot, 0.)))
                ET.SubElement(wing, "joint", name=wing_name, axis="1 0 0", stiffness=".0030",
                              damping=".00062", armature="1.2e-7", range="-.53 .53")
                ET.SubElement(wing, "inertial", pos=_vec((dx * .4, sign * width * .09, 0.)),
                              mass=".000085", diaginertia="5e-9 4e-9 6e-9")
                side_points = section & ((envelope.uv[:, 1] - .5) * sign > .315)
                local[side_points, 1] -= pivot
                owners[side_points] = wing_name
        if loaded and i in SECTIONS:
            fabric_mass = (.72 * mass - .002 - 16 * .000085) / len(SECTIONS)
            _add_garment_section(body, equality, name, i, fabric_mass, dx, width * .60, depth * .55)

    # The film's triangles deform with their nodes and participate in the
    # same contact solve that bends the pouch. The printed surface uses these vertices.
    film = ET.SubElement(deformable, "flex", name=name, dim="2", radius=".0009",
                         body=" ".join(owners), vertex=_vec(local),
                         element=" ".join(str(i) for i in envelope.faces.flat))
    ET.SubElement(film, "edge", damping=".004")
    # The supported film needs a short contact time constant on both sides
    # of the pair to keep it from sinking into the cradle while it waits.
    ET.SubElement(film, "contact", contype="1", conaffinity="7", condim="3",
                  friction=".55 .004 .0001", margin=".0025", solref=".003 1",
                  solimp=".93 .99 .0008", selfcollide="none")
    # A query-only reference for the thumb/index gap at the heat-sealed lip.
    # It adds no inertia and is excluded from contacts.
    lip = f"{name}_lip"
    _mesh_asset(asset, lip, envelope.points[segment == 0])
    ET.SubElement(root, "geom", name=lip, type="mesh", mesh=lip,
                  contype="0", conaffinity="0", mass="0")


def _add_carton(world, name, package, origin):
    spec = CARTONS[package.product]
    body = ET.SubElement(world, "body", name=name, pos=_vec(origin))
    ET.SubElement(body, "freejoint", name=name)
    ET.SubElement(body, "geom", name=name, type="box", pos=_vec((spec.length / 2, 0., 0.)),
                  size=_vec(.5 * np.array((spec.length, spec.width, spec.height))),
                  mass=str(spec.mass), contype="1", conaffinity="7")


class ParcelWorld:
    def __init__(self, sim, packages, fixtures, hand_parts, tool_pose, hand_poses):
        self.dt = float(sim["dt"])
        self.substeps = int(sim["substeps"])
        if self.dt <= 0 or self.substeps < 1:
            raise ValueError("positive dt and substeps are required")
        root = ET.Element("mujoco", model="filled_pouch_sorting")
        ET.SubElement(root, "compiler", autolimits="true", balanceinertia="true")
        option = ET.SubElement(root, "option", timestep=str(self.dt / self.substeps),
                               integrator="implicitfast", solver="Newton", iterations="50", cone="elliptic")
        ET.SubElement(option, "flag", multiccd="enable")
        default = ET.SubElement(root, "default")
        ET.SubElement(default, "geom", solref=".007 1", solimp=".92 .99 .001",
                      friction=".55 .004 .0001", margin=".0015")
        asset = ET.SubElement(root, "asset")
        world = ET.SubElement(root, "worldbody")
        equality = ET.SubElement(root, "equality")
        deformable = ET.SubElement(root, "deformable")
        ET.SubElement(world, "body", name="seal_driver", mocap="true")
        for part in fixtures:
            if part.collision:
                ET.SubElement(world, "geom", name=part.name, type="box", pos=_vec(part.center),
                              size=_vec(np.array(part.size) * .5),
                              quat=_vec(Rotation.from_euler("z", part.yaw).as_quat()[_WXYZ]),
                              contype="4", conaffinity="1", mass="0", margin=".0025", solref=".003 1")
        self.hand_names = []
        for name, _, points, _, _ in hand_parts:
            self.hand_names.append(name)
            _mesh_asset(asset, name, points)
            body = ET.SubElement(world, "body", name=name, mocap="true")
            ET.SubElement(body, "geom", name=name, type="mesh", mesh=name, contype="2",
                          conaffinity="1", mass="0", priority="1", friction=".9 .003 .0002")
        for i, (package, origin) in enumerate(packages):
            name = f"parcel_{i}"
            if package.product in CARTONS:
                _add_carton(world, name, package, origin)
            else:
                _add_pouch(world, deformable, equality, asset, name, package, origin)
            ET.SubElement(equality, "weld", name=f"grip_{name}", body1="seal_driver", body2=name,
                          relpose="0 0 0 1 0 0 0", active="false", torquescale=".55",
                          solref=".004 1.35", solimp=".997 .9998 .001")
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.hand_ids = {self.model.geom(name).id for name in self.hand_names}
        self.grasp_geoms = []
        self.carton_geoms = set()
        self.film_slices = {}
        self.garments = {}
        self.garment_nodes = {}
        self.garment_slip = {}
        self.flap_angles = {}
        for i, (package, _) in enumerate(packages):
            name = f"parcel_{i}"
            if package.product in CARTONS:
                geom = self.model.geom(name).id
                self.carton_geoms.add(geom)
            else:
                geom = self.model.geom(name + "_lip").id
                flex = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_FLEX, name)
                start, size = self.model.flex_vertadr[flex], self.model.flex_vertnum[flex]
                self.film_slices[i] = slice(start, start + size)
                spec = PACKAGES[package.product]
                if spec.style == "poly":
                    self._bind_garment(i, name, spec)
            self.grasp_geoms.append(geom)
        self.body_ids = [self.model.body(f"parcel_{i}").id for i in range(len(packages))]
        self.grips = [self.model.equality(f"grip_parcel_{i}").id for i in range(len(packages))]
        self.rest = [package.envelope.points for package, _ in packages]
        self.max_held_bend = np.zeros(len(packages))
        self.max_garment_shift = np.zeros(len(packages))
        self.max_flap_fold = np.zeros(len(packages))
        self.tips = [self.model.geom("wuji_r_" + s + "_tip_sensor_frame").id
                     for s in ("thumb", "index_finger")]
        self.held = None
        self.max_hand_penetration = 0.
        self.worst_hand_contact = None
        self.max_fixture_penetration = 0.
        self.max_tip_gap = 0.
        self.prev_p, self.prev_q = self._pose_arrays(tool_pose, hand_poses)
        self.data.mocap_pos[:] = self.prev_p
        self.data.mocap_quat[:] = self.prev_q[:, _WXYZ]
        mjcf.kinematics(self.model, self.data)

    def _bind_garment(self, index, name, spec):
        garment = folded_garment(spec)
        n = len(_FILL_FRACTIONS)
        section = np.clip((garment.points[:, 0] / spec.length * n).astype(int), SECTIONS[0], SECTIONS[-1])
        bodies = {i: self.model.body(f"{name}_textile_{i}").id for i in SECTIONS}
        ids = np.array([bodies[i] for i in section])
        local = garment.points.copy()
        local[:, 0] -= section * (spec.length / n)
        self.garments[index] = garment
        self.garment_nodes[index] = ids, local
        self.garment_slip[index] = [int(self.model.joint(f"{name}_textile_{i}_slip").qposadr[0])
                                    for i in SECTIONS]
        self.flap_angles[index] = [int(self.model.joint(f"{name}_section_{i}_flap_{side}").qposadr[0])
                                   for i in range(1, n) for side in ("left", "right")]

    def garment_points(self, index):
        ids, local = self.garment_nodes[index]
        rotation = self.data.xmat[ids].reshape(-1, 3, 3)
        return np.einsum("nij,nj->ni", rotation, local) + self.data.xpos[ids]

    @staticmethod
    def _pose_arrays(tool_pose, hand_poses):
        points, quaternions = zip(tool_pose, *hand_poses, strict=True)
        return np.asarray(points), np.asarray(quaternions)

    def body_pose(self, index):
        body = self.body_ids[index]
        return self.data.xpos[body].copy(), self.data.xquat[body][_XYZW]

    def points(self):
        return [self.points_at(i) for i in range(len(self.rest))]

    def points_at(self, index):
        if index in self.film_slices:
            return self.data.flexvert_xpos[self.film_slices[index]].copy()
        pos, quat = self.body_pose(index)
        return Rotation.from_quat(quat).apply(self.rest[index]) + pos

    def speed(self, index):
        # Bound the speeds of the seal and every moving cross-section.
        bodies = (np.unique(self.model.flex_vertbodyid[self.film_slices[index]])
                  if index in self.film_slices else [self.body_ids[index]])
        if index in self.garment_nodes:
            bodies = np.r_[bodies, np.unique(self.garment_nodes[index][0])]
        velocity = np.empty(6)
        speed = 0.
        mujoco.mj_comPos(self.model, self.data)
        mujoco.mj_comVel(self.model, self.data)
        for body in bodies:
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, body, velocity, 0)
            speed = max(speed, np.linalg.norm(velocity[3:]))
        return speed

    def close(self, index):
        nearest = np.empty((2, 6))
        geom = self.grasp_geoms[index]
        gaps = [mujoco.mj_geomDistance(self.model, self.data, tip, geom, .06, nearest[i])
                for i, tip in enumerate(self.tips)]
        if max(gaps) > .010 or min(gaps) < -.0025:
            raise RuntimeError(f"grasp failed: thumb/index clearances {np.round(gaps, 4)} m")
        self.max_tip_gap = max(self.max_tip_gap, max(gaps))
        p, q = self.body_pose(index)
        if geom in self.carton_geoms:
            witness = Rotation.from_quat(q).inv().apply(nearest[:, 3:] - p)
            height = self.rest[index][:, 2].max()
            if not np.allclose(witness[:, 2], (-height, height), atol=.003):
                raise RuntimeError(f"carton grasp is off its opposing faces: {witness[:, 2].round(4)} m")
        driver = Rotation.from_quat(self.prev_q[0]).inv()
        weld = self.grips[index]
        self.model.eq_data[weld, 3:6] = driver.apply(p - self.prev_p[0])
        self.model.eq_data[weld, 6:10] = (driver * Rotation.from_quat(q)).as_quat()[_WXYZ]
        self.data.eq_active[weld] = True
        self.held = index

    def release(self, index):
        self.data.eq_active[self.grips[index]] = False
        self.held = None

    def _check_contacts(self):
        contacts = self.data.contact
        for index in np.flatnonzero(contacts.dist < 0.):
            contact = contacts[index]
            g1, g2 = contact.geom
            if max(contact.flex) < 0 and g1 not in self.carton_geoms and g2 not in self.carton_geoms:
                continue
            penetration = -float(contact.dist)
            if g1 in self.hand_ids or g2 in self.hand_ids:
                if penetration > self.max_hand_penetration:
                    self.max_hand_penetration = penetration
                    hand = g1 if g1 in self.hand_ids else g2
                    parcel = g2 if hand == g1 else g1
                    if parcel >= 0:
                        name = self.model.geom(parcel).name
                    else:
                        name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_FLEX, max(contact.flex))
                    self.worst_hand_contact = self.data.time, self.model.geom(hand).name, name
            else:
                self.max_fixture_penetration = max(self.max_fixture_penetration, penetration)

    def step(self, tool_pose, hand_poses):
        end_p, end_q = self._pose_arrays(tool_pose, hand_poses)
        # Normalize the sign before nlerp so rotations interpolate continuously.
        invert = np.einsum("ij,ij->i", self.prev_q, end_q) < 0.
        end_q[invert] *= -1.
        for sub in range(1, self.substeps + 1):
            t = sub / self.substeps
            self.data.mocap_pos[:] = (1. - t) * self.prev_p + t * end_p
            q = (1. - t) * self.prev_q + t * end_q
            self.data.mocap_quat[:] = q[:, _WXYZ] / np.linalg.norm(q, axis=1, keepdims=True)
            mjcf.advance(self.model, self.data)
            self._check_contacts()
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_flex(self.model, self.data)
        self.prev_p, self.prev_q = end_p, end_q
        if self.held in self.film_slices:
            index = self.held
            pos, quat = self.body_pose(index)
            skin = self.data.flexvert_xpos[self.film_slices[index]]
            delta = Rotation.from_quat(quat).inv().apply(skin - pos) - self.rest[index]
            self.max_held_bend[index] = max(self.max_held_bend[index], np.abs(delta[:, 2]).max())
            if index in self.garment_slip:
                slip = np.abs(self.data.qpos[self.garment_slip[index]]).max()
                fold = np.abs(self.data.qpos[self.flap_angles[index]]).max()
                self.max_garment_shift[index] = max(self.max_garment_shift[index], slip)
                self.max_flap_fold[index] = max(self.max_flap_fold[index], fold)
