"""Brittle shear criterion for the free foam toe, native offline reference.

Each closing stroke can release one convex fragment. The actual blade plane
and the opposed normal load determine whether and where it breaks. The
edge can be clipped again only after the shears reopen. This is an estimate
of successive short through-cuts, without bending or progressive tearing.
"""

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull

from litchisim.engine.backend import host_mjcf as mjcf
from .geometry import build


def vertices(m, id):
    # MuJoCo stores mesh vertices in principal axes. Return to the blank frame.
    index = m.geom_dataid[id]
    start = m.mesh_vertadr[index]
    count = m.mesh_vertnum[index]
    R = np.empty(9)
    mj.mju_quat2Mat(R, m.geom_quat[id])
    return m.mesh_vert[start : start + count] @ R.reshape(3, 3).T + m.geom_pos[id]


class Toe:
    def __init__(self, m, strength, shift):
        self.shift = shift
        self.strength = strength
        self.sole = m.body("insole").id
        self.pivot = m.body("snips").id
        self.tip = m.geom("foam_4").id
        self.blades = [m.geom(f"blade_{i}").id for i in range(2)]
        self.events = []
        self.chips = []
        self.snapshots = []
        self.planes = []
        self.hinge = m.joint("hinge").qposadr[0]
        self.hinge_v = m.joint("hinge").dofadr[0]
        self.blank = m.joint("blank").qposadr[0]
        self.blank_v = m.joint("blank").dofadr[0]
        self.latched = False
        self.set_geometry(vertices(m, self.tip))
        self.peak_shear = 0.0
        self.peak_load = 0.0
        self.initial = self.points.copy()

    def set_geometry(self, xyz):
        hull = ConvexHull(xyz)
        self.points = xyz[hull.vertices]
        self.edges = np.array(
            sorted(
                {
                    tuple(sorted((i, j)))
                    for face in ConvexHull(self.points).simplices
                    for i, j in zip(face, np.roll(face, 1))
                }
            )
        )

    def clip(self, m, d):
        # z of the actual snips frame is normal to both blade inner faces.
        R = d.xmat[self.sole].reshape(3, 3)
        T = d.xmat[self.pivot].reshape(3, 3)
        origin = R.T @ (d.xpos[self.pivot] - d.xpos[self.sole])
        axis = R.T @ T
        distance = (self.points - origin) @ axis[:, 2]
        keep = distance <= 0
        u, v = self.edges[keep[self.edges[:, 0]] != keep[self.edges[:, 1]]].T
        if len(u) < 3 or not np.all(keep[self.points[:, 0] < 0.101]):
            return
        ratios = distance[u] / (distance[u] - distance[v])
        cut = self.points[u] + (self.points[v] - self.points[u]) * ratios[:, None]
        local = (cut - origin) @ axis
        # A single bite can only split a chord fully between BOTH blade tips and pivot.
        hinge = d.qpos[m.joint("hinge").qposadr[0]]
        for theta in (0.0, hinge):
            reach = -local[:, 0] * np.sin(theta) + local[:, 1] * np.cos(theta)
            if reach.max() > 0.089 or reach.min() < 0.002:
                return
        section = ConvexHull(local[:, :2])
        cut = cut[section.vertices]
        return (
            section.volume,
            [np.vstack([self.points[mask], cut]) for mask in (keep, ~keep)],
            (origin, axis[:, 2]),
        )

    def update(self, m, d):
        if self.latched:
            if d.qpos[self.hinge] < 0.052 and d.qvel[self.hinge_v] < 0:
                self.latched = False
            return m, d
        # A contact frame points from geom1 to geom2. Sum only blade forces on the foam.
        contacts = d.contact
        force = np.zeros(2)
        scratch = np.empty(6)
        n = d.xmat[self.sole].reshape(3, 3)[:, 2]
        for i in np.flatnonzero((contacts.geom == self.tip).any(axis=1)):
            c = contacts[i]
            second = c.geom2 == self.tip
            blade = c.geom1 if second else c.geom2
            if blade not in self.blades:
                continue
            index = self.blades.index(blade)
            mjcf.contact_force(m, d, i, scratch)
            f = scratch[:3] @ c.frame.reshape(3, 3)
            force[index] += np.dot(f, n) * (1 if second else -1) * (2 * index - 1)
        load = min(force)
        # Ignore unloaded approach and separation. A fragment less than
        # 2 mm³ is below the supported resolution of the rigid-body inertia.
        if d.qpos[self.hinge] < 0.052 or load < 0.15 or d.qvel[self.hinge_v] <= 0:
            return m, d
        self.peak_load = max(self.peak_load, load)
        section = self.clip(m, d)
        if section is None:
            return m, d
        area, parts, plane = section
        stress = load / area
        self.peak_shear = max(self.peak_shear, stress)
        if stress < self.strength or ConvexHull(parts[1]).volume < 2.0e-9:
            return m, d
        self.latched = True
        self.chips.append(parts[1])
        self.set_geometry(parts[0])
        self.snapshots.append(self.points)
        new = build(m.opt.timestep, self.shift, [self.points, *self.chips])
        i = len(self.chips) - 1
        mass = new.body_mass[new.body(f"offcut_{i}").id]
        if abs(new.body_mass[self.sole] + mass - m.body_mass[self.sole]) >= 1e-8:
            raise RuntimeError("Mass changed when separating an offcut")
        origin, normal = plane
        # Save planes in the blank frame for independent contour reconstruction.
        self.planes.append(np.r_[normal, normal @ origin])
        self.events.append([d.time, area, load, mass, d.qpos[self.hinge]])
        state = mj.MjData(new)
        b, v = self.blank, self.blank_v
        state.qpos[: m.nq] = d.qpos
        state.qvel[: m.nv] = d.qvel
        state.qpos[m.nq :] = d.qpos[b : b + 7]
        state.qvel[m.nv :] = d.qvel[v : v + 6]
        # Small chips need a well-conditioned frame near their mass, not at
        # the distant original heel. Translate the spatial velocity as well.
        R = np.empty(9)
        mj.mju_quat2Mat(R, d.qpos[b + 3 : b + 7])
        offset = parts[1].mean(axis=0)
        state.qpos[m.nq : m.nq + 3] += R.reshape(3, 3) @ offset
        state.qvel[m.nv : m.nv + 3] += R.reshape(3, 3) @ np.cross(
            d.qvel[v + 3 : v + 6], offset
        )
        state.time = d.time
        mjcf.kinematics(new, state)
        return new, state
