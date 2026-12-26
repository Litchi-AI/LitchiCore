"""Elastoplastic hookup wire: a chain of capsule links in the workcell model, stepped by ``dynamics.Dynamics``.

Each link is a capsule body joined to the previous one by a ball joint at their shared node. The joint moment is
the discrete stiffness of the cross-section (stranded copper core plus PVC jacket) over the node's arc length times
the joint's turn from its plastic rest orientation: bending EI and twisting GJ about the link (``WireSet``).
Plasticity is a return map on that rest orientation: the elastic bending angle of a joint is capped at the angle
where its moment reaches the strands' fully plastic moment, so a bent wire keeps its shape and springs back by the
elastic part only. The built shape is the stress-free rest shape (or, with a pre-camber, the shape the wire takes
under its own weight). Inter-strand friction is a damping at each joint from the material's loss factor.
"""
from __future__ import annotations

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


def vec(values) -> str:
    return " ".join(f"{float(x):.9g}" for x in values)


def qexp(v):
    """Unit quaternions (w, x, y, z) of rotation vectors (rows)."""
    angle = np.linalg.norm(v, axis=-1, keepdims=True)
    k = np.where(angle > 1e-12, np.sin(angle / 2) / np.maximum(angle, 1e-12), 0.5)
    return np.concatenate([np.cos(angle / 2), v * k], -1)


def matrix_quat(r: np.ndarray) -> np.ndarray:
    """(w, x, y, z) of a rotation matrix (MJCF order)."""
    return Rotation.from_matrix(np.asarray(r, float).reshape(3, 3)).as_quat(scalar_first=True)


@dataclass(frozen=True)
class Section:
    """Per-metre properties of one wire cross-section."""
    mu: float          # kg/m
    ei: float          # N m^2
    gj: float          # N m^2, torsion
    mp: float          # N m, fully plastic bending moment
    radius: float      # m, contact radius
    friction: float


def sections(mat: dict) -> dict[str, Section]:
    """Bare and jacketed sections of a stranded conductor (strands bend independently: EI and Mp add per strand)."""
    cu, pvc = mat["copper"], mat["jacket"]
    n, d = int(mat["strands"]), float(mat["strand_diameter"])
    a_cu = n * np.pi * d * d / 4
    ei_cu = n * float(cu["young"]) * np.pi * d ** 4 / 64
    gj_cu = n * float(cu["young"]) / (2 * (1 + float(cu["poisson"]))) * np.pi * d ** 4 / 32
    mp_cu = n * float(cu["yield"]) * d ** 3 / 6
    od, core = float(pvc["outer_diameter"]), float(mat["bundle_diameter"])
    a_pvc = np.pi * (od * od - core * core) / 4
    ei_pvc = float(pvc["young"]) * np.pi * (od ** 4 - core ** 4) / 64
    gj_pvc = float(pvc["young"]) / (2 * (1 + float(pvc["poisson"]))) * np.pi * (od ** 4 - core ** 4) / 32
    rho_cu = float(cu["density"])
    return {
        "bare": Section(rho_cu * a_cu, ei_cu, gj_cu, mp_cu, core / 2, float(mat["friction_bare"])),
        "jacket": Section(rho_cu * a_cu + float(pvc["density"]) * a_pvc, ei_cu + ei_pvc, gj_cu + gj_pvc, mp_cu,
                          od / 2, float(mat["friction_jacket"])),
    }


def resample(points, strip: float, link_jacket: float, link_bare: float):
    """Nodes along a polyline (root first): jacketed links up to the strip point, then short bare links."""
    p = np.asarray(points, float)
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    length = s[-1]
    cut = length - strip
    n_j = max(1, int(round(cut / link_jacket)))
    n_b = max(1, int(round(strip / link_bare)))
    u = np.r_[np.linspace(0.0, cut, n_j + 1), np.linspace(cut, length, n_b + 1)[1:]]
    nodes = np.stack([np.interp(u, s, p[:, k]) for k in range(3)], -1)
    kinds = ["jacket"] * n_j + ["bare"] * n_b
    return nodes, kinds


def joint_stiffness(lengths, kinds, sec, prop: str = "ei") -> np.ndarray:
    """Stiffness (N m/rad) of the ball joint at each node, bending (``ei``) or twisting (``gj``): the curvature over
    half of each adjacent link (the first joint is the clamp)."""
    k = []
    for i, kind in enumerate(kinds):
        prev = kinds[i - 1] if i else kind
        prev_l = lengths[i - 1] if i else lengths[i]
        k.append(1.0 / (0.5 * prev_l / getattr(sec[prev], prop) + 0.5 * lengths[i] / getattr(sec[kind], prop)))
    return np.asarray(k)


def gravity_turns(nodes, kinds, sec, g: float = 9.81) -> np.ndarray:
    """Small-deflection turn (world rotation vector, rad) of every joint of the chain, clamped at its first node,
    under the chain's own weight: the moment of the links beyond the joint over its (isotropic) stiffness."""
    nodes = np.asarray(nodes, float)
    lengths = np.linalg.norm(np.diff(nodes, axis=0), axis=1)
    k = joint_stiffness(lengths, kinds, sec)
    centres = 0.5 * (nodes[:-1] + nodes[1:])
    force = np.zeros_like(centres)
    force[:, 2] = -g * np.array([sec[kind].mu for kind in kinds]) * lengths
    return np.array([np.cross(centres[i:] - nodes[i], force[i:]).sum(0) / k[i] for i in range(len(kinds))])


class Wire:
    """One wire: nodes from the clamped root to the stripped tip. With ``camber`` the lead was formed with the
    pre-camber its own weight takes out again: it starts at rest along ``points`` (as a lead is bent to sit beside
    its post) with its springs' rest shape turned up by the weight's turns (``rest_quat``, set by ``bind``)."""

    def __init__(self, name: str, points, cfg: dict, mat: dict, up=(0.0, 0.0, 1.0), camber: bool = False):
        self.name = name
        self.sec = sections(mat)
        self.nodes, self.kinds = resample(points, float(cfg["strip"]), float(mat["link_jacket"]),
                                          float(mat["link_bare"]))
        self.n = len(self.kinds)
        self.lengths = np.linalg.norm(np.diff(self.nodes, axis=0), axis=1)
        # parallel-transported frames, x along each link
        frames = []
        x = self.nodes[1] - self.nodes[0]
        x /= np.linalg.norm(x)
        z = np.asarray(up, float) - np.dot(up, x) * x
        if np.linalg.norm(z) < 1e-6:
            z = np.cross(x, [0.0, 1.0, 0.0])
        z /= np.linalg.norm(z)
        frames.append(np.stack([x, np.cross(z, x), z], 1))
        for i in range(1, self.n):
            x1 = self.nodes[i + 1] - self.nodes[i]
            x1 /= np.linalg.norm(x1)
            r = frames[-1]
            axis = np.cross(r[:, 0], x1)
            sa, ca = np.linalg.norm(axis), np.dot(r[:, 0], x1)
            if sa > 1e-12:
                k = axis / sa
                K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
                rot = np.eye(3) + sa * K + (1 - ca) * K @ K
                r = rot @ r
            frames.append(r)
        self.frames = frames
        self.body_names = [f"{name}_{i}" for i in range(self.n)]
        self.rest_quat = None
        if camber:   # each joint's rest turned against its weight's turn, in the child link's frame
            turns = gravity_turns(self.nodes, self.kinds, self.sec)
            self.rest_quat = qexp(-np.einsum("nji,nj->ni", np.asarray(frames), turns))

    # ------------------------------------------------------------------ MJCF
    def add_to(self, world: ET.Element, *, contype: int, conaffinity: int):
        """Append the chain to the MJCF worldbody."""
        body_parent, prev_rot, prev_pos = world, np.eye(3), np.zeros(3)
        self.stiffness = joint_stiffness(self.lengths, self.kinds, self.sec)
        self.torsion = joint_stiffness(self.lengths, self.kinds, self.sec, "gj")
        self.theta_y = np.array([min(self.sec[k].mp, self.sec[self.kinds[i - 1] if i else k].mp) / self.stiffness[i]
                                 for i, k in enumerate(self.kinds)])
        for i, kind in enumerate(self.kinds):
            sec, l = self.sec[kind], self.lengths[i]
            r = self.frames[i]
            pos = prev_rot.T @ (self.nodes[i] - prev_pos)
            body = ET.SubElement(body_parent, "body", name=self.body_names[i], pos=vec(pos),
                                 quat=vec(matrix_quat(prev_rot.T @ r)))
            m = sec.mu * l
            ET.SubElement(body, "joint", name=f"{self.body_names[i]}_j", type="ball")
            ET.SubElement(body, "inertial", pos=vec([l / 2, 0, 0]), mass=f"{m:.9g}",
                          diaginertia=vec([m * sec.radius ** 2 / 2, m * (l * l / 12 + sec.radius ** 2 / 4),
                                           m * (l * l / 12 + sec.radius ** 2 / 4)]))
            # the jacket is cut square at the strip: its last capsule's round cap ends there instead of reaching a
            # radius (0.8 mm) over the bare strands
            end = l - sec.radius if i + 1 < len(self.kinds) and self.kinds[i + 1] != kind and l > 2 * sec.radius \
                and sec.radius > self.sec[self.kinds[i + 1]].radius else l
            geom = dict(name=f"{self.body_names[i]}_g", type="capsule", fromto=vec([0, 0, 0, end, 0, 0]),
                        size=f"{sec.radius:.9g}", contype=str(contype), conaffinity=str(conaffinity),
                        friction=vec([sec.friction, 0.005, 0.0001]), mass="0")
            ET.SubElement(body, "geom", **geom)
            body_parent, prev_rot, prev_pos = body, r, self.nodes[i]

    def add_excludes(self, contact: ET.Element, span: int = 3):
        """Links closer than ``span`` along the wire do not collide: their capsules overlap at the joints."""
        for i in range(self.n):
            for j in range(i + 2, min(self.n, i + span + 1)):
                ET.SubElement(contact, "exclude", body1=self.body_names[i], body2=self.body_names[j])

    # ------------------------------------------------------------------ runtime
    def bind(self, index):
        """Indices in the Newton model (``index``: a ``model.ModelIndex``)."""
        self.bodies = np.array([index.body[b] for b in self.body_names])
        self.joints = np.array([index.joint[f"{b}_j"] for b in self.body_names])
        self.qadr = index.q_start[self.joints][:, None] + np.arange(4)
        self.dofs = index.qd_start[self.joints][:, None] + np.arange(3)
        self.geoms = np.array([index.shape[f"{b}_g"] for b in self.body_names])

    def centerline(self, body_q: np.ndarray) -> np.ndarray:
        """World nodes root to tip (n + 1, 3) from Newton body poses (x, y, z, qx, qy, qz, qw)."""
        pos = body_q[self.bodies, :3]
        tip = pos[-1] + Rotation.from_quat(body_q[self.bodies[-1], 3:7]).apply([self.lengths[-1], 0.0, 0.0])
        return np.vstack([pos, tip])

    def frames_world(self, body_q: np.ndarray) -> np.ndarray:
        return Rotation.from_quat(body_q[self.bodies, 3:7]).as_matrix()

    def turn_deg(self, body_q: np.ndarray) -> float:
        """Signed turning of the tangent in the horizontal plane along the stripped part (the wrap angle)."""
        x = self.frames_world(body_q)[:, :, 0]
        start = self.kinds.index("bare")
        a = np.unwrap(np.arctan2(x[start - 1:, 1], x[start - 1:, 0]))
        return float(np.degrees(a[-1] - a[0]))


class WireSet:
    """The elastoplastic joint law of all wires, vectorised. ``rest`` holds each joint's plastic rest orientation
    (unit quaternions x, y, z, w, relative to the joint's parent frame, as Newton's ball coordinates are); the
    elastic turn is e = log(q rest^-1) in the parent frame, where Newton's ball velocities live."""

    def __init__(self, wires: list[Wire], index, mat: dict):
        self.wires = wires
        for w in wires:
            w.bind(index)
        self.qadr = np.concatenate([w.qadr for w in wires])
        self.dofs = np.concatenate([w.dofs for w in wires])
        self.theta_y = np.concatenate([w.theta_y for w in wires])
        self.k_bend = np.concatenate([w.stiffness for w in wires])
        self.k_twist = np.concatenate([w.torsion for w in wires])
        # hysteretic inter-strand loss: loss factor eta at the wire's fundamental (stiffness-proportional damping)
        c = float(mat["loss_factor"]) / (2 * np.pi * float(mat["reference_hz"]))
        self.d_bend, self.d_twist = c * self.k_bend, c * self.k_twist
        self.owner = np.concatenate([np.full(w.n, k) for k, w in enumerate(wires)])
        self.plastic_work = np.zeros(len(wires))
        self.rest = np.tile([0.0, 0.0, 0.0, 1.0], (len(self.qadr), 1))
        rows = 0
        for w in wires:
            if w.rest_quat is not None:     # (w, x, y, z) -> (x, y, z, w)
                self.rest[rows:rows + w.n] = np.asarray(w.rest_quat)[:, [1, 2, 3, 0]]
            rows += w.n

    def _turn(self, q: np.ndarray):
        """Elastic turn (parent frame) and each link's axis in its parent frame."""
        rq = Rotation.from_quat(q[self.qadr])
        e = (rq * Rotation.from_quat(self.rest).inv()).as_rotvec()
        axis = rq.apply([1.0, 0.0, 0.0])
        return e, axis, rq

    def joints(self, q: np.ndarray, pos_of: np.ndarray):
        """Ball-joint force elements for ``dynamics.Joints``: indices into the dynamic velocities, stiffness and
        damping tensors (bending about the link's normals, twisting about its axis) and the elastic turn."""
        e, a, _ = self._turn(q)
        aa = a[:, :, None] * a[:, None, :]
        bend = np.eye(3)[None] - aa
        k = self.k_bend[:, None, None] * bend + self.k_twist[:, None, None] * aa
        d = self.d_bend[:, None, None] * bend + self.d_twist[:, None, None] * aa
        return pos_of[self.dofs], k, d, e

    def update(self, q: np.ndarray):
        """Cap each joint's elastic bending angle at the fully plastic moment (perfect plasticity)."""
        e, a, rq = self._turn(q)
        twist = np.einsum("ni,ni->n", e, a)
        eb = e - twist[:, None] * a
        bend = np.linalg.norm(eb, axis=1)
        over = np.flatnonzero(bend > self.theta_y)
        if not len(over):
            return
        ty, b = self.theta_y[over], bend[over]
        np.add.at(self.plastic_work, self.owner[over], self.k_bend[over] * ty * (b - ty))
        e_new = twist[over, None] * a[over] + eb[over] * (ty / b)[:, None]
        self.rest[over] = (Rotation.from_rotvec(-e_new) * rq[over]).as_quat()
