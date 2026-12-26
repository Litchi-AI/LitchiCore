"""Implicit contact dynamics of the compliant parts of a Newton model.

The model is a Newton ``Model`` (built from the cell's MJCF by ``newton.ModelBuilder.add_mjcf``). A subset of its
joint degrees of freedom is dynamic (the leads' ball joints, the tweezers' leaf hinges, the arms and the pinching
fingers under their servos); every other joint is posed (it follows its reference exactly; the fixture is static).
Each step is one backward-Euler step of the dynamic joints, solved as the minimum of an incremental potential over
their velocities v (Newton's method with a backtracking line search):

    E(v) = 1/2 (v - v0)^T M (v - v0) + h/2 v^T D v - h tau^T v        inertia, damping, gravity and applied torques
         + springs(q + h v)                                            joint springs (the bending law: ``WireSet``)
         + sum_c 1/2 k_c [-(d_c + h u_n,c)]_+^2                         contact: compliant normal, no tension
         + sum_c mu_c lambda_c F0(|h u_t,c|)                           Coulomb friction, smoothed below eps_v (IPC)
         + joint limits (stiff one-sided springs) + joint Coulomb friction (smoothed below eps_w)
         + clipped PD servos with feed-forward (torque-limited position control)

with M the joints' generalized mass matrix (J^T diag(m, I) J over the links, J from ``newton.eval_jacobian``),
contact points, normals and signed distances from ``newton.CollisionPipeline`` and the contact Jacobians from
``newton.eval_jacobian``. Contact normal
and tangent rows are linearized at the start of the step. The reaction of prescribed joint accelerations on the
dynamic joints (-M_dk qdd_k) is included; velocity-product (Coriolis, centrifugal) terms are not (bounded by
``velocity_force_bound``: the largest m |v| |w| of a dynamic body, logged). The dynamic hinges and slides carry the
model's joint armature (reflected rotor inertia), damping, Coulomb friction and limits as imported by Newton.
Ball-joint velocities are angular velocities in the joint's parent frame (Newton's convention): q <- exp(h w) q.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from pathlib import Path
import time

import numpy as np
import scipy
import warp as wp
from scipy.linalg import cho_factor, cho_solve, LinAlgError
from scipy.spatial.transform import Rotation

import newton

BALL, REVOLUTE, PRISMATIC = int(newton.JointType.BALL), int(newton.JointType.REVOLUTE), int(newton.JointType.PRISMATIC)


def one_blas_thread() -> None:
    """Run numpy's and scipy's bundled OpenBLAS on one thread. The step's dense blocks are small, so threads do not
    help, and BLAS rounding depends on its thread count: with it fixed a run is bit-identical whatever
    OPENBLAS_NUM_THREADS the shell sets."""
    for pkg in (np, scipy):
        for path in (Path(pkg.__file__).parents[1] / f"{pkg.__name__}.libs").glob("*openblas*"):
            lib = ctypes.CDLL(str(path))      # the copy the package already loaded
            for name in ("scipy_openblas_set_num_threads64_", "scipy_openblas_set_num_threads",
                         "openblas_set_num_threads64_", "openblas_set_num_threads"):
                if hasattr(lib, name):
                    getattr(lib, name)(1)
                    break


one_blas_thread()


def skew_cross(cols: np.ndarray, r: np.ndarray) -> np.ndarray:
    """cols (n, 3, m) angular Jacobian columns, r (n, 3): the columns of w x r."""
    return np.cross(cols.transpose(0, 2, 1), r[:, None, :]).transpose(0, 2, 1)


def tangent_basis(n: np.ndarray) -> np.ndarray:
    """(k, 2, 3) orthonormal tangents of unit normals n (k, 3)."""
    a = np.where(np.abs(n[:, :1]) < 0.9, np.array([[1.0, 0.0, 0.0]]), np.array([[0.0, 1.0, 0.0]]))
    t1 = np.cross(n, a)
    t1 /= np.linalg.norm(t1, axis=1, keepdims=True)
    return np.stack([t1, np.cross(n, t1)], 1)


@dataclass
class Joints:
    """Per-step joint force elements in dynamic-velocity indices (positions into v)."""
    # ball springs and dampers: (n, 3) indices, (n, 3, 3) stiffness and damping, (n, 3) elastic turn
    ball_idx: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), int))
    ball_k: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))
    ball_d: np.ndarray = field(default_factory=lambda: np.zeros((0, 3, 3)))
    ball_e: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    # scalar springs, dampers and applied torques
    idx: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    k: np.ndarray = field(default_factory=lambda: np.zeros(0))
    d: np.ndarray = field(default_factory=lambda: np.zeros(0))
    e: np.ndarray = field(default_factory=lambda: np.zeros(0))
    tau: np.ndarray = field(default_factory=lambda: np.zeros(0))
    # one-sided limits: q in [lo, hi] with stiffness k_lim
    lim_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    lim_q: np.ndarray = field(default_factory=lambda: np.zeros(0))
    lim_lo: np.ndarray = field(default_factory=lambda: np.zeros(0))
    lim_hi: np.ndarray = field(default_factory=lambda: np.zeros(0))
    lim_k: float = 0.0
    # torque-limited PD servos with feed-forward: tau = clip(kp (q_ref - q') - kv (v' - v_ref) + ff, -f, f)
    servo_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    servo_q: np.ndarray = field(default_factory=lambda: np.zeros(0))
    servo_ref: np.ndarray = field(default_factory=lambda: np.zeros(0))
    servo_vref: np.ndarray = field(default_factory=lambda: np.zeros(0))
    servo_kp: np.ndarray = field(default_factory=lambda: np.zeros(0))
    servo_kv: np.ndarray = field(default_factory=lambda: np.zeros(0))
    servo_f: np.ndarray = field(default_factory=lambda: np.zeros(0))
    servo_ff: np.ndarray | None = None
    # Coulomb joint friction torques (smoothed below eps_w)
    fric_idx: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    fric_f: np.ndarray = field(default_factory=lambda: np.zeros(0))


class Dynamics:
    def __init__(self, model: newton.Model, dynamic_dofs, pairs: np.ndarray, shape_stiffness: np.ndarray, *,
                 eps_v: float, gap: float, limit_stiffness: float, eps_w: float = 1e-2, mass_every: int = 1,
                 collide_every: int = 1, max_contacts: int = 4096):
        self.model = model
        self.device = model.device
        self.D = np.asarray(sorted(dynamic_dofs), int)
        self.nD = len(self.D)
        self.pos_of = np.full(model.joint_dof_count, -1)
        self.pos_of[self.D] = np.arange(self.nD)
        self.eps_v, self.eps_w, self.limit_k = float(eps_v), float(eps_w), float(limit_stiffness)
        self.mass_every, self.steps, self._mass = max(int(mass_every), 1), 0, {}
        self.collide_every, self._raw = max(int(collide_every), 1), None
        self.q = model.joint_q.numpy().astype(np.float64)
        self.qd = np.zeros(model.joint_dof_count)
        self.qdd = np.zeros(model.joint_dof_count)       # prescribed accelerations of the posed joints
        jt = model.joint_type.numpy()
        q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        self.q_start, self.qd_start = q_start, qd_start
        dof_joint = np.repeat(np.arange(model.joint_count), np.diff(qd_start))
        dyn_joints = np.unique(dof_joint[self.D])
        for j in dyn_joints:
            dofs = np.arange(qd_start[j], qd_start[j + 1])
            if not np.all(self.pos_of[dofs] >= 0) or jt[j] not in (BALL, REVOLUTE, PRISMATIC):
                raise ValueError(f"joint {j} (type {jt[j]}) must be wholly dynamic and a ball, hinge or slide")
        self.ball_joints = dyn_joints[jt[dyn_joints] == BALL]
        self.scalar_joints = dyn_joints[jt[dyn_joints] != BALL]
        # the model's per-dof joint properties of the dynamic hinges and slides
        sd = qd_start[self.scalar_joints]
        self.sc_pos, self.sc_coord = self.pos_of[sd], q_start[self.scalar_joints]
        self.sc_armature = model.joint_armature.numpy()[sd].astype(np.float64)
        self.sc_damping = model.joint_damping.numpy()[sd].astype(np.float64)
        self.sc_friction = model.joint_friction.numpy()[sd].astype(np.float64)
        lo, hi = model.joint_limit_lower.numpy()[sd], model.joint_limit_upper.numpy()[sd]
        self.sc_limited = (lo > -1e5) & (hi < 1e5)
        self.sc_lo, self.sc_hi = lo.astype(np.float64), hi.astype(np.float64)
        # articulations: body -> (articulation, link row); dof columns per articulation
        art_start = model.articulation_start.numpy()
        child = model.joint_child.numpy()
        self.body_art = np.full(model.body_count, -1)
        self.body_link = np.full(model.body_count, -1)
        self.arts = []
        for a in range(model.articulation_count):
            j0, j1 = art_start[a], art_start[a + 1]
            self.body_art[child[j0:j1]] = a
            self.body_link[child[j0:j1]] = np.arange(j1 - j0)
            off, nd = qd_start[j0], qd_start[j1] - qd_start[j0]
            cols = np.arange(off, off + nd)
            dyn = self.pos_of[cols] >= 0
            self.arts.append(dict(off=off, nd=nd, dcol=np.flatnonzero(dyn), kcol=np.flatnonzero(~dyn),
                                  dpos=self.pos_of[cols[dyn]], kdof=cols[~dyn], links=child[j0:j1]))
        self.dyn_bodies = child[dyn_joints]
        self.block_of = np.full(self.nD, -1)          # dynamic velocity -> articulation (the solve's blocks)
        for a, art in enumerate(self.arts):
            self.block_of[art["dpos"]] = a
        self.mask_np = np.array([len(a["dcol"]) > 0 for a in self.arts])
        self.mask = wp.array(self.mask_np, dtype=bool, device=self.device)
        self.body_com = model.body_com.numpy().astype(np.float64)
        self.body_mass = model.body_mass.numpy().astype(np.float64)
        self.body_inertia = model.body_inertia.numpy().astype(np.float64)
        self.timing = {"device": 0.0, "assemble": 0.0, "contacts": 0.0, "solve": 0.0}
        g = model.gravity.numpy()
        self.gravity = np.asarray(g[0] if g.ndim > 1 else g, np.float64)
        self.shape_body = model.shape_body.numpy()
        self.shape_mu = model.shape_material_mu.numpy().astype(np.float64)
        self.shape_k = np.asarray(shape_stiffness, np.float64)
        if hasattr(model, "shape_gap"):        # report contacts this far ahead (they enter the potential)
            model.shape_gap.fill_(float(gap))
        self.state = model.state()
        self.J = None
        self.pipe = newton.CollisionPipeline(
            model, broad_phase="explicit", rigid_contact_max=max_contacts,
            shape_pairs_filtered=wp.array(np.asarray(pairs, np.int32), dtype=wp.vec2i, device=self.device))
        self.contacts = self.pipe.contacts()
        self.gap = gap
        self.velocity_force_bound = 0.0
        self.last = None
        self.iterations = 0

    # ------------------------------------------------------------------ kinematics on the device
    def forward(self):
        """Body poses and velocities for the current joint state (all joints)."""
        self.state.joint_q.assign(self.q.astype(np.float32))
        self.state.joint_qd.assign(self.qd.astype(np.float32))
        newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
        self.body_q = self.state.body_q.numpy().astype(np.float64)
        self.body_qd = self.state.body_qd.numpy().astype(np.float64)
        self.R = Rotation.from_quat(self.body_q[:, 3:7]).as_matrix()

    def world_point(self, body: np.ndarray, local: np.ndarray) -> np.ndarray:
        out = np.array(local, np.float64)
        k = body >= 0
        out[k] = np.einsum("kij,kj->ki", self.R[body[k]], local[k]) + self.body_q[body[k], :3]
        return out

    def com_world(self, body: np.ndarray) -> np.ndarray:
        return np.einsum("kij,kj->ki", self.R[body], self.body_com[body]) + self.body_q[body, :3]

    # ------------------------------------------------------------------ one step
    def step(self, h: float, joints_fn) -> dict | None:
        """Advance the dynamic joints by h. The posed joints are at their start-of-step coordinates in ``q`` with
        their step velocities in ``qd`` and accelerations in ``qdd``. ``joints_fn(self)`` returns the step's
        ``Joints`` (springs at the start-of-step coordinates). Returns the step's contacts (shapes ``s0``, ``s1``,
        end-of-step ``gap`` and normal ``force``), or None."""
        model = self.model
        tic = time.perf_counter()
        self.forward()
        t1 = time.perf_counter()
        if self._raw is None or self.steps % self.collide_every == 0:
            self.pipe.collide(self.state, self.contacts)
            self._raw = self._read_contacts()
        t2 = time.perf_counter()
        self.J = newton.eval_jacobian(model, self.state, self.J, mask=self.mask)
        Jn = self.J.numpy().astype(np.float64)
        self._Jn = Jn
        t3 = time.perf_counter()
        for k, v in (("fk", t1 - tic), ("collide", t2 - t1), ("jacobian", t3 - t2)):
            self.timing[k] = self.timing.get(k, 0.0) + v
        self.timing["device"] += t3 - tic
        tic = time.perf_counter()
        nD = self.nD
        M = np.zeros((nD, nD))
        tau = np.zeros(nD)
        for a, art in enumerate(self.arts):
            if not len(art["dcol"]):
                continue
            dc, kc, dp, nd = art["dcol"], art["kcol"], art["dpos"], art["nd"]
            # generalized mass J^T diag(m, I_world) J over the articulation's links (COM twists, world frame),
            # refreshed every mass_every steps (it changes with the configuration only)
            links = art["links"]
            Ja = Jn[a][:6 * len(links), :nd].reshape(len(links), 6, nd)
            Jv, Jw = Ja[:, :3], Ja[:, 3:]
            if a not in self._mass or self.steps % self.mass_every == 0:
                Rl = self.R[links]
                Iw = np.einsum("lij,ljk,lmk->lim", Rl, self.body_inertia[links], Rl)
                X = np.sqrt(self.body_mass[links])[:, None, None] * Jv
                Ha = X.reshape(-1, nd).T @ X.reshape(-1, nd) \
                    + Jw.reshape(-1, nd).T @ np.einsum("lij,ljk->lik", Iw, Jw).reshape(-1, nd)
                self._mass[a] = (Ha[np.ix_(dc, dc)], Ha[np.ix_(dc, kc)])
            Hdd, Hdk = self._mass[a]
            M[np.ix_(dp, dp)] = Hdd
            if len(kc):     # reaction of the prescribed accelerations
                tau[dp] -= Hdk @ self.qdd[art["kdof"]]
            tau[dp] += np.einsum("l,lij,i->j", self.body_mass[links], Jv[:, :, dc], self.gravity)   # gravity
        v0 = self.qd[self.D].copy()
        self.M, self.tau = M, tau            # for joints_fn: computed-torque feed-forward of servos
        jf = joints_fn(self)
        # linear part: A v - r
        A = M.copy()
        r = M @ v0 + h * tau
        if len(jf.ball_idx):
            bi = jf.ball_idx
            A[bi[:, :, None], bi[:, None, :]] += h * h * jf.ball_k + h * jf.ball_d
            r[bi] -= h * np.einsum("nij,nj->ni", jf.ball_k, jf.ball_e)
        if len(jf.idx):
            np.add.at(A, (jf.idx, jf.idx), h * h * jf.k + h * jf.d)
            np.add.at(r, jf.idx, h * (jf.tau - jf.k * jf.e))
        if len(self.sc_pos):    # model armature (inertia) and damping; friction and limits enter the potential
            i = self.sc_pos
            A[i, i] += self.sc_armature + h * self.sc_damping
            r[i] += self.sc_armature * v0[i]
            lim = self.sc_limited
            jf.lim_idx = np.r_[jf.lim_idx, i[lim]].astype(int)
            jf.lim_q = np.r_[jf.lim_q, self.q[self.sc_coord[lim]]]
            jf.lim_lo, jf.lim_hi = np.r_[jf.lim_lo, self.sc_lo[lim]], np.r_[jf.lim_hi, self.sc_hi[lim]]
            fr = self.sc_friction > 0
            jf.fric_idx = np.r_[jf.fric_idx, i[fr]].astype(int)
            jf.fric_f = np.r_[jf.fric_f, self.sc_friction[fr]]
        self.timing["assemble"] += time.perf_counter() - tic
        tic = time.perf_counter()
        cs = self._contacts(h)
        self.timing["contacts"] += time.perf_counter() - tic
        tic = time.perf_counter()
        v = self._solve(h, A, r, v0, jf, cs)
        self.timing["solve"] += time.perf_counter() - tic
        # integrate
        self.qd[self.D] = v
        for j in self.scalar_joints:
            self.q[self.q_start[j]] += h * self.qd[self.qd_start[j]]
        if len(self.ball_joints):
            qs = self.q_start[self.ball_joints][:, None] + np.arange(4)
            w = self.qd[self.qd_start[self.ball_joints][:, None] + np.arange(3)]
            rot = Rotation.from_rotvec(h * w) * Rotation.from_quat(self.q[qs])
            self.q[qs] = rot.as_quat()
        # velocity-product (Coriolis, centrifugal) forces left out: bounded per body by m |v| |w|
        bq = self.body_qd[self.dyn_bodies]
        self.velocity_force_bound = max(self.velocity_force_bound, float(np.max(
            self.body_mass[self.dyn_bodies] * np.linalg.norm(bq[:, :3], axis=1) * np.linalg.norm(bq[:, 3:], axis=1),
            initial=0.0)))
        self.last = cs
        self.steps += 1
        return cs

    # ------------------------------------------------------------------ contacts
    def _read_contacts(self):
        """Newton's contacts: shapes, body-local points, world normal and margins. Between detections (every
        ``collide_every`` steps) the same material points are followed: their distance along the normal is
        recomputed from the current poses; a contact closing in from beyond the gap needs gap / (collide_every h)
        of approach speed to be missed (0.75 m/s at 1 mm and 4 steps of 1/3000 s)."""
        c = self.contacts
        nc = int(c.rigid_contact_count.numpy()[0])
        if nc == 0:
            return {}
        n = c.rigid_contact_normal.numpy()[:nc].astype(np.float64)
        return dict(s0=c.rigid_contact_shape0.numpy()[:nc], s1=c.rigid_contact_shape1.numpy()[:nc],
                    p0=c.rigid_contact_point0.numpy()[:nc].astype(np.float64),
                    p1=c.rigid_contact_point1.numpy()[:nc].astype(np.float64),
                    n=n / np.linalg.norm(n, axis=1, keepdims=True),
                    m0=c.rigid_contact_margin0.numpy()[:nc].astype(np.float64),
                    m1=c.rigid_contact_margin1.numpy()[:nc].astype(np.float64))

    def _contacts(self, h: float):
        raw = self._raw
        if not raw:
            return None
        s0, s1, n, m0, m1 = raw["s0"], raw["s1"], raw["n"], raw["m0"], raw["m1"]
        b0, b1 = self.shape_body[s0], self.shape_body[s1]
        w0, w1 = self.world_point(b0, raw["p0"]), self.world_point(b1, raw["p1"])
        d = np.einsum("ki,ki->k", n, w1 - w0) - m0 - m1
        keep = d < self.gap
        if not keep.any():
            return None
        s0, s1, b0, b1, n, w0, w1, m0, m1, d = (x[keep] for x in (s0, s1, b0, b1, n, w0, w1, m0, m1, d))
        k = len(d)
        c0, c1 = w0 + m0[:, None] * n, w1 - m1[:, None] * n
        G = np.zeros((k, 3, self.nD))
        bvel = np.zeros((k, 3))
        Jn = self._Jn
        for sign, body, point in ((-1.0, b0, c0), (1.0, b1, c1)):
            for a, art in enumerate(self.arts):
                sel = np.flatnonzero((body >= 0) & (self.body_art[np.maximum(body, 0)] == a))
                if not len(sel):
                    continue
                bs = body[sel]
                rows = 6 * self.body_link[bs][:, None] + np.arange(6)
                Jb = Jn[a][rows][:, :, :art["nd"]]                       # (s, 6, nd)
                rr = point[sel] - self.com_world(bs)
                Jp = Jb[:, :3] + skew_cross(Jb[:, 3:], rr)               # point velocity Jacobian
                if len(art["dcol"]):
                    G[np.ix_(sel, np.arange(3), art["dpos"])] += sign * Jp[:, :, art["dcol"]]
                if len(art["kcol"]):
                    bvel[sel] += sign * Jp[:, :, art["kcol"]] @ self.qd[art["kdof"]]
            # bodies outside any articulation (and the world) are static
        T = tangent_basis(n)
        Gn = np.einsum("ki,kij->kj", n, G)
        bn = np.einsum("ki,ki->k", n, bvel)
        Gt = np.einsum("kai,kij->kaj", T, G)
        bt = np.einsum("kai,ki->ka", T, bvel)
        ks = 1.0 / (1.0 / self.shape_k[s0] + 1.0 / self.shape_k[s1])
        mu = np.maximum(self.shape_mu[s0], self.shape_mu[s1])
        lam = ks * np.maximum(-d, 0.0)          # lagged normal force for the friction (start-of-step compression)
        return dict(s0=s0, s1=s1, d=d, n=n, Gn=Gn, bn=bn, Gt=Gt, bt=bt, k=ks, mu=mu, lam=lam)

    # ------------------------------------------------------------------ the incremental potential
    def _energy(self, h, A, r, jf, cs, v, need_grad=True):
        e = 0.5 * v @ A @ v - r @ v
        g = A @ v - r if need_grad else None
        Hs = A.copy() if need_grad else None
        if cs is not None:
            gap = cs["d"] + h * (cs["Gn"] @ v + cs["bn"])
            pen = np.maximum(-gap, 0.0)
            e += 0.5 * np.sum(cs["k"] * pen * pen)
            act = pen > 0
            if need_grad and act.any():
                Ga = cs["Gn"][act]
                g -= h * Ga.T @ (cs["k"][act] * pen[act])
                Hs += h * h * Ga.T @ (cs["k"][act][:, None] * Ga)
            fr = cs["mu"] * cs["lam"]
            fa = fr > 0
            if fa.any():
                eps = self.eps_v * h
                u = h * (np.einsum("kaj,j->ka", cs["Gt"][fa], v) + cs["bt"][fa])
                y = np.linalg.norm(u, axis=1)
                small = y < eps
                f0 = np.where(small, -y ** 3 / (3 * eps * eps) + y * y / eps + eps / 3, y)
                e += np.sum(fr[fa] * f0)
                if need_grad:
                    f1_over_y = np.where(small, 2.0 / eps - y / (eps * eps), 1.0 / np.maximum(y, 1e-300))
                    force = (fr[fa] * f1_over_y)[:, None] * u                         # (k, 2)
                    Gt = cs["Gt"][fa]
                    g += h * np.einsum("kaj,ka->j", Gt, force)
                    uh = u / np.maximum(y, 1e-300)[:, None]
                    I2 = np.eye(2)[None]
                    W = np.where(small[:, None, None],
                                 (2.0 / eps - y / (eps * eps))[:, None, None] * I2
                                 - (y / (eps * eps))[:, None, None] * uh[:, :, None] * uh[:, None, :],
                                 f1_over_y[:, None, None] * (I2 - uh[:, :, None] * uh[:, None, :]))
                    W *= fr[fa][:, None, None]
                    WG = np.einsum("kab,kbj->kaj", W, Gt).reshape(-1, Gt.shape[2])
                    Hs += h * h * (Gt.reshape(-1, Gt.shape[2]).T @ WG)
        if len(jf.lim_idx):
            qn = jf.lim_q + h * v[jf.lim_idx]
            lo, hi = np.maximum(jf.lim_lo - qn, 0.0), np.maximum(qn - jf.lim_hi, 0.0)
            e += 0.5 * self.limit_k * np.sum(lo * lo + hi * hi)
            if need_grad:
                g_l = self.limit_k * h * (hi - lo)
                np.add.at(g, jf.lim_idx, g_l)
                np.add.at(Hs, (jf.lim_idx, jf.lim_idx), self.limit_k * h * h * ((lo > 0) | (hi > 0)))
        if len(jf.fric_idx):
            eps = self.eps_w * h
            y = np.abs(h * v[jf.fric_idx])
            small = y < eps
            e += np.sum(jf.fric_f * np.where(small, -y ** 3 / (3 * eps * eps) + y * y / eps + eps / 3, y))
            if need_grad:
                s1 = np.where(small, 2.0 * y / eps - y * y / (eps * eps), 1.0) * np.sign(v[jf.fric_idx])
                np.add.at(g, jf.fric_idx, h * jf.fric_f * s1)
                np.add.at(Hs, (jf.fric_idx, jf.fric_idx),
                          h * h * jf.fric_f * np.where(small, 2.0 / eps - 2.0 * y / (eps * eps), 0.0))
        if len(jf.servo_idx):
            vi = v[jf.servo_idx]
            c = jf.servo_kp * h + jf.servo_kv
            a = jf.servo_kp * (jf.servo_ref - jf.servo_q) + jf.servo_kv * jf.servo_vref
            if jf.servo_ff is not None:
                a = a + jf.servo_ff
            z = a - c * vi
            f = jf.servo_f
            # potential with derivative -h clip(z, -f, f): quadratic inside the band, linear outside
            inside = np.abs(z) <= f
            zc = np.clip(z, -f, f)
            vb = (a - zc) / c                          # band edge reached
            pe = np.where(inside, h * (0.5 * c * vi * vi - a * vi),
                          h * (0.5 * c * vb * vb - a * vb) - h * zc * (vi - vb))
            e += np.sum(pe)
            if need_grad:
                np.add.at(g, jf.servo_idx, -h * zc)
                np.add.at(Hs, (jf.servo_idx, jf.servo_idx), h * c * inside)
        return e, g, Hs

    def _blocks(self, cs) -> list[np.ndarray]:
        """Groups of dynamic velocities the Hessian couples: articulations, merged where a contact joins two."""
        parent = list(range(len(self.arts)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        if cs is not None:
            rows = (np.abs(cs["Gn"]) > 0) | (np.abs(cs["Gt"]).max(axis=1) > 0)
            for row in rows:
                arts = np.unique(self.block_of[row])
                for a in arts[1:]:
                    parent[find(a)] = find(arts[0])
        groups = {}
        for a in range(len(self.arts)):
            if len(self.arts[a]["dpos"]):
                groups.setdefault(find(a), []).append(self.arts[a]["dpos"])
        return [np.sort(np.concatenate(g)) for g in groups.values()]

    def _restrict(self, idx, A, r, jf, cs, rows):
        """The sub-problem of the velocities ``idx`` (a block) with the contacts ``rows``."""
        loc = np.full(self.nD, -1)
        loc[idx] = np.arange(len(idx))
        jb = Joints()
        m = loc[jf.lim_idx] >= 0
        jb.lim_idx, jb.lim_q, jb.lim_lo, jb.lim_hi = loc[jf.lim_idx[m]], jf.lim_q[m], jf.lim_lo[m], jf.lim_hi[m]
        m = loc[jf.fric_idx] >= 0
        jb.fric_idx, jb.fric_f = loc[jf.fric_idx[m]], jf.fric_f[m]
        m = loc[jf.servo_idx] >= 0
        jb.servo_idx = loc[jf.servo_idx[m]]
        for name in ("servo_q", "servo_ref", "servo_vref", "servo_kp", "servo_kv", "servo_f"):
            setattr(jb, name, np.asarray(getattr(jf, name))[m])
        jb.servo_ff = None if jf.servo_ff is None else np.asarray(jf.servo_ff)[m]
        cb = None
        if cs is not None and len(rows):
            cb = dict(d=cs["d"][rows], Gn=cs["Gn"][rows][:, idx], bn=cs["bn"][rows], Gt=cs["Gt"][rows][:, :, idx],
                      bt=cs["bt"][rows], k=cs["k"][rows], mu=cs["mu"][rows], lam=cs["lam"][rows])
        return A[np.ix_(idx, idx)], r[idx], jb, cb

    def _newton(self, h, A, r, v0, jf, cs):
        v = v0.copy()
        e, g, Hs = self._energy(h, A, r, jf, cs, v)
        scale = max(np.abs(r).max(), np.abs(A @ v).max(), 1e-30)
        for it in range(40):
            try:
                step = -cho_solve(cho_factor(Hs, overwrite_a=True, check_finite=False), g, check_finite=False)
            except LinAlgError:
                step = -np.linalg.solve(Hs + 1e-12 * np.trace(Hs) / len(v) * np.eye(len(v)), g)
            slope = g @ step
            alpha = 1.0
            while True:
                vn = v + alpha * step
                en = self._energy(h, A, r, jf, cs, vn, need_grad=False)[0]
                if en <= e + 1e-4 * alpha * slope or alpha < 1e-6:
                    break
                alpha *= 0.5
            v = vn
            e, g, Hs = self._energy(h, A, r, jf, cs, v)
            self.iterations = max(self.iterations, it + 1)
            # converged: the step is below 1e-8 m/s (rad/s) or the gradient vanishes against the momenta (a
            # quadratic block is solved in one step)
            if np.abs(alpha * step).max() < 1e-8 or np.abs(g).max() <= 1e-9 * scale:
                break
        return v

    def _solve(self, h, A, r, v0, jf, cs):
        """The potential separates over the blocks (articulations not joined by a contact): one Newton solve
        each."""
        v = v0.copy()
        blocks = self._blocks(cs)
        col_block = np.full(self.nD, -1)
        for b, idx in enumerate(blocks):
            col_block[idx] = b
        cblock = None
        if cs is not None:
            nz = (np.abs(cs["Gn"]) > 0) | (np.abs(cs["Gt"]).max(axis=1) > 0)
            cblock = np.where(nz.any(axis=1), col_block[np.argmax(nz, axis=1)], -1)
        self.iterations = 0
        for b, idx in enumerate(blocks):
            rows = np.flatnonzero(cblock == b) if cblock is not None else np.zeros(0, int)
            Ab, rb, jb, cb = self._restrict(idx, A, r, jf, cs, rows)
            v[idx] = self._newton(h, Ab, rb, v0[idx], jb, cb)
        if cs is not None:
            gap = cs["d"] + h * (cs["Gn"] @ v + cs["bn"])
            cs["gap"] = gap
            cs["force"] = cs["k"] * np.maximum(-gap, 0.0)
        return v
