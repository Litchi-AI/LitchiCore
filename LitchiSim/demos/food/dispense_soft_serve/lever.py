"""The spring-return draw lever as a MuJoCo hinge, moved only by contact with the right hand's collision solids.

Pattern of ``refill_a_soap_bottle``'s pump: a native joint with stiffness (the return spring, preloaded against the
upper stop by ``springref``), range (the hard stops), damping and friction loss (the gate's sliding friction under
the dispensing pressure, through the rack). The official right-Wave collision meshes are heavy bodies whose pose and velocity are set by the
robot's forward kinematics at every lever step; nothing else drives the lever. The gate travel follows the lever
angle through the rack: s = r * angle.
"""
from __future__ import annotations

import mujoco
import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.cuda_mj import CudaMjStep
from litchisim.engine.backend.custom.device import cuda_device


def lever_frame(cfg):
    """World rotation of the lever at rest: x along the arm towards the knob, y the hinge axis (+ presses down)."""
    lv = cfg['lever']
    yaw, rest = np.deg2rad(lv['yaw_deg']), np.deg2rad(lv['rest_deg'])
    x = np.array([np.cos(yaw)*np.cos(rest), np.sin(yaw)*np.cos(rest), np.sin(rest)])
    y = np.array([-np.sin(yaw), np.cos(yaw), 0.])       # horizontal, left of the arm direction
    z = np.cross(x, y)
    # A positive hinge angle about +y turns +x towards -z: keep the lever's z pointing up.
    if z[2] < 0:
        y, z = -y, -z
    return np.c_[x, y, z]


def rack_radius(cfg):
    return cfg['machine']['flow']['gate_travel']/np.deg2rad(cfg['lever']['travel_deg'])


def gate_friction_torque(cfg, pressure):
    """Coulomb friction torque (N m) of the gate plate, pressed onto its seat by the dispensing pressure."""
    lv, f = cfg['lever'], cfg['machine']['flow']
    area = 2*f['gate_half_length']*lv['gate_width']
    return lv['gate_friction']*pressure*area*rack_radius(cfg)


def knob_point(cfg, angle, local=(0., 0., 0.)):
    """World position of a lever-frame point at hinge angle ``angle`` (rad)."""
    lv = cfg['lever']
    R = lever_frame(cfg) @ Rotation.from_rotvec([0., angle, 0.]).as_matrix()
    return np.asarray(lv['pivot'], float)+R @ (np.array([lv['length'], 0., 0.])+np.asarray(local, float))


def knob_top(cfg, angle):
    return knob_point(cfg, angle, (0., 0., cfg['lever']['knob_radii'][2]))


def lever_xml(cfg, hand_solids, friction_torque):
    lv = cfg['lever']
    R = lever_frame(cfg)
    quat = Rotation.from_matrix(R).as_quat()[[3, 0, 1, 2]]
    travel = np.deg2rad(lv['travel_deg'])
    c = lv['contact']
    assets, bodies = [], []
    for name, v, f in hand_solids:
        assets.append(
            f'<mesh name="{name}" vertex="{" ".join(map(str, v.ravel()))}" face="{" ".join(map(str, f.ravel()))}"/>')
        bodies.append(f'<body name="{name}" gravcomp="1"><freejoint/><inertial pos="0 0 0" mass="1000" diaginertia="10 10 10"/><geom type="mesh" mesh="{name}" contype="1" conaffinity="2"'
                      f' friction="{c["friction"]} .005 .0001" solref="{c["solref"][0]} {c["solref"][1]}"'
                      f' solimp="{c["solimp"][0]} {c["solimp"][1]} {c["solimp"][2]}"/></body>')
    rod = lv['length']-lv['knob_radii'][0]
    kx, ky, kz = lv['knob_radii']
    return f"""<mujoco model="draw lever">
  <compiler angle="radian"/>
  <option timestep="{lv['timestep']}" gravity="0 0 -9.81" integrator="implicitfast" cone="elliptic"/>
  <asset>{''.join(assets)}</asset>
  <worldbody>
    <body name="lever" pos="{' '.join(map(str, lv['pivot']))}" quat="{' '.join(map(str, quat))}">
      <joint name="hinge" type="hinge" axis="0 1 0" range="0 {travel}" limited="true"
             stiffness="{lv['stiffness']}" springref="{-np.deg2rad(lv['spring_preload_deg'])}" damping="{lv['damping']}"
             frictionloss="{friction_torque}" solreflimit="0.002 1"/>
      <geom name="rod" type="capsule" fromto="0 0 0 {rod} 0 0" size="{lv['rod_radius']}" mass="{lv['rod_mass']}"
            contype="2" conaffinity="1"/>
      <geom name="knob" type="ellipsoid" pos="{lv['length']} 0 0" size="{kx} {ky} {kz}" mass="{lv['knob_mass']}"
            contype="2" conaffinity="1" friction="{c['friction']} .005 .0001"
            solref="{c['solref'][0]} {c['solref'][1]}" solimp="{c['solimp'][0]} {c['solimp'][1]} {c['solimp'][2]}"/>
    </body>
    {''.join(bodies)}
  </worldbody>
  <contact><exclude body1="lever" body2="world"/></contact>
</mujoco>"""


@wp.kernel(enable_backward=False)
def _drive(index: wp.array(dtype=int), poses: wp.array3d(dtype=float),
           q: wp.array2d(dtype=float), v: wp.array2d(dtype=float)):
    b = wp.tid()
    k = index[0]
    for j in range(7):
        q[0, 1 + 7 * b + j] = poses[k, b, j]
    for j in range(6):
        v[0, 1 + 6 * b + j] = poses[k, b, 7 + j]


@wp.kernel(enable_backward=False)
def _measure(index: wp.array(dtype=int), t0: wp.float64, dt: wp.float64,
             q: wp.array2d(dtype=float), v: wp.array2d(dtype=float),
             n: wp.array(dtype=int), dist: wp.array(dtype=float), address: wp.array2d(dtype=int),
             efc: wp.array2d(dtype=float), trace: wp.array2d(dtype=wp.float64)):
    # The MJCF mask admits only hand-to-lever contacts. The first constraint
    # of an elliptic cone is the normal load. Neither surface has adhesion.
    k = index[0]
    normal = wp.float64(0.0)
    overlap = float(0.0)
    for i in range(wp.min(n[0], dist.shape[0])):
        row = address[i, 0]
        if row >= 0 and row < efc.shape[1]:
            normal += wp.float64(efc[0, row])
        overlap = wp.max(overlap, -dist[i])
    trace[k, 0] = t0 + wp.float64(k) * dt
    trace[k, 1] = wp.float64(q[0, 0])
    trace[k, 2] = wp.float64(v[0, 0])
    trace[k, 3] = normal
    trace[k, 4] = wp.float64(overlap)
    index[0] += 1


class LeverSim:
    """Contact-driven hinge with prescribed hand poses and velocities."""

    def __init__(self, cfg, kin, pressure):
        self.cfg = cfg
        self.solids = [s for s in kin.solids() if s.side == 'right' and s.kind == 'hand']
        solids = [(f'hand_{s.source_id:03d}', s.vertices, s.faces) for s in self.solids]
        self.friction_torque = gate_friction_torque(cfg, pressure)
        self.model = mujoco.MjModel.from_xml_string(lever_xml(cfg, solids, self.friction_torque))
        self.data = mujoco.MjData(self.model)
        self.kin = kin
        self.qadr = self.model.jnt_qposadr[0]
        self.lever_body = self.model.body('lever').id

    def hand_table(self, times, set_time):
        """Prescribed rigid hand posture. The lever angle is never an input."""
        joints = [self.model.body(f'hand_{s.source_id:03d}').jntadr[0] for s in self.solids]
        if (self.qadr != 0 or self.model.opt.cone != mujoco.mjtCone.mjCONE_ELLIPTIC
                or not np.array_equal(self.model.jnt_qposadr[joints], 1 + np.arange(len(joints))*7)
                or not np.array_equal(self.model.jnt_dofadr[joints], 1 + np.arange(len(joints))*6)):
            raise ValueError("expected a hinge followed by the hand free joints and elliptic contacts")
        tcp = np.empty((len(times), 7))
        for i, t in enumerate(times):
            set_time(t)
            tcp[i] = self.kin.right_tcp_pose()
        rot = Rotation.from_quat(tcp[:, 3:])
        inv = rot[-1].inv()
        dt = self.model.opt.timestep
        values = np.empty((len(times), len(self.solids), 13), np.float32)
        for j, solid in enumerate(self.solids):
            p, q = self.kin.right_hand_geom_pose(solid.source_id)
            x = tcp[:, :3] + rot.apply(inv.apply(p - tcp[-1, :3]))
            r = rot * (inv * Rotation.from_quat(q))
            values[:, j, :3] = x
            values[:, j, 3:7] = r.as_quat()[:, [3, 0, 1, 2]]
            values[0, j, 7:] = 0.
            values[1:, j, 7:10] = np.diff(x, axis=0) / dt
            values[1:, j, 10:] = (r[:-1].inv() * r[1:]).as_rotvec() / dt
        return values

    def run(self, t0, t1, set_time, *, device="cuda:0"):
        """Solve the hinge on CUDA and return a resident table for the MPM inlet."""
        device = cuda_device(device)
        dt = self.model.opt.timestep
        count = int(round((t1 - t0) / dt)) + 1
        table = self.hand_table(t0 + dt * np.arange(count), set_time)
        rigid = CudaMjStep(self.model, self.data, device=device, num_envs=1, contacts=64, rows=256, ccd_contacts=64)
        d = rigid.data
        poses = wp.array(table, dtype=float, device=device)
        index = wp.zeros(1, dtype=int, device=device)
        trace = wp.empty((count, 5), dtype=wp.float64, device=device)

        def advance():
            wp.launch(_drive, len(self.solids), inputs=[index, poses, d.qpos, d.qvel], device=device)
            rigid.integrate()
            rigid.check_step()
            wp.launch(_measure, 1, inputs=[index, t0, dt, d.qpos, d.qvel, d.nacon, d.contact.dist,
                                           d.contact.efc_address, d.efc.force, trace], device=device)

        for _ in range(count):
            rigid.step(advance)
        rigid.validate()
        limits = rigid.iteration_flags
        flags = int(d.overflow.numpy()[0])
        if flags & ~limits:
            raise RuntimeError(f"lever contact storage overflow ({flags})")
        self.iteration_limit = bool(flags & limits)
        return trace
