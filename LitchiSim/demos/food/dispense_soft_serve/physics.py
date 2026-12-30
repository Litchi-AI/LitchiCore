"""Valve-gated Bingham inflow into native MPM, with a friction-capped cup grip."""
from __future__ import annotations

from functools import cached_property

import newton
import numpy as np
import warp as wp

from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.backend.custom.hydraulics import bingham_tube_flow
from litchisim.engine.backend.newton_mpm import MPMMaterialSpec, NewtonMPMSolver, ParticleVolumeSpec

from .device import Inlet
from .machine import FlowPath, box, cup_mesh


def _pressure_drop(flow, radius, length, ss):
    """Pressure drop (Pa) that drives ``flow`` (m3/s) through a tube: inverse of the Buckingham-Reiner law."""
    if flow <= 0:
        return 0.
    lo, hi = 0., 1e3
    while bingham_tube_flow(hi, radius, length, ss['shear_yield_stress'], ss['viscosity']) < flow:
        hi *= 2
    for _ in range(80):
        mid = (lo+hi)/2
        if bingham_tube_flow(mid, radius, length, ss['shear_yield_stress'], ss['viscosity']) < flow:
            lo = mid
        else:
            hi = mid
    return (lo+hi)/2


class FlowLaw:
    """Draw flow Q(gate travel) at the machine's dispensing pressure, through three sections in series: the valve
    port the gate uncovers (area-equivalent radius), the throat and the star cap (area-equivalent radius).

    The dispensing pressure is backed out from the rated draw rate at full opening (``machine.draw_rate_g_s``).
    """

    def __init__(self, cfg, flow: FlowPath):
        self.ss, self.flow = cfg['soft_serve'], flow
        f = flow.f
        self.sections = lambda r_valve: ((r_valve, f['gate_thickness']+2*f['plate']),
                                         (flow.r_port, f['throat_length']),
                                         (np.sqrt(flow.die_area/np.pi), f['cap_length']))
        self.full = cfg['machine']['flow']['gate_travel']
        target = cfg['machine']['draw_rate_g_s']*1e-3/self.ss['density']
        self.pressure = self.drop(target, self.full)
        self.table_s = np.linspace(0., self.full, 129)

    @cached_property
    def table_q(self):
        """Reference table for offline traces and scalar checks."""
        return np.array([self.flow_at(s) for s in self.table_s])

    def drop(self, q, opening):
        area = self.flow.open_area(opening)
        if area <= 0:
            return np.inf
        return sum(_pressure_drop(q, r, length, self.ss) for r, length in self.sections(np.sqrt(area/np.pi)))

    def flow_at(self, opening):
        if self.flow.open_area(opening) <= 0 or self.drop(1e-12, opening) >= self.pressure:
            return 0.
        lo, hi = 0., 1e-3
        for _ in range(80):
            mid = (lo+hi)/2
            if self.drop(mid, opening) < self.pressure:
                lo = mid
            else:
                hi = mid
        return (lo+hi)/2

    def __call__(self, opening):
        return float(np.interp(opening, self.table_s, self.table_q))


class Machine:
    """MPM model extension: the fixed star cap and the valve face above it, the inflow, and the cup (pose from
    ``cup_pose(t)`` composed with the grip slip). The CUDA trace holds contact-driven hinge samples."""

    def __init__(self, cfg, trace, cup_pose, hand=None, law=None):
        self.cfg, self.trace, self.cup_pose, self.hand = cfg, trace, cup_pose, hand
        self.flow = FlowPath(cfg['machine']['flow'])
        self.law = law if law is not None else FlowLaw(cfg, self.flow)
        self.origin = np.asarray(cfg['machine']['nozzle'], float)
        self.time = 0.
        s = cfg['solver']
        self.spacing = s['voxel_size']/s['particles_per_cell']
        # The valve face pushes through the grid nodes inside it: its lower surface must lie mid-cell, so that the
        # top node of the cell holding the newest layer is inside the face (on a node plane it pushes nothing).
        cells = (self.origin[2]+self.flow.z_inlet)/s['voxel_size']
        if abs(cells-np.floor(cells)-.5) > .2:
            raise ValueError(f'machine.nozzle z + cap_length must lie mid-cell of the {s["voxel_size"]} m grid')
        self.layer = self.flow.die_lattice(self.spacing)
        self.emitted = self.initial = 0  # active particles (a prefix of the array); serve in the cap at start
        self.valve_volume = 0.           # integral of Q dt (m3)
        self.flow_rate = self.face_speed = 0.
        self.rng = np.random.default_rng(cfg['solver'].get('seed', 7))
        self.cup_force = np.zeros(3)     # native MPM reaction on the cup (N)
        grip = cfg['cup']['grip']
        self.grip_capacity = float(grip['friction'])*float(grip['normal_force'])
        self.slip = 0.                   # cup slip along its axis in the hand (m, + down)
        self.slip_v = 0.
        self.max_grip_ratio = 0.

    def add_to_builder(self, builder, newton):
        def shape(body, mesh, friction, margin):
            builder.add_shape_mesh(body, mesh=newton.Mesh(np.asarray(mesh.vertices, np.float32),
                                                          np.asarray(mesh.faces, np.int32).reshape(-1)),
                                   cfg=newton.ModelBuilder.ShapeConfig(mu=friction, margin=margin,
                                                                       has_particle_collision=True,
                                                                       has_shape_collision=False))
        m = self.cfg['machine']
        xf = wp.transform(wp.vec3(*self.origin), wp.quat_identity())
        solids = dict(self.flow.solids())
        self.body_machine = builder.add_body(xform=xf, label='machine')
        shape(self.body_machine, solids['cap'], m['steel_friction'], m['margin'])
        # The slotted drip tray catches anything that drops (a 20 mm thick top, more than one cell).
        t = m['tray']
        o = self.origin
        self.body_tray = builder.add_body(xform=xf, label='tray')   # room temperature: no adhesion
        shape(self.body_tray, box(t['x'][0]-o[0], t['x'][1]-o[0], t['y'][0]-o[1], t['y'][1]-o[1], t['z']-.02-o[2],
                                  t['z']-o[2]), m['steel_friction'], m['margin'])
        # The valve face keeps its pose; its surface velocity (forward collider velocity) is the plug speed Q/A.
        self.body_valve = builder.add_body(xform=xf, label='valve_face')
        shape(self.body_valve, solids['valve_face'], m['steel_friction'], m['margin'])
        cup = self.cfg['cup']
        self.body_cup = builder.add_body(label='cup')
        shape(self.body_cup, cup_mesh(cup), cup['friction'], cup['margin'])
        # The left hand's official collision solids (convex hulls), posed by the arm's FK: the fingers push serve
        # that bulges over the rim instead of passing through it.
        self.body_hand = []
        for k, hull in enumerate(self.hand[0] if self.hand else ()):
            self.body_hand.append(builder.add_body(label=f'left_hand_{k}'))
            shape(self.body_hand[-1], hull, self.cfg['robot']['hand_friction'], 0.)

    def bind(self, model, state_0, state_1):
        self.model = model
        self.dt = 1/self.cfg['sim']['frequency_hz']/self.cfg['sim']['substeps']
        self.inlet = Inlet(self, self.trace)
        self.inlet.write(state_0)
        self.inlet.write(state_1)

    def cup_T(self, t, slip=None):
        T = np.array(self.cup_pose(t), float)
        T[:3, 3] -= T[:3, 2]*(self.slip if slip is None else slip)
        return T

    def before_substep(self, state, dt):
        self.inlet.advance(state)
        self.time += dt

    def observe(self):
        return self.inlet.observe()


class SoftServeMPM(NewtonMPMSolver):
    """Pre-allocates the serve as inactive particles parked inside the valve face (the inlet places and
    activates them at the cap inlet)."""

    machine = None

    # The prefilled cap always has active material. Emission only adds particles.
    make_solver = staticmethod(NewtonMPMSolver.make_compliant_solver)

    @classmethod
    def emit_volume(cls, builder, spec, *, voxel_size, particles_per_cell, seed):
        m = cls.machine
        h = spacing = voxel_size/particles_per_cell
        rng = np.random.default_rng(seed)
        # Serve left in the cap's bore by earlier draws (active from the start), layer by layer like the inflow.
        layers = []
        for z in np.arange(h/2, m.flow.z_inlet-h/4, h):
            xy = m.layer+(rng.random(m.layer.shape)-.5)*.5*h
            layers.append(np.c_[xy, z+(rng.random(len(xy))-.5)*.5*h])
        start = np.concatenate(layers)+m.origin
        m.emitted = m.initial = len(start)
        count = int(np.ceil(m.cfg['soft_serve']['capacity_ml']*1e-6/spacing**3))
        park = np.repeat((m.origin+[0., 0., m.flow.z_lid[1]-spacing])[None], count, axis=0)
        p = np.concatenate([start, park])
        mass = spacing**3*spec.density
        flags = [int(newton.ParticleFlags.ACTIVE)]*len(start)+[0]*count
        builder.add_particles(pos=p.tolist(), vel=np.zeros_like(p).tolist(), mass=[mass]*len(p),
                              radius=[spacing/2]*len(p), flags=flags)
        return len(p)


def build_solver(cfg, trace, cup_pose, *, hand=None, device='cuda:0', law=None):
    """``hand`` = (convex hulls, poses(t) -> list of 4x4): optional left-hand colliders."""
    sim, ss = cfg['sim'], cfg['soft_serve']
    wp.config.use_precompiled_headers = False
    device = cuda_device(device)
    machine = Machine(cfg, trace, cup_pose, hand, law)
    SoftServeMPM.machine = machine
    volume = ParticleVolumeSpec(center=tuple(machine.origin), radius_xy=.01, half_height=.01, shape='cylinder',
                                density=ss['density'])
    material = MPMMaterialSpec(**{k: ss[k] for k in MPMMaterialSpec.__dataclass_fields__ if k in ss})
    with wp.ScopedDevice(device):
        solver = SoftServeMPM(volume, material, dt=1/sim['frequency_hz'], substeps=sim['substeps'], extensions=(machine,),
                              **{k: v for k, v in cfg['solver'].items() if k != 'seed'})
        machine.mpm = solver.solver
        # The serve freezes onto the cold steel cap and the closed valve holds the plug by suction: steel adhesion
        # above the serve's own tensile strength, so a stub tears inside the serve, not along the steel.
        body_of = solver.solver.collider_body_index.numpy()
        steel = (machine.body_machine, machine.body_valve)
        adhesion = [float(cfg['machine']['steel_adhesion']) if b in steel else 0. for b in body_of]
        solver.solver.setup_collider(collider_adhesion=adhesion, body_mass=wp.zeros_like(solver.model.body_mass),
                                     body_q=solver.state_0.body_q)
        machine.inlet.check_material()
    solver.machine = machine
    return solver


def particle_mass(cfg):
    s = cfg['solver']['voxel_size']/cfg['solver']['particles_per_cell']
    return s**3*cfg['soft_serve']['density']


def active_points(solver):
    return solver.particles_np()[:solver.machine.emitted]


def flow_measures(points, cfg, machine):
    """Serve that left the cap, in the domain and the integrated valve flow (kg)."""
    z = np.asarray(points)[:, 2]-machine.origin[2]
    m = particle_mass(cfg)
    return dict(inflow_kg=float((machine.emitted-machine.initial)*m), dispensed_kg=float((z < 0.).sum()*m),
                valve_kg=float(machine.valve_volume*cfg['soft_serve']['density']))
