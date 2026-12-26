"""Task-local Newton elastic rod for the isolated short-pedicel experiment.

Uses Newton add_rod/ROD joints and SolverVBD, with finite stretch,
shear, bend and twist stiffness. Visuals are reconstructed from solver poses.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tempfile

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp
import yaml


@dataclass(frozen=True)
class StemMaterial:
    length_m: float = .030
    radius_m: float = .0015
    young_modulus_pa: float = 1.0e8
    poisson_ratio: float = .35
    density_kg_m3: float = 1000.
    bend_relaxation_s: float = .005
    segments: int = 8
    iterations: int = 384
    dt: float = .002

    def __post_init__(self):
        for name in ('length_m', 'radius_m', 'young_modulus_pa', 'density_kg_m3',
                     'bend_relaxation_s', 'dt'):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f'{name} must be finite and positive')
        if not np.isfinite(self.poisson_ratio) or not -1 < self.poisson_ratio < .5:
            raise ValueError('poisson_ratio must be in (-1, 0.5)')
        for name, low, high in (('segments', 4, 32), ('iterations', 32, 2048)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
                raise ValueError(f'{name} must be an integer in [{low}, {high}]')
        if self.dt > .002:
            raise ValueError('dt must be <= 0.002 s')
        if self.radius_m > self.length_m / 10:
            raise ValueError('the short-stem rod requires length/radius >= 10')

    @property
    def ei(self):
        return self.young_modulus_pa * np.pi * self.radius_m**4 / 4

    @property
    def ea(self):
        return self.young_modulus_pa * np.pi * self.radius_m**2


@wp.kernel
def _apply_tip_load(
    poses: wp.array(dtype=wp.transform),
    forces: wp.array(dtype=wp.spatial_vector),
    command: wp.array(dtype=float),
    fruit: int,
    local_point: wp.vec3,
    scale: float,
):
    force = wp.vec3(command[0], command[1], command[2]) * scale
    offset = wp.quat_rotate(wp.transform_get_rotation(poses[fruit]), local_point * scale)
    torque = wp.cross(offset, force) * command[3]
    forces[fruit] = wp.spatial_vector(force, torque)


class FlexibleStemResponse:
    """Clamped root, elastic short stem and a dynamically coupled rigid fruit.

    The purchased fruit is used for display; the stem is a procedural tube
    around measured segment endpoints. No authored shape animation is used.
    """

    # Centimetre internal length units avoid Newton's absolute 1e-10 kg*m²
    # inertia floor inflating millimetre-scale rod inertia. Public values are SI.
    scale = 100.

    def __init__(self, config: Path, *, material: StemMaterial | None = None,
                 device: str = 'auto'):
        import newton
        self.config = config.resolve()
        self.cfg = yaml.safe_load(self.config.read_text())
        self.material = material or StemMaterial()
        m = self.material
        self.dt = m.dt
        a, scene = self.cfg['attachment'], self.cfg['scene']
        self.rest = np.asarray(a['rest_quaternion_xyzw'], dtype=float)
        self.local = np.asarray(a['tomato_local_point'], dtype=float)
        self.axis = np.array(a['break_direction_world'], dtype=float)
        if self.axis.shape != (3,) or not np.isfinite(self.axis).all() or np.linalg.norm(self.axis) == 0:
            raise ValueError('attachment axis must be finite and nonzero')
        self.axis /= np.linalg.norm(self.axis)
        self.tip_rest = self.axis * m.length_m
        self.start = self.tip_rest - Rotation.from_quat(self.rest).apply(self.local)
        trial = np.eye(3)[np.argmin(np.abs(self.axis))]
        self.lateral = trial - np.dot(trial, self.axis) * self.axis
        self.lateral /= np.linalg.norm(self.lateral)
        self.rod_rotation = Rotation.align_vectors([self.axis], [[0., 0., 1.]])[0]
        wp.config.kernel_cache_dir = str(Path(tempfile.gettempdir()) / 'tomato-stem-warp')
        wp.init()
        self.device = wp.get_device('cuda:0' if device == 'auto' and wp.is_cuda_available()
                                    else 'cpu' if device == 'auto' else device)
        self._newton = newton
        S = self.scale
        h = m.length_m / m.segments
        self.segment_length = h
        q = wp.quat(*self.rod_rotation.as_quat())

        def material_for_length(length):
            bend = m.ei / length * S**2
            twist = bend / (1 + m.poisson_ratio)
            return dict(
                stretch_stiffness=m.ea / length,
                shear_stiffness=m.ea / (2 * (1 + m.poisson_ratio)) / length,
                bend_stiffness=bend, twist_stiffness=twist,
                stretch_damping=.01, shear_damping=.01,
                bend_damping=bend * m.bend_relaxation_s,
                twist_damping=twist * m.bend_relaxation_s,
            )

        with wp.ScopedDevice(self.device):
            builder = newton.ModelBuilder(gravity=wp.vec3(0, 0, 0))
            self.root_index = builder.add_link(
                xform=wp.transform(wp.vec3(0, 0, 0), q), is_kinematic=True,
                label='stem_clamp',
            )
            rod = newton.Rod(
                [wp.vec3(*(self.axis * s * S)) for s in np.linspace(0, m.length_m, m.segments + 1)],
                quaternions=[q] * m.segments, radius=m.radius_m * S,
            )
            self.rod_indices, joints = builder.add_rod(
                rod=rod,
                cfg=newton.ModelBuilder.ShapeConfig(density=m.density_kg_m3 / S**3),
                wrap_in_articulation=False,
                label='flexible_pedicel', **material_for_length(h),
            )
            # Capsule end caps overlap between segments. Assign the physical
            # cylinder mass/inertia explicitly so refinement preserves stem mass.
            segment_mass = m.density_kg_m3 * np.pi * m.radius_m**2 * h
            inertia = segment_mass * np.array([
                (3 * m.radius_m**2 + h**2) / 12,
                (3 * m.radius_m**2 + h**2) / 12,
                m.radius_m**2 / 2,
            ]) * S**2
            for body in self.rod_indices:
                builder.body_mass[body] = segment_mass
                builder.body_inv_mass[body] = 1 / segment_mass
                builder.body_inertia[body] = wp.mat33(np.diag(inertia))
                builder.body_inv_inertia[body] = wp.mat33(np.diag(1 / inertia))
            root_joint = builder.add_joint_rod(
                self.root_index, self.rod_indices[0],
                parent_xform=wp.transform_identity(),
                child_xform=wp.transform(wp.vec3(0, 0, -h * S / 2), wp.quat_identity()),
                label='clamped_half_element', **material_for_length(h / 2),
            )
            self.fruit_index = builder.add_link(
                xform=wp.transform(wp.vec3(*(self.start * S)), wp.quat(*self.rest)),
                label='tomato',
            )
            radius = float(scene['tomato_radius_m'])
            mass = float(scene['tomato_mass_kg'])
            if not np.isfinite([radius, mass]).all() or min(radius, mass) <= 0:
                raise ValueError('fruit radius and mass must be finite and positive')
            builder.add_shape_sphere(
                self.fruit_index, radius=radius * S,
                cfg=newton.ModelBuilder.ShapeConfig(density=mass / (4 * np.pi * (radius * S)**3 / 3)),
            )
            end_rotation = Rotation.from_quat(self.rest).inv() * self.rod_rotation
            tip_joint = builder.add_joint_rod(
                self.rod_indices[-1], self.fruit_index,
                parent_xform=wp.transform(wp.vec3(0, 0, h * S / 2), wp.quat_identity()),
                child_xform=wp.transform(wp.vec3(*(self.local * S)), wp.quat(*end_rotation.as_quat())),
                label='fruit_half_element', **material_for_length(h / 2),
            )
            builder.add_articulation(sorted([root_joint, *joints, tip_joint]))
            builder.color()
            self.model = builder.finalize()
            self.control = self.model.control()
            self.command = wp.zeros(4, dtype=float, device=self.device)
        self.reset()

    def _step(self):
        self.state_0.clear_forces()
        wp.launch(_apply_tip_load, dim=1, inputs=[
            self.state_0.body_q, self.state_0.body_f, self.command,
            self.fruit_index, wp.vec3(*self.local), self.scale,
        ], device=self.device)
        self.solver.step(self.state_0, self.state_1, self.control, None, self.dt)
        self.state_0, self.state_1 = self.state_1, self.state_0

    def reset(self):
        with wp.ScopedDevice(self.device):
            self.command.zero_()
            self.solver = self._newton.solvers.SolverVBD(self.model, iterations=self.material.iterations)
            self.state_0, self.state_1 = self.model.state(), self.model.state()
            self.graph = None
            if self.device.is_cuda:
                # Compile with zero load, then restore both states. Two steps
                # return the double buffers to their original identity.
                self._step()
                self._step()
                for state in (self.state_0, self.state_1):
                    wp.copy(state.body_q, self.model.body_q)
                    state.body_qd.zero_()
                with wp.ScopedCapture(device=self.device) as capture:
                    self._step()
                    self._step()
                self.graph = capture.graph
            self.time = 0.

    def advance(self, force_N: float, *, at: str = 'center', steps: int = 20):
        if not np.isfinite(force_N) or abs(force_N) > .5:
            raise ValueError('force must be finite and between -0.5 and 0.5 N')
        if at not in {'center', 'attachment'}:
            raise ValueError('load point must be center or attachment')
        if isinstance(steps, bool) or not isinstance(steps, int) or not 0 <= steps <= 10000:
            raise ValueError('steps must be an integer between 0 and 10000')
        with wp.ScopedDevice(self.device):
            self.command.assign(np.r_[self.lateral * force_N, float(at == 'attachment')].astype(np.float32))
            if self.graph is not None:
                # Odd requests are advanced first, then re-capture would be
                # needed for the opposite parity. Keep the public GPU boundary explicit.
                if steps % 2:
                    raise ValueError('CUDA graph stepping requires an even step count')
                for _ in range(steps // 2):
                    wp.capture_launch(self.graph)
            else:
                for _ in range(steps):
                    self._step()
            self.time += steps * self.dt
        return self.snapshot(force_N, at)

    def snapshot(self, force_N=0., at='center'):
        poses = self.state_0.body_q.numpy().copy()
        poses[:, :3] /= self.scale
        p, q = poses[self.fruit_index, :3], poses[self.fruit_index, 3:]
        point = p + Rotation.from_quat(q).apply(self.local)
        rods = poses[self.rod_indices]
        rotations = Rotation.from_quat(rods[:, 3:])
        tangents = rotations.apply(np.tile([0., 0., 1.], (len(rods), 1)))
        first = rods[:, :3] - tangents * self.segment_length / 2
        last = rods[:, :3] + tangents * self.segment_length / 2
        # Joint attachment points can differ by the finite shear/stretch strain.
        # Their midpoint gives the displayed section centre; the largest gap
        # is reported independently instead of hiding numerical separation.
        centerline = np.vstack([np.zeros(3), (last[:-1] + first[1:]) / 2, point])
        gaps = np.r_[np.linalg.norm(first[0]), np.linalg.norm(last[:-1] - first[1:], axis=1),
                     np.linalg.norm(last[-1] - point)]
        fruit_tangent = (Rotation.from_quat(q) * Rotation.from_quat(self.rest).inv()).apply(self.axis)
        directors = np.vstack([self.axis, tangents, fruit_tangent])
        angles = np.arccos(np.clip(np.sum(directors[:-1] * directors[1:], axis=1), -1., 1.))
        lengths = np.full(len(angles), self.segment_length)
        lengths[[0, -1]] /= 2
        curvature = angles / lengths
        bend_deg = np.rad2deg(np.arccos(np.clip(np.dot(fruit_tangent, self.axis), -1., 1.)))
        if not np.isfinite(np.r_[poses.ravel(), curvature]).all():
            raise RuntimeError('non-finite rod state; reset the experiment')
        return dict(
            time=self.time, position=p.tolist(), quaternion=q.tolist(), point=point.tolist(),
            force_N=force_N, at=at, point_mm=float(np.dot(point - self.tip_rest, self.lateral) * 1000),
            center_mm=float(np.dot(p - self.start, self.lateral) * 1000), bend_deg=float(bend_deg),
            centerline=centerline.tolist(), curvature_m_inv=curvature.tolist(),
            max_curvature_m_inv=float(curvature.max()), joint_gap_mm=float(gaps.max() * 1000),
            root_drift_mm=float(np.linalg.norm(poses[self.root_index, :3]) * 1000),
        )

    def geometry(self):
        from demos.food.cherry_tomato_pick.backend import load_optional_visual_assets
        root = Path(__file__).resolve().parents[3]
        assets = load_optional_visual_assets(root, self.cfg)
        if 'tomato' not in assets:
            raise ValueError('the configured tomato visual asset is required')
        fruit = assets['tomato']
        m = self.material
        return dict(
            model='flexible', device=str(self.device),
            meshes=[dict(name='tomato', moving=True,
                         vertices=(fruit.vertices + np.asarray(fruit.local_position)).tolist(),
                         faces=fruit.faces.tolist())],
            start=self.start.tolist(), rest=self.rest.tolist(), lateral=self.lateral.tolist(),
            axis=self.axis.tolist(), tip_rest=self.tip_rest.tolist(),
            stem_radius_m=m.radius_m, stem_length_m=m.length_m, segments=m.segments,
            young_modulus_pa=m.young_modulus_pa, ei=m.ei,
            k=3*m.ei/m.length_m**3, kb=m.ei/m.length_m, config=self.config.name,
        )
