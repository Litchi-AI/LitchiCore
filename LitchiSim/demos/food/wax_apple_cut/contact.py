"""Newton contact dynamics coupled to the fruit-local Warp cut volume.

Both hands are position-controlled kinematic boundaries. The free knife, fruit and its
fragments are free bodies, supported solely by solved contacts and friction.
The unsevered fruit uses a convex collision surface; the cutting blade erodes
the volume separately. Once severed, both fragments also collide with the
dynamic blade. Hand-tool contacts support the knife from pickup onward.
No grasp weld, tool pose assignment, or separation kick is applied.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.backend.newton_rigid import (
    NewtonRigidSolver, RigidBodySpec, RigidContactConfig, RigidContactSensorSpec,
)
from litchisim.engine.robot.workcell.kinematics import TACTILE_FINGERS


from .device import ContactStep


class _ContactFilters:
    """Prescribed boundaries cannot resolve collisions against each other."""
    linked_body_indices = ()

    def __init__(self, hand_contacts=True, knife_contacts=True, separated=False):
        self.hand_contacts = bool(hand_contacts)
        self.knife_contacts = bool(knife_contacts)
        self.separated = separated

    def validate(self, bodies):
        pass

    def add_to_builder(self, builder, newton, body_indices, bodies):
        # Retain the complete pre-cut asset template for Newton world replication.
        self.builder = builder
        # A finite elastomer patch resists twisting/rolling as well as slip.
        # The default three-dimensional point cone omits those moments.
        # Contacts combine both shapes' modes. Keep sliding-only surfaces
        # free of zero-strength torsional and rolling constraints.
        modes = newton.ShapeFrictionMode
        for i in range(builder.shape_count):
            mode = int(modes.SLIDING)
            if builder.shape_material_mu_torsional[i] > 0:
                mode |= int(modes.SLIDING_TORSIONAL)
            if builder.shape_material_mu_rolling[i] > 0:
                mode |= int(modes.SLIDING_ROLLING)
            builder.shape_material_friction_mode[i] = mode
        prescribed = {body_indices[i] for i, body in enumerate(bodies) if body.kinematic}
        shapes = [i for i, body in enumerate(builder.shape_body) if body in prescribed]
        for k, a in enumerate(shapes):
            for b in shapes[k + 1:]:
                builder.add_shape_collision_filter_pair(a, b)
        if not self.hand_contacts:
            hand = {body_indices[i] for i, body in enumerate(bodies) if body.name.startswith('support_')}
            fruit = {body_indices[i] for i, body in enumerate(bodies) if body.name.startswith('fruit_')}
            for a, body_a in enumerate(builder.shape_body):
                for b, body_b in enumerate(builder.shape_body):
                    if body_a in hand and body_b in fruit:
                        builder.add_shape_collision_filter_pair(a, b)

        knife = body_indices[next(i for i, b in enumerate(bodies) if b.name == 'knife_contact')]
        excluded = {body_indices[i] for i,b in enumerate(bodies)
                    if (not self.separated and b.name.startswith('fruit_'))
                    or (not self.knife_contacts and b.name.startswith('tool_hand_'))}
        for a, body_a in enumerate(builder.shape_body):
            for b, body_b in enumerate(builder.shape_body):
                if body_a == knife and body_b in excluded:
                    builder.add_shape_collision_filter_pair(a, b)

    def bind(self, solver):
        pass


class FruitContactWorld:
    def __init__(self, volume, kin, cfg, knife_mesh, knife_pose, cut_profile):
        self.volume, self.kin, self.cfg = volume, kin, cfg
        self.options = cfg.get('contact', {})
        self.dt = float(cfg['sim']['dt'])
        self.cache = Path(self.options.get('cache_dir', 'outputs/cache/wax_apple_contact'))
        self.cache.mkdir(parents=True, exist_ok=True)
        self.separated = False
        self.origins = [np.asarray(cfg['fruit']['position'], dtype=float)]
        self.vertex_piece = None
        self.initial_center = self.origins[0].copy()
        self.cut_profile = cut_profile
        self.knife_mesh, self.knife_pose = knife_mesh, knife_pose
        self.hand_parts = {}
        self.finger_bodies = {f: [] for f in TACTILE_FINGERS}
        for geom in range(kin.hand.ngeom):
            if kin.hand.geom_group[geom] < 3 or kin.hand.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            name = mujoco.mj_id2name(kin.hand, mujoco.mjtObj.mjOBJ_GEOM, geom)
            v, f = kin._compiled_mesh(kin.hand, int(kin.hand.geom_dataid[geom]))
            label = 'support_' + name
            self.hand_parts[label] = (geom, self._mesh_path(trimesh.Trimesh(v, f, process=False)))
            for finger in TACTILE_FINGERS:
                if finger in name:
                    self.finger_bodies[finger].append(label)
        self.tool_parts = {}
        self.tool_finger_bodies = {f: [] for f in TACTILE_FINGERS}
        for geom in range(kin.right_hand.ngeom):
            if kin.right_hand.geom_group[geom] < 3 or kin.right_hand.geom_type[geom] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            name = mujoco.mj_id2name(kin.right_hand, mujoco.mjtObj.mjOBJ_GEOM, geom)
            v, f = kin._compiled_mesh(kin.right_hand, int(kin.right_hand.geom_dataid[geom]))
            label = 'tool_hand_' + name
            self.tool_parts[label] = (geom, self._mesh_path(trimesh.Trimesh(v, f, process=False)))
            for finger in TACTILE_FINGERS:
                # The fifth metacarpal is the ulnar palm, not a flexing
                # phalanx. Keep its opposing force out of finger feedback.
                if finger in name and name != 'left_pinky_MC':
                    self.tool_finger_bodies[finger].append(label)
        self.knife_forces = {f: 0. for f in TACTILE_FINGERS}
        self.knife_force_vectors = {f: np.zeros(3) for f in TACTILE_FINGERS}
        self.knife_palm_force = 0.
        self.knife_palm_vector = np.zeros(3)
        self.max_knife_force = 0.
        self.right_fruit_force = 0.
        self.max_right_fruit_force = 0.
        self.knife_velocity = None
        # Separate convex handle/blade colliders avoid a whole-tool hull
        # filling the narrow waist. Both belong to one free rigid body.
        self.knife_colliders = tuple(self._mesh_path(trimesh.Trimesh(
            vertices=knife_mesh.vertices[mask], process=False).convex_hull)
            for mask in [knife_mesh.vertices[:, 1] < -0.025, knife_mesh.vertices[:, 1] >= -0.025])
        board = cfg['scene']
        board_top = float(board['board_center'][2] + board['board_size'][2]/2)
        table_top = float(board['table_center'][2] + board['table_size'][2]/2)
        blade_low = float(knife_mesh.vertices[knife_mesh.vertices[:,1]>=-0.025,2].min())
        self.rack_parts = []
        # Two small cradles on the inner side of the table. No plate or post
        # occupies the foreground or the space wrapped by the four fingers.
        sleeve = cfg['knife']['grip_sleeve']
        sections = np.asarray(sleeve['sections_y_radius'],dtype=float)
        butt_floor = float(sleeve['center_z']) - float(sleeve['radius']) * np.interp(sections[1,0]+0.004,sections[:,0],sections[:,1])
        for y, top, width in [(0.040, blade_low, 0.018), (float(sections[1,0]), butt_floor, 0.008)]:
            xy = knife_pose[:2,3] + [0.,y]
            on_board = np.all(np.abs(xy-np.asarray(board['board_center'][:2])) < np.asarray(board['board_size'][:2])/2)
            floor = board_top if on_board else table_top
            height = knife_pose[2,3] + top - floor
            self.rack_parts.append((np.array([0.012,width,height]),np.r_[xy,floor+height/2]))
            self.rack_parts.append((np.array([0.030,width+0.010,0.006]),np.r_[xy,floor+0.003]))
        # Blade-only guide cheeks leave the handle and all fingers unobstructed.
        for sign in [-1.,1.]:
            height = float(np.ptp(knife_mesh.vertices[knife_mesh.vertices[:,1]>=-0.025,2]))+0.003
            size = np.array([0.003,0.040,height])
            center = knife_pose[:3,3]+np.array([sign*0.0053,0.040,blade_low+height/2])
            self.rack_parts.append((size,center))
        self.hand_forces = {f: 0. for f in TACTILE_FINGERS}
        self.hand_force_vectors = {f: np.zeros(3) for f in TACTILE_FINGERS}
        self.max_hand_force = 0.
        self.initial_volume = abs(trimesh.Trimesh(volume.vertices, volume.faces, process=False).volume)
        self.mass = float(self.options.get('fruit_mass_kg', 0.06))
        self._meshes = [trimesh.Trimesh(volume.vertices - self.initial_center, volume.faces, process=False)]
        self._build([(self.initial_center, np.array([0., 0., 0., 1.]))])

    def _mesh_path(self, mesh):
        hull = mesh.convex_hull
        data = hull.export(file_type='ply')
        path = self.cache / (hashlib.sha256(data).hexdigest() + '.ply')
        if not path.exists():
            path.write_bytes(data)
        return path

    def _poses(self):
        poses = {name: self.kin.hand_geom_pose(geom) for name, (geom, _) in self.hand_parts.items()}
        poses.update({name: self.kin._right_hand_geom_pose(geom) for name, (geom, _) in self.tool_parts.items()})
        return poses

    def _build(self, fruit_poses, velocities=None):
        scene = self.cfg['scene']
        if self.separated:
            # The contact graph recorded the last solved boundary targets.
            # The host kinematic mirror is refreshed only on visual frames.
            points = self.interval.previous.numpy()
            poses = {name: (value[:3], value[3:]) for name, value in
                     zip(self.interval.names, points, strict=True)}
        else:
            poses = self._poses()
        specs = [RigidBodySpec(
            name='cutting_board_contact',
            mesh_path=self._mesh_path(trimesh.creation.box(extents=scene['board_size'])),
            init_pos=tuple(scene['board_center']), kinematic=True,
            collision_geometry_kinds=('convex_hull',),
            friction=(float(self.options.get('board_friction', 0.7)), 0., 0.),
        )]
        specs.append(RigidBodySpec(name='table_contact',
            mesh_path=self._mesh_path(trimesh.creation.box(extents=scene['table_size'])),
            init_pos=tuple(scene['table_center']),kinematic=True,
            collision_geometry_kinds=('convex_hull',),friction=(0.7,0.,0.)))
        self.fruit_indices = []
        for i, (mesh, pose) in enumerate(zip(self._meshes, fruit_poses, strict=True)):
            self.fruit_indices.append(len(specs))
            specs.append(RigidBodySpec(
                name=f'fruit_{i}', mesh_path=self._mesh_path(mesh),
                init_pos=tuple(pose[0]), init_quat_xyzw=tuple(pose[1]),
                center_origin=False, mass_kg=self.mass * abs(mesh.volume) / self.initial_volume,
                collision_geometry_kinds=('convex_hull',),
                friction=(float(self.options.get('fruit_friction', 0.8)), 0., 0.),
            ))
        for i,(size,center) in enumerate(self.rack_parts):
            specs.append(RigidBodySpec(name=f'knife_rack_{i}', mesh_path=self._mesh_path(trimesh.creation.box(extents=size)),
                init_pos=tuple(center),kinematic=True,collision_geometry_kinds=('convex_hull',),friction=(0.5,0.,0.)))
        self.knife_index = len(specs)
        specs.append(RigidBodySpec(name='knife_contact', mesh_path=self._mesh_path(self.knife_mesh),
            init_pos=tuple(self.knife_pose[:3,3]), init_quat_xyzw=tuple(Rotation.from_matrix(self.knife_pose[:3,:3]).as_quat()),
            center_origin=False, mass_kg=float(self.options.get('knife_mass_kg', 0.10)),
            collision_mesh_paths=self.knife_colliders, collision_geometry_kinds=('convex_hull','convex_hull'),
            collision_mass_fractions=(0.4,0.6), friction=(float(self.options.get('knife_friction',0.8)),0.008,0.006)))
        self.driven_indices = []
        self.driven_names = list(poses)
        self.driven_com = {}
        for name in self.driven_names:
            self.driven_indices.append(len(specs))
            path = (self.hand_parts if name.startswith('support_') else self.tool_parts)[name][1]
            self.driven_com[name] = trimesh.load(path, force='mesh', process=False).center_mass
            specs.append(RigidBodySpec(
                name=name, mesh_path=path, init_pos=tuple(poses[name][0]),
                init_quat_xyzw=tuple(poses[name][1]), kinematic=True,
                center_origin=False, collision_geometry_kinds=('convex_hull',),
                friction=(float(self.options.get('hand_friction',1.0)),
                    float(self.options.get('knife_pad_torsional_friction_m',0.008)) if name.startswith('tool_hand_') else float(self.options.get('pad_torsional_friction_m',0.004)),
                    float(self.options.get('knife_pad_rolling_friction_m',0.006)) if name.startswith('tool_hand_') else float(self.options.get('pad_rolling_friction_m',0.002))),
            ))
        sensors = [RigidContactSensorSpec(
            name=finger, sensing_bodies=self.finger_bodies[finger],
            counterpart_bodies=[f'fruit_{i}' for i in range(len(self._meshes))],
        ) for finger in TACTILE_FINGERS]
        sensors += [RigidContactSensorSpec(name='knife_'+finger,
            sensing_bodies=self.tool_finger_bodies[finger], counterpart_bodies=['knife_contact']) for finger in TACTILE_FINGERS]
        sensors.append(RigidContactSensorSpec(name='knife_palm',
            sensing_bodies=[name for name in self.tool_parts if name in ('tool_hand_left_hand_C_MC','tool_hand_left_pinky_MC')],
            counterpart_bodies=['knife_contact']))
        sensors.append(RigidContactSensorSpec(name='right_fruit',sensing_bodies=list(self.tool_parts),
            counterpart_bodies=[f'fruit_{i}' for i in range(len(self._meshes))]))
        self.solver = NewtonRigidSolver(
            specs, dt=self.dt / int(self.options.get('substeps', 4)), substeps=1,
            gravity=tuple(self.cfg['sim']['gravity']),
            contact=RigidContactConfig(mu=0.8, ke=1.e5,
                kd=float(self.options.get('fragment_contact_damping', 250.)) if self.separated else 100., gap=0.0002,
                                       margin=0., is_hydroelastic=False),
            contact_sensors=sensors, solver_kind='newton_mujoco_hydro',
            extensions=[_ContactFilters(self.options.get('hand_collisions', True), self.options.get('knife_hand_collisions', True), self.separated)],
            mujoco_iterations=30, rigid_contact_max=4096, use_capture=False,
        )
        self.interval = ContactStep(self, poses)
        if self.knife_velocity is not None:
            self.solver.set_body_velocities([self.knife_index], *self.knife_velocity)
        if velocities is not None:
            self.solver.set_body_velocities(self.fruit_indices, *velocities)

    @property
    def vertices(self):
        v = self.volume.vertices
        result = np.empty_like(v)
        for i, idx in enumerate(self.fruit_indices):
            pos, quat = self.solver.body_pose(idx)
            mask = np.ones(len(v), dtype=bool) if self.vertex_piece is None else self.vertex_piece == i
            result[mask] = Rotation.from_quat(quat).apply(v[mask] - self.origins[i]) + pos
        return result

    @property
    def piece_separation(self):
        if not self.separated:
            return 0.
        positions = [self.solver.body_pose(i)[0] for i in self.fruit_indices]
        return float(np.linalg.norm(positions[1] - positions[0]))

    def step(self, controller, diagnostic):
        self.interval.advance(self, controller)
        return self.observe(diagnostic.measure(self))

    def observe(self, sample):
        values = sample['loads']
        accumulated = {name: values[i, :3] for i, name in enumerate(self.interval.sensors)}
        self.right_fruit_force = float(values[self.interval.sensors.index("right_fruit"), 3])
        pos, quat = sample['position'], sample['orientation']
        self.max_right_fruit_force = max(self.max_right_fruit_force,self.right_fruit_force)
        self.hand_force_vectors = {f: accumulated[f] for f in TACTILE_FINGERS}
        self.hand_forces = {f: float(np.linalg.norm(accumulated[f])) for f in TACTILE_FINGERS}
        self.knife_palm_vector = accumulated['knife_palm']
        self.knife_palm_force = float(np.linalg.norm(self.knife_palm_vector))
        self.knife_force_vectors = {f: accumulated['knife_'+f] for f in TACTILE_FINGERS}
        self.knife_forces = {f: float(np.linalg.norm(v)) for f,v in self.knife_force_vectors.items()}
        self.max_knife_force = max(self.max_knife_force, self.knife_palm_force, max(self.knife_forces.values()))
        self.knife_pose = np.eye(4)
        self.knife_pose[:3,:3] = Rotation.from_quat(quat).as_matrix()
        self.knife_pose[:3,3] = pos
        self.max_hand_force = max(self.max_hand_force, max(self.hand_forces.values()))
        return sample

    def apply_blade_sweep(self, *, radius, sweep_samples):
        return self.volume.apply_device_polyline_sweep(
            self.interval.edges, radius=radius, sweep_samples=sweep_samples,
        )

    def split(self):
        """Transfer only when bulk labels also have closed, separate surfaces."""
        v, faces = self.volume.vertices, self.volume.faces
        components, material_labels = self.volume.surface_components()
        if len(components) < 2:
            raise RuntimeError('cut volume has not separated')
        material_piece = np.full(len(v), -1, dtype=int)
        for i, component in enumerate(components[:2]):
            material_piece[material_labels == component.label] = i
        if any(not np.any(material_piece == i) for i in range(2)):
            return False
        centers = np.array([v[material_piece == i].mean(0) for i in range(2)])
        labels = np.full(len(v), -1, dtype=int)
        surface = trimesh.Trimesh(v, faces, process=False)
        patches = trimesh.graph.connected_components(surface.edges_unique, nodes=np.arange(len(v)))
        for patch in patches:
            votes = np.array([np.count_nonzero(material_piece[patch] == i) for i in range(2)])
            # Six-connected voxels can separate before their interpolated
            # boundary loses a diagonal bridge. Continue cutting that bridge.
            if np.all(votes >= 32):
                return False
            piece = int(votes.argmax()) if votes.any() else int(np.argmin(
                np.linalg.norm(centers - v[patch].mean(0), axis=1)))
            # Assign a whole surface island together. Per-vertex fallback
            # labels on tiny cut-edge islands would drop crossing triangles.
            labels[patch] = piece
        before = self.vertices.copy()
        pos, quat = self.solver.body_pose(self.fruit_indices[0])
        rotation = Rotation.from_quat(quat)
        linear, angular = self.solver.body_velocities(self.fruit_indices)
        old_com = pos + rotation.apply(self._meshes[0].convex_hull.center_mass)
        meshes, origins, poses, new_velocities = [], [], [], []
        for i in range(2):
            mask = labels == i
            fragment = trimesh.Trimesh(v, faces[np.all(mask[faces], axis=1)], process=False)
            fragment.remove_unreferenced_vertices()
            if not fragment.is_watertight:
                return False
            origin = np.asarray(fragment.center_mass).copy()
            fragment.apply_translation(-origin)
            p = pos + rotation.apply(origin - self.initial_center)
            com = p + rotation.apply(fragment.convex_hull.center_mass)
            meshes.append(fragment); origins.append(origin); poses.append((p, quat))
            new_velocities.append(linear[0] + np.cross(angular[0], com - old_com))
        self._meshes, self.origins, self.vertex_piece = meshes, origins, labels
        self.knife_velocity = self.solver.body_velocities([self.knife_index])
        self.separated = True
        self._build(poses, (np.array(new_velocities), np.repeat(angular, 2, axis=0)))
        actual_linear, actual_angular = self.solver.body_velocities(self.fruit_indices)
        self.split_transfer = dict(
            maximum_vertex_shift_m=float(np.linalg.norm(self.vertices - before, axis=1).max()),
            inherited_linear_error_m_s=float(np.abs(actual_linear - new_velocities).max()),
            inherited_angular_error_rad_s=float(np.abs(actual_angular - angular).max()),
            component_voxels=[c.voxel_count for c in components[:2]],
            fragment_mass_kg=[self.mass * abs(m.volume) / self.initial_volume for m in meshes],
        )
        if self.split_transfer['maximum_vertex_shift_m'] > 1.e-5:
            raise RuntimeError('fragment transfer moved the visible surface')
        return True
