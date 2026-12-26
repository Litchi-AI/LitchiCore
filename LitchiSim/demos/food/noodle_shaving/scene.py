"""A supported soft dough volume, Panda shaver and receiving basin."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.spatial.transform import Rotation
import trimesh

from demos.food.meat_cutting.materials import wood_texture
from litchisim.engine.robot.panda import EE_LINK
from litchisim.engine.runner import DemoSetup

from .geometry import unit
from .physics import NoodleWorld


IDENTITY = (0.0, 0.0, 0.0, 1.0)


def validate(cfg):
    sim, dough, bowl, knife = (cfg[key] for key in ('sim', 'dough', 'bowl', 'knife'))
    counts = (sim['substeps'], sim['iterations'], sim['topology_every'], cfg['render']['every'])
    if sim['dt'] <= 0 or sim['duration'] <= 0 or min(counts) < 1 or sim['substeps'] % 2:
        raise ValueError('positive timing, iterations and an even substep count are required')
    if not 0 < sim.get('flight_query_gap_m', .014) < np.inf:
        raise ValueError('flight query gap must be finite and positive')
    depth = np.asarray(dough['depth_levels'])
    if len(depth) < 3 or depth[0] != 0 or depth[-1] != 1 or not (np.diff(depth) > 0).all():
        raise ValueError('depth levels must strictly increase from zero to one')
    if min(dough['size_m']) <= 0 or min(dough['cells']) < 2 or not 0 < dough['poisson_ratio'] < .5:
        raise ValueError('invalid dough dimensions, resolution or Poisson ratio')
    if min(dough[key] for key in ('density_kg_m3', 'young_pa', 'contact_radius_m')) <= 0:
        raise ValueError('positive material parameters are required')
    paths = np.asarray(knife['strokes_m'])
    if paths.ndim != 2 or paths.shape[0] == 0 or paths.shape[1] != 2 or not np.isfinite(paths).all():
        raise ValueError('provide a finite pair of transverse endpoints for each blade stroke')
    if 'park_y_m' in knife and not np.isfinite(knife['park_y_m']):
        raise ValueError('blade park position must be finite')
    if not 0 < bowl['floor_m'] < bowl['rim_m'] or bowl['inner_radius_m'] <= 0:
        raise ValueError('invalid basin radius or heights')
    if 'water_height_m' in bowl and not bowl['floor_m'] < bowl['water_height_m'] < bowl['rim_m']:
        raise ValueError('water must be between the basin floor and rim')
    if min(knife[k] for k in ('approach_s', 'shave_s', 'follow_s', 'return_s', 'reset_lift_m', 'depth_m')) <= 0:
        raise ValueError('positive shaving phases, depth and reset clearance are required')


def box(size, position):
    mesh = trimesh.creation.box(extents=size)
    mesh.apply_translation(position)
    return mesh


class Scene:
    def __init__(self, world, camera, resolution):
        self.world, self.camera, self.resolution = world, camera, resolution
        d = world.dough
        self.paddle = box([d.length+.025, d.width+.023, .012], [0, 0, -.007])
        self.paddle.vertices = d.world(self.paddle.vertices)
        legs = []
        for x in (-.104, -.030):
            for y in (-.048, .048):
                anchor = d.world([x, y, -.011])
                legs.append(box([.020, .018, anchor[2]], [anchor[0], anchor[1], anchor[2]/2]))
        self.fixture = trimesh.util.concatenate(legs)
        self.counter = box([1.80, 1.48, .054], [.40, -.08, -.027])
        self.static_names = ('worktop', 'paddle', 'stand', 'basin', 'dough', 'cut_faces')
        self.tool_names = ('shaving_blade', 'shaver_handle', 'shaver_shank')
        exterior = world.grid.exterior
        self.outer_corners, index = np.unique(exterior, return_inverse=True)
        self.outer_triangles = index.reshape(-1, 3)
        capacity = int(world.cfg['render'].get('cut_interface_capacity', 1500))
        self.cut_triangles = np.arange(capacity*12, dtype=np.int32).reshape(-1, 3)
        self.skin_topology = None
        self.water = world.bowl.water_mesh() if world.bowl.water_height is not None else None
        self.impacts = {}
        if self.water is not None:
            self.static_names += ('water',)
            self.water_top = np.isclose(self.water.vertices[:, 2], world.bowl.water_height)

    def water_surface(self, time):
        world = self.world
        points = self.water.vertices.copy()
        normals = self.water.vertex_normals.copy()
        if world.strips:
            xyz = world.state.particle_q.numpy()
            for nodes, weights in world.strips:
                surface = world.bowl.water_height
                strip = xyz[nodes]
                in_bowl = np.linalg.norm(strip[:, :2]-world.bowl.center, axis=1) < world.bowl.water_radius
                hit = in_bowl & (strip[:, 2] < surface)
                # A strip's rest vertex at its rear survives later stock cuts.
                key = int(world.topology.source_corners[nodes].min())
                if hit.any() and key not in self.impacts:
                    self.impacts[key] = (time, np.average(strip[hit, :2], weights=weights[hit], axis=0))
        xy = points[self.water_top, :2]
        elevation = np.zeros(len(xy))
        slopes = np.zeros_like(xy)
        for started, centre in self.impacts.values():
            age = time-started
            if age < 0 or age > 1.35:
                continue
            offset = xy-centre
            radius = np.linalg.norm(offset, axis=1)
            delta = radius-.22*age
            envelope = .0030*np.exp(-3.4*age-.5*(delta/.030)**2)
            phase = 150*delta
            elevation += envelope*np.sin(phase)
            gradient = envelope*(150*np.cos(phase)-delta/.030**2*np.sin(phase))
            slopes += unit(offset)*gradient[:, None]
        radius = np.linalg.norm(xy-world.bowl.center, axis=1)
        mask = np.clip((world.bowl.water_radius-radius)/.018, 0, 1)
        points[self.water_top, 2] += elevation*mask
        normals[self.water_top] = unit(np.column_stack((-slopes*mask[:, None], np.ones(len(xy)))))
        return points, normals

    def smooth_skin(self, q):
        world = self.world
        top = world.topology
        if top is not self.skin_topology:
            faces = top.corners[np.vstack((world.grid.exterior, world.cut_faces))]
            edges = np.vstack((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
            edges = np.unique(np.vstack((edges, edges[:, ::-1])), axis=0)
            a, b = edges.T
            rest = world.grid.rest_corners[top.source_corners]
            weight = 1/np.maximum(np.linalg.norm(rest[a]-rest[b], axis=1), .002)
            shape = (len(rest), len(rest))
            self.skin_weights = coo_matrix((weight, (a, b)), shape=shape).tocsr()
            self.skin_counts = np.maximum(np.asarray(self.skin_weights.sum(axis=1)), 1)
            self.skin_topology = top
        points = q[top.source_corners]
        paired = q[world.cut_faces].reshape(-1, 2, 6, 3).mean(axis=2)
        opened = np.linalg.norm(paired[:, 0]-paired[:, 1], axis=1) > .00050
        selected = np.unique(top.corners[world.cut_faces[np.repeat(opened, 4)]])
        movement = .45*((self.skin_weights @ points)/self.skin_counts-points)[selected]
        length = np.maximum(np.linalg.norm(movement, axis=1, keepdims=True), 1e-12)
        points[selected] += movement*np.minimum(1, .00115/length)
        return points[top.corners]

    def surfaces(self):
        world = self.world
        q = self.smooth_skin(world.corner_positions())
        faces = world.grid.exterior
        node_ids = world.topology.corners[faces]
        a, b, c = q[faces].transpose(1, 0, 2)
        outer_normals = np.zeros((len(world.topology.source_corners), 3), dtype=np.float32)
        np.add.at(outer_normals, node_ids.ravel(), np.repeat(np.cross(b-a, c-a), 3, axis=0))
        normals = unit(outer_normals)[world.topology.corners[self.outer_corners]]
        yield 'dough', q[self.outer_corners], self.outer_triangles, normals

        interior = np.broadcast_to(world.dough.origin, (self.cut_triangles.size, 3)).astype(np.float32).copy()
        directions = np.zeros_like(interior)
        directions[:, 2] = 1.0
        triangles = q[world.cut_faces]
        if len(triangles) > len(self.cut_triangles):
            raise RuntimeError('cut surface exceeds render.cut_interface_capacity')
        if len(triangles):
            groups = triangles.reshape(-1, 2, 6, 3)
            centres = groups.mean(axis=2)
            opened = np.linalg.norm(centres[:, 0]-centres[:, 1], axis=1) > .00008
            tri_normals = unit(np.cross(triangles[:, 1]-triangles[:, 0], triangles[:, 2]-triangles[:, 0]))
            triangles[~np.repeat(opened, 4)] = triangles[~np.repeat(opened, 4), :1]
            interior[:triangles.size//3] = triangles.reshape(-1, 3)
            directions[:triangles.size//3] = np.repeat(tri_normals, 3, axis=0)
        yield 'cut_faces', interior, self.cut_triangles, directions

    def register(self, frontend):
        dynamic = getattr(frontend, 'update_mesh', None) is not None
        add = frontend.add_deformable_mesh if dynamic else frontend.add_mesh
        paddle = self.world.dough.local(self.paddle.vertices)
        uv = (paddle[:, :2]-paddle[:, :2].min(0))/np.ptp(paddle[:, :2], axis=0)
        frontend.add_mesh('paddle', self.paddle.vertices, self.paddle.faces, solid=True,
                          texcoords=uv, albedo_texture=wood_texture())
        static = (('worktop', self.counter, (.122, .145, .149)), ('stand', self.fixture, (.09, .12, .13)),
                  ('basin', self.world.bowl_mesh, (.075, .23, .27)))
        for name, mesh, color in static:
            frontend.add_mesh(name, mesh.vertices, mesh.faces, color=color, solid=True, normals=mesh.vertex_normals)
        for name, points, triangles, normals in self.surfaces():
            add(name, points, triangles, normals=normals, solid=True, color=(.83, .70, .48))
        if self.water is not None:
            points, normals = self.water_surface(0.)
            add('water', points, self.water.faces, normals=normals, solid=True, color=(.31, .46, .47))
        arm = self.world.arm
        for name, _, points, faces, color in arm.visuals:
            frontend.add_mesh(name, points, faces, vertex_colors=color, color=(.8, .82, .84), solid=True)
        for name, mesh, color in zip(self.tool_names, (arm.blade, arm.handle, arm.shank),
                                    ((.57, .64, .67), (.08, .064, .052), (.43, .48, .50))):
            frontend.add_mesh(name, mesh.vertices, mesh.faces, color=color, solid=True)
        metadata = getattr(frontend, 'set_source_metadata', None)
        if metadata:
            for name, roughness, metallic in (('shaving_blade', .24, .73), ('shaver_shank', .31, .65),
                    ('basin', .26, .08), ('dough', .61, 0.), ('cut_faces', .52, 0.)):
                metadata(name, {'pbr': {'roughness': roughness, 'metallic': metallic}})
        if hasattr(frontend, 'add_camera'):
            width, height = self.resolution
            fy = .5*height / np.tan(np.deg2rad(self.camera['vertical_fov_deg'])/2)
            frontend.add_camera('source', width=width, height=height,
                intrinsic_matrix=np.array([[fy, 0, width/2], [0, fy, height/2], [0, 0, 1]]),
                horizontal_aperture=20.955, vertical_aperture=20.955*height/width,
                focal_length=fy*20.955/width, clipping_range_m=(.005, 10))

    def snapshot(self, frontend, time):
        arm, poses = self.world.arm, self.world.poses
        for name in self.static_names:
            frontend.update_pose(name, (0, 0, 0), IDENTITY)
        for name, link in [(part[0], part[1]) for part in arm.visuals] + [(name, EE_LINK) for name in self.tool_names]:
            pose = poses[link]
            frontend.update_pose(name, pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat())
        update = getattr(frontend, 'update_mesh', None)
        if update:
            for name, points, _, normals in self.surfaces():
                update(name, points, normals=normals)
            if self.water is not None:
                points, normals = self.water_surface(time)
                update('water', points, normals=normals)
        if hasattr(frontend, 'update_camera_pose'):
            eye = np.asarray(self.camera['position'])
            forward = unit(np.asarray(self.camera['look_target'])-eye)
            right = unit(np.cross(forward, [0, 0, 1]))
            rotation = Rotation.from_matrix(np.column_stack((right, np.cross(right, forward), -forward)))
            frontend.update_camera_pose('source', eye, rotation.as_quat())


def build(cfg, *, resolution=(960, 720)):
    validate(cfg)
    world = NoodleWorld(cfg)
    scene = Scene(world, cfg['render']['camera'], resolution)
    return DemoSetup(dt=world.dt, duration=cfg['sim']['duration'], every=cfg['render']['every'],
        register=scene.register, step=lambda time, inputs: world.step(), snapshot=scene.snapshot,
        verify=world.verify, runtime_backend=world)
