"""A counter, two moving arms, and the solved dough surface."""

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from demos.food.meat_cutting.materials import wood_texture
from litchisim.engine.runner import DemoSetup

from litchisim.engine.frontend import HeadlessFrontend
from .gpu import DevicePulling
from .physics import norm
from .robot import Arm


def unit(x):
    return x/np.maximum(norm(x)[...,None], 1e-12)


def box(size, centre):
    mesh = trimesh.creation.box(size)
    mesh.apply_translation(centre)
    return mesh


class Tube:
    def __init__(self, segments, sides=12):
        angle = np.linspace(0, 2*np.pi, sides, endpoint=False)
        self.sin, self.cos = np.sin(angle), np.cos(angle)
        rings = np.arange((segments+1)*sides).reshape(-1, sides)
        a, c = rings[:-1], rings[1:]
        b, d = np.roll(a,-1,axis=1), np.roll(c,-1,axis=1)
        side = np.stack((a,b,c,b,d,c),axis=-1).reshape(-1,3)
        left, right = rings[0], rings[-1]
        end = (segments+1)*sides
        cap0 = np.column_stack((np.full(sides,end), np.roll(left,-1), left))
        cap1 = np.column_stack((np.full(sides,end+1), right, np.roll(right,-1)))
        self.faces = np.vstack((side, cap0, cap1))

    def surface(self, strand):
        points = strand.q
        radius = strand.radii()
        radius = .5*(np.r_[radius,radius[-1]]+np.r_[radius[0],radius])
        tangent = unit(np.vstack((points[1]-points[0], points[2:]-points[:-2], points[-1]-points[-2])))
        radial = np.empty_like(tangent)
        last = np.eye(3)[np.argmin(abs(tangent[0]))]
        for i, direction in enumerate(tangent):
            last = last-direction*(direction @ last)
            if norm(last) < 1e-6:
                last = np.cross(direction,np.eye(3)[np.argmin(abs(direction))])
            last = unit(last)
            radial[i] = last
        binormal = np.cross(tangent,radial)
        normals = radial[:,None,:]*self.cos[None,:,None]+binormal[:,None,:]*self.sin[None,:,None]
        xyz = points[:,None,:]+radius[:,None,None]*normals
        return np.vstack((xyz.reshape(-1,3), points[[0,-1]])), np.vstack((normals.reshape(-1,3),
            -tangent[0], tangent[-1]))


class Scene:
    def __init__(self, cfg, world, resolution):
        self.world, self.camera, self.resolution = world, cfg['render']['camera'], resolution
        self.arms = [Arm(cfg['robot'], side) for side in range(2)]
        self.tube = Tube(world.strand.n)
        floor = world.floor
        self.objects = {'bench': (box([1.55,.98,.090], [0,.075,floor-.062]), (.17,.205,.215)),
            'board': (box([1.08,.65,.018],[0,-.026,floor-.009]), (.31,.18,.105)),
            'ground': (box([3.8,3.6,.055],[0,0,-.062]), (.095,.114,.123))}
        bench_top = floor-.017
        for arm, (x,y,z) in zip(self.arms, cfg['robot']['bases_m']):
            height = z-bench_top
            if height > 0:
                self.objects[arm.name+'_mount'] = (box([.185,.172,height],[x,y,bench_top+height/2]),
                                                  (.105,.123,.130))

    def register(self, frontend):
        for name,(mesh,color) in self.objects.items():
            options = {}
            if name == 'board':
                xy = mesh.vertices[:,:2]
                options = dict(texcoords=(xy-xy.min(0))/np.ptp(xy,axis=0), albedo_texture=wood_texture())
            frontend.add_mesh(name, mesh.vertices, mesh.faces, color=color, solid=True, **options)
        for arm in self.arms:
            arm.register(frontend)
        points, normals = self.tube.surface(self.world.strand)
        add = getattr(frontend, 'add_deformable_mesh', frontend.add_mesh)
        add('dough', points, self.tube.faces, color=(.89,.78,.56), normals=normals, solid=True)
        if hasattr(frontend,'set_source_metadata'):
            frontend.set_source_metadata('dough', {'pbr': {'roughness': .52, 'metallic': 0.}})
        if hasattr(frontend, 'add_camera'):
            width,height = self.resolution
            f = .5*height/np.tan(np.deg2rad(self.camera['vertical_fov_deg'])/2)
            frontend.add_camera('source', width=width, height=height,
                intrinsic_matrix=np.array([[f,0,width/2],[0,f,height/2],[0,0,1]]),
                horizontal_aperture=20.955, vertical_aperture=20.955*height/width,
                focal_length=f*20.955/width, clipping_range_m=(.005,10))

    def snapshot(self, frontend, time):
        if isinstance(frontend, HeadlessFrontend):
            return
        self.world.observe()
        for name in (*self.objects, 'dough'):
            frontend.update_pose(name, (0,0,0), (0,0,0,1))
        for i,arm in enumerate(self.arms):
            arm.snapshot(frontend,self.world.hands[i],self.world.jaw_half_gap(i))
        if hasattr(frontend,'update_mesh'):
            points,normals = self.tube.surface(self.world.strand)
            frontend.update_mesh('dough',points,normals=normals)
        if hasattr(frontend,'update_camera_pose'):
            eye = np.asarray(self.camera['position'])
            direction = unit(np.asarray(self.camera['look_target'])-eye)
            right = unit(np.cross(direction,[0,0,1]))
            rotation = Rotation.from_matrix(np.column_stack((right,np.cross(right,direction),-direction)))
            frontend.update_camera_pose('source',eye,rotation.as_quat())

    def verify(self):
        report = self.world.verify()
        report['robot_position_error_m'] = [a.position_error for a in self.arms]
        report['robot_angle_error_rad'] = [a.angle_error for a in self.arms]
        return report


def build(cfg, *, resolution=(960,720)):
    sim, motion, dough = (cfg[name] for name in ('sim','motion','dough'))
    if sim['dt'] <= 0 or sim['substeps'] < 1 or not 0 < motion['folds'] <= 5:
        raise ValueError('positive simulation timing and one to five folds are required')
    if dough['segments'] % (2**motion['folds']) or dough['segments'] < 8*2**motion['folds']:
        raise ValueError('each final span requires at least eight material segments')
    every = round(1/(cfg['render']['fps']*sim['dt']))
    if every < 1 or not np.isclose(every*sim['dt']*cfg['render']['fps'],1):
        raise ValueError('render frame rate must divide the simulation rate')
    world = DevicePulling(cfg)
    scene = Scene(cfg,world,resolution)
    return DemoSetup(dt=world.dt,duration=world.duration,every=every,register=scene.register,
        step=lambda time,inputs: world.step(),snapshot=scene.snapshot,verify=scene.verify,runtime_backend=world)
