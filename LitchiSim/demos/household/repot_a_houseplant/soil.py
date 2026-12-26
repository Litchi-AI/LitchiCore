"""Free irregular compost aggregates and an elastic, breakable root network."""
from dataclasses import dataclass

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from litchisim.engine.backend.custom.fibers import FiberParameters


OLD_X, NEW_X = -.133, .087
BENCH = .044
CROWN_Z = .121
ROOT_RADIUS = .036


def round_pot(spec, name, x, radius, height, mass, color):
    """One free open pot. The visible rim and colliding wall share a tapered profile."""
    base = radius * .79
    thickness = .0025
    n = 20
    pot = spec.worldbody.add_body(name=name, pos=[x, 0., BENCH])
    pot.add_freejoint()
    cylinder, box = mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_BOX
    pot.add_geom(name=name + "_bed", type=cylinder, pos=[0., 0., .002],
                 size=[base + thickness, .002, 0.], rgba=color, mass=mass * .35)
    tilt = np.arctan2(radius - base, height)
    angles = np.arange(n) * (2*np.pi/n)
    for i, angle in enumerate(angles):
        unit = np.array([np.cos(angle), np.sin(angle)])
        orient = Rotation.from_euler("Z", angle) * Rotation.from_euler("Y", tilt)
        pot.add_geom(name=f"{name}_wall_{i}", type=box,
                     pos=[*((base+radius)/2+thickness/2)*unit, height/2+.001],
                     quat=orient.as_quat(scalar_first=True), mass=mass*.65/n,
                     size=[thickness/2, (radius+thickness)*np.tan(np.pi/n), (height-.002)/(2*np.cos(tilt))],
                     rgba=[0.,0.,0.,0.])
    # Revolve an open shell, including a rolled rim, using the same inner dimensions.
    profile = [(base, .003), (radius, height-.004), (radius, height),
               (radius+.0037, height+.001), (radius+.0046,height-.002),
               (radius+.003,height-.006), (base+.0025,0.), (base, .003)]
    rings, segs = [], 48
    for r, z in profile:
        rings.extend([(r*np.cos(a),r*np.sin(a),z) for a in np.arange(segs)*2*np.pi/segs])
    faces=[]
    for i in range(len(profile)-1):
        for j in range(segs):
            lo=i*segs+j; next_lo=i*segs+(j+1)%segs
            faces.extend([(lo,lo+segs,next_lo),(next_lo,lo+segs,next_lo+segs)])
    mesh = spec.add_mesh(name=name+"_shell", uservert=np.ravel(rings), userface=np.ravel(faces))
    pot.add_geom(name=name+"_outside", type=mujoco.mjtGeom.mjGEOM_MESH, meshname=mesh.name,
                 rgba=color, contype=0, conaffinity=0, mass=0.)


def root_anchors(spec):
    body = spec.body("plant")
    rng = np.random.default_rng(197)
    points = []
    for i in range(9):
        angle = 2*np.pi*i/9 + .14*rng.normal()
        unit = np.array([np.cos(angle), np.sin(angle)])
        branch = np.array([*.014*unit, -.020-rng.uniform(0,.004)])
        end = np.array([*rng.uniform(.022,.030)*unit, -.039-rng.uniform(0,.016)])
        tip = end + [*rng.uniform(.001,.006)*unit, -.008]
        for j,(a,b) in enumerate(((np.array([0,0,-.001]),branch),(branch,end),(end,tip))):
            body.add_geom(name=f"root_{i}_{j}",type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                          fromto=[*a,*b],size=[(.0024,.00165,.0009)[j],0.,0.], mass=.00012,
                          rgba=[.49,.35,.205,1.])
        points.extend([branch,end])
    return np.array(points)


def aggregates(spec):
    """Seed true convex clods of varied sizes; settling establishes the contact network."""
    rng = np.random.default_rng(821)
    radii = [.0051, .0059, .0060, .0065, .0070, .0050, .0063, .0065]
    colors = [[.135,.076,.040],[.18,.094,.045],[.24,.144,.073],[.155,.088,.047],
              [.215,.129,.070],[.58,.51,.37],[.28,.19,.112],[.112,.073,.040]]
    for j,r in enumerate(radii):
        dirs=rng.normal(size=(19,3))
        dirs/=np.linalg.norm(dirs,axis=1)[:,None]
        points=dirs*(r*rng.uniform(.82,1.20,len(dirs)))[:,None]*[1.05,.93,1.]
        hull=ConvexHull(points)
        faces=hull.simplices.copy()
        for k,(i1,i2,i3) in enumerate(faces):
            normal=np.cross(points[i2]-points[i1],points[i3]-points[i1])
            if normal @ hull.equations[k,:3] < 0:
                faces[k]=[i1,i3,i2]
        spec.add_mesh(name=f"clod_mesh_{j}",uservert=points.ravel(),userface=faces.ravel())
    names, seeded, old = [], [], []
    for which,(x,inner,layers) in enumerate(((OLD_X,.041,6),(NEW_X,.060,5))):
        for layer in range(layers):
            for col in range(-6,7):
                for row in range(-6,7):
                    dx=(col+.5*((row+layer)%2))*.0133
                    dy=row*.0117+(layer%2)*.0032
                    radius=np.hypot(dx,dy)
                    max_r=inner*.8+min(layer/7,1)*.16*inner
                    if radius > max_r-.003:
                        continue
                    # The new pot has a loose bed and a bank of mix on its
                    # far side. A hand will draw that bank toward the roots.
                    if which and layer>1 and not (dy>.004+(layer-2)*.007 or radius>.038+(layer-2)*.004):
                        continue
                    if not which and radius<.008 and layer>3:
                        continue
                    xyz=np.array([x+dx,dy,BENCH+.010+layer*.0107])+rng.uniform(-.001,.001,3)
                    j=int(rng.choice(len(radii),p=[.13,.18,.16,.13,.12,.055,.105,.12]))
                    i=len(names); name=f"aggregate_{i:02d}"
                    body=spec.worldbody.add_body(name=name,pos=xyz,
                             quat=Rotation.random(random_state=rng).as_quat(scalar_first=True))
                    body.add_freejoint()
                    body.add_geom(name=name,type=mujoco.mjtGeom.mjGEOM_MESH,meshname=f"clod_mesh_{j}",
                                  rgba=[*colors[j],1.],contype=0,conaffinity=0,mass=0.)
                    mass=4*np.pi*radii[j]**3*900/3
                    # Two overlapping round lobes approximate each rough clod's
                    # collision envelope and resist rolling on a level surface.
                    for side in (-1,1):
                        body.add_geom(name=name+("_a" if side<0 else "_b"),
                                      type=mujoco.mjtGeom.mjGEOM_SPHERE,
                                      pos=[side*.28*radii[j],0.,0.],size=[.76*radii[j],0.,0.],
                                      mass=.5*mass,rgba=[0.,0.,0.,0.],friction=[.70,.0002,.00005])
                    names.append(name); seeded.append(xyz); old.append(which==0)
    return names, np.array(seeded), np.array(old)


@dataclass
class RootSoil:
    anchor_local: np.ndarray
    names: list
    rest: np.ndarray
    source: np.ndarray
    strength: float

    def bind(self, world):
        self.plant = world.data.body("plant")
        self.ids = np.array([world.model.body(n).id for n in self.names])
        self.root_id = world.model.body("plant").id
        self.params = FiberParameters(fiber_damping_N_s_m=.006, fiber_longitudinal_N_m=12.,
                                      fiber_transverse_N_m=7.)
        initial_anchors = self.anchor_local + self.plant.xpos
        delta = self.rest[:,None,:]-initial_anchors
        distance=np.linalg.norm(delta,axis=2)
        nearest=np.argmin(distance,axis=1)
        radius=np.linalg.norm(self.rest[:,:2]-[OLD_X,0.],axis=1)
        bound=self.source & (distance.min(axis=1)<.0165) & (radius<ROOT_RADIUS)
        self.bound_ids=np.flatnonzero(bound)
        n=len(self.anchor_local)
        self.edges=np.column_stack((nearest[bound], n+self.bound_ids))
        self.rest_lengths=distance[self.bound_ids,nearest[bound]]
        # Individual attachment lengths vary across the root system.
        rng=np.random.default_rng(72)
        self.break_at=self.strength*rng.uniform(.009,.022,len(self.edges))
