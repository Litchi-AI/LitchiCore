"""Runner and snapshot adapters for named rigid MuJoCo fixture primitives."""
from math import isfinite
from numbers import Integral

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh

from litchisim.engine.runner import DemoSetup
from litchisim.engine.frontend import HeadlessFrontend


def positive(value, name):
    value = float(value)
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")
    return value


def fixture_spec(path, cfg):
    spec = mujoco.MjSpec.from_file(str(path))
    spec.option.timestep = positive(cfg["sim"]["dt"], "sim.dt")
    return spec


def fixture_setup(cfg, world, *, textures=None, materials=None, smooth=(), substeps=1,
                  observe=None, validate=None):
    """GPU fixtures can refresh the visible pose on demand and check the full batch at exit."""
    duration = positive(cfg["sim"]["duration"], "sim.duration")
    every = cfg["render"]["every"]
    if isinstance(every, bool) or not isinstance(every, Integral) or every < 1:
        raise ValueError("render.every must be a positive integer")
    model, data = world.model, world.data
    # The official hand provides separate visual and collision meshes.
    # Zero-alpha colliders continue to participate in the native solve.
    visible = [(i, model.geom(i).name) for i in range(model.ngeom) if model.geom_rgba[i, 3] > 0.]

    def register(frontend):
        images = {}
        for i, name in visible:
            size = model.geom_size[i]
            kind = int(model.geom_type[i])
            if kind == mujoco.mjtGeom.mjGEOM_BOX:
                mesh = trimesh.creation.box(extents=2 * size)
            elif kind == mujoco.mjtGeom.mjGEOM_CYLINDER:
                mesh = trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=64)
            elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
                mesh = trimesh.creation.capsule(radius=size[0], height=2 * size[1], count=[12, 16])
                mesh.apply_translation(-mesh.bounds.mean(axis=0))
            elif kind == mujoco.mjtGeom.mjGEOM_MESH:
                idx = model.geom_dataid[i]
                v, n = model.mesh_vertadr[idx], model.mesh_vertnum[idx]
                f, m = model.mesh_faceadr[idx], model.mesh_facenum[idx]
                mesh = trimesh.Trimesh(model.mesh_vert[v:v+n], model.mesh_face[f:f+m], process=False)
            elif kind in (int(mujoco.mjtGeom.mjGEOM_ELLIPSOID), int(mujoco.mjtGeom.mjGEOM_SPHERE)):
                mesh = trimesh.creation.icosphere(subdivisions=2)
                mesh.apply_scale(size if kind == mujoco.mjtGeom.mjGEOM_ELLIPSOID else size[0])
            else:
                raise ValueError(f"unsupported fixture geometry {name!r}: {kind}")
            appearance = dict(color=tuple(model.geom_rgba[i, :3]))
            if name in smooth:
                appearance["normals"] = mesh.vertex_normals
            if textures and name in textures:
                axes, source = textures[name]
                if source not in images:
                    images[source] = np.asarray(source(), dtype=np.uint8)
                plane = mesh.vertices[:, axes]
                appearance.update(color=(1., 1., 1.), albedo_texture=images[source],
                                  texcoords=(plane - plane.min(axis=0)) / np.ptp(plane, axis=0))
            frontend.add_mesh(name, mesh.vertices, mesh.faces, solid=True, **appearance)
            if materials and name in materials and hasattr(frontend, "set_source_metadata"):
                frontend.set_source_metadata(name, {"pbr": materials[name]})

    def snapshot(frontend, _time):
        if observe is not None:
            if isinstance(frontend, HeadlessFrontend):
                return
            observe()
        # Newton integrates after evaluating kinematics. Export post-step poses.
        mujoco.mj_kinematics(model, data)
        quats = Rotation.from_matrix(data.geom_xmat.reshape(-1, 3, 3)).as_quat()
        for i, name in visible:
            frontend.update_pose(name, data.geom_xpos[i].copy(), quats[i])
        for key, value in world.measurements().items():
            if value is not None:
                frontend.update_scalar(key, float(value))

    def verify():
        if observe is not None:
            observe()
        if validate is not None:
            validate()
        report = world.measurements()
        if not all(isfinite(v) for v in report.values() if v is not None):
            raise RuntimeError("nonfinite fixture measurements")
        if np.any(data.warning.number):
            raise RuntimeError("MuJoCo reported a simulation warning")
        return report

    def step(t, inputs):
        for _ in range(substeps):
            world.step()

    return DemoSetup(dt=model.opt.timestep*substeps, duration=duration, every=every,
                     step=step, register=register,
                     snapshot=snapshot, verify=verify, runtime_backend=world)
