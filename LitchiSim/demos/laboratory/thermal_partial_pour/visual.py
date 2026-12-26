"""Demo-local mesh snapshots, robot/tool occlusion, and offscreen diagnostics."""
from __future__ import annotations

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.frontend.base import Frontend


# Fixed black / purple / amber scale for the viewer. Policy observations retain Celsius.
_THERMAL_PALETTE = np.array([[5, 3, 18], [61, 15, 99], [133, 35, 100],
                             [205, 67, 65], [250, 142, 34], [252, 255, 164]], dtype=np.float32)


def thermal_preview(celsius, valid, limits):
    low, high = np.asarray(limits, dtype=np.float32)
    fraction = np.clip((np.where(valid, celsius, low)-low)/(high-low), 0, 1)
    position = fraction * (len(_THERMAL_PALETTE)-1)
    lower = position.astype(np.intp)
    upper = np.minimum(lower+1, len(_THERMAL_PALETTE)-1)
    blend = (position-lower)[..., None]
    pixels = np.rint((1-blend)*_THERMAL_PALETTE[lower] + blend*_THERMAL_PALETTE[upper]).astype(np.uint8)
    pixels[~valid] = 0
    return pixels


class GeometrySink(Frontend):
    def __init__(self):
        self.meshes = {}
        self.particles = {}
        self.time_s = 0.

    def add_mesh(self, name, vertices, indices, color=(.8,.8,.85), **kwargs):
        color = tuple(color)
        self.meshes[name] = {"vertices": np.asarray(vertices, dtype=np.float32),
            "faces": np.asarray(indices, dtype=np.int32).reshape(-1,3),
            "color": color[:3], "opacity": color[3] if len(color) > 3 else 1.,
            "pose": np.array([0.,0.,0.,0.,0.,0.,1.])}

    def update_pose(self, name, pos, quat):
        self.meshes[name]["pose"] = np.r_[pos,quat]

    def update_mesh(self, name, vertices, normals=None):
        self.meshes[name]["vertices"] = np.asarray(vertices, dtype=np.float32)

    def add_particles(self, name, count, radius, color=(.2,.5,1.)):
        self.particles[name] = {"positions": np.zeros((count,3), dtype=np.float32),
                                "radius": radius, "colors": np.tile(color[:3], (count,1))}

    def update_particles(self, name, positions, colors=None):
        self.particles[name]["positions"] = np.asarray(positions)
        if colors is not None:
            self.particles[name]["colors"] = np.asarray(colors)

    def frame(self,t):
        self.time_s = float(t)


@wp.kernel(enable_backward=False)
def _occlude_meshes(mesh_ids: wp.array(dtype=wp.uint64), poses: wp.array(dtype=wp.transform),
                    world_from_camera: wp.transform, fx: float, fy: float, cx: float, cy: float,
                    far_m: float, depth: wp.array2d(dtype=wp.float32), record_hits: int,
                    hit_ids: wp.array2d[int], hit_normals: wp.array2d[wp.vec3]):
    row, column = wp.tid()
    camera_ray = wp.vec3((float(column)+.5-cx)/fx, (float(row)+.5-cy)/fy, 1.)
    length = wp.length(camera_ray)
    direction = wp.transform_vector(world_from_camera, camera_ray/length)
    origin = wp.transform_get_translation(world_from_camera)
    closest = depth[row,column]
    nearest = int(-1)
    normal = wp.vec3(0.0)
    for index in range(mesh_ids.shape[0]):
        local_from_world = wp.transform_inverse(poses[index])
        hit = wp.mesh_query_ray(mesh_ids[index], wp.transform_point(local_from_world, origin),
                                wp.transform_vector(local_from_world, direction), far_m*length)
        if hit.result and hit.t/length < closest:
            closest = hit.t/length
            if record_hits != 0:
                nearest = index
                normal = wp.normalize(wp.transform_vector(poses[index], hit.normal))
    depth[row,column] = closest
    if record_hits != 0:
        hit_ids[row,column] = nearest
        hit_normals[row,column] = normal


class MeshOcclusion:
    """Rigid mesh occlusion only; physical cup/table depth is supplied separately."""
    def __init__(self, geometry, *, device, excluded=("source_cup","dest_cup","work_table")):
        self.geometry = geometry
        self.names = [name for name in geometry.meshes if name not in excluded]
        self.meshes = [wp.Mesh(points=wp.array(geometry.meshes[name]["vertices"], dtype=wp.vec3, device=device),
                              indices=wp.array(geometry.meshes[name]["faces"].ravel(), dtype=wp.int32, device=device))
                       for name in self.names]
        self.ids = wp.array([mesh.id for mesh in self.meshes], dtype=wp.uint64, device=device)
        self.poses = wp.empty(len(self.names), dtype=wp.transform, device=device)
        self._unused_hits = (wp.empty((1,1), dtype=int, device=device),
                             wp.empty((1,1), dtype=wp.vec3, device=device))

    def apply(self, depth, world_from_camera, config, *, surface_hits=None, device_poses=None):
        if not self.names:
            return
        if device_poses is None:
            self.poses.assign(np.array([self.geometry.meshes[name]["pose"] for name in self.names], dtype=np.float32))
        else:
            # The reflected-radiance pass also reads this persistent buffer.
            wp.copy(self.poses, device_poses)
        rotation = Rotation.from_matrix(world_from_camera[:3,:3]).as_quat()
        camera = wp.transform(wp.vec3(*world_from_camera[:3,3]), wp.quat(*rotation))
        hits = self._unused_hits if surface_hits is None else surface_hits
        wp.launch(_occlude_meshes, dim=depth.shape,
                  inputs=[self.ids, self.poses, camera, config.fx, config.fy, config.cx, config.cy,
                          config.far_m, depth, int(surface_hits is not None), *hits],
                  device=depth.device)


class ArticulatedMeshOcclusion(MeshOcclusion):
    """Use the contact scene's visual triangles and its current body-pose snapshot."""

    def __init__(self, visuals, cup_bodies, *, device):
        geometry = GeometrySink()
        self.body_indices = {}
        for name, body, mesh, color in visuals:
            if body in cup_bodies or name == "table":
                continue
            geometry.add_mesh(name, mesh.vertices, mesh.faces, color)
            if body >= 0:
                self.body_indices[name] = body
        super().__init__(geometry, device=device)

    def update_body_poses(self, body_poses):
        for name, body in self.body_indices.items():
            self.geometry.update_pose(name, body_poses[body, :3], body_poses[body, 3:])


class OffscreenSceneRenderer:
    """Live VTK mesh/particle view from recorded physics state, without a display."""
    def __init__(self, geometry, camera, *, width=960, height=720):
        import vtk
        from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray
        self.geometry = geometry
        self.vtk = vtk
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(.93,.95,.97)
        self.renderer.SetTwoSidedLighting(True)
        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetSize(width,height)
        self.window.SetMultiSamples(0)
        self.window.AddRenderer(self.renderer)
        self.actors = {}
        for name, mesh in geometry.meshes.items():
            points = vtk.vtkPoints()
            points.SetData(numpy_to_vtk(mesh["vertices"], deep=True))
            cells = vtk.vtkCellArray()
            packed = np.c_[np.full(len(mesh["faces"]),3), mesh["faces"]].astype(np.int64).ravel()
            cells.SetCells(len(mesh["faces"]), numpy_to_vtkIdTypeArray(packed, deep=True))
            data = vtk.vtkPolyData()
            data.SetPoints(points)
            data.SetPolys(cells)
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(data)
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            actor.GetProperty().SetColor(*mesh["color"])
            actor.GetProperty().SetOpacity(mesh["opacity"])
            actor.GetProperty().SetAmbient(.25)
            actor.GetProperty().SetDiffuse(.65)
            actor.GetProperty().SetSpecular(.2)
            self.renderer.AddActor(actor)
            self.actors[name] = (actor,data)
        self.clouds = {}
        for name, cloud in geometry.particles.items():
            points = vtk.vtkPoints()
            points.SetData(numpy_to_vtk(cloud["positions"], deep=True))
            data = vtk.vtkPolyData()
            data.SetPoints(points)
            sphere = vtk.vtkSphereSource()
            sphere.SetRadius(cloud["radius"])
            sphere.SetThetaResolution(8)
            sphere.SetPhiResolution(6)
            mapper = vtk.vtkGlyph3DMapper()
            mapper.SetInputData(data)
            mapper.SetSourceConnection(sphere.GetOutputPort())
            mapper.ScalingOff()
            mapper.SetColorModeToDirectScalars()
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            self.renderer.AddActor(actor)
            self.clouds[name] = data
        view = self.renderer.GetActiveCamera()
        view.SetPosition(*camera["position"])
        view.SetFocalPoint(*camera["look_target"])
        view.SetViewUp(0.,0.,1.)
        view.SetClippingRange(.01,10.)
        view.SetViewAngle(float(camera.get("fov_y_degrees", 42.)))
        light = vtk.vtkLight()
        light.SetLightTypeToCameraLight()
        light.SetIntensity(.85)
        self.renderer.AddLight(light)

    def render(self):
        from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy
        for name, (actor,data) in self.actors.items():
            mesh = self.geometry.meshes[name]
            transform = np.eye(4)
            transform[:3,:3] = Rotation.from_quat(mesh["pose"][3:]).as_matrix()
            transform[:3,3] = mesh["pose"][:3]
            matrix = self.vtk.vtkMatrix4x4()
            for row in range(4):
                for column in range(4):
                    matrix.SetElement(row,column,transform[row,column])
            actor.SetUserMatrix(matrix)
            data.GetPoints().SetData(numpy_to_vtk(mesh["vertices"], deep=True))
        for name, data in self.clouds.items():
            cloud = self.geometry.particles[name]
            data.GetPoints().SetData(numpy_to_vtk(cloud["positions"], deep=True))
            colors = np.clip(cloud["colors"]*255,0,255).astype(np.uint8)
            data.GetPointData().SetScalars(numpy_to_vtk(colors, deep=True))
            data.Modified()
        self.window.Render()
        capture = self.vtk.vtkWindowToImageFilter()
        capture.SetInput(self.window)
        capture.SetInputBufferTypeToRGB()
        capture.ReadFrontBufferOff()
        capture.Update()
        output = capture.GetOutput()
        width,height,_ = output.GetDimensions()
        return vtk_to_numpy(output.GetPointData().GetScalars()).reshape(height,width,3)[::-1].copy()

    def close(self):
        self.window.Finalize()
