"""Fixed body-mounted RGB/thermal views for the dry grasp diagnostic.

The user specified the mount topology, not calibrated optics or extrinsics.
``SurfaceCameraObservation`` explicitly uses a simple mesh-surface raycaster;
it is not OVRTX, photorealistic RGB, measured IR radiometry or a liquid sensor.
Only original visual triangles enter it, independently of collision proxies.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation
import warp as wp

from litchisim.sensor.base import SensorBase, SensorSpec


@dataclass(frozen=True)
class FixedCameraRigConfig:
    width: int = 48
    height: int = 48
    thermal_width: int = 48
    thermal_height: int = 48
    vertical_fov_deg: float = 58.0
    thermal_vertical_fov_deg: float = 58.0
    body_rgb_position_m: tuple[float, float, float] = (-0.12, 0.0, 0.78)
    body_look_target_m: tuple[float, float, float] = (0.55, 0.0, 0.12)
    thermal_height_offset_m: float = 0.045
    near_m: float = 0.01
    far_m: float = 3.0
    body_from_thermal_optical: tuple | None = None
    body_from_rgb_optical: tuple | None = None
    rgb_optical_from_thermal_optical: tuple | None = None

    def __post_init__(self):
        for name in ('width', 'height', 'thermal_width', 'thermal_height'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('vertical_fov_deg', 'thermal_vertical_fov_deg'):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0.0 < value < 180.0:
                raise ValueError(f'{name} must be finite and between zero and 180')
        for name in ('body_rgb_position_m', 'body_look_target_m'):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != (3,) or not np.isfinite(value).all():
                raise ValueError(f'{name} must contain three finite metres')
        if not np.isfinite(self.thermal_height_offset_m) or self.thermal_height_offset_m <= 0:
            raise ValueError('thermal camera must be higher along body +Z')
        if not np.isfinite([self.near_m, self.far_m]).all() or not 0 < self.near_m < self.far_m:
            raise ValueError('camera clipping range must satisfy 0 < near < far')
        if self.rgb_optical_from_thermal_optical is not None and self.body_from_thermal_optical is not None:
            raise ValueError('thermal optical pose has two parents: choose the RGB optical frame or the body')


def _rigid_transform(value, label):
    result = np.asarray(value, dtype=float)
    if (result.shape != (4, 4) or not np.isfinite(result).all()
            or not np.allclose(result[3], [0, 0, 0, 1], atol=1e-9)
            or not np.allclose(result[:3, :3].T @ result[:3, :3], np.eye(3), atol=1e-7)
            or not np.isclose(np.linalg.det(result[:3, :3]), 1.0, atol=1e-7)):
        raise ValueError(f'{label} must be a finite rigid 4x4 transform')
    return result.copy()


class FixedCameraRig:
    """Immutable extrinsics relative to the fixed robot-body mounting frame.

    Optical axes are +X right, +Y down, +Z forward. Body +X points toward the
    worktable, +Z is up. The default stacked cameras have parallel axes.
    A thermal pose relative to RGB follows the final RGB pose as one rigid unit.
    Separate optical-to-body overrides set each sensor independently.
    Rendering converts optical to OpenGL explicitly.
    """

    def __init__(self, config=None, *, world_from_body=None):
        self.config = (FixedCameraRigConfig(**config) if isinstance(config, dict)
                       else config or FixedCameraRigConfig())
        if not isinstance(self.config, FixedCameraRigConfig):
            raise TypeError('config must be FixedCameraRigConfig or its field mapping')
        self._world_from_body = _rigid_transform(
            np.eye(4) if world_from_body is None else world_from_body, 'world_from_body')
        cfg = self.config
        position = np.asarray(cfg.body_rgb_position_m, dtype=float)
        forward = np.asarray(cfg.body_look_target_m, dtype=float) - position
        if np.linalg.norm(forward) < 1e-9:
            raise ValueError('camera position and target must be distinct')
        forward /= np.linalg.norm(forward)
        if forward[0] <= 0 or forward[2] >= 0:
            raise ValueError('body-mounted camera must look forward (+X) and downward (-Z)')
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(forward, right)
        body_from_rgb = np.eye(4)
        body_from_rgb[:3, :3] = np.column_stack((right, down, forward))
        body_from_rgb[:3, 3] = position
        body_from_thermal = body_from_rgb.copy()
        body_from_thermal[2, 3] += cfg.thermal_height_offset_m
        if cfg.body_from_rgb_optical is not None:
            body_from_rgb = _rigid_transform(cfg.body_from_rgb_optical, "body_from_rgb_optical")
        if cfg.body_from_thermal_optical is not None:
            body_from_thermal = _rigid_transform(cfg.body_from_thermal_optical, "body_from_thermal_optical")
        elif cfg.rgb_optical_from_thermal_optical is not None:
            rgb_from_thermal = _rigid_transform(cfg.rgb_optical_from_thermal_optical, "rgb_optical_from_thermal_optical")
            body_from_thermal = body_from_rgb @ rgb_from_thermal
        self._poses = {
            'rgb': self._world_from_body @ body_from_rgb,
            'thermal': self._world_from_body @ body_from_thermal,
        }

    @property
    def world_from_body(self):
        return self._world_from_body.copy()

    def world_from_camera(self, name, *, convention='optical'):
        if convention not in ('optical', 'opengl'):
            raise ValueError('camera convention must be optical or opengl')
        pose = self._poses[name].copy()
        if convention == 'opengl':
            pose[:3, 1:3] *= -1
        return pose

    def resolution(self, name):
        if name == 'rgb':
            return self.config.width, self.config.height
        if name == 'thermal':
            return self.config.thermal_width, self.config.thermal_height
        raise KeyError(name)

    def intrinsic_matrix(self, name):
        width, height = self.resolution(name)
        angle = (self.config.vertical_fov_deg if name == 'rgb'
                 else self.config.thermal_vertical_fov_deg)
        focal = 0.5 * height / np.tan(0.5 * np.deg2rad(angle))
        return np.array([[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]])

    def metadata(self):
        mount = 'fixed_robot_body; thermal stacked above RGB; parallel downward-forward views'
        if self.config.body_from_thermal_optical is not None:
            mount = 'fixed_robot_body; explicit thermal optical transform'
        if self.config.body_from_rgb_optical is not None:
            mount = 'fixed_robot_body with independently configured optical transforms'
        sources = {name: ('body_from_' + name + '_optical'
                          if getattr(self.config, 'body_from_' + name + '_optical') is not None
                          else 'default mounting geometry') for name in ('rgb', 'thermal')}
        if self.config.rgb_optical_from_thermal_optical is not None:
            mount = 'fixed_robot_body with a rigid RGB-to-thermal mount'
            sources['thermal'] = 'rgb_optical_from_thermal_optical'
        return {
            'schema': 'thermal_partial_pour.fixed_camera_rig/v1',
            'mount': mount,
            'mount_topology_source': 'user clarification 2026-09-15',
            'calibrated_to_real': False,
            'parameter_status': 'unmeasured metric extrinsic, intrinsic and synchronization priors',
            'world_from_body': self.world_from_body.tolist(),
            'config': asdict(self.config),
            'cameras': {name: {
                'world_from_optical': self.world_from_camera(name).tolist(),
                'pose_source': sources[name],
                'intrinsic_matrix': self.intrinsic_matrix(name).tolist(),
                'pixel_center': 'column+0.5,row+0.5',
            } for name in ('rgb', 'thermal')},
            'synchronization': 'both exposures sample the same immutable physics-state snapshot and timestamp',
        }

    def register_capture(self, frontend):
        """OVRTX capture uses exactly the policy rig, not a spectator viewpoint.

        The thermal camera entry permits geometric RGB/depth inspection only;
        OVRTX replay does not synthesize radiometric temperatures.
        """
        for name in ('rgb', 'thermal'):
            width, height = self.resolution(name)
            intrinsic = self.intrinsic_matrix(name)
            horizontal_aperture = 20.955
            frontend.add_camera(
                name, width=width, height=height, intrinsic_matrix=intrinsic,
                horizontal_aperture=horizontal_aperture,
                vertical_aperture=horizontal_aperture * height / width,
                focal_length=intrinsic[0, 0] * horizontal_aperture / width,
                clipping_range_m=(self.config.near_m, self.config.far_m),
                pose_convention='opengl', source_path='thermal_partial_pour.fixed_camera_rig/v1')
            pose = self.world_from_camera(name, convention='opengl')
            frontend.update_camera_pose(name, pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat())
        frontend.set_sequence_metadata({
            'fixed_camera_rig': self.metadata(),
            'thermal_camera_capture_semantics': 'visible geometry RGB/depth review; not numeric thermal sensing',
        })


@wp.kernel(enable_backward=False)
def _visible_surfaces(
    mesh_ids: wp.array(dtype=wp.uint64),
    mesh_poses: wp.array(dtype=wp.transform),
    colors: wp.array(dtype=wp.vec3),
    camera_pose: wp.transform,
    fx: float, fy: float, cx: float, cy: float,
    near_m: float, far_m: float,
    temperature_c: float,
    rgb: wp.array2d(dtype=wp.vec3),
    thermal: wp.array2d(dtype=float),
    valid: wp.array2d(dtype=wp.int32),
):
    row, col = wp.tid()
    optical_ray = wp.vec3((float(col) + 0.5 - cx) / fx, (float(row) + 0.5 - cy) / fy, 1.0)
    ray_length = wp.length(optical_ray)
    origin = wp.transform_get_translation(camera_pose)
    direction = wp.transform_vector(camera_pose, optical_ray / ray_length)
    # Start on the near plane so clipping does not hide deeper intersections
    # of the same visual mesh after a front surface before that plane.
    origin = origin + direction * near_m * ray_length
    closest = (far_m - near_m) * ray_length
    color = wp.vec3(0.035, 0.040, 0.050)
    found = int(0)
    light = wp.normalize(wp.vec3(-0.3, -0.2, 1.0))
    for mesh_index in range(mesh_ids.shape[0]):
        pose = mesh_poses[mesh_index]
        local = wp.transform_inverse(pose)
        hit = wp.mesh_query_ray(mesh_ids[mesh_index], wp.transform_point(local, origin),
                                wp.transform_vector(local, direction), closest)
        if hit.result and hit.t < closest:
            closest = hit.t
            found = 1
            normal = wp.normalize(wp.transform_vector(pose, hit.normal))
            # Explicit simple two-sided Lambertian appearance, no object labels.
            brightness = 0.30 + 0.70 * wp.abs(wp.dot(normal, light))
            color = colors[mesh_index] * brightness
    rgb[row, col] = color
    valid[row, col] = found
    thermal[row, col] = wp.where(found == 1, temperature_c, 0.0)


class SurfaceCameraObservation(SensorBase):
    """Explicit source-visual raycast diagnostic; no automatic renderer fallback.

    ``visuals`` are ``(name, body_index, trimesh, RGB color)`` tuples. Body index
    -1 means an already world-space fixed visual. Every call copies one body
    pose snapshot before rendering BOTH views. Output arrays own their storage;
    the actor receives no geometry IDs, depth or target-specific masks.
    """

    renderer = 'source_visual_surface_raycast_diagnostic'

    def __init__(self, visuals, *, rig=None, device='cpu', surface_temperature_c=25.0):
        self.rig = rig or FixedCameraRig()
        self.device = wp.get_device(device)
        self.surface_temperature_c = float(surface_temperature_c)
        if not np.isfinite(self.surface_temperature_c):
            raise ValueError('dry isothermal surface temperature must be finite')
        self.names, self.body_indices, self.meshes = [], [], []
        colors = []
        for name, body, mesh, color in visuals:
            if name in self.names:
                raise ValueError(f'duplicate visual name: {name}')
            vertices = np.asarray(mesh.vertices, dtype=np.float32)
            faces = np.asarray(mesh.faces, dtype=np.int32)
            rgb = np.asarray(color, dtype=np.float32)
            if (vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 3
                    or not np.isfinite(vertices).all() or faces.ndim != 2
                    or faces.shape[1] != 3 or not len(faces)
                    or np.any(faces < 0) or np.any(faces >= len(vertices))):
                raise ValueError(f'invalid visual triangle mesh: {name}')
            if (rgb.shape not in ((3,), (4,)) or not np.isfinite(rgb).all()
                    or np.any(rgb < 0) or np.any(rgb > 1) or (len(rgb) == 4 and rgb[3] != 1)):
                raise ValueError('surface raycaster requires opaque RGB colors in [0,1]')
            if isinstance(body, bool) or int(body) != body or body < -1:
                raise ValueError('visual body index must be -1 or a nonnegative integer')
            self.names.append(str(name)); self.body_indices.append(int(body)); colors.append(rgb[:3])
            self.meshes.append(wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device=self.device),
                                       indices=wp.array(faces.ravel(), dtype=wp.int32, device=self.device)))
        if not self.meshes:
            raise ValueError('surface raycaster requires visible triangle meshes')
        self.body_indices = np.asarray(self.body_indices, dtype=np.int64)
        self._mesh_ids = wp.array([m.id for m in self.meshes], dtype=wp.uint64, device=self.device)
        self._mesh_poses = wp.empty(len(self.meshes), dtype=wp.transform, device=self.device)
        self._colors = wp.array(np.asarray(colors), dtype=wp.vec3, device=self.device)
        self._buffers = {}
        for name in ('rgb', 'thermal'):
            width, height = self.rig.resolution(name)
            self._buffers[name] = (
                wp.empty((height, width), dtype=wp.vec3, device=self.device),
                wp.empty((height, width), dtype=float, device=self.device),
                wp.empty((height, width), dtype=wp.int32, device=self.device),
            )

    @property
    def spec(self):
        return SensorSpec(
            sensor_type='rgb_thermal_camera_rig', adapter=self.renderer,
            input_fields=('original visual triangles', 'measured body poses xyzw',
                          'fixed optical camera rig', 'physics timestamp'),
            output_fields=('rgb', 'thermal_c', 'thermal_valid', 'time_s'),
            differentiable=False,
        )

    def metadata(self):
        return {
            'renderer': self.renderer,
            'fixed_camera_rig': self.rig.metadata(),
            'geometry': 'original visual triangles at measured rigid poses; independent of collision proxies',
            'rgb_appearance': 'opaque per-visual albedo with two-sided Lambertian directional light and ambient term',
            'thermal_model': 'dry isothermal opaque visible surfaces; background invalid',
            'surface_temperature_c': self.surface_temperature_c,
            'thermal_calibrated': False,
            'ovrtx': False,
            'omitted': ['IR emissivity/reflection', 'radiometric calibration', 'temperature transport',
                        'textures', 'shadows', 'lens distortion', 'exposure and noise'],
        }

    def update(self, body_poses, *, time_s):
        time_s = float(time_s)
        if not np.isfinite(time_s):
            raise ValueError('camera time_s must be finite')
        body_poses = np.array(body_poses, dtype=np.float32, copy=True)
        if (body_poses.ndim != 2 or body_poses.shape[1] != 7
                or not np.isfinite(body_poses).all()):
            raise ValueError('body_poses must be finite [body,7] position + xyzw')
        if np.any(self.body_indices >= len(body_poses)):
            raise ValueError('a visual body index is absent from body_poses')
        poses = np.tile(np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32), (len(self.meshes), 1))
        moving = self.body_indices >= 0
        poses[moving] = body_poses[self.body_indices[moving]]
        if not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1.0, atol=2e-5):
            raise ValueError('body pose quaternions must be normalized')
        self._mesh_poses.assign(poses)
        for name, buffers in self._buffers.items():
            intrinsic = self.rig.intrinsic_matrix(name)
            pose = self.rig.world_from_camera(name)
            camera = wp.transform(pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_quat())
            wp.launch(_visible_surfaces, dim=buffers[0].shape,
                      inputs=[self._mesh_ids, self._mesh_poses, self._colors, camera,
                              float(intrinsic[0, 0]), float(intrinsic[1, 1]),
                              float(intrinsic[0, 2]), float(intrinsic[1, 2]),
                              self.rig.config.near_m, self.rig.config.far_m,
                              self.surface_temperature_c, *buffers], device=self.device)
        return {
            'rgb': np.ascontiguousarray(self._buffers['rgb'][0].numpy().transpose(2, 0, 1)),
            'thermal_c': self._buffers['thermal'][1].numpy().copy(),
            'thermal_valid': self._buffers['thermal'][2].numpy().astype(bool),
            'time_s': time_s,
        }
