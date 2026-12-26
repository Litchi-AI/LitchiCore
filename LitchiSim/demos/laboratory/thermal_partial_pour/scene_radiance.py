"""Optional opaque-scene radiance for the thermal pour observation."""
from fnmatch import fnmatchcase

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation


@wp.func
def _radiance(celsius: float):
    k = (celsius + 273.15) / 295.0
    return (k * k) * (k * k)


@wp.func
def _brightness(value: float):
    return wp.sqrt(wp.sqrt(value)) * 295.0 - 273.15


@wp.func
def _mirror(direction: wp.vec3, normal: wp.vec3):
    return direction - 2.0 * wp.dot(direction, normal) * normal


@wp.func
def _room(direction: wp.vec3, coefficients: wp.array[float], ambient: float):
    # Bounded, low-order angular prior in world coordinates. Unobserved directions
    # fall back to the edge of the fitted angular range.
    a = wp.clamp((direction[0] - 0.55) / 0.25, -1.4, 1.4)
    b = wp.clamp((direction[1] - 0.05) / 0.30, -1.4, 1.4)
    delta = (coefficients[0] + coefficients[1]*a + coefficients[2]*b +
             coefficients[3]*a*a + coefficients[4]*a*b + coefficients[5]*b*b)
    return ambient + wp.clamp(delta, -2.0, 2.0)


@wp.func
def _mesh_radiance(material: wp.vec4, elapsed: float, direction: wp.vec3, normal: wp.vec3,
                   room: wp.array[float], ambient: float):
    surface = ambient + material[2] + (material[1]-material[2]) * wp.exp(-elapsed/material[3])
    reflected = _room(_mirror(direction, normal), room, ambient)
    return material[0]*_radiance(surface) + (1.0-material[0])*_radiance(reflected)


@wp.kernel(enable_backward=False)
def _project(in_temperature: wp.array2d[float], in_valid: wp.array2d[wp.bool],
             depth: wp.array2d[float], cup: wp.array2d[int], direct_id: wp.array2d[int],
             direct_normal: wp.array2d[wp.vec3], mesh_ids: wp.array[wp.uint64],
             poses: wp.array[wp.transform], materials: wp.array[wp.vec4], camera: wp.transform,
             intrinsics: wp.vec4, near_m: float, far_m: float, table_enabled: int,
             table_low: wp.vec3, table_high: wp.vec3, base_eps: float, strip_eps: float,
             strip_delta: float, center: float, sigma: float, slope: float, period: float,
             slot: wp.vec2, finish_amplitude: float, modes: wp.array[wp.vec3],
             mesh_reflect: float, room: wp.array[float], ambient: float, elapsed: float,
             out_temperature: wp.array2d[float], out_valid: wp.array2d[wp.bool]):
    y, x = wp.tid()
    if in_valid[y, x]:
        out_temperature[y, x] = in_temperature[y, x]
        out_valid[y, x] = True
        return
    measured = bool(False)
    value = in_temperature[y, x]
    ray = wp.vec3((float(x)+0.5-intrinsics[2])/intrinsics[0],
                  (float(y)+0.5-intrinsics[3])/intrinsics[1], 1.0)
    world_ray = wp.transform_vector(camera, ray)
    direction = wp.normalize(world_ray)
    distance = depth[y, x]
    if distance >= near_m and distance <= far_m:
        idx = int(-1)
        if mesh_ids.shape[0] > 0:
            idx = direct_id[y, x]
        if idx >= 0:
            value = _brightness(_mesh_radiance(materials[idx], elapsed, direction,
                                                direct_normal[y, x], room, ambient))
            measured = True
        elif table_enabled != 0 and cup[y, x] < 0:
            # Only the top face has a patterned finish. Other box faces remain passive metal.
            point = wp.transform_get_translation(camera) + distance*world_ray
            normal = wp.vec3(0.0, 0.0, 1.0)
            top = wp.abs(point[2] - table_high[2]) <= 0.0001
            if not top:
                normal = wp.vec3(0.0, 0.0, -1.0)
                if wp.min(wp.abs(point[0]-table_low[0]), wp.abs(point[0]-table_high[0])) < 0.0001:
                    normal = wp.vec3(1.0, 0.0, 0.0)
                elif wp.min(wp.abs(point[1]-table_low[1]), wp.abs(point[1]-table_high[1])) < 0.0001:
                    normal = wp.vec3(0.0, 1.0, 0.0)
            reflection = _mirror(direction, normal)
            reflected_c = _room(reflection, room, ambient)
            band = float(0.0)
            if top:
                dx = point[0] - 0.5*(table_high[0]+table_low[0])
                dy = point[1] - 0.5*(table_high[1]+table_low[1])
                across = dy + slope*dx
                along = dx - slope*dy
                scaled = (across-center)/sigma
                band = wp.exp(-0.5*scaled*scaled)
                phase = 2.0*wp.pi*across/period
                reflected_c += slot[0]*wp.cos(phase) + slot[1]*wp.sin(phase)
                if finish_amplitude > 0.0:
                    variation = float(0.0)
                    for i in range(modes.shape[0]):
                        wave = modes[i]
                        variation += wp.cos(along*wave[0] + across*wave[1] + wave[2])
                    reflected_c += finish_amplitude*variation
            incident = _radiance(reflected_c)
            # One secondary ray to the closest registered mesh. The rest of the lobe sees the room.
            if mesh_reflect > 0.0 and mesh_ids.shape[0] > 0 and top:
                start = point + 0.0001*reflection
                closest = far_m
                bounce_id = int(-1)
                bounce_normal = wp.vec3(0.0)
                for i in range(mesh_ids.shape[0]):
                    inv = wp.transform_inverse(poses[i])
                    hit = wp.mesh_query_ray(mesh_ids[i], wp.transform_point(inv, start),
                                            wp.transform_vector(inv, reflection), closest)
                    if hit.result and hit.t < closest:
                        closest = hit.t
                        bounce_id = i
                        bounce_normal = wp.normalize(wp.transform_vector(poses[i], hit.normal))
                if bounce_id >= 0:
                    bounce = _mesh_radiance(materials[bounce_id], elapsed, reflection, bounce_normal, room, ambient)
                    incident = (1.0-mesh_reflect)*incident + mesh_reflect*bounce
            base = base_eps*_radiance(ambient) + (1.0-base_eps)*incident
            strip = strip_eps*_radiance(ambient+strip_delta) + (1.0-strip_eps)*incident
            value = _brightness((1.0-band)*base + band*strip)
            measured = True
    elif not wp.isfinite(distance):
        value = _room(direction, room, ambient)
        measured = True
    out_temperature[y, x] = value
    out_valid[y, x] = measured


def _material(values, rng, room):
    eps, initial, steady, tau = (float(values[k]) for k in
                                 ("emissivity", "initial_delta_c", "steady_delta_c", "tau_s"))
    spread = float(values.get("delta_jitter_c", 0.0))
    if not np.isfinite([eps, initial, steady, tau, spread]).all() or not 0 < eps <= 1 or tau <= 0 or spread < 0:
        raise ValueError("invalid scene mesh material")
    if room + min(initial, steady) - spread <= -273.15:
        raise ValueError("mesh temperatures must be above absolute zero")
    offset = rng.uniform(-spread, spread)
    return [eps, initial+offset, steady+offset, tau]


class SceneRadiance:
    """World-anchored table finish, directional room and named moving mesh priors."""

    def __init__(self, settings, camera_config, device):
        if settings.get("schema") != "litchisim.scene_thermal_prior/v1":
            raise ValueError("unsupported scene radiance configuration")
        seed = int(settings.get("seed", 0))
        rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
        spread = float(settings.get("ambient_jitter_c", 0.0))
        self.ambient = float(settings["ambient_c"])
        self.preheat_s = float(settings.get("preheat_s", 0.0))
        room = np.asarray(settings["reflected_field_delta_c"], dtype=np.float32)
        if (room.shape != (6,) or not np.isfinite(room).all() or
                not np.isfinite([self.ambient, spread, self.preheat_s]).all() or min(spread, self.preheat_s) < 0
                or self.ambient-spread-2.0 <= -273.15):
            raise ValueError("invalid thermal room prior")
        self.ambient += rng.uniform(-spread, spread)
        self.room = wp.array(room, dtype=float, device=device)
        t = settings["table"]
        names = ("emissivity", "strip_emissivity", "strip_delta_c", "strip_center_m", "strip_sigma_m",
                 "slope", "slot_period_m", "finish_rms_refl_c", "finish_along_m", "finish_across_m",
                 "specular_mesh_fraction")
        eps, seps, delta, center, width, slope, period, rms, along, across, self.specular = (float(t[k]) for k in names)
        slot = np.asarray(t["slot_cos_sin_c"], dtype=float)
        if (slot.shape != (2,) or not np.isfinite(slot).all() or not np.isfinite([float(t[k]) for k in names]).all()
                or not 0 < min(eps, seps) <= max(eps, seps) <= 1 or min(width, period, along, across) <= 0
                or rms < 0 or not 0 <= self.specular <= 1 or self.ambient+delta <= -273.15
                or self.ambient-2.0-np.linalg.norm(slot)-8.0*rms <= -273.15):
            raise ValueError("invalid thermal table prior")
        self.table_args = [eps, seps, delta, center, width, slope, period, wp.vec2(*slot)]
        count = 32
        finish_rng = np.random.default_rng(seed)
        waves = np.column_stack([finish_rng.normal(size=count)/along, finish_rng.normal(size=count)/across,
                                 finish_rng.uniform(0, 2*np.pi, size=count)]).astype(np.float32)
        self.amplitude = float(rms*np.sqrt(2/count))
        self.modes = wp.array(waves, dtype=wp.vec3, device=device)
        self.default = _material(settings["default_mesh"], rng, self.ambient)
        self.rules = [(r["pattern"], _material(r, rng, self.ambient)) for r in settings.get("meshes", [])]
        self.config, self.device = camera_config, wp.get_device(device)
        self.meshes = None
        self.materials = wp.empty(0, dtype=wp.vec4, device=device)
        self.empty_ids = wp.empty(0, dtype=wp.uint64, device=device)
        self.empty_poses = wp.empty(0, dtype=wp.transform, device=device)
        shape = (camera_config.height, camera_config.width)
        self.hit_id = wp.full(shape, value=-1, dtype=int, device=device)
        self.hit_normal = wp.zeros(shape, dtype=wp.vec3, device=device)
        self.temperature = wp.empty(shape, dtype=float, device=device)
        self.valid = wp.empty(shape, dtype=wp.bool, device=device)

    def project(self, temperature, valid, rigid, depth, meshes, world_from_camera, time_s):
        ids, poses = self.empty_ids, self.empty_poses
        if meshes is not None:
            if meshes is not self.meshes:
                props = [next((v for pattern, v in self.rules if fnmatchcase(name, pattern)), self.default)
                         for name in meshes.names]
                self.materials = wp.array(np.asarray(props,dtype=np.float32).reshape(-1,4),
                                          dtype=wp.vec4,device=self.device)
            ids, poses = meshes.ids, meshes.poses
        self.meshes = meshes
        k = self.config
        rotation = Rotation.from_matrix(world_from_camera[:3, :3]).as_quat()
        camera = wp.transform(wp.vec3(*world_from_camera[:3, 3]), wp.quat(*rotation))
        wp.launch(_project, self.temperature.shape, inputs=[
            temperature, valid, depth, rigid.cup_id, self.hit_id, self.hit_normal, ids, poses,
            self.materials, camera, wp.vec4(k.fx,k.fy,k.cx,k.cy), k.near_m,k.far_m,rigid.table_enabled,
            wp.vec3(*rigid.table_low), wp.vec3(*rigid.table_high), *self.table_args,
            self.amplitude, self.modes, self.specular, self.room, self.ambient, float(time_s)+self.preheat_s,
            self.temperature, self.valid],device=self.device)
        return self.temperature, self.valid
