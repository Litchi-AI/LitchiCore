"""One-way thin-wall heat response for explicitly parameterized sensor experiments."""
import numpy as np
import warp as wp

from .task import rotation_xyzw


@wp.kernel
def _apparent_surface(liquid: wp.array2d[float], liquid_valid: wp.array2d[wp.bool],
                      solid_depth: wp.array2d[float], cup_id: wp.array2d[int],
                      hit: wp.array2d[wp.vec4], wall_c: wp.array3d[float],
                      background: wp.array2d[float], height: float, emissivity: float,
                      near_m: float, far_m: float, temperature: wp.array2d[float],
                      valid: wp.array2d[wp.bool]):
    y, x = wp.tid()
    observed = liquid_valid[y, x]
    value = liquid[y, x]
    cup = cup_id[y, x]
    p = hit[y, x]
    if not observed and cup >= 0 and p[3] >= near_m and p[3] <= far_m and p[3] <= solid_depth[y,x]:
        rows = wall_c.shape[1]
        sectors = wall_c.shape[2]
        row = wp.clamp(int(wp.floor(p[2] / height * float(rows))), 0, rows-1)
        phi = wp.atan2(p[1], p[0])
        sector = int(wp.floor((phi + wp.pi) / (2.0 * wp.pi) * float(sectors))) % sectors
        kelvin = wall_c[cup, row, sector] + 273.15
        reflected = background[y, x] + 273.15
        # Broadband gray-body approximation; the effective camera passband is unmeasured.
        radiance = emissivity * wp.pow(kelvin, 4.0) + (1.0-emissivity) * wp.pow(reflected, 4.0)
        value = wp.sqrt(wp.sqrt(radiance)) - 273.15
        observed = True
    temperature[y,x] = value
    valid[y,x] = observed


class CupWallObservation:
    """Each surface patch exchanges heat with nearby water, or air when dry."""

    def __init__(self, settings, geometry, background_field, device):
        self.geometry = geometry
        self.ambient = float(settings["ambient_c"])
        self.emissivity = float(settings["emissivity"])
        self.wet_tau = float(settings["wet_time_constant_s"])
        self.dry_tau = float(settings["dry_time_constant_s"])
        self.band = float(settings["water_contact_band_m"])
        if (not np.isfinite([self.ambient,self.emissivity,self.wet_tau,self.dry_tau,self.band]).all()
                or not 0 < self.emissivity <= 1 or self.ambient <= -273.15
                or min(self.wet_tau,self.dry_tau,self.band) <= 0):
            raise ValueError("invalid cup-wall observation parameters")
        self.device = wp.get_device(device)
        self.last_time = 0.
        self._device_history = None
        self._wall = np.full((2, 8, 12), self.ambient, dtype=np.float64)
        self.wall_device = wp.array(self.wall.astype(np.float32),dtype=float,device=device)
        self.background = wp.array(background_field,dtype=float,device=device)
        self.temperature = wp.empty(background_field.shape,dtype=float,device=device)
        self.valid = wp.empty(background_field.shape,dtype=wp.bool,device=device)

    @property
    def wall(self):
        """Read the current double-precision history for diagnostics."""
        if self._device_history is not None:
            return self._device_history.numpy().copy()
        return self._wall

    def advance(self, time_s, state):
        """Offline reference calculation for a captured state."""
        if self._device_history is not None:
            raise RuntimeError("live wall patches are advanced by DevicePourAccounting")
        dt = time_s-self.last_time
        if dt < 0:
            raise ValueError("wall simulation time moved backwards")
        if dt == 0:
            return
        g = self.geometry
        _, levels, sectors = self.wall.shape
        for cup, pose_name in enumerate(("source_pose_xyzw","destination_pose_xyzw")):
            pose = state[pose_name]
            local = (state["positions_world_m"] - pose[:3]) @ rotation_xyzw(pose[3:])
            z = local[:,2]
            radius = np.hypot(local[:,0],local[:,1])
            fraction = np.clip((z-g.bottom_thickness)/(g.height-g.bottom_thickness),0,1)
            inner = g.inner_radius_bottom + fraction*(g.inner_radius_top-g.inner_radius_bottom)
            wet = ((z >= g.bottom_thickness) & (z <= g.height) & (radius <= inner)
                   & ((radius >= inner-self.band) | (z <= g.bottom_thickness+self.band)))
            row = np.minimum((z[wet]/g.height*levels).astype(int), levels-1)
            phi = np.arctan2(local[wet,1],local[wet,0])
            sector = np.floor((phi+np.pi)/(2*np.pi)*sectors).astype(int) % sectors
            cell = row*sectors+sector
            mass = state["particle_mass_kg"][wet]
            m = np.bincount(cell,weights=mass,minlength=levels*sectors).reshape(levels,sectors)
            heat = np.bincount(cell,weights=mass*state["temperature_c"][wet],minlength=levels*sectors).reshape(m.shape)
            target = np.full(m.shape, self.ambient, dtype=np.float64)
            np.divide(heat, m, out=target, where=m > 0)
            tau = np.where(m>0,self.wet_tau,self.dry_tau)
            self.wall[cup] += (target-self.wall[cup]) * (-np.expm1(-dt/tau))
        self.last_time = time_s
        self.wall_device.assign(self.wall.astype(np.float32))

    def project(self, reading, depth_device, solid_depth, config):
        wp.launch(_apparent_surface, self.temperature.shape, inputs=[
            reading.temperature_c, reading.valid, solid_depth, depth_device.cup_id,
            depth_device.cup_hit, self.wall_device, self.background, self.geometry.height,
            self.emissivity, config.near_m, config.far_m, self.temperature, self.valid,
        ],device=self.device)
        return self.temperature, self.valid
