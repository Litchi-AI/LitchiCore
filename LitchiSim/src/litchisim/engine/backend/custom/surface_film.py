"""Conservative shallow viscous film and contact-driven porous pad uptake."""
from __future__ import annotations

import numpy as np


class SurfaceFilm:
    def __init__(self, spec, pad, *, initial_depth):
        """Sample initial_depth(x, y) in metres on the horizontal cell centres.

        The moving rectangular pad supplies a pose and normal force for each
        contact cell. Water volume and pigment mass include both surfaces.
        """
        self.spec = spec
        self.dx = float(spec['resolution_m'])
        self.x0, self.x1 = map(float, spec['x_m'])
        self.y0, self.y1 = map(float, spec['y_m'])
        if self.dx <= 0 or not np.isfinite([self.dx, self.x0, self.x1, self.y0, self.y1]).all():
            raise ValueError('finite film bounds and positive resolution are required')
        self.cols = round((self.x1-self.x0)/self.dx)
        self.rows = round((self.y1-self.y0)/self.dx)
        if min(self.cols, self.rows) < 4:
            raise ValueError('film needs at least four cells per direction')
        self.dx = (self.x1-self.x0)/self.cols
        self.dy = (self.y1-self.y0)/self.rows
        self.area = self.dx*self.dy
        self.x, self.y = np.meshgrid(self.x0+(np.arange(self.cols)+.5)*self.dx,
                                     self.y0+(np.arange(self.rows)+.5)*self.dy)
        self.h = np.array(initial_depth(self.x, self.y), dtype=np.float64, copy=True)
        if self.h.shape != self.x.shape or not np.isfinite(self.h).all() or np.any(self.h < 0):
            raise ValueError("initial depth must provide a nonnegative finite value per cell")
        self.pigment = self.h*float(spec['pigment_kg_m3'])
        self.nx, self.ny = int(pad['nx']), int(pad['ny'])
        self.width, self.length = float(pad['width_m']), float(pad['length_m'])
        if (min(self.nx, self.ny, self.width, self.length) <= 0
                or not np.isfinite([self.width, self.length, pad['capacity_m3'], pad['initial_water_m3']]).all()
                or not 0 <= pad['initial_water_m3'] <= pad['capacity_m3']
                or not np.isfinite(spec['viscosity_Pa_s']) or spec['viscosity_Pa_s'] <= 0):
            raise ValueError('valid pad geometry, viscosity and water capacity are required')
        self.cells = self.nx*self.ny
        self.capacity = np.full(self.cells, float(pad['capacity_m3'])/self.cells)
        self.load = np.full(self.cells, float(pad['initial_water_m3'])/self.cells)
        self.dirt_load = np.zeros(self.cells)
        self.initial_water = self.water_total()
        self.initial_dirt = self.dirt_total()
        self.initial_floor_dirt = self.floor_dirt()
        self.initial_floor_water = self.floor_water()
        self.max_water_error = self.max_dirt_error = 0.0

    def batch(self, num_envs, *, device):
        """Clone the current water, pigment and pad state into independent Warp worlds."""
        from .surface_film_batch import FilmBatch

        return FilmBatch(self, num_envs, device=device)

    def floor_water(self):
        return float(self.h.sum()*self.area)

    def floor_dirt(self):
        return float(self.pigment.sum()*self.area)

    def water_total(self):
        return self.floor_water()+float(self.load.sum())

    def dirt_total(self):
        return self.floor_dirt()+float(self.dirt_load.sum())

    def contact_map(self, position, rotation, normal_forces):
        # World floor points expressed in the actually solved head frame.
        x, y = self.x[:1, :]-position[0], self.y[:, :1]-position[1]
        qx = x*rotation[0, 0]+y*rotation[1, 0]-position[2]*rotation[2, 0]
        qy = x*rotation[0, 1]+y*rotation[1, 1]-position[2]*rotation[2, 1]
        inside = (abs(qx) < self.width/2) & (abs(qy) < self.length/2)
        ix = np.clip(((qx+self.width/2)/(self.width/self.nx)).astype(int), 0, self.nx-1)
        iy = np.clip(((qy+self.length/2)/(self.length/self.ny)).astype(int), 0, self.ny-1)
        cell = ix*self.ny+iy
        p = np.asarray(normal_forces)[cell]/(self.width*self.length/self.cells)
        pressure = np.where(inside, np.maximum(p, 0), 0)
        return cell, pressure, inside

    def _transport(self, dt, ux, uy):
        """Upwind finite-volume flux with a shared donor outflow limiter.

        The hydrostatic lubrication flux is -rho*g*h^3/(3*mu)*grad(h).
        Entrainment under the moving pad adds an advective face flux.
        Sealed boundaries exchange no water or pigment with the room.
        """
        h, pigment = self.h, self.pigment
        coefficient = float(self.spec['density_kg_m3'])*9.81/(3*float(self.spec['viscosity_Pa_s']))
        hx = .5*(h[:, :-1]+h[:, 1:])
        hy = .5*(h[:-1, :]+h[1:, :])
        vx = .5*(ux[:, :-1]+ux[:, 1:])
        vy = .5*(uy[:-1, :]+uy[1:, :])
        fx = vx*np.where(vx >= 0, h[:, :-1], h[:, 1:])-coefficient*hx**3*np.diff(h, axis=1)/self.dx
        fy = vy*np.where(vy >= 0, h[:-1, :], h[1:, :])-coefficient*hy**3*np.diff(h, axis=0)/self.dy
        out = np.zeros_like(h)
        out[:, :-1] += np.maximum(fx, 0)*dt/self.dx
        out[:, 1:] += np.maximum(-fx, 0)*dt/self.dx
        out[:-1, :] += np.maximum(fy, 0)*dt/self.dy
        out[1:, :] += np.maximum(-fy, 0)*dt/self.dy
        limiter = np.minimum(1, h/np.maximum(out, 1e-30))
        fx *= np.where(fx >= 0, limiter[:, :-1], limiter[:, 1:])
        fy *= np.where(fy >= 0, limiter[:-1, :], limiter[1:, :])
        concentration = pigment/np.maximum(h, 1e-30)
        px = fx*np.where(fx >= 0, concentration[:, :-1], concentration[:, 1:])
        py = fy*np.where(fy >= 0, concentration[:-1, :], concentration[1:, :])
        dh, dp = np.zeros_like(h), np.zeros_like(h)
        for f, change in ((fx, dh), (px, dp)):
            transfer = f*dt/self.dx
            change[:, :-1] -= transfer
            change[:, 1:] += transfer
        for f, change in ((fy, dh), (py, dp)):
            transfer = f*dt/self.dy
            change[:-1, :] -= transfer
            change[1:, :] += transfer
        self.h = np.maximum(h+dh, 0)
        self.pigment = np.maximum(pigment+dp, 0)

    def step(self, dt, position, rotation, normal_forces, velocity, *, absorption=True):
        if dt <= 0 or not np.isfinite(dt):
            raise ValueError('positive finite film timestep is required')
        normal_forces = np.asarray(normal_forces, float)
        if normal_forces.shape != (self.cells,) or not np.isfinite(normal_forces).all():
            raise ValueError('one finite normal contact force per pad cell is required')
        # A small pad covers only part of the grid. Only its pressurized
        # cells can request liquid. Transport still visits every face.
        spec = self.spec
        entrainment = np.zeros_like(self.h)
        if normal_forces.max() > 0:
            mapping, pressure, _ = self.contact_map(position, rotation, normal_forces)
            touched = np.nonzero(pressure > 0)
            weight = 1-np.exp(-pressure[touched]/float(spec['pressure_scale_Pa']))
            entrainment[touched] = float(spec['entrainment'])*weight
        else:
            touched = None
        self._transport(dt, entrainment*velocity[0], entrainment*velocity[1])
        if absorption and touched is not None and touched[0].size:
            cell = mapping[touched]
            speed = float(np.linalg.norm(np.asarray(velocity)[:2]))
            saturation = self.load/np.maximum(self.capacity, 1e-30)
            rate = (float(spec['uptake_s_inv'])+float(spec['scrub_m_inv'])*speed)*weight
            fraction = (1-np.exp(-rate*dt))*np.maximum(0, 1-saturation[cell])
            depth = self.h[touched]
            desired = depth*fraction
            requested = np.bincount(cell, weights=desired*self.area, minlength=self.cells)
            scale = np.minimum(1, np.maximum(0, self.capacity-self.load)/np.maximum(requested, 1e-30))
            removed = desired*scale[cell]
            pigment_removed = self.pigment[touched]*(removed/np.maximum(depth, 1e-30))
            self.h[touched] -= removed
            self.pigment[touched] -= pigment_removed
            self.load += np.bincount(cell, weights=removed*self.area, minlength=self.cells)
            self.dirt_load += np.bincount(cell, weights=pigment_removed*self.area, minlength=self.cells)
        self.max_water_error = max(self.max_water_error, abs(self.water_total()-self.initial_water))
        self.max_dirt_error = max(self.max_dirt_error, abs(self.dirt_total()-self.initial_dirt))
        if (not np.isfinite(self.h).all() or self.h.min() < -1e-12 or self.pigment.min() < -1e-12
                or np.any(self.load > self.capacity+1e-12)):
            raise RuntimeError('surface film violated positivity or pad capacity')
