"""Exchange with the finite bath and return emitted water to the same pool."""

import numpy as np
import warp as wp
from scipy.ndimage import gaussian_filter, map_coordinates

from litchisim.engine.backend.custom import shallow_water as sw
from litchisim.engine.backend.custom import slender_jet as sj

from .foam import WATER_DENSITY
from .runoff import CHANNELS
from .scene import BED, DEPTH, FLOW_HZ, FPS, RIM, R

D = wp.float64
SIZE = 81
DX = 0.003
SLOTS = 128
DT = 1.0 / FLOW_HZ


@wp.kernel
def release(
    jet: sj.Jet,
    samples: wp.array2d(dtype=D),
    step: int,
    origin: wp.vec3,
    axes: wp.mat33,
):
    j = wp.tid()
    v = samples[j, 6]
    if v > D(0.0):
        x = wp.vec3(float(samples[j, 0]), float(samples[j, 1]), float(samples[j, 2]))
        u = wp.vec3(float(samples[j, 3]), float(samples[j, 4]), float(samples[j, 5]))
        index = step * CHANNELS + j
        sj.emit(jet, 0, index, j, v, x, u)
        q = wp.transpose(axes) * (x - origin)
        if q[2] < jet.mouth and q[0] * q[0] + q[1] * q[1] < jet.aperture * jet.aperture:
            jet.inside[0, index % jet.amount.shape[1]] = 1


class Bath:
    def __init__(self, depth=DEPTH):
        self.jet = sj.allocate(
            1,
            SLOTS * CHANNELS,
            "cpu",
            receiver=0,
            mouth=0.075,
            aperture=RIM,
            bottom=BED,
            radius=RIM,
            floor=0.0,
        )
        self.pos = wp.zeros((1, 1), dtype=wp.vec3, device="cpu")
        self.rot = wp.zeros((1, 1), dtype=wp.mat33, device="cpu")
        self.level = wp.zeros(1, dtype=float, device="cpu")
        self.pool = sw.allocate(1, SIZE, SIZE, DX, 6.0, "cpu")
        ij = np.indices((SIZE, SIZE)).transpose(1, 2, 0)[:, :, ::-1]
        self.xy = (ij - SIZE // 2) * DX
        self.mask = np.linalg.norm(self.xy, axis=2) < RIM
        self.h = self.pool.h.numpy().reshape(SIZE, SIZE)
        self.u = self.pool.speed.numpy().reshape(SIZE, SIZE, 2)
        self.bed = self.pool.bed.numpy().reshape(SIZE, SIZE)
        self.h[self.mask] = depth
        self.initial = self.h.sum() * DX**2
        self.bed[~self.mask] = 0.09
        self.pool.acceleration.numpy()[0] = [0.0, 0.0, -9.81]
        self.amount = self.jet.amount.numpy()[0]
        self.xyz = self.jet.position.numpy()[0]
        self.velocity = self.jet.velocity.numpy()[0]
        self.frames = []
        self.bath = []
        self.ledger = []
        self.hits = []
        self.drawn = 0.0
        self.displaced = 0.0
        self.immersion = 0.0

    def footprint(self, cells, volume):
        # Spread the nodal volume over the footprint of one lattice cell.
        # The last normalization accounts for the circular edge.
        grid = np.zeros_like(self.h)
        ij = np.floor(cells).astype(int)
        dx, dy = cells - ij
        for r, wx in enumerate((1 - dx, dx)):
            for c, wy in enumerate((1 - dy, dy)):
                np.add.at(
                    grid,
                    ((ij[0] + r).clip(0, SIZE - 1), (ij[1] + c).clip(0, SIZE - 1)),
                    volume * wx * wy,
                )
        w = gaussian_filter(grid, 0.011 / DX, mode="constant") * self.mask
        return w * (volume.sum() / DX**2 / max(w.sum(), 1.0e-20))

    def fingers(self, d, ids, origin, axes):
        """Approximate each colliding fingertip/link by its inscribed ellipsoid."""
        m = d.model
        bodies = m.geom_bodyid[ids]
        d.xfrc_applied[bodies] = 0.0
        x = d.geom_xpos[ids]
        local = (x - origin) @ axes
        if local[:, 2].min() > 0.12 or self.initial == 0.0:
            return None
        cells = local[:, 1::-1].T / DX + SIZE // 2
        semiaxes = m.geom_size[ids]
        rotations = d.geom_xmat[ids].reshape(-1, 3, 3)
        extents = np.linalg.norm((axes[:, 2] @ rotations) * semiaxes, axis=1)
        level = map_coordinates(
            (self.h + self.bed) * self.mask, cells, order=1, mode="constant"
        )
        height = np.clip(1.0 + (BED + level - local[:, 2]) / extents, 0.0, 2.0)
        # Volume fraction of the ellipsoid cut by the free surface.
        volume = (np.pi / 3) * np.prod(semiaxes, axis=1) * height**2 * (3.0 - height)
        volume[level <= 0.0] = 0.0
        if not volume.any():
            return None
        force = np.zeros_like(x)
        force[:, 2] = volume * 9.81 * WATER_DENSITY
        moment = np.cross(x - d.xipos[bodies], force)
        np.add.at(d.xfrc_applied, bodies, np.c_[force, moment])
        return cells, volume

    def soak(self, p, x, velocity, origin, axes, fingers=None):
        """Uptake requires a submerged pore and available volume in both phases."""
        p.fluid_force.fill(0.0)
        p.wick(DT)
        local = (x - origin) @ axes
        cells = local[:, 1::-1].T / DX + SIZE // 2
        above_bed = local[:, 2] - BED
        inside = np.linalg.norm(local[:, :2], axis=1) < RIM
        waterline = map_coordinates(
            (self.h + self.bed) * self.mask, cells, order=1, mode="constant"
        )
        submerged = np.clip((waterline - above_bed + R) / (2 * R), 0, 1)
        submerged *= inside & (above_bed > -R) & (waterline > 0.0)
        self.submerged = submerged
        self.immersion = submerged.mean()
        self.bed[self.mask] = 0.0
        self.displaced = 0.0
        if fingers is not None:
            points, volume = fingers
            self.displaced = volume.sum()
            self.bed += self.footprint(points, volume)
        if not self.immersion:
            return
        load = p.load.ravel()
        capacity = p.capacity / len(load)
        free = np.maximum(0.0, capacity - load)
        uptake = free * (-np.expm1(-8.5 * DT * submerged))
        if uptake.sum() > 0:
            # Never request more from a cell than its available water.
            demand = self.footprint(cells, uptake)
            active = demand > 0
            scale = min(1.0, np.min(self.h[active] / demand[active]))
            uptake *= scale
            self.h -= scale * demand
            self.drawn += uptake.sum()
            load += uptake
            p.void = max(0.0, p.capacity - p.water)
        # Open pores admit the bath. Only the skeleton, retained fluid and a
        # fraction of air in unfilled pores displace exterior free water.
        solid = p.dry / (1180.0 * len(load))
        displaced = submerged * (solid + load + 0.26 * np.maximum(0.0, capacity - load))
        self.displaced += displaced.sum()
        self.bed += self.footprint(cells, displaced)
        drag = (
            0.5
            * WATER_DENSITY
            * 0.010
            * submerged
            * np.linalg.norm(velocity, axis=1)
            / len(load)
        )
        p.fluid_force[:] = -velocity * (drag + WATER_DENSITY * uptake / DT)[:, None]
        p.fluid_force[:, 2] += 9.81 * WATER_DENSITY * displaced

    def step(self, i, tips, origin, axes):
        if self.amount.any():
            before = self.amount.copy()
            self.level.numpy()[0] = BED + (self.h + self.bed)[self.mask].mean()
            self.pos.numpy()[0, 0] = origin
            self.rot.numpy()[0, 0] = axes
            wp.launch(
                sj.advect,
                self.jet.amount.shape,
                inputs=[self.jet, DT, self.pos, self.rot, self.level],
                device="cpu",
            )
            impacts = np.flatnonzero(
                (before > 0) & (self.amount == 0) & (self.jet.inside.numpy()[0] > 0)
            )
            for k in impacts:
                point = (self.xyz[k] - origin) @ axes
                dist = self.xy - point[:2]
                w = np.exp(-0.5 * np.sum(dist**2, axis=2) / 0.004**2) * self.mask
                change = before[k] / DX**2 * w / w.sum()
                self.h += change
                spread = (
                    0.71
                    * abs(self.velocity[k, 2])
                    * change
                    / np.maximum(self.h, 0.0001)
                )
                self.u += spread[:, :, None] * dist / 0.005
                self.hits.append([i * DT, *point, before[k], self.velocity[k, 2]])
        if self.drawn or self.displaced or self.hits or self.u.any():
            sw.step(self.pool, DT)
        if tips[:, 6].any():
            wp.launch(
                release,
                CHANNELS,
                inputs=[
                    self.jet,
                    wp.array(tips, dtype=D, device="cpu"),
                    i,
                    wp.vec3(*origin),
                    wp.mat33(*axes.ravel()),
                ],
                device="cpu",
            )
        self.ledger.append(
            [
                self.amount.sum(),
                self.jet.captured.numpy()[0],
                self.jet.lost.numpy()[0],
                self.h.sum() * DX**2 - self.initial,
                self.drawn,
                self.displaced,
                self.immersion,
            ]
        )
        if i % (FLOW_HZ // FPS) == 0:
            order = (i - np.arange(SLOTS)) % SLOTS
            frame = np.c_[self.xyz, self.amount].reshape(SLOTS, CHANNELS, 4)
            self.frames.append(frame[order].transpose(1, 0, 2))
            self.bath.append(np.where(self.mask, self.h + self.bed, 0.0))
        if self.jet.overflow.numpy()[0] or self.pool.invalid.numpy()[0]:
            raise RuntimeError(
                f"Material storage overflow or unstable pool step at {i * DT}"
            )

    def record(self):
        return {
            "sections": np.array(self.frames),
            "bath": np.array(self.bath),
            "ledger": np.array(self.ledger),
            "hits": np.array(self.hits).reshape(-1, 6),
            "pool_initial": self.initial,
        }
