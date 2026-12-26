"""Multi-pan watercolour transport in a wet brush, on stock and on a blotter.

Volumes are in m³ and each colour is a separate mass tracer in kg. The
surface-film solver advects tracers on identical copies of the water field.
Only one copy of the liquid contributes to the physical budget.
"""

import itertools

import numpy as np

from litchisim.engine.backend.custom.surface_film import SurfaceFilm
from litchisim.engine.backend.custom.surface_film_batch import PadInputs

from .color import CONCENTRATION, DEVICE, DX, pressure
from .scene import WELLS, M

EDGE = 36
PAN = 50
BRUSH_LIMIT = 46e-9
DISSOLVE = 0.31
CELL = DX**2
HALF = EDGE * DX * 0.5
AXIS = (np.arange(EDGE) + 0.5 - EDGE / 2) * DX
WEIGHT = np.exp(-0.5 * (AXIS[:, None] ** 2 + AXIS**2) / 0.00355**2)
WEIGHT /= WEIGHT.sum()
PAPER = -1
BLOT = -3
AIR = -2
SOURCE_DEPTH = 0.000265


def events(surface):
    edges = np.flatnonzero(np.r_[True, surface[:-1] != surface[1:], True])
    return [
        (int(surface[a]), int(a), int(b))
        for a, b in itertools.pairwise(edges)
        if surface[a] != AIR
    ]


def donor(depth, capacity, surface, volume):
    # The pad uses x-major storage. The film uses y-major storage.
    n = len(depth)
    limits = [-0.5 * n * DX, 0.5 * n * DX]
    uptake, scrub = (
        (9.6, 15.0)
        if surface >= 0
        else ((19.0, 150.0) if surface == BLOT else (0.98, 17.0))
    )
    spec = {
        "resolution_m": DX,
        "x_m": limits,
        "y_m": limits,
        "viscosity_Pa_s": 0.16,
        "density_kg_m3": 1050.0,
        "pigment_kg_m3": CONCENTRATION,
        "pressure_scale_Pa": 1280.0,
        "uptake_s_inv": uptake,
        "scrub_m_inv": scrub,
        "entrainment": 0.0,
    }
    ny, nx = capacity.shape
    pad = {
        "nx": nx,
        "ny": ny,
        "width_m": nx * DX,
        "length_m": ny * DX,
        "initial_water_m3": 0.0,
        "capacity_m3": float(capacity.sum()),
    }
    src = SurfaceFilm(spec, pad, initial_depth=lambda x, y: depth)
    src.capacity[:] = capacity.T.ravel()
    src.load[:] = volume.T.ravel()
    return src


def transfer(batch, center, field, v, dt):
    n = batch.num_envs
    feed = PadInputs.from_numpy(
        np.tile([*center, 0.0], (n, 1)),
        np.tile(np.eye(3), (n, 1, 1)),
        np.tile(field.ravel(), (n, 1)),
        np.tile([*v, 0.0], (n, 1)),
        device=DEVICE,
    )
    batch.step(dt, feed)


def region(xy, force):
    active = xy[force > 0]
    lo = np.floor(active.min(0) / DX).astype(int) - 6
    hi = np.ceil(active.max(0) / DX).astype(int) + 6
    return lo, hi


def wet_pan(height):
    grid = (np.arange(PAN) + 0.5 - PAN * 0.5) * DX
    return height * ((grid**2 + grid[:, None] ** 2) < 0.00822**2)


class Brush:
    """One spatial liquid inventory shared by all contacts of the hand-held tool."""

    def __init__(self, data, depth):
        self.hz = int(data["film_hz"])
        self.surface = data["surface"]
        self.forces = data["loads"]
        self.xy = data["pos"]
        self.slip = data["slip"]
        self.pans = np.unique(self.surface[self.surface >= 0])
        self.channels = len(self.pans)
        self.source = np.array([wet_pan(depth) for _ in self.pans]).reshape(
            -1, PAN, PAN
        )
        self.start = self.source.sum((1, 2)) * CELL
        self.sink = {}
        self.wet = {}
        self.origins = {}
        for key in (PAPER, BLOT):
            hit = self.surface == key
            if hit.any():
                lo, hi = region(self.xy[hit], self.forces[hit])
            else:
                lo, hi = np.zeros(2, int), np.full(2, 4)
            self.origins[key] = lo
            self.wet[key] = np.zeros(tuple((hi - lo)[::-1]))
            self.sink[key] = np.zeros((self.channels, *self.wet[key].shape))
        self.volume = np.zeros((EDGE, EDGE))
        self.dye = np.zeros((self.channels, EDGE, EDGE))
        self.inventory = np.zeros((len(self.surface), 1 + self.channels))
        self.errors = np.zeros(2)
        self.slices = []
        self.changes = []
        self.ledger = []
        self.end = 0

    def measure(self):
        return np.r_[self.volume.sum(), self.dye.sum((1, 2))]

    def load(self, pan, a, b):
        c = int(np.searchsorted(self.pans, pan))
        src = donor(self.source[c], WEIGHT * BRUSH_LIMIT, pan, self.volume)
        batch = src.batch(1, device=DEVICE)
        before = self.measure()
        for i in range(a, b):
            local = self.xy[i] - WELLS[pan, :2] * M
            f = self.forces[i]
            center = (f @ local) / f.sum()
            field = pressure(local, f, center - HALF, (EDGE, EDGE))
            transfer(batch, center, field, self.slip[i], 1 / self.hz)
            water = batch.fields.load.numpy().sum()
            self.inventory[i] = before
            self.inventory[i, 0] = water
            self.inventory[i, c + 1] += (water - before[0]) * CONCENTRATION
        self.errors = np.maximum(self.errors, batch.validate()[0])
        result = batch.read_environment(0)
        self.source[c] = result["h"]
        self.volume = result["load"].reshape(EDGE, EDGE).T.copy()
        self.dye[c] += result["dirt_load"].reshape(EDGE, EDGE).T

    def mark(self, key, a, b):
        ids = np.nonzero(self.dye.sum((1, 2)) > 0)[0]
        if not len(ids):
            return
        lo, hi = region(self.xy[a:b], self.forces[a:b])
        nx, ny = hi - lo
        x, y = lo - self.origins[key]
        liquid = self.wet[key][y : y + ny, x : x + nx]
        dest = self.sink[key][:, y : y + ny, x : x + nx]
        cap = np.full_like(liquid, CELL * (0.00044 if key == BLOT else 0.00011))
        src = donor(self.volume / CELL, cap, key, liquid)
        # Each scalar tracer is normalized to the same mass for the shared
        # FilmBatch conservation check. Undo that normalization on observation.
        old = self.dye[ids].sum((1, 2))
        scale = old / src.dirt_total()
        batch = src.batch(len(ids), device=DEVICE)
        seeds = self.dye[ids] / (scale[:, None, None] * CELL)
        batch.fields.pigment.assign(np.ascontiguousarray(seeds.reshape(len(ids), -1)))
        last = np.zeros((len(ids), ny, nx))
        for i in range(a, b):
            f = self.forces[i]
            center = f @ self.xy[i] / f.sum()
            field = pressure(
                self.xy[i], f, lo * DX, (nx, ny), sigma=1.07 if key == PAPER else 1.65
            )
            transfer(
                batch,
                (lo + hi) * (0.5 * DX) - center,
                field,
                -self.slip[i],
                1 / self.hz,
            )
            # Keep the same liquid history for the brush shader and ledger.
            self.inventory[i, 0] = batch.fields.h.numpy()[0].sum() * CELL
            self.inventory[i, 1 + ids] = (
                batch.fields.pigment.numpy().sum(1) * CELL * scale
            )
            if i % (self.hz // 100) == 0 or i == b - 1:
                sample = (
                    batch.fields.dirt_load.numpy()
                    .reshape(len(ids), nx, ny)
                    .transpose(0, 2, 1)
                )
                sample = sample * scale[:, None, None]
                change = sample - last
                mask = np.any(change > 0, axis=0)
                if mask.any():
                    yy, xx = np.nonzero(mask)
                    pix = (yy + y) * self.wet[key].shape[1] + xx + x
                    payload = np.zeros((len(pix), 1 + self.channels), np.float64)
                    payload[:, 0] = pix
                    payload[:, 1 + ids] = change[:, mask].T
                    self.changes.append(payload)
                    self.slices.append((i, key, len(pix)))
                last = sample
        err = batch.validate()
        self.errors = np.maximum(
            self.errors, [err[:, 0].max(), (err[:, 1] * scale).max()]
        )
        liquid[:] = batch.fields.load.numpy()[0].reshape(nx, ny).T
        dest[ids] += last
        self.volume = batch.fields.h.numpy()[0].reshape(EDGE, EDGE) * CELL
        self.dye[ids] = (
            batch.fields.pigment.numpy().reshape(len(ids), EDGE, EDGE)
            * CELL
            * scale[:, None, None]
        )

    def solve(self):
        for key, a, b in events(self.surface):
            before = self.measure()
            self.inventory[self.end : a] = before
            # In flight some of the mobile wash equilibrates within the bundle.
            # The same linear map acts on water and each conserved tracer.
            relax = 1.0 - np.exp(-(a - self.end) / (self.hz * DISSOLVE))
            self.volume += relax * (before[0] * WEIGHT - self.volume)
            self.dye += relax * (before[1:, None, None] * WEIGHT - self.dye)
            if key >= 0:
                self.load(key, a, b)
            else:
                self.mark(key, a, b)
            after = self.measure()
            self.ledger.append(np.r_[key, a, b, before, after])
            self.end = b
        self.inventory[self.end :] = self.measure()
        removed = self.start - self.source.sum((1, 2)) * CELL
        out = self.sink[PAPER].sum((1, 2)) + self.sink[BLOT].sum((1, 2))
        balance = removed * CONCENTRATION - self.measure()[1:] - out
        water = (
            removed.sum() - self.volume.sum() - sum(q.sum() for q in self.wet.values())
        )
        self.errors = np.maximum(
            self.errors, [abs(water), np.max(np.abs(balance), initial=0.0)]
        )
        changes = (
            np.vstack(self.changes)
            if self.changes
            else np.zeros((0, 1 + self.channels))
        )
        return {
            "pans": self.pans,
            "inventory": self.inventory,
            "dx": DX,
            "ledger": np.array(self.ledger),
            "deposited": self.sink[PAPER],
            "blotted": self.sink[BLOT],
            "wet_stock": self.wet[PAPER],
            "wet_towel": self.wet[BLOT],
            "stock_origin": self.origins[PAPER] * DX,
            "towel_origin": self.origins[BLOT] * DX,
            "extracted": removed,
            "conservation": self.errors,
            "source_depth": self.source,
            "brush_volume": self.volume,
            "brush_mass": self.dye,
            "patches": np.array(self.slices, dtype=np.int32).reshape(-1, 3),
            "pixels": changes[:, 0].astype(np.int32),
            "masses": changes[:, 1:],
        }


def paint(data, depth=SOURCE_DEPTH):
    return Brush(data, 0.0 if str(data["control"]) == "dry" else depth).solve()
