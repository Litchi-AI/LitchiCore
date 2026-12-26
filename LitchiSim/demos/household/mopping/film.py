"""Mop puddles, textures and scene measurements for the shared surface film."""
import numpy as np

from litchisim.engine.backend.custom.surface_film import SurfaceFilm as PorousPadFilm


class SurfaceFilm(PorousPadFilm):
    def __init__(self, cfg):
        def initial_depth(x, y):
            h = np.zeros_like(x)
            for cx, cy, sx, sy, depth in cfg['film']['puddles']:
                if min(sx, sy, depth) <= 0:
                    raise ValueError('positive puddle widths and depths are required')
                radius2 = ((x-cx)/sx)**2 + ((y-cy)/sy)**2
                h += depth*np.exp(-.5*radius2)*(radius2 < 15)
            return h

        super().__init__(cfg['film'], cfg['mop'], initial_depth=initial_depth)

    def observe(self, batch):
        """Refresh the CPU textures and gauges only when observing world zero."""
        self.max_water_error, self.max_dirt_error = map(float, batch.errors[:1].numpy()[0])
        state = batch.read_environment(0)
        self.h, self.pigment = state['h'], state['pigment']
        self.load, self.dirt_load = state['load'], state['dirt_load']

    def floor_texture(self):
        # RGB is the measured pigment's optical attenuation; alpha follows
        # liquid depth. A separate glossy material exposes the wet film.
        mass = self.pigment
        optical = np.exp(-mass[..., None]*np.array([42., 92., 170.]))
        colour = np.array([.72, .40, .16])*optical
        alpha = 1-np.exp(-self.h/.00012)
        rgba = np.concatenate((np.clip(colour, 0, 1), alpha[..., None]), axis=-1)
        return np.uint8(np.clip(rgba[::-1]*255, 0, 255))

    def cloth_texture(self):
        load = self.dirt_load.reshape(self.nx, self.ny).T
        dirt = 1-np.exp(-load/2e-5)
        x = np.arange(self.nx*12)[None, :]
        y = np.arange(self.ny*12)[:, None]
        weave = .94+.04*np.sin(x*1.8)*np.cos(y*1.7)
        dye = np.repeat(np.repeat(dirt, 12, axis=0), 12, axis=1)
        rgb = np.array([.82, .88, .83])[None, None, :]*(1-dye[..., None]*np.array([.20, .60, .82]))
        return np.uint8(np.clip(rgb*weave[..., None]*255, 0, 255))

    def metrics(self):
        return dict(floor_water_ml=self.floor_water()*1e6, mop_water_ml=float(self.load.sum())*1e6,
                    floor_pigment_g=self.floor_dirt()*1000, mop_pigment_g=float(self.dirt_load.sum())*1000,
                    removed_fraction=1-self.floor_dirt()/max(self.initial_floor_dirt, 1e-30),
                    maximum_pad_saturation=float(np.max(self.load/np.maximum(self.capacity, 1e-30))),
                    maximum_water_balance_error_m3=self.max_water_error,
                    maximum_pigment_balance_error_kg=self.max_dirt_error)
