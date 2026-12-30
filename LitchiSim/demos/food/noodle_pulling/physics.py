"""Initial dough profile for the shared elastoplastic strand."""
import numpy as np

from litchisim.engine.backend.custom.plastic_strand import Strand as PlasticStrand, closest_segments, norm


class Strand(PlasticStrand):
    def __init__(self, cfg, start, end):
        s = np.linspace(0., 1., cfg['segments']+1)
        nodes = start+(end-start)*s[:, None]
        nodes[:, 2] -= .012*np.sin(np.pi*s)
        radii = cfg['radius_m']*(.81+.19*np.sin(np.pi*(s[:-1]+s[1:])/2))
        super().__init__(cfg, nodes, radii, floor_velocity_retention=.7, radial_compression=True)
