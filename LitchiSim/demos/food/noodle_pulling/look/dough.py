"""Display surface of the solved strand: a smooth tube through the recorded nodes."""

import numpy as np
from scipy.interpolate import interp1d

from litchisim.render.ovrtx.film import set_points
from litchisim.render.ovrtx.solids import Part, grid_faces, unit

from . import textures

FINE = 12       # rings per material segment
SIDES = 20
RIPPLE = .04    # hand-pulled dough is never perfectly even; the ripple is fixed to the material


class DoughSurface:
    """Resamples one recorded centreline into a tube with material-locked texture coordinates.

    The curve passes through every solved node and each segment keeps its recorded volume. The rolling
    frame is carried over in time, so the skin never spins or jumps between frames.
    """

    def __init__(self, volume):
        self.volume = volume
        n = len(volume)
        s = np.linspace(0, n, n*FINE+1)
        self.segment = np.minimum(s.astype(int), n-1)
        self.t = (s-self.segment)[:, None]
        rng = np.random.default_rng(5)
        self.ripple = 1+RIPPLE*sum(.5*np.sin(s*k+rng.uniform(0, 6.28)) for k in (.21, .57))
        self.angle = np.linspace(0, 2*np.pi, SIDES+1)
        rings, first = len(s), np.arange(SIDES)
        last, tip = first+(rings-1)*(SIDES+1), np.full(SIDES, rings*(SIDES+1))
        self.faces = np.vstack((grid_faces(rings, SIDES+1), np.c_[tip, first+1, first], np.c_[tip+1, last, last+1]))
        uv = np.dstack(np.broadcast_arrays(s[:, None]/n, self.angle/(2*np.pi)))
        self.uv = np.vstack((uv.reshape(-1, 2), [[0, .5], [1, .5]]))
        self.across = np.array([0., 0., 1.])

    def curve(self, q):
        """Points and radii along the strand: a Hermite curve with chord-weighted tangents."""
        chord = np.diff(q, axis=0)
        length = np.maximum(np.linalg.norm(chord, axis=1, keepdims=True), 1e-9)
        slope, w = chord/length, 1/length
        m = np.vstack((slope[:1], (w[:-1]*slope[:-1]+w[1:]*slope[1:])/(w[:-1]+w[1:]), slope[-1:]))
        i, t = self.segment, self.t
        p = ((2*t**3-3*t**2+1)*q[i]+(3*t**2-2*t**3)*q[i+1]
             + length[i]*((t**3-2*t**2+t)*m[i]+(t**3-t**2)*m[i+1]))
        radius = np.sqrt(self.volume/(np.pi*length[:, 0]))
        node = np.r_[radius[0], .5*(radius[1:]+radius[:-1]), radius[-1]]
        u = (t*t*(3-2*t))[:, 0]
        return p, (node[i]*(1-u)+node[i+1]*u)*self.ripple

    def skin(self, q) -> Part:
        p, radius = self.curve(q)
        tangent = unit(np.vstack((p[1]-p[0], p[2:]-p[:-2], p[-1]-p[-2])))
        x, across = [], self.across
        for d in tangent:
            across = unit(across-d*(d @ across))
            x.append(across)
        self.across, x = x[0], np.array(x)
        n = x[:, None]*np.cos(self.angle)[:, None]+np.cross(tangent, x)[:, None]*np.sin(self.angle)[:, None]
        v = p[:, None]+radius[:, None, None]*n
        out = np.vstack((-tangent[0], tangent[-1]))             # the two cut ends are slightly domed
        tips = p[[0, -1]]+out*radius[[0, -1], None]*.45
        return Part(np.vstack((v.reshape(-1, 3), tips)), self.faces, np.vstack((n.reshape(-1, 3), out)), self.uv)


def add(shop, record, times, maps):
    """The dough at every shutter time, interpolated between neighbouring solver steps."""
    maps = textures.dough_maps(maps)
    shop.look('dough', maps['color'], maps['rough'], .45, normal=maps['normal'],
              enable_diffuse_transmission=True, subsurface_weight=.35, subsurface_scale=.0035,
              subsurface_scattering_color=(.95, .84, .60), subsurface_transmission_color=(1., .92, .72))
    surface = DoughSurface(record['segment_volume_m3'])
    centrelines = interp1d(record['time_s'], record['centreline_m'], axis=0)(times)
    mesh = shop.add('dough', surface.skin(centrelines[0]))
    for frame, q in enumerate(centrelines):
        skin = surface.skin(q)
        set_points(mesh, skin.v, skin.n, frame)
