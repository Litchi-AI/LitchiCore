"""CUDA pressure, shear, meniscus traction and flux of the strip joint.

Each world has its own free board pose, velocity and volume per strip.
The discrete pressure blocks are reduced in strip order in float64.
"""
import numpy as np
import warp as wp

from litchisim.engine.backend.custom.device import cuda_device


F = wp.float64
V = wp.vec3d
W = wp.spatial_vectord
M = wp.spatial_matrixd


@wp.struct
class Material:
    center: V
    lower: V
    upper: V
    dy: F
    spacing: F
    mu: F
    adhesion: F
    yield_stress: F
    gamma: F
    y: wp.array(dtype=F)
    nodes: wp.array(dtype=F)
    weights: wp.array(dtype=F)


@wp.struct
class Board:
    position: V
    rotation: wp.mat33d
    free: W
    inertia: wp.mat33d
    mass: F
    dt: F
    opening: F


@wp.struct
class Reaction:
    bridge: W
    wrench: W
    velocity: W
    active: int
    error: int


@wp.struct
class Profile:
    h: W
    mean: W
    width: F
    limit: F


@wp.func
def _jac(r: V, e: V):
    t = wp.cross(r, e)
    return W(e[0], e[1], e[2], t[0], t[1], t[2])


@wp.func
def _rates(q0: F, q1: F):
    return wp.vec2d(wp.max(-q0, F(0.)), wp.max(q1, F(0.)))


@wp.func
def _quadrature(x: F, w: F, gap: F, h: W, slope: W, jx: W):
    # H is affine across the gap. S integrates hdot from -w/2 to x.
    s = (x + w/F(2.))*h + F(.5)*(x*x - w*w/F(4.))*slope
    return s + (gap/F(2.))*jx


@wp.func
def footprint(m: Material, p: V, a: wp.mat33d, j: int):
    """Local centre, underside height and overlap of the two finite faces."""
    normal = V(a[0, 2], a[1, 2], a[2, 2])
    left = m.center[0]-m.lower[0]
    right = m.center[0]+m.lower[0]
    dy = m.y[j]-p[1]
    for axis in range(2):
        slope = a[0, axis]-a[2, axis]*normal[0]/normal[2]
        offset = a[1, axis]*dy + a[2, axis]*(-m.upper[2]-normal[1]*dy)/normal[2]
        if wp.abs(slope) < F(1.e-12):
            if wp.abs(offset) > m.upper[axis]:
                right = left
        else:
            x1 = p[0]+(-m.upper[axis]-offset)/slope
            x2 = p[0]+(m.upper[axis]-offset)/slope
            left = wp.max(left, wp.min(x1, x2))
            right = wp.min(right, wp.max(x1, x2))
    cx = (left+right)/F(2.)
    z = p[2]+(-m.upper[2]-(cx-p[0])*normal[0]-dy*normal[1])/normal[2]
    return V(cx, z, wp.max(F(0.), right-left))


@wp.kernel(enable_backward=False)
def _strips(m: Material, boards: wp.array(dtype=Board), volume: wp.array2d(dtype=F),
            blocks: wp.array3d(dtype=F), profiles: wp.array2d(dtype=Profile),
            split: wp.array2d(dtype=wp.vec2d), error: wp.array(dtype=int)):
    e, j = wp.tid()
    b = boards[e]
    if volume[e, j] <= F(0.):
        return
    a, p = b.rotation, b.position
    normal = V(a[0, 2], a[1, 2], a[2, 2])
    if normal[2] < F(.98):
        wp.atomic_max(error, e, 1)
        return
    span = footprint(m, p, a, j)
    cx, z, overlap = span[0], span[1], span[2]
    if overlap <= F(0.):
        return
    dy = m.y[j]-p[1]
    h = z-(m.center[2]+m.lower[2])
    lower_bound = F(0.)
    if b.opening > F(0.):
        lower_bound = m.spacing/F(5.)
        h = wp.max(h, lower_bound)
    if h <= F(0.):
        wp.atomic_max(error, e, 2)
        return
    width = wp.min(overlap, volume[e, j]/(h*m.dy))
    arm = V(cx-p[0], dy, z-p[2])
    # Compute the same capillary wrench at the wet centre as on the moving board.
    bridge = wp.clamp(width/h-F(1.), F(0.), F(1.))
    pressure = wp.min(F(2.)*m.gamma/wp.max(h, m.spacing), m.adhesion)
    force = -(pressure*bridge*width*m.dy/normal[2])*normal
    torque = wp.cross(arm, force)
    sx = -normal[0]/normal[2]
    ex, ey = V(F(1.), F(0.), F(0.)), V(F(0.), F(1.), F(0.))
    axis_n = normal/normal[2]
    tangent = V(F(1.), F(0.), sx)
    hc = _jac(arm, axis_n)
    hs = _jac(tangent, axis_n) - _jac(V(), axis_n)
    mean = W()
    weight = F(0.)
    for i in range(m.nodes.shape[0]):
        x = width*m.nodes[i]/F(2.)
        gap = wp.max(h+sx*x, lower_bound)
        if gap <= F(0.):
            wp.atomic_max(error, e, 3)
            return
        coeff = width/F(2.)*m.weights[i]*F(12.)*m.mu/(gap*gap*gap)
        mean += coeff*_quadrature(x, width, gap, hc, hs, _jac(arm+x*tangent, ex))
        weight += coeff
    mean = mean/weight
    squeeze, shear = M(), M()
    for i in range(m.nodes.shape[0]):
        x = width*m.nodes[i]/F(2.)
        gap = wp.max(h+sx*x, lower_bound)
        pos = arm + x*tangent
        jx, jy = _jac(pos, ex), _jac(pos, ey)
        residual = _quadrature(x, width, gap, hc, hs, jx)-mean
        c = width/F(2.)*m.weights[i]*m.mu*m.dy/gap
        squeeze += (F(12.)*c/(gap*gap))*wp.outer(residual, residual)
        shear += c*(wp.outer(jx, jx) + wp.outer(jy, jy))

    normal_force = -(squeeze*b.free)[2]
    factor = F(1.)
    limit = F(0.)
    if b.opening > F(0.):
        available = wp.max(b.opening-pressure, F(0.))
        yield_pressure = wp.min(m.yield_stress*width/(F(2.)*h), available)
        limit = bridge*yield_pressure*width*m.dy
        if normal_force < F(0.):
            factor = bridge*wp.min(F(1.), (available-yield_pressure)*width*m.dy/(-normal_force))
    elif normal_force < F(0.):
        factor = F(0.)
    mat = factor*squeeze + shear
    for i in range(6):
        for k in range(6):
            blocks[e, j, i*6+k] = mat[i, k]
    for i in range(3):
        blocks[e, j, 36+i] = force[i]
        blocks[e, j, 39+i] = torque[i]
    profile = Profile()
    profile.h = hc
    profile.mean = mean
    profile.width = width
    profile.limit = limit
    profiles[e, j] = profile
    q0 = wp.dot(mean, b.free)
    rates = _rates(q0, q0-width*wp.dot(hc, b.free))
    s = rates[0]+rates[1]
    ratio = wp.vec2d(F(.5), F(.5))
    if s > F(1.e-20):
        ratio = rates/s
    split[e, j] = ratio

@wp.kernel(enable_backward=False)
def _reduce(blocks: wp.array3d(dtype=F), total: wp.array2d(dtype=F)):
    e, column = wp.tid()
    value = F(0.)
    for j in range(blocks.shape[1]):
        value += blocks[e, j, column]
    total[e, column] = value


@wp.func
def _solve(matrix: M, rhs: W):
    # Gaussian elimination without pivoting. The mass plus dt times the resistance
    # is positive definite even for a completely dry world.
    a = matrix
    x = rhs
    for k in range(6):
        for i in range(k+1, 6):
            u = a[i, k]/a[k, k]
            for j in range(k+1, 6):
                a[i, j] = a[i, j] - u*a[k, j]
            x[i] = x[i] - u*x[k]
    for ii in range(6):
        i = 5-ii
        y = x[i]
        for j in range(i+1, 6):
            y -= a[i, j]*x[j]
        x[i] = y/a[i, i]
    return x


@wp.kernel(enable_backward=False)
def _press(boards: wp.array(dtype=Board), total: wp.array2d(dtype=F),
           error: wp.array(dtype=int), reactions: wp.array(dtype=Reaction)):
    e = wp.tid()
    b = boards[e]
    result = Reaction()
    k = M()
    bridge = W()
    mass = M()
    trace = F(0.)
    for i in range(6):
        bridge[i] = total[e, 36+i]
        for j in range(6):
            k[i, j] = total[e, i*6+j]
        trace += k[i, i]
    for i in range(3):
        mass[i, i] = b.mass
        for j in range(3):
            mass[i+3, j+3] = b.inertia[i, j]
    result.error = error[e]
    result.bridge = bridge
    result.velocity = b.free
    if trace > F(0.):
        result.active = 1
        if b.opening == F(0.):
            v = _solve(mass+b.dt*k, mass*b.free+b.dt*bridge)
            result.velocity = v
            result.wrench = bridge-k*v
    if not wp.isfinite(trace) or not wp.isfinite(result.velocity):
        result.error = 4
    reactions[e] = result


@wp.kernel(enable_backward=False)
def _advance(boards: wp.array(dtype=Board), reactions: wp.array(dtype=Reaction),
             profiles: wp.array2d(dtype=Profile), flux: wp.array2d(dtype=wp.vec2d)):
    e, j = wp.tid()
    profile = profiles[e, j]
    v = reactions[e].velocity
    if profile.width > F(0.):
        q0 = wp.dot(profile.mean, v)
        q1 = q0-profile.width*wp.dot(profile.h, v)
        flux[e, j] += boards[e].dt*_rates(q0, q1)


class StripSolver:
    """Wetted film operator, advanced once per rigid step on the MPM device."""

    def __init__(self, film, worlds, device):
        self.device = cuda_device(device)
        self.worlds = worlds
        if type(worlds) is not int or worlds < 1 or film.n < 1 or film.mu <= 0.:
            raise ValueError("positive world count, strip count and dynamic viscosity required")
        self.shape = worlds, film.n
        self.material = m = Material()
        m.center = V(*film.c)
        m.lower = V(*film.ha)
        m.upper = V(*film.hb)
        m.spacing = film.spacing
        m.dy = film.dy
        m.mu = film.mu
        m.adhesion = film.adhesion
        m.yield_stress = film.yield_stress
        m.gamma = film.gamma_cos
        with wp.ScopedDevice(self.device):
            m.y = wp.array(film.y, dtype=F)
            m.nodes = wp.array(film.quadrature[0], dtype=F)
            m.weights = wp.array(film.quadrature[1], dtype=F)
            self.volume = wp.zeros(self.shape, dtype=F)
            self.boards = wp.zeros(worlds, dtype=Board)
            self.blocks = wp.empty((worlds, film.n, 42), dtype=F)
            self.profiles = wp.empty(self.shape, dtype=Profile)
            self.split = wp.empty(self.shape, dtype=wp.vec2d)
            self.flux = wp.empty(self.shape, dtype=wp.vec2d)
            self.error = wp.empty(worlds, dtype=int)
            self.total = wp.empty((worlds, 42), dtype=F)
            self.result = wp.empty(worlds, dtype=Reaction)
            self.reset()
        self.input = wp.zeros(worlds, dtype=Board, device="cpu").numpy()
        self.graphs = {}

    def reset(self):
        self.error.zero_()
        self.volume.zero_()
        self.flux.zero_()
        self.split.fill_(wp.vec2d(F(.5), F(.5)))

    def _flux(self):
        wp.launch(_advance, self.shape, device=self.device, inputs=[
            self.boards, self.result, self.profiles, self.flux])

    def _integrate(self, press):
        self.blocks.zero_()
        self.profiles.zero_()
        wp.launch(_strips, self.shape, device=self.device, inputs=[
            self.material, self.boards, self.volume, self.blocks, self.profiles, self.split, self.error])
        wp.launch(_reduce, (self.worlds, 42), device=self.device, inputs=[self.blocks, self.total])
        wp.launch(_press, self.worlds, device=self.device, inputs=[
            self.boards, self.total, self.error, self.result])
        if press:
            self._flux()

    def step(self, *, press=True):
        if press not in self.graphs:
            with wp.ScopedCapture(device=self.device) as capture:
                self._integrate(press)
            self.graphs[press] = capture.graph
        wp.capture_launch(self.graphs[press])

    def measure(self):
        values = self.result.numpy()
        bad = np.flatnonzero(values['error'])
        if bad.size:
            i = bad[0]
            code = int(values['error'][i])
            if code == 1:
                raise ValueError("Reynolds film requires an upright, nearly parallel board")
            if code in (2, 3):
                raise RuntimeError(f"wet film collapsed in world {i}, nonpositive physical gap")
            raise RuntimeError(f"nonfinite squeeze response in world {i}")
        return values

    def couple(self, p, rotation, velocity, dt, *, mass=0., inertia=None, opening=0.):
        """Match a single rigid boundary, in world space or the lower board's frame."""
        if self.worlds != 1:
            raise ValueError("use device inputs and step for replicated strips")
        if opening < 0. or (opening == 0. and (mass <= 0. or inertia is None)):
            raise ValueError("positive lift pressure or dynamic press inertia required")
        data = self.input[0]
        data['position'] = p
        data['rotation'] = rotation
        data['free'] = velocity
        data['mass'] = mass
        data['dt'] = dt
        data['opening'] = opening
        if inertia is not None:
            data['inertia'] = inertia
        self.boards.assign(self.input)
        self.step(press=opening == 0.)
        return self.measure()[0]
