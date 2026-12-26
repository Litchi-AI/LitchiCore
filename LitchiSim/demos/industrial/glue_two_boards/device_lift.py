"""Two free boards linked by a yielding wet film, in the lower board's frame."""
import warp as wp

from .device_film import Board, F, M, Profile, Reaction, V, W, _solve


@wp.struct
class Pair:
    # Native free joints use world linear velocity and local angular velocity.
    pa: V
    pb: V
    qa: wp.vec4d  # wxyz
    qb: wp.vec4d
    va: W
    vb: W
    ma: F
    mb: F
    ia: V
    ib: V
    dt: F
    opening: F


@wp.struct
class Impulse:
    lower: W
    upper: W
    force: V
    bridge: W
    active: int
    steps: int
    residual: F
    error: int


@wp.func
def _rotation(q: wp.vec4d):
    return wp.quat_to_matrix(wp.normalize(wp.quatd(q[1], q[2], q[3], q[0])))


@wp.func
def _lin(v: W):
    return V(v[0], v[1], v[2])


@wp.func
def _ang(v: W):
    return V(v[3], v[4], v[5])


@wp.func
def _join(v: V, w: V):
    return W(v[0], v[1], v[2], w[0], w[1], w[2])


@wp.kernel(enable_backward=False)
def _prepare(pairs: wp.array(dtype=Pair), center: V, boards: wp.array(dtype=Board)):
    e = wp.tid()
    p = pairs[e]
    a = wp.transpose(_rotation(p.qa))
    r = a*_rotation(p.qb)
    d = a*(p.pb-p.pa)
    b = Board()
    b.position = center+d
    b.rotation = r
    b.opening = p.opening
    b.dt = p.dt
    b.free = _join(a*(_lin(p.vb)-_lin(p.va))+wp.cross(d, _ang(p.va)), r*_ang(p.vb)-_ang(p.va))
    boards[e] = b


@wp.func
def _mass(p: Pair, relative: wp.mat33d, d: V):
    # The relative Jacobian in A is [-I, skew(d), I, 0; 0, -I, 0, I].
    # Its mobility J inv(M) J^T includes the moment arm of the lower board.
    ia = wp.diag(V(F(1.)/p.ia[0], F(1.)/p.ia[1], F(1.)/p.ia[2]))
    ib = wp.diag(V(F(1.)/p.ib[0], F(1.)/p.ib[1], F(1.)/p.ib[2]))
    c = wp.skew(d)
    rotational = ia+relative*ib*wp.transpose(relative)
    linear = c*ia*wp.transpose(c)
    cross = -(c*ia)
    k = M()
    for i in range(3):
        for j in range(3):
            k[i, j] = linear[i, j]
            k[i, j+3] = cross[i, j]
            k[j+3, i] = cross[i, j]
            k[i+3, j+3] = rotational[i, j]
        k[i, i] = k[i, i]+F(1.)/p.ma+F(1.)/p.mb
    inertia = M()
    for j in range(6):
        axis = W()
        axis[j] = F(1.)
        solution = _solve(k, axis)
        for i in range(6):
            inertia[i, j] = solution[i]
    return inertia


@wp.func
def _norm(v: V):
    return wp.max(wp.abs(v[0]), wp.max(wp.abs(v[1]), wp.abs(v[2])))


@wp.func
def _lower_torque(d: V, impulse: W):
    return wp.cross(_lin(impulse), d)-_ang(impulse)


@wp.func
def _derivative(profiles: wp.array2d(dtype=Profile), e: int, trial: W, dv: W):
    rate = F(0.)
    for j in range(profiles.shape[1]):
        a = profiles[e, j]
        if a.limit > F(0.):
            speed = wp.max(F(0.), wp.dot(a.h, trial))
            rate += wp.dot(a.h, dv)*a.limit*speed/(F(.00001)+speed)
    return rate


@wp.kernel(enable_backward=False)
def _resolve(pairs: wp.array(dtype=Pair), boards: wp.array(dtype=Board),
             profiles: wp.array2d(dtype=Profile), total: wp.array2d(dtype=F),
             reactions: wp.array(dtype=Reaction), out: wp.array(dtype=Impulse)):
    e = wp.tid()
    p = pairs[e]
    b = boards[e]
    r = reactions[e]
    result = Impulse()
    result.active = r.active
    result.error = r.error
    result.lower = p.va
    result.upper = p.vb
    result.bridge = r.bridge
    if r.active == 0 or r.error != 0:
        out[e] = result
        return

    a = _rotation(p.qa)
    d = wp.transpose(a)*(p.pb-p.pa)
    inertia = _mass(p, b.rotation, d)
    resistance = M()
    for i in range(6):
        for j in range(6):
            resistance[i, j] = total[e, 6*i+j]
    system = inertia+p.dt*resistance
    free = _solve(system, inertia*b.free+p.dt*r.bridge)
    v = free
    eps = F(.00001)
    result.error = 5
    for iteration in range(48):
        traction = W()
        slope = M()
        for j in range(profiles.shape[1]):
            strip = profiles[e, j]
            speed = wp.dot(strip.h, v)
            if strip.limit > F(0.) and speed > F(0.):
                scale = strip.limit/(eps+speed)
                traction += scale*speed*strip.h
                slope += (scale*eps/(eps+speed))*wp.outer(strip.h, strip.h)
        res = system*(v-free)+p.dt*traction
        # The original stopping criterion is max(abs(J^T res)) in world space.
        residual = wp.max(_norm(a*_lin(res)), _norm(a*_ang(res)))
        residual = wp.max(residual, _norm(a*_lower_torque(d, res)))
        result.residual = residual
        result.steps = iteration+1
        if residual < F(1.e-7):
            impulse = inertia*(v-b.free)
            lin = a*_lin(impulse)
            result.lower = p.va+_join(-lin/p.ma, wp.cw_div(_lower_torque(d, impulse), p.ia))
            result.upper = p.vb+_join(lin/p.mb, wp.cw_div(wp.transpose(b.rotation)*_ang(impulse), p.ib))
            r.velocity = v
            r.wrench = r.bridge-resistance*v-traction
            result.force = -(a*_lin(r.wrench))
            result.error = 0
            if not wp.isfinite(result.lower) or not wp.isfinite(result.upper) or not wp.isfinite(result.force):
                result.error = 6
            reactions[e] = r
            break
        dv = _solve(system+p.dt*slope, res)
        linear = wp.dot(dv, system*(v-free))
        curvature = wp.dot(dv, system*dv)
        step = F(1.)
        if linear-curvature+p.dt*_derivative(profiles, e, v-dv, dv) < F(0.):
            lo = F(0.)
            hi = F(1.)
            for j in range(16):
                mid = (lo+hi)*F(.5)
                if linear-mid*curvature+p.dt*_derivative(profiles, e, v-mid*dv, dv) > F(0.):
                    lo = mid
                else:
                    hi = mid
            step = (lo+hi)*F(.5)
        v -= step*dv
    out[e] = result


# Keep the nested line search and Newton iterations as device loops.
wp.set_module_options({"max_unroll": 3})

class PairSolver:
    """Advance the coupled impulse and boundary flux in one CUDA graph."""

    def __init__(self, film):
        self.film = film
        self.pairs = wp.empty(film.worlds, dtype=Pair, device=film.device)
        self.result = wp.empty(film.worlds, dtype=Impulse, device=film.device)
        self.inputs = wp.zeros(film.worlds, dtype=Pair, device="cpu").numpy()
        self.graph = None

    def step(self):
        s = self.film
        if self.graph is None:
            with wp.ScopedCapture(device=s.device) as capture:
                wp.launch(_prepare, s.worlds, device=s.device, inputs=[self.pairs, s.material.center, s.boards])
                s._integrate(False)
                wp.launch(_resolve, s.worlds, device=s.device, inputs=[
                    self.pairs, s.boards, s.profiles, s.total, s.result, self.result])
                s._flux()
            self.graph = capture.graph
        wp.capture_launch(self.graph)

    def measure(self):
        values = self.result.numpy()
        for i in (values["error"] != 0).nonzero()[0]:
            code = values["error"][i]
            if code <= 4:
                self.film.measure()
            raise RuntimeError(f"invalid wet impulse in world {i}, code {code}, residual {values['residual'][i]}")
        return values

    def couple(self, poses, joints):
        if self.film.worlds != 1:
            raise ValueError("use device pair inputs for parallel releases")
        row = self.inputs[0]
        for label, pose, joint in zip(("a", "b"), poses, joints, strict=True):
            row["p"+label] = pose[:3]
            row["q"+label] = pose[3:]
            row["v"+label] = joint.qvel
        self.pairs.assign(self.inputs)
        self.step()
        return self.measure()[0]
