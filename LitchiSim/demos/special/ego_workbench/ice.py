"""Open scoop transport with gravity, ice-ice impulses and moving wall friction."""
import torch
import warp as wp

from litchisim.engine.backend.custom.device import cuda_device


wp.set_module_options({"max_unroll": 1})

_R = .010
_H = 1.0/180
_N = 6


@wp.func
def _resolve(v: wp.vec3, n: wp.vec3, boundary: wp.vec3, friction: float):
    rel = v - boundary
    closing = wp.min(0., wp.dot(rel, n))
    tangent = rel - wp.dot(rel, n) * n
    factor = wp.min(1., -friction * closing / (wp.length(tangent) + 1.e-8))
    return v - closing * n - factor * tangent


@wp.kernel
def _advance(q: wp.array2d(dtype=wp.vec3), v: wp.array2d(dtype=wp.vec3),
             scoop: wp.array(dtype=wp.vec4), speed: wp.array(dtype=wp.vec4),
             mu: wp.array(dtype=float), cmd: wp.array(dtype=wp.vec4)):
    w = wp.tid()
    a = cmd[w]
    t = scoop[w]
    goal = wp.vec4(.36*a[0], .195*a[1], .255*a[2], 2.95*a[3])
    u = speed[w]
    up = wp.vec3(0., 0., 1.)
    for sub in range(6):
        u += .105 * (goal-u)
        old = t
        t += _H * u
        t[0] = wp.clamp(t[0], -.185, .235)
        t[1] = wp.clamp(t[1], -.044, .044)
        t[3] = wp.clamp(t[3], 0., 1.26)
        # The rigid blade must clear the tray lip and the cup before crossing.
        if t[2] < .064 and old[0] >= .067:
            t[0] = wp.max(t[0], .067)
        if t[2] < .111 and old[0] >= .021:
            t[0] = wp.max(t[0], .021)
        floor = float(.023)
        if t[0] < .067:
            floor = .064
        if t[0] < .021:
            floor = .111
        sn = wp.sin(t[3])
        cs = wp.cos(t[3])
        t[2] = wp.clamp(t[2], floor + .057*sn, .248)
        u = (t-old) / _H
        xaxis = wp.vec3(cs, 0., sn)
        yaxis = wp.vec3(0., 1., 0.)
        normal = wp.vec3(-sn, 0., cs)
        center = wp.vec3(t[0], t[1], t[2])
        for i in range(_N):
            vel = v[w, i] - 9.81*_H*up
            v[w, i] = vel
            q[w, i] = q[w, i] + _H * vel

        for solve in range(3):
            for i in range(_N):
                p = q[w, i]
                vel = v[w, i]
                for j in range(i):
                    d = p - q[w, j]
                    dist = wp.length(d)
                    if dist < 2.*_R:
                        n = wp.normalize(d)
                        dep = (.5*(2.*_R-dist)) * n
                        p += dep
                        q[w, j] = q[w, j] - dep
                        impulse = -.53 * wp.min(0., wp.dot(vel-v[w, j], n)) * n
                        vel += impulse
                        v[w, j] = v[w, j] - impulse
                # Thin open lip, moving back stop and two flanges in scoop space.
                d = p-center
                x = wp.dot(d, xaxis)
                y = d[1]
                z = wp.dot(d, normal)
                wall = wp.vec3(u[0]-u[3]*d[2], u[1], u[2]+u[3]*d[0])
                if x > -.057 and x < .062 and wp.abs(y)<.055 and z > -.004 and z < .044:
                    if z < _R:
                        p += (_R-z)*normal
                        vel = _resolve(vel, normal, wall, mu[w])
                    if x > .047:
                        p -= (x-.047)*xaxis
                        vel = _resolve(vel, -xaxis, wall, mu[w])
                    if wp.abs(y) > .040:
                        dside = -wp.sign(y)*yaxis
                        p += (wp.abs(y)-.040)*dside
                        vel = _resolve(vel, dside, wall, mu[w])

                # A bounded low tray, an open cylindrical cup and the work surface.
                base = float(0.)
                if p[0] > .005 and p[0] < .299 and wp.abs(p[1]) < .105:
                    base = .020
                    if p[2] < .062:
                        ox = wp.clamp(p[0], .015, .289)
                        oy = wp.clamp(p[1], -.095, .095)
                        if ox != p[0]:
                            vel[0] = 0.
                        if oy != p[1]:
                            vel[1] = 0.
                        p[0] = ox
                        p[1] = oy
                radial = wp.vec3(p[0]+.120, p[1], 0.)
                radius = wp.length(radial)
                if radius < .075:
                    base = .009
                    if p[2] < .105 and radius > .065:
                        rn = wp.normalize(radial)
                        p -= (radius-.065)*rn
                        vel = _resolve(vel, -rn, wp.vec3(), .18)
                elif p[2] < .105 and radius < .086:
                    rn = wp.normalize(radial)
                    p += (.086-radius)*rn
                    vel = _resolve(vel, rn, wp.vec3(), .18)
                if p[2] < base+_R:
                    p[2] = base+_R
                    vel = _resolve(vel, up, wp.vec3(), .26)
                q[w, i] = p
                v[w, i] = vel
    scoop[w] = t
    speed[w] = u


class Scene:
    action_dim, horizon = 4, 145

    def __init__(self, task, num_envs, device):
        self.cuda = cuda_device(device)
        self.state = s = {k: torch.zeros((num_envs, *dims), device=device)
                          for k, dims in dict(q=(_N, 3), v=(_N, 3), tool=(4,), speed=(4,),
                                              mu=(), stable=()).items()}
        self.initial = s["q"].new_tensor([[x, y, .03] for x in (.111, .140)
                                          for y in (-.026, 0., .026)])
        self.start = s["tool"].new_tensor([.224, 0., .023, 0.])
        self.scale = s["tool"].new_tensor([.25, .05, .25, 1.3])
        self.rate = s["tool"].new_tensor([.36, .2, .26, 3.])
        self._args = [wp.from_torch(s[k], dtype=kind) for k, kind in zip(
            ("q", "v", "tool", "speed", "mu"), (wp.vec3, wp.vec3, wp.vec4, wp.vec4, wp.float32))]
        wp.load_module(module=_advance.module, device=self.cuda)

    def reset(self, mask, random):
        jitter = .003*(random[:, :12].reshape(-1, _N, 2)-.5)
        shift = (random[:, None, 12:14]-.5)*.009
        offset = torch.cat((jitter+shift, torch.zeros_like(jitter[:, :, :1])), 2)
        initial = dict(q=self.initial + offset, tool=self.start, mu=.10+.27*random[:, 14])
        for k, v in self.state.items():
            v.copy_(torch.where(mask.view(-1, *([1]*(v.ndim-1))), initial.get(k, 0.), v))

    def _inside(self):
        x, y, z = self.state["q"].unbind(2)
        return ((x+.120).square()+y.square() < .066**2) & (z < .094)

    def step(self, action):
        wp.launch(_advance, dim=action.shape[0], device=self.cuda,
                  inputs=[*self._args, wp.from_torch(action.contiguous(), dtype=wp.vec4)],
                  stream=wp.stream_from_torch(torch.cuda.current_stream(action.device)))
        s = self.state
        still = (s["v"].square().sum(2) < .04**2)
        satisfied = ((self._inside() & still).sum(1) >= 4)
        s["stable"].copy_((s["stable"]+1) * satisfied)

    def observe(self):
        s = self.state
        return torch.cat([s["tool"]/self.scale, s["speed"]/self.rate,
                          s["q"].flatten(1)*4, s["v"].flatten(1)/2,
                          s["mu"][:, None], s["stable"][:, None]/6,
                          self._inside().float()], 1)

    def evaluate(self):
        s = self.state
        x, y, z = s["q"].unbind(2)
        lifted = ((z-.03)/.16).clamp(0, 1)
        travel = ((.135-x)/.24).clamp(0, 1)
        in_cup = self._inside()
        lost = (z < .017) & ~in_cup
        score = torch.where(in_cup, 1., .26*lifted+.23*travel).mean(1)
        align = (1-(s["tool"][:, 0]-.135).abs()/.14).clamp(0, 1)
        return score+.09*align, s["stable"] >= 6, lost.sum(1)>2

    def expert(self):
        x, y, z, pitch = self.state["tool"].unbind(1)
        lift = x <= .148
        transfer = (z > .195)
        tip = x < -.057
        dx = torch.where(transfer, -.065-x, .135-x)
        dz = torch.where(lift, .208-z, .023-z)
        return torch.stack((dx*28, -y*36, dz*38, (tip*1.16-pitch)*3.3), 1).clamp(-1, 1)


def draw(task, s, g):
    from .kitchen_visual import ice
    ice(s, g)
