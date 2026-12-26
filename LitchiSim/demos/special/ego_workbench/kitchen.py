"""Contact rolling, finite-volume rinsing and pressure-driven icing at 30 Hz."""
from math import tau

import torch

from litchisim.engine.backend.custom.device import cuda_device


def _cat(*fields):
    return torch.cat([x.reshape(x.shape[0], -1) for x in fields], 1)


class _Batch:
    def __init__(self, n, device, **sizes):
        self.cuda = cuda_device(device)
        self.state = {k: torch.zeros((n, *size), device=device) for k, size in sizes.items()}

    def _start(self, mask, **values):
        for k, v in self.state.items():
            v.copy_(torch.where(mask.view(-1, *([1] * (v.ndim-1))), values.get(k, 0.), v))


class Rolling(_Batch):
    """Plane-strain material strips. Pressure yields the rest height under a rigid roll."""

    action_dim, horizon = 2, 132
    strips = 30

    def __init__(self, n, device):
        super().__init__(n, device, start=(), radius=(), stiffness=(), y=(), gap=(), angle=(),
                         rest=(self.strips,), h=(self.strips,), load=(), velocity=())
        self.u = (torch.arange(self.strips, device=device) + .5) * (2 / self.strips) - 1
        self.width = (1-self.u.square()).sqrt()

    def reset(self, mask, random):
        h = .025 + random[:, 0] * .003
        self._start(mask, start=h, radius=.064 + random[:, 1] * .005,
                    stiffness=39e3 + random[:, 2] * 6e3, y=-.112 + .01*random[:, 3],
                    rest=h[:, None], h=h[:, None], gap=.038)

    def _centers(self):
        s = self.state
        # Constant strip width and area. Extension balances the loss of thickness.
        length = (2/self.strips * s["radius"] * s["start"])[:, None] / s["h"]
        return length.cumsum(1) - (length + length.sum(1, keepdim=True)) * .5, length

    def step(self, action):
        s = self.state
        y, gap, v = s["y"], s["gap"], s["velocity"]
        for _ in range(2):
            v.lerp_(.178 * action[:, 0], .38)
            y.add_(v/60).clamp_(-.146, .146)
            gap.lerp_(.038 - .028 * action[:, 1].relu(), .28)
            center, length = self._centers()
            dy2 = (center - y[:, None]).square()
            # 23 mm cylinder, with plane contact projected onto the top of each parcel.
            clearance = gap[:, None] + .023 - (.023**2 - dy2).relu().sqrt()
            rest, h = s["rest"], s["h"]
            strain = (1 - clearance/rest).relu()
            pressure = strain * s["stiffness"][:, None]
            # Perzyna flow above 1.4 kPa. Limit return mapping to stay above the die gap.
            excess = (pressure - 1400).relu() / s["stiffness"][:, None]
            rest.sub_(.47 * excess * rest)
            h.copy_(torch.minimum(torch.lerp(h, rest, .24), clearance))
            width = (2*s["radius"])[:, None] * self.width
            load = (pressure * length * width).sum(1)
            s["load"].copy_(load)
            s["angle"].add_(v / (60*.023) * (load/1.5).clamp(0, 1))

    def observe(self):
        s = self.state
        return _cat(s["y"]/.146, s["velocity"]/.18, s["gap"]/.038, s["start"]/.027,
                    s["radius"]/.066, s["stiffness"]/42000, s["load"]/55,
                    s["rest"]/s["start"][:, None], s["h"]/s["start"][:, None])

    def evaluate(self):
        s = self.state
        ratio = s["rest"]/s["start"][:, None]
        error = (ratio - .68).abs()
        ok = (error.mean(1) < .046) & (error.amax(1) < .125) & (s["gap"] > .033)
        fail = ratio.amin(1) < .49
        return 1-error.mean(1)/.32, ok, fail

    def expert(self):
        s = self.state
        push = (.038 - s["start"]*.632)/.028
        return _cat((.124-s["y"]).mul(90).clamp(-.85, .85), push*(s["y"] < .113))


class Rinse(_Batch):
    """Jet footprint, soluble surface mass and a mixed drain tank. Volumes in mL."""

    action_dim, horizon = 3, 160

    def __init__(self, n, device):
        super().__init__(n, device, xy=(2,), nozzle=(2,), pieces=(4, 2), flow=(),
                         supply=(), tap=(), film=(4,), dirt=(4,), wet=(4,), residue=(),
                         drained=(), waste=(), volume=(), water=())
        self.layout = self.state["xy"].new_tensor([[-.055, -.046], [.055, -.046],
                                                  [.055, .046], [-.055, .046]])

    def reset(self, mask, random):
        start = random[:, :2]*.024
        self._start(mask, xy=start, nozzle=start, pieces=self.layout + .014*(
            random[:, 2:10].reshape(-1, 4, 2) - .5), dirt=.85+.15*random[:, 10:14],
            supply=4.7+random[:, 14]*.8, film=13.+random[:, 15:16]*2., volume=55.)

    def step(self, action):
        s = self.state
        s["xy"].add_(.0105 * action[:, :2]).clamp_(-.095, .095)
        s["nozzle"].lerp_(s["xy"], .52)
        s["tap"].lerp_(action[:, 2].relu()*s["supply"], .42)
        s["flow"].lerp_(s["tap"], .47)
        flow = s["flow"]
        radius2 = (s["pieces"] - s["nozzle"][:, None, :]).square().sum(2)
        footprint = torch.exp(-radius2 / (2*.027**2))
        contact = flow[:, None]*footprint/footprint.sum(1, keepdim=True).clamp_min(1.)
        s["wet"].mul_(.86).add_(contact*.14)
        # Exact integration of dc/dV = -c / film_volume. Effluent enters the tub.
        removed = s["dirt"] * (-torch.expm1(-contact / s["film"]))
        s["dirt"].sub_(removed)
        s["residue"].add_(removed.sum(1))
        s["water"].add_(flow)
        s["volume"].add_(flow)
        out = torch.minimum(s["volume"], .38 * s["volume"].sqrt())
        lost = s["residue"] * out / s["volume"].clamp_min(.001)
        s["residue"].sub_(lost)
        s["waste"].add_(lost)
        s["volume"].sub_(out)
        s["drained"].add_(out)

    def observe(self):
        s = self.state
        return _cat(s["xy"]*10, s["nozzle"]*10, s["pieces"]*10, s["flow"]/6, s["tap"]/6,
                    s["dirt"], s["wet"]/5, s["supply"]/6, s["film"]/15, s["water"]/550,
                    s["volume"]/210, s["residue"]/4)

    def evaluate(self):
        s = self.state
        dirty = s["dirt"]
        ok = (dirty.amax(1) < .075) & (s["flow"] < .15)
        fail = (s["volume"] > 210) | (s["water"] > 550)
        return 1 - dirty.mean(1) - s["water"]/5500, ok, fail

    def expert(self):
        s = self.state
        delta = s["pieces"] - s["xy"][:, None, :]
        d = delta.square().sum(2)
        nearest = (d + (s["dirt"] < .067).float()).argmin(1)
        move = delta.gather(1, nearest[:, None, None].expand(-1, 1, 2)).squeeze(1)
        on = (s["dirt"].amax(1) >= .067)
        return _cat((move/.0105).clamp(-1, 1)*on[:, None], (on & (d.amin(1) < .0012)).float())


class Frosting(_Batch):
    """Yield pressure nozzle depositing volume into 64 moving angular cells."""

    action_dim, horizon = 3, 168
    sectors = 64

    def __init__(self, n, device):
        super().__init__(n, device, phase=(), omega=(), offset=(), viscosity=(), pressure=(),
                         ring=(self.sectors,), waste=(), total=(), radius=(), rate=())
        self.theta = torch.arange(self.sectors, device=device)*tau/self.sectors

    def reset(self, mask, random):
        self._start(mask, radius=.078+.009*random[:, 0], viscosity=.96+.08*random[:, 1],
                    offset=.016*(random[:, 2]-.5), phase=tau*random[:, 3])

    def step(self, action):
        s = self.state
        s["offset"].add_(.0023*action[:, 0]).clamp_(-.032, .032)
        s["omega"].lerp_(2.25*action[:, 1], .38)
        # The squeeze bag is compliant. Yield pressure is 20% of full scale.
        s["pressure"].lerp_(action[:, 2].relu(), .36)
        s["rate"].copy_((s["pressure"]-.2).relu()*.44/s["viscosity"])
        mid = s["phase"] + s["omega"]/60
        s["phase"].add_(s["omega"]/30)
        kernel = torch.exp(((self.theta+mid[:, None]).cos()-1)/.069**2)
        keep = torch.exp(-.5 * (s["offset"]/.006).square())
        amount = s["rate"] * keep
        s["ring"].add_(kernel * (amount/kernel.sum(1))[:, None])
        s["total"].add_(s["rate"])
        s["waste"].add_(s["rate"]-amount)

    def observe(self):
        s = self.state
        return _cat(s["offset"]/.032, s["omega"]/2.25, s["pressure"], s["rate"]/.4,
                    s["phase"].sin(), s["phase"].cos(), s["radius"]/.087, s["viscosity"],
                    s["ring"]/.5, s["total"]/38, s["waste"]/6,
                    ((s["ring"].sum(1) - .48*self.sectors)/1.3).clamp(-1, 1))

    def evaluate(self):
        s = self.state
        amount = s["ring"]/.48
        error = (amount-1).abs()
        ok = (error.amax(1)<.34) & (error.mean(1)<.12) & (s["pressure"]<.2) & (s["omega"].abs()<.09)
        fail = (s["total"] > 40) | (s["waste"] > 6) | (amount.amax(1)>2.3)
        return 1-error.mean(1)-s["waste"]*.04, ok, fail

    def expert(self):
        s = self.state
        start = (s["offset"].abs()<.001)
        go = start & ((s["total"]-s["waste"]) < .48*self.sectors-.35)
        squeeze = .2 + (.48*self.sectors*1.65/(30*tau*.44))*s["viscosity"]
        return _cat((-s["offset"]/.0023).clamp(-1, 1), go.float()*(1.65/2.25), go*squeeze)


def Scene(task, num_envs, device):
    return {"E486": Rolling, "N0644": Rinse, "N0771": Frosting}[task](num_envs, device)


def draw(task, s, g):
    from .kitchen_visual import roll, rinse, frost
    {"E486": roll, "N0644": rinse, "N0771": frost}[task](s, g)
