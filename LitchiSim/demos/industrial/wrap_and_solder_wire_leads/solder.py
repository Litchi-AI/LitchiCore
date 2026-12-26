"""Soldering a wrapped joint: the joint's heat, the solder wire melting at its tip, the molten solder's capillary
shape and its solidification. SI units; temperatures in C.

- Joint heat (``JointHeat``): one lumped node for the post, the wrapped lead end and the molten solder on them
  (Biot number of a 1 mm brass post ~1e-3, conduction time across it ~5 ms). It is heated through the iron's
  contact conductance, loses heat by conduction into the lead and the post's standoff and by convection, gives heat
  to the solder wire touching it, and its enthalpy includes the solder's latent heat (melting and freezing plateau).
- Solder wire (``SolderWire``): the shared ``custom.phase_change.EnthalpySolid`` on a material-frame grid of the
  wire's end, on a temperature scale shifted by the SAC305 solidus (the law is linear in T, so the shift is exact).
  Cells touching the hot joint or the pool exchange heat with the joint node; fully melted cells leave the solid and
  their mass and latent enthalpy join the pool. The left hand feeds the wire as it melts.
- Molten solder (``Pool``): capillary number and Bond number are small (capillary time ~0.5 ms, Bo ~0.1), so the
  liquid takes its quasi-static equilibrium: a volume-conserving phase field relaxed by gradient flow on
  E = sigma * int(eps/2 |grad phi|^2 + 18 phi^2 (1-phi)^2 / eps) - sigma * sum_wall cos(theta) g(phi) dA
      + rho g int z phi,
  with g = 3 phi^2 - 2 phi^3, on a voxel grid round the joint (torch, GPU). Wetted metal (tinned post, bare lead,
  tinned iron tip, the solder wire) has the contact angle of fluxed SAC305; plastics are not wetted. Below the
  solidus the shape freezes.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from litchisim.engine.backend.custom.phase_change import EnthalpySolid, PhaseMaterial


@dataclass(frozen=True)
class SolderSpec:
    solidus: float = 217.0          # C, SAC305
    density: float = 7400.0         # kg/m^3
    conductivity: float = 58.0      # W/m K
    heat_solid: float = 220.0       # J/kg K
    heat_liquid: float = 240.0
    latent: float = 64000.0         # J/kg
    surface_tension: float = 0.50   # N/m, molten SAC305 under flux
    contact_deg: float = 25.0       # on fluxed tinned copper and brass
    plastic_deg: float = 140.0      # on PBT and PVC

    def phase_material(self) -> PhaseMaterial:
        return PhaseMaterial(density=self.density, conductivity=self.conductivity,
                             solid_heat_capacity=self.heat_solid, liquid_heat_capacity=self.heat_liquid,
                             latent_heat=self.latent)


class JointHeat:
    """Lumped enthalpy of the joint metal plus its solder (J), temperature from enthalpy."""

    def __init__(self, capacity: float, loss: float, ambient: float, spec: SolderSpec):
        self.capacity = capacity          # J/K, post + lead end
        self.loss = loss                  # W/K, conduction into the lead and the standoff, convection
        self.ambient = ambient
        self.spec = spec
        self.solder_mass = 0.0
        self.solder_h = 0.0               # J/kg on the shifted scale (0 = solid at the solidus, latent = liquid)
        self.temperature = ambient

    @property
    def liquid_fraction(self) -> float:
        return float(np.clip(self.solder_h / self.spec.latent, 0.0, 1.0))

    def _solve(self, energy: float) -> float:
        """Temperature of the node with total enthalpy ``energy`` (relative to everything at the solidus)."""
        s, m, c = self.spec, self.solder_mass, self.capacity
        cold = c + m * s.heat_solid
        if energy <= 0:
            return s.solidus + energy / cold
        if energy <= m * s.latent:
            return s.solidus
        return s.solidus + (energy - m * s.latent) / (c + m * s.heat_liquid)

    def energy(self) -> float:
        s = self.spec
        t = self.temperature - s.solidus
        return self.capacity * t + self.solder_mass * self.solder_h

    def _set(self, energy):
        s = self.spec
        self.temperature = self._solve(energy)
        t = self.temperature - s.solidus
        rest = energy - self.capacity * t
        self.solder_h = rest / self.solder_mass if self.solder_mass > 0 else 0.0

    def add_solder(self, mass: float, specific_enthalpy: float):
        """Molten solder joins the joint with its enthalpy (J/kg, shifted scale)."""
        e = self.energy() + mass * specific_enthalpy
        self.solder_mass += mass
        self._set(e)

    def step(self, dt: float, iron_conductance: float, iron_temperature: float, drawn: float):
        """Implicit exchange with the iron and the surroundings; ``drawn`` J went into the solder wire."""
        e = self.energy() - drawn
        # backward Euler on the sensible part (the plateau is handled by the enthalpy inversion)
        g = iron_conductance + self.loss
        t_target = (iron_conductance * iron_temperature + self.loss * self.ambient) / max(g, 1e-12)
        t_new = self._solve(e)
        c_eff = self.capacity + self.solder_mass * (self.spec.heat_liquid if t_new > self.spec.solidus
                                                    else self.spec.heat_solid)
        q = (t_target - t_new) * (1.0 - np.exp(-g * dt / c_eff)) * c_eff
        self._set(e + q)
        return q


class SolderWire:
    """The end of a solder wire (radius r, length L) on a material-frame grid: x along the wire from the end."""

    def __init__(self, radius: float, length: float, spacing: float, spec: SolderSpec, temperature: float):
        self.spec, self.dx, self.radius = spec, spacing, radius
        n = int(np.ceil(2 * radius / spacing))
        nx = int(np.ceil(length / spacing))
        c = (np.arange(n) + 0.5) * spacing - n * spacing / 2
        yy, zz = np.meshgrid(c, c, indexing="ij")
        disk = yy ** 2 + zz ** 2 <= radius ** 2
        occupied = np.broadcast_to(disk, (nx, n, n))
        self.solid = EnthalpySolid(occupied, spacing, temperature - spec.solidus, spec.phase_material())
        self.local = np.stack(np.meshgrid((np.arange(nx) + 0.5) * spacing, c, c, indexing="ij"), -1)

    def remaining(self) -> np.ndarray:
        return self.solid.fraction > 1e-10

    def end_position(self) -> float:
        """Distance from the grid start to the first cell that is still solid (m)."""
        rem = self.remaining().any(axis=(1, 2))
        return float(np.argmax(rem) * self.dx) if rem.any() else float(len(rem) * self.dx)


# ---------------------------------------------------------------------------------------------- molten solder pool
def shift(t, s, ax, fill):
    """t moved by one cell along axis ax (s = +1: out[i] = t[i-1]); the vacated layer takes ``fill``."""
    out = torch.roll(t, s, ax)
    edge = [slice(None)] * 3
    edge[ax] = 0 if s == 1 else -1
    out[tuple(edge)] = fill
    return out


class Pool:
    """Volume-conserving capillary phase field on a box grid (torch)."""

    def __init__(self, lo, hi, spacing: float, spec: SolderSpec, device: str = "cuda"):
        self.spec, self.dx = spec, float(spacing)
        self.lo = np.asarray(lo, float)
        self.n = tuple(int(np.ceil((h - l) / spacing)) for l, h in zip(lo, hi))
        self.dev = torch.device(device)
        axes = [torch.tensor(self.lo[i] + (np.arange(self.n[i]) + 0.5) * spacing, device=self.dev,
                             dtype=torch.float32) for i in range(3)]
        self.x, self.y, self.z = torch.meshgrid(*axes, indexing="ij")
        self.phi = torch.zeros(self.n, device=self.dev)
        self.solid = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
        self.cos = torch.zeros(self.n, device=self.dev)   # cos(contact angle) of the solid in each solid cell
        self.eta = 0.02                   # explicit step: diffusion + double well + wall stiffness < 2
        self.frozen = False
        self.target = 0.0                 # m^3 of liquid solder in the pool
        self.d_static = torch.full(self.n, 1.0, device=self.dev)

    # -------------------------------------------------------------- geometry
    def clear_solids(self):
        self.solid.zero_()
        self.cos.zero_()

    def _mark(self, inside, cos_theta):
        self.solid |= inside
        self.cos = torch.where(inside, torch.full_like(self.cos, cos_theta), self.cos)

    def add_cylinder_z(self, x, y, r, z0, z1, wet=True):
        inside = ((self.x - x) ** 2 + (self.y - y) ** 2 <= r * r) & (self.z >= z0) & (self.z <= z1)
        self._mark(inside, self._cos(wet))

    def add_below(self, z, wet=False):
        self._mark(self.z <= z, self._cos(wet))

    def add_capsules(self, a, b, radius, wet):
        """Capsules from rows of a to b (n, 3) with radii (n,)."""
        a = torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.dev)
        b = torch.as_tensor(np.asarray(b), dtype=torch.float32, device=self.dev)
        radius = np.broadcast_to(np.asarray(radius, float), (len(a),))
        wet = np.broadcast_to(np.asarray(wet, bool), (len(a),))
        p = torch.stack([self.x, self.y, self.z], -1)
        for i in range(len(a)):
            hi = torch.maximum(a[i], b[i]) + float(radius[i])
            if (hi < torch.tensor(self.lo, device=self.dev)).any():
                continue
            ab = b[i] - a[i]
            t = ((p - a[i]) @ ab / torch.clamp(ab @ ab, min=1e-18)).clamp(0, 1)
            d = torch.linalg.norm(p - (a[i] + t[..., None] * ab), dim=-1)
            self._mark(d <= float(radius[i]), self._cos(bool(wet[i])))

    def _cone(self, apex, axis, half_angle_deg, tip_radius):
        apex = torch.tensor(np.asarray(apex), dtype=torch.float32, device=self.dev)
        axis = torch.tensor(np.asarray(axis) / np.linalg.norm(axis), dtype=torch.float32, device=self.dev)
        p = torch.stack([self.x, self.y, self.z], -1) - apex
        s = p @ axis
        r = torch.linalg.norm(p - s[..., None] * axis, dim=-1)
        a = np.radians(half_angle_deg)
        # signed distance to the cone side (s >= 0) or the rounded tip (s < 0)
        d = torch.where(s >= 0, (r - tip_radius - np.tan(a) * s) * np.cos(a), torch.linalg.norm(p, dim=-1) - tip_radius)
        return s, d

    def add_cone(self, apex, axis, half_angle_deg, length, tip_radius, tinned):
        """Iron tip: a cone from a rounded tip of tip_radius at ``apex`` widening along ``axis``. Solder wets the tinned
        working end (``tinned`` m along the axis); the chrome-plated shank above it does not wet."""
        s, d = self._cone(apex, axis, half_angle_deg, tip_radius)
        inside = (d <= 0) & (s <= length)
        self._mark(inside & (s <= tinned), self._cos(True))
        self._mark(inside & (s > tinned), self._cos(False))

    def capsule_distance(self, a, b, radius):
        a = torch.tensor(np.asarray(a, float), dtype=torch.float32, device=self.dev)
        b = torch.tensor(np.asarray(b, float), dtype=torch.float32, device=self.dev)
        p = torch.stack([self.x, self.y, self.z], -1)
        ab = b - a
        t = ((p - a) @ ab / torch.clamp(ab @ ab, min=1e-18)).clamp(0, 1)
        return torch.linalg.norm(p - (a + t[..., None] * ab), dim=-1) - radius

    def cone_distance(self, apex, axis, half_angle_deg, tip_radius):
        return self._cone(apex, axis, half_angle_deg, tip_radius)[1]

    def set_static(self, mask):
        """Distance from every cell to the metal that stays put (post, lead), for carry()."""
        from scipy.ndimage import distance_transform_edt
        m = mask.cpu().numpy()
        self.d_static = torch.tensor(distance_transform_edt(~m) * self.dx, dtype=torch.float32, device=self.dev)

    def carry(self, moves, film: float = 1.0e-4):
        """Move the liquid with moving tools. ``moves``: (distance field of the tool at its new pose, 4x4 rigid motion
        of the tool over the step). Liquid on a tool moves with it, liquid on the static metal stays, and in between
        each tool's displacement is weighted by inverse distance (the viscous flow between sliding and fixed walls).
        The drag is confined to a film of thickness ``film`` on the tool: the rest of the pool is held by the
        capillary pressure (relax() decides where it goes). Liquid carried out of the box has left on the tool and no
        longer counts towards the pool."""
        if self.frozen or self.target <= 0 or not moves:
            return
        floor = 0.5 * self.dx
        inv = [1.0 / torch.clamp(d, min=floor) for d, _ in moves]
        total = 1.0 / torch.clamp(self.d_static, min=floor) + sum(inv)
        p = torch.stack([self.x, self.y, self.z], -1)
        back = torch.zeros_like(p)
        fwd = torch.zeros_like(p)
        for (d, T), iw in zip(moves, inv):
            w = (iw / total * torch.exp(-torch.clamp(d, min=0.0) / film))[..., None]
            for M, acc in ((np.linalg.inv(T), back), (np.asarray(T, float), fwd)):
                R = torch.tensor(M[:3, :3], dtype=torch.float32, device=self.dev)
                t = torch.tensor(M[:3, 3], dtype=torch.float32, device=self.dev)
                acc += w * (p @ R.T + t - p)
        lo = torch.tensor(self.lo, dtype=torch.float32, device=self.dev)
        n = torch.tensor(self.n, dtype=torch.float32, device=self.dev)
        dest = (p + fwd - lo) / self.dx
        gone = ((dest < 0) | (dest > n)).any(-1)
        self.target = max(self.target - float(self.phi[gone].sum()) * self.dx ** 3, 0.0)
        # grid_sample: input (1, 1, X, Y, Z), sample coordinates ordered (z, y, x) in [-1, 1] at cell centres
        idx = (p + back - lo) / self.dx - 0.5
        grid = (2 * idx / (n - 1) - 1).flip(-1)[None]
        self.phi = torch.nn.functional.grid_sample(self.phi[None, None], grid, mode="bilinear", padding_mode="zeros",
                                                   align_corners=True)[0, 0]

    def _cos(self, wet):
        return float(np.cos(np.radians(self.spec.contact_deg if wet else self.spec.plastic_deg)))

    # -------------------------------------------------------------- liquid
    @property
    def volume(self) -> float:
        return float(self.phi.sum()) * self.dx ** 3

    def deposit(self, point, volume):
        """Melt arriving at ``point``: fill the fluid cells nearest to it."""
        if volume <= 0:
            return
        self.target += volume
        d2 = (self.x - point[0]) ** 2 + (self.y - point[1]) ** 2 + (self.z - point[2]) ** 2
        d2 = torch.where(self.solid, torch.full_like(d2, 1e9), d2)
        cells = volume / self.dx ** 3
        order = torch.argsort(d2.flatten())
        room = (1.0 - self.phi).flatten()[order]
        take = torch.clamp(cells - (torch.cumsum(room, 0) - room), min=0.0)
        add = torch.minimum(room, take)
        flat = self.phi.flatten()
        flat[order] += add
        self.phi = flat.view(self.n)

    def hold(self, tool_distances, reach: float = 1.0e-3):
        """Molten solder hangs on metal: liquid farther than ``reach`` from the joint and from every tool is not
        held. In the real joint the capillary pull takes such liquid back within milliseconds, far inside a frame;
        its volume stays in the pool target, so relax() puts it back on the liquid held by the metal."""
        if self.frozen or self.target <= 0:
            return
        held = self.d_static <= reach
        for d in tool_distances:
            held |= d <= reach
        self.phi = torch.where(held, self.phi, torch.zeros_like(self.phi))

    def _flow(self, phi, solid, cos, z, dx, iters, target):
        """Explicit Allen-Cahn gradient flow of the capillary energy at fixed volume (``target`` cells)."""
        fluid = (~solid).float()
        phi = phi * fluid
        eps = 1.5 * dx
        dirs = [(s, ax) for ax in range(3) for s in (1, -1)]
        # outside the box is open air: fluid, no liquid, no wall
        nb = [shift(fluid, s, ax, 1.0) for s, ax in dirs]
        nb_fluid = sum(nb)
        wall = sum(shift(cos * solid.float(), s, ax, 0.0) for s, ax in dirs)
        gravity = self.spec.density * 9.81 * eps / self.spec.surface_tension * (z - float(self.lo[2]))
        for _ in range(iters):
            lap = -nb_fluid * phi
            for (s, ax), f in zip(dirs, nb):
                lap += shift(phi, s, ax, 0.0) * f
            lap /= dx * dx
            g = phi * (1 - phi)
            mu = -eps * eps * lap + 36 * g * (1 - 2 * phi) - (eps / dx) * wall * 6 * g + gravity
            phi = torch.clamp(phi - self.eta * mu, 0.0, 1.0) * fluid
            w = phi * (1 - phi) + 1e-6 * fluid * (phi > 0).float()
            phi = torch.clamp(phi + (target - phi.sum()) * w / torch.clamp(w.sum(), min=1e-12), 0.0, 1.0)
        return phi

    def relax(self, coarse_iters: int, fine_iters: int, k: int = 4):
        """Settle the pool: the flow on a k-times coarser grid moves the liquid across the joint within one frame
        (molten solder settles in milliseconds), its change is added to the fine field, and the fine flow restores
        the menisci. Frozen pools do not move."""
        if self.frozen or self.target <= 0:
            return
        F = torch.nn.functional
        pad = [(-n) % k for n in self.n]

        def down(t):    # mean over the real (unpadded) fine cells of each coarse cell
            total = F.avg_pool3d(F.pad(t[None, None], (0, pad[2], 0, pad[1], 0, pad[0])), k)[0, 0]
            return total / real

        if coarse_iters:
            real = F.avg_pool3d(F.pad(torch.ones_like(self.z)[None, None], (0, pad[2], 0, pad[1], 0, pad[0])), k)[0, 0]
            solid_frac = down(self.solid.float())
            solid_c = solid_frac > 0.5
            cos_c = down(self.cos * self.solid.float()) / torch.clamp(solid_frac, min=1e-6)
            phi0 = torch.where(solid_c, torch.zeros_like(solid_frac),
                               (down(self.phi) / torch.clamp(1 - solid_frac, min=1e-6)).clamp(0, 1))
            z_c = down(self.z)
            phi1 = self._flow(phi0, solid_c, cos_c, z_c, k * self.dx, coarse_iters, self.target / (k * self.dx) ** 3)
            change = F.interpolate((phi1 - phi0)[None, None], scale_factor=k, mode="trilinear",
                                   align_corners=False)[0, 0][:self.n[0], :self.n[1], :self.n[2]]
            self.phi = (self.phi + change).clamp(0, 1)
        self.phi = self._flow(self.phi, self.solid, self.cos, self.z, self.dx, fine_iters, self.target / self.dx ** 3)

    def surface(self):
        """Triangle mesh of the liquid surface (phi = 1/2), world coordinates; phi is extended into the solid so the
        surface meets the metal without a gap."""
        from skimage.measure import marching_cubes
        ext = self.phi.clone()
        for _ in range(2):          # carry liquid values two cells into the solids it touches
            grown = torch.nn.functional.max_pool3d(ext[None, None], 3, stride=1, padding=1)[0, 0]
            ext = torch.where(self.solid, grown, ext)
        vol = ext.cpu().numpy()
        if vol.max() < 0.5:
            return np.zeros((0, 3)), np.zeros((0, 3), int)
        pad = np.pad(vol, 1)
        verts, faces, _, _ = marching_cubes(pad, 0.5, spacing=(self.dx,) * 3)
        return verts + self.lo - self.dx * 0.5, faces


# ---------------------------------------------------------------------------------------------- one joint
def _capsule_sdf(p, a, b, r):
    ab = b - a
    t = np.clip(np.einsum("nij,ij->ni", p[:, None, :] - a[None], ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-18),
                0, 1)
    return (np.linalg.norm(p[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=-1) - r[None]).min(1)


class JointSolder:
    """Soldering one wrapped joint, frame by frame, from the poses of the iron (4x4: apex, z to the handle) and the
    solder stick (pinch point and its z towards the free end, as the left hand holds it).

    The joint metal is the post with its head and the lead as left by the wrap (capsules along its centreline;
    the stripped part wetted, the jacket not); the terminal block below is plastic. The iron is a cone with the
    config's half angle and tip radius whose tinned end is wetted. The stick's last 6 mm (from its end at
    ``free0`` from the pinch) are resolved by the enthalpy grid; its end may only melt (the left hand advances it as
    it shortens)."""

    STICK_GRID = 0.006      # m of the stick's end on the enthalpy grid

    def __init__(self, cfg: dict, post, centreline, bare, free0: float, spec: SolderSpec = SolderSpec(),
                 device: str = "cuda"):
        sc, term, iron, sw = cfg["solder"], cfg["terminal"], cfg["iron"], cfg["solder_wire"]
        self.spec = spec
        self.post = np.asarray(post, float)
        hw, depth = map(float, sc["box"])
        self.post_r, self.head_r = float(term["post_radius"]), float(term["head_radius"])
        self.top = float(term["post_top"])
        self.head_h = float(term["head_height"])
        self.block_top = float(term["block"][1][2])
        lo = self.post - [hw, hw, depth]
        lo[2] = max(lo[2], self.block_top - 3 * float(sc["grid"]))
        hi = np.r_[self.post[:2] + hw, self.top + 0.0003]
        self.pool = Pool(lo, hi, float(sc["grid"]), spec, device)
        line = np.asarray(centreline, float)
        self.seg_a, self.seg_b = line[:-1], line[1:]
        core = float(cfg["wire_material"]["bundle_diameter"]) / 2
        jacket = float(cfg["wire_material"]["jacket"]["outer_diameter"]) / 2
        self.bare = np.asarray(bare, bool)
        self.seg_r = np.where(self.bare, core, jacket)
        keep = np.all((np.minimum(self.seg_a, self.seg_b) < hi + 0.001)
                      & (np.maximum(self.seg_a, self.seg_b) > lo - 0.001), 1)
        self.seg_a, self.seg_b, self.seg_r, self.bare = (x[keep] for x in
                                                         (self.seg_a, self.seg_b, self.seg_r, self.bare))
        self.tip_r, self.half = float(iron["tip_radius"]), float(iron["tip_half_angle_deg"])
        self.tinned, self.iron_t = float(iron["tinned"]), float(iron["temperature"])
        self.stick_r = float(sw["radius"])
        self.free0 = float(free0)                       # the stick's free length when this joint starts
        self.heat = JointHeat(float(sc["joint_capacity"]), float(sc["joint_loss"]), 25.0, spec)
        self.g_tip, self.g_dry = float(sc["tip_conductance"]), float(sc["dry_conductance"])
        self.h_dry, self.h_wet, self.h_bridge = float(sc["h_dry"]), float(sc["h_wet"]), float(sc["h_bridge"])
        self.wire = SolderWire(self.stick_r, self.STICK_GRID, 1.0e-4, spec, 25.0)
        self.film, self.reach = float(sc["film"]), float(sc["hold_reach"])
        self.iters = (int(sc["coarse_iters"]), int(sc["fine_iters"]))
        self.dt = 4.0e-5                    # explicit limit of the stick's enthalpy grid (dx^2 / 6 alpha = 4.6e-5)
        self.melted_mass = 0.0
        self.iron_pose = self.stick_frame = None
        self._static()

    # -------------------------------------------------------------- geometry
    def _static(self):
        p = self.pool
        p.clear_solids()
        x, y = self.post[:2]
        p.add_cylinder_z(x, y, self.post_r, self.block_top - 1.0, self.top, wet=True)
        p.add_cylinder_z(x, y, self.head_r, self.top - self.head_h, self.top, wet=True)
        p.add_capsules(self.seg_a[self.bare], self.seg_b[self.bare], self.seg_r[self.bare], True)
        p.set_static(p.solid.clone())

    def _solids(self):
        p = self.pool
        p.clear_solids()
        p.add_below(self.block_top, wet=False)
        x, y = self.post[:2]
        p.add_cylinder_z(x, y, self.post_r, self.block_top - 1.0, self.top, wet=True)
        p.add_cylinder_z(x, y, self.head_r, self.top - self.head_h, self.top, wet=True)
        p.add_capsules(self.seg_a, self.seg_b, self.seg_r, self.bare)
        if self.iron_pose is not None:
            p.add_cone(self.iron_pose[:3, 3], self.iron_pose[:3, 2], self.half, 0.008, self.tip_r, self.tinned)
        a, b = self._stick_segment()
        if a is not None:
            p.add_capsules([a], [b], [self.stick_r], [True])

    def _stick_origin(self, frame=None):
        """World position of the stick grid's start (its end when this joint began) and the grid's x axis (up the
        stick)."""
        pinch, z = self.stick_frame if frame is None else frame
        return pinch + self.free0 * z, -z

    def _stick_segment(self):
        if self.stick_frame is None or not self.wire.remaining().any():
            return None, None
        o, e1 = self._stick_origin()
        return o + e1 * self.wire.end_position(), o + e1 * self.STICK_GRID

    @property
    def consumed(self) -> float:
        """Length of stick fed in so far, m: the melted volume over the wire's cross-section (the hand feeds by
        feel, pushing a partly melted end on into the tip)."""
        return self.melted_mass / (self.spec.density * np.pi * self.stick_r ** 2)

    def _tool_distances(self):
        out = []
        if self.iron_pose is not None:
            out.append(self.pool.cone_distance(self.iron_pose[:3, 3], self.iron_pose[:3, 2], self.half, self.tip_r))
        a, b = self._stick_segment()
        if a is not None:
            out.append(self.pool.capsule_distance(a, b, self.stick_r))
        return out

    # -------------------------------------------------------------- one frame
    def frame(self, t0: float, t1: float, iron_pose, stick_frame):
        """Advance from t0 to t1 with the iron at ``iron_pose`` (None: away) and the stick at ``stick_frame``
        ((pinch, z) or None: away). Returns a dict of the frame's state."""
        p, spec = self.pool, self.spec
        if iron_pose is not None:   # the iron frame's origin is the tip's apex; the grid's cone is placed by the
            iron_pose = np.array(iron_pose, float)   # centre of the tip's rounding, tip_r up the axis
            iron_pose[:3, 3] += self.tip_r * iron_pose[:3, 2]
        moves = []
        if iron_pose is not None and self.iron_pose is not None:
            T = np.asarray(iron_pose) @ np.linalg.inv(self.iron_pose)
            moves.append((p.cone_distance(iron_pose[:3, 3], iron_pose[:3, 2], self.half, self.tip_r), T))
        if stick_frame is not None and self.stick_frame is not None and self.wire.remaining().any():
            T = np.eye(4)
            T[:3, 3] = self._stick_origin(stick_frame)[0] - self._stick_origin()[0]
            o, e1 = self._stick_origin(stick_frame)
            moves.append((p.capsule_distance(o + e1 * self.wire.end_position(), o + e1 * self.STICK_GRID,
                                             self.stick_r), T))
        self.iron_pose = None if iron_pose is None else np.asarray(iron_pose, float)
        self.stick_frame = None if stick_frame is None else (np.asarray(stick_frame[0], float),
                                                             np.asarray(stick_frame[1], float))
        p.carry(moves, self.film)
        p.hold(self._tool_distances(), self.reach)
        self._solids()
        liquid = p.phi > 0.5
        # iron: dry contact where its tinned end meets the joint metal, plus the wetted area of the solder bridge
        g_iron = 0.0
        if self.iron_pose is not None:
            s, dist = p._cone(self.iron_pose[:3, 3], self.iron_pose[:3, 2], self.half, self.tip_r)
            tinned = (dist <= 0) & (s <= self.tinned)
            touching = bool((p.d_static[tinned] <= 1.5 * p.dx).any()) if tinned.any() else False
            faces = sum(float((tinned & shift(liquid, sg, ax, False)).sum()) for ax in range(3) for sg in (1, -1))
            g_contact = (self.g_dry if touching else 0.0) + self.h_bridge * faces * p.dx ** 2
            g_iron = 1.0 / (1.0 / g_contact + 1.0 / self.g_tip) if g_contact > 0 else 0.0
        g_joint, g_hot = self._stick_contacts(liquid)
        # heat and melting; melt that leaves the stick in this frame joins the pool where it was
        melted, where = 0.0, []
        t = t0
        while t < t1 - 1e-12:
            before = self.wire.remaining()
            drawn = self.wire.solid.step(self.dt, [(g_joint, self.heat.temperature - spec.solidus),
                                                  (g_hot, self.iron_t - spec.solidus)])
            new = before & ~self.wire.remaining()
            if new.any():
                m = float(new.sum() * self.wire.solid.cell_mass)
                self.heat.add_solder(m, spec.latent)
                melted += m
                where.append(np.argwhere(new))
            self.heat.step(self.dt, g_iron, self.iron_t, float(drawn[0]))
            t += self.dt
        if melted > 0:
            o, e1 = self._stick_origin()
            R = self._stick_basis(e1)
            cells = np.vstack(where)
            p.deposit(o + self.wire.local[tuple(cells.T)].mean(0) @ R.T, melted / spec.density)
            self.melted_mass += melted
        p.frozen = self.heat.liquid_fraction <= 0.0
        p.relax(*self.iters)
        return {"T": self.heat.temperature, "liquid": self.heat.liquid_fraction, "g_iron": g_iron,
                "melted_mm3": self.melted_mass / spec.density * 1e9, "pool_mm3": p.volume * 1e9,
                "consumed_mm": 1000 * self.consumed, "frozen": p.frozen}

    @staticmethod
    def _stick_basis(e1):
        e2 = np.cross(e1, [0.0, 0.0, 1.0])
        e2 = e2 / np.linalg.norm(e2) if np.linalg.norm(e2) > 1e-6 else np.array([0.0, 1.0, 0.0])
        return np.stack([e1, e2, np.cross(e1, e2)], 1)

    def _stick_contacts(self, liquid):
        """Contact conductance (W/K) of every exposed face of the stick's grid: to the joint where its outer
        neighbour is joint metal or molten solder, to the iron where it is the iron's tinned end."""
        shape = self.wire.solid.occupied.shape
        g_joint, g_hot = np.zeros(shape), np.zeros(shape)
        if self.stick_frame is None:
            return g_joint, g_hot
        o, e1 = self._stick_origin()
        R = self._stick_basis(e1)
        world = o + self.wire.local.reshape(-1, 3) @ R.T
        phi = liquid.cpu().numpy()
        p = self.pool
        metal_a = np.vstack([self.seg_a[self.bare], [np.r_[self.post[:2], self.block_top]]])
        metal_b = np.vstack([self.seg_b[self.bare], [np.r_[self.post[:2], self.top]]])
        metal_r = np.r_[self.seg_r[self.bare], self.post_r]
        normals = [-R[:, 0], R[:, 0], -R[:, 1], R[:, 1], -R[:, 2], R[:, 2]]
        for area, nrm in zip(self.wire.solid.exposed_faces(), normals):
            idx = np.flatnonzero(area.reshape(-1) > 0)
            if not len(idx):
                continue
            q = world[idx] + nrm * self.wire.dx
            in_metal = _capsule_sdf(q, metal_a, metal_b, metal_r) < 0
            in_iron = np.zeros(len(q), bool)
            if self.iron_pose is not None:
                apex, ax = self.iron_pose[:3, 3], self.iron_pose[:3, 2]
                v = (q - apex) @ ax
                rr = np.linalg.norm(q - apex - v[:, None] * ax, axis=1)
                in_iron = (((v >= 0) & (rr <= self.tip_r + np.tan(np.radians(self.half)) * v)) |
                           (np.linalg.norm(q - apex, axis=1) <= self.tip_r)) & (v <= self.tinned)
            gi = np.floor((q - p.lo) / p.dx).astype(int)
            inside = np.all((gi >= 0) & (gi < np.array(p.n)), 1)
            wet = np.zeros(len(q), bool)
            wet[inside] = phi[tuple(gi[inside].T)]
            ar = area.reshape(-1)[idx]
            g_joint.reshape(-1)[idx] += ar * np.where(wet, self.h_wet, np.where(in_metal, self.h_dry, 0.0))
            g_hot.reshape(-1)[idx] += ar * np.where(in_iron & ~wet, self.h_dry, 0.0)
        return g_joint, g_hot

    def surface(self):
        return self.pool.surface()
