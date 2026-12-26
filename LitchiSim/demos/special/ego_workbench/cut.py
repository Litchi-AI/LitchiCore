"""Reduced section mechanics for repeated slicing and blade-assisted transfer.

Each CUDA thread advances one world. A fixture supports the stock. Contact
chooses a cut plane independently of the desired width. Its 16
horizontal ligaments carry normal and shear loads until cohesive failure.
A released strip retains its full width and mass and starts at the cut. Citrus
rounds can tip about the leading bottom corner. Thin meat strips translate on
the board and fall over its lip into a lower dish. Detached sections have a
conservative, single-file contact envelope. This is a planar workcell with
a fixed blade attitude. It does not model arbitrary volumetric fracture.
"""
from __future__ import annotations

import torch
import warp as wp

from litchisim.engine.backend.custom.cohesive import cohesive_failure
from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.backend.custom.impedance import impedance_force

DT = 1.0 / 30.0
SUBSTEPS = 24
LAYERS = 16.0
LIP = 0.112
CHUTE_DROP = 0.026
DISH_FLOOR = -0.073
DISH_X = 0.209
DISH_HALF = 0.085
BLADE_MASS = 0.23
# One-sided bevel from a sharp edge to full blade thickness.
BEVEL_H = 0.015
BEVEL_W = 0.0026
VX = 0.30
VY = 0.20
VZ = 0.22
DRAG = 65.0
THIN = 0.0012


@wp.struct
class _Fields:
    tool: wp.array(dtype=wp.vec3)
    velocity: wp.array(dtype=wp.vec3)
    heel: wp.array(dtype=float)
    face: wp.array(dtype=float)
    height: wp.array(dtype=float)
    goal: wp.array(dtype=float)
    toughness: wp.array(dtype=float)
    friction: wp.array(dtype=float)
    slot: wp.array(dtype=float)
    slip: wp.array(dtype=float)
    layers: wp.array(dtype=float)
    count: wp.array(dtype=float)
    normal: wp.array(dtype=float)
    dissipated: wp.array(dtype=float)
    jam: wp.array(dtype=float)
    # [world, detached strip, width / pivot x / vx / bottom z / vz / pitch / pitch rate]
    pieces: wp.array3d(dtype=float)


@wp.func
def _area(height: float, meat: bool):
    # The meat billet has a rectangular section. Citrus has a circular section.
    if meat:
        return 0.056 * height
    return 0.7853981634 * height * height


@wp.func
def _mass(width: float, height: float, meat: bool):
    return width * _area(height, meat) * wp.where(meat, 1050.0, 940.0)


@wp.func
def _inertia(width: float, height: float):
    # Polar moment per unit mass of a section about the leading bottom corner.
    return width * width / 3.0 + 5.0 * height * height / 16.0


@wp.func
def _advance_pieces(
    f: _Fields, e: int, meat: bool, count: int, height: float, face: float,
    tip: wp.vec3, velocity: wp.vec3, dt: float,
):
    """Unilateral contacts, pivoted tipping, board friction and catch basin."""
    blade_vx = velocity[0]
    for j in range(count):
        w = f.pieces[e, j, 0]
        x = f.pieces[e, j, 1]
        vx = f.pieces[e, j, 2]
        z = f.pieces[e, j, 3]
        vz = f.pieces[e, j, 4]
        a = f.pieces[e, j, 5]
        omega = f.pieces[e, j, 6]
        on_board = z >= 0.0 and x - 0.5 * w <= LIP
        if not meat:
            # Gravity torque on a vertical disc tipping onto the board.
            arm = 0.5 * (height * wp.sin(a) - w * wp.cos(a))
            omega += dt * (9.81 * arm / _inertia(w, height) - 2.5 * omega)
            if a <= 0.0:
                omega = wp.max(omega, 0.0)
            if a >= 1.5707963:
                omega = wp.min(omega, 0.0)
            on_board = True
        if meat and not on_board and z > DISH_FLOOR:
            vz -= 9.81 * dt

        # Contact of the left face of the released strip with the finite bevel.
        sa = wp.sin(a)
        ca = wp.cos(a)
        bottom = z + w * sa
        edge = x - w * ca
        mass = _mass(w, height, meat)
        inertia = _inertia(w, height)
        right = x + height * sa
        engaged = bottom + height * ca > tip[2] and tip[0] <= right
        if engaged and tip[0] > 0.5 * (edge + right):
            # Back of the knife scraping against the opposite edge.
            lever = wp.where(meat, 0.0, height * ca)
            rel = vx + lever * omega - blade_vx
            inv_mass = 1.0 / BLADE_MASS + (1.0 + lever * lever / inertia) / mass
            impulse = wp.max(rel + wp.min(0.35, 0.24 * (right - tip[0]) / dt), 0.0) / inv_mass
            vx -= impulse / mass
            omega -= impulse * lever / (inertia * mass)
            blade_vx += impulse / BLADE_MASS
        elif engaged:
            t = wp.clamp((tip[2] + BEVEL_H - bottom) / wp.max(ca, 0.00001), 0.0, height)
            h = bottom + t * ca
            bevel = BEVEL_W * wp.clamp((h - tip[2]) / BEVEL_H, 0.0, 1.0)
            overlap = tip[0] + bevel - (edge + t * sa)
            if overlap > 0.0:
                lever = wp.where(meat, 0.0, h - z)
                rate = vx + lever * omega - blade_vx
                inv_mass = 1.0 / BLADE_MASS + (1.0 + lever * lever / inertia) / mass
                bias = wp.min(wp.where(meat, 0.19, 0.52), 0.36 * overlap / dt)
                impulse = wp.max(bias - rate, 0.0) / inv_mass
                vx += impulse / mass
                omega += impulse * lever / (inertia * mass)
                blade_vx -= impulse / BLADE_MASS
        if edge < face:
            vx = wp.max(vx, (face - edge) * 0.24 / dt)
        f.pieces[e, j, 2] = vx
        f.pieces[e, j, 4] = vz
        f.pieces[e, j, 6] = omega

    # Ordered strip envelopes. Forward sweeps propagate a scraper impulse
    # through a row of already separated pieces. Dissipate the closing speed.
    for sweep in range(3):
        for k in range(1, count):
            j = count - k
            w = f.pieces[e, j, 0]
            a = f.pieces[e, j, 5]
            w_next = f.pieces[e, j - 1, 0]
            a_next = f.pieces[e, j - 1, 5]
            left = f.pieces[e, j - 1, 1] - w_next * wp.cos(a_next)
            right = f.pieces[e, j, 1] + height * wp.sin(a)
            if right > left:
                u = f.pieces[e, j, 2]
                v = f.pieces[e, j - 1, 2]
                lever = wp.where(meat, 0.0, height * wp.cos(a))
                inv_a = 1.0 / _mass(w, height, meat)
                inv_b = 1.0 / _mass(w_next, height, meat)
                inv_i = inv_a / _inertia(w, height)
                rel = u + lever * f.pieces[e, j, 6] - v
                correction = wp.min(0.32, (right - left) * 0.22 / dt)
                impulse = wp.max(rel + correction, 0.0) / (inv_a + inv_b + lever * lever * inv_i)
                f.pieces[e, j, 2] -= impulse * inv_a
                f.pieces[e, j - 1, 2] += impulse * inv_b
                f.pieces[e, j, 6] -= impulse * inv_i * lever

    for j in range(count):
        w = f.pieces[e, j, 0]
        vx = wp.clamp(f.pieces[e, j, 2], -1.2, 1.2)
        z = f.pieces[e, j, 3]
        supported = z >= 0.0 and f.pieces[e, j, 1] - 0.5 * w <= LIP
        if not meat or supported or z <= DISH_FLOOR:
            # Include the impulses of leaning neighbours in the static
            # friction test. Gravity acting on a supported slice cannot
            # make the entire stack slide below the Coulomb limit.
            loss = 9.81 * dt * f.friction[e]
            vx -= wp.clamp(vx, -loss, loss)
        x = f.pieces[e, j, 1] + vx * dt
        if meat:
            vz = f.pieces[e, j, 4]
            z = f.pieces[e, j, 3] + vz * dt
            if z <= DISH_FLOOR:
                z = DISH_FLOOR
                vz = 0.0
            if z < 0.0:
                # Round bowl is represented by its useful chord at the strip ends.
                lo = DISH_X - DISH_HALF + w
                hi = DISH_X + DISH_HALF
                # A short chute at the lip prevents the strip from passing
                # through the rim. Project only the approach velocity.
                slope = (lo - LIP - 0.5 * w) / CHUTE_DROP
                if z < -CHUTE_DROP:
                    slope = 0.0
                limit = lo - (z + CHUTE_DROP) * slope
                if x < limit:
                    x = limit
                    vn = wp.min(vx + vz * slope, 0.0) / (1.0 + slope * slope)
                    vx -= vn
                    vz -= slope * vn
                if x > hi:
                    x = hi
                    vx = wp.min(vx, 0.0)
            f.pieces[e, j, 3] = z
            f.pieces[e, j, 4] = vz
        else:
            omega = f.pieces[e, j, 6]
            a = f.pieces[e, j, 5] + omega * dt
            if a < 0.0 or a > 1.5707963:
                a = wp.clamp(a, 0.0, 1.5707963)
                omega = 0.0
            f.pieces[e, j, 5] = a
            f.pieces[e, j, 6] = omega
        f.pieces[e, j, 1] = x
        f.pieces[e, j, 2] = vx
    return blade_vx


@wp.kernel(enable_backward=False)
def _solve(
    f: _Fields, actions: wp.array(dtype=wp.vec3), meat: bool, substeps: int, dt: float,
):
    e = wp.tid()
    a = actions[e]
    p = f.tool[e]
    v = f.velocity[e]
    face = f.face[e]
    slot = f.slot[e]
    height = f.height[e]
    layers = f.layers[e]
    count = int(f.count[e])
    slip = f.slip[e]
    dissipated = f.dissipated[e]
    peak = float(0.0)
    jam = f.jam[e]
    command = wp.vec3(
        VX * wp.clamp(a[0], -1.0, 1.0),
        VY * wp.clamp(a[1], -1.0, 1.0),
        VZ * wp.clamp(a[2], -1.0, 1.0),
    )
    # The impedance target leads the tip by the 20 ms controller horizon.
    dz = height / LAYERS
    for t in range(substeps):
        force = impedance_force(
            p, v, p + 0.020 * command, wp.vec3(3250.0), wp.vec3(DRAG), wp.vec3(0.0), 26.0,
        )
        # Gravity-compensated carriage. Blade and free sections exchange impulse.
        v += (dt / BLADE_MASS) * force
        x = p[0] + dt * v[0]
        y = p[1] + dt * v[1]
        z = p[2] + dt * v[2]
        # Only the clamped stock can be re-cut. A free section beneath the
        # descending edge supplies a support reaction before lateral scraping.
        if z < p[2] and x >= face:
            for j in range(count):
                w = f.pieces[e, j, 0]
                px = f.pieces[e, j, 1]
                angle = f.pieces[e, j, 5]
                ca = wp.cos(angle)
                sa = wp.sin(angle)
                top = f.pieces[e, j, 3] + height * ca + w * sa
                if p[2] >= top and z < top and px - w * ca <= x and x <= px + height * sa:
                    z = top
                    v[2] = 0.0
        if z <= height and p[2] > height and x < face:
            if layers == 0.0:
                slot = x
            if (wp.abs(x - slot) > 0.00085 or face - slot < THIN
                    or slot < f.heel[e] + 0.004 or count >= f.pieces.shape[1]):
                jam = 1.0
        if z <= height and p[2] <= height and p[0] >= face and x < face:
            # An intact end face stops lateral motion below the top surface.
            x = face
            v[0] = 0.0
        if z <= height and x < face and jam == 0.0:
            # While inside the incision the blade is laterally constrained.
            x = slot
            v[0] = 0.0
            front = height - layers * dz
            if z < front:
                r = (layers + 0.5) / LAYERS
                span = wp.where(meat, 0.056, height * wp.sqrt(4.0 * r * (1.0 - r)))
                # k is scaled by the section area. The fracture threshold is
                # Gc times tributary area, independent of the requested slice width.
                k = 280.0 * span / dz
                d = wp.min(front - z, dz)
                draw = wp.clamp(y, -0.034, 0.034) - p[1]
                slip = wp.clamp(slip + draw, -1.3 * d, 1.3 * d)
                normal = k * d
                shear = 0.43 * k * slip
                v[2] += dt * normal / BLADE_MASS
                v[1] -= dt * shear / BLADE_MASS
                z = p[2] + dt * v[2]
                y = p[1] + dt * v[1]
                peak = wp.max(peak, normal)
                budget = f.toughness[e] * span * dz
                failed, energy = cohesive_failure(k, d*d + 0.43*slip*slip, budget, False, True)
                if failed:
                    dissipated += energy
                    layers += 1.0
                    slip = 0.0
                    if layers >= LAYERS:
                        f.pieces[e, count, 0] = face - x
                        f.pieces[e, count, 1] = face
                        count += 1
                        face = x
                        layers = 0.0
            else:
                slip = 0.0
        if jam != 0.0 and z < height and x < face:
            x = p[0]
            z = p[2]
            v = wp.vec3(0.0)
        if z < 0.0 or z > 0.118:
            z = wp.clamp(z, 0.0, 0.118)
            v[2] = 0.0
        if x < -0.103 or x > 0.190:
            x = wp.clamp(x, -0.103, 0.190)
            v[0] = 0.0
        if y < -0.034 or y > 0.034:
            y = wp.clamp(y, -0.034, 0.034)
            v[1] = 0.0
        p = wp.vec3(x, y, z)
        if count > 0:
            v[0] = _advance_pieces(f, e, meat, count, height, face, p, v, dt)
    f.tool[e] = p
    f.velocity[e] = v
    f.face[e] = face
    f.slot[e] = slot
    f.layers[e] = layers
    f.count[e] = float(count)
    f.slip[e] = slip
    f.normal[e] = peak
    f.dissipated[e] = dissipated
    f.jam[e] = jam


class Scene:
    """Feed, draw and plunge a velocity-controlled knife in a section workcell.

    E482 produces three thick citrus rounds, E651 five thin ones. N0546
    requires three meat strips and a scrape into the receiving bowl.
    Positions are metres above the board, velocities m/s and normal load N.
    """

    action_dim = 3
    horizon = 150

    def __init__(self, task: str, num_envs: int, device: str):
        self.task = task
        self.meat = task == "N0546"
        self.n = int(num_envs)
        self.device = torch.device(device)
        self._device = cuda_device(str(self.device))
        self.capacity, self.thickness = {
            "E482": (3, 0.0085),
            "E651": (5, 0.0042),
            "N0546": (3, 0.0150),
        }[task]
        self.state = {}
        self._fields = _Fields()
        for name in _Fields.vars:
            vector = name in ("tool", "velocity")
            dims = (3,) if vector else ((self.capacity, 7) if name == "pieces" else ())
            buf = torch.zeros((self.n, *dims), device=self.device, dtype=torch.float32)
            self.state[name] = buf
            setattr(self._fields, name, wp.from_torch(buf, dtype=wp.vec3 if vector else wp.float32))
        wp.load_module(module=_solve.module, device=self._device)

    def reset(self, mask, random):
        s = self.state
        spread = 2.0 * random - 1.0
        face = (0.044 if self.meat else 0.018) + 0.005 * spread[:, 0]
        height = (0.016 if self.meat else 0.040) * (1.0 + 0.08 * spread[:, 1])
        goal = self.thickness * (1.0 + 0.09 * spread[:, 2])
        initial = {
            "face": face,
            "height": height,
            "goal": goal,
            "heel": face - (0.106 if self.meat else 0.064),
            "toughness": (80.0 if self.meat else 73.0) * (1.0 + 0.13 * spread[:, 3]),
            "friction": 0.40 + 0.09 * spread[:, 4],
            "tool": torch.stack((
                face - self.thickness + 0.018 * spread[:, 5],
                -0.018 + 0.009 * spread[:, 6],
                height + 0.025 + 0.008 * spread[:, 7],
            ), dim=1),
        }
        for name, buf in s.items():
            selection = mask.view(-1, *([1] * (buf.ndim - 1)))
            buf.copy_(torch.where(selection, initial.get(name, 0.0), buf))

    def step(self, action):
        cmd = action.contiguous()
        wp.launch(
            _solve,
            dim=self.n,
            inputs=[self._fields, wp.from_torch(cmd, dtype=wp.vec3), self.meat, SUBSTEPS, DT / SUBSTEPS],
            device=self._device,
            stream=wp.stream_from_torch(self.device),
        )

    def _target_x(self):
        s = self.state
        return torch.where(s["layers"] > 0.0, s["slot"], s["face"] - s["goal"])

    def observe(self):
        s = self.state
        x, y, z = s["tool"].unbind(1)
        vx, vy, vz = s["velocity"].unbind(1)
        blades = torch.stack((
            x / 0.2, y / 0.034, z / 0.118,
            vx / VX, vy / VY, vz / VZ,
            s["face"] / 0.1, s["height"] / 0.05, s["goal"] / 0.018,
            (self._target_x() - x) / 0.035, (z - s["height"]) / 0.05,
            s["count"] / self.capacity, s["layers"] / LAYERS,
            s["normal"] / 18.0, s["slip"] / 0.004,
            s["toughness"] / 100.0, s["friction"] / 0.6, s["jam"],
        ), dim=1)
        w, px, u, pz, v, angle, omega = s["pieces"].unbind(2)
        segments = torch.stack((
            w / 0.018, px / 0.3, u, pz / -DISH_FLOOR, v / 1.3, angle / 1.5708, omega / 36.0,
        ), dim=2)
        if self.meat:
            # Once scraping starts, the same feed axis spans ~0.15 m. Provide
            # a high-resolution near-field measurement for sub-mm alignment.
            dx = self._target_x() - x
            near = torch.stack((dx/.002, dx.abs()/.001, vx.abs()/.10,
                                (z-s["height"])/.007), 1).clamp(-1., 1.)
            blades = torch.cat((blades, near), 1)
        return torch.cat((blades, segments.flatten(1)), dim=1).clamp(-4.0, 4.0)

    def evaluate(self):
        s = self.state
        x, _, z = s["tool"].unbind(1)
        w, px, u, pz, v, angle, omega = s["pieces"].unbind(2)
        goal = s["goal"]
        # Quality is judged after the cut. The fracture solver never reads goal.
        bad_width = (w - goal[:, None]).abs() > 0.21 * goal[:, None]
        failure = ((w > 0.0) & bad_width).any(1) | (s["jam"] > 0.0)
        complete = s["count"] >= self.capacity
        stable = ((u.abs() < 0.025) & (v.abs() < 0.025) & (omega.abs() < 1.0)).all(1)
        clear = z > s["height"] + 0.003
        width_error = (self._target_x() - x) / goal
        approach = torch.exp(-0.5 * width_error.square() - 15.0 * (z - s["height"]).relu())
        progress = s["count"] + s["layers"] / LAYERS
        cut_score = ((progress + 0.15 * approach) / self.capacity).clamp_max(1.0)
        if self.meat:
            inside = (px - w >= DISH_X - DISH_HALF - 0.0001) & (px <= DISH_X + DISH_HALF + 0.0001)
            placed = (inside & (pz <= DISH_FLOOR + 0.0001)).all(1)
            deposited = ((pz / DISH_FLOOR).clamp(0.0, 1.0)).mean(1)
            transfer = ((px - 0.04) / (LIP - 0.04)).clamp(0.0, 1.0).mean(1)
            score = 0.58 * cut_score + 0.19 * transfer + 0.18 * deposited
        else:
            failure = failure | (px + s["height"][:, None] * angle.sin() > 0.168).any(1)
            placed = px[:, -1] - w[:, -1] * angle[:, -1].cos() > s["face"] + 0.0003
            score = 0.95 * cut_score
        success = complete & stable & clear & placed & ~failure
        return score + 0.05 * success.float(), success, failure

    def expert(self):
        """Feedback from the observed face, slot depth and strip positions."""
        s = self.state
        x, y, z = s["tool"].unbind(1)
        vx = s["velocity"][:, 0]
        err = self._target_x() - x
        complete = s["count"] >= self.capacity
        lined_up = (err.abs() < 0.00045) & (vx.abs() < 0.055)
        cutting = ((s["layers"] > 0.0) | lined_up) & ~complete
        dx = (err - 0.003 * vx) / (DT * VX)
        dy = (torch.where(cutting, 0.026, -0.026) - y) / (DT * VY)
        lift = (s["height"] + 0.010 - z) / (DT * VZ)
        dz = torch.where(cutting, -1.0, lift)
        dx = torch.where(complete, 0.0, dx)
        if self.meat:
            # Continue a lateral, broadside scraping stroke until the last
            # strip is unsupported. The pieces fall and settle under gravity.
            pushing = complete & (s["pieces"][:, -1, 3] >= 0.0)
            dx = torch.where(pushing, 1.0, dx)
            dz = torch.where(pushing, (0.001 - z) / (DT * VZ), dz)
            dy = torch.where(complete, -y / (DT * VY), dy)
        return torch.stack((dx, dy, dz), dim=1).clamp(-1.0, 1.0)


def draw(task, s, g):
    from .cut_visual import draw as draw_kitchen

    draw_kitchen(task, s, g)
