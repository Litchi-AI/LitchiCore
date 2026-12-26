"""CUDA workbench mechanisms for a key, lamp and appliance repair.

Transverse displacements x,y and feed d are measured from the mating plane.
Positive d points into the fixture. Both end effectors are mass points on
gravity-compensated Cartesian wrists with bounded translational impedance.
Rotational dynamics are about the mating axis. Static fixtures absorb reaction
forces; an ideal guide constrains alignment after capture. No pose playback.
"""

from __future__ import annotations

from math import pi

import torch
import warp as wp

from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.backend.custom.impedance import impedance_force
from litchisim.engine.backend.custom.pin_tumbler import key_cut

wp.set_module_options({"enable_backward": False, "max_unroll": 8})

# All state uses SI. Each control sample spans 12 semi-implicit substeps.
_H = wp.constant(1.0 / 360.0)
_NECK = wp.constant(0.004)
_MOTOR_I = wp.constant(0.000035)
_SCREW_I = wp.constant(0.000012)


@wp.func
def _command(p: wp.vec3, v: wp.vec3, cmd: wp.vec3, drag: float, limit: float):
    # 25 ms look-ahead. With an unchanging command the free wrist tends to
    # cmd (m/s); a stationary obstacle turns the same command into preload.
    return impedance_force(
        p, v, p + 0.025 * cmd,
        wp.vec3(40.0 * drag), wp.vec3(drag), wp.vec3(0.0), limit,
    )


@wp.func
def _brake(w: float, torque: float, inertia: float, friction: float, damping: float):
    # Implicit Coulomb friction. Sticking consumes at most friction * dt.
    momentum = inertia * w + _H * torque
    return wp.sign(momentum) * wp.max(0.0, wp.abs(momentum) - _H * friction) / (
        inertia + _H * damping
    )


@wp.func
def _envelope(q: float, v: float, lo: float, hi: float):
    if q < lo:
        return lo, wp.max(v, 0.0)
    if q > hi:
        return hi, wp.min(v, 0.0)
    return q, v


@wp.func
def _guide(p: wp.vec3, v: wp.vec3, radius: float):
    # Inelastic collision against the radial stop, preserving tangent speed.
    r = wp.vec2(p[0], p[1])
    u = wp.vec2(v[0], v[1])
    if wp.length(r) > radius:
        n = wp.normalize(r)
        r = n * radius
        u -= n * wp.max(wp.dot(n, u), 0.0)
    return wp.vec3(r[0], r[1], p[2]), wp.vec3(u[0], u[1], v[2])


@wp.func
def _free(p: wp.vec3, v: wp.vec3, force: wp.vec3, mass: float):
    u = v + (_H / mass) * force
    q = p + _H * u
    q, u = _guide(q, u, 0.035)
    d, vz = _envelope(q[2], u[2], -0.040, 0.035)
    return wp.vec3(q[0], q[1], d), wp.vec3(u[0], u[1], vz)


@wp.func
def _read(a: wp.array2d(dtype=float), i: int, j: int):
    # Materialize a value before carrying a reference through the substep loop.
    return a[i, j] + 0.0


@wp.func
def _get_tool(a: wp.array2d(dtype=float), i: int):
    p = wp.vec3(a[i, 0], a[i, 1], a[i, 2])
    v = wp.vec3(a[i, 3], a[i, 4], a[i, 5])
    return p, v


@wp.func
def _put_tool(a: wp.array2d(dtype=float), i: int, p: wp.vec3, v: wp.vec3):
    a[i, 0] = p[0]
    a[i, 1] = p[1]
    a[i, 2] = p[2]
    a[i, 3] = v[0]
    a[i, 4] = v[1]
    a[i, 5] = v[2]


@wp.func
def _vel(u: wp.array2d(dtype=float), i: int, j: int, speed: float):
    return wp.vec3(0.102 * u[i, j], 0.102 * u[i, j + 1], speed * u[i, j + 2])


@wp.func
def _radial(p: wp.vec3):
    return wp.length(wp.vec2(p[0], p[1]))


@wp.func
def _axial_stop(p: wp.vec3, v: wp.vec3, stop: float):
    d, vz = _envelope(p[2], v[2], -0.040, stop)
    return wp.vec3(p[0], p[1], d), wp.vec3(v[0], v[1], vz)


@wp.func
def _overstress(magnitude: float, threshold: float, scale: float):
    # A normalized cumulative overload dose rather than calibrated fracture.
    return _H * wp.max(0.0, magnitude - threshold) * scale


@wp.kernel
def _lamp_step(
    u: wp.array2d(dtype=float), params: wp.array2d(dtype=float),
    tip: wp.array2d(dtype=float), joint: wp.array2d(dtype=float),
    lamp: wp.array2d(dtype=float),
):
    i = wp.tid()
    cmd = _vel(u, i, 0, 0.140)
    p, v = _get_tool(tip, i)
    theta, omega, phi = _read(joint, i, 0), _read(joint, i, 1), _read(joint, i, 2)
    wear = _read(joint, i, 5)
    scale, pitch, tolerance, spring = params[i, 0], params[i, 1], params[i, 2], params[i, 3]
    lead = pitch / 6.28318530718
    glow = _read(lamp, i, 2)
    force_z, contact, amps = float(0.0), float(0.0), float(0.0)
    tau = 0.152 * u[i, 3]
    for k in range(12):
        force = _command(p, v, cmd, 56.0, 8.7)
        q, vel = _free(p, v, force, 0.14)
        force_z = 0.0
        # The socket lip excludes laterally misaligned attempts. The lead-in
        # chamfer shrinks to thread clearance over the first four millimetres.
        if p[2] <= 0.0 and q[2] >= 0.0 and _radial(q) > tolerance:
            q, vel = _axial_stop(q, vel, 0.0)
            force_z = wp.max(force[2], 0.0)
        if q[2] > 0.0:
            clearance = tolerance * (1.0 - 0.70 * wp.min(q[2] / _NECK, 1.0))
            q, vel = _guide(q, vel, clearance)
        if q[2] >= _NECK or phi > 0.0:
            force_z = force[2]
            # A passive helical constraint projects axial force to torque.
            # Include reflected axial mass, lead friction and seat spring.
            contact = spring * wp.max(0.0, phi * lead - 0.0100)
            axial = force_z - contact
            dry = scale * (0.009 + 0.0022 * (wp.abs(force_z) + contact))
            omega = _brake(omega, tau + axial * lead, 0.00012 + 0.14 * lead * lead, dry, 0.010)
            phi_next, omega = _envelope(phi + _H * omega, omega, 0.0, 0.0110 / lead)
            theta = theta + phi_next - phi
            phi = phi_next
            q = wp.vec3(q[0], q[1], _NECK + phi * lead)
            vel = wp.vec3(vel[0], vel[1], omega * lead)
            if phi * lead >= 0.01099:
                wear = wear + _overstress(tau, 0.132, 410.0)
        else:
            omega = _brake(omega, tau, 0.00012, 0.002, 0.010)
            theta = theta + _H * omega
        contact = spring * wp.max(0.0, phi * lead - 0.0100)
        # Low-voltage indicator with pressure-dependent terminal conductance
        # and first-order thermal inertia. An open shell cannot light it.
        amps = 0.25 * contact / (contact + 0.10)
        glow = glow + (_H / 0.085) * (16.0 * amps * amps - glow)
        wear = wear + _overstress(wp.abs(force_z), 7.0, 6.0)
        p, v = q, vel
    _put_tool(tip, i, p, v)
    joint[i, 0] = theta
    joint[i, 1] = omega
    joint[i, 2] = phi
    joint[i, 3] = force_z
    joint[i, 4] = tau
    joint[i, 5] = wp.min(1.0, wear)
    lamp[i, 0] = contact
    lamp[i, 1] = amps
    lamp[i, 2] = glow


@wp.func
def _pin_load(depth: float, stop: float, scale: float):
    # A pin rests on the piecewise linear key profile. The slope reflects
    # spring load onto the insertion axis through virtual work F_d = -F_h h'.
    error, resistance = float(0.0), float(0.0)
    shift = (depth - stop) / 0.0036
    for j in range(5):
        x = float(j) + shift
        slot = int(wp.floor(x))
        slope = key_cut(slot + 1) - key_cut(slot)
        lift = key_cut(slot) + (x - float(slot)) * slope
        error = wp.max(error, wp.abs(lift - key_cut(j)))
        resistance += (0.085 + 130.0 * lift) * slope / 0.0036
    return error, scale * resistance


@wp.kernel
def _key_step(
    u: wp.array2d(dtype=float), params: wp.array2d(dtype=float),
    tip: wp.array2d(dtype=float), joint: wp.array2d(dtype=float),
    shackle: wp.array2d(dtype=float),
):
    i = wp.tid()
    cmd = _vel(u, i, 0, 0.126)
    p, v = _get_tool(tip, i)
    theta, omega, wear = _read(joint, i, 0), _read(joint, i, 1), _read(joint, i, 5)
    h, vh = _read(shackle, i, 0), _read(shackle, i, 1)
    scale, stop, clearance, spring = params[i, 0], params[i, 1], params[i, 2], params[i, 3]
    tau = 0.101 * u[i, 3]
    force_z, error, cam = float(0.0), float(0.0), float(0.0)
    for k in range(12):
        force = _command(p, v, cmd, 45.0, 6.4)
        pin_error, resist = _pin_load(p[2], stop, scale)
        q, vel = _free(p, v, force - wp.vec3(0.0, 0.0, resist), 0.105)
        force_z = 0.0
        aligned = _radial(q) <= clearance and wp.abs(theta) <= 0.044
        # Shoulder and slot contact. Once a plug turns the key is retained
        # by its pin chambers until the plug returns to its neutral angle.
        if p[2] <= 0.0 and q[2] >= 0.0 and not aligned:
            q, vel = _axial_stop(q, vel, 0.0)
            force_z = wp.max(force[2], 0.0)
        if p[2] > 0.0 and wp.abs(theta) > 0.045:
            q = wp.vec3(q[0], q[1], p[2])
            vel = wp.vec3(vel[0], vel[1], 0.0)
            force_z = force[2]
        if q[2] > 0.0:
            q, vel = _guide(q, vel, clearance * (1.0 - 0.65 * wp.min(1.0, q[2] / 0.005)))
            if q[2] >= stop:
                force_z = wp.max(0.0, force[2] - resist)
            q, vel = _axial_stop(q, vel, stop)
        error, resist_next = _pin_load(q[2], stop, scale)
        blocked = q[2] > 0.0 and error > 0.000105
        lo, hi = float(-0.65), float(0.65)
        drag, cam_load = float(0.0006), float(0.0)
        if q[2] > 0.0:
            lo = -0.040
            hi = 1.40
            if blocked:
                hi = 0.040
                wear = wear + _overstress(wp.abs(tau), 0.075, 250.0)
            drag = 0.009 * scale
            x = wp.max(theta, 0.0)
            cam_load = (0.80 + 680.0 * 0.0045 * wp.sin(x)) * 0.0045 * wp.cos(x)
        omega = _brake(omega, tau - cam_load, 0.000045, drag, 0.012)
        theta, omega = _envelope(theta + _H * omega, omega, lo, hi)
        cam = 0.0045 * wp.sin(wp.max(theta, 0.0))
        if q[2] <= 0.0:
            cam = 0.0
        # The spring-driven shackle clears the bolt only above its overlap.
        if cam >= 0.0040 or h > 0.0008:
            vh = vh + _H * (spring * (0.019 - h) - 1.1 * vh) / 0.015
            h, vh = _envelope(h + _H * vh, vh, 0.0, 0.015)
        else:
            h, vh = 0.0, 0.0
        wear = wear + _overstress(wp.abs(force_z), 5.0, 8.0)
        p, v = q, vel
    _put_tool(tip, i, p, v)
    joint[i, 0] = theta
    joint[i, 1] = omega
    joint[i, 2] = cam
    joint[i, 3] = force_z
    joint[i, 4] = tau
    joint[i, 5] = wp.min(1.0, wear)
    shackle[i, 0] = h
    shackle[i, 1] = vh
    shackle[i, 2] = error


@wp.kernel
def _repair_step(
    u: wp.array2d(dtype=float), params: wp.array2d(dtype=float),
    tip: wp.array2d(dtype=float), joint: wp.array2d(dtype=float),
    probe: wp.array2d(dtype=float), meter: wp.array2d(dtype=float),
):
    i = wp.tid()
    cmd = _vel(u, i, 3, 0.148)
    test_cmd = _vel(u, i, 0, 0.096)
    p, v = _get_tool(tip, i)
    t, w = _get_tool(probe, i)
    theta, omega, phi = _read(joint, i, 0), _read(joint, i, 1), _read(joint, i, 2)
    wear, omega_s = _read(joint, i, 5), _read(joint, i, 6)
    reading, peak = _read(meter, i, 1), _read(meter, i, 2)
    scale, pitch, tol, voltage = params[i, 0], params[i, 1], params[i, 2], params[i, 3]
    lead = pitch / 6.28318530718
    force_z, probe_n, tau = float(0.0), float(0.0), float(0.0)
    for k in range(12):
        # Ground clip is fixed. The PCB test point is energized through the
        # clamped return lug. Loosening the screw opens that continuity path.
        probe_f = _command(t, w, test_cmd, 37.0, 4.1)
        t, w = _free(t, w, probe_f, 0.085)
        probe_n, signal = 0.0, float(0.0)
        if t[2] >= 0.0:
            probe_n = wp.max(probe_f[2], 0.0)
            t, w = _axial_stop(t, w, 0.0)
            if _radial(t) < 0.0027 and phi * lead < 0.00035:
                signal = voltage * probe_n / (0.060 + probe_n)
        reading = reading + (_H / 0.076) * (signal - reading)
        peak = wp.max(peak, reading)
        wear = wear + _overstress(probe_n, 2.80, 10.0)

        force = _command(p, v, cmd, 77.0, 13.5)
        q, vel = _free(p, v, force, 0.21)
        r = _radial(q)
        force_z, tau = 0.0, 0.0
        free_m = _brake(omega, 0.18 * u[i, 6], _MOTOR_I, 0.002, 0.0036)
        rise = phi * lead
        # The contact domain includes a cylindrical screw head projecting
        # above the TV back. A centred loaded bit transmits clutch torque.
        if _radial(p) >= 0.0048 and r < 0.0048 and p[2] > -rise + 0.0002:
            n = wp.normalize(wp.vec2(p[0], p[1]))
            q = wp.vec3(n[0] * 0.0048, n[1] * 0.0048, q[2])
            vel = wp.vec3(0.0, 0.0, vel[2])
            r = 0.0048
        if r < 0.0048 and q[2] >= -rise:
            force_z = wp.max(0.0, force[2])
            if r <= tol:
                clutch = 0.014 * force_z * (1.0 - 0.65 * (r / tol) ** 2.0)
                # Equal and opposite angular impulse with finite bit slip.
                inertia = _SCREW_I + wp.min(force_z, 1.0) * 0.21 * lead * lead
                stick = (free_m - omega_s) / (_H * (1.0 / _MOTOR_I + 1.0 / inertia))
                tau = wp.clamp(stick, -clutch, clutch)
                wear = wear + _overstress(wp.abs(free_m - omega_s), 20.0, force_z * 0.04)
        omega = free_m - _H * tau / _MOTOR_I
        theta = theta + _H * omega
        dry = scale * (0.0075 + 0.012 * wp.max(0.0, 1.0 - rise / 0.00032))
        omega_s = _brake(omega_s, tau - lead * force_z, _SCREW_I, dry, 0.00047)
        phi, omega_s = _envelope(phi + _H * omega_s, omega_s, 0.0, 0.006 / lead)
        stop = float(0.0024)
        if r < 0.0048:
            stop = -phi * lead
        q, vel = _axial_stop(q, vel, stop)
        wear = wear + _overstress(force_z, 10.6, 5.0)
        p, v = q, vel
    _put_tool(tip, i, p, v)
    _put_tool(probe, i, t, w)
    joint[i, 0] = theta
    joint[i, 1] = omega
    joint[i, 2] = phi
    joint[i, 3] = force_z
    joint[i, 4] = tau
    joint[i, 5] = wp.min(1.0, wear)
    joint[i, 6] = omega_s
    meter[i, 0] = probe_n
    meter[i, 1] = reading
    meter[i, 2] = peak


def _norm(x):
    return torch.linalg.vector_norm(x[:, :2], dim=1)


def _recenter(x):
    return (-x[:, :2] * 144.0).clamp(-1.0, 1.0)


def _align(x):
    return (1.0 - _norm(x) / 0.027).clamp(0.0, 1.0)


def _approach(x):
    return (1.0 + x[:, 2] / 0.034).clamp(0.0, 1.0)


class Scene:
    """Three reduced-coordinate contact systems, independent across worlds.

    Tools are x,y,feed,vx,vy,vfeed. Joint channels are tool roll, roll speed,
    thread rotation (key cam travel for E607), push, torque, overload dose and
    screw spin rate (E617 only). Parameters are friction scale, lead per turn
    or key shoulder depth, clearance and spring rate or test source voltage.
    """

    def __init__(self, task: str, num_envs: int, device: str):
        if task not in ("R002", "E607", "E617") or num_envs < 1:
            raise ValueError("expected R002, E607 or E617 and a positive world count")
        self.task = task
        self.num_envs = num_envs
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("workbench contact stepping requires a CUDA device")
        self._cuda = cuda_device(str(self.device))
        self._kernel = {"E607": _key_step, "E617": _repair_step, "R002": _lamp_step}[task]
        self.action_dim = 7 if task == "E617" else 4
        self.horizon = {"R002": 145, "E607": 86, "E617": 128}[task]
        fields = {"parameters": 4, "tip": 6, "joint": 7 if task == "E617" else 6}
        if task == "E617":
            fields.update(probe=6, meter=3)
        else:
            fields.update({"lamp" if task == "R002" else "shackle": 3})
        self.state = {
            key: torch.zeros((num_envs, count), device=self.device, dtype=torch.float32)
            for key, count in fields.items()
        }
        # Torch owns all allocations and keeps their addresses through resets.
        self._arrays = [wp.from_torch(a, dtype=wp.float32) for a in self.state.values()]
        self._tool_units = torch.tensor(
            [0.03, 0.03, 0.04, 0.13, 0.13, 0.16], device=self.device
        )
        if task == "R002":
            units = ([23.0, 16.0, 23.0, 9.0, 0.16, 1.0], [3.2, 0.25, 1.0])
            par = [1.0, 0.00360, 0.0017, 2600.0]
            spread = [0.15, 0.00010, 0.00027, 280.0]
        elif task == "E607":
            units = ([1.4, 9.0, 0.0045, 7.0, 0.105, 1.0], [0.015, 0.65, 0.002])
            par = [1.0, 0.0220, 0.00085, 52.0]
            spread = [0.15, 0.0005, 0.00012, 7.0]
        else:
            units = ([160.0, 51.0, 48.0, 14.0, 0.19, 1.0, 51.0], [4.5, 3.5, 3.5])
            par = [1.0, 0.00090, 0.00150, 3.1]
            spread = [0.12, 0.00008, 0.00015, 0.23]
        self._joint_units, self._reading_units, self._par, self._spread = (
            torch.tensor(v, device=self.device, dtype=torch.float32)
            for v in [*units, par, spread]
        )
        self._response = self.state[{"R002": "lamp", "E607": "shackle", "E617": "meter"}[task]]

    def reset(self, mask, random):
        """Uniform randomized transverse starts, standoff, friction and geometry."""
        s = self.state
        active = mask[:, None]

        def reset_tool(name, offset):
            x, y, z = random[:, offset:offset + 3].unbind(1)
            zero = torch.zeros_like(x)
            p = torch.stack((
                0.032 * (x - 0.5), 0.032 * (y - 0.5), -0.018 - 0.013 * z,
                zero, zero, zero,
            ), 1)
            s[name].copy_(torch.where(active, p, s[name]))

        reset_tool("tip", 0)
        param = self._par + self._spread * (2 * random[:, 3:7] - 1)
        s["parameters"].copy_(torch.where(active, param, s["parameters"]))
        joint, response = s["joint"], self._response
        joint.masked_fill_(active, 0.0)
        response.masked_fill_(active, 0.0)
        if self.task == "E607":
            joint[:, 0].copy_(torch.where(mask, (random[:, 7] - 0.5) * 0.54, joint[:, 0]))
            response[:, 2].masked_fill_(mask, 0.0019)
        if self.task == "E617":
            reset_tool("probe", 8)

    def step(self, action):
        """One 30 Hz tick. A positive feed advances the tool into the work."""
        if action.shape != (self.num_envs, self.action_dim):
            raise ValueError(f"expected an action of shape {(self.num_envs, self.action_dim)}")
        if action.device != self.state["tip"].device or action.dtype != torch.float32:
            raise ValueError("expected float32 actions on the simulation device")
        cmd = wp.from_torch(action.clamp(-1.0, 1.0).contiguous(), dtype=wp.float32)
        wp.launch(
            self._kernel, dim=self.num_envs, inputs=[cmd, *self._arrays],
            device=self._cuda, stream=wp.stream_from_torch(torch.cuda.current_stream(self.device)),
        )

    def observe(self):
        s = self.state
        fields = [
            s["tip"] / self._tool_units, s["joint"] / self._joint_units,
            (s["parameters"] - self._par) / self._spread, self._response / self._reading_units,
        ]
        if self.task == "E617":
            # Relative travel and measured continuity avoid a poorly conditioned
            # product of motor angle and randomized screw lead in the policy.
            travel = s["joint"][:, 2] * s["parameters"][:, 1] / (2*pi)
            ratio = s["meter"][:, 2]/s["parameters"][:, 3]
            fields.extend((s["probe"] / self._tool_units, torch.stack((
                ((travel-.006)/.0005).clamp(-1, 1),
                ((ratio-.92)/.04).clamp(-1, 1),
                (_norm(s["tip"])/.001).clamp_max(2.),
                (_norm(s["probe"])/.002).clamp_max(2.),
                (s["joint"][:, 3]/4).clamp_max(1.)), 1)))
        return torch.cat(fields, dim=1)

    def evaluate(self):
        """Return a bounded dense potential, physical completion and overload."""
        s = self.state
        tip, joint, params = s["tip"], s["joint"], s["parameters"]
        wear = joint[:, 5]
        aligned = _align(tip)
        approach = _approach(tip)
        if self.task == "E607":
            ready = (1.0 - joint[:, 0].abs() / 0.32).clamp(0, 1)
            seating = (tip[:, 2] / params[:, 1]).clamp(0, 1)
            unlocked = (joint[:, 2] / 0.004).clamp(0, 1)
            opening = s["shackle"][:, 0] / 0.015
            potential = (0.14 * aligned + 0.11 * approach + 0.08 * torch.maximum(ready, seating)
                         + 0.25 * seating + 0.23 * unlocked + 0.19 * opening)
            complete = opening >= 0.97
        elif self.task == "R002":
            advance = (joint[:, 2] * params[:, 1] / (2 * pi * 0.011)).clamp(0, 1)
            light = s["lamp"][:, 2]
            potential = 0.12 * aligned + 0.13 * approach + 0.55 * advance + 0.20 * light
            complete = (advance > 0.994) & (light >= 0.86) & (joint[:, 1].abs() < 0.25)
        else:
            probe = s["probe"]
            peak = s["meter"][:, 2] / params[:, 3]
            travel = (joint[:, 2] * params[:, 1] / (2 * pi * 0.006)).clamp(0, 1)
            approach_probe = 0.10 * (_align(probe) + torch.maximum(_approach(probe), peak))
            potential = (approach_probe + 0.22 * peak + 0.10 * aligned
                         + 0.08 * approach + 0.40 * travel)
            cleared = (tip[:, 2] < -0.016) & (probe[:, 2] < -0.008)
            settled = joint[:, 6].abs() <= 0.10
            complete = (peak >= 0.92) & (travel >= 0.988) & cleared & settled
            potential = 0.95 * potential + 0.05 * (cleared & (travel >= 0.988))
        failure = wear >= 1.0
        return (potential - 0.2 * wear).clamp(0, 1), complete & ~failure, failure

    def expert(self):
        """Geometric feedback from measured positions and mechanism response."""
        s = self.state
        tip, joint, params = s["tip"], s["joint"], s["parameters"]
        xy = _recenter(tip)
        centred = _norm(tip) < 0.00045
        if self.task == "R002":
            feed = torch.where(centred, 0.41, 0.0)
            engaged = (tip[:, 2] >= 0.00399) & (tip[:, 2] < 0.014998)
            twist = torch.where(engaged, 0.772, 0.0)
        elif self.task == "E607":
            inserted = s["shackle"][:, 2] < 0.000099
            align = (-3.2 * joint[:, 0]).clamp(-0.7, 0.7)
            turn = torch.where(joint[:, 0] < 1.31, 0.65, 0.18)
            twist = torch.where(inserted, turn, align)
            advance = centred & ((joint[:, 0].abs() < 0.035) | (tip[:, 2] > 0.0))
            feed = torch.where(advance, 0.55, 0.0)
        else:
            probe = s["probe"]
            verified = s["meter"][:, 2] > 0.925 * params[:, 3]
            test = torch.where(_norm(probe) < 0.0015, 0.48, 0.0)
            withdraw = torch.where(probe[:, 2] > -0.018, -0.50, 0.0)
            test_feed = torch.where(verified, withdraw, test)
            feed = torch.where(verified & centred, 0.54, 0.0)
            rise = joint[:, 2] * params[:, 1] / (2 * pi)
            loosened = rise >= 0.00594
            retract = torch.where(tip[:, 2] > -0.022, -0.68, 0.0)
            feed = torch.where(loosened, retract, feed)
            drive = verified & (joint[:, 3] > 3.2) & centred & ~loosened
            twist = torch.where(drive, 0.76, 0.0)
            return torch.cat((_recenter(probe), test_feed[:, None], xy,
                              feed[:, None], twist[:, None]), dim=1)
        return torch.cat((xy, feed[:, None], twist[:, None]), dim=1)


def draw(task, s, g):
    """Draw one recorded world without modifying the dynamics."""
    from .mechanics_view import draw as render_state

    render_state(task, s, g)
