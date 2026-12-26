"""Draw the yolk into the bottle, tilt it and release it into a second bowl."""

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from demos._bimanual.rig import (
    A,
    Run,
    Y,
    Z,
    add,
    move,
    pi,
    quat,
    rx,
    ry,
    rz,
    s,
    setup,
    sides,
)
from litchisim.engine.backend.custom.pneumatic import PneumaticChamber

from .plug import AREA, V, shape

hz = 2000


A_panel = 0.00385
vol0 = 0.000216
high = 51.0
low = 12.65
start = -66.0


def scene():
    r, w = setup(hz)
    # Install both hands with their flanges indexed 180 degrees before the trial.
    for side in sides:
        w.find('.//body[@name="' + side + '_hand_C_MC"]').set("quat", "1 0 0 0")
    for ix in [-1, 1]:
        add(
            w,
            "geom",
            name="dish" + str(ix),
            type="cylinder",
            pos=[ix * 0.066, 0, 0.003],
            size=[0.041, 0.003],
        )
        for j in range(16):
            a = j * pi / 8
            add(
                w,
                "geom",
                name="side" + str(ix) + "_" + str(j),
                type="box",
                pos=[ix * 0.066 + 0.050 * np.cos(a), 0.050 * np.sin(a), 0.020],
                size=[0.0025, 0.010, 0.017],
                quat=quat(rz(a) @ ry(0.5)),
            )
    b = add(w, "body", pos=[start / 1000, 0, (high + 6) * 0.001], name="bottle")
    add(b, "freejoint")
    add(
        b,
        "inertial",
        mass=0.025,
        pos=[0, 0, 0.084],
        diaginertia=[0.000059, 0.000065, 0.000012],
    )
    add(b, "geom", name="neck", type="cylinder", size=[0.013, 0.013], pos=[0, 0, 0.013])
    add(
        b,
        "geom",
        name="core",
        type="box",
        size=[0.033, 0.004, 0.061],
        pos=[0, 0, 0.100],
    )
    for i in [-1, 1]:
        b1 = add(b, "body", name="p" + str(i), pos=[0, 0.012 * i, 0.101])
        add(
            b1,
            "joint",
            type="slide",
            name="side" + str(i),
            axis=[0, -i, 0],
            range=[-0.001, 0.008],
            damping=2.9,
            stiffness=1370,
        )
        add(
            b1,
            "geom",
            name="wall" + str(i),
            type="box",
            size=[0.035, 0.002, 0.043],
            mass=0.005,
        )
    return r


def turn(t):
    return (-98.0) * np.pi / 180 * (s(t, 2.41, 4.87) - s(t, 6.45, 8.97))


def path(t, tilted=True):
    shift = s(t, 4.85, 6.5)
    tilt = turn(t) if tilted else 0.0
    x = start + 132 * shift
    # Lift clear of the rim before rolling the bottle toward horizontal.
    h = (
        high
        - (high - low) * s(t, 0.32, 1.77)
        + 68 * s(t, 2.46, 3.65)
        - 35 * s(t, 7.3, 8.92)
        + 29 * s(t, 9.56, 10.49)
    )
    w = 25.52 - 11.95 * s(t, 0.04, 1.30) + (7.4) * (s(t, 2.0, 3.72) - s(t, 8.05, 9.25))
    y = -5.85 * s(t, 0, 1.3) + (5.23) * (s(t, 2.0, 3.72) - s(t, 8.05, 9.25))
    az = 0.0
    M = rz(az) @ rx(tilt) @ rz(-az)
    origin = A([x, 0, h + 6]) * 1e-3
    pivot = origin + (0.072) * Z
    correction = Y * 0.072 * shift * (-np.sin(tilt))
    pp = []
    for i in [0, 1]:
        p, R, q = move(i, [x + 22 * (2 * i - 1), y, h + 107], w, 0.9, opens=28)
        pp.append((correction + pivot + M @ (p - pivot), M @ R, q))
    return pp


def run(name, folder):
    tilted = not name.startswith("up")
    o = Run(scene(), lambda t: path(t, tilted), 11.0)
    m = o.m
    d = o.d
    dt = 1 / hz
    d.qpos[-2:] = 0.00123
    mjcf.kinematics(m, d)
    gas = PneumaticChamber(volume_m3=vol0 - 0.00246 * A_panel)
    # Wet plug coordinate in the throat, with a low-friction free core beyond
    # the shoulder. Added air behind it enters through the lip during ascent.
    sealed = False
    free = False
    u = 0.0
    x = 0.0
    pos = np.array([start, 0.0, 7.95])
    vel = pos * 0
    half = 7.95
    db = 0.0
    cap = shape(0.0, 0.0, 0, pos[2], half)
    kmax = np.argmax(cap[:, 0])
    wetting_z = np.interp(np.sqrt(AREA / pi), cap[-1:kmax:-1, 0], cap[-1:kmax:-1, 1])
    contact = drop = land = None
    peak = max_dp = 0.0
    xc = m.body("bottle").id
    err = 0
    full = V / AREA
    peakdist = 0.0
    maxroll = 0.0
    vent = False
    spilled = False
    prev = np.zeros(3)
    basevel = prev.copy()
    avgA = prev.copy()
    for k in range(o.n + 1):
        t = k * dt
        d.qfrc_applied[:] = 0.0
        b = d.xpos[xc] * 1e3 - 6 * Z
        z = b[2]
        sep = np.linalg.norm(pos[:2] - b[:2])
        R = d.xmat[xc].reshape(3, 3)
        n = R[:, 2]
        av = d.qvel[58:61] * 1000
        avgA += min(1, dt * 34) * ((av - basevel) / dt - avgA)
        basevel = av.copy()
        g = (9810 * Z + avgA) @ n
        maxroll = max(maxroll, np.arccos(np.clip(n[2], -1, 1)) * 180 / pi)
        if not sealed and not free and z < wetting_z and sep < 3.9 and n[2] > 0.98:
            sealed = True
            contact = t
        change = d.qpos[-2:].sum() * A_panel
        q = min(V, AREA * x)
        # The opening seals while the yolk spans the throat. Above the
        # shoulder, the air bypasses it. Thin lubricating film leaks at the neck.
        overlap = max(0.0, min(1.0, (full + 18 - x) / 6))
        if x > full + 18:
            vent = True
        if vent and x < full + 12:
            vent = False
        leak = (0.44) if z > 24 else 10.0
        gas.step(
            dt,
            volume_m3=vol0 - change - AREA * min(x, full + 18) * 1e-9,
            equalization_time_constant_s=(leak if sealed and not vent else 0.003),
        )
        dp = gas.ambient_pressure_pa - gas.pressure_pa
        d.qfrc_applied[-2:] = dp * A_panel
        if sealed:
            f = q / V
            # Resistive flow into a tapered neck then sliding with only a thin film.
            F = (
                dp * AREA * 1.0e-6 * overlap
                - 0.015 * 0.001 * g * (0.27 + 0.73 * f)
                - 0.045 * np.sin(2 * pi * f)
            )
            visc = (
                0.00044 * (1.0 - f) ** 2 + 0.0037 * overlap + 0.00108 * (1.0 - overlap)
            )
            u += (F - visc * u) * dt * 1000 / 0.015
            u = np.sign(u) * max(0, abs(u) - 0.002 * dt * 1000 / 0.015)
            x = max(0.0, x + u * dt)
            if x > full + 121:
                x = full + 121
                u = min(0.0, -u * 0.1)
            if x == 0 and u < 0:
                u = 0.0
            q = min(V, AREA * x)
            # Transfer the supported fraction of yolk weight at its current lever arm.
            share = min(1.0, q / V + max(0, z - wetting_z) / 10)
            mj.mj_applyFT(
                m,
                d,
                -0.147 * share * Z,
                np.zeros(3),
                d.xpos[xc] + n * ((x - 0.5 * full) * 0.001),
                xc,
                d.qfrc_applied,
            )
            if z > 21 and q < 0.05 * V and peak < 0.1 * V:
                sealed = False
                free = True
            elif q < 0.036 * V and peak > 0.7 * V and u < 0:
                sealed = False
                free = True
                drop = t
                pos = b - 11.8 * n
                vel = av + max(-280.0, u) * n
                half = 13.3
                db = 0.0
                q = x = 0.0
        elif drop is not None:
            vel -= dt * 9810 * Z
            pos += vel * dt
            db += dt * (1570.0 * (7.6 - half) - 21.0 * db)
            half += db * dt
            dist = min(
                np.linalg.norm(pos[:2] - [66.0, 0]), np.linalg.norm(pos[:2] + [66.0, 0])
            )
            bed = max(0.0, dist - 25) * 0.35 if dist < 60 else -6.0
            if pos[2] < half + bed:
                if land is None:
                    land = t
                    db += 0.21 * vel[2]
                    spilled = bool(dist >= 60)
                pos[2] = half + bed
                vel[2] = max(0, -vel[2] * 0.04)
                vel[:2] *= np.exp(-dt * 19)
        peak = max(peak, q)
        max_dp = max(max_dp, abs(dp))
        peakdist = max(peakdist, x - full)
        o.step(k)
        if k % (hz // 25) == 0:
            pat = shape(max(0.1, z), q, sealed, pos[2], half)
            err = max(err, abs(pi * np.trapezoid(pat[:, 0] ** 2, pat[:, 1]) / V - 1))
            if sealed:
                pat[:, 1] += max(0, x - full)
            pat = np.pad(pat, ((0, 99 - len(pat)), (0, 0)), mode="edge")
            o.log(
                profile=pat,
                yolkx=(b if sealed else pos)[:2],
                pressure=dp,
                aspirated=q / 1000,
                sealed=sealed,
                displace=change * 1.0e6,
                inside=max(0.0, x - full),
                travel=x,
                roll=np.degrees(np.arccos(n[2])),
                speed=u,
            )
    o.save(
        folder,
        name,
        {
            "seal_height_mm": wetting_z,
            "start_s": contact,
            "release_s": drop,
            "land_s": land,
            "peak_ml": peak / 1000,
            "dp_Pa": max_dp,
            "pos": pos.tolist(),
            "profile_error": err,
            "inward_mm": peakdist,
            "roll_deg": maxroll,
            "spilled": spilled,
        },
    )

    from .albumen import advance
    from .relax import store_profile

    store_profile(name, folder)
    advance(name, folder)
