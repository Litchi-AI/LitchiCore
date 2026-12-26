"""Build each frame from the recorded poses and material state."""

from math import cos, pi, sin

import numpy as np

from demos._bimanual.studio import frame, pose_robot, setup_robot, view
from demos._bimanual.visual import (
    ball,
    col,
    lathe,
    link,
    mat,
    node,
    ring,
    sm,
    texture,
    transparent,
    tube,
)


def setup(d):
    global pet, rim, egg, gasket, glass, albumen, haze, foam, skin
    setup_robot(d)
    pet = transparent("PET", "e5f7ff", 0.045, 0.14)
    rim = transparent("lip", "f5fcff", 0.10, 0.115)
    egg = texture(
        mat("vitellus", "ff9c05", 0.18, 0, 0.62),
        "ff7403",
        "ffb820",
        (2.8, 3.2, 1.7),
        0.012,
    )
    bs = egg.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Subsurface Weight"].default_value = 0.29
    bs.inputs["Subsurface Scale"].default_value = 2.4
    bs.inputs["Coat Roughness"].default_value = 0.085
    bs.inputs["Transmission Weight"].default_value = 0.085
    gasket = mat("ring", "318798", 0.28, 0.07)
    glass = transparent("pressed glass", "f3fbfa", 0.07, 0.1)
    albumen = transparent("albumen", "fffceb", 0.043, 0.05)
    # Dielectric liquid contribution in addition to the thin-film Fresnel reflection.
    out = albumen.node_tree.nodes.get("Material Output")
    wet = node(albumen, "BsdfGlass")
    wet.inputs["Color"].default_value = col("fffde8")
    wet.inputs["IOR"].default_value = 1.349
    wet.inputs["Roughness"].default_value = 0.046
    bsdf = node(albumen, "MixShader")
    bsdf.inputs[0].default_value = 0.52
    link(albumen, out.inputs[0].links[0].from_socket, bsdf.inputs[1])
    link(albumen, wet.outputs[0], bsdf.inputs[2])
    link(albumen, bsdf.outputs[0], out.inputs[0])
    haze = transparent("mucin", "fffde8", 0.33, 0.23)
    foam = transparent("air", "fffefe", 0.17, 0.072)
    skin = transparent("wet lip", "fffdea", 0.26, 0.066)
    for ix, x in enumerate((-66, 66)):
        m = glass if ix == 0 else mat("glaze", "f3eee2", 0.24, 0, 0.28)
        rz = [
            (0.01, -5.5),
            (28, -5.5),
            (34, -4.9),
            (40, -3),
            (46, 1),
            (52, 9),
            (57, 18),
            (60, 28),
            (60, 29),
            (59.6, 30),
            (58.4, 30.5),
            (57.1, 29.6),
            (56.4, 28),
            (54, 19),
            (49, 10),
            (44, 4.8),
            (38, 1.3),
            (33, 0.15),
            (27, 0),
            (0.01, 0),
        ]
        lathe((x, 0, 6), rz, m, 120)
        ring((x, 0, 1), 28, 1.2, m)
        ring((x, 0, 35.7), 58.65, 0.77, glass if ix == 0 else gasket, n=120)
        if ix:
            ring((x, 0, 31), 55.85, 0.33, gasket, n=112)


def fluid(d, i):
    # Annular flow surface. Use the computed meniscus height to locate the wetting line.
    rz = d["white"][i]
    rad = d["whiteR"]
    level = rz[32]
    q = d["profile"][i]
    radius = (
        np.interp(level, q[:, 1], q[:, 0], left=0.0, right=0.0)
        if d["yolkx"][i, 0] < 0
        else 0.0
    )
    edge = np.interp(level, [4.8, 10], [44, 49])
    r = np.linspace(max(0.1, radius - 4.5), edge + 0.4, 98)
    top = np.interp(r, rad[rz > 1], rz[rz > 1], left=level, right=level)
    top += 0.65 * np.exp(-(((r - edge) / 1.4) ** 2))
    if radius > 1.5:
        # Wetted meniscus blends into a film on the vitelline surface.
        k = np.argmax(q[:, 0])
        z = np.interp(r, q[-1:k:-1, 0], q[-1:k:-1, 1], right=0.0) + 0.055
        top += np.logaddexp(0.0, (z - top) / 0.56) * 0.56
        top += 0.27 * np.exp(-(((r - radius) / 2.25) ** 2))
    base = [
        (0.01, 0.045),
        (26, 0.045),
        (33, 0.22),
        (38, 1.37),
        (44, 4.85),
        (edge, level + 0.08),
    ]
    lathe(
        (-66, 0, 6),
        base
        + list(zip(r[::-1], top[::-1]))
        + [(r[0] * 0.54, max(0.06, level * 0.48)), (0.01, 0.045)],
        albumen,
        136,
    )
    # Quasistatic meniscus from a 0.14 mL wetting film, up to the capillary limit.
    height = q[0, 1] - level
    if radius > 2.0:
        # A narrow highlight on the wetting front shares the same computed depth.
        ring(
            (-66, 0, 6 + np.interp(radius + 0.14, r, top) - 0.075),
            radius + 0.14,
            0.185,
            skin,
            n=128,
        )
    if 0.0 < height and d["yolkx"][i, 0] < 0 and d["sealed"][i]:
        a = np.linspace(0.0, 1.0, 42)
        shape = 1.0 + 2.0 * (2 * a - 1.0) ** 6
        neck = min(
            3.0,
            np.sqrt(
                140.0
                / (
                    np.pi
                    * height
                    * np.sum((shape[1:] ** 2 + shape[:-1] ** 2) * 0.5 * np.diff(a))
                )
            ),
        )
        if height < 2.0 * pi * neck:
            rz = np.stack((neck * shape, level + a * (height + 1.2)), 1)
            lathe((*d["yolkx"][i], 6), rz, skin, 48)
    rng = np.random.default_rng(17)
    for angle in [-0.4, 2.73]:
        for j in range(4):
            rr = np.linspace(19 + rng.uniform(0, 4), 41 - rng.uniform(0, 4), 48)
            th = (
                angle
                + np.sin(rr * 0.17) * 0.14
                + j * 0.022
                + 0.045 * np.sin(rr * 0.52 + j * 0.38)
            )
            zz = np.interp(rr, r, top) + 4.91 + 0.3 * np.sin(rr * 0.24)
            tube(
                np.stack([-66 + np.cos(th) * rr, np.sin(th) * rr, zz], 1),
                0.36 + 0.062 * j,
                haze,
                3,
            )
    for _ in range(19):
        th = rng.uniform(0, 2 * pi)
        r0 = rng.uniform(24, 42)
        for j in range(4):
            r1 = r0 + rng.uniform(-2.1, 2.1)
            t0 = th + rng.uniform(-0.08, 0.08)
            rad = rng.uniform(0.22, 0.91) * (1.65 if j == 0 else 1.0)
            p = (
                -66 + r1 * cos(t0),
                r1 * sin(t0),
                6 + np.interp(r1, r, top) - 0.67 * rad,
            )
            ball(p, rad, foam, 14)
            if j == 0:
                ring((p[0], p[1], p[2] + rad * 0.62), rad * 0.74, 0.072, skin, n=30)


def draw(d, i, t):
    pose_robot(d, i)
    fluid(d, i)
    with frame(d, i, "bottle") as bot:
        comp = d["q"][i, -2:] * 1000
        rz = [
            (11.35, 0),
            (12.65, 0),
            (13, 0.3),
            (13, 17),
            (15, 17.9),
            (15, 19.1),
            (12.45, 19.6),
            (12.8, 22),
            (17.2, 29),
            (20.5, 34),
            (24, 39),
            (30, 44),
            (34, 50),
            (35, 55),
        ]
        for z in range(56, 146, 6):
            rz.extend([(35, z), (34.45, z + 1), (35, z + 2), (35.3, z + 5)])
        rz.extend([(35, 149), (34, 155), (31, 161), (25, 163), (8, 162), (0.01, 161)])

        def deformation(x, y, z):
            a = np.arctan2(y, x)
            u = np.clip((z - 32) / 22, 0, 1)
            coeff = 14 - (
                np.where(y < 0, comp[0], comp[1])
                * np.clip((z - 45) / 20, 0, 1)
                * np.clip((162 - z) / 17, 0, 1)
            )

            def power(a):
                return np.sign(a) * abs(a) ** 0.36

            rr = np.hypot(x, y)
            return (1 - u) * x + u * rr * power(np.cos(a)), (
                1 - u
            ) * y + u * rr * power(np.sin(a)) * coeff / 35

        lathe((0, 0, 0), rz, pet, 104, squish=deformation)
        lathe(
            (0, 0, 0),
            [
                (11.3, 19),
                (11.3, 0.5),
                (11.32, 0.1),
                (11.8, -0.28),
                (12.6, -0.23),
                (12.92, 0),
            ],
            rim,
        )
        ring((0, 0, 15), 13.4, 1.0, gasket)
        helix = np.linspace(0, 4.75 * pi, 116)
        tube(
            np.stack((13 * np.cos(helix), 13 * np.sin(helix), 2.6 + helix * 0.57), 1),
            0.67,
            rim,
            3,
        )
    q = d["profile"][i]
    q = q[np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 1.0e-6]]
    if d["sealed"][i]:
        with frame(d, i, "bottle"):
            qq = q.copy()
            qq[:, 1] += 6 - bot.p[2]

            # Preserve every area element as the film slips down the low inner wall.
            def wet(x, y, z):
                r = np.max(np.abs(y), axis=1, keepdims=True)
                u = np.clip((z - 19) / 22.0, 0.0, 1.0)
                gravity = -bot.M[2, 1]
                flat = (
                    1.0
                    - 0.27 * gravity**2 * u
                    - 0.053 * u * np.clip(abs(d["speed"][i]) / 56.0, 0, 1)
                )
                gap = (14.0 - 0.5 * (comp[0] + comp[1])) - 0.5
                fac = np.where(
                    z <= 0,
                    1.0,
                    np.minimum(flat, (11.3 + u * (gap - 11.3)) / np.maximum(0.3, r)),
                )
                slip = np.maximum(0.0, gap - np.max(r * fac)) * gravity * u
                return x / fac, y * fac + slip

            lathe((0, 0, 0), qq, egg, 78, squish=wet)
    else:
        lathe((*d["yolkx"][i], 6), q, egg, 104)
    lift = sm(2.52, 4.46, t) - sm(7.46, 8.82, t)
    focus = (
        sm(0.41, 1.6, t)
        - sm(2.63, 4.1, t)
        + 0.55 * (sm(7.7, 8.9, t) - sm(9.05, 10.16, t))
    )
    yMid = bot.p + bot.M[:, 2] * (22 + d["inside"][i] * 0.73)
    target = np.array([bot.p[0] * (0.48 + 0.52 * focus), 0.0, 56 - 33 * focus])
    target = target * (1 - lift) + yMid * lift
    view(
        target,
        (-122 + 116 * lift, 562 - 531 * lift, 379 + 163 * focus + 223 * lift),
        286 - 150 * focus - 89 * lift + 12 * (1 - sm(0.12, 1.1, t)),
    )
