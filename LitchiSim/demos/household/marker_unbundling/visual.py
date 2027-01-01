from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from demos.industrial.insole_trimming.replay import Replay, paired, render
from litchisim.render.ovrtx.workshop import tube, verts

from .scene import BAND, TAIL, TIP, H, N, create, g, section

INK = (0.015, 0.022, 0.045)
WHITE = (0.88, 0.88, 0.80)


def barrel(sc, parent, x0, x1, r0, r1, color):
    v = section()
    n = len(v)
    i = np.arange(n)
    j = (i + 1) % n
    a = np.c_[np.full(n, x0), r0 * v]
    b = np.c_[np.full(n, x1), r1 * v]
    f = np.vstack([np.c_[i, j, j + n], np.c_[i, j + n, i + n]])
    sc.mesh(np.vstack([a, b]), f, color, "", parent, smooth=True)


def marker(sc, name, tint, body, letters):
    import trimesh as tm

    p = sc.anchor(sc.m.body(name).id)
    barrel(sc, p, TAIL, TAIL + 0.003, 0.86, 1, tint)
    barrel(sc, p, TAIL + 0.003, -0.023, 1, 1, tint)
    barrel(sc, p, -0.023, -0.021, 1, 1, INK)
    barrel(sc, p, -0.021, 0.105, 1, 1, body)
    barrel(sc, p, 0.105, 0.1066, 1, 1, INK)
    barrel(sc, p, 0.1066, 0.1074, 1, 1, WHITE)
    barrel(sc, p, 0.1074, TIP - 0.003, 1, 1, tint)
    barrel(sc, p, TIP - 0.003, TIP, 1, 0.86, tint)
    for end, sign in [(TAIL, -1), (TIP, 1)]:
        v = section() * 0.86
        v = np.c_[np.full(len(v), end), v]
        a = np.arange(1, len(v) - 1)
        f = np.c_[a * 0, a, a + 1]
        sc.mesh(v, f if sign > 0 else f[:, ::-1], tint, "", p)
        for r, c, h in [(0.0084, INK, 0.00025), (0.0072, tint, 0.00036)]:
            disc = tm.creation.cylinder(radius=r, height=h, sections=32)
            sc.mesh(disc.vertices[:, [2, 0, 1]] + [end, 0, 0], disc.faces, c, "", p)
    for x in [-0.048, 0.119]:
        for j in range(6):
            a = x + 0.00255 * j
            barrel(sc, p, a, a + 0.00056, 1.009, 1.009, tuple(y * 0.77 for y in tint))
    for x, w, r in [
        (-0.0185, 0.0007, tint),
        (0.098, 0.003, tint),
        (0.096, 0.0007, letters),
        (0.100, 0.001, tint),
    ]:
        barrel(sc, p, x, x + w, 1.003, 1.003, r)

    # Pad print aligned with the top facet. A row of fine batch bars,
    # line weight symbols and cap colour mark the two ends.
    def ink(x, y, w, h, c=letters, a=0):
        t = tm.creation.box(extents=[w, h, 0.000035])
        v = t.vertices @ g.rot("z", a).T + [x, y, H + 0.00003]
        sc.mesh(v, t.faces, c, "rubber", p)

    for i in range(5):
        ink(0.067 + 0.0035 * i, 0, 0.00185, 0.007, letters, -0.34)
    for i in range(19):
        ink(0.003 + i * 0.00069, 0, 0.00018 * (1 + (i % 3 == 0)), 0.005)
    for k in [-1, 1]:
        ink(0.038, k * 0.00225, 0.03, 0.00033)
    for i, s in enumerate([2, 3, 5, 2, 3, 4, 1.8]):
        ink(0.026 + i * 0.004, 0, 0.0026, s * 0.00056)
    ink(0.089, 0, 0.005, 0.004, tint)


def strings(sc, samples):
    # Interpolate only between adjacent material samples of the closed loop.
    f = None
    for i, raw in enumerate(samples):
        p = CubicSpline(np.arange(N + 1), np.vstack([raw, raw[0]]), bc_type="periodic")(
            np.arange(3 * N + 1) / 3
        )
        v, faces = tube(p, BAND, 12)
        if f is None:
            f = sc.geo(None, faces, (0.72, 0.035, 0.016), "rubber", "/World")
            f.SetNormalsInterpolation("vertex")
        f.GetPointsAttr().Set(verts(v), i)
        f.GetNormalsAttr().Set(verts((v - p.repeat(12, axis=0)) / BAND), i)


def write_stage(folder):
    folder = Path(folder)
    with np.load(folder / "record.npz") as solved:
        state = solved["qpos"][::2].copy()
        m, b = create(1 / float(solved["hz"]), float(solved["shift"]))
    stage = folder / "scene.usdc"
    sc = Replay(stage, m, state, 50, worktop=(0.43, 0.321, 0.222))
    sc.robots()
    marker(sc, "yellow", (0.95, 0.63, 0.012), (0.92, 0.77, 0.045), (0.09, 0.045, 0.01))
    marker(
        sc, "violet", (0.153, 0.134, 0.415), (0.033, 0.036, 0.066), (0.86, 0.85, 0.78)
    )
    strings(sc, b.origin + state[:, -N * 3 :].reshape(len(state), N, 3))
    sc.camera([1.04, 1.41, 1.28], [0.12, -0.12, 0.31], 31, name="Wide")
    times = np.arange(len(state)) * 0.02
    u = np.clip(np.minimum((times - 0.8) / 1.0, (4.58 - times) / 0.95), 0, 1)
    u = u * u * (3 - 2 * u)
    t = np.clip((times - 2.20) / 1.55, 0, 1)
    t = t * t * (3 - 2 * t)
    focus = np.c_[-0.017 + 0.057 * t, 0.012 - 0.03 * t, 0.041 + 0.102 * u]
    sc.camera(focus + [0.12, 0.45, 0.32], focus, 28)
    sc.save()
    return stage, len(state)


def movie(folder, view, python):
    if view == "desk":
        from .film import film

        return film(Path(folder), python)
    path, count = write_stage(folder)
    if view == "paired":
        wide = render(path, folder / "wide", count, 50, view="Wide", python=python)
        contact = render(path, folder / "contact", count, 50, python=python)
        return paired(wide, contact, folder / "film")
    return render(
        path,
        folder / "film",
        count,
        50,
        view="Wide" if view == "wide" else "ReleaseCamera",
        python=python,
    )
