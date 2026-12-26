"""One-way light skin solve, driven by measured tool pressure and motion in material coordinates."""

import json

import numpy as np
from scipy.ndimage import gaussian_filter1d

from litchisim.engine.backend.custom.fracture_shell import cohesive_damage
from litchisim.engine.backend.custom.plastic_strand import Strand


def unit(x):
    return x / np.maximum(1e-14, np.linalg.norm(x, axis=-1, keepdims=True))


def prod(a, b):
    return (a * b).sum(axis=-1, keepdims=True)


def proj(v, t):
    return unit(v - t * prod(t, v))


def tangent(q):
    h = unit(np.diff(q, axis=0))
    return np.vstack([h[:1], unit(h[1:] + h[:-1]), h[-1:]])


def solve(name, folder):
    path = folder / name
    d = dict(np.load(str(path) + ".npz"))
    tr = np.load(str(path) + "-sweep.npy")
    hz = round(1 / tr[1, 0])
    dt = 1 / hz
    dmg = cohesive_damage(np.maximum(0, 0.0432 - tr[:, 22]), 0.00037, 0.00109)
    cross = (dmg > 0.9999) & (tr[:, 23] > 0.01) & (tr[:, 24] > 0.003)
    orient = tr[:, 4:13].reshape(-1, 3, 3)
    loc = unit((tr[:, None, 13:16] @ orient)[:, 0])
    if cross.any():
        j = np.where(cross)[0][0]
        a0 = loc[j]
        ax = unit(tr[j, 16:19] @ orient[j])
        tx = unit(np.cross(ax, a0))
        ax = np.cross(a0, tx)
        phase = np.unwrap(np.arctan2(loc @ tx, loc @ a0))
        phase -= phase[j]
        ph = np.linspace(
            0.0, phase[cross].max(), 1 + round(phase[cross].max() * 0.0421 / 0.00245)
        )
        ids = np.searchsorted(np.maximum.accumulate(np.where(cross, phase, -999)), ph)
        assert (
            (np.diff(ids) > 0).all()
            and np.max(phase[ids] - ph) < 0.003
            and cross[ids].all()
        )
        clock = tr[ids, 0]
        lat = gaussian_filter1d(np.arcsin(loc[ids] @ ax), 0.54)
    else:
        a0 = np.array([0.0, 0.0, 1.0])
        ax = np.array([0.0, 1.0, 0.0])
        tx = np.cross(ax, a0)
        clock = np.ones(4) * 100
        lat = np.zeros(4)
        ph = np.arange(4) * 0.06
    B = np.stack([a0, tx, ax])
    normal = (
        np.column_stack(
            (np.cos(lat) * np.cos(ph), np.cos(lat) * np.sin(ph), np.sin(lat))
        )
        @ B
    )
    P = normal * 0.0421
    n = len(P)
    N = np.arange(n)
    w0 = proj(ax, normal)
    cfg = {
        "iterations": 3,
        "young_pa": 8.0e6,
        "yield_strain": 0.42,
        "flow_s": 0.0,
        "density_kg_m3": 770.0,
        "damping_s": 3.0,
        "bending": 0.003,
    }
    st = Strand(cfg, P, np.full(n - 1, np.sqrt(0.014 * 0.0015 / np.pi)))
    K = cfg["young_pa"] * st.volume * (dt / st.rest) ** 2
    centers = tr[:, 1:4]
    q = P @ orient[0].T + centers[0]
    u = q * 0
    w = w0 @ orient[0].T
    tan = tangent(q)
    # Collision spheres from moving phalanges. Avoid fixed obstacles in the workspace.
    m = np.array(
        [
            j
            for j, g in enumerate(d["gn"])
            if "left_" in g and g.endswith(("elastomer", "_MP", "_DP", "_PP", "_MC"))
        ]
    )
    radii = np.array(
        [0.010 if d["gn"][j].endswith(("elastomer", "_DP")) else 0.012 for j in m]
    )
    hp = d["geom"][:, m]
    profile = []
    fc = []
    width = []
    last = 0
    for ii, row in enumerate(tr):
        t = row[0]
        A = orient[ii]
        C = centers[ii]
        bound = P @ A.T + C
        f = int(np.searchsorted(clock, t, "right"))
        if f:
            old = q.copy()
            free = N < f
            u[last:f] = (bound[last:f] - old[last:f]) / dt
            last = f
            q[f:] = bound[f:]
            # Bending force and internal rate damping on adjacent material points.
            dv = np.diff(u, axis=0)
            dv[f - 1 :] = 0
            u[:-1] += 0.215 * dv
            u[1:] -= 0.215 * dv
            q[:f] += u[:f] * dt
            q[:f, 2] -= dt * dt * 9.81
            curv = old[:-2] + old[2:] - 2 * old[1:-1]
            bend = old * 0
            bend[:-2] -= curv
            bend[1:-1] += 2 * curv
            bend[2:] -= curv
            q[:f] += 0.054 * bend[:f]
            ext = q.copy()
            v = q[:f]
            off = row[13:16] + C
            e = row[16:19]
            X = row[19:22]
            z = np.cross(X, e)
            j = min(len(hp) - 2, int(t * 25))
            hand = hp[j] + (t * 25 - j) * (hp[j + 1] - hp[j])
            for it in range(3):
                st.elastic_step(q, ext, free, K)
                before = q.copy()
                # Ramp behind the sharp edge. No forces on free nodes beyond the trailing end.
                diff = v - off
                dx = -diff @ X
                dy = diff @ e
                dz = diff @ z
                across = (dx > 0) & (dx < 0.011) & (np.abs(dy) < 0.008) & (dz > -0.002)
                bevel = 0.40 * dx + 0.00045
                v[across] += np.maximum(0.0, bevel[across] - dz[across])[:, None] * z
                dc = v - C
                v += unit(dc) * np.maximum(
                    0.0, 0.04213 - np.linalg.norm(dc, axis=1, keepdims=True)
                )
                gap = v[:, None] - hand
                dist = np.linalg.norm(gap, axis=-1)
                ix = np.argmin(dist - radii, axis=1)
                sel = (N[:f], ix)
                v += (
                    unit(gap[sel])
                    * np.maximum(0.0, radii[ix] + 0.0025 - dist[sel])[:, None]
                )
                v[:, 2] = np.maximum(v[:, 2], 0.00077)
                ext += q - before
            u = (q - old) * np.exp(-dt * 6.25) / dt
            # Aerodynamic damping normal to the broad face.
            face = np.cross(tan, w)
            un = prod(u[:f], face[:f])
            u[:f] -= dt * 1.05 * un * abs(un) * face[:f]
            u[:f][v[:, 2] < 0.0008, :2] *= 0.48
            # Transport a material director through time by the minimal tangent rotation.
            # Neighbour exchange is a damped twist solve, never an arbitrary sign reset.
            l = tangent(q)
            w = proj(
                w - (tan + l) * prod(w, l) / np.maximum(1e-6, 1.0 + prod(tan, l)), l
            )
            w[f:] = w0[f:] @ A.T
            dw = np.diff(w, axis=0)
            oldw = w.copy()
            w[:-1] += 0.17 * dw
            w[1:] -= 0.17 * dw
            w[:, 2] *= 1.0 - 0.12 * np.clip((0.008 - q[:, 2]) / 0.007, 0.0, 1.0)
            w = proj(w, l)
            w[f:] = oldw[f:]
            tan = l
        else:
            q = bound
            w = w0 @ A.T
            tan = tangent(q)
        if ii % (hz // 25) == 0:
            profile.append(q.copy())
            fc.append(f)
            width.append(w.copy())
    h = np.array(profile)
    fc = np.array(fc)
    length = np.r_[0, np.cumsum(st.rest)]
    width = np.array(width)
    stretch = np.linalg.norm(np.diff(h, axis=1), axis=2) / st.rest
    d.update(
        skin=h,
        skinrest=P,
        cut=fc,
        released=clock,
        phi=ph,
        latitude=lat,
        skinbasis=B,
        director=width,
        strip=1000 * length[np.maximum(0, fc - 1)],
    )
    np.savez_compressed(str(path), **d)
    a = np.rad2deg(np.arccos(np.clip(prod(width[1:], width[:-1])[..., 0], -1.0, 1.0)))
    mask = N[None, :] < (fc[:-1, None] - 3)
    rot = np.degrees(
        np.arccos(
            np.clip(((orient[-1] @ orient[int(0.5 * hz)].T).trace() - 1) * 0.5, -1, 1)
        )
    )
    m = json.loads(path.with_suffix(".json").read_text())
    m.update(
        first=clock[0] if f else None,
        last=clock[-1] if f else None,
        strip_mm=float(d["strip"][-1]),
        max_stretch=stretch.max(),
        count=f,
        flip90=int((a[mask] > 90).sum()),
        pairs=int(mask.sum()),
        p99_deg=np.percentile(a[mask], 99) if mask.any() else None,
        grip_range_mm=1000 * np.linalg.norm(np.ptp(d["grip"][10:], axis=0)),
        turn_deg=rot,
    )
    path.with_suffix(".json").write_text(json.dumps(m, indent=2))
