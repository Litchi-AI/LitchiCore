"""Tip the loaded spoon and continue cooking during the sprinkle."""

import json

import mujoco as mj
import numpy as np
import warp as wp

from litchisim.engine.backend import host_mjcf as mjcf
from .cook import Cook
from .cuttings import NAMES, Cuttings
from .hold import Balance
from .motion import Servo
from .soft_food import Portion
from .station import MOUNT, SPOON, M, plans, setup


def resume(folder, rate, diffusivity):
    base = dict(np.load(folder / "base_end.npz"))
    egg = dict(np.load(folder / "egg_end.npz"))
    base.update(T=egg["base_T"], g=egg["base_g"], iron=egg["iron"])
    flow = Cook(
        n=len(base["h"]),
        rate=rate,
        viscosity=0.16,
        diffusivity=diffusivity,
        previous=base,
    )
    flow.pool.h.assign(egg["h"].reshape(1, -1))
    flow.setting.assign(egg["g"].ravel())
    flow.t.assign(egg["T"].ravel())
    if "speed" in egg:
        flow.pool.speed.assign(egg["speed"].reshape(1, -1, 2))
    tool = np.zeros(12, dtype="f")
    tool[2] = 0.24
    flow.tool.assign(tool)
    return flow, base["h"], egg["h"]


def metrics(cut, food, base, initial, xyz, v, pan):
    n = len(base)
    state = food.flow.state()
    egg = state["h"]
    p = xyz - pan
    pos = cut.centers(p)
    x, y = np.clip(np.floor((p[:, :2] / 0.36 + 0.5) * n).astype(int), 0, n - 1).T
    gap = p[:, 2] - base[y, x] - egg[y, x] - cut.skin
    touch = np.minimum.reduceat(
        np.where(base[y, x] > 0.00025, gap, 1.0), cut.start[:-1]
    )
    on = (touch < 0.004) & (touch > -0.001) & (pos[:, 2] > 0)
    stats = food.s.diagnostics.numpy()
    coverage = egg[state["g"] >= 0.8].sum() / max(1e-12, egg.sum())
    return {
        "pieces": len(on),
        "on_crepe": int(on.sum()),
        "ingredients": list(NAMES),
        "on_by_kind": [int(np.sum(on & (cut.kind == k))) for k in range(len(NAMES))],
        "mass_g": cut.mass.sum() * 1000,
        "peak_interpiece_mm": float(stats[:, 0].max() * 1e3),
        "peak_indentation_mm": float(stats[:, 1].max() * 1e3),
        "spoon_overlap_mm": float(stats[:, 3].max() * 1e3),
        "contact_impulse_Ns": float(stats[:, 2].sum()),
        "egg_set_fraction": float(coverage),
        "egg_volume_error_ml": float(
            abs(initial.sum() - egg.sum()) * (0.36 / n) ** 2 * 1.0e6
        ),
        "max_speed_m_s": float(np.linalg.norm(v, axis=1).max()),
        "surface_span_mm": (np.ptp(pos[on, :2], axis=0) * 1e3).tolist()
        if on.any()
        else [0, 0],
    }


def sprinkle(
    folder,
    hz=3000,
    control="default",
    save="green",
    stop=7.4,
    *,
    rate=1000,
    diffusivity=1.2e-5,
    wet=True,
):
    wp.config.log_level = wp.LOG_WARNING
    flow, base, egg = resume(folder, rate, diffusivity)
    cut = Cuttings()
    m, r = setup("green", hz)
    d = mj.MjData(m)
    t = np.arange(round(stop * hz)) / hz
    drive = Servo(m, t, control, plans(m, "green", control))
    balance = Balance(m)
    d.qpos[:58] = drive.pos[0]
    spoon = m.body("ladle").id
    plate = m.body("griddle").id
    food = Portion(cut, flow, hz, r, wet)
    samples = []
    xyz = []
    film = []
    force = []
    depth = 0.0
    carry = []
    contacts = {}
    classifier = np.zeros((m.ngeom, m.ngeom), np.int16)
    for j in range(m.ngeom):
        name = m.body(m.geom_bodyid[j]).name
        if name.startswith(("left_", "right_")):
            classifier[j, :] = classifier[:, j] = 5
            g = m.geom("wood" if name.startswith("left_") else "grip").id
            classifier[j, g] = classifier[g, j] = (
                0 if name.startswith("left_") else 2
            ) + (1 if "thumb" in name else 2)
    grasp = np.zeros(4)
    motion = np.zeros((9, 3), dtype="f")
    vel = np.empty(6)
    weight = 1060 * 9.81 * flow.dx**2 * (base.sum() + egg.sum())
    for i in range(len(t)):
        mjcf.kinematics(m, d)
        rot = d.xmat[spoon].reshape(3, 3)
        lip = d.xpos[spoon] + rot @ (SPOON * M)
        u = rot @ MOUNT.T
        motion[0] = lip
        motion[1] = u[:, 2]
        for start, b, point in ((2, spoon, lip), (6, plate, d.xpos[plate])):
            mj.mj_objectVelocity(m, d, mj.mjtObj.mjOBJ_BODY, b, vel, 0)
            motion[start] = vel[3:] + np.cross(vel[:3], point - d.xipos[b])
            motion[start + 1] = vel[:3]
            motion[start + 2] = d.xipos[b]
        motion[5] = d.xpos[plate]
        if i == 0:
            # Prepare the initial packing by gravity before starting the take.
            for _ in range(round(0.46 * hz)):
                food.step(motion, False)
            food.check()
            food.s.diagnostics.zero_()
        if i % (hz // 100) == 0:
            balance.update(m, d, drive, i, hz // 100, lip, u)
        if i % (hz // 100) == 0:
            samples.append(d.qpos.copy())
            xyz.append(food.s.x.numpy().copy())
            state = flow.state()
            film.append(np.stack([state[k] for k in ("h", "T", "g")]).astype("f"))
        if i % hz == 0:
            food.check()
            n = int(
                np.sum(np.linalg.norm(cut.centers(xyz[-1]) - lip, axis=1) < r * 1.15)
            )
            print(
                "portion",
                t[i],
                n,
                "in spoon, lowest mm",
                round(xyz[-1][:, 2].min() * 1e3, 1),
                flush=True,
            )
            carry.append(n)
        reaction = food.step(motion, (i + 1) % (hz // rate) == 0)
        d.xfrc_applied[spoon] = reaction[:2].ravel()
        d.xfrc_applied[plate] = reaction[2:].ravel()
        d.xfrc_applied[plate, 2] -= weight
        force.append(reaction)
        drive.apply(m, d, i)
        mjcf.advance(m, d)
        depth = max(depth, -d.contact.dist.min(initial=0.0))
        ids = classifier[d.contact.geom[:, 0], d.contact.geom[:, 1]]
        grasp += np.bincount(ids, minlength=6)[1:5] > 0
        for j in np.flatnonzero(ids == 5):
            a, b = d.contact.geom[j]
            key = "/".join(m.body(m.geom_bodyid[l]).name for l in [a, b])
            contacts.setdefault(key, t[i])
        if d.warning.number.any():
            raise RuntimeError(str(d.warning.number))
    food.check()
    info = metrics(
        cut, food, base, egg, food.s.x.numpy(), food.s.v.numpy(), d.xpos[plate]
    )
    info.update(
        in_spoon=carry,
        peak_contact_depth_mm=depth * 1e3,
        contacts=contacts,
        grasp_fractions=(grasp / len(t)).tolist(),
        load_N=float(-np.array(force)[: hz // 5, 0, 2].mean()),
    )
    print(info, flush=True)
    np.savez_compressed(
        folder / (save + ".npz"),
        poses=samples,
        hz=hz,
        sample_rate=100,
        kind=cut.kind,
        xyz=xyz,
        film=film,
        reaction=force,
    )
    (folder / (save + ".json")).write_text(
        json.dumps(info, indent=2, allow_nan=False), encoding="utf8"
    )
    return info
