"""Offline contact and irreversible cohesive response of a hollow money box."""

import json
import secrets

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from demos.industrial.drive_nail.motion import Arm

from .fracture import Clay, Impact
from .scene import CENTER, MONEY, M, g, model, quat
from .vessel import AXES, intact, unit

RATES = np.array([2.175] * 4 + [2.61] * 3)
FACE = np.array([0.048, 0, 0.0295])
FPS = 300


def stroke(mode="break", offset_mm=0.0):
    """Only the robot receives set points. The face target defines wrist IK."""

    def aim(t, z, pitch=0.0, load=0.45, dx=-4, dy=-7):
        a = np.pi / 2 + pitch
        xyz = [CENTER[0] + dx + offset_mm, dy, z] - g.rot("y", a) @ (FACE / M)
        return [t, *xyz, a, load]

    low = {"break": 26.0, "tap": 131.9, "hover": 164.0}[mode]
    down = (
        aim(1.242, low, dx=14, dy=27)
        if mode == "break"
        else aim(1.57, low, dx=-3, dy=-2)
    )
    return np.array(
        [
            aim(0, 166, 0.03, 0),
            aim(0.17, 166, 0.03),
            aim(0.34, 166, 0.03),
            aim(1.0, 237, 0.25, dx=-34, dy=-54),
            down,
            aim(1.79 if mode == "break" else 1.93, 206, 0.09),
            aim(2.23, 219, 0.15),
        ]
    )


def prepare(mode, offset_mm, hz, duration):
    parts = {0: intact()}
    m = model(hz, parts)
    d = mj.MjData(m)
    t = np.arange(round(hz * duration)) / hz
    keys = stroke(mode, offset_mm)
    arm = Arm(m, t, keys)
    d.qpos[:58] = arm.pos[0]
    d.qpos[58:61] = keys[0, 1:4] * M
    d.qpos[61:65] = quat(g.rot("y", keys[0, 4]))
    return m, d, arm, t, parts


def contact_map(m):
    """Classify live colliders again after each change to body count."""
    geom = np.arange(m.ngeom)
    kind = np.zeros((m.ngeom, m.ngeom), np.int8)

    def pair(a, b, k):
        kind[np.ix_(a, b)] = kind[np.ix_(b, a)] = k

    bodies = m.geom_bodyid
    hammer = m.body("hammer").id
    coins = m.body("coin0").id
    tool = geom[bodies == hammer]
    ceramic = geom[(bodies > hammer) & (bodies < coins)]
    cash = geom[bodies >= coins]
    table = [m.geom("table").id]
    fingers = [i for i in geom if m.body(bodies[i]).name.startswith("right_")]
    thumb = [i for i in fingers if "thumb" in m.geom(i).name]
    pair(fingers, [m.geom("handle").id], 2)
    pair(thumb, [m.geom("handle").id], 1)
    pair([m.geom("face").id], ceramic, 3)
    pair(ceramic, table, 4)
    pair(ceramic, ceramic, 5)
    pair(cash, ceramic, 6)
    pair(cash, table, 7)
    pair(cash, cash, 8)
    pair(cash, tool, 9)
    pair(tool[tool != m.geom("face").id], ceramic, 10)
    return kind, hammer, coins


def loads(m, d, first, coin, pairs, force, address, hz, parts):
    """Integrate contact patches before evaluating flexural damage."""
    ids = list(parts)
    groups = {}
    for j in np.flatnonzero(force > 4.0):
        speed = -d.efc_vel[address[j]]
        if speed <= 0:
            continue
        both = m.geom_bodyid[pairs[j]]
        share = (both >= first) & (both < coin)
        if not share.any():
            continue
        c = d.contact[j]
        work = float(force[j] * speed / (hz * share.sum()))
        for which in np.flatnonzero(share):
            b = both[which]
            key = ids[b - first]
            frame = d.xmat[b].reshape(3, 3)
            point = (c.pos - d.xpos[b]) @ frame / M + parts[key].com
            axis = (2 * which - 1) * (c.frame[:3] @ frame)
            patches = groups.setdefault(key, [])
            for p in patches:
                if p[0] != both[1 - which] or np.linalg.norm(point - p[1]) > 42.0:
                    continue
                p[2] += point * force[j]
                p[3] += axis * force[j]
                p[4] += float(force[j])
                p[5] += work
                break
            else:
                patches.append(
                    [
                        both[1 - which],
                        point,
                        point * force[j],
                        axis * force[j],
                        float(force[j]),
                        work,
                    ]
                )
    out = {}
    for key, patches in groups.items():
        _, _, pos, n, load, work = max(patches, key=lambda p: p[5])
        out[key] = Impact(pos / load, unit(n), load, work)
    return out


def remap(d, old, children, parents, hz, arm):
    """Transfer a rigid velocity field, conserving linear and angular momentum."""
    m = model(hz, children)
    nd = mj.MjData(m)
    nd.time = d.time
    for key, n, k in [("qpos", 65, 7), ("qvel", 64, 6), ("qacc_warmstart", 64, 6)]:
        dst, src = getattr(nd, key), getattr(d, key)
        dst[:n] = src[:n]
        dst[-k * MONEY :] = src[-k * MONEY :]
    old_index = {ident: k for k, ident in enumerate(old)}
    for j, (ident, piece) in enumerate(children.items()):
        parent = parents.get(ident, ident)
        i = old_index[parent]
        q = d.qpos[65 + i * 7 : 72 + i * 7]
        v = d.qvel[64 + i * 6 : 70 + i * 6]
        pos = nd.qpos[65 + j * 7 : 72 + j * 7]
        vel = nd.qvel[64 + j * 6 : 70 + j * 6]
        pos[:] = q
        vel[:] = v
        if ident == parent:
            nd.qacc_warmstart[64 + j * 6 : 70 + j * 6] = d.qacc_warmstart[
                64 + i * 6 : 70 + i * 6
            ]
            continue
        rotation = np.empty(9)
        mj.mju_quat2Mat(rotation, q[3:])
        arm_local = (piece.com - old[parent].com) * M
        pos[:3] += rotation.reshape(3, 3) @ arm_local
        vel[:3] += rotation.reshape(3, 3) @ np.cross(v[3:], arm_local)
    arm.forces = np.empty(m.nv)
    arm.qdd = np.zeros(m.nv)
    return m, nd


def transition_error(parent, children):
    mass = sum(p.mass for p in children)
    residual = sum(p.mass * (p.com - parent.com) * M for p in children)
    tensor = -parent.inertia.copy()
    for p in children:
        c = (p.com - parent.com) * M
        tensor += p.inertia + p.mass * (np.eye(3) * (c @ c) - np.outer(c, c))
    return np.array(
        [abs(mass - parent.mass), np.linalg.norm(residual), np.linalg.norm(tensor)]
    )


def simulate(
    mode="break", hz=6000, strength=1.0, seed=None, offset_mm=0.0, duration=2.96
):
    if seed is None:
        seed = secrets.randbits(32)
    clay = Clay(seed, strength)
    m, d, arm, t, parts = prepare(mode, offset_mm, hz, duration)
    kind, hammer, coin = contact_map(m)
    seen = [parts[0].record()]
    times = []
    changes = []
    residual = np.zeros(3)
    landed = np.full(MONEY, -1.0)
    unknown = set()
    poses = []
    shell = []
    trace = np.zeros((len(t), 20))
    for step, ts in enumerate(t):
        mjcf.kinematics(m, d)
        arm.apply(m, d, step)
        if step % (hz // FPS) == 0:
            poses.append(np.r_[d.qpos[:65], d.qpos[-7 * MONEY :]])
            shell.append((list(parts), d.qpos[65 : -7 * MONEY].reshape(-1, 7).copy()))
        r = trace[step]
        r[0] = ts
        r[11:14] = d.xpos[hammer] + d.xmat[hammer].reshape(3, 3) @ FACE
        r[14] = np.max(np.abs(d.qvel[29:36]) / RATES)
        r[17] = d.xpos[coin:, 2].min()
        mjcf.advance(m, d)
        pairs = d.contact.geom
        k = kind[pairs[:, 0], pairs[:, 1]]
        addr = d.contact.efc_address
        # Elliptic cones store the normal component in the first constraint row.
        force = (
            np.where(addr >= 0, d.efc_force[addr], 0.0)
            if d.nefc
            else np.zeros(len(addr))
        )
        r[1:11] = np.bincount(k, weights=force, minlength=11)[1:]
        for j in np.flatnonzero(k == 0):
            unknown.add(tuple(m.geom(g).name for g in pairs[j]))
        for j in np.flatnonzero((k == 7) & (force > 0.005)):
            idx = m.geom_bodyid[pairs[j]].max() - coin
            if landed[idx] < 0:
                landed[idx] = ts
        r[18] = -d.contact.dist.min(initial=0.0)
        r[19] = -d.contact.dist[(k == 3) | (k == 6) | (k == 7) | (k == 9)].min(
            initial=0.0
        )
        hits = loads(m, d, hammer + 1, coin, pairs, force, addr, hz, parts)
        if hits:
            new = dict(parts)
            parents = {}
            for idx, hit in hits.items():
                kids = clay.strike(parts[idx], hit, ts)
                if len(kids) < 2:
                    continue
                check = transition_error(parts[idx], kids)
                residual = np.maximum(residual, check)
                if check.max() > 1.0e-9:
                    raise ArithmeticError(check)
                new.pop(idx)
                changes.append(
                    [ts, idx, len(seen), len(kids), hit.load, hit.work, *hit.point]
                )
                for p in kids:
                    parents[len(seen)] = idx
                    new[len(seen)] = p
                    seen.append(p.record())
            if parents:
                if d.warning.number.any():
                    raise ArithmeticError(str(d.warning.number))
                m, d = remap(d, parts, new, parents, hz, arm)
                parts = new
                kind, hammer, coin = contact_map(m)
                times.append(ts)
        r[15] = len(parts)
        r[16] = clay.peak
    if d.warning.number.any() or not np.isfinite(trace).all():
        raise ArithmeticError(str(d.warning.number))
    tracks = np.zeros((len(poses), len(seen), 7))
    for j, (ids, q) in enumerate(shell):
        tracks[j, ids] = q
    return {
        "poses": np.array(poses),
        "ceramic": tracks,
        "mesh": json.dumps(seen),
        "trace": trace,
        "hz": hz,
        "seed": seed,
        "mode": mode,
        "offset_mm": offset_mm,
        "strength": strength,
        "unknown": np.array(sorted(unknown), dtype=str),
        "failure": np.asarray(times),
        "impacts": np.array(changes).reshape(-1, 9),
        "cracks": np.array(clay.events).reshape(-1, 12),
        "balance": residual,
        "landed": landed,
        "spent": clay.spent,
        "budget": clay.budget,
    }


def evaluate(data):
    """Score contact, separation and deposition using the integrated states."""
    a = data["trace"]
    time = a[:, 0]
    contact = np.flatnonzero(a[:, 3] > 0.05)
    h = int(contact[0]) if len(contact) else None
    grip = np.all(a[:, 1:3] > 0.05, axis=1)
    grip_fraction = grip[time > 0.2].mean()
    broken = data["failure"]
    pieces = np.count_nonzero(
        np.linalg.norm(data["ceramic"][:, :, 3:], axis=2) > 0.5, axis=1
    )
    cuts = data["cracks"]
    poses = data["poses"]
    change = poses[:, -7 * MONEY :].reshape(len(poses), MONEY, 7)
    rel = change[-1, :, :2] / M - CENTER[:2]
    out = np.linalg.norm(rel / AXES[:2], axis=1) > 1.0
    on_table = data["landed"] >= 0.0
    quiet = np.linalg.norm(
        change[-1, :, :3] - change[-1 - FPS // 5, :, :3], axis=1
    ).max()
    mode = str(data["mode"])
    before = a[:h, 16].max(initial=0.0)
    shared = (
        pieces[0] == 1
        and not len(data["unknown"])
        and np.all(np.diff(pieces) >= 0)
        and data["spent"] <= data["budget"] + 1.0e-12
        and grip_fraction > 0.98
        and a[:, 14].max() < 1.0
        and a[:, 18].max() < 0.0012
        and a[-1, 13] > 0.165
    )
    if mode == "break":
        success = (
            shared
            and h is not None
            and grip[h]
            and not before
            and len(broken) > 0
            and broken.min() >= time[h]
            and pieces[-1] > 1
            and len(cuts) > 0
            and np.any(out & on_table)
            and np.count_nonzero(on_table) >= 3
            and quiet < 0.002
        )
    else:
        success = (
            shared
            and not len(broken)
            and not on_table.any()
            and not out.any()
            and ((mode == "tap") == (h is not None))
        )
    speed = None
    if h is not None:
        j = max(0, h - round(0.003 * data["hz"]))
        speed = float((a[j, 13] - a[h, 13]) / (time[h] - time[j]))
    return {
        "success": bool(success),
        "first_impact_s": None if h is None else float(time[h]),
        "downward_speed_m_s": speed,
        "peak_mallet_load_N": float(a[:, 3].max()),
        "grip_at_hit": None if h is None else bool(grip[h]),
        "opposed_grip_fraction": float(grip_fraction),
        "max_arm_speed_fraction": float(a[:, 14].max()),
        "max_penetration_mm": float(a[:, 18].max() / M),
        "peak_damage_before_contact": float(before),
        "first_break_s": float(broken.min()) if len(broken) else None,
        "initial_shell_bodies": int(pieces[0]),
        "final_fragments": int(pieces[-1]),
        "fracture_times": len(broken),
        "sections": len(cuts),
        "intersected_faces": int(cuts[:, -1].sum()),
        "new_crack_length_mm": float(cuts[:, 8].sum()),
        "surface_cost_J": float(data["spent"]),
        "available_work_J": float(data["budget"]),
        "max_mass_error_kg": float(data["balance"][0]),
        "max_first_moment_error_kg_m": float(data["balance"][1]),
        "max_inertia_error_kg_m2": float(data["balance"][2]),
        "coins": MONEY,
        "coins_touching_table": int(on_table.sum()),
        "final_centres_outside_original_outline": int(out.sum()),
        "released_beyond_outline": int((out & on_table).sum()),
        "max_coin_drift_last_200ms_mm": float(quiet / M),
        "final_horizontal_span_mm": np.ptp(rel, axis=0).tolist(),
        "other_contacts": data["unknown"].tolist(),
    }
