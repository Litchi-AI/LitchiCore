"""Tear-open keyframes, no physics: the bag as a hand-posed mesh, both arms posed by IK, rendered in clay with OVRTX.

    uv run --locked --group ovrtx --python 3.12 python -m demos.household.courier_bag.tools.keyframes --out DIR

Staging (K2): the bag lies front up on a shoebox in front of the workcell, its line along the box's far edge and the
top strip over free air past it; the tab is at the robot's left, so the right hand tears from left to right and mostly
translates. The left hand presses the bag's near half with relaxed fingers. The bag is shaped per keyframe:
- the strip past the box's edge droops a little (stiff PE);
- the strip is torn from the tab end up to the front ``s`` and the torn part folds back over the untorn strip: an arc
  of radius ``r`` over the peel angle ``phi`` (180: flat back over the line), then straight to the fingertips, drawn a
  little outward over the free air;
- the top panel's edge lifts a few millimetres behind the front (the line open); in the last keyframe the strip is off
  and trails from the fingertips back onto the bag;
- the film under the hands is pressed out of them (bag.clear_of_hands), except the end the pads hold.
Right hand: one key pinch (thumb on top, the pads squeezing vertically) with a single orientation for every keyframe,
its reach direction searched once over the whole sequence; the arms by IK chained from keyframe to keyframe, scored
on clearance (2 cm from each other, the box and the table), joint-limit margin (15 %) and joint steps (1 rad).

Writes ``keyframes.json`` (arm and hand joints, TCPs and strip parameters per keyframe, for the animation task),
``kf1..kf5.png`` (wide | main, 1920 x 540) and ``keyframes.png`` (the five main views).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[4]
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

# (label, torn up to s (m from the notch; 0.03 = the die-cut tab), peel angle deg (None: the strip is off), fold
#  radius m, right hand posture, left press point (bag u, v))
KEYFRAMES = (
    ("1  ready", 0.030, 15.0, 0.020, "pre", (-0.06, 0.20)),
    ("2  pinch", 0.050, 150.0, 0.012, "grip", (-0.06, 0.20)),
    ("3  a third torn", 0.120, 148.0, 0.010, "grip", (-0.06, 0.20)),
    ("4  two thirds torn", 0.210, 150.0, 0.010, "grip", (-0.06, 0.20)),
    ("5  done", 0.300, None, 0.0, "grip", (-0.06, 0.20)),
)
LINE_X = float(os.environ.get("KF_LINE_X", "0.48"))  # the line's x (m); the box's far edge 15 mm behind it
BOX_TOP = 0.16    # the shoebox's top (m)
SHIFT_Y = float(os.environ.get("KF_SHIFT_Y", "-0.10"))  # the bag and its box along y (m): 10 cm to the right
HELD = dict(origin=[LINE_X - 0.365, SHIFT_Y, BOX_TOP + 0.0175], u_axis=[0.0, -1.0, 0.0], v_axis=[1.0, 0.0, 0.0])
STAND = [[LINE_X - 0.385, LINE_X - 0.045, SHIFT_Y - 0.17, SHIFT_Y + 0.17, BOX_TOP, BOX_TOP]]  # 4.5 cm overhang
CAMERAS = dict(wide={"position": [1.80, -1.30, 1.05], "target": [0.30, 0.0, 0.20], "focal_length_mm": 30.0},
               main={"position": [LINE_X + 0.62, SHIFT_Y - 0.07, 0.58], "target": [LINE_X - 0.04, SHIFT_Y - 0.07, 0.24],
                     "focal_length_mm": 22.0})
# the right hand's palm-down pinch (left-model joints, mirrored): thumb pad and index pad meet on the strip in an open
# "O" (both curved: thumb IP and index PIP/DIP bent), the thumb pressing up under the strip and the index down on it,
# their squeeze axis along the back of the hand; middle, ring and little fingers loosely curled and a little spread
PALM_DOWN = {"left_thumb_CMC_FE": 1.261, "left_thumb_CMC_AA": -0.349, "left_thumb_MCP_FE": 0.539,
             "left_thumb_MCP_AA": 0.049, "left_thumb_IP": 1.058, "left_index_MCP_FE": 0.965, "left_index_PIP": 1.108,
             "left_index_DIP": 0.681, "left_index_MCP_AA": -0.012,
             "left_middle_MCP_FE": 0.75, "left_middle_PIP": 0.85, "left_middle_DIP": 0.45, "left_middle_MCP_AA": 0.0,
             "left_ring_MCP_FE": 0.85, "left_ring_PIP": 0.9, "left_ring_DIP": 0.5, "left_ring_MCP_AA": 0.12,
             "left_pinky_MCP_FE": 0.95, "left_pinky_PIP": 0.95, "left_pinky_DIP": 0.55, "left_pinky_MCP_AA": 0.25}
PALM_DOWN_OPEN = {"left_thumb_CMC_FE": -0.35, "left_thumb_IP": -0.6, "left_index_PIP": -0.5}  # before it closes
PRESS_FINGERS = [0.0, -1.0, -0.4]   # the left hand's fingers (world): to the right, palm down, the wrist raised
RELAXED = {"MCP_FE": 0.30, "PIP": 0.30, "DIP": 0.20}   # the left fingers, slightly curled
SPREAD = {"index": -0.15, "middle": 0.0, "ring": 0.12, "pinky": 0.25}   # MCP_AA, a little spread
REACHES = [*range(310, 360, 10), *range(0, 30, 10)]   # the right hand's fixed reach direction (deg about z), searched once
MARGIN = 0.15


def smooth(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def curl(a, r, phi):
    """Offset (du, dn) along the torn strip at arc length a from the front, and the tangent (tu, tn) there."""
    a = np.asarray(a, float)
    al = np.minimum(a / r, phi)
    du = np.where(a <= r * phi, -r * np.sin(al), -r * np.sin(phi) - (a - r * phi) * np.cos(phi))
    dn = np.where(a <= r * phi, r * (1 - np.cos(al)), r * (1 - np.cos(phi)) + (a - r * phi) * np.sin(phi))
    return du, dn, -np.cos(al), np.sin(al)


def bag_shape(spec, g, rest, s, phi, r, v_edge):
    """Bag-frame film positions for one keyframe (the bag front up: n is up)."""
    uv, piece = g["uv"], g["piece"]
    W, L = spec.width_m, g["L"]
    q = rest.copy()
    over = np.clip(q[:, 1] - v_edge, 0.0, None)  # the strip past the box's edge droops a little
    q[:, 2] -= 0.004 * (over / 0.035) ** 2
    strip = piece == 2
    p = uv[:, 0]
    top = (piece == 0) & (uv[:, 1] > L - 0.02)
    if phi is None:  # the strip is off (placed by the caller); the panel's edge lifts along the whole line
        q[top, 2] += 0.003 * smooth((uv[top, 1] - (L - 0.02)) / 0.02)
        return q
    torn = strip & (p < s - 1e-9)
    u_f = s - 0.5 * W
    base = np.interp(u_f, *zip(*sorted(zip(q[strip, 0], q[strip, 2]))))
    a = s - p[torn]
    du, dn, _, _ = curl(a, r, np.radians(phi))
    q[torn, 0] = u_f + du
    q[torn, 2] = base + dn
    q[torn, 1] += 0.02 * smooth(a / 0.025)  # drawn a little outward, over the free air
    # a slight natural twist about the ribbon's axis and a soft wave along it, fading in past the fold
    fade = smooth((a - r * np.pi) / 0.03)
    # twisted towards the fingers so its face turns partly to the main camera (outward, +v)
    twist = (-0.9 * smooth((a - r * np.pi) / 0.08) + 0.15 * np.sin(a / 0.05)) * fade
    w = uv[torn, 1] - (L + 0.5 * spec.strip_m)
    q[torn, 1] += w * (np.cos(twist) - 1.0)
    q[torn, 2] += w * np.sin(twist) + 0.002 * np.sin(a / 0.035) * fade
    behind = top & (p < s)
    q[behind, 2] += 0.003 * smooth((uv[behind, 1] - (L - 0.02)) / 0.02) * smooth((s - p[behind]) / 0.02)
    return q


def bezier_arc(P0, P1, P2, P3, c, n=400):
    """Points at arc lengths c along a cubic Bezier (straight on past its end, back past its start)."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    B = (1 - t) ** 3 * P0 + 3 * (1 - t) ** 2 * t * P1 + 3 * (1 - t) * t ** 2 * P2 + t ** 3 * P3
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(B, axis=0), axis=1))]
    t0, t1 = (B[1] - B[0]) / np.linalg.norm(B[1] - B[0]), (B[-1] - B[-2]) / np.linalg.norm(B[-1] - B[-2])
    out = np.stack([np.interp(np.clip(c, 0, arc[-1]), arc, B[:, k]) for k in range(3)], axis=1)
    out += np.minimum(c, 0)[:, None] * t0 + np.maximum(c - arc[-1], 0)[:, None] * t1
    return out


def box_distance(V, box):
    """Distance (m) of points from an axis-aligned box (x0, x1, y0, y1, top z, thickness); 0 inside."""
    x0, x1, y0, y1, top, th = box
    lo, hi = np.array([x0, y0, top - th]), np.array([x1, y1, top])
    d = np.maximum(np.maximum(lo - V, V - hi), 0.0)
    return np.linalg.norm(d, axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "courier_bag.yaml")
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    import warp as wp

    from ..bag import BagSpec, _tet_surface, bag_pattern, clear_of_hands, hanging_shape, soft_shirt
    from ..choreography import Choreography, pinch_geometry, pinch_rotation
    from .previz import hand_rotation
    from .previz_contact import Solids

    wp.init()
    cfg = yaml.safe_load(args.config.read_text())
    cfg["held"] = dict(cfg["held"], **HELD)
    cfg["contact"] = dict(cfg["contact"], stand_box=STAND)
    cfg["render"] = dict(cfg["render"], cameras=CAMERAS)
    spec = BagSpec.from_config(cfg, animation=True)
    chor = Choreography(cfg, spec)
    cell, kin = chor.cell, chor.cell.kin
    g = bag_pattern(spec)
    rest = hanging_shape(spec, g, [])
    tris = np.concatenate([g["tris"][k] for k in ("Bb", "Fb", "Ft")])
    shirt_bag, tets = soft_shirt(spec)
    shirt_tris = _tet_surface(tets)
    v_edge = STAND[0][1] - HELD["origin"][0]
    boxes = STAND + [list(cfg["contact"]["table_box"]) + [0.0, 0.04]]
    hand_solids = chor.solids
    S = Solids(hand_solids)
    pad = [("thumb_elastomer" in s.name or "index_elastomer" in s.name) and s.side == "right" for s in hand_solids]
    q_grip = cell.q["left"]["grip"].copy()
    for name, v in PALM_DOWN.items():
        q_grip[kin._hand_qadr[name]] = v
    q_pre = q_grip.copy()
    for name, dv in PALM_DOWN_OPEN.items():
        q_pre[kin._hand_qadr[name]] += dv
    cell.q["right"]["grip"], cell.q["right"]["pre"] = kin.mirror_q(q_grip), kin.mirror_q(q_pre)
    kin.set_dual_arm_q(kin.default_left_q, kin.default_right_q)
    geo = pinch_geometry(kin, chor.solids, "right", cell.q["right"]["grip"], cell.q["left"]["open"])
    up = np.array([0.0, 0.0, 1.0])
    arm_solids = [s for s in kin.solids() if s.kind in ("hand", "arm")]
    sides = np.array(["left" if "left" in p.name else "right" if "right" in p.name else "x" for p in chor.parts])
    lo = np.r_[kin._left_lo, kin._right_lo]
    hi = np.r_[kin._left_hi, kin._right_hi]

    def pose_solids():
        sq = np.zeros((len(hand_solids), 7))
        for k, s_ in enumerate(hand_solids):
            Rm, p_ = kin.solid_pose(s_)
            sq[k, :3], sq[k, 3:] = p_, Rotation.from_matrix(Rm).as_quat()
        return sq

    def hand_depth(sq, film):
        worst = 0.0
        for k in range(len(hand_solids)):
            if not pad[k]:
                d = S.query(k, Rotation.from_quat(sq[k, 3:]).as_matrix(), sq[k, :3], film)[0]
                d[held_end] = 0.0
                worst = max(worst, float(d.max()))
        return worst

    def support_clearance():
        """The arms' and hands' least distance from the box and the table (the left hand's bag contact aside)."""
        worst = np.inf
        for s_ in arm_solids:
            Rm, p_ = kin.solid_pose(s_)
            V = np.asarray(s_.vertices, float)[::3] @ Rm.T + p_
            for box in boxes:
                worst = min(worst, float(box_distance(V, box).min()))
        return worst

    forearm = [s_ for s_ in kin.solids() if s_.side == "right" and ("link6" in s_.name or "link7" in s_.name
                                                                     or "hand_C_MC" in s_.name or "wrist" in s_.name)]

    def forearm_over_box():
        """How far (m) the right forearm and palm reach in over the box's footprint (0: clear of it by 3 cm)."""
        x0, x1, y0, y1, top, _ = STAND[0]
        worst = 0.0
        for s_ in forearm:
            Rm, p_ = kin.solid_pose(s_)
            V = np.asarray(s_.vertices, float)[::3] @ Rm.T + p_
            inside = np.minimum.reduce([V[:, 0] - (x0 - 0.03), (x1 + 0.03) - V[:, 0], V[:, 1] - (y0 - 0.03),
                                        (y1 + 0.03) - V[:, 1]])
            worst = max(worst, float(inside.max()))
        return worst

    def arm_clearance():
        pts = {}
        for side in ("left", "right"):
            V = []
            for k in np.flatnonzero(sides == side):
                pp, qq = kin.visual_pose(chor.parts[k])
                V.append(Rotation.from_quat(qq).apply(np.asarray(chor.parts[k].vertices[::10], float)) + pp)
            pts[side] = np.concatenate(V)
        return float(cKDTree(pts["right"]).query(pts["left"])[0].min())

    def margin(q14):
        return float(np.min(np.minimum(q14 - lo, hi - q14) / (hi - lo)))

    def solve_near(solve, tcp, prev, default):
        """IK from the previous keyframe's joints; else from nearby seeds, the solution closest to it."""
        try:
            return solve(tcp, prev)
        except RuntimeError:
            pass
        rng = np.random.default_rng(0)
        found = []
        for seed in [default] + [prev + rng.uniform(-0.6, 0.6, 7) for _ in range(8)]:
            try:
                found.append(solve(tcp, seed, max_iterations=300))
            except RuntimeError:
                continue
            if len(found) >= 2:
                break
        if not found:
            raise RuntimeError("unreachable")
        return min(found, key=lambda q: np.abs(q - prev).max())

    def solve_best(solve, tcp, default, half_lo, half_hi, n=24):
        """IK from many seeds: the solution with the widest joint-limit margin (a normal, comfortable pose)."""
        rng = np.random.default_rng(1)
        best = None
        for seed in [default] + [default + rng.uniform(-1.2, 1.2, 7) for _ in range(n)]:
            try:
                q = solve(tcp, np.clip(seed, half_lo, half_hi), max_iterations=300)
            except RuntimeError:
                continue
            m = float(np.min(np.minimum(q - half_lo, half_hi - q) / (half_hi - half_lo)))
            if best is None or m > best[0]:
                best = (m, q)
        if best is None:
            raise RuntimeError("unreachable")
        return best[1]

    # the left hand: relaxed, a little spread, flat on the bag's near half
    q_left_hand = np.asarray(cell.q["left"]["open"], float).copy()
    for f in ("index", "middle", "ring", "pinky"):
        for jn, v in RELAXED.items():
            q_left_hand[kin._hand_qadr[f"left_{f}_{jn}"]] = v
        q_left_hand[kin._hand_qadr[f"left_{f}_MCP_AA"]] = SPREAD[f]
    R_press = hand_rotation(PRESS_FINGERS, [0.0, 0.0, -1.0])
    kin.set_dual_hand_q(q_left_hand, cell.q["right"]["open"])
    tcp0 = kin.left_tcp_pose()
    to_tcp = Rotation.from_quat(tcp0[3:]).inv()
    low = min(float(R_press.apply(to_tcp.apply(np.asarray(s_.vertices, float) @ kin.solid_pose(s_)[0].T
                                               + kin.solid_pose(s_)[1] - tcp0[:3]))[:, 2].min())
              for s_ in hand_solids if s_.side == "left")

    W, L, Hs = spec.width_m, g["L"], spec.strip_m
    uv, piece = g["uv"], g["piece"]
    strip = piece == 2
    d_u, d_v = chor.R.apply([1.0, 0.0, 0.0]), chor.R.apply([0.0, 1.0, 0.0])
    HOLD = 0.008  # the pads hold the strip this far from its tab end
    tab = strip & (np.abs(uv[:, 0] - HOLD) < 0.002) & (np.abs(uv[:, 1] - (L + 0.5 * Hs)) < 0.004)
    held_end = strip & (uv[:, 0] < spec.pretorn_m)  # the tab, in the fingers: left out of the penetration check
    frames = []
    for label, s, phi, r, rh, (pu, pv) in KEYFRAMES:
        film_bag = bag_shape(spec, g, rest, s, phi, r, v_edge)
        film = chor.to_world(film_bag)
        if phi is None:  # the strip off: held at its tab end past the line's end, trailing back onto the bag
            top_z = film[(piece != 2) & (uv[:, 1] > L - 0.01)][:, 2].max() + 0.004
            end = chor.to_world(np.array([[0.5 * W, L + 0.5 * Hs, 0.0]]))[0]
            Hp = np.r_[end[:2], top_z] + d_u * 0.04 + d_v * 0.015 + up * 0.07
            G = np.r_[end[:2], top_z] - d_u * 0.10 + d_v * 0.01
            C1 = Hp - d_u * 0.06 - up * 0.01
            c = uv[strip, 0] - HOLD
            twist = -0.9 * (1.0 - smooth(c / 0.10)) + 0.25 * np.sin(np.pi * np.clip(c / 0.25, 0.0, 1.0))
            w = uv[strip, 1] - (L + 0.5 * Hs)
            film[strip] = bezier_arc(Hp, C1, G + d_u * 0.06, G, c) + np.outer(w * np.cos(twist), d_v) \
                + np.outer(w * np.sin(twist) + 0.002 * np.sin(c / 0.04), up)
            P = Hp
        else:
            P = film[tab].mean(axis=0)
        if rh == "pre":
            P = P + up * 0.03
        near = (piece == 0) & (np.linalg.norm(film_bag[:, :2] - [pu, pv], axis=1) < 0.015)
        tcp_l = np.r_[film[near].mean(axis=0) + up * (-0.003 - low), R_press.as_quat()]
        frames.append(dict(film=film, P=P, tcp_l=tcp_l))
    ql = solve_best(kin.solve_left_tcp, frames[0]["tcp_l"], kin.default_left_q, kin._left_lo, kin._left_hi)
    for fr in frames:
        ql = solve_near(kin.solve_left_tcp, fr["tcp_l"], ql, kin.default_left_q)
        fr["ql"] = ql.copy()

    def chain(theta):
        """Every keyframe with one right-hand orientation (reach direction theta): cost and poses."""
        edge = np.array([np.cos(np.radians(theta)), np.sin(np.radians(theta)), 0.0])
        Rr = pinch_rotation(geo, up, edge)  # thumb under, index on top: the squeeze axis up, the palm down
        if Rr.apply([1.0, 0.0, 0.0])[2] > -0.7:  # not palm down
            return np.inf, None
        q = kin.default_right_q.copy()
        cost, poses = 0.0, []
        for k, (fr, key) in enumerate(zip(frames, KEYFRAMES)):
            P = fr["P"] + (np.array([0.0, -0.03, 0.01]) if key[4] == "pre" else 0.0)  # just to the right, above
            tcp = np.r_[P - Rr.apply(geo["p0"]), Rr.as_quat()]
            try:
                q_new = solve_best(kin.solve_right_tcp, tcp, q, kin._right_lo, kin._right_hi, n=12) if k == 0 else \
                    solve_near(kin.solve_right_tcp, tcp, q, kin.default_right_q)
            except RuntimeError:
                return np.inf, None
            step = float(np.abs(q_new - q).max()) if k else 0.0
            kin.set_dual_arm_q(fr["ql"], q_new)
            kin.set_dual_hand_q(q_left_hand, cell.q["right"][key[4]])
            pen = hand_depth(pose_solids(), fr["film"])
            gap = min(arm_clearance(), support_clearance())
            m = margin(np.r_[fr["ql"], q_new])
            over = forearm_over_box() if k < 2 else 0.0  # kf1-2: the forearm off the box, the pinch in view
            cost += pen * 1e3 + max(0.0, 0.02 - gap) * 500 + max(0.0, MARGIN - m) * 400 + 3.0 * max(0.0, step - 1.0) \
                + 0.2 * step + 1000 * over
            poses.append((q_new, tcp))
            q = q_new
        return cost, poses

    results = []
    for theta in REACHES:
        c_, p_ = chain(theta)
        results.append((c_, theta, p_))
        print(f"reach {theta:3d} deg: cost {c_:.2f}", flush=True)
    cost, theta, right = min(results, key=lambda x: x[0])
    if right is None:
        raise RuntimeError("no reach direction reaches every keyframe")
    print("chosen reach", theta, "deg, cost", round(cost, 2), flush=True)
    films, shirts, visuals, keys = [], [], [], []
    for k, (fr, (label, s, phi, r, rh, (pu, pv)), (qr, tcp_r)) in enumerate(zip(frames, KEYFRAMES, right)):
        ql, film = fr["ql"], fr["film"]
        kin.set_dual_arm_q(ql, qr)
        kin.set_dual_hand_q(q_left_hand, cell.q["right"][rh])
        sq = pose_solids()
        chor.solid_q[0] = sq.astype(np.float32)
        held = strip & (uv[:, 0] < spec.pretorn_m)
        free = ~held if rh == "grip" else np.ones(len(film), bool)
        try:
            film[free] = clear_of_hands(chor, film, tris, 0.0005)[free]
        except RuntimeError as err:
            print(label, "film still inside a hand:", err)
        shirt = chor.to_world(shirt_bag)
        vis = np.zeros((len(chor.parts), 4, 4), np.float32)
        for j, part in enumerate(chor.parts):
            p_, q_ = kin.visual_pose(part)
            vis[j, :3, :3] = Rotation.from_quat(q_).as_matrix()
            vis[j, :3, 3] = p_
            vis[j, 3, 3] = 1.0
        m = margin(np.r_[ql, qr])
        dq = None if not keys else float(np.abs(np.r_[ql, qr] - np.r_[keys[-1]["left_arm_q"],
                                                                       keys[-1]["right_arm_q"]]).max())
        who = []
        for k2 in range(len(hand_solids)):
            if not pad[k2]:
                d2 = S.query(k2, Rotation.from_quat(sq[k2, 3:]).as_matrix(), sq[k2, :3], film)[0]
                d2[held_end] = 0.0
                if d2.max() > 1e-3:
                    who.append((hand_solids[k2].name.split("/")[-1][:18], round(float(d2.max()) * 1e3, 1),
                                np.bincount(piece[d2 > 1e-3], minlength=3).tolist()))
        for s_ in arm_solids:
            Rm, p_ = kin.solid_pose(s_)
            V = np.asarray(s_.vertices, float)[::3] @ Rm.T + p_
            dmin = min(float(box_distance(V, b).min()) for b in boxes)
            if dmin < 0.02:
                who.append((s_.name.split("/")[-1][:18], "support", round(dmin * 1e3)))
        print("   ", who)
        print(f"   forearm in over the box by {forearm_over_box() * 1e3:.0f} mm (3 cm margin included)")
        print(f"{label}: non-pad hand/film {hand_depth(sq, film) * 1e3:.2f} mm, arms/supports "
              f"{support_clearance() * 1e3:.0f} mm, arm/arm {arm_clearance() * 1e3:.0f} mm, limit margin "
              f"{m * 100:.0f} %, max joint step {dq}", flush=True)
        keys.append(dict(label=label, torn_m=s, peel_deg=phi, fold_radius_m=r, right_hand=rh, press_bag_uv=[pu, pv],
                         reach_deg=theta, left_arm_q=ql.tolist(), right_arm_q=qr.tolist(),
                         left_hand_q=q_left_hand.tolist(), right_hand_q=np.asarray(cell.q["right"][rh]).tolist(),
                         left_tcp=fr["tcp_l"].tolist(), right_tcp=tcp_r.tolist(), limit_margin=m))
        films.append(film.astype(np.float32))
        shirts.append(shirt.astype(np.float32))
        visuals.append(vis)
    (out / "keyframes.json").write_text(json.dumps(dict(keyframes=keys, staging=dict(held=HELD, stand=STAND),
                                                        note=__doc__.split("\n")[0]), indent=1))
    np.savez_compressed(out / "posed.npz", film=np.stack(films), shirt=np.stack(shirts), visual=np.stack(visuals))
    print("posed", flush=True)
    if args.no_render:
        return 0
    from litchisim.render.ovrtx.stage import render_usd

    from ..render_ovrtx import write_stage

    record = dict(film=np.stack(films), shirt=np.stack(shirts), visual=np.stack(visuals), fps=24.0, tris=tris,
                  shirt_tris=shirt_tris)
    n = write_stage(cfg, record, chor.parts, out / "stage.usdc")
    for view in ("wide", "main"):
        video = render_usd(out / "stage.usdc", out / f"render_{view}", start=0, end=n - 1, fps=24.0,
                           resolution=(960, 540), samples=args.samples, denoise=True,
                           camera_name=f"{view.capitalize()}Camera")
        for k in range(n):
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(video), "-vf", f"select=eq(n\\,{k})",
                            "-vframes", "1", str(out / f"{view}_{k + 1}.png")], check=True)
    from PIL import Image, ImageDraw, ImageFont

    font = ImageFont.truetype(FONT, 28)

    def labelled(img, text):
        d = ImageDraw.Draw(img)
        x0, y0, x1, y1 = d.textbbox((16, 12), text, font=font)
        d.rectangle((x0 - 8, y0 - 6, x1 + 8, y1 + 6), fill=(0, 0, 0))
        d.text((16, 12), text, font=font, fill=(255, 255, 255))
        return img

    mains = []
    for k, key in enumerate(keys):
        w, m = Image.open(out / f"wide_{k + 1}.png").convert("RGB"), Image.open(out / f"main_{k + 1}.png").convert("RGB")
        sheet = Image.new("RGB", (1920, 540))
        sheet.paste(w, (0, 0))
        sheet.paste(m, (960, 0))
        labelled(sheet, key["label"]).save(out / f"kf{k + 1}.png")
        mains.append(labelled(m.copy(), key["label"]))
    grid = Image.new("RGB", (1920, 540 * 3), (24, 24, 24))
    for k, m in enumerate(mains):
        grid.paste(m, ((k % 2) * 960, (k // 2) * 540))
    grid.save(out / "keyframes.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
