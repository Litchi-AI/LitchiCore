"""The approved tear keyframes (tools/keyframes.py, K4) as one kinematic shot: eased timing, the right hand holding one
orientation and following the strip's held end, rendered in clay with OVRTX (wide | main).

    uv run --locked --group ovrtx --python 3.12 python -m demos.household.courier_bag.tools.animate \
        --keyframes data/runtime/courier_bag/keyframes.json --out DIR

Timeline (s): hold, approach (hover to the tab), close, lift and fold the tab back, a steady peel along the line
(trapezoidal: eased start and stop, steady between; the held end moves at twice the front's speed), the strip coming
free, the fingers opening where they are and the strip dropping, hold. The bag and strip are the keyframes' posed mesh
(bag_shape), their tear front, peel angle and fold radius interpolated; the right arm by IK per frame, chained, with
the keyframes' fixed orientation. Writes ``anim.npz`` (joints, hand postures, film per frame: the physics run follows
the joint tracks) and ``anim.mp4``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml

from .keyframes import CAMERAS, HELD, PALM_DOWN, PALM_DOWN_OPEN, ROOT, STAND, bag_shape, smooth

FPS = 24.0
# (start, end) of each phase, s
T_HOLD, T_APPROACH, T_CLOSE, T_LIFT, T_PEEL, T_FREE, T_OPEN, T_END = 0.0, 1.0, 2.2, 2.7, 3.7, 9.2, 9.3, 11.0
T_DROP = 0.55     # the let-go strip falls this long (s)
PEEL = dict(s=(0.05, 0.30), phi=150.0, r=(0.012, 0.010))
TAB_PHI = 45.0   # the tab's set at rest (deg)
BEATS = ((0.0, 2.2, "1  the left hand presses the bag; the right hand comes to the tab"),
         (2.2, 3.7, "2  palm-down pinch on the tab, the tab lifted and folded back"),
         (3.7, 9.2, "3  a steady peel along the perforation, left to right"),
         (9.2, 11.0, "4  the strip comes free; the fingers open where they are and it drops"))
SPEED = np.array([2.62, 2.62, 2.62, 2.62, 5.26, 5.26, 5.26])        # FR3 joint speed limits (rad/s)
ACCEL = np.array([10.0, 7.5, 10.0, 12.5, 15.0, 20.0, 20.0])         # FR3 joint acceleration limits (rad/s^2)


def trapezoid(x, blend=0.2):
    """0..1, steady speed in the middle; the speed ramps up and down as a smoothstep over ``blend`` at each end, so
    the acceleration is continuous too (no step)."""
    x = float(np.clip(x, 0.0, 1.0))
    v = 1.0 / (1.0 - blend)

    def ramp(y):  # distance covered over the first y of a ramp: the integral of v * smoothstep(y / blend)
        u = y / blend
        return v * blend * (u ** 3 - 0.5 * u ** 4)

    if x < blend:
        return ramp(x)
    if x > 1.0 - blend:
        return 1.0 - ramp(1.0 - x)
    return 0.5 * v * blend + v * (x - blend)


def min_jerk(t, a, b):
    """0..1 over [a, b], minimum-jerk (10 u^3 - 15 u^4 + 6 u^5): zero speed and acceleration at both ends."""
    u = float(np.clip((t - a) / (b - a), 0.0, 1.0))
    return u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)


def ease(t, a, b):
    return float(smooth((t - a) / (b - a)))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--keyframes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "courier_bag.yaml")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--lift-up", type=float, default=0.04,
                    help="the lift raises the held tab this much more (m) before the peel travels along the line")
    args = ap.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    import warp as wp

    from ..bag import BagSpec, _tet_surface, bag_pattern, hanging_shape, soft_shirt
    from ..choreography import Choreography, pinch_geometry

    wp.init()
    keys = json.loads(args.keyframes.read_text())["keyframes"]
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
    shirt = chor.to_world(shirt_bag).astype(np.float32)
    q_grip = cell.q["left"]["grip"].copy()
    for name, v in PALM_DOWN.items():
        q_grip[kin._hand_qadr[name]] = v
    q_pre = q_grip.copy()
    for name, dv in PALM_DOWN_OPEN.items():
        q_pre[kin._hand_qadr[name]] += dv
    grip, pre, opened = kin.mirror_q(q_grip), kin.mirror_q(q_pre), cell.q["right"]["open"]
    kin.set_dual_arm_q(kin.default_left_q, kin.default_right_q)
    geo = pinch_geometry(kin, chor.solids, "right", grip, cell.q["left"]["open"])
    Rr = Rotation.from_quat(keys[1]["right_tcp"][3:])
    ql = np.array(keys[0]["left_arm_q"])
    q_left_hand = np.array(keys[0]["left_hand_q"])
    v_edge = STAND[0][1] - HELD["origin"][0]
    W, L, Hs = spec.width_m, g["L"], spec.strip_m
    uv, piece = g["uv"], g["piece"]
    strip = piece == 2
    up = np.array([0.0, 0.0, 1.0])
    HOLD = 0.008
    tab = strip & (np.abs(uv[:, 0] - HOLD) < 0.002) & (np.abs(uv[:, 1] - (L + 0.5 * Hs)) < 0.004)

    def torn(s, phi, r):
        film = chor.to_world(bag_shape(spec, g, rest, s, phi, r, v_edge))
        return film, film[tab].mean(axis=0)

    film_tab, P_tab = torn(0.030, TAB_PHI, 0.020)  # the pre-torn tab stands out a little at rest
    film_last, P_last = torn(PEEL["s"][1], PEEL["phi"], PEEL["r"][1])
    # where the let-go strip lands: on the bag where it is over the bag, on the box past it, else on the table
    film_fallen = film_last.copy()
    bag_xy = chor.to_bag(film_last)
    on_bag = (np.abs(bag_xy[:, 0]) < 0.5 * W) & (bag_xy[:, 1] < L + Hs)
    x0, x1, y0, y1, top, _ = STAND[0]
    xy = film_last[:, :2]
    on_box = (xy[:, 0] > x0) & (xy[:, 0] < x1) & (xy[:, 1] > y0) & (xy[:, 1] < y1)
    bag_top = film_last[(piece == 0) & (uv[:, 1] > L - 0.01)][:, 2].max() + 0.003
    past = np.hypot(np.maximum(np.maximum(x0 - xy[:, 0], xy[:, 0] - x1), 0.0),
                    np.maximum(np.maximum(y0 - xy[:, 1], xy[:, 1] - y1), 0.0))  # how far past the box's edge
    drape = np.maximum(top + 0.002 - 1.6 * past, 0.002)  # past the edge it hangs down the side, not in pieces
    floor = np.where(on_bag, bag_top, np.where(on_box, top + 0.002, drape))
    film_fallen[strip, 2] = floor[strip] + 0.004 * np.sin(uv[strip, 0] / 0.03)  # lying, a soft wave
    hover = np.array(keys[0]["right_tcp"][:3]) + Rr.apply(geo["p0"])  # kf1's pinch point (hovering)
    # the hand's path is analytic (straight segments between these points, eased in time), not the posed strip's held
    # end frame by frame: the procedural strip's end steps as its fold snaps between mesh columns, and the hand jittered
    # with it (single frames at up to twice the peel speed). The strip's pose follows its own eased parameters.
    _, P_lift = torn(PEEL["s"][0], PEEL["phi"], PEEL["r"][0])
    P_lift = P_lift + up * args.lift_up  # pulled up off the line first: the first ties open before the hand travels
    print("hand path (mm): hover", np.round(hover * 1000).tolist(), "tab", np.round(P_tab * 1000).tolist(), "lifted",
          np.round(P_lift * 1000).tolist(), "end", np.round(P_last * 1000).tolist(), flush=True)
    n = int(round(T_END * FPS)) + 1
    films, joints, hands, peel, gap = [], [], [], [], []
    qr = np.array(keys[0]["right_arm_q"])
    for f in range(n):
        t = f / FPS
        hand = pre
        if t < T_CLOSE:  # hold, then the approach from the hover onto the tab
            film = film_tab
            P = hover + (P_tab - hover) * min_jerk(t, T_APPROACH, T_CLOSE)
            s = 0.03
        elif t < T_LIFT:  # close on the tab
            film, P, s = film_tab, P_tab, 0.03
            hand = pre + (grip - pre) * ease(t, T_CLOSE, T_LIFT)
        elif t < T_PEEL:  # lift and fold the tab back over the line
            k = min_jerk(t, T_LIFT, T_PEEL)
            s = 0.03 + (PEEL["s"][0] - 0.03) * k
            film, _ = torn(s, TAB_PHI + (PEEL["phi"] - TAB_PHI) * k, 0.020 + (PEEL["r"][0] - 0.020) * k)
            P = P_tab + (P_lift - P_tab) * k
            hand = grip
        elif t < T_FREE:  # the peel along the line
            k = trapezoid((t - T_PEEL) / (T_FREE - T_PEEL))
            s = PEEL["s"][0] + (PEEL["s"][1] - PEEL["s"][0]) * k
            film, _ = torn(s, PEEL["phi"], PEEL["r"][0] + (PEEL["r"][1] - PEEL["r"][0]) * k)
            P = P_lift + (P_last - P_lift) * k
            hand = grip
        else:  # the strip free: the fingers open where they are, the strip drops, the hand eases a little up
            k = float(np.clip((t - T_OPEN - 0.15) / T_DROP, 0.0, 1.0)) ** 2  # falling: accelerating
            film = film_last + (film_fallen - film_last) * k
            P = P_last + up * 0.03 * min_jerk(t, T_OPEN + 0.3, T_OPEN + 1.0)
            s = 0.30
            hand = grip + (opened - grip) * ease(t, T_OPEN, T_OPEN + 0.4)
        if T_LIFT <= t < T_FREE:  # the peeled part of the strip carried onto the hand (1 at the held end, 0 at the front)
            w = np.clip((s - uv[:, 0]) / (s - HOLD), 0.0, 1.0) * strip
            film = film + w[:, None] * (P - film[tab].mean(axis=0))
        tcp = np.r_[P - Rr.apply(geo["p0"]), Rr.as_quat()]
        qr = kin.solve_right_tcp(tcp, qr)
        films.append(film.astype(np.float32))
        if T_CLOSE <= t < T_FREE:  # while it is held
            gap.append(float(np.linalg.norm(film[tab].mean(axis=0) - P)))
        joints.append(np.r_[ql, qr])
        hands.append(hand)
        peel.append(s)
    joints = np.array(joints)
    print(f"the posed strip's held end vs the hand's path while held: up to {max(gap) * 1000:.1f} mm apart", flush=True)
    vel = np.gradient(joints, 1.0 / FPS, axis=0)
    acc = np.gradient(vel, 1.0 / FPS, axis=0)
    lo, hi = np.r_[kin._left_lo, kin._right_lo], np.r_[kin._left_hi, kin._right_hi]
    margin = float(np.min(np.minimum(joints - lo, hi - joints) / (hi - lo)))
    vmax = (np.abs(vel) / np.tile(SPEED, 2)).max()
    amax = (np.abs(acc) / np.tile(ACCEL, 2)).max()
    print(f"frames {n}; joint-limit margin {margin * 100:.0f} %; peak speed {vmax * 100:.0f} % of the limit, "
          f"peak acceleration {amax * 100:.0f} %; largest frame step {np.abs(np.diff(joints, axis=0)).max():.3f} rad",
          flush=True)
    visual, solid = [], []
    for q14, hand in zip(joints, hands):
        kin.set_dual_arm_q(q14[:7], q14[7:])
        kin.set_dual_hand_q(q_left_hand, hand)
        vis = np.zeros((len(chor.parts), 4, 4), np.float32)
        for j, part in enumerate(chor.parts):
            p_, q_ = kin.visual_pose(part)
            vis[j, :3, :3] = Rotation.from_quat(q_).as_matrix()
            vis[j, :3, 3] = p_
            vis[j, 3, 3] = 1.0
        visual.append(vis)
        sq = np.zeros((len(chor.solids), 7), np.float32)
        for k, s_ in enumerate(chor.solids):
            Rm, p_ = kin.solid_pose(s_)
            sq[k, :3], sq[k, 3:] = p_, Rotation.from_matrix(Rm).as_quat()
        solid.append(sq)
    np.savez_compressed(out / "anim.npz", joints=joints, right_hand=np.array(hands), left_hand=q_left_hand,
                        film=np.stack(films), visual=np.stack(visual), solid_q=np.stack(solid), torn=np.array(peel),
                        fps=FPS)
    if args.no_render:
        return 0
    from litchisim.render.ovrtx.stage import render_usd
    from litchisim.render.video import _ffmpeg_executable

    from ..render_ovrtx import compose, write_stage

    record = dict(film=np.stack(films), shirt=np.repeat(shirt[None], n, axis=0), visual=np.stack(visual), fps=FPS,
                  tris=tris, shirt_tris=_tet_surface(tets))
    write_stage(cfg, record, chor.parts, out / "stage.usdc")
    videos = {view: render_usd(out / "stage.usdc", out / f"render_{view}", start=0, end=n - 1, fps=FPS,
                               resolution=(960, 540), samples=args.samples, denoise=True,
                               camera_name=f"{view.capitalize()}Camera") for view in ("wide", "main")}
    compose(videos, out / "anim.mp4", _ffmpeg_executable(None), out / "captions", BEATS,
            main_label="MAIN CAMERA: kinematic animation, no physics (clay)")
    print(out / "anim.mp4", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
