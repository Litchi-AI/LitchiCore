"""The animated tear (tools/animate.py) with physics: the robot replays the animation's joint tracks (prescribed);
the bag, the strip and its ties, the T-shirt, the left-hand press and the pinch are simulated (bag.BagSimulation).

    uv run --locked --group ovrtx --python 3.12 python -m demos.household.courier_bag.tools.physics_anim \
        --anim data/runtime/courier_bag/anim.npz --out DIR [--frames N] [--no-render | --render-only]

(``--render-only`` renders DIR's record.npz and simulation.json from an earlier run of the same code.)

Film model for this shot (``shot.defaults``): a 5 mm mesh (ties every 2-3 cells, each standing for the perforations along its
share of the line: peak and energy scaled with the spacing), no bending damping, the hinge constant 1.8 D L / A
(calibrated on clamped cantilevers: 0.9-1.24 of beam theory, tasks/A1), 32 VBD iterations, air drag on every film
triangle's normal velocity (0.5 rho C_d = 0.9 kg/m^3: rho 1.2, C_d 1.5, plus a 0.05 N s/m^3 linear part; a free
90 um sheet falls at 0.9 m/s) and a numerical-minimum velocity damping (0.02 % per substep); the T-shirt a damped
folded-cotton block (E 20 kPa, damping 0.05 s). The hands are the Sharpa collision meshes posed from the animation every
substep; the pinch and the press are contact with Coulomb friction (mu 1.0).

Changes to the animation's robot (all small, capped): the left hand presses lower and nearer the line; the right hand
measures the real tab before and during the approach and offsets its track by the difference (LOOK_*); it drifts 3 cm
outside the tab, comes down there to the pinch height and slides in level, the index about 9 mm over the tab and the
opened thumb as far under it (SLIDE, DOWN_T, AIM_DZ: a capture range of several mm either way); the thumb closes up,
lifting the tab onto the index, until the film's normal force on the fingers reaches HOLD_N; it runs its peel 8 cm
further along the same line and profile
(PEEL_EXTRA) because the real tear front lags the animation's, and lets go by dropping its thumb from under the tab
before the other fingers open (RELEASE_T: opening them all at once flicked the strip up with the index).
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import numpy as np
import yaml

from scipy.spatial.transform import Rotation

from .animate import T_FREE, T_PEEL, trapezoid
from .keyframes import CAMERAS, HELD, LINE_X, ROOT, STAND

# the box's far edge at the line: the bag body lies fully on the box and only the strip laminate (and the die-cut tab
# at its left end) overhangs, in free air (with the keyframes' 4.5 cm the thin body film drooped over the edge and
# the thumb hooked its top edge under the tab)
BOX = [[STAND[0][0], LINE_X - float(os.environ.get("A2_BOX_BACK", "0.002")), *STAND[0][2:]]]
# a riser on the table against the box, under the strip only (past the line, clear of the bag body): the sealed top (the
# line and the strip) lies at the bag's mid-plane, 1.7 cm above the box, and the perforation is a weak hinge, so
# unsupported the strip folds down at the line (as a real one does); on the riser the strip lies flat and only the
# die-cut tab projects past its edge, about 3.5 cm (with 5 cm it hung in a soft droop that snapped down unpredictably
# as the hand came in). (A notebook on the box here instead overlapped the bag's lower panel.)
NOTE_EDGE = float(os.environ.get("A2_NOTE_EDGE", "0.022"))   # the riser's far edge past the line (m)
NOTE_TOP = STAND[0][4] + 0.016
BOX.append([LINE_X + 0.002, LINE_X + NOTE_EDGE, STAND[0][2] + 0.03, STAND[0][3] - 0.03, NOTE_TOP, NOTE_TOP])
LOOK_S = 1.3          # when the robot first measures the real tab (before the approach): the right track is offset by it
LOOK_AGAIN = (1.6, 1.85)   # and looks again as it comes in, before it reaches the tab
LOOK_AGAIN_S = 0.35        # each later correction blended in over this long (s, smoothstep: C1)
LOOK_BLEND = (1.3, 2.1)   # the offset blended in over the approach (s), then held
LOOK_MAX = 0.025      # at most this much (m): a correction, not a re-plan
# the pinch closes (the thumb up under the tab, onto the index over it) until the film's normal force on the fingers
# reaches this (N), then holds that posture
HOLD_N = float(os.environ.get("A3_HOLD_N", "10.0"))
LOOK_AVG = 6          # each look takes the tab's mean place over this many frames (it sways a little)
# the approach comes in from outside the tab: the hand drifts this much outward (world m; z optional: lower, then up
# under the tab), comes down outside it (DOWN_T), then slides in level, the opened thumb under the tab and the index
# over it
SLIDE = np.array([float(v) for v in os.environ.get("A2_SLIDE", "0.03,0,0").split(",")])
SLIDE_T = (1.0, 1.5, 1.75, 2.1)    # out over [0], [1]; held; back in over [2], [3] (s)
SLIDE_UP_T = (2.0, 2.35)            # then up to the tab's height, the thumb lifting under it, as the index closes
# the peel's length: the real tear front lags the animation's by a few centimetres, so the hand's peel runs this much
# (m) further along the same straight line, on the animation's own eased profile (no separate ramp at the end)
PEEL_EXTRA = float(os.environ.get("A2_PEEL_EXTRA", "0.08"))
# the let-go: the thumb drops from under the tab over [0], [1] (the strip falls off it), the hand opens as animated
# over [2], [3] (s)
RELEASE_T = (9.3, 9.5, 10.0, 10.5)
# the left press: a firm palm (about 20-30 N of contact) where the tear starts, the fingers on the body just behind the
# line beside the tab end (a person pins the bag next to where they start), so the first pull loads the first ties
# and not the corner: the hand moved by PRESS_SHIFT (m, world x/y) from the keyframes' place and set PRESS_DEPTH lower
# than the keyframes' posed (unsettled) bag
PRESS_SHIFT = tuple(float(v) for v in os.environ.get("A2_PRESS_SHIFT", "0.105,0.15").split(","))
PRESS_DEPTH = float(os.environ.get("A2_PRESS_DEPTH", "0.018"))

# Legacy tuning variables apply only to preset defaults. Explicit YAML
# fields (including the runner's --set changes) always take precedence.
_TUNING = {
    "A3_TIE_PEAK": ("tie", "tie_peak_n"),
    "A5_ITERS": ("solver", "iterations"),
    "A5_SPRING_KD": ("film", "spring_kd_n_s_m"),
    "A5_KEEP": ("film", "shot_keep"),
    "A5_AIR": ("film", "air_drag_kg_m3"),
    "A5_AIR_LIN": ("film", "air_drag_linear_n_s_m3"),
    "A5_SHIRT_DAMP": ("shirt", "shirt_damping"),
    "A5_SHIRT_E": ("shirt", "shirt_young_pa"),
}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--anim", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--config", type=Path, default=ROOT / "configs" / "courier_bag.yaml")
    ap.add_argument("--frames", type=int)
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--render-only", action="store_true", help="render the record already in --out")
    args = ap.parse_args(argv)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(args.config.read_text())
    if args.render_only:
        from ..bag import BagSpec
        from ..choreography import Choreography

        anim = np.load(args.anim)
        shot_cfg = shot_config(cfg, anim)
        chor = Choreography(shot_cfg, BagSpec.from_config(shot_cfg))
        render(shot_cfg, dict(np.load(out / "record.npz")), chor.parts,
               json.loads((out / "simulation.json").read_text()), out, float(anim["fps"]), args.samples)
        return 0
    shot = make_shot(args.anim, cfg, args.frames)
    started = time.time()
    import warp as wp

    while shot.sim.frame < 0:
        shot.preroll()
    wp.synchronize_device(shot.sim.device)
    print(f"preroll {time.time() - started:.0f} s; press/pads/right rest {shot.sim.held()}", flush=True)
    for f in range(shot.n):
        if not shot.advance(f):
            break
    rec, summary = shot.record()
    np.savez_compressed(out / "record.npz", **rec)
    (out / "simulation.json").write_text(json.dumps(summary, indent=1))
    print("summary", summary, flush=True)
    if not args.no_render:
        render(shot.cfg, rec, shot.chor.parts, summary, out, shot.fps, args.samples)
    return 0


def active_physics_env_vars() -> dict[str, str]:
    return {k: v for k, v in sorted(os.environ.items()) if k.startswith(("A2_", "A3_", "A5_"))}


def shot_config(cfg: dict, anim) -> dict:
    """Resolve the shot once, with explicit physics settings above preset defaults."""
    import copy

    cfg = copy.deepcopy(cfg)
    fps = float(anim["fps"])
    n_anim = len(anim["joints"])
    cfg["held"] = dict(cfg["held"], **HELD)
    cfg["render"] = dict(cfg["render"], cameras=CAMERAS)
    defaults = copy.deepcopy((cfg.get("shot") or {}).get("defaults", {}))
    for name, (section, key) in _TUNING.items():
        if name in os.environ and key not in (cfg.get(section) or {}):
            value = (int if key == "iterations" else float)(os.environ[name])
            defaults.setdefault(section, {})[key] = value
            if key == "tie_peak_n":
                defaults["tie"]["tie_energy_j"] = value * 0.003
    for section, settings in defaults.items():
        cfg[section] = settings | (cfg.get(section) or {})
    cfg.setdefault("contact", {}).setdefault("stand_box", BOX)
    duration = (n_anim - 1) / fps
    cfg["timing"] = dict(cfg["timing"], duration=duration, look={})
    cfg["sim"] = dict(cfg.get("sim") or {}, duration=duration)
    return cfg


# The thumb pad clears the index link by 1.2 mm at this angle below the
# recorded grip. The film and elastomer contact margins still overlap.
MIN_THUMB_OPEN_RAD = 0.06424
DEFAULT_PINCH = 1.0 - MIN_THUMB_OPEN_RAD / 0.55


def _pinch_limit(opening):
    if not np.isfinite(opening) or opening <= MIN_THUMB_OPEN_RAD:
        raise ValueError("A2_THUMB_OPEN must open the thumb by more than 0.06424 rad below the grip")
    return 1.0 - MIN_THUMB_OPEN_RAD / opening


def _pinch_profile(closing, fps):
    """Ease through the last part of the pinch before the 3 s force-latch window closes."""
    first = int(np.argmax(closing >= 0.86))
    last = int(round(3.0 * fps)) - 1
    if first <= 0 or first >= last:
        return np.minimum(closing, DEFAULT_PINCH)
    u = np.clip((np.arange(len(closing)) - first) / (last - first), 0.0, 1.0)
    blend = u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)
    start = min(closing[first], DEFAULT_PINCH)
    return np.minimum(closing, start + (DEFAULT_PINCH - start) * blend)


def make_shot(anim_path, cfg: dict, frames: int | None = None):
    """The approved tear on the animation (``anim_path``: animate.py's anim.npz) with physics, frame by frame:
    ``preroll()`` until ``sim.frame`` reaches 0, ``advance(f)`` for each shot frame (records it, looks, holds, steps;
    finite-state checks at display or record), ``record()`` -> (record dict, summary)."""
    from types import SimpleNamespace

    import warp as wp

    from ..bag import BagSimulation, BagSpec
    from ..choreography import Choreography

    wp.init()
    device = wp.get_device((cfg.get("sim") or {}).get("device"))
    if not device.is_cuda:
        raise ValueError("courier-bag with shot requires a CUDA device")
    anim = np.load(anim_path)
    fps = float(anim["fps"])
    n_anim = len(anim["joints"])
    base = cfg
    cfg = shot_config(cfg, anim)
    spec = BagSpec.from_config(cfg)
    chor = Choreography(cfg, spec)
    P = chor.preroll
    n = min(chor.n, n_anim) if frames is None else min(frames, chor.n, n_anim)
    # Hold the first animation frame during preroll except for the left-hand approach below.
    rows = np.r_[np.zeros(P, int), np.arange(chor.n)].clip(0, n_anim - 1)
    joints = anim["joints"].copy()
    kin = chor.cell.kin
    # before the pinch the right hand holds its index as in the grip and opens its thumb downward (the animation opens
    # the thumb back and the index sideways, which brought both in at the tab's height): the index pad slides in over
    # the tab, the thumb pad under it, and the thumb closes up onto the index with the tab between
    right_hand = anim["right_hand"].copy()
    grip_a, pre_a = right_hand[int(round(3.0 * fps))].copy(), right_hand[0].copy()
    pre_p = grip_a.copy()
    import mujoco
    for name, dv in (("right_thumb_MCP_FE", float(os.environ.get("A2_THUMB_OPEN", "-0.55"))),):
        j = mujoco.mj_name2id(kin.right_hand, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo_, hi_ = kin.right_hand.jnt_range[j]
        pre_p[kin._right_hand_qadr[name]] = np.clip(pre_p[kin._right_hand_qadr[name]] + dv, lo_, hi_)
        print(f"{name}: grip {grip_a[kin._right_hand_qadr[name]]:.2f}, open {pre_p[kin._right_hand_qadr[name]]:.2f} "
              f"(range {lo_:.2f}..{hi_:.2f})", flush=True)
    span = grip_a - pre_a
    open_a = anim["right_hand"][-1].copy()
    anim_hand = anim["right_hand"]
    # how far the animation has closed the hand, per frame (0 open .. 1 the grip), up to the release
    closing = np.array([float(np.clip(np.dot(q_ - pre_a, span) / max(np.dot(span, span), 1e-12), 0.0, 1.0))
                        for q_ in anim_hand])
    # Scale the same approach curve to the actual, joint-limited thumb travel.
    thumb = kin._right_hand_qadr["right_thumb_MCP_FE"]
    limit = _pinch_limit(grip_a[thumb] - pre_p[thumb])
    closing = _pinch_profile(closing, fps) * (limit / DEFAULT_PINCH)

    def build_hand(k_hold=1.0):
        """The right hand's posture per frame: closing as animated but no further than ``k_hold`` (where the pads
        held the tab), the thumb dropped from that posture at the let-go."""
        k_hold = min(k_hold, limit)
        h = anim_hand.copy()
        held_q = pre_p + k_hold * (grip_a - pre_p)
        for f in range(n_anim):
            t = f / fps
            if t >= RELEASE_T[0]:  # the let-go
                x0 = float(np.clip((t - RELEASE_T[0]) / (RELEASE_T[1] - RELEASE_T[0]), 0.0, 1.0))
                x1 = float(np.clip((t - RELEASE_T[2]) / (RELEASE_T[3] - RELEASE_T[2]), 0.0, 1.0))
                thumb_down = held_q + x0 * x0 * (3 - 2 * x0) * (pre_p - held_q)
                h[f] = thumb_down + x1 * x1 * (3 - 2 * x1) * (open_a - thumb_down)
            elif closing[f] > 0.0 or t >= 3.0:
                h[f] = pre_p + min(closing[f] if t < 3.0 else 1.0, k_hold) * (grip_a - pre_p)
            else:  # the animation's open hand while it hovers, the thumb turned down as it drifts out (SLIDE_T)
                x = float(np.clip((t - SLIDE_T[0]) / (SLIDE_T[1] - SLIDE_T[0]), 0.0, 1.0))
                h[f] = pre_a + x * x * (3 - 2 * x) * (pre_p - pre_a)
        return h

    right_hand = build_hand()
    kin.set_dual_arm_q(joints[0, :7], joints[0, 7:])
    tcp_l = kin.left_tcp_pose()
    tcp_l[:3] += [PRESS_SHIFT[0], PRESS_SHIFT[1], -PRESS_DEPTH]
    ql = kin.solve_left_tcp(tcp_l, joints[0, :7])
    lo, hi = kin._left_lo, kin._left_hi
    print(f"left press at {np.round(tcp_l[:3] * 1000).tolist()} mm (TCP); joint-limit margin "
          f"{float(np.min(np.minimum(ql - lo, hi - ql) / (hi - lo))) * 100:.0f} %", flush=True)
    joints[:, :7] = ql
    def sm(x):  # minimum-jerk blend: zero speed and acceleration at both ends (C2)
        x = float(np.clip(x, 0.0, 1.0))
        return x ** 3 * (10.0 - 15.0 * x + 6.0 * x * x)

    # Start above the film so initial vertex projection cannot trap an edge across a finger.
    # Press during preroll, leaving the recorded arm and its final target unchanged.
    start = min(P // 4, spec.weightless_frames)
    end = min(P, start + int(round(2.0 * fps)))
    chor.joints[:] = joints[rows]
    for i in range(end - 1, -1, -1):
        approach = tcp_l.copy()
        approach[2] += 0.04 * (1.0 - sm((i - start) / (end - start)))
        chor.joints[i, :7] = kin.solve_left_tcp(approach, chor.joints[i + 1, :7])
    for i, f in enumerate(rows):
        kin.set_dual_arm_q(chor.joints[i, :7], chor.joints[i, 7:])
        kin.set_dual_hand_q(anim["left_hand"], right_hand[f])
        for k, solid in enumerate(chor.solids):
            Rm, p_ = kin.solid_pose(solid)
            chor.solid_q[i, k, :3] = p_
            chor.solid_q[i, k, 3:] = Rotation.from_matrix(Rm).as_quat()
        for k, part in enumerate(chor.parts):
            p_, q_ = kin.visual_pose(part)
            chor.visual[i, k, :3, :3] = Rotation.from_quat(q_).as_matrix()
            chor.visual[i, k, :3, 3] = p_
            chor.visual[i, k, 3, 3] = 1.0
    sim = BagSimulation(spec, chor, device=device)
    g = sim.pattern
    uv, piece = g["uv"], g["piece"]
    # the index pad comes in this far above the tab's middle (the thumb, opened, about as far below it): a capture range
    # of several mm either way, the thumb lifting the tab onto the index as it closes
    AIM_DZ = float(os.environ.get("A2_AIM_DZ", "0.011"))
    AIM_V = float(os.environ.get("A2_AIM_V", "0.048"))  # the pinch aims at the die-cut tab's outer part, this far
    # past the line, in free air (clear of the bag's edge)
    held_tab = (piece == 2) & (np.hypot(uv[:, 0] - 0.008, uv[:, 1] - (g["L"] + AIM_V)) < spec.fine_m)
    from ..bag import bag_pattern

    reference = BagSpec.from_config(base, animation=True)
    fine = bag_pattern(reference)
    reference_film = anim["film"]
    if len(fine["piece"]) != reference_film.shape[1]:
        raise ValueError("The storyboard mesh must match the recorded animation")
    fine_tab = (fine["piece"] == 2) & (np.abs(fine["uv"][:, 0] - 0.008) < 0.002) & \
        (np.abs(fine["uv"][:, 1] - (fine["L"] + 0.5 * reference.strip_m)) < 0.004)  # where the animation pinches
    anim_tab = reference_film[int(round(2.2 * fps)), fine_tab].mean(axis=0)  # the animation's tab where it pinches
    tcps = []
    targets = np.empty((n_anim, 7))
    for f in range(n_anim):
        kin.set_dual_arm_q(joints[f, :7], joints[f, 7:])
        tcps.append(kin.right_tcp_pose())
        data, link = kin.carrier_data, kin.right_link8_id
        targets[f, :3] = data.xpos[link]
        targets[f, 3:] = Rotation.from_matrix(data.xmat[link].reshape(3, 3)).as_quat()
    tcps = np.array(tcps)
    T_DOWN = 2.2   # the animation's approach ends here (it comes down until then): the hand comes down to that height
    DOWN_T = (1.5, 1.8)   # once outside the tab (SLIDE_T), then slides in level
    f_down = int(round(T_DOWN * fps))
    a, b = (int(round(t * fps)) for t in (3.7, 9.2))
    peel_dir = (tcps[b, :3] - tcps[a, :3]) / np.linalg.norm(tcps[b, :3] - tcps[a, :3])
    print(f"peel direction {np.round(peel_dir, 2).tolist()}; carried on by {PEEL_EXTRA * 100:.0f} cm", flush=True)

    # Prescribed part of the approach, slide, and peel. Live tab offsets and
    # force-dependent hand commands are selected on the device.
    from ..device import DeviceShot

    look_frames = [int(round(t * fps)) for t in (LOOK_S, *LOOK_AGAIN)]
    blend = np.zeros((n_anim, 3))
    moving = np.zeros(n_anim, np.int32)
    a0, a1 = (int(round(t * fps)) for t in LOOK_BLEND)
    for f in range(n_anim):
        blend[f, 0] = sm((f - a0) / max(a1 - a0, 1))
        for k, fk in enumerate(look_frames[1:], 1):
            blend[f, k] = sm((f - fk) / (LOOK_AGAIN_S * fps))
        t = f / fps
        out_ = sm((t - SLIDE_T[0]) / (SLIDE_T[1] - SLIDE_T[0]))
        slide = out_ * (1.0 - sm((t - SLIDE_T[2]) / (SLIDE_T[3] - SLIDE_T[2])))
        down = out_ * (1.0 - sm((t - SLIDE_UP_T[0]) / (SLIDE_UP_T[1] - SLIDE_UP_T[0])))
        tcp = tcps[f].copy()
        if t < T_DOWN:  # down to the closing height while outside the tab, then in level
            tcp[2] += sm((t - DOWN_T[0]) / (DOWN_T[1] - DOWN_T[0])) * (tcps[f_down, 2] - tcps[f, 2])
        extra = PEEL_EXTRA * trapezoid((t - T_PEEL) / (T_FREE - T_PEEL))
        tcp[:3] += SLIDE * np.array([slide, slide, down]) + peel_dir * extra
        slide = max(slide, down, extra, 1.0 if SLIDE_T[0] <= t < T_DOWN else 0.0)
        targets[f, :3] += tcp[:3] - tcps[f, :3]
        moving[f] = slide > 0.0
    if chor.n != n_anim - 1:
        raise ValueError("courier-bag animation length differs from the workcell track")
    controller = DeviceShot(sim, n, anim["left_hand"], closing, build_hand, targets[:-1], moving[:-1], look_frames, blend[:-1],
                            np.flatnonzero(held_tab) + sim.film0, anim_tab - [0.0, 0.0, AIM_DZ],
                            LOOK_MAX, LOOK_AVG, HOLD_N)
    print("model", sim.info, flush=True)

    def record():
        film, shirt, damage, held, hold = controller.trace()
        kin_q = chor.joints[P:P + len(film), 7:]
        sim.timings()
        g = sim.pattern
        # Each surface channel groups the left hand, right pads and rest of the right hand.
        # held stores the rounded full-surface readings used by the controller.
        rec = dict(film=film, shirt=shirt, damage=damage, held=held,
                   surface_normal_n=controller.surface_normal_n.numpy()[:len(film)],
                   surface_count=controller.surface_count.numpy()[:len(film)],
                   surface_reaction_n=controller.surface_reaction_n.numpy()[:len(film)],
                   tris=np.concatenate([g["tris"][k] for k in ("Bb", "Fb", "Ft")]), shirt_tris=sim.shirt_tris,
                   uv=g["uv"], piece=g["piece"], ties=g["ties"], tie_cols=g["tie_cols"], tie_layer=g["tie_layer"],
                   broke_t=sim.broke_t.numpy(), broke_step=sim.broke_step.numpy(), visual=chor.visual[P:P + len(film)],
                   solid_q=chor.solid_q[P:P + len(film)], fps=fps)
        bt = rec["broke_t"]
        done = bt >= 0
        order = np.argsort(bt[done])
        rlo, rhi = kin._right_lo, kin._right_hi
        right_margin = float(np.min(np.minimum(kin_q - rlo, rhi - kin_q) / (rhi - rlo)))
        summary = dict(physics=asdict(spec), hold=None if hold is None else [hold[0], round(float(hold[1]), 2)],
                       right_joint_margin=round(right_margin, 3), frames=len(film), ties=int(len(bt)),
                       broken=int(done.sum()), preroll_broken=sim.preroll_broken, out_of_order=sim.tie_order(),
                       ms_per_frame=float(np.mean(sim.ms_per_frame)) if sim.ms_per_frame else None,
                       first_breaks=[(round(float(t), 2), int(c)) for t, c in zip(bt[done][order][:10],
                                                                                   g["tie_cols"][done][order][:10])])
        return rec, summary

    return SimpleNamespace(sim=sim, chor=chor, spec=spec, cfg=cfg, fps=fps, n=n, preroll=sim.preroll_step,
                           advance=controller.advance, record=record, controller=controller)


def render(cfg, rec, parts, summary, out, fps, samples):
    """Clay OVRTX render of a record (wide | main) with an honest caption: physics.mp4."""
    from litchisim.render.ovrtx.stage import render_usd
    from litchisim.render.video import _ffmpeg_executable

    from ..render_ovrtx import compose, write_stage

    m = write_stage(cfg, rec, parts, out / "stage.usdc")
    videos = {view: render_usd(out / "stage.usdc", out / f"render_{view}", start=0, end=m - 1, fps=fps,
                               resolution=(960, 540), samples=samples, denoise=True,
                               camera_name=f"{view.capitalize()}Camera") for view in ("wide", "main")}
    T = m / fps
    if summary["broken"] == summary["ties"]:
        t1 = round(float(summary["first_breaks"][0][0]), 1)
        beats = ((0.0, t1, "physics: the left palm presses; the right thumb slides under the die-cut tab, the index "
                           "on top"),
                 (t1, 9.3, f"physics: the hand peels, the ties break in order ({summary['broken']}/{summary['ties']}, "
                           f"{summary['out_of_order']} out of order)"),
                 (9.3, T, "physics: the thumb drops from under the tab, the strip falls; robot replayed from the "
                          "animation"))
    else:
        beats = ((0.0, T, f"physics: {summary['broken']}/{summary['ties']} ties broken - the tear does not finish "
                          "(work in progress)"),)
    compose(videos, out / "physics.mp4", _ffmpeg_executable(None), out / "captions", beats,
            main_label="MAIN CAMERA: simulated bag (clay)")
    print(out / "physics.mp4", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
