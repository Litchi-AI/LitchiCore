"""Wire physics alone (no robot), stepped by ``dynamics.Dynamics`` as the film is. A tweezer-tip pusher wraps a
stripped tip round a 1.2 mm solder post; a second pusher bends a bare tip round a 4 mm mandrel and lets go
(springback); a 67 mm wire hangs as a cantilever under its own weight. The pushers are pins posed along their paths
(x, y, z slides). Writes a top/side-view preview, a contact sheet and the measurements.

    python -m demos.industrial.wrap_and_solder_wire_leads.tools.wire_test --out outputs/wrap_and_solder_wire_leads/wire_test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
import yaml

from demos.industrial.wrap_and_solder_wire_leads.choreography import ease as smooth
from demos.industrial.wrap_and_solder_wire_leads.dynamics import Dynamics, Joints
from demos.industrial.wrap_and_solder_wire_leads.model import build_model, contact_pairs, descendants
from demos.industrial.wrap_and_solder_wire_leads.wire import Wire, WireSet, vec

ROOT = Path(__file__).resolve().parents[4]
POST_R, MANDREL_R, PUSHER_R = 0.0006, 0.002, 0.0004
Z = 0.0035                                   # wire height above the terminal base
B_Y, C_Y = 0.03, -0.03                       # the springback and sag wires
T_END = 2.2


def polar(c, rho, phi_deg, z):
    a = np.radians(phi_deg)
    return np.array([c[0] + rho * np.cos(a), c[1] + rho * np.sin(a), z])


def pusher_a(t):
    """Down onto the tip beside the post, then round the post at 1.95 mm, then up and away."""
    c = (0.0, 0.0)
    if t < 0.2:
        return polar(c, 0.0045, 40, Z)
    if t < 0.5:
        s = smooth((t - 0.2) / 0.3)
        return polar(c, 0.0045 - s * 0.00255, 40 - 40 * s, Z)
    if t < 1.4:
        return polar(c, 0.00195, -200 * smooth((t - 0.5) / 0.9), Z)
    return polar(c, 0.00195, -200, Z) + [0, 0, 0.010 * smooth((t - 1.4) / 0.25)]


def pusher_b(t):
    """From clear of the wire, bend the bare tip round the mandrel to about 95 degrees, hold, back off along the arc,
    lift."""
    c = (0.0, B_Y)
    if t < 0.2:
        return polar(c, 0.012, 18, Z)
    if t < 1.2:
        return polar(c, 0.012, 18 - 113 * smooth((t - 0.2) / 1.0), Z)
    if t < 1.4:
        return polar(c, 0.012, -95, Z)
    if t < 1.8:
        return polar(c, 0.012, -95 + 35 * smooth((t - 1.4) / 0.4), Z)
    return polar(c, 0.012, -60, Z) + [0, 0, 0.010 * smooth((t - 1.8) / 0.25)]


def pusher_targets(t: float) -> np.ndarray:
    return np.r_[pusher_a(t), pusher_b(t)]


def build(cfg):
    mat = cfg["wire_material"]
    gap = 0.0001
    core = float(mat["bundle_diameter"]) / 2
    wires = [
        Wire("hook", [[-0.040, POST_R + core + gap, Z], [0.006, POST_R + core + gap, Z]], {"strip": 0.008}, mat),
        Wire("spring", [[-0.035, B_Y + MANDREL_R + core + gap, Z], [0.020, B_Y + MANDREL_R + core + gap, Z]],
             {"strip": 0.024}, mat),
        Wire("sag", [[-0.040, C_Y, 0.02], [0.027, C_Y, 0.02]], {"strip": 0.007}, mat),
    ]
    root = ET.Element("mujoco", model="wire_test")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    world = ET.SubElement(root, "worldbody")
    for name, y in (("base_a", 0.0), ("base_b", B_Y)):
        ET.SubElement(world, "geom", name=name, type="box", pos=vec([0, y, -0.003]), size="0.008 0.005 0.003",
                      friction="0.4 0.005 0.0001")
    ET.SubElement(world, "geom", name="post", type="cylinder", pos=vec([0, 0, 0.0035]), size=vec([POST_R, 0.0035]),
                  friction="0.5 0.005 0.0001")
    ET.SubElement(world, "geom", name="mandrel", type="cylinder", pos=vec([0, B_Y, 0.0035]),
                  size=vec([MANDREL_R, 0.0035]), friction="0.5 0.005 0.0001")
    for name in ("pusher_a", "pusher_b"):
        body = world
        for axis, a in zip("xyz", np.eye(3)):        # a cross-slide stage: one carriage per axis
            body = ET.SubElement(body, "body", name=name if axis == "z" else f"{name}_{axis}_carriage")
            ET.SubElement(body, "joint", name=f"{name}_{axis}", type="slide", axis=vec(a))
            ET.SubElement(body, "inertial", pos="0 0 0", mass="0.0033", diaginertia="1e-6 1e-6 1e-6")
        ET.SubElement(body, "geom", name=f"{name}_pin", type="capsule", fromto=vec([0, 0, -0.0025, 0, 0, 0.003]),
                      size=str(PUSHER_R), friction="0.4 0.005 0.0001", mass="0")
    contact = ET.SubElement(root, "contact")
    for w in wires:
        w.add_excludes(contact)
        w.add_to(world, contype=1, conaffinity=1)
    return ET.tostring(root, encoding="unicode"), wires


def shape_stiffness(model, index, wires, cfg) -> np.ndarray:
    k = cfg["contact"]["stiffness"]
    out = np.full(model.shape_count, float(k["default"]))
    for w in wires:
        for b, kind in zip(w.body_names, w.kinds):
            out[index.shape[f"{b}_g"]] = float(k[kind])
    return out


def tip_angle_deg(w: Wire, body_q) -> float:
    x = w.frames_world(body_q)[-1, :, 0]
    return float(np.degrees(np.arctan2(x[1], x[0])))


class Preview:
    """Top views of the hook and the springback wire, a side view of the cantilever (matplotlib)."""

    def __init__(self):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        self.plt = plt
        self.fig, self.ax = plt.subplots(1, 3, figsize=(12.8, 4.2), dpi=100)

    def frame(self, t, wires, body_q, pins) -> np.ndarray:
        ax = self.ax
        for a in ax:
            a.cla()
        views = [((-0.006, 0.008), (-0.005, 0.006), 0, 1, (0.0, 0.0), POST_R, "hook round a 1.2 mm post (top)"),
                 ((-0.012, 0.022), (B_Y - 0.016, B_Y + 0.012), 0, 1, (0.0, B_Y), MANDREL_R,
                  "springback off a 4 mm mandrel (top)"),
                 ((-0.042, 0.03), (0.016, 0.0215), 0, 2, None, None, "67 mm cantilever (side)")]
        for a, (xl, yl, i, j, c, r, title), w, pin in zip(ax, views, wires, list(pins) + [None]):
            line = w.centerline(body_q)
            bare = w.kinds.index("bare")
            a.plot(line[:bare + 1, i], line[:bare + 1, j], "-", color="0.1", lw=5 if j == 1 else 2,
                   solid_capstyle="round")
            a.plot(line[bare:, i], line[bare:, j], "-", color="#c89b52", lw=2.5 if j == 1 else 1.2,
                   solid_capstyle="round")
            if c is not None:
                a.add_patch(self.plt.Circle(c, r, color="0.55"))
            if pin is not None:
                a.add_patch(self.plt.Circle(pin[:2], PUSHER_R, color="#3a6fb0", alpha=0.8 if pin[2] < 0.006 else 0.2))
            a.set_xlim(*xl)
            a.set_ylim(*yl)
            a.set_aspect("equal" if j == 1 else "auto")
            a.set_title(title, fontsize=10)
            a.tick_params(labelsize=7)
        self.fig.suptitle(f"t = {t:.2f} s", fontsize=10)
        self.fig.canvas.draw()
        return np.asarray(self.fig.canvas.buffer_rgba())[:, :, :3].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dt", type=float, default=None)
    ap.add_argument("--t-end", type=float, default=T_END)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/wrap_and_solder_wire_leads.yaml").read_text())
    dt = float(args.dt or cfg["sim"]["dt"])
    xml, wires = build(cfg)
    hook, spring, sag = wires
    model, index = build_model(xml, device=args.device)
    wset = WireSet(wires, index, cfg["wire_material"])
    dyn_joints = np.concatenate([w.joints for w in wires])
    c = cfg["contact"]
    dyn = Dynamics(model, wset.dofs.ravel(), contact_pairs(model, descendants(model, dyn_joints)),
                   shape_stiffness(model, index, wires, cfg), eps_v=float(c["eps_v"]), gap=float(c["gap"]),
                   limit_stiffness=float(c["limit_stiffness"]))
    slides = np.array([index.q_start[index.joint[f"{p}_{a}"]] for p in ("pusher_a", "pusher_b") for a in "xyz"])
    slide_dofs = np.array([index.qd_start[index.joint[f"{p}_{a}"]] for p in ("pusher_a", "pusher_b") for a in "xyz"])
    dyn.q[slides] = pusher_targets(0.0)
    dyn.forward()
    sag_z0 = sag.centerline(dyn.body_q)[-1, 2]

    def joints_fn(d):
        bi, k, dd, e = wset.joints(d.q, d.pos_of)
        return Joints(ball_idx=bi, ball_k=k, ball_d=dd, ball_e=e)

    view = None if args.no_video else Preview()
    every = int(round(1 / 30 / dt))
    frames, stills, log = [], [], {}
    max_pen, n = 0.0, int(round(args.t_end / dt))
    t0, t_step, iters = time.time(), 0.0, []
    for k in range(n + 1):
        t = k * dt
        dyn.forward()
        if view is not None and k % every == 0:
            img = view.frame(t, wires, dyn.body_q, [pusher_a(t), pusher_b(t)])
            frames.append(img)
            if k % (every * 11) == 0:
                stills.append(img)
        if abs(t - 1.39) < dt / 2:
            log["hook_turn_loaded_deg"] = hook.turn_deg(dyn.body_q)
            log["hook_tip_loaded"] = hook.centerline(dyn.body_q)[-1].tolist()
            log["spring_tip_angle_loaded_deg"] = tip_angle_deg(spring, dyn.body_q)
        if k == n:
            break
        dyn.qd[slide_dofs] = (pusher_targets(t + dt) - pusher_targets(t)) / dt
        ta = time.perf_counter()
        dyn.step(dt, joints_fn)
        cs = dyn.last
        t_step += time.perf_counter() - ta
        iters.append(dyn.iterations)
        wset.update(dyn.q)
        dyn.q[slides] = pusher_targets(t + dt)
        if cs is not None and -cs["d"].min() > max_pen:
            i = int(np.argmin(cs["d"]))
            max_pen = float(-cs["d"][i])
            log["max_penetration_at"] = [round(t, 4), index.shape_name.get(int(cs["s0"][i]), str(cs["s0"][i])),
                                         index.shape_name.get(int(cs["s1"][i]), str(cs["s1"][i]))]
        if not np.isfinite(dyn.q).all():
            raise RuntimeError(f"non-finite state at t={t:.4f}")
        if k % 1000 == 0:
            print(f"t {t:.3f}: hook {hook.turn_deg(dyn.body_q):7.1f} deg, contacts "
                  f"{0 if cs is None else len(cs['d'])}, {1e3 * t_step / (k + 1):.2f} ms/step, "
                  f"iters {np.mean(iters[-1000:]):.1f}", flush=True)
    log["dt"] = dt
    log["wall_s"] = time.time() - t0
    log["ms_per_step"] = 1e3 * t_step / n
    log["newton_iterations_mean"] = float(np.mean(iters))
    log["hook_turn_final_deg"] = hook.turn_deg(dyn.body_q)
    if "hook_tip_loaded" in log:
        log["hook_tip_opening_mm"] = 1000 * float(np.linalg.norm(hook.centerline(dyn.body_q)[-1]
                                                                  - log["hook_tip_loaded"]))
        log["spring_tip_angle_final_deg"] = tip_angle_deg(spring, dyn.body_q)
        log["springback_deg"] = log["spring_tip_angle_final_deg"] - log["spring_tip_angle_loaded_deg"]
    sec = hook.sec
    log["bare_elastic_limit_curvature_1_per_m"] = sec["bare"].mp / sec["bare"].ei
    log["sag_tip_mm"] = 1000 * float(sag_z0 - sag.centerline(dyn.body_q)[-1, 2])
    L = float(np.sum(sag.lengths))
    log["sag_uniform_jacket_estimate_mm"] = 1000 * sec["jacket"].mu * 9.81 * L ** 4 / (8 * sec["jacket"].ei)
    log["max_penetration_mm"] = 1000 * max_pen
    log["plastic_work_mJ"] = {w.name: 1000 * float(e) for w, e in zip(wires, wset.plastic_work)}
    log["links"] = {w.name: w.n for w in wires}
    log["velocity_force_bound_N"] = dyn.velocity_force_bound
    log["ms_per_step_by_stage"] = {k: 1e3 * v / n for k, v in dyn.timing.items()}
    (args.out / "wire_test.json").write_text(json.dumps(log, indent=2))
    if frames:
        import imageio.v2 as imageio
        imageio.mimwrite(args.out / "wire_test.mp4", frames, fps=30, quality=8, macro_block_size=1)
        imageio.imwrite(args.out / "wire_test_sheet.jpg", np.concatenate(
            [np.concatenate(stills[i:i + 2], 1) for i in range(0, len(stills) - 1, 2)], 0))
    print(json.dumps(log, indent=2))


if __name__ == "__main__":
    main()
