"""Solder physics without the robot: the solder shot's planning pass (solder_run.Joints along a SolderPlan) on one
lead end wrapped 250 degrees round its turret post, with the config's materials, tool poses and timing. The iron is
seated on the hook, the wire is fed at the tip-hook crevice by what melts, the pool spreads on the hot metal and
freezes once the iron has left. Writes the joint's time series and a low-resolution preview.

    python -m demos.industrial.wrap_and_solder_wire_leads.tools.solder_test --out outputs/wrap_and_solder_wire_leads/solder_test
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
import yaml

from ..motion import SolderPlan
from ..solder_run import Joints, shot_duration
from ..soldering import Iron
from .quick_view import write

ROOT = Path(__file__).resolve().parents[4]
MM = 1e-3


def hooked_lead(cfg, sweep_deg=250.0, n=60):
    """Post 0 and a lead passing it on the -y side along -x, wrapped clockwise (seen from above) by sweep:
    (post, centreline nodes, stripped links)."""
    term, mat = cfg["terminal"], cfg["wire_material"]
    post = np.array([term["post_x"], term["post_y"][0], term["wire_z"]], float)
    rc = float(term["post_radius"]) + float(mat["bundle_diameter"]) / 2 + float(term["post_gap"])
    straight = np.stack([np.linspace(0.04, 0.0, 40), np.full(40, -rc), np.zeros(40)], 1)
    a = np.radians(-90 - np.linspace(0, sweep_deg, n))
    line = post + np.vstack([straight[:-1], np.stack([rc * np.cos(a), rc * np.sin(a), np.zeros(n)], 1)])
    from_tip = np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1)[::-1])[::-1]
    return post, line, from_tip <= float(cfg["wires"][0]["strip"])


def frame_image(cfg, post, line, iron_pose, stick_ends, surfaces, title):
    """The post, the lead, the iron's axis, the solder stick and the pool surfaces (mm from the post)."""
    def mm(points):
        return ((np.atleast_2d(points) - post) / MM).T

    fig = plt.figure(figsize=(6.4, 4.0), dpi=100)
    ax = fig.add_subplot(111, projection="3d")
    ax.view_init(elev=28, azim=-150)
    th, r = np.linspace(0, 2 * np.pi, 24), float(cfg["terminal"]["post_radius"])
    z = np.array([float(cfg["terminal"]["block"][1][2]), float(cfg["terminal"]["post_top"])]) - post[2]
    X, Z = np.meshgrid(r * np.cos(th), z)
    Y, _ = np.meshgrid(r * np.sin(th), z)
    ax.plot_surface(X / MM, Y / MM, Z / MM, color=(0.8, 0.78, 0.7), linewidth=0)
    ax.plot(*mm(line), color=(0.85, 0.55, 0.3), linewidth=5)
    ax.plot(*mm(iron_pose[:3, 3] + np.outer([0.0, 0.006], iron_pose[:3, 2])), color=(0.3, 0.3, 0.32), linewidth=8)
    ax.plot(*mm(stick_ends), color=(0.7, 0.72, 0.74), linewidth=4)
    for verts, tris in surfaces:
        tri = verts[tris]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-30
        shade = 0.35 + 0.65 * np.abs(nrm @ np.array([-0.4, -0.5, 0.77]))
        ax.add_collection3d(Poly3DCollection((tri - post) / MM, edgecolor="none",
                                             facecolors=np.c_[np.outer(shade, [0.78, 0.8, 0.84]), np.ones(len(tri))]))
    for set_lim in (ax.set_xlim, ax.set_ylim, ax.set_zlim):
        set_lim(-2.5, 2.5)
    ax.set_title(title, fontsize=9)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((ROOT / "configs/wrap_and_solder_wire_leads.yaml").read_text())
    cfg["stage_solder"]["order"] = [0]
    post, line, bare = hooked_lead(cfg)
    tools = SimpleNamespace(cfg=cfg, iron=Iron(cfg["iron"]))     # what the plan's pose helpers read from the cell
    plan = SolderPlan(tools, cfg, [post], 1.0, hooks={0: (line, bare)})
    joints = Joints(cfg, plan, {0: (post, line, bare)})
    times = np.arange(0.0, shot_duration(cfg, 1) + 1e-9, 1.0 / args.fps)
    frames = []
    for t0, t1 in zip(times[:-1], times[1:]):
        def stick(consumed, t=t0):
            pinch, r = plan.stick(t, consumed)
            return pinch, r.apply([0.0, 0.0, 1.0])
        surfaces = joints.frame(t0, t1, plan.iron_pose(t0), stick)
        st = joints.log[0][-1]
        pinch, z = stick(joints.consumed)
        title = f"t {t1:.2f} s   joint {st['T']:.0f} C   melted {st['melted_mm3']:.2f} mm3" \
            + ("   frozen" if st["frozen"] else "")
        frames.append(frame_image(cfg, post, line, plan.iron_pose(t0), [pinch + 0.006 * z, pinch + joints.free * z],
                                  surfaces.values(), title))
        if len(frames) % 30 == 0:
            print(json.dumps(st), flush=True)
    log = {"final": joints.log[0][-1], "peak_joint_C": max(s["T"] for s in joints.log[0]),
           "consumed_mm": 1000 * joints.consumed, "frames": joints.log[0]}
    (args.out / "solder_test.json").write_text(json.dumps(log, indent=1))
    write(args.out / "solder_test.mp4", frames, fps=args.fps)
    print(json.dumps({k: v for k, v in log.items() if k != "frames"}, indent=1))


if __name__ == "__main__":
    main()
