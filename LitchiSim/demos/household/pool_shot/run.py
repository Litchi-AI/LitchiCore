"""Cut the blue-striped ten ball into a side pocket and keep the cue ball on the bed."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.core.demo_registry import get_demo

from .scene import LEN, R
from .simulate import simulate


def evaluate(d):
    a = d["trace"]
    hz = int(d["hz"])
    t = a[:, 0]
    hits = []
    for k in [6, 7, 8, 9, 10]:
        indices = np.flatnonzero(a[:, k] > 0.1)
        starts = np.r_[True, np.diff(indices) > hz * 0.004] if len(indices) else []
        hits.append(indices[starts])
    tip, collision, rail, jaw, cup = hits
    chronology = bool(
        len(tip) == 1
        and len(collision) == 1
        and len(cup) > 0
        and tip[0] < collision[0] < cup[0]
    )
    impulse = float(a[:, 6].sum() / hz)
    transfer = float(a[:, 7].sum() / hz)
    e = None
    if len(collision):
        j = collision[0]
        u = a[j, 17:20] - a[j, 14:17]
        k = min(len(a) - 1, j + round(0.003 * hz))
        e = float(
            np.dot(a[k, 26:29] - a[k, 23:26], u)
            / max(1e-9, np.dot(a[j, 23:26] - a[j, 26:29], u))
        )
    grip = float((a[t > 0.2, 1:3].sum(1) > 0.01).mean())
    bridge = float((a[t > 0.2, 3:5].sum(1) > 0.01).mean())
    at = (np.abs(t - t[tip[0]]) < 0.035) if len(tip) else np.zeros(len(t), bool)
    contact = a[at, 1:6].mean(0) if at.any() else np.zeros(5)
    retained = bool(
        a[:, 16].min() > R - 1.0 and a[:, 14].min() > 0 and a[:, 14].max() < LEN
    )
    below = np.flatnonzero(a[:, 19] < 0)
    potted = bool(
        a[-1, 17] > LEN
        and abs(a[-1, 18]) < 64
        and a[-1, 19] < -70
        and np.max(np.linalg.norm(a[-hz // 6 :, 26:29], axis=1)) < 0.015
    )
    quiet = float(np.linalg.norm(a[-1, 23:26]))
    nominal = bool(
        chronology
        and retained
        and potted
        and quiet < 0.025
        and grip > 0.98
        and bridge > 0.78
        and np.all(contact[:4] > 0.08)
        and not len(d["extra"])
        and a[:, 29].max() < 1.0
        and a[:, 31].max() < 0.65
        and a[:, 30].max() < 1.5
        and 0.83 < e < 1.01
    )

    def first(ix):
        return float(t[ix[0]]) if len(ix) else None

    return {
        "success": nominal,
        "ten_in_side_pocket": potted,
        "white_on_bed": retained,
        "aim_deg": float(np.rad2deg(d["angle"])),
        "tip_hit_s": first(tip),
        "ball_hit_s": first(collision),
        "white_cushion_s": first(rail),
        "target_cushion_or_jaw_s": first(jaw),
        "ten_below_bed_s": first(below),
        "pocket_contact_s": first(cup),
        "tip_strikes": len(tip),
        "ball_strikes": len(collision),
        "tip_impulse_Ns": impulse,
        "ball_impulse_Ns": transfer,
        "ball_restitution": e,
        "white_peak_speed_m_s": float(np.linalg.norm(a[:, 23:26], axis=1).max()),
        "white_final_speed_m_s": quiet,
        "white_xyz_mm": a[-1, 14:17].tolist(),
        "ten_xyz_mm": a[-1, 17:20].tolist(),
        "rear_contact_fraction": grip,
        "bridge_contact_fraction": bridge,
        "contact_around_strike_N": contact.tolist(),
        "peak_axis_speed_fraction": float(a[:, 29].max()),
        "peak_overlap_mm": float(a[:, 30].max()),
        "tip_or_ball_overlap_mm": float(a[:, 32].max()),
        "hand_overlap_mm": float(a[:, 39].max()),
        "other_contacts": d["extra"].tolist(),
    }


def main(argv=None, prog=None):
    p = argparse.ArgumentParser(prog=prog, description=__doc__)
    p.add_argument("--headless", action="store_true")
    for key in ("config", "record", "renderer-python"):
        p.add_argument("--" + key, type=Path)
    modes = ("shoot", "miss", "idle")
    p.add_argument("--mode", choices=modes)
    p.add_argument("--speed", type=float)
    p.add_argument("--angle", type=float)
    p.add_argument("--hz", type=int, choices=(4000, 8000))
    a = p.parse_args(argv)
    cfg = yaml.safe_load(get_demo("pool_shot").config_path.read_text("utf8"))
    if a.config:
        overrides = yaml.safe_load(a.config.read_text("utf8"))
        if not isinstance(overrides, dict) or overrides.keys() - cfg.keys():
            p.error("Invalid config")
        cfg.update(overrides)
    cfg.update({k: getattr(a, k) for k in cfg if getattr(a, k) is not None})
    if (
        cfg["mode"] not in modes
        or type(cfg["hz"]) is not int
        or cfg["hz"] not in (4000, 8000)
    ):
        p.error("Invalid mode or rate")
    for k, lo, hi in [("speed", 0.55, 0.91), ("angle", -0.035, 0.025)]:
        if type(cfg[k]) not in (int, float) or not lo <= cfg[k] <= hi:
            p.error("Invalid " + k)
    if a.record and a.record.exists():
        p.error("Choose a fresh output directory")
    if a.renderer_python and not a.record:
        p.error("Rendering needs --record")
    data = simulate(**cfg)
    result = evaluate(data)
    doc = json.dumps(dict(config=cfg, **result), indent=2, allow_nan=False)
    print(doc, flush=True)
    if a.record:
        a.record.mkdir(parents=True)
        (a.record / "simulation.json").write_text(doc + "\n", encoding="utf8")
        np.savez_compressed(a.record / "record.npz", **data)
        if a.renderer_python and not a.headless:
            from .look import shoot
            from .sound import movie

            shoot(data, a.record / "film", a.renderer_python, spp=20)
            print(movie(data, a.record / "film/screen/demo.mp4", a.record / "pool.mp4"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
