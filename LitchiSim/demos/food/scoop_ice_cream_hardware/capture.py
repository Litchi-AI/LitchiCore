"""Write the native material and both robot end effectors at the replay frame rate."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from .physics import TrayRollout

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs/scoop_ice_cream_hardware.yaml"


def capture(config, out, device, hardness=None):
    cfg = yaml.safe_load(config.read_text())
    if hardness is not None:
        cfg["ice_cream"]["hardness"] = hardness
    sim = TrayRollout(cfg, device)
    steps = round(cfg["sim"]["duration"] / sim.dt)
    every = sim.every
    if steps % every or not np.isclose(steps * sim.dt, cfg["sim"]["duration"]):
        raise ValueError("capture duration must be a whole number of frames")
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(yaml.safe_dump(sim.cfg, sort_keys=False))
    parts = sim.motion.robot.parts
    arrays = {
        key + str(i): value for i, (_, v, f, _) in enumerate(parts) for key, value in (("v", v), ("f", f))
    }
    np.savez_compressed(out / "robot.npz", **arrays)
    (out / "robot.json").write_text(json.dumps([(n, np.asarray(c).tolist()) for n, _, _, c in parts]))
    frames = []
    tools = []
    arms = []
    for step in range(steps + 1):
        if step > 0:
            sim.advance()
        if step % every == 0:
            pts, T, P = sim.sample()
            frames.append(pts)
            tools.append(T)
            arms.append(P)
            if step % (every * 10) == 0:
                print(json.dumps(sim.rows[-1]), flush=True)
    audit = sim.verify()
    np.savez_compressed(
        out / "states.npz",
        particles=np.array(frames, dtype=np.float32),
        tool=np.array(tools),
        robot=np.array(arms),
        rest=sim.rest,
    )
    (out / "trace.json").write_text(json.dumps(sim.rows, indent=2))
    forces = sim.reaction_forces()
    times = np.arange(1, len(forces) + 1) * sim.sub_dt
    np.savetxt(
        out / "reaction.csv",
        np.column_stack((times, forces)),
        delimiter=",",
        header="t_s,Fx_N,Fy_N,Fz_N",
        comments="",
        fmt="%.10g",
    )
    (out / "audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit), flush=True)
    if not audit["passed"]:
        raise RuntimeError("native workcell verification failed; see audit.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--hardness", type=float, help="Relative hardness from 0.5 to 1.5")
    args = parser.parse_args()
    capture(args.config, args.out, args.device, args.hardness)


if __name__ == "__main__":
    main()
