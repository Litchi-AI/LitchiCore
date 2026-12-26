"""Run the perforated-strip tear (strip.py) that calibrates the courier bag's tie law; write its film record.

    python -m demos.household.courier_bag.tools.strip_run --out <run dir>

Writes ``strip.npz``: per-frame particle positions, the triangles of both legs, tie pairs and break times,
the tab pad's pose per frame. Prints a few sanity numbers (max speed, edge strain off the seam, the order the
ties broke in, ms per frame).
"""

import argparse
from pathlib import Path

import numpy as np
import yaml


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("strip.yaml")))
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", type=int, default=None)
    args = ap.parse_args()

    from demos.household.courier_bag.tools.strip import StripSimulation, StripSpec

    cfg = yaml.safe_load(Path(args.config).read_text())
    spec = StripSpec.from_config(cfg)
    sim = StripSimulation(spec, device=(cfg.get("sim") or {}).get("device"))
    print("build", sim.info, "frames", sim.frames, flush=True)
    frames = min(args.frames or sim.frames, sim.frames)
    sim.preroll()
    springs = sim.model.spring_indices.numpy().reshape(-1, 2)[:sim.film_springs]
    rest = sim.model.spring_rest_length.numpy()[:sim.film_springs]
    seam = set(sim.grid["body"][-1].tolist()) | set(sim.grid["tab"][0].tolist())
    off_seam = ~np.array([a in seam or b in seam for a, b in springs])
    record = [sim.positions().astype(np.float32)]
    damage = [sim.damage.numpy().copy()]
    vmax = strain99 = 0.0
    for f in range(frames):
        sim.step()
        q = sim.positions()
        if not np.isfinite(q).all():
            raise SystemExit(f"NaN at frame {f + 1}")
        v = np.linalg.norm(sim.velocities(), axis=1).max()
        L = np.linalg.norm(q[springs[:, 0]] - q[springs[:, 1]], axis=1)
        strain = np.percentile((L / rest - 1.0)[off_seam], 99)
        vmax, strain99 = max(vmax, v), max(strain99, strain)
        record.append(q.astype(np.float32))
        damage.append(sim.damage.numpy().copy())
        d = damage[-1]
        if f % 6 == 5 or f == frames - 1:
            print(f"frame {f + 1:3d}  broken {int((d >= 1).sum()):3d}/{len(d)}  damaged {int((d > 0).sum()):3d}  "
                  f"vmax {v:.2f} m/s  strain p99 {strain:.4f}  max {np.max(L / rest - 1):.3f}", flush=True)
    bt, bs = sim.broke_t.numpy(), sim.broke_step.numpy()
    broken = bs >= 0
    order = np.argsort(np.where(broken, bs, np.iinfo(np.int32).max))
    same = np.bincount(bs[broken]).max() if broken.any() else 0
    monotone = np.all(np.diff(bs[broken]) >= 0) if broken.any() else True
    print(f"ties broken {broken.sum()}/{len(bs)}; break steps increase along the line: {monotone}; "
          f"max ties in one substep: {same}; vmax {vmax:.2f} m/s; off-seam strain p99 max {strain99:.4f}")
    if broken.any():
        x = sim.grid["xy"][sim.grid["ties"][:, 0], 0]
        t = bt[broken]
        print(f"tear from x={x[broken].min() * 1e3:.1f} to {x[broken].max() * 1e3:.1f} mm over "
              f"t={t.min():.2f}..{t.max():.2f} s; out-of-order ties: "
              f"{int(np.sum(np.diff(bs[broken]) < 0))}; first ten by time: {order[:10].tolist()}")
    if sim.ms_per_frame:
        print(f"physics {np.mean(sim.ms_per_frame):.1f} ms/frame ({spec.substeps} substeps x {spec.iterations} it)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    poses = np.array([np.r_[c, p] for c, p in sim.pad_poses[:frames + 1]])
    np.savez_compressed(out / "strip.npz", q=np.stack(record), damage=np.stack(damage), tris=sim.grid["tris"],
                        xy=sim.grid["xy"], body=sim.grid["body"], tab=sim.grid["tab"], ties=sim.grid["ties"],
                        tie_cols=sim.grid["tie_cols"], broke_t=bt, tab_pad=sim.tab_pad, body_pad=sim.body_pad,
                        clamp=sim.clamp, pad_pose=poses, fps=spec.fps, cell=spec.cell_m)
    print("wrote", out / "strip.npz")


if __name__ == "__main__":
    main()
