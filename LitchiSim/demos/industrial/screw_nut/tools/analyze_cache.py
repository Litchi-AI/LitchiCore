"""Read a ``screw_nut`` NPZ cache and quantify stability.

Reports per-frame tilt off vertical, lateral drift, axial descent rate,
and frame-to-frame jitter. Also writes plots to outputs/screw_nut_diag/*.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def quat_xyzw_to_axis_angle(q):
    """Returns (axis(3), angle_rad)."""
    q = q / max(np.linalg.norm(q), 1e-12)
    w = float(np.clip(q[3], -1.0, 1.0))
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(max(1.0 - w * w, 0.0))
    if s < 1e-9:
        return np.array([1.0, 0.0, 0.0]), 0.0
    return np.array(q[:3]) / s, angle


def quat_xyzw_to_zaxis(q):
    """Body's local Z axis expressed in world frame."""
    x, y, z, w = (float(c) for c in q)
    return np.array([2*(x*z + y*w), 2*(y*z - x*w), 1 - 2*(x*x + y*y)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--body", type=str, default="nut")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/screw_nut_diag"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    data = np.load(args.cache, allow_pickle=True)
    schema_version = int(data["schema_version"])
    if schema_version not in {1, 2}:
        raise SystemExit(f"unsupported schema_version={int(data['schema_version'])}")
    meta = json.loads(str(data["meta"]))
    bi = meta["mesh_names"].index(args.body)
    times = np.asarray(data["times"], dtype=np.float64)
    pos = np.asarray(data["pos"][:, bi, :], dtype=np.float64)
    quat = np.asarray(data["quat"][:, bi, :], dtype=np.float64)
    if schema_version == 1:
        quat = quat[:, [1, 2, 3, 0]]

    F = len(times)
    print(f"frames: {F}  dt={times[1]-times[0]:.6f}s  duration={times[-1]:.3f}s")
    print(f"body: {args.body!r}  init pos={pos[0]}  init quat={quat[0]}")

    # ---- Tilt off world +Z ----
    body_z = np.stack([quat_xyzw_to_zaxis(q) for q in quat])
    cosang = np.clip(body_z @ np.array([0, 0, 1.0]), -1.0, 1.0)
    tilt_deg = np.degrees(np.arccos(cosang))

    # ---- Lateral drift ----
    xy = pos[:, :2]
    xy_radial = np.linalg.norm(xy - xy[0], axis=1)

    # ---- Axial descent ----
    z = pos[:, 2]
    dz_per_dt = np.gradient(z, times)
    z_total_drop = float(z[0] - z[-1])

    # ---- Spin rate ----
    rot_axis_angle = np.array([quat_xyzw_to_axis_angle(q) for q in quat], dtype=object)
    angles = np.array([float(a[1]) * np.sign(a[0][2]) for a in rot_axis_angle])
    angles_unwrapped = np.unwrap(angles)
    spin_rate = np.gradient(angles_unwrapped, times)

    # ---- Frame-to-frame jitter ----
    pos_jitter = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    z_jitter = np.abs(np.diff(z))
    tilt_jitter = np.abs(np.diff(tilt_deg))

    # ---- Print summary ----
    print()
    print("==== STABILITY METRICS ====")
    print(f"tilt off vertical [deg]:  mean={tilt_deg.mean():.4f}  max={tilt_deg.max():.4f}  std={tilt_deg.std():.4f}")
    print(f"lateral drift [mm]:       max={xy_radial.max()*1000:.3f}  final={xy_radial[-1]*1000:.3f}")
    print(f"Z drop total [mm]:        {z_total_drop*1000:.2f}")
    print(f"|dz/dt| [mm/s]:           mean={1000*np.abs(dz_per_dt).mean():.2f}  max={1000*np.abs(dz_per_dt).max():.2f}")
    print(f"|spin rate| [rev/s]:      mean={np.abs(spin_rate).mean()/(2*np.pi):.3f}  max={np.abs(spin_rate).max()/(2*np.pi):.3f}")
    print()
    print("==== JITTER (frame-to-frame, dt={:.4f}s) ====".format(times[1]-times[0]))
    print(f"|Δpos| [mm]:    mean={1000*pos_jitter.mean():.4f}  max={1000*pos_jitter.max():.4f}  p99={1000*np.quantile(pos_jitter,0.99):.4f}")
    print(f"|Δz| [mm]:      mean={1000*z_jitter.mean():.4f}  max={1000*z_jitter.max():.4f}  p99={1000*np.quantile(z_jitter,0.99):.4f}")
    print(f"|Δtilt| [deg]:  mean={tilt_jitter.mean():.5f}  max={tilt_jitter.max():.5f}  p99={np.quantile(tilt_jitter,0.99):.5f}")

    # ---- Detect upward jolts (negative descent = bolt going UP) ----
    up_steps = np.where(np.diff(z) > 1e-5)[0]
    print()
    print(f"upward Z jolts (Δz > 0.01 mm): {len(up_steps)} / {F-1} frames")
    if len(up_steps):
        worst = up_steps[np.argmax(np.diff(z)[up_steps])]
        print(f"  worst: at frame {worst} (t={times[worst]:.3f}s) Δz=+{1000*np.diff(z)[worst]:.4f} mm")

    # ---- Plot ----
    fig, axs = plt.subplots(4, 1, figsize=(10, 11), sharex=True, dpi=110)
    axs[0].plot(times, z * 1000, "C0", lw=1.0)
    axs[0].set_ylabel("bolt z [mm]")
    axs[0].set_title(f"screw_nut diagnostics — body={args.body!r}, dt={times[1]-times[0]:.4f}s")
    axs[0].grid(alpha=0.3)

    axs[1].plot(times, tilt_deg, "C3", lw=1.0)
    axs[1].set_ylabel("tilt off vert [deg]")
    axs[1].grid(alpha=0.3)

    axs[2].plot(times, xy_radial * 1000, "C2", lw=1.0)
    axs[2].set_ylabel("lateral drift [mm]")
    axs[2].grid(alpha=0.3)

    axs[3].plot(times, spin_rate / (2 * np.pi), "C4", lw=1.0)
    axs[3].set_ylabel("spin [rev/s]")
    axs[3].set_xlabel("t [s]")
    axs[3].grid(alpha=0.3)

    plot = args.out_dir / "trajectory.png"
    fig.tight_layout()
    fig.savefig(plot, facecolor="white")
    plt.close(fig)
    print(f"\nplot: {plot}")


if __name__ == "__main__":
    main()
