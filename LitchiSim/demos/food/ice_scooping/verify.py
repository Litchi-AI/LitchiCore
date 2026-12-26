"""Independent frame-level contact and containment checks on an exported world."""

import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.custom.phase_change import PhaseMaterial

from .drive import role
from .melt import AREA, GRIP, HANDLE_AREA, MASS
from .model import COUNT, RIM, WALL, N, build


def audit_water(r, a, params):
    mat = PhaseMaterial()
    thermal = r["thermal"]
    h, mass, scale, heat = np.moveaxis(thermal, -1, 0)
    w = r["water"]
    init = params["ice_c"] * mat.solid_heat_capacity
    residual = abs(heat - MASS * (h - init)).max()
    expected = MASS * mat.liquid_fraction(h)
    initial_water = params["handle_um"] * HANDLE_AREA / 1000
    error = abs(w.sum(1) - initial_water - expected.sum(1)).max()
    if (
        w.min() < -1e-13
        or error > 1.0e-11
        or residual > 1.0e-7
        or (np.diff(h, axis=0) < -1.0e-8).any()
        or (h < init - 1.0e-8).any()
        or abs(mass - expected).max() > 1.0e-12
        or abs(scale**3 + expected / MASS - 1).max() > 1.0e-10
        or abs(w.sum(1) - a["water_kg"]).max() > 1.0e-11
        or abs(expected.sum(1) - a["melt_kg"]).max() > 1.0e-11
    ):
        raise ValueError("Heat, phase or water balance")
    ice_um = w[:, :COUNT] * 1000 / (AREA * scale**2)
    finger_um = w[:, COUNT:GRIP] * 1000 / 0.00024
    if not np.allclose(r["film_um"][:, :GRIP], np.c_[ice_um, finger_um], rtol=2.0e-6):
        raise ValueError("Film depth mismatch")
    if not params["lubricate"]:
        ice_um = 0.0 * ice_um
        finger_um = 0.0 * finger_um
    ice_mu = params["friction"] * (0.43 + 0.57 / (1 + ice_um / 3))
    pad_mu = 1.45 * (0.075 + 0.925 / (1 + finger_um / 4))
    if not np.allclose(r["mu"], np.c_[ice_mu, pad_mu], rtol=2.0e-6):
        raise ValueError("Friction mismatch")
    return {
        "heat_error_J": float(residual),
        "mass_error_kg": float(error),
        "final_melt_g": float(expected[-1].sum() * 1000),
        "final_edge_mm": float(scale[-1].mean() * 20),
        "finger_water_mg": float(w[-1, COUNT:GRIP].sum() * 1.0e6),
        "min_ice_mu": float(ice_mu.min()),
        "min_pad_mu": float(pad_mu.min()),
    }


def audit(folder):
    summary = json.loads((folder / "episode.json").read_text())
    with np.load(folder / "states.npz") as f:
        r = dict(f)
    with np.load(folder / "metrics.npz") as f:
        a = {k: f[k][:, 0] for k in f.files}
    q = r["q"]
    if len(q) != summary["frames"] or not all(
        np.isfinite(x).all() for x in (*r.values(), *a.values())
    ):
        raise ValueError("Invalid or incomplete recording")
    if not np.array_equal(a["load"], r["load"]):
        raise ValueError("Load record mismatch")
    params = summary["parameters"]
    water = audit_water(r, a, params) if "ice_c" in params else {}
    m, _, speed = build(1 / params["hz"], params["friction"])
    if (abs(r["effort"]) > m.actuator_ctrlrange[:, 1] + 1.0e-5).any():
        raise ValueError("Actuator outside its rating")
    if np.max(abs(r["v"][:, :N]) / speed) > 1.00001:
        raise ValueError("Joint speed limit")
    limits = m.jnt_range[:N]
    if (q[:, :N] < limits[:, 0] - 1.0e-4).any() or (
        q[:, :N] > limits[:, 1] + 1.0e-4
    ).any():
        raise ValueError("Joint range")
    bodies = q[:, N:].reshape(len(q), COUNT + 3, 7)
    xyz = bodies[:, 3:, :3]

    def transform(i):
        pose = bodies[:, i]
        axes = Rotation.from_quat(pose[:, [4, 5, 6, 3]]).as_matrix()
        return np.einsum("fni,fij->fnj", xyz - pose[:, None, :3], axes)

    bin_local, cup, pan = [transform(j) for j in range(3)]
    inside = (
        (np.linalg.norm(cup[:, :, :2], axis=2) < RIM)
        & (cup[:, :, 2] > 0.012)
        & (cup[:, :, 2] < 0.108)
    )
    returned = (
        (abs(bin_local[:, :, 0]) < WALL)
        & (abs(bin_local[:, :, 1]) < 0.100)
        & (bin_local[:, :, 2] > 0.006)
        & (bin_local[:, :, 2] < 0.054)
    )
    if (inside.sum(1) != a["cup"]).any() or (returned.sum(1) != a["tray"]).any():
        raise ValueError("Containment mismatch")
    # The load sensor is sampled just before the last integration, so reverse
    # that single update, including the free-joint quaternion rotations.
    d = mj.MjData(m)
    labels = [role(m.geom(i).name) for i in range(m.ngeom)]
    seen = np.zeros((len(q), 15), bool)
    on_pan = np.zeros((len(q), COUNT), bool)
    other = set()
    overlap = np.zeros(4)
    geoms = np.flatnonzero(np.asarray(labels) >= 20)
    cube = np.asarray(labels)[geoms] - 20
    dry_size = m.geom_size[geoms].copy()
    dry_pos = m.geom_pos[geoms].copy()
    for k, x in enumerate(q):
        if water:
            # As in the online step, retain the conservative dry broad phase.
            shrink = r["thermal"][k, cube, 2, None]
            m.geom_size[geoms] = dry_size * shrink
            m.geom_pos[geoms] = dry_pos * shrink
        d.qpos[:] = x
        mj.mj_integratePos(m, d.qpos, r["v"][k].astype(float), -m.opt.timestep)
        mjcf.kinematics(m, d)
        for contact in d.contact:
            u, w = sorted(labels[i] for i in contact.geom)
            if 0 <= u < 10 and 10 <= w <= 12 and (u < 5) == (w != 12):
                seen[k, 5 * (w - 10) + u % 5] = True
                group = 0
            elif u >= 10 and w >= 20:
                if u == 12:
                    on_pan[k, w - 20] = True
                group = 1
            elif u >= 10 and w <= 13:
                group = 2
                if (u, w) == (11, 12):
                    other.add("cup/scoop")
            else:
                group = 3
                other.add("/".join(m.geom(g).name for g in contact.geom))
            overlap[group] = max(overlap[group], -contact.dist)
    loaded = r["load"][:, :15] > 0.2
    missing = int((loaded & ~seen).sum())
    fingers = (seen & loaded).reshape(len(q), 3, 5)
    grasp = fingers[:, :, 0] & fingers[:, :, 1:].any(2)
    lifted = (
        on_pan
        & (bodies[:, 2, 2] > 0.115)[:, None]
        & grasp[:, 2, None]
        & (pan[:, :, 2] > 0.0)
        & (pan[:, :, 2] < 0.045)
    ).any(0)
    drop = np.zeros(COUNT, bool)
    crossings = []
    for k, i in zip(*np.nonzero((cup[:-1, :, 2] >= 0.108) & (cup[1:, :, 2] < 0.108))):
        p0 = cup[k, i]
        p1 = cup[k + 1, i]
        r0 = p0 + (p1 - p0) * ((0.108 - p0[2]) / (p1[2] - p0[2]))
        if (
            np.linalg.norm(r0[:2]) < RIM
            and grasp[k + 1, 1:].all()
            and bodies[k + 1, 1, 2] > 0.06
        ):
            drop[i] = True
            crossings.append([int(i), int(k + 1)])
    transferred = lifted & drop & inside[-1]
    if int(transferred.sum()) != int(a["transferred"][-1]):
        raise ValueError("No corresponding contact or rim passage")
    done = bool(a["success"][-1])
    if done != summary["completion"][0]:
        raise ValueError("Terminal status mismatch")
    if done and (
        not grasp.any(0).all()
        or missing
        or other
        or not (transferred | returned[-1]).all()
        or transferred.sum() < 4
        or grasp[-8:].any()
        or (abs(r["v"][-8:, N:].reshape(8, -1, 6)[:, :, :3]) > 0.012).any()
    ):
        raise ValueError(
            f"Unverified terminal transfer, {missing} contacts unconfirmed, {sorted(other)}"
        )
    return {
        "frames": len(q),
        "phase": water,
        "success": done,
        "grip_frames": grasp.sum(0).tolist(),
        "unconfirmed_fingers": missing,
        "extra_contacts": sorted(other),
        "peak_reconstructed_mm": (1000 * overlap).tolist(),
        "lifted": np.flatnonzero(lifted).tolist(),
        "downward_entries": crossings,
        "delivered": np.flatnonzero(transferred).tolist(),
        "bin_count": int(returned[-1].sum()),
        "cup_count": int(inside[-1].sum()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("record", nargs="+", type=Path)
    print(json.dumps({f.name: audit(f) for f in p.parse_args().record}, indent=2))


if __name__ == "__main__":
    main()
