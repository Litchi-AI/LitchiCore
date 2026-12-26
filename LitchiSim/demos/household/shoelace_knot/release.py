"""Separate gravity-only fixture test. Never feeds the main simulation or render."""

import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from demos._bimanual.rig import model
from litchisim.engine.backend.custom.plastic_strand import closest_segments

from .crossings import intersections, lines


def check(stem, folder):
    r = ET.parse(folder / (stem + ".xml")).getroot()
    w = r.find("worldbody")
    for ob in list(w):
        if ob.tag == "body" and not ob.get("name", "").startswith("lace"):
            w.remove(ob)
    for b in list(r):
        if b.tag in (
            "contact",
            "actuator",
            "asset",
            "sensor",
            "equality",
            "keyframe",
            "tendon",
        ):
            r.remove(b)
    r.find("option").set("timestep", str(1.0 / 2000))
    m = model(r)
    d = mj.MjData(m)
    ref = np.load(folder / (stem + ".npz"))
    d.qpos[:] = ref["q"][-1, -m.nq :]
    d.qvel[:] = ref["v"][-1, -m.nv :]
    assert m.nu == 0 and m.nq == 4 * (30 + 17)
    assert np.all(d.qfrc_applied == 0) and np.all(d.xfrc_applied == 0)
    g = np.array([m.geom("tip" + str(i)).id for i in [0, 1]])
    ids = np.array(
        [
            [m.body(f"lace{i}_{min(j, 16 if i else 29):02d}").id for j in range(30)]
            for i in [0, 1]
        ]
    )
    result = {"line": [], "tips": [], "names": [m.body(i).name for i in range(m.nbody)]}
    for k in range(6001):
        mjcf.advance(m, d)
        if np.any(d.warning.number):
            raise RuntimeError(d.warning.number)
        if k % 80 == 0:
            result["line"].append(d.xpos[ids].copy())
            result["tips"].append(d.geom_xpos[g].copy())
    result = {k: np.array(v) for k, v in result.items()}
    np.savez_compressed(folder / (stem + "-free"), **result)
    rows = [list(intersections(*lines(result, j))) for j in range(len(result["line"]))]
    gaps = []
    for j, row in enumerate(rows):
        a, b = lines(result, j)
        for k, h, *_ in row:
            x, y, _ = closest_segments(
                a[k : k + 1], a[k + 1 : k + 2], b[h : h + 1], b[h + 1 : h + 2]
            )
            gaps.append(
                np.linalg.norm(
                    a[k]
                    + x.ravel()[0] * (a[k + 1] - a[k])
                    - b[h]
                    - y.ravel()[0] * (b[h + 1] - b[h])
                )
            )
    return {
        "duration_s": 3.0,
        "hz": 2000,
        "frames": len(rows),
        "opposite_crossings_frames": sum(
            len(z) == 2 and z[0][-1] * z[1][-1] < 0 for z in rows
        ),
        "min_projected_pair_axis_distance_mm": min(gaps) if gaps else None,
        "end": rows[-1],
    }
