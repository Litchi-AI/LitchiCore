"""Convert the arm and hand meshes to the recording coordinate system."""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf
from demos._bimanual.rig import model, read


def export_robot(folder):

    m = model(read()[0])
    d = mj.MjData(m)
    mjcf.kinematics(m, d)
    out = {}
    for i in range(m.ngeom):
        idx = m.geom_dataid[i]
        out["v" + str(i)] = (
            m.mesh_vert[m.mesh_vertadr[idx] : m.mesh_vertadr[idx] + m.mesh_vertnum[idx]]
            * 1000
        )
        out["f" + str(i)] = m.mesh_face[
            m.mesh_faceadr[idx] : m.mesh_faceadr[idx] + m.mesh_facenum[idx]
        ]
    np.savez_compressed(folder / "robot.npz", **out)

    out = {}
    for k in range(8):
        path = (
            Path(__file__).resolve().parents[2]
            / f"data/runtime/robots/dual_fr3_linker_l20/meshes/fr3v2/visual/link{k}.dae"
        )
        r = ET.parse(path).getroot()
        for a in r.iter():
            a.tag = a.tag.split("}")[-1]
        verts = []
        faces = []
        colors = []
        n = 0
        for a in r.findall(".//visual_scene//node"):
            for gg in a.findall("instance_geometry"):
                geom = r.find('.//geometry[@id="' + gg.get("url")[1:] + '"]/mesh')
                M = np.fromstring(a.find("matrix").text, sep=" ").reshape(4, 4)
                src = geom.find("vertices/input").get("source")[1:]
                s = geom.find('source[@id="' + src + '"]/float_array')
                v = np.fromstring(s.text, sep=" ").reshape(-1, 3)
                v = 1000 * (v @ M[:3, :3].T + M[:3, 3])
                verts.append(v)
                for tri in geom.findall("triangles"):
                    ids = tri.findall("input")
                    ix = int(tri.find('input[@semantic="VERTEX"]').get("offset"))
                    t = np.fromstring(
                        tri.find("p").text, sep=" ", dtype=np.int32
                    ).reshape(-1, 3, max(int(u.get("offset")) for u in ids) + 1)[
                        :, :, ix
                    ]
                    faces.append(t + n)
                    mat = tri.get("material", "").lower()
                    color = (
                        0
                        if "shell" in mat
                        else (2 if "blue" in mat else (3 if "metal" in mat else 1))
                    )
                    colors.extend([color] * len(t))
                n += len(v)
        v = np.vstack(verts)
        out[f"v{k}"] = v
        out[f"f{k}"] = np.vstack(faces)
        out[f"c{k}"] = np.array(colors, dtype=np.int32)
    np.savez_compressed(folder / "arms.npz", **out)
