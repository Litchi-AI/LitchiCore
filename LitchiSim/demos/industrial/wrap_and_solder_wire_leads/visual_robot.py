"""The robot's visual meshes posed by Newton forward kinematics (render only): the carrier pedestal mesh, the FR3
links' visual meshes (COLLADA, per link frame) and the Sharpa hands' visual geoms, placed by ``newton.eval_fk`` of
the same assembly at the recorded joint values."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import trimesh

import newton

from .model import build_model, build_robot_xml, place_mounts, pose_matrix

ROOT = Path(__file__).resolve().parents[3]
MESH = int(newton.GeoType.MESH)


@dataclass(frozen=True)
class VisualPart:
    name: str
    vertices: np.ndarray        # (n, 3) in the part's frame
    faces: np.ndarray
    vertex_colors: np.ndarray
    body: int                   # Newton body index
    local: np.ndarray           # 4 x 4 part frame in the body frame


def _rgba(geom) -> np.ndarray:
    return np.fromstring(geom.get("rgba", "0.5 0.5 0.5 1"), sep=" ")


def _dae(path: Path):
    """A COLLADA link mesh with its material colours (vertices in the link frame)."""
    scene = trimesh.load(path, force="scene", process=False)
    verts, faces, colors, offset = [], [], [], 0
    for node in scene.graph.nodes_geometry:
        transform, name = scene.graph[node]
        g = scene.geometry[name]
        v = np.asarray(g.vertices, float) @ transform[:3, :3].T + transform[:3, 3]
        c = np.asarray(getattr(getattr(g.visual, "material", None), "main_color", (184, 189, 198, 255)), float)[:3]
        c = c / 255.0 if c.max() > 1.0 else c
        verts.append(v)
        faces.append(np.asarray(g.faces, np.int32) + offset)
        colors.append(np.repeat(c[None], len(v), 0))
        offset += len(v)
    return np.concatenate(verts).astype(np.float32), np.concatenate(faces), np.concatenate(colors)


class RobotVisuals:
    def __init__(self, cfg: dict):
        root = build_robot_xml(ROOT / "demos", keep_visual=True)
        world = root.find("worldbody")
        place_mounts(world, cfg["robot"]["source_mounts"])
        colour, label = {}, {}
        for body in world.iter("body"):
            name = body.get("name", "")
            for geom in list(body.findall("geom")):
                visual = geom.get("contype") == "0" and geom.get("conaffinity") == "0"
                if not visual:
                    if name == "base_link" and geom.get("mesh") and "vis_base" not in colour:
                        geom.set("name", "vis_base")
                        colour["vis_base"] = _rgba(geom)[:3]
                    continue
                if int(geom.get("group", "0")) >= 3 or _rgba(geom)[3] <= 0 or geom.get("type") != "mesh":
                    body.remove(geom)
                    continue
                tag = f"vis_{len(colour):03d}"
                part = geom.get("name") or geom.get("mesh") or "geom"
                label[tag] = f"robot/{name.split('_')[0]}_sharpa/{part}_{len(colour):03d}"
                geom.set("name", tag)
                colour[tag] = _rgba(geom)[:3]
        self.model, index = build_model(ET.tostring(root, encoding="unicode"), "cpu")
        m = self.model
        shape_body, xf, scale = m.shape_body.numpy(), m.shape_transform.numpy(), m.shape_scale.numpy()
        parts = []
        for tag, rgb in colour.items():
            i = index.shape[tag]
            mesh = m.shape_source[i]
            v = (np.asarray(mesh.vertices, float) * scale[i]).astype(np.float32)
            f = np.asarray(mesh.indices, np.int32).reshape(-1, 3)
            parts.append(VisualPart(label.get(tag, "robot/dual_arm_base"), v, f, np.repeat(rgb[None], len(v), 0),
                                    int(shape_body[i]), pose_matrix(xf[i])))
        visual_dir = ROOT / cfg["robot"]["fr3_visual_mesh_dir"]
        for side in ("left", "right"):
            for link in range(8):
                v, f, c = _dae(visual_dir / f"link{link}.dae")
                parts.append(VisualPart(f"robot/{side}_fr3/link{link}", v, f, c,
                                        index.body[f"{side}_fr3v2_link{link}"], np.eye(4)))
        self.parts = parts
        jn = [str(label).split("/")[-1] for label in m.joint_label]
        self.coord = {n: int(index.q_start[j]) for j, n in enumerate(jn)}
        self.state = m.state()

    def poses(self, rec: dict, frames) -> np.ndarray:
        """(frames, parts, 4, 4) world poses at the recorded robot joint values."""
        names = [str(n) for n in rec["joint_names"]]
        cols = np.array([self.coord[n] for n in names])
        q = self.model.joint_q.numpy().copy()
        out = np.zeros((len(frames), len(self.parts), 4, 4), np.float32)
        for k, f in enumerate(frames):
            q[cols] = rec["q"][f]
            self.state.joint_q.assign(q)
            newton.eval_fk(self.model, self.state.joint_q, self.state.joint_qd, self.state)
            bq = self.state.body_q.numpy()
            for j, part in enumerate(self.parts):
                out[k, j] = pose_matrix(bq[part.body]) @ part.local
        return out
