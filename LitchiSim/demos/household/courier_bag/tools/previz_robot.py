"""The shared dual-FR3 workcell with the official right Sharpa Wave on the right wrist, for the clay previz.

wax_apple_cut's ``DualFr3SharpaKinematics`` mounts a second official LEFT Wave on the right flange. This subclass
swaps it for the official right Wave (``../mjcf/right_sharpa_wave_with_flange.xml``, Sharpa revision 6eea427, see
``../mjcf/SOURCE.md``; meshes from ``data/runtime/sharpa_scissors/right_sharpa_wave/meshes``, the shared wrist and
flange from the left directory). The right model is the left one mirrored across its y = 0 plane joint for joint,
so every left-hand profile carries over by renaming the joints; the mount on the flange is unchanged.

It also exposes the collision solids the previz checks for penetration: each hand's authored collision meshes
(MJCF group 3, pads included), the FR3 link collision meshes and the carrier base.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from demos.food.wax_apple_cut.dual_sharpa import DualFr3SharpaKinematics, VisualPart

DEMO = Path(__file__).resolve().parents[1]
ROOT = Path(__file__).resolve().parents[4]
RIGHT_XML = DEMO / "mjcf/right_sharpa_wave_with_flange.xml"
RIGHT_MESHES = ROOT / "data/runtime/sharpa_scissors/right_sharpa_wave/meshes"
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def load_right_wave(left_mjcf: Path) -> mujoco.MjModel:
    """The official right Wave with absolute mesh paths (right meshes, the shared ones from the left folder)."""
    left_meshes = Path(left_mjcf).resolve().parent / "meshes"

    def mesh_path(match):
        path = RIGHT_MESHES / match.group(1)
        return f'file="{path if path.exists() else left_meshes / match.group(1)}"'

    return mujoco.MjModel.from_xml_string(re.sub(r'file="([^"]+)"', mesh_path, RIGHT_XML.read_text()))


def _compiled_mesh(model, geom_id):
    mesh_id = int(model.geom_dataid[geom_id])
    va, vn = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
    fa, fn = model.mesh_faceadr[mesh_id], model.mesh_facenum[mesh_id]
    return (np.asarray(model.mesh_vert[va:va + vn], np.float64).copy(),
            np.asarray(model.mesh_face[fa:fa + fn], np.int32).copy())


@dataclass(frozen=True)
class Solid:
    """One collision mesh in its own frame and where its pose comes from."""
    name: str
    side: str            # "left", "right" or "carrier"
    kind: str            # "hand", "arm" or "base"
    vertices: np.ndarray
    faces: np.ndarray
    source: str          # "left_hand_geom", "right_hand_geom" or "carrier_geom"
    source_id: int


class DualWaveKinematics(DualFr3SharpaKinematics):
    """Dual FR3 carrier, the official left Wave on the left flange and the official right Wave on the right."""

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.right_hand = load_right_wave(Path(str(cfg["sharpa_mjcf"])))
        self.right_hand_data = mujoco.MjData(self.right_hand)
        self._right_hand_qadr = {
            mujoco.mj_id2name(self.right_hand, mujoco.mjtObj.mjOBJ_JOINT, j): int(self.right_hand.jnt_qposadr[j])
            for j in range(self.right_hand.njnt)}
        parts = []
        for g in range(self.right_hand.ngeom):
            if (int(self.right_hand.geom_group[g]) >= 3 or float(self.right_hand.geom_rgba[g, 3]) <= 0.0
                    or int(self.right_hand.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH)):
                continue
            vertices, faces = _compiled_mesh(self.right_hand, g)
            name = mujoco.mj_id2name(self.right_hand, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g:03d}"
            color = np.clip(np.asarray(self.right_hand.geom_rgba[g, :3], np.float32), 0, 1)
            parts.append(VisualPart(name=f"robot/right_sharpa/{name}_{g:03d}", vertices=vertices.astype(np.float32),
                                    faces=faces, vertex_colors=np.repeat(color[None], len(vertices), axis=0),
                                    source="right_hand_geom", source_id=g))
        self.right_visual_parts = tuple(parts)
        self.all_visual_parts = tuple(self.visual_parts) + self.right_visual_parts
        self._right_pads = {}
        for finger in FINGERS:
            g = mujoco.mj_name2id(self.right_hand, mujoco.mjtObj.mjOBJ_GEOM, f"right_{finger}_elastomer")
            if g < 0:
                raise ValueError(f"official right Sharpa model is missing right_{finger}_elastomer")
            self._right_pads[finger] = (g, _compiled_mesh(self.right_hand, g)[0].mean(axis=0))
        self.set_right_hand_q(self.mirror_q(self.profile_q("OPEN")))
        self.sync_hands_to_arms()

    def arm_joint_limits(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """Return independent lower/upper joint bounds for one FR3 arm."""
        if side not in ("left", "right"):
            raise ValueError("arm side must be left or right")
        return (getattr(self, f"_{side}_lo").copy(),
                getattr(self, f"_{side}_hi").copy())

    def mirror_q(self, left_q: np.ndarray) -> np.ndarray:
        """The right-hand qpos with the same joint values as a left-hand qpos (the models mirror each other)."""
        right = np.zeros(self.right_hand.nq)
        for name, qadr in self._hand_qadr.items():
            right[self._right_hand_qadr["right_" + name[len("left_"):]]] = left_q[qadr]
        return right

    def arm_coordinates(self, side: str):
        """Return copied qpos addresses and wrist body ID for posture IK."""
        if side == "left":
            return self._left_qadr.copy(), self.left_link8_id
        if side == "right":
            return self._right_qadr.copy(), self.right_link8_id
        raise ValueError(f"unknown arm side: {side!r}")

    def set_right_hand_root_from_tcp(self, tcp_pose: np.ndarray) -> None:
        """Place the right hand alone (no arm) at a TCP pose, for grip design."""
        rotation = Rotation.from_quat(np.asarray(tcp_pose[3:], float))
        self._right_hand_root_rotation = rotation
        self._right_hand_root_pos = np.asarray(tcp_pose[:3], float) - rotation.apply((0.0, 0.0, 0.0695))

    def right_tactile_centers(self) -> dict[str, np.ndarray]:
        out = {}
        for finger, (g, centre) in self._right_pads.items():
            position, quaternion = self._right_hand_geom_pose(g)
            out[finger] = position + Rotation.from_quat(quaternion).apply(centre)
        return out

    def right_tactile_poses(self):
        return {finger: self._right_hand_geom_pose(g) for finger, (g, _) in self._right_pads.items()}

    def right_hand_geom_pose(self, geom_id: int):
        """World position and xyzw quaternion of a right-hand geometry."""
        return self._right_hand_geom_pose(geom_id)

    # collision solids
    def solids(self) -> list[Solid]:
        out = []
        hands = (("left", self.hand, "left_hand_geom"), ("right", self.right_hand, "right_hand_geom"))
        for side, model, source in hands:
            for g in range(model.ngeom):
                if int(model.geom_group[g]) < 3 or int(model.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                    continue
                vertices, faces = _compiled_mesh(model, g)
                name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or f"geom_{g:03d}"
                out.append(Solid(f"{side}_hand/{name}_{g:03d}", side, "hand", vertices, faces, source, g))
        for g in range(self.carrier.ngeom):
            body = mujoco.mj_id2name(self.carrier, mujoco.mjtObj.mjOBJ_BODY, int(self.carrier.geom_bodyid[g]))
            if int(self.carrier.geom_type[g]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            if body == "base_link":
                side, kind = "carrier", "base"
            elif re.fullmatch(r"(left|right)_fr3v2_link[0-7]", body):
                side, kind = body.split("_")[0], "arm"
            else:
                continue
            vertices, faces = _compiled_mesh(self.carrier, g)
            out.append(Solid(f"{body}", side, kind, vertices, faces, "carrier_geom", g))
        return out

    def solid_pose(self, solid: Solid) -> tuple[np.ndarray, np.ndarray]:
        """World rotation matrix and position of a solid's mesh frame."""
        if solid.source == "carrier_geom":
            return (self.carrier_data.geom_xmat[solid.source_id].reshape(3, 3).copy(),
                    self.carrier_data.geom_xpos[solid.source_id].copy())
        if solid.source == "left_hand_geom":
            position, quaternion = self.hand_geom_pose(solid.source_id)
        else:
            position, quaternion = self._right_hand_geom_pose(solid.source_id)
        return Rotation.from_quat(quaternion).as_matrix(), np.asarray(position)
