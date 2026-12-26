"""Conservative clearance for both articulated hands and arms in the workcell."""

import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .parcels import _mesh_asset, _vec


_ARM = ("shoulder", "elbow", "wrist", "forearm", "hand")
_STATION = ("source_", "feed_", "lane_", "scan_", "target_", "rack_", "shelf_", "bin_")
MIN_CLEARANCE_M = .003


class WorkcellClearance:
    """Compare conservative link hulls and solid station envelopes in solved poses."""

    def __init__(self, robot_parts, fixtures):
        self.indices = [
            i for i, (name, *_) in enumerate(robot_parts)
            if name.startswith("wuji_") or any(fragment in name for fragment in _ARM)
        ]
        self.links = [robot_parts[i] for i in self.indices]
        self.fixtures = [part for part in fixtures if part.name.startswith(_STATION)]
        root = ET.Element("mujoco", model="workcell_clearance")
        assets = ET.SubElement(root, "asset")
        world = ET.SubElement(root, "worldbody")
        for part in self.fixtures:
            rotation = Rotation.from_euler("z", part.yaw).as_quat()[[3, 0, 1, 2]]
            ET.SubElement(world, "geom", name=part.name, type="box", pos=_vec(part.center),
                          size=_vec(np.asarray(part.size) * .5), quat=_vec(rotation))
        mins, maxs = [], []
        for name, _, points, _, _ in self.links:
            _mesh_asset(assets, name, points)
            body = ET.SubElement(world, "body", name=name, mocap="true")
            ET.SubElement(body, "geom", name=name, type="mesh", mesh=name)
            mins.append(points.min(axis=0))
            maxs.append(points.max(axis=0))
        self.centers = (np.array(maxs) + np.array(mins)) * .5
        self.half = (np.array(maxs) - np.array(mins)) * .5
        self.model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
        self.data = mujoco.MjData(self.model)
        self.link_ids = [self.model.geom(link[0]).id for link in self.links]
        self.fixture_ids = [self.model.geom(part.name).id for part in self.fixtures]
        self.fixture_centers = np.array([part.center for part in self.fixtures])
        half = np.array([part.size for part in self.fixtures]) * .5
        yaws = np.array([part.yaw for part in self.fixtures])[:, None]
        rotations = Rotation.from_euler("z", yaws).as_matrix()
        self.fixture_half = np.einsum("nij,nj->ni", abs(rotations), half)
        self.minimum_m = .025
        self.closest = None

    def check(self, poses):
        positions, quats = zip(*(poses[i] for i in self.indices), strict=True)
        rotations = Rotation.from_quat(quats).as_matrix()
        centers = np.einsum("nij,nj->ni", rotations, self.centers) + positions
        half = np.einsum("nij,nj->ni", abs(rotations), self.half)
        delta = np.abs(centers[:, None] - self.fixture_centers[None, :])
        near = (delta < half[:, None] + self.fixture_half[None, :] + .025).all(axis=2)
        if not near.any():
            return
        self.data.mocap_pos[:] = positions
        self.data.mocap_quat[:] = np.asarray(quats)[:, [3, 0, 1, 2]]
        mujoco.mj_kinematics(self.model, self.data)
        nearest = .025
        pair = None
        for i, j in np.argwhere(near):
            distance = mujoco.mj_geomDistance(
                self.model, self.data, self.link_ids[i], self.fixture_ids[j], .025, None,
            )
            if distance < nearest:
                nearest = distance
                pair = self.links[i][0], self.fixtures[j].name
        if nearest < self.minimum_m:
            self.minimum_m, self.closest = nearest, pair
        if nearest < MIN_CLEARANCE_M:
            raise RuntimeError(f"arm/fixture clearance {pair}: {1000 * nearest:.2f} mm")
