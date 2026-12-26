"""MuJoCo-only IK and motor primitives shared by native and observed controllers."""
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.robot.dynamic_dual_sharpa import Adapter
from .tools.previz_robot import _compiled_mesh


def smooth(t):
    s = np.clip(t, 0, 1)
    return s * s * (3 - 2 * s)


def opposed_reference(m, adapter, reference, finger_ids, pads, *, flat=False, middle_flexion=None, hand_shape="pinch"):
    """Set the modeled housing-clear pinch and return its two support points."""
    if hand_shape not in ("pinch", "tripod"):
        raise ValueError(f"Unsupported hand_shape {hand_shape!r}")
    if middle_flexion is None:
        middle_flexion = 1.2 if hand_shape == "tripod" else 0.0
    if flat:
        # Keep the unused distal housings clear of the horizontal film edge.
        for finger in ("middle", "ring", "pinky"):
            if finger == "middle" and hand_shape == "tripod":
                joints_cfg = (("MCP_FE", middle_flexion), ("PIP", 0.80), ("DIP", 0.35))
            elif finger == "middle" and middle_flexion <= 0.05:
                joints_cfg = (("MCP_FE", middle_flexion), ("PIP", 0.25), ("DIP", 0.15))
            else:
                joints_cfg = (("MCP_FE", middle_flexion if finger == "middle" else 1.2), ("PIP", 1.35), ("DIP", 0.95))
            for joint, angle in joints_cfg:
                reference[m.joint(f"right_{finger}_{joint}").qposadr] = angle
    # Coupon-calibrated opposition, adjusted on the full hand for housing clearance.
    joints = [i for i in finger_ids if m.joint(i).name.startswith(("right_thumb_", "right_index_"))]
    reference[joints] = [
        1.713336,
        0.204783,
        -0.063452,
        0.320055,
        0.017061,
        0.511958,
        0.026119,
        0.985852,
        0.290646,
    ]
    poses = adapter.poses(reference)
    d = adapter.data
    points = np.empty(6)
    distance = mj.mj_geomDistance(m, d, *pads, 0.05, points)
    if not 0 < distance < 0.0002:
        raise ValueError("Calibrated opposing pad clearance must be between zero and 0.2 mm")
    a, b = points.reshape(2, 3)
    for i, finger in enumerate(("thumb", "index")):
        housing = m.geom("right_" + finger + "_DP").id
        if mj.mj_geomDistance(m, d, housing, pads[1 - i], 0.05, None) < 0.002:
            raise ValueError("The opposing housing obstructs pad contact")
    return poses, a, b


def _estimate_seam_frame(scene):
    """Estimate horizontal seam direction and centroid from the measured strip excluding the tab."""
    strip = np.asarray(scene["strip"], dtype=float)
    center = np.asarray(scene["center"], dtype=float)
    mean = strip.mean(0)
    tip_axis = np.linalg.svd(strip - mean, full_matrices=False)[2][0]
    if tip_axis @ (center - mean) < 0:
        tip_axis = -tip_axis
    projection = (strip - mean) @ tip_axis
    far = strip[projection < projection.max() - 0.050]
    pts = far if len(far) >= 12 else strip
    centroid = pts.mean(0)
    axis = np.linalg.svd(pts - centroid, full_matrices=False)[2][0]
    if np.dot(axis, centroid - center) < 0:
        axis = -axis
    xy = axis[:2]
    norm = float(np.linalg.norm(xy))
    if norm < 1e-9:
        return 0.0, centroid
    xy = xy / norm
    yaw = float(np.arctan2(xy[0], -xy[1]))
    return yaw, centroid


class PeelKinematics:
    """Cartesian approach and pull using the measured material patch and robot Jacobians."""

    # Settled strip body centroids measured at frame 192 in unperturbed T0 and T2_flat.
    _NOMINAL_STRIP_BODY_XY = {
        False: np.array([0.4816, -0.1060], dtype=float),
        True: np.array([0.4930, -0.1110], dtype=float),
    }
    _PEEL_VECTORS = {
        "nominal": ((0.0, -0.035, 0.055), (0.012, -0.475, 0.095), (0.0, -0.22, 0.035)),
        "gentle_arc": ((0.0, -0.045, 0.050), (0.008, -0.485, 0.110), (0.0, -0.22, 0.035)),
        "flat_peel": ((-0.015, -0.045, 0.045), (-0.005, -0.485, 0.115), (0.0, -0.22, 0.040)),
    }

    def __init__(
        self,
        rig,
        scene,
        *,
        flat_insertion_m=None,
        middle_flexion=None,
        bounded_ik=False,
        left_shift=(0.0, 0.0),
        pose_adapt=False,
        shut_force_n=10.0,
        approach_bow_m=0.0,
        flat_aim_mode="auto",
        flat_hand_shape="pinch",
        peel_profile="nominal",
        left_press_force_limit_n: float = 25.0,
        max_press_depth_m: float = 0.015,
        left_press_force_target_n: float = 20.0,
    ):
        if flat_aim_mode not in ("auto", "index_top", "thumb_top", "angled"):
            raise ValueError(f"Unsupported flat_aim_mode {flat_aim_mode!r}")
        if peel_profile not in self._PEEL_VECTORS:
            raise ValueError(f"Unsupported peel_profile {peel_profile!r}")
        if not (np.isfinite(shut_force_n) and 1.0 <= shut_force_n <= 15.0):
            raise ValueError(f"shut_force_n must be in [1.0, 15.0], got {shut_force_n!r}")
        for value in (left_press_force_limit_n, max_press_depth_m, left_press_force_target_n):
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Press limits and target must be finite and positive")
        self.left_press_force_limit_n = float(left_press_force_limit_n)
        self.left_press_force_target_n = min(left_press_force_target_n, np.nextafter(left_press_force_limit_n, 0.))
        self.max_press_depth_m = float(max_press_depth_m)
        self.rig = rig
        m = rig.robot
        self.ik = Adapter(m, rig.open_q)
        self.ref = rig.reference.copy()
        patch_center, normal = scene["center"], scene["normal"]
        self.flat = abs(normal[2]) > 0.65
        self.pose_adapt = bool(pose_adapt)
        self.flat_aim_mode = flat_aim_mode
        self.flat_hand_shape = flat_hand_shape
        self.shut_force_n = float(shut_force_n)
        self.bounded_ik = bool(bounded_ik) and (not self.flat or self.pose_adapt)
        self.seam_yaw, self.strip_body_centroid = _estimate_seam_frame(scene) if self.pose_adapt else (0.0, None)
        self.seam_rot = Rotation.from_euler("z", self.seam_yaw)
        self.peel_vectors = self.seam_rot.apply(self._PEEL_VECTORS[peel_profile])
        hover_local = np.array([.045 if self.bounded_ik and not self.flat else .07, 0., .035])
        self.arc_bow = self.seam_rot.apply([0., -approach_bow_m, 0.])
        self.hover_offset = self.seam_rot.apply(hover_local) + self.arc_bow
        self.home = rig.open_q.copy()
        self.pad = [m.geom("right_" + f + "_elastomer").id for f in ("thumb", "index")]
        poses, a, b = opposed_reference(
            m,
            self.ik,
            self.ref,
            rig.hand["right"],
            self.pad,
            flat=self.flat,
            middle_flexion=middle_flexion,
            hand_shape=flat_hand_shape,
        )
        d = self.ik.data
        self.support = [(p - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3) for g, p in zip(self.pad, (a, b))]
        self.center = (a + b) / 2
        self.axis = (b - a) / np.linalg.norm(b - a)
        self.right_tcp = poses["right"]
        self.left_tcp = poses["left"].copy()
        self.left_tcp[:3] += [0.075, 0.106, -0.029]
        lx, ly = float(left_shift[0]), float(left_shift[1])
        if self.pose_adapt:
            c_nom = self._NOMINAL_STRIP_BODY_XY[self.flat]
            rel_xy = np.array([self.left_tcp[0] - c_nom[0] + lx, self.left_tcp[1] - c_nom[1] + ly, 0.0])
            shifted = self.seam_rot.apply(rel_xy)
            self.left_tcp[0] = float(self.strip_body_centroid[0] + shifted[0])
            self.left_tcp[1] = float(self.strip_body_centroid[1] + shifted[1])
            self.left_tcp[3:] = (self.seam_rot * Rotation.from_quat(self.left_tcp[3:])).as_quat()
        elif lx or ly:
            self.left_tcp[0] += lx
            self.left_tcp[1] += ly
        self.release_frame = None
        self.press_depth = 0.0
        self.left = self.ref.copy()
        for _ in range(4):
            self.ik._ik("left", self.left_tcp, self.left)
        self.pre = self.ref.copy()
        # A flat tab admits entry from its edge; leave room for both curved pad flanks.
        half_gap = 0.021 if self.flat else 0.012
        goal = np.array([self.center - half_gap * self.axis, self.center + half_gap * self.axis])
        ids = rig.hand["right"]
        for _ in range(60):
            self.ik._forward(self.pre)
            d = self.ik.data
            pts = self.tips(d)
            jac = []
            for pt, pad in zip(pts, self.pad):
                jp = np.zeros((3, m.nv))
                mj.mj_jac(m, d, jp, None, pt, m.geom_bodyid[pad])
                jac.append(jp[:, ids])
            J = np.vstack(jac)
            err = (goal - pts).ravel()
            self.pre[ids] = np.clip(
                self.pre[ids] + J.T @ np.linalg.solve(J @ J.T + np.eye(6) * 1e-5, err), *m.jnt_range[ids].T
            )
        self.shut = self.ref.copy()
        self.ik._forward(self.ref)
        d = self.ik.data
        tau = np.zeros(m.nv)
        # Opposed outward reactions at the calibrated support points.
        for sign, pad, pt in zip((-1, 1), self.pad, (a, b)):
            mj.mj_applyFT(m, d, sign * self.shut_force_n * self.axis, np.zeros(3), pt, m.geom_bodyid[pad], tau)
        self.shut[ids] = np.clip(self.shut[ids] - tau[ids] / m.actuator_gainprm[ids, 0], *m.jnt_range[ids].T)
        self.right_colliders = [g for g in range(m.ngeom)
                                if (m.geom_contype[g] or m.geom_conaffinity[g])
                                and m.body(m.geom_bodyid[g]).name.startswith("right_")]
        self.support_geoms = [g for g in range(m.ngeom) if m.geom(g).name in
                              ("support_0", "support_1", "support_2", "support_3")]
        self.tabletop = self.flat and not any(m.geom(g).name == "support_3" for g in self.support_geoms)
        self.buckle = None
        platen = self.ik.data.geom("support_1")
        self.surface_z = float(platen.xpos[2] + m.geom_size[platen.id, 2])
        self.locate(patch_center, normal, scene["base"], scene["strip"], flat_insertion_m)
        self.target_init = self.target.copy()
        self.start = self.approach_seed.copy()
        self.start[rig.arm["left"]] = self.left[rig.arm["left"]]
        self.start[rig.hand["left"]] = self.ref[rig.hand["left"]]
        self.last = self.start.copy()

    def approach_points(self, edge_lift_m):
        lead = self.target + .065 * self.reach
        points = [lead + self.hover_offset, lead + self.hover_offset / 2 + self.arc_bow,
                  lead, self.target]
        if self.flat and edge_lift_m:
            points.append(self.target + [0., 0., edge_lift_m])
        return points

    def tips(self, d):
        return np.array(
            [d.geom_xpos[g] + d.geom_xmat[g].reshape(3, 3) @ p for g, p in zip(self.pad, self.support)]
        )

    def locate(self, patch_center, n, base, strip, flat_insertion_m):
        self.target = patch_center.copy()
        reach = self.target - base
        if not self.flat:
            reach[:2] *= min(1., 0.06 * abs(reach[2]) / max(np.linalg.norm(reach[:2]), 1e-12))
        else:
            n_unit = n / max(float(np.linalg.norm(n)), 1e-12)
            projected = reach - float(np.dot(reach, n_unit)) * n_unit
            if float(np.linalg.norm(projected)) >= 1e-6:
                reach = projected
        length = np.linalg.norm(reach)
        if not np.isfinite(length) or length < 1e-8:
            raise ValueError("Patch center and base do not define a usable approach direction")
        self.reach = reach / length
        # A horizontal tab needs room for the lower pad beyond the board. A standing
        # tab admits further insertion from above without touching the board.
        self.insertion_m = 0.013 - 0.010 * abs(n[2])
        if self.flat and flat_insertion_m is not None:
            if not 0 <= flat_insertion_m <= .025:
                raise ValueError("Flat insertion must fit the measured 25 mm patch")
            self.insertion_m = flat_insertion_m
        if self.tabletop:
            self._plan_shear_buckle(patch_center)
            return
        if self.flat:
            m = self.rig.robot
            shelf = self.ik.data.geom("support_3")
            self.shelf_max = shelf.xpos + abs(shelf.xmat.reshape(3, 3)) @ m.geom_size[shelf.id]
            # Reserve 11.5 mm for the inboard sweep of the opposing DP housings.
            # Limit insertion to the free span left after that sweep and 7 mm clearance.
            if self.reach[0] > 0:
                span = (self.target[0] - self.shelf_max[0] - .0185) / self.reach[0]
                self.insertion_m = np.clip(span, 0., self.insertion_m)
        self.target -= self.insertion_m * self.reach
        choices = []
        m = self.rig.robot
        gids = [g for g in self.rig.geoms if m.body(m.geom_bodyid[g]).name.startswith("right_")]
        if not self.flat:
            # Wrist orientation and elbow branch taught at the measured upright-tab grip.
            # Only motor targets are taught. Material, contact and fracture remain dynamic.
            taught = self.seam_rot * Rotation.from_quat([0.900134, 0.192380, -0.385980, -0.061390])
            self.rot = taught * Rotation.from_quat(self.right_tcp[3:]).inv()
            q = self.ref.copy()
            q[self.rig.arm["right"]] = [
                1.409004,
                1.324402,
                -0.176408,
                -1.314713,
                -0.017633,
                1.585723,
                -2.788012,
            ]
            lead = 0.065 * self.reach
            offset = self.hover_offset
            errors = []
            overlaps = []
            for delta in (0.0, lead / 2, lead, lead + offset / 2, lead + offset):
                point = self.target + delta
                q = self.solve(point, self.pre, q)
                pose = self.ik.poses(q)["right"]
                errors.append(np.linalg.norm(pose[:3] - self.goal(point)[:3]))
                mjcf.kinematics(m, self.ik.data)
                overlaps.extend(max(0.0, -c.dist) for c in self.ik.data.contact)
            self.path_error_m = max(errors)
            self.rigid_overlap_m = max(overlaps, default=0.0)
            self.approach_seed = q
            return
        # Check the free-edge approach corridor against the measured material.
        # A casing or curled finger reaching the edge before the open jaws folds the tab.
        strip_tree = cKDTree(strip)
        casing = {}
        for g in gids:
            if g not in self.pad:
                verts, _ = _compiled_mesh(m, g)
                casing[g] = verts[:: max(1, len(verts) // 70)]
        # Transformed geom AABBs bound every hand surface, including the fingertips.
        local = m.geom_aabb[gids].reshape(-1, 2, 3)
        n_up = n if n[2] >= 0 else -n
        if self.flat_aim_mode == "index_top":
            aims = (
                n_up,
                Rotation.from_euler("y", 15, degrees=True).apply(n_up),
                Rotation.from_euler("y", -15, degrees=True).apply(n_up),
                Rotation.from_euler("y", 26, degrees=True).apply(n_up),
                Rotation.from_euler("y", -26, degrees=True).apply(n_up),
                Rotation.from_euler("x", 15, degrees=True).apply(n_up),
                Rotation.from_euler("x", -15, degrees=True).apply(n_up),
            )
        elif self.flat_aim_mode == "thumb_top":
            aims = (
                -n_up,
                Rotation.from_euler("y", 15, degrees=True).apply(-n_up),
                Rotation.from_euler("y", -15, degrees=True).apply(-n_up),
                Rotation.from_euler("y", 26, degrees=True).apply(-n_up),
                Rotation.from_euler("y", -26, degrees=True).apply(-n_up),
                Rotation.from_euler("x", 15, degrees=True).apply(-n_up),
                Rotation.from_euler("x", -15, degrees=True).apply(-n_up),
            )
        elif self.flat_aim_mode == "angled":
            aims = (
                Rotation.from_euler("y", 22, degrees=True).apply(n_up),
                Rotation.from_euler("y", -22, degrees=True).apply(n_up),
                Rotation.from_euler("y", 32, degrees=True).apply(n_up),
                Rotation.from_euler("y", -32, degrees=True).apply(n_up),
                Rotation.from_euler("y", 22, degrees=True).apply(-n_up),
                Rotation.from_euler("y", -22, degrees=True).apply(-n_up),
                Rotation.from_euler("x", 20, degrees=True).apply(-n_up),
                Rotation.from_euler("x", -20, degrees=True).apply(-n_up),
            )
        else:
            aims = (
                n,
                -n,
                Rotation.from_euler("y", 22, degrees=True).apply(n),
                Rotation.from_euler("y", -22, degrees=True).apply(n),
                Rotation.from_euler("y", 22, degrees=True).apply(-n),
                Rotation.from_euler("y", -22, degrees=True).apply(-n),
            )
        for aim in aims:
            align = Rotation.align_vectors([aim], [self.axis])[0]
            for twist in np.arange(0, 360, 15):
                self.rot = Rotation.from_rotvec(aim * np.radians(twist)) * align
                q = self.solve(self.target, self.pre, self.ref, coarse=True)
                achieved = self.ik.poses(q)["right"]
                goal = self.goal(self.target)
                err = (
                    np.linalg.norm(achieved[:3] - goal[:3])
                    + np.linalg.norm(
                        (Rotation.from_quat(achieved[3:]) * Rotation.from_quat(goal[3:]).inv()).as_rotvec()
                    )
                    * 0.1
                )
                d = self.ik.data
                # Keep the palm and curled fingers outside the support edge.
                rot = d.geom_xmat[gids].reshape(-1, 3, 3)
                boxes = d.geom_xpos[gids] + (rot @ local[:, 0, :, None]).squeeze(-1)
                lower = boxes - (abs(rot) @ local[:, 1, :, None]).squeeze(-1)
                low = lower[:, 2].min()
                cost = 100 * err + 100 * max(0, 0.184 - low) - 0.13 * low - 0.02 * achieved[2]
                shell = np.concatenate(
                    [v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] for g, v in casing.items()]
                )
                corridor = np.concatenate(
                    [shell + self.reach * advance for advance in (0.0, 0.012, 0.028, 0.045)]
                )
                near = strip_tree.query(corridor, distance_upper_bound=0.009)[0].min()
                palm_lead = (achieved[:3] - self.target) @ self.reach
                cost += 300 * max(0.0, 0.006 - near) + 12 * max(0.0, 0.045 - palm_lead)
                margin, depth = self.flat_clearances(q, pinch=True)
                cost += 1200 * max(0., .006 - margin) + 2000 * depth
                cost += 300 * max(0., .010 - margin)
                choices.append((cost, self.rot))
        # Continue from the gripping branch to the hover, then check it in the
        # execution direction. A reachable isolated grasp pose can have an
        # unreachable hover on the chosen elbow branch.
        best = None
        for cost, rotation in sorted(choices, key=lambda c: c[0])[:32]:
            if best is not None and best[0] <= cost:
                break
            self.rot = rotation
            grip = self.solve(self.target, self.pre, self.ref)
            q = grip.copy()
            lead = 0.065 * self.reach
            offset = self.hover_offset
            errors = []
            clearance = []

            def waypoint(delta, approach=True):
                nonlocal q
                desired = self.target + delta
                q = self.solve(desired, self.pre, q)
                achieved = self.ik.poses(q)["right"]
                goal = self.goal(desired)
                angle = (Rotation.from_quat(achieved[3:]) * Rotation.from_quat(goal[3:]).inv()).magnitude()
                errors.append(np.linalg.norm(achieved[:3] - goal[:3]) + 0.1 * angle)
                margin, depth = self.flat_clearances(q)
                clearance.append(max(depth, -margin))
                return not approach or margin >= .004

            mid = lead + offset / 2 + self.arc_bow
            if not all(waypoint(delta) for delta in (lead / 2, lead, mid, lead + offset)):
                continue
            start = q.copy()
            if not all(waypoint(delta) for delta in (mid, lead, lead / 2, np.zeros(3))):
                continue
            for delta in (
                self.seam_rot.apply([0, -0.035, 0.055]),
                self.seam_rot.apply([0.01, -0.23, 0.09]),
                self.seam_rot.apply([0.012, -0.51, 0.15]),
                self.seam_rot.apply([0.012, -0.63, 0.17]),
                self.seam_rot.apply([0.012, -0.73, 0.185]),
            ):
                waypoint(delta, approach=False)
            quality = cost + 500 * max(errors) + 2000 * max(clearance)
            if best is None or quality < best[0]:
                best = (quality, rotation, start, max(errors), max(clearance))
        if best is None:
            raise ValueError("No flat approach with 4 mm support clearance")
        _, self.rot, self.approach_seed, self.path_error_m, self.rigid_overlap_m = best
        self.flat_min_target_z = float(self.target[2] - 0.0015)

    def bimanual_clearance(self, limit=.05):
        m, d = self.rig.robot, self.ik.data
        right = np.asarray(self.right_colliders)
        clearance = limit
        for left in self.rig.geoms:
            if not m.body(m.geom_bodyid[left]).name.startswith("left_"):
                continue
            delta = d.geom_xpos[right] - d.geom_xpos[left]
            near = np.linalg.norm(delta, axis=1) < m.geom_rbound[right] + m.geom_rbound[left] + clearance
            for geom in right[near]:
                clearance = min(clearance, mj.mj_geomDistance(m, d, left, geom, clearance, None))
        return clearance

    def reacquire_waypoints(self, target, *, edge_lift_m=0., min_bimanual_clearance_m=.016):
        if np.shape(target) != (3,) or not np.all(np.isfinite(target)):
            return None
        lead = target + .065 * self.reach
        points = [lead + .5 * self.hover_offset + self.arc_bow, lead, target]
        if self.flat and edge_lift_m:
            points.append(target + [0., 0., edge_lift_m])
        q = self.last
        for point in points:
            q = self.solve(point, self.pre, q)
            self.ik.poses(q)
            if self.support_clearance()[0] < .004 or self.bimanual_clearance() < min_bimanual_clearance_m:
                return None
        return points

    def _plan_shear_buckle(self, center):
        m = self.rig.robot
        hand = self.ref.copy()
        ids = self.rig.hand["right"]
        hand[ids] = 0.
        for j in ids:
            if m.joint(j).name.startswith(("right_middle_", "right_ring_", "right_pinky_")):
                self.pre[j] = self.ref[j] = self.shut[j] = 0.
        for name, angle in (("index_MCP_FE", .85), ("index_PIP", .20),
                            ("thumb_CMC_FE", .60), ("thumb_CMC_AA", .15)):
            hand[m.joint("right_" + name).qposadr] = angle
        self.ik.poses(hand)
        d = self.ik.data
        verts = _compiled_mesh(m, self.pad[1])[0]
        index = verts @ d.geom_xmat[self.pad[1]].reshape(3, 3).T + d.geom_xpos[self.pad[1]] - self.center
        inward = self.left_tcp[:3] - center
        inward[2] = 0.
        length = np.linalg.norm(inward)
        if length < 1e-6:
            raise ValueError("Tabletop anchor and tab must define a horizontal shear direction")
        inward /= length
        td = center - .006 * inward
        td[2] = self.surface_z
        tcp_ref = Rotation.from_quat(self.right_tcp[3:])
        roll = Rotation.from_rotvec(inward * np.radians(12))
        # Reject orientations with insufficient elastomer exposure before solving IK.
        housing = m.geom("right_index_DP").id
        dp = (_compiled_mesh(m, housing)[0] @ d.geom_xmat[housing].reshape(3, 3).T
              + d.geom_xpos[housing] - self.center)
        for yaw, pitch, tilt in ((-150, 60, 90), (150, 60, 90), (-120, 60, 90),
                                 (-150, 45, 90), (150, 45, 90), (-150, 75, 90)):
            rot = self.seam_rot * Rotation.from_euler("ZYX", [yaw, pitch, tilt], degrees=True) * tcp_ref.inv()
            vertical = rot.inv().apply([0., 0., 1.])
            bottom = np.argmin(index @ vertical)
            if (dp @ vertical).min() - index[bottom] @ vertical <= .0013:
                continue
            origin = td - rot.apply(index[bottom])
            self.buckle = SimpleNamespace(q_open=hand, rot=rot, origin=origin, touchdown_pt=td,
                                          d_in=inward, shear_m=.018, max_preload_m=.00115)
            self.rot = roll * rot
            self.target = td + .018 * inward + [0., 0., .015]
            q = self.tabletop_buckle_pose(0., .030, self.ref)
            start = q.copy()
            for shear, height, capture in ((0., 0., 0.), (.018, -.0011, 0.),
                                           (.018, -.0011, .5), (.018, -.0011, 1.)):
                q = self.tabletop_buckle_pose(shear, height, q, capture=capture, closure=capture*.7)
                self.ik.poses(q)
                if not self.tabletop_clear(q) or self.bimanual_clearance() < .016:
                    break
                if capture == 0.:
                    dist = mj.mj_geomDistance(m, d, self.pad[1], m.geom("support_1").id, .05, None)
                    if abs(dist - height) > .0001:
                        break
            else:
                self.approach_seed = start
                return
        raise ValueError("No clearance-checked tabletop shear and capture pose")

    def tabletop_clear(self, q):
        """Allow virtual preload only for the index elastomer against the platen."""
        m, d = self.rig.robot, self.ik.data
        self.ik.poses(q)
        platen = m.geom("support_1").id
        for support in self.support_geoms:
            for geom in self.right_colliders:
                floor = (-self.buckle.max_preload_m if geom == self.pad[1] and
                         support == platen else .00015)
                if mj.mj_geomDistance(m, d, support, geom, .002, None) <= floor:
                    return False
        return True

    def tabletop_buckle_pose(self, shear, height, seed, *, capture=0., closure=0.):
        b = self.buckle
        origin = b.origin + shear * b.d_in + [0., 0., max(-b.max_preload_m, height)]
        rot = Rotation.from_rotvec(b.d_in * np.radians(12 * capture)) * b.rot
        point = origin + capture * (self.target - origin)
        # Reach the calibrated open opposition before bringing the thumb across the index housing.
        opposition = min(1., capture / .75)
        squeeze = max(0., (capture - .75) / .25)
        hand = (b.q_open + opposition * (self.pre - b.q_open)
                + self.tabletop_pinch_hand(squeeze * closure) - self.pre)
        return self.solve_pose(point, rot, hand, seed)

    def tabletop_pinch_hand(self, closure):
        # The reference has opposed pad surfaces. Reserve the last fifth for virtual preload.
        if closure <= .8:
            return self.pre + (closure / .8) * (self.ref - self.pre)
        return self.ref + ((closure - .8) / .2) * (self.shut - self.ref)

    def support_clearance(self, limit=.025):
        """Measure the closest right collider to a workpiece support at the current FK."""
        m, d = self.rig.robot, self.ik.data
        closest = limit
        pair = None
        for g in self.support_geoms:
            # Sphere/box lower bound rejects distant geoms before the exact mesh query.
            offsets = (d.geom_xpos[self.right_colliders] - d.geom_xpos[g]) @ d.geom_xmat[g].reshape(3, 3)
            outside = np.maximum(abs(offsets) - m.geom_size[g], 0.)
            radii = m.geom_rbound[self.right_colliders] + limit
            for idx in np.flatnonzero(np.einsum("ij,ij->i", outside, outside) <= radii**2):
                r = self.right_colliders[idx]
                dist = mj.mj_geomDistance(m, d, g, r, limit, None)
                if dist < closest:
                    closest, pair = dist, (m.geom(g).name, m.geom(r).name)
        return closest, pair

    def flat_clearances(self, q, *, pinch=False):
        from .coap_env import _grasp_pad_pair

        m, d = self.rig.robot, self.ik.data
        minimum, depth = .025, 0.
        trial = q.copy()
        ids = self.rig.hand["right"]
        closures = (0., .35, .55, .75, 1.) if pinch else (0., 1.)
        for closure in closures:
            trial[ids] = self.pre[ids] + closure * (self.shut[ids] - self.pre[ids])
            d.qpos[:] = trial
            mj.mj_kinematics(m, d)
            mj.mj_collision(m, d)
            minimum = min(minimum, self.support_clearance()[0])
            for c in d.contact:
                if c.dist < 0 and any(g in self.right_colliders for g in c.geom):
                    names = tuple(m.geom(g).name for g in c.geom)
                    if not _grasp_pad_pair(names):
                        depth = max(depth, -c.dist)
        return minimum, depth

    def goal(self, pt):
        pos = pt + self.rot.apply(self.right_tcp[:3] - self.center)
        rot = self.rot * Rotation.from_quat(self.right_tcp[3:])
        return np.r_[pos, rot.as_quat()]

    def solve(self, pt, hand, seed, *, coarse=False):
        return self.solve_pose(pt, self.rot, hand, seed, coarse=coarse)

    def solve_pose(self, pt, rot, hand, seed, *, coarse=False):
        goal = np.r_[pt + rot.apply(self.right_tcp[:3] - self.center),
                     (rot * Rotation.from_quat(self.right_tcp[3:])).as_quat()]
        q = seed.copy()
        q[self.rig.arm["left"]] = self.left[self.rig.arm["left"]]
        q[self.rig.hand["right"]] = hand[self.rig.hand["right"]]
        for _ in range(4):
            self.ik._ik("right", goal, q)
            q[:] = np.clip(q, *self.rig.robot.jnt_range.T)
        if self.bounded_ik and not coarse:
            q = self.correct_ik(q, seed, goal)
        return q

    def correct_ik(self, q, seed, goal):
        """Recover an FK-verified solution when the unconstrained DLS branch leaves joint bounds."""
        from scipy.optimize import least_squares

        ids = self.rig.arm["right"]
        target_rotation = Rotation.from_quat(goal[3:])
        def residual(full):
            pose = self.ik.poses(full)["right"]
            angle = (target_rotation * Rotation.from_quat(pose[3:]).inv()).as_rotvec()
            return np.r_[pose[:3] - goal[:3], .10 * angle]

        if np.linalg.norm(residual(q)) <= .002:
            return q
        trial = q.copy()
        def evaluate(arm):
            trial[ids] = arm
            return residual(trial)
        lo, hi = self.rig.robot.jnt_range[ids].T
        fit = least_squares(evaluate, np.clip(seed[ids], lo, hi), bounds=(lo,hi),
                            max_nfev=45, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        if np.linalg.norm(fit.fun) < np.linalg.norm(residual(q)):
            q[ids] = fit.x
        return q

    def update_press(self, load_n, *, target_n, min_depth_m=-.012):
        """Update left-arm press depth from a world-axis reaction in newtons."""
        # At 24 Hz the 0.5 mm per-tick bound gives 12 mm/s.
        delta = np.clip((target_n - load_n) * 0.00008, -0.0005, 0.0005)
        if load_n >= self.left_press_force_limit_n:
            delta = -0.0005
        self.press_depth = np.clip(self.press_depth + delta, min_depth_m, self.max_press_depth_m)
        press = self.left_tcp.copy()
        press[2] -= self.press_depth
        self.ik._ik("left", press, self.left)

    def command(
        self,
        i,
        vertical,
        measured,
        bilateral,
        broken,
        ties,
        *,
        drop_target=None,
        opening=None,
        edge_lift_m=0.,
        carry_frames=42,
        closure=None,
        release_point_override=None,
    ):
        if i < 60:
            return self.home + (self.start - self.home) * smooth((i + 1) / 60)
        self.update_press(vertical, target_n=self.left_press_force_target_n)
        # Follow the free tab as the other palm settles the bag. Freeze on opposition.
        target = self.target
        tracking = i < 144 and (not self.flat or (not self.tabletop and not bilateral)) and broken < ties
        if tracking:
            target = 0.8 * self.target + 0.2 * (measured - self.insertion_m * self.reach)
            if self.flat:
                lo = max(self.shelf_max[0] + .008, self.target_init[0] - .004)
                hi = self.target_init[0] + .006
                if lo > hi:
                    target = self.target.copy()
                else:
                    target[0] = np.clip(target[0], lo, hi)
                    target[1] = np.clip(target[1], self.target_init[1] - .005, self.target_init[1] + .005)
                    target[2] = max(target[2], self.flat_min_target_z, self.shelf_max[2] - .0005)
        u = smooth((i - 60) / 40)
        slide = smooth((i - 100) / 27)
        grip = smooth((i - 127) / 24)
        lift = smooth((i - 162) / 30)
        peel = smooth((i - 192) / 120)
        follow_through = smooth((i - 310) / 78)
        v_lift, v_peel, v_follow = self.peel_vectors
        pt = (
            target
            + self.hover_offset * (1 - u)
            + 0.065 * self.reach * (1 - slide)
            + v_lift * lift
            + v_peel * peel
            + v_follow * follow_through
        )
        if edge_lift_m and self.flat:
            # Lift the inserted lower pad through the free edge before closing.
            pt[2] += edge_lift_m * smooth((i - 122) / 12) * (1 - lift)
        hand = self.pre + (self.shut - self.pre) * (grip if closure is None else closure)
        if self.release_frame is None and broken == ties:
            self.release_frame = i
            self.release_point = pt.copy()
            self.release_hand = self.last.copy()
        if self.release_frame is not None:
            # Carry the detached strip back over the worktop before opening the jaws.
            elapsed = i - self.release_frame
            drop = self.release_point.copy()
            drop[1] = max(drop[1], -0.26)
            drop[2] = min(drop[2], 0.21)
            if drop_target is not None:
                drop = drop_target
            pt = self.release_point + (drop - self.release_point) * smooth(elapsed / carry_frames)
            if release_point_override is not None:
                pt = np.asarray(release_point_override, dtype=float)
            opening = smooth((elapsed - 42) / 18) if opening is None else opening
            hand = self.release_hand + (self.pre - self.release_hand) * opening
        q = self.solve(pt, hand, self.last)
        if tracking and self.flat:
            self.ik.poses(q)
            if self.support_clearance()[0] < .0035:
                q = self.solve(pt + (self.target - target), hand, self.last)
                target = self.target
        self.target = target
        self.last = q
        return self.last


def patch_masks(pattern):
    strip = pattern["piece"] == 2
    u, v = pattern["uv"].T
    edge = strip & (u < .025)
    return (edge & (v > pattern["L"] + .053),
            edge & (v > pattern["L"] + .038) & (v < pattern["L"] + .046), strip)


def patch_scene(film, patch, base, strip):
    points = film[patch]
    center = points.mean(0)
    normal = np.linalg.svd(points - center)[2][-1]
    normal *= np.sign(normal[np.argmax(abs(normal))])
    return dict(center=center, normal=normal, base=film[base].mean(0), strip=film[strip])
