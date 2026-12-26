"""Record the solved actuator positions and task signals at simulation rate."""

import mujoco
import numpy as np


class Trajectory:
    def __init__(self, robot, dt):
        body_joints = [
            joint for index in range(robot.model.njnt)
            if (joint := robot.model.joint(index)).type[0] == mujoco.mjtJoint.mjJNT_HINGE
            and "_hand_" not in joint.name
        ]
        self.body_adrs = [int(joint.qposadr[0]) for joint in body_joints]
        hand_joints = [
            hand.model.joint(i).name
            for hand in (robot.right, robot.left)
            for i in range(hand.model.njnt)
        ]
        self.names = [joint.name for joint in body_joints] + hand_joints
        self.dt = dt
        self.joints = []
        self.root = []
        self.wrist = []
        self.grasp = []
        self.phase = []
        self.held = []
        self.slots = []
        self.sorted = []
        self.garment_center = []
        self.garment_slip = []

    def snapshot(self, cell):
        robot = cell.robot
        # Use the same articulation state as the visual and colliding geometry.
        robot.visual_poses()
        self.joints.append(np.r_[robot.data.qpos[self.body_adrs],
                                 robot.right.data.qpos, robot.left.data.qpos])
        self.root.append(robot.data.qpos[:7].copy())
        self.wrist.append(np.r_[robot.data.xpos[robot.wrist], robot.data.xquat[robot.wrist]])
        self.grasp.append(robot.pinch.copy())
        phase = "complete" if cell.done() else (
            cell.stage.name if cell.stage is not None else "ready"
        )
        self.phase.append(phase)
        self.held.append(cell.parcels.held if cell.parcels.held is not None else -1)
        self.slots.append(cell.command.slot_id if cell.command is not None else 0)
        self.sorted.append(len(cell.sorted))
        self.garment_center.append([cell.parcels.garment_points(i).mean(axis=0)
                                    for i in cell.parcels.garments])
        self.garment_slip.append([cell.parcels.data.qpos[coords].mean()
                                  for coords in cell.parcels.garment_slip.values()])

    def save(self, path, cell):
        np.savez_compressed(
            path,
            schema=np.array("litchisim.put_wall.trajectory.v1"),
            dt_s=np.float64(self.dt),
            time_s=np.arange(len(self.joints), dtype=np.float64) * self.dt,
            joint_names=np.array(self.names),
            joint_pos_rad=np.asarray(self.joints, dtype=np.float32),
            root_xyz_wxyz=np.asarray(self.root, dtype=np.float32),
            right_wrist_xyz_wxyz=np.asarray(self.wrist, dtype=np.float32),
            right_grasp_position_m=np.asarray(self.grasp, dtype=np.float32),
            phase=np.array(self.phase),
            held_package_index=np.asarray(self.held, dtype=np.int16),
            target_slot=np.asarray(self.slots, dtype=np.int16),
            sorted_count=np.asarray(self.sorted, dtype=np.int16),
            package_barcode=np.array([package.barcode for package in cell.packages]),
            package_product=np.array([package.product for package in cell.packages]),
            package_form=np.array([package.form for package in cell.packages]),
            garment_package_index=np.asarray(list(cell.parcels.garments), dtype=np.int16),
            garment_center_xyz_m=np.asarray(self.garment_center, dtype=np.float32).reshape(len(self.joints), -1, 3),
            garment_longitudinal_slip_m=np.asarray(self.garment_slip, dtype=np.float32),
            scan_time_s=np.array([time for time, _ in cell.events]),
            scan_slot=np.array([command.slot_id for _, command in cell.events], dtype=np.int16),
        )
