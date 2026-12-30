"""FR3 + Sharpa fingers close free scissors through a cuttable elastic sheet."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from numbers import Integral

import mujoco
import numpy as np
import torch
import warp as wp

from litchisim.engine.backend.custom.sheet_batch import summary
from litchisim.engine.backend.custom.device import cuda_device
from .device_contact import BladeContact
from .device_robot import Servo
import trimesh
from scipy.spatial.transform import Rotation, Slerp

from .material import CuttableCard
from .blades import blade_segments, handle_part
from .robot import RobotController, assemble, text


def smooth(value):
    value = np.clip(value, 0, 1)
    return value*value*(3-2*value)


class ScissorsCuttingWorld:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dt = float(cfg["sim"]["dt"])
        self.substeps = int(cfg["sim"]["substeps"])
        if self.dt <= 0 or self.substeps < 1:
            raise ValueError("positive dt and substeps are required")
        self.num_envs = n = cfg["sim"].get("num_envs", 1)
        if not isinstance(n, Integral) or isinstance(n, bool) or n < 1:
            raise ValueError("sim.num_envs must be a positive integer")
        self.actions = np.asarray(cfg["control"].get("actions", np.tile([1., 0., 0., 0.], (n, 1))), np.float32)
        if (self.actions.shape != (n, 4) or not np.isfinite(self.actions).all()
                or np.any((self.actions[:, 0] < 0.) | (self.actions[:, 0] > 1.))):
            raise ValueError("control.actions requires closure in [0, 1] and three finite offsets per world")
        self.device = cuda_device(cfg["sim"].get("device", "cuda:0"))
        if float(cfg["control"]["close_duration_s"]) <= 0:
            raise ValueError("closing duration must be positive")
        if float(cfg["control"]["finger_torque_limit_Nm"]) <= 0:
            raise ValueError("finger torque limit must be positive")
        self.h = self.dt/self.substeps
        self.cache = Path(cfg["assets"]["cache_dir"]).resolve()
        self.cache.mkdir(parents=True, exist_ok=True)
        self.asset_dir = Path(cfg["assets"]["scissors_directory"]).resolve()
        self.tool_position = np.asarray(cfg["scissors"]["pivot_position"], float)
        self.tool_rotation = Rotation.from_euler("xyz", cfg["scissors"]["euler_deg"], degrees=True)
        self.tool_path = cfg['control'].get('tool_path', [])
        if self.tool_path:
            self.path_times = np.asarray([p['time_s'] for p in self.tool_path], float)
            self.path_offsets = np.asarray([p['offset_m'] for p in self.tool_path], float)
            if (self.path_times[0] != 0 or np.any(np.diff(self.path_times) <= 0)
                    or self.path_offsets.shape != (len(self.tool_path), 3)
                    or not np.isfinite(self.path_offsets).all() or not np.isfinite(self.path_times).all()):
                raise ValueError('tool_path needs finite increasing times from zero and XYZ offsets')
        self._grip_calibration()
        self.root, names = assemble(cfg, self.h)
        self._add_scissors()
        self._add_workpiece()
        self.xml_path = self.cache/"scene.xml"
        ET.ElementTree(self.root).write(self.xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.robot = RobotController(self.model, self.data, names, cfg["control"])
        self.hinge_q = int(self.model.joint("scissors_hinge").qposadr[0])
        self.data.qpos[self.hinge_q] = float(cfg["scissors"]["initial_opening_rad"])
        self.bottom = self.model.body("scissors_bottom").id
        self.top = self.model.body("scissors_top").id
        p, R, _ = self.target(0)
        lower, upper = self.model.jnt_range[self.robot.hand_joints].T
        if np.any((self.seated_fingers < lower) | (self.seated_fingers > upper)):
            raise ValueError("seated finger angles must be within hand joint limits")
        self.robot.initialize(p, R, self.seated_fingers)
        with wp.ScopedDevice(self.device):
            self.card = CuttableCard(self.model, self.data, cfg["material"], self.card_center,
                                     self.card_rotation, self.device, self.num_envs)
        self.robot_bodies = {i for i in range(self.model.nbody)
                             if self.model.body(i).name.startswith(("left_", "right_"))}
        if not cfg["control"].get("hand_tool_contact", True):
            for i in range(self.model.ngeom):
                if int(self.model.geom_bodyid[i]) in (self.bottom, self.top):
                    self.model.geom_conaffinity[i] &= ~1
                    self.model.geom_contype[i] = 0
        self.trace = []
        self.grip_force = 0.0
        self.top_grip_force = self.bottom_grip_force = 0.0
        self.peak_grip_force = 0.0
        self.palm_error = 0.0
        self.phase = "grasp"
        with wp.ScopedDevice(self.device):
            self.servo = Servo(self, self.device)
            self.card.contact = BladeContact(self.card, self.servo.cuda.data)
            self.reset()
        if np.any(self.card.batch.mesh.info.numpy()["components"] != 1):
            raise AssertionError('each workpiece must start as one connected sheet')

    def tool_goal(self, time_s):
        if not self.tool_path:
            return self.tool_position
        return self.tool_position+np.array([np.interp(time_s, self.path_times, self.path_offsets[:, axis])
                                            for axis in range(3)])

    def _grip_calibration(self):
        # Targets are expressed relative to the lower handle, in hand MJCF order.
        grasp = self.cfg["control"]["grasp"]

        def vectors(field, size, poses=("open", "closed")):
            values = np.asarray([grasp[pose][field] for pose in poses], dtype=float)
            if values.shape != (len(poses), size) or not np.isfinite(values).all():
                raise ValueError(f"each grasp {field} needs {size} finite values")
            return values

        self.relative_positions = vectors("palm_position_m", 3)
        self.relative_slerp = Slerp([0, 1], Rotation.from_quat(vectors("palm_quat_xyzw", 4)))
        fingers = (("thumb", 5), ("index", 4), ("middle", 4), ("ring", 4), ("pinky", 5))
        joints = np.hstack([vectors(f"{finger}_rad", size, ("seated", "open", "closed"))
                            for finger, size in fingers])
        self.seated_fingers, self.grips = joints[0], joints[1:]

    def _add_scissors(self):
        assets, world = self.root.find("asset"), self.root.find("worldbody")
        custom = ET.SubElement(self.root, 'custom')
        ET.SubElement(custom, 'numeric', name='blade_face_gap',
                      data=str(self.cfg['scissors'].get('blade_face_gap_m', .00003)))
        urdf = ET.parse(self.asset_dir/"scissors/scissors.urdf").getroot()
        bottom = ET.SubElement(world, "body", name="scissors_bottom", pos=text(self.tool_position),
                               quat=text(self.tool_rotation.as_quat()[[3, 0, 1, 2]]))
        ET.SubElement(bottom, "freejoint", name="scissors_free")
        top = ET.SubElement(bottom, "body", name="scissors_top")
        ET.SubElement(top, "joint", name="scissors_hinge", axis="0 0 -1", range="0 .85",
                      damping=".0005", frictionloss=".001", armature=".000005",
                      solreffriction=".002 1", solimpfriction=".9999 .9999 .001")
        for label, body in [("bottom", bottom), ("top", top)]:
            link = urdf.find(f"link[@name='{label}']")
            inertia = link.find("inertial")
            values = inertia.find("inertia")
            ET.SubElement(body, "inertial", pos=inertia.find("origin").get("xyz"),
                          mass=inertia.find("mass").get("value"),
                          fullinertia=" ".join(values.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
            source = trimesh.load(self.asset_dir/f"scissors/{label}.obj", force="mesh", process=False)
            source.apply_scale(.001)
            centers = source.triangles_center[:, 0]
            blades = blade_segments(label, face_gap=float(self.cfg['scissors'].get('blade_face_gap_m', .00003)))
            for region, selected, rgba in [("handle", centers < .005, ".12 .2 .3 1"),
                                            ("blade", centers >= .005, ".72 .75 .8 1")]:
                part = (source.submesh([np.flatnonzero(selected)], append=True, repair=False) if region == 'handle'
                        else trimesh.util.concatenate(blades))
                path = self.cache/f"{label}_{region}.obj"
                part.export(path)
                name = f"scissors_{label}_{region}"
                ET.SubElement(assets, "mesh", name=name, file=str(path))
                ET.SubElement(body, "geom", name=name, type="mesh", mesh=name,
                              rgba=rgba, contype="0", conaffinity="0", group="1", mass="0")
            for index, collision in enumerate(link.findall("collision")):
                mesh = collision.find("geometry/mesh")
                name = f"collision_{label}_{index}"
                original = trimesh.load(self.asset_dir/'scissors'/mesh.get('filename'), force='mesh', process=False)
                handle = handle_part(original)
                if handle is None:
                    continue
                path = self.cache/f'{name}.obj'
                handle.export(path)
                ET.SubElement(assets, "mesh", name=name,
                              file=str(path))
                ET.SubElement(body, "geom", name=name, type="mesh", mesh=name,
                              contype="2", conaffinity="5", group="3", mass="0",
                              friction="1.3 .003 .0001")
            for index, blade in enumerate(blades):
                name = f'blade_collision_{label}_{index}'
                path = self.cache/f'{name}.obj'
                blade.export(path)
                ET.SubElement(assets, 'mesh', name=name, file=str(path))
                ET.SubElement(body, 'geom', name=name, type='mesh', mesh=name, contype='2', conaffinity='5',
                              group='3', mass='0', friction='.3 .001 .0001')
        ET.SubElement(self.root.find("contact"), "exclude", body1="scissors_bottom", body2="scissors_top")

    def _add_workpiece(self):
        cfg, world = self.cfg["material"], self.root.find("worldbody")
        # One initially connected elastic sheet, no fixed/offcut bodies.
        self.card_center = self.tool_position + np.asarray(cfg["center_from_pivot_m"])
        self.card_rotation = Rotation.from_euler('xyz', cfg.get('euler_deg', [0, 0, 0]), degrees=True).as_matrix()
        width, length, thick = (float(cfg[k]) for k in ("width_m", "length_m", "thickness_m"))
        center = self.card_center
        ET.SubElement(world, "geom", name="bench", type="box", pos=".36 0 .30", size=".25 .35 .025",
                      rgba=".29 .31 .34 1", contype="4", conaffinity="15")
        ET.SubElement(world, "geom", name="floor", type="plane", pos="0 0 -.01", size="1.5 1.2 .01",
                      rgba=".15 .17 .2 1", contype="4", conaffinity="15")
        for index, (x, y) in enumerate((x, y) for x in [.16, .56] for y in [-.29, .29]):
            ET.SubElement(world, "geom", name=f"bench_leg_{index}", type="box",
                          pos=text([x, y, .1325]), size=".018 .018 .1425",
                          rgba=".18 .2 .23 1", contype="4", conaffinity="15")
        # Clamp only the far end in material coordinates, independent of cuts.
        jaw_center = center+self.card_rotation @ [0, length*.45, 0]
        fixture_quat = Rotation.from_matrix(self.card_rotation).as_quat()[[3, 0, 1, 2]]
        for sign in [-1, 1]:
            ET.SubElement(world, "geom", name=f"card_jaw_{sign}", type="box",
                          pos=text(jaw_center+self.card_rotation @ [0, 0, sign*(.003+thick/2)]),
                          quat=text(fixture_quat),
                          size=text([width/2+.004, .004, .003]), rgba=".18 .2 .23 1",
                          contype="4", conaffinity="15")
        ET.SubElement(world, "geom", name="fixture_post", type="box",
                      pos=text([jaw_center[0], jaw_center[1]+.007, (.325+jaw_center[2])/2]),
                      size=text([.008, .008, (jaw_center[2]-.325)/2]),
                      rgba=".2 .22 .25 1", contype="4", conaffinity="15")

    def target(self, t):
        cfg = self.cfg["control"]
        close = smooth((t-float(cfg["close_start_s"]))/float(cfg["close_duration_s"]))
        if not cfg.get("close_enabled", True):
            close = 0.0
        self.phase = "grasp" if t < cfg["close_start_s"] else "cut" if close < 1 and cfg.get("close_enabled", True) else "hold"
        relative = (1-close)*self.relative_positions[0]+close*self.relative_positions[1]
        R = self.tool_rotation*self.relative_slerp(close)
        position = self.tool_goal(t)+self.tool_rotation.apply(relative)
        fingers = (1-close)*self.grips[0]+close*self.grips[1]
        # Optional bounded preload changes robot targets only.
        fingers = fingers + close*np.asarray(cfg.get("closing_preload_rad", [0]*22))
        return position, R.as_matrix(), fingers

    def reset(self, mask=None):
        """Reset all worlds or those selected by a device bool vector."""
        if mask is not None and (not isinstance(mask, wp.array) or mask.device != self.device
                                 or mask.dtype != wp.bool or mask.shape != (self.num_envs,)):
            raise ValueError("reset mask must be a CUDA Warp bool vector with one entry per world")
        with wp.ScopedDevice(self.device):
            self.servo.reset(mask)
            self.card.batch.reset(self.servo.cuda.data.time, mask)
        if mask is None:
            self.trace.clear()
        self._observed = -1

    def set_action(self, action):
        """Latch CUDA float32 [closure fraction, dx, dy, dz] for each servo."""
        params = self.servo.params
        policy = None
        if isinstance(action, torch.Tensor):
            if not action.is_cuda or action.dtype != torch.float32 or not action.is_contiguous():
                raise ValueError("scissors_action must be a contiguous CUDA float32 tensor")
            policy = wp.stream_from_torch(torch.cuda.current_stream(action.device))
            if policy.device != self.device:
                raise ValueError("action tensor belongs to another CUDA device")
            wp.get_stream(self.device).wait_stream(policy)
            action = wp.from_torch(action)
        if (not isinstance(action, wp.array) or action.device != self.device or action.dtype != wp.float32
                or action.shape != (self.num_envs, 4) or not action.is_contiguous):
            raise ValueError("expected a contiguous (num_envs, 4) float32 action on the simulation GPU")
        wp.copy(params.action, action)
        if policy is not None:
            # Permit an immediate in-place policy update after the device copy.
            policy.wait_stream(wp.get_stream(self.device))

    def step(self, action=None):
        with wp.ScopedDevice(self.device):
            if action is not None:
                self.set_action(action)
            for _ in range(self.substeps):
                self.servo.step()
            self.card.batch.score()

    def observe(self):
        steps = self.servo.cuda.steps
        if self._observed == steps:
            return
        self.servo.observe(self)
        self.card.observe()
        self._observed = steps
        if self.trace and self.data.time < self.trace[-1]["time_s"]:
            self.trace.clear()
        if self.data.time and (not self.trace or self.trace[-1]["time_s"] != self.data.time):
            self.trace.append(self._metrics())

    def metrics(self):
        self.observe()
        return self._metrics()

    def _metrics(self):
        return {"time_s": float(self.data.time), "phase": self.phase,
                "opening_rad": float(self.data.qpos[self.hinge_q]),
                "grip_force_N": self.grip_force, "top_grip_force_N": self.top_grip_force,
                "bottom_grip_force_N": self.bottom_grip_force,
                "palm_error_m": self.palm_error,
                "tool_position_error_m": float(np.linalg.norm(self.data.xpos[self.bottom]-self.tool_goal(float(self.data.time)))),
                **self.card.metrics()}

    def scores(self):
        """Independent grading on every world, including the original peak tests."""
        if self.model.nu or self.model.neq:
            raise AssertionError("scissors may have no actuator or attachment equality")
        servo = self.servo
        batch = self.card.batch
        info = batch.mesh.info.numpy()
        result = summary(batch)
        trace = servo.trace.numpy()
        work = servo.work.params.state.numpy()
        rigid = servo.cuda
        overflow = rigid.data.overflow.numpy()
        sweep = servo.work.sweep.hulls.invalid.numpy().reshape(self.num_envs, -1).max(axis=1)
        strain = batch.op.peak_strain.numpy()
        errors = batch.op.failed.numpy()
        drift = trace["tool_peak"]
        grip = trace["peak"]
        valid = ((info["invalid"] == 0) & (errors == 0) & (trace["invalid"] == 0)
                 & (trace["step"]+trace["reset_step"] == rigid.steps) & (work["invalid"] == 0)
                 & (sweep == 0) & (rigid.invalid.numpy() == 0)
                 & ((overflow.astype(np.int64) & ~rigid.iteration_flags) == 0)
                 & (result["area_error"] <= 1.e-10)
                 & (work["fracture"] <= work["work"]+1.e-10)
                 & (strain <= .05) & (drift <= .025))
        severed = info["detached"] >= self.card.sheet.initial_mass*self.card.cfg.get(
            "minimum_detached_mass_fraction", .15)
        success = valid & severed & (result["drop"] >= .015) & (work["peak"] > 0.) & (grip > .02)
        return dict(success=success, valid=valid, severed=severed, solver_error=errors, sweep_error=sweep,
                    mesh_error=info["invalid"], rigid_overflow=overflow, vertices=info["vertices"],
                    components=info["components"], changes=info["changes"], detached_mass_kg=info["detached"],
                    removed_area_m2=info["removed"], area_error_m2=result["area_error"],
                    mass_kg=result["mass"], drop_m=result["drop"], severed_time_s=info["severed"],
                    peak_strain=strain, peak_drift_m=drift, peak_grip_N=grip, peak_brake_Nm=work["peak"],
                    peak_contact_N=self.card.contact.params.peak.numpy(), cut_work_J=work["work"],
                    fracture_work_J=work["fracture"], contact_count_peak=self.card.contact.params.size.numpy())

    def verify(self):
        scores = self.scores()
        failed = np.flatnonzero(~scores["success"])
        if len(failed):
            first = {key: value[failed[0]].item() for key, value in scores.items()}
            raise AssertionError(f"{len(failed)} failed scissors worlds {failed[:10].tolist()}, first {first}")
        return self.metrics()
