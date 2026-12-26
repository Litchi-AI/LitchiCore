"""Scripted dual-FR3 / dual-Wuji2 cherry-tomato harvesting scene."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import warp as wp
from loguru import logger

from litchisim.engine.frontend import HeadlessFrontend
from litchisim.engine.runner import DemoSetup
from litchisim.sensor import NewtonCameraSensor, PinholeCameraConfig
from litchisim.training import CameraSpec, EpisodeFrame

from .backend import CherryTomatoPickBackend
from .camera import packed_rgba_to_rgb
from .press_motion import PHASES, _scripted_state, _smoothstep
from .press_recording import CherryTomatoEpisodeRecorder, world_from_pose

CAMERA_COLOR_IMAGE = "sensors/gemini_435le/color"
CAMERA_DEPTH_IMAGE = "sensors/gemini_435le/forward_depth"
CAMERA_FRUSTUM = "sensors/gemini_435le/frustum"
WRIST_CAMERA_SIDES = ("left", "right")
WRIST_CAMERA_COLOR_IMAGES = {
    side: f"sensors/gemini_305_{side}/color" for side in WRIST_CAMERA_SIDES
}
WRIST_CAMERA_DEPTH_IMAGES = {
    side: f"sensors/gemini_305_{side}/forward_depth"
    for side in WRIST_CAMERA_SIDES
}
WRIST_CAMERA_FRUSTUMS = {
    side: f"sensors/gemini_305_{side}/frustum" for side in WRIST_CAMERA_SIDES
}


def build(cfg: dict, config_path: Path | None = None) -> DemoSetup:
    device = str(cfg["sim"].get("device", "cpu"))
    backend = CherryTomatoPickBackend(
        cfg,
        num_envs=1,
        device=device,
        randomize=False,
        config_path=config_path,
    )
    scene = backend.primary_scene
    solver = scene.solver
    camera = scene.camera
    wrist_cameras = scene.wrist_cameras
    camera_cfg = camera.sensor_cfg
    wrist_camera_cfg = wrist_cameras.sensor_cfg
    camera_sensor: NewtonCameraSensor | None = None
    wrist_camera_sensor: NewtonCameraSensor | None = None
    camera_every = 1
    wrist_camera_every = 1
    from newton.sensors import SensorCamera

    if scene.camera_sensor_enabled:
        channels = tuple(
            str(value)
            for value in camera_cfg.get("channels", ("color", "forward_depth"))
        )
        if "color" not in channels or "forward_depth" not in channels:
            raise ValueError(
                "Gemini 435Le requires color and forward_depth channels"
            )
        fixed_render_config = SensorCamera.RenderConfig(
            enable_textures=bool(camera_cfg.get("textures", True)),
            enable_shadows=bool(camera_cfg.get("shadows", True)),
            enable_ambient_lighting=bool(
                camera_cfg.get("ambient_lighting", True)
            ),
            enable_backface_culling=bool(
                camera_cfg.get("backface_culling", True)
            ),
        )
        camera_sensor = NewtonCameraSensor(
            solver.model,
            PinholeCameraConfig(
                width=camera.width,
                height=camera.height,
                camera_count=1,
                channels=channels,
                load_textures=bool(camera_cfg.get("load_textures", True)),
                intrinsic_matrices=camera.intrinsic_matrix,
            ),
            render_config=fixed_render_config,
        )
        camera_sensor.set_camera_poses(camera.position, camera.quaternion_xyzw)
        if bool(camera_cfg.get("default_light", True)):
            light_direction = np.asarray(
                camera_cfg.get("light_direction", (-1.0, 1.0, -1.0)),
                dtype=np.float32,
            )
            if light_direction.shape != (3,) or not np.isfinite(
                light_direction
            ).all():
                raise ValueError("camera sensor light_direction must be finite XYZ")
            length = float(np.linalg.norm(light_direction))
            if length <= 1.0e-8:
                raise ValueError("camera sensor light_direction must be nonzero")
            camera_sensor.native_sensor.create_default_light(
                enable_shadows=bool(camera_cfg.get("shadows", True)),
                direction=wp.vec3(*(light_direction / length)),
            )
        sample_hz = float(camera_cfg.get("sample_hz", 10.0))
        if not np.isfinite(sample_hz) or sample_hz <= 0.0:
            raise ValueError("camera sensor sample_hz must be positive")
        camera_every = max(1, round((1.0 / sample_hz) / solver.dt))
        logger.info(
            "Gemini 435Le enabled: {}x{} {:.3f}Hz, position={}, target={}",
            camera.width,
            camera.height,
            1.0 / (camera_every * solver.dt),
            camera.position.tolist(),
            camera.target.tolist(),
        )
    if scene.wrist_camera_sensor_enabled:
        channels = tuple(
            str(value)
            for value in wrist_camera_cfg.get(
                "channels", ("color", "forward_depth")
            )
        )
        if "color" not in channels or "forward_depth" not in channels:
            raise ValueError(
                "Gemini 305 wrist cameras require color and forward_depth channels"
            )
        wrist_render_config = SensorCamera.RenderConfig(
            enable_textures=bool(wrist_camera_cfg.get("textures", True)),
            enable_shadows=bool(wrist_camera_cfg.get("shadows", True)),
            enable_ambient_lighting=bool(
                wrist_camera_cfg.get("ambient_lighting", True)
            ),
            enable_backface_culling=bool(
                wrist_camera_cfg.get("backface_culling", True)
            ),
        )
        wrist_camera_sensor = NewtonCameraSensor(
            solver.model,
            PinholeCameraConfig(
                width=wrist_cameras.width,
                height=wrist_cameras.height,
                camera_count=2,
                channels=channels,
                load_textures=bool(
                    wrist_camera_cfg.get("load_textures", True)
                ),
                intrinsic_matrices=wrist_cameras.intrinsic_matrix,
            ),
            render_config=wrist_render_config,
        )
        wrist_positions, wrist_quaternions = wrist_cameras.camera_poses(
            scene.robot.tcp_poses()
        )
        wrist_camera_sensor.set_camera_poses(
            wrist_positions, wrist_quaternions
        )
        if bool(wrist_camera_cfg.get("default_light", True)):
            light_direction = np.asarray(
                wrist_camera_cfg.get("light_direction", (-1.0, 1.0, -1.0)),
                dtype=np.float32,
            )
            if light_direction.shape != (3,) or not np.isfinite(
                light_direction
            ).all():
                raise ValueError(
                    "wrist camera sensor light_direction must be finite XYZ"
                )
            length = float(np.linalg.norm(light_direction))
            if length <= 1.0e-8:
                raise ValueError(
                    "wrist camera sensor light_direction must be nonzero"
                )
            wrist_camera_sensor.native_sensor.create_default_light(
                enable_shadows=bool(wrist_camera_cfg.get("shadows", True)),
                direction=wp.vec3(*(light_direction / length)),
            )
        sample_hz = float(wrist_camera_cfg.get("sample_hz", 10.0))
        if not np.isfinite(sample_hz) or sample_hz <= 0.0:
            raise ValueError("wrist camera sensor sample_hz must be positive")
        wrist_camera_every = max(1, round((1.0 / sample_hz) / solver.dt))
        logger.info(
            "dual Gemini 305 wrist cameras enabled: {}x{} {:.3f}Hz",
            wrist_cameras.width,
            wrist_cameras.height,
            1.0 / (wrist_camera_every * solver.dt),
        )

    recording_cfg = dict(cfg.get("recording", {}) or {})
    episode_recorder: CherryTomatoEpisodeRecorder | None = None
    recording_every = 1
    if bool(recording_cfg.get("enabled", False)):
        if camera_sensor is None or wrist_camera_sensor is None:
            raise ValueError(
                "recording requires the fixed Gemini 435Le and both Gemini 305 "
                "wrist camera sensors to be enabled"
            )
        recording_hz = float(recording_cfg.get("sample_hz", 10.0))
        if not np.isfinite(recording_hz) or recording_hz <= 0.0:
            raise ValueError("recording.sample_hz must be positive")
        recording_every = max(1, round((1.0 / recording_hz) / solver.dt))
        if (
            recording_every % camera_every != 0
            or recording_every % wrist_camera_every != 0
        ):
            raise ValueError(
                "recording.sample_hz must align with and not exceed both camera "
                "sample rates"
            )
        output_value = recording_cfg.get("output_path")
        if not output_value:
            raise ValueError(
                "recording.output_path is required when recording is enabled"
            )
        output_path = Path(str(output_value)).expanduser()
        if not output_path.is_absolute():
            output_path = backend.repository_root / output_path
        joint_names = scene.robot.joint_names()
        action_names = (
            "left_tcp_x_m",
            "left_tcp_y_m",
            "left_tcp_z_m",
            "left_tcp_qx",
            "left_tcp_qy",
            "left_tcp_qz",
            "left_tcp_qw",
            "right_tcp_x_m",
            "right_tcp_y_m",
            "right_tcp_z_m",
            "right_tcp_qx",
            "right_tcp_qy",
            "right_tcp_qz",
            "right_tcp_qw",
            "left_wuji2_closure",
            "right_wuji2_closure",
        )
        episode_recorder = CherryTomatoEpisodeRecorder(
            output_path,
            seed=int(recording_cfg.get("seed", 42)),
            object_ids=(
                str(cfg["scene"]["target_name"]),
                str(cfg["scene"]["support_name"]),
                "branch",
            ),
            cameras={
                "gemini_435le": CameraSpec(
                    image_size=(camera.height, camera.width),
                    intrinsics=camera.intrinsic_matrix,
                    distortion=np.zeros(5, dtype=np.float64),
                    world_from_camera=world_from_pose(
                        camera.position, camera.quaternion_xyzw
                    ),
                    metadata={
                        "device": "Orbbec Gemini 435Le",
                        "pose_convention": "opengl",
                        "depth_field": "gemini_435le_depth_m",
                        "clipping_range_m": list(camera.clipping_range_m),
                    },
                ),
                **{
                    f"gemini_305_{side}": CameraSpec(
                        image_size=(wrist_cameras.height, wrist_cameras.width),
                        intrinsics=wrist_cameras.intrinsic_matrix,
                        distortion=np.zeros(5, dtype=np.float64),
                        metadata={
                            "device": "Orbbec Gemini 305",
                            "mount": f"{side}_wuji2_wrist",
                            "pose_convention": "opengl",
                            "depth_field": f"gemini_305_{side}_depth_m",
                            "world_from_camera_field": (
                                f"world_from_gemini_305_{side}"
                            ),
                            "optical_position_in_wrist_m": (
                                wrist_cameras.local_positions[side].tolist()
                            ),
                            "optical_quat_in_wrist_xyzw": (
                                wrist_cameras.local_quaternions_xyzw[
                                    side
                                ].tolist()
                            ),
                            "clipping_range_m": list(
                                wrist_cameras.clipping_range_m
                            ),
                        },
                    )
                    for side in WRIST_CAMERA_SIDES
                },
            },
            metadata={
                "coordinate_system": "right_handed_z_up",
                "quaternion_order": "xyzw",
                "sample_hz": 1.0 / (recording_every * solver.dt),
                "physics_dt_s": solver.dt,
                "joint_names": list(joint_names),
                "joint_position_order": (
                    "left_fr3_7,left_wuji2_20,right_fr3_7,right_wuji2_20"
                ),
                "action_names": list(action_names),
                "action_representation": (
                    "left/right TCP pose targets plus Wuji2 closure targets"
                ),
                "phase_names": list(PHASES),
                "tactile_field": dict(cfg.get("tactile_field", {})),
                "contact_force_order": [
                    *(f"left_{finger}" for finger in scene.robot.tactile_fingers),
                    *(f"right_{finger}" for finger in scene.robot.tactile_fingers),
                ],
                "camera_streams": [
                    "gemini_435le",
                    "gemini_305_left",
                    "gemini_305_right",
                ],
                "depth_units": "m",
            },
            overwrite=bool(recording_cfg.get("overwrite", False)),
            auto_increment=bool(recording_cfg.get("auto_increment", True)),
        )
        logger.info(
            "cherry-tomato episode recorder enabled: {:.3f}Hz -> {}",
            1.0 / (recording_every * solver.dt),
            episode_recorder.output_path,
        )
    render = cfg.get("render", {}) or {}
    every = int(render.get("every", 1))
    state = {
        "phase": "approach",
        "last_phase": None,
        "detached_hold_left": None,
        "detached_time": None,
        "detached_position": None,
        "camera_frame": 0,
        "camera_samples": 0,
        "camera_color": None,
        "camera_depth": None,
        "camera_valid_depth_pixels": 0,
        "wrist_camera_samples": 0,
        "wrist_camera_color": {side: None for side in WRIST_CAMERA_SIDES},
        "wrist_camera_depth": {side: None for side in WRIST_CAMERA_SIDES},
        "wrist_camera_valid_depth_pixels": {
            side: 0 for side in WRIST_CAMERA_SIDES
        },
        "record_previous_joint_q": None,
        "record_previous_time": None,
        "record_pending_action": None,
    }
    camera_frustum = camera.frustum_lines()

    def register(frontend) -> None:
        for visual in scene.indoor_visuals:
            frontend.add_mesh(visual.name, visual.vertices, visual.indices,
                              color=visual.color, solid=True)
            frontend.update_pose(visual.name, np.zeros(3), np.array([0., 0., 0., 1.]))
            frontend.set_source_metadata(visual.name, {
                "role": "environment", "dynamic": False, "collision": False,
            })
        colors = {
            "branch": (0.16, 0.48, 0.12),
            "tomato": (0.88, 0.035, 0.025),
            "support_tomato": (0.76, 0.045, 0.035),
        }
        visual_names = (
            tuple(scene.visual_meshes)
            if scene.visual_meshes
            else ("branch", "tomato", "support_tomato")
        )
        for name in visual_names:
            visual = scene.visual_meshes.get(name)
            body_name = visual.body_name if visual is not None else name
            index = scene.indices[body_name]
            beam = scene.cluster.visual_beams.get(name) if scene.cluster else scene.flexible_pedicel
            bending = beam is not None and name == beam.visual_name
            add = frontend.add_deformable_mesh if bending else frontend.add_mesh
            add(
                name,
                (
                    visual.vertices
                    if visual is not None
                    else solver.mesh_local_vertices(index)
                ),
                visual.faces if visual is not None else solver.mesh_local_faces(index),
                color=colors.get(body_name, (0.88, 0.035, 0.025)),
                solid=True,
                normals=visual.normals if visual is not None and not bending else None,
                texcoords=visual.uvs if visual is not None else None,
                albedo_texture=visual.texture if visual is not None else None,
            )
            frontend.set_source_metadata(
                name,
                {
                    "role": "environment" if name == "branch" else "object",
                    "dynamic": body_name != "branch" or bending,
                    "quaternion_order": "xyzw",
                    "visual_asset": (
                        "user_supplied_cherry_tomato_branch_02"
                        if visual is not None
                        else "procedural_fallback"
                    ),
                },
            )
        for part in scene.robot.visual_parts:
            frontend.add_mesh(
                part.name,
                part.vertices,
                part.faces,
                color=(1.0, 1.0, 1.0),
                solid=True,
                vertex_colors=part.vertex_colors,
            )
            frontend.set_source_metadata(
                part.name,
                {
                    "role": "robot",
                    "kinematic": True,
                    "robot": "dual_fr3_wuji_hand2_beta2",
                    "quaternion_order": "xyzw",
                },
            )
        for part in camera.visual_parts:
            frontend.add_mesh(
                part.name,
                part.vertices,
                part.faces,
                color=part.color,
                solid=True,
            )
            frontend.set_source_metadata(
                part.name,
                {
                    "role": "sensor",
                    "dynamic": False,
                    "device": "Orbbec Gemini 435Le",
                    "pose_source": "photo_derived_yaml_calibration",
                    "quaternion_order": "xyzw",
                },
            )
        for part in wrist_cameras.visual_parts:
            frontend.add_mesh(
                part.name,
                part.vertices,
                part.faces,
                color=part.color,
                solid=True,
            )
            frontend.set_source_metadata(
                part.name,
                {
                    "role": "sensor",
                    "dynamic": True,
                    "device": "Orbbec Gemini 305",
                    "mount": f"{part.side}_wuji2_wrist",
                    "pose_source": "photo_derived_yaml_extrinsic",
                    "quaternion_order": "xyzw",
                },
            )
        frontend.add_camera(
            "cameras/gemini_435le",
            width=camera.width,
            height=camera.height,
            intrinsic_matrix=camera.intrinsic_matrix,
            horizontal_aperture=1.0,
            vertical_aperture=float(camera.height / camera.width),
            focal_length=float(camera.intrinsic_matrix[0, 0] / camera.width),
            clipping_range_m=camera.clipping_range_m,
            pose_convention="opengl",
        )
        for side in WRIST_CAMERA_SIDES:
            frontend.add_camera(
                f"cameras/gemini_305_{side}",
                width=wrist_cameras.width,
                height=wrist_cameras.height,
                intrinsic_matrix=wrist_cameras.intrinsic_matrix,
                horizontal_aperture=1.0,
                vertical_aperture=float(
                    wrist_cameras.height / wrist_cameras.width
                ),
                focal_length=float(
                    wrist_cameras.intrinsic_matrix[0, 0]
                    / wrist_cameras.width
                ),
                clipping_range_m=wrist_cameras.clipping_range_m,
                pose_convention="opengl",
            )
        frontend.add_lines(
            CAMERA_FRUSTUM,
            n_strips=8,
            points_per_strip=2,
            color=(0.20, 0.72, 1.0),
            radius=0.0007,
        )
        for side in WRIST_CAMERA_SIDES:
            frontend.add_lines(
                WRIST_CAMERA_FRUSTUMS[side],
                n_strips=8,
                points_per_strip=2,
                color=(0.92, 0.65, 0.18),
                radius=0.0005,
            )
        if camera_sensor is not None:
            frontend.add_image(CAMERA_COLOR_IMAGE, kind="color", visible=True)
            frontend.add_image(CAMERA_DEPTH_IMAGE, kind="depth", visible=True)
            frontend.add_scalar(
                "sensors/gemini_435le/valid_depth_pixels", visible=False
            )
        if wrist_camera_sensor is not None:
            for side in WRIST_CAMERA_SIDES:
                frontend.add_image(
                    WRIST_CAMERA_COLOR_IMAGES[side],
                    kind="color",
                    visible=True,
                )
                frontend.add_image(
                    WRIST_CAMERA_DEPTH_IMAGES[side],
                    kind="depth",
                    visible=True,
                )
                frontend.add_scalar(
                    f"sensors/gemini_305_{side}/valid_depth_pixels",
                    visible=False,
                )
        for name in (
            "phase_index",
            "attachment_load",
            "attachment_force_N",
            "attachment_torque_Nm",
            "detached",
            "support_ready",
            "grasped",
            "harvest_distance_m",
            "pedicel_tip_deflection_mm",
            "pedicel_small_strain_ratio",
            "post_detach_lift_m",
            "left_contact_N",
            "left_thumb_target_N",
            "left_index_target_N",
            "left_middle_target_N",
            "opposed_target_N",
            "right_contact_N",
            "ik_failed",
        ):
            frontend.add_scalar(
                f"task/{name}",
                visible=name in {"attachment_load", "harvest_distance_m"},
            )
        if scene.cluster is not None:
            for name in scene.cluster.names:
                frontend.add_scalar(f"task/{name}/load", visible=False)
                frontend.add_scalar(f"task/{name}/detached", visible=False)
        frontend.set_sequence_metadata(
            {
                "demo": "cherry_tomato_pick",
                "coordinate_system": "right_handed_z_up",
                "quaternion_order": "xyzw",
                "robot": "dual FR3 + official left/right Wuji Hand 2 Beta2",
                "robot_kinematics": "official with-mount roots attached to FR3 link8",
                "contact_geometry": (
                    "Wuji2 pads and all finger links" if cfg["robot"].get("finger_link_contacts")
                    else "Wuji2 pads and distal links"
                ),
                "cameras": (
                    "fixed Orbbec Gemini 435Le plus left/right wrist-mounted "
                    "Orbbec Gemini 305 RGB-D"
                ),
                "camera_pose_source": "supplied laboratory photographs; YAML-adjustable",
                "camera_resolution": [camera.width, camera.height],
                "camera_intrinsics": camera.intrinsic_matrix.tolist(),
                "camera_clipping_range_m": list(camera.clipping_range_m),
                "wrist_camera_resolution": [
                    wrist_cameras.width,
                    wrist_cameras.height,
                ],
                "wrist_camera_intrinsics": (
                    wrist_cameras.intrinsic_matrix.tolist()
                ),
                "wrist_camera_clipping_range_m": list(
                    wrist_cameras.clipping_range_m
                ),
                "source_repository": "git@github.com:yxsdev/cherry_tomato_sim.git",
                "source_revision": "43610761c4f667dc24ac6b5f7d66b71ebf72c1a1",
                "ported_behavior": "right-arm branch press and left-arm detachable harvest",
                "asset_policy": (
                    "local user-supplied detailed mesh; procedural collision geometry"
                    if scene.visual_meshes
                    else "procedural visual and collision geometry"
                ),
            }
        )

    def capture_episode_frame(time_s: float) -> None:
        if episode_recorder is None or episode_recorder.capture_finished:
            return
        if state["camera_color"] is None or any(
            state["wrist_camera_color"][side] is None
            for side in WRIST_CAMERA_SIDES
        ):
            raise RuntimeError("recording frame requested before RGB-D was available")

        joint_q = scene.robot.joint_q()
        previous_joint_q = state["record_previous_joint_q"]
        previous_time = state["record_previous_time"]
        if previous_joint_q is None or previous_time is None:
            joint_velocity = np.zeros_like(joint_q)
        else:
            elapsed = float(time_s) - float(previous_time)
            if elapsed <= 0.0:
                raise RuntimeError("recording timestamps must increase")
            joint_velocity = (
                joint_q - np.asarray(previous_joint_q, dtype=np.float32)
            ) / elapsed

        left_tcp, right_tcp = scene.robot.tcp_poses()
        wrist_positions, wrist_quaternions = wrist_cameras.camera_poses(
            (left_tcp, right_tcp)
        )
        tomato_position, tomato_quaternion = solver.body_pose(
            scene.tomato_index
        )
        support_position, support_quaternion = solver.body_pose(
            scene.support_index
        )
        linear_velocity, angular_velocity = solver.body_velocities(
            (scene.tomato_index, scene.support_index)
        )
        signals = scene.read_signals()
        phase_index = (
            PHASES.index(state["phase"]) if state["phase"] in PHASES else -1
        )
        control_target = np.concatenate(
            (
                scene.left_tcp,
                scene.right_tcp,
                np.asarray((scene.left_grip, scene.right_grip)),
            )
        ).astype(np.float32)
        terminal = bool(
            signals["success"][0]
            or signals["dropped"][0]
            or signals["ik_failed"][0]
        )
        frame = EpisodeFrame(
            time=float(time_s),
            images={
                "gemini_435le": np.asarray(
                    state["camera_color"], dtype=np.uint8
                ).copy(),
                **{
                    f"gemini_305_{side}": np.asarray(
                        state["wrist_camera_color"][side], dtype=np.uint8
                    ).copy()
                    for side in WRIST_CAMERA_SIDES
                },
            },
            joint_pos=joint_q,
            joint_vel=joint_velocity.astype(np.float32),
            ee_pose=np.stack((left_tcp, right_tcp)).astype(np.float32),
            gripper=np.asarray(
                (scene.left_grip, scene.right_grip), dtype=np.float32
            ),
            extra={
                "gemini_435le_depth_m": np.asarray(
                    state["camera_depth"], dtype=np.float32
                ).copy(),
                "gemini_305_left_depth_m": np.asarray(
                    state["wrist_camera_depth"]["left"], dtype=np.float32
                ).copy(),
                "gemini_305_right_depth_m": np.asarray(
                    state["wrist_camera_depth"]["right"], dtype=np.float32
                ).copy(),
                "world_from_gemini_435le": world_from_pose(
                    camera.position, camera.quaternion_xyzw
                ),
                "world_from_gemini_305_left": world_from_pose(
                    wrist_positions[0], wrist_quaternions[0]
                ),
                "world_from_gemini_305_right": world_from_pose(
                    wrist_positions[1], wrist_quaternions[1]
                ),
                "target_tomato_pose": np.concatenate(
                    (tomato_position, tomato_quaternion)
                ).astype(np.float32),
                "target_tomato_velocity": np.concatenate(
                    (linear_velocity[0], angular_velocity[0])
                ).astype(np.float32),
                "support_tomato_pose": np.concatenate(
                    (support_position, support_quaternion)
                ).astype(np.float32),
                "support_tomato_velocity": np.concatenate(
                    (linear_velocity[1], angular_velocity[1])
                ).astype(np.float32),
                "control_target": control_target,
                "policy_command": np.asarray(
                    scene.command, dtype=np.float32
                ).copy(),
                "phase_index": np.asarray((phase_index,), dtype=np.int16),
                "attachment_state": np.asarray(
                    (
                        signals["attachment_raw_load"][0],
                        signals["attachment_load"][0],
                        signals["attachment_force_N"][0],
                        signals["attachment_torque_Nm"][0],
                        scene.attachment_failure.overload_duration_s,
                        signals["detached"][0],
                    ),
                    dtype=np.float32,
                ),
                "task_state": np.asarray(
                    (
                        signals["support_ready"][0],
                        signals["grasped"][0],
                        signals["detached"][0],
                        signals["dropped"][0],
                        signals["success"][0],
                        signals["ik_failed"][0],
                        signals["harvest_distance"][0],
                    ),
                    dtype=np.float32,
                ),
                **scene.tactile_recording(),
                "contact_force_N": np.asarray(
                    signals["contact_force_N"], dtype=np.float32
                ).copy(),
                "valid_depth_pixels": np.asarray(
                    (
                        state["camera_valid_depth_pixels"],
                        state["wrist_camera_valid_depth_pixels"]["left"],
                        state["wrist_camera_valid_depth_pixels"]["right"],
                    ),
                    dtype=np.int32,
                ),
            },
        )
        if episode_recorder.frame_count == 0:
            episode_recorder.append(frame)
        else:
            episode_recorder.append(
                frame,
                transition_action=np.asarray(
                    state["record_pending_action"], dtype=np.float32
                ),
                terminated=terminal,
            )
        state["record_previous_joint_q"] = joint_q.copy()
        state["record_previous_time"] = float(time_s)
        state["record_pending_action"] = control_target

    def observe_frame():
        if scene.controller is not None:
            scene.refresh()
            state["detached_position"] = scene.controller.release_position
            if state["detached_position"] is not None and state["phase"] != "teleop":
                state["phase"] = "carry"

    def step(time_s: float, inputs: dict) -> None:
        command = inputs.get("tomato_robot_command")
        script_time = None
        if command is not None:
            backend.set_robot_command(np.asarray(command, dtype=np.float32))
            state["phase"] = "teleop"
        elif scene.controller is not None:
            script_time = time_s
            state["phase"] = scene.controller.phase_label(time_s)
        else:
            left, right, closures, phase = _scripted_state(time_s, cfg, scene.robot)
            if state["detached_hold_left"] is not None:
                left = state["detached_hold_left"].copy()
                # Continue along the picking axis after fracture. Only drive
                # the wrist. Contact alone must carry the released fruit.
                distance = float(cfg["script"].get("post_detach_retreat_m", 0.0))
                if distance > 0.0:
                    duration = float(cfg["script"]["post_detach_retreat_duration_s"])
                    axis = np.asarray(cfg["script"]["pull_offset_m"], dtype=float)
                    if duration <= 0 or np.linalg.norm(axis) < 1e-9:
                        raise ValueError("post-detach retreat requires a direction and positive duration")
                    u = _smoothstep((time_s - state["detached_time"]) / duration)
                    left[:3] += distance * u * axis / np.linalg.norm(axis)
                    phase = "carry"
            backend.set_robot_states(
                left[None, :], right[None, :], closures[None, :]
            )
            state["phase"] = phase
        backend.step(script_time=script_time)
        sample_camera = camera_sensor is not None and state["camera_frame"] % camera_every == 0
        sample_wrist = wrist_camera_sensor is not None and state["camera_frame"] % wrist_camera_every == 0
        if sample_camera or sample_wrist:
            observe_frame()
        if sample_camera:
            reading = camera_sensor.update(solver.state_0)
            if reading.color is None or reading.forward_depth is None:
                raise RuntimeError("Gemini 435Le did not return RGB-D")
            depth = np.asarray(
                reading.forward_depth.numpy()[0, 0], dtype=np.float32
            ).copy()
            near, far = camera.clipping_range_m
            valid = np.isfinite(depth) & (depth >= near) & (depth <= far)
            depth[~valid] = np.nan
            state["camera_color"] = packed_rgba_to_rgb(
                reading.color.numpy()[0, 0]
            )
            state["camera_depth"] = depth
            state["camera_valid_depth_pixels"] = int(valid.sum())
            state["camera_samples"] += 1
            if state["camera_samples"] == 1:
                logger.info(
                    "GEMINI_435LE_FRAME={} valid_depth_pixels={}",
                    state["camera_samples"],
                    state["camera_valid_depth_pixels"],
                )
        if sample_wrist:
            wrist_positions, wrist_quaternions = wrist_cameras.camera_poses(
                scene.robot.tcp_poses()
            )
            wrist_camera_sensor.set_camera_poses(
                wrist_positions, wrist_quaternions
            )
            wrist_reading = wrist_camera_sensor.update(solver.state_0)
            if (
                wrist_reading.color is None
                or wrist_reading.forward_depth is None
            ):
                raise RuntimeError("Gemini 305 wrist cameras did not return RGB-D")
            colors = wrist_reading.color.numpy()[0]
            depths = wrist_reading.forward_depth.numpy()[0]
            near, far = wrist_cameras.clipping_range_m
            for index, side in enumerate(WRIST_CAMERA_SIDES):
                depth = np.asarray(depths[index], dtype=np.float32).copy()
                valid = np.isfinite(depth) & (depth >= near) & (depth <= far)
                depth[~valid] = np.nan
                state["wrist_camera_color"][side] = packed_rgba_to_rgb(
                    colors[index]
                )
                state["wrist_camera_depth"][side] = depth
                state["wrist_camera_valid_depth_pixels"][side] = int(
                    valid.sum()
                )
            state["wrist_camera_samples"] += 1
            if state["wrist_camera_samples"] == 1:
                logger.info(
                    "GEMINI_305_WRIST_FRAME={} valid_depth_pixels={}",
                    state["wrist_camera_samples"],
                    state["wrist_camera_valid_depth_pixels"],
                )
        if (
            episode_recorder is not None
            and state["camera_frame"] % recording_every == 0
        ):
            capture_episode_frame(time_s)
        state["camera_frame"] += 1
        if scene.controller is not None:
            return
        if scene.detached and state["detached_hold_left"] is None:
            state["detached_hold_left"] = scene.left_tcp.copy()
            state["detached_time"] = time_s + scene.physics_dt
            state["detached_position"] = scene.read_signals()["tomato_pos"].copy()
        if state["phase"] != state["last_phase"]:
            signals = scene.read_signals()
            logger.info(
                "CHERRY_TOMATO_PHASE={} t={:.3f} detached={} support={} grasped={} load={:.3f}",
                state["phase"],
                time_s,
                bool(signals["detached"][0]),
                bool(signals["support_ready"][0]),
                bool(signals["grasped"][0]),
                float(signals["attachment_load"][0]),
            )
            state["last_phase"] = state["phase"]

    def post_detach_lift(signals):
        origin = state["detached_position"]
        return 0.0 if origin is None else float(signals["tomato_pos"][2] - origin[2])

    def snapshot(frontend, time_s: float) -> None:
        del time_s
        if isinstance(frontend, HeadlessFrontend):
            return
        observe_frame()
        if scene.visual_meshes:
            for name in scene.visual_meshes:
                frontend.update_pose(name, *scene.visual_pose(name))
                beam = scene.cluster.visual_beams.get(name) if scene.cluster else scene.flexible_pedicel
                if beam is not None and name == beam.visual_name:
                    frontend.update_mesh(name, beam.mesh_vertices)
        else:
            for name in ("branch", "tomato", "support_tomato"):
                frontend.update_pose(name, *solver.body_pose(scene.indices[name]))
        for part in scene.robot.visual_parts:
            frontend.update_pose(part.name, *scene.robot.visual_pose(part))
        for part in camera.visual_parts:
            frontend.update_pose(
                part.name, part.position, part.quaternion_xyzw
            )
        wrist_poses = scene.robot.tcp_poses()
        for part in wrist_cameras.visual_parts:
            frontend.update_pose(
                part.name,
                *wrist_cameras.visual_pose(part, wrist_poses),
            )
        frontend.update_camera_pose(
            "cameras/gemini_435le",
            camera.position,
            camera.quaternion_xyzw,
        )
        frontend.update_lines(CAMERA_FRUSTUM, camera_frustum)
        wrist_positions, wrist_quaternions = wrist_cameras.camera_poses(
            wrist_poses
        )
        wrist_frustums = wrist_cameras.frustum_lines(wrist_poses)
        for index, side in enumerate(WRIST_CAMERA_SIDES):
            frontend.update_camera_pose(
                f"cameras/gemini_305_{side}",
                wrist_positions[index],
                wrist_quaternions[index],
            )
            frontend.update_lines(
                WRIST_CAMERA_FRUSTUMS[side], wrist_frustums[side]
            )
        if camera_sensor is not None and state["camera_color"] is not None:
            frontend.update_image(CAMERA_COLOR_IMAGE, state["camera_color"])
            frontend.update_image(CAMERA_DEPTH_IMAGE, state["camera_depth"])
            frontend.update_scalar(
                "sensors/gemini_435le/valid_depth_pixels",
                state["camera_valid_depth_pixels"],
            )
        if wrist_camera_sensor is not None:
            for side in WRIST_CAMERA_SIDES:
                if state["wrist_camera_color"][side] is None:
                    continue
                frontend.update_image(
                    WRIST_CAMERA_COLOR_IMAGES[side],
                    state["wrist_camera_color"][side],
                )
                frontend.update_image(
                    WRIST_CAMERA_DEPTH_IMAGES[side],
                    state["wrist_camera_depth"][side],
                )
                frontend.update_scalar(
                    f"sensors/gemini_305_{side}/valid_depth_pixels",
                    state["wrist_camera_valid_depth_pixels"][side],
                )
        signals = scene.read_signals()
        values = {
            "phase_index": PHASES.index(state["phase"]) if state["phase"] in PHASES else -1,
            "attachment_load": signals["attachment_load"][0],
            "attachment_force_N": signals["attachment_force_N"][0],
            "attachment_torque_Nm": signals["attachment_torque_Nm"][0],
            "detached": signals["detached"][0],
            "support_ready": signals["support_ready"][0],
            "grasped": signals["grasped"][0],
            "harvest_distance_m": signals["harvest_distance"][0],
            "pedicel_tip_deflection_mm": (
                float(np.linalg.norm(scene.flexible_pedicel.deformation[:2])) * 1000
                if scene.flexible_pedicel is not None else 0.0
            ),
            "pedicel_small_strain_ratio": (
                scene.flexible_pedicel.validity_ratio if scene.flexible_pedicel is not None else 0.0
            ),
            "post_detach_lift_m": post_detach_lift(signals),
            "left_contact_N": np.max(signals["left_contact_force_N"]),
            "left_thumb_target_N": signals["left_target_contact_force_N"][0],
            "left_index_target_N": signals["left_target_contact_force_N"][1],
            "left_middle_target_N": signals["left_target_contact_force_N"][2],
            "opposed_target_N": scene._opposed_contact(signals["left_target_contact_force_N"]),
            "right_contact_N": np.max(signals["right_contact_force_N"]),
            "ik_failed": signals["ik_failed"][0],
        }
        if scene.cluster is not None:
            for i, name in enumerate(scene.cluster.names):
                values[f"{name}/load"] = signals["fruit_attachment_load"][i]
                values[f"{name}/detached"] = signals["fruit_detached"][i]
        for name, value in values.items():
            frontend.update_scalar(f"task/{name}", float(value))

    def verify() -> None:
        observe_frame()
        signals = scene.read_signals()
        result = {
            "detached": bool(signals["detached"][0]),
            "support_ready": bool(signals["support_ready"][0]),
            "grasped": bool(signals["grasped"][0]),
            "success": bool(signals["success"][0]),
            "ik_failed": bool(signals["ik_failed"][0]),
            "harvest_distance_m": float(signals["harvest_distance"][0]),
            "max_attachment_load": float(scene.max_attachment_load),
            "left_harvest_contact_force_N": np.asarray(
                signals["left_contact_force_N"]
            ).tolist(),
            "right_support_contact_force_N": np.asarray(
                signals["right_contact_force_N"]
            ).tolist(),
        }
        if scene.cluster is not None:
            result["detached_fruits"] = [
                name for name, released in zip(
                    scene.cluster.names, signals["fruit_detached"], strict=True
                ) if released
            ]
            if result["detached_fruits"] != [cfg["scene"]["target_name"]]:
                raise RuntimeError(f"unexpected fruit release: {result}")
        result["post_detach_lift_m"] = post_detach_lift(signals)
        if result["post_detach_lift_m"] < float(cfg["task"].get("minimum_post_detach_lift_m", -np.inf)):
            raise AssertionError(f"insufficient motion after fracture: {result}")
        result["peak_contact_force_N"] = float(scene.peak_contact_force_N)
        result["safe_contact"] = scene.peak_contact_force_N <= float(cfg["task"]["unsafe_contact_force_N"])
        if camera_sensor is not None:
            result["camera_samples"] = int(state["camera_samples"])
            result["camera_valid_depth_pixels"] = int(
                state["camera_valid_depth_pixels"]
            )
            if result["camera_samples"] <= 0:
                raise RuntimeError("Gemini 435Le produced no camera samples")
            if result["camera_valid_depth_pixels"] <= 0:
                raise RuntimeError("Gemini 435Le produced no valid depth")
        if wrist_camera_sensor is not None:
            result["wrist_camera_samples"] = int(
                state["wrist_camera_samples"]
            )
            result["wrist_camera_valid_depth_pixels"] = dict(
                state["wrist_camera_valid_depth_pixels"]
            )
            if result["wrist_camera_samples"] <= 0:
                raise RuntimeError("Gemini 305 wrist cameras produced no samples")
            if any(
                pixels <= 0
                for pixels in result["wrist_camera_valid_depth_pixels"].values()
            ):
                raise RuntimeError(
                    "a Gemini 305 wrist camera produced no valid depth"
                )
        if episode_recorder is not None:
            result["recording_frames"] = episode_recorder.frame_count
            if result["recording_frames"] < 2:
                raise RuntimeError("episode recorder captured fewer than two frames")
        if not result["success"] or not result["safe_contact"] or result["ik_failed"]:
            raise RuntimeError(f"cherry_tomato_pick verify failed: {result}")
        logger.info("[verify] cherry_tomato_pick {} -> PASS", result)

    def close() -> None:
        if episode_recorder is not None:
            episode_recorder.close()

    setup = DemoSetup(
        dt=backend.physics_dt,
        duration=float(cfg["sim"]["duration"]),
        every=every,
        register=register,
        step=step,
        snapshot=snapshot,
        verify=verify,
        close=close,
        runtime_backend=backend,
    )
    setup._camera_sensor = camera_sensor  # type: ignore[attr-defined]
    setup._wrist_camera_sensor = wrist_camera_sensor  # type: ignore[attr-defined]
    setup._camera_state = state  # type: ignore[attr-defined]
    setup._episode_recorder = episode_recorder  # type: ignore[attr-defined]
    return setup


__all__ = ["PHASES", "build"]
