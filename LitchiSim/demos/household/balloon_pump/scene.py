"""Pressure-driven elastic balloon connected to a reciprocating hand pump."""

from __future__ import annotations

import math
from typing import Any

from loguru import logger
import numpy as np
import trimesh

from litchisim.engine.frontend import HeadlessFrontend
from litchisim.engine.runner import DemoSetup
from .gpu import PumpRun
from litchisim.engine.backend.custom.pneumatic import PneumaticChamber
from litchisim.sensor.pneumatic import (
    PneumaticPressureSensor,
    surface_volume_m3,
)


_IDENTITY_QUATERNION = np.asarray((0.0, 0.0, 0.0, 1.0), dtype=np.float32)


def _positive(value: Any, name: str) -> float:
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be positive and finite")
    return result


def _vector3(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain three finite values")
    return result


def _minimum_jerk(amount: float) -> float:
    value = float(np.clip(amount, 0.0, 1.0))
    return value**3 * (10.0 + value * (-15.0 + 6.0 * value))


def pump_plunger_fraction(time_s: float, pump: dict[str, Any]) -> float:
    """Return 0 at the raised stop and 1 at full compression."""

    start = float(pump["start_time_s"])
    period = _positive(pump["stroke_period_s"], "pump.stroke_period_s")
    strokes = int(pump["stroke_count"])
    compression_fraction = float(pump.get("compression_fraction", 0.45))
    if strokes <= 0:
        raise ValueError("pump.stroke_count must be positive")
    if not 0.1 <= compression_fraction <= 0.9:
        raise ValueError("pump.compression_fraction must be within [0.1, 0.9]")
    elapsed = float(time_s) - start
    if elapsed <= 0.0 or elapsed >= strokes * period:
        return 0.0
    phase = (elapsed % period) / period
    if phase <= compression_fraction:
        return _minimum_jerk(phase / compression_fraction)
    return 1.0 - _minimum_jerk(
        (phase - compression_fraction) / (1.0 - compression_fraction)
    )


def displaced_air_per_stroke_m3(pump: dict[str, Any]) -> float:
    radius = _positive(pump["piston_radius_m"], "pump.piston_radius_m")
    stroke = _positive(pump["stroke_length_m"], "pump.stroke_length_m")
    efficiency = float(pump.get("volumetric_efficiency", 1.0))
    if not 0.0 < efficiency <= 1.0:
        raise ValueError("pump.volumetric_efficiency must be within (0, 1]")
    return math.pi * radius**2 * stroke * efficiency


def _balloon_mesh(balloon: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    subdivisions = int(balloon.get("subdivisions", 2))
    if not 1 <= subdivisions <= 4:
        raise ValueError("balloon.subdivisions must be within [1, 4]")
    radii = _vector3(balloon["initial_radii_m"], "balloon.initial_radii_m")
    if np.any(radii <= 0.0):
        raise ValueError("balloon initial radii must be positive")
    mesh = trimesh.creation.icosphere(subdivisions=subdivisions, radius=1.0)
    vertices = np.asarray(mesh.vertices, dtype=np.float64) * radii
    faces = np.asarray(mesh.faces, dtype=np.int32)
    surface_volume_m3(vertices, faces)
    return np.asarray(vertices, dtype=np.float32), faces


def build(cfg: dict[str, Any]) -> DemoSetup:
    sim = dict(cfg.get("sim", {}) or {})
    chamber_cfg = dict(cfg.get("chamber", {}) or {})
    balloon_cfg = dict(cfg.get("balloon", {}) or {})
    pump_cfg = dict(cfg.get("pump", {}) or {})
    scene_cfg = dict(cfg.get("scene", {}) or {})
    render_cfg = dict(cfg.get("render", {}) or {})
    verify_cfg = dict(cfg.get("verification", {}) or {})

    dt = _positive(sim.get("dt", 1.0 / 240.0), "sim.dt")
    duration = _positive(sim.get("duration", 6.2), "sim.duration")
    local_vertices, faces = _balloon_mesh(balloon_cfg)
    center = _vector3(balloon_cfg["center"], "balloon.center")
    reference_volume = surface_volume_m3(local_vertices, faces)
    deflated_fraction = float(balloon_cfg.get('deflated_volume_fraction', 0.0004))
    if not 0 < deflated_fraction < 0.1:
        raise ValueError('balloon.deflated_volume_fraction must be within (0, 0.1)')
    initial_volume = reference_volume * deflated_fraction
    z_min = float(local_vertices[:, 2].min())
    chamber = PneumaticChamber(
        volume_m3=initial_volume,
        ambient_pressure_pa=float(chamber_cfg.get("ambient_pressure_pa", 101_325.0)),
        temperature_k=float(chamber_cfg.get("temperature_k", 293.15)),
        initial_pressure_pa=float(
            chamber_cfg.get(
                "initial_pressure_pa",
                chamber_cfg.get("ambient_pressure_pa", 101_325.0),
            )
        ),
    )
    pressure_sensor = PneumaticPressureSensor(chamber)
    from .membrane import FoldedMembrane, folded_vertices

    membrane = FoldedMembrane(
        reference_volume_m3=reference_volume,
        linear_stiffness_pa=float(balloon_cfg["linear_stiffness_pa"]),
        cubic_stiffness_pa=float(balloon_cfg.get("cubic_stiffness_pa", 0.0)),
        minimum_stretch_ratio=deflated_fraction ** (1/3),
        maximum_stretch_ratio=float(
            balloon_cfg.get("maximum_stretch_ratio", 1.8)
        ),
    )
    response_tau = _positive(
        balloon_cfg.get("response_time_constant_s", 0.10),
        "balloon.response_time_constant_s",
    )

    pump_center = _vector3(pump_cfg["center"], "pump.center")
    barrel_radius = _positive(pump_cfg["barrel_radius_m"], "pump.barrel_radius_m")
    barrel_height = _positive(pump_cfg["barrel_height_m"], "pump.barrel_height_m")
    stroke_length = _positive(pump_cfg["stroke_length_m"], "pump.stroke_length_m")
    shaft_height = _positive(pump_cfg["shaft_height_m"], "pump.shaft_height_m")
    displaced_per_stroke = displaced_air_per_stroke_m3(pump_cfg)
    maximum_pump_gauge = _positive(
        pump_cfg.get("maximum_gauge_pressure_pa", 8_000.0),
        "pump.maximum_gauge_pressure_pa",
    )
    valve_open_time = float(pump_cfg["valve_open_time_s"])
    equalization_tau = _positive(
        chamber_cfg.get("vent_equalization_time_constant_s", 0.45),
        "chamber.vent_equalization_time_constant_s",
    )

    table_size = _vector3(
        scene_cfg.get("table_size", (0.8, 0.5, 0.04)), "scene.table_size"
    )
    table_center = _vector3(
        scene_cfg.get("table_center", (0.0, 0.0, -0.02)), "scene.table_center"
    )
    table_mesh = trimesh.creation.box(extents=table_size)
    barrel_mesh = trimesh.creation.cylinder(
        radius=barrel_radius, height=barrel_height, sections=48
    )
    shaft_mesh = trimesh.creation.cylinder(
        radius=0.42 * float(pump_cfg["piston_radius_m"]),
        height=shaft_height,
        sections=32,
    )
    contact = bool(cfg["robot"].get("contact", False))
    handle_size = (3.0 * barrel_radius, (2.0 if contact else 0.55) * barrel_radius, 0.018)
    handle_mesh = trimesh.creation.box(extents=handle_size)
    base_mesh = trimesh.creation.cylinder(
        radius=1.45 * barrel_radius, height=0.012, sections=48
    )
    from .hose import FlexibleHose, resting_centerline
    from .stand import HoseStand

    hose_radius = _positive(pump_cfg.get("hose_radius_m", 0.004), "pump.hose_radius_m")
    nozzle_position = pump_center + (barrel_radius + 0.010, 0.0, 0.35 * barrel_height)
    nozzle_mesh = trimesh.creation.cylinder(radius=1.4 * hose_radius, height=0.025, sections=24)
    nozzle_mesh.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, (0, 1, 0)))
    hose_start = pump_center + (barrel_radius + 0.018, 0.0, 0.35 * barrel_height)
    hose_end = np.asarray((center[0], center[1], center[2] + z_min))
    hose_config = dict(cfg.get('hose', {}) or {})
    if 'device' in sim:
        hose_config['device'] = sim['device']
    routing = resting_centerline(hose_start, hose_end, int(hose_config.get('segments', 48)) + 1)
    stand = HoseStand(hose_end, routing[-1] - routing[-2], hose_radius=hose_radius,
                      table_top=table_center[2] + table_size[2]/2)
    hose_solver = FlexibleHose(hose_start, hose_end, radius=hose_radius, dt=dt,
                               config=hose_config, stand=stand, num_envs=sim.get("num_envs", 1))

    def vertices_for_volume(volume_m3: float) -> np.ndarray:
        return folded_vertices(local_vertices, faces, center, volume_m3,
                               reference_volume, deflated_fraction)

    state: dict[str, Any] = {
        "volume_m3": initial_volume,
        "target_volume_m3": initial_volume,
        "vertices": vertices_for_volume(initial_volume),
        "reading": pressure_sensor.update(),
        "plunger_fraction": pump_plunger_fraction(0.0, pump_cfg),
        "injected_volume_m3": 0.0,
        "maximum_gauge_pressure_pa": 0.0,
        "maximum_volume_m3": initial_volume,
        "maximum_stretch_ratio": 1.0,
        "final_volume_m3": initial_volume,
    }

    def plunger_poses(fraction: float) -> tuple[np.ndarray, np.ndarray]:
        barrel_top = pump_center[2] + 0.5 * barrel_height
        shaft_center = np.asarray(
            (
                pump_center[0],
                pump_center[1],
                barrel_top + 0.45 * shaft_height - fraction * stroke_length,
            ),
            dtype=np.float32,
        )
        handle_center = shaft_center.copy()
        handle_center[2] += 0.5 * shaft_height
        return shaft_center, handle_center

    controls = [pump_plunger_fraction(i * dt, pump_cfg) for i in range(math.ceil(duration / dt) + 1)]
    if contact:
        from .contact import ContactPump

        robot = ContactPump(cfg, plunger_poses(0.0)[1], stroke_length, handle_size, controls, dt, hose_solver.device)
    else:
        from .robot import PumpRobot

        robot = PumpRobot(dict(cfg['robot']), plunger_poses(0.0)[1], stroke_length)
        state['plunger_fraction'] = robot.update(0.0)

    def register(frontend) -> None:
        robot.register(frontend)
        stand.register(frontend)
        frontend.add_mesh(
            "workcell/table",
            np.asarray(table_mesh.vertices, dtype=np.float32),
            np.asarray(table_mesh.faces, dtype=np.int32),
            color=tuple(render_cfg.get("table_color", (0.16, 0.18, 0.20))),
            solid=True,
        )
        frontend.add_mesh(
            "pump/base",
            np.asarray(base_mesh.vertices, dtype=np.float32),
            np.asarray(base_mesh.faces, dtype=np.int32),
            color=(0.10, 0.12, 0.15),
            solid=True,
        )
        frontend.add_mesh(
            "pump/barrel",
            np.asarray(barrel_mesh.vertices, dtype=np.float32),
            np.asarray(barrel_mesh.faces, dtype=np.int32),
            color=tuple(render_cfg.get("pump_color", (0.20, 0.36, 0.62))),
            solid=True,
        )
        frontend.add_mesh(
            "pump/shaft",
            np.asarray(shaft_mesh.vertices, dtype=np.float32),
            np.asarray(shaft_mesh.faces, dtype=np.int32),
            color=(0.60, 0.64, 0.70),
            solid=True,
        )
        frontend.add_mesh(
            "pump/handle",
            np.asarray(handle_mesh.vertices, dtype=np.float32),
            np.asarray(handle_mesh.faces, dtype=np.int32),
            color=(0.10, 0.12, 0.15),
            solid=True,
        )
        frontend.add_lines(
            "pump/hose",
            n_strips=1,
            points_per_strip=len(hose_solver.initial),
            color=(0.08, 0.08, 0.09),
            radius=hose_radius,
        )
        frontend.add_mesh(
            "pump/nozzle", np.asarray(nozzle_mesh.vertices, dtype=np.float32),
            np.asarray(nozzle_mesh.faces, dtype=np.int32), color=(0.40, 0.43, 0.47), solid=True,
        )
        frontend.add_deformable_mesh(
            "balloon",
            np.asarray(state["vertices"], dtype=np.float32),
            faces,
            color=tuple(render_cfg.get("balloon_color", (0.90, 0.18, 0.28))),
            solid=True,
        )
        for name in (
            "pneumatic/absolute_pressure_pa",
            "pneumatic/gauge_pressure_pa",
            "pneumatic/volume_l",
            "pump/injected_volume_l",
            "pump/plunger_fraction",
            "pump/vent_open",
            "balloon/volume_ratio",
            "balloon/stretch_ratio",
        ):
            frontend.add_scalar(name, visible=True)
        frontend.set_sequence_metadata(
            {
                "task_name": "balloon_pump",
                "task_sequence": "reciprocating-pump-hold-vent",
                "physics_backend": "lumped_ideal_gas_plus_slack_elastic_membrane",
                "pump_driver": "Panda_Wuji2_contact" if contact else "FR3_Sharpa_forward_kinematics_fixed_grasp",
                "hose_backend": "Newton_VBD_elastic_rod",
                "pressure_sensor": pressure_sensor.spec.adapter,
            }
        )

    run = PumpRun(chamber, membrane, hose_solver, robot, controls, dt, displaced_per_stroke,
                  maximum_pump_gauge, valve_open_time, equalization_tau, response_tau, contact=contact)

    def observe():
        row = run.states[:1].numpy()[0]
        volume = float(row['volume'])
        chamber.set_volume(volume)
        chamber.set_pressure(float(row['pressure']))
        if not contact:
            robot.update(controls[run.steps])
        state.update(
            volume_m3=volume, target_volume_m3=float(row['target']),
            reading=pressure_sensor.update(), plunger_fraction=float(row['fraction']),
            injected_volume_m3=float(row['injected']), maximum_gauge_pressure_pa=float(row['peak_pressure']),
            maximum_volume_m3=float(row['peak_volume']),
            maximum_stretch_ratio=max(1., membrane.stretch_ratio(float(row['peak_volume']))),
            final_volume_m3=volume,
        )

    def snapshot(frontend, time_s: float) -> None:
        if isinstance(frontend, HeadlessFrontend):
            return
        observe()
        state["vertices"] = vertices_for_volume(state["volume_m3"])
        robot.snapshot(frontend)
        stand.snapshot(frontend)
        frontend.update_pose("workcell/table", table_center, _IDENTITY_QUATERNION)
        base_position = pump_center.copy()
        base_position[2] = 0.006
        frontend.update_pose("pump/base", base_position, _IDENTITY_QUATERNION)
        frontend.update_pose("pump/barrel", pump_center, _IDENTITY_QUATERNION)
        shaft_position, handle_position = plunger_poses(
            float(state["plunger_fraction"])
        )
        frontend.update_pose("pump/shaft", shaft_position, _IDENTITY_QUATERNION)
        frontend.update_pose("pump/handle", handle_position, _IDENTITY_QUATERNION)
        frontend.update_pose("pump/nozzle", nozzle_position, _IDENTITY_QUATERNION)
        frontend.update_lines("pump/hose", hose_solver.points()[None, :, :])
        frontend.update_mesh("balloon", np.asarray(state["vertices"], dtype=np.float32))
        reading = state["reading"]
        stretch = membrane.stretch_ratio(reading.volume_m3)
        values = {
            "pneumatic/absolute_pressure_pa": reading.absolute_pressure_pa,
            "pneumatic/gauge_pressure_pa": reading.gauge_pressure_pa,
            "pneumatic/volume_l": 1_000.0 * reading.volume_m3,
            "pump/injected_volume_l": 1_000.0 * float(state["injected_volume_m3"]),
            "pump/plunger_fraction": float(state["plunger_fraction"]),
            "pump/vent_open": float(time_s >= valve_open_time),
            "balloon/volume_ratio": reading.volume_m3 / initial_volume,
            "balloon/stretch_ratio": stretch,
        }
        for name, value in values.items():
            frontend.update_scalar(name, float(value))

    def verify():
        observe()
        complete = run.steps * dt >= float(verify_cfg.get("full_sequence_duration_s", 6.0))
        records = run.validate(verify_cfg, complete)
        robot_report = robot.verify()
        hose_report = hose_solver.verify()
        logger.info("flexible hose verified: length={:.3f}m, endpoint error={:.6f}m, strain={:.4f}",
                    hose_report["length_m"], hose_report["endpoint_error_m"], hose_report["maximum_segment_strain"])
        reading = pressure_sensor.update()
        if not math.isfinite(reading.absolute_pressure_pa):
            raise AssertionError("balloon pressure became non-finite")
        report = dict(complete=complete, num_envs=len(records), hose=hose_report,
                      peak_pressure_pa=float(records["peak_pressure"][0]),
                      volume_m3=reading.volume_m3, injected_volume_m3=state["injected_volume_m3"])
        if contact:
            report["robot"] = robot_report
            report["peak_volume_m3"] = state["maximum_volume_m3"]
        if not complete:
            return report
        if contact and robot_report["failed_worlds"]:
            raise AssertionError(f"incomplete spring return cycles in worlds {robot_report['failed_worlds']}")
        if not contact and robot_report['achieved_fraction_range'][1] < 0.99:
            raise AssertionError('robot did not complete the pump stroke')
        if float(state['maximum_volume_m3']) < reference_volume:
            raise AssertionError('balloon never unfolded into its taut shape')
        maximum_ratio = float(state["maximum_volume_m3"]) / initial_volume
        final_ratio = float(state["final_volume_m3"]) / initial_volume
        if float(state["maximum_gauge_pressure_pa"]) < float(
            verify_cfg.get("minimum_gauge_pressure_pa", 800.0)
        ):
            raise AssertionError("pump did not create the required positive pressure")
        if maximum_ratio < float(verify_cfg.get("minimum_inflated_volume_ratio", 1.2)):
            raise AssertionError("pressure did not visibly inflate the balloon")
        if final_ratio > float(verify_cfg.get("maximum_vented_volume_ratio", 1.12)):
            raise AssertionError("open valve did not let the balloon contract")
        if abs(reading.gauge_pressure_pa) > float(
            verify_cfg.get("maximum_final_gauge_pressure_pa", 300.0)
        ):
            raise AssertionError("vented balloon pressure did not return near ambient")
        if float(state["maximum_stretch_ratio"]) > float(
            verify_cfg.get("maximum_stretch_ratio", 1.8)
        ):
            raise AssertionError("balloon exceeded its configured stretch limit")
        logger.info(
            "balloon pump verified: injected={:.3f}L, max pressure={:.1f}kPa(g), "
            "volume ratio max/final={:.2f}/{:.2f}, stretch={:.2f}",
            1_000.0 * float(state["injected_volume_m3"]),
            float(state["maximum_gauge_pressure_pa"]) / 1_000.0,
            maximum_ratio,
            final_ratio,
            float(state["maximum_stretch_ratio"]),
        )

        return report

    setup = DemoSetup(
        dt=dt,
        duration=duration,
        every=int(render_cfg.get("every", 4)),
        step=lambda _t, _inputs: run.step(),
        runtime_backend=run,
        register=register,
        snapshot=snapshot,
        verify=verify,
    )
    setup._pneumatic_chamber = chamber  # type: ignore[attr-defined]
    setup._pressure_sensor = pressure_sensor  # type: ignore[attr-defined]
    setup._membrane = membrane  # type: ignore[attr-defined]
    setup._balloon_state = state  # type: ignore[attr-defined]
    setup._initial_volume_m3 = initial_volume  # type: ignore[attr-defined]
    setup._hose_solver = hose_solver  # type: ignore[attr-defined]
    setup._hose_stand = stand  # type: ignore[attr-defined]
    setup._robot = robot  # type: ignore[attr-defined]
    setup._reference_volume_m3 = reference_volume  # type: ignore[attr-defined]
    from litchisim.render.ovrtx.workcell_scenery import surround, workshop
    return surround(setup, workshop)


__all__ = [
    "build",
    "displaced_air_per_stroke_m3",
    "pump_plunger_fraction",
]
