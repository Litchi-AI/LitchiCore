"""Reproducible performance and correctness characterization for tactile sensors.

The workload deliberately separates three questions:

* a Newton rigid load case measures physics-only, exported-contact, and dense
  tactile latency on exactly the same settled physical state;
* solver-neutral fixtures check the common rigid/MPM/SPH tactile contract,
  force conservation, Warp-to-Torch storage aliasing, and local gradients;
* an optional Genesis load case is an independent aggregate-force oracle.  It
  is not treated as an implementation of LitchiSim's dense tactile model.
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
from importlib import metadata
import json
import math
import platform
from pathlib import Path
from types import SimpleNamespace
import time
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import warp as wp

from ..engine.contact import ParticleBoundaryContactBatch
from .contact import NewtonContactSensor
from .tactile import (
    MPMTactileSensor,
    MeshTactileSensor,
    SPHTactileSensor,
    TactileGridConfig,
)


SCHEMA_VERSION = "litchisim.sensor-characterization/v1"
PROTOCOL_ID = "tactile-rigid-load-and-contract"
PROTOCOL_VERSION = "1.1.0"


def parse_positive_ints(value: str) -> tuple[int, ...]:
    """Parse a comma-separated, duplicate-free positive-integer axis."""

    try:
        result = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise ValueError(
            f"expected comma-separated positive integers, got {value!r}"
        ) from exc
    if not result or any(item <= 0 for item in result):
        raise ValueError("characterization axes must contain positive integers")
    if len(set(result)) != len(result):
        raise ValueError("characterization axes must not contain duplicates")
    return result


def parse_resolutions(value: str) -> tuple[tuple[int, int], ...]:
    """Parse comma-separated ``WIDTHxHEIGHT`` tactile resolutions."""

    result: list[tuple[int, int]] = []
    for item in value.split(","):
        fields = item.strip().lower().split("x")
        if len(fields) != 2:
            raise ValueError(f"invalid tactile resolution {item!r}; use WIDTHxHEIGHT")
        try:
            width, height = (int(field) for field in fields)
        except ValueError as exc:
            raise ValueError(f"invalid tactile resolution {item!r}") from exc
        if width < 2 or height < 2:
            raise ValueError("tactile resolutions must be at least 2x2")
        result.append((width, height))
    if not result or len(set(result)) != len(result):
        raise ValueError("tactile resolutions must be nonempty and duplicate-free")
    return tuple(result)


@dataclass(frozen=True)
class CharacterizationConfig:
    """Frozen input axes and timing policy for one characterization run."""

    device: str = "cpu"
    env_counts: tuple[int, ...] = (1,)
    sensors_per_env: tuple[int, ...] = (1,)
    taxel_resolutions: tuple[tuple[int, int], ...] = ((8, 8),)
    settle_steps: int = 120
    warmup_steps: int = 3
    sample_steps: int = 10
    dt: float = 1.0 / 240.0
    include_genesis: bool = False
    genesis_backend: str | None = None

    def __post_init__(self) -> None:
        if not self.device.strip():
            raise ValueError("characterization device must be nonempty")
        if any(value <= 0 for value in (*self.env_counts, *self.sensors_per_env)):
            raise ValueError("environment and sensor axes must be positive")
        if (
            not self.env_counts
            or not self.sensors_per_env
            or not self.taxel_resolutions
        ):
            raise ValueError("characterization axes must be nonempty")
        if any(width < 2 or height < 2 for width, height in self.taxel_resolutions):
            raise ValueError("tactile resolutions must be at least 2x2")
        for name, value in (
            ("settle_steps", self.settle_steps),
            ("warmup_steps", self.warmup_steps),
            ("sample_steps", self.sample_steps),
        ):
            if value < 0 or (name == "sample_steps" and value == 0):
                raise ValueError(f"{name} has an invalid value {value}")
        if not math.isfinite(self.dt) or self.dt <= 0.0:
            raise ValueError("characterization dt must be positive and finite")
        if self.genesis_backend not in (None, "cpu", "gpu", "cuda"):
            raise ValueError("Genesis backend must be cpu, gpu, or cuda")


def _package_version(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _synchronize(device: Any) -> None:
    wp.synchronize_device(device)


def _latency_summary(
    values_ms: Iterable[float],
    *,
    env_count: int,
    sensors_per_env: int,
    produces_sensor_samples: bool,
) -> dict[str, float | int | None]:
    values = np.asarray(tuple(values_ms), dtype=np.float64)
    mean_ms = float(values.mean())
    return {
        "samples": int(values.size),
        "mean_ms": mean_ms,
        "p50_ms": float(np.percentile(values, 50.0)),
        "p95_ms": float(np.percentile(values, 95.0)),
        "steps_per_second": 1000.0 / mean_ms,
        "environment_steps_per_second": 1000.0 * env_count / mean_ms,
        "sensor_samples_per_second": (
            1000.0 * env_count * sensors_per_env / mean_ms
            if produces_sensor_samples
            else None
        ),
    }


def _measure_operations(
    operations: Mapping[str, Callable[[], None]],
    *,
    device: Any,
    warmup_steps: int,
    sample_steps: int,
    env_count: int,
    sensors_per_env: int,
    synchronize: Callable[[], None] | None = None,
    sensor_operation_names: Iterable[str] = (),
) -> dict[str, dict[str, float | int | None]]:
    """Measure synchronized end-to-end latency with rotating operation order."""

    names = tuple(operations)
    sensor_names = frozenset(sensor_operation_names)
    unknown_sensor_names = sensor_names.difference(names)
    if unknown_sensor_names:
        raise ValueError(
            f"unknown sensor-producing operations: {sorted(unknown_sensor_names)}"
        )
    synchronize = synchronize or (lambda: _synchronize(device))
    for _ in range(warmup_steps):
        for operation in operations.values():
            operation()
    synchronize()

    samples: dict[str, list[float]] = {name: [] for name in names}
    for sample_index in range(sample_steps):
        offset = sample_index % len(names)
        order = names[offset:] + names[:offset]
        for name in order:
            start = time.perf_counter_ns()
            operations[name]()
            synchronize()
            samples[name].append((time.perf_counter_ns() - start) / 1.0e6)
    return {
        name: _latency_summary(
            values,
            env_count=env_count,
            sensors_per_env=sensors_per_env,
            produces_sensor_samples=name in sensor_names,
        )
        for name, values in samples.items()
    }


def _array_bytes(values: Iterable[Any]) -> int:
    """Return unique persistent Warp allocation bytes from nested sensor state."""

    allocations: dict[int, int] = {}
    visited: set[int] = set()

    def visit(value: Any) -> None:
        if value is None or isinstance(
            value, (str, bytes, int, float, bool, np.ndarray)
        ):
            return
        identity = id(value)
        if identity in visited:
            return
        visited.add(identity)
        if isinstance(value, wp.array):
            pointer = value.ptr
            if pointer is not None and int(pointer) != 0:
                allocations[int(pointer)] = int(value.capacity)
            if value.grad is not None:
                visit(value.grad)
            return
        if isinstance(value, Mapping):
            for item in value.values():
                visit(item)
            return
        if isinstance(value, (tuple, list, set)):
            for item in value:
                visit(item)
            return
        module = type(value).__module__
        if module.startswith("litchisim.sensor") and hasattr(value, "__dict__"):
            for name, item in vars(value).items():
                if name not in {
                    "model",
                    "solver",
                    "state",
                    "control",
                    "contact_source",
                }:
                    visit(item)

    for value in values:
        visit(value)
    return int(sum(allocations.values()))


class _ParticleFixture:
    def __init__(self, device: Any, *, sph: bool) -> None:
        self.boundary_body_index = wp.array([0], dtype=wp.int32, device=device)
        self.boundary_q = wp.array(
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            dtype=wp.transform,
            device=device,
        )
        self.dt = 0.25
        self.impulses = wp.array(
            [[0.25, 0.0, 0.5]], dtype=wp.vec3, device=device
        )
        self.positions = wp.array(
            [[0.00035, 0.0, 0.0]], dtype=wp.vec3, device=device
        )
        self.boundary_ids = wp.array([0], dtype=wp.int32, device=device)
        self.collider_body_index = self.boundary_body_index
        self._sph = sph

    def collect_boundary_contacts(
        self, _state: Any = None
    ) -> ParticleBoundaryContactBatch:
        return ParticleBoundaryContactBatch(
            impulse_world_ns=self.impulses,
            position_world_m=self.positions,
            boundary_ids=self.boundary_ids,
            boundary_body_index=self.boundary_body_index,
        )

    def collect_collider_impulses(self, _state: Any) -> tuple[Any, Any, Any]:
        return self.impulses, self.positions, self.boundary_ids


def _contract_grid() -> TactileGridConfig:
    return TactileGridConfig(
        width=17,
        height=17,
        uv_bounds_m=(-0.008, 0.008, -0.008, 0.008),
        normal_tolerance_m=0.001,
        bidirectional=True,
        contact_spread_sigma_m=0.002,
        contact_spread_radius_m=0.006,
        spatial_response_sigma_m=0.002,
        spatial_response_radius_m=0.006,
        requires_grad=True,
    )


def _identity_state(device: Any) -> Any:
    return SimpleNamespace(
        body_q=wp.array(
            [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
            dtype=wp.transform,
            device=device,
        )
    )


def validate_tactile_contract(device: str = "cpu") -> dict[str, Any]:
    """Check normalized outputs and force conservation for rigid, MPM, and SPH."""

    wp_device = wp.get_device(device)
    grid = _contract_grid()
    state = _identity_state(wp_device)
    effector = SimpleNamespace(name="pad", _body_index=0)

    mpm_source = _ParticleFixture(wp_device, sph=False)
    mpm = MPMTactileSensor(mpm_source, [effector], grid_config=grid)
    mpm.update(state, dt=0.25)

    sph_source = _ParticleFixture(wp_device, sph=True)
    sph = SPHTactileSensor(
        sph_source,
        sensor_names=["pad"],
        grid_config=grid,
    )
    sph.update(state, dt=0.25)

    model = SimpleNamespace(
        device=wp_device,
        body_label=["pad", "load"],
        shape_body=wp.array([0, 1], dtype=wp.int32, device=wp_device),
    )
    contacts = SimpleNamespace(
        device=wp_device,
        rigid_contact_max=1,
        rigid_contact_count=wp.array([1], dtype=wp.int32, device=wp_device),
        rigid_contact_shape0=wp.array([0], dtype=wp.int32, device=wp_device),
        rigid_contact_shape1=wp.array([1], dtype=wp.int32, device=wp_device),
        rigid_contact_point0=wp.array(
            [[0.00035, 0.0, 0.0]], dtype=wp.vec3, device=wp_device
        ),
        rigid_contact_point1=wp.array(
            [[0.0, 0.0, 0.0]], dtype=wp.vec3, device=wp_device
        ),
        force=wp.array(
            [[0.25, 0.0, 2.0, 0.0, 0.0, 0.0]],
            dtype=wp.spatial_vector,
            device=wp_device,
        ),
    )
    rigid_state = SimpleNamespace(
        body_q=wp.array(
            [
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
            ],
            dtype=wp.transform,
            device=wp_device,
        )
    )
    rigid = MeshTactileSensor(
        model,
        sensing_body_indices=[0],
        sensor_names=["pad"],
        counterpart_body_indices=[1],
        grid_config=grid,
    )
    rigid.update(rigid_state, contacts, dt=0.25)

    adapters = {"rigid": rigid, "mpm": mpm, "sph": sph}
    records: dict[str, Any] = {}
    output_fields = None
    torch_keys = None
    all_pass = True
    for name, sensor in adapters.items():
        reading = sensor.reading(include_field=True)
        assert reading.field is not None
        aggregate = np.asarray(reading.force_per_effector["pad"], dtype=np.float64)
        taxel_sum = np.asarray(
            reading.field.force_grid_N.sum(axis=(1, 2))[0], dtype=np.float64
        )
        absolute_error = float(np.linalg.norm(taxel_sum - aggregate))
        relative_error = absolute_error / max(float(np.linalg.norm(aggregate)), 1.0e-12)
        keys = tuple(sorted(sensor.field_torch_reading()))
        fields = tuple(sensor.spec.output_fields)
        output_fields = fields if output_fields is None else output_fields
        torch_keys = keys if torch_keys is None else torch_keys
        passed = (
            fields == output_fields
            and keys == torch_keys
            and reading.field.force_grid_N.shape == (1, 17, 17, 3)
            and relative_error <= 1.0e-4
        )
        all_pass &= passed
        records[name] = {
            "adapter": sensor.spec.adapter,
            "solver_kind": sensor.spec.solver_kind,
            "output_fields": list(fields),
            "torch_keys": list(keys),
            "field_shape": list(reading.field.force_grid_N.shape),
            "aggregate_force_N": aggregate.tolist(),
            "taxel_force_sum_N": taxel_sum.tolist(),
            "force_absolute_error_N": absolute_error,
            "force_relative_error": relative_error,
            "passed": bool(passed),
        }
    return {
        "status": "passed" if all_pass else "failed",
        "validation_scope": (
            "deterministic device-resident adapter fixtures; Newton live-contact "
            "coverage is reported separately"
        ),
        "force_tolerance": {"relative": 1.0e-4},
        "adapters": records,
    }


def validate_zero_copy(device: str = "cpu") -> dict[str, Any]:
    """Prove that public Torch tactile tensors alias persistent Warp storage."""

    wp_device = wp.get_device(device)
    source = _ParticleFixture(wp_device, sph=False)
    sensor = MPMTactileSensor(
        source,
        [SimpleNamespace(name="pad", _body_index=0)],
        grid_config=_contract_grid(),
    )
    sensor.update(_identity_state(wp_device), dt=0.25)
    field = sensor.field_device_reading()
    first = sensor.field_torch_reading()
    second = sensor.field_torch_reading()
    pairs = {
        "tactile": field.marker_displacement_m,
        "tactile_force": field.force_grid_N,
        "tactile_pressure": field.pressure_Pa,
        "tactile_contact": field.contact_signal,
    }
    records: dict[str, Any] = {}
    all_pass = True
    for name, array in pairs.items():
        tensor = first[name]
        aliases = int(array.ptr) == int(tensor.data_ptr())
        persistent = int(tensor.data_ptr()) == int(second[name].data_ptr())
        passed = aliases and persistent and str(tensor.device) == str(array.device)
        all_pass &= passed
        records[name] = {
            "storage_alias": bool(aliases),
            "storage_persistent": bool(persistent),
            "shape": list(tensor.shape),
            "torch_device": str(tensor.device),
            "warp_device": str(array.device),
            "contiguous": bool(tensor.is_contiguous()),
            "passed": bool(passed),
        }
    return {
        "status": "passed" if all_pass else "failed",
        "channels": records,
        "note": (
            "channel-first vector views are intentionally non-contiguous permutations"
        ),
    }


def validate_tactile_gradients(device: str = "cpu") -> dict[str, Any]:
    """Compare Warp adjoints to central finite differences inside one taxel cell."""

    wp_device = wp.get_device(device)
    source = _ParticleFixture(wp_device, sph=False)
    grid = TactileGridConfig(
        width=3,
        height=3,
        uv_bounds_m=(-1.0, 1.0, -1.0, 1.0),
        normal_tolerance_m=0.1,
        spatial_response_sigma_m=0.0,
        spatial_response_radius_m=0.0,
        normal_stiffness_pa_per_m=1.0,
        depth_per_level_m=0.1,
        max_depth_m=100.0,
        requires_grad=True,
    )
    sensor = MPMTactileSensor(
        source,
        [SimpleNamespace(name="pad", _body_index=0)],
        grid_config=grid,
    )
    body_q = _identity_state(wp_device).body_q
    boundary_ids = wp.array([0], dtype=wp.int32, device=wp_device)
    impulses = wp.array(
        [[0.0, 0.0, 2.0]], dtype=wp.vec3, device=wp_device, requires_grad=True
    )
    positions = wp.array(
        [[0.25, 0.0, 0.0]], dtype=wp.vec3, device=wp_device, requires_grad=True
    )
    with wp.Tape() as tape:
        field = sensor.evaluate_field(impulses, positions, boundary_ids, body_q, 0.5)
    seed = np.zeros(9, dtype=np.float32)
    seed[4] = 1.0
    tape.backward(
        grads={
            field.normal_force_N: wp.array(seed, dtype=wp.float32, device=wp_device)
        }
    )
    analytical = {
        "impulse_z": float(impulses.grad.numpy()[0, 2]),
        "position_x": float(positions.grad.numpy()[0, 0]),
    }

    def objective(impulse_z: float, position_x: float) -> float:
        evaluated = sensor.evaluate_field(
            wp.array([[0.0, 0.0, impulse_z]], dtype=wp.vec3, device=wp_device),
            wp.array([[position_x, 0.0, 0.0]], dtype=wp.vec3, device=wp_device),
            boundary_ids,
            body_q,
            0.5,
        )
        _synchronize(wp_device)
        return float(evaluated.normal_force_N.numpy()[4])

    impulse_epsilon = 1.0e-3
    position_epsilon = 1.0e-3
    finite_difference = {
        "impulse_z": (
            objective(2.0 + impulse_epsilon, 0.25)
            - objective(2.0 - impulse_epsilon, 0.25)
        )
        / (2.0 * impulse_epsilon),
        "position_x": (
            objective(2.0, 0.25 + position_epsilon)
            - objective(2.0, 0.25 - position_epsilon)
        )
        / (2.0 * position_epsilon),
    }
    records: dict[str, Any] = {}
    all_pass = True
    for name in analytical:
        absolute_error = abs(analytical[name] - finite_difference[name])
        relative_error = absolute_error / max(abs(finite_difference[name]), 1.0e-12)
        passed = relative_error <= 2.0e-3 or absolute_error <= 2.0e-3
        all_pass &= passed
        records[name] = {
            "analytical": analytical[name],
            "finite_difference": finite_difference[name],
            "absolute_error": absolute_error,
            "relative_error": relative_error,
            "passed": bool(passed),
        }
    return {
        "status": "passed" if all_pass else "failed",
        "objective": "center taxel normal_force_N",
        "topology_condition": "contact remains inside one bilinear taxel cell",
        "tolerance": {"relative": 2.0e-3, "absolute": 2.0e-3},
        "variables": records,
    }


class _NewtonRigidLoadCase:
    """Replicated plate/box workload used for fair Newton timing."""

    def __init__(
        self,
        *,
        device: Any,
        env_count: int,
        sensors_per_env: int,
        resolution: tuple[int, int],
        dt: float,
    ) -> None:
        import newton

        self.device = device
        self.env_count = env_count
        self.sensors_per_env = sensors_per_env
        self.dt = dt
        world = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(world)
        shape_cfg = newton.ModelBuilder.ShapeConfig(mu=0.5)
        for sensor_id in range(sensors_per_env):
            offset_x = 0.3 * sensor_id
            plate = world.add_body(
                xform=wp.transform(wp.vec3(offset_x, 0.0, 0.0), wp.quat_identity()),
                label=f"plate_{sensor_id}",
                is_kinematic=True,
            )
            world.add_shape_box(
                plate,
                hx=0.1,
                hy=0.1,
                hz=0.01,
                cfg=shape_cfg,
                label=f"plate_shape_{sensor_id}",
            )
            load = world.add_body(
                xform=wp.transform(
                    wp.vec3(offset_x, 0.0, 0.061), wp.quat_identity()
                ),
                label=f"load_{sensor_id}",
            )
            world.add_shape_box(
                load,
                hx=0.05,
                hy=0.05,
                hz=0.05,
                cfg=shape_cfg,
                label=f"load_shape_{sensor_id}",
            )

        builder = newton.ModelBuilder()
        builder.replicate(world, env_count)
        self.model = builder.finalize(device=device)
        self.model.set_gravity(wp.vec3(0.0, 0.0, -9.81))
        self.plate_indices = [
            index
            for index, label in enumerate(self.model.body_label)
            if label.startswith("plate_")
        ]
        self.load_indices = [
            index
            for index, label in enumerate(self.model.body_label)
            if label.startswith("load_")
        ]
        expected_count = env_count * sensors_per_env
        if (
            len(self.plate_indices) != expected_count
            or len(self.load_indices) != expected_count
        ):
            raise RuntimeError(
                "replicated Newton sensor/load body layout is inconsistent"
            )

        contact_capacity = max(64, 8 * expected_count)
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            separate_worlds=True,
            njmax=contact_capacity,
            nconmax=contact_capacity,
            solver="newton",
            integrator="implicitfast",
            cone="elliptic",
            iterations=20,
            ls_iterations=20,
            impratio=1.0,
        )
        self.state = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(
            self.model,
            self.model.joint_q,
            self.model.joint_qd,
            self.state,
        )
        free_before_sensor = int(device.free_memory) if device.is_cuda else None
        self._free_before_sensor = free_before_sensor
        self.native_sensor = NewtonContactSensor(
            self.model,
            sensing_bodies=self.plate_indices,
            measure_total=True,
        )
        width, height = resolution
        self.tactile_sensor = MeshTactileSensor(
            self.model,
            sensing_body_indices=self.plate_indices,
            sensor_names=[
                f"env_{env_id}/sensor_{sensor_id}"
                for env_id in range(env_count)
                for sensor_id in range(sensors_per_env)
            ],
            counterpart_body_indices=self.load_indices,
            grid_config=TactileGridConfig(
                width=width,
                height=height,
                uv_bounds_m=(-0.1, 0.1, -0.1, 0.1),
                origin_local_m=(0.0, 0.0, 0.01),
                normal_tolerance_m=0.01,
                bidirectional=True,
                contact_spread_sigma_m=0.0 if device.is_cuda else 0.01,
                contact_spread_radius_m=0.0 if device.is_cuda else 0.03,
                spatial_response_sigma_m=0.01,
                spatial_response_radius_m=0.03,
                requires_grad=False,
            ),
        )
        self.contacts = newton.CollisionPipeline(
            self.model, rigid_contact_max=self.solver.get_max_contact_count(),
            soft_contact_max=0,
        ).contacts()
        self.observables = self.solver.observables(
            self.native_sensor.solver_observable_kinds, contacts=self.contacts,
        )
        _synchronize(device)
        free_after_sensor = int(device.free_memory) if device.is_cuda else None
        self.gpu_sensor_resident_delta_bytes = (
            max(0, free_before_sensor - free_after_sensor)
            if free_before_sensor is not None and free_after_sensor is not None
            else None
        )
        self._refresh_sensor_memory()

    def _refresh_sensor_memory(self) -> None:
        native_arrays = [
            getattr(self.native_sensor, name, None)
            for name in (
                "total_force",
                "force_matrix",
                "total_force_friction",
                "force_matrix_friction",
                "position_matrix",
                "sensing_transforms",
            )
        ]
        contact_arrays = [
            value
            for value in vars(self.contacts).values()
            if isinstance(value, wp.array)
        ]
        self.sensor_persistent_buffer_bytes = _array_bytes(
            [self.tactile_sensor, self.observables.contact_f, *native_arrays, *contact_arrays]
        )
        if self.device.is_cuda and self._free_before_sensor is not None:
            _synchronize(self.device)
            self.gpu_sensor_resident_delta_bytes = max(
                0,
                self._free_before_sensor - int(self.device.free_memory),
            )

    def physics_step(self) -> None:
        self.state.clear_forces()
        self.solver.step(self.state, self.state, self.control, self.contacts, self.dt, observables=self.observables)

    def contact_step(self) -> None:
        self.physics_step()
        self.native_sensor.update(self.state, self.contacts, observables=self.observables)

    def sensor_step(self) -> None:
        self.contact_step()
        self.tactile_sensor.update(self.state, self.contacts, self.dt, observables=self.observables)

    def correctness(self, *, samples: int = 8) -> dict[str, Any]:
        native_samples = []
        taxel_samples = []
        for _ in range(samples):
            self.sensor_step()
            _synchronize(self.device)
            native_samples.append(
                np.asarray(self.native_sensor.total_force.numpy(), dtype=np.float64)
            )
            taxel_samples.append(
                np.asarray(
                    self.tactile_sensor.field_reading().force_grid_N.sum(axis=(1, 2)),
                    dtype=np.float64,
                )
            )
        native = np.mean(native_samples, axis=0)
        taxel = np.mean(taxel_samples, axis=0)
        conservation = np.linalg.norm(taxel - native, axis=1)
        native_norm = np.maximum(np.linalg.norm(native, axis=1), 1.0e-12)
        relative_conservation = conservation / native_norm
        load_mass = np.asarray(self.model.body_mass.numpy(), dtype=np.float64)[
            self.load_indices
        ]
        expected_force = load_mass * 9.81
        measured_force = np.abs(native[:, 2])
        load_relative_error = np.abs(measured_force - expected_force) / expected_force
        passed = bool(
            np.max(relative_conservation) <= 1.0e-4
            and np.max(load_relative_error) <= 2.0e-2
        )
        return {
            "status": "passed" if passed else "failed",
            "samples": samples,
            "mean_native_force_z_N": float(np.mean(native[:, 2])),
            "mean_taxel_force_z_N": float(np.mean(taxel[:, 2])),
            "expected_load_N": float(np.mean(expected_force)),
            "force_conservation_max_absolute_error_N": float(np.max(conservation)),
            "force_conservation_max_relative_error": float(
                np.max(relative_conservation)
            ),
            "static_load_max_relative_error": float(np.max(load_relative_error)),
            "tolerances": {
                "force_conservation_relative": 1.0e-4,
                "static_load_relative": 2.0e-2,
            },
        }


class _ParticleScalingSource:
    """Fixed device-resident particle contacts for MPM/SPH field scaling."""

    def __init__(self, device: Any, sensor_count: int) -> None:
        self.boundary_body_index = wp.array(
            np.arange(sensor_count, dtype=np.int32),
            dtype=wp.int32,
            device=device,
        )
        self.contacts = ParticleBoundaryContactBatch(
            impulse_world_ns=wp.array(
                np.tile(
                    np.asarray([[0.1, 0.0, 0.5]], dtype=np.float32),
                    (sensor_count, 1),
                ),
                dtype=wp.vec3,
                device=device,
            ),
            position_world_m=wp.array(
                np.tile(
                    np.asarray([[-0.1, -0.1, 0.0]], dtype=np.float32),
                    (sensor_count, 1),
                ),
                dtype=wp.vec3,
                device=device,
            ),
            boundary_ids=wp.array(
                np.arange(sensor_count, dtype=np.int32),
                dtype=wp.int32,
                device=device,
            ),
            boundary_body_index=self.boundary_body_index,
        )

    def collect_boundary_contacts(self, _state: Any) -> ParticleBoundaryContactBatch:
        return self.contacts


class _ParticleFieldScalingCase:
    def __init__(
        self,
        *,
        device: Any,
        env_count: int,
        sensors_per_env: int,
        resolution: tuple[int, int],
    ) -> None:
        self.device = device
        self.env_count = env_count
        self.sensors_per_env = sensors_per_env
        self.sensor_count = env_count * sensors_per_env
        self.source = _ParticleScalingSource(device, self.sensor_count)
        self.state = SimpleNamespace(
            body_q=wp.array(
                np.tile(
                    np.asarray(
                        [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]],
                        dtype=np.float32,
                    ),
                    (self.sensor_count, 1),
                ),
                dtype=wp.transform,
                device=device,
            )
        )
        free_before = int(device.free_memory) if device.is_cuda else None
        width, height = resolution
        self.sensor = MPMTactileSensor(
            self.source,
            [
                SimpleNamespace(
                    name=f"env_{env_id}/sensor_{sensor_id}",
                    _body_index=env_id * sensors_per_env + sensor_id,
                )
                for env_id in range(env_count)
                for sensor_id in range(sensors_per_env)
            ],
            grid_config=TactileGridConfig(
                width=width,
                height=height,
                uv_bounds_m=(-0.1, 0.1, -0.1, 0.1),
                normal_tolerance_m=0.01,
                bidirectional=True,
                contact_spread_sigma_m=0.01,
                contact_spread_radius_m=0.03,
                spatial_response_sigma_m=0.01,
                spatial_response_radius_m=0.03,
                requires_grad=False,
            ),
        )
        self.sensor_step()
        _synchronize(device)
        self.sensor_persistent_buffer_bytes = _array_bytes([self.sensor])
        self.gpu_sensor_resident_delta_bytes = (
            max(0, free_before - int(device.free_memory))
            if free_before is not None
            else None
        )

    def sensor_step(self) -> None:
        self.sensor.update(self.state, dt=0.25)

    def correctness(self) -> dict[str, Any]:
        field = self.sensor.field_reading()
        taxel = np.asarray(
            field.force_grid_N.sum(axis=(1, 2)), dtype=np.float64
        )
        aggregate = np.asarray(self.sensor.total_force.numpy(), dtype=np.float64)
        errors = np.linalg.norm(taxel - aggregate, axis=1)
        relative = errors / np.maximum(np.linalg.norm(aggregate, axis=1), 1.0e-12)
        passed = bool(np.max(relative) <= 1.0e-4)
        return {
            "status": "passed" if passed else "failed",
            "force_conservation_max_absolute_error_N": float(np.max(errors)),
            "force_conservation_max_relative_error": float(np.max(relative)),
            "tolerance": {"force_conservation_relative": 1.0e-4},
        }


def _run_particle_field_scaling(
    config: CharacterizationConfig,
    *,
    device: Any,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for env_count in config.env_counts:
        for sensors_per_env in config.sensors_per_env:
            for resolution in config.taxel_resolutions:
                case = _ParticleFieldScalingCase(
                    device=device,
                    env_count=env_count,
                    sensors_per_env=sensors_per_env,
                    resolution=resolution,
                )
                timing = _measure_operations(
                    {"sensor_only": case.sensor_step},
                    device=device,
                    warmup_steps=config.warmup_steps,
                    sample_steps=config.sample_steps,
                    env_count=env_count,
                    sensors_per_env=sensors_per_env,
                    sensor_operation_names=("sensor_only",),
                )
                correctness = case.correctness()
                taxels = env_count * sensors_per_env * resolution[0] * resolution[1]
                records.append(
                    {
                        "backend": "shared-mpm-sph-particle-boundary-field",
                        "scope": (
                            "deterministic normalized device-resident contact replay; "
                            "sensor kernels only, not physics throughput"
                        ),
                        "env_count": env_count,
                        "sensors_per_env": sensors_per_env,
                        "sensor_count_total": env_count * sensors_per_env,
                        "contacts_per_sensor": 1,
                        "taxel_resolution": list(resolution),
                        "taxel_count_total": taxels,
                        "timing": timing,
                        "memory": {
                            "sensor_persistent_buffer_bytes": (
                                case.sensor_persistent_buffer_bytes
                            ),
                            "sensor_persistent_bytes_per_taxel": (
                                case.sensor_persistent_buffer_bytes / taxels
                            ),
                            "gpu_sensor_resident_delta_bytes": (
                                case.gpu_sensor_resident_delta_bytes
                            ),
                        },
                        "correctness": correctness,
                    }
                )
                del case
                gc.collect()
    return records


def _run_newton_scaling(
    config: CharacterizationConfig,
    *,
    device: Any,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for env_count in config.env_counts:
        for sensors_per_env in config.sensors_per_env:
            for resolution in config.taxel_resolutions:
                case = _NewtonRigidLoadCase(
                    device=device,
                    env_count=env_count,
                    sensors_per_env=sensors_per_env,
                    resolution=resolution,
                    dt=config.dt,
                )
                for _ in range(config.settle_steps):
                    case.physics_step()
                case.sensor_step()
                _synchronize(device)
                case._refresh_sensor_memory()
                timing = _measure_operations(
                    {
                        "physics_only": case.physics_step,
                        "physics_plus_contact": case.contact_step,
                        "physics_plus_sensor": case.sensor_step,
                    },
                    device=device,
                    warmup_steps=config.warmup_steps,
                    sample_steps=config.sample_steps,
                    env_count=env_count,
                    sensors_per_env=sensors_per_env,
                    sensor_operation_names=(
                        "physics_plus_contact",
                        "physics_plus_sensor",
                    ),
                )
                correctness = case.correctness()
                physics_ms = float(timing["physics_only"]["mean_ms"])
                sensor_ms = float(timing["physics_plus_sensor"]["mean_ms"])
                taxels = env_count * sensors_per_env * resolution[0] * resolution[1]
                records.append(
                    {
                        "backend": (
                            f"newton-{_package_version('newton')}-solver-mujoco"
                        ),
                        "rigid_contact_model": case.tactile_sensor.contact_model,
                        "env_count": env_count,
                        "sensors_per_env": sensors_per_env,
                        "sensor_count_total": env_count * sensors_per_env,
                        "taxel_resolution": list(resolution),
                        "taxel_count_total": taxels,
                        "timing": timing,
                        "sensor_latency_overhead_percent": (
                            100.0 * (sensor_ms - physics_ms) / physics_ms
                        ),
                        "physics_throughput_loss_percent": (
                            100.0
                            * (
                                float(
                                    timing["physics_only"][
                                        "environment_steps_per_second"
                                    ]
                                )
                                - float(
                                    timing["physics_plus_sensor"][
                                        "environment_steps_per_second"
                                    ]
                                )
                            )
                            / float(
                                timing["physics_only"]["environment_steps_per_second"]
                            )
                        ),
                        "memory": {
                            "sensor_persistent_buffer_bytes": (
                                case.sensor_persistent_buffer_bytes
                            ),
                            "sensor_persistent_bytes_per_taxel": (
                                case.sensor_persistent_buffer_bytes / taxels
                            ),
                            "gpu_sensor_resident_delta_bytes": (
                                case.gpu_sensor_resident_delta_bytes
                            ),
                        },
                        "correctness": correctness,
                    }
                )
                del case
                gc.collect()
    return records


def _genesis_sync(backend: str) -> None:
    if backend in {"gpu", "cuda"}:
        import torch

        torch.cuda.synchronize()


def _build_genesis_load_scene(
    *,
    env_count: int,
    sensors_per_env: int,
    dt: float,
    with_sensors: bool,
) -> tuple[Any, list[Any]]:
    import genesis as gs

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(
            dt=dt,
            substeps=1,
            gravity=(0.0, 0.0, -9.81),
        ),
        show_viewer=False,
    )
    material = gs.materials.Rigid(rho=1000.0, friction=0.5)
    sensors = []
    for sensor_id in range(sensors_per_env):
        offset_x = 0.3 * sensor_id
        plate = scene.add_entity(
            morph=gs.morphs.Box(
                pos=(offset_x, 0.0, 0.0), size=(0.2, 0.2, 0.02), fixed=True
            ),
            material=material,
        )
        scene.add_entity(
            morph=gs.morphs.Box(
                pos=(offset_x, 0.0, 0.061), size=(0.1, 0.1, 0.1), fixed=False
            ),
            material=material,
        )
        if with_sensors:
            sensors.append(
                scene.add_sensor(
                    gs.options.sensors.ContactForce(
                        entity_idx=plate.idx,
                        link_idx_local=0,
                    )
                )
            )
    scene.build(n_envs=env_count)
    return scene, sensors


def _run_genesis_oracle(
    config: CharacterizationConfig, *, backend: str
) -> list[dict[str, Any]]:
    import genesis as gs

    selected = {"cpu": gs.cpu, "gpu": gs.gpu, "cuda": gs.cuda}[backend]
    if not getattr(gs, "_initialized", False):
        gs.init(backend=selected, logging_level="warning")
    records: list[dict[str, Any]] = []
    for env_count in config.env_counts:
        for sensors_per_env in config.sensors_per_env:
            physics_scene, _ = _build_genesis_load_scene(
                env_count=env_count,
                sensors_per_env=sensors_per_env,
                dt=config.dt,
                with_sensors=False,
            )
            sensor_scene, sensors = _build_genesis_load_scene(
                env_count=env_count,
                sensors_per_env=sensors_per_env,
                dt=config.dt,
                with_sensors=True,
            )

            def physics_step() -> None:
                physics_scene.step()

            def sensor_step() -> None:
                sensor_scene.step()
                for sensor in sensors:
                    sensor.read_ground_truth()

            for _ in range(config.settle_steps):
                physics_step()
                sensor_step()
            _genesis_sync(backend)
            timing = _measure_operations(
                {"physics_only": physics_step, "physics_plus_sensor": sensor_step},
                device=wp.get_device("cpu"),
                warmup_steps=config.warmup_steps,
                sample_steps=config.sample_steps,
                env_count=env_count,
                sensors_per_env=sensors_per_env,
                synchronize=lambda: _genesis_sync(backend),
                sensor_operation_names=("physics_plus_sensor",),
            )
            _genesis_sync(backend)
            force_rows = []
            for _ in range(8):
                sensor_step()
                _genesis_sync(backend)
                force_rows.extend(
                    np.asarray(
                        sensor.read_ground_truth().detach().cpu(), dtype=np.float64
                    )
                    for sensor in sensors
                )
            forces = np.concatenate(
                [row.reshape(-1, 3) for row in force_rows], axis=0
            )
            load_error = np.abs(np.abs(forces[:, 2]) - 9.81) / 9.81
            passed = bool(np.max(load_error) <= 2.0e-2)
            physics_ms = float(timing["physics_only"]["mean_ms"])
            sensor_ms = float(timing["physics_plus_sensor"]["mean_ms"])
            records.append(
                {
                    "backend": f"genesis-{_package_version('genesis-world')}-{backend}",
                    "env_count": env_count,
                    "sensors_per_env": sensors_per_env,
                    "sensor_count_total": env_count * sensors_per_env,
                    "timing": timing,
                    "sensor_latency_overhead_percent": (
                        100.0 * (sensor_ms - physics_ms) / physics_ms
                    ),
                    "correctness": {
                        "status": "passed" if passed else "failed",
                        "mean_native_force_z_N": float(np.mean(forces[:, 2])),
                        "expected_load_N": 9.81,
                        "static_load_max_relative_error": float(np.max(load_error)),
                        "tolerance": {"static_load_relative": 2.0e-2},
                    },
                    "scope": (
                        "native aggregate contact force; no LitchiSim taxel projection"
                    ),
                }
            )
            physics_scene.destroy()
            sensor_scene.destroy()
            gc.collect()
    return records


def _oracle_comparison(
    newton_records: Iterable[Mapping[str, Any]],
    genesis_records: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    first_resolution: dict[tuple[int, int], Mapping[str, Any]] = {}
    for record in newton_records:
        key = (int(record["env_count"]), int(record["sensors_per_env"]))
        first_resolution.setdefault(key, record)
    comparisons = []
    for genesis in genesis_records:
        key = (int(genesis["env_count"]), int(genesis["sensors_per_env"]))
        newton = first_resolution[key]
        newton_force = abs(float(newton["correctness"]["mean_native_force_z_N"]))
        genesis_force = abs(float(genesis["correctness"]["mean_native_force_z_N"]))
        comparisons.append(
            {
                "env_count": key[0],
                "sensors_per_env": key[1],
                "newton_mean_load_N": newton_force,
                "genesis_mean_load_N": genesis_force,
                "absolute_difference_N": abs(newton_force - genesis_force),
                "difference_relative_to_mg": abs(newton_force - genesis_force) / 9.81,
                "interpretation": (
                    "static-load oracle only; solver trajectories and contact "
                    "manifolds are intentionally not asserted equal"
                ),
            }
        )
    return comparisons


def run_characterization(config: CharacterizationConfig) -> dict[str, Any]:
    """Execute the complete requested characterization and return JSON-safe data."""

    started = time.time()
    device = wp.get_device(config.device)
    contract = validate_tactile_contract(str(device))
    zero_copy = validate_zero_copy(str(device))
    gradients = validate_tactile_gradients(str(device))
    particle_scaling = _run_particle_field_scaling(config, device=device)
    scaling = _run_newton_scaling(config, device=device)

    genesis_records: list[dict[str, Any]] = []
    genesis_backend = config.genesis_backend or ("gpu" if device.is_cuda else "cpu")
    if config.include_genesis:
        genesis_records = _run_genesis_oracle(config, backend=genesis_backend)

    checks_pass = all(
        record["status"] == "passed" for record in (contract, zero_copy, gradients)
    ) and all(
        record["correctness"]["status"] == "passed"
        for record in (*particle_scaling, *scaling)
    )
    if config.include_genesis:
        checks_pass &= all(
            record["correctness"]["status"] == "passed"
            for record in genesis_records
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "completed" if checks_pass else "failed",
        "protocol": {
            "id": PROTOCOL_ID,
            "version": PROTOCOL_VERSION,
            "timing_boundary": (
                "host launch through device synchronization for every sample"
            ),
            "latency_statistics": "per-step synchronized wall latency",
            "warmup_excluded": True,
            "rotating_operation_order": True,
            "fairness": {
                "scene": "0.1 m, 1 kg cube resting on a fixed 0.2 m plate",
                "units": "SI",
                "gravity_m_s2": [0.0, 0.0, -9.81],
                "friction": 0.5,
                "dt_s": config.dt,
                "headless": True,
                "protocol_cuda_graph_capture": False,
                "physics_and_sensor_state": (
                    "same settled Newton scene per scaling case"
                ),
                "genesis_scope": "independent equilibrium aggregate-force oracle",
            },
        },
        "config": {
            "device": str(device),
            "env_counts": list(config.env_counts),
            "sensors_per_env": list(config.sensors_per_env),
            "taxel_resolutions": [list(value) for value in config.taxel_resolutions],
            "settle_steps": config.settle_steps,
            "warmup_steps": config.warmup_steps,
            "sample_steps": config.sample_steps,
            "include_genesis": config.include_genesis,
            "genesis_backend": genesis_backend if config.include_genesis else None,
            "runtime_tactile_requires_grad": False,
        },
        "runtime": {
            "created_at_unix_s": started,
            "elapsed_seconds": time.time() - started,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "device": str(device),
            "device_is_cuda": bool(device.is_cuda),
            "device_total_memory_bytes": int(device.total_memory),
            "versions": {
                "litchisim": _package_version("litchisim"),
                "newton": _package_version("newton"),
                "warp": _package_version("warp-lang"),
                "torch": _package_version("torch"),
                "genesis": _package_version("genesis-world"),
            },
        },
        "checks": {
            "cross_solver_contract_and_force_conservation": contract,
            "warp_to_torch_zero_copy": zero_copy,
            "analytical_vs_finite_difference_gradient": gradients,
        },
        "newton_scaling": scaling,
        "particle_field_scaling": particle_scaling,
        "genesis_native_oracle": genesis_records,
        "newton_genesis_static_load_comparison": _oracle_comparison(
            scaling, genesis_records
        ),
    }


def write_characterization(
    path: str | Path,
    result: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> Path:
    """Write one managed JSON artifact without replacing it implicitly."""

    output = Path(path).expanduser().resolve()
    if output.exists() and not overwrite:
        raise FileExistsError(
            f"sensor characterization output already exists: {output}; "
            "pass overwrite=True to replace it"
        )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return output


__all__ = [
    "CharacterizationConfig",
    "PROTOCOL_ID",
    "PROTOCOL_VERSION",
    "SCHEMA_VERSION",
    "parse_positive_ints",
    "parse_resolutions",
    "run_characterization",
    "validate_tactile_contract",
    "validate_tactile_gradients",
    "validate_zero_copy",
    "write_characterization",
]
