"""Unified tactile API with MPM, SPH, and explicit-mesh adapters."""

from .base import (
    TactileFieldDeviceReading,
    TactileFieldReading,
    TactileGridConfig,
    TactileObservationParameters,
    TactileReading,
    TactileSensorBase,
    TactileSensorInput,
    TactileSensorSpec,
    TactileSolverKind,
)
from .mesh import MeshTactileSensor, RigidTactileSensor
from .contact_patch import MeshContactPatchConfig
from .mpm import MPMTactileSensor
from .sph import SPHTactileSensor
from .tacmap import NewtonTacMapSensor
from .temporal import (
    TactileTemporalFilter,
    apply_differentiable_tactile_temporal_response,
)
from ...engine.contact import ParticleBoundaryContactBatch
from .group import (
    TactileDeviceReadout,
    TactileSensorGroup,
    TactileSensorUnit,
    TactileSurfaceGeometry,
)
from .layout import (
    TactileFrameEncoder,
    TactileMatrixFrame,
    TactileMatrixLayout,
    TactileReadoutSpec,
    fit_tactile_surface_grid,
)
from .proximity import (
    MeshProximityTactileInput,
    MeshProximityTactileReading,
    MeshProximityTactileSensor,
)
# Device presets now live above individual sensor families. Keep the previous
# tactile-level names as compatibility imports for downstream callers.
from ..presets import (
    SHARPA_WAVE_TACTILE_ZONES,
    TACTILE_SENSOR_PRESETS,
    WUJI_HAND_V1_READOUT,
    WUJI_TACTILE_COLS,
    WUJI_TACTILE_MAX_PRESSURE_PA,
    WUJI_TACTILE_MAX_SAMPLE_HZ,
    WUJI_TACTILE_ROWS,
    WUJI_TACTILE_ZONES,
    WujiHandTactileEncoder,
    WujiHandTactileFrame,
    WujiHandTactileLayout,
    create_sharpa_wave_sensor_group,
    create_tactile_sensor_group,
    create_wuji_hand_v1_sensor_group,
)

__all__ = [
    "NewtonTacMapSensor",
    "MPMTactileSensor",
    "ParticleBoundaryContactBatch",
    "SPHTactileSensor",
    "MeshProximityTactileInput",
    "MeshProximityTactileReading",
    "MeshProximityTactileSensor",
    "MeshTactileSensor",
    "MeshContactPatchConfig",
    "RigidTactileSensor",
    "SHARPA_WAVE_TACTILE_ZONES",
    "TACTILE_SENSOR_PRESETS",
    "TactileDeviceReadout",
    "TactileFieldDeviceReading",
    "TactileFieldReading",
    "TactileFrameEncoder",
    "TactileGridConfig",
    "TactileObservationParameters",
    "TactileMatrixFrame",
    "TactileMatrixLayout",
    "TactileReadoutSpec",
    "TactileReading",
    "TactileSensorGroup",
    "TactileSensorBase",
    "TactileSensorInput",
    "TactileSensorSpec",
    "TactileSensorUnit",
    "TactileSolverKind",
    "TactileSurfaceGeometry",
    "TactileTemporalFilter",
    "WUJI_HAND_V1_READOUT",
    "WUJI_TACTILE_COLS",
    "WUJI_TACTILE_MAX_PRESSURE_PA",
    "WUJI_TACTILE_MAX_SAMPLE_HZ",
    "WUJI_TACTILE_ROWS",
    "WUJI_TACTILE_ZONES",
    "WujiHandTactileEncoder",
    "WujiHandTactileFrame",
    "WujiHandTactileLayout",
    "apply_differentiable_tactile_temporal_response",
    "create_sharpa_wave_sensor_group",
    "create_tactile_sensor_group",
    "create_wuji_hand_v1_sensor_group",
    "fit_tactile_surface_grid",
]
