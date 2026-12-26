# Sensors

This package keeps simulation observations separate from solver and frontend
code. Public sensor pose inputs and Newton-resident pose storage both use
native `xyzw` order.

## Package layout

Each sensor family owns a subpackage. Its `base.py` contains the small common
call interface; implementation files are selected by the data representation
they consume, not by a hard-coded list of solver class names.

The files above those family packages have separate roles: `group.py` defines
independently initialized units and heterogeneous groups, while `presets/`
describes complete physical-device sensor layouts such as Sharpa and Wuji.

| Subpackage | Implementations |
|---|---|
| `camera/` | Newton scene ray casting and optional RGB post-processing |
| `contact/` | Newton explicit contact manifold and force arrays |
| `imu/` | Rigid-body history and stable-point history |
| `pneumatic/` | Lumped gas chambers, scalar pressure sensing, attachment capacity, and elastic membrane coupling |
| `tactile/` | normalized MPM/SPH boundary impulses, explicit mesh-contact forces, and geometry-only mesh proximity |
| `thermal/` | Stable-ID particle temperature transport and idealized visible-surface camera |

Every public implementation inherits `SensorBase` and exposes a `SensorSpec`.
The spec records only the adapter name, required native inputs, normalized
outputs, and whether the implementation is differentiable. Scene authors
select the appropriate adapter explicitly; the sensor package does not attempt
to infer solver or environment compatibility.

## Implementations

| Class | Interaction or observation | Device output |
|---|---|---|
| `NewtonContactSensor` | Rigid mesh--mesh contact | Newton `SensorContact` Warp arrays; force values are N |
| `MPMTactileSensor` | Rigid collider--MPM point/grid contact | World-frame total force plus optional sensor-local dense taxel force, pressure, depth, signal, and point grids |
| `SPHTactileSensor` | SPH particle--mesh boundary contact | The same reaction-force and dense elastomer modalities from fixed-capacity SPH boundary contacts |
| `MeshTactileSensor` | Newton rigid/hydroelastic mesh contact points | The same sensor-local dense tactile modalities, directly from solved contact forces and body-local contact points |
| `MeshProximityTactileSensor` | Mesh-to-surface distance without a force-reporting solver | Diagnostic proximity map and minimum distance; deliberately no force or pressure output |
| `NewtonCameraSensor` | Pinhole color, ray depth, forward depth, normals, albedo, and shape IDs | Newton per-view camera buffers exposed as world/camera Warp arrays |
| `RigidBodyIMUSensor` | Fixed local IMU frame on a Newton rigid mesh body | Differentiable Warp pose, velocity, gyroscope, compensated acceleration, and specific-force arrays |
| `PointIMUSensor` | Point kinematics at particle or mesh-vertex indices | Differentiable Warp position, velocity, acceleration, and specific-force arrays |
| `PneumaticPressureSensor` | Isothermal lumped ideal-gas chamber | Absolute/gauge pressure, volume, gas amount, and temperature |
| `PressureAttachmentSensor` | Sealed negative-pressure chamber | Cavity pressure plus normal/tangential attachment capacity |
| `ParticleThermalSensor` | Lagrangian particle temperature transport | Differentiable Warp temperature arrays with HashGrid-accelerated diffusion |
| `ParticleThermalCamera` | Idealized apparent temperature of visible opaque particle surfaces | Warp temperature, optical depth and validity images; hard visibility is not differentiable |

## Idealized surface thermal camera

`ParticleThermalCamera` observes nearest opaque spheres reconstructed from
fluid particle positions and temperatures. It does not advance heat transport
or expose all-particle temperatures or bulk statistics in its reading. Its
`ThermalCameraConfig` requires explicit image size, `fx/fy/cx/cy`, and a sphere
radius in metres. `world_from_camera` is a rigid 4x4 transform from optical
camera coordinates (+X right, +Y down, +Z forward) to the SI world frame.
Pixel rays pass through `(column + 0.5, row + 0.5)`; depth is optical Z in
metres, not ray range. No hardware calibration is inferred.

```python
camera = ParticleThermalCamera(config, world_from_camera=pose, device=device)
image = camera.update(particle_positions, particle_temperature_c,
                      occluder_depth_m=rigid_optical_depth)
```

Inputs are device-matched Warp arrays: vec3 positions `[P]`, float32
Celsius temperatures `[P]`, and optional float32 rigid-scene optical depths
`[height, width]`. The occluder image must use the same pose, intrinsics,
pixel centers and exposure time and exclude the fluid itself. Positive finite
depths block particles behind or at that surface; positive infinity means a
known unobstructed ray. Zero, negative, negative-infinite and NaN occluder depths
mean unknown visibility and invalidate the pixel. Omitting the image explicitly
assumes no rigid occlusion: walls, cups and robots are not inferred. A real
renderer that uses zero for background needs an explicit validity-aware adapter;
zero cannot silently become an unobstructed ray.

The reading exposes persistent `[height, width]` Warp arrays `temperature_c`,
`depth_m` and boolean `valid`, using the same kernels on CPU and CUDA. Both
numeric fields are zero for invalid pixels; consumers must carry the mask since
zero Celsius is observable. Every update overwrites the buffers, including an
empty input; copy them before retaining frame history. Nonfinite particle
positions are omitted. A nearest particle with unknown temperature masks its
pixel without revealing deeper particles. Equal-depth particles resolve in
source-index order. Sphere front surfaces outside the configured optical near/
far interval are clipped. Sampling performs no host particle readback.

This is an idealized apparent surface-temperature observer, not validated IR
radiometry. Sphere radius and sparse particle coverage affect visibility; no
continuous liquid surface is reconstructed. The adapter models no emissivity,
reflection, refraction, atmospheric attenuation, camera distortion/noise,
spatial response or exposure integration, and assigns no temperature to rigid
occluders. Surface imagery is distinct from a destination's bulk temperature.
Hard z-buffer and occlusion selection are non-differentiable. When changing this
adapter, check visibility, rigid occlusion, optical frames, mask semantics and
buffer reuse. Compare CPU and CUDA results when CUDA is available.

### Measured episode-profile postprocessor

`ThermalSensorProfile` validates an immutable
`litchi.thermal_sensor_profile/v1` file produced from a real episode.
`ThermalObservationModel` then maps the ideal policy-resolution liquid image to
the measured-profile policy interface. In the maintained full-frame
mode, ideal liquid pixels keep their simulated temperature, non-liquid pixels
use the episode-derived background prior, optional episode-observed noise is
added, and `valid` means a finite Celsius sample rather than liquid segmentation.
The original ideal liquid mask remains diagnostic-only.

The profile binds raw/policy shapes, finite-value convention, preprocessing,
cadence, recording transport latency and an observed noise estimate. Recording
latency is metadata and is not imposed on control. The profile does not identify
intrinsics/extrinsics, distortion, emissivity/reflections, absolute bias, exposure
response, liquid segmentation, bulk temperature, mass or task completion.

## Pneumatic pressure

`PneumaticChamber` conserves gas amount under externally supplied volume
changes and accepts ambient-referenced volumetric flow plus optional pressure
equalization. `PneumaticPressureSensor` is the observation boundary: absolute
pressure is in Pa, signed gauge pressure is chamber minus ambient, volume is in
m3, and gas amount is in mol.

`PressureAttachmentSensor` uses the same chamber and pressure sensor to turn a
sealed negative gauge pressure into area-limited normal and tangential force
capacity. Contact geometry and the criterion for establishing a seal remain
task-owned. `IsotropicMembraneCompliance` provides a monotonic reduced-order
pressure--volume relation for closed elastic chambers such as balloons.

`pressure_vertex_forces()` is the geometry coupling seam for a future
high-frequency or implicit shell solve. It integrates a uniform signed gauge
pressure over a closed triangle surface and conservatively distributes each
face force to its three vertices. The current balloon demo deliberately uses
the stable reduced-order membrane equilibrium rather than claiming validated
full fluid--structure interaction.

## Differentiable sensors

`RigidBodyIMUSensor`, `PointIMUSensor`, and `ParticleThermalSensor` are
Warp-native and have backward kernels enabled. Their `evaluate()` / `advance()`
methods allocate independent outputs for use in a multi-step `wp.Tape`;
`update()` / `step()` reuse buffers for lower-overhead runtime sampling.

`RigidBodyIMUSensor` binds each sensor to a Newton physics body plus a fixed
body-local position and `xyzw` orientation. It consumes consecutive states so
its single batched Warp kernel can differentiate the mounted-point velocity.
This includes the `omega x r` term for sensors away from the center of mass.
The default `reading.accelerometer` is gravity-compensated kinematic
acceleration, so a stationary supported body reads zero. The ideal raw
accelerometer signal remains available as `reading.specific_force`; construct
the sensor with `gravity_compensation=False` to make that the primary reading.

```python
imu = RigidBodyIMUSensor(
    model,
    body_indices=mesh_body_id,
    sensor_positions=(0.03, 0.0, 0.02),
    sensor_orientations_xyzw=(0.0, 0.0, 0.0, 1.0),
)

# Keep consecutive Newton states distinct; update() does not copy them.
reading = imu.update(current_state, previous_state, dt)
acceleration = reading.accelerometer       # sensor frame, gravity compensated
angular_velocity = reading.angular_velocity
raw_specific_force = reading.specific_force
```

A point-attached IMU has no intrinsic orientation, so it reports world-frame
linear kinematics and ideal accelerometer specific force. It can consume either
velocity history or three position samples. The same interface works for MPM
particles and deformable mesh vertices because both are point arrays.

Thermal transport is Lagrangian: temperature follows stable particle IDs as
the physics solver advects them. A Warp HashGrid builds a discrete neighbor
snapshot outside the tape, then a differentiable kernel evaluates compact
distance weights, diffusion, per-particle heating, and ambient exchange. Thus
gradients flow through temperature, point positions, heat rates, and thermal
parameters while neighbor membership is treated as piecewise constant.
The implementation is intentionally particle-only and does not model thermal
state on rigid or deformable meshes.

Runtime `step(..., substeps=N)` may divide one scalar integration interval into
`N` explicit heat steps while reusing that interval's fixed neighbor snapshot.
The default is one and preserves existing behavior. Each divided step still
enforces the sensor's conservative explicit-Euler stability bound; subcycling
does not calibrate diffusivity, change mechanical motion, or make neighbor
membership differentiable.

The Newton rigid-contact and tiled-camera adapters still contain upstream
kernels with backward disabled. The MPM dense tactile observation itself has
backward-enabled Warp kernels; end-to-end gradients through an MPM trajectory
still depend on which upstream solver operations were recorded by `wp.Tape`.

The contact adapters share the key `SensorContact` properties:
`device`, `total_force`, `sensing_indices`, `sensing_type`, and
`sensing_transforms`. Dense MPM and rigid tactile sensors additionally report
`contact_count`; optional matrix outputs remain `None` for the dense adapters.

`NewtonContactSensor` reads explicit rigid contact pairs and the forces written
by the selected Newton solver. Construct it after model finalization but before
`collision_pipeline.contacts()`, then call
`update(state, contacts, solver=solver)`.

`MPMTactileSensor` reads the impulses and world-space application positions
produced at MPM collider nodes. For a multi-substep frame:

```python
sensor.begin_frame()
for _ in range(substeps):
    solver.step(...)
    sensor.accumulate(state)
sensor.end_frame(frame_dt, state)
```

It reports frame-average force as
`sum(substep collider impulses) / frame_dt`. The aggregation and unit
conversion both run as Warp kernels; `.reading()` is the explicit host-copy
boundary used by logging and diagnostics.

Passing a `TactileGridConfig` additionally projects the same contacts into a
regular sensor-local taxel array. The device field contains:

- signed local `force_grid_N` and tangential `shear_force_N`;
- compressive `normal_force_N` and `pressure_Pa`;
- continuous `contact_depth_m`, `contact_signal`, and idealized `raw_signal`;
- deformed `points_grid_m` and continuous contact weights.

With positive `contact_spread_sigma_m` and `contact_spread_radius_m`, every
particle contact is reconstructed as a normalized Gaussian traction patch.
This removes solver-discretization spikes while conserving projected force.
The subsequent reduced-elastomer response is deliberately separate: a
separable spatial compliance filter converts pressure and shear traction into
normal depth, shear displacement, and three-channel marker displacement.
`spatial_response_sigma_m` controls deformation propagation without changing
`force_grid_N`; setting the spatial response sigma and radius to zero recovers
the local Winkler model.

For independently parameterized surfaces, pass a name-to-`TactileGridConfig`
mapping. Units in one dense adapter batch share only their output height and
width; their physical origin, axes, extent, tolerance, thresholds, stiffness,
depth scale, validity mask, reference geometry, and Gaussian spread may differ.
Use separate adapter batches when units require different output resolutions or
mix bilinear and Gaussian spreading.

The host `.field_reading()` adds a quantized uint8 `contact_map`, thresholded
mask, synthetic uint8 `raw_image`, reference geometry, normals, deformation
directions, and per-taxel surface areas. The raw-image proxy follows the real
sensor's differencing convention (`reference - contact`); pass a calibrated
`reference_image_gray` to reproduce its unloaded appearance. Depth and shear
displacement are calibratable reduced-order observations, not solver
penetration. `field_torch_reading()` exposes persistent zero-copy
`[sensor, channel, height, width]` views named `tactile`, `tactile_force`,
`tactile_pressure`, and `tactile_contact` for RL environments.
`TactileSequenceRecorder` writes these modalities as
`litchisim.tactile_field/v1`. Single-sensor files match the real capture's
`raw_image`, `contact_map`, `contact_depth_mm`, `force_xyz`,
`points_grid_mm`, `valid_mask`, `k`, and `seq` dimensions. The hardware-style
depth and point grid use quantized `contact_map * k`; separate continuous
fields retain the pre-quantization values needed for optimization. As in the
real SDK, `force_xyz` is the uncalibrated ray/depth proxy (default gain 0.12);
the physical sensor-local solver force is kept separately as `force_xyz_N`.
For the curved Colighting geometry, pass its no-load point grid and surface
normals as the reference surface and its calibrated camera rays as
`deformation_directions_sensor`; planar grids use surface normals by default.

`MeshTactileSensor` uses the same field and recording contracts for explicit
rigid or hydroelastic contacts. It filters raw contact pairs by sensing and
counterpart body IDs, preserving each individual contact location instead of
rasterizing only the already-aggregated `SensorContact.total_force`. Optional
`contact_spread_sigma_m` and `contact_spread_radius_m` reconstruct a normalized,
force-conserving Gaussian elastomer patch from each sparse rigid constraint.
The Gaussian weights, normalization, force projection, and appearance model
remain differentiable within the selected compact support.

On CUDA, the default rigid projection uses the normal load from each solved
constraint and the combined local curvature of the pad and counterpart. A
compressive load on a
sphere or capsule end produces a Hertz-like round footprint. A capsule or
cylinder barrel produces an ellipse aligned with its axis in the local pad
tangent plane. Ellipsoids use the two principal curvatures at the contact.
Triangle meshes use a symmetric normal derivative fitted per face on the
scaled collision geometry. Initialization caches the geometry for repeated
instances. A Warp nearest-face query selects its curvatures during sampling.
Flat faces, unresolved geometry and concave directions use zero object
curvature. The convex pad still forms a finite patch against a plane.
Multi-contact loads add in the force grid. A bounded,
antipodal quadrature distributes each resolved force over its own footprint
and preserves its first moment in the visible interior. At the pad edge or
an invalid taxel the unobserved fraction falls outside the dense field.
`total_force` still includes the complete solved contact force.

```python
from litchisim.sensor import MeshContactPatchConfig, MeshTactileSensor
from litchisim.sensor.presets import create_sensor_group

group = create_sensor_group("sharpa_wave", canonical_unit_names, sample_hz=30)
sensor = MeshTactileSensor(
    model, sensing_body_indices=pad_body_ids, sensor_names=pad_names,
    counterpart_body_indices=object_body_ids,
    grid_config=group.unit(canonical_unit_names[0]).grid,
    contact_patch=MeshContactPatchConfig(
        effective_modulus_pa=measured_effective_modulus_pa,
        pad_radius_m=measured_pad_radius_m,
        max_semiaxis_m=calibrated_contact_limit_m,
    ),
)
solver.step(state_in, state_out, control, contacts, dt, observables=observables)
sensor.update(state_out, contacts, dt, observables=observables)
field = sensor.field_device_reading()
```

The example assumes a shared mount. For independent mounts pass a mapping
from sensor name to fitted grid. One batch shares resolution, projection mode
and quadrature count. Each pad can have its own geometry and effective modulus.
With no template the Sharpa preset uses a 240 by 240
grid, a 0.35 mm spatial response sigma, 1.05 mm cutoff, a 128 MPa effective
modulus, a normal response stiffness of 1.056 GPa/m and frozen inference
parameters. The normal response gain was fitted to optical peaks. This preset uses a
load-conditioned fit under an equivalent spherical contact assumption.
Its effective modulus includes uncertainty in the load scale and geometry.
In a grid or YAML preset set `rigid_contact_model: load_curvature`
to require CUDA, shape data and zero fixed contact-spread sigma. The default
`auto` additionally supports legacy CPU and geometry-free fixtures, and honors
an explicit Gaussian spread. Select `point` with zero fixed spread to reproduce
the earlier projection. `contact_patch` accepts the four constructor parameters
shown in the API, including `sample_pairs`. The initial effective modulus is
4 MPa, pad radius 12 mm and semiaxis limit 5 mm. These are material priors.
Calibration requires a known indenter and measured normal load. Optical
spatial response remains independently configurable.

The approximation describes a small convex contact. Sharp edges, concave
seating and texture below the collision mesh resolution need separate
validation. For hydroelastic contact a patch is applied per solver constraint,
so changing the manifold discretization can change the resulting field.
Warp gradients are local to a fixed face, contact set and taxel neighborhood.

For batched rollout, use a Newton GPU solver that exports per-contact forces
(e.g. `SolverMuJoCo(use_mujoco_cpu=False, use_mujoco_contacts=True)` with
`ObservableKind.CONTACT_F`). Initialize buffers before capture. Physics,
contact-count gating, traction projection and separable compliance run on
the GPU and support CUDA Graph replay with varying contact counts. Call
`field_device_reading()` for resident buffers. Request host snapshots for
offline diagnostics. The curvature observation consumes solver forces and
does not feed an additional deformation force into dynamics.

The replicated `PhysicalBackend` accepts
`register_tactile("tips", sensing_bodies=..., counterpart_bodies=..., grid_config=grid)`
before `finalize()`. Selectors must match the same body slots in every world.
After each control step `tactile_pressure("tips")` exposes a persistent CUDA
tensor in Pa with shape `(world, pad, row, column)`. It uses the final solver
substep. Resetting selected worlds clears their rows.

The tactile package is split by contact-data adapter: `tactile/base.py` defines
the normalized contract, `tactile/mpm.py` adapts wrapped MPM contacts,
`tactile/sph.py` consumes SPH boundary reactions, and `tactile/mesh.py` consumes
explicit mesh contacts. MPM and SPH meet at the device-resident
`ParticleBoundaryContactBatch`; shared taxel geometry and the response model
live in `tactile/_field.py`. `RigidTactileSensor` remains a compatibility alias
of `MeshTactileSensor`.

Device composition is separate from sensor-family and solver adaptation.
`SensorUnit` owns one sensor's constructor parameters, mount, type, and sample
rate. `SensorGroup` combines heterogeneous units and records named structural
relationships. Family-specific descriptors such as `TactileSensorUnit` add
typed configuration while keeping the same group contract.

Real hardware topologies live at the sensor-package level under `presets/`, not
inside one sensor family. `create_sensor_group("sharpa_wave", ...)` creates the
optical pad group, while `create_sensor_group("wuji_hand_v1", ...)` creates
fitted palm/phalanx pressure units and two 24x32 glove readouts. A future preset
can add cameras or IMUs to either group without changing its device-level API.
Robot code supplies only surfaces and poses, so vendor packet layout and taxel
routing do not leak into kinematics classes.

`MeshProximityTactileSensor` is a separate geometry-only adapter for custom or
kinematic mesh environments that do not export resolved contact forces. It can
produce a spatially continuous diagnostic map, but it must not be interpreted
as a force, pressure, or elastomer-deformation measurement.

Runtime accumulation reuses buffers. For optimization, `evaluate_field(...)`
allocates independent outputs suitable for `wp.Tape`. Bilinear splatting,
normalized Gaussian spreading, force/pressure conversion, compliance, and point reconstruction are
differentiable while taxel-support membership, the validity gate, and the
contact threshold are treated as piecewise-constant discrete topology.
`make_observation_parameters()` creates independent per-sensor normal
stiffness, shear stiffness, and depth-scale arrays; supplying them to
`evaluate_field()` lets caller-owned calibration workflows differentiate
the sensor response without mutating runtime configuration. This does not by
itself establish a gradient through the upstream solver contact manifold.

`NewtonCameraSensor` wraps `SensorTiledCamera` and supports both the Newton
version pinned by this repository and the current upstream pinhole-ray API.
Camera poses are camera-to-world transforms. `set_camera_poses()` accepts
world-major positions and `xyzw` quaternions, while image arrays are shaped
`(world_count, camera_count, height, width)`. `set_look_at()` is available for
placing cameras by position, target, and up vector. Projection can be supplied
as either vertical field of view or an explicit OpenCV/ROS 3 x 3 intrinsic
matrix. Explicit intrinsics preserve calibrated `fx != fy` cameras: pixel rays
are converted from right/down/forward optical axes to Newton's
right/up/backward graphics convention inside the adapter.

## Characterization

`litchisim sensor characterize` runs the maintained sensor-method validation.
It measures a replicated Newton rigid load case across environment count,
sensor count, and taxel resolution; reports synchronized physics-only and
physics-plus-sensor throughput, p50/p95 latency, and persistent memory; and
checks Warp-to-Torch aliasing, analytical gradients against finite
differences, force conservation, and the shared rigid/MPM/SPH output contract.

An optional Genesis run is a matched native aggregate-contact load oracle. It
does not claim that Genesis implements LitchiSim's dense tactile field. The [characterization code](characterization.py) defines the measured workloads
and the fields written to the report.

## Geometric fingertip depth (TacMap)

`litchisim.sensor.tactile.NewtonTacMapSensor(model, state, num_envs, device, config)`
observes a homogeneous batch of articulated pads and rigid counterpart shapes.
Use `sensing_shapes` in pad order and `counterpart_shapes` to select geometry.
The required Newton shape-world IDs keep replicated and shared objects separate.
Pad geometry and mounting transforms must be identical across replicated worlds.
The sensor accepts analytic solids and closed, consistently wound triangle
meshes with positive scales. A calibrated NPZ `grid_file` contains shape-local
`points` (metres), outward `normals`, and an optional valid-pixel `mask`.
An external Sharpa point/normal directory or a projected collision surface can
also supply the grid. `surface_offset_m` shifts the reference surface;
`max_depth_m` clips its inward-normal ray exit distance.

- `sample(step=tick)` returns a reusable torch float32 tensor in metres with
  shape `[world, pad, 1, row, col]`. Supply the simulation tick for decimation
  and shared recorder reads. Call `mark_dirty()` after a reset.
- `evaluate_depth(body_q, pad_points_local=..., pad_normals_local=...)`
  returns a fresh raw Warp field for `wp.Tape`. Body poses use Newton xyzw
  quaternions. A calibration override grid is in the body-local frame.
- `evaluate_image(poses, smoothing_sigma_px=sigma, blur_radius_px=radius)`
  accepts a float32 torch pose tensor `[body,7]` on the sensor device.
  A scalar positive sigma can receive gradients with fixed pixel support.
  Omit smoothing for raw depth. Use a normalized quaternion parameterization.

The calibration APIs differentiate the selected contact at the supplied state.
Inactive and saturated pixels give zero gradient; switches between solids or
mesh faces can have unequal one-sided derivatives. A geometric image carries
no force units. Use the traction-based tactile adapters for pressure/shear.
Run the geometry and finite-difference checks with
`python -m litchisim.sensor.tactile.validate_tacmap`.

## C391 camera profile

For offline RGB captures, install the `vision` extra and call
`litchisim.sensor.camera.apply_real_c391_isp(frame, "cam0", seed=42)`.
The input is a nonempty uint8 RGB array with shape `(height, width, 3)`.
The three-camera helper `apply_real_c391_isp_3cam` uses a dictionary
keyed by `cam0` (head), `cam1` (right wrist) and `cam2` (left wrist).
The [profile](../../../configs/camera_isp/realsense_c391.json) sets
per-camera blur, lens falloff and noise. Use `enable_tone=True` for
the optional black floor and highlight curve. A seed makes noise
repeatable without changing the caller's random state. The filter
returns a new RGB image and leaves the source frame and depth unchanged.
