# Architecture

LitchiSim owns physics, sensors, native scene assets and the artifacts produced
by simulation. LitchiHarness orchestrates development and experiments.
LitChiMimic owns its task environments, training and policy export.

| Component | Responsibility |
| --- | --- |
| [Demo runner](src/litchisim/engine/runner.py) | Builds a scene from its configuration, calls the step function and sends snapshots to the selected frontends. |
| [Physics backends](src/litchisim/engine/backend/) | Advance physical state and expose it to the runner. See [solver identity and reuse](src/litchisim/engine/backend/custom/README.md#solver-identity-and-reuse) for how to identify independent physical predictions within a backend or demo. |
| [Sensors](src/litchisim/sensor/README.md) | Define observation contracts and simulator-specific adapters. |
| [Recorder cache](src/litchisim/render/cache.py) and [OVRTX bundle](src/litchisim/render/ovrtx/bundle.py) | Store the observations and scene state consumed by offline renderers. |
| [RL runtime](src/litchisim/rl/runtime.py) | Connects the simulator's own RL environments to simulation. [ManiSkill](src/litchisim/external/maniskill/README.md) and [RoboTwin](src/litchisim/external/robotwin/README.md) provide external task profiles. |
| [Demos](demos/README.md) | Compose task-specific scenes, controls and verification using versioned [runtime inputs](data/README.md). |

## Demo dynamics

Demos may implement their own physical response, use a Litchi mechanism or
step a Newton solver. MJCF model construction, kinematics, Jacobians and
decoding existing contact forces can use MuJoCo. Route rigid dynamics,
including evaluations at a fixed pose, through Newton. Select the Warp
backend of `SolverMuJoCo` on CUDA. Install the pinned `newton[sim]`
dependency to obtain the matching MJCF and Warp packages.

Use [CudaMjStep](src/litchisim/engine/backend/cuda_mj.py) for device-resident
controllers and [host_mjcf](src/litchisim/engine/backend/host_mjcf.py) for
single-world controllers that need a host observation each tick. Both use
[CompiledSolver](src/litchisim/engine/backend/newton_mjcf.py) to preserve
the compiled MJCF layout for control and feedback. The adapter specializes
Newton 1.9 conversion hooks. Recheck state, contact and reset behavior on
Newton upgrades. Device integration uses single precision. When a scene uses
nonzero margins with box or mesh shapes, the adapter disables incompatible
CCD modes on the device copy. Keep the original MJCF for indexing and
kinematics. Treat storage overflow as an error even when the final contact
count fits, since candidate pairs may have already been lost.

## Physical facade and task environments

The experimental `litchisim.physical/v1` facade defines rigid bodies,
articulations, state views and contact queries in the
[physical package](src/litchisim/engine/physical/). Its
[specifications](src/litchisim/engine/physical/specs.py) and
[runtime](src/litchisim/engine/physical/runtime.py) define the supported operations.
Physics conformance and task success require separate validation.
