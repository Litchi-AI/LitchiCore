# Balloon inflation

This scene couples a reciprocating hand pump, a lumped isothermal ideal-gas
chamber, the shared pneumatic pressure sensor, and a reduced-order elastic
membrane. The balloon starts as a small empty latex pouch, approximately
14 mm wide and 30 mm long, hanging below its pinned mouth. Its nearly touching
walls contain only 0.04% of the taut-envelope volume. Gas first unfolds and
expands the pouch; positive
elastic tension begins at the taut volume. The volume-preserving folded shape
basis keeps the visible enclosed volume consistent with the gas chamber.
Each compression stroke transfers its swept ambient-air volume
through an ideal check valve. Gas pressure and the membrane's monotonic
pressure--volume curve determine the target volume. Slack unfolding follows
quasi-static gas equilibrium to avoid artificial back pressure in the tiny
initial cavity; finite response time applies once the membrane is taut.
Opening the vent equalizes the
chamber and lets membrane elasticity contract the balloon.

### Contact-driven pump (CLI default)

```bash
uv run litchisim run balloon-pump --headless
uv run --locked --group ovrtx --python 3.12 python -m demos.household.balloon_pump.render_ovrtx \
  --config configs/balloon_pump_contact.yaml --out outputs/balloon_pump/contact
```

The contact preset uses a torque-limited Panda arm and an articulated Wuji2
hand. The motor controller requests wrist motion. Fingertip contact drives a
passive slider with a preloaded return spring. Newton's SolverMuJoCo advances the arm,
hand and piston at 960 Hz. The pneumatic model samples measured piston travel
at 240 Hz. Positive travel injects gas through a check valve. Gauge pressure
times piston area resists compression and the reaction drops out on return.
A velocity ramp smooths check valve engagement. Independent world checks
require six loaded compressions and six complete releases with the stock preset.
Setting `robot.action_scale=0` leaves the wrist at its starting pose. No air
should enter and the inflation check should fail.

An automatic vent opens after the hand withdraws. The contact preset applies
one exponential venting increment per pneumatic tick. The clamp and pump
barrel are fixed. The rod and hand occupy separate contact scenes. The hand
can press the plunger but cannot touch the hose or the membrane. Camera cuts
sample the original physical timeline.

### GPU execution

Set `sim.device` to the CUDA device and `sim.num_envs` to the number of
independent chambers and hoses. The [controller](gpu.py) samples the fixed
robot command sequence once, then advances delivered gas, pressure and
membrane response in float64. Every world has a complete Newton rod, table
and clamps. The rod uses Newton's float32 state. Geometry and pressure
plots sample the first world. Final checks cover every rod and gas cycle.

The original benchmark preset uses an FR3 arm with a prescribed Sharpa pinch grasp on the pump handle. IK
constructs a joint path and hand forward kinematics determines actual piston
compression, which determines air delivery. The grasp is a fixed attachment,
not a friction/contact grasp simulation. The other source-carrier arm is not
displayed. Handle tracking and achieved stroke are verified with the sequence.

The rubber hose is a Newton VBD elastic rod with gravity, stretch/bend/twist
resistance and table contact. Its two ends are clamped to the pump nozzle and
balloon neck; a slack initial routing settles under gravity before pumping.
The terminal hose bend approaches from above the suspended balloon.
A table-mounted base, post and crossbar carry a rubber-lined terminal clamp.
The fixture's solid collision shapes belong to the same kinematic body as the
terminal fixed joint, making the supported end explicit in both simulation and
rendering. Clamp grip uses that fixed joint, rather than frictional ring contact.
Wall mass and joint stiffness are derived from the configured hollow section,
rubber density and Young's modulus. OVRTX draws a smooth tube through the
simulated centerline. Hose motion is not prescribed by an animation curve.

Run the full inflate/vent sequence headlessly:

```bash
uv run litchisim run balloon-pump --config configs/balloon_pump.yaml --headless
```

Render the full sequence with **NVIDIA OVRTX**:

```bash
uv run --locked --group ovrtx --python 3.12 python \
  -m demos.household.balloon_pump.render_ovrtx \
  --out outputs/balloon_pump/run_001/artifacts/ovrtx
```

The entry point advances the existing pneumatic model at its configured step
rate, verifies inflation and venting, and captures the moving plunger,
deforming balloon, and hose as time-sampled USD. OVRTX replays that animation
in an isolated worker without advancing physics. This uses the animated USD
path because the rigid OVRTX v1 bundle does not support moving mesh vertices.
The configured piston displacement and slack-envelope parameters determine
the inflation; the renderer does not supply a separate balloon animation.

The exporter writes `balloon.usdc`, the resolved `config.yaml`, and
`capture.json` with pressure and volume samples. Rendering consumes this stage
and writes its own manifest. Use a new output directory for
each run. `--capture-only` exports and verifies the sequence without starting
the renderer. `--python /path/to/ovrtx/python` selects an existing renderer
environment; `--oidn-library /path/to/libOpenImageDenoise.so` optionally enables
CPU denoising. See the [OVRTX setup guide](../../../README.md#render-a-demo)
for dependencies and GPU requirements.

Record the deforming surface and pressure plots:

```bash
uv run litchisim run balloon-pump \
  --frontend rerun,recorder \
  --out-path outputs/balloon_pump.rrd \
  --record outputs/balloon_pump.npz
```

This is a reduced-order pneumatic model, not compressible CFD or full shell
finite elements. It captures gas amount, pressure-volume coupling, pump
displacement, back-pressure-limited delivery, leakage/venting, and elastic
membrane resistance. Downward sag and wrinkles use a geometric shape basis
rather than a shell/gravity or buckling solve. It does not resolve hose pressure waves,
valve inertia, gas temperature transients, latex rupture, or plasticity.

### Workshop film

The contact preset renders the recorded take at a craft bench. For a full-HD
film in an environment with OVRTX and FFmpeg installed, use a new output
directory and run

```bash
litchisim demo render balloon-pump --out outputs/balloon_pump/film --width 1920 --height 1080 --samples 128
```

The video is in `render/demo.mp4`. The adjacent `render_look/` directory
contains the USD presentation layer, thin-walled latex shader and generated
surface maps. Keep it with the take and render directories when moving them.
The layer uses the existing workshop, exposes the wood under the decorative
mat and adds stationary craft supplies. It reframes the stock contact shots
at their original cut times. The captured camera, animated geometry and
sampling rate remain in `balloon.usdc`. Capture-only runs skip the look.

## Solver scope

The chamber updates gas amount. The
[membrane equilibrium](../../../src/litchisim/engine/backend/custom/pneumatic_batch.py)
separately predicts volume from gas amount, ambient conditions and the membrane law.
Check pressure balance through the slack to taut transition. The piston travel and
backpressure in [the pump](gpu.py) supply the local inflow boundary.
