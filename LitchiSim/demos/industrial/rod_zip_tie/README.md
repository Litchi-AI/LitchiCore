# Zip-tie rod bundling

A seven-axis Panda carries a right Wuji Hand 2 Beta2. The tie starts
threaded through its housing around five supported leads. The thumb and
index finger pinch the exposed tail, pull and release it. The ratchet
keeps the loop tight while the tail bends under its own weight.

## Run

Use the simulation environment with MuJoCo, PyTorch, Warp, USD and CUDA.
The worker uses a separate OVRTX Python.

```bash
uv run --locked litchisim demo assets rod-zip-tie --fetch
uv run --locked litchisim run rod-zip-tie --headless
uv run --locked litchisim demo render rod-zip-tie \
  --python .venv-ovrtx/bin/python --out outputs/rod_zip_tie/run_001
```

For a batched pull use `--set sim.num_envs=4096`. The default friction
coefficient applies to all worlds. Use a list for heterogeneous pads, for
example `--set sim.num_envs=2 --set 'cinch.pad_friction=[0.72,0.76]'`.
Each world has its own pawl, shear, tension and beam state. Only the
sampled robot path and fixed beam response are shared. The viewer displays
world zero. The terminal geometry check covers every world. To benchmark
full pulls, including a separate missed-grip test, run
`python benchmarks/cinch.py --num-envs 4096 --control --output "$RUN_ROOT/cinch.json"`.

The default `cinch` mode exports an overview and a fingertip close-up of
the same 60 Hz episode at 30 FPS with 32 path-tracing samples. Use
`--capture-only` for USD export or `--render-only` with that same output
directory to replay a capture. `recording.npz` stores all 27 joint positions,
skin points, per-step tangential increments, normal forces, traction limit,
traction, lead centerlines, ribbon, lock datum, seat position and tension.

## Contact and load transfer

The shared [PandaHand](../../../src/litchisim/engine/robot/panda_hand.py)
assembly places the Wuji mounting frame on the flange through the fixed
adapter. MuJoCo computes joint-limited kinematics and checks self-contact
at setup. The wrist follows an open-loop path. The two active fingers use
calibrated joint postures. At each step the support vertex of each official
sensor mesh supplies a contact point. Comparing the same local vertex across
successive poses gives the tangential displacement of the skin. The renderer
and solver share the same forward kinematics.

The exposed strip is a cantilever clamped at the lock exit. Its quasi-static
bending response includes gravity and the two compliant normal forces at
their respective contact stations. The upper surface uses a pitch-averaged
tooth height. Only a pair of contacts on the finite ribbon can load the
shear spring. The grip can deliver at most twice the weaker pad's friction
capacity. The strap slips if the loop tension plus pawl drag exceeds that
limit. Opening either finger unloads the grip. The pawl retains the last
complete tooth. The per-step solve runs on CUDA with the sampled hand path
resident on the device.

Each lead is a simply supported Timoshenko beam. The shared
[beam model](../../../src/litchisim/engine/backend/custom/beam.py) computes
gravity sag and the center load compliance C. The regular pentagonal
cross-section allows one CUDA
[point-load response](../../../src/litchisim/engine/backend/custom/beam_batch.py)
per bundle. For tension T and k = 2 sin(π/5), each corner loads its lead
radially by kT. The circumference decreases by 5 k² C T. A loaded strip of
rest length L extends by L T / EA. After slack take-up the sum equals
the shortening at the lock. The tail motion in world coordinates also
includes displacement of the lock itself. Travel is measured from a datum
9 mm before the aperture center. The free tail starts at the exit lip,
13 mm from the datum.

A complete capture requires the checks in `audit.json` to pass. These
include the rendered ribbon surface against both skin points, grip before
advance, the friction bound, slot alignment, bundle winding, anchor drift,
support balance, length, sampled clearances, release and retained tension.
For a negative control set `cinch.pad_friction=0` or keep the last column of
`cinch.motion` at zero. The same wrist path then leaves the tie loose and
the normal task-success check fails.

This model assumes a planar loop, equal radial loads and small beam
deflections. Finger contact uses two support points and linear compliance.
The exposed strip uses a transverse cantilever approximation with an
arc-length correction during reconstruction. The model omits inertial
response, free wrapping, twisting, individual pawl impacts, reaction torques
at the arm and collisions of other links against the fixture. Material
and contact constants are illustrative. Sampled checks cannot establish
continuous collision freedom or hardware grasp robustness.

## Solver scope

The supported beam supplies the bending response. The
[ratchet and slip update](cinch.py) is a candidate tied to the current fixture
cross-section. A separate model would take load and friction histories and predict
feed and backslip through a pull and release cycle.

## Earlier two-arm comparison

For the earlier driver model use the following commands.

```bash
uv run --locked litchisim demo assets rod-zip-tie --fetch
uv run --locked litchisim run rod-zip-tie --headless --set mode=physics --duration 27
```

That model starts with a shallow arc under the rods. Two prescribed endpoint
drivers lift and route the tail, and the Panda meshes show the driver poses
with colored connectors. The strap sees the rods as obstacles and does not
load them. [The earlier timeline](TIMELINE.md) describes these phases.
The `storyboard` mode and offline tools below belong to that route.

## Quick Cache And Centerline Preview

```bash
uv run python -m demos.industrial.rod_zip_tie.tools.export_cache \
  --config configs/rod_zip_tie.yaml \
  --set mode=storyboard \
  --out outputs/rod_zip_tie/tabletop_arc/cache.npz \
  --duration 23 \
  --fps 60

uv run python -m demos.industrial.rod_zip_tie.tools.render_centerline_preview \
  --cache outputs/rod_zip_tie/tabletop_arc/cache.npz \
  --out outputs/rod_zip_tie/tabletop_arc/centerline_iso_60fps.mp4 \
  --view iso \
  --width 1280 \
  --height 720 \
  --trail 30 \
  --fps 60
```

See [TIMELINE.md](TIMELINE.md) for the phase-by-phase task description.

## Offline Tool Ownership

Legacy asset preparation, presentation-cache export, audit, and Blender rendering
live under `demos/industrial/rod_zip_tie/tools/`. The three `audit_*.py` modules validate
centerline continuity, threading, and visual clearance against an exported
cache. `prepare_asset.py` regenerates the tracked zip-tie render and collision
assets from their source FBX. The OVRTX route lives beside the demo in
`render_ovrtx.py`, `ovrtx_stage.py` and `audit.py`. It records the solver directly.

The visual exporter reuses the existing
[`zip_tie_render.glb`](../../../data/runtime/zip_tie/zip_tie_render.glb), prepared from
[`Mama_zipTie_311.fbx`](../../../data/runtime/zip_tie/source/Mama_zipTie_311.fbx), and the
existing Panda URDF/meshes. The Panda asset's
[license](../../../data/runtime/robots/franka_panda/LICENSE.txt) remains beside its source.
Generated USD mesh copies stay in the output directory.
