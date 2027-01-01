# Dropper

The gallery uses two droppers and one receiver. Run
`litchisim run pipette-transfer --headless` for the paired transfer in
[the default configuration](../../../configs/pipette_transfer_pair.yaml).

## Single dropper

An FR3 with a Sharpa hand squeezes a rubber-bulb glass dropper, lowers its open
tip into a source Erlenmeyer flask, releases the bulb to aspirate, lifts and
moves to a second flask, then progressively squeezes out individual drops.
Both flasks have open necks, inner walls and closed glass bottoms. The workcell
includes a laboratory bench, flask pads, graduations and a reagent rack.

```bash
uv run --locked litchisim run pipette-transfer --config configs/pipette_transfer.yaml --headless
uv run --locked --group ovrtx --python 3.12 python \
  -m demos.laboratory.pipette_transfer.render_ovrtx \
  --out outputs/pipette_transfer/run_001/artifacts/ovrtx
```

## Liquid model and single-dropper controls

The [CUDA capillary solver](../../../src/litchisim/engine/backend/custom/capillary_batch.py)
uses the isothermal gas law and chamber parameters from `PneumaticChamber`.
[GPU coupling](gpu.py) keeps the float64 reservoirs, column, drop events and
independent Newton particle slots on the selected CUDA device. Use
`--set sim.device=cuda:0 --set sim.num_envs=4096` for parallel execution.
The single-dropper preset samples its scripted tool reference at setup.
Both presets record world zero.

This is a reduced-order liquid-transfer demonstration. Bulb compression changes
its volume; tip resistance, liquid-column hydrostatic head and capillary
retention determine flow using an implicit scalar solve. A growing pendant
drop detaches when its weight reaches the surface-tension retention force.
Native Newton `SolverSemiImplicit` advances detached point-mass drops under
gravity. Crossing a reservoir's hydrostatic free surface absorbs their exact
volume. Source, tube, pendant, flying drops, receiver and spills share one
liquid balance; liquid is never created to satisfy a visual trajectory.

Reservoirs are hydrostatic volumes, not SPH or MPM. Drop coalescence, dynamic
menisci, splashes and wall impacts are not resolved. The maintained trajectory
keeps the dropper centered in each open neck. Liquid column and reservoir
meshes follow the same volume/profile data as the hydraulic model.

The single-dropper preset uses scripted IK and a kinematic attachment.
Thumb/index closure and the reduced bulb deformation are prescribed controls,
not a validated frictional grasp or a solved hand/elastomer interaction.
The glass and liquid use transparent/glossy USD preview materials; they are
visual approximations, not calibrated optical or fluid measurements.

## Solver scope

The
[capillary update](../../../src/litchisim/engine/backend/custom/capillary_batch.py)
solves the coupled chamber pressure and liquid volume for a given compression,
immersion and supply. Vary tube geometry and check volume balance at zero and
nonzero pressure head. The pendant volume threshold belongs to this transfer
process. The tube resistance is a shared input.

## Capture and rendering boundary

The dedicated exporter records changing bulb, liquid and drop geometry to
time-sampled USD. Native OVRTX renders an overview and a closeup without
advancing physics. `capture.json` preserves the model boundary, transfer events,
pressure, liquid quantities, mass balance and IK errors. Use `--capture-only`
to export without rendering, `--view closeup` for one view, `--device cuda:7`
to choose a GPU, or `--python /path/to/ovrtx/python` for an isolated renderer.
Nonempty output directories are rejected. Execution evidence belongs under
the selected output directory.

The laboratory counter, drawers, tip box and background reagent racks are visual surroundings. Both overview and close-up cameras sample the same drop and reservoir states.

## Two independent free droppers

    python -m demos.laboratory.pipette_transfer.run --config configs/pipette_transfer_pair.yaml --headless
    python -m demos.laboratory.pipette_transfer.render_ovrtx --config configs/pipette_transfer_pair.yaml --view overview --fps 25 --out outputs/droppers

The default paired preset uses a torque-limited Panda and a Wuji2 hand.
The gripper picks up, squeezes and returns each free tool in turn. Every
environment has its own contact solve, two sources, two chambers, two pools
of 36 Newton drops and a shared receiver. The two chambers sample the
same pre-step receiver level. The change in receiver volume is the sum
of their captured drops. All liquid quantities are in cubic metres.

Every 1 ms the measured inward travel of the two spring-loaded cheeks
determines gas volume. Each cheek receives a force of
`(p - p_atm) dV/dx`, with `dV/dx = -V_bulb * max_compression / 0.0105 m`
within the active stroke. The suspended liquid and pendant add a downward
force and a moment about the tool centre of mass. Every 4 ms the hydraulic
solve advances gas content, pressure, the liquid column and detached drops.
This staggered model holds liquid mass constant between flow solves. It
omits added inertia, sloshing and jet recoil. The flask walls bound the
clearance checks. The robot does not collide with a solved glass shell.
Each tool uses its assigned source. Cross-filling is outside the model.

### Batched control

The reference controller requests wrist poses and finger closure. It
compensates for the asymmetric pinch during pickup, then regulates grip
using the measured travel of the bulb cheeks. During insertion it uses
the measured tube axis and height to align the tube with the centre of
the flask neck. At the rack it allows time for the collar to settle
before releasing the fingers. Each tool stays free throughout, so the
hand can miss, slip or return the tool off centre.

Use `--set sim.num_envs=64` to run independent benches under the reference
controller. For online control, pass CUDA Warp arrays on the simulation
device to `setup.runtime_backend` from `scene.build(cfg)`.

```python
pair = setup.runtime_backend
pair.step(inputs={"action": goals, "action_mask": enabled})
buffers = pair.observations()
pair.reset(done)
```

- `goals` is a contiguous float32 array of shape `(N, 7)`. Each row gives
  the target hand anchor in world metres, a rotation vector in radians
  relative to the calibrated hand pose and closure clamped to [0, 1].
  The target drives the arm servo and fingers through contact.
- `enabled` is an optional contiguous bool array of shape `(N,)`. False
  selects the reference controller on that bench. Without a mask all
  rows are active. Targets persist across steps. `pair.set_action(None)`
  restores the reference at the current per-world clock.
- `buffers` contains live GPU arrays. Clone a value to keep a snapshot.
  `reactions` reports gauge pressure (Pa), inward cheek force (N) and
  liquid weight (N) at the last rigid solve. `chamber` and `transfer`
  contain the two post-flow states. `receiver` counts the initial
  receiver volume once.
- `done` has the same format as `enabled`. True resets the selected
  hardware, control, clocks, liquid and both particle buffers.
  `pair.reset()` resets the full batch. Rendering reads world zero.
  Final verification requires both transfers in every world, including
  opposing contact, neck clearance, return to the rack, volume balance
  and spill limits.

Run the CUDA control, isolation and reset checks with
`python benchmarks/check_pipette_pair.py --case check`. Use
`--case bench --num-envs N` for short approach windows or
`--case episode --num-envs N` for the complete paired task.

### Paired transfer policy

`LitchiSim-PipetteTransferPair-v0` uses both free droppers on every bench.
At 25 Hz, seven normalized inputs add up to 12 mm of XYZ offset, a
rotation vector with components up to 0.09 rad and a signed closure
adjustment to the active hand target. Joint dynamics, reaction and
chamber physics remain live. Observations include the two tip states,
joint positions and velocities, contact loads, pressure, volume, drop
count, opposed contact time, clearance and distance to the rack.
Reward measures changes in aspirated and received volumes, spills, grip
and return to the rack, with an action penalty and final grade.
Both tools must pass the original volume, drop, balance, clearance,
grip and parking checks. A mask resets only the requested benches.
Run `python -m benchmarks.check_policy_batch PipetteTransferPair --num-envs 4 --steps 0 --perturb`
to keep the hand open in alternating worlds.

### Paired film

The paired overview uses the recorded state at 25 fps. Its render-only USD
layer adds bench fittings, local surface maps, lighting and fixed shots of the
grips, aspiration and delivery. The first delivery isolates the neck. The
second includes the liquid level. The free surface stays planar. The camera
does not synthesize a meniscus or interpolate drops.

```bash
litchisim demo render pipette-transfer --view overview --width 1920 --height 1080 --samples 48 --out runs/paired
```

Pass `--capture-only` to stop after the verified capture. Use a fresh output
directory with `--replay runs/paired` to reuse its USD, configuration and report.
For example, this renders a short interval and retains lossless source frames.

```bash
litchisim demo render pipette-transfer --replay runs/paired --view overview --width 1920 --height 1080 --samples 48 --frames 206 269 --png --out runs/delivery
```

Frame ranges are inclusive and repeatable. Use `--recorded-camera` for the
original paired overview cuts. The fixed `--view closeup` camera and the
single-dropper render path remain available.
