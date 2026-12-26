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

## Physics boundary

The [CUDA capillary solver](../../../src/litchisim/engine/backend/custom/capillary_batch.py)
uses the isothermal gas law and chamber parameters from `PneumaticChamber`.
[GPU coupling](gpu.py) keeps the float64 reservoirs, column, drop events and
independent Newton particle slots on the selected CUDA device. Use
`--set sim.device=cuda:0 --set sim.num_envs=4096` for parallel execution.
The scripted tool reference is sampled at setup. Recording uses world zero.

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

The robot uses fixed scripted IK and a kinematic instrument attachment.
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

The default paired preset uses a torque-limited
Panda and a Wuji2 hand. The hand picks up, squeezes and returns each
dropper in turn. The two sources feed one common receiver. The hand and
free tools use 1 ms contact steps. The spring-loaded bulb cheeks supply
displacement to two independent hydraulic states every 4 ms. The coupling
is one-way. Fluid pressure does not load the fingers. Neither tool is
attached to a fingertip. Reported checks include opposing contact time,
tube clearance, transfer, leakage, liquid balance and rest position.
