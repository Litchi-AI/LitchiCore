# Refill a small soap bottle

Grasp a small glass bottle, lift its mouth under a dispenser, pump twice with the other hand, set the bottle down and withdraw both hands. In the source clip the lower hand holds the receiving bottle by its body while the upper hand depresses and releases the ordinary dispenser. Watch the first eight seconds. [Original refill video](https://www.pexels.com/video/pumping-liquid-soap-on-a-smaller-glass-bottle-7250828/)

```sh
litchisim run refill-a-soap-bottle --headless
litchisim run refill-a-soap-bottle --headless --set pump.receiver_offset_m=0.045
litchisim demo render refill-a-soap-bottle --out outputs/refill
```

Both bottles are free. The left Wuji2 hand supports the receiver through opposing finger contacts and adjusts its wrist to the measured bottle mouth. A second Wuji2 hand presses the ordinary pump. A native slide, spring and bounded stroke model the dispenser mechanism. The receiver must remain lifted and held while the piston advances, then stand on the counter after the fingers leave it.

The primed chamber has ideal inlet and outlet check valves. Advancing the piston expels its measured swept volume. Its return refills the chamber from a finite reservoir. The nozzle applies the shared Poiseuille resistance back to the piston. The same `tube_resistance` relation is used by the pipette’s capillary solver. The dispenser uses a liquid piston rather than the pipette's trapped-gas bulb.

Each increment of piston displacement feeds a material cross-section at the nozzle. Its discharge velocity follows the measured flow and moving spout. Gravity stretches each section in flight. Crossing the moving mouth admits liquid to the bottle, where it joins the pool and its weight loads the receiver. Liquid that misses reaches the counter. The visible tube follows the solved centerline and the area inferred from volume per unit length. Separate pump strokes produce separate streams. This slender-jet approximation omits foaming, thin wall films and splashes. The donor and receiver use distinct packaging, with an amber pump and a clear travel bottle.

The positive controls repeat the full sequence with a 2 mm aim offset and a smaller integration step. Holding the bottle 45 mm off target still allows two complete strokes but spills the contents. The refill counter uses the shared wood and tiled-wall textures. Translucent bottle meshes use the ordinary OVRTX material path.

## Solver scope

The pump uses shared tube resistance and jet advection. Its [metering model](gpu.py)
is a candidate for finite-chamber dosing. Isolate the swept volume, available liquid
and chamber capacity from nozzle motion, then check partial strokes and refill with
an empty reservoir.

## CUDA execution

`PumpBatch` uses `backend.cuda_hand.HandSequence` for both controllers
and `custom.slender_jet` for the section trajectories, mouth crossings
and captured volume. The hydraulic resistance comes from
`custom.hydraulics` at setup. Volumes use double precision. Positions,
contact and motion use single precision. The per-world ring reserves
0.4 seconds of flight at the native timestep. Reusing an occupied slot
sets a persistent failure flag. Changing the nozzle height or timestep
requires checking the flight-time budget.

Set `sim.num_envs` for independent CUDA worlds. Run
`python -m benchmarks.check_hand_fixtures soap` for the isolation check.

## Receiver contact

The cylinder at the base of the receiver uses analytic contact with the
flat counter top. Contact masks leave the finite counter box active for
the hands, the donor and the side panels. The support sensor reads the
cylinder and plane pair. Each world checks that the base stays inside
the finite footprint throughout the episode. Moving the bottle beyond
the edge requires a different support model.

Run the [hand fixture checks](../../../benchmarks/README.md) with
`soap` to exercise dispensing, settling, reset and a missed stroke.
