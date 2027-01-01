# Press a pot of coffee

The left hand grips the raised knob of a French press, pushes the filter through steeped coffee, then releases the knob. The right hand enters the side loop, wraps its fingers around the handle, lifts the carafe, pours into a nearby cup, sets it down and releases it. The glass pot rests on the counter. In the reference, one hand holds the knob and lowers it toward the wooden lid from 0.1 to 4.4 seconds. The demo starts after steeping. [Close-up video of coffee press](https://www.pexels.com/video/close-up-video-of-coffee-press-4786577/)

Each seven-axis Panda carries a Wuji2 hand. A CUDA wrist controller converts position and orientation errors to bounded joint torques. The carafe has a free joint. The only grip forces come from finger contacts. Contact transmits the load to the knob, shaft and screen. The plunger slides in the lid of a free-standing carafe with finite guide friction. Once the screen enters the brew, the existing `hydraulics.tube_resistance` law gives the pressure drop across parallel water-filled pores. Multiplying this drop by screen area gives a force that opposes motion relative to the pot. The equivalent damping is integrated on the native slide. A compressible bed supports the screen at the bottom. The counter and lid reuse the kitchen wood grain. The cup beside the press reuses the open cup profile from the pouring demo.

The screen, shaft, spring and retaining plate share the plunger pose. A clear carafe and amber brew use the existing OmniGlass dielectric. Etched volume marks stay on the glass as the screen crosses them. A second, fixed side camera named `filter_detail` records the same trajectory. Coarse visual tracers remain below the lowest solved screen position. Their mass and optical tint do not enter the hydraulic load.

The reported filtered volume is the net volume displaced through the submerged screen. The model treats the coffee as uniform and represents the hydraulic load without resolving individual jets, grounds or brewing chemistry. Acceptance measures an opposed grasp, filtering under hand contact, dissipated work, loaded contact with the grounds before release, and a stable screen after release. A shortened `press.stroke_m` of 0.038 m leaves the screen above the bed. `press.viscosity_Pa_s` controls the pore resistance.

```bash
litchisim demo assets press-a-pot-of-coffee --fetch
litchisim run press-a-pot-of-coffee --headless
litchisim demo render press-a-pot-of-coffee --out /path/to/output/press-a-pot-of-coffee
```

Add `--record PATH/record.npz` to the render command to film a saved runner recording without stepping the solver.

## Serving and controls

The wrist controller uses measured pitcher tilt to compensate for slip.
The single curved handle is part of the free carafe. The receiver and saucer
remain on the counter. The coffee surface is horizontal in the world
frame and clipped by the base and lid. Each step solves the volume of
this clipped cylinder by quadrature, then uses the head at the spout to
calculate outflow. The outgoing velocity includes the full translation
and rotation of the spout. Each packet is counted on arrival at the
cup plane. The mass and gravitational moment decrease as liquid leaves.
The model holds the inertia tensor at its filled reference and omits
transient sloshing, splashing, jet recoil and thermal processes.

The success check also requires loaded finger contacts on opposite sides of the handle
while airborne, discharge into the cup, low spillage, and release near
the initial countertop location. Setting `press.grip=0` removes the closure command. The fingers still
enter the loop and can hook the handle, so this control can lift the pot
and fails to return it reliably. For a no-contact control, offset the
lateral approach so the fingers miss the opening. With `press.pour_rad=0` the arm lifts the carafe but
keeps it upright. The press stroke uses `press.stroke_time_s` (default
2.4 seconds). The pour is armed by measured bed contact, so a more
viscous drink can require a longer episode.

## Solver scope

The screen uses the shared tube resistance. [Discharge](drain.py) remains a
candidate tied to this press and its receiver. Isolate the vessel profile, aperture
and tilt history to check the balance of remaining, airborne, received and missed
liquid.

## CUDA execution

`PressBatch` composes the calibrated hand with `backend.cuda_hand.HandSequence`.
The pore resistance from `custom.hydraulics.tube_resistance` is fixed at
setup. Each world updates the slide damping, pressure, filtration work
and release criteria using solved screen motion. The bed contact uses a
central sphere and plane-equivalent box face. This preserves the axial
gap for a guided, coaxial screen but cannot represent an inclined bed
or a screen that tilts relative to the pot.

The walnut loop and band fastenings follow the proportions of a
[Chambord press with a walnut handle](https://www.manufactum.com/french-press-chambord-a213913/).
The simulated press is an original procedural model. Its cylinder, lid,
clearances and fluid capacity are specific to this scene. A feedback
policy maps the target pose and measured orientation error into motor
efforts. It does not require a learned policy checkpoint.

Set `sim.num_envs` for independent CUDA worlds. Run
`python -m benchmarks.check_hand_fixtures press` for the isolation check.
