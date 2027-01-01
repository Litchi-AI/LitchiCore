# Flip three pancakes

A cook slides a turner under a pancake with a set edge, lifts it, rolls the wrist and lets the opposite face land. This episode repeats the action on three separate pancakes without cutting away. The first side is browned and the exposed top is still pale when the hand starts. The original `flip-a-pancake` registry name is retained. [Epicurious cooking demonstration and transcript](https://www.epicurious.com/video/watch/epicurious-101-the-best-way-to-make-perfect-pancakes) · [King Arthur Baking griddle demonstration](https://www.kingarthurbaking.com/blog/2023/02/20/electric-griddle)

```sh
litchisim run flip-a-pancake --headless
litchisim run flip-a-pancake --headless --set pancake.young_pa=9500
litchisim run flip-a-pancake --headless --set turner.insertion_m=0.035
litchisim demo render flip-a-pancake --out outputs/pancake-review --python .venv-ovrtx/bin/python --samples 24 --width 1280 --height 720
```

The default OVRTX render composes a breakfast counter, procedural surface
finishes, window light and a tracking lens over the native recording. For a
full-resolution render, run
`litchisim demo render flip-a-pancake --out outputs/pancake-film --width 1920 --height 1080 --samples 32`.
The output bundle contains the original `episode.usdc` and a separate
`breakfast.usdc` layer with its generated maps. A custom camera keeps its
configured framing. An explicit `render.ovrtx.environment` replaces this layer.

All three pancakes and the ordinary nylon turner have their own free joints. The spatula blade, tapered leading edge, shank and rubber grip belong to one rigid utensil. A single full-scale Wuji Hand 2 holds the handle throughout. Its finger motors and bounded wrist drive are the only actuators. The controller measures where the first pancake sits on the blade, adjusts the scoop if it starts slipping towards the lip, then rolls and withdraws the blade. Between pancakes it measures the current wrist-to-tool pose, clears the previous cake and approaches the next edge from above.

## Deformation and contact

Each 46 g pancake has a free middle and eight compliant radial sectors. The
Newton contact solve includes the griddle, hand, turner, both center faces
and individual sector pads. The sectors bend relative to the middle as
the blade passes underneath, lose support during release and recover as
they land. A 3 mm rolling-friction length dissipates energy at the cooked
face. The utensil has no attachment or prescribed pose.

At setup, [bending.py](bending.py) uses the shared
[Timoshenko beam model](../../../src/litchisim/engine/backend/custom/beam.py)
to compute a strip's effective angular stiffness. A unit center load on a
symmetric simply supported beam gives compliance C. Each half models a
cantilever of length L taking half the load, so the reduced spring has
stiffness L²/(2C). The hinge angles then evolve in the same Newton step
as the rest of the scene. Increase `pancake.young_pa` for a stiffer edge.
The modulus, damping and contact dimensions are illustrative estimates.

A fixed-topology skin interpolates the solved rotations around each cake.
The two sides use separate deterministic crumb textures. The model keeps
the center planar, permits radial bending and omits compression, tangential
elastic coupling, cooking and batter flow. The Cartesian covers visualize
the endpoint's three slide coordinates and rotary wrist. Its motors have
finite forces and reflected armatures. The covers have no separate collision
geometry or inertia.

The task reuses the articulated hand, Newton contact stages, jerk-limited wrist trajectories, timber worktop texture, and the sink and faucet from the tomato-picking kitchen. Use `litchisim demo assets flip-a-pancake --fetch` for the shared hand assets. [Ruckig trajectory generator](https://github.com/pantor/ruckig)

Each `pancake_N_` set of measurements records the peak sector angle, transverse edge displacement relative to the center plane, lift under opposed finger contact, landing time, face normal, loaded face and post-release rest. Final acceptance requires three independent stable landings and an unloaded blade. The grip report distinguishes a change in opposing finger contacts while the utensil rests on the griddle from loss of contact while carrying it. The short-reach control leaves the first sides down.

## Solver scope

At setup, [`angular_stiffness`](bending.py) uses
[`SupportedBeam.point_load_response`](../../../src/litchisim/engine/backend/custom/beam.py)
to convert the static compliance of a radial strip to a hinge stiffness. This is
reuse of the static beam response. Newton's SolverMuJoCo advances the hinges during the flip.
