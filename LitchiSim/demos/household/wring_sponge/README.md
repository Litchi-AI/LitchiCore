# Soak and wring a sponge

A Franka FR3 with a Sharpa Wave hand picks up a dry sponge, lowers it into a basin, compresses it under water and loosens the grip to let the pores refill. The hand raises the wet sponge, wrings it twice over the same basin and sets it back on the counter. The second arm is parked. The success test checks the lift, continuous opposing contact, immersion, uptake from the basin, two separate returns of liquid, recovery, release and water balance.

## Reference and reconstruction

[Tima Miroshnichenko's close-up of a car-wash sponge](https://www.pexels.com/video/person-squeezing-excess-water-on-sponge-6873327/) shows an existing one-handed grip across the middle. The first squeeze produces a stream with smaller drops at about 1.7–3.5 s. The hand continues compressing the waist while the flow tapers at 5–8 s. The long axis tilts back and the material expands around 9–11 s. The second squeeze around 13–17 s discharges less liquid.

The source is an uncalibrated portrait close-up without a visible work plane. The waist, flared ends and runoff guide the action. The robot uses a smaller rectangular wash sponge, an original countertop layout and different timing. Dry pickup, immersion, the receiving basin and set-down extend beyond the filmed action. The wider camera shows transfer of support. A closer view follows the waterline during immersion. The reverse angle shows the thumb, moving drainage sites and impact points. The views cut between samples of one continuous recording. All textures are procedural. The reference contributes no images, audio or measured material constants.

The worktop is at z = 0. The initial sponge centre is at (0, 125, 29) mm and the basin is centred at (0, −108) mm with a 241 mm opening. The long edge runs along y. The model assumes a 70 × 156 × 58 mm foam block, 33 g dry mass, zero initial water, a dry skeleton modulus of 4.85 kPa and dry sliding friction of 1.05. Dimensions, stiffness, drainage time, surface tension and friction are estimates. The basin starts with 47 mm of water above its bed.

## Moisture and grip

The model treats the block as flexible open-cell polyurethane. [Beavers, Wittenberg and Sparrow](https://doi.org/10.1115/1.3240810) report a lower relaxed compression force for saturated and submerged polyurethane than for the same imposed compression in air. In their Figure 3 comparison the ratio was about two thirds. The simulated skeleton uses that ratio as an estimate of its fully wet stiffness. The experiment measured relaxed force on a specific foam, while this task also includes transient pore pressure and large-strain densification. Its absolute moduli and relaxation time require calibration for a particular sponge.

[Dry and wet tests of soft gripper pads](https://link.springer.com/article/10.1007/s00170-025-16625-1) report opposite changes in static friction for two flat silicone pads of different hardness. [PDMS sliding tests with pure water](https://pmc.ncbi.nlm.nih.gov/articles/PMC9103941/) illustrate reduced sliding friction against a steel ball. Neither experiment characterizes the actual Sharpa pad against this foam. The nominal 0.80 fully wet coefficient represents the hypothesis of reduced sliding resistance with clean water. Changing `--wet-friction` tests this assumption independently of `--wet-ratio`.

## Run

From the `LitchiSim/` directory, use Python with the project and src directories on the import path. The offline path requires CUDA, Newton 1.9 with the sim extra, NumPy, SciPy, Warp 1.20.1 and PyYAML. Presentation also uses OpenUSD, Pillow, trimesh with Collada support, imageio-ffmpeg and a separate OVRTX Python interpreter. Choose new output directories for each command.

```sh
python -m litchisim.cli.main demo assets wring-sponge --verify
python -m litchisim.cli.main run wring-sponge --headless --record <run>
python -m litchisim.cli.main run wring-sponge --out <movie> --renderer-python <ovrtx-python>
python -m litchisim.cli.main run wring-sponge --headless --record <fine> --hz 4000
python -m litchisim.cli.main run wring-sponge --headless --record <empty> --depth 0
python -m litchisim.cli.main run wring-sponge --headless --record <fixed> --wet-ratio 1 --wet-friction 1.05 --carry-bias 0
python -m litchisim.cli.main run wring-sponge --headless --record <slip> --wet-friction 0.65 --carry-bias 0
python -m litchisim.cli.main run wring-sponge --headless --record <grip> --wet-friction 0.65
python -m litchisim.cli.main run wring-sponge --headless --record <gentle> --crush 0.71
python -m litchisim.cli.main run wring-sponge --headless --record <carry> --mode carry
python -m litchisim.cli.main run wring-sponge --headless --record <miss> --mode miss
python -m litchisim.cli.main run wring-sponge --headless --record <idle> --mode idle
```

The default closure parameter is 1.33 grip increments relative to the hand's grasp calibration. The second stroke adds 0.32 increments to reach the less saturated material. The default transport command adds 0.20 grip increments during the final portion of the dip, the lift and the pauses between strokes. The two squeeze maxima stay unchanged. The empty basin control repeats all hand commands without a water source. The carry control caps the closure at the initial holding command throughout the dip and both pulses. It can drip and spill during transport. The open-hand and idle controls should leave the sponge on the table. Inspect the outcome in `simulation.json`. A completed control run can correctly have `success` set to false.

The archive `record.npz` contains 25 Hz poses, flex vertices, nodal water volumes in `load`, airborne sections and visible water heights. At 500 Hz, `trace` stores time, volume ratio, internal and surface liquid, pressure, thumb and opposing contact loads, table support and the basin pose. The final sample holds the previous contact reading. At 25 Hz, `material` holds skeleton modulus in Pa and local sliding coefficient on each tetrahedron. At 500 Hz, `grip` stores the normal-force-weighted sliding coefficient and tangential contact speed, then summed shear magnitude. `lift_contact_travel_mm` integrates the weighted speed during lift. This measures relative motion at the contacts, including local deformation. Object placement error is measured separately.

The `ledger` columns are in-flight volume, captured volume, spilled volume, net free water change in the bath, cumulative uptake, displaced volume and immersed fraction. All volumes use cubic metres. The report separates initial drips from the two wringing windows. Water conservation and complete containment are separate checks. Free water plus pore water, retained film, airborne water and spills must equal the starting pool volume. Captured water is already back in the pool. The displaced volume raises the surface without adding any liquid.

## Solver scope

The [default configuration](../../../configs/wring_sponge.yaml) runs through `run.py` to `simulate.py` and `liquid.py`. This single-world Newton Warp simulation reuses the insole task's FR3 and Sharpa assembly, the bead sweeping task's bounded torque drive and native MuJoCo flex elasticity and contact. The controller commands joints. The sponge has 96 unconstrained material points and 252 tetrahedra. The basin has a free joint. Neither has a prescribed path, a grasp constraint or a pinned vertex.

`foam.py` adds a local densification stress below 52% of the uncompressed element volume and a steeper response below 27%. Excess water in the connected pore space raises the pressure, loads all tetrahedra through signed volume gradients and drains with a 266 ms time constant. Gravity and inertia follow each node's dry mass, its local pore load and a share of its column's surface film.

`runoff.py` distributes expelled water to a 4 × 8 grid according to the squared local volumetric compression. The model integrates liquid momentum along neighbouring patches of the moving underside. Gravity and local depth drive flow, and a linear drag limits speed. Water can collect in a low spot, dribble off a wet edge, or drain continuously when the supply sustains flow. Drop retention uses a rim tension estimate. Each emitted section inherits the local motion and part of the incoming film momentum. Reopened pores can reabsorb surface liquid with a 470 ms time constant. The direction of gravity determines which edge is lowest. The graph covers the underside over this wrist excursion and would need extension to handle full inversion or film transfer to a countertop.

`liquid.py` samples the actual deformed lattice against the free surface in the moving basin frame. Only the submerged fraction of a node requests water. The request depends on the unfilled volume at the current compression and an estimated 8.5 per second uptake rate. A conservative footprint removes the requested volume from the shallow water grid, limited by local availability. Adjacent nodes exchange water by pairwise diffusion in material coordinates. The task estimates this effective diffusivity at 0.0016 m²/s. The model retains a single connected pressure field.

`response.py` updates the native flex stiffness blocks at 500 Hz. For a tetrahedron with mean pore saturation s, the dry block is multiplied by 1 + (wet_ratio − 1) s. This keeps the original Poisson ratio. The separate densification stress and pore resistance continue to act. The sliding coefficient interpolates between the two endpoints using local surface wetness. Each node takes the greater of its saturation and submerged fraction. Retained underside water increases the coverage with an estimated 0.10 mm film depth scale. The model shares this friction law across sponge contacts with the fingers, enamel and counter. It does not distinguish breakaway friction from sliding friction. A Warp callback updates each contact before Newton assembles the constraints. The controller has no access to the sponge pose, moisture field or friction values.

The skeleton, water retained under the surface, residual trapped air and submerged finger links displace water. The pool uses a moving effective bed to represent this displacement. Inscribed ellipsoids approximate the finger collision meshes for buoyancy. Mesh contact with the sponge remains native. The sponge receives buoyancy, drag and the momentum cost of acquiring liquid. The basin carries the hydrostatic load of the free and displaced water.

The [ingredient rinse](../../food/ingredient_rinsing/water.py) also uses the shared [slender jet](../../../src/litchisim/engine/backend/custom/slender_jet.py) and [shallow water](../../../src/litchisim/engine/backend/custom/shallow_water.py) implementations. Here the recorded exits drive free flight under gravity. Segments are tested against the actual basin rim and mean fill height. Each arrival contributes volume and outward momentum near its landing point on an 81 × 81 depth grid. The shared surface-film uptake model requires a pressurized pad on a wet substrate. Here an immersed sponge can draw from the bath without touching the bottom.

Liquid exchange, pool evolution and free flight run at 500 Hz alongside the contact solve. The model omits horizontal slosh loads on the basin, jet recoil, impact forces on the rigid basin, overturning, secondary splashes and pools forming on the counter. Clear water uses a common refractive finish for the bath, falling stream and small hanging drops. The renderer reconstructs the meniscus at the rim and the sponge waterline. It adds no suds.

The sponge texture stays in material coordinates. Local water volume divided by the uncompressed nodal capacity selects a darker, glossier finish on each triangle. Dry and wet regions share the same pore texture and normals. Actual drainage leaves some water in the sponge, so releasing the grip does not restore the dry appearance. These optical parameters are estimates. All additions remain local to this task. No shared solver is added or modified.
