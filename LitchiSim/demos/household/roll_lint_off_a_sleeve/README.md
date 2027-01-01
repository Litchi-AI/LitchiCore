# Roll lint off a sleeve

A seated person holds a roller in the left hand and cleans the sleeve on the opposite forearm. The demo starts with the handle in the operator's hand. The barrel lowers to the knit, rolls toward the elbow, returns toward the cuff, then lifts away. The reference shows repeated strokes with a white adhesive roller on a dark sleeve at 2.6–10.5 seconds. The distribution of loose fibers is a controlled input. [A woman removing lint on her clothes](https://www.pexels.com/video/a-woman-removing-lint-on-her-clothes-6865221/)

The right forearm carries the tapered sleeve, cuff and upper arm. The sleeve represents cloth backed by the arm with compliant surface contact. The free roller has a handle and a barrel on a passive bearing. Opposed contacts on the handle carry the roller. Both hands use the shared Wuji2 actuators and actual contact geometry. The chair arm and floor reuse the kitchen wood grain.

The sleeve has circumferential knit stitches and a ribbed cuff. Each tuft contains tapered, curved strands in the local tangent plane of the cloth. At pickup its alignment and position follow the barrel surface. A fine paper edge turns with the roll.

Each visible tuft starts in sleeve coordinates. A loaded barrel contact can capture a nearby tuft as the barrel turns. Separation peels its weak textile bond. A detached tuft stays at its captured point on the rotating adhesive. The model assumes fresh adhesive and negligible fiber mass. It omits yarn-scale fabric deformation. The measurements check pickup on the swept crown, fibers on the unswept side, travel and rotation under load, and retention of the handle after lifting. `roller.lint_shift_m` offsets the crown tufts along the arm. Raising `roller.clearance_m` can make the pass miss the sleeve.

```bash
litchisim demo assets roll-lint-off-a-sleeve --fetch
litchisim run roll-lint-off-a-sleeve --headless
litchisim demo render roll-lint-off-a-sleeve --out /path/to/output/roll-lint-off-a-sleeve
```

The render command records one solve and films it in a laundry room. [`laundry.py`](laundry.py) writes the room, lights, finishes and film camera as one render-only layer over the captured poses, and [`maps.py`](maps.py) draws the knit, paper, linen, tile and plastic maps. The lint keeps its recorded colors. `--replay BUNDLE` films an existing capture without a new solve, and `--view config` keeps the camera of the configuration.

```bash
litchisim demo render roll-lint-off-a-sleeve --replay /path/to/bundle --out /path/to/film --width 1920 --height 1080
```

## Solver scope

The [GPU update](gpu.py) evaluates the shared bilinear opening law
[`_damage_value`](../../../src/litchisim/engine/backend/custom/fracture_shell.py)
to determine bond failure. Capture on the roller and placement of each released
tuft are local rules.

## CUDA execution

`LintBatch` couples `backend.cuda_hand.HandSequence` with the shared
opening law from `custom.fracture_shell`. A native geometry distance
sensor supplies the adhesive gap. The adhesive and sleeve use an
explicit 40 ms contact time constant to maintain loaded travel in the
single-precision solve. This softens peak force and changes return
rotation. Check the force, rotation and lift metrics as well as pickup
counts when changing this pair.

After the return stroke the controller measures the current hand
position relative to the barrel. It advances the lift only while
both the thumb and opposing fingers carry the handle. It adjusts
finger closure toward 2.7 N on the lighter side and gives the wrist
more room to compensate for the unsupported barrel's tilt.

Each world reports the smaller opposing load and interruptions of
the hold due to lost grip or insufficient clearance. Every step of
the continuous hold requires opposed contact, no sleeve load and a
measured gap above 37 mm. A single failed step resets the timer.

Set `sim.num_envs` for independent CUDA worlds. Run
`python -m benchmarks.check_hand_fixtures lint` for the isolation check.
