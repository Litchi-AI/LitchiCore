# Tear open a courier bag

Two Franka FR3 arms with Sharpa Wave hands open an everyday grey courier bag (快递袋, 90 µm co-extruded PE, a folded
T-shirt inside) lying on a parcel carton. The left hand presses the bag beside the tear's start. The right hand slides
its thumb under the die-cut tab, pinches it, peels the sealed strip off along the perforation and lets it fall.

[![Tear open a courier bag](../../../media/demos/tear-open-a-courier-bag.gif)](../../../media/demos/tear-open-a-courier-bag.mp4)

The film, the perforation's ties, the soft T-shirt, the press and the pinch are simulated. The robot replays a smooth
animation, with small capped corrections from measuring the real tab.

## Run

From the `LitchiSim/` directory, with an RTX GPU:

```bash
uv sync --locked --group ovrtx --python 3.12
uv run --locked litchisim demo assets courier-bag --fetch
# the film from the bundled record (data/runtime/courier_bag/record_q2.npz), about an hour on an RTX 4090
uv run --locked --group ovrtx --python 3.12 litchisim demo render courier-bag --out outputs/courier_bag/film
# the physics again, 15-20 min on an RTX 4090, then the film of that run
uv run --locked --group ovrtx --python 3.12 litchisim run courier-bag --headless
uv run --locked --group ovrtx --python 3.12 litchisim demo render courier-bag --out outputs/courier_bag/film2 \
    --record outputs/courier_bag/latest
```

`demo render` writes `courier-bag.mp4` (1920 x 1080, 30 fps, 11 s, three camera takes) and `courier-bag-loop.mp4`, the
same pictures starting at the tear. `--render-frames 60:75` renders only these pictures; `--look clay --record DIR`
shows the simulated meshes as they are. GPU contact is not bit-identical, so a new run differs in detail; the tear
finished in 3 of 3 runs, all 51 ties in order.

## Adjust the tear

The approved shot takes its physical defaults from `shot.defaults` in
[`configs/courier_bag.yaml`](../../../configs/courier_bag.yaml). A setting
in the top-level `bag`, `film`, `tie`, `shirt`, `contact` or `solver`
section overrides the preset. The runner applies `--set` to these sections
last. For example, to change the peak force of each lumped tie, run

```bash
uv run --locked litchisim run courier-bag --headless \
    --set tie.tie_peak_n=2.5 --set shot.out=outputs/courier_bag/peak-2p5
```

The default peak is 5 N and the fracture energy is 0.015 J per tie.
The failure opening is twice the energy divided by the peak force. A
peak-only change to 2.5 N keeps the energy fixed and changes the opening
from 6 to 12 mm. Add `--set tie.tie_energy_j=0.0075` to retain 6 mm.
The opening at failure must exceed the opening at peak force.

Read `physics` in a new run's `simulation.json` for the effective
parameters. Rendering an existing recording reuses the original motion.
The `storyboard` mesh provides vertex indices for the recorded hand
approach, independently of the mesh used for the live tear. Without a
`shot` block the earlier storyboard supplies the simulation defaults.
Run `python -m benchmarks.check_courier_config` to check precedence and
mesh separation without building a CUDA scene.

## The picture

The film, the T-shirt and the robot move exactly as recorded, in a home study with window light
(`data/runtime/sets/home_rooms/courier_desk.usda`, built by `build_courier_desk.py` beside it). Cameras, exposure and
grain are in `configs/courier_bag.yaml`, `render.look`. For display only, with no feedback into the physics:

- **Time.** Positions between two recorded frames (24 fps) come from a cubic through the record. Every picture is ray
  traced at two moments of the shutter.
- **Film.** The 5 mm mesh is smoothed, subdivided and given fixed creases. Where that would push it into a finger or
  through the other layer, it is moved back out (up to about 4 mm).
- **Perforation.** This band is empty in the simulation. It is drawn as two ragged fringes that part at the recorded
  break times, with whitening, threads and curl.
- **Supports.** The two simulated boxes are drawn as one carton with a turned-up front. This fills the 4 mm gap between
  them and two 3 cm corners that nothing enters.
- **Waybill and T-shirt.** The waybill is a sheet of paper on the front panel with one corner lifting; its text is made
  up. The T-shirt is drawn 6 mm inside its collider.

## Solver scope

The shared thin-sheet solver supplies membrane dynamics and air drag.
[`cohesive_ties`](bag.py) implements a local bilinear damage calculation plus a
perforation-specific failure test. Group the softening with cohesive damage, without
crediting a call to the shared damage function. Check edge rupture separately.

## Physics

- **Film.** A 5 mm mesh: each edge a spring carrying E·h, dihedral bending calibrated on clamped cantilevers to
  0.9-1.24 of beam theory, no bending damping. The strip is a 3-layer laminate (both panels and the glued flap).
- **Perforation.** Ties cross the line, each standing for the perforations along its share of it, with an irreversible
  cohesive law. The line is also a bending hinge. The torn strip collides with everything but itself.
- **Air and T-shirt.** Drag on every film triangle's normal velocity (ρ 1.2 kg/m³, C_d 1.5, plus a small linear part);
  other velocity damping is 0.02 % per substep. The T-shirt is a folded-cotton block: E 20 kPa, damping 0.05 s.
- **Hands.** The Sharpa collision meshes, posed every substep. Grips are contact with Coulomb friction only (µ 1.0 on
  the hands and 0.4 elsewhere). The left hand starts 40 mm above its pressing pose, then follows a smooth
  two-second descent during preroll. Starting clear keeps film edges and faces from being trapped inside the hand.
  The collision meshes and recorded joints use the same substep clock.
- **Robot.** Prescribed joint tracks. It measures the real tab before and during the approach; each correction is
  capped at 25 mm and blended in over at least 0.3 s. The peel runs 8 cm past the animation, because the real tear front
  lags behind it.

What it does not do:

- The film tears along the perforation only; it does not yield or whiten.
- The bag shakes about ±5 mm (6-12 Hz) while the tear runs, driven by the ties snapping.
- The hand trajectories are prescribed. The measured load can vary with the film mesh and the shirt response.

### Contact data

In `record.npz`, the three channels refer to the left hand, the right pinch pads and the rest of the right hand.
At the last substep of each frame, `surface_normal_n` sums normal penalty magnitudes for the active film contacts
selected by VBD, including vertices, edges and faces. `surface_count` counts these contacts. The three world
components of `surface_reaction_n` give the vector sum on the hand in newtons. The force on the film has the
opposite sign. These measurements exclude damping, friction and direct contact with the shirt.

The controller uses the same full-surface loads, rounded to 0.01 N in `held`. Opposing contacts can produce
a large sum of magnitudes even when the net force is small. The thumb slows as it approaches the index finger
and stops at the force latch or the geometric limit, which leaves a 1.2 mm gap on the supplied hand model.

## Code

| File | What it holds |
| --- | --- |
| [`tools/keyframes.py`](tools/keyframes.py), [`tools/animate.py`](tools/animate.py) | the staging and the robot's animation, without physics |
| [`tools/physics_anim.py`](tools/physics_anim.py), [`scene.py`](scene.py) | the approved shot's physics on that animation, and its entry for the runner |
| [`bag.py`](bag.py), [`strip_contact.py`](strip_contact.py) | the bag's pattern, the tie law, the T-shirt and the simulation |
| [`device.py`](device.py) | the shot's feedback on CUDA: tab motion, finger force latch; check it with `python -m benchmarks.check_courier` |
| [`render_ovrtx.py`](render_ovrtx.py), [`film_finish.py`](film_finish.py) | the render command; exposure, tone curve and grain |
| [`render_look.py`](render_look.py), [`film_surface.py`](film_surface.py), [`film_detail.py`](film_detail.py) | the realistic stage; the film as drawn; its creases, torn edges and waybill |
| [`props.py`](props.py), [`print_bag.py`](print_bag.py) | desk top, cartons and robot paint; the bag's print |
| [`choreography.py`](choreography.py), [`tools/previz.py`](tools/previz.py) | shared workcell helpers (IK, hand poses) and the earlier hanging-bag storyboard, which `scene.py` plays without the config's `shot:` block |
| [`tools/strip.py`](tools/strip.py), [`tools/strip_run.py`](tools/strip_run.py) | the flat strip tear that calibrated the tie law |
