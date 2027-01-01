# Cut and transfer meat

Two torque-controlled Franka Panda arms share a chopping block. One Wuji Hand 2
holds a free cleaver. The other steadies the strips and gathers the pieces as the
blade turns flat. The controller makes three cuts through two strips, slides the
blade underneath the portions, carries them across the gap and tips them into an
enamelled basin. Eight loose trimmings sit around the two strips. After the cuts,
the cleaver carries the eight newly cut portions and all eight trimmings.

## Run

Use `--view ego` with `--out` for the calibrated first-person view. The camera
follows simulation time. The gallery film has its own edit and lighting.

Run from the checkout with the CUDA environment and the attributed Panda and
Wuji assets. Set `LITCHI_OUTPUT` to an absolute output directory. Choose a fresh
subdirectory for each recording or movie.

```bash
litchisim demo assets meat-transfer --verify
litchisim run meat-transfer --record "$LITCHI_OUTPUT/episode" --verify
litchisim run meat-transfer --num-envs 16 --spread --record "$LITCHI_OUTPUT/batch"
litchisim demo render meat-transfer --view hands --out "$LITCHI_OUTPUT/film"
```

A full default run exits with a failure if any world misses the transfer.
Use `--verify` with `--record` or `--out` to also audit the recorded first
world and save successful checks to `verification.json`. You can repeat the
audit with `python -m demos.food.meat_transfer.verify "$LITCHI_OUTPUT/episode"`.

Use `--ovrtx-python` for a separate renderer interpreter. The default `hands`
film holds a close view through the three strokes, shows both arms while the
blade turns flat, then follows the scoop, the carry and the settled basin. Add
`--width 1920 --height 1080 --samples 32` for a full HD master. Higher counts
need several submissions per frame, which OVRTX does not always finish. Use
`board` for a continuous view of both the block and basin, `wide` for both arms
or `detail` for the contact region. The renderer reconstructs recorded material
surfaces and free-body poses. It does not advance the simulation.

[`prep_room.py`](prep_room.py) dresses the shot with a tiled wall, a shelf, a
window and small counter items. They exist only in the render and stay clear of
the arms. Its lights go to a second USD layer next to the stage.
[`materials.py`](materials.py) bakes the meat, block, blade, enamel and worktop
maps into the same output directory. Meat texture coordinates come from the
uncut shape, so the grain stays attached to each piece and both sides of a cut
share the same section pattern.

## Mechanics

- The knife starts in a loaded grasp. Its six free degrees of freedom are
  integrated by Newton's SolverMuJoCo at 500 Hz. Twenty motors on each hand control the
  fingers. An open palm rest and low-friction side guides let the handle slip
  out when the fingers extend. Offline inverse kinematics supplies the
  reference for the torque servos.
- Each field starts with a continuous strip and four separate trimmings. The scene uses the shared
  [moving-stock solver](../../../src/litchisim/engine/backend/custom/moving_stock.py),
  including the same distance calculation as `VoxelSweeps` and the
  `VoxelComponents` solver. The 182 mm cutting
  edge sweeps in the current material coordinates of each fragment. Advance
  along the sharp direction consumes fracture work. Fracture loads act at
  the measured edge and return to the free blade. CUDA graph conditionals
  skip distant sweeps and connectivity passes when no cell is removed.
- A cut exposes two faces when it crosses the stock. Six-neighbor connectivity
  determines when to allocate new components. Each inherits the parent velocity
  field and gets mass and inertia from the retained material and displaced
  kerf mass. Stock can be cut again. Tool trajectories and the reward target
  do not define split planes.
- The default four material substeps per servo tick integrate translation,
  rotation and three corotated Kelvin–Voigt strain modes. Surface samples
  interact with the beveled blade, the guide hand's five distal pads, each
  other, the block, the counter and the basin interior. Tissue contact uses
  nonlinear compressive stiffness, impact damping and friction. The support
  and tissue pairs store tangential compliance. A sample remembers its
  initial blade face while near the flank. This prevents the reaction
  from reversing when compression carries it past the middle of a falling blade.
  During a scrape on the round block, samples too large to pass under the
  edge load the upper face. Away from the block, either face can engage.
  The block, basin and adjacent pieces resist rolling through a finite
  pressure patch. Each tissue pair exchanges equal and opposite torques
  based on relative spin. The restoring moment is limited by the
  compressive load times an effective lever arm. The model uses the full
  3 mm patch radius against rigid supports and a 2 mm lever arm between
  compliant pieces. The nearest pair retains that rotation only while
  compressed. A separating wet film can still carry tension and shear.
  Blade and finger loads go back to the respective rigid bodies at the next
  servo tick.
- A wet patch grows with compressive contact over about 26 ms. Tangential
  slip renews the patch over a 6 mm sliding distance. Tension and viscous
  drag scale with the wetted area. The film drains on opening, with zero
  force at a gap of 1.25 mm. Samples cache only the current blade side and
  the closest previously touching fragment. The board has reduced wet
  traction and meat pairs receive equal and opposite forces. Blade film
  loads contribute to the same free-body wrench as dry contact.
- The 107 mm wide blade supports the pieces through contact alone. A shallow
  tangential pass within 4 mm of the block and about 13 degrees of horizontal
  models scraping with the bevel. This approximation suppresses shear cutting
  at the bottom. Pieces may slide off during acceleration and can remain on a
  level blade over the basin.

The model approximates boneless meat. The 2.25 mm default pitch limits the
thinnest slice and the readable gap. Each strip has ten component slots.
Very small chips can leave the mass budget. Compliance permits millimetre-scale
indentation. Wet traction is a local contact approximation. The model omits
explicit muscle fibres, free-flowing liquid and mass transport.
The force scale and friction coefficients need calibration against measurements.
The receiving basin is static. The arms and tool use a rim collider while
the material uses a tapered wall and flat bottom. The reserve bowl, scale
and packing supplies are visual context.

## Solver scope

The [station](station.py) reuses the moving-stock prediction for cutting,
separation and fragment contact. Independently, [`film_force`](contact.py) predicts
adhesion and drag across a wet patch. Contacts with the board, the blade
and other pieces of meat use the same wet-contact law.

## Controls and checks

The options below change physical inputs or motor commands. For example, run
a single oblique stroke and independently fit the first severed plane.

```bash
litchisim run meat-transfer --yaw 15 --tilt -7 --shift 0.004 --seconds 1.6 \
  --record "$LITCHI_OUTPUT/diagonal"
python -m demos.food.meat_transfer.verify "$LITCHI_OUTPUT/diagonal" --expect single
```

| Additional run options | Verifier expectation | Behavior to inspect |
| --- | --- | --- |
| `--depth 0.012 --seconds 1.6` | `partial` | An incomplete cut still connects the material |
| `--disable-cut --seconds 1.6` | `intact` | Blunt loading and protective stop |
| `--release --seconds 1.8` | `release` | Opening the hand releases the cleaver under gravity |
| `--no-assist` | `miss` | Unsupported pieces can slide away |
| `--dump -90 --seconds 11.4` | `hold` | The horizontal blade carries pieces over the basin |

Use `--tack` for the wet pull-off stress in Pa and `--drag` for the
viscous stress coefficient in Pa s/m. Both must be nonnegative. To compare
with dry contact, run `--tack 0 --drag 0`. The default 260 Pa and 2400 Pa s/m
are illustrative. `--toughness` changes the fracture work independently.

Angles are in degrees. Shift, depth, scrape height (`--lift`) and pitch are
in metres. `--toughness` specifies work per cut area in J/m². Excessive
offsets can exceed reach or drive the blade into an obstruction.

`episode.json` summarizes every lane. `metrics.npz` holds per-lane progress.
`states.npz` contains the first lane at 50 Hz and its 500 Hz wrench trace.
The offline verifier rebuilds connected components with SciPy and checks the
mass budget, work, reaction forces, moments, blade pose and grasp. It also
tests the recorded mesh against the blade during transport and the basin
after settling. The release check measures the handle-to-palm distance,
residual grip load and flank overlap against the severed portions. These
are sampled checks. Floating-point reductions and successive impacts can
change the final stack.

## Training interface

```python
import torch
from demos.food.meat_transfer.env import Env

env = Env(16, device="cuda:0", spread=True, seed=546)
obs = env.reset()
action = torch.zeros_like(env.action_space)
grip = torch.ones_like(env.grip)
trim = torch.zeros_like(env.trim)
obs, reward, done, timeout, info = env.step(action, grip=grip, fingers=trim)
```

One step advances 40 ms. A CUDA float32 action row contains 14 normalized
joint velocities in knife arm then guide arm order. Values are clipped to
the interval from −1 to 1 and integrated within the joint limits. Optional
`grip` rows interpolate the two hand postures from zero to one. The 40
`fingers` offsets are in radians, limited to ±0.35. Omit the arm action to
follow the built-in demonstration. The finger commands still apply.

Reset the whole batch before switching modes. With `spread=True` the first
lane stays nominal. The other lanes get independent horizontal displacements
up to 0.5 mm across and 1 mm along the blade. The same seed reproduces the
initial placement. Dynamic state, contact, feedback, termination and reward
stay on the selected GPU. Clone views before retaining history.

- `q`, `v` and `u` describe the two 27-joint chains. Position and velocity
  also include the free knife. `tool` holds the edge and heel transforms.
  `peak` gives the peak arm speed and torque fractions and the largest
  excursion beyond joint limits in that environment.
  `w` holds the tissue forces and moments at the knife and the five guide
  links. `probe` separates fracture, flank and combined pad loads.
- `film` contains six nonnegative loads in newtons. Adjacent pairs give
  the sum of tensile and tangential force magnitudes respectively for
  support, blade and tissue pairs. Each is averaged over the last servo
  tick. Use `probe` for vector resultants.
- `phi` and `owner` describe the retained material. Nonnegative owners index
  flattened component storage. `mass`, `center`, `pos`, `rot` (xyzw), `vel`,
  `spin` and `strain` describe the resulting fragments. `work` holds fracture
  energy, integrated work and effective area.
- The reward measures change in separation, approach, transport and captured
  mass, with load and validity penalties. Success requires eight pieces of
  at least 5 g in each field, more than 99% mass retained, legal motion, loaded
  carry above the gap, all centres inside the basin, a retracted blade and
  five consecutive observations below 0.025 m/s and 1 rad/s. Use
  `info["success"]` to distinguish success from a protective stop.
  The recorder continues to the fixed horizon to expose late slips.
