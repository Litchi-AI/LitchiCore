# Lemon tea

Two Franka Panda arms with Wuji Hand 2 hands prepare one serving. A whole
lemon is cut on a board, scooped onto the flat cleaver with help from the
other hand, and tipped into a mixing glass. One hand steadies the glass
during three loaded strokes. It then sets the glass under the urn, releases
it, operates the tap, pours into a paper cup and returns the glass.

The reference recording opens with a slice on the board. Slicing is an
additional preparation step in the same simulation. The reference controller
shortens pauses and changes speed to respect arm joint limits.

## Run

Use the CUDA environment, the Franka and Wuji assets, and a fresh absolute
output directory under the Harness run tree. The default view cuts between
the workbench and contact details. Use `--view ego` for the uninterrupted
operator view, or `--view wide` for the full cell. A film run simulates first,
saves the poses it will draw as `film.npz` (30 fps) and then path-traces them
at 1920×1080. Lower `--samples`, `--width` and `--height` for a quick look.

```bash
litchisim demo assets lemon-tea --verify
litchisim run lemon-tea --num-envs 16 --record "$LITCHI_OUTPUT/episode"
python -m demos.food.lemon_tea.verify "$LITCHI_OUTPUT/episode"
litchisim run lemon-tea --view hands --out "$LITCHI_OUTPUT/film" --ovrtx-python "$OVRTX_PYTHON"
```

Set `--spread 0.00015` for independent, seeded XY placement offsets in
metres. Lane zero retains the reference placement. The open-loop commands
can miss a piece. For counterexamples try `--disable-cut`, `--push 0.077`
(press above the fruit), `--no-feed` or `--pour -25`. The pressure, issued
volume and collected volume are measured separately. `--shift`, `--yaw`,
`--tilt`, `--depth`, `--lift` and `--dump` change blade motion. Angles are
degrees, lengths are metres. Extreme targets can exceed the arm workspace.

## Picture

The film is dressed as a street-side tea shop. Nothing in the set takes part
in the simulation. `visual.py` turns the recorded poses, fragments and liquid
into an animated stage, holds the shot list, and adds a light lens falloff and
grain to the frames. `shop.py` builds the room and its lights, `bar.py` the
tools, vessels, lemon materials and liquids. `maps.py` paints the textures.
Its only scan is the oak floor of `data/runtime/sets/home_rooms`, recut into
board staves.

The fill jet stores each section after one flight step. For an active tap
stream the renderer reconstructs the newest section back to the outlet
using its recorded volume and travel distance. Detached sections and the
pour from the moving glass use their recorded positions directly.

To replay a saved film, pass the arrays from `film.npz` to
`visual.shoot`. For a partial shot, include preceding frames from the
same recording and pass their count as `preroll` to warm the lighting
cache. The encoded clip starts at the first frame after that prefix.

The picture differs from the simulation in two ways:

- The spare lemon is recorded but not drawn. It never moves and has no contact
  with the hands, and the knife hand reaches through its place while scooping.
- There is no motion blur. Every frame is one instant of the recording.

## Control and observations

`Env(num_envs, device="cuda:0")` uses a single batched reset. `step(None)`
tracks the joint reference. To drive the task from observations, pass a
CUDA float32 tensor of shape `(num_envs, 16)` at 25 Hz. Columns 0–6 and
7–13 are normalized arm velocities. Columns 14 and 15 command hand
synergy rates. The first hand closes around a tool. The second moves
from guiding through a pre-grasp into a cylindrical grip. Commands are
limited to the unit interval in magnitude and joint positions are bounded.
The 14 arm angles and two hand coordinates are returned in `q`.

The five return values are observations, progress reward, success, timeout
and diagnostics. Observations are live device buffers. Clone any history
before advancing. `tool` holds the edge, glass base and pestle tip in XYZ
and XYZW order. `held`, `wrist`, `probe`, `contact`, `mass`, `strain`,
`sample` and `liquid` expose grasp, reaction, fruit and fluid state. See
`liquid.py` for units and columns. The ordered checks require fracture,
loading the glass, loaded pressing, filling, serving and returning the
glass. Once loaded, the fruit contributes no further placement reward.
The final drink volume and spill criteria apply to liquid. The diagnostics
`inside`, `in_paper` and `outside` count fragment centres in the mixing glass,
in the paper cup and elsewhere. A successful serve can still drop fruit on
the counter. Inspect `outside` at the end to distinguish these outcomes.
The offline verifier checks all world outcomes and independently reconstructs
the event order, vessel occupancy and material balances in recorded lane zero.

## Model scope

- MuJoCo supplies the joint geometry and offline reference IK. Runtime arm
  control uses speed-limited joint positions, CUDA forward kinematics and
  fitted finger synergies. The three implements use finite-mass, force-limited
  compliant grips triggered by local reach and closure. The arm drives are
  idealized. Wrist loads are available to a policy. Individual tendon control,
  full arm contact dynamics and hardware safety are outside this model.
- The `moving_stock_cutting` solver combines [blade-driven fracture](../../../src/litchisim/engine/backend/custom/moving_stock.py)
  with [contact and fragment motion](../../../src/litchisim/engine/backend/custom/stock_contact.py).
  The knife, guide pads and wet patch model reuse the meat transfer workflow. Deforming
  fragments interact with the glass, paper cup, press, board and each other.
  Compression transfers mass to the juice ledger. The second lemon is spare
  stock.
- Both vessels have open mouths. The solver samples contact against the
  base, sides and rolled rim. The paper cup is a fixed, tapered receiver.
  Buoyancy, drag and displaced volume use a submerged fraction estimated
  from each fragment's projected extent. Fruit can slide out, remain in
  the glass or miss the receiver. The controller only drives the arms and
  hands. It never sets a fragment's pose or velocity.
- A damped slosh mode and a clipped free surface model the liquid in the glass.
  Both streams use [`slender_jet`](../../../src/litchisim/engine/backend/custom/slender_jet.py)
  for storage and emission. The local [`flight` kernel](liquid.py) advances
  the liquid sections and tests for capture by each receiver.
  Position, reaction, buoyancy, displacement, transfer and spills are
  coupled on CUDA at 500 Hz. Tissue defaults to four substeps per tick.
  Jet volumes use a float64 ledger. The fluid model
  does not resolve pulp breakup, turbulence or full three-dimensional flow.
  Press yield and material parameters are illustrative and uncalibrated.
- The reference controller provides an example rollout. Training is separate.
  Recordings and the offline verifier are explicit host readback boundaries.

## Solver scope

The [vessel update](liquid.py) is a candidate for a transferable liquid model. Its
surface motion, flight and capture form one volume balance.
[Debiting expressed liquid](wet.py) applies that balance to the fruit. A separate
test would prescribe vessel motion and track retained, airborne and transferred
volume. The shared jet storage alone earns no advection credit.
