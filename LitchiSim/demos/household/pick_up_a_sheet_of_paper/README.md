# Pick up a sheet of paper

The right Sharpa Wave of the dual-FR3 workcell picks one A4 sheet of 80 g/m² copy paper off an oak desk the way people
and edge-grasping robots do: its index and middle fingertips rake the sheet 11 cm to the desk's edge, the robot looks
at where the edge went, the thumb comes over and the index under the 6 cm overhang, the pads close and the hand lifts
the sheet, which hangs and sways from the pinch. Newton VBD simulates the sheet as a thin orthotropic shell; the
fingers and the desk touch it only through contact with Coulomb friction. References: a person taking a sheet from a
desk ([Mixkit 39849](https://mixkit.co/free-stock-video/hand-of-a-person-taking-a-blank-sheet-of-paper-39849/)),
slide-to-edge grasping of paper-like sheets ([arXiv 2605.11714](https://arxiv.org/abs/2605.11714),
[video](https://youtu.be/ta_4K0r8lT4); [Hang et al. 2019](https://www.frontiersin.org/journals/robotics-and-ai/articles/10.3389/frobt.2019.00135)).

[![Pick up a sheet of paper](../../../media/demos/pick-up-a-sheet-of-paper.gif)](../../../media/demos/pick-up-a-sheet-of-paper.mp4)

## Reproduce

From the `LitchiSim/` directory, with the locked environment and an RTX GPU. The demo's LFS inputs are the FR3 carrier and
Sharpa meshes, the study-corner set (`data/runtime/sets/home_rooms`) and the courier bag's font.

```bash
uv run --locked litchisim demo assets pick-up-a-sheet-of-paper --fetch
# physics only (configs/pick_up_a_sheet_of_paper.yaml, 11.4 s at 24 fps):
# writes outputs/pick_up_a_sheet_of_paper/latest/record.npz and simulation.json
uv run --locked litchisim run pick-up-a-sheet-of-paper --headless
# simulate and render pick-up-a-sheet-of-paper.mp4 (the main shot with a close shot of the pinch, 1920 x 1080, 24 fps)
uv run --locked --group ovrtx --python 3.12 litchisim demo render pick-up-a-sheet-of-paper --out outputs/paper/look
# render an existing record instead
uv run --locked --group ovrtx --python 3.12 litchisim demo render pick-up-a-sheet-of-paper --out outputs/paper/look2 \
    --record outputs/pick_up_a_sheet_of_paper/latest
```

`demo render` also takes `--still FRAME` (one frame to `still.png`), `--views` and `--no-render` (the USD stage only).
`--views main` is the uncut fixed shot, for comparison with real footage; `close` holds the camera on the pinch and `wide`
shows the desk, the robot and the room (comma-separated, one film each). `simulation.json` holds the run's checks: the robot plan
(IK error, joint margins and speeds, clearances), the measured sheet edge, the fingertip press and pinch forces, how
far each hand part reaches into the sheet, the final height of the sheet and its largest stretch.

Forces are elastic normal loads at the last substep of each frame. The readout applies the VBD mesh contact filter
and combines sheet and shape stiffness for each active vertex, edge or face. It excludes friction and damping.
The collision poses and recorded hand poses share the same integer substep clock.

If you already have a Python 3.12 OVRTX worker, keep the simulation in Python 3.11 and pass the worker
interpreter to the renderer. For example, preview five frames of the lift from the saved run.

```bash
uv run --locked litchisim demo render pick-up-a-sheet-of-paper \
  --record outputs/pick_up_a_sheet_of_paper/latest --out outputs/paper/preview \
  --render-frames 210:214 --width 960 --samples 16 --python .venv-ovrtx/bin/python
```

Two tools support maintenance:

```bash
# the bending calibration (below): clamped 10 cm overhangs in both directions against the heavy elastica
uv run --locked python -m demos.household.pick_up_a_sheet_of_paper.tools.cantilever --out outputs/paper/cantilever
# the robot plan without physics, after changing the choreography (shot: or robot: in the config)
uv run --locked python -m demos.household.pick_up_a_sheet_of_paper.tools.plan_check
```

## Implementation

- [`sheet.py`](sheet.py): the sheet. Reuses the shared thin-film VBD extensions
  ([`thin_film_vbd.membrane`](../../../src/litchisim/engine/backend/custom/thin_film_vbd/membrane.py): edge springs soft in compression and the true-normal
  membrane; [`thin_film_vbd.adaptive.AdaptiveVBD`](../../../src/litchisim/engine/backend/custom/thin_film_vbd/adaptive.py): air drag) and the courier bag's
  construction and hand driving ([`bag.drive_bodies`](../courier_bag/bag.py): kinematic SDF hand bodies posed every
  substep). Added here: the orthotropic constants (a spring's tensile stiffness and a hinge's plate stiffness by
  direction, Huber's mixed term), the graded mesh and a contact-force readout.
- [`motion.py`](motion.py): the robot. Reuses the courier bag's workcell
  ([`tools/previz.Workcell`](../courier_bag/tools/previz.py), its IK, `Track` / `HandTrack` minimum-jerk tracks) and
  pinch frame ([`choreography.pinch_geometry`, `pinch_rotation`](../courier_bag/choreography.py)). IK keeps every
  joint 15 % of its range inside its limits.
- [`scene.py`](scene.py): `build(cfg)` for the runner. After the slide the robot looks at the simulated sheet (its
  edge and the overhang's height) and re-plans the pinch from them.
- [`render_ovrtx.py`](render_ovrtx.py): the USD stage, the cameras and the OVRTX render, with the courier bag's helpers
  ([`export_replay`](../courier_bag/export_replay.py), [`render_look._box`](../courier_bag/render_look.py)) and the
  study-corner layer [`data/runtime/sets/home_rooms/courier_bag.usda`](../../../data/runtime/sets/home_rooms/SOURCES.md).
- [`office.py`](office.py): the room's light, the furniture and desk things, and the paper and oak materials.

The full shot requires CUDA. Static mesh preparation and the nominal approach
are prepared once. At the look, [device_plan.py](device_plan.py) measures the
paper's edge and height on the device and recomputes the remaining right FR3
poses with double-precision damped least squares. It uses the carrier's actual
hinges, the original limits, damping, target tracks and restart seeds. The hand
posture at each time is fixed relative to its flange. Only the measured paper
sets the new pinch location. The CUDA control path writes directly to the
existing kinematic pose table.

The shell solver captures small even groups of substeps, preserving the full
substep and iteration counts. Sheet positions and contact totals stay on CUDA
until observation. At export, forward kinematics reconstructs the visual parts
from the solved joints and the record supplies strain and lift checks.
Use `sim.num_envs` for independent sheets, desks and robot contact bodies.
Optional `sim.sheet_offsets_m` translates each starting sheet in y, with
zero offset for the first world. Every sheet supplies its own edge and
height to a separate joint solve. All worlds must lift the full sheet
at least 20 mm above the desk at the last frame. The saved film shows
world zero. Terminal heights and measured targets are in `simulation.json`.
The controller benchmark excludes VBD and cannot establish scene throughput.

Run `python -m benchmarks.paper --num-envs 64 --output "$RUN_ROOT/paper-64.json"`
for the full episode. Initial y offsets range from zero to -0.5 mm. Use
`--nominal` for identical inputs. The single sheet uses the native full capacity.
All rigid shapes are kinematic or fixed. The pipeline allocates no
rigid-to-rigid pairs. If a free rigid body is added, supply its rigid
contact pairs and set a positive rigid contact capacity. The paper
still contacts all finger and desk shapes through its full surface.
Batches keep the full vertex/edge/face candidate and replay tables and
reserve active records for two full surfaces per sheet. Each substep
records the batch peak on CUDA. Filling the budget invalidates the
episode, including transient saturation. Check `peak_contacts` against
`contacts` in the report before increasing the batch size.

Run `python -m benchmarks.check_paper` to compare multiple edge measurements
with the workcell's offline IK and to check independence under reordered input.
The plan check and cantilever calibration remain separate from the lift test.

## Physics

- **Paper.** A4 (210 x 297 mm), 80 g/m², 0.1 mm caliper, machine direction along the 297 mm side. Bending stiffness
  0.40 mN·m (MD) and 0.18 mN·m (CD) from copy-paper L&W bending resistance (110-138 / 50-62 mN, ISO 2493, 10 mm,
  15°). Each hinge carries 1.3 D(φ) L / A; `tools/cantilever.py` checks the constant on a clamped 10 cm overhang
  against the heavy elastica: CD drop 4.58 cm (elastica 4.52 cm), MD 2.38 cm (2.34 cm).
- **Mesh and tensile stiffness (numerical).** VBD's Gauss-Seidel sweeps converge on bending very slowly (a
  fourth-order operator) and stiff in-plane springs stall them: on a 4 mm mesh with paper's real tensile stiffness
  (6e5 / 2.4e5 N/m) a clamped overhang hangs straight down whatever the hinge constant. The sheet therefore uses a
  10.5 mm mesh (the bending length (D/w)^(1/3) is 6-8 cm), a 3.5 mm patch under the fingertips (contact friction acts
  through vertices), tensile stiffness 4e4 / 1.6e4 N/m and 100 substeps x 60 iterations. Cantilever stretch stays
  below 0.1 %; the pinch produces larger local strain.
- **Dissipation.** Kelvin-Voigt hinge damping `kd/ke = 0.003 s`, a loss factor `η = 2π f kd/ke ≈ 0.075` at the
  overhang's observed mode near 4 Hz. It dissipates angular deformation, not rigid motion, and leaves the static
  bending stiffness unchanged. The shared `AdaptiveVBD` supplies normal air drag `-(0.72 |v_n| + 0.10) A v_n n`: the
  quadratic term is 0.5 ρ C_d (ρ 1.2 kg/m³, C_d 1.2 for a flat plate face-on); the linear coefficient (N s/m³) is the
  viscous strip estimate `π ρ_air sqrt(2 ν ω)` near 4 Hz with ν 1.5e-5 m²/s
  ([Sader 1998](https://doi.org/10.1063/1.368002)), an order-of-magnitude stand-in for finite-sheet fluid loading.
- **Forces on the sheet.** Gravity; the springs, membrane and damped hinges; linear and quadratic normal air drag;
  penalty contact (4 kN/m) with Coulomb friction from the desk (μ 0.4) and the hand's collision meshes (μ 0.9, 0.5 mm
  elastomer skin). Nothing attaches to or moves sheet particles.
- **The robot is prescribed.** It replays minimum-jerk TCP tracks solved by IK every frame, re-planned once from the
  measured sheet after the slide.

## Solver scope

The [sheet](sheet.py) uses the shared thin-film model. Count the membrane update
and normal air drag together as one prediction of sheet motion. Paper stiffness,
mesh grading and the pinch geometry set its inputs.

## Limitations

- The reduced tensile stiffness is a numerical approximation, so the demo makes no quantitative paper strain or
  strength prediction.
- Not modelled: the air layer under a sheet sliding on a smooth desk, frequency-dependent drag and the air's added
  inertia, self-contact (the stiff sheet never folds onto itself here), creasing and plasticity.
- GPU contact is not bit-identical between runs, so a re-run differs from the rendered one in small details.

## Picture

Everything here is drawn around the recorded motion; none of it reaches the simulation.

- **Cameras.** `main` and `wide` come from `render.look.cameras` in the config. The film cuts from `main` to a low 56 mm
  shot of the desk's edge at 5.8 s, just before the fingers close, tilts up with the lift and returns to `main` at 8.35 s.
  Both shots play the same record without a time jump. A `close` entry in the config replaces the built-in one.
- **Paper.** The sheet is drawn at its true 0.1 mm caliper: two faces and the cut edge between them. At 1080p that is
  about one pixel in the close shot, so its thinness reads from the bend's shading, the cast shadow and the daylight that
  passes through. The page carries a printed memo, which shows through faintly when the sheet hangs against the window.
- **Room.** An oiled-oak desk, a mug, a pen, a notebook, sticky notes, a pencil cup and a letter tray; behind them, under
  the window, a walnut sideboard with binders and archive boxes. Each piece stands on the desk or the sideboard, at least
  2.5 cm from everything the arm, the hand and the sheet sweep.
- **Light.** The study-corner room, with the sun, the window, the ceiling and a warm bounce light balanced for white paper.

## Artwork

The furniture, desk props, labels, paper maps and notebook texture are generated by this demo; the framed picture is the
courier bag's generated landscape. Oak and walnut veneer and the room's textures
and lighting reuse Poly Haven assets under CC0; see the shared [sources and licences](../../../data/runtime/sets/home_rooms/SOURCES.md).
The shared robot meshes and DejaVu font retain their source files and licence notices in `data/runtime/`.
