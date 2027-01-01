# Measure and mark a board

[Watch the measurement and pencil stroke](../../../media/demos/measure-and-mark-a-board.mp4)

Two Franka FR3 arms with Sharpa Wave hands measure from the right end of a board. One hand picks up the tape case, pulls until the hook bears against the end grain and keeps the blade in tension. The second hand draws a short pencil line beside the requested graduation. The first lifts the hook clear, lets the spring retract the tape and releases the case on the bench.

## Reference and reconstruction

[Measuring wood with a tape and pencil](https://www.pexels.com/video/a-person-measuring-the-wood-5967528/) shows the board on a workbench with the tools behind the work area. At about 1.6 s the operator handles the end hook, at 2.4 to 4.0 s the case moves left and at about 6.5 to 8.9 s the pencil marks beside the tape. The workbench, board orientation, view of the right end and order of operations follow that clip. The dimensions, mechanical parameters, camera poses and timing are estimates. The clip contributes no image or audio to the render.

The simulated board is 365 × 98 × 33 mm and weighs 709 g. It rests freely on the bench. The case starts on the board with the end hook just beyond the edge and free to miss it. The red pencil starts between the fingers. The episode skips initial threading of the hook and pickup of the pencil. Retraction and set-down extend the filmed action. Two camera cuts show the same continuous recording.

## Materials and lighting

Side light falls across a joiner's bench. A block plane, wood curls, a wax tin and a lumber rack sit outside the work area. These details exist only in the rendered scene. The close view follows the pencil beside the printed 20 cm mark. The last view rises to show the case landing behind the board.

The offline renderer loads the following maps from `data/runtime/measure_board`. Albedo uses sRGB. Tangent-space OpenGL normals and roughness use linear data. The frame of each part defines its UVs. The strip indexes its printed scale by distance from the hook. End grain, label, graduations, sharpening profiles and the graphite stroke are generated locally. The shell badge depicts the nominal size of a consumer tape. Only the first 0.5 m of travel is modelled.

| Surface | Source | Preparation |
| --- | --- | --- |
| Board and exposed pencil wood | [Oak Veneer 03](https://polyhaven.com/a/oak_veneer_03) by Jenelle van Heerden | Add axial pore color and normal detail at 4096 × 1920 to the registered 2048 × 960 crop. Lighten the freshly sharpened wood |
| Workbench | [Wood Table Worn](https://polyhaven.com/a/wood_table_worn) by Dimitrios Savva and Rico Cilliers | Keep the 2K normal and roughness maps and add glue lines, cuts and ring marks to the albedo |
| End fitting and try square | [Metal 012](https://ambientcg.com/view?id=Metal012) by ambientCG | Reduce the 1K maps to 640 px and soften the reflections |
| Grip | [Rubber 001](https://ambientcg.com/view?id=Rubber001) by ambientCG | Reduce the grain size, tint the 640 px tile and adjust normal strength |
| Case, lacquer and cutting mat | [Plastic 010](https://ambientcg.com/view?id=Plastic010) by ambientCG | Use the 1K normal and roughness maps at 640 px with local base colors |
| Environment | [Carpentry Shop 01](https://polyhaven.com/a/carpentry_shop_01) by Greg Zaal | Use the 1K radiance map with directional daylight, a side window, task light and reflected fill |

[Poly Haven](https://polyhaven.com/license) and [ambientCG](https://docs.ambientcg.com/license/) release these assets under CC0. The maps represent appearance. The simulation uses the same contact parameters regardless of the finish. The presentation renders 1920 × 1080 frames at 25 fps with depth of field. The case and pencil use the original body transforms. Generated maps sit beside the USD file. The renderer copies the registered textures and HDR into `film/maps/`. Move the entire film directory to keep the relative texture and layer references intact. OVRTX uses spatial denoising and the scene's own lights.

## Solver scope

The registry resolves [the default configuration](../../../configs/measure_board.yaml) and `run.py` calls `simulate.py`. This single-world reference uses Newton's SolverMuJoCo on CUDA. The arms use the paired robot geometry from insole trimming and the torque controller from bead sweeping. The stock, case and pencil have free joints. Grasp, hook seating and writing loads come from contact. Only joint efforts drive the hands.

The default path in `blade.py` calls the existing `SupportedBeam.solve` in `src/litchisim/engine/backend/custom/beam.py`. For each deployed length, a unit transverse tip load on a Timoshenko beam with two outlet supports 16 mm apart gives compliance C and a normalized shape. The reduced pitch stiffness is length squared divided by C. The energy gradient acts on both pitch and payout at every physics step. A preloaded native slide spring, damping, friction and reflected inertia drive retraction. The strip has an effective bending rigidity of 0.042 N m². These are task parameters, with no additional solver ID.

The beam uses a small-deflection approximation. The housing, outlet and end fitting have collision geometry. The reconstructed interior of the strip has no distributed collision or buckling model. This limits the reference to taut spans clear of the workpiece. It cannot predict the behavior of a slack blade draped over the stock.

At 3.4 s the controller checks loaded contact over the previous 100 ms and sufficient extension. A single sample of the simulated graduation guides the pencil arm using a calibrated grip offset. The controller has direct state access and does not perform camera recognition. A missed hook suppresses the stroke. Pencil contacts above 0.02 N deposit graphite in board coordinates with load-dependent width. The task score uses the contact positions relative to the actual end of the board.

## Run

Use `LitchiSim/` and `LitchiSim/src/` on the Python import path. The offline reference uses Python 3.11, MuJoCo, NumPy, SciPy, Warp and PyYAML. Rendering also uses the project's OpenUSD and mesh dependencies and an NVIDIA OVRTX interpreter. Supply fresh output directories. If the current interpreter includes OVRTX, pass its path with `--renderer-python`.

```sh
python -m litchisim.cli.main demo assets measure-board --verify
python -m litchisim.cli.main run measure-board --headless --record <run>
python -m litchisim.cli.main run measure-board --record <movie> --renderer-python <ovrtx-python>
python -m litchisim.cli.main run measure-board --headless --record <fine> --hz 4000
python -m litchisim.cli.main run measure-board --headless --record <shifted> --offset -6 --goal 180
python -m litchisim.cli.main run measure-board --headless --record <miss> --mode high
python -m litchisim.cli.main run measure-board --headless --record <hover> --mode hover
python -m litchisim.cli.main run measure-board --headless --record <loose> --spring 0
```

`simulation.json` reports the score and `record.npz` stores the poses, blade endpoints, forces and pencil samples. The task requires a stroke over 15 mm within 1.5 mm of the goal, sustained hook and opposing finger contacts, less than 2 mm of board drift, retraction, set-down and release without unrelated contacts. A shifted board and a new goal should move the line. Lifting too high should miss the hook. Hovering should leave the surface clean. Removing the spring should prevent retraction.
