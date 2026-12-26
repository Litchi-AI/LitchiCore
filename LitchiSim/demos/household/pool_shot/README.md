# Sink the ten ball

[Watch the demonstration](../../../media/demos/sink-the-ten-ball.mp4)

Play a cut shot into the near side pocket while keeping the white ball on the cloth. The rear hand makes two practice strokes, accelerates the cue, follows through and draws back. The other hand forms an open bridge on the far rail. The clip begins with the cue already between the fingers.

## Reference and layout

[Tima Miroshnichenko's pool footage](https://www.pexels.com/video/person-playing-billiard-6253656/) shows the player's bridge, a white ball approaching the striped ten and the near side pocket. At 25 fps the stroke is around frames 96–98 and the ball collision around 102–103. The white ball veers left and the ten travels past the pocket to the right. The miss motivates the control trial. The goal for the robot is to correct the line and pocket the ten.

The layout and low camera are estimates from a single view. The timing is adapted to the arm speeds. The playfield is 1270 × 2540 mm with a 128 mm side opening. Ball diameter is 57.15 mm and mass is 170 g. Relevant ranges are given by the [WPA equipment recommendations](https://www.wpapool.com/wp-content/uploads/2024/01/RECOMMENDED-EQUIPMENT-SPECIFICATIONS.pdf#page=3) and [Dr. Dave's pool physics reference](https://drdavepoolinfo.com/faq/physics/physical-properties/). The sliding friction coefficients are 0.20 on cloth and 0.045 between balls. The MuJoCo rolling resistance parameter is 0.44 mm. Contact compliance and damping are tuned for this shot.

## Solver scope

This single-world experiment runs Newton's SolverMuJoCo on CUDA. The two FR3 arms and Sharpa Wave hands use the arm assembly and IK from insole trimming, grip initialization from nail driving and the joint drive from bead sweeping. Joint efforts act on the robots. The cue and all five balls have free joints. The cue slides between the bridge fingers and receives its drive through friction on the wrap. Bridge contact can briefly open. A stepped shaft, leather tip, cloth, raised cushions, pocket jaws and a recessed catch cup resolve contact. Gravity carries the ten into the cup. There is no cue weld, applied ball impulse or pocket capture rule.

The shaft is rigid in the dynamics. The sound pass excites the existing free beam bending modes from the tip force history and synthesizes the ball and rail impacts from the measured contacts. Sound has no feedback into the stroke. The model covers the near side pocket shot. The corner pockets and a ball return are outside the tested path.

## Run and compare

From the `LitchiSim/` directory, use a fresh output path for each run. Set `LITCHI_OUTPUT` to the run directory and `OVRTX_PYTHON` to the Python executable in the OVRTX environment.

```powershell
python -m litchisim.cli.main demo assets pool-shot --verify
python -m litchisim.cli.main run pool-shot --record "$env:LITCHI_OUTPUT/shot" --renderer-python "$env:OVRTX_PYTHON"
python -m litchisim.cli.main run pool-shot --mode miss --headless --record "$env:LITCHI_OUTPUT/miss"
python -m litchisim.cli.main run pool-shot --mode idle --headless --record "$env:LITCHI_OUTPUT/idle"
python -m demos.household.pool_shot.compare --shot "$env:LITCHI_OUTPUT/shot" --miss "$env:LITCHI_OUTPUT/miss" --renderer-python "$env:OVRTX_PYTHON" --output "$env:LITCHI_OUTPUT/replay"
```

Use `--headless` without the renderer for physics alone. Each recording contains `simulation.json` and `record.npz`. The rendered shot produces `pool.mp4` with contact audio. The silent overhead `replay/compare.mp4` shows the default shot on the left and the miss on the right at half speed. Both runs start with the same ball layout and stroke speed setting. The miss adds 0.024 rad to the aim, which also changes the arm and cue setup. The idle control holds the grip without stroking.

The default run steps at 8 kHz. Success requires a single tip strike, a single ball collision, a settled ten in the cup and a white ball retained on the bed. The evaluator also checks hand loads, arm speeds, restitution, overlap and unexpected contacts. Inspect the JSON for timing and the actual impulses. Both controls should report `success=false`. The miss should hit the ten and reach the cushion, while idle should register zero strikes.
