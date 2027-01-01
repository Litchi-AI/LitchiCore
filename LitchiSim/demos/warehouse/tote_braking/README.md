# Tote braking

Run `litchisim run tote-braking --headless` to load the parcel by hand and release the cart.
The gallery uses [this configuration](../../../configs/tote_loading.yaml).

## Warehouse film

Use a fresh output directory for each command. The default loading film renders
the whole native 25 Hz recording at 960 × 540 with 32 samples per pixel.
Use the original size flags for a full HD replay as shown below.

```bash
litchisim demo render tote-braking --out "$RUN_ROOT/loading"
litchisim demo render tote-braking --bundle "$RUN_ROOT/loading/bundle" --width 1920 --height 1080 --out "$RUN_ROOT/replay"
```

The first command writes the verified measurements and pose bundle alongside
`tote-braking.mp4`. The second reuses those poses without running physics.
Add `--original-camera` to retain the recorded evaluation view or `--png` to
keep individual frames in `render/rgb`. The warehouse layer supplies its own
lights, local material maps and four fixed views. The last view holds the
whole lane through braking and bumper contact. All map files are generated
in the output directory. The preloaded comparison keeps its own camera and
standard lighting.

## Preloaded comparison

A loaded tote rolls down a six-degree gravity rack, crosses a magnetic brake and meets an elastomer bumper. The observable is its speed at first native bumper contact. The teal carriage, carton and copper fin form one rigid load on an ideal prismatic guide.

```bash
uv run litchisim run tote-braking --config configs/tote_braking.yaml --headless
uv run litchisim run tote-braking --config configs/tote_braking.yaml --headless --set brake.damping_Ns_m=0
uv run litchisim demo render tote-braking --config configs/tote_braking.yaml --out "$RUN_ROOT/tote-braking"
```

Set `RUN_ROOT` to a fresh Harness output directory before rendering. The render produces a task-named MP4, a rigid pose bundle and `measurements.json`. `dock_speed_m_s` and `dock_time_s` first acquire values when the nose and end-stop geoms contact. `magnetic_loss_J` integrates dissipative power at the physics timestep. Change the loaded mass and full-overlap damping in [the config](../../../configs/tote_braking.yaml).

The [Newton CUDA adapter](../../../src/litchisim/engine/backend/cuda_mj.py)
runs float32 rigid dynamics and the [batched brake](../../../src/litchisim/engine/backend/custom/eddy_current_batch.py)
computes float64 drag and work on the same CUDA device. Use
`--set device=cuda:0 --set sim.num_envs=4096` for parallel physics.
The renderer and reported readings show world zero.

Newton handles gravity, the guide, viscous rolling resistance and bumper contact. The [shared eddy-current mechanism](../../../src/litchisim/engine/backend/custom/eddy_current.py) computes force from the actual slide position, speed and overlap with the pole footprint. This is a reduced low-speed model with a configurable coefficient. Wheel rotation, lateral derailment, package motion inside the tote and electromagnetic field distribution are outside its scope. Geometry is included in the task directory.

The physical comparison follows experiments on magnetic damping of inclined gliders. [Air-track experiment](https://arxiv.org/abs/physics/0702062)

## Solver scope

The [eddy brake](../../../src/litchisim/engine/backend/custom/eddy_current_batch.py)
maps fin overlap, damping and relative velocity to force. It can be checked without
a tote by reversing the velocity at fixed overlap. The force should reverse, vanish
at rest and dissipate mechanical energy.

## Robot release

A torque-limited Panda raises a gate mounted on the end tool. Native contact
blocks the load until the shoe clears the nose. The box remains on its
single guide and never receives a commanded displacement. Set
`release.withdraw=false` to hold it at the top, or keep the normal release
and set `brake.damping_Ns_m=0` for the unbraked approach.

The gate is attached at startup. Contacts are scoped to the gate and the
load, plus the nose and end bumper. Roller markings follow track travel
under a no-slip assumption. The warehouse furniture is visual geometry.
The shared brake law is the same as in the pendulum task.

## Load a separate parcel and slide the gate

    python -m demos.warehouse.tote_braking.run --config configs/tote_loading.yaml --headless
    python -m demos.warehouse.tote_braking.render_ovrtx --config configs/tote_loading.yaml --out "$RUN_ROOT/loading"

This preset equips a seven-axis effort-controlled Panda with a Wuji2
hand. A separate 120 g free parcel rests on the shelf. The fingers
close around its handle, lift it onto a guided cart and release it.
The same hand laterally displaces the stop by contact. Gravity drives
the cart and the shared brake dissipates energy. The preset checks
pickup, loading before departure, stop contact, arrival and parcel
retention. Use `release.withdraw=false` for a blocked track and
`brake.damping_Ns_m=0` for a coasting comparison. The linear guide,
stop slide and initially fixed shelf are mechanical boundary conditions.
