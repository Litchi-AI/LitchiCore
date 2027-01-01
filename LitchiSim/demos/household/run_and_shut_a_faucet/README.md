# Run and shut a faucet

[Watch the film](../../../media/demos/run-and-shut-a-faucet.mp4) ? [Default configuration](../../../configs/run_and_shut_a_faucet.yaml)

A hand turns the left lever on a kitchen sink, withdraws while water runs, then returns to the same lever and shuts it. The reference shows the opening stroke and running water around 5.6–16.6 s, and the return and shutoff around 32–55 s. The simulation shortens the wait and reconstructs the fixture dimensions. [A Person Turning the Faucet On and Off, Pexels](https://www.pexels.com/video/a-person-turning-the-faucet-on-and-off-4061892/)

## Run the task

Fetch the Wuji hand with `litchisim demo assets run-and-shut-a-faucet --fetch`.
Use `litchisim run run-and-shut-a-faucet --headless` to check the contact
controller and the valve. For the aerated water replay, choose a fresh output
directory and prepare the [OVRTX environment](../../../README.md#render-a-demo) on an RTX GPU. On a shared machine, expose one available card to the worker. The example selects GPU 0.

```sh
OUT=$(mktemp -d)
CUDA_VISIBLE_DEVICES=0 uv run --locked litchisim demo render run-and-shut-a-faucet \
  --out "$OUT" --device cuda:0 --python "$PWD/.venv-ovrtx/bin/python"
```

The film shows the recorded hand, tap and water in a render-only kitchen. Its
tiles, counter, props and texture maps are generated for each run, and the maps
are written to `$OUT/maps`. Use `--reference` for the plain studio and framing of
the reference comparison. For a clean 1080p master, render at `--width 3840
--height 2160` and scale the video down. Keep the default 32 samples: at higher
counts some water frames never finish accumulating.

Use `--detail` for a close view of the basin. Use `--no-scattering` to hide
the visible bubble packets while retaining their transport. Use `--device
cuda:INDEX` to select the GPU and `--python` for a separate OVRTX worker
interpreter. The normal view includes the hand, handle, spout and drain.

## Solver scope

The [valve law](outlet.py) predicts flow from pressure drop, area, discharge
coefficient, density and line resistance. At a fixed pressure, close the aperture to
check zero flow, then reopen it and check the pressure balance. The line uses shared
tube resistance. The CUDA [controller](gpu.py) tracks the mass of parcels in flight and
at the drain. Its fixed spout carries the jet thrust. The hinged lever
receives the opposing finger forces. The particle replay is outside the default solver count.

## What the replay measures

Newton's SolverMuJoCo solves the passive lever, travel limits and opposed finger contacts.
`DexterousHand` regrips at the observed angle. The shared [`hydraulics`](../../../src/litchisim/engine/backend/custom/hydraulics.py)
module supplies the tube resistance. The [controller](gpu.py) combines it with the measured valve opening to determine the
discharge. The default `faucet.supply_pressure_pa` is 93000 Pa. The aerator
uses its full-open rating at 145000 Pa to determine the wetted area and
entrained gas. Reducing `faucet.closing_fraction` leaves the valve open.

The headless check uses ballistic flight to a horizontal drain plane.
A parcel keeps its launch velocity and volume when the lever shuts.
The display reconstructs the active parcels at each camera sample. Its `measurements.json` values during rendering describe the
hand, valve and reference flight. Use `runoff.json` for the rendered water
budget, wall contacts and drain crossings at each camera frame.

The renderer records a fresh rigid episode and samples its discharge at
each controller step. It swivels the outlet by 47 degrees and distributes
equal-volume particles over the aerator disk. The shared [Warp SPH kernels](../../../src/litchisim/engine/backend/sph.py)
advance density, pressure, viscosity and velocity. The local kernels add
cohesion, slip on the elliptical enamel profile and an open circular drain.
Water leaves the basin only on crossing the drain. Carrier particles are
compacted at frame boundaries. Wall friction and wetting are approximations.

Gas packets travel with the jet. After impact, each packet rises relative to
its water carrier and vents as it loses liquid support near the surface.
The surface renderer reconstructs the jet, shallow sheet and free droplets.
The kitchen film splits the gas volume of each visible packet into small
bubbles, and draws the sheet 0.3 mm above the enamel so that refraction
resolves it. `--reference` uses two scattering proxies per packet. Both only
approximate the appearance of entrained air. The model omits gas pressure
feedback, coalescence and dissolution. The replay does not feed water forces
back into the hand.

## Batch control

Set `sim.num_envs` before building the scene. The resulting
`setup.runtime_backend.gpu` exposes float64 `pressure` in Pa,
`fraction` for the regrasp command, `state` for the measured loads
and dose, and `rigid.data` for the articulated hand and cartridge.
Enable `external` per world to supply `actions` with wrist anchor xyz
in metres, yaw in radians and the grip fraction. Keep these arrays
on the same CUDA stream. Call `step()` once per millisecond and use
`reset(mask)` with a device bool per world. Inputs persist across reset.

Run `python -m benchmarks.check_online_flow faucet --num-envs 3 --perturb --steps 0`
for ordinary operation, zero supply pressure and missed regrasp.
