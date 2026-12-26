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

Use `--detail` for a close view of the basin. Use `--no-scattering` to hide
the visible bubble packets while retaining their transport. Use `--device
cuda:INDEX` to select the GPU and `--python` for a separate OVRTX worker
interpreter. The normal view includes the hand, handle, spout and drain.

## Solver scope

The [valve law](outlet.py) predicts flow from pressure drop, area, discharge
coefficient, density and line resistance. At a fixed pressure, close the aperture to
check zero flow, then reopen it and check the pressure balance. The line uses shared
tube resistance. The local `FreeJet` fall and drain tests track this outlet's water
budget. The particle replay is outside the default solver count.

## What the replay measures

Newton's SolverMuJoCo solves the passive lever, travel limits and opposed finger contacts.
`DexterousHand` regrips at the observed angle. The shared [`hydraulics`](../../../src/litchisim/engine/backend/custom/hydraulics.py)
module supplies the tube resistance. The [outlet](outlet.py) combines it with the valve opening to determine the
discharge. The default `faucet.supply_pressure_pa` is 93000 Pa. The aerator
uses its full-open rating at 145000 Pa to determine the wetted area and
entrained gas. Reducing `faucet.closing_fraction` leaves the valve open.

The fast headless check uses `FreeJet` for the flight time to a horizontal
outlet plane. Its `measurements.json` values during rendering describe the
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
Two small scattering proxies per visible packet approximate the appearance
of entrained air. The model omits gas pressure feedback, coalescence and
dissolution. The replay does not feed water forces back into the hand.
