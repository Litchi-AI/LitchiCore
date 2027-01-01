# Parcel sorting

One Unitree G1 sorts two flexible polyethylene mailers and two rigid corrugated
cartons across an infeed cabinet,
an overhead barcode reader and a separate destination cabinet. The infeed and
destination standing positions are about 1.52 m apart. The G1 takes foot-pinned
lateral steps between stations and uses the installed Wuji Hand 2 Beta2 models.
For mailers, the pronated right hand approaches the leading seal from above.
For cartons, the wider grip approaches the leading edge horizontally and the
thumb and index oppose the lower and upper cardboard faces.
The right arm follows smooth Cartesian waypoints solved within the G1 joint
limits. The fingertip posture is fitted to all four settled pouch envelopes.

The workstation uses unnumbered bins. Only the parcels carry printed labels
for the reader. Reserve storage behind the station is visual scenery and
does not participate in contact or routing.

The polyethylene sleeves fit around folded textile loads. The loose mouth,
tail and side flaps have their own compliant joints. A folded garment has
separate masses with coupled longitudinal slip and compliant travel limits
that approximate the support of the enclosing sleeve. Gravity, acceleration
and contact affect the relative motion. The closed MuJoCo flex mesh transfers
fingertip and fixture loads into the film articulations. Its live vertices
drive the barcode geometry and the translucent OVRTX film, with the textile
mesh sampled separately. The corrugated cartons are rigid MuJoCo bodies with
box contact geometry, printed shipping labels and taped top seams.

Closure checks both fingertip gaps before enabling the attachment at the measured
grasp pose. The free portion of a mailer can move when it is held by the seal.
The wrist pitches the deforming label up at the reader. A carton stays level at
the reader and the thumb opens before release. The released parcels settle
against the destination shelf. The mailer fill is represented by distributed
mass with elastic support.

The locomotion is joint-limited kinematic stepping with a planted support foot.
Bending describes the response of a filled pouch. The barcode reader checks
the solved label position and orientation and returns its simulated identity
after a continuous dwell.

## Solver scope

Newton's SolverMuJoCo advances the cartons and articulated pouches on CUDA.
The film and station fixtures each have a 2.5 mm contact margin and a
3 ms contact time constant to support the flexible packages during pickup.
The verifier measures penetration from raw signed contact distances.

[`ParcelWorld.close`](parcels.py) checks the two fingertip gaps and enables an
engine weld. This is a grasp approximation specific to the task. The gap checks and
weld switch do not predict an independent grip force.

## Run

Fetch the versioned G1 and Wuji Hand 2 Beta2 packs through the common asset command. The default configuration uses repository-relative model paths.

```bash
uv run --locked litchisim demo assets put-wall --fetch
uv run --locked litchisim run put-wall --headless
```

`configs/put_wall.yaml` selects the feed order seed, scan dwell, pouch kinds
and destinations. The free hand is kept beside the torso. The clearance
check uses both arms and hands and includes visible panels, cabinet bases,
worktop edges and shelf trim. It requires a 3 mm gap against conservative
station envelopes. Acceptance also checks support-foot tracking, fingertip
approach, parcel contacts and final parcel bounds in each slot.

## Render

Use a fresh output directory. Capture records the checked MuJoCo poses,
closed film mesh and camera views as time-sampled USD, plus a verification receipt.
It also writes `trajectory.npz` at the simulator rate. The arrays
`time_s`, `joint_names`, `joint_pos_rad`, `root_xyz_wxyz` and
`right_wrist_xyz_wxyz` describe the sampled robot motion. Joint positions
contain the 29 body joints and the 20 joints of each Wuji hand. The archive
also records phase, held package, packaging form, sampled centers and relative
slip of the garments, active destination and scan events.

```bash
uv run --locked litchisim demo render put-wall --out outputs/put_wall/new-run --capture-only
uv run --locked litchisim demo render put-wall --out outputs/put_wall/new-run \
  --render-only --python /path/to/ovrtx-venv/bin/python --view Review
```

A render-only USD layer in `<out>/station/` supplies warehouse lighting, scanner
fittings, procedural surface maps and the Review shot sequence. It reuses the
recording across frame ranges. Keep the capture and its textures together.
The individually named views retain their recorded camera transforms.

Use `--width 1920 --samples 48` for a high-sample 1080p render. The default
32 samples per pixel allow OVRTX to converge in one submission on animated
geometry. If accumulation stalls at higher settings after a camera cut,
start the next range at the first missing frame with a fresh `--render-out`.

`Review` selects cameras by task phase. `Overview`, `Infeed`, `Grip`,
`Reader`, `Rack` and `SortedBins` are also selectable. Use
`--frames START:END` for an inclusive frame range. See [source notes](SOURCE.md)
and the [OVRTX workflow](../../../README.md#render-a-demo).
