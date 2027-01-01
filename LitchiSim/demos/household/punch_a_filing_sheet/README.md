# Punch a filing sheet

Feed a sheet into a tabletop three-hole punch, press the lever, allow it to return, then withdraw the sheet. The operator video shows the desk setup, feed, press and finished paper at approximately 30–43 s. Bostitch also illustrates each hand position and the integral paper guide. [Operator demonstration](https://m.media-amazon.com/images/S/vse-vms-transcoding-artifact-us-east-1-prod/b1eb28d7-805d-4d24-9dbb-007da265ea49/default.vertical.jobtemplate.hls.m3u8) · [Bostitch illustrated instructions](https://bostitchoffice.com/articles/product-faq/how-to-use-a-3-hole-punch/)

```sh
litchisim run punch-a-filing-sheet --headless
litchisim run punch-a-filing-sheet --headless --set punch.press_depth_m=0
litchisim demo render punch-a-filing-sheet --out outputs/filing
```

The left fingertip slides a sheet resting partly on the desk and partly on the feed deck. The punch has a free base, nonslip underside, edge guide, rear stop, articulated lever, spring-loaded crosshead, three pins and a chip tray. The right hand transmits the load through the lever. Two torque-limited, seven-axis Panda arms carry Wuji2 hands. The arms use Jacobian-transpose wrist feedback. The controller reads the sheet pose and contact loads. It commands only the arms and fingers. The native capture uses the original wood texture. The presentation layer shades the same desk with procedural walnut.

Each registered cut site has an independently modeled paper disc joined to the surrounding stock by a passive compliant bond. A solved pin load and the out-of-plane displacement of the disc load each bond, so the discs can separate independently. Gravity and contact determine where each paper disc lands. The visible sheet mesh has actual openings where the discs were removed.

Acceptance checks the feed distance, all three separations under hand load, three independently loaded discs in the tray, withdrawal of the page and release of both hands. The shallow-press control feeds the paper but leaves all three discs attached. The lateral-offset and smaller-step runs repeat the whole operation.

The 0.48 mm sheet approximates stiff filing stock. Two sheet panels joined by a compliant transverse bend span the feed lip. A local rim must lie within 0.9 mm of the die before a loaded pin can separate it. Three registered failure sites model this cut. The model approximates compliance at those sites, with 1.3 mm extra clearance in its local collision patches. Sheet wrinkling, off-register tears and cutter wear are outside this model.

## Rendering and replay

The render command captures the default run and saves its verification report
in `measurements.json`. The presentation camera looks under the lever during
the press, then rises to follow the holes as the sheet comes out. The office
props and surface finishes exist only in the film. Generated maps stay beside
the exported animation in the chosen output directory.

Replay the same capture at 1080p or review the recorded evaluation camera.
Use a new, empty output directory for each view. Keep the capture and film
directories together when moving the USD layers.

```sh
litchisim demo render punch-a-filing-sheet --bundle outputs/filing/bundle --out outputs/filing-hd --width 1920 --height 1080
litchisim demo render punch-a-filing-sheet --bundle outputs/filing/bundle --out outputs/filing-eval --recorded-camera
```

Use `--frames 0 45 62 109 --png` for a four-pose check. Frame indices are
zero-based. Without a selection, every recorded pose plays at the capture
rate (25 fps by default). The output resolution leaves capture intrinsics
and sampling unchanged.

## Solver scope

The [GPU update](gpu.py) evaluates the shared bilinear opening law
[`_damage_value`](../../../src/litchisim/engine/backend/custom/fracture_shell.py)
for each bond. The three discs use one damage law. Their pin loads and release
checks belong to the punch.

## CUDA execution

`PunchBatch` couples `backend.cuda_hand.HandSequence` to
`custom.fracture_shell` opening damage. Each of the three welds
releases independently under load. The next step rebuilds constraints.
For single-precision contact, the longitudinal registration window is
0.20 mm from the target. Only the three prepared cut sites can detach.

Once the ram returns, the feed finger lifts and lands 18 mm farther
onto the paper to leave room for slip. A new contact load starts a
152 mm withdrawal target over 1.34 s. The hand lifts vertically while
still in contact once the last corner clears the front of the deck by
1 mm. Lateral retreat waits for unloading and 12 mm of wrist rise.
The sheet stays free to slide and rotate.

Each world reports the stage, the signed clearance of the rotated edge
along the feed axis and the loads on the paper and lever. Release time
resets on renewed hand contact or loss of any chip's tray contact.

Set `sim.num_envs` for independent CUDA worlds. Run
`python -m benchmarks.check_hand_fixtures punch` for the isolation check.
