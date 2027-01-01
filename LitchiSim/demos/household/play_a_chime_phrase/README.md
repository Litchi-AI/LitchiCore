# Play a chime phrase

Use a mallet to play C6, E6 and G6 on a tabletop glockenspiel. The performer in the reference film lifts the mallets off the bars after impact and moves between notes. This short phrase uses the single wooden mallet and compact instrument form shown in Suzuki’s catalogue. The three-note score and instrument dimensions are specific to this simulation. [Performance footage by Kaboompics](https://www.pexels.com/video/a-person-playing-a-xylophone-7313658/) · [Suzuki glockenspiel catalogue](https://www.suzuki-music.co.jp/app/uploads/glocken_catalogue0914.pdf)

```sh
litchisim run play-a-chime-phrase --headless
litchisim run play-a-chime-phrase --headless --set chime.strike_clearance_m=0.075
litchisim demo render play-a-chime-phrase --out outputs/chime
```

The articulated right hand grips a free 12 mm shaft, raises the head, strikes each bar and rebounds. Finger friction includes torsional resistance over the finite pad contact. The instrument rests on the existing wood table. Each bar has a compliant vertical seat with felt supports shown at the first mode’s nodal positions. Eight steel bars have distinct lengths. The shared Timoshenko beam stiffness and a distributed mass model give each free bar’s first three bending frequencies and shapes.

The renderer takes impact times, normal impulses and strike locations from the completed contact solve. It projects the impulses onto the bar modes, applies fitted loss and radiation gains and adds a synchronized 44.1 kHz mono soundtrack. These gains approximate the instrument’s sound. The mallet and seat dynamics use the native timestep and the high-frequency elastic response is evaluated separately in audio time.

Success requires three distinct impacts in score order and a sustained final clearance with the mallet retained. Increasing `chime.strike_clearance_m` makes the mallet pass above the keys and produces silence. `chime.instrument_shift_m` moves the whole instrument laterally in metres.

## Rendering and replay

The default OVRTX view shows the pickup and then looks across the bars.
The percussion room, surface finishes and focus changes are a USD layer
over the recorded poses. Procedural maps are written under the render output.
Use `--source-camera` for the original evaluation framing.

To reuse the solve, pass the output directory containing `bundle/` and
`measurements.json`. Each render needs an empty destination. Use `--png`
to keep the frames or `--stills` with zero-based indices for a silent
selection in the requested order under `render/rgb/`.

```sh
litchisim demo render play-a-chime-phrase --record outputs/chime --out outputs/chime_hd --width 1920 --height 1080
```

The default recording samples at 25 Hz. Its nearest visible poses can
retain a small gap even when the 1 ms solve registers a strike. The
sound follows the measured onset between frames.

## CUDA execution

`ChimeBatch` uses `backend.cuda_hand.HandSequence` to accumulate solved
normal impulse and strike position per bar and per world. The existing
`custom.beam` mode calculation and offline sound synthesis use the
recorded strike data. The single-precision contact solve can change
impulse and tone even when the note sequence is identical. Audio and
video capture observe world zero.

Set `sim.num_envs` for independent CUDA worlds. Run
`python -m benchmarks.check_hand_fixtures chime` for the isolation check.

## Solver scope

[Free bending modes](../../../src/litchisim/engine/backend/custom/beam.py) predict
frequencies and mass-normalized shapes from beam geometry, stiffness and mass. Check
orthogonality and the free-bar frequencies without a mallet strike. This prediction
is distinct from the static deflection computed with the same beam stiffness.

## Wrist support and sound

A torque-limited seven-axis Panda carries the Wuji2 hand. The mallet
starts in a two-point cradle. Finger closure lifts the shaft by contact
and the head remains free through the entire phrase. Set `chime.grip=0`
to leave the fingers open. The controller measures tool orientation and
adjusts subsequent wrist goals.
Run the demo renderer to mux the mono signal generated from measured
contacts. Playback may require enabling sound in the browser.
