# Courier bag: bundled shot data and fonts

| File | Bytes | What it is |
| --- | ---: | --- |
| `record_q2.npz` | 11,830,111 | The approved physics shot (task A5, run q2): film, T-shirt, tie damage, contacts, robot part poses per frame, 264 frames at 24 fps. `litchisim demo render courier-bag` renders it by default. |
| `record_q2.simulation.json` | 439 | That run's summary: 51/51 ties, 0 out of order. |
| `anim.npz` | 20,945,621 | The smooth kinematic animation the physics replays (task A4: `tools/animate.py --keyframes keyframes.json`, `--lift-up 0.04`, the default). It holds the joint tracks, hand postures and posed film. `configs/courier_bag.yaml` `shot.anim`. |
| `keyframes.json` | 7,966 | The approved tear keyframes (task K4) that `anim.npz` is built from. |
| `fonts/NotoSansCJK-Regular-subset.otf` | 65,540 | Noto Sans CJK Regular, subset (fontTools `pyftsubset`) to the 209 characters the bag print uses (`print_bag.py`, `props.py`). |
| `fonts/DejaVuSansMono.ttf` | 343,140 | DejaVu Sans Mono (Debian `fonts-dejavu-core`), the writing on the sheet of `household/pick_up_a_sheet_of_paper`. |

Font licenses:

- Noto Sans CJK: © 2014-2021 Adobe (http://www.adobe.com/), SIL Open Font License 1.1 (`fonts/LICENSE-OFL-1.1.txt`).
  The reserved font name is "Source", which this subset does not use.
- DejaVu fonts: the Bitstream Vera license plus DejaVu's public-domain changes (`fonts/LICENSE-DejaVu.txt`).

Rebuild the animation with `python -m demos.household.courier_bag.tools.animate --keyframes
data/runtime/courier_bag/keyframes.json --out DIR --no-render`. A new physics record comes from
`litchisim run courier-bag --headless`, which writes `outputs/courier_bag/latest/record.npz`.
