# Demos

Each entry matches one film in the [gallery](../gallery/README.md), in the same order.
Select **Watch** for the recording, the task title for instructions or **YAML** for the default configuration.
Open `gallery/index.html` from a clone to copy the exact run commands for a film.

Use `litchisim demo list` to browse the CLI, `litchisim demo show NAME` to inspect
the entry and `litchisim demo assets NAME --fetch` to fetch the inputs.
Most scenes accept `litchisim run NAME --headless`. Recording workflows take
`--record DIRECTORY`. Granular bag takes `--headless --out DIRECTORY`.
For alternate scene presets, pass `--config PATH` to the same command.

[Getting started](../README.md#getting-started) · [Rendering](../README.md#render-a-demo) · [Contributing](../CONTRIBUTING.md)

<!-- BEGIN DEMO INDEX -->

[Dexterity](#dexterity) · [Flexible materials](#flexible-materials) · [Flow and heat](#flow-and-heat) · [Cutting and peeling](#cutting-and-peeling) · [Tools and surfaces](#tools-and-surfaces) · [Whole-body motion](#whole-body-motion)

## Dexterity

| Task guide | CLI name | Configuration | Film |
| --- | --- | --- | --- |
| [Two-handed padlock](industrial/padlock/README.md) | `padlock` | [YAML](../demos/industrial/padlock/config.yaml) | [Watch](../media/demos/two-handed-padlock.mp4) |
| [Bulb installation](household/bulb_installation/README.md) | `bulb-installation` | [YAML](../demos/household/bulb_installation/config.yaml) | [Watch](../media/demos/bulb-installation.mp4) |
| [Install remote batteries](household/remote_battery/README.md) | `remote-battery` | [YAML](../configs/remote_battery.yaml) | [Watch](../media/demos/install-remote-batteries.mp4) |
| [Yarn unpacking](household/yarn_unpacking/README.md) | `yarn-unpacking` | [YAML](../demos/household/yarn_unpacking/config.yaml) | [Watch](../media/demos/yarn-unpacking.mp4) |
| [TV Service](industrial/tv_service/README.md) | `tv-service` | [YAML](../demos/industrial/tv_service/config.yaml) | [Watch](../media/demos/tv-service.mp4) |
| [Pick up a sheet of paper](household/pick_up_a_sheet_of_paper/README.md) | `pick-up-a-sheet-of-paper` | [YAML](../configs/pick_up_a_sheet_of_paper.yaml) | [Watch](../media/demos/pick-up-a-sheet-of-paper.mp4) |
| [Tear open a courier bag](household/courier_bag/README.md) | `courier-bag` | [YAML](../configs/courier_bag.yaml) | [Watch](../media/demos/tear-open-a-courier-bag.mp4) |
| [Cherry tomato picking](food/cherry_tomato_pick/README.md) | `cherry-tomato-pick` | [YAML](../configs/cherry_tomato_pick.yaml) | [Watch](../media/demos/cherry-tomato-picking.mp4) |
| [Bottle opening](household/bottle_opening/README.md) | `bottle-opening` | [YAML](../configs/bottle_opening.yaml) | [Watch](../media/demos/bottle-opening.mp4) |
| [Cable pickup](warehouse/der_bin_pick/README.md) | `der-bin-pick` | [YAML](../configs/der_bin_pick.yaml) | [Watch](../media/demos/cable-pickup.mp4) |
| [Launch a pullback car](household/launch_a_pullback_car/README.md) | `launch-a-pullback-car` | [YAML](../configs/launch_a_pullback_car.yaml) | [Watch](../media/demos/launch-a-pullback-car.mp4) |
| [Sink the ten ball](household/pool_shot/README.md) | `pool-shot` | [YAML](../configs/pool_shot.yaml) | [Watch](../media/demos/sink-the-ten-ball.mp4) |
| [Newton's cradle](household/newtons_cradle/README.md) | `newtons-cradle` | [YAML](../configs/newtons_cradle.yaml) | [Watch](../media/demos/newtons-cradle.mp4) |
| [Flip a water bottle](household/bottle_flip/README.md) | `bottle-flip` | [YAML](../configs/bottle_flip.yaml) | [Watch](../media/demos/flip-a-water-bottle.mp4) |
| [Tabletop basketball](household/tabletop_basketball/README.md) | `tabletop-basketball` | [YAML](../configs/tabletop_basketball.yaml) | [Watch](../media/demos/tabletop-basketball.mp4) |
| [Make pop-up toast](food/make_pop_up_toast/README.md) | `make-pop-up-toast` | [YAML](../configs/make_pop_up_toast.yaml) | [Watch](../media/demos/make-pop-up-toast.mp4) |
| [Repot a houseplant](household/repot_a_houseplant/README.md) | `repot-a-houseplant` | [YAML](../configs/repot_a_houseplant.yaml) | [Watch](../media/demos/repot-a-houseplant.mp4) |
| [Arrange roses](household/flower_arranging/README.md) | `flower-arranging` | [YAML](../configs/flower_arranging.yaml) | [Watch](../media/demos/arrange-roses.mp4) |

## Flexible materials

| Task guide | CLI name | Configuration | Film |
| --- | --- | --- | --- |
| [Marker unbundling](household/marker_unbundling/README.md) | `marker-unbundling` | [YAML](../configs/marker_unbundling.yaml) | [Watch](../media/demos/marker-unbundling.mp4) |
| [Shoelace knot](household/shoelace_knot/README.md) | `shoelace-knot` | [YAML](../demos/household/shoelace_knot/config.yaml) | [Watch](../media/demos/shoelace-knot.mp4) |
| [Garment Folding](special/garment_folding/README.md) | `garment-folding` | [YAML](../demos/special/garment_folding/config.yaml) | [Watch](../media/demos/garment-folding.mp4) |
| [Carton Knot](industrial/carton_knot/README.md) | `carton-knot` | [YAML](../demos/industrial/carton_knot/config.yaml) | [Watch](../media/demos/carton-knot.mp4) |
| [Dough shaping](food/dough_shaping/README.md) | `dough-shaping` | [YAML](../demos/food/dough_shaping/config.yaml) | [Watch](../media/demos/dough-shaping.mp4) |
| [Noodle pulling](food/noodle_pulling/README.md) | `noodle-pulling` | [YAML](../configs/noodle_pulling.yaml) | [Watch](../media/demos/noodle-pulling.mp4) |
| [Hang a hand towel](household/hang_a_hand_towel/README.md) | `hang-a-hand-towel` | [YAML](../configs/hang_a_hand_towel.yaml) | [Watch](../media/demos/hang-a-hand-towel.mp4) |
| [Balloon inflation](household/balloon_pump/README.md) | `balloon-pump` | [YAML](../configs/balloon_pump_contact.yaml) | [Watch](../media/demos/balloon-inflation.mp4) |
| [Plastic bag](household/plastic_bag/README.md) | `plastic-bag` | [YAML](../configs/plastic_bag.yaml) | [Watch](../media/demos/plastic-bag.mp4) |
| [Zip-tie rod bundling](industrial/rod_zip_tie/README.md) | `rod-zip-tie` | [YAML](../configs/rod_zip_tie.yaml) | [Watch](../media/demos/zip-tie-rod-bundling.mp4) |
| [Trash-bag drawstring cinching](laboratory/trash_bag/README.md) | `trash-bag` | [YAML](../configs/trash_bag.yaml) | [Watch](../media/demos/trash-bag-drawstring-cinching.mp4) |

## Flow and heat

| Task guide | CLI name | Configuration | Film |
| --- | --- | --- | --- |
| [Toothpaste](household/toothpaste/README.md) | `toothpaste` | [YAML](../configs/toothpaste.yaml) | [Watch](../media/demos/toothpaste.mp4) |
| [Run and shut a faucet](household/run_and_shut_a_faucet/README.md) | `run-and-shut-a-faucet` | [YAML](../configs/run_and_shut_a_faucet.yaml) | [Watch](../media/demos/run-and-shut-a-faucet.mp4) |
| [Juice box straw](food/juice_box_straw/README.md) | `juice-box-straw` | [YAML](../demos/food/juice_box_straw/config.yaml) | [Watch](../media/demos/juice-box-straw.mp4) |
| [Yolk separation](food/yolk_separation/README.md) | `yolk-separation` | [YAML](../demos/food/yolk_separation/config.yaml) | [Watch](../media/demos/yolk-separation.mp4) |
| [Cake piping](food/cake_piping/README.md) | `cake-piping` | [YAML](../demos/food/cake_piping/config.yaml) | [Watch](../media/demos/cake-piping.mp4) |
| [Lemon tea](food/lemon_tea/README.md) | `lemon-tea` | [YAML](../demos/food/lemon_tea/config.yaml) | [Watch](../media/demos/lemon-tea.mp4) |
| [Ice scooping](food/ice_scooping/README.md) | `ice-scooping` | [YAML](../demos/food/ice_scooping/config.yaml) | [Watch](../media/demos/ice-scooping.mp4) |
| [Ingredient rinsing](food/ingredient_rinsing/README.md) | `ingredient-rinsing` | [YAML](../demos/food/ingredient_rinsing/config.yaml) | [Watch](../media/demos/ingredient-rinsing.mp4) |
| [Refill a small soap bottle](household/refill_a_soap_bottle/README.md) | `refill-a-soap-bottle` | [YAML](../configs/refill_a_soap_bottle.yaml) | [Watch](../media/demos/refill-a-small-soap-bottle.mp4) |
| [Scoop ice cream from a tray](food/scoop_ice_cream_hardware/README.md) | `scoop-ice-cream-hardware` | [YAML](../configs/scoop_ice_cream_hardware.yaml) | [Watch](../media/demos/scoop-ice-cream-from-a-tray.mp4) |
| [Dispense soft serve](food/dispense_soft_serve/README.md) | `dispense-soft-serve` | [YAML](../configs/dispense_soft_serve.yaml) | [Watch](../media/demos/dispense-soft-serve.mp4) |
| [Dropper](laboratory/pipette_transfer/README.md) | `pipette-transfer` | [YAML](../configs/pipette_transfer_pair.yaml) | [Watch](../media/demos/dropper.mp4) |
| [Tea brewing](food/tea/README.md) | `tea` | [YAML](../configs/tea.yaml) | [Watch](../media/demos/tea-brewing.mp4) |
| [Water pouring](food/newton_mpm_pour/README.md) | `newton-mpm-pour` | [YAML](../configs/newton_mpm_pour_split.yaml) | [Watch](../media/demos/water-pouring.mp4) |
| [Granular bag filling](laboratory/granular_bag/README.md) | `granular-bag` | [YAML](../demos/laboratory/granular_bag/config_mpm_vbd.yaml) | [Watch](../media/demos/granular-bag-filling.mp4) |
| [Scoop ice cream](food/scoop_ice_cream/README.md) | `scoop-ice-cream` | [YAML](../configs/scoop_ice_cream.yaml) | [Watch](../media/demos/scoop-ice-cream.mp4) |
| [Thermal partial pour](laboratory/thermal_partial_pour/README.md) | `thermal-partial-pour` | [YAML](../configs/thermal_partial_pour_stirred.yaml) | [Watch](../media/demos/thermal-partial-pour.mp4) |
| [Soak and wring a sponge](household/wring_sponge/README.md) | `wring-sponge` | [YAML](../configs/wring_sponge.yaml) | [Watch](../media/demos/soak-and-wring-a-sponge.mp4) |

## Cutting and peeling

| Task guide | CLI name | Configuration | Film |
| --- | --- | --- | --- |
| [Apple peeling](food/apple_peeling/README.md) | `apple-peeling` | [YAML](../demos/food/apple_peeling/config.yaml) | [Watch](../media/demos/apple-peeling.mp4) |
| [Lime Slicing](food/lime_slicing/README.md) | `lime-slicing` | [YAML](../demos/food/lime_slicing/config.yaml) | [Watch](../media/demos/lime-slicing.mp4) |
| [Lime Peeling](food/lime_peeling/README.md) | `lime-peeling` | [YAML](../demos/food/lime_peeling/config.yaml) | [Watch](../media/demos/lime-peeling.mp4) |
| [Lychee peeling](food/lychee/README.md) | `lychee` | [YAML](../configs/lychee.yaml) | [Watch](../media/demos/lychee-peeling.mp4) |
| [Cut and transfer meat](food/meat_transfer/README.md) | `meat-transfer` | [YAML](../demos/food/meat_transfer/config.yaml) | [Watch](../media/demos/cut-and-transfer-meat.mp4) |
| [Banana peeling](food/banana/README.md) | `banana` | [YAML](../configs/banana.yaml) | [Watch](../media/demos/banana-peeling.mp4) |
| [Wax-apple cutting](food/wax_apple_cut/README.md) | `wax-apple-cut` | [YAML](../configs/wax_apple_cut.yaml) | [Watch](../media/demos/wax-apple-cutting.mp4) |
| [Scissors cutting](industrial/scissors_cutting/README.md) | `scissors-cutting` | [YAML](../configs/scissors_cutting.yaml) | [Watch](../media/demos/scissors-cutting.mp4) |
| [Insole trimming](industrial/insole_trimming/README.md) | `insole-trimming` | [YAML](../configs/insole_trimming.yaml) | [Watch](../media/demos/insole-trimming.mp4) |
| [Noodle shaving](food/noodle_shaving/README.md) | `noodle-shaving` | [YAML](../configs/noodle_shaving.yaml) | [Watch](../media/demos/noodle-shaving.mp4) |
| [Meat cutting](food/meat_cutting/README.md) | `meat-cutting` | [YAML](../configs/meat_cutting.yaml) | [Watch](../media/demos/meat-cutting.mp4) |

## Tools and surfaces

| Task guide | CLI name | Configuration | Film |
| --- | --- | --- | --- |
| [Watercolor Painting](household/watercolor/README.md) | `watercolor` | [YAML](../configs/watercolor.yaml) | [Watch](../media/demos/watercolor-painting.mp4) |
| [Bead sweeping](household/bead_sweeping/README.md) | `bead-sweeping` | [YAML](../configs/bead_sweeping.yaml) | [Watch](../media/demos/bead-sweeping.mp4) |
| [Sand raking](household/sand_raking/README.md) | `sand-raking` | [YAML](../demos/household/sand_raking/config.yaml) | [Watch](../media/demos/sand-raking.mp4) |
| [Transfer a stamp from pad to paper](household/stamp_transfer/README.md) | `stamp-transfer` | [YAML](../demos/household/stamp_transfer/config.yaml) | [Watch](../media/demos/transfer-a-stamp-from-pad-to-paper.mp4) |
| [Shovel snow](household/shovel_snow/README.md) | `shovel-snow` | [YAML](../configs/shovel_snow.yaml) | [Watch](../media/demos/shovel-snow.mp4) |
| [Glue two boards](industrial/glue_two_boards/README.md) | `glue-two-boards` | [YAML](../configs/glue_two_boards.yaml) | [Watch](../media/demos/glue-two-boards.mp4) |
| [Chalkboard wiping](laboratory/board_wipe/README.md) | `board-wipe` | [YAML](../configs/board_wipe.yaml) | [Watch](../media/demos/chalkboard-wiping.mp4) |
| [Roll lint off a sleeve](household/roll_lint_off_a_sleeve/README.md) | `roll-lint-off-a-sleeve` | [YAML](../configs/roll_lint_off_a_sleeve.yaml) | [Watch](../media/demos/roll-lint-off-a-sleeve.mp4) |
| [Whiteboard wiping](laboratory/board_wipe_whiteboard/README.md) | `board-wipe-whiteboard` | [YAML](../configs/board_wipe_whiteboard.yaml) | [Watch](../media/demos/whiteboard-wiping.mp4) |
| [Nail hammering](industrial/hammer_nail/README.md) | `hammer-nail` | [YAML](../configs/hammer_nail.yaml) | [Watch](../media/demos/nail-hammering.mp4) |
| [Drive and pull a nail](industrial/drive_nail/README.md) | `drive-nail` | [YAML](../configs/drive_nail.yaml) | [Watch](../media/demos/drive-and-pull-a-nail.mp4) |
| [Break a piggy bank](household/piggy_bank/README.md) | `piggy-bank` | [YAML](../configs/piggy_bank.yaml) | [Watch](../media/demos/break-a-piggy-bank.mp4) |
| [Pull a nail with a claw hammer](industrial/pull_nail/README.md) | `pull-nail` | [YAML](../configs/pull_nail.yaml) | [Watch](../media/demos/pull-a-nail-with-a-claw-hammer.mp4) |
| [Screwdriver](industrial/power_screwdriver/README.md) | `power-screwdriver` | [YAML](../configs/power_screwdriver.yaml) | [Watch](../media/demos/screwdriver.mp4) |
| [Nut threading](industrial/screw_nut/README.md) | `screw-nut` | [YAML](../configs/screw_nut.yaml) | [Watch](../media/demos/nut-threading.mp4) |
| [Press a pot of coffee](food/press_a_pot_of_coffee/README.md) | `press-a-pot-of-coffee` | [YAML](../configs/press_a_pot_of_coffee.yaml) | [Watch](../media/demos/press-a-pot-of-coffee.mp4) |
| [Mopping](household/mopping/README.md) | `mopping` | [YAML](../configs/mopping.yaml) | [Watch](../media/demos/mopping.mp4) |
| [Flip three pancakes](food/flip_a_pancake/README.md) | `flip-a-pancake` | [YAML](../configs/flip_a_pancake.yaml) | [Watch](../media/demos/flip-three-pancakes.mp4) |
| [Make jianbing](food/jianbing/README.md) | `jianbing` | [YAML](../configs/jianbing.yaml) | [Watch](../media/demos/make-jianbing.mp4) |
| [Punch a filing sheet](household/punch_a_filing_sheet/README.md) | `punch-a-filing-sheet` | [YAML](../configs/punch_a_filing_sheet.yaml) | [Watch](../media/demos/punch-a-filing-sheet.mp4) |
| [Play a chime phrase](household/play_a_chime_phrase/README.md) | `play-a-chime-phrase` | [YAML](../configs/play_a_chime_phrase.yaml) | [Watch](../media/demos/play-a-chime-phrase.mp4) |
| [Play a digital piano](household/piano/README.md) | `piano` | [YAML](../configs/piano.yaml) | [Watch](../media/demos/play-a-digital-piano.mp4) |
| [Measure and mark a board](industrial/measure_board/README.md) | `measure-board` | [YAML](../configs/measure_board.yaml) | [Watch](../media/demos/measure-and-mark-a-board.mp4) |

## Whole-body motion

| Task guide | CLI name | Configuration | Film |
| --- | --- | --- | --- |
| [Parcel sorting](warehouse/put_wall/README.md) | `put-wall` | [YAML](../configs/put_wall.yaml) | [Watch](../media/demos/parcel-sorting.mp4) |
| [Move boxes by hand truck](warehouse/move_boxes_by_hand_truck/README.md) | `move-boxes-by-hand-truck` | [YAML](../configs/move_boxes_by_hand_truck.yaml) | [Watch](../media/demos/move-boxes-by-hand-truck.mp4) |
| [Digital human](special/digital_human/README.md) | `digital-human` | [YAML](../configs/digital_human.yaml) | [Watch](../media/demos/digital-human.mp4) |
| [Tote braking](warehouse/tote_braking/README.md) | `tote-braking` | [YAML](../configs/tote_loading.yaml) | [Watch](../media/demos/tote-braking.mp4) |

<!-- END DEMO INDEX -->

## Local prototypes

Place temporary or unclassified demos in `demos/tmp/<name>/`. The entire
`demos/tmp/` tree is ignored by Git, including assets and configuration.
Provide `scene.py`, `run.py` and a local `config.yaml`. Add a local entry to
the `demos` mapping in `data/asset_manifest.json`, keyed by the module name.
Use `{"groups": []}` for a prototype without versioned assets. The registry
then lists it under the `tmp` category with its normal short CLI name.

```bash
uv run litchisim demo show <name>
uv run litchisim run <name> --frontend headless
```

A local `config.yaml` takes precedence for a `tmp` demo; the existing
`configs/<name>.yaml` remains a fallback. Names must be unique across all
categories, including local prototypes. No `tmp/__init__.py` is needed.

When the task matures, move its code into the matching demo category and
`config.yaml` to `configs/<name>.yaml`. Put its artwork in `data/runtime/<pack>/`
and register its dependencies in `data/asset_manifest.json`.
Update Python imports and asset paths for the new location before committing.
Do not force-add the prototype directory. In an integrated Harness checkout,
this directory is `litchisim/demos/tmp/`; simulator code stays in the submodule.
