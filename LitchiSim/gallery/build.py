"""Refresh the static gallery and GitHub indexes using standard-library demo discovery."""

import argparse
import html
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "gallery"
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

CATEGORIES = {
    "household": "Household",
    "food": "Food service",
    "laboratory": "Laboratory",
    "industrial": "Industrial",
    "warehouse": "Warehouse",
    "special": "Other",
}

# The README and the interactive player open with these approved films, in order.
FEATURED = (
    "pick-up-a-sheet-of-paper",
    "lime-slicing",
    "padlock",
    "cake-piping",
)

# The film and CLI indexes use the same sections and order.
FILMS = {
    "Dexterity": {
        "padlock": "One hand holds a loose padlock while the other guides a key into the cylinder, turns it and opens the shackle.",
        "bulb-installation": "One hand braces an adapter as the other turns the bulb in short strokes. The hands take the assembly to a test socket.",
        "remote-battery": "One hand steadies a remote while the other compresses the spring contacts to seat two AA cells, then slides the cover shut.",
        "yarn-unpacking": "Two hands lift pairs of skeins from a tote and release them on the desk.",
        "tv-service": "Both hands lay the television face down. One hand steadies the panel while the other drives a screw. Both hands lift it upright again.",
        "pick-up-a-sheet-of-paper": "Two fingertips slide the sheet to the desk edge. The thumb and index finger pinch the overhang and lift the paper clear.",
        "courier-bag": "One hand holds the parcel against the box. The other pulls the tab across the bag, breaking the perforations one by one.",
        "cherry-tomato-pick": "One hand steadies a cluster of twelve tomatoes while the other grasps and lifts one fruit free of its stem.",
        "bottle-opening": "A gripper twists the cap of a fixed bottle against the resistance of its tamper band.",
        "der-bin-pick": "A gripper closes on the connector of an orange lead and lifts the cable out of the tray.",
        "launch-a-pullback-car": "A hand rolls a toy car backwards to wind the drive, then releases it to run across the table.",
        "pool-shot": "One hand forms a bridge for the cue. The other plays a cut shot that sinks the ten ball and leaves the cue ball on the table.",
        "newtons-cradle": "A finger lifts one steel ball, then two in a second run. Watch how many swing out at the opposite end after each release.",
        "bottle-flip": "A hand pinches the cap of a partly filled bottle and swings it forward. The bottle turns once and lands upright.",
        "tabletop-basketball": "A finger releases a spring launcher at three different depths. The ball glances off the rim, bounces in, then drops cleanly through the net.",
        "make-pop-up-toast": "One hand lowers bread into the toaster. A finger pushes the lever down and the carriage springs back up after a delay.",
        "repot-a-houseplant": "One hand supports the plant as the other works loose soil around its roots.",
        "flower-arranging": "Two hands pass a cut rose between them and lower the stem into a vase. Leaves and petals bend as the blooms brush together.",
    },
    "Flexible materials": {
        "marker-unbundling": "One hand lifts two markers. The other stretches a rubber band over the caps, holds the recoiling loop and lets it fall onto the table.",
        "shoelace-knot": "One index finger hooks a lace through the crossing. The hands regrasp, pull the two ends apart and release the knot.",
        "garment-folding": "Two dexterous hands fold a long-sleeved shirt over an insert, carry it to the left and straighten the hem.",
        "carton-knot": "Two hands cross the ends of a cord twice, then pull them apart to tighten the knot around a stack of cardboard.",
        "dough-shaping": "The hands press a rolling pin into the dough and work it back and forth, leaving the dough flatter after each pass.",
        "noodle-pulling": "Two arms pull a strand of dough apart. Plastic stretch changes its resting length between pulls.",
        "hang-a-hand-towel": "The hands carry a towel over a rail and let go in sequence. The free end folds under its own weight.",
        "balloon-pump": "A hand pushes the pump plunger to inflate the balloon. The vent opens after the hand withdraws.",
        "plastic-bag": "Two grippers lift three mandarins by the handles of a thin plastic bag. Watch the film stretch as the fruit settles.",
        "rod-zip-tie": "A thumb and index finger pull the tail of a threaded zip tie. The ratchet holds the loop around five leads when the fingers let go.",
        "trash-bag": "Two hands pull the exposed drawstrings to gather the edges of the bag around its contents.",
    },
    "Flow and heat": {
        "toothpaste": "One hand steadies a toothbrush while the other squeezes the tube. The bristles bend under the paste and spring back as the strand breaks.",
        "run-and-shut-a-faucet": "A hand opens the valve. Aerated water strikes the basin wall, clears as bubbles escape and runs toward the drain.",
        "juice-box-straw": "The hands unfold a straw and press it through the carton seal. Squeezing the carton sends a jet through the straw and a smaller stream through the opening.",
        "yolk-separation": "The hands squeeze a bottle and let it draw in a yolk. They tip the bottle sideways and release the yolk into a second bowl.",
        "cake-piping": "One hand squeezes a piping bag as the other nudges the turntable. The cake coasts between pushes.",
        "lemon-tea": "Two hands cut a lemon, transfer the pieces, work the fruit in a glass, open the tap and pour the drink into a paper cup.",
        "ice-scooping": "One hand tips a bin toward the scoop in the other hand, then brings a cup underneath to catch the ice.",
        "ingredient-rinsing": "Two hands move a dish under the tap and return it to the rails with the vegetable slices still inside.",
        "refill-a-soap-bottle": "One hand holds a bottle below the spout while the other pushes the dispenser twice.",
        "scoop-ice-cream-hardware": "A spoon moves through a tray of ice cream, turns level and lifts a portion toward the cup.",
        "dispense-soft-serve": "One hand opens a spring-loaded lever. The other traces smaller circles with a paper cup to stack each turn of soft serve.",
        "pipette-transfer": "The hand takes up two droppers in turn and transfers liquid from separate sources into a shared receiver.",
        "tea": "Two arms position a cloth bag, pour in tea leaves and close the pot.",
        "newton-mpm-pour": "The fingers wrap around the glass and lift it. The hand pours into two glasses in turn, then sets the source down and lets go.",
        "granular-bag": "Grains fill a canvas bag. The cloth deforms under the changing load as the bag is lifted and shaken.",
        "scoop-ice-cream": "A hand draws a spoon through a spiral of soft serve and lifts a scoop out of the paper cup.",
        "thermal-partial-pour": "A hand lifts a glass by its side handle and pours a dose of hot water into a colder glass.",
        "wring-sponge": "The hand dips a dry sponge, loosens its grip underwater and wrings it twice above the basin. The second squeeze releases less water.",
    },
    "Cutting and peeling": {
        "apple-peeling": "One hand rotates the apple as the other draws a swivelling blade along the fruit. A continuous strip curls away.",
        "lime-slicing": "One arm supports a lime while the other draws a knife through it. The second lime is cut into thinner rounds.",
        "lime-peeling": "Three fingertips turn an upright lime between downward strokes of the knife. Strips of rind fall onto the board.",
        "lychee": "The film shows the earlier single-suture model. In the current demo, two hands squeeze the fruit and the rind can crack anywhere under tension.",
        "meat-transfer": "One hand steadies the pieces as the other turns a cleaver flat, slides it underneath them and tips them into a bowl.",
        "banana": "One hand steadies the banana as the other pinches the stem and pulls a flap down the curve of the fruit.",
        "wax-apple-cut": "A blade cuts through the wax apple on the board. Watch the exposed flesh as the two parts separate.",
        "scissors-cutting": "Closing blades divide a deforming sheet. The mesh changes as the cut advances.",
        "insole-trimming": "One hand turns a loose foam insole while the other squeezes spring shears. Five successive cuts follow the toe as the trimmings fall.",
        "noodle-shaving": "A curved blade shaves strips from an inclined loaf of dough. The strips drop into a basin below.",
        "meat-cutting": "A force-limited knife presses and draws through a pork loin until a slice separates.",
    },
    "Tools and surfaces": {
        "watercolor": "One hand steadies the paper while the other paints a flower and butterfly. Each dip mixes fresh pigment with the liquid left in the brush.",
        "bead-sweeping": "One hand holds a dustpan against the table while the other sweeps loose beads over the lip. The first hand lifts the loaded pan.",
        "sand-raking": "A hand draws a five-tooth rake through the sand, lifts it beside a stone and makes a second pass.",
        "stamp-transfer": "A hand lifts a stamp, touches its relief to the red ink pad, presses the paper and returns the block.",
        "shovel-snow": "The blade cuts beneath packed snow. Some of the load slips off before the swing, leaving the throw short of its target.",
        "glue-two-boards": "The robot squeezes glue along a pine board. The wet joint holds both boards together during the lift, even with a shorter press than intended.",
        "board-wipe": "Felt lifts and redistributes chalk on contact. Look for traces of chalk at the edge of each stroke.",
        "roll-lint-off-a-sleeve": "A person rolls a lint remover across the fabric on the opposite forearm.",
        "board-wipe-whiteboard": "A felt eraser passes over dry-erase ink. Compare the residue with the chalkboard scene.",
        "hammer-nail": "A gripper picks up a hammer and strikes a nail that is already partway into the board.",
        "drive-nail": "A hand drives a temporary nail with seven blows, turns the hammer and pulls the nail back out of the same hole.",
        "piggy-bank": "A robot swings a rubber mallet. Cracks form at impact, the ceramic shell breaks apart and coins scatter across the desk.",
        "pull-nail": "The hand turns the hammer, wedges the claw under the low cap and drops the extracted nail on the loose board.",
        "power-screwdriver": "A hand lowers a flat blade into the slot. The wrist and fingers turn together, then the fingers regrip for the next stroke.",
        "screw-nut": "A torque-controlled gripper closes around an engaged nut and turns it in successive strokes.",
        "press-a-pot-of-coffee": "One hand presses the filter down. The other takes the carafe by its side handle and pours the coffee into a cup.",
        "mopping": "A mop pushes a shallow film across the floor and takes up liquid where the pad makes contact.",
        "flip-a-pancake": "A hand slides a turner under three pancakes in turn. Each pancake bends over the blade and lands on its other side.",
        "jianbing": "The robot ladles batter onto a hot griddle, spreads it thin and lets it set before adding egg, scallions and sesame.",
        "punch-a-filing-sheet": "One hand feeds paper into a three-hole punch. The other presses the lever before the sheet slides back out.",
        "play-a-chime-phrase": "A hand lifts a mallet and strikes three bars. The mallet rebounds between notes.",
        "piano": "Two hands play eight bars of Ode to Joy on an 88-key digital piano. The keys trigger the notes as the fingers press them.",
        "measure-board": "One hand pulls a tape measure against the end of a loose board. The other marks 20 cm with a pencil before the hook lifts clear and the tape retracts.",
    },
    "Whole-body motion": {
        "put-wall": "A humanoid sorts flexible mailers and rigid cartons at a parcel station.",
        "move-boxes-by-hand-truck": "Two loose cartons are loaded onto a hand truck before it tips back onto its wheels.",
        "digital-human": "A walking figure moves a passive box through contact, turns and waves.",
        "tote-braking": "A hand loads a parcel onto a cart, then slides the stop out of its path. The cart rolls through a magnetic brake.",
    },
}

# The filmed variants run through the comparison tool under their owning tasks.
EGO_FILMS = {"garment-folding": "E222", "tv-service": "E617"}


def commands(demo):
    """Commands for the scene shown in the film, from a Linux checkout."""
    name = demo.name
    lines = [f"uv run --locked litchisim demo assets {name} --fetch"]
    run = f"uv run --locked litchisim run {name}"
    if name == "run-and-shut-a-faucet":
        lines.extend([
            run + " --headless",
            'out=$(mktemp -d) || exit 1',
            'CUDA_VISIBLE_DEVICES=0 uv run --locked litchisim demo render run-and-shut-a-faucet '
            '--out "$out" --device cuda:0 --python "$PWD/.venv-ovrtx/bin/python"',
        ])
    elif demo.workflow:
        lines.append('out=$(mktemp -d) || exit 1')
        if name in EGO_FILMS:
            task = EGO_FILMS[name]
            run = (
                "CUDA_VISIBLE_DEVICES=0 uv run --locked python -m "
                f'demos.special.ego_workbench.comparison record {task} "$out/{name}"'
            )
        elif name == "pull-nail":
            lines.append('uv run --locked litchisim run drive-nail --headless --record "$out/drive-nail"')
            run += ' --from-drive "$out/drive-nail" --record "$out/pull-nail"'
        elif name == "newtons-cradle":
            lines.append(run + ' --count 1 --record "$out/newtons-cradle-1"')
            run += ' --count 2 --record "$out/newtons-cradle-2"'
        elif name == "granular-bag":
            run += ' --headless --out "$out/physics"'
        else:
            run += {
                "dough-shaping": " --hands --roll-only",
                "drive-nail": " --mode both",
                "piggy-bank": " --seed 2",
                "tabletop-basketball": " --series",
            }.get(name, "")
            run += f' --record "$out/{name}"'
        lines.extend([run, 'echo "Recording directory: $out"'])
    else:
        run += " --headless"
        if name in {"banana", "trash-bag"}:
            run += " --set robot.dynamic=true"
        elif name == "glue-two-boards":
            lines.append('out=$(mktemp -d) || exit 1')
            run = run.replace(
                "uv run --locked", "UV_PROJECT_ENVIRONMENT=.venv-ovrtx uv run --locked --group ovrtx --python 3.12"
            ) + ' --set "output.dir=$out/joint"'
        elif name == "scissors-cutting":
            lines.append('out=$(mktemp -d) || exit 1')
            run += ' --set "assets.cache_dir=$out/cache" --out-path "$out/scene.rrd"'
        lines.append(run)
    return lines


def catalog():
    from demos.special.ego_workbench.comparison import SCENES
    from litchisim.core.demo_registry import list_demos

    demos = [d for d in list_demos() if d.category != "tmp"]
    owners = {d.package: d.name for d in demos}
    if "demos.special.ego_workbench" in owners:
        raise ValueError("Keep the shared Ego Workbench out of the public catalog")
    clip_owners = {}
    for task, scene in SCENES.items():
        matches = [
            name for package, name in owners.items()
            if scene.name == package or scene.name.startswith(package + ".")
        ]
        if len(matches) != 1:
            raise ValueError(f"{task} needs one public task owner, found {matches}")
        clip_owners[task] = matches[0]
    for name, clip in EGO_FILMS.items():
        if clip_owners.get(clip) != name:
            raise ValueError(f"Check the owner of Ego film {clip} for {name}")

    rows = {}
    for demo in demos:
        guide = demo.directory / "README.md"
        title = (
            guide.read_text(encoding="utf-8").splitlines()[0].removeprefix("# ").strip()
        )
        if not title or not demo.config_path.is_file():
            raise ValueError(f"Missing title or configuration for {demo.name}")
        rows[demo.name] = {
            "name": demo.name,
            "title": title,
            "commands": commands(demo),
            "category": CATEGORIES[demo.category],
            "kind": demo.kind,
            "guide": guide.relative_to(ROOT).as_posix(),
            "config": demo.config_path.relative_to(ROOT).as_posix(),
        }
    stems = set()
    for chapter, films in FILMS.items():
        for name, description in films.items():
            if name not in rows:
                raise ValueError(f"Film has no public CLI task: {name}")
            row = rows[name]
            if "film" in row:
                raise ValueError(f"Duplicate film for {name}")
            stem = re.sub(r"[^a-z0-9]+", "-", row["title"].lower().replace("'", "")).strip("-")
            if not stem or stem in stems:
                raise ValueError(f"Empty or duplicate film stem for {name}: {stem}")
            stems.add(stem)
            for path in (
                f"media/demos/{stem}.mp4",
                f"media/demos/{stem}.gif",
                f"gallery/posters/{stem}.webp",
            ):
                if not (ROOT / path).is_file() or not (ROOT / path).stat().st_size:
                    raise FileNotFoundError(path)
            row.update(film=stem, chapter=chapter, description=description)
    missing = sorted(name for name, row in rows.items() if "film" not in row)
    if missing:
        raise ValueError(f"Public tasks missing a film: {', '.join(missing)}")
    return rows


def link_list(titles):
    return " · ".join(f"[{t}](#{t.lower().replace(' ', '-')})" for t in titles)


def film_table(rows, names, *, homepage=False):
    columns, size = (2, 448) if homepage else (3, 320)
    align = ' valign="top"' if homepage else ""
    root = "" if homepage else "../"
    lines = ["<table>"]
    for i, name in enumerate(names):
        if i % columns == 0:
            lines.append("  <tr>")
        row = rows[name]
        title = html.escape(row["title"], quote=True)
        stem = row["film"]
        image = f"media/demos/{stem}.gif" if homepage else f"posters/{stem}.webp"
        alt = html.escape(row["description"], quote=True) if homepage else f"Play {title}"
        lines.extend(
            [
                f'    <td align="center" width="{100 // columns}%"{align}>',
                f'      <a href="{root}media/demos/{stem}.mp4"><img width="{size}" src="{image}" alt="{alt}"></a><br>',
                f'      <strong><a href="{root}{row["guide"]}">{title}</a></strong><br>',
                f"      <sub>{row['category']}</sub>",
                "    </td>",
            ]
        )
        if i % columns == columns - 1 or i + 1 == len(names):
            lines.append("  </tr>")
    return "\n".join([*lines, "</table>"])


def gallery(rows):
    lines = [
        "# LitchiSim gallery",
        "",
        "Select a frame for the MP4 or a title for the task guide.",
        "The [CLI index](../demos/README.md) follows the same order and links each film to its command and configuration.",
        "",
        "**Interactive edition** · Open `gallery/index.html` in a browser from your clone to search, play in slow motion",
        "and copy run commands. Playback works offline without a build step or GPU.",
        "",
        link_list(FILMS),
        "",
    ]
    for chapter, films in FILMS.items():
        lines.extend([
            f"## {chapter}", "",
            f"[CLI commands for this collection](../demos/README.md#{chapter.lower().replace(' ', '-')})", "",
            film_table(rows, films), "",
        ])
    return "\n".join(
        lines
        + [
            "[Back to top](#litchisim-gallery) · [Quickstart](../README.md#getting-started) · [Contribute a scene](../CONTRIBUTING.md)",
            "",
        ]
    )


def index(rows):
    lines = [link_list(FILMS), ""]
    for chapter, films in FILMS.items():
        lines.extend([
            f"## {chapter}", "",
            "| Task guide | CLI name | Configuration | Film |",
            "| --- | --- | --- | --- |",
        ])
        for name in films:
            row = rows[name]
            guide = Path(row["guide"]).relative_to("demos").as_posix()
            lines.append(
                f"| [{row['title']}]({guide}) | `{name}` | [YAML](../{row['config']}) "
                f"| [Watch](../media/demos/{row['film']}.mp4) |"
            )
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Fail if the checked-in pages need refreshing",
    )
    args = parser.parse_args()
    os.environ["LITCHISIM_PROJECT_ROOT"] = str(ROOT)
    rows = catalog()
    if len(set(FEATURED)) != len(FEATURED):
        raise ValueError("Duplicate film in FEATURED")
    ordered = [rows[name] for name in FEATURED]
    ordered.extend(
        rows[name] for films in FILMS.values() for name in films if name not in FEATURED
    )
    script = "/* Generated by gallery/build.py */\nwindow.litchiDemos = [\n"
    script += (
        "".join(f"  {json.dumps(row, ensure_ascii=False)},\n" for row in ordered)
        + "];\n"
    )
    guide = ROOT / "demos/README.md"
    start, end = "<!-- BEGIN DEMO INDEX -->", "<!-- END DEMO INDEX -->"
    before, rest = guide.read_text(encoding="utf-8").split(start)
    _, after = rest.split(end)
    readme = ROOT / "README.md"
    home = readme.read_text(encoding="utf-8")
    left, right = "<!-- BEGIN FEATURED DEMOS -->", "<!-- END FEATURED DEMOS -->"
    intro, rest = home.split(left)
    _, quickstart = rest.split(right)
    table = film_table(rows, FEATURED, homepage=True)
    home = f"{intro}{left}\n{table}\n{right}{quickstart}"
    outputs = {
        readme: home,
        HERE / "README.md": gallery(rows),
        HERE / "catalog.js": script,
        guide: before + start + "\n\n" + index(rows) + "\n" + end + after,
    }
    for path, content in outputs.items():
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Stale {path.name}. Run python gallery/build.py")
        else:
            path.write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
