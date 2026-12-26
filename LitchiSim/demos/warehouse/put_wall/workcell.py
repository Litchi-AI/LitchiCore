"""Separate infeed, scan and destination stations in a shared aisle."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Part:
    name: str
    center: tuple
    size: tuple
    material: str
    collision: bool = False
    yaw: float = 0.


@dataclass(frozen=True)
class Slot:
    number: int
    y: float
    floor: float


PICK_BASE = -.63
SCAN_BASE = .02
RACK_Y = .673
PUT_BASE = RACK_Y + .22
FRONT = .401
BACK = .692
PITCH = .205
TIER = .225
WIDTH = 2 * PITCH
LOWER = .846
UPPER = LOWER + TIER
TOP = UPPER + TIER
FEED_Z = .742
FEED = ((.242, PICK_BASE - .415), (.241, PICK_BASE - .286),
        (.240, PICK_BASE - .157), (.244, PICK_BASE - .028))
SLOTS = {
    i + 1: Slot(i + 1, y, floor)
    for i, (floor, y) in enumerate(
        (floor, RACK_Y + side * PITCH / 2) for floor in (UPPER, LOWER) for side in (1, -1)
    )
}
SCAN_CENTER = (.403, SCAN_BASE - .224, 1.036)
SCAN_TOOL = (.334, SCAN_BASE - .224, 1.025)
HOME = (.237, -.220, .950)
CARRY = (.228, -.230, .967)

# Linear RGB, roughness and metallic.
MATERIALS = {
    "porcelain": ((.61, .67, .65), .34, .18),
    "steel": ((.25, .30, .31), .31, .65),
    "graphite": ((.059, .085, .097), .37, .14),
    "liner": ((.16, .22, .23), .48, .04),
    "feed": ((.14, .24, .25), .43, .10),
    "rubber": ((.035, .052, .057), .71, .01),
    "teal": ((.035, .29, .27), .37, .18),
    "rail": ((.17, .48, .46), .31, .28),
    "ivory": ((.75, .72, .64), .42, .04),
    "ochre": ((.84, .44, .10), .49, .04),
    "floor": ((.27, .29, .30), .61, .02),
    "wall": ((.55, .57, .55), .68, .015),
    "wall_panel": ((.37, .44, .44), .64, .015),
    "powder_dark": ((.045, .069, .083), .38, .15),
    "kraft": ((.47, .285, .142), .78, .0),
    "kraft_light": ((.61, .421, .243), .82, .0),
    "packing_tape": ((.55, .374, .205), .33, .04),
    "galvanized": ((.29, .32, .35), .38, .63),
    "lens": ((.023, .27, .41), .18, .10),
    "signal": ((.17, .48, .46), .31, .28),
}


def _reserve_stock(add):
    """Storage behind the sorting aisle, clear of the robot's swept volume."""
    for bay, y in enumerate((-.91, .33)):
        def part(name, x, dy, z, size, material):
            add(f"stock_{bay}_{name}", (x, y + dy, z), size, material)

        for side in (-1, 1):
            for row, x in enumerate((1.032, 1.478)):
                part(f"post_{side}_{row}", x, side * .612, 1.015, (.046, .044, 2.03), "powder_dark")
                part(f"plate_{side}_{row}", x, side * .612, .016, (.102, .088, .032), "galvanized")
        for tier, z in enumerate((.149, .614, 1.079, 1.544, 2.009)):
            part(f"shelf_{tier}", 1.255, 0., z - .014, (.443, 1.18, .028), "galvanized")
            for row, x in enumerate((1.035, 1.475)):
                part(f"rail_{tier}_{row}", x, 0., z - .035, (.045, 1.18, .069), "ochre")
            if tier == 4:
                continue
            for i, dy in enumerate((-.395, -.014, .380)):
                k = (7 * bay + 3 * tier + i) % 7
                if k == 5:
                    continue
                height = (.25, .32, .22, .18, .268, .29, .31)[k]
                depth = .34 + (k % 3) * .028
                width = .29 + (k % 4) * .018
                x = 1.266 - (k % 2) * .03
                box = f"box_{tier}_{i}"
                part(box, x, dy, z + height/2, (depth, width, height), "kraft_light" if k % 3 == 1 else "kraft")
                part(box + "_seal", x, dy, z + height + .0005, (depth, .05, .001), "packing_tape")
                part(box + "_tab", x - depth/2 - .0005, dy, z + height - .044, (.001, .05, .088), "packing_tape")


def fixtures():
    parts = []

    def add(name, center, size, material, collision=False):
        parts.append(Part(name, center, size, material, collision))

    add("floor", (.4, 0., -.038), (8., 8., .076), "floor", True)
    for x in (-.32, .18):
        add(f"aisle_stripe_{'west' if x < 0 else 'east'}", (x, -.05, .0005),
            (.016, 2.50, .001), "ochre")
    for i, center in enumerate((PICK_BASE, SCAN_BASE, PUT_BASE)):
        add(f"stop_marker_{i}", (-.24, center, .001), (.128, .019, .002), "ochre")

    supply_y = PICK_BASE - .22
    add("source_cabinet", (.525, supply_y, .353), (.276, .638, .706), "graphite")
    add("source_toe", (.525, supply_y, .049), (.265, .615, .086), "steel")
    add("source_worktop", (.518, supply_y, FEED_Z - .018), (.291, .658, .036), "porcelain", True)
    for j in (-1, 1):
        name = "left" if j > 0 else "right"
        y = supply_y + .154 * j
        add("source_panel_" + name, (.383, y, .385), (.012, .299, .591), "powder_dark")
        add("source_pull_" + name, (.373, y, .624), (.021, .114, .012), "steel")
    add("source_crossbar", (.335, supply_y, .696), (.046, .527, .045), "porcelain")
    for i, (lip, y) in enumerate(FEED):
        add(f"feed_cradle_{i}", (lip + .103, y, FEED_Z - .006), (.111, .118, .012), "feed", True)
        add(f"feed_end_{i}", (lip + .154, y, FEED_Z + .002), (.010, .114, .006), "rail")
        for j in (-1, 1):
            side = "left" if j > 0 else "right"
            add(f"lane_{i}_{side}", (lip + .104, y + .054 * j, FEED_Z + .002),
                (.102, .006, .006), "graphite")

    scan_y = SCAN_CENTER[1]
    add("scan_plinth", (.586, scan_y, .358), (.229, .284, .716), "graphite")
    add("scan_worktop", (.541, scan_y, .757), (.265, .322, .038), "porcelain", True)
    add("scan_foot", (.582, scan_y, .788), (.100, .100, .027), "steel")
    add("scan_upright", (.581, scan_y, 1.003), (.034, .039, .414), "steel", True)
    add("scan_boom", (.493, scan_y, 1.204), (.201, .034, .026), "teal", True)
    add("scan_housing", (.405, scan_y, 1.170), (.089, .087, .045), "graphite", True)
    add("scan_glass", (.405, scan_y, 1.147), (.065, .060, .004), "lens")
    add("scan_status", (.359, scan_y, 1.179), (.003, .049, .008), "signal")

    x = (FRONT + BACK) / 2
    depth = BACK - FRONT
    add("target_pedestal", (.56, RACK_Y, .396), (.291, WIDTH + .035, .790), "graphite")
    add("target_plinth", (.55, RACK_Y, .045), (.302, WIDTH + .047, .087), "steel")
    add("rack_base", (.55, RACK_Y, .817), (.307, WIDTH + .032, .042), "graphite")
    for i, floor in enumerate((LOWER, UPPER, TOP)):
        add(f"shelf_{i}", (x, RACK_Y, floor - .010), (depth, WIDTH + .025, .020), "liner", True)
        add(f"shelf_trim_{i}", (FRONT - .006, RACK_Y, floor - .014),
            (.012, WIDTH + .031, .017), "teal" if i == 2 else "steel")
    for i, y in enumerate((RACK_Y - PITCH, RACK_Y, RACK_Y + PITCH)):
        add(f"shelf_wall_{i}", (x, y, (LOWER + TOP) / 2), (depth, .013, TOP - LOWER), "liner", True)
        add(f"shelf_upright_{i}", (FRONT - .006, y, (LOWER + TOP) / 2),
            (.014, .014, TOP - LOWER + .023), "porcelain")
    add("shelf_back", (BACK - .007, RACK_Y, (LOWER + TOP) / 2),
        (.014, WIDTH, TOP - LOWER), "graphite", True)
    _reserve_stock(add)

    add("room_back", (1.61, 0, 1.48), (.06, 6.0, 3.10), "wall")
    add("room_end", (.55, 1.65, 1.48), (4.4, .06, 3.10), "wall")
    add("skirting_back", (1.564, 0, .078), (.035, 6., .156), "powder_dark")
    add("skirting_end", (.55, 1.597, .078), (4.4, .029, .156), "powder_dark")
    for j in range(15):
        y = -1.58 + j * .215
        add(f"wall_bay_{j}", (1.570, y, 1.421), (.027, .195, 2.446), "wall_panel")
    add("wall_cap", (1.544, -.09, 2.155), (.038, 3.80, .058), "galvanized")
    for j in range(7):
        add(f"floor_seam_{j}", (.40, -1.85 + j * .67, .0001), (4.40, .003, .0004), "wall_panel")
    return tuple(parts)
