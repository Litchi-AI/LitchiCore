"""Fixed, render-only carpentry storage between the workbench and the far wall."""

from collections import defaultdict

import numpy as np
import trimesh
from litchisim.render.ovrtx.film import write_mesh


def dress(stage, finishes, project):
    """Batch disconnected parts by finish, entirely outside the robot's swept bounds."""
    groups = defaultdict(list)

    def block(material, center, size):
        piece = trimesh.creation.box(extents=size)
        groups[material].append(piece.apply_translation(center))

    def rod(material, start, end, radius, sides=24):
        groups[material].append(trimesh.creation.cylinder(radius, segment=[start, end], sections=sides))

    # The scrubbed back counter is lower than the top of the pine workpiece.
    block("Plaster", (.42, -1.125, .66), (3.30, .05, 3.))
    block("Maple", (.42, -.855, .017), (3.30, .49, .046))
    for i in range(6):
        x = -.955 + i * .55
        block("Charcoal", (x, -.89, -.423), (.543, .42, .834))
        for height, z in ((.10, -.063), (.15, -.196), (.20, -.379), (.30, -.637)):
            block("Paint", (x, -.671, z), (.53, .018, height))
            for dx in (-.095, .095):
                rod("Iron", (x + dx, -.662, z+.022), (x + dx, -.636, z+.022), .006)
            rod("Iron", (x-.101, -.636, z+.022), (x+.101, -.636, z+.022), .006)

    # Plywood cleats with a shadow line, finished ends and steel fixings.
    for i in range(4):
        x = -.8125 + i * .82
        block("Ply", (x, -1.09, .554), (.815, .02, 1.012))
        for dx in (-.37, .37):
            for z in (.09, .50, 1.):
                rod("Iron", (x+dx, -1.08, z), (x+dx, -1.078, z), .004, 12)
    for z in (.25, .52, .86):
        block("Maple", (.42, -1.063, z), (3.28, .034, .044))
    block("Maple", (.42, -.966, .9), (3.28, .228, .036))

    # Two ranks of bar clamps. The sliding jaws sit at different heights.
    for i, h in enumerate((.37, .47, .39, .55, .46, .51, .37)):
        x = -.893 + i*.089
        block("Iron", (x, -1.036, .86-h/2), (.021, .020, h))
        for z in (.844, .89-h):
            block("Red", (x, -.979, z), (.037, .094, .032))
            rod("Charcoal", (x, -.946, z-.022), (x, -.946, z+.022), .012)
        rod("Iron", (x, -.95, .798-h), (x, -.95, .89-h), .006)
        rod("Red", (x, -.95, .717-h), (x, -.95, .798-h), .014)

    # Graduated chisels, ferrules and blades, supported by the lower cleat.
    block("Maple", (.57, -1.016, .519), (.55, .06, .041))
    for i, width in enumerate((.009, .012, .015, .019, .024, .03, .034, .038)):
        x = .343 + .064*i
        top = .639 + .007*(i % 3)
        rod("Brass", (x, -1.013, .54), (x, -1.013, .557), .014)
        rod("Walnut", (x, -1.013, .557), (x, -1.013, top), .018)
        rod("Brass", (x, -1.013, top), (x, -1.013, top+.006), .0185)
        block("Iron", (x, -1.013, .421), (width, .006, .155))

    # Offcuts, labelled wax tins and a small glue pot on the shelf.
    for x, lengths in ((-.884, (.442, .40, .38, .31)), (.48, (.55, .52, .51)), (1.28, (.52, .45))):
        for k, length in enumerate(lengths):
            block(("Maple", "Walnut", "Ruler")[k % 3], (x + .011*k, -.82-.015*k, .059+.038*k),
                  (length, .19, .038))
    for x, y, z, r, h, label in ((-.19, -.805, .04, .061, .112, "Cream"),
                                  (-.044, -.839, .04, .055, .157, "Paint"),
                                  (-.40, -.83, .04, .061, .105, "Paint"),
                                  (1.74, -.876, .04, .063, .147, "Paint"),
                                  (1.85, -.982, .04, .047, .201, "Red"),
                                  (.24, -.954, .918, .075, .183, "Red")):
        rod("Iron", (x, y, z), (x, y, z+h), r, 40)
        rod(label, (x, y, z+.009), (x, y, z+h-.009), r+.0005, 40)
        for height in (z+.003, z+h-.004):
            rod("Iron", (x, y, height-.002), (x, y, height+.002), r+.002, 40)
        rod("Cream", (x, y, z+.57*h), (x, y, z+.68*h), r+.0008, 40)

    # The folding rule and pencil lie flat in the unoccupied rear strip of the bench.
    x, y = .656, -.412
    for j in range(5):
        block("Ruler" if j % 2 == 0 else "Maple", (x, y, .0015+.003*j), (.211, .017, .003))
    for dx in (-.101, .101):
        rod("Brass", (x+dx, y, .015), (x+dx, y, .0156), .0033)
    for j in range(91):
        length = .006 if j % 5 == 0 else .003
        block("Ink", (x-.09+.002*j, y+.008-length/2, .01506), (.00046, length, .00012))
    start = np.array((.75, -.35, .0039))
    axis = np.array((-.983, .183, 0.))
    rod("Ochre", start, start+.151*axis, .0044, 6)
    rod("Charcoal", start, start-.006*axis, .00445, 6)
    tip = trimesh.creation.cone(.0044, .018, sections=12)
    tip.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], axis))
    groups["Maple"].append(tip.apply_translation(start+.151*axis))
    rod("Ink", start+.169*axis, start+.171*axis, .00048)

    for name, parts in groups.items():
        shape = trimesh.util.concatenate(parts)
        uv = project(shape.triangles) / (.86, .82)
        write_mesh(stage, "/World/Joinery/Shop/" + name, shape.vertices, shape.faces,
                   uv=uv, material=finishes[name])
