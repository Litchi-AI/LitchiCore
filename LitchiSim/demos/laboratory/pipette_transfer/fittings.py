"""Render-only fittings outside the arm and instrument sweep."""

from collections import defaultdict

import numpy as np
import trimesh

from litchisim.render.ovrtx.film import write_mesh


def furniture(stage, mats):
    # Keep the original workcell and mount the accessories on its service ledge.
    parts = defaultdict(list)

    def box(group, surface, pos, size):
        item = trimesh.creation.box(extents=size).apply_translation(pos)
        parts[group, surface].append(item)

    def shaft(group, surface, start, end, radius):
        item = trimesh.creation.cylinder(segment=(start, end), radius=radius, sections=24)
        parts[group, surface].append(item)

    for i in range(-2, 3):
        x = .495 * i
        # Extruded channel, diffuser, two retainers and a shelf-edge card holder.
        box('Shelf', 'Trim', (x, .718, .415), (.453, .048, .016))
        box('Shelf', 'Ivory', (x, .716, .404), (.432, .036, .007))
        for s in (-1, 1):
            box('Shelf', 'Joint', (x + s * .22, .718, .412), (.012, .05, .021))
        box('Shelf', 'Base', (x + .11, .661, .465), (.105, .012, .026))
        box('Shelf', 'Porcelain', (x + .11, .654, .465), (.097, .002, .019))
        for j, width in enumerate([.031, .055, .023]):
            box('Shelf', 'Slate', (x + .067 + width / 2, .652, .47 - j * .005),
                (width, .001, .0018))
        box('Apron', 'Slate', (x, .578, -.41), (.491, .019, .717))
        # Recessed, switched outlets in the backsplash.
        x += .159
        box('Power', 'Porcelain', (x, .568, .064), (.109, .009, .071))
        box('Power', 'Base', (x + .031, .562, .065), (.018, .006, .03))
        box('Power', 'Ochre', (x + .031, .558, .072), (.011, .002, .005))
        for d in [-.026, .004]:
            for dz in (-.008, .008):
                box('Power', 'Joint', (x + d, .562, .064 + dz), (.007, .004, .0035))
    # Side window reveals and glazing bars, behind the area emitter.
    box('Reveal', 'Ivory', (1.47, .0, .62), (.025, 2.3, 2.65))
    for y in (-.96, -.46, .04, .54):
        box('Reveal', 'Slate', (1.434, y, .76), (.065, .025, 1.48))
    for z in (.048, .845, 1.5):
        box('Reveal', 'Slate', (1.43, -.21, z), (.08, 1.54, .035))

    # Paper sleeves with small sample codes on the three vials of the original rack.
    for i, x in enumerate([.595, .64, .685]):
        z = .05 + .0013 * i
        shaft('Sleeves', 'Ivory', (x, .22, z - .016), (x, .22, z + .016), .01216)
        shaft('Sleeves', 'Teal', (x, .22, z + .012), (x, .22, z + .014), .01228)
        for j in range(14):
            phi = -.64 + .093 * j
            center = (x + .01222 * np.sin(phi), .22 - .01222 * np.cos(phi), z)
            bar = trimesh.creation.box(extents=[.0003 + (j * (i+1)) % 3 * .00018, .00017, .009])
            bar.apply_transform(trimesh.transformations.rotation_matrix(phi, (0, 0, 1)))
            parts['Sleeves', 'Joint'].append(bar.apply_translation(center))

    # A small ruled lab book and capped pen on the unused left end of the bench.
    group = 'Log'
    box(group, 'Base', (.138, -.139, .001), (.112, .154, .002))
    box(group, 'Paper', (.138, -.139, .0038), (.108, .15, .0036))
    box(group, 'Form', (.138, -.072, .0057), (.098, .006, .0001))
    for i in range(16):
        box(group, 'Slate', (.138, -.083 - .008 * i, .0057), (.096, .00019, .0001))
    for x in [.11, .139, .167]:
        box(group, 'Slate', (x, -.143, .0057), (.00017, .12, .0001))
    for i in range(5):
        for j in range(3):
            x = .096 + j * .026
            y = -.087 - i * .008
            shaft(group, 'Joint', (x, y, .00585), (x + .002, y - .002, .00585), .00021)
            shaft(group, 'Joint', (x + .002, y - .002, .00585), (x + .006, y + .002, .00585), .00021)
    start = np.array([.174, -.086, .0102])
    axis = np.array([-.055, -.113, 0])
    for lo, hi, radius, surface in [
        (0, .04, .0031, 'Trim'), (.04, .67, .0044, 'Base'), (.67, .70, .0046, 'Trim'),
        (.7, .99, .0046, 'Joint'), (.99, 1., .004, 'Trim'),
    ]:
        shaft(group, surface, start + lo * axis, start + hi * axis, radius)
    clip = start + [0, 0, .0048]
    shaft(group, 'Trim', clip + .73 * axis, clip + .96 * axis, .00085)
    for (group, surface), items in parts.items():
        model = trimesh.util.concatenate(items)
        write_mesh(stage, '/Details/' + group + surface, model.vertices, model.faces,
                   n=np.repeat(model.face_normals[:, None, :], 3, axis=1),
                   material=mats[surface])
