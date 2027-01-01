"""Static paper, cotton reels and marking tools on the craft bench."""
import numpy as np
import trimesh as tm

from litchisim.render.ovrtx.film import write_mesh


def arrange(stage, palette):
    def put(name, mesh, center, kind, angle=0):
        if angle:
            mesh.apply_transform(tm.transformations.rotation_matrix(angle, [0, 0, 1]))
        write_mesh(stage, '/Craft/' + name, mesh.vertices + center, mesh.faces, material=palette[kind])

    def ring(name, center, inner, outer, height, kind):
        mesh = tm.creation.annulus(r_min=inner, r_max=outer, height=height, sections=56)
        put(name, mesh, center, kind)

    def reel(label, x, y, base, height, color):
        # Wrapped ribbon between board cheeks, with a hollow paper core.
        ring(label+'Bore', (x, y, base+height/2), .011, .014, height, 'paper')
        for i, z in enumerate((base+.001, base+height-.001)):
            ring(label+f'Rim{i}', (x, y, z), .014, .047, .002, 'paper')
        ring(label+'Ribbon', (x, y, base+height/2), .014, .042, height-.004, color)
        for i in range(3):
            z = base + .003 + (height-.006) * (.09, .7, .85)[i]
            ring(label+f'Hem{i}', (x, y, z), .042, .0423, .0006, 'flax')

    reel('Cotton', -.596, -.209, .120, .045, 'brick')
    reel('Silk', -.596, -.209, .165, .029, 'gold')
    reel('Cord', -.683, -.141, .120, .041, 'case')
    reel('Canvas', .437, .429, 0, .047, 'case')
    reel('Linen', .437, .429, .047, .033, 'flax')

    for i, color in enumerate(('pine', 'flax', 'case', 'paper', 'brick', 'flax', 'paper')):
        h = .0016
        put(f'Sheet{i}', tm.creation.box(extents=(.151, .195, h)),
            (.38, .235, h*(i+.5)), color, -.14 + i*.025)
    ring('Tape', (.39, .251, 7*h+.012), .029, .041, .024, 'gold')
    ring('TapeCore', (.39, .251, 7*h+.012), .027, .029, .024, 'flax')

    # Pencils stand on the inside of the jar. Keep the sharpened points high.
    cx, cy = -.366, .091
    profile = [(0, 0), (.034, 0), (.038, .005), (.038, .091), (.039, .093),
               (.039, .096), (.037, .098), (.034, .096), (.034, .006), (0, .006)]
    put('Pot', tm.creation.revolve(profile, sections=64), (cx, cy, 0), 'china')
    for i, z in enumerate((.015, .02, .084)):
        ring(f'Glaze{i}', (cx, cy, z), .038, .0383, .002, 'case')
    for i, color in enumerate(('graphite', 'gold', 'brick', 'pine', 'gold', 'case', 'barrelBlue')):
        a = i * 2.4
        x, y = cx+.021*np.cos(a), cy+.021*np.sin(a)
        h = .118 + .038*(.5+.5*np.cos(1.6*i))
        put(f'Pencil{i}', tm.creation.cylinder(radius=.0041, height=h, sections=6),
            (x, y, .006+h/2), color, a)
        put(f'Point{i}', tm.creation.cone(radius=.0041, height=.014, sections=16),
            (x, y, .006+h), 'flax')
        put(f'Lead{i}', tm.creation.cone(radius=.0009, height=.003, sections=16),
            (x, y, .006+h+.014), 'graphite')

    # Stock books sit on the rear cartons, below the next shelf.
    for j, x in enumerate((-.495, .495)):
        for i in range(j+2):
            z = .2475 + .022*i
            cover = ('case', 'pine', 'brick')[i]
            for k, (size, dz, material) in enumerate((
                    ((.213, .132, .002), .001, cover), ((.207, .128, .018), .011, 'flax'),
                    ((.213, .132, .002), .021, cover))):
                put(f'Stock{j}_{i}_{k}', tm.creation.box(extents=size),
                    (x-.041+i*.006, .843, z+dz), material, .05-.08*i)
