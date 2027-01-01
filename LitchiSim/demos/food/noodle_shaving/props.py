"""Render-only noodle kitchen, in metres. Nothing here enters the solver or the recording."""

import numpy as np
import trimesh

from .scene import box
from .surfaces import SPAN, dusting, noise


SHELF = .069
join = trimesh.util.concatenate


def lathe(profile, at=(0, 0, 0), sections=96):
    return trimesh.creation.revolve(np.array(profile, float), sections=sections).apply_translation(at)


def rod(a, b, radius, sections=20):
    return trimesh.creation.cylinder(radius, sections=sections, segment=[a, b])


def flat(p, name, offset=(0, 0)):
    """Project each triangle along its dominant axis."""
    axis = abs(np.cross(p[:, 1]-p[:, 0], p[:, 2]-p[:, 0])).argmax(axis=1)[:, None]
    u = np.where(axis == 0, p[..., 1], p[..., 0])
    v = np.where(axis == 2, p[..., 1], p[..., 2])
    return ((np.stack((u, v), axis=-1) - offset) / SPAN[name]).reshape(-1, 2)


def wrapped(model, name, centre, radius):
    """Unroll a round object about its vertical axis, with whole repeats around it."""
    p = model.vertices[model.faces] - centre
    turn = np.unwrap(np.arctan2(p[..., 1], p[..., 0]), axis=1) / (2*np.pi)
    repeats = max(1, round(2*np.pi*radius/SPAN[name][0]))
    return np.stack((turn*repeats, p[..., 2]/SPAN[name][1]), axis=-1).reshape(-1, 2)


def along(model, name, a, b):
    """Run the grain from a to b on a turned handle."""
    p = model.vertices[model.faces] - a
    axis = (np.asarray(b, float)-a) / np.linalg.norm(np.asarray(b, float)-a)
    side = np.cross(axis, [0, 0, 1.])
    around = np.unwrap(np.arctan2(p @ np.cross(axis, side), p @ side), axis=1)
    return np.stack((p @ axis/SPAN[name][0], around*.018/SPAN[name][1]), axis=-1).reshape(-1, 2)


def heap(x, y, height):
    """Loose powder as a height field. Cells without powder are left out."""
    rows, columns = height.shape
    index = np.arange(rows*columns).reshape(rows, columns)
    a, b, c, d = index[:-1, :-1], index[:-1, 1:], index[1:, 1:], index[1:, :-1]
    quads = np.stack((a, b, c, d), axis=-1).reshape(-1, 4)
    quads = quads[(height.ravel()[quads] > 0).any(axis=1)]
    grid = np.stack((*np.meshgrid(x, y), height), axis=-1).reshape(-1, 3)
    model = trimesh.Trimesh(grid, quads[:, [[0, 1, 2], [0, 2, 3]]].reshape(-1, 3), process=False)
    model.remove_unreferenced_vertices()
    return model


def bench_flour():
    rng = np.random.default_rng(577)
    x, y = np.arange(-.34, .92, .0011), np.arange(-.37, .32, .0011)
    size = len(x), len(y)
    amount = dusting(x[None, :], y[:, None])
    clumps = .30*noise(rng, size, 34) + .26*noise(rng, size, 11) + .24*noise(rng, size, 4) + .14*noise(rng, size, 2)
    amount = amount*(1 + clumps) - .56
    height = np.where(amount > 0, .0052*(1 - np.exp(-1.1*np.maximum(amount, 0))), -.0002)
    height += (amount > 0)*np.clip(3*amount, 0, 1)*(.0005*noise(rng, size, 7) + .0003*noise(rng, size, 2.5))
    grains = []
    seed = trimesh.creation.icosphere(subdivisions=0)
    spots = rng.uniform([x[0], y[0]], [x[-1], y[-1]], (90000, 2))
    spots = spots[rng.uniform(size=len(spots)) < .14*dusting(*spots.T)**.6]
    for spot, radius in zip(spots, .00025 + .0009*rng.beta(1.2, 5, len(spots))):
        grain = seed.vertices*radius*rng.uniform(.6, 1.3, 3)
        grains.append(trimesh.Trimesh(grain + [*spot, radius*.5], seed.faces, process=False))
    return heap(x, y, height), join(grains)


def tub_flour(at, radius, level):
    rng = np.random.default_rng(91)
    s = np.arange(-radius, radius, .0011)
    size = len(s), len(s)
    r = np.hypot(s[None, :], s[:, None])
    scooped = np.exp(-((s[None, :]-.028)/.03)**2 - ((s[:, None]+.03)/.024)**2)
    height = level + .024*(1-(r/radius)**2) - .026*scooped
    height += .0026*noise(rng, size, 22) + .0011*noise(rng, size, 7) + .0004*noise(rng, size, 2)
    model = heap(s + at[0], s + at[1], np.where(r < radius, height, 0.))
    model.update_faces((model.vertices[model.faces][..., 2] > .5*level).all(axis=1))
    model.remove_unreferenced_vertices()
    return model


def portion(size, at, turn, seed):
    """A rested piece of dough, slumped where it meets the bench."""
    rng = np.random.default_rng(seed)
    model = trimesh.creation.icosphere(subdivisions=5)
    p = model.vertices.copy()
    waves = rng.normal(size=(9, 3))*2.1
    swell = 1 + .035*np.sin(p @ waves.T + rng.uniform(0, 6, 9)).sum(axis=1)/3
    p = np.sign(p)*abs(p)**[.86, .92, 1.]*swell[:, None]*size
    p[:, :2] *= 1 + .16*np.clip(-p[:, 2:]/size[2], 0, 1)
    p[:, 2] = np.maximum(p[:, 2], -.55*size[2]) + .55*size[2]
    c, s = np.cos(turn), np.sin(turn)
    model.vertices = p @ [[c, s, 0], [-s, c, 0], [0, 0, 1]] + at
    # Unroll about the long axis, so no pole faces the camera.
    st = np.column_stack((.5 + p[:, 0]/.29 + .37*seed, .5 + np.arctan2(p[:, 1], p[:, 2]-.3*size[2])/3.25))
    return model, st[model.faces].reshape(-1, 2)


def dressing():
    """Yield name, mesh, material, face-varying texture coordinates and smooth shading."""
    yield 'Wall', box((3.4, .04, 2.5), (.4, .691, .4)), 'Mortar', None, False
    yield 'Return', box((.04, 3.2, 2.5), (-.52, -.9, .4)), 'Mortar', None, False
    # The rest of the room only bounces light and shows in the steel.
    room = [box((3.4, 3.2, .04), (.4, -.9, 1.67)), box((3.4, .04, 2.5), (.4, -2.5, .4)),
            box((.04, 3.2, 2.5), (2.1, -.9, .4))]
    yield 'Room', join(room), 'Plaster', None, False
    rng = np.random.default_rng(41)
    back, side = [], []
    for z in range(14):
        for x in range(-5, 17):
            depth = rng.uniform(.0097, .0106)
            back.append(box((.097, depth, .097), (x*.1, .671-depth/2, z*.1+.05)))
        for y in range(18):
            depth = rng.uniform(.0097, .0106)
            side.append(box((depth, .097, .097), (-.5+depth/2, .607-y*.1, z*.1+.05)))
    for name, tiles, offset in (('Tiles', join(back), (-.05, 0)), ('ReturnTiles', join(side), (-.043, 0))):
        yield name, tiles, 'Glaze', flat(tiles.triangles, 'Glaze', offset), False

    shelf = join([box((1.8, .334, .032), (.4, .493, SHELF-.016)), box((1.8, .009, .128), (.4, .6555, .133))])
    yield 'Shelf', shelf, 'Inox', flat(shelf.triangles, 'Inox'), False
    hem = rod((-.5, .327, SHELF-.0075), (1.3, .327, SHELF-.0075), .0075)
    feet = [box((.045, .045, .0375), (x, y, .01875)) for x in (-.46, .29, 1.26) for y in (.37, .62)]
    yield 'Hem', join([hem, *feet]), 'Rail', None, True

    pot = lathe([[0, 0], [.126, 0], [.135, .003], [.14, .01], [.14, .022], [.14, .224], [.143, .227],
                 [.146, .23], [.145, .233], [.142, .234], [.14, .233], [.137, .228], [.137, .02],
                 [.132, .009], [.125, .006], [0, .006]], (.084, .48, SHELF), 112)
    yield 'Stockpot', pot, 'Inox', wrapped(pot, 'Inox', (.084, .48, SHELF), .14), True
    ears = []
    for x, end in ((-.047, -.101), (.215, .269)):
        ears += [rod((x, y, .237), (end, y, .262), .0057) for y in (.434, .526)]
        ears.append(rod((end, .434, .262), (end, .526, .262), .0057))
    yield 'Ears', join(ears), 'Rail', None, True

    # Bamboo steamer tiers and a woven lid, in the corner of the shelf.
    at = np.array([-.352, .492, SHELF])
    tiers = []
    for level in range(3):
        tall = .030 if level == 2 else .054
        profile = [[.094, 0], [.1035, 0], [.1035, .011], [.100, .012], [.100, tall-.012],
                   [.1035, tall-.011], [.1035, tall], [.094, tall], [.094, 0]]
        tiers.append(lathe(profile, at + [.002*level, -.003*level, .0555*level]))
    tiers = join(tiers)
    yield 'Steamers', tiers, 'Bamboo', wrapped(tiers, 'Bamboo', at, .1), True
    r = np.linspace(0, .096, 9)
    lid = lathe(np.column_stack((r, .013*(1-(r/.096)**2)))[::-1], at + [.004, -.006, .139])
    yield 'SteamerLid', lid, 'Weave', flat(lid.triangles, 'Weave'), True

    bowl = [[0, .004], [.038, .004], [.039, 0], [.044, 0], [.044, .008], [.051, .014], [.064, .024],
            [.085, .051], [.089, .063], [.088, .066], [.086, .067], [.084, .065], [.034, .015], [0, .015]]
    for number, (x, y, count) in enumerate([(-.168, .408, 3), (.577, .47, 5)]):
        lean = np.random.default_rng(number).uniform(-.0014, .0014, (count, 2))
        stack = [lathe(bowl, (x+lean[i, 0], y+lean[i, 1], SHELF+i*.025)) for i in range(count)]
        coordinates = []
        for i, item in enumerate(stack):
            st = wrapped(item, 'Glaze', (x, y, SHELF+i*.025), .08)
            st[:, 1] /= .068
            coordinates.append(st)
        yield f'Bowls{number}', join(stack), 'RiceWhite', np.concatenate(coordinates), True
    stack = [lathe(np.array(bowl)*[.72, .80], (.352, .415, SHELF+i*.021)) for i in range(4)]
    yield 'Lacquer', join(stack), 'Lacquer', None, True

    # Shallow ridges on the crock catch a thin reflection from the pass.
    crock = lathe([[0, 0], [.043, 0], [.046, .004], [.048, .015], [.052, .034], [.052, .105], [.05, .119],
                   [.053, .122], [.053, .126], [.05, .128], [.046, .126], [.046, .034], [.042, .012],
                   [0, .012]], (.434, .548, SHELF), 72)
    jar = [[0, 0], [.036, 0], [.043, .008], [.045, .05], [.040, .072], [.031, .080], [.033, .083],
           [.034, .088], [.020, .094], [.008, .097], [.010, .108], [0, .111]]
    jars = [lathe(jar, (x, y, SHELF), 72) for x, y in ((.752, .432), (.858, .474))]
    yield 'Crocks', join([crock, *jars]), 'SaltGlaze', None, True
    sticks, coordinates = [], []
    rng = np.random.default_rng(393)
    for count, radius in [(1, 0.), (7, .011), (13, .021)]:
        for angle in np.arange(count)*2*np.pi/count + radius*116:
            xy = radius*np.array([np.cos(angle), np.sin(angle)])
            length = rng.uniform(.227, .264)
            foot = np.array([.434, .548, SHELF+.012])
            stick = trimesh.creation.cylinder(.0035, height=length, sections=12)
            stick.apply_translation(foot + [0, 0, length/2])
            # Spread the tops while keeping every base flat on the interior.
            stick.vertices[:, :2] += xy*(1 + 1.78*(stick.vertices[:, 2:3]-foot[2])/length)
            sticks.append(stick)
            coordinates.append(along(stick, 'Bamboo', foot + [0, .1*len(sticks), 0], foot + [0, .1*len(sticks), 1]))
    yield 'Chopsticks', join(sticks), 'Bamboo', np.concatenate(coordinates), True

    # Ladles and a wire skimmer hang from a rail on the tiles.
    rail = [rod((-.44, .628, .505), (1.2, .628, .505), .006)]
    rail += [rod((x, .628, .505), (x, .662, .505), .005) for x in (-.4, .4, 1.15)]
    grips, coordinates = [], []
    for x, reach in ((-.235, .27), (.285, .28), (.50, .25), (.705, .29)):
        bottom = .487 - reach
        rail.append(trimesh.creation.torus(.0095, .0017, transform=trimesh.transformations.compose_matrix(
            translate=(x, .628, .4985), angles=(np.pi/2, 0, np.pi/2))))
        rail.append(rod((x, .628, .49), (x, .628, bottom), .0033))
        a, b = (x, .628, .478), (x, .628, .478-.11)
        grips.append(rod(a, b, .0085))
        coordinates.append(along(grips[-1], 'Bamboo', a, b))
        if x == .285:
            for radius in np.linspace(.008, .062, 9):
                rail.append(trimesh.creation.torus(radius, .0008 if radius < .06 else .0022,
                    major_sections=48, minor_sections=8, transform=trimesh.transformations.compose_matrix(
                        translate=(x, .626, bottom-.055), angles=(np.pi/2, 0, 0))))
            for turn in np.arange(8)*np.pi/8:
                arm = .062*np.array([np.cos(turn), 0, np.sin(turn)])
                rail.append(rod(np.array([x, .627, bottom-.055])-arm, np.array([x, .627, bottom-.055])+arm, .0008, 8))
        else:
            t = np.linspace(0, np.pi/2, 14)
            cup = np.column_stack((np.sin(t), -np.cos(t)))
            cup = lathe(np.vstack((.040*cup, .0385*cup[::-1])), sections=48)
            cup.apply_transform(trimesh.transformations.rotation_matrix(1.15, (1, 0, 0)))
            rail.append(cup.apply_translation((x, .592, bottom-.012)))
    yield 'Hooks', join(rail), 'Rail', None, True
    yield 'Grips', join(grips), 'Bamboo', np.concatenate(coordinates), True

    # Work in progress on the bench, left of the shaving stand.
    powder, grains = bench_flour()
    yield 'Flour', powder, 'Flour', None, True
    yield 'Grains', grains, 'Flour', None, False
    tub = np.array([-.262, .128, 0])
    steel = lathe([[0, 0], [.078, 0], [.084, .004], [.103, .066], [.107, .071], [.106, .0735], [.103, .073],
                   [.099, .066], [.081, .008], [0, .006]], tub)
    yield 'Tub', steel, 'Inox', wrapped(steel, 'Inox', tub, .1), True
    yield 'TubFlour', tub_flour(tub, .097, .046), 'Flour', None, True
    for number, (size, x, y, turn) in enumerate([((.060, .034, .031), -.045, .205, .35),
                                                 ((.056, .035, .030), .078, .235, -.2),
                                                 ((.058, .033, .032), .045, .135, .15)]):
        model, st = portion(size, (x, y, 0), turn, number)
        yield f'Portion{number}', model, 'dough', st, True

    a, b = np.array([-.17, -.105, .0235]), np.array([.165, -.045, .0235])
    axis = (b-a) / np.linalg.norm(b-a)
    pin = [rod(a, b, .0235, 48), rod(a - .052*axis, b + .052*axis, .0098, 28)]
    pin += [trimesh.creation.icosphere(subdivisions=3, radius=.0125).apply_translation(p)
            for p in (a - .052*axis, b + .052*axis)]
    pin = join(pin)
    yield 'RollingPin', pin, 'Bamboo', along(pin, 'Bamboo', a, b), True

    plate = join([box((.128, .088, .0012), (0, .052, 0)), box((.128, .006, .0032), (0, .010, 0))])
    grip = rod((-.066, 0, 0), (.066, 0, 0), .0115, 32)
    grain = along(grip, 'Bamboo', (-.066, 0, 0), (.066, 0, 0))
    brushed = flat(plate.triangles, 'Inox')
    # The grip lies on the bench and the far edge of the plate rests on the flour.
    pose = trimesh.transformations.compose_matrix(translate=(.262, -.262, .0117), angles=(-.071, 0, .42))
    yield 'ScraperPlate', plate.apply_transform(pose), 'Inox', brushed, False
    yield 'ScraperGrip', grip.apply_transform(pose), 'Bamboo', grain, True
