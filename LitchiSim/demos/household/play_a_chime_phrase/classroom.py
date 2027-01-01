"""A quiet percussion room around the unmodified OVRTX capture."""

from collections import defaultdict

import numpy as np
from pxr import Usd, UsdLux
from scipy.spatial.transform import Rotation
from litchisim.render.ovrtx import film, solids
from .finishes import apply_finishes, palette


def _furniture(stage, materials):
    parts = defaultdict(list)

    def box(material, center, size, radius=.001):
        parts[material].append(solids.rounded_box(size, center, radius))

    box("ink", (0., -.65, -.784), (4., 2.18, .03))
    box("wall", (-1.47, -.48, .42), (.04, 1.85, 2.37))
    box("walnut", (0., -.505, -.117), (2.84, .04, .134))
    # Thin shelf and felt-backed acoustic slats on the existing wall.
    box("green", (-.02, .435, .40), (1.35, .020, .67))
    for x in np.arange(-.68, .66, .046):
        if -.30 < x < .10:
            continue
        box("maple", (x, .416, .40), (.026, .018, .665))
    box("maple", (.098, .316, .343), (.796, .182, .022), .002)
    box("maple", (-.22, .416, .291), (.038, .018, .108))
    for x in (-.22, .424):
        box("graphite", (x, .321, .318), (.02, .172, .028))
        box("graphite", (x, .401, .271), (.02, .012, .066))
    for i, color in enumerate(("wine", "linen", "green", "ink", "ochre", "ink", "linen")):
        x, height = -.247 + .036 * i, .216 + .013 * (i % 3)
        y = .254 + .003 * (i % 4)
        box(color, (x, y + .07, .354 + height / 2), (.034, .14, height))
        box("paper", (x, y - .0004, .391), (.023, .0008, .013))
    # Clothbound exercise books with projecting covers and a wrapped spine.
    for j, cover in enumerate(("green", "wine", "green")):
        x, y, z = .065 + .006 * j, .269 - j * .004, j * .021
        box("paper", (x + .001, y, z + .0105), (.20, .144, .017))
        for dz in (.001, .020):
            box(cover, (x, y, z + dz), (.208, .15, .002))
        box(cover, (x - .102, y, z + .0105), (.004, .15, .017))
        for level in (.005, .009, .0115, .016):
            box("linen", (x, y - .0721, z + level), (.196, .0002, .00025))
    box("paper", (.077, .261, .06325), (.198, .138, .0005))
    for band in (.214, .239, .264, .289):
        for line in range(5):
            box("ink", (.077, band + line * .0024, .06355), (.175, .00046, .0001))
    _pencil(parts, (.041, .247, .0677))
    _drum(parts, (-.363, .306, 0.))
    # A tabletop music rest. The staff lines are blank practice paper.
    tilt = Rotation.from_euler("x", -20, degrees=True).as_matrix()
    origin = (.259, .211, .01431)

    def rest(color, xyz, size):
        parts[color].append(solids.rounded_box(size, xyz, .0005).moved(origin, tilt))

    box("maple", (.259, .265, .006), (.146, .155, .012))
    rest("maple", (0, 0, .125), (.146, .008, .252))
    rest("maple", (0, -.013, .004), (.146, .018, .008))
    rest("paper", (0, -.005, .130), (.14, .002, .244))
    for row in range(8):
        for line in range(5):
            rest("ink", (0, -.0062, .038 + .024 * row + .002 * line), (.12, .0004, .00042))
    for material, group in parts.items():
        film.write_mesh(stage, f"/World/Room/{material}", *solids.merge(group),
                        material=materials[material], tile=(.36, .18))


def _pencil(parts, center):
    turn = Rotation.from_euler("y", 90, degrees=True).as_matrix()
    turn = Rotation.from_euler("z", 24, degrees=True).as_matrix() @ turn

    def piece(material, profile, sides=24):
        parts[material].append(solids.lathe(profile, sides).moved(center, turn))

    piece("ochre", [(.0041, -.046), (.0041, .078)], 6)
    piece("maple", [(.001, -.06), (.0041, -.046)], 6)
    piece("graphite", [(0, -.064), (.001, -.06)])
    piece("alloy", [(.0041, .078), (.0041, .087)])
    piece("felt", [(.0039, .087), (.0039, .093), (0, .093)])


def _drum(parts, center):
    """Small tunable hand drum stored on the back of the desk."""
    def rim(material, radius, z, height):
        profile = [(0, z), (radius - .001, z), (radius, z + .001),
                   (radius, z + height - .001), (radius - .001, z + height), (0, z + height)]
        parts[material].append(solids.lathe(profile).moved(center))

    rim("rubber", .088, 0., .006)
    rim("green", .086, .006, .093)
    rim("walnut", .089, .099, .014)
    rim("paper", .085, .113, .003)
    for phi in np.arange(8) * np.pi / 4:
        offset = np.array(center) + [.090 * np.cos(phi), .090 * np.sin(phi), 0.]
        lug = [(0., .037), (.004, .037), (.004, .060), (.0015, .060),
               (.0015, .104), (.003, .104), (.003, .112), (0, .112)]
        parts["alloy"].append(solids.lathe(lug, 16).moved(offset))
        for z in (.044, .109):
            a = np.array([np.cos(phi), np.sin(phi), 0.])
            base = center + .085 * a + [0., 0., z]
            parts["graphite"].append(solids.tube([base, base + .005 * a], .003))


def _light(stage):
    area = film.area_light
    area(stage, "/World/Window", (.78, .95), (.76, -.04, .74), (-.06, -.12, .02),
         3670, (.84, .93, 1.))
    for i, x in enumerate((-.447, -.284, -.081)):
        area(stage, f"/World/Skylight{i}", (.108, .252), (x, .297, .235), (0., -.02, .04),
             1000 if i == 1 else 790, (.87, .95, 1.))
    area(stage, "/World/Bounce", (1.2, .9), (-.36, -.85, .68), (-.11, -.07, .05),
         900, (.91, .94, 1.))
    sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
    sun.CreateAngleAttr(13.)
    sun.CreateIntensityAttr(1140.)
    sun.CreateColorAttr((1., .86, .70))
    sun.AddTransformOp().Set(film.matrix(film.look_at((1.6, .23, 1.2), (0., -.18, 0.))))
    dome = UsdLux.DomeLight.Define(stage, "/World/Ambient")
    dome.CreateIntensityAttr(103.)


def _lens(stage, camera, frames, fps):
    # Let the mallet leave its cradle before cutting to the bar plane.
    seconds = frames / fps
    pickup = seconds < 1.84
    # Two slow focus marks, independent of the head's rapid vertical strokes.
    travel = solids.smoothstep((seconds - 2.38) / 2.45)
    lift = solids.smoothstep((seconds - 4.87) / .80)
    focus = np.column_stack((-.098 + .133 * travel, -.015 * lift, .05 + .075 * lift))

    def shot(a, b):
        return np.where(pickup[:, None], a, b)

    film.film_camera(
        stage, f"/World/{camera}",
        shot((.55, -.79, .343), (.435, -.465, .337)),
        shot((-.105, -.216, .121), (-.021, -.049, .055)),
        shot((-.175, -.325, .12), focus),
        np.where(pickup, 39., 47.), np.where(pickup, 5., 8.),
    )


def dress(path, source, manifest, frames, camera):
    fps = float(manifest["fps"])
    stage = film.new_stage(path, frames=len(frames), fps=fps)
    materials = palette(stage, path.parent / "maps")
    apply_finishes(stage, Usd.Stage.Open(str(source)), manifest["objects"], materials)
    _furniture(stage, materials)
    _light(stage)
    if camera:
        _lens(stage, camera, frames, fps)
    stage.GetRootLayer().Save()
