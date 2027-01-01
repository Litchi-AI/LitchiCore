"""Living-room set for the remote replay. All scene coordinates are metres."""

import numpy as np
import trimesh as tm
from pxr import Usd, UsdGeom, UsdLux

from litchisim.render.ovrtx.film import area_light
from litchisim.render.ovrtx.workshop import tube

WALNUT = (0.255, 0.123, 0.055)
OAT = (0.69, 0.59, 0.45)
BLUE = (0.045, 0.14, 0.165)
SLATE = (0.089, 0.14, 0.165)
EMBER = (0.49, 0.127, 0.045)
BRASS = (0.59, 0.36, 0.14)
PEWTER = (0.04, 0.052, 0.057)
# Name, title, bottom, thickness, cover, x and y.
BOOKS = (
    ("ochre", "Forms in Nature", 0, 0.023, EMBER, 0.094, 0.264),
    ("lagoon", "COLOUR   AND   LIGHT", 0.023, 0.016, BLUE, 0.087, 0.273),
)


def living_room(sc):
    sc.parent = "/World/Room"
    UsdGeom.Xform.Define(sc.s, sc.parent)

    def block(p, size, color, finish="rubber"):
        sc.box(p, size, color, finish)

    # Floor is at -0.80, the worktop at 0. Cabinet stands against the back wall.
    block([0, 1.80, 0.60], [6, 0.10, 2.8], (0.62, 0.59, 0.53))
    block([-1.90, -0.65, 0.60], [0.10, 4.8, 2.8], (0.56, 0.53, 0.44))
    block([0, 1.74, -0.752], [3.7, 0.02, 0.096], OAT)
    block([-1.84, -0.65, -0.752], [0.02, 4.8, 0.096], OAT)
    block([0, 1.51, -0.75], [1.65, 0.34, 0.10], PEWTER)
    for z in [-0.684, -0.513, -0.342]:
        block([0, 1.52, z], [1.82, 0.44, 0.032], WALNUT)
    for x in [-0.89, -0.33, 0.33, 0.89]:
        for z in [-0.5985, -0.4275]:
            block([x, 1.52, z], [0.026, 0.432, 0.139], WALNUT, "upright")
    for x in [-0.61, 0.61]:
        block([x, 1.287, -0.513], [0.545, 0.025, 0.326], BLUE)
        block([x, 1.268, -0.393], [0.11, 0.013, 0.009], BRASS, "metal")
    block([0, 1.493, -0.472], [0.456, 0.34, 0.05], PEWTER, "")
    block([0, 1.50, -0.319], [0.53, 0.26, 0.014], PEWTER)
    block([0, 1.51, -0.255], [0.12, 0.06, 0.114], PEWTER)
    block([0, 1.51, 0.18], [1.32, 0.055, 0.756], (0.011, 0.013, 0.017))
    block([0, 1.481, 0.18], [1.302, 0.003, 0.738], (0.016, 0.022, 0.026), "screen")

    # Narrow oak slats behind the display and a framed print above the sofa.
    for i in range(23):
        block([-1.34 + i * 0.029, 1.737, 0.697], [0.021, 0.026, 2.046], WALNUT, "upright")
    block([-1.835, 0.348, 0.721], [0.03, 0.915, 1.105], WALNUT)
    block([-1.818, 0.348, 0.721], [0.004, 0.877, 1.067], OAT)
    block([-1.815, 0.348, 0.721], [0.002, 0.718, 0.89], BLUE)
    sc.disk([-1.813, 0.32, 0.76], 0.236, 0.002, EMBER, "rubber", "x", n=80)
    for i in range(8):
        block([-1.811, 0.348, 0.37 + 0.029 * i], [0.002, 0.716, 0.006], OAT)

    # A low fabric sofa with a continuous plinth and separate seat cushions.
    block([-1.406, 0.01, -0.715], [0.65, 1.92, 0.17], PEWTER)
    block([-1.406, 0.01, -0.56], [0.75, 2.14, 0.14], SLATE)
    sphere = tm.creation.icosphere(subdivisions=4)
    cushion = sphere.vertices
    padded = np.sign(cushion) * np.abs(cushion) ** 0.23
    faces = sphere.faces
    for y in [-0.482, 0.502]:
        for center, size in [
            ([-1.331, y, -0.393], [0.60, 0.98, 0.194]),
            ([-1.705, y, -0.176], [0.148, 0.98, 0.628]),
        ]:
            sc.mesh(center + padded * size / 2, faces, SLATE, "rubber", smooth=True)
    for y in [-1.017, 1.037]:
        sc.mesh(
            [-1.406, y, -0.303] + padded * [0.375, 0.043, 0.187],
            faces, SLATE, "rubber", smooth=True,
        )

    # A glazed cup, tea, and a cork coaster. All heights measured from the desk.
    x, y = -0.105, 0.222
    sc.disk([x, y, 0.0025], 0.056, 0.005, (0.32, 0.158, 0.064), "rubber", n=96)
    profile = np.array([
        [0, 6], [26, 6], [27, 5], [30, 5], [31, 7], [34, 9], [38, 17],
        [40, 32], [42, 87], [41.6, 88.3], [40.3, 89], [39, 88.7], [38, 87],
        [36, 31], [33, 20], [29, 14], [0, 14],
    ]) * 0.001
    cup = tm.creation.revolve(profile, sections=96)
    sc.mesh(cup.vertices + [x, y, 0], cup.faces, BLUE, "glaze", smooth=True)
    sc.disk([x, y, 0.071], 0.0374, 0.001, (0.041, 0.012, 0.003), "screen", n=96)
    angle = np.linspace(-1.60, 1.60, 40)

    handle = np.c_[
        x - 0.038 - 0.032 * np.cos(angle),
        np.full_like(angle, y),
        0.048 + 0.026 * np.sin(angle),
    ]
    sc.mesh(*tube(handle, 0.0054, 14), BLUE, "glaze", smooth=True)
    for book, _, z, h, cover, x, y in BOOKS:
        for face in [z + 0.001, z + h - 0.001]:
            block([x, y, face], [0.226, 0.152, 0.002], cover, book)
        block([x, y, z + h / 2], [0.22, 0.145, h - 0.004], OAT)
        block([x, y - 0.07425, z + h / 2], [0.226, 0.0035, h - 0.004], cover, book)
        for end in (-0.095, 0.095):
            block([x + end, y - 0.0761, z + h / 2], [0.002, 0.0002, h - 0.004], BRASS, "metal")
    sc.parent = "/World"


def daylight(folder):
    """A large side window with a warm reading light and ceiling bounce."""
    path = folder / "lighting.usda"
    env = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(env, 1.0)
    UsdGeom.SetStageUpAxis(env, UsdGeom.Tokens.z)
    sky = UsdLux.DomeLight.Define(env, "/DeskLighting/Sky")
    sky.CreateIntensityAttr(305)
    sky.CreateColorAttr((0.86, 0.935, 1.0))
    for name, position, size, intensity, tint in [
        ("Recess", (-0.087, -0.036, 0.138), (0.076, 0.066), 6550, (1, 0.94, 0.82)),
        ("Sill", (-0.033, 0.098, 0.139), (0.135, 0.046), 4850, (0.92, 0.97, 1)),
        ("Reflector", (0.025, -0.148, 0.162), (0.26, 0.106), 2000, (0.89, 0.956, 1)),
        ("Window", (-0.88, 0.58, 1.03), (1.28, 1.46), 4750, (0.91, 0.96, 1.0)),
        ("ReadingLamp", (0.36, -0.48, 0.62), (0.34, 0.27), 4050, (1, 0.86, 0.72)),
        ("Ceiling", (0.24, 0.31, 1.68), (1.6, 1.6), 755, (1, 0.94, 0.86)),
    ]:
        area_light(env, "/DeskLighting/" + name, size, position, (0, 0, 0), intensity, tint)
    # Light only the recessed spring and rivet. A nearby unlinked light would
    # blow out the pad of the middle finger when it passes above the recess.
    strip = area_light(
        env, "/DeskLighting/Strip", (0.032, 0.039), (-0.042, -0.002, 0.050),
        (-0.025, -0.009, 0.016), 12500, (1.0, 0.94, 0.87),
    )
    link = UsdLux.LightAPI(strip.GetPrim()).GetLightLinkCollectionAPI()
    link.CreateIncludeRootAttr(False)
    link.CreateIncludesRel().SetTargets(["/World.collection:terminals"])
    env.GetRootLayer().Save()
    return path
