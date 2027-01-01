"""Presentation layer for a recorded sort. Distances are in metres."""

from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux, UsdShade

from . import surfaces
from .usd import _round_box, _view, make_mesh, material
from .workcell import FEED, RACK_Y, SLOTS


def _lights(stage):
    sky = UsdLux.DomeLight.Define(stage, "/World/Station/Sky")
    sky.CreateIntensityAttr(368.)
    sky.CreateColorAttr(Gf.Vec3f(.78, .87, 1.))
    sun = UsdLux.DistantLight.Define(stage, "/World/Station/HighWindow")
    sun.CreateAngleAttr(15.)
    sun.CreateIntensityAttr(875.)
    sun.CreateColorAttr(Gf.Vec3f(1., .94, .855))
    sun.AddTransformOp().Set(_view((-1.4, -1.55, 2.), (0., 0., 0.)))
    for slot in SLOTS.values():
        light = UsdLux.RectLight.Define(stage, f"/World/Station/Strip{slot.number}")
        light.CreateWidthAttr(.147)
        light.CreateHeightAttr(.021)
        light.CreateIntensityAttr(9200.)
        light.CreateNormalizeAttr(False)
        light.CreateColorAttr(Gf.Vec3f(.92, .963, 1.))
        light.AddTransformOp().Set(_view((.665, slot.y, slot.floor + .184), (.467, slot.y, slot.floor)))
        # A soft strip at the front corner for the close camera setups.
        fill = UsdLux.RectLight.Define(stage, f"/World/Station/Fill{slot.number}")
        fill.CreateWidthAttr(.119)
        fill.CreateHeightAttr(.050)
        fill.CreateNormalizeAttr(False)
        fill.CreateColorAttr(Gf.Vec3f(1., .975, .945))
        fill.CreateIntensityAttr(0.)
        fill.AddTransformOp().Set(_view((.462, slot.y + .056, slot.floor + .180),
                                       (.462, slot.y, slot.floor + .040)))
    # Just above the closing camera, so parcel shadows fall in beneath them.
    front = UsdLux.RectLight.Define(stage, "/World/Station/ShelfFront")
    front.CreateWidthAttr(.34)
    front.CreateHeightAttr(.10)
    front.CreateNormalizeAttr(False)
    front.CreateColorAttr(Gf.Vec3f(1., .972, .935))
    front.CreateIntensityAttr(0.)
    front.AddTransformOp().Set(_view((.045, RACK_Y - .02, 1.375), (.49, RACK_Y, 1.02)))
    for name, eye, aim, w, h, power, rgb in (
        ("LoadingDoor", (-.76, -2.05, 2.18), (.32, -.16, .78), 1.45, 1.84, 1850., (1., .91, .79)),
        ("Overhead", (.82, -.15, 2.15), (.22, -.04, .89), .31, 2.20, 1450., (.82, .94, 1.)),
        ("SealLight", (.49, .27, 1.36), (.257, -.865, .754), .76, .121, 2600., (.84, .93, 1.)),
        ("Bounce", (-1.64, 1.03, 1.75), (.36, .40, 1.), 1.74, 1.20, 895., (.79, .89, 1.)),
        ("Task", (-.34, .68, 1.19), (.50, .68, 1.03), .76, .29, 1630., (1., .96, .86)),
    ):
        lamp = UsdLux.RectLight.Define(stage, "/World/Station/" + name)
        lamp.CreateWidthAttr(w)
        lamp.CreateHeightAttr(h)
        lamp.CreateIntensityAttr(power)
        lamp.CreateNormalizeAttr(False)
        lamp.CreateColorAttr(Gf.Vec3f(*rgb))
        lamp.AddTransformOp().Set(_view(eye, aim))


def _review(stage, events, motion):
    """Keep the grasp and the release in continuous, separately focused shots."""
    camera = UsdGeom.Camera.Get(stage, "/World/Review")
    # USD lens lengths and film back are in tenths of a stage unit.
    camera.CreateHorizontalApertureAttr(.36)
    camera.CreateVerticalApertureAttr(.2025)
    transform = camera.GetOrderedXformOps()[0]
    focus = camera.CreateFocusDistanceAttr()
    aperture = camera.CreateFStopAttr()
    fills = [UsdLux.RectLight.Get(stage, f"/World/Station/Fill{n}").GetIntensityAttr()
             for n in SLOTS]
    strips = [UsdLux.RectLight.Get(stage, f"/World/Station/Strip{n}").GetIntensityAttr()
              for n in SLOTS]
    front = UsdLux.RectLight.Get(stage, "/World/Station/ShelfFront").GetIntensityAttr()
    grip = motion["right_grasp_position_m"]
    phase = motion["phase"]
    starts = np.flatnonzero((phase == "pick_approach") & (np.roll(phase, 1) != phase))
    for frame in range(1, int(stage.GetEndTimeCode()) + 1):
        t = min(frame - 1, len(phase) - 1)
        i = max(0, np.searchsorted(starts, t, side="right") - 1)
        slot = SLOTS[events[i]["slot"]]
        action = phase[t]
        mailer = events[i]["product"].startswith("poly_")
        close = action in ("lower_into_slot", "unclamp", "open_hand", "retract")
        finish = action == "complete" or (i == len(events)-1 and action in ("park", "settle"))
        if finish:
            eye, target, lens, stop = (.112, RACK_Y, 1.290), (.401, RACK_Y, 1.126), 15.1, 11.
        elif frame == 1 or action.startswith("pick_") or action in ("pinch", "lift", "lift_settle"):
            y = FEED[i][1]
            z = .798 + (.72 if action.startswith("lift") else .14) * max(0., grip[t, 2] - .77)
            target = (.266, y + .025, z)
            eye, lens, stop = np.add(target, (-.121, -.552, .234)), 53., 7.1
        elif action in ("carry_ready", "walk_to_reader"):
            eye, target, lens, stop = (.84, -2.40, 1.44), (.161, -.498, .968), 44., 5.6
        elif action in ("present", "scan", "leave_reader"):
            eye, target, lens, stop = (.035, -.98, 1.334), (.339, -.204, 1.054), 50., 6.3
        elif close:
            if mailer:
                eye = (.384, slot.y + .078, slot.floor + .156)
                target, lens = (.492, slot.y - .004, slot.floor + .077), 17.5
            else:
                eye = (.374, slot.y + .073, slot.floor + .054)
                # Ease down with the grip, then hold on the lower pad and shelf.
                lead = max(0., grip[t, 2] - slot.floor - .072) if action == "lower_into_slot" else 0.
                target, lens = (.482, slot.y + .009, slot.floor + .058 + .6 * lead), 13.5
            stop = 13.
        elif action in ("insert", "park", "settle"):
            if mailer:
                target = (.394, slot.y, slot.floor + .099)
                eye, lens = (.129, slot.y + .150, slot.floor + .245), 22.
            else:
                target = (.418, slot.y, slot.floor + .085)
                eye, lens = (-.05, slot.y - .184, slot.floor + .255), 33.
            stop = 8.
        else:
            eye, target, lens, stop = (-1.73, -2.86, 1.69), (.22, -.04, .68), 35., 6.3
        # The shelf camera has a fixed bounce source for the entire take.
        # Switch lighting setups only at cuts, never during a release.
        lit = close or (mailer and action in ("insert", "park", "settle"))
        for n, fill, strip in zip(SLOTS, fills, strips):
            fill.Set(2400. if finish else 3600. if lit and n == slot.number else 0., frame)
            strip.Set(900. if finish else 9200., frame)
        front.Set(6000. if finish else 0., frame)
        transform.Set(_view(eye, target), frame)
        camera.GetFocalLengthAttr().Set(lens * .01, frame)
        focus.Set(float(np.linalg.norm(np.subtract(target, eye))), frame)
        aperture.Set(stop, frame)


def _finishes(stage):
    for name, color, roughness, metal in (
        ("G1Silver", (.61, .625, .62), .27, .23),
        ("G1Carbon", (.021, .029, .036), .27, .34),
        ("WujiPads", (.029, .074, .103), .57, .01),
        ("liner", (.345, .41, .44), .52, .11),
        ("graphite", (.042, .068, .084), .39, .22),
        ("feed", (.052, .097, .115), .52, .04),
        ("porcelain", (.43, .48, .47), .31, .14),
        ("ochre", (.37, .089, .016), .42, .21),
        ("powder_dark", (.026, .052, .084), .4, .26),
        ("steel", (.34, .383, .43), .29, .79),
        ("lens", (.004, .022, .046), .095, .38),
        ("kraft", (.31, .171, .087), .87, 0.),
        ("kraft_light", (.45, .287, .157), .78, 0.),
        ("packing_tape", (.31, .178, .075), .246, .02),
        ("wall", (.22, .27, .29), .85, 0.),
    ):
        material(stage, name, color, roughness, metal)
    back = material(stage, "BackPanel", (.21, .27, .29), .59, .03)
    UsdShade.MaterialBindingAPI(stage.GetPrimAtPath("/World/Fixtures/shelf_back")).Bind(back)


def _set(stage):
    def box(name, pos, size, finish, radius=.002):
        pts, faces = _round_box(size, radius)
        look = UsdShade.Material.Get(stage, "/World/Materials/" + finish)
        make_mesh(stage, "/World/Station/" + name, pts + pos, faces, look)

    # Cable follows the rear of the existing scanner mast into a grommet.
    box("Grommet", (.64, -.204, .779), (.036, .031, .006), "rubber")
    box("Plug", (.602, -.204, 1.20), (.026, .017, .016), "graphite")
    for i, z in enumerate((.905, 1.088)):
        box(f"Clip{i}", (.606, -.204, z), (.027, .018, .008), "rubber")
    for i in range(4):
        box(f"FootBolt{i}", (.582 + .036 * (-1)**i, -.204 + .036 * (-1)**(i//2), .803),
            (.009, .009, .004), "graphite")
    box("ReaderBand", (.405, -.204, 1.156), (.090, .088, .003), "rubber")
    for i in range(2):
        box(f"Pin{i}", (.374 + .062*i, -.248, 1.175), (.005, .003, .005), "steel")
    u = np.linspace(0., 1., 42)
    x = .612 + .028*(1.-u)**8 + .030*(u**8-u**36)
    z = .779 + .421*(u + u**8*(1.-u))
    angle = np.arctan2(np.gradient(x), np.gradient(z))
    rings = np.linspace(0., 2*np.pi, 12, endpoint=False)
    curve = np.column_stack((x, np.full_like(x, -.204), z))
    radial = np.column_stack((np.cos(angle), np.zeros_like(angle), -np.sin(angle)))
    point = curve[:, None] + .0036 * (radial[:, None]*np.cos(rings)[:, None]
                                      + np.outer(np.sin(rings), (0., 1., 0.)))
    index = np.arange(len(u)*len(rings)).reshape(len(u), -1)
    nxt = np.roll(index, -1, axis=1)
    quad = np.stack((index[:-1], nxt[:-1], nxt[1:], index[1:]), axis=-1).reshape(-1, 4)
    faces = quad[:, [0, 1, 2, 0, 2, 3]].reshape(-1, 3)
    make_mesh(stage, "/World/Station/Cable", point.reshape(-1, 3), faces,
              UsdShade.Material.Get(stage, "/World/Materials/rubber"), smooth=True)

    # Guarded service door and cable raceway on the end wall.
    for j in range(2):
        x = -.88 + j * .606
        box(f"Door{j}", (x, 1.594, 1.07), (.6, .049, 2.14), "powder_dark")
        box(f"Kick{j}", (x, 1.566, .20), (.59, .008, .30), "galvanized")
        box(f"Window{j}", (x, 1.566, 1.46), (.37, .014, .53), "steel")
        box(f"Pane{j}", (x, 1.554, 1.46), (.33, .012, .49), "lens")
        box(f"Pull{j}", (x + (1 - 2*j) * .223, 1.538, 1.02), (.032, .085, .20), "steel")
    for j in range(5):
        box(f"Joint{j}", (-1.31 + .654*j, 1.611, 1.39), (.014, .015, 2.56), "galvanized")
    box("Trunk", (.51, 1.572, 1.40), (.071, .084, 2.52), "galvanized")
    box("Service", (.51, 1.503, 1.32), (.36, .104, .42), "powder_dark")
    box("Panel", (.51, 1.441, 1.32), (.34, .023, .40), "wall_panel")
    box("Latch", (.384, 1.424, 1.32), (.022, .016, .069), "steel")
    box("Return", (-2.5, 1.65, 1.48), (1.70, .06, 3.10), "wall")
    box("BaseReturn", (-2.5, 1.597, .078), (1.70, .029, .156), "powder_dark")
    box("EndWall", (-3.34, -.61, 1.48), (.06, 4.5, 3.1), "wall_panel")
    box("Lintel", (-.577, 1.57, 2.159), (1.275, .09, .044), "steel")
    for i in range(4):
        box(f"Pipe{i}", (-2.96+.39*i, 1.612, 1.401), (.012, .02, 2.5), "galvanized")
        box(f"Slit{i}", (.587, 1.427, 1.426-i*.020), (.127, .006, .008), "powder_dark")
    box("Corner", (.818, 1.578, .526), (.134, .084, .988), "ochre")
    for i in range(3):
        box(f"Band{i}", (.818, 1.534, .95-.155*i), (.135, .008, .063), "powder_dark")
    for bay, y in enumerate((-.91, .33)):
        for j, z in enumerate((.149, .614, 1.079, 1.544, 2.009)):
            for side in (0, 1):
                p = f"End{bay}_{j}_{side}"
                dy = y + (side * 2 - 1) * .558
                box(p, (1.006, dy, z - .038), (.013, .103, .095), "ochre")
                for k in (-1, 1):
                    box(p + f"Bolt{k+1}", (.997, dy, z - .037 + k * .026), (.006, .014, .014), "steel")


def environment(out, manifest):
    """Cache a USD override beside the capture for all views and segments."""
    folder = out / "station"
    folder.mkdir(exist_ok=True)
    layer = folder / "station.usdc"
    source = out / "put-wall.usdc"
    inputs = (source, out / manifest["trajectory"], out / "simulation.json", Path(__file__), Path(surfaces.__file__))
    if layer.exists() and layer.stat().st_mtime > max(path.stat().st_mtime for path in inputs):
        return layer
    stage = Usd.Stage.Open(str(source))
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.SetTimeCodesPerSecond(manifest["fps"])
    stage.SetFramesPerSecond(manifest["fps"])
    _lights(stage)
    _finishes(stage)
    surfaces.parcels(stage, folder, manifest["sorted"])
    surfaces.workcell(stage, folder)
    _set(stage)
    with np.load(out / manifest["trajectory"]) as track:
        _review(stage, manifest["sorted"], track)
    stage.GetSessionLayer().Export(str(layer))
    return layer
