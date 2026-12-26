"""Filming the moving material, Wuji links and loose knife from recorded poses."""

from functools import partial
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom, UsdLux

from demos.food.lime_slicing import surfaces as field
from demos.food.lime_slicing import visual
from demos.food.lime_slicing.arms import FPS
from litchisim.render.ovrtx.ego_camera import ego_camera
from litchisim.render.ovrtx.film import area_light
from litchisim.render.ovrtx.stage import render_usd

from . import motion


def camera(stage, view, aspect, indices):
    if view == "ego":
        return ego_camera(stage, __file__, aspect, indices)
    if view == "wide":
        return visual.camera(stage, view, aspect, indices)
    lens = UsdGeom.Camera.Define(stage, "/World/ReleaseCamera")
    lens.CreateClippingRangeAttr(Gf.Vec2f(0.002, 50.0))
    lens.CreateHorizontalApertureAttr(24.0 * aspect)
    lens.CreateVerticalApertureAttr(24.0)
    lens.CreateFocalLengthAttr(12.0 / np.tan(np.radians(31.0) / 2.0))
    op = lens.AddTransformOp()
    target = (-0.033, 0.0, 0.028)
    eye = (-0.010, -0.241, 0.228)
    if view == "board":
        eye = (0.017, -0.17, 0.453)
    if view == "detail":
        eye = (0.012, -0.219, 0.131)
        target = (-0.021, 0.0, 0.026)
    op.Set(
        Gf.Matrix4d()
        .SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0.0, 0.0, 1.0))
        .GetInverse()
    )


def coordinates(v, section):
    # Use the polar axis for the skin map. Map depth through the spongy
    # albedo into the pale annulus of the citrus texture. Deep cuts show pulp.
    rest = (v / motion.R)[:, [2, 0, 1]]
    if section:
        radius = np.linalg.norm(rest[:, 1:], axis=1)
        # Use the rind's local radius at each height so the cut retains its
        # green perimeter. The pith and juice stay in material coordinates.
        radial = radius / np.sqrt(np.maximum(1.0 - rest[:, 0] ** 2, 1e-6))
        r = np.where(radial < 0.75, 1.048 * radial, 0.786 + 0.686 * (radial - 0.75))
        r += 0.009 * np.sin(rest[:, 0] * 27 + rest[:, 1] * 17 + rest[:, 2] * 10)
        rest[:, 1:] *= (r / np.maximum(radius, 1e-8))[:, None]
    return rest


def build(dt, *, dex):
    if not dex:
        raise ValueError("Peeling requires the dexterous hands")
    return motion.build(dt)


class PrepCounter(visual.Counter):
    """Dark food-prep shells and nonreflective tool grips in the overhead view."""

    board_base = (204.0, 209.0, 184.0)

    def build(self):
        self.box([0, 0, -0.043], [1.68, 1.58, 0.050], (0.81, 0.84, 0.87), "vinyl")
        self.board()
        self.box(
            [-0.029, 0.268, -0.016],
            [0.347, 0.174, 0.004],
            (0.009, 0.012, 0.019),
            "rubber",
        )
        self.box(
            [-0.213, 0.268, -0.016],
            [0.006, 0.174, 0.004],
            (0.036, 0.037, 0.044),
            "satin",
        )

    def mesh(
        self, v, f, col=visual.STEEL, finish="steel", parent="/World/Bar", smooth=False
    ):
        if parent.startswith(("/World/l_", "/World/r_")):
            tip = parent.endswith(("distal", "sensor_frame"))
            col = (0.012, 0.016, 0.020) if tip else (0.023, 0.031, 0.043)
            finish = "rubber" if tip else "satin"
        elif parent == "/World/SlicingKnife" and finish == "blade":
            col = (0.62, 0.65, 0.67) if col[0] > 0.6 else (0.26, 0.27, 0.29)
        elif parent in ("/World/palm0", "/World/tool_body0") and finish != "steel":
            col = (0.031, 0.039, 0.044)
        return super().mesh(v, f, col, finish, parent, smooth)


def export(file, r, indices, view, aspect):
    visual.export(
        file,
        r,
        indices,
        view,
        aspect,
        optics=camera,
        counter=PrepCounter if view == "ego" else visual.Counter,
        hardware=build,
        fields=partial(field.surfaces, radii=motion.R, bottom=None),
        mesh_for=partial(field.material_mesh, project=coordinates),
    )


def shoot(
    r,
    output,
    *,
    python,
    view="hands",
    frames=None,
    spp=12,
    width=1152,
    height=768,
    device="cuda:0",
):
    if view != "ego":
        return visual.shoot(
            r,
            output,
            python=python,
            view=view,
            exporter=export,
            frames=frames,
            spp=spp,
            width=width,
            height=height,
            device=device,
        )

    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    indices = list(range(len(r["q"]))) if frames is None else frames
    file = output / "ego.usdc"
    export(file, r, indices, view, width / height)

    # Broad prep lights leave the cut face legible under the knife.
    layer = output / "ego_lights.usda"
    rig = Usd.Stage.CreateNew(str(layer))
    area_light(
        rig,
        "/Light/Softbox",
        (0.52, 0.35),
        (-0.36, 0.12, 0.49),
        (-0.043, 0.014, 0),
        3700,
        (0.935, 0.973, 1),
    )
    area_light(
        rig,
        "/Light/Fill",
        (0.6, 0.38),
        (0.36, -0.10, 0.44),
        (0, 0, 0),
        2200,
        (1, 0.96, 0.89),
    )
    area_light(
        rig,
        "/Light/Splash",
        (0.48, 0.11),
        (0.10, 0.23, 0.27),
        (-0.08, 0.04, 0),
        1800,
        (1, 0.985, 0.92),
    )
    UsdLux.DomeLight.Define(rig, "/Light/Dome").CreateIntensityAttr(160)
    rig.GetRootLayer().Save()
    return render_usd(
        file,
        output / view,
        start=0,
        end=len(indices) - 1,
        fps=FPS,
        resolution=(width, height),
        samples=spp,
        denoise=True,
        max_bounces=5,
        python=Path(python) if python else None,
        device=device,
        write_png=False,
        environment=layer,
        studio_lights=False,
    )
