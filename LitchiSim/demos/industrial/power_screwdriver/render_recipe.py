from __future__ import annotations

from litchisim.render import CameraSpec, LightingSpec, ObjectSpec, RenderRecipe
from litchisim.render.blender import materials


RECIPE = RenderRecipe(
    objects=[
        ObjectSpec("bottom_stop", material=materials.STEEL_DARK),
        ObjectSpec("fixed_nut", material=materials.BRASS_BRUSHED),
        ObjectSpec("screw", material=materials.GRIPPER_STEEL),
        ObjectSpec("screwdriver_handle", material=materials.NEUTRAL),
        ObjectSpec("screwdriver_bit", material=materials.NEUTRAL),
    ],
    camera=CameraSpec(
        location=(0.90, 0.90, 0.95),
        look_at=(0.0, 0.0, 0.33),
        lens_mm=58.0,
    ),
    lighting=LightingSpec("rim_3point", ground="dark_plate", exposure=-1.2),
    fps=30,
)
