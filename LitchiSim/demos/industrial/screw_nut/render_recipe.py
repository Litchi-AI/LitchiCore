from __future__ import annotations

from litchisim.render import LightingSpec, ObjectSpec, RenderRecipe
from litchisim.render.blender import camera as cameras
from litchisim.render.blender import materials


RECIPE = RenderRecipe(
    objects=[
        ObjectSpec(name="bolt", material=materials.BRASS_BRUSHED),
        ObjectSpec(name="nut",  material=materials.STEEL_DARK),
    ],
    camera=cameras.SCREW_SIDE,
    lighting=LightingSpec("rim_3point", ground="dark_plate", exposure=-1.6),
    fps=30,
)
