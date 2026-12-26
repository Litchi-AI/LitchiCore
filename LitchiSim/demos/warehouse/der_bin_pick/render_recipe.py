from __future__ import annotations

from litchisim.render import LightingSpec, LineSpec, RenderRecipe
from litchisim.render.blender import camera as cameras
from litchisim.render.blender import materials


RECIPE = RenderRecipe(
    lines=[
        LineSpec(name="ropes",
                 material=materials.JUTE,
                 target_index=0,
                 target_material=materials.JUTE_TARGET),
    ],
    camera=cameras.DER_BIN,
    lighting=LightingSpec("industrial", ground="warm_wood"),
    fps=30,
)
