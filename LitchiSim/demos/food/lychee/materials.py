"""Render materials of the lychee film. Parts without texture coordinates use the object-space finish of surfaces.mdl."""
from __future__ import annotations

from pathlib import Path

from pxr import UsdShade

from litchisim.render.ovrtx.film import omni_surface
from litchisim.render.ovrtx.usd import set_mdl_surface

SURFACES = Path(__file__).resolve().with_name('surfaces.mdl')
ROOMS = Path(__file__).resolve().parents[3] / 'data/runtime/sets/home_rooms'

FINISHES = dict(
    arm_white=dict(base_color=(.78, .78, .76), roughness=.34, smudge=.10, smudge_frequency=130., mottle=.025, coat=.25,
                   coat_roughness=.12, edge_radius=.0006),
    arm_grey=dict(base_color=(.18, .18, .178), roughness=.42, smudge=.10, smudge_frequency=160., mottle=.04, edge_radius=.0005),
    arm_dark=dict(base_color=(.018, .018, .020), roughness=.42, smudge=.10, smudge_frequency=160., mottle=.04, edge_radius=.0005),
    carrier=dict(base_color=(.060, .058, .056), roughness=.5, smudge=.10, smudge_frequency=60., mottle=.05, edge_radius=.0008),
    hand_shell=dict(base_color=(.56, .57, .585), metalness=.55, roughness=.35, smudge=.07, smudge_frequency=300., mottle=.03,
                    mottle_frequency=180., grain_strength=.12, grain_frequency=9000., edge_radius=.00022),
    hand_joint=dict(base_color=(.040, .041, .044), metalness=.5, roughness=.42, smudge=.08, smudge_frequency=300., mottle=.03,
                    edge_radius=.00022),
    hand_rubber=dict(base_color=(.020, .021, .023), roughness=.5, specular=.6, smudge=.10, smudge_frequency=500., mottle=.02,
                     mottle_frequency=300., grain_strength=.25, grain_frequency=14000., edge_radius=.0002),
    paint=dict(base_color=(.185, .22, .19), roughness=.42, smudge=.10, mottle=.03, mottle_frequency=3., smudge_frequency=9.,
               edge_radius=.001),
    trim=dict(base_color=(.80, .79, .75), roughness=.38, smudge=.08, smudge_frequency=12., mottle=.02),
    stone=dict(base_color=(.42, .40, .37), stain_color=(.30, .29, .27), stain=.5, roughness=.28, smudge=.1, mottle=.10,
               mottle_frequency=60., smudge_frequency=14.),
    tile=dict(base_color=(.40, .41, .37), roughness=.14, smudge=.06, mottle=.06, mottle_frequency=9., coat=.6,
              coat_roughness=.04),
    blue_glaze=dict(base_color=(.12, .22, .33), roughness=.2, smudge=.06, mottle=.12, coat=.7, coat_roughness=.06),
    terracotta=dict(base_color=(.50, .25, .15), roughness=.75, smudge=.1, mottle=.15, mottle_frequency=30.),
    steel=dict(base_color=(.72, .71, .69), metalness=1., roughness=.28, smudge=.12),
    brass=dict(base_color=(.78, .58, .30), metalness=1., roughness=.3, smudge=.15),
    lemon=dict(base_color=(.70, .46, .07), stain_color=(.62, .50, .08), stain=.5, roughness=.42, mottle=.08, mottle_frequency=40.,
               grain_strength=.5, grain_frequency=500.),
    bark=dict(base_color=(.20, .125, .075), stain_color=(.36, .28, .19), stain=.8, roughness=.8, specular=.35, mottle=.3,
              mottle_frequency=300., grain_strength=1.2, grain_frequency=900.),
)


class Looks:
    """Every material of the film, as attributes."""

    def __init__(self, stage, maps):
        self.stage, self.maps = stage, maps
        for name, finish in FINISHES.items():
            setattr(self, name, self._mdl(name, str(SURFACES), 'Handled', finish))
        self.glass = self._mdl('glass', 'OmniGlass.mdl', 'OmniGlass', dict(glass_color=(.97, .985, .98), glass_ior=1.5))
        self.water = self._mdl('water', 'OmniGlass.mdl', 'OmniGlass', dict(glass_color=(.99, 1., 1.), glass_ior=1.333))
        self.oak, self.floor, self.walnut = (
            self._textured(name, *(ROOMS / f'textures/{name}/{name}_{kind}_2k.jpg' for kind in ('diff', 'nor_gl')),
                           specular_reflection_weight=gloss)
            for name, gloss in (('oak_veneer_01', .7), ('wood_floor', .6), ('walnut_veneer', .6)))
        self.plaster = omni_surface(
            stage, '/World/Looks/plaster', diffuse_reflection_weight=1., diffuse_reflection_color=(.70, .66, .58),
            geometry_normal_image=ROOMS / 'textures/painted_plaster_wall/painted_plaster_wall_nor_gl_2k.jpg',
            specular_reflection_weight=.3, specular_reflection_roughness=1.)
        self.table = self._baked('table', geometry_normal_strength=.8, specular_reflection_weight=.7)
        self.leaf = self._baked('leaf', specular_reflection_weight=.9, specular_reflection_roughness=.28)
        self.linen = self._baked('linen', specular_reflection_weight=.12, specular_reflection_roughness=.8,
                                 diffuse_reflection_roughness=.6)
        self.sheer = omni_surface(
            stage, '/World/Looks/sheer', diffuse_reflection_weight=1., diffuse_reflection_color=(.90, .89, .86), thin_walled=True,
            enable_diffuse_transmission=True, subsurface_weight=.6, subsurface_transmission_color=(.95, .94, .90),
            subsurface_scattering_color=(.95, .94, .90), specular_reflection_weight=.05, specular_reflection_roughness=.9)
        self.rinds = [self._textured(f'rind_{i}', maps[f'rind_{i}_color'], maps['rind_normal'], specular_reflection_weight=.55,
                                     specular_reflection_roughness=.46, diffuse_reflection_roughness=.3) for i in range(3)]
        wet = dict(specular_reflection_weight=1., specular_reflection_roughness=.16, specular_reflection_ior=1.36)
        self.membrane = self._baked('membrane', **wet, coat_weight=1., coat_roughness=.06, coat_ior=1.4,
                                    coat_normal_image=maps['membrane_normal'], coat_normal_strength=2.)
        self.section = omni_surface(
            stage, '/World/Looks/section', diffuse_reflection_weight=.72, diffuse_reflection_color_image=maps['section_color'],
            specular_reflection_weight=.8, specular_reflection_roughness=.30)
        # Milky jelly: most of the light enters and scatters on its way to the stone, under a wet film over wrinkled skin.
        self.aril = omni_surface(
            stage, '/World/Looks/aril', diffuse_reflection_weight=1., diffuse_reflection_color_image=maps['aril_color'],
            enable_specular_transmission=True, specular_transmission_weight=.80, specular_transmission_scattering_depth=.013,
            specular_transmission_color=(.90, .885, .79), specular_transmission_scattering_color=(.95, .95, .92),
            specular_reflection_weight=1., specular_reflection_roughness=.25, specular_reflection_ior=1.36,
            geometry_normal_image=maps['aril_normal'], geometry_normal_strength=1.,
            coat_weight=1., coat_roughness=.05, coat_ior=1.5, coat_normal_image=maps['aril_normal'], coat_normal_strength=1.)

        self.seed = omni_surface(
            stage, '/World/Looks/seed', diffuse_reflection_weight=1., diffuse_reflection_color=(.075, .028, .012),
            specular_reflection_weight=1., specular_reflection_roughness=.25)

    def _mdl(self, name, source, identifier, inputs):
        material = UsdShade.Material.Define(self.stage, f'/World/Looks/{name}')
        set_mdl_surface(material, f'/World/Looks/{name}/Surface', source, identifier, inputs)
        return material

    def _textured(self, name, colour, normal, **inputs):
        """A matte surface with colour and relief; ``inputs`` may add gloss."""
        matte = dict(diffuse_reflection_weight=1., diffuse_reflection_color_image=colour, geometry_normal_image=normal,
                     specular_reflection_roughness=1.)
        return omni_surface(self.stage, f'/World/Looks/{name}', **matte | inputs)

    def _baked(self, name, **inputs):
        return self._textured(name, self.maps[f'{name}_color'], self.maps[f'{name}_normal'], **inputs)
