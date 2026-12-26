"""OmniSurface inputs of every surface in the picture. Colours are linear reflectances; ``Path`` values are textures."""
from __future__ import annotations

from pathlib import Path

from litchisim.render.finish import linear

ROOMS = Path(__file__).resolve().parents[3]/'data/runtime/sets/home_rooms/textures'

# Metres covered by one repeat of a tiled texture; unlisted looks have none, or their own coordinates.
TILE = dict(black=.12, header=.12, cap=.12, ball=.12, arm_dark=.12, arm_white=.3, arm_grey=.3, carrier=.3, hand_shell=.16,
            hand_joint=.12, tile=.9, waffle=.06)


def _inputs(colour, roughness, more):
    """``colour`` and ``roughness`` are each a value or a texture."""
    return {'diffuse_reflection_color'+'_image'*isinstance(colour, Path): colour,
            'specular_reflection_roughness'+'_image'*isinstance(roughness, Path): roughness, **more}


def paint(colour, roughness, weight=1., **more):
    return _inputs(colour, roughness, dict(diffuse_reflection_weight=weight, **more))


def metal(colour, roughness, metalness=1., **more):
    return _inputs(colour, roughness, dict(metalness=metalness, **more))


def veneer(name, weight=.9, **more):
    base = ROOMS/name
    return paint(base/f'{name}_diff_2k.jpg', base/f'{name}_rough_2k.jpg', weight,
                 geometry_normal_image=base/f'{name}_nor_gl_2k.jpg', **more)


def machine_looks(maps):
    """The machine, the cup, the robot and the serve."""
    panel, plastic, shell, cup = (maps[k] for k in ('panel', 'plastic', 'shell', 'cup'))
    moulded = dict(roughness=plastic['rough'], geometry_normal_image=plastic['normal'])
    cover = dict(roughness=shell['rough'], geometry_normal_image=shell['normal'])
    return dict(
        panel=metal(panel['colour'], panel['rough'], specular_reflection_anisotropy=.7, geometry_normal_image=panel['normal']),
        polished=metal([.64, .63, .61], .14),
        grille=metal([.58, .575, .56], .24),
        header=paint([.80, .79, .75], **moulded),
        black=paint([.016, .0165, .018], **moulded),
        cap=paint([.36, .022, .02], **moulded),
        ball=paint([.012, .012, .013], plastic['rough']),
        rubber=paint([.02, .02, .02], .65),
        nylon=paint([.78, .76, .70], .4),
        void=paint([.008, .008, .008], .7, specular_reflection_weight=.2),
        residue=paint([.86, .78, .62], .2),
        wrap=paint(cup['colour'], cup['rough'], geometry_normal_image=cup['normal']),
        board=paint([.84, .80, .72], .38),
        arm_white=paint([.38, .385, .385], **cover),
        arm_grey=paint([.30, .305, .31], shell['rough']),
        arm_dark=paint([.022, .022, .024], **moulded),
        lamp_blue=paint([.05, .22, .60], .3),
        lamp_green=paint([.08, .40, .08], .3),
        carrier=metal([.20, .20, .21], shell['rough'], .6),
        hand_shell=paint([.48, .49, .50], **cover),
        hand_joint=metal([.22, .225, .23], shell['rough'], .7),
        finger_pad=paint([.018, .018, .019], .6),
        serve=paint([.97, .865, .715], .34, specular_reflection_weight=1., specular_reflection_ior=1.36,
                    enable_diffuse_transmission=True, subsurface_weight=.8, subsurface_scale=.0035,
                    subsurface_transmission_color=[1., .88, .70], subsurface_scattering_color=[.985, .915, .80],
                    coat_weight=.45, coat_roughness=.2, coat_ior=1.33))


def shop_looks(maps):
    glaze, waffle, cup = maps['glaze'], maps['waffle'], maps['cup']
    painted = dict(                  # sRGB, roughness
        grout=((.80, .78, .73), .9), black=((.07, .07, .07), .45), dark_green=((.36, .46, .40), .6), board=((.94, .92, .88), .5),
        stand=((.20, .21, .22), .4), napkin=((.93, .92, .89), .95), seat=((.60, .45, .33), .6),
        chocolate=((.20, .10, .06), .35), nut=((.72, .50, .28), .6), strawberry=((.80, .20, .24), .45),
        candy_pink=((.93, .45, .55), .35), candy_yellow=((.96, .80, .30), .35), candy_blue=((.36, .70, .78), .35),
        candy_white=((.95, .94, .90), .35))
    return dict(
        {name: paint(linear(colour), roughness) for name, (colour, roughness) in painted.items()},
        tile=paint(glaze['colour'], glaze['rough'], specular_reflection_ior=1.55, geometry_normal_image=glaze['normal']),
        counter=veneer('walnut_veneer', .30, specular_reflection_weight=.3),
        oak=veneer('oak_veneer_01'), walnut=veneer('walnut_veneer'), floor=veneer('wood_floor'),
        plaster=veneer('painted_plaster_wall'),
        brass=metal([.78, .55, .28], .28),
        wrap=paint(cup['colour'], .42),
        lamp=dict(diffuse_reflection_weight=0., emission_weight=1., emission_intensity=2600., emission_color=[1., .72, .42]),
        street=dict(diffuse_reflection_weight=0., emission_weight=1., emission_intensity=5000., emission_color=[.92, .96, 1.]),
        waffle=paint(waffle['colour'], .5, geometry_normal_image=waffle['normal']),
        glass=dict(diffuse_reflection_weight=0., enable_specular_transmission=True, specular_transmission_weight=1.,
                   specular_reflection_roughness=.02, specular_reflection_ior=1.47))
