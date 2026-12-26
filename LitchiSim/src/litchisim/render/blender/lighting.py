"""Lighting + ground presets driven from a LightingSpec."""
from __future__ import annotations

import math

from ..base import LightingSpec
from . import scene as _scene
from . import materials as _mat


KITCHEN_NATURAL = LightingSpec("kitchen_natural", ground="maple_wood", exposure=-1.5)
STUDIO_SOFTBOX = LightingSpec("studio_softbox", ground="dark_plate", exposure=-1.6)
INDUSTRIAL = LightingSpec("industrial", ground="dark_plate", exposure=-1.6)
RIM_3POINT = LightingSpec("rim_3point", ground="dark_plate", exposure=-1.6)
WARM_AFTERNOON = LightingSpec("warm_afternoon", ground="warm_wood", exposure=0.0)


def _area(name, energy, size, color, location, rot_euler_deg):
    import bpy
    L = bpy.data.lights.new(name, type="AREA")
    L.energy = float(energy)
    L.size = float(size)
    L.color = color
    obj = bpy.data.objects.new(name, L)
    obj.location = location
    obj.rotation_euler = (math.radians(rot_euler_deg[0]),
                          math.radians(rot_euler_deg[1]),
                          math.radians(rot_euler_deg[2]))
    bpy.context.collection.objects.link(obj)


def _kitchen_natural():
    # Dimmed sky + strong warm key + cool fill (from render_dough.py).
    _scene.world_nishita(elevation_deg=40.0, rotation_deg=110.0,
                         intensity=0.30, strength=0.20)
    _area("KeyLight", energy=35.0, size=0.4, color=(1.0, 0.94, 0.85),
          location=(0.35, -0.20, 0.50), rot_euler_deg=(50, 0, 60))
    _area("FillLight", energy=12.0, size=0.6, color=(0.92, 0.96, 1.0),
          location=(-0.40, -0.10, 0.35), rot_euler_deg=(45, 0, -60))


def _studio_softbox():
    # Lower sun, soft blue tint (from render_screw_nut.py with no rim).
    _scene.world_nishita(elevation_deg=28.0, rotation_deg=120.0,
                         intensity=0.35, strength=0.15)
    _area("KeyLight", energy=25.0, size=0.20, color=(1.0, 0.93, 0.82),
          location=(0.18, -0.10, 0.30), rot_euler_deg=(55, 0, 50))
    _area("FillLight", energy=8.0, size=0.40, color=(0.85, 0.92, 1.0),
          location=(-0.22, -0.06, 0.20), rot_euler_deg=(50, 0, -65))


def _rim_3point():
    # Studio softbox + a small rim light from behind (full screw_nut setup).
    _studio_softbox()
    _area("RimLight", energy=14.0, size=0.10, color=(1.0, 1.0, 1.0),
          location=(0.04, 0.18, 0.18), rot_euler_deg=(-50, 0, 170))


def _warm_afternoon():
    # Bright Nishita sky with a single big fill (render_shaker / render_der).
    _scene.world_nishita(elevation_deg=30.0, rotation_deg=120.0,
                         intensity=1.0, strength=1.0)
    _area("FillLight", energy=180.0, size=1.2, color=(0.95, 0.96, 1.0),
          location=(-0.8, -0.4, 0.6), rot_euler_deg=(55, 0, -60))


def _industrial():
    # Bright sky + larger fill (render_der.py).
    _scene.world_nishita(elevation_deg=35.0, rotation_deg=110.0,
                         intensity=1.0, strength=1.0)
    _area("FillLight", energy=200.0, size=1.5, color=(0.95, 0.96, 1.0),
          location=(-1.5, 1.5, 1.5), rot_euler_deg=(45, 20, 120))


_PRESETS = {
    "kitchen_natural": _kitchen_natural,
    "studio_softbox": _studio_softbox,
    "industrial": _industrial,
    "rim_3point": _rim_3point,
    "warm_afternoon": _warm_afternoon,
}


def setup(spec: LightingSpec) -> None:
    fn = _PRESETS.get(spec.preset)
    if fn is None:
        raise ValueError(f"unknown lighting preset: {spec.preset!r}")
    fn()
    if spec.ground != "none":
        _ground(spec.ground)


def _ground(kind: str) -> None:
    if kind == "maple_wood":
        _scene.ground_plane(1.0, _mat.maple_wood_floor())
    elif kind == "warm_wood":
        _scene.ground_plane(3.0, _mat.warm_wood_floor())
    elif kind == "dark_plate":
        _scene.ground_plane(0.50, _mat.dark_plate())
    else:
        raise ValueError(f"unknown ground kind: {kind!r}")
