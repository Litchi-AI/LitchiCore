"""Source frame selection inside Blender; unused actions are not animation."""
from __future__ import annotations

import math
import bpy

from .data import normalize_frames


def complete_range() -> tuple[int, int]:
    scene = bpy.context.scene
    bounds = [scene.frame_start, scene.frame_end]
    if scene.use_preview_range:
        bounds.extend((scene.frame_preview_start, scene.frame_preview_end))
    # Blender's saved render start cannot represent negative source frames.
    saved = scene.get("litchisim_frame_range")
    if saved is not None and len(saved) == 2:
        return int(saved[0]), int(saved[1])
    pending = [scene, scene.world, *scene.objects]
    seen = set()
    while pending:
        block = pending.pop()
        if block is None or block.as_pointer() in seen:
            continue
        seen.add(block.as_pointer())
        animation = getattr(block, "animation_data", None)
        if animation:
            if animation.action:
                bounds.extend(animation.action.frame_range)
            if animation.use_nla:
                for track in animation.nla_tracks:
                    if not track.mute:
                        for strip in track.strips:
                            if not strip.mute:
                                bounds.extend((strip.frame_start, strip.frame_end))
        for attr in ("data", "shape_keys", "node_tree"):
            linked = getattr(block, attr, None)
            if linked is not None and hasattr(linked, "as_pointer"):
                pending.append(linked)
        pending.extend(m for m in getattr(block, "materials", ()) if m is not None)
        for modifier in getattr(block, "modifiers", ()):
            cache = getattr(modifier, "point_cache", None)
            if cache is not None and (modifier.show_viewport or modifier.show_render):
                bounds.extend((cache.frame_start, cache.frame_end))
            pending.append(getattr(modifier, "node_group", None))
    if scene.rigidbody_world:
        cache = scene.rigidbody_world.point_cache
        bounds.extend((cache.frame_start, cache.frame_end))
    return math.floor(min(bounds)), math.ceil(max(bounds))


def resolve_frames(frames, *, complete: bool = False) -> tuple[int, ...]:
    scene = bpy.context.scene
    if isinstance(frames, str) and frames == "complete":
        return normalize_frames("all", *complete_range())
    if complete and not isinstance(frames, str):
        bounds = (min(frames), max(frames))
    elif scene.get("litchisim_frame_range") is not None:
        # Derived scenes can retain negative source frames even though Blender
        # clamps its saved render start to zero.
        bounds = complete_range()
    else:
        bounds = (scene.frame_start, scene.frame_end)
    return normalize_frames(frames, *bounds)
