from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    u = min(max((float(x) - edge0) / (edge1 - edge0), 0.0), 1.0)
    return float(u * u * (3.0 - 2.0 * u))


def lerp(a: np.ndarray, b: np.ndarray, u: float) -> np.ndarray:
    return (1.0 - float(u)) * np.asarray(a, dtype=np.float32) + float(u) * np.asarray(b, dtype=np.float32)


@dataclass(frozen=True)
class Timeline:
    init_end: float
    a_grasp_start: float
    a_grasp_end: float
    aim_under_end: float
    tail_under_end: float
    b_grasp_end: float
    wrap_top_end: float
    a_release_start: float
    a_release_end: float
    align_lock_end: float
    feed_lock_end: float
    tighten_end: float
    hold_end: float

    @classmethod
    def from_cfg(cls, cfg: dict) -> "Timeline":
        tcfg = cfg.get("timeline", {})
        return cls(
            init_end=float(tcfg.get("init_end", 1.0)),
            a_grasp_start=float(tcfg.get("a_grasp_start", 1.0)),
            a_grasp_end=float(tcfg.get("a_grasp_end", 2.5)),
            aim_under_end=float(tcfg.get("aim_under_end", 4.5)),
            tail_under_end=float(tcfg.get("tail_under_end", 7.0)),
            b_grasp_end=float(tcfg.get("b_grasp_end", 8.5)),
            wrap_top_end=float(tcfg.get("wrap_top_end", 10.5)),
            a_release_start=float(tcfg.get("a_release_start", 11.35)),
            a_release_end=float(tcfg.get("a_release_end", 12.20)),
            align_lock_end=float(tcfg.get("align_lock_end", 12.0)),
            feed_lock_end=float(tcfg.get("feed_lock_end", 13.5)),
            tighten_end=float(tcfg.get("tighten_end", 16.0)),
            hold_end=float(tcfg.get("hold_end", 17.0)),
        )

    def phase(self, t: float) -> str:
        if t < self.a_grasp_start:
            return "init"
        if t < self.a_grasp_end:
            return "a_lift_lock_leg"
        if t < self.aim_under_end:
            return "lift_tabletop_arc"
        if t < self.tail_under_end:
            return "tail_ready_on_table"
        if t < self.b_grasp_end:
            return "b_grasp_tail"
        if t < self.wrap_top_end:
            return "wrap_tail_over_rods"
        if t < self.align_lock_end:
            return "align_tail_to_lock"
        if t < self.feed_lock_end:
            return "feed_tail_through_lock"
        if t < self.tighten_end:
            return "tighten"
        return "hold"
