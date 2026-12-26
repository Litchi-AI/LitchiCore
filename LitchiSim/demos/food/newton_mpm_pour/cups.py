"""Thick-walled hollow cup mesh (procedural) + PourAgent with source + dest cups.

Water lives in the OPEN TOP cavity. With the solver's `boundary_mode: thick_wall`,
only particles that cross into the wall material (sign<0 inside closed mesh)
are pushed out — the cavity and the air above the open rim are both valid
regions, so water can be poured in and out through the top.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import trimesh
from loguru import logger

from litchisim.engine.scene import MeshInstance
from litchisim.engine.motion import Motion, euler_deg_to_quat, load_motion


# --------------------------------------------------------------------------- #
# Geometry                                                                    #
# --------------------------------------------------------------------------- #

def make_cup_mesh(
    height: float,
    radius_top: float,
    radius_bot: float,
    wall: float,
    sections: int = 48,
    has_lid: bool = False,
    **_ignored,
) -> trimesh.Trimesh:
    """Build a thick-walled, watertight hollow cup aligned with +Y.

    Parameters
    ----------
    height : float
        Outer height from base to rim (m).
    radius_top, radius_bot : float
        Outer rim / outer bottom radii (m).
    wall : float
        Wall AND floor thickness (m). Recommended ~0.012 so the SPH margin
        sits inside the material.
    sections : int
        Angular segments in the revolve.
    has_lid : bool
        If False (default), the top is open — rim connects outer to inner
        to keep the mesh watertight. If True, a closed disc caps the top.

    Returns
    -------
    trimesh.Trimesh
        Watertight mesh with axis along +Y.
    """
    h, rt, rb, w = height, radius_top, radius_bot, wall

    # Profile in (r, z); revolve builds along +Z, then we rotate onto +Y.
    # IMPORTANT ordering: go around the cross-section so the resulting
    # surface of revolution has a consistent (outward) normal.
    if has_lid:
        profile = np.array(
            [
                [0.0,       0.0    ],   # outer bottom center
                [rb,        0.0    ],   # outer bottom corner
                [rt,        h      ],   # outer top rim
                [0.0,       h      ],   # closed top center
            ],
            dtype=np.float64,
        )
    else:
        # Open top: jump from outer rim to inner rim, then down the inner wall,
        # across the inner floor, and back to the axis.
        profile = np.array(
            [
                [0.0,       0.0    ],   # outer bottom center
                [rb,        0.0    ],   # outer bottom corner
                [rt,        h      ],   # outer top rim (outer)
                [rt - w,    h      ],   # top rim (inner)  — the "lip"
                [rb - w,    w      ],   # inner bottom corner
                [0.0,       w      ],   # inner bottom center
            ],
            dtype=np.float64,
        )

    mesh = trimesh.creation.revolve(linestring=profile, sections=sections)

    # revolve builds along +Z; rotate so the cup axis is +Y (our gravity up).
    R = trimesh.transformations.rotation_matrix(-math.pi / 2, [1.0, 0.0, 0.0])
    mesh.apply_transform(R)

    # Sanity: the mesh must be closed for sign-aware SDF queries.
    if not mesh.is_watertight:
        logger.warning(
            "cup mesh not watertight: verts={} tris={} euler={} boundary_edges={}",
            len(mesh.vertices),
            len(mesh.faces),
            mesh.euler_number,
            len(mesh.edges_unique) - len(mesh.edges_sorted) // 2
            if hasattr(mesh, "edges_sorted") else "?",
        )
    assert mesh.is_watertight, "cup mesh failed watertight check"
    return mesh


def make_ground_mesh(
    size: float = 1.0,
    thickness: float = 0.5,
    top_y: float = 0.0,
    **_ignored,
) -> trimesh.Trimesh:
    """A thick flat slab serving as the 'table'.

    Centered at x=z=0 with its TOP face at y=top_y and extending downward
    by `thickness`. Being thick is important under `boundary_mode: thick_wall`
    because the solver clamps particles to whichever surface is nearest;
    a particle briefly inside the top must be closer to the top surface
    than to any other face, i.e. its penetration depth must be far less
    than thickness/2.
    """
    box = trimesh.creation.box(extents=(size, thickness, size))
    box.apply_translation([0.0, top_y - thickness * 0.5, 0.0])
    assert box.is_watertight
    return box


def cached_cup_mesh(out_path: str | Path, **kwargs) -> trimesh.Trimesh:
    """Load mesh from disk if present; otherwise generate and write .obj."""
    p = Path(out_path)
    if p.exists():
        m = trimesh.load_mesh(p, process=False)
        logger.info(
            "loaded cup mesh from {} (verts={}, faces={}, watertight={})",
            p, len(m.vertices), len(m.faces), m.is_watertight,
        )
        return m
    m = make_cup_mesh(**kwargs)
    p.parent.mkdir(parents=True, exist_ok=True)
    m.export(p)
    logger.info(
        "generated cup mesh -> {} (verts={}, faces={}, watertight={})",
        p, len(m.vertices), len(m.faces), m.is_watertight,
    )
    return m


# --------------------------------------------------------------------------- #
# Agent                                                                       #
# --------------------------------------------------------------------------- #

class PourAgent:
    """Rigid scene: `source` (driven by a Motion), `dest` (stationary), and an
    optional `ground` slab. All three are mesh instances, so the SPH solver
    sees them as a single combined wall mesh under `boundary_mode: thick_wall`.
    """

    def __init__(
        self,
        source_mesh: trimesh.Trimesh,
        dest_mesh: trimesh.Trimesh,
        source_motion: Motion,
        dest_pose_pos: np.ndarray,
        dest_pose_quat: np.ndarray,
        ground_mesh: trimesh.Trimesh | None = None,
        names: tuple[str, str] = ("source", "dest"),
    ):
        src_name, dst_name = names
        self.source = MeshInstance(name=src_name, mesh=source_mesh)
        self.dest = MeshInstance(
            name=dst_name,
            mesh=dest_mesh,
            pos=np.asarray(dest_pose_pos, dtype=np.float32),
            quat=np.asarray(dest_pose_quat, dtype=np.float32),
        )
        self.motion = source_motion
        self._dest_pos = self.dest.pos.copy()
        self._dest_quat = self.dest.quat.copy()

        effectors = [self.source, self.dest]
        if ground_mesh is not None:
            # visible=False: physics boundary only, renderer skips it.
            self.ground = MeshInstance(name="ground", mesh=ground_mesh, visible=False)
            effectors.append(self.ground)
        else:
            self.ground = None
        self.effectors = effectors

    def meshes(self) -> list[MeshInstance]:
        return self.effectors

    def set_action(self, t: float) -> None:
        pos, quat = self.motion.sample(t)
        self.source.pos = pos
        self.source.quat = quat
        # Re-assert the destination pose every step (defensive).
        self.dest.pos = self._dest_pos
        self.dest.quat = self._dest_quat
        # Ground is at identity pose — nothing to update.


# --------------------------------------------------------------------------- #
# Config binding                                                              #
# --------------------------------------------------------------------------- #

def _build_mesh(mesh_cfg: dict, cache_path: Path) -> trimesh.Trimesh:
    m = dict(mesh_cfg)
    kind = m.pop("kind", "procedural")
    if kind != "procedural":
        raise ValueError(f"unsupported mesh kind: {kind}")
    return cached_cup_mesh(cache_path, **m)


def build_from_config(agent_cfg: dict, cache_dir: str | Path = ".cache") -> PourAgent:
    """Construct a PourAgent from a YAML config block.

    Expected schema::

        agent:
          type: PourAgent
          source:
            mesh: {kind: procedural, height, radius_top, radius_bot, wall, sections}
            motion: path/to/pour.yaml
          dest:
            mesh: {kind: procedural, ...}
            pose:
              pos: [x, y, z]
              euler_deg: [rx, ry, rz]
    """
    cache_dir = Path(cache_dir)
    src_cfg = agent_cfg["source"]
    dst_cfg = agent_cfg["dest"]

    src_mesh = _build_mesh(src_cfg["mesh"], cache_dir / "pour_source.obj")
    dst_mesh = _build_mesh(dst_cfg["mesh"], cache_dir / "pour_dest.obj")

    motion = load_motion(src_cfg["motion"])

    pose = dst_cfg.get("pose", {})
    dest_pos = np.asarray(pose.get("pos", [0.0, 0.0, 0.0]), dtype=np.float32)
    dest_quat = euler_deg_to_quat(
        np.asarray(pose.get("euler_deg", [0.0, 0.0, 0.0]), dtype=np.float32)
    )

    ground_mesh = None
    if "ground" in agent_cfg:
        g_cfg = agent_cfg["ground"]
        ground_mesh = make_ground_mesh(**g_cfg)

    return PourAgent(
        source_mesh=src_mesh,
        dest_mesh=dst_mesh,
        source_motion=motion,
        dest_pose_pos=dest_pos,
        dest_pose_quat=dest_quat,
        ground_mesh=ground_mesh,
    )


def build(cfg: dict) -> "DemoSetup":  # noqa: F821 — forward ref
    """Wire agent + SPH solver + per-frame snapshot for the runner."""
    from litchisim.engine.backend.sph import SPHSolver
    from litchisim.engine.robot import build_robot_agents
    from litchisim.engine.runner import DemoSetup

    agent = build_from_config(cfg["agent"])
    sph = SPHSolver(
        fluid_cfg=cfg["fluid"],
        sim_cfg=cfg["sim"],
        boundaries=agent.meshes(),
        device="cuda",
    )

    robot_specs, robot_agents = build_robot_agents(cfg)

    palette = [(0.85, 0.80, 0.80), (0.75, 0.85, 0.90), (0.55, 0.55, 0.55)]

    def register(fe):
        offsets = sph.vertex_offsets
        all_v = sph.mesh_vertices_np()
        for i, e in enumerate(agent.meshes()):
            if not e.visible:
                continue
            fe.add_mesh(e.name,
                        all_v[offsets[i]:offsets[i + 1]],
                        e.faces.astype(np.int32),
                        color=palette[i % len(palette)])
        fe.add_particles("liquid", count=sph.n,
                         radius=cfg["fluid"]["particle_radius"])
        for spec in robot_specs:
            fe.add_robot(spec.id, spec.mjcf, ee_link=spec.ee_link,
                         base_pose=spec.base_pose)

    def step(t, inputs):
        agent.set_action(t)
        # Publish source cup pose (Y-up backend frame) for arm tracking.
        inputs["src_cup/pose"] = np.concatenate(
            [agent.source.pos.astype(np.float32),
             agent.source.quat.astype(np.float32)])
        for ag in robot_agents:
            ag.step(t, inputs)
        sph.step()

    def snapshot(fe, t):
        offsets = sph.vertex_offsets
        all_v = sph.mesh_vertices_np()
        for i, e in enumerate(agent.meshes()):
            if not e.visible:
                continue
            fe.update_mesh(e.name, all_v[offsets[i]:offsets[i + 1]])
            fe.update_pose(e.name, e.pos, e.quat)
        fe.update_particles("liquid", sph.particles_np())
        for ag in robot_agents:
            ag.write_to(fe)

    return DemoSetup(
        dt=sph.dt,
        duration=float(cfg["sim"]["duration"]),
        every=int(cfg.get("render", {}).get("every", 1)),
        step=step, register=register, snapshot=snapshot,
    )
