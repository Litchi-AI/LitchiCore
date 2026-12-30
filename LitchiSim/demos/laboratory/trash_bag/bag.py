"""The trash bag as a Newton VBD film, its hem driven along route B (hem.py), in the shot's bin (see the README).

The film is a grid in the bag's film coordinates (s around, h up) with a welded bottom row and a flat rest shape.
One ``step()`` is one shot frame: ``substeps`` VBD steps, captured as a CUDA graph after the first frame. The
thin_film_vbd extensions (membrane, self_exclude) are bound to this instance's kernels and collision detector.
"""

from dataclasses import dataclass, fields
import time
import warnings

import numpy as np
import warp as wp

# Preserve the old import paths used by courier-bag tools.
from litchisim.engine.backend.custom.thin_film_vbd.driver import (
    RecordedFilm, film_model, advance as advance, follow as follow,
)
from litchisim.engine.backend.custom.thin_film_vbd.sheet import (
    add_film, flat_rest as flat_rest, rest_lengths as rest_lengths,
)

from . import shot
from .hem import BagHem, RouteB
from .mesh import edges, subdivided
from .native_geometry import placed_film

SECTIONS = ("film", "hem", "self_contact", "colliders", "solver")


@dataclass(frozen=True)
class BagSpec:
    """Physical and solver settings; YAML sections ``SECTIONS`` hold these keys (configs/trash_bag.yaml)."""

    # film
    cell_m: float = 0.012
    rim_cell_m: float = 0.012
    spring_ke_n_m: float = 0.2e9 * 19e-6    # ~ E h of 19 um LDPE
    spring_kd_n_s_m: float = 0.05
    compression: float = 0.05               # spring stiffness in compression, x spring_ke_n_m
    true_membrane: bool = True              # instance-owned membrane Hessian extension
    areal_density_kg_m2: float = 920.0 * 19e-6
    bending_ke: float = 5e-3
    bending_kd: float = 5e-4
    triangle_kd: float = 1e-3
    contact_radius_m: float = 0.0045
    adaptive_start: bool = True
    air_drag_kg_m3: float = 0.72
    # hem
    hem_spring_ke_n_m: float = 200.0
    pin_spacing_m: float = 0.02
    grab_frame: int = 90
    channel_drag_n_s: float = 0.035
    pad_stiffness_n_m: float = 5000.0
    grip_friction: float = 1.65
    # self contact
    self_contact: bool = True
    self_contact_margin_m: float = 0.00075
    self_contact_gap_m: float = 0.00225
    self_exclude_above_m: float | None = 0.519  # the Blender cloth left out the hem and 4 cm below it
    # colliders
    contact_ke: float = 5e3
    contact_kd: float = 1e-3
    friction: float = 0.2
    soft_contact_gap_m: float = 0.01
    contents_margin_m: float = 0.006        # shell of the carton and paper balls: their corners against the film
    contents_mass_kg: float = 0.052
    sling_slack_m: float = 0.030
    # solver
    substeps: int = 10
    iterations: int = 6
    preroll_frames: int = 24
    cuda_graph: bool = True

    @classmethod
    def from_config(cls, cfg):
        values = {}
        for section in SECTIONS:
            for key, value in (cfg.get(section) or {}).items():
                if key in values:
                    raise ValueError(f"{section}.{key} repeats a key of another section")
                values[key] = value
        if "contents_lift_m" in values:
            values.pop("contents_lift_m")
            warnings.warn("contents_lift_m is obsolete. Lift now depends on the measured drawstring load.",
                          stacklevel=2)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown trash-bag settings: {unknown}")
        spec = cls(**values)
        if spec.substeps < 2 or spec.substeps % 2 or spec.iterations < 1:
            raise ValueError("substeps must be even (the captured frame swaps two states); iterations >= 1")
        for key in ("contents_mass_kg", "channel_drag_n_s", "pad_stiffness_n_m", "areal_density_kg_m2"):
            if not np.isfinite(getattr(spec, key)) or getattr(spec, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        for key in ("grip_friction", "sling_slack_m"):
            if not np.isfinite(getattr(spec, key)) or getattr(spec, key) < 0:
                raise ValueError(f"{key} must be finite and nonnegative")
        return spec


def bag_grid(cell, rim_cell, rim_lo=0.40):
    """Film coordinates (s, h) of every particle, triangles, and each triangle's unwrapped corner (s, h)."""
    width = 2 * shot.BAG_W
    nu = 4 * max(1, round(width / cell / 4))  # seams at columns 0 and nu/2, notches at nu/4 and 3nu/4
    band = [shot.HEM_FROM, 0.5658, shot.H_STR, 0.5778, shot.BAG_H]
    rows = list(np.arange(0.0, rim_lo, cell)) + list(np.arange(rim_lo, band[0] - 0.5 * rim_cell, rim_cell)) + band
    rows = np.array(sorted(set(np.round(rows, 5))))
    nv = len(rows)
    grid = np.arange(nv * nu).reshape(nv, nu)
    weld = np.arange(nv * nu)
    for c in range(nu // 2 + 1, nu):  # the sealed bottom: s and 2W - s meet
        weld[grid[0, c]] = grid[0, nu - c]
    used = np.unique(weld)
    particle = -np.ones(nv * nu, dtype=np.int64)
    particle[used] = np.arange(len(used))
    particle = particle[weld]  # grid point -> particle
    s = np.zeros(len(used))
    h = np.zeros(len(used))
    for j in range(nv):
        for c in range(nu):
            if weld[grid[j, c]] == grid[j, c]:  # the welded bottom keeps face L's coordinates
                s[particle[grid[j, c]]], h[particle[grid[j, c]]] = c * width / nu, rows[j]
    tris, corners = [], []
    for j in range(nv - 1):
        for i in range(nu):
            a, b, c, d = (j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)
            for tri in ([a, b, c], [a, c, d]) if (i + j) % 2 == 0 else ([a, b, d], [b, c, d]):
                tris.append([particle[grid[r, k % nu]] for r, k in tri])
                corners.append([(k * width / nu, rows[r]) for r, k in tri])
    return dict(nu=nu, rows=rows, s=s, h=h, tris=np.array(tris, dtype=np.int32), corners=np.array(corners))


def initial_positions(geom, s, h):
    """Interpolate an optional historical export at film coordinates (s, h)."""
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

    world = geom["bag:start"].astype(np.float64)
    sb, hb = geom["bag:s_arc"].astype(np.float64), geom["bag:h_arc"].astype(np.float64)
    width = 2 * shot.BAG_W
    lo, hi, bottom = sb < 0.06, sb > width - 0.06, hb < 1e-5  # wrap the seam and fold the sealed bottom
    S = np.concatenate([sb, sb[lo] + width, sb[hi] - width, width - sb[bottom]])
    H = np.concatenate([hb, hb[lo], hb[hi], hb[bottom]])
    X = np.concatenate([world, world[lo], world[hi], world[bottom]])
    out = LinearNDInterpolator(np.c_[S, H], X)(np.c_[s, h])
    missing = np.isnan(out).any(axis=1)
    if missing.any():
        out[missing] = NearestNDInterpolator(np.c_[S, H], X)(np.c_[s[missing], h[missing]])
    return out


@wp.kernel
def replay_body(clock: wp.array(dtype=float), fps: float, dz: wp.array(dtype=float),
              q0: wp.array(dtype=wp.transform), q1: wp.array(dtype=wp.transform),
              qd0: wp.array(dtype=wp.spatial_vector), qd1: wp.array(dtype=wp.spatial_vector)):
    """Replay the load integrated by the optional offline motor solve."""
    body = wp.tid()
    x = wp.clamp(clock[0] * fps, 0.0, float(dz.shape[0] - 1))
    f0 = int(wp.floor(x))
    f1 = wp.min(f0 + 1, dz.shape[0] - 1)
    a = x - float(f0)
    t = wp.transform(wp.vec3(0.0, 0.0, dz[f0] * (1.0 - a) + dz[f1] * a), wp.quat_identity())
    v = wp.spatial_vector(wp.vec3(0.0, 0.0, (dz[f1] - dz[f0]) * fps), wp.vec3(0.0))
    q0[body] = t
    q1[body] = t
    qd0[body] = v
    qd1[body] = v


def color_with_springs(builder):
    """Colour the mesh and the springs as one graph, unbalanced (balancing did not terminate with the anchors,
    degree-1 vertices)."""
    from newton._src.sim.graph_coloring import color_graph

    springs = np.asarray(builder.spring_indices, dtype=np.int64).reshape(-1, 2)
    graph = np.unique(np.sort(np.concatenate([springs, edges(builder.tri_indices)]), axis=1), axis=0)
    builder.set_coloring(color_graph(builder.particle_count, wp.array(graph, dtype=int, device="cpu"),
                                     balance_colors=False))


class BagSimulation(RecordedFilm):
    """The film, its hem drive and colliders in the bin's frame."""

    _substates = None

    def __init__(self, spec, geometry, plan, frames=shot.FRAMES, device=None, num_envs=1):
        import newton

        if newton.__version__ != "1.9.0" or wp.__version__ != "1.20.1":
            raise RuntimeError("trash-bag requires the locked Newton 1.9.0 / Warp 1.20.1 runtime (see README)")
        started = time.perf_counter()
        self.spec, self.frames, self.device = spec, int(frames), wp.get_device(device or "cuda:0")
        self.origin = np.array(shot.BIN_C)  # the simulation runs in the bin's frame
        self.grid = grid = bag_grid(spec.cell_m, spec.rim_cell_m)
        initial = (initial_positions(geometry, grid["s"], grid["h"]) if "bag:start" in geometry
                   else placed_film(grid["s"], grid["h"]))
        local0 = initial - self.origin
        self.count = len(local0)

        route = RouteB(plan)
        hem = BagHem(route, grid["s"], grid["h"], local0, self.origin)
        weights = hem.pin_weights(spacing=spec.pin_spacing_m)
        hard = np.flatnonzero(weights >= 0.999)
        weak = np.flatnonzero((weights > 0.0) & (weights < 0.999))

        builder = newton.ModelBuilder()
        self.start = start = builder.particle_count
        self.rest_pairs, self.rest_lengths = add_film(builder, local0, grid, spec)
        anchors = []
        for v in weak:  # an anchor particle per weak hem vertex, a spring between them
            a = builder.add_particle(wp.vec3(*local0[v]), wp.vec3(0.0), 0.0, radius=spec.contact_radius_m)
            builder.add_spring(start + int(v), a, spec.hem_spring_ke_n_m, 0.0, 0.0)
            anchors.append(a)
        # the bin and the contents only collide with the film: Newton's mesh-mesh narrow phase between them cost
        # 10 ms a frame for contacts nothing used
        cfg = newton.ModelBuilder.ShapeConfig(mu=spec.friction, has_shape_collision=False)
        bin_v = geometry["TB_bin@1:v"] - self.origin
        self.colliders = [(bin_v, geometry["TB_bin@1:t"], False)]
        builder.add_shape_mesh(-1, mesh=newton.Mesh(bin_v.astype(np.float32), geometry["TB_bin@1:t"].flatten()),
                               cfg=cfg, label="bin")
        body = builder.add_body(xform=wp.transform_identity(), mass=0.0, is_kinematic=True, label="contents")
        # the carton and the paper balls have corners: a corner can rise between three film vertices that all
        # keep their contact distance (inside a 12 mm triangle, up to 8.5 mm from each), so they collide
        # through a shell (the hidden proxy and the bin keep none)
        shell = newton.ModelBuilder.ShapeConfig(mu=spec.friction, has_shape_collision=False,
                                                margin=spec.contents_margin_m)
        for name in shot.CONTENTS:
            v = geometry[f"{name}@1:v"] - self.origin
            builder.add_shape_mesh(body, mesh=newton.Mesh(v.astype(np.float32), geometry[f"{name}@1:t"].flatten()),
                                   cfg=cfg if name == "TB_contents" else shell, label=name)
            self.colliders.append((v, geometry[f"{name}@1:t"], True))
        color_with_springs(builder)
        builder.body_color_groups = [np.array([body], dtype=np.int32)]  # the one (kinematic) body
        if body != 0 or builder.body_count != 1:
            raise ValueError("expected one kinematic contents body per bin")
        vertices = np.concatenate([hard, weak])
        kinematic = np.concatenate([start + hard, np.array(anchors, dtype=np.int64)])
        self.drawstring = None
        measured = plan["arms"].get("measurements")
        if measured is not None:
            # Only robot.dynamic supplies a pre-integrated, measured load.
            frames = range(1, self.frames + 1)
            self.states = route.solve_states(frames, grab=spec.grab_frame)
            pin_tracks = np.empty((self.frames, len(vertices), 3), dtype=np.float32)
            for f, state in self.states.items():
                hands = {s: route.pinch(s, f) for s in "LR"}
                pin_tracks[f - 1] = hem.targets(state["lam"], hands, state["lift"])[vertices]
            dz = np.maximum(measured["loop_lift_m"][:self.frames] - spec.sling_slack_m, 0.)
            self._offline_dz = wp.array(dz, dtype=float, device=self.device)
            tracked = kinematic.astype(np.int32)
        else:
            # This demo moves its pins in drive_solids. Leave no scripted
            # particle tracks for the shared film driver's follow kernel.
            for i in kinematic:
                builder.particle_flags[i] = int(builder.particle_flags[i]) & ~int(newton.ParticleFlags.ACTIVE)
            tracked = np.empty(0, dtype=np.int32)
            pin_tracks = np.empty((self.frames, 0, 3), dtype=np.float32)
        model = film_model(builder, spec, num_envs, self.device)
        if measured is None:
            from .device_drawstring import Drawstring

            self.drawstring = Drawstring(hem, vertices, kinematic, spec, num_envs, self.device)
            self.load_history = wp.empty((self.frames, num_envs), dtype=self.drawstring.state.dtype,
                                         device=self.device)
        self.body_history = wp.empty((self.frames, num_envs), dtype=wp.transform, device=self.device)

        self.self_excluded_from = None
        if spec.self_contact and spec.self_exclude_above_m is not None:
            first = int(np.argmax(grid["h"] > spec.self_exclude_above_m))  # rows are numbered from the bottom
            if not (np.all(grid["h"][first:] > spec.self_exclude_above_m)
                    and np.all(grid["h"][:first] <= spec.self_exclude_above_m)):
                raise RuntimeError("the film's rows are not numbered from the bottom")
            self.self_excluded_from = start + first
        super().__init__(model, spec, shot.FPS, tracked, pin_tracks,
                         exclude_from=self.self_excluded_from, num_envs=num_envs)
        self.info = dict(particles=int(model.particle_count), bag=self.count, hard_pins=len(hard), weak=len(weak),
                         triangles=int(model.tri_count), colors=len(model.particle_color_groups),
                         rows=len(grid["rows"]), columns=grid["nu"], self_excluded_from=self.self_excluded_from,
                         newton=newton.__version__, warp=wp.__version__, device=str(self.device),
                         build_s=round(time.perf_counter() - started, 2))

    def drive_solids(self):
        if self.drawstring is not None:
            self.drawstring.integrate(self.clock, self.substep_dt)
            self.drawstring.drive(self.state, self.stride)
        else:
            a, b = self.state
            wp.launch(replay_body, dim=self.num_envs, device=self.device,
                      inputs=[self.clock, float(self.fps), self._offline_dz, a.body_q, b.body_q,
                              a.body_qd, b.body_qd])

    def _record(self):
        wp.copy(self.body_history[self.recorded], self.state[0].body_q)
        if self.drawstring is not None:
            wp.copy(self.load_history[self.recorded], self.drawstring.state)
        super()._record()

    def reset(self):
        super().reset()
        # External rigid poses are outside SolverVBD.reset.
        for state in self.state:
            wp.copy(state.body_q, self.model.body_q)
            wp.copy(state.body_qd, self.model.body_qd)
        if self.drawstring is not None:
            self.drawstring.reset()

    def trace(self, world):
        """Read recorded collider poses and drawstring measurements at verification or export."""
        poses = self.body_history[:self.recorded, world].contiguous().numpy()
        out = dict(contents_dz=poses[:, 2])
        if self.drawstring is not None:
            s = self.load_history[:self.recorded, world].contiguous().numpy()
            out.update(hem_lambda=s["gather"], loop_lift_m=s["rise"], grip_mask=s["held"],
                       cord_pull_n=s["pull_n"], sling_n=s["sling_n"], support_n=s["support_n"],
                       knot_xyz=np.stack((s["left"], s["right"]), axis=1) + self.origin,
                       leg_rest_m=s["lip"][:, 3])
        return out

    def keep_substeps(self):
        """Retain the substeps of the latest frame, so a film can be read at its own rate. Call before stepping."""
        self._substates = wp.empty((self.spec.substeps, self.model.particle_count), dtype=wp.vec3, device=self.device)

    def _simulate(self):
        self._substep = 0
        super()._simulate()

    def after_solve(self, state):
        if self._substates is not None:
            wp.copy(self._substates[self._substep], state.particle_q)
            self._substep += 1

    def substate(self, index):
        """Film particles in the world after substep ``index`` (from 0) of the latest frame."""
        row = self._substates[index, self.start:self.start + self.count]
        return row.contiguous().numpy().astype(np.float64) + self.origin

    def film_local(self):
        """Film particle positions in the bin's frame (float64)."""
        return self.state[0].particle_q[self.start:self.start + self.count].numpy().astype(np.float64)

    def film_world(self):
        return self.film_local() + self.origin

    def contents_rise(self):
        """The contents' rise [m] at the current frame."""
        return float(self.state[0].body_q[:1].numpy()[0, 2])

    def render_mesh(self, render):
        """(render_mesh.RenderMesh over this film and its colliders, its subdivision map, its triangles);
        render: the config's render_mesh section."""
        from .render_mesh import RenderMesh

        S, tri = subdivided(self.count, self.grid["tris"], render.get("subdivide", 2))
        smooth = render.get("smooth")
        # The live mesh follows the current z translation of world zero.
        dz = self.state[0].body_q.view(wp.float32).flatten()[2:3]
        return RenderMesh(S, self.colliders, dz, self.origin, clearance=render.get("clearance_m", 0.0008),
                          smooth=tuple(float(v) for v in smooth) if smooth else None, fps=self.fps, triangles=tri,
                          taubin=int(render.get("taubin", 0)), device=self.device), S, tri
