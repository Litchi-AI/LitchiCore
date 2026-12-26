"""Kinematic tray and spoon around one frozen Newton MPM volume."""

from dataclasses import fields

import numpy as np
import warp as wp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from demos.food.scoop_ice_cream.geometry import (
    cup_mesh,
    in_bowl_cavity,
    in_bowl_shell,
    spoon_bowl_mesh,
)
from demos.food.scoop_ice_cream.physics import CupAndSpoon, IceCreamMPM
from litchisim.engine.backend.custom.device import cuda_device
from litchisim.engine.backend.mpm.impulses import BatchedImpulseReducer
from litchisim.engine.backend.newton_mpm import MPMMaterialSpec, ParticleVolumeSpec

from .geometry import handle_mesh, pan_mesh
from .motion import ToolMotion
from .workcell import board_mesh


def carried_mass_g(points, mass, above, in_bowl, spacing):
    """Count lifted material connected to the scoop, including the mound above the bowl."""
    seeds = in_bowl[above]
    if not seeds.any():
        return 0.0
    # Connect neighbours within two initial particle spacings. Detached pieces
    # above the tray and the bed below the rim must not bridge to the scoop.
    tree = cKDTree(points[above])
    graph = tree.sparse_distance_matrix(tree, 2 * spacing, output_type="coo_matrix")
    _, labels = connected_components(graph, directed=False)
    carried = np.isin(labels, labels[seeds])
    return 1000 * float(mass[above][carried].sum(dtype=np.float64))


def peak_mean_force(forces, window):
    """Maximum magnitude of a sliding vector mean across native substeps."""
    if not len(forces):
        return 0.0
    window = min(window, len(forces))
    sums = np.vstack((np.zeros(3), np.cumsum(forces, axis=0, dtype=np.float64)))
    means = (sums[window:] - sums[:-window]) / window
    return float(np.linalg.norm(means, axis=1).max())


def material_spec(ice):
    """Resolve the reference pressures once, without mutating the YAML values."""
    h = ice["hardness"]
    if isinstance(h, bool) or not isinstance(h, (int, float)) or not 0.5 <= h <= 1.5:
        raise ValueError("ice_cream.hardness must be a number between 0.5 and 1.5")
    params = {f.name: ice[f.name] for f in fields(MPMMaterialSpec) if f.name in ice}
    for name in ("young_modulus", "yield_stress", "yield_pressure"):
        params[name] *= h
    return MPMMaterialSpec(**params)


def collider(builder, newton, body, mesh, friction, margin):
    builder.add_shape_mesh(
        body,
        mesh=newton.Mesh(np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32).ravel()),
        cfg=newton.ModelBuilder.ShapeConfig(
            mu=friction, margin=margin, has_shape_collision=False, has_particle_collision=True
        ),
    )


class TrayAndSpoon(CupAndSpoon):
    def add_to_builder(self, builder, newton):
        pan, spoon = self.cfg["pan"], self.cfg["spoon"]
        self.cup = builder.add_body(
            xform=wp.transform(wp.vec3(*pan["position"]), wp.quat_identity()), label="metal_tray"
        )
        fixed = pan_mesh(pan)
        if "board" in self.cfg:
            import trimesh

            origin = np.asarray(pan["position"])
            cup = self.cfg["receiving_cup"]
            board = board_mesh(self.cfg).apply_translation(-origin)
            receiver = cup_mesh(cup).apply_translation(cup["position"] - origin)
            fixed = trimesh.util.concatenate([fixed, board, receiver])
        collider(builder, newton, self.cup, fixed, 0.30, 0.0006)
        self.spoon = builder.add_body(label="scoop")
        for mesh in (spoon_bowl_mesh(spoon), handle_mesh(spoon)):
            collider(
                builder, newton, self.spoon, mesh, spoon["friction"], spoon.get("contact_margin", 0.00045)
            )

    def bind(self, model, state_0, state_1):
        """Prepare the prescribed boundary once, using the cup demo's COM velocity convention."""
        import newton

        sim = self.cfg["sim"]
        dt = sim["dt"] / sim["substeps"]
        count = round(sim["duration"] / sim["dt"]) * sim["substeps"] + 1
        self.com = model.body_com.numpy()[self.spoon].astype(float)
        staging = newton.State()
        staging.body_q = state_0.body_q.to("cpu")
        staging.body_qd = state_0.body_qd.to("cpu")
        poses = np.empty((count, model.body_count, 7), dtype=np.float32)
        velocities = np.empty((count, model.body_count, 6), dtype=np.float32)
        t = 0.0
        for i in range(count):
            self.write(staging, t, dt)
            poses[i] = staging.body_q.numpy()
            velocities[i] = staging.body_qd.numpy()
            t += dt
        self.poses = wp.array(poses, dtype=wp.transform, device=model.device)
        self.velocities = wp.array(velocities, dtype=wp.spatial_vector, device=model.device)
        self.index = 0
        self.recorded = 0
        self.reducer = BatchedImpulseReducer((self.spoon, self.cup), device=model.device)
        self.impulses = wp.empty(count - 1, dtype=wp.vec3, device=model.device)
        self._apply(state_0)
        self._apply(state_1)

    def _apply(self, state):
        wp.copy(state.body_q, self.poses[self.index])
        wp.copy(state.body_qd, self.velocities[self.index])

    def record_impulse(self, state):
        # The incoming state holds the preceding solve. A sample at the same
        # boundary may have already consumed it, including the last substep.
        if self.recorded == self.index:
            return
        self.reducer.reset()
        self.reducer.add(*self.mpm.collect_collider_impulses(state), self.mpm.collider_body_index)
        wp.copy(self.impulses, self.reducer.linear, dest_offset=self.index - 1, count=1)
        self.recorded = self.index

    def before_substep(self, state, dt):
        self.record_impulse(state)
        self.index += 1
        self._apply(state)


class TrayBed(IceCreamMPM):
    pan = None

    @classmethod
    def emit_volume(cls, builder, spec, *, voxel_size, particles_per_cell, seed):
        p = cls.pan
        spacing = voxel_size / particles_per_cell
        a, b = p["rim_half_extents"]
        grid = [np.arange(-h + spacing / 2, h, spacing) for h in (a, b)]
        level = p.get("bed") == "level"
        padding = 0.003 if level else 0.014
        grid.append(np.arange(p["wall"] + spacing / 2, p["fill"] + padding, spacing))
        xyz = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3)
        xyz += (np.random.default_rng(seed).random(xyz.shape) - 0.5) * (0.23 * spacing)
        x, y, z = xyz.T
        inset = p["taper"] * (1 - np.clip(z / p["height"], 0.0, 1.0)) + p["wall"] + 0.0005
        radius = p["corner"] - 0.002
        dx = np.abs(x) - (a - inset - radius)
        dy = np.abs(y) - (b - inset - radius)
        inside = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0)) + np.minimum(np.maximum(dx, dy), 0) < radius
        if level:
            surface = p["fill"] + 0.0013 * np.sin(66 * y + np.cos(31 * x)) + 0.00091 * np.cos(47 * x + 53 * y)
        else:
            # The reference tub is partially served. Each broad scoop mark removes
            # material from the initial bed and leaves a rolled lip at one edge.
            surface = (
                p["fill"]
                + 0.0048 * np.sin((y + 0.011 * np.sin(26 * x)) / 0.009)
                + 0.0025 * np.cos(33 * x + 29 * y)
            )
            for cx, cy, length, bend, depth, phase in [
                (-0.032, -0.038, 0.110, 0.018, 0.020, 0.4),
                (0.023, 0.013, 0.107, -0.016, 0.018, 1.8),
                (-0.065, 0.043, 0.083, 0.013, 0.016, 0.9),
                (0.081, -0.017, 0.068, 0.019, 0.015, 2.3),
            ]:
                track = y - cy - bend * np.sin(17 * (x - cx) + phase)
                window = np.exp(-(((x - cx) / length) ** 4))
                surface += window * (
                    -depth * np.exp(-((track / 0.013) ** 2))
                    + 0.008 * np.exp(-(((track - 0.016) / 0.007) ** 2))
                )
        xyz = xyz[inside & (z < surface)] + np.asarray(p["position"])
        m = spacing**3 * spec.density
        builder.add_particles(
            pos=xyz.tolist(),
            vel=np.zeros_like(xyz).tolist(),
            mass=[m] * len(xyz),
            radius=[spacing / 2] * len(xyz),
        )
        return len(xyz)


class TrayRollout:
    """Shared native episode for the interactive runner and OVRTX capture."""

    def __init__(self, cfg, device):
        self.cfg = cfg
        pan = cfg["pan"]
        ice = cfg["ice_cream"]
        self.material = material_spec(ice)
        device = cuda_device(device)
        sim = cfg["sim"]
        self.dt = sim["dt"]
        self.every = round(1 / (cfg["render"]["fps"] * self.dt))
        if self.every < 1 or not np.isclose(self.every * self.dt * cfg["render"]["fps"], 1.0):
            raise ValueError("render.fps must divide the simulation frequency")
        if sim["duration"] < self.dt or not np.isfinite(sim["duration"]):
            raise ValueError("sim.duration must cover at least one step")
        if "fr3" not in cfg and sim["duration"] > cfg["path"][-1][0]:
            raise ValueError("sim.duration exceeds the Panda path")
        self.motion = ToolMotion(cfg)
        boundary = TrayAndSpoon(cfg, self.motion.pose)

        # The shared MPM builder reads these values through class methods.
        # Isolate them per episode so different hardness settings can coexist.
        class ConfiguredTray(TrayBed):
            pan = cfg["pan"]
            fill = ice

        volume = ParticleVolumeSpec(
            center=tuple(pan["position"]),
            radius_xy=pan["rim_half_extents"][0],
            half_height=pan["fill"] / 2,
            density=ice["density"],
        )
        with wp.ScopedDevice(device):
            self.solver = ConfiguredTray(
                volume,
                self.material,
                dt=self.dt,
                substeps=sim["substeps"],
                extensions=(boundary,),
                **cfg["solver"],
            )
            boundary.mpm = self.solver.solver
            self.tool_id = boundary.spoon
            spoon_adhesion = cfg["spoon"]["adhesion"]
            owners = boundary.mpm.collider_body_index.numpy()
            boundary.mpm.setup_collider(
                collider_adhesion=[spoon_adhesion if body == self.tool_id else 0.0 for body in owners],
                body_mass=wp.zeros_like(self.solver.model.body_mass),
                body_q=self.solver.state_0.body_q,
            )
        self.boundary = boundary
        self.sub_dt = self.dt / sim["substeps"]
        self.force_window = max(1, round(0.050 / self.sub_dt))
        self.spacing = cfg["solver"]["voxel_size"] / cfg["solver"]["particles_per_cell"]
        self.time = 0.0
        self.steps = 0
        self.rest = self.solver.initial_particles_np()
        self.mass = self.solver.model.particle_mass.numpy().copy()
        self.rows = []

    def advance(self):
        self.solver.step()
        self.steps += 1
        self.time = self.steps * self.dt

    def reaction_forces(self, last=None):
        """World-frame forces on the spoon, one vector per completed native solve."""
        end = self.boundary.index
        if not end:
            return np.empty((0, 3))
        self.boundary.record_impulse(self.solver.state_0)
        start = 0 if last is None else max(0, end - last)
        return self.boundary.impulses[start:end].numpy().astype(np.float64) / self.sub_dt

    def sample(self):
        points = self.solver.particles_np().copy()
        if not np.isfinite(points).all():
            raise RuntimeError(f"nonfinite MPM state at {self.time}")
        T = self.motion.pose(self.time)
        forces = self.reaction_forces(self.force_window)
        row = {
            "t": self.time,
            "tool_xyz": T[:3, 3].tolist(),
            "reaction_N": float(np.linalg.norm(forces[-1])) if len(forces) else 0.0,
            "reaction_50ms_N": float(np.linalg.norm(forces.mean(axis=0))) if len(forces) else 0.0,
        }
        loc = (points - T[:3, 3]) @ T[:3, :3]
        in_bowl = in_bowl_cavity(loc, self.cfg["spoon"], lid=0.023)
        row["in_bowl_g"] = 1000 * float(self.mass[in_bowl].sum(dtype=np.float64))
        pan = self.cfg["pan"]
        p = points - np.asarray(pan["position"])
        row["below_pan_count"] = int((p[:, 2] < -0.002).sum())
        above = p[:, 2] > pan["height"] + 0.005
        row["above_rim_g"] = 1000 * float(self.mass[above].sum(dtype=np.float64))
        row["carried_g"] = carried_mass_g(points, self.mass, above, in_bowl, self.spacing)
        if "fr3" in self.cfg:
            nearby = np.all(np.abs(loc) < 0.045, axis=1)
            row["inside_steel"] = int(in_bowl_shell(loc[nearby], self.cfg["spoon"]).sum())
        self.rows.append(row)
        return points, T, self.motion.robot.visual_poses(self.time)

    def verify(self):
        if not self.rows or self.rows[-1]["t"] != self.time:
            self.sample()
        forces = self.reaction_forces()
        peak = float(np.linalg.norm(forces, axis=1).max(initial=0.0))
        checks = {
            "finite": np.isfinite(forces).all(),
            "tool_fk": self.motion.tracking_error < 0.001,
            "conserved_mass": np.array_equal(self.mass, self.solver.model.particle_mass.numpy()),
            "inside_pan_floor": not any(r["below_pan_count"] for r in self.rows),
        }
        mounted = "fr3" in self.cfg
        if mounted:
            checks["clear_bowl_wall"] = not any(r["inside_steel"] for r in self.rows)
        pan = self.cfg["pan"]
        height = pan["position"][2] + pan["height"] + self.cfg["spoon"]["bowl_depth"] if mounted else 0.105
        lifted = [r["carried_g"] for r in self.rows if r["tool_xyz"][2] > height and r["t"] > 3.7]
        biggest = max(lifted, default=0.0)
        # A short --duration smoke run can end before contact or lift.
        if self.time >= self.motion.duration - 1.0e-9:
            checks.update(forceful_contact=peak > 0.005, lifted_material=biggest > 0.25)
            if mounted:
                cup = self.cfg["receiving_cup"]
                offset = np.asarray(self.rows[-1]["tool_xyz"]) - cup["position"]
                checks["above_cup"] = (
                    np.linalg.norm(offset[:2]) < cup["top_radius"] and offset[2] > cup["height"]
                )
                checks["carried_to_cup"] = biggest > 0 and self.rows[-1]["carried_g"] >= 0.5 * biggest
        return {
            "hardness": self.cfg["ice_cream"]["hardness"],
            "material_Pa": {
                key: getattr(self.material, key)
                for key in ("young_modulus", "yield_stress", "yield_pressure")
            },
            "max_FK_error_m": self.motion.tracking_error,
            "peak_reaction_N": peak,
            "peak_reaction_50ms_N": peak_mean_force(forces, self.force_window),
            "sampled_peak_reaction_N": max(r["reaction_N"] for r in self.rows),
            "native_particles": len(self.mass),
            "duration_s": self.time,
            "lifted_spoonful_g": biggest,
            "final_spoonful_g": self.rows[-1]["carried_g"],
            "final_in_bowl_g": self.rows[-1]["in_bowl_g"],
            "checks": {key: bool(value) for key, value in checks.items()},
            "passed": all(checks.values()),
        }
