"""Sequential sampling into one flask with two independent spring-bulb droppers."""

from types import SimpleNamespace

import numpy as np
import trimesh
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.frontend import HeadlessFrontend
from litchisim.engine.mujoco_fixture import fixture_setup
from litchisim.render.ovrtx.workcell_scenery import laboratory, surround

from .geometry import (
    FLASK_PROFILE,
    box,
    column_mesh,
    flask_mesh,
    reservoir_mesh,
    tube_mesh,
)
from .gpu import DropperRun, _Record, _Setup
from .hand_dropper import Hardware
from .physics import DropperHydraulics
from .scene import PipetteTask

COLORS = [(0.024, 0.52, 0.446), (0.88, 0.24, 0.035)]
RECEIVER = np.array([0.43, -0.12, 0.002])


@wp.kernel
def _feed(
    a: _Setup,
    b: _Setup,
    sample: wp.array3d(dtype=float),
    first: wp.array(dtype=_Record),
    second: wp.array(dtype=_Record),
):
    k = first[0].tick + 1
    i = k * 4
    a.tips[k] = wp.vec3d(
        wp.float64(sample[i, 0, 0]),
        wp.float64(sample[i, 0, 1]),
        wp.float64(sample[i, 0, 2]),
    )
    b.tips[k] = wp.vec3d(
        wp.float64(sample[i, 1, 0]),
        wp.float64(sample[i, 1, 1]),
        wp.float64(sample[i, 1, 2]),
    )
    a.commands[k] = wp.float64(sample[i, 0, 6])
    b.commands[k] = wp.float64(sample[i, 1, 6])
    a.other[0] = second[0].received
    b.other[0] = first[0].received


def clearance(samples, px):
    pos = samples[:, :3]
    view = pos[(pos[:, 2] < 0.097) & (pos[:, 1] < -0.05)]
    low = (pos[:, 2] < 0.097) & (pos[:, 1] < -0.05)
    if len(view) == 0:
        raise AssertionError("tool never entered source")
    direction = samples[low, 3:6]
    # Check the whole cannula at all profile breakpoints and its tip.
    # The conservative 2.8 mm cylinder encloses the tapered glass tip.
    distance = 1.0
    for z in [*list(0.002 + FLASK_PROFILE[:, 0]), view[:, 2]]:
        u = (z - view[:, 2]) / direction[:, 2]
        valid = (u >= 0.0) & (u <= 0.115)
        offsets = view[:, :2] + direction[:, :2] * u[:, None] - np.array([px, -0.12])
        margin = (
            np.interp(z - 0.002, FLASK_PROFILE[:, 0], FLASK_PROFILE[:, 1])
            - 0.0028
            - np.linalg.norm(offsets, axis=1)
        )
        if valid.any():
            distance = min(distance, margin[valid].min())
    return float(distance)


class Pair:
    def __init__(self, cfg):
        if cfg["sim"].get("num_envs", 1) != 1:
            raise ValueError("The two-tool station records a single bench.")
        self.cfg = cfg
        self.dt = 0.004
        self.duration = 28.8
        self.hw = h = Hardware(cfg)
        self.rigid = fixture_setup(
            cfg, h, observe=h.gpu.observe, validate=h.gpu.validate
        )
        self.sources = [np.array([px, -0.12, 0.002]) for px in [0.32, 0.54]]
        self.flows = []
        self.props = []
        count = round(self.duration / self.dt) + 1
        self.receiver_pos = RECEIVER
        for i, src in enumerate(self.sources):
            task = SimpleNamespace(
                cfg=cfg,
                dt=self.dt,
                source=cfg["scene"]["source_volume_m3"],
                receiver=cfg["scene"]["receiver_volume_m3"],
                fluid=DropperHydraulics(cfg["fluid"]),
                source_pos=src,
                receiver_pos=RECEIVER,
            )
            self.flows.append(
                DropperRun(
                    task,
                    np.tile([src[0], 0.042, 0.063], (count, 1)),
                    np.zeros(count),
                    maximum=36,
                )
            )
            self.props.append(task)
        self.source_pos = self.sources[0]
        self.static = PipetteTask.static_meshes(self)
        self.static.extend(
            [
                (
                    "glass/second",
                    flask_mesh().apply_translation(self.sources[1]),
                    [0.82, 0.94, 0.98],
                ),
                (
                    "lab/second_pad",
                    box([0.085, 0.085, 0.002], self.sources[1] - [0, 0, 0.001]),
                    [0.045, 0.065, 0.08],
                ),
            ]
        )
        self.drop = trimesh.creation.icosphere(subdivisions=2)
        self.steps = 0

    def step(self, t, inputs):
        for _ in range(4):
            self.hw.step()
        a, b = self.flows
        wp.launch(
            _feed,
            1,
            inputs=[a.setup, b.setup, self.hw.gpu.record, a.records, b.records],
            device=a.device,
        )
        a.step()
        b.step()
        self.steps += 1

    def reset(self):
        self.steps = 0
        self.hw.gpu.reset()
        for f in self.flows:
            f.reset()
            f.setup.other.zero_()

    def register(self, front):
        self.rigid.register(front)
        if isinstance(front, HeadlessFrontend):
            return
        for name, m, c in self.static:
            front.add_mesh(name, m.vertices, m.faces, color=c, solid=True)
        fluid = self.cfg["fluid"]
        mesh = tube_mesh(fluid)

        def soft(key, shape, c):
            front.add_deformable_mesh(
                key, shape.vertices, shape.faces, color=c, solid=True
            )

        for i, f in enumerate(self.flows):
            front.add_mesh(
                f"glass/tube{i}",
                mesh.vertices,
                mesh.faces,
                color=(0.86, 0.93, 1.0),
                solid=True,
            )
            soft(f"liquid/column{i}", column_mesh(0.0, fluid), COLORS[i])
            soft(f"liquid/source{i}", reservoir_mesh(self.props[i].source), COLORS[i])
            for k in range(f.maximum + 1):
                soft(f"liquid/{i}_drop_{k}", self.drop, COLORS[i])
        soft("liquid/mix", reservoir_mesh(self.props[0].receiver), (0.34, 0.34, 0.12))

    def snapshot(self, front, t):
        if isinstance(front, HeadlessFrontend):
            return
        self.rigid.snapshot(front, t)
        volume = self.props[0].receiver

        def deform(key, mesh):
            front.update_dynamic_mesh(key, mesh.vertices, mesh.faces)

        for i, f in enumerate(self.flows):
            rec, s, drops = f.read()
            volume += rec["received"]
            item = self.hw.data.body(f"dropper_{i}")
            rot = Rotation.from_matrix(item.xmat.reshape(3, 3))
            tip = item.xpos + rot.apply([0.0, 0.0, -0.127])
            front.update_pose(f"glass/tube{i}", tip, rot.as_quat())
            content = column_mesh(float(s["liquid"]), self.cfg["fluid"])
            content.apply_transform(
                np.vstack((np.c_[rot.as_matrix(), tip], [0.0, 0.0, 0.0, 1.0]))
            )
            deform(f"liquid/column{i}", content)
            deform(
                f"liquid/source{i}",
                reservoir_mesh(float(rec["source"])).apply_translation(self.sources[i]),
            )
            flying = (f.released.numpy()[0] > 0) & (f.landed.numpy()[0] == 0)
            r = (self.props[i].fluid.detachment_volume * 0.75 / np.pi) ** (1.0 / 3)
            for k in range(f.maximum):
                vertices = self.drop.vertices * (r if flying[k] else 0.0)
                if flying[k]:
                    vertices += drops[k]
                front.update_dynamic_mesh(
                    f"liquid/{i}_drop_{k}", vertices, self.drop.faces
                )
            r = (max(float(s["pendant"]), 0.0) * 0.75 / np.pi) ** (1.0 / 3)
            front.update_dynamic_mesh(
                f"liquid/{i}_drop_{f.maximum}",
                self.drop.vertices * r + tip - [0.0, 0.0, r * 0.85],
                self.drop.faces,
            )
            front.update_scalar(f"loaded_{i}_ul", float(s["liquid"]) * 1.0e9)
            front.update_scalar(f"received_{i}_ul", float(rec["received"]) * 1.0e9)
            front.update_scalar(f"dropper_{i}_z", float(tip[2]))
        deform("liquid/mix", reservoir_mesh(float(volume)).apply_translation(RECEIVER))

    def verify(self):
        self.hw.gpu.observe()
        self.hw.gpu.validate()
        sample = self.hw.gpu.record.numpy()[1 : 4 * self.steps + 1]
        record = self.hw.gpu.track.numpy()[0]
        out = self.hw.measurements()
        self.events = []
        for i, f in enumerate(self.flows):
            rec, s, _ = f.read()
            trace = sample[:, i]
            hold = float(record[i]["held"])
            gap = clearance(trace, self.sources[i][0])
            stow = np.linalg.norm(trace[-1, :3] - [self.sources[i][0], 0.042, 0.063])
            f.validate(self.cfg["verification"], True)
            if hold < 8.0 or stow > 0.006 or gap < 0.001:
                raise AssertionError((i, hold, stow, gap))
            for k in range(int(rec["emitted"])):
                self.events.append(
                    {
                        "tool": i + 1,
                        "release_s": int(f.released.numpy()[0, k]) * self.dt,
                        "landed_s": int(f.landed.numpy()[0, k]) * self.dt,
                        "destination": int(f.destinations.numpy()[0, k]),
                    }
                )
            out.update(
                {
                    f"tool_{i + 1}_" + k: v
                    for k, v in {
                        "opposed_s": hold,
                        "stowed_error_m": float(stow),
                        "neck_clearance_m": gap,
                        "maximum_aspirated_ul": float(s["peak"]) * 1.0e9,
                        "received_ul": float(rec["received"]) * 1.0e9,
                        "drop_count": int(rec["emitted"]),
                        "balance_m3": float(rec["worst"]),
                        "spilled_ul": float(rec["spilled"]) * 1.0e9,
                    }.items()
                }
            )
        out["success"] = True
        return out


def build(cfg):
    from litchisim.engine.runner import DemoSetup

    pair = Pair(cfg)
    return surround(
        DemoSetup(
            dt=0.004,
            duration=pair.duration,
            every=10,
            step=pair.step,
            register=pair.register,
            snapshot=pair.snapshot,
            verify=pair.verify,
            runtime_backend=pair,
        ),
        laboratory,
    )


def view(t):
    x = 0.32 if t < 15.0 else 0.54
    u = t if t < 15.0 else t - 15.0
    if 0.56 < u < 2.0 or 11.97 < u < 13.42:
        return [x + 0.16, -0.395, 0.32], [x, 0.04, 0.165]
    if 3.24 < u < 7.26:
        return [x + 0.137, -0.521, 0.205], [x, -0.12, 0.112]
    if 8.4 < u < 10.77:
        return [0.519, -0.35, 0.17], [0.43, -0.12, 0.092]
    if 1.94 < u < 12.0 or 15.25 < t < 28.22:
        return [0.75, -0.747, 0.476], [0.425, -0.038, 0.176]
    return [1.173, -1.056, 0.704], [0.268, 0.04, 0.298]
