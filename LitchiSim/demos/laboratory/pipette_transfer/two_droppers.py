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


@wp.func
def _sample(
    p: _Setup, e: int, tool: int, sample: wp.array3d(dtype=float), other: wp.float64,
):
    p.tips[2 * e] = p.tips[2 * e + 1]
    p.tips[2 * e + 1] = wp.vec3d(
        wp.float64(sample[e, tool, 0]),
        wp.float64(sample[e, tool, 1]),
        wp.float64(sample[e, tool, 2]),
    )
    p.commands[e] = wp.float64(sample[e, tool, 6])
    p.other[e] = other


@wp.kernel(enable_backward=False)
def _feed(
    a: _Setup, b: _Setup, sample: wp.array3d(dtype=float),
    first: wp.array(dtype=_Record), second: wp.array(dtype=_Record),
):
    e = wp.tid()
    # Sample both contributions before advancing either liquid. The initial
    # receiver volume appears once in each tool's free-surface calculation.
    _sample(a, e, 0, sample, second[e].received)
    _sample(b, e, 1, sample, first[e].received)


@wp.kernel(enable_backward=False)
def _mix(
    a: _Setup, first: wp.array(dtype=_Record), second: wp.array(dtype=_Record),
    receiver: wp.array(dtype=wp.float64),
):
    e = wp.tid()
    left, right = first[e], second[e]
    volume = a.initial_receiver + left.received + right.received
    receiver[e] = volume
    if volume > a.volumes[a.volumes.shape[0] - 1] or not wp.isfinite(volume):
        left.invalid = 3
        first[e] = left


class Pair:
    def __init__(self, cfg):
        self.cfg = cfg
        self.dt = 0.004
        self.duration = 28.8
        self.sources = [np.array([px, -0.12, 0.002]) for px in [0.32, 0.54]]
        self.flows = []
        self.props = []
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
                    [src[0], 0.042, 0.063],
                    maximum=36,
                )
            )
            self.props.append(task)
        self.hw = h = Hardware(cfg, self.flows, self.props[0].fluid)
        self.rigid = fixture_setup(cfg, h, observe=h.gpu.observe, validate=h.gpu.validate)
        self.n, self.device = h.gpu.n, h.gpu.device
        self.receiver = wp.full(self.n, value=self.props[0].receiver,
                                dtype=wp.float64, device=self.device)
        self.all_worlds = wp.ones(self.n, dtype=bool, device=self.device)
        self.graphs = {}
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
        self.events = []
        self.success = None
        self.metrics = {}

    def set_action(self, action, mask=None):
        """Hold CUDA hand goals until the next command. None restores the reference."""
        g = self.hw.gpu
        if action is None:
            g.override.zero_()
            return
        if (not isinstance(action, wp.array) or action.dtype != wp.float32
                or action.device != self.device or action.shape != (self.n, 7)
                or not action.is_contiguous):
            raise ValueError("expected a contiguous (num_envs, 7) CUDA float32 action")
        if mask is not None:
            self._check_mask(mask)
        wp.copy(g.actions, action)
        if mask is None:
            g.override.fill_(True)
        else:
            wp.copy(g.override, mask)

    def _advance_liquid(self, k):
        a, b = self.flows
        wp.launch(
            _feed, self.n, inputs=[a.setup, b.setup, self.hw.gpu.sample, a.records, b.records],
        )
        a._enqueue(k)
        b._enqueue(k)
        wp.launch(_mix, self.n, inputs=[a.setup, a.records, b.records, self.receiver])

    def step(self, t=None, inputs=None):
        if inputs is not None and "action" in inputs:
            self.set_action(inputs["action"], inputs.get("action_mask"))
        for _ in range(4):
            self.hw.step()
        k = self.steps % 2
        if self.steps == 0:
            with wp.ScopedDevice(self.device):
                self._advance_liquid(k)
        else:
            if k not in self.graphs:
                with wp.ScopedDevice(self.device), wp.ScopedCapture(device=self.device) as capture:
                    self._advance_liquid(k)
                self.graphs[k] = capture.graph
            wp.capture_launch(self.graphs[k])
        self.steps += 1
        for flow in self.flows:
            flow.steps = self.steps

    def _check_mask(self, mask):
        if (not isinstance(mask, wp.array) or mask.device != self.device
                or mask.dtype != wp.bool or mask.shape != (self.n,) or not mask.is_contiguous):
            raise ValueError("expected a contiguous CUDA bool mask with one entry per world")

    def reset(self, mask=None):
        """Restart selected benches. Keep both particle buffers aligned with running peers."""
        if mask is not None:
            self._check_mask(mask)
        else:
            mask = self.all_worlds
            self.steps = 0
            self.hw.gpu.rigid.steps = 0
        self.events = []
        self.success = None
        self.metrics = {}
        a, b = self.flows
        with wp.ScopedDevice(self.device):
            self.hw.gpu.reset_selected(mask)
            for flow in self.flows:
                flow.reset_live(mask)
                flow.steps = self.steps
            wp.launch(_mix, self.n, inputs=[a.setup, a.records, b.records, self.receiver])

    def observations(self):
        """Live GPU buffers. Clone at an observation boundary to retain history."""
        g = self.hw.gpu
        return dict(
            time=g.stages.clock, qpos=g.rigid.data.qpos, qvel=g.rigid.data.qvel,
            tip_axis_compression=g.sample, contact_loads=g.loads, reactions=g.reactions,
            chamber=tuple(f.states for f in self.flows),
            transfer=tuple(f.records for f in self.flows), receiver=self.receiver,
        )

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
            flying = (f.released[:1].numpy()[0] > 0) & (f.landed[:1].numpy()[0] == 0)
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
        g = self.hw.gpu
        g.observe()
        g.validate()
        sample = g.sample.numpy()
        record = g.track.numpy()
        out = self.hw.measurements()
        limits = self.cfg["verification"]
        self.events = []
        self.success = np.ones(self.n, bool)
        for i, f in enumerate(self.flows):
            rec, state = f.records.numpy(), f.states.numpy()
            hold = record[:, i]["held"]
            gap = record[:, i]["gap"]
            parked = [self.sources[i][0], 0.042, 0.063]
            stow = np.linalg.norm(sample[:, i, :3] - parked, axis=1)
            self.success &= (
                (rec["invalid"] == 0)
                & (rec["worst"] <= limits["maximum_mass_balance_error_m3"])
                & (rec["gap"] >= 0.001)
                & (hold >= 8.0) & (stow <= 0.006) & (gap >= 0.001)
                & (record[:, i]["entered"] != 0)
                & (state["peak"] >= limits["minimum_aspirated_m3"])
                & (rec["received"] >= limits["minimum_received_m3"])
                & (rec["emitted"] >= limits["minimum_drops"])
                & (rec["spilled"] <= 1.e-12)
            )
            released = f.released[:1].numpy()[0]
            landed = f.landed[:1].numpy()[0]
            dest = f.destinations[:1].numpy()[0]
            for k in range(int(rec[0]["emitted"])):
                self.events.append(
                    dict(tool=i + 1, release_s=int(released[k]) * self.dt,
                         landed_s=int(landed[k]) * self.dt, destination=int(dest[k]))
                )
            metrics = dict(
                opposed_s=float(hold[0]), stowed_error_m=float(stow[0]),
                neck_clearance_m=float(gap[0]),
                maximum_aspirated_ul=float(state[0]["peak"]) * 1.e9,
                received_ul=float(rec[0]["received"]) * 1.e9,
                drop_count=int(rec[0]["emitted"]), balance_m3=float(rec[0]["worst"]),
                spilled_ul=float(rec[0]["spilled"]) * 1.e9,
                minimum_received_ul=float(rec["received"].min()) * 1.e9,
                worst_balance_m3=float(rec["worst"].max()),
                minimum_neck_clearance_m=float(gap.min()),
                minimum_tip_clearance_m=float(rec["gap"].min()),
                maximum_stowed_error_m=float(stow.max()),
                minimum_opposed_s=float(hold.min()),
                maximum_spilled_ul=float(rec["spilled"].max()) * 1.e9,
                invalid_worlds=int(np.count_nonzero(rec["invalid"])),
                missed_clearance=int(np.count_nonzero(np.minimum(gap, rec["gap"]) < 0.001)),
                missed_transfer=int(np.count_nonzero(rec["received"] < limits["minimum_received_m3"])),
            )
            out.update({f"tool_{i + 1}_{key}": val for key, val in metrics.items()})
        failed = np.flatnonzero(~self.success)
        out.update(success=not failed.size, worlds=self.n, successes=int(self.success.sum()))
        self.metrics = out
        if failed.size:
            raise AssertionError(
                f"failed {len(failed)} of {self.n} benches, first IDs {failed[:8]}, metrics {out}"
            )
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
