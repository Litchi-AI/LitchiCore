"""Coupled free stock, nail, hammer and torque-driven hands on CUDA."""

import mujoco as mj
import numpy as np
import warp as wp

from litchisim.engine.backend.cuda_mj import CudaMjStep, reduction_levels
from litchisim.engine.backend.custom.nail_batch import Bore, TorqueCommands, WorldReset, apply_bore

from .device import (Recording, advance_index, arm_torque, before_step, contacts,
                     drive_state, pose_samples, set_drive)
from .scene import BORE, HEIGHT, M, NAIL, T

FPS = 25
STATE = mj.mjtState.mjSTATE_INTEGRATION


def classification(m, names):
    kind = np.zeros((m.ngeom, m.ngeom), int)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            h = 0
            if b == "handle" and m.body(m.geom_bodyid[i]).name.startswith("right_"):
                h = 1 if "thumb" in a else 2
            if (a.startswith("rock") or a == "face") and b.startswith("wood"):
                h = 3
            if a.startswith("tine") and b == "head":
                h = 4 if a.endswith("_0") else 5
            if a.startswith("tine") and b == "shank":
                h = 6
            if a.startswith("tine") and b.startswith("wood"):
                h = 7
            if a in ("shank", "head") and b.startswith("wood"):
                h = 8
            if a.startswith("wood") and b == "table":
                h = 9
            if a == "face" and b == "head":
                h = 25
            if h:
                kind[i, j] = kind[j, i] = h
    return kind


class ClawBatch:
    """Keep only current observations for training or record the entire interval for scoring."""

    def __init__(self, m, d, times, plans, selection, hz, depth, offset, strength,
                 *, compression=1.0, resume=None, device="cuda:0", record=False):
        if m.opt.cone != mj.mjtCone.mjCONE_ELLIPTIC or m.nu or m.ntendon:
            raise ValueError("expected elliptic contact and directly torque-driven hands")
        n = len(selection)
        self.m, self.hz, self.length = m, hz, len(times)
        self.record = record
        self.measure = None
        self.names = [m.geom(i).name for i in range(m.ngeom)]
        start = round(times[0] * hz)
        memory = np.tile([0., depth*M], (n, 1))
        if resume is not None:
            mj.mj_setState(m, d, resume["integration"], STATE)
            memory[:] = resume["bore"]
            if not np.isclose(d.time, times[0], atol=1.e-8, rtol=0):
                raise ValueError("State and controller times differ")
        r = self.rigid = CudaMjStep(m, d, device=device, num_envs=n, contacts=128, rows=512)
        self.backend = r.solver.import_mujoco()[1]
        with wp.ScopedDevice(r.device):
            r.model.body_tree = reduction_levels(m)
            self.drive = drive_state(m, plans, selection, start, start+self.length)
            if resume is None:
                q = np.tile(d.qpos, (n, 1))
                q[:, :58] = np.stack([plan.pos[0] for plan in plans])[selection]
                r.initial_q.assign(q)
                wp.copy(r.data.qpos, r.initial_q)
            else:
                # Exact warm start and applied loads accompany q and v on handoff.
                r.data.qacc_warmstart.assign(np.tile(d.qacc_warmstart, (n, 1)))
                r.data.qfrc_applied.assign(np.tile(d.qfrc_applied, (n, 1)))
                r.data.time.fill_(d.time)
            b = self.bore = Bore()
            b.board, b.nail = m.body("stock").id, m.body("nail").id
            b.q_board, b.q_nail = int(m.joint("stock").dofadr[0]), int(m.joint("nail").dofadr[0])
            b.centre = wp.vec3(NAIL*M, 0., T*M/2)
            b.half_width = BORE*M
            b.hz, b.compression = float(hz), float(compression)
            b.gradient = wp.empty(n, dtype=float)
            self.set_strength(strength)
            b.memory = wp.array(memory, dtype=wp.vec2)
            b.local = wp.zeros(n, dtype=wp.vec3)
            b.reaction = wp.zeros(n, dtype=wp.vec2)
            x = self.capture = Recording()
            x.hammer, x.height, x.offset = m.body("hammer").id, HEIGHT*M, offset*M
            x.kind = wp.array(classification(m, self.names), dtype=int)
            x.frame_stride, x.first = hz // FPS, start
            rows = self.length if record else 1
            frames = (rows + x.frame_stride - 1) // x.frame_stride
            x.poses = wp.empty((n, frames, m.nq), dtype=float)
            x.trace = wp.zeros((n, rows, 31), dtype=float)
            x.unknown = wp.zeros((n, (m.ngeom*m.ngeom + 31)//32), dtype=int)
            x.overlap = wp.zeros(n, dtype=float)
            limits = np.full(58, 1.2)
            limits[plans[0].arm] = plans[0].arm_limit
            self.policy = TorqueCommands(r, limits)
            history = (self.drive.index, self.drive.residual, b.memory, b.local, b.reaction, x.unknown, x.overlap,
                       self.policy.command, self.policy.enabled)
            # A full recording is read only after every row has been replaced.
            if not record:
                history += (x.trace,)
            self._restore = WorldReset(r, history)

    def set_strength(self, strength):
        r = self.rigid
        a = np.broadcast_to(np.asarray(strength, dtype=np.float32), (r.num_envs,))
        if not np.isfinite(a).all() or (a < 0).any():
            raise ValueError("wood strength must be finite and nonnegative")
        self.bore.gradient.assign(840.*a)

    def reset(self, worlds=None):
        """Reset all worlds or just the supplied indices or CUDA boolean mask."""
        r = self.rigid
        if worlds is None:
            worlds = np.arange(r.num_envs)
            r.steps = 0
        self._restore(worlds)

    def _tick(self):
        r = self.rigid
        s, b, x = self.drive, self.bore, self.capture
        m, d, dev, n = r.model, r.data, r.device, r.num_envs
        # Compute current M and bias without a redundant collision pass.
        r.solver.kinematics(com=True)
        self.backend.crb(m, d)
        self.backend.rne(m, d)
        wp.launch(set_drive, (n, 58), inputs=[s, d.qpos, d.qvel, d.qfrc_bias, d.qfrc_applied], device=dev)
        self.backend.mul_m(m, d, s.torque, s.acceleration)
        wp.launch(arm_torque, (n, 14), inputs=[s, d.qvel, d.qfrc_bias, d.qfrc_applied], device=dev)
        self.policy.apply(s.index)
        wp.launch(apply_bore, n, inputs=[b, d.xpos, d.xmat, d.qfrc_applied], device=dev)
        if self.record or self.measure is not None:
            wp.launch(pose_samples, (n, self.m.nq), inputs=[x, s.index, d.qpos], device=dev)
        wp.launch(before_step, n, inputs=[x, b, s.index, d.xpos, d.xmat, d.qvel], device=dev)
        r.integrate()
        c = d.contact
        wp.launch(contacts, d.naconmax, inputs=[x, s.index, d.nacon, c.worldid, c.geom, c.dist,
                                              c.efc_address, d.efc.force], device=dev)
        if self.measure is not None:
            self.measure(self)
        wp.launch(advance_index, n, inputs=[s.index], device=dev)
        r.check_step()

    def step(self, count=1):
        for _ in range(count):
            self.rigid.step(self._tick)

    def validate(self):
        self.rigid.validate()
        if not np.isfinite(self.bore.memory.numpy()).all():
            raise RuntimeError("non-finite bore state")

    def results(self):
        """Download a complete scored recording only at the end of the interval."""
        if not self.record or not np.all(self.drive.index.numpy() == self.length):
            raise RuntimeError("request a complete recording for every world")
        self.validate()
        m, r, x = self.m, self.rigid, self.capture
        d = mj.MjData(m)
        trace = x.trace.numpy()
        poses = x.poses.numpy()
        if not np.isfinite(trace).all() or not np.isfinite(poses).all():
            raise RuntimeError("non-finite recording")
        fields = {k: getattr(r.data, k).numpy() for k in ("qpos", "qvel", "qfrc_applied", "qacc_warmstart")}
        packed = x.unknown.numpy().view(np.uint8)
        memory = self.bore.memory.numpy()
        results = []
        for e in range(r.num_envs):
            for key, values in fields.items():
                getattr(d, key)[:] = values[e]
            d.time = (x.first + self.length) / self.hz
            state = np.empty(mj.mj_stateSize(m, STATE))
            mj.mj_getState(m, d, state, STATE)
            pairs = np.flatnonzero(np.unpackbits(packed[e], bitorder="little"))
            names = [(self.names[i//m.ngeom], self.names[i%m.ngeom]) for i in pairs]
            values = trace[e].astype(float)
            values[:, 0] = (x.first + np.arange(self.length)) / self.hz
            results.append(dict(integration=state, bore=memory[e].astype(float), poses=poses[e].astype(float),
                                trace=values, unknown=np.array(sorted(names), dtype=str), hz=self.hz))
        return results
