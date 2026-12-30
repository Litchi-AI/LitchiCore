"""Native Panda, free hammer and guided nail in a single CUDA graph per tick."""

import warp as wp

from litchisim.engine.backend.cuda_mj import CudaMjStep
from litchisim.engine.backend.custom.nail_batch import NailBatch

from .gpu_contact import contacts, make_monitor, record
from .gpu_motion import apply, make_control


class HammerBatch:
    def __init__(self, task):
        sim = task.cfg["sim"]
        board = task.cfg["board"]
        n = sim.get("num_envs", 1)
        m = task.m
        r = self.rigid = CudaMjStep(
            m, task.d, device=sim.get("device", "cuda:0"), num_envs=n, contacts=64, rows=256,
            batch_sizes={"dof_frictionloss": n})
        self.law = NailBatch(r, board["entry_resistance_N"], board["gradient_N_m"],
                             position=m.nq-1, dof=m.nv-1, interval=task.interval)
        with wp.ScopedDevice(r.device):
            self.ctrl = make_control(task.arm, r.dt, n)
            self.trace = make_monitor(task.monitor, n, task.duration)
        self.reset()

    def reset(self):
        self.law.reset()
        x = self.trace
        x.last_hit.fill_(-1.)
        for field in (x.obs, x.speeds, x.window, x.events, x.recorded):
            field.zero_()

    def _tick(self):
        r = self.rigid
        d = r.data
        c = d.contact
        x = self.trace
        s = self.law.state
        self.law.prepare()
        wp.launch(apply, r.num_envs, inputs=[self.ctrl, s.ticks, s.interval, x.last_hit, d.qpos,
                                           d.qvel, d.qfrc_bias, d.qfrc_applied], device=r.device)
        r.integrate()
        x.loads.zero_()
        wp.launch(contacts, d.naconmax, inputs=[x, d.nacon, c.worldid, c.geom, c.frame, c.dist,
                                              c.efc_address, d.efc.force], device=r.device)
        wp.launch(record, r.num_envs, inputs=[x, s.ticks, s.previous, d.qpos, d.qvel, d.xpos, d.xmat],
                  device=r.device)
        self.law.account()
        r.check_step()

    def step(self, count):
        for _ in range(count):
            self.rigid.step(self._tick)

    def validate(self):
        self.rigid.validate()
        self.law.validate()
        x = self.trace
        if (x.obs.numpy()["count"] > x.events.shape[1]).any() or x.recorded.numpy()[0] > x.pulses.shape[0]:
            raise RuntimeError("hammer event or replay capacity exceeded")

    def read(self, monitor, *, pulses=False):
        """Mirror only the visible world at an observation boundary."""
        self.rigid.observe(monitor.d)
        x = self.trace
        current = x.obs[:1].numpy()[0]
        for key in ("lift", "max_lift", "force", "peak", "peak_1ms", "max_overlap", "bilateral_steps",
                    "prestrike_depth"):
            setattr(monitor, key, current[key].item())
        monitor.jaw_sides = int(current["jaws"])
        for key in ("first_grip", "lift_time"):
            value = current[key].item()
            setattr(monitor, key, None if self.rigid.steps == 0 or value < 0 else value)
        monitor.max_speed = x.speeds[:1].numpy()[0].copy()
        monitor.work = float(self.law.state.work[:1].numpy()[0])
        monitor.last_hit = float(x.last_hit[:1].numpy()[0])
        monitor.m.dof_frictionloss[-1] = self.rigid.model.dof_frictionloss[:1].numpy()[0, -1]
        events = x.events[:1].numpy()[0, :int(current["count"])]
        monitor.events = [dict(zip(events.dtype.names, record.tolist())) for record in events]
        if pulses:
            length = int(x.recorded.numpy()[0])
            monitor.pulses = x.pulses[:length].numpy().tolist() if length else []
