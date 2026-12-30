"""Selective episode reset for the native stirred pour."""

from typing import Any

import warp as wp


@wp.kernel(enable_backward=False)
def _restore(mask: wp.array(dtype=bool), home: wp.array(dtype=Any),
             live: wp.array(dtype=Any), stride: int):
    k = wp.tid()
    if mask[k // stride]:
        live[k] = home[k]


@wp.kernel(enable_backward=False)
def _clear_record(mask: wp.array(dtype=bool), q: wp.array(dtype=float),
                  history: wp.array2d(dtype=float)):
    i, j = wp.tid()
    if mask[0]:
        history[i, j] = 0.0
        if i == 0 and j < q.shape[0]:
            history[i, j] = q[j]


class EpisodeReset:
    """Save only persistent fields and values consumed before the next solve."""

    def __init__(self, p, accounting):
        self.p = p
        self.rows = []
        self.mask = wp.zeros(p.num_envs + 1, dtype=bool, device=p.device)

        def save(live, home=None):
            if live is None or not live.size:
                return
            if not live.is_contiguous or live.size % p.num_envs:
                raise ValueError("expected contiguous world-major reset state")
            if home is None:
                home = wp.clone(live)
            self.rows.append((home.flatten(), live.flatten(), live.size // p.num_envs))

        # Mujoco's masked reset clears integration, external loads and warm
        # starts. Restore this rig's actual home and the servo's FK caches.
        h = p.hand_motion
        d = h.rigid.data
        save(d.qpos, h.rigid.initial_q)
        save(d.qvel, h.rigid.initial_v)
        save(d.ctrl, h.initial_ctrl)
        for a in (d.xpos, d.xmat, d.xquat, d.xipos, d.xaxis, d.xanchor, d.qfrc_bias,
                  d.qacc, d.qacc_warmstart, h.rigid.invalid, h.tick, h.err, h.poses,
                  h.stats, h.loads, h.targets, h.override, h.residual, p.phase):
            save(a)
        for _, stats in h.arms:
            save(stats)

        for name in ("body_q", "body_qd", "body_f", "joint_q", "joint_qd",
                     "particle_q", "particle_qd", "particle_f"):
            save(getattr(p.state(), name), getattr(p._home, name))
        save(p.thermal_sensor.temperature, p._home_temperature)
        for a in (p.clock, p.linear, p.moment, p.reaction, p.peak, p.thermal_sensor.errors,
                  accounting.poses, accounting.sums, accounting.errors, accounting.since):
            save(a)
        if accounting.wall is not None:
            save(accounting.history)
            save(accounting.camera)

    def __call__(self, mask):
        p = self.p
        if (not isinstance(mask, wp.array) or mask.device != p.device or mask.dtype != wp.bool
                or mask.shape != (p.num_envs,) or not mask.is_contiguous):
            raise ValueError("expected one contiguous CUDA bool per world")
        h = p.hand_motion
        with wp.ScopedDevice(p.device):
            # Newton reserves the last mask entry for global data.
            wp.copy(self.mask, mask, count=p.num_envs)
            backend = h.rigid.solver.import_mujoco()[1]
            backend.reset_data(h.rigid.model, h.rigid.data, reset=mask)
            for home, live, stride in self.rows:
                wp.launch(_restore, live.size, inputs=[mask, home, live, stride])
            wp.launch(_clear_record, h.history.shape, inputs=[mask, h._home, h.history])
            p.parallel.reset_history(self.mask)
        h.report = {}
