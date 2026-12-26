"""Torque-driven dual Panda workcell. MuJoCo Warp and material share one graph."""

import numpy as np
import warp as wp
from scipy.spatial.transform import Rotation

from litchisim.engine.backend import host_mjcf as mjcf
from litchisim.engine.backend.cuda_mj import CudaMjStep, DryData
from litchisim.engine.robot.panda_pair import monitor, servo, tick

from .arms import PINCH_APPROACH, build, plan
from .physics import Dough


@wp.kernel
def commands(
    i: wp.array(dtype=int),
    path: wp.array2d(dtype=float),
    override: wp.array2d(dtype=float),
    enabled: wp.array(dtype=int),
    limits: wp.array(dtype=wp.vec2),
    speeds: wp.array(dtype=float),
    dt: float,
    stop: wp.array(dtype=int),
    blocked: wp.array(dtype=int),
    approach: int,
    q: wp.array2d(dtype=float),
    action: wp.array2d(dtype=float),
):
    e, j = wp.tid()
    n = override.shape[1]
    if stop[e] != 0:
        action[e, j] = q[e, j]
        action[e, j + n] = 0.0
    elif enabled[e] == 0:
        if blocked[e] != 0 and i[0] >= approach:
            action[e, j] = path[approach, j]
            action[e, j + n] = 0.0
        else:
            action[e, j] = path[i[0], j]
            action[e, j + n] = path[i[0], j + n]
    else:
        v = wp.clamp(override[e, j], -1.0, 1.0) * speeds[j]
        p = action[e, j]
        angle = wp.clamp(p + v * dt, limits[j][0], limits[j][1])
        action[e, j] = angle
        action[e, j + n] = (angle - p) / dt


class Station:
    def __init__(
        self,
        num_envs,
        hz,
        substeps,
        gap,
        depth,
        yaw,
        offset,
        close,
        hands=False,
        ungrasp=False,
        roll_only=False,
        **material,
    ):
        if not wp.get_device().is_cuda:
            raise ValueError("Dough shaping requires CUDA")
        self.worlds = num_envs
        self.dt, self.substeps = 1.0 / hz, substeps
        self.hands = hands
        self.roll_only = roll_only
        options = {
            "gap": gap,
            "depth": depth,
            "yaw": yaw,
            "offset": offset,
            "close": close,
        }
        if hands:
            if roll_only:
                from . import rolling as rig
            else:
                from . import hands as rig

            self.m, self.visuals, self.speeds = rig.build(self.dt, yaw)
            x, jac = rig.plan(self.m, hz, **options, ungrasp=ungrasp)
            self.jac = wp.array(jac, dtype=wp.vec2)
            self.shift = wp.zeros(num_envs, dtype=wp.vec2)
            self.ids = [self.m.body(name).id for name in ("pin", "blade")]
            self.approach = round(rig.APPROACH * hz)
        else:
            self.m, self.visuals, self.speeds = build(self.dt)
            x = plan(self.m, hz, **options)
            self.ids = [self.m.body(f"a{i}_panda_link8").id for i in range(2)]
            self.approach = round(PINCH_APPROACH * hz)
        n = self.m.nu
        self.targets = x
        self.host = d = DryData(self.m)
        d.qpos[:n] = x[0, :n]
        mjcf.kinematics(self.m, d)
        self.arm = CudaMjStep(
            self.m,
            d,
            device=str(wp.get_device()),
            num_envs=num_envs,
            contacts=96 if hands else 64,
            rows=256 if hands else 128,
        )
        self.path = wp.array(x, dtype=float)
        self.blocked = wp.zeros(num_envs, dtype=int)
        self.stop = wp.zeros(num_envs, dtype=int)
        self.i = wp.zeros(1, dtype=int)
        self.peak = wp.zeros((num_envs, 5), dtype=float)
        self.action = wp.array(np.tile(self.targets[0], (num_envs, 1)), dtype=float)
        self.initial_action = wp.clone(self.action)
        self.override = wp.zeros((num_envs, n), dtype=float)
        self.enabled = wp.zeros(num_envs, dtype=int)
        self.limits = wp.array(self.m.jnt_range[:n], dtype=wp.vec2)
        self.speed_limit = wp.array(self.speeds, dtype=float)
        self.rods = wp.array(self.ids, dtype=int)
        self.initial = np.c_[
            d.site_xpos, Rotation.from_matrix(d.site_xmat.reshape(2, 3, 3)).as_quat()
        ]
        self.g = Dough(self, **material)
        if hands:
            from .grasp import Grasp

            self.g.fingers = Grasp(self)

    def enqueue(self):
        d = self.arm.data
        wp.launch(
            commands,
            (self.worlds, self.m.nu),
            inputs=[
                self.i,
                self.path,
                self.override,
                self.enabled,
                self.limits,
                self.speed_limit,
                self.dt,
                self.stop,
                self.blocked,
                self.approach,
                d.qpos,
                self.action,
            ],
        )
        if self.hands:
            self.g.fingers.control(self)
        else:
            wp.launch(
                servo,
                (self.worlds, 14),
                inputs=[d.qpos, d.qvel, d.qfrc_bias, self.action, d.ctrl],
            )
        self.arm.integrate()
        d.xfrc_applied.zero_()
        self.g.advance(self.stop)
        wp.launch(tick, 1, inputs=[self.i])
        if self.hands:
            self.g.fingers.measure(self)
        else:
            wp.launch(
                monitor,
                (self.worlds, 14),
                inputs=[
                    d.qpos,
                    d.qvel,
                    d.ctrl,
                    self.limits,
                    self.speed_limit,
                    self.peak,
                    d.nacon,
                    d.nacon,
                    d.naconmax,
                ],
            )
        self.arm.check_step()

    def step(self):
        if self.arm.steps >= len(self.targets):
            raise RuntimeError("Episode ended, call reset()")
        self.arm.step(self.enqueue)

    def reset(self):
        self.arm.reset()
        for field in (
            self.i,
            self.peak,
            self.blocked,
            self.stop,
            self.override,
            self.enabled,
        ):
            field.zero_()
        wp.copy(self.action, self.initial_action)
        if self.hands:
            self.shift.zero_()
        self.g.reset()
