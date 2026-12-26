"""Strike three independently tuned bars and lift the mallet after each impact."""

from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from demos.food.meat_cutting.materials import wood_texture
from litchisim.engine.backend.mujoco_contacts import (
    ContactSequence,
    bounded,
)
from litchisim.engine.mujoco_fixture import fixture_setup, fixture_spec
from litchisim.engine.robot.panda_hand import PandaHand
from .bars import NODES, make_bars

PHRASE = (0, 2, 4)


class Chime(ContactSequence):
    def __init__(self, cfg):
        spec = fixture_spec(Path(__file__).with_name("fixture.xml"), cfg)
        opts = cfg["chime"]
        self.clearance = bounded(
            opts["strike_clearance_m"], "strike_clearance_m", 0.0, 0.09
        )
        spec.body("instrument").pos[0] += bounded(
            opts["instrument_shift_m"], "instrument_shift_m", -0.03, 0.03
        )
        self.bars = make_bars(spec)
        self.closure = bounded(opts.get("grip", 0.80), "grip", 0.0, 1.0)
        self.home = np.array(spec.body("mallet").pos)
        self.hand = PandaHand(
            spec,
            "right",
            self.home + [0, 0, 0.012],
            base=[-0.63, 0.21, 0.0],
            yaw=-53,
            adapter=10,
            opening=0.045,
            closing=-0.016,
            wrap=True,
            basis=(
                Rotation.from_euler("z", 90, degrees=True)
                * Rotation.from_euler("x", -30, degrees=True)
            ).as_matrix(),
        )
        self.torque_arms = (self.hand,)
        super().__init__(spec)
        self.hand.bind(self)
        self.head = self.data.geom("mallet_head")
        self.head_id = self.model.geom("mallet_head").id
        self.bar_ids = {
            self.model.geom(f"key_{i}").id: i for i in range(len(self.bars))
        }
        from .gpu import ChimeBatch

        self.hits = []
        self.gripped = self.clear = self.loft = 0.0
        self.gpu = ChimeBatch(self, cfg, PHRASE)

    def step(self):
        self.gpu.step()

    @staticmethod
    def metrics(hits, gripped, clear, loft):
        notes = [h for h in hits if h["impulse"] > 0.00010]
        result = {
            "hits": len(notes),
            "gripped_s": float(gripped),
            "clear_s": float(clear),
            "last_clearance_m": float(loft),
            "success": bool(
                tuple(h["bar"] for h in notes) == PHRASE
                and float(clear) > 0.45
                and float(gripped) > 2.0
            ),
        }
        return result

    def measurements(self):
        result = {
            **self.report(),
            **{k: v for h in self.torque_arms for k, v in h.arm_metrics().items()},
            **self.metrics(self.hits, self.gripped, self.clear, self.loft),
        }
        notes = [h for h in self.hits if h["impulse"] > 0.00010]
        for k, h in enumerate(notes):
            prefix = f"hit_{k}"
            i = h["bar"]
            m = self.bars[i][1]
            x = h["position_sum"] / h["impulse"]
            result.update(
                {
                    prefix + "_bar": i,
                    prefix + "_s": h["time"],
                    prefix + "_Ns": h["impulse"],
                    prefix + "_x": x,
                }
            )
            for j, f in enumerate(m.frequencies_hz):
                result[f"{prefix}_mode_{j}_hz"] = float(f)
                result[f"{prefix}_mode_{j}_participation"] = float(
                    np.interp(x, NODES, m.transverse_shapes[:, j])
                    * m.transverse_shapes[-1, j]
                )
        return result


def build(cfg):
    w = Chime(cfg)
    setup = fixture_setup(
        cfg,
        w,
        observe=w.gpu.observe,
        validate=w.gpu.validate,
        textures={"table": ((0, 1), wood_texture), "frame": ((0, 1), wood_texture)},
    )

    from litchisim.render.scene_camera import observe_with_camera

    def framing(camera, time):
        if 0.31 <= time < 1.22:
            return [0.115, -0.86, 0.345], [-0.17, -0.32, 0.142]
        if time < 1.98 or time >= 5.93:
            return [0.075, -1.298, 0.66], [-0.26, -0.076, 0.314]
        return camera.eye, camera.target

    return observe_with_camera(setup, cfg, framing)
