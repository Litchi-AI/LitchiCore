"""Replay a pre-cut state with and without the palm and finger support."""

import json

import mujoco as mj
import numpy as np

from litchisim.engine.backend import host_mjcf as mjcf


def check(folder):
    frame = 10
    duration = 0.120
    xml = (folder / "apple.xml").read_text()
    with np.load(folder / "apple.npz") as archive:
        q, v, ctrl = (archive[key][frame] for key in ("q", "v", "ctrl"))

    def drop(enabled):
        model = mj.MjModel.from_xml_string(xml)
        apple = model.body("apple")
        joint = apple.jntadr[0]
        if (
            apple.jntnum[0] != 1
            or model.jnt_type[joint] != mj.mjtJoint.mjJNT_FREE
            or model.neq
        ):
            raise ValueError("Expected a free apple without equality constraints")
        data = mj.MjData(model)
        data.qpos[:] = q
        data.qvel[:] = v
        data.ctrl[:] = ctrl
        if not enabled:
            model.geom_conaffinity[model.geom("rind").id] = 0
        z = model.jnt_qposadr[joint] + 2
        for _ in range(round(duration / model.opt.timestep)):
            mjcf.advance(model, data)
        return float((q[z] - data.qpos[z]) * 1000)

    report = {
        "initial_frame": frame,
        "duration_s": duration,
        "contact_drop_mm": drop(True),
        "no_contact_drop_mm": drop(False),
    }
    (folder / "grip.json").write_text(json.dumps(report, indent=2) + "\n")
