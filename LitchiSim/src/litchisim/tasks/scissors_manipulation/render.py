"""Render a policy rollout to a Rerun ``.rrd`` recording (and optionally an mp4).

Rerun has no rrd-to-video export, so deliverable videos are produced directly:
every frame is rendered offscreen with Newton's ViewerGL and piped to ffmpeg.
Overlays: green = demo target keypoints, red = actual object keypoints.

Usage:
    uv run python -m litchisim.tasks.scissors_manipulation.render \
        --checkpoint outputs/scissors_manipulation/training/<run>/model_XXXX.pt \
        --out-rrd rollout.rrd [--out-mp4 rollout.mp4] [--gravity 9.81] [--seed 0]

View the recording with: uv run rerun rollout.rrd
"""

from __future__ import annotations

import argparse
import subprocess

import numpy as np
import torch

WIDTH, HEIGHT = 1280, 960


def _camera(viewer, look: np.ndarray, eye: np.ndarray) -> None:
    import warp as wp

    d = look - eye
    yaw = float(np.degrees(np.arctan2(d[1], d[0])))
    pitch = float(np.degrees(np.arctan2(d[2], np.linalg.norm(d[:2]))))
    viewer.set_camera(wp.vec3(*eye.tolist()), pitch, yaw)


def render(
    checkpoint: str,
    out_rrd: str,
    *,
    out_mp4: str | None = None,
    gravity: float = 9.81,
    seed: int = 0,
    device: str = "cuda:0",
) -> dict:
    import rerun as rr

    _orig_spawn = rr.spawn
    rr.spawn = lambda **k: None  # headless: record to file only
    import newton.viewer as nv

    from litchisim.rl import RLEnvironment, RslRlVecEnvWrapper
    from litchisim.rl.rsl_rl import LitchiSimOnPolicyRunner

    from .env_cfg import make_scissors_manipulation_env_cfg
    from .rl_cfg import make_scissors_manipulation_ppo_cfg

    torch.manual_seed(seed)
    cfg = make_scissors_manipulation_env_cfg(device=device, num_envs=1, training=False)
    env = RLEnvironment(cfg, device=device)
    env.runtime.set_gravity(-gravity)
    wrapped = RslRlVecEnvWrapper(env)
    runner = LitchiSimOnPolicyRunner(wrapped, make_scissors_manipulation_ppo_cfg().to_dict(), None, device)
    runner.load(checkpoint, map_location=device)
    policy = runner.get_inference_policy(device=device)

    be = env.runtime.backend
    viewer = nv.ViewerRerun(
        app_id="scissors-manipulation", serve_web_viewer=False,
        record_to_rrd=out_rrd, keep_historical_data=True,
    )
    rr.spawn = _orig_spawn
    viewer.set_model(be.model)
    glv = None
    ff = None
    if out_mp4 is not None:
        glv = nv.ViewerGL(width=WIDTH, height=HEIGHT, headless=True)
        glv.set_model(be.model)
        ff = subprocess.Popen(
            ["ffmpeg", "-y", "-f", "rawvideo", "-pix_fmt", "rgb0", "-s", f"{WIDTH}x{HEIGHT}",
             "-r", "30", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", out_mp4],
            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )

    errs: list[float] = []
    try:
        obs, _ = wrapped.reset()
        obj0 = env.runtime.signal("object_pos")[0].cpu().numpy()
        if glv is not None:
            # Camera framed so the lifted hand stays in view through the whole demo.
            _camera(glv, obj0 + np.array([0.0, 0.0, 0.10]), obj0 + np.array([0.55, -0.55, 0.42]))
        t = 0.0
        for _ in range(env.runtime.motion.length):
            with torch.inference_mode():
                obs, _, _, _ = wrapped.step(policy(obs))
            viewer.begin_frame(t)
            viewer.log_state(be.state_0)
            tgt = env.runtime.signal("target_object_keypoints")[0].cpu().numpy()
            cur = env.runtime.signal("current_object_keypoints")[0].cpu().numpy()
            rr.log("overlay/target_keypoints", rr.Points3D(tgt, colors=[0, 200, 0], radii=0.004))
            rr.log("overlay/current_keypoints", rr.Points3D(cur, colors=[220, 40, 40], radii=0.004))
            viewer.end_frame()
            errs.append(float(np.linalg.norm(cur - tgt, axis=-1).mean()))
            if ff is not None:
                glv.begin_frame(t)
                glv.log_state(be.state_0)
                glv.end_frame()
                frame = glv.get_frame().numpy().astype(np.uint8)
                if frame.shape[-1] == 3:
                    frame = np.concatenate(
                        [frame, np.zeros((*frame.shape[:2], 1), np.uint8)], axis=-1
                    )
                ff.stdin.write(frame.tobytes())
            t += 1.0 / 30.0
    finally:
        if ff is not None:
            ff.stdin.close()
            ff.wait()
        env.close()

    return {
        "frames": len(errs),
        "mean_keypoint_err": float(np.mean(errs)),
        "max_keypoint_err": float(np.max(errs)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-rrd", required=True)
    parser.add_argument("--out-mp4")
    parser.add_argument("--gravity", type=float, default=9.81)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    stats = render(
        args.checkpoint, args.out_rrd,
        out_mp4=args.out_mp4, gravity=args.gravity, seed=args.seed, device=args.device,
    )
    for k, v in stats.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
