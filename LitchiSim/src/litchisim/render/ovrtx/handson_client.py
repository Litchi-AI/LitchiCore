"""Stream measured poses to an isolated, render-only Isaac Sim worker.

The three output cameras use the caller's intrinsics and distortion maps.
A prepared stage can be replayed without a live MuJoCo simulation.
"""

from __future__ import annotations

import atexit
import json
import os
import socket
import struct
import subprocess
import sys
from contextlib import suppress
from pathlib import Path
from threading import Event, Thread
from typing import Any, Self

import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

CAMERA_ORDER = ("cam0", "cam1", "cam2")


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("HandsOn PT worker closed connection unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def discover_isaac_python(explicit: str | Path | None = None) -> Path:
    """Prefer the requested interpreter, then a configured worker, then this environment."""
    path = (
        explicit
        or os.environ.get("HANDSON_PT_ISAAC_PYTHON")
        or os.environ.get("HARVEST_SIM_OVRTX_PYTHON")
    )
    python = Path(path or sys.executable).expanduser().absolute()
    if not python.is_file():
        raise FileNotFoundError(f"Missing Isaac Sim Python interpreter: {python}")
    return python


class HandsonPTClient:
    """Persistent client for Isaac Sim 5.1 HandsOn PathTracing 3-camera mirror worker."""

    CAMERA_ORDER = CAMERA_ORDER

    def __init__(
        self,
        *,
        usd_dir: str | Path,
        camera_cfg_path: str | Path,
        xml_path: str | Path | None = None,
        scene_spec_path: str | Path | None = None,
        scene_spec: dict[str, Any] | None = None,
        visual_preset_path: str | Path | None = None,
        rebuild_usd: bool = False,
        isaac_python: str | Path | None = None,
        renderer: str = "PathTracing",
        width: int = 1280,
        height: int = 720,
        spp: int | None = None,
        max_bounces: int | None = None,
        max_specular_bounces: int | None = None,
        denoise: bool | None = None,
        tonemap_op: str | int | None = None,
        camera_shutter: float | None = None,
        f_number: float | None = None,
        cm2_factor: float | None = None,
        film_iso: dict[str, float] | float | None = None,
        white_balance: list[float] | dict[str, list[float]] | None = None,
        rt_subframes: int = 1,
        enable_depth: bool = False,
        startup_timeout_s: float = 150.0,
        worker_log_path: str | Path | None = None,
    ):
        self.usd_dir = Path(usd_dir).resolve()
        self.cfg = yaml.safe_load(Path(camera_cfg_path).read_text(encoding="utf-8"))
        self.width = int(width)
        self.height = int(height)
        if self.width <= 0 or self.height <= 0 or self.width * 9 != self.height * 16:
            raise ValueError(
                "The USD pinhole requires a positive 16:9 render resolution"
            )
        self.rt_subframes = int(rt_subframes)
        if not 1 <= self.rt_subframes <= 255:
            raise ValueError("rt_subframes must be between 1 and 255")
        self.enable_depth = bool(enable_depth)
        self.renderer = str(renderer)
        self._proc: subprocess.Popen | None = None
        self._conn: socket.socket | None = None
        self._reader: Thread | None = None
        self._log_fh = None
        self.startup_logs: list[str] = []

        # 1. Build USD stage if requested or missing
        usda_path = self.usd_dir / "scene.usda"
        manifest_path = self.usd_dir / "usd_manifest.json"
        if rebuild_usd or not (usda_path.is_file() and manifest_path.is_file()):
            if xml_path is None:
                raise ValueError(
                    "xml_path is required when usd_dir does not contain scene.usda & usd_manifest.json"
                )
            from .handson_usd import build_handson_usd

            self.manifest = build_handson_usd(
                xml_path,
                self.usd_dir,
                scene_spec_path=scene_spec_path,
                scene_spec=scene_spec,
                visual_preset_path=visual_preset_path,
            )
        else:
            self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

        self.body_ids = [int(b["mj_body_id"]) for b in self.manifest["bodies"]]

        # Resolve initial render defaults from manifest + explicit overrides
        rdef = self.manifest.get("render_defaults") or {}
        pt_def = rdef.get("pathtracing") or {}
        exp_def = rdef.get("exposure") or {}
        tm_def = rdef.get("tonemap") or {}

        eff_spp = int(spp if spp is not None else pt_def.get("spp", 32))
        eff_bounces = int(
            max_bounces if max_bounces is not None else pt_def.get("max_bounces", 8)
        )
        eff_spec_bounces = int(
            max_specular_bounces
            if max_specular_bounces is not None
            else pt_def.get("max_specular_bounces", 8)
        )
        eff_denoise = bool(
            denoise if denoise is not None else pt_def.get("denoise", True)
        )
        eff_tm_op = str(
            tonemap_op if tonemap_op is not None else tm_def.get("op", "Aces")
        )
        eff_shutter = float(
            camera_shutter
            if camera_shutter is not None
            else exp_def.get("camera_shutter", 62.5)
        )
        eff_fnum = float(
            f_number if f_number is not None else exp_def.get("f_number", 5.0)
        )
        eff_cm2 = float(
            cm2_factor if cm2_factor is not None else exp_def.get("cm2_factor", 1.0)
        )

        iso_def = exp_def.get("film_iso") or {
            "cam0": 260.0,
            "cam1": 690.0,
            "cam2": 590.0,
        }
        if isinstance(film_iso, dict):
            eff_iso = {
                c: float(film_iso.get(c, iso_def.get(c, 260.0))) for c in CAMERA_ORDER
            }
        elif film_iso is not None:
            eff_iso = {c: float(film_iso) for c in CAMERA_ORDER}
        else:
            eff_iso = {c: float(iso_def.get(c, 260.0)) for c in CAMERA_ORDER}

        # The USD pinhole has 90 degrees vertical field of view.
        try:
            import cv2
        except ImportError as exc:
            raise ImportError(
                "Calibrated camera remapping needs OpenCV. Install the vision extra."
            ) from exc
        interp_map = {
            "linear": cv2.INTER_LINEAR,
            "cubic": cv2.INTER_CUBIC,
            "area": cv2.INTER_AREA,
            "nearest": cv2.INTER_NEAREST,
        }
        self.maps_rgb: dict[str, np.ndarray] = {}
        self.intrinsics: dict[str, np.ndarray] = {}
        self.distortion: dict[str, np.ndarray] = {}
        self.interp: dict[str, int] = {}
        cams = self.cfg["cameras"]
        for cname in CAMERA_ORDER:
            cc = cams[cname]
            ow, oh = int(cc["out_width"]), int(cc["out_height"])
            K = np.asarray(cc["K"], dtype=np.float64)
            D = np.asarray(cc["D"], dtype=np.float64)
            if (
                ow <= 0
                or oh <= 0
                or K.shape != (3, 3)
                or not np.isfinite(K).all()
                or min(K[0, 0], K[1, 1]) <= 0
            ):
                raise ValueError(f"Invalid dimensions or intrinsics for {cname}")
            if D.size not in (4, 5, 8, 12, 14) or not np.isfinite(D).all():
                raise ValueError(f"Invalid OpenCV distortion vector for {cname}")
            D = D.reshape(-1)
            self.intrinsics[cname] = K
            self.distortion[cname] = D
            self.interp[cname] = interp_map[
                str(cc.get("remap_interp", "linear")).lower()
            ]
            yy, xx = np.indices((oh, ow), dtype=np.float32)
            rays = cv2.undistortPoints(
                np.stack((xx, yy), axis=-1).reshape(-1, 1, 2), K, D
            ).reshape(oh, ow, 2)
            self.maps_rgb[cname] = (
                rays * (self.height / 2.0)
                + np.array([(self.width - 1) / 2.0, (self.height - 1) / 2.0])
            ).astype(np.float32)

        # 3. Launch persistent headless Isaac Sim 5.1 PathTracing worker
        py_bin = discover_isaac_python(isaac_python)
        self.port = 0  # The worker reports the port assigned by the OS after bind.
        worker_script = Path(__file__).with_name("handson_worker.py")
        cmd = [
            str(py_bin),
            "-u",
            str(worker_script),
            "--usda",
            str(usda_path),
            "--manifest",
            str(manifest_path),
            "--port",
            str(self.port),
            "--width",
            str(self.width),
            "--height",
            str(self.height),
            "--renderer",
            self.renderer,
            "--spp",
            str(eff_spp),
            "--max-bounces",
            str(eff_bounces),
            "--max-specular-bounces",
            str(eff_spec_bounces),
            "--tonemap-op",
            eff_tm_op,
            "--camera-shutter",
            str(eff_shutter),
            "--f-number",
            str(eff_fnum),
            "--cm2-factor",
            str(eff_cm2),
            "--film-iso-cam0",
            str(eff_iso["cam0"]),
            "--film-iso-cam1",
            str(eff_iso["cam1"]),
            "--film-iso-cam2",
            str(eff_iso["cam2"]),
            "--rt-subframes",
            str(self.rt_subframes),
        ]
        if not eff_denoise:
            cmd.append("--no-denoise")
        if self.enable_depth:
            cmd.append("--enable-depth")

        # Drain the pipe throughout the session. A synchronous readline here
        # could block past the startup deadline or stall a verbose worker.
        if worker_log_path is not None:
            lp = Path(worker_log_path)
            lp.parent.mkdir(parents=True, exist_ok=True)
            self._log_fh = lp.open("w", encoding="utf-8")

        ready = Event()

        def read_output(stream) -> None:
            with stream:
                try:
                    for line in stream:
                        if self._log_fh is not None:
                            self._log_fh.write(line)
                            self._log_fh.flush()
                        if not ready.is_set():
                            self.startup_logs.append(line.rstrip())
                            if line.startswith("HANDSON_PT_READY port="):
                                self.port = int(line.split()[1].split("=")[1])
                                ready.set()
                finally:
                    ready.set()  # Also report early exit to the waiting client.

        started = False
        try:
            self._proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            self._reader = Thread(
                target=read_output, args=(self._proc.stdout,), daemon=True
            )
            self._reader.start()
            if not ready.wait(startup_timeout_s) or not self.port:
                tail = "\n".join(self.startup_logs[-30:])
                raise RuntimeError(
                    f"Isaac Sim worker did not start. Check isaac_python and dependencies.\n{tail}"
                )
            self._conn = socket.create_connection(
                ("127.0.0.1", self.port), timeout=startup_timeout_s
            )
            self._conn.settimeout(None)
            init_wb = (
                white_balance
                if white_balance is not None
                else exp_def.get("white_balance")
            )
            if init_wb is not None:
                self.set_scene_params({"exposure": {"white_balance": init_wb}})
            started = True
        finally:
            if not started:
                self.close()
        atexit.register(self.close)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def set_scene_params(self, params: dict[str, Any]) -> None:
        """Hot-reload OmniPBR materials, lights, exposure/tonemap, or spp live in memory (cmd=2)."""
        if self._conn is None:
            raise RuntimeError("HandsonPTClient is closed")
        blob = json.dumps(params).encode("utf-8")
        self._conn.sendall(struct.pack("<II", 2, len(blob)) + blob)
        ack = struct.unpack("<I", _recv_exact(self._conn, 4))[0]
        if ack != 0:
            raise RuntimeError(f"HandsOn PT worker rejected scene params (ack={ack})")

    def set_exposure(
        self,
        *,
        film_iso: dict[str, float] | float | None = None,
        camera_shutter: float | None = None,
        f_number: float | None = None,
        cm2_factor: float | None = None,
        white_balance: list[float] | dict[str, list[float]] | None = None,
        tonemap_op: str | int | None = None,
    ) -> None:
        """Convenience wrapper for live exposure & tonemap updates via cmd=2."""
        exp: dict[str, Any] = {}
        if film_iso is not None:
            exp["film_iso"] = film_iso
        if camera_shutter is not None:
            exp["camera_shutter"] = float(camera_shutter)
        if f_number is not None:
            exp["f_number"] = float(f_number)
        if cm2_factor is not None:
            exp["cm2_factor"] = float(cm2_factor)
        if white_balance is not None:
            exp["white_balance"] = white_balance
        if tonemap_op is not None:
            exp["tonemap_op"] = tonemap_op
        if exp:
            self.set_scene_params({"exposure": exp})

    def set_spp(
        self,
        spp: int,
        *,
        max_bounces: int | None = None,
        denoise: bool | None = None,
    ) -> None:
        """Convenience wrapper for live PathTracing spp / bounces / denoiser updates via cmd=2."""
        pt: dict[str, Any] = {"spp": int(spp)}
        if max_bounces is not None:
            pt["max_bounces"] = int(max_bounces)
        if denoise is not None:
            pt["denoise"] = bool(denoise)
        self.set_scene_params({"pathtracing": pt})

    def get_status(self) -> dict[str, Any]:
        """Query live renderer, spp, tonemap, and exposure state from the worker (cmd=3)."""
        if self._conn is None:
            raise RuntimeError("HandsonPTClient is closed")
        self._conn.sendall(struct.pack("<II", 3, 0))
        nbytes = struct.unpack("<I", _recv_exact(self._conn, 4))[0]
        return json.loads(_recv_exact(self._conn, nbytes).decode("utf-8"))

    def render_poses(
        self,
        body_poses_wxyz: np.ndarray,
        cam_poses_wxyz: np.ndarray,
        *,
        with_depth: bool = False,
        rt_subframes: int | None = None,
        return_raw: bool = False,
    ) -> dict[str, dict[str, np.ndarray]]:
        """Render 3 calibrated cameras from explicit (N_b, 7) body and (3, 7) camera poses."""
        if self._conn is None:
            raise RuntimeError("HandsonPTClient is closed")
        if with_depth and not self.enable_depth:
            raise RuntimeError(
                "Depth was not enabled on HandsonPTClient (pass enable_depth=True)"
            )
        b_arr = np.asarray(body_poses_wxyz, dtype=np.float32)
        c_arr = np.asarray(cam_poses_wxyz, dtype=np.float32)
        if b_arr.shape != (len(self.body_ids), 7):
            raise ValueError(
                f"Expected body_poses shape {(len(self.body_ids), 7)}, got {b_arr.shape}"
            )
        if c_arr.shape != (3, 7):
            raise ValueError(f"Expected cam_poses shape (3, 7), got {c_arr.shape}")

        poses = np.vstack([b_arr, c_arr])
        sf = self.rt_subframes if rt_subframes is None else int(rt_subframes)
        if not 1 <= sf <= 255:
            raise ValueError("rt_subframes must be between 1 and 255")
        if not np.isfinite(poses).all():
            raise ValueError("Body and camera poses must be finite")
        flags = (1 if with_depth else 0) | (sf << 8)
        self._conn.sendall(struct.pack("<II", 1, flags) + poses.tobytes())

        total_bytes = struct.unpack("<Q", _recv_exact(self._conn, 8))[0]
        expected = (
            len(CAMERA_ORDER) * self.height * self.width * (7 if with_depth else 3)
        )
        if total_bytes != expected:
            self.close()
            raise ValueError(f"Expected {expected} image bytes, got {total_bytes}")
        raw_buf = _recv_exact(self._conn, total_bytes)

        import cv2

        rgb_sz = self.height * self.width * 3
        dep_sz = self.height * self.width * 4
        offset = 0
        out: dict[str, dict[str, np.ndarray]] = {}
        for cname in CAMERA_ORDER:
            raw_rgb = np.frombuffer(
                raw_buf, dtype=np.uint8, count=rgb_sz, offset=offset
            ).reshape(self.height, self.width, 3)
            offset += rgb_sz
            mp = self.maps_rgb[cname]
            rgb = cv2.remap(raw_rgb, mp[:, :, 0], mp[:, :, 1], self.interp[cname])
            entry: dict[str, np.ndarray] = {"rgb": rgb}
            if return_raw:
                entry["raw_rgb"] = raw_rgb.copy()
            if with_depth:
                raw_dep = np.frombuffer(
                    raw_buf,
                    dtype=np.float32,
                    count=self.height * self.width,
                    offset=offset,
                ).reshape(self.height, self.width)
                offset += dep_sz
                entry["depth_m"] = cv2.remap(
                    raw_dep, mp[:, :, 0], mp[:, :, 1], cv2.INTER_NEAREST
                )
            out[cname] = entry
        return out

    def render(
        self, model, data, *, with_depth: bool = False
    ) -> dict[str, dict[str, np.ndarray]]:
        """Render 3 calibrated cameras directly from live MuJoCo (model, data) state."""
        n_b = len(self.body_ids)
        b_poses = np.empty((n_b, 7), dtype=np.float32)
        for i, bid in enumerate(self.body_ids):
            b_poses[i, :3] = data.xpos[bid]
            b_poses[i, 3:] = data.xquat[bid]  # wxyz
        c_poses = np.empty((3, 7), dtype=np.float32)
        for ci, cname in enumerate(CAMERA_ORDER):
            cid = model.camera(cname).id
            c_poses[ci, :3] = data.cam_xpos[cid]
            cq = R.from_matrix(data.cam_xmat[cid].reshape(3, 3)).as_quat()
            c_poses[ci, 3:] = (cq[3], cq[0], cq[1], cq[2])
        return self.render_poses(b_poses, c_poses, with_depth=with_depth)

    def close(self) -> None:
        atexit.unregister(self.close)
        connected = self._conn is not None
        if self._conn is not None:
            with self._conn, suppress(OSError):
                self._conn.sendall(struct.pack("<II", 0, 0))
            self._conn = None
        if self._proc is not None:
            if not connected and self._proc.poll() is None:
                self._proc.terminate()
            try:
                self._proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=5)
            self._proc = None
        if self._reader is not None and self._reader.ident is not None:
            self._reader.join(timeout=2)
            self._reader = None
        if self._log_fh is not None:
            self._log_fh.close()
            self._log_fh = None


class HandsonPTCameraRig:
    """Three-camera rig backed by `HandsonPTClient` + optional C391 ISP."""

    CAMERA_ORDER = CAMERA_ORDER

    def __init__(
        self,
        model,
        xml_path: str | Path,
        camera_cfg_path: str | Path,
        scene_spec_path: str | Path | None = None,
        *,
        usd_dir: str | Path,
        isaac_python: str | Path | None = None,
        renderer: str = "PathTracing",
        width: int = 1280,
        height: int = 720,
        spp: int | None = None,
        rt_subframes: int = 1,
        enable_depth: bool = False,
        enable_isp: bool = False,
        isp_profile: dict[str, Any] | str | Path | None = None,
        rebuild_usd: bool = True,
    ):
        self.model = model
        self.cam_ids = [model.camera(c).id for c in CAMERA_ORDER]
        self.preset_name = (
            Path(scene_spec_path).stem
            if scene_spec_path is not None
            else "handson_photoreal_final"
        )
        self.enable_isp = bool(enable_isp)
        self.isp_profile = isp_profile
        self._frame_idx = 0
        self.client = HandsonPTClient(
            usd_dir=usd_dir,
            camera_cfg_path=camera_cfg_path,
            xml_path=xml_path,
            scene_spec_path=scene_spec_path,
            rebuild_usd=rebuild_usd,
            isaac_python=isaac_python,
            renderer=renderer,
            width=width,
            height=height,
            spp=spp,
            rt_subframes=rt_subframes,
            enable_depth=enable_depth,
        )
        self.intrinsics = self.client.intrinsics
        self.distortion = self.client.distortion

    def camera_world_poses(self, data) -> dict[str, np.ndarray]:
        poses: dict[str, np.ndarray] = {}
        for cname, cid in zip(self.CAMERA_ORDER, self.cam_ids):
            T = np.eye(4, dtype=np.float64)
            T[:3, :3] = data.cam_xmat[cid].reshape(3, 3)
            T[:3, 3] = data.cam_xpos[cid]
            poses[cname] = T
        return poses

    def render(
        self, data, *, with_depth: bool = False
    ) -> dict[str, dict[str, np.ndarray]]:
        out = self.client.render(self.model, data, with_depth=with_depth)
        if self.enable_isp:
            from litchisim.sensor.camera.isp import apply_real_c391_isp_3cam

            rgb_in = {c: out[c]["rgb"] for c in CAMERA_ORDER}
            rgb_isp = apply_real_c391_isp_3cam(
                rgb_in, profile=self.isp_profile, seed=self._frame_idx
            )
            for c in CAMERA_ORDER:
                out[c]["rgb"] = rgb_isp[c]
            self._frame_idx += 1
        return out

    def set_scene_params(self, params: dict[str, Any]) -> None:
        self.client.set_scene_params(params)

    def close(self) -> None:
        self.client.close()
