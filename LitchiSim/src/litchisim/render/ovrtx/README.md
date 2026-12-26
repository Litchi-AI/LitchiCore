# HandsOn camera replay

The regular OVRTX bundle renderer uses the capture and replay workflow in
[the tomato demo](../../../../demos/food/cherry_tomato_pick/README.md#offline-ovrtx-rendering).
The optional HandsOn path mirrors a calibrated MuJoCo scene. It leaves
physics and stepping with the caller.

## Export an MJCF scene

Use a model with noncolliding visual geoms in groups 1 and 2 and three
cameras named `cam0`, `cam1` and `cam2`, each with a 90 degree vertical
field of view. From the `LitchiSim/` directory, pass the input path and a fresh
output directory to the builder.

```python
from litchisim.render.ovrtx import build_handson_usd

manifest = build_handson_usd(
    xml_path, output_dir, scene_spec_path="configs/ovrtx/handson_omnipbr.yaml"
)
```

The builder writes `scene.usda` and `usd_manifest.json`. The bundled
[OmniPBR preset](../../../../configs/ovrtx/handson_omnipbr.yaml) uses
material parameters and the source scene's assets. Supply any additional
texture files referenced by a custom preset. Rebuild the stage when the
model or preset changes.

## Replay poses

Install the `vision` extra in the caller and provide an Isaac Sim 5.1
Python interpreter with SciPy for the separate worker. Set `isaac_python`
or `HANDSON_PT_ISAAC_PYTHON`. Use a 16:9 render resolution. In the camera
calibration YAML, each entry under `cameras` needs a 3 by 3 intrinsic matrix
`K`, OpenCV distortion coefficients `D`, `out_width` and `out_height`.

```python
from litchisim.render.ovrtx import HandsonPTClient

with HandsonPTClient(usd_dir=output_dir, camera_cfg_path=calibration_path) as client:
    frames = client.render(model, data)
    head_rgb = frames["cam0"]["rgb"]
```

Use the same model and call MuJoCo forward kinematics before rendering.
For recorded poses, `render_poses` takes one row per body in manifest order
and one row per camera in numeric order. Each row uses world coordinates
`(x, y, z, qw, qx, qy, qz)`. For depth, use `enable_depth=True` at startup
and `with_depth=True` when rendering. The higher-level `HandsonPTCameraRig`
can also apply the [C391 RGB filter](../../sensor/README.md#c391-camera-profile)
with `enable_isp=True`.
