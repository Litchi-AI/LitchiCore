"""Capture the solved shaving and fall, then replay it in OVRTX."""

import argparse
import json
from pathlib import Path

import numpy as np
import yaml

from litchisim.render.ovrtx.native_capture import NativeCapture

from .run import DEFAULT_CONFIG
from .scene import build


def capture(cfg, output, resolution):
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))
    setup = build(cfg, resolution=resolution)
    world = setup.runtime_backend
    fps = 1/(setup.dt*setup.every)
    frontend = NativeCapture(output / 'bundle', fps)
    frontend.meta['physics'] = 'Newton VBD with persistent blade-driven topology'
    points, velocity, edges, masks, observations = [], [], [], [], []

    def record():
        setup.snapshot(frontend, world.time)
        frontend.frame(world.time)
        points.append(world.corner_positions())
        velocity.append(world.state.particle_qd.numpy()[world.topology.corners])
        edges.append(world.edge.copy())
        masks.append(world.grid.broken.copy())
        observations.append(world.measure())

    try:
        setup.register(frontend)
        record()
        for step in range(round(setup.duration/setup.dt)):
            setup.step(step*setup.dt, {})
            if (step+1) % setup.every == 0:
                record()
            if (step+1) % round(1/setup.dt) == 0:
                print(json.dumps(world.measure()), flush=True)
        final = setup.verify()
    finally:
        frontend.close()
        setup.close()
        np.savez_compressed(output / 'states.npz', material_corners_m=points, velocities_m_s=velocity,
            blade_edges_m=edges, times_s=[row['time_s'] for row in observations],
            rest_corners_m=world.grid.rest_corners, broken=masks, break_time_s=world.break_time,
            cell_adjacency=world.grid.adjacency, tetrahedron_corners=world.grid.tet_corners)
        (output / 'observations.json').write_text(json.dumps(observations, indent=2))
        (output / 'cut_events.json').write_text(json.dumps(world.events, indent=2))
    stage = frontend.export_animation(fps)
    if world.bowl.water_height is not None:
        from pxr import Usd, UsdShade

        from demos.food.newton_mpm_pour.stage import _refractive_material

        usd = Usd.Stage.Open(str(stage))
        water = _refractive_material(usd, 'BasinWater', dict(mdl_source_asset='OmniGlass.mdl',
            mdl_subidentifier='OmniGlass', water=dict(glass_color=[1., 1., 1.],
                reflection_color=[1., 1., 1.], glass_ior=1.333, frosting_roughness=.012,
                thin_walled=False, depth=0., enable_opacity=False, cutout_opacity=1.)), 'water')
        manifest = json.loads((output/'bundle/manifest.json').read_text())
        source = next(item['prim_name'] for item in manifest['objects'] if item['name'] == 'water')
        geometry = usd.GetPrimAtPath(f'/World/envs/env_0/{source}/Geometry')
        UsdShade.MaterialBindingAPI.Apply(geometry).Bind(water)
        usd.GetRootLayer().Save()
    report = dict(final=final, frames=len(points), fps=fps, resolution=resolution, stage=str(stage))
    (output / 'capture.json').write_text(json.dumps(report, indent=2, allow_nan=False))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0', help='OVRTX render device')
    parser.add_argument('--python', type=Path)
    parser.add_argument('--width', type=int, default=960)
    parser.add_argument('--height', type=int, default=720)
    parser.add_argument('--source-camera', action='store_true', help='keep the recorded calibration and view')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--capture-only', action='store_true')
    mode.add_argument('--render-only', action='store_true')
    args = parser.parse_args(argv)
    if min(args.width, args.height) <= 0 or args.width % 2 or args.height % 2:
        parser.error('resolution must be positive and even')
    output = args.out.expanduser().resolve()
    cfg = yaml.safe_load((output / 'config.yaml' if args.render_only else args.config).read_text())
    report = (json.loads((output / 'capture.json').read_text()) if args.render_only
        else capture(cfg, output, (args.width, args.height)))
    print(json.dumps(report['final'], indent=2), flush=True)
    if args.capture_only:
        return

    from os.path import relpath

    from pxr import Sdf

    from litchisim.render.ovrtx.stage import render_usd

    from .kitchen import environment

    folder = output / 'render'
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError(f'refusing to overwrite OVRTX output: {folder}')
    layer = environment(Path(report['stage']), cfg, output / 'kitchen',
                        report['resolution'], source_camera=args.source_camera)
    video = render_usd(Path(report['stage']), folder, start=0, end=report['frames']-1,
        fps=report['fps'], resolution=tuple(report['resolution']), samples=cfg['render']['ovrtx']['samples'],
        denoise=True, path_tracing_caches=False, camera_name='camera_source', device=args.device,
        python=args.python, write_png=True, environment=layer, studio_lights=False, texture_streaming=False)
    # render_usd writes absolute sublayer paths. Keep this replay movable with its bundle.
    replay = Sdf.Layer.FindOrOpen(str(folder / 'render.usda'))
    replay.subLayerPaths = [Path(relpath(p, folder)).as_posix() for p in replay.subLayerPaths]
    replay.Save()
    destination = video.with_name('noodle-shaving.mp4')
    video.rename(destination)
    path = folder / 'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['video'] = destination.name
    manifest['lighting'] = 'Noodle kitchen: window, work light and rear strip'
    path.write_text(json.dumps(manifest, indent=2) + '\n')
    print(destination, flush=True)


if __name__ == '__main__':
    main()
