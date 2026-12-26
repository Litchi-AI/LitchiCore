"""Reproduce the reviewed banana reference with portable, checksummed inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
WORKERS = Path(__file__).parent/'reference'


def validate_inputs(root: Path) -> dict:
    root = root.resolve()
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    if manifest.get('schema') != 'litchisim.banana-reference/v1' or not manifest.get('files'):
        raise ValueError('unsupported or empty banana input manifest')
    seen = set()
    for entry in manifest['files']:
        relative = Path(entry['path'])
        target = (root/relative).resolve()
        if relative.is_absolute() or not target.is_relative_to(root) or target in seen:
            raise ValueError('input paths must be unique and relative to the bundle')
        seen.add(target)
        if not target.is_file():
            raise FileNotFoundError(target)
        with target.open('rb') as stream:
            checksum = hashlib.file_digest(stream,'sha256').hexdigest()
        if target.stat().st_size != entry['bytes'] or checksum != entry['sha256']:
            raise ValueError(f'input identity mismatch: {relative}')
    return manifest


def simulation_arguments(*, end_frame: int = 402) -> list[str]:
    return ['--tag','trial_04','--end-frame',str(end_frame),
            '--bending','0.3','--bending-damping','0.0006','--bend','90',
            '--weight','1','--relative-damping-s','225','--pregrasp-support','20000',
            '--support-release-s','0.05','--edge-limit','1.12',
            '--triangle-projection-iterations','120','--membrane-scale','2',
            '--iterations','24','--self-rest-mm','3']


def _seed_output(inputs: Path, output: Path) -> None:
    output.mkdir(parents=True,exist_ok=True)
    for name in ['hand_repair_v17.json','reviewed_roles.json','pinch_preflight.json',
                 'rest_approach_half_v17.json','capture_continuation_half_v17.json','seam_pairs.npz']:
        source, target = inputs/name, output/name
        if target.exists():
            if target.read_bytes() != source.read_bytes():
                raise ValueError(f'existing run has different input: {target}')
        else:
            shutil.copyfile(source,target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['verify','simulate','finish','render','all'])
    parser.add_argument('--inputs',type=Path,default=REPO/'data/runtime/local/banana/reference_v1')
    parser.add_argument('--output-dir',type=Path)
    parser.add_argument('--blender',type=Path)
    parser.add_argument('--ffmpeg',type=Path)
    parser.add_argument('--end-frame',type=int,default=402,help='simulate-only bounded prefix; full reference ends at 402')
    args = parser.parse_args()
    inputs = args.inputs.resolve()
    validate_inputs(inputs)
    raw = REPO/'data/runtime/banana/source/peel_banana.blend'
    from .metric_scene import RAW_SHA256
    if not raw.is_file() or hashlib.sha256(raw.read_bytes()).hexdigest() != RAW_SHA256:
        raise ValueError('fetch the banana source scene with: litchisim demo assets banana --source --fetch')
    if args.action == 'verify':
        print('Banana reference inputs verified.')
        return
    if args.output_dir is None:
        parser.error('--output-dir is required for execution')
    if not -19 <= args.end_frame <= 402 or args.action != 'simulate' and args.end_frame != 402:
        parser.error('a bounded prefix is supported only by simulate; full interval is -20..402')
    from litchisim.blender.api import _find_blender
    blender = _find_blender(args.blender)
    ffmpeg = args.ffmpeg
    if ffmpeg is None:
        from litchisim.render.video import _ffmpeg_executable
        ffmpeg = Path(_ffmpeg_executable(None))
    if not Path(ffmpeg).is_file():
        raise FileNotFoundError(ffmpeg)
    output = args.output_dir.resolve()
    if output == inputs or output.is_relative_to(inputs):
        raise ValueError('output directory must be outside the input bundle')
    if args.action in ('simulate','all') and output.exists():
        raise FileExistsError(f'choose a new simulation output directory: {output}')
    if args.action in ('finish','render') and not output.is_dir():
        raise FileNotFoundError(output)
    _seed_output(inputs,output)
    env = os.environ.copy()
    env.update(LITCHISIM_BANANA_INPUTS=str(inputs),LITCHISIM_BANANA_OUTPUT=str(output),
               LITCHISIM_BLENDER=str(blender),LITCHISIM_FFMPEG=str(Path(ffmpeg).resolve()),
               PYTHONPATH=os.pathsep.join([str(REPO/'src'),str(REPO),env.get('PYTHONPATH','')]),
               WARP_CACHE_PATH=str(output/'warp-cache'),TEMP=str(output/'temp'),TMP=str(output/'temp'))
    (output/'temp').mkdir(exist_ok=True)

    def worker(name: str, arguments: list[str], *, in_blender: bool = False) -> None:
        if in_blender:
            command = [str(blender),'--background','--factory-startup','--disable-autoexec',
                       '--python-exit-code','1','--python',str(WORKERS/name),'--',*arguments]
        else:
            command = [sys.executable,str(WORKERS/name),*arguments]
        subprocess.run(command,cwd=REPO,env=env,check=True)

    if args.action in ('simulate','all'):
        worker('solve.py',simulation_arguments(end_frame=args.end_frame))
    if args.action in ('finish','all'):
        worker('finish.py',['--trial','trial_04','--candidate','candidate_04','--preview-only'])
    if args.action in ('render','all'):
        worker('render_eevee.py',['--mode','prepare','--variant','render_01','--exposure','-3'],in_blender=True)
        worker('render_eevee.py',['--mode','animate','--variant','render_01'],in_blender=True)


if __name__ == '__main__':
    main()
