"""Load the reviewed current solver bytes before banana modules are imported."""
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import sys


def install_current_solver():
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'solver_snapshot_manifest.json').read_text())
    source = root / manifest['snapshot_name']
    if hashlib.sha256(source.read_bytes().replace(b'\r\n',b'\n')).hexdigest() != manifest['sha256']:
        raise ValueError('frozen current solver identity changed')
    name = 'litchisim.engine.backend.newton_deformable_surface'
    if name in sys.modules:
        raise RuntimeError('solver already imported before snapshot installation')
    parent = importlib.import_module('litchisim.engine.backend')
    spec = importlib.util.spec_from_file_location(name, source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    setattr(parent, 'newton_deformable_surface', module)
    return {**manifest, 'loaded_path': str(source)}
