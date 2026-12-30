"""Solve the squeeze and keep it for the film and the fingertips' sensors: the record that ``replay.Episode`` and
``sensors`` read.

A record made before the hands' contacts were kept gets them from the solver's contact law at its positions and
by the configuration it was solved with (``config.yaml`` beside it):

    python -m demos.food.lychee.record OLD/record.npz --out NEW/record.npz
"""
import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import yaml

from .scene import build
from .squeeze import Squeeze


def packed(contacts):
    """Every sample's hand contacts in flat arrays: sample k owns entries ``contact_start[k]:contact_start[k + 1]``."""
    body, point, force = (np.concatenate(x) for x in zip(*contacts))
    return dict(contact_start=np.r_[0, np.cumsum([len(c[0]) for c in contacts])], contact_hand=body, contact_x=point,
                contact_f=force)


def capture(cfg, path):
    """Write ``path`` (record.npz, one sample per solver frame) with the report and the configuration beside it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    setup = build(cfg)
    task, mesh = setup.runtime_backend, setup.runtime_backend.mesh
    for _ in range(int(setup.warmup_seconds / setup.dt)):
        setup.warmup_step()
    samples, joints, poses, contacts = [task.surfaces()], [task.joints], [task.hand_poses()], [task.hand_contacts()]
    for step in range(int(setup.duration / setup.dt)):
        setup.step(step * setup.dt, {})
        samples.append(task.surfaces())
        joints.append(task.joints)
        poses.append(task.hand_poses())
        contacts.append(task.hand_contacts())
        if step % 60 == 0:
            print('SIMULATED', round(step * setup.dt, 2), flush=True)
    outer, inner, flesh = (np.stack(x) for x in zip(*samples))
    np.savez(path, times=np.arange(len(samples)) * setup.dt, rind_x=outer, rind_in_x=inner, flesh_x=flesh,
             joints=np.stack(joints).astype(np.float32), joint_names=np.array(task.robot.names),
             rind_rest=mesh.rind[:len(mesh.parent)], rind_parent=mesh.parent, rind_faces=mesh.rind_faces,
             flesh_faces=mesh.flesh_faces, hand_names=np.array([name for name, *_ in task.robot.solids]),
             hand_pose=np.stack(poses), **task.fracture_record(), **packed(contacts))
    path.with_name('verification.json').write_text(json.dumps(setup.verify(), indent=2) + '\n')
    path.with_name('config.yaml').write_text(yaml.safe_dump(cfg, sort_keys=False))


def add_contacts(cfg, record, out):
    """Write ``out``: ``record`` with the hands' poses and contacts (``Rupture.contacts_at``) added."""
    task = Squeeze(cfg)
    rupture, grips, P = task.solver, task.grips, len(task.mesh.parent)

    def particles(k):
        """The fruit's particles at sample k, fruit frame; the flesh's inner nodes, never recorded, far away."""
        q = np.full((rupture.model.particle_count, 3), 1.0e3)
        flesh = record['flesh_x'][k]
        q[:P], q[P:2 * P] = grips.to_fruit(record['rind_x'][k]), grips.to_fruit(record['rind_in_x'][k])
        q[2 * P:2 * P + len(flesh)] = grips.to_fruit(flesh)
        return q

    poses, contacts = [], []
    for k in range(len(record['times'])):
        rupture.frame = task.motion.preroll + k
        body, point, force = rupture.contacts_at(rupture.frame, particles(k), particles(max(k - 1, 0)))
        contacts.append((body.astype(np.int16), grips.to_world(point).astype(np.float32),
                         grips.R.apply(force).astype(np.float32)))
        poses.append(task.hand_poses())
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, **(record | dict(hand_names=np.array([name for name, *_ in task.robot.solids]),
                                   hand_pose=np.stack(poses)) | packed(contacts)))


def main():
    parser = argparse.ArgumentParser(description='Add the hands\' contacts to a lychee record made without them.')
    parser.add_argument('record', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--config', type=Path, help="the record's configuration (default: config.yaml beside it)")
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    config = args.config or args.record.with_name('config.yaml')
    if not config.exists():
        parser.error(f'{config} not found: pass the configuration the record was solved with as --config')
    cfg = yaml.safe_load(config.read_text()) | {'device': args.device}
    add_contacts(cfg, dict(np.load(args.record)), args.out)
    for name in ('verification.json', 'config.yaml'):
        source = config if name == 'config.yaml' else args.record.with_name(name)
        if source.exists() and source.resolve() != args.out.with_name(name).resolve():
            shutil.copy(source, args.out.with_name(name))


if __name__ == '__main__':
    main()
