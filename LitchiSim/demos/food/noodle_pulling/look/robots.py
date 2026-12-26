"""Both arms and their grip plates, replayed from the record.

Franka's FR3 covers stand in for the Panda links. The jaws open by the real width of the dough between the
plates: the solver pins the gripped nodes, so the recorded opening spans those nodes only and snaps open at
each hand-over.
"""

from pathlib import Path

import numpy as np
from pxr import UsdGeom
from scipy.interpolate import PchipInterpolator, interp1d
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
import trimesh

from litchisim.engine.robot.panda import EE_LINK
from litchisim.render.ovrtx.film import matrix
from litchisim.render.ovrtx.solids import creased, lathe, rounded_box, tube

from .dough import DoughSurface
from .shop import TOP, turn

COVERS = Path(__file__).resolve().parents[4]/'data/runtime/robots/dual_fr3_linker_l20/meshes/fr3v2/visual'
# Maker's marks are painted over: link -> (finish of the lettering, finish of the surface it sits on).
LETTERING = {0: ('shell', 'joint'), 5: ('joint', 'shell'), 6: ('shell', 'joint'), 7: ('shell', 'joint')}

PAD_DROP = -.004            # the plates sit this far along the hand's z axis
WIDEST = .041               # half opening near the fingers' limit
SQUEEZE = .0004             # the silicone gives a little
CLEAR_S = .16               # after a hand-over the receiving jaw opens once the other hand has slid away


def half_width(y, r, reach):
    """Largest |y| of the dough bundles that come within ``reach`` of the grip centre."""
    order = np.argsort(y-r)
    low, high = (y-r)[order], np.maximum.accumulate((y+r)[order])
    gaps = np.flatnonzero(low[1:] > high[:-1]+.001)             # strands closer than 1 mm form one bundle
    low, high = low[np.r_[0, gaps+1]], high[np.r_[gaps, -1]]
    near = (low < reach) & (high > -reach)
    return np.maximum(-low, high)[near].max(initial=0)


def jaw_openings(record, rigs, joints, motion):
    """Half openings (steps, 2) that clear the dough between the plates and move at a gripper's speed."""
    time, dt = record['time_s'], np.diff(record['time_s']).mean()
    surface = DoughSurface(record['segment_volume_m3'])
    handover = time[1:][np.diff(record['jaw_half_gap_m'][:, 0]) > .010]
    since = time[:, None]-handover
    wide = ((since > CLEAR_S) & (since < motion['catch_s']+motion['pull_s'])).any(axis=1)
    need = np.empty((len(time), 2))
    for k, q in enumerate(record['centreline_m']):
        p, r = surface.curve(q)
        for side, rig in enumerate(rigs):
            hand = rig.urdf.fk(joints[k, side, :7], .01, rig.base)[EE_LINK]
            width, _, height = rig.pad.extents
            x, y, z = ((p-hand[:3, 3]) @ hand[:3, :3]-(0, 0, PAD_DROP)).T
            held = (abs(x) < width/2+r) & (abs(z) < height/2+r) & (abs(y) < .080)
            need[k, side] = half_width(y[held], r[held], .060 if wide[k] else .012)
    need = maximum_filter1d(np.clip(need-SQUEEZE, .0025, WIDEST), round(.10/dt) | 1, axis=0)
    return gaussian_filter1d(need, .030/dt, axis=0, mode='nearest')


def covers(link):
    """Yield (finish, solid) for one Franka link, sorted by the colours of the CAD model."""
    triangles = {'joint': [], 'trim': [], 'shell': []}
    lettering, ground = LETTERING.get(link, (None, None))
    for part in trimesh.load(COVERS/f'link{link}.dae', force='scene', process=False).dump():
        rgb = np.asarray(part.visual.material.main_color[:3], float)/255
        if np.ptp(rgb) > .3:
            continue                                            # tiny coloured service marks
        finish = 'joint' if rgb.mean() < .2 else 'trim' if rgb.mean() < .8 else 'shell'
        pieces = [part]
        if finish == lettering:
            part.merge_vertices(merge_norm=True, merge_tex=True)
            pieces = part.split(only_watertight=False)
        for piece in pieces:
            letter = finish == lettering and piece.extents.max() < .05
            triangles[ground if letter else finish].append(piece.triangles)
    for finish, parts in triangles.items():
        if parts:
            v = np.concatenate(parts).reshape(-1, 3)
            yield finish, creased(v, np.arange(len(v)).reshape(-1, 3), 38.)


def grip_plate(width, height, thick, corner=.009, edge=.0007):
    """A flat plate in the xz plane with rounded corners and broken edges; one texture tile covers it."""
    angle = np.concatenate([np.linspace(q, q+np.pi/2, 9) for q in np.arange(4)*np.pi/2])
    centre = np.repeat([[1, 1], [-1, 1], [-1, -1], [1, -1]], 9, axis=0)*(width/2-corner, height/2-corner)
    rings = [np.insert(centre+(corner-inset)*np.c_[np.cos(angle), np.sin(angle)], 1, y, axis=1)
             for inset, y in ((edge, -thick/2), (0, edge-thick/2), (0, thick/2-edge), (edge, thick/2))]
    hull = trimesh.convex.convex_hull(np.vstack(rings))
    part = creased(hull.vertices, hull.faces, 25.)
    return part._replace(uv=part.uv/(width, height))


def moving(shop, name, poses):
    """Define a frame that follows 4x4 ``poses``, one per stage frame, and return its path."""
    path = f'/World/Robots/{name}'
    transform = UsdGeom.Xform.Define(shop.stage, path).AddTransformOp()
    for frame, pose in enumerate(poses):
        transform.Set(matrix(pose), frame)
    return path


def add_arm(shop, rig, joints, gaps):
    """The covers, hand, fingers and grip plates of one arm."""
    rows = [rig.urdf.fk(q[:7], finger, rig.base) for q, finger in zip(joints, np.clip(gaps+.006, .001, .040))]
    poses = {link: np.array([row[link] for row in rows]) for link in rows[0]}
    for link in range(8):
        path = moving(shop, f'{rig.name}_link{link}', poses[f'panda_link{link}'])
        for finish, part in covers(link):
            shop.add(finish, part, parent=path)
    for _, link, v, f, colors in rig.meshes:
        if link.startswith('panda_link'):
            continue
        path = moving(shop, f'{rig.name}_{link}', poses[link])
        tone = colors[f].mean((1, 2))
        for finish, keep in (('joint', tone < .3), ('trim', (tone >= .3) & (tone < .75)), ('shell', tone >= .75)):
            if keep.any():
                shop.add(finish, creased(v, f[keep], 38.), parent=path)

    # The plates keep their simulated envelope: a steel backing with a silicone face.
    width, thick, height = rig.pad.extents
    screw = lathe([(.0036, 0), (.0034, .0012), (.0018, .0012), (.0016, .0002), (0, .0002)], 24, 30)
    for name, sign in (('lower', -1), ('upper', 1)):
        offset = np.tile(np.eye(4), (len(gaps), 1, 1))
        offset[:, 1, 3], offset[:, 2, 3] = sign*(gaps+thick/2), PAD_DROP
        path = moving(shop, f'{rig.name}_{name}', poses[EE_LINK] @ offset)
        shop.add('plate', grip_plate(width, height, .6*thick).moved((0, sign*.2*thick, 0)), parent=path)
        shop.add('silicone', grip_plate(width, height, .4*thick).moved((0, -sign*.3*thick, 0)), parent=path)
        shop.add('steel', *(screw.moved((x*(width/2-.010), sign*.0038, z*(height/2-.010)), turn(x=-sign*90))
                            for x in (-1, 1) for z in (-1, 1)), parent=path)


def add_mount(shop, rig):
    """The bolted base plate of one arm and the cable that leaves over the back of the bench."""
    x, y, z = rig.base[:3, 3]
    yaw = rig.base[:3, :3]
    floor = TOP+.012
    shop.add('steel', rounded_box((.30, .235, .012), (-.035, 0, 0)).moved((x, y, TOP+.006), yaw))
    shop.add('trim', rounded_box((.245, .205, z-floor), (-.035, 0, 0)).moved((x, y, (z+floor)/2), yaw))
    bolt = lathe([(.0085, 0), (.0085, .0075), (.0075, .0085), (.0045, .0085), (.0045, .003), (0, .003)], 24, 30)
    shop.add('joint', *(bolt.moved((x, y, floor)+yaw @ (dx, dy, 0)) for dx in (-.170, .100) for dy in (-.100, .100)))
    back = -yaw[:, 0]
    start = np.array([x, y, z+.055])+back*.150
    path = np.array([start, start+back*.05, start+back*.085-(0, 0, .045), start+back*.10-(0, 0, .083),
                     (x+back[0]*.30, .56, TOP+.0075), (x+back[0]*.31, .66, TOP-.02), (x+back[0]*.31, .675, TOP-.5)])
    along = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    shop.add('rubber', tube(PchipInterpolator(along, path)(np.linspace(0, along[-1], 80)), .0065, 14))


def add(shop, record, times, rigs, motion):
    """Both arms at every shutter time."""
    clock, end = record['time_s'], record['arm_time_s'][-1]
    angles = PchipInterpolator(record['arm_time_s'], record['arm_joints_rad'])
    gaps = interp1d(clock, jaw_openings(record, rigs, angles(np.minimum(clock, end)), motion), axis=0)(times)
    joints = angles(np.minimum(times, end))
    for side, rig in enumerate(rigs):
        add_mount(shop, rig)
        add_arm(shop, rig, joints[:, side], gaps[:, side])
