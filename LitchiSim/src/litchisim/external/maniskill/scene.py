"""Task primitive construction adapted from pinned ManiSkill; see NOTICE.md."""

import math

from litchisim.engine.physical import ColliderSpec, RigidSpec, VisualSpec

TABLE_HEIGHT = .9196429
TABLE_POSITION = (-.12, 0., -TABLE_HEIGHT)
TABLE_ROTATION = (0., 0., math.sqrt(.5), math.sqrt(.5))


def box(half_size, position=(0., 0., 0.), label="collision"):
    return ColliderSpec("box", size=tuple(2 * float(x) for x in half_size),
                        position=tuple(float(x) for x in position), friction=.3, label=label)


def table():
    return RigidSpec("table-workspace", kinematic=True,
                     position=TABLE_POSITION, rotation_xyzw=TABLE_ROTATION,
                     colliders=(box((2.418 / 2, 1.209 / 2, TABLE_HEIGHT / 2), (0, 0, TABLE_HEIGHT / 2)),))


def task_objects(task, geometry, index):
    if task == "StackCube":
        return (RigidSpec("cubeA", colliders=(box((.02,) * 3),), visual=VisualSpec(color=(1., 0., 0.))),
                RigidSpec("cubeB", colliders=(box((.02,) * 3),), visual=VisualSpec(color=(0., 1., 0.))))
    if task == "PegInsertionSide":
        length, radius, _ = geometry["half_size"][index]
        cy, cz = geometry["centers"][index]
        inner = radius + .003
        thickness = (length - inner) / 2
        dy = thickness + inner
        sizes = ((length, thickness - cy / 2, length), (length, thickness + cy / 2, length),
                 (length, length, thickness - cz / 2), (length, length, thickness + cz / 2))
        positions = ((0, dy + cy / 2, 0), (0, -dy + cy / 2, 0),
                     (0, 0, dy + cz / 2), (0, 0, -dy + cz / 2))
        return (RigidSpec("peg", colliders=(box((length, radius, radius)),)),
                RigidSpec("box_with_hole", kinematic=True,
                          colliders=tuple(box(s, p, f"wall_{i}") for i, (s, p) in enumerate(zip(sizes, positions)))))
    charger = (box((.008, .00075, .0032), (.008, .007, 0), "pin_left"),
               box((.008, .00075, .0032), (.008, -.007, 0), "pin_right"),
               box((.02, .015, .012), (-.02, 0, 0), "base"))
    py, pz, gap = .00075 + .0005, .0032 + .0005, .007
    sy, sz = (.05 - py - gap) / 2, (.05 - pz) / 2
    sizes = ((.01, .05, sz), (.01, .05, sz), (.01, sy, .05), (.01, sy, .05), (.01, gap - py, pz))
    positions = ((-.01, 0, pz + sz), (-.01, 0, -pz - sz),
                 (-.01, py + gap + sy, 0), (-.01, -py - gap - sy, 0), (-.01, 0, 0))
    return (RigidSpec("charger", colliders=charger),
            RigidSpec("receptacle", kinematic=True,
                      colliders=tuple(box(s, p, f"wall_{i}") for i, (s, p) in enumerate(zip(sizes, positions)))))
