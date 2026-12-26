"""RoboTwin clean tabletop geometry through the physical facade; see NOTICE.md."""

from litchisim.engine.physical import ColliderSpec, RigidSpec, VisualSpec


def box(half_size, position=(0., 0., 0.), label="collision"):
    return ColliderSpec("box", size=tuple(2 * float(v) for v in half_size),
                        position=tuple(position), friction=.5, label=label)


def table():
    colliders = [box((.6, .35, .025), (0., 0., -.025), "top")]
    for x in (-.55, .55):
        for y in (-.30, .30):
            colliders.append(box((.025, .025, .368), (x, y, -.372), f"leg_{len(colliders)}"))
    return RigidSpec("table", kinematic=True, position=(0., 0., .74), colliders=tuple(colliders))


def wall():
    return RigidSpec("wall", kinematic=True, position=(0., 1., 1.5), colliders=(box((3., .6, 1.5)),),
                     visual=VisualSpec(color=(1., .9, .9)))


def objects(task, names, sample):
    for index, name in enumerate(names):
        pose = sample["poses"][index]
        yield RigidSpec(name, kinematic=task == "HandoverBlock" and index == 1,
                        position=tuple(float(v) for v in pose[:3]),
                        rotation_xyzw=tuple(float(v) for v in (*pose[4:], pose[3])),
                        colliders=(box(sample["half_sizes"][index]),),
                        visual=VisualSpec(color=tuple(float(v) for v in sample["colors"][index])))
