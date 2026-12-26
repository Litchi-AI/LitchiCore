"""Exact roles in peel_banana.blend; body and detached peel retain their UVs."""
from litchisim.blender import DofBinding, IKBinding, MeshBinding, PoseBinding, SceneBinding


def panda_dofs(armature):
    # Authored bone-local Y ranges, not calibrated Panda model joint angles.
    limits = [(-2.8972466, 2.8972466), (-1.7627826, 1.7627826),
              (-2.8972466, 2.8972466), (-1.5009831, 1.6406095),
              (-2.8972466, 2.8972466), (-2.1816616, 1.5882496), (-2.8972466, 2.8972466)]
    return {f"joint_{i}": DofBinding(armature, bone=f"Axis-{i}", axis=1, limits=limit)
            for i, limit in enumerate(limits, 1)}


def sharpa_dofs(armature, *, take_over_hand_controls):
    """Both hands contain left_-prefixed bones; the caller supplies the side."""
    channels = [
        ("thumb_CMC_FE", "thumb_CMC_VL", (-.1745, 1.9199)),
        ("thumb_CMC_AA", "thumb_MC", (-.3491, .3491)),
        ("thumb_MCP_FE", "thumb_MCP_VL", (-.5236, 1.3963)),
        ("thumb_MCP_AA", "thumb_PP", (-.3491, .3491)),
        ("thumb_IP", "thumb_DP", (0., 1.7453)),
        ("pinky_CMC", "pinky_MC", (0., .2618)),
    ]
    for finger in ("index", "middle", "ring", "pinky"):
        channels.extend((f"{finger}_{joint}", f"{finger}_{bone}", limits)
            for joint, bone, limits in (("MCP_FE", "MCP_VL", (-.17453293, 1.5708)),
                                        ("MCP_AA", "PP", (-.3491, .3491)),
                                        ("PIP", "MP", (0., 1.7453)), ("DIP", "DP", (0., 1.3963))))
    return {name: DofBinding(armature, bone="left_" + bone, axis=2, limits=limits,
                mute_drivers=take_over_hand_controls,
                mute_constraints=("Copy Rotation",) if take_over_hand_controls
                and name.endswith(("_PIP", "_DIP")) else ())
            for name, bone, limits in channels}


def build_binding(*, meters_per_unit=None, take_over_hand_controls=False,
                  vertex_sets=None, colliders=None) -> SceneBinding:
    """The composite body/skin is not split into fabricated physical objects."""
    dofs, poses, ik = {}, {}, {}
    for side, rig, hand, target in (
        ("right", "Panda.001", "SHARPA_WAVE_RIG", "右臂"),
        ("left", "Panda.002", "SHARPA_WAVE_RIG.001", "右臂.001"),
    ):
        dofs[side + "_arm"] = panda_dofs(rig)
        dofs[side + "_hand"] = sharpa_dofs(hand, take_over_hand_controls=take_over_hand_controls)
        poses[side + "_base"] = PoseBinding(rig)
        poses[side + "_wrist"] = PoseBinding(hand, "left_hand_C_MC")
        for part, bone in (("thumb_tip", "left_thumb_DP"),
                           ("index_tip", "left_index_DP"),
                           ("palm", "left_hand_C_MC")):
            poses[f"{side}_{part}"] = PoseBinding(hand, bone)
        for bone in sorted({binding.bone for binding in dofs[side + "_hand"].values()}):
            poses[f"{side}_link_{bone}"] = PoseBinding(hand, bone)
        ik[side + "_arm"] = IKBinding(PoseBinding(target), PoseBinding(rig, "Axis-7", tail=True),
            "IK", base=PoseBinding(rig), followers=(PoseBinding(hand),),
            position_tolerance=.0001 * (meters_per_unit or 1.))
    dofs["peel_shape"] = {name: DofBinding(obj, channel="shape_key", key="Key 1", limits=(0., 1.))
                           for name, obj in (("body", "xiangjiaopi"), ("peel_piece", "xiangjiaopi.001"))}
    selections = vertex_sets or {}
    return SceneBinding(dofs=dofs, poses=poses, ik=ik, meters_per_unit=meters_per_unit,
        meshes={"body": MeshBinding("xiangjiaopi", vertex_sets=selections.get("body", {})),
                "peel_piece": MeshBinding("xiangjiaopi.001", vertex_sets=selections.get("peel_piece", {}))},
        colliders=dict(colliders or {}))
