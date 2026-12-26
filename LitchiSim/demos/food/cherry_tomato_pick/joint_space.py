"""Named, absolute-radian contract for dual FR3 + Wuji2 joint policies.

Block order follows wuji-technology/wuji-openpi: L arm, L hand, R arm,
R hand. Joint names/zeros here belong to this simulator's MJCF, not ROS.
"""
import numpy as np

HAND_JOINTS = (
    "thumb_cmc_flex", "thumb_cmc_abd", "thumb_mcp", "thumb_ip",
    *(f"{finger}_finger_{axis}" for finger in ("index", "middle", "ring")
      for axis in ("mcp_flex", "mcp_abd", "pip", "dip")),
    *(f"pinky_{axis}" for axis in ("mcp_flex", "mcp_abd", "pip", "dip")),
)
JOINT_NAMES = tuple(name for side in ("left", "right") for name in (
    *(f"{side}_fr3/{side}_fr3v2_joint{i}" for i in range(1, 8)),
    *(f"{side}_wuji2/{joint}" for joint in HAND_JOINTS),
))
JOINT_DIM = 54
JOINT_LAYOUT = "left_arm_q[7],left_hand_q[20],right_arm_q[7],right_hand_q[20]"


def canonical_joints(values, names):
    """Reorder by names; never guess a 54-vector's joint order."""
    names = tuple(names)
    if len(names) != JOINT_DIM or len(set(names)) != JOINT_DIM or set(names) != set(JOINT_NAMES):
        raise ValueError("joint_names must name all 54 FR3/Wuji2 joints exactly once")
    values = np.asarray(values, dtype=np.float32)
    if values.shape[-1:] != (JOINT_DIM,) or not np.isfinite(values).all():
        raise ValueError("joint positions must be finite with trailing dimension 54")
    return values[..., [names.index(name) for name in JOINT_NAMES]]
