"""Tea replay parameters, in Blender units (BU) unless stated otherwise."""

FPS = 25
SCALE = 0.1  # metres / BU for the cloth solver
ORIGIN = (0.967449, -4.659469, 14.71064)
CACHE_OBJECTS = {
    "wp1_sim_final.mdd": ("模拟", "WP1 solidified cloth", 0),
    "wp1_handoff_final.mdd": ("形态.001", "WP1 371 handoff", 371),
    "cloth.mdd": ("WPC_cloth", "WPC baked real cloth", 480),
}
POT = "Kitchen_1 _005"
LID = "Kitchen_1 _005.002"
CLOTH = dict(
    quality=40, mass=0.01, time_scale=0.25, bending_model="LINEAR",
    tension_stiffness=60, compression_stiffness=30, shear_stiffness=30,
    bending_stiffness=2, tension_damping=20, compression_damping=20,
    shear_damping=20, bending_damping=10, air_damping=0.01,
)
PRESS = dict(CLOTH, quality=60, mass=0.015, time_scale=0.5,
             shear_stiffness=20, bending_stiffness=0.3,
             bending_damping=15, air_damping=10)
COLLISION_DISTANCE = 0.02
SELF_DISTANCE = 0.012
TEA_COUNT = 500
TEA_SEED = 20261010
TEA_SIZE = 0.058
TEA_GRAVITY = 24.525
TEA_SUBSTEPS = 24
TEA_UPDATE_RATE = 2  # deforming collision meshes update at 50 Hz
TEA_GROUPS = 20
MOUTH_LOCAL = (0.01745745, -0.15088962, 0.17798232)
