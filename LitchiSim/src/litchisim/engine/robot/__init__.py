"""Robot integration: pluggable trajectory sources + RobotAgent.

A `TrajectorySource` produces joint poses at time t. Three implementations:

    KeyframeSource   per-joint keyframes (YAML)
    CsvSource        CSV file (time + per-joint columns)
    TeleopSource     reads `inputs` dict published by GenesisFrontend.read_inputs

A `RobotAgent` owns one source and writes joint_q to a frontend each step.
The water-pouring scene uses build_robot_agents in
demos/food/newton_mpm_pour/cups.py.
"""
from .base import RobotAgent, RobotSpec, TrajectorySource, build_robot_agents
from .csv_source import CsvSource
from .effector_follow_source import EffectorFollowSource
from .ik_solver import NewtonIKSolver
from .keyframe_source import KeyframeSource
from .teleop_source import TeleopSource

__all__ = [
    "RobotAgent",
    "RobotSpec",
    "TrajectorySource",
    "CsvSource",
    "EffectorFollowSource",
    "KeyframeSource",
    "NewtonIKSolver",
    "TeleopSource",
    "build_robot_agents",
]
