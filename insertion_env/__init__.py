"""ManiSkill3 YAM Pro connector insertion environment and vision student package."""

from __future__ import annotations

from insertion_env.config import (
    ARM_ACTION_SCALE,
    ARM_DELTA_SCALE,
    ARM_JOINT_NAMES,
    CONNECTOR_SPECS,
    CTRL_DT,
    CTRL_FREQ,
    GRIPPER_CLOSED,
    GRIPPER_JOINT_NAMES,
    GRIPPER_OPEN,
    NUM_ACTIONS,
    NUM_ARM_JOINTS,
    Q_ARM_HOME,
    SIM_DT,
    SIM_FREQ,
    STUDENT_PROPRIO_DIM,
    TEACHER_OBS_DIM,
    TEACHER_STATE_DIM,
    USE_WRIST_DEPTH,
    WRIST_IN_CHANNELS,
    LowPassFilterNP,
    LowPassFilterTorch,
)


def register_all() -> None:
    """Import ManiSkill3 agent and environment modules to trigger registration."""
    import insertion_env.task_env  # noqa: F401
    import insertion_env.yam_agent  # noqa: F401


__all__ = [
    "ARM_ACTION_SCALE",
    "ARM_DELTA_SCALE",
    "ARM_JOINT_NAMES",
    "CONNECTOR_SPECS",
    "CTRL_DT",
    "CTRL_FREQ",
    "GRIPPER_CLOSED",
    "GRIPPER_JOINT_NAMES",
    "GRIPPER_OPEN",
    "NUM_ACTIONS",
    "NUM_ARM_JOINTS",
    "Q_ARM_HOME",
    "SIM_DT",
    "SIM_FREQ",
    "STUDENT_PROPRIO_DIM",
    "TEACHER_OBS_DIM",
    "TEACHER_STATE_DIM",
    "USE_WRIST_DEPTH",
    "WRIST_IN_CHANNELS",
    "LowPassFilterNP",
    "LowPassFilterTorch",
    "register_all",
]
