"""Custom ManiSkill3 BaseAgent for the I2RT YAM Pro arm + linear_4310 gripper + wrist D405."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict

import numpy as np
import sapien
import torch
from mani_skill.agents.base_agent import BaseAgent, Keyframe
from mani_skill.agents.controllers import (
    PDJointPosControllerConfig,
    PDJointPosMimicControllerConfig,
)
from mani_skill.agents.registration import register_agent
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import sapien_utils
from mani_skill.utils.structs.pose import Pose
from scipy.spatial.transform import Rotation

from insertion_env.config import (
    ARM_DAMPING,
    ARM_FORCE_LIMIT,
    ARM_JOINT_NAMES,
    ARM_STIFFNESS,
    GRIPPER_CLOSED,
    GRIPPER_JOINT_NAMES,
    GRIPPER_OPEN,
    Q_ARM_HOME,
    Q_ARM_MAX,
    Q_ARM_MIN,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
YAM_URDF_PATH = REPO_ROOT / "assets" / "yam_pro" / "yam_linear_4310.urdf"
YAM_PHYS_URDF_PATH = REPO_ROOT / "assets" / "yam_pro" / "yam_linear_4310_phys.urdf"

# Convert MuJoCo wrist_camera frame (+Z optical, +Y down, +X right)
# into SAPIEN camera frame (+X optical, +Y left, +Z up).
_R_SAPIEN_CAM_IN_MUJOCO_BODY = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)
_Q_XYZW = Rotation.from_matrix(_R_SAPIEN_CAM_IN_MUJOCO_BODY).as_quat()
WRIST_CAM_LOCAL_QUAT_WXYZ = [
    float(_Q_XYZW[3]),
    float(_Q_XYZW[0]),
    float(_Q_XYZW[1]),
    float(_Q_XYZW[2]),
]


@register_agent()
class YAMProAgent(BaseAgent):
    """I2RT YAM Pro 6-DOF manipulator with linear_4310 parallel gripper and D405 wrist cam."""

    uid = "yam_pro"
    urdf_path = str(YAM_URDF_PATH)
    fix_root_link = True
    balance_passive_force = True
    disable_self_collisions = True

    def _load_articulation(self, initial_pose=None):
        self.urdf_path = str(YAM_URDF_PATH if self.scene.can_render() else YAM_PHYS_URDF_PATH)
        return super()._load_articulation(initial_pose)

    urdf_config = dict(
        _materials=dict(
            gripper=dict(static_friction=2.0, dynamic_friction=2.0, restitution=0.0)
        ),
        link=dict(
            left_pad=dict(material="gripper", patch_radius=0.08, min_patch_radius=0.05),
            right_pad=dict(material="gripper", patch_radius=0.08, min_patch_radius=0.05),
        ),
    )

    arm_joint_names = list(ARM_JOINT_NAMES)
    gripper_joint_names = list(GRIPPER_JOINT_NAMES)

    @property
    def _controller_configs(self) -> Dict[str, dict]:
        # Accepts direct joint-space position targets (after LPF filtering in the env).
        arm_pd = PDJointPosControllerConfig(
            joint_names=self.arm_joint_names,
            lower=Q_ARM_MIN.tolist(),
            upper=Q_ARM_MAX.tolist(),
            stiffness=list(ARM_STIFFNESS),
            damping=list(ARM_DAMPING),
            force_limit=list(ARM_FORCE_LIMIT),
            normalize_action=False,
        )
        gripper_pd = PDJointPosMimicControllerConfig(
            joint_names=self.gripper_joint_names,
            lower=GRIPPER_CLOSED,
            upper=GRIPPER_OPEN,
            stiffness=2000.0,
            damping=150.0,
            force_limit=100.0,
            normalize_action=False,
            mimic={"right_finger": {"joint": "left_finger"}},
        )
        return dict(
            pd_joint_pos=dict(
                arm=arm_pd,
                gripper=gripper_pd,
                balance_passive_force=True,
            )
        )

    @property
    def _sensor_configs(self):
        return [
            CameraConfig(
                uid="wrist_cam",
                pose=sapien.Pose(p=[0.0, 0.0, 0.0], q=WRIST_CAM_LOCAL_QUAT_WXYZ),
                width=128,
                height=128,
                fov=math.radians(58.0),
                near=0.01,
                far=3.0,
                mount=self.robot.links_map["wrist_camera"],
            )
        ]

    @property
    def keyframes(self) -> Dict[str, Keyframe]:
        q_home = np.array(
            list(Q_ARM_HOME) + [GRIPPER_OPEN, GRIPPER_OPEN], dtype=np.float32
        )
        return dict(
            home=Keyframe(
                qpos=q_home,
                pose=sapien.Pose(p=[0.0, 0.0, 0.001], q=[1.0, 0.0, 0.0, 0.0]),
            )
        )

    def _after_init(self) -> None:
        self.pinch_link = sapien_utils.get_obj_by_name(self.robot.get_links(), "pinch_site")
        self.left_pad_link = sapien_utils.get_obj_by_name(self.robot.get_links(), "left_pad")
        self.right_pad_link = sapien_utils.get_obj_by_name(self.robot.get_links(), "right_pad")
        self.left_pad_site = sapien_utils.get_obj_by_name(self.robot.get_links(), "left_pad_site")
        self.right_pad_site = sapien_utils.get_obj_by_name(self.robot.get_links(), "right_pad_site")

        if self.scene.can_render():
            for link in self.robot.get_links():
                is_finger = link.name in ("left_finger", "right_finger")
                for obj in link._objs:
                    rb = obj.entity.find_component_by_type(sapien.render.RenderBodyComponent)
                    if rb is None:
                        continue
                    for shape in rb.render_shapes:
                        mat = shape.material
                        c = mat.base_color
                        if c is not None and c[0] > 0.5:
                            mat.base_color = [0.91, 0.92, 0.94, 1.0]
                            mat.roughness = 0.28
                            mat.metallic = 0.08
                        elif is_finger:
                            mat.base_color = [0.18, 0.19, 0.21, 1.0]
                            mat.roughness = 0.44
                            mat.metallic = 0.18
                        else:
                            mat.base_color = [0.17, 0.18, 0.20, 1.0]
                            mat.roughness = 0.36
                            mat.metallic = 0.38

    @property
    def pinch_pose(self) -> Pose:
        return self.pinch_link.pose

    @property
    def pad_gap(self) -> torch.Tensor:
        return torch.linalg.norm(
            self.left_pad_site.pose.p - self.right_pad_site.pose.p, dim=-1
        )
