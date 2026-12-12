"""Shared configuration, connector specs, LPF motion interface, and observation helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
import torch

SIM_FREQ: int = 500
CTRL_FREQ: int = 50
SIM_DT: float = 1.0 / SIM_FREQ  # 0.002 s
CTRL_DT: float = 1.0 / CTRL_FREQ  # 0.020 s (10 physics substeps per control step)

ARM_JOINT_NAMES: Tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
)
GRIPPER_JOINT_NAMES: Tuple[str, ...] = ("left_finger", "right_finger")
NUM_ARM_JOINTS: int = len(ARM_JOINT_NAMES)
NUM_ACTIONS: int = NUM_ARM_JOINTS + 1  # 6 arm joint targets + 1 gripper target

# Wrist camera depth channel toggle (default RGB-only to avoid close-range D405 sim2real artifacts).
USE_WRIST_DEPTH: bool = False
WRIST_IN_CHANNELS: int = 4 if USE_WRIST_DEPTH else 3

# Home pose poised above table workspace looking down with wrist D405 camera.
Q_ARM_HOME: np.ndarray = np.array([0.0, 1.05, 1.38, -1.15, 0.0, 0.0], dtype=np.float32)

# Exact hardware joint limits from i2rt_yam/yam_linear_4310.xml.
Q_ARM_MIN: np.ndarray = np.array(
    [-2.61799, 0.0, 0.0, -1.69297, -1.5708, -2.0944], dtype=np.float32
)
Q_ARM_MAX: np.ndarray = np.array(
    [3.14159, 3.66519, 3.14159, 1.5708, 1.5708, 2.0944], dtype=np.float32
)

# Policy action scale (rad) around Q_ARM_HOME and per-step delta scale around q_arm.
ARM_ACTION_SCALE: np.ndarray = np.array(
    [0.80, 1.25, 1.10, 0.85, 0.85, 1.50], dtype=np.float32
)
ARM_DELTA_SCALE: np.ndarray = np.array(
    [0.15, 0.15, 0.15, 0.18, 0.18, 0.25], dtype=np.float32
)

# Damiao motor PD gains & torque limits matching yam_linear_4310.xml.
ARM_STIFFNESS: Tuple[float, ...] = (80.0, 80.0, 80.0, 40.0, 10.0, 10.0)
ARM_DAMPING: Tuple[float, ...] = (5.0, 5.0, 5.0, 1.5, 1.5, 1.5)
ARM_FORCE_LIMIT: Tuple[float, ...] = (28.0, 28.0, 28.0, 10.0, 10.0, 10.0)

# linear_4310 rail travel: -0.005 squeezes closed, 0.025 open (~53 mm pad gap, ~3x handle width).
GRIPPER_CLOSED: float = -0.005
GRIPPER_OPEN: float = 0.025
GRIPPER_MID: float = 0.5 * (GRIPPER_CLOSED + GRIPPER_OPEN)
GRIPPER_HALF_SPAN: float = 0.5 * (GRIPPER_OPEN - GRIPPER_CLOSED)

# Nominal table workspace (meters, table top at z = 0.0).
PLUG_INIT_POS: np.ndarray = np.array([0.28, -0.08, 0.0], dtype=np.float32)
SOCKET_INIT_POS: np.ndarray = np.array([0.33, 0.08, 0.0], dtype=np.float32)

# Student proprioception (deployable on real YAM without wrist F/T sensor):
#   (q_arm - q_home)(6) + dq_arm(6) + gripper_q_norm(1)
#   + (lpf_arm - q_home)(6) + (lpf_arm - q_arm)(6) + lpf_grip_norm(1)
#   + tau_arm_norm(6) + last_action(7) + pinch_pos(3) + pinch_rot6d(6) + lpf_cutoff_norm(1) = 49
STUDENT_PROPRIO_DIM: int = 49

# Teacher extra privileged state:
#   plug_pos(3) + plug_rot6d(6) + socket_entry_pos(3) + socket_rot6d(6)
#   + kp_deltas(12) + plug_to_pinch(3) + sim_contact_force_norm(3) = 36 -> total 85
TEACHER_PRIV_DIM: int = 36
TEACHER_OBS_DIM: int = STUDENT_PROPRIO_DIM + TEACHER_PRIV_DIM  # extra obs dim (85)
TEACHER_STATE_DIM: int = 16 + TEACHER_OBS_DIM  # agent (qpos8 + qvel8) + extra (85) = 101


@dataclass(frozen=True)
class ConnectorSpec:
    """Physical dimensions (meters) for a realistic connector plug & PCB socket."""

    name: str
    nose_width_x: float
    nose_depth_y: float
    nose_height: float
    cavity_depth: float
    tip_bevel: float
    key_mode: str  # "center_latch" (rj45), "twin_ribs" (molex), "capsule" (usbc)
    key_width_x: float
    key_protrusion_y: float
    key_offset_x: float
    collar_x: float
    collar_y: float
    collar_h: float
    handle_x: float
    handle_y: float
    handle_h: float
    socket_floor_z: float
    socket_wall_t: float
    socket_chamfer: float
    default_clearance_mm: float
    plug_mass: float = 0.035

    @property
    def grasp_z(self) -> float:
        """Local Z center of the upper grasp handle from plug bottom tip."""
        return self.nose_height + self.collar_h + 0.5 * self.handle_h


CONNECTOR_SPECS: Dict[str, ConnectorSpec] = {
    "rj45": ConnectorSpec(
        name="rj45",
        nose_width_x=0.0117,
        nose_depth_y=0.0084,
        nose_height=0.0170,
        cavity_depth=0.0140,
        tip_bevel=0.0010,
        key_mode="center_latch",
        key_width_x=0.0046,
        key_protrusion_y=0.0024,
        key_offset_x=0.0,
        collar_x=0.0160,
        collar_y=0.0140,
        collar_h=0.0040,
        handle_x=0.0200,
        handle_y=0.0180,
        handle_h=0.0260,
        socket_floor_z=0.0060,
        socket_wall_t=0.0045,
        socket_chamfer=0.0018,
        default_clearance_mm=0.10,
    ),
    "molex": ConnectorSpec(
        name="molex",
        nose_width_x=0.0125,
        nose_depth_y=0.0060,
        nose_height=0.0150,
        cavity_depth=0.0120,
        tip_bevel=0.0009,
        key_mode="twin_ribs",
        key_width_x=0.0020,
        key_protrusion_y=0.0016,
        key_offset_x=0.0034,
        collar_x=0.0170,
        collar_y=0.0120,
        collar_h=0.0040,
        handle_x=0.0200,
        handle_y=0.0160,
        handle_h=0.0260,
        socket_floor_z=0.0060,
        socket_wall_t=0.0040,
        socket_chamfer=0.0016,
        default_clearance_mm=0.10,
    ),
    "usbc": ConnectorSpec(
        name="usbc",
        nose_width_x=0.0083,
        nose_depth_y=0.0025,
        nose_height=0.0095,
        cavity_depth=0.0070,
        tip_bevel=0.0006,
        key_mode="none",
        key_width_x=0.0,
        key_protrusion_y=0.0,
        key_offset_x=0.0,
        collar_x=0.0125,
        collar_y=0.0080,
        collar_h=0.0040,
        handle_x=0.0160,
        handle_y=0.0120,
        handle_h=0.0240,
        socket_floor_z=0.0050,
        socket_wall_t=0.0035,
        socket_chamfer=0.0012,
        default_clearance_mm=0.05,
    ),
}


def lpf_alpha(cutoff_hz: float | torch.Tensor, dt: float = CTRL_DT) -> float | torch.Tensor:
    """Exact discrete 1st-order LPF smoothing factor: 1 - exp(-2 * pi * f_c * dt)."""
    if isinstance(cutoff_hz, torch.Tensor):
        return torch.where(
            cutoff_hz > 0.0,
            1.0 - torch.exp(-2.0 * math.pi * cutoff_hz * dt),
            torch.ones_like(cutoff_hz),
        )
    if cutoff_hz <= 0.0:
        return 1.0
    return float(1.0 - math.exp(-2.0 * math.pi * float(cutoff_hz) * dt))


class LowPassFilterNP:
    """NumPy discrete 1st-order LPF for single-env scripts and IK demos."""

    def __init__(self, cutoff_hz: float = 1.0, dt: float = CTRL_DT, dim: int = NUM_ACTIONS) -> None:
        self.cutoff_hz = float(cutoff_hz)
        self.dt = float(dt)
        self.dim = int(dim)
        self.alpha = float(lpf_alpha(self.cutoff_hz, self.dt))
        self.state = np.zeros(self.dim, dtype=np.float32)

    def reset(self, init_target: np.ndarray) -> np.ndarray:
        self.state = np.asarray(init_target, dtype=np.float32).copy()
        return self.state.copy()

    def step(self, raw_target: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw_target, dtype=np.float32)
        self.state = (1.0 - self.alpha) * self.state + self.alpha * raw
        return self.state.copy()


class LowPassFilterTorch:
    """Batched PyTorch discrete 1st-order LPF for vectorized ManiSkill3 environments."""

    def __init__(
        self,
        num_envs: int,
        dim: int = NUM_ACTIONS,
        dt: float = CTRL_DT,
        device: torch.device | str = "cpu",
    ) -> None:
        self.num_envs = int(num_envs)
        self.dim = int(dim)
        self.dt = float(dt)
        self.device = torch.device(device)
        self.state = torch.zeros((self.num_envs, self.dim), dtype=torch.float32, device=self.device)
        self.cutoff_hz = torch.ones((self.num_envs, 1), dtype=torch.float32, device=self.device)
        self.alpha = lpf_alpha(self.cutoff_hz, self.dt)

    def reset(
        self,
        env_idx: torch.Tensor,
        init_target: torch.Tensor,
        cutoff_hz: torch.Tensor,
    ) -> None:
        self.state[env_idx] = init_target.to(device=self.device, dtype=torch.float32)
        self.cutoff_hz[env_idx] = cutoff_hz.to(device=self.device, dtype=torch.float32).view(-1, 1)
        self.alpha[env_idx] = lpf_alpha(self.cutoff_hz[env_idx], self.dt)

    def step(self, raw_target: torch.Tensor) -> torch.Tensor:
        raw = raw_target.to(device=self.device, dtype=torch.float32)
        self.state = (1.0 - self.alpha) * self.state + self.alpha * raw
        return self.state


def action_to_raw_target_torch(
    action: torch.Tensor,
    q_arm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Map normalized 7-dim policy action in [-1, 1] to raw joint+gripper target."""
    act = torch.clamp(action, -1.0, 1.0)
    device = act.device
    q_min = torch.as_tensor(Q_ARM_MIN, dtype=torch.float32, device=device)
    q_max = torch.as_tensor(Q_ARM_MAX, dtype=torch.float32, device=device)
    if q_arm is not None:
        delta_scale = torch.as_tensor(ARM_DELTA_SCALE, dtype=torch.float32, device=device)
        arm_target = torch.clamp(q_arm + act[:, :NUM_ARM_JOINTS] * delta_scale, q_min, q_max)
    else:
        q_home = torch.as_tensor(Q_ARM_HOME, dtype=torch.float32, device=device)
        scale = torch.as_tensor(ARM_ACTION_SCALE, dtype=torch.float32, device=device)
        arm_target = torch.clamp(q_home + act[:, :NUM_ARM_JOINTS] * scale, q_min, q_max)

    # Linear gripper map across [-1, 1] -> [GRIPPER_CLOSED, GRIPPER_OPEN] so gradient is non-zero everywhere.
    grip_t = 0.5 * (act[:, NUM_ARM_JOINTS : NUM_ARM_JOINTS + 1] + 1.0)
    grip_target = GRIPPER_CLOSED + grip_t * (GRIPPER_OPEN - GRIPPER_CLOSED)
    return torch.cat([arm_target, grip_target], dim=-1)


def quat_wxyz_to_rot6d_torch(quat: torch.Tensor) -> torch.Tensor:
    """Convert batched quaternion (N, 4) in wxyz format to continuous 6D rotation (N, 6)."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r10 = 2.0 * (x * y + w * z)
    r20 = 2.0 * (x * z - w * y)
    r01 = 2.0 * (x * y - w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r21 = 2.0 * (y * z + w * x)
    return torch.stack([r00, r10, r20, r01, r11, r21], dim=-1)
