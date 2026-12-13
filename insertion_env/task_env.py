"""ManiSkill3 GPU-parallelized YAM connector insertion task with 0.5-1.0 Hz LPF."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Tuple, Union

import mani_skill
import numpy as np
import sapien
import torch
from mani_skill.envs.sapien_env import BaseEnv
from mani_skill.sensors.camera import CameraConfig
from mani_skill.utils import common, sapien_utils
from mani_skill.utils.building.ground import build_ground
from mani_skill.utils.registration import register_env
from mani_skill.utils.structs.actor import Actor
from mani_skill.utils.structs.pose import Pose
from mani_skill.utils.structs.types import GPUMemoryConfig, SceneConfig, SimConfig

from insertion_env.assets import ASSETS_DIR, build_connector_assets, build_yam_pro_urdf
from insertion_env.config import (
    CONNECTOR_SPECS,
    CTRL_FREQ,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    NUM_ACTIONS,
    NUM_ARM_JOINTS,
    PLUG_INIT_POS,
    Q_ARM_HOME,
    SIM_FREQ,
    SOCKET_INIT_POS,
    ConnectorSpec,
    LowPassFilterTorch,
    action_to_raw_target_torch,
    quat_wxyz_to_rot6d_torch,
)
from insertion_env.yam_agent import YAMProAgent


def _euler_xyz_to_quat_wxyz(
    roll: torch.Tensor, pitch: torch.Tensor, yaw: torch.Tensor
) -> torch.Tensor:
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
    return torch.stack(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dim=-1,
    )


def _quat_rotate_vec(q_wxyz: torch.Tensor, v_local: torch.Tensor) -> torch.Tensor:
    """Rotate (..., 3) local vectors by (..., 4) wxyz quaternions."""
    w = q_wxyz[..., :1]
    qv = q_wxyz[..., 1:4]
    t = 2.0 * torch.cross(qv, v_local, dim=-1)
    return v_local + w * t + torch.cross(qv, t, dim=-1)


@register_env("YamConnectorInsertion-v1", max_episode_steps=350)
class YamConnectorInsertionEnv(BaseEnv):
    """YAM Pro arm pick-and-insert task for realistic PCB connectors under 0.5-1.0 Hz LPF."""

    SUPPORTED_ROBOTS = ["yam_pro"]
    agent: YAMProAgent

    def __init__(
        self,
        *args,
        robot_uids: Union[str, Tuple[str, ...]] = "yam_pro",
        connector_type: str = "rj45",
        clearance_mm: float | None = None,
        lpf_cutoff_range: Tuple[float, float] = (0.5, 1.0),
        task_mode: str = "pick_and_insert",
        mixed_reset_prob: float = 0.35,
        hover_reset_prob: float = 0.0,
        socket_xy_range: float = 0.035,
        socket_yaw_deg: float = 25.0,
        socket_tilt_deg: float = 0.0,
        plug_xy_range: float = 0.025,
        plug_yaw_deg: float = 15.0,
        sim_freq: int = SIM_FREQ,
        **kwargs,
    ) -> None:
        if connector_type not in CONNECTOR_SPECS:
            raise ValueError(f"Unknown connector_type={connector_type}")
        self.connector_type = connector_type
        self.conn_spec: ConnectorSpec = CONNECTOR_SPECS[connector_type]
        self.clearance_mm = (
            self.conn_spec.default_clearance_mm if clearance_mm is None else float(clearance_mm)
        )
        self.lpf_cutoff_range = tuple(float(x) for x in lpf_cutoff_range)
        self.task_mode = task_mode
        self.mixed_reset_prob = float(mixed_reset_prob)
        self.hover_reset_prob = float(hover_reset_prob)
        self.socket_xy_range = float(socket_xy_range)
        self.socket_yaw_deg = float(socket_yaw_deg)
        self.socket_tilt_deg = float(socket_tilt_deg)
        self.plug_xy_range = float(plug_xy_range)
        self.plug_yaw_deg = float(plug_yaw_deg)
        self._sim_freq_cfg = int(sim_freq)

        # Ensure assets exist (and rebuild connector meshes if clearance changed).
        if not (ASSETS_DIR / "yam_pro" / "yam_linear_4310.urdf").exists() or not (
            ASSETS_DIR / "yam_pro" / "yam_linear_4310_phys.urdf"
        ).exists():
            build_yam_pro_urdf(include_visuals=True)
            build_yam_pro_urdf(include_visuals=False)
        build_connector_assets(self.connector_type, clearance_mm=self.clearance_mm)

        kwargs.setdefault("enable_shadow", True)
        super().__init__(*args, robot_uids=robot_uids, **kwargs)

    @property
    def _default_sim_config(self) -> SimConfig:
        # Disable PhysX PCM (enable_pcm=False) for exact sub-mm convex-mesh contact manifolds,
        # and size GPU contact buffers for tight multi-wall connector insertions.
        return SimConfig(
            sim_freq=self._sim_freq_cfg,
            control_freq=CTRL_FREQ,
            spacing=1.5,
            scene_config=SceneConfig(
                enable_pcm=False,
                enable_tgs=True,
                enable_friction_every_iteration=True,
            ),
            gpu_memory_config=GPUMemoryConfig(
                found_lost_pairs_capacity=2**24,
                max_rigid_contact_count=2**22,
                max_rigid_patch_count=2**20,
            ),
        )

    @property
    def _default_sensor_configs(self):
        pose = sapien_utils.look_at(eye=[0.70, -0.42, 0.44], target=[0.24, 0.0, 0.08])
        return [
            CameraConfig(
                uid="global_cam",
                pose=pose,
                width=128,
                height=128,
                fov=math.radians(54.0),
                near=0.01,
                far=5.0,
            )
        ]

    @property
    def _default_human_render_camera_configs(self):
        pose = sapien_utils.look_at(eye=[0.74, 0.44, 0.44], target=[0.22, 0.0, 0.12])
        return [
            CameraConfig(
                uid="render_cam",
                pose=pose,
                width=512,
                height=384,
                fov=math.radians(52.0),
                near=0.01,
                far=5.0,
            )
        ]

    def _load_lighting(self, options: dict) -> None:
        self.scene.set_ambient_light([0.42, 0.42, 0.44])
        self.scene.add_directional_light(
            [-0.5, -0.7, -1.2],
            [1.35, 1.32, 1.28],
            shadow=self.enable_shadow,
            shadow_scale=2.0,
            shadow_map_size=1024,
        )
        self.scene.add_directional_light([0.8, 0.5, -0.7], [0.60, 0.62, 0.68])
        self.scene.add_directional_light([0.2, -0.9, -0.4], [0.35, 0.35, 0.38])

    def _setup_scene(self) -> None:
        if self._render_device is not None and str(self._render_device) == "cpu":
            try:
                rs = sapien.render.RenderSystem()
                self._render_device = rs.device
                self.backend.render_device = rs.device
            except Exception:
                pass
        super()._setup_scene()

    def _load_agent(self, options: dict) -> None:
        super()._load_agent(options, sapien.Pose(p=[0.0, 0.0, 0.001]))

    def _load_scene(self, options: dict) -> None:
        can_render = self.scene.can_render()

        # Textured studio workbench with static collision top flush at z = 0.0.
        bench_builder = self.scene.create_actor_builder()
        bench_mat = sapien.pysapien.physx.PhysxMaterial(0.8, 0.8, 0.0)
        bench_rot = sapien.Pose(q=[0.7071068, 0.0, 0.0, 0.7071068])
        bench_builder.add_box_collision(
            pose=sapien.Pose(p=[0.0, 0.0, 0.9196429 / 2]),
            half_size=[2.418 / 2, 1.209 / 2, 0.9196429 / 2],
            material=bench_mat,
        )
        if can_render:
            table_glb = (
                Path(mani_skill.__file__).parent
                / "utils"
                / "scene_builder"
                / "table"
                / "assets"
                / "table.glb"
            )
            bench_builder.add_visual_from_file(
                filename=str(table_glb),
                scale=[1.75, 1.75, 1.75],
                pose=bench_rot,
            )
        bench_builder.initial_pose = sapien.Pose(p=[0.12, 0.0, -0.9196429], q=[0.7071068, 0.0, 0.0, 0.7071068])
        self.table = bench_builder.build_static(name="workbench")
        if can_render:
            self.ground = build_ground(self.scene, floor_width=100, altitude=-0.9196429)

        cdir = ASSETS_DIR / "connectors" / self.connector_type

        # Dynamic connector plug with exact convex collision decomposition.
        plug_mat = sapien.pysapien.physx.PhysxMaterial(1.4, 1.2, 0.0)
        p_builder = self.scene.create_actor_builder()
        if can_render:
            p_builder.add_visual_from_file(str(cdir / "plug_visual.glb"))
        for stl in sorted((cdir / "plug_collision").glob("*.stl")):
            p_builder.add_convex_collision_from_file(str(stl), material=plug_mat)
        p_builder.set_mass_and_inertia(
            mass=self.conn_spec.plug_mass,
            cmass_local_pose=sapien.Pose(p=[0.0, 0.0, self.conn_spec.grasp_z * 0.7]),
            inertia=[1.2e-5, 1.2e-5, 4.0e-6],
        )
        p_builder.initial_pose = sapien.Pose(p=PLUG_INIT_POS.tolist())
        self.plug: Actor = p_builder.build(name="connector_plug")

        # Kinematic PCB-mounted socket with exact wall/keyway/chamfer convex parts.
        sock_mat = sapien.pysapien.physx.PhysxMaterial(0.32, 0.28, 0.0)
        s_builder = self.scene.create_actor_builder()
        if can_render:
            s_builder.add_visual_from_file(str(cdir / "socket_visual.glb"))
        for stl in sorted((cdir / "socket_collision").glob("*.stl")):
            s_builder.add_convex_collision_from_file(str(stl), material=sock_mat)
        s_builder.initial_pose = sapien.Pose(p=SOCKET_INIT_POS.tolist())
        self.socket: Actor = s_builder.build_kinematic(name="pcb_socket")

        # Tighten PhysX contact_offset for sub-mm connector & pad precision (default is 20 mm).
        tight_offset = max(0.00008, min(0.0005, 0.8 * self.clearance_mm * 1e-3 + 0.00004))
        for actor in (self.plug, self.socket):
            for obj in actor._objs:
                comp = obj.find_component_by_type(sapien.physx.PhysxRigidBaseComponent)
                for s in comp.collision_shapes:
                    s.contact_offset = tight_offset
                    s.rest_offset = 0.0
        for pad_link in (self.agent.left_pad_link, self.agent.right_pad_link):
            for comp in pad_link._objs:
                for s in comp.collision_shapes:
                    s.contact_offset = 0.001
                    s.rest_offset = 0.0

        # Precompute 4 local mating keypoints on plug & target keypoints in socket cavity.
        hx = 0.5 * self.conn_spec.nose_width_x
        hy = 0.5 * self.conn_spec.nose_depth_y
        cd = self.conn_spec.cavity_depth
        zf = self.conn_spec.socket_floor_z
        self._plug_kp_local = torch.tensor(
            [
                [hx, hy, 0.001],
                [hx, -hy, 0.001],
                [-hx, hy, cd - 0.001],
                [-hx, -hy, cd - 0.001],
            ],
            dtype=torch.float32,
            device=self.device,
        )
        self._sock_kp_local = torch.tensor(
            [
                [hx, hy, zf + 0.001],
                [hx, -hy, zf + 0.001],
                [-hx, hy, zf + cd - 0.001],
                [-hx, -hy, zf + cd - 0.001],
            ],
            dtype=torch.float32,
            device=self.device,
        )

        # Initialize LPF & action history buffers cleanly.
        self.lpf = LowPassFilterTorch(num_envs=self.num_envs, dim=NUM_ACTIONS, device=self.device)
        self.last_action = torch.zeros((self.num_envs, NUM_ACTIONS), dtype=torch.float32, device=self.device)

    def _initialize_episode(self, env_idx: torch.Tensor, options: dict) -> None:
        with torch.device(self.device):
            b = len(env_idx)
            # Sample randomized PCB socket pose (at least +-20mm XY and +-15 deg yaw).
            sx = SOCKET_INIT_POS[0] + (torch.rand(b) * 2.0 - 1.0) * self.socket_xy_range
            sy = SOCKET_INIT_POS[1] + (torch.rand(b) * 2.0 - 1.0) * self.socket_xy_range
            syaw = (torch.rand(b) * 2.0 - 1.0) * math.radians(self.socket_yaw_deg)
            tilt_r = math.radians(self.socket_tilt_deg)
            sroll = (torch.rand(b) * 2.0 - 1.0) * tilt_r
            spitch = (torch.rand(b) * 2.0 - 1.0) * tilt_r
            sz = 0.020 * torch.sin(torch.sqrt(sroll * sroll + spitch * spitch))
            squat = _euler_xyz_to_quat_wxyz(sroll, spitch, syaw)
            self.socket.set_pose(Pose.create_from_pq(p=torch.stack([sx, sy, sz], dim=-1), q=squat))

            # Sample plug pickup pose on table.
            px = PLUG_INIT_POS[0] + (torch.rand(b) * 2.0 - 1.0) * self.plug_xy_range
            py = PLUG_INIT_POS[1] + (torch.rand(b) * 2.0 - 1.0) * self.plug_xy_range
            pyaw = (torch.rand(b) * 2.0 - 1.0) * math.radians(self.plug_yaw_deg)
            pquat = _euler_xyz_to_quat_wxyz(torch.zeros(b), torch.zeros(b), pyaw)

            if self.task_mode == "insert":
                is_pre = torch.ones(b, dtype=torch.bool)
                is_hover = torch.zeros(b, dtype=torch.bool)
            else:
                u = torch.rand(b)
                is_pre = u < self.mixed_reset_prob
                is_hover = (~is_pre) & (u < self.mixed_reset_prob + self.hover_reset_prob)

            q_home = torch.as_tensor(Q_ARM_HOME, dtype=torch.float32, device=self.device).unsqueeze(0).expand(b, -1)
            q_hover_plug = torch.tensor(
                [[-0.2783, 1.6651, 1.2060, -1.1114, 0.0, -0.2783]],
                dtype=torch.float32,
                device=self.device,
            ).expand(b, -1)
            q_pre = torch.tensor(
                [[0.2378, 1.8448, 1.4206, -1.1464, 0.0, 0.2379]],
                dtype=torch.float32,
                device=self.device,
            ).expand(b, -1)
            q_arm = torch.where(is_pre.unsqueeze(-1), q_pre, torch.where(is_hover.unsqueeze(-1), q_hover_plug, q_home))

            grip_pre_val = min(GRIPPER_OPEN, max(GRIPPER_CLOSED, 0.5 * self.conn_spec.handle_y))
            grip_pre = torch.full((b, 2), grip_pre_val, dtype=torch.float32)
            grip_open = torch.full((b, 2), GRIPPER_OPEN, dtype=torch.float32)
            q_grip = torch.where(is_pre.unsqueeze(-1), grip_pre, grip_open)

            q_full = torch.cat([q_arm, q_grip], dim=-1)
            self.agent.reset(q_full)
            self.agent.robot.set_pose(
                Pose.create_from_pq(p=torch.tensor([[0.0, 0.0, 0.001]], device=self.device).expand(b, -1))
            )

            if self.gpu_sim_enabled:
                self.scene._gpu_apply_all()
                self.scene.px.gpu_update_articulation_kinematics()
                self.scene._gpu_fetch_all()

            # For pre-grasped curriculum episodes, place plug cleanly inside pinch_site above socket.
            pinch_p = self.agent.pinch_pose.p[env_idx]
            pre_p = pinch_p - torch.tensor([[0.0, 0.0, self.conn_spec.grasp_z]], dtype=torch.float32)
            pre_q = _euler_xyz_to_quat_wxyz(torch.zeros(b), torch.zeros(b), torch.zeros(b))
            plug_p = torch.where(is_pre.unsqueeze(-1), pre_p, torch.stack([px, py, torch.full((b,), 0.0005)], dim=-1))
            plug_q = torch.where(is_pre.unsqueeze(-1), pre_q, pquat)
            self.plug.set_pose(Pose.create_from_pq(p=plug_p, q=plug_q))
            self.plug.set_linear_velocity(torch.zeros((b, 3), dtype=torch.float32))
            self.plug.set_angular_velocity(torch.zeros((b, 3), dtype=torch.float32))

            ctrl_grip = torch.where(
                is_pre.unsqueeze(-1),
                torch.full((b, 1), GRIPPER_CLOSED),
                torch.full((b, 1), GRIPPER_OPEN),
            )
            init_ctrl = torch.cat([q_arm, ctrl_grip], dim=-1)
            lo_hz, hi_hz = self.lpf_cutoff_range
            cutoff = (
                torch.rand(b) * (hi_hz - lo_hz) + lo_hz
                if hi_hz > lo_hz
                else torch.full((b,), lo_hz)
            )
            self.lpf.reset(env_idx, init_ctrl, cutoff)
            self.last_action[env_idx] = 0.0

    def step(self, action: Any):
        raw_act = common.to_tensor(action, device=self.device).to(torch.float32)
        if raw_act.ndim == 1:
            raw_act = raw_act.unsqueeze(0)
        raw_act = torch.clamp(raw_act, -1.0, 1.0)
        self.last_action = raw_act
        q_arm = self.agent.robot.get_qpos()[:, :NUM_ARM_JOINTS]
        u_raw = action_to_raw_target_torch(raw_act, q_arm=q_arm)
        u_filt = self.lpf.step(u_raw)
        return super().step(u_filt)

    def _compute_geometry(self) -> Dict[str, torch.Tensor]:
        plug_p = self.plug.pose.p
        plug_q = self.plug.pose.q
        sock_p = self.socket.pose.p
        sock_q = self.socket.pose.q
        pinch_p = self.agent.pinch_pose.p
        pinch_q = self.agent.pinch_pose.q

        plug_kps = plug_p.unsqueeze(1) + _quat_rotate_vec(
            plug_q.unsqueeze(1).expand(-1, 4, -1),
            self._plug_kp_local.unsqueeze(0).expand(self.num_envs, -1, -1),
        )
        sock_kps = sock_p.unsqueeze(1) + _quat_rotate_vec(
            sock_q.unsqueeze(1).expand(-1, 4, -1),
            self._sock_kp_local.unsqueeze(0).expand(self.num_envs, -1, -1),
        )
        kp_dist = torch.linalg.norm(plug_kps - sock_kps, dim=-1).mean(dim=-1)

        sock_z = _quat_rotate_vec(sock_q, torch.tensor([[0.0, 0.0, 1.0]], device=self.device).expand(self.num_envs, -1))
        plug_z = _quat_rotate_vec(plug_q, torch.tensor([[0.0, 0.0, 1.0]], device=self.device).expand(self.num_envs, -1))
        sock_x = _quat_rotate_vec(sock_q, torch.tensor([[1.0, 0.0, 0.0]], device=self.device).expand(self.num_envs, -1))
        plug_x = _quat_rotate_vec(plug_q, torch.tensor([[1.0, 0.0, 0.0]], device=self.device).expand(self.num_envs, -1))
        yaw_cos = (plug_x * sock_x).sum(dim=-1)
        yaw_match = torch.abs(yaw_cos) if self.conn_spec.key_mode == "none" else yaw_cos
        sock_floor_p = sock_p + self.conn_spec.socket_floor_z * sock_z
        sock_entry_p = sock_p + (self.conn_spec.socket_floor_z + self.conn_spec.cavity_depth) * sock_z

        rel_floor = plug_p - sock_floor_p
        axial_h = (rel_floor * sock_z).sum(dim=-1)
        radial_err = torch.linalg.norm(rel_floor - axial_h.unsqueeze(-1) * sock_z, dim=-1)
        axis_cos = (plug_z * sock_z).sum(dim=-1)

        cd = self.conn_spec.cavity_depth
        depth_frac = torch.clamp((cd - axial_h) / cd, 0.0, 1.0)
        aligned = (radial_err < 0.008) & (axis_cos > 0.94)
        insert_depth_mm = torch.where(aligned, depth_frac * (cd * 1000.0), torch.zeros_like(depth_frac))

        plug_grasp_p = plug_p + self.conn_spec.grasp_z * plug_z
        pinch_dist = torch.linalg.norm(pinch_p - plug_grasp_p, dim=-1)
        pad_gap = self.agent.pad_gap
        max_grip = self.conn_spec.handle_y + 0.008
        min_grip = max(0.006, self.conn_spec.handle_y - 0.006)
        is_grasped = (pinch_dist < 0.018) & (pad_gap < max_grip) & (pad_gap > min_grip)

        contact_f = self.scene.get_pairwise_contact_forces(self.plug, self.socket)
        contact_norm = torch.linalg.norm(contact_f, dim=-1)

        is_success = (kp_dist < max(0.0025, self.clearance_mm * 1e-3 + 0.002)) & (depth_frac > 0.85) & aligned

        return dict(
            plug_p=plug_p,
            plug_q=plug_q,
            sock_p=sock_p,
            sock_q=sock_q,
            pinch_p=pinch_p,
            pinch_q=pinch_q,
            plug_grasp_p=plug_grasp_p,
            sock_entry_p=sock_entry_p,
            plug_kps=plug_kps,
            sock_kps=sock_kps,
            kp_dist=kp_dist,
            axial_h=axial_h,
            radial_err=radial_err,
            axis_cos=axis_cos,
            yaw_match=yaw_match,
            depth_frac=depth_frac,
            insert_depth_mm=insert_depth_mm,
            pinch_dist=pinch_dist,
            pad_gap=pad_gap,
            is_grasped=is_grasped,
            contact_f=contact_f,
            contact_norm=contact_norm,
            is_success=is_success,
            plug_z=plug_z,
        )

    def evaluate(self) -> Dict[str, torch.Tensor]:
        g = self._compute_geometry()
        return dict(
            success=g["is_success"],
            grasped=g["is_grasped"],
            kp_dist_mm=g["kp_dist"] * 1000.0,
            insert_depth_mm=g["insert_depth_mm"],
            contact_force_n=g["contact_norm"],
        )

    def get_student_proprio(self) -> torch.Tensor:
        """49-dim deployable proprioception (encoders + LPF state + Damiao torques)."""
        qpos = self.agent.robot.get_qpos()
        qvel = self.agent.robot.get_qvel()
        qf = self.agent.robot.get_qf()
        q_arm = qpos[:, :NUM_ARM_JOINTS]
        dq_arm = qvel[:, :NUM_ARM_JOINTS]
        tau_arm = qf[:, :NUM_ARM_JOINTS] / 28.0
        q_finger = qpos[:, NUM_ARM_JOINTS : NUM_ARM_JOINTS + 1]

        q_home = torch.as_tensor(Q_ARM_HOME, dtype=torch.float32, device=self.device).unsqueeze(0)
        grip_norm = (q_finger - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED)
        lpf_grip_norm = (
            self.lpf.state[:, NUM_ARM_JOINTS : NUM_ARM_JOINTS + 1] - GRIPPER_CLOSED
        ) / (GRIPPER_OPEN - GRIPPER_CLOSED)
        lpf_fc_norm = (self.lpf.cutoff_hz - 0.75) / 0.5

        pinch_p = self.agent.pinch_pose.p
        pinch_r6 = quat_wxyz_to_rot6d_torch(self.agent.pinch_pose.q)

        return torch.cat(
            [
                q_arm - q_home,
                dq_arm,
                grip_norm,
                self.lpf.state[:, :NUM_ARM_JOINTS] - q_home,
                self.lpf.state[:, :NUM_ARM_JOINTS] - q_arm,
                lpf_grip_norm,
                tau_arm,
                self.last_action,
                pinch_p,
                pinch_r6,
                lpf_fc_norm,
            ],
            dim=-1,
        )

    def get_teacher_state(self) -> torch.Tensor:
        """101-dim flattened teacher state matching obs_mode='state' regardless of active obs_mode."""
        qpos = self.agent.robot.get_qpos()
        qvel = self.agent.robot.get_qvel()
        proprio = self.get_student_proprio()
        g = self._compute_geometry()
        kp_deltas = (g["sock_kps"] - g["plug_kps"]).reshape(self.num_envs, -1)
        plug_to_pinch = g["plug_grasp_p"] - g["pinch_p"]
        priv = torch.cat(
            [
                g["plug_p"],
                quat_wxyz_to_rot6d_torch(g["plug_q"]),
                g["sock_entry_p"],
                quat_wxyz_to_rot6d_torch(g["sock_q"]),
                kp_deltas,
                plug_to_pinch,
                torch.clamp(g["contact_f"] / 20.0, -2.0, 2.0),
            ],
            dim=-1,
        )
        return torch.cat([qpos, qvel, proprio, priv], dim=-1)

    def _get_obs_extra(self, info: Dict[str, Any]) -> torch.Tensor:
        proprio = self.get_student_proprio()
        if self.obs_mode_struct.use_state:
            g = self._compute_geometry()
            kp_deltas = (g["sock_kps"] - g["plug_kps"]).reshape(self.num_envs, -1)
            plug_to_pinch = g["plug_grasp_p"] - g["pinch_p"]
            priv = torch.cat(
                [
                    g["plug_p"],
                    quat_wxyz_to_rot6d_torch(g["plug_q"]),
                    g["sock_entry_p"],
                    quat_wxyz_to_rot6d_torch(g["sock_q"]),
                    kp_deltas,
                    plug_to_pinch,
                    torch.clamp(g["contact_f"] / 20.0, -2.0, 2.0),
                ],
                dim=-1,
            )
            return torch.cat([proprio, priv], dim=-1)
        return proprio

    def compute_dense_reward(self, obs: Any, action: torch.Tensor, info: Dict[str, Any]) -> torch.Tensor:
        g = self._compute_geometry()
        grasped_f = g["is_grasped"].float()
        upright = torch.clamp((g["plug_z"][:, 2] - 0.55) / 0.45, 0.0, 1.0)

        # 1. Strictly monotonic 3D reach, aligned finger yaw, & zero-barrier open-finger approach.
        pinch_xy_dist = torch.linalg.norm(g["pinch_p"][:, :2] - g["plug_grasp_p"][:, :2], dim=-1)
        can_straddle = g["is_grasped"] | (g["pad_gap"] > (self.conn_spec.handle_y + 0.007))
        r_reach = (
            5.0 * (1.0 - torch.tanh(3.0 * g["pinch_dist"]))
            + 4.0 * can_straddle.float() * upright * (1.0 - torch.tanh(18.0 * pinch_xy_dist))
            + 6.0 * can_straddle.float() * upright * (1.0 - torch.tanh(22.0 * g["pinch_dist"]))
        )
        pinch_z = _quat_rotate_vec(
            g["pinch_q"], torch.tensor([[0.0, 0.0, 1.0]], device=self.device).expand(self.num_envs, -1)
        )
        pinch_x = _quat_rotate_vec(
            g["pinch_q"], torch.tensor([[1.0, 0.0, 0.0]], device=self.device).expand(self.num_envs, -1)
        )
        plug_y = _quat_rotate_vec(
            g["plug_q"], torch.tensor([[0.0, 1.0, 0.0]], device=self.device).expand(self.num_envs, -1)
        )
        top_down = 0.5 * (1.0 - pinch_z[:, 2])
        # Align finger slide axis (+pinch_x) with plug +Y handle flat to match pre_grasped frame cleanly.
        finger_yaw_align = 0.5 * (1.0 + (pinch_x * plug_y).sum(dim=-1))
        r_approach = 2.0 * top_down + 1.5 * (~g["is_grasped"]).float() * upright * finger_yaw_align
        # Penalty-only open-finger guard (strictly 0 when fingers are open, so zero barrier to descending!).
        far_gate = torch.clamp((g["pinch_dist"] - 0.018) / 0.020, 0.0, 1.0) * (~g["is_grasped"]).float()
        closed_early = torch.clamp(
            ((self.conn_spec.handle_y + 0.014) - g["pad_gap"]) / 0.014, 0.0, 1.0
        )
        r_open_approach = -2.5 * far_gate * closed_early
        # Penalize sweeping low (<25 mm above handle) before XY-centered (<14 mm) to prevent tipping plug.
        low_side_swipe = (
            (~g["is_grasped"]).float()
            * torch.clamp((pinch_xy_dist - 0.014) / 0.020, 0.0, 1.0)
            * torch.clamp((g["plug_grasp_p"][:, 2] + 0.025 - g["pinch_p"][:, 2]) / 0.025, 0.0, 1.0)
        )
        r_side_swipe = -2.5 * low_side_swipe

        # 2. Smooth, zero-lag firm gripper clamping near upright handle + grasp bonus.
        close_gate = torch.clamp((0.020 - g["pinch_dist"]) / 0.010, 0.0, 1.0) * upright
        lpf_grip_norm = torch.clamp(
            (self.lpf.state[:, NUM_ARM_JOINTS] - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED),
            0.0,
            1.0,
        )
        cmd_grip_norm = 0.5 * (torch.clamp(self.last_action[:, NUM_ARM_JOINTS], -1.0, 1.0) + 1.0)
        r_close = 4.0 * close_gate * (0.65 * (1.0 - lpf_grip_norm) + 0.35 * (1.0 - cmd_grip_norm))
        r_grasp = 8.0 * grasped_f * upright

        # 3. Conflict-free lift, full-table coarse-to-fine XY transport, & non-conflicting pre-alignment.
        lift_frac = torch.clamp((g["plug_p"][:, 2] - 0.002) / 0.032, 0.0, 1.0)
        near_sock = torch.linalg.norm(g["plug_p"] - g["sock_entry_p"], dim=-1) < 0.06
        r_lift = 4.0 * grasped_f * upright * torch.where(near_sock, torch.ones_like(lift_frac), lift_frac)
        carry_gate = torch.where(g["is_grasped"] | (near_sock & (g["plug_z"][:, 2] > 0.85)), 1.0, 0.0) * upright
        cd = self.conn_spec.cavity_depth
        r_xy = (
            5.0 * (1.0 - torch.tanh(4.0 * g["radial_err"]))
            + 4.0 * (1.0 - torch.tanh(25.0 * g["radial_err"]))
            + 4.0 * (1.0 - torch.tanh(120.0 * g["radial_err"]))
        )
        tilt_err = torch.acos(torch.clamp(g["axis_cos"], -1.0 + 1e-6, 1.0 - 1e-6))
        yaw_err = torch.acos(torch.clamp(g["yaw_match"], -1.0 + 1e-6, 1.0 - 1e-6))
        r_ori = (
            3.0 * (1.0 - torch.tanh(2.5 * tilt_err))
            + 2.0 * (1.0 - torch.tanh(12.0 * tilt_err))
            + 3.0 * (1.0 - torch.tanh(2.5 * yaw_err))
            + 4.0 * (1.0 - torch.tanh(12.0 * yaw_err))
        )
        align_gate = (
            torch.exp(-((g["radial_err"] / 0.0055) ** 2))
            * torch.exp(-((tilt_err / 0.14) ** 2))
            * torch.exp(-((yaw_err / 0.14) ** 2))
        )
        # Hover height guide only when unaligned (<=2.0); aligning smoothly hands off to >=2.0 descent funnel.
        r_hover_unaligned = (1.0 - align_gate) * 2.0 * (
            1.0 - torch.tanh(35.0 * torch.abs(g["axial_h"] - (cd + 0.014)))
        )
        r_align = carry_gate * (r_xy + r_ori + r_hover_unaligned)

        # 4. Continuous alignment-gated descent & sub-mm insertion funnel (no dead zone above rim).
        h_start = cd + 0.018
        descent_prog = torch.clamp((h_start - g["axial_h"]) / h_start, 0.0, 1.0)
        r_insert = carry_gate * align_gate * (
            2.0
            + 10.0 * descent_prog
            + 18.0 * g["depth_frac"]
            + 10.0 * (1.0 - torch.tanh(60.0 * g["kp_dist"]))
            + 8.0 * (1.0 - torch.tanh(250.0 * g["kp_dist"]))
        )

        # 5. Seated success bonus.
        r_success = 35.0 * g["is_success"].float()

        # 6. Sim-only jamming force, near-socket side-plunge, velocity smoothness & tipped-plug penalties.
        r_side_plunge = (
            -2.5
            * carry_gate
            * near_sock.float()
            * ((g["radial_err"] > 0.006) & (g["axial_h"] < cd - 0.001)).float()
        )
        # Bounded smooth force penalty: discourages >15 N jamming while preventing 1-substep PhysX spikes from bombing GAE.
        excess_f = torch.clamp(g["contact_norm"] - 15.0, min=0.0)
        r_force_pen = -6.0 * torch.tanh(excess_f / 40.0)
        dq = self.agent.robot.get_qvel()[:, :NUM_ARM_JOINTS]
        r_smooth = -torch.clamp(2e-4 * (dq * dq).sum(dim=-1), max=2.0)
        r_drop = -2.0 * (g["plug_z"][:, 2] < 0.70).float()

        return (
            r_reach + r_approach + r_open_approach + r_side_swipe + r_close + r_grasp + r_lift
            + r_align + r_insert + r_success
            + r_side_plunge + r_force_pen + r_smooth + r_drop
        )

    def compute_normalized_dense_reward(
        self, obs: Any, action: torch.Tensor, info: Dict[str, Any]
    ) -> torch.Tensor:
        return self.compute_dense_reward(obs, action, info) / 50.0
