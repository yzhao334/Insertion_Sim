"""Closed-loop Jacobian IK pick-and-insert baseline inside ManiSkill3 with 0.5-1.0 Hz LPF."""

from __future__ import annotations

import argparse
import ctypes
import math
import sys
from pathlib import Path
from typing import List, Tuple

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from insertion_env import (
    ARM_DELTA_SCALE,
    CONNECTOR_SPECS,
    CTRL_DT,
    GRIPPER_CLOSED,
    GRIPPER_OPEN,
    NUM_ACTIONS,
    register_all,
)
from insertion_env.config import Q_ARM_HOME, Q_ARM_MAX, Q_ARM_MIN


def _has_vulkan() -> bool:
    try:
        ctypes.CDLL("libvulkan.so.1")
        return True
    except OSError:
        return False


def _quat_wxyz_to_mat(q_wxyz: np.ndarray) -> np.ndarray:
    return Rotation.from_quat([q_wxyz[1], q_wxyz[2], q_wxyz[3], q_wxyz[0]]).as_matrix()


def _desired_pinch_mat(body_mat: np.ndarray) -> np.ndarray:
    """Map object [x, y, z] -> pinch_site [finger_slide, ortho, approach=-z]."""
    return np.column_stack([body_mat[:, 1], body_mat[:, 0], -body_mat[:, 2]])


def solve_pinch_ik_sapien(
    robot,
    pinch_link,
    q_seed: np.ndarray,
    target_pos: np.ndarray,
    target_mat: np.ndarray,
    n_iters: int = 24,
) -> np.ndarray:
    """Analytical geometric Jacobian IK using SAPIEN articulation kinematics."""
    # Use finite-difference Jacobian over the 6 arm joints on current robot kinematic chain?
    # Better: SAPIEN exposes get_pinch_jacobian or articulation.get_jacobian; compute cleanly via finite diffs
    # on a lightweight SciPy/URDF FK or SAPIEN link poses? Even cleaner: use SAPIEN's built-in CPU
    # kinematics via robot.get_jacobian or simple numerical FK from URDF!
    # Wait: SAPIEN PhysicalArticulation exposes compute_cartesian_velocity / get_link_jacobian on CPU,
    # or we build a fast 6-DOF URDF FK in NumPy once and solve IK in <0.2ms without mutating sim!
    raise NotImplementedError("Use UrdfPinchIK class below")


class UrdfPinchIK:
    """Fast self-contained 6-DOF NumPy/SciPy Jacobian IK for YAM Pro pinch_site."""

    def __init__(self, urdf_path: Path) -> None:
        import xml.etree.ElementTree as ET

        root = ET.parse(urdf_path).getroot()
        j_map = {}
        for jnt in root.findall("joint"):
            j_map[jnt.get("name")] = jnt

        self.chain: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
        # Walk joint1..joint6 + link_6_to_pinch_site
        for jname in [f"joint{i}" for i in range(1, 7)] + ["link_6_to_pinch_site"]:
            jnt = j_map[jname]
            orig = jnt.find("origin")
            xyz = np.array([float(x) for x in orig.get("xyz", "0 0 0").split()]) if orig is not None else np.zeros(3)
            rpy = np.array([float(x) for x in orig.get("rpy", "0 0 0").split()]) if orig is not None else np.zeros(3)
            R0 = Rotation.from_euler("xyz", rpy, degrees=False).as_matrix()
            ax_el = jnt.find("axis")
            axis = np.array([float(x) for x in ax_el.get("xyz", "0 0 1").split()]) if ax_el is not None else np.array([0.0, 0.0, 1.0])
            self.chain.append((jnt.get("type", "fixed"), xyz, R0, axis))

    def fk(self, q: np.ndarray, base_z: float = 0.001) -> Tuple[np.ndarray, np.ndarray, List[Tuple[np.ndarray, np.ndarray]]]:
        p = np.array([0.0, 0.0, base_z], dtype=np.float64)
        R = np.eye(3, dtype=np.float64)
        joints_info = []
        idx = 0
        for jtype, xyz, R0, axis in self.chain:
            p = p + R @ xyz
            R = R @ R0
            if jtype == "revolute":
                joints_info.append((p.copy(), R @ axis))
                R = R @ Rotation.from_rotvec(float(q[idx]) * axis).as_matrix()
                idx += 1
        return p, R, joints_info

    def solve(self, q_seed: np.ndarray, target_pos: np.ndarray, target_mat: np.ndarray, n_iters: int = 24) -> np.ndarray:
        q = np.asarray(q_seed, dtype=np.float64).copy()
        for _ in range(n_iters):
            p, R, jinfo = self.fk(q)
            e_pos = target_pos - p
            e_rot = 0.5 * (
                np.cross(R[:, 0], target_mat[:, 0])
                + np.cross(R[:, 1], target_mat[:, 1])
                + np.cross(R[:, 2], target_mat[:, 2])
            )
            err = np.concatenate([e_pos, 0.45 * e_rot])
            if np.linalg.norm(e_pos) < 2e-4 and np.linalg.norm(e_rot) < 2e-3:
                break
            J = np.zeros((6, 6), dtype=np.float64)
            for j, (pj, ax_w) in enumerate(jinfo):
                J[:3, j] = np.cross(ax_w, p - pj)
                J[3:, j] = 0.45 * ax_w
            dq = np.linalg.solve(J.T @ J + 5e-4 * np.eye(6), J.T @ err)
            q = np.clip(q + 0.65 * dq, Q_ARM_MIN.astype(np.float64), Q_ARM_MAX.astype(np.float64))
        return q.astype(np.float32)


def compose_video_frame(
    main_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    global_rgb: np.ndarray,
    hud_text: str,
    highlight: bool = False,
) -> np.ndarray:
    """Compose a 704x384 (divisible by 16) 3-camera frame for libx264 MP4/GIF export."""
    canvas = Image.new("RGB", (704, 384), (18, 20, 24))
    canvas.paste(Image.fromarray(main_rgb).resize((512, 384), Image.Resampling.BILINEAR), (0, 0))
    canvas.paste(Image.fromarray(wrist_rgb).resize((192, 192), Image.Resampling.BILINEAR), (512, 0))
    canvas.paste(Image.fromarray(global_rgb).resize((192, 192), Image.Resampling.BILINEAR), (512, 192))
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([0, 0, 512, 26], fill=(16, 20, 26))
    draw.text((8, 6), hud_text, fill=(90, 245, 140) if highlight else (235, 240, 245))
    draw.rectangle([512, 0, 704, 18], fill=(16, 20, 26))
    draw.text((518, 3), "WRIST CAM (D405)", fill=(220, 230, 240))
    draw.rectangle([512, 192, 704, 210], fill=(16, 20, 26))
    draw.text((518, 195), "GLOBAL CAM", fill=(220, 230, 240))
    return np.asarray(canvas)


def q_to_norm_action(q_goal: np.ndarray, q_arm_now: np.ndarray, grip_target: float) -> np.ndarray:
    arm_act = np.clip((q_goal - q_arm_now) / ARM_DELTA_SCALE, -1.0, 1.0)
    grip_t = float(np.clip((grip_target - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED), 0.0, 1.0))
    grip_act = float(np.clip(2.0 * grip_t - 1.0, -1.0, 1.0))
    return np.concatenate([arm_act, [grip_act]]).astype(np.float32)


def run_demo(
    connector_type: str = "rj45",
    clearance_mm: float | None = None,
    lpf_cutoff_hz: float = 1.0,
    seed: int = 0,
    record_path: Path | None = None,
    record_gif_path: Path | None = None,
    misalign_mm: float = 0.0,
    random_insert: bool = False,
    seeds: List[int] | None = None,
    post_success_sec: float = 1.0,
) -> Tuple[bool, float, float, float]:
    register_all()
    want_render = (record_path is not None) or (record_gif_path is not None)
    if want_render and not _has_vulkan():
        raise RuntimeError(
            "Video recording requires Vulkan (libvulkan.so.1). "
            "Run `sudo apt install -y libvulkan1 mesa-vulkan-drivers` locally or record on Colab."
        )

    seed_list = list(seeds) if seeds else [int(seed)]
    spec = CONNECTOR_SPECS[connector_type]
    eff_clr = clearance_mm if clearance_mm is not None else spec.default_clearance_mm
    sim_hz = 1000 if eff_clr <= 0.15 else 500
    env = gym.make(
        "YamConnectorInsertion-v1",
        num_envs=1,
        obs_mode="rgbd" if want_render else "state",
        control_mode="pd_joint_pos",
        render_mode="rgb_array" if want_render else None,
        sim_backend="cpu",
        render_backend=("cuda" if torch.cuda.is_available() else "cpu") if want_render else "none",
        connector_type=connector_type,
        clearance_mm=clearance_mm,
        sim_freq=sim_hz,
        lpf_cutoff_range=(lpf_cutoff_hz, lpf_cutoff_hz),
        mixed_reset_prob=0.0,
        socket_yaw_deg=25.0,
        socket_xy_range=0.035,
    )
    uw = env.unwrapped
    ik = UrdfPinchIK(REPO_ROOT / "assets" / "yam_pro" / "yam_linear_4310.urdf")

    tau = 1.0 / (2.0 * math.pi * max(lpf_cutoff_hz, 0.25))
    time_scale = max(1.0, tau / 0.16)
    fail_mode = bool(random_insert or misalign_mm > 0.0)
    max_steps = int(round((16.0 * time_scale) / CTRL_DT))
    post_succ_limit = max(1, int(round(post_success_sec * 50)))

    frames: List[np.ndarray] = []
    ep_results: List[Tuple[bool, float, float, float]] = []
    for ep_idx, ep_seed in enumerate(seed_list):
        obs, _ = env.reset(seed=ep_seed)

        plug_p0 = uw.plug.pose.p[0].cpu().numpy()
        plug_R0 = _quat_wxyz_to_mat(uw.plug.pose.q[0].cpu().numpy())
        plug_gpos0 = plug_p0 + spec.grasp_z * plug_R0[:, 2]
        R_pick = _desired_pinch_mat(plug_R0)

        sock_p0 = uw.socket.pose.p[0].cpu().numpy()
        sock_R0 = _quat_wxyz_to_mat(uw.socket.pose.q[0].cpu().numpy())
        sock_z = sock_R0[:, 2]
        sock_floor = sock_p0 + spec.socket_floor_z * sock_z
        R_sock_pinch = _desired_pinch_mat(sock_R0)

        rng_fail = np.random.default_rng(ep_seed + 1009)
        fail_offset = np.zeros(3, dtype=np.float64)
        R_insert_pinch = R_sock_pinch
        if random_insert:
            r_off = float(rng_fail.uniform(0.0030, 0.0050))
            ang = float(rng_fail.uniform(0.0, 2.0 * math.pi))
            fail_offset = r_off * (math.cos(ang) * sock_R0[:, 0] + math.sin(ang) * sock_R0[:, 1])
            yaw_err = float(rng_fail.choice([-1.0, 1.0]) * math.radians(rng_fail.uniform(18.0, 28.0)))
            R_insert_pinch = _desired_pinch_mat(sock_R0 @ Rotation.from_euler("z", yaw_err).as_matrix())
        elif misalign_mm > 0.0:
            d_m = float(misalign_mm) * 1e-3
            fail_offset = d_m * (0.8 * sock_R0[:, 0] + 0.6 * sock_R0[:, 1])
        insert_dither = np.zeros(3, dtype=np.float64)

        phase = "APPROACH_PLUG"
        phase_t = 0.0
        pos_trim = np.zeros(3, dtype=np.float64)
        insert_ax_cmd = spec.cavity_depth + 0.008

        peak_force_n = 0.0
        final_kp_mm = 999.0
        final_depth_mm = 0.0
        inserted_ok = False
        ever_seated_rec = False
        post_succ_steps = 0

        for step_idx in range(max_steps):
            q_arm_now = uw.agent.robot.get_qpos()[0, :6].cpu().numpy()
            pinch_p = uw.agent.pinch_pose.p[0].cpu().numpy()
            plug_p = uw.plug.pose.p[0].cpu().numpy()

            rel_f = plug_p - sock_floor
            ax_now = float(np.dot(rel_f, sock_z))
            rad_now = float(np.linalg.norm(rel_f - ax_now * sock_z))

            if phase == "APPROACH_PLUG":
                tp = plug_gpos0 + np.array([0.0, 0.0, 0.065])
                tR = R_pick
                gc = GRIPPER_OPEN
                if np.linalg.norm(pinch_p - tp) < 0.012 or phase_t > 2.0 * time_scale:
                    phase, phase_t = "DESCEND_PLUG", 0.0
            elif phase == "DESCEND_PLUG":
                tp = plug_gpos0
                tR = R_pick
                gc = GRIPPER_OPEN
                if np.linalg.norm(pinch_p - tp) < 0.006 or phase_t > 2.2 * time_scale:
                    phase, phase_t = "CLOSE_GRIPPER", 0.0
            elif phase == "CLOSE_GRIPPER":
                tp = plug_gpos0
                tR = R_pick
                gc = GRIPPER_CLOSED
                if phase_t > 1.2 * time_scale:
                    phase, phase_t = "LIFT_PLUG", 0.0
            elif phase == "LIFT_PLUG":
                tp = plug_gpos0 + np.array([0.0, 0.0, 0.085])
                tR = R_pick
                gc = GRIPPER_CLOSED
                if plug_p[2] > 0.055 or phase_t > 2.0 * time_scale:
                    phase, phase_t = "ALIGN_SOCKET", 0.0
                    pos_trim[:] = 0.0
            elif phase == "ALIGN_SOCKET":
                des_plug = sock_floor + (spec.cavity_depth + 0.008) * sock_z + fail_offset
                tp = des_plug + spec.grasp_z * sock_z
                tR = R_insert_pinch
                gc = GRIPPER_CLOSED
                if rad_now < 0.015 and phase_t > 0.3 * time_scale:
                    pos_trim = np.clip(pos_trim + 0.05 * (des_plug - plug_p), -0.025, 0.025)
                rad_tol = 0.0020 if fail_mode else min(0.0008, max(0.00004, 0.6 * uw.clearance_mm * 1e-3))
                err_xy = float(np.linalg.norm(des_plug - plug_p))
                ready = (err_xy < rad_tol) if fail_mode else (rad_now < rad_tol and abs(ax_now - (spec.cavity_depth + 0.008)) < 0.005)
                if (ready and phase_t > 1.2 * time_scale) or phase_t > 4.2 * time_scale:
                    phase, phase_t = "INSERT_SOCKET", 0.0
                    insert_ax_cmd = max(spec.cavity_depth + 0.003, ax_now)
                    insert_dither[:] = 0.0
                    if fail_mode:
                        pos_trim[:] = 0.0
            elif phase == "INSERT_SOCKET":
                feed_rate = (0.010 if uw.clearance_mm <= 0.15 else 0.015) / time_scale
                insert_ax_cmd = max(-0.003, insert_ax_cmd - feed_rate * CTRL_DT)
                if random_insert:
                    step_j = rng_fail.normal(0.0, 0.00025, size=2)
                    insert_dither = np.clip(
                        insert_dither + step_j[0] * sock_R0[:, 0] + step_j[1] * sock_R0[:, 1],
                        -0.0015,
                        0.0015,
                    )
                des_plug = sock_floor + insert_ax_cmd * sock_z + fail_offset + insert_dither
                tp = des_plug + spec.grasp_z * sock_z
                tR = R_insert_pinch
                gc = GRIPPER_CLOSED
                if fail_mode:
                    pos_trim[:] = 0.0
                elif ax_now > spec.cavity_depth - 0.001 or (uw.clearance_mm <= 0.15 and ax_now > 0.002):
                    lat_err = (sock_floor + ax_now * sock_z) - plug_p
                    gain = 0.025 if ax_now <= spec.cavity_depth - 0.001 else 0.03
                    pos_trim = np.clip(pos_trim + gain * lat_err, -0.025, 0.025)
                else:
                    ax_err = insert_ax_cmd - ax_now
                    pos_trim = np.clip(pos_trim + 0.02 * ax_err * sock_z, -0.025, 0.025)
                if (not fail_mode and ax_now < 0.002 and phase_t > 1.0 * time_scale) or phase_t > 3.5 * time_scale:
                    phase, phase_t = "RELEASE", 0.0
            elif phase == "RELEASE":
                tp = sock_floor + spec.grasp_z * sock_z + fail_offset
                tR = R_insert_pinch
                gc = GRIPPER_OPEN
                if phase_t > 0.8 * time_scale:
                    phase, phase_t = "RETRACT", 0.0
            else:
                tp = sock_floor + (spec.grasp_z + 0.065) * sock_z + fail_offset
                tR = R_insert_pinch
                gc = GRIPPER_OPEN
                pos_trim[:] = 0.0

            q_goal = ik.solve(q_arm_now, tp + pos_trim, tR)
            act = q_to_norm_action(q_goal, q_arm_now, gc)
            obs, rew, term, trunc, info = env.step(torch.from_numpy(act).unsqueeze(0))
            phase_t += CTRL_DT

            ev = uw.evaluate()
            final_kp_mm = float(ev["kp_dist_mm"][0])
            final_depth_mm = float(ev["insert_depth_mm"][0])
            f_n = float(ev["contact_force_n"][0])
            peak_force_n = max(peak_force_n, f_n)
            if bool(ev["success"][0]):
                inserted_ok = True
                ever_seated_rec = True
            if ever_seated_rec:
                post_succ_steps += 1

            if want_render and (step_idx % 2 == 0) and post_succ_steps <= post_succ_limit:
                main_rgb = env.render()[0].cpu().numpy()
                w_rgb = obs["sensor_data"]["wrist_cam"]["rgb"][0].cpu().numpy()
                g_rgb = obs["sensor_data"]["global_cam"]["rgb"][0].cpu().numpy()
                ep_prefix = f"Ep {ep_idx+1}/{len(seed_list)} | " if len(seed_list) > 1 else ""
                hud = (
                    f"{ep_prefix}No-RL IK | {connector_type.upper()} {eff_clr:.2f}mm | LPF={lpf_cutoff_hz:.2f}Hz | "
                    f"kp={final_kp_mm:4.1f}mm | F={f_n:4.1f}N | {'SEATED' if inserted_ok else phase}"
                )
                frames.append(compose_video_frame(main_rgb, w_rgb, g_rgb, hud, highlight=inserted_ok))

            if phase == "RETRACT" and phase_t > 0.6 * time_scale:
                break

        print(
            f"Demo ({connector_type}, clear={uw.clearance_mm:.2f}mm, LPF={lpf_cutoff_hz:.2f}Hz, seed={ep_seed}): "
            f"success={inserted_ok}, kp_err={final_kp_mm:.2f} mm, depth={final_depth_mm:.1f}/{spec.cavity_depth*1000:.1f} mm, "
            f"peak_F={peak_force_n:.1f} N"
        )
        ep_results.append((inserted_ok, final_kp_mm, final_depth_mm, peak_force_n))

    env.close()

    if record_path and frames:
        record_path.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(str(record_path), fps=25, codec="libx264", pixelformat="yuv420p") as w:
            for fr in frames:
                w.append_data(fr)
        print(f"Saved MP4 {record_path}")
    if record_gif_path and frames:
        record_gif_path.parent.mkdir(parents=True, exist_ok=True)
        max_bytes = 5 * 1024 * 1024
        attempts = [
            (2, 80, (480, 262)),
            (3, 120, (480, 262)),
            (4, 160, (480, 262)),
            (5, 200, (480, 262)),
            (4, 160, (400, 218)),
            (5, 200, (400, 218)),
            (6, 240, (384, 210)),
        ]
        for stride, dur_ms, size_wh in attempts:
            pil_f = [
                Image.fromarray(fr).resize(size_wh, Image.Resampling.BILINEAR).quantize(colors=96)
                for fr in frames[::stride]
            ]
            pil_f[0].save(
                record_gif_path,
                save_all=True,
                append_images=pil_f[1:],
                duration=dur_ms,
                loop=0,
                optimize=True,
            )
            if record_gif_path.stat().st_size <= max_bytes:
                break
        print(f"Saved GIF {record_gif_path} ({record_gif_path.stat().st_size / (1024 * 1024):.2f} MB)")

    return (
        all(r[0] for r in ep_results),
        float(np.mean([r[1] for r in ep_results])),
        float(np.mean([r[2] for r in ep_results])),
        float(np.mean([r[3] for r in ep_results])),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connector", choices=tuple(CONNECTOR_SPECS.keys()), default="rj45")
    parser.add_argument("--clearance-mm", type=float, default=None)
    parser.add_argument("--lpf-cutoff", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=str, default=None, help="Optional comma-separated explicit episode seeds for multi-episode recording.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--post-success-sec", type=float, default=1.0)
    parser.add_argument("--record", type=Path, default=None)
    parser.add_argument("--record-gif", type=Path, default=None)
    parser.add_argument("--misalign-mm", type=float, default=0.0, help="Intentional XY misalignment (mm) to inspect rim collision/blocking")
    parser.add_argument("--random-insert", action="store_true", help="Apply random XY+yaw insertion misalignment to inspect socket collision blocking")
    args = parser.parse_args()

    seed_list = [int(s.strip()) for s in args.seeds.split(",") if s.strip()] if args.seeds else [args.seed + i for i in range(args.episodes)]
    ok, _, _, _ = run_demo(
        connector_type=args.connector,
        clearance_mm=args.clearance_mm,
        lpf_cutoff_hz=args.lpf_cutoff,
        seed=args.seed,
        record_path=args.record,
        record_gif_path=args.record_gif,
        misalign_mm=args.misalign_mm,
        random_insert=args.random_insert,
        seeds=seed_list,
        post_success_sec=args.post_success_sec,
    )
    if not ok and not args.random_insert and args.misalign_mm <= 0.0 and not (args.record or args.record_gif):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
