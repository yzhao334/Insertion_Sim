"""Verify ManiSkill3 YAM Pro env, 0.5-1.0 Hz LPF, sub-mm contact seating, and ResNet student."""

from __future__ import annotations

import ctypes
import math
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from insertion_env import (
    CONNECTOR_SPECS,
    CTRL_DT,
    NUM_ACTIONS,
    STUDENT_PROPRIO_DIM,
    TEACHER_STATE_DIM,
    LowPassFilterNP,
    LowPassFilterTorch,
    register_all,
)
from insertion_env.vision import ResNetVisionPolicy


def _has_vulkan() -> bool:
    try:
        ctypes.CDLL("libvulkan.so.1")
        return True
    except OSError:
        return False


def verify_lpf() -> None:
    for fc in (0.5, 1.0):
        lpf_np = LowPassFilterNP(cutoff_hz=fc, dt=CTRL_DT, dim=1)
        lpf_t = LowPassFilterTorch(num_envs=2, dim=1, dt=CTRL_DT)
        lpf_np.reset(np.array([0.0], dtype=np.float32))
        lpf_t.reset(
            torch.tensor([0, 1]),
            torch.zeros((2, 1)),
            torch.tensor([fc, fc]),
        )
        tau = 1.0 / (2.0 * math.pi * fc)
        t_63 = None
        for step in range(1, int(4.0 / CTRL_DT)):
            y_np = float(lpf_np.step(np.array([1.0], dtype=np.float32))[0])
            y_t = float(lpf_t.step(torch.ones((2, 1)))[0, 0])
            assert abs(y_np - y_t) < 1e-6, f"NP vs Torch LPF mismatch: {y_np} vs {y_t}"
            if t_63 is None and y_np >= 1.0 - math.exp(-1.0):
                t_63 = step * CTRL_DT
        assert t_63 is not None and abs(t_63 - tau) / tau < 0.06
        print(f"[PASS] LPF {fc:.1f} Hz (NumPy == Torch): tau={tau:.4f}s, t63={t_63:.4f}s")


def verify_vision_policy() -> None:
    glob = torch.rand(2, 3, 128, 128)
    prop = torch.randn(2, STUDENT_PROPRIO_DIM)
    for w_ch in (3, 4):
        net = ResNetVisionPolicy(
            proprio_dim=STUDENT_PROPRIO_DIM,
            action_dim=NUM_ACTIONS,
            pretrained=False,
            wrist_in_channels=w_ch,
            use_global_cam=True,
        )
        wrist = torch.rand(2, w_ch, 128, 128)
        act, aux = net(wrist, prop, glob)
        assert act.shape == (2, NUM_ACTIONS) and aux.shape == (2, 6)
        assert torch.all(act >= -1.0) and torch.all(act <= 1.0)
    print("[PASS] ResNetVisionPolicy forward OK (wrist 3-ch RGB & 4-ch RGB-D): act=(2, 7), aux_pose=(2, 6)")


def verify_maniskill_envs() -> None:
    register_all()
    from mani_skill.utils.structs.pose import Pose

    for cname, spec in CONNECTOR_SPECS.items():
        env = gym.make(
            "YamConnectorInsertion-v1",
            num_envs=1,
            obs_mode="state",
            control_mode="pd_joint_pos",
            render_mode=None,
            sim_backend="cpu",
            render_backend="none",
            connector_type=cname,
            clearance_mm=spec.default_clearance_mm,
            lpf_cutoff_range=(0.5, 1.0),
        )
        obs, _ = env.reset(seed=0)
        uw = env.unwrapped
        assert obs.shape[-1] == TEACHER_STATE_DIM, f"Expected obs dim {TEACHER_STATE_DIM}, got {obs.shape}"
        assert torch.allclose(obs.float(), uw.get_teacher_state(), atol=1e-5), "get_teacher_state() parity mismatch"

        # Verify home pinch_site kinematics match reference YAM model (~[0.267, 0.0, 0.292]).
        pinch_p = uw.agent.pinch_pose.p[0].cpu().numpy()
        assert abs(pinch_p[0] - 0.2674) < 0.015 and abs(pinch_p[2] - 0.2928) < 0.015, f"pinch_p={pinch_p}"

        # Step zero actions smoothly through LPF.
        for _ in range(10):
            obs, rew, term, trunc, info = env.step(torch.zeros((1, NUM_ACTIONS)))
            assert torch.all(torch.isfinite(obs)) and torch.isfinite(rew)

        # Test tight sub-mm cavity seating + pairwise contact forces!
        sock_p = uw.socket.pose.p.clone()
        sock_q = uw.socket.pose.q.clone()
        from insertion_env.task_env import _quat_rotate_vec
        sock_z = _quat_rotate_vec(sock_q, torch.tensor([[0.0, 0.0, 1.0]], device=uw.device))
        # Place plug 3 mm above socket floor inside cavity and let settle under gravity.
        uw.plug.set_pose(
            Pose.create_from_pq(p=sock_p + (spec.socket_floor_z + 0.003) * sock_z, q=sock_q)
        )
        uw.plug.set_linear_velocity(torch.zeros((1, 3), device=uw.device))
        uw.plug.set_angular_velocity(torch.zeros((1, 3), device=uw.device))
        for _ in range(25):
            env.step(torch.zeros((1, NUM_ACTIONS)))
        ev = uw.evaluate()
        kp_mm = float(ev["kp_dist_mm"][0])
        depth_mm = float(ev["insert_depth_mm"][0])
        f_n = float(ev["contact_force_n"][0])
        assert bool(ev["success"][0]) and kp_mm < 2.5, (
            f"{cname} ({spec.default_clearance_mm}mm) failed seating: kp={kp_mm:.2f}mm, depth={depth_mm:.1f}mm"
        )
        print(
            f"[PASS] ManiSkill3 {cname:5s} ({spec.default_clearance_mm:.2f} mm): "
            f"kp_err={kp_mm:.2f} mm, depth={depth_mm:.1f}/{spec.cavity_depth*1000:.1f} mm, "
            f"contact_F={f_n:.2f} N, pinch={pinch_p.round(3)}"
        )
        env.close()

    if _has_vulkan():
        from PIL import Image, ImageDraw

        rb_render = "cuda" if torch.cuda.is_available() else "cpu"
        env_v = gym.make(
            "YamConnectorInsertion-v1",
            num_envs=1,
            obs_mode="rgbd",
            control_mode="pd_joint_pos",
            render_mode="rgb_array",
            sim_backend="cpu",
            render_backend=rb_render,
            connector_type="rj45",
        )
        obs_v, _ = env_v.reset(seed=0)
        main_rgb = env_v.render()[0].cpu().numpy()
        w_rgb = obs_v["sensor_data"]["wrist_cam"]["rgb"][0].cpu().numpy()
        w_dep = obs_v["sensor_data"]["wrist_cam"]["depth"][0].cpu().numpy().squeeze(-1)
        g_rgb = obs_v["sensor_data"]["global_cam"]["rgb"][0].cpu().numpy()
        assert main_rgb.max() > main_rgb.min(), "render_cam produced blank frame"
        assert w_rgb.max() > w_rgb.min(), "wrist_cam RGB produced blank frame"
        assert g_rgb.max() > g_rgb.min(), "global_cam RGB produced blank frame"
        assert w_dep.max() > 0, "wrist_cam depth is empty"

        # False-color visualization of wrist depth clipped to [50, 500] mm.
        dep_norm = np.clip((w_dep.astype(np.float32) - 50.0) / 450.0, 0.0, 1.0)
        dep_u8 = np.stack(
            [
                (255.0 * (1.0 - dep_norm)).astype(np.uint8),
                (255.0 * (1.0 - np.abs(dep_norm - 0.5) * 2.0)).astype(np.uint8),
                (255.0 * dep_norm).astype(np.uint8),
            ],
            axis=-1,
        )

        # Save 2x2 diagnostic camera snapshot.
        tile_w, tile_h = 384, 288
        snap = Image.new("RGB", (tile_w * 2, tile_h * 2), (18, 20, 24))
        tiles = [
            (0, 0, main_rgb, "render_cam (512x384)"),
            (tile_w, 0, g_rgb, "global_cam (128x128)"),
            (0, tile_h, w_rgb, "wrist_cam D405 RGB (128x128)"),
            (tile_w, tile_h, dep_u8, f"wrist_cam Depth ({int(w_dep.min())}-{int(w_dep.max())} mm)"),
        ]
        draw = ImageDraw.Draw(snap)
        for ox, oy, arr, label in tiles:
            tile_img = Image.fromarray(arr).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
            snap.paste(tile_img, (ox, oy))
            draw.rectangle([ox, oy, ox + tile_w, oy + 22], fill=(16, 20, 26))
            draw.text((ox + 8, oy + 5), label, fill=(235, 240, 245))

        out_png = REPO_ROOT / "outputs" / "sapien_cameras.png"
        out_png.parent.mkdir(parents=True, exist_ok=True)
        snap.save(out_png)
        print(
            f"[PASS] Vulkan RGBD check: render_cam={main_rgb.shape}, wrist_cam={w_rgb.shape}, "
            f"global_cam={g_rgb.shape}, saved {out_png}"
        )
        env_v.close()
    else:
        print(
            "[INFO] Local Vulkan (libvulkan.so.1) not installed: state/physics tests passed; "
            "install `sudo apt install -y libvulkan1 mesa-vulkan-drivers` for local camera rendering/MP4s "
            "(Colab GPU already has Vulkan enabled)."
        )


def main() -> None:
    verify_lpf()
    verify_vision_policy()
    verify_maniskill_envs()


if __name__ == "__main__":
    main()
