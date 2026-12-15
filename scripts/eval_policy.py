"""Evaluate Stage-1 Teacher (.pt), Stage-2 Vision Student (.pt), scripted, or zero policies."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import gymnasium as gym
import imageio.v2 as imageio
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from insertion_env import CONNECTOR_SPECS, NUM_ACTIONS, TEACHER_STATE_DIM, register_all
from insertion_env.vision import VisionStudentWrapper
from scripts.demo_insertion import _has_vulkan, compose_video_frame, run_demo


class TeacherMLP(nn.Module):
    """Actor MLP matching CleanRL PPO Stage-1 Teacher checkpoint."""

    def __init__(
        self,
        obs_dim: int = TEACHER_STATE_DIM,
        act_dim: int = NUM_ACTIONS,
        action_head: str = "tanh",
    ) -> None:
        super().__init__()
        self.action_head = action_head
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.SiLU(),
            nn.Linear(128, act_dim),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        out = self.net(obs)
        if self.action_head == "linear":
            return torch.clamp(out, -1.0, 1.0)
        return torch.tanh(out)

    def load_state_dict(self, state_dict, strict: bool = True, assign: bool = False):
        if state_dict and not any(k.startswith("net.") for k in state_dict):
            state_dict = {f"net.{k}": v for k, v in state_dict.items()}
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


def _save_gif(frames: List[np.ndarray], record_gif: Path, max_bytes: int = 5 * 1024 * 1024) -> None:
    """Save compact quantized GIF (falling back to sparser/smaller frames if needed for size)."""
    record_gif.parent.mkdir(parents=True, exist_ok=True)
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
            record_gif,
            save_all=True,
            append_images=pil_f[1:],
            duration=dur_ms,
            loop=0,
            optimize=True,
        )
        if record_gif.stat().st_size <= max_bytes:
            break
    print(f"Saved GIF {record_gif} ({record_gif.stat().st_size / (1024 * 1024):.2f} MB)")


def evaluate(
    policy_arg: str,
    connector_type: str,
    clearance_mm: Optional[float],
    lpf_cutoff: Optional[float],
    episodes: int,
    seed: Optional[int],
    record: Optional[Path],
    record_gif: Optional[Path] = None,
    record_episodes: int = 1,
    max_steps: int = 350,
    pre_grasped: bool = False,
    sim_backend: str = "cpu",
    seeds: Optional[str] = None,
    post_success_sec: float = 1.0,
) -> None:
    register_all()
    if sim_backend == "gpu" and not torch.cuda.is_available():
        sim_backend = "cpu"
    eval_device = "cuda" if (sim_backend == "gpu" and torch.cuda.is_available()) else "cpu"
    base_seed = int(np.random.SeedSequence().entropy % (2**31 - 1000)) if (seed is None or seed < 0) else int(seed)
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()] if seeds else [base_seed + i for i in range(episodes)]
    episodes = len(seed_list)
    eff_clr = clearance_mm if clearance_mm is not None else CONNECTOR_SPECS[connector_type].default_clearance_mm
    sim_hz = 1000 if eff_clr <= 0.15 else 500
    lpf_range = (0.5, 1.0) if lpf_cutoff is None else (float(lpf_cutoff), float(lpf_cutoff))
    print(f"Using seeds={seed_list} | sim_backend={sim_backend} | sim_freq={sim_hz} Hz | clearance={eff_clr:.2f} mm | lpf_range={lpf_range}")
    if policy_arg == "scripted":
        succ = 0
        kps: List[float] = []
        demo_lpf = 0.75 if lpf_cutoff is None else float(lpf_cutoff)
        for ep in range(episodes):
            ok, kp_mm, depth_mm, peak_f = run_demo(
                connector_type=connector_type,
                clearance_mm=clearance_mm,
                lpf_cutoff_hz=demo_lpf,
                seed=base_seed + ep,
                record_path=record if ep == 0 else None,
                record_gif_path=record_gif if ep == 0 else None,
            )
            succ += int(ok)
            kps.append(kp_mm)
        print(f"Summary (scripted): success_rate={succ}/{episodes} ({100.0*succ/episodes:.1f}%), mean_kp_err={np.mean(kps):.2f} mm")
        return

    is_vision = False
    teacher = None
    obs_mean = None
    obs_std = None
    student = None

    if policy_arg in ("zero", "random"):
        pass
    else:
        ckpt = torch.load(policy_arg, map_location=eval_device)
        if "model_state_dict" in ckpt and "proprio_mean" in ckpt:
            is_vision = True
            student = VisionStudentWrapper(policy_arg, device=eval_device)
        else:
            teacher = TeacherMLP(
                obs_dim=int(ckpt.get("obs_dim", TEACHER_STATE_DIM)),
                act_dim=int(ckpt.get("act_dim", NUM_ACTIONS)),
                action_head=str(ckpt.get("action_head", "tanh")),
            ).to(eval_device)
            teacher.load_state_dict(ckpt["actor_state_dict"])
            teacher.eval()
            obs_mean = torch.as_tensor(ckpt["obs_mean"], dtype=torch.float32, device=eval_device)
            obs_std = torch.clamp(torch.as_tensor(ckpt["obs_std"], dtype=torch.float32, device=eval_device), min=1e-2)
            mask_force = bool(ckpt.get("mask_actor_contact_force", False))

    want_vis = is_vision or (record is not None) or (record_gif is not None)
    want_depth = is_vision and student is not None and student.wrist_in_channels == 4
    if want_vis and not _has_vulkan():
        raise RuntimeError(
            "Vision/video evaluation requires Vulkan (libvulkan.so.1). "
            "Install `sudo apt install -y libvulkan1 mesa-vulkan-drivers`."
        )

    obs_mode = "rgbd" if want_depth else ("rgb" if want_vis else "state")
    env = gym.make(
        "YamConnectorInsertion-v1",
        num_envs=1,
        obs_mode=obs_mode,
        control_mode="pd_joint_pos",
        render_mode="rgb_array" if (record is not None or record_gif is not None) else None,
        sim_backend=sim_backend,
        render_backend=("cuda" if torch.cuda.is_available() else "cpu") if want_vis else "none",
        connector_type=connector_type,
        clearance_mm=clearance_mm,
        sim_freq=sim_hz,
        lpf_cutoff_range=lpf_range,
        mixed_reset_prob=1.0 if pre_grasped else 0.0,
    )
    uw = env.unwrapped
    rng = np.random.default_rng(base_seed)
    policy_label = (
        policy_arg
        if policy_arg in ("zero", "random")
        else ("Vision Student" if is_vision else "RL Teacher")
    )

    succ = 0
    kps: List[float] = []
    peak_fs: List[float] = []
    f100s: List[float] = []
    post_succ_limit = max(1, int(round(post_success_sec * 50)))
    frames: List[np.ndarray] = []
    for ep in range(episodes):
        obs, _ = env.reset(seed=seed_list[ep])
        if student is not None:
            student.reset()
        ep_lpf = float(uw.lpf.cutoff_hz[0])
        ep_ok = False
        ever_ok = False
        ep_kp = 999.0
        ep_depth = 0.0
        peak_f = 0.0
        step_forces: List[float] = []
        ever_seated_rec = False
        post_succ_steps = 0
        rec_this_ep = (record is not None or record_gif is not None) and (ep < record_episodes)
        for step_idx in range(max_steps):
            if policy_arg == "zero":
                act = torch.zeros((1, NUM_ACTIONS), dtype=torch.float32, device=eval_device)
            elif policy_arg == "random":
                act = torch.from_numpy(rng.uniform(-0.25, 0.25, size=(1, NUM_ACTIONS)).astype(np.float32)).to(eval_device)
            elif is_vision:
                assert student is not None
                w_rgb = obs["sensor_data"]["wrist_cam"]["rgb"].permute(0, 3, 1, 2).float() / 255.0
                if student.wrist_in_channels == 4:
                    w_dep = torch.clamp(obs["sensor_data"]["wrist_cam"]["depth"].permute(0, 3, 1, 2).float() / 1000.0, 0.0, 1.0)
                    w_in = torch.cat([w_rgb, w_dep], dim=1)
                else:
                    w_in = w_rgb
                g_rgb = obs["sensor_data"]["global_cam"]["rgb"].permute(0, 3, 1, 2).float() / 255.0
                prop = uw.get_student_proprio()
                act = student(w_in, prop, g_rgb)
            else:
                assert teacher is not None and obs_mean is not None and obs_std is not None
                with torch.no_grad():
                    state_vec = uw.get_teacher_state().float().to(eval_device)
                    sn = torch.clamp((state_vec - obs_mean) / obs_std, -10.0, 10.0)
                    if mask_force:
                        sn[..., -3:] = 0.0
                    act = teacher(sn)

            obs, _, _, _, _ = env.step(act)
            ev = uw.evaluate()
            ep_kp = float(ev["kp_dist_mm"][0])
            ep_depth = float(ev["insert_depth_mm"][0])
            f_n = float(ev["contact_force_n"][0])
            peak_f = max(peak_f, f_n)
            step_forces.append(f_n)
            cur_ok = bool(ev["success"][0])
            ep_ok = cur_ok
            if cur_ok:
                ever_ok = True
                ever_seated_rec = True
            if ever_seated_rec:
                post_succ_steps += 1
            if rec_this_ep and (step_idx % 2 == 0) and post_succ_steps <= post_succ_limit:
                main_rgb = env.render()[0].cpu().numpy()
                w_rgb_np = obs["sensor_data"]["wrist_cam"]["rgb"][0].cpu().numpy()
                g_rgb_np = obs["sensor_data"]["global_cam"]["rgb"][0].cpu().numpy()
                ep_prefix = f"Ep {ep+1}/{record_episodes} | " if record_episodes > 1 else ""
                hud = (
                    f"{ep_prefix}{connector_type.upper()} {eff_clr:.2f}mm | LPF={ep_lpf:.2f}Hz | "
                    f"kp={ep_kp:4.1f}mm | F={f_n:4.1f}N | {'SEATED' if cur_ok else policy_label}"
                )
                frames.append(compose_video_frame(main_rgb, w_rgb_np, g_rgb_np, hud, highlight=cur_ok))
        if len(step_forces) >= 5:
            f_arr = np.asarray(step_forces, dtype=np.float32)
            f_100ms = float(np.convolve(f_arr, np.ones(5, dtype=np.float32) / 5.0, mode="valid").max())
        elif step_forces:
            f_100ms = float(np.mean(step_forces))
        else:
            f_100ms = 0.0
        succ += int(ep_ok)
        kps.append(ep_kp)
        peak_fs.append(peak_f)
        f100s.append(f_100ms)
        print(
            f"Episode {ep+1}/{episodes}: success={ep_ok} (ever={ever_ok}), LPF={ep_lpf:.2f} Hz, "
            f"kp_dist={ep_kp:.2f} mm, depth={ep_depth:.1f} mm, peak_F={peak_f:.1f} N, F_100ms={f_100ms:.1f} N"
        )

    env.close()
    if record is not None and frames:
        record.parent.mkdir(parents=True, exist_ok=True)
        with imageio.get_writer(str(record), fps=25, codec="libx264", pixelformat="yuv420p") as w:
            for fr in frames:
                w.append_data(fr)
        print(f"Saved MP4 {record}")
    if record_gif is not None and frames:
        _save_gif(frames, record_gif)
    print(
        f"Summary ({policy_arg}): success_rate={succ}/{episodes} ({100.0*succ/episodes:.1f}%), "
        f"mean_kp_err={np.mean(kps):.2f} mm, mean_peak_F={np.mean(peak_fs):.1f} N, mean_F_100ms={np.mean(f100s):.1f} N"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=str, default="scripted")
    parser.add_argument("--connector", choices=tuple(CONNECTOR_SPECS.keys()), default="rj45")
    parser.add_argument("--clearance-mm", type=float, default=None)
    parser.add_argument(
        "--lpf-cutoff",
        type=float,
        default=None,
        help="Fixed LPF cutoff in Hz; omit to randomize (0.5, 1.0) Hz per episode (training parity).",
    )
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Base RNG seed for reproducible rollouts; omit (or pass -1) for a fresh random seed each run.",
    )
    parser.add_argument("--record", type=Path, default=None)
    parser.add_argument("--record-gif", type=Path, default=None)
    parser.add_argument("--record-episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=350)
    parser.add_argument(
        "--pre-grasped",
        action="store_true",
        help="Start episodes pre-grasped above the socket (Stage-1 curriculum mode).",
    )
    parser.add_argument("--sim-backend", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--seeds", type=str, default=None, help="Optional comma-separated explicit episode seeds.")
    parser.add_argument("--post-success-sec", type=float, default=1.0, help="Seconds to keep recording each episode after first reaching success.")
    args = parser.parse_args()

    evaluate(
        policy_arg=args.policy,
        connector_type=args.connector,
        clearance_mm=args.clearance_mm,
        lpf_cutoff=args.lpf_cutoff,
        episodes=args.episodes,
        seed=args.seed,
        record=args.record,
        record_gif=args.record_gif,
        record_episodes=args.record_episodes,
        max_steps=args.max_steps,
        pre_grasped=args.pre_grasped,
        sim_backend=args.sim_backend,
        seeds=args.seeds,
        post_success_sec=args.post_success_sec,
    )


if __name__ == "__main__":
    main()
