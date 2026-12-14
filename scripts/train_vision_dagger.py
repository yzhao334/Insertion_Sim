"""Drive-free, disk-memmap-backed GPU DAgger trainer for the Dual-Camera Vision Student."""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from insertion_env import CONNECTOR_SPECS, NUM_ACTIONS, STUDENT_PROPRIO_DIM, register_all
from insertion_env.task_env import _quat_rotate_vec
from insertion_env.vision import ResNetVisionPolicy
from scripts.diagnose_ckpt import BUCKETS, _classify_episode
from scripts.eval_policy import TeacherMLP


class MemmapDAggerBuffer:
    """Fixed-RAM disk-backed circular replay buffer for dual-camera DAgger."""

    def __init__(
        self,
        buf_dir: Path,
        capacity: int,
        wrist_ch: int,
        hist_len: int,
        proprio_dim: int,
        aux_dim: int,
        reset: bool = True,
    ) -> None:
        self.buf_dir = buf_dir
        self.capacity = int(capacity)
        if reset and buf_dir.exists():
            shutil.rmtree(buf_dir)
        buf_dir.mkdir(parents=True, exist_ok=True)
        mode = "r+" if (not reset and (buf_dir / "act.dat").exists()) else "w+"

        self.wrist = np.memmap(buf_dir / "wrist.dat", dtype=np.uint8, mode=mode, shape=(capacity, wrist_ch, 128, 128))
        self.global_cam = np.memmap(buf_dir / "global.dat", dtype=np.uint8, mode=mode, shape=(capacity, 3, 128, 128))
        self.proprio_hist = np.memmap(
            buf_dir / "proprio_hist.dat", dtype=np.float16, mode=mode, shape=(capacity, hist_len, proprio_dim)
        )
        self.act = np.memmap(buf_dir / "act.dat", dtype=np.float32, mode=mode, shape=(capacity, NUM_ACTIONS))
        self.aux = np.memmap(buf_dir / "aux.dat", dtype=np.float32, mode=mode, shape=(capacity, aux_dim))
        self.weight = np.memmap(buf_dir / "weight.dat", dtype=np.float32, mode=mode, shape=(capacity,))
        self.size = 0
        self.cursor = 0

    def append_batch(
        self,
        wrist: np.ndarray,
        global_cam: np.ndarray,
        proprio_hist: np.ndarray,
        act: np.ndarray,
        aux: np.ndarray,
        weight: np.ndarray,
    ) -> None:
        n = int(act.shape[0])
        if n == 0:
            return
        idx = (np.arange(n) + self.cursor) % self.capacity
        self.wrist[idx] = wrist
        self.global_cam[idx] = global_cam
        self.proprio_hist[idx] = proprio_hist
        self.act[idx] = act
        self.aux[idx] = aux
        self.weight[idx] = weight
        self.cursor = int((self.cursor + n) % self.capacity)
        self.size = min(self.capacity, self.size + n)

    def flush(self) -> None:
        for arr in (self.wrist, self.global_cam, self.proprio_hist, self.act, self.aux, self.weight):
            arr.flush()


class MemmapDataset(Dataset):
    """Dataset view over MemmapDAggerBuffer with photometric & torque domain randomization."""

    def __init__(
        self,
        buf: MemmapDAggerBuffer,
        p_mean: torch.Tensor,
        p_std: torch.Tensor,
        augment: bool = True,
    ) -> None:
        self.buf = buf
        self.length = buf.size
        self.p_mean = p_mean.cpu().numpy()
        self.p_std = np.maximum(p_std.cpu().numpy(), 1e-2)
        self.augment = augment

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int):
        w = self.buf.wrist[idx].astype(np.float32) / 255.0
        g = self.buf.global_cam[idx].astype(np.float32) / 255.0
        p_raw = self.buf.proprio_hist[idx].astype(np.float32)
        p = np.clip((p_raw - self.p_mean) / self.p_std, -10.0, 10.0)
        a = self.buf.act[idx].copy()
        aux = self.buf.aux[idx].copy()
        wt = float(self.buf.weight[idx])

        if self.augment:
            gain = float(np.random.uniform(0.85, 1.15))
            contrast = float(np.random.uniform(0.85, 1.15))
            ch_gain = np.random.uniform(0.94, 1.06, size=(3, 1, 1)).astype(np.float32)
            for img_rgb in (w[:3], g):
                m = float(img_rgb.mean())
                img_rgb[:] = np.clip(((img_rgb - m) * contrast + m) * gain * ch_gain, 0.0, 1.0)

            # Randomize motor torque scale & noise for GPU->CPU / sim-to-real transfer.
            tau_scale = np.random.uniform(0.55, 1.45, size=(1, 6)).astype(np.float32)
            p[:, 26:32] = p[:, 26:32] * tau_scale + np.random.normal(0.0, 0.025, size=(p.shape[0], 6)).astype(np.float32)
            p[:, :26] += np.random.normal(0.0, 0.003, size=(p.shape[0], 26)).astype(np.float32)
            p[:, 32:] += np.random.normal(0.0, 0.003, size=(p.shape[0], p.shape[1] - 32)).astype(np.float32)

        return (
            torch.from_numpy(w),
            torch.from_numpy(g),
            torch.from_numpy(p),
            torch.from_numpy(a),
            torch.from_numpy(aux),
            torch.tensor(wt, dtype=torch.float32),
        )


def _extract_images(obs: Dict[str, Any], use_depth: bool) -> Tuple[torch.Tensor, torch.Tensor]:
    w_rgb = obs["sensor_data"]["wrist_cam"]["rgb"].permute(0, 3, 1, 2).float() / 255.0
    if use_depth:
        w_dep = torch.clamp(obs["sensor_data"]["wrist_cam"]["depth"].permute(0, 3, 1, 2).float() / 1000.0, 0.0, 1.0)
        w_in = torch.cat([w_rgb, w_dep], dim=1)
    else:
        w_in = w_rgb
    g_rgb = obs["sensor_data"]["global_cam"]["rgb"].permute(0, 3, 1, 2).float() / 255.0
    return w_in, g_rgb


def _compute_aux_pose(geom: Dict[str, torch.Tensor], device: torch.device) -> torch.Tensor:
    b = geom["plug_q"].shape[0]
    unit_x = torch.tensor([[1.0, 0.0, 0.0]], device=device).expand(b, -1)
    plug_x = _quat_rotate_vec(geom["plug_q"], unit_x)
    sock_x = _quat_rotate_vec(geom["sock_q"], unit_x)
    return torch.cat(
        [
            (geom["sock_entry_p"] - geom["plug_p"]) * 10.0,
            (geom["plug_grasp_p"] - geom["pinch_p"]) * 10.0,
            geom["plug_z"],
            plug_x,
            sock_x,
        ],
        dim=-1,
    )


def _make_env(
    num_envs: int,
    sim_backend: str,
    connector_type: str,
    clearance_mm: float,
    use_depth: bool,
) -> gym.Env:
    sim_hz = 1000 if clearance_mm <= 0.15 else 500
    render_backend = "cuda" if torch.cuda.is_available() else "cpu"
    return gym.make(
        "YamConnectorInsertion-v1",
        num_envs=num_envs,
        obs_mode="rgbd" if use_depth else "rgb",
        control_mode="pd_joint_pos",
        render_mode=None,
        sim_backend=sim_backend,
        render_backend=render_backend,
        connector_type=connector_type,
        clearance_mm=clearance_mm,
        sim_freq=sim_hz,
        lpf_cutoff_range=(0.5, 1.0),
        mixed_reset_prob=0.0,
        hover_reset_prob=0.0,
    )


@torch.no_grad()
def collect_dagger_batch(
    env: gym.Env,
    teacher: TeacherMLP,
    t_mean: torch.Tensor,
    t_std: torch.Tensor,
    student: Optional[ResNetVisionPolicy],
    p_mean: Optional[torch.Tensor],
    p_std: Optional[torch.Tensor],
    hist_len: int,
    beta: float,
    max_steps: int,
    seed: int,
    device: torch.device,
    use_depth: bool,
    filter_success_only: bool = False,
    noise_sigma: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    uw = env.unwrapped
    b = uw.num_envs
    obs, _ = env.reset(seed=seed)

    if student is not None:
        student.eval()
    rng = np.random.default_rng(seed + 17)
    ep_teacher_mask = torch.from_numpy((rng.random(b) < beta)).to(device=device) if student is not None else torch.ones(b, dtype=torch.bool, device=device)
    noise_mask = (torch.arange(b, device=device) >= (b // 2)) & (~ep_teacher_mask)

    prop0 = uw.get_student_proprio().to(device)
    hist_buf = prop0.unsqueeze(1).expand(-1, hist_len, -1).clone()
    seated_streak = torch.zeros(b, dtype=torch.int32, device=device)

    per_step_w: List[torch.Tensor] = []
    per_step_g: List[torch.Tensor] = []
    per_step_p: List[torch.Tensor] = []
    per_step_a: List[torch.Tensor] = []
    per_step_aux: List[torch.Tensor] = []
    per_step_wt: List[torch.Tensor] = []
    per_step_keep: List[torch.Tensor] = []

    for step_idx in range(max_steps):
        w_in, g_rgb = _extract_images(obs, use_depth)
        w_in = w_in.to(device)
        g_rgb = g_rgb.to(device)
        prop = uw.get_student_proprio().to(device)
        if step_idx > 0:
            hist_buf = torch.cat([hist_buf[:, 1:, :], prop.unsqueeze(1)], dim=1)

        s_vec = uw.get_teacher_state().float().to(device)
        t_act = teacher(torch.clamp((s_vec - t_mean) / t_std, -10.0, 10.0))
        geom = uw._compute_geometry()
        aux_pose = _compute_aux_pose(geom, device)

        if student is not None and not bool(ep_teacher_mask.all()):
            assert p_mean is not None and p_std is not None
            p_norm = torch.clamp((hist_buf - p_mean.view(1, 1, -1)) / p_std.view(1, 1, -1), -10.0, 10.0)
            s_act, _ = student(w_in, p_norm, g_rgb)
            if noise_sigma > 0.0:
                s_act = torch.where(
                    noise_mask.unsqueeze(-1),
                    torch.clamp(s_act + noise_sigma * torch.randn_like(s_act), -1.0, 1.0),
                    s_act,
                )
            exec_act = torch.where(ep_teacher_mask.unsqueeze(-1), t_act, s_act)
        else:
            exec_act = t_act

        # Keep pre-step frame unless this env has already stayed seated for >= 25 steps.
        keep_mask = seated_streak < 25
        near_plug = (~geom["is_grasped"]) & (geom["pinch_dist"] < 0.04)
        near_sock = geom["is_grasped"] & (geom["axial_h"] < 0.045)
        wt = torch.where(near_plug | near_sock, torch.full((b,), 1.5, device=device), torch.ones(b, device=device))

        per_step_w.append((w_in * 255.0).clamp(0, 255).to(torch.uint8).cpu())
        per_step_g.append((g_rgb * 255.0).clamp(0, 255).to(torch.uint8).cpu())
        per_step_p.append(hist_buf.to(torch.float16).cpu())
        per_step_a.append(t_act.float().cpu())
        per_step_aux.append(aux_pose.float().cpu())
        per_step_wt.append(wt.float().cpu())
        per_step_keep.append(keep_mask.cpu())

        obs, _, _, _, _ = env.step(exec_act)
        ev = uw.evaluate()
        cur_ok = ev["success"].to(device)
        seated_streak = torch.where(cur_ok, seated_streak + 1, torch.zeros_like(seated_streak))

    ev_final = uw.evaluate()
    final_ok = ev_final["success"].cpu()
    if filter_success_only:
        keep_env = final_ok
    else:
        keep_env = torch.ones(b, dtype=torch.bool)

    w_all = torch.stack(per_step_w, dim=0)
    g_all = torch.stack(per_step_g, dim=0)
    p_all = torch.stack(per_step_p, dim=0)
    a_all = torch.stack(per_step_a, dim=0)
    aux_all = torch.stack(per_step_aux, dim=0)
    wt_all = torch.stack(per_step_wt, dim=0)
    mask_all = torch.stack(per_step_keep, dim=0) & keep_env.unsqueeze(0)

    flat_mask = mask_all.reshape(-1).numpy()
    stats = {
        "succ_rate": float(final_ok.float().mean().item()),
        "kept_envs": int(keep_env.sum().item()),
        "total_envs": int(b),
        "kept_frames": int(flat_mask.sum()),
    }
    return (
        w_all.reshape(-1, *w_all.shape[2:]).numpy()[flat_mask],
        g_all.reshape(-1, *g_all.shape[2:]).numpy()[flat_mask],
        p_all.reshape(-1, *p_all.shape[2:]).numpy()[flat_mask],
        a_all.reshape(-1, a_all.shape[-1]).numpy()[flat_mask],
        aux_all.reshape(-1, aux_all.shape[-1]).numpy()[flat_mask],
        wt_all.reshape(-1).numpy()[flat_mask],
        stats,
    )


@torch.no_grad()
def eval_student(
    env: gym.Env,
    student: ResNetVisionPolicy,
    p_mean: torch.Tensor,
    p_std: torch.Tensor,
    hist_len: int,
    episodes: int,
    max_steps: int,
    seed: int,
    device: torch.device,
    use_depth: bool,
    cavity_depth_mm: float,
    handle_y_mm: float,
) -> Dict[str, Any]:
    uw = env.unwrapped
    b = uw.num_envs
    rounds = max(1, (episodes + b - 1) // b)
    student.eval()

    ep_records: List[Dict[str, Any]] = []
    for r_idx in range(rounds):
        obs, _ = env.reset(seed=seed + r_idx * b)
        prop0 = uw.get_student_proprio().to(device)
        hist_buf = prop0.unsqueeze(1).expand(-1, hist_len, -1).clone()
        min_pinch = torch.full((b,), 9999.0, device=device)
        max_gap = torch.zeros((b,), device=device)
        peak_f = torch.zeros((b,), device=device)

        for s_idx in range(max_steps):
            w_in, g_rgb = _extract_images(obs, use_depth)
            w_in = w_in.to(device)
            g_rgb = g_rgb.to(device)
            prop = uw.get_student_proprio().to(device)
            if s_idx > 0:
                hist_buf = torch.cat([hist_buf[:, 1:, :], prop.unsqueeze(1)], dim=1)
            p_norm = torch.clamp((hist_buf - p_mean.view(1, 1, -1)) / p_std.view(1, 1, -1), -10.0, 10.0)
            act, _ = student(w_in, p_norm, g_rgb)
            obs, _, _, _, _ = env.step(act)
            g = uw._compute_geometry()
            min_pinch = torch.minimum(min_pinch, g["pinch_dist"] * 1000.0)
            max_gap = torch.maximum(max_gap, g["pad_gap"] * 1000.0)
            peak_f = torch.maximum(peak_f, g["contact_norm"])

        g = uw._compute_geometry()
        ev = uw.evaluate()
        for i in range(b):
            if len(ep_records) >= episodes:
                break
            f_suc = bool(ev["success"][i].item())
            f_grp = bool(ev["grasped"][i].item())
            f_kp = float(ev["kp_dist_mm"][i].item())
            f_dep = float(ev["insert_depth_mm"][i].item())
            f_rad = float(g["radial_err"][i].item() * 1000.0)
            f_ax = float(g["axial_h"][i].item() * 1000.0)
            m_pd = float(min_pinch[i].item())
            m_gap = float(max_gap[i].item())
            p_fn = float(peak_f[i].item())
            bucket = _classify_episode(
                mode="full_home",
                final_success=f_suc,
                final_grasped=f_grp,
                final_depth_mm=f_dep,
                final_rad_mm=f_rad,
                final_ax_mm=f_ax,
                min_pinch_mm=m_pd,
                max_pad_gap_mm=m_gap,
                cavity_depth_mm=cavity_depth_mm,
                handle_y_mm=handle_y_mm,
            )
            ep_records.append(
                {
                    "success": f_suc,
                    "grasped": f_grp,
                    "kp_mm": f_kp,
                    "depth_mm": f_dep,
                    "peak_f_n": p_fn,
                    "bucket": bucket,
                }
            )

    bucket_counts = {bk: sum(1 for r in ep_records if r["bucket"] == bk) for bk in BUCKETS}
    val_grasp = float(np.mean([r["grasped"] for r in ep_records]))
    val_succ = float(np.mean([r["success"] for r in ep_records]))
    val_kp = float(np.mean([r["kp_mm"] for r in ep_records]))
    val_depth = float(np.mean([r["depth_mm"] for r in ep_records]))
    val_score = 100.0 * val_succ - val_kp + 0.5 * val_depth
    return {
        "grasp_rate": val_grasp,
        "succ_rate": val_succ,
        "kp_mm": val_kp,
        "depth_mm": val_depth,
        "peak_f_n": float(np.mean([r["peak_f_n"] for r in ep_records])),
        "score": val_score,
        "buckets": bucket_counts,
        "episodes": len(ep_records),
    }


def _update_ema(ema_model: ResNetVisionPolicy, model: ResNetVisionPolicy, decay: float = 0.995) -> None:
    with torch.no_grad():
        for ep, p in zip(ema_model.parameters(), model.parameters()):
            ep.data.mul_(decay).add_(p.data, alpha=1.0 - decay)
        for eb, b in zip(ema_model.buffers(), model.buffers()):
            eb.data.copy_(b.data)


def train_and_eval(args: argparse.Namespace) -> None:
    register_all()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    sim_backend = ("gpu" if torch.cuda.is_available() else "cpu") if args.sim_backend == "auto" else args.sim_backend
    device = torch.device("cuda" if (sim_backend == "gpu" or torch.cuda.is_available()) else "cpu")

    spec = CONNECTOR_SPECS[args.connector]
    eff_clr = spec.default_clearance_mm if args.clearance_mm is None else float(args.clearance_mm)
    wrist_ch = 4 if args.use_wrist_depth else 3
    aux_dim = 15

    args.run_dir.mkdir(parents=True, exist_ok=True)
    buf_dir = args.buf_dir if args.buf_dir is not None else Path(f"/tmp/dagger_buf_{args.run_dir.name}")

    env = _make_env(args.num_envs, sim_backend, args.connector, eff_clr, args.use_wrist_depth)
    print(
        f"Stage-2 DAgger | device={device} | sim_backend={sim_backend} | num_envs={args.num_envs} | "
        f"connector={args.connector} ({eff_clr:.2f}mm) | wrist_ch={wrist_ch} | hist={args.proprio_hist} | "
        f"run_dir={args.run_dir}"
    )

    if args.eval_only:
        assert args.student_ckpt is not None and args.student_ckpt.exists(), f"Missing {args.student_ckpt}"
        s_ck = torch.load(args.student_ckpt, map_location=device)
        model = ResNetVisionPolicy(
            proprio_dim=len(s_ck["proprio_mean"]),
            action_dim=NUM_ACTIONS,
            pretrained=False,
            wrist_in_channels=int(s_ck.get("wrist_in_channels", wrist_ch)),
            use_global_cam=bool(s_ck.get("use_global_cam", True)),
            proprio_history_len=int(s_ck.get("proprio_history_len", args.proprio_hist)),
            aux_dim=int(s_ck.get("aux_dim", aux_dim)),
            wrist_stop_at=str(s_ck.get("wrist_stop_at", "layer2")),
            action_head=str(s_ck.get("action_head", "linear")),
        ).to(device)
        model.load_state_dict(s_ck["model_state_dict"])
        p_mean = s_ck["proprio_mean"].to(device=device, dtype=torch.float32)
        p_std = torch.clamp(s_ck["proprio_std"].to(device=device, dtype=torch.float32), min=1e-2)
        res = eval_student(
            env, model, p_mean, p_std, int(s_ck.get("proprio_history_len", args.proprio_hist)),
            args.eval_episodes, args.max_steps, args.eval_seed, device, args.use_wrist_depth,
            spec.cavity_depth * 1000.0, spec.handle_y * 1000.0,
        )
        env.close()
        nz = ", ".join(f"{k}:{v}" for k, v in res["buckets"].items() if v > 0)
        print(
            f"[EVAL-ONLY x{res['episodes']} seed={args.eval_seed}] grasp={res['grasp_rate']*100:.1f}% | "
            f"succ={res['succ_rate']*100:.1f}% | kp={res['kp_mm']:.2f}mm | dep={res['depth_mm']:.1f}mm | "
            f"F={res['peak_f_n']:.1f}N | [{nz}]"
        )
        return

    assert args.teacher_ckpt.exists(), f"Teacher checkpoint not found: {args.teacher_ckpt}"
    t_ck = torch.load(args.teacher_ckpt, map_location=device)
    teacher = TeacherMLP(
        obs_dim=int(t_ck["obs_dim"]),
        act_dim=int(t_ck["act_dim"]),
        action_head=str(t_ck.get("action_head", "linear")),
    ).to(device)
    teacher.load_state_dict(t_ck["actor_state_dict"])
    teacher.eval()
    t_mean = t_ck["obs_mean"].to(device=device, dtype=torch.float32)
    t_std = torch.clamp(t_ck["obs_std"].to(device=device, dtype=torch.float32), min=1e-2)
    print(f"Loaded Stage-1 Teacher {args.teacher_ckpt} (step={int(t_ck.get('global_step', -1)):,})")

    student = ResNetVisionPolicy(
        proprio_dim=STUDENT_PROPRIO_DIM,
        action_dim=NUM_ACTIONS,
        pretrained=args.pretrained,
        wrist_in_channels=wrist_ch,
        use_global_cam=True,
        proprio_history_len=args.proprio_hist,
        aux_dim=aux_dim,
        wrist_stop_at="layer2",
        action_head="linear",
    ).to(device)
    ema_student = ResNetVisionPolicy(
        proprio_dim=STUDENT_PROPRIO_DIM,
        action_dim=NUM_ACTIONS,
        pretrained=False,
        wrist_in_channels=wrist_ch,
        use_global_cam=True,
        proprio_history_len=args.proprio_hist,
        aux_dim=aux_dim,
        wrist_stop_at="layer2",
        action_head="linear",
    ).to(device)
    ema_student.load_state_dict(student.state_dict())

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    latest_path = args.run_dir / "student_latest.pt"
    best_path = args.run_dir / "student_best.pt"
    metrics_path = args.run_dir / "metrics_student.csv"

    start_round = 0
    best_score = -1e9
    p_mean: Optional[torch.Tensor] = None
    p_std: Optional[torch.Tensor] = None
    buf = MemmapDAggerBuffer(
        buf_dir=buf_dir,
        capacity=args.max_frames,
        wrist_ch=wrist_ch,
        hist_len=args.proprio_hist,
        proprio_dim=STUDENT_PROPRIO_DIM,
        aux_dim=aux_dim,
        reset=not args.resume,
    )

    if args.resume and latest_path.exists():
        ck = torch.load(latest_path, map_location=device)
        student.load_state_dict(ck["raw_state_dict"] if "raw_state_dict" in ck else ck["model_state_dict"])
        ema_student.load_state_dict(ck["model_state_dict"])
        if "optimizer_state_dict" in ck:
            optimizer.load_state_dict(ck["optimizer_state_dict"])
        p_mean = ck["proprio_mean"].to(device=device, dtype=torch.float32)
        p_std = torch.clamp(ck["proprio_std"].to(device=device, dtype=torch.float32), min=1e-2)
        start_round = int(ck.get("round_idx", -1)) + 1
        best_score = float(ck.get("best_score", -1e9))
        buf.size = int(ck.get("buf_size", 0))
        buf.cursor = int(ck.get("buf_cursor", 0))
        print(f"Resumed {latest_path} at round {start_round}, best_score={best_score:.2f}, buf_size={buf.size:,}")

    csv_new = not (args.resume and metrics_path.exists())
    if csv_new:
        with open(metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(
                [
                    "round", "frames", "train_loss", "act_loss", "aux_loss",
                    "val_grasp", "val_succ", "val_kp_mm", "val_depth_mm",
                    "val_score", "buckets", "wall_min",
                ]
            )

    t0 = time.time()
    total_rounds = 1 + args.dagger_rounds
    for rnd in range(start_round, total_rounds):
        if rnd == 0:
            t_succs = []
            for bi in range(args.bc_batches):
                w, g, ph, a, aux, wt, st = collect_dagger_batch(
                    env, teacher, t_mean, t_std, None, None, None,
                    args.proprio_hist, 1.0, args.max_steps, args.seed + bi * 100,
                    device, args.use_wrist_depth, filter_success_only=args.filter_bc,
                )
                buf.append_batch(w, g, ph, a, aux, wt)
                t_succs.append(st["succ_rate"])
                print(
                    f"[R0 BC batch {bi+1}/{args.bc_batches}] teacher_succ={st['succ_rate']*100:.1f}% "
                    f"({st['kept_envs']}/{st['total_envs']} kept), +{st['kept_frames']:,} frames (total={buf.size:,})"
                )
            buf.flush()
            p_sample = buf.proprio_hist[: buf.size, -1, :].astype(np.float32)
            p_mean = torch.from_numpy(p_sample.mean(axis=0)).to(device=device, dtype=torch.float32)
            p_std = torch.clamp(torch.from_numpy(p_sample.std(axis=0)).to(device=device, dtype=torch.float32), min=1e-2)
        else:
            beta = args.dagger_beta
            noise_sigma = args.rollout_noise if rnd <= 3 else 0.0
            for bi in range(args.dagger_batches):
                assert p_mean is not None and p_std is not None
                w, g, ph, a, aux, wt, st = collect_dagger_batch(
                    env, teacher, t_mean, t_std, ema_student, p_mean, p_std,
                    args.proprio_hist, beta, args.max_steps,
                    args.seed + 1000 * rnd + bi * 100,
                    device, args.use_wrist_depth, filter_success_only=False, noise_sigma=noise_sigma,
                )
                buf.append_batch(w, g, ph, a, aux, wt)
                print(
                    f"[R{rnd} DAgger batch {bi+1}/{args.dagger_batches}] student_succ={st['succ_rate']*100:.1f}% "
                    f"(beta={beta:.2f}, noise={noise_sigma:.3f}), +{st['kept_frames']:,} frames (total={buf.size:,})"
                )
            buf.flush()

        assert p_mean is not None and p_std is not None
        ds = MemmapDataset(buf, p_mean, p_std, augment=True)
        dl = DataLoader(
            ds,
            batch_size=min(args.batch_size, max(1, len(ds))),
            shuffle=True,
            drop_last=len(ds) >= args.batch_size,
            num_workers=2 if device.type == "cuda" else 0,
            pin_memory=(device.type == "cuda"),
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, args.epochs_per_round * max(1, len(dl))), eta_min=args.lr * 0.15
        )
        # Reset LR to round peak -> anneal down cleanly each round.
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr

        student.train()
        last_tot, last_act, last_aux = 0.0, 0.0, 0.0
        for ep in range(args.epochs_per_round):
            tot_l, act_l, aux_l, nb = 0.0, 0.0, 0.0, 0
            for wb, gb, pb, ab, auxb, wtb in dl:
                wb = wb.to(device, non_blocking=True)
                gb = gb.to(device, non_blocking=True)
                pb = pb.to(device, non_blocking=True)
                ab = ab.to(device, non_blocking=True)
                auxb = auxb.to(device, non_blocking=True)
                wtb = wtb.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    pa, paux = student(wb, pb, gb)
                    l_act_per = F.smooth_l1_loss(pa, ab, beta=0.1, reduction="none").mean(dim=-1)
                    l_aux_per = F.smooth_l1_loss(paux, auxb, beta=0.1, reduction="none").mean(dim=-1)
                    loss_act = (l_act_per * wtb).mean()
                    loss_aux = (l_aux_per * wtb).mean()
                    loss = loss_act + 0.25 * loss_aux
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                _update_ema(ema_student, student, decay=0.995)

                tot_l += float(loss.item())
                act_l += float(loss_act.item())
                aux_l += float(loss_aux.item())
                nb += 1
            last_tot = tot_l / max(1, nb)
            last_act = act_l / max(1, nb)
            last_aux = aux_l / max(1, nb)

        res = eval_student(
            env, ema_student, p_mean, p_std, args.proprio_hist,
            args.eval_episodes, args.max_steps, args.eval_seed, device, args.use_wrist_depth,
            spec.cavity_depth * 1000.0, spec.handle_y * 1000.0,
        )
        wall_min = (time.time() - t0) / 60.0
        nz = ", ".join(f"{k}:{v}" for k, v in res["buckets"].items() if v > 0)
        print(
            f"==> Round {rnd}/{args.dagger_rounds} | frames={buf.size:,} | loss={last_tot:.4f} (act={last_act:.4f}, aux={last_aux:.4f}) | "
            f"VAL grasp={res['grasp_rate']*100:.1f}% | succ={res['succ_rate']*100:.1f}% | kp={res['kp_mm']:.2f}mm | "
            f"dep={res['depth_mm']:.1f}mm | F={res['peak_f_n']:.1f}N | [{nz}] | wall={wall_min:.1f}m"
        )

        payload = {
            "model_state_dict": ema_student.state_dict(),
            "raw_state_dict": student.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "proprio_mean": p_mean.cpu(),
            "proprio_std": p_std.cpu(),
            "wrist_in_channels": wrist_ch,
            "use_global_cam": True,
            "proprio_history_len": args.proprio_hist,
            "aux_dim": aux_dim,
            "wrist_stop_at": "layer2",
            "action_head": "linear",
            "connector_type": args.connector,
            "clearance_mm": eff_clr,
            "round_idx": rnd,
            "best_score": max(best_score, res["score"]),
            "val_succ": res["succ_rate"],
            "val_kp_mm": res["kp_mm"],
            "val_depth_mm": res["depth_mm"],
            "buf_size": buf.size,
            "buf_cursor": buf.cursor,
        }
        torch.save(payload, latest_path)
        if res["score"] > best_score:
            best_score = res["score"]
            torch.save(payload, best_path)
            print(f"    -> New best saved: {best_path} (score={best_score:.2f}, succ={res['succ_rate']*100:.1f}%)")

        with open(metrics_path, "a", newline="") as f:
            csv.writer(f).writerow(
                [
                    rnd, buf.size, f"{last_tot:.5f}", f"{last_act:.5f}", f"{last_aux:.5f}",
                    f"{res['grasp_rate']:.4f}", f"{res['succ_rate']:.4f}",
                    f"{res['kp_mm']:.3f}", f"{res['depth_mm']:.2f}", f"{res['score']:.2f}",
                    nz, f"{wall_min:.2f}",
                ]
            )

    env.close()
    print(f"Finished Stage-2 DAgger. Best checkpoint: {best_path} (best_score={best_score:.2f})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher-ckpt", type=Path, default=Path("pretrained/yam_rj45_teacher_s5_best.pt"))
    parser.add_argument("--student-ckpt", type=Path, default=None)
    parser.add_argument("--run-dir", type=Path, default=Path("checkpoints/yam_rj45_vision_student_v1"))
    parser.add_argument("--buf-dir", type=Path, default=None)
    parser.add_argument("--connector", choices=tuple(CONNECTOR_SPECS.keys()), default="rj45")
    parser.add_argument("--clearance-mm", type=float, default=None)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--bc-batches", type=int, default=5)
    parser.add_argument("--dagger-rounds", type=int, default=8)
    parser.add_argument("--dagger-batches", type=int, default=2)
    parser.add_argument("--dagger-beta", type=float, default=0.0)
    parser.add_argument("--rollout-noise", type=float, default=0.015)
    parser.add_argument("--max-steps", type=int, default=350)
    parser.add_argument("--max-frames", type=int, default=120_000)
    parser.add_argument("--epochs-per-round", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--proprio-hist", type=int, default=8)
    parser.add_argument("--use-wrist-depth", action="store_true")
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--filter-bc", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sim-backend", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--eval-episodes", type=int, default=32)
    parser.add_argument("--eval-seed", type=int, default=5000)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    train_and_eval(args)


if __name__ == "__main__":
    main()
