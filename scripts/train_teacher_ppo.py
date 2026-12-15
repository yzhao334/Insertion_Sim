"""Standalone CLI Stage-1 Teacher PPO trainer for closed-loop Colab / local runs."""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import sys
import time
from pathlib import Path
from typing import List, Optional, Sequence

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mani_skill.vector.wrappers.gymnasium import ManiSkillVectorEnv
from torch.distributions.normal import Normal

from insertion_env import CONNECTOR_SPECS, NUM_ACTIONS, TEACHER_STATE_DIM, register_all


class RunningNorm:
    """Online mean/variance normalizer with clamped std floor for Teacher state."""

    def __init__(self, dim: int, device: torch.device) -> None:
        self.mean = torch.zeros(dim, device=device)
        self.var = torch.ones(dim, device=device)
        self.count = 1e-4

    def update(self, x: torch.Tensor) -> None:
        b_mean = x.mean(dim=0)
        b_var = x.var(dim=0, unbiased=False)
        b_cnt = x.shape[0]
        delta = b_mean - self.mean
        tot = self.count + b_cnt
        self.mean = self.mean + delta * (b_cnt / tot)
        m_a = self.var * self.count
        m_b = b_var * b_cnt
        self.var = (m_a + m_b + delta.pow(2) * (self.count * b_cnt / tot)) / tot
        self.count = tot

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        std = torch.clamp(torch.sqrt(self.var + 1e-6), min=1e-2)
        return torch.clamp((x - self.mean) / std, -10.0, 10.0)


def _layer_init(layer: nn.Linear, std: float = math.sqrt(2.0)) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, 0.0)
    return layer


class PPOAgent(nn.Module):
    """Split actor-critic MLP matching TeacherMLP inference checkpoints."""

    def __init__(
        self,
        obs_dim: int = TEACHER_STATE_DIM,
        act_dim: int = NUM_ACTIONS,
        mask_actor_contact_force: bool = False,
    ) -> None:
        super().__init__()
        self.mask_actor_contact_force = mask_actor_contact_force
        self.actor_net = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, 256)),
            nn.SiLU(),
            _layer_init(nn.Linear(256, 256)),
            nn.SiLU(),
            _layer_init(nn.Linear(256, 128)),
            nn.SiLU(),
            _layer_init(nn.Linear(128, act_dim), std=0.01),
        )
        self.critic = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, 256)),
            nn.SiLU(),
            _layer_init(nn.Linear(256, 256)),
            nn.SiLU(),
            _layer_init(nn.Linear(256, 128)),
            nn.SiLU(),
            _layer_init(nn.Linear(128, 1), std=1.0),
        )
        self.log_std = nn.Parameter(torch.full((1, act_dim), -0.9))

    def get_action_and_value(self, x: torch.Tensor, action: Optional[torch.Tensor] = None):
        actor_in = x
        if self.mask_actor_contact_force:
            actor_in = x.clone()
            actor_in[..., -3:] = 0.0
        mean = self.actor_net(actor_in)
        std = torch.exp(torch.clamp(self.log_std, -3.0, 0.2)).expand_as(mean)
        dist = Normal(mean, std)
        if action is None:
            action = dist.sample()
        logprob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return action, logprob, entropy, self.critic(x).squeeze(-1), mean


def _parse_csv_floats(raw: str) -> List[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def _snapshot_code(run_dir: Path) -> None:
    snap_dir = run_dir / "code_snapshot"
    snap_dir.mkdir(parents=True, exist_ok=True)
    for rel in ("insertion_env/config.py", "insertion_env/task_env.py", "scripts/train_teacher_ppo.py"):
        src = ROOT / rel
        if src.exists():
            shutil.copy2(src, snap_dir / src.name)


def train(
    run_name: str,
    run_dir: Optional[Path],
    connector_type: str,
    clearances: Sequence[float],
    pre_probs: Sequence[float],
    hover_probs: Sequence[float],
    stage_fracs: Sequence[float],
    total_steps: int,
    num_envs: Optional[int],
    num_steps: int,
    minibatch_size: Optional[int],
    log_every: int,
    max_updates: int,
    sim_backend: str,
    mask_actor_contact_force: bool = False,
    init_from: Optional[Path] = None,
) -> None:
    if not (len(clearances) == len(pre_probs) == len(hover_probs) == len(stage_fracs)):
        raise ValueError("clearances, pre_probs, hover_probs, and stage_fracs must have equal length.")

    register_all()
    if sim_backend == "auto":
        sim_backend = "gpu" if torch.cuda.is_available() else "cpu"
    device = torch.device("cuda" if (sim_backend == "gpu" and torch.cuda.is_available()) else "cpu")

    if num_envs is None:
        if sim_backend == "cpu":
            num_envs = 1
        elif torch.cuda.is_available():
            gpu_mem_mb = torch.cuda.get_device_properties(0).total_memory // (1024 * 1024)
            num_envs = 2048 if gpu_mem_mb >= 20_000 else 1024
        else:
            num_envs = 1

    if run_dir is None:
        run_dir = ROOT / "checkpoints" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    _snapshot_code(run_dir)

    metrics_csv = run_dir / "metrics.csv"
    ckpt_latest = run_dir / "teacher_latest.pt"
    ckpt_best = run_dir / "teacher_best.pt"
    print(f"Device: {device} | sim_backend={sim_backend} | NUM_ENVS={num_envs} | Run dir: {run_dir}")

    actor_lr = 1e-4 if (init_from is not None and not ckpt_latest.exists()) else 3e-4
    actor_lr_min, actor_lr_max = 2.5e-5, 1e-3
    critic_lr_start, critic_lr_end = 5e-4, 1e-4
    agent = PPOAgent(mask_actor_contact_force=mask_actor_contact_force).to(device)
    actor_opt = torch.optim.Adam([*agent.actor_net.parameters(), agent.log_std], lr=actor_lr, eps=1e-5)
    critic_opt = torch.optim.Adam(agent.critic.parameters(), lr=critic_lr_start, eps=1e-5)
    obs_norm = RunningNorm(TEACHER_STATE_DIM, device)

    global_step = 0
    stage_step_resume = 0
    best_eval_score = -1e9
    start_stage = 0

    if ckpt_latest.exists():
        ck = torch.load(ckpt_latest, map_location=device)
        agent.actor_net.load_state_dict(ck["actor_state_dict"])
        agent.critic.load_state_dict(ck["critic_state_dict"])
        agent.log_std.data.copy_(ck["log_std"])
        if "actor_opt_state_dict" in ck and "critic_opt_state_dict" in ck:
            actor_opt.load_state_dict(ck["actor_opt_state_dict"])
            critic_opt.load_state_dict(ck["critic_opt_state_dict"])
        elif "optimizer_state_dict" in ck:
            print("Legacy single-optimizer checkpoint detected; initializing fresh split optimizers.")
        obs_norm.mean.copy_(ck["obs_mean"])
        obs_norm.var.copy_(ck["obs_std"].pow(2))
        obs_norm.count = float(ck.get("obs_count", 10000.0))
        global_step = int(ck["global_step"])
        stage_step_resume = int(ck.get("stage_step", 0))
        actor_lr = float(ck.get("actor_lr", actor_lr))
        best_eval_score = float(ck.get("best_eval_score", -1e9))
        start_stage = int(ck.get("stage_idx", 0))
        print(
            f"Auto-resumed at global_step={global_step:,}, stage={start_stage}, "
            f"stage_step={stage_step_resume:,}, actor_lr={actor_lr:.2e}, best_score={best_eval_score:.2f}"
        )
    elif init_from is not None:
        if not init_from.exists():
            raise FileNotFoundError(f"--init-from checkpoint not found: {init_from}")
        ik = torch.load(init_from, map_location=device)
        agent.actor_net.load_state_dict(ik["actor_state_dict"])
        if "critic_state_dict" in ik:
            agent.critic.load_state_dict(ik["critic_state_dict"])
        if "log_std" in ik:
            agent.log_std.data.copy_(ik["log_std"])
        agent.log_std.data.clamp_(min=-1.6)
        obs_norm.mean.copy_(ik["obs_mean"])
        obs_norm.var.copy_(ik["obs_std"].pow(2))
        obs_norm.count = float(ik.get("obs_count", 10000.0))
        print(
            f"Warm-started PPO from {init_from} (mask_actor_contact_force={mask_actor_contact_force}, "
            f"actor_lr={actor_lr:.2e}, log_std_min={float(agent.log_std.min()):.2f})"
        )

    if not metrics_csv.exists():
        with metrics_csv.open("w", newline="") as f:
            csv.writer(f).writerow([
                "step", "stage", "clearance_mm", "ep_reward", "grasp_rate",
                "depth_mm", "kp_dist_mm", "success_rate", "approx_kl",
                "v_loss", "v_mean", "act_std", "wall_s",
            ])

    batch_size = num_envs * num_steps
    mb_size = minibatch_size if minibatch_size is not None else (
        max(256, batch_size // 24) if batch_size >= 256 else max(32, batch_size // 4)
    )
    mb_size = min(mb_size, batch_size)
    update_epochs = 5
    gamma, gae_lambda = 0.985, 0.95
    ent_coef, clip_coef = 0.0008, 0.2
    actor_max_grad_norm, critic_max_grad_norm = 0.5, 1.0
    desired_kl = 0.015
    hard_kl_cap = 0.035
    v_min, v_max = -10.0, 260.0
    lpf_cutoff_range = (0.5, 1.0)
    advance_succ_thresh = 0.85
    min_stage_steps_for_advance = 2_500_000

    stage_budgets: List[int] = [max(batch_size, int(round(total_steps * frac))) for frac in stage_fracs]

    t_train0 = time.time()
    updates_in_run = 0

    for stage_idx in range(start_stage, len(clearances)):
        clear_mm = clearances[stage_idx]
        mix_prob = pre_probs[stage_idx]
        hover_prob = hover_probs[stage_idx]
        stage_budget = stage_budgets[stage_idx]
        stage_step = stage_step_resume if stage_idx == start_stage else 0
        if stage_step >= stage_budget:
            continue
        is_polish_stage = (stage_idx == len(clearances) - 1) and (clear_mm <= 0.15)
        stage_ent_coef = 0.0001 if is_polish_stage else (0.0003 if clear_mm <= 0.15 else ent_coef)
        stage_desired_kl = 0.010 if is_polish_stage else desired_kl

        if global_step > 0 and stage_idx > start_stage:
            prev_clear_mm = clearances[stage_idx - 1]
            if clear_mm < prev_clear_mm - 1e-6:
                actor_opt.state.clear()
                agent.log_std.data.clamp_(min=-1.5)
                actor_lr = max(actor_lr, 1.2e-4)
                print(
                    f"Stage transition -> S{stage_idx+1} ({prev_clear_mm:.2f}->{clear_mm:.2f}mm): "
                    f"cleared actor momentum, floored log_std >= -1.5, actor_lr={actor_lr:.2e}"
                )
            else:
                if is_polish_stage:
                    actor_lr = min(actor_lr, 8e-5)
                print(
                    f"Stage transition -> S{stage_idx+1} (same clearance {clear_mm:.2f}mm): "
                    f"preserved actor momentum & log_std, actor_lr={actor_lr:.2e}, "
                    f"ent_coef={stage_ent_coef:.4f}, desired_kl={stage_desired_kl:.3f}"
                )

        sim_hz = 1000 if clear_mm <= 0.15 else 500
        env = ManiSkillVectorEnv(
            gym.make(
                "YamConnectorInsertion-v1",
                num_envs=num_envs,
                obs_mode="state",
                control_mode="pd_joint_pos",
                render_mode=None,
                sim_backend=sim_backend,
                render_backend="none",
                connector_type=connector_type,
                clearance_mm=clear_mm,
                mixed_reset_prob=mix_prob,
                hover_reset_prob=hover_prob,
                sim_freq=sim_hz,
                lpf_cutoff_range=lpf_cutoff_range,
            ),
            auto_reset=True,
            ignore_terminations=True,
            record_metrics=True,
        )
        next_obs, _ = env.reset(seed=stage_idx)
        next_obs = next_obs.float()
        # Stagger episode clocks across parallel envs so every rollout batch spans all task phases.
        max_ep_steps = int(getattr(env.unwrapped, "_max_episode_steps", 350))
        if num_envs > 1:
            env.unwrapped._elapsed_steps[:] = torch.randint(
                0, max_ep_steps, (num_envs,), device=device, dtype=env.unwrapped._elapsed_steps.dtype
            )
        next_done = torch.zeros(num_envs, device=device)

        obs_buf = torch.zeros((num_steps, num_envs, TEACHER_STATE_DIM), device=device)
        act_buf = torch.zeros((num_steps, num_envs, NUM_ACTIONS), device=device)
        logp_buf = torch.zeros((num_steps, num_envs), device=device)
        rew_buf = torch.zeros((num_steps, num_envs), device=device)
        done_buf = torch.zeros((num_steps, num_envs), device=device)
        val_buf = torch.zeros((num_steps, num_envs), device=device)

        num_updates = max(1, (stage_budget - stage_step) // batch_size)
        ep_acc = {"rew": 0.0, "grasp": 0.0, "depth": 0.0, "kp": 0.0, "succ": 0.0, "cnt": 0}
        rew_win_sum, rew_win_steps = 0.0, 0
        stage_best_path = run_dir / f"teacher_s{stage_idx+1}_best.pt"
        stage_best_score = -1e9
        if stage_idx == start_stage and stage_best_path.exists():
            sb_ck = torch.load(stage_best_path, map_location="cpu")
            if int(sb_ck.get("stage_idx", -1)) == stage_idx:
                stage_best_score = float(sb_ck.get("stage_best_score", sb_ck.get("best_eval_score", -1e9)))
        consec_high_succ = 0
        stage_steps_this_session = 0
        print(
            f"=== Stage {stage_idx+1}/{len(clearances)}: clearance={clear_mm:.2f} mm, "
            f"pre={mix_prob:.2f}, hover={hover_prob:.2f}, home={1.0 - mix_prob - hover_prob:.2f}, "
            f"sim={sim_hz} Hz, updates={num_updates}, batch={batch_size:,} (mb={mb_size:,}) ==="
        )

        stop_now = False
        for upd in range(1, num_updates + 1):
            frac = min(1.0, global_step / max(1, total_steps))
            critic_lr = critic_lr_start - (critic_lr_start - critic_lr_end) * frac
            for pg in actor_opt.param_groups:
                pg["lr"] = actor_lr
            for pg in critic_opt.param_groups:
                pg["lr"] = critic_lr

            for step in range(num_steps):
                global_step += num_envs
                stage_step += num_envs
                stage_steps_this_session += num_envs
                next_obs = torch.nan_to_num(next_obs, nan=0.0, posinf=0.0, neginf=0.0)
                valid_obs = next_obs.abs().max(dim=-1).values < 20.0
                if valid_obs.any():
                    obs_norm.update(next_obs[valid_obs])
                n_obs = obs_norm.normalize(next_obs)
                obs_buf[step] = n_obs
                done_buf[step] = next_done
                with torch.no_grad():
                    action, logprob, _, value, _ = agent.get_action_and_value(n_obs)
                    val_buf[step] = value
                act_buf[step] = action
                logp_buf[step] = logprob
                next_obs, reward, term, trunc, info = env.step(torch.clamp(action, -1.0, 1.0))
                next_obs = torch.nan_to_num(next_obs.float(), nan=0.0, posinf=0.0, neginf=0.0)
                rew_step = torch.nan_to_num(reward.float(), nan=0.0, posinf=4.0, neginf=-1.0).clamp(-2.0, 4.0)
                rew_win_sum += float(rew_step.mean().item())
                rew_win_steps += 1
                done_flag = term | trunc
                if done_flag.any() and "final_observation" in info:
                    trunc_mask = trunc.bool() & (~term.bool())
                    if trunc_mask.any():
                        with torch.no_grad():
                            f_obs = torch.nan_to_num(info["final_observation"].float(), nan=0.0, posinf=0.0, neginf=0.0)
                            f_val = torch.clamp(
                                agent.critic(obs_norm.normalize(f_obs[trunc_mask])).squeeze(-1),
                                v_min,
                                v_max,
                            )
                        rew_step[trunc_mask] += gamma * f_val
                # Ignore initial artificially shortened episodes during first max_ep_steps of staggered startup.
                if (
                    stage_steps_this_session >= max_ep_steps * num_envs
                    and done_flag.any()
                    and "final_info" in info
                ):
                    fi = info["final_info"]
                    mask = info.get("_final_info", done_flag).bool()
                    n_done = int(mask.sum().item())
                    if n_done > 0:
                        ep_r = (
                            float(fi["episode"]["reward"][mask].float().sum().item())
                            if "episode" in fi
                            else (rew_win_sum / max(1, rew_win_steps)) * n_done
                        )
                        ep_acc["rew"] += ep_r
                        ep_acc["grasp"] += float(fi["grasped"][mask].float().sum().item())
                        ep_acc["depth"] += float(fi["insert_depth_mm"][mask].float().sum().item())
                        ep_acc["kp"] += float(fi["kp_dist_mm"][mask].float().sum().item())
                        ep_acc["succ"] += float(fi["success"][mask].float().sum().item())
                        ep_acc["cnt"] += n_done
                rew_buf[step] = rew_step
                next_done = done_flag.float()

            with torch.no_grad():
                next_value = torch.clamp(agent.critic(obs_norm.normalize(next_obs)).squeeze(-1), v_min, v_max)
                adv = torch.zeros_like(rew_buf)
                lastgaelam = 0.0
                for t in reversed(range(num_steps)):
                    nonterm = 1.0 - (next_done if t == num_steps - 1 else done_buf[t + 1])
                    nextval = next_value if t == num_steps - 1 else val_buf[t + 1]
                    delta = rew_buf[t] + gamma * nextval * nonterm - val_buf[t]
                    adv[t] = lastgaelam = delta + gamma * gae_lambda * nonterm * lastgaelam
                ret = torch.clamp(adv + val_buf, v_min, v_max)

            b_obs = obs_buf.reshape(-1, TEACHER_STATE_DIM)
            b_act = act_buf.reshape(-1, NUM_ACTIONS)
            b_logp = logp_buf.reshape(-1)
            b_adv = torch.clamp(torch.nan_to_num(adv.reshape(-1), nan=0.0, posinf=50.0, neginf=-50.0), -50.0, 50.0)
            b_ret = torch.nan_to_num(ret.reshape(-1), nan=0.0, posinf=v_max, neginf=v_min)
            b_inds = np.arange(batch_size)

            kl_sum, kl_cnt, last_vloss = 0.0, 0, 0.0
            actor_frozen = False
            for _ in range(update_epochs):
                np.random.shuffle(b_inds)
                for start in range(0, batch_size, mb_size):
                    mb = b_inds[start : start + mb_size]
                    _, newlogp, ent, newval, mean_act = agent.get_action_and_value(b_obs[mb], b_act[mb])
                    logratio = newlogp - b_logp[mb]
                    ratio = logratio.exp()
                    with torch.no_grad():
                        approx_kl = float(((ratio - 1.0) - logratio).mean().item())
                    kl_sum += approx_kl
                    kl_cnt += 1

                    # Critic ALWAYS updates even if actor hits hard KL cap.
                    v_loss = F.smooth_l1_loss(newval, b_ret[mb], beta=5.0)
                    if torch.isfinite(v_loss):
                        last_vloss = float(v_loss.item())
                        critic_opt.zero_grad()
                        v_loss.backward()
                        nn.utils.clip_grad_norm_(agent.critic.parameters(), critic_max_grad_norm)
                        critic_opt.step()

                    if not actor_frozen:
                        if (not math.isfinite(approx_kl)) or approx_kl > hard_kl_cap:
                            actor_frozen = True
                        else:
                            mb_adv = (b_adv[mb] - b_adv[mb].mean()) / (b_adv[mb].std() + 1e-8)
                            bound_pen = 0.01 * F.relu(mean_act.abs() - 1.0).pow(2).mean()
                            pg_loss = (
                                torch.max(
                                    -mb_adv * ratio,
                                    -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef),
                                ).mean()
                                - stage_ent_coef * ent.mean()
                                + bound_pen
                            )
                            if torch.isfinite(pg_loss):
                                actor_opt.zero_grad()
                                pg_loss.backward()
                                nn.utils.clip_grad_norm_([*agent.actor_net.parameters(), agent.log_std], actor_max_grad_norm)
                                actor_opt.step()

            mean_kl = kl_sum / max(1, kl_cnt)
            if mean_kl > stage_desired_kl * 2.0 or actor_frozen:
                actor_lr = max(actor_lr_min, actor_lr / 1.5)
            elif mean_kl < stage_desired_kl * 0.5:
                actor_lr = min(actor_lr_max, actor_lr * 1.2)

            updates_in_run += 1
            hit_max = max_updates > 0 and updates_in_run >= max_updates
            if upd % log_every == 0 or upd == num_updates or hit_max:
                has_ep_metrics = ep_acc["cnt"] > 0
                if has_ep_metrics:
                    c = ep_acc["cnt"]
                    mean_rew = ep_acc["rew"] / c
                    grasp_rate = ep_acc["grasp"] / c
                    depth_mm = ep_acc["depth"] / c
                    kp_mm = ep_acc["kp"] / c
                    succ_rate = ep_acc["succ"] / c
                    ep_acc = {"rew": 0.0, "grasp": 0.0, "depth": 0.0, "kp": 0.0, "succ": 0.0, "cnt": 0}
                else:
                    mean_rew = rew_win_sum / max(1, rew_win_steps)
                    ev = env.unwrapped.evaluate()
                    succ_rate = float(ev["success"].float().mean().item())
                    grasp_rate = float(ev["grasped"].float().mean().item())
                    depth_mm = float(ev["insert_depth_mm"].mean().item())
                    kp_mm = float(ev["kp_dist_mm"].mean().item())
                rew_win_sum, rew_win_steps = 0.0, 0
                act_std = float(torch.exp(torch.clamp(agent.log_std, -3.0, 0.2)).mean().item())
                v_mean = float(val_buf.mean().item())
                wall_s = time.time() - t_train0
                print(
                    f"step={global_step:>10,d} | S{stage_idx+1} {clear_mm:.2f}mm | rew={mean_rew:6.2f} | "
                    f"grasp={grasp_rate*100:4.1f}% | depth={depth_mm:4.1f}mm | kp={kp_mm:5.1f}mm | "
                    f"succ={succ_rate*100:5.1f}% | kl={mean_kl:.3f} | lr={actor_lr:.1e} | v={v_mean:5.1f} | "
                    f"vl={last_vloss:5.2f} | std={act_std:.2f} | wall={wall_s/60:.1f}m"
                )
                with metrics_csv.open("a", newline="") as f:
                    csv.writer(f).writerow([
                        global_step, stage_idx + 1, clear_mm, round(mean_rew, 4),
                        round(grasp_rate, 4), round(depth_mm, 2), round(kp_mm, 2),
                        round(succ_rate, 4), round(mean_kl, 4), round(last_vloss, 4),
                        round(v_mean, 3), round(act_std, 4), round(wall_s, 1),
                    ])
                score = succ_rate * 100.0 + grasp_rate * 10.0 + depth_mm - 0.1 * kp_mm
                payload = {
                    "obs_dim": TEACHER_STATE_DIM,
                    "act_dim": NUM_ACTIONS,
                    "action_head": "linear",
                    "connector_type": connector_type,
                    "clearance_mm": clear_mm,
                    "mask_actor_contact_force": bool(mask_actor_contact_force),
                    "actor_state_dict": agent.actor_net.state_dict(),
                    "critic_state_dict": agent.critic.state_dict(),
                    "log_std": agent.log_std.data,
                    "actor_opt_state_dict": actor_opt.state_dict(),
                    "critic_opt_state_dict": critic_opt.state_dict(),
                    "actor_lr": actor_lr,
                    "obs_mean": obs_norm.mean.cpu(),
                    "obs_std": torch.sqrt(obs_norm.var).cpu(),
                    "obs_count": obs_norm.count,
                    "global_step": global_step,
                    "stage_idx": stage_idx,
                    "stage_step": stage_step,
                    "best_eval_score": max(best_eval_score, score) if has_ep_metrics else best_eval_score,
                    "stage_best_score": max(stage_best_score, score) if has_ep_metrics else stage_best_score,
                }
                torch.save(payload, ckpt_latest)
                if has_ep_metrics and score > best_eval_score:
                    best_eval_score = score
                    torch.save(payload, ckpt_best)
                    _snapshot_code(run_dir)
                if has_ep_metrics and score > stage_best_score:
                    stage_best_score = score
                    torch.save(payload, stage_best_path)

                if has_ep_metrics and stage_idx < len(clearances) - 1 and stage_step >= min_stage_steps_for_advance:
                    if succ_rate >= advance_succ_thresh:
                        consec_high_succ += 1
                    else:
                        consec_high_succ = 0
                    if consec_high_succ >= 3:
                        print(
                            f"Early stage advance: S{stage_idx+1} held succ>={advance_succ_thresh*100:.0f}% "
                            f"for 3 consecutive logs at stage_step={stage_step:,}."
                        )
                        payload["stage_idx"] = stage_idx + 1
                        payload["stage_step"] = 0
                        torch.save(payload, ckpt_latest)
                        break
            if hit_max:
                stop_now = True
                break
        env.close()
        if stop_now:
            print(f"Reached --max-updates={max_updates}. Saved cleanly to {ckpt_latest}.")
            return


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", type=str, default="yam_rj45_teacher_local_v1")
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--connector", choices=tuple(CONNECTOR_SPECS.keys()), default="rj45")
    parser.add_argument("--clearances", type=str, default="0.40,0.40,0.20,0.10,0.10")
    parser.add_argument("--pre-probs", type=str, default="0.50,0.15,0.15,0.10,0.00")
    parser.add_argument("--hover-probs", type=str, default="0.30,0.30,0.15,0.10,0.00")
    parser.add_argument("--stage-fracs", type=str, default="0.154,0.154,0.154,0.231,0.307")
    parser.add_argument("--total-steps", type=int, default=65_000_000)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--num-steps", type=int, default=48)
    parser.add_argument("--minibatch-size", type=int, default=None)
    parser.add_argument("--log-every", type=int, default=7)
    parser.add_argument("--max-updates", type=int, default=0)
    parser.add_argument("--sim-backend", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--mask-actor-contact-force", action="store_true")
    parser.add_argument("--init-from", type=Path, default=None)
    args = parser.parse_args()

    train(
        run_name=args.run_name,
        run_dir=args.run_dir,
        connector_type=args.connector,
        clearances=_parse_csv_floats(args.clearances),
        pre_probs=_parse_csv_floats(args.pre_probs),
        hover_probs=_parse_csv_floats(args.hover_probs),
        stage_fracs=_parse_csv_floats(args.stage_fracs),
        total_steps=args.total_steps,
        num_envs=args.num_envs,
        num_steps=args.num_steps,
        minibatch_size=args.minibatch_size,
        log_every=args.log_every,
        max_updates=args.max_updates,
        sim_backend=args.sim_backend,
        mask_actor_contact_force=args.mask_actor_contact_force,
        init_from=args.init_from,
    )


if __name__ == "__main__":
    main()
