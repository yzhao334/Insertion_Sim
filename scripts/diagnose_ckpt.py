"""Fast 3-mode failure-bucket diagnostic for Stage-1 Teacher checkpoints."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import gymnasium as gym
import numpy as np
import torch

from insertion_env import CONNECTOR_SPECS, register_all
from scripts.eval_policy import TeacherMLP

BUCKETS = (
    "seated",
    "partial_insert",
    "rim_stall",
    "side_plunge",
    "dropped_or_tipped",
    "closed_approach",
    "never_reached",
)


def _classify_episode(
    mode: str,
    final_success: bool,
    final_grasped: bool,
    final_depth_mm: float,
    final_rad_mm: float,
    final_ax_mm: float,
    min_pinch_mm: float,
    max_pad_gap_mm: float,
    cavity_depth_mm: float,
    handle_y_mm: float,
) -> str:
    if final_success:
        return "seated"
    if final_depth_mm > 1.5:
        return "partial_insert"
    if final_grasped:
        if final_rad_mm > 8.0 and final_ax_mm < cavity_depth_mm - 2.0:
            return "side_plunge"
        return "rim_stall"
    if mode != "pre_grasped" and min_pinch_mm > 40.0:
        return "never_reached"
    if mode != "pre_grasped" and max_pad_gap_mm <= handle_y_mm + 4.0:
        return "closed_approach"
    return "dropped_or_tipped"


def diagnose(
    ckpt_path: Path,
    connector: Optional[str],
    clearance_mm: Optional[float],
    episodes: int,
    lpf_min: float,
    lpf_max: float,
    sim_backend: str,
    seed: int,
    json_out: Optional[Path],
) -> Dict[str, Any]:
    register_all()
    if sim_backend == "auto":
        sim_backend = "gpu" if torch.cuda.is_available() else "cpu"
    device = torch.device("cuda" if (sim_backend == "gpu" and torch.cuda.is_available()) else "cpu")

    ck = torch.load(ckpt_path, map_location=device)
    conn = connector or str(ck.get("connector_type", "rj45"))
    clr = float(ck["clearance_mm"]) if clearance_mm is None and "clearance_mm" in ck else clearance_mm
    if clr is None:
        clr = CONNECTOR_SPECS[conn].default_clearance_mm
    spec = CONNECTOR_SPECS[conn]
    cavity_depth_mm = spec.cavity_depth * 1000.0
    handle_y_mm = spec.handle_y * 1000.0

    actor = TeacherMLP(
        obs_dim=int(ck["obs_dim"]),
        act_dim=int(ck["act_dim"]),
        action_head=str(ck.get("action_head", "linear")),
    ).to(device)
    actor.load_state_dict(ck["actor_state_dict"])
    actor.eval()
    obs_mean = ck["obs_mean"].to(device=device, dtype=torch.float32)
    obs_std = torch.clamp(ck["obs_std"].to(device=device, dtype=torch.float32), min=1e-2)
    mask_force = bool(ck.get("mask_actor_contact_force", False))

    modes = [
        ("pre_grasped", 1.0, 0.0),
        ("hover_plug", 0.0, 1.0),
        ("full_home", 0.0, 0.0),
    ]

    summary: Dict[str, Any] = {
        "ckpt": str(ckpt_path),
        "global_step": int(ck.get("global_step", -1)),
        "connector": conn,
        "clearance_mm": clr,
        "episodes_per_mode": episodes,
        "modes": {},
    }

    print(
        f"Diagnosing {ckpt_path.name} (step={summary['global_step']:,}, "
        f"{conn} clr={clr:.2f}mm, LPF=({lpf_min:.2f},{lpf_max:.2f})Hz, {sim_backend} x{episodes})"
    )
    print("-" * 96)

    for mode_idx, (mode_name, pre_p, hov_p) in enumerate(modes):
        sim_hz = 1000 if clr <= 0.15 else 500
        batch_envs = episodes if sim_backend == "gpu" else 1
        num_rounds = 1 if sim_backend == "gpu" else episodes

        env = gym.make(
            "YamConnectorInsertion-v1",
            num_envs=batch_envs,
            obs_mode="state",
            control_mode="pd_joint_pos",
            render_mode=None,
            sim_backend=sim_backend,
            render_backend="none",
            connector_type=conn,
            clearance_mm=clr,
            mixed_reset_prob=pre_p,
            hover_reset_prob=hov_p,
            sim_freq=sim_hz,
            lpf_cutoff_range=(lpf_min, lpf_max),
        )
        uw = env.unwrapped

        ep_records: List[Dict[str, Any]] = []
        for r_idx in range(num_rounds):
            env.reset(seed=seed + mode_idx * 1000 + r_idx * batch_envs)
            min_pinch = torch.full((batch_envs,), 9999.0, device=device)
            max_gap = torch.zeros((batch_envs,), device=device)
            peak_f = torch.zeros((batch_envs,), device=device)

            for _ in range(350):
                with torch.no_grad():
                    s = uw.get_teacher_state().float()
                    sn = torch.clamp((s - obs_mean) / obs_std, -10.0, 10.0)
                    if mask_force:
                        sn[..., -3:] = 0.0
                    act = actor(sn)
                env.step(act)
                g = uw._compute_geometry()
                min_pinch = torch.minimum(min_pinch, g["pinch_dist"] * 1000.0)
                max_gap = torch.maximum(max_gap, g["pad_gap"] * 1000.0)
                peak_f = torch.maximum(peak_f, g["contact_norm"])

            g = uw._compute_geometry()
            ev = uw.evaluate()
            for i in range(batch_envs):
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
                    mode=mode_name,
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
                ep_records.append({
                    "success": f_suc,
                    "grasped": f_grp,
                    "kp_mm": f_kp,
                    "depth_mm": f_dep,
                    "min_pinch_mm": m_pd,
                    "peak_f_n": p_fn,
                    "bucket": bucket,
                })
        env.close()

        bucket_counts = {b: sum(1 for r in ep_records if r["bucket"] == b) for b in BUCKETS}
        mode_stats = {
            "grasp_rate": float(np.mean([r["grasped"] for r in ep_records])),
            "success_rate": float(np.mean([r["success"] for r in ep_records])),
            "mean_kp_mm": float(np.mean([r["kp_mm"] for r in ep_records])),
            "mean_depth_mm": float(np.mean([r["depth_mm"] for r in ep_records])),
            "mean_min_pinch_mm": float(np.mean([r["min_pinch_mm"] for r in ep_records])),
            "mean_peak_F_n": float(np.mean([r["peak_f_n"] for r in ep_records])),
            "buckets": bucket_counts,
        }
        summary["modes"][mode_name] = mode_stats
        nonzero = ", ".join(f"{k}:{v}" for k, v in bucket_counts.items() if v > 0)
        print(
            f"{mode_name:12s} | grasp={mode_stats['grasp_rate']*100:5.1f}% | "
            f"succ={mode_stats['success_rate']*100:5.1f}% | kp={mode_stats['mean_kp_mm']:5.1f}mm | "
            f"dep={mode_stats['mean_depth_mm']:4.1f}mm | min_pd={mode_stats['mean_min_pinch_mm']:5.1f}mm | "
            f"F={mode_stats['mean_peak_F_n']:4.1f}N | [{nonzero}]"
        )

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, indent=2))
        print(f"Saved JSON summary to {json_out}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--connector", choices=tuple(CONNECTOR_SPECS.keys()), default=None)
    parser.add_argument("--clearance-mm", type=float, default=None)
    parser.add_argument("--episodes", type=int, default=16)
    parser.add_argument("--lpf-min", type=float, default=0.5)
    parser.add_argument("--lpf-max", type=float, default=1.0)
    parser.add_argument("--sim-backend", choices=("auto", "gpu", "cpu"), default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    diagnose(
        ckpt_path=args.ckpt,
        connector=args.connector,
        clearance_mm=args.clearance_mm,
        episodes=args.episodes,
        lpf_min=args.lpf_min,
        lpf_max=args.lpf_max,
        sim_backend=args.sim_backend,
        seed=args.seed,
        json_out=args.json_out,
    )


if __name__ == "__main__":
    main()
