# Closed-Loop Training & Tuning Workflow (Stage-1 PPO & Stage-2 Vision DAgger)

This document explains how **Insertion Sim** uses an autonomous closed-loop tuning workflow with **Antigravity + `colab` CLI (`colab-operator`)** to diagnose bottlenecks, fix RL/imitation recipes on real Colab GPUs, continuously back up intermediate artifacts locally, and freeze the resulting recipes back into standalone 1-click Colab notebooks.

---

## 1. Two Complementary Workflows

1. **Closed-Loop Tuning (`colab` CLI / `notebooks/colab_agy*.ipynb`):**
   - Used during research and recipe iteration.
   - Antigravity runs background training (`scripts/train_teacher_ppo.py` or `scripts/train_vision_dagger.py`) on a Colab T4/L4 runtime, polls progress every `5–8 min`, pulls `metrics*.csv`, `train.log`, and `*_best.pt` / `*_latest.pt` locally on every check, inspects failure buckets (`rim_stall`, `partial_insert`, `dropped_or_tipped`, `pre_grasped`, `hover_plug`, `full_home`), runs local realistic CPU audits (`1000 Hz`, `enable_pcm=False`), edits code/hyperparameters, and resumes cleanly without losing progress.
   - Isolated Mode: Both closed-loop notebooks (`notebooks/colab_agy_closed_loop.ipynb` and `notebooks/colab_agy_stage2_closed_loop.ipynb`) keep Google Drive **unmounted** (`AUTO_DISCONNECT = False`, saving strictly inside `/content/insertion_sim/checkpoints/` with 1-click `.zip` export).
2. **Standalone Reproduction Notebooks (`notebooks/train_teacher_ppo.ipynb`, `notebooks/train_vision_student.ipynb`):**
   - Once closed-loop tuning discovers a robust recipe, all fixes are committed into `insertion_env/` and `scripts/` and invoked directly by the standalone 1-click Colab notebooks (`Runtime -> Run all`, with `AUTO_DISCONNECT = True`).
   - Thus, running the standalone notebooks on a fresh Colab VM reproduces the exact finalized Stage-1 and Stage-2 results without manual tuning.

---

## 2. How Closed-Loop Tuning Solved Both Stage-1 & Stage-2 Bottlenecks

### Stage 1 — Privileged PPO + Asymmetric Force-Free Teacher (`scripts/train_teacher_ppo.py`)
1. **Curricular Stall in Stage 4 (`~75%` plateau):** Bucket/log diagnostics showed `rim wedging` (`axial_h = 12.64–12.94 mm`) caused by high minimum entropy (`0.0008`), floored adaptive LR (`8e-5`), and resetting Adam momentum + flooring `log_std >= -1.5` at same-clearance transitions. Lowering `actor_lr_min = 2.5e-5`, annealing `stage_ent_coef` (`0.0003 -> 0.0001`), and preserving momentum/std unlocked Stage-5 `100% full_home` polish (`96.35%` peak training, `121/128 = 94.53%` GPU, `8/10` local CPU `1000 Hz`).
2. **Why `s5` Failed Stage-2 Transfer & Lost Accuracy on CPU (`contact_f` Ablation):** Zero-masking the last 3 normalized privileged channels (`contact_f / 20.0`) dropped the `s5` Teacher from `63/64 (98.4%)` down to `39/64 (60.9%)`, proving Stage-1 relied on GPU PhysX `contact_f` impulses unavailable to Vision Students or CPU SAT (`enable_pcm=False`).
3. **Fix:** Added `--mask-actor-contact-force` (`PPOAgent` masks `contact_f` from `actor_net` while keeping full 101-dim `critic`) + `--init-from`, fine-tuning into an **Asymmetric Force-Free Teacher** (`12M` steps -> `95.4%` training rollouts, `58/64 = 90.6%` fresh GPU, **`10/10 = 100.0%` local CPU `1000 Hz`**).

### Stage 2 — Dual-Camera Temporal Vision DAgger (`scripts/train_vision_dagger.py`)
1. **Memmap Streaming Bottleneck:** Replaced PyTorch `DataLoader(num_workers=2)` (which thrashed Colab `overlayfs` at `12%` GPU util) with chunked sequential `numpy.memmap` GPU streaming (`_iter_chunked_batches`, `91–98%` GPU util), recency bias (`1.6x`), protected BC anchor (`lock_anchor()`), and cross-VM `--resume` warm-refill.
2. **Throat Action Shrinkage Discovery (`v3 -> v4`):** On `v3_forcefree` (`50/64 = 78.1%` GPU), per-episode diagnostics showed `100%` grasping and `0.03–0.48 mm` radial centering, but `12` `rim_stall` failures where the Teacher pushed steadily (`temporal cos = 0.944`) while the Student output **only `65.6%` arm action magnitude (`||s||/||t|| = 0.656`)** due to scale-invariant 7D cosine loss + `SmoothL1` conditional averaging.
3. **Fix:** Replaced 7D cosine loss with **arm-only (`[:, :6]`) cosine (`0.10`) + explicit arm-magnitude SmoothL1 matching (`0.25`)**, extended `stall_streak < 80` with `2.4x` throat weighting, slowed LR decay (`0.90^rnd`), and trained `v4_forcefree` (`6` rounds, `100,000` frames) — jumping immediately from `78.1%` -> **`90.6%` GPU VAL (`89.1% = 57/64` fresh `seed=10000`, matching Teacher's `58/64 = 90.6%` within 1 episode!)**.

---

## 3. Running Closed-Loop Tuning via Local `colab` CLI

1. Start & bootstrap a Colab GPU session:
   - Open `notebooks/colab_agy_closed_loop.ipynb` (Stage 1) or `notebooks/colab_agy_stage2_closed_loop.ipynb` (Stage 2), OR drive directly from your workstation via `colab start -s <name> --gpu T4` and `colab exec`.
   - Always check `nvidia-smi`, run `python scripts/build_assets.py && MPLCONFIGDIR=/tmp/mpl python scripts/test_sim.py` (`7/7 [PASS]`), and run `colab restart-kernel -s <name>` before launching background jobs so Jupyter holds `0 MiB` VRAM.
2. Launch background training (`nohup python3 -u scripts/train_*.py ... > train.log 2>&1 &`) and poll every `5–8 min` (`<= 480s` keeps free-tier Colab alive while continuously backing up `metrics*.csv`, `train.log`, `*_best.pt`, `*_latest.pt` locally).
3. Cross-VM resume after any disconnect:
   - **Stage 1 PPO:** Upload `teacher_latest.pt`, `metrics.csv`, `train.log` to `--run-dir` and re-run `scripts/train_teacher_ppo.py` (auto-resumes step, stage, LR, `RunningNorm`, optimizer states).
   - **Stage 2 DAgger:** Upload `student_latest.pt`, `student_best.pt`, `metrics_student.csv`, `train.log` to `--run-dir` and re-run `scripts/train_vision_dagger.py --resume` (runs 3-batch warm-refill to repopulate the ephemeral memmap buffer cleanly).
4. Always run a fresh-seed GPU audit (`diagnose_ckpt.py` or `train_vision_dagger.py --eval-only --eval-episodes 64 --eval-seed 10000`) and local realistic CPU check (`eval_policy.py --sim-backend cpu --episodes 20 --seed 0`) on backed-up weights, then terminate the session immediately (`colab stop -s <name>` -> verify `colab sessions` empty).
