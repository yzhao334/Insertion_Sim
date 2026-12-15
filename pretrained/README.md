# Pretrained Checkpoints

| Checkpoint | Stage / Inputs | Size | GPU Eval (`rj45`, `0.10 mm`) | Local CPU Eval (`1000 Hz`, `seed=0`) |
| :--- | :--- | :---: | :---: | :---: |
| [`yam_rj45_vision_student_best.pt`](yam_rj45_vision_student_best.pt) | **Stage 2 Vision Student** (wrist RGB + global RGB + 8-step `49-dim` proprio, no external F/T) | `6.5 MB` | **`29/32 (90.6%)`** VAL / **`57/64 (89.1%)`** (`seed=10000`, `kp=1.38 mm`) | **`19/20 (95.0%)`**, `kp=0.56 mm`, `mean_peak_F=65.1 N`, **`mean_F_100ms=21.6 N`** |
| [`yam_rj45_teacher_forcefree_best.pt`](yam_rj45_teacher_forcefree_best.pt) | **Stage 1B Asymmetric Force-Free Teacher** (`actor` masks `contact_f`; `12M` fine-tune) | `988 KB` | **`58/64 (90.6%)`** (`seed=10000`, `kp=1.13 mm`) / `95.4%` rollout | **`20/20 (100.0%)`**, `kp=0.10 mm`, `mean_peak_F=83.1 N`, **`mean_F_100ms=23.3 N`** |
| [`yam_rj45_teacher_s5_best.pt`](yam_rj45_teacher_s5_best.pt) | **Stage 1A Privileged Teacher** (5-stage PPO, `44.2M` steps, includes sim `contact_f`) | `2.9 MB` | **`121/128 (94.53%)`** (`seed=10000`) / `32/32` (`seed=0`) | `8/10 (80.0%)` (`kp=2.65 mm`; relies on GPU PCM `contact_f`) |

---

## Checkpoint Details & Provenance

- **Shared Task Spec:** `YamConnectorInsertion-v1`, `rj45` (`0.10 mm` radial clearance, `14.0 mm` cavity depth), `full_home` pickup (`±35 mm` / `±25°` socket, `±25 mm` / `±15°` plug randomization), `50 Hz` delta control through `0.5–1.0 Hz` discrete 1st-order LPF, `1000 Hz` physics.
- **`yam_rj45_vision_student_best.pt` (`v4_forcefree` R6 EMA):** ImageNet `ResNet-18` (`wrist_cam` `layer2` + `global_cam` `layer2` + 8-step `49-dim` proprioception) distilled via chunked `numpy.memmap` DAgger (`100,000` frames, `6` rounds) with arm-only direction + magnitude matching loss from `yam_rj45_teacher_forcefree_best.pt`.
- **`yam_rj45_teacher_forcefree_best.pt` (`11,993,088` steps):** Asymmetric actor–critic fine-tune of `yam_rj45_teacher_s5_best.pt` where normalized `contact_f` (`[-3:]`) is zero-masked from the actor while retained in the critic. Eliminates GPU PCM-to-CPU SAT `contact_f` shift and provides a clean vision-transferable teacher.
- **Contact Force Metrics:** `peak_F` logs single-substep solver impact spikes; `F_100ms` reports the maximum `100 ms` (`5`-step) rolling mean contact force (`~9–33 N` nominal on `19/20` episodes).

---

## Quick Local CPU Evaluation

```bash
# 1. Stage-2 Dual-Camera Vision Student (20-ep CPU benchmark, 1000 Hz, 0.5-1.0 Hz LPF)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py \
  --policy pretrained/yam_rj45_vision_student_best.pt \
  --connector rj45 --episodes 20 --seed 0

# 2. Record a 5-episode multi-pose Vision Student video (stopped 1.0s after seating; requires Vulkan)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py \
  --policy pretrained/yam_rj45_vision_student_best.pt \
  --connector rj45 --seeds 3,4,8,11,19 --record-episodes 5 --post-success-sec 1.0 \
  --record outputs/eval_vision_student.mp4 --record-gif outputs/eval_vision_student.gif

# 3. Asymmetric Force-Free Teacher CPU benchmark & 3-mode GPU/CPU diagnostic
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py \
  --policy pretrained/yam_rj45_teacher_forcefree_best.pt --connector rj45 --episodes 20 --seed 0
MPLCONFIGDIR=/tmp/mpl uv run python scripts/diagnose_ckpt.py \
  --ckpt pretrained/yam_rj45_teacher_forcefree_best.pt --episodes 10
```
