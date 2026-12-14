# Pretrained Checkpoints

## `yam_rj45_teacher_s5_best.pt`
- **Task / Connector:** `YamConnectorInsertion-v1` (`rj45`, final radial clearance `0.10 mm`)
- **Action / Control Interface:** 7-DoF (`6` arm delta joint targets around `q_arm` + `1` gripper target) @ `50 Hz` control through `0.5–1.0 Hz` discrete 1st-order LPF, `sim_freq = 1000 Hz`
- **Pose Randomization:** `socket_xy_range = ±35 mm`, `socket_yaw = ±25°`, `plug_xy_range = ±25 mm`, `plug_yaw = ±15°`
- **Training Provenance:** Stage 5 (`100%` `full_home` pickup-and-insert polish) of closed-loop PPO run `yam_rj45_teacher_local_v1` — saved at `global_step = 44,236,800` (`stage = 5`, `stage_step = 14,450,688`, `best_eval_score = 119.77`, `96.35%` training peak)

### Verification Benchmarks (`rj45`, `0.10 mm`, `full_home`, `1000 Hz`)

| Eval Setup | Success Rate | Mean KP Err | Mean Depth | Contact Force Notes |
| :--- | :---: | :---: | :---: | :--- |
| GPU `diagnose_ckpt.py` (`seed=0`, `32` eps, `LPF=0.5–1.0 Hz`) | **`32/32 (100.0%)`** | `0.1 mm` | `14.0 mm` | GPU PCM transient spikes (`mean_peak_F = 247.1 N`) |
| GPU `diagnose_ckpt.py` (`seed=10000`, `128` eps, `LPF=0.5–1.0 Hz`) | **`121/128 (94.53%)`** | `0.84 mm` | `13.27 mm` | GPU PhysX PCM (`enable_pcm` forced ON by SAPIEN GPU) |
| Local CPU `eval_policy.py` (`seed=0`, `10` eps, `LPF=0.5–1.0 Hz`) | **`8/10 (80.0%)`** | `2.65 mm` | `14.0 mm` (seated) | CPU SAT (`enable_pcm=False`): `18.4–88.2 N` (`169.0 N` peak on ep 10); 2 slow-LPF (`0.56–0.58 Hz`) rim stalls (`1.2–1.3 mm`) |
| Non-RL Rigid IK (`demo_insertion.py`, `seed=0`, `LPF=0.75 Hz`) | `0/1 (0.0%)` | `11.90 mm` | `2.1 / 14.0 mm` | Rim-blocked under LPF lag (`peak_F = 10.9 N`) |

### Quick Local CPU Evaluation (Any Fresh Clone)

```bash
# 1. Realistic 10-episode CPU benchmark (1000 Hz physics, randomized 0.5-1.0 Hz LPF, full_home)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py \
  --policy pretrained/yam_rj45_teacher_s5_best.pt \
  --connector rj45 --episodes 10

# 2. Record a 3-episode multi-camera video (MP4 + GIF) on CPU (requires Vulkan / mesa-vulkan-drivers)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py \
  --policy pretrained/yam_rj45_teacher_s5_best.pt \
  --connector rj45 --episodes 3 --record-episodes 3 --seed 0 \
  --record outputs/eval_rl_teacher.mp4 --record-gif outputs/eval_rl_teacher.gif
```
