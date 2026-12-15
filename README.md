# Insertion Sim

Robot learning simulation in **ManiSkill3 (SAPIEN / PhysX 5)** for sub-millimeter PCB connector insertion (**RJ45**, **Molex**, **USB-C**) using a table-mounted **I2RT YAM Pro** 6-DOF arm with a `linear_4310` parallel gripper, wrist-mounted **Intel RealSense D405** + fixed global cameras, randomized plug/socket poses, and a realistic **0.5–1.0 Hz low-pass filtered** motion interface. Currently, pretrained policies are only available for **RJ45** (`Molex` and `USB-C` training has not finished yet).

> *This project was created with the assistance of **Antigravity**.*

For full architecture rationale, physics audits, reward/curriculum math, and benchmark details, see **[Technical Design & Findings](docs/TECHNICAL_DESIGN.md)**, **[Closed-Loop Workflow](docs/CLOSED_LOOP_WORKFLOW.md)**, and **[Pretrained Checkpoints](pretrained/README.md)**.

---

## Simulation Results (`rj45`, `0.10 mm` Clearance, `full_home`, `1000 Hz`)

Showcased across visually diverse random initial poses spanning the full randomization range (socket XY `295–363 mm` × `52–104 mm`, yaw `-20.4°` to `+24.3°`; plug yaw `-14.6°` to `+12.4°`; LPF `0.56–0.99 Hz`), with RL & Vision rollouts trimmed `1.0 s` after seating:

| Without RL — Scripted IK (`3` Poses, `LPF=0.75 Hz`) | Stage-1 Force-Free Teacher (`5` Poses, `LPF=0.56–0.99 Hz`) | Stage-2 Vision Student (`5` Poses, RGB-Only + Proprio) |
| :---: | :---: | :---: |
| ![No-RL Scripted IK Showcase](docs/media/rj45_demo_no_rl.gif) | ![Stage-1 Force-Free RL Teacher](docs/media/rj45_rl_teacher_eval.gif) | ![Stage-2 Vision Student](docs/media/rj45_vision_student_eval.gif) |
| `seed=4` rim-stalls (`1.9 mm`, `kp=12.07 mm`); uses privileged poses & fixed LPF ([MP4](docs/media/rj45_demo_no_rl.mp4)) | **`5/5 (100%)`** seated: `mean_kp_err=0.11 mm`, `14.0 mm` ([MP4](docs/media/rj45_rl_teacher_eval.mp4)) | **`5/5 (100%)`** seated: `mean_kp_err=0.12 mm`, **`mean_F_100ms=11.7 N`** ([MP4](docs/media/rj45_vision_student_eval.mp4)) |

- **20-Episode Local CPU (`1000 Hz`, `seed=0`) / 64-Episode Colab GPU (`seed=10000`):**
  - **Stage-2 Vision Student** ([`yam_rj45_vision_student_best.pt`](pretrained/yam_rj45_vision_student_best.pt)): **`19/20 (95.0%)` CPU** (`kp=0.56 mm`, `mean_F_100ms=21.6 N`) | **`57/64 (89.1%)` GPU** (`90.6%` VAL).
  - **Stage-1 Force-Free Teacher** ([`yam_rj45_teacher_forcefree_best.pt`](pretrained/yam_rj45_teacher_forcefree_best.pt)): **`20/20 (100.0%)` CPU** (`kp=0.10 mm`, `mean_F_100ms=23.3 N`) | **`58/64 (90.6%)` GPU**.

---

## Policy Inputs & Two-Stage Design

| Policy Stage | Camera Inputs | State / Sequence Inputs | Excluded (Not Needed at Deploy) |
| :--- | :--- | :--- | :--- |
| **Stage 1A: Privileged PPO (`s5`)** | None | Single-step `101-dim`: joints, LPF state/lag, motor torques + ground-truth object poses & sim `contact_f` | Vision |
| **Stage 1B: Force-Free Teacher** | None | Actor masks `contact_f` (`[-3:] = 0`); Critic keeps `101-dim` for value learning | No `contact_f` in actor; Vision |
| **Stage 2: Vision Student** | **2 current-frame RGB cameras** (`wrist_cam` + `global_cam`, `128×128×3`) | **8-step (`160 ms`) temporal sequence of `49-dim` proprioception (`8 × 49 = 392-dim`)**: `q/dq`, `grip`, LPF target & lag `u_filt - q`, Damiao torques, `last_action`, FK pinch pose, `lpf_cutoff` | **No external wrist F/T sensor**, **no privileged object poses** |

- **Stage-1 -> Stage-2 Key Closed-Loop Findings** *(details in [Technical Design](docs/TECHNICAL_DESIGN.md) & [Closed-Loop Workflow](docs/CLOSED_LOOP_WORKFLOW.md))*:
  1. **Stage-1 `contact_f` Issue -> Force-Free Teacher:** Privileged `s5` relied on sim contact-force spikes (`98.4% -> 60.9%` when masked) and suffered under CPU SAT physics (`8/10`). Zero-masking `contact_f` from the PPO actor fixed CPU transfer (**`20/20 = 100.0%`**) and unlocked clean vision distillation.
  2. **Memmap Streaming:** Storing `100k` dual-camera frames (~`10 GB`) in `numpy.memmap` on disk avoids Colab `12.7 GB` RAM OOM, and streaming sequential `2,048`-frame chunks to GPU avoids random-disk `DataLoader` stalls (`12% -> 91–98%` GPU util).
  3. **Arm-Only Cosine + Magnitude Loss:** Pure `SmoothL1` / gripper-dominated 7D cosine shrank arm push commands at the socket rim (`0.656×` Teacher norm); supervising `pa[:, :6]` direction (`0.10`) and magnitude (`0.25`) raised GPU fresh-seed accuracy from `78.1%` -> `89.1%` (`95.0%` CPU).
- **Closed-Loop -> Standalone Notebooks:** Recipes refined via `colab` CLI closed-loop tuning ([Stage 1](notebooks/colab_agy_closed_loop.ipynb), [Stage 2](notebooks/colab_agy_stage2_closed_loop.ipynb)) are frozen directly into the standalone 1-click Colab notebooks ([`train_teacher_ppo.ipynb`](notebooks/train_teacher_ppo.ipynb), [`train_vision_student.ipynb`](notebooks/train_vision_student.ipynb)).

---

## Simulation Scene & Quickstart

- **Scene:** Table-mounted I2RT YAM Pro 6-DOF arm + `linear_4310` gripper (`50 Hz` joint control through `0.5–1.0 Hz` LPF), wrist D405 RGB + fixed global RGB (`128×128`), randomized plugs (`±25 mm` XY, `±15°` yaw) and PCB sockets (`±35 mm` XY, `±25°` yaw).

![SAPIEN Dual-Camera Preview](docs/sapien_cameras.png)

```bash
# 1. Fetch YAM meshes, install dependencies, and build connector assets
mkdir -p reference
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git reference/mujoco_menagerie
git -C reference/mujoco_menagerie sparse-checkout set i2rt_yam
uv sync && uv run python scripts/build_assets.py

# 2. Evaluate on local CPU (1000 Hz, 0.5-1.0 Hz LPF) — eval_policy.py auto-detects
#    Teacher vs. Vision Student (plus contact_f masking & camera/state mode) from the .pt file:
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py --policy pretrained/yam_rj45_vision_student_best.pt --connector rj45 --episodes 10
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py --policy pretrained/yam_rj45_teacher_forcefree_best.pt --connector rj45 --episodes 10  # headless state mode, no Vulkan needed

# 3. Record 5 diverse random poses (stopped 1.0s after seating; requires Vulkan / mesa-vulkan-drivers)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py \
  --policy pretrained/yam_rj45_vision_student_best.pt --connector rj45 \
  --seeds 3,4,8,11,19 --record-episodes 5 --post-success-sec 1.0 \
  --record outputs/eval_vision_student.mp4 --record-gif outputs/eval_vision_student.gif
```
