# Insertion Sim

Robot learning simulation in **ManiSkill3 (SAPIEN / PhysX 5)** for sub-millimeter PCB connector insertion (**RJ45**, **Molex**, **USB-C**) using a table-mounted **I2RT YAM Pro** 6-DOF arm with a `linear_4310` parallel gripper, wrist-mounted **Intel RealSense D405** + fixed global cameras, randomized plug/socket poses, and a realistic **0.5–1.0 Hz low-pass filtered** motion interface.

> *This project was created with the assistance of **Antigravity**.*

For full architecture rationale, physics audits, reward/curriculum math, and benchmark details, see **[Technical Design & Findings](docs/TECHNICAL_DESIGN.md)**, **[Closed-Loop Workflow](docs/CLOSED_LOOP_WORKFLOW.md)**, and **[Pretrained Checkpoints](pretrained/README.md)**.

---

## Simulation Results (`rj45`, `0.10 mm` Clearance, `full_home`, `1000 Hz`)

| Without RL — Rigid Scripted IK (`LPF=0.75 Hz`) | Stage-1 RL Teacher (`3` Random Eps, `LPF=0.5–1.0 Hz`) | Stage-2 Vision Student (`3` Random Eps, RGB-Only) |
| :---: | :---: | :---: |
| ![Non-RL Scripted IK Baseline](docs/media/rj45_demo_no_rl.gif) | ![Stage-1 RL Teacher Eval](docs/media/rj45_rl_teacher_eval.gif) | ![Stage-2 Vision Student Eval](docs/media/rj45_vision_student_eval.gif) |
| Stalls at socket rim: `depth = 2.1 / 14.0 mm`, `kp_err = 11.90 mm` ([MP4](docs/media/rj45_demo_no_rl.mp4)) | **`3/3`** seated: `depth = 14.0 mm`, `kp_err = 0.13 mm` ([MP4](docs/media/rj45_rl_teacher_eval.mp4)) | **`3/3`** seated (no privileged state / no F/T sensor) ([MP4](docs/media/rj45_vision_student_eval.mp4)) |

- **Stage-2 Dual-Camera Vision Student** ([`pretrained/yam_rj45_vision_student_best.pt`](pretrained/yam_rj45_vision_student_best.pt)): **`19/20 (95.0%)`** on local CPU (`1000 Hz`, `mean_kp_err = 0.56 mm`, `mean_F_100ms = 21.6 N`) and **`57/64 (89.1%)`** on fresh-seed Colab GPU (`90.6%` VAL).
- **Stage-1 Asymmetric Force-Free Teacher** ([`pretrained/yam_rj45_teacher_forcefree_best.pt`](pretrained/yam_rj45_teacher_forcefree_best.pt)): **`20/20 (100.0%)`** on local CPU (`1000 Hz`, `mean_kp_err = 0.10 mm`, `mean_F_100ms = 23.3 N`) and **`58/64 (90.6%)`** on fresh-seed Colab GPU (`95.4%` training rollouts). *(Privileged contact-force `s5` achieved `121/128 (94.53%)` on GPU and `8/10 (80.0%)` on CPU `1000 Hz` due to `enable_pcm=False` SAT vs. GPU PCM contact force shift.)*

---

## Two-Stage Learning & Closed-Loop -> Standalone Workflow

- **Stage 1 — Privileged RL Teacher + Force-Free Fine-Tune (`scripts/train_teacher_ppo.py`):** Learns pick-and-insert across a 5-stage clearance (`0.40 -> 0.10 mm`) and reset curriculum, then fine-tunes with `contact_f` zero-masked from the actor (`--mask-actor-contact-force`) for CPU alignment and clean distillation.
- **Stage 2 — Temporal Vision DAgger (`scripts/train_vision_dagger.py`):** Distills the force-free Teacher into **`ResNet-18 + SpatialSoftmax`** fusing dual RGB cameras (`wrist_cam` + `global_cam`) and **8-step `49-dim` proprioception** (joint encoders, LPF tracking lag, Damiao torques — zero external F/T sensor) with chunked memmap streaming and arm-only cosine + magnitude loss.
- **Closed-Loop Tuning -> Standalone Notebooks:** Training recipes were debugged and refined via **Antigravity + `colab` CLI** (`notebooks/colab_agy_closed_loop.ipynb`, `notebooks/colab_agy_stage2_closed_loop.ipynb`), then frozen into standalone 1-click Colab notebooks (`notebooks/train_teacher_ppo.ipynb`, `notebooks/train_vision_student.ipynb`) that execute the exact finalized scripts directly.

---

## Simulation Scene

- **Robot & Sensors:** Table-mounted I2RT YAM Pro 6-DOF arm + `linear_4310` gripper (`50 Hz` joint control through `0.5–1.0 Hz` LPF), wrist D405 camera (`128×128` RGB default; optional RGB-D) + fixed global RGB camera (`128×128`), randomized plugs (`±25 mm` XY, `±15°` yaw) and PCB sockets (`±35 mm` XY, `±25°` yaw).

![SAPIEN Dual-Camera Preview](docs/sapien_cameras.png)

---

## Quickstart (Local CPU Evaluation)

```bash
# 1. Fetch upstream YAM arm meshes, install deps, and build connector assets
mkdir -p reference
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git reference/mujoco_menagerie
git -C reference/mujoco_menagerie sparse-checkout set i2rt_yam
uv sync
uv run python scripts/build_assets.py

# 2. Evaluate the pretrained Stage-2 Vision Student on local CPU (1000 Hz, 0.5-1.0 Hz LPF)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py \
  --policy pretrained/yam_rj45_vision_student_best.pt \
  --connector rj45 --episodes 10

# 3. Record multi-episode evaluation video (MP4 + GIF) on CPU (requires Vulkan / mesa-vulkan-drivers)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py \
  --policy pretrained/yam_rj45_vision_student_best.pt \
  --connector rj45 --episodes 3 --record-episodes 3 --seed 0 \
  --record outputs/eval_vision_student.mp4 --record-gif outputs/eval_vision_student.gif
```

*(Install `sudo apt install -y libvulkan1 mesa-vulkan-drivers` on CPU-only Linux/WSL2 to render videos. See [`docs/TECHNICAL_DESIGN.md`](docs/TECHNICAL_DESIGN.md) and [`pretrained/README.md`](pretrained/README.md) for Force-Free Teacher commands and Colab guides.)*
