# Insertion Sim

Robot learning simulation in **ManiSkill3 (SAPIEN / PhysX 5)** for sub-millimeter PCB connector insertion (**RJ45**, **Molex**, **USB-C**) using a table-mounted **I2RT YAM Pro** 6-DOF arm with a `linear_4310` parallel gripper, wrist-mounted **Intel RealSense D405** + fixed global cameras, randomized plug/socket poses, and a realistic **0.5–1.0 Hz low-pass filtered** motion interface.

> *This project was created with the assistance of **Antigravity**.*

For full design philosophy, reward/curriculum details, CPU vs. GPU physics analysis, and benchmark tables, see **[Technical Design & Findings](docs/TECHNICAL_DESIGN.md)** (and **[Pretrained Checkpoints](pretrained/README.md)**).

---

## Simulation Results (RL Policy vs. Non-RL Demo)

Evaluated on **`rj45` (`0.10 mm` radial clearance)** starting from home pose (`full_home`, table pickup to full insertion) through the `0.5–1.0 Hz` LPF at `1000 Hz` physics:

| Without RL — Rigid Scripted IK (`LPF=0.75 Hz`) | With Stage-1 RL Teacher (`3` Random Episodes, `LPF=0.5–1.0 Hz`) |
| :---: | :---: |
| ![Non-RL Scripted IK Baseline](docs/media/rj45_demo_no_rl.gif) | ![Stage-1 RL Teacher Eval](docs/media/rj45_rl_teacher_eval.gif) |
| Stalls at socket rim: `depth = 2.1 / 14.0 mm`, `kp_err = 11.90 mm` ([Full MP4](docs/media/rj45_demo_no_rl.mp4)) | **`3/3 (100.0%)`** seated: `depth = 14.0 mm`, `mean_kp_err = 0.13 mm` ([Full MP4](docs/media/rj45_rl_teacher_eval.mp4)) |

*Overall `rj45` (`0.10 mm`, `full_home`) accuracy for [`pretrained/yam_rj45_teacher_s5_best.pt`](pretrained/yam_rj45_teacher_s5_best.pt): **`121/128 (94.53%)`** on Colab GPU and **`8/10 (80.0%)`** on local CPU `1000 Hz` (`9/10` at `500 Hz`, lower on CPU due to stricter `enable_pcm=False` SAT contact physics and Stage-1's privileged `contact_f` shift vs. GPU PCM training) — see [CPU vs. GPU PhysX 5 Findings](docs/TECHNICAL_DESIGN.md#6-verification-benchmarks--cpu-vs-gpu-physx-5-analysis) for details.*

---

## Two-Stage Learning Design

- **Stage 1 — Privileged RL Teacher (PPO):** Trains a closed-loop compliant pick-and-insert policy on GPU across a 5-stage clearance (`0.40 -> 0.10 mm`) and reset (`pre_grasped -> hover_plug -> 100% full_home`) curriculum using privileged simulator state (`scripts/train_teacher_ppo.py` -> [`pretrained/yam_rj45_teacher_s5_best.pt`](pretrained/yam_rj45_teacher_s5_best.pt)).
- **Stage 2 — Vision Student (DAgger):** Distills the RL Teacher into a deployable **`ResNet-18 + SpatialSoftmax`** policy fusing dual cameras (`wrist_cam` RGB + `global_cam` RGB) and 49-dim proprioception (joint encoders, LPF state, Damiao motor torques — no external wrist F/T sensor) via `notebooks/train_vision_student.ipynb`.

---

## Simulation Scene

- **Robot:** Table-mounted I2RT YAM Pro 6-DOF arm + `linear_4310` parallel gripper (`50 Hz` joint control filtered at `0.5–1.0 Hz`).
- **Task & Randomization:** Grasps randomized plugs (`±25 mm` XY, `±15°` yaw) and seats them into randomized PCB sockets (`±35 mm` XY, `±25°` yaw) with `0.10 mm` (`rj45`, `molex`) or `0.05 mm` (`usbc`) radial clearances.
- **Sensors:** Wrist D405 camera (3-ch RGB default, optional RGB-D) + fixed global RGB camera (`128×128`), alongside a `render_cam` overview.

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

# 2. Evaluate the included pretrained Stage-1 RL Teacher on local CPU (1000 Hz, 0.5-1.0 Hz LPF)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py \
  --policy pretrained/yam_rj45_teacher_s5_best.pt \
  --connector rj45 --episodes 10

# 3. Record multi-episode evaluation video (MP4 + GIF) on CPU (requires Vulkan / mesa-vulkan-drivers)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py \
  --policy pretrained/yam_rj45_teacher_s5_best.pt \
  --connector rj45 --episodes 3 --record-episodes 3 \
  --record outputs/eval_rl_teacher.mp4 --record-gif outputs/eval_rl_teacher.gif
```

*(Install `sudo apt install -y libvulkan1 mesa-vulkan-drivers` on CPU-only Linux/WSL2 if you want to record MP4/GIF videos with `--record`. See [`docs/TECHNICAL_DESIGN.md`](docs/TECHNICAL_DESIGN.md) for full CLI tools and Colab training guides.)*
