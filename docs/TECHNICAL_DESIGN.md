# Insertion Sim — Technical Design, Curriculum & Findings

Detailed engineering reference for **Insertion Sim**: robot learning design philosophy, physics & collision audits, observation/action interfaces, 5-stage RL curriculum & reward design, Stage-2 Vision DAgger architecture, CPU vs. GPU PhysX 5 findings, verification benchmarks, and full CLI/Colab workflows.

---

## 1. Design Philosophy & Architecture Rationale

1. **Two-Stage Teacher–Student RL -> DAgger (vs. Direct Scripted-IK Imitation):**
   - Rigid Jacobian IK ([`scripts/demo_insertion.py`](../scripts/demo_insertion.py)) stalls near the cavity rim on sub-millimeter clearances (`depth = 2.1 / 14.0 mm`, `kp_err = 11.90 mm` on `rj45` `0.10 mm` at `LPF = 0.75 Hz`, `1000 Hz`) under `0.5–1.0 Hz` LPF lag and cannot synthesize reactive recovery behaviors when a vision student drifts into off-nominal wall contact.
   - Stage-1 PPO trains a closed-loop **Privileged RL Teacher** that discovers compliant alignment, chamfer sliding, and rim-recovery motions across randomized poses and LPF cutoffs; Stage-2 DAgger then distills that reactive teacher onto real-robot vision + proprioception.
2. **Realistic `0.5–1.0 Hz` Low-Pass Filtered Motion Interface (`50 Hz` Control):**
   - Every policy action passes through a discrete 1st-order LPF at `50 Hz` (`insertion_env/config.py`) matching real-robot low-pass command smoothing:
     $$\alpha = 1 - \exp(-2\pi f_c \Delta t), \qquad u_{\text{filt}}[k] = (1 - \alpha) u_{\text{filt}}[k-1] + \alpha u_{\text{raw}}[k]$$
   - Arm targets use compliant deltas (`ARM_DELTA_SCALE`) around current `q_arm` (`action_to_raw_target_torch`) so the policy naturally regulates insertion stiffness through LPF lag.
3. **No External Wrist F/T Sensor & Default RGB-Only Wrist Camera:**
   - Deployment assumes **no wrist F/T sensor**: Stage 2 only observes Damiao motor joint torques (`tau_arm = qf / 28.0`), joint encoders, and LPF command tracking error (`u_filt - q_arm`) as an implicit contact/jamming proxy. Simulator `get_pairwise_contact_forces(plug, socket)` is privileged Stage-1 teacher-only signal.
   - `wrist_cam` (D405) defaults to **3-channel RGB** (`USE_WRIST_DEPTH = False` in [`insertion_env/config.py`](../insertion_env/config.py)) to avoid close-range D405 depth noise/holes during sim-to-real transfer; setting `USE_WRIST_DEPTH = True` enables 4-channel RGB-D (`clamp(depth_mm / 1000.0, 0.0, 1.0)`).
4. **Implicit Task Phase Perception & Short Temporal Memory Path:**
   - No discrete stage flags are fed to the Stage-2 policy: `global_cam` + `wrist_cam` together with 49-dim proprioception (`grip_norm`, `dq_arm`, `lpf_arm - q_arm`, `tau_arm`) disambiguate approach, grasp, transport, and seating.
   - While [`insertion_env/vision.py`](../insertion_env/vision.py) runs single-frame `ResNet-18 + SpatialSoftmax`, stacking the last `6–8` steps of 49-dim proprioception (or adding a lightweight 1-layer GRU before the action head) is the planned low-cost upgrade if tight `0.10 / 0.05 mm` vision rollouts face wrist-camera occlusion or need stronger temporal rim-jam detection without an external F/T sensor.

---

## 2. Robot, Connectors & Collision Geometry Audit

| YAM Pro + `linear_4310` + Wrist D405 | Realistic Connectors & Sub-mm Cross-Sections |
| :---: | :---: |
| ![YAM Collision Audit](collision_audit_yam.png) | ![Connector Collision Audit](collision_audit_connectors.png) |

1. **YAM Pro Agent ([`insertion_env/yam_agent.py`](../insertion_env/yam_agent.py), [`insertion_env/assets.py`](../insertion_env/assets.py)):**
   - Converts `mujoco_menagerie/i2rt_yam` (`yam_linear_4310.xml`) kinematics, Damiao `DM4340`/`DM4310` PD gains (`[80, 80, 80, 40, 10, 10]`), torque limits (`[28, 28, 28, 10, 10, 10]`), joint limits, arm capsules/cylinders, all `14` collision boxes per gripper finger + high-friction flat contact pads, and D405 camera extrinsics into `assets/yam_pro/yam_linear_4310.urdf`.
2. **Realistic Sub-mm Connectors ([`scripts/build_assets.py`](../scripts/build_assets.py)):**
   - Procedural watertight CAD (`trimesh`) with 45° beveled plug tips, 45° flush socket entry chamfers (zero flat snag shelf), and convex sub-mesh decomposition:
     - **`rj45`** (default, `0.10 mm` radial clearance): translucent polycarbonate plug + gold pins + center latch key in brushed EMI jack on FR-4 PCB (`cavity_depth = 14.0 mm`).
     - **`molex`** (`0.10 mm` radial clearance): off-white shrouded 4-pin nylon plug + twin polarization ribs on PCB header (`cavity_depth = 12.0 mm`).
     - **`usbc`** (`0.05 mm` radial clearance): stainless steel shell plug + matte overmold grip in metallic receptacle (`cavity_depth = 7.0 mm`).
   - Exact CAD/collision wall gaps verified by [`scripts/inspect_collisions.py`](../scripts/inspect_collisions.py) and static seating verified by [`scripts/test_sim.py`](../scripts/test_sim.py): `rj45` `0.100 mm` (`kp_err = 0.00 mm`), `molex` `0.100 mm` (`kp_err = 0.07 mm`), `usbc` `0.050 mm` (`kp_err = 0.10 mm`).

---

## 3. Observation Spaces ([`insertion_env/task_env.py`](../insertion_env/task_env.py), [`insertion_env/config.py`](../insertion_env/config.py))

| Signal | Stage 1: RL Teacher (`101-dim`) | Stage 2: Vision Student |
| :--- | :--- | :--- |
| **Agent Joint State** | `qpos` (8) + `qvel` (8) = `16-dim` | Covered inside proprio below |
| **Deployable Proprio (`49-dim`)** | `(q_arm - q_home)` (6), `dq_arm` (6), `grip_norm` (1), `(lpf_arm - q_home)` (6), `(lpf_arm - q_arm)` (6), `lpf_grip_norm` (1), `tau_arm = qf/28` (6), `last_action` (7), FK `pinch_pos` (3) & `pinch_rot6d` (6), `lpf_fc_norm` (1) | Identical **`49-dim`** deployable proprioception (no wrist F/T sensor) |
| **Privileged Sim Truth (`36-dim`)** | `plug_pos` (3), `plug_rot6d` (6), `socket_entry_pos` (3), `socket_rot6d` (6), 4-corner `kp_deltas` (12), `plug_to_pinch` (3), `clamp(contact_f / 20, -2, 2)` (3) | **None** |
| **Vision Inputs** | **None** (`obs_mode="state"`, `render_backend="none"`) | `wrist_cam` (`128×128×3` RGB default; optional 4-ch RGB-D) + `global_cam` (`128×128×3` RGB) |

---

## 4. Stage-1 Teacher RL: 5-Stage Curriculum, PPO Recipe & Dense Reward

Vectorized PyTorch **PPO + GAE** ([`scripts/train_teacher_ppo.py`](../scripts/train_teacher_ppo.py)): `1,024` GPU envs on T4 (`2,048` on L4), `NUM_STEPS = 48`, `UPDATE_EPOCHS = 8`, `GAMMA = 0.95`, `GAE_LAMBDA = 0.95`, separate `actor_opt` (`3e-4 -> 2.5e-5`, grad clip `0.5`) and `critic_opt` (`5e-4 -> 1e-4`, Huber value loss `beta = 5.0`, grad clip `1.0`), `RunningNorm` std floor `1e-2`, `final_observation` truncation bootstrapping, and episode-end metrics logging.

1. **5-Stage 3-Mode Reverse-Reset & Clearance Curriculum (`65M` default budget):**
   - `STAGE_FRACS = [0.154, 0.154, 0.154, 0.231, 0.307]` (`S1–S3 ~10M`, `S4 ~15M`, `S5 ~20M`).
   - `clearances` tighten `[0.40, 0.40, 0.20, 0.10, 0.10] mm` (`rj45`/`molex`) or `[0.20, 0.20, 0.10, 0.05, 0.05] mm` (`usbc`), while physics stepping refines from `500 Hz` (`> 0.15 mm`) to **`1,000 Hz`** (`<= 0.15 mm`).
   - **3-mode resets:** `pre_grasped` (`0.50 -> 0.15 -> 0.15 -> 0.10 -> 0.00`), `hover_plug` (`0.30 -> 0.30 -> 0.15 -> 0.10 -> 0.00`), and `full_home` (`0.20 -> 0.55 -> 0.70 -> 0.80 -> 1.00`) starting from `Q_ARM_HOME` (`~270 mm` away) with randomized socket (`±35 mm` XY, `±25°` yaw) and table plug (`±25 mm` XY, `±15°` yaw).
   - **Stages 1–4** advance early once `>= 85%` success holds; **Stage 5** trains without early-exit on `100% full_home` polish.

2. **Dense Multi-Stage Reward (`insertion_env/task_env.py`):**
   - **Reach, Hover & Open-Finger Approach:** `r_reach` (`1 - tanh`) + `r_approach` (top-down + finger yaw) + `r_open_approach` + `r_side_swipe` (discourages low side sweeps before XY centering).
   - **Grasp & Lift (`r_close + r_grasp + r_lift`):** rewards clamping upright inside `20 mm` handle zone, holding grasp (`pinch_dist < 18 mm`, pad gap within spec), and clearing the table.
   - **Decoupled Hover Pre-Alignment (`r_align`):** coarse-to-fine XY + `acos` tilt/yaw alignment with hover target height `cavity_depth + 16 mm` when misaligned, dropping to `0` once aligned to prevent side plunging.
   - **Alignment-Gated Insertion & Homing (`r_insert`):** axial depth + fine keypoint `tanh` homing gated on radial error `< 6 mm` and tilt/yaw error `< 0.18 rad`.
   - **Seated Success & Penalties:** seated bonus, side-plunge penalty, mild `> 15 N` sim contact penalty, velocity smoothness, and tipped-plug penalty.

3. **Closed-Loop Tuning Findings (`yam_rj45_teacher_local_v1`):**
   - Stage 4 initially stalled at `~75%` due to rim wedging (`axial_h = 12.64–12.94 mm`, `tilt = 0.4–2.3°`, `mu_eff = 0.86`) caused by excess exploration (`ent_coef = 0.0008`), floored adaptive LR (`actor_lr_min = 8e-5`), and stage transitions unconditionally clearing Adam momentum and flooring `log_std >= -1.5`.
   - Patching [`scripts/train_teacher_ppo.py`](../scripts/train_teacher_ppo.py) with `actor_lr_min = 2.5e-5`, annealed `stage_ent_coef` (`0.0003` -> `0.0001` in polish) and `stage_desired_kl` (`0.015` -> `0.010`), and preserving momentum + `log_std` across same-clearance transitions unlocked `85.8%` in Stage 4 (`29.79M` steps) and **`96.35%`** peak training success in Stage 5 (`teacher_s5_best.pt` at `44,236,800` steps, `best_eval_score = 119.77`).

---

## 5. Stage-2 Vision Student (DAgger, [`notebooks/train_vision_student.ipynb`](../notebooks/train_vision_student.ipynb))

Distills the frozen Stage-1 Teacher into [`ResNetVisionPolicy`](../insertion_env/vision.py) (`wrist_cam` ImageNet ResNet-18 `layer3` + `SpatialSoftmax` `64` keypoints, `global_cam` ResNet-18 `layer2` + `SpatialSoftmax` `32` keypoints, fused with 49-dim proprioception) over **4 GPU-batched DAgger rounds** (`beta: 1.0 -> 0.7 -> 0.49 -> 0.343`) using PyTorch AMP FP16, brightness jitter (`0.9–1.1×`), Teacher action MSE, and `0.25 *` 6D relative pose auxiliary loss.

---

## 6. Verification Benchmarks & CPU vs. GPU PhysX 5 Analysis

### Benchmark Summary (`rj45`, `0.10 mm`, `full_home`)

| Policy & Backend | Setup | Success Rate | Mean KP Err | Depth / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **RL Teacher** (`pretrained/yam_rj45_teacher_s5_best.pt`) | GPU `diagnose_ckpt.py` (`seed=0`, `32` eps, `LPF=0.5–1.0 Hz`, `1000 Hz`) | **`32/32 (100.0%)`** | `0.1 mm` | `14.0 mm` (`seated: 32`, `mean_peak_F = 247.1 N`) |
| **RL Teacher** (`pretrained/yam_rj45_teacher_s5_best.pt`) | GPU audit (`seed=10000`, `128` eps, `LPF=0.5–1.0 Hz`, `1000 Hz`) | **`121/128 (94.53%)`** | `0.84 mm` | `13.27 mm` |
| **RL Teacher** (`pretrained/yam_rj45_teacher_s5_best.pt`) | Local CPU (`seeds 0..9`, `10` eps, `LPF=0.5–1.0 Hz`, `500 Hz`) | **`9/10 (90.0%)`** | — | 1 fail: `seed=6` (`LPF=0.58 Hz`, `depth=1.0 mm`, `kp=12.95 mm`) |
| **RL Teacher** (`pretrained/yam_rj45_teacher_s5_best.pt`) | Local CPU `eval_policy.py` (`seeds 0..9`, `10` eps, `LPF=0.5–1.0 Hz`, `1000 Hz`) | **`8/10 (80.0%)`** | `2.65 mm` | 8 seated (`kp=0.06–0.13 mm`, `14.0 mm`, `peak_F=18.4–169.0 N`); 2 fails: `seed=6` (`LPF=0.58 Hz`, `1.2 mm`) & `seed=8` (`LPF=0.56 Hz`, `1.3 mm`) |
| **RL Teacher** (`pretrained/yam_rj45_teacher_s5_best.pt`) | Local CPU `eval_policy.py` (`seeds 0..2`, `3` eps recorded, `LPF=0.5–1.0 Hz`, `1000 Hz`) | **`3/3 (100.0%)`** | `0.13 mm` | `14.0 mm` ([GIF](media/rj45_rl_teacher_eval.gif) / [MP4](media/rj45_rl_teacher_eval.mp4)) |
| **No-RL Scripted IK** (`scripts/demo_insertion.py`) | Local CPU (`seed=0`, `1` ep, `LPF=0.75 Hz`, `1000 Hz`) | `0/1 (0.0%)` | `11.90 mm` | `2.1 / 14.0 mm` (`peak_F=10.9 N`, [GIF](media/rj45_demo_no_rl.gif) / [MP4](media/rj45_demo_no_rl.mp4)) |

### Why Local CPU Evaluation Shows Lower Success Than Colab GPU Training
Testing failing CPU seeds (`6` and `8`) under `500 Hz`, `1000 Hz` (`enable_pcm=False`), and `1000 Hz` (`enable_pcm=True`) identified four combined factors:
1. **PhysX GPU vs. CPU Contact Backend & Privileged `contact_f` Shift:** SAPIEN GPU forces PhysX GPU PCM ON (`physx_cuda`, `[warning] PCM must be enabled when using GPU`), generating different contact compliance and high single-substep transient spikes (`mean_peak_F = 247.1 N`), whereas CPU runs `physx_cpu` (`enable_pcm=False` SAT by default, `18.4–88.2 N` typical peak forces). Because the **Stage-1 Teacher** observes `contact_f / 20.0` directly, CPU contact forces and micro-impacts differ from its GPU training distribution. *(Testing `enable_pcm=True` on CPU `physx_cpu` still differs from `physx_cuda` and did not rescue seeds `6` or `8`.)*
2. **Sub-mm `contact_offset` (`tight_offset = 0.12 mm`) Locking on CPU SAT:** At `0.10 mm` radial clearance, `pair_offset = 0.24 mm > 0.10 mm` generates simultaneous 45° chamfer contacts across walls at `axial_h = 12.86 mm` (`depth ≈ 1.1–1.3 mm`) — matching the exact stall depth seen on failing CPU runs (`1.0–1.3 mm`).
3. **Slow-LPF Edge (`0.50–0.60 Hz`) + `350`-Step Horizon:** Both CPU failures occurred at the slowest LPF cutoffs (`LPF = 0.58 Hz` and `0.56 Hz`), where `~0.28 s` filter time constant leaves tight margin to unscrew a throat wedge within `7.0 s`.
4. **Small-Sample Variance + Stricter Eval Protocol:** The policy's true fresh-seed GPU rate is **`94.53%` (`121/128`)**, not `100%`, and [`scripts/eval_policy.py`](../scripts/eval_policy.py) now enforces `1000 Hz` stepping, randomized `(0.5, 1.0) Hz` LPF, and final-step success checking (whereas Stage-2 Vision DAgger runs student rollouts on the same GPU PhysX backend without `contact_f`).

### Rendering & Local CPU Vulkan (`llvmpipe`) Notes
- SAPIEN ignores per-vertex `.obj` colors and uses chalky defaults on raw STLs, so connectors export multi-material PBR `.glb` (`plug_visual.glb`, `socket_visual.glb`), YAM Pro applies link-level PBR materials, and the workbench uses ManiSkill3 `table.glb` + tiled floor.
- `_load_lighting()` uses 3-point studio directional lighting (`shadow_map_size=1024`) instead of an HDR env map so Mesa `llvmpipe` software Vulkan renders identically on CPU (`~13 FPS` with 3 cameras) without stalling.

---

## 7. Local Setup, Full CLI & Colab Guide

### Local Setup (`uv`)
```bash
mkdir -p reference
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git reference/mujoco_menagerie
git -C reference/mujoco_menagerie sparse-checkout set i2rt_yam

uv sync
uv run python scripts/build_assets.py
# CPU-only Linux/WSL2 software Vulkan for camera rendering / MP4 export:
# sudo apt update && sudo apt install -y libvulkan1 mesa-vulkan-drivers
```

### Verification, Demo & Evaluation Commands
```bash
# 1. Collision geometry audit (saves docs/collision_audit_*.png)
uv run python scripts/inspect_collisions.py

# 2. LPF, ResNetVisionPolicy, sub-mm seating & Vulkan camera checks (7/7 [PASS])
MPLCONFIGDIR=/tmp/mpl uv run python scripts/test_sim.py

# 3. Non-RL scripted IK baselines & collision inspection (0.20 mm seats; 0.10 mm stalls at rim)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/demo_insertion.py --connector rj45 --clearance-mm 0.20 --lpf-cutoff 1.0 --record outputs/demo_rj45.mp4
MPLCONFIGDIR=/tmp/mpl uv run python scripts/demo_insertion.py --connector rj45 --clearance-mm 0.10 --lpf-cutoff 0.75 --record outputs/demo_no_rl.mp4 --record-gif outputs/demo_no_rl.gif

# 4. Pretrained Stage-1 Teacher CPU evaluation (omit --seed for random rollouts; omit --lpf-cutoff for 0.5-1.0 Hz)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py --policy pretrained/yam_rj45_teacher_s5_best.pt --connector rj45 --episodes 10
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py --policy pretrained/yam_rj45_teacher_s5_best.pt --connector rj45 --episodes 3 --record-episodes 3 --seed 0 --record outputs/eval_rl_teacher.mp4 --record-gif outputs/eval_rl_teacher.gif

# 5. Fast 3-mode failure-bucket diagnostic (Stage-1 Teacher) & Stage-2 Student eval
MPLCONFIGDIR=/tmp/mpl uv run python scripts/diagnose_ckpt.py --ckpt pretrained/yam_rj45_teacher_s5_best.pt --episodes 10
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py --policy checkpoints/student_best.pt --connector rj45 --episodes 10 --record outputs/eval_student.mp4
```

### Google Colab Notebooks (`notebooks/`)
- **Closed-Loop Driver (`notebooks/colab_agy_closed_loop.ipynb`, Drive-Free):** Saves strictly inside `/content/insertion_sim/checkpoints/` with no Google Drive mount (`AUTO_DISCONNECT=False`), supports `.zip` upload/resume (`Cell 3b`), `scripts/train_teacher_ppo.py` + `scripts/diagnose_ckpt.py` tuning via `agy`, and 1-click `.zip` export (`Cell 5`).
- **Stage 1 Drive Notebook (`notebooks/train_teacher_ppo.ipynb`):** Standalone T4/L4 PPO run saving to `MyDrive/insertion_sim_runs/`.
- **Stage 2 Vision Student (`notebooks/train_vision_student.ipynb`):** GPU-batched DAgger distilling `teacher_best.pt` into `student_best.pt` (also documented in [`pretrained/README.md`](../pretrained/README.md)).
