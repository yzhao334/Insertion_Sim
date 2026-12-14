# insertion_sim

ManiSkill3 (SAPIEN / PhysX 5) simulation and 2-stage RL + Vision DAgger pipeline for a table-mounted **I2RT YAM Pro** 6-DOF robot arm with a `linear_4310` parallel gripper and wrist-mounted **Intel RealSense D405** RGB-D camera (+ fixed global RGB camera) inserting realistic PCB connectors (**RJ45 Ethernet**, **4-pin Molex/JST**, **USB-C**) into randomized-pose sockets through a **0.5–1.0 Hz low-pass filtered motion interface**.

> *This project was created with the assistance of **Antigravity**.*

---

## Stage-1 RL Teacher Results (RJ45, 0.10 mm)

A 5-stage curriculum PPO teacher trained via closed-loop tuning on Colab (`yam_rj45_teacher_local_v1`, best Stage-5 checkpoint [`pretrained/yam_rj45_teacher_s5_best.pt`](pretrained/yam_rj45_teacher_s5_best.pt) at `44.24M` steps) solves full table-pickup-to-insertion on **`rj45` (`0.10 mm` radial clearance)** through the **`0.5–1.0 Hz` LPF**, whereas the rigid scripted Jacobian-IK baseline stalls on the socket entry rim.

| Without RL — Rigid Scripted IK (`0.10 mm`, `LPF=0.75 Hz`, `1000 Hz`) | With Stage-1 RL Teacher (`0.10 mm`, 3 Random Episodes, `LPF=0.5–1.0 Hz`, `1000 Hz`) |
| :---: | :---: |
| ![Non-RL Scripted IK Baseline](docs/media/rj45_demo_no_rl.gif) | ![Stage-1 RL Teacher Eval](docs/media/rj45_rl_teacher_eval.gif) |
| Stalls at rim: `depth = 2.1 / 14.0 mm`, `kp_err = 11.90 mm` ([Full MP4](docs/media/rj45_demo_no_rl.mp4)) | `3/3 (100.0%)` seated: `depth = 14.0 mm`, `mean_kp_err = 0.13 mm` ([Full MP4](docs/media/rj45_rl_teacher_eval.mp4)) |

### Verification Benchmarks (`rj45`, `0.10 mm`, `full_home`, `1000 Hz`)

| Policy & Backend | Setup | Success Rate | Mean KP Err | Depth / Notes |
| :--- | :--- | :---: | :---: | :--- |
| **RL Teacher** (`pretrained/yam_rj45_teacher_s5_best.pt`) | GPU `diagnose_ckpt.py` (`seed=0`, `32` eps, `LPF=0.5–1.0 Hz`) | **`32/32 (100.0%)`** | **`0.1 mm`** | **`14.0 mm`** (`seated: 32`) |
| **RL Teacher** (`pretrained/yam_rj45_teacher_s5_best.pt`) | GPU fresh-seed audit (`seed=10000`, `128` eps, `LPF=0.5–1.0 Hz`) | **`121/128 (94.53%)`** | **`0.84 mm`** | **`13.27 mm`** |
| **RL Teacher** (`pretrained/yam_rj45_teacher_s5_best.pt`) | Local CPU `eval_policy.py` (`seed=0`, `10` eps, `LPF=0.5–1.0 Hz`) | **`8/10 (80.0%)`** | `2.65 mm` | 8 seated (`kp = 0.06–0.13 mm`, `14.0 mm`, `peak_F = 18.4–169.0 N`); 2 slow-LPF (`0.56–0.58 Hz`) rim stalls (`1.2–1.3 mm`) |
| **No-RL Scripted IK** (`scripts/demo_insertion.py`) | Local CPU (`seed=0`, `1` ep, `LPF=0.75 Hz`) | `0/1 (0.0%)` | `11.90 mm` | `2.1 / 14.0 mm` (`peak_F = 10.9 N`, rim-blocked) |

### Closed-Loop Training Progress & CPU vs. GPU PhysX 5 Findings
- **5-Stage Curriculum Trajectory (`scripts/train_teacher_ppo.py`):** Stages 1–4 progressed from `0.40 mm` -> `0.20 mm` -> `0.10 mm` mixed resets (`0.50` -> `0.10` pre-grasped), reaching `85.8%` in Stage 4 (`29.79M` steps) before advancing into **Stage 5 (`0.10 mm`, `100%` `full_home` polish)**, which peaked at **`96.35%`** training success at **`44,236,800`** steps (`teacher_s5_best.pt`, `best_eval_score = 119.77`).
- **Root-Cause PPO Polish Fix:** Stage 4 originally plateaued around `~75%` due to rim wedging (`tilt = 0.4–2.3°`) driven by excess exploration noise (`ent_coef = 0.0008`), floored adaptive LR (`actor_lr_min = 8e-5`), and stage transitions wiping Adam momentum/flooring `log_std` even on same-clearance transitions. Lowering `actor_lr_min = 2.5e-5`, annealing `stage_ent_coef` (`0.0003` -> `0.0001` in polish) and `stage_desired_kl` (`0.010` in polish), and preserving momentum + `log_std` when clearance stays at `0.10 mm` unlocked `94–100%` `full_home` reliability.
- **CPU vs. GPU PhysX 5 Solver:** SAPIEN GPU forces PhysX PCM ON (`enable_pcm=True`), producing high transient single-substep contact force spikes (`mean_peak_F = 247.1 N`), whereas CPU PhysX honors `enable_pcm=False` (legacy SAT convex manifolds) with realistic insertion forces (`18.4–88.2 N` on most CPU rollouts). Both `eval_policy.py` and `demo_insertion.py` now default to `sim_freq = 1000 Hz` for `<= 0.15 mm` clearances and randomize `LPF = (0.5, 1.0) Hz` so local CPU evaluation matches training physics; Stage-2 DAgger should still run on GPU PhysX so student rollouts match the GPU teacher distribution.

### Quickstart: Run Pretrained Model Locally on CPU (Any PC)
After completing the [Local Setup](#local-setup--verification-uv) below, run the included [`pretrained/yam_rj45_teacher_s5_best.pt`](pretrained/yam_rj45_teacher_s5_best.pt) checkpoint on CPU (no Colab or NVIDIA GPU needed):

```bash
# 10-episode realistic CPU eval (1000 Hz physics, randomized 0.5-1.0 Hz LPF, full_home)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py \
  --policy pretrained/yam_rj45_teacher_s5_best.pt \
  --connector rj45 --episodes 10

# Record 3 randomized episodes to MP4 + GIF (requires Vulkan / mesa-vulkan-drivers)
MPLCONFIGDIR=/tmp/mpl uv run python scripts/eval_policy.py \
  --policy pretrained/yam_rj45_teacher_s5_best.pt \
  --connector rj45 --episodes 3 --record-episodes 3 --seed 0 \
  --record outputs/eval_rl_teacher.mp4 --record-gif outputs/eval_rl_teacher.gif
```

---

## Collision Geometry & Rendered Visuals Audit

| YAM Pro + `linear_4310` + Wrist D405 | Realistic Connectors & Sub-mm Cross-Sections |
| :---: | :---: |
| ![YAM Collision Audit](docs/collision_audit_yam.png) | ![Connector Collision Audit](docs/collision_audit_connectors.png) |

| Dual-Camera PBR Scene (`render_cam`, `global_cam`, `wrist_cam` RGB-D) |
| :---: |
| ![SAPIEN Dual-Camera Preview](docs/sapien_cameras.png) |

---

## Architecture Highlights

1. **YAM Pro Agent (`insertion_env/yam_agent.py`, `insertion_env/assets.py`)**
   - Converts the official `google-deepmind/mujoco_menagerie/i2rt_yam` (`yam_linear_4310.xml`) kinematics, Damiao `DM4340`/`DM4310` PD gains, joint limits, all arm capsules/cylinders, all 14 collision boxes per gripper finger + flat contact pads, and D405 camera extrinsics into a self-contained URDF (`assets/yam_pro/yam_linear_4310.urdf`).
2. **Realistic Sub-mm Connectors (`scripts/build_assets.py`)**
   - Procedural watertight CAD generation (`trimesh`) for:
     - **`rj45`** (default, `0.10 mm` clearance): translucent polycarbonate plug + gold pins + center latch key, brushed EMI jack on FR-4 PCB.
     - **`molex`** (`0.10 mm` clearance): off-white shrouded 4-pin nylon plug + twin polarization ribs on PCB header.
     - **`usbc`** (`0.05 mm` clearance): stainless steel shell plug + matte overmold grip into metallic receptacle.
   - Plug tips are 45° beveled and socket entry rims flare flush at 45° (zero flat snag shelf) with exact convex sub-mesh decomposition for stable PhysX 5 GPU contacts.
3. **0.5–1.0 Hz Low-Pass Filtered Motion Interface (`insertion_env/config.py`)**
   - Discrete 1st-order LPF at `50 Hz`: $\alpha = 1 - \exp(-2\pi f_c \Delta t)$, $u_{\text{filt}}[k] = (1 - \alpha) u_{\text{filt}}[k-1] + \alpha u_{\text{raw}}[k]$.
   - No external wrist F/T sensor is assumed at deployment: the policy observes `u_filt`, `u_filt - q_arm` (contact/jamming proxy), and Damiao motor joint torques (`tau_arm`). Simulator `get_pairwise_contact_forces(plug, socket)` is used in Stage-1 RL reward shaping and Teacher critic/privileged state.
4. **2-Stage Training Pipeline (`scripts/`, `notebooks/`)**
   - **Stage 1 (`scripts/train_teacher_ppo.py` / `notebooks/`):** Vectorized PyTorch PPO (`1,024` envs on T4 / `2,048` on L4, `NUM_STEPS=48`, `UPDATE_EPOCHS=8`, `GAMMA=0.95`, `TARGET_KL=0.015 -> 0.010`, separate actor/critic Adam optimizers with `actor_lr_min=2.5e-5`, Huber value loss & bounded bootstrap targets, `RunningNorm` std floor `1e-2`) with a **5-stage 3-mode curriculum** (`65M` default budget across `STAGE_FRACS = [0.154, 0.154, 0.154, 0.231, 0.307]`; `mixed_reset_prob`: `0.50 -> 0.15 -> 0.15 -> 0.10 -> 0.00`, `hover_reset_prob`: `0.30 -> 0.30 -> 0.15 -> 0.10 -> 0.00`, `clearance`: `0.40 -> 0.40 -> 0.20 -> 0.10 -> 0.10 mm`; `0.20 -> 0.20 -> 0.10 -> 0.05 -> 0.05 mm` for `usbc`), compliant delta-around-`q_arm` LPF control, decoupled hover pre-alignment reward, auto-resume (`teacher_latest.pt`), and per-stage best checkpoints (`teacher_s{1..5}_best.pt`).
   - **Stage 2 (`notebooks/train_vision_student.ipynb`):** GPU-batched DAgger (`32` envs on T4) distilling into an ImageNet-pretrained **ResNet-18 + SpatialSoftmax** policy fusing `wrist_cam` (**3-ch RGB** default via `USE_WRIST_DEPTH = False`, optional 4-ch RGB-D), `global_cam` (**3-ch RGB**, 128×128), and 49-dim proprioception, with auxiliary 6D relative pose supervision.

---

## Key Engineering Findings & Verification

1. **How Demo Motion Is Generated (`scripts/demo_insertion.py` vs. Learned Policies)**
   - The local video demo (`outputs/demo_rj45.mp4`) is generated by an 8-phase closed-loop Jacobian IK state machine (`UrdfPinchIK`: `APPROACH_PLUG -> DESCEND_PLUG -> CLOSE_GRIPPER -> LIFT_PLUG -> ALIGN_SOCKET -> INSERT_SOCKET -> RELEASE -> RETRACT`), NOT yet a trained RL neural policy.
   - Every target still passes through the same `50 Hz` (`0.5–1.0 Hz` LPF) joint-position interface to validate YAM Pro kinematics, pad friction, and sub-mm contact physics (`rj45 0.20 mm` seats cleanly with `kp_err=0.20 mm`, `depth=14.0/14.0 mm`; tightening to `0.10 mm` causes the rigid IK baseline to catch near the rim at `depth=1.2/14.0 mm`, motivating Stage-1 compliant PPO).
2. **Dual-Camera Perception (`insertion_env/vision.py`)**
   - By default, `wrist_cam` (D405) feeds **3-channel RGB** (`USE_WRIST_DEPTH = False` in `insertion_env/config.py` and Cell 3 of `notebooks/train_vision_student.ipynb`) to avoid close-range D405 depth sim-to-real artifacts. Depth is optional via one boolean: set `USE_WRIST_DEPTH = True` to concatenate normalized depth (`clamp(depth_mm / 1000.0, 0.0, 1.0)`, `wrist_in_channels=4`).
   - `global_cam` feeds **3-channel RGB** into a truncated `ResNet-18` (`layer2`) + `SpatialSoftmax`, fused with 49-dim deployable proprioception.
3. **Sub-mm PhysX 5 Contact Fidelity (`insertion_env/task_env.py`, `insertion_env/assets.py`)**
   - `SceneConfig(enable_pcm=False, enable_tgs=True)` + clearance-scaled `contact_offset` (`0.08–0.50 mm`) + 45° flush entry chamfers prevent millimeter-scale phantom penetration spikes and maintain sub-Newton static seating forces (`0.31–0.34 N`).
   - Exact CAD/collision wall gaps verified by `scripts/inspect_collisions.py` and seating checks by `scripts/test_sim.py`: `rj45` `0.100 mm` (`kp_err=0.00 mm`), `molex` `0.100 mm` (`kp_err=0.07 mm`), `usbc` `0.050 mm` (`kp_err=0.10 mm`).
4. **SAPIEN Visuals & Local CPU Vulkan (`llvmpipe`)**
   - SAPIEN ignores per-vertex colors in `.obj` files and applies chalky `roughness=1.0` to default URDF meshes, while `model2.stl` z-fought with `z=0.0`. Replacing connector `.obj` files with multi-material PBR `.glb` (`plug_visual.glb`, `socket_visual.glb`), setting link-level PBR materials in `YAMProAgent._after_init()`, and adding ManiSkill3's textured `table.glb` + tiled floor + 3-point shadows resolved visual fidelity.
   - Using SAPIEN's HDR environment map stalled Mesa `llvmpipe` on CPU (>27s), so `_load_lighting()` uses fast 3-point studio directional lighting (`shadow_map_size=1024`), rendering identically on CPU (`~13 FPS` with all 3 cameras) and GPU. `_setup_scene()` automatically resolves `sapien.render.RenderSystem().device` when `render_backend="cpu"`.

---

## Training Method & Curriculum Design

Instead of brittle end-to-end RL directly from raw images, training uses a **2-stage Teacher–Student pipeline** with **dual curricula** and **multi-stage dense reward shaping**:

### Stage 1 — Privileged Teacher RL (`scripts/train_teacher_ppo.py`)
Vectorized PyTorch **PPO + GAE** (`1,024` parallel GPU envs on T4 / `2,048` on L4, headless `render_backend="none"`, `NUM_STEPS=48`, `UPDATE_EPOCHS=8`, `NUM_MINIBATCHES=32`, `GAMMA=0.95`, `GAE_LAMBDA=0.95`, `ENT_COEF=0.0008 -> 0.0003 -> 0.0001` in Stage-5 polish, `TARGET_KL=0.015 -> 0.010`, separate `actor_opt` (`3e-4 -> 2.5e-5`, grad clip `0.5`) and `critic_opt` (`5e-4 -> 1e-4`, Huber value loss `beta=5.0`, grad clip `1.0`), `RunningNorm` std floor `1e-2`, momentum/`log_std` preservation across same-clearance transitions, `final_observation` truncation bootstrapping, and true episode-end metrics logging) trained on the 101-dim privileged state (`q`, `dq`, `u_filt`, `u_filt - q`, Damiao motor torques, true plug/socket poses, 4-corner keypoint deltas, and simulator contact force) with **compliant delta-around-`q_arm` LPF targets**:

1. **5-Stage 3-Mode Reverse-Reset & Clearance Curriculum (`--clearances`, `--pre-probs`, `--hover-probs`, `--stage-fracs`):**
   - Default `65M` step budget (`STAGE_FRACS = [0.154, 0.154, 0.154, 0.231, 0.307]`: `S1–S3 ~10M`, `S4 ~15M`, `S5 ~20M`) uses a 3-mode reverse reset schedule (`pre`: `0.50 -> 0.15 -> 0.15 -> 0.10 -> 0.00`, `hover`: `0.30 -> 0.30 -> 0.15 -> 0.10 -> 0.00`, full `home`: `0.20 -> 0.55 -> 0.70 -> 0.80 -> 1.00`) while tightening clearance (`[0.40, 0.40, 0.20, 0.10, 0.10] mm` for `rj45`/`molex`, `[0.20, 0.20, 0.10, 0.05, 0.05] mm` for `usbc`). Stages 1–4 advance early once `>= 85%`; Stage 5 runs the full `~20M` budget on `100% full_home` polish.
   - Physics stepping automatically refines from `500 Hz` (`> 0.15 mm`) to **`1,000 Hz`** (`<= 0.15 mm`).
2. **3-Mode Reverse-Reset Task Curriculum:**
   - **Pre-grasped (`MIXED_RESET_PROBS`):** Starts cleanly pinched above the randomized socket (`±35 mm` XY, `±25°` yaw) to learn compliant rim alignment and insertion.
   - **Hover-above-plug (`HOVER_RESET_PROBS`):** Starts with open fingers `35 mm` directly above the randomized table plug (`±25 mm` XY, `±15°` yaw) to bridge table-pickup grasping cleanly under `0.5–1.0 Hz` LPF lag.
   - **Full table pickup (`1 - pre - hover`):** Starts at home pose (`q_home`, `270 mm` away) with the plug on the table so one unified policy performs reach, grasp, lift, transport, and insertion.
3. **Dense Multi-Stage Reward (`insertion_env/task_env.py`):**
   - **Reach, Hover-Approach & Finger-Yaw Alignment (`r_reach + r_approach + r_open_approach`):** Strong `1 - tanh(...)` attraction (`10.0` weight) hovering `45 mm` above the handle until XY-centered (`< 12 mm`), top-down + finger-yaw alignment (`r_approach`), and `+2.0` `r_open_approach` keeping fingers wide open while approaching from `> 16 mm`.
   - **Gripper Closing & Grasp (`r_close + r_grasp`):** Zero-lag LPF + commanded grip reward inside `22 mm` (`3.5`), plus `+6.0` upright grasped bonus and `+4.0` lift reward.
   - **Lift & Decoupled Hover Pre-Alignment (`r_lift + r_align`):** Rewards lifting clear of the table and decouples coarse-to-fine XY alignment (`r_xy`, `15.0` total) + smooth `acos` tilt/yaw shaping (`r_ori`, `12.0` total) from alignment-gated hover height `h_target` (`cavity_depth + 16 mm` when misaligned, `0` when aligned), preventing side-of-socket plunging.
   - **Alignment-Gated Insertion Depth (`r_insert`):** Rewards axial insertion depth (`16.0`) + ultra-fine `200.0`/`800.0` keypoint `tanh` homing (`14.0`) **only** when radial error `< 6 mm` and tilt/yaw error `< 0.18 rad`.
   - **Seated Success & Gentle Penalties:** `+35.0` seated bonus (`/ 50.0` normalized scaling), `-2.0` side-plunge penalty (`radial_err > 6 mm` & below rim), mild `-0.04 * max(0, ||F_contact|| - 15 N)` sim-only jamming penalty, velocity smoothness, and `-2.0` tipped-plug penalty.

### Stage 2 — Dual-Camera Vision Student via DAgger (`notebooks/train_vision_student.ipynb`)
Distills the frozen Stage-1 Teacher into the deployable **ResNet-18 + SpatialSoftmax** policy (`wrist_cam` 3-ch RGB default, `global_cam` 3-ch RGB, and 49-dim proprioception — no wrist F/T sensor) over **4 GPU-batched DAgger rounds** (`beta: 1.0 -> 0.7 -> 0.49 -> 0.343`):
- Trains with PyTorch AMP FP16 using **Teacher action MSE + `0.25 *` 6D relative socket-to-plug pose auxiliary loss** and mild brightness jitter (`0.9–1.1×`).

### Design Rationale
1. **Why RL Teacher -> DAgger Instead of Direct Scripted-IK Imitation:**
   - Rigid IK (`scripts/demo_insertion.py`) jams at `0.10 mm` (`depth = 1.2 / 14.0 mm`) under `0.5–1.0 Hz` LPF lag and cannot generate reactive recovery actions when the vision student drifts into off-nominal contact states during DAgger.
   - An RL Teacher learns closed-loop compliant insertion and error recovery across the perturbed state space, whereas scripted trajectories remain useful only for coarse free-space reaching or optional warm-starting.
2. **Vision Student Perception & Temporal Memory:**
   - **No explicit stage flags:** Dual cameras (`global_cam` + `wrist_cam`) together with 49-dim proprioception (`grip_norm`, `dq_arm`, `lpf_arm - q_arm`, `tau_arm`) implicitly indicate task phase without brittle discrete stage switches.
   - **Short temporal memory upgrade path:** While the baseline runs single-frame ResNet-18 + SpatialSoftmax, stacking the last 6–8 steps of 49-dim proprioception (or adding a lightweight 1-layer GRU before the action head) is the planned low-cost upgrade if tight `0.10 / 0.05 mm` vision rollouts face wrist-camera occlusion during seating or need clearer rim-jam detection without an external wrist F/T sensor.

---

## Google Colab Training Guide (Stage 1 Teacher -> Stage 2 Vision Student)

1. **Stage 1 (Teacher RL on T4/L4 GPU):** Open [`notebooks/train_teacher_ppo.ipynb`](https://colab.research.google.com/github/yzhao334/Insertion_Sim/blob/main/notebooks/train_teacher_ppo.ipynb) in Google Colab (`Runtime -> Change runtime type -> T4 GPU`), mount Google Drive, and click **Runtime -> Run all**. Checkpoints (`teacher_latest.pt`, `teacher_best.pt`, `teacher_s{1..4}_best.pt`) and `metrics.csv` auto-save every `10` updates to `MyDrive/insertion_sim_runs/yam_rj45_teacher_v6/` so disconnected runs automatically resume where they left off, and `AUTO_DISCONNECT = True` frees the GPU on completion.
2. **Stage 2 (Vision Student DAgger):** Once `teacher_best.pt` is saved in Drive, open [`notebooks/train_vision_student.ipynb`](https://colab.research.google.com/github/yzhao334/Insertion_Sim/blob/main/notebooks/train_vision_student.ipynb) on a T4 GPU and click **Runtime -> Run all** to distill the dual-camera `ResNet-18 + SpatialSoftmax` student to `yam_rj45_vision_student_v6/student_best.pt`.
3. **Local Evaluation:** Download `teacher_best.pt` or `student_best.pt` into `checkpoints/` and run `scripts/eval_policy.py` with `--record outputs/eval.mp4`.
4. **Closed-Loop Colab Refinement with Antigravity CLI (`agy`, Drive-Free):** Open [`notebooks/colab_agy_closed_loop.ipynb`](https://colab.research.google.com/github/yzhao334/Insertion_Sim/blob/main/notebooks/colab_agy_closed_loop.ipynb) on a Colab GPU (saves strictly inside `/content/insertion_sim/checkpoints/` with **no Google Drive mounted** and `AUTO_DISCONNECT` off), run Cells 1–3 (plus Cell 3b to resume a saved `.zip`), open the bottom bash **Terminal** tab, run `cd /content/insertion_sim` then `agy`, train through Stage 5 (`0.10 mm`, `100%` `full_home` polish) using [`scripts/train_teacher_ppo.py`](scripts/train_teacher_ppo.py) and [`scripts/diagnose_ckpt.py`](scripts/diagnose_ckpt.py), and run Cell 5 for a 1-click zip download when finished.

---

## Local Setup & Verification (`uv`)

### 1. Fetch `i2rt_yam` upstream reference assets & install dependencies
```bash
mkdir -p reference
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git reference/mujoco_menagerie
git -C reference/mujoco_menagerie sparse-checkout set i2rt_yam

uv sync
uv run python scripts/build_assets.py
```

*(Note for CPU-only WSL2/Linux hosts: state-only physics tests and `inspect_collisions.py` work immediately. To render dual-camera observations or record MP4 videos locally without an NVIDIA GPU, install Mesa software Vulkan once: `sudo apt update && sudo apt install -y libvulkan1 mesa-vulkan-drivers`.)*

### 2. Collision Audit, Physics Verification & Demo
```bash
# 1. Visual + quantitative collision geometry audit (saves docs/collision_audit_*.png)
uv run python scripts/inspect_collisions.py

# 2. ManiSkill3 env, LPF 0.5/1.0 Hz, sub-mm seating & ResNetVisionPolicy checks
uv run python scripts/test_sim.py

# 3. Closed-loop IK pick-and-insert verification at 1.0 Hz and 0.5 Hz LPF (+ MP4/GIF video export)
uv run python scripts/demo_insertion.py --connector rj45 --clearance-mm 0.20 --lpf-cutoff 1.0 --record outputs/demo_rj45.mp4 --record-gif outputs/demo_rj45.gif
uv run python scripts/demo_insertion.py --connector rj45 --clearance-mm 0.20 --lpf-cutoff 0.5

# 4. Inspect physical contact blocking / failure modes & random policy rollouts locally
uv run python scripts/demo_insertion.py --connector rj45 --clearance-mm 0.10 --random-insert --record outputs/demo_blocked_collision.mp4 --record-gif outputs/demo_blocked_collision.gif
uv run python scripts/demo_insertion.py --connector rj45 --clearance-mm 0.10 --misalign-mm 2.5 --record outputs/demo_misalign.mp4
uv run python scripts/eval_policy.py --policy random --connector rj45 --episodes 1 --record outputs/eval_random.mp4

# 5. Evaluate included pretrained Teacher, your own checkpoints, or Stage-2 Vision Student (omit --seed for fresh random rollouts; omit --lpf-cutoff to randomize 0.5-1.0 Hz)
uv run python scripts/eval_policy.py --policy pretrained/yam_rj45_teacher_s5_best.pt --connector rj45 --episodes 10
uv run python scripts/eval_policy.py --policy pretrained/yam_rj45_teacher_s5_best.pt --connector rj45 --episodes 3 --record-episodes 3 --record outputs/eval_rl_teacher.mp4 --record-gif outputs/eval_rl_teacher.gif
uv run python scripts/eval_policy.py --policy checkpoints/student_best.pt --connector rj45 --episodes 10 --record outputs/eval_student.mp4
```
