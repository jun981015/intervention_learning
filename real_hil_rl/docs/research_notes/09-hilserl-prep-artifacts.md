# Scope 09: Offline HIL-SERL prep artifacts already produced (banana-in-pot, UR7e)

## 0. IMPORTANT LOCATION / FRAGILITY WARNING

The task brief assumed these artifacts live under
`/home/theo_lab/Downloads/banana-in-pot-experiments/results/hilserl` and as a published
`Bigenlight/banana_in_pot_hilserl` HF repo. Reality:

- `/home/theo_lab/Downloads/banana-in-pot-experiments/results/hilserl/` contains **only 4 PNGs**:
  `fk_validation.png` (1430x880), `rl_dataset_action_reward.png` (1760x440),
  `reward_classifier/confusion_matrix.png` (540x480), `reward_classifier/training_curves.png`
  (1320x480). No configs, no checkpoints, no scripts here.
- The **actual full artifact set** (configs, reward-classifier checkpoint, URDF, offline RL
  LeRobotDataset, all conversion/build/validate scripts, and all notes/runbooks) is sitting in
  **`~/.local/share/Trash/files/Put_right_banana_in_the_pot-20260707T103848Z-3-001/`**, i.e. it
  was deleted from its original working location
  (`/home/theo_lab/Downloads/Put_right_banana_in_the_pot-20260707T103848Z-3-001/`, which no
  longer exists) and now only survives in the trash can. Two near-duplicate copies exist there:
  - `.../hilserl/` — the full working tree (scripts, logs, `__pycache__`, `outputs/banana_sac/logs/*`, the 51-episode ACT dataset artifacts alongside).
  - `.../hf_upload/models/banana_in_pot_hilserl/` — a curated subset staged for HF upload
    (README.md model card, HILSERL_RUNBOOK.md, config/, reward_classifier/checkpoint/, urdf,
    joint_to_ee.py, build_offline_buffer.py, assets/).
- **No evidence the HF repo `Bigenlight/banana_in_pot_hilserl` was ever actually published**:
  `~/.cache/huggingface/hub/` only has `datasets--Bigenlight--banana_in_pot`,
  `models--Bigenlight--diffusion_banana_in_pot_joint` — no `hilserl` entry, and no network
  fetch was attempted (task scope is read-only local). Treat the "HF-published" framing in the
  task brief as **stale/aspirational**; the actual asset is the local `hf_upload/` staging
  folder in Trash, which itself is one `rm -rf ~/.local/share/Trash` away from gone.
- **ACTION ITEM for the user**: rescue
  `~/.local/share/Trash/files/Put_right_banana_in_the_pot-20260707T103848Z-3-001/hilserl/` (and/or
  the `hf_upload/models/banana_in_pot_hilserl/` curated copy) out of Trash into
  `real_hil_rl/` or a permanent location before it is lost. This is the single most important
  actionable finding of this scope.

Also found: `/home/theo_lab/Downloads/banana-in-pot-experiments/` is a **separate, more complete
sibling repo** (has its own `.git`, `.gitmodules` with a `gello_software` submodule already
wired in, `REPRODUCIBILITY_PLAN.md`, `EXPERIMENT_LOG.md`, `deploy_ur_act.py`,
`convert_to_lerobot_ee.py`/`convert_to_lerobot_ee_action.py`, `validate_ee_dataset.py`,
`eval_offline.py`). This repo is presumably where all the offline-prep work (Agents A-E in the
notes below) actually happened; `intervention_learning` is a separate destination repo per the
project's mandated structure. Worth cross-referencing but out of this scope's remit.

---

## 1. The offline HIL-SERL prep bundle — what exists, in detail

Everything below is from `~/.local/share/Trash/files/Put_right_banana_in_the_pot-20260707T103848Z-3-001/hilserl/` (full tree) with the `hf_upload/models/banana_in_pot_hilserl/` curated copy noted where it differs. This was built by a 5-agent effort (A: config/API spec, B: reward classifier, C: offline buffer builder, D: joint↔EE kinematics, E: full train config), fully documented in per-agent notes files.

### 1.1 Reward / success classifier — `reward_classifier/`

- **Files**: `checkpoint/config.json` + `checkpoint/model.safetensors` (29,085,260 bytes total
  checkpoint; only `model.safetensors` is the trained weights — most of that is the frozen
  ResNet10 backbone weights baked into the safetensors even though only the head trains),
  `train_reward_classifier.py`, `metrics.json`, `training_curves.png`, `confusion_matrix.png`,
  `train.log`, `NOTES.md`.
- **Architecture**: `lerobot.rewards.classifier.modeling_classifier.Classifier`
  (`PreTrainedRewardModel`), config class `RewardClassifierConfig`
  (`rewards/classifier/configuration_classifier.py:24`). Concrete checkpoint config:
  `model_name="lerobot/resnet10"`, `model_type="cnn"`, `num_cameras=2`, `num_classes=2`,
  `hidden_dim=256`, `latent_dim=256`, `image_embedding_pooling_dim=8`, `dropout_rate=0.1`,
  `learning_rate=1e-4`, `weight_decay=0.01`, `grad_clip_norm=1.0`,
  `normalization_mapping={"VISUAL":"MEAN_STD"}`, `input_features`: `observation.images.cam1` and
  `observation.images.cam2`, both `VISUAL [3,128,128]`.
  - **Quirk (cited: `modeling_classifier.py:203-209`)**: `_get_encoder_output` runs the whole
    per-camera ResNet10 encoder under `torch.no_grad()` — only `classifier_head` trains
    (`_build_classifier_head`, line 181). ~**2.36M trainable params**; encoder features are
    effectively frozen/random-ish w.r.t. this task. Binary head, single logit,
    `BCEWithLogitsLoss` (`forward`, line 247).
- **Labeling scheme** (all 51 demos are pure successes, so negatives are synthesized per
  episode, ordered by `frame_index`):
  - POSITIVE (`next.reward=1`): last **15%** of frames **AND** `observation.state[6] < 0.20`
    (gripper re-opened / released).
  - NEGATIVE (`next.reward=0`): first **55%** of frames.
  - EXCLUDED: 55–85% transport/hover margin (ambiguous banana-over-pot-not-yet-released).
  - Counts: 13,887 labeled frames of 21,524 total → 2,073 positive / 11,814 negative.
  - Split **by episode** (no adjacent-frame leakage): val = episodes `[4,14,24,34,44]`
    (233 pos / 1,143 neg = 1,376 frames, natural ratio). Train negatives subsampled 1:1 vs.
    positives → 1,840/1,840 = 3,680 balanced train frames.
- **Results** (8 epochs, AdamW lr 1e-4, batch 32, RTX 3060):
  val accuracy **99.49%**, precision 0.979, recall 0.991, F1 0.985, train accuracy (balanced)
  100%. Confusion matrix (val, threshold 0.5): TP=231, TN=1138, FP=5, FN=2.
  Exact numbers in `metrics.json` (`val_accuracy: 0.9949127906976745`, etc.).
- **Deploy threshold**: `success_threshold=0.7` (not the training-eval 0.5) for release-boundary
  safety margin — set in `train_hilserl_ur7e.json`'s
  `env.processor.reward_classifier.success_threshold`.
- **Known limitation (explicit, in NOTES.md and README.md), matches task brief**: *no true
  failure episodes*. Negatives are early-task (approach/grasp) frames, not genuine failures
  (dropped banana, missed grasp, wrong banana in pot). The classifier reliably separates
  "task complete" vs "task in progress" but has **never seen a real failure of a
  completed-looking state** → expect overconfidence / false positives on OOD near-miss end
  states. Documented recommendation: **record a handful of real failure/near-miss episodes
  early in online HIL-SERL** to harden it. Also: the excluded 55–85% margin means the decision
  boundary right at the release moment is uncalibrated (motivates the 0.7 threshold).
- **Wiring into HIL-SERL**: `make_processors` in `gym_manipulator.py:469-481` appends
  `RewardClassifierProcessorStep` (`processor/hil_processor.py:553`) to the env pipeline iff
  `env.processor.reward_classifier.pretrained_path` is set; at each step it runs
  `predict_reward(images, threshold)`; success sets `reward=success_reward` and (if
  `terminate_on_success`) `done=True` (`hil_processor.py:586-633`). Loaded via
  `Classifier.from_pretrained(pretrained_path)` (a **directory** path, not a file).

### 1.2 Offline RL demo buffer — `banana_rl_lerobot/` (54 MB on disk, not shipped to HF; rebuildable)

- **Built by** `build_offline_buffer.py` (335 lines) from the source demo dataset
  `banana_in_pot_lerobot` (51 teleop demos via **GELLO** leader arm, per README hardware table:
  UR7e + GELLO + RealSense D435 (cam1) + D435if (cam2), 1280x720@30fps RGB-only). **Validated by**
  `validate_offline_buffer.py` (72 lines, acceptance test).
- **repo_id** `theo/banana_in_pot_rl`, LeRobot **v3.0**, `fps=30`, **51 episodes, 21,524 frames**
  (1:1 with source). `meta/info.json` schema (verbatim feature block read from disk):
  - `observation.state` float32 `[7]`, names `["ur_q1"..."ur_q6","grip_pos"]` — raw absolute UR
    joint positions (rad) + gripper position. **Deliberately kept as raw joints** (not EE) because
    the online env's base observation is `agent_pos` = motor-bus joint positions
    (`gym_manipulator.py:169-177`) with all `ObservationConfig add_*` flags False by default
    (`envs/configs.py:266-268`) — i.e. state stays 7-dim joint space even though action is EE.
  - `observation.images.cam1` / `cam2`: video, stored HWC `[128,128,3]`, decoded CHW
    `[3,128,128]` float `[0,1]`, AV1 codec, full-frame resize (**no crop**).
  - `action` float32 `[4]`, names `["delta_x","delta_y","delta_z","gripper"]`.
  - `next.reward` float32 `[1]` — reward-classifier probability thresholded at 0.7 → {0.0,1.0}.
  - `next.done` bool `[1]` — True at success onset AND at episode end.
  - Standard LeRobot bookkeeping columns present: `timestamp`, `frame_index`, `episode_index`,
    `index`, `task_index`.
- **Action construction** (the reusable EE-delta recipe): `action[t] = [(p_{t+1}-p_t)/step_size,
  gripper_class]` where `p_t` = **FK(dataset joints)**, `step_size = 0.05 m` on all 3 axes,
  `gripper_class ∈ {0=close, 1=stay, 2=open}` derived from `grip_pos` transitions (not the
  NaN-prone raw `grip_cmd`). Rationale for FK(joints) over raw h5 `tcp_pose`: online deploy's
  reference pose is `FK(current joints)` recomputed every step
  (`EEReferenceAndDelta`, `use_latched_reference=False`, `gym_manipulator.py:507`), so FK(joints)
  reproduces exactly what the policy must predict, and is frame-aligned to state/images with no
  async-stream interpolation. Last frame of each episode: `action=[0,0,0,stay]` (no successor).
- **Action distribution** (21,524 frames, from `action_reward_stats.json`): xyz normalized
  deltas min≈`[-0.251,-0.365,-0.315]`, max≈`[0.197,0.403,0.448]`, q01≈`[-0.086,-0.178,-0.126]`,
  q50≈`[0.003,-0.001,-0.010]`, q99≈`[0.086,0.183,0.210]`; **`|Δ|>1` fraction = 0.0** (all deltas
  comfortably inside tanh `[-1,1]` at step_size=0.05m). Gripper class counts: close=245,
  stay=21,046, open=233 (brief grasp+release events per demo, as expected).
- **Reward/done construction**: `next.reward` = classifier prob>0.7 run over each frame's two
  128x128 images (MEAN_STD normalized with source dataset stats). `next.done=True` at first
  success frame of each episode + at last frame. **50 of 51 episodes** produced a success onset
  (1 episode never crosses 0.7 — consistent with the excluded 55-85% margin caveat); that episode
  still ends with `done=True, reward=0` at its last frame. Post-onset frames keep `reward=1,
  done=False` (documented as an accepted caveat — "extra stationary-success demo transitions").
- **Acceptance test result** (`validate_offline_buffer.py`, run on a 12-episode/5,296-frame
  subset due to RAM, see below): loads via plain `LeRobotDataset` AND via
  `ReplayBuffer.from_lerobot_dataset(state_keys=["observation.state","observation.images.cam1",
  "observation.images.cam2"], capacity=..., device, storage_device="cpu",
  optimize_memory=True)` — **PASS**. Sampled `BatchTransition(256)` shapes:
  `observation.state (256,7)`, `observation.images.cam1/cam2 (256,3,128,128)`,
  `action (256,4)` range `[-0.219, 2.000]` (2.0 = gripper "open" class baked into the same
  tensor — note this means the raw `action` tensor mixes a tanh-range continuous part with a
  class-index gripper value in the same array), `reward (256,)` in `[0,1]` (~20% positive),
  `done (256,)` (~0.4% True), `truncated` all 0.
- **RAM gotcha (important for planning the real system's learner machine)**:
  `ReplayBuffer.from_lerobot_dataset` (`buffer.py:610-731`) **eagerly materializes every
  transition** (incl. decoded float32 next-state images) into a Python list before filling
  storage. Full 21,524-frame × 2×(3×128×128) buffer peaks at **~25 GB host RAM**; this **OOM-killed**
  on a 31 GB box (only after the conversion loop hit 100%, i.e. schema was proven correct first).
  Documented mitigations: run on ≥48 GB RAM, subset via `--dataset.episodes='[...]'`, or lower
  `offline_buffer_capacity`.

### 1.3 UR7e kinematics — `joint_to_ee.py` + `ur7e.urdf` + `fk_validation.png`

- **FK implementation**: hand-built directly from `ur_description`'s
  `/opt/ros/jazzy/share/ur_description/config/ur7e/default_kinematics.yaml` joint origins (each
  joint = fixed RPY+XYZ transform × Rz(θ), chained shoulder→wrist_3), **placo-free** (usable
  offline without the IK dependency). Base frame = `base_link`, **no extra Rz(π) flip**, **no
  tool offset** (flange↔TCP solve over the data returned ≈identity, ‖t‖≈4mm/≈0.4° — the recorded
  `tcp_pose` IS the flange).
- **Validation** (all 51 takes, 42,833 samples, `python hilserl/joint_to_ee.py`):
  - near-static subset (‖q̇‖<0.02 rad/s, n=1,884): pos err **median 0.85mm**, mean 7.2mm,
    p95 38.9mm; rot err **median 0.16°**.
  - all samples: pos err median 28.0mm, mean 40.7mm, p95 129.8mm.
  - The larger moving-frame error is attributed to async logging-stream timing jitter between
    `ur_joint_states` (609 samples) and `tcp_pose` (608 samples) per take (correlates 0.61 with
    joint speed), **not** an FK/model error — a global time-shift scan reduced but didn't zero it.
  - Conclusion used downstream: use recorded `tcp_pose` directly as EE ground truth where
    available; FK is validated as accurate for **online IK** purposes.
- **Deploy-side IK** (robot-only, not run yet): `placo` (Pinocchio wrapper) via
  `model/kinematics.py`'s `RobotKinematics.inverse_kinematics` — damped least-squares frame task,
  warm-started, `position_weight=1.0`, `orientation_weight=0.01` (position-dominant, matches the
  3-DoF-position-only task since rotation is held fixed / hard-wired to 0 in this action space).
  I/O in **degrees**. `require_package("placo")` enforced at `kinematics.py:59`; **not installed
  anywhere yet** (robot-PC install item).
- **URDF**: pre-generated at `hilserl/ur7e.urdf` via
  `xacro /opt/ros/jazzy/share/ur_description/urdf/ur.urdf.xacro ur_type:=ur7e name:=ur7e`.
  IK target frame = **`tool0`** (offset-free flange; matches the "recorded TCP == flange"
  finding above). No `gripper_frame_link` in the default URDF — if a real gripper mount changes
  the TCP, either add that link or keep using `tool0` if it stays offset-free.

### 1.4 Full SAC/RLPD train config — `config/train_hilserl_ur7e.json` (verbatim key values)

Parses as `TrainRLServerPipelineConfig` (`lerobot/rl/train_rl.py:30`, subclasses
`TrainPipelineConfig`). Full JSON read from disk; key fields:

- **Top-level**: `output_dir="hilserl/outputs/banana_sac"`, `job_name="banana_hilserl_ur7e"`,
  `seed=1`, `batch_size=256`, `steps=100000`, `log_freq=500`, `save_freq=5000`,
  `mixer="online_offline"`, **`online_ratio=0.5`** (RLPD 50/50 online/offline mix — matches task
  brief exactly).
- **`dataset`**: `repo_id="theo/banana_in_pot_rl"`, `root=".../hilserl/banana_rl_lerobot"`
  (absolute path baked in from the old Downloads location — **will need updating** to wherever
  the buffer is rescued to), `use_imagenet_stats=false`.
- **`algorithm` (SAC)**: `actor_lr=critic_lr=temperature_lr=3e-4`, **`discount=0.99`**,
  `use_backup_entropy=true`, `critic_target_update_weight=0.005`, **`num_critics=2`**,
  `num_subsample_critics=null`, critic/discrete-critic nets `hidden_dims=[256,256]`,
  `activate_final=true`, `temperature_init=0.01`, `target_entropy=null`, `utd_ratio=2`,
  `policy_update_freq=1`, `grad_clip_norm=10.0`, `use_torch_compile=false`.
- **`policy` (gaussian_actor)**: `device="cuda"`, `storage_device="cpu"` (CPU-side buffer storage
  — noted as necessary because a 12GB GPU can't hold the offline image buffer),
  `vision_encoder_name="lerobot/resnet10"`, `freeze_vision_encoder=true`,
  `image_encoder_hidden_dim=32`, `shared_encoder=true`, `num_discrete_actions=3`,
  `image_embedding_pooling_dim=8`, `state_encoder_hidden_dim=256`, `latent_dim=256`,
  `online_steps=1000000`, `online_buffer_capacity=100000`, `offline_buffer_capacity=25000`,
  `async_prefetch=false`, `online_step_before_learning=100`,
  `normalization_mapping={"VISUAL":"MEAN_STD","STATE":"MIN_MAX","ENV":"MIN_MAX","ACTION":"MIN_MAX"}`.
  - `input_features`: `observation.state STATE[7]`, `observation.images.cam1/cam2 VISUAL[3,128,128]`.
  - `output_features`: `action ACTION[3]` (**3, not 4** — continuous xyz only; gripper is a
    separate discrete head via `num_discrete_actions=3`; the stored dataset action is 4-dim but
    the SAC critic slices `actions[:, :-1]` for the continuous part per the README).
  - `dataset_stats.observation.state`: **min** `[2.506379,-2.391092,1.200254,-3.141332,
    -2.102934,-4.914474,0.0118]`, **max** `[3.561876,-1.021552,2.487616,-1.266623,-1.415739,
    -1.831519,0.898]` (rad, from the actual demo data range — these are UR7e joint-limit-style
    bounds specific to this task's workspace, reusable as a sanity check for the real deployment
    but not a substitute for tuned safety bounds).
  - `actor_network_kwargs.hidden_dims=[256,256]`, `policy_kwargs`: `use_tanh_squash=true`,
    `std_min=-5, std_max=2, init_final=0.05` (note: differs from the code-default doc snippet in
    HILSERL_CONFIG_NOTES.md which cites default `std_min=1e-5,std_max=10.0` — this run overrides
    them).
  - `actor_learner_config`: `learner_host="127.0.0.1"`, `learner_port=50051`,
    `policy_parameters_push_frequency=4`. `concurrency`: `actor="processes"`,
    `learner="processes"`.
- **`env` (HILSerlRobotEnvConfig, type="gym_manipulator")**: `name="real_robot"` (must not be
  `"gym_hil"` to get the real pipeline), `fps=30`, `task="put right banana in the pot"`,
  `robot=null`, `teleop=null` (placeholders — **robot-only, must be filled for the real UR7e +
  GELLO/gamepad**).
  - `processor.control_mode="gamepad"` (⚠ config assumes **gamepad** teleop for interventions,
    not GELLO directly — GELLO was only used for offline demo collection per the README hardware
    table; the real system's GELLO-based intervention scheme is a deliberate deviation from this
    config and will need a new `control_mode`/teleop wiring).
  - `processor.max_gripper_pos=100.0`.
  - `processor.observation`: all `add_*_to_observation` flags **false**, `display_cameras=false`.
  - `processor.image_preprocessing`: `crop_params_dict=null`, `resize_size=[128,128]`.
  - `processor.gripper`: `use_gripper=true`, `gripper_penalty=0.0`.
  - `processor.reset`: `fixed_reset_joint_positions=[3.05,-1.60,1.90,-1.85,-1.55,-3.30,0.02]`
    (rad; "from dataset joint-range mid" — a **placeholder**, must be verified on real arm),
    `reset_time_s=5.0`, `control_time_s=20.0` (→ `max_episode_steps=600` at fps=30),
    `terminate_on_success=true`.
  - `processor.inverse_kinematics`: `urdf_path=".../hilserl/ur7e.urdf"`,
    `target_frame_name="tool0"`, `end_effector_bounds.min=[-0.6,-0.6,0.0]`,
    `.max=[0.6,0.6,0.6]` (m, base frame — **placeholder**, "MUST be tuned against the real arm"),
    `end_effector_step_sizes.x=y=z=0.05` (**must stay 0.05** — offline actions were computed as
    TCP-delta ÷ 0.05; changing this desyncs the offline demo actions from the online action
    space).
  - `processor.reward_classifier`: `pretrained_path=".../hilserl/reward_classifier/checkpoint"`,
    `success_threshold=0.7`, `success_reward=1.0`.
  - `features`/`features_map`: mirrors `input_features`, plus `action ACTION[4]` here (note: the
    **env**-level `action` feature is 4-dim, matching the raw buffer, vs the **policy**
    `output_features.action` being 3-dim — the split point between "policy predicts 3-dim
    continuous + discrete gripper head" vs "env/dataset stores a flattened 4-dim action" is a
    detail to replicate carefully when wiring the real robot).
  - `wandb.enable=false`, `wandb.project="banana_in_pot_hilserl"`.
- **End-to-end offline validation already run** (per README/RUNBOOK): `python -m lerobot.rl.learner`
  (dry-run, `config/dryrun_validate_learner.py`) built the SAC policy (**2.76M trainable / 7.67M
  total params**), loaded the offline buffer via `ReplayBuffer.from_lerobot_dataset`, opened its
  gRPC server on `127.0.0.1:50051`, and **idled at the online-buffer gate**
  (`len(online_buffer)=0 < online_step_before_learning=100`, `learner.py:412-413`) — i.e.
  config-parse → policy/critic build → offline-buffer load → gate, all validated without hardware.

### 1.5 Generic (non-banana) LeRobot HIL-SERL config schema — `/home/theo_lab/lerobot/hilserl_configs/`

Two files, **Franka Panda sim (gym_hil) examples**, not UR7e/banana-specific — useful only as the
"vanilla" reference schema the task brief mentions:
- `gym_hil_keyboard_train.json`: SAC config for `PandaPickCubeKeyboard-v0`, `discount=0.97`,
  `num_critics=2`, `utd_ratio=2`, `online_ratio=0.5`/`mixer="online_offline"`, `policy` action
  shape `[3]`, `observation.state` shape `[18]` (7 joint angles + 6 force/torque channels
  clamped ±100 + 4 gripper/task extras + object pose), images `[3,128,128]` front+wrist,
  `env.type="gym_manipulator"`, `env.name="gym_hil"`, `control_mode="keyboard"`.
- `gym_hil_keyboard_interactive.json`: matching interactive/recording config (`mode=null`,
  `num_episodes_to_record=5`, `add_joint_velocity_to_observation=true`).
These confirm the `TrainRLServerPipelineConfig`/`HILSerlRobotEnvConfig` schema is shared across
sim and real (`env.name` switches `"gym_hil"` vs `"real_robot"`), consistent with the banana
config's structure.

---

## 2. EE-action LeRobot dataset validator — `validate_ee_dataset.py` (Downloads/banana-in-pot-experiments, 197 lines)

This is a **separate** artifact from the HIL-SERL RL buffer above: it validates a plain
**imitation-learning** EE-action LeRobot dataset (`banana_in_pot_ee_action_lerobot`,
repo_id `theo/banana_in_pot_ee_action`) built by a sibling `convert_to_lerobot_ee_action.py`
converter — likely feeding an EE-space ACT/diffusion policy rather than HIL-SERL directly, but
schema-relevant since HIL-SERL will also need an EE-pose state representation option.

- **Schema** (10-dim, richer than the RL buffer's 7-dim joint state):
  `observation.state` / `action` both float32 `[10]`, names
  `["x","y","z","r1","r2","r3","r4","r5","r6","grip_pos"/"grip"]` — i.e. **3D position + 6D
  rotation representation (Zhou et al. rotation-6D, not quaternion) + 1D gripper**. Built via
  `C.build_ee_arrays(xyz, quat, gp, gc)` and `C.rot6d_to_matrix_gs` (Gram-Schmidt 6D→matrix) /
  `C.quat_to_rot6d` in `convert_to_lerobot_ee_action.py`.
- **8 validation checks**, all with concrete numeric gates (useful as a template for the real
  system's own dataset validators):
  1. counts: `51 episodes`, `21524 frames`, `fps=30`, `min_len>=231`, eval holdout = last
     `ceil(51*0.117)=6` episodes → `[45..50]`.
  2. shapes/dtypes/names as above.
  3. no NaN/Inf in action+state.
  4. 6D-rotation round-trip: Gram-Schmidt-reconstructed rotation matrix vs. quaternion-derived
     rotation matrix, tolerance `1e-5` on `max|R_gs-R_quat|`, `max|det-1|`, and
     `max|stored6d - quat6d|`.
  5. **shift correctness**: `action[k][0:9] == pose9[k+1]` for `k<N-1`, with boundary repeat
     `action[N-1][0:9]==pose9[N-1]`; `state[k][0:9]==pose9[k]` (bit-exact, `np.array_equal`) —
     i.e. action is a **next-pose target, not a delta**, in this EE dataset (differs from the RL
     buffer's normalized-delta action!).
  6. **continuity**: within-episode `||Δxyz||` must have p99.9 < 50mm and max < 100mm; isolated
     ~50mm spikes are explicitly tolerated as "documented robot-stream dropouts" (75-280ms gaps).
  7. per-dim stats populated, flags any dim with `range < 1e-3` (degenerate/frozen dimension
     detector).
  8. gripper sanity: action gripper must be bimodal (≥95% of frames within 0.05 of {0, max}, with
     both ends represented >5%); state `grip_pos` must lie in `[-1e-6, 0.95]`.
- **Implication**: this is a solid template to adapt for a `real_hil_rl/` dataset-validation
  script, but note its action semantics (**absolute next-pose, 9D pose6d+3D... actually 9 = 3
  pos + 6 rot, plus 1 gripper = 10**) are **different** from the RL buffer's
  **normalized-delta-÷-step_size, 3D xyz + discrete gripper class** semantics used in
  `train_hilserl_ur7e.json`. Do not conflate the two action spaces when reusing code.

---

## 3. Implications for the real UR7e + GELLO HIL-SERL system

### Reusable as-is / near-as-is
- **Reward classifier checkpoint** (`reward_classifier/checkpoint/`): directly loadable via
  `Classifier.from_pretrained(path)` and pointable from
  `env.processor.reward_classifier.pretrained_path`. Camera preprocessing (128x128, MEAN_STD)
  must match at inference. This is the single most valuable ready-to-use artifact — training a
  vision success classifier from scratch is expensive; this one is 99.49% val-accurate on the
  actual task/scene.
- **UR7e URDF + FK code** (`ur7e.urdf`, `joint_to_ee.py`): validated to sub-mm at rest; reusable
  directly for `inverse_kinematics.urdf_path` and as an offline FK sanity-checker independent of
  `placo`.
- **`train_hilserl_ur7e.json`** as a **starting template** for the real config — SAC
  hyperparameters (`num_critics=2`, `discount=0.99`, `utd_ratio=2`, `online_ratio=0.5`,
  `temperature_init=0.01`) are sound RLPD/HIL-SERL defaults and don't need real-robot data to
  validate.
- **Offline demo buffer schema** (7D joint state / 4D EE-delta-action / reward / done columns) —
  the *schema* and *conversion recipe* (FK-of-own-joints → normalized delta) are reusable evidence
  for how to build the buffer from any future/expanded demo set, even though the actual
  `banana_rl_lerobot/` buffer would need rebuilding if the demo set changes (e.g. once GELLO-based
  online interventions start contributing new transitions).
- **`validate_ee_dataset.py`'s 8-check pattern** — good template for a real-system dataset
  validation gate.

### Must be redesigned for the real system
- **`env.processor.control_mode="gamepad"` / `teleop`**: the whole config assumes gamepad-based
  intervention takeover, per stock LeRobot HIL-SERL. The project's actual intervention path is
  **GELLO leader arm** with the bumpless/relative EE-delta or joint-delta takeover scheme — this
  is a **new control_mode / teleop integration** that doesn't exist in this artifact set at all.
  `env.robot` / `env.teleop` are literally `null` placeholders here; GELLO wiring (via
  `gello_software` submodule) is 100% new work.
  - **CRITICAL cross-check for the user's bumpless-takeover fix**: `EEReferenceAndDelta` runs
    with `use_latched_reference=False` (`gym_manipulator.py:507`), meaning the reference pose is
    **`FK(current joints)` recomputed every step** — this is actually already close in spirit to
    the "relative/delta from current pose" idea (deltas are always relative to the *current*
    measured robot pose, not a stale target). But this governs the **policy's own EE-delta
    actions**, not the human-intervention handover path — the intervention plumbing
    (`InterventionActionProcessorStep`, `AddTeleopActionAsComplimentaryDataStep`) is a separate
    step in the pipeline (`gym_manipulator.py:486-523` step order) and stock LeRobot HIL-SERL
    does not appear (from what's in this bundle) to solve the GELLO torque-free
    pose-mismatch-at-takeover problem — it assumes a gamepad/keyboard teleop device that has no
    "current arbitrary pose" issue to begin with. This confirms the task brief's framing: the
    bumpless-takeover logic is genuinely new work, not something to find pre-solved in this
    prep bundle.
- **`observation.state` = 7D raw joints** vs the EE-action-dataset's 10D EE-pose+6D-rot+gripper:
  two different state conventions exist across the artifacts (RL buffer keeps joints because
  online `agent_pos` defaults to joints; the separate `validate_ee_dataset.py`/`convert_to_lerobot_ee_action.py` pipeline uses full EE pose). Need one explicit decision for the real system and update `policy.input_features["observation.state"].shape` + the offline buffer consistently if EE-pose state is adopted (noted explicitly as a TODO in `rl_dataset_notes.md`).
- **Action space split**: buffer stores 4D `[delta_x,delta_y,delta_z,gripper_class]`; policy
  `output_features.action` is 3D continuous + `num_discrete_actions=3` gripper head; env-level
  `features.action` is 4D. Getting this 3-vs-4 split consistent across `real_hil_rl/` config,
  buffer builder, and the real actor pipeline is a subtle wiring point to get right.
- **Workspace safety values are explicit placeholders**: `end_effector_bounds`,
  `fixed_reset_joint_positions`, `control_time_s` all marked "MUST be tuned against the real arm"
  in `HILSERL_RUNBOOK.md` §3 — none of this is real-robot-validated yet.
- **Robot-side install gap**: `grpcio` (actor↔learner transport), `placo` (IK), `ur_rtde` (UR I/O)
  are **not installed anywhere** per the runbook — none of this offline prep touched hardware or
  transport at all.

### Risky / unknown
- **Reward classifier overconfidence on near-misses** — explicitly flagged, matches the task
  brief's known limitation verbatim. Concretely risky in online HIL-SERL because a
  false-positive `reward=1`+`terminate_on_success=True` will end an episode and reward a bad
  outcome, actively corrupting the online replay buffer. Mitigation already documented: record
  real failure/near-miss episodes early.
  - **Note this must presumably be repeated/extended for GELLO-intervention data** too, since a
    corrective GELLO episode that's interrupted mid-task will produce more near-miss frames — an
    argument for prioritizing this classifier-hardening step early in real-robot bring-up rather
    than deferring it.
- **25GB RAM eager-materialization issue** in `ReplayBuffer.from_lerobot_dataset` — will recur
  and get *worse* once the online RLPD buffer (`online_buffer_capacity=100000`) also fills;
  budget real learner-machine RAM accordingly (≥48GB recommended in the runbook) or patch/avoid
  the eager-materialization path.
- **`std_min=-5, std_max=2` policy_kwargs override** in `train_hilserl_ur7e.json` doesn't match
  the code-default documented in `HILSERL_CONFIG_NOTES.md` (`std_min=1e-5, std_max=10.0`) — an
  unexplained override worth double-checking against actual `GaussianActorConfig` semantics
  before reuse (possibly a log-std range in different units — verify, don't assume it's a typo).
- **Fragility of the source artifacts themselves** — currently living only in `~/.local/share/Trash/`, one trash-empty away from permanent loss (see §0).
