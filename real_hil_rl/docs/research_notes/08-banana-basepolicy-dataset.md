# 08 — Banana base policy + dataset analysis for HIL-SERL/RLPD integration

Source repo analyzed: `/home/theo_lab/Downloads/banana-in-pot-experiments` (git repo, not yet part
of `intervention_learning`). Task: "put the right banana in the pot", UR7e + GELLO teleop, 51
episodes / 21,524 frames / 30 fps (~12 min), dual RGB cam (`cam1`,`cam2`, native 720×1280, AV1).

---

## 1. Base policy families that exist (all trained on the SAME 51-ep dataset)

Three policy families, all `lerobot==0.6.1` (pinned @ `8a74e0a`), all trained/evaluated with the
identical **overfit-diagnostic methodology**: hold out last 6/51 episodes (eps 45–50,
`--dataset.eval_split=0.117`) as true val split, watch held-out `eval_loss` AND open-loop rollout
MAE (`eval_offline.py`, teacher-forced replay of held-out episodes through `policy.select_action`).

### 1a. ACT (Action Chunking Transformer) — JOINT space
- `Bigenlight/act_banana_in_pot` on HF. ResNet18 backbone + VAE, `chunk_size=100`,
  `n_action_steps` set at deploy time (see §5, receding-horizon k=30).
- `observation.state` (7,) = UR q1..q6 (rad) + `grip_pos`.
- `action` (7,) = absolute joint targets cmd1..cmd6 + `grip_cmd`.
- Cameras resized on-the-fly 360×640 (Resize-only image_transform, NOT baked into the saved
  preprocessor — deploy code must replicate it, see `docs/DEPLOY_REPO_DECISION.md` §3 Process B).
- Train: batch 8, AdamW lr 1e-5 constant, ImageNet-pretrained backbone, RTX3060 12GB (~4.7GB,
  ~3.9 step/s). Trained to 80k steps (all 51 eps, deploy model) and separately to ~45k on a true
  45/6 split for the overfit check.
- Result: **held-out `eval_loss` and open-loop MAE AGREE** — best ≈30k, poseMAE ≈0.098 rad,
  gripAcc ~0.92-0.94. No destructive overfitting either way. `docs/ACT_OVERFIT_DIAGNOSIS.md`,
  `docs/ACT_RESULTS.md`.
- `deploy_ur_act.py` (root, 241 lines) is a full reference inference skeleton for the real UR arm
  via `ur_rtde` (`RTDEControlInterface`/`RTDEReceiveInterface`): loads
  `ACTPolicy.from_pretrained(CHECKPOINT)`, `make_pre_post_processors(policy_cfg=..., pretrained_path=...)`,
  30 Hz `servoJ` loop with explicit safety: `FIRST_JUMP_LIMIT=0.15` rad abort, `MAX_STEP_PER_TICK=0.08`
  rad/tick clamp, joint-limit clamp. **This is directly reusable as the pattern for a real-world
  HIL-SERL actor's policy-inference step** (though the actual deploy path chosen was ROS2/GELLO-bridge
  based, see §5, not this raw rtde skeleton).

### 1b. Diffusion Policy — JOINT (7-D) and EEF (10-D) legs
- JOINT: `Bigenlight/diffusion_banana_in_pot_joint` — **the deployed model** (7-D, same schema as
  ACT joint). Trained 80k steps, `n_obs_steps/horizon/n_action_steps=2/64/32`,
  `drop_n_last_frames=31` (NOT the hardcoded default 7 — that default only fits horizon=16), Resize
  360×640, crop-augmentation OFF (kept comparable to ACT). Best checkpoint by open-loop MAE = 80k
  (poseMAE 0.0845 rad, gripAcc 0.953).
- EEF: `Bigenlight/diffusion_banana_in_pot_ee` — 10-D EE-action variant (see §2c), trained to
  100k, best = 80k–100k plateau (poseMAE 0.0367 own-scale units — NOT comparable to JOINT's rad
  units — gripAcc 0.966 @100k). **Explicitly flagged "research artifact — needs IK, not wired to
  the robot."**
- **Headline finding (both legs, and reconfirmed for FM below): held-out denoising `eval_loss`
  RISES while open-loop rollout MAE improves-then-plateaus — `eval_loss` is a misleading
  overfit/checkpoint-selection signal for diffusion/flow policies.** Score noise-prediction at
  random timesteps ≠ sampled-action accuracy. Always select checkpoints by open-loop MAE.
  `docs/DIFFUSION_JOINT_OVERFIT.md`, `docs/DIFFUSION_EE_OVERFIT.md`.

### 1c. Flow-Matching — JOINT (7-D) only, BEST of the three families
- `Bigenlight/flow_matching_banana_in_pot_joint` — lerobot `multi_task_dit` policy,
  `--policy.objective=flow_matching` (rectified/conditional flow-matching action head, DiT
  transformer, CLIP ViT-B/16 vision+text conditioning). Only non-VLA train-from-scratch
  flow-matching policy in lerobot 0.6.1 (pi0/pi0_fast/pi05/smolvla/evo1 need heavy pretrained VLM
  backbones). `n_obs_steps=2, horizon=32, n_action_steps=24`, hidden_dim=512, 6 layers, lr 2e-5
  cosine, batch 8, 100k steps. **Image override: resize-only 224×224 (CLIP hard requirement),
  crop OFF.**
- Same JOINT (7,) obs/action schema as ACT/Diffusion-JOINT.
- Best checkpoint (open-loop) = **70k, poseMAE 0.0735 rad, gripAcc ~0.96** — beats Diffusion
  (0.0845@80k) by ~13% and ACT (~0.098@30k) by ~25%. **This is the single best base-policy
  candidate on JOINT-space open-loop accuracy.** `docs/FM_JOINT_RESULTS.md`,
  `docs/FM_JOINT_MODEL_CARD.md`.
- Same `eval_loss`-vs-open-loop divergence reproduces a 3rd time (val loss 0.089min@6k → 0.233@100k
  while poseMAE keeps improving to 70k) — reinforces "never select by eval_loss" as a structural
  property of denoising/flow objectives, not a one-off.

### Summary table (JOINT space, comparable radian poseMAE)
| policy | best poseMAE (rad) | @ckpt | best gripAcc | HF repo |
|---|---|---|---|---|
| Flow-matching (`multi_task_dit`) | **0.0735** | 70k | ~0.96 | `Bigenlight/flow_matching_banana_in_pot_joint` |
| Diffusion Policy | 0.0845 | 80k | 0.953 | `Bigenlight/diffusion_banana_in_pot_joint` |
| ACT | ~0.098 | 30k | ~0.94 | `Bigenlight/act_banana_in_pot` |

---

## 2. Dataset variants (all `theo/banana_in_pot*` / `Bigenlight/banana_in_pot*` on HF, LeRobot v3.0)

All 51 episodes / 21,524 frames, 30 fps, built from raw per-take `vectors.h5` + `cam1.mp4`/`cam2.mp4`
via nearest-timestamp resample onto the cam1 (30fps) master clock (`nearest_idx()`, forward/back
NaN-fill `ffill_bfill()` reused verbatim across all three converters). `robot_type` metadata string
is `ur5e_gello`/`ur7e_gello` (a legacy/cosmetic artifact — physical arm is UR7e, downstream code
depends on the string so it is intentionally NOT "fixed").

### 2a. JOINT dataset — `Bigenlight/banana_in_pot_lerobot_v3` (primary, on HF)
Built by `convert_to_lerobot.py`. repo_id `theo/banana_in_pot`, local dir `banana_in_pot_lerobot/`.
- `observation.state` (7,) float32: `["ur_q1"..."ur_q6","grip_pos"]`
- `action` (7,) float32: `["cmd1"..."cmd6","grip_cmd"]` — **absolute** joint targets
- `observation.images.cam1`/`cam2`: video, (720,1280,3) HWC uint8, AV1
- GELLO leader streams intentionally excluded (not observable at inference).
- This is the dataset ACT/Diffusion-JOINT/FM were trained on. **This is the dataset the HIL-SERL
  prep track's offline demo buffer (`theo/banana_in_pot_rl`) was derived from** (§4).

### 2b. EE-observation dataset — `Bigenlight/banana_in_pot_ee_lerobot_v3` (on HF)
Built by `convert_to_lerobot_ee.py`. Adds two NEW raw-scale observation vectors on top of the
JOINT schema (state/action stay 7-D, unchanged):
- `observation.tcp_pose` (7,): `x,y,z,qx,qy,qz,qw` (quat scalar-last), ~56Hz resampled to 30fps.
- `observation.wrench` (6,): `fx,fy,fz,tx,ty,tz`, ~56Hz resampled to 30fps.
- `robot_type` here is `ur7e_gello` (corrected string, vs `ur5e_gello` in 2a — inconsistency
  between the two converters, harmless but worth knowing if diffing schemas).
- Not used to train an action-space-different policy itself; it's an intermediate/reference asset
  that exposes raw FK-free TCP pose+wrench for later use (feeds §2c and the HILSERL joint→EE work).

### 2c. EE-ACTION dataset — `banana_in_pot_ee_action_lerobot` (LOCAL ONLY, not on HF — 401 on push)
Built by `convert_to_lerobot_ee_action.py` via **video reuse** (copies the encoded AV1 videos
byte-identical from the JOINT dataset dir, only rewrites the parquet action/state columns + stats
+ meta — no re-encode). This is the **10-D EEF representation used for the EEF diffusion leg**:
- `observation.state` (10,) = `[x,y,z, r1..r6, grip_pos]` @ frame k — pose in **6D rotation** (Zhou
  et al.) format.
- `action` (10,) = `[x,y,z, r1..r6 @ k+1, grip_cmd @ k]` — **absolute achieved next-pose**
  (explicitly NOT a delta: "deltas would drift over a 64-step diffusion horizon"). Episode-boundary
  action = repeat last pose. `grip_cmd` is NOT shifted (uses frame-k command, matching JOINT
  dataset's semantics).
- 6D rotation: `quat_to_rot6d()` — normalize quat (scalar-last qx,qy,qz,qw) → 3×3 rotation matrix →
  take first two COLUMNS → flatten `[R00,R10,R20,R01,R11,R21]`. Pure numpy, no scipy. Self-tested
  (`selftest()`) for round-trip via Gram-Schmidt recovery (`rot6d_to_matrix_gs`), q/-q sign
  invariance, and the +1-shift/boundary-repeat indexing — all with explicit numeric tolerances.
  **Directly reusable formula for any real-world EE-delta action encoding.**
- Alignment is bit-exact proven at build time: gripper channels (the only overlapping dims) must
  match the source JOINT parquet exactly (`np.allclose(..., atol=0, rtol=0)`) before the rewrite is
  trusted — good pattern to copy for a real EE-delta buffer builder.
- Local-only, 484 MB, CPU-only build (no GPU contention with concurrent training jobs).

### Which is "RL-ready"?
**None of 2a/2b/2c is directly RL-ready as-is** — HIL-SERL's SAC actor/critic needs a 4th format:
absolute-joint or 6D-rotation-EE datasets don't match what `ReplayBuffer.from_lerobot_dataset`
expects for the `gym_manipulator` EE-delta action space. The HILSERL_PREP track (§4 below) built a
**5th, purpose-built dataset** — `theo/banana_in_pot_rl` — specifically for this. That is the
actually-RL-ready artifact.

---

## 3. HILSERL_PREP track — what was already prepared (offline, robot-free)

Full narrative: `docs/HILSERL_PREP_PLAN.md` (the plan) → `docs/HILSERL_PREP_RESULTS.md` (results,
in Korean) → `docs/HILSERL_RUNBOOK.md` (the online-launch runbook, in English).

**Critical caveat found during this scoped read: the actual `hilserl/` artifact directory
(config JSON, `joint_to_ee.py`, `ur7e.urdf`, the `banana_rl_lerobot` replay buffer, the reward
classifier checkpoint) referenced by these docs does NOT exist in this local git checkout** — `find`
only turned up `results/hilserl/*.png` (4 plot images: `fk_validation.png`,
`rl_dataset_action_reward.png`, `reward_classifier/{training_curves,confusion_matrix}.png`). The
README lists `Bigenlight/banana_in_pot_hilserl` on HF as "HIL-SERL prep artifacts" — that HF repo
is presumably where the actual files live, not in this repo clone. **Anyone building on this must
first fetch `Bigenlight/banana_in_pot_hilserl` from HF (or find the machine that has `hilserl/`
locally) — do not assume the files are just missing from view.**

### 3a. Offline demo replay buffer — `theo/banana_in_pot_rl` (local: `hilserl/banana_rl_lerobot`)
Purpose-built LeRobot v3 dataset, 1:1 with the 51ep/21,524-frame source (source unmodified), columns:
| column | dtype | shape | meaning |
|---|---|---|---|
| `observation.state` | float32 | (7,) | UR q1-6 + grip_pos — same as online env obs |
| `observation.images.cam1/cam2` | video | (3,128,128) float[0,1] | full-frame resized 128×128, NO crop |
| `action` | float32 | (4,) | `[Δx,Δy,Δz, gripper]` — 3 continuous + 1 discrete gripper class |
| `next.reward` | float32 | (1,) | classifier prob>0.7 → 1.0 |
| `next.done` | bool | (1,) | success onset AND episode end |

- **Action = base-frame TCP delta ÷ step_size (0.05 m)**, computed via FK(dataset joints) — chosen
  specifically because it matches what the online deploy does every step: `FK(current joints)` as
  reference. Gripper is discretized to 3 classes: {0=close (n=245), 1=stay (n=21,046), 2=open
  (n=233)} — heavily stay-dominated (class imbalance to be aware of for the discrete gripper
  critic).
- SAC critic slices `actions[:, :-1]` (continuous 3-dim) via `DISCRETE_DIMENSION_INDEX=-1`
  (`sac_algorithm.py:314`); so `policy.output_features["action"].shape=[3]`,
  `num_discrete_actions=3`.
- Action stats (21,524 frames): xyz min `[-0.25,-0.36,-0.32]`, max `[0.20,0.40,0.45]`, p99 ≈0.2, `|Δ|>1`
  fraction = 0.0% — comfortably inside the tanh `[-1,1]` policy output range.

### 3b. Reward/success classifier — `hilserl/reward_classifier/checkpoint`
Frozen ResNet10 + classifier head (official HIL-SERL no_grad approach). Trained on **synthetic
labels** because all 51 demos are pure successes (no negatives exist): last 15% of episode + gripper
open = success(1), first 55% = non-success(0), the 55–85% transition band excluded from training.
Episode-level train/val split (val = eps [4,14,24,34,44]) to avoid leakage. 8 epochs, AdamW lr 1e-4,
batch 32, RTX3060. **Val accuracy 99.49%, precision/recall/F1 = 0.979/0.991/0.985**, confusion
(val, thr 0.5): TP=231 TN=1138 FP=5 FN=2. Deploy threshold raised to **0.7** (margin around the
release-moment decision boundary). **Explicit caveat in the doc: no real failure episodes exist, so
the classifier may be overconfident on near-miss/failure OOD states — recommends recording a few
real failure/near-miss episodes early online to hardenit.**

### 3c. Joint→EE (FK) conversion + validation
Data is absolute-joint; HIL-SERL's `gym_manipulator.py` env wants EE-delta actions + IK from a
URDF. Agent D implemented FK directly from `ur_description` URDF joint origins (placo-free, for
validation) and cross-checked against the h5's recorded `tcp_pose`:
| subset | pos err median | pos err mean | rot err median |
|---|---|---|---|
| near-static (‖q̇‖<0.02, n=1884) | **0.85 mm** | 7.2 mm | **0.16°** |
| all samples (n=42,833) | 28.0 mm | 40.7 mm | — |
Static-frame error is sub-mm/sub-0.2° = kinematic chain is correct; moving-frame error attributed
to async logging-stream timing jitter (correlates 0.61 with velocity), not an FK bug. Deploy IK
uses **placo (Pinocchio)**, target frame `tool0`, I/O in degrees. UR7e URDF pre-generated at
`hilserl/ur7e.urdf` (27 link/joint, via `xacro ur.urdf.xacro ur_type:=ur7e` from
`/opt/ros/jazzy/share/ur_description`).

### 3d. Training config — `hilserl/config/train_hilserl_ur7e.json`
Shared `TrainRLServerPipelineConfig` for learner+actor:
| block | key values |
|---|---|
| `dataset` | `theo/banana_in_pot_rl` @ `hilserl/banana_rl_lerobot` |
| `algorithm` (sac) | `num_critics=2`, `utd_ratio=2`, `discount=0.99`, `temperature_init=0.01`, `grad_clip_norm=10` |
| `mixer`/`online_ratio` | `online_offline` / `0.5` (RLPD 50-50) |
| `policy` (gaussian_actor) | `vision_encoder=lerobot/resnet10` (frozen), `num_discrete_actions=3`, `online_step_before_learning=100`, `storage_device=cpu` |
| `input_features` | `state[7]`, `cam1[3,128,128]`, `cam2[3,128,128]` |
| `output_features` | `action[3]` continuous xyz (gripper is a separate discrete head) |
| `dataset_stats` | state MIN_MAX = buffer's actual joint range; action = `[-1,1]^3` (already tanh-space); image MEAN_STD = ImageNet |
| `env` (gym_manipulator) | `resize_size=[128,128]`, `step_sizes=0.05`, IK `urdf=ur7e.urdf`/frame `tool0`, `reward_classifier(thr=0.7)`, `robot`/`teleop` = null (placeholder until robot connected) |
**Workspace-dependent fields are TODO placeholders**: `end_effector_bounds` (draft
`min[-0.6,-0.6,0.0] max[0.6,0.6,0.6]` m base frame), `fixed_reset_joint_positions` (draft
`[3.05,-1.60,1.90,-1.85,-1.55,-3.30,0.02]` rad), `control_time_s=20.0` (→
`max_episode_steps=600`). **`end_effector_step_sizes=0.05` MUST be kept exactly 0.05 — the offline
buffer's actions are `TCP-delta ÷ 0.05`; changing it desyncs offline vs online action semantics.**

### 3e. Dry-run validation (component-level, no robot, no grpcio)
`hilserl/config/dryrun_validate_learner.py` reproduced `learner.py`'s
`add_actor_information_and_train` setup path (lines 271-413) minus the gRPC transport: config
parse → `make_policy` (GaussianActorPolicy, 7,667,785 params, resnet10 weights loaded,
`action_dim=3`) → `make_algorithm` (SACAlgorithm, num_critics=2, utd_ratio=2) →
`ReplayBuffer.from_lerobot_dataset` (2,434 frames loaded for the dry-run subset; sampled batch
shapes: `action(256,4)`, `reward(256,)`, `done(256,)`, `state/cam1/cam2(256,...)`) → empty online
buffer + `OnlineOfflineMixer(online_ratio=0.5)` → gate check
`len(online_buffer)=0 < online_step_before_learning=100` → **PASS, correctly idles waiting for an
actor**. This is the state the online run must reach before the actor connects.

- **Blocking dependency confirmed exactly**: `python -m lerobot.rl.learner` itself (not the
  dry-run script) fails immediately at import with `ImportError: 'grpcio' is required` (
  `learner.py:88` → `transport/__init__.py:27` → `require_package("grpcio", extra="grpcio-dep")`)
  because the offline uv cache only has a cp310 wheel and `lr_env` is Python 3.12 with no network
  access. Installing a matching grpcio wheel is a **robot-PC, network-available** prerequisite —
  the dry-run script exists specifically to validate everything past that import gate without it.
- **RAM warning**: `ReplayBuffer.from_lerobot_dataset` eagerly materializes every transition
  (decoded float32 state + next-state images) into a Python list before filling storage — full
  51-episode/21,524-frame load peaks at **~25 GB host RAM**, OOM'd a 31 GB box. Storage at
  `offline_buffer_capacity=25000` adds ~9.8 GB more (`optimize_memory=True` aliases next_state to
  state). Mitigations documented: ≥48GB RAM/swap, `--dataset.episodes` subsetting, or lower
  `offline_buffer_capacity`.

### 3f. What is explicitly OUT OF SCOPE / decided against
`docs/HILSERL_PREP_PLAN.md` records a deliberate decision: **offline SAC pretraining is NOT
supported and was not attempted.** Evidence cited: `learner.py:412`
`if len(replay_buffer) < online_step_before_learning: continue` gates ALL gradient steps on the
**online** buffer reaching a threshold — with no actor (no robot), the online buffer never fills
and no SAC update ever runs. Forcing offline-only training would need non-standard code surgery
(bypass actor/gRPC, build a 100%-offline mixer, hand-roll a training loop) and is separately flagged
as prone to **SAC Q-value divergence on out-of-distribution actions** (the classic offline-RL
extrapolation problem) — so it was skipped by design, not by omission. The prepared offline demo
buffer is meant to feed the **first online session's 50/50 RLPD mix**, where it's expected SAC
learns fast because half of every batch is grounded in real demo transitions.

---

## 4. KEY DESIGN QUESTION — frozen-base + residual RL vs. RLPD-from-scratch (the HIL-SERL way)

### Option A: Chunked ACT/Diffusion/FM policy as frozen base + residual RL on top
- **What exists that helps**: three fully-trained, well-characterized chunked policies (FM is
  best, poseMAE 0.0735 rad @70k open-loop) with clean checkpoints, a real deploy-inference
  reference (`deploy_ur_act.py`), and a validated joint-space observation/action contract.
- **What this needs that does NOT exist yet**: HIL-SERL/RLPD as shipped in `lerobot` (per the
  `HILSERL_PREP_PLAN.md`'s own reading of `rl/`) is architected around a **single reactive SAC
  Gaussian actor** taking one obs → one EE-delta action, NOT a chunked/multi-step policy with an
  internal action queue (ACT's `deque(maxlen=n_action_steps)`, diffusion's DDIM denoise, FM's ODE
  integration). A residual-RL design ("base policy proposes a chunk / step, RL policy adds a
  correction") is **not what this codebase's SAC/gym_manipulator machinery implements out of the
  box** — the prepared config's `policy` block is a plain `gaussian_actor`, not a residual wrapper
  around ACT/Diffusion/FM. Building residual RL on a chunked base would require: (1) redefining the
  env's action space as "residual on top of frozen-policy output" (non-trivial wrapper around
  `gym_manipulator.py`'s existing `MapDeltaActionToRobotActionStep`/`EEReferenceAndDelta`
  pipeline), (2) reconciling ACT/Diffusion/FM's **joint-space or absolute-EE** action outputs with
  the RL side's **EE-delta** convention (the JOINT-space checkpoints, including the best FM one,
  output *absolute joint* targets — an extra IK/delta conversion layer would sit between the frozen
  base and the residual RL action, on every step, at inference-time latency cost), and (3) picking a
  fusion point (action space? logit space? feature space for the RL critic?) that HIL-SERL's SAC
  implementation doesn't natively support. This is a **build-it-yourself track**, not a config
  change — genuinely useful (better prior than random init, likely faster convergence,
  quantitatively the best base is FM/70k) but the highest-effort, highest-risk-of-scope-creep
  option, and it partially reinvents what interviened HIL-SERL papers/repos already avoid.
- **Camera resolution mismatch risk**: ACT/Diffusion/FM were all trained at 360×640 (or 224×224 for
  FM); the prepared HIL-SERL SAC config uses 128×128 (resnet10, HIL-SERL's normal choice for speed).
  A residual design mixing both would need to run vision at two resolutions per step (or force one
  policy to see the other's resolution, degrading it) — a real, currently-unaddressed cost.

### Option B: banana demos seed an RLPD SAC actor trained from scratch (the "HIL-SERL way", already the chosen path)
- **This is exactly what §3/§4's `HILSERL_PREP` track already built for.** `theo/banana_in_pot_rl`
  is purpose-shaped for this: EE-delta 4-D action (3 continuous xyz + 1 discrete gripper class),
  128×128 images, reward from the trained classifier, `online_ratio=0.5` RLPD mixer, SAC config
  with `num_critics=2`/`utd_ratio=2` already tuned to reasonable HIL-SERL defaults. The dry-run
  proved the full pipeline (policy+algorithm build, buffer load/sample, gate) runs to the
  actor-waiting state without a robot.
- **What this needs that's already done**: reward classifier (99.5% val acc), FK-based EE-delta
  labeling of all 51 demos (validated sub-mm at rest), config with SAC hyperparameters, dry-run
  validation.
- **What's still missing / risky (their own list)**: (1) `env.robot`/`env.teleop` must be filled in
  for the real UR7e + intervention device — the current config assumes a **gamepad** teleop type
  and `space`-key trigger (`docs/HILSERL_RUNBOOK.md` §7), NOT GELLO — **this is the single biggest
  gap vs the user's GELLO-based real-world plan**: `env.teleop` needs a custom
  `Teleoperator`/`Robot`-registered adapter (draccus `ChoiceRegistry`, per
  `DEPLOY_REPO_DECISION.md` §5) that exposes GELLO as the intervention source through the existing
  ZMQ leader-bridge architecture, not the stock gamepad path. (2) EE-safety bounds and reset pose
  are draft placeholders needing real-arm tuning. (3) All demos are successes — classifier may be
  overconfident on failure states; a few real failure/near-miss episodes recommended early online.
  (4) `~25GB` RAM for full-buffer load is a real operational constraint. (5) `grpcio`/`placo`/
  `ur_rtde` are robot-PC-only installs not yet done anywhere. (6) No offline SAC pretraining is
  possible (§3f) — the online buffer gate means Q-learning literally cannot start until the actor
  (robot) is live and produces ≥100 online transitions; this is architecturally required, not a
  choice the new `real_hil_rl/` build can skip.
- **This is lower build-risk and matches the reference LeRobot HIL-SERL implementation's assumed
  shape** (reactive SAC actor on EE-delta actions) — it is the path the existing prep work already
  committed to, and is the one the new `real_hil_rl/` deliverable should almost certainly extend,
  NOT replace with a from-scratch residual-RL design.

### Recommendation for the new `real_hil_rl/` build
Go with **Option B** (RLPD SAC from scratch, seeded by the banana demos) as the primary path,
reusing `theo/banana_in_pot_rl` / the reward classifier / the SAC config wholesale where possible —
this is what the codebase, config, and prior 5-agent prep track already committed to and validated
to the actor-gate. The **critical adaptation work is not the RL algorithm** (already prepared) but
**the intervention/teleop layer**: swapping the assumed gamepad `Teleoperator` for a
GELLO-bumpless-takeover adapter (the user's core "no-jerk handover" design problem), which sits
entirely on the `env.teleop`/actor side, decoupled from the SAC/buffer/classifier internals. If a
frozen-base FM/ACT policy is wanted at all, treat it as a **separate offline baseline for comparison
or as the pre-online "autonomous mode" default policy** (i.e., what runs before any intervention
data exists) rather than trying to wire it into the SAC critic as a residual base — that is a much
larger, currently-unscoped engineering effort with real action-space/resolution mismatches.

---

## 5. Direct implications for the real-world UR7e+GELLO HIL-SERL system

**Reusable largely as-is:**
- `theo/banana_in_pot_rl` offline demo buffer format/schema, reward classifier, FK/IK validation
  method, and `hilserl/config/train_hilserl_ur7e.json` skeleton — all fetchable from HF
  (`Bigenlight/banana_in_pot_hilserl`) and directly loadable by `ReplayBuffer.from_lerobot_dataset`.
- The `docs/DEPLOY_REPO_DECISION.md` §5 architecture: ZMQ split between rclpy (py3.10, Humble) and
  lerobot (py3.12, CUDA) is **explicitly designed to double as the future HIL-SERL actor/learner
  boundary** — the gello_policy ROS2 package, `policy_leader_node`, position-safety-clamp pattern
  (per-joint dataset min/max ± margin, max-deviation-from-live-pose clamp), and fail-silent-on-
  server-death behavior (trip the bridge's staleness watchdog rather than hold-forever) are all
  directly relevant/reusable safety patterns for wiring GELLO intervention into the real actor loop.
- `quat_to_rot6d`/6D-rotation encoding and the FK validation methodology, if EE-pose observations
  are needed anywhere in the new stack.

**Must be redesigned for the user's GELLO/bumpless-takeover requirement:**
- `env.teleop` in the HILSERL config currently assumes a **gamepad** (`type: gamepad`,
  `space`/trigger-based takeover) — this is the opposite of the user's GELLO-leader design and is
  the single largest gap. A custom `Teleoperator` (and possibly `Robot`) draccus-registered adapter
  is required, and it must implement the bumpless/relative EEF-delta or joint-delta takeover logic
  the user has already designed (GELLO has no torque feedback, so naive absolute-joint-follow
  causes a violent snap on handover) — none of the reviewed docs mention this problem or a fix; it
  is 100% new work.
- The offline demo buffer's action space is **EE-delta ÷ 0.05m step**, discretized-gripper (3
  classes) — any GELLO intervention transitions fed into the online RLPD mix must be converted into
  this exact representation (or the config's action space changed consistently on both sides) to
  avoid a train/online distribution mismatch.

**Risky / unknown (explicitly flagged in the source docs, not resolved):**
- Reward classifier trained on synthetic labels only (no real failures) — likely to be
  overconfident on OOD near-miss states; recording early real failure episodes was explicitly
  recommended but not done.
- `grpcio`/`placo`/`ur_rtde` installs on the actual robot PC are unverified (network-blocked in the
  offline prep environment) — first real integration risk before any online step can even start.
- ~25GB RAM for full-buffer materialization is a real constraint for whatever machine runs the
  learner.
- No offline SAC pretraining is possible by the online-buffer gate design (`learner.py:412`) — the
  real robot MUST be live to get past `online_step_before_learning=100` before any policy
  improvement happens; there's no partial/simulated bring-up path.
- Resolution mismatch between the chunked-policy checkpoints (360×640/224×224) and the SAC config's
  128×128 vision encoder is unaddressed and would need resolving if Option A (frozen-base residual)
  is ever attempted.
