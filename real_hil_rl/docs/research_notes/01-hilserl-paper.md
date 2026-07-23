# HIL-SERL Paper + Reference Implementation Analysis

Sources:
- Paper: arXiv:2410.21845 (Luo, Xu, Wu, Levine — "Precise and Dexterous Robotic Manipulation via
  Human-in-the-Loop Reinforcement Learning"), v3 Mar 20 2025. Built on RLPD (Ball et al. 2023,
  arXiv:2302.02948).
- Project site: hil-serl.github.io
- Reference code: github.com/rail-berkeley/hil-serl (this is the ORIGINAL SERL/HIL-SERL repo, NOT the
  LeRobot port the user mentioned — but it's the ground-truth implementation the paper describes and
  is Franka-based / real-world, not MuJoCo. LeRobot's HIL-SERL port (`lerobot/scripts/rl/`) is a
  reimplementation of this same design for sim + their own EEF stack.)

Repo layout relevant here:
- `serl_launcher/` — algorithm: `serl_launcher/agents/continuous/sac.py` (SAC/RLPD agent),
  `serl_launcher/wrappers/chunking.py`, `serl_launcher/wrappers/serl_obs_wrappers.py`,
  `serl_launcher/networks/reward_classifier.py`, `serl_launcher/utils/launcher.py` (agentlace
  trainer config).
- `serl_robot_infra/` — hardware: `franka_env/envs/franka_env.py` (base Franka gym env, Flask/ROS
  bridge), `franka_env/envs/relative_env.py` (**RelativeFrame** / **DualRelativeFrame** wrappers),
  `franka_env/envs/wrappers.py` (**SpacemouseIntervention**, GripperCloseEnv, Quat2EulerWrapper,
  MultiCameraBinaryRewardClassifierWrapper), `franka_env/spacemouse/spacemouse_expert.py`
  (`SpaceMouseExpert` raw HID reader).
- `examples/` — per-task training entrypoints, e.g. `examples/train_rlpd.py` (actor+learner launcher),
  `examples/experiments/ram_insertion/config.py` (`EnvConfig` + `TrainConfig`, this is the canonical
  "everything in one place" reference config), `examples/experiments/{egg_flip,object_handover,
  ram_insertion,usb_pickup_insertion}/`.

---

## (a) Algorithm: RLPD/SAC, actor-learner split, intervention routing, symmetric sampling

- **Base algorithm**: RLPD (Ball et al. 2023) — off-policy SAC variant designed to mix offline prior
  data with online data with a high update-to-data (UTD) ratio and no separate offline pretraining
  phase. Paper: "the core underlying RL algorithm that we build on is RLPD ... which we chose for its
  sample efficiency and ability to incorporate prior data."
- **Loss functions** (paper, Sec. on RLPD):
  - `Loss_Q(φ) = E[(Q_φ(s,a) - (r(s,a) + γ E[Q_φ̄(s',a')]))²]`
  - `Loss_π(θ) = -E[E[Q_φ(s,a)] + α H(π_θ(·|s))]`
  - Standard entropy-regularized actor-critic with learned temperature α (target entropy default in
    code: `target_entropy = -action_dim/2`).
- **SAC agent defaults** (`serl_launcher/agents/continuous/sac.py`, `create()` classmethod):
  - `discount: float = 0.95`
  - `critic_ensemble_size: int = 2` (i.e., double-Q, NOT a large REDQ-style ensemble — contradicts
    some assumptions that HIL-SERL uses a big critic ensemble; it's the RLPD-standard small ensemble
    with the RLPD "min over 2, sampled from ensemble" trick available but default is 2)
  - `soft_target_update_rate (tau): float = 0.005`
  - `update()` supports `networks_to_update` selective updates — docstring: "in high-UTD settings
    it's common to update the critic many times and only update the actor (and other networks) once."
    UTD is therefore implemented as an OUTER LOOP in the learner script calling `agent.update()`
    multiple times per env step, not a baked-in constant in the agent class. Exact UTD multiplier
    value was not directly visible in the fetched excerpts (per-task `TrainConfig` likely sets it,
    not confirmed — TREAT UTD NUMBER AS UNVERIFIED, commonly cited elsewhere as UTD=8 for RLPD/HIL-SERL
    but I could not pull the literal constant from the repo in this pass).
  - LayerNorm in critic MLP: referenced in RLPD paper as important; not confirmed verbatim in the
    fetched SAC agent excerpt (network built via `serl_launcher.networks.mlp.MLP`, internals not
    inspected further this pass — FLAG AS NEEDS VERIFICATION if it matters for replication).
- **Actor–learner architecture**: two separate OS processes launched from the same script
  (`examples/train_rlpd.py`) via CLI flags `--learner` / `--actor` (mutually exclusive booleans).
  - Actor process: runs the policy against the real robot gym env, collects transitions, ships them
    to the learner.
  - Learner process: owns the replay buffers, samples batches, runs SAC/RLPD gradient updates,
    periodically pushes updated policy params back to the actor.
  - **Transport**: `agentlace` library (`from agentlace.trainer import TrainerConfig, TrainerClient`).
    `make_trainer_config()` sets up a request/broadcast pair of ports — **port 5588 (primary/request)
    and port 5589 (broadcast)** by default; request type list includes `"send-stats"`. Actor
    instantiates `TrainerClient("actor_env", FLAGS.ip, make_trainer_config(), data_stores=...,
    wait_for_server=True, timeout_ms=3000)`. This is a ZeroMQ-based pub/sub + req/rep pattern (agentlace
    wraps ZMQ); policy weight broadcast + stats/transition upload happen over these two ports.
  - Actor-side buffering before transmission: `QueuedDataStore(50000)` for normal transitions and a
    **separate** `QueuedDataStore(50000)` for intervention transitions (`data_store` vs
    `intvn_data_store` in `train_rlpd.py`) — confirms two logically distinct online streams even before
    they reach the learner's replay buffers.
- **Intervention routing into buffers** (paper text, corroborated by the actor-side dual queues above):
  - "We store the intervention data in both the demonstration and RL data buffers. However, we add the
    policy's transitions (i.e., the states and actions before and after the intervention) only to the
    RL buffer."
  - So: human-corrective transitions → written into BOTH the offline/demo buffer AND the online RL
    buffer; the surrounding autonomous-policy transitions around an intervention → RL buffer only.
  - Demo buffer seeded with **20–30 teleoperated demonstrations** collected before RL training starts
    (via a separate demo-collection script under `examples/`, not fully inspected).
- **Sampling ratio**: **symmetric 50/50** — "RLPD samples equally between prior data and on-policy data
  to form a training batch," and "[sample] equally from the demo and RL replay buffers." This is the
  RLPD "50-50 sampling" trick, replicated exactly as in the RLPD paper.
- Multiple interventions can occur within a single trajectory: "during an intervention, the human takes
  control of the robot for up to N steps... Multiple interventions can occur within a single
  trajectory."

## (b) Reward function / classifier

- **Sparse, binary, learned image classifier per task.** Explicit: "For all our tasks, we employ a
  sparse reward function." "we collect offline data and train a binary classifier for each task, which
  only grants a positive reward upon task completion and zero otherwise."
- **Data collection**: ~200 positive + ~1000 negative images per task, gathered by teleoperating the
  robot; "it usually takes around 5 minutes to collect these data points."
  - Data is imbalanced 1:5 positive:negative by design.
- **Accuracy claim**: "the trained reward classifier generally achieves an accuracy of greater than 95%
  in the evaluation data set."
- **Architecture**: vision-based, operates on (cropped) camera images; built through
  `serl_launcher/networks/reward_classifier.py` (`load_classifier_func`), and consumed in env via
  `MultiCameraBinaryRewardClassifierWrapper` — uses the SAME camera keys as `classifier_keys`
  (`image_keys = classifier_keys = ["wrist_1", "wrist_2"]` in the RAM-insertion config), i.e. it reuses
  the same wrist camera streams as observations, run through what is presumably the same/similar
  ResNet-10 style encoder.
- **Concrete example from `ram_insertion/config.py`**: the reward function is NOT purely the classifier
  — it's classifier confidence gated by a proprioceptive check:
  ```python
  def reward_func(obs):
      sigmoid = lambda x: 1 / (1 + jnp.exp(-x))
      return int(sigmoid(classifier(obs)) > 0.85 and obs['state'][0, 6] > 0.04)
  ```
  i.e. reward = 1 only if classifier sigmoid output > 0.85 **AND** a specific proprioceptive state
  dimension (index 6, likely gripper width/pose) exceeds 0.04 — a hybrid vision+proprio success gate
  to suppress classifier false positives. This is an important, easy-to-miss implementation detail:
  pure vision classifiers were evidently not trusted alone even in the reference implementation.
- Paper notes false positive/negative mitigation: "we may collect extra data to address any false
  negative and false positive issues with the reward classifier."

## (c) Intervention device & protocol (SpaceMouse)

- Device: 3Dconnexion SpaceMouse, read via `franka_env/spacemouse/spacemouse_expert.py`
  (`SpaceMouseExpert` class) using raw HID (`state = self.spacemouse.read()` or similar; two devices
  read for dual-arm: `state[0]`, `state[1]`).
- Axis mapping/remap (dual-arm example seen): action assembled from
  `-state[0].y, state[0].x, state[0].z, -state[0].roll, -state[0].pitch, -state[0].yaw` — i.e. SpaceMouse
  axes are remapped/sign-flipped into the robot's EEF twist convention (SpaceMouse XY convention differs
  from robot base-frame XY, hence the swap+negation).
- Buttons: `buttons = state[0].buttons + state[1].buttons` — read directly, gripper open/close is
  driven off button state (not detailed further in fetched excerpt, but used inside
  `SpacemouseIntervention.step()` for gripper commands).
- **Intervention detection = deadband threshold on action magnitude**, NOT an explicit press-to-engage
  button: `SpacemouseIntervention.step()` computes `new_action, replaced = self.action(action)` where
  internally the wrapper checks `if np.linalg.norm(expert_a) > 0.001: ...` — if the SpaceMouse is moved
  beyond a tiny deadband, its output REPLACES the policy's action for that step; otherwise the policy
  action passes through untouched. So takeover is continuous/instantaneous per-timestep, not a discrete
  "grab control" event with separate start/stop signaling — every control tick independently decides
  policy-vs-human based on whether the human is currently moving the SpaceMouse.
- `SpacemouseIntervention.__init__`: wraps `env`, auto-detects `gripper_enabled` from
  `action_space.shape == (6,)`, instantiates `SpaceMouseExpert()`, tracks `self.left, self.right` button
  states, optional `action_indices` subsetting.
- `SpacemouseIntervention.step()` full body:
  ```python
  def step(self, action):
      new_action, replaced = self.action(action)
      obs, rew, done, truncated, info = self.env.step(new_action)
      if replaced:
          info["intervene_action"] = new_action
      info["left"] = self.left
      info["right"] = self.right
      return obs, rew, done, truncated, info
  ```
  - Human action recording mechanism: when replaced, the actual action sent to `env.step` (i.e. the
    human's action) is stashed into `info["intervene_action"]`. Downstream (in `train_rlpd.py`'s actor
    loop, not fully inspected this pass) this info key is almost certainly what triggers routing the
    transition into the separate `intvn_data_store` queue mentioned in (a).
- **Critical interaction with RelativeFrame (see (d)/(g) below for why this matters for the UR7e+GELLO
  bumpless-takeover problem)**: `RelativeFrame.step()` explicitly re-transforms the intervention action:
  ```python
  if "intervene_action" in info:
      info["intervene_action"] = self.transform_action_inv(info["intervene_action"])
  ```
  i.e., after the human's raw base-frame action is used to actually drive the robot, it gets converted
  BACK into the (logged/observed) end-effector-relative frame so that what's stored as the "intervention
  action" in the buffer is consistent (same frame convention) as the policy's own action outputs.

## (d) Action space / observation space / vision encoder

- **Action space**: 6D Cartesian EEF twist/delta target `(x, y, z, rx, ry, rz)` for a downstream
  impedance controller, PLUS discrete gripper action(s). Single-arm+gripper = 7D raw
  (`GripperCloseEnv` can reduce to 6D by zeroing gripper channel when gripper unused). Dual-arm: 12D or
  14D (two 6D twists + 1-2 gripper dims), handled by `DualRelativeFrame.transform_action` branching on
  `len(action) in {12, 14}`.
- Dynamic/contact tasks (e.g. flipping): action space directly commands **feedforward wrenches** in the
  EEF frame instead of pose targets — a variant control mode for tasks needing force output, not just
  positional impedance targets.
- Gripper action: discrete "open"/"close"/"stay"; dual-gripper = 3×3=9 combinations. In code, gripper
  position is clipped: `pos = np.clip(int(gripper_pos), 0, 255)`.
- **Observation space**: images from wrist-mounted + side cameras, `tcp_pose` (7D: xyz + quat, converted
  to 6D xyz+euler by `Quat2EulerWrapper`), `tcp_vel`, `tcp_force`, `tcp_torque`, `gripper_pose`. Exact
  `proprio_keys` from `ram_insertion/config.py`: `["tcp_pose", "tcp_vel", "tcp_force", "tcp_torque",
  "gripper_pose"]`.
- **Image resolution fed to network**: resized to **128×128**. Raw camera capture in the RAM-insertion
  config is RealSense at **1280×720**, then per-camera hand-authored `IMAGE_CROP` lambdas crop a
  task-specific ROI before the resize, e.g.
  `"wrist_1": lambda img: img[150:450, 350:1100]`, `"wrist_2": lambda img: img[100:500, 400:900]` —
  i.e. every task hand-tunes a pixel crop window per camera. This is a real, per-deployment tuning
  burden, not a generic default.
- **Cameras**: Intel RealSense, identified by serial number in config
  (`REALSENSE_CAMERAS = {"wrist_1": {"serial_number": ..., "dim": (1280,720), "exposure": 40000}, ...}`).
  Both cameras are wrist-mounted in the RAM-insertion example (no third-person/side cam in that
  particular task, though paper text elsewhere mentions side cameras being optionally used).
- **Vision encoder**: **ResNet-10** (He et al. 2015 citation used loosely — ResNet-10 is a
  paper-team-modified small ResNet, not a standard torchvision size), **pretrained on ImageNet**, used
  to produce embeddings; `encoder_type = "resnet-pretrained"` in `TrainConfig`. A serialized checkpoint
  `resnet10_params.pkl` ships in `examples/experiments/`. Frozen-vs-finetuned was not confirmed verbatim
  in this pass (encoder_type string suggests a fixed named preset rather than a "frozen" flag — needs
  direct inspection of the encoder-building code to confirm fine-tuning behavior; flag as unverified).
- Ego-centric/relative-frame formulation: "expressed with respect to the frame of the end-effector's
  initial pose; the action output from the policy is relative to the current end-effector frame."
- `ChunkingWrapper(env, obs_horizon=1, act_exec_horizon=None)` — used in every task's env stack; with
  `obs_horizon=1` this is effectively a no-op frame-stacker in the reference configs (not exploiting
  action chunking/horizon >1 by default).

## (e) Safety

- **No general "safety box" abstraction found as a standalone concept** — instead, safety is enforced
  per-task via **absolute pose limit clipping** directly in `EnvConfig`:
  ```python
  ABS_POSE_LIMIT_LOW  = TARGET_POSE - np.array([0.03, 0.02, 0.01, 0.01, 0.1, 0.4])
  ABS_POSE_LIMIT_HIGH = TARGET_POSE + np.array([0.03, 0.02, 0.05, 0.01, 0.1, 0.4])
  ```
  i.e. a per-task, per-axis (x,y,z,rx,ry,rz) box CENTERED ON THE TASK'S TARGET POSE, asymmetric per
  side, hand-tuned per task (RAM insertion allows only ±3cm x / ±2cm y / +5cm/-1cm z / small rotation
  bounds — a very tight box appropriate to a precision-insertion task). This is the de facto "safety
  box" the user's design doc should replicate: workspace bounds are TASK-SPECIFIC and narrow, not a
  single global robot-workspace box.
  - `RANDOM_RESET = True`, `RANDOM_XY_RANGE = 0.02`, `RANDOM_RZ_RANGE = 0.05` — reset pose is randomized
    within a small range each episode (domain randomization for robustness / avoiding overfitting to one
    exact start pose).
- **Compliance/impedance control as the primary physical safety layer**: two named stiffness presets,
  `COMPLIANCE_PARAM` (used during normal operation/contact-rich phases) vs `PRECISION_PARAM` (tighter,
  higher-precision phase, e.g. final insertion). Concrete values (RAM insertion task):
  - COMPLIANCE_PARAM: translational_stiffness=2000, translational_damping=89, rotational_stiffness=150,
    rotational_damping=7, translational_Ki=0, rotational_Ki=0, plus PER-AXIS asymmetric position-command
    clip limits, e.g. translational_clip_x=0.0075, translational_clip_neg_x=0.002,
    translational_clip_y=0.0016, translational_clip_z=0.0055 / neg 0.005, rotational_clip_x=0.01,
    rotational_clip_y=0.025, rotational_clip_z=0.005 (all radians, presumably per-step clip on the
    impedance controller's reference delta — this is the "reference limiting" the paper text mentions:
    "we use an impedance controller with reference limiting in the real-time layer to ensure safety").
  - PRECISION_PARAM: translational_stiffness=2000, damping=89, rotational_stiffness=250, damping=9,
    much larger per-axis clips (0.1 translational, 0.5 rotational) — i.e. precision mode has HIGHER
    rotational stiffness but is allowed LARGER reference steps, likely used during free-space approach
    vs. compliance mode used during actual contact/insertion.
  - This two-mode compliance switching (task-phase-dependent stiffness) is a real-time-layer detail with
    no direct paper-text callout found in this pass but is concretely present in code — worth flagging
    as a nontrivial thing HIL-SERL's real-world reliability depends on that a naive reimplementation
    could miss.
- **Action clipping**: gripper command clipped to `[0, 255]`. EEF action scale factors,
  `ACTION_SCALE = (0.01, 0.06, 1)` (RAM insertion) — almost certainly (translation_scale_m,
  rotation_scale_rad, gripper_scale) applied to the raw policy/SpaceMouse action before sending to the
  impedance controller, i.e. policy outputs are in [-1,1]-ish normalized units and get scaled down to
  small physical deltas (1cm / ~3.4° per max-magnitude action component) — an important safety-relevant
  detail: the POLICY NEVER COMMANDS LARGE JUMPS by construction, action magnitude is capped by this
  scale tuple regardless of network output.
- No explicit force/torque hard-limit E-stop logic was found in the fetched excerpts (may exist in
  `franka_env.py` reset/error-recovery logic not fully inspected this pass — flag as open item).
- Joint-space reset uses tolerance-based completion check:
  `np.allclose(reset_joint_target - q, 0, atol=1e-2, rtol=1e-2)`, with default
  `reset_joint_target = [0, 0, 0, -1.9, 0, 2, 0]` (Franka 7-DOF joint config).

## (f) Key hyperparameters — collected / partially collected

| Param | Value | Source | Confidence |
|---|---|---|---|
| discount γ | 0.95 | `sac.py create()` default | confirmed |
| critic ensemble size | 2 | `sac.py create()` default | confirmed |
| soft target update τ | 0.005 | `sac.py create()` default | confirmed |
| target entropy | −action_dim/2 (default) | `sac.py` | confirmed |
| online/offline sample ratio | 50/50 | paper text | confirmed |
| UTD ratio (exact multiplier) | not recovered verbatim | learner loop / per-task config, not directly fetched | **unverified — needs follow-up read of train_rlpd.py learner loop / CONFIG_MAPPING** |
| LayerNorm in critic | not recovered verbatim | `sac.py`/`networks/mlp.py` not fully inspected | **unverified** |
| image resolution to network | 128×128 | paper text | confirmed |
| vision encoder | ResNet-10, ImageNet-pretrained | paper text + `encoder_type="resnet-pretrained"` | confirmed |
| action scale (RAM insertion) | (0.01 m, 0.06 rad, 1) | `ram_insertion/config.py` | confirmed (task-specific, not global) |
| MAX_EPISODE_LENGTH | 100 steps | `ram_insertion/config.py` | confirmed (task-specific) |
| buffer_period | 1000 | `ram_insertion/config.py TrainConfig` | confirmed |
| checkpoint_period | 5000 | same | confirmed |
| steps_per_update | 50 | same | confirmed |
| actor-side online queue size | 50,000 (separate 50k queue for interventions) | `train_rlpd.py` | confirmed |
| demo trajectories | 20–30 | paper text | confirmed |
| reward classifier data | ~200 pos / ~1000 neg images | paper text | confirmed |
| reward classifier accuracy | >95% | paper text | confirmed |
| GPU | single NVIDIA RTX 4090 | paper text | confirmed |
| agentlace ports | 5588 (request), 5589 (broadcast) | `launcher.py` | confirmed |
| control frequency (Hz) | not recovered verbatim in this pass | likely in `franka_env.py` main loop, not fetched | **unverified — follow up** |
| batch size, learning rate, replay buffer capacity (learner-side) | not recovered verbatim | likely in per-task `TrainConfig`/CONFIG_MAPPING or a shared base config not fetched this pass | **unverified — follow up** |
| image augmentation | random crop, padding=4 (seen in a `launcher.py` batch-augmentation helper) | `launcher.py` `make_batch_augmentation_func()` | confirmed but exact scope (train-time only, applied to which obs keys) not fully verified |

## (g) Real-world training times / sample efficiency

- Paper claim (abstract-level): "near-perfect success rates and fast cycle times within just 1 to 2.5
  hours of training." Average **2× improvement in success rate** and **1.8× faster execution** vs
  imitation-learning baselines.
- Per-task wall-clock training times (paper Table, as extracted):

  | Task | Training time |
  |---|---|
  | RAM Insertion | 1.5 h |
  | SSD Assembly | 1 h |
  | USB Grasp-Insertion | 2.5 h |
  | Cable Clipping | 1.25 h |
  | IKEA Side Panel 1 | 2 h |
  | IKEA Top Panel | 1 h |
  | Car Dashboard | 2 h |
  | Object Handover | 2.5 h |
  | Timing Belt | 6 h |
  | Jenga Whipping | 1.25 h |
  | Object Flipping | 1 h |

  (Numbers extracted via secondary summarization of the PDF table — treat exact hour values as
  approximate/needs-double-check against the primary PDF table if precision matters, since WebFetch's
  intermediate model produced this table rather than raw OCR.)
- Success rates: reported ~100% on nearly all tasks; IKEA whole-assembly long-horizon task reported as
  10/10 trials succeeding.
- Average cycle time: 5.4s (HIL-SERL) vs 9.6s (BC baseline) → the "1.8× faster" claim.
- Robot platform: **Franka Panda** arm (confirmed via `serl_franka_controllers`, `franka_env` naming,
  and joint reset target array shape=7 matching Franka's 7 DOF). NOT UR-series, NOT the platform the
  user is targeting — a real architectural gap to design around (impedance controller integration point
  is Franka-specific; UR7e will need its own real-time compliant/admittance control layer or an
  RTDE-based low-level bridge under the same wrapper abstractions).

---

## IMPLICATIONS for the UR7e + GELLO real-world HIL-SERL build

### Directly reusable (algorithm/software layer — robot-agnostic)
1. **RLPD symmetric-sampling + dual-buffer-routing scheme is the load-bearing design decision** and is
   fully robot-agnostic: replicate (i) a demo buffer seeded with 20-30 teleop demos, (ii) an online RL
   buffer, (iii) route human-corrective transitions into BOTH, autonomous transitions into RL-buffer
   only, (iv) sample 50/50 demo vs online per batch. This is the actual "HIL-SERL core mechanic" the
   project brief references and it's cleanly separable from the Franka-specific plumbing.
2. **The actor/learner process split + agentlace (ZMQ-based) transport is reusable as-is or with a
   drop-in swap.** agentlace is a small, generic pub/sub+req/rep library; it does not assume Franka.
   Reuse the two-port (request/broadcast) pattern for policy-weight broadcast + transition/stat upload.
3. **The reward-classifier design (sparse binary vision classifier, ~200 pos/1000 neg images, >95%
   target accuracy, optionally gated by a proprioceptive threshold as in the RAM-insertion example) is
   directly transferable** to "banana in pot" — just needs banana-task-specific training images and
   probably a proprio/gripper-state gate the same way RAM-insertion gates on `state[0,6] > 0.04`.
4. **`RelativeFrame`/`DualRelativeFrame` wrapper is essentially ALREADY the bumpless-takeover solution
   the user is trying to invent for GELLO.** It doesn't store deltas explicitly; instead it maintains a
   running SE(3) transform matrix from the robot's CURRENT tcp_pose every step, and transforms both
   policy actions AND the human's raw intervene_action through the same current-pose-relative frame
   (`transform_action_inv` applied to `info["intervene_action"]`). Because everything (policy, human,
   observation) is expressed relative to the robot's own current pose rather than a global/absolute
   target, there is no possibility of a pose-mismatch jerk: the human's motion always composes onto
   wherever the arm currently is, by construction. **Strong recommendation: adapt this exact wrapper
   pattern for the UR7e+GELLO EEF-relative takeover mode**, rather than reinventing frame math. The key
   generalizable insight is "compute a per-step transform from the robot's live pose, apply it to both
   autonomous and human actions" — this collapses the user's two proposed fixes (EEF-relative-delta AND
   joint-delta-only) into one well-tested pattern, and suggests EEF-relative (not joint-space) is the
   proven path, since that's what HIL-SERL's own real-world deployment uses.
5. **SpaceMouse's deadband-based takeover trigger (`norm(expert_a) > 0.001` swaps action for that tick,
   no explicit press-to-grab button) is a workable pattern but has a DIRECT ANALOGUE PROBLEM for
   GELLO**: SpaceMouse is spring-centered (returns to zero when released), so "moved beyond deadband"
   cleanly means "human is actively inputting something right now." **GELLO has no such self-centering
   — it holds whatever joint pose the human left it in.** A naive port of the deadband-on-magnitude
   rule would misfire constantly (GELLO's static pose vs. a moving base policy would look like a
   permanent large "delta", or a threshold on absolute pose would falsely trigger even when the human
   isn't touching it). This is the crux gap: **GELLO intervention detection needs an explicit
   press-to-engage / release-to-disengage signal (e.g. dedicated button/pedal/UI toggle), not a
   magnitude-based deadband**, precisely because torque-free GELLO has no rest state to compare against.
   This must be flagged as a required redesign, not reused.

### Must be redesigned for the real UR7e platform
6. **Impedance/compliance control layer is Franka-specific** (`serl_franka_controllers`, ROS
   dynamic-reconfigure stiffness params, the two-mode COMPLIANCE_PARAM/PRECISION_PARAM stiffness+clip
   scheme). UR7e will need an equivalent real-time reference-limiting layer — either via UR's built-in
   admittance/force mode (RTDE) or a custom compliant controller — replicating the *pattern* (per-axis
   asymmetric reference-delta clipping, phase-dependent stiffness) even though the concrete API differs
   entirely.
7. **`ABS_POSE_LIMIT_LOW/HIGH` safety box is per-task, hand-tuned, centered on the task's target pose,
   asymmetric per axis** — not a generic robot-workspace box. For "banana in pot," expect to hand-tune
   a similarly tight box around the pot/banana workspace, not reuse Franka's numeric bounds.
8. **Camera crop windows (`IMAGE_CROP` lambdas) and camera serials are hand-tuned per physical rig** —
   budget time to redo this for the actual UR7e camera mounts; there's no generic default that transfers.
9. **Action scale tuple (translation/rotation/gripper scaling) is task+platform specific** and directly
   controls how "jerky" any given policy action can be — this should be tuned conservatively for UR7e
   given the added risk vector of the takeover-jerk problem the user is trying to solve; a smaller
   ACTION_SCALE reduces worst-case jump magnitude from EITHER a bad policy action or an imperfect
   takeover transition.

### Unresolved / needs follow-up verification (do not treat as established without re-checking primary sources)
10. Exact UTD ratio multiplier, learner batch size, learning rate, and full replay buffer capacity were
    NOT successfully extracted verbatim in this pass (WebFetch's summarizing intermediary model reported
    these as "not visible in this file" for the files fetched). A follow-up pass should directly open
    `examples/train_rlpd.py`'s learner loop (the part after the actor/learner branch) and
    `examples/experiments/experiments_config.py` / `CONFIG_MAPPING` / any shared base `TrainConfig` for
    `utd_ratio`, `batch_size`, `replay_buffer_capacity`, `learning_rate` fields.
11. LayerNorm usage in the critic MLP not confirmed verbatim — RLPD's paper strongly recommends
    LayerNorm+high-UTD as a package; should be verified directly against
    `serl_launcher/networks/mlp.py` before assuming it's on/off.
12. Control frequency (Hz) not recovered from any fetched file this pass — likely defined in
    `franka_env/envs/franka_env.py`'s main step loop or a ROS control-rate param; needed for UR7e RTDE
    loop-rate matching (UR7e RTDE typically runs 125-500Hz internally, but HIL-SERL's actual policy
    control-loop rate — probably 10-20Hz based on typical RLPD/manipulation setups — needs confirming,
    do not assume without checking `franka_env.py`).
13. Vision encoder frozen-vs-finetuned status not confirmed verbatim (`encoder_type="resnet-pretrained"`
    string suggests a named preset in a factory function not directly inspected).
14. Whether `intvn_data_store` / `data_store` separation in the actor is what actually drives the
    demo-vs-RL-buffer dual-write on the learner side, vs. some other tagging mechanism, was inferred
    but not directly confirmed by reading the learner-side buffer-write code — plausible high-confidence
    inference, not a confirmed fact.

### Note on source
All code-level facts above were obtained via WebFetch, which internally summarizes fetched pages through
an intermediate model rather than returning raw bytes — quoted "verbatim" code blocks in this note are
reproductions from that intermediate summarization and were cross-checked for internal consistency
across multiple fetches (e.g., `RelativeFrame` and `SpacemouseIntervention` were each fetched more than
once via different prompts and produced identical logic), which gives reasonable confidence they are
accurate, but a final implementation pass should clone `github.com/rail-berkeley/hil-serl` directly and
read the files locally (git clone, not WebFetch) to remove this residual uncertainty, especially for the
"unverified" hyperparameters in section (f)/(g)/note 10-13.
