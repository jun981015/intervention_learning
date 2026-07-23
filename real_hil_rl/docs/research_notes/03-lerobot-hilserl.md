# LeRobot HIL-SERL port deep-dive (/home/theo_lab/lerobot)

Scope: `src/lerobot/rl/`, `src/lerobot/processor/hil_processor.py`, `hilserl_configs/`,
`examples/tutorial/rl/`. NOTE: the repo already contained two prior analysis docs at
`/home/theo_lab/lerobot/HILSERL_CURRENT_SETUP.md` (Korean, sim-run-specific summary) and
`/home/theo_lab/lerobot/HILSERL_CUSTOM_RL_NOTES.md` (Korean, "how to add a custom RLAlgorithm"
guide, 17 verified gotchas) — both written by an earlier Opus recon pass in *this same repo*.
I read both in full, verified the load-bearing claims against source, and add below what those
docs don't cover: the real-robot (non-sim) code path, the reward classifier, config schema, and
— most important for the user's stated confusion — how (or whether) a "base policy" is obtained.

## 0. TL;DR for the planner

- **There is no BC/imitation-learning base-policy-training step in this reference implementation.**
  The SAC `GaussianActorPolicy` is **randomly initialized** at the start of online RL. The
  "base policy" behavior the user is imagining (a policy trained offline on the banana dataset,
  deployed to drive the robot autonomously, then HIL-SERL improves it online) **does not exist
  in lerobot's HIL-SERL path as shipped**. What lerobot does instead is RLPD-style: preload a
  demo dataset into an **offline replay buffer**, mix it 50:50 with the online buffer
  (`OnlineOfflineMixer`, `online_ratio=0.5`) from step 0 of SAC training, and rely on off-policy
  critic/actor updates to absorb the demo distribution quickly. No forward-pass-only "run this
  pretrained policy autonomously" mode is wired into `learner.py`/`actor.py`. Only
  `rl/eval_policy.py:68` calls `policy.from_pretrained(...)`, and that's a separate offline-eval
  script, not part of the actor/learner training loop.
- **The GELLO "violent jerk" problem is real and unsolved in this codebase.** LeRobot's own
  leader-arm teleop path (`SOLeader.get_action()`, same class of device as GELLO — passive,
  torque-free, absolute joint encoder readout) does **naive direct joint copy**: leader's raw
  `Present_Position` becomes the follower's `Goal_Position` with zero blending/relative-motion
  logic (`gym_manipulator.py:255-259`, `RobotEnv.step`). The gamepad/keyboard teleop devices used
  in the actual working sim example sidestep this entirely because they emit **zero-centered
  deltas** (`delta_x/delta_y/delta_z`), not absolute poses — so intervention "restart" is
  bumpless by construction for those devices. There is no reference code anywhere in this repo
  for reconciling a leader arm's absolute pose against the follower's current (possibly
  policy-driven) pose. This is exactly the gap the user's WIP fix in `gello_software` targets;
  it must be built new for `real_hil_rl/`, not ported.

## 1. Distributed actor-learner architecture

```
ACTOR PROCESS (robot/sim, CPU)                    LEARNER PROCESS (GPU)
RobotEnv.step() -> reward=0.0, terminated=False    LearnerService (gRPC, 3 streams) [learner_service.py:46]
  (env NEVER computes reward/done)                 process_transitions() [learner.py:946]
act_with_policy loop [actor.py:232,303]              -> online ReplayBuffer.add()   [buffer.py:81]
  obs -> preprocessor -> policy.select_action         -> IS_INTERVENTION -> ALSO offline buffer.add()
    [actor.py:316]
  -> InterventionActionProcessorStep                OnlineOfflineMixer(online_ratio) [data_mixer.py:43]
     (policy action -> teleop action swap if           -> RLTrainer.algorithm.update(iterator)
      is_intervention)  [hil_processor.py:468-531]        [trainer.py:27]
  -> Transition{state,action,reward,done,
      complementary_info[IS_INTERVENTION]}           algorithm.get_weights() --push--> actor [actor.py:389]
                                                        (episode-boundary only, default every 4s /
     gRPC transport: torch.save bytes,                  policy_parameters_push_frequency=50)
     chunk 2MB / max 4MB [transport/utils.py:28]
```

Three deliberate separation-of-concerns choices baked into the architecture (relevant if we
reuse this skeleton for real_hil_rl):
1. `RobotEnv`/gym env NEVER computes reward or `done` — always returns `reward=0.0,
   terminated=False` (`gym_manipulator.py:270-280` sim path is architecturally identical:
   `RobotEnv.step` for the real robot also hardcodes `reward=0.0, terminated=False, truncated=False`
   at lines 270-272). All reward/termination logic lives in the **processor pipeline**
   (`InterventionActionProcessorStep`, `RewardClassifierProcessorStep`). This buys env
   reusability across tasks/reward sources.
2. The RL **algorithm owns the critic**; the **policy is a separate object** referenced as
   `algorithm.policy`. `SACAlgorithm` reaches into `policy.encoder_critic` / `policy.actor`
   attribute names directly (`sac_algorithm.py:486`) and calls
   `policy.get_optim_params()["actor"]` — i.e. SACAlgorithm is hard-coupled to
   `GaussianActorPolicy`'s attribute names. Swapping in a different policy architecture (e.g. a
   diffusion/ACT-style base policy) requires writing a new `RLAlgorithm` subclass, not just
   swapping the policy class.
3. Transport moves **opaque bytes** (`torch.save` serialization) so obs/action shape changes
   (different camera count/resolution, EE vs joint action dims) don't touch transport code.

### Key files
| File | Role |
|---|---|
| `rl/actor.py` | actor process: `act_with_policy` (`:232`), gRPC client to learner (`:435-700`) |
| `rl/learner.py` | learner process: `train` (`:139`), `LearnerService` bootstrap (`:479`), `process_transitions` (`:946`), checkpoint save (`:549`)/resume (`:674`) |
| `rl/learner_service.py` | `LearnerService` gRPC servicer (`:46`), algorithm-agnostic |
| `rl/trainer.py` | `RLTrainer` (`:27`) — thin wrapper calling `algorithm.update(iterator)` |
| `rl/buffer.py` | `ReplayBuffer` (`:81`) — ring buffer, DrQ-style image aug, async prefetch, `from/to_lerobot_dataset()` |
| `rl/data_sources/data_mixer.py` | `OnlineOfflineMixer` (`:43`) — `online_ratio` controlled batch mixing |
| `rl/algorithms/base.py` | `RLAlgorithm` ABC (`:44`) — 5 abstract methods: `update`, `make_optimizers_and_scheduler`, `load_weights`, `state_dict`, `load_state_dict`. `get_weights` NOT abstract (default `{}` at `:106`) but MUST be overridden or actor never receives weights |
| `rl/algorithms/sac/sac_algorithm.py` | `SACAlgorithm` — `update:179`, `make_optimizers:463`, `get_weights:501`, `load_weights:512`, `state_dict:520`, `load_state_dict:537`, `CriticHead:597`/`CriticEnsemble:628` |
| `rl/algorithms/factory.py` | `get_algorithm_class` (`:46`) — **hardcoded `if name=="sac": return SACAlgorithm`** (`:62`), NOT registry-driven. Adding a new algorithm requires editing this file's elif chain. Config-side `make_algorithm_config` IS registry-driven (asymmetric, documented gotcha) |
| `rl/gym_manipulator.py` | env + processor-pipeline construction, both sim and real-robot paths (see §3) |
| `processor/hil_processor.py` | HIL intervention mechanics, reward-classifier wiring, gripper penalty, image crop/resize (652 lines total) |
| `rl/joint_observations_processor.py` | `JointVelocityProcessorStep`, `MotorCurrentProcessorStep` — optional obs augmentation for real robots |
| `rewards/classifier/` | binary success `Classifier` model + config + processor |
| `rl/train_rl.py` | `TrainRLServerPipelineConfig` — top-level config dataclass; `.validate()` at `:47` **silently falls back to SAC** if `algorithm is None` in JSON |

## 2. Real-robot env/processor pipeline (the part sim docs don't cover)

`make_robot_env(cfg)` (`gym_manipulator.py:304-364`) branches on `cfg.name`:
- `"gym_hil"` → asserts `cfg.robot is None and cfg.teleop is None`, builds a MuJoCo `gym.make`
  env via the `gym_hil` package (sim-only, see §5 below for exactly what's swappable).
- else (**real robot path**, `cfg.name` defaults to `"real_robot"`, registered as
  `"gym_manipulator"` in `EnvConfig.register_subclass`) → asserts `cfg.robot is not None and
  cfg.teleop is not None`, then:
  ```python
  robot = make_robot_from_config(cfg.robot)
  teleop_device = make_teleoperator_from_config(cfg.teleop)
  teleop_device.connect()
  env = RobotEnv(robot=robot, use_gripper=..., display_cameras=..., reset_pose=fixed_reset_joint_positions)
  ```

### `RobotEnv` (`gym_manipulator.py:123-301`) — the real-hardware gym wrapper
- `_get_observation()` (`:169`): reads `robot.get_observation()`, extracts `agent_pos` =
  concatenated `{motor}.pos` joint values (array, dtype implied float), plus a `pixels` dict
  keyed by camera name, plus the raw `{motor}.pos` scalars merged into the dict top-level.
- `_setup_spaces()` (`:179`): observation space = `Dict` of per-camera `Box(0,255,shape,uint8)`
  image spaces + one `observation.state` `Box(0,10,shape=agent_pos.shape,float32)`.
  **Action space is hardcoded 3-dim EE-delta `Box([-1,-1,-1],[1,1,1])`, +1 dim
  `[0,2]` if `use_gripper`** (`:207-222`) — i.e. real-robot RobotEnv, like the sim env, assumes
  **EEF-delta action space by default**, NOT joint space. (This is enforced at the raw
  `gym.Env.action_space` metadata level; whether it's actually EE-delta vs joint-delta at
  runtime depends on which processor steps are attached — see below.)
- `reset()` (`:224`): if `reset_pose` set, calls `reset_follower_position()` (`:108`) — a
  linear-interpolated 50-step trajectory from current position to a **fixed absolute joint
  target**, written via `bus.sync_write("Goal_Position", ...)` with `precise_sleep(0.015)` per
  step. This is the *only* "smooth motion" logic in the whole real-robot stack, and it's for
  **episode reset**, not for **intervention takeover** — it doesn't address the GELLO problem.
- `step(action)` (`:255-280`): **treats `action` as literal per-motor joint targets** —
  `joint_targets_dict = {f"{key}.pos": action[i] for i, key in enumerate(self.robot.bus.motors.keys())}`
  then `robot.send_action(joint_targets_dict)` directly, no IK, no blending. `reward=0.0,
  terminated=False, truncated=False` always (same env/reward-separation principle as sim). The
  actual EE-delta → joint-target conversion happens **upstream in the action processor
  pipeline** (IK steps), not inside `RobotEnv` itself — `RobotEnv.step` is generically
  joint-space; whatever action lands here after the processor pipeline is what gets sent raw to
  the motors.

### `make_processors()` real-robot branch (`gym_manipulator.py:418-538`)
Builds two `DataProcessorPipeline`s: an **env/observation pipeline** and an **action pipeline**.

Env/obs pipeline (conditionally assembled):
`VanillaObservationProcessorStep` → optional `JointVelocityProcessorStep(dt=1/fps)` → optional
`MotorCurrentProcessorStep(robot)` → optional `ForwardKinematicsJointsToEEObservation` (needs
`kinematics_solver`, adds EE pose to obs if `add_ee_pose_to_observation`) → optional
`ImageCropResizeProcessorStep` → `TimeLimitProcessorStep` → optional
`GripperPenaltyProcessorStep` (only if `max_gripper_pos` configured) → optional
`RewardClassifierProcessorStep` (only if `reward_classifier.pretrained_path` set — **if unset,
reward silently stays 0 forever**, gotcha already flagged in `HILSERL_CUSTOM_RL_NOTES.md`) →
`AddBatchDimensionProcessorStep` → `DeviceProcessorStep`.

Action pipeline:
`AddTeleopActionAsComplimentaryDataStep(teleop_device)` — calls `teleop_device.get_action()` and
stashes the raw device output into `complementary_data["teleop_action"]` →
`AddTeleopEventsAsInfoStep(teleop_device)` — calls `teleop_device.get_teleop_events()` (requires
`HasTeleopEvents` protocol: `is_intervention`, `terminate_episode`, `success`,
`rerecord_episode`) → `InterventionActionProcessorStep` (swaps policy action for teleop action if
intervening, sets `reward=float(success)`, `done=terminate_episode or (terminate_on_success and
success)`) → **then, only if `cfg.processor.inverse_kinematics is not None`**, a full IK chain:
`MapTensorToDeltaActionDictStep` → `MapDeltaActionToRobotActionStep` → `EEReferenceAndDelta`
(kinematics, `end_effector_step_sizes`, `use_latched_reference=False`, `use_ik_solution=True`) →
`EEBoundsAndSafety(end_effector_bounds)` → `GripperVelocityToJoint` (`discrete_gripper=True`) →
`InverseKinematicsRLStep(kinematics, initial_guess_current_joints=False)` →
`RobotActionToPolicyActionProcessorStep`.

`kinematics_solver = RobotKinematics(urdf_path=..., target_frame_name=..., joint_names=motor_names)`
(`:425-429`, class imported from `lerobot.model`) is **URDF-driven and generic** (not hardcoded
to SO-100/SO-101 kinematics) — this is genuinely reusable: pointing `urdf_path` at a UR7e URDF
and `target_frame_name` at the UR7e TCP frame, with `motor_names` = UR7e's 6 joint names, is
architecturally plausible without rewriting the IK step classes themselves (they live in
`lerobot.robots.so_follower.robot_kinematic_processor` — the *module path* is
SO-follower-specific but the classes (`EEReferenceAndDelta`, `EEBoundsAndSafety`,
`InverseKinematicsRLStep`, `GripperVelocityToJoint`, `ForwardKinematicsJointsToEEObservation`)
take `kinematics`/`motor_names` as constructor args and don't obviously special-case SO-100
joint counts inside their logic — **NOT independently verified against their full source in this
pass; flagged as unconfirmed and worth a follow-up read before relying on it.**

### Config dataclasses (`src/lerobot/envs/configs.py:237-317`)
```python
class HILSerlRobotEnvConfig(EnvConfig):   # registered "gym_manipulator"
    robot: RobotConfig | None
    teleop: TeleoperatorConfig | None
    processor: HILSerlProcessorConfig

class HILSerlProcessorConfig:
    control_mode: str = "gamepad"          # e.g. "keyboard" | "leader" seen in examples
    observation: ObservationConfig | None  # add_joint_velocity/add_current/add_ee_pose/display_cameras
    image_preprocessing: ImagePreprocessingConfig | None   # crop_params_dict, resize_size
    gripper: GripperConfig | None          # use_gripper: bool=True, gripper_penalty: float=0.0
    reset: ResetConfig | None              # fixed_reset_joint_positions, reset_time_s=5.0, control_time_s=20.0, terminate_on_success=True
    inverse_kinematics: InverseKinematicsConfig | None  # urdf_path, target_frame_name, end_effector_bounds: dict[str,list[float]], end_effector_step_sizes: dict[str,float]
    reward_classifier: RewardClassifierConfig | None    # pretrained_path, success_threshold=0.5, success_reward=1.0
    max_gripper_pos: float | None = 100.0
```
If `inverse_kinematics` is left `None`, the action pipeline has **no IK steps at all** — the raw
policy/teleop action tensor is passed straight through to `RobotEnv.step` as literal joint
targets. **This is the exact code path a naive UR7e/GELLO joint-teleop integration would hit**,
and it is the path with zero pose-reconciliation logic.

## 3. HIL intervention mechanism — mechanics and the GELLO-relevant gap

`InterventionActionProcessorStep` (`hil_processor.py:451-551`, `@ProcessorStepRegistry.register
("intervention_action_processor")`):
- Reads `is_intervention`, `terminate_episode`, `success`, `rerecord_episode` from
  `transition[INFO]` (populated upstream by `AddTeleopEventsAsInfoStep` from
  `teleop_device.get_teleop_events()`).
- If `is_intervention and teleop_action is not None`: **overwrites** `transition[ACTION]` —
  builds a fixed-order tensor `[delta_x, delta_y, delta_z, (gripper)]` from the teleop_action
  dict (`:496-511`), i.e. the intervention path assumes teleop devices natively speak
  **EE-delta format with hardcoded key names** `delta_x/delta_y/delta_z/gripper`. A leader-arm
  device like GELLO or `SOLeader` that emits **absolute per-joint positions** would need a
  translation layer BEFORE this step to either (a) convert to EE-deltas, or (b) bypass this
  dict-shape assumption entirely with a joint-delta variant.
- `reward = float(success)`, `done = terminate_episode or (terminate_on_success and success)` —
  intervention step is the **sole place reward gets set** when no reward classifier is attached;
  it's driven purely by teleop-reported `success` events, not by the classifier.
- Granularity: **per control-step**, not mid-inference. `policy.select_action` always runs to
  completion every step; this processor decides post-hoc whether to keep the policy action or
  swap it. No episode restart, no mode-switch cost — control-loop frequency (e.g. 10Hz) is the
  reaction granularity. Intervention start/stop is a plain boolean flip with **no transition
  smoothing whatsoever** — confirming the take-over "snap" risk is architectural, not just a
  GELLO peculiarity, whenever the teleop device's `get_action()` output isn't already
  delta-shaped relative to a moving reference.

`get_teleop_events()` is a `Protocol` (`HasTeleopEvents`, `hil_processor.py:49-70`,
`@runtime_checkable`), checked via `_check_teleop_with_events` (`:77-91`) which explicitly names
`GamepadTeleop, KeyboardEndEffectorTeleop` as the only compatible implementations known to the
error message — **`SOLeader`/leader-arm teleoperators are not in this compatibility list**,
consistent with leader-arm HIL not really being a first-class supported path here.

### Why gamepad/keyboard don't have the jerk problem, and why the leader-arm path does
- `GamepadTeleop.get_action()` (`teleop_gamepad.py:90-104`): reads a joystick, returns
  `{"delta_x":..,"delta_y":..,"delta_z":..}` — **zero-centered deltas**, applied relative to
  whatever the current EE pose is. No pose mismatch is possible by construction: releasing and
  re-grabbing the stick just resumes emitting near-zero deltas.
- `SOLeader.get_action()` (`so_leader.py:146-152`): `action = self.bus.sync_read("Present_Position")`,
  returned essentially verbatim as `{motor}.pos` **absolute** values. In the real-robot
  `RobotEnv.step()` these get written directly as `Goal_Position` targets
  (`gym_manipulator.py:257-259`) — **exactly the naive "follow leader joints" pattern the user
  identified as broken**, with no reference-frame latching, no relative-delta computation, no
  blending ramp. `examples/tutorial/rl/hilserl_example.py` (SO100 leader/follower tutorial,
  `control_mode="leader"`, lines 254-258) uses this exact unmodified path.
- **Conclusion**: lerobot's own leader-arm HIL example has the identical failure mode the user
  is trying to fix for GELLO+UR7e. There is no prior art here for "bumpless take-over"; the
  user's planned fix (EEF-relative-delta or joint-delta-only takeover, latching a reference at
  intervention-start) is genuinely novel work relative to this codebase, not a port.

## 4. GaussianActorPolicy / SAC model (verifies + supplements existing notes)

Confirmed against `hilserl_configs/gym_hil_keyboard_train.json` + `GaussianActorConfig`
(`policies/gaussian_actor/configuration_gaussian_actor.py:80-119`):
- Obs: `observation.images.front` and `.wrist`, both `[3,128,128]` (CHW, presumably uint8→float
  normalized MEAN_STD with imagenet stats `[0.485,0.456,0.406]/[0.229,0.224,0.225]`),
  `observation.state` shape `[18]` = 7 joint pos + 7 joint vel + 1 gripper + 3 EE xyz (Franka
  Panda specific decomposition — **will not transfer to UR7e's 6-DoF + gripper state layout
  as-is**).
- Action out: `[3]` continuous (Δxyz) in config `output_features`, but env action space is `[4]`
  once gripper is appended (`use_gripper=True`) — gripper handled by a **separate
  `DiscreteCritic`** (argmax over `num_discrete_actions=3`), not emitted by the Gaussian actor
  head. This split continuous/discrete action design is itself a real-robot design decision to
  carry forward or deliberately drop for UR7e+GELLO (which likely wants a continuous or binary
  gripper signal from GELLO's gripper joint, not a 3-way discrete classifier).
- `vision_encoder_name: "lerobot/resnet10"`, `freeze_vision_encoder: true`, `shared_encoder:
  true` (actor+critic share the frozen visual backbone + `SpatialLearnedEmbeddings`),
  `latent_dim: 64`, `image_encoder_hidden_dim: 32`, `state_encoder_hidden_dim: 256`.
- SAC hyperparams from config: `actor_lr=critic_lr=temperature_lr=3e-4`, `discount=0.97`,
  `critic_target_update_weight=0.005`, `num_critics=2`, `temperature_init=0.01` (deliberately low
  — HILSERL_CUSTOM_RL_NOTES.md gotcha #16: high temperature drowns out human intervention
  signal), `utd_ratio=2`, `batch_size=256`, `online_step_before_learning=100`,
  `online_buffer_capacity=offline_buffer_capacity=10000`.
- **No `pretrained_policy_path` / warm-start field anywhere in `GaussianActorConfig`,
  `RLAlgorithmConfig`, or the learner's resume logic** (`learner.py:674-728` `handle_resume_logic`
  only resumes an **interrupted SAC run from its own checkpoint**, loading
  `train_config.json` + `state_dict()` — it is not a mechanism for seeding SAC from an
  independently-trained BC/IL policy). This reconfirms §0: no base-policy-pretraining path
  exists to port.

## 5. Reward classifier

Standalone binary success classifier, entirely decoupled from the SAC actor/critic training
loop:
- `examples/tutorial/rl/reward_classifier_example.py` (66 lines): loads a `LeRobotDataset` of
  labeled demo episodes (`lerobot/example_hil_serl_dataset`), builds
  `RewardClassifierConfig(num_cameras=len(camera_keys), model_name="microsoft/resnet-18")`,
  trains via `make_reward_model` + `make_reward_pre_post_processors`
  (`lerobot.rewards.factory`), 5 epochs, `reward_model.push_to_hub(...)`.
- Model: `Classifier(PreTrainedRewardModel)`
  (`rewards/classifier/modeling_classifier.py:100`) — per-camera image features concatenated
  (`input_dim * num_cameras` → `hidden_dim` Linear, `:193`), `predict_reward(batch,
  threshold=0.5)` (`:279`) returns a binary/probability success signal.
- Online wiring: `RewardClassifierProcessorStep` (`hil_processor.py:553-652`,
  `@__post_init__` at `:577` does `Classifier.from_pretrained(pretrained_path)` internally) is
  inserted into the env pipeline **only if** `cfg.processor.reward_classifier.pretrained_path is
  not None` (`gym_manipulator.py:478-490`); otherwise reward is whatever
  `InterventionActionProcessorStep` sets from teleop `success` events (or 0). Caveat already
  flagged in `HILSERL_CUSTOM_RL_NOTES.md`: `RewardClassifierProcessorStep` hardcodes
  `Classifier.from_pretrained` — doesn't call the generic `make_reward_model`/SARM/TOPReward
  factories, so a custom reward-model architecture needs its own ProcessorStep, not a
  config swap.
- For the banana task, a comparable classifier would need its own labeled
  success/failure dataset from the real UR7e camera stream — separate data-collection +
  training effort, independent of the base-policy question.

## 6. What's MuJoCo/sim-specific vs reusable

**Sim-specific, must be swapped/replaced entirely:**
- `gym_hil` package + `gym.make("gym_hil/PandaPickCubeKeyboard-v0", ...)` env registration
  (`gym_manipulator.py:314-340`) — Franka Panda MuJoCo model, `mujoco_gym_env.py` (in the
  `gym-hil` package, not this repo) computing `get_robot_state`/`apply_action` via
  operational-space control (IK inside MuJoCo, not the `RobotKinematics`/URDF path used for
  real robots).
- `GymHILAdapterProcessorStep`, `Numpy2TorchActionProcessorStep` (sim-obs-shape adapters).
- Sim auto-reward (`reward=1` on cube lift height threshold) — no reward classifier used for
  sim; real setup MUST use a trained classifier or teleop-`success`-event reward.
- 128×128 camera resolution, 2 fixed cams (`front`, `wrist`), 10 FPS, 30s episodes — all
  task/embodiment-specific constants from the Panda cube task, not framework requirements.
- `gym-hil==0.1.13` / `mujoco==3.8.1` / `gymnasium>=1.1.1,<2.0.0` pinned deps
  (`HILSERL_CUSTOM_RL_NOTES.md` §5b) — irrelevant to a real-robot deployment except gymnasium.
- Demo dataset `lilkm/pick_cube_franka_panda_30` (30 episodes / 458 transitions, gamepad-collected)
  — obviously task-specific, replaced by whatever the banana-task demo dataset is.

**Reusable / framework-level, not sim-coupled:**
- Entire actor-learner distributed loop: `actor.py`, `learner.py`, `learner_service.py`,
  `trainer.py`, gRPC transport (`transport/utils.py:28`).
- `ReplayBuffer`, `OnlineOfflineMixer` — algorithm/embodiment-agnostic.
- `RLAlgorithm`/`RLAlgorithmConfig` extension points (`base.py`, `configs.py`) — SAC can be kept
  or subclassed/replaced.
- `SACAlgorithm`/`GaussianActorPolicy` network code (encoders, critics) — reusable as long as
  the user keeps a Gaussian-actor+SAC design; obs/action dims are config-driven, not hardcoded
  to Panda (the 18-dim state vector and 3-dim action are *config values* in this task's JSON,
  not framework constants).
- `InterventionActionProcessorStep`, `RewardClassifierProcessorStep`, `GripperPenaltyProcessorStep`,
  `ImageCropResizeProcessorStep`, `TimeLimitProcessorStep` — generic `ProcessorStep`s, reusable,
  though `InterventionActionProcessorStep`'s hardcoded `delta_x/delta_y/delta_z/gripper` dict
  shape (§3) is a real constraint to either keep (make GELLO's teleop emit that dict shape) or
  fork.
- `RobotKinematics` (URDF-driven IK, `lerobot.model`) + the kinematics processor steps
  (`EEReferenceAndDelta`, `EEBoundsAndSafety`, `InverseKinematicsRLStep`,
  `GripperVelocityToJoint`, `ForwardKinematicsJointsToEEObservation`) — plausibly reusable for
  UR7e if pointed at a UR7e URDF, **but unverified in depth this pass** (module lives under
  `lerobot.robots.so_follower.robot_kinematic_processor`, naming suggests possible SO-arm
  coupling not yet ruled out).
- `RobotEnv` real-hardware gym wrapper shape (obs dict schema, action-as-joint-targets contract)
  — reusable pattern; would need a UR7e `Robot`/`RobotConfig` implementation
  (`make_robot_from_config`) that this repo does not currently have (UR7e is not among
  `so_follower`/`koch`/`omx`/etc. robot implementations found).

## 7. Concrete implications for real_hil_rl/ (UR7e + GELLO)

1. **Base policy must be built outside this loop.** If the user wants a policy trained on the
   banana dataset to autonomously drive the robot from the start (not random-init SAC), that
   requires either: (a) a separate BC/IL pretraining stage producing a checkpoint, then a new
   weight-initialization path into `GaussianActorPolicy` (architecture-matching required — a
   diffusion/ACT-style BC policy's weights won't map onto SAC's actor/critic heads), or (b) run
   the BC policy as an independent "autonomous mode" action source (not the SAC actor at all),
   and let HIL-SERL's SAC layer learn purely from online + intervention data, with control
   handed to the BC policy vs. SAC-policy vs. human as a three-way state machine — closer to (b)
   given the coupling documented in §0/§4. This decision needs to be made explicitly; lerobot
   gives no default answer.
2. **The bumpless-takeover fix is 100% new work.** Neither the gamepad/keyboard path (deltas by
   construction) nor the leader-arm path (naive absolute copy, `so_leader.py:146-152` +
   `gym_manipulator.py:257-259`) implements reference-latching. The
   `InterventionActionProcessorStep` swap point (`hil_processor.py:495-511`) is the natural
   integration point to insert GELLO-delta-vs-latched-reference logic, but the dict-shape
   contract (`delta_x/delta_y/delta_z/gripper`) either needs to be respected by a GELLO adapter
   emitting deltas relative to a latched intervention-start reference, or the processor step
   needs a joint-delta variant.
3. **Reward**: for a real "put the right banana in the pot" task, plan on training a
   `Classifier` (§5) from a labeled success/fail dataset captured on the real camera(s), wired
   via `RewardClassifierConfig.pretrained_path`; sim's auto-reward has no real analog.
4. **Camera format**: reference assumes small (128×128), 1-2 fixed camera(s), 10 FPS,
   ImageNet-normalized. Real UR7e setup's actual camera resolution/count is unspecified by this
   codebase — whatever it is, `ImageCropResizeProcessorStep` exists to downsize/crop to whatever
   the frozen `resnet10`/`resnet18` backbones expect; frozen-encoder assumption itself may need
   revisiting if real camera quality/domain differs a lot from the Panda-cube-sim-adjacent demo
   images the backbone was likely tuned against.
5. **UR7e integration**: no existing `Robot`/`RobotConfig` for UR-series arms in this lerobot
   checkout — a new robot backend is needed regardless of the HIL-SERL question (separate from
   `real_hil_rl/` scope but a hard prerequisite).
6. **`factory.py:62` hardcoded elif + `train_rl.py:47` silent-SAC-fallback** are real footguns
   if the user ends up writing a custom `RLAlgorithm` — both already documented in
   `HILSERL_CUSTOM_RL_NOTES.md` gotchas #1 and #6, re-confirmed here.
7. **Not independently re-verified this pass** (time-boxed): full internals of
   `EEReferenceAndDelta`/`InverseKinematicsRLStep` for SO-arm-specific coupling; thread-safety
   of concurrent `ReplayBuffer.add()`+`sample()` (flagged unresolved in
   `HILSERL_CUSTOM_RL_NOTES.md` too); exact `RobotKinematics` backend (which IK solver library)
   in `lerobot.model`.
