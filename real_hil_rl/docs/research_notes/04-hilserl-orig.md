# Berkeley HIL-SERL original code analysis (/home/theo_lab/hil-serl)

Repo layout: `serl_launcher/serl_launcher/` (JAX training stack: agents, networks, data, wrappers, vision) +
`serl_robot_infra/` (Franka-specific gym envs, camera capture, spacemouse, Flask robot server) +
`examples/` (train scripts + per-task experiment configs: ram_insertion, usb_pickup_insertion, object_handover, egg_flip).

## 1. Reward classifier

`serl_launcher/serl_launcher/networks/reward_classifier.py`
- `BinaryClassifier(nn.Module)` (L17-29): `encoder_def(x) -> Dense(256) -> Dropout(0.1) -> LayerNorm -> relu -> Dense(1)`. Also `NWayClassifier` (L31-44) for multi-stage/staged reward (n_way logits, one per stage).
- `create_classifier()` (L47-134): builds encoders per `image_key` using `resnetv1_configs["resnetv1-10-frozen"]` (`pre_pooling=True`) + `PreTrainedResNetEncoder` (`pooling_method="spatial_learned_embeddings"`, `num_spatial_blocks=8`, `bottleneck_dim=256`), wrapped by `EncodingWrapper(use_proprio=False, enable_stacking=True, image_keys=...)` — i.e. **classifier sees only images, not proprio/state**, and stacks obs_horizon frames into channel dim (`enable_stacking=True`).
  - Auto-downloads `resnet10_params.pkl` from `https://github.com/rail-berkeley/serl/releases/download/resnet10/resnet10_params.pkl` to `~/.serl/`, loads into `TrainState` (`optax.adam(1e-4)`), then **only copies weights for keys present in `pretrained_encoder`** (i.e. keeps ResNet-10 frozen/pretrained, output head trained from scratch).
- `load_classifier_func()` (L136-156): restores a `flax.training.checkpoints` checkpoint, returns a `jax.jit`-compiled `func(obs) -> logits`.
- Companion `networks/classifier.py`: a second, differently-shaped `BinaryClassifier(pretrained_encoder, encoder, network, enable_stacking)` with a `return_encoded` / `classify_encoded` two-stage forward (encode once, classify later) — used for staged/precomputed-embedding classification. Two competing classifier implementations exist in the codebase (mild duplication/tech debt worth noting, not copying).

`examples/train_reward_classifier.py` (5.4KB, 162 lines):
- Loads `classifier_data/*success*.pkl` → `pos_buffer` (label=1, capacity 20000) and `*failure*.pkl` → `neg_buffer` (label=0, capacity 50000), both `ReplayBuffer(..., include_label=True)`.
- Filters out any transition whose `observations` has an `"images"` key literally named `images` (i.e. dict wrapped) — expects flat per-camera keys.
- `action` field is **not real**: `trans['actions'] = env.action_space.sample()` — the classifier training path ignores actions entirely, it's image→label only.
- Batch = concat(equal pos/neg, `batch_size//2` each) → **balanced-class oversampling every step**, not full-dataset epochs (`num_epochs=150` outer loop, each "epoch" is really one balanced minibatch).
- Data aug: `batched_random_crop(padding=4)` applied per classifier_keys image, fresh RNG each step.
- Loss: `optax.sigmoid_binary_cross_entropy(logits, labels).mean()`; train_accuracy computed at `sigmoid(logits) >= 0.5`.
- Saves via `flax.training.checkpoints.save_checkpoint(..., overwrite=True)`.

Usage at inference: `MultiCameraBinaryRewardClassifierWrapper` (see below) calls `sigmoid(classifier(obs)) > threshold` — thresholds are tuned per task in each experiment's `config.py` (e.g. ram_insertion uses `> 0.85` AND an extra proprio z-height gate `obs['state'][0,6] > 0.04` to reduce false positives — **classifier is not fully trusted alone**; task authors hand-add a proprio sanity check). `MultiStageBinaryRewardClassifierWrapper` (wrappers.py L69-100) uses **N separate classifiers**, one per stage, each firing once (`sigmoid>=0.75`) and latching (`self.received[i]`), reward = count of newly-satisfied stages, done when `all(received)`.

## 2. SAC/RLPD agent

`serl_launcher/serl_launcher/agents/continuous/sac.py` (555 lines) — plain **SAC** (`class SACAgent(flax.struct.PyTreeNode)`), REDQ-style ensemble critic support built in:
- `critic_ensemble_size` (default 2), `critic_subsample_size` (optional, for REDQ-style min-over-subsample), `backup_entropy: bool`.
- `critic_loss_fn` (L149-207): standard clipped-double-Q target with optional ensemble subsampling (`target_next_qs[subsample_idcs].min(axis=0)`), soft target via `target_update(soft_target_update_rate)`.
- `policy_loss_fn` (L209-237): `actor_objective = Q(s, a~π) - temperature * log_prob`; standard max-ent SAC.
- `temperature_loss_fn` (L239-250): Lagrange multiplier toward `target_entropy` (see `networks/lagrange.py`).
- `update()` (L259-325) is `jax.jit`'d, supports partial updates via `networks_to_update: FrozenSet[str]` — this is how CTA-ratio (critic-to-actor update ratio) is implemented cheaply: N-1 critic-only steps then 1 full step (see train_rlpd.py `learner()` L317-338).
- **There is no separate "RLPD agent class"** — RLPD-ness (mixing offline demo data with online replay 50/50) is implemented entirely in `train_rlpd.py`'s `learner()` by concatenating two `.get_iterator()`s (`replay_iterator` + `demo_iterator`, each `batch_size//2`) via `concat_batches()` (L288-334). This is a **very clean, reusable pattern**: RLPD = SAC + "second replay buffer for demos, sample both, concat".
- `SACAgentHybridSingleArm` (`sac_hybrid_single.py`, 667 lines) and `SACAgentHybridDualArm` add a **second, separate `grasp_critic`** network (`forward_grasp_critic`/`forward_target_grasp_critic`, L74-108) for discrete gripper actions when `setup_mode="single/dual-arm-learned-gripper"` — i.e. **hybrid continuous(EEF)+discrete(gripper) action space is handled by a second Q-head, not by folding gripper into the continuous action**. Learner then updates `frozenset({"critic","grasp_critic","actor","temperature"})`. This is directly relevant if UR7e+gripper wants a learned (not fixed/pregrasped) gripper policy.

## 3. Actor/learner split (`examples/train_rlpd.py`, 526 lines)

- Uses `agentlace` (`TrainerServer`/`TrainerClient`, `QueuedDataStore`) — a lightweight networked pub/sub for **decoupled actor (robot-side) / learner (GPU-side) processes**, communicating over TCP (`FLAGS.ip`), NOT in-process. Actor pushes transitions into two named data stores (`"actor_env"`, `"actor_env_intvn"`); learner registers matching-named `MemoryEfficientReplayBufferDataStore`s server-side (`server.register_data_store(...)`) and periodically `server.publish_network(agent.state.params)` (every `config.steps_per_update`, default 50 actor env steps) which the actor receives via `client.recv_network_callback(update_params)`.
- **Intervention → two-buffer routing is the crux mechanic** (`actor()` L169-202):
  ```python
  next_obs, reward, done, truncated, info = env.step(actions)
  if "intervene_action" in info:
      actions = info.pop("intervene_action")   # relabel logged action as the human's action
      intervention_steps += 1
      if not already_intervened: intervention_count += 1
      already_intervened = True
  else:
      already_intervened = False
  transition = dict(observations=obs, actions=actions, next_observations=next_obs,
                     rewards=reward, masks=1.0-done, dones=done)
  data_store.insert(transition)                 # ALWAYS goes to the online RL buffer
  if already_intervened:
      intvn_data_store.insert(transition)        # intervened steps ALSO go to the "demo" buffer
  ```
  So every transition (autonomous or human) goes into the main online replay buffer; only the intervened subset is duplicated into the intervention/demo buffer, which is sampled 50/50 with online data — this is the concrete RLPD "demo buffer" in the real-robot loop (in addition to the offline `--demo_path` pkls loaded once at learner startup into the same `demo_buffer` object). **Key point: HIL-SERL's "demo buffer" == offline demos + online human interventions, combined in one buffer, sampled 50/50 against the pure-online buffer.**
- `already_intervened` latch across steps + episode-boundary counters (`intervention_count`, `intervention_steps`) are logged to wandb via `info["episode"]["intervention_count"/"intervention_steps"]` sent through `client.request("send-stats", stats)`.
- Buffer checkpointing: every `config.buffer_period` steps, both `transitions` (all) and `demo_transitions` (intervened-only) lists are separately pickled to `checkpoint_path/buffer/transitions_{step}.pkl` and `checkpoint_path/demo_buffer/transitions_{step}.pkl`, then cleared — enabling resume (`start_step` computed by reading the last buffer filename's suffix) and post-hoc replay-buffer reconstruction.
- Learner startup order matters: waits (`while len(replay_buffer) < config.training_starts: sleep(1)`) before first `server.publish_network`, so actor doesn't get updated (still-random) weights before there's enough data — but actor **runs and collects data immediately** even before learner is ready (it just uses the initial random-init agent).
- `random_steps` (config, default 0) — for from-scratch, uninitialized runs, actor can sample uniformly-random actions for the first N steps rather than the (untrained) policy, but this is disabled by default (relies on `demo_path` offline demos to seed instead).

## 4. Intervention handling / control-handover (**MOST RELEVANT SECTION**)

`serl_robot_infra/franka_env/envs/wrappers.py`:
- `SpacemouseIntervention(gym.ActionWrapper)` (L207-263): every `step()`, reads `expert_a, buttons = self.expert.get_action()` from a background multiprocessing SpaceMouse reader (`spacemouse_expert.py`). If `np.linalg.norm(expert_a) > 0.001` **or** a gripper button is pressed → `intervened=True`, and the wrapper **replaces the policy's action with `expert_a`** (`return expert_a, True`), setting `info["intervene_action"] = new_action`. Left/right buttons map to binary open/close gripper (`np.random.uniform(0.9,1)` / `(-1,-0.9)` — randomized magnitude, presumably to avoid the policy learning to key on an exact constant).
- `action_indices` param lets you mask which of the 6/7 action dims the spacemouse is allowed to override (e.g. lock out rotation).
- **CRITICAL DESIGN FACT for our UR7e+GELLO problem**: SpaceMouse is inherently a **rate/delta-command device** (analog stick returning to zero at rest) — `expert_a` from `spacemouse_expert.py` (L28-49) is a raw 6-DOF displacement/velocity-like signal, NOT an absolute pose. There is **no absolute-pose leader arm and no "bumpless takeover" problem in the original codebase** — spacemouse action space and policy action space are the same delta/EEF-frame space by construction, so replacing one with the other never causes a jump. **This means the original HIL-SERL code contains NO solution to the exact problem we have with GELLO (a torque-free absolute-joint-pose leader arm).** Our bumpless/relative-takeover design (EEF-delta or joint-delta) has no direct precedent here to reuse; it must be designed from scratch, though `RelativeFrame`'s pattern of "transform to/from a reference frame every step" is architecturally the right shape to build on.
- `RelativeFrame(gym.Wrapper)` (`envs/relative_env.py`, L12-108): transforms **both observation and action** into the current end-effector frame each step via a 6x6 `transform_matrix` built fresh from `obs["state"]["tcp_pose"]` on every `step`/`reset` (`construct_transform_matrix`). Action convention: policy/human emits `(dx,dy,dz,drx,dry,drz,gripper)` in the **current EEF frame**, and `transform_action()` rotates `action[:6]` into base frame via `transform_matrix @ action[:6]` before sending to `FrankaEnv.step()`. `info["intervene_action"]` is also transformed back (`transform_action_inv`) so what gets logged/stored is in the same EEF-relative frame as everything else. `include_relative_pose` optionally re-expresses `tcp_pose` in the wrapper's frame at reset (not base frame) — this is the **closest existing artifact to our target "EEF relative motion, like a 3D pen" design**: it proves the pattern (wrap the base pose env, always express action as a frame-relative delta, recompute the transform from current live pose every step, so downstream input in that delta frame never needs to match an absolute target) already exists for SAC actions; it needs to be extended so the SAME transform is applied to GELLO's joint-delta or EEF-delta output during human takeover, not just to spacemouse velocities. `DualRelativeFrame` is the two-arm analogue for bimanual tasks (L110-238).
- `HumanClassifierWrapper` (L15-34): fallback for when there's no trained classifier — blocks and does `input("Success? (1/0)")` on every `done`. Simple but useful pattern for a UI "did this succeed" gate before a classifier exists.
- `GripperCloseEnv`, `GripperPenaltyWrapper`/`DualGripperPenaltyWrapper` (L180-397): fixed-gripper env variant (drops gripper dim from action space, always issues a constant closed command) and a reward-shaping wrapper that penalizes toggling the gripper (`-0.1` per unnecessary open/close, tracked via `last_gripper_pos`), reading the real applied action from `info["intervene_action"]` if present (so penalty uses what actually happened, not the pre-override policy action) — a good gotcha to replicate: **any reward/penalty wrapper that inspects "the action" must prefer `info["intervene_action"]` over the raw `action` arg whenever present.**

`examples/train_hgdagger.py` (424 lines, not read in full but scanned): implements **HG-DAgger** as an alternative/precursor training mode to full RLPD — worth a follow-up read if a lighter-weight (non-RL, pure behavior-cloning-from-interventions) bootstrap phase is wanted before turning on RLPD; not detailed further here per scope (SAC/RLPD was the assigned focus).

## 5. Real-robot env / safety (`franka_env.py`, 493 lines)

- `FrankaEnv(gym.Env)` talks to a **Flask HTTP robot server** (`config.SERVER_URL`, default `http://127.0.0.1:5000/`) via `requests.post` for every primitive: `getstate`, `pose`, `close_gripper`/`open_gripper`, `clearerr`, `jointreset`, `update_param`, `set_load` — i.e. **robot control is out-of-process over HTTP**, not a Python driver in this repo (actual Franka control server lives elsewhere / `robot_servers/`, not deeply inspected but structurally: this is the layer we'd replace with our own UR7e RTDE/ROS control server).
- Safety/limits:
  - `xyz_bounding_box` / `rpy_bounding_box` built from `ABS_POSE_LIMIT_LOW/HIGH` (task-specific, e.g. ram_insertion: `TARGET_POSE ± (0.03,0.02,0.01/0.05,0.01,0.1,0.4)`), enforced every step via `clip_safety_box()` (L185-207) — **applied to the desired absolute next-pose, always, regardless of whether the action came from policy or human intervention** (both go through the same `env.step()` → same clip). This is an important safety pattern: **the safety clamp lives below/after the intervention-vs-policy branch, so a human intervention cannot exceed the workspace box either.**
  - `action_scale = config.ACTION_SCALE` (3-tuple: translation scale, rotation scale, gripper scale, e.g. `(0.01, 0.06, 1)` for ram_insertion) — converts the [-1,1] normalized action into physical meters/radians per step (`nextpos[:3] += xyz_delta * action_scale[0]`, rotation via `Rotation.from_rotvec(action[3:6]*action_scale[1]) * current_rotation`, i.e. **rotation delta is right-multiplied as a rotvec composed onto current orientation, not added to euler angles** — avoids gimbal issues).
  - Impedance/compliance: `COMPLIANCE_PARAM` vs `PRECISION_PARAM` dicts (translational/rotational stiffness+damping+clip, sent via `update_param` HTTP call) — compliance mode active during normal stepping (soft, safe for contact/human proximity), switched to precision mode during `go_to_reset()`. **No direct UR7e equivalent needed if we're doing pure position/velocity control, but conceptually this maps to "softer" control gains during autonomous+human-adjacent operation** — worth considering an analogous "reduced max joint velocity/torque during human-proximity operation" mode for UR7e safety.
  - `self.terminate` flag set by an ESC keypress listener (`pynput.keyboard.Listener`) — a crude but real **emergency-stop-via-keyboard** pattern feeding into `done = ... or self.terminate` (L236). Our UI's "return control to human" / "abort" button should be at least this reliable, and probably needs a real hardware e-stop for UR7e in addition.
  - `_send_gripper_command` (L424-438): binary-only gripper implementation with a **debounce/rate-limit** (`gripper_sleep=0.6s` min interval between commands) and hysteresis threshold (`curr_gripper_pos > 0.85` to trigger close, `< 0.85` to trigger open) to avoid chattering.
  - No explicit joint-velocity or joint-torque safety limiting is visible in this file (Cartesian pose bounding box is the only workspace safety net); real force/torque safety presumably lives in the (unseen) Franka-side impedance controller / `robot_servers`.
  - `interpolate_move()` (L286-297): linear-interpolated Cartesian move at fixed `hz` for smooth reset moves — a directly reusable pattern for any UR7e "smoothly move to X over T seconds" utility (e.g. smoothing the initial handback-to-policy transition after a human intervention ends, symmetric to our bumpless-takeover problem but for the *release* direction).

## 6. Implications for real-world UR7e + GELLO HIL-SERL

**Reusable near-as-is:**
- RLPD 50/50 buffer-mixing pattern in `train_rlpd.py::learner()` (concat replay+demo batches) — directly portable to PyTorch/mujoco_hil_rl style stack; it's algorithm-agnostic.
- Two-tier online buffer routing: all transitions → online buffer, `intervene_action`-tagged transitions ALSO → intervention/demo buffer. Directly reusable design for a UR7e actor loop.
- `info["intervene_action"]` relabeling convention — replace the logged action with what was actually executed by the human, not the policy's proposed action, whenever intervened. Any downstream reward/penalty logic must consume `info["intervene_action"]` preferentially (bug class to avoid).
- `RelativeFrame`-style "recompute the body-frame transform from live pose every step" pattern is the right skeleton to extend for GELLO EEF-delta takeover; but it currently only wraps the SAC/spacemouse action, and needs to be generalized to also cover a GELLO-driven joint-delta control path.
- Actor/learner network split via `agentlace` (`TrainerServer`/`TrainerClient` + named `DataStore`s) — good reference pattern if we want the UR7e control loop (actor) physically separate from the GPU training process (learner); can replicate the concept even without JAX/agentlace verbatim (e.g. with ZMQ/gRPC in the PyTorch stack).
- Reward classifier architecture (frozen pretrained visual backbone + small trainable MLP head, image-only, no proprio) and its balanced-oversampling / random-crop-augmentation training loop in `train_reward_classifier.py` — good starting point, though banana-task classifier may want proprio/state fused in if pose alone helps disambiguate (their own ram_insertion task hand-adds a proprio z-height AND gate post-hoc, suggesting **image-only classifiers benefit from a proprio sanity-check gate** — plan for one).
- Cartesian safety-box clipping applied unconditionally to the commanded next pose (post-intervention-branch) — must replicate for UR7e: **whatever handover/relative-motion transform GELLO output goes through, run the final Cartesian/joint target through a hard safety clamp before sending to the robot, unconditionally of source.**
- Debounce/hysteresis pattern for binary gripper commands (`gripper_sleep`, 0.85 threshold) — reusable if UR7e end-effector gripper is binary.

**Must be redesigned (no precedent here):**
- **The actual bumpless/relative takeover mechanism.** Original code's "intervention" (SpaceMouse) never has an absolute-pose mismatch problem because the input device is a delta/rate device by construction — GELLO is fundamentally different (torque-free absolute joint-angle mimicry), so the "jerk on handover" problem the user identified genuinely does not exist in this codebase and there is nothing to port; it must be engineered net-new (as the user's own gello_software WIP is doing: EEF-relative-delta or joint-delta-only reframing of GELLO's raw output at the moment of takeover).
- Real robot driver layer: this code assumes a Franka Flask HTTP impedance-controller server; for UR7e we need an equivalent low-level driver (e.g. RTDE / ur_rtde or ROS2 driver) exposing a comparable `getstate`/`pose command`/`clearerr` HTTP or RPC surface, plus whatever impedance/compliance equivalent UR provides (UR doesn't have native Cartesian impedance like Franka libfranka; likely need software/joint-space compliance or admittance control, or just accept stiffer position control and rely purely on the Cartesian safety box + slow speed).
- Handback-to-policy transition (autonomous resuming after human releases control) also needs a bumpless mechanism — `interpolate_move` handles this only for scripted resets, not for organic control return after intervention; no code here handles "smoothly resume policy from wherever the human left the arm."
- The `agent-side "already_intervened" latch + intervention_count/steps counters` logic is per-actor-loop-iteration and assumes a synchronous single-threaded env.step() — a real GELLO handover involves an explicit UI-driven mode switch (not a continuous joystick-deadzone signal), so intervention start/end detection needs its own explicit state machine (UI button/pedal-driven "take control"/"give back control" events) rather than porting the `norm(expert_a) > 0.001` heuristic.
- No UI exists anywhere in this codebase (control is spacemouse + terminal `input()` prompts only) — the handover/status UI the user wants is 100% net-new.

**Risky/unknown:**
- Whether UR7e's native controller (not libfranka) can provide comparably tight low-latency joint/Cartesian streaming control at the ~10-20Hz this codebase runs at (`hz=10` default) while also accepting an interrupt/override from GELLO-driven human commands without control-mode-switch latency/jerk of its own (separate from the GELLO-pose-mismatch problem) — this is a lower-level control-arbitration risk not addressed anywhere in hil-serl.
- The `MemoryEfficientReplayBuffer`'s frame-stacking bookkeeping (`_is_correct_index`, `sliding_window_view`) is JAX/numpy-specific and non-trivial; if reusing this exact replay buffer implementation (vs. a simpler PyTorch buffer already in mujoco_hil_rl) carries real correctness risk if ported carelessly — recommend NOT porting this file verbatim, re-derive from mujoco_hil_rl's existing (already-working) buffer instead.
- Two divergent `BinaryClassifier` implementations exist in the codebase (`networks/reward_classifier.py` vs `networks/classifier.py`) with different call signatures — pick one lineage as reference, don't conflate.

## Key file:line reference index
- `serl_launcher/serl_launcher/networks/reward_classifier.py:17-156`
- `serl_launcher/serl_launcher/networks/classifier.py:1-27`
- `examples/train_reward_classifier.py:1-162`
- `serl_launcher/serl_launcher/agents/continuous/sac.py:21-555` (esp. 149-325)
- `serl_launcher/serl_launcher/agents/continuous/sac_hybrid_single.py:21-108`
- `examples/train_rlpd.py:67-241` (actor), `245-356` (learner), `361-526` (main)
- `serl_robot_infra/franka_env/envs/wrappers.py:15-397` (esp. `SpacemouseIntervention` 207-263, `GripperPenaltyWrapper` 339-366)
- `serl_robot_infra/franka_env/envs/relative_env.py:1-238`
- `serl_robot_infra/franka_env/envs/franka_env.py:81-493` (esp. `clip_safety_box` 185-207, `step` 209-237, gripper debounce 424-438)
- `serl_robot_infra/franka_env/spacemouse/spacemouse_expert.py:1-58`
- `examples/experiments/ram_insertion/config.py:1-129` (concrete task config: ACTION_SCALE, COMPLIANCE_PARAM, wrapper stack order)
- `examples/experiments/config.py:1-48` (`DefaultTrainingConfig`)
