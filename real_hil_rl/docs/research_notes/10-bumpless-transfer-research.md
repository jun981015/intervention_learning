# Research Note 10 — Bumpless/Relative Teleoperation Takeover for HIL-SERL-style Systems

Scope: general best practices for bumpless transfer / clutching / incremental teleop control,
how lerobot's HIL-SERL port and the newer `lerobot-rollout --strategy.type=dagger` handle
human-takeover pose mismatch, trajectory blending at handover, and how relative/delta
interventions should be reconciled with the RL action space for the replay buffer.
Concrete recommendations for the UR7e + GELLO EEF-delta / joint-delta design at the end.

---

## 1. General teleoperation theory: clutching, indexing, control-mode taxonomy

Classic teleoperation/haptics literature (surgical robotics — da Vinci-style "clutch and
recenter", space-mouse/6-DOF input devices, mobile-manipulation VR retargeting) distinguishes
three control modes for mapping an input device to a robot end-effector or joints
(source: Fiveable haptics course notes; USPTO patents on manipulator clutching, e.g.
`image-ppubs.uspto.gov/.../downloadPdf/9415510` "positioning a manipulator arm by clutching
within a null-perpendicular space"):

1. **Absolute position control** — device pose maps 1:1 (with a fixed offset/scale) to robot
   pose. Any mismatch between device pose and current robot pose at engagement time causes an
   instantaneous jump — this is exactly the failure mode the user identified for naive
   "follow GELLO joints."
2. **Incremental / relative position control** — device output is interpreted as **position
   change from a base position** ("clutch-in" pose), not an absolute target. The robot's
   current pose is used as the base/reference the moment the clutch engages, and only the
   *delta* of device motion after that moment is applied. This is the standard "computer
   mouse lift-and-reposition" pattern, and it is literally the same shape as the user's
   "joint-delta-only" proposal for GELLO.
3. **Velocity / rate control** — device displacement (from a rest/center pose) is interpreted
   as a velocity command, integrated by the robot controller. Also inherently bumpless because
   the mapping starts from whatever velocity/pose the robot already has; commonly used for
   large workspaces or big scale mismatches between device and robot.

**Relative motion retargeting via clutching** (arXiv:2505.13054, "Disentangling Coordinate
Frames for Task Specific Motion Retargeting in Teleoperation using Shared Control and VR
Controllers"): "by activating and releasing the clutch, the reference frames can be set to new
poses, and only the relative displacements are taken into account for the desired pose of the
end effector. The reference frames on the input tree are changed whenever the clutch is
activated, and the reference frames on the manipulator tree are reset when the clutch is
deactivated." This is the formal description of exactly the mechanism the user wants: on
takeover, snapshot (robot_pose_ref = current UR7e pose, device_pose_ref = current GELLO pose);
for every subsequent tick, command = robot_pose_ref ∘ (device_pose_ref⁻¹ ∘ device_pose_now).
No jump is possible because the delta at t=0 is exactly zero by construction.

**Bilateral/transparent teleoperation** literature (arXiv:2606.15434 dexterous bilateral
teleop) frames the ideal as: leader and follower converge to identical position/velocity/force
under nominal operation — i.e., in an *actuated* leader-follower pair, the leader can be
servoed to track the follower continuously, so there is never a divergence to "catch up" from.
GELLO is explicitly **not** this kind of device (passive, torque-free), so that convergence
must instead be enforced entirely in software at the command-composition layer, not via leader
motor torque. This is a first-order design constraint distinguishing our system from
SO101-leader-style setups.

---

## 2. How lerobot's HIL-SERL / DAgger rollout actually handles takeover

### 2a. Original HIL-SERL port (`lerobot.rl.gym_manipulator`, docs: hilserl.mdx /
huggingface.co/docs/lerobot/en/hilserl)

- Config: `GymManipulatorConfig` → `HILSerlRobotEnvConfig` → `HILSerlProcessorConfig` with
  nested `InverseKinematicsConfig`:
  ```python
  class InverseKinematicsConfig:
      urdf_path: str | None
      target_frame_name: str | None
      end_effector_bounds: dict[str, list[float]] | None   # workspace safety box
      end_effector_step_sizes: dict[str, float] | None      # e.g. x:0.02, y:0.02, z:0.02 (meters/step)
  ```
  **Both the RL policy and the human teleop operate in the same bounded end-effector delta
  action space** (`end_effector_step_sizes` clips the max per-tick EE displacement). This is
  the key architectural trick for problem (d) in the assignment — see §4.
- Action processor pipeline (named, composable steps) that turns raw teleop/policy output into
  a robot command:
  `AddTeleopActionAsComplimentaryDataStep` → `AddTeleopEventsAsInfoStep` →
  `InterventionActionProcessorStep` → (`MapDeltaActionToRobotActionStep` →
  `EEReferenceAndDelta` → `EEBoundsAndSafety` → `InverseKinematicsEEToJoints` →
  `GripperVelocityToJoint`).
- `InterventionActionProcessorStep` watches `info[TeleopEvents.IS_INTERVENTION]` (also
  `TERMINATE_EPISODE`, `SUCCESS`, `RERECORD_EPISODE`). When `is_intervention` is true and a
  `teleop_action` is present, it **overwrites the policy's action outright** with the human's
  teleop action (dict form with `delta_x`, `delta_y`, `delta_z`, optional `gripper`, or a raw
  array/tensor) and writes it to `TransitionKey.ACTION`; otherwise the policy action passes
  through unchanged. Both paths still populate the same "complementary data" (so the dataset
  always logs a homogeneous action record regardless of source).
- `EEReferenceAndDelta` is the step that owns the running EE reference pose that deltas are
  applied to.
- Teleop options: gamepad (`control_mode: "gamepad"`), keyboard, or the **SO101 leader arm**
  (`control_mode: "leader"`). Docs explicitly note: *"The SO101 leader arm has reduced gears
  that allows it to move and track the follower arm during exploration. Therefore, taking over
  is much smoother than the gearless SO100."* — i.e. lerobot's own docs flag that a
  **backdrivable/geared leader that mechanically/electrically tracks the follower during
  autonomous policy execution** is what makes their handover smooth. GELLO's motors are fully
  torque-free (no active tracking capability at all), so this upstream mitigation is
  **unavailable to us by construction** — reinforcing that the user's software-side relative/
  delta approach is the correct (and only) fix, not a workaround.
- Takeover UX: press `space` (keyboard) or right-shoulder trigger (gamepad) to take over;
  press again to release control back to policy — **mid-episode, no reset required**; policy
  resumes autonomous execution "from the current state."

### 2b. Newer `lerobot-rollout --strategy.type=dagger` (post-hilserl-doc rollout/DAgger path,
`src/lerobot/rollout/strategies/dagger.py`)

This is the more mature, explicitly-named "smooth handover" implementation (PR #3506,
"Smooth Handover for DAgger Strategy"), and it is the most directly relevant prior art for our
GELLO problem because it explicitly branches on **whether the teleoperator has motor torque**:

- State machine: `DAggerPhase` enum = `AUTONOMOUS` / `PAUSED` / `CORRECTING`, transitions
  gated by a `_DAGGER_TRANSITIONS` table, executed in `_apply_transition()`.
- Capability probe: `_teleop_supports_feedback(teleop)` — checks (via `hasattr`) for
  `enable_torque()`/`disable_torque()`/`send_feedback()` on the teleoperator class.
- **Case A — actuated teleop** (`so_leader`, `bi_openarm_mini`; has `send_feedback`,
  `enable_torque`/`disable_torque`): on `AUTONOMOUS → PAUSED`, calls
  `_teleop_smooth_move_to(teleop, prev_action)` — drives the **leader** to the follower's last
  commanded pose over a bounded time window (≈2s cited) using torque-controlled interpolation,
  *then* on `PAUSED → CORRECTING` disables leader torque so the human can grab a
  already-matched arm. On `CORRECTING → PAUSED`, `teleop.enable_torque()` re-engages the motor.
  Implemented in `src/lerobot/teleoperators/so_leader/so_leader.py` (`send_feedback()`,
  `feedback_features`) and `.../openarm_mini/openarm_mini.py`.
- **Case B — non-actuated / passive teleop** (no `send_feedback`, e.g. exactly GELLO's class of
  device): on `PAUSED → CORRECTING`, the code instead calls
  `follower_smooth_move_to(robot, prev_action, target)` where `target` is computed by running
  the **current teleop reading through the robot_action_processor**. I.e. **the ROBOT
  (follower) is driven to match the passive leader's current arbitrary pose**, smoothly
  interpolated rather than snapped, before recording begins.
  **This is materially the same failure mode the user is trying to avoid, just softened by
  interpolation rather than eliminated**: the UR7e would still execute an autonomous,
  open-loop motion toward wherever the human happened to leave GELLO, which can be large,
  unpredictable, and requires the human to pre-position GELLO close to the robot's pose before
  triggering handover (defeats the purpose of "instant intervention"). **This confirms the
  user's EEF-delta/joint-delta relative approach is a strictly better design than lerobot's own
  upstream fallback for passive leaders** — it needs no pre-motion of the follower at all.
- Action recording by phase: `CORRECTING` records
  `teleop_action → teleop_action_processor → robot_action_processor` with
  `frame["intervention"] = np.array([True], dtype=bool)`; `AUTONOMOUS` records the policy's
  action with `intervention = False`. Same dataset schema field either way (bool flag +
  homogeneous action key), matching the RLPD `intervene_flags` pattern (§3).
- Known bug class directly relevant to us — **GitHub issue #3747, "DAGGER resume: RTC engine
  uses stale observation after correction, causing snap-back"**: after a human correction ends
  and control returns to the policy (RTC/real-time-chunking inference), the policy's action
  generator read from a stale `_obs_holder` cached *before* the pause, so the first resumed
  autonomous action targeted the pre-correction pose — causing the arm to visibly snap back
  toward where it was before the human intervened, then correct. Root cause: `engine.resume()`
  was called without first pushing a fresh observation. Fix pattern:
  ```python
  fresh_obs = robot.get_observation()
  obs_processed = ctx.processors.robot_observation_processor(fresh_obs)
  engine.notify_observation(obs_processed)
  engine.resume()
  ```
  **Direct implication for us**: bumpless takeover is necessary but not sufficient — the
  **hand-back** (policy resuming after intervention) is an equally dangerous discontinuity
  point and needs the same rigor: always feed the controller/policy a *fresh* post-intervention
  observation before it emits its first action, never a cached pre-intervention one. This
  applies whether the "engine" is a chunked-inference policy (RTC/action-chunk queue) or an
  RLPD/SAC actor — any queued/interpolated action buffer must be flushed and reseeded from the
  live current state at every control-source switch, in both directions.

### 2c. Action representation reconciliation — `relative_action_processor.py`

`src/lerobot/processor/relative_action_processor.py` defines paired
`RelativeActionsProcessorStep` / `AbsoluteActionsProcessorStep`:
- `to_relative_actions()`: `relative = action − state` (only on a boolean-masked subset of
  dims); `to_absolute_actions()`: `absolute = relative + state`.
- Critically, `state` here is **the live current observation's state, re-read/cached every
  processing step** (`_last_state` updated whenever a transition is processed), **not** a
  reference frame frozen once at some "clutch-in" moment. Because the subtraction is against
  the live current state each tick, the round-trip `to_relative → to_absolute` is automatically
  bumpless with respect to the actual robot pose, *as long as the delta itself is bounded and
  applied every control tick without gaps*.
- Explicitly **no dedicated bumpless-transfer/mismatch-handling logic exists in this module** —
  the WebFetch analysis found "no automatic reference frame switching, no validation that
  cached state matches actual robot configuration, no error handling for stale references." The
  only safety net is a hard runtime error if `AbsoluteActionsProcessorStep` runs before any
  state has been cached. This is a real gap upstream and something we must build ourselves
  (with explicit staleness checks / an intervention-boundary reseed, informed by the #3747 bug
  above).

---

## 3. Original HIL-SERL / RLPD codebase — intervention flag & replay buffer

- RLPD (arXiv:2302.02948) itself maintains **two buffers** (online + offline/demo) and mixes
  batches (typically 50/50) at update time — orthogonal to the takeover-smoothness problem but
  relevant to how intervention transitions should be *routed*: treat human-intervention
  segments as at least as valuable as offline demos, i.e. worth biasing sampling toward (some
  HIL-SERL-derived systems put intervention transitions in the "demo-like" buffer rather than
  the pure online buffer, since they are curated/corrective rather than exploratory).
  Cross-reference with the RaC paper's (arXiv:2509.07953) explicit **recovery vs. correction**
  split: recovery = teleop back to a good/in-distribution state (informative but not the
  "right" action from a bad state); correction = clean demonstration of the right behavior from
  a good state. Recommend tagging our intervention transitions with this same 2-way split, not
  just a single `intervention: bool`.
- The original rail-berkeley/HIL-SERL-lineage `Trajectory` abstraction exposes
  `extract_intervene_traj()`, which filters a rollout down to only the human-intervened
  transitions, each carrying an `intervene_flags` field, to build a demonstration-like
  trajectory fed back into the RLPD replay/demo buffer — i.e. **intervention transitions are
  explicitly re-labeled and routed as demo-quality data**, distinct from the raw autonomous
  online transitions, confirming the buffer-routing recommendation above.

---

## 4. The core subtlety: reconciling policy "absolute-ish" actions with human deltas for the RL action space

The assignment specifically flags this as subtle. Findings + recommendation:

**How lerobot avoids the reconciliation problem rather than solving it generically**: it does
not attempt to reconcile two different action representations post-hoc. Instead it **forces
the RL policy's action space itself to already be small bounded EE (or joint) deltas** via
`end_effector_step_sizes` (a hyperparameter, e.g. 0.02 m/step) — the SAC/gaussian-actor policy
head outputs Δx,Δy,Δz(,Δgripper) per control tick, clipped to the same box the human's
teleop-derived delta is clipped to. Because **both sources populate literally the same
distribution/units** (bounded per-tick EE deltas about the live current pose), the replay
buffer's action field never needs conversion logic — `InterventionActionProcessorStep` simply
overwrites `TransitionKey.ACTION` with whichever source (policy vs. human) was active that
tick, and both are equally valid samples of the same MDP action space. HIL-SERL's own docs are
explicit that this is *why* they train in EE-delta space rather than joint-absolute-space: "some
tasks are nearly impossible to learn in joint space but become learnable when the action space
is transformed to end-effector coordinates" (also reduces redundant exploration + guarantees
safety via the box bound).

**Consequence for design**: the "reconciliation" problem mostly *disappears* if you make the
design decision early that **the RL policy's action space is defined as the same bounded delta
space the human intervention naturally produces** (EE-delta or joint-delta), rather than trying
to post-process an absolute-pose policy output against relative human input. If instead the
base policy (BC-pretrained on the banana dataset) was trained to output *absolute* EEF/joint
targets, you have two sub-options:
  (i) **Retrain/fine-tune the base policy's action head to output deltas** (Δ from current
      proprioceptive state) before wiring it into the HIL-SERL/RLPD loop — this is the
      "do it right" option and matches lerobot's own precedent.
  (ii) If retraining the base policy is not feasible in time, **convert the policy's absolute
      target into an equivalent delta at each tick** via `absolute_target − current_proprio`
      *at the moment of dispatch* (mirroring `to_relative_actions()`), and store that resulting
      delta (not the raw absolute target) in the replay buffer as the executed action — so
      SAC/RLPD only ever trains on/against the unified delta action space regardless of which
      controller (policy or human) produced it. This is compatible with lerobot's masked
      relative/absolute processor pattern but must include the staleness safeguards missing
      upstream (§2b/#3747): recompute `current_proprio` fresh every tick, and explicitly flush
      any queued/interpolated action chunks across every human↔policy control-source switch in
      both directions.

**Gripper caveat**: lerobot keeps gripper control as a separate near-absolute/velocity channel
(`GripperVelocityToJoint`, `max_gripper_pos`) even in EE-delta setups — gripper open/close is
usually low-risk to jump instantaneously (no "pose mismatch" concept applies the same way), so
it's reasonable to *not* apply the same delta-only treatment to gripper commands, only to
Cartesian/joint pose.

---

## 5. Trajectory blending / interpolation for discontinuity avoidance

- Concrete precedent found: `_teleop_smooth_move_to()` and `follower_smooth_move_to()` in
  lerobot's dagger.py implement **bounded-time position interpolation** (~2s window cited) as
  the mechanism to avoid "physical jerking" — i.e. even where an actual pose mismatch must be
  resolved (their Case A/B above), they do it via a rate-limited interpolated move, never an
  instantaneous position command.
- `lerobot-rollout --strategy.type=dagger` also exposes an `--interpolation_multiplier` CLI
  flag (values 2–3 seen in examples, higher for RTC/large-model inference latency) — this
  governs how finely the control loop interpolates between consecutive target waypoints
  generically (not takeover-specific, but same mechanism family: never command a raw jump,
  always interpolate at the actuation layer).
- General robotics practice for "bumpless" setpoint changes (classical controls term of art,
  borrowed from industrial process-control "bumpless transfer" between manual/auto controller
  modes): ramp/blend the *reference* signal from its pre-switch value to its post-switch value
  over a short window (linear or minimum-jerk/S-curve), rather than switching the reference
  discontinuously and relying on the low-level controller's tracking error to "catch up" (which
  is what produces a visible jerk/overshoot on a position-controlled arm like the UR7e).
- **For a delta/relative control law, this blending is not needed for the takeover instant
  itself** (delta starts at exactly zero by construction, per §1) — but it *is* still valuable
  (a) at the hand-BACK instant if the policy's action-chunk buffer was paused mid-chunk (flush +
  optionally short blend into the first fresh policy action, per the #3747 lesson), and
  (b) as a safety governor layer regardless of control law — rate-limit the commanded joint/EEF
  *velocity* every tick (a simple max-Δ-per-tick clamp, which UR7e's `speedj`/`servoj` or
  RTDE-based streaming control already supports) as a hard backstop against any residual
  glitch (sensor noise, dropped intervention-event packet, GELLO joint read spike, IK
  singularity jump on the EEF-delta path, etc.).

---

## 6. Concrete recommendations for the UR7e + GELLO system

**EEF-delta mode** (primary recommendation, matches HIL-SERL's own action-space choice and is
best aligned with RLPD sample-efficiency claims in the paper):
1. Maintain a live UR7e EEF pose reference `ref_pose` updated every control tick from
   `current_proprio` (actual robot state, via UR RTDE feedback) whenever the policy is
   in control — do not let `ref_pose` drift from ground truth (avoid the #3747 stale-state
   class of bug).
2. On takeover trigger (button/pedal/keyboard), snapshot `gello_pose_ref = GELLO EEF pose (via
   FK)` and `robot_pose_ref = ref_pose` (current UR7e EEF pose) at that instant. Do **not**
   move the UR7e to try to "meet" GELLO.
3. Every subsequent tick while human-controlled: `target = robot_pose_ref ∘
   (gello_pose_ref⁻¹ ∘ gello_pose_now)` — i.e. compose only the incremental GELLO motion since
   takeover onto the UR7e's takeover-instant pose. Clip per-tick delta to a bounded box (mirror
   `end_effector_step_sizes`) as an extra safety/consistency measure and to bound IK jump risk.
4. Store the **executed EEF delta** (`target − robot_pose_ref` at that tick, or equivalently
   the incremental GELLO delta actually applied) as the action in the replay buffer/dataset —
   this is the same unit/space as whatever delta action space the base policy is trained/
   fine-tuned to emit, satisfying §4's reconciliation requirement.
5. On hand-back to policy: flush any policy action-chunk queue, re-read fresh UR7e proprio,
   reset `ref_pose` from it, resume — never resume from a pre-intervention cached pose (the
   #3747 lesson, in reverse direction).
6. Gripper: treat separately, direct/near-absolute mapping from GELLO gripper reading is fine
   (low risk).

**Joint-delta mode** (fallback/simpler, avoids IK singularities and Cartesian-space jump risk
near singular configurations, at the cost of being harder to learn from per HIL-SERL's own
finding that EE-space is more learnable):
- Identical structure to above but entirely in joint space:
  `robot_joint_target = robot_joint_ref + (gello_joint_now − gello_joint_ref)`, with
  `robot_joint_ref`/`gello_joint_ref` snapshotted at takeover instant. Same staleness/flush
  discipline at hand-back. Per-joint delta clamp as safety backstop.
- Because HIL-SERL/lerobot's own docs state joint-space RL is "nearly impossible" for some
  manipulation tasks vs. EE-space, prefer EEF-delta as the primary mode and keep joint-delta as
  an operator-selectable safety fallback (e.g., auto-engage near IK singularities or workspace
  bounds where EEF-delta IK solve is unreliable).

**What's directly reusable from lerobot**: the `end_effector_step_sizes` clip-box concept, the
`EEBoundsAndSafety` workspace-bound pattern, the `intervention: bool` dataset field convention,
and the phase-based state machine idea (`AUTONOMOUS`/`PAUSED`/`CORRECTING` or equivalent) for
the handover UI.

**What must be redesigned (not reusable as-is)**: lerobot has no passive/torque-free-leader
bumpless solution better than "smoothly move the follower to match the leader" (§2b Case B),
which is inferior to our relative-delta plan; its `relative_action_processor.py` has no
staleness/reset safeguards at control-source switches (must add our own, informed by #3747);
its teleop-capability branch (`_teleop_supports_feedback`) assumes actuated-vs-passive is a
binary hardware fact — for GELLO (always passive) we can hard-code the passive-teleop code path
and skip the actuated branch entirely, simplifying our implementation relative to upstream.

**Risks / unknowns flagged for the team**:
- GELLO's Dynamixel joint encoders — read latency/noise at takeover instant could inject a
  small but nonzero initial delta even with correct snapshotting; may need light filtering on
  `gello_pose_ref`/`gello_joint_ref` capture (e.g. average last N samples) to avoid a
  noise-driven micro-jerk at t=0.
  the recovery/correction split (RaC) is worth adopting for buffer routing but adds UI/labeling
  complexity (need a 3rd operator signal beyond "intervening: yes/no").
- IK singularities during EEF-delta composition near UR7e workspace limits are unhandled by any
  of the upstream code reviewed; `EEBoundsAndSafety`-equivalent must be built and tested
  specifically for the banana-pot task workspace before relying on EEF-delta mode live.
