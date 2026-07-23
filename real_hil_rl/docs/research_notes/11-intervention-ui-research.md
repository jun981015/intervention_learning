# Research 11: Intervention UI for real-world UR7e+GELLO HIL-SERL

Scope: how takeover start/stop is signaled and intervention state surfaced in
(a) lerobot HIL-SERL, (b) original hil-serl (Franka/SpaceMouse), (c) our
`mujoco_hil_rl` stack, (d) what already exists in `gello_software` (a
goldmine — it already implements almost everything the UI needs); then a
concrete recommendation for the real UR7e+GELLO system.

---

## 1. lerobot HIL-SERL (`/home/theo_lab/lerobot`)

### 1.1 Sim path (`gym_hil`) — gamepad/keyboard, no GUI at all
- `.venv/.../gym_hil/wrappers/intervention_utils.py`: `InputController` base
  class (`should_intervene()`, `get_episode_end_status()`,
  `gripper_command()`) with 3 backends:
  - `KeyboardController` — arrow keys = XY, Shift/Shift_R = Z, Ctrl_L/R =
    gripper, **Space toggles intervention** (`key_states["intervention"] = not
    ...`), Enter = success, Esc = failure, `r` = rerecord (buggy — bound to
    `keyboard.Key.r`, which pynput never delivers for a letter key; letters
    arrive as `KeyCode`).
  - `GamepadController` (pygame) — **RB button HELD = intervention**
    (`self.intervention_flag = self.joystick.get_button(rb_button)`, L221
    region), Y/A/X = success/failure/rerecord, LT/RT = gripper.
  - `GamepadControllerHID` (macOS hidapi fallback) — same semantics, raw byte
    parsing.
- `gym_hil/wrappers/hil_wrappers.py` `InputsControlWrapper.step()` (L216-268):
  polls controller every env step, if `intervention_is_active` the gamepad
  action **fully replaces** the policy action (hard takeover, no blending),
  writes `info["is_intervention"]`, `info["teleop_action"]` = the EXECUTED
  action (human or policy — load-bearing for buffer recording), and
  `info["rerecord_episode"]`.
- Zero visual status UI beyond the MuJoCo viewer window itself
  (`gym_hil/wrappers/viewer_wrapper.py` `PassiveViewerWrapper` — just
  `mujoco.viewer.launch_passive`, no HUD/overlay text for intervention state).
  All status is stdout `print`/`logging.info`.

### 1.2 lerobot's own teleoperator layer (`src/lerobot/teleoperators/`)
- `gamepad/teleop_gamepad.py` `GamepadTeleop.get_teleop_events()` (L115-155)
  returns `dict[TeleopEvents, bool]` — this is the canonical event contract:
  `TeleopEvents` enum (`src/lerobot/teleoperators/utils.py` L26-33):
  `SUCCESS`, `FAILURE`, `RERECORD_EPISODE`, `IS_INTERVENTION`,
  `TERMINATE_EPISODE`.
- `keyboard/teleop_keyboard.py` `KeyboardEndEffectorTeleop` — same event
  contract, `delta_x/y/z/gripper` action dict.
- `so_leader/so_leader.py` `SOLeader` (their GELLO-analog: SO-100/101 leader
  arm) — **only implements `get_action()` (raw joint dict), NOT
  `get_teleop_events()`**. `hil_processor.py`'s `_check_teleop_with_events`
  (L77-91) explicitly whitelists "Compatible teleoperators: GamepadTeleop,
  KeyboardEndEffectorTeleop" — i.e. **the leader-arm teleoperator alone cannot
  drive intervention/success/failure events**; docs (`hilserl.mdx` L498-499)
  describe using keyboard (`s`=success, `esc`=failure, `space`=toggle
  takeover) **in addition to** the SO101 leader for motion. This means
  lerobot's own "real leader arm" HIL setup still needs a second input
  channel for episode/event control — direct precedent for us needing GELLO
  (motion) + something else (events/status) too, OR building event handling
  into the ROS2 bridge itself (which is what gello_software already does,
  see §4).
- `hilserl.mdx` L474-476: **"The SO101 leader arm has reduced gears that
  allows it to move and track the follower arm during exploration, therefore
  taking over is much smoother than the gearless SO100."** This is the
  closest lerobot analog to our bumpless-takeover problem, and it confirms
  the user's diagnosis is correct: a torque-free/gearless leader (SO100, and
  by extension GELLO) does NOT track the follower during autonomous
  execution, so a naive "jump to leader pose" takeover will jerk. lerobot
  does **not** ship a software fix for the gearless case — SO101's
  mitigation is a *hardware* one (weak gearing lets the follower's motion
  back-drive the leader). GELLO is fully passive/torque-free like SO100, so
  we cannot borrow SO101's hardware trick; we need the software-side
  anchor/delta fix the user is already building (§4 shows it exists and
  works).

### 1.3 Real-robot path (`src/lerobot/rl/gym_manipulator.py`) — console only
- `RobotEnv` (L123-301): real-robot gym env. `render()` (L282-292) is the
  **only** visual element: `cv2.imshow` per camera key if
  `display_cameras=True` — plain camera feed windows, no overlay/HUD text for
  intervention state, controller identity, reward, or buffer size.
- `control_loop()` (L622-784): pure console. Prints `"Starting control loop at
  {fps} FPS"`, `"Use gamepad/teleop device for intervention"`,
  `"Press Ctrl+C to exit"`; per-episode `logging.info(f"Episode ended after
  {episode_step} steps ... reward {reward}")`; on rerecord
  `logging.info(f"Re-recording episode {episode_idx}")`. **No rerun
  visualization, no dashboard, no GUI** in the RL control loop (rerun is
  imported by `lerobot_record.py`/`visualization_utils.py` for imitation
  *dataset recording*, not for the RL actor/control loop — confirmed via
  `grep -rln "import rerun"` across `src/lerobot`).
- `InterventionActionProcessorStep` (`src/lerobot/processor/hil_processor.py`
  L450-548): the processor-pipeline analogue of gym_hil's wrapper — reads
  `TeleopEvents.IS_INTERVENTION`/`TERMINATE_EPISODE`/`SUCCESS`/
  `RERECORD_EPISODE` from `info`, overrides `TransitionKey.ACTION` with
  `teleop_action` while intervening, sets `reward = float(success)`,
  `done = terminate_episode or (terminate_on_success and success)`.
- `RewardClassifierProcessorStep` (L552-652): runs a pretrained image
  classifier (`lerobot.rewards.classifier.modeling_classifier.Classifier`)
  per-step, `success_threshold=0.5`, sets `reward=success_reward` (default
  1.0) and terminates if `math.isclose(success, 1, abs_tol=1e-2)`. Its output
  is only logged into `info["reward_classifier_frequency"]` — never rendered
  anywhere visually. This is a concrete gap our UI should fill (surface
  classifier probability + frequency live).

**Bottom line for lerobot**: takeover trigger = held gamepad button (RB) or
keyboard space-toggle; status surface = terminal logs + optional raw camera
`cv2.imshow` windows. No dashboard exists for real-robot HIL-SERL anywhere in
lerobot. Anything richer must be built from scratch or reused from elsewhere.

---

## 2. Original hil-serl (`/home/theo_lab/hil-serl`, Franka/SpaceMouse)

- `serl_robot_infra/franka_env/spacemouse/spacemouse_expert.py` +
  `franka_env/envs/wrappers.py` `SpacemouseIntervention(gym.ActionWrapper)`
  (L207-263): polls a 3Dconnexion SpaceMouse every `action()` call;
  **intervention is magnitude-triggered, not button-toggled** —
  `if np.linalg.norm(expert_a) > 0.001: intervened = True` (any nonzero
  translational/rotational input from the puck counts as taking over), plus
  left/right SpaceMouse buttons for gripper close/open (which also set
  `intervened=True`). Writes `info["intervene_action"]`, `info["left"]`,
  `info["right"]`. No `info["is_intervention"]` boolean — downstream code
  infers intervention from the presence of `intervene_action`.
- `DualSpacemouseIntervention` (L265+): same pattern for bimanual Franka.
- **No UI at all** in this repo beyond terminal prints — confirmed no
  PyQt/tkinter/streamlit/dash/rerun references anywhere under
  `serl_robot_infra` or `serl_launcher`. Status is entirely operator-inferred
  from watching the physical robot + terminal.
- Relevance to us: SpaceMouse's "magnitude threshold" trigger is a genuinely
  different UX than a button — it means intervention starts the instant the
  device is touched, with no separate "arm/disarm" gesture. For a torque-free
  6+DOF leader arm like GELLO this doesn't map cleanly (GELLO has no rest/home
  detent to measure "movement from," and small drift while held loosely would
  falsely trigger); a discrete button/switch trigger (as lerobot uses) is the
  right fit for GELLO, not a magnitude threshold.

---

## 3. Our `mujoco_hil_rl` stack (`intervention_learning/mujoco_hil_rl/src/hilrl`)

- `teleop/keyboard.py` `KeyboardInputDevice` and `teleop/gamepad.py`
  `GamepadInputDevice`: thin wrappers around gym_hil's controllers (import +
  pin design, explicitly documented rationale in both files' docstrings) that
  implement our own `InputDevice` protocol (`core/interfaces.py`) —
  `connect()/get_action()/get_events()/reset()/disconnect()`. Same
  Space-toggle (keyboard) / RB-hold (gamepad) intervention triggers as
  upstream gym_hil, but with **our own event semantics layered on** (notably:
  fixed the dead `Key.r` rerecord bug from gym_hil by running an independent
  pynput `KeyCode.from_char('r')` listener — `keyboard.py` L129-153).
- `intervention/gate.py` `InterventionWrapper(gym.Wrapper)` (L57-150): sits
  above `EEActionWrapper` in the 4D `[dx,dy,dz,gripper]` agent action space.
  `step()` polls `device.get_events()` once per step, then
  `device.get_action()`, resolves the executed action via the overridable
  `_resolve_action(policy_action, device_action, intervening)` hook (default:
  hard takeover, `device_action if intervening else policy_action` — an
  explicit "research extension point" for blending/shared-autonomy variants),
  and **always** writes `info["is_intervention"]`, `info["teleop_action"]`
  (the EXECUTED action, human or policy — same load-bearing semantic as
  lerobot/gym_hil), `info["succeed"]`, `info["rerecord_episode"]`,
  `info["discrete_penalty"]`.
- `intervention/routing.py` `action_to_store(policy_action, info)`: pure
  function implementing the buffer-recording rule
  (`stored_action = info["teleop_action"] if info["is_intervention"] else
  policy_action`) — used by the replay-buffer ingestion path (M5), decoupled
  from the gate itself for clarity/testability.
- **No UI/status display code anywhere in `mujoco_hil_rl`** — confirmed via
  exhaustive grep (`rerun|streamlit|dash|flask|fastapi|pyqt|PyQt|tkinter|
  gradio` and `*viewer*|*ui*|*status*|*overlay*`): the only hits are
  third-party `.venv` packages (mujoco's own viewer, pygame examples, etc.),
  nothing project-authored. The mujoco passive viewer window is the only
  visual surface, same as upstream gym_hil.
- `docs/TIMEOUT_STALL_GATE_DESIGN.md` (untracked, 403 lines) — reviewed;
  contains no UI content, purely about the timeout/stall gate's internal
  logic. Not relevant to this scope.

**Implication**: our own mujoco stack already generalizes the
is_intervention/teleop_action/routing contract cleanly and is a good
reference for the *event/data* contract the real-robot UI needs to display
and act on — but it inherits the "no visual status UI" gap wholesale. The
`_resolve_action` extension point is exactly where a bumpless/relative
takeover variant (for GELLO on the real robot) would plug in if we wanted to
port the gate abstraction rather than build UI-side smoothing (see §5 for why
we should NOT reuse this abstraction directly for the real robot — the fix
belongs in the ROS2 bridge, not a gym wrapper, because there is no gym env on
the real robot path).

---

## 4. `gello_software` already has ~80% of the UI we need — MAJOR FINDING

`/home/theo_lab/gello_software` (present locally, referenced by the project
goal as "gello_software becomes a submodule") already contains a working,
production-grade PyQt5 GUI + ROS2 service/topic infrastructure for exactly
this kind of human-in-the-loop control handover, built for policy deployment
(not yet RL, but structurally almost identical to what HIL-SERL needs). This
should be the base the real UI is built on, not lerobot's console-only
pattern.

### 4.1 The bumpless takeover mechanism ALREADY EXISTS and is gate-based
`ros2_ur_ws/src/ur_gello_bringup/ur_gello_bringup/eef_delta.py` +
`gello_ur_bridge_node.py`: an **anchor/delta/governor controller** for
GELLO→UR7e EEF teleop — this is precisely the "bumpless / relative" fix the
user described as their own WIP, and it is already implemented and tested:
- `engage` latches an anchor `(leader_pose <-> robot_command_pose)` once, at
  the exact moment of takeover — so motion is *relative to that anchor*, not
  an absolute snap to GELLO's raw pose. `R_delta = R_align @ (R_g @
  R_g_anchor^T) @ R_align^T` (world/left frame), `p_des = p_r_anchor +
  pos_scale * R_align @ (p_g - p_g_anchor)` — i.e. exactly "move by the EEF
  delta from the anchor," the user's proposed fix.
  `step` reruns each control tick: SE(3) reference governor with anisotropic
  manipulability gain + continuous line-search, branch-locked analytic IK,
  gated through: branch check, joint-limit check, step-size check, keepout
  geometry check, excursion check. Any failure → **HOLD** (freeze commanded
  pose, publish `reject_reason`), never a jump.
- Nine named safety gates **G1–G9** gate the `~/eef_engage` transition
  (`gello_ur_bridge_node.py` `_run_eef_gates()`, L1014-1080): G1 control
  mode, G2 fresh leader sample, G3 command baseline exists, G4 (engage only)
  actual pose known AND both chains already agree (i.e. **no engage allowed
  unless GELLO pose and current robot pose are already close enough** — this
  is the core bumpless guarantee), G5 leader quasi-still, G6 EEF leader
  filter converged, G7 kinematics self-test (IK∘FK round-trip identity), G8
  not singular (`sigma_min` manipulability check), G9 keepout geometry.
  Reclutch (`~/eef_reclutch`, re-anchor without releasing control) re-checks
  G2,G5,G6,G7,G8,G9 (skips G3/G4).
- Four ROS2 Trigger services own the handover, all on the bridge node
  (`~/eef_engage`, `~/eef_disengage`, `~/eef_reclutch`, `~/eef_to_joint`) plus
  the pre-existing joint-mode pair (`~/pause`, `~/resume`, `~/resume_chase` —
  the last one is a **gated bounded-glide resume** for when strict `~/resume`
  refuses a larger-but-safe offset — another already-solved instance of
  "smoothly close a pose gap instead of jumping").
- `~/eef_disengage` is the emergency/return-control path: **immediate, no
  gate**, same code path as `~/pause` — robot freezes in place, safe by
  construction.

### 4.2 Status is ALREADY published as machine-readable topics
- `~/state` (`std_msgs/String`, 5 Hz, `gello_ur_bridge_node.py`
  `_on_state_timer` L924-948): one of `PAUSED | WAITING | STALE | CHASING |
  FOLLOWING` (precedence documented: PAUSED > WAITING(no target) > STALE >
  WAITING(unseeded) > CHASING > FOLLOWING). Read-only, never mutates bridge
  state.
- `~/eef/state` (`std_msgs/String`, JSON, `_on_eef_state_timer` L1183-1206):
  fields include `state` (e.g. `DISENGAGED`/engaged), `sigma_min`, `gamma`,
  `reject_reason`, `joint_gap` (per-joint) — exactly the diagnostic surface a
  HIL-SERL UI needs to show *why* a takeover was refused.
  `gello_operator_console_node.eef_status_line()` (L133-167) shows how to
  render this: `"[eef/state] state={} sigma_min={:.3f} gamma={:.3f}
  reject={} joint_gap_max={:.4f}"`.
- `/gello_gripper_bridge/state` (String, 5 Hz): `PAUSED | WAITING | RAMPING |
  FOLLOWING` — same pattern, gripper side.
- `~/eef/leader_pose`, `~/eef/desired_pose`, `~/eef/commanded_pose`
  (`geometry_msgs/PoseStamped`) — three-way pose diagnostic, engage/reclutch
  debugging.

### 4.3 Two existing operator front-ends — a console AND a PyQt5 GUI
1. **`gello_operator_console_node.py`** (`ur_gello_bringup`, console entry
   point `gello_operator_console`): a numbered-menu, blocking `input()` loop
   run in a second terminal. Menu items 1-6 drive the joint-mode handshake
   (`gello_move_to_start` Trigger services: proceed/abort/override_follow/
   go_home/check_alignment/resume_chase); **items 7-10 are the EEF bumpless
   takeover controls** (`eef_engage`/`eef_disengage`/`eef_reclutch`/
   `eef_to_joint`); 11-12 gripper pause/resume. Prints ✅/❌ per response
   (`bad = not resp.success or "not aligned" in msg.lower() or "refused" in
   msg.lower() or ...`), pumps `~/eef/state` between menu prints
   (`_pump()`, L124-131) so the header line never goes stale. **This is the
   cheapest possible "MVP" UI pattern**: zero GUI framework, works over SSH,
   entirely readable code (~270 lines).
2. **PyQt5 GUI family** (`gello_recorder` package):
   - `gello_gui_node.py` `GelloRecorderGuiNode(Node)`: the rclpy backend.
     Always-on subscriptions to GELLO joint states, UR joint states, gripper
     cmd/pos, wrench, TCP pose, dual RealSense camera feeds (never restart
     between "takes" so camera auto-exposure warmup is paid once). A
     `_state_lock`-guarded snapshot dict feeds a Qt polling timer (thread
     safety contract explicitly documented: ROS callbacks run on a background
     spin thread, Qt widgets poll on the main thread — **never
     `spin_until_future_complete` from the GUI thread**, always
     `call_async()` + `add_done_callback`). Its **"TELEOP CONTROL PANEL"**
     block (L128-176, explicitly the first control-path code added to an
     otherwise read-only node) already wires `arm_pause` / `arm_resume_chase`
     / `grip_pause` / `grip_resume` Trigger clients plus `~/state` /
     `/gello_gripper_bridge/state` subscriptions and a non-blocking
     multi-service "fire and aggregate" pattern (`_fire_teleop`,
     `_teleop_done`) — i.e. **pause/resume-with-status is already built into
     this GUI's node layer**, just not yet wired to buttons.
   - `gello_recorder_gui.py` — the base `MainWindow` (dual camera preview +
     state panel + Start/Stop recording); not fully read but is the visual
     base class `PolicyRunWindow` subclasses.
   - `policy_run_gui.py` / `policy_run_gui_node.py` — **the closest existing
     analogue to a HIL-SERL "autonomous policy + human override" UI**:
     `PolicyRunGuiNode(GelloRecorderGuiNode)` adds Trigger clients for
     `/policy_leader_node/start_execution` and `/policy_leader_node/hold`
     (policy_leader_node is a synthetic-GELLO-leader ROS2 node with a
     **HOLD → EXECUTE → FAULT state machine**, `policy_leader_node.py`
     L66-etc: guards live-arm-pose freshness before `~/start_execution`
     transitions HOLD→EXECUTE, `~/hold` freezes at the live pose). The Qt
     window (`PolicyRunWindow`) implements a reusable `_TriggerServiceButton`
     class (L58-181) — a clean state machine (`ready → in-flight → result
     display`, 5s timeout, 4s result-display window, throttled
     `service_is_ready()` polling at 0.5s) that is explicitly a "Qt port of
     camera_viewer.py's `_TriggerButton`" (so the same pattern exists twice,
     once for a plain-OpenCV viewer, once for Qt — proof it's a portable,
     reusable idiom in this codebase). Button bar: **START EXECUTION / HOLD /
     Stop Recording / SUCCESS / FAIL**, with a status label
     (`IDLE`/`● RECORDING take N`/`LABEL take N: SUCCESS or FAIL?`) and a
     take counter. Enforces **structurally that no take can go unlabeled**
     (START EXECUTION is gated off while a finished take awaits SUCCESS/FAIL)
     — directly reusable for gating "return to autonomous policy" behind an
     intervention/episode being closed out.
   - `write_label(take_dir, success)`: atomic (`tempfile` + `os.replace`)
     success/fail JSON label writer — reusable as-is for our episode
     success/failure labeling (which HIL-SERL needs to feed the reward
     signal/classifier).
3. **`camera_viewer.py`** (`ros2_ur_ws/`, standalone script, not in colcon
   build): plain OpenCV side-by-side dual-camera viewer with FPS readout and
   a "STALLED" indicator (`STALL_TIMEOUT_S=1.0`) — useful as the absolute
   floor-level camera sanity check, independent of any GUI framework choice.

### 4.4 Console-script entry points (already packaged, `colcon build`-ready)
`gello_recorder`: `gello_ur_recorder`, `gello_recorder_gui`, `policy_run_gui`.
`ur_gello_bringup`: `gello_publisher`, `gello_ur_bridge`,
`gello_gripper_bridge`, `robotiq_urcap`, `robotiq_gripper_modbus`,
`robotiq_gripper_action`, `fake_gello`, `gello_move_to_start`,
`gello_operator_console`.

---

## 5. Recommendation for the real UR7e + GELLO HIL-SERL UI

### 5.1 Core design decision: reuse the gello_software PyQt5 + Trigger-service pattern, don't reinvent
The bumpless takeover itself is **already solved** in `gello_ur_bridge_node`
(anchor/delta/governor + G1-G9 gates) — real_hil_rl should treat that bridge
as a black box exposing `~/eef_engage`, `~/eef_disengage`, `~/eef_reclutch`,
`~/state`, `~/eef/state`, and consume it exactly the way
`gello_operator_console_node.py` and `gello_recorder_gui.py`'s "TELEOP
CONTROL PANEL" already do (`call_async` + `add_done_callback`, never block
the spin thread). Do NOT reimplement `_resolve_action`-style takeover
blending from `mujoco_hil_rl/intervention/gate.py` on the real robot — there
is no gym env on that path, and the actual hard problem (pose-jump
prevention) is a ROS2-bridge-level SE(3) governor problem, not a
gym-wrapper-level action-substitution problem.

### 5.2 Takeover trigger for HIL-SERL specifically (not just teleop)
For HIL-SERL, "intervention" needs a *dedicated, unambiguous, physically
separate* trigger from the bumpless-engage mechanics themselves, because
HIL-SERL semantics differ from plain teleop:
- **Recommended**: a **foot pedal or a dedicated hardware button** (or, MVP,
  a keyboard key bound in the operator console/GUI process) that calls
  `~/eef_engage` (start intervention: hands GELLO control) and
  `~/eef_disengage` (return control: robot holds, autonomous policy resumes)
  — i.e. literally reuse the two Trigger services that already exist, with
  the G1-G9 gates as the safety net against pose jumps. This mirrors
  lerobot's discrete space-toggle model (§1.1) rather than SpaceMouse's
  magnitude-threshold model (§2) — appropriate because GELLO has no natural
  "at rest" pose to threshold against.
  - Gripper: pair with `/gello_gripper_bridge/pause` / `resume` the same way
    `gello_gui_node.py`'s teleop panel already does (`_fire_teleop`).
- A **keyboard fallback** (same physical machine as the GUI) for
  success/failure/rerecord labeling, matching lerobot's `s`/`esc`/`r`
  convention — but fix the known `Key.r` pynput bug the same way
  `mujoco_hil_rl/teleop/keyboard.py` already did (separate `KeyCode.from_char`
  listener) if a bare keyboard listener is used anywhere in real_hil_rl.
- Avoid a bare "hold gamepad button" scheme as the *sole* intervention
  trigger for HIL-SERL: with a torque-free 6-DOF leader the operator's hand
  is already fully occupied holding GELLO steady; requiring a simultaneous
  button hold on a second device is worse ergonomics than gello_software's
  existing pattern of explicit engage/disengage Triggers callable from a
  console, footswitch GPIO-to-Trigger bridge, or GUI button.

### 5.3 What must be shown (status), and where it should live
Minimum status surface, all of which already has a data source in
gello_software or is a straightforward addition to it:
1. **Current controller**: derived from `~/eef/state.state`
   (`ENGAGED`/`DISENGAGED`) plus `~/state` (`FOLLOWING`/`CHASING`/...) —
   already published at 5 Hz. Render as a single colored badge
   ("POLICY" vs "HUMAN (GELLO)"), exactly the `_status_label` idiom
   `policy_run_gui.py` already uses (`"● RECORDING take {}"` style, colored
   via `setStyleSheet`).
2. **Episode / step counter**: new — add a `~/hilrl/episode_state` topic (or
   extend `~/eef/state` JSON) with `{episode_idx, step, mode: train|eval}`,
   published by whatever process runs the RLPD actor loop; render like the
   existing `_take_label` ("Take: N").
3. **Reward-classifier output**: new — publish classifier probability +
   inference Hz (mirrors `lerobot`'s `RewardClassifierProcessorStep`, which
   computes this today but never displays it, §1.3) as its own topic;
   render as a live scalar/bar, updated at classifier rate (typically 5-10
   Hz, decoupled from the 5 Hz bridge state timer).
4. **Buffer sizes**: new — RLPD replay buffer (offline dataset count +
   online/intervention count) published periodically by the learner process;
   render as two counters ("offline: N | online: M").
5. **Success/failure labeling**: reuse `PolicyRunGuiNode.write_label()`
   verbatim (atomic tempfile+os.replace pattern) — feeds both the HDF5/take
   directory AND should also push a `TeleopEvents.SUCCESS`/`FAILURE`-style
   event into the RLPD transition stream for reward assignment, same
   contract as lerobot's `InterventionActionProcessorStep`
   (`reward=float(success)`).
6. **Gate/safety diagnostics**: reuse `~/eef/state`'s `sigma_min`, `gamma`,
   `reject_reason`, `joint_gap` fields verbatim — this is what tells the
   operator *why* an engage/reclutch was refused, which is safety-critical
   and already fully implemented (`eef_status_line()` shows the exact
   one-line format to copy).

### 5.4 Web UI vs Qt panel vs gamepad+overlay — tradeoffs
| Option | Pros | Cons |
|---|---|---|
| **Qt panel (extend gello_software's existing PyQt5 GUI)** | ~80% already built and battle-tested (camera preview, take/label lifecycle, non-blocking Trigger button state machine, thread-safety contract documented and consistent across 2 GUIs already); same process family as the ROS2 bridge so topic/service wiring is trivial; works fully offline/on-robot-PC, no network dependency, lowest latency for safety-critical engage/disengage | Requires being at the physical console (not remote-friendly without X11 forwarding/VNC); PyQt5 idiom, more code than a console; another framework beyond ROS2 for new team members |
| **Lightweight web UI (Flask/FastAPI + WS, rosbridge or a small ROS2-to-HTTP shim)** | Remote-viewable (phone/tablet from across the lab), easy to add live charts (buffer size, classifier prob. over time) without Qt plotting boilerplate, easier to make "read-only status" viewable by multiple people simultaneously | Everything in §4 has to be re-plumbed through a bridge (rosbridge_suite or custom); adds a network hop and a new failure mode on the safety-critical engage/disengage path (should NEVER be the primary trigger channel, at most a secondary/read-only viewer); more moving parts to keep in sync with `~/eef/state`'s 5 Hz cadence |
| **Gamepad + overlay (cv2.imshow text overlay, camera_viewer.py-style)** | Simplest possible, matches lerobot's actual real-robot precedent (§1.3) exactly, near-zero new code | Least readable status (small text over video), no button-state machine reuse, still needs a discrete trigger decision (magnitude-threshold doesn't fit GELLO per §2), doesn't reuse any of gello_software's existing Trigger/label/state infra |
| **Console only (gello_operator_console_node.py-style)** | Zero GUI framework, ~270 lines, already exists for the eef gates, works over SSH, trivially version-controllable/diffable | No live video, no charts, numbered-menu is slower under time pressure than a button, doesn't show reward-classifier/buffer trends over time |

**Recommendation**: extend the existing PyQt5 `PolicyRunWindow`/
`GelloRecorderGuiNode` family (rename/subclass into e.g.
`HilRlControlWindow(MainWindow)` in `real_hil_rl/`) as the **primary,
safety-critical control surface** (engage/disengage/reclutch buttons, current
controller badge, gate/reject_reason line, success/fail labeling) — because
90% of the plumbing (thread-safe Trigger buttons, camera preview, take
lifecycle, atomic labeling) is a straight port. Add a **secondary, read-only
lightweight web dashboard** (simple FastAPI + Server-Sent-Events or
websocket, subscribing to the same status topics via a small
`rclpy`-to-HTTP relay node) purely for buffer-size/classifier-probability
trend charts and remote monitoring — explicitly NOT wired to any
control/Trigger calls, so a network hiccup there can never affect the
robot. Keep `gello_operator_console_node.py`'s numbered-menu console
available unmodified as the SSH/no-GUI fallback (it already has the eef
gates wired).

### 5.5 Minimal viable version
1. Add three new Qt buttons to a `real_hil_rl`-owned window (built on
   `GelloRecorderGuiNode`, no new node type needed): **TAKE OVER**
   (`~/eef_engage`), **RETURN TO POLICY** (`~/eef_disengage`), and a
   `_status_label` showing `~/eef/state`'s `state`/`reject_reason` (reuse
   `eef_status_line()`'s formatting) — this alone gets a working, safe,
   visible-status intervention toggle by wiring ~40 lines against
   already-existing services/topics.
2. Reuse `write_label()` unmodified for success/fail → feed reward.
3. Add one new topic (`~/hilrl/episode_state`, JSON: episode_idx, step,
   mode) published by the actor/learner process and one `_status_label`-style
   widget to show it.
4. Defer the reward-classifier-probability chart and buffer-size trend view
   (and the secondary web dashboard) to a v2 — they are additive, not
   blocking, for getting a first real intervention loop running.

---

## Key file/symbol index (for downstream planning agents)

- lerobot: `src/lerobot/teleoperators/gamepad/teleop_gamepad.py`
  `GamepadTeleop.get_teleop_events()` L115-155; `src/lerobot/teleoperators/
  keyboard/teleop_keyboard.py` `KeyboardEndEffectorTeleop`; `src/lerobot/
  teleoperators/utils.py` `TeleopEvents` enum L26-33; `src/lerobot/rl/
  gym_manipulator.py` `RobotEnv` L123-301, `control_loop()` L622-784;
  `src/lerobot/processor/hil_processor.py`
  `InterventionActionProcessorStep` L450-548, `RewardClassifierProcessorStep`
  L552-652; `src/lerobot/teleoperators/so_leader/so_leader.py` `SOLeader`
  (no events); docs `docs/source/hilserl.mdx` L462-514.
- original hil-serl: `serl_robot_infra/franka_env/envs/wrappers.py`
  `SpacemouseIntervention` L207-263.
- mujoco_hil_rl: `src/hilrl/intervention/gate.py` `InterventionWrapper` +
  `_resolve_action` L80-94; `src/hilrl/intervention/routing.py`
  `action_to_store()`; `src/hilrl/teleop/keyboard.py` (Key.r bugfix),
  `src/hilrl/teleop/gamepad.py`; `src/hilrl/core/interfaces.py` `InputDevice`
  protocol.
- gello_software (the reuse target):
  `ros2_ur_ws/src/ur_gello_bringup/ur_gello_bringup/eef_delta.py`
  (anchor/delta/governor math); `gello_ur_bridge_node.py`
  `_run_eef_gates()` L1014-1080 (G1-G9), `_on_eef_engage/_disengage/
  _reclutch/_to_joint` L1081-1171, `_on_state_timer` L924-948, `~/eef/state`
  publisher `_on_eef_state_timer` L1183-1206; `gello_operator_console_node.py`
  (console UI, `eef_status_line()` L133-167); `gello_recorder/gello_gui_node.py`
  `GelloRecorderGuiNode` (TELEOP CONTROL PANEL L128-176, `_fire_teleop`
  L290-315); `gello_recorder/policy_run_gui.py` `_TriggerServiceButton`
  L58-181, `PolicyRunWindow` L184-395; `gello_recorder/policy_run_gui_node.py`
  `PolicyRunGuiNode.write_label()` L114-151; `gello_policy/gello_policy/
  policy_leader_node.py` `PolicyLeaderNode` HOLD/EXECUTE/FAULT state machine;
  `ros2_ur_ws/camera_viewer.py` `_TriggerButton` (OpenCV twin).
