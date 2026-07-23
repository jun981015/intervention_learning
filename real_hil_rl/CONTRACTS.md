# real_hil_rl/ — CONTRACTS.md v1 (FROZEN)

> The **frozen interface contract** for the real-world HIL-SERL stack. Everything below
> is load-bearing across milestones M1–M7 and MUST NOT drift without a version bump +
> re-review. Authority order: `docs/DECISIONS.md` (user-confirmed) > `docs/DESIGN.md` >
> this file's prose. Where DECISIONS overrides DESIGN (notably **7D action space**), this
> file already reflects the override.
>
> Frozen at M0 (2026-07-24). Action space is **7D** (rotation included), per DECISIONS #2.

---

## 1. Action space (DESIGN §3.1, DECISIONS #2)

One unified action space for policy output, human intervention, replay buffer, and
offline demos:

```
action = [dx, dy, dz, wx, wy, wz, g]            # float32(7,)
  dx, dy, dz  ∈ [-1, 1] (tanh)   base-frame TCP position delta; meters = a * step_size
  wx, wy, wz  ∈ [-1, 1] (tanh)   base-frame axis-angle rotation delta / tick (see §1.3)
  g           ∈ {0=close, 1=stay, 2=open}   DISCRETE, DISCRETE_DIMENSION_INDEX = -1
```

- **Continuous dims = 6** (SAC Gaussian actor continuous head), **discrete dim = 1**
  (gripper class → discrete critic head). Critic action dim = 7.
- **`step_size = 0.05 m`** — FROZEN (DECISIONS #21). Offline position actions are
  `FK-position-delta ÷ 0.05`. Escape hatch (DECISIONS #11): renormalize `step_size ≈
  v_max_policy/30` in the demo converter *before* long online runs — not after.
- **Control tick = 30 Hz**, camera-frame master clock (§4).
- **`rot_step_size = 0.12 rad/tick`** — FROZEN (M1). Rotation normalization constant for
  `wx,wy,wz`: axis-angle radians ÷ 0.12. Offline rotation actions are
  `axis_angle(FK_rot(q_k)⁻¹·FK_rot(q_{k+1})) ÷ 0.12`. **Chosen** (2026-07-24, when the 7D
  buffer was rebuilt) so intervention-plausible rotations map into [-1,1] without
  saturating: measured per-tick rotation deltas in the 51-demo buffer are p99 = 0.030 rad
  (1.72°), max = 0.061 rad (3.47°); ÷0.12 places the demos at p99 ≈ 0.25, max ≈ 0.50 of
  the tanh range — the SAME normalized footprint the position dims occupy under
  `step_size=0.05` (pos p99 ≈ 0.21, max ≈ 0.45), with zero saturation (`frac |a|>1 == 0`).
  `a=1` ⇔ 0.12 rad/tick ≈ 3.6 rad/s ≈ 206°/s wrist speed — a plausible upper bound for
  GELLO-clutch human interventions, leaving ~2× headroom above demo motion. Recorded in
  `configs/train_banana_ur7e.json` (`_realhil.rot_step_size`) and stamped into
  `demos.pt._meta`.

### 1.1 Executed-action storage rule (DESIGN §3.1c — the single most important invariant)

**STORED ACTION = EXECUTED ACTION, FOR EVERY STEP (policy steps AND intervention steps).**

Every tick the gateway computes the FK-achieved delta between the joint states of two
consecutive *served observations*:

```
a_exec_k = [ (FK_pos(q_obs_{k+1}) − FK_pos(q_obs_k)) / step_size,      # dx,dy,dz
             axis_angle( FK_rot(q_obs_k)⁻¹ · FK_rot(q_obs_{k+1}) ),    # wx,wy,wz  (7D ★)
             gripper_class ]                                            # g
```

FK is the validated placo-free recipe (`artifacts/hilserl/joint_to_ee.py`, sub-mm at
rest) — the exact recipe the offline buffer was built with; port it verbatim into
`realhil.kinematics`. This is stored for policy steps and intervention steps alike;
`hilrl.intervention.routing.action_to_store` collapses to "always store the achieved
action" because the gateway supplies `executed_action` on both branches.

Rationale (three independent reviewer findings): storing the *commanded* action while an
asymmetric OneEuro/slew/governor chain executes a different one breaks the Bellman
equation and splits the buffers into two action semantics under 50/50 mixing. On this
plant the achieved delta IS the action applied to the env. Deliberate deviation from
textbook HIL-SERL (`stored = policy_action if not intervention`).

### 1.2 Step-validity masking (DESIGN §3.1e)

Ticks flagged `step_valid=false` are **dropped entirely** by the actor — never appended
to `episode_transitions`, never counted toward TimeLimit. Invalid states:
`HANDOVER_TO_HUMAN`, `HANDBACK_TO_POLICY`, `PAUSED`, `FAULT`, the reset glide, and the
PENDING_SUCCESS hold (§5). Boundary rule: the in-flight step at a POLICY→HANDOVER flip is
discarded; storage resumes at the first ENGAGED tick with `is_intervention=true`. Without
this, handover retries fill the buffer with null-effect `(s, a, r=0, s'≈s)` tuples that
teach the critic "actions do nothing."

### 1.3 Rotation semantics (7D)

Human interventions through the gello clutch apply rotation at unit gain (`rot_scale`
hard-rejected by the controller). In 7D these rotations ARE captured (unlike the 4D v0
fallback that discarded them). Policy-commanded rotation on the autonomous path: the
gateway applies the actor's `wx,wy,wz` axis-angle delta to the POLICY-source anchor
orientation before branch-locked IK (NOT "hold current" — that was 4D). Per-tick rotation
delta is logged; escalate if p95 is implausibly large (sensor/FK bug signal).

---

## 2. Observation schema (DESIGN §3.1d, §5)

```
observation.state         : float32(7,)   = [q1, q2, q3, q4, q5, q6, grip_pos]
                                             raw UR joints (rad) + gripper position;
                                             matches offline buffer + classifier convention.
observation.images.cam1   : uint8/float   128×128, FULL-FRAME RESIZE, NO CROP  (D435)
observation.images.cam2   : uint8/float   128×128, FULL-FRAME RESIZE, NO CROP  (D435iF)
```

- Resize op + interpolation are **pinned** — actor-side preprocessing must be
  byte-identical to `hilrl.sim.obs._image_to_chw_float` (copy verbatim). Byte-parity with
  the offline buffer + classifier is a hard requirement (camera domain shift is the #1
  silent killer, DESIGN §5).
- **No undistortion** for v0 (demos weren't undistorted).
- Cameras: fixed rig, D435 (cam1) + D435iF (cam2) at 1280×720@30, exact serials/mounts/
  topics from the demo rig. **Do not change camera placement.**

---

## 3. ZMQ wire schema (DESIGN §4.4 — updated to 7D)

Actor (py3.12, no ROS) ↔ Gateway (ROS PC) over ZMQ localhost. **Serialization = msgpack**
(frozen M0 decision: mixed types + raw JPEG `bytes` payloads; `msgpack-python` with
`use_bin_type=True`; arrays sent as little-endian float32 raw bytes tagged with shape).

```
REQ step:  {cmd:"step", action: float32[7], seq:int, t_client:float}

REP:       {obs: {state: float32[7],
                  cam1_jpeg: bytes, cam2_jpeg: bytes,
                  frame_id: int,            # cam1 sequence — the master clock (§4)
                  t_cam1: float, t_cam2: float, t_joints: float},   # per-sensor stamps
            step_valid: bool,                       # §1.2 masking
            intervening: bool,                      # ground truth = bridge ~/eef/state==ENGAGED
            executed_action: float32[7] | null,     # §1.1; ALWAYS present when step_valid
            gateway_state: "POLICY"|"HUMAN"|"HANDOVER"|"HANDBACK"|"PAUSED"|"FAULT",
            eef_state: {...bridge ~/eef/state json...},
            events: {success:bool, failure:bool, rerecord:bool,
                     take_over:bool, return:bool, fp_veto:bool},
            seq: int}

REQ reset: {cmd:"reset"}  → gateway reset protocol (§6); returns first obs REP.

PUB status: 5 Hz gateway-state broadcast (actor-side logging; the UI is ROS-side).
```

- JPEG decode + 128×128 resize happen **actor-side** (§2), full-frame no-crop, pinned recipe.
- `action` and `executed_action` are both **float32[7]** (was [4] in the pre-7D DESIGN text).
- REQ timeouts are **bounded** everywhere — a dead peer must surface as an error, never hang.

---

## 4. Master clock (DESIGN §4.1c)

**The cam1 frame stream is the master clock.** Frozen contract:

- Each REP carries `frame_id` (cam1 seq) + per-sensor capture stamps. The actor's next REQ
  is answered only with an obs whose `frame_id` is **new**; the gateway parks the REQ
  (bounded ≤ 40 ms) until the next cam1 frame lands.
- The gateway applies **exactly one actor action per served frame**. Between actor steps
  the 30 Hz publish timer **re-publishes the held target** (feeds the bridge staleness
  watchdog; adds no motion). A slow actor therefore holds the arm rather than starving the
  bridge.
- If the actor misses frames, the stored transition brackets the actual obs pair and the
  §1.1 executed action keeps it consistent. Sustained actor rate < 28 Hz is an M3/M6 red
  flag (both sides log achieved rate), not silent degradation.
- **Per-sensor freshness guard:** the gateway refuses to serve an obs whose cam1/cam2/joint
  stamps disagree by > 50 ms or are older than 100 ms → `step_valid=false`, and → FAULT
  after N consecutive. Prevents feeding a frozen-but-fresh-looking image to the policy.

### 4.1 Gateway threading (DESIGN §4.1b — MANDATORY, single-thread precedent hit ~10 Hz)

- rclpy `MultiThreadedExecutor`; 30 Hz publish timer in its own `MutuallyExclusiveCallbackGroup`;
  subscriptions in a `ReentrantCallbackGroup`.
- ZMQ REP server on a **dedicated OS thread outside the executor**, serving an **atomic obs
  snapshot** (immutable dict swapped under a lock by subscription callbacks); the REP
  handler never touches rclpy.
- Bridge service calls run in the arbiter's own thread via async futures.
- **M4 acceptance:** sustained 30 Hz REP under full concurrent load, p99 REP latency
  < 20 ms for ≥ 5 min.

---

## 5. Intervention info contract + reward (DESIGN §4.5, §5)

The actor's `GatewayInterventionWrapper` writes the **hilrl info contract** so
`hilrl.intervention.routing` and `hilrl.run.learner` work unchanged:

```
info["is_intervention"] = rep.intervening            # hilrl const INFO_IS_INTERVENTION
info["teleop_action"]   = rep.executed_action        # hilrl const INFO_TELEOP_ACTION, float32[7]
```

- Per §1.1, `teleop_action = executed_action` for **policy steps too** →
  `action_to_store` always returns the achieved action.
- Learner routing (verified implemented in `hilrl.run.learner.process_transitions`, zero
  changes): intervention transitions go into **both** the online and offline/demo buffers
  (RLPD 50/50). Ground truth for `intervening` is the bridge `~/eef/state == "ENGAGED"`,
  not the UI click.
- Episode events (SUCCESS/FAILURE/RERECORD/FP-VETO) come from UI buttons → gateway →
  `events` dict → hilrl `TeleopEvents` mapping.

**Reward = terminal-sparse ONLY.** reward = 0 every step except a single `success`
**event** step (reward = 1) with `terminate_on_success`. Success = AND-gate `P>0.7 AND
grip_pos<0.20`. **PENDING_SUCCESS hold** (§ DESIGN 5.2): on gate fire the actor does NOT
stream the terminal transition — it holds (bridge paused, `step_valid=false`, UI 3 s veto
countdown); on veto → stream reward=0 + FP label, on timeout → stream reward=1.
Hold-before-stream (hilrl ReplayBuffer has no edit API).

**FAULT disposition (DESIGN §4.6):** the actor batches transitions per-episode and streams
only at episode end, so a FAULTed episode is discarded whole and never partially poisons
the buffer.

---

## 6. Episode reset protocol (DESIGN §4.6)

`reset()` → gateway: pause bridge → mux to POLICY source, slow glide to
`fixed_reset_joint_positions` (bridge slew clamp bounds speed) → open gripper → operator
confirms scene reset in UI → resume → return first obs. All glide ticks are
`step_valid=false`. `control_time_s = 20` (600 steps), `terminate_on_success = true`.

---

## 7. Speed ceiling (DESIGN §3.2)

ONE ceiling, not three: `v_max_policy` (gateway-side policy speed governor, clamps
commanded per-tick TCP delta to `v_max_policy/30` before IK) shares its value with the
human-path `v_max`; default 0.08 m/s, ramped **together** toward ~0.3 m/s in M6. Executed-
action storage (§1.1) keeps data correct regardless of saturation. Gateway logs
commanded-vs-executed gap per tick; M6.5 gate: p95 gap small & stable. The bridge 250 Hz
slew clamp stays as the independent safety layer beneath.

---

## 8. Robot-PC environment facts — TODO: fill on the robot PC (DESIGN §0B, BLOCKING for env docs)

| Machine | ROS distro | Python | Status |
|---|---|---|---|
| **Dev box** (this machine) | **Jazzy** (`/opt/ros/jazzy`) | **3.12.3** | ✅ VERIFIED (M0) |
| **Robot PC** (UR7e controller) | **UNKNOWN** | **UNKNOWN** | ❌ TODO — see below |

**Open question (blocking the env-setup docs, NOT the M0 scaffolding):** the working
branch is named `feat/gello-ur7e-humble-22.04`, which suggests the robot PC may be
**Humble / Ubuntu 22.04 / py3.10** — but that name is **stale** on the dev box (which is
Jazzy/py3.12). The robot PC's real distro/python has **not** been checked. Before M6 (and
before the env-setup section of README is trusted), run on the ROBOT PC:

```bash
printenv ROS_DISTRO      # expect humble OR jazzy
python3 --version        # expect 3.10.x OR 3.12.x
ros2 doctor --report | head
```

and record the answer in the table above. The architecture (2-process ZMQ split) is
designed to be correct under **either** answer (DESIGN §4.1a: isolation + portability, not
an interpreter wall). Consequence that is already locked in regardless: **all `ros2/*.py`
gateway code uses py3.10-compatible syntax** (no 3.11+/3.12-only syntax), because realhil
is never pip-installed into the robot ROS env — the gateway imports its modules via
PYTHONPATH / colcon overlay, and the gello submodule pure-python modules (`ur_kin`,
`eef_delta`, FK) come along the same way.

---

## 9. hilrl packaging fact (verified M0)

`import hilrl` and every hilrl submodule (`core.*`, `rlpd.*`, `intervention.*`,
`run.learner`, `run.actor`, `sim`, `sim.obs`) import successfully **with
mujoco/gym_hil/pygame/hidapi/pynput all uninstalled** — verified by AST scan (no
module-scope sim import anywhere) + a live import test with those modules blocked via a
`sys.meta_path` finder. Those five deps moved to a `[sim]` extra in
`mujoco_hil_rl/pyproject.toml`. They are needed only to **run** the gym_hil MuJoCo env
(`hilrl.sim.make_env`) or the keyboard/gamepad teleop devices at runtime — not to import.
The DESIGN §4.2 claim that `hilrl.run.actor`/`hilrl.sim` "top-level-import mujoco/gym_hil"
is therefore **imprecise**: the real reason the real actor forks is that hilrl's actor
*builds a sim env + sim teleop device at runtime*, not that it fails to import.

---

## 10. Open items carried forward

- ✅ M1: `rot_step_size = 0.12 rad/tick` chosen + recorded in §1 (was TODO(M1)).
- TODO(M1): full config port (`configs/train_banana_ur7e.json`) per DESIGN §4.7 checklist.
- TODO(M6): fill the robot-PC row of §8.
- Serialization frozen as **msgpack** (§3) — supersedes the DESIGN §4.4 "msgpack vs struct" open question.
