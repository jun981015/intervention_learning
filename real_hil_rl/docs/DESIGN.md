# real_hil_rl/ — Engineering Design & Build Plan (v2, post-review)
## Real-world HIL-SERL on UR7e + GELLO for "put the right banana in the pot"

Lead planner: Fable 5, 2026-07-24. Inputs: 11 research notes (`scratchpad/research/*.md`,
cited R01–R11) + three independent adversarial reviews (algo-fidelity, hw-control,
systems-scope). All review-critical facts re-verified on disk before this revision.
Target implementers: Opus fleet, milestone-per-agent.

**v2 revision headline (what changed and why):**
1. **Store the EXECUTED (FK-achieved) action for EVERY step, not just interventions** —
   fixes a Bellman-inconsistency + cross-buffer distribution split all three reviewers
   independently found (§3.1). Deliberate, argued deviation from textbook HIL-SERL.
2. **The py3.10/Humble premise was false.** This dev box is **ROS 2 Jazzy / Python
   3.12.3** (verified: `/opt/ros/jazzy`, workspace under `lib/python3.12/site-packages`).
   The two-process ZMQ split survives, but its rationale is now process isolation +
   robot-PC portability, not an interpreter wall (§4.1). Verifying the *robot PC's*
   distro/python is now M0 gate zero.
3. **Branch-locked IK is mandatory on the autonomous drive path** (§3.3) — raw
   8-solution `ur_kin` streaming reintroduces the branch-flip jerk the clutch was built
   to kill.
4. **Step-validity masking** (§3.1e): paused / handover / handback / reset-glide ticks
   never enter the buffer.
5. **B+ warm-start hardened**: BC weights load into the **learner**, offline critic
   warm-up is **mandatory**, temperature/target-entropy tamed (§2).
6. **Buffer capacities fixed** (hilrl defaults of 10k would silently truncate 54% of the
   demos), **all** algo knobs ported verbatim, discount/horizon math corrected (§4.7).
7. **Reward veto redesigned** as hold-before-stream (pending-success), since the hilrl
   buffer has no edit API (§5).
8. **Gripper channel gets its own mux/gate** (§3.8) — it was the one remaining
   dual-writer.
9. **Gateway threading model + master clock specified and gated** (§4.1b/4.1c) — the
   exact single-thread precedent (`policy_leader_node`) measurably failed at ~10 Hz.
10. **Raw full-res session recorder** added (§4.8) — the classifier-hardening loop was
    otherwise impossible.

---

## 0. URGENT PRE-WORK (do before anything else)

**A. Rescue the HIL-SERL prep artifacts from Trash (R09 §0).** The reward classifier
checkpoint, offline RL buffer, URDF, FK code, and the dry-run-validated train config exist
ONLY in `~/.local/share/Trash/files/Put_right_banana_in_the_pot-20260707T103848Z-3-001/`
(subdirs `hilserl/` and `hf_upload/models/banana_in_pot_hilserl/`). Never published to HF.
One trash-empty away from permanent loss.

```bash
mkdir -p /home/theo_lab/intervention_learning/real_hil_rl/artifacts
cp -a ~/.local/share/Trash/files/Put_right_banana_in_the_pot-20260707T103848Z-3-001/hilserl \
      /home/theo_lab/intervention_learning/real_hil_rl/artifacts/
cp -a ~/.local/share/Trash/files/Put_right_banana_in_the_pot-20260707T103848Z-3-001/hf_upload \
      /home/theo_lab/intervention_learning/real_hil_rl/artifacts/
# then: sha256sum manifest; (USER DECISION #5) push curated copy to HF Bigenlight/banana_in_pot_hilserl
```
Large binaries (54 MB buffer, 29 MB classifier) git-ignored; `fetch_artifacts.sh` +
checksum manifest committed instead (and the HF upload finally done).

**B. Verify the TARGET robot PC's ROS distro + Python (new, blocking).** The dev box is
**Jazzy/py3.12** despite the branch name `feat/gello-ur7e-humble-22.04`. The robot PC may
genuinely be Humble/py3.10 (the branch name suggests the user expects it somewhere). Run
`printenv ROS_DISTRO; python3 --version` on the robot PC and record the answer in
CONTRACTS.md before M0 completes. The architecture (§4.1) is designed to be correct under
**either** answer, but the env-setup docs must state reality, not fiction.

**C. gello_software submodule facts (verified):** local checkout at
`/home/theo_lab/gello_software`, branch `feat/gello-ur7e-humble-22.04`, in sync with
pushed fork `git@github.com:Bigenlight/gello_software.git`. Sibling repo
`banana-in-pot-experiments` already wires this exact submodule spec — copy it.

---

## 1. Goal & scope

**Goal (v0):** A working real-world HIL-SERL loop on UR7e:
1. A base policy drives the arm autonomously on the banana-in-pot task.
2. The operator can take over at any moment via the passive GELLO leader arm with
   **zero-jerk (bumpless) handover in BOTH directions** (take-over and hand-back).
3. Every stored transition carries an `is_intervention` flag and the **executed** action;
   intervention transitions are routed into both the online and demo/offline RLPD buffers
   (HIL-SERL core mechanic); a SAC/RLPD learner improves the policy online.
4. Reward from the pretrained banana success classifier (+ proprio AND-gate), sparse
   terminal-only.
5. A minimal UI for take-over / return / episode labeling / status.

**Non-goals for v0:** residual-RL on a frozen chunked base (§2, deferred); automatic
intervention detection from GELLO motion; RaC 2-way intervention labels (schema leaves
room); learned gripper force (gripper stays 3-class discrete); orientation dims in the RL
action (§3.7 defines the 7D upgrade path); web dashboard (PyQt5 only); multi-task.

---

## 2. Central design decision: base policy integration

### The options

**(A) Frozen chunked base policy (ACT / Diffusion / FM-joint) + residual RL.**
Best pretrained artifact: `Bigenlight/flow_matching_banana_in_pot_joint` (poseMAE
0.0735 rad @70k, R08). But all three are chunked, absolute-joint-target,
high-res-image policies; the entire HIL-SERL/RLPD machinery assumes a single-step
reactive Gaussian actor on bounded EE-deltas at 128×128. Wiring a chunked base under a
residual head needs action-space conversion per tick, dual-resolution vision, a fusion
point SAC doesn't have, and chunk-queue flushing at every intervention boundary (R08 §4,
R10 #3747 stale-chunk bug class). High effort, high risk, zero scaffolding. **Not v0.**

**(B) RLPD-SAC from scratch, seeded by the banana demos (faithful HIL-SERL).**
What the prep track validated to the actor-wait gate (R09): offline buffer
`theo/banana_in_pot_rl` (51 eps, 21 524 transitions, 4D EE-delta actions, 128×128),
reward classifier (99.49 % val acc), SAC config `train_hilserl_ur7e.json`. Downside: for
the first ~30–60 min the "base policy" is a near-random actor — heavy intervention load.
Normal HIL-SERL, but not the user's stated mental model of "a banana-trained base policy
drives."

**(B+) — RECOMMENDED: B plus BC warm-start of the SAME SAC actor.**
Behavior-clone the exact `GaussianActorNetwork` (resnet10, 128×128, 3D-continuous +
discrete-gripper head) on the offline buffer (MSE/NLL continuous head + CE gripper head),
then run standard RLPD online from that init. Single consistent action space, no chunking,
no residual machinery. RLPD has no BC loss (R02) — this is weight-init only, isolated in
`scripts/bc_warmstart.py`.

### B+ hardening (review-mandated — B+ silently degrades to B without ALL three)

1. **The BC weights load into the LEARNER, not the actor.** The learner owns the
   canonical policy and pushes weights to the actor every `push_freq`; a BC init loaded
   only actor-side is overwritten by the learner's random init within seconds.
   `run/learner.py` (our thin main) loads the BC checkpoint into
   `build_policy_and_algorithm`'s actor **before** training starts. M2 verify asserts
   the first pushed weight blob == BC weights (hash check).
2. **Offline critic warm-up is MANDATORY, not optional.** With a random critic, the first
   actor updates (`α·log π − Q`) are noise gradients that destroy the BC actor — RLPD has
   no BC anchor. Before any online actor update, run RLPD-style `pretrain_steps`
   critic-only updates on the offline buffer with the actor frozen (small hilrl addition:
   a `critic_pretrain_steps` config + actor-update mask; changed in mujoco_hil_rl so sim
   and real share it). Gate: Q-values on demo (s,a) pairs are finite, positive-trending,
   non-divergent before actor updates unlock.
3. **Tame the temperature.** `temperature_init=0.01` is right, but hilrl's
   `target_entropy=None` resolves to `−action_dim/2` and autotune will crank α back up,
   re-injecting exploration that erodes the BC init. Set an explicit small-magnitude
   `target_entropy` (start: −3·action_dim, i.e. strongly exploitation-biased) and/or cap
   α for the first N updates; expose both in the config. Watch α and policy-vs-BC KL in
   wandb during M7.

### Recommendation

**B+ as build target; plain B as the zero-extra-work fallback (skip the warm-start
script + critic pretrain); A explicitly out of v0.** FM/ACT/Diffusion checkpoints remain
useful as offline baselines and optional joint-space demo-collection autopilot via
`policy_leader_node`, but never enter the SAC loop.

> **USER DECISION #1:** B+ (recommended) vs B vs A (deferred). B+ ≻ B costs ~1 script +
> 1 offline run + 1 small hilrl feature; A costs weeks.

---

## 3. Action space & the bumpless handover (the crux)

### 3.1 The single unified action space — and the executed-action storage rule

Everything — policy output, human intervention, replay buffer, offline demos — lives in
**one action space**: per-tick base-frame TCP delta normalized by `step_size = 0.05 m`,
plus a discrete gripper class:

```
action = [dx, dy, dz, g]           # float32(4,)
dx,dy,dz ∈ [-1,1] (tanh)           # meters = a * 0.05
g ∈ {0=close, 1=stay, 2=open}      # DISCRETE_DIMENSION_INDEX = -1
control tick = 30 Hz               # camera-frame master clock (§4.1c)
```

Non-negotiable consistency constraints (R09 §1.2, §1.4):

- **(a) `step_size` stays exactly 0.05 m** — offline actions are `FK-delta ÷ 0.05`.
  (See §3.2 for why this is only half the story, and USER DECISION #11 for the
  renormalization alternative.)
- **(b) RL tick stays 30 Hz** — offline deltas are per-1/30 s frames.
- **(c) STORED ACTION = EXECUTED ACTION, FOR EVERY STEP.** ★ v2 change, the single most
  important correction. The gateway computes, every tick, the FK-achieved delta between
  the joint states of consecutive *served observations*:
  `a_exec_k = [(FK(q_obs_{k+1}) − FK(q_obs_k))/0.05, gripper_class]` using the validated
  placo-free FK (`artifacts/hilserl/joint_to_ee.py`, sub-mm at rest) — the exact recipe
  the offline buffer was built with. This is stored for **policy steps and intervention
  steps alike**. Rationale (three independent reviewer findings):
  - Storing the *commanded* policy action while the plant executes a OneEuro-filtered,
    slew-clamped, governor-limited version breaks the Bellman equation: the critic would
    learn `Q(s, a_cmd)` against targets produced by `a_exec ≠ a_cmd`.
  - It also splits the buffers into two action semantics (demos + interventions in
    achieved-delta space, policy steps in commanded space) under symmetric 50/50 mixing.
  - Executed-action storage additionally makes variable step timing self-consistent: if
    the actor misses a frame, the stored delta is still exactly the delta between the two
    obs it brackets.
  This deviates from textbook HIL-SERL (`stored = policy_action if not intervention`) —
  deliberately: the textbook plant has no asymmetric clamp chain between command and
  execution. SERL/HIL-SERL's own principle is "store the action applied to the env"; on
  this plant, the achieved delta IS that action. `hilrl.intervention.routing` is still
  reused; the gateway simply supplies `executed_action` for both branches, so routing
  collapses to "always the achieved action."
- **(d) Observation:** `observation.state` float32(7,) = UR q1..q6 + grip_pos (raw
  joints, matches buffer + classifier convention); `observation.images.cam1/cam2` =
  full-frame resize to 128×128, no crop, resize op/interp pinned in CONTRACTS.md.
- **(e) STEP-VALIDITY MASKING.** ★ v2. Ticks during `HANDOVER_TO_HUMAN` (engage-gate
  retries can spin for seconds), `HANDBACK_TO_POLICY`, `PAUSED`, `FAULT`, the reset
  glide, and the pending-success hold (§5) are flagged `step_valid=false` in the ZMQ REP.
  The actor **drops invalid steps entirely** — not appended to `episode_transitions`, not
  counted toward TimeLimit. Otherwise handover retries fill the buffer with
  `(s, a, r=0, s'≈s)` null-effect tuples that teach the critic "actions do nothing."
  Boundary rule: the in-flight step at a POLICY→HANDOVER flip is discarded; storage
  resumes at the first ENGAGED tick with `is_intervention=true`. The obs discontinuity
  across the gap is negligible because the robot holds pose while paused.

### 3.2 One speed ceiling, not three (new section — review finding)

Today three unrelated mechanisms bound motion, and they are wildly mismatched:

| Path | Mechanism | Effective ceiling |
|---|---|---|
| Policy action semantics | `a=±1` × 0.05 m @30 Hz | **1.5 m/s** commanded |
| Autonomous execution | bridge joint passthrough slew `max_step_rad=0.0025` @250 Hz | **0.625 rad/s**/joint |
| Human intervention | `EefDeltaController` governor `v_max=0.08` | **0.08 m/s** TCP |
| Demo data | measured | peak **0.3–0.45 m/s** (|a|≲0.3) |

Consequences if unmanaged: early SAC saturates toward ±1 (a region demos never occupy and
the plant can never execute), and USER DECISION #6 (raise `v_max`) touches only the human
path. Resolution, in order:

1. **Executed-action storage (§3.1c) makes the DATA consistent regardless** — a saturated
   command that the plant clamps is stored as the small delta that actually happened.
   This defuses the correctness problem.
2. **Gateway-side policy speed governor:** clamp the commanded per-tick TCP delta to
   `v_max_policy/30` before IK (`v_max_policy` a first-class config, default = the tuned
   human-path `v_max` so both paths share ONE ceiling). Ramp both together during M6.
3. **Telemetry gate:** the gateway logs commanded-vs-executed gap per tick; M6.5's
   acceptance gate includes `p95 gap` small and stable. A large persistent gap means the
   policy lives in a saturation regime → revisit USER DECISION #11 (renormalize
   `step_size` to ≈ `v_max_policy/30` in the demo converter so `[-1,1]` maps onto the
   physically reachable envelope; mechanical change confined to
   `convert_offline_buffer.py` + config, but it re-normalizes the demo actions, so decide
   before long online runs, not after).
4. Keep the bridge slew clamp untouched as the independent 250 Hz safety layer beneath.

### 3.3 How the robot is actually driven — reuse the gello bridge, add a mux

The proven safety/actuation stack stays untouched inside the `gello_software` submodule:
`gello_ur_bridge` (250 Hz, OneEuro filter, slew clamp, staleness watchdog),
`gello_move_to_start`, gripper bridge, and the **EEF-delta clutch** (`EefDeltaController`
— anchor/latch/governor/gated IK, 207 passing tests, zero-jump proven <1e-9 rad; R06).
Bridge runs with `control_mode:=eef`.

**Joint mux (unchanged from v1):** launch `gello_publisher_node` with topic remap
`/gello/joint_states → /gello/joint_states_human`; the new `hil_gateway_node` is the
**sole** publisher of `/gello/joint_states`, selecting between the POLICY source
(synthesized joint targets) and the HUMAN source (passthrough, only while the bridge is
EEF-ENGAGED so it always feeds the clutch, never raw absolute mirroring). This also
dissolves the mux-vs-`gello_move_to_start` bootstrap deadlock gello's own plan feared:
the gateway publishes from boot.

**Autonomous (policy) drive path — now with mandatory branch-locked IK.** ★ v2. The
bridge in eef mode is a joint passthrough when not ENGAGED (verified:
`command_pipeline` skips the clutch stage), so the gateway synthesizes a leader:

1. Actor emits `action(4,)` per camera frame over ZMQ.
2. Gateway: `p_target = FK(q_cmd_last) + clamp(a_xyz·0.05, v_max_policy/30)`
   (orientation held at the POLICY-source anchor orientation), then **branch-locked IK**:
   - `ur_kin.ik_analytic` returns up to 8 branches; consecutive-tick branch flips cause
     violent whole-arm reconfiguration. This is exactly what the clutch's ~45-line
     `_ik_branchlock` (branch0 filter, `wrapped_nearest` re-anchor, weighted-norm argmin,
     elbow/wrist merge handling, eef_delta.py:250-295) exists to prevent. **v1 wrongly
     declined to reuse it "for simplicity"; v2 makes it mandatory:** `realhil.kinematics`
     wraps the same `ur_kin` helpers with a persisted `branch0` selected from live joints
     at every POLICY-source (re)seed, nearest-solution matching, and joint-limit
     filtering. If factoring the logic out of `EefDeltaController` proves awkward, the
     fallback is to instantiate an `EefDeltaController` inside the gateway purely as an
     IK oracle (engage it against a synthetic leader) — but do NOT ship raw
     multi-solution IK streaming. M4 gains an IK-branch-continuity test (§8 M4).
3. Per-joint step clamp, then publish on `/gello/joint_states`. The gateway's 30 Hz timer
   **re-publishes the held target between actor steps** so the bridge staleness watchdog
   stays fed; a slow actor therefore holds the arm rather than starving the bridge.
4. Bridge filters + slew-clamps at 250 Hz downstream (independent second safety layer).
5. Gripper class → gated gripper channel (§3.8) with deploy hysteresis.
6. Safety clamps at the gateway, mirroring `policy_leader_node` (R07): per-joint dataset
   envelope ×1.2 OOD clip, max-deviation-from-live-pose clamp (0.5 rad), EE workspace box
   (`end_effector_bounds`), fail-silent on ZMQ death → bridge staleness watchdog halts
   the arm within 0.5 s.

**Honesty note (review-mandated):** the zero-jump guarantee and the 207-test suite cover
the **human clutch path only**. The autonomous path (FK → branch-locked IK → clamp) is
**net-new code** and inherits nothing by association; it earns trust through the M4 IK
tests and the M6 hardware ladder.

### 3.4 Take-over (bumpless by construction) — the state machine

Owner: `hil_gateway_node`. States: `POLICY → HANDOVER_TO_HUMAN → HUMAN →
HANDBACK_TO_POLICY → POLICY`, plus `PAUSED`/`FAULT`. On **TAKE OVER** (UI button):

1. `~/pause` on the bridge (immediate; robot holds). Gateway flags `step_valid=false`;
   the actor keeps polling for obs but drops every step (§3.1e).
2. Mux switch: HUMAN source feeds `/gello/joint_states` (raw GELLO @30 Hz) into the
   bridge's dedicated EEF leader filter bank.
3. `~/eef_engage`. Bridge runs gates G1–G9 (fresh leader, chains agree ≤0.02 rad, leader
   quasi-still, filter settled, IK self-test, non-singular, keepout). On success it
   snapshots `T_r_anchor = FK(last_published_cmd)` and `T_g_anchor = FK(filtered GELLO)`
   and enters ENGAGED: the robot moves by **GELLO's delta since engage**, composed onto
   the robot's own pose — the user's "3D pen". Zero jump is proven by the controller's
   test suite (verified: engage gate compares robot-command-chain vs robot-actual, NOT
   GELLO-vs-robot, so the delta starts at exactly zero regardless of where GELLO is;
   fail-closed on any refusal). On gate failure the gateway retries at 5 Hz and the UI
   shows the live reject reason ("hold GELLO still…"); the robot never moves during a
   failed engage.
4. Gateway flips `intervening=true` + `step_valid=true`; the actor's intervention wrapper
   starts routing (§4.5). Ground truth for the flag is the bridge's own
   `~/eef/state == "ENGAGED"`, not the UI click.

UX cost: hold GELLO roughly still for a fraction of a second at takeover (G5/G6). The UI
makes it visible.

### 3.5 Hand-back (equally dangerous — R10 #3747)

On **RETURN TO POLICY**:
1. `~/eef_disengage` (ungated, immediate → bridge paused, robot holds, anchor discarded).
2. Mux to POLICY source; gateway seeds its synthetic leader with the robot's **current
   actual joints** (fresh `/joint_states` read), re-seeds `branch0` (§3.3) and
   `q_cmd_last`/FK reference from live joints, and publishes that held pose.
3. `~/resume` — the alignment gate (`resume_align_tol=0.08` in config; **note the code
   default is 0.05 — M4 must assert the eef config layer actually loads**, else handback
   margins silently halve) passes trivially because the synthetic leader equals the robot
   pose by construction.
4. **Stale-state discipline** (#3747 lesson): before the first post-handback policy
   action, the gateway forces a fresh observation round-trip and the actor discards any
   in-flight inference. No queued or pre-intervention action may ever execute.
5. **Soft-start awareness** (★ v2): the bridge re-runs its soft-start ramp
   (15 %→100 % of the slew clamp over `soft_start_s=0.7 s`) after **every** resume, so
   the first ~0.7 s of post-handback policy motion is attenuated. With executed-action
   storage (§3.1c) this data remains *consistent* (small achieved deltas are stored as
   such), so we accept it for v0 rather than mask ~21 valid-but-attenuated steps per
   handback. Logged so M7 can revisit.

### 3.6 Joint-delta mode

There is **no joint-delta controller in gello_software** (R06 — joint mode is absolute
mirroring + alignment gates; the user's premise was half right). **Do not build one for
v0.** EEF-delta is already implemented and tested, is HIL-SERL's recommended learnable
action space, and is what the offline buffer encodes. Joint-space absolute teleop remains
a manual recovery/repositioning tool outside RL episodes. A `JointDeltaController` (same
clutch structure) is specced as a v1 fallback for singularity-heavy regions only.

### 3.7 The rotation gap (flagged, decided by user)

The RL action space has no orientation dims, but a human intervening through the clutch
CAN rotate the wrist (rotation applied at unit gain; `rot_scale` is hard-rejected by the
controller — cannot be disabled without touching gello code). Recorded 4D actions cannot
represent that rotation.
- **v0:** accept; instruct primarily-translational interventions; policy-commanded
  orientation is "hold current", so post-intervention the policy keeps whatever
  orientation the human left. Log per-tick rotation delta during interventions; escalate
  if p95 is non-trivial.
- **v1 upgrade path (designed now):** `[dx,dy,dz, wx,wy,wz, g]` (axis-angle rot
  delta/tick), rebuild the offline buffer with rotation deltas from the same FK (build
  script + 6D-rot utilities exist, R08 §2c). Mechanical but touches
  buffer/config/network dims — its own milestone if chosen.

> **USER DECISION #2:** 4D for v0 (recommended — reuses validated buffer/config verbatim)
> vs 7D now (rebuild buffer before any online run).

### 3.8 Gripper channel mux/gate (new — review finding)

The joint mux does not cover the gripper: it is a separate topic
(`/gripper/gripper_client/target_gripper_width_percent`), and the GELLO lever moves the
real gripper **even while disengaged** (R06 §3.4 quirk). That is the same dual-writer
hazard the joint mux solves, and it makes the recorded gripper class ambiguous as to
source. ★ v2 fix: remap the gello gripper bridge's output to
`/gripper/.../target_gripper_width_percent_human`; the gateway is the sole publisher of
the real topic, forwarding the human channel only in HUMAN(ENGAGED) state and its own
policy gripper commands only in POLICY state. Launch-file remap only — no gello code
changes. This supersedes v1's "accept the quirk" lean (old USER DECISION #7 → now
recommended GATE, see #8).

---

## 4. System architecture

### 4.1 Process topology

```
┌─ GPU workstation (py3.12, torch) ───────────────────────────┐
│ LEARNER  real_hil_rl/run/learner.py (thin main, hilrl core) │
│   online buf + offline buf (demos.pt) + OnlineOfflineMixer  │
│   BC-init load, critic pretrain, SAC/RLPD, ckpt, wandb      │
└──────────────▲ gRPC (hilrl.transport, 2MB chunks) ──────────┘
               │ transitions/interactions ↑, weights ↓
┌─ Robot PC — actor process (torch) ──────────────────────────┐
│ ACTOR    real_hil_rl/run/actor.py  (FORK of hilrl actor)    │
│   UR7eGatewayEnv (gym.Env over ZMQ) → obs_to_batch          │
│   GaussianActor inference per frame, reward classifier,     │
│   GatewayInterventionWrapper, TimeLimit, pending-success    │
└──────────────▲ ZMQ localhost (REQ/REP + PUB status) ────────┘
               │ step(action) → {obs, executed_action, flags…}
┌─ Robot PC — gateway process (rclpy, ROS 2 <distro TBD §0B>) ┐
│ HIL_GATEWAY_NODE (new, real_hil_rl/ros2/)                   │
│   • sole publisher /gello/joint_states (joint MUX)          │
│   • sole publisher gripper target topic (gripper MUX §3.8)  │
│   • policy-leader synthesis: EE-delta → branch-locked IK    │
│   • arbiter state machine + bridge service calls            │
│   • obs cache (per-sensor freshness stamps) + ZMQ server    │
│   • safety clamps (envelope, deviation, EE box, v_max_policy│
│ HIL_UI (PyQt5, extends gello GUI family)                    │
│ SESSION RECORDER (rosbag: full-res cams + joints + events)  │
├─ unchanged gello_software stack (submodule) ────────────────┤
│ gello_publisher_node → /gello/joint_states_human (REMAP)    │
│ gello gripper bridge → …_human (REMAP)                      │
│ gello_ur_bridge (control_mode:=eef) → 250 Hz commands       │
│ gello_move_to_start, ur_robot_driver                        │
└─────────────────────────────────────────────────────────────┘
```

**(a) Why two processes on the robot PC — the honest rationale.** ★ v2. The v1 plan
justified the ZMQ wall with a py3.10-vs-py3.12 interpreter split. **That premise is false
on the dev box** (Jazzy/py3.12 throughout — rclpy and torch can share one interpreter
here). The split is retained anyway, for reasons that hold under any interpreter answer:
1. **Isolation:** GPU inference stalls, JPEG decode, and Python GC in the actor must
   never add jitter to the DDS executor that feeds the 250 Hz bridge chain; a crash in
   torch-land must leave the gateway publishing a held pose (fail-safe), not kill the
   ROS graph.
2. **Portability:** if the robot PC turns out to be Humble/py3.10 (§0B), the boundary
   becomes load-bearing with zero redesign. Gateway code therefore sticks to
   py3.10-compatible syntax and depends only on rclpy/numpy/pyzmq + submodule
   pure-python modules (`ur_kin`, `eef_delta`, FK).
3. **Precedent:** the ZMQ split is the proven `gello_policy` pattern (R07) and the
   pre-designed HIL-SERL boundary in `DEPLOY_REPO_DECISION.md` §5.
Corollary benefits of the interpreter reality: on a same-interpreter box,
`replay_gate_check.py` and the M4 tests can import gateway + `EefDeltaController` +
hilrl in one process — much simpler test harnesses than v1 assumed.

**(b) Gateway threading model (now specified, was fatal-if-unspecified).** ★ v2. The
exact precedent (`policy_leader_node`) blocked its single rclpy thread in ZMQ round-trips
and measurably degraded to ~10 Hz (R07:89-92,164). Mandated model:
- rclpy `MultiThreadedExecutor`; the 30 Hz publish timer in its own
  `MutuallyExclusiveCallbackGroup`; subscriptions (joints, cams, eef/state) in a
  `ReentrantCallbackGroup`.
- The **ZMQ REP server runs in a dedicated OS thread outside the executor**, servicing
  requests against an **atomic obs snapshot** (immutable dict swapped under a lock by
  the subscription callbacks; the REP handler never touches rclpy).
- Service calls to the bridge (pause/engage/…) run in the arbiter's own thread via async
  futures — never block the timer or the REP thread.
- **M4 acceptance gate: sustained 30 Hz REP service under full concurrent load** (both
  cams streaming, mux active, arbiter cycling) for ≥5 min with p99 REP latency < 20 ms.
  M3's actor-side jitter measurement alone is the easy half and does not count.

**(c) Master clock (now defined, was three uncoupled 30 Hz clocks).** ★ v2. **The cam1
frame stream is the master clock.** Contract (frozen in CONTRACTS.md):
- Each REP carries `frame_id` (cam1 seq) + per-sensor capture stamps. The actor's next
  REQ is answered only with an obs whose `frame_id` is **new**; the gateway parks the REQ
  (bounded ≤40 ms) until the next frame lands.
- The gateway applies **exactly one actor action per served frame**; between actor steps
  the 30 Hz timer re-publishes the held target (feeds the bridge watchdog, adds no
  motion).
- If the actor misses frames (slow inference), the robot holds; the eventually-stored
  transition brackets the actual obs pair, and §3.1c's executed action keeps it
  consistent. Sustained actor rate < 28 Hz is an M3/M6 red flag, not silent degradation:
  both sides log achieved rate.
- **Per-sensor freshness guard** (★ v2, frozen-camera hazard R07:127): the gateway
  refuses to serve an obs whose cam1/cam2/joint stamps disagree by >50 ms or are older
  than 100 ms → `step_valid=false` + FAULT after N consecutive, rather than feeding a
  frozen-but-fresh-looking image to the policy.

### 4.2 What is reused from where (reuse ledger — corrected)

| Layer | Source | Mode |
|---|---|---|
| SAC/RLPD algo, networks, buffer, mixer, trainer, ckpt, gRPC transport, routing, normalizer, types | `mujoco_hil_rl` (`hilrl`, path dep) | **as-is** (~2800 LOC, R05) |
| learner run-loop incl. intervention→both-buffers routing | `hilrl.run.learner` | as-is + wire checkpoint **resume** + `critic_pretrain_steps` (both changed in mujoco_hil_rl so sim/real share) |
| actor run-loop | `hilrl.run.actor` | **FORK (~500 LOC copy+edit)** ★ v2 — it hard-imports `hilrl.sim` (mujoco/gym_hil) at module top and calls the sim device factory; it cannot be a thin main. v1's §4.2/§4.3 contradiction resolved: budget a fork. |
| intervention info contract + `action_to_store` | `hilrl.intervention.routing` | as-is (gateway supplies executed_action for both branches, §3.1c) |
| `GatewayInterventionWrapper` | — | **new code** ★ v2 (v1 overstated this as a `_resolve_action` subclass; the who-drives decision happens robot-side and arrives in the step return, so this is a new thin wrapper reading `is_intervention`/`executed_action` off the REP) |
| Bumpless clutch, IK helpers, gates, services, `~/eef/state` | gello submodule `ur_gello_bringup` | **as-is, zero code changes** — launch remaps only |
| `_ik_branchlock` logic / `ur_kin` branch helpers | gello submodule | imported/factored for the gateway's policy-path IK (§3.3) |
| `EefDeltaController` + `eef_replay.py` | gello submodule | offline pre-validation of action streams (`replay_gate_check.py`) |
| policy-leader pattern, ZMQ split, safety clamps, fail-silent | `gello_policy` | pattern template |
| Offline buffer, reward classifier, URDF, FK, train config | rescued `artifacts/hilserl/` | as-is (+ converter to demos.pt) |
| PyQt5 GUI base, `_TriggerServiceButton`, `write_label()` | gello GUI family | extend |
| lerobot | pip dep, py3.12 env | **only** in `scripts/` (dataset conversion) + classifier loading |

**hilrl packaging fix (★ v2):** `mujoco>=3.1`, `gym-hil`, `pygame`, `hidapi`, `pynput`
move from hard deps to a `[sim]` extra in `mujoco_hil_rl/pyproject.toml`, so the robot
actor env installs hilrl without simulator/teleop baggage. Cheap; sim workflows add
`[sim]`.

### 4.3 real_hil_rl/ directory layout

```
real_hil_rl/
├── README.md, CONTRACTS.md          # frozen contracts: action space, wire schema, clocks, robot-PC env facts
├── pyproject.toml                   # pkg "realhil": deps hilrl (path), torch, pyzmq;
│                                    # extras: [lerobot] scripts, [dev] pytest
├── artifacts/                       # rescued bundle (git-ignored payloads + manifest.sha256)
├── configs/
│   └── train_banana_ur7e.json      # hilrl-schema; FULL port incl. capacities (§4.7)
├── src/realhil/
│   ├── config.py                    # extends hilrl config: RobotCfg, GatewayCfg, CameraCfg, ArbiterCfg, v_max_policy
│   ├── kinematics.py                # FK (port of joint_to_ee.py) + branch-locked IK wrapper (§3.3)
│   ├── env/
│   │   ├── gateway_client.py        # ZMQ client, wire schema, staleness guard, frame_id pacing
│   │   ├── ur7e_env.py              # gym.Env: step()=ZMQ roundtrip; reset()=gateway protocol
│   │   ├── obs.py                   # obs_to_batch (copy _image_to_chw_float verbatim), 128×128 resize
│   │   └── wrappers.py              # GatewayInterventionWrapper, RewardClassifierWrapper (pending-success §5), TimeLimit
│   ├── reward/classifier.py         # loads rescued checkpoint
│   └── run/{actor.py, learner.py}   # actor = FORK of hilrl actor; learner = thin main + BC-init/critic-pretrain
├── ros2/                            # rclpy scripts, py3.10-compatible syntax (§4.1a)
│   ├── hil_gateway_node.py          # muxes + arbiter + ZMQ server + policy leader + clamps (threading per §4.1b)
│   ├── hil_ui_node.py               # PyQt5 panel
│   ├── session_recorder.py          # rosbag: full-res cams, joints, events, gateway state (§4.8)
│   ├── mock_bridge_node.py          # fake bridge (services+state) for robot-free tests
│   └── launch/hil_bringup.launch.py # remaps: gello_publisher → _human, gripper bridge → _human
├── scripts/
│   ├── rescue_artifacts.sh / fetch_artifacts.sh
│   ├── convert_offline_buffer.py    # LeRobot v3 → demos.pt schema v1 (optional step_size renorm, #11)
│   ├── validate_demos.py            # gate incl. capacity asserts (§4.7)
│   ├── bc_warmstart.py              # B+: BC-pretrain GaussianActor on demos.pt
│   ├── replay_gate_check.py         # action streams through EefDeltaController offline
│   └── eval_policy.py
└── tests/                           # pytest, zero hardware: fake gateway, scripted schedules
```

Submodule: `git submodule add -b feat/gello-ur7e-humble-22.04
git@github.com:Bigenlight/gello_software.git gello_software` at intervention_learning
root (matching sibling repo's `.gitmodules`). HIL code never goes inside it.

### 4.4 ZMQ wire contract (freeze in M0 CONTRACTS.md)

```
REQ step:  {cmd:"step", action: float32[4], seq:int, t_client:float}
REP:       {obs:{state: float32[7], cam1_jpeg: bytes, cam2_jpeg: bytes,
                 frame_id:int, t_cam1:float, t_cam2:float, t_joints:float},
            step_valid: bool,                     # §3.1e masking
            intervening: bool,
            executed_action: float32[4]|null,     # FK-achieved delta of the last obs pair — ALWAYS present when step_valid
            gateway_state: "POLICY|HUMAN|HANDOVER|HANDBACK|PAUSED|FAULT",
            eef_state: {...~/eef/state json...},
            events: {success:bool, failure:bool, rerecord:bool, take_over:bool,
                     return:bool, fp_veto:bool},
            seq:int}
REQ reset: {cmd:"reset"} → gateway reset protocol (§4.6), returns first obs
PUB status: 5 Hz gateway state (actor-side logging; UI is ROS-side)
```
JPEG decode + 128×128 resize actor-side, full-frame no-crop recipe, resize op/interp
pinned (byte-parity discipline from R07). Serialization (msgpack vs struct) decided in
M0.

### 4.5 Intervention data flow (HIL-SERL mechanic, end to end)

1. Bridge ENGAGED → gateway sets `intervening=true`; every tick it computes
   `executed_action` per §3.1c (it computes this in POLICY state too — same code path).
2. Actor's `GatewayInterventionWrapper` writes the hilrl info contract:
   `info["is_intervention"]=True`, `info["teleop_action"]=executed_action`; for policy
   steps it overrides the stored action with `executed_action` as well (§3.1c).
3. `hilrl.intervention.routing.action_to_store` picks the stored action; actor streams
   transitions to the learner over gRPC.
4. `hilrl.run.learner.process_transitions` routes intervention transitions into **both**
   online and offline buffers (verified implemented, zero changes).
5. Episode events (SUCCESS/FAILURE/RERECORD/FP-VETO) come from UI buttons → gateway →
   events dict → `TeleopEvents` mapping (hilrl types reused).

### 4.6 Episode reset protocol + FAULT disposition

`reset()` → gateway: pause bridge → mux to POLICY source publishing a slow glide to
`fixed_reset_joint_positions` (bridge slew clamp bounds speed; alternatively
`~/resume_chase` gated glide) → open gripper → operator confirms scene reset in UI →
resume → return first obs. All glide ticks are `step_valid=false`. `control_time_s=20`
(600 steps), `terminate_on_success=true`.

**FAULT mid-episode disposition (★ v2, was unspecified):** on ZMQ death, disengage
storm, watchdog halt, or freshness FAULT, the in-flight episode is **discarded whole** —
the actor buffers episode transitions locally and only streams them at episode end
(SUCCESS/FAILURE/TIMEOUT label attached), so a FAULTed episode never partially poisons
the buffer. (hilrl's actor already batches per-episode; the fork keeps that.) The UI
shows "episode discarded (FAULT)" and the reset protocol runs.

### 4.7 Algorithm config — full port + corrected capacities & horizon (★ v2)

The config port is **every knob verbatim from the prep `train_hilserl_ur7e.json`**, not a
subset. Explicit checklist (M1 gate):

- `num_critics=2` (HIL-SERL-faithful; safe because hilrl's critic LayerNorm is
  unconditional after every hidden layer — verified), `num_subsample_critics=2` (sparse-
  reward guidance, R02 §6), `utd_ratio=2`, `online_ratio=0.5` (≡ RLPD 50/50 symmetric
  sampling — verified in mixer), `temperature_init=0.01`.
- `use_backup_entropy`: **port the prep config's value verbatim; if the prep config is
  silent, set `False`** (RLPD-pixels uses False, R02 §3; this is a pixel task). Do NOT
  inherit the hilrl dataclass default (True) silently.
- `target_entropy`: explicit value per §2.3, not the `None`→`−dim/2` default.
- **`offline_buffer_capacity`: ≥ 60 000** (hilrl default 10 000 would silently truncate
  ~54 % of the 21 524 demo transitions, then interventions evict more — a data-loss bug,
  not tuning). **`online_buffer_capacity`: ≥ 100 000** (30 Hz ≈ 54 k steps per 30-min
  session). `validate_demos.py` asserts `capacity > len(demos) + headroom`. M1 records
  the resulting RAM footprint (~200 KB/transition with dual 128×128 obs pairs → budget
  accordingly; flag if learner box < 48 GB).
- **Discount/horizon (USER DECISION #3):** `γ=0.99` gives a 100-step ≈ 3.3 s effective
  horizon at 30 Hz, vs 600-step episodes with a single terminal sparse reward
  (`0.99^600 ≈ 0.002` — invisible from episode start). Demo/intervention bootstrapping
  partially rescues this, but early-episode learning signal is near zero.
  **Recommended: `γ=0.997`** (~330-step horizon, covers the ~10–20 s task). Tension:
  higher γ raises overestimation pressure on 2 critics — mitigated by the LayerNorm'd
  critic (present); M7 watches Q-divergence and falls back to shorter episodes
  (`control_time_s=10`) if it bites. This is an explicit M1 decision gate, not a copied
  constant.

Truncation handling verified correct in hilrl (`done = terminated` only; TD target
bootstraps past timeouts) — no change needed.

### 4.8 Raw session recorder (★ v2, new)

The RL buffer keeps only lossy 128×128 crops — useless for classifier hardening or
offline reward relabeling. `session_recorder.py` records, in parallel with every session:
full-res `/cam{1,2}/.../compressed`, `/joint_states`, `/gello/joint_states*`, gripper
topics, gateway state transitions, and event stamps, to a per-session rosbag. This is the
safety net that makes M6.7 (fine-tune classifier on real failures) and FP forensics
possible. Disk budget ~2 GB per 30-min session at 720p30 MJPEG ×2 — acceptable; rotate.

---

## 5. Perception & reward

- **Cameras:** the two RealSense (D435 cam1, D435iF cam2) at 1280×720@30 exactly as in
  the demo rig — same serials, mounts, topics. **Do not change camera placement** (both
  buffer and classifier were trained on these exact viewpoints; camera domain shift is
  the #1 silent killer). 128×128 full-frame resize, no crop.
  `freeze_vision_encoder=true` initially (matches prep config); revisit only if
  live-vs-recorded domain gap appears (checked early via M6.6 live classifier sanity).
- **Reward is terminal-sparse, and ONLY terminal-sparse (★ v2 clarified):** reward = 0
  on every step except a single `success` **event** step with reward = 1 and
  `terminate_on_success`. The `RewardClassifierWrapper` emits a success *event* when the
  gate fires — never a per-step dense `+1` while the predicate holds (a dense classifier
  reward would change the RL objective and amplify FPs).
- **Classifier:** rescued checkpoint (frozen resnet10 + 2.36 M-param head, val acc
  99.49 %, deploy threshold 0.7). Known failure mode: trained with synthetic negatives
  only → overconfident on near-misses; an FP with `terminate_on_success` both ends the
  episode AND writes reward=1. Mitigations (all v0):
  1. **Proprio AND-gate:** `success := P>0.7 AND grip_pos<0.20` (gripper-open, same
     condition used in labeling; mirrors HIL-SERL ram_insertion's hybrid gate).
  2. **PENDING-SUCCESS hold (★ v2 redesign — v1's "veto zeroes reward in the buffer" was
     un-buildable: the transition is streamed immediately and hilrl's ReplayBuffer has no
     edit/delete API).** When the gate fires, the actor does NOT stream the terminal
     transition. It enters PENDING_SUCCESS: gateway pauses the bridge
     (`step_valid=false`), UI shows "SUCCESS? veto within 3 s" + countdown. On veto →
     terminal transition streams with reward=0, episode labeled FP, full-res frames (from
     the session recorder) tagged into the hard-negative pool. On timeout → streams with
     reward=1. Hold-before-stream, zero buffer surgery. Works because the actor already
     batches per-episode (§4.6).
  3. **Scheduled hardening:** M6.7 collects 10–20 real failure/near-miss episodes before
     RL goes live; fine-tune the classifier head (`train_reward_classifier.py` is in the
     rescued bundle) on them + the FP pool.
  4. Classifier runs actor-side per step (head-only forward, trivial); probability
     streamed to the UI.

---

## 6. Intervention UI (MVP)

Extend the existing PyQt5 family (`gello_recorder_gui.py` base, `_TriggerServiceButton`
non-blocking pattern, `write_label()` atomic labeling — R11). One window,
`hil_ui_node.py`:

- **Big TAKE OVER / RETURN TO POLICY toggle** → gateway arbiter services
  (`~/hil/take_over`, `~/hil/return`; the gateway does all multi-step sequencing — the
  UI never calls bridge services directly).
- **Status strip:** gateway state; bridge `~/eef/state` (ENGAGED / live reject reason —
  "hold GELLO still…" during gate retries); episode #, step #, reward-probability bar;
  achieved actor Hz; learner stats (buffer sizes, update count, last weight push) relayed
  actor→gateway→topic.
- **Episode buttons:** SUCCESS / FAILURE / RERECORD / **FP-VETO (with the §5 countdown
  interaction)**; structural gating so an episode can't end unlabeled when the classifier
  didn't fire (reuses the policy_run_gui "can't leave a take unlabeled" pattern).
- **E-STOP row:** software stop = bridge `~/pause` (plus the physical UR e-stop, always).
- SSH fallback: extend `gello_operator_console_node.py` menu with the two arbiter
  services (~10 lines).

> **USER DECISION #4:** PyQt5 extension (recommended) vs web dashboard.
> **USER DECISION #5:** takeover trigger = UI button only for v0 (recommended) vs foot
> pedal / keyboard hotkey (cheap add later; GELLO-motion auto-detect rejected for v0 —
> passive arm has no rest detent, R01/R04).

---

## 7. Repo & submodule wiring

1. Branch off `main` (or merge `add-mujoco-hil-rl` first; USER DECISION #9):
   `git checkout -b add-real-hil-rl`.
2. `git submodule add -b feat/gello-ur7e-humble-22.04
   git@github.com:Bigenlight/gello_software.git gello_software` at repo root (NOT inside
   real_hil_rl/). Local dev may `git config submodule.gello_software.url
   /home/theo_lab/gello_software`; canonical URL stays the GitHub fork. Gello-side
   changes are committed in the submodule repo and pinned by bump — **no HIL-SERL code in
   gello_software** (only launch-file topic remaps, which live in real_hil_rl/ros2/).
3. `real_hil_rl/` per §4.3. `hilrl` consumed as a path dependency
   (`hilrl @ file:../mujoco_hil_rl`) — no code copying. Changes hilrl needs (resume
   wiring, `critic_pretrain_steps`, `[sim]` extras split) are made **in mujoco_hil_rl**
   so sim and real share one core.
4. Artifacts: payloads git-ignored, `manifest.sha256` + fetch script committed; push
   curated `hf_upload/models/banana_in_pot_hilserl` to HF as durable backup
   (**USER DECISION #6**).
5. Environments documented in README **after §0B resolves the robot PC's reality**:
   `realhil-env` (py3.12: torch, hilrl, realhil, pyzmq, lerobot extra) + the robot PC's
   system ROS env (rclpy, pyzmq, PyQt5, numpy; gateway imports `ur_gello_bringup`
   pure-python modules via PYTHONPATH or colcon overlay). Gateway code stays
   py3.10-compatible regardless (§4.1a).

---

## 8. Phased build plan

Design principle: **every milestone before M6 runs with zero robot hardware** (mock
bridge, fake GELLO, replayed data); hardware bring-up is a strict ladder. One Opus agent
per milestone; M1/M2/M3 parallelize after M0.

### M0 — Rescue + facts + scaffolding (blocking, do first)
- Deliver: §0A rescue executed with checksums; **§0B robot-PC distro/python recorded in
  CONTRACTS.md**; submodule added; `real_hil_rl/` skeleton + pyproject + envs;
  hilrl `[sim]` extras split done in mujoco_hil_rl; CONTRACTS.md v1 (action space §3.1
  incl. executed-action rule + validity masking, wire schema §4.4, master clock §4.1c,
  info contract).
- Verify: `sha256sum -c manifest`; `git submodule status` clean; `pip install -e
  real_hil_rl[dev]` and `import hilrl, realhil` pass **without mujoco/gym-hil
  installed**; pytest collects.

### M1 — Offline data path + learner-only training
- Deliver: `convert_offline_buffer.py` (LeRobot v3 → demos.pt schema v1; lerobot import
  allowed here only; `--step-size-renorm` flag for USER DECISION #11),
  `validate_demos.py` (counts 51/21524, shapes 7/4, no NaN, delta-continuity, gripper
  class counts 245/21046/233, terminal-sparse reward pattern, action range vs tanh,
  **capacity-vs-size asserts §4.7**), `configs/train_banana_ur7e.json` (**full knob port
  per §4.7 checklist incl. capacities, use_backup_entropy, target_entropy, γ decision**),
  hilrl learner **resume** + **critic_pretrain_steps** wired (in mujoco_hil_rl).
- Verify: learner loads demos.pt with zero truncation (assert buffer len == 21524);
  idles at `online_step_before_learning` (reproduces prep dry-run); sampled batch shapes;
  RAM peak recorded; **kill/resume round-trip restores BOTH buffers + step count, and a
  reconnecting actor receives a weight push** (★ v2: not just "step count").

### M2 — Reward classifier + BC warm-start (offline)
- Deliver: `reward/classifier.py`; eval harness reproducing val metrics on episodes
  [4,14,24,34,44]; AND-gate wrapper; `bc_warmstart.py` + open-loop MAE report on held-out
  eps (select ckpt by MAE, not loss — standing lesson); **learner-side BC-init load
  path** (§2.1).
- Verify: val acc ≈99.5 ±0.5 reproduced; AND-gate flips known held-banana frames
  negative; BC actor open-loop poseMAE sane (≪ random); warm-started init loads into the
  LEARNER without shape errors **and the first pushed weight blob hash == BC weights**;
  critic pretrain runs N steps on demos with actor frozen, Q-stats logged.

### M3 — Actor stack vs FAKE gateway (full RL loop, no ROS)
- Deliver: `tests/fake_gateway.py` — py3.12 ZMQ server implementing §4.4 incl.
  `step_valid`/`frame_id`/`executed_action` semantics, backed by (a) replayed dataset
  episodes or (b) a trivial kinematic integrator (images = dataset frames); `ur7e_env.py`,
  `obs.py`, `wrappers.py` (incl. PENDING_SUCCESS), **forked** `run/actor.py`; scripted
  intervention + validity-mask + FAULT schedules.
- Verify (pytest + integration script): actor↔fake-gateway↔learner runs N hundred steps;
  intervention transitions appear in BOTH buffers **with the executed action stored for
  policy steps too** (buffer inspection — the v2 core invariant); `step_valid=false`
  ticks never reach the buffer; PENDING_SUCCESS veto → reward 0 stored, no-veto →
  reward 1; FAULT mid-episode → zero transitions from that episode reach the learner;
  30 Hz pacing + staleness rejection; frame_id pacing blocks stale double-serves.

### M4 — ROS gateway vs mock hardware (no robot, real ROS graph)
- Deliver: `hil_gateway_node.py` (muxes incl. gripper §3.8, arbiter, **branch-locked
  policy IK**, clamps, ZMQ server, **threading per §4.1b**), `session_recorder.py`,
  `mock_bridge_node.py` OR — better — the real `gello_ur_bridge` on
  `ur7e_gello_eef_mock.launch.py` + `fake_gello`; `hil_bringup.launch.py` with both
  remaps.
- Verify: (1) mux exclusivity for BOTH channels (joints + gripper): exactly one logical
  source ever reaches each real topic across forced switches (rosbag + assert); (2) full
  arbiter cycle on mock: POLICY drive → TAKE OVER → ENGAGED with zero first-tick jump
  (max first-command delta < slew bound from bag) → RETURN → resume accepted, no
  snap-back; assert `resume_align_tol` loaded as 0.08 (config layer check §3.5); (3)
  **IK-branch-continuity test:** sweep synthetic EE-delta trajectories across the
  workspace incl. near-elbow/wrist merge regions; assert per-tick joint deltas bounded
  and zero branch flips over ≥10 k ticks; (4) **sustained-30 Hz-under-load gate**
  (§4.1b): p99 REP latency < 20 ms for ≥5 min with cams + mux + arbiter active; (5)
  **gateway-crash safety:** kill -9 the gateway mid-POLICY → bridge staleness watchdog
  halts commands ≤0.5 s (bag-verified); (6) M3's actor test suite passes unchanged
  against the ROS gateway; (7) `replay_gate_check.py`: recorded human session + synthetic
  policy stream through `EefDeltaController` offline, hold/reject rates reported.

### M5 — UI
- Deliver: `hil_ui_node.py` per §6 + console fallback; status relay topic.
- Verify vs the M4 mock stack: button-driven full take-over/return cycle; gate-reject
  reasons render live; episode labeling reaches buffer routing; **FP-veto countdown
  interaction works end-to-end (pending-success hold, not buffer edit)**.

### M6 — Hardware bring-up ladder (robot, NO learning yet)
Strictly ordered; each rung gated by the previous.
1. **Installs + env facts** on robot PC (per §0B findings): grpcio, placo (fallback),
   env sanity; **confirm the real-hardware EEF launch path**
   (`ur7e_gello_real.launch.py control_mode:=eef`) actually brings up ENGAGED-capable
   state — R06 flags it unverified (the mock path deliberately skips
   `gello_move_to_start`).
2. **Calibration** (gello P-1): tool offsets `tool_l/r_xyz_rpy`, `r_align`, `pos_scale`
   semantics, `keepout_json` + `end_effector_bounds` for the banana rig;
   **re-benchmark the EEF tick budget on the robot PC** — the enforced sub-watchdog is
   `tick_budget_us=1000` (1 ms), NOT the 4 ms period (★ v2 correction), and the measured
   dev-box worst case (4.436 ms) blows it 4.4×; with `tick_overrun_limit=5` a
   consistently-slow pose region fails-closed within ~20 ms **mid-intervention**
   (disengage storm at the worst moment). If the robot PC also overruns: raise
   `tick_budget_us`/`tick_overrun_limit` and/or lower `publish_rate_hz` (config-only)
   BEFORE trusting EEF mode; RL tick unaffected (30 Hz upstream).
3. **Joint-mode sanity** (proven path) + move_to_start.
4. **EEF mode at `v_max:=0.01`:** engage does not move the arm; slow "3D pen" works;
   tune `v_max` upward toward demo speed (~0.3–0.45 m/s peak; default 0.08 will feel
   clamped) **together with `v_max_policy`** (§3.2 — one shared ceiling; USER DECISION
   #7), excursion/keepout in place.
5. **Arbiter on hardware:** POLICY source = BC actor (M2) at 30 Hz in a cleared
   workspace; full take-over/return cycles; measure handover discontinuity (first-tick
   commanded delta ≤ slew clamp = indistinguishable from steady state); **log
   commanded-vs-executed gap; acceptance: p95 gap small & stable (§3.2 gate)**.
6. **Human-only data session:** 5–10 intervention-style episodes (no learner); run
   `validate_demos.py` on the produced transitions — acceptance: live action
   distribution matches offline buffer stats (range/quantiles); live classifier sanity
   (known-success scene → P>0.7; held-banana → suppressed by AND-gate); session recorder
   bags land intact.
7. **Classifier hardening:** 10–20 real failure/near-miss episodes (full-res via
   recorder), fine-tune head, re-verify M2 metrics + hard-negative accuracy.

### M7 — Full online HIL-SERL run
- Deliver: runbook (start order: learner → gateway/bridge/recorder/UI → actor), session
  protocol (episodes, reset, intervention policy "intervene when clearly failing,
  release early"), checkpoint/eval cadence, wandb dashboards (incl. α, policy-vs-BC KL,
  Q-divergence, commanded-vs-executed gap, intervention rate).
- Verify/success criteria: ≥30 min sessions without FAULT; intervention rate visibly
  decreases across sessions; success rate trends up from the BC baseline; post-session
  buffer audit shows correct routing/flags/validity-masking; paper-scale target
  (~1–2.5 h to high success) is the aspiration, not the gate.

---

## 9. Risks & open questions

**Top risks**
1. **EEF-mode geometry uncalibrated** (tool offsets, pos_scale, r_align placeholders,
   R06): wrong values corrupt intervention actions. Gated by M6.2.
2. **Reward classifier FPs** on near-misses → terminated episodes with bogus reward=1.
   Mitigated ×4 in §5 (incl. the now-buildable pending-success veto); residual until
   M6.7.
3. **EEF tick-budget overrun** — 1 ms sub-watchdog, 4.4× dev-box overrun, fail-closed
   disengage storms mid-intervention (§8 M6.2). Hard gate before hardware trust.
4. **Speed-ceiling mismatch / tanh saturation regime** (§3.2): defused for data
   correctness by executed-action storage; learning-efficiency residual monitored via
   the gap telemetry; escape hatch = USER DECISION #11 renorm.
5. **Discount/horizon mismatch** (§4.7): γ decision gate at M1; Q-divergence watch at
   M7.
6. **Camera/scene domain shift** vs the 51-demo recordings: frozen encoder + identical
   rig; live-image classifier checks at M6.6.
7. **Rotation gap** (§3.7): monitored; 7D upgrade path specced.
8. **RAM on learner** (capacities per §4.7 → tens of GB; measured in M1; ≥48 GB box
   recommended).
9. **Collision risk higher in EEF mode than joint mode** (gello's own warning — IK-chosen
   elbow configs lose kinesthetic awareness); keepout authored in M6.2, low-v_max ramp,
   cleared workspace, E-stop discipline; an RL policy explores harder than a careful
   human — keep `end_effector_bounds` tight.
10. **Autonomous IK path is net-new** (§3.3) — no inherited zero-jump guarantee; earns
    trust via M4 branch-continuity tests + M6 ladder.

**Open questions (owner = implementing agent unless flagged USER)**
- ZMQ serialization (msgpack vs raw struct) — M0 CONTRACTS.md.
- Factor `_ik_branchlock` out of `EefDeltaController` vs use the controller as an IK
  oracle — M4 implementer's call (§3.3).
- Reset glide implementation (slew-bounded publish vs `~/resume_chase`) — M4/M6.
- Obs image undistortion: No for v0 — demos weren't undistorted.

---

## 10. Decisions needed from the USER (consolidated, renumbered)

| # | Decision | Options | Recommendation |
|---|---|---|---|
| 1 | Base policy integration | **B+** BC-warm-started SAC (learner-side init + mandatory critic pretrain + tamed temperature) / B pure scratch / A frozen-base residual | **B+** (A deferred) |
| 2 | RL action space | **4D** pos+gripper (reuse validated buffer) / 7D +rotation (rebuild buffer first) | **4D v0**, 7D as specced v1 |
| 3 | Discount / horizon (★ new) | keep prep `γ=0.99` (3.3 s horizon vs 20 s episodes) / **`γ=0.997`** / shorten `control_time_s` to 10 | **γ=0.997**, watch Q-divergence, fallback shorter episodes |
| 4 | UI tech | **PyQt5 extension** / web dashboard | PyQt5; web read-only later |
| 5 | Takeover trigger | **UI button** / foot pedal / hotkey (auto-detect rejected) | UI button v0, pedal later |
| 6 | Artifact durability | push rescued bundle to HF `Bigenlight/banana_in_pot_hilserl` now? | Yes |
| 7 | Unified speed ceiling target (★ reframed) | ramp shared `v_max` **and** `v_max_policy` to ~0.3 m/s during M6.4 vs stay conservative 0.08 | ramp to ~0.3, gap-telemetry gated |
| 8 | Gripper channel (★ changed from v1) | **gate it in the gateway via launch remap** (§3.8, no gello code changes) / accept the disengaged-lever quirk | **Gate it** — it's the last dual-writer and it disambiguates recorded gripper actions |
| 9 | Branch/merge strategy | merge `add-mujoco-hil-rl` to main first, then `add-real-hil-rl`? | merge first |
| 10 | Machine placement | learner box (≥48 GB RAM ideal) / actor+gateway on robot PC RTX3060 | actor+gateway robot PC; learner GPU workstation |
| 11 | Action normalization (★ new) | **keep `step_size=0.05`** (byte-parity with validated buffer; tanh range partly unreachable) / renormalize `step_size ≈ v_max_policy/30` in the demo converter so [-1,1] spans the reachable envelope | keep 0.05 for v0 (executed-action storage keeps data correct); renorm is the pre-approved escape hatch if M6.5 gap telemetry or M7 learning stalls say otherwise |
| 12 | Control mode ladder | EEF-only for RL (recommended) — confirm joint-delta controller NOT built for v0 | confirm |
