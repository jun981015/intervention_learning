# GELLO Bumpless/Relative Takeover Control — Deep Analysis

Scope: `/home/theo_lab/gello_software/ros2_ur_ws/src/ur_gello_bringup/` (WIP EEF-delta mode) vs the original joint-mirroring bridge, plus the existing `gello_policy` package that already shows a "policy drives the arm through the same contract" pattern.

All file paths below are absolute, in `/home/theo_lab/gello_software/...`.

---

## 0. TL;DR for the planner

- **The EEF-delta ("3D pen") mode is real, implemented, and heavily unit-tested (207 pytest cases, all passing)** — but it is **PURE PYTHON MATH ONLY, unvalidated on any real robot** (all numeric defaults in `config/ur7e_gello_eef.yaml` are explicitly marked "실기 튜닝/실측 필요" = "needs real-hardware measurement/tuning"). It has run in RViz+mock hardware (`ur7e_gello_eef_mock.launch.py`) but the plan doc's own bring-up ladder (P6–P11, all "실기" = real-hardware) is **not yet executed** — no evidence in the repo that any of P6-P11 happened.
- **Joint-delta mode does NOT exist as a separate control path.** The user's premise ("EEF delta OR joint-delta") is only half right: the original bridge (`gello_ur_bridge_node.py`) is **absolute joint mirroring** (`raw_target = [name_to_pos[j] for j in UR_JOINT_ORDER]`), softened by seeding from actual pose + slew clamp + soft-start + resume alignment gates — not a relative/delta scheme. There is no "joint-delta" controller class analogous to `EefDeltaController`. The "bumpless" joint path is achieved entirely by handshake/gating machinery (`gello_move_to_start`, `~/resume` alignment gate, soft-start ramp), not by a delta-tracking algorithm.
- **The critical hook the plan explicitly designed for future RL intervention already exists and is documented** (`GELLO_UR7E_EEF_TELEOP_PLAN.md` §12): swap the *caller* of `~/eef_engage`/`~/eef_disengage` from a human operator console to an arbiter node; use `~/eef/state`'s `state` field (`ENGAGED`=human driving) as the intervention-label timestamp source; and — the one real gap — build a **mux/arbiter upstream of `/gello/joint_states`** because today `gello_publisher_node` (real GELLO) and `policy_leader_node` (existing ACT-policy-as-fake-GELLO, in `gello_policy` package) are **both unguarded dual-writers to the same topic**, exclusive only by launch-file convention, not code.

---

## 1. Architecture: node/topic map (unchanged core + EEF overlay)

```
GELLO Dynamixel (passive, torque OFF — invariant)
      │
gello_publisher_node (30 Hz)
  ├── /gello/joint_states                (sensor_msgs/JointState, 6 arm joints)
  └── /gripper/gripper_client/target_gripper_width_percent (Float32, 0..1)
      │
      ▼
gello_ur_bridge (single node — SOLE owner of the command topic, by design)
  ├── subscribes: /gello/joint_states, /joint_states (robot actual, joint_state_broadcaster)
  ├── publishes:  /forward_position_controller/commands (Float64MultiArray, 250 Hz)
  ├── services:   ~/pause ~/resume ~/resume_chase                  (joint mode, always)
  │               ~/eef_engage ~/eef_disengage ~/eef_reclutch ~/eef_to_joint (eef mode only, declared iff control_mode=="eef")
  └── topics:     ~/state (String)                                  (joint mode status)
                  ~/eef/state (String/JSON, 10 Hz), ~/eef/leader_pose, ~/eef/desired_pose,
                  ~/eef/commanded_pose (PoseStamped, decimated ~30 Hz)   (eef mode only)
```

`gello_move_to_start` is a **separate one-shot node**, run before the bridge, that does the `scaled_joint_trajectory_controller` → `forward_position_controller` STRICT switch handshake. It is **completely mode-agnostic**: it only knows `/gello/joint_states` and `/joint_states`, never touches `control_mode`. In EEF mode the bridge stays in **BOOTSTRAP** (joint passthrough) through the whole handshake; only after handshake + operator `~/eef_engage` does it become ENGAGED.

---

## 2. Joint-mirroring (original) bridge — `gello_ur_bridge_node.py`

**Control law (1 line):** `raw_target[i] = gello_joint_state[UR_JOINT_ORDER[i]]` — absolute 1:1 mirror. No delta, no clutch.

**"Bumpless" is achieved by 5 independent mechanisms, not a controller:**
1. **Actual-pose seeding** (`_on_timer`, ~line 578-615): on first valid target (or after any reseed), `self._filtered = self._actual_pose` (NOT the GELLO pose) — zero jump on the very first published command.
2. **`wrapped_nearest` branch re-anchor** at every seed (angle_utils.py) so the slew doesn't spiral the long way around a ±π branch cut.
3. **Soft-start ramp** (`soft_start_s=0.7`): slew clamp ramps 15%→100% of `max_step_rad` over 0.7 s after every (re)seed.
4. **Slew/step clamp**: `max_step_rad=0.0025` @ `publish_rate_hz=250` → sustained 0.625 rad/s (~36°/s), single-cycle cap chosen to stay under the UR e-series 3.14159 rad/s protective-stop threshold with a 2x coalescing safety margin.
5. **`~/resume` alignment gate** (`resume_align_tol=0.08` rad): pausing/resuming refuses to resume unless the live GELLO pose already agrees with the robot's actual pose within tolerance — i.e. **the human must physically re-align GELLO to the arm before resuming**, or use the separate gated `~/resume_chase` service which allows a bounded (`resume_chase_max_gap=1.5` rad), rate-limited "glide" only while GELLO is quasi-still.

**Key insight for the user's stated problem**: this is *exactly* the mechanism the user is trying to avoid extending to RL — GELLO's passive/torque-free nature means after any period of non-control (pause, policy driving), GELLO's pose has drifted from the robot's, and joint mode's only recovery is "human must move GELLO back to match the robot" (or an autonomous glide `~/resume_chase`, itself capped at 1.5 rad and gated on stillness). **There is no joint-space delta/relative alternative implemented** — the EEF-delta mode is the only relative/bumpless scheme in this repo.

`gello_move_to_start_node.py` is the pre-streaming safety handshake: drives the arm via `scaled_joint_trajectory_controller` (interpolating) to CHASE the live (moving) GELLO target until `|leader - actual| <= chase_tol=0.06` sustained `chase_dwell_s=0.4`s, then does a STRICT controller switch to `forward_position_controller` and (if `resume_bridge:=true`) calls `~/resume` to release a pre-spawned paused bridge. This is a one-shot, blocking Python loop (`rclpy.spin_once` polling), not the 250 Hz control path — it only runs once at start.

---

## 3. EEF-delta ("3D pen") mode — `eef_delta.py` + `bridge_stages.py` + `ur_kin.py`

### 3.1 Core algorithm (`EefDeltaController` in `eef_delta.py`, pure numpy, NO rclpy)

**Anchor/clutch model.** On `engage(q_anchor, q_lead_f_anchor)`:
```
T_r_anchor = fk(q_anchor) @ T_tool_R          # q_anchor = self._last_published (COMMAND chain, not measured pose!)
T_g_anchor = fk(q_lead_f_anchor) @ T_tool_L   # q_lead_f_anchor = EEF-dedicated filtered leader
T_cmd = T_r_anchor;  q_ik_prev = q_anchor;  branch0 = branch_id(q_anchor)
```
Anchoring on `_last_published` (the command chain) rather than `_actual_pose` (measured) is a deliberate, documented choice (PLAN §3.2): the position controller applies commands with no interpolation, so continuity of the *command* stream is what guarantees no jump — using the measured pose as anchor could introduce a one-cycle step equal to tracking error. A separate engage gate (G4, `anchor_agree_tol=0.02` rad) requires the two chains to already agree before allowing engage.

**Per-tick `step(q_lead_f, step_eff)`:**
```
T_g = fk(q_lead_f) @ T_tool_L
R_delta = R_align @ (R_g @ R_g_anchor.T) @ R_align.T     # WORLD/left-frame delta (not body frame — order matters, test (c) locks this)
R_des = R_delta @ R_r_anchor
p_des = p_r_anchor + pos_scale * (R_align @ (p_g - p_g_anchor))
T_des = (R_des, p_des)
```
Then an **anti-windup lag clamp** (`lag_max_pose=[0.05m, 0.3rad]`) bounds `T_des` relative to the (possibly frozen) `T_cmd`, an **SE(3) reference governor** rate-limits `T_cmd → T_des` by `v_max=0.08 m/s`, `w_max=0.5 rad/s` scaled by an asymmetric singularity gain `gamma` (escape direction unthrottled, entry direction damped, floored at `gamma_min=0.05` to prevent permanent lockup), an **analytic continuous line-search** picks the largest step scale `s` (≤3 IK calls) that keeps `max|Δq| ≤ step_eff`, and finally an **acceptance gate stack**: branch-lock (`branch_tol=0.25` weighted-norm), joint-limit margin (`limit_margin_rad=0.05`), step cap, geometric keepout, cumulative excursion cap (`max_excursion_m=0.5`). Any failure → **HOLD**: freeze `T_cmd`, return previous joints unchanged, set `reject_reason`.

Reject reasons (exact strings, `eef_delta.py:60-67`): `NO_IK`, `BRANCH_JUMP`, `JOINT_LIMIT`, `GEOM_KEEPOUT`, `EXCURSION`, `STEP_FLOOR`, `BAD_INPUT`, `ESTOP`.

**Zero-jump guarantee**: at `t0`, `R_g(t0)=R_g_anchor`, `p_g(t0)=p_g_anchor` ⇒ `T_des = T_r_anchor = T_cmd` identically ⇒ IK round-trip residual `<1e-9` rad (not bit-identical, since IK∘FK leaves float residue) — validated by test `test_a_zero_jump_500_pairs` (500 random anchor pairs, worst-case tracked).

**`rot_scale` is explicitly forbidden** (`eef_delta.py:140`: raises `ValueError` if passed ≠1.0) — rotation is always applied at unit gain by design (log-map double-cover issues if scaled).

**IK backend**: `ik_backend: "analytic"` (default) — a from-scratch pure-numpy closed-form UR solver in `ur_kin.py` (NOT the PyPI `ur_analytic_ik`, which is optional/unused unless separately wired), enumerating all 8 branches with a private `_ik_analytic_tagged` fast path. `"numeric"` (DLS iterative) is a fallback with weaker branch-lock.

### 3.2 Command-pipeline splice — `bridge_stages.py`

To add the EEF path without risking regression of the proven joint path, the old interleaved per-joint filter+clamp loop was split into 3 pure, independently-testable stages (`command_pipeline()`):
1. **filter stage** (always runs) — fills `filtered[]` with joint-mode math (OneEuro or EMA+deadband), bit-identical to legacy.
2. **eef stage** (only if `control_mode=="eef"` and `engaged`) — **overwrites** `filtered[]` with the EEF controller's already-slew-limited `q_cmd`, or holds at `last_published` if `eef_command is None`.
3. **clamp stage** (always runs) — legacy per-joint slew clamp; in EEF mode this is a documented **no-op by budget construction** (the eef stage is handed the *same* `step_eff` the downstream clamp would apply, so the clamp never binds — if it ever does bind, that's flagged as a bug signal, `slew_saturated_joints`).

`OneEuro` filter (Casiez et al. 2012) — speed-adaptive low-pass; a **dedicated instance bank `_euro_lead`** (separate from the joint-mode `_euro`) is fed the raw leader stream at GELLO's 30 Hz sample cadence (`update_input`) even though it's evaluated at 250 Hz, specifically to avoid an important documented pitfall (PLAN §3.2 "함정"): the joint-mode `_filtered`/`_euro` are seeded from the **robot's actual pose**, not the leader — reusing them for EEF mode would make the "leader" appear to autonomously drift toward its true value over ~0.5-1s post-seed, and the governor would misinterpret that as intentional human motion and sweep the robot tens of cm. This bug class is specifically why a fully independent filter bank exists.

### 3.3 ROS2 node integration — `gello_ur_bridge_node.py` (same file/node as joint mode)

**State machine**: `BOOTSTRAP` (joint passthrough, pre-engage) → `ENGAGED` (EEF delta control) ⇄ `HOLD` (transient reject) → `DISENGAGED` (== `_paused=True`, anchor void) → re-engage.

**Services** (`std_srvs/Trigger`, all fail-closed):
- `~/eef_engage` — runs ordered gates G1–G9 (see below); on any failure, **robot does not move at all**; on success, atomically snapshots the anchor.
- `~/eef_disengage` — **no gate, always immediate**: sets `_paused=True` (exact same code path as `~/pause`) + discards the anchor. Next tick (≤4 ms @250Hz) stops publishing.
- `~/eef_reclutch` — re-anchors at current leader/command pose (zero delta) without dropping to paused; re-runs a subset of gates (G2,G5,G6,G7,G8,G9; skips G3/G4 since anchor = `_last_published`, the frozen command).
- `~/eef_to_joint` — forces `_paused=True`, state→`BOOTSTRAP` (joint passthrough), discards anchor; reports the per-joint gap the operator must physically re-close before `~/resume`/`~/resume_chase` will accept.

**Engage gates G1–G9** (`_run_eef_gates`, `gello_ur_bridge_node.py:1014-1079`):
| # | Gate | Reject key |
|---|---|---|
| G1 | `control_mode == "eef"` | `not_eef_mode` |
| G2 | fresh leader sample (`age ≤ staleness_timeout_s=0.5s`) | `leader_stale` |
| G3 | `_last_published` exists | `no_command_baseline` |
| G4 (engage only) | `_actual_pose` known AND `max|_last_published - _actual_pose| ≤ anchor_agree_tol=0.02` | `chains_disagree` |
| G5 | `leader_quasi_still` (shared util, reused from `~/resume_chase`) | `leader_moving` |
| G6 | EEF leader filter converged: `max|q_lead_f - _raw_target| < filter_settled_tol=0.005` | `filter_not_settled` |
| G7 | internal `IK(FK(q))==q` round-trip self-test (own solver only — NOT a real-DH-vs-vendor check) | `kinematics_selftest` |
| G8 | `sigma_min(q_anchor) > sigma_warn=0.10` | `singular_anchor` |
| G9 | keepout geometry at anchor | `keepout` |

Note: `resume_align_tol` (the joint-mode absolute-alignment gate) is **explicitly and deliberately never reused** for EEF engage — GELLO/robot pose mismatch being OK is the entire point of the mode.

**Auto-disengage / fail-safe transitions** (all → DISENGAGED, all WARN-logged + surfaced on `~/eef/state`):
- leader staleness > 0.5s (mid-engagement) → auto-disengage, anchor invalidated
- `/joint_states` staleness → disengage
- continuous HOLD > `hold_latch_s=2.0s` → auto-disengage (prevents permanent saturation)
- per-tick compute budget overrun (`tick_budget_us=1000.0`) × `tick_overrun_limit=5` consecutive → fail-closed disengage
- any exception inside the EEF stage (broad `try/except`) → fail-closed disengage
- `~/pause` → disengage (same code path)

**Diagnostics**: `~/eef/state` (String/JSON, 10 Hz): `state`, `reject_reason`, `auto_reason`, `sigma_min`, `gamma`, `ls_scale`, `ik_residual`, `lag_pos`, `lag_rot`, `excursion_m`, `branch_id`, `n_ik_solutions`, `pos_scale`, `joint_gap` (array). `~/eef/{leader,desired,commanded}_pose` (`geometry_msgs/PoseStamped`, base_link frame, decimated to ~30 Hz) — designed for simultaneous RViz viewing to visually triage "leader wrong / governor blocking / IK wrong".

### 3.4 Gripper — completely untouched

EEF mode arm logic never subscribes/publishes the gripper topic; `gello_gripper_bridge` continues its own independent pause/resume/deadband pipeline unmodified. Consequence: **during EEF disengage, the gripper still follows GELLO** if the operator's hand brushes the lever while re-grasping — an intentional but real tradeoff the plan flags (§3.6, Q9) as something to reconsider if it proves annoying in practice.

---

## 4. Config — `config/ur7e_gello_eef.yaml` (overlay on `ur7e_gello.yaml`)

Key params, **ALL explicitly marked "실기 튜닝/실측 필요" (real-HW measurement/tuning required, unvalidated)**:
- `control_mode: "eef"`, `pos_scale: 1.0` (kept 1.0 deliberately per a documented decision — GELLO's joint angles are already fed through full-size UR7e FK, so 1.0 = "robot EEF motion equals joint-mode's EEF motion", not a physical 1:1 hand-scale — see PLAN §3.1 성질2 for the subtlety and the safety implication if this is wrong)
- `r_align_rpy: [0,0,0]` (placeholder, unmeasured)
- `tool_l_xyz_rpy` / `tool_r_xyz_rpy`: all-zero placeholders (flange frame) — **must be measured before any rotation testing** (P8 gate in the runbook) or pure-rotation input injects parasitic translation
- `v_max: 0.08 m/s`, `w_max: 0.5 rad/s`, `sigma_warn: 0.10`, `sigma_stop: 0.03`, `gamma_min: 0.05`, `char_length: 0.30`, `branch_tol: 0.25`, `branch_weights: [2.0,2.0,1.5,1.0,1.0,0.5]` (base/shoulder/elbow weighted higher than wrist — link-sweep-area heuristic), `limit_margin_rad: 0.05`, `s_floor: 0.02`, `lag_max_pose: [0.05, 0.3]`, `max_excursion_m: 0.5`
- `anchor_agree_tol: 0.02`, `filter_settled_tol: 0.005`, `hold_latch_s: 2.0`, `tick_budget_us: 1000.0`
- `keepout_json: "{}"` (**no keepout defined at all** — G9 always passes; workspace geometry input is an open user-decision item, PLAN §10 Q6)
- `ik_backend: "analytic"`

`config/ur7e_gello.yaml` (base, joint mode) shows the field-proven joint-mode numbers for contrast: `max_step_rad=0.0025`, `publish_rate_hz=250.0`, `soft_start_s=0.7`, `resume_align_tol=0.08`, `resume_chase_max_gap=1.5`, `deadband_rad=0.004`, `filter_type: one_euro` (`min_cutoff=1.0Hz, beta=2.0`).

---

## 5. Launch — `ur7e_gello_eef_mock.launch.py` (mock only — no real-robot EEF launch exists yet)

Brings up `ur_robot_driver`'s official `ur_control.launch.py` with `use_fake_hardware:=true` (ros2_control mock mirrors commands→states, i.e. RViz-only, cannot damage hardware), then `gello_ur_bridge` forced to `control_mode:=eef` via `[params_file, eef_params_file, {control_mode: eef}]` parameter layering, plus a GELLO source (`fake_gello` synthetic patterns, or real `gello_publisher`). **Deliberately skips `gello_move_to_start`** since mock hardware cannot be damaged by a first-command jump — the real-hardware handshake safety only applies via a separate `ur7e_gello_real.launch.py control_mode:=eef` path (documented in the runbook, but **I did not find this launch file among the assigned files** — worth double-checking `ur7e_gello_real.launch.py` in a follow-up if the real-robot path needs verification. `ur7e_gello_real.launch.py` was read for reference to `gello_move_to_start` params only; it exists in the launch/ dir listing but per-file EEF-arg wiring wasn't in my assigned scope).

`fake_gello`'s `pattern` param (`hold`, `offset_hold`, `sweep`, etc.) exists specifically to let a reviewer exercise engage gates / HOLD / reject paths without hardware.

---

## 6. Offline replay tool — `scripts/eef_replay.py`

Standalone (no rclpy, no ROS msgs, lazy `h5py`/`PyYAML`/`matplotlib` imports), reads a `gello_recorder` session's `vectors.h5` (`gello_q`/`ur_q`/`cmd` columns, prefers pre-aligned `synchronized` table, falls back to as-of merge), replays the recorded human GELLO trajectory through a **fresh `EefDeltaController`** tick-by-tick (engaging at the first row with both a finite UR and GELLO pose), and emits a CSV (`CSV_FIELDS`: state, reject_reason, sigma_min, gamma, ls_scale, ik_residual, lag_pos_m, lag_rot_rad, excursion_m, branch_id, n_ik_solutions, cart_lin_vel_mps, cart_ang_vel_radps, max_joint_step_rad) + JSON summary (hold_rate, reject_reason_counts, sigma_min extrema, max Cartesian velocities) + optional matplotlib PNG. **Purpose**: measure real human-motion reject rates / singularity proximity **without ever touching the robot** — this is explicitly the repo's designated tool for the P2 stage of the bring-up plan and is directly reusable for validating an RL actor's action stream against the same gate stack before ever sending it to hardware.

---

## 7. Tests — completeness signal

Ran the pure-module suite locally: **207 passed** (`test_eef_delta.py`, `test_bridge_stages.py`, `test_ur_kin.py`, `test_angle_utils.py`). One printed (non-failing) warning is important:
```
[timing] worst-case tick = 4.436 ms (on a generic pose; budget 4.0 ms @250Hz)  WARNING: exceeds budget
```
This is the exact perf risk the plan doc calls out (§6.6): on THIS dev machine, worst-case EEF-stage compute (3x IK calls + Jacobian SVD) can exceed the 250 Hz tick period itself, let alone the 1.0 ms sub-budget (`tick_budget_us`) that triggers fail-closed disengage. **This needs re-measurement on the actual real-time control PC** before EEF mode is trusted at 250 Hz; the tick-budget watchdog (5 consecutive overruns → fail-closed) is the safety net if it doesn't hold up.

`test_eef_delta.py` covers (letters a-k, plus a1-c5 edge cases): zero-jump (500 pairs), joint-equivalence to full trajectory, rotation multiply-order regression, 0→360° continuous rotation with no double-cover cap artifact, `R_align` axis remap, asymmetric-gamma singularity escape, analytic step-scale never dead-stopping, wrist-flip branch-lock rejection, disengage/reclutch semantics, anti-windup lag bound, all 8 distinct reject reasons, non-finite input handling, non-positive step-budget hard-stop, pre-engage `step()` returning `None` (never a spurious zero-vector), tool_l≠tool_r tracking correctness, `rot_scale` rejection.

---

## 8. §12 of the PLAN doc — the exact RL-intervention hook design (already thought through, not implemented)

Direct translation of `GELLO_UR7E_EEF_TELEOP_PLAN.md` §12 ("향후 확장 지점 — 구현하지 않음" = future extension points, not implemented):

> When adding intervention later, there are exactly three places to touch:
> 1. **Swap the caller of `~/eef_engage`/`~/eef_disengage`** from the operator console to an **arbiter node** — the anchor/gate/zero-jump logic is reused as-is; the service contract doesn't change.
> 2. **`~/eef/state`'s `state` field (`ENGAGED` = human is driving)** becomes the intervention-label timestamp source directly — no separate labeling channel needed.
> 3. **The one genuinely new thing needed is an upstream mux/arbiter.** Today `policy_leader_node` (policy) and `gello_publisher_node` (human) are dual-writers to `/gello/joint_states` with **no code-level exclusion — only launch-file convention.** Enforcing that exactly one of them publishes at a time is an unsolved architecture gap **outside this design's scope**.

This maps essentially 1:1 onto the HIL-SERL intervention semantics the project needs (arbiter = the human-intervention detector/switch; `~/eef/state`=ENGAGED = the intervention flag for RLPD replay-buffer labeling), but item 3 (the `/gello/joint_states` mux) is unbuilt and is called out by the plan's own rejected-alternatives table (§11) as a deliberate omission — a standalone upstream re-publisher node was considered and rejected because of a **bootstrap deadlock**: `gello_move_to_start` hard-subscribes `/gello/joint_states` and blocks forever waiting for the first message; an EEF-only-after-engage node would stay silent through that wait, and the engage gate itself requires the bridge to not be paused, which only `gello_move_to_start` releases — circular.

### 8.1 Existing precedent for "a policy commander drives the robot through this same contract" — `gello_policy/gello_policy/policy_leader_node.py`

This node is **not part of the assigned ur_gello_bringup scope but directly answers "how would an RL actor policy programmatically drive the UR7e"**: it already impersonates the physical GELLO leader by publishing the *exact same* `/gello/joint_states` (+ gripper) contract that `gello_publisher_node` uses, so `gello_ur_bridge` + `gello_move_to_start` run completely unmodified downstream. Its own internal state machine — `HOLD` (publish a constant held pose, never queries the policy server; this is the pose `gello_move_to_start` chases to complete handshake) → `EXECUTE` (each tick assembles an observation, calls an ACT policy server over ZMQ, applies safety clamps `angular_deviations`/`positions_near_reference`, publishes) → `FAULT` (stop publishing entirely on any ZMQ error, fail-silent, relying on the bridge's staleness watchdog to halt the arm) — is a working template for a base-policy-drives-the-arm loop, and its `~/start_execution`/`~/hold` Trigger services are a template for the arbiter-triggered engage/disengage pattern §12 describes. **This is joint-mode only** (it writes joint targets, not EEF deltas) — there is no equivalent EEF-mode policy-leader node yet.

---

## 9. Implications for the real UR7e + GELLO HIL-SERL system (what to reuse / redesign / risk)

### Reuse as-is
- `EefDeltaController` (`eef_delta.py`) and `ur_kin.py` — pure numpy, rclpy-free, well-tested (207 tests) — can be imported directly by any Python actor process (RL policy, arbiter) for **offline pre-validation of a candidate action stream** against the exact same gate stack the real bridge enforces, via `scripts/eef_replay.py`'s pattern.
- The **service-based clutch contract** (`~/eef_engage`/`~/eef_disengage`/`~/eef_reclutch`/`~/eef_to_joint`, all `std_srvs/Trigger`) — an arbiter/intervention-detector node can call these directly; no new message types needed. Engage is safe-by-construction (fails closed with zero motion on any gate failure); disengage is always immediate and reuses the daily-validated `~/pause` code path.
- `~/eef/state` JSON as the **intervention-label ground truth** — `state=="ENGAGED"` timestamps are exactly the human-intervention windows HIL-SERL needs for the replay buffer, with zero extra instrumentation.
- The `policy_leader_node.py` pattern (publish into `/gello/joint_states` as a synthetic GELLO) as the template for how the **base policy** drives the robot autonomously in joint mode today — but note it is joint-space output, not EEF-delta output, and has no engage/disengage semantics compatible with the EEF clutch model.

### Must be redesigned
1. **The `/gello/joint_states` mux/arbiter (§12 item 3) does not exist** — this is the actual crux the whole HIL-SERL handover depends on: base policy (autonomous) and human (GELLO) must be **mutually exclusive publishers**, code-enforced, not launch-convention-enforced. Building this is squarely `real_hil_rl/`'s job.
2. **No EEF-mode analog of `policy_leader_node` exists.** For the base policy to drive the robot smoothly in EEF/Cartesian space (recommended, since that's the space the intervention takeover uses), a new node/component must call `~/eef_engage` on its own behalf (as "the policy's clutch"), stream Cartesian(-derived-joint) actions compatible with `EefDeltaController.step()`'s `(q_lead_f, step_eff)` contract, and cleanly hand off to `~/eef_engage` called by the human/arbiter on intervention. Alternatively the base policy could act at the joint level with its own separate `EefDeltaController` instance or reuse the SAME instance across policy/human — needs design (does each takeover re-engage, or does the anchor persist across policy↔human handoff seamlessly?).
3. **Takeover trigger/detection is entirely unbuilt.** Current EEF clutch is 100% manually operator-triggered via a console (`gello_operator_console_node.py`, not read in this pass but referenced in PLAN §4.9). HIL-SERL needs either (a) continue manual trigger (simplest, matches the plan's own recommendation to skip a physical deadman switch initially) or (b) an automatic intervention detector (e.g. GELLO motion/force threshold) — the plan explicitly punts on this ("표준 관행은 명시적 토글"/explicit toggle is standard practice) and flags a foot pedal as future work.
4. **`pos_scale`/`tool_l_xyz_rpy`/`tool_r_xyz_rpy`/`r_align_rpy`/`keepout_json` are all unmeasured placeholders.** None of the "3D pen" geometry has been calibrated on real hardware. This must happen (PLAN's P-1 stage) before EEF mode is trustworthy for real intervention collection — doing HIL-SERL data collection with wrong tool offsets means rotation-only human corrections inject unintended parasitic translation into the recorded action, corrupting the RLPD replay buffer.
5. **Tick-budget risk observed locally (4.436ms worst-case > 4.0ms period)** must be re-benchmarked on the actual real-time control PC; if it doesn't hold at 250 Hz, either the backend needs optimizing or `publish_rate_hz` needs lowering, both of which ripple into the RL action-rate design.

### Risky / unknown (explicitly flagged by the plan itself, unresolved)
- **Collision unawareness is structurally worse in EEF mode than joint mode** (PLAN §6.5, their own words: "EEF 모드는 joint 모드보다 충돌 위험이 높다") — because IK is free to choose elbow/shoulder configuration within the locked branch, the human/policy loses the joint-mode's implicit kinesthetic collision awareness (GELLO's own joint shape visually/physically tracks the robot's). This is called out as **unsolved, mitigated only by keep-out geometry (currently empty), low `v_max`, physical clearance, and operator/E-stop**. For an RL actor that may explore more aggressively than a careful human operator, this risk is amplified — worth a dedicated safety-layer decision before RL closes the loop.
- **`pos_scale` semantics subtlety** (PLAN §3.1 성질2): because GELLO's joint angles are fed through full-size UR7e FK (not a physically-scaled GELLO CAD model), `pos_scale=1.0` does NOT mean "1:1 hand-to-robot," it means "robot EEF motion == joint-mode's EEF motion for the same GELLO joint delta." If GELLO's physical link lengths are a uniform-scale model of UR7e (unverified — PLAN Q1), the *physical* hand-to-robot gain is `1/k` where `k` is the unmeasured scale ratio — this is flagged as a genuine safety issue (a small hand motion could produce an unexpectedly large robot motion, with no reject firing since it's within `v_max` on a per-tick basis) and is unresolved (P-1 measurement task, not yet done per this scope's review).
- **`ur_analytic_ik` (optional faster IK backend) build status on the real robot PC is unknown** — the vendored pure-numpy `analytic` backend in `ur_kin.py` is the safe default and doesn't need it, but if perf requires the faster backend, its buildability is unverified (marked unresolved, PLAN Q4).
- No `ur7e_gello_real.launch.py control_mode:=eef` execution evidence — the plan's own bring-up ladder P6–P11 (all real-hardware stages, starting from `v_max:=0.01` "does not move" verification) shows no artifacts in-repo indicating they've been run.

---

## 10. Exact reusable interface surface for `real_hil_rl/` design

**Services to call from an arbiter/orchestrator (all `std_srvs/Trigger`, node name `gello_ur_bridge`):**
- `~/eef_engage` — request control (human takeover OR base-policy resume); fails closed with zero motion.
- `~/eef_disengage` — release control immediately (always succeeds, no gate).
- `~/eef_reclutch` — re-anchor without dropping to paused (useful mid-session for the base policy to reset zero-delta reference without a full disengage/engage cycle).
- `~/eef_to_joint` — abandon EEF session entirely, return to joint passthrough (manual recovery path only — NOT for routine per-episode handover, since gaps >`resume_chase_max_gap` require the operator to physically re-align).

**Topic to subscribe for intervention labeling / status:**
- `~/eef/state` (`std_msgs/String`, JSON, 10 Hz) — `state` field is `BOOTSTRAP|ENGAGED|HOLD(implicit via reject_reason)|DISENGAGED`; use `state=="ENGAGED"` transitions as intervention on/off edges. Also carries `sigma_min`, `gamma`, `reject_reason`, `joint_gap` — useful as auxiliary RL features/diagnostics (e.g. gate reject rate as a proxy for "policy fighting the safety layer").

**Pure-Python controller class for the RL actor side (no ROS needed to prototype/validate):**
```python
from ur_gello_bringup.eef_delta import EefDeltaController
ctrl = EefDeltaController(cfg)   # cfg = merged base+eef yaml, see eef_replay.build_eef_cfg()
ctrl.engage(q_anchor, q_lead_f_anchor)
q_cmd, info = ctrl.step(q_lead_f, step_eff)   # returns None until engaged; HOLD on any gate reject
```
This is the exact math the real bridge runs — an RL action stream could be validated offline through this same class (as `eef_replay.py` does for recorded human data) before ever driving real hardware, and in principle a policy could drive the SAME controller instance the human clutch uses (shared anchor/state) if the arbiter design chooses that route instead of two separate controller instances with a handoff protocol.

**Topic contract the base policy must speak to appear as "the leader" (joint mode precedent, `gello_publisher_node`'s contract, mimicked by `policy_leader_node.py`):**
- Publish `sensor_msgs/JointState` on `/gello/joint_states` with `name`/`position` covering `UR_JOINT_ORDER = [shoulder_pan_joint, shoulder_lift_joint, elbow_joint, wrist_1_joint, wrist_2_joint, wrist_3_joint]`.
- **No existing EEF-mode equivalent** — if the base policy is meant to drive in Cartesian/EEF space, either (a) convert its action to joint targets and publish there (bridge still does its own joint→EEF-delta math against whatever GELLO/policy leader is live), or (b) build a new component that calls `EefDeltaController` directly and owns its own engage/disengage lifecycle, bypassing `/gello/joint_states` entirely — this is an open design decision for `real_hil_rl/`.
