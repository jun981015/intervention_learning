# Research 07 — Policy deploy path, ZMQ split, camera pipeline (gello_policy)

Scope root: `/home/theo_lab/gello_software/ros2_ur_ws/src/gello_policy/`
Related: `/home/theo_lab/gello_software/ros2_ur_ws/src/ur_gello_bringup/`,
`/home/theo_lab/gello_software/docs/ros2/GELLO_UR7E_ACT_DEPLOY.md`

## 1. The "synthetic leader" architecture

`policy_leader_node.py` (`gello_policy/gello_policy/policy_leader_node.py`, class
`PolicyLeaderNode`, py3.10 rclpy) impersonates the physical GELLO leader arm. It
publishes the **exact same** topics `gello_publisher_node` (the real GELLO driver in
`ur_gello_bringup`) does:

- `/gello/joint_states` (`sensor_msgs/JointState`, position-only, UR order) — line 173
- `/robotiq_gripper/command_percent` (`std_msgs/Float32`, 0=open..1=closed, identity
  mapping, no threshold/binarize) — line 174

Because the contract is bit-identical, everything downstream — `gello_ur_bridge_node`
(EMA/One-Euro filter, slew clamp, 250 Hz upsample), `gello_move_to_start_node`
(handshake), `robotiq_gripper_modbus_node` — runs **completely unmodified**, whether
the "leader" is a human hand on GELLO or a policy process. This is the single biggest
reusable asset for HIL-SERL: the entire safety/actuation stack (staleness watchdog,
slew-rate cap 0.625 rad/s sustained, soft-start ramp, move-to-start chase/dwell) is
leader-agnostic by construction.

Node state machine: HOLD (boot default, publishes fixed `start_pose` motionless) →
EXECUTE (operator calls `~/start_execution` Trigger service; each tick assembles obs,
ZMQ-queries the policy server, applies two safety clamps, publishes) → FAULT (any ZMQ
timeout/error/`ok:false` → **stops publishing entirely**, fail-silent, relies on the
bridge's 0.5s staleness watchdog to halt the arm — never holds a stale target).
`~/hold` Trigger drops back to HOLD, freezing the **live** pose (not `start_pose`) and
holding the **last commanded gripper value** (does not re-open mid-grasp) —
`policy_leader_node.py:336-358`.

Two safety clamps applied every EXECUTE tick, in order (`_tick_execute`,
`policy_leader_node.py:516-538`):
  (a) clip each of the 6 joints to `joint_limits_lo/hi` = the 1.2x dataset envelope
      (`config/joint_safety_limits.json`) — OOD guard;
  (b) clip so `|target - live_q| <= max_dev_rad` (default 0.5 rad) — bounds any
      single-step jump from the actual live pose.
Gripper output is clamped to [0,1] only (`policy_leader_node.py:551-552`), no
threshold — `gello_gripper_bridge` is deliberately **not launched** in the ACT/FM/
Diffusion launch files so `policy_leader_node` is the sole gripper-command writer
(avoids dual-writer / invert-hazard bugs that exist in `gello_gripper_bridge_node`).

Arming gate `_try_start_execution` (`policy_leader_node.py:360-413`) refuses unless:
live pose within `START_GATE_RAD=0.1` rad of `start_pose` (wrap-aware via
`angular_deviations`/`positions_near_reference` in `gello_policy/joint_angles.py`,
`nearest_equivalent(angle, ref) = ref + math.remainder(angle-ref, 2*pi)`), AND the
full fresh obs set (joint_states + grip_pos + cam1 + cam2, each ≤ `obs_timeout_s` old)
is present, AND the ZMQ RESET round-trip succeeds.

## 2. The ZMQ split (ROS2 Humble py3.10 ↔ lerobot py3.12)

Two OS processes, joined by **ZMQ REQ/REP over localhost only**, because `lerobot`
needs Python ≥3.12 while ROS2 Humble's `rclpy` is built for py3.10 — they cannot share
one interpreter. This is a deliberate, documented architectural decision (README
"Architecture" section + `docs/ros2/GELLO_UR7E_ACT_DEPLOY.md` §1), not an accident:

```
ACT/FM/Diffusion server (py3.12, torch+lerobot 0.6.1)  <—ZMQ REQ/REP, localhost—>  policy_leader_node (py3.10, rclpy)
```

- Client: `policy_leader_node` holds a `zmq.REQ` socket (`_connect_socket`,
  `policy_leader_node.py:247-261`). `RCVTIMEO`/`SNDTIMEO` = `act_timeout_s*1000`ms.
  REQ's strict lockstep means a timed-out recv leaves the socket unusable, so the node
  **tears down and rebuilds the socket on every failure** (`_zmq_roundtrip`).
- Server: each policy server (`act_server.py`, `fm_server.py`,
  `policy_server/diffusion_server.py`) runs a blocking `zmq.REP` loop
  (`serve()`), single-threaded, one request in flight at a time — inherently
  synchronous/blocking, no async serving.
- Wire protocol (`policy_server/zmq_protocol.py`, mirrored by pure-python
  `gello_policy/obs_assembler.py` on the py3.10 side — **no cross-venv import**, the
  string literals are just kept in sync by convention):
  - `reset`: req `[{"cmd":"reset"}]` → rep `[{"ok":true}]`
  - `act`: req `[{"cmd":"act","state":[7 floats]}, <cam1 jpeg>, <cam2 jpeg>]` → rep
    `[{"ok":true,"action":[7 floats]}]` or `[{"ok":false,"err":"..."}]`
  - `STATE_DIM=7` = 6 joints (rad, UR order) + grip_pos (0..1);
    `ACTION_DIM=7` = 6 joints + grip_cmd (0..1). Ports: ACT=5591, Diffusion/FM=5592
    (`config/*.yaml`, so ACT and Diffusion/FM can coexist but not two of the same).
- Default host `127.0.0.1`; overridable via `act_host`/`act_port` ROS params. **No
  auth, no TLS** — fine for localhost-only, would need hardening if ever exposed.
- A parallel **gRPC WIP path** (`remote_diffusion_client.py`/`_pb2*.py`,
  `policy_server/remote_diffusion_server.py`) exists for a *different* venv split
  (offloading diffusion inference to a separate GPU machine over SSH tunnel). It is
  explicitly marked "has never driven the physical arm" (README lines 33-75). Notably
  it already solved the "non-blocking worker + latest-only queue" problem HIL-SERL
  will also need (see §5) — `_grpc_worker` runs the RPC on a background thread so the
  30 Hz rclpy timer never blocks on it; the ZMQ REQ path, by contrast, **blocks the
  single rclpy thread** inside `_zmq_roundtrip` (confirmed by `diffusion_deploy.yaml`
  comments: "the node is single-threaded, so during a refill tick it BLOCKS inside
  the ZMQ round-trip and cannot service camera callbacks").

## 3. RealSense camera pipeline — resolution at each stage

- **Capture**: two RealSense D435 (`serial 147122072740`, cam1) / D435iF
  (`serial 243222072700`, cam2), launched via `realsense2_camera`'s `rs_launch.py`,
  bound **by serial** (must be quoted — an all-digit `serial_no` string gets coerced
  to int by the ROS2 launch CLI parser otherwise, killing the node — README/doc
  troubleshooting). Color profile **1280x720x30** for both (must match).
- **Topics consumed by `policy_leader_node`** (README topics table,
  `policy_leader_node.py:107-108,183-184`):
  `/cam1/cam1/color/image_raw/compressed`, `/cam2/cam2/color/image_raw/compressed`
  (`sensor_msgs/CompressedImage`). The node does **zero** image processing — it just
  stores `bytes(msg.data)` (raw JPEG, still 1280x720) and forwards it unmodified over
  ZMQ as a raw byte frame (`_on_cam1`/`_on_cam2`, `build_act_request` in
  `obs_assembler.py`). `camera_width`/`camera_height` ROS params (default 1280x720)
  exist only for the gRPC path's `ServerContract`/`ImageSnapshot` metadata, not used
  to resize anything on the ROS side.
- **Resize happens only on the py3.12 server side**, in
  `policy_server/image_preprocess.py::decode_jpeg_to_rgb_float_chw`:
  `cv2.imdecode` (BGR uint8 HWC) → `cv2.cvtColor` BGR→RGB → float32 CHW /255 →
  **`torchvision.transforms.v2.Resize(size=[360, 640])`** (bilinear + antialias,
  matching the training-time `eval_offline.build_image_transforms()` transform
  byte-for-byte). So the answer to "what resolution reaches the policy": **the wire
  format is full 1280x720 JPEG; the tensor the ACT/Diffusion net actually sees is
  360x640 (H,W), 3x360x640 CHW, RGB, [0,1] float32.** This resize/BGR→RGB step is
  explicitly **not** part of the saved HF preprocessor (`policy_preprocessor.json`
  only does rename→batch→device→normalize) — doing it wrong (e.g. feeding 720x1280
  raw, or leaving BGR) degrades the policy **silently, without erroring**
  (documented pitfall in README + deploy doc §7/§9).
- The **FM server is the exception**: `fm_server.py` does **NOT** apply the 360x640
  resize — the FM policy resizes internally to `config.image_resize_shape` = `[224,
  224]` (`policy_server/image_preprocess_fm.py`), so FM consumes native-resolution
  RGB frames and does its own resize inside the model's processor pipeline.
- Camera freshness is safety-gated: `obs_timeout_s` (0.5s ACT / 0.7s Diffusion)
  bounds cam1/cam2/joint_states/grip_pos staleness in EXECUTE; a frozen camera drives
  the node to FAULT, not a degraded inference.
- Physical camera-role assumption is baked into the trained policy and is a silent
  failure mode: cam1 must be the tripod/scene view, cam2 the close-up — swapped
  serials degrade the policy with no error (deploy doc §2 warning, §9 troubleshooting).

## 4. Control loop rate / latency chain

- **`policy_leader_node` timer**: single rclpy timer at `publish_rate_hz=30.0` Hz
  drives both the arm-target publish and the gripper publish every tick
  (`policy_leader_node.py:224-231`). Doc: "30Hz 발행은 협상 불가" (non-negotiable) —
  the dataset was recorded at 30 Hz and the downstream bridge filter tuning assumes a
  ~30 Hz leader.
- **`gello_ur_bridge`**: upsamples the 30 Hz leader stream to **250 Hz**
  (`publish_rate_hz: 250.0` in the yaml configs) via One-Euro filter + EMA, then
  slew-clamps at `max_step_rad=0.0025` rad/cycle → **0.625 rad/s sustained** ceiling
  (worst-case 2-coalesce burst 2.5 rad/s, ~20% margin under the 3.14 rad/s UR driver
  limit). This ceiling is completely independent of and unaffected by the policy —
  it's the hard physical speed governor regardless of who the "leader" is.
  Staleness watchdog on the bridge: 0.5s (ACT) / 0.8s (Diffusion, widened).
- **Inference latency / receding horizon**: ACT re-runs its transformer only every
  `n_action_steps` (`k`, default **30** = 1.0s at 30Hz) ticks — in between it just
  pops the cached action-chunk queue (`policy.select_action`, ACT's internal deque,
  requires `temporal_ensemble_coeff=None`, asserted at load). ACT forward is quoted
  as 10-50ms on CUDA, well inside the 30ms/tick budget, so `k` can be tuned down to
  10-15 for snappier reaction without risk of blowing the tick budget (deploy doc §7
  cadence-tuning guidance). Diffusion refill is much heavier: a full DDIM-N denoise
  loop through the U-Net per refill; default N=10 (overridden from trained DDPM/100 —
  `diffusion_server.py` mutates `PreTrainedConfig.noise_scheduler_type="DDIM"` +
  `num_inference_steps=10` **before** `from_pretrained`, because reusing DDPM/100
  verbatim would be ~10x slower). `act_timeout_s` widened to 0.6s for Diffusion vs
  0.5s for ACT; `obs_timeout_s` deliberately kept **above** `act_timeout_s` (0.7 >
  0.6) so the ZMQ timeout, not the obs-freshness watchdog, is the primary/clean FAULT
  owner (documented ordering invariant, both in `diffusion_deploy.yaml` comments and
  `REMOTE_DIFFUSION_ARCHITECTURE.md` §"Accepted shared-path changes" #2). Real
  numbers from the remote-diffusion runbook: ~130ms per remote inference refill over
  gRPC+SSH tunnel, ~17ms cached (action-queue pop); on the fake-hardware gRPC gate,
  `/gello/joint_states` published at ~9.8-10 Hz (not the full 30 Hz) because the gRPC
  worker only produces a new action when its async round-trip completes — this is a
  concrete precedent for "control rate can silently drop below 30 Hz when inference
  can't keep up," directly relevant to RL actor+learner design.
- **The rclpy process is single-threaded and blocking on the local ZMQ REQ path**:
  during `_zmq_roundtrip`, the node cannot service camera/joint_state callbacks, so
  observation timestamps effectively "freeze" for the round-trip duration — this is
  explicitly why `obs_timeout_s` had to be widened for Diffusion (see
  `diffusion_deploy.yaml:76-84` comment). This blocking-single-thread design is a risk
  for RL: any learner-triggered synchronous call on this thread (e.g. weight reload)
  would eat into the 30ms tick budget.

## 5. Integration points / mismatches for HIL-SERL (actor + learner, async updates)

**The repo already has a named forward plan** — `docs/ros2/GELLO_UR7E_ACT_DEPLOY.md`
§10 "HIL-SERL으로 가는 길" (Korean, "path to HIL-SERL"):
> "This package will later be extended to HIL-SERL. The heavy RL parts (actor/learner,
> replay buffer, EE-delta processors) continue to sit **unpatched** on lerobot's py3.12
> side; the ROS side only gains one new node, **`policy_mux_node`**, which arbitrates
> between the real GELLO leader (human intervention) and the policy stream. For the
> UR7e this needs a custom `lerobot.Robot` subclass whose `send_action`/
> `get_observation` speak this same ZMQ protocol, plus a `Teleoperator` shim exposing
> the GELLO leader as an intervention device (both registered via draccus
> `ChoiceRegistry` plugins — no lerobot fork needed)."
This doc references a **`DEPLOY_REPO_DECISION.md` §5** for "full rationale and risk" —
**that file does not exist anywhere in `/home/theo_lab/gello_software` on disk** (only
referenced from README + this doc); either lost, never committed, or exists only on
another branch/machine. Flag this as a gap — the design rationale it's supposed to
contain (why this `policy_mux_node` shape, what risks were already identified) is
currently undocumented/unrecoverable from this checkout.

**Reusable as-is:**
- Whole safety/actuation stack below `/gello/joint_states` +
  `/robotiq_gripper/command_percent` (bridge slew/One-Euro/staleness, move-to-start
  handshake, Robotiq Modbus) — leader-agnostic by construction, exercised identically
  under both human-GELLO and synthetic-policy leaders already.
- The synthetic-leader pattern itself: an RL "actor" node can be a third kind of
  leader publishing the same two topics, gated by the same HOLD/EXECUTE/FAULT state
  machine and the same two safety clamps.
- The py3.10/py3.12 ZMQ split pattern generalizes: a py3.12 RLPD actor process can
  keep serving actions the same way ACT/Diffusion/FM servers do today.
- `image_preprocess.py`'s byte-parity resize is the correct place to hook a
  HIL-SERL-side image transform if the RL policy needs a different resolution.

**Must be redesigned:**
- **No `policy_mux_node` exists yet** — today there is exactly one leader source at a
  time, selected by which launch file you run (real GELLO teleop vs
  `policy_leader_node`). HIL-SERL's core requirement — bumpless handover *between* a
  live human-GELLO intervention and a live autonomous policy, at arbitrary moments,
  mid-episode — has zero existing implementation. This is the single largest net-new
  piece of ROS code needed, exactly matching the user's "who's the leader right now"
  UI/control-handover requirement.
- **Blocking ZMQ REQ/REP is unfit for an async learner.** The current pattern is
  fully synchronous request/response tied to the 30 Hz rclpy timer thread; RLPD needs
  the actor to keep running while a learner asynchronously updates weights/pushes new
  checkpoints and while replay-buffer writes happen off the hot path. The existing
  gRPC worker (`remote_diffusion_client.py`, background thread + latest-only
  submit/take_result semantics, explicit "queued stale observations are forbidden —
  the worker does not replay stale requests") is a much closer architectural template
  for the actor-side of HIL-SERL than the ZMQ REQ path, even though it's currently
  scoped only to remote diffusion inference. Recommend building the RL actor's
  observation/action link on this non-blocking pattern rather than the blocking ZMQ
  REQ/REP one.
- **No replay-buffer / transition-logging hook anywhere in this package.**
  `policy_leader_node` does not persist observations/actions/rewards/done flags; that
  lives entirely in `gello_recorder` (separate package, out of this scope) for
  demonstration recording, not intervention-transition logging for RLPD. A HIL-SERL
  actor needs a new online transition writer distinguishing policy-authored vs
  human-intervention-authored transitions (with the intervention flag) per HIL-SERL's
  core mechanic — nothing here currently tags "who acted."
- **Joint-space, not EEF-space, is what this deploy path speaks end-to-end.** State/
  action are the 7-D `[q1..q6 rad, grip]` joint contract throughout (matches the
  `banana_in_pot_lerobot_v3` joint-space training dataset); an
  `banana_in_pot_ee_lerobot_v3` EE-space dataset variant is referenced (deploy doc §3)
  but **no EE-space deploy path exists in `gello_policy`** — no server, no leader-node
  EE mode. If HIL-SERL's base policy or intervention takeover wants EEF-relative
  control (per the user's bumpless-takeover design), it must be built fresh; nothing
  in this package operates in EEF space today. (Note: `ur_gello_bringup` *does*
  already have EEF machinery for human-GELLO teleop —
  `ur_gello_bringup/eef_delta.py`'s `EefDeltaController`, an anchor/latch/delta
  SE(3) reference-governor controller with `engage()`/`step()` — i.e., the exact
  "latch an anchor once, then apply relative deltas" bumpless-handover primitive the
  user wants, and `docs/ros2/GELLO_UR7E_EEF_MODE.md` / `GELLO_UR7E_EEF_TELEOP_PLAN.md`
  document it — but this is teleop-only plumbing in `ur_gello_bringup`, not wired into
  `policy_leader_node` or any policy server at all. This is the most directly relevant
  existing code for the user's "3D pen" bumpless-takeover idea and should be studied
  closely by whichever agent owns the takeover/handover design.)
- **Single in-flight request, single robot.** The REQ/REP protocol has no session/
  episode identifiers beyond implicit reset-then-act ordering (contrast with the gRPC
  path's explicit request/session IDs and staleness checks). An actor+learner system
  wants explicit episode boundaries, request IDs, and the ability to distinguish a
  genuinely new action from a replay of a stale one — the local ZMQ protocol has none
  of that; the gRPC contract (`proto/remote_diffusion.proto`) already does and is the
  better base to extend.
- **No mechanism to hot-swap/update the policy weights while running.** Each server
  loads one checkpoint at process start (`from_pretrained`); RLPD's learner needs to
  push updated weights into the running actor periodically. Nothing here supports
  that — would need either periodic checkpoint-reload-from-disk polling or an
  in-process weight-sync channel, neither of which exists.
- **Camera pipeline is push/synchronous-latest, not a ring buffer.** `policy_leader_
  node` only ever holds the single most recent JPEG per camera (`_cam1_jpeg` overwrite
  in `_on_cam1`); no frame history. Fine for a Markovian reactive policy, but if the RL
  observation needs any temporal stacking beyond what's baked into the checkpoint's own
  `n_obs_steps` handling, that has to be added.

**Risky / unknown:**
- Task performance itself is **unvalidated** — the ACT deploy doc (§8, updated
  2026-07-08) is explicit that the first real end-to-end autonomous attempt did **not**
  complete the grasp; success rate is "not yet measured." Any HIL-SERL online-RL loop
  built on top of this base policy should expect a high early intervention rate by
  design, not as a bug.
- Diffusion/FM servers' heavier, more variable per-tick latency (DDIM refill, Euler
  ODE integration) interacts badly with a fixed 30 Hz actor loop if RLPD's actor
  needs tighter timing guarantees than the current fault-tolerant-but-loose model
  (30 Hz "non-negotiable" nominal, but the gRPC gate observed sustained ~10 Hz in
  practice under slow inference) — worth benchmarking whatever RL policy network is
  chosen against this 30ms/tick budget before committing to synchronous per-tick
  inference in the new actor.
- `DEPLOY_REPO_DECISION.md` (referenced twice as the authoritative design rationale
  for exactly this HIL-SERL integration) is **missing from the checkout** — treat
  claims about "why this shape" from the docs as directional, not verified, until
  that file is located or reconstructed.

## Key files (file:line references)

- `gello_policy/gello_policy/policy_leader_node.py` — synthetic leader, state
  machine, both safety clamps (`_tick_execute` L464-555), ZMQ client (L246-274)
- `gello_policy/gello_policy/obs_assembler.py` — pure wire-format helpers, UR joint
  order (L24-31), request/reply framing
- `gello_policy/policy_server/zmq_protocol.py` — canonical wire constants
  (STATE_DIM=7, ACTION_DIM=7, ports)
- `gello_policy/policy_server/act_server.py` — `ACTInferenceEngine`, n_action_steps=30
  receding horizon, warmup, `resolve_device` (refuses silent CPU fallback)
- `gello_policy/policy_server/diffusion_server.py` — DDIM override before
  `from_pretrained`, widened timeouts
- `gello_policy/policy_server/fm_server.py` — generic policy-class resolution via
  draccus/factory, Euler ODE, internal 224x224 resize (no external resize step)
- `gello_policy/policy_server/image_preprocess.py` — 360x640 resize + BGR→RGB, the
  byte-parity-critical step not covered by the saved HF preprocessor
- `gello_policy/config/act_deploy.yaml`, `config/diffusion_deploy.yaml` — all
  numeric knobs (timeouts, slew, joint limits) in one place per variant
- `gello_policy/gello_policy/remote_diffusion_client.py` +
  `policy_server/remote_diffusion_server.py` +
  `REMOTE_DIFFUSION_ARCHITECTURE.md` — non-blocking worker pattern, closest existing
  template for an async RL actor
- `docs/ros2/GELLO_UR7E_ACT_DEPLOY.md` §10 — the repo's own (thin) HIL-SERL forward
  plan (`policy_mux_node`, custom `lerobot.Robot`/`Teleoperator` shim)
- `ur_gello_bringup/ur_gello_bringup/eef_delta.py` — existing anchor/delta/governor
  EEF teleop controller (`EefDeltaController.engage/step`) — closest existing
  bumpless-handover primitive, not currently connected to any policy path
- `ur_gello_bringup/ur_gello_bringup/gello_ur_bridge_node.py` — slew clamp
  (max_step_rad=0.0025 @ 250Hz = 0.625 rad/s), One-Euro filter, staleness watchdog
