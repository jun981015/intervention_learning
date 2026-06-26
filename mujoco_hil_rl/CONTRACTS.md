# CONTRACTS — frozen by M1 (core + scaffold)

Everything here is the contract the parallel coders (M2–M5) build against. If
lerobot CODE contradicts this doc for a **data format**, the lerobot code wins
and this doc is updated; for **architecture**, this doc wins.

## Module ownership

| Module | Owner | Builds |
|---|---|---|
| `core/` | **M1 (done)** | `constants.py`, `types.py`, `interfaces.py`, `normalize.py`, `config.py` |
| `rlpd/` | M2 | networks (resnet10 encoder, MLP, gaussian actor, critic ensemble, discrete critic) + SAC algorithm |
| `rlpd/` | M3 | replay buffer (DRQ), online/offline mixer, trainer loop, checkpoint I/O |
| `sim/` | M4 | gym_hil env factory + raw→LeRobot obs conversion |
| `teleop/` | M4 | `InputDevice` impls: keyboard / gamepad / scripted |
| `intervention/` | M4 | `InterventionWrapper` (gate) + buffer routing |
| `transport/` | M5 | gRPC actor↔learner (ported from lerobot `transport/`) |
| `run/` | M5 | `actor.py`, `learner.py` entry points |

## Key constants (`core.constants`)

Obs/action keys keep lerobot names **verbatim** — buffer/DRQ code matches
`key.startswith("observation.image")`, so never rename:

```
observation.state             # (18,) state vector
observation.images.front      # (3, H, W) float [0,1]
observation.images.wrist      # (3, H, W) float [0,1]
observation.environment_state # optional
action
```

`DISCRETE_DIMENSION_INDEX = -1` — the gripper is always the LAST action dim.

## BatchTransition schema (buffer/mixer → `Agent.update`)

```python
BatchTransition = {
    "state":              dict[str, Tensor],   # LeRobot obs keys, batched (B, ...)
    "action":             Tensor (B, A),       # full action incl. discrete gripper tail
    "reward":             Tensor (B,),         # float
    "next_state":         dict[str, Tensor],
    "done":               Tensor (B,) float,   # already cast to float in sample()
    "truncated":          Tensor (B,) float,
    "complementary_info": dict | None,         # may hold {"discrete_penalty": Tensor (B,)}
}
```

SAC `update()` additionally derives, per forward batch (NOT stored in buffer):
`observation_feature`, `next_observation_feature` (cached encoder outputs when
the vision encoder is frozen). The discrete (gripper) critic reads
`complementary_info["discrete_penalty"]`; `reward_discrete = reward + discrete_penalty`.

Action split inside SAC: continuous = `action[:, :-1]`, discrete = `round(action[:, -1:]).long()`.

## Env obs + info contracts

Raw gym_hil obs (pre-wrapper):
```
obs = {"agent_pos": (18,) f32, "pixels": {"front": (H,W,3) uint8, "wrist": (H,W,3) uint8}}
```
M4 sim converts to LeRobot-keyed dict (images → float[0,1] CHW).

Post-wrapper `info` (after `InterventionWrapper`):
```
info = {
    "is_intervention": bool,
    "teleop_action": np.ndarray (4,) | None,   # [dx, dy, dz, gripper∈{0,1,2}]
    "succeed": bool,
    "discrete_penalty": float,
    "rerecord_episode": bool,
}
```

## Normalizer usage points (`core.normalize.Normalizer`)

Buffer stores **RAW** obs (images float[0,1] CHW, raw state, raw action). Normalize at:
1. **Actor inference** — `normalize_obs(obs)` before `Agent.select_action`. After
   the policy returns an action, `unnormalize_action` the **continuous part only**
   (last/gripper dim passes through).
2. **Trainer sampling** — normalize obs of each sampled batch before `Agent.update`.

Modes (from config): `VISUAL=MEAN_STD`, `STATE=MIN_MAX`, `ENV=MIN_MAX`, `ACTION=MIN_MAX`.
MIN_MAX maps to `[-1, 1]`. Missing keys are no-ops.

## Wrapper stack order (M4)

Apply in this exact order (inner → outer):
```
Base gym_hil env
  → GripperPenalty            # adds discrete_penalty into info
  → EEAction(use_gripper=True) # end-effector action interface
  → InterventionWrapper        # human gate; sets is_intervention / teleop_action / succeed
  → PassiveViewer              # optional MuJoCo viewer
  → TimeLimit                  # control_time_s * fps steps
```

## Action-recording rule (M5)

For each env step, the action **stored in the buffer** is:
```
stored_action = info["teleop_action"]  if info["is_intervention"]  else policy_action
```
i.e. when the human intervenes, learn from the human's post-step action, not the
policy's proposed action.

## Empty-offline-buffer policy

The mixer samples online-only until offline/demo data exists (no demos.pt loaded
AND no human intervention yet). Once intervention/demo transitions are present,
mix per `buffer.online_ratio` (default 0.5). Do not sample an uninitialized buffer
(`buffer.sample` raises on empty).

## RLPD research knobs (exposed in config)

`algorithm.utd_ratio`, `algorithm.num_critics`, `algorithm.num_subsample_critics`,
`buffer.online_ratio`. The user's gym_hil baseline uses `utd_ratio=2, num_critics=2,
num_subsample_critics=null, online_ratio=0.5`. Original RLPD uses UTD=20 / ensemble=10.
