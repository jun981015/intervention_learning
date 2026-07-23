# real_hil_rl/

Real-world **HIL-SERL** (human-in-the-loop SAC/RLPD) on a **UR7e + GELLO** leader arm for
the task *"put the right banana in the pot"*. A base policy drives the arm autonomously;
the operator takes over at any moment via the passive GELLO arm with bumpless
(zero-jerk) handover in both directions; every stored transition carries an
`is_intervention` flag and the **executed** action, and a SAC/RLPD learner improves the
policy online from a pretrained-classifier sparse reward.

This package is a thin real-robot layer over the `hilrl` core
(`../mujoco_hil_rl`, consumed as a path dependency — no code copying).

## Status

**M0 (foundation) — scaffolding + frozen contracts only.** Every module under
`src/realhil/`, `ros2/`, and `scripts/` is a STUB (`NotImplementedError` + `TODO(Mx)`
tags). The frozen interfaces live in **[CONTRACTS.md](CONTRACTS.md)** and must not drift.
Logic lands in M1–M7 (see below).

## The frozen contract in one breath (see [CONTRACTS.md](CONTRACTS.md))

- **Action space is 7D**: `[dx, dy, dz, wx, wy, wz, g]` — TCP position delta + axis-angle
  rotation delta (6 continuous, tanh) + discrete gripper `g ∈ {close, stay, open}`.
  `step_size = 0.05 m`, 30 Hz.
- **Executed-action storage rule**: the buffer stores the FK-achieved delta for *every*
  step (policy and intervention alike) — the single most important invariant.
- **Step-validity masking**: handover/pause/fault/reset/pending-success ticks never enter
  the buffer.
- **ZMQ wire** (msgpack): actor ↔ ROS gateway; `action`/`executed_action` are float32[7].
- **Master clock** = cam1 frame stream (30 Hz), per-sensor freshness guard.
- **Observation**: `state` float32[7] (UR q1..q6 + grip), `cam1`/`cam2` 128×128 full-frame
  resize (no crop).

## Layout (DESIGN §4.3)

```
real_hil_rl/
├── README.md, CONTRACTS.md          # this file + the frozen interface contract
├── pyproject.toml                   # pkg "realhil": hilrl (path dep), torch, pyzmq, numpy
├── docs/                            # DECISIONS.md (authoritative), DESIGN.md, research notes
├── artifacts/                       # rescued HIL-SERL bundle (payloads git-ignored; manifest.sha256)
├── configs/                         # train_banana_ur7e.json (authored M1); see configs/README.md
├── src/realhil/
│   ├── __init__.py                  # frozen 7D action/obs constants
│   ├── config.py                    # RobotCfg/GatewayCfg/CameraCfg/ArbiterCfg + hilrl config
│   ├── kinematics.py                # FK (port of joint_to_ee.py) + branch-locked IK
│   ├── env/{gateway_client,ur7e_env,obs,wrappers}.py
│   ├── reward/classifier.py         # rescued success classifier
│   └── run/{actor.py, learner.py}   # actor = FORK of hilrl actor; learner = thin main
├── ros2/                            # rclpy nodes — py3.10-compatible syntax (robot PC)
│   ├── hil_gateway_node.py          # muxes + arbiter + branch-locked IK + ZMQ server + clamps
│   ├── hil_ui_node.py               # PyQt5 panel
│   ├── session_recorder.py          # full-res rosbag recorder
│   ├── mock_bridge_node.py          # fake bridge for robot-free tests
│   └── launch/hil_bringup.launch.py # gello topic remaps (joint + gripper mux)
├── scripts/                         # rescue/fetch, convert_offline_buffer, validate_demos,
│                                    #   bc_warmstart, replay_gate_check, eval_policy
└── tests/                           # pytest, zero hardware (fake gateway, scripted schedules)
```

The `gello_software` submodule lives at the **repo root** (`../gello_software`), NOT
inside this package — HIL-SERL code never goes inside it (only launch-file topic remaps,
which live in `ros2/`).

## Environment setup

Two environments (documented fully **after** the robot PC's ROS distro/python is verified —
see [CONTRACTS.md §8 "Robot-PC environment facts"](CONTRACTS.md), currently a blocking
TODO):

1. **`realhil-env`** (dev/GPU box — verified **Jazzy / py3.12.3**): `torch`, `hilrl`
   (path dep, installs WITHOUT the simulator — `[sim]` extra not needed), `realhil`,
   `pyzmq`, `numpy`; `[lerobot]` extra for dataset scripts, `[dev]` for pytest.
   ```bash
   pip install -e real_hil_rl[dev]        # brings hilrl (no mujoco/gym-hil), torch, pyzmq
   pytest real_hil_rl/tests               # M0 skeleton tests pass; stubs collect cleanly
   ```
2. **Robot PC system ROS env** (distro/python **TBD** — the branch name says "humble"
   but that is stale; the dev box is Jazzy/py3.12): `rclpy`, `pyzmq`, `PyQt5`, `numpy`;
   the gateway imports `ur_gello_bringup` pure-python modules via PYTHONPATH / colcon
   overlay. Gateway code (`ros2/`) stays py3.10-compatible regardless.

## Milestone map (DESIGN §8)

| Milestone | Delivers | Hardware |
|---|---|---|
| **M0** | rescue + facts + scaffolding + **frozen contracts** (this) | none |
| **M1** | offline 7D data path (`convert_offline_buffer`, `validate_demos`), full config, learner-only training, resume + critic_pretrain (in hilrl) | none |
| **M2** | reward classifier eval + AND-gate; BC warm-start (learner-side load) | none |
| **M3** | actor stack vs **fake gateway** (full RL loop, no ROS) | none |
| **M4** | ROS gateway vs **mock** hardware (muxes, arbiter, branch-locked IK, 30 Hz gate) | none (real ROS graph) |
| **M5** | PyQt5 intervention UI | none |
| **M6** | hardware bring-up ladder (calibration → EEF mode → arbiter → data → classifier hardening) | **robot** |
| **M7** | full online HIL-SERL run | **robot** |

Design principle: **every milestone before M6 runs with zero robot hardware.**

## Authority order

`docs/DECISIONS.md` (user-confirmed) **overrides** `docs/DESIGN.md`. The biggest override:
**action space is 7D**, not the DESIGN's recommended 4D v0. CONTRACTS.md already reflects
this.
