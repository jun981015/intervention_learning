"""realhil.config — real-robot config, extends the hilrl config (DESIGN §4.3, §4.7).

Responsibility: parse ``configs/train_banana_ur7e.json`` into (a) the stock
``hilrl.core.config.TrainConfig`` (all the SAC/RLPD/buffer/env knobs — full §4.7 port)
plus (b) the realhil-only extensions carried under the JSON ``_realhil`` block:
``RobotCfg, GatewayCfg, CameraCfg, ArbiterCfg``, ``v_max_policy``, ``rot_step_size``,
``step_size``, and the M2 placeholders ``critic_pretrain_steps`` / ``bc_warmstart_path``.

hilrl's JSON loader drops keys beginning with ``_`` (forward-compat), so the ``_realhil``
block is invisible to ``hilrl.load_config`` and parsed here instead — one config file,
two consumers, no schema collision.

``hilrl`` is imported lazily inside ``load_config`` so this module stays importable in
the lerobot / gateway environments (where the scripts only need the dataclasses).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class CameraCfg:
    """cam1 (D435) + cam2 (D435iF) topics/serials — frozen rig (DESIGN §5).

    Placement is NOT to be changed (domain-shift hazard). Master clock = cam1 frame
    stream (CONTRACTS.md §4).
    """

    cam1_topic: str = "/cam1/color/image_raw/compressed"
    cam2_topic: str = "/cam2/color/image_raw/compressed"
    image_hw: tuple[int, int] = (128, 128)  # full-frame resize, no crop


@dataclass
class RobotCfg:
    """UR7e joint/workspace envelope for safety clamps (DESIGN §3.3)."""

    fixed_reset_joint_positions: list[float] = field(default_factory=list)
    end_effector_bounds: dict[str, list[float]] = field(default_factory=dict)
    max_deviation_rad: float = 0.5


@dataclass
class ArbiterCfg:
    """Take-over/hand-back state-machine + bridge service knobs (DESIGN §3.4/§3.5)."""

    resume_align_tol: float = 0.08  # NOTE: gello eef code default is 0.05 — M4 asserts
    #                                 the config layer actually loads 0.08 (§3.5).
    engage_retry_hz: float = 5.0
    pending_success_veto_s: float = 3.0


@dataclass
class GatewayCfg:
    """Gateway process knobs: master clock, freshness, speed ceiling (DESIGN §4.1)."""

    control_hz: int = 30
    v_max_policy: float = 0.08  # ONE shared speed ceiling (= human-path v_max), §3.2.
    #                             Ramped together toward ~0.3 m/s in M6.
    frame_wait_ms: float = 40.0  # bounded REQ park until a new cam1 frame lands (§4.1c)
    freshness_skew_ms: float = 50.0  # per-sensor stamp disagreement -> step_valid=false
    freshness_age_ms: float = 100.0
    zmq_endpoint: str = "tcp://127.0.0.1:5557"
    camera: CameraCfg = field(default_factory=CameraCfg)
    robot: RobotCfg = field(default_factory=RobotCfg)
    arbiter: ArbiterCfg = field(default_factory=ArbiterCfg)


@dataclass
class RealhilConfig:
    """Merged config: the hilrl ``TrainConfig`` + realhil extensions.

    ``train`` is the stock ``hilrl.core.config.TrainConfig`` (typed as ``object`` here to
    avoid a module-level hilrl import). ``gateway`` holds the ROS-side knobs; the scalars
    below are the 7D-action-space + B+ warm-start knobs the learner/actor read directly.
    """

    train: object                       # hilrl.core.config.TrainConfig
    gateway: GatewayCfg = field(default_factory=GatewayCfg)
    step_size: float = 0.05             # m/tick, position normalization (DECISIONS #21)
    rot_step_size: float = 0.12         # rad/tick, axis-angle normalization (M1, CONTRACTS §1)
    v_max_policy: float = 0.08          # mirrors gateway.v_max_policy (CONTRACTS §7)
    critic_pretrain_steps: int = 0      # M2: offline critic warm-up (DESIGN §2.2)
    bc_warmstart_path: str | None = None  # M2: learner-side BC-init load (DESIGN §2.1)


def _build_gateway_cfg(rh: dict) -> GatewayCfg:
    gw = dict(rh.get("gateway", {}))
    cam = {k: v for k, v in rh.get("camera", {}).items() if not k.startswith("_")}
    if "image_hw" in cam and isinstance(cam["image_hw"], list):
        cam["image_hw"] = tuple(cam["image_hw"])
    rob = {k: v for k, v in rh.get("robot", {}).items() if not k.startswith("_")}
    arb = {k: v for k, v in rh.get("arbiter", {}).items() if not k.startswith("_")}
    gw = {k: v for k, v in gw.items() if not k.startswith("_")}
    return GatewayCfg(
        camera=CameraCfg(**cam),
        robot=RobotCfg(**rob),
        arbiter=ArbiterCfg(**arb),
        v_max_policy=rh.get("v_max_policy", gw.pop("v_max_policy", 0.08)),
        **gw,
    )


def load_config(path: str | Path, assert_demo_len: int | None = None) -> RealhilConfig:
    """Load ``train_banana_ur7e.json`` into a :class:`RealhilConfig`.

    Args:
        path: config JSON.
        assert_demo_len: if given, assert ``offline_buffer_capacity`` exceeds it (§4.7
            data-loss guard — the same check ``validate_demos.py`` runs).
    """
    from hilrl.core.config import load_config as hilrl_load_config

    train = hilrl_load_config(path)
    with open(path) as f:
        raw = json.load(f)
    rh = raw.get("_realhil", {})
    rh_clean = {k: v for k, v in rh.items() if not k.startswith("_comment")}

    gateway = _build_gateway_cfg(rh_clean)
    cfg = RealhilConfig(
        train=train,
        gateway=gateway,
        step_size=rh_clean.get("step_size", 0.05),
        rot_step_size=rh_clean.get("rot_step_size", 0.12),
        v_max_policy=rh_clean.get("v_max_policy", gateway.v_max_policy),
        critic_pretrain_steps=rh_clean.get("critic_pretrain_steps", 0),
        bc_warmstart_path=rh_clean.get("bc_warmstart_path", None),
    )

    if assert_demo_len is not None:
        cap = train.buffer.offline_buffer_capacity
        if cap <= assert_demo_len:
            raise ValueError(
                f"offline_buffer_capacity ({cap}) must exceed demo length ({assert_demo_len}) "
                f"or the offline buffer silently truncates demos (DESIGN §4.7)."
            )
    return cfg
