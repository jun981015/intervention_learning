"""Plain-dataclass config tree + JSON loader (no draccus, no HubMixin).

``load_config(path)`` reads JSON and recursively constructs the nested
dataclasses below via ``_from_dict``. Unknown keys are dropped (forward-compat);
missing keys fall back to dataclass defaults.

The schema mirrors what the user's working gym_hil config needs, reorganized
into this repo's own (lerobot-free) layout. RLPD research knobs (utd_ratio,
num_critics, num_subsample_critics, online_ratio) are first-class.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import typing
from dataclasses import dataclass, field, is_dataclass
from pathlib import Path
from types import UnionType
from typing import Any, get_args, get_origin, get_type_hints


# --------------------------------------------------------------------------- #
# Network / sub-blocks
# --------------------------------------------------------------------------- #
@dataclass
class NetworkConfig:
    hidden_dims: list[int] = field(default_factory=lambda: [256, 256])
    activate_final: bool = True
    final_activation: str | None = None


@dataclass
class PolicyKwargs:
    use_tanh_squash: bool = True
    std_min: float = 1e-5
    std_max: float = 5.0
    init_final: float = 0.05


@dataclass
class GripperConfig:
    use_gripper: bool = True
    gripper_penalty: float = -0.02


@dataclass
class ResetConfig:
    fixed_reset_joint_positions: list[float] = field(
        default_factory=lambda: [0.0, 0.195, 0.0, -2.43, 0.0, 2.62, 0.785]
    )
    reset_time_s: float = 1.0
    control_time_s: float = 30.0


@dataclass
class FeatureSpec:
    type: str  # VISUAL / STATE / ENV / ACTION
    shape: list[int] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# Top-level blocks
# --------------------------------------------------------------------------- #
@dataclass
class EnvConfig:
    name: str = "gym_hil"
    task: str = "PandaPickCubeKeyboard-v0"
    fps: int = 10
    control_mode: str = "keyboard"  # keyboard / gamepad
    gripper: GripperConfig = field(default_factory=GripperConfig)
    reset: ResetConfig = field(default_factory=ResetConfig)
    image_size: list[int] = field(default_factory=lambda: [128, 128])
    render_viewer: bool = False
    features: dict[str, FeatureSpec] = field(default_factory=dict)


@dataclass
class PolicyConfig:
    """Actor + observation-encoder side (Gaussian actor)."""

    num_discrete_actions: int | None = 3
    vision_encoder_name: str | None = "lerobot/resnet10"
    freeze_vision_encoder: bool = True
    shared_encoder: bool = True
    image_encoder_hidden_dim: int = 32
    state_encoder_hidden_dim: int = 256
    latent_dim: int = 64
    actor_network_kwargs: NetworkConfig = field(default_factory=NetworkConfig)
    policy_kwargs: PolicyKwargs = field(default_factory=PolicyKwargs)
    discrete_critic_network_kwargs: NetworkConfig = field(default_factory=NetworkConfig)
    device: str = "cuda"
    storage_device: str = "cpu"
    use_amp: bool = False
    input_features: dict[str, FeatureSpec] = field(default_factory=dict)
    output_features: dict[str, FeatureSpec] = field(default_factory=dict)


@dataclass
class AlgorithmConfig:
    """SAC / RLPD algorithm-side hyperparameters."""

    type: str = "sac"
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    temperature_lr: float = 3e-4
    discount: float = 0.97
    use_backup_entropy: bool = True
    critic_target_update_weight: float = 0.005
    num_critics: int = 2
    num_subsample_critics: int | None = None
    critic_network_kwargs: NetworkConfig = field(default_factory=NetworkConfig)
    discrete_critic_network_kwargs: NetworkConfig = field(default_factory=NetworkConfig)
    temperature_init: float = 0.01
    target_entropy: float | None = None
    utd_ratio: int = 2
    policy_update_freq: int = 1
    grad_clip_norm: float = 10.0
    use_torch_compile: bool = False


@dataclass
class BufferConfig:
    online_ratio: float = 0.5  # fraction of online samples per mixed batch
    mixer: str = "online_offline"
    online_buffer_capacity: int = 10000
    offline_buffer_capacity: int = 10000
    online_step_before_learning: int = 100
    use_drq: bool = True
    async_prefetch: bool = False
    storage_device: str = "cpu"


@dataclass
class ActorLearnerConfig:
    learner_host: str = "127.0.0.1"
    learner_port: int = 50051
    policy_parameters_push_frequency: int = 50
    queue_get_timeout: float = 2.0


@dataclass
class ConcurrencyConfig:
    actor: str = "threads"
    learner: str = "threads"


@dataclass
class WandbConfig:
    enable: bool = False
    project: str = "hil_rl"
    disable_artifact: bool = True


# --------------------------------------------------------------------------- #
# Root
# --------------------------------------------------------------------------- #
@dataclass
class TrainConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    algorithm: AlgorithmConfig = field(default_factory=AlgorithmConfig)
    buffer: BufferConfig = field(default_factory=BufferConfig)
    actor_learner: ActorLearnerConfig = field(default_factory=ActorLearnerConfig)
    concurrency: ConcurrencyConfig = field(default_factory=ConcurrencyConfig)
    wandb: WandbConfig = field(default_factory=WandbConfig)

    # normalization
    normalization_mapping: dict[str, str] = field(
        default_factory=lambda: {
            "VISUAL": "MEAN_STD",
            "STATE": "MIN_MAX",
            "ENV": "MIN_MAX",
            "ACTION": "MIN_MAX",
        }
    )
    dataset_stats: dict[str, dict[str, list[float]]] = field(default_factory=dict)

    # run control
    fps: int = 10
    control_time_s: float = 30.0
    batch_size: int = 256
    steps: int = 100000
    seed: int = 1000
    output_dir: str | None = None
    save_freq: int = 2000
    save_checkpoint: bool = True
    # Buffers are saved inside every checkpoint (hundreds of MB each at scale),
    # so old checkpoints are pruned to the newest N. 0 disables pruning.
    keep_last_checkpoints: int = 3
    log_freq: int = 1
    job_name: str = "hil_gym"


# --------------------------------------------------------------------------- #
# Recursive dataclass construction
# --------------------------------------------------------------------------- #
def _is_optional(tp: Any) -> bool:
    return get_origin(tp) in (typing.Union, UnionType) and type(None) in get_args(tp)


def _strip_optional(tp: Any) -> Any:
    if _is_optional(tp):
        return next(a for a in get_args(tp) if a is not type(None))
    return tp


def _from_dict(cls: Any, data: Any) -> Any:
    """Recursively build ``cls`` from ``data`` (dict/list/scalar)."""
    cls = _strip_optional(cls)
    if data is None:
        return None

    if is_dataclass(cls) and isinstance(data, dict):
        kwargs: dict[str, Any] = {}
        # Resolve string annotations (`from __future__ import annotations`) to real types.
        type_hints = get_type_hints(cls)
        for name, ftype in type_hints.items():
            if name in data:
                kwargs[name] = _from_dict(ftype, data[name])

        # Warn about JSON keys that don't map to any dataclass field (forward-compat
        # extras starting with "scripted_" or "_" are intentional and exempted).
        unknown = [
            k
            for k in data
            if k not in type_hints and not k.startswith("scripted_") and not k.startswith("_")
        ]
        if unknown:
            logging.warning(
                f"[CONFIG] {cls.__name__}: ignoring unknown config keys {sorted(unknown)}"
            )
        return cls(**kwargs)

    origin = get_origin(cls)
    if origin in (dict,) and isinstance(data, dict):
        _, val_t = get_args(cls)
        return {k: _from_dict(val_t, v) for k, v in data.items()}
    if origin in (list,) and isinstance(data, list):
        (elem_t,) = get_args(cls) or (Any,)
        return [_from_dict(elem_t, v) for v in data]

    return data


def load_config(path: str | Path) -> TrainConfig:
    """Load a JSON config file into a :class:`TrainConfig`."""
    with open(path) as f:
        raw = json.load(f)
    return _from_dict(TrainConfig, raw)


def to_dict(cfg: Any) -> dict[str, Any]:
    """Round-trip a config dataclass back to a plain dict."""
    return dataclasses.asdict(cfg)
