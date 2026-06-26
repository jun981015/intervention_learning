"""Core data types: teleop events, transition dicts, training stats.

Faithful to LeRobot's ``Transition`` / ``BatchTransition`` (utils/transition.py,
rl/buffer.py) and ``TeleopEvents`` (teleoperators/utils.py), minus LeRobot imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import TypedDict

import torch


class TeleopEvents(str, Enum):
    """Teleoperator events. Values mirror LeRobot verbatim."""

    SUCCESS = "success"
    FAILURE = "failure"
    RERECORD_EPISODE = "rerecord_episode"
    IS_INTERVENTION = "is_intervention"
    TERMINATE_EPISODE = "terminate_episode"


class Transition(TypedDict):
    """Single (s, a, r, s', done) transition. ``state`` keys are LeRobot obs keys.

    Tensors carry a leading batch dim of 1 when produced by the env loop; the
    replay buffer squeezes it on ``add``.
    """

    state: dict[str, torch.Tensor]
    action: torch.Tensor
    reward: float
    next_state: dict[str, torch.Tensor]
    done: bool
    truncated: bool
    complementary_info: dict[str, torch.Tensor | float | int] | None


class BatchTransition(TypedDict):
    """Batched transitions yielded by the replay buffer / mixer to ``algorithm.update()``.

    ``done`` and ``truncated`` are float tensors (already cast in ``sample``).
    ``complementary_info`` may carry ``discrete_penalty`` for the gripper critic.
    """

    state: dict[str, torch.Tensor]
    action: torch.Tensor
    reward: torch.Tensor
    next_state: dict[str, torch.Tensor]
    done: torch.Tensor
    truncated: torch.Tensor
    complementary_info: dict[str, torch.Tensor | float | int] | None


@dataclass
class TrainingStats:
    """Returned by ``algorithm.update()`` for logging and checkpointing."""

    losses: dict[str, float] = field(default_factory=dict)
    grad_norms: dict[str, float] = field(default_factory=dict)
    extra: dict[str, float] = field(default_factory=dict)

    def to_log_dict(self) -> dict[str, float]:
        """Flatten all stats into a single dict for logging."""
        d: dict[str, float] = {}
        d.update(self.losses)
        for name, val in self.grad_norms.items():
            d[f"{name}_grad_norm"] = val
        d.update(self.extra)
        return d
