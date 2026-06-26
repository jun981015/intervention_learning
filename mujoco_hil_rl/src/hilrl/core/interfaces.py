"""Protocol contracts for the modules built by downstream coders (M2-M5).

These are the FROZEN interface boundaries. Implementations live in
``teleop/`` (InputDevice), ``rlpd/`` (Agent), ``sim/`` + ``intervention/`` (Env).

------------------------------------------------------------------------
Env observation + info contracts
------------------------------------------------------------------------
Raw gym_hil obs (pre-wrapper), as returned by ``env.reset()`` / ``env.step()``::

    obs = {
        "agent_pos": np.ndarray shape (18,) float32,
        "pixels": {
            "front": np.ndarray (H, W, 3) uint8,   # HWC
            "wrist": np.ndarray (H, W, 3) uint8,    # HWC
        },
    }

The sim module (M4) converts this into the LeRobot-keyed obs dict the buffer
and policy expect (images float[0,1] CHW), using ``core.constants`` keys::

    {
        "observation.state": Tensor (18,) float32,
        "observation.images.front": Tensor (3, H, W) float32 in [0, 1],
        "observation.images.wrist": Tensor (3, H, W) float32 in [0, 1],
    }

Post-wrapper ``info`` contract (after InterventionWrapper, M4)::

    info = {
        "is_intervention": bool,          # human was driving this step
        "teleop_action": np.ndarray|None, # (4,) action the human issued, else None
        "succeed": bool,                  # task success flag
        "discrete_penalty": float,        # gripper-action penalty -> complementary_info
        "rerecord_episode": bool,         # request to discard + rerecord episode
    }

Action-recording rule (M5): the action STORED in the buffer for a step is
``info["teleop_action"]`` when ``info["is_intervention"]`` is True, otherwise the
policy's own action. See CONTRACTS.md.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

import numpy as np
import torch

from .types import BatchTransition, TeleopEvents, TrainingStats


@runtime_checkable
class InputDevice(Protocol):
    """Human input device (keyboard / gamepad / scripted). Implemented in M4."""

    def connect(self) -> None:
        """Acquire the device (start listener threads, open HID handle, ...)."""
        ...

    def disconnect(self) -> None:
        """Release the device and stop any background listeners."""
        ...

    def get_action(self) -> np.ndarray:
        """Current end-effector delta command.

        Returns:
            np.ndarray shape (4,) float32 = [dx, dy, dz, gripper].
            ``gripper`` is discrete in {0, 1, 2} (0=close, 1=stay, 2=open).
            All-zeros means "no human command this tick".
        """
        ...

    def get_events(self) -> dict[TeleopEvents, bool]:
        """Latched episode-control events since the last poll.

        Returns:
            dict keyed by ``TeleopEvents`` (IS_INTERVENTION, SUCCESS, FAILURE,
            TERMINATE_EPISODE, RERECORD_EPISODE) -> bool.
        """
        ...


@runtime_checkable
class Agent(Protocol):
    """RL agent (SAC/RLPD policy + critics). Implemented in M2/M3."""

    def select_action(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Sample an action for inference.

        Args:
            obs: NORMALIZED obs dict (LeRobot keys). Caller applies the
                ``Normalizer`` before this call.
        Returns:
            action Tensor. Last dim is the discrete gripper index when the
            policy has ``num_discrete_actions`` set; continuous dims are in the
            policy's normalized action space (unnormalize the continuous part
            only — see core.normalize.Normalizer.unnormalize_action).
        """
        ...

    def update(self, batch_iterator: Any) -> TrainingStats:
        """Run one optimization step, pulling ``utd_ratio`` batches from the iterator.

        Each yielded batch is a ``BatchTransition`` with already-normalized obs.
        """
        ...

    def get_weights(self) -> dict[str, Any]:
        """Return CPU state dicts to push to the actor (e.g. {"policy": ..., "discrete_critic": ...})."""
        ...

    def load_weights(self, weights: dict[str, Any], device: str | torch.device = "cpu") -> None:
        """Load weights produced by ``get_weights`` into this agent."""
        ...


@runtime_checkable
class ReplayBufferLike(Protocol):
    """Replay buffer contract used by the mixer/trainer. Implemented in M3."""

    def add(
        self,
        state: dict[str, torch.Tensor],
        action: torch.Tensor,
        reward: float,
        next_state: dict[str, torch.Tensor],
        done: bool,
        truncated: bool,
        complementary_info: dict[str, torch.Tensor | float | int] | None = None,
    ) -> None:
        """Store one RAW transition (images float[0,1] CHW; NOT normalized)."""
        ...

    def sample(self, batch_size: int) -> BatchTransition:
        """Sample a batch of RAW transitions. Normalization is applied by the trainer."""
        ...

    def __len__(self) -> int:
        ...
