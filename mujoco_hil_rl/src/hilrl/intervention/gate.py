"""The human-intervention gate — the core research artifact of this repo.

``InterventionWrapper`` sits in the 4D *agent* action space
``[dx, dy, dz, gripper in {0,1,2}]`` (above ``EEActionWrapper``, below the
optional viewer). Each step it polls the :class:`InputDevice`; if the human is
intervening it substitutes the device's action for the policy's, steps the inner
env, and ALWAYS records into ``info``:

    info["is_intervention"]: bool         # was the human driving this step
    info["teleop_action"]:   np.ndarray   # the EXECUTED 4D action (human OR policy)

The ``teleop_action`` semantic is deliberate and load-bearing: downstream (M5)
stores ``info["teleop_action"]`` as the transition's action regardless of who
acted, so the buffer always learns from what was *actually executed*. This
mirrors lerobot ``actor.py:348`` ("teleop action is the action that was executed
in the environment") and gym_hil ``InputsControlWrapper.step`` (which assigns
``info["teleop_action"] = action`` after the intervention swap).

Ported event semantics (gym_hil ``hil_wrappers.py`` L236-261 +
lerobot ``InterventionActionProcessorStep``):
    success         -> reward = 1.0, terminated (if terminate_on_success),
                       info["next.success"] = True, info["succeed"] = True
    failure / term  -> terminated
    rerecord        -> info["rerecord_episode"] = True, terminated

``info["discrete_penalty"]`` produced by the inner ``GripperPenaltyWrapper`` is
passed through untouched (defaulted to 0.0 if absent).

Extension point — research variants:
    The decision "given the policy action, the device action, and whether the
    human is intervening, what action actually gets executed?" is isolated in
    :meth:`_resolve_action`. Subclass and override it for blending / shared
    autonomy / confidence-gated takeover without touching the step plumbing.
    The default is hard takeover (device fully overrides while intervening).
"""

from __future__ import annotations

import logging

import gymnasium as gym
import numpy as np

from hilrl.core.constants import (
    INFO_DISCRETE_PENALTY,
    INFO_IS_INTERVENTION,
    INFO_RERECORD_EPISODE,
    INFO_SUCCEED,
    INFO_TELEOP_ACTION,
)
from hilrl.core.interfaces import InputDevice
from hilrl.core.types import TeleopEvents

INFO_NEXT_SUCCESS = "next.success"


class InterventionWrapper(gym.Wrapper):
    """Human-in-the-loop gate over an agent-action-space env.

    Args:
        env: the inner env (post ``EEActionWrapper``); its action space is the
            4D ``[dx, dy, dz, gripper]`` agent space.
        device: an :class:`InputDevice` (keyboard / gamepad / scripted).
        terminate_on_success: if True, a success event terminates the episode.
    """

    def __init__(
        self,
        env: gym.Env,
        device: InputDevice,
        terminate_on_success: bool = True,
    ) -> None:
        super().__init__(env)
        self.device = device
        self.terminate_on_success = terminate_on_success

    # ------------------------------------------------------------------ #
    # Research extension point
    # ------------------------------------------------------------------ #
    def _resolve_action(
        self,
        policy_action: np.ndarray,
        device_action: np.ndarray,
        intervening: bool,
    ) -> np.ndarray:
        """Decide the action actually executed this step.

        Default policy: HARD TAKEOVER — while the human intervenes the device
        action fully replaces the policy action; otherwise the policy acts.

        Override in a subclass for blending / shared autonomy / etc. Must return
        a (4,) array in the agent action space ``[dx, dy, dz, gripper]``.
        """
        return device_action if intervening else policy_action

    # ------------------------------------------------------------------ #
    # Gym API
    # ------------------------------------------------------------------ #
    def step(self, action):
        policy_action = np.asarray(action, dtype=np.float32)

        # Poll events FIRST (single poll per step), then the action.
        events = self.device.get_events()
        intervening = bool(events.get(TeleopEvents.IS_INTERVENTION, False))
        success_event = bool(events.get(TeleopEvents.SUCCESS, False))
        failure_event = bool(events.get(TeleopEvents.FAILURE, False))
        terminate_event = bool(events.get(TeleopEvents.TERMINATE_EPISODE, False))
        rerecord_event = bool(events.get(TeleopEvents.RERECORD_EPISODE, False))

        device_action = np.asarray(self.device.get_action(), dtype=np.float32)
        executed = np.asarray(
            self._resolve_action(policy_action, device_action, intervening),
            dtype=np.float32,
        )

        obs, reward, terminated, truncated, info = self.env.step(executed)

        # --- Event-driven episode control (ported from gym_hil L236-261) ---
        manual_terminate = failure_event or terminate_event or rerecord_event
        if success_event:
            reward = 1.0
            if self.terminate_on_success:
                terminated = True
            logging.info("Intervention: SUCCESS event -> reward=1.0")
        if manual_terminate:
            terminated = True
            if failure_event or terminate_event:
                logging.info("Intervention: manual termination event")

        # --- Always-written contract fields ---
        info[INFO_IS_INTERVENTION] = intervening
        info[INFO_TELEOP_ACTION] = executed  # the EXECUTED action (human or policy)
        info[INFO_SUCCEED] = bool(info.get(INFO_SUCCEED, False) or success_event)
        info[INFO_RERECORD_EPISODE] = rerecord_event
        # Pass through inner GripperPenalty discrete_penalty (default 0.0).
        info[INFO_DISCRETE_PENALTY] = float(info.get(INFO_DISCRETE_PENALTY, 0.0))

        if terminated or truncated:
            info[INFO_NEXT_SUCCESS] = bool(info.get(INFO_SUCCEED, False))

        return obs, reward, terminated, truncated, info

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        # Reset device episode state if it exposes a reset hook.
        reset_fn = getattr(self.device, "reset", None)
        if callable(reset_fn):
            reset_fn()
        info[INFO_IS_INTERVENTION] = False
        return obs, info
