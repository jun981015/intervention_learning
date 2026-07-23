"""realhil.env.wrappers — intervention / reward / time-limit wrappers (DESIGN §4.5, §5).

Wrapper stack (built by the forked actor, inner -> outer):

    UR7eGatewayEnv -> GatewayInterventionWrapper -> RewardClassifierWrapper -> TimeLimit

All three are thin: the heavy who-drives / executed-action / validity decisions happen
robot-side and arrive in the REP ``info``. See CONTRACTS.md §1.1, §1.2, §5.

------------------------------------------------------------------------------------------
GatewayInterventionWrapper (NEW code — DESIGN §4.2 corrects v1's "subclass" framing)
------------------------------------------------------------------------------------------
Writes the hilrl info contract off the step return so ``hilrl.intervention.routing`` and
``hilrl.run.learner`` work unchanged (CONTRACTS.md §5):

    info[INFO_IS_INTERVENTION] = rep.intervening        # ground truth = bridge ENGAGED
    info[INFO_TELEOP_ACTION]   = rep.executed_action    # float32[7], the FK-achieved delta

Per CONTRACTS.md §1.1 the gateway supplies ``executed_action`` on BOTH branches, so
``teleop_action`` is the achieved action for policy steps too. The forked actor stores
``teleop_action`` for every valid step (not only interventions) — that is THE v2 core
invariant (STORED == EXECUTED). ``INFO_IS_INTERVENTION`` stays the true ENGAGED flag so
learner routing sends only genuine interventions into BOTH buffers.

------------------------------------------------------------------------------------------
RewardClassifierWrapper (terminal-sparse + PENDING_SUCCESS hold, CONTRACTS.md §5)
------------------------------------------------------------------------------------------
Reward is 0 every step except the single resolved success step (reward 1) with
``terminate_on_success``. Success gate = ``P > 0.7 AND grip_pos < 0.20`` (AND-gate). The
classifier itself is M2 — this wrapper is defined against a ``SuccessClassifierProtocol``
callable and a DUMMY classifier is used in M3 tests.

PENDING_SUCCESS protocol (CONTRACTS.md §5.2, hold-before-stream; hilrl ReplayBuffer has no
edit API so we hold rather than rewrite):

  1. Gate fires on a VALID step -> enter PENDING (this step stays a normal reward-0
     transition; ``info["pending_success"]=True`` for the UI countdown).
  2. Gateway pauses the bridge; the hold steps arrive ``step_valid=false`` and are dropped
     by the actor (never reach the buffer, never advance TimeLimit).
  3. Resolution on the next VALID step:
       * ``events["fp_veto"]``  -> reward 0, terminated, ``info["fp_label"]=True`` (FP pool);
       * ``events["success"]``  -> reward 1, terminated (veto window elapsed with no veto).
     The single reward-1/terminate step is emitted only at resolution -> terminal-sparse.

------------------------------------------------------------------------------------------
TimeLimit (CONTRACTS.md §1.2)
------------------------------------------------------------------------------------------
Truncates at ``max_valid_steps`` VALID steps; ``step_valid=false`` ticks do NOT count.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

try:
    import gymnasium as gym
except Exception:  # pragma: no cover
    import gym

from hilrl.core.constants import (
    INFO_IS_INTERVENTION,
    INFO_RERECORD_EPISODE,
    INFO_SUCCEED,
    INFO_TELEOP_ACTION,
)

from realhil.env.obs import obs_to_batch

SUCCESS_THRESHOLD = 0.7   # deploy threshold (CONTRACTS.md §5)
GRIPPER_OPEN_MAX = 0.20   # AND-gate: grip_pos < 0.20 (gripper-open condition)


class SuccessClassifierProtocol(Protocol):
    """M2 owns the real classifier; M3 tests use a dummy satisfying this Protocol."""

    def probability(self, obs_batch: dict) -> float:
        """Return P(success) in [0, 1] for one batched obs (dual 128x128 images)."""
        ...


# --------------------------------------------------------------------------- #
# GatewayInterventionWrapper
# --------------------------------------------------------------------------- #
class GatewayInterventionWrapper(gym.Wrapper):
    """Write the hilrl intervention info contract from the gateway REP (CONTRACTS.md §5)."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        intervening = bool(info.get("intervening", False))
        executed = info.get("executed_action", None)
        teleop = None
        if executed is not None:
            teleop = np.asarray(executed, dtype=np.float32).reshape(-1)

        # THE v2 contract keys. teleop_action = executed_action for BOTH branches (§1.1).
        info[INFO_IS_INTERVENTION] = intervening
        info[INFO_TELEOP_ACTION] = teleop

        # Map episode events into the hilrl info keys the actor/learner already read.
        events = info.get("events") or {}
        if events.get("rerecord"):
            info[INFO_RERECORD_EPISODE] = True

        return obs, reward, terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        return self.env.reset(seed=seed, options=options)


# --------------------------------------------------------------------------- #
# RewardClassifierWrapper
# --------------------------------------------------------------------------- #
class RewardClassifierWrapper(gym.Wrapper):
    """Terminal-sparse reward + AND-gate + PENDING_SUCCESS hold (CONTRACTS.md §5)."""

    def __init__(
        self,
        env,
        classifier: SuccessClassifierProtocol,
        *,
        success_threshold: float = SUCCESS_THRESHOLD,
        gripper_open_max: float = GRIPPER_OPEN_MAX,
        device: str = "cpu",
        terminate_on_success: bool = True,
    ):
        super().__init__(env)
        self._classifier = classifier
        self._p_thresh = float(success_threshold)
        self._grip_max = float(gripper_open_max)
        self._device = device
        self._terminate_on_success = terminate_on_success
        self._pending = False

    def reset(self, *, seed=None, options=None):
        self._pending = False
        return self.env.reset(seed=seed, options=options)

    def _classify(self, obs: dict, info: dict) -> "tuple[dict, float]":
        """Decode obs -> batch ONCE, stash it in info for actor reuse (avoids a second
        JPEG decode + resize per tick), and return (batch, P(success))."""
        obs_batch = obs_to_batch(obs, device=self._device)
        info["obs_batch"] = obs_batch
        prob = float(self._classifier.probability(obs_batch))
        return obs_batch, prob

    @staticmethod
    def _finish(obs, reward, terminated, truncated, info):
        """Single exit. Any TERMINATED step is forced step_valid=True so the terminal
        transition (reward=1 success / reward=0 failure) always reaches the buffer, even if
        the gateway emitted the resolution on an otherwise-invalid (paused) tick
        (CONTRACTS §5 — hilrl's ReplayBuffer has no edit API, so the terminal must land)."""
        if terminated:
            info["step_valid"] = True
        return obs, reward, terminated, truncated, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        step_valid = bool(info.get("step_valid", True))
        events = info.get("events") or {}
        grip_pos = float(info.get("grip_pos", float("nan")))

        # Episode failure (UI label) ends the episode with reward left at 0.
        if events.get("failure"):
            terminated = True

        if self._pending:
            # Awaiting veto resolution. Held/paused steps (step_valid=false) pass through
            # and are dropped by the actor. Resolve only on an explicit signal; the
            # resolution step is force-valid by _finish so its terminal is stored.
            if events.get("fp_veto"):
                self._pending = False
                info["fp_label"] = True
                info["success_resolved"] = "veto"
                return self._finish(obs, 0.0, self._terminate_on_success, truncated, info)
            if events.get("success"):
                self._pending = False
                info[INFO_SUCCEED] = True
                info["success_resolved"] = "confirmed"
                return self._finish(obs, 1.0, self._terminate_on_success, truncated, info)
            return self._finish(obs, 0.0, terminated, truncated, info)

        # Not pending: only a valid step can fire the gate.
        if step_valid and not terminated:
            _batch, prob = self._classify(obs, info)
            info["success_prob"] = prob
            if (prob > self._p_thresh) and (grip_pos < self._grip_max):
                self._pending = True
                info["pending_success"] = True
                # Gate-fire step is a normal reward-0 transition; hold before terminal.
                return self._finish(obs, 0.0, False, truncated, info)

        return self._finish(obs, reward, terminated, truncated, info)


# --------------------------------------------------------------------------- #
# TimeLimit
# --------------------------------------------------------------------------- #
class TimeLimit(gym.Wrapper):
    """Truncate at ``max_valid_steps`` VALID steps; invalid steps are not counted (§1.2)."""

    def __init__(self, env, max_valid_steps: int = 600):
        super().__init__(env)
        self._max_valid_steps = int(max_valid_steps)
        self._valid_steps = 0

    def reset(self, *, seed=None, options=None):
        self._valid_steps = 0
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if bool(info.get("step_valid", True)):
            self._valid_steps += 1
            if self._valid_steps >= self._max_valid_steps and not terminated:
                # Defer truncation if a success is pending resolution, so the gate-fire step
                # coinciding with the limit doesn't silently discard the pending success.
                if not info.get("pending_success"):
                    truncated = True
        info["valid_steps"] = self._valid_steps
        return obs, reward, terminated, truncated, info
