"""gym_hil environment factory — MANUAL wrapper composition.

We deliberately do NOT use gym_hil's registered Keyboard/Gamepad envs nor its
``InputsControlWrapper``: the intervention logic is OUR research surface, so we
compose the stack by hand and drop in :class:`InterventionWrapper` exactly where
``InputsControlWrapper`` sat.

Wrapper stack (inner -> outer), matching gym_hil ``factory.py:wrap_env`` order
(GripperPenalty innermost), with our gate replacing InputsControlWrapper::

    PandaPickCubeGymEnv (image_obs=True, render H/W from cfg)
      -> GripperPenaltyWrapper(penalty)          # writes info["discrete_penalty"]
      -> EEActionWrapper(use_gripper=True)        # 4D agent action -> 7D mujoco
      -> InterventionWrapper(device)              # human gate (OURS)
      -> PassiveViewerWrapper                     # optional MuJoCo viewer
      -> gymnasium TimeLimit(control_time_s*fps)  # episode cap (NOT gym_hil's 100)

Actions flow outer->inner, so ``GripperPenaltyWrapper`` (innermost) sees
``EEActionWrapper``'s 7D output with the gripper in [-1, 1] — its
``action[-1]`` penalty check reads the correct domain. This is exactly gym_hil's
own ordering.

No-device case: we insert :class:`NullDevice` (never intervenes) rather than
skipping ``InterventionWrapper``. Rationale: the ``info`` contract
(``is_intervention`` / ``teleop_action`` / ``discrete_penalty`` always present)
stays uniform for every consumer, and there is exactly one env-construction code
path to maintain.
"""

from __future__ import annotations

import gymnasium as gym
import numpy as np

from hilrl.core.config import TrainConfig
from hilrl.core.interfaces import InputDevice
from hilrl.core.types import TeleopEvents
from hilrl.intervention.gate import InterventionWrapper


class NullDevice:
    """An :class:`InputDevice` that never intervenes (no hardware).

    Used when ``make_env`` is called without a device so the wrapper stack —
    and therefore the ``info`` contract — is identical with or without a human.
    """

    _NO_EVENTS = {
        TeleopEvents.IS_INTERVENTION: False,
        TeleopEvents.SUCCESS: False,
        TeleopEvents.FAILURE: False,
        TeleopEvents.TERMINATE_EPISODE: False,
        TeleopEvents.RERECORD_EPISODE: False,
    }

    def connect(self) -> None:  # noqa: D102
        pass

    def disconnect(self) -> None:  # noqa: D102
        pass

    def get_action(self) -> np.ndarray:  # noqa: D102
        return np.zeros(4, dtype=np.float32)

    def get_events(self) -> dict[TeleopEvents, bool]:  # noqa: D102
        return dict(self._NO_EVENTS)

    def reset(self) -> None:  # noqa: D102
        pass


def make_env(
    cfg: TrainConfig,
    device: InputDevice | None = None,
    use_viewer: bool = False,
) -> gym.Env:
    """Build the manually-composed gym_hil HIL env.

    Args:
        cfg: full train config (uses ``cfg.env`` + ``cfg.fps`` / ``cfg.control_time_s``).
        device: human :class:`InputDevice`; ``None`` -> :class:`NullDevice`.
        use_viewer: insert the MuJoCo passive viewer (needs a display; never in
            headless tests).

    Returns:
        The fully wrapped ``gym.Env``. The action space is the 4D agent space
        ``[dx, dy, dz, gripper in {0,1,2}]``; obs is raw gym_hil image obs
        (convert via :func:`hilrl.sim.obs.obs_to_batch`).
    """
    # Import gym_hil classes directly (no registered-env indirection).
    from gym_hil.envs.panda_pick_gym_env import PandaPickCubeGymEnv
    from gym_hil.mujoco_gym_env import GymRenderingSpec
    from gym_hil.wrappers.hil_wrappers import (
        DEFAULT_EE_STEP_SIZE,
        EEActionWrapper,
        GripperPenaltyWrapper,
    )
    from gym_hil.wrappers.viewer_wrapper import PassiveViewerWrapper

    env_cfg = cfg.env
    height, width = int(cfg.env.image_size[0]), int(cfg.env.image_size[1])
    use_gripper = env_cfg.gripper.use_gripper
    gripper_penalty = env_cfg.gripper.gripper_penalty
    fps = cfg.fps or env_cfg.fps
    # control_dt drives the sim step duration; fps is its inverse.
    control_dt = 1.0 / fps if fps else 0.1

    render_spec = GymRenderingSpec(height=height, width=width)

    # --- Base env (innermost) ---
    base = PandaPickCubeGymEnv(
        seed=cfg.seed,
        control_dt=control_dt,
        render_spec=render_spec,
        render_mode="human" if use_viewer else "rgb_array",
        image_obs=True,
        reward_type="sparse",
    )

    env: gym.Env = base

    # --- GripperPenalty (innermost wrapper) -> info["discrete_penalty"] ---
    if use_gripper:
        env = GripperPenaltyWrapper(env, penalty=gripper_penalty)

    # --- EEAction: 4D agent action -> 7D mujoco action ---
    env = EEActionWrapper(
        env,
        ee_action_step_size=DEFAULT_EE_STEP_SIZE,
        use_gripper=use_gripper,
    )

    # --- InterventionWrapper: OUR human gate (where InputsControlWrapper sat) ---
    if device is None:
        device = NullDevice()
    env = InterventionWrapper(env, device=device, terminate_on_success=True)

    # --- Optional MuJoCo passive viewer (reads info["is_intervention"] HUD) ---
    if use_viewer:
        env = PassiveViewerWrapper(env)

    # --- TimeLimit: control_time_s * fps (NOT gym_hil's registered 100-cap) ---
    max_episode_steps = max(1, int(cfg.control_time_s * fps))
    env = gym.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)

    return env
