"""Gamepad ``InputDevice`` for HIL intervention.

Wraps gym_hil's ``GamepadController`` (pygame backend) with the same import+pin
rationale as ``keyboard.py``. On macOS, gym_hil uses a separate
``GamepadControllerHID`` (hidapi) backend because pygame's joystick support is
unreliable there; we mirror that fallback.

Output purity: ``get_action`` returns a (4,) float32 array, ``get_events`` a
``dict[TeleopEvents, bool]``. No torch, no env coupling.

Event semantics map directly onto the controller's one-shot
``episode_end_status`` ("success" / "failure" / "rerecord_episode"), which the
gamepad backends set correctly (unlike the keyboard rerecord binding — the
gamepad has no Key.r bug, so no fix is needed here).
"""

from __future__ import annotations

import sys

import numpy as np

from hilrl.core.types import TeleopEvents


class GamepadInputDevice:
    """Gamepad-driven :class:`hilrl.core.interfaces.InputDevice`.

    Gripper encoding (gym_hil ``hil_wrappers.py`` L192-199):
    ``open -> 2.0``, ``close -> 0.0``, ``stay -> 1.0``.
    """

    def __init__(
        self,
        x_step_size: float = 1.0,
        y_step_size: float = 1.0,
        z_step_size: float = 1.0,
        controller_config_path: str | None = None,
    ) -> None:
        # Lazy import: pygame/hidapi must not be required for headless tests.
        from gym_hil.wrappers.intervention_utils import (
            GamepadController,
            GamepadControllerHID,
        )

        if sys.platform == "darwin":
            # macOS HID fallback (pygame joystick is unreliable on darwin).
            self._controller = GamepadControllerHID(
                x_step_size=x_step_size,
                y_step_size=y_step_size,
                z_step_size=z_step_size,
            )
        else:
            self._controller = GamepadController(
                x_step_size=x_step_size,
                y_step_size=y_step_size,
                z_step_size=z_step_size,
                config_path=controller_config_path,
            )
        self._connected = False

    # ------------------------------------------------------------------ #
    # InputDevice protocol
    # ------------------------------------------------------------------ #
    def connect(self) -> None:
        if self._connected:
            return
        self._controller.start()
        self._connected = True

    def disconnect(self) -> None:
        if not self._connected:
            return
        self._controller.stop()
        self._connected = False

    def get_action(self) -> np.ndarray:
        """Return the current ``[dx, dy, dz, gripper]`` command (float32 (4,))."""
        self._controller.update()
        dx, dy, dz = self._controller.get_deltas()
        gripper = self._gripper_code()
        return np.array([dx, dy, dz, gripper], dtype=np.float32)

    def get_events(self) -> dict[TeleopEvents, bool]:
        """Return latched episode-control events.

        ``IS_INTERVENTION`` reflects the RB-button hold. The one-shot
        ``episode_end_status`` is read-and-cleared and mapped to
        success/failure/rerecord.
        """
        status = self._controller.get_episode_end_status()  # read-and-clear
        success = status == "success"
        failure = status == "failure"
        rerecord = status == "rerecord_episode"
        return {
            TeleopEvents.IS_INTERVENTION: bool(self._controller.should_intervene()),
            TeleopEvents.SUCCESS: success,
            TeleopEvents.FAILURE: failure,
            TeleopEvents.TERMINATE_EPISODE: failure,
            TeleopEvents.RERECORD_EPISODE: rerecord,
        }

    def reset(self) -> None:
        """Reset per-episode controller state."""
        self._controller.reset()

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _gripper_code(self) -> float:
        cmd = self._controller.gripper_command()
        if cmd == "open":
            return 2.0
        if cmd == "close":
            return 0.0
        return 1.0
