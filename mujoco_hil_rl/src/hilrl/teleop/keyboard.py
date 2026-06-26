"""Keyboard ``InputDevice`` for HIL intervention.

Wraps gym_hil's ``KeyboardController`` (pynput listener + key-state bookkeeping)
but keeps the EVENT semantics here so the research surface (what counts as an
intervention / success / rerecord) is ours, not gym_hil's.

Design choice — IMPORT + PIN:
    We import ``KeyboardController`` from
    ``gym_hil.wrappers.intervention_utils`` rather than vendoring its ~150
    lines. The controller only does low-level pynput plumbing (delta tracking,
    gripper open/close flags); none of that is the research surface, so coupling
    to it is acceptable. Pin: gym_hil is a hard dependency of this repo. If the
    private path ever moves, only this file (and ``gamepad.py``) break.

Keyboard bug fix (vs. gym_hil):
    gym_hil binds the "rerecord" action to ``keyboard.Key.r``. Letter keys are
    delivered by pynput as ``KeyCode`` objects, never as ``keyboard.Key`` enum
    members, so ``key == keyboard.Key.r`` NEVER fires and rerecord is dead. We
    therefore DO NOT trust ``controller.key_states["rerecord"]``. Instead we run
    our OWN small pynput listener that compares against
    ``KeyCode.from_char('r')``, which fires correctly. (We use a separate
    listener rather than monkeypatching the controller's private callback, so we
    don't depend on pynput listener internals.)

Output purity:
    ``get_action`` returns only a (4,) float32 numpy array and ``get_events``
    only a ``dict[TeleopEvents, bool]``. No torch, no env handles. A device can
    therefore later run behind a network proxy on a different machine.
"""

from __future__ import annotations

import numpy as np

from hilrl.core.types import TeleopEvents


class KeyboardInputDevice:
    """Keyboard-driven :class:`hilrl.core.interfaces.InputDevice`.

    Gripper encoding (confirmed against gym_hil ``hil_wrappers.py`` L192-199):
    ``open -> 2.0``, ``close -> 0.0``, ``no-op/stay -> 1.0``.
    """

    def __init__(
        self,
        x_step_size: float = 1.0,
        y_step_size: float = 1.0,
        z_step_size: float = 1.0,
    ) -> None:
        # Lazy import: pynput needs a display/permissions and must not be required
        # for headless (scripted) tests that never instantiate this class.
        from gym_hil.wrappers.intervention_utils import KeyboardController

        self._controller = KeyboardController(
            x_step_size=x_step_size,
            y_step_size=y_step_size,
            z_step_size=z_step_size,
        )
        self._connected = False
        # Our own rerecord latch + listener (works around the gym_hil Key.r bug).
        self._rerecord_pressed = False
        self._rerecord_listener = None

    # ------------------------------------------------------------------ #
    # InputDevice protocol
    # ------------------------------------------------------------------ #
    def connect(self) -> None:
        """Start the pynput listener and install our rerecord-key fix."""
        if self._connected:
            return
        self._controller.start()
        self._install_rerecord_fix()
        self._connected = True

    def disconnect(self) -> None:
        """Stop the listener and release the device."""
        if not self._connected:
            return
        self._controller.stop()
        if self._rerecord_listener is not None and self._rerecord_listener.is_alive():
            self._rerecord_listener.stop()
        self._rerecord_listener = None
        self._connected = False

    def get_action(self) -> np.ndarray:
        """Return the current ``[dx, dy, dz, gripper]`` command (float32 (4,))."""
        self._controller.update()
        dx, dy, dz = self._controller.get_deltas()
        gripper = self._gripper_code()
        return np.array([dx, dy, dz, gripper], dtype=np.float32)

    def get_events(self) -> dict[TeleopEvents, bool]:
        """Return latched episode-control events.

        ``IS_INTERVENTION`` reflects the Space-toggle state.
        ``SUCCESS`` / ``FAILURE`` consume the controller's one-shot
        ``episode_end_status`` (read-and-clear). ``RERECORD_EPISODE`` uses our
        own latch (gym_hil's is broken — see module docstring).
        """
        status = self._controller.get_episode_end_status()  # read-and-clear
        success = status == "success"
        failure = status == "failure"
        rerecord = self._consume_rerecord()
        return {
            TeleopEvents.IS_INTERVENTION: bool(self._controller.should_intervene()),
            TeleopEvents.SUCCESS: success,
            TeleopEvents.FAILURE: failure,
            TeleopEvents.TERMINATE_EPISODE: failure,
            TeleopEvents.RERECORD_EPISODE: rerecord,
        }

    def reset(self) -> None:
        """Reset per-episode controller state (key latches, intervention flag)."""
        self._controller.reset()
        self._rerecord_pressed = False

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _gripper_code(self) -> float:
        cmd = self._controller.gripper_command()
        if cmd == "open":
            return 2.0
        if cmd == "close":
            return 0.0
        return 1.0  # "no-op" / stay

    def _install_rerecord_fix(self) -> None:
        """Start a small dedicated listener that catches ``KeyCode.from_char('r')``.

        gym_hil's controller binds rerecord to ``Key.r`` which never fires for a
        letter key. Rather than monkeypatch the controller's private listener
        callback, we run a second, independent listener purely for the 'r' key.
        """
        from pynput import keyboard

        rerecord_keycode = keyboard.KeyCode.from_char("r")

        def on_press(key):
            try:
                if key == rerecord_keycode:
                    self._rerecord_pressed = True
            except AttributeError:
                pass

        self._rerecord_listener = keyboard.Listener(on_press=on_press)
        self._rerecord_listener.start()

    def _consume_rerecord(self) -> bool:
        val = self._rerecord_pressed
        self._rerecord_pressed = False
        return val
