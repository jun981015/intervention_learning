"""Teleoperation input devices (keyboard / gamepad / scripted).

Each implements the :class:`hilrl.core.interfaces.InputDevice` protocol and
emits ONLY a (4,) float32 action + a ``dict[TeleopEvents, bool]`` — no torch, no
env coupling — so devices can later run behind a network proxy.

``keyboard`` / ``gamepad`` lazily import pynput / pygame on instantiation; only
``scripted`` is import-safe in fully headless environments.
"""

from __future__ import annotations

from hilrl.teleop.scripted import ScriptedInputDevice

__all__ = ["ScriptedInputDevice", "KeyboardInputDevice", "GamepadInputDevice"]


def __getattr__(name: str):
    # Lazy re-export so importing the package doesn't pull pynput/pygame.
    if name == "KeyboardInputDevice":
        from hilrl.teleop.keyboard import KeyboardInputDevice

        return KeyboardInputDevice
    if name == "GamepadInputDevice":
        from hilrl.teleop.gamepad import GamepadInputDevice

        return GamepadInputDevice
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
