"""Scripted ``InputDevice`` — deterministic, hardware-free, for headless tests.

No pynput / pygame / hidapi. The schedule is a list of
``(step_range, action, events)`` entries; on each ``get_action`` / ``get_events``
poll the device looks up the entry whose ``step_range`` contains the current
internal step counter and returns its action / events.

Per env step the gate polls events first, then the action (see
``intervention/gate.py``). To keep BOTH reads pointing at the same schedule slot,
``get_events`` snapshots the current step into ``_active_step`` and THEN advances
the counter; ``get_action`` reads ``_active_step`` (not the advanced counter).
This way the events and action returned within one step always agree.

Purity: emits only (4,) float32 actions and ``dict[TeleopEvents, bool]``. No
torch, no env coupling.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from hilrl.core.types import TeleopEvents

# A schedule entry: ((start, end_exclusive), action(4,), events).
ScheduleEntry = tuple[tuple[int, int], np.ndarray, Mapping[TeleopEvents, bool]]

_NO_ACTION = np.zeros(4, dtype=np.float32)
_NO_EVENTS: dict[TeleopEvents, bool] = {
    TeleopEvents.IS_INTERVENTION: False,
    TeleopEvents.SUCCESS: False,
    TeleopEvents.FAILURE: False,
    TeleopEvents.TERMINATE_EPISODE: False,
    TeleopEvents.RERECORD_EPISODE: False,
}


class ScriptedInputDevice:
    """Replays a fixed schedule of actions/events keyed on an internal step counter.

    Args:
        schedule: sequence of ``((start, end), action, events)``. ``end`` is
            exclusive. Ranges should not overlap; the first matching entry wins.
            ``action`` is coerced to float32 (4,). ``events`` may omit keys
            (missing keys default to False); ``IS_INTERVENTION`` is implied True
            for any entry that has an action AND does not explicitly set it,
            unless overridden — see :meth:`intervene_between`.
    """

    def __init__(self, schedule: Sequence[ScheduleEntry] | None = None) -> None:
        self._schedule: list[ScheduleEntry] = list(schedule) if schedule else []
        self._step = 0
        # The step that the most recent get_events() reported on; get_action()
        # reads this so action and events agree within a single env step.
        self._active_step = 0

    # ------------------------------------------------------------------ #
    # Convenience constructors
    # ------------------------------------------------------------------ #
    @classmethod
    def intervene_between(
        cls,
        start: int,
        end: int,
        action: Sequence[float] | np.ndarray,
    ) -> ScriptedInputDevice:
        """Build a device that intervenes (IS_INTERVENTION=True) on ``[start, end)``.

        Outside that window the device is idle (no intervention, zero action).
        ``end`` is exclusive.
        """
        act = np.asarray(action, dtype=np.float32).reshape(4)
        events = dict(_NO_EVENTS)
        events[TeleopEvents.IS_INTERVENTION] = True
        return cls([((start, end), act, events)])

    # ------------------------------------------------------------------ #
    # InputDevice protocol
    # ------------------------------------------------------------------ #
    def connect(self) -> None:
        """No-op (no hardware)."""

    def disconnect(self) -> None:
        """No-op (no hardware)."""

    def get_action(self) -> np.ndarray:
        """Return the scheduled action for the active step (idle -> zeros).

        Reads ``_active_step`` (set by the preceding ``get_events`` call) so the
        action lines up with the events reported for the same env step.
        """
        entry = self._lookup(self._active_step)
        if entry is None:
            return _NO_ACTION.copy()
        return np.asarray(entry[1], dtype=np.float32).reshape(4).copy()

    def get_events(self) -> dict[TeleopEvents, bool]:
        """Return the scheduled events for the current step, then advance.

        Snapshots the current step into ``_active_step`` (for ``get_action``)
        before advancing, keeping one schedule slot per env step since the gate
        polls events exactly once per step.
        """
        self._active_step = self._step
        entry = self._lookup(self._step)
        self._step += 1
        if entry is None:
            return dict(_NO_EVENTS)
        merged = dict(_NO_EVENTS)
        merged.update(entry[2])
        return merged

    def reset(self) -> None:
        """Reset the internal step counter to the start of the schedule."""
        self._step = 0
        self._active_step = 0

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _lookup(self, step: int) -> ScheduleEntry | None:
        for (start, end), action, events in self._schedule:
            if start <= step < end:
                return ((start, end), action, events)
        return None
