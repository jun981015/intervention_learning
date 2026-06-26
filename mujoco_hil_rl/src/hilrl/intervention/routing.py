"""Buffer-routing helpers implementing the action-recording rule.

CONTRACTS.md "Action-recording rule (M5)":
    stored_action = info["teleop_action"]  if info["is_intervention"]  else policy_action

i.e. when the human intervenes, the buffer learns from the human's executed
action, not the policy's proposed action. ``InterventionWrapper`` already writes
``info["teleop_action"]`` = the EXECUTED action (human while intervening, policy
otherwise), so for the standard hard-takeover gate this reduces to "always use
``info['teleop_action']`` when present". We still expose the explicit rule so M5
run loops are unambiguous and so custom gates (where teleop_action might mean
something else) can opt into the policy-action branch.

These are pure functions over numpy: no torch, no env handles.
"""

from __future__ import annotations

import numpy as np

from hilrl.core.constants import INFO_IS_INTERVENTION, INFO_TELEOP_ACTION


def action_to_store(policy_action: np.ndarray, info: dict) -> np.ndarray:
    """Return the action that should be written to the replay buffer for a step.

    Args:
        policy_action: the action the policy proposed this step (4,).
        info: the post-step info dict from :class:`InterventionWrapper`.

    Returns:
        ``info["teleop_action"]`` if the human intervened (and it is present),
        else ``policy_action``. Always a float32 (4,) array.
    """
    intervening = bool(info.get(INFO_IS_INTERVENTION, False))
    teleop_action = info.get(INFO_TELEOP_ACTION, None)
    if intervening and teleop_action is not None:
        return np.asarray(teleop_action, dtype=np.float32)
    return np.asarray(policy_action, dtype=np.float32)


def is_intervention_step(info: dict) -> bool:
    """True if the human was driving on the step that produced ``info``."""
    return bool(info.get(INFO_IS_INTERVENTION, False))
