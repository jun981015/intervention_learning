"""Raw gym_hil observation -> LeRobot-keyed batched tensor dict.

Converts the raw env obs::

    {"agent_pos": (18,) f32,
     "pixels": {"front": (H,W,3) uint8, "wrist": (H,W,3) uint8},
     "environment_state": (3,) f32  (optional)}

into the buffer/policy-facing dict using ``core.constants`` keys::

    {"observation.state":          (1, 18) f32,
     "observation.images.front":   (1, 3, H, W) f32 in [0, 1],
     "observation.images.wrist":   (1, 3, H, W) f32 in [0, 1],
     "observation.environment_state": (1, 3) f32  (only if present)}

NO normalization happens here — ``core.Normalizer`` is applied by callers
(actor inference / trainer sampling) per CONTRACTS.md. Images are HWC uint8
-> CHW float[0,1]; the leading batch dim of 1 matches what the env loop feeds
the replay buffer (which squeezes it on ``add``).
"""

from __future__ import annotations

import numpy as np
import torch

from hilrl.core.constants import (
    GYM_AGENT_POS,
    GYM_PIXELS,
    OBS_ENV_STATE,
    OBS_IMAGE_FRONT,
    OBS_IMAGE_WRIST,
    OBS_STATE,
)

# Raw gym_hil environment_state key (mirrors GYM_* naming, not in constants).
_GYM_ENV_STATE = "environment_state"


def _image_to_chw_float(img: np.ndarray, device: str | torch.device) -> torch.Tensor:
    """(H, W, 3) uint8 -> (1, 3, H, W) float32 in [0, 1]."""
    t = torch.from_numpy(np.ascontiguousarray(img)).to(device)
    t = t.permute(2, 0, 1).to(torch.float32) / 255.0
    return t.unsqueeze(0)


def obs_to_batch(
    raw_obs: dict,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Convert one raw gym_hil obs into a batched LeRobot-keyed tensor dict.

    Args:
        raw_obs: the dict returned by ``env.reset()`` / ``env.step()``.
        device: target torch device for the tensors.

    Returns:
        dict keyed by ``core.constants`` obs keys, each tensor carrying a leading
        batch dim of 1. Images are float[0,1] CHW; state is float32. NOT
        normalized.
    """
    batch: dict[str, torch.Tensor] = {}

    # State.
    agent_pos = np.asarray(raw_obs[GYM_AGENT_POS], dtype=np.float32)
    batch[OBS_STATE] = torch.from_numpy(agent_pos).to(device).unsqueeze(0)

    # Images (image_obs=True path).
    pixels = raw_obs.get(GYM_PIXELS, None)
    if pixels is not None:
        if "front" in pixels:
            batch[OBS_IMAGE_FRONT] = _image_to_chw_float(pixels["front"], device)
        if "wrist" in pixels:
            batch[OBS_IMAGE_WRIST] = _image_to_chw_float(pixels["wrist"], device)

    # Optional environment_state (state-only path; absent when image_obs=True).
    if _GYM_ENV_STATE in raw_obs:
        env_state = np.asarray(raw_obs[_GYM_ENV_STATE], dtype=np.float32)
        batch[OBS_ENV_STATE] = torch.from_numpy(env_state).to(device).unsqueeze(0)

    return batch
