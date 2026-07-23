"""realhil.env.obs — REP obs dict -> batched torch obs (DESIGN §4.3, §3.1d).

Responsibility: JPEG-decode cam1/cam2, full-frame resize to 128x128 (NO crop; resize
op/interp pinned in CONTRACTS.md §2 for byte-parity with the offline buffer + classifier),
assemble ``observation.state`` = float32[7] (UR q1..q6 + grip_pos), and convert to the
batched tensor dict hilrl expects.

Byte-parity discipline (CONTRACTS.md §2, DESIGN §5 "#1 silent killer"):

* ``_image_to_chw_float`` is copied VERBATIM from ``hilrl.sim.obs`` — the uint8 HWC ->
  float[0,1] CHW step must be bit-identical across sim and real so a 128x128 frame maps
  the same way the offline buffer + classifier saw it.
* The 128x128 resize itself is pinned to the EXACT recipe the offline buffer + reward
  classifier were built with (``artifacts/hilserl/build_offline_buffer.py:114-117``,
  ``resize_uint8_hwc``): torch ``F.interpolate``, ``mode="bilinear"``,
  ``align_corners=False``, on float[0,1] CHW, then float->uint8 by **TRUNCATION**
  (``(x*255).astype(uint8)``, i.e. floor — NOT rounding). Truncation is the frozen decision
  because it matches the rescued demos.pt + the classifier's training distribution; rounding
  would flip ~49% of pixels by 1 LSB on every real frame (camera domain shift, DESIGN §5).
  A frame that is ALREADY 128x128 skips the resize entirely, so ``obs_to_batch`` of a
  128x128 uint8 frame is byte-identical to ``_image_to_chw_float`` of that frame (this is
  the M3 byte-parity assertion).

Color: JPEG is decoded with OpenCV (BGR) and converted to RGB to match the LeRobot video
convention the offline buffer/classifier were built on. The gateway therefore JPEG-encodes
RGB frames; this module inverts that exactly (see ``tests/fake_gateway.py``).
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812

from hilrl.core.constants import OBS_STATE

# realhil obs image keys (start with OBS_IMAGE prefix so hilrl's buffer/normalizer treat
# them as images; must match cfg.policy.input_features + the offline demos.pt state keys).
OBS_IMAGE_CAM1 = "observation.images.cam1"
OBS_IMAGE_CAM2 = "observation.images.cam2"

IMAGE_HW = (128, 128)


# --------------------------------------------------------------------------- #
# Copied VERBATIM from hilrl.sim.obs._image_to_chw_float (byte-parity anchor).
# --------------------------------------------------------------------------- #
def _image_to_chw_float(img: np.ndarray, device: "str | torch.device") -> torch.Tensor:
    """(H, W, 3) uint8 -> (1, 3, H, W) float32 in [0, 1]."""
    t = torch.from_numpy(np.ascontiguousarray(img)).to(device)
    t = t.permute(2, 0, 1).to(torch.float32) / 255.0
    return t.unsqueeze(0)


# --------------------------------------------------------------------------- #
# Pinned 128x128 resize (matches build_offline_buffer.resize_uint8_hwc verbatim).
# --------------------------------------------------------------------------- #
def resize_hwc_uint8(img_hwc_u8: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 -> (128, 128, 3) uint8, using the pinned offline-buffer recipe.

    No-op (returns the input unchanged) when the frame is already 128x128, which keeps
    ``obs_to_batch`` byte-identical to ``_image_to_chw_float`` for 128x128 inputs.
    """
    h, w = img_hwc_u8.shape[:2]
    if (h, w) == IMAGE_HW:
        return img_hwc_u8
    chw_float = torch.from_numpy(np.ascontiguousarray(img_hwc_u8)).permute(2, 0, 1).to(torch.float32) / 255.0
    resized = F.interpolate(
        chw_float.unsqueeze(0), size=IMAGE_HW, mode="bilinear", align_corners=False
    )
    # Byte-identical to build_offline_buffer.resize_uint8_hwc: permute -> clamp -> numpy ->
    # *255 -> astype(uint8). astype is TRUNCATION (floor), NOT round — the frozen recipe.
    return (resized[0].permute(1, 2, 0).clamp(0.0, 1.0).numpy() * 255).astype(np.uint8)


def decode_jpeg_rgb(jpeg_bytes: bytes) -> np.ndarray:
    """JPEG bytes -> (H, W, 3) uint8 RGB (OpenCV decodes BGR; we flip to RGB)."""
    buf = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("JPEG decode failed (cv2.imdecode returned None)")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def _image_field_to_chw(field, device: "str | torch.device") -> torch.Tensor:
    """Accept raw JPEG bytes OR an already-decoded HWC uint8 array -> (1,3,128,128) float."""
    if isinstance(field, (bytes, bytearray, memoryview)):
        hwc = decode_jpeg_rgb(bytes(field))
    else:
        hwc = np.asarray(field)
        if hwc.dtype != np.uint8:
            hwc = hwc.astype(np.uint8)
    hwc = resize_hwc_uint8(hwc)
    return _image_to_chw_float(hwc, device)


def obs_to_batch(rep_obs: dict, device: "str | torch.device" = "cpu") -> dict:
    """Convert a gateway REP ``obs`` dict to a batched torch obs dict for the policy.

    Input keys (CONTRACTS.md §3 REP.obs): ``state`` float32[7], ``cam1_jpeg`` bytes,
    ``cam2_jpeg`` bytes (plus frame_id / stamps, ignored here).

    Output (hilrl LeRobot-keyed, leading batch dim of 1, images float[0,1] CHW, NOT
    normalized — ``core.Normalizer`` is applied by the actor/trainer):
        {"observation.state":          (1, 7) f32,
         "observation.images.cam1":    (1, 3, 128, 128) f32,
         "observation.images.cam2":    (1, 3, 128, 128) f32}
    """
    batch: dict[str, torch.Tensor] = {}

    # np.array(copy) — msgpack frombuffer arrays are read-only; avoid the torch warning.
    state = np.array(rep_obs[_state_key(rep_obs)], dtype=np.float32).reshape(-1)
    batch[OBS_STATE] = torch.from_numpy(state).to(device).unsqueeze(0)

    if "cam1_jpeg" in rep_obs and rep_obs["cam1_jpeg"] is not None:
        batch[OBS_IMAGE_CAM1] = _image_field_to_chw(rep_obs["cam1_jpeg"], device)
    if "cam2_jpeg" in rep_obs and rep_obs["cam2_jpeg"] is not None:
        batch[OBS_IMAGE_CAM2] = _image_field_to_chw(rep_obs["cam2_jpeg"], device)

    return batch


def _state_key(rep_obs: dict) -> str:
    """REP uses ``state``; tolerate the full LeRobot key for robustness."""
    if "state" in rep_obs:
        return "state"
    if OBS_STATE in rep_obs:
        return OBS_STATE
    raise KeyError("REP obs is missing the 'state' field")


def grip_pos_from_obs(rep_obs: dict) -> float:
    """gripper position = last element of the 7D state (q1..q6 + grip_pos)."""
    state = np.asarray(rep_obs[_state_key(rep_obs)], dtype=np.float32).reshape(-1)
    return float(state[-1])
