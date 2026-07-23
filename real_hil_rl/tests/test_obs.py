"""obs.py — byte-parity with hilrl's _image_to_chw_float + pinned resize (CONTRACTS §2)."""

import numpy as np
import torch

from hilrl.core.constants import OBS_STATE
from hilrl.sim.obs import _image_to_chw_float as hilrl_image_to_chw_float

from realhil.env.obs import (
    OBS_IMAGE_CAM1,
    OBS_IMAGE_CAM2,
    _image_to_chw_float,
    decode_jpeg_rgb,
    grip_pos_from_obs,
    obs_to_batch,
    resize_hwc_uint8,
)


def test_image_to_chw_float_byte_identical_to_hilrl():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    ours = _image_to_chw_float(img, "cpu")
    theirs = hilrl_image_to_chw_float(img, "cpu")
    assert torch.equal(ours, theirs)
    assert ours.shape == (1, 3, 128, 128)


def test_128x128_input_skips_resize_and_matches_verbatim():
    # A 128x128 frame must not be resized -> obs_to_batch image == _image_to_chw_float.
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    assert resize_hwc_uint8(img) is img  # no-op identity
    rep_obs = {
        "state": np.zeros(7, dtype=np.float32),
        # pass decoded arrays directly (obs_to_batch accepts HWC uint8 or JPEG bytes)
        "cam1_jpeg": img,
        "cam2_jpeg": img,
    }
    batch = obs_to_batch(rep_obs, device="cpu")
    assert torch.equal(batch[OBS_IMAGE_CAM1], _image_to_chw_float(img, "cpu"))
    assert torch.equal(batch[OBS_IMAGE_CAM2], _image_to_chw_float(img, "cpu"))


def _builder_resize_uint8_hwc(big_hwc_u8):
    """EXACT replica of artifacts/hilserl/build_offline_buffer.py:resize_uint8_hwc.

    float->uint8 is TRUNCATION (``.astype(np.uint8)``), NOT rounding — this is the recipe
    the rescued demos.pt + reward classifier were built with (CONTRACTS §2).
    """
    import torch.nn.functional as F  # noqa: N812

    chw = torch.from_numpy(big_hwc_u8).permute(2, 0, 1).to(torch.float32) / 255.0
    x = F.interpolate(chw.unsqueeze(0), size=(128, 128), mode="bilinear", align_corners=False)
    return (x[0].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)


def test_resize_recipe_matches_offline_buffer_truncation_not_round():
    # resize_hwc_uint8 must be byte-identical to the builder's TRUNCATING recipe.
    import torch.nn.functional as F  # noqa: N812

    rng = np.random.default_rng(2)
    big = rng.integers(0, 256, size=(200, 320, 3), dtype=np.uint8)
    ours = resize_hwc_uint8(big)
    ref_truncate = _builder_resize_uint8_hwc(big)
    assert np.array_equal(ours, ref_truncate)
    assert ours.shape == (128, 128, 3)

    # Guard the guard: a ROUNDING variant must genuinely DIFFER on this sample, so the test
    # would fail if obs.py reverted to .round() (the byte-parity bug the review caught).
    chw = torch.from_numpy(big).permute(2, 0, 1).to(torch.float32) / 255.0
    x = F.interpolate(chw.unsqueeze(0), size=(128, 128), mode="bilinear", align_corners=False)
    ref_round = (x.squeeze(0).clamp(0, 1) * 255.0).round().to(torch.uint8).permute(1, 2, 0).numpy()
    assert not np.array_equal(ref_truncate, ref_round), "sample must discriminate truncate vs round"
    assert not np.array_equal(ours, ref_round)


def test_jpeg_roundtrip_rgb_and_state():
    import cv2

    rgb = np.zeros((128, 128, 3), dtype=np.uint8)
    rgb[..., 0] = 200  # red channel high
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    _, enc = cv2.imencode(".png", bgr)  # PNG = lossless for an exact color-order check
    decoded = decode_jpeg_rgb(enc.tobytes())
    assert decoded[..., 0].mean() > decoded[..., 2].mean()  # red stays red (RGB order)

    rep_obs = {"state": np.array([1, 2, 3, 4, 5, 6, 0.1], dtype=np.float32)}
    assert abs(grip_pos_from_obs(rep_obs) - 0.1) < 1e-6


def test_obs_to_batch_shapes_and_keys():
    rep_obs = {
        "state": np.arange(7, dtype=np.float32),
        "cam1_jpeg": np.full((128, 128, 3), 40, dtype=np.uint8),
        "cam2_jpeg": np.full((128, 128, 3), 40, dtype=np.uint8),
    }
    batch = obs_to_batch(rep_obs, device="cpu")
    assert set(batch) == {OBS_STATE, OBS_IMAGE_CAM1, OBS_IMAGE_CAM2}
    assert batch[OBS_STATE].shape == (1, 7)
    assert batch[OBS_IMAGE_CAM1].shape == (1, 3, 128, 128)
    assert batch[OBS_IMAGE_CAM1].dtype == torch.float32
