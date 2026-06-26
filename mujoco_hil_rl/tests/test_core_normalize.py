"""Tests for core/normalize.py — Normalizer math and action gripper passthrough."""

from __future__ import annotations

import pytest
import torch

from hilrl.core.constants import ACTION, OBS_IMAGE_FRONT, OBS_STATE
from hilrl.core.normalize import IDENTITY, MEAN_STD, MIN_MAX, Normalizer

# ---------------------------------------------------------------------------
# Helpers to build concrete stats
# ---------------------------------------------------------------------------

def _make_image_mean_std_normalizer(device="cpu"):
    """MEAN_STD normalizer for observation.images.front (per-channel 3 values)."""
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    return Normalizer(
        normalization_mapping={"VISUAL": MEAN_STD},
        dataset_stats={OBS_IMAGE_FRONT: {"mean": mean, "std": std}},
        device=device,
        num_discrete_actions=None,
    )


def _make_state_minmax_normalizer():
    """MIN_MAX normalizer for observation.state."""
    lo = list(range(18))          # min values
    hi = [v + 2.0 for v in lo]   # max values (spread=2)
    return Normalizer(
        normalization_mapping={"STATE": MIN_MAX},
        dataset_stats={OBS_STATE: {"min": lo, "max": hi}},
        device="cpu",
        num_discrete_actions=None,
    )


def _make_action_normalizer(num_discrete_actions=1):
    """MIN_MAX action normalizer with gripper passthrough (last dim)."""
    lo = [-1.0, -1.0, -1.0]
    hi = [1.0, 1.0, 1.0]
    return Normalizer(
        normalization_mapping={"ACTION": MIN_MAX},
        dataset_stats={ACTION: {"min": lo, "max": hi}},
        device="cpu",
        num_discrete_actions=num_discrete_actions,
    )


class TestMeanStdImages:

    def test_normalize_zeros_image(self):
        norm = _make_image_mean_std_normalizer()
        # 0-valued image: result = (0 - mean) / std = -mean/std
        img = torch.zeros(1, 3, 8, 8)
        result = norm.normalize_obs({OBS_IMAGE_FRONT: img})
        out = result[OBS_IMAGE_FRONT]
        # Channel 0: (0 - 0.485) / (0.229 + 1e-8) ≈ -2.118
        expected_c0 = (0.0 - 0.485) / (0.229 + 1e-8)
        assert out.shape == img.shape
        assert float(out[0, 0, 0, 0]) == pytest.approx(expected_c0, abs=1e-4)

    def test_normalize_ones_image(self):
        norm = _make_image_mean_std_normalizer()
        img = torch.ones(2, 3, 4, 4)
        result = norm.normalize_obs({OBS_IMAGE_FRONT: img})
        out = result[OBS_IMAGE_FRONT]
        expected_c1 = (1.0 - 0.456) / (0.224 + 1e-8)
        assert float(out[0, 1, 0, 0]) == pytest.approx(expected_c1, abs=1e-4)

    def test_unnormalize_inverse(self):
        """unnormalize(normalize(x)) ≈ x for an arbitrary image."""
        norm = _make_image_mean_std_normalizer()
        img = torch.rand(1, 3, 8, 8)
        normed = norm.normalize_obs({OBS_IMAGE_FRONT: img})[OBS_IMAGE_FRONT]
        recovered = norm._unnormalize_tensor(OBS_IMAGE_FRONT, normed)
        assert torch.allclose(recovered, img, atol=1e-5), \
            f"max_diff={float((recovered - img).abs().max())}"

    def test_stat_broadcast_shape(self):
        """Per-channel stats must broadcast over (B, C, H, W)."""
        norm = _make_image_mean_std_normalizer()
        img = torch.rand(4, 3, 16, 16)
        out = norm.normalize_obs({OBS_IMAGE_FRONT: img})[OBS_IMAGE_FRONT]
        assert out.shape == img.shape

    def test_missing_key_is_noop(self):
        """Keys not in dataset_stats pass through unchanged."""
        norm = _make_image_mean_std_normalizer()
        state = torch.randn(1, 18)
        result = norm.normalize_obs({OBS_STATE: state})
        assert torch.equal(result[OBS_STATE], state)


class TestMinMaxState:

    def test_normalize_at_min(self):
        """Min value -> -1.0 in MIN_MAX."""
        norm = _make_state_minmax_normalizer()
        lo = list(range(18))
        x = torch.tensor(lo, dtype=torch.float32).unsqueeze(0)
        result = norm.normalize_obs({OBS_STATE: x})[OBS_STATE]
        assert torch.allclose(result, torch.full_like(result, -1.0), atol=1e-5)

    def test_normalize_at_max(self):
        """Max value -> +1.0 in MIN_MAX."""
        norm = _make_state_minmax_normalizer()
        hi = [v + 2.0 for v in range(18)]
        x = torch.tensor(hi, dtype=torch.float32).unsqueeze(0)
        result = norm.normalize_obs({OBS_STATE: x})[OBS_STATE]
        assert torch.allclose(result, torch.ones_like(result), atol=1e-5)

    def test_normalize_midpoint(self):
        """Midpoint (min+max)/2 -> 0.0."""
        norm = _make_state_minmax_normalizer()
        mid = [v + 1.0 for v in range(18)]
        x = torch.tensor(mid, dtype=torch.float32).unsqueeze(0)
        result = norm.normalize_obs({OBS_STATE: x})[OBS_STATE]
        assert torch.allclose(result, torch.zeros_like(result), atol=1e-5)

    def test_unnormalize_inverse(self):
        norm = _make_state_minmax_normalizer()
        x = torch.randn(2, 18)
        normed = norm.normalize_obs({OBS_STATE: x})[OBS_STATE]
        recovered = norm._unnormalize_tensor(OBS_STATE, normed)
        assert torch.allclose(recovered, x, atol=1e-5)


class TestActionNormalizationGripperPassthrough:

    def test_normalize_action_shape(self):
        """(B, 4) action -> (B, 4) after normalization."""
        norm = _make_action_normalizer(num_discrete_actions=1)
        a = torch.rand(4, 4)
        out = norm.normalize_action(a)
        assert out.shape == (4, 4)

    def test_gripper_dim_untouched_after_normalize(self):
        """Last dim (gripper index) must pass through normalize_action unchanged."""
        norm = _make_action_normalizer(num_discrete_actions=1)
        a = torch.tensor([[0.5, -0.3, 0.1, 2.0]])  # gripper=2.0
        out = norm.normalize_action(a)
        assert float(out[0, -1]) == pytest.approx(2.0), \
            "Gripper dim must NOT be normalized"

    def test_continuous_dims_normalized(self):
        """Continuous dims [0,1,2] must change under MIN_MAX with [-1,1] range."""
        norm = _make_action_normalizer(num_discrete_actions=1)
        # At max: continuous dims = 1.0 -> normalized = +1.0 (already at edge)
        # At 0.0: normalized = (0 - (-1)) / (1-(-1)+eps) * 2 - 1 = 0.0
        a = torch.tensor([[0.0, 0.0, 0.0, 1.0]])
        out = norm.normalize_action(a)
        assert float(out[0, 0]) == pytest.approx(0.0, abs=1e-4)

    def test_unnormalize_action_roundtrip(self):
        """unnormalize(normalize(action)) ≈ action for continuous dims."""
        norm = _make_action_normalizer(num_discrete_actions=1)
        # Use continuous dims in [-1, 1]; gripper in {0, 1, 2}
        cont = torch.rand(3, 3) * 2 - 1
        disc = torch.randint(0, 3, (3, 1)).float()
        a = torch.cat([cont, disc], dim=-1)
        normed = norm.normalize_action(a)
        recovered = norm.unnormalize_action(normed)
        assert torch.allclose(recovered[:, :-1], a[:, :-1], atol=1e-5), \
            "Continuous dims must round-trip"
        # Gripper dim should still match original (passthrough both ways)
        assert torch.allclose(recovered[:, -1:], a[:, -1:], atol=1e-5), \
            "Gripper dim must round-trip unchanged"

    def test_no_discrete_actions_whole_action_normalized(self):
        """When num_discrete_actions=None, the full action vector is normalized."""
        norm = Normalizer(
            normalization_mapping={"ACTION": MIN_MAX},
            dataset_stats={ACTION: {"min": [-1.0, -1.0], "max": [1.0, 1.0]}},
            device="cpu",
            num_discrete_actions=None,
        )
        a = torch.tensor([[1.0, 0.0]])
        out = norm.normalize_action(a)
        # At max (1.0) -> +1.0; at midpoint (0.0) -> 0.0
        assert out.shape == (1, 2)
        assert float(out[0, 0]) == pytest.approx(1.0, abs=1e-4)
        assert float(out[0, 1]) == pytest.approx(0.0, abs=1e-4)

    def test_to_device_moves_stats(self):
        """to() must move internal stat tensors to the new device."""
        norm = _make_action_normalizer()
        norm_moved = norm.to("cpu")
        for entry in norm_moved._buffers.values():
            for t in entry.values():
                assert t.device.type == "cpu"

    def test_identity_mode_passthrough(self):
        """IDENTITY mode returns the tensor unchanged."""
        norm = Normalizer(
            normalization_mapping={"ACTION": IDENTITY},
            dataset_stats={ACTION: {"min": [-1.0], "max": [1.0]}},
            device="cpu",
        )
        a = torch.tensor([[0.5, 0.3]])
        result = norm._normalize_tensor(ACTION, a)
        assert torch.equal(result, a)
