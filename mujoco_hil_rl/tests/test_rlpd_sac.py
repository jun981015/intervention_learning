"""Tests for rlpd/sac.py — CPU training step, action shape, weights round-trip.

All tests use vision_encoder_name=None (DefaultImageEncoder) to avoid network
download and run entirely on CPU.
"""

from __future__ import annotations

import math

import pytest
import torch

from hilrl.rlpd.networks import GaussianActorNetwork
from hilrl.rlpd.sac import SACAlgorithm

from .conftest import (
    make_fake_batch_transition,
    make_fake_obs,
    make_tiny_algorithm_config,
    make_tiny_policy_config,
)

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sac_cpu():
    """SACAlgorithm on CPU with tiny config, no pretrained encoder."""
    policy_config = make_tiny_policy_config()
    policy = GaussianActorNetwork(policy_config)
    alg_config = make_tiny_algorithm_config()
    sac = SACAlgorithm(policy=policy, config=alg_config)
    sac.make_optimizers_and_scheduler()
    return sac


# ---------------------------------------------------------------------------
# 1. SAC construction and device
# ---------------------------------------------------------------------------

class TestSACConstruction:

    def test_builds_without_error(self, sac_cpu):
        assert sac_cpu is not None

    def test_has_optimizers(self, sac_cpu):
        assert "actor" in sac_cpu.optimizers
        assert "critic" in sac_cpu.optimizers
        assert "temperature" in sac_cpu.optimizers
        assert "discrete_critic" in sac_cpu.optimizers

    def test_temperature_positive(self, sac_cpu):
        assert sac_cpu.temperature > 0

    def test_log_alpha_on_cpu(self, sac_cpu):
        assert sac_cpu.log_alpha.device.type == "cpu"


# ---------------------------------------------------------------------------
# 2. update() — losses finite, no crash
# ---------------------------------------------------------------------------

class TestSACUpdate:

    def _make_batch_iter(self, n: int = 4):
        """Iterator yielding identical fake batches."""
        batches = [make_fake_batch_transition(8) for _ in range(n + 2)]
        return iter(batches)

    def test_update_runs_without_exception(self, sac_cpu):
        it = self._make_batch_iter(4)
        stats = sac_cpu.update(it)
        assert stats is not None

    def test_critic_loss_finite(self, sac_cpu):
        it = self._make_batch_iter(4)
        stats = sac_cpu.update(it)
        assert "loss_critic" in stats.losses
        assert math.isfinite(stats.losses["loss_critic"]), \
            f"Critic loss is not finite: {stats.losses['loss_critic']}"

    def test_actor_loss_finite(self, sac_cpu):
        it = self._make_batch_iter(4)
        stats = sac_cpu.update(it)
        assert "loss_actor" in stats.losses
        assert math.isfinite(stats.losses["loss_actor"])

    def test_temperature_loss_finite(self, sac_cpu):
        it = self._make_batch_iter(4)
        stats = sac_cpu.update(it)
        assert "loss_temperature" in stats.losses
        assert math.isfinite(stats.losses["loss_temperature"])

    def test_discrete_critic_loss_finite(self, sac_cpu):
        it = self._make_batch_iter(4)
        stats = sac_cpu.update(it)
        assert "loss_discrete_critic" in stats.losses
        assert math.isfinite(stats.losses["loss_discrete_critic"])

    def test_multiple_updates_stable(self, sac_cpu):
        """Three consecutive updates must all produce finite losses."""
        for _ in range(3):
            it = self._make_batch_iter(4)
            stats = sac_cpu.update(it)
            for name, loss in stats.losses.items():
                assert math.isfinite(loss), f"Loss {name} = {loss} is not finite"

    def test_utd_ratio_2_consumes_correct_batches(self, sac_cpu):
        """With utd_ratio=2, update() pulls exactly 2 batches from the iterator."""
        batches = [make_fake_batch_transition(8) for _ in range(3)]
        consumed = []

        class CountingIter:
            def __init__(self):
                self.idx = 0

            def __next__(self):
                b = batches[self.idx]
                consumed.append(self.idx)
                self.idx += 1
                return b

            def __iter__(self):
                return self

        sac_cpu.update(CountingIter())
        # utd_ratio=2: 1 substep + 1 final = 2 batches
        assert len(consumed) == 2


# ---------------------------------------------------------------------------
# 3. select_action shape and gripper range
# ---------------------------------------------------------------------------

class TestSelectAction:

    def test_select_action_shape(self, sac_cpu):
        """select_action on batch of 4 obs -> (4, 4) tensor."""
        obs = make_fake_obs(4)
        sac_cpu.policy.eval()
        with torch.no_grad():
            action = sac_cpu.policy.select_action(obs)
        assert action.shape == (4, 4), f"Expected (4,4), got {action.shape}"

    def test_gripper_dim_is_integer_index(self, sac_cpu):
        """The last dim of select_action output must be a discrete index in {0,1,2}."""
        obs = make_fake_obs(8)
        sac_cpu.policy.eval()
        with torch.no_grad():
            action = sac_cpu.policy.select_action(obs)
        gripper = action[:, -1]
        # Gripper is argmax of a 3-class Q, so values in {0, 1, 2}
        assert gripper.min() >= 0, "Gripper must be >= 0"
        assert gripper.max() <= 2, "Gripper must be <= 2"
        # Must be integers (or integer-valued floats)
        rounded = gripper.round()
        assert torch.allclose(gripper.float(), rounded.float()), \
            "Gripper output must be integer-valued"

    def test_select_action_single_obs(self, sac_cpu):
        obs = make_fake_obs(1)
        sac_cpu.policy.eval()
        with torch.no_grad():
            action = sac_cpu.policy.select_action(obs)
        assert action.shape == (1, 4)


# ---------------------------------------------------------------------------
# 4. get_weights / load_weights round-trip
# ---------------------------------------------------------------------------

class TestWeightsRoundTrip:

    def test_get_weights_returns_dict_with_policy_key(self, sac_cpu):
        w = sac_cpu.get_weights()
        assert "policy" in w

    def test_get_weights_includes_discrete_critic(self, sac_cpu):
        w = sac_cpu.get_weights()
        assert "discrete_critic" in w

    def test_load_weights_preserves_outputs(self, sac_cpu):
        """load_weights(get_weights()) must not change network outputs.

        select_action samples from a stochastic policy, so we fix the random seed
        before each call to ensure both calls produce the same action.
        """
        obs = make_fake_obs(4)
        sac_cpu.policy.eval()

        torch.manual_seed(0)
        with torch.no_grad():
            action_before = sac_cpu.policy.select_action(obs).clone()

        weights = sac_cpu.get_weights()
        sac_cpu.load_weights(weights, device="cpu")

        torch.manual_seed(0)
        with torch.no_grad():
            action_after = sac_cpu.policy.select_action(obs)

        assert torch.allclose(action_before, action_after, atol=1e-6), \
            "Outputs changed after get_weights/load_weights round-trip"

    def test_weights_are_on_cpu(self, sac_cpu):
        """Weights returned by get_weights() must be CPU tensors (for transport)."""
        weights = sac_cpu.get_weights()

        def check_cpu(obj, path=""):
            if isinstance(obj, torch.Tensor):
                assert obj.device.type == "cpu", f"Tensor at {path} not on CPU"
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    check_cpu(v, f"{path}.{k}")

        check_cpu(weights)

    def test_state_dict_load_state_dict_roundtrip(self, sac_cpu):
        """state_dict / load_state_dict must preserve log_alpha across mutations.

        state_dict() must return a clone of log_alpha (not a view) so that
        subsequent training mutations do not corrupt the saved checkpoint value.
        load_state_dict must restore the original value via in-place copy_ so the
        temperature optimizer's parameter reference stays valid.
        """
        sd = sac_cpu.state_dict()
        assert "log_alpha" in sd

        # Perturb log_alpha — this also mutates sd["log_alpha"] due to shared storage
        original_alpha = sac_cpu.log_alpha.item()
        sac_cpu.log_alpha.data.fill_(5.0)
        assert sac_cpu.log_alpha.item() != pytest.approx(original_alpha)

        # Restore: with the bug, this copies 5.0 back onto itself
        sac_cpu.load_state_dict(sd)
        assert sac_cpu.log_alpha.item() == pytest.approx(original_alpha, abs=1e-6)
