"""Shared fixtures and helpers for the hilrl test suite."""

from __future__ import annotations

import pytest
import torch

from hilrl.core.config import (
    AlgorithmConfig,
    FeatureSpec,
    NetworkConfig,
    PolicyConfig,
    TrainConfig,
)
from hilrl.core.constants import ACTION, OBS_IMAGE_FRONT, OBS_IMAGE_WRIST, OBS_STATE

# ---------------------------------------------------------------------------
# Tiny deterministic config (no vision encoder, CPU only)
# ---------------------------------------------------------------------------

ACTION_DIM = 4  # 3 continuous + 1 discrete gripper

# DefaultImageEncoder needs at least 48px to pass through 4 conv layers.
# 48x48 is the minimum. Use 64x64 for a 2x2 spatial map output (more stable).
IMG_H, IMG_W = 64, 64


def make_tiny_policy_config() -> PolicyConfig:
    """Small CPU-only PolicyConfig with no pretrained vision encoder.

    Uses 64x64 images (minimum that survives DefaultImageEncoder's 4-conv stack
    without a spatial collapse to <kernel_size). 16x16 is too small.
    """
    return PolicyConfig(
        num_discrete_actions=3,
        vision_encoder_name=None,
        freeze_vision_encoder=True,
        shared_encoder=True,
        image_encoder_hidden_dim=8,
        state_encoder_hidden_dim=16,
        latent_dim=16,
        actor_network_kwargs=NetworkConfig(hidden_dims=[32, 32], activate_final=True),
        discrete_critic_network_kwargs=NetworkConfig(hidden_dims=[32, 32], activate_final=True),
        device="cpu",
        storage_device="cpu",
        use_amp=False,
        input_features={
            OBS_IMAGE_FRONT: FeatureSpec(type="VISUAL", shape=[3, IMG_H, IMG_W]),
            OBS_IMAGE_WRIST: FeatureSpec(type="VISUAL", shape=[3, IMG_H, IMG_W]),
            OBS_STATE: FeatureSpec(type="STATE", shape=[18]),
        },
        output_features={
            ACTION: FeatureSpec(type="ACTION", shape=[3]),
        },
    )


def make_tiny_algorithm_config() -> AlgorithmConfig:
    return AlgorithmConfig(
        actor_lr=1e-3,
        critic_lr=1e-3,
        temperature_lr=1e-3,
        discount=0.97,
        num_critics=2,
        num_subsample_critics=None,
        critic_network_kwargs=NetworkConfig(hidden_dims=[32, 32], activate_final=True),
        discrete_critic_network_kwargs=NetworkConfig(hidden_dims=[32, 32], activate_final=True),
        utd_ratio=2,
        policy_update_freq=1,
        use_torch_compile=False,
    )


@pytest.fixture
def tiny_policy_config():
    return make_tiny_policy_config()


@pytest.fixture
def tiny_algorithm_config():
    return make_tiny_algorithm_config()


@pytest.fixture
def tiny_train_config():
    cfg = TrainConfig()
    cfg.policy = make_tiny_policy_config()
    cfg.algorithm = make_tiny_algorithm_config()
    return cfg


# ---------------------------------------------------------------------------
# Fake obs/action builders (matching tiny config dimensions)
# ---------------------------------------------------------------------------

H, W = IMG_H, IMG_W  # image dims for tiny config — must match make_tiny_policy_config


def make_fake_obs(batch_size: int = 1) -> dict[str, torch.Tensor]:
    """LeRobot-keyed obs dict matching tiny_policy_config (float images [0,1])."""
    return {
        OBS_IMAGE_FRONT: torch.rand(batch_size, 3, H, W).clamp(0.0, 1.0),
        OBS_IMAGE_WRIST: torch.rand(batch_size, 3, H, W).clamp(0.0, 1.0),
        OBS_STATE: torch.randn(batch_size, 18),
    }


def make_fake_action(batch_size: int = 1) -> torch.Tensor:
    """(B, 4): 3 continuous dims in [-1,1] + 1 discrete gripper dim in {0,1,2}."""
    cont = torch.rand(batch_size, 3) * 2 - 1
    disc = torch.randint(0, 3, (batch_size, 1)).float()
    return torch.cat([cont, disc], dim=-1)


def make_fake_batch_transition(batch_size: int = 8) -> dict:
    """Minimal BatchTransition-like dict for SAC tests."""
    return {
        "state": make_fake_obs(batch_size),
        ACTION: make_fake_action(batch_size),
        "reward": torch.randn(batch_size),
        "next_state": make_fake_obs(batch_size),
        "done": torch.zeros(batch_size),
        "truncated": torch.zeros(batch_size),
        "complementary_info": {
            "discrete_penalty": torch.zeros(batch_size),
        },
    }


@pytest.fixture
def fake_obs():
    return make_fake_obs(1)


@pytest.fixture
def fake_batch():
    return make_fake_batch_transition(8)


# ---------------------------------------------------------------------------
# Replay buffer helpers
# ---------------------------------------------------------------------------

def make_buffer(capacity: int = 64, use_drq: bool = False, optimize_memory: bool = False):
    from hilrl.rlpd.buffer import ReplayBuffer
    return ReplayBuffer(
        capacity=capacity,
        device="cpu",
        use_drq=use_drq,
        optimize_memory=optimize_memory,
        store_images_uint8=True,
        storage_device="cpu",
    )


def add_one_transition(buf, obs=None, action=None, done=False, truncated=False,
                       reward=0.0, comp_info=None):
    """Add a single transition to buf. Returns (obs, next_obs) used."""
    if obs is None:
        obs = make_fake_obs(1)
    if action is None:
        action = make_fake_action(1)
    next_obs = make_fake_obs(1)
    buf.add(obs, action, reward, next_obs, done=done, truncated=truncated,
            complementary_info=comp_info)
    return obs, next_obs


@pytest.fixture
def small_buffer():
    return make_buffer(capacity=64, use_drq=False)
