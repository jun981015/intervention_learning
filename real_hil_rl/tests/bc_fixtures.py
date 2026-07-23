"""Shared fixtures for the M2 BC-warmstart / critic-pretrain / BC-init tests.

Builds a small SYNTHETIC 7D demos.pt (a handful of episodes, 7D actions, 128x128 uint8
images) and a lightweight train config that uses ``vision_encoder_name=null`` (the
DefaultImageEncoder small CNN) so the tests run WITHOUT transformers / the resnet10
download — the real BC run swaps in configs/train_banana_ur7e.json (deferred).
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

STATE_KEY = "observation.state"
CAM1_KEY = "observation.images.cam1"
CAM2_KEY = "observation.images.cam2"


def make_synthetic_demos(path: str | Path, n_episodes: int = 6, ep_len: int = 20, seed: int = 0) -> str:
    """Write a schema-v1 7D demos.pt with structured (learnable) actions.

    Actions are a smooth function of the state so BC can actually reduce open-loop MAE
    (a purely random target would floor the MAE and make the selection test vacuous).
    """
    g = torch.Generator().manual_seed(seed)
    n = n_episodes * ep_len

    def rand(*shape):
        return torch.rand(*shape, generator=g)

    state = torch.zeros(n, 7)
    state[:, :6] = rand(n, 6) * 2 - 1
    state[:, 6] = rand(n)  # grip_pos in [0,1]
    # continuous action = tanh(linear(state)) -> learnable; gripper class from grip_pos bucket.
    w = rand(7, 6) * 2 - 1
    cont = torch.tanh(state @ w) * 0.5
    grip_cls = torch.clamp((state[:, 6] * 3).floor(), 0, 2)
    actions = torch.cat([cont, grip_cls.unsqueeze(1)], dim=1).to(torch.float32)

    images = {
        CAM1_KEY: (rand(n, 3, 128, 128) * 255).to(torch.uint8),
        CAM2_KEY: (rand(n, 3, 128, 128) * 255).to(torch.uint8),
    }
    states = {STATE_KEY: state, **images}
    next_states = {k: v.clone() for k, v in states.items()}

    # Mirror the REAL 7D converter's boundary semantics (see BUG 2): done=True at the
    # RL success ONSET (mid-episode), truncated=True at the episode END. Naive
    # dones|truncateds would over-count episodes; the authoritative split is
    # _meta.episode_lengths.
    dones = torch.zeros(n, dtype=torch.bool)
    truncateds = torch.zeros(n, dtype=torch.bool)
    rewards = torch.zeros(n, dtype=torch.float32)
    for e in range(n_episodes):
        lo = e * ep_len
        end = lo + ep_len - 1
        truncateds[end] = True                 # episode END
        onset = lo + ep_len // 2               # mid-episode success onset (not the end)
        dones[onset] = True                    # RL terminal at success onset
        rewards[onset] = 1.0

    payload = {
        "format_version": 1,
        "states": states,
        "actions": actions,
        "rewards": rewards,
        "dones": dones,
        "truncateds": truncateds,
        "next_states": next_states,
        "complementary_info": {
            "discrete_penalty": torch.zeros(n, dtype=torch.float32),
            "is_intervention": torch.zeros(n, dtype=torch.bool),
        },
        "_meta": {"action_dim": 7, "episode_lengths": [ep_len] * n_episodes},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    return str(path)


def make_test_config(path: str | Path, offline_cap: int = 5000, online_cap: int = 5000) -> str:
    """A lightweight hilrl train config (no resnet10) for the M2 unit tests."""
    cfg = {
        "job_name": "bc_test",
        "seed": 0,
        "batch_size": 32,
        "steps": 100,
        "algorithm": {
            "type": "sac",
            "discount": 0.99,
            "use_backup_entropy": False,
            "num_critics": 2,
            "num_subsample_critics": 2,
            "temperature_init": 0.01,
            "target_entropy": -21.0,
            "utd_ratio": 2,
            "critic_network_kwargs": {"hidden_dims": [64, 64], "activate_final": True},
            "discrete_critic_network_kwargs": {"hidden_dims": [64, 64], "activate_final": True},
        },
        "policy": {
            "num_discrete_actions": 3,
            "vision_encoder_name": None,
            "freeze_vision_encoder": False,
            "shared_encoder": True,
            "image_encoder_hidden_dim": 16,
            "latent_dim": 32,
            "device": "cpu",
            "storage_device": "cpu",
            "actor_network_kwargs": {"hidden_dims": [64, 64], "activate_final": True},
            "policy_kwargs": {"use_tanh_squash": True, "std_min": -5, "std_max": 2, "init_final": 0.05},
            "discrete_critic_network_kwargs": {"hidden_dims": [64, 64], "activate_final": True},
            "input_features": {
                STATE_KEY: {"type": "STATE", "shape": [7]},
                CAM1_KEY: {"type": "VISUAL", "shape": [3, 128, 128]},
                CAM2_KEY: {"type": "VISUAL", "shape": [3, 128, 128]},
            },
            "output_features": {"action": {"type": "ACTION", "shape": [6]}},
        },
        "buffer": {
            "online_ratio": 0.5,
            "offline_buffer_capacity": offline_cap,
            "online_buffer_capacity": online_cap,
            "online_step_before_learning": 10,
            "use_drq": True,
            "async_prefetch": False,
            "storage_device": "cpu",
        },
        "actor_learner": {"policy_parameters_push_frequency": 2, "queue_get_timeout": 2.0},
        "normalization_mapping": {"VISUAL": "MEAN_STD", "STATE": "MIN_MAX", "ACTION": "MIN_MAX"},
        "dataset_stats": {
            CAM1_KEY: {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]},
            CAM2_KEY: {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]},
            STATE_KEY: {"min": [-1, -1, -1, -1, -1, -1, 0.0], "max": [1, 1, 1, 1, 1, 1, 1.0]},
            "action": {"min": [-1, -1, -1, -1, -1, -1], "max": [1, 1, 1, 1, 1, 1]},
        },
        "wandb": {"enable": False},
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2))
    return str(path)
