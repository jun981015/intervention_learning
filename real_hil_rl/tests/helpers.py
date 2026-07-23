"""Shared M3 test helpers: a DUMMY success classifier + a minimal 7D hilrl config.

The classifier and config are deliberately tiny and CPU-only so the actor<->fake-gateway
<->learner loop runs in a unit test without the M1 config port, BC init, or a GPU. The
real classifier is M2; the real config port is M1.
"""

from __future__ import annotations

import numpy as np

from hilrl.core.config import (
    ActorLearnerConfig,
    AlgorithmConfig,
    BufferConfig,
    EnvConfig,
    FeatureSpec,
    GripperConfig,
    NetworkConfig,
    PolicyConfig,
    TrainConfig,
)
from hilrl.core.constants import ACTION, OBS_STATE

from realhil.env.obs import OBS_IMAGE_CAM1, OBS_IMAGE_CAM2

# Match the fake gateway's grip / brightness sentinels.
_BRIGHT_MEAN = 0.5


class DummyClassifier:
    """Bright frame -> P=1, dark frame -> P=0 (drives the AND-gate through the real
    JPEG-decode + resize + tensor pipeline). Satisfies ``SuccessClassifierProtocol``."""

    def probability(self, obs_batch: dict) -> float:
        img = obs_batch.get(OBS_IMAGE_CAM1)
        if img is None:
            return 0.0
        return 1.0 if float(img.float().mean().item()) > _BRIGHT_MEAN else 0.0


def make_7d_cfg(
    *,
    learner_port: int,
    fps: int = 500,
    control_time_s: float = 100.0,
    online_step_before_learning: int = 20,
    batch_size: int = 8,
) -> TrainConfig:
    """A minimal, CPU-only, 7D (6 continuous + discrete gripper) hilrl TrainConfig.

    input_features: cam1 + cam2 (128x128) + state[7]; output ACTION continuous dim = 6;
    num_discrete_actions = 3. vision_encoder_name=None -> small DefaultImageEncoder (no
    resnet10 download).
    """
    net = NetworkConfig(hidden_dims=[64, 64])
    policy = PolicyConfig(
        num_discrete_actions=3,
        vision_encoder_name=None,
        freeze_vision_encoder=False,
        shared_encoder=True,
        image_encoder_hidden_dim=16,
        latent_dim=32,
        actor_network_kwargs=NetworkConfig(hidden_dims=[64, 64]),
        discrete_critic_network_kwargs=net,
        device="cpu",
        storage_device="cpu",
        input_features={
            OBS_IMAGE_CAM1: FeatureSpec(type="VISUAL", shape=[3, 128, 128]),
            OBS_IMAGE_CAM2: FeatureSpec(type="VISUAL", shape=[3, 128, 128]),
            OBS_STATE: FeatureSpec(type="STATE", shape=[7]),
        },
        output_features={ACTION: FeatureSpec(type="ACTION", shape=[6])},  # 6 continuous
    )
    algorithm = AlgorithmConfig(
        discount=0.99,
        num_critics=2,
        num_subsample_critics=2,
        critic_network_kwargs=net,
        discrete_critic_network_kwargs=net,
        temperature_init=0.01,
        target_entropy=-7.0,
        utd_ratio=1,
        use_backup_entropy=False,
    )
    buffer = BufferConfig(
        online_ratio=0.5,
        online_buffer_capacity=5000,
        offline_buffer_capacity=5000,
        online_step_before_learning=online_step_before_learning,
        use_drq=False,
        async_prefetch=False,
        storage_device="cpu",
    )
    env = EnvConfig(name="ur7e_gateway", task="banana", fps=30, control_mode="none",
                    gripper=GripperConfig(use_gripper=True, gripper_penalty=-0.02))
    return TrainConfig(
        env=env,
        policy=policy,
        algorithm=algorithm,
        buffer=buffer,
        actor_learner=ActorLearnerConfig(
            learner_host="127.0.0.1", learner_port=learner_port,
            policy_parameters_push_frequency=5, queue_get_timeout=0.2,
        ),
        fps=fps,
        control_time_s=control_time_s,
        batch_size=batch_size,
        steps=100000,
        seed=0,
        save_checkpoint=False,
        # ACTION MIN_MAX identity stats so unnormalize_action is a pass-through on [-1,1].
        dataset_stats={
            ACTION: {"min": [-1.0] * 6, "max": [1.0] * 6},
        },
    )


def build_actor_components(cfg: TrainConfig):
    """Build (policy, algorithm, normalizer) on CPU for act_with_policy tests."""
    import torch

    from hilrl.core.normalize import Normalizer
    from hilrl.rlpd import SACAlgorithm
    from hilrl.rlpd.networks import GaussianActorNetwork

    torch.manual_seed(cfg.seed)
    policy = GaussianActorNetwork(cfg.policy).to("cpu").eval()
    algorithm = SACAlgorithm(policy, cfg.algorithm)
    normalizer = Normalizer(
        normalization_mapping=cfg.normalization_mapping,
        dataset_stats=cfg.dataset_stats,
        device="cpu",
        num_discrete_actions=cfg.policy.num_discrete_actions,
    )
    return policy, algorithm, normalizer


def drain_transitions(transitions_queue) -> list:
    """Decode every streamed episode batch on a plain Queue into a flat transition list."""
    from queue import Empty

    from hilrl.transport import bytes_to_transitions

    out = []
    while True:
        try:
            payload = transitions_queue.get_nowait()
        except Empty:
            break
        out.extend(bytes_to_transitions(payload))
    return out


def free_port() -> int:
    import socket

    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def free_endpoint() -> str:
    return f"tcp://127.0.0.1:{free_port()}"
