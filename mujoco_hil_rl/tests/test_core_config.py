"""Tests for core/config.py — load_config round-trip and schema validation."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from hilrl.core.config import (
    AlgorithmConfig,
    BufferConfig,
    EnvConfig,
    FeatureSpec,
    NetworkConfig,
    PolicyConfig,
    TrainConfig,
    load_config,
    to_dict,
)

REAL_CONFIG = Path(__file__).parent.parent / "configs" / "gym_hil_sac.json"


class TestLoadConfigRoundTrip:
    """Load the real JSON config and verify structure + specific field values."""

    def test_file_loads_without_error(self):
        cfg = load_config(REAL_CONFIG)
        assert isinstance(cfg, TrainConfig)

    def test_top_level_scalars(self):
        cfg = load_config(REAL_CONFIG)
        assert cfg.job_name == "hil_gym_keyboard"
        assert cfg.seed == 1000
        assert cfg.batch_size == 256
        assert cfg.fps == 10
        assert cfg.control_time_s == 30.0
        assert cfg.steps == 100000

    def test_env_config(self):
        cfg = load_config(REAL_CONFIG)
        env = cfg.env
        assert isinstance(env, EnvConfig)
        assert env.task == "PandaPickCubeKeyboard-v0"
        assert env.fps == 10
        assert env.gripper.use_gripper is True
        assert env.gripper.gripper_penalty == pytest.approx(-0.02)
        assert env.image_size == [128, 128]

    def test_env_features(self):
        cfg = load_config(REAL_CONFIG)
        features = cfg.env.features
        assert "observation.images.front" in features
        assert "observation.images.wrist" in features
        assert "observation.state" in features
        assert "action" in features
        assert isinstance(features["observation.images.front"], FeatureSpec)
        assert features["observation.images.front"].type == "VISUAL"
        assert features["observation.images.front"].shape == [3, 128, 128]
        assert features["observation.state"].shape == [18]

    def test_policy_config(self):
        cfg = load_config(REAL_CONFIG)
        pol = cfg.policy
        assert isinstance(pol, PolicyConfig)
        assert pol.num_discrete_actions == 3
        assert pol.vision_encoder_name == "lerobot/resnet10"
        assert pol.freeze_vision_encoder is True
        assert pol.shared_encoder is True
        assert pol.latent_dim == 64
        assert pol.device == "cuda"
        assert pol.use_amp is False

    def test_policy_actor_network_kwargs(self):
        cfg = load_config(REAL_CONFIG)
        ank = cfg.policy.actor_network_kwargs
        assert isinstance(ank, NetworkConfig)
        assert ank.hidden_dims == [256, 256]
        assert ank.activate_final is True

    def test_algorithm_config(self):
        cfg = load_config(REAL_CONFIG)
        alg = cfg.algorithm
        assert isinstance(alg, AlgorithmConfig)
        assert alg.utd_ratio == 2
        assert alg.num_critics == 2
        assert alg.num_subsample_critics is None
        assert alg.discount == pytest.approx(0.97)
        assert alg.critic_target_update_weight == pytest.approx(0.005)
        assert alg.use_torch_compile is False

    def test_buffer_config(self):
        cfg = load_config(REAL_CONFIG)
        buf = cfg.buffer
        assert isinstance(buf, BufferConfig)
        assert buf.online_ratio == pytest.approx(0.5)
        assert buf.online_buffer_capacity == 10000
        assert buf.use_drq is True

    def test_normalization_mapping(self):
        cfg = load_config(REAL_CONFIG)
        nm = cfg.normalization_mapping
        assert nm["VISUAL"] == "MEAN_STD"
        assert nm["STATE"] == "MIN_MAX"
        assert nm["ACTION"] == "MIN_MAX"

    def test_dataset_stats_images(self):
        cfg = load_config(REAL_CONFIG)
        stats = cfg.dataset_stats
        assert "observation.images.front" in stats
        front = stats["observation.images.front"]
        assert "mean" in front
        assert len(front["mean"]) == 3
        assert front["mean"][0] == pytest.approx(0.485)
        assert front["std"][0] == pytest.approx(0.229)

    def test_dataset_stats_state(self):
        cfg = load_config(REAL_CONFIG)
        state_stats = cfg.dataset_stats["observation.state"]
        assert len(state_stats["min"]) == 18
        assert len(state_stats["max"]) == 18

    def test_dataset_stats_action(self):
        cfg = load_config(REAL_CONFIG)
        action_stats = cfg.dataset_stats["action"]
        assert len(action_stats["min"]) == 3
        assert action_stats["min"] == [-1.0, -1.0, -1.0]
        assert action_stats["max"] == [1.0, 1.0, 1.0]

    def test_json_serialization_round_trip(self):
        """to_dict(load_config(path)) should preserve key scalar values."""
        cfg = load_config(REAL_CONFIG)
        d = to_dict(cfg)
        assert isinstance(d, dict)
        assert d["seed"] == 1000
        assert d["batch_size"] == 256
        assert d["env"]["task"] == "PandaPickCubeKeyboard-v0"
        assert d["algorithm"]["utd_ratio"] == 2

    def test_unknown_keys_dropped(self):
        """Extra JSON keys that don't map to any dataclass field are silently dropped."""
        raw = json.loads(REAL_CONFIG.read_text())
        raw["UNKNOWN_FUTURE_KEY"] = "should_not_crash"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False) as f:
            json.dump(raw, f)
            tmp_path = f.name
        cfg = load_config(tmp_path)
        assert isinstance(cfg, TrainConfig)

    def test_optional_none_field(self):
        """Fields declared Optional (e.g. num_subsample_critics, output_dir) survive None."""
        cfg = load_config(REAL_CONFIG)
        assert cfg.algorithm.num_subsample_critics is None
        assert cfg.output_dir is None

    def test_smoke_test_config_loads(self):
        """Smoke-test config must also load cleanly."""
        smoke = Path(__file__).parent.parent / "configs" / "smoke_test.json"
        if smoke.exists():
            cfg = load_config(smoke)
            assert isinstance(cfg, TrainConfig)
