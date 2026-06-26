"""Mini in-process loop integration test (no gRPC).

Requires MUJOCO_GL=egl (marks: egl, slow).
30 env steps with a random policy + scripted interventions -> buffer adds -> 3 SAC updates.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from hilrl.core.constants import OBS_IMAGE_FRONT, OBS_IMAGE_WRIST, OBS_STATE
from hilrl.intervention.routing import action_to_store
from hilrl.rlpd.buffer import ReplayBuffer
from hilrl.rlpd.networks import GaussianActorNetwork
from hilrl.rlpd.sac import SACAlgorithm
from hilrl.teleop.scripted import ScriptedInputDevice

from .conftest import make_tiny_algorithm_config, make_tiny_policy_config


@pytest.mark.egl
@pytest.mark.slow
class TestMiniLoopNoGrpc:
    """Full in-process loop: env steps + buffer + SAC updates (CPU-only, tiny config)."""

    def test_30_steps_3_sac_updates_no_exception(self):
        """End-to-end smoke: 30 env steps, random actions, scripted interventions,
        buffer fills, then 3 SAC update() calls — must complete without exception.
        """
        import math

        from hilrl.core.config import load_config
        from hilrl.sim.gym_hil_env import make_env
        from hilrl.sim.obs import obs_to_batch

        cfg_path = "/home/theo_lab/hil-rl/configs/smoke_test.json"
        if not __import__("pathlib").Path(cfg_path).exists():
            cfg_path = "/home/theo_lab/hil-rl/configs/gym_hil_sac.json"

        cfg = load_config(cfg_path)

        # Scripted device: intervene on steps 5-10 and 20-25
        scripted_act = np.array([0.05, 0.0, 0.02, 1.0], dtype=np.float32)
        from hilrl.core.types import TeleopEvents

        schedule = [
            ((5, 10), scripted_act, {TeleopEvents.IS_INTERVENTION: True,
                                      TeleopEvents.SUCCESS: False,
                                      TeleopEvents.FAILURE: False,
                                      TeleopEvents.TERMINATE_EPISODE: False,
                                      TeleopEvents.RERECORD_EPISODE: False}),
            ((20, 25), scripted_act, {TeleopEvents.IS_INTERVENTION: True,
                                       TeleopEvents.SUCCESS: False,
                                       TeleopEvents.FAILURE: False,
                                       TeleopEvents.TERMINATE_EPISODE: False,
                                       TeleopEvents.RERECORD_EPISODE: False}),
        ]
        dev = ScriptedInputDevice(schedule)
        env = make_env(cfg, device=dev, use_viewer=False)

        # Build a tiny SAC (CPU, no pretrained encoder)
        policy_config = make_tiny_policy_config()
        alg_config = make_tiny_algorithm_config()
        policy = GaussianActorNetwork(policy_config)
        sac = SACAlgorithm(policy=policy, config=alg_config)
        sac.make_optimizers_and_scheduler()

        # Buffer sized for this test
        buf = ReplayBuffer(
            capacity=128,
            device="cpu",
            use_drq=False,
            store_images_uint8=True,
            storage_device="cpu",
            optimize_memory=False,
        )

        # Reset
        raw_obs, _ = env.reset()
        obs = obs_to_batch(raw_obs, device="cpu")

        steps_done = 0
        for step in range(30):
            # Random policy action (in agent space) - use tiny 4D action
            policy_action = np.random.uniform(-0.1, 0.1, size=4).astype(np.float32)
            policy_action[-1] = float(np.random.randint(0, 3))

            raw_next_obs, reward, terminated, truncated, info = env.step(policy_action)
            next_obs = obs_to_batch(raw_next_obs, device="cpu")

            # Resize images to tiny config dimensions (IMG_H x IMG_W = 64x64) for tiny network.
            # DefaultImageEncoder needs at least 48px; 64x64 gives a 2x2 spatial output.
            from .conftest import IMG_H
            from .conftest import IMG_W as _IMG_W
            sz = (IMG_H, _IMG_W)
            resized_obs = {
                OBS_IMAGE_FRONT: torch.nn.functional.interpolate(
                    obs[OBS_IMAGE_FRONT], size=sz, mode="bilinear", align_corners=False
                ),
                OBS_IMAGE_WRIST: torch.nn.functional.interpolate(
                    obs[OBS_IMAGE_WRIST], size=sz, mode="bilinear", align_corners=False
                ),
                OBS_STATE: obs[OBS_STATE],
            }
            resized_next_obs = {
                OBS_IMAGE_FRONT: torch.nn.functional.interpolate(
                    next_obs[OBS_IMAGE_FRONT], size=sz, mode="bilinear", align_corners=False
                ),
                OBS_IMAGE_WRIST: torch.nn.functional.interpolate(
                    next_obs[OBS_IMAGE_WRIST], size=sz, mode="bilinear", align_corners=False
                ),
                OBS_STATE: next_obs[OBS_STATE],
            }

            # Action-recording rule
            stored_action = action_to_store(policy_action, info)
            stored_action_t = torch.from_numpy(stored_action).unsqueeze(0)

            comp_info = {
                "discrete_penalty": torch.tensor([info.get("discrete_penalty", 0.0)]),
                "is_intervention": torch.tensor([bool(info.get("is_intervention", False))]),
            }

            buf.add(
                resized_obs,
                stored_action_t,
                float(reward),
                resized_next_obs,
                done=bool(terminated),
                truncated=bool(truncated),
                complementary_info=comp_info,
            )

            obs = next_obs
            steps_done += 1

            if terminated or truncated:
                raw_obs, _ = env.reset()
                obs = obs_to_batch(raw_obs, device="cpu")
                dev.reset()

        env.close()

        assert steps_done == 30, f"Only {steps_done} steps completed"
        assert len(buf) > 0, "Buffer must have transitions"

        # 3 SAC updates
        for update_idx in range(3):
            batch_iter = (buf.sample(8) for _ in range(4))
            stats = sac.update(batch_iter)
            assert "loss_critic" in stats.losses
            assert math.isfinite(stats.losses["loss_critic"]), \
                f"Update {update_idx}: critic loss not finite"
            if "loss_actor" in stats.losses:
                assert math.isfinite(stats.losses["loss_actor"]), \
                    f"Update {update_idx}: actor loss not finite"

    def test_buffer_contains_both_policy_and_intervention_actions(self):
        """Verify action-recording rule: buffer contains scripted actions during
        intervention and (random) policy actions outside."""
        from hilrl.core.config import load_config
        from hilrl.core.types import TeleopEvents
        from hilrl.sim.gym_hil_env import make_env
        from hilrl.sim.obs import obs_to_batch

        cfg_path = "/home/theo_lab/hil-rl/configs/smoke_test.json"
        if not __import__("pathlib").Path(cfg_path).exists():
            cfg_path = "/home/theo_lab/hil-rl/configs/gym_hil_sac.json"

        cfg = load_config(cfg_path)
        scripted_act = np.array([0.05, 0.02, -0.03, 2.0], dtype=np.float32)
        schedule = [
            ((0, 5), scripted_act, {TeleopEvents.IS_INTERVENTION: True,
                                     TeleopEvents.SUCCESS: False,
                                     TeleopEvents.FAILURE: False,
                                     TeleopEvents.TERMINATE_EPISODE: False,
                                     TeleopEvents.RERECORD_EPISODE: False}),
        ]
        dev = ScriptedInputDevice(schedule)
        env = make_env(cfg, device=dev, use_viewer=False)

        policy_act = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)

        stored_actions_during_intervention = []
        stored_actions_outside = []

        raw_obs, _ = env.reset()
        obs_to_batch(raw_obs, device="cpu")

        for step in range(8):
            raw_next_obs, reward, terminated, truncated, info = env.step(policy_act)
            stored = action_to_store(policy_act, info)
            if info.get("is_intervention"):
                stored_actions_during_intervention.append(stored.copy())
            else:
                stored_actions_outside.append(stored.copy())
            obs_to_batch(raw_next_obs, device="cpu")
            if terminated or truncated:
                break

        env.close()

        # During intervention: should match scripted_act
        for act in stored_actions_during_intervention:
            assert np.allclose(act, scripted_act, atol=1e-5), \
                f"Expected scripted {scripted_act}, got {act}"

        # Outside intervention: should match policy_act
        for act in stored_actions_outside:
            assert np.allclose(act, policy_act, atol=1e-5), \
                f"Expected policy {policy_act}, got {act}"
