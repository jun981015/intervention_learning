"""Tests for intervention/gate.py and routing.py.

The env tests (requiring MuJoCo rendering) are marked with `egl`. Pure logic
tests (scripted device + mock env) run headless.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Minimal fake inner env (must be a real gymnasium.Env subclass)
# ---------------------------------------------------------------------------
import gymnasium as gym
import numpy as np
import pytest

from hilrl.core.constants import (
    INFO_DISCRETE_PENALTY,
    INFO_IS_INTERVENTION,
    INFO_RERECORD_EPISODE,
    INFO_SUCCEED,
    INFO_TELEOP_ACTION,
)
from hilrl.core.types import TeleopEvents
from hilrl.intervention.gate import InterventionWrapper
from hilrl.intervention.routing import action_to_store, is_intervention_step
from hilrl.teleop.scripted import ScriptedInputDevice


class FakeInnerEnv(gym.Env):
    """Minimal gym.Env that returns configurable step results."""

    def __init__(self, reward=0.0, terminated=False, truncated=False, info=None):
        super().__init__()
        self._reward = reward
        self._terminated = terminated
        self._truncated = truncated
        self._info = info or {}
        self._step_count = 0
        self.action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)
        self.observation_space = gym.spaces.Dict({
            "agent_pos": gym.spaces.Box(low=-np.inf, high=np.inf, shape=(18,), dtype=np.float32)
        })
        self._last_action = None

    def step(self, action):
        self._last_action = action
        self._step_count += 1
        obs = {"agent_pos": np.zeros(18, dtype=np.float32)}
        return obs, self._reward, self._terminated, self._truncated, dict(self._info)

    def reset(self, **kwargs):
        self._step_count = 0
        return {"agent_pos": np.zeros(18, dtype=np.float32)}, {}


# ---------------------------------------------------------------------------
# Tests for routing.py (pure, no env)
# ---------------------------------------------------------------------------

class TestRouting:

    def test_action_to_store_no_intervention(self):
        """Without intervention, policy action is stored."""
        policy_action = np.array([0.1, 0.2, 0.3, 1.0], dtype=np.float32)
        info = {INFO_IS_INTERVENTION: False, INFO_TELEOP_ACTION: np.zeros(4)}
        result = action_to_store(policy_action, info)
        assert np.allclose(result, policy_action)

    def test_action_to_store_with_intervention(self):
        """During intervention, teleop_action is stored."""
        policy_action = np.array([0.1, 0.2, 0.3, 1.0], dtype=np.float32)
        teleop = np.array([0.9, 0.8, 0.7, 2.0], dtype=np.float32)
        info = {INFO_IS_INTERVENTION: True, INFO_TELEOP_ACTION: teleop}
        result = action_to_store(policy_action, info)
        assert np.allclose(result, teleop)

    def test_action_to_store_missing_teleop_falls_back_to_policy(self):
        """If is_intervention=True but teleop_action absent -> policy action."""
        policy_action = np.array([0.1, 0.2, 0.3, 1.0], dtype=np.float32)
        info = {INFO_IS_INTERVENTION: True}  # no teleop_action key
        result = action_to_store(policy_action, info)
        assert np.allclose(result, policy_action)

    def test_action_to_store_returns_float32(self):
        policy_action = np.ones(4, dtype=np.float64)
        info = {INFO_IS_INTERVENTION: False}
        result = action_to_store(policy_action, info)
        assert result.dtype == np.float32

    def test_is_intervention_step_true(self):
        info = {INFO_IS_INTERVENTION: True}
        assert is_intervention_step(info) is True

    def test_is_intervention_step_false(self):
        info = {INFO_IS_INTERVENTION: False}
        assert is_intervention_step(info) is False

    def test_is_intervention_step_missing_key(self):
        assert is_intervention_step({}) is False


# ---------------------------------------------------------------------------
# Tests for ScriptedInputDevice (pure, no env)
# ---------------------------------------------------------------------------

class TestScriptedDevice:

    def test_intervene_between_sets_flag(self):
        dev = ScriptedInputDevice.intervene_between(2, 5, [0.1, 0.2, 0.3, 1.0])
        # Steps 0, 1: no intervention
        for _ in range(2):
            events = dev.get_events()
            _ = dev.get_action()
            assert events[TeleopEvents.IS_INTERVENTION] is False

        # Steps 2, 3, 4: intervention
        for _ in range(3):
            events = dev.get_events()
            _ = dev.get_action()
            assert events[TeleopEvents.IS_INTERVENTION] is True

        # Steps 5+: no intervention
        events = dev.get_events()
        assert events[TeleopEvents.IS_INTERVENTION] is False

    def test_action_matches_events_same_step(self):
        """get_action() must return the scheduled action for the same step as the last get_events()."""
        scripted_act = np.array([0.9, 0.8, 0.7, 2.0], dtype=np.float32)
        dev = ScriptedInputDevice.intervene_between(0, 3, scripted_act)
        # Step 0
        events = dev.get_events()
        action = dev.get_action()
        assert events[TeleopEvents.IS_INTERVENTION] is True
        assert np.allclose(action, scripted_act)

    def test_action_shape(self):
        dev = ScriptedInputDevice.intervene_between(0, 2, [1.0, 2.0, 3.0, 0.0])
        dev.get_events()
        action = dev.get_action()
        assert action.shape == (4,)
        assert action.dtype == np.float32

    def test_idle_returns_zeros_action(self):
        dev = ScriptedInputDevice.intervene_between(5, 10, [1.0, 0.0, 0.0, 1.0])
        dev.get_events()  # step 0
        action = dev.get_action()
        assert np.allclose(action, np.zeros(4))

    def test_reset_rewinds_counter(self):
        dev = ScriptedInputDevice.intervene_between(0, 3, [1.0, 0.0, 0.0, 0.0])
        dev.get_events()
        dev.get_action()
        dev.get_events()
        dev.get_action()
        dev.reset()
        events = dev.get_events()
        assert events[TeleopEvents.IS_INTERVENTION] is True


# ---------------------------------------------------------------------------
# Tests for InterventionWrapper logic (mock inner env, no MuJoCo)
# ---------------------------------------------------------------------------

class TestInterventionWrapperLogic:

    def _make_wrapper(self, start, end, scripted_action=None):
        inner = FakeInnerEnv()
        action = scripted_action or [0.5, 0.5, 0.5, 1.0]
        dev = ScriptedInputDevice.intervene_between(start, end, action)
        return InterventionWrapper(inner, device=dev, terminate_on_success=True), inner

    def test_info_keys_always_present(self):
        """All contract info keys must be present on every step."""
        wrapper, _ = self._make_wrapper(0, 0)  # no intervention ever
        wrapper.reset()
        obs, reward, terminated, truncated, info = wrapper.step(np.zeros(4))
        for key in (INFO_IS_INTERVENTION, INFO_TELEOP_ACTION, INFO_SUCCEED,
                    INFO_RERECORD_EPISODE, INFO_DISCRETE_PENALTY):
            assert key in info, f"Missing info key: {key}"

    def test_no_intervention_policy_action_passed_to_inner(self):
        """When not intervening, the policy action reaches the inner env."""
        inner = FakeInnerEnv()
        dev = ScriptedInputDevice.intervene_between(10, 20, [0.9, 0.0, 0.0, 0.0])
        wrapper = InterventionWrapper(inner, device=dev)
        policy_act = np.array([0.1, 0.2, 0.3, 0.0], dtype=np.float32)
        wrapper.reset()
        _, _, _, _, info = wrapper.step(policy_act)
        assert info[INFO_IS_INTERVENTION] is False
        assert np.allclose(info[INFO_TELEOP_ACTION], policy_act), \
            "teleop_action must equal policy_action when not intervening"

    def test_intervention_device_action_passed_to_inner(self):
        """During intervention, the device action is executed (not policy)."""
        scripted_act = np.array([0.9, 0.8, 0.7, 2.0], dtype=np.float32)
        inner = FakeInnerEnv()
        dev = ScriptedInputDevice.intervene_between(0, 5, scripted_act)
        wrapper = InterventionWrapper(inner, device=dev)
        policy_act = np.zeros(4, dtype=np.float32)
        wrapper.reset()
        _, _, _, _, info = wrapper.step(policy_act)
        assert info[INFO_IS_INTERVENTION] is True
        assert np.allclose(info[INFO_TELEOP_ACTION], scripted_act), \
            "teleop_action must be device action during intervention"
        # Inner env received scripted action, not policy zeros
        assert np.allclose(inner._last_action, scripted_act)

    def test_intervention_window_exact(self):
        """IS_INTERVENTION flag matches the schedule exactly: True on [start, end)."""
        start, end = 2, 5
        wrapper, _ = self._make_wrapper(start, end, [0.1, 0.0, 0.0, 1.0])
        wrapper.reset()
        flags = []
        for _ in range(7):
            _, _, _, _, info = wrapper.step(np.zeros(4))
            flags.append(info[INFO_IS_INTERVENTION])
        # Steps: 0=F, 1=F, 2=T, 3=T, 4=T, 5=F, 6=F
        expected = [False, False, True, True, True, False, False]
        assert flags == expected, f"Flags: {flags}, expected: {expected}"

    def test_success_event_sets_reward_1(self):
        """SUCCESS event -> reward=1.0 and terminated=True."""
        inner = FakeInnerEnv(reward=0.0)
        success_events = {
            TeleopEvents.IS_INTERVENTION: True,
            TeleopEvents.SUCCESS: True,
            TeleopEvents.FAILURE: False,
            TeleopEvents.TERMINATE_EPISODE: False,
            TeleopEvents.RERECORD_EPISODE: False,
        }
        dev = ScriptedInputDevice([(((0, 1)), np.zeros(4), success_events)])
        wrapper = InterventionWrapper(inner, device=dev, terminate_on_success=True)
        wrapper.reset()
        _, reward, terminated, _, info = wrapper.step(np.zeros(4))
        assert reward == pytest.approx(1.0)
        assert terminated is True
        assert info[INFO_SUCCEED] is True

    def test_failure_event_terminates(self):
        """FAILURE event -> terminated=True."""
        inner = FakeInnerEnv()
        failure_events = {
            TeleopEvents.IS_INTERVENTION: False,
            TeleopEvents.SUCCESS: False,
            TeleopEvents.FAILURE: True,
            TeleopEvents.TERMINATE_EPISODE: False,
            TeleopEvents.RERECORD_EPISODE: False,
        }
        dev = ScriptedInputDevice([(((0, 1)), np.zeros(4), failure_events)])
        wrapper = InterventionWrapper(inner, device=dev)
        wrapper.reset()
        _, _, terminated, _, _ = wrapper.step(np.zeros(4))
        assert terminated is True

    def test_rerecord_event(self):
        """RERECORD_EPISODE event -> info[rerecord_episode]=True, terminated=True."""
        inner = FakeInnerEnv()
        rerecord_events = {
            TeleopEvents.IS_INTERVENTION: False,
            TeleopEvents.SUCCESS: False,
            TeleopEvents.FAILURE: False,
            TeleopEvents.TERMINATE_EPISODE: False,
            TeleopEvents.RERECORD_EPISODE: True,
        }
        dev = ScriptedInputDevice([(((0, 1)), np.zeros(4), rerecord_events)])
        wrapper = InterventionWrapper(inner, device=dev)
        wrapper.reset()
        _, _, terminated, _, info = wrapper.step(np.zeros(4))
        assert info[INFO_RERECORD_EPISODE] is True
        assert terminated is True

    def test_discrete_penalty_passthrough(self):
        """info[discrete_penalty] from inner env passes through unchanged."""
        inner = FakeInnerEnv(info={INFO_DISCRETE_PENALTY: -0.02})
        dev = ScriptedInputDevice()
        wrapper = InterventionWrapper(inner, device=dev)
        wrapper.reset()
        _, _, _, _, info = wrapper.step(np.zeros(4))
        assert info[INFO_DISCRETE_PENALTY] == pytest.approx(-0.02)

    def test_reset_resets_device(self):
        """reset() must call device.reset() to rewind the schedule."""
        wrapper, _ = self._make_wrapper(0, 3)
        wrapper.reset()
        # Consume 2 steps from the intervention window
        wrapper.step(np.zeros(4))
        wrapper.step(np.zeros(4))
        # Reset: device counter rewinds
        wrapper.reset()
        _, _, _, _, info = wrapper.step(np.zeros(4))
        # After reset, should be back at schedule step 0 (IS_INTERVENTION=True)
        assert info[INFO_IS_INTERVENTION] is True


# ---------------------------------------------------------------------------
# Integration: InterventionWrapper + routing correctness
# ---------------------------------------------------------------------------

class TestInterventionRoutingIntegration:

    def test_action_to_store_matches_contract(self):
        """action_to_store(policy, info) == teleop_action during intervention,
        policy_action otherwise — tested via real InterventionWrapper."""
        scripted_act = np.array([0.5, -0.5, 0.3, 2.0], dtype=np.float32)
        inner = FakeInnerEnv()
        dev = ScriptedInputDevice.intervene_between(1, 3, scripted_act)
        wrapper = InterventionWrapper(inner, device=dev)
        wrapper.reset()

        policy_actions = [
            np.array([0.0, 0.1, 0.2, 0.0], dtype=np.float32),  # step 0: no intervention
            np.array([0.0, 0.1, 0.2, 0.0], dtype=np.float32),  # step 1: intervention
            np.array([0.0, 0.1, 0.2, 0.0], dtype=np.float32),  # step 2: intervention
        ]
        expected_stored = [
            policy_actions[0],   # step 0: policy
            scripted_act,         # step 1: human
            scripted_act,         # step 2: human
        ]
        for i, pa in enumerate(policy_actions):
            _, _, _, _, info = wrapper.step(pa)
            stored = action_to_store(pa, info)
            assert np.allclose(stored, expected_stored[i]), \
                f"Step {i}: expected {expected_stored[i]}, got {stored}"


# ---------------------------------------------------------------------------
# egl-marked tests: full make_env + ScriptedInputDevice (needs MuJoCo rendering)
# ---------------------------------------------------------------------------

@pytest.mark.egl
class TestInterventionWithMakeEnv:
    """Integration tests with the real gym_hil stack. Requires MUJOCO_GL=egl."""

    @pytest.fixture
    def hil_env(self):
        from hilrl.core.config import load_config
        from hilrl.sim.gym_hil_env import make_env

        cfg_path = (
            "/home/theo_lab/hil-rl/configs/smoke_test.json"
        )
        if not __import__("pathlib").Path(cfg_path).exists():
            cfg_path = "/home/theo_lab/hil-rl/configs/gym_hil_sac.json"

        cfg = load_config(cfg_path)
        # Use null device (no intervention) by default
        env = make_env(cfg, device=None, use_viewer=False)
        yield env
        env.close()

    def test_env_reset_obs_keys(self, hil_env):
        from hilrl.sim.obs import obs_to_batch
        raw_obs, info = hil_env.reset()
        batch = obs_to_batch(raw_obs)
        assert "observation.state" in batch
        assert "observation.images.front" in batch
        assert "observation.images.wrist" in batch

    def test_env_reset_info_contract(self, hil_env):
        _, info = hil_env.reset()
        assert INFO_IS_INTERVENTION in info

    def test_env_step_info_contract(self, hil_env):
        hil_env.reset()
        _, _, _, _, info = hil_env.step(np.zeros(4, dtype=np.float32))
        for key in (INFO_IS_INTERVENTION, INFO_TELEOP_ACTION, INFO_SUCCEED,
                    INFO_RERECORD_EPISODE, INFO_DISCRETE_PENALTY):
            assert key in info, f"Missing post-step info key: {key}"

    def test_intervention_window_exact_with_make_env(self, hil_env):
        """ScriptedInputDevice.intervene_between sets IS_INTERVENTION flag exactly."""
        from hilrl.core.config import load_config
        from hilrl.sim.gym_hil_env import make_env

        cfg_path = "/home/theo_lab/hil-rl/configs/smoke_test.json"
        if not __import__("pathlib").Path(cfg_path).exists():
            cfg_path = "/home/theo_lab/hil-rl/configs/gym_hil_sac.json"

        cfg = load_config(cfg_path)
        start, end = 1, 4
        scripted_act = np.array([0.05, 0.0, 0.0, 1.0], dtype=np.float32)
        dev = ScriptedInputDevice.intervene_between(start, end, scripted_act)
        env = make_env(cfg, device=dev, use_viewer=False)
        env.reset()
        flags = []
        for step in range(6):
            _, _, terminated, truncated, info = env.step(np.zeros(4, dtype=np.float32))
            flags.append(info[INFO_IS_INTERVENTION])
            if terminated or truncated:
                break
        env.close()
        # Check only the steps we completed
        expected = [False, True, True, True, False, False][:len(flags)]
        assert flags == expected, f"Flags {flags} != expected {expected}"

    def test_teleop_action_matches_scripted_during_intervention(self, hil_env):
        from hilrl.core.config import load_config
        from hilrl.sim.gym_hil_env import make_env

        cfg_path = "/home/theo_lab/hil-rl/configs/smoke_test.json"
        if not __import__("pathlib").Path(cfg_path).exists():
            cfg_path = "/home/theo_lab/hil-rl/configs/gym_hil_sac.json"

        cfg = load_config(cfg_path)
        scripted_act = np.array([0.05, 0.0, 0.0, 1.0], dtype=np.float32)
        dev = ScriptedInputDevice.intervene_between(0, 3, scripted_act)
        env = make_env(cfg, device=dev, use_viewer=False)
        env.reset()
        _, _, _, _, info = env.step(np.zeros(4, dtype=np.float32))
        env.close()
        assert info[INFO_IS_INTERVENTION] is True
        assert np.allclose(info[INFO_TELEOP_ACTION], scripted_act)

    def test_teleop_action_matches_policy_outside_intervention(self, hil_env):
        """Outside the intervention window, teleop_action == policy action."""
        from hilrl.core.config import load_config
        from hilrl.sim.gym_hil_env import make_env

        cfg_path = "/home/theo_lab/hil-rl/configs/smoke_test.json"
        if not __import__("pathlib").Path(cfg_path).exists():
            cfg_path = "/home/theo_lab/hil-rl/configs/gym_hil_sac.json"

        cfg = load_config(cfg_path)
        dev = ScriptedInputDevice.intervene_between(5, 10, [0.1, 0.0, 0.0, 0.0])
        env = make_env(cfg, device=dev, use_viewer=False)
        env.reset()
        policy_act = np.array([0.02, 0.01, -0.01, 0.0], dtype=np.float32)
        _, _, _, _, info = env.step(policy_act)
        env.close()
        assert info[INFO_IS_INTERVENTION] is False
        assert np.allclose(info[INFO_TELEOP_ACTION], policy_act)
