"""realhil.env.ur7e_env — gym.Env over the ZMQ gateway (DESIGN §4.3, §4.6; CONTRACTS §3-§6).

A ``gymnasium.Env`` whose ``step(action)`` is exactly one ZMQ round-trip
(:meth:`GatewayClient.step`) and whose ``reset()`` runs the gateway reset protocol
(CONTRACTS.md §6). The env is a THIN transport shell — the who-drives / executed-action /
validity decisions are all made robot-side and arrive in the REP; the wrappers
(``wrappers.py``) and the forked actor interpret them.

The raw observation returned to callers is the REP ``obs`` dict (state[7] + JPEG frames +
frame_id/stamps); ``realhil.env.obs.obs_to_batch`` turns it into the hilrl tensor batch.
Everything else off the REP is surfaced through ``info`` so nothing downstream needs the
client directly:

    info = {
        "step_valid":      bool,               # CONTRACTS §1.2 masking (actor drops false)
        "intervening":     bool,               # ground truth = bridge ~/eef/state==ENGAGED
        "executed_action": float32[7] | None,  # CONTRACTS §1.1 FK-achieved delta (both branches)
        "gateway_state":   "POLICY"|"HUMAN"|"HANDOVER"|"HANDBACK"|"PAUSED"|"FAULT",
        "events":          {...},              # success/failure/rerecord/take_over/return/fp_veto
        "eef_state":       {...},
        "grip_pos":        float,              # state[-1], for the reward AND-gate
        "frame_id":        int,
        "seq":             int,
        "frame_stale":     bool,               # client rejected a duplicate frame_id
    }

Spaces (frozen, CONTRACTS.md §1/§2): action is 7D — continuous [dx,dy,dz,wx,wy,wz] in
[-1,1] plus a discrete gripper class g in {0,1,2}, packed into a single float32[7] vector
(g rides as a float index, matching hilrl's DISCRETE_DIMENSION_INDEX=-1 convention).
"""

from __future__ import annotations

import numpy as np

try:  # gymnasium is the hilrl convention; fall back to gym if only that is present.
    import gymnasium as gym
    from gymnasium import spaces
except Exception:  # pragma: no cover
    import gym
    from gym import spaces

from realhil.env.gateway_client import GatewayClient
from realhil.env.obs import grip_pos_from_obs

ACTION_DIM = 7
CONTINUOUS_ACTION_DIM = 6
NUM_GRIPPER_CLASSES = 3


class UR7eGatewayEnv(gym.Env):
    """gym.Env bridging the actor to the ROS gateway over ZMQ (no ROS in this process)."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        endpoint: str = "tcp://127.0.0.1:5557",
        client: "GatewayClient | None" = None,
        recv_timeout_ms: int = 2000,
        reset_timeout_ms: int = 30000,
        status_endpoint: "str | None" = None,
    ) -> None:
        super().__init__()
        self.client = client if client is not None else GatewayClient(
            endpoint,
            recv_timeout_ms=recv_timeout_ms,
            reset_timeout_ms=reset_timeout_ms,
            status_endpoint=status_endpoint,
        )
        self._seq = 0

        # 7D hybrid action space packed as float32[7]: 6 continuous in [-1,1] + gripper
        # class in [0, 2] (the discrete tail; DISCRETE_DIMENSION_INDEX=-1).
        low = np.array([-1.0] * CONTINUOUS_ACTION_DIM + [0.0], dtype=np.float32)
        high = np.array([1.0] * CONTINUOUS_ACTION_DIM + [NUM_GRIPPER_CLASSES - 1], dtype=np.float32)
        self.action_space = spaces.Box(low=low, high=high, shape=(ACTION_DIM,), dtype=np.float32)

        # Observation is the raw REP obs dict (opaque to gym; obs_to_batch consumes it).
        self.observation_space = spaces.Dict(
            {"state": spaces.Box(low=-np.inf, high=np.inf, shape=(7,), dtype=np.float32)}
        )

    # -- helpers ----------------------------------------------------------- #
    @staticmethod
    def _info_from_rep(rep: dict) -> dict:
        obs = rep.get("obs") or {}
        return {
            "step_valid": bool(rep.get("step_valid", True)),
            "intervening": bool(rep.get("intervening", False)),
            "executed_action": rep.get("executed_action", None),
            "gateway_state": rep.get("gateway_state", "POLICY"),
            "events": dict(rep.get("events") or {}),
            "eef_state": dict(rep.get("eef_state") or {}),
            "grip_pos": grip_pos_from_obs(obs) if obs else float("nan"),
            "frame_id": int(obs.get("frame_id", -1)),
            "seq": int(rep.get("seq", -1)),
            "frame_stale": bool(rep.get("_frame_stale", False)),
        }

    # -- gym API ----------------------------------------------------------- #
    def reset(self, *, seed=None, options=None):  # noqa: D401
        super().reset(seed=seed)
        self._seq = 0
        rep = self.client.reset()
        obs = rep.get("obs") or {}
        return obs, self._info_from_rep(rep)

    def step(self, action):
        """One 30 Hz tick: send 7D action, return (obs, reward, terminated, truncated, info).

        Reward is 0 here (terminal-sparse reward is owned by ``RewardClassifierWrapper``);
        ``terminated``/``truncated`` are False here (owned by the reward + TimeLimit
        wrappers and the FAULT handling in the forked actor). All decision inputs are in
        ``info``.
        """
        self._seq += 1
        a = np.ascontiguousarray(action, dtype=np.float32).reshape(-1)
        if a.shape[0] != ACTION_DIM:
            raise ValueError(f"action must be 7D, got shape {a.shape}")
        rep = self.client.step(a, seq=self._seq)
        obs = rep.get("obs") or {}
        return obs, 0.0, False, False, self._info_from_rep(rep)

    def close(self):
        try:
            self.client.close()
        except Exception:
            pass
