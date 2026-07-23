"""fake_gateway.py — py3.12 ZMQ fake gateway for robot-free actor tests (DESIGN §8 M3).

Implements the CONTRACTS.md §3 wire schema (msgpack, float32[7], raw-JPEG frames) incl.
``step_valid`` / ``frame_id`` / ``executed_action`` semantics, backed by a trivial kinematic
integrator with synthetic JPEG frames. Uses the SAME codec as the real client
(``realhil.env.gateway_client.pack``/``unpack``) so wire compatibility is exercised, not
mocked. A real ROS gateway (M4) must satisfy this exact wire contract.

Scripted schedules drive every M3 verify item:

  * ``intervene_steps``     — steps where ``intervening=True`` (gateway_state HUMAN),
                              ``executed_action`` = the scripted teleop action.
  * ``invalid_steps``       — steps forced ``step_valid=false`` (HANDOVER/HANDBACK/PAUSED).
  * ``freshness_fail_steps``— ``step_valid=false`` via the per-sensor freshness guard.
  * ``duplicate_frame_steps``— re-serve the SAME cam1 ``frame_id`` (stale double-serve;
                              the client rejects it -> step_valid=false).
  * ``fault_step``          — ``gateway_state=FAULT`` (actor discards the whole episode).
  * ``success_step`` (+ ``veto`` / ``veto_hold``) — PENDING_SUCCESS: bright frame + grip<0.20
                              at the gate step, ``veto_hold`` paused steps, then resolution
                              (``fp_veto`` -> reward 0, or ``success`` -> reward 1).

The gateway records every served ``(command, executed_action, intervening, step_valid)`` for
buffer-invariant assertions.
"""

from __future__ import annotations

import threading

import cv2
import numpy as np
import zmq

from realhil.env.gateway_client import pack, unpack

# Distinctive executed-action sentinels so buffer inspection can PROVE stored==executed
# (not the commanded policy action, which is random) — the v2 core invariant.
POLICY_EXECUTED_ACTION = np.array([0.11, 0.12, 0.13, 0.14, 0.15, 0.16, 1.0], dtype=np.float32)
TELEOP_EXECUTED_ACTION = np.array([-0.2, -0.2, -0.2, 0.0, 0.0, 0.0, 2.0], dtype=np.float32)

GRIP_CLOSED = 0.5   # > 0.20 -> AND-gate cannot fire
GRIP_OPEN = 0.1     # < 0.20 -> AND-gate open condition satisfied


def _make_jpeg(bright: bool, size: int = 128) -> bytes:
    """Synthetic RGB frame -> JPEG bytes. Bright frames trip the dummy classifier.

    Encodes RGB->BGR before imencode so ``obs.decode_jpeg_rgb`` (BGR->RGB) round-trips.
    """
    val = 230 if bright else 40
    rgb = np.full((size, size, 3), val, dtype=np.uint8)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    ok, enc = cv2.imencode(".jpg", bgr)
    if not ok:
        raise RuntimeError("cv2.imencode failed")
    return enc.tobytes()


class FakeGateway:
    """Scripted ZMQ REP (+ optional PUB status) fake gateway."""

    def __init__(
        self,
        endpoint: str = "tcp://127.0.0.1:5557",
        *,
        intervene_steps: "set[int] | None" = None,
        invalid_steps: "set[int] | None" = None,
        freshness_fail_steps: "set[int] | None" = None,
        null_executed_valid_steps: "set[int] | None" = None,
        duplicate_frame_steps: "set[int] | None" = None,
        fault_step: "int | None" = None,
        success_step: "int | None" = None,
        veto: bool = False,
        veto_hold: int = 3,
        resolution_invalid: bool = False,
        success_first_episode_only: bool = False,
        auto_success_period: "int | None" = None,
        status_endpoint: "str | None" = None,
    ) -> None:
        self.endpoint = endpoint
        self.status_endpoint = status_endpoint
        self.intervene_steps = set(intervene_steps or ())
        self.invalid_steps = set(invalid_steps or ())
        self.freshness_fail_steps = set(freshness_fail_steps or ())
        self.null_executed_valid_steps = set(null_executed_valid_steps or ())
        self.duplicate_frame_steps = set(duplicate_frame_steps or ())
        self.fault_step = fault_step
        self.veto = veto
        self.veto_hold = int(veto_hold)
        self.resolution_invalid = bool(resolution_invalid)
        self.success_first_episode_only = bool(success_first_episode_only)
        self.auto_success_period = auto_success_period

        # Derive the pending-success window from success_step (or auto period, per episode).
        self._success_step = success_step

        self._ctx = zmq.Context.instance()
        self._rep = None
        self._pub = None
        self._stop = threading.Event()
        self._thread: "threading.Thread | None" = None

        # Per-episode state.
        self._t = 0                # gateway step counter since last reset
        self._frame_id = 0         # cam1 master-clock sequence
        self._state = np.zeros(7, dtype=np.float32)
        self._episode = 0

        # Served-step log for buffer-invariant assertions.
        self.served: list[dict] = []

    # -- lifecycle --------------------------------------------------------- #
    def start(self) -> None:
        self._rep = self._ctx.socket(zmq.REP)
        self._rep.setsockopt(zmq.LINGER, 0)
        self._rep.bind(self.endpoint)
        if self.status_endpoint is not None:
            self._pub = self._ctx.socket(zmq.PUB)
            self._pub.setsockopt(zmq.LINGER, 0)
            self._pub.bind(self.status_endpoint)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        for sock in (self._rep, self._pub):
            try:
                if sock is not None:
                    sock.close(linger=0)
            except Exception:
                pass
        self._rep = None
        self._pub = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()

    # -- serve loop -------------------------------------------------------- #
    def _serve(self) -> None:
        poller = zmq.Poller()
        poller.register(self._rep, zmq.POLLIN)
        while not self._stop.is_set():
            socks = dict(poller.poll(timeout=100))
            if self._rep not in socks:
                continue
            raw = self._rep.recv()
            msg = unpack(raw)
            cmd = msg.get("cmd")
            if cmd == "reset":
                rep = self._handle_reset()
            elif cmd == "step":
                rep = self._handle_step(msg)
            else:
                rep = {"error": f"unknown cmd {cmd!r}"}
            self._rep.send(pack(rep))
            if self._pub is not None:
                self._pub.send(pack({"gateway_state": rep.get("gateway_state", "POLICY"),
                                     "seq": rep.get("seq", -1)}))

    # -- protocol ---------------------------------------------------------- #
    def _handle_reset(self) -> dict:
        self._t = 0
        self._episode += 1
        self._frame_id += 1
        self._state = np.zeros(7, dtype=np.float32)
        self._state[6] = GRIP_CLOSED
        obs = self._build_obs(bright=False, grip=GRIP_CLOSED)
        # Reset glide ticks are step_valid=false per §6, but the FIRST returned obs is the
        # episode's initial observation (valid) so the actor has a starting state.
        return self._rep_dict(
            obs, step_valid=True, intervening=False, executed=None,
            gateway_state="POLICY", events=self._empty_events(), seq=self._t,
        )

    def _handle_step(self, msg: dict) -> dict:
        self._t += 1
        t = self._t
        command = np.asarray(msg.get("action"), dtype=np.float32).reshape(-1)

        events = self._empty_events()
        gateway_state = "POLICY"
        intervening = False
        step_valid = True
        executed = None
        bright = False
        grip = GRIP_CLOSED

        success_step = self._resolve_success_step()

        # --- FAULT ---
        if self.fault_step is not None and t == self.fault_step:
            self._advance_frame(new=True)
            obs = self._build_obs(bright=False, grip=grip)
            self._log(t, command, None, intervening=False, step_valid=False)
            return self._rep_dict(obs, step_valid=False, intervening=False, executed=None,
                                  gateway_state="FAULT", events=events, seq=t)

        # --- PENDING_SUCCESS window ---
        if success_step is not None:
            hold_end = success_step + self.veto_hold
            if t == success_step:
                # Gate-fire: bright frame + gripper open so the actor's AND-gate fires.
                bright, grip, step_valid, gateway_state = True, GRIP_OPEN, True, "POLICY"
                executed = POLICY_EXECUTED_ACTION.copy()
            elif success_step < t <= hold_end:
                # Veto countdown: bridge paused, dropped by the actor.
                bright, grip, step_valid, gateway_state = True, GRIP_OPEN, False, "PAUSED"
                executed = None
            elif t == hold_end + 1:
                # Resolution. executed_action is ALWAYS provided (the terminal must be
                # stored); ``resolution_invalid`` emits it on an otherwise-invalid (paused)
                # tick to exercise the wrapper's force-valid-on-terminated guard (§5).
                bright, grip = True, GRIP_OPEN
                res_valid = not self.resolution_invalid
                gateway_state = "PAUSED" if self.resolution_invalid else "POLICY"
                executed = POLICY_EXECUTED_ACTION.copy()
                if self.veto:
                    events["fp_veto"] = True
                else:
                    events["success"] = True
                self._advance_frame(new=True)
                obs = self._build_obs(bright=bright, grip=grip)
                self._log(t, command, executed, intervening=False, step_valid=res_valid)
                return self._rep_dict(obs, step_valid=res_valid, intervening=False, executed=executed,
                                      gateway_state=gateway_state, events=events, seq=t)

        # --- intervention ---
        if t in self.intervene_steps:
            intervening = True
            gateway_state = "HUMAN"
            executed = TELEOP_EXECUTED_ACTION.copy()

        # --- validity masking (HANDOVER/HANDBACK/PAUSED) ---
        if t in self.invalid_steps:
            step_valid = False
            gateway_state = "HANDOVER" if not intervening else gateway_state
            executed = None

        # --- freshness guard ---
        if t in self.freshness_fail_steps:
            step_valid = False
            executed = None

        # --- executed action for a normal VALID policy step (§1.1) ---
        if step_valid and executed is None and not intervening:
            executed = POLICY_EXECUTED_ACTION.copy()

        # --- contract-violating step: step_valid=True but executed_action=None. The actor
        #     must fail-closed and DROP this tick (never store the commanded action, §1.1). ---
        if t in self.null_executed_valid_steps:
            step_valid = True
            executed = None

        # --- frame advance / duplicate (stale) frame ---
        if t in self.duplicate_frame_steps:
            self._advance_frame(new=False)  # re-serve the SAME frame_id -> client rejects
        else:
            self._advance_frame(new=True)

        # integrate state a little (non-degenerate obs); grip drives the AND-gate.
        self._state[:6] += 0.001
        self._state[6] = grip
        obs = self._build_obs(bright=bright, grip=grip)

        self._log(t, command, executed, intervening=intervening, step_valid=step_valid)
        return self._rep_dict(obs, step_valid=step_valid, intervening=intervening, executed=executed,
                              gateway_state=gateway_state, events=events, seq=t)

    # -- helpers ----------------------------------------------------------- #
    def _resolve_success_step(self) -> "int | None":
        if self.success_first_episode_only and self._episode != 1:
            return None
        if self._success_step is not None:
            return self._success_step
        if self.auto_success_period:
            # Fire once per episode at a fixed offset.
            return self.auto_success_period
        return None

    def _advance_frame(self, new: bool) -> None:
        if new:
            self._frame_id += 1

    def _build_obs(self, bright: bool, grip: float) -> dict:
        state = self._state.copy()
        state[6] = grip
        return {
            "state": state.astype(np.float32),
            "cam1_jpeg": _make_jpeg(bright),
            "cam2_jpeg": _make_jpeg(bright),
            "frame_id": int(self._frame_id),
            "t_cam1": 0.0,
            "t_cam2": 0.0,
            "t_joints": 0.0,
        }

    @staticmethod
    def _empty_events() -> dict:
        return {
            "success": False, "failure": False, "rerecord": False,
            "take_over": False, "return": False, "fp_veto": False,
        }

    def _rep_dict(self, obs, *, step_valid, intervening, executed, gateway_state, events, seq) -> dict:
        return {
            "obs": obs,
            "step_valid": bool(step_valid),
            "intervening": bool(intervening),
            "executed_action": (None if executed is None else np.asarray(executed, dtype=np.float32)),
            "gateway_state": gateway_state,
            "eef_state": {"state": "ENGAGED" if intervening else "IDLE"},
            "events": events,
            "seq": int(seq),
        }

    def _log(self, t, command, executed, *, intervening, step_valid) -> None:
        self.served.append({
            "episode": self._episode,
            "t": t,
            "command": None if command is None else command.copy(),
            "executed": None if executed is None else np.asarray(executed, dtype=np.float32).copy(),
            "intervening": bool(intervening),
            "step_valid": bool(step_valid),
        })
