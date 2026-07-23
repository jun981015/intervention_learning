"""realhil.run.actor — robot-side actor loop (DESIGN §4.1, §4.2, §4.6; CONTRACTS §1-§6).

============================================================================================
FORK of ``hilrl.run.actor`` (~500 LOC copy+edit). NOT a thin main.
============================================================================================
Why a fork (M0-verified): ``hilrl.run.actor`` builds a MuJoCo sim env + a sim teleop
InputDevice at runtime (``hilrl.sim.make_env`` + ``make_input_device``). Imports are
lazy-safe, but the *runtime construction* is wrong for the real robot, so it cannot be a
thin wrapper — it is forked.

Divergences from ``hilrl.run.actor`` (each load-bearing; keep this list honest):

  1. ENV: no sim env / no sim teleop device. env = ``UR7eGatewayEnv`` (ZMQ) wrapped by
     ``GatewayInterventionWrapper`` -> ``RewardClassifierWrapper`` -> ``TimeLimit``.
     Who-drives is decided robot-side and arrives in the REP; the loop never polls a device.
  2. OBS: ``realhil.env.obs.obs_to_batch`` (JPEG decode + pinned 128x128 resize), not
     ``hilrl.sim.obs.obs_to_batch``.
  3. STORED == EXECUTED for EVERY step (CONTRACTS §1.1). hilrl calls
     ``action_to_store(policy_action, info)`` which returns the policy action on policy
     steps; the fork instead stores ``info[INFO_TELEOP_ACTION]`` (the gateway's FK-achieved
     ``executed_action``) on BOTH policy and intervention steps. ``INFO_IS_INTERVENTION``
     stays the true ENGAGED flag, so learner routing still sends only genuine interventions
     into both buffers. THIS IS THE v2 CORE INVARIANT.
  4. STEP-VALIDITY MASKING (CONTRACTS §1.2). ``step_valid=false`` ticks are dropped
     entirely: not appended to ``episode_transitions``, not counted toward TimeLimit. The
     served obs still advances each frame so a later valid transition brackets the correct
     consecutive served-obs pair (the gateway's executed_action is consistent with that).
  5. FAULT disposition (CONTRACTS §5 / DESIGN §4.6): on ``gateway_state=="FAULT"`` OR a
     bounded-timeout ``GatewayError`` (dead peer), the WHOLE in-flight episode is discarded
     (never streamed) so a FAULTed episode never partially poisons the buffer.
  6. frame_id pacing (CONTRACTS §4): enforced in ``GatewayClient`` (stale/duplicate frames
     -> step_valid=false, dropped here). Loop paces at the 30 Hz control tick.
  7. reset() runs the gateway reset protocol (CONTRACTS §6); post-reset the first served obs
     re-anchors the master clock, so no queued/pre-intervention inference can execute after
     handback (the fresh round-trip supersedes any in-flight action).

Kept VERBATIM from ``hilrl.run.actor`` (generic transport, marked below): the gRPC client,
the 3 background streaming threads, weight loading, and per-episode transition batching.

7D everywhere: policy continuous head = 6 dims + discrete gripper head (action = float32[7]).
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from queue import Empty, Full, Queue

import grpc
import numpy as np
import torch
import zmq

from hilrl.core.config import TrainConfig, load_config
from hilrl.core.constants import (
    INFO_IS_INTERVENTION,
    INFO_RERECORD_EPISODE,
    INFO_SUCCEED,
    INFO_TELEOP_ACTION,
)
from hilrl.core.normalize import Normalizer
from hilrl.core.types import Transition
from hilrl.rlpd import SACAlgorithm
from hilrl.rlpd.networks import GaussianActorNetwork
from hilrl.transport import (
    bytes_to_state_dict,
    get_last_item_from_queue,
    grpc_channel_options,
    python_object_to_bytes,
    receive_bytes_in_chunks,
    send_bytes_in_chunks,
    services_pb2,
    services_pb2_grpc,
    transitions_to_bytes,
)

from realhil.env.gateway_client import GatewayError, GatewayClient, pack
from realhil.env.obs import obs_to_batch
from realhil.env.ur7e_env import UR7eGatewayEnv
from realhil.env.wrappers import (
    GatewayInterventionWrapper,
    RewardClassifierWrapper,
    TimeLimit,
)

INFO_NEXT_SUCCESS = "next.success"

# Bound the actor->learner queues (verbatim from hilrl.run.actor): a dead/slow send thread
# can't grow them without limit; on overflow the OLDEST item is dropped.
_ACTOR_QUEUE_MAXSIZE = 4

# --------------------------------------------------------------------------- #
# Actor status broadcast (M3->M5 status-relay contract).
# --------------------------------------------------------------------------- #
# Exact schema published on the actor status ZMQ PUB, matching the M5 relay header
# (ros2/hil_status_relay_node.py) + hil_ui_core (ACTOR_STATUS_ZMQ_ENDPOINT). The M5-owned
# relay SUBs this endpoint and decodes with realhil.env.gateway_client.unpack (msgpack —
# the frozen CONTRACTS §3 codec), so we PUB with the SAME codec (pack), one msgpack map per
# message. Field names/types (ONE msgpack map):
#   {"episode": int, "step": int,
#    "phase": "RUNNING|PENDING_SUCCESS|NEEDS_LABEL|RESET|FAULT",
#    "reward_prob": float(0..1)|null, "grip_pos": float|null, "actor_hz": float|null,
#    "pending_success_deadline": float|null,   # epoch secs while PENDING_SUCCESS
#    "learner": {"online_buf": int|null, "offline_buf": int|null,
#                "update_count": int|null, "last_push_t": float|null}}
# Endpoint = M5's documented value (distinct from the gateway REQ/REP on :5557).
ACTOR_STATUS_ZMQ_ENDPOINT = "tcp://127.0.0.1:5558"  # default; override via cfg or run_actor
VETO_WINDOW_S = 3.0  # §5 FP-veto window (matches hil_ui_core.VETO_WINDOW_S / ArbiterCfg)

PHASE_RUNNING = "RUNNING"
PHASE_PENDING_SUCCESS = "PENDING_SUCCESS"
PHASE_NEEDS_LABEL = "NEEDS_LABEL"
PHASE_RESET = "RESET"
PHASE_FAULT = "FAULT"


class ActorStatusPublisher:
    """ZMQ PUB emitting the actor-status JSON (~5 Hz + on every phase change).

    Bound by the actor; the M5 ZMQ->ROS shim connects/subscribes and republishes to
    ``/hil_actor_stats``. Emission is rate-limited but ALWAYS fires immediately on a phase
    change (``force``) so transient phases (NEEDS_LABEL, PENDING_SUCCESS, FAULT) are never
    missed by the UI / the structural labeling gate.
    """

    def __init__(self, endpoint: str = ACTOR_STATUS_ZMQ_ENDPOINT, rate_hz: float = 5.0):
        self.endpoint = endpoint
        self._ctx = zmq.Context.instance()
        self._sock = self._ctx.socket(zmq.PUB)
        self._sock.setsockopt(zmq.LINGER, 0)
        self._sock.bind(endpoint)
        self._period = 1.0 / max(rate_hz, 1.0)
        self._last_emit = 0.0
        self._last_phase = None

    def emit(self, snapshot: dict, *, force: bool = False) -> None:
        now = time.time()
        phase = snapshot.get("phase")
        if force or phase != self._last_phase or (now - self._last_emit) >= self._period:
            try:
                # msgpack via the frozen CONTRACTS §3 codec — the M5 relay decodes with
                # realhil.env.gateway_client.unpack, so we PUB with the matching pack.
                self._sock.send(pack(snapshot))
            except Exception:  # never let status publishing break the rollout loop
                logging.debug("[ACTOR] status publish failed", exc_info=True)
                return
            self._last_emit = now
            self._last_phase = phase

    def close(self) -> None:
        try:
            self._sock.close(linger=0)
        except Exception:
            pass


# =========================================================================== #
# VERBATIM from hilrl.run.actor — generic gRPC transport / weight loading.
# =========================================================================== #
def _put_drop_oldest(queue: Queue, item, log_prefix: str) -> None:
    """Non-blocking put; if the queue is full, drop the oldest item and log."""
    try:
        queue.put_nowait(item)
        return
    except Full:
        pass
    try:
        queue.get_nowait()
    except Empty:
        pass
    logging.warning(f"{log_prefix} queue full; dropped oldest item")
    try:
        queue.put_nowait(item)
    except Full:
        pass


def make_learner_client(cfg: TrainConfig):
    host = cfg.actor_learner.learner_host
    port = cfg.actor_learner.learner_port
    channel = grpc.insecure_channel(f"{host}:{port}", grpc_channel_options())
    stub = services_pb2_grpc.LearnerServiceStub(channel)
    logging.info(f"[ACTOR] Learner client created for {host}:{port}")
    return stub, channel


def establish_learner_connection(stub, shutdown_event: threading.Event, attempts: int = 30) -> bool:
    for _ in range(attempts):
        if shutdown_event.is_set():
            return False
        try:
            logging.info("[ACTOR] Sending Ready handshake to Learner")
            if stub.Ready(services_pb2.Empty()) == services_pb2.Empty():
                return True
        except grpc.RpcError as e:
            logging.warning(f"[ACTOR] Waiting for Learner to be ready... {e.code()}")
            time.sleep(2)
    return False


def receive_policy(stub, parameters_queue: Queue, shutdown_event: threading.Event) -> None:
    logging.info("[ACTOR] Start receiving parameters from the Learner")
    try:
        iterator = stub.StreamParameters(services_pb2.Empty())
        receive_bytes_in_chunks(iterator, parameters_queue, shutdown_event, log_prefix="[ACTOR] parameters")
    except grpc.RpcError as e:
        logging.error(f"[ACTOR] StreamParameters gRPC error: {e}")
    finally:
        shutdown_event.set()
    logging.info("[ACTOR] receive_policy thread stopped")


def send_transitions(stub, transitions_queue: Queue, shutdown_event: threading.Event, timeout: float) -> None:
    def stream():
        while not shutdown_event.is_set():
            try:
                message = transitions_queue.get(block=True, timeout=timeout)
            except Empty:
                continue
            yield from send_bytes_in_chunks(
                message, services_pb2.Transition, log_prefix="[ACTOR] transitions"
            )

    try:
        stub.SendTransitions(stream())
    except grpc.RpcError as e:
        logging.error(f"[ACTOR] SendTransitions gRPC error: {e}")
    finally:
        shutdown_event.set()
    logging.info("[ACTOR] send_transitions thread stopped")


def send_interactions(stub, interactions_queue: Queue, shutdown_event: threading.Event, timeout: float) -> None:
    def stream():
        while not shutdown_event.is_set():
            try:
                message = interactions_queue.get(block=True, timeout=timeout)
            except Empty:
                continue
            yield from send_bytes_in_chunks(
                message, services_pb2.InteractionMessage, log_prefix="[ACTOR] interactions"
            )

    try:
        stub.SendInteractions(stream())
    except grpc.RpcError as e:
        logging.error(f"[ACTOR] SendInteractions gRPC error: {e}")
    finally:
        shutdown_event.set()
    logging.info("[ACTOR] send_interactions thread stopped")


def drain_latest_weights(algorithm: SACAlgorithm, parameters_queue: Queue, device: str) -> bool:
    blob = get_last_item_from_queue(parameters_queue, block=False)
    if blob is None:
        return False
    weights = bytes_to_state_dict(blob)
    algorithm.load_weights(weights, device=device)
    logging.info("[ACTOR] Loaded new parameters from Learner")
    return True


# =========================================================================== #
# FORKED — real-robot env construction + rollout loop.
# =========================================================================== #
def build_gateway_env(
    cfg: TrainConfig,
    classifier,
    *,
    endpoint: "str | None" = None,
    client: "GatewayClient | None" = None,
    device: str = "cpu",
    max_valid_steps: "int | None" = None,
):
    """Build the real-robot env stack (CONTRACTS §5): gateway env + intervention + reward
    + time-limit wrappers. ``classifier`` satisfies ``SuccessClassifierProtocol`` (M2 owns
    the real one; tests inject a dummy)."""
    ep = endpoint or getattr(cfg.env, "zmq_endpoint", "tcp://127.0.0.1:5557")
    base = UR7eGatewayEnv(endpoint=ep, client=client)
    env = GatewayInterventionWrapper(base)
    env = RewardClassifierWrapper(env, classifier, device=device)
    if max_valid_steps is None:
        max_valid_steps = int(round(cfg.control_time_s * (cfg.fps or cfg.env.fps or 30)))
    env = TimeLimit(env, max_valid_steps=max_valid_steps)
    return env


def _finite(x) -> "float | None":
    """float or None (JSON-safe: NaN/inf -> null so the status payload stays valid JSON)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if (v == v and v not in (float("inf"), float("-inf"))) else None


def _infer_policy_action(
    obs_batch: dict, policy: GaussianActorNetwork, normalizer: Normalizer, cfg: TrainConfig
) -> np.ndarray:
    """normalize obs -> select_action -> unnormalize continuous; returns float32[7]."""
    obs_for_policy = {k: v for k, v in obs_batch.items() if k in cfg.policy.input_features}
    normalized_obs = normalizer.normalize_obs(obs_for_policy)
    with torch.no_grad():
        raw_action = policy.select_action(normalized_obs)
    action = normalizer.unnormalize_action(raw_action)
    return action.squeeze(0).cpu().numpy().astype(np.float32)


def act_with_policy(
    cfg: TrainConfig,
    policy: GaussianActorNetwork,
    algorithm: SACAlgorithm,
    normalizer: Normalizer,
    env,
    device: str,
    shutdown_event: threading.Event,
    parameters_queue: Queue,
    transitions_queue: Queue,
    interactions_queue: Queue,
    *,
    max_steps: "int | None" = None,
    status_pub: "ActorStatusPublisher | None" = None,
    learner_stats=None,
) -> None:
    """Roll out the policy, build transitions, push per-episode batches to the learner.

    ``max_steps`` bounds the number of ATTEMPTED gateway ticks (test hook). ``status_pub``
    (optional) broadcasts the M5 status-relay contract at ~5 Hz + on every phase change;
    ``learner_stats`` (optional callable ``() -> dict``) supplies live learner buffer stats
    when a channel exists (the current gRPC downlink carries only weights, so absent it the
    learner sub-dict is null except ``last_push_t``). See the module header for every
    divergence from hilrl's ``act_with_policy``.
    """
    fps = cfg.fps or cfg.env.fps
    period = 1.0 / fps if fps else 0.0

    gripper_penalty = float(getattr(getattr(cfg.env, "gripper", None), "gripper_penalty", 0.0))

    # --- status-broadcast state (M3->M5 relay contract) ---
    st = {
        "episode": 1, "step": 0, "reward_prob": None, "grip_pos": None,
        "actor_hz": None, "pending_success_deadline": None, "last_push_t": None,
    }

    def _emit(phase: str, *, force: bool = False) -> None:
        if status_pub is None:
            return
        learner = {
            "online_buf": None, "offline_buf": None,
            "update_count": None, "last_push_t": st["last_push_t"],
        }
        if learner_stats is not None:
            try:
                learner.update(learner_stats() or {})
            except Exception:
                pass
        status_pub.emit(
            {
                "episode": int(st["episode"]),
                "step": int(st["step"]),
                "phase": phase,
                "reward_prob": st["reward_prob"],
                "grip_pos": st["grip_pos"],
                "actor_hz": st["actor_hz"],
                "pending_success_deadline": st["pending_success_deadline"],
                "learner": learner,
            },
            force=force,
        )

    raw_obs, _info = env.reset()
    obs_batch = obs_to_batch(raw_obs, device=device)
    st["grip_pos"] = _finite((_info or {}).get("grip_pos"))
    _emit(PHASE_RESET, force=True)
    _emit(PHASE_RUNNING, force=True)

    episode_transitions: list[Transition] = []
    sum_reward = 0.0
    episode_steps = 0
    intervention_steps = 0
    interaction_step = 0
    ticks = 0
    pending = False
    _prev_pc = None

    def _reset_episode_state():
        nonlocal episode_transitions, sum_reward, episode_steps, intervention_steps
        episode_transitions = []
        sum_reward = 0.0
        episode_steps = 0
        intervention_steps = 0

    logging.info("[ACTOR] Starting rollout loop")
    while not shutdown_event.is_set():
        if max_steps is not None and ticks >= max_steps:
            logging.info(f"[ACTOR] Reached max_steps={max_steps}; stopping rollout loop")
            break
        loop_start = time.perf_counter()
        # achieved loop rate (EMA) for the status broadcast.
        if _prev_pc is not None:
            _dt = loop_start - _prev_pc
            if _dt > 0:
                inst = 1.0 / _dt
                st["actor_hz"] = inst if st["actor_hz"] is None else 0.8 * st["actor_hz"] + 0.2 * inst
        _prev_pc = loop_start
        ticks += 1

        policy_action_np = _infer_policy_action(obs_batch, policy, normalizer, cfg)

        # --- step gateway (bounded; dead peer surfaces as GatewayError == FAULT) ---
        try:
            next_raw_obs, reward, terminated, truncated, info = env.step(policy_action_np)
        except GatewayError as e:
            logging.error(f"[ACTOR] Gateway transport error (treating as FAULT): {e}")
            pending = False
            st["pending_success_deadline"] = None
            _emit(PHASE_FAULT, force=True)
            _reset_episode_state()
            _emit(PHASE_RESET, force=True)
            try:
                raw_obs, _info = env.reset()
                obs_batch = obs_to_batch(raw_obs, device=device)
                st["episode"] += 1
                st["step"] = 0
                st["grip_pos"] = _finite((_info or {}).get("grip_pos"))
                _emit(PHASE_RUNNING, force=True)
                continue
            except GatewayError as e2:
                logging.error(f"[ACTOR] Gateway dead on reset; shutting down: {e2}")
                shutdown_event.set()
                break

        # Reuse the batch the RewardClassifierWrapper already decoded this tick (avoids a
        # second JPEG decode + resize per 30 Hz tick); fall back to decoding if absent.
        next_obs_batch = info.get("obs_batch")
        if next_obs_batch is None:
            next_obs_batch = obs_to_batch(next_raw_obs, device=device)
        gateway_state = info.get("gateway_state", "POLICY")
        step_valid = bool(info.get("step_valid", True))

        # --- status: refresh measured fields off this REP ---
        st["grip_pos"] = _finite(info.get("grip_pos"))
        if "success_prob" in info:
            st["reward_prob"] = _finite(info.get("success_prob"))
        st["step"] = int(info.get("valid_steps", st["step"]))

        # --- FAULT: discard the WHOLE in-flight episode, never stream (CONTRACTS §5) ---
        if gateway_state == "FAULT":
            logging.warning("[ACTOR] gateway_state=FAULT; discarding episode transitions")
            pending = False
            st["pending_success_deadline"] = None
            _emit(PHASE_FAULT, force=True)
            _reset_episode_state()
            _emit(PHASE_RESET, force=True)
            try:
                raw_obs, _info = env.reset()
            except GatewayError as e:
                logging.error(f"[ACTOR] Gateway dead on FAULT reset; shutting down: {e}")
                shutdown_event.set()
                break
            obs_batch = obs_to_batch(raw_obs, device=device)
            st["episode"] += 1
            st["step"] = 0
            st["grip_pos"] = _finite((_info or {}).get("grip_pos"))
            _emit(PHASE_RUNNING, force=True)
            continue

        # STORED == EXECUTED for every step (CONTRACTS §1.1): use the gateway's FK-achieved
        # executed_action (surfaced as INFO_TELEOP_ACTION) on BOTH branches. CONTRACTS §3
        # guarantees it is non-null whenever step_valid — if it is NOT, fail closed and DROP
        # the tick rather than ever store the COMMANDED action (§1.1 forbids that; storing
        # the command would silently poison the buffer with Bellman-inconsistent tuples).
        teleop = info.get(INFO_TELEOP_ACTION, None)
        if step_valid and teleop is None:
            logging.error(
                "[ACTOR] step_valid but executed_action is None; dropping tick (fail-closed, §1.1)"
            )
            step_valid = False

        # --- step-validity masking: drop invalid ticks entirely (CONTRACTS §1.2) ---
        if step_valid:
            # np.array(copy) — teleop rides in on a read-only msgpack frombuffer array.
            stored_action = np.array(teleop, dtype=np.float32).reshape(-1)
            intervened = bool(info.get(INFO_IS_INTERVENTION, False))

            gripper_class = int(round(float(stored_action[-1])))
            discrete_penalty = gripper_penalty if gripper_class != 1 else 0.0

            sum_reward += float(reward)
            episode_steps += 1
            if intervened:
                intervention_steps += 1

            obs_for_policy = {k: v for k, v in obs_batch.items() if k in cfg.policy.input_features}
            next_obs_for_buffer = {
                k: v for k, v in next_obs_batch.items() if k in cfg.policy.input_features
            }
            complementary_info = {
                "discrete_penalty": torch.tensor([discrete_penalty], dtype=torch.float32),
                INFO_IS_INTERVENTION: bool(intervened),
            }
            transition: Transition = {
                "state": {k: v.cpu() for k, v in obs_for_policy.items()},
                "action": torch.from_numpy(stored_action).unsqueeze(0),
                "reward": float(reward),
                "next_state": {k: v.cpu() for k, v in next_obs_for_buffer.items()},
                "done": bool(terminated),
                "truncated": bool(truncated),
                "complementary_info": complementary_info,
            }
            episode_transitions.append(transition)

        # Advance the served obs EVERY frame (valid or not) so the next valid transition
        # brackets the correct consecutive served-obs pair (executed_action is consistent).
        obs_batch = next_obs_batch

        # --- status: gate fire -> PENDING_SUCCESS (§5 veto hold begins) ---
        if info.get("pending_success") and not pending:
            pending = True
            st["pending_success_deadline"] = time.time() + VETO_WINDOW_S
            _emit(PHASE_PENDING_SUCCESS, force=True)

        # --- episode end ---
        if terminated or truncated:
            rerecord = bool(info.get(INFO_RERECORD_EPISODE, False))
            success = bool(info.get(INFO_SUCCEED, False) or info.get(INFO_NEXT_SUCCESS, False))
            events = info.get("events") or {}
            resolved = info.get("success_resolved")
            # NEEDS_LABEL: episode ended WITHOUT any operator/classifier label (no success,
            # no failure, no rerecord, no pending-success resolution) -> operator must label
            # before the next episode (drives M5's "can't proceed unlabeled" gate).
            labeled = success or rerecord or bool(events.get("failure")) or (resolved is not None)
            interaction_step += episode_steps

            if rerecord:
                logging.info("[ACTOR] Episode flagged rerecord; discarding its transitions")
            else:
                if drain_latest_weights(algorithm, parameters_queue, device):
                    st["last_push_t"] = time.time()
                if episode_transitions:
                    _put_drop_oldest(
                        transitions_queue,
                        transitions_to_bytes(episode_transitions),
                        log_prefix="[ACTOR] transitions",
                    )
                intervention_rate = intervention_steps / episode_steps if episode_steps else 0.0
                _put_drop_oldest(
                    interactions_queue,
                    python_object_to_bytes(
                        {
                            "Episodic reward": sum_reward,
                            "Interaction step": interaction_step,
                            "Episode steps": episode_steps,
                            "Episode intervention": int(intervention_steps > 0),
                            "Intervention rate": intervention_rate,
                            "Episode success": int(success),
                        }
                    ),
                    log_prefix="[ACTOR] interactions",
                )
                logging.info(
                    f"[ACTOR] Episode done: reward={sum_reward:.3f} steps={episode_steps} "
                    f"intervention_rate={intervention_rate:.2f} success={success}"
                )

            # status: transient NEEDS_LABEL (if unlabeled) -> RESET -> RUNNING.
            pending = False
            st["pending_success_deadline"] = None
            if not labeled:
                _emit(PHASE_NEEDS_LABEL, force=True)
            _emit(PHASE_RESET, force=True)

            _reset_episode_state()
            try:
                raw_obs, _info = env.reset()
            except GatewayError as e:
                logging.error(f"[ACTOR] Gateway dead on episode reset; shutting down: {e}")
                shutdown_event.set()
                break
            obs_batch = obs_to_batch(raw_obs, device=device)
            st["episode"] += 1
            st["step"] = 0
            st["grip_pos"] = _finite((_info or {}).get("grip_pos"))
            _emit(PHASE_RUNNING, force=True)

            if shutdown_event.is_set():
                logging.warning("[ACTOR] shutdown_event set (background gRPC thread died?); stopping")
                break
        else:
            # Steady-state (rate-limited) status emit.
            _emit(PHASE_PENDING_SUCCESS if pending else PHASE_RUNNING)

        if period > 0.0:
            dt = time.perf_counter() - loop_start
            remainder = period - dt
            if remainder > 0:
                time.sleep(remainder)

    logging.info("[ACTOR] Rollout loop finished")


def run_actor(
    cfg: TrainConfig,
    classifier,
    *,
    endpoint: "str | None" = None,
    client: "GatewayClient | None" = None,
    env=None,
    max_steps: "int | None" = None,
    status_pub: "ActorStatusPublisher | None" = None,
    status_endpoint: "str | None" = None,
    learner_stats=None,
) -> None:
    """Set up policy + env + gRPC client/threads, then run the rollout loop.

    ``classifier`` / ``endpoint`` / ``client`` / ``env`` / ``max_steps`` are injection hooks
    so the M3 integration test can drive this against a fake gateway + a real hilrl learner.

    Status broadcast (M3->M5 relay contract): unless a ``status_pub`` is injected, one is
    bound on ``status_endpoint`` -> ``cfg.actor_status_zmq_endpoint`` -> the default
    ``ACTOR_STATUS_ZMQ_ENDPOINT``. The M5 ZMQ->ROS shim subscribes to it and republishes on
    ``/hil_actor_stats``.
    """
    device = cfg.policy.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("[ACTOR] CUDA requested but unavailable; falling back to CPU.")
        device = "cpu"
        cfg.policy.device = "cpu"

    torch.manual_seed(cfg.seed)

    logging.info("[ACTOR] Building policy")
    policy = GaussianActorNetwork(cfg.policy).to(device).eval()
    algorithm = SACAlgorithm(policy, cfg.algorithm)

    normalizer = Normalizer(
        normalization_mapping=cfg.normalization_mapping,
        dataset_stats=cfg.dataset_stats,
        device=device,
        num_discrete_actions=cfg.policy.num_discrete_actions,
    )

    if env is None:
        env = build_gateway_env(cfg, classifier, endpoint=endpoint, client=client, device=device)

    _owns_status_pub = False
    if status_pub is None:
        ep = status_endpoint or getattr(cfg, "actor_status_zmq_endpoint", None) or ACTOR_STATUS_ZMQ_ENDPOINT
        try:
            status_pub = ActorStatusPublisher(ep)
            _owns_status_pub = True
            logging.info(f"[ACTOR] status PUB bound on {ep}")
        except Exception:
            logging.warning(f"[ACTOR] could not bind status PUB on {ep}; status disabled", exc_info=True)
            status_pub = None

    shutdown_event = threading.Event()
    stub, channel = make_learner_client(cfg)

    logging.info("[ACTOR] Establishing connection with Learner")
    if not establish_learner_connection(stub, shutdown_event):
        logging.error("[ACTOR] Failed to establish connection with Learner; aborting")
        channel.close()
        env.close()
        return
    logging.info("[ACTOR] Connection with Learner established")

    parameters_queue: Queue = Queue()
    transitions_queue: Queue = Queue(maxsize=_ACTOR_QUEUE_MAXSIZE)
    interactions_queue: Queue = Queue(maxsize=_ACTOR_QUEUE_MAXSIZE)
    timeout = cfg.actor_learner.queue_get_timeout

    threads = [
        threading.Thread(target=receive_policy, args=(stub, parameters_queue, shutdown_event), daemon=True),
        threading.Thread(
            target=send_transitions, args=(stub, transitions_queue, shutdown_event, timeout), daemon=True
        ),
        threading.Thread(
            target=send_interactions, args=(stub, interactions_queue, shutdown_event, timeout), daemon=True
        ),
    ]
    for t in threads:
        t.start()

    try:
        act_with_policy(
            cfg, policy, algorithm, normalizer, env, device,
            shutdown_event, parameters_queue, transitions_queue, interactions_queue,
            max_steps=max_steps, status_pub=status_pub, learner_stats=learner_stats,
        )
    except KeyboardInterrupt:
        logging.info("[ACTOR] KeyboardInterrupt; shutting down")
    except Exception:
        logging.exception("[ACTOR] Unhandled exception in rollout loop")
    finally:
        shutdown_event.set()
        try:
            env.close()
        except Exception:
            pass
        if _owns_status_pub and status_pub is not None:
            status_pub.close()
        channel.close()
        for t in threads:
            t.join(timeout=2.0)
        logging.info("[ACTOR] Cleanup complete")


def main() -> None:
    """Entry point: ``python -m realhil.run.actor --config <cfg.json>``.

    Real-runtime path: loads the rescued success classifier (M2) and points at the ROS
    gateway's ZMQ endpoint. M3 tests bypass this and call ``run_actor`` directly with a
    dummy classifier + fake gateway.
    """
    parser = argparse.ArgumentParser(description="Real HIL-RL actor (forked from hilrl).")
    parser.add_argument("--config", required=True, help="Path to the JSON train config.")
    parser.add_argument("--endpoint", default=None, help="Gateway ZMQ endpoint override.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S"
    )

    cfg = load_config(args.config)
    logging.info(f"[ACTOR] Loaded config {args.config}")

    # TODO(M2): construct the rescued SuccessClassifier here.
    from realhil.reward.classifier import SuccessClassifier

    classifier = SuccessClassifier("artifacts/hilserl/reward_classifier/checkpoint")
    run_actor(cfg, classifier, endpoint=args.endpoint)


if __name__ == "__main__":
    main()
