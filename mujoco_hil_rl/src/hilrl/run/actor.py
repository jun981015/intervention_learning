"""Actor entry point — rolls out the policy, collects transitions, sends to learner.

Ported from lerobot ``rl/actor.py``, with lerobot's robot/teleop/processor stack
replaced by this repo's modules:

  - ``core.config.load_config`` for config;
  - ``rlpd.GaussianActorNetwork`` (+ ``SACAlgorithm`` only as a weight-loader) for the policy;
  - ``core.Normalizer`` for obs-in / action-out (un)normalization;
  - an ``InputDevice`` (keyboard / gamepad / scripted / none) from a small factory;
  - ``sim.make_env`` + ``sim.obs.obs_to_batch`` for the env;
  - ``intervention.routing`` for the action-recording rule;
  - ``transport`` gRPC client (Ready handshake + 3 background streaming threads).

MAIN-THREAD constraint: the rollout loop runs on the MAIN thread because the
MuJoCo passive viewer and pynput keyboard listener require it; the gRPC streaming
runs in background daemon threads. The InterventionWrapper polls the device
INTERNALLY — the loop passes the POLICY action to ``env.step`` and NEVER polls the
device itself (avoids the double-advance bug).

Three-node deployment: the gRPC channel targets ``cfg.actor_learner.{learner_host,
learner_port}``; point those at the remote learner. The InputDevice abstraction
already supports a future network-proxy device on a third node.

Run (from repo root)::

    python -m hilrl.run.actor --config configs/gym_hil_sac.json
    # headless smoke: MUJOCO_GL=egl python -m hilrl.run.actor --config configs/smoke_test.json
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

from hilrl.core.config import TrainConfig, load_config
from hilrl.core.constants import (
    INFO_DISCRETE_PENALTY,
    INFO_IS_INTERVENTION,
    INFO_RERECORD_EPISODE,
    INFO_SUCCEED,
)
from hilrl.core.normalize import Normalizer
from hilrl.core.types import Transition
from hilrl.intervention.routing import action_to_store, is_intervention_step
from hilrl.rlpd import SACAlgorithm
from hilrl.rlpd.networks import GaussianActorNetwork
from hilrl.sim import make_env
from hilrl.sim.obs import obs_to_batch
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

INFO_NEXT_SUCCESS = "next.success"

# Bound the actor->learner queues so a dead/slow send thread can't grow them
# without limit; on overflow we drop the OLDEST item (the rollout thread must
# never block on a full queue).
_ACTOR_QUEUE_MAXSIZE = 4


def _put_drop_oldest(queue: Queue, item, log_prefix: str) -> None:
    """Non-blocking put; if the queue is full, drop the oldest item and log."""
    try:
        queue.put_nowait(item)
        return
    except Full:
        pass
    try:
        queue.get_nowait()  # drop oldest
    except Empty:
        pass
    logging.warning(f"{log_prefix} queue full; dropped oldest item")
    try:
        queue.put_nowait(item)
    except Full:
        pass


# --------------------------------------------------------------------------- #
# Input-device factory
# --------------------------------------------------------------------------- #
def make_input_device(cfg: TrainConfig):
    """Build the human InputDevice from config.

    ``keyboard`` / ``gamepad`` lazily import pynput / pygame. ``scripted`` is the
    headless-test device (intervenes on a fixed schedule defined in cfg.env, see
    below). ``none`` yields no device (NullDevice inside make_env).

    The scripted schedule is read from optional fields on ``cfg.env`` smuggled
    through the JSON (``scripted_intervene_start`` / ``_end`` / ``_action``); these
    are forward-compat extras the config loader drops into nothing, so we read the
    raw JSON for them in :func:`main` and stash a ready device on the cfg object.
    """
    control_mode = cfg.env.control_mode
    if control_mode in ("none", None):
        return None
    if control_mode == "scripted":
        # A device was pre-built in main() from the raw JSON extras.
        return getattr(cfg, "_scripted_device", None)
    if control_mode == "keyboard":
        from hilrl.teleop import KeyboardInputDevice

        return KeyboardInputDevice()
    if control_mode == "gamepad":
        from hilrl.teleop import GamepadInputDevice

        return GamepadInputDevice()
    raise ValueError(f"Unknown control_mode {control_mode!r}")


# --------------------------------------------------------------------------- #
# gRPC client + background threads
# --------------------------------------------------------------------------- #
def make_learner_client(cfg: TrainConfig):
    """Create the gRPC channel + stub to the learner (retry-enabled)."""
    host = cfg.actor_learner.learner_host
    port = cfg.actor_learner.learner_port
    channel = grpc.insecure_channel(f"{host}:{port}", grpc_channel_options())
    stub = services_pb2_grpc.LearnerServiceStub(channel)
    logging.info(f"[ACTOR] Learner client created for {host}:{port}")
    return stub, channel


def establish_learner_connection(stub, shutdown_event: threading.Event, attempts: int = 30) -> bool:
    """Ready-handshake retry loop. Returns True once the learner answers."""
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
    """Background thread: stream parameter blobs from the learner into the queue."""
    logging.info("[ACTOR] Start receiving parameters from the Learner")
    try:
        iterator = stub.StreamParameters(services_pb2.Empty())
        receive_bytes_in_chunks(iterator, parameters_queue, shutdown_event, log_prefix="[ACTOR] parameters")
    except grpc.RpcError as e:
        logging.error(f"[ACTOR] StreamParameters gRPC error: {e}")
    finally:
        # Thread is dying: signal the rollout loop so it doesn't run blind forever.
        shutdown_event.set()
    logging.info("[ACTOR] receive_policy thread stopped")


def send_transitions(stub, transitions_queue: Queue, shutdown_event: threading.Event, timeout: float) -> None:
    """Background thread: stream serialized transition batches to the learner."""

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


def send_interactions(
    stub, interactions_queue: Queue, shutdown_event: threading.Event, timeout: float
) -> None:
    """Background thread: stream serialized interaction (episode-stat) messages."""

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


# --------------------------------------------------------------------------- #
# Weight loading
# --------------------------------------------------------------------------- #
def drain_latest_weights(algorithm: SACAlgorithm, parameters_queue: Queue, device: str) -> bool:
    """Load the freshest learner-pushed weights into the policy (non-blocking)."""
    blob = get_last_item_from_queue(parameters_queue, block=False)
    if blob is None:
        return False
    weights = bytes_to_state_dict(blob)
    algorithm.load_weights(weights, device=device)
    logging.info("[ACTOR] Loaded new parameters from Learner")
    return True


# --------------------------------------------------------------------------- #
# Rollout loop (MAIN thread)
# --------------------------------------------------------------------------- #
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
) -> None:
    """Roll out the policy, build transitions, and push them to the learner."""
    fps = cfg.fps or cfg.env.fps
    period = 1.0 / fps if fps else 0.0

    raw_obs, _info = env.reset()
    obs_batch = obs_to_batch(raw_obs, device=device)

    episode_transitions: list[Transition] = []
    sum_reward = 0.0
    episode_steps = 0
    intervention_steps = 0
    interaction_step = 0

    logging.info("[ACTOR] Starting rollout loop")
    while not shutdown_event.is_set():
        loop_start = time.perf_counter()

        # --- policy inference (normalize obs -> select_action -> unnormalize continuous) ---
        obs_for_policy = {k: v for k, v in obs_batch.items() if k in cfg.policy.input_features}
        normalized_obs = normalizer.normalize_obs(obs_for_policy)
        with torch.no_grad():
            raw_action = policy.select_action(normalized_obs)  # (B, A) raw policy scale
        action = normalizer.unnormalize_action(raw_action)  # continuous dims -> env scale
        policy_action_np = action.squeeze(0).cpu().numpy().astype(np.float32)

        # --- step env (InterventionWrapper polls the device internally) ---
        next_raw_obs, reward, terminated, truncated, info = env.step(policy_action_np)
        next_obs_batch = obs_to_batch(next_raw_obs, device=device)

        # --- action-recording rule + intervention flag ---
        stored_action = action_to_store(policy_action_np, info)
        intervened = is_intervention_step(info)
        discrete_penalty = float(info.get(INFO_DISCRETE_PENALTY, 0.0))

        sum_reward += float(reward)
        episode_steps += 1
        if intervened:
            intervention_steps += 1

        next_obs_for_buffer = {k: v for k, v in next_obs_batch.items() if k in cfg.policy.input_features}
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

        obs_batch = next_obs_batch

        # --- episode end ---
        if terminated or truncated:
            rerecord = bool(info.get(INFO_RERECORD_EPISODE, False))
            success = bool(info.get(INFO_SUCCEED, False) or info.get(INFO_NEXT_SUCCESS, False))
            interaction_step += episode_steps

            if rerecord:
                logging.info("[ACTOR] Episode flagged rerecord; discarding its transitions")
            else:
                # Drain latest learner weights into the policy before the next episode.
                drain_latest_weights(algorithm, parameters_queue, device)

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

            episode_transitions = []
            sum_reward = 0.0
            episode_steps = 0
            intervention_steps = 0

            raw_obs, _info = env.reset()
            obs_batch = obs_to_batch(raw_obs, device=device)

            # Per-episode liveness check: if a background gRPC thread died and set
            # shutdown_event, stop here cleanly instead of rolling out blind forever.
            if shutdown_event.is_set():
                logging.warning(
                    "[ACTOR] shutdown_event set (likely a background gRPC thread died); "
                    "stopping rollout loop"
                )
                break

        # --- FPS pacing (sleep the remainder of the period) ---
        if period > 0.0:
            dt = time.perf_counter() - loop_start
            remainder = period - dt
            if remainder > 0:
                time.sleep(remainder)

    logging.info("[ACTOR] Rollout loop finished")


def run_actor(cfg: TrainConfig, use_viewer: bool) -> None:
    """Set up the policy, env, gRPC client + threads, then run the rollout loop."""
    device = cfg.policy.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        logging.warning("[ACTOR] CUDA requested but unavailable; falling back to CPU.")
        device = "cpu"
        cfg.policy.device = "cpu"

    torch.manual_seed(cfg.seed)

    logging.info("[ACTOR] Building policy")
    policy = GaussianActorNetwork(cfg.policy)
    policy = policy.to(device).eval()
    # SACAlgorithm gives us the canonical load_weights() path (policy + discrete critic).
    algorithm = SACAlgorithm(policy, cfg.algorithm)

    normalizer = Normalizer(
        normalization_mapping=cfg.normalization_mapping,
        dataset_stats=cfg.dataset_stats,
        device=device,
        num_discrete_actions=cfg.policy.num_discrete_actions,
    )

    input_device = make_input_device(cfg)
    if input_device is not None:
        input_device.connect()
    env = make_env(cfg, device=input_device, use_viewer=use_viewer)

    shutdown_event = threading.Event()
    stub, channel = make_learner_client(cfg)

    logging.info("[ACTOR] Establishing connection with Learner")
    if not establish_learner_connection(stub, shutdown_event):
        logging.error("[ACTOR] Failed to establish connection with Learner; aborting")
        channel.close()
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
        )
    except KeyboardInterrupt:
        logging.info("[ACTOR] KeyboardInterrupt; shutting down")
    except Exception:
        logging.exception("[ACTOR] Unhandled exception in rollout loop")
    finally:
        shutdown_event.set()
        if input_device is not None:
            input_device.disconnect()
        try:
            env.close()
        except Exception:
            pass
        channel.close()
        for t in threads:
            t.join(timeout=2.0)
        logging.info("[ACTOR] Cleanup complete")


def _build_scripted_device(cfg: TrainConfig, raw: dict):
    """Build a ScriptedInputDevice from optional raw-JSON env extras (test-only)."""
    from hilrl.teleop.scripted import ScriptedInputDevice

    env_raw = raw.get("env", {})
    start = int(env_raw.get("scripted_intervene_start", 5))
    end = int(env_raw.get("scripted_intervene_end", 15))
    action = env_raw.get("scripted_action", [0.0, 0.0, -1.0, 1.0])
    period = int(env_raw.get("scripted_intervene_period", 0))

    if period and period > 0:
        # Repeating intervention windows so EVERY episode produces interventions.
        from hilrl.core.types import TeleopEvents

        horizon = max(1, int(cfg.control_time_s * (cfg.fps or cfg.env.fps)))
        act = np.asarray(action, dtype=np.float32).reshape(4)
        events = {TeleopEvents.IS_INTERVENTION: True}
        schedule = []
        s = start
        while s < horizon * 4:  # cover several episodes worth of steps
            schedule.append(((s, s + (end - start)), act, dict(events)))
            s += period
        return ScriptedInputDevice(schedule)

    return ScriptedInputDevice.intervene_between(start, end, action)


def main() -> None:
    import json

    parser = argparse.ArgumentParser(description="HIL-RL actor.")
    parser.add_argument("--config", required=True, help="Path to the JSON train config.")
    parser.add_argument("--viewer", action="store_true", help="Open the MuJoCo passive viewer.")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = load_config(args.config)
    with open(args.config) as f:
        raw = json.load(f)

    if cfg.env.control_mode == "scripted":
        cfg._scripted_device = _build_scripted_device(cfg, raw)  # type: ignore[attr-defined]

    logging.info(f"[ACTOR] Loaded config {args.config}; control_mode={cfg.env.control_mode}")
    run_actor(cfg, use_viewer=args.viewer or cfg.env.render_viewer)


if __name__ == "__main__":
    main()
